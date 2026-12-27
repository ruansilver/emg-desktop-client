"""P1 workbench shell, responsive monitor layout, and offscreen smoke verifier."""

from __future__ import annotations

import logging
import threading
import time

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QObject,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QCloseEvent, QFont, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from emg_client import __version__
from emg_client.cloud.auth_client import AuthClient
from emg_client.cloud.upload_worker import CloudUploadManager
from emg_client.config.models import AppConfig, ConfigValidationError
from emg_client.gui.account_dialogs import AccountController
from emg_client.gui.camera_monitor import CameraMonitor, CameraViewportStage
from emg_client.gui.components import ActionBanner, EmgQualityStatus, MetricBadge, StatusPill
from emg_client.gui.panels.camera_vision import CameraVisionPanel
from emg_client.gui.panels.collection import CollectionTaskPanel
from emg_client.gui.panels.devices import BleDevicePanel
from emg_client.gui.panels.emg_processing import EmgProcessingPanel
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.gui.theme import APP_FONT_FAMILIES, apply_application_theme
from emg_client.gui.waveform import EmgWaveformMonitor
from emg_client.storage.sqlite_repo import SessionLedger

_DUAL_MONITOR_DOCK_BREAKPOINT_PX = 1360
_SINGLE_MONITOR_DOCK_BREAKPOINT_PX = 1060
_DOCK_BREAKPOINT_PX = _DUAL_MONITOR_DOCK_BREAKPOINT_PX
_DRAWER_WIDTH_PX = 360
_LOG = logging.getLogger(__name__)


class _CredentialRestoreBridge(QObject):
    completed = Signal(object, object)


def _label(text: str, role: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", role)
    return label


class _ElidingLabel(QLabel):
    """QLabel that elides visually when constrained while preserving full text()."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        rect = self.contentsRect()
        elided = self.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideRight, max(0, rect.width())
        )
        self.style().drawItemText(
            painter,
            rect,
            int(self.alignment()),
            self.palette(),
            self.isEnabled(),
            elided,
            self.foregroundRole(),
        )
        painter.end()


class _CameraMonitorPane(QFrame):
    """Right-hand monitor container that sizes the video stage to the frame aspect ratio."""

    def __init__(
        self,
        stage: CameraViewportStage,
        header_widget: QWidget,
        feedback_widget: QWidget,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("role", "monitorPane")
        self.setMinimumWidth(300)
        self.stage = stage
        self.header_widget = header_widget
        self.feedback_widget = feedback_widget
        self._focus_mode = False

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(10, 8, 10, 10)
        self._layout.setSpacing(8)
        self._layout.addWidget(self.header_widget)
        self._layout.addWidget(self.stage)
        self._layout.addWidget(self.feedback_widget)
        self._layout.addStretch(1)

        self.stage.monitor.aspect_changed.connect(lambda _ratio: self._update_stage_geometry())

    def sizeHint(self) -> QSize:  # noqa: N802
        hint = super().sizeHint()
        return QSize(max(410, hint.width()), hint.height())

    def set_focus_mode(self, focused: bool) -> None:
        self._focus_mode = focused
        self.stage.set_focus_mode(focused)
        if focused:
            self._layout.setStretch(1, 1)
            self._layout.setStretch(2, 0)
            self._layout.setStretch(3, 0)
            self.stage.setMinimumHeight(200)
            self.stage.setMaximumHeight(16_777_215)
        else:
            self._layout.setStretch(1, 0)
            self._layout.setStretch(2, 0)
            self._layout.setStretch(3, 1)
            self._update_stage_geometry()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._focus_mode:
            self._update_stage_geometry()

    def _update_stage_geometry(self) -> None:
        if self._focus_mode:
            return
        avail_w = max(180, self.width() - 20)
        header_h = max(28, self.header_widget.sizeHint().height())
        feedback_min_h = max(44, self.feedback_widget.minimumSizeHint().height())
        max_stage_h = max(150, self.height() - header_h - feedback_min_h - 34)
        target_h = self.stage.target_height_for_width(avail_w, max_stage_h)
        if self.stage.height() != target_h or self.stage.maximumHeight() != target_h:
            self.stage.setFixedHeight(target_h)
            self._layout.invalidate()
            self._layout.activate()


class EmgZoomDialog(QDialog):
    """Standalone resizable/maximizable EMG waveform inspector synced with live stream."""

    closed = Signal()

    def __init__(self, source: EmgWaveformMonitor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("EMG 波形放大视图")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1180, 740)
        self.setMinimumSize(860, 520)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 6)
        root.setSpacing(6)

        card = QFrame(self)
        card.setProperty("role", "monitorPane")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(10, 6, 10, 6)
        card_layout.setSpacing(4)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(6)
        hdr.addWidget(_label("EMG 波形放大视图", "monitorTitle"))
        self.view_pill = StatusPill("16 通道总览")
        self.view_pill.setToolTip(
            "点选下方 2~16 个通道即可对比 · 按住左键快看或点“冻结”/Space 锁定回看"
        )
        hdr.addWidget(self.view_pill)

        self.stacked_mode_btn = QPushButton("分行对比", card)
        self.stacked_mode_btn.setProperty("role", "compactGhost")
        self.stacked_mode_btn.setCheckable(True)
        self.stacked_mode_btn.setChecked(True)
        self.stacked_mode_btn.setToolTip("每个对比通道占一行，时间轴严格对齐")

        self.overlay_mode_btn = QPushButton("同轴叠加", card)
        self.overlay_mode_btn.setProperty("role", "compactGhost")
        self.overlay_mode_btn.setCheckable(True)
        self.overlay_mode_btn.setToolTip("同一坐标系彩色叠加多通道波形，直接观察同步与幅值差异")

        self.per_ch_scale_btn = QPushButton("各道独立", card)
        self.per_ch_scale_btn.setProperty("role", "compactGhost")
        self.per_ch_scale_btn.setCheckable(True)
        self.per_ch_scale_btn.setToolTip(
            "各道独立刻度：分行对比时各通道独立自适应居中；关闭则共用同一幅度刻度便于比较强弱"
        )

        self.preset_4ch_btn = QPushButton("前 4 道", card)
        self.preset_4ch_btn.setProperty("role", "compactGhost")
        self.preset_4ch_btn.setToolTip("快速对比 CH01~CH04")

        hdr.addWidget(self.stacked_mode_btn)
        hdr.addWidget(self.overlay_mode_btn)
        hdr.addWidget(self.per_ch_scale_btn)
        hdr.addWidget(self.preset_4ch_btn)
        hdr.addStretch(1)

        self.all_btn = QPushButton("全 16 通道", card)
        self.all_btn.setProperty("role", "compactGhost")
        self.prev_ch_btn = QPushButton("◀", card)
        self.prev_ch_btn.setProperty("role", "compactGhost")
        self.prev_ch_btn.setFixedWidth(26)
        self.prev_ch_btn.setAccessibleName("上一通道")
        self.prev_ch_btn.setToolTip("查看上一通道（单通道下也可用 ↑/← 切换）")
        self.prev_ch_btn.hide()
        self.focus_ch_btn = QPushButton("放大当前通道", card)
        self.focus_ch_btn.setProperty("role", "compactGhost")
        close_btn = QPushButton("关闭", card)
        close_btn.setProperty("role", "compactGhost")
        close_btn.clicked.connect(self.close)
        hdr.addWidget(self.all_btn)
        hdr.addWidget(self.prev_ch_btn)
        hdr.addWidget(self.focus_ch_btn)
        hdr.addWidget(close_btn)
        card_layout.addLayout(hdr)

        compare_frame = QFrame(card)
        compare_frame.setProperty("role", "subtleCard")
        chips_row = QHBoxLayout(compare_frame)
        chips_row.setContentsMargins(8, 3, 8, 3)
        chips_row.setSpacing(4)
        chips_lbl = _label("通道对比", "caption")
        chips_lbl.setToolTip(
            "点选 2~16 个通道即可对比 · 左键按住波形快看，或点“冻结”/Space 锁定回看（Esc 退出）"
        )
        chips_row.addWidget(chips_lbl)
        self.channel_chips: list[QPushButton] = []
        for ch in range(source.channels):
            chip = QPushButton(f"{ch + 1:02d}", compare_frame)
            chip.setProperty("role", "chipToggle")
            chip.setCheckable(True)
            chip.setFixedWidth(28)
            chip.setFixedHeight(22)
            chip.setAccessibleName(f"对比通道 CH{ch + 1:02d}")
            chip.setToolTip(f"勾选或取消 CH{ch + 1:02d}（选中多个通道时自动开启多通道对比）")
            self.channel_chips.append(chip)
            chips_row.addWidget(chip)
        chips_row.addStretch(1)
        card_layout.addWidget(compare_frame)

        self.monitor = EmgWaveformMonitor(
            self,
            channels=source.channels,
            sample_rate_hz=source.sample_rate_hz,
            history_seconds=source.history_seconds,
            refresh_hz=source.refresh_hz,
            model=source.model,
        )
        self.monitor.set_per_channel_scale_control_visible(False)
        self.monitor.set_channel_control_visible(False)
        self.monitor.set_compact_toolbar_mode(True)
        self.monitor.sync_from(source)
        card_layout.addWidget(self.monitor, 1)
        root.addWidget(card, 1)

        for chip in self.channel_chips:
            chip.toggled.connect(self._on_channel_chip_toggled)
        self.preset_4ch_btn.clicked.connect(self._apply_preset_4ch)
        self.stacked_mode_btn.clicked.connect(self._select_stacked_layout)
        self.overlay_mode_btn.clicked.connect(self._select_overlay_layout)
        self.per_ch_scale_btn.toggled.connect(self.monitor.set_per_channel_scale)

        self.all_btn.clicked.connect(self._reset_all_channels)
        self.prev_ch_btn.clicked.connect(self._step_prev_channel)
        self.focus_ch_btn.clicked.connect(self._step_next_channel)
        self.monitor.channel_focus_changed.connect(self._sync_compare_controls)
        self.monitor.visible_channels_changed.connect(self._sync_compare_controls)
        self.monitor.compare_layout_changed.connect(self._sync_compare_controls)
        self.monitor.per_channel_scale_changed.connect(self._sync_compare_controls)
        self._sync_compare_controls()

        self._source = source
        self._cleaned_up = False
        source.processing_changed.connect(self._sync_processing)
        source.acquisition_active_changed.connect(self.monitor.set_acquisition_active)
        source.preview_active_changed.connect(self.monitor.set_preview_active)
        source.empty_message_changed.connect(self.monitor.set_empty_message)
        source.refresh_hz_changed.connect(self.monitor.set_refresh_hz)
        source.preprocessing_enabled_changed.connect(self.monitor.set_preprocessing_enabled)

    def _apply_preset_4ch(self) -> None:
        self.set_compared_channels([0, 1, 2, 3])

    def _select_stacked_layout(self) -> None:
        self.monitor.set_compare_layout("stacked")

    def _select_overlay_layout(self) -> None:
        self.monitor.set_compare_layout("overlay")

    def _step_prev_channel(self) -> None:
        self.monitor.step_focused_channel(-1)

    def _step_next_channel(self) -> None:
        self.monitor.step_focused_channel(1)

    def set_compared_channels(self, channels: list[int] | tuple[int, ...] | None) -> None:
        """Select a channel subset for comparison (or None/all-16 for default overview)."""
        if channels is None:
            self._reset_all_channels()
            return
        unique = sorted({int(ch) for ch in channels})
        if not unique or len(unique) >= self.monitor.channels:
            self._reset_all_channels()
            return
        self.monitor.set_visible_channels(unique)

    def _reset_all_channels(self) -> None:
        self.monitor.set_compare_layout("stacked")
        self.monitor.set_per_channel_scale(False)
        self.monitor.set_visible_channels(None)
        self.monitor.set_focused_channel(None)

    def _on_channel_chip_toggled(self, _checked: bool) -> None:
        selected = [idx for idx, chip in enumerate(self.channel_chips) if chip.isChecked()]
        if not selected or len(selected) >= self.monitor.channels:
            self._reset_all_channels()
        else:
            self.monitor.set_visible_channels(selected)

    @Slot(str, bool)
    def _sync_processing(self, mode: str, normalized: bool) -> None:
        self.monitor.set_rectify_mode(mode)
        self.monitor.set_signal_normalized(normalized)

    def _sync_compare_controls(self, *_args: object) -> None:
        ch = self.monitor.focused_channel
        vis = self.monitor.visible_channels
        layout = self.monitor.compare_layout
        per_ch = self.monitor.per_channel_scale

        vis_set = set(vis) if vis is not None else set()
        for idx, chip in enumerate(self.channel_chips):
            chip.blockSignals(True)
            chip.setChecked(idx in vis_set)
            chip.blockSignals(False)

        self.stacked_mode_btn.blockSignals(True)
        self.overlay_mode_btn.blockSignals(True)
        self.per_ch_scale_btn.blockSignals(True)
        self.stacked_mode_btn.setChecked(layout == "stacked")
        self.overlay_mode_btn.setChecked(layout == "overlay")
        self.per_ch_scale_btn.setChecked(per_ch)
        self.stacked_mode_btn.blockSignals(False)
        self.overlay_mode_btn.blockSignals(False)
        self.per_ch_scale_btn.blockSignals(False)

        multi_active = ch is None and (vis is None or len(vis) >= 2)
        self.stacked_mode_btn.setEnabled(multi_active)
        self.overlay_mode_btn.setEnabled(multi_active)
        self.per_ch_scale_btn.setEnabled(multi_active and layout == "stacked")

        self.prev_ch_btn.setVisible(ch is not None)
        if ch is not None:
            self.view_pill.set_status(f"单通道放大 · CH{ch + 1:02d}", "accent")
            self.all_btn.setEnabled(True)
            self.focus_ch_btn.setText("下一通道 ▶")
        elif vis is not None:
            if len(vis) == 1:
                self.view_pill.set_status(f"单通道对比 · CH{vis[0] + 1:02d}", "accent")
            else:
                mode_text = "同轴叠加" if layout == "overlay" else "分行对比"
                self.view_pill.set_status(f"对比 {len(vis)} 通道 · {mode_text}", "accent")
            self.all_btn.setEnabled(True)
            self.focus_ch_btn.setText("放大 CH01")
        else:
            mode_suffix = " · 同轴叠加" if layout == "overlay" else ""
            self.view_pill.set_status(f"16 通道总览{mode_suffix}", "neutral")
            self.all_btn.setEnabled(layout == "overlay")
            self.focus_ch_btn.setText("放大 CH01")

    def _cleanup(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        for signal, slot in (
            (self._source.processing_changed, self._sync_processing),
            (self._source.acquisition_active_changed, self.monitor.set_acquisition_active),
            (self._source.preview_active_changed, self.monitor.set_preview_active),
            (self._source.empty_message_changed, self.monitor.set_empty_message),
            (self._source.refresh_hz_changed, self.monitor.set_refresh_hz),
            (self._source.preprocessing_enabled_changed, self.monitor.set_preprocessing_enabled),
        ):
            try:
                signal.disconnect(slot)
            except RuntimeError:
                pass  # The source may already have been destroyed by its parent.
        self.monitor.release_history()
        self.closed.emit()

    def done(self, result: int) -> None:
        self._cleanup()
        super().done(result)

    def accept(self) -> None:
        self.done(QDialog.DialogCode.Accepted)

    def reject(self) -> None:
        self.done(QDialog.DialogCode.Rejected)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._cleanup()
        super().closeEvent(event)


class EmgMainWindow(QMainWindow):
    """Native workbench with aspect-fitted video, scaled EMG, and on-demand drawer."""

    changed = Signal()
    closing = Signal()
    camera_display_visibility_changed = Signal(bool)

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        startup_started = time.perf_counter()
        self.config = config or AppConfig()
        app = QApplication.instance()
        font = QFont(app.font())
        font.setFamilies(APP_FONT_FAMILIES)
        self.close_deferred = False
        self._focus_target = "none"
        self._drawer_overlay = False
        self._syncing_drawer_tabs = False
        self._emg_zoom_dialog: EmgZoomDialog | None = None
        self._session_panel: SessionManagementPanel | None = None
        self._session_page_layout: QVBoxLayout | None = None
        self._restore_bridge = _CredentialRestoreBridge(self)
        self._restore_bridge.completed.connect(self._on_saved_session_restored)
        self._credential_restore_active = True
        self._credential_restore_finished = False
        self._credential_restore_cancel = threading.Event()
        self._credential_restore_tokens = None
        self._credential_restore_ignored_callbacks = 0
        self.setWindowTitle(f"EMG Desktop Acquisition Client v{__version__}")
        self.setMinimumSize(960, 600)
        self.resize(1380, 840)
        self.setFont(font)
        self.ble_panel = BleDevicePanel(self.config.emg)
        self.processing_panel = EmgProcessingPanel(self.config.emg)
        self.camera_panel = CameraVisionPanel(self.config.vision)
        self.task_panel = CollectionTaskPanel(
            self.config.discrete,
            collection_mode=self.config.collection_mode,
            emg_only_auto_resume=self.config.emg_only_auto_resume_on_disconnect,
        )
        self.cloud_client = AuthClient(
            self.config.cloud.base_url,
            device_label=self.config.cloud.device_label,
        )
        self.cloud_upload_manager = CloudUploadManager(
            self.cloud_client,
            SessionLedger(self.config.data_root_dir),
            chunk_size=self.config.cloud.chunk_size_bytes,
            max_concurrent_uploads=self.config.cloud.max_concurrent_uploads,
        )
        self.account_controller = AccountController(self.cloud_client, self)
        self.account_controller.changed.connect(self._sync_account_state)
        self.ble_panel.sampling_changed.connect(self._on_sampling_changed)
        self.ble_panel.changed.connect(self.changed)
        self.processing_panel.update_requested.connect(self._on_processing_updated)
        self.camera_panel.changed.connect(self.changed)
        self.task_panel.changed.connect(self.changed)

        central = QWidget(self)
        central.setObjectName("workspace")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.pages = QStackedWidget()
        layout.addWidget(self._make_header())

        self.notice_banner = ActionBanner(self)
        self.notice = self.notice_banner.label
        layout.addWidget(self.notice_banner)

        # Persistent disconnect warning banner for emg_only auto-resume (DEC-024/026).
        self.disconnect_banner = ActionBanner(self)
        self.disconnect_banner.setObjectName("disconnectWarningBanner")
        self.disconnect_banner.dismiss_button.hide()
        layout.addWidget(self.disconnect_banner)

        self.workbench_page = self._make_workbench()
        self.pages.addWidget(self.workbench_page)

        management = QWidget()
        management_layout = QVBoxLayout(management)
        management_layout.setContentsMargins(16, 14, 16, 14)
        management_layout.setSpacing(10)
        mgmt_header = QHBoxLayout()
        mgmt_header.addWidget(_label("实验数据管理", "pageTitle"))
        mgmt_header.addStretch(1)
        mgmt_header.addWidget(_label(f"存储目录  {self.config.data_root_dir}", "muted"))
        management_layout.addLayout(mgmt_header)
        self._session_page_layout = management_layout
        self.pages.currentChanged.connect(self._on_page_changed)
        self.pages.addWidget(management)

        layout.addWidget(self.pages, 1)
        self.setCentralWidget(central)

        self._drawer_shortcut = QShortcut(QKeySequence("Ctrl+Shift+D"), self)
        self._drawer_shortcut.activated.connect(self._on_drawer_shortcut)
        self._tab1_shortcut = QShortcut(QKeySequence("Ctrl+1"), self)
        self._tab1_shortcut.activated.connect(lambda: self._select_page(0))
        self._tab2_shortcut = QShortcut(QKeySequence("Ctrl+2"), self)
        self._tab2_shortcut.activated.connect(lambda: self._select_page(1))

        self.apply_theme(self.config.gui.theme)
        self._toggle_drawer(False)
        self.task_panel.mode_changed.connect(self._on_collection_mode_changed)
        self.task_panel.emg_only_auto_resume.toggled.connect(self._on_emg_only_auto_resume_toggled)
        self._apply_collection_mode_layout(self.config.collection_mode)
        _LOG.info("Workbench shell constructed in %.1f ms", (
            time.perf_counter() - startup_started
        ) * 1000)
        QTimer.singleShot(0, self._start_credential_restore)

    @property
    def session_panel(self) -> SessionManagementPanel:
        """Compatibility accessor; create the management surface only when requested."""
        return self.ensure_session_panel()

    @property
    def session_panel_created(self) -> bool:
        return self._session_panel is not None

    def ensure_session_panel(self) -> SessionManagementPanel:
        if self._session_panel is not None:
            return self._session_panel
        started = time.perf_counter()
        panel = SessionManagementPanel(
            self.config,
            parent=self.pages.widget(1),
            upload_manager=self.cloud_upload_manager,
            account_controller=self.account_controller,
        )
        panel.settings_changed.connect(self.changed)
        self._session_page_layout.addWidget(panel, 1)
        self._session_panel = panel
        if self._credential_restore_finished:
            self._apply_restored_session_status()
        panel.refresh()
        _LOG.info("Management panel constructed; background refresh queued in %.1f ms", (
            time.perf_counter() - started
        ) * 1000)
        return panel

    def refresh_session_panel_if_created(self, summary: dict | None = None) -> None:
        if self._session_panel is not None:
            if summary is not None:
                self._session_panel.accept_bundle_summary(summary)
            else:
                self._session_panel.refresh(discover=False)

    def shutdown_session_panel_if_created(self) -> None:
        if self._session_panel is not None:
            self._session_panel.shutdown()

    def _start_credential_restore(self) -> None:
        if (
            not self._credential_restore_active
            or self._credential_restore_finished
            or self._credential_restore_cancel.is_set()
        ):
            return
        started = time.perf_counter()
        bridge = self._restore_bridge
        client = self.cloud_client

        def restore() -> None:
            if self._credential_restore_cancel.is_set():
                return
            try:
                result, error = client.load_saved_session(), None
            except Exception as exc:  # the optional keyring backend may be unavailable
                result, error = None, type(exc).__name__
            if self._credential_restore_cancel.is_set():
                return
            try:
                bridge.completed.emit(result, (error, started))
            except RuntimeError:
                # The parent window may have been destroyed while the keyring blocked.
                return

        threading.Thread(target=restore, name="emg-keyring-restore", daemon=True).start()

    @Slot(object, object)
    def _on_saved_session_restored(self, tokens, details) -> None:
        error, started = details
        if self._credential_restore_finished:
            self._credential_restore_ignored_callbacks += 1
            return
        if not self._credential_restore_active:
            self._credential_restore_ignored_callbacks += 1
            return
        self._credential_restore_finished = True
        self._credential_restore_tokens = tokens
        if error:
            _LOG.debug("Saved credential restore unavailable (%s)", error)
        _LOG.info("Saved credential restore completed in %.1f ms", (
            time.perf_counter() - started
        ) * 1000)
        self._apply_restored_session_status()
        # A manual login may have finished while this startup callback was queued.
        if tokens is not None and tokens is self.cloud_client.tokens:
            self.account_controller.restore_profile()

    def _apply_restored_session_status(self) -> None:
        self._sync_account_state()

    @Slot()
    def _sync_account_state(self) -> None:
        if not self._credential_restore_active:
            return
        profile = self.cloud_client.profile
        logged_in = bool(self.cloud_client.access_token)
        name = profile.display_name if profile else "研究员"
        # Keep the header compact; the complete name remains available on hover.
        metrics = self.account_button.fontMetrics()
        self.account_button.setText(
            metrics.elidedText(name, Qt.TextElideMode.ElideRight, 130)
            if logged_in else "登录 / 未登录"
        )
        self.account_button.setToolTip(
            f"账号中心 · {name}" if logged_in else "登录或在浏览器中注册"
        )
        if self._session_panel is not None:
            self._session_panel.sync_account_state()

    def _select_page(self, index: int) -> None:
        button = self._nav_group.button(index)
        if button is not None:
            button.setChecked(True)
        self.pages.setCurrentIndex(index)

    def _on_drawer_shortcut(self) -> None:
        if self.pages.currentIndex() == 0 and self.drawer_button.isVisible():
            self.drawer_button.click()

    def _on_page_changed(self, index: int) -> None:
        on_workbench = index == 0
        self.drawer_button.setVisible(on_workbench)
        self.drawer_button.setEnabled(on_workbench)
        self._drawer_shortcut.setEnabled(on_workbench)
        if index == 1:
            if self._session_panel is None:
                self.ensure_session_panel()
            else:
                self._session_panel.refresh(discover=False)
        self.camera_display_visibility_changed.emit(self.camera_display_visible)

    @property
    def camera_display_visible(self) -> bool:
        return (
            self.pages.currentIndex() == 0
            and self._focus_target != "emg"
            and self.config.collection_mode != "emg_only"
        )

    def _on_emg_only_auto_resume_toggled(self, checked: bool) -> None:
        self.config.emg_only_auto_resume_on_disconnect = bool(
            checked and self.config.collection_mode == "emg_only"
        )

    def _on_collection_mode_changed(self, mode: str) -> None:
        self.config.collection_mode = mode
        if mode != "emg_only":
            self.config.emg_only_auto_resume_on_disconnect = False
        else:
            self.config.emg_only_auto_resume_on_disconnect = bool(
                self.task_panel.emg_only_auto_resume.isChecked()
            )
        self._apply_collection_mode_layout(mode)

    def _apply_collection_mode_layout(self, mode: str) -> None:
        is_emg_only = mode == "emg_only"
        if is_emg_only:
            self.camera_pane.hide()
            self.waveform_pane.show()
            self.emg_focus_button.hide()
        else:
            self.emg_focus_button.show()
            self._set_focus_mode(self._focus_target)
        self.vision_badge.setVisible(not is_emg_only)
        for key in ("camera", "motion"):
            if key in self._drawer_tabs:
                self._drawer_tabs[key].setVisible(not is_emg_only)
            if key in self._drawer_sections:
                self._drawer_sections[key].setVisible(not is_emg_only)
        if is_emg_only:
            hidden_checked = any(
                self._drawer_tabs[k].isChecked()
                for k in ("camera", "motion")
                if k in self._drawer_tabs
            )
            visible_expanded = any(
                self._drawer_sections[k].expanded
                for k in ("ble", "processing", "task")
                if k in self._drawer_sections
            )
            if hidden_checked or not visible_expanded:
                self._select_drawer_section("ble", reveal_drawer=False)
        self._layout_drawer()
        self.camera_display_visibility_changed.emit(self.camera_display_visible)

    def set_disconnect_warning(self, text: str) -> None:
        """Show or clear the persistent disconnect warning banner (DEC-024/026)."""
        self.disconnect_banner.set_message(text, tone="danger")

    def _on_sampling_changed(self) -> None:
        emg = self.config.emg
        self.processing_panel.refresh_sampling()
        raw_rate = emg.sample_rate_hz
        std_rate = emg.effective_sample_rate_hz
        if self.waveform_monitor.model.raw_sample_rate_hz != raw_rate:
            # Hardware sample rate changed: clear both rings and update rates.
            self.waveform_monitor.clear()
            self.waveform_monitor.model.set_raw_sample_rate(raw_rate)
            self.waveform_monitor.set_sample_rate(std_rate)
        elif self.waveform_monitor.sample_rate_hz != std_rate:
            # Only output grid changed: keep raw-arrival history intact.
            self.waveform_monitor.model.clear_std()
            self.waveform_monitor.set_sample_rate(std_rate)
        # Lowering the grid may have disabled the last active notch.
        self.waveform_monitor.set_preprocessing_enabled(self.processing_panel.preprocessing_enabled)
        self.emg_quality.set_config(emg)
        self._refresh_filter_warning()

    def _on_processing_updated(self, payload: dict) -> None:
        self._refresh_filter_warning()
        self.waveform_monitor.set_rectify_mode(payload["pipeline_config"]["rectify_mode"])
        self.waveform_monitor.set_signal_normalized(bool(self.config.emg.enable_normalize))
        self.waveform_monitor.set_preprocessing_enabled(self.processing_panel.preprocessing_enabled)
        self.changed.emit()

    def set_waveform_refresh_hz(self, refresh_hz: int) -> None:
        """Apply a new waveform refresh rate (Hz) to config, main view, and zoom dialog."""
        hz = int(refresh_hz)
        old = self.config.gui.waveform_refresh_hz
        self.config.gui.waveform_refresh_hz = hz
        try:
            self.config.gui.validate()
        except Exception:
            self.config.gui.waveform_refresh_hz = old
            raise
        self.waveform_monitor.set_refresh_hz(hz)
        self.changed.emit()

    def _refresh_filter_warning(self) -> None:
        # Formal 1.2.1 removes passthrough; keep attribute hidden for compatibility.
        self.filter_warning.setVisible(False)

    def _make_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("workbenchHeader")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(16, 8, 16, 8)
        layout.setSpacing(10)

        self.header_label = _label("EMG 采集工作台", "heading")
        layout.addWidget(self.header_label)

        # Inline segmented primary navigation (frees horizontal space vs a permanent left rail)
        self._nav_group = QButtonGroup(header)
        for index, label in enumerate(("实时采集", "实验数据")):
            btn = QPushButton(label)
            btn.setProperty("role", "navTab")
            btn.setCheckable(True)
            self._nav_group.addButton(btn, index)
            layout.addWidget(btn)
        self._nav_group.button(0).setChecked(True)
        self._nav_group.idClicked.connect(self.pages.setCurrentIndex)

        layout.addStretch(1)

        self.session_badge = StatusPill("待采集")
        self.source_badge = StatusPill()
        self.source_badge.set_clickable(True, "点击打开 EMG 设备设置")
        self.source_badge.clicked.connect(lambda: self.open_drawer_section("ble"))
        self.set_source_badge()
        self.emg_badge = MetricBadge("EMG 到达率")
        self.emg_badge.set_clickable(True, "点击定位至设备与链路诊断区域")
        self.emg_badge.clicked.connect(self.open_emg_diagnostics)
        self.vision_badge = MetricBadge("相机")
        self.vision_badge.set_clickable(True, "点击打开摄像头与视觉设置")
        self.vision_badge.clicked.connect(lambda: self.open_drawer_section("camera"))
        self.drop_badge = MetricBadge("写队列丢样")
        self.drop_badge.hide()

        self.drawer_button = QPushButton("展开参数")
        self.drawer_button.setCheckable(True)
        self.drawer_button.setChecked(False)
        self.drawer_button.setToolTip("展开或收起设备与参数面板 (Ctrl+Shift+D)")
        self.drawer_button.toggled.connect(self._toggle_drawer)

        self.account_button = QPushButton("登录 / 未登录")
        self.account_button.setProperty("role", "ghost")
        self.account_button.setAccessibleName("平台账号")
        self.account_button.clicked.connect(self.account_controller.open)

        self.theme_button = QPushButton()
        self.theme_button.setProperty("role", "ghost")
        self.theme_button.clicked.connect(self._toggle_theme)

        for item in (
            self.session_badge,
            self.source_badge,
            self.emg_badge,
            self.vision_badge,
            self.drop_badge,
            self.drawer_button,
            self.theme_button,
            self.account_button,
        ):
            layout.addWidget(item)
        self.ble_panel.changed.connect(self.set_source_badge)
        return header

    def _make_workbench(self) -> QWidget:
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(10)
        root.addWidget(self.task_panel.task_bar)
        self.emg_quality = EmgQualityStatus(self.config.emg)
        self.emg_quality.diagnostics_requested.connect(self.open_emg_diagnostics)
        root.addWidget(self.emg_quality)
        self.filter_warning = QLabel(
            "透传时，无线丢帧会使采样间隔不均，导致频域滤波失真。"
            "可关闭带通和陷波，或启用重采样并将目标记录采样率设为硬件标称值（1:1）。"
        )
        self.filter_warning.setProperty("role", "banner")
        self.filter_warning.setProperty("tone", "warning")
        self.filter_warning.setWordWrap(True)
        self.filter_warning.setMargin(8)
        root.addWidget(self.filter_warning)
        self._refresh_filter_warning()

        self._workbench_body = QWidget()
        self._workbench_body.installEventFilter(self)
        self._body_layout = QHBoxLayout(self._workbench_body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(12)

        self.monitor_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.monitor_splitter.setChildrenCollapsible(False)
        self.monitor_splitter.setHandleWidth(5)

        # Left Monitor Pane: 16-Channel EMG Waveform
        self.waveform_pane = QFrame()
        self.waveform_pane.setProperty("role", "monitorPane")
        wf_layout = QVBoxLayout(self.waveform_pane)
        wf_layout.setContentsMargins(10, 6, 10, 8)
        wf_layout.setSpacing(0)
        self.waveform_subtitle = _label("16 通道", "muted")
        self.waveform_subtitle.setParent(self.waveform_pane)
        self.waveform_subtitle.hide()
        self.emg_popout_button = QPushButton("放大窗口")
        self.emg_popout_button.setProperty("role", "compactGhost")
        self.emg_popout_button.setToolTip("打开独立可最大化 EMG 放大窗口（不遮挡右侧摄像头画面）")
        self.emg_popout_button.clicked.connect(lambda: self.open_emg_zoom_dialog())
        self.emg_focus_button = QPushButton("聚焦波形")
        self.emg_focus_button.setProperty("role", "compactGhost")
        self.emg_focus_button.setCheckable(True)
        self.emg_focus_button.toggled.connect(
            lambda checked: self._set_focus_mode("emg" if checked else "none")
        )

        self.waveform_monitor = EmgWaveformMonitor(
            sample_rate_hz=self.config.emg.effective_sample_rate_hz,
            raw_sample_rate_hz=self.config.emg.sample_rate_hz,
            refresh_hz=self.config.gui.waveform_refresh_hz,
            header_title="EMG 波形",
        )
        self.waveform_monitor.add_header_action(self.emg_popout_button)
        self.waveform_monitor.add_header_action(self.emg_focus_button)
        # Both waveform views share this history for the lifetime of the workbench.
        self.waveform_monitor.model.setParent(self)
        self.waveform_monitor.set_signal_normalized(bool(self.config.emg.enable_normalize))
        self.waveform_monitor.set_rectify_mode(
            self.config.emg.rectify_mode
            or ("full_wave" if self.config.emg.enable_rectify else "none")
        )
        self.waveform_monitor.set_preprocessing_enabled(self.processing_panel.preprocessing_enabled)
        self.waveform_monitor.channel_focus_changed.connect(
            lambda ch: self.waveform_subtitle.setText(
                "16 通道" if ch is None else f"CH{ch + 1:02d} · 单通道"
            )
        )
        wf_layout.addWidget(self.waveform_monitor, 1)
        self.monitor_splitter.addWidget(self.waveform_pane)

        # Right Monitor Pane: Aspect-Fitted Camera Stage + Live Action Feedback
        cam_header = QWidget()
        cam_hdr_layout = QHBoxLayout(cam_header)
        cam_hdr_layout.setContentsMargins(0, 0, 0, 0)
        cam_hdr_layout.setSpacing(8)
        cam_hdr_layout.addWidget(_label("摄像头监视", "monitorTitle"))
        self.camera_res_label = _ElidingLabel("")
        self.camera_res_label.setProperty("role", "muted")
        cam_hdr_layout.addWidget(self.camera_res_label, 1)
        self.camera_diag_toggle = QPushButton("诊断")
        self.camera_diag_toggle.setProperty("role", "compactGhost")
        self.camera_diag_toggle.setCheckable(True)
        cam_hdr_layout.addWidget(self.camera_diag_toggle)
        self.camera_focus_button = QPushButton("聚焦画面")
        self.camera_focus_button.setProperty("role", "compactGhost")
        self.camera_focus_button.setCheckable(True)
        self.camera_focus_button.toggled.connect(
            lambda checked: self._set_focus_mode("camera" if checked else "none")
        )
        cam_hdr_layout.addWidget(self.camera_focus_button)

        self.camera_monitor = CameraMonitor()
        self.camera_monitor.set_expected_resolution(
            self.config.vision.width, self.config.vision.height
        )
        self.camera_monitor.frame_dimensions_changed.connect(self._update_camera_res_label)
        self._update_camera_res_label()
        self.camera_stage = CameraViewportStage(self.camera_monitor)

        self.live_feedback_card = self._build_live_feedback_card()
        self.camera_monitor.mode_changed.connect(self._sync_live_motion_bar_visibility)
        self.task_panel.mode.currentIndexChanged.connect(self._sync_live_motion_bar_visibility)
        self._sync_live_motion_bar_visibility()
        self.camera_pane = _CameraMonitorPane(
            self.camera_stage, cam_header, self.live_feedback_card
        )
        self.monitor_splitter.addWidget(self.camera_pane)
        self.monitor_splitter.setStretchFactor(0, 58)
        self.monitor_splitter.setStretchFactor(1, 42)
        self._body_layout.addWidget(self.monitor_splitter, 1)

        # On-Demand Parameter Drawer
        self.drawer = self._build_drawer()
        self._body_layout.addWidget(self.drawer)
        root.addWidget(self._workbench_body, 1)
        return page

    def _sync_live_motion_bar_visibility(self) -> None:
        # MON-09: do not show fake 0.000 m/s speed when motion detection is inactive.
        mode = self.task_panel.mode.currentData()
        if mode == "discrete" or self.camera_monitor._mode == "discrete":
            self.live_motion_bar.setVisible(False)
        elif not getattr(self, "_motion_feedback_active", False):
            self.live_motion_bar.setVisible(False)
        else:
            self.live_motion_bar.setVisible(True)
        if hasattr(self, "camera_pane"):
            self.camera_pane._update_stage_geometry()

    def set_motion_feedback_active(self, active: bool) -> None:
        self._motion_feedback_active = bool(active)
        self._sync_live_motion_bar_visibility()

    def _build_live_feedback_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("role", "subtleCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        self.live_phase_label = QLabel("预览运行中；选择模式并连接设备后即可开始采集。")
        self.live_phase_label.setWordWrap(True)
        layout.addWidget(self.live_phase_label)

        self.live_motion_bar = QProgressBar()
        self.live_motion_bar.setRange(0, 100)
        self.live_motion_bar.setValue(0)
        self.live_motion_bar.setFormat("运动检测 · 0.000 m/s")
        layout.addWidget(self.live_motion_bar)

        self.camera_diag_label = QLabel("帧诊断：尚未接收帧")
        self.camera_diag_label.setProperty("role", "caption")
        self.camera_diag_label.setWordWrap(True)
        self.camera_diag_label.hide()
        self.camera_diag_toggle.toggled.connect(self.camera_diag_label.setVisible)
        layout.addWidget(self.camera_diag_label)
        return card

    def _build_drawer(self) -> QFrame:
        drawer = QFrame()
        drawer.setObjectName("parameterDrawer")
        drawer.setProperty("role", "surface")
        drawer.setFixedWidth(_DRAWER_WIDTH_PX)
        outer = QVBoxLayout(drawer)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        self._drawer_tabs: dict[str, QPushButton] = {}
        for key, title in (
            ("ble", "设备"),
            ("processing", "处理"),
            ("camera", "相机"),
            ("task", "任务"),
            ("motion", "调参"),
        ):
            tab = QPushButton(title)
            tab.setProperty("role", "compactGhost")
            tab.setCheckable(True)
            tab.clicked.connect(lambda _c=False, k=key: self.open_drawer_section(k))
            self._drawer_tabs[key] = tab
            hdr.addWidget(tab, 1)
        self._drawer_tabs["ble"].setChecked(True)
        outer.addLayout(hdr)

        self._drawer_scroll = QScrollArea()
        self._drawer_scroll.setWidgetResizable(True)
        stack = QWidget()
        stack.setObjectName("drawerStack")
        cards = QVBoxLayout(stack)
        cards.setContentsMargins(0, 0, 4, 0)
        cards.setSpacing(8)
        self._drawer_sections = {
            "ble": self.ble_panel,
            "processing": self.processing_panel,
            "camera": self.camera_panel,
            "task": self.task_panel,
            "motion": self.task_panel.motion_section,
        }
        # Only primary BLE setup starts expanded; secondary panels open cleanly on demand.
        self.ble_panel.set_expanded(True)
        self.processing_panel.set_expanded(False)
        self.camera_panel.set_expanded(False)
        self.task_panel.set_expanded(False)
        self.task_panel.motion_section.set_expanded(False)
        for key, panel in self._drawer_sections.items():
            panel.toggled.connect(
                lambda expanded, k=key: self._on_drawer_section_toggled(k, expanded)
            )
            cards.addWidget(panel)
        cards.addStretch(1)
        self._drawer_scroll.setWidget(stack)
        outer.addWidget(self._drawer_scroll, 1)
        return drawer

    def _on_drawer_section_toggled(self, key: str, expanded: bool) -> None:
        if self._syncing_drawer_tabs:
            return
        if expanded:
            if not self._drawer_tabs[key].isHidden():
                for tab_key, tab in self._drawer_tabs.items():
                    tab.setChecked(tab_key == key)
            return
        if self._drawer_tabs[key].isChecked():
            fallback = next(
                (
                    k
                    for k, sec in self._drawer_sections.items()
                    if sec.expanded and not self._drawer_tabs[k].isHidden()
                ),
                None,
            )
            for tab_key, tab in self._drawer_tabs.items():
                tab.setChecked(tab_key == fallback)

    def _select_drawer_section(self, key: str, *, reveal_drawer: bool) -> None:
        if self.config.collection_mode == "emg_only" and key in ("camera", "motion"):
            key = "ble"
        if reveal_drawer:
            if self.pages.currentIndex() != 0:
                self._select_page(0)
            if not self.drawer_button.isChecked():
                self.drawer_button.setChecked(True)
        for tab_key, tab in self._drawer_tabs.items():
            tab.setChecked(tab_key == key)
        target = self._drawer_sections.get(key)
        if target is None:
            return
        self._syncing_drawer_tabs = True
        try:
            for sec_key, sec in self._drawer_sections.items():
                sec.set_expanded(sec_key == key)
        finally:
            self._syncing_drawer_tabs = False
        if reveal_drawer or self.drawer.isVisible():
            self._drawer_scroll.ensureWidgetVisible(target)

    def open_emg_diagnostics(self) -> None:
        """MON-12: Clicking EMG arrival badge navigates to device & link diagnostics."""
        self.open_drawer_section("ble")
        self.ble_panel.diagnostics_section.set_expanded(True)
        self._drawer_scroll.ensureWidgetVisible(self.ble_panel.diagnostics_section)

    def open_drawer_section(self, key: str) -> None:
        self._select_drawer_section(key, reveal_drawer=True)

    def _set_focus_mode(self, mode: str) -> None:
        self._focus_target = mode
        with (
            QSignalBlocker(self.emg_focus_button),
            QSignalBlocker(self.camera_focus_button),
        ):
            if mode == "emg":
                self.waveform_pane.show()
                self.camera_pane.hide()
                self.camera_pane.set_focus_mode(False)
                self.emg_focus_button.setText("返回总览")
                self.camera_focus_button.setText("聚焦画面")
                self.emg_focus_button.setChecked(True)
                self.camera_focus_button.setChecked(False)
            elif mode == "camera":
                self.waveform_pane.hide()
                self.camera_pane.show()
                self.camera_pane.set_focus_mode(True)
                self.camera_focus_button.setText("返回总览")
                self.emg_focus_button.setText("聚焦波形")
                self.emg_focus_button.setChecked(False)
                self.camera_focus_button.setChecked(True)
            else:
                self.waveform_pane.show()
                self.camera_pane.show()
                self.camera_pane.set_focus_mode(False)
                self.emg_focus_button.setText("聚焦波形")
                self.camera_focus_button.setText("聚焦画面")
                self.emg_focus_button.setChecked(False)
                self.camera_focus_button.setChecked(False)
        self._layout_drawer()
        self.camera_display_visibility_changed.emit(self.camera_display_visible)

    def _effective_dock_breakpoint(self) -> int:
        single_monitor = (
            self.config.collection_mode == "emg_only" or self._focus_target != "none"
        )
        return (
            _SINGLE_MONITOR_DOCK_BREAKPOINT_PX
            if single_monitor
            else _DUAL_MONITOR_DOCK_BREAKPOINT_PX
        )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self._workbench_body and event.type() == QEvent.Type.Resize:
            self._layout_drawer()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if (
            event.key() == Qt.Key.Key_Escape
            and self._drawer_overlay
            and self.drawer.isVisible()
        ):
            self.drawer_button.setChecked(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._layout_drawer()

    def _layout_drawer(self) -> None:
        narrow = self.width() < self._effective_dock_breakpoint()
        visible = self.drawer_button.isChecked()
        mode_changed = False
        if narrow and not self._drawer_overlay:
            self._drawer_overlay = True
            self._body_layout.removeWidget(self.drawer)
            if self.drawer.parentWidget() is not self._workbench_body:
                self.drawer.setParent(self._workbench_body)
            self._body_layout.activate()
            mode_changed = True
        elif not narrow and self._drawer_overlay:
            self._drawer_overlay = False
            if self.drawer.parentWidget() is not self._workbench_body:
                self.drawer.setParent(self._workbench_body)
            self._body_layout.addWidget(self.drawer)
            self._body_layout.activate()
            mode_changed = True
        if self.drawer.property("overlay") != self._drawer_overlay:
            self.drawer.setProperty("overlay", self._drawer_overlay)
            self.drawer.style().unpolish(self.drawer)
            self.drawer.style().polish(self.drawer)
        if mode_changed or self.drawer.isVisible() != visible:
            self.drawer.setVisible(visible)
        if self._drawer_overlay:
            drawer_w = min(_DRAWER_WIDTH_PX, max(280, self._workbench_body.width() - 48))
            self.drawer.setFixedWidth(drawer_w)
            self.drawer.setGeometry(
                max(0, self._workbench_body.width() - drawer_w),
                0,
                drawer_w,
                max(200, self._workbench_body.height()),
            )
            if self.drawer.isVisible():
                self.drawer.raise_()
        else:
            self.drawer.setFixedWidth(_DRAWER_WIDTH_PX)

    def set_source_badge(self) -> None:
        mock = self.config.emg.source_kind == "mock"
        self.source_badge.set_status(
            "Mock 源" if mock else "BLE 腕带",
            "mock" if mock else "neutral",
        )

    def show_notice(
        self,
        text: str,
        *,
        error: bool = False,
        tone: str | None = None,
        action_label: str | None = None,
    ) -> None:
        effective_tone = tone or ("danger" if error else "neutral")
        self.notice.setToolTip("")
        self.notice_banner.set_message(text, tone=effective_tone, action_label=action_label)

    def _toggle_drawer(self, expanded: bool) -> None:
        self.drawer.setVisible(expanded)
        self.drawer_button.setText("收起参数" if expanded else "展开参数")
        self._layout_drawer()

    def _toggle_theme(self) -> None:
        self.apply_theme("light" if self.config.gui.theme == "dark" else "dark")
        self.changed.emit()

    def _update_camera_res_label(self, width: int | None = None, height: int | None = None) -> None:
        cap_w, cap_h = self.config.vision.width, self.config.vision.height
        prev_dims = (
            (int(width), int(height))
            if width and height
            else self.camera_monitor.preview_resolution
        )
        state_lbl = {
            "streaming": "采集中",
            "ready": "预览中",
            "preloading": "预加载中",
            "waiting_frame": "等待首帧",
            "unavailable": "不可用",
            "error": "预览失败",
        }.get(self.camera_monitor.camera_state, "等待首帧")
        if prev_dims is None:
            text = f"采集 {cap_w}×{cap_h} · {state_lbl}"
            tooltip = f"采集分辨率 {cap_w}×{cap_h} · 预览待首帧 · 状态：{state_lbl}"
        elif prev_dims == (cap_w, cap_h):
            text = f"采集 {cap_w}×{cap_h} · {state_lbl}"
            tooltip = f"采集与预览分辨率 {cap_w}×{cap_h}（未缩放）· 状态：{state_lbl}"
        else:
            prev_w, prev_h = prev_dims
            text = f"采集 {cap_w}×{cap_h}（预览 {prev_w}×{prev_h}）· {state_lbl}"
            tooltip = (
                f"采集分辨率 {cap_w}×{cap_h} · 预览分辨率 {prev_w}×{prev_h} · 状态：{state_lbl}"
            )
        self.camera_res_label.setText(text)
        self.camera_res_label.setToolTip(tooltip)

    def open_emg_zoom_dialog(self, channel: int | None = None) -> EmgZoomDialog:
        """Open or focus the standalone maximizable EMG monitor window."""
        if self._emg_zoom_dialog is None:
            dlg = EmgZoomDialog(self.waveform_monitor, self)
            dlg.closed.connect(self._on_emg_zoom_closed)
            self._emg_zoom_dialog = dlg
        if channel is not None:
            self._emg_zoom_dialog.monitor.set_focused_channel(channel)
        self._emg_zoom_dialog.show()
        self._emg_zoom_dialog.raise_()
        self._emg_zoom_dialog.activateWindow()
        return self._emg_zoom_dialog

    def _on_emg_zoom_closed(self) -> None:
        dlg = self._emg_zoom_dialog
        self._emg_zoom_dialog = None
        if dlg is not None:
            dlg.deleteLater()

    def apply_theme(self, theme: str) -> None:
        if theme not in ("light", "dark"):
            raise ConfigValidationError(f"Unknown GUI theme {theme!r}")
        self.config.gui.theme = theme
        apply_application_theme(QApplication.instance(), theme)
        self.camera_monitor.set_theme(theme)
        self.waveform_monitor.set_theme(theme)
        if self._emg_zoom_dialog is not None:
            self._emg_zoom_dialog.monitor.set_theme(theme)
        self.theme_button.setText("深色主题" if theme == "light" else "浅色主题")

    def styleSheet(self) -> str:  # noqa: N802
        """Keep QWidget's historical accessor aligned with the application theme."""
        app = QApplication.instance()
        return app.styleSheet() if app is not None else super().styleSheet()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._credential_restore_active = False
        self._credential_restore_cancel.set()
        self.account_controller.shutdown()
        self.closing.emit()
        if self.close_deferred:
            event.ignore()
        else:
            if self._emg_zoom_dialog is not None:
                self._emg_zoom_dialog.close()
            self.shutdown_session_panel_if_created()
            self.cloud_upload_manager.shutdown()
            super().closeEvent(event)


def run_offscreen_smoke(config: AppConfig | None = None) -> dict[str, object]:
    """Create and render the window without starting acquisition workers."""
    app = QApplication.instance()
    created_app = app is None
    if app is None:
        app = QApplication([])
    window = EmgMainWindow(config=config)
    window._credential_restore_active = False  # Offline smoke never contacts the platform.
    window.show()
    app.processEvents()
    snapshot = {
        "window_title": window.windowTitle(),
        "theme": window.config.gui.theme,
        "is_visible": window.isVisible(),
        "platform_name": app.platformName(),
    }
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    app.processEvents()
    if created_app:
        app.quit()
    return snapshot
