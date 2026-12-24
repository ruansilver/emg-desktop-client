"""S024 regression tests: discrete drawer overflow, wheel time zoom, and UI subtraction."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStyle,
    QStyleOptionSpinBox,
    QWidget,
)

from emg_client.config.models import AppConfig, EmgResamplerConfig
from emg_client.emg.contracts import EmgBatch
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.components import MetricBadge, StatusPill
from emg_client.platform_adapters.clock import host_monotonic_ns


@pytest.fixture
def qapp(monkeypatch: pytest.MonkeyPatch) -> QApplication:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import bleak
    import cv2

    def _forbid_hw(*_args, **_kwargs):
        raise AssertionError("S024 GUI tests must not invoke real BLE or camera hardware")

    monkeypatch.setattr(bleak, "BleakScanner", _forbid_hw)
    monkeypatch.setattr(bleak, "BleakClient", _forbid_hw)
    monkeypatch.setattr(cv2, "VideoCapture", _forbid_hw)
    return QApplication.instance() or QApplication([])


@pytest.fixture
def workbench(tmp_path: Path, qapp: QApplication) -> Iterator[EmgMainWindow]:
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.emg.sample_rate_hz = 2000  # Match the synthetic 2 kHz waveform batches.
    cfg.emg.resampler = EmgResamplerConfig(target_sample_rate_hz=2000)
    win = EmgMainWindow(cfg)
    win.show()
    qapp.processEvents()
    yield win
    win.cloud_upload_manager.shutdown()
    win.session_panel.shutdown()
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(win, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def _emg_batch(seq: int, n: int = 2000, amp: float = 120.0) -> EmgBatch:
    t = np.linspace(0, n / 2000.0, n, endpoint=False)
    raw = np.tile((amp * np.sin(2 * np.pi * 25 * t))[:, None], (1, 16))
    return EmgBatch(
        source_kind="mock",
        device_id="mock:emg",
        seq_start=seq,
        t_host_mono_ns=np.arange(n, dtype=np.int64) * 500_000 + host_monotonic_ns(),
        t_device_s=np.arange(seq, seq + n, dtype=np.float64) / 2000.0,
        raw_uv=raw,
        filtered_uv=raw * 0.8,
    )


def _send_wheel(
    widget: QWidget,
    delta_y: int,
    *,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    pixel_y: int = 0,
) -> None:
    local = QPointF(widget.width() / 2.0, widget.height() / 2.0)
    global_pt = QPointF(widget.mapToGlobal(local.toPoint()))
    event = QWheelEvent(
        local,
        global_pt,
        QPoint(0, pixel_y),
        QPoint(0, delta_y),
        Qt.MouseButton.NoButton,
        modifiers,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)


@pytest.mark.parametrize("win_size", [(1380, 840), (1280, 720), (960, 600)])
def test_discrete_mode_drawer_has_no_horizontal_overflow_or_clipped_controls(
    workbench: EmgMainWindow, qapp: QApplication, win_size: tuple[int, int]
) -> None:
    workbench.resize(*win_size)
    workbench.ble_panel.source.setCurrentIndex(workbench.ble_panel.source.findData("ble"))
    workbench.ble_panel.set_devices([
        {
            "device_id": "FA:05:9D:5C:23:C4",
            "name": "CQUT BCI LowPower Long Name Wristband",
            "rssi": -45,
            "recognition": "腕带服务",
        }
    ])
    workbench.task_panel.mode.setCurrentIndex(workbench.task_panel.mode.findData("discrete"))
    workbench.task_panel.trial_count.setValue(19)
    workbench.task_panel.generate_trials()
    workbench.open_drawer_section("task")
    workbench.task_panel.timing_section.set_expanded(True)
    workbench.task_panel.catalog_section.set_expanded(True)
    qapp.processEvents()

    scroll = workbench._drawer_scroll
    vp = scroll.viewport()
    content = scroll.widget()
    assert scroll.horizontalScrollBar().maximum() == 0
    assert content.width() <= vp.width()

    for widget in content.findChildren(QWidget):
        if not widget.isVisible():
            continue
        if isinstance(widget, (QPushButton, QComboBox, QSpinBox, QLineEdit, StatusPill)):
            tl = widget.mapTo(vp, QPoint(0, 0))
            br = widget.mapTo(vp, QPoint(widget.width() - 1, widget.height() - 1))
            assert tl.x() >= 0, f"{widget} clipped left: {tl.x()}"
            assert br.x() < vp.width(), f"{widget} clipped right: {br.x()} >= {vp.width()}"

    sb = workbench.task_panel.trial_count
    line_edit = sb.findChild(QLineEdit)
    assert line_edit is not None
    opt = QStyleOptionSpinBox()
    sb.initStyleOption(opt)
    up_rect = sb.style().subControlRect(
        QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxUp, sb
    )
    assert line_edit.geometry().right() <= up_rect.left()


def test_drawer_opens_cleanly_with_only_primary_section_expanded(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    workbench.task_panel.mode.setCurrentIndex(workbench.task_panel.mode.findData("discrete"))
    workbench.drawer_button.click()
    qapp.processEvents()

    assert workbench.drawer.isVisible()
    assert workbench.ble_panel.expanded
    assert not workbench.processing_panel.expanded
    assert not workbench.camera_panel.expanded
    assert not workbench.task_panel.expanded
    assert not workbench.task_panel.motion_section.expanded

    # Even if user manually expands every section at once in discrete mode, zero horizontal clip
    for sec in workbench._drawer_sections.values():
        sec.set_expanded(True)
    qapp.processEvents()
    assert workbench._drawer_scroll.horizontalScrollBar().maximum() == 0


def test_single_channel_wheel_zoom_focuses_recent_data_and_preserves_history(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    wf = workbench.waveform_monitor
    for i in range(6):
        wf.append_batch(_emg_batch(i * 2000, 2000, amp=150.0))
    wf.set_focused_channel(10)  # CH11
    wf.set_acquisition_active(False)
    wf._paint_if_needed()
    qapp.processEvents()

    assert wf.sample_count == 12_000
    assert wf._visible_count() == 12_000

    # Plain wheel up zooms in on most recent samples anchored at 0.0 s
    _send_wheel(wf.canvas, 120)
    qapp.processEvents()
    zoomed_1 = wf._visible_count()
    assert 0 < zoomed_1 < 12_000
    assert wf.sample_count == 12_000
    assert wf._visible_indices()[-1] == wf._ordered_indices()[-1]

    # Zoom deeper into sub-second recent detail (<= 200 samples = 100 ms)
    for _ in range(8):
        _send_wheel(wf.canvas, 120)
        qapp.processEvents()
    zoomed_deep = wf._visible_count()
    assert zoomed_deep <= 200
    assert wf.sample_count == 12_000
    assert "ms" in wf.sample_label.text()
    assert "/" in wf.sample_label.text()
    assert wf._visible_indices()[-1] == wf._ordered_indices()[-1]

    # Also works during active acquisition and inside EmgZoomDialog
    wf.set_acquisition_active(True)
    dlg = workbench.open_emg_zoom_dialog(10)
    qapp.processEvents()
    assert dlg.monitor._visible_count() == zoomed_deep
    _send_wheel(dlg.monitor.canvas, -120)
    qapp.processEvents()
    assert dlg.monitor._visible_count() > zoomed_deep

    # Ctrl+wheel still adjusts vertical amplitude without altering visible time slice
    before_time = wf._visible_count()
    before_scale = wf._fixed_scale
    _send_wheel(wf.canvas, 120, modifiers=Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert wf._visible_count() == before_time
    assert wf._fixed_scale is not None and wf._fixed_scale != before_scale

    # Wheel down returns cleanly all the way to full 6.0 s window
    for _ in range(12):
        _send_wheel(wf.canvas, -120)
        qapp.processEvents()
    assert wf._visible_count() == 12_000
    assert wf._view_seconds is None
    dlg.close()
    qapp.processEvents()


def test_wheel_zoom_on_short_buffer_immediately_zooms_in(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    wf = workbench.waveform_monitor
    wf.append_batch(_emg_batch(0, 2000, amp=120.0))  # 1.0 s buffered in 6.0 s ring
    wf.set_focused_channel(0)
    qapp.processEvents()
    assert wf._visible_count() == 2000

    _send_wheel(wf.canvas, 120)
    qapp.processEvents()
    assert wf._visible_count() < 2000


def test_duplicate_ui_entries_removed_and_all_capabilities_remain_reachable(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    # Redundant drawer-opener buttons below monitors and twin close button in drawer are removed
    wf_buttons = {btn.text() for btn in workbench.waveform_pane.findChildren(QPushButton)}
    assert "EMG 预处理" not in wf_buttons
    assert "离散试次设置" not in wf_buttons

    cam_buttons = {btn.text() for btn in workbench.camera_pane.findChildren(QPushButton)}
    assert "腕带设备" not in cam_buttons
    assert "摄像头设置" not in cam_buttons
    assert "动作调参" not in cam_buttons

    drawer_buttons = {btn.text() for btn in workbench.drawer.findChildren(QPushButton)}
    assert "收起" not in drawer_buttons

    assert not hasattr(workbench, "live_phase_pill")
    assert not hasattr(workbench, "live_hw_label")

    # MON-09: motion progress bar stays hidden while motion detection is inactive,
    # appears when continuous motion feedback is active, and hides in discrete mode.
    assert workbench.live_motion_bar.isHidden()
    workbench.set_motion_feedback_active(True)
    assert not workbench.live_motion_bar.isHidden()
    workbench.task_panel.mode.setCurrentIndex(workbench.task_panel.mode.findData("discrete"))
    qapp.processEvents()
    assert workbench.live_motion_bar.isHidden()
    workbench.task_panel.mode.setCurrentIndex(workbench.task_panel.mode.findData("continuous"))
    qapp.processEvents()
    assert not workbench.live_motion_bar.isHidden()

    # Header telemetry badges open authoritative drawer sections (MON-12: emg_badge -> ble diag).
    for badge, panel in (
        (workbench.source_badge, workbench.ble_panel),
        (workbench.emg_badge, workbench.ble_panel),
        (workbench.vision_badge, workbench.camera_panel),
    ):
        assert isinstance(badge, (StatusPill, MetricBadge))
        QTest.mouseClick(badge, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert workbench.drawer.isVisible()
        assert panel.expanded
    assert workbench.ble_panel.diagnostics_section.expanded

    # Task & motion remain reachable through drawer tabs & readiness CTA
    workbench.open_drawer_section("task")
    assert workbench.task_panel.expanded
    workbench.open_drawer_section("motion")
    assert workbench.task_panel.motion_section.expanded

    # Single authoritative toggle closes the drawer
    workbench.drawer_button.click()
    qapp.processEvents()
    assert workbench.drawer.isHidden()

    # Closing drawer & toggling discrete mode must not cause feedback card to overlap stage
    from emg_client.contracts.ipc import SharedMemoryPreviewHeader

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    workbench.camera_monitor.set_preview_frame(
        frame,
        SharedMemoryPreviewHeader(0, 1, 1_000_000_000, 1920, 1080, 3, frame.nbytes),
    )
    workbench.resize(1380, 840)
    workbench.open_drawer_section("task")
    qapp.processEvents()
    workbench.drawer_button.click()
    workbench.camera_monitor.set_mode("discrete")
    qapp.processEvents()
    assert (
        workbench.camera_stage.geometry().bottom()
        < workbench.live_feedback_card.geometry().top()
    )
    assert abs(workbench.camera_monitor.height() - workbench.camera_stage.height()) <= 2
