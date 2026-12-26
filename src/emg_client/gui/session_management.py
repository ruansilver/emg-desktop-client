"""Signal-driven local experiment management with versioned editor drafts."""

from __future__ import annotations

import copy
import json
import logging
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from emg_client.cloud.auth_client import ApiError
from emg_client.cloud.mirror_sync import MetadataConflict, MirrorSyncClient
from emg_client.cloud.upload_worker import (
    BatchUploadSubmission,
    CloudUploadManager,
    UploadFrozen,
    UploadResult,
    UploadTaskSnapshot,
)
from emg_client.config.models import AppConfig
from emg_client.gui.account_dialogs import AccountController
from emg_client.gui.components import CollapsibleSectionCard, FlowLayout, StatusPill
from emg_client.gui.session_inspector import SessionInspector
from emg_client.gui.session_model import (
    QUALITY_FILTER_OPTIONS,
    SessionTableModel,
    SessionTableView,
)
from emg_client.gui.session_model import format_bytes as _format_bytes
from emg_client.gui.session_tasks import SessionBackend
from emg_client.gui.task_coordinator import TaskMailbox, TaskSignals
from emg_client.storage.garbage_collector import UnpackedSessionInfo
from emg_client.storage.naming import format_local_datetime_tooltip
from emg_client.storage.sqlite_repo import LocalSessionRecord
from emg_client.storage.upload_eligibility import UploadEligibility, evaluate_ledger_record_fast

_LOG = logging.getLogger(__name__)


class SessionManagementPanel(QWidget):
    session_deleted = Signal(str)
    query_applied = Signal(int)
    task_finished = Signal(str)
    task_failed = Signal(str, str)
    settings_changed = Signal()

    def __init__(self, config: AppConfig, parent: QWidget | None = None,
                 upload_manager: CloudUploadManager | None = None,
                 account_controller: AccountController | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.upload_manager = upload_manager
        self._closed = False
        self._signals = TaskSignals(self)
        self._mailbox = TaskMailbox(self._signals)
        self.backend = SessionBackend(config, self._mailbox, upload_manager)
        self.ledger = self.backend.ledger
        self._signals.completed.connect(self._task_completed, Qt.ConnectionType.QueuedConnection)
        self._signals.failed.connect(self._task_failed, Qt.ConnectionType.QueuedConnection)
        self._signals.changed.connect(self._ledger_changed, Qt.ConnectionType.QueuedConnection)
        self.destroyed.connect(self.backend.shutdown)
        if upload_manager:
            self.backend.unsubscribers.append(
                upload_manager.ledger.subscribe_changes(self._mailbox.changed),
            )
        self._records: dict[str, LocalSessionRecord] = {}
        self._hidden_upload_blocks: dict[str, str] = {}
        self._unpacked_sessions: list[UnpackedSessionInfo] = []
        self._active_session_ids: set[str] = set()
        self._cloud_state: dict[str, dict] = {}
        self._details_text = ""
        self._tag_chips_key = None
        self._query_version = 0
        self._query_running = False
        self._query_again = False
        self._sort_column = SessionTableModel.TIME_COLUMN
        self._sort_order = Qt.SortOrder.DescendingOrder
        self._metadata_tokens: dict[int, tuple[str, int]] = {}
        self._operation_sessions: dict[tuple[str, int], str] = {}
        self._snapshot_pending: set[str] = set()
        self._snapshot_again: set[str] = set()
        self._changed_ids: set[str] = set()
        self._upload_snapshots: dict[str, UploadTaskSnapshot] = {}
        self._persisted_jobs: dict[str, dict] = {}
        self._upload_preparing: set[str] = set()
        self._upload_starts: dict[int, tuple[set[str], str, int]] = {}
        self._upload_attempts: dict[str, Future[UploadResult]] = {}
        self._batch_outcomes: dict[str, bool | None] = {}
        self._batch_starting = False
        self._refresh_after_uploads = False
        self._net_future: Future | None = None
        self._net_session_id: str | None = None
        self._storage_busy: set[str] = set()
        self._discovery_pending = False
        self._last_usage = None
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(200)
        self._search_timer.timeout.connect(self._dispatch_query)
        self._change_timer = QTimer(self)
        self._change_timer.setSingleShot(True)
        self._change_timer.setInterval(50)
        self._change_timer.timeout.connect(self._drain_changes)
        self.account_controller = account_controller
        self._owns_account_controller = account_controller is None and upload_manager is not None
        if self._owns_account_controller:
            self.account_controller = AccountController(upload_manager.client, self)
        self._build_ui()
        if self.account_controller:
            self.account_controller.changed.connect(self.sync_account_state)
        self.sync_account_state()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # Top toolbar: filters, shared account entry, and cloud sync
        toolbar = QFrame(self)
        toolbar.setProperty("role", "surface")
        tb_layout = QVBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 10, 12, 10)
        tb_layout.setSpacing(8)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索实验名称、会话 ID、受试者、任务或备注…")
        self.search.setAccessibleName("实验搜索")
        self.mode_filter = QComboBox()
        self.mode_filter.addItem("全部模式", None)
        self.mode_filter.addItem("连续", "continuous")
        self.mode_filter.addItem("离散", "discrete")
        self.mode_filter.addItem("仅肌电", "emg_only")
        self.mode_filter.setAccessibleName("模式筛选")
        self.upload_filter = QComboBox()
        self.upload_filter.addItem("全部上传状态", None)
        self.upload_filter.addItem("未上传", False)
        self.upload_filter.addItem("已上传", True)
        self.upload_filter.setAccessibleName("上传状态筛选")
        self.quality_filter = QComboBox()
        for label, value in QUALITY_FILTER_OPTIONS:
            self.quality_filter.addItem(label, value)
        self.quality_filter.setAccessibleName("质量筛选")
        self.refresh_button = QPushButton("刷新台账")
        self.refresh_button.clicked.connect(self.refresh)

        self.account_pill = StatusPill("未登录", "neutral")
        self.account_toggle = QPushButton("平台账号")
        self.account_toggle.clicked.connect(self.open_account)
        self.sync_button = QPushButton("同步云端实验")
        self.sync_button.clicked.connect(self.sync_cloud)

        filter_row.addWidget(self.search, 1)
        filter_row.addWidget(self.mode_filter)
        filter_row.addWidget(self.upload_filter)
        filter_row.addWidget(self.quality_filter)
        filter_row.addWidget(self.refresh_button)
        filter_row.addWidget(self.account_pill)
        filter_row.addWidget(self.account_toggle)
        filter_row.addWidget(self.sync_button)
        tb_layout.addLayout(filter_row)

        self.account_status = QLabel("未登录平台；登录后可上传实验与同步云端记录。")
        self.account_status.setProperty("role", "caption")
        self.account_status.setWordWrap(True)
        tb_layout.addWidget(self.account_status)
        root.addWidget(toolbar)

        # Master-Detail Split Area
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(5)

        # Left: Experiment List
        list_card = QFrame(self.splitter)
        self.splitter.addWidget(list_card)
        list_card.setProperty("role", "surface")
        list_layout = QVBoxLayout(list_card)
        list_layout.setContentsMargins(10, 10, 10, 10)
        list_layout.setSpacing(6)
        list_header = QHBoxLayout()
        list_title = QLabel("本地实验列表")
        list_title.setProperty("role", "monitorTitle")
        self.list_count_label = QLabel("0 条记录")
        self.list_count_label.setProperty("role", "muted")
        list_header.addWidget(list_title)
        list_header.addStretch(1)
        list_header.addWidget(self.list_count_label)
        list_layout.addLayout(list_header)

        self.table_model = SessionTableModel(self)
        batch_controls = QHBoxLayout()
        batch_controls.setSpacing(6)
        self.select_all_button = QPushButton("全选")
        self.select_unuploaded_button = QPushButton("仅选未上传")
        self.clear_checked_button = QPushButton("清空勾选")
        self.batch_upload_button = QPushButton("批量上传所选 (0)")
        self.batch_upload_button.setProperty("role", "accent")
        for button in (self.select_all_button, self.select_unuploaded_button,
                       self.clear_checked_button):
            button.setProperty("role", "compactGhost")
            batch_controls.addWidget(button)
        batch_controls.addStretch(1)
        batch_controls.addWidget(self.batch_upload_button)
        list_layout.addLayout(batch_controls)
        self.select_all_button.clicked.connect(self._select_all_visible)
        self.select_unuploaded_button.clicked.connect(self._select_unuploaded_visible)
        self.clear_checked_button.clicked.connect(self.table_model.clear_checked)
        self.batch_upload_button.clicked.connect(self.upload_checked)
        self.table_model.checked_changed.connect(self._update_batch_controls)

        upload_controls = QHBoxLayout()
        upload_controls.setSpacing(6)
        self.upload_availability = QLabel()
        self.upload_availability.setProperty("role", "caption")
        self.upload_availability.setWordWrap(True)
        upload_controls.addWidget(self.upload_availability, 1)
        concurrency_label = QLabel("并发数")
        concurrency_label.setProperty("role", "muted")
        self.upload_concurrency_spin = QSpinBox()
        self.upload_concurrency_spin.setRange(1, 10)
        self.upload_concurrency_spin.setValue(self.config.cloud.max_concurrent_uploads)
        self.upload_concurrency_spin.setFixedWidth(62)
        self.upload_concurrency_spin.setAccessibleName("上传并发数")
        self.upload_concurrency_spin.setToolTip("同时上传的实验数量。缩小上限后，正在上传的实验将继续。")
        self.upload_concurrency_spin.valueChanged.connect(self._set_upload_concurrency)
        concurrency_label.setBuddy(self.upload_concurrency_spin)
        upload_controls.addWidget(concurrency_label)
        upload_controls.addWidget(self.upload_concurrency_spin)
        list_layout.addLayout(upload_controls)

        self.batch_summary = QWidget()
        summary_layout = QHBoxLayout(self.batch_summary)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        self.batch_summary_label = QLabel()
        self.batch_summary_label.setProperty("role", "caption")
        self.batch_summary_label.setWordWrap(True)
        self.retry_failed_button = QPushButton("重试失败项")
        self.retry_failed_button.setProperty("role", "compactGhost")
        self.retry_failed_button.clicked.connect(self.retry_failed_uploads)
        summary_layout.addWidget(self.batch_summary_label, 1)
        summary_layout.addWidget(self.retry_failed_button)
        self.batch_summary.hide()
        list_layout.addWidget(self.batch_summary)

        self.table = SessionTableView()
        self.table.setModel(self.table_model)
        self.table.setMinimumHeight(140)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        tbl_header = self.table.horizontalHeader()
        tbl_header.setMinimumSectionSize(30)
        tbl_header.setSectionResizeMode(
            SessionTableModel.CHECK_COLUMN, QHeaderView.ResizeMode.Fixed,
        )
        tbl_header.resizeSection(SessionTableModel.CHECK_COLUMN, 34)
        tbl_header.setSectionResizeMode(SessionTableModel.TIME_COLUMN, QHeaderView.ResizeMode.Fixed)
        tbl_header.resizeSection(
            SessionTableModel.TIME_COLUMN,
            self.fontMetrics().horizontalAdvance("2026-12-03 14:03") + 40,
        )
        tbl_header.setSectionResizeMode(
            SessionTableModel.NAME_COLUMN, QHeaderView.ResizeMode.Stretch,
        )
        for col, width in (
            (SessionTableModel.MODE_COLUMN, 62), (SessionTableModel.SUBJECT_COLUMN, 79),
            (SessionTableModel.QUALITY_COLUMN, 114), (SessionTableModel.SIZE_COLUMN, 92),
            (SessionTableModel.UPLOAD_COLUMN, 96),
        ):
            tbl_header.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            tbl_header.resizeSection(col, width)
        self.table_model.sort_requested.connect(self._sort_requested)
        self.table.sortByColumn(SessionTableModel.TIME_COLUMN, Qt.SortOrder.DescendingOrder)
        self.table.setSortingEnabled(True)
        self.table.selectionModel().selectionChanged.connect(self._show_selected)
        list_layout.addWidget(self.table, 1)

        self.empty_label = QLabel("暂无本地实验记录；完成采集或调整上方筛选条件后显示。")
        self.empty_label.setProperty("role", "muted")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.hide()
        list_layout.addWidget(self.empty_label)
        self.list_status_label = QLabel()
        self.list_status_label.setWordWrap(True)
        self.list_status_label.hide()
        list_layout.addWidget(self.list_status_label)

        # DEC-030: Unique unpacked / recovery session directories manual management section.
        self.unpacked_section = CollapsibleSectionCard(
            "不完整（未封包）数据", "0 项", expanded=True, subtle=True, parent=list_card,
        )
        self.unpacked_section.setObjectName("unpackedSessionsSection")
        unpacked_note = QLabel(
            "以下目录包含未封包的唯一实测数据（如异常中断或封包失败），系统已永久免自动清理；"
            "仅支持本地查看或手工删除，禁止上传。"
        )
        unpacked_note.setProperty("role", "caption")
        unpacked_note.setWordWrap(True)
        self.unpacked_section.body_layout.addWidget(unpacked_note)
        self.unpacked_list_container = QWidget(self.unpacked_section)
        self.unpacked_list_layout = QVBoxLayout(self.unpacked_list_container)
        self.unpacked_list_layout.setContentsMargins(0, 0, 0, 0)
        self.unpacked_list_layout.setSpacing(6)
        self.unpacked_section.body_layout.addWidget(self.unpacked_list_container)
        self.unpacked_section.hide()
        list_layout.addWidget(self.unpacked_section)

        # Right: Scrollable inspector (prevents overlap at 960x600 / 1380x840)
        inspector_scroll = QScrollArea(self.splitter)
        self.splitter.addWidget(inspector_scroll)
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setMinimumWidth(330)
        inspector_host = QWidget()
        inspector_layout = QVBoxLayout(inspector_host)
        inspector_layout.setContentsMargins(0, 0, 8, 0)
        inspector_layout.setSpacing(10)
        # Establish the styled ancestry before populating the subtree; attaching
        # a completed inspector makes Qt repolish every descendant synchronously.
        inspector_scroll.setWidget(inspector_host)

        self.inspector = SessionInspector(inspector_host)
        self.inspector.commit_requested.connect(self._flush_pending_metadata_save)
        self.inspector.notes_changed.connect(self._on_notes_text_changed)
        self.inspector.draft_changed.connect(self._update_cloud_buttons)
        inspector_layout.addWidget(self.inspector)
        # Existing integrations address these controls; ownership stays in the inspector.
        for name in (
            "summary_title_label", "summary_session_label", "summary_mode_label",
            "summary_source_label", "summary_size_label", "selected_quality_pill",
            "meta_name_edit", "meta_subject_edit", "meta_hand_combo", "meta_task_edit",
            "meta_notes_edit",
            "meta_status_label", "summary_grid", "summary_grid_widget",
        ):
            setattr(self, name, getattr(self.inspector, name))
        self.retry_metadata_button = QPushButton("重试 ZIP 同步")
        self.retry_metadata_button.clicked.connect(self.retry_metadata)
        self.retry_metadata_button.hide()
        inspector_layout.addWidget(self.retry_metadata_button)

        # Upload & Cloud Playback Card
        upload_card = QFrame(inspector_host)
        upload_card.setProperty("role", "surface")
        up_box = QVBoxLayout(upload_card)
        up_box.setContentsMargins(12, 10, 12, 10)
        up_box.setSpacing(8)
        up_hdr = QHBoxLayout()
        up_title = QLabel("平台上传与回放")
        up_title.setProperty("role", "sectionTitle")
        self.upload_progress_label = QLabel("")
        self.upload_progress_label.setProperty("role", "muted")
        self.upload_state_pill = StatusPill("未上传")
        up_hdr.addWidget(up_title)
        up_hdr.addStretch(1)
        up_hdr.addWidget(self.upload_progress_label)
        up_hdr.addWidget(self.upload_state_pill)
        up_box.addLayout(up_hdr)

        self.upload_progress_bar = QProgressBar()
        self.upload_progress_bar.setRange(0, 100)
        self.upload_progress_bar.setFixedHeight(8)
        self.upload_progress_bar.setTextVisible(False)
        self.upload_progress_bar.hide()
        up_box.addWidget(self.upload_progress_bar)

        self.upload_status = QLabel("选择实验后可上传至 EMG 数据管理平台。")
        self.upload_status.setProperty("role", "caption")
        self.upload_status.setWordWrap(True)
        up_box.addWidget(self.upload_status)

        up_buttons = QHBoxLayout()
        up_buttons.setSpacing(8)
        self.upload_button = QPushButton("上传到平台")
        self.upload_button.setProperty("role", "accent")
        self.upload_button.clicked.connect(self.upload_selected)
        self.replay_button = QPushButton("打开平台回放")
        self.replay_button.clicked.connect(self.open_replay)
        self.sync_meta_button = QPushButton("同步到平台")
        self.sync_meta_button.setProperty("role", "compactGhost")
        self.sync_meta_button.setToolTip("将实验名称、任务/备注与标签同步更新至已上传的平台记录")
        self.sync_meta_button.clicked.connect(self.sync_selected_metadata_cloud)
        up_buttons.addWidget(self.upload_button, 1)
        up_buttons.addWidget(self.replay_button, 1)
        up_buttons.addWidget(self.sync_meta_button)
        up_box.addLayout(up_buttons)
        self.cancel_upload_button = QPushButton("取消本条上传")
        self.cancel_upload_button.setProperty("role", "compactGhost")
        self.cancel_upload_button.clicked.connect(self.cancel_selected_upload)
        up_box.addWidget(self.cancel_upload_button, alignment=Qt.AlignmentFlag.AlignLeft)
        inspector_layout.addWidget(upload_card)

        # Tags & Local File Actions Card
        local_card = QFrame(inspector_host)
        local_card.setProperty("role", "surface")
        loc_box = QVBoxLayout(local_card)
        loc_box.setContentsMargins(12, 10, 12, 10)
        loc_box.setSpacing(8)
        loc_title = QLabel("标签与本地文件")
        loc_title.setProperty("role", "sectionTitle")
        loc_box.addWidget(loc_title)

        tag_row = QHBoxLayout()
        tag_row.setSpacing(6)
        self.tag_name = QLineEdit()
        self.tag_name.setPlaceholderText("标签名 (如 task_group)")
        self.tag_value = QLineEdit()
        self.tag_value.setPlaceholderText("标签值 (如 baseline)")
        self.save_tag_button = QPushButton("保存标签")
        self.save_tag_button.clicked.connect(self._save_tag)
        tag_row.addWidget(self.tag_name, 1)
        tag_row.addWidget(self.tag_value, 1)
        tag_row.addWidget(self.save_tag_button)
        loc_box.addLayout(tag_row)

        self.tags_container = QWidget()
        self.tags_container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self.tags_chip_row = FlowLayout(self.tags_container, h_spacing=6, v_spacing=4)
        self.empty_tags_label = QLabel("暂无标签")
        self.empty_tags_label.setProperty("role", "caption")
        self.tags_chip_row.addWidget(self.empty_tags_label)
        loc_box.addWidget(self.tags_container)

        file_buttons = QHBoxLayout()
        file_buttons.setSpacing(6)
        self.open_button = QPushButton("打开所在目录")
        self.open_button.clicked.connect(self.open_selected)
        self.export_button = QPushButton("导出 ZIP")
        self.export_button.clicked.connect(self.export_selected)
        self.delete_button = QPushButton("删除本地实验")
        self.delete_button.setProperty("role", "danger")
        self.delete_button.clicked.connect(self.delete_selected)
        file_buttons.addWidget(self.open_button, 1)
        file_buttons.addWidget(self.export_button, 1)
        file_buttons.addWidget(self.delete_button, 1)
        loc_box.addLayout(file_buttons)
        inspector_layout.addWidget(local_card)

        # Collapsible Diagnostic Details (keeps raw quality JSON & SHA-256 tucked away)
        self.diagnostic_section = CollapsibleSectionCard(
            "质量诊断与原始信息", expanded=False, subtle=True
        )
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(130)
        self.diagnostic_section.body_layout.addWidget(self.details)
        inspector_layout.addWidget(self.diagnostic_section)
        inspector_layout.addStretch(1)

        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        root.addWidget(self.splitter, 1)

        # Bottom Collapsible Storage & GC Bar
        storage_card = QFrame(self)
        storage_card.setProperty("role", "surface")
        storage_layout = QVBoxLayout(storage_card)
        storage_layout.setContentsMargins(12, 8, 12, 8)
        storage_layout.setSpacing(6)

        storage_top = QHBoxLayout()
        storage_top.setSpacing(10)
        self.storage_summary = QLabel("尚未扫描存储")
        self.storage_summary.setProperty("role", "caption")
        self.storage_summary.setWordWrap(True)
        self.quota_bar = QProgressBar()
        self.quota_bar.setRange(0, 100)
        self.quota_bar.setFixedHeight(10)
        self.quota_bar.setMinimumWidth(140)
        self.quota_bar.setMaximumWidth(200)
        self.quota_bar.setTextVisible(False)
        self.quota_text = QLabel("0% · 0 B / 50.0 GiB")
        self.quota_text.setProperty("role", "muted")
        self.gc_toggle = QPushButton("存储清理")
        self.gc_toggle.setProperty("role", "ghost")
        self.gc_toggle.setCheckable(True)
        storage_top.addWidget(self.storage_summary, 1)
        storage_top.addWidget(self.quota_bar)
        storage_top.addWidget(self.quota_text)
        storage_top.addWidget(self.gc_toggle)
        storage_layout.addLayout(storage_top)

        self.gc_drawer = QFrame()
        self.gc_drawer.setProperty("role", "subtleCard")
        gc_row = QHBoxLayout(self.gc_drawer)
        gc_row.setContentsMargins(10, 6, 10, 6)
        gc_row.setSpacing(10)
        self.cleanup_uploaded = QCheckBox("清理已上传 ZIP 缓存")
        self.cleanup_videos = QCheckBox("清理原始视频")
        self.auto_uploaded = QCheckBox("启动自动清已上传缓存")
        self.auto_uploaded.setChecked(self.config.gc.auto_clean_uploaded_cache)
        self.auto_video = QCheckBox("按天自动清原始视频")
        self.auto_video.setChecked(self.config.gc.auto_clean_raw_video_days is not None)
        self.video_days = QSpinBox()
        self.video_days.setRange(1, 3650)
        self.video_days.setSuffix(" 天")
        self.video_days.setValue(self.config.gc.auto_clean_raw_video_days or 30)
        self.cleanup_button = QPushButton("立即执行清理")
        self.cleanup_button.setProperty("role", "danger")
        self.cleanup_button.clicked.connect(self.run_cleanup)
        self.auto_uploaded.toggled.connect(self._update_gc_config)
        self.auto_video.toggled.connect(self._update_gc_config)
        self.video_days.valueChanged.connect(self._update_gc_config)
        for widget in (
            self.cleanup_uploaded,
            self.cleanup_videos,
            self.auto_uploaded,
            self.auto_video,
            self.video_days,
        ):
            gc_row.addWidget(widget)
        gc_row.addStretch(1)
        gc_row.addWidget(self.cleanup_button)
        self.gc_drawer.hide()
        self.gc_toggle.toggled.connect(self.gc_drawer.setVisible)
        storage_layout.addWidget(self.gc_drawer)
        root.addWidget(storage_card)

        self._notes_save_timer = QTimer(self)
        self._notes_save_timer.setSingleShot(True)
        self._notes_save_timer.setInterval(800)
        self._notes_save_timer.timeout.connect(self._flush_pending_metadata_save)

        self._set_action_state(False)
        self._sync_account_badge()
        for control in (self.mode_filter, self.upload_filter, self.quality_filter):
            control.currentIndexChanged.connect(self._schedule_query)
        self.search.textChanged.connect(self._start_search_debounce)


    def is_cloud_busy(self) -> bool:
        return self._net_future is not None

    def shutdown(self) -> None:
        if self._owns_account_controller:
            self.account_controller.shutdown()
        if self._closed:
            return
        self._flush_pending_metadata_save()
        self._closed = True
        self._notes_save_timer.stop()
        self._search_timer.stop()
        self._change_timer.stop()
        self.backend.shutdown()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.shutdown()
        super().closeEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._flush_pending_metadata_save()
        super().hideEvent(event)

    def _selected_id(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].data(Qt.ItemDataRole.UserRole) if rows else None

    def _selected_record(self) -> LocalSessionRecord | None:
        return self._records.get(self._selected_id())

    def _filter_snapshot(self) -> dict[str, Any]:
        return {
            "search": self.search.text(), "mode": self.mode_filter.currentData(),
            "uploaded": self.upload_filter.currentData(),
            "quality_state": self.quality_filter.currentData(),
            "sort_by": SessionTableModel.SORT_FIELDS[self._sort_column],
            "descending": self._sort_order == Qt.SortOrder.DescendingOrder,
        }

    def _start_search_debounce(self, *_args) -> None:
        # Invalidate immediately, including results arriving during the debounce.
        self._query_version += 1
        self._search_timer.start()

    def _sort_requested(self, column: int, order) -> None:
        if SessionTableModel.SORT_FIELDS[column] is None:
            return
        self._sort_column, self._sort_order = column, order
        if hasattr(self, "inspector"):
            self._schedule_query()

    def _schedule_query(self, *_args) -> None:
        if self._closed:
            return
        self._query_version += 1
        self._search_timer.stop()
        self._dispatch_query()

    def _dispatch_query(self) -> None:
        if self._closed:
            return
        if self._query_running:
            self._query_again = True
            return
        self._query_running = True
        self._query_again = False
        kwargs: dict[str, Any] = {"checked": self.table_model.checked_session_ids}
        if self._active_session_ids:
            kwargs["active_session_ids"] = tuple(sorted(self._active_session_ids))
        self.backend.reads.submit(
            "query", partial(
                self.backend.query, self._query_version, self._filter_snapshot(),
                **kwargs,
            ),
        )

    def refresh(self, *_args, discover: bool = True) -> None:
        if self._closed:
            return
        self._flush_pending_metadata_save()
        if not discover:
            self._schedule_query()
            return
        if self._discovery_pending:
            return
        self._discovery_pending = True
        self.refresh_button.setEnabled(False)
        self._set_list_feedback("正在后台发现实验…")
        self.backend.storage.submit("discover", self.backend.discover)
        self._schedule_query()

    def accept_bundle_summary(self, summary: dict) -> None:
        if not self._closed:
            self.backend.storage.submit(
                "summary", partial(self.backend.register_summary, copy.deepcopy(summary)),
            )

    def _request_snapshot(self, sid: str) -> None:
        if self._closed:
            return
        if sid in self._snapshot_pending:
            self._snapshot_again.add(sid)
            return
        self._snapshot_pending.add(sid)
        token, _ = self.backend.reads.submit("snapshot", partial(self.backend.snapshot, sid))
        self._operation_sessions[("snapshot", token)] = sid

    @Slot(object)
    def _ledger_changed(self, session_id) -> None:
        if self._closed:
            return
        if session_id:
            self._changed_ids.add(str(session_id))
        elif self._selected_id():
            self._changed_ids.add(self._selected_id())
        if not self._change_timer.isActive():
            self._change_timer.start()

    def _drain_changes(self) -> None:
        ids, self._changed_ids = self._changed_ids, set()
        changed_uploads = self._refresh_upload_snapshots()
        for sid in ids | changed_uploads:
            self._update_upload_row(sid)
        for sid in ids:
            self._request_snapshot(sid)
        self._update_cloud_buttons()
        if record := self._selected_record():
            self._render_upload_state(record)
        if self._refresh_after_uploads or any(
            not self._upload_snapshots[sid].active for sid in changed_uploads
        ):
            self._refresh_after_uploads = False
            self._schedule_query()

    def _refresh_upload_snapshots(self) -> set[str]:
        if self.upload_manager is None:
            return set()
        snapshots = self.upload_manager.try_task_snapshots()
        if snapshots is None:
            if not self._change_timer.isActive():
                self._change_timer.start()
            return set()
        previous = self._upload_snapshots
        self._upload_snapshots = {item.session_id: item for item in snapshots}
        return {
            sid for sid, item in self._upload_snapshots.items() if item != previous.get(sid)
        }

    def _upload_job(self, record: LocalSessionRecord) -> dict:
        sid = record.session_id
        if not record.uploaded and not self._upload_eligibility(record).eligible:
            return {}  # An old failed or paused job cannot make this bundle retryable.
        if sid in self._upload_preparing:
            return {"status": "queued", "file_hash": record.sha256}
        snapshot = self._upload_snapshots.get(sid)
        persisted = self._persisted_jobs.get(sid) or {}
        if snapshot and snapshot.bundle_sha256 == record.sha256:
            same_task = persisted.get("job_id") == snapshot.task_id
            if same_task and persisted.get("status") in {"completed", "failed"}:
                return persisted  # A ledger read can arrive before the coalesced live update.
            return {
                "status": snapshot.status, "file_hash": snapshot.bundle_sha256,
                "bytes_sent": snapshot.bytes_sent, "total_bytes": snapshot.total_bytes,
                "error": (
                    persisted.get("error") if same_task else None
                ) or snapshot.error,
            }
        if persisted.get("file_hash") != record.sha256:
            return {}
        if persisted.get("status") in {"queued", "uploading", "ingesting"}:
            # An interrupted process left a job behind. Only the manager owns live work.
            return {**persisted, "status": "paused"}
        return persisted

    @staticmethod
    def _upload_progress(job: dict, record: LocalSessionRecord) -> tuple[int, int, int]:
        total = max(1, int(job.get("total_bytes") or record.size_bytes or 1))
        sent = min(total, max(0, int(job.get("bytes_sent") or 0)))
        return sent, total, int(round(sent * 100 / total))

    def _update_upload_row(self, sid: str) -> None:
        if record := self._records.get(sid):
            job = self._upload_job(record)
            percent = self._upload_progress(job, record)[2]
            if job.get("status") == "uploading":
                percent = min(99, percent)
            self.table_model.set_upload_state(
                sid, job.get("status"), percent, bundle_sha256=record.sha256,
            )

    def _replace_records(self, records: list[LocalSessionRecord]) -> None:
        sid = self._selected_id()
        # A read begun before an edit/publication cannot roll a row backwards.
        for index, record in enumerate(records):
            current = self._records.get(record.session_id)
            if current and (
                current.metadata_revision, current.metadata_synced_revision
            ) > (record.metadata_revision, record.metadata_synced_revision):
                records[index] = current
        # Filtering the table must not re-enable a checked or retryable local-only item.
        retained = self.table_model.checked_session_ids | self._batch_outcomes.keys()
        self._hidden_upload_blocks = {
            sid: reason for sid in retained if (reason := self._upload_block(sid))
        }
        self._records = {record.session_id: record for record in records}
        with QSignalBlocker(self.table.selectionModel()):
            self.table_model.set_records(records)
            row = self.table_model.row_for_session(sid)
            if row < 0 and records:
                row = 0
            if row >= 0 and self._selected_id() != records[row].session_id:
                self.table.selectRow(row)
        self._refresh_upload_snapshots()
        for record in records:
            self._update_upload_row(record.session_id)
        self.list_count_label.setText(f"{len(records)} 条记录")
        self.empty_label.setVisible(not records)
        previous_inspector = self.inspector.session_id
        self._show_selected()
        selected = self._selected_id()
        if selected and selected == previous_inspector:
            self._request_snapshot(selected)

    def _merge_record(self, record: LocalSessionRecord | None) -> None:
        if record is None:
            return
        old = self._records.get(record.session_id)
        if old and (old.metadata_revision, old.metadata_synced_revision) > (
            record.metadata_revision, record.metadata_synced_revision,
        ):
            return
        if record.session_id in self._records:
            self._records[record.session_id] = record
            self.table_model.update_record(record)
            self._update_upload_row(record.session_id)
        if self.inspector.session_id == record.session_id:
            self.inspector.show_record(record)
            self._update_details_view(record)
        self._update_cloud_buttons()

    def _apply_snapshot(self, result: dict) -> None:
        sid = result["session_id"]
        if result["record"] is None:
            self.table_model.forget_session(sid)
        if job := result.get("job"):
            self._persisted_jobs[sid] = job
        else:
            self._persisted_jobs.pop(sid, None)
        self._cloud_state[sid] = result
        self._merge_record(result["record"])
        if sid == self._selected_id() and (record := self._selected_record()):
            self._render_upload_state(record)
            self._rebuild_tag_chips(record)

    @Slot(int, str, object)
    def _task_completed(self, token: int, operation: str, result: Any) -> None:
        if self._closed:
            return
        if operation == "query":
            self._query_running = False
            if result["version"] == self._query_version:
                for sid in result.get("missing_checked", ()):
                    self.table_model.forget_session(sid)
                self._persisted_jobs = result.get("jobs", {})
                self._replace_records(result["records"])
                self._render_unpacked_sessions(result.get("unpacked") or [])
                self.query_applied.emit(result["version"])
            if (self._query_again or result["version"] != self._query_version
                    ) and not self._search_timer.isActive():
                self._dispatch_query()
        elif operation == "snapshot":
            sid = self._operation_sessions.pop(("snapshot", token))
            self._snapshot_pending.discard(sid)
            self._apply_snapshot(result)
            if sid in self._snapshot_again:
                self._snapshot_again.discard(sid)
                self._request_snapshot(sid)
        elif operation in {"discover", "summary"}:
            self._discovery_pending = False
            self.refresh_button.setEnabled(True)
            self._set_list_feedback("")
            if operation == "summary":
                self._apply_snapshot(result)
            self._schedule_query()
            self._refresh_usage()
        elif operation == "metadata":
            sid, generation = self._metadata_tokens.pop(token)
            self._merge_record(result["record"])
            self.inspector.acknowledge(
                sid, generation, self._records.get(sid, result["record"]),
            )
            self._request_snapshot(sid)
            self._schedule_query()
        elif operation in {"tags", "retry"}:
            self._apply_snapshot(result)
            self._schedule_query()
        elif operation == "usage":
            self._storage_busy.discard("usage")
            self._apply_usage(result)
        elif operation == "export":
            self._storage_busy.discard("export")
            sid = self._operation_sessions.pop(("export", token))
            self._set_list_feedback(f"实验 {sid} 已导出至 {result}")
        elif operation == "delete":
            self._storage_busy.discard("delete")
            self.table_model.forget_session(result)
            self.session_deleted.emit(result)
            self._schedule_query()
            self._refresh_usage()
        elif operation == "delete_unpacked":
            self._storage_busy.discard("delete_unpacked")
            self._set_list_feedback(f"已手动删除未封包目录：{result}")
            self._schedule_query()
            self._refresh_usage()
        elif operation == "gc":
            self._storage_busy.discard("gc")
            if result.usage_after:
                self._apply_usage(result.usage_after)
            self._set_list_feedback(
                f"已释放 {_format_bytes(result.total_freed_bytes)} · "
                f"保护未上传正式包 {len(result.protected_unuploaded_zip_paths)} 个。"
                + (" 清理错误：" + "；".join(result.errors) if result.errors else ""),
            )
            self._schedule_query()
        elif operation == "upload_start":
            self._finish_upload_start(token, result)
        elif operation == "upload":
            sid, future, outcome = result
            if self._finish_upload(sid, future, outcome):
                self.task_finished.emit(operation)
            return
        elif operation.startswith("net:"):
            self._complete_network(operation[4:], result)
        self._update_cloud_buttons()
        self.task_finished.emit(operation)

    @Slot(int, str, object)
    def _task_failed(self, token: int, operation: str, error: Any) -> None:
        if self._closed:
            return
        if operation == "query":
            self._query_running = False
            if self._query_again and not self._search_timer.isActive():
                self._dispatch_query()
        elif operation == "snapshot":
            sid = self._operation_sessions.pop(("snapshot", token))
            self._snapshot_pending.discard(sid)
            self._snapshot_again.discard(sid)
        elif operation == "metadata":
            sid, generation = self._metadata_tokens.pop(token)
            self.inspector.fail(sid, generation, str(error))
        elif operation in {"discover", "summary"}:
            self._discovery_pending = False
            self.refresh_button.setEnabled(True)
        elif operation == "upload_start":
            self._release_upload_preparation(token)
            if isinstance(error, UploadFrozen):
                error = "采集进行中，停止采集后可开始上传"
            elif isinstance(error, ApiError) and error.code == "SESSION_CHANGED":
                error = "平台登录状态已变化，请确认账号后重新提交"
        elif operation == "upload":
            sid, future, error = error
            if not self._finish_upload(sid, future, None):
                return
            _LOG.warning("Upload failed for %s: %s", sid, error)
            self.task_failed.emit(operation, str(error) or "上传已取消")
            return
        elif operation.startswith("net:"):
            self._net_future = None
            action = {
                "net:sync": "同步", "net:meta_sync": "平台元数据同步",
            }.get(operation, "平台操作")
            self.account_status.setText(f"{action}失败：{error}")
        self._storage_busy.discard(operation)
        self._operation_sessions.pop((operation, token), None)
        labels = {
            "metadata": "自动保存", "query": "查询实验", "snapshot": "读取实验状态",
            "discover": "发现实验", "summary": "登记新实验", "usage": "统计存储",
            "export": "导出实验", "delete": "删除实验", "delete_unpacked": "删除未封包目录",
            "gc": "存储清理",
            "tags": "保存标签", "retry": "重试 ZIP 同步",
            "upload_start": "开始上传", "cancel_upload": "取消上传",
        }
        self._set_list_feedback(f"{labels.get(operation, '平台操作')}失败：{error}")
        self._update_cloud_buttons()
        self.task_failed.emit(operation, str(error))

    def _apply_usage(self, usage) -> None:
        self._last_usage = usage
        percent = min(100, int(round(usage.usage_ratio * 100)))
        self.quota_bar.setValue(percent)
        self.quota_text.setText(
            f"{percent}% · {_format_bytes(usage.total_used_bytes)} / "
            f"{_format_bytes(usage.quota_bytes)}",
        )
        self.storage_summary.setText(
            f"未上传正式包 {usage.unuploaded_zip_count} 个 · "
            f"已上传缓存 {usage.uploaded_cache_zip_count} 个 · "
            f"原始视频 {_format_bytes(usage.raw_video_bytes)} · "
            f"可用磁盘 {_format_bytes(usage.disk_free_bytes)}"
            + ("（已超配额）" if usage.quota_exceeded else ""),
        )

    def _refresh_usage(self) -> None:
        if "usage" not in self._storage_busy:
            self._storage_busy.add("usage")
            self.backend.storage.submit("usage", self.backend.usage)

    def _show_selected(self, *_args: object) -> None:
        if self._closed:
            return
        record = self._selected_record()
        sid = record.session_id if record else None
        changed = sid != self.inspector.session_id
        if changed:
            self._flush_pending_metadata_save()
            self._notes_save_timer.stop()
        self.inspector.show_record(record)
        self._set_action_state(record is not None)
        self._rebuild_tag_chips(record)
        if record:
            self._render_upload_state(record)
            self._update_details_view(record)
            if changed:
                self._request_snapshot(sid)
                name, value = next(iter(record.tags.items()), ("", ""))
                self.tag_name.setText(name)
                self.tag_value.setText(value)
        else:
            self.details.clear()
            self._details_text = ""
            self.upload_state_pill.set_status("未选择", "neutral")
            self.upload_progress_bar.hide()
            self.upload_status.setText("请在左侧列表选择一条实验记录。")

    def _sync_account_badge(self) -> None:
        client = self.upload_manager.client if self.upload_manager else None
        logged_in = client and client.access_token is not None
        profile = client.profile if client else None
        name = (profile.display_name if profile else "研究员") if logged_in else "未登录"
        self.account_pill.set_status(
            self.account_pill.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 130),
            "positive" if logged_in else "neutral",
        )
        self.account_pill.setToolTip(name)

    def _set_action_state(self, enabled: bool) -> None:
        self.open_button.setEnabled(enabled)
        self._update_cloud_buttons()

    def _is_upload_locked(self, sid: str) -> bool:
        snapshot = self._upload_snapshots.get(sid)
        return sid in self._upload_preparing or bool(snapshot and snapshot.active)

    @Slot()
    def _select_all_visible(self) -> None:
        self.table_model.check_visible()

    @Slot()
    def _select_unuploaded_visible(self) -> None:
        self.table_model.check_visible(only_unuploaded=True)

    @property
    def unpacked_sessions(self) -> tuple[UnpackedSessionInfo, ...]:
        return tuple(self._unpacked_sessions)

    def set_active_session_ids(self, session_ids: set[str] | tuple[str, ...]) -> None:
        self._active_session_ids = {str(sid) for sid in session_ids if str(sid).strip()}

    def _render_unpacked_sessions(self, items: list[UnpackedSessionInfo]) -> None:
        self._unpacked_sessions = list(items)
        while self.unpacked_list_layout.count():
            child = self.unpacked_list_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self.unpacked_section.summary.set_status(
            f"{len(items)} 项",
            "warning" if items else "neutral",
        )
        self.unpacked_section.setVisible(bool(items))
        for item in items:
            row_card = QFrame(self.unpacked_list_container)
            row_card.setProperty("role", "surface")
            row_layout = QHBoxLayout(row_card)
            row_layout.setContentsMargins(8, 6, 8, 6)
            row_layout.setSpacing(8)
            info_col = QVBoxLayout()
            info_col.setSpacing(2)
            title_row = QHBoxLayout()
            title_row.setSpacing(6)
            status_pill = StatusPill("不完整（未封包）", "warning", row_card)
            sid_lbl = QLabel(f"{item.session_id} · {_format_bytes(item.size_bytes)}", row_card)
            sid_lbl.setProperty("role", "sectionTitle")
            title_row.addWidget(status_pill)
            title_row.addWidget(sid_lbl, 1)
            info_col.addLayout(title_row)
            reason_text = {
                "recovery_directory": "封包失败恢复目录 (.recovery)",
                "partial_with_recovery_marker": "含恢复标记的未封包目录 (.partial)",
                "unpacked_partial_no_formal_zip": "无正式 ZIP 的唯一未封包目录 (.partial)",
            }.get(item.reason, item.reason)
            path_lbl = QLabel(f"{reason_text} · 路径：{item.path}", row_card)
            path_lbl.setProperty("role", "caption")
            path_lbl.setWordWrap(True)
            info_col.addWidget(path_lbl)
            row_layout.addLayout(info_col, 1)

            upload_btn = QPushButton("禁止上传", row_card)
            upload_btn.setProperty("role", "compactGhost")
            upload_btn.setEnabled(False)
            upload_btn.setToolTip("实验包未生成，无法上传。")
            open_btn = QPushButton("查看目录", row_card)
            open_btn.setProperty("role", "compactGhost")
            open_btn.clicked.connect(
                lambda _c=False, p=item.path: QDesktopServices.openUrl(QUrl.fromLocalFile(p))
            )
            del_btn = QPushButton("手动删除", row_card)
            del_btn.setProperty("role", "danger")
            del_btn.clicked.connect(
                lambda _c=False, info=item: self.delete_unpacked_session(info)
            )
            row_layout.addWidget(upload_btn)
            row_layout.addWidget(open_btn)
            row_layout.addWidget(del_btn)
            self.unpacked_list_layout.addWidget(row_card)

    def delete_unpacked_session(
        self,
        info: UnpackedSessionInfo,
        *,
        confirm: bool = True,
    ) -> None:
        if self._closed or "delete_unpacked" in self._storage_busy:
            return
        if confirm:
            box = QMessageBox(
                QMessageBox.Icon.Warning,
                "手动删除不完整（未封包）数据",
                "永久删除这个目录？其中可能有仅存的采集数据。删除后无法恢复。\n"
                f"会话 ID：{info.session_id}\n大小：{_format_bytes(info.size_bytes)}\n"
                f"路径：{info.path}",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                self,
            )
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.button(QMessageBox.StandardButton.Yes).setText("永久删除")
            box.button(QMessageBox.StandardButton.No).setText("取消")
            box.setDefaultButton(QMessageBox.StandardButton.No)
            box.setEscapeButton(QMessageBox.StandardButton.No)
            answer = box.exec()
            box.deleteLater()
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._storage_busy.add("delete_unpacked")
        self.backend.storage.submit(
            "delete_unpacked",
            partial(
                self.backend.delete_unpacked,
                info.path,
                active_session_ids=tuple(sorted(self._active_session_ids)),
            ),
        )
        self._update_cloud_buttons()

    def _upload_eligibility(self, record: LocalSessionRecord) -> UploadEligibility:
        return evaluate_ledger_record_fast(record)

    def _upload_block(self, sid: str) -> str:
        record = self._records.get(sid)
        if record is None:
            return self._hidden_upload_blocks.get(sid, "")
        result = self._upload_eligibility(record)
        return "" if result.eligible else result.user_message

    def _update_batch_controls(self) -> None:
        if not hasattr(self, "upload_button"):
            return
        checked = self.table_model.checked_session_ids
        hidden_count = len(checked - self._records.keys())
        visible_count = len(self._records)
        self.select_all_button.setEnabled(bool(visible_count))
        self.select_unuploaded_button.setEnabled(bool(visible_count))
        self.clear_checked_button.setEnabled(bool(checked))
        self.batch_upload_button.setText(f"批量上传所选 ({len(checked)})")
        frozen = bool(self.upload_manager and self.upload_manager.gate.frozen)
        pending = sum(outcome is None for outcome in self._batch_outcomes.values())
        complete = sum(outcome is True for outcome in self._batch_outcomes.values())
        failed_ids = [sid for sid, outcome in self._batch_outcomes.items() if outcome is False]
        failed = len(failed_ids)

        # Evaluate eligibility across checked and retryable sessions (08 §2.3)
        ineligible_reasons = {
            sid: reason for sid in sorted(checked) if (reason := self._upload_block(sid))
        }
        eligible_checked = len(checked) > len(ineligible_reasons)
        retry_blocks = {sid: reason for sid in failed_ids if (reason := self._upload_block(sid))}
        eligible_failed = failed > len(retry_blocks)

        blocked = (
            "采集期间上传已冻结，停止采集后恢复。"
            if frozen else "正在准备上传…" if self._batch_starting else ""
        )
        ineligible_hint = ""
        if ineligible_reasons:
            if eligible_checked:
                ineligible_hint = f"将跳过 {len(ineligible_reasons)} 项仅保存在本机的实验。"
            elif len(set(ineligible_reasons.values())) == 1:
                ineligible_hint = next(iter(ineligible_reasons.values()))
            else:
                ineligible_hint = "所选实验均无法上传。请选择单条实验查看原因。"
        reason = blocked or ("本批上传结束后可提交下一批。" if pending else "") or ineligible_hint
        selection_hint = f"{hidden_count} 项勾选已被当前筛选隐藏" if hidden_count else ""
        self.upload_availability.setText("  ".join(filter(None, (reason, selection_hint))))
        can_submit = bool(self.upload_manager and not blocked)
        self.batch_upload_button.setEnabled(
            can_submit and eligible_checked and not pending
        )

        def block_details(blocks: dict[str, str]) -> str:
            if len(blocks) == 1:
                return next(iter(blocks.values()))
            return "\n".join(f"{sid}：{blocks[sid]}" for sid in list(blocks)[:4])

        batch_tip = blocked or block_details(ineligible_reasons) or reason or selection_hint
        self.batch_upload_button.setToolTip(batch_tip)
        self.upload_concurrency_spin.setEnabled(self.upload_manager is not None)
        self.batch_summary.setVisible(bool(self._batch_outcomes))
        self.batch_summary_label.setText(
            f"进行中 {pending}  ·  已完成 {complete}  ·  "
            f"总计 {len(self._batch_outcomes)}  ·  失败 {failed}"
        )
        self.retry_failed_button.setVisible(bool(failed))
        self.retry_failed_button.setEnabled(can_submit and eligible_failed)
        self.retry_failed_button.setToolTip(blocked or block_details(retry_blocks))

    @Slot(int)
    def _set_upload_concurrency(self, value: int) -> None:
        if self._closed or self.upload_manager is None:
            return
        try:
            self.upload_manager.set_max_concurrent_uploads(value)
        except RuntimeError as exc:
            with QSignalBlocker(self.upload_concurrency_spin):
                self.upload_concurrency_spin.setValue(self.config.cloud.max_concurrent_uploads)
            self._set_list_feedback(f"调整上传并发数失败：{exc}")
            return
        self.config.cloud.max_concurrent_uploads = value
        self.settings_changed.emit()

    def _update_cloud_buttons(self) -> None:
        if not hasattr(self, "upload_button"):
            return
        record = self._selected_record()
        state = self._cloud_state.get(record.session_id, {}) if record else {}
        mirror = state.get("mirror") or {}
        exp_id = mirror.get("experiment_id")
        active = bool(record and self._is_upload_locked(record.session_id))
        complete = bool(record and record.uploaded and exp_id is not None)
        available = self.upload_manager is not None
        frozen = bool(available and self.upload_manager.gate.frozen)
        editable = bool(record and not active)
        self.inspector.set_editable(editable)
        self.summary_title_label.setText(
            "实验摘要（上传期间只读）" if active else "实验摘要（可编辑）",
        )
        self.retry_metadata_button.setEnabled(bool(editable and record.metadata_error))
        self.retry_metadata_button.setVisible(bool(record and record.metadata_error))
        eligibility = self._upload_eligibility(record) if record is not None else None
        eligible = bool(eligibility and eligibility.eligible)
        self.upload_button.setEnabled(
            available and editable and not complete and not frozen and eligible
        )
        if complete:
            self.upload_button.setText("已上传")
            self.upload_button.setToolTip("")
        elif record is not None and not eligible:
            self.upload_button.setText("仅本地（不可上传）")
            self.upload_button.setToolTip(eligibility.user_message if eligibility else "")
        else:
            self.upload_button.setText("上传到平台")
            self.upload_button.setToolTip("采集期间上传已冻结" if frozen else "")
        can_cancel = bool(active and record.session_id not in self._upload_preparing)
        self.cancel_upload_button.setVisible(active)
        self.cancel_upload_button.setEnabled(can_cancel)
        self.replay_button.setEnabled(bool(available and record and exp_id is not None))
        self.sync_meta_button.setEnabled(bool(
            available and editable and exp_id is not None and not self.is_cloud_busy(),
        ))
        self.sync_button.setEnabled(available and not self.is_cloud_busy())
        self.account_toggle.setEnabled(available)
        self.export_button.setEnabled(bool(record and "export" not in self._storage_busy))
        self.delete_button.setEnabled(editable and "delete" not in self._storage_busy)
        for control in (self.tag_name, self.tag_value, self.save_tag_button, self.tags_container):
            control.setEnabled(editable)
        self.cleanup_button.setEnabled("gc" not in self._storage_busy)
        self._update_batch_controls()

    def _on_notes_text_changed(self) -> None:
        if not self._closed and self.inspector.session_id:
            self._notes_save_timer.start()

    def _flush_pending_metadata_save(self, *_args: object) -> None:
        if self._closed:
            return
        self._notes_save_timer.stop()
        pending = self.inspector.pending()
        if pending is None:
            return
        sid, generation, values = pending
        self.meta_status_label.setText("正在保存本地编辑…")
        token, _ = self.backend.storage.submit(
            "metadata", partial(self.backend.save_metadata, sid, generation, values),
        )
        self._metadata_tokens[token] = sid, generation

    def retry_metadata(self) -> None:
        record = self._selected_record()
        if record and not self._is_upload_locked(record.session_id):
            ledger, backend, sid = self.ledger, self.backend, record.session_id

            def retry():
                backend.require_upload_inactive(sid)
                ledger.sync_metadata(sid)
                return backend.snapshot(sid)

            self.backend.storage.submit("retry", retry)

    def _run_net_task(self, op: str, busy_text: str, fn, *, sid=None) -> None:
        if self._closed or self.upload_manager is None or self.is_cloud_busy():
            return
        self._net_session_id = sid
        self.account_status.setText(busy_text)
        if op == "meta_sync":
            # Only metadata upload depends on local edits. Authentication does not
            # wait behind ZIP discovery/export/GC.
            _, barrier = self.backend.storage.submit("barrier", lambda: None)

            def after_commits():
                barrier.result()
                return fn()

            work = after_commits
        else:
            work = fn
        _, self._net_future = self.backend.network.submit("net:" + op, work)
        self._update_cloud_buttons()

    def _complete_network(self, op: str, result) -> None:
        self._net_future = None
        if op == "sync":
            self.account_status.setText(
                f"云端同步完成：更新 {sum(item.applied for item in result)} 条，"
                f"清理 {sum(item.purged for item in result)} 条。",
            )
            self._schedule_query()
        elif op == "meta_sync":
            message = (
                f"云端记录版本冲突（当前版本 {result.current_change_seq}），请先同步云端实验。"
                if isinstance(result, MetadataConflict) else "云端实验名称、描述与标签已同步更新。"
            )
            self._set_list_feedback(message)
            if self._net_session_id == self._selected_id():
                self.upload_status.setText(message)
            if self._net_session_id:
                self._request_snapshot(self._net_session_id)
        self._sync_account_badge()

    @Slot()
    def sync_account_state(self) -> None:
        if self._closed:
            return
        self._sync_account_badge()
        logged_in = self.upload_manager and self.upload_manager.client.access_token
        self.account_status.setText(
            "已登录平台，可手动上传实验与同步云端记录。" if logged_in
            else "未登录平台；登录后可上传实验与同步云端记录。"
        )
        self._update_cloud_buttons()

    @Slot()
    def open_account(self) -> None:
        if self.account_controller:
            self.account_controller.open()

    def upload_selected(self) -> None:
        record = self._selected_record()
        if record is None or self._is_upload_locked(record.session_id):
            return
        elig = self._upload_eligibility(record)
        if not elig.eligible:
            self._set_list_feedback(elig.user_message)
            return
        self._start_uploads((record.session_id,), "single")

    def upload_checked(self) -> None:
        checked = tuple(sorted(self.table_model.checked_session_ids))
        eligible: list[str] = []
        skipped: list[str] = []
        for sid in checked:
            if reason := self._upload_block(sid):
                skipped.append(f"{sid}：{reason}")
            else:
                eligible.append(sid)
        if not eligible:
            if skipped:
                self._set_list_feedback(
                    f"所选 {len(skipped)} 项均不符合上传条件：{skipped[0]}",
                    tooltip="\n".join(skipped),
                )
            return
        self._start_uploads(tuple(eligible), "batch")

    def retry_failed_uploads(self) -> None:
        failed = tuple(
            sid
            for sid, outcome in self._batch_outcomes.items()
            if outcome is False and not self._upload_block(sid)
        )
        if not failed:
            self._set_list_feedback("没有符合上传条件的失败项可重试。")
            return
        self._start_uploads(failed, "retry")

    def _start_uploads(self, ids: tuple[str, ...], kind: str) -> None:
        manager = self.upload_manager
        if self._closed or manager is None or not ids:
            return
        single = kind == "single"
        if not single and self._batch_starting:
            return
        if kind == "batch" and None in self._batch_outcomes.values():
            return
        if manager.gate.frozen:
            self._set_list_feedback("采集期间上传已冻结，请停止采集后再开始上传。")
            return
        session_version = manager.client.session_version
        if manager.client.access_token is None:
            self.open_account()
            self._set_list_feedback("请先登录平台。当前选择已保留，登录后可提交上传。")
            return
        self._flush_pending_metadata_save()
        skipped_preparing = len(self._upload_preparing.intersection(ids))
        ids = tuple(sid for sid in ids if sid not in self._upload_preparing)
        if not ids:
            self._set_list_feedback("所选实验正在准备上传。")
            return
        preparing = {sid for sid in ids if not self._is_upload_locked(sid)}
        self._upload_preparing.update(preparing)
        self._batch_starting = self._batch_starting or not single
        token, _ = self.backend.storage.submit(
            "upload_start",
            partial(
                self.backend.start_uploads, ids, single=single, session_version=session_version,
            ),
        )
        self._upload_starts[token] = preparing, kind, skipped_preparing
        self._set_list_feedback(f"正在准备 {len(ids)} 项上传…")
        for sid in preparing:
            self._update_upload_row(sid)
        self._update_cloud_buttons()
        if record := self._selected_record():
            self._render_upload_state(record)

    def _release_upload_preparation(self, token: int) -> tuple[str, int]:
        ids, kind, skipped_preparing = self._upload_starts.pop(token)
        self._upload_preparing.difference_update(ids)
        if kind != "single":
            self._batch_starting = False
        for sid in ids | self._refresh_upload_snapshots():
            self._update_upload_row(sid)
        if record := self._selected_record():
            self._render_upload_state(record)
        return kind, skipped_preparing

    def _finish_upload_start(
        self, token: int, result: tuple[BatchUploadSubmission, dict[str, str]],
    ) -> None:
        kind, skipped_preparing = self._release_upload_preparation(token)
        submission, unavailable = result
        if kind == "batch" and submission.accepted:
            self._batch_outcomes.clear()
        skipped_uploaded = sum(item.reason == "uploaded" for item in submission.skipped)
        skipped_active = len(submission.skipped) - skipped_uploaded + skipped_preparing
        if kind == "retry":
            for item in submission.skipped:
                if item.reason == "uploaded":
                    self._batch_outcomes[item.session_id] = True
        for item in submission.accepted:
            if kind != "single":
                self._batch_outcomes[item.session_id] = None
            self._watch_upload(item.session_id, item.future)
        feedback = f"已提交 {len(submission.accepted)} 项上传"
        if skipped_uploaded or skipped_active:
            feedback += f" · 跳过 {skipped_uploaded} 项已上传、{skipped_active} 项进行中"
        if unavailable:
            details = [f"{sid}：{error}" for sid, error in unavailable.items()]
            feedback += f" · {len(unavailable)} 项不可用：" + "；".join(details[:2])
            self._set_list_feedback(feedback, tooltip="\n".join(details))
        else:
            self._set_list_feedback(feedback)

    def _watch_upload(self, sid: str, future: Future[UploadResult]) -> None:
        if self._upload_attempts.get(sid) is future:
            return
        self._upload_attempts[sid] = future
        mailbox = self._mailbox

        def finished(done: Future[UploadResult]) -> None:
            try:
                outcome = done.result()
            except Exception as exc:
                mailbox.emit("failed", 0, "upload", (sid, done, exc))
            else:
                mailbox.emit("completed", 0, "upload", (sid, done, outcome))

        future.add_done_callback(finished)

    def _finish_upload(
        self, sid: str, future: Future[UploadResult], outcome: UploadResult | None,
    ) -> bool:
        if self._upload_attempts.get(sid) is not future:
            return False  # A queued notification from an earlier attempt.
        del self._upload_attempts[sid]
        succeeded = outcome is not None and outcome.ingest_status in {"succeeded", "completed"}
        if sid in self._batch_outcomes and self._batch_outcomes[sid] is None:
            self._batch_outcomes[sid] = succeeded
        elif not self._batch_starting and None not in self._batch_outcomes.values():
            message = (
                f"实验 {sid} 已上传，平台实验 #{outcome.experiment_id}" if succeeded
                else f"实验 {sid} 未完成上传，可查看该行状态并重试。"
            )
            self._set_list_feedback(message)
        self._refresh_after_uploads = True
        self._ledger_changed(sid)
        return True

    def cancel_selected_upload(self) -> None:
        sid, manager = self._selected_id(), self.upload_manager
        snapshot = self._upload_snapshots.get(sid)
        if not self._closed and manager and snapshot and snapshot.active:
            self.backend.storage.submit(
                "cancel_upload", partial(manager.cancel, sid, task_id=snapshot.task_id),
            )

    def open_replay(self) -> None:
        sid = self._selected_id()
        mirror = self._cloud_state.get(sid, {}).get("mirror") or {}
        if self.upload_manager and (experiment_id := mirror.get("experiment_id")) is not None:
            QDesktopServices.openUrl(QUrl(self.upload_manager.replay_url(experiment_id)))

    def sync_cloud(self) -> None:
        if not self.upload_manager or self.upload_manager.client.access_token is None:
            self.open_account()
            self.account_status.setText("请先登录平台后再同步云端实验。")
            return
        mirror = MirrorSyncClient(self.upload_manager.client, self.ledger)
        self._run_net_task("sync", "正在同步云端实验镜像…", mirror.sync_all)

    def sync_selected_metadata_cloud(self) -> None:
        self._flush_pending_metadata_save()
        record = self._selected_record()
        if not record or not self.upload_manager or self._is_upload_locked(record.session_id):
            return
        if self.upload_manager.client.access_token is None:
            self.open_account()
            self.account_status.setText("请先登录平台后再同步实验元数据。")
            return
        sid, ledger, client = record.session_id, self.ledger, self.upload_manager.client
        backend = self.backend

        def sync():
            backend.require_upload_inactive(sid)
            backend.require_saved(sid)
            current = ledger.get_session(sid)
            mirror = ledger.get_cloud_mirror(sid) or {}
            exp_id = mirror.get("experiment_id")
            if current is None or exp_id is None:
                raise ValueError("当前实验尚未关联云端实验 ID")
            description = " | ".join(part for part in (current.task, current.notes) if part)
            tags = [f"{k}:{v}" if v else k for k, v in sorted(current.tags.items())]
            return MirrorSyncClient(client, ledger).update_metadata(
                exp_id, name=current.display_name, description=description, tags=tags,
                expected_change_seq=mirror.get("version"),
            )

        self._run_net_task("meta_sync", "正在同步实验元数据…", sync, sid=sid)

    def remove_session_tag(self, name: str) -> None:
        if (sid := self._selected_id()) and name and not self._is_upload_locked(sid):
            self.backend.storage.submit("tags", partial(self.backend.tag, sid, name, None))

    def _save_tag(self) -> None:
        sid, name = self._selected_id(), self.tag_name.text().strip()
        if sid and name and not self._is_upload_locked(sid):
            self.backend.storage.submit(
                "tags", partial(self.backend.tag, sid, name, self.tag_value.text().strip()),
            )

    def open_selected(self) -> None:
        if record := self._selected_record():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(record.bundle_path).parent)))

    def export_selected(self) -> None:
        self._flush_pending_metadata_save()
        record = self._selected_record()
        if not record or "export" in self._storage_busy:
            return
        destination, _ = QFileDialog.getSaveFileName(
            self, "导出实验 ZIP", record.session_id + ".zip", "ZIP (*.zip)",
        )
        if destination:
            self._storage_busy.add("export")
            token, _ = self.backend.storage.submit(
                "export", partial(self.backend.export, record.session_id, destination),
            )
            self._operation_sessions[("export", token)] = record.session_id
            self._set_list_feedback("正在后台导出实验 ZIP…")
            self._update_cloud_buttons()

    def delete_selected(self) -> None:
        self._flush_pending_metadata_save()
        record = self._selected_record()
        if (not record or "delete" in self._storage_busy
                or self._is_upload_locked(record.session_id)):
            return
        answer = QMessageBox.question(
            self, "删除本地实验",
            f"确定永久删除本地实验「{record.display_name}」（{_format_bytes(record.size_bytes)}）"
            f"及其本地 ZIP 文件？\n会话 ID：{record.session_id}\n此操作不可撤销。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._storage_busy.add("delete")
            self.backend.storage.submit("delete", partial(self.backend.delete, record.session_id))
            self._update_cloud_buttons()

    def _update_gc_config(self) -> None:
        self.config.gc.auto_clean_uploaded_cache = self.auto_uploaded.isChecked()
        self.config.gc.auto_clean_raw_video_days = (
            self.video_days.value() if self.auto_video.isChecked() else None
        )

    def run_cleanup(self) -> None:
        if "gc" in self._storage_busy:
            return
        options = {
            "clean_uploaded_cache": self.cleanup_uploaded.isChecked(),
            "clean_all_raw_videos": self.cleanup_videos.isChecked(),
            "clean_raw_videos_older_than_days": (
                self.video_days.value() if self.auto_video.isChecked() else None
            ),
        }
        if any(options.values()):
            targets = []
            if options["clean_uploaded_cache"]:
                targets.append("已上传缓存 ZIP")
            if options["clean_all_raw_videos"]:
                targets.append("全部原始视频")
            elif options["clean_raw_videos_older_than_days"]:
                targets.append(f"超过 {self.video_days.value()} 天的原始视频")
            if QMessageBox.question(
                self, "确认存储清理",
                "即将清理：" + "、".join(targets) + "。未上传正式实验 ZIP 受保护，是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                return
        self._flush_pending_metadata_save()
        self._storage_busy.add("gc")
        self.backend.storage.submit(
            "gc", partial(self.backend.cleanup, options, copy.deepcopy(self.config.gc)),
        )
        self._update_cloud_buttons()

    def _update_details_view(self, record: LocalSessionRecord) -> None:
        quality = json.dumps(record.quality, ensure_ascii=False, indent=2, sort_keys=True)
        local_time = format_local_datetime_tooltip(record.created_utc or record.finalized_utc)
        text = (
            f"实验名称 {record.display_name}\n"
            f"会话 {record.session_id}\n"
            f"采集时间 {local_time}\n"
            f"路径 {record.bundle_path}\n"
            f"模式 {record.mode} · 任务 {record.task} · 手 {record.hand_side}\n"
            f"受试者 {record.subject_id or '未填'} · 备注 {record.notes or '无'}\n"
            f"EMG {record.sample_rate_hz} Hz · 视觉 {record.rate_hint_fps} FPS · "
            f"来源 {record.source_kind}\n"
            f"SHA-256 {record.sha256}\n\n质量诊断\n{quality}"
        )
        if text != self._details_text:
            self.details.setPlainText(text)
            self._details_text = text

    def _rebuild_tag_chips(self, record: LocalSessionRecord | None) -> None:
        key = (record.session_id, tuple(sorted(record.tags.items()))) if record else None
        if key == self._tag_chips_key:
            return
        self._tag_chips_key = key
        while self.tags_chip_row.count():
            item = self.tags_chip_row.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self.empty_tags_label:
                widget.setParent(None)
                widget.deleteLater()
        if record is None or not record.tags:
            self.empty_tags_label.show()
            self.tags_chip_row.addWidget(self.empty_tags_label)
            self.tags_chip_row.invalidate()
            self.tags_container.updateGeometry()
            return
        self.empty_tags_label.hide()
        for name, value in sorted(record.tags.items()):
            text = f"{name}={value}  ×" if value else f"{name}  ×"
            chip = QPushButton(text, self.tags_container)
            chip.setProperty("role", "chipToggle")
            chip.setProperty("tag_name", name)
            chip.setToolTip(f"点击移除标签「{name}」")
            chip.clicked.connect(self._on_tag_chip_clicked)
            self.tags_chip_row.addWidget(chip)
        self.tags_chip_row.invalidate()
        self.tags_container.updateGeometry()

    def _on_tag_chip_clicked(self) -> None:
        btn = self.sender()
        if btn is not None:
            tag = btn.property("tag_name")
            if tag:
                self.remove_session_tag(str(tag))

    def _set_list_feedback(self, message: str, *, tooltip: str = "") -> None:
        self.list_status_label.setText(message)
        self.list_status_label.setToolTip(tooltip)
        self.list_status_label.setVisible(bool(message))

    def _render_upload_state(self, record: LocalSessionRecord) -> None:
        state = self._cloud_state.get(record.session_id, {})
        job, mirror = self._upload_job(record), state.get("mirror")
        exp_id = mirror.get("experiment_id") if mirror else None
        frozen = bool(self.upload_manager and self.upload_manager.gate.frozen
                      and self._is_upload_locked(record.session_id))
        status = job.get("status")

        if frozen and status in {"queued", "uploading", "ingesting", "paused"}:
            self.upload_state_pill.set_status("因采集暂停", "warning")
            self.upload_progress_bar.setRange(0, 100)
            sent, total, pct = self._upload_progress(job, record)
            self.upload_progress_bar.setValue(pct)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText(
                f"{pct}% · {_format_bytes(sent)} / {_format_bytes(total)}"
            )
            self.upload_status.setText("采集进行中已自动冻结上传；停止采集后可恢复续传。")
            return

        if status == "queued":
            self.upload_state_pill.set_status("排队中", "warning")
            self.upload_progress_bar.setRange(0, 0)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText("排队等待")
            self.upload_status.setText("上传任务已排队等待后台执行…")
        elif status == "uploading":
            sent, total, pct = self._upload_progress(job, record)
            pct = min(99, pct)
            self.upload_state_pill.set_status("分片上传中", "accent")
            self.upload_progress_bar.setRange(0, 100)
            self.upload_progress_bar.setValue(pct)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText(
                f"{pct}% · {_format_bytes(sent)} / {_format_bytes(total)}"
            )
            self.upload_status.setText("正在按 5 MiB 分片断点上传…")
        elif status == "ingesting":
            self.upload_state_pill.set_status("平台处理中", "warning")
            self.upload_progress_bar.setRange(0, 0)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText("服务端转换中")
            self.upload_status.setText("文件已传完，正在等待平台完成入库与实验生成…")
        elif status == "paused":
            sent, _, pct = self._upload_progress(job, record)
            self.upload_state_pill.set_status("已暂停(可续传)", "warning")
            self.upload_progress_bar.setRange(0, 100)
            self.upload_progress_bar.setValue(pct)
            self.upload_progress_bar.show()
            self.upload_progress_label.setText(f"{pct}% · {_format_bytes(sent)}")
            self.upload_status.setText(
                f"已传输 {_format_bytes(sent)}，点击“上传到平台”可断点续传。"
            )
        elif status == "failed":
            self.upload_state_pill.set_status("上传失败", "danger")
            self.upload_progress_bar.hide()
            self.upload_progress_label.setText("")
            self.upload_status.setText("上传失败。点击“上传到平台”可重试或续传。")
        elif status == "completed" or record.uploaded:
            self.upload_state_pill.set_status("已上传", "positive")
            self.upload_progress_bar.hide()
            self.upload_progress_label.setText("")
            if exp_id is not None:
                self.upload_status.setText(
                    f"已完成上传与入库 · 平台实验 #{exp_id}，可打开 Web 回放。"
                )
            else:
                self.upload_status.setText(
                    "已上传至平台；等待平台返回实验 ID 或点击“同步云端实验”。"
                )
        else:
            elig = self._upload_eligibility(record)
            if not elig.eligible:
                self.upload_state_pill.set_status("仅本地保存", "warning")
                self.upload_progress_bar.hide()
                self.upload_progress_label.setText("")
                self.upload_status.setText(elig.user_message)
            else:
                self.upload_state_pill.set_status("未上传", "neutral")
                self.upload_progress_bar.hide()
                self.upload_progress_label.setText("")
                self.upload_status.setText("尚未上传；点击“上传到平台”开始分片上传。")



__all__ = ["ApiError", "SessionManagementPanel"]
