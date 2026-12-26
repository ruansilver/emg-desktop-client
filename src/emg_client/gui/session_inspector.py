"""Independent experiment inspector with drafts keyed by session and edit generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFocusEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from emg_client.gui.components import StatusPill
from emg_client.gui.session_model import format_bytes, format_session_quality
from emg_client.storage.sqlite_repo import LocalSessionRecord

_INSPECTOR_MODE_LABELS = {
    "continuous": "连续采集",
    "discrete": "离散手势",
    "emg_only": "仅采集肌电（仅本地）",
}
_EMG_SOURCE_LABELS = {
    "ble": "蓝牙腕带",
    "mock": "Mock 模拟",
    "unknown": "未知来源",
}


def _format_source_summary(record: LocalSessionRecord) -> str:
    quality = record.quality if isinstance(record.quality, dict) else {}
    emg_kind = str(
        quality.get("emg_source_kind") or record.source_kind or "unknown"
    ).strip().lower()
    vision_diag = quality.get("vision_diagnostics")
    vis_kind = str(
        quality.get("vision_source_kind")
        or (vision_diag.get("source_kind") if isinstance(vision_diag, dict) else "")
        or ""
    ).strip().lower()
    is_simulated = bool(
        quality.get("is_simulated_session") is True
        or quality.get("is_mock_emg") is True
        or emg_kind == "mock"
        or vis_kind == "synthetic"
    )
    emg_label = _EMG_SOURCE_LABELS.get(emg_kind, str(record.source_kind or "未知来源"))
    if record.mode == "emg_only":
        source_label = (
            f"{emg_label}（含模拟源）"
            if is_simulated and emg_kind != "mock"
            else emg_label
        )
        return f"{source_label} · EMG {record.sample_rate_hz} Hz · 无视觉链路"
    if vis_kind == "synthetic" and emg_kind == "ble":
        source_label = "蓝牙腕带 + 模拟视觉"
    elif vis_kind == "synthetic" and emg_kind == "mock":
        source_label = "Mock 模拟 + 模拟视觉"
    elif vis_kind == "opencv" and emg_kind == "mock":
        source_label = "Mock 模拟 + 实体摄像头"
    elif is_simulated and emg_kind != "mock":
        source_label = f"{emg_label}（含模拟源）"
    else:
        source_label = emg_label
    return (
        f"{source_label} · EMG {record.sample_rate_hz} Hz · 视觉 {record.rate_hint_fps} FPS"
    )


class _AutoSavePlainTextEdit(QPlainTextEdit):
    editing_committed = Signal()

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.editing_committed.emit()


@dataclass
class Draft:
    values: dict[str, Any]
    generation: int
    submitted: int | None = None
    error: str | None = None


def metadata_values(record: LocalSessionRecord) -> dict[str, Any]:
    return {"experiment_name": record.display_name,
            "subject_id": record.subject_id, "hand_side": record.hand_side,
            "task": None if record.task == "free" else record.task, "notes": record.notes}


class SessionInspector(QFrame):
    commit_requested = Signal()
    notes_changed = Signal()
    draft_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.session_id: str | None = None
        self.record: LocalSessionRecord | None = None
        self.drafts: dict[str, Draft] = {}
        self._populating = False
        self._generation = 0
        self._build_ui()
        self.meta_name_edit.textChanged.connect(self._remember)
        self.meta_subject_edit.textChanged.connect(self._remember)
        self.meta_task_edit.textChanged.connect(self._remember)
        # Remember the hand value before the commit signal fires.
        self.meta_hand_combo.currentIndexChanged.disconnect(self.commit_requested)
        self.meta_hand_combo.currentIndexChanged.connect(self._hand_changed)

    def _build_ui(self) -> None:
        self.setProperty("role", "surface")
        summary_box = QVBoxLayout(self)
        summary_box.setContentsMargins(12, 10, 12, 10)
        summary_box.setSpacing(8)
        summary_hdr = QHBoxLayout()
        self.summary_title_label = QLabel("实验摘要（可编辑）")
        self.summary_title_label.setProperty("role", "monitorTitle")
        self.selected_quality_pill = StatusPill("未选择")
        summary_hdr.addWidget(self.summary_title_label)
        summary_hdr.addStretch(1)
        summary_hdr.addWidget(self.selected_quality_pill)
        summary_box.addLayout(summary_hdr)

        self.summary_grid_widget = QWidget()
        self.summary_grid = QGridLayout(self.summary_grid_widget)
        self.summary_grid.setContentsMargins(0, 0, 0, 0)
        self.summary_grid.setHorizontalSpacing(12)
        self.summary_grid.setVerticalSpacing(6)
        self.summary_grid.setColumnMinimumWidth(0, 86)
        self.summary_grid.setColumnStretch(1, 1)

        def _add_summary_row(
            row_idx: int, label_text: str, field_widget: QWidget, *, top_align: bool = False
        ) -> None:
            lbl = QLabel(label_text, self.summary_grid_widget)
            lbl.setProperty("role", "caption")
            align = Qt.AlignmentFlag.AlignLeft | (
                Qt.AlignmentFlag.AlignTop if top_align else Qt.AlignmentFlag.AlignVCenter
            )
            lbl.setAlignment(align)
            self.summary_grid.addWidget(lbl, row_idx, 0)
            self.summary_grid.addWidget(field_widget, row_idx, 1)

        def _ro_value(default_text: str) -> QLabel:
            lbl = QLabel(default_text, self.summary_grid_widget)
            lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            lbl.setWordWrap(True)
            return lbl

        self.summary_session_label = _ro_value("未选择实验")
        self.summary_session_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.summary_mode_label = _ro_value("—")

        self.meta_name_edit = QLineEdit(self.summary_grid_widget)
        self.meta_name_edit.setPlaceholderText("留空恢复默认时间名称")
        self.meta_name_edit.setAccessibleName("实验名称")
        self.meta_name_edit.setMaxLength(200)
        self.meta_name_edit.editingFinished.connect(self.commit_requested)

        self.meta_subject_edit = QLineEdit(self.summary_grid_widget)
        self.meta_subject_edit.setPlaceholderText("输入受试者 ID（回车或失焦自动保存）")
        self.meta_subject_edit.setAccessibleName("受试者 ID")
        self.meta_subject_edit.editingFinished.connect(self.commit_requested)

        self.meta_hand_combo = QComboBox(self.summary_grid_widget)
        self.meta_hand_combo.setAccessibleName("采集手别")
        self.meta_hand_combo.addItem("右手", "right")
        self.meta_hand_combo.addItem("左手", "left")
        self.meta_hand_combo.addItem("未指定", "unknown")
        self.meta_hand_combo.currentIndexChanged.connect(self.commit_requested)

        self.meta_task_edit = QLineEdit(self.summary_grid_widget)
        self.meta_task_edit.setPlaceholderText("如 Pinch / Fist（留空为 free）")
        self.meta_task_edit.setAccessibleName("实验任务")
        self.meta_task_edit.editingFinished.connect(self.commit_requested)

        self.meta_notes_edit = _AutoSavePlainTextEdit(self.summary_grid_widget)
        self.meta_notes_edit.setPlaceholderText("输入实验备注（停顿、失焦或切换实验自动保存）")
        self.meta_notes_edit.setAccessibleName("实验备注")
        self.meta_notes_edit.setTabChangesFocus(True)
        self.meta_notes_edit.setFixedHeight(64)
        self.meta_notes_edit.editing_committed.connect(self.commit_requested)
        self.meta_notes_edit.textChanged.connect(self._notes_changed)

        self.summary_source_label = _ro_value("—")
        self.summary_size_label = _ro_value("—")

        _add_summary_row(0, "实验名称", self.meta_name_edit)
        _add_summary_row(1, "会话 ID", self.summary_session_label)
        _add_summary_row(2, "采集模式", self.summary_mode_label)
        _add_summary_row(3, "受试者 ID", self.meta_subject_edit)
        _add_summary_row(4, "采集手别", self.meta_hand_combo)
        _add_summary_row(5, "实验任务", self.meta_task_edit)
        _add_summary_row(6, "实验备注", self.meta_notes_edit, top_align=True)
        _add_summary_row(7, "来源与采样", self.summary_source_label)
        _add_summary_row(8, "文件大小", self.summary_size_label)
        summary_box.addWidget(self.summary_grid_widget)

        self.meta_status_label = QLabel(
            "修改实验名称、受试者、手别、任务或备注后将自动保存至本地 ZIP 与台账。"
        )
        self.meta_status_label.setProperty("role", "caption")
        self.meta_status_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.meta_status_label.setWordWrap(True)
        summary_box.addWidget(self.meta_status_label)


    def values(self) -> dict[str, Any]:
        return {
            "experiment_name": self.meta_name_edit.text().strip(),
            "subject_id": self.meta_subject_edit.text().strip() or None,
            "hand_side": str(self.meta_hand_combo.currentData() or "unknown"),
            "task": self.meta_task_edit.text().strip() or None,
            "notes": self.meta_notes_edit.toPlainText().strip() or None,
        }

    def _remember(self, *_args: object) -> None:
        if self._populating or not self.session_id:
            return
        self._generation += 1
        previous = self.drafts.get(self.session_id)
        self.drafts[self.session_id] = Draft(
            self.values(), self._generation, previous.submitted if previous else None,
        )
        self.meta_status_label.setText("编辑尚未保存。")
        self.draft_changed.emit()

    def _notes_changed(self) -> None:
        self._remember()
        if not self._populating:
            self.notes_changed.emit()

    def _hand_changed(self) -> None:
        self._remember()
        if not self._populating:
            self.commit_requested.emit()

    def pending(self) -> tuple[str, int, dict[str, Any]] | None:
        sid = self.session_id
        draft = self.drafts.get(sid)
        if draft is None or draft.submitted == draft.generation:
            return None
        if self.record and draft.values == metadata_values(self.record) and draft.submitted is None:
            self.drafts.pop(sid, None)
            return None
        draft.submitted = draft.generation
        draft.error = None
        return sid, draft.generation, dict(draft.values)

    def acknowledge(self, sid: str, generation: int, record: LocalSessionRecord) -> None:
        draft = self.drafts.get(sid)
        if draft and draft.generation == generation:
            self.drafts.pop(sid, None)
        if sid == self.session_id:
            self.show_record(record)

    def fail(self, sid: str, generation: int, error: str) -> None:
        draft = self.drafts.get(sid)
        if draft and draft.submitted == generation:
            draft.submitted = None
            draft.error = error
        if sid == self.session_id and draft and draft.generation == generation:
            self.meta_status_label.setText(f"自动保存失败，输入已保留：{error}")

    def show_record(self, record: LocalSessionRecord | None) -> None:
        same = record is not None and self.session_id == record.session_id
        self.session_id = record.session_id if record else None
        self.record = record
        draft = self.drafts.get(self.session_id)
        self._populating = True
        try:
            if not same or draft is None:
                values = draft.values if draft else metadata_values(record) if record else {}
                # Do not replace an unchanged text editor: it would reset cursor/selection.
                name = values.get("experiment_name") or ""
                if self.meta_name_edit.text() != name:
                    self.meta_name_edit.setText(name)
                subject = values.get("subject_id") or ""
                if self.meta_subject_edit.text() != subject:
                    self.meta_subject_edit.setText(subject)
                self.meta_hand_combo.setCurrentIndex(
                    self.meta_hand_combo.findData(values.get("hand_side", "unknown")),
                )
                task = values.get("task") or ""
                if self.meta_task_edit.text() != task:
                    self.meta_task_edit.setText(task)
                notes = values.get("notes") or ""
                if self.meta_notes_edit.toPlainText() != notes:
                    self.meta_notes_edit.setPlainText(notes)
            if record is None:
                self.summary_session_label.setText("未选择实验")
                self.summary_mode_label.setText("—")
                self.summary_source_label.setText("—")
                self.summary_size_label.setText("—")
                self.selected_quality_pill.set_status("未选择", "neutral")
                self.selected_quality_pill.setToolTip("")
                self.meta_status_label.setText("请在左侧列表选择一条实验记录。")
                return
            self.summary_session_label.setText(record.session_id)
            self.summary_mode_label.setText(
                _INSPECTOR_MODE_LABELS.get(record.mode, record.mode)
            )
            self.summary_source_label.setText(_format_source_summary(record))
            self.summary_size_label.setText(format_bytes(record.size_bytes))
            q_label, q_tone, q_tip = format_session_quality(
                record.mode, record.quality_state
            )
            self.selected_quality_pill.set_status(q_label, q_tone)
            self.selected_quality_pill.setToolTip(q_tip)
            if draft:
                message = (f"自动保存失败，输入已保留：{draft.error}" if draft.error else
                           "正在保存本地编辑…" if draft.submitted == draft.generation else
                           "编辑尚未保存。")
            elif record.metadata_error:
                message = f"本地编辑已保存，ZIP 同步失败：{record.metadata_error}；可点击重试。"
            elif record.metadata_pending:
                message = "本地编辑已保存，ZIP 正在后台同步。"
            else:
                message = "本地编辑与 ZIP 已同步。"
            self.meta_status_label.setText(message)
        finally:
            self._populating = False

    def set_editable(self, editable: bool) -> None:
        for widget in (self.meta_name_edit, self.meta_subject_edit, self.meta_hand_combo,
                       self.meta_task_edit, self.meta_notes_edit):
            widget.setEnabled(editable)
