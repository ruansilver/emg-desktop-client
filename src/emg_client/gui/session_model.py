"""GUI-thread snapshots for the experiment table; sorting is a background SQL query."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QHeaderView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionButton,
    QStyleOptionViewItem,
    QTableView,
)

from emg_client.storage.naming import format_local_datetime_minute, format_local_datetime_tooltip
from emg_client.storage.sqlite_repo import LocalSessionRecord
from emg_client.storage.upload_eligibility import UploadEligibility, evaluate_ledger_record_fast

_UPLOAD_LABELS = {"queued": "排队中", "ingesting": "入库中", "completed": "已上传",
                  "failed": "失败", "unuploaded": "未上传", "local_only": "仅本地"}
_MODE_LABELS = {"continuous": "连续", "discrete": "离散", "emg_only": "仅肌电"}
_QUALITY_LABELS = {
    "TRACKED": "已追踪",
    "WEAK": "追踪较弱",
    "NO_HAND": "未检出手部",
    "unknown": "未知",
}
_QUALITY_TONES = {
    "TRACKED": "positive",
    "WEAK": "warning",
    "NO_HAND": "danger",
}
QUALITY_FILTER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("全部质量", "all"),
    ("已追踪", "TRACKED"),
    ("追踪较弱", "WEAK"),
    ("未检出手部", "NO_HAND"),
    ("无视觉/未知", "unknown"),
)


def format_session_quality(mode: str, quality_state: str) -> tuple[str, str, str]:
    """Return (display_label, pill_tone, tooltip_with_raw_code) for session quality."""
    raw = (quality_state or "unknown").strip() or "unknown"
    if mode == "emg_only":
        return (
            "无视觉（仅肌电）",
            "neutral",
            f"仅采集肌电模式无视觉链路（原始状态码：{raw}）",
        )
    label = _QUALITY_LABELS.get(raw, raw)
    tone = _QUALITY_TONES.get(raw, "neutral")
    return label, tone, f"{label}（原始状态码：{raw}）"


def _paint_checkbox(painter, area, widget, state, *, enabled=True, selected=False) -> None:
    option = QStyleOptionButton()
    option.initFrom(widget)
    if not enabled:
        option.state &= ~QStyle.StateFlag.State_Enabled
    option.state |= {
        Qt.CheckState.Checked: QStyle.StateFlag.State_On,
        Qt.CheckState.PartiallyChecked: QStyle.StateFlag.State_NoChange,
    }.get(state, QStyle.StateFlag.State_Off)
    style = widget.style()
    rect = style.subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, widget)
    rect.moveCenter(area.center())
    option.rect = rect
    style.drawPrimitive(QStyle.PrimitiveElement.PE_IndicatorCheckBox, option, painter, widget)
    if enabled and state == Qt.CheckState.Unchecked:
        # The native unchecked outline is nearly invisible on a dark table.
        role = QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Text
        color = option.palette.color(role)
        color.setAlpha(145)
        painter.save()
        painter.setPen(color)
        painter.drawRoundedRect(rect.adjusted(1, 1, -2, -2), 2, 2)
        painter.restore()


class _SessionCheckDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index) -> None:
        if option.widget is None:
            super().paint(painter, option, index)
            return
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        item.features &= ~QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        item.widget.style().drawControl(QStyle.ControlElement.CE_ItemViewItem, item, painter,
                                        item.widget)
        _paint_checkbox(
            painter, item.rect, item.widget, index.data(Qt.ItemDataRole.CheckStateRole),
            selected=bool(item.state & QStyle.StateFlag.State_Selected),
        )


def format_bytes(value: int) -> str:
    amount = float(max(0, value))
    for unit in ("B", "KiB", "MiB", "GiB"):
        if amount < 1024.0 or unit == "GiB":
            return f"{amount:.1f} {unit}" if unit != "B" else f"{int(amount)} B"
        amount /= 1024.0
    return "0 B"


@dataclass(frozen=True, slots=True)
class _UploadState:
    status: str
    percent: int | None
    error: str | None
    bundle_sha256: str | None


class SessionTableModel(QAbstractTableModel):
    """Rows contain records, never per-cell widgets. Persistent indexes follow IDs."""

    sort_requested = Signal(int, object)
    checked_changed = Signal()
    (CHECK_COLUMN, TIME_COLUMN, NAME_COLUMN, MODE_COLUMN, SUBJECT_COLUMN, QUALITY_COLUMN,
     SIZE_COLUMN, UPLOAD_COLUMN) = range(8)
    UPLOAD_STATUS_ROLE = Qt.ItemDataRole.UserRole + 1
    UPLOAD_PROGRESS_ROLE = Qt.ItemDataRole.UserRole + 2
    HEADERS = ("", "时间", "实验名称", "模式", "受试者", "质量", "大小", "上传")
    SORT_FIELDS = (None, "sort_utc", "experiment_name", "mode", "subject_id",
                   "quality_state", "size_bytes", "uploaded")

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._records: list[LocalSessionRecord] = []
        self._rows: dict[str, int] = {}
        self._checked: set[str] = set()
        self._upload_states: dict[str, _UploadState] = {}

    @property
    def records(self) -> tuple[LocalSessionRecord, ...]:
        return tuple(self._records)

    @property
    def checked_session_ids(self) -> frozenset[str]:
        return frozenset(self._checked)

    def check_visible(self, *, only_unuploaded: bool = False) -> None:
        visible = set(self._rows)
        checked = (
            {
                record.session_id
                for record in self._records
                if not record.uploaded and self.upload_eligibility_for(record).eligible
            }
            if only_unuploaded
            else visible
        )
        self._set_checked((self._checked - visible) | checked)

    @staticmethod
    def upload_eligibility_for(record: LocalSessionRecord) -> UploadEligibility:
        return evaluate_ledger_record_fast(record)

    def toggle_visible_checks(self) -> None:
        visible = set(self._rows)
        if visible <= self._checked:
            self._set_checked(self._checked - visible)
        else:
            self._set_checked(self._checked | visible)

    def clear_checked(self) -> None:
        self._set_checked(set())

    def forget_session(self, session_id: str) -> None:
        self._set_checked(self._checked - {session_id})
        self.set_upload_state(session_id, None)

    def _emit_check_header_changed(self) -> None:
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, self.CHECK_COLUMN, self.CHECK_COLUMN)

    def _set_checked(self, checked: set[str]) -> None:
        changed = self._checked ^ checked
        if not changed:
            return
        self._checked = checked
        rows = [self._rows[sid] for sid in changed if sid in self._rows]
        if rows:
            # Bulk selection normally changes one contiguous range. Use a single
            # view update across its bounds even when checked and unchecked rows mix.
            first = self.index(min(rows), self.CHECK_COLUMN)
            last = self.index(max(rows), self.CHECK_COLUMN)
            self.dataChanged.emit(first, last, [Qt.ItemDataRole.CheckStateRole])
            self._emit_check_header_changed()
        self.checked_changed.emit()

    def set_records(self, records: Sequence[LocalSessionRecord]) -> None:
        records = list(records)
        ids = [record.session_id for record in records]
        previous = [record.session_id for record in self._records]
        if not previous and ids:
            self.beginInsertRows(QModelIndex(), 0, len(records) - 1)
            self._records = records
            self._rows = {sid: row for row, sid in enumerate(ids)}
            self.endInsertRows()
            self._emit_check_header_changed()
            return
        if ids == previous:
            changed = [i for i, (a, b) in enumerate(zip(self._records, records, strict=True))
                       if a != b]
            self._records = records
            for row in changed:
                self._emit_record_changed(row)
            return
        if set(ids) == set(previous):
            self.layoutAboutToBeChanged.emit()
            indexes = self.persistentIndexList()
            owners = [(previous[index.row()], index.column()) for index in indexes]
            self._records = records
            self._rows = {sid: row for row, sid in enumerate(ids)}
            self.changePersistentIndexList(
                indexes, [self.index(self._rows[sid], col) for sid, col in owners],
            )
            self.layoutChanged.emit()
            return
        # Stop-time additions and deletions normally retain relative order.
        wanted = set(ids)
        retained = [sid for sid in previous if sid in wanted]
        if (len(wanted.symmetric_difference(self._rows)) < 100
                and retained == [sid for sid in ids if sid in self._rows]):
            for row in range(len(self._records) - 1, -1, -1):
                if self._records[row].session_id not in wanted:
                    self.beginRemoveRows(QModelIndex(), row, row)
                    self._records.pop(row)
                    self.endRemoveRows()
            for row, record in enumerate(records):
                if row >= len(self._records) or self._records[row].session_id != record.session_id:
                    self.beginInsertRows(QModelIndex(), row, row)
                    self._records.insert(row, record)
                    self.endInsertRows()
                elif self._records[row] != record:
                    self._records[row] = record
                    self._emit_record_changed(row)
            self._rows = {sid: row for row, sid in enumerate(ids)}
            self._emit_check_header_changed()
            return
        self.beginResetModel()
        self._records = records
        self._rows = {sid: row for row, sid in enumerate(ids)}
        self.endResetModel()
        self._emit_check_header_changed()

    def update_record(self, record: LocalSessionRecord) -> None:
        row = self._rows.get(record.session_id)
        if row is not None and self._records[row] != record:
            self._records[row] = record
            self._emit_record_changed(row)

    def _emit_record_changed(self, row: int) -> None:
        self.dataChanged.emit(
            self.index(row, self.TIME_COLUMN), self.index(row, self.UPLOAD_COLUMN),
        )

    def set_upload_state(
        self, session_id: str, state: str | None, percent: int | None = None,
        error: str | None = None, *, bundle_sha256: str | None = None,
    ) -> None:
        row = self._rows.get(session_id)
        record = self._records[row] if row is not None else None
        previous = self._upload_state_for(record) if record is not None else None
        if state is None:
            self._upload_states.pop(session_id, None)
        else:
            self._upload_states[session_id] = _UploadState(state, percent, error, bundle_sha256)
        if row is not None and record is not None and previous != self._upload_state_for(record):
            index = self.index(row, self.UPLOAD_COLUMN)
            self.dataChanged.emit(index, index, [
                Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole,
                self.UPLOAD_STATUS_ROLE, self.UPLOAD_PROGRESS_ROLE,
            ])

    def _upload_state_for(self, record: LocalSessionRecord) -> _UploadState | None:
        state = self._upload_states.get(record.session_id)
        if state and (state.bundle_sha256 is None or state.bundle_sha256 == record.sha256):
            return state
        return None

    def _upload_data(self, record: LocalSessionRecord, role: int) -> str | int | None:
        state = self._upload_state_for(record)
        eligibility = self.upload_eligibility_for(record)
        fallback = (
            "completed"
            if record.uploaded
            else ("unuploaded" if eligibility.eligible else "local_only")
        )
        status = state.status if state else fallback
        percent = state.percent if state else None
        if role == self.UPLOAD_STATUS_ROLE:
            return status
        if role == self.UPLOAD_PROGRESS_ROLE:
            return percent
        if status in {"uploading", "paused"}:
            prefix = "上传" if status == "uploading" else "暂停"
            label = f"{prefix} {percent or 0}%"
        else:
            label = _UPLOAD_LABELS.get(status, _UPLOAD_LABELS[fallback])
        if role == Qt.ItemDataRole.ToolTipRole:
            if state and state.error:
                return f"{label}\n{state.error}"
            if not eligibility.eligible and not record.uploaded:
                return f"{label}\n{eligibility.reason}"
        return label

    def row_for_session(self, session_id: str | None) -> int:
        return self._rows.get(session_id, -1)

    def rowCount(self, parent=None) -> int:  # noqa: N802
        return 0 if parent is not None and parent.isValid() else len(self._records)

    def columnCount(self, parent=None) -> int:  # noqa: N802
        return 0 if parent is not None and parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if orientation != Qt.Orientation.Horizontal or not 0 <= section < len(self.HEADERS):
            return None
        if section == self.CHECK_COLUMN:
            if role == Qt.ItemDataRole.CheckStateRole:
                count = len(self._checked & self._rows.keys())
                if count == 0:
                    return Qt.CheckState.Unchecked
                if count == len(self._rows):
                    return Qt.CheckState.Checked
                return Qt.CheckState.PartiallyChecked
            if role in {Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.AccessibleTextRole}:
                return "全选或取消勾选当前列表"
        if role == Qt.ItemDataRole.DisplayRole:
            return self.HEADERS[section]
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        flags = super().flags(index)
        if index.isValid() and index.column() == self.CHECK_COLUMN:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def setData(self, index: QModelIndex, value, role=Qt.ItemDataRole.EditRole):  # noqa: N802
        if (not index.isValid() or not 0 <= index.row() < len(self._records)
                or index.column() != self.CHECK_COLUMN or role != Qt.ItemDataRole.CheckStateRole):
            return False
        sid = self._records[index.row()].session_id
        if value in (Qt.CheckState.Checked, Qt.CheckState.Checked.value):
            self._set_checked(self._checked | {sid})
        elif value in (Qt.CheckState.Unchecked, Qt.CheckState.Unchecked.value):
            self._set_checked(self._checked - {sid})
        else:
            return False
        return True

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self._records):
            return None
        record = self._records[index.row()]
        if role == Qt.ItemDataRole.UserRole:
            return record.session_id
        column = index.column()
        if column == self.CHECK_COLUMN:
            if role == Qt.ItemDataRole.CheckStateRole:
                return (Qt.CheckState.Checked if record.session_id in self._checked
                        else Qt.CheckState.Unchecked)
            if role in {Qt.ItemDataRole.ToolTipRole, Qt.ItemDataRole.AccessibleTextRole}:
                return f"勾选上传：{record.display_name}"
        if column == self.UPLOAD_COLUMN and role in {
            Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole,
            self.UPLOAD_STATUS_ROLE, self.UPLOAD_PROGRESS_ROLE,
        }:
            return self._upload_data(record, role)
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            if column == self.TIME_COLUMN:
                stamp = record.created_utc or record.finalized_utc
                if role == Qt.ItemDataRole.ToolTipRole:
                    return format_local_datetime_tooltip(stamp)
                return format_local_datetime_minute(stamp)
            if column == self.NAME_COLUMN:
                if role == Qt.ItemDataRole.ToolTipRole:
                    return f"{record.display_name}\n会话 ID：{record.session_id}"
                return record.display_name
            if column == self.MODE_COLUMN:
                return _MODE_LABELS.get(record.mode, record.mode)
            if column == self.SUBJECT_COLUMN:
                return record.subject_id or "—"
            if column == self.QUALITY_COLUMN:
                label, _tone, tooltip = format_session_quality(
                    record.mode, record.quality_state
                )
                return tooltip if role == Qt.ItemDataRole.ToolTipRole else label
            if column == self.SIZE_COLUMN:
                return format_bytes(record.size_bytes)
        if role == Qt.ItemDataRole.TextAlignmentRole and column == self.SIZE_COLUMN:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def sort(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        if 0 <= column < len(self.SORT_FIELDS) and self.SORT_FIELDS[column] is not None:
            self.sort_requested.emit(column, order)


class SessionCheckHeader(QHeaderView):
    """Render a native tri-state checkbox without turning it into a sort section."""

    def __init__(self, parent: QTableView) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._check_pressed = False

    def paintSection(self, painter, rect, logicalIndex) -> None:  # noqa: N802, N803
        super().paintSection(painter, rect, logicalIndex)
        if logicalIndex != SessionTableModel.CHECK_COLUMN or not rect.isValid():
            return
        model = self.model()
        state = model.headerData(logicalIndex, self.orientation(), Qt.ItemDataRole.CheckStateRole)
        _paint_checkbox(painter, rect, self, state, enabled=bool(model.rowCount()))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        column = self.logicalIndexAt(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and column == SessionTableModel.CHECK_COLUMN:
            self._check_pressed = True
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._check_pressed and event.button() == Qt.MouseButton.LeftButton:
            self._check_pressed = False
            if self.logicalIndexAt(event.position().toPoint()) == SessionTableModel.CHECK_COLUMN:
                self.model().toggle_visible_checks()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if self.logicalIndexAt(event.position().toPoint()) == SessionTableModel.CHECK_COLUMN:
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class SessionTableView(QTableView):
    """Keep checkbox clicks independent of the inspector row selection."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setHorizontalHeader(SessionCheckHeader(self))
        self.setItemDelegateForColumn(SessionTableModel.CHECK_COLUMN, _SessionCheckDelegate(self))
        self._pressed_check_session: str | None = None

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        header = self.horizontalHeader()
        model = self.model()
        if not isinstance(model, SessionTableModel) or not header.count():
            return
        name, upload = model.NAME_COLUMN, model.UPLOAD_COLUMN
        width = self.viewport().width()
        fixed_width = sum(header.sectionSize(col) for col in range(header.count()) if col != name)
        compact = width < fixed_width + 110
        upload_position = name + 1 if compact else header.count() - 1
        if header.visualIndex(upload) != upload_position:
            header.moveSection(header.visualIndex(upload), upload_position)
            header.setSectionResizeMode(
                name, QHeaderView.ResizeMode.Fixed if compact else QHeaderView.ResizeMode.Stretch,
            )
            self.horizontalScrollBar().setValue(0)
        if compact:
            priority_width = sum(
                header.sectionSize(col) for col in (model.CHECK_COLUMN, model.TIME_COLUMN, upload)
            )
            header.resizeSection(name, max(80, min(220, width - priority_width - 8)))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        index = self.indexAt(event.position().toPoint())
        if (event.button() == Qt.MouseButton.LeftButton
                and index.column() == SessionTableModel.CHECK_COLUMN):
            self._pressed_check_session = index.data(Qt.ItemDataRole.UserRole)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._pressed_check_session is not None and event.button() == Qt.MouseButton.LeftButton:
            sid, self._pressed_check_session = self._pressed_check_session, None
            index = self.indexAt(event.position().toPoint())
            if (index.column() == SessionTableModel.CHECK_COLUMN
                    and index.data(Qt.ItemDataRole.UserRole) == sid):
                toggled = (Qt.CheckState.Unchecked if index.data(Qt.ItemDataRole.CheckStateRole)
                           == Qt.CheckState.Checked else Qt.CheckState.Checked)
                self.model().setData(index, toggled, Qt.ItemDataRole.CheckStateRole)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        index = self.indexAt(event.position().toPoint())
        if index.column() == SessionTableModel.CHECK_COLUMN:
            event.accept()
            return
        super().mouseDoubleClickEvent(event)
