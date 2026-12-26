"""Reusable Qt widgets for the workbench control panels and monitors."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import QPoint, QRect, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class FlowLayout(QLayout):
    """Wrap child widgets by complete block without mid-widget splitting."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        h_spacing: int = 6,
        v_spacing: int = 4,
    ) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h_spacing = int(h_spacing)
        self._v_spacing = int(v_spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize(0, 0)
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, *, apply: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(
            margins.left(), margins.top(), -margins.right(), -margins.bottom()
        )
        avail_w = max(1, effective.width())
        rows: list[list[tuple[QLayoutItem, QSize]]] = []
        cur_row: list[tuple[QLayoutItem, QSize]] = []
        cur_x = 0

        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            hint = item.sizeHint()
            item_w = min(hint.width(), avail_w)
            item_size = QSize(item_w, hint.height())
            needed_x = item_w if not cur_row else cur_x + self._h_spacing + item_w
            if cur_row and needed_x > avail_w:
                rows.append(cur_row)
                cur_row = [(item, item_size)]
                cur_x = item_w
            else:
                cur_row.append((item, item_size))
                cur_x = needed_x
        if cur_row:
            rows.append(cur_row)

        y = effective.y()
        for row_idx, row in enumerate(rows):
            line_h = max((sz.height() for _, sz in row), default=0)
            if apply:
                x = effective.x()
                for item, sz in row:
                    y_off = (line_h - sz.height()) // 2
                    item.setGeometry(QRect(QPoint(x, y + y_off), sz))
                    x += sz.width() + self._h_spacing
            y += line_h
            if row_idx < len(rows) - 1:
                y += self._v_spacing
        return (y - rect.y()) + margins.bottom()


class StatusPill(QLabel):
    clicked = Signal()

    def __init__(self, text: str = "", tone: str = "neutral", parent: QWidget | None = None):
        super().__init__(text, parent)
        self._clickable = False
        self.setProperty("role", "metric")
        self.setProperty("tone", tone)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def set_clickable(self, clickable: bool = True, tooltip: str = "") -> None:
        self._clickable = bool(clickable)
        if self._clickable:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        else:
            self.unsetCursor()
            self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if self.property("clickable") != self._clickable:
            self.setProperty("clickable", self._clickable)
            self.style().unpolish(self)
            self.style().polish(self)
            self.ensurePolished()
            self.updateGeometry()
        if tooltip:
            self.setToolTip(tooltip)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if self._clickable and event.key() in (
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Space,
        ):
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if (
            self._clickable
            and event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.position().toPoint())
        ):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def set_status(self, text: str, tone: str = "neutral") -> None:
        self.setText(text)
        if self.property("tone") != tone:
            self.setProperty("tone", tone)
            self.style().unpolish(self)
            self.style().polish(self)
        self.ensurePolished()
        self.updateGeometry()
        self.update()


class MetricBadge(StatusPill):
    def __init__(self, label: str, value: str = "—", parent: QWidget | None = None):
        self.metric_label = label
        super().__init__(f"{label} {value}", parent=parent)

    def set_value(self, value: str, tone: str = "neutral") -> None:
        self.set_status(f"{self.metric_label} {value}", tone)


class CollapsibleSectionCard(QFrame):
    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        summary: str = "",
        *,
        expanded: bool = False,
        subtle: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setProperty("role", "subtleCard" if subtle else "surface")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)
        header = QHBoxLayout()
        header.setSpacing(8)
        self.toggle = QToolButton(self)
        self.toggle.setProperty("role", "section")
        self.toggle.setText(title)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setCheckable(True)
        self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.summary = StatusPill(summary, parent=self)
        self.summary.setVisible(bool(summary))
        header.addWidget(self.toggle, 1)
        header.addWidget(self.summary)
        layout.addLayout(header)
        self.body = QWidget(self)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 2, 0, 2)
        self.body_layout.setSpacing(8)
        layout.addWidget(self.body)
        self.toggle.toggled.connect(self.set_expanded)
        self.set_expanded(expanded)

    def set_expanded(self, expanded: bool) -> None:
        with QSignalBlocker(self.toggle):
            self.toggle.setChecked(expanded)
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.body.setVisible(expanded)
        self.toggled.emit(expanded)

    @property
    def expanded(self) -> bool:
        return self.toggle.isChecked()


class LabeledSliderSpin(QWidget):
    value_changed = Signal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        value: float,
        *,
        decimals: int = 0,
        suffix: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._scale = 10**decimals
        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setAccessibleName(label)
        if decimals:
            self.spinbox = QDoubleSpinBox(self)
            self.spinbox.setDecimals(decimals)
            self.spinbox.setSingleStep(1 / self._scale)
        else:
            self.spinbox = QSpinBox(self)
        self.spinbox.setSuffix(suffix)
        self.spinbox.setKeyboardTracking(False)
        self.spinbox.setAccessibleName(label)
        self.spinbox.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.spinbox.setMinimumWidth(96)
        caption = QLabel(label, self)
        caption.setBuddy(self.spinbox)
        controls = QHBoxLayout()
        controls.setSpacing(8)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.spinbox)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(caption)
        layout.addLayout(controls)
        self.set_range(minimum, maximum)
        self.set_value(value)
        self.slider.valueChanged.connect(self._from_slider)
        self.spinbox.valueChanged.connect(self._from_spinbox)

    def value(self) -> int | float:
        return self.spinbox.value()

    def set_range(self, minimum: float, maximum: float) -> None:
        under = round(minimum * self._scale)
        over = round(maximum * self._scale)
        with QSignalBlocker(self.slider), QSignalBlocker(self.spinbox):
            self.slider.setRange(under, over)
            self.spinbox.setRange(
                self._numeric_value(under), self._numeric_value(over)
            )
            self.slider.setValue(round(self.value() * self._scale))

    def set_value(self, value: float) -> None:
        with QSignalBlocker(self.slider), QSignalBlocker(self.spinbox):
            steps = round(value * self._scale)
            self.spinbox.setValue(self._numeric_value(steps))
            self.slider.setValue(round(self.value() * self._scale))

    def _numeric_value(self, steps: int) -> float | int:
        return steps if self._scale == 1 else steps / self._scale

    def _from_slider(self, steps: int) -> None:
        self.spinbox.setValue(self._numeric_value(steps))

    def _from_spinbox(self, value: float) -> None:
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(value * self._scale))
        self.value_changed.emit(value)


class DeviceSelectorRow(QWidget):
    refresh_requested = Signal()

    def __init__(self, label: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.device = QComboBox(self)
        self.device.setAccessibleName(label)
        self.device.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.device.setMinimumContentsLength(6)
        self.device.setMinimumWidth(0)
        self.device.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.refresh = QPushButton("刷新", self)
        self.refresh.setAccessibleName(f"刷新{label}")
        self.refresh.clicked.connect(self.refresh_requested)
        self.status = StatusPill("待选择", parent=self)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.device, 1)
        layout.addWidget(self.refresh)
        layout.addWidget(self.status)

    def set_options(self, choices: Iterable[tuple[str, object]], selected: object) -> None:
        with QSignalBlocker(self.device):
            self.device.clear()
            selected_index = -1
            for index, (label, value) in enumerate(choices):
                self.device.addItem(label, value)
                if value == selected:
                    selected_index = index
            self.device.setCurrentIndex(selected_index)


class ActionBanner(QFrame):
    """Non-intrusive inline feedback banner with optional quick action."""

    action_triggered = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "banner")
        self.setProperty("tone", "neutral")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 6, 16, 6)
        layout.setSpacing(10)
        self.label = QLabel(self)
        self.label.setWordWrap(True)
        self.action_button = QPushButton(self)
        self.action_button.setProperty("role", "ghost")
        self.action_button.hide()
        self.action_button.clicked.connect(self.action_triggered)
        self.dismiss_button = QPushButton("关闭", self)
        self.dismiss_button.setProperty("role", "ghost")
        self.dismiss_button.clicked.connect(self.hide)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.action_button)
        layout.addWidget(self.dismiss_button)
        self.hide()

    def set_message(
        self,
        text: str,
        *,
        tone: str = "neutral",
        action_label: str | None = None,
    ) -> None:
        if not text:
            self.hide()
            return
        self.label.setText(text)
        if self.property("tone") != tone:
            self.setProperty("tone", tone)
            self.style().unpolish(self)
            self.style().polish(self)
        if action_label:
            self.action_button.setText(action_label)
            self.action_button.show()
        else:
            self.action_button.hide()
        self.show()


class KeyValueGrid(QWidget):
    """Compact two-column metadata table with aligned values."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(14)
        self._grid.setVerticalSpacing(6)
        self._grid.setColumnMinimumWidth(0, 96)
        self._grid.setColumnStretch(1, 1)
        self._rows: list[tuple[QLabel, QLabel]] = []

    def set_items(self, items: Iterable[tuple[str, str]]) -> None:
        entries = list(items)
        while len(self._rows) > len(entries):
            name_lbl, val_lbl = self._rows.pop()
            self._grid.removeWidget(name_lbl)
            self._grid.removeWidget(val_lbl)
            name_lbl.deleteLater()
            val_lbl.deleteLater()
        for index, (key, value) in enumerate(entries):
            if index < len(self._rows):
                name_lbl, val_lbl = self._rows[index]
                name_lbl.setText(key)
                val_lbl.setText(value)
            else:
                name_lbl = QLabel(key, self)
                name_lbl.setProperty("role", "caption")
                name_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                val_lbl = QLabel(value, self)
                val_lbl.setWordWrap(True)
                val_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                self._grid.addWidget(name_lbl, index, 0)
                self._grid.addWidget(val_lbl, index, 1)
                self._rows.append((name_lbl, val_lbl))


__all__ = [
    "ActionBanner",
    "CollapsibleSectionCard",
    "DeviceSelectorRow",
    "FlowLayout",
    "KeyValueGrid",
    "LabeledSliderSpin",
    "MetricBadge",
    "StatusPill",
]
