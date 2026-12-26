"""Unified lightweight 500 ms delayed hover-help event filter (DEC-008, REQ-008)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, QPoint, QTimer, Slot
from PySide6.QtWidgets import QFormLayout, QLabel, QToolTip, QWidget
from shiboken6 import isValid

DEFAULT_HOVER_DELAY_MS: int = 500


@dataclass(slots=True)
class _HelpEntry:
    widget: QWidget
    static_text: str
    dynamic_provider: Callable[[], str] | None = None


class HoverHelpManager(QObject):
    """Show dynamic-priority parameter help after hovering for 500 ms.

    - Dynamic limitation/state notices always take precedence over static help.
    - Moving away, clicking, typing, or hiding cancels any pending popup immediately.
    - Registers both the target control (and composite children like LabeledSliderSpin)
      and its paired label so hovering either shows the same live guidance.
    """

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        delay_ms: int = DEFAULT_HOVER_DELAY_MS,
    ) -> None:
        super().__init__(parent)
        self.delay_ms = max(0, int(delay_ms))
        self._entries: dict[QWidget, _HelpEntry] = {}
        self._watched_to_owner: dict[QWidget, QWidget] = {}
        self._active_owner: QWidget | None = None
        self._active_anchor: QPoint | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.delay_ms)
        self._timer.timeout.connect(self._show_active_help)

        # Observable state for deterministic offscreen testing and diagnostics.
        self.last_shown_widget: QWidget | None = None
        self.last_shown_text: str = ""
        self.shown_count: int = 0
        self.cancelled_count: int = 0

    @property
    def registered_widgets(self) -> tuple[QWidget, ...]:
        return tuple(self._entries)

    @property
    def is_pending(self) -> bool:
        return self._timer.isActive()

    def register(
        self,
        widget: QWidget,
        static_text: str,
        dynamic_provider: Callable[[], str] | None = None,
        *,
        label: QWidget | None = None,
        form: QFormLayout | None = None,
    ) -> None:
        """Bind static and optional dynamic help to a widget and its label/children."""
        entry = _HelpEntry(
            widget=widget,
            static_text=static_text.strip(),
            dynamic_provider=dynamic_provider,
        )
        self._entries[widget] = entry
        watch_targets: list[QWidget] = [widget]
        if label is None and form is not None:
            found = form.labelForField(widget)
            if isinstance(found, QWidget):
                label = found
        if label is not None:
            watch_targets.append(label)
        # Composite controls (e.g. LabeledSliderSpin) contain inner label/slider/spinbox.
        for child in widget.findChildren(QWidget):
            watch_targets.append(child)
        for target in watch_targets:
            if target not in self._watched_to_owner:
                target.setMouseTracking(True)
                target.installEventFilter(self)
                target.destroyed.connect(self._remove_destroyed)
            self._watched_to_owner[target] = widget

    @Slot()
    def _remove_destroyed(self) -> None:
        # PySide can emit destroyed with a new wrapper. Check the registered ones.
        watched = getattr(self, "_watched_to_owner", None)
        if not watched:
            return
        for target, owner in tuple(watched.items()):
            target_alive, owner_alive = isValid(target), isValid(owner)
            if target_alive and owner_alive:
                continue
            del watched[target]
            if target_alive:  # A paired label can outlive its control.
                target.removeEventFilter(self)
                target.destroyed.disconnect(self._remove_destroyed)
            if self._active_owner is owner:
                self.cancel()
            if not owner_alive:
                self._entries.pop(owner, None)
                if self.last_shown_widget is owner:
                    self.last_shown_widget = None
                    self.last_shown_text = ""

    def resolve_text(self, widget: QWidget) -> str:
        """Resolve live help text: dynamic restriction always precedes static text."""
        owner = self._watched_to_owner.get(widget, widget)
        entry = self._entries.get(owner)
        if entry is None:
            return ""
        dynamic_text = ""
        if entry.dynamic_provider is not None:
            try:
                dynamic_text = str(entry.dynamic_provider() or "").strip()
            except Exception:
                dynamic_text = ""
        if dynamic_text:
            if entry.static_text:
                return f"当前限制：{dynamic_text}\n\n{entry.static_text}"
            return f"当前限制：{dynamic_text}"
        return entry.static_text

    def cancel(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            self.cancelled_count += 1
        self._active_owner = None
        self._active_anchor = None
        QToolTip.hideText()

    def _schedule_for(self, watched: QWidget) -> None:
        owner = self._watched_to_owner.get(watched)
        if owner is None:
            return
        self._active_owner = owner
        anchor = watched.mapToGlobal(QPoint(watched.width() // 2, watched.height()))
        self._active_anchor = anchor
        self._timer.start(self.delay_ms)

    def _show_active_help(self) -> None:
        owner = self._active_owner
        if owner is None or not isValid(owner) or not owner.isVisible():
            self._active_owner = None
            return
        text = self.resolve_text(owner)
        if not text:
            return
        anchor = self._active_anchor or owner.mapToGlobal(
            QPoint(owner.width() // 2, owner.height())
        )
        QToolTip.showText(anchor, text, owner)
        self.last_shown_widget = owner
        self.last_shown_text = text
        self.shown_count += 1

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        # Cyclic GC can clear the Python attributes before Qt destroys the children.
        owners = getattr(self, "_watched_to_owner", None)
        if owners is None:
            return False
        if isinstance(watched, QWidget) and watched in owners:
            etype = event.type()
            if etype in (QEvent.Type.Enter, QEvent.Type.HoverEnter):
                self._schedule_for(watched)
            elif etype in (
                QEvent.Type.Leave,
                QEvent.Type.HoverLeave,
                QEvent.Type.MouseButtonPress,
                QEvent.Type.KeyPress,
                QEvent.Type.Hide,
                QEvent.Type.FocusOut,
            ):
                if self._active_owner is owners[watched]:
                    self.cancel()
            elif etype == QEvent.Type.ToolTip:
                # Suppress Qt's immediate default tooltip so our 500 ms dynamic policy owns display.
                event.accept()
                return True
        return super().eventFilter(watched, event)


def make_form_row_label(text: str, *, role: str | None = None) -> QLabel:
    lbl = QLabel(text)
    if role:
        lbl.setProperty("role", role)
    return lbl


__all__ = [
    "DEFAULT_HOVER_DELAY_MS",
    "HoverHelpManager",
    "make_form_row_label",
]
