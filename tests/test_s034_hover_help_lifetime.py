"""Keep Qt callbacks safe when Python or the widget tree tears down hover help."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QSpinBox, QToolTip, QWidget
from shiboken6 import isValid

from emg_client.config import AppConfig
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.components.hover_help import HoverHelpManager


def _delete(widget: QWidget) -> None:
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)
    assert not isValid(widget)


def _collect_panels() -> None:
    import gc
    import weakref

    from emg_client.config import EmgConfig
    from emg_client.gui.panels.devices import BleDevicePanel

    for _ in range(4):
        panel = BleDevicePanel(EmgConfig())
        manager = weakref.ref(panel.hover_help)
        panel.close()
        del panel
        gc.collect()
        assert manager() is None


def _delete_target() -> None:
    panel = QWidget()
    label = QLabel(panel)
    target = QSpinBox(panel)
    other = QSpinBox(panel)
    manager = HoverHelpManager(panel)
    manager.register(target, "first", label=label)
    manager.register(other, "second")
    other.hide()
    panel.show()
    QApplication.sendEvent(label, QEvent(QEvent.Type.Enter))
    assert manager.is_pending
    _delete(target)
    assert not manager.is_pending
    assert manager.registered_widgets == (other,)
    assert manager.resolve_text(label) == ""
    QApplication.sendEvent(label, QEvent(QEvent.Type.Enter))
    assert not manager.is_pending
    QTest.qWait(650)
    assert manager.shown_count == 0 and not QToolTip.isVisible()
    other.show()
    QApplication.sendEvent(other, QEvent(QEvent.Type.Enter))
    assert manager.is_pending
    QTest.qWait(650)
    assert manager.last_shown_widget is other and manager.last_shown_text == "second"
    _delete(other)
    assert manager.last_shown_widget is None and not manager.registered_widgets
    _delete(panel)
    assert not isValid(manager)


def _close_workbench() -> None:
    window = EmgMainWindow(AppConfig(data_root_dir=str(Path.cwd())))
    window._credential_restore_active = False
    window.show()
    window.open_drawer_section("ble")
    QApplication.processEvents()
    panel = window.ble_panel
    manager = panel.hover_help
    assert manager.delay_ms == 500
    QApplication.sendEvent(panel.reorder_window, QEvent(QEvent.Type.Enter))
    assert manager.is_pending
    assert window.close()
    assert not manager.is_pending
    QTest.qWait(650)
    assert manager.shown_count == 0 and not QToolTip.isVisible()
    _delete(window)
    assert not isValid(manager)


_CASES = {"collect": _collect_panels, "target": _delete_target, "window": _close_workbench}


@pytest.mark.parametrize("case", _CASES)
def test_hover_help_teardown(case: str, tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case],
        cwd=tmp_path,
        env={
            **os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        capture_output=True, encoding="utf-8", timeout=30,
    )
    assert result.returncode == 0, result.stderr
    # PySide can log Python override failures even when the process exits successfully.
    assert "Traceback" not in result.stderr, result.stderr[:1000]
    assert "Error calling Python override" not in result.stderr
    assert "Error:" not in result.stderr, result.stderr[:1000]


if __name__ == "__main__":
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    _CASES[sys.argv[1]]()
