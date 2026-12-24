"""Focused S012 tests for the local ledger and management surface."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from emg_client.config.models import AppConfig
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.storage.sqlite_repo import SessionLedger
from tests.gui_wait import wait_panel, wait_until


@pytest.fixture
def qapp(monkeypatch: pytest.MonkeyPatch) -> QApplication:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _bundle(root: Path, session_id: str = "session-1") -> Path:
    path = root / f"{session_id}.zip"
    with ZipFile(path, "w") as bundle:
        bundle.writestr(
            "manifest.json",
            json.dumps(
                {
                    "session_id": session_id,
                    "mode": "discrete",
                    "task": "gesture",
                    "subject_id": "P01",
                    "sample_rate_hz": 2000,
                    "rate_hint_fps": 60,
                    "created_utc": "2026-11-23T10:00:00Z",
                }
            ),
        )
        bundle.writestr(
            "quality.json",
            json.dumps(
                {
                    "source_kind": "ble",
                    "emg_source_kind": "ble",
                    "vision_source_kind": "opencv",
                    "tail_integrity": "verified",
                    "emg_quality_metrics": {"quality_state": "TRACKED"},
                }
            ),
        )
    return path


def test_ledger_discovers_idempotently_filters_and_preserves_metadata(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    ledger = SessionLedger(tmp_path)
    assert [item.session_id for item in ledger.discover_bundles()] == ["session-1"]
    assert [item.session_id for item in ledger.discover_bundles()] == ["session-1"]
    ledger.set_tags("session-1", {"cohort": "baseline"})
    matches = ledger.list_sessions(
        mode="discrete", quality_state="TRACKED", tag_name="cohort", tag_value="baseline"
    )
    assert len(matches) == 1
    assert matches[0].bundle_path == str(bundle.resolve())
    assert matches[0].tags == {"cohort": "baseline"}
    ledger.set_uploaded("session-1")
    assert ledger.list_sessions(uploaded=True)[0].uploaded is True
    with ledger._connect() as db:
        table_names = {
            row["name"]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert {
        "sessions", "tags", "upload_jobs", "cloud_experiment_mirror", "sync_cursor"
    } <= table_names


def test_management_panel_refresh_details_and_explicit_delete(
    tmp_path: Path, monkeypatch, qapp: QApplication,
) -> None:
    _bundle(tmp_path)
    panel = SessionManagementPanel(AppConfig(data_root_dir=str(tmp_path)))
    panel.refresh()
    wait_panel(panel)
    assert panel.table.model().rowCount() == 1
    assert "session-1" in panel.details.toPlainText()
    panel.table.selectRow(0)
    panel.tag_name.setText("cohort")
    panel.tag_value.setText("pilot")
    panel.save_tag_button.click()
    wait_until(lambda: panel.ledger.list_sessions()[0].tags == {"cohort": "pilot"})
    assert panel.ledger.list_sessions()[0].tags == {"cohort": "pilot"}
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    panel.delete_button.click()
    wait_until(lambda: not (tmp_path / "session-1.zip").exists())
    assert not (tmp_path / "session-1.zip").exists()
    assert panel.ledger.list_sessions() == []
    panel.shutdown()
    wait_until(panel.backend.stopped.is_set)
    panel.close()
