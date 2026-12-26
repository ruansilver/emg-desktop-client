"""FB-061: stop receipts, fast checks and the upload guard must describe the same experiment."""

import json
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from PySide6.QtWidgets import QMessageBox

from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEvent
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.gui.controller import WorkbenchController, build_session_stop_summary
from emg_client.storage.sqlite_repo import LocalSessionRecord, SessionLedger
from emg_client.storage.upload_eligibility import (
    MAX_UPLOAD_SIZE_BYTES,
    evaluate_ledger_record_fast,
    evaluate_upload_eligibility,
)
from tests.test_s012_workbench_mon_guardrails_unpacked_help import (
    _close_window,
    _FakeSupervisor,
    _make_window,
)

VALID = {
    "session_id": "this", "schema": "emg-session-bundle", "schema_version": "1.2",
    "file_format": "emg_session_bundle_v1", "files": [], "mode": "continuous",
    "emg_source_kind": "ble", "vision_source_kind": "opencv", "tail_integrity": "verified",
    "recording_duration_sec": 3600,
}


def _summary(bundle, **storage):
    return build_session_stop_summary(
        session={"session_id": "this", "collection_mode": bundle.get("mode", "continuous"),
                 "config": {"emg": {"source_kind": "ble"}, "vision": {"source_kind": "opencv"}}},
        emg_stop={"recording_duration_sec": 1, "tail_integrity": "verified"},
        vision_stop={"session_id": "previous", "source_kind": "opencv"},
        storage_payload={"session_id": "this", "bundle_summary": bundle, **storage},
        save_failed=False,
    )


@pytest.mark.parametrize("changes,quality,code,text", [
    ({"recording_duration_sec": 3599.99}, {}, "eligible", "可在“实验数据”页上传"),
    ({}, {}, "eligible", "可在“实验数据”页上传"),
    ({"recording_duration_sec": 3600.01}, {}, "local_only_duration_exceeded", "超过 1 小时"),
    ({"recording_duration_sec": 3600.000001}, {}, "local_only_duration_exceeded", "超过 1 小时"),
    ({"tail_integrity": "unknown"}, {}, "local_only_integrity_unknown", "无法确认末尾"),
    ({"mode": "discrete"}, {"discrete_event_closure": {"complete": False}},
     "local_only_integrity_unknown", "离散事件记录不完整"),
    ({"emg_source_kind": "mock"}, {}, "local_only_simulated", "含模拟数据"),
    ({"vision_source_kind": "synthetic"}, {}, "local_only_simulated", "含模拟数据"),
    ({}, {"is_mock_emg": True}, "local_only_simulated", "含模拟数据"),
    ({"is_simulated_session": True}, {}, "local_only_simulated", "含模拟数据"),
    ({"emg_source_kind": None}, {}, "local_only_simulated", "无法确认数据来源"),
    ({"vision_source_kind": None}, {}, "local_only_simulated", "无法确认数据来源"),
    ({"emg_source_kind": "unknown"}, {}, "local_only_simulated", "无法确认数据来源"),
    ({"emg_source_kind": None, "vision_source_kind": None},
     {"source_kind": "ble", "vision_diagnostics": {"source_kind": "opencv"}},
     "eligible", "可在“实验数据”页上传"),
    ({"mode": "emg_only"}, {}, "local_only_emg_only", "仅采集肌电"),
])
def test_stop_and_index_use_published_evidence(tmp_path, changes, quality, code, text):
    manifest = {k: v for k, v in (VALID | changes).items() if v is not None}
    path = tmp_path / "this.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("quality.json", json.dumps(quality))
    ledger = SessionLedger(tmp_path)
    ledger.register_bundle(path)
    checked = evaluate_upload_eligibility(path)
    assert checked.code == code and text in checked.reason
    assert evaluate_ledger_record_fast(ledger.get_session("this")) == checked
    assert evaluate_upload_eligibility(path, verify_member_hashes=False) == checked
    result = _summary({
        "manifest": manifest, "quality": quality, "zip_path": str(path),
        "zip_size_bytes": path.stat().st_size, "mode": manifest["mode"],
    })
    assert result["upload_eligible"] == checked.eligible
    assert result["upload_reason"] == checked.reason
    for key in ("detail_text", "one_line"):
        assert result[key].startswith("已保存在本机。" + checked.reason)
        assert "DEC-" not in result[key] and "source_kind" not in result[key]
        if "无法确认数据来源" in text:
            assert "模拟" not in result[key]
        if code == "local_only_duration_exceeded":
            assert str(changes["recording_duration_sec"]) in result[key]
    assert result["should_popup"] == (manifest["tail_integrity"] == "unknown")


def test_missing_proof_is_neither_simulation_nor_a_confirmed_save():
    receipt = {"zip_path": "this.zip"}
    assert "无法确认数据来源" in _summary(receipt)["upload_reason"]
    huge = _summary({**receipt, "manifest": VALID, "zip_size_bytes": MAX_UPLOAD_SIZE_BYTES + 1})
    assert not huge["upload_eligible"] and "2 GiB" in huge["upload_reason"]
    for result in (_summary({}), _summary({"emg_raw_rows": 10}),
                   _summary(receipt, session_active=True),
                   _summary({**receipt, "session_id": "previous"}),
                   _summary({**receipt, "manifest": {**VALID, "session_id": "previous"}})):
        assert not result["upload_eligible"] and not result["local_path"]
        assert "已保存" not in result["detail_text"]
    # Existing 1.0/1.1 legacy rules still apply.
    assert evaluate_upload_eligibility({"schema_version": "1.1"}).eligible


@pytest.mark.parametrize("field", ["partial_dir", "recovery_path", "preserved_path", None])
def test_save_error_shows_only_a_confirmed_directory(tmp_path, field, caplog):
    win = _make_window(tmp_path)
    popups = []
    ctrl = WorkbenchController(
        win, _FakeSupervisor(), None, prepare_camera_on_start=False, prepare_emg_on_start=False,
        stop_summary_presenter=popups.append,
    )
    try:
        ctrl._session = {"session_id": "this"}
        ctrl._state = "stopping"
        ctrl._pending["done"] = Command.STOP_SESSION
        directory = tmp_path / "this.partial"
        payload = {"session_id": "this", "error": "Failed to finalize P4: OSError",
                   "bundle_summary": {"zip_path": "wrong.zip"}, "save_failed": True}
        if field:
            directory.mkdir()
            payload[field] = str(directory)
        ctrl.handle_status(StatusEvent(
            Event.ERROR if field != "partial_dir" else Event.SESSION_STOPPED,
            Role.P4_STORAGE, 4, "done", payload=payload,
        ))
        summary, = popups
        assert ctrl._state == "idle" and not summary["upload_eligible"]
        assert summary["save_error"] in caplog.text
        assert win.notice.text() == summary["save_message"]
        for text in (win.notice.text(), win.notice.toolTip(), summary["detail_text"]):
            assert all(value not in text for value in ("已保存", "wrong.zip", "P4", "OSError"))
        if field:
            assert f"实验包未生成，无法上传。文件保留在“{directory}”。" in summary["detail_text"]
            directory.rmdir()
            assert not _summary({}, save_failed=True, **{field: str(directory)})["local_path"]
        else:
            assert summary["detail_text"].startswith("保存失败。尚未确认文件是否保留。")
    finally:
        ctrl.close()
        _close_window(win)


def test_hidden_selection_failed_job_and_delete_default(tmp_path, monkeypatch):
    win = _make_window(tmp_path)
    panel = win.session_panel
    blocked = LocalSessionRecord("local", "local.zip", quality={"schema_version": "1.2"})
    allowed = LocalSessionRecord("allowed", "allowed.zip", quality=VALID)
    try:
        panel._persisted_jobs["local"] = {
            "status": "failed", "file_hash": blocked.sha256, "error": "ValueError",
        }
        panel._replace_records([blocked])
        panel.table_model.check_visible()
        panel._batch_outcomes = {"local": False}
        panel._update_batch_controls()
        for button in (panel.upload_button, panel.batch_upload_button, panel.retry_failed_button):
            assert not button.isEnabled() and "无法确认数据来源" in button.toolTip()
        assert "无法确认数据来源" in panel.upload_status.text()
        assert panel.upload_status.text() == panel.upload_availability.text()
        assert "重试" not in panel.upload_status.text()
        panel._replace_records([allowed])
        assert not panel.batch_upload_button.isEnabled()
        assert not panel.retry_failed_button.isEnabled()
        start = Mock()
        monkeypatch.setattr(panel, "_start_uploads", start)
        panel.upload_checked()
        panel.retry_failed_uploads()
        start.assert_not_called()
        panel.table_model.check_visible()
        panel.upload_checked()
        start.assert_called_once_with(("allowed",), "batch")
        directory = Path(win.config.data_root_dir) / "unique.partial"
        directory.mkdir(parents=True)
        raw = directory / "emg_raw.csv"
        raw.write_text("timestamp,ch0\n0,1\n")
        info, = panel.backend.gc.list_unpacked_sessions()

        def cancel(box):
            assert box.defaultButton().text() == "取消"
            assert box.escapeButton() == box.defaultButton()
            assert box.standardButton(box.defaultButton()) == QMessageBox.StandardButton.No
            assert box.button(QMessageBox.StandardButton.Yes).text() == "永久删除"
            for value in ("仅存的采集数据", "删除后无法恢复", info.session_id,
                          f"{info.size_bytes} B", info.path):
                assert value in box.text()
            return QMessageBox.StandardButton.No

        monkeypatch.setattr(QMessageBox, "exec", cancel)
        panel.delete_unpacked_session(info)
        assert "delete_unpacked" not in panel._storage_busy and raw.is_file()
    finally:
        _close_window(win)
