"""S013 contract tests for authentication, resumable upload and mirror sync."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from zipfile import ZipFile

import httpx
import pytest

from emg_client.cloud.auth_client import AuthClient, AuthTokens
from emg_client.cloud.mirror_sync import MetadataConflict, MirrorSyncClient
from emg_client.cloud.upload_worker import (
    CollectionUploadGate,
    ResumableUploadWorker,
    UploadFrozen,
)
from emg_client.storage.sqlite_repo import SessionLedger


class MemoryCredentials:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.values.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.values[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        self.values.pop((service, username), None)


def _bundle(root: Path, size: int = 131_000) -> Path:
    path = root / "session-1.zip"
    with ZipFile(path, "w") as bundle:
        bundle.writestr(
            "manifest.json", json.dumps({"session_id": "session-1", "mode": "continuous"})
        )
        bundle.writestr("quality.json", json.dumps({"source_kind": "ble"}))
        bundle.writestr("payload.bin", b"x" * size)
    return path


def test_auth_device_header_and_single_flight_refresh() -> None:
    credentials = MemoryCredentials()
    calls = {"refresh": 0, "probe": 0}
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Device-Label"] == "EMGDesktopClient / Linux"
        if request.url.path.endswith("/auth/login"):
            return httpx.Response(200, json={"access_token": "old", "refresh_token": "refresh"})
        if request.url.path.endswith("/auth/refresh"):
            with lock:
                calls["refresh"] += 1
            return httpx.Response(200, json={"access_token": "new", "refresh_token": "refresh"})
        if request.url.path.endswith("/probe"):
            with lock:
                calls["probe"] += 1
            if request.headers.get("Authorization") == "Bearer old":
                return httpx.Response(401, json={"code": "TOKEN_EXPIRED", "detail": "expired"})
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    client = AuthClient(
        "http://platform/api/v1",
        device_label="EMGDesktopClient / Linux",
        credentials=credentials,
        transport=httpx.MockTransport(handler),
    )
    client.login("operator", "password")
    threads = [threading.Thread(target=lambda: client.request("GET", "/probe")) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls["refresh"] == 1
    assert calls["probe"] == 5
    assert client.access_token == "new"


def test_resumable_upload_sends_desktop_contract_and_persists_result(tmp_path: Path) -> None:
    path = _bundle(tmp_path)
    ledger = SessionLedger(tmp_path)
    record = ledger.register_bundle(path)
    state = {"chunks": [], "polls": 0, "init": None}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/uploads") and request.method == "POST":
            state["init"] = json.loads(request.content)
            return httpx.Response(
                201,
                json={
                    "uploadId": "upload-1",
                    "chunkSize": 65536,
                    "totalChunks": 3,
                    "uploadedChunks": [],
                },
            )
        if "/chunks/" in request.url.path:
            state["chunks"].append(request.url.path.rsplit("/", 1)[-1])
            return httpx.Response(200, json={"receivedBytes": len(request.content)})
        if request.url.path.endswith("/complete"):
            return httpx.Response(200, json={"uploadId": "upload-1", "fileHash": "ignored"})
        if request.url.path.endswith("/upload-1"):
            state["polls"] += 1
            status = "pending" if state["polls"] == 1 else "succeeded"
            return httpx.Response(200, json={"ingest_status": status, "experiment_id": 42})
        return httpx.Response(404)

    client = AuthClient(
        "http://platform/api/v1",
        credentials=MemoryCredentials(),
        transport=httpx.MockTransport(handler),
    )
    client._tokens = AuthTokens("access", "refresh")
    worker = ResumableUploadWorker(client, ledger, poll_interval=0, sleep=lambda _: None)
    result = worker.upload(record)
    assert result.experiment_id == 42
    assert state["init"]["source"] == "desktop"
    assert state["init"]["fileFormat"] == "emg_session_bundle_v1"
    assert state["init"]["bundleSchemaVersion"] == "1.0"
    assert state["chunks"] == ["0", "1", "2"]
    assert ledger.get_session("session-1").uploaded is True
    assert ledger.get_cloud_mirror("session-1")["experiment_id"] == "42"


def test_gate_freezes_new_uploads_and_mirror_handles_409(tmp_path: Path) -> None:
    gate = CollectionUploadGate()
    gate.set_collection_active(True)
    assert gate.frozen is True
    gate.set_collection_active(False)
    assert gate.wait_until_open(0.01) is True

    responses = iter(
        [
            httpx.Response(
                200,
                json={
                    "items": [],
                    "next_cursor": 0,
                    "snapshot_token": "85c24c8a-324e-4fae-8aeb-c909984810cf",
                    "snapshot_seq": 0,
                    "next_after": 0,
                    "total_items": 0,
                    "has_more": False,
                    "requires_full_resync": False,
                },
            ),
            httpx.Response(409, json={"code": "CHANGE_SEQ_CONFLICT", "current_change_seq": 9}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        return next(responses)

    ledger = SessionLedger(tmp_path)
    client = AuthClient(
        "http://platform/api/v1",
        credentials=MemoryCredentials(),
        transport=httpx.MockTransport(handler),
    )
    client._tokens = AuthTokens("access", "refresh")
    mirror = MirrorSyncClient(client, ledger)
    result = mirror.sync_once()
    assert result.next_cursor == "0"
    conflict = mirror.update_metadata(1, name="changed", expected_change_seq=3)
    assert isinstance(conflict, MetadataConflict)
    assert conflict.current_change_seq == 9


def test_upload_manager_rejects_new_task_during_collection(tmp_path: Path) -> None:
    from emg_client.cloud.upload_worker import CloudUploadManager

    ledger = SessionLedger(tmp_path)
    manager = CloudUploadManager(
        AuthClient(
            "http://platform/api/v1",
            credentials=MemoryCredentials(),
            transport=httpx.MockTransport(lambda _: httpx.Response(500)),
        ),
        ledger,
    )
    manager.set_collection_active(True)
    with pytest.raises(UploadFrozen):
        manager.submit_bundle(object())
    manager.shutdown()


def test_offscreen_management_surface_exposes_cloud_actions(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from emg_client.config.models import AppConfig
    from emg_client.gui.app import EmgMainWindow

    app = QApplication.instance() or QApplication([])
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    panel = window.session_panel
    assert panel.upload_button.text() == "上传到平台"
    assert panel.replay_button.text() == "打开平台回放"
    assert panel.sync_button.text() == "同步云端实验"
    assert panel.account_toggle.text() == "平台账号"
    assert not hasattr(panel, "account_panel")
    window.cloud_upload_manager.shutdown()
    window.deleteLater()
    app.processEvents()
