"""Page-owned storage operations; no Qt widgets may enter these worker methods."""

from __future__ import annotations

import copy
import logging
import threading
from concurrent.futures import Future
from typing import Any

from emg_client.cloud.upload_worker import (
    BatchUploadSubmission,
    CloudUploadManager,
    UploadSubmission,
)
from emg_client.config.models import AppConfig
from emg_client.gui.task_coordinator import TaskCoordinator, TaskMailbox
from emg_client.storage.garbage_collector import StorageGarbageCollector, UnpackedSessionInfo
from emg_client.storage.sqlite_repo import SessionLedger
from emg_client.storage.upload_eligibility import (
    evaluate_ledger_record_fast,
    evaluate_upload_eligibility,
)

_LOG = logging.getLogger(__name__)


class SessionBackend:
    def __init__(self, config: AppConfig, mailbox: TaskMailbox,
                 uploader: CloudUploadManager | None = None) -> None:
        self.ledger = SessionLedger(config.data_root_dir)
        self.uploader = uploader
        self.config = copy.deepcopy(config)
        self._gc: StorageGarbageCollector | None = None
        self.mailbox = mailbox
        self.storage = TaskCoordinator(mailbox, thread_name="emg-storage-ui")
        self.reads = TaskCoordinator(mailbox, thread_name="emg-ledger-read")
        self.network = TaskCoordinator(mailbox, thread_name="emg-cloud-ui")
        self.unsubscribers = [self.ledger.subscribe_changes(mailbox.changed)]
        self.closed = False
        self.stopped = threading.Event()
        self.shutdown_errors: list[str] = []
        self._save_errors: dict[str, str] = {}

    @property
    def gc(self) -> StorageGarbageCollector:
        if self._gc is None:
            self._gc = StorageGarbageCollector(
                self.config.data_root_dir, self.config.gc,
                is_uploaded_fn=self.ledger.is_uploaded,
                delete_uploaded_fn=self.ledger.delete_uploaded_bundle,
            )
        return self._gc

    def query(
        self,
        version: int,
        filters: dict[str, Any],
        *,
        checked: frozenset[str] = frozenset(),
        active_session_ids: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        records = self.ledger.list_sessions(**filters)
        jobs = self.ledger.get_upload_jobs_for_records(records)
        unpacked: list[UnpackedSessionInfo] = self.gc.list_unpacked_sessions(
            active_session_ids=active_session_ids,
        )
        return {
            "version": version,
            "records": records,
            "jobs": jobs,
            "unpacked": unpacked,
            "missing_checked": self.ledger.missing_session_ids(checked),
        }

    def delete_unpacked(
        self,
        path_or_session_id: str,
        *,
        active_session_ids: tuple[str, ...] = (),
    ) -> str:
        deleted = self.gc.delete_unpacked_session(
            path_or_session_id,
            active_session_ids=active_session_ids,
        )
        if not deleted:
            raise ValueError("未找到该未封包目录，可能已被删除")
        return path_or_session_id

    def snapshot(self, session_id: str) -> dict[str, Any]:
        record = self.ledger.get_session(session_id)
        return {
            "session_id": session_id, "record": record,
            "job": self.ledger.get_upload_job_for_session(session_id, file_hash=record.sha256)
            if record else None,
            "mirror": self.ledger.get_cloud_mirror(session_id) if record else None,
        }

    def discover(self) -> None:
        self.ledger.discover_bundles()

    def register_summary(self, summary: dict[str, Any]) -> dict[str, Any]:
        from emg_client.storage.bundle_writer import BundleFinalizeSummary

        self.ledger.register_bundle_from_summary(BundleFinalizeSummary(**summary))
        return self.snapshot(str(summary["session_id"]))

    def save_metadata(self, sid: str, generation: int, values: dict) -> dict:
        try:
            self.require_upload_inactive(sid)
            record = self.ledger.update_session_metadata(sid, **values)
        except Exception as exc:
            self._save_errors[sid] = str(exc)
            raise
        self._save_errors.pop(sid, None)
        return {"session_id": sid, "generation": generation, "record": record}

    def require_saved(self, sid: str) -> None:
        if error := self._save_errors.get(sid):
            raise RuntimeError(f"本地编辑尚未保存，请重试保存后继续：{error}")

    def start_uploads(
        self, ids: tuple[str, ...], *, single: bool, session_version: int,
    ) -> tuple[BatchUploadSubmission, dict[str, str]]:
        """Run after queued local saves. Return immediately after accepting uploads."""
        manager = self.uploader
        assert manager is not None
        records, unavailable = [], {}
        active_ids = manager.active_session_ids
        for sid in ids:
            try:
                if sid not in active_ids:
                    self.require_saved(sid)
                record = self.ledger.get_session(sid)
                if record is None:
                    raise ValueError("本地实验文件不可用")
                elig = evaluate_ledger_record_fast(record)
                if elig.eligible:
                    elig = evaluate_upload_eligibility(
                        record.bundle_path, verify_member_hashes=False,
                    )
                if not elig.eligible:
                    _LOG.warning("Blocked upload of %s [%s]: %s", sid, elig.code, elig.reason)
                    raise ValueError(elig.user_message)
            except (RuntimeError, ValueError) as exc:
                unavailable[sid] = str(exc)
            else:
                records.append(record)
        if single and records:
            sid = records[0].session_id
            future = manager.submit_bundle(records[0], session_version=session_version)
            return BatchUploadSubmission((UploadSubmission(sid, future),), ()), unavailable
        if not records:
            return BatchUploadSubmission((), ()), unavailable
        return manager.submit_bundles(records, session_version=session_version), unavailable

    def export(self, sid: str, destination: str):
        self.require_saved(sid)
        return self.ledger.export_bundle(sid, destination)

    def tag(self, sid: str, name: str, value: str | None) -> dict:
        self.require_upload_inactive(sid)
        if value is None:
            self.ledger.remove_tag(sid, name)
        else:
            # Read within the ordered task, not from a potentially stale UI snapshot.
            record = self.ledger.get_session(sid)
            if record is None:
                raise KeyError(sid)
            self.ledger.set_tags(sid, {**record.tags, name: value})
        return self.snapshot(sid)

    def delete(self, sid: str) -> str:
        self.require_upload_inactive(sid)
        self.require_saved(sid)
        self.ledger.delete_session(sid)
        return sid

    def require_upload_inactive(self, sid: str) -> None:
        if self.uploader and sid in self.uploader.active_session_ids:
            raise RuntimeError("当前实验正在上传，结束后可修改或删除")

    def usage(self):
        return self.gc.inspect_usage()

    def cleanup(self, options: dict, config):
        for sid in tuple(self._save_errors):
            self.require_saved(sid)
        self.gc.update_config(config)
        return self.gc.run_one_click_cleanup(**options)

    def shutdown(self, *_args: object) -> None:
        if self.closed:
            return
        self.closed = True
        self.mailbox.detach()
        for unsubscribe in self.unsubscribers:
            unsubscribe()
        drains: list[Future] = [
            self.reads.shutdown(cancel_pending=True),
            self.network.shutdown(cancel_pending=True),
            self.storage.shutdown(),  # Confirmed edits/operations must not be discarded.
        ]
        ledger, stopped, errors = self.ledger, self.stopped, self.shutdown_errors

        def release() -> None:
            try:
                for future in drains:
                    future.result()
                ledger.close()  # Cancels ZIP publication; persisted revisions resume next launch.
            except Exception as exc:
                errors.append(str(exc))
                _LOG.exception("Management shutdown failed")
            finally:
                stopped.set()

        threading.Thread(target=release, name="emg-management-close", daemon=False).start()
