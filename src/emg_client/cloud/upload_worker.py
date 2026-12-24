"""Bounded concurrent, resumable uploads for finalized EMG session bundles."""

from __future__ import annotations

import os
import re
import stat
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from emg_client.cloud.auth_client import ApiError, AuthClient
from emg_client.storage.sqlite_repo import LocalSessionRecord, SessionLedger
from emg_client.storage.upload_eligibility import (
    MAX_UPLOAD_DURATION_SEC,
    MAX_UPLOAD_SIZE_BYTES,
    UploadEligibility,
    UploadEligibilityError,
    evaluate_ledger_record_fast,
    evaluate_upload_eligibility,
    evaluate_zip_upload_eligibility,
)

DEFAULT_CHUNK_SIZE = 5 * 1024 * 1024
MAX_INGEST_POLL_INTERVAL = 10.0
SUCCESSFUL_INGEST_STATES = {"succeeded", "completed"}
FAILED_INGEST_STATES = {"failed", "error"}
TERMINAL_INGEST_STATES = SUCCESSFUL_INGEST_STATES | FAILED_INGEST_STATES


class UploadFrozen(RuntimeError):
    """Raised when a caller requests an upload while collection is active."""


@dataclass(frozen=True, slots=True)
class UploadResult:
    session_id: str
    upload_id: str
    file_hash: str
    ingest_status: str | None
    experiment_id: int | None = None


class CollectionUploadGate:
    """Condition variable shared by the collector and the upload executor."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._frozen = False

    @property
    def frozen(self) -> bool:
        with self._condition:
            return self._frozen

    def set_collection_active(self, active: bool) -> None:
        with self._condition:
            self._frozen = bool(active)
            if not self._frozen:
                self._condition.notify_all()

    def wait_until_open(self, timeout: float | None = None) -> bool:
        with self._condition:
            if timeout is None:
                while self._frozen:
                    self._condition.wait()
                return True
            deadline = time.monotonic() + timeout
            while self._frozen:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True


def _matches_record(record: LocalSessionRecord, path: Path, info: os.stat_result) -> bool:
    return (
        str(path) == record.bundle_path
        and info.st_size == record.size_bytes
        and info.st_mtime_ns == record.file_mtime_ns
        and bool(record.sha256)
    )


def _same_file(expected: os.stat_result, actual: os.stat_result) -> bool:
    return (
        os.path.samestat(expected, actual)
        and expected.st_size == actual.st_size
        and expected.st_mtime_ns == actual.st_mtime_ns
        and expected.st_ctime_ns == actual.st_ctime_ns
    )


def _platform_tags(tags: dict[str, str]) -> list[str]:
    """Map optional local key/value tags to the platform's flat tag contract.

    Source and session already have dedicated fields and are not duplicated as tags.
    Preserve local values; reject unsupported entries instead of silently stripping them.
    """
    values = list(dict.fromkeys(f"{key.strip()}.{value.strip()}" for key, value in tags.items()))
    if len(values) > 10:
        raise ValueError("平台标签最多10个，请减少本地标签后上传")
    for value in values:
        if len(value) > 50 or not re.fullmatch(r"[A-Za-z0-9_.\-\u3400-\u9fff]+", value):
            raise ValueError("平台标签需为50字以内的中文、字母、数字、下划线、短横线或点号")
    return values


class ResumableUploadWorker:
    """Perform one upload at a time and preserve progress in ``SessionLedger``."""

    def __init__(
        self,
        client: AuthClient,
        ledger: SessionLedger,
        *,
        gate: CollectionUploadGate | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        sleep: Callable[[float], None] | None = None,
        poll_interval: float = 1.0,
        max_polls: int = 300,
        session_version: int | None = None,
        job_id: str | None = None,
        on_progress: Callable[[str, str, int, int], None] | None = None,
    ) -> None:
        self.client = client
        self.ledger = ledger
        self.gate = gate or CollectionUploadGate()
        self.chunk_size = max(64 * 1024, int(chunk_size))
        self._cancelled = threading.Event()
        self._sleep = sleep if sleep is not None else self._wait_delay
        self._session_version = session_version
        self._job_id = job_id
        self._on_progress = on_progress
        self.poll_interval = max(0.0, poll_interval)
        self.max_polls = max(1, max_polls)

    def cancel(self) -> None:
        self._cancelled.set()

    def upload(self, requested: LocalSessionRecord) -> UploadResult:
        if self._session_version is None:
            self._session_version = self.client.session_version
        self._wait_until_open()
        path = Path(requested.bundle_path).resolve()
        record = self.ledger.sync_metadata(requested.session_id)
        if record is None or record.bundle_path != str(path):
            raise ValueError(f"Ledger bundle path changed before upload: {path}")
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise FileNotFoundError(path)
        if not _matches_record(record, path, info):
            record = self.ledger.register_bundle(path, expected_session_id=requested.session_id)
            info = path.stat()
            if not _matches_record(record, path, info):
                raise RuntimeError(f"Bundle changed during upload preparation: {path}")
        size = info.st_size
        file_hash = record.sha256

        # Single-open unified upload eligibility gate + chunk stream (08 §2.3, DEC-023/025-027):
        # runs BEFORE any network request across single, batch, and resumable-retry uploads,
        # while opening an unchanged bundle archive at most once.
        with path.open("rb") as stream:
            opened_info = os.fstat(stream.fileno())
            # Windows Python can expose different ctime semantics for stat
            # and fstat. Compare change times only within the same API.
            if (
                not os.path.samestat(info, opened_info)
                or info.st_size != opened_info.st_size
                or info.st_mtime_ns != opened_info.st_mtime_ns
                or not _same_file(info, path.stat())
            ):
                raise RuntimeError(f"Bundle changed during upload: {path}")

            eligibility, manifest, _quality = evaluate_zip_upload_eligibility(
                stream,
                file_size=size,
                verify_member_hashes=True,
            )
            if not eligibility.eligible:
                raise UploadEligibilityError(eligibility)
            bundle_schema_version = str((manifest or {}).get("schema_version") or "1.0")

            job = self.ledger.get_upload_job_for_session(record.session_id, file_hash=file_hash)
            job_id = self._job_id or (job or {}).get("job_id") or uuid.uuid4().hex
            upload_id = str(job.get("upload_id")) if job and job.get("upload_id") else None
            sent = int(job.get("bytes_sent", 0)) if upload_id else 0
            self._save_job(
                job_id,
                record.session_id,
                status="uploading",
                upload_id=upload_id,
                file_hash=file_hash,
                bytes_sent=sent,
                total_bytes=size,
                error=None,
                matching_record=record,
            )
            try:
                progress = None
                if upload_id is not None:
                    try:
                        progress = self._progress(upload_id)
                    except ApiError as exc:
                        if exc.status_code != 404:
                            raise
                    if (
                        progress is None
                        or progress.get("fileHash") not in (None, "", file_hash)
                        or progress.get("status") == "failed"
                    ):
                        progress = None
                        upload_id = None
                        sent = 0
                    elif (progress.get("status") == "completed"
                          and self._ingest_status(progress) in FAILED_INGEST_STATES):
                        sent = size
                        self._save_job(
                            job_id, record.session_id, status="ingesting", upload_id=upload_id,
                            file_hash=file_hash, bytes_sent=size, total_bytes=size, error=None,
                        )
                        progress = self._reingest(upload_id)
                        if progress is None:
                            upload_id = None
                            sent = 0
                if upload_id is None:
                    upload_id, chunk_size, uploaded_chunks = self._init_upload(
                        record, path, bundle_schema_version=bundle_schema_version,
                    )
                    self._save_job(
                        job_id,
                        record.session_id,
                        status="uploading",
                        upload_id=upload_id,
                        file_hash=file_hash,
                        bytes_sent=0,
                        total_bytes=size,
                        error=None,
                    )
                else:
                    chunk_size = int(progress.get("chunkSize") or self.chunk_size)
                    uploaded_chunks = {int(item) for item in progress.get("uploadedChunks", [])}
                # Completion may clear the server's chunk indexes before ingest finishes.
                if progress is None or progress.get("status") != "completed":
                    if chunk_size < 1:
                        raise ValueError(f"Invalid upload chunk size: {chunk_size}")
                    total_chunks = (size + chunk_size - 1) // chunk_size
                    sent = sum(
                        min(chunk_size, size - index * chunk_size)
                        for index in uploaded_chunks
                        if 0 <= index < total_chunks
                    )
                    for index in range(total_chunks):
                        if index in uploaded_chunks:
                            continue
                        self._wait_until_open()
                        stream.seek(index * chunk_size)
                        expected_size = min(chunk_size, size - index * chunk_size)
                        body = stream.read(expected_size)
                        if len(body) != expected_size or not _same_file(
                            opened_info, os.fstat(stream.fileno())
                        ):
                            raise RuntimeError(f"Bundle changed during upload: {path}")
                        self._put_chunk(upload_id, index, body)
                        sent += len(body)
                        self._save_job(
                            job_id,
                            record.session_id,
                            status="uploading",
                            upload_id=upload_id,
                            file_hash=file_hash,
                            bytes_sent=sent,
                            total_bytes=size,
                            error=None,
                        )
                    self._wait_until_open()
                    if not _same_file(info, path.stat()):
                        raise RuntimeError(f"Bundle changed during upload: {path}")
                    self._request_with_backoff(
                        "POST", f"/uploads/{upload_id}/complete",
                        json={"expectedFileHash": file_hash},
                    )
            except Exception as exc:
                paused = isinstance(exc, CancelledError)
                self._save_job(
                    job_id,
                    record.session_id,
                    status="paused" if paused else "failed",
                    upload_id=(
                        None if isinstance(exc, ApiError) and exc.status_code == 422 else upload_id
                    ),
                    file_hash=file_hash,
                    bytes_sent=sent,
                    total_bytes=size,
                    error=str(exc),
                )
                raise

        try:
            sent = size
            if progress is None or self._ingest_status(progress) not in TERMINAL_INGEST_STATES:
                self._save_job(
                    job_id, record.session_id, status="ingesting", upload_id=upload_id,
                    file_hash=file_hash, bytes_sent=size, total_bytes=size, error=None,
                )
                progress = self._wait_ingest(upload_id)
            status = self._ingest_status(progress)
            experiment_id = progress.get("experiment_id")
            succeeded = status in SUCCESSFUL_INGEST_STATES
            self._save_job(
                job_id,
                record.session_id,
                status="completed" if succeeded else "failed",
                upload_id=upload_id,
                experiment_id=experiment_id,
                file_hash=file_hash,
                bytes_sent=size,
                total_bytes=size,
                error=progress.get("ingest_error_message"),
            )
            if succeeded:
                try:
                    unchanged = _same_file(info, path.stat())
                except OSError:
                    unchanged = False
                if unchanged and self.ledger.set_uploaded(
                    record.session_id, matching_record=record
                ) and experiment_id is not None:
                    self.ledger.upsert_cloud_mirror(
                        str(experiment_id),
                        0,
                        {
                            "session_id": record.session_id,
                            "experiment_id": experiment_id,
                            "upload_id": upload_id,
                            "source": "desktop",
                        },
                    )
            return UploadResult(record.session_id, upload_id, file_hash, status, experiment_id)
        except Exception as exc:
            paused = isinstance(exc, CancelledError)
            self._save_job(
                job_id,
                record.session_id,
                status="paused" if paused else "failed",
                upload_id=(
                    None if isinstance(exc, ApiError) and exc.status_code == 422 else upload_id
                ),
                file_hash=file_hash,
                bytes_sent=sent,
                total_bytes=size,
                error=str(exc),
            )
            raise

    def _save_job(self, job_id: str, session_id: str, **fields) -> None:
        self.ledger.save_upload_job(job_id, session_id, **fields)
        if self._on_progress:
            self._on_progress(
                fields["status"], fields["file_hash"], fields["bytes_sent"], fields["total_bytes"],
            )

    def _init_upload(
        self,
        record: LocalSessionRecord,
        path: Path,
        *,
        bundle_schema_version: str = "1.0",
    ) -> tuple[str, int, set[int]]:
        # The platform resumes by filename and byte size. Include the content hash so
        # same-sized replacements cannot pick up chunks from an older upload.
        stem = re.sub(r"[^A-Za-z0-9._-]", "_", path.stem)[:186].replace("..", "_")
        payload = {
            "fileName": f"{stem}-{record.sha256}.zip",
            "fileSize": record.size_bytes,
            "mode": str(record.mode).upper(),
            "experimentName": record.display_name,
            "description": record.task,
            "tags": _platform_tags(record.tags),
            "source": "desktop",
            "fileFormat": "emg_session_bundle_v1",
            "bundleSchemaVersion": str(bundle_schema_version or "1.0"),
        }
        response = self._request_with_backoff("POST", "/uploads", json=payload)
        data = response.json()
        return (
            str(data["uploadId"]),
            int(data.get("chunkSize") or self.chunk_size),
            {int(item) for item in data.get("uploadedChunks", [])},
        )

    def _progress(self, upload_id: str) -> dict:
        return self._request_with_backoff("GET", f"/uploads/{upload_id}").json()

    def _reingest(self, upload_id: str) -> dict | None:
        """Recover a merged upload, or return None when its bytes need uploading again."""
        try:
            recovered = self._request_with_backoff(
                "POST", f"/uploads/{upload_id}/reingest",
            ).json()
        except ApiError as exc:
            if ((exc.status_code == 404 and exc.code == "UPLOAD_NOT_FOUND")
                    or (exc.status_code == 409 and exc.code == "UPLOAD_MERGED_GONE")):
                return None
            outcome = (exc.payload or {}).get("outcome")
            if (exc.status_code == 409 and exc.code == "UPLOAD_NOT_REINGESTABLE"
                    and outcome in {None, "changed", "not_recoverable", "not_stalled",
                                    "local_active", "lock_busy", "pending_outbox"}):
                # Another caller or the platform recovery scanner may have won the race.
                current = self._progress(upload_id)
                if (current.get("status") == "completed"
                        and self._ingest_status(current) in
                        SUCCESSFUL_INGEST_STATES | {"pending", "processing"}):
                    return current
            raise
        return {**recovered, "status": "completed"}

    def _put_chunk(self, upload_id: str, index: int, body: bytes) -> None:
        self._request_with_backoff(
            "PUT",
            f"/uploads/{upload_id}/chunks/{index}",
            content=body,
            headers={"Content-Type": "application/octet-stream"},
        )

    @staticmethod
    def _ingest_status(progress: dict) -> str:
        return str(progress.get("ingest_status") or "").lower()

    def _wait_ingest(self, upload_id: str) -> dict:
        delay = max(self.poll_interval, 0.0)
        max_delay = max(delay, MAX_INGEST_POLL_INTERVAL)
        # Preserve the prior scheduled wait budget while issuing fewer requests.
        remaining = delay * (self.max_polls - 1)
        for attempt in range(self.max_polls):
            progress = self._progress(upload_id)
            if self._ingest_status(progress) in TERMINAL_INGEST_STATES:
                return progress
            if attempt + 1 == self.max_polls or (delay > 0 and remaining <= 0):
                break
            wait = min(delay, remaining)
            self._sleep(wait)
            remaining -= wait
            delay = min(delay * 2, max_delay)
        raise TimeoutError(f"Timed out waiting for ingest_status for upload {upload_id}")

    def _check_task(self) -> None:
        if self._cancelled.is_set():
            raise CancelledError("上传已取消，可从断点重试")
        if self._session_version is not None:
            self.client.require_session(self._session_version)

    def _wait_until_open(self) -> None:
        self._check_task()
        while not self.gate.wait_until_open(timeout=0.1):
            self._check_task()
        self._check_task()

    def _wait_delay(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while True:
            self._check_task()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._cancelled.wait(min(remaining, 0.1))

    def _request_with_backoff(self, method: str, path: str, **kwargs):
        for attempt in range(5):
            self._wait_until_open()
            try:
                return self.client.request(
                    method, path, session_version=self._session_version,
                    before_send=self._wait_until_open, **kwargs,
                )
            except ApiError as exc:
                if exc.status_code != 429 or attempt == 4:
                    raise
                self._sleep(exc.retry_after if exc.retry_after is not None else min(2**attempt, 30))
        raise AssertionError("unreachable")


@dataclass(frozen=True, slots=True)
class UploadTaskSnapshot:
    task_id: str
    session_id: str
    status: str
    bytes_sent: int = 0
    total_bytes: int = 0
    error: str | None = None
    active: bool = True
    bundle_sha256: str = ""


@dataclass(frozen=True, slots=True)
class UploadSubmission:
    session_id: str
    future: Future[UploadResult]


@dataclass(frozen=True, slots=True)
class UploadSkipped:
    session_id: str
    reason: str
    future: Future[UploadResult] | None = None


@dataclass(frozen=True, slots=True)
class BatchUploadSubmission:
    accepted: tuple[UploadSubmission, ...]
    skipped: tuple[UploadSkipped, ...]


@dataclass(slots=True)
class _UploadTask:
    record: LocalSessionRecord
    worker: ResumableUploadWorker
    future: Future[UploadResult]
    snapshot: UploadTaskSnapshot


class CloudUploadManager:
    """FIFO scheduler; each task owns its worker, cancellation and public Future.

    Ten executor threads are a capacity ceiling. Only the configured number of
    jobs are dispatched, so shrinking never interrupts an in-flight chunk. Task
    notifications reuse ledger.subscribe_changes and run outside scheduling locks.
    """

    def __init__(
        self,
        client: AuthClient,
        ledger: SessionLedger,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_concurrent_uploads: int = 5,
    ) -> None:
        self._validate_limit(max_concurrent_uploads)
        self.client = client
        self.ledger = ledger
        self.gate = CollectionUploadGate()
        self._chunk_size = chunk_size
        self._limit = max_concurrent_uploads
        self._executor = ThreadPoolExecutor(max_workers=10, thread_name_prefix="emg-upload")
        self._lock = threading.RLock()
        self._closed = False
        self._resources_closing = False
        self._closed_event = threading.Event()
        self._tasks: dict[str, _UploadTask] = {}
        self._queue: deque[_UploadTask] = deque()
        self._running: set[str] = set()

    @staticmethod
    def _validate_limit(value: int) -> None:
        if type(value) is not int or not 1 <= value <= 10:
            raise ValueError("max_concurrent_uploads must be an integer in [1, 10]")

    @property
    def max_concurrent_uploads(self) -> int:
        with self._lock:
            return self._limit

    def set_max_concurrent_uploads(self, value: int) -> None:
        self._validate_limit(value)
        with self._lock:
            if self._closed:
                raise RuntimeError("Upload manager is closed")
            self._limit = value
            self._dispatch_locked()
        self.ledger.notify_changed(None)

    @property
    def active_session_ids(self) -> frozenset[str]:
        with self._lock:
            return frozenset(sid for sid, task in self._tasks.items() if task.snapshot.active)

    def task_snapshots(self) -> tuple[UploadTaskSnapshot, ...]:
        """Latest attempt per session, including terminal outcomes and frozen jobs."""
        with self._lock:
            return self._task_snapshots_locked()

    def try_task_snapshots(self) -> tuple[UploadTaskSnapshot, ...] | None:
        """Return None while batch reservations or another scheduler change hold the lock."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            return self._task_snapshots_locked()
        finally:
            self._lock.release()

    def _task_snapshots_locked(self) -> tuple[UploadTaskSnapshot, ...]:
        frozen = self.gate.frozen
        return tuple(
            replace(task.snapshot, status="paused") if frozen and task.snapshot.active
            else task.snapshot for task in self._tasks.values()
        )

    def set_collection_active(self, active: bool) -> None:
        with self._lock:
            if self._closed:
                return
            self.gate.set_collection_active(active)
            self._dispatch_locked()
        self.ledger.notify_changed(None)

    def submit_bundles(
        self, records: Iterable[LocalSessionRecord], *, session_version: int | None = None,
    ) -> BatchUploadSubmission:
        """Atomically deduplicate by session; report active/already-uploaded skips.

        Preparation failures belong to the accepted item's Future and do not stop
        the rest of the batch. No archive or network I/O runs on the caller thread.
        """
        return self._submit(records, skip_uploaded=True, session_version=session_version)

    def submit_bundle(
        self, record: LocalSessionRecord, *, session_version: int | None = None,
    ) -> Future[UploadResult]:
        result = self._submit((record,), skip_uploaded=False, session_version=session_version)
        if result.accepted:
            return result.accepted[0].future
        # Duplicate single submission observes the original attempt, without a new job.
        assert result.skipped[0].future is not None
        return result.skipped[0].future

    def _submit(
        self, records: Iterable[LocalSessionRecord], *, skip_uploaded: bool,
        session_version: int | None,
    ) -> BatchUploadSubmission:
        records = tuple(records)
        version = self.client.session_version if session_version is None else session_version
        accepted, skipped, failed = [], [], []
        with self._lock:
            if self._closed:
                raise RuntimeError("Upload manager is closed")
            if self.gate.frozen:
                raise UploadFrozen("Uploads are frozen while collection is active")
            if session_version is not None:
                self.client.require_session(version)
            for record in records:
                sid = record.session_id
                previous = self._tasks.get(sid)
                if previous and previous.snapshot.active:
                    skipped.append(UploadSkipped(sid, "active", previous.future))
                    continue
                if skip_uploaded:
                    fast_check = evaluate_ledger_record_fast(record)
                    if not fast_check.eligible:
                        skipped.append(UploadSkipped(sid, fast_check.code))
                        continue
                task_id = uuid.uuid4().hex
                error = None
                bundle_sha256, sent, total = record.sha256, 0, record.size_bytes
                try:
                    reserved = self.ledger.reserve_upload(sid, task_id, skip_uploaded=skip_uploaded)
                    if reserved is None:
                        skipped.append(UploadSkipped(sid, "uploaded"))
                        continue
                    bundle_sha256, sent, total = reserved
                except Exception as exc:
                    error = exc
                worker = ResumableUploadWorker(
                    self.client, self.ledger, gate=self.gate, chunk_size=self._chunk_size,
                    session_version=version, job_id=task_id,
                    on_progress=lambda state, sha256, sent, total, sid=sid, tid=task_id:
                        self._progress(sid, tid, state, sha256, sent, total),
                )
                task = _UploadTask(record, worker, Future(), UploadTaskSnapshot(
                    task_id, sid, "queued", bytes_sent=sent, total_bytes=total,
                    bundle_sha256=bundle_sha256,
                ))
                self._tasks[sid] = task
                accepted.append(UploadSubmission(sid, task.future))
                task.future.add_done_callback(lambda future, task=task: self._future_done(task))
                if error is None:
                    self._queue.append(task)
                else:
                    # Keep resources alive until the error has been published below.
                    self._running.add(task_id)
                    failed.append((task, error))
            self._dispatch_locked()
        self.ledger.notify_changed(None)
        for task, error in failed:
            task.future.set_running_or_notify_cancel()
            self._finish(task, None, error)
        return BatchUploadSubmission(tuple(accepted), tuple(skipped))

    def _dispatch_locked(self) -> None:
        while not self._closed and not self.gate.frozen and self._queue \
                and len(self._running) < self._limit:
            task = self._queue.popleft()
            self._running.add(task.snapshot.task_id)
            self._executor.submit(self._run, task)

    def _run(self, task: _UploadTask) -> None:
        result, error = None, None
        try:
            if not task.future.set_running_or_notify_cancel():
                raise CancelledError("上传已取消，可从断点重试")
            result = task.worker.upload(task.record)
        except BaseException as exc:
            error = exc
        self._finish(task, result, error)

    def _progress(
        self, sid: str, task_id: str, status: str, sha256: str, sent: int, total: int,
    ) -> None:
        with self._lock:
            task = self._tasks[sid]
            if task.snapshot.task_id != task_id:
                return
            task.snapshot = replace(
                task.snapshot, status=status, bytes_sent=sent, total_bytes=total,
                bundle_sha256=sha256,
            )
        self.ledger.notify_changed(sid)

    def _finish(self, task: _UploadTask, result: UploadResult | None,
                error: BaseException | None, *, queued_cancel: bool = False) -> None:
        status = ("paused" if isinstance(error, CancelledError) else "failed") if error else (
            "completed" if result and result.ingest_status in SUCCESSFUL_INGEST_STATES
            else "failed"
        )
        message = str(error) if error else ("平台入库失败" if status == "failed" else None)
        try:
            self.ledger.finish_upload_reservation(
                task.snapshot.task_id, status=status, error=message,
            )
        except Exception as exc:
            error, status, message = error or exc, "failed", str(error or exc)
        with self._lock:
            task.snapshot = replace(task.snapshot, status=status, error=message, active=False)
            self._running.discard(task.snapshot.task_id)
            self._dispatch_locked()
        self.ledger.notify_changed(task.record.session_id)
        # Future callbacks may re-enter the manager. Never invoke them under its lock.
        if queued_cancel:
            task.future.cancel()
            task.future.set_running_or_notify_cancel()
        elif not task.future.cancelled():
            if error is not None:
                task.future.set_exception(error)
            else:
                task.future.set_result(result)
        self._close_if_idle()

    def _future_done(self, task: _UploadTask) -> None:
        if task.future.cancelled():
            self._cancel_task(task)

    def cancel(self, session_id: str, *, task_id: str | None = None) -> bool:
        with self._lock:
            task = self._tasks.get(session_id)
            if task is None or (task_id is not None and task.snapshot.task_id != task_id):
                return False
        return self._cancel_task(task)

    def _cancel_task(self, task: _UploadTask) -> bool:
        with self._lock:
            if not task.snapshot.active:
                return False
            task.worker.cancel()
            if task.snapshot.task_id in self._running:
                return True
            self._queue.remove(task)
            self._running.add(task.snapshot.task_id)
        self._finish(task, None, CancelledError("上传已取消，可从断点重试"), queued_cancel=True)
        return True

    def replay_url(self, experiment_id: int | str) -> str:
        origin = self.client.base_url.removesuffix("/api/v1").rstrip("/")
        return f"{origin}/replay/{experiment_id}"

    def shutdown(self) -> None:
        """Stop accepting work immediately; release resources after all tasks exit."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            tasks = tuple(self._tasks.values())
            for task in tasks:
                task.worker.cancel()
            self.gate.set_collection_active(False)
        for task in tasks:
            self._cancel_task(task)
        self._executor.shutdown(wait=False)
        self._close_if_idle()

    def _close_if_idle(self) -> None:
        with self._lock:
            if not self._closed or self._resources_closing or any(
                task.snapshot.active for task in self._tasks.values()
            ):
                return
            self._resources_closing = True
        try:
            self.client.close()
        finally:
            try:
                self.ledger.close()
            finally:
                self._closed_event.set()

    def wait_closed(self, timeout: float | None = None) -> bool:
        """Wait for shutdown from a test/non-worker thread; the GUI never waits."""
        return self._closed_event.wait(timeout)


__all__ = [
    "BatchUploadSubmission", "CloudUploadManager", "CollectionUploadGate", "DEFAULT_CHUNK_SIZE",
    "MAX_UPLOAD_DURATION_SEC", "MAX_UPLOAD_SIZE_BYTES", "ResumableUploadWorker",
    "TERMINAL_INGEST_STATES", "UploadEligibility", "UploadEligibilityError", "UploadFrozen",
    "UploadResult", "UploadSkipped", "UploadSubmission", "UploadTaskSnapshot",
    "evaluate_upload_eligibility", "evaluate_zip_upload_eligibility",
]
