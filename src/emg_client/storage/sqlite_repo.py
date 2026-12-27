"""SQLite ledger for finalized local experiment bundles (REQ-007)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import stat
import threading
import time
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from emg_client.storage.metadata_sync import MetadataSyncRepository
from emg_client.storage.metadata_zip import bundle_lock
from emg_client.storage.naming import normalize_experiment_name
from emg_client.storage.upload_eligibility import is_schema_v12_or_newer

if TYPE_CHECKING:
    from emg_client.storage.bundle_writer import BundleFinalizeSummary

DB_FILENAME = "sessions.sqlite3"


def can_migrate_platform(data_root_dir: str | Path) -> bool:
    """Legacy cloud IDs are local to one server. Never migrate an uncertain ledger."""
    try:
        path = Path(data_root_dir).expanduser().resolve() / DB_FILENAME
        if not path.exists():
            return True
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=0)) as db:
            linked = db.execute("""
                SELECT EXISTS (SELECT 1 FROM upload_jobs)
                    OR EXISTS (SELECT 1 FROM cloud_experiment_mirror)
                    OR EXISTS (SELECT 1 FROM purged_cloud_experiments)
                    OR EXISTS (SELECT 1 FROM sync_cursor)
                    OR EXISTS (SELECT 1 FROM sessions WHERE uploaded = 1)
            """).fetchone()[0]
            return not linked
    except (OSError, sqlite3.Error):
        return False


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quality_states(quality: dict[str, Any]) -> tuple[str | None, str | None]:
    metrics = quality.get("emg_quality_metrics")
    diagnostics = quality.get("vision_diagnostics")
    emg = metrics.get("quality_state") if isinstance(metrics, dict) else None
    vision = diagnostics.get("latest_quality_state") if isinstance(diagnostics, dict) else None
    return (str(emg) if emg else None, str(vision) if vision else None)


def _read_quality_json(raw: str) -> dict[str, Any]:
    try:
        quality = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return quality if isinstance(quality, dict) else {}


def _same_file(before: os.stat_result, after: os.stat_result) -> bool:
    return (
        before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_dev, before.st_ino
    ) == (
        after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_dev, after.st_ino
    )


@dataclass(slots=True)
class LocalSessionRecord:
    session_id: str
    bundle_path: str
    mode: str = "continuous"
    task: str = "free"
    subject_id: str | None = None
    hand_side: str = "unknown"
    source: str = "desktop"
    source_kind: str = "unknown"
    producer: str = ""
    created_utc: str | None = None
    finalized_utc: str | None = None
    sample_rate_hz: int = 0
    rate_hint_fps: int = 0
    size_bytes: int = 0
    sha256: str = ""
    quality: dict[str, Any] = field(default_factory=dict)
    uploaded: bool = False
    tags: dict[str, str] = field(default_factory=dict)
    notes: str | None = None
    file_mtime_ns: int | None = None
    metadata_revision: int = 0
    metadata_synced_revision: int = 0
    metadata_error: str | None = None
    experiment_name: str | None = None

    @property
    def display_name(self) -> str:
        return normalize_experiment_name(
            self.experiment_name, self.created_utc, self.finalized_utc, self.mode,
        )

    @property
    def metadata_pending(self) -> bool:
        return self.metadata_revision > self.metadata_synced_revision

    @property
    def quality_state(self) -> str:
        emg, vision = _quality_states(self.quality)
        return emg or vision or "unknown"


class SessionLedger(MetadataSyncRepository):
    """SQLite-backed session, tag, upload and cloud-mirror repository."""

    def __init__(self, data_root_dir: str | Path) -> None:
        self.data_root_dir = Path(data_root_dir).expanduser().resolve()
        self.db_path = self.data_root_dir / DB_FILENAME
        self._lock = threading.RLock()
        self._db: sqlite3.Connection | None = None
        self._closed = False
        self._closing = threading.Event()
        self._sync_requested: set[str] = set()
        self._sync_thread: threading.Thread | None = None
        self._change_lock = threading.RLock()
        self._change_listeners: set[Callable[[str | None], None]] = set()

    def subscribe_changes(self, callback: Callable[[str | None], None]) -> Callable[[], None]:
        """Observe this instance's async publications/upload progress without polling.

        Notifications run on the producing thread after commit. Consumers must queue
        any UI work and unsubscribe before destruction. Cross-process changes still
        arrive through P4 summaries or explicit discovery.
        """
        with self._change_lock:
            self._change_listeners.add(callback)

        def unsubscribe() -> None:
            with self._change_lock:
                self._change_listeners.discard(callback)

        return unsubscribe

    def notify_changed(self, session_id: str | None) -> None:
        with self._change_lock:
            listeners = tuple(self._change_listeners)
        for callback in listeners:
            try:
                callback(session_id)
            except Exception:
                logging.getLogger(__name__).exception("Ledger change observer failed")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._db is None:
                self.initialize()
            assert self._db is not None
            with self._db:
                yield self._db

    def initialize(self) -> None:
        with self._lock:
            if self._closed:
                raise sqlite3.ProgrammingError("Session ledger is closed")
            if self._db is not None:
                return
            self.data_root_dir.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
            try:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys = ON")
                self._enable_wal(db)
                db.execute("PRAGMA synchronous = NORMAL")
                db.execute("PRAGMA temp_store = MEMORY")
                if db.execute("PRAGMA user_version").fetchone()[0] < 1:
                    self._migrate(db)
                if db.execute("PRAGMA user_version").fetchone()[0] < 2:
                    self._migrate_metadata(db)
                if db.execute("PRAGMA user_version").fetchone()[0] < 3:
                    self._migrate_experiment_names(db)
            except BaseException:
                db.close()
                raise
            self._db = db
            for row in db.execute("SELECT session_id FROM sessions "
                                  "WHERE metadata_revision > metadata_synced_revision "
                                  "AND deleted_at IS NULL AND bundle_missing = 0").fetchall():
                self._queue_metadata_sync(row[0])

    def close(self) -> None:
        self._closing.set()
        with self._lock:
            worker = self._sync_thread
        if worker is not None and worker is not threading.current_thread():
            worker.join()
        with self._lock:
            self._closed = True
            if self._db is not None:
                self._db.close()
                self._db = None

    @staticmethod
    def _enable_wal(db: sqlite3.Connection) -> None:
        # Two processes opening a fresh file can contend while changing the journal mode.
        deadline = time.monotonic() + 10.0
        while True:
            try:
                db.execute("PRAGMA journal_mode = WAL").fetchone()
                return
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

    @staticmethod
    def _migrate(db: sqlite3.Connection) -> None:
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] >= 1:
                return
            # Execute individual DDL statements so migration and backfill commit together.
            schema = """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, bundle_path TEXT NOT NULL UNIQUE,
                    subject_id TEXT, mode TEXT NOT NULL, task TEXT NOT NULL,
                    hand_side TEXT NOT NULL, source TEXT NOT NULL, source_kind TEXT NOT NULL,
                    producer TEXT NOT NULL, created_utc TEXT, finalized_utc TEXT,
                    sample_rate_hz INTEGER NOT NULL DEFAULT 0,
                    rate_hint_fps INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0, sha256 TEXT NOT NULL DEFAULT '',
                    quality_json TEXT NOT NULL DEFAULT '{}', uploaded INTEGER NOT NULL DEFAULT 0,
                    notes TEXT,
                    deleted_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tags (
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    name TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (session_id, name)
                );
                CREATE TABLE IF NOT EXISTS upload_jobs (
                    job_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    status TEXT NOT NULL, upload_id TEXT, file_hash TEXT NOT NULL DEFAULT '',
                    experiment_id TEXT, bytes_sent INTEGER NOT NULL DEFAULT 0,
                    total_bytes INTEGER NOT NULL DEFAULT 0, error TEXT, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cloud_experiment_mirror (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
                    experiment_id TEXT, version INTEGER, payload_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS purged_cloud_experiments (
                    experiment_id TEXT PRIMARY KEY
                );
                CREATE TABLE IF NOT EXISTS sync_cursor (
                    name TEXT PRIMARY KEY, cursor TEXT, updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_sessions_mode ON sessions(mode);
                CREATE INDEX IF NOT EXISTS idx_sessions_uploaded ON sessions(uploaded);
            """
            for statement in schema.strip().rstrip(";").split(";"):
                db.execute(statement)
            for table, added_columns in (
                ("sessions", {
                    "notes": "TEXT", "sort_utc": "TEXT", "quality_state": "TEXT",
                    "vision_quality_state": "TEXT", "file_mtime_ns": "INTEGER",
                    "bundle_missing": "INTEGER NOT NULL DEFAULT 0",
                }),
                ("upload_jobs", {
                    "file_hash": "TEXT NOT NULL DEFAULT ''", "experiment_id": "TEXT",
                }),
            ):
                columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                for name, declaration in added_columns.items():
                    if name not in columns:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")

            def quality_rows() -> Iterator[tuple[str | None, str | None, str]]:
                rows = db.execute("SELECT session_id, quality_json FROM sessions")
                for row in rows:
                    emg, vision = _quality_states(_read_quality_json(row["quality_json"]))
                    yield emg or vision, vision, row["session_id"]

            db.execute("UPDATE sessions SET sort_utc = COALESCE(created_utc, finalized_utc)")
            db.execute(
                """UPDATE upload_jobs SET updated_at = substr(updated_at, 1, 19) || '.000000Z'
                   WHERE length(updated_at) = 20 AND substr(updated_at, 20) = 'Z'"""
            )
            db.executemany(
                "UPDATE sessions SET quality_state = ?, vision_quality_state = ? "
                "WHERE session_id = ?",
                quality_rows(),
            )
            for index, target in (
                ("idx_sessions_sort", "sessions(sort_utc DESC, session_id)"),
                ("idx_sessions_quality", "sessions(quality_state)"),
                ("idx_sessions_vision_quality", "sessions(vision_quality_state)"),
                ("idx_jobs_session", "upload_jobs(session_id, updated_at DESC)"),
                ("idx_jobs_session_hash", "upload_jobs(session_id, file_hash, updated_at DESC)"),
                ("idx_jobs_experiment", "upload_jobs(experiment_id, updated_at DESC)"),
                ("idx_mirror_experiment", "cloud_experiment_mirror(experiment_id)"),
                ("idx_tags_lookup", "tags(name, value, session_id)"),
            ):
                db.execute(f"CREATE INDEX IF NOT EXISTS {index} ON {target}")
            db.execute("PRAGMA user_version = 1")

    @staticmethod
    def _migrate_experiment_names(db: sqlite3.Connection) -> None:
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] >= 3:
                return
            db.execute("ALTER TABLE sessions ADD COLUMN experiment_name TEXT")
            rows = db.execute("SELECT session_id, created_utc, finalized_utc, mode FROM sessions")
            db.executemany(
                "UPDATE sessions SET experiment_name = ? WHERE session_id = ?",
                ((normalize_experiment_name(None, row["created_utc"], row["finalized_utc"],
                                            row["mode"]), row["session_id"]) for row in rows),
            )
            # Display-only backfill: leave ZIPs, upload evidence and pending revisions intact.
            db.execute("PRAGMA user_version = 3")

    @staticmethod
    def _read_bundle(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        manifest: dict[str, Any] = {}
        quality: dict[str, Any] = {}
        with zipfile.ZipFile(path) as bundle:
            for name, target in (("manifest.json", manifest), ("quality.json", quality)):
                try:
                    payload = json.loads(bundle.read(name).decode("utf-8"))
                except (KeyError, UnicodeDecodeError, json.JSONDecodeError):
                    payload = {}
                if isinstance(payload, dict):
                    target.update(payload)
            for info in bundle.infolist():
                if info.filename not in {"manifest.json", "quality.json"}:
                    with bundle.open(info) as member:
                        while member.read(1024 * 1024):
                            pass
        return manifest, quality

    def register_bundle(
        self, bundle_path: str | Path, *, uploaded: bool | None = None,
        finalized_utc: str | None = None, expected_session_id: str | None = None,
    ) -> LocalSessionRecord:
        path = Path(bundle_path).expanduser().resolve()
        # Discovery/import must never replace the authoritative committed editor values.
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM sessions WHERE bundle_path = ? "
                "AND metadata_revision > metadata_synced_revision", (str(path),)
            ).fetchone()
            if row is not None:
                if expected_session_id is not None and row["session_id"] != expected_session_id:
                    raise ValueError(f"Bundle session changed: {path}")
                return self._records_with_tags(db, [row])[0]
        with bundle_lock(path, self._closing):
            return self._register_bundle_locked(path, uploaded=uploaded,
                                                finalized_utc=finalized_utc,
                                                expected_session_id=expected_session_id)

    def _register_bundle_locked(
        self,
        bundle_path: str | Path,
        *,
        uploaded: bool | None = None,
        finalized_utc: str | None = None,
        expected_session_id: str | None = None,
    ) -> LocalSessionRecord:
        """Validate a finalized ZIP and insert or update its ledger row."""
        path = Path(bundle_path).expanduser().resolve()
        before = path.stat()
        if path.suffix.lower() != ".zip" or not stat.S_ISREG(before.st_mode):
            raise FileNotFoundError(f"Bundle ZIP does not exist: {path}")
        manifest, quality = self._read_bundle(path)
        session_id = str(manifest.get("session_id") or path.stem)
        if expected_session_id is not None and session_id != expected_session_id:
            raise ValueError(f"Bundle session changed: {path}")
        sha256 = _sha256(path)
        record = self._bundle_record(path, manifest, quality, before, sha256, finalized_utc)
        return self._store_bundle(record, uploaded, before)

    def register_bundle_from_summary(
        self, summary: BundleFinalizeSummary
    ) -> LocalSessionRecord:
        """Register the writer's published bundle without reopening or hashing the ZIP."""
        path = Path(summary.zip_path).expanduser().resolve()
        current = path.stat()
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_size != summary.zip_size_bytes
            or current.st_mtime_ns != summary.file_mtime_ns
        ):
            raise OSError(f"Published bundle changed before registration: {path}")
        if str(summary.manifest.get("session_id")) != summary.session_id:
            raise ValueError(f"Bundle summary session does not match its manifest: {path}")
        record = self._bundle_record(
            path, summary.manifest, summary.quality, current, summary.zip_sha256
        )
        with bundle_lock(path, self._closing):
            return self._store_bundle(record, None, current)

    @staticmethod
    def _bundle_record(
        path: Path,
        manifest: dict[str, Any],
        quality: dict[str, Any],
        file_stat: os.stat_result,
        sha256: str,
        finalized_utc: str | None = None,
    ) -> LocalSessionRecord:
        notes = manifest.get("notes")
        name = manifest.get("experiment_name")
        # The UI only has the indexed quality snapshot. Preserve the same evidence
        # as the ZIP gate even when 1.2 fields occur only in the manifest.
        if is_schema_v12_or_newer(manifest):
            quality = dict(quality)
            for key in (
                "schema_version", "emg_source_kind", "vision_source_kind", "tail_integrity",
            ):
                if str(manifest.get(key) or "").strip():
                    quality[key] = manifest[key]
            if manifest.get("recording_duration_sec") is not None:
                quality["recording_duration_sec"] = manifest["recording_duration_sec"]
            if manifest.get("is_simulated_session") is True:
                quality["is_simulated_session"] = True
        return LocalSessionRecord(
            session_id=str(manifest.get("session_id") or path.stem),
            bundle_path=str(path),
            mode=str(manifest.get("mode") or "continuous"),
            task=str(manifest.get("task") or "free"),
            subject_id=manifest.get("subject_id"),
            hand_side=str(manifest.get("hand_side") or "unknown"),
            source=str(manifest.get("source") or "desktop"),
            source_kind=str(quality.get("source_kind") or "unknown"),
            producer=str(manifest.get("producer") or ""),
            created_utc=manifest.get("created_utc"),
            finalized_utc=finalized_utc or _utc_now(),
            sample_rate_hz=int(
                manifest.get("sample_rate_hz") or manifest.get("emg_sample_rate_hz") or 0
            ),
            rate_hint_fps=int(manifest.get("rate_hint_fps") or manifest.get("camera_fps") or 0),
            size_bytes=file_stat.st_size,
            sha256=sha256,
            quality=quality,
            notes=(str(notes).strip() or None) if notes is not None else None,
            file_mtime_ns=file_stat.st_mtime_ns,
            experiment_name=name.strip()[:200].strip() or None if isinstance(name, str) else None,
        )

    def _store_bundle(
        self, record: LocalSessionRecord, uploaded: bool | None, verified_stat: os.stat_result
    ) -> LocalSessionRecord:
        now = _utc_now()
        emg, vision = _quality_states(record.quality)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            pending = db.execute("SELECT * FROM sessions WHERE "
                                 "(session_id = ? OR bundle_path = ?) "
                                 "AND metadata_revision > metadata_synced_revision",
                                 (record.session_id, record.bundle_path)).fetchone()
            if pending is not None:
                if (pending["session_id"], pending["bundle_path"]) != (
                    record.session_id, record.bundle_path
                ):
                    raise OSError("Cannot replace a bundle with committed metadata pending")
                return self._records_with_tags(db, [pending])[0]
            if not _same_file(verified_stat, Path(record.bundle_path).stat()):
                raise OSError(f"Bundle changed during registration: {record.bundle_path}")
            # A different verified session can take over this path. The old row retains its
            # tags and cloud/job history under a non-filesystem key in the legacy UNIQUE column.
            db.execute(
                """UPDATE sessions SET bundle_missing = 1, bundle_path = 'missing:' || session_id
                   WHERE bundle_path = ? AND session_id <> ?""",
                (record.bundle_path, record.session_id),
            )
            db.execute(
                """
                INSERT INTO sessions (
                    session_id, bundle_path, subject_id, mode, task, hand_side, source,
                    source_kind, producer, created_utc, finalized_utc, sample_rate_hz,
                    rate_hint_fps, size_bytes, sha256, quality_json, uploaded, notes,
                    sort_utc, quality_state, vision_quality_state, file_mtime_ns,
                    deleted_at, created_at, updated_at, experiment_name
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(?, 0), ?,
                    ?, ?, ?, ?, NULL, ?, ?, ?
                )
                ON CONFLICT(session_id) DO UPDATE SET
                    bundle_path=excluded.bundle_path, subject_id=excluded.subject_id,
                    mode=excluded.mode, task=excluded.task, hand_side=excluded.hand_side,
                    source=excluded.source, source_kind=excluded.source_kind,
                    producer=excluded.producer, created_utc=excluded.created_utc,
                    experiment_name=COALESCE(excluded.experiment_name, CASE
                        WHEN sessions.sha256=excluded.sha256 THEN sessions.experiment_name END),
                    finalized_utc=CASE WHEN sessions.sha256=excluded.sha256
                        THEN COALESCE(sessions.finalized_utc, excluded.finalized_utc)
                        ELSE excluded.finalized_utc END,
                    sample_rate_hz=excluded.sample_rate_hz,
                    rate_hint_fps=excluded.rate_hint_fps, size_bytes=excluded.size_bytes,
                    sha256=excluded.sha256, quality_json=excluded.quality_json,
                    uploaded=COALESCE(?, CASE WHEN sessions.sha256=excluded.sha256
                        AND sessions.size_bytes=excluded.size_bytes
                        AND excluded.sha256<>'' THEN sessions.uploaded ELSE 0 END),
                    notes=excluded.notes, deleted_at=NULL, bundle_missing=0,
                    sort_utc=COALESCE(excluded.created_utc, CASE
                        WHEN sessions.sha256=excluded.sha256 THEN sessions.finalized_utc END,
                        excluded.finalized_utc),
                    quality_state=excluded.quality_state,
                    vision_quality_state=excluded.vision_quality_state,
                    file_mtime_ns=excluded.file_mtime_ns, updated_at=excluded.updated_at
                """,
                (
                    record.session_id, record.bundle_path, record.subject_id, record.mode,
                    record.task, record.hand_side, record.source, record.source_kind,
                    record.producer, record.created_utc, record.finalized_utc,
                    record.sample_rate_hz,
                    record.rate_hint_fps, record.size_bytes, record.sha256,
                    json.dumps(record.quality, ensure_ascii=False, sort_keys=True),
                    uploaded, record.notes, record.created_utc or record.finalized_utc,
                    emg or vision, vision, record.file_mtime_ns, now, now,
                    record.experiment_name, uploaded,
                ),
            )
            db.execute("UPDATE sessions SET zip_crc_verified = 1, metadata_json = NULL "
                       "WHERE session_id = ?", (record.session_id,))
            row = db.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (record.session_id,)
            ).fetchone()
            if not row["experiment_name"]:
                # Use the retained finalization time when an unchanged legacy ZIP is reimported.
                db.execute("UPDATE sessions SET experiment_name = ? WHERE session_id = ?", (
                    normalize_experiment_name(None, row["created_utc"], row["finalized_utc"],
                                              row["mode"]), record.session_id,
                ))
                row = db.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (record.session_id,),
                ).fetchone()
            return self._records_with_tags(db, [row])[0]

    def discover_bundles(self) -> list[LocalSessionRecord]:
        """Verify newly found or changed managed ZIPs and hide unavailable managed rows."""
        if not self.data_root_dir.is_dir():
            return []
        with self._connect() as db:
            known = {
                Path(row["bundle_path"]): row
                for row in db.execute(
                    """SELECT session_id, bundle_path, size_bytes, file_mtime_ns FROM sessions
                       WHERE deleted_at IS NULL AND bundle_missing = 0"""
                )
                if Path(row["bundle_path"]).parent == self.data_root_dir
            }
        found: dict[Path, str] = {}
        # Do not infer missing files when directory enumeration itself fails.
        with os.scandir(self.data_root_dir) as entries:
            paths = sorted(
                Path(entry.path) for entry in entries
                if entry.name.lower().endswith(".zip")
                and not entry.name.startswith(".")
                and entry.is_file(follow_symlinks=False)
            )
        for path in paths:
            old = known.pop(path, None)
            try:
                current = path.stat()
            except FileNotFoundError:
                if old is not None:
                    self._mark_unavailable(old, None)
                continue
            except OSError:
                continue
            if (
                old is not None and old["size_bytes"] == current.st_size
                and old["file_mtime_ns"] == current.st_mtime_ns
            ):
                found[path] = old["session_id"]
                continue
            try:
                updated = self.register_bundle(path)
            except (
                OSError, ValueError, TypeError, OverflowError, zipfile.BadZipFile,
                zlib.error, NotImplementedError, RuntimeError,
            ):
                if old is not None:
                    self._mark_unavailable(old, current)
            else:
                found[path] = updated.session_id
        for old in known.values():
            self._mark_unavailable(old, None)

        with self._connect() as db:
            db.execute("BEGIN")
            rows = db.execute(
                """SELECT * FROM sessions WHERE session_id IN (SELECT value FROM json_each(?))
                   AND deleted_at IS NULL AND bundle_missing = 0""",
                (json.dumps(list(found.values())),),
            ).fetchall()
            by_path = {
                Path(record.bundle_path): record for record in self._records_with_tags(db, rows)
            }
        return [by_path[path] for path in found if path in by_path]

    def _mark_unavailable(self, old: sqlite3.Row, invalid: os.stat_result | None) -> None:
        path = Path(old["bundle_path"])
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                current = path.lstat()
            except FileNotFoundError:
                pass
            except OSError:
                return
            else:
                if stat.S_ISREG(current.st_mode) and (
                    invalid is None or not _same_file(invalid, current)
                ):
                    return
            # Keep user metadata and cloud/upload references if the managed file returns.
            db.execute(
                """UPDATE sessions SET bundle_missing = 1
                   WHERE session_id = ? AND bundle_path = ?
                   AND size_bytes = ? AND file_mtime_ns IS ?
                   AND metadata_revision = metadata_synced_revision""",
                (old["session_id"], str(path), old["size_bytes"], old["file_mtime_ns"]),
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row, tags: dict[str, str]) -> LocalSessionRecord:
        return LocalSessionRecord(
            session_id=row["session_id"],
            bundle_path=row["bundle_path"],
            subject_id=row["subject_id"],
            mode=row["mode"],
            task=row["task"],
            hand_side=row["hand_side"],
            source=row["source"],
            source_kind=row["source_kind"],
            producer=row["producer"],
            created_utc=row["created_utc"],
            finalized_utc=row["finalized_utc"],
            sample_rate_hz=row["sample_rate_hz"],
            rate_hint_fps=row["rate_hint_fps"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            quality=_read_quality_json(row["quality_json"]),
            uploaded=bool(row["uploaded"]),
            tags=tags,
            notes=row["notes"],
            file_mtime_ns=row["file_mtime_ns"],
            metadata_revision=row["metadata_revision"],
            metadata_synced_revision=row["metadata_synced_revision"],
            metadata_error=row["metadata_error"],
            experiment_name=row["experiment_name"],
        )

    @classmethod
    def _records_with_tags(
        cls, db: sqlite3.Connection, rows: list[sqlite3.Row]
    ) -> list[LocalSessionRecord]:
        if not rows:
            return []
        tags: dict[str, dict[str, str]] = {}
        for tag in db.execute(
            """SELECT session_id, name, value FROM tags
               WHERE session_id IN (SELECT value FROM json_each(?)) ORDER BY name""",
            (json.dumps([row["session_id"] for row in rows]),),
        ):
            tags.setdefault(tag["session_id"], {})[tag["name"]] = tag["value"]
        return [cls._row_to_record(row, tags.get(row["session_id"], {})) for row in rows]

    def get_session(self, session_id: str) -> LocalSessionRecord | None:
        with self._connect() as db:
            db.execute("BEGIN")
            row = db.execute(
                """SELECT * FROM sessions WHERE session_id = ?
                   AND deleted_at IS NULL AND bundle_missing = 0""", (session_id,)
            ).fetchone()
            return self._records_with_tags(db, [row])[0] if row is not None else None

    def missing_session_ids(self, session_ids: Iterable[str]) -> set[str]:
        ids = set(session_ids)
        if not ids:
            return set()
        with self._connect() as db:
            rows = db.execute(
                """SELECT session_id FROM sessions WHERE deleted_at IS NULL AND bundle_missing = 0
                   AND session_id IN (SELECT value FROM json_each(?))""",
                (json.dumps(sorted(ids)),),
            )
            return ids - {row["session_id"] for row in rows}

    def list_sessions(
        self,
        *,
        search: str = "",
        mode: str | None = None,
        uploaded: bool | None = None,
        quality_state: str | None = None,
        tag_name: str | None = None,
        tag_value: str | None = None,
        sort_by: str = "sort_utc",
        descending: bool = True,
    ) -> list[LocalSessionRecord]:
        if sort_by not in {
            "sort_utc", "session_id", "mode", "subject_id", "quality_state",
            "size_bytes", "uploaded", "experiment_name",
        }:
            raise ValueError(f"Unknown session sort field: {sort_by}")
        order = "DESC" if descending else "ASC"
        clauses = ["deleted_at IS NULL", "bundle_missing = 0"]
        params: list[Any] = []
        if search.strip():
            needle = f"%{search.strip()}%"
            clauses.append(
                "(session_id LIKE ? OR subject_id LIKE ? OR task LIKE ? "
                "OR COALESCE(notes, '') LIKE ? OR experiment_name LIKE ?)"
            )
            params.extend([needle, needle, needle, needle, needle])
        if mode:
            clauses.append("mode = ?")
            params.append(mode)
        if uploaded is not None:
            clauses.append("uploaded = ?")
            params.append(int(uploaded))
        if quality_state and quality_state != "all":
            match = "quality_state = ? OR vision_quality_state = ?"
            if quality_state == "unknown":
                # Match LocalSessionRecord.quality_state when neither source reports a state.
                match += " OR (quality_state IS NULL AND vision_quality_state IS NULL)"
            clauses.append(f"({match})")
            params.extend([quality_state, quality_state])
        if tag_name:
            tag_filter = "SELECT session_id FROM tags WHERE name = ?"
            params.append(tag_name)
            if tag_value is not None:
                tag_filter += " AND value = ?"
                params.append(tag_value)
            clauses.append(f"session_id IN ({tag_filter})")
        with self._connect() as db:
            db.execute("BEGIN")
            rows = db.execute(
                "SELECT * FROM sessions WHERE "
                + " AND ".join(clauses)
                + f" ORDER BY {sort_by} {order}, session_id",
                params,
            ).fetchall()
            return self._records_with_tags(db, rows)

    def set_tags(self, session_id: str, tags: dict[str, str]) -> None:
        with self._metadata_transaction() as db:
            if self._has_active_upload(db, session_id):
                raise RuntimeError("当前实验正在上传，完成后才可修改标签")
            db.execute("DELETE FROM tags WHERE session_id = ?", (session_id,))
            db.executemany(
                "INSERT INTO tags(session_id, name, value) VALUES (?, ?, ?)",
                [
                    (session_id, str(name), str(value))
                    for name, value in tags.items()
                    if str(name).strip()
                ],
            )

    def remove_tag(self, session_id: str, name: str) -> None:
        with self._metadata_transaction() as db:
            if self._has_active_upload(db, session_id):
                raise RuntimeError("当前实验正在上传，完成后才可修改标签")
            db.execute(
                "DELETE FROM tags WHERE session_id = ? AND name = ?",
                (session_id, str(name)),
            )

    def is_uploaded(self, bundle_path: str | Path) -> bool:
        """Check positive upload evidence for the file currently at this exact path."""
        try:
            candidate = Path(bundle_path).expanduser()
            path = candidate.parent.resolve() / candidate.name
            if not self.db_path.is_file():
                return False
            with self._connect() as db:
                current = path.lstat()
                if not stat.S_ISREG(current.st_mode):
                    return False
                row = db.execute(
                    """SELECT 1 FROM sessions WHERE bundle_path = ? AND size_bytes = ?
                       AND file_mtime_ns = ? AND uploaded = 1 AND sha256 <> ''
                       AND metadata_revision = metadata_synced_revision
                       AND deleted_at IS NULL AND bundle_missing = 0""",
                    (str(path), current.st_size, current.st_mtime_ns),
                ).fetchone()
                return row is not None
        except (OSError, sqlite3.Error):
            return False

    def set_uploaded(
        self,
        session_id: str,
        uploaded: bool = True,
        *,
        matching_record: LocalSessionRecord | None = None,
    ) -> bool:
        predicate = ("session_id = ? AND deleted_at IS NULL AND bundle_missing = 0 "
                     "AND metadata_revision = metadata_synced_revision")
        params: list[Any] = [int(uploaded), _utc_now(), session_id]
        with self._connect() as db:
            if matching_record is not None:
                if session_id != matching_record.session_id:
                    return False
                db.execute("BEGIN IMMEDIATE")
                try:
                    current = Path(matching_record.bundle_path).lstat()
                except OSError:
                    return False
                if (
                    not stat.S_ISREG(current.st_mode)
                    or current.st_size != matching_record.size_bytes
                    or current.st_mtime_ns != matching_record.file_mtime_ns
                ):
                    return False
                predicate += (
                    " AND bundle_path = ? AND size_bytes = ? AND file_mtime_ns = ? AND sha256 = ?"
                    " AND metadata_revision = ?"
                )
                params.extend((
                    matching_record.bundle_path, matching_record.size_bytes,
                    matching_record.file_mtime_ns, matching_record.sha256,
                    matching_record.metadata_revision,
                ))
            return db.execute(
                "UPDATE sessions SET uploaded = ?, updated_at = ? WHERE " + predicate, params
            ).rowcount == 1

    def delete_uploaded_bundle(self, bundle_path: str | Path) -> bool:
        """Atomically recheck metadata/upload evidence and unlink only a safe GC candidate."""
        path = Path(bundle_path).absolute()
        with bundle_lock(path, self._closing), self._metadata_transaction() as db:
            if path.is_symlink() or not path.is_file():
                return False
            current = path.stat()
            row = db.execute("""SELECT session_id, sha256 FROM sessions WHERE bundle_path = ?
                AND uploaded = 1 AND sha256 <> '' AND size_bytes = ? AND file_mtime_ns = ?
                AND metadata_revision = metadata_synced_revision
                AND deleted_at IS NULL AND bundle_missing = 0""",
                             (str(path), current.st_size, current.st_mtime_ns)).fetchone()
            if row is None:
                return False
            if self._has_active_upload(db, row["session_id"]):
                return False
            path.unlink()
            db.execute("UPDATE sessions SET bundle_missing = 1 WHERE session_id = ?",
                       (row["session_id"],))
            return True

    @staticmethod
    def _has_active_upload(db: sqlite3.Connection, session_id: str) -> bool:
        return db.execute("SELECT 1 FROM upload_jobs WHERE session_id = ? "
                          "AND status IN ('queued', 'uploading', 'ingesting') LIMIT 1",
                          (session_id,)).fetchone() is not None

    def delete_session(self, session_id: str, *, delete_bundle: bool = True) -> bool:
        record = self.get_session(session_id)
        if record is None:
            return False
        with (
            bundle_lock(Path(record.bundle_path), self._closing),
            self._metadata_transaction() as db,
        ):
            row = db.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                return False
            if row["metadata_revision"] != row["metadata_synced_revision"]:
                raise RuntimeError("元数据仍在同步，请等待完成或重试同步后再删除")
            if self._has_active_upload(db, session_id):
                raise RuntimeError("当前实验正在上传，完成后才可删除")
            if delete_bundle:
                Path(row["bundle_path"]).unlink(missing_ok=True)
            db.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        return True

    def export_bundle(self, session_id: str, destination: str | Path) -> Path:
        return self._export_current_bundle(session_id, destination)

    def reserve_upload(
        self, session_id: str, job_id: str, *, skip_uploaded: bool,
    ) -> tuple[str, int, int] | None:
        """Reserve a queued task using only a short transaction, before ZIP preparation.

        The manager owns session deduplication. Notifications are emitted by it after
        releasing its scheduling lock. Return (hash, sent, total), or None for an
        uploaded skip. Old interrupted jobs retain their resume data.
        """
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,),
            ).fetchone()
            if row is None or row["bundle_missing"] or row["deleted_at"]:
                raise ValueError("本地实验文件不可用")
            if skip_uploaded and row["uploaded"]:
                return None
            previous = db.execute(
                "SELECT * FROM upload_jobs WHERE session_id = ? AND file_hash = ? "
                "ORDER BY updated_at DESC, rowid DESC LIMIT 1", (session_id, row["sha256"]),
            ).fetchone()
            db.execute("UPDATE upload_jobs SET status = 'paused' WHERE session_id = ? "
                       "AND status IN ('queued', 'uploading', 'ingesting')", (session_id,))
            db.execute(
                """INSERT INTO upload_jobs(job_id, session_id, status, file_hash, upload_id,
                    bytes_sent, total_bytes, updated_at) VALUES (?, ?, 'queued', ?, ?, ?, ?, ?)""",
                (job_id, session_id, row["sha256"], previous["upload_id"] if previous else None,
                 previous["bytes_sent"] if previous else 0, row["size_bytes"],
                 datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")),
            )
            return row["sha256"], (previous["bytes_sent"] if previous else 0), row["size_bytes"]

    def finish_upload_reservation(self, job_id: str, *, status: str, error: str | None) -> None:
        """Release failed preparation/queued cancellation without erasing resume bytes."""
        with self._connect() as db:
            db.execute("UPDATE upload_jobs SET status = ?, error = ? WHERE job_id = ? "
                       "AND status IN ('queued', 'uploading', 'ingesting')",
                       (status, error, job_id))

    def save_upload_job(
        self, job_id: str, session_id: str, *,
        matching_record: LocalSessionRecord | None = None, **fields: Any,
    ) -> None:
        values = {
            key: fields[key]
            for key in (
                "status",
                "upload_id",
                "file_hash",
                "experiment_id",
                "bytes_sent",
                "total_bytes",
                "error",
            )
            if key in fields
        }
        values.setdefault("status", "queued")
        with self._connect() as db:
            if matching_record is not None:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                if (row is None or row["metadata_revision"] != row["metadata_synced_revision"]
                        or row["metadata_revision"] != matching_record.metadata_revision
                        or row["sha256"] != matching_record.sha256
                        or row["bundle_path"] != matching_record.bundle_path
                        or row["bundle_missing"] or row["deleted_at"]):
                    raise RuntimeError("元数据已更新，请在同步完成后重试上传")
            db.execute(
                """INSERT INTO upload_jobs(job_id, session_id, status, upload_id, file_hash,
                    experiment_id, bytes_sent, total_bytes, error, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET status=excluded.status,
                    upload_id=excluded.upload_id, file_hash=excluded.file_hash,
                    experiment_id=excluded.experiment_id, bytes_sent=excluded.bytes_sent,
                    total_bytes=excluded.total_bytes, error=excluded.error,
                    updated_at=excluded.updated_at""",
                (
                    job_id,
                    session_id,
                    values["status"],
                    values.get("upload_id"),
                    values.get("file_hash", ""),
                    values.get("experiment_id"),
                    int(values.get("bytes_sent", 0)),
                    int(values.get("total_bytes", 0)),
                    values.get("error"),
                    datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z"),
                ),
            )

        self.notify_changed(session_id)

    def get_upload_job_for_session(
        self, session_id: str, *, file_hash: str | None = None
    ) -> dict[str, Any] | None:
        predicate = "session_id = ?"
        params = (session_id,)
        if file_hash is not None:
            predicate += " AND file_hash = ?"
            params += (file_hash,)
        with self._connect() as db:
            row = db.execute(
                f"SELECT * FROM upload_jobs WHERE {predicate} "
                "ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                params,
            ).fetchone()
            return dict(row) if row is not None else None

    def get_upload_jobs_for_records(
        self, records: Iterable[LocalSessionRecord],
    ) -> dict[str, dict[str, Any]]:
        """Read the latest job for each displayed bundle hash in one query."""
        bundle_hashes = {record.session_id: record.sha256 for record in records if record.sha256}
        if not bundle_hashes:
            return {}
        with self._connect() as db:
            rows = db.execute(
                """SELECT job.* FROM json_each(?) AS bundle
                   JOIN upload_jobs AS job ON job.rowid = (
                       SELECT rowid FROM upload_jobs
                       WHERE session_id = bundle.key AND file_hash = bundle.value
                       ORDER BY updated_at DESC, rowid DESC LIMIT 1
                   )""",
                (json.dumps(bundle_hashes),),
            )
            return {row["session_id"]: dict(row) for row in rows}

    def get_sync_cursor(self, name: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT cursor FROM sync_cursor WHERE name = ?", (name,)).fetchone()
            return row[0] if row is not None else None

    def apply_mirror_changes(
        self,
        items: Iterable[dict[str, Any]],
        *,
        cursor_name: str,
        next_cursor: str,
        expected_cursor: str | None,
        reset: bool = False,
        snapshot_started_at: str | None = None,
    ) -> tuple[int, int] | None:
        """Apply a page and its cursor together, rejecting a concurrently moved cursor."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT cursor FROM sync_cursor WHERE name = ?", (cursor_name,)
            ).fetchone()
            if (row[0] if row is not None else None) != expected_cursor:
                return None
            if reset:
                # A transactional disk table tracks presence without holding the full
                # snapshot in Python/TEMP memory. DDL rolls back with the publication.
                # Keep existing rows until all items resolve their local session mapping.
                db.execute("CREATE TABLE mirror_recovery_seen (experiment_id TEXT PRIMARY KEY)")
            applied = purged = 0
            now = _utc_now()
            for item in items:
                experiment_id = item.get("experiment_id")
                if experiment_id is None:
                    continue
                version = int(item.get("change_seq") or 0)
                if reset:
                    db.execute("INSERT INTO mirror_recovery_seen VALUES (?)", (str(experiment_id),))
                    db.execute("DELETE FROM purged_cloud_experiments WHERE experiment_id = ?",
                               (str(experiment_id),))
                if item.get("kind") == "purged":
                    db.execute(
                        "INSERT OR IGNORE INTO purged_cloud_experiments(experiment_id) VALUES (?)",
                        (str(experiment_id),),
                    )
                    db.execute(
                        "DELETE FROM cloud_experiment_mirror WHERE experiment_id = ?",
                        (str(experiment_id),),
                    )
                    purged += 1
                else:
                    self._upsert_cloud_mirror(
                        db, str(experiment_id), version, item, now,
                        snapshot_started_at=snapshot_started_at if reset else None,
                    )
                    applied += 1
            if reset:
                # Do not resurrect a purged experiment through upload_jobs fallback.
                # Preserve metadata/uploads completed after the snapshot began.
                db.execute(
                    """INSERT OR IGNORE INTO purged_cloud_experiments(experiment_id)
                       SELECT experiment_id FROM cloud_experiment_mirror m
                       WHERE COALESCE(version, 0) <= ?
                       AND rtrim(updated_at, 'Z') < rtrim(?, 'Z') AND NOT EXISTS
                           (SELECT 1 FROM mirror_recovery_seen s
                            WHERE s.experiment_id = m.experiment_id)
                       UNION SELECT experiment_id FROM upload_jobs j
                       WHERE experiment_id IS NOT NULL
                       AND rtrim(updated_at, 'Z') < rtrim(?, 'Z') AND NOT EXISTS
                           (SELECT 1 FROM mirror_recovery_seen s
                            WHERE s.experiment_id = j.experiment_id)
                       AND NOT EXISTS (SELECT 1 FROM cloud_experiment_mirror m
                           WHERE m.experiment_id = j.experiment_id AND m.version > ?)""",
                    (int(next_cursor), snapshot_started_at or now,
                     snapshot_started_at or now, int(next_cursor)),
                )
                purged += db.execute(
                    """DELETE FROM cloud_experiment_mirror WHERE COALESCE(version, 0) <= ?
                       AND rtrim(updated_at, 'Z') < rtrim(?, 'Z')
                       AND NOT EXISTS (SELECT 1 FROM mirror_recovery_seen s
                           WHERE s.experiment_id = cloud_experiment_mirror.experiment_id)""",
                    (int(next_cursor), snapshot_started_at or now),
                ).rowcount
                db.execute("DROP TABLE mirror_recovery_seen")
            self._save_sync_cursor(db, cursor_name, next_cursor, now)
            return applied, purged

    def upsert_cloud_mirror(
        self, experiment_id: str, version: int, payload: dict[str, Any]
    ) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._upsert_cloud_mirror(db, experiment_id, version, payload, _utc_now())

    @staticmethod
    def _upsert_cloud_mirror(
        db: sqlite3.Connection,
        experiment_id: str,
        version: int,
        payload: dict[str, Any],
        now: str,
        snapshot_started_at: str | None = None,
    ) -> None:
        session_id = str(payload.get("session_id") or payload.get("sessionId") or experiment_id)
        # `now` identifies writes already made by this publication. They must not
        # look like external changes when a later item maps to the same local session.
        db.execute(
            """WITH target(session_id) AS (
               SELECT COALESCE(
                   (SELECT session_id FROM sessions WHERE session_id = ?),
                   (SELECT j.session_id FROM upload_jobs AS j WHERE j.experiment_id = ?
                    AND j.experiment_id = (SELECT latest.experiment_id FROM upload_jobs AS latest
                        WHERE latest.session_id = j.session_id AND latest.experiment_id IS NOT NULL
                        ORDER BY latest.updated_at DESC, latest.rowid DESC LIMIT 1)
                    ORDER BY j.updated_at DESC, j.rowid DESC LIMIT 1),
                   (SELECT session_id FROM cloud_experiment_mirror WHERE experiment_id = ?
                    LIMIT 1)
               ))
               INSERT INTO cloud_experiment_mirror(session_id, experiment_id, version,
                   payload_json, updated_at)
               SELECT session_id, ?, ?, ?, ? FROM target WHERE session_id IS NOT NULL
                   AND NOT EXISTS (SELECT 1 FROM purged_cloud_experiments WHERE experiment_id = ?)
                   AND (? IS NULL OR NOT EXISTS (
                       SELECT 1 FROM upload_jobs j WHERE j.session_id = target.session_id
                       AND j.experiment_id IS NOT NULL AND j.experiment_id <> ?
                       AND rtrim(j.updated_at, 'Z') >= rtrim(?, 'Z')))
               ON CONFLICT(session_id) DO UPDATE SET experiment_id=excluded.experiment_id,
               version=excluded.version, payload_json=excluded.payload_json,
               updated_at=excluded.updated_at
               WHERE (cloud_experiment_mirror.version IS NULL
                   OR excluded.version >= cloud_experiment_mirror.version
                   OR (excluded.experiment_id <> cloud_experiment_mirror.experiment_id
                       AND excluded.experiment_id = (SELECT latest.experiment_id
                           FROM upload_jobs AS latest WHERE latest.session_id = excluded.session_id
                           AND latest.experiment_id IS NOT NULL
                           ORDER BY latest.updated_at DESC, latest.rowid DESC LIMIT 1)))
                   AND (? IS NULL OR cloud_experiment_mirror.updated_at = ?
                       OR rtrim(cloud_experiment_mirror.updated_at, 'Z') < rtrim(?, 'Z')
                       OR (excluded.experiment_id = cloud_experiment_mirror.experiment_id
                           AND excluded.version >= cloud_experiment_mirror.version))""",
            (
                session_id, experiment_id, experiment_id, experiment_id, int(version),
                json.dumps(payload, ensure_ascii=False, sort_keys=True), now, experiment_id,
                snapshot_started_at, experiment_id, snapshot_started_at,
                snapshot_started_at, now, snapshot_started_at,
            ),
        )

    def delete_cloud_mirror(self, experiment_id: str) -> None:
        with self._connect() as db:
            db.execute(
                "DELETE FROM cloud_experiment_mirror WHERE experiment_id = ?", (experiment_id,)
            )

    def get_cloud_mirror(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT * FROM cloud_experiment_mirror WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                row = db.execute(
                    """SELECT recent.experiment_id FROM (
                           SELECT experiment_id FROM upload_jobs WHERE session_id = ?
                           AND experiment_id IS NOT NULL
                           ORDER BY updated_at DESC, rowid DESC LIMIT 1
                       ) AS recent WHERE NOT EXISTS (SELECT 1 FROM purged_cloud_experiments
                           WHERE experiment_id = recent.experiment_id)""",
                    (session_id,),
                ).fetchone()
                if row is None:
                    return None
                return {
                    "session_id": session_id,
                    "experiment_id": row["experiment_id"],
                    "payload": {},
                }
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except json.JSONDecodeError:
                payload = {}
            return {
                "session_id": row["session_id"],
                "experiment_id": row["experiment_id"],
                "version": row["version"],
                "payload": payload,
            }

    def set_sync_cursor(self, name: str, cursor: str | None) -> None:
        with self._connect() as db:
            self._save_sync_cursor(db, name, cursor, _utc_now())

    @staticmethod
    def _save_sync_cursor(
        db: sqlite3.Connection, name: str, cursor: str | None, now: str
    ) -> None:
        db.execute(
            """INSERT INTO sync_cursor(name, cursor, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET cursor=excluded.cursor,
               updated_at=excluded.updated_at""",
            (name, cursor, now),
        )


__all__ = ["DB_FILENAME", "LocalSessionRecord", "SessionLedger"]
