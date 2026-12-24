"""Local storage garbage collection and quota engine (REQ-006, DEC-007, DEC-009, DEC-030).

Responsibilities:
1. Startup & idle sweep of safely reclaimable orphan `*.partial` directories/files
   (ONLY empty directories or `.partial` dirs that already have a valid completed formal ZIP)
   and expired log files older than `log_retention_days`.
2. DEC-030 zero-accidental-deletion iron rule: **NEVER automatically delete any `*.partial`
   directory that contains non-empty measured data and has no corresponding completed formal
   ZIP on disk (even after hard crash without `recovery.json`), nor any `*.recovery` directory**.
3. Read-only listing (`list_unpacked_sessions`) and explicit user-confirmed manual deletion
   (`delete_unpacked_session`) of unique `incomplete_unpacked` session directories.
4. Storage quota & disk free-space watermark inspection (`StorageUsageReport`).
5. On-demand / policy-driven cleanup of uploaded cache ZIPs and local raw videos while
   enforcing the DEC-009 iron rule: **NEVER silently or automatically delete any unuploaded
   formal experiment ZIP (`uploaded == False`) under any circumstance**.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from emg_client.config.models import GarbageCollectionConfig

GIB_BYTES = 1024 * 1024 * 1024
DAY_SECONDS = 86400.0
DEFAULT_LOW_DISK_THRESHOLD_BYTES = 500 * 1024 * 1024  # 500 MiB
DEFAULT_QUOTA_WARNING_RATIO = 0.80
UPLOAD_REGISTRY_FILENAME = ".gc_upload_registry.json"

MEASURED_DATA_FILENAMES: frozenset[str] = frozenset(
    {
        "emg_raw.csv",
        "emg.csv",
        "emg_timing.csv",
        "emg_status.rle.csv",
        "emg_quality_intervals.csv",
        "emg_slot_gaps.csv",
        "hand_landmarks.csv",
        "events.csv",
        "events_timing.csv",
        "alignment_anchors.csv",
        "alignment.sqlite3",
        "motion_diagnostics.jsonl",
    }
)
_KNOWN_HEADER_PREFIXES: tuple[str, ...] = (
    "timestamp,",
    "seq,",
    "start_row,",
    "start_s,",
    "clock_epoch,",
    "frame_seq,",
    "trial_index,",
    "kind,",
)


def _compute_path_bytes(path: Path) -> int:
    """Return total byte size of a file or directory tree without following symlinks."""
    if not path.exists():
        return 0
    try:
        if path.is_file() or path.is_symlink():
            return int(path.lstat().st_size)
    except OSError:
        return 0

    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        root_path = Path(root)
        for fname in files:
            fpath = root_path / fname
            try:
                total += int(fpath.lstat().st_size)
            except OSError:
                pass
    return total


def _compute_latest_mtime(path: Path) -> float:
    """Return the most recent modification timestamp (epoch seconds) of a file or directory."""
    try:
        latest = float(path.stat().st_mtime)
    except OSError:
        return 0.0
    if path.is_dir():
        for root, _dirs, files in os.walk(path, followlinks=False):
            root_path = Path(root)
            for fname in files:
                try:
                    mtime = float((root_path / fname).stat().st_mtime)
                    if mtime > latest:
                        latest = mtime
                except OSError:
                    pass
    return latest


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _extract_session_stem(name: str) -> str:
    """Extract canonical session identifier from `<session_id>.zip`, `.partial`, or `.recovery`."""
    if name.endswith(".zip.partial"):
        return name[: -len(".zip.partial")]
    if name.endswith(".partial"):
        return name[: -len(".partial")]
    if name.endswith(".recovery"):
        return name[: -len(".recovery")]
    if name.lower().endswith(".zip"):
        return name[: -len(".zip")]
    return name


def _csv_has_data_payload(path: Path) -> bool:
    """Return True if a CSV file holds measured data rows (or non-header raw payload)."""
    try:
        st = path.lstat()
        if st.st_size <= 0:
            return False
        with path.open("rb") as fh:
            head = fh.read(4096)
    except OSError:
        # Fail-safe (DEC-030): unreadable non-empty file is treated as containing data.
        return True
    text = head.decode("utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    if len(lines) >= 2:
        return True
    first_lower = lines[0].lower()
    if any(first_lower.startswith(prefix) for prefix in _KNOWN_HEADER_PREFIXES):
        # Single known CSV header line with zero data rows: check whether file ends at header.
        return st.st_size > len(head)
    return True


def _partial_has_measured_data(path: Path) -> bool:
    """Return True if a staging directory holds `recovery.json` or non-empty measured data."""
    if not path.is_dir() or path.is_symlink():
        return False
    if (path / "recovery.json").is_file():
        return True
    try:
        for root, _dirs, files in os.walk(path, followlinks=False):
            root_path = Path(root)
            for fname in files:
                fpath = root_path / fname
                try:
                    st = fpath.lstat()
                except OSError:
                    return True
                if st.st_size <= 0:
                    continue
                lower = fname.lower()
                if lower == "recovery.json":
                    return True
                if lower in MEASURED_DATA_FILENAMES or lower.endswith(
                    (".csv", ".sqlite3", ".jsonl", ".npy")
                ):
                    if lower.endswith(".csv"):
                        if _csv_has_data_payload(fpath):
                            return True
                    else:
                        return True
    except OSError:
        return True
    return False


def _list_relative_files(directory: Path) -> tuple[str, ...]:
    names: list[str] = []
    if not directory.is_dir() or directory.is_symlink():
        return ()
    for root, _dirs, files in os.walk(directory, followlinks=False):
        root_path = Path(root)
        for fname in files:
            rel = (root_path / fname).relative_to(directory).as_posix()
            names.append(rel)
    names.sort()
    return tuple(names)


@dataclass(frozen=True, slots=True)
class UnpackedSessionInfo:
    """Read-only descriptor for a unique unpacked/recovery session directory (DEC-030)."""

    session_id: str
    path: str
    size_bytes: int
    files: tuple[str, ...]
    reason: str
    status: str = "incomplete_unpacked"
    upload_allowed: bool = False
    has_recovery_marker: bool = False
    modified_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["files"] = list(self.files)
        return payload


@dataclass(slots=True)
class StorageUsageReport:
    """Structured storage quota and category usage snapshot for `<data_root_dir>`."""

    data_root_dir: str
    quota_bytes: int
    total_used_bytes: int
    disk_free_bytes: int
    unuploaded_zip_count: int = 0
    unuploaded_zip_bytes: int = 0
    uploaded_cache_zip_count: int = 0
    uploaded_cache_zip_bytes: int = 0
    raw_video_session_count: int = 0
    raw_video_bytes: int = 0
    partial_item_count: int = 0
    partial_bytes: int = 0
    unpacked_protected_count: int = 0
    unpacked_protected_bytes: int = 0
    log_file_count: int = 0
    log_bytes: int = 0
    usage_ratio: float = 0.0
    quota_warning: bool = False
    quota_exceeded: bool = False
    low_disk_space_warning: bool = False
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class GcSweepResult:
    """Audit report of a startup, automatic policy, or one-click garbage collection sweep."""

    removed_partial_paths: list[str] = field(default_factory=list)
    removed_partial_bytes: int = 0
    removed_log_paths: list[str] = field(default_factory=list)
    removed_log_bytes: int = 0
    removed_uploaded_zip_paths: list[str] = field(default_factory=list)
    removed_uploaded_zip_bytes: int = 0
    removed_raw_video_paths: list[str] = field(default_factory=list)
    removed_raw_video_bytes: int = 0
    protected_unuploaded_zip_paths: list[str] = field(default_factory=list)
    protected_unuploaded_zip_bytes: int = 0
    protected_unpacked_partial_paths: list[str] = field(default_factory=list)
    protected_unpacked_partial_bytes: int = 0
    skipped_active_partial_paths: list[str] = field(default_factory=list)
    total_freed_bytes: int = 0
    errors: list[str] = field(default_factory=list)
    usage_after: StorageUsageReport | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.usage_after is not None:
            payload["usage_after"] = self.usage_after.to_dict()
        return payload


class StorageGarbageCollector:
    """Local storage quota monitor and garbage collection engine enforcing DEC-009 protection."""

    def __init__(
        self,
        data_root_dir: str | Path,
        config: GarbageCollectionConfig | None = None,
        *,
        log_dir: str | Path | None = None,
        uploaded_session_ids: Iterable[str] = (),
        is_uploaded_fn: Callable[[Path], bool] | None = None,
        delete_uploaded_fn: Callable[[Path], bool] | None = None,
        low_disk_threshold_bytes: int = DEFAULT_LOW_DISK_THRESHOLD_BYTES,
        quota_warning_ratio: float = DEFAULT_QUOTA_WARNING_RATIO,
        free_bytes_provider: Callable[[Path], int] | None = None,
        clock_fn: Callable[[], float] = time.time,
        persist_registry: bool = False,
    ) -> None:
        self._data_root_dir = Path(data_root_dir)
        self._config = config if config is not None else GarbageCollectionConfig()
        self._config.validate()
        self._log_dir = Path(log_dir) if log_dir is not None else (self._data_root_dir / "logs")
        self._is_uploaded_fn = is_uploaded_fn
        self._delete_uploaded_fn = delete_uploaded_fn
        self._low_disk_threshold_bytes = max(0, int(low_disk_threshold_bytes))
        self._quota_warning_ratio = float(quota_warning_ratio)
        self._free_bytes_provider = free_bytes_provider
        self._clock_fn = clock_fn
        self._persist_registry = bool(persist_registry)

        self._uploaded_keys: set[str] = {
            _extract_session_stem(str(item).strip())
            for item in uploaded_session_ids
            if str(item).strip()
        }
        self._load_persisted_registry()

    @property
    def data_root_dir(self) -> Path:
        return self._data_root_dir

    @property
    def log_dir(self) -> Path:
        return self._log_dir

    @property
    def config(self) -> GarbageCollectionConfig:
        return self._config

    def update_config(self, config: GarbageCollectionConfig) -> None:
        config.validate()
        self._config = config

    def _registry_path(self) -> Path:
        return self._data_root_dir / UPLOAD_REGISTRY_FILENAME

    def _load_persisted_registry(self) -> None:
        reg_path = self._registry_path()
        if not reg_path.is_file():
            return
        try:
            raw = json.loads(reg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("uploaded"), list):
                for item in raw["uploaded"]:
                    stem = _extract_session_stem(str(item).strip())
                    if stem:
                        self._uploaded_keys.add(stem)
        except Exception:
            pass

    def _save_persisted_registry(self) -> None:
        if not self._persist_registry:
            return
        try:
            self._data_root_dir.mkdir(parents=True, exist_ok=True)
            reg_path = self._registry_path()
            payload = {"uploaded": sorted(self._uploaded_keys)}
            reg_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    def mark_session_uploaded(
        self,
        session_id_or_zip_name: str,
        *,
        uploaded: bool = True,
    ) -> None:
        """Mark a session ID or `.zip` filename as uploaded (or unuploaded)."""
        stem = _extract_session_stem(str(session_id_or_zip_name).strip())
        if not stem:
            return
        if uploaded:
            self._uploaded_keys.add(stem)
        else:
            self._uploaded_keys.discard(stem)
        self._save_persisted_registry()

    def is_zip_uploaded(self, zip_path: str | Path) -> bool:
        """Return True ONLY if `zip_path` is explicitly confirmed as uploaded (DEC-009).

        Any uncertainty or missing record defaults strictly to False (protected unuploaded).
        """
        path = Path(zip_path)
        if path.suffix.lower() != ".zip" or path.is_symlink():
            return False
        if self._is_uploaded_fn is not None:
            try:
                return bool(self._is_uploaded_fn(path))
            except Exception:
                return False
        # A legacy registry identifies only a filename. Keep it for collectors
        # without a ledger, where callers explicitly use that registry as the authority.
        return _extract_session_stem(path.name) in self._uploaded_keys

    def _get_disk_free_bytes(self) -> int:
        target = self._data_root_dir if self._data_root_dir.exists() else Path.cwd()
        if self._free_bytes_provider is not None:
            try:
                return max(0, int(self._free_bytes_provider(target)))
            except Exception:
                pass
        try:
            return int(shutil.disk_usage(target).free)
        except OSError:
            return 0

    def _iter_recovery_dirs(self) -> list[Path]:
        if not self._data_root_dir.is_dir():
            return []
        return sorted(
            (
                item
                for item in self._data_root_dir.iterdir()
                if item.is_dir() and not item.is_symlink() and item.name.endswith(".recovery")
            ),
            key=lambda p: p.name,
        )

    def _has_completed_formal_zip(self, stem: str) -> bool:
        """Return True ONLY when a valid, non-empty formal `<stem>.zip` exists on disk."""
        if not stem or not self._data_root_dir.is_dir():
            return False
        candidate = self._data_root_dir / f"{stem}.zip"
        if not candidate.is_file() or candidate.is_symlink():
            return False
        try:
            if candidate.stat().st_size <= 0:
                return False
            with zipfile.ZipFile(candidate, "r") as bundle:
                return "manifest.json" in bundle.namelist()
        except (OSError, zipfile.BadZipFile):
            return False

    def _is_protected_unpacked_partial(self, partial_path: Path) -> bool:
        """DEC-030: True iff `partial_path` holds unique measured data with no formal ZIP."""
        if not partial_path.is_dir() or partial_path.is_symlink():
            return False
        if (partial_path / "recovery.json").is_file():
            return True
        stem = _extract_session_stem(partial_path.name)
        if self._has_completed_formal_zip(stem):
            return False
        return _partial_has_measured_data(partial_path)

    def list_unpacked_sessions(
        self,
        *,
        active_session_ids: Iterable[str] = (),
    ) -> list[UnpackedSessionInfo]:
        """List all unique unpacked/recovery session directories for UI review (DEC-030)."""
        active_stems = {
            _extract_session_stem(str(sid).strip())
            for sid in active_session_ids
            if str(sid).strip()
        }
        items: list[UnpackedSessionInfo] = []
        if not self._data_root_dir.is_dir():
            return items

        for recovery_dir in self._iter_recovery_dirs():
            stem = _extract_session_stem(recovery_dir.name)
            if stem in active_stems:
                continue
            mtime = _compute_latest_mtime(recovery_dir)
            modified_utc = (
                datetime.fromtimestamp(mtime, tz=UTC).replace(microsecond=0).isoformat().replace(
                    "+00:00", "Z"
                )
                if mtime > 0
                else None
            )
            items.append(
                UnpackedSessionInfo(
                    session_id=stem,
                    path=str(recovery_dir),
                    size_bytes=_compute_path_bytes(recovery_dir),
                    files=_list_relative_files(recovery_dir),
                    reason="recovery_directory",
                    status="incomplete_unpacked",
                    upload_allowed=False,
                    has_recovery_marker=(recovery_dir / "recovery.json").is_file(),
                    modified_utc=modified_utc,
                )
            )

        for partial_path in self._iter_partial_items():
            if partial_path.parent != self._data_root_dir:
                continue
            stem = _extract_session_stem(partial_path.name)
            if stem in active_stems:
                continue
            if not self._is_protected_unpacked_partial(partial_path):
                continue
            has_marker = (partial_path / "recovery.json").is_file()
            mtime = _compute_latest_mtime(partial_path)
            modified_utc = (
                datetime.fromtimestamp(mtime, tz=UTC).replace(microsecond=0).isoformat().replace(
                    "+00:00", "Z"
                )
                if mtime > 0
                else None
            )
            items.append(
                UnpackedSessionInfo(
                    session_id=stem,
                    path=str(partial_path),
                    size_bytes=_compute_path_bytes(partial_path),
                    files=_list_relative_files(partial_path),
                    reason=(
                        "partial_with_recovery_marker"
                        if has_marker
                        else "unpacked_partial_no_formal_zip"
                    ),
                    status="incomplete_unpacked",
                    upload_allowed=False,
                    has_recovery_marker=has_marker,
                    modified_utc=modified_utc,
                )
            )
        items.sort(key=lambda info: (info.session_id, info.path))
        return items

    def delete_unpacked_session(
        self,
        path_or_session_id: str | Path,
        *,
        active_session_ids: Iterable[str] = (),
    ) -> bool:
        """Explicit user-confirmed manual deletion of a single unpacked/recovery directory."""
        active_stems = {
            _extract_session_stem(str(sid).strip())
            for sid in active_session_ids
            if str(sid).strip()
        }
        root = self._data_root_dir.resolve()
        raw = Path(path_or_session_id)
        candidates: list[Path] = []
        if raw.is_absolute():
            candidates.append(raw)
        else:
            direct = self._data_root_dir / raw
            if direct.exists():
                candidates.append(direct)
            else:
                stem = _extract_session_stem(str(path_or_session_id).strip())
                if stem:
                    for suffix in (".partial", ".recovery"):
                        cand = self._data_root_dir / f"{stem}{suffix}"
                        if cand.exists():
                            candidates.append(cand)
        if not candidates:
            return False
        target = candidates[0]
        if target.is_symlink():
            raise ValueError(f"Refusing to delete symlink unpacked path: {target}")
        resolved = target.resolve()
        if resolved.parent != root:
            raise ValueError(f"Refusing to delete unpacked path outside data_root_dir: {target}")
        if not resolved.is_dir() or not (
            resolved.name.endswith(".partial") or resolved.name.endswith(".recovery")
        ):
            raise ValueError(f"Only .partial/.recovery directories may be deleted here: {target}")
        stem = _extract_session_stem(resolved.name)
        if stem in active_stems:
            raise ValueError(f"Cannot delete active session directory: {stem}")
        _remove_path(resolved)
        return True

    def _iter_partial_items(self) -> list[Path]:
        partials: list[Path] = []
        if self._data_root_dir.is_dir():
            for item in sorted(self._data_root_dir.iterdir(), key=lambda p: p.name):
                if item.name.endswith(".partial"):
                    partials.append(item)
            videos_dir = self._data_root_dir / "videos"
            if videos_dir.is_dir():
                for v_item in sorted(videos_dir.iterdir(), key=lambda p: p.name):
                    if v_item.name.endswith(".partial"):
                        partials.append(v_item)
        return partials

    def _iter_formal_zips(self) -> list[Path]:
        if not self._data_root_dir.is_dir():
            return []
        return sorted(
            (
                p
                for p in self._data_root_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".zip"
            ),
            key=lambda p: p.name,
        )

    def _iter_raw_video_items(self) -> list[Path]:
        videos_dir = self._data_root_dir / "videos"
        if not videos_dir.is_dir():
            return []
        return sorted(
            (p for p in videos_dir.iterdir() if not p.name.endswith(".partial")),
            key=lambda p: p.name,
        )

    def _iter_log_files(self) -> list[Path]:
        if not self._log_dir.is_dir():
            return []
        return sorted(
            (
                p
                for p in self._log_dir.iterdir()
                if p.is_file() and (".log" in p.name or p.suffix == ".log")
            ),
            key=lambda p: p.name,
        )

    def inspect_usage(self) -> StorageUsageReport:
        """Compute current disk and category byte usage against `storage_quota_gib`."""
        quota_bytes = max(1, int(round(self._config.storage_quota_gib * GIB_BYTES)))
        disk_free_bytes = self._get_disk_free_bytes()

        unuploaded_count = 0
        unuploaded_bytes = 0
        uploaded_count = 0
        uploaded_bytes = 0
        for zip_path in self._iter_formal_zips():
            sz = _compute_path_bytes(zip_path)
            if self.is_zip_uploaded(zip_path):
                uploaded_count += 1
                uploaded_bytes += sz
            else:
                unuploaded_count += 1
                unuploaded_bytes += sz

        raw_videos = self._iter_raw_video_items()
        raw_video_count = len(raw_videos)
        raw_video_bytes = sum(_compute_path_bytes(p) for p in raw_videos)

        partials = self._iter_partial_items()
        partial_count = len(partials)
        partial_bytes = sum(_compute_path_bytes(p) for p in partials)

        recoveries = self._iter_recovery_dirs()
        recovery_bytes = sum(_compute_path_bytes(p) for p in recoveries)
        unpacked_protected = self.list_unpacked_sessions()
        unpacked_protected_count = len(unpacked_protected)
        unpacked_protected_bytes = sum(item.size_bytes for item in unpacked_protected)
        reclaimable_partial_count = max(
            0,
            sum(
                1
                for p in partials
                if not (p.parent == self._data_root_dir and self._is_protected_unpacked_partial(p))
            ),
        )

        logs = self._iter_log_files()
        log_count = len(logs)
        log_bytes = sum(_compute_path_bytes(p) for p in logs)

        total_used = (
            unuploaded_bytes
            + uploaded_bytes
            + raw_video_bytes
            + partial_bytes
            + recovery_bytes
            + log_bytes
        )
        usage_ratio = total_used / float(quota_bytes)
        quota_warning = usage_ratio >= self._quota_warning_ratio
        quota_exceeded = total_used > quota_bytes
        low_disk_warning = disk_free_bytes <= self._low_disk_threshold_bytes

        recommendations: list[str] = []
        if unpacked_protected_count > 0:
            recommendations.append(
                f"检测到 {unpacked_protected_count} 项未封包实测数据"
                f"（{unpacked_protected_bytes} B），"
                "按 DEC-030 受自动保护不会被自动删除，请在会话列表中核查或手工处理。"
            )
        if reclaimable_partial_count > 0:
            recommendations.append(
                f"检测到 {reclaimable_partial_count} 项可安全回收的空/已封包残留"
                " .partial，建议清理。"
            )
        if uploaded_count > 0:
            recommendations.append(
                f"存在 {uploaded_count} 个已上传本地缓存 ZIP（{uploaded_bytes} B），"
                "可按需清理释放空间。"
            )
        if raw_video_count > 0:
            recommendations.append(
                f"存在 {raw_video_count} 项本地原始视频录制（{raw_video_bytes} B），"
                "确认补算或归档后可按需清理。"
            )
        if quota_exceeded:
            recommendations.append(
                f"本地存储占用（{total_used} B）已超过配额上限（{quota_bytes} B）；"
                "未上传正式包受铁律保护不会自动删除，请先上传或清理已上传缓存/原始视频。"
            )
        elif quota_warning:
            recommendations.append(
                f"本地存储占用已达配额的 {usage_ratio * 100.0:.1f}%，"
                "建议及时上传并清理已上传缓存或原始视频。"
            )
        if low_disk_warning:
            recommendations.append(
                f"磁盘可用空间不足（仅剩 {disk_free_bytes} B），请立即释放磁盘空间。"
            )

        return StorageUsageReport(
            data_root_dir=str(self._data_root_dir),
            quota_bytes=quota_bytes,
            total_used_bytes=total_used,
            disk_free_bytes=disk_free_bytes,
            unuploaded_zip_count=unuploaded_count,
            unuploaded_zip_bytes=unuploaded_bytes,
            uploaded_cache_zip_count=uploaded_count,
            uploaded_cache_zip_bytes=uploaded_bytes,
            raw_video_session_count=raw_video_count,
            raw_video_bytes=raw_video_bytes,
            partial_item_count=partial_count,
            partial_bytes=partial_bytes,
            unpacked_protected_count=unpacked_protected_count,
            unpacked_protected_bytes=unpacked_protected_bytes,
            log_file_count=log_count,
            log_bytes=log_bytes,
            usage_ratio=round(usage_ratio, 6),
            quota_warning=quota_warning,
            quota_exceeded=quota_exceeded,
            low_disk_space_warning=low_disk_warning,
            recommendations=recommendations,
        )

    def run_startup_sweep(
        self,
        *,
        active_session_ids: Iterable[str] = (),
    ) -> GcSweepResult:
        """Execute startup garbage collection according to `GarbageCollectionConfig` (DEC-009)."""
        return self.run_policy_sweep(
            active_session_ids=active_session_ids,
            clean_partials=self._config.clean_partial_on_startup,
            clean_expired_logs=self._config.clean_expired_logs_on_startup,
            clean_uploaded_cache=self._config.auto_clean_uploaded_cache,
            clean_raw_videos_older_than_days=self._config.auto_clean_raw_video_days,
            clean_all_raw_videos=False,
        )

    def run_one_click_cleanup(
        self,
        *,
        active_session_ids: Iterable[str] = (),
        clean_uploaded_cache: bool = True,
        clean_all_raw_videos: bool = False,
        clean_raw_videos_older_than_days: int | None = None,
    ) -> GcSweepResult:
        """Execute user-triggered one-click cleanup while strictly protecting unuploaded ZIPs."""
        return self.run_policy_sweep(
            active_session_ids=active_session_ids,
            clean_partials=True,
            clean_expired_logs=True,
            clean_uploaded_cache=clean_uploaded_cache,
            clean_raw_videos_older_than_days=clean_raw_videos_older_than_days,
            clean_all_raw_videos=clean_all_raw_videos,
        )

    def run_policy_sweep(
        self,
        *,
        active_session_ids: Iterable[str] = (),
        clean_partials: bool = True,
        clean_expired_logs: bool = True,
        clean_uploaded_cache: bool | None = None,
        clean_raw_videos_older_than_days: int | None = None,
        clean_all_raw_videos: bool = False,
    ) -> GcSweepResult:
        """Run a configurable GC sweep enforcing the DEC-009 unuploaded formal ZIP protection."""
        now_ts = float(self._clock_fn())
        active_stems = {
            _extract_session_stem(str(sid).strip())
            for sid in active_session_ids
            if str(sid).strip()
        }
        do_clean_uploaded = (
            self._config.auto_clean_uploaded_cache
            if clean_uploaded_cache is None
            else bool(clean_uploaded_cache)
        )
        video_retention_days = (
            self._config.auto_clean_raw_video_days
            if clean_raw_videos_older_than_days is None
            else clean_raw_videos_older_than_days
        )

        result = GcSweepResult()

        # 1. Clean ONLY safely reclaimable `.partial` items (DEC-030 iron rule):
        #    NEVER delete active sessions, `.recovery` dirs, dirs with `recovery.json`,
        #    or ANY `.partial` directory holding non-empty measured data without a
        #    corresponding completed formal ZIP on disk!
        if clean_partials:
            for partial_path in self._iter_partial_items():
                stem = _extract_session_stem(partial_path.name)
                if stem in active_stems:
                    result.skipped_active_partial_paths.append(str(partial_path))
                    continue
                if partial_path.parent == self._data_root_dir and (
                    self._is_protected_unpacked_partial(partial_path)
                ):
                    sz = _compute_path_bytes(partial_path)
                    result.protected_unpacked_partial_paths.append(str(partial_path))
                    result.protected_unpacked_partial_bytes += sz
                    continue
                sz = _compute_path_bytes(partial_path)
                try:
                    _remove_path(partial_path)
                    result.removed_partial_paths.append(str(partial_path))
                    result.removed_partial_bytes += sz
                    result.total_freed_bytes += sz
                except OSError as exc:
                    result.errors.append(f"Failed to remove partial {partial_path}: {exc}")
        for recovery_dir in self._iter_recovery_dirs():
            sz = _compute_path_bytes(recovery_dir)
            result.protected_unpacked_partial_paths.append(str(recovery_dir))
            result.protected_unpacked_partial_bytes += sz

        # 2. Clean expired log files older than `log_retention_days`
        if clean_expired_logs:
            log_cutoff_ts = now_ts - float(self._config.log_retention_days) * DAY_SECONDS
            for log_path in self._iter_log_files():
                mtime = _compute_latest_mtime(log_path)
                if mtime <= log_cutoff_ts:
                    sz = _compute_path_bytes(log_path)
                    try:
                        _remove_path(log_path)
                        result.removed_log_paths.append(str(log_path))
                        result.removed_log_bytes += sz
                        result.total_freed_bytes += sz
                    except OSError as exc:
                        result.errors.append(f"Failed to remove expired log {log_path}: {exc}")

        # 3. Scan formal `.zip` bundles:
        #    IRON RULE (DEC-009): Unuploaded formal ZIPs (`is_zip_uploaded == False`) are
        #    UNCONDITIONALLY exempted and recorded in `protected_unuploaded_zip_paths`.
        for zip_path in self._iter_formal_zips():
            stem = _extract_session_stem(zip_path.name)
            try:
                original = zip_path.lstat()
            except OSError as exc:
                result.errors.append(f"Failed to inspect ZIP {zip_path}: {exc}")
                continue
            uploaded = stem not in active_stems and self.is_zip_uploaded(zip_path)
            if uploaded and do_clean_uploaded:
                try:
                    current = zip_path.lstat()
                    uploaded = (
                        os.path.samestat(original, current)
                        and original.st_size == current.st_size
                        and original.st_mtime_ns == current.st_mtime_ns
                        and original.st_ctime_ns == current.st_ctime_ns
                    )
                    if uploaded:
                        if self._delete_uploaded_fn is not None:
                            uploaded = self._delete_uploaded_fn(zip_path)
                        else:
                            zip_path.unlink()
                    if uploaded:
                        result.removed_uploaded_zip_paths.append(str(zip_path))
                        result.removed_uploaded_zip_bytes += original.st_size
                        result.total_freed_bytes += original.st_size
                except OSError as exc:
                    result.errors.append(f"Failed to remove uploaded cache ZIP {zip_path}: {exc}")
            if not uploaded:
                result.protected_unuploaded_zip_paths.append(str(zip_path))
                result.protected_unuploaded_zip_bytes += original.st_size

        # 4. Clean local raw video recordings when explicitly requested or expired by policy
        if clean_all_raw_videos or video_retention_days is not None:
            video_cutoff_ts = (
                now_ts - float(video_retention_days) * DAY_SECONDS
                if video_retention_days is not None
                else now_ts
            )
            for video_item in self._iter_raw_video_items():
                stem = _extract_session_stem(video_item.name)
                if stem in active_stems:
                    continue
                mtime = _compute_latest_mtime(video_item)
                should_delete = clean_all_raw_videos or (mtime <= video_cutoff_ts)
                if should_delete:
                    sz = _compute_path_bytes(video_item)
                    try:
                        _remove_path(video_item)
                        result.removed_raw_video_paths.append(str(video_item))
                        result.removed_raw_video_bytes += sz
                        result.total_freed_bytes += sz
                    except OSError as exc:
                        result.errors.append(f"Failed to remove raw video {video_item}: {exc}")

        result.usage_after = self.inspect_usage()
        return result


__all__ = [
    "DAY_SECONDS",
    "DEFAULT_LOW_DISK_THRESHOLD_BYTES",
    "DEFAULT_QUOTA_WARNING_RATIO",
    "GIB_BYTES",
    "GcSweepResult",
    "MEASURED_DATA_FILENAMES",
    "StorageGarbageCollector",
    "StorageUsageReport",
    "UPLOAD_REGISTRY_FILENAME",
    "UnpackedSessionInfo",
]
