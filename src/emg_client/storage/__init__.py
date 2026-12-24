"""Storage domain package (P4 streaming bundle writer, dual EMG CSVs, SQLite ledger, GC engine).

Exports are resolved on first access so spawned roles only load their own dependencies.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BUNDLE_FILE_FORMAT": ("emg_client.storage.bundle_writer", "BUNDLE_FILE_FORMAT"),
    "BUNDLE_FORMAT_VERSION": ("emg_client.storage.bundle_writer", "BUNDLE_FILE_FORMAT"),
    "BUNDLE_SCHEMA": ("emg_client.storage.bundle_writer", "BUNDLE_SCHEMA"),
    "BUNDLE_SCHEMA_VERSION": ("emg_client.storage.bundle_writer", "BUNDLE_SCHEMA_VERSION"),
    "BundleFileDescriptor": ("emg_client.storage.bundle_writer", "BundleFileDescriptor"),
    "BundleFinalizeSummary": ("emg_client.storage.bundle_writer", "BundleFinalizeSummary"),
    "BundleManifest": ("emg_client.storage.bundle_writer", "BundleManifest"),
    "DAY_SECONDS": ("emg_client.storage.garbage_collector", "DAY_SECONDS"),
    "DB_FILENAME": ("emg_client.storage.sqlite_repo", "DB_FILENAME"),
    "DEFAULT_LOW_DISK_THRESHOLD_BYTES": (
        "emg_client.storage.garbage_collector",
        "DEFAULT_LOW_DISK_THRESHOLD_BYTES",
    ),
    "DEFAULT_PRODUCER": ("emg_client.storage.bundle_writer", "DEFAULT_PRODUCER"),
    "DEFAULT_QUOTA_WARNING_RATIO": (
        "emg_client.storage.garbage_collector",
        "DEFAULT_QUOTA_WARNING_RATIO",
    ),
    "DEFAULT_SOURCE": ("emg_client.storage.bundle_writer", "DEFAULT_SOURCE"),
    "DEFAULT_TIME_BASE": ("emg_client.storage.bundle_writer", "DEFAULT_TIME_BASE"),
    "EMG_CHANNEL_COUNT": ("emg_client.storage.bundle_writer", "EMG_CHANNEL_COUNT"),
    "EMG_CSV_COLUMNS": ("emg_client.storage.bundle_writer", "EMG_CSV_COLUMNS"),
    "EMG_SLOT_GAPS_FILENAME": ("emg_client.storage.bundle_writer", "EMG_SLOT_GAPS_FILENAME"),
    "EMG_SLOT_GAP_COLUMNS": ("emg_client.storage.bundle_writer", "EMG_SLOT_GAP_COLUMNS"),
    "EMG_TIMING_COLUMNS": ("emg_client.storage.bundle_writer", "EMG_TIMING_COLUMNS"),
    "EMG_TIMING_FILENAME": ("emg_client.storage.bundle_writer", "EMG_TIMING_FILENAME"),
    "EVENTS_FILENAME": ("emg_client.storage.bundle_writer", "EVENTS_FILENAME"),
    "FORBIDDEN_VIDEO_EXTENSIONS": (
        "emg_client.storage.bundle_writer",
        "FORBIDDEN_VIDEO_EXTENSIONS",
    ),
    "GIB_BYTES": ("emg_client.storage.garbage_collector", "GIB_BYTES"),
    "GcSweepResult": ("emg_client.storage.garbage_collector", "GcSweepResult"),
    "HAND_LANDMARKS_FILENAME": ("emg_client.storage.bundle_writer", "HAND_LANDMARKS_FILENAME"),
    "InsufficientDiskSpaceError": (
        "emg_client.storage.bundle_writer",
        "InsufficientDiskSpaceError",
    ),
    "LocalSessionRecord": ("emg_client.storage.sqlite_repo", "LocalSessionRecord"),
    "MAX_UPLOAD_DURATION_SEC": (
        "emg_client.storage.upload_eligibility",
        "MAX_UPLOAD_DURATION_SEC",
    ),
    "MAX_UPLOAD_SIZE_BYTES": (
        "emg_client.storage.upload_eligibility",
        "MAX_UPLOAD_SIZE_BYTES",
    ),
    "MANIFEST_FILENAME": ("emg_client.storage.bundle_writer", "MANIFEST_FILENAME"),
    "PRIMARY_FILTERED_EMG_FILENAME": (
        "emg_client.storage.bundle_writer",
        "PRIMARY_FILTERED_EMG_FILENAME",
    ),
    "QUALITY_FILENAME": ("emg_client.storage.bundle_writer", "QUALITY_FILENAME"),
    "QUALITY_SCHEMA": ("emg_client.storage.bundle_writer", "QUALITY_SCHEMA"),
    "QUALITY_SCHEMA_VERSION": ("emg_client.storage.bundle_writer", "QUALITY_SCHEMA_VERSION"),
    "QualityReport": ("emg_client.storage.bundle_writer", "QualityReport"),
    "SIDECAR_RAW_EMG_FILENAME": ("emg_client.storage.bundle_writer", "SIDECAR_RAW_EMG_FILENAME"),
    "SessionBundleWriter": ("emg_client.storage.bundle_writer", "SessionBundleWriter"),
    "SessionLedger": ("emg_client.storage.sqlite_repo", "SessionLedger"),
    "StorageGarbageCollector": ("emg_client.storage.garbage_collector", "StorageGarbageCollector"),
    "StorageUsageReport": ("emg_client.storage.garbage_collector", "StorageUsageReport"),
    "UPLOAD_REGISTRY_FILENAME": (
        "emg_client.storage.garbage_collector",
        "UPLOAD_REGISTRY_FILENAME",
    ),
    "UnpackedSessionInfo": ("emg_client.storage.garbage_collector", "UnpackedSessionInfo"),
    "UploadEligibility": ("emg_client.storage.upload_eligibility", "UploadEligibility"),
    "UploadEligibilityError": (
        "emg_client.storage.upload_eligibility",
        "UploadEligibilityError",
    ),
    "VALID_COLLECTION_MODES": ("emg_client.storage.bundle_writer", "VALID_COLLECTION_MODES"),
    "compute_file_sha256": ("emg_client.storage.bundle_writer", "compute_file_sha256"),
    "evaluate_upload_eligibility": (
        "emg_client.storage.upload_eligibility",
        "evaluate_upload_eligibility",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = import_module(module)
    for part in attribute.split("."):
        value = getattr(value, part)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
