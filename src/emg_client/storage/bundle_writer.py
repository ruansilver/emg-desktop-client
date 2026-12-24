"""Constant-memory streaming `.partial` session bundle writer and flat ZIP packager (REQ-006).

Implements the DEC-011 dual-EMG contract (`emg.csv` for filtered waveform + `emg_raw.csv` for
100% unfiltered raw µV waveform), continuous `hand_landmarks.csv` / discrete `events.csv`
cross-stream EMG bracketed time alignment, offline full-frame MediaPipe backfill replacement,
real configuration `manifest.json`, `quality.json` diagnostic sidecar, and atomic flat ZIP
`emg_session_bundle_v1` finalization with SHA-256 verification.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import shutil
import sqlite3
import time
import zipfile
from collections.abc import Callable, Iterable
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import numpy as np

from emg_client import __producer__
from emg_client.config.models import EmgConfig, EmgResamplerConfig
from emg_client.emg.contracts import (
    RAW_QUALITY_INTERVAL_TYPES,
    BleConstants,
    EmgBatch,
    EmgRecordedPacket,
    RawQualityInterval,
    SlotGapInterval,
)
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_RESERVED,
    RAW_SLOT_MAX_MISS_RATIO,
    RAW_SLOT_WINDOW_SECONDS,
    STATUS_RLE_COLUMNS,
    UNSTABLE_STATUS_MASK,
    ResamplingQualityAccumulator,
    RleStatusWriter,
    StableSegment,
    iter_rle_status,
    raw_slot_window_params,
    valid_raw_slot_ranges,
)
from emg_client.storage.final_alignment import TIMING_COLUMNS, FinalAlignmentSpool, StagedFrame
from emg_client.storage.naming import default_experiment_name
from emg_client.storage.quality_intervals import (
    QUALITY_INTERVAL_COLUMNS,
    finalize_quality_intervals,
    write_raw_interval,
)
from emg_client.storage.upload_eligibility import evaluate_upload_eligibility
from emg_client.vision.contracts import (
    HAND_LANDMARK_COUNT,
    HAND_LANDMARK_CSV_COLUMNS,
    HandLandmarkFrame,
    OfflineBackfillSummary,
    VideoRecordingSummary,
)
from emg_client.vision.discrete_gesture import (
    DEFAULT_EVENT_KIND,
    EVENT_CSV_COLUMNS,
    DiscreteDetectionStatus,
    DiscreteGestureEvent,
)
from emg_client.vision.time_alignment import EmgTimeAnchorBuffer

_LOG = logging.getLogger(__name__)

BUNDLE_SCHEMA = "emg-session-bundle"
BUNDLE_SCHEMA_VERSION = "1.2"
BUNDLE_FILE_FORMAT = "emg_session_bundle_v1"
QUALITY_SCHEMA = "emg-session-quality"
QUALITY_SCHEMA_VERSION = "1.2"

DEFAULT_PRODUCER = __producer__
DEFAULT_SOURCE = "desktop"
DEFAULT_TIME_BASE = "seconds"
DISK_PRECHECK_SAFETY_FACTOR = 1.2

MANIFEST_FILENAME = "manifest.json"
PRIMARY_FILTERED_EMG_FILENAME = "emg.csv"
SIDECAR_RAW_EMG_FILENAME = "emg_raw.csv"
HAND_LANDMARKS_FILENAME = "hand_landmarks.csv"
EVENTS_FILENAME = "events.csv"
QUALITY_FILENAME = "quality.json"
EMG_STATUS_FILENAME = "emg_status.rle.csv"
EMG_INTERVALS_FILENAME = "emg_quality_intervals.csv"
EMG_SLOT_GAPS_FILENAME = "emg_slot_gaps.csv"
EMG_TIMING_FILENAME = "emg_timing.csv"
EMG_TIMING_COLUMNS = (
    "seq",
    "slot",
    "host_mono_ns",
    "clock_epoch",
    "device_us",
    "stream_seconds",
    "sample_flags",
)
EMG_SLOT_GAP_COLUMNS = (
    "clock_epoch",
    "stream_id",
    "start_slot",
    "end_slot",
    "gap_slots",
    "start_s",
    "end_s",
    "reason",
)
EMG_SLOT_GAP_REASONS = frozenset({
    "dev_missed",
    "dev_spi_err",
    "dev_ring_drop",
    "link_or_late",
    "write_drop",
    "disconnect_unknown",
})


class InsufficientDiskSpaceError(OSError):
    """Raised when free disk space is below 1.2x staging directory size before packaging."""

    def __init__(
        self,
        message: str,
        *,
        free_bytes: int,
        required_bytes: int,
        staging_bytes: int,
        partial_dir: Path,
    ) -> None:
        super().__init__(message)
        self.free_bytes = int(free_bytes)
        self.required_bytes = int(required_bytes)
        self.staging_bytes = int(staging_bytes)
        self.partial_dir = Path(partial_dir)


def _normalize_slot_gap_reason(reason: str) -> str:
    token = str(reason or "").strip().lower()
    if token in EMG_SLOT_GAP_REASONS:
        return token
    if "disconnect" in token:
        return "disconnect_unknown"
    if "write" in token:
        return "write_drop"
    if "spi" in token:
        return "dev_spi_err"
    if "ring" in token:
        return "dev_ring_drop"
    if "missed" in token or "period" in token:
        return "dev_missed"
    return "link_or_late"

EMG_CHANNEL_COUNT = BleConstants.EMG_CHANNEL_COUNT
EMG_CSV_COLUMNS: tuple[str, ...] = (
    "timestamp",
    *(f"emg_ch{idx}" for idx in range(EMG_CHANNEL_COUNT)),
)
_CSV_BLOCK_ROWS = 256
_CSV_BUFFER_BYTES = 128 * 1024
# %f defaults to the same six decimals as %.6f and lets CPython write each
# conversion directly to the output buffer (no width/precision padding).
_EMG_ROW_FORMAT = ",".join(["%f"] * len(EMG_CSV_COLUMNS)) + "\n"
_EMG_BLOCK_FORMAT = _EMG_ROW_FORMAT * _CSV_BLOCK_ROWS

VALID_COLLECTION_MODES = {"continuous", "discrete", "emg_only"}
FORBIDDEN_VIDEO_EXTENSIONS = {".avi", ".mp4", ".mkv", ".mov", ".rawframes"}


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _fsync_file_safely(file_obj: TextIO | BinaryIO) -> None:
    try:
        file_obj.flush()
        os.fsync(file_obj.fileno())
    except OSError:
        pass


def _fsync_path_safely(path: Path) -> None:
    if not path.exists():
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def compute_file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> tuple[int, str]:
    """Compute `(size_bytes, sha256_hex)` of a file with O(1) memory."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    total_bytes = 0
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            hasher.update(chunk)
    return total_bytes, hasher.hexdigest()


def _csv_escape(value: str) -> str:
    if any(ch in value for ch in (",", '"', "\n", "\r")):
        return '"' + value.replace('"', '""') + '"'
    return value


def _format_event_row(start_s: float, end_s: float, name: str, kind: str) -> str:
    return (
        f"{float(start_s):.6f},"
        f"{float(end_s):.6f},"
        f"{_csv_escape(name)},"
        f"{_csv_escape(kind)}"
    )


@dataclass(slots=True)
class BundleFileDescriptor:
    """Per-file stream descriptor inside `manifest.json` (`files[]`)."""

    stream: str
    path: str
    schema_version: str = BUNDLE_SCHEMA_VERSION
    sample_rate_hz: int | None = None
    channel_layout: str | None = None
    signal_stage: str | None = None
    rate_hint_fps: int | None = None
    coord_frame: str | None = None
    units: str | None = None
    voltage_scale_to_v: float | None = None
    landmark_layout: str | None = None
    n_landmarks: int | None = None
    handedness: str | None = None
    handedness_score: float | None = None
    has_confidence: bool | None = None
    kinds: list[str] | None = None
    columns: list[str] | None = None
    encoding: str | None = None
    status_bitmask_version: str | None = None
    decoded_samples: int | None = None
    rows: int | None = None
    size_bytes: int | None = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        payload = {k: v for k, v in raw.items() if v is not None}
        if self.stream in ("emg", "emg_raw") and self.units is not None:
            payload["voltage_scale_to_v"] = self.voltage_scale_to_v
        return payload


@dataclass(slots=True)
class BundleManifest:
    """Authoritative `manifest.json` contract for `emg_session_bundle_v1` (schema 1.2)."""

    schema: str = BUNDLE_SCHEMA
    schema_version: str = BUNDLE_SCHEMA_VERSION
    file_format: str = BUNDLE_FILE_FORMAT
    source: str = DEFAULT_SOURCE
    producer: str = DEFAULT_PRODUCER
    created_utc: str = field(default_factory=_utc_now_iso)
    session_id: str = "default"
    subject_id: str | None = None
    hand_side: str = "right"
    mode: str = "continuous"
    task: str = "free"
    time_base: str = DEFAULT_TIME_BASE
    sync_offset_ms: float = 0.0
    sample_rate_hz: int = 1000
    rate_hint_fps: float | int | None = 30
    files: list[BundleFileDescriptor] = field(default_factory=list)
    hardware_sample_rate_hz: int | None = None
    time_grid_semantics: str | None = None
    resampling: dict[str, Any] | None = None
    reorder_window_seconds: float | None = None
    reorder_mode: str | None = None
    wire_protocol: str | None = None
    effective_tick_unit: str | None = None
    emg_source_kind: str = "mock"
    vision_source_kind: str = "synthetic"
    is_simulated_session: bool = True
    tail_integrity: str = "verified"
    upload_eligibility: str = "local_only_simulated"
    recording_duration_sec: float = 0.0
    processing_snapshot: dict[str, Any] | None = None
    raw_slot_segments: list[dict[str, Any]] = field(default_factory=list)
    notes: str | None = None
    experiment_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "file_format": self.file_format,
            "source": self.source,
            "producer": self.producer,
            "created_utc": self.created_utc,
            "session_id": self.session_id,
            "hand_side": self.hand_side,
            "mode": self.mode,
            "task": self.task,
            "time_base": self.time_base,
            "sync_offset_ms": self.sync_offset_ms,
            "sample_rate_hz": self.sample_rate_hz,
            "rate_hint_fps": self.rate_hint_fps,
            "emg_source_kind": self.emg_source_kind,
            "vision_source_kind": self.vision_source_kind,
            "is_simulated_session": self.is_simulated_session,
            "tail_integrity": self.tail_integrity,
            "upload_eligibility": self.upload_eligibility,
            "recording_duration_sec": self.recording_duration_sec,
            "raw_slot_segments": list(self.raw_slot_segments),
            "files": [fd.to_dict() for fd in self.files],
        }
        if self.processing_snapshot is not None:
            payload["processing_snapshot"] = self.processing_snapshot
        if self.hardware_sample_rate_hz is not None:
            payload.update(
                hardware_sample_rate_hz=self.hardware_sample_rate_hz,
                time_grid_semantics=self.time_grid_semantics,
                resampling=self.resampling,
            )
        if self.reorder_window_seconds is not None:
            payload.update(
                reorder_window_seconds=self.reorder_window_seconds,
                reorder_mode=self.reorder_mode,
            )
        if self.wire_protocol is not None:
            payload.update(
                wire_protocol=self.wire_protocol,
                effective_tick_unit=self.effective_tick_unit,
            )
        if self.subject_id is not None:
            payload["subject_id"] = self.subject_id
        if self.notes is not None:
            payload["notes"] = self.notes
        if self.experiment_name is not None:
            payload["experiment_name"] = self.experiment_name
        return payload


@dataclass(slots=True)
class QualityReport:
    """Diagnostic sidecar `quality.json` (schema 1.2) capturing EMG/vision telemetry & audit."""

    schema: str = QUALITY_SCHEMA
    schema_version: str = QUALITY_SCHEMA_VERSION
    session_id: str = "default"
    mode: str = "continuous"
    created_utc: str = field(default_factory=_utc_now_iso)
    source_kind: str = "mock"
    emg_source_kind: str = "mock"
    vision_source_kind: str = "synthetic"
    is_mock_emg: bool = True
    is_simulated_session: bool = True
    vision_status: str = "active"
    tail_integrity: str = "verified"
    upload_eligibility: str = "local_only_simulated"
    recording_duration_sec: float = 0.0
    device_id: str = "mock:00"
    sample_rate_hz: int = 1000
    rate_hint_fps: float | int | None = 30
    emg_rows_written: int = 0
    emg_raw_rows_written: int = 0
    emg_batches_written: int = 0
    emg_slot_gap_count: int = 0
    emg_slot_gap_total_slots: int = 0
    disconnect_count: int = 0
    adc_rail_hit_samples: int = 0
    all_channel_rail_runs: int = 0
    single_channel_rail_runs: int = 0
    scan_timing_anomaly_samples: int = 0
    slot_value_conflicts: int = 0
    stable_usable_seconds: float = 0.0
    max_contiguous_stable_seconds: float = 0.0
    stable_200ms_windows: int = 0
    raw_supported_usable_seconds: float = 0.0
    max_contiguous_raw_supported_seconds: float = 0.0
    raw_supported_200ms_windows: int = 0
    rejected_by_raw_slot_seconds: float = 0.0
    alignment_confidence: str = "not_applicable"
    hand_landmark_rows_written: int = 0
    vision_frames_received: int = 0
    vision_no_hand_frames_skipped: int = 0
    discrete_events_written: int = 0
    discrete_events_received: int = 0
    discrete_status_counts: dict[str, int] = field(default_factory=dict)
    discrete_event_closure: dict[str, Any] | None = None
    vision_quality_counts: dict[str, int] = field(default_factory=dict)
    time_anchor_count: int = 0
    offline_backfill_applied: bool = False
    resampling_quality: dict[str, Any] = field(default_factory=dict)
    reorder_quality: dict[str, Any] = field(default_factory=dict)
    wire_protocol: str | None = None
    effective_tick_unit: str | None = None
    packet_seq_quality: dict[str, Any] = field(default_factory=dict)
    emg_quality_metrics: dict[str, Any] = field(default_factory=dict)
    filter_epochs: list[dict[str, Any]] = field(default_factory=list)
    vision_diagnostics: dict[str, Any] = field(default_factory=dict)
    queue_accounting: dict[str, dict[str, Any]] = field(default_factory=dict)
    video_recording: dict[str, Any] | None = None
    offline_backfill: dict[str, Any] | None = None
    emg_timestamp_mapping: str = "device_seconds_plus_epoch_offset_from_host_gap"
    emg_timing_file: str = EMG_TIMING_FILENAME
    emg_slot_gaps_file: str = EMG_SLOT_GAPS_FILENAME
    cross_stream_alignment: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BundleFinalizeSummary:
    """Immutable summary returned after atomic `.partial` -> `.zip` bundle finalization."""

    session_id: str
    mode: str
    zip_path: str
    zip_size_bytes: int
    zip_sha256: str
    emg_rows: int
    emg_raw_rows: int
    hand_landmark_rows: int
    event_rows: int
    sample_rate_hz: int
    rate_hint_fps: int
    hand_side: str
    source_kind: str
    offline_backfill_applied: bool
    partial_dir_cleaned: bool
    finalize_elapsed_ms: float
    manifest: dict[str, Any]
    quality: dict[str, Any]
    file_mtime_ns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SessionBundleWriter:
    """Constant-memory streaming writer for dual-EMG + vision/discrete events into `.partial/`.

    During active collection:
    - Streams filtered EMG rows to `<session_id>.partial/emg.csv` and 100% unfiltered raw µV rows
      to `<session_id>.partial/emg_raw.csv` (DEC-011) via bounded batch buffers (`buffer_rows`);
    - Records `(t_host_mono_ns, t_device_s)` time anchors into `EmgTimeAnchorBuffer`;
    - In `continuous` mode, stages tracked `HandLandmarkFrame` coordinates as float64
      for final EMG time alignment (skipping no-hand frames);
    - In `discrete` mode, aligns `DiscreteGestureEvent` `(onset_host_mono_ns, offset_host_mono_ns)`
      intervals to the EMG time axis and streams 4 columns to `events.csv`.

    On `finalize()`:
    - Uses complete disk-backed EMG anchors to finalize vision/event CSVs and timing sidecars;
    - Flushes the staging CSV files;
    - Writes `quality.json` and real-configuration `manifest.json`;
    - Packages a flat-root ZIP (`<zip_name>.zip.partial`) containing no nested directory and no
      raw video files;
    - Fsyncs, computes whole-bundle SHA-256, atomically replaces `<zip_name>.zip`, and removes
      `<session_id>.partial/`.
    """

    def __init__(
        self,
        *,
        data_root_dir: str | Path,
        session_id: str,
        mode: str = "continuous",
        sample_rate_hz: int | None = None,
        emg_config: EmgConfig | None = None,
        rate_hint_fps: int = 30,
        producer: str = DEFAULT_PRODUCER,
        source: str = DEFAULT_SOURCE,
        subject_id: str | None = None,
        default_hand_side: str = "right",
        infer_hand_side: bool = True,
        task: str | None = None,
        notes: str | None = None,
        zip_filename: str | None = None,
        buffer_rows: int = 2000,
        vision_buffer_rows: int = 256,
        flush_interval_s: float = 0.5,
        time_aligner: EmgTimeAnchorBuffer | None = None,
        align_vision_to_emg: bool = True,
        zip_compresslevel: int = 1,
        vision_source_kind: str | None = None,
        free_bytes_provider: Callable[[Path], int] | None = None,
    ) -> None:
        clean_session_id = str(session_id).strip()
        if not clean_session_id:
            raise ValueError("session_id must not be empty")
        clean_mode = str(mode).strip().lower()
        if clean_mode not in VALID_COLLECTION_MODES:
            raise ValueError(
                f"Invalid mode={mode!r}; expected one of {sorted(VALID_COLLECTION_MODES)}"
            )
        if emg_config is not None:
            emg_config.validate()
            if sample_rate_hz is not None and sample_rate_hz != emg_config.sample_rate_hz:
                raise ValueError("Writer hardware rate disagrees with EMG configuration")
            sample_rate_hz = emg_config.sample_rate_hz
        if sample_rate_hz is None:
            sample_rate_hz = 2000
        if sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be > 0, got {sample_rate_hz}")
        if clean_mode != "emg_only" and (rate_hint_fps is None or rate_hint_fps <= 0):
            raise ValueError(f"rate_hint_fps must be > 0, got {rate_hint_fps}")
        if buffer_rows < 1:
            raise ValueError(f"buffer_rows must be >= 1, got {buffer_rows}")
        if vision_buffer_rows < 1:
            raise ValueError(f"vision_buffer_rows must be >= 1, got {vision_buffer_rows}")
        if flush_interval_s <= 0.0:
            raise ValueError(f"flush_interval_s must be > 0, got {flush_interval_s}")

        self._data_root_dir = Path(data_root_dir)
        self._session_id = clean_session_id
        self._mode = clean_mode
        self._raw_sample_rate_hz = int(sample_rate_hz)
        self._resampler_config = (
            emg_config.resampler if emg_config else
            EmgResamplerConfig(enabled=False, target_sample_rate_hz=sample_rate_hz)
        )
        self._sample_rate_hz = emg_config.effective_sample_rate_hz if emg_config else sample_rate_hz
        self._reorder_config = replace(emg_config) if emg_config is not None else None
        self._wire_protocol: str | None = None
        self._effective_tick_unit: str | None = None
        self._explicit_config = emg_config is not None
        self._rate_window_seconds = emg_config.rate_window_seconds if emg_config else 0.5
        self._frequency_filter_enabled = False
        self._configured_filter_enabled = False
        if emg_config is not None:
            notch = emg_config.notch_strategy or ("comb" if emg_config.enable_notch else "none")
            rectify = emg_config.rectify_mode or (
                "full_wave" if emg_config.enable_rectify else "none"
            )
            self._frequency_filter_enabled = emg_config.enable_bandpass or notch != "none"
            self._configured_filter_enabled = (
                self._frequency_filter_enabled or rectify != "none" or emg_config.enable_normalize
            )
        self._emg_config_snapshot = replace(emg_config) if emg_config is not None else None
        self._observed_output_unit: str | None = None
        self._observed_voltage_scale_to_v: float | None = None
        self._configured_normalized = bool(emg_config is not None and emg_config.enable_normalize)
        self._vision_source_kind: str | None = (
            "disabled"
            if clean_mode == "emg_only"
            else (str(vision_source_kind).strip().lower() if vision_source_kind else None)
        )
        self._free_bytes_provider = free_bytes_provider
        self._legacy_emg = False
        self._standardized_emg = False
        self._has_filtered = False
        self._has_unfiltered = False
        self._rate_hint_fps = 0 if rate_hint_fps is None else int(rate_hint_fps)
        self._producer = str(producer).strip() or DEFAULT_PRODUCER
        self._source = str(source).strip() or DEFAULT_SOURCE
        self._subject_id = subject_id
        self._default_hand_side = (
            "unknown"
            if clean_mode == "emg_only"
            else (str(default_hand_side).strip().lower() or "right")
        )
        self._infer_hand_side = False if clean_mode == "emg_only" else infer_hand_side
        self._task = (
            str(task).strip()
            if task is not None and str(task).strip()
            else (
                "discrete_gestures"
                if clean_mode == "discrete"
                else ("emg_only" if clean_mode == "emg_only" else "free")
            )
        )
        self._notes = notes
        self._buffer_rows = int(buffer_rows)
        self._vision_buffer_rows = int(vision_buffer_rows)
        self._flush_interval_s = float(flush_interval_s)
        self._align_vision_to_emg = bool(align_vision_to_emg)
        self._zip_compresslevel = int(zip_compresslevel)
        self._created_utc = _utc_now_iso()

        self._time_aligner: EmgTimeAnchorBuffer = (
            time_aligner if time_aligner is not None else EmgTimeAnchorBuffer(max_anchors=65536)
        )

        resolved_zip_name = (
            str(zip_filename).strip()
            if zip_filename is not None and str(zip_filename).strip()
            else f"{self._session_id}.zip"
        )
        if not resolved_zip_name.endswith(".zip"):
            resolved_zip_name = f"{resolved_zip_name}.zip"

        self._partial_dir = self._data_root_dir / f"{self._session_id}.partial"
        self._temp_zip_path = self._data_root_dir / f"{resolved_zip_name}.partial"
        self._final_zip_path = self._data_root_dir / resolved_zip_name

        self._emg_filtered_fh: TextIO | None = None
        self._emg_raw_fh: TextIO | None = None
        self._emg_timing_fh: TextIO | None = None
        self._status_fh: TextIO | None = None
        self._intervals_fh: TextIO | None = None
        self._slot_gaps_fh: TextIO | None = None
        self._rle: RleStatusWriter | None = None
        self._raw_interval_count = 0
        self._raw_interval_bytes = 0
        self._slot_gap_count = 0
        self._slot_gap_total_slots = 0
        self._recorded_slot_gaps: list[tuple[int, int, int, int, float, float]] = []
        self._raw_slot_segments: list[dict[str, Any]] = []
        self._dropout_count = 0
        self._epoch_break_count = 0
        self._events_fh: TextIO | None = None
        self._motion_fh: TextIO | None = None
        self._motion_rows = 0
        self._alignment: FinalAlignmentSpool | None = None
        self._final_alignment_quality: dict[str, Any] = {}

        self._raw_rows = np.empty((self._buffer_rows, len(EMG_CSV_COLUMNS)), dtype=np.float64)
        self._filtered_rows = np.empty_like(self._raw_rows)
        self._status_rows = np.empty(self._buffer_rows, dtype=np.uint8)
        self._epoch_runs: list[tuple[int, int]] = []
        self._pending_intervals: list[RawQualityInterval] = []
        self._pending_slot_gaps: list[SlotGapInterval] = []
        self._pending_emg_rows = 0
        self._pending_raw_rows = 0
        self._pending_timing_blocks: list[str] = []
        self._emg_write_incomplete = False

        self._pending_hand_rows: list[StagedFrame] = []
        self._pending_event_rows: list[str] = []

        self._emg_rows_written = 0
        self._emg_raw_rows_written = 0
        self._emg_batches_written = 0
        self._hand_rows_written = 0
        self._vision_frames_received = 0
        self._vision_no_hand_frames_skipped = 0
        self._event_rows_written = 0
        self._events_received = 0

        self._source_kind = emg_config.source_kind if emg_config else "mock"
        self._device_id = (emg_config.target_device_id if emg_config else None) or (
            "mock:00" if self._source_kind == "mock" else "unknown"
        )
        self._last_raw_epoch: int | None = None
        self._nonuniform_arrivals = False
        self._first_emg_ts: float | None = None
        self._last_emg_ts: float | None = None
        self._first_emg_host_ns: int | None = None
        self._last_emg_host_ns: int | None = None

        self._handedness_counts: dict[str, int] = {}
        self._handedness_score_sum: float = 0.0
        self._handedness_score_count: int = 0
        self._vision_quality_counts: dict[str, int] = {}
        self._discrete_status_counts: dict[str, int] = {}

        self._offline_backfill_applied = False
        self._started = False
        self._finalized = False
        self._last_summary: BundleFinalizeSummary | None = None
        self._last_flush_mono = time.monotonic()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def partial_dir(self) -> Path:
        return self._partial_dir

    @property
    def final_zip_path(self) -> Path:
        return self._final_zip_path

    @property
    def time_aligner(self) -> EmgTimeAnchorBuffer:
        return self._time_aligner

    @property
    def is_started(self) -> bool:
        return self._started

    @property
    def is_finalized(self) -> bool:
        return self._finalized

    @property
    def emg_rows_written(self) -> int:
        return self._emg_rows_written + self._pending_emg_rows

    @property
    def emg_raw_rows_written(self) -> int:
        return self._emg_raw_rows_written + self._pending_raw_rows

    @property
    def hand_landmark_rows_written(self) -> int:
        return self._hand_rows_written + len(self._pending_hand_rows)

    @property
    def event_rows_written(self) -> int:
        return self._event_rows_written + len(self._pending_event_rows)

    @property
    def events_received(self) -> int:
        return self._events_received

    @property
    def slot_gap_count(self) -> int:
        return self._slot_gap_count + len(self._pending_slot_gaps)

    def start(self) -> None:
        """Create `<session_id>.partial/` directory and open CSV streams with headers."""
        if self._started:
            return
        if self._finalized:
            raise RuntimeError("Cannot restart a finalized SessionBundleWriter")

        self._data_root_dir.mkdir(parents=True, exist_ok=True)
        if self._partial_dir.exists():
            shutil.rmtree(self._partial_dir, ignore_errors=True)
        self._partial_dir.mkdir(parents=True, exist_ok=True)

        emg_header = ",".join(EMG_CSV_COLUMNS) + "\n"
        self._emg_filtered_fh = (self._partial_dir / PRIMARY_FILTERED_EMG_FILENAME).open(
            "w", encoding="utf-8", buffering=_CSV_BUFFER_BYTES,
        )
        self._emg_filtered_fh.write(emg_header)

        self._emg_raw_fh = (self._partial_dir / SIDECAR_RAW_EMG_FILENAME).open(
            "w", encoding="utf-8", buffering=_CSV_BUFFER_BYTES,
        )
        self._emg_raw_fh.write(emg_header)
        self._emg_timing_fh = (self._partial_dir / EMG_TIMING_FILENAME).open(
            "w", encoding="utf-8", buffering=_CSV_BUFFER_BYTES,
        )
        self._emg_timing_fh.write(",".join(EMG_TIMING_COLUMNS) + "\n")
        self._status_fh = (self._partial_dir / EMG_STATUS_FILENAME).open(
            "w", encoding="utf-8", newline="", buffering=_CSV_BUFFER_BYTES,
        )
        self._rle = RleStatusWriter(self._status_fh)
        self._intervals_fh = (self._partial_dir / EMG_INTERVALS_FILENAME).open(
            "w", encoding="utf-8", newline="", buffering=_CSV_BUFFER_BYTES,
        )
        self._intervals_fh.write(",".join(QUALITY_INTERVAL_COLUMNS) + "\n")
        self._raw_interval_bytes = self._intervals_fh.tell()
        self._slot_gaps_fh = (self._partial_dir / EMG_SLOT_GAPS_FILENAME).open(
            "w", encoding="utf-8", newline="", buffering=32768,
        )
        self._slot_gaps_fh.write(",".join(EMG_SLOT_GAP_COLUMNS) + "\n")

        if self._mode == "discrete":
            event_header = ",".join(EVENT_CSV_COLUMNS) + "\n"
            self._events_fh = (self._partial_dir / EVENTS_FILENAME).open(
                "w", encoding="utf-8", buffering=32768
            )
            self._events_fh.write(event_header)
            self._motion_fh = (self._partial_dir / "motion_diagnostics.jsonl").open(
                "w", encoding="utf-8", buffering=65536,
            )

        if self._mode != "emg_only":
            self._alignment = FinalAlignmentSpool(self._partial_dir, mode=self._mode)
            self._alignment.anchors(
                (anchor.t_host_mono_ns, anchor.emg_timestamp_s, None)
                for anchor in self._time_aligner.snapshot_anchors()
            )
        else:
            self._alignment = None
        self._last_flush_mono = time.monotonic()
        self._started = True

    def _ensure_started(self) -> None:
        if self._finalized:
            raise RuntimeError("SessionBundleWriter is already finalized")
        if not self._started:
            self.start()

    def write_emg_batch(self, batch: EmgBatch | EmgRecordedPacket) -> int:
        """Stage raw arrivals and standardized output on their respective timelines.

        A legacy EmgBatch supplies both streams at the hardware rate. The return
        value counts raw arrivals, including zero for a standardized-only tail.
        """
        self._ensure_started()
        if self._emg_write_incomplete:
            raise OSError("An incomplete EMG write requires session recovery")

        status = times = values = None
        epoch = 0
        intervals: tuple[RawQualityInterval, ...] = ()
        slot_gaps: tuple[SlotGapInterval, ...] = ()
        clock_probes: tuple[Any, ...] = ()
        has_filter = False
        if isinstance(batch, EmgRecordedPacket):
            if self._legacy_emg:
                raise ValueError("Cannot mix legacy and standardized EMG in one session")
            raw, standard = batch.raw_batch, batch.standardized_batch
            intervals = batch.raw_quality_intervals
            slot_gaps = batch.slot_gap_intervals
            clock_probes = batch.clock_probes
            for event in intervals:
                if (not isinstance(event, RawQualityInterval)
                        or event.interval_type not in RAW_QUALITY_INTERVAL_TYPES
                        or event.clock_epoch < 0 or not math.isfinite(event.start_s)
                        or not math.isfinite(event.end_s) or event.end_s < event.start_s):
                    raise ValueError("Invalid raw EMG quality interval")
            for gap in slot_gaps:
                if (not isinstance(gap, SlotGapInterval)
                        or gap.clock_epoch < 0 or gap.stream_id < 0
                        or gap.start_slot < 0 or gap.end_slot <= gap.start_slot
                        or not math.isfinite(gap.start_s) or not math.isfinite(gap.end_s)
                        or gap.end_s < gap.start_s):
                    raise ValueError("Invalid EMG slot gap interval")
            if standard is not None:
                times = standard.t_stream_s
                has_filter = standard.filtered_uv is not None
                values = standard.filtered_uv if has_filter else standard.resampled_uv
                status, epoch = standard.sample_status, standard.clock_epoch_id
                self._observed_output_unit = standard.output_unit
                self._observed_voltage_scale_to_v = standard.voltage_scale_to_v
                if (not isinstance(times, np.ndarray) or times.ndim != 1
                        or not isinstance(values, np.ndarray)
                        or values.shape != (len(times), EMG_CHANNEL_COUNT)
                        or not isinstance(status, np.ndarray) or status.shape != times.shape
                        or status.dtype != np.uint8
                        or (status.size and status.max() >= BIT_RESERVED)
                        or not isinstance(epoch, (int, np.integer)) or epoch < 0
                        or standard.seq_start != self.emg_rows_written):
                    raise ValueError("Invalid standardized EMG sequence, waveform or sample status")
                if standard.sample_rate_hz <= 0 or (
                    (self._explicit_config or self._standardized_emg)
                    and standard.sample_rate_hz != self._sample_rate_hz
                ):
                    raise ValueError("Standardized EMG rate disagrees with session configuration")
                if not self._explicit_config and not self._standardized_emg:
                    self._sample_rate_hz = standard.sample_rate_hz
                    self._resampler_config = replace(
                        self._resampler_config,
                        enabled=self._sample_rate_hz != self._raw_sample_rate_hz,
                        target_sample_rate_hz=self._sample_rate_hz,
                    )
                self._standardized_emg = True
        else:
            if self._standardized_emg:
                raise ValueError("Cannot mix standardized and legacy EMG in one session")
            raw = batch
            times = batch.t_stream_s
            values = batch.filtered_uv if batch.filtered_uv is not None else batch.raw_uv
            has_filter = batch.filtered_uv is not None
            epoch = batch.clock_epoch_id
            if not self._legacy_emg:
                self._sample_rate_hz = self._raw_sample_rate_hz
                self._resampler_config = replace(self._resampler_config, enabled=False)
                self._legacy_emg = True

        try:
            if clock_probes and self._mode != "emg_only" and self._alignment is not None:
                self._alignment.clock_probes(clock_probes)
            if times is not None and len(times):
                self._has_filtered |= has_filter
                self._has_unfiltered |= not has_filter
            if raw is not None and raw.sample_count:
                self._record_raw_anchors(raw)
            self._buffer_emg_rows(raw, times, values, status, epoch)
            # Attach physical events & slot gaps only after accepting the corresponding packet.
            for event in intervals:
                self._pending_intervals.append(event)
                if event.interval_type == "disconnect_gap" and self._raw_slot_segments:
                    for seg in reversed(self._raw_slot_segments):
                        if seg["clock_epoch"] == int(event.clock_epoch):
                            seg["tail_verified"] = False
                            break
            for gap in slot_gaps:
                self._pending_slot_gaps.append(gap)
                if _normalize_slot_gap_reason(gap.reason) == "disconnect_unknown" and (
                    self._raw_slot_segments
                ):
                    for seg in reversed(self._raw_slot_segments):
                        if seg["clock_epoch"] == int(gap.clock_epoch):
                            seg["tail_verified"] = False
                            break
            if (
                len(self._pending_intervals) >= self._buffer_rows
                or len(self._pending_slot_gaps) >= self._buffer_rows
            ):
                self._flush_emg_buffers()
            self.maybe_flush()
        except OSError:
            # A failed ingest may have committed a prefix of either input.
            self._emg_write_incomplete = True
            raise
        return raw.sample_count if raw is not None else 0

    def record_clock_probe(self, probe: Any) -> None:
        """Record a V5 CLOCK_PROBE observation for single-segment joint alignment."""
        self._ensure_started()
        if self._mode == "emg_only" or self._alignment is None:
            return
        self._alignment.clock_probe(probe)

    def record_clock_probes(self, probes: Iterable[Any]) -> None:
        """Record multiple V5 CLOCK_PROBE observations (bypassed in emg_only)."""
        self._ensure_started()
        if self._mode == "emg_only" or self._alignment is None:
            return
        self._alignment.clock_probes(probes)

    def _record_raw_anchors(self, batch: EmgBatch) -> None:
        n = batch.sample_count
        if (self._last_raw_epoch == batch.clock_epoch_id
                and self._effective_tick_unit is not None
                and (self._wire_protocol, self._effective_tick_unit)
                != (batch.wire_protocol, batch.tick_unit)):
            raise ValueError("EMG protocol or tick unit changed within a captured epoch")
        self._wire_protocol = batch.wire_protocol
        self._effective_tick_unit = batch.tick_unit
        self._source_kind = batch.source_kind
        self._device_id = batch.device_id
        self._emg_batches_written += 1

        t_dev = batch.t_stream_s
        t_host = batch.t_host_mono_ns
        if not self._resampler_config.enabled and not self._nonuniform_arrivals:
            period = 1.0 / self._raw_sample_rate_hz
            tolerance = min(0.25 * period, 0.0002) + 1e-10
            previous = self._last_emg_ts if self._last_raw_epoch == batch.clock_epoch_id else None
            for start in range(0, n, _CSV_BLOCK_ROWS):
                block = t_dev[start:start + _CSV_BLOCK_ROWS]
                dt = np.diff(block, prepend=block[0] - period if previous is None else previous)
                if np.any(np.abs(dt - period) > tolerance):
                    self._nonuniform_arrivals = True
                    break
                previous = block[-1]
        self._last_raw_epoch = batch.clock_epoch_id
        if self._first_emg_ts is None:
            self._first_emg_ts = float(t_dev[0])
            self._first_emg_host_ns = int(t_host[0])
        self._last_emg_ts = float(t_dev[-1])
        self._last_emg_host_ns = int(t_host[-1])

        # Maintain per-(clock_epoch, stream_id) raw hardware-slot span for 1.2 manifest & support
        seg_stream_id = int(batch.stream_id) if batch.stream_id is not None else 0
        seg_first_slot = (
            int(batch.slot_nums[0]) if batch.slot_nums is not None else int(batch.seq_start)
        )
        seg_last_slot = (
            int(batch.slot_nums[-1])
            if batch.slot_nums is not None
            else int(batch.seq_start + n - 1)
        )
        period_s = 1.0 / float(self._raw_sample_rate_hz)
        seg_start_s = float(t_dev[0])
        seg_end_s = float(t_dev[-1]) + period_s
        if (
            self._raw_slot_segments
            and self._raw_slot_segments[-1]["clock_epoch"] == int(batch.clock_epoch_id)
            and self._raw_slot_segments[-1]["stream_id"] == seg_stream_id
            and seg_first_slot >= self._raw_slot_segments[-1]["start_slot"]
        ):
            cur_seg = self._raw_slot_segments[-1]
            cur_seg["end_slot"] = max(cur_seg["end_slot"], seg_last_slot + 1)
            cur_seg["end_s"] = max(cur_seg["end_s"], seg_end_s)
        else:
            self._raw_slot_segments.append(
                {
                    "clock_epoch": int(batch.clock_epoch_id),
                    "stream_id": seg_stream_id,
                    "hardware_sample_rate_hz": int(self._raw_sample_rate_hz),
                    "start_slot": seg_first_slot,
                    "end_slot": seg_last_slot + 1,
                    "start_s": seg_start_s,
                    "end_s": seg_end_s,
                    "tail_verified": True,
                }
            )

        if self._mode == "emg_only" or self._alignment is None:
            return

        # Backfilled rows retain their true receive time in emg_timing.csv, but
        # only fresh frontier rows may anchor vision/event clock conversion.
        eligible = (np.arange(n) if batch.anchor_eligible is None
                    else np.flatnonzero(batch.anchor_eligible))
        if not eligible.size:
            return
        hosts = t_host[eligible]
        # 1.2.1 (06 §2.1): use the LAST sample in each shared-host FAD3 packet to remove
        # variable-length packetization latency.
        last_positions = chain(
            (idx - 1 for idx in self._anchor_changes(hosts)),
            (len(hosts) - 1,),
        )
        has_us_ticks = batch.tick_unit == "us" and batch.tick_raw is not None
        self._alignment.anchors(
            (
                int(t_host[i]),
                float(t_dev[i]),
                batch.seq_start + int(i),
                int(batch.tick_raw[i]) if has_us_ticks else None,
            )
            for i in (int(eligible[j]) for j in last_positions)
        )
        first, last = int(eligible[0]), int(eligible[-1])
        self._time_aligner.record_anchor(int(t_host[first]), float(t_dev[first]))
        if t_host[last] != t_host[first]:
            self._time_aligner.record_anchor(int(t_host[last]), float(t_dev[last]))

    @staticmethod
    def _anchor_changes(hosts: np.ndarray) -> Iterable[int]:
        for start in range(1, len(hosts), _CSV_BLOCK_ROWS):
            end = min(start + _CSV_BLOCK_ROWS, len(hosts))
            offsets = np.flatnonzero(hosts[start:end] != hosts[start - 1:end - 1])
            yield from (start + offset for offset in offsets.tolist())

    def _buffer_emg_rows(
        self,
        raw: EmgBatch | None,
        times: np.ndarray | None,
        values: np.ndarray | None,
        status: np.ndarray | None,
        epoch: int,
    ) -> None:
        raw_total = raw.sample_count if raw is not None else 0
        output_total = len(times) if times is not None else 0
        raw_pos = output_pos = 0
        while raw_pos < raw_total or output_pos < output_total:
            if raw_pos < raw_total:
                assert raw is not None
                start = self._pending_raw_rows
                count = min(raw_total - raw_pos, self._buffer_rows - start)
                src = slice(raw_pos, raw_pos + count)
                self._raw_rows[start:start + count, 0] = raw.t_stream_s[src]
                self._raw_rows[start:start + count, 1:] = raw.raw_uv[src]
                self._stage_emg_timing(raw, raw_pos, raw_pos + count)
                self._pending_raw_rows += count
                raw_pos += count
            if output_pos < output_total:
                assert times is not None and values is not None
                start = self._pending_emg_rows
                count = min(output_total - output_pos, self._buffer_rows - start)
                src = slice(output_pos, output_pos + count)
                self._filtered_rows[start:start + count, 0] = times[src]
                self._filtered_rows[start:start + count, 1:] = values[src]
                self._status_rows[start:start + count] = status[src] if status is not None else 0
                # Preserve the full integer epoch identifier from legacy timing metadata.
                if self._epoch_runs and self._epoch_runs[-1][1] == epoch:
                    self._epoch_runs[-1] = (start + count, epoch)
                else:
                    self._epoch_runs.append((start + count, epoch))
                self._pending_emg_rows += count
                output_pos += count
            if max(self._pending_raw_rows, self._pending_emg_rows) == self._buffer_rows:
                self._flush_emg_buffers()
                if self._alignment is not None:
                    self._alignment.flush()

    def _stage_emg_timing(self, batch: EmgBatch, start: int, end: int) -> None:
        # Epoch is constant within a batch; keep seq, slot, host_mono_ns, device_us, and
        # sample_flags as exact integers throughout serialization (08 §1.1).
        epoch = str(batch.clock_epoch_id).replace("%", "%%")
        row_format = f"%d,%d,%d,{epoch},%d,%.9f,%d\n"
        slots_arr = batch.slot_nums
        flags_arr = batch.frame_flags
        for first in range(start, end, _CSV_BLOCK_ROWS):
            last = min(first + _CSV_BLOCK_ROWS, end)
            slots = (
                slots_arr[first:last].tolist()
                if slots_arr is not None
                else range(batch.seq_start + first, batch.seq_start + last)
            )
            flags = (
                flags_arr[first:last].tolist()
                if flags_arr is not None
                else (0,) * (last - first)
            )
            values = zip(
                range(batch.seq_start + first, batch.seq_start + last),
                slots,
                batch.t_host_mono_ns[first:last].tolist(),
                batch.tick_raw[first:last].tolist(),
                batch.t_stream_s[first:last].tolist(),
                flags,
                strict=True,
            )
            block_format = row_format * (last - first)
            self._pending_timing_blocks.append(block_format % tuple(chain.from_iterable(values)))

    def _record_landmark_stats(self, frame: HandLandmarkFrame) -> None:
        q_state = frame.quality.state.value
        self._vision_quality_counts[q_state] = self._vision_quality_counts.get(q_state, 0) + 1
        if frame.handedness:
            side = frame.handedness.strip().lower()
            if side in ("left", "right"):
                self._handedness_counts[side] = self._handedness_counts.get(side, 0) + 1
        if frame.handedness_score is not None:
            self._handedness_score_sum += float(frame.handedness_score)
            self._handedness_score_count += 1

    def resolve_vision_timestamp_s(
        self, t_host_mono_ns: int, fallback_timestamp_s: float, *, align_to_emg: bool | None = None,
    ) -> float:
        """Align a vision host monotonic timestamp (ns) to EMG seconds when anchors exist."""
        align = self._align_vision_to_emg if align_to_emg is None else align_to_emg
        if (
            align
            and self._time_aligner.anchor_count > 0
            and int(t_host_mono_ns) > 0
        ):
            return self._time_aligner.map_host_ns_to_emg_s(int(t_host_mono_ns))
        return float(fallback_timestamp_s)

    def write_hand_landmark_frame(self, frame: HandLandmarkFrame) -> bool:
        """Stage a tracked `HandLandmarkFrame` for the continuous bundle."""
        self._ensure_started()
        self._vision_frames_received += 1
        self._record_landmark_stats(frame)
        if frame.motion_diagnostics is not None:
            if self._motion_fh is None:
                self._motion_fh = (self._partial_dir / "motion_diagnostics.jsonl").open(
                    "w", encoding="utf-8", buffering=65536,
                )
            self._motion_fh.write(json.dumps({
                "seq": frame.seq_num, "host_mono_ns": frame.t_host_mono_ns,
                **frame.motion_diagnostics,
            }, ensure_ascii=False) + "\n")
            self._motion_rows += 1

        if not frame.should_write_csv_row() or frame.world_landmarks_m is None:
            self._vision_no_hand_frames_skipped += 1
            return False

        if self._mode != "continuous" or self._alignment is None:
            return False

        self._stage_hand_frame(frame, align=self._align_vision_to_emg)
        self.maybe_flush()
        return True

    def _stage_hand_frame(self, frame: HandLandmarkFrame, *, align: bool) -> None:
        assert frame.world_landmarks_m is not None
        provisional = self.resolve_vision_timestamp_s(
            frame.t_host_mono_ns, frame.timestamp_s, align_to_emg=align,
        )
        self._pending_hand_rows.append(FinalAlignmentSpool.pack_frame(
            frame.t_host_mono_ns, frame.seq_num, float(frame.timestamp_s), provisional,
            frame.world_landmarks_m, align,
        ))
        if len(self._pending_hand_rows) >= self._vision_buffer_rows:
            self._flush_hand_buffer()

    def write_discrete_event(
        self,
        event: DiscreteGestureEvent,
        *,
        include_no_motion: bool = False,
    ) -> bool:
        """Buffer a `DiscreteGestureEvent` into `events.csv` (discrete mode)."""
        self._ensure_started()
        self._events_received += 1
        status_key = str(event.detection_status)
        self._discrete_status_counts[status_key] = (
            self._discrete_status_counts.get(status_key, 0) + 1
        )

        has_valid_host_interval = (
            event.onset_host_mono_ns is not None
            and event.offset_host_mono_ns is not None
            and int(event.offset_host_mono_ns) > int(event.onset_host_mono_ns)
        )
        eligible_for_csv = (
            event.should_write_csv_row(include_no_motion=include_no_motion)
            or (
                event.detection_status == DiscreteDetectionStatus.DETECTED.value
                and has_valid_host_interval
            )
        )
        if self._mode == "discrete":
            assert self._alignment is not None
            self._alignment.event(
                event.to_dict(),
                eligible_for_csv,
                self._align_vision_to_emg,
            )
        if not eligible_for_csv:
            return False
        if self._mode != "discrete" or self._events_fh is None:
            return False

        if (
            self._align_vision_to_emg
            and self._time_aligner.anchor_count > 0
            and event.onset_host_mono_ns is not None
            and event.offset_host_mono_ns is not None
        ):
            start_s, end_s = self._time_aligner.align_interval(
                int(event.onset_host_mono_ns),
                int(event.offset_host_mono_ns),
            )
        else:
            start_s = float(event.start)
            end_s = float(event.end)

        if not (math.isfinite(start_s) and math.isfinite(end_s) and end_s > start_s):
            return False

        row = _format_event_row(start_s, end_s, event.name, event.kind or DEFAULT_EVENT_KIND)
        self._pending_event_rows.append(row + "\n")
        self._flush_event_buffer()
        return True

    def replace_hand_landmarks(
        self,
        frames: Iterable[HandLandmarkFrame],
        *,
        align_to_emg: bool | None = None,
    ) -> int:
        """Replace `hand_landmarks.csv` with offline backfilled landmarks (S016/DEC-008)."""
        self._ensure_started()
        if self._mode != "continuous":
            raise RuntimeError("replace_hand_landmarks is only valid in continuous mode")

        assert self._alignment is not None
        self._alignment.clear_frames()
        self._pending_hand_rows.clear()

        self._hand_rows_written = 0
        self._vision_frames_received = 0
        self._vision_no_hand_frames_skipped = 0
        self._handedness_counts.clear()
        self._handedness_score_sum = 0.0
        self._handedness_score_count = 0
        self._vision_quality_counts.clear()

        use_align = self._align_vision_to_emg if align_to_emg is None else bool(align_to_emg)
        for frame in frames:
            self._vision_frames_received += 1
            self._record_landmark_stats(frame)
            if not frame.should_write_csv_row() or frame.world_landmarks_m is None:
                self._vision_no_hand_frames_skipped += 1
                continue
            self._stage_hand_frame(frame, align=use_align)

        self._flush_hand_buffer()
        self._offline_backfill_applied = True
        return self._hand_rows_written

    def _flush_emg_buffers(self) -> None:
        if self._emg_write_incomplete or not (
            self._pending_raw_rows
            or self._pending_emg_rows
            or self._pending_intervals
            or self._pending_slot_gaps
        ):
            return
        filtered, raw, timing = self._emg_filtered_fh, self._emg_raw_fh, self._emg_timing_fh
        assert filtered is not None and raw is not None and timing is not None
        status, intervals, slot_gaps_fh = self._status_fh, self._intervals_fh, self._slot_gaps_fh
        assert (
            status is not None
            and intervals is not None
            and slot_gaps_fh is not None
            and self._rle is not None
        )
        streams = (filtered, raw, timing, status, intervals, slot_gaps_fh)
        offsets = [stream.tell() for stream in streams]
        # The encoder stores only scalar counters and one open run. A shallow copy
        # keeps their pre-flush state and the same underlying CSV writer.
        rle_checkpoint = copy(self._rle)
        try:
            self._write_waveform_blocks(filtered, self._filtered_rows, self._pending_emg_rows)
            self._write_waveform_blocks(raw, self._raw_rows, self._pending_raw_rows)
            timing.write("".join(self._pending_timing_blocks))
            start = 0
            for stop, epoch in self._epoch_runs:
                self._rle.append(self._status_rows[start:stop], epoch)
                start = stop
            for event in self._pending_intervals:
                write_raw_interval(
                    intervals, event, resampling_enabled=self._resampler_config.enabled,
                )
            if self._pending_slot_gaps:
                gap_writer = csv.writer(slot_gaps_fh, lineterminator="\n")
                for gap in self._pending_slot_gaps:
                    norm_reason = _normalize_slot_gap_reason(gap.reason)
                    gap_writer.writerow(
                        (
                            int(gap.clock_epoch),
                            int(gap.stream_id),
                            int(gap.start_slot),
                            int(gap.end_slot),
                            int(gap.end_slot - gap.start_slot),
                            f"{float(gap.start_s):.9f}",
                            f"{float(gap.end_s):.9f}",
                            norm_reason,
                        )
                    )
            for stream in streams:
                stream.flush()
            interval_end = intervals.tell()
        except OSError as error:
            self._rle = rle_checkpoint
            for stream, offset in zip(streams, offsets, strict=True):
                try:
                    stream.seek(offset)
                    stream.truncate()
                except OSError as rollback_error:
                    self._emg_write_incomplete = True
                    error.add_note(f"Cannot restore EMG staging offset: {rollback_error}")
            raise

        self._raw_interval_bytes = interval_end
        self._raw_interval_count += len(self._pending_intervals)
        for event in self._pending_intervals:
            self._dropout_count += int(event.interval_type == "dropout_gap")
            self._epoch_break_count += int(event.interval_type == "epoch_break")
        for gap in self._pending_slot_gaps:
            self._slot_gap_count += 1
            self._slot_gap_total_slots += int(gap.end_slot - gap.start_slot)
            self._recorded_slot_gaps.append(
                (
                    int(gap.clock_epoch),
                    int(gap.stream_id),
                    int(gap.start_slot),
                    int(gap.end_slot),
                    float(gap.start_s),
                    float(gap.end_s),
                )
            )
        self._emg_rows_written += self._pending_emg_rows
        self._emg_raw_rows_written += self._pending_raw_rows
        self._discard_emg_buffers()
        self._last_flush_mono = time.monotonic()

    def _discard_emg_buffers(self) -> None:
        self._pending_emg_rows = 0
        self._pending_raw_rows = 0
        self._pending_timing_blocks.clear()
        self._pending_intervals.clear()
        self._pending_slot_gaps.clear()
        self._epoch_runs.clear()

    @staticmethod
    def _write_waveform_blocks(stream: TextIO, rows: np.ndarray, count: int) -> None:
        for start in range(0, count, _CSV_BLOCK_ROWS):
            end = min(start + _CSV_BLOCK_ROWS, count)
            block_format = (
                _EMG_BLOCK_FORMAT if end - start == _CSV_BLOCK_ROWS
                else _EMG_ROW_FORMAT * (end - start)
            )
            stream.write(block_format % tuple(rows[start:end].ravel().tolist()))

    def _flush_hand_buffer(self) -> None:
        if not self._pending_hand_rows:
            return
        assert self._alignment is not None
        self._alignment.frames(self._pending_hand_rows)
        self._hand_rows_written += len(self._pending_hand_rows)
        self._pending_hand_rows.clear()
        self._last_flush_mono = time.monotonic()

    def _flush_event_buffer(self) -> None:
        if not self._pending_event_rows or self._events_fh is None:
            return
        self._events_fh.writelines(self._pending_event_rows)
        self._events_fh.flush()
        self._event_rows_written += len(self._pending_event_rows)
        self._pending_event_rows.clear()
        self._last_flush_mono = time.monotonic()

    def flush(self) -> None:
        """Flush all pending in-memory row buffers to the `.partial/` files."""
        self._flush_emg_buffers()
        self._flush_hand_buffer()
        self._flush_event_buffer()
        if self._alignment is not None:
            self._alignment.flush()
        self._last_flush_mono = time.monotonic()

    def maybe_flush(self, now_mono: float | None = None) -> bool:
        """Flush pending buffers if `flush_interval_s` has elapsed since last flush."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        if (now - self._last_flush_mono) >= self._flush_interval_s:
            self.flush()
            return True
        return False

    def resolve_hand_side(self) -> str:
        """Resolve majority handedness ('left' or 'right'), falling back to default_hand_side."""
        if self._infer_hand_side and self._handedness_counts:
            best_side = max(self._handedness_counts.items(), key=lambda kv: kv[1])[0]
            if best_side in ("left", "right"):
                return best_side
        return self._default_hand_side

    def _finish_rle(self) -> None:
        if self._status_fh is None or self._status_fh.closed or self._rle is None:
            return
        checkpoint = copy(self._rle)
        offset = self._status_fh.tell()
        try:
            self._rle.finish()
            self._status_fh.flush()
        except OSError:
            self._rle = checkpoint
            self._status_fh.seek(offset)
            self._status_fh.truncate()
            raise

    def _close_staging_streams(self) -> None:
        self.flush()
        self._finish_rle()
        self._close_csv_handles()

    def _close_csv_handles(self) -> None:
        first_error = None
        for name in (
            "_emg_filtered_fh",
            "_emg_raw_fh",
            "_emg_timing_fh",
            "_status_fh",
            "_intervals_fh",
            "_slot_gaps_fh",
            "_events_fh",
            "_motion_fh",
        ):
            handle = getattr(self, name)
            if handle is not None:
                try:
                    handle.close()
                except OSError as exc:
                    first_error = first_error or exc
                finally:
                    setattr(self, name, None)
        if first_error is not None:
            raise first_error

    def _compute_effective_emg_metrics(
        self,
        provided_metrics: dict[str, Any] | None,
    ) -> dict[str, Any]:
        metrics: dict[str, Any] = dict(provided_metrics) if provided_metrics else {}
        metrics.setdefault("source_kind", self._source_kind)
        metrics.setdefault("device_id", self._device_id)
        metrics.setdefault("nominal_sample_rate_hz", self._raw_sample_rate_hz)
        metrics.setdefault("valid_samples", self._emg_raw_rows_written)
        metrics.setdefault("valid_packets", self._emg_batches_written)
        if "effective_hz" not in metrics or not metrics["effective_hz"]:
            eff_hz = 0.0
            if (
                self._first_emg_ts is not None
                and self._last_emg_ts is not None
                and self._last_emg_ts > self._first_emg_ts
                and self._emg_raw_rows_written > 1
            ):
                eff_hz = (self._emg_raw_rows_written - 1) / (self._last_emg_ts - self._first_emg_ts)
            elif (
                self._first_emg_host_ns is not None
                and self._last_emg_host_ns is not None
                and self._last_emg_host_ns > self._first_emg_host_ns
                and self._emg_raw_rows_written > 1
            ):
                span_s = (self._last_emg_host_ns - self._first_emg_host_ns) / 1_000_000_000.0
                if span_s > 0.0:
                    eff_hz = (self._emg_raw_rows_written - 1) / span_s
            metrics["effective_hz"] = round(eff_hz, 3)
        return metrics

    def _resampling_metadata(self) -> dict[str, Any]:
        parameters = asdict(self._resampler_config)
        lookahead_ms = 0.0
        if parameters["enabled"] and self._sample_rate_hz != self._raw_sample_rate_hz:
            # The centered FIR uses n_half periods of the slower of its two grids.
            lookahead_ms = 1000 * parameters["n_half"] / min(
                self._sample_rate_hz, self._raw_sample_rate_hz,
            )
        return {**parameters, "lookahead_ms": lookahead_ms}

    def _resolve_emg_units(
        self, resampling_quality: dict[str, Any] | None = None
    ) -> tuple[str, float | None]:
        if self._observed_output_unit is not None:
            unit = self._observed_output_unit
            scale = 1e-6 if unit == "uV" else self._observed_voltage_scale_to_v
            return unit, (None if unit == "dimensionless" else scale)
        if resampling_quality and isinstance(resampling_quality.get("output_unit"), str):
            unit = str(resampling_quality["output_unit"])
            if unit == "dimensionless":
                return "dimensionless", None
            return "uV", 1e-6
        if self._configured_normalized:
            return "dimensionless", None
        return "uV", 1e-6

    def _signal_stage(self, resampling_quality: dict[str, Any] | None = None) -> str:
        unit, _ = self._resolve_emg_units(resampling_quality)
        source = "resampled" if self._resampler_config.enabled else "passthrough"
        if unit == "dimensionless":
            return f"{source}_normalized"
        if self._has_filtered and self._has_unfiltered:
            return f"{source}_mixed"
        filtered = self._has_filtered or (
            not self._has_unfiltered and self._configured_filter_enabled
        )
        return f"{source}_filtered" if filtered else f"{source}_unfiltered"

    def _build_processing_snapshot(
        self,
        filter_epochs: list[dict[str, Any]],
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        cfg = self._emg_config_snapshot
        grid_mapping = (
            "v5_slot_direct_1to1"
            if self._sample_rate_hz == self._raw_sample_rate_hz
            else "v5_slot_polyphase_fir"
        )
        if cfg is not None:
            notch_strategy = cfg.notch_strategy or ("comb" if cfg.enable_notch else "none")
            rectify_mode = cfg.rectify_mode or ("full_wave" if cfg.enable_rectify else "none")
            return {
                "grid_mapping": grid_mapping,
                "max_interp_gap_ms": float(parameters.get("max_interp_gap_ms", 5.0)),
                "segment_reset_mode": str(cfg.segment_reset_mode),
                "warmup_seconds": (
                    None if cfg.warmup_seconds is None else float(cfg.warmup_seconds)
                ),
                "bandpass": {
                    "enabled": bool(cfg.enable_bandpass),
                    "order": int(cfg.bandpass_order),
                    "low_hz": float(cfg.bandpass_low_hz),
                    "high_hz": float(cfg.bandpass_high_hz),
                },
                "notch": {
                    "enabled": bool(cfg.enable_notch and notch_strategy != "none"),
                    "strategy": notch_strategy,
                    "freq_hz": float(cfg.notch_freq_hz),
                    "q": float(cfg.notch_q),
                    "comb_exclude_highcut_edge": bool(cfg.comb_exclude_highcut_edge),
                },
                "rectify_mode": rectify_mode,
                "normalize": {
                    "enabled": bool(cfg.enable_normalize),
                },
            }
        # Fallback when constructed without explicit EmgConfig
        last_ep = filter_epochs[-1] if filter_epochs else {}
        return {
            "grid_mapping": grid_mapping,
            "max_interp_gap_ms": float(parameters.get("max_interp_gap_ms", 5.0)),
            "segment_reset_mode": str(last_ep.get("segment_reset_mode", "per_epoch")),
            "warmup_seconds": (
                None
                if last_ep.get("warmup_seconds") is None
                else float(last_ep["warmup_seconds"])
            ),
            "bandpass": {
                "enabled": bool(last_ep.get("enable_bandpass", self._frequency_filter_enabled)),
                "order": int(last_ep.get("bandpass_order", 4)),
                "low_hz": float(last_ep.get("bandpass_low_hz", 20.0)),
                "high_hz": float(last_ep.get("bandpass_high_hz", 450.0)),
            },
            "notch": {
                "enabled": bool(last_ep.get("enable_notch", False)),
                "strategy": str(last_ep.get("notch_strategy", "none")),
                "freq_hz": float(last_ep.get("notch_freq_hz", 50.0)),
                "q": float(last_ep.get("notch_q", 30.0)),
                "comb_exclude_highcut_edge": bool(last_ep.get("comb_exclude_highcut_edge", True)),
            },
            "rectify_mode": str(last_ep.get("rectify_mode", "none")),
            "normalize": {
                "enabled": bool(last_ep.get("enable_normalize", self._configured_normalized)),
            },
        }

    def _compute_streaming_raw_slot_support(
        self,
        resampling_epochs: list[dict[str, Any]],
        raw_slot_segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compute Layer-1 stable stream & Layer-2 DEC-032/033 raw-slot support in O(RLE + K)."""
        fs = float(self._sample_rate_hz)
        period = 1.0 / fs
        w_grid = int(math.ceil(RAW_SLOT_WINDOW_SECONDS * fs - 1e-12))
        if self._emg_rows_written == 0 or not resampling_epochs:
            return {
                "stable_usable_seconds": 0.0,
                "max_contiguous_stable_seconds": 0.0,
                "stable_200ms_windows": 0,
                "raw_supported_usable_seconds": 0.0,
                "max_contiguous_raw_supported_seconds": 0.0,
                "raw_supported_200ms_windows": 0,
                "rejected_by_raw_slot_seconds": 0.0,
            }

        # Map each contiguous grid segment from resampling_epochs (sorted by start_row)
        seg_table = sorted(
            (int(ep["start_row"]), int(ep["clock_epoch"]), float(ep["origin_s"]))
            for ep in resampling_epochs
        )
        seg_idx = 0
        stable_segments: list[StableSegment] = []
        open_start: int | None = None
        open_end: int = 0
        open_epoch: int = 0
        open_seg_start_row: int = 0
        open_seg_origin_s: float = 0.0

        def _close_open() -> None:
            nonlocal open_start
            if open_start is not None:
                if open_end - open_start >= w_grid:
                    t0 = open_seg_origin_s + (open_start - open_seg_start_row) * period
                    t1 = open_seg_origin_s + (open_end - open_seg_start_row) * period
                    stable_segments.append(
                        StableSegment(
                            start_row=open_start,
                            end_row=open_end,
                            clock_epoch=open_epoch,
                            start_s=t0,
                            end_s=t1,
                        )
                    )
                open_start = None

        with (self._partial_dir / EMG_STATUS_FILENAME).open(encoding="utf-8", newline="") as fh:
            for run_start, run_count, mask, epoch in iter_rle_status(fh, self._emg_rows_written):
                run_end = run_start + run_count
                cursor = run_start
                while cursor < run_end:
                    while (
                        seg_idx + 1 < len(seg_table)
                        and seg_table[seg_idx + 1][0] <= cursor
                    ):
                        seg_idx += 1
                    cur_seg_start, _cur_seg_ep, cur_seg_origin = seg_table[seg_idx]
                    next_seg_start = (
                        seg_table[seg_idx + 1][0]
                        if seg_idx + 1 < len(seg_table)
                        else self._emg_rows_written
                    )
                    chunk_end = min(run_end, next_seg_start)

                    is_usable = (mask & int(UNSTABLE_STATUS_MASK)) == 0
                    is_break = (
                        (cursor == run_start and bool(mask & int(BIT_AFTER_EPOCH_BREAK)))
                        or cursor == cur_seg_start
                        or (open_start is not None and open_epoch != epoch)
                    )
                    if is_break or not is_usable:
                        _close_open()
                    if is_usable:
                        if open_start is None:
                            open_start = cursor
                            open_epoch = epoch
                            open_seg_start_row = cur_seg_start
                            open_seg_origin_s = cur_seg_origin
                        open_end = chunk_end
                    cursor = chunk_end
        _close_open()

        stable_rows = sum(seg.row_count for seg in stable_segments)
        max_stable_rows = max((seg.row_count for seg in stable_segments), default=0)
        stable_windows = sum(seg.window_count(w_grid) for seg in stable_segments)
        stable_usable_s = stable_rows / fs
        max_stable_s = max_stable_rows / fs

        if not raw_slot_segments or not stable_segments:
            return {
                "stable_usable_seconds": round(stable_usable_s, 6),
                "max_contiguous_stable_seconds": round(max_stable_s, 6),
                "stable_200ms_windows": stable_windows,
                "raw_supported_usable_seconds": round(stable_usable_s, 6),
                "max_contiguous_raw_supported_seconds": round(max_stable_s, 6),
                "raw_supported_200ms_windows": stable_windows,
                "rejected_by_raw_slot_seconds": 0.0,
            }

        gaps_by_key: dict[tuple[int, int], list[tuple[int, int, float, float]]] = {}
        for ep_i, st_i, gs, ge, gt0, gt1 in self._recorded_slot_gaps:
            gaps_by_key.setdefault((ep_i, st_i), []).append((gs, ge, gt0, gt1))

        supported_rows = 0
        max_sup_rows = 0
        sup_windows = 0
        for seg in stable_segments:
            for rss in raw_slot_segments:
                if int(rss["clock_epoch"]) != seg.clock_epoch:
                    continue
                rss_start_s = float(rss["start_s"])
                rss_end_s = float(rss["end_s"])
                if rss_end_s <= seg.start_s + 1e-9 or rss_start_s >= seg.end_s - 1e-9:
                    continue
                hw_fs = float(rss["hardware_sample_rate_hz"])
                rss_s0 = int(rss["start_slot"])
                rss_s1 = int(rss["end_slot"])
                if hw_fs <= 0.0 or rss_s1 <= rss_s0:
                    continue
                ov_lo = max(seg.start_s, rss_start_s)
                ov_hi = min(seg.end_s, rss_end_s)
                if ov_hi <= ov_lo + 1e-9:
                    continue
                s0 = max(
                    rss_s0,
                    min(rss_s1, rss_s0 + int(math.floor((ov_lo - rss_start_s) * hw_fs + 1e-9))),
                )
                s1 = max(
                    s0,
                    min(rss_s1, rss_s0 + int(math.ceil((ov_hi - rss_start_s) * hw_fs - 1e-9))),
                )
                w_hw, m_max = raw_slot_window_params(
                    hw_fs, window_s=RAW_SLOT_WINDOW_SECONDS, max_miss_ratio=RAW_SLOT_MAX_MISS_RATIO,
                )
                if s1 - s0 < w_hw:
                    continue
                key = (int(rss["clock_epoch"]), int(rss["stream_id"]))
                seg_gaps = [
                    (gs, ge)
                    for gs, ge, gt0, gt1 in gaps_by_key.get(key, ())
                    if ge > s0
                    and gs < s1
                    and (
                        (gt0 == 0.0 and gt1 == 0.0)
                        or (gt1 >= rss_start_s - 1e-6 and gt0 <= rss_end_s + 1e-6)
                    )
                ]
                for u_slot, v_slot in valid_raw_slot_ranges(s0, s1, seg_gaps, w_hw, m_max):
                    t_u = rss_start_s + (u_slot - rss_s0) / hw_fs
                    t_v = rss_start_s + (v_slot - rss_s0) / hw_fs
                    sub_lo = max(0, int(math.ceil((t_u - seg.start_s) * fs - 1e-9)))
                    sub_hi = min(seg.row_count, int(math.floor((t_v - seg.start_s) * fs + 1e-9)))
                    rows_n = sub_hi - sub_lo
                    if rows_n >= w_grid:
                        supported_rows += rows_n
                        if rows_n > max_sup_rows:
                            max_sup_rows = rows_n
                        sup_windows += 1 + (rows_n - w_grid)

        sup_s = supported_rows / fs
        return {
            "stable_usable_seconds": round(stable_usable_s, 6),
            "max_contiguous_stable_seconds": round(max_stable_s, 6),
            "stable_200ms_windows": stable_windows,
            "raw_supported_usable_seconds": round(sup_s, 6),
            "max_contiguous_raw_supported_seconds": round(max_sup_rows / fs, 6),
            "raw_supported_200ms_windows": sup_windows,
            "rejected_by_raw_slot_seconds": round(max(0.0, stable_usable_s - sup_s), 6),
        }

    def _get_disk_free_bytes(self) -> int:
        target = self._data_root_dir if self._data_root_dir.exists() else Path.cwd()
        if self._free_bytes_provider is not None:
            return max(0, int(self._free_bytes_provider(target)))
        return int(shutil.disk_usage(target).free)

    def _audit_resampling(
        self, supplied: dict[str, Any] | None, parameters: dict[str, Any],
        filter_epochs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        assert self._rle is not None
        status = ResamplingQualityAccumulator()
        runs = 0
        with (self._partial_dir / EMG_STATUS_FILENAME).open(encoding="utf-8", newline="") as fh:
            for _, count, mask, _ in iter_rle_status(fh, self._emg_rows_written):
                runs += 1
                status.observe_run(mask, count)
        if runs != self._rle.run_count or self._rle.sample_count != self._emg_rows_written:
            raise ValueError("On-disk RLE counts disagree with the recorded EMG stream")

        recorded = status.snapshot()
        evidence = {
            "sample_status_counts": recorded["sample_status_counts"],
            "sample_status_ratios": recorded["sample_status_ratios"],
            "raw_samples_received": self._emg_raw_rows_written,
            "standardized_samples_written": self._emg_rows_written,
            "hardware_sample_rate_hz": self._raw_sample_rate_hz,
            "target_sample_rate_hz": self._sample_rate_hz,
            "dropout_interval_count": self._dropout_count,
            "clock_epoch_breaks": self._epoch_break_count,
            "rate_window_seconds": self._rate_window_seconds,
        }
        delay = {"resampler_lookahead_ms": parameters["lookahead_ms"],
                 "resampler_residual_delay_ms": 0.0}
        audit = dict(supplied or {})
        if supplied is not None:
            for name, actual in evidence.items():
                if audit.get(name) != actual:
                    raise ValueError(f"P2 resampling audit disagrees with the bundle: {name}")
            for name, actual in delay.items():
                reported = audit.get("delay_calibration_ms", {}).get(name)
                if reported is None or not math.isclose(reported, actual, abs_tol=1e-10):
                    raise ValueError(f"P2 resampling audit disagrees with the bundle: {name}")

        frequency_filter = (any(ep.get("total_sos_sections", 0) > 0 for ep in filter_epochs)
                            if filter_epochs else self._frequency_filter_enabled)
        audit.update(evidence)
        audit.setdefault("delay_calibration_ms", delay)
        audit.update(
            resampling=parameters,
            sample_status_source="legacy_default_zero" if self._legacy_emg else "standardized",
            filter_uniform_grid_guaranteed=parameters["enabled"],
            filter_frequency_warp_risk=bool(not parameters["enabled"] and frequency_filter
                                            and self._nonuniform_arrivals),
        )
        return audit

    def finalize(
        self,
        *,
        emg_quality_metrics: dict[str, Any] | None = None,
        resampling_quality: dict[str, Any] | None = None,
        reorder_quality: dict[str, Any] | None = None,
        filter_epochs: list[dict[str, Any]] | None = None,
        vision_diagnostics: dict[str, Any] | None = None,
        queue_accounting: dict[str, dict[str, Any]] | None = None,
        video_recording: VideoRecordingSummary | dict[str, Any] | None = None,
        offline_backfill: OfflineBackfillSummary | dict[str, Any] | None = None,
        tail_integrity: str | None = None,
        vision_source_kind: str | None = None,
        recording_duration_sec: float | None = None,
        raw_slot_segments: list[dict[str, Any]] | None = None,
        disconnect_count: int = 0,
        discrete_event_closure: dict[str, Any] | None = None,
        clock_probes: Iterable[Any] | None = None,
    ) -> BundleFinalizeSummary:
        """Flush CSVs, write manifest/quality, check 1.2x disk, build ZIP64, verify SHA-256."""
        if self._finalized and self._last_summary is not None:
            return self._last_summary

        t0 = time.perf_counter()
        self._ensure_started()
        if self._emg_write_incomplete:
            raise OSError("An incomplete EMG write requires session recovery")
        if clock_probes and self._mode != "emg_only" and self._alignment is not None:
            self._alignment.clock_probes(clock_probes)
        if reorder_quality is not None:
            expected = self._reorder_config
            if expected is not None and self._effective_tick_unit is not None:
                expected = replace(expected, tick_unit=self._effective_tick_unit)
            if (reorder_quality.get("pending_samples") != 0
                    or reorder_quality.get("emitted_samples") != self._emg_raw_rows_written
                    + self._pending_raw_rows
                    or reorder_quality.get("unique_samples_accepted")
                    != reorder_quality.get("emitted_samples")
                    or (expected is not None and (
                        expected.reorder_window_seconds, expected.reorder_mode) != (
                        reorder_quality.get("reorder_window_seconds"),
                        reorder_quality.get("reorder_mode")))):
                raise ValueError("Terminal EMG reorder audit disagrees with captured stream")
            if self._wire_protocol is not None and (
                reorder_quality.get("wire_protocol") != self._wire_protocol
                or reorder_quality.get("effective_tick_unit") != self._effective_tick_unit
            ):
                raise ValueError("Terminal EMG protocol audit disagrees with captured stream")
            if self._wire_protocol is not None:
                packet = reorder_quality.get("packet_seq_quality")
                supported = self._wire_protocol == BleConstants.WIRE_PROTOCOL_V5
                if not isinstance(packet, dict) or packet.get("supported") is not supported:
                    raise ValueError("Terminal EMG packet sequence applicability disagrees")
                missing = packet.get("confirmed_missing_packets")
                precise = supported and packet.get("tracking_complete") is True
                if ((precise and (type(missing) is not int or missing < 0))
                        or (not precise and missing is not None)):
                    raise ValueError("Terminal EMG packet sequence precision disagrees")
        self._close_staging_streams()
        if self._alignment is not None:
            self._final_alignment_quality = self._alignment.finalize(self._partial_dir, self._mode)
            self._alignment.close(remove=True)
            self._alignment = None
            if (
                self._mode == "discrete"
                and "complete_detected_trials" in self._final_alignment_quality
            ):
                self._event_rows_written = int(
                    self._final_alignment_quality["complete_detected_trials"]
                )
        elif self._mode == "emg_only":
            self._final_alignment_quality = FinalAlignmentSpool.bypassed_quality_summary()

        # Verify P4 discrete event closure invariants (events_timing_rows == events_received,
        # events_csv_rows == complete_detected_trials).
        closure_report: dict[str, Any] | None = None
        if self._mode == "discrete":
            timing_rows = int(
                self._final_alignment_quality.get("sidecar_rows", {}).get("events_timing.csv", 0)
            )
            complete_detected = int(
                self._final_alignment_quality.get(
                    "complete_detected_trials", self._event_rows_written
                )
            )
            if timing_rows != self._events_received:
                raise ValueError(
                    f"Discrete events_timing.csv rows ({timing_rows}) != "
                    f"P4 events_received ({self._events_received})"
                )
            if self._event_rows_written != complete_detected:
                raise ValueError(
                    f"Discrete events.csv rows ({self._event_rows_written}) != "
                    f"complete_detected_trials ({complete_detected})"
                )
            closure_report = dict(discrete_event_closure or {})
            closure_report.setdefault("p4_events_received", self._events_received)
            closure_report.setdefault("events_timing_rows", timing_rows)
            closure_report.setdefault("events_csv_rows", self._event_rows_written)
            closure_report.setdefault("complete_detected_trials", complete_detected)
            if vision_diagnostics:
                gen = vision_diagnostics.get("generated_events")
                enq = vision_diagnostics.get("enqueued_events")
                drop = vision_diagnostics.get("event_queue_drop_overflow")
                if gen is not None:
                    closure_report.setdefault("generated_events", int(gen))
                if enq is not None:
                    closure_report.setdefault("enqueued_events", int(enq))
                if drop is not None:
                    closure_report.setdefault("event_queue_drop_overflow", int(drop))
            gen_v = closure_report.get("generated_events")
            enq_v = closure_report.get("enqueued_events")
            drop_v = int(closure_report.get("event_queue_drop_overflow", 0))
            conserved = (
                timing_rows == self._events_received
                and self._event_rows_written == complete_detected
                and (gen_v is None or enq_v is None or int(gen_v) == int(enq_v) + drop_v)
                and (enq_v is None or int(enq_v) == self._events_received)
            )
            closure_report["conserved"] = bool(conserved)
            closure_report["complete"] = bool(conserved and drop_v == 0)

        video_dict: dict[str, Any] | None = None
        if isinstance(video_recording, VideoRecordingSummary):
            video_dict = video_recording.to_dict()
        elif isinstance(video_recording, dict):
            video_dict = dict(video_recording)
        if video_dict is not None:
            video_dict["embedded_in_zip"] = False

        backfill_dict: dict[str, Any] | None = None
        if isinstance(offline_backfill, OfflineBackfillSummary):
            backfill_dict = offline_backfill.to_dict()
        elif isinstance(offline_backfill, dict):
            backfill_dict = dict(offline_backfill)
        if backfill_dict is not None and backfill_dict.get("completed"):
            self._offline_backfill_applied = True

        resolved_emg_metrics = self._compute_effective_emg_metrics(emg_quality_metrics)
        filter_epochs = list(filter_epochs or ())
        parameters = self._resampling_metadata()
        audit = self._audit_resampling(resampling_quality, parameters, filter_epochs)
        epochs: list[dict] = []
        interval_rows = finalize_quality_intervals(
            self._partial_dir, filter_epochs=filter_epochs, sample_rate_hz=self._sample_rate_hz,
            expected_rows=self._emg_rows_written, raw_interval_bytes=self._raw_interval_bytes,
            raw_interval_count=self._raw_interval_count, resampling_enabled=parameters["enabled"],
            resampling_epochs=epochs,
        )
        audit["resampling_epochs"] = epochs

        resolved_tail = str(tail_integrity or "verified").strip().lower()
        if resolved_tail not in ("verified", "unknown"):
            resolved_tail = "unknown"
        if closure_report is not None and not closure_report.get("complete", True):
            resolved_tail = "unknown"

        # Resolve authoritative raw_slot_segments
        resolved_segments: list[dict[str, Any]] = []
        src_segments = (
            raw_slot_segments if raw_slot_segments is not None else self._raw_slot_segments
        )
        for idx, seg in enumerate(src_segments):
            is_last = idx == len(src_segments) - 1
            seg_tail = seg.get("tail_verified")
            if seg_tail is None:
                seg_tail = resolved_tail == "verified" if is_last else True
            resolved_segments.append(
                {
                    "clock_epoch": int(seg["clock_epoch"]),
                    "stream_id": int(seg["stream_id"]),
                    "hardware_sample_rate_hz": int(
                        seg.get("hardware_sample_rate_hz", self._raw_sample_rate_hz)
                    ),
                    "start_slot": int(seg["start_slot"]),
                    "end_slot": int(seg["end_slot"]),
                    "start_s": float(seg["start_s"]),
                    "end_s": float(seg["end_s"]),
                    "tail_verified": bool(seg_tail),
                }
            )
        if resolved_tail != "verified" and resolved_segments and raw_slot_segments is None:
            resolved_segments[-1]["tail_verified"] = False

        stability = self._compute_streaming_raw_slot_support(epochs, resolved_segments)
        emg_units, emg_voltage_scale = self._resolve_emg_units(resampling_quality)
        processing_snapshot = self._build_processing_snapshot(filter_epochs, parameters)

        # Resolve source authenticity (DEC-027)
        emg_source_kind = str(self._source_kind or "mock").strip().lower()
        if self._mode == "emg_only":
            resolved_vision_source = "disabled"
            vision_status = "not_applicable"
            manifest_rate_hint_fps: float | int | None = None
        else:
            vision_status = "active"
            manifest_rate_hint_fps = self._rate_hint_fps
            inferred_vis = (
                vision_source_kind
                or (
                    str(vision_diagnostics.get("source_kind"))
                    if vision_diagnostics and vision_diagnostics.get("source_kind")
                    else None
                )
                or self._vision_source_kind
                or "synthetic"
            )
            resolved_vision_source = str(inferred_vis).strip().lower()
        is_simulated_session = (emg_source_kind != "ble") or (
            self._mode != "emg_only" and resolved_vision_source != "opencv"
        )

        # Resolve recording_duration_sec from session boundary (never row count!)
        if recording_duration_sec is not None and math.isfinite(float(recording_duration_sec)):
            resolved_duration_s = max(0.0, float(recording_duration_sec))
        elif self._first_emg_ts is not None and self._last_emg_ts is not None:
            resolved_duration_s = max(
                0.0,
                (self._last_emg_ts - self._first_emg_ts) + (1.0 / float(self._raw_sample_rate_hz)),
            )
        elif self._first_emg_host_ns is not None and self._last_emg_host_ns is not None:
            resolved_duration_s = max(
                0.0, (self._last_emg_host_ns - self._first_emg_host_ns) / 1_000_000_000.0
            )
        else:
            resolved_duration_s = 0.0
        resolved_duration_s = round(resolved_duration_s, 6)

        prelim_manifest_for_gate = {
            "schema": BUNDLE_SCHEMA,
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "file_format": BUNDLE_FILE_FORMAT,
            "mode": self._mode,
            "emg_source_kind": emg_source_kind,
            "vision_source_kind": resolved_vision_source,
            "is_simulated_session": is_simulated_session,
            "tail_integrity": resolved_tail,
            "recording_duration_sec": resolved_duration_s,
        }
        eligibility = evaluate_upload_eligibility(
            prelim_manifest_for_gate,
            {"discrete_event_closure": closure_report} if closure_report is not None else None,
        )

        adc_rail_hits = int(
            (resampling_quality or {}).get(
                "adc_rail_hit_samples", audit.get("adc_rail_hit_samples", 0)
            )
        )
        all_ch_rail_runs = int(
            (resampling_quality or {}).get(
                "all_channel_rail_runs", audit.get("all_channel_rail_runs", 0)
            )
        )
        single_ch_rail_runs = int(
            (resampling_quality or {}).get(
                "single_channel_rail_runs", audit.get("single_channel_rail_runs", 0)
            )
        )
        scan_timing_anom = int(
            (resampling_quality or {}).get(
                "scan_timing_anomaly_samples", audit.get("scan_timing_anomaly_samples", 0)
            )
        )
        slot_conflicts = int((reorder_quality or {}).get("slot_value_conflicts", 0))
        align_confidence = str(
            self._final_alignment_quality.get(
                "alignment_confidence",
                "not_applicable" if self._mode == "emg_only" else "degraded_oneway_only",
            )
        )

        quality_report = QualityReport(
            session_id=self._session_id,
            mode=self._mode,
            created_utc=self._created_utc,
            source_kind=emg_source_kind,
            emg_source_kind=emg_source_kind,
            vision_source_kind=resolved_vision_source,
            is_mock_emg=(emg_source_kind == "mock"),
            is_simulated_session=is_simulated_session,
            vision_status=vision_status,
            tail_integrity=resolved_tail,
            upload_eligibility=eligibility.code,
            recording_duration_sec=resolved_duration_s,
            device_id=self._device_id,
            sample_rate_hz=self._sample_rate_hz,
            rate_hint_fps=manifest_rate_hint_fps,
            emg_rows_written=self._emg_rows_written,
            emg_raw_rows_written=self._emg_raw_rows_written,
            emg_batches_written=self._emg_batches_written,
            emg_slot_gap_count=self._slot_gap_count,
            emg_slot_gap_total_slots=self._slot_gap_total_slots,
            disconnect_count=max(0, int(disconnect_count)),
            adc_rail_hit_samples=adc_rail_hits,
            all_channel_rail_runs=all_ch_rail_runs,
            single_channel_rail_runs=single_ch_rail_runs,
            scan_timing_anomaly_samples=scan_timing_anom,
            slot_value_conflicts=slot_conflicts,
            stable_usable_seconds=stability["stable_usable_seconds"],
            max_contiguous_stable_seconds=stability["max_contiguous_stable_seconds"],
            stable_200ms_windows=stability["stable_200ms_windows"],
            raw_supported_usable_seconds=stability["raw_supported_usable_seconds"],
            max_contiguous_raw_supported_seconds=stability[
                "max_contiguous_raw_supported_seconds"
            ],
            raw_supported_200ms_windows=stability["raw_supported_200ms_windows"],
            rejected_by_raw_slot_seconds=stability["rejected_by_raw_slot_seconds"],
            alignment_confidence=align_confidence,
            hand_landmark_rows_written=self._hand_rows_written,
            vision_frames_received=self._vision_frames_received,
            vision_no_hand_frames_skipped=self._vision_no_hand_frames_skipped,
            discrete_events_written=self._event_rows_written,
            discrete_events_received=self._events_received,
            discrete_status_counts=dict(self._discrete_status_counts),
            discrete_event_closure=closure_report,
            vision_quality_counts=dict(self._vision_quality_counts),
            time_anchor_count=self._final_alignment_quality.get("anchors", 0),
            cross_stream_alignment=self._final_alignment_quality,
            offline_backfill_applied=self._offline_backfill_applied,
            emg_quality_metrics=resolved_emg_metrics,
            filter_epochs=filter_epochs,
            resampling_quality=audit,
            reorder_quality=dict(reorder_quality or {}),
            wire_protocol=self._wire_protocol,
            effective_tick_unit=self._effective_tick_unit,
            packet_seq_quality=dict((reorder_quality or {}).get("packet_seq_quality", {})),
            vision_diagnostics=dict(vision_diagnostics) if vision_diagnostics else {},
            queue_accounting=dict(queue_accounting) if queue_accounting else {},
            video_recording=video_dict,
            offline_backfill=backfill_dict,
        )
        quality_path = self._partial_dir / QUALITY_FILENAME
        quality_dict = quality_report.to_dict()
        quality_path.write_text(
            json.dumps(quality_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )

        hand_side = self.resolve_hand_side()
        avg_hand_score = (
            round(self._handedness_score_sum / self._handedness_score_count, 6)
            if self._handedness_score_count > 0
            else None
        )

        descriptors: list[BundleFileDescriptor] = [
            BundleFileDescriptor(
                stream="emg",
                path=PRIMARY_FILTERED_EMG_FILENAME,
                sample_rate_hz=self._sample_rate_hz,
                channel_layout=f"emg_ch0..emg_ch{EMG_CHANNEL_COUNT - 1}",
                signal_stage=self._signal_stage(resampling_quality),
                units=emg_units,
                voltage_scale_to_v=emg_voltage_scale,
                columns=list(EMG_CSV_COLUMNS),
                rows=self._emg_rows_written,
            ),
            BundleFileDescriptor(
                stream="emg_raw",
                path=SIDECAR_RAW_EMG_FILENAME,
                sample_rate_hz=self._raw_sample_rate_hz,
                channel_layout=f"emg_ch0..emg_ch{EMG_CHANNEL_COUNT - 1}",
                signal_stage="raw_arrival",
                units="uV",
                voltage_scale_to_v=1e-6,
                columns=list(EMG_CSV_COLUMNS),
                rows=self._emg_raw_rows_written,
            ),
        ]

        assert self._rle is not None
        descriptors.extend((
            BundleFileDescriptor(
                stream="emg_status", path=EMG_STATUS_FILENAME, encoding="rle_uint8_v1",
                status_bitmask_version="1.1.0", columns=list(STATUS_RLE_COLUMNS),
                rows=self._rle.run_count, decoded_samples=self._rle.sample_count,
            ),
            BundleFileDescriptor(
                stream="emg_quality_intervals", path=EMG_INTERVALS_FILENAME,
                columns=list(QUALITY_INTERVAL_COLUMNS), rows=interval_rows,
            ),
            BundleFileDescriptor(
                stream="emg_slot_gaps", path=EMG_SLOT_GAPS_FILENAME,
                columns=list(EMG_SLOT_GAP_COLUMNS), rows=self._slot_gap_count,
            ),
        ))
        descriptors.append(BundleFileDescriptor(
            stream="emg_timing", path=EMG_TIMING_FILENAME, columns=list(EMG_TIMING_COLUMNS),
            rows=self._emg_raw_rows_written,
        ))

        if self._mode == "continuous":
            descriptors.append(
                BundleFileDescriptor(
                    stream="hand_landmarks",
                    path=HAND_LANDMARKS_FILENAME,
                    rate_hint_fps=self._rate_hint_fps,
                    coord_frame="mediapipe_world",
                    units="m",
                    landmark_layout="mediapipe21",
                    n_landmarks=HAND_LANDMARK_COUNT,
                    handedness=hand_side if hand_side != "unknown" else None,
                    handedness_score=avg_hand_score,
                    has_confidence=False,
                    columns=list(HAND_LANDMARK_CSV_COLUMNS),
                    rows=self._hand_rows_written,
                )
            )
        elif self._mode == "discrete":
            descriptors.append(
                BundleFileDescriptor(
                    stream="events",
                    path=EVENTS_FILENAME,
                    kinds=[DEFAULT_EVENT_KIND],
                    columns=list(EVENT_CSV_COLUMNS),
                    rows=self._event_rows_written,
                )
            )

        if (self._partial_dir / "motion_diagnostics.jsonl").exists():
            descriptors.append(BundleFileDescriptor(
                stream="motion_diagnostics", path="motion_diagnostics.jsonl",
                rows=self._motion_rows,
            ))

        for name, rows in self._final_alignment_quality.get("sidecar_rows", {}).items():
            descriptors.append(BundleFileDescriptor(
                stream=name.removesuffix(".csv"), path=name, columns=list(TIMING_COLUMNS[name]),
                rows=rows,
            ))

        descriptors.append(
            BundleFileDescriptor(
                stream="quality",
                path=QUALITY_FILENAME,
            )
        )

        default_notes = (
            "Use each row's timestamp on the session stream clock. Clock epochs preserve "
            "disconnection gaps. Vision and event times are aligned to raw arrival anchors."
        )
        manifest = BundleManifest(
            source=self._source,
            producer=self._producer,
            created_utc=self._created_utc,
            session_id=self._session_id,
            experiment_name=default_experiment_name(self._created_utc, None, self._mode),
            subject_id=self._subject_id,
            hand_side=hand_side,
            mode=self._mode,
            task=self._task,
            time_base=DEFAULT_TIME_BASE,
            sync_offset_ms=0.0,
            sample_rate_hz=self._sample_rate_hz,
            rate_hint_fps=manifest_rate_hint_fps,
            files=descriptors,
            hardware_sample_rate_hz=self._raw_sample_rate_hz,
            time_grid_semantics=("piecewise_uniform_across_clock_epochs" if parameters["enabled"]
                                 else "raw_arrival_timestamps"),
            resampling=parameters,
            reorder_window_seconds=(reorder_quality or {}).get("reorder_window_seconds"),
            reorder_mode=(reorder_quality or {}).get("reorder_mode"),
            wire_protocol=self._wire_protocol,
            effective_tick_unit=self._effective_tick_unit,
            emg_source_kind=emg_source_kind,
            vision_source_kind=resolved_vision_source,
            is_simulated_session=is_simulated_session,
            tail_integrity=resolved_tail,
            upload_eligibility=eligibility.code,
            recording_duration_sec=resolved_duration_s,
            processing_snapshot=processing_snapshot,
            raw_slot_segments=resolved_segments,
            notes=self._notes if self._notes is not None else default_notes,
        )
        manifest_dict = self._pack_zip(manifest)
        # The seekable ZIP writer backpatches local headers and writes the central directory at
        # close. Hash those final bytes in one sequential read.
        packed = self._temp_zip_path.stat()
        zip_size, zip_sha256 = compute_file_sha256(self._temp_zip_path)
        hashed = self._temp_zip_path.stat()
        if (
            not os.path.samestat(packed, hashed)
            or packed.st_size != hashed.st_size
            or hashed.st_size != zip_size
            or packed.st_mtime_ns != hashed.st_mtime_ns
            or packed.st_ctime_ns != hashed.st_ctime_ns
        ):
            raise OSError("Finalized session ZIP changed before publication")
        os.replace(self._temp_zip_path, self._final_zip_path)
        _fsync_path_safely(self._data_root_dir)

        shutil.rmtree(self._partial_dir, ignore_errors=True)
        partial_cleaned = not self._partial_dir.exists()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self._finalized = True
        self._last_summary = BundleFinalizeSummary(
            session_id=self._session_id,
            mode=self._mode,
            zip_path=str(self._final_zip_path),
            zip_size_bytes=zip_size,
            zip_sha256=zip_sha256,
            emg_rows=self._emg_rows_written,
            emg_raw_rows=self._emg_raw_rows_written,
            hand_landmark_rows=self._hand_rows_written,
            event_rows=self._event_rows_written,
            sample_rate_hz=self._sample_rate_hz,
            rate_hint_fps=0 if manifest_rate_hint_fps is None else int(manifest_rate_hint_fps),
            hand_side=hand_side,
            source_kind=emg_source_kind,
            offline_backfill_applied=self._offline_backfill_applied,
            partial_dir_cleaned=partial_cleaned,
            finalize_elapsed_ms=elapsed_ms,
            manifest=manifest_dict,
            quality=quality_dict,
            file_mtime_ns=hashed.st_mtime_ns,
        )
        return self._last_summary

    def _pack_zip(self, manifest: BundleManifest) -> dict[str, Any]:
        descriptors = {descriptor.path: descriptor for descriptor in manifest.files}
        files_to_pack = sorted(
            (path for path in self._partial_dir.iterdir() if path.is_file()
             and path.name != MANIFEST_FILENAME),
            key=lambda path: path.name,
        )
        for path in files_to_pack:
            if path.suffix.lower() in FORBIDDEN_VIDEO_EXTENSIONS:
                raise ValueError(
                    f"Refusing to embed raw video file {path.name!r} inside session ZIP"
                )
            if "\\" in path.name:
                raise ValueError(f"Flat ZIP contract violation: nested entry {path.name!r}")
        missing = descriptors.keys() - {path.name for path in files_to_pack}
        if missing:
            raise FileNotFoundError(f"Missing bundle members: {', '.join(sorted(missing))}")

        # 08 §2.1: Pre-check target volume free space >= 1.2 * staging dir_bytes BEFORE zipping.
        # On insufficient space, NEVER delete self._partial_dir!
        staging_bytes = sum(path.lstat().st_size for path in files_to_pack)
        required_bytes = math.ceil(DISK_PRECHECK_SAFETY_FACTOR * staging_bytes)
        free_bytes = self._get_disk_free_bytes()
        if free_bytes < required_bytes:
            raise InsufficientDiskSpaceError(
                f"磁盘可用空间不足（剩余 {free_bytes} B < 封包所需 1.2x={required_bytes} B，"
                f"临时目录 {staging_bytes} B）。已完整保留未封包数据目录：{self._partial_dir}",
                free_bytes=free_bytes,
                required_bytes=required_bytes,
                staging_bytes=staging_bytes,
                partial_dir=self._partial_dir,
            )

        self._temp_zip_path.unlink(missing_ok=True)
        with self._temp_zip_path.open("x+b") as archive:
            with zipfile.ZipFile(
                archive,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                allowZip64=True,
                compresslevel=self._zip_compresslevel,
            ) as bundle:
                for path in files_to_pack:
                    info = zipfile.ZipInfo.from_file(path, arcname=path.name)
                    info.compress_type = zipfile.ZIP_DEFLATED
                    # ZipInfo.compress_level became public in Python 3.13. ZipFile.write()
                    # uses the same field in 3.12, our minimum supported version.
                    info._compresslevel = self._zip_compresslevel
                    digest = hashlib.sha256()
                    count_rows = path.name in {
                        PRIMARY_FILTERED_EMG_FILENAME,
                        SIDECAR_RAW_EMG_FILENAME,
                        EMG_TIMING_FILENAME,
                        EMG_STATUS_FILENAME,
                        EMG_INTERVALS_FILENAME,
                        EMG_SLOT_GAPS_FILENAME,
                    }
                    line_count = 0
                    use_zip64 = (
                        info.file_size >= zipfile.ZIP64_LIMIT
                        or staging_bytes >= zipfile.ZIP64_LIMIT
                    )
                    with path.open("rb") as source, bundle.open(
                        info, "w", force_zip64=use_zip64
                    ) as entry:
                        while chunk := source.read(_CSV_BUFFER_BYTES):
                            entry.write(chunk)
                            digest.update(chunk)
                            if count_rows:
                                line_count += chunk.count(b"\n")
                    if count_rows and line_count != descriptors[path.name].rows + 1:
                        raise ValueError(f"On-disk row count disagrees with {path.name}")
                    if descriptor := descriptors.get(path.name):
                        descriptor.size_bytes = info.file_size
                        descriptor.sha256 = digest.hexdigest()

                manifest_dict = manifest.to_dict()
                manifest_path = self._partial_dir / MANIFEST_FILENAME
                manifest_path.write_text(
                    json.dumps(manifest_dict, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                bundle.write(manifest_path, arcname=MANIFEST_FILENAME)
            archive.flush()
            os.fsync(archive.fileno())
        return manifest_dict

    def abort(self, *, clean_partial: bool = False) -> None:
        """Close open file handles without finalizing into a `.zip`."""
        if not clean_partial:
            self._finish_rle()
        if self._alignment is not None:
            if clean_partial:
                self._alignment.close()
                self._alignment = None
            else:
                self._flush_hand_buffer()
                self._alignment.flush()
                self._close_recovery_alignment()
        try:
            self._close_csv_handles()
        except OSError:
            _LOG.exception("Could not close all aborted staging files")
        self._discard_emg_buffers()
        self._pending_hand_rows.clear()
        self._pending_event_rows.clear()
        if clean_partial and self._partial_dir.exists():
            shutil.rmtree(self._partial_dir, ignore_errors=True)

    def preserve_partial(self) -> Path:
        """Flush and fsync accepted rows, then close streams without publishing a ZIP."""
        if self._finalized:
            raise RuntimeError("A finalized bundle cannot become recovery material")
        self._ensure_started()
        if self._emg_write_incomplete:
            self._discard_emg_buffers()
        try:
            self._close_staging_streams()
            self._close_recovery_alignment()
        except (OSError, sqlite3.Error):
            # Disk failure may prevent even the final RLE run from being written.
            # Release handles before P4 moves the already persisted prefix.
            try:
                self._close_csv_handles()
            finally:
                if self._alignment is not None:
                    self._alignment.close()
                    self._alignment = None
            raise
        # Also sync files whose streams were already closed by a failed finalize attempt.
        for path in self._partial_dir.iterdir():
            if path.is_file():
                try:
                    with path.open("r+b") as source:
                        _fsync_file_safely(source)
                except OSError:
                    _fsync_path_safely(path)
        return self._partial_dir

    def _close_recovery_alignment(self) -> None:
        if self._alignment is None:
            return
        try:
            if self._mode == "continuous":
                self._alignment.write_recovery_frames(self._partial_dir)
        except OSError:
            # The committed binary spool is still readable if there is no space for a CSV.
            _LOG.exception("Could not materialize recovery landmarks in %s", self._partial_dir)
        finally:
            self._alignment.close()
            self._alignment = None


__all__ = [
    "BUNDLE_FILE_FORMAT",
    "BUNDLE_SCHEMA",
    "BUNDLE_SCHEMA_VERSION",
    "BundleFileDescriptor",
    "BundleFinalizeSummary",
    "BundleManifest",
    "DEFAULT_PRODUCER",
    "DEFAULT_SOURCE",
    "DEFAULT_TIME_BASE",
    "DISK_PRECHECK_SAFETY_FACTOR",
    "EMG_CHANNEL_COUNT",
    "EMG_CSV_COLUMNS",
    "EMG_SLOT_GAPS_FILENAME",
    "EMG_SLOT_GAP_COLUMNS",
    "EMG_SLOT_GAP_REASONS",
    "EMG_TIMING_COLUMNS",
    "EMG_TIMING_FILENAME",
    "EVENTS_FILENAME",
    "FORBIDDEN_VIDEO_EXTENSIONS",
    "HAND_LANDMARKS_FILENAME",
    "InsufficientDiskSpaceError",
    "MANIFEST_FILENAME",
    "PRIMARY_FILTERED_EMG_FILENAME",
    "QUALITY_FILENAME",
    "QUALITY_SCHEMA",
    "QUALITY_SCHEMA_VERSION",
    "QualityReport",
    "SIDECAR_RAW_EMG_FILENAME",
    "SessionBundleWriter",
    "VALID_COLLECTION_MODES",
    "compute_file_sha256",
]
