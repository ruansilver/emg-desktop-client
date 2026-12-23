"""Vision data contracts for camera negotiation, frames, 21-point landmarks, and telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from emg_client.vision.quality import TOTAL_LANDMARKS, CaptureQuality, CaptureQualityState

HAND_LANDMARK_COUNT = TOTAL_LANDMARKS

HAND_LANDMARK_CSV_COLUMNS: tuple[str, ...] = (
    "timestamp",
    *(
        f"lm{idx}_{axis}"
        for idx in range(HAND_LANDMARK_COUNT)
        for axis in ("x", "y", "z")
    ),
)


@dataclass(frozen=True, slots=True)
class CameraNegotiatedProfile:
    """Requested vs negotiated camera hardware profile (REQ-004, DEC-005)."""

    camera_id: str
    device_index: int
    device_path: str | None
    backend_name: str
    requested_width: int
    requested_height: int
    requested_fps: float
    requested_fourcc: str
    actual_width: int
    actual_height: int
    actual_fps: float
    actual_fourcc: str
    is_mjpeg: bool
    open_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class VisionFramePacket:
    """Captured pixels with explicit color order and host observation time (never exposure PTS).

    Source packets borrow their pixels until the next source read. Synchronous consumers
    finish before that read; asynchronous consumers must copy into an exclusively held
    slot. Width/height describe these pixels, never an implied sensor resolution.
    """

    camera_id: str
    seq_num: int
    t_host_mono_ns: int
    timestamp_s: float
    pixels: np.ndarray
    width: int
    height: int
    synthetic_hand_present: bool | None = None
    pixel_format: str = "RGB"


@dataclass(slots=True)
class HandLandmarkFrame:
    """Continuous/discrete MediaPipe 21-point hand landmark frame (aligned with BundleWriter.kt)."""

    camera_id: str
    seq_num: int
    t_host_mono_ns: int
    timestamp_s: float
    hand_detected: bool
    world_landmarks_m: np.ndarray | None
    norm_landmarks_xy: np.ndarray | None
    handedness: str | None
    handedness_score: float | None
    inference_latency_ms: float
    quality: CaptureQuality = field(default_factory=CaptureQuality.no_hand)
    augmented: bool = False
    motion_diagnostics: dict[str, Any] | None = None

    def should_write_csv_row(self) -> bool:
        """Continuous mode writes only finite, non-zero detected 21-point hand frames."""
        if (
            not self.hand_detected
            or self.world_landmarks_m is None
            or self.world_landmarks_m.shape != (HAND_LANDMARK_COUNT, 3)
        ):
            return False
        arr = np.asarray(self.world_landmarks_m, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            return False
        if not np.any(arr != 0.0):
            return False
        return True

    def to_csv_row(self) -> str | None:
        """Format 1 timestamp + 63 mediapipe_world meter coordinates matching BundleWriter.kt."""
        if not self.should_write_csv_row() or self.world_landmarks_m is None:
            return None
        flat = self.world_landmarks_m.reshape(-1)
        parts = [f"{self.timestamp_s:.6f}"]
        parts.extend(f"{float(val):.6f}" for val in flat)
        return ",".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "seq_num": self.seq_num,
            "t_host_mono_ns": self.t_host_mono_ns,
            "timestamp_s": self.timestamp_s,
            "hand_detected": self.hand_detected,
            "world_landmarks_m": (
                self.world_landmarks_m.tolist() if self.world_landmarks_m is not None else None
            ),
            "norm_landmarks_xy": (
                self.norm_landmarks_xy.tolist() if self.norm_landmarks_xy is not None else None
            ),
            "handedness": self.handedness,
            "handedness_score": self.handedness_score,
            "inference_latency_ms": self.inference_latency_ms,
            "quality": self.quality.to_dict(),
            "augmented": self.augmented,
            "motion_diagnostics": self.motion_diagnostics,
        }


@dataclass(slots=True)
class VisionStreamDiagnostics:
    """In-flight decoupled pipeline counters and latency telemetry for P3 vision."""

    camera_id: str = "cam0"
    source_kind: str = "synthetic"
    captured_frames: int = 0
    submitted_frames: int = 0
    preview_published_frames: int = 0
    inferred_frames: int = 0
    tracked_hand_frames: int = 0
    hand_detected_frames: int = 0
    no_hand_frames: int = 0
    skipped_busy_frames: int = 0
    generated_events: int = 0
    enqueued_events: int = 0
    event_queue_drop_overflow: int = 0
    capture_errors: int = 0
    inference_errors: int = 0
    session_start_count: int = 0
    session_stop_count: int = 0
    device_open_count: int = 0
    capture_fps: float = 0.0
    inference_fps: float = 0.0
    last_inference_latency_ms: float = 0.0
    p50_inference_latency_ms: float = 0.0
    p95_inference_latency_ms: float = 0.0
    max_inference_latency_ms: float = 0.0
    active_delegate: str = "cpu"
    latest_quality_state: str = CaptureQualityState.NO_HAND.value
    video_submitted_frames: int = 0
    video_written_frames: int = 0
    video_dropped_frames: int = 0
    video_write_errors: int = 0
    offline_backfilled_frames: int = 0
    offline_backfilled_tracked_frames: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "HAND_LANDMARK_COUNT",
    "HAND_LANDMARK_CSV_COLUMNS",
    "CameraNegotiatedProfile",
    "HandLandmarkFrame",
    "VisionFramePacket",
    "VisionStreamDiagnostics",
]

@dataclass(frozen=True, slots=True)
class VideoRecordingSummary:
    """Conservation and storage accounting summary for a raw video recording session."""

    session_id: str
    camera_id: str
    enabled: bool
    codec_fourcc: str
    container_ext: str
    video_path: str | None
    frames_csv_path: str | None
    width: int
    height: int
    target_fps: float
    submitted_frames: int
    written_frames: int
    dropped_frames: int
    bytes_written: int
    write_errors: int
    peak_queue_depth: int
    finalized: bool
    partial_cleaned: bool
    codec_backend: str = "unknown"
    buffer_bytes: int = 0
    buffer_capacity: int = 0
    buffer_budget_bytes: int = 0
    native_buffer_bytes: int = 0
    encoded_buffer_budget_bytes: int = 0
    peak_encoded_buffer_bytes: int = 0
    peak_encoded_buffer_frames: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



@dataclass(frozen=True, slots=True)
class OfflineBackfillSummary:
    """Summary telemetry for post-capture offline full-frame MediaPipe backfill."""

    session_id: str
    camera_id: str
    video_path: str
    frames_csv_path: str
    output_csv_path: str | None
    total_video_frames: int
    inferred_frames: int
    tracked_hand_frames: int
    no_hand_frames: int
    csv_rows_written: int
    elapsed_ms: float
    active_delegate: str
    completed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
