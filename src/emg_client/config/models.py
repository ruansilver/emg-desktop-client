"""Strongly-typed configuration models and JSON serialization/validation."""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger(__name__)

CONFIG_SCHEMA_VERSION = "1.2.1"

VALID_EMG_SOURCES = {"mock", "ble"}
VALID_VISION_SOURCES = {"synthetic", "opencv"}
VALID_ACCELERATORS = {"auto", "gpu", "cpu"}
VALID_DISCRETE_SUB_MODES = {"fast_transition", "fixed_window"}
VALID_COLLECTION_MODES = {"continuous", "discrete", "emg_only"}
VALID_THEMES = {"light", "dark"}

MIN_HARDWARE_SAMPLE_RATE_HZ = 50
MAX_HARDWARE_SAMPLE_RATE_HZ = 4000
MIN_TARGET_SAMPLE_RATE_HZ = 20
MAX_TARGET_SAMPLE_RATE_HZ = 4000
MIN_VISION_TARGET_FPS = 15
MAX_VISION_TARGET_FPS = 120
MIN_GUI_WAVEFORM_REFRESH_HZ = 15
MAX_GUI_WAVEFORM_REFRESH_HZ = 60
DISCRETE_MAX_SESSION_DURATION_SEC = 1800

_LEGACY_EMG_FACTORY_DEFAULTS = {
    "sample_rate_hz": 1000,
    "target_sample_rate_hz": 500,
    "bandpass_low_hz": 20.0,
    "bandpass_high_hz": 200.0,
    "reorder_window_seconds": 1.0,
}


class ConfigValidationError(ValueError):
    """Raised when configuration values violate domain constraints."""


@dataclass(frozen=True, slots=True)
class EmgResamplerConfig:
    """Configuration for the standardized EMG time grid (1.2.1 V5 slot-direct 1:1 default)."""

    enabled: bool = True
    algorithm: str = "grid_polyphase_fir"
    target_sample_rate_hz: int = 1000
    allow_static_upsampling: bool = False
    n_half: int = 12
    kaiser_beta: float = 7.0
    cutoff_ratio: float = 0.45
    max_interp_gap_ms: float = 5.0
    filter_reset_gap_ms: float = 10.0
    prefill_mode: str = "linear"

    def validate(self, hardware_sample_rate_hz: int) -> None:
        for name in ("enabled", "allow_static_upsampling"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigValidationError(f"emg.resampler.{name} must be a boolean")
        if not self.enabled:
            raise ConfigValidationError(
                "emg.resampler.enabled must be True in 1.2.1 (formal passthrough is removed)"
            )
        if self.allow_static_upsampling:
            raise ConfigValidationError(
                "emg.resampler.allow_static_upsampling is prohibited in 1.2.1 (DEC-012)"
            )
        if self.algorithm != "grid_polyphase_fir" or self.prefill_mode != "linear":
            raise ConfigValidationError(
                "emg.resampler requires grid_polyphase_fir and linear prefill"
            )
        for name, low, high in (
            ("target_sample_rate_hz", MIN_TARGET_SAMPLE_RATE_HZ, MAX_TARGET_SAMPLE_RATE_HZ),
            ("n_half", 8, 16),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ConfigValidationError(
                    f"emg.resampler.{name} must be an integer in [{low}, {high}]"
                )
        for name, low, high in (
            ("kaiser_beta", 5.0, 9.0),
            ("max_interp_gap_ms", 1.0, 8.0),
            ("filter_reset_gap_ms", 2.0, 100.0),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not low <= value <= high:
                raise ConfigValidationError(f"emg.resampler.{name} must be in [{low}, {high}]")
        if type(self.cutoff_ratio) not in (int, float) or not 0.35 < self.cutoff_ratio <= 0.49:
            raise ConfigValidationError("emg.resampler.cutoff_ratio must be in (0.35, 0.49]")
        if self.target_sample_rate_hz > hardware_sample_rate_hz:
            raise ConfigValidationError(
                "emg.resampler.target_sample_rate_hz cannot exceed hardware sample_rate_hz "
                "(upsampling is prohibited in 1.2.1)"
            )


LOCKED_SESSION_EMG_FIELDS = (
    "sample_rate_hz", "tick_unit", "source_kind", "target_device_id", "rate_window_seconds",
    "reorder_window_seconds",
    "resampler.enabled", "resampler.algorithm", "resampler.target_sample_rate_hz",
    "resampler.allow_static_upsampling", "resampler.n_half", "resampler.kaiser_beta",
    "resampler.cutoff_ratio", "resampler.max_interp_gap_ms", "resampler.filter_reset_gap_ms",
)


def changed_locked_session_emg_fields(before: EmgConfig, after: EmgConfig) -> tuple[str, ...]:
    """Return the locked field paths that differ between two complete configurations."""
    changed = []
    for path in LOCKED_SESSION_EMG_FIELDS:
        section, dot, name = path.partition(".")
        old = getattr(getattr(before, section), name) if dot else getattr(before, section)
        new = getattr(getattr(after, section), name) if dot else getattr(after, section)
        if old != new:
            changed.append(path)
    return tuple(changed)


@dataclass(slots=True)
class EmgConfig:
    """Configuration for P2 EMG acquisition and real-time preprocessing."""

    source_kind: str = "mock"
    sample_rate_hz: int = 1000
    channels: int = 16
    target_device_id: str | None = None
    bluez_adapter: str | None = None
    tick_unit: str = "us"
    bandpass_low_hz: float = 20.0
    bandpass_high_hz: float = 450.0
    bandpass_order: int = 4
    notch_freq_hz: float = 50.0
    notch_q: float = 30.0
    enable_bandpass: bool = True
    enable_notch: bool = False
    enable_rectify: bool = False
    enable_normalize: bool = False
    notch_strategy: str | None = "none"
    rectify_mode: str | None = None
    resampler: EmgResamplerConfig = field(default_factory=EmgResamplerConfig)
    segment_reset_mode: str = "steady_init"
    rate_window_seconds: float = 0.5
    reorder_window_seconds: float = 0.15
    warmup_seconds: float | None = None
    comb_exclude_highcut_edge: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.resampler, dict):
            try:
                self.resampler = EmgResamplerConfig(**self.resampler)
            except TypeError as exc:
                raise ConfigValidationError(f"Invalid emg.resampler fields: {exc}") from exc
        elif not isinstance(self.resampler, EmgResamplerConfig):
            raise ConfigValidationError("emg.resampler must be an object")

    @property
    def reorder_dedup_supported(self) -> bool:
        return True

    @property
    def reorder_mode(self) -> str:
        return "active" if self.reorder_window_seconds > 0 else "zero_delay_dedup"

    @property
    def effective_sample_rate_hz(self) -> int:
        if self.resampler.enabled:
            return self.resampler.target_sample_rate_hz
        return self.sample_rate_hz

    def validate(self) -> None:
        if self.bluez_adapter is not None and (
            not isinstance(self.bluez_adapter, str)
            or not re.fullmatch(r"hci\d+", self.bluez_adapter)
        ):
            raise ConfigValidationError("emg.bluez_adapter must be null or an hciN name")
        if self.tick_unit != "us":
            raise ConfigValidationError("emg.tick_unit must be 'us' for pure V5 protocol")
        if self.source_kind not in VALID_EMG_SOURCES:
            raise ConfigValidationError(
                f"Invalid emg.source_kind={self.source_kind!r}; expected one of {VALID_EMG_SOURCES}"
            )
        if (
            type(self.sample_rate_hz) is not int
            or not MIN_HARDWARE_SAMPLE_RATE_HZ <= self.sample_rate_hz <= MAX_HARDWARE_SAMPLE_RATE_HZ
        ):
            raise ConfigValidationError(
                f"emg.sample_rate_hz must be between {MIN_HARDWARE_SAMPLE_RATE_HZ} and "
                f"{MAX_HARDWARE_SAMPLE_RATE_HZ} Hz, got {self.sample_rate_hz}"
            )
        if self.channels != 16:
            raise ConfigValidationError(f"emg.channels must be 16, got {self.channels}")
        if (type(self.reorder_window_seconds) not in (int, float)
                or not math.isfinite(self.reorder_window_seconds)
                or not 0.0 <= self.reorder_window_seconds <= 0.5):
            raise ConfigValidationError("emg.reorder_window_seconds must be finite in [0.0, 0.5]")
        self.resampler.validate(self.sample_rate_hz)
        if self.segment_reset_mode not in ("steady_init", "zero"):
            raise ConfigValidationError("Invalid emg.segment_reset_mode")
        if self.warmup_seconds is not None and (
            type(self.warmup_seconds) not in (int, float)
            or not math.isfinite(self.warmup_seconds * float(self.effective_sample_rate_hz))
            or self.warmup_seconds < 0.0
        ):
            raise ConfigValidationError("emg.warmup_seconds must yield a finite nonnegative count")
        if type(self.comb_exclude_highcut_edge) is not bool:
            raise ConfigValidationError("emg.comb_exclude_highcut_edge must be a boolean")
        if (
            type(self.rate_window_seconds) not in (int, float)
            or not 0.25 <= self.rate_window_seconds <= 2.0
        ):
            raise ConfigValidationError("emg.rate_window_seconds must be in [0.25, 2.0]")

        nyquist_limit = self.effective_sample_rate_hz / 2.0 - 5.0
        if (
            isinstance(self.bandpass_low_hz, bool)
            or isinstance(self.bandpass_high_hz, bool)
            or not isinstance(self.bandpass_low_hz, (int, float))
            or not isinstance(self.bandpass_high_hz, (int, float))
            or not (math.isfinite(self.bandpass_low_hz) and math.isfinite(self.bandpass_high_hz))
        ):
            raise ConfigValidationError(
                f"Invalid bandpass range ({self.bandpass_low_hz}, {self.bandpass_high_hz})"
            )
        if self.enable_bandpass:
            if not (0.1 <= self.bandpass_low_hz < self.bandpass_high_hz <= nyquist_limit):
                raise ConfigValidationError(
                    f"Invalid bandpass range ({self.bandpass_low_hz}, {self.bandpass_high_hz}) "
                    f"for Nyquist limit={nyquist_limit} Hz"
                )
        elif not (0.0 < self.bandpass_low_hz < self.bandpass_high_hz):
            raise ConfigValidationError(
                f"Invalid bandpass range ({self.bandpass_low_hz}, {self.bandpass_high_hz})"
            )
        if not (1 <= self.bandpass_order <= 10):
            raise ConfigValidationError(
                f"emg.bandpass_order must be between 1 and 10, got {self.bandpass_order}"
            )
        if self.notch_strategy not in (None, "none", "single", "comb"):
            raise ConfigValidationError("Invalid EMG notch strategy")
        notch_active = (self.notch_strategy or ("comb" if self.enable_notch else "none")) != "none"
        if not (math.isfinite(self.notch_freq_hz) and self.notch_freq_hz >= 1.0) or (
            notch_active and self.notch_freq_hz > nyquist_limit
        ):
            raise ConfigValidationError(f"Invalid emg.notch_freq_hz: {self.notch_freq_hz}")
        if self.rectify_mode not in {None, "none", "full_wave", "rms"}:
            raise ConfigValidationError("Invalid EMG rectification mode")
        if self.notch_q <= 0.0:
            raise ConfigValidationError(f"emg.notch_q must be positive, got {self.notch_q}")


@dataclass(slots=True)
class VisionConfig:
    """Configuration for P3 single-camera capture and real-time MediaPipe pipeline (DEC-022)."""

    source_kind: str = "synthetic"
    camera_id: str = "cam0"
    device_index: int = 0
    device_path: str | None = None
    width: int = 1920
    height: int = 1080
    target_fps: int = 30
    prefer_mjpeg: bool = True
    mediapipe_workers: int = 1
    preview_max_width: int = 960
    preview_max_height: int = 540
    inference_max_width: int = 640
    inference_max_height: int = 640
    idle_preview_fps: int = 30
    recording_buffer_bytes: int = 192 * 1024 * 1024
    accelerator_preference: str = "auto"
    model_asset_path: str | None = None
    shm_preview_name: str = "emg_vision_preview_v1"
    record_raw_video: bool = False
    offline_full_frame_backfill: bool = False
    enable_augmentation_hook: bool = False

    def validate(self) -> None:
        if self.source_kind not in VALID_VISION_SOURCES:
            raise ConfigValidationError(
                f"Invalid vision.source_kind={self.source_kind!r}; "
                f"expected one of {VALID_VISION_SOURCES}"
            )
        if not self.camera_id.strip():
            raise ConfigValidationError("vision.camera_id must not be empty")
        if self.device_index < 0:
            raise ConfigValidationError(
                f"vision.device_index must be >= 0, got {self.device_index}"
            )
        if self.width <= 0 or self.height <= 0:
            raise ConfigValidationError(
                f"vision resolution must be positive, got {self.width}x{self.height}"
            )
        if (
            type(self.target_fps) is not int
            or not (MIN_VISION_TARGET_FPS <= self.target_fps <= MAX_VISION_TARGET_FPS)
        ):
            raise ConfigValidationError(
                f"vision.target_fps must be between {MIN_VISION_TARGET_FPS} and "
                f"{MAX_VISION_TARGET_FPS} Hz, got {self.target_fps}"
            )
        for name in ("preview_max_width", "preview_max_height", "inference_max_width",
                     "inference_max_height", "recording_buffer_bytes"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigValidationError(f"vision.{name} must be a positive integer")
        if not 1 <= self.idle_preview_fps <= 120:
            raise ConfigValidationError("vision.idle_preview_fps must be between 1 and 120")
        if self.mediapipe_workers < 1:
            raise ConfigValidationError(
                f"vision.mediapipe_workers must be >= 1, got {self.mediapipe_workers}"
            )
        if self.accelerator_preference not in VALID_ACCELERATORS:
            raise ConfigValidationError(
                f"Invalid vision.accelerator_preference={self.accelerator_preference!r}"
            )
        if not self.shm_preview_name.strip():
            raise ConfigValidationError("vision.shm_preview_name must not be empty")


@dataclass(slots=True)
class GestureLabelItem:
    """Single discrete gesture label definition with optional local image/GIF asset."""

    code: int
    name: str
    asset_path: str | None = None

    def validate(self) -> None:
        if self.code < 0:
            raise ConfigValidationError(f"GestureLabelItem.code must be >= 0, got {self.code}")
        if not self.name.strip():
            raise ConfigValidationError("GestureLabelItem.name must not be empty")


def _default_gesture_labels() -> list[GestureLabelItem]:
    return [
        GestureLabelItem(code=0, name="无"),
        GestureLabelItem(code=1, name="左"),
        GestureLabelItem(code=2, name="右"),
        GestureLabelItem(code=3, name="前"),
        GestureLabelItem(code=4, name="后"),
    ]


MOTION_CONFIG_FIELDS = (
    "motion_mode", "finger_motion_on", "finger_motion_off", "image_motion_on", "image_motion_off",
    "min_motion_duration_ms", "min_still_duration_ms", "motion_ema_tau_s",
    "max_tracking_gap_ms", "finger_z_weight", "image_z_weight",
)


@dataclass(slots=True)
class DiscreteCollectionConfig:
    """Configuration for discrete gesture state machine (DEC-001) and session bounds (CTX-008)."""

    sub_mode: str = "fast_transition"
    motion_mode: str = "finger_wrist"
    finger_motion_on: float = 0.067
    finger_motion_off: float = 0.036
    image_motion_on: float = 0.15
    image_motion_off: float = 0.08
    min_motion_duration_ms: float = 80.0
    min_still_duration_ms: float = 50.0
    motion_ema_tau_s: float = -(1.0 / 30.0) / math.log(0.7)
    max_tracking_gap_ms: float = 250.0
    finger_z_weight: float = 0.5
    image_z_weight: float = 0.25
    start_pause_sec: float = 1.0
    prepare_countdown_sec: float = 3.0
    action_window_sec: float = 3.0
    fast_transition_delay_sec: float = 0.5
    max_actions_per_session: int = 20
    max_session_duration_sec: int = 300
    enable_augmentation_hook: bool = False
    labels: list[GestureLabelItem] = field(default_factory=_default_gesture_labels)

    def motion_settings(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in MOTION_CONFIG_FIELDS}

    def with_motion_settings(self, values: dict[str, Any]) -> DiscreteCollectionConfig:
        if set(values) - set(MOTION_CONFIG_FIELDS):
            raise ConfigValidationError("Unknown motion parameter")
        config = replace(self, **values)
        config.validate()
        return config

    @staticmethod
    def compute_max_schedulable_actions(
        *,
        sub_mode: str,
        max_session_duration_sec: int,
        start_pause_sec: float,
        prepare_countdown_sec: float,
        action_window_sec: float,
        fast_transition_delay_sec: float = 0.0,
    ) -> int:
        """Compute maximum schedulable trials under current timing parameters (04 §5.2)."""
        per_trial = float(prepare_countdown_sec) + float(action_window_sec)
        if sub_mode == "fast_transition":
            per_trial += float(fast_transition_delay_sec)
        usable = float(max_session_duration_sec) - float(start_pause_sec)
        if per_trial <= 0.0 or usable < 0.0:
            return 0
        return max(0, int(math.floor((usable + 1e-9) / per_trial)))

    @property
    def max_schedulable_actions(self) -> int:
        return self.compute_max_schedulable_actions(
            sub_mode=self.sub_mode,
            max_session_duration_sec=self.max_session_duration_sec,
            start_pause_sec=self.start_pause_sec,
            prepare_countdown_sec=self.prepare_countdown_sec,
            action_window_sec=self.action_window_sec,
            fast_transition_delay_sec=self.fast_transition_delay_sec,
        )

    def validate(self) -> None:
        if self.motion_mode not in {"finger_wrist", "whole_hand"}:
            raise ConfigValidationError("discrete.motion_mode must be finger_wrist or whole_hand")
        for prefix in ("finger", "image"):
            on, off = getattr(self, f"{prefix}_motion_on"), getattr(self, f"{prefix}_motion_off")
            if not (math.isfinite(on) and math.isfinite(off) and 0.001 <= off < on <= 10
                    and math.isclose(on, round(on, 3), abs_tol=1e-10)
                    and math.isclose(off, round(off, 3), abs_tol=1e-10)):
                raise ConfigValidationError(
                    f"{prefix} motion thresholds require 0.001 <= off < on <= 10, 3 decimals"
                )
        for key, low, high in (
            ("min_motion_duration_ms", 1, 2000), ("min_still_duration_ms", 1, 2000),
            ("motion_ema_tau_s", 0.001, 2), ("max_tracking_gap_ms", 50, 2000),
            ("finger_z_weight", 0, 2), ("image_z_weight", 0, 2),
        ):
            value = getattr(self, key)
            if isinstance(value, bool) or not math.isfinite(value) or not low <= value <= high:
                raise ConfigValidationError(f"discrete.{key} must be in {low}..{high}")
        if self.sub_mode not in VALID_DISCRETE_SUB_MODES:
            raise ConfigValidationError(
                f"Invalid discrete.sub_mode={self.sub_mode!r}; "
                f"expected one of {VALID_DISCRETE_SUB_MODES}"
            )
        if self.start_pause_sec <= 0 or self.prepare_countdown_sec <= 0:
            raise ConfigValidationError("discrete pause and countdown durations must be > 0")
        if self.action_window_sec <= 0 or self.fast_transition_delay_sec < 0:
            raise ConfigValidationError("discrete action_window_sec must be > 0")
        if (
            type(self.max_session_duration_sec) is not int
            or not (1 <= self.max_session_duration_sec <= DISCRETE_MAX_SESSION_DURATION_SEC)
        ):
            raise ConfigValidationError(
                f"discrete.max_session_duration_sec must be in "
                f"1..{DISCRETE_MAX_SESSION_DURATION_SEC}s, got {self.max_session_duration_sec}"
            )
        max_schedulable = self.max_schedulable_actions
        if max_schedulable < 1:
            raise ConfigValidationError(
                f"discrete.max_session_duration_sec={self.max_session_duration_sec}s cannot fit "
                "even 1 trial under current timing parameters"
            )
        if (
            type(self.max_actions_per_session) is not int
            or not (1 <= self.max_actions_per_session <= max_schedulable)
        ):
            raise ConfigValidationError(
                f"discrete.max_actions_per_session must be in 1..{max_schedulable} "
                f"for current session timing, got {self.max_actions_per_session}"
            )
        if not self.labels:
            raise ConfigValidationError("discrete.labels must contain at least one gesture label")
        for item in self.labels:
            item.validate()


@dataclass(slots=True)
class GarbageCollectionConfig:
    """Configuration for local storage quota and garbage collection rules (DEC-009)."""

    clean_partial_on_startup: bool = True
    clean_expired_logs_on_startup: bool = True
    log_retention_days: int = 7
    storage_quota_gib: float = 50.0
    auto_clean_uploaded_cache: bool = False
    auto_clean_raw_video_days: int | None = None

    def validate(self) -> None:
        if self.log_retention_days < 1:
            raise ConfigValidationError("gc.log_retention_days must be >= 1")
        if self.storage_quota_gib <= 0:
            raise ConfigValidationError("gc.storage_quota_gib must be > 0")
        if self.auto_clean_raw_video_days is not None and self.auto_clean_raw_video_days < 1:
            raise ConfigValidationError("gc.auto_clean_raw_video_days must be >= 1 when enabled")


@dataclass(slots=True)
class GuiConfig:
    """Configuration for GUI theme (DEC-004) and monitoring refresh policy (DEC-021)."""

    theme: str = "light"
    waveform_refresh_hz: int = 30
    preview_unthrottled: bool = False

    def validate(self) -> None:
        if self.theme not in VALID_THEMES:
            raise ConfigValidationError(
                f"Invalid gui.theme={self.theme!r}; expected one of {VALID_THEMES}"
            )
        if (
            type(self.waveform_refresh_hz) is not int
            or not (MIN_GUI_WAVEFORM_REFRESH_HZ <= self.waveform_refresh_hz
                    <= MAX_GUI_WAVEFORM_REFRESH_HZ)
        ):
            raise ConfigValidationError(
                f"gui.waveform_refresh_hz must be in "
                f"{MIN_GUI_WAVEFORM_REFRESH_HZ}..{MAX_GUI_WAVEFORM_REFRESH_HZ}, "
                f"got {self.waveform_refresh_hz}"
            )
        if not isinstance(self.preview_unthrottled, bool):
            raise ConfigValidationError("gui.preview_unthrottled must be a boolean")


@dataclass(slots=True)
class CloudPlatformConfig:
    """Configuration for EMG Data Management Platform integration (DEC-003)."""

    base_url: str = "https://oemg.ruansilver.com/api/v1"
    source: str = "desktop"
    chunk_size_bytes: int = 5 * 1024 * 1024
    freeze_upload_during_collection: bool = True
    device_label: str = "desktop-client-01"
    max_concurrent_uploads: int = 5

    def validate(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise ConfigValidationError(
                f"cloud.base_url must start with http:// or https://, got {self.base_url!r}"
            )
        if self.source != "desktop":
            raise ConfigValidationError(
                f"cloud.source must be 'desktop' per DEC-003, got {self.source!r}"
            )
        if self.chunk_size_bytes < 64 * 1024:
            raise ConfigValidationError("cloud.chunk_size_bytes must be >= 64 KiB")
        if (type(self.max_concurrent_uploads) is not int
                or not 1 <= self.max_concurrent_uploads <= 10):
            raise ConfigValidationError(
                "cloud.max_concurrent_uploads must be an integer in [1, 10]"
            )
        if not self.device_label.strip():
            raise ConfigValidationError("cloud.device_label must not be empty")


@dataclass(slots=True)
class AppConfig:
    """Top-level application configuration across all 4 processes."""

    emg: EmgConfig = field(default_factory=EmgConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    discrete: DiscreteCollectionConfig = field(default_factory=DiscreteCollectionConfig)
    gc: GarbageCollectionConfig = field(default_factory=GarbageCollectionConfig)
    gui: GuiConfig = field(default_factory=GuiConfig)
    cloud: CloudPlatformConfig = field(default_factory=CloudPlatformConfig)
    data_root_dir: str = "sessions"
    collection_mode: str = "continuous"
    emg_only_auto_resume_on_disconnect: bool = False
    config_schema_version: str = CONFIG_SCHEMA_VERSION

    @property
    def effective_auto_resume_on_disconnect(self) -> bool:
        """Auto-resume on BLE disconnect is strictly restricted to emg_only mode (DEC-026)."""
        return (
            self.collection_mode == "emg_only"
            and bool(self.emg_only_auto_resume_on_disconnect)
        )

    def validate(self) -> None:
        self.emg.validate()
        self.vision.validate()
        self.discrete.validate()
        self.gc.validate()
        self.gui.validate()
        self.cloud.validate()
        if not self.data_root_dir.strip():
            raise ConfigValidationError("data_root_dir must not be empty")
        if self.collection_mode not in VALID_COLLECTION_MODES:
            raise ConfigValidationError(
                f"Invalid collection_mode={self.collection_mode!r}; "
                f"expected one of {sorted(VALID_COLLECTION_MODES)}"
            )
        if not isinstance(self.emg_only_auto_resume_on_disconnect, bool):
            raise ConfigValidationError("emg_only_auto_resume_on_disconnect must be a boolean")
        if self.emg_only_auto_resume_on_disconnect and self.collection_mode != "emg_only":
            raise ConfigValidationError(
                "emg_only_auto_resume_on_disconnect is only allowed when "
                "collection_mode == 'emg_only' (DEC-026)"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AppConfig:
        is_legacy_schema = raw.get("config_schema_version") != CONFIG_SCHEMA_VERSION

        emg_raw = dict(raw.get("emg", {}))
        legacy_pre_v11 = is_legacy_schema and "resampler" not in emg_raw
        if legacy_pre_v11 and emg_raw.get("enable_notch") and emg_raw.get("notch_strategy") is None:
            emg_raw.setdefault("notch_strategy", None)
        upsampling_clamped = False
        if is_legacy_schema:
            upsampling_clamped = cls._migrate_legacy_emg_dict(
                emg_raw, legacy_pre_v11=legacy_pre_v11
            )
        emg = EmgConfig(**emg_raw)
        migrate_filters = legacy_pre_v11 or upsampling_clamped
        if migrate_filters:
            cls._migrate_emg_bandpass(emg)

        vision_raw = dict(raw.get("vision", {}))
        if is_legacy_schema:
            cls._migrate_legacy_vision_dict(vision_raw)
        vision = VisionConfig(**vision_raw)

        discrete_raw = dict(raw.get("discrete", {}))
        labels_raw = discrete_raw.pop("labels", None)
        if labels_raw is not None:
            labels = [
                item if isinstance(item, GestureLabelItem) else GestureLabelItem(**item)
                for item in labels_raw
            ]
            discrete = DiscreteCollectionConfig(labels=labels, **discrete_raw)
        else:
            discrete = DiscreteCollectionConfig(**discrete_raw)
        if is_legacy_schema:
            cls._migrate_legacy_discrete(discrete)

        gc = GarbageCollectionConfig(**raw.get("gc", {}))

        gui_raw = dict(raw.get("gui", {}))
        if is_legacy_schema:
            cls._migrate_legacy_gui_dict(gui_raw)
        gui = GuiConfig(**gui_raw)

        cloud = CloudPlatformConfig(**raw.get("cloud", {}))
        data_root_dir = raw.get("data_root_dir", "sessions")
        collection_mode = raw.get("collection_mode", "continuous")
        emg_only_auto_resume = raw.get("emg_only_auto_resume_on_disconnect", False)

        cfg = cls(
            emg=emg,
            vision=vision,
            discrete=discrete,
            gc=gc,
            gui=gui,
            cloud=cloud,
            data_root_dir=data_root_dir,
            collection_mode=collection_mode,
            emg_only_auto_resume_on_disconnect=emg_only_auto_resume,
            config_schema_version=CONFIG_SCHEMA_VERSION,
        )
        if is_legacy_schema:
            limit = emg.effective_sample_rate_hz / 2.0 - 5.0
            bandpass = migrate_filters and emg.enable_bandpass and emg.bandpass_low_hz >= limit
            timing = discrete.max_schedulable_actions == 0
            if bandpass or timing:
                raise LegacyConfigConflict(
                    cfg, bandpass_limit=limit if bandpass else None, timing=timing,
                    old_grid=raw["emg"]["resampler"]["target_sample_rate_hz"]
                    if upsampling_clamped else None,
                )
        cfg.validate()
        return cfg

    @staticmethod
    def _migrate_legacy_emg_dict(emg_raw: dict[str, Any], *, legacy_pre_v11: bool) -> bool:
        """Non-destructive migration from 1.0/1.1 configs to 1.2.1+ constraints.

        Explicit user overrides within legal 1.2.1 bounds are never overwritten;
        legacy values that were legal in 1.0/1.1 but tightened or prohibited in 1.2.1
        (tick_unit='ms', reorder_window_seconds in (0.5, 5.0], allow_static_upsampling=True,
        target_sample_rate_hz > sample_rate_hz) are migrated/clamped cleanly.

        Returns True when legacy static upsampling target_sample_rate_hz was clamped down.
        """
        if emg_raw.get("tick_unit") == "ms":
            emg_raw["tick_unit"] = "us"
            _LOGGER.info("Migrated legacy emg.tick_unit from 'ms' to 'us' for pure V5 protocol")

        raw_rw = emg_raw.get("reorder_window_seconds")
        if raw_rw == _LEGACY_EMG_FACTORY_DEFAULTS["reorder_window_seconds"]:
            emg_raw["reorder_window_seconds"] = 0.15
            _LOGGER.info(
                "Migrated legacy default reorder_window_seconds from 1.0s to 0.15s (DEC-017)"
            )
        elif (
            type(raw_rw) in (int, float)
            and math.isfinite(raw_rw)
            and 0.5 < raw_rw <= 5.0
        ):
            emg_raw["reorder_window_seconds"] = 0.5
            _LOGGER.info(
                "Clamped legacy custom reorder_window_seconds from %.3fs to 0.5s (DEC-017)",
                float(raw_rw),
            )

        hw_fs = emg_raw.get("sample_rate_hz", 1000)
        if not isinstance(hw_fs, int) or isinstance(hw_fs, bool):
            return False

        if legacy_pre_v11:
            # 1.0.x config had no resampler section: default to 1:1 up to 1000 Hz (or hw_fs if
            # explicit filter cutoffs exceed 1000 Hz Nyquist), never leaving resampler disabled.
            target_fs = min(1000, hw_fs)
            if "bandpass_high_hz" in emg_raw or "notch_freq_hz" in emg_raw:
                nyq_1000 = target_fs / 2.0 - 5.0
                bp_high = emg_raw.get("bandpass_high_hz", 450.0)
                notch_f = emg_raw.get("notch_freq_hz", 50.0)
                notch_active = (
                    emg_raw.get("notch_strategy")
                    or ("comb" if emg_raw.get("enable_notch") else "none")
                ) != "none"
                if (
                    (isinstance(bp_high, (int, float)) and bp_high > nyq_1000)
                    or (notch_active and isinstance(notch_f, (int, float)) and notch_f > nyq_1000)
                ) and hw_fs > target_fs:
                    target_fs = hw_fs
            emg_raw["resampler"] = {"enabled": True, "target_sample_rate_hz": target_fs}
            if "bandpass_high_hz" not in emg_raw and target_fs < 1000:
                emg_raw["bandpass_high_hz"] = min(450.0, target_fs / 2.0 - 5.0)
            return False

        raw_resampler = emg_raw.get("resampler")
        if not isinstance(raw_resampler, dict):
            return False
        resampler_dict = dict(raw_resampler)

        if resampler_dict.get("allow_static_upsampling") is True:
            resampler_dict["allow_static_upsampling"] = False
            _LOGGER.info(
                "Migrated legacy emg.resampler.allow_static_upsampling from True to False (DEC-012)"
            )

        # Legacy passthrough (enabled=False) migrates to lossless 1:1 V5 slot-direct grid.
        if resampler_dict.get("enabled") is False:
            resampler_dict["enabled"] = True
            resampler_dict["target_sample_rate_hz"] = hw_fs
            resampler_dict["allow_static_upsampling"] = False
            emg_raw["resampler"] = resampler_dict
            _LOGGER.info(
                "Migrated legacy passthrough resampler to 1:1 slot-direct grid",
                extra={"target_sample_rate_hz": hw_fs},
            )
            return False

        legacy_target = resampler_dict.get("target_sample_rate_hz")
        upsampling_clamped = False
        if (
            isinstance(legacy_target, int)
            and not isinstance(legacy_target, bool)
            and legacy_target > hw_fs
        ):
            resampler_dict["target_sample_rate_hz"] = hw_fs
            upsampling_clamped = True
            _LOGGER.info(
                "Clamped legacy upsampling target_sample_rate_hz from %d to %d Hz (DEC-012)",
                legacy_target,
                hw_fs,
            )
            legacy_target = hw_fs

        # Exact match of untouched 1.1.x factory defaults (1000 Hz -> 500 Hz grid, 20-200 Hz).
        legacy_bp_low = emg_raw.get("bandpass_low_hz", 20.0)
        legacy_bp_high = emg_raw.get("bandpass_high_hz")
        if (
            hw_fs == _LEGACY_EMG_FACTORY_DEFAULTS["sample_rate_hz"]
            and legacy_target == _LEGACY_EMG_FACTORY_DEFAULTS["target_sample_rate_hz"]
            and legacy_bp_low == _LEGACY_EMG_FACTORY_DEFAULTS["bandpass_low_hz"]
            and legacy_bp_high == _LEGACY_EMG_FACTORY_DEFAULTS["bandpass_high_hz"]
            and resampler_dict.get("enabled", True) is True
        ):
            resampler_dict["target_sample_rate_hz"] = 1000
            emg_raw["resampler"] = resampler_dict
            emg_raw["bandpass_high_hz"] = 450.0
            _LOGGER.info(
                "Migrated untouched 1.1.x EMG defaults (500Hz/200Hz) to 1.2.1 (1000Hz/450Hz)"
            )
            return False

        # If a legacy config specified a custom low target_sample_rate_hz without bandpass_high_hz,
        # avoid failing Nyquist with the new 450 Hz default.
        if (
            "bandpass_high_hz" not in emg_raw
            and isinstance(legacy_target, int)
            and not isinstance(legacy_target, bool)
            and legacy_target < 1000
        ):
            emg_raw["bandpass_high_hz"] = min(200.0, legacy_target / 2.0 - 5.0)
        emg_raw["resampler"] = resampler_dict
        return upsampling_clamped

    @staticmethod
    def _migrate_legacy_vision_dict(vision_raw: dict[str, Any]) -> None:
        if vision_raw.get("target_fps") == 60:
            vision_raw["target_fps"] = 30
            _LOGGER.info("Migrated legacy default vision.target_fps from 60 to 30 (DEC-022)")
        record_raw = bool(vision_raw.get("record_raw_video", False))
        if not record_raw and vision_raw.get("offline_full_frame_backfill") is True:
            vision_raw["offline_full_frame_backfill"] = False
            _LOGGER.info(
                "Migrated legacy default vision.offline_full_frame_backfill to False (DEC-022)"
            )
        if not record_raw and vision_raw.get("mediapipe_workers") == 2:
            vision_raw["mediapipe_workers"] = 1

    @staticmethod
    def _migrate_legacy_gui_dict(gui_raw: dict[str, Any]) -> None:
        hz = gui_raw.get("waveform_refresh_hz")
        if hz == 60 and gui_raw.get("preview_unthrottled", True) is True:
            gui_raw["waveform_refresh_hz"] = 30
            gui_raw["preview_unthrottled"] = False
            _LOGGER.info(
                "Migrated legacy default GUI refresh (60Hz/unthrottled) to 30Hz/throttled (DEC-021)"
            )
        elif type(hz) is int and MAX_GUI_WAVEFORM_REFRESH_HZ < hz <= 120:
            gui_raw["waveform_refresh_hz"] = MAX_GUI_WAVEFORM_REFRESH_HZ
            _LOGGER.info(
                "Clamped legacy gui.waveform_refresh_hz from %d to %d Hz (DEC-021)",
                hz,
                MAX_GUI_WAVEFORM_REFRESH_HZ,
            )

    @staticmethod
    def _migrate_legacy_discrete(discrete: DiscreteCollectionConfig) -> None:
        max_sched = discrete.max_schedulable_actions
        if (
            max_sched >= 1
            and type(discrete.max_actions_per_session) is int
            and max_sched < discrete.max_actions_per_session <= 20
        ):
            old_max = discrete.max_actions_per_session
            discrete.max_actions_per_session = max_sched
            _LOGGER.info(
                "Clamped legacy discrete.max_actions_per_session from %d to %d "
                "for max_session_duration_sec=%ds",
                old_max,
                max_sched,
                discrete.max_session_duration_sec,
            )

    @staticmethod
    def _migrate_emg_bandpass(emg: EmgConfig) -> None:
        nyquist_limit = emg.effective_sample_rate_hz / 2.0 - 5.0
        notch = emg.notch_strategy or ("comb" if emg.enable_notch else "none")
        high = min(emg.bandpass_high_hz, emg.effective_sample_rate_hz * 0.45)
        if (
            (emg.enable_bandpass and emg.bandpass_low_hz >= nyquist_limit)
            or (notch != "none" and emg.notch_freq_hz > nyquist_limit)
            or (
                notch == "comb"
                and emg.enable_bandpass
                and emg.bandpass_high_hz > nyquist_limit
                and emg.notch_freq_hz > high
            )
        ) and emg.sample_rate_hz > emg.effective_sample_rate_hz:
            # Retain explicit legacy frequency settings via 1:1 hardware slot-direct grid.
            emg.resampler = replace(
                emg.resampler, enabled=True, target_sample_rate_hz=emg.sample_rate_hz
            )
            _LOGGER.info(
                "Legacy EMG filter settings require 1:1 hardware slot grid",
                extra={"target_sample_rate_hz": emg.effective_sample_rate_hz},
            )
            nyquist_limit = emg.effective_sample_rate_hz / 2.0 - 5.0
            high = nyquist_limit

        # Keep both original edges for review if no legal high cutoff remains.
        if emg.enable_bandpass and emg.bandpass_low_hz < nyquist_limit < emg.bandpass_high_hz:
            old_high = emg.bandpass_high_hz
            emg.bandpass_high_hz = high if high > emg.bandpass_low_hz else nyquist_limit
            _LOGGER.info(
                "Migrated legacy EMG bandpass high cutoff",
                extra={"old_high_hz": old_high, "new_high_hz": emg.bandpass_high_hz,
                       "target_sample_rate_hz": emg.effective_sample_rate_hz},
            )

        if notch != "none" and emg.notch_freq_hz > nyquist_limit:
            emg.enable_notch = False
            emg.notch_strategy = "none"
            _LOGGER.info(
                "Disabled legacy EMG notch (%.1f Hz) above migrated Nyquist limit %.1f Hz",
                emg.notch_freq_hz,
                nyquist_limit,
            )

    def save_json(self, path: Path) -> None:
        payload = self.to_dict()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> AppConfig:
        return cls.from_json_bytes(path.read_bytes())

    @classmethod
    def from_json_bytes(cls, content: bytes) -> AppConfig:
        raw = json.loads(content.decode("utf-8-sig"))
        if not isinstance(raw, dict):
            raise ConfigValidationError("Configuration root JSON must be an object")
        return cls.from_dict(raw)


class LegacyConfigConflict(ConfigValidationError):
    """Unvalidated migration draft for explicit correction before starting any worker."""

    def __init__(
        self, draft: AppConfig, *, bandpass_limit: float | None, timing: bool,
        old_grid: int | None,
    ) -> None:
        self.draft = draft
        self.bandpass_limit = bandpass_limit
        self.timing = timing
        details = []
        if bandpass_limit is not None:
            emg = draft.emg
            grid = f"原输出 {old_grid} Hz，新版不支持上采样。" if old_grid else ""
            details.append(
                f"硬件采样率 {emg.sample_rate_hz} Hz。{grid}"
                f"原带通 {emg.bandpass_low_hz}–{emg.bandpass_high_hz} Hz 超出范围。"
                f"请设置 0.1 Hz ≤ 低截止 < 高截止 ≤ {bandpass_limit:g} Hz。"
            )
        if timing:
            d = draft.discrete
            details.append(
                f"离散模式的单场时长上限为 {d.max_session_duration_sec} 秒，"
                f"动作窗口为 {d.action_window_sec} 秒。"
                "当前时序无法完成一次试次，请调整单场时长或动作时序。"
            )
        super().__init__("旧配置需要修正。\n" + "\n".join(details))
