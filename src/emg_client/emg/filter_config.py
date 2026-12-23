"""Real-time EMG preprocessing pipeline configuration and hot-reload epoch contracts."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from emg_client.config.models import MIN_TARGET_SAMPLE_RATE_HZ
from emg_client.emg.contracts import BleConstants

if TYPE_CHECKING:
    from emg_client.config.models import EmgConfig

NotchStrategy = Literal["none", "single", "comb"]
NotchWidthMode = Literal["bandwidth", "q"]
RectifyMode = Literal["none", "full_wave", "rms"]
NormalizeMode = Literal["none", "scale", "zscore"]
UpdateStrategy = Literal["reset", "preserve_zi", "warm_start"]
SegmentResetMode = Literal["steady_init", "zero"]

MIN_PIPELINE_SAMPLE_RATE_HZ = MIN_TARGET_SAMPLE_RATE_HZ
_LEGACY_WARMUP_SAMPLES = 500

VALID_NOTCH_STRATEGIES: tuple[NotchStrategy, ...] = ("none", "single", "comb")
VALID_NOTCH_WIDTH_MODES: tuple[NotchWidthMode, ...] = ("bandwidth", "q")
VALID_RECTIFY_MODES: tuple[RectifyMode, ...] = ("none", "full_wave", "rms")
VALID_NORMALIZE_MODES: tuple[NormalizeMode, ...] = ("none", "scale", "zscore")
VALID_UPDATE_STRATEGIES: tuple[UpdateStrategy, ...] = ("reset", "preserve_zi", "warm_start")


def _require_finite_float(name: str, value: float | int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _require_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def comb_harmonics(
    fundamental_hz: float,
    bandwidth_at: Callable[[float], float],
    *,
    nyquist_hz: float,
    upper_limit_hz: float,
    excluded_highcut_hz: float | None,
) -> tuple[tuple[float, float], ...]:
    specs: list[tuple[float, float]] = []
    freq = fundamental_hz
    while freq <= upper_limit_hz + 1e-9:
        if excluded_highcut_hz is not None and freq >= excluded_highcut_hz - 1e-9:
            break
        bandwidth = bandwidth_at(freq)
        if 0.0 < freq - bandwidth / 2.0 and freq + bandwidth / 2.0 < nyquist_hz:
            specs.append((freq, bandwidth))
        freq += fundamental_hz
    return tuple(specs)


@dataclass(frozen=True, slots=True)
class EmgPipelineConfig:
    """Declarative configuration for the pluggable real-time EMG preprocessing pipeline.

    Default parameters align bit-for-bit with Android AppConfig.FilterConfig
    (fs=1000Hz, lowcut=20Hz, highcut=450Hz, order=4, comb 50Hz bw=4Hz ripple=1.0dB,
    warmup_samples=500, update_strategy="reset").
    """

    fs: float = 1000.0
    enable_bandpass: bool = True
    lowcut_hz: float = 20.0
    highcut_hz: float = 450.0
    bandpass_order: int = 4
    nyquist_margin_hz: float = 5.0
    notch_strategy: NotchStrategy = "comb"
    notch_freq_hz: float = 50.0
    notch_width_mode: NotchWidthMode = "bandwidth"
    notch_bandwidth_hz: float = 4.0
    notch_q: float = 12.5
    notch_order: int = 4
    notch_ripple_db: float = 1.0
    comb_max_freq_hz: float | None = None
    rectify_mode: RectifyMode = "none"
    rms_window_ms: float = 50.0
    normalize_mode: NormalizeMode = "none"
    scale_factor: float = 100.0
    zscore_window_ms: float = 500.0
    zscore_eps: float = 1e-8
    warmup_samples: int | None = None
    update_strategy: UpdateStrategy = "reset"
    segment_reset_mode: SegmentResetMode = "steady_init"
    warmup_seconds: float | None = None
    comb_exclude_highcut_edge: bool = False

    def __post_init__(self) -> None:
        fs = _require_finite_float("fs", self.fs)
        if not (MIN_PIPELINE_SAMPLE_RATE_HZ <= fs <= BleConstants.MAX_SAMPLE_RATE_HZ):
            raise ValueError(
                f"fs must be within [{MIN_PIPELINE_SAMPLE_RATE_HZ}, "
                f"{BleConstants.MAX_SAMPLE_RATE_HZ}] Hz, got {fs}"
            )
        object.__setattr__(self, "fs", fs)
        object.__setattr__(self, "enable_bandpass", bool(self.enable_bandpass))

        nyquist_margin = _require_finite_float("nyquist_margin_hz", self.nyquist_margin_hz)
        nyquist_hz = fs / 2.0
        if nyquist_margin < 0.0 or nyquist_margin >= nyquist_hz:
            raise ValueError(
                f"nyquist_margin_hz must be in [0.0, {nyquist_hz}), got {nyquist_margin}"
            )
        object.__setattr__(self, "nyquist_margin_hz", nyquist_margin)

        nyquist_limit = nyquist_hz - nyquist_margin
        lowcut = _require_finite_float("lowcut_hz", self.lowcut_hz)
        highcut = _require_finite_float("highcut_hz", self.highcut_hz)
        if self.enable_bandpass:
            if not (0.0 < lowcut < highcut <= nyquist_limit):
                raise ValueError(
                    f"Bandpass edges must satisfy 0 < lowcut_hz ({lowcut}) < "
                    f"highcut_hz ({highcut}) <= fs/2 - nyquist_margin_hz ({nyquist_limit}) "
                    f"for fs={fs} Hz"
                )
        elif not (0.0 < lowcut < highcut):
            raise ValueError(
                f"Bandpass edges must satisfy 0 < lowcut_hz ({lowcut}) < highcut_hz ({highcut})"
            )
        object.__setattr__(self, "lowcut_hz", lowcut)
        object.__setattr__(self, "highcut_hz", highcut)

        bp_order = _require_int("bandpass_order", self.bandpass_order)
        if not (1 <= bp_order <= 16):
            raise ValueError(f"bandpass_order must be in 1..16, got {bp_order}")
        object.__setattr__(self, "bandpass_order", bp_order)

        if self.notch_strategy not in VALID_NOTCH_STRATEGIES:
            raise ValueError(
                f"notch_strategy must be one of {VALID_NOTCH_STRATEGIES}, "
                f"got {self.notch_strategy!r}"
            )
        if self.notch_width_mode not in VALID_NOTCH_WIDTH_MODES:
            raise ValueError(
                f"notch_width_mode must be one of {VALID_NOTCH_WIDTH_MODES}, "
                f"got {self.notch_width_mode!r}"
            )

        notch_freq = _require_finite_float("notch_freq_hz", self.notch_freq_hz)
        if notch_freq <= 0.0:
            raise ValueError(f"notch_freq_hz must be > 0, got {notch_freq}")
        object.__setattr__(self, "notch_freq_hz", notch_freq)

        notch_bw = _require_finite_float("notch_bandwidth_hz", self.notch_bandwidth_hz)
        if notch_bw <= 0.0:
            raise ValueError(f"notch_bandwidth_hz must be > 0, got {notch_bw}")
        object.__setattr__(self, "notch_bandwidth_hz", notch_bw)

        notch_q = _require_finite_float("notch_q", self.notch_q)
        if notch_q <= 0.0:
            raise ValueError(f"notch_q must be > 0, got {notch_q}")
        object.__setattr__(self, "notch_q", notch_q)

        notch_order = _require_int("notch_order", self.notch_order)
        if not (1 <= notch_order <= 16):
            raise ValueError(f"notch_order must be in 1..16, got {notch_order}")
        object.__setattr__(self, "notch_order", notch_order)

        notch_ripple = _require_finite_float("notch_ripple_db", self.notch_ripple_db)
        if notch_ripple <= 0.0:
            raise ValueError(f"notch_ripple_db must be > 0, got {notch_ripple}")
        object.__setattr__(self, "notch_ripple_db", notch_ripple)

        if self.comb_max_freq_hz is not None:
            comb_max = _require_finite_float("comb_max_freq_hz", self.comb_max_freq_hz)
            if not (notch_freq <= comb_max <= nyquist_limit):
                raise ValueError(
                    f"comb_max_freq_hz ({comb_max}) must be in "
                    f"[notch_freq_hz ({notch_freq}), nyquist_limit ({nyquist_limit})]"
                )
            object.__setattr__(self, "comb_max_freq_hz", comb_max)

        if self.notch_strategy != "none":
            if notch_freq > nyquist_limit:
                raise ValueError(
                    f"notch_freq_hz ({notch_freq}) exceeds Nyquist limit ({nyquist_limit})"
                )
            fundamental_bw = (
                (notch_freq / notch_q) if self.notch_width_mode == "q" else notch_bw
            )
            low_edge = notch_freq - (fundamental_bw / 2.0)
            high_edge = notch_freq + (fundamental_bw / 2.0)
            if low_edge <= 0.0 or high_edge >= nyquist_hz:
                raise ValueError(
                    f"Fundamental notch stopband [{low_edge}, {high_edge}] Hz is outside "
                    f"(0, {nyquist_hz}) Hz for fs={fs} Hz"
                )
            if (
                self.notch_strategy == "comb"
                and notch_freq > self.effective_comb_upper_limit_hz + 1e-9
            ):
                raise ValueError(
                    f"comb notch_freq_hz ({notch_freq}) exceeds effective upper limit "
                    f"({self.effective_comb_upper_limit_hz})"
                )
            if (
                self.notch_strategy == "comb"
                and self.enable_bandpass
                and self.comb_exclude_highcut_edge
                and self.comb_max_freq_hz is None
                and notch_freq >= highcut - 1e-9
            ):
                raise ValueError("Comb notch fundamental must be below the excluded highcut edge")

        if self.rectify_mode not in VALID_RECTIFY_MODES:
            raise ValueError(
                f"rectify_mode must be one of {VALID_RECTIFY_MODES}, got {self.rectify_mode!r}"
            )
        rms_window = _require_finite_float("rms_window_ms", self.rms_window_ms)
        if rms_window <= 0.0:
            raise ValueError(f"rms_window_ms must be > 0, got {rms_window}")
        object.__setattr__(self, "rms_window_ms", rms_window)

        if self.normalize_mode not in VALID_NORMALIZE_MODES:
            raise ValueError(
                f"normalize_mode must be one of {VALID_NORMALIZE_MODES}, "
                f"got {self.normalize_mode!r}"
            )
        scale_factor = _require_finite_float("scale_factor", self.scale_factor)
        if scale_factor <= 0.0:
            raise ValueError(f"scale_factor must be > 0, got {scale_factor}")
        object.__setattr__(self, "scale_factor", scale_factor)

        zscore_win = _require_finite_float("zscore_window_ms", self.zscore_window_ms)
        if zscore_win <= 0.0:
            raise ValueError(f"zscore_window_ms must be > 0, got {zscore_win}")
        object.__setattr__(self, "zscore_window_ms", zscore_win)

        zscore_eps = _require_finite_float("zscore_eps", self.zscore_eps)
        if zscore_eps <= 0.0:
            raise ValueError(f"zscore_eps must be > 0, got {zscore_eps}")
        object.__setattr__(self, "zscore_eps", zscore_eps)

        if self.warmup_samples is not None:
            warmup = _require_int("warmup_samples", self.warmup_samples)
            if warmup < 0:
                raise ValueError(f"warmup_samples must be >= 0, got {warmup}")
            object.__setattr__(self, "warmup_samples", warmup)
        if self.warmup_seconds is not None:
            seconds = _require_finite_float("warmup_seconds", self.warmup_seconds)
            if seconds < 0.0 or not math.isfinite(seconds * fs):
                raise ValueError("warmup_seconds must yield a finite nonnegative sample count")
            object.__setattr__(self, "warmup_seconds", seconds)
        if self.segment_reset_mode not in ("steady_init", "zero"):
            raise ValueError(f"Invalid segment_reset_mode: {self.segment_reset_mode!r}")
        if type(self.comb_exclude_highcut_edge) is not bool:
            raise ValueError("comb_exclude_highcut_edge must be a boolean")

        if self.update_strategy not in VALID_UPDATE_STRATEGIES:
            raise ValueError(
                f"update_strategy must be one of {VALID_UPDATE_STRATEGIES}, "
                f"got {self.update_strategy!r}"
            )

    @property
    def nyquist_hz(self) -> float:
        return self.fs / 2.0

    @property
    def has_frequency_filter(self) -> bool:
        return bool(self.enable_bandpass or self.comb_harmonic_specs())

    @property
    def has_any_preprocessing(self) -> bool:
        return bool(
            self.has_frequency_filter
            or self.rectify_mode != "none"
            or self.normalize_mode != "none"
        )

    @property
    def output_unit(self) -> Literal["uV", "dimensionless"]:
        """Explicit physical unit contract for standardized output (P0-1 fix)."""
        return "dimensionless" if self.normalize_mode != "none" else "uV"

    @property
    def voltage_scale_to_v(self) -> float | None:
        """Conversion factor to volts, or None when output is dimensionless."""
        return None if self.normalize_mode != "none" else 1e-6

    @property
    def signal_stage(self) -> Literal["resampled_unfiltered", "filtered"]:
        """Explicit preprocessing stage label for manifest/UI contracts."""
        return "filtered" if self.has_any_preprocessing else "resampled_unfiltered"

    @property
    def physical_warmup_seconds(self) -> float:
        """Segmented physical warmup duration (s): 0 s off, 0.15 s BP only, 1.00 s any notch."""
        return self.warmup_sample_count(segmented=True) / self.fs

    def to_processing_metadata(self) -> dict[str, Any]:
        """Export explicit physical unit, stage, and warmup metadata for manifest/quality."""
        return {
            "output_unit": self.output_unit,
            "voltage_scale_to_v": self.voltage_scale_to_v,
            "signal_stage": self.signal_stage,
            "rectify_mode": self.rectify_mode,
            "normalize_mode": self.normalize_mode,
            "physical_warmup_seconds": self.physical_warmup_seconds,
            "warmup_samples_segmented": self.warmup_sample_count(segmented=True),
        }

    def warmup_sample_count(self, *, segmented: bool) -> int:
        """Resolve explicit overrides and the warmup policy of the processing entry point.

        Segmented physical warmup policy (05-肌电信号处理与数据质量.md §3.2):
        - Any active notch (single or comb): 1.00 s (`round(1.0 * fs)`)
        - Bandpass only: 0.15 s (`round(0.15 * fs)`)
        - No frequency filter: 0 s
        """
        if self.warmup_seconds is not None:
            return round(self.warmup_seconds * self.fs)
        if self.warmup_samples is not None:
            return self.warmup_samples
        if not segmented:
            return _LEGACY_WARMUP_SAMPLES
        if self.notch_strategy != "none" and self.comb_harmonic_specs():
            return round(self.fs)
        return round(0.15 * self.fs) if self.enable_bandpass else 0

    @property
    def nyquist_limit_hz(self) -> float:
        return (self.fs / 2.0) - self.nyquist_margin_hz

    @property
    def effective_comb_upper_limit_hz(self) -> float:
        if self.comb_max_freq_hz is not None:
            return min(self.comb_max_freq_hz, self.nyquist_limit_hz)
        if self.enable_bandpass:
            return min(self.highcut_hz, self.nyquist_limit_hz)
        return self.nyquist_limit_hz

    def notch_bandwidth_at(self, freq_hz: float) -> float:
        """Compute stopband bandwidth (Hz) at harmonic frequency `freq_hz`."""
        if self.notch_width_mode == "q":
            return float(freq_hz) / self.notch_q
        return self.notch_bandwidth_hz

    def comb_harmonic_specs(self) -> tuple[tuple[float, float], ...]:
        """Return `(freq_hz, bandwidth_hz)` pairs for all valid comb notch harmonics.

        An implicit highcut can exclude the edge harmonic. Explicit comb limits are inclusive.
        """
        if self.notch_strategy == "none":
            return ()
        if self.notch_strategy == "single":
            return ((self.notch_freq_hz, self.notch_bandwidth_at(self.notch_freq_hz)),)

        return comb_harmonics(
            self.notch_freq_hz,
            self.notch_bandwidth_at,
            nyquist_hz=self.nyquist_hz,
            upper_limit_hz=self.effective_comb_upper_limit_hz,
            excluded_highcut_hz=(
                self.highcut_hz
                if (
                    self.enable_bandpass
                    and self.comb_exclude_highcut_edge
                    and self.comb_max_freq_hz is None
                )
                else None
            ),
        )

    def with_sample_rate(
        self,
        fs: float | int,
        *,
        clamp_highcut: bool = True,
    ) -> EmgPipelineConfig:
        """Return a new config synchronized to `fs` with optional Nyquist clamping."""
        target_fs = _require_finite_float("fs", fs)
        target_nyquist_limit = (target_fs / 2.0) - self.nyquist_margin_hz
        new_lowcut = self.lowcut_hz
        new_highcut = self.highcut_hz
        if clamp_highcut and self.enable_bandpass:
            new_highcut = min(self.highcut_hz, target_nyquist_limit)
            if new_lowcut >= new_highcut and target_nyquist_limit > 0.1:
                new_lowcut = min(
                    max(0.1, round(target_nyquist_limit * 0.1, 1)),
                    round(new_highcut - 0.1, 1),
                )
        new_comb_max = self.comb_max_freq_hz
        if new_comb_max is not None and clamp_highcut:
            new_comb_max = min(new_comb_max, target_nyquist_limit)
        return replace(
            self,
            fs=target_fs,
            lowcut_hz=new_lowcut,
            highcut_hz=new_highcut,
            comb_max_freq_hz=new_comb_max,
        )

    def with_changes(self, **kwargs: Any) -> EmgPipelineConfig:
        """Return a new validated `EmgPipelineConfig` with updated fields."""
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EmgPipelineConfig:
        return cls(**raw)

    @classmethod
    def from_emg_config(
        cls,
        emg_cfg: EmgConfig,
        *,
        notch_strategy: NotchStrategy | None = None,
        notch_width_mode: NotchWidthMode = "bandwidth",
        effective_rate: bool = False,
    ) -> EmgPipelineConfig:
        """Use the hardware rate by default, or the recorded stream rate for segmented filtering."""
        resolved_notch: NotchStrategy = (
            notch_strategy
            if notch_strategy is not None
            else emg_cfg.notch_strategy or ("comb" if emg_cfg.enable_notch else "none")
        )
        fs = emg_cfg.effective_sample_rate_hz if effective_rate else emg_cfg.sample_rate_hz
        return cls(
            fs=float(fs),
            enable_bandpass=emg_cfg.enable_bandpass,
            lowcut_hz=emg_cfg.bandpass_low_hz,
            highcut_hz=emg_cfg.bandpass_high_hz,
            bandpass_order=emg_cfg.bandpass_order,
            notch_strategy=resolved_notch,
            notch_freq_hz=emg_cfg.notch_freq_hz,
            notch_width_mode=notch_width_mode,
            notch_q=emg_cfg.notch_q,
            rectify_mode=(
                emg_cfg.rectify_mode or ("full_wave" if emg_cfg.enable_rectify else "none")
            ),
            normalize_mode="scale" if emg_cfg.enable_normalize else "none",
            segment_reset_mode=emg_cfg.segment_reset_mode,
            warmup_seconds=emg_cfg.warmup_seconds,
            comb_exclude_highcut_edge=effective_rate and emg_cfg.comb_exclude_highcut_edge,
        )


@dataclass(frozen=True, slots=True)
class FilterEpochEvent:
    """Audit event recorded whenever `EmgPipeline` configuration is initialized or hot-updated."""

    epoch_id: int
    applied_mono_ns: int
    sample_seq_at_change: int
    config_snapshot: dict[str, Any]
    total_sos_sections: int
    warmup_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "applied_mono_ns": self.applied_mono_ns,
            "sample_seq_at_change": self.sample_seq_at_change,
            "config_snapshot": dict(self.config_snapshot),
            "total_sos_sections": self.total_sos_sections,
            "warmup_samples": self.warmup_samples,
        }
