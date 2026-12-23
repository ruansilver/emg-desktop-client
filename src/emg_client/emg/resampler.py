"""V5 slot-direct EMG grid recovery, slot-aligned polyphase FIR decimation, and rate monitoring."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from typing import Any, NamedTuple

import numpy as np
from scipy.signal import firwin

from emg_client.config.models import (
    MAX_HARDWARE_SAMPLE_RATE_HZ,
    MAX_TARGET_SAMPLE_RATE_HZ,
    MIN_HARDWARE_SAMPLE_RATE_HZ,
    MIN_TARGET_SAMPLE_RATE_HZ,
    EmgResamplerConfig,
)
from emg_client.emg.contracts import (
    BleConstants,
    EmgBatch,
    EmgResampledBatch,
    EmgSourceKind,
    RawQualityInterval,
    SlotGapInterval,
)
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FIR_INTERP_INFLUENCED,
    BIT_RATE_DEGRADED,
    RawSlotSegmentSpec,
    ResamplingQualityAccumulator,
)
from emg_client.emg.rate_audit import WindowSampleCounts

_CHANNELS = BleConstants.EMG_CHANNEL_COUNT
_GRID_EPSILON = 1e-9
_TIME_EPSILON_S = 1e-12
_DEFAULT_CONFIG = EmgResamplerConfig()
DEFAULT_MAX_ZERO_FILL_SECONDS: float = 10.0


class _OutputBlock(NamedTuple):
    times: np.ndarray
    uv: np.ndarray
    masks: np.ndarray
    epoch: int
    reset_indices: tuple[int, ...] = ()


def _rate_flags(rate_degraded: bool | np.ndarray, count: int) -> np.ndarray:
    flags = np.asarray(rate_degraded)
    if flags.dtype != np.bool_ or flags.shape not in ((), (count,)):
        raise ValueError("rate_degraded must be a boolean or one boolean per raw sample")
    return np.broadcast_to(flags, (count,))


class EmgResampler(ABC):
    """One session of raw EMG to independently numbered standardized rows.

    Reset the engine before starting another session after the terminal flush.
    """

    def __init__(self, hardware_sample_rate_hz: int, target_sample_rate_hz: int) -> None:
        if (
            type(hardware_sample_rate_hz) is not int
            or not MIN_HARDWARE_SAMPLE_RATE_HZ
            <= hardware_sample_rate_hz
            <= MAX_HARDWARE_SAMPLE_RATE_HZ
        ):
            raise ValueError(
                f"Resampling hardware rate must be an integer in "
                f"[{MIN_HARDWARE_SAMPLE_RATE_HZ}, {MAX_HARDWARE_SAMPLE_RATE_HZ}] Hz"
            )
        if (
            type(target_sample_rate_hz) is not int
            or not MIN_TARGET_SAMPLE_RATE_HZ <= target_sample_rate_hz <= MAX_TARGET_SAMPLE_RATE_HZ
        ):
            raise ValueError(
                f"Resampling target rate must be an integer in "
                f"[{MIN_TARGET_SAMPLE_RATE_HZ}, {MAX_TARGET_SAMPLE_RATE_HZ}] Hz"
            )
        if target_sample_rate_hz > hardware_sample_rate_hz:
            raise ValueError(
                f"Upsampling is forbidden (DEC-012): target_sample_rate_hz={target_sample_rate_hz} "
                f"> hardware_sample_rate_hz={hardware_sample_rate_hz}"
            )
        self.hardware_sample_rate_hz = hardware_sample_rate_hz
        self.target_sample_rate_hz = target_sample_rate_hz
        self._period_s = 1.0 / hardware_sample_rate_hz

    @property
    @abstractmethod
    def lookahead_ms(self) -> float: ...

    @property
    @abstractmethod
    def fir_influence_half_samples(self) -> int: ...

    def reset(self) -> None:
        self._identity: tuple[EmgSourceKind, str] | None = None
        self._epoch_id: int | None = None
        self._seq = 0
        self._flushed = False
        self._quality = ResamplingQualityAccumulator()
        self._intervals: list[RawQualityInterval] = []
        self._slot_gaps: list[SlotGapInterval] = []

    def take_raw_quality_intervals(self) -> tuple[RawQualityInterval, ...]:
        """Consume physical intervals from the latest push or terminal flush exactly once."""
        intervals = tuple(self._intervals)
        self._intervals.clear()
        return intervals

    def take_slot_gap_intervals(self) -> tuple[SlotGapInterval, ...]:
        """Consume compact confirmed missing-slot intervals from the latest push or flush once."""
        gaps = tuple(self._slot_gaps)
        self._slot_gaps.clear()
        return gaps

    def _record_gap(
        self,
        start_s: float,
        end_s: float,
        missing_s: float,
        *,
        dropout: bool,
        epoch: int | None = None,
    ) -> None:
        self._quality.observe_gap(missing_s * 1000.0, dropout=dropout)
        if dropout:
            resolved_epoch = self._epoch_id if epoch is None else epoch
            assert resolved_epoch is not None
            self._intervals.append(
                RawQualityInterval(start_s, end_s, resolved_epoch, "dropout_gap")
            )

    def _record_epoch_break(
        self,
        previous_s: float,
        start_s: float,
        new_epoch: int,
        *,
        detail: str = "",
    ) -> None:
        self._quality.clock_epoch_breaks += 1
        self._intervals.append(
            RawQualityInterval(
                previous_s, start_s, new_epoch, "epoch_break", detail=detail,
            )
        )

    @abstractmethod
    def push(
        self, batch: EmgBatch, *, rate_degraded: bool | np.ndarray = False,
    ) -> EmgResampledBatch | None: ...

    @abstractmethod
    def flush_session(self) -> EmgResampledBatch | None: ...

    def quality_snapshot(self) -> dict[str, Any]:
        return {
            **self._quality.snapshot(),
            "hardware_sample_rate_hz": self.hardware_sample_rate_hz,
            "target_sample_rate_hz": self.target_sample_rate_hz,
            "delay_calibration_ms": {
                "resampler_lookahead_ms": self.lookahead_ms,
                "resampler_residual_delay_ms": 0.0,
            },
        }

    def _accept(self, batch: EmgBatch) -> np.ndarray:
        if self._flushed:
            raise ValueError("Reset the EMG resampler before starting another session")
        identity = (batch.source_kind, batch.device_id)
        if self._identity is not None and identity != self._identity:
            raise ValueError("EMG resampler cannot mix devices or source kinds in a session")
        if batch.tick_unit != "us":
            raise ValueError(f"V5 resampler requires tick_unit='us', got {batch.tick_unit!r}")
        times = batch.t_stream_s
        if times is None or not np.isfinite(times).all() or (np.diff(times) < 0).any():
            raise ValueError("EMG stream times must be finite and ordered within a clock epoch")
        self._identity = identity
        self._quality.raw_samples_received += batch.sample_count
        return times

    def _pack(self, blocks: list[_OutputBlock]) -> EmgResampledBatch | None:
        if not blocks:
            return None
        assert self._identity is not None
        if len(blocks) == 1:
            times, uv, masks, epoch, reset_before_indices = blocks[0]
            epochs = np.full(len(times), epoch, dtype=np.int64)
        else:
            times = np.concatenate([block.times for block in blocks])
            uv = np.concatenate([block.uv for block in blocks])
            masks = np.concatenate([block.masks for block in blocks])
            epochs = np.concatenate([
                np.full(len(block.times), block.epoch, dtype=np.int64) for block in blocks
            ])
            offsets: list[int] = []
            start = 0
            for block in blocks:
                offsets.extend(start + index for index in block.reset_indices)
                start += len(block.times)
            reset_before_indices = tuple(offsets)
        result = EmgResampledBatch(
            *self._identity, self._seq, self.target_sample_rate_hz,
            times, uv, masks, epochs, reset_before_indices,
        )
        self._seq += result.sample_count
        self._quality.observe_status(masks)
        return result


class GridPolyphaseResampler(EmgResampler):
    """V5 slot-direct 1:1 grid builder and slot-aligned rational Kaiser-FIR decimator.

    Key guarantees (05-肌电信号处理与数据质量.md §2–3):
    - 1:1 mode (`hw_fs == target_fs`): measured V5 slots land directly on grid index
      `k = slot - slot_0` with zero secondary linear time interpolation (P0-4 fix: 450 Hz
      amplitude is identically 1.000 under arbitrary `t_0` offset).
    - Rational decimation (`target_fs < hw_fs`): slot-aligned hardware grid followed by
      centered polyphase Kaiser-FIR anti-aliasing decimation (upsampling forbidden).
    - Three-tier gap handling with bounded zero-fill memory (P1-3 fix):
      * `1 <= g <= max_interp_slots`: linear interpolation (`0x01`) + compact `SlotGapInterval`.
      * `max_interp_slots < g <= max_zero_fill_slots`: zero-fill (`0x08`) + filter reset.
      * `g > max_zero_fill_slots`: never allocates huge zero matrices; splits a new
        `clock_epoch` with `BIT_AFTER_EPOCH_BREAK (0x40)` + filter reset + compact intervals.
    """

    def __init__(
        self,
        hardware_sample_rate_hz: int,
        config: EmgResamplerConfig = _DEFAULT_CONFIG,
        *,
        max_zero_fill_seconds: float = DEFAULT_MAX_ZERO_FILL_SECONDS,
    ) -> None:
        if (
            type(hardware_sample_rate_hz) is not int
            or not MIN_HARDWARE_SAMPLE_RATE_HZ
            <= hardware_sample_rate_hz
            <= MAX_HARDWARE_SAMPLE_RATE_HZ
        ):
            raise ValueError(
                f"Resampling hardware rate must be an integer in "
                f"[{MIN_HARDWARE_SAMPLE_RATE_HZ}, {MAX_HARDWARE_SAMPLE_RATE_HZ}] Hz"
            )
        if not config.enabled:
            raise ValueError(
                "Formal capture requires grid resampling (disabled resampler is unsupported)"
            )
        if config.target_sample_rate_hz > hardware_sample_rate_hz:
            raise ValueError(
                f"Upsampling is forbidden (DEC-012): "
                f"target_sample_rate_hz={config.target_sample_rate_hz} "
                f"> hardware_sample_rate_hz={hardware_sample_rate_hz}"
            )
        if (
            isinstance(max_zero_fill_seconds, bool)
            or not isinstance(max_zero_fill_seconds, (int, float))
            or not math.isfinite(max_zero_fill_seconds)
            or max_zero_fill_seconds <= 0.0
        ):
            raise ValueError(
                f"max_zero_fill_seconds must be finite and > 0, got {max_zero_fill_seconds!r}"
            )
        config.validate(hardware_sample_rate_hz)
        super().__init__(hardware_sample_rate_hz, config.target_sample_rate_hz)

        self._max_interp_gap_ms = float(config.max_interp_gap_ms)
        self._max_interp_slots = int(
            math.floor(self._max_interp_gap_ms * hardware_sample_rate_hz / 1000.0 + 1e-12)
        )
        self._max_zero_fill_seconds = float(max_zero_fill_seconds)
        self._max_zero_fill_slots = max(
            self._max_interp_slots + 1,
            int(round(self._max_zero_fill_seconds * hardware_sample_rate_hz)),
        )
        self._macro_gap_s = (
            self._period_s
            + config.max_interp_gap_ms / 1000.0
            + min(0.25 * self._period_s, 0.0002)
        )

        divisor = math.gcd(self.target_sample_rate_hz, hardware_sample_rate_hz)
        self._up = self.target_sample_rate_hz // divisor
        self._down = hardware_sample_rate_hz // divisor
        self._identity_ratio = self._up == self._down == 1
        self._delay_up = 0 if self._identity_ratio else config.n_half * max(self._up, self._down)
        if not self._identity_ratio:
            self._init_phases(config)
        self.reset()

    def _init_phases(self, config: EmgResamplerConfig) -> None:
        delay = self._delay_up
        up = self._up
        minimum = -(delay // up)
        maximum = (delay + up - 1) // up
        offsets = np.arange(minimum, maximum + 1)
        tap_indices = np.arange(up)[:, None] + delay - offsets[None, :] * up
        active = (tap_indices >= 0) & (tap_indices <= 2 * delay)
        kernel = firwin(
            2 * delay + 1,
            config.cutoff_ratio * min(self.hardware_sample_rate_hz, self.target_sample_rate_hz),
            window=("kaiser", config.kaiser_beta),
            fs=self.hardware_sample_rate_hz * up,
        )
        weights = np.where(active, kernel[np.clip(tap_indices, 0, 2 * delay)], 0.0)
        self._phase_weights = weights / weights.sum(axis=1, keepdims=True)
        # Point padded taps at a valid tap so they also add no interpolation provenance.
        first_active = offsets[np.argmax(active, axis=1)]
        self._phase_offsets = np.where(active, offsets, first_active[:, None])
        self._min_offset = int(self._phase_offsets.min())

    @property
    def lookahead_ms(self) -> float:
        return self._delay_up / (self.hardware_sample_rate_hz * self._up) * 1000.0

    @property
    def fir_influence_half_samples(self) -> int:
        return math.ceil(self._delay_up / self._down)

    @property
    def max_interp_slots(self) -> int:
        return self._max_interp_slots

    @property
    def max_zero_fill_slots(self) -> int:
        return self._max_zero_fill_slots

    @property
    def active_output_epoch(self) -> int | None:
        return self._epoch_id

    def raw_slot_segments(self) -> tuple[RawSlotSegmentSpec, ...]:
        """Return confirmed hardware-slot spans for all observed output clock epochs."""
        specs = list(self._completed_slot_segments)
        current = self._current_slot_segment()
        if current is not None:
            specs.append(current)
        return tuple(specs)

    def _current_slot_segment(self) -> RawSlotSegmentSpec | None:
        if (
            self._epoch_id is None
            or self._slot_origin is None
            or self._last_slot is None
        ):
            return None
        end_slot = self._last_slot + 1
        return RawSlotSegmentSpec(
            clock_epoch=self._epoch_id,
            stream_id=self._stream_id,
            hardware_sample_rate_hz=float(self.hardware_sample_rate_hz),
            start_slot=self._slot_origin,
            end_slot=end_slot,
            start_s=self._origin_s,
            end_s=self._origin_s + (end_slot - self._slot_origin) * self._period_s,
        )

    def _seal_current_slot_segment(self) -> None:
        current = self._current_slot_segment()
        if current is not None:
            self._completed_slot_segments.append(current)

    def reset(self) -> None:
        super().reset()
        self._source_epoch_id: int | None = None
        self._stream_id: int = 0
        self._origin_s = 0.0
        self._next_k = 0
        self._slot_origin: int | None = None
        self._last_slot: int | None = None
        self._last_uv: np.ndarray | None = None
        self._last_rate: bool = False
        self._last_time_s: float | None = None
        self._slot_mode_active: bool = False
        self._mark_epoch_break = False
        self._reset_before_valid = False
        self._long_gap_epoch_breaks = 0
        self._completed_slot_segments: list[RawSlotSegmentSpec] = []
        self._clear_segment()

    def _clear_segment(self) -> None:
        self._segment_n_start: int | None = None
        self._grid_base = 0
        self._raw_times = np.empty(0, dtype=np.float64)
        self._raw_values = np.empty((0, _CHANNELS), dtype=np.float64)
        self._raw_rate = np.empty(0, dtype=np.bool_)
        self._grid_values = np.empty((0, _CHANNELS), dtype=np.float64)
        self._grid_interp = np.empty(0, dtype=np.bool_)
        self._grid_rate = np.empty(0, dtype=np.bool_)

    def quality_snapshot(self) -> dict[str, Any]:
        return {
            **super().quality_snapshot(),
            "max_interp_slots": self._max_interp_slots,
            "max_zero_fill_slots": self._max_zero_fill_slots,
            "long_gap_epoch_breaks": self._long_gap_epoch_breaks,
        }

    def push(
        self, batch: EmgBatch, *, rate_degraded: bool | np.ndarray = False,
    ) -> EmgResampledBatch | None:
        if not batch.sample_count:
            return None
        rate = _rate_flags(rate_degraded, batch.sample_count)
        times = self._accept(batch)
        blocks: list[_OutputBlock] = []
        incoming_stream_id = 0 if batch.stream_id is None else int(batch.stream_id)

        if self._source_epoch_id != batch.clock_epoch_id:
            if self._epoch_id is not None:
                start = float(times[0])
                previous = self._finish_epoch(blocks)
                new_epoch = max(self._epoch_id + 1, batch.clock_epoch_id)
                self._record_epoch_break(previous, start, new_epoch)
                self._mark_epoch_break = True
                self._reset_before_valid = True
                self._epoch_id = new_epoch
            else:
                self._epoch_id = batch.clock_epoch_id
            self._source_epoch_id = batch.clock_epoch_id
            self._stream_id = incoming_stream_id
            self._origin_s = float(times[0])
            self._next_k = 0
            self._slot_origin = None
            self._last_slot = None
            self._last_uv = None
            self._last_rate = False
            self._last_time_s = None
        elif batch.stream_id is not None:
            self._stream_id = incoming_stream_id

        uv = batch.raw_uv
        if batch.slot_nums is not None:
            self._slot_mode_active = True
            self._consume_slot_direct(
                batch.slot_nums.astype(np.int64, copy=False),
                times,
                uv,
                rate,
                batch.t_host_mono_ns,
                blocks,
            )
        elif self._identity_ratio:
            self._slot_mode_active = True
            self._consume_identity_timestamps(times, uv, rate, batch.t_host_mono_ns, blocks)
        else:
            self._slot_mode_active = False
            self._consume_legacy_decimation_timestamps(times, uv, rate, blocks)
        return self._pack(blocks)

    def flush_session(self) -> EmgResampledBatch | None:
        blocks: list[_OutputBlock] = []
        if not self._flushed and self._epoch_id is not None:
            self._finish_epoch(blocks)
        self._flushed = True
        return self._pack(blocks)

    def _finish_epoch(self, blocks: list[_OutputBlock]) -> float:
        last_time = (
            float(self._last_time_s)
            if self._last_time_s is not None
            else (float(self._raw_times[-1]) if len(self._raw_times) else self._origin_s)
        )
        self._finish_segment(blocks)
        self._seal_current_slot_segment()
        return last_time

    # ------------------------------------------------------------------
    # V5 Slot-Direct Path (1:1 zero-interpolation & slot-aligned FIR)
    # ------------------------------------------------------------------

    def _append_grid_rows(
        self,
        n_start: int,
        values: np.ndarray,
        interp: np.ndarray,
        rate: np.ndarray,
        blocks: list[_OutputBlock],
    ) -> None:
        if not len(values):
            return
        if self._segment_n_start is None:
            self._segment_n_start = n_start
            self._grid_base = n_start
        self._grid_values = np.concatenate((self._grid_values, values))
        self._grid_interp = np.concatenate((self._grid_interp, interp))
        self._grid_rate = np.concatenate((self._grid_rate, rate))
        self._emit_grid(blocks, final=False)

    def _consume_slot_direct(
        self,
        slots: np.ndarray,
        times: np.ndarray,
        uv: np.ndarray,
        rate: np.ndarray,
        host_ns: np.ndarray,
        blocks: list[_OutputBlock],
    ) -> None:
        n_samples = len(slots)
        if n_samples == 0:
            return

        if self._last_slot is None:
            if n_samples > 1 and np.any(np.diff(slots) <= 0):
                raise ValueError("V5 slot numbers must strictly increase within a clock epoch")
            self._slot_origin = int(slots[0])
            self._origin_s = float(times[0])
            self._next_k = 0
            deltas = np.empty(n_samples, dtype=np.int64)
            deltas[0] = 1
            if n_samples > 1:
                deltas[1:] = np.diff(slots)
        else:
            first_delta = int(slots[0]) - self._last_slot
            if first_delta <= 0 or (n_samples > 1 and np.any(np.diff(slots) <= 0)):
                raise ValueError("V5 slot numbers must strictly increase within a clock epoch")
            deltas = np.empty(n_samples, dtype=np.int64)
            deltas[0] = first_delta
            if n_samples > 1:
                deltas[1:] = np.diff(slots)

        assert self._slot_origin is not None and self._epoch_id is not None

        # Hot path: 100% contiguous slots -> zero Python loop, zero interpolation!
        if np.all(deltas == 1):
            first_n = int(slots[0]) - self._slot_origin
            self._append_grid_rows(
                first_n,
                uv,
                np.zeros(n_samples, dtype=np.bool_),
                rate,
                blocks,
            )
            self._last_slot = int(slots[-1])
            self._last_uv = uv[-1].copy()
            self._last_rate = bool(rate[-1])
            self._last_time_s = float(times[-1])
            return

        gap_indices = np.flatnonzero(deltas > 1).tolist()
        cursor = 0
        for idx in gap_indices:
            if idx > cursor:
                first_n = int(slots[cursor]) - self._slot_origin
                self._append_grid_rows(
                    first_n,
                    uv[cursor:idx],
                    np.zeros(idx - cursor, dtype=np.bool_),
                    rate[cursor:idx],
                    blocks,
                )
                self._last_slot = int(slots[idx - 1])
                self._last_uv = uv[idx - 1].copy()
                self._last_rate = bool(rate[idx - 1])
                self._last_time_s = float(times[idx - 1])

            assert self._last_slot is not None
            assert self._last_uv is not None
            assert self._last_time_s is not None
            slot_prev = self._last_slot
            slot_curr = int(slots[idx])
            g = slot_curr - slot_prev - 1
            missing_s = g * self._period_s
            gap_start_s = self._origin_s + (slot_prev - self._slot_origin + 1) * self._period_s
            gap_end_s = self._origin_s + (slot_curr - self._slot_origin) * self._period_s

            # Always record compact missing-slot interval (DEC-032/033: interp never offsets loss).
            self._slot_gaps.append(
                SlotGapInterval(
                    stream_id=self._stream_id,
                    start_slot=slot_prev + 1,
                    end_slot=slot_curr,
                    settled_host_ns=int(host_ns[idx]),
                    reason="link_or_late",
                    clock_epoch=self._epoch_id,
                    start_s=gap_start_s,
                    end_s=gap_end_s,
                )
            )

            curr_uv = uv[idx]
            curr_rate = bool(rate[idx])
            curr_time = float(times[idx])

            if g <= self._max_interp_slots:
                # Tier 1: micro gap -> linear interpolation across g slots (BIT_DIRECT_INTERPOLATED)
                self._quality.observe_gap(missing_s * 1000.0, dropout=False)
                alphas = np.arange(1, g + 1, dtype=np.float64) / float(g + 1)
                interp_uv = self._last_uv + alphas[:, None] * (curr_uv - self._last_uv)
                interp_flags = np.ones(g, dtype=np.bool_)
                interp_rate = np.where(alphas > 0.5, curr_rate, self._last_rate)
                n_gap_start = (slot_prev + 1) - self._slot_origin
                self._append_grid_rows(n_gap_start, interp_uv, interp_flags, interp_rate, blocks)
            elif g <= self._max_zero_fill_slots:
                # Tier 2: bounded macro gap -> zero-fill (BIT_DROPOUT_FILL) + filter reset
                self._finish_segment(blocks)
                self._record_gap(
                    gap_start_s, gap_end_s, missing_s, dropout=True, epoch=self._epoch_id,
                )
                n_curr = slot_curr - self._slot_origin
                until = (n_curr * self._up + self._down - 1) // self._down
                self._emit_fill(until, curr_rate, blocks)
                self._reset_before_valid = True
            else:
                # Tier 3: ultra-long gap (P1-3 fix) -> never allocate zero matrix; split epoch.
                self._finish_segment(blocks)
                self._seal_current_slot_segment()
                self._quality.observe_gap(missing_s * 1000.0, dropout=False)
                self._quality.dropout_total_duration_s += missing_s
                self._long_gap_epoch_breaks += 1
                new_epoch = self._epoch_id + 1
                self._record_epoch_break(
                    self._last_time_s, curr_time, new_epoch, detail=f"long_gap_slots={g}",
                )
                self._epoch_id = new_epoch
                self._slot_origin = slot_curr
                self._origin_s = curr_time
                self._next_k = 0
                self._mark_epoch_break = True
                self._reset_before_valid = True

            # Anchor the first recovered sample directly on its exact slot grid position.
            n_curr = slot_curr - self._slot_origin
            self._append_grid_rows(
                n_curr,
                curr_uv[np.newaxis, :],
                np.zeros(1, dtype=np.bool_),
                np.array([curr_rate], dtype=np.bool_),
                blocks,
            )
            self._last_slot = slot_curr
            self._last_uv = curr_uv.copy()
            self._last_rate = curr_rate
            self._last_time_s = curr_time
            cursor = idx + 1

        if cursor < n_samples:
            first_n = int(slots[cursor]) - self._slot_origin
            self._append_grid_rows(
                first_n,
                uv[cursor:],
                np.zeros(n_samples - cursor, dtype=np.bool_),
                rate[cursor:],
                blocks,
            )
            self._last_slot = int(slots[-1])
            self._last_uv = uv[-1].copy()
            self._last_rate = bool(rate[-1])
            self._last_time_s = float(times[-1])

    def _consume_identity_timestamps(
        self,
        times: np.ndarray,
        uv: np.ndarray,
        rate: np.ndarray,
        host_ns: np.ndarray,
        blocks: list[_OutputBlock],
    ) -> None:
        """1:1 fallback when synthetic test batches omit slot_nums: still zero-interpolation."""
        if not len(times):
            return
        previous = self._last_time_s if self._last_time_s is not None else times[0] - self._period_s
        dt = np.diff(times, prepend=previous)
        if (dt < 0).any():
            raise ValueError("EMG sample times must increase within a clock epoch")
        if (dt == 0).any():
            keep = dt > 0
            times, uv, rate, host_ns, dt = (
                times[keep], uv[keep], rate[keep], host_ns[keep], dt[keep],
            )
            if not len(times):
                return

        n = len(times)
        step_slots = np.ones(n, dtype=np.int64)
        gap_mask = dt > 1.5 * self._period_s + _TIME_EPSILON_S
        if np.any(gap_mask):
            step_slots[gap_mask] = np.maximum(
                2, np.rint(dt[gap_mask] / self._period_s).astype(np.int64),
            )
            # Keep exact physical tolerance on macro boundary (e.g. 5.0 ms + 0.2 ms jitter).
            micro_ok = gap_mask & (dt <= self._macro_gap_s + _TIME_EPSILON_S)
            step_slots[micro_ok] = np.minimum(step_slots[micro_ok], self._max_interp_slots + 1)

        base_slot = 0 if self._last_slot is None else self._last_slot
        if self._last_slot is None:
            step_slots[0] = 0
        inferred_slots = base_slot + np.cumsum(step_slots)
        self._consume_slot_direct(inferred_slots, times, uv, rate, host_ns, blocks)

    # ------------------------------------------------------------------
    # Legacy Timestamp-Only Decimation Path (only when slot_nums is None & target < hw)
    # ------------------------------------------------------------------

    def _consume_legacy_decimation_timestamps(
        self, times: np.ndarray, uv: np.ndarray, rate: np.ndarray, blocks: list[_OutputBlock],
    ) -> None:
        if not len(times):
            return
        previous = self._raw_times[-1] if len(self._raw_times) else times[0] - self._period_s
        dt = np.diff(times, prepend=previous)
        if (dt < 0).any():
            raise ValueError("EMG sample times must increase within a clock epoch")
        if (dt == 0).any():
            keep = dt > 0
            times, uv, rate, dt = times[keep], uv[keep], rate[keep], dt[keep]
            if not len(times):
                return
        start = 0
        assert self._epoch_id is not None
        for index in np.flatnonzero(dt > 1.5 * self._period_s + _TIME_EPSILON_S):
            gap_s = float(dt[index])
            missing_s = gap_s - self._period_s
            dropout = gap_s > self._macro_gap_s + _TIME_EPSILON_S
            end_s = float(times[index])
            if dropout and missing_s > self._max_zero_fill_seconds:
                # P1-3 bounded memory guard even for timestamp-only decimation batches
                self._append_raw(times[start:index], uv[start:index], rate[start:index], blocks)
                prev_s = float(self._raw_times[-1]) if len(self._raw_times) else end_s - gap_s
                self._finish_segment(blocks)
                self._quality.observe_gap(missing_s * 1000.0, dropout=False)
                self._quality.dropout_total_duration_s += missing_s
                self._long_gap_epoch_breaks += 1
                new_epoch = self._epoch_id + 1
                self._record_epoch_break(
                    prev_s, end_s, new_epoch, detail=f"long_gap_s={missing_s:.3f}",
                )
                self._epoch_id = new_epoch
                self._origin_s = end_s
                self._next_k = 0
                self._mark_epoch_break = True
                self._reset_before_valid = True
                start = int(index)
                continue

            self._record_gap(
                end_s - missing_s, end_s, missing_s, dropout=dropout, epoch=self._epoch_id,
            )
            if dropout:
                self._append_raw(times[start:index], uv[start:index], rate[start:index], blocks)
                self._finish_segment(blocks)
                until = self._grid_index(end_s, self.target_sample_rate_hz, round_up=True)
                self._emit_fill(until, bool(rate[index]), blocks)
                self._reset_before_valid = True
                start = int(index)
        self._append_raw(times[start:], uv[start:], rate[start:], blocks)
        self._last_time_s = float(times[-1])

    def _append_raw(
        self, times: np.ndarray, uv: np.ndarray, rate: np.ndarray, blocks: list[_OutputBlock],
    ) -> None:
        if not len(times):
            return
        self._raw_times = np.concatenate((self._raw_times, times))
        self._raw_values = np.concatenate((self._raw_values, uv))
        self._raw_rate = np.concatenate((self._raw_rate, rate))
        self._project_grid()
        self._emit_grid(blocks, final=False)
        self._raw_times = self._raw_times[-2:].copy()
        self._raw_values = self._raw_values[-2:].copy()
        self._raw_rate = self._raw_rate[-2:].copy()

    def _project_grid(self) -> None:
        times = self._raw_times
        fs = self.hardware_sample_rate_hz
        if self._segment_n_start is None:
            self._segment_n_start = self._grid_index(float(times[0]), fs, round_up=True)
            self._grid_base = self._segment_n_start
        first = self._grid_base + len(self._grid_values)
        last = self._grid_index(float(times[-1]), fs)
        if last < first:
            return

        grid_t = self._origin_s + np.arange(first, last + 1) / fs
        if len(times) == 1:
            values = np.repeat(self._raw_values, len(grid_t), axis=0)
            interp = np.zeros(len(grid_t), dtype=np.bool_)
            rate = np.repeat(self._raw_rate, len(grid_t))
        else:
            right = np.clip(np.searchsorted(times, grid_t, side="right"), 1, len(times) - 1)
            left = right - 1
            dt = times[right] - times[left]
            delta_left = grid_t - times[left]
            exact_left = np.abs(delta_left) <= 1e-6
            exact_right = np.abs(grid_t - times[right]) <= 1e-6
            alpha = np.clip(delta_left / dt, 0.0, 1.0)
            alpha[exact_left] = 0.0
            alpha[exact_right] = 1.0
            low, high = self._raw_values[left], self._raw_values[right]
            values = low + alpha[:, None] * (high - low)
            values[alpha == 1.0] = high[alpha == 1.0]
            interp = (dt > 1.5 * self._period_s + _TIME_EPSILON_S) & ~exact_left & ~exact_right
            rate = np.where(alpha > 0.5, self._raw_rate[right], self._raw_rate[left])

        self._grid_values = np.concatenate((self._grid_values, values))
        self._grid_interp = np.concatenate((self._grid_interp, interp))
        self._grid_rate = np.concatenate((self._grid_rate, rate))

    def _grid_index(self, t: float, fs: int, *, round_up: bool = False) -> int:
        index = (t - self._origin_s) * fs
        epsilon = max(_GRID_EPSILON, math.ulp(t) * fs)
        return math.ceil(index - epsilon) if round_up else math.floor(index + epsilon)

    # ------------------------------------------------------------------
    # Shared Segment Finalization & Polyphase FIR Emission
    # ------------------------------------------------------------------

    def _finish_segment(self, blocks: list[_OutputBlock]) -> None:
        if len(self._grid_values) or len(self._raw_times):
            self._emit_grid(blocks, final=True)
        self._clear_segment()

    def _emit_fill(self, until: int, rate_degraded: bool, blocks: list[_OutputBlock]) -> None:
        count = until - self._next_k
        if count <= 0:
            return
        assert self._epoch_id is not None
        times = self._origin_s + np.arange(self._next_k, until) / self.target_sample_rate_hz
        mask = BIT_DROPOUT_FILL | BIT_RATE_DEGRADED if rate_degraded else BIT_DROPOUT_FILL
        blocks.append(_OutputBlock(
            times, np.zeros((count, _CHANNELS), dtype=np.float64),
            np.full(count, mask, dtype=np.uint8), self._epoch_id,
        ))
        self._next_k = until

    def _emit_grid(self, blocks: list[_OutputBlock], *, final: bool) -> None:
        if self._segment_n_start is None:
            return
        assert self._epoch_id is not None
        segment_k_start = (self._segment_n_start * self._up + self._down - 1) // self._down
        first = max(self._next_k, segment_k_start)
        last_n = self._grid_base + len(self._grid_values) - 1
        if final:
            if self._slot_mode_active:
                last = (last_n * self._up) // self._down
            else:
                last = self._grid_index(float(self._raw_times[-1]), self.target_sample_rate_hz)
        else:
            last = ((last_n + 1) * self._up - 1 - self._delay_up) // self._down

        if not len(self._grid_values) or last < first:
            if final and len(self._raw_rate):
                self._emit_fill(last + 1, bool(self._raw_rate[-1]), blocks)
            return
        self._emit_fill(first, bool(self._grid_rate[0]), blocks)

        ks = np.arange(first, last + 1, dtype=np.int64)
        grid_end = len(self._grid_values) - 1
        status = np.zeros(len(ks), dtype=np.uint8)
        if self._identity_ratio:
            centers = ks - self._grid_base
            output = self._grid_values[centers].copy()
        else:
            interior, phases = np.divmod(ks * self._down, self._up)
            taps = np.clip(
                interior[:, None] + self._phase_offsets[phases] - self._grid_base, 0, grid_end,
            )
            output = np.einsum("bt,btc->bc", self._phase_weights[phases], self._grid_values[taps])
            centers = np.clip(
                np.rint(ks * self._down / self._up).astype(np.int64) - self._grid_base, 0, grid_end,
            )
            fir_only = self._grid_interp[taps].any(axis=1) & ~self._grid_interp[centers]
            status[fir_only] |= BIT_FIR_INTERP_INFLUENCED

        status[self._grid_interp[centers]] |= BIT_DIRECT_INTERPOLATED
        status[self._grid_rate[centers]] |= BIT_RATE_DEGRADED
        if self._mark_epoch_break:
            status[0] |= BIT_AFTER_EPOCH_BREAK
            self._mark_epoch_break = False

        times = self._origin_s + ks / self.target_sample_rate_hz
        reset_indices = (0,) if self._reset_before_valid else ()
        blocks.append(_OutputBlock(times, output, status, self._epoch_id, reset_indices))
        self._reset_before_valid = False
        self._next_k = last + 1
        if not final:
            self._trim_grid()

    def _trim_grid(self) -> None:
        if self._identity_ratio:
            needed = self._next_k
        else:
            # Keep one projected edge value for a terminal edge-hold.
            needed = self._next_k * self._down // self._up + self._min_offset
            needed = min(needed, self._grid_base + len(self._grid_values) - 1)
        drop = needed - self._grid_base
        if drop > 0:
            self._grid_values = self._grid_values[drop:].copy()
            self._grid_interp = self._grid_interp[drop:].copy()
            self._grid_rate = self._grid_rate[drop:].copy()
            self._grid_base += drop


class SlidingRateMonitor:
    """Measure host-arrival rate over a trailing, left-open window."""

    def __init__(self, target_sample_rate_hz: int, *, window_seconds: float = 0.5) -> None:
        if not 0.25 <= window_seconds <= 2.0 or target_sample_rate_hz <= 0:
            raise ValueError("Rate monitoring requires a positive target and a 0.25–2 s window")
        self.target_sample_rate_hz = target_sample_rate_hz
        self.window_seconds = window_seconds
        self.reset()

    def reset(self) -> None:
        self._arrivals: deque[tuple[float, int]] = deque()
        self._samples = 0
        self._started: float | None = None
        self._last: float | None = None
        self.rate_hz: float | None = None
        self.rate_degraded = False
        self.rate_below_target_duration_s = 0.0
        self._counts = WindowSampleCounts(self.window_seconds)
        self._samples_after_start = 0
        self._low_windows = 0
        self._low_events = 0
        self._previous_low = False
        self._completed_elapsed = 0.0
        self._completed_monitored = 0.0

    def begin_epoch(self) -> None:
        """Start an independent device clock window, retaining completed audit totals."""
        if self._last is not None and self._started is not None:
            elapsed = self._last - self._started
            self._completed_elapsed += elapsed
            self._completed_monitored += max(0.0, elapsed - self.window_seconds)
        self._arrivals.clear()
        self._samples = 0
        self._started = self._last = self.rate_hz = None
        self.rate_degraded = self._previous_low = False

    def observe(self, arrival_host_s: float, sample_count: int) -> bool:
        """Add arrivals at a monotonic host time and return the current degradation flag."""
        if (
            not math.isfinite(arrival_host_s)
            or (self._last is not None and arrival_host_s < self._last)
            or type(sample_count) is not int
            or sample_count < 0
        ):
            raise ValueError("Arrival time must be monotonic and sample count nonnegative")
        if self._started is None:
            self._started = arrival_host_s
        if arrival_host_s > self._started:
            self._samples_after_start += sample_count
        if arrival_host_s != self._last:
            self._previous_low = self.rate_degraded
            if self.rate_degraded:
                assert self._last is not None
                self.rate_below_target_duration_s += arrival_host_s - self._last
        elif self.rate_hz is not None:
            # A notification may be split between batches. Replace its partial window.
            self._counts.frequencies[self._samples] -= 1
            if self._counts.frequencies[self._samples] == 0:
                del self._counts.frequencies[self._samples]
            self._low_windows -= int(self.rate_degraded)
            self._low_events -= int(self.rate_degraded and not self._previous_low)
        self._last = arrival_host_s

        cutoff = arrival_host_s - self.window_seconds + _TIME_EPSILON_S
        while self._arrivals and self._arrivals[0][0] <= cutoff:
            self._samples -= self._arrivals.popleft()[1]
        if sample_count:
            self._samples += sample_count
            if self._arrivals and self._arrivals[-1][0] == arrival_host_s:
                sample_count += self._arrivals.pop()[1]
            self._arrivals.append((arrival_host_s, sample_count))
        if self._started > cutoff:
            return False

        rate = self._samples / self.window_seconds
        self.rate_hz = rate
        self.rate_degraded = rate < self.target_sample_rate_hz
        self._counts.frequencies[self._samples] += 1
        self._low_windows += int(self.rate_degraded)
        self._low_events += int(self.rate_degraded and not self._previous_low)
        return self.rate_degraded

    def snapshot(self) -> dict[str, float | None]:
        elapsed = 0.0
        if self._last is not None and self._started is not None:
            elapsed = self._last - self._started
        monitored = self._completed_monitored + max(0.0, elapsed - self.window_seconds)
        elapsed += self._completed_elapsed
        distribution = self._counts.distribution()
        return {
            "rate_window_seconds": self.window_seconds,
            "effective_arrival_hz_mean": self._samples_after_start / elapsed if elapsed else None,
            **{f"instant_rate_hz_{name}": value for name, value in distribution.items()},
            "rate_below_target_window_count": self._low_windows,
            "rate_below_target_event_count": self._low_events,
            "rate_below_target_duration_s": self.rate_below_target_duration_s,
            "rate_below_target_ratio": (
                self.rate_below_target_duration_s / monitored if monitored else 0.0
            ),
        }

    def live_rate_hz(self, now_s: float, session_start_s: float) -> float | None:
        """Read the host window between notifications without advancing the sample audit."""
        cutoff = now_s - self.window_seconds + _TIME_EPSILON_S
        if session_start_s > cutoff:
            return None
        if self._last is None or self._last <= cutoff:
            return 0.0
        samples = sum(count for arrival, count in self._arrivals if cutoff < arrival <= now_s)
        return samples / self.window_seconds
