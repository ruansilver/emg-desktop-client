"""Streaming EMG grid recovery, rational FIR resampling, and arrival-rate monitoring."""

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
)
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FIR_INTERP_INFLUENCED,
    BIT_RATE_DEGRADED,
    ResamplingQualityAccumulator,
)
from emg_client.emg.rate_audit import WindowSampleCounts

_CHANNELS = BleConstants.EMG_CHANNEL_COUNT
_GRID_EPSILON = 1e-9
_TIME_EPSILON_S = 1e-12
_DEFAULT_CONFIG = EmgResamplerConfig()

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
        self.hardware_sample_rate_hz = hardware_sample_rate_hz
        self.target_sample_rate_hz = target_sample_rate_hz
        self._period_s = 1 / hardware_sample_rate_hz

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

    def take_raw_quality_intervals(self) -> tuple[RawQualityInterval, ...]:
        """Consume physical intervals from the latest push or terminal flush exactly once."""
        intervals = tuple(self._intervals)
        self._intervals.clear()
        return intervals

    def _record_gap(self, end_s: float, separation_s: float, dropout: bool) -> None:
        missing_s = separation_s - self._period_s
        self._quality.observe_gap(missing_s * 1000, dropout=dropout)
        if dropout:
            assert self._epoch_id is not None
            self._intervals.append(
                RawQualityInterval(end_s - missing_s, end_s, self._epoch_id, "dropout_gap")
            )

    def _record_epoch_break(self, previous_s: float, start_s: float, new_epoch: int) -> None:
        self._quality.clock_epoch_breaks += 1
        self._intervals.append(RawQualityInterval(previous_s, start_s, new_epoch, "epoch_break"))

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
            offsets = []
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


class _MillisecondTicks:
    """Release a bucket's first timestamp immediately and defer only its equal-time ties."""

    def __init__(self, period_s: float) -> None:
        self._period_s = period_s
        self.clear()

    def clear(self) -> None:
        self._bucket: float | None = None
        self._ties: list[tuple[np.ndarray, np.ndarray]] = []

    def drain(
        self, next_bucket: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not self._ties:
            return None
        assert self._bucket is not None
        uv = np.concatenate([values for values, _ in self._ties])
        rate = np.concatenate([flags for _, flags in self._ties])
        self._ties.clear()
        width = 0.001
        if next_bucket is not None and next_bucket > self._bucket:
            width = min(width, next_bucket - self._bucket)
        step = min(self._period_s, width / (len(uv) + 1))
        return self._bucket + np.arange(1, len(uv) + 1) * step, uv, rate

    def expand(
        self, times: np.ndarray, uv: np.ndarray, rate: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._bucket is not None and times[0] < self._bucket:
            raise ValueError("EMG millisecond tick regressed within a clock epoch")
        prefix = 0
        if self._bucket == times[0]:
            prefix = int(np.searchsorted(times, self._bucket, side="right"))
            self._ties.append((uv[:prefix].copy(), rate[:prefix].copy()))
            if prefix == len(times):
                return times[:0], uv[:0], rate[:0]

        preceding = self.drain(float(times[prefix]))
        times, uv, rate = times[prefix:], uv[prefix:], rate[prefix:]
        repeated = np.flatnonzero(np.diff(times) == 0)
        self._bucket = float(times[-1])
        if repeated.size:
            times = times.copy()
            for run in np.split(repeated, np.flatnonzero(np.diff(repeated) != 1) + 1):
                start, stop = int(run[0]), int(run[-1]) + 2
                if stop == len(times):
                    self._ties.append((uv[start + 1:].copy(), rate[start + 1:].copy()))
                    times, uv, rate = times[:start + 1], uv[:start + 1], rate[:start + 1]
                else:
                    width = min(0.001, times[stop] - times[start])
                    step = min(self._period_s, width / (stop - start))
                    times[start + 1:stop] = times[start] + np.arange(1, stop - start) * step

        if preceding is None:
            return times, uv, rate
        return (
            np.concatenate((preceding[0], times)),
            np.concatenate((preceding[1], uv)),
            np.concatenate((preceding[2], rate)),
        )


class GridPolyphaseResampler(EmgResampler):
    """Recover the nominal hardware grid, then run centered rational polyphase FIR."""

    def __init__(
        self,
        hardware_sample_rate_hz: int,
        config: EmgResamplerConfig = _DEFAULT_CONFIG,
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
        config.validate(hardware_sample_rate_hz)
        super().__init__(hardware_sample_rate_hz, config.target_sample_rate_hz)
        if not config.enabled:
            raise ValueError("Use PassthroughResampler when grid resampling is disabled")
        self._macro_gap_s = (
            self._period_s + config.max_interp_gap_ms / 1000
            + min(0.25 * self._period_s, 0.0002)
        )
        divisor = math.gcd(self.target_sample_rate_hz, hardware_sample_rate_hz)
        self._up = self.target_sample_rate_hz // divisor
        self._down = hardware_sample_rate_hz // divisor
        self._identity_ratio = self._up == self._down == 1
        self._delay_up = 0 if self._identity_ratio else config.n_half * max(self._up, self._down)
        if not self._identity_ratio:
            self._init_phases(config)
        self._ticks = _MillisecondTicks(self._period_s)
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
        return self._delay_up / (self.hardware_sample_rate_hz * self._up) * 1000

    @property
    def fir_influence_half_samples(self) -> int:
        return math.ceil(self._delay_up / self._down)

    def reset(self) -> None:
        super().reset()
        self._ticks.clear()
        self._origin_s = 0.0
        self._next_k = 0
        self._mark_epoch_break = False
        self._reset_before_valid = False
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

    def push(
        self, batch: EmgBatch, *, rate_degraded: bool | np.ndarray = False,
    ) -> EmgResampledBatch | None:
        self._intervals.clear()
        if not batch.sample_count:
            return None
        rate = _rate_flags(rate_degraded, batch.sample_count)
        times = self._accept(batch)
        blocks: list[_OutputBlock] = []
        if self._epoch_id != batch.clock_epoch_id:
            if self._epoch_id is not None:
                start = float(times[0])
                previous = self._finish_epoch(blocks, next_epoch_start=start)
                self._record_epoch_break(previous, start, batch.clock_epoch_id)
                self._mark_epoch_break = True
            self._epoch_id = batch.clock_epoch_id
            self._origin_s = float(times[0])
            self._next_k = 0

        uv = batch.raw_uv
        if batch.tick_unit == "ms":
            times, uv, rate = self._ticks.expand(times, uv, rate)
        self._consume(times, uv, rate, blocks)
        return self._pack(blocks)

    def flush_session(self) -> EmgResampledBatch | None:
        self._intervals.clear()
        blocks: list[_OutputBlock] = []
        if not self._flushed and self._epoch_id is not None:
            self._finish_epoch(blocks)
        self._flushed = True
        return self._pack(blocks)

    def _finish_epoch(
        self, blocks: list[_OutputBlock], *, next_epoch_start: float | None = None,
    ) -> float:
        pending = self._ticks.drain(next_epoch_start)
        if pending is not None:
            self._consume(*pending, blocks)
        self._ticks.clear()
        last_time = float(self._raw_times[-1])
        self._finish_segment(blocks)
        return last_time

    def _consume(
        self, times: np.ndarray, uv: np.ndarray, rate: np.ndarray, blocks: list[_OutputBlock],
    ) -> None:
        if not len(times):
            return
        previous = self._raw_times[-1] if len(self._raw_times) else times[0] - self._period_s
        dt = np.diff(times, prepend=previous)
        if (dt < 0).any():
            raise ValueError("EMG sample times must increase within a clock epoch")
        if (dt == 0).any():
            # Coincident microsecond ticks have no interpolable span. Keep the first
            # grid support; every original row remains available in the raw stream.
            keep = dt > 0
            times, uv, rate, dt = times[keep], uv[keep], rate[keep], dt[keep]
        start = 0
        for index in np.flatnonzero(dt > 1.5 * self._period_s + _TIME_EPSILON_S):
            gap_s = dt[index]
            dropout = gap_s > self._macro_gap_s + _TIME_EPSILON_S
            self._record_gap(float(times[index]), float(gap_s), dropout)
            if dropout:
                self._append_raw(times[start:index], uv[start:index], rate[start:index], blocks)
                self._finish_segment(blocks)
                until = self._grid_index(
                    float(times[index]), self.target_sample_rate_hz, round_up=True,
                )
                self._emit_fill(until, bool(rate[index]), blocks)
                # A short dropout can fit between two target ticks. Keep its
                # boundary until the first valid FIR output, possibly at flush.
                self._reset_before_valid = True
                start = int(index)
        self._append_raw(times[start:], uv[start:], rate[start:], blocks)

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
        # Device time can have a large absolute uptime even in a short session.
        epsilon = max(_GRID_EPSILON, math.ulp(t) * fs)
        return math.ceil(index - epsilon) if round_up else math.floor(index + epsilon)

    def _finish_segment(self, blocks: list[_OutputBlock]) -> None:
        if len(self._raw_times):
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
        assert self._segment_n_start is not None
        assert self._epoch_id is not None
        segment_k_start = (self._segment_n_start * self._up + self._down - 1) // self._down
        first = max(self._next_k, segment_k_start)
        last_n = self._grid_base + len(self._grid_values) - 1
        if final:
            last = self._grid_index(float(self._raw_times[-1]), self.target_sample_rate_hz)
        else:
            last = ((last_n + 1) * self._up - 1 - self._delay_up) // self._down

        if not len(self._grid_values) or last < first:
            if final:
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


class PassthroughResampler(EmgResampler):
    """Keep every arrival and its raw timestamp, signaling filter resets separately."""

    def __init__(self, hardware_sample_rate_hz: int, *, filter_reset_gap_ms: float = 10.0) -> None:
        super().__init__(hardware_sample_rate_hz, hardware_sample_rate_hz)
        if not 2 <= filter_reset_gap_ms <= 100:
            raise ValueError("Passthrough reset gap must be in [2, 100] ms")
        self._reset_gap_s = (
            self._period_s
            + filter_reset_gap_ms / 1000
            + min(0.25 * self._period_s, 0.0002)
        )
        self.reset()

    @property
    def lookahead_ms(self) -> float:
        return 0.0

    @property
    def fir_influence_half_samples(self) -> int:
        return 0

    def reset(self) -> None:
        super().reset()
        self._last_time: float | None = None

    def push(
        self, batch: EmgBatch, *, rate_degraded: bool | np.ndarray = False,
    ) -> EmgResampledBatch | None:
        self._intervals.clear()
        if not batch.sample_count:
            return None
        rate = _rate_flags(rate_degraded, batch.sample_count)
        times = self._accept(batch)
        previous = self._last_time
        status = rate.astype(np.uint8) * BIT_RATE_DEGRADED
        if self._epoch_id != batch.clock_epoch_id:
            if self._epoch_id is not None:
                assert previous is not None
                self._record_epoch_break(previous, float(times[0]), batch.clock_epoch_id)
                status[0] |= BIT_AFTER_EPOCH_BREAK
            previous = None
            self._epoch_id = batch.clock_epoch_id

        dt = np.diff(times, prepend=times[0] if previous is None else previous)
        if dt[0] < 0:
            raise ValueError("EMG sample times regressed within a clock epoch")
        resets = (dt > 1.5 * self._period_s + _TIME_EPSILON_S) & (
            dt > self._reset_gap_s + _TIME_EPSILON_S
        )
        for index in np.flatnonzero(dt > 1.5 * self._period_s + _TIME_EPSILON_S):
            self._record_gap(float(times[index]), float(dt[index]), bool(resets[index]))
        reset_indices = tuple(np.flatnonzero(resets).tolist())
        self._last_time = float(times[-1])
        block = _OutputBlock(times, batch.raw_uv, status, self._epoch_id, reset_indices)
        return self._pack([block])

    def flush_session(self) -> EmgResampledBatch | None:
        self._intervals.clear()
        self._flushed = True
        return None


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
