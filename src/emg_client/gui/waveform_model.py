"""Single-writer three-layer GUI history and true-timeline peak envelopes.

Logical ranges count from the oldest retained sample. Cache results own their
memory and are read-only; no consumer can hold a view into a subsequently
overwritten ring. View settings and frozen offsets belong to each monitor.

1.2.1 three-layer separation:
- `raw_arrival`: independent real-arrival ring (`EmgBatch` from SHM v3 `raw_ring`),
  preserving real device timestamps (`t_stream_s`) and slot/time gaps.
- `unfiltered_grid`: standardized grid before filtering (`EmgStandardizedBatch.resampled_uv`).
- `filtered`: final filtered/rectified/normalized output (`EmgStandardizedBatch.filtered_uv`).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from emg_client.emg.contracts import BleConstants, EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
)

Envelope = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
DEFAULT_WAVEFORM_SAMPLE_RATE_HZ = BleConstants.DEFAULT_SAMPLE_RATE_HZ
WAVEFORM_LAYERS: tuple[str, ...] = ("raw_arrival", "unfiltered_grid", "filtered")


@dataclass(frozen=True, slots=True)
class LayerCursorSample:
    """Anti-gap point query result for one waveform layer at an exact timestamp."""

    layer: str
    state: str  # "valid" | "interpolated" | "warmup" | "gap" | "disabled"
    value: float | None
    unit: str
    sample_time_s: float | None
    status_label: str


@dataclass(frozen=True, slots=True)
class TimeAxisLayerEnvelope:
    """Immutable true-timeline decimation result for one waveform display layer."""

    layer: str
    x_frac: np.ndarray
    minima: np.ndarray
    maxima: np.ndarray
    gaps: np.ndarray
    warmup_bins: np.ndarray
    t_start: float
    t_end: float
    is_binned: bool
    bin_width_frac: float

    @property
    def point_count(self) -> int:
        return int(self.x_frac.size)

    @property
    def nbytes(self) -> int:
        return (
            self.x_frac.nbytes
            + self.minima.nbytes
            + self.maxima.nbytes
            + self.gaps.nbytes
            + self.warmup_bins.nbytes
        )


def _spans_for(head: int, count: int, capacity: int, start: int, stop: int) -> Iterator[
    tuple[slice, int]
]:
    if not 0 <= start <= stop <= count:
        raise ValueError("waveform range must be within retained history")
    size = stop - start
    if not size:
        return
    first = (head - count + start) % capacity
    take = min(size, capacity - first)
    yield slice(first, first + take), 0
    if take < size:
        yield slice(0, size - take), take


class EmgRingBufferModel(QObject):
    """One shared three-layer history observed by main workbench and zoom dialogs."""

    appended = Signal(object, int)
    raw_appended = Signal(object)
    std_cleared = Signal()
    cleared = Signal()
    sample_rate_changed = Signal(int)

    def __init__(
        self,
        *,
        channels: int = BleConstants.EMG_CHANNEL_COUNT,
        sample_rate_hz: int = DEFAULT_WAVEFORM_SAMPLE_RATE_HZ,
        raw_sample_rate_hz: int | None = None,
        history_seconds: float = 6.0,
    ) -> None:
        super().__init__()  # Lifetime follows Python owners, not one particular view.
        if channels <= 0 or sample_rate_hz <= 0 or history_seconds <= 0:
            raise ValueError("channels, sample rate, and history duration must be positive")
        if raw_sample_rate_hz is not None and raw_sample_rate_hz <= 0:
            raise ValueError("raw sample rate must be positive")
        self.channels = int(channels)
        self.sample_rate_hz = int(sample_rate_hz)
        self.raw_sample_rate_hz = (
            int(sample_rate_hz) if raw_sample_rate_hz is None else int(raw_sample_rate_hz)
        )
        self.history_seconds = float(history_seconds)

        # Primary / standardized ring (legacy-compatible public attributes).
        self.head = self.count = 0
        self.next_seq: int | None = None
        self._last_clock_epoch: int | None = None
        self._last_time_s: float | None = None
        self._std_written_total = 0
        self._std_monotonic_origin = 0
        self.output_unit: str = "uV"
        self.last_std_has_filtered: bool | None = None
        self._has_dedicated_std = False

        # Independent real-arrival ring (populated by append_raw_batch from SHM v3 raw_ring).
        self.raw_arrival_head = self.raw_arrival_count = 0
        self.raw_arrival_next_seq: int | None = None
        self._raw_last_slot: int | None = None
        self._raw_last_epoch: int | None = None
        self._raw_last_time_s: float | None = None
        self._raw_written_total = 0
        self._raw_monotonic_origin = 0
        self._has_dedicated_raw = False

        self.generation = 0
        self.write_batches = 0
        self._allocate(max(1, round(self.sample_rate_hz * self.history_seconds)))
        self._allocate_raw_arrival(
            max(1, round(self.raw_sample_rate_hz * self.history_seconds))
        )
        self.decimator = WaveformDecimator(self)

    def _allocate(self, capacity: int) -> None:
        self.capacity = capacity
        self.raw = np.full((capacity, self.channels), np.nan, dtype=np.float64)
        self.filtered = np.full_like(self.raw, np.nan)
        self.times = np.full(capacity, np.nan, dtype=np.float64)
        self.epochs = np.full(capacity, -1, dtype=np.int64)
        self.has_filtered_flags = np.zeros(capacity, dtype=bool)
        self.seq = np.full(capacity, -1, dtype=np.int64)
        self.break_before = np.zeros(capacity, dtype=bool)
        self._standardized_break = np.zeros(capacity, dtype=bool)
        self.sample_status = np.zeros(capacity, dtype=np.uint8)
        self.warmup = np.zeros(capacity, dtype=bool)

    def _allocate_raw_arrival(self, capacity: int) -> None:
        self.raw_arrival_capacity = capacity
        self.raw_arrival_values = np.full((capacity, self.channels), np.nan, dtype=np.float64)
        self.raw_arrival_times = np.full(capacity, np.nan, dtype=np.float64)
        self.raw_arrival_slots = np.full(capacity, -1, dtype=np.int64)
        self.raw_arrival_epochs = np.full(capacity, -1, dtype=np.int64)
        self.raw_arrival_seq = np.full(capacity, -1, dtype=np.int64)
        self.raw_arrival_flags = np.zeros(capacity, dtype=np.uint8)
        self.raw_arrival_break_before = np.zeros(capacity, dtype=bool)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (
            self.raw, self.filtered, self.times, self.epochs, self.has_filtered_flags,
            self.seq, self.break_before, self._standardized_break,
            self.warmup, self.sample_status,
            self.raw_arrival_values, self.raw_arrival_times, self.raw_arrival_slots,
            self.raw_arrival_epochs, self.raw_arrival_seq, self.raw_arrival_flags,
            self.raw_arrival_break_before,
        ))

    @property
    def total_sample_count(self) -> int:
        return self.count if self.count > 0 else self.raw_arrival_count

    @property
    def has_any_data(self) -> bool:
        return self.count > 0 or self.raw_arrival_count > 0

    def _require_writer(self) -> None:
        if QThread.currentThread() != self.thread():
            raise RuntimeError("waveform history must be written on its owning GUI thread")

    def _changed(self) -> None:
        self.generation += 1
        self.decimator.invalidate()

    def spans(self, start: int, stop: int) -> Iterator[tuple[slice, int]]:
        """Yield at most two basic slices and their offsets in the primary ring."""
        return _spans_for(self.head, self.count, self.capacity, start, stop)

    def raw_arrival_spans(self, start: int, stop: int) -> Iterator[tuple[slice, int]]:
        """Yield at most two basic slices and their offsets in the independent raw ring."""
        return _spans_for(
            self.raw_arrival_head,
            self.raw_arrival_count,
            self.raw_arrival_capacity,
            start,
            stop,
        )

    def ordered_indices(self) -> np.ndarray:
        """Compatibility/inspection helper; the renderer uses spans instead."""
        return (self.head - self.count + np.arange(self.count)) % self.capacity

    def raw_arrival_ordered_indices(self) -> np.ndarray:
        return (
            self.raw_arrival_head - self.raw_arrival_count + np.arange(self.raw_arrival_count)
        ) % self.raw_arrival_capacity

    def append_raw_batch(
        self,
        batch: EmgBatch,
        *,
        sample_rate_hz: int | None = None,
    ) -> None:
        """Append real arrived raw samples into the independent `raw_arrival` ring."""
        self._require_writer()
        if not isinstance(batch, EmgBatch):
            raise TypeError("batch must be an EmgBatch")
        values = batch.raw_uv
        if values.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {values.shape[1]}")
        if sample_rate_hz is not None and int(sample_rate_hz) > 0:
            if int(sample_rate_hz) != self.raw_sample_rate_hz:
                self.set_raw_sample_rate(int(sample_rate_hz))
        original_size = batch.sample_count
        if not original_size:
            return

        times_full = batch.t_device_s if batch.t_stream_s is None else batch.t_stream_s
        trim = max(0, original_size - self.raw_arrival_capacity)
        size = original_size - trim
        first_seq = int(batch.seq_start) + trim
        times = np.asarray(times_full[trim:], dtype=np.float64)
        period_s = 1.0 / max(1, self.raw_sample_rate_hz)

        breaks = np.zeros(size, dtype=bool)
        if batch.slot_nums is not None:
            slots = np.asarray(batch.slot_nums[trim:], dtype=np.int64)
            if size > 1:
                breaks[1:] |= np.diff(slots) != 1
            if not trim and self._raw_last_slot is not None:
                breaks[0] |= int(slots[0]) != self._raw_last_slot + 1
            elif trim:
                breaks[0] |= int(slots[0]) != int(batch.slot_nums[trim - 1]) + 1
            self._raw_last_slot = int(slots[-1])
        else:
            slots = np.full(size, -1, dtype=np.int64)
            if not trim and self.raw_arrival_next_seq is not None:
                breaks[0] |= int(batch.seq_start) != self.raw_arrival_next_seq
            self._raw_last_slot = None

        if size > 1:
            dt = np.diff(times)
            breaks[1:] |= (dt <= 0.0) | (dt > 1.5 * period_s + 1e-9)
            reg_inner = np.flatnonzero(dt <= 0.0)
        else:
            reg_inner = np.empty(0, dtype=np.intp)
        reg_at_start = False
        if not trim and self._raw_last_time_s is not None:
            dt0 = float(times[0]) - self._raw_last_time_s
            reg_at_start = dt0 <= 0.0
            breaks[0] |= reg_at_start | (dt0 > 1.5 * period_s + 1e-9)
        if reg_inner.size:
            self._raw_monotonic_origin = self._raw_written_total + int(reg_inner[-1]) + 1
        elif reg_at_start:
            self._raw_monotonic_origin = self._raw_written_total
        if not trim and self._raw_last_epoch is not None:
            breaks[0] |= int(batch.clock_epoch_id) != self._raw_last_epoch

        self._raw_last_time_s = float(times[-1])
        self._raw_last_epoch = int(batch.clock_epoch_id)
        self.raw_arrival_next_seq = int(batch.seq_start) + original_size

        flags = (
            np.zeros(size, dtype=np.uint8)
            if batch.frame_flags is None
            else np.asarray(batch.frame_flags[trim:], dtype=np.uint8)
        )
        split = min(size, self.raw_arrival_capacity - self.raw_arrival_head)
        for dest, offset, length in (
            (self.raw_arrival_head, 0, split),
            (0, split, size - split),
        ):
            if not length:
                continue
            target = slice(dest, dest + length)
            src_full = slice(trim + offset, trim + offset + length)
            src_local = slice(offset, offset + length)
            self.raw_arrival_values[target] = values[src_full]
            self.raw_arrival_times[target] = times[src_local]
            self.raw_arrival_slots[target] = slots[src_local]
            self.raw_arrival_epochs[target] = int(batch.clock_epoch_id)
            self.raw_arrival_seq[target] = np.arange(
                first_seq + offset, first_seq + offset + length,
            )
            self.raw_arrival_flags[target] = flags[src_local]
            self.raw_arrival_break_before[target] = breaks[src_local]

        self.raw_arrival_head = (self.raw_arrival_head + size) % self.raw_arrival_capacity
        self.raw_arrival_count = min(self.raw_arrival_capacity, self.raw_arrival_count + size)
        self._raw_written_total += size
        self._has_dedicated_raw = True
        self.write_batches += 1
        self._changed()
        self.raw_appended.emit(batch)

    def append_std_batch(
        self, batch: EmgStandardizedBatch, *, warmup_samples: int = 0,
    ) -> None:
        """Append standardized grid and filtered output rows into the primary `std` ring."""
        if not isinstance(batch, EmgStandardizedBatch):
            raise TypeError("batch must be an EmgStandardizedBatch")
        self.append_batch(batch, warmup_samples=warmup_samples)

    def append_batch(
        self, batch: EmgBatch | EmgStandardizedBatch, *, warmup_samples: int = 0,
    ) -> None:
        self._require_writer()
        if isinstance(batch, EmgStandardizedBatch):
            values = batch.resampled_uv
            if self.sample_rate_hz != batch.sample_rate_hz:
                self.set_sample_rate(batch.sample_rate_hz)
            self._has_dedicated_std = True
            self.output_unit = batch.output_unit
            self.last_std_has_filtered = batch.filtered_uv is not None
        elif isinstance(batch, EmgBatch):
            values = batch.raw_uv
        else:
            raise TypeError("batch must be an EmgBatch or EmgStandardizedBatch")
        if values.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {values.shape[1]}")
        original_size = batch.sample_count
        if not original_size:
            return
        trim = max(0, original_size - self.capacity)
        size = original_size - trim
        first_seq = int(batch.seq_start) + trim
        gap = not trim and self.next_seq is not None and int(batch.seq_start) != self.next_seq
        times_src = (
            batch.t_stream_s
            if batch.t_stream_s is not None
            else (batch.t_device_s if isinstance(batch, EmgBatch) else None)
        )
        times = (
            np.asarray(times_src[trim:], dtype=np.float64)
            if times_src is not None
            else np.arange(first_seq, first_seq + size, dtype=np.float64)
            / max(1, self.sample_rate_hz)
        )
        period_s = 1.0 / max(1, self.sample_rate_hz)

        if size > 1:
            dt_all = np.diff(times)
            reg_std_inner = np.flatnonzero(dt_all <= 0.0)
        else:
            dt_all = np.empty(0, dtype=np.float64)
            reg_std_inner = np.empty(0, dtype=np.intp)
        reg_std_start = (
            not trim and self._last_time_s is not None and float(times[0]) <= self._last_time_s
        )
        if reg_std_inner.size:
            self._std_monotonic_origin = self._std_written_total + int(reg_std_inner[-1]) + 1
        elif reg_std_start:
            self._std_monotonic_origin = self._std_written_total

        if isinstance(batch, EmgStandardizedBatch):
            status = batch.sample_status[trim:]
            dropout = (status & BIT_DROPOUT_FILL) != 0
            breaks = (status & BIT_AFTER_EPOCH_BREAK) != 0
            previous_status = self.sample_status[self.head - 1] if self.count else 0
            if trim:
                previous_status = batch.sample_status[trim - 1]
            breaks[0] |= bool(previous_status & BIT_DROPOUT_FILL) and not dropout[0]
            breaks[1:] |= dropout[:-1] & ~dropout[1:]
            breaks[0] |= gap or (
                not trim and self._last_clock_epoch is not None
                and batch.clock_epoch_id != self._last_clock_epoch
            )
            if size > 1:
                breaks[1:] |= (dt_all <= 0.0) | (dt_all > 1.5 * period_s + 1e-6)
            if not trim and self._last_time_s is not None:
                dt0 = float(times[0]) - self._last_time_s
                breaks[0] |= (dt0 <= 0.0) | (dt0 > 1.5 * period_s + 1e-6)
        self._last_clock_epoch = batch.clock_epoch_id
        self._last_time_s = float(times[-1])
        self.next_seq = int(batch.seq_start) + original_size
        warm_count = min(size, max(0, int(warmup_samples) - trim))
        has_filt = batch.filtered_uv is not None
        split = min(size, self.capacity - self.head)
        # Contiguous slice assignments avoid scatter indices and large temporary matrices.
        for dest, offset, length in (
            (self.head, 0, split), (0, split, size - split),
        ):
            if not length:
                continue
            target = slice(dest, dest + length)
            source = slice(trim + offset, trim + offset + length)
            local = slice(offset, offset + length)
            self.raw[target] = values[source]
            self.filtered[target] = (
                np.nan if batch.filtered_uv is None else batch.filtered_uv[source]
            )
            self.times[target] = times[local]
            self.epochs[target] = int(batch.clock_epoch_id)
            self.has_filtered_flags[target] = has_filt
            self.seq[target] = np.arange(first_seq + offset, first_seq + offset + length)
            if isinstance(batch, EmgStandardizedBatch):
                self._standardized_break[target] = breaks[local]
                self.sample_status[target] = status[local]
                missing = dropout[local]
                if missing.any():
                    self.raw[target][missing] = np.nan
                    self.filtered[target][missing] = np.nan
            else:
                self._standardized_break[target] = False
                self.sample_status[target] = 0
                warm_length = min(length, max(0, warm_count - offset))
                self.sample_status[dest:dest + warm_length] = BIT_FILTER_WARMUP
            self.warmup[target] = self.sample_status[target] & BIT_FILTER_WARMUP
            self.break_before[target] = self._standardized_break[target]
        self.break_before[self.head] |= gap
        self.head = (self.head + size) % self.capacity
        self.count = min(self.capacity, self.count + size)
        self._std_written_total += size
        self.write_batches += 1
        self._changed()
        self.appended.emit(batch, int(warmup_samples))

    def clear_std(self) -> None:
        """Clear only the standardized ring, preserving raw-arrival history."""
        self._require_writer()
        self.head = self.count = 0
        self.next_seq = None
        self._last_clock_epoch = None
        self._last_time_s = None
        self._std_written_total = 0
        self._std_monotonic_origin = 0
        self.last_std_has_filtered = None
        self._has_dedicated_std = False
        self._changed()
        self.std_cleared.emit()

    def clear(self) -> None:
        self._require_writer()
        self.head = self.count = 0
        self.next_seq = None
        self._last_clock_epoch = None
        self._last_time_s = None
        self._std_written_total = 0
        self._std_monotonic_origin = 0
        self.output_unit = "uV"
        self.last_std_has_filtered = None
        self._has_dedicated_std = False

        self.raw_arrival_head = self.raw_arrival_count = 0
        self.raw_arrival_next_seq = None
        self._raw_last_slot = None
        self._raw_last_epoch = None
        self._raw_last_time_s = None
        self._raw_written_total = 0
        self._raw_monotonic_origin = 0
        self._has_dedicated_raw = False

        self._changed()
        self.cleared.emit()

    def set_raw_sample_rate(self, sample_rate_hz: int) -> None:
        self._require_writer()
        if sample_rate_hz <= 0:
            raise ValueError("raw sample rate must be positive")
        self.raw_sample_rate_hz = int(sample_rate_hz)
        capacity = max(1, round(self.raw_sample_rate_hz * self.history_seconds))
        if capacity != self.raw_arrival_capacity:
            keep = min(self.raw_arrival_count, capacity)
            old_arrays = (
                self.raw_arrival_values,
                self.raw_arrival_times,
                self.raw_arrival_slots,
                self.raw_arrival_epochs,
                self.raw_arrival_seq,
                self.raw_arrival_flags,
                self.raw_arrival_break_before,
            )
            spans = list(
                self.raw_arrival_spans(self.raw_arrival_count - keep, self.raw_arrival_count)
            )
            self._allocate_raw_arrival(capacity)
            for old, new in zip(
                old_arrays,
                (
                    self.raw_arrival_values,
                    self.raw_arrival_times,
                    self.raw_arrival_slots,
                    self.raw_arrival_epochs,
                    self.raw_arrival_seq,
                    self.raw_arrival_flags,
                    self.raw_arrival_break_before,
                ),
                strict=True,
            ):
                for source, offset in spans:
                    new[offset:offset + source.stop - source.start] = old[source]
            self.raw_arrival_count = keep
            self.raw_arrival_head = keep % capacity
        self._changed()

    def set_sample_rate(self, sample_rate_hz: int) -> None:
        self._require_writer()
        if sample_rate_hz <= 0:
            raise ValueError("sample rate must be positive")
        self.sample_rate_hz = int(sample_rate_hz)
        capacity = max(1, round(self.sample_rate_hz * self.history_seconds))
        if capacity != self.capacity:
            keep = min(self.count, capacity)
            old_arrays = (
                self.raw, self.filtered, self.times, self.epochs, self.has_filtered_flags,
                self.seq, self.break_before, self._standardized_break,
                self.warmup, self.sample_status,
            )
            spans = list(self.spans(self.count - keep, self.count))
            self._allocate(capacity)
            for old, new in zip(old_arrays, (
                self.raw, self.filtered, self.times, self.epochs, self.has_filtered_flags,
                self.seq, self.break_before, self._standardized_break,
                self.warmup, self.sample_status,
            ), strict=True):
                for source, offset in spans:
                    new[offset:offset + source.stop - source.start] = old[source]
            self.count = keep
            self.head = keep % capacity
        if not self._has_dedicated_raw:
            self.raw_sample_rate_hz = self.sample_rate_hz
        self._changed()
        self.sample_rate_changed.emit(self.sample_rate_hz)

    def _monotonic_ring_bounds(
        self, times_arr: np.ndarray, head: int, count: int, capacity: int, sample_rate_hz: int,
    ) -> tuple[float, float] | None:
        if count <= 0:
            return None
        newest_idx = (head - 1) % capacity
        oldest_idx = (head - count) % capacity
        t_last = float(times_arr[newest_idx])
        t_first = float(times_arr[oldest_idx])
        if not (math.isfinite(t_first) and math.isfinite(t_last)):
            return None
        period_s = 1.0 / max(1, sample_rate_hz)
        if t_last < t_first:
            # Find start of the latest monotonic suffix if a synthetic clock reset occurred.
            ordered = (head - count + np.arange(count)) % capacity
            t_seq = times_arr[ordered]
            regressions = np.flatnonzero(np.diff(t_seq) <= 0.0)
            if regressions.size:
                t_first = float(t_seq[int(regressions[-1]) + 1])
        return (t_first, t_last + period_s)

    def time_bounds(self, layers: Sequence[str] | None = None) -> tuple[float, float] | None:
        """Return `(earliest_t_s, latest_t_s_exclusive)` across active layers with data."""
        requested = set(WAVEFORM_LAYERS if layers is None else layers)
        bounds: list[tuple[float, float]] = []

        use_raw_ring = (
            "raw_arrival" in requested
            and self.raw_arrival_count > 0
        )
        use_primary_ring = (
            self.count > 0
            and (
                "unfiltered_grid" in requested
                or "filtered" in requested
                or ("raw_arrival" in requested and not self._has_dedicated_raw)
            )
        )
        if use_raw_ring:
            b = self._monotonic_ring_bounds(
                self.raw_arrival_times,
                self.raw_arrival_head,
                self.raw_arrival_count,
                self.raw_arrival_capacity,
                self.raw_sample_rate_hz,
            )
            if b is not None:
                bounds.append(b)
        if use_primary_ring:
            b = self._monotonic_ring_bounds(
                self.times, self.head, self.count, self.capacity, self.sample_rate_hz,
            )
            if b is not None:
                bounds.append(b)
        if not bounds:
            # Fallback to whichever ring has data if requested layer is currently empty.
            for arr, h, c, cap, fs in (
                (self.times, self.head, self.count, self.capacity, self.sample_rate_hz),
                (
                    self.raw_arrival_times,
                    self.raw_arrival_head,
                    self.raw_arrival_count,
                    self.raw_arrival_capacity,
                    self.raw_sample_rate_hz,
                ),
            ):
                b = self._monotonic_ring_bounds(arr, h, c, cap, fs)
                if b is not None:
                    bounds.append(b)
        if not bounds:
            return None
        return (min(b[0] for b in bounds), max(b[1] for b in bounds))

    def _find_bracket_in_spans(
        self,
        times_arr: np.ndarray,
        span_list: list[tuple[slice, int]],
        t_query: float,
    ) -> tuple[int | None, int | None]:
        """O(log N) zero-copy bracket lookup across at most two monotonic ring slices.

        Returns physical ring indices `(left_phys, right_phys)` such that
        `times[left_phys] <= t_query <= times[right_phys]` (with either endpoint
        `None` if `t_query` lies strictly outside the retained suffix).
        """
        if not span_list:
            return (None, None)
        s0 = span_list[0][0]
        t_first = float(times_arr[s0.start])
        if t_query < t_first:
            return (None, s0.start)
        s_last = span_list[-1][0]
        t_last = float(times_arr[s_last.stop - 1])
        if t_query > t_last:
            return (s_last.stop - 1, None)

        if len(span_list) == 2:
            s1 = span_list[1][0]
            t_s0_end = float(times_arr[s0.stop - 1])
            t_s1_start = float(times_arr[s1.start])
            if t_s0_end < t_query < t_s1_start:
                return (s0.stop - 1, s1.start)
            target_span = s0 if t_query <= t_s0_end else s1
        else:
            target_span = s0

        sub = times_arr[target_span]
        pos = int(np.searchsorted(sub, t_query, side="left"))
        if pos <= 0:
            return (target_span.start, target_span.start)
        if pos >= sub.size:
            last_idx = target_span.stop - 1
            return (last_idx, last_idx)
        phys_right = target_span.start + pos
        if float(times_arr[phys_right]) == t_query:
            return (phys_right, phys_right)
        return (phys_right - 1, phys_right)

    def sample_layer_at_time(
        self,
        layer: str,
        t_query: float,
        channel: int,
        *,
        filtered_unit: str = "µV",
    ) -> LayerCursorSample:
        """Query one layer at `t_query` without ever snapping across real gaps or dropout holes."""
        if layer not in WAVEFORM_LAYERS:
            raise ValueError(f"Unknown waveform layer {layer!r}; expected one of {WAVEFORM_LAYERS}")
        if not 0 <= channel < self.channels:
            raise ValueError(f"channel must be in 0..{self.channels - 1}")
        unit = filtered_unit if layer == "filtered" else "µV"

        def _gap() -> LayerCursorSample:
            return LayerCursorSample(
                layer=layer,
                state="gap",
                value=None,
                unit=unit,
                sample_time_s=None,
                status_label="缺口（无数据）",
            )

        if not math.isfinite(t_query):
            return _gap()

        # Resolve source arrays and monotonic spans without copying ring data.
        use_raw_ring = layer == "raw_arrival" and self._has_dedicated_raw
        if use_raw_ring:
            if self.raw_arrival_count <= 0:
                return _gap()
            start_log = max(
                0,
                self.raw_arrival_count - (self._raw_written_total - self._raw_monotonic_origin),
            )
            span_list = list(self.raw_arrival_spans(start_log, self.raw_arrival_count))
            times_arr = self.raw_arrival_times
            values_arr = self.raw_arrival_values
            breaks_arr = self.raw_arrival_break_before
            slots_arr: np.ndarray | None = self.raw_arrival_slots
            status_arr: np.ndarray | None = None
            warmup_arr: np.ndarray | None = None
            fs = max(1, self.raw_sample_rate_hz)
        else:
            if layer == "raw_arrival" and self._has_dedicated_std:
                return _gap()
            if self.count <= 0:
                return _gap()
            start_log = max(
                0,
                self.count - (self._std_written_total - self._std_monotonic_origin),
            )
            span_list = list(self.spans(start_log, self.count))
            times_arr = self.times
            values_arr = self.filtered if layer == "filtered" else self.raw
            breaks_arr = self.break_before
            slots_arr = None
            status_arr = self.sample_status
            warmup_arr = self.warmup if layer == "filtered" else None
            fs = max(1, self.sample_rate_hz)

        dt_nom = 1.0 / fs
        edge_tol = 0.55 * dt_nom + 1e-6
        cont_max_dt = 1.5 * dt_nom + 1e-6

        left_idx, right_idx = self._find_bracket_in_spans(times_arr, span_list, float(t_query))
        if left_idx is None and right_idx is None:
            return _gap()

        picked: int | None = None
        if left_idx is not None and right_idx is not None:
            if left_idx == right_idx:
                picked = left_idx
            else:
                t_l = float(times_arr[left_idx])
                t_r = float(times_arr[right_idx])
                dt = t_r - t_l
                slot_gap = (
                    slots_arr is not None
                    and int(slots_arr[left_idx]) >= 0
                    and int(slots_arr[right_idx]) >= 0
                    and int(slots_arr[right_idx]) != int(slots_arr[left_idx]) + 1
                )
                is_continuous = (
                    not bool(breaks_arr[right_idx])
                    and not slot_gap
                    and 0.0 < dt <= cont_max_dt
                )
                d_l = abs(t_query - t_l)
                d_r = abs(t_r - t_query)
                if is_continuous:
                    picked = left_idx if d_l <= d_r else right_idx
                else:
                    # Strictly refuse to snap across a gap/break: only accept if directly on
                    # a valid boundary sample within half a sample period.
                    if d_l <= d_r and d_l <= edge_tol:
                        picked = left_idx
                    elif d_r < d_l and d_r <= edge_tol:
                        picked = right_idx
                    else:
                        return _gap()
        elif left_idx is not None:
            if abs(t_query - float(times_arr[left_idx])) <= edge_tol:
                picked = left_idx
            else:
                return _gap()
        elif right_idx is not None:
            if abs(float(times_arr[right_idx]) - t_query) <= edge_tol:
                picked = right_idx
            else:
                return _gap()

        if picked is None:
            return _gap()

        t_sample = float(times_arr[picked])
        if not math.isfinite(t_sample):
            return _gap()

        status_val = int(status_arr[picked]) if status_arr is not None else 0
        if status_val & BIT_DROPOUT_FILL:
            return _gap()

        if layer == "filtered" and (
            (warmup_arr is not None and bool(warmup_arr[picked]))
            or (status_val & BIT_FILTER_WARMUP)
        ):
            return LayerCursorSample(
                layer=layer,
                state="warmup",
                value=None,
                unit=unit,
                sample_time_s=t_sample,
                status_label="预热",
            )

        val = float(values_arr[picked, channel])
        if not math.isfinite(val):
            return _gap()

        if status_val & BIT_DIRECT_INTERPOLATED:
            return LayerCursorSample(
                layer=layer,
                state="interpolated",
                value=val,
                unit=unit,
                sample_time_s=t_sample,
                status_label="插值",
            )

        return LayerCursorSample(
            layer=layer,
            state="valid",
            value=val,
            unit=unit,
            sample_time_s=t_sample,
            status_label="",
        )


class WaveformDecimator:
    """Exact legacy min/max envelopes plus 1.2.1 true-timeline three-layer decimation."""

    def __init__(self, model: EmgRingBufferModel) -> None:
        # Model owns this object; keep no second strong reference to its QObject wrapper.
        import weakref

        self._model = weakref.ref(model)
        self._cache: OrderedDict[tuple, Envelope] = OrderedDict()
        self._layer_cache: OrderedDict[tuple, TimeAxisLayerEnvelope] = OrderedDict()
        self.cache_bytes = 0
        self.cache_limit_bytes = 4 * 1024 * 1024
        self.computations = self.hits = 0
        self.sample_values_read = 0

    def invalidate(self) -> None:
        self._cache.clear()
        self._layer_cache.clear()
        self.cache_bytes = 0

    def _evict_if_needed(self, nbytes: int, *, target: str = "legacy") -> None:
        while target == "legacy" and len(self._cache) >= 8:
            _, evicted = self._cache.popitem(last=False)
            self.cache_bytes -= sum(a.nbytes for a in evicted)
        while target == "layer" and len(self._layer_cache) >= 16:
            _, evicted_layer = self._layer_cache.popitem(last=False)
            self.cache_bytes -= evicted_layer.nbytes
        while (
            (self._cache or self._layer_cache)
            and self.cache_bytes + nbytes > self.cache_limit_bytes
        ):
            if self._cache and (not self._layer_cache or target == "legacy"):
                _, evicted = self._cache.popitem(last=False)
                self.cache_bytes -= sum(a.nbytes for a in evicted)
            elif self._layer_cache:
                _, evicted_layer = self._layer_cache.popitem(last=False)
                self.cache_bytes -= evicted_layer.nbytes

    def envelope(
        self, start: int, stop: int, width: int, mode: str,
        channels: Sequence[int] | None = None,
    ) -> Envelope:
        """Exact legacy index-mapped min/max envelope for backward compatibility."""
        model = self._model()
        if model is None:
            raise RuntimeError("waveform history has been released")
        if mode not in {"raw", "filtered"}:
            raise ValueError("display mode must be 'raw' or 'filtered'")
        if not 0 <= start <= stop <= model.count:
            raise ValueError("waveform range must be within retained history")
        selected = tuple(range(model.channels)) if channels is None else tuple(channels)
        if any(not 0 <= ch < model.channels for ch in selected):
            raise ValueError("channel is out of range")
        count = stop - start
        bins = min(max(0, int(width)), count)
        key = (model.generation, start, stop, bins, mode, selected)
        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self.computations += 1
        # Preserve the public full-channel axes; unrequested channels are NaN.
        minima = np.full((bins, model.channels), np.nan)
        maxima = np.full_like(minima, np.nan)
        gaps = np.zeros(bins, dtype=bool)
        warmup_bins = np.zeros(bins, dtype=bool)
        if bins:
            starts = np.arange(bins + 1, dtype=np.int64) * count // bins
            mixed = np.zeros(bins, dtype=bool)
            source = model.raw if mode == "raw" else model.filtered
            channel_spans: list[slice] = []
            for ch in selected:
                if channel_spans and channel_spans[-1].stop == ch:
                    channel_spans[-1] = slice(channel_spans[-1].start, ch + 1)
                else:
                    channel_spans.append(slice(ch, ch + 1))
            for span, offset in model.spans(start, stop):
                length = span.stop - span.start
                breaks = np.flatnonzero(model.break_before[span])
                standardized = model._standardized_break[span][breaks]
                gap_bins = (breaks[~standardized] + offset) * bins // count
                gaps[gap_bins[gap_bins > 0]] = True
                if standardized.any():
                    # A pixel straddling two segments cannot represent both envelopes.
                    positions = breaks[standardized] + offset
                    columns = np.searchsorted(starts[1:], positions, side="right")
                    gaps[columns[columns > 0]] = True
                    mixed[columns[positions != starts[columns]]] = True
                warm = model.warmup[span]
                if mode == "filtered" and warm.any():
                    warmup_bins[(np.flatnonzero(warm) + offset) * bins // count] = True
                    # Reduce basic slices of valid runs, never a full masked sample copy.
                    edges = np.flatnonzero(np.diff(np.r_[False, ~warm, False]))
                    runs = zip(edges[::2], edges[1::2], strict=True)
                else:
                    runs = ((0, length),)
                for lo, hi in runs:
                    first = int(np.searchsorted(starts[1:], offset + lo, side="right"))
                    last = int(np.searchsorted(starts[:-1], offset + hi, side="left"))
                    local_starts = np.maximum(starts[first:last], offset + lo) - offset - lo
                    for ch in channel_spans:
                        values = source[span.start + lo:span.start + hi, ch]
                        minima[first:last, ch] = np.fmin(
                            minima[first:last, ch],
                            np.fmin.reduceat(values, local_starts, axis=0),
                        )
                        maxima[first:last, ch] = np.fmax(
                            maxima[first:last, ch],
                            np.fmax.reduceat(values, local_starts, axis=0),
                        )
                        self.sample_values_read += values.size
            minima[~np.isfinite(minima)] = np.nan
            maxima[~np.isfinite(maxima)] = np.nan
            minima[mixed] = np.nan
            maxima[mixed] = np.nan
        result = (minima, maxima, gaps, warmup_bins)
        for a in result:
            a.setflags(write=False)
        nbytes = sum(a.nbytes for a in result)
        if nbytes <= self.cache_limit_bytes:
            self._evict_if_needed(nbytes)
            self._cache[key] = result
            self.cache_bytes += nbytes
        return result

    def _extract_ordered_ring(
        self,
        model: EmgRingBufferModel,
        layer: str,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int,
    ] | None:
        """Return (times, values, breaks, std_breaks, warmup_or_None, layer_fs) in order."""
        if layer == "raw_arrival":
            if model._has_dedicated_raw:
                if model.raw_arrival_count <= 0:
                    return None
                idx = model.raw_arrival_ordered_indices()
                return (
                    model.raw_arrival_times[idx],
                    model.raw_arrival_values[idx],
                    model.raw_arrival_break_before[idx],
                    model.raw_arrival_break_before[idx],
                    None,
                    model.raw_sample_rate_hz,
                )
            # Legacy compatibility: single-stream EmgBatch or EmgStandardizedBatch callers
            # that never pushed to the dedicated raw_arrival ring.
            if model._has_dedicated_std or model.count <= 0:
                return None
            idx = model.ordered_indices()
            return (
                model.times[idx],
                model.raw[idx],
                model.break_before[idx],
                model._standardized_break[idx],
                None,
                model.sample_rate_hz,
            )

        if layer in ("unfiltered_grid", "filtered"):
            if model.count <= 0:
                return None
            idx = model.ordered_indices()
            source = model.raw if layer == "unfiltered_grid" else model.filtered
            warm = model.warmup[idx] if layer == "filtered" else None
            return (
                model.times[idx],
                source[idx],
                model.break_before[idx],
                model._standardized_break[idx],
                warm,
                model.sample_rate_hz,
            )
        raise ValueError(f"Unknown waveform layer {layer!r}; expected one of {WAVEFORM_LAYERS}")

    def layer_envelope(
        self,
        layer: str,
        t_start: float,
        t_end: float,
        width: int,
        channels: Sequence[int] | None = None,
    ) -> TimeAxisLayerEnvelope:
        """Decimate one display layer onto the exact true-time viewport `[t_start, t_end]`."""
        model = self._model()
        if model is None:
            raise RuntimeError("waveform history has been released")
        if layer not in WAVEFORM_LAYERS:
            raise ValueError(f"Unknown waveform layer {layer!r}; expected one of {WAVEFORM_LAYERS}")
        selected = tuple(range(model.channels)) if channels is None else tuple(channels)
        if any(not 0 <= ch < model.channels for ch in selected):
            raise ValueError("channel is out of range")
        width_px = max(0, int(width))
        t0 = float(t_start)
        t1 = float(t_end)
        span_s = t1 - t0
        key = (model.generation, layer, round(t0, 9), round(t1, 9), width_px, selected)
        if key in self._layer_cache:
            self.hits += 1
            self._layer_cache.move_to_end(key)
            return self._layer_cache[key]

        self.computations += 1
        if width_px == 0 or not (math.isfinite(t0) and math.isfinite(t1) and span_s > 0.0):
            empty = TimeAxisLayerEnvelope(
                layer=layer,
                x_frac=np.empty(0, dtype=np.float64),
                minima=np.empty((0, model.channels), dtype=np.float64),
                maxima=np.empty((0, model.channels), dtype=np.float64),
                gaps=np.zeros(0, dtype=bool),
                warmup_bins=np.zeros(0, dtype=bool),
                t_start=t0,
                t_end=t1,
                is_binned=True,
                bin_width_frac=0.0,
            )
            return self._store_layer_cache(key, empty)

        extracted = self._extract_ordered_ring(model, layer)
        if extracted is None:
            empty = TimeAxisLayerEnvelope(
                layer=layer,
                x_frac=np.empty(0, dtype=np.float64),
                minima=np.empty((0, model.channels), dtype=np.float64),
                maxima=np.empty((0, model.channels), dtype=np.float64),
                gaps=np.zeros(0, dtype=bool),
                warmup_bins=np.zeros(0, dtype=bool),
                t_start=t0,
                t_end=t1,
                is_binned=True,
                bin_width_frac=0.0,
            )
            return self._store_layer_cache(key, empty)

        times_all, values_all, breaks_all, std_breaks_all, warm_all, layer_fs = extracted
        # Restrict to latest monotonic suffix if synthetic tests reset clock timestamps.
        if times_all.size > 1:
            regressions = np.flatnonzero(np.diff(times_all) <= 0.0)
            if regressions.size:
                cut = int(regressions[-1]) + 1
                times_all = times_all[cut:]
                values_all = values_all[cut:]
                breaks_all = breaks_all[cut:]
                std_breaks_all = std_breaks_all[cut:]
                if warm_all is not None:
                    warm_all = warm_all[cut:]

        lo = int(np.searchsorted(times_all, t0 - 1e-12, side="left"))
        hi = int(np.searchsorted(times_all, t1 - 1e-12, side="left"))
        if hi <= lo:
            empty = TimeAxisLayerEnvelope(
                layer=layer,
                x_frac=np.empty(0, dtype=np.float64),
                minima=np.empty((0, model.channels), dtype=np.float64),
                maxima=np.empty((0, model.channels), dtype=np.float64),
                gaps=np.zeros(0, dtype=bool),
                warmup_bins=np.zeros(0, dtype=bool),
                t_start=t0,
                t_end=t1,
                is_binned=True,
                bin_width_frac=0.0,
            )
            return self._store_layer_cache(key, empty)

        t_win = times_all[lo:hi]
        v_win = values_all[lo:hi]
        b_win = breaks_all[lo:hi].copy()
        sb_win = std_breaks_all[lo:hi]
        w_win = warm_all[lo:hi] if warm_all is not None else None

        dt_nom = 1.0 / max(1, layer_fs)
        if t_win.size > 1:
            dt_win = np.diff(t_win)
            b_win[1:] |= dt_win > 1.5 * dt_nom + 1e-6
        b_win[0] = False

        expected_samples = span_s / dt_nom
        dense = expected_samples > 1.5 * width_px
        sel_arr = np.asarray(selected, dtype=np.intp)

        if dense:
            bins = width_px
            bin_idx = np.floor((t_win - t0) * (bins / span_s)).astype(np.int64)
            np.clip(bin_idx, 0, bins - 1, out=bin_idx)

            minima = np.full((bins, model.channels), np.nan, dtype=np.float64)
            maxima = np.full((bins, model.channels), np.nan, dtype=np.float64)
            gaps = np.zeros(bins, dtype=bool)
            warmup_bins = np.zeros(bins, dtype=bool)
            mixed = np.zeros(bins, dtype=bool)

            brk_pos = np.flatnonzero(b_win)
            if brk_pos.size:
                brk_bins = bin_idx[brk_pos]
                gaps[brk_bins[brk_bins > 0]] = True
                # Any pixel column straddling a discontinuity (break falls inside the same
                # column as the preceding sample) is left blank instead of fusing segments.
                same_bin_brk = brk_pos[(brk_pos > 0) & (bin_idx[brk_pos] == bin_idx[brk_pos - 1])]
                if same_bin_brk.size:
                    std_or_raw_break = sb_win[same_bin_brk] | (layer == "raw_arrival")
                    mixed[bin_idx[same_bin_brk[std_or_raw_break]]] = True

            if w_win is not None and w_win.any():
                warmup_bins[bin_idx[w_win]] = True
                valid_mask = ~w_win
            else:
                valid_mask = None

            if valid_mask is None:
                b_use = bin_idx
                v_use = v_win[:, sel_arr]
            else:
                b_use = bin_idx[valid_mask]
                v_use = v_win[valid_mask][:, sel_arr]

            if b_use.size:
                change = np.r_[0, np.flatnonzero(np.diff(b_use)) + 1]
                unique_bins = b_use[change]
                red_min = np.fmin.reduceat(v_use, change, axis=0)
                red_max = np.fmax.reduceat(v_use, change, axis=0)
                minima[unique_bins[:, None], sel_arr[None, :]] = red_min
                maxima[unique_bins[:, None], sel_arr[None, :]] = red_max
                self.sample_values_read += v_use.size

            minima[~np.isfinite(minima)] = np.nan
            maxima[~np.isfinite(maxima)] = np.nan
            if mixed.any():
                minima[mixed] = np.nan
                maxima[mixed] = np.nan

            env = TimeAxisLayerEnvelope(
                layer=layer,
                x_frac=(np.arange(bins, dtype=np.float64) + 0.5) / bins,
                minima=minima,
                maxima=maxima,
                gaps=gaps,
                warmup_bins=warmup_bins,
                t_start=t0,
                t_end=t1,
                is_binned=True,
                bin_width_frac=1.0 / bins,
            )
            return self._store_layer_cache(key, env)

        # Sparse / zoomed-in regime: exact true-time coordinates with zero accidental gaps.
        count_win = int(t_win.size)
        x_frac = np.clip((t_win - t0) / span_s, 0.0, 1.0)
        minima = np.full((count_win, model.channels), np.nan, dtype=np.float64)
        maxima = np.full((count_win, model.channels), np.nan, dtype=np.float64)
        vals_sel = v_win[:, sel_arr].copy()
        self.sample_values_read += vals_sel.size
        if w_win is not None and w_win.any():
            vals_sel[w_win] = np.nan
            warmup_bins = w_win.copy()
        else:
            warmup_bins = np.zeros(count_win, dtype=bool)
        vals_sel[~np.isfinite(vals_sel)] = np.nan
        minima[:, sel_arr] = vals_sel
        maxima[:, sel_arr] = vals_sel

        env = TimeAxisLayerEnvelope(
            layer=layer,
            x_frac=x_frac,
            minima=minima,
            maxima=maxima,
            gaps=b_win,
            warmup_bins=warmup_bins,
            t_start=t0,
            t_end=t1,
            is_binned=False,
            bin_width_frac=min(1.0, dt_nom / span_s),
        )
        return self._store_layer_cache(key, env)

    def _store_layer_cache(
        self, key: tuple, env: TimeAxisLayerEnvelope,
    ) -> TimeAxisLayerEnvelope:
        for arr in (env.x_frac, env.minima, env.maxima, env.gaps, env.warmup_bins):
            arr.setflags(write=False)
        nbytes = env.nbytes
        if nbytes <= self.cache_limit_bytes:
            self._evict_if_needed(nbytes, target="layer")
            self._layer_cache[key] = env
            self.cache_bytes += nbytes
        return env


__all__ = [
    "DEFAULT_WAVEFORM_SAMPLE_RATE_HZ",
    "WAVEFORM_LAYERS",
    "EmgRingBufferModel",
    "Envelope",
    "LayerCursorSample",
    "TimeAxisLayerEnvelope",
    "WaveformDecimator",
]
