"""EMG sample provenance, lossless status sidecars, and objective quality counts."""

from __future__ import annotations

import csv
import math
import operator
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

import numpy as np

from emg_client.emg.contracts import SlotGapInterval

STATUS_NATIVE = np.uint8(0x00)
BIT_DIRECT_INTERPOLATED = np.uint8(0x01)
BIT_FIR_INTERP_INFLUENCED = np.uint8(0x02)
BIT_IIR_INTERP_INFLUENCED = np.uint8(0x04)
BIT_DROPOUT_FILL = np.uint8(0x08)
BIT_FILTER_WARMUP = np.uint8(0x10)
BIT_RATE_DEGRADED = np.uint8(0x20)
BIT_AFTER_EPOCH_BREAK = np.uint8(0x40)
BIT_RESERVED = np.uint8(0x80)
UNSTABLE_STATUS_MASK = np.uint8(BIT_DROPOUT_FILL | BIT_FILTER_WARMUP)

RAW_SLOT_WINDOW_SECONDS: float = 0.2
RAW_SLOT_MAX_MISS_RATIO: float = 0.05
GRID_STEP_TOLERANCE_S: float = 1.1e-6

STATUS_RLE_COLUMNS = ("start_row", "count", "status_mask", "clock_epoch")
_STATUS_BITS = {
    "direct_interpolated": BIT_DIRECT_INTERPOLATED,
    "fir_interp_influenced": BIT_FIR_INTERP_INFLUENCED,
    "iir_interp_influenced": BIT_IIR_INTERP_INFLUENCED,
    "dropout_fill": BIT_DROPOUT_FILL,
    "filter_warmup": BIT_FILTER_WARMUP,
    "rate_degraded": BIT_RATE_DEGRADED,
    "after_epoch_break": BIT_AFTER_EPOCH_BREAK,
}


class RleStatusWriter:
    """Write decimal (mask, epoch) runs to a caller-owned text stream."""

    def __init__(self, stream: TextIO) -> None:
        self._writer = csv.writer(stream, lineterminator="\n")
        self._writer.writerow(STATUS_RLE_COLUMNS)
        self._run: tuple[int, int] | None = None
        self._run_count = 0
        self._closed = False
        self.sample_count = 0
        self.run_count = 0

    def append(self, status_mask: np.ndarray, clock_epoch: int) -> None:
        if self._closed:
            raise ValueError("EMG status writer has already finished")
        epoch = operator.index(clock_epoch)
        if epoch < 0 or status_mask.ndim != 1 or status_mask.dtype.kind not in "iu":
            raise ValueError("EMG status requires a nonnegative epoch and one-dimensional integers")
        if status_mask.size and (
            int(status_mask.min()) < 0 or int(status_mask.max()) >= BIT_RESERVED
        ):
            raise ValueError("EMG status masks must be in [0, 127]")

        for mask in status_mask:
            run = (int(mask), epoch)
            if run != self._run:
                self._write_run()
                self._run = run
            self._run_count += 1
            self.sample_count += 1

    def _write_run(self) -> None:
        if self._run is not None:
            start = self.sample_count - self._run_count
            self._writer.writerow((start, self._run_count, *self._run))
            self._run_count = 0
            self.run_count += 1

    def finish(self) -> None:
        """Emit the remaining run without closing the caller's stream."""
        if not self._closed:
            self._write_run()
            self._closed = True


def iter_rle_status(stream: TextIO, expected_rows: int) -> Iterator[tuple[int, int, int, int]]:
    """Validate and yield contiguous runs without materializing the output stream."""
    expected_rows = operator.index(expected_rows)
    if expected_rows < 0:
        raise ValueError("Expected EMG row count must be nonnegative")
    reader = csv.reader(stream, strict=True)
    try:
        if tuple(next(reader, ())) != STATUS_RLE_COLUMNS:
            raise ValueError("Invalid EMG status RLE header")

        offset = 0
        for line, row in enumerate(reader, start=2):
            try:
                start, count, mask, epoch = map(int, row)
            except ValueError as exc:
                raise ValueError(f"Invalid EMG status RLE row at line {line}") from exc
            end = start + count
            if (
                start != offset or count <= 0 or end > expected_rows
                or not 0 <= mask < BIT_RESERVED or epoch < 0
            ):
                raise ValueError(f"Invalid EMG status RLE run at line {line}")
            yield start, count, mask, epoch
            offset = end
    except csv.Error as exc:
        raise ValueError(f"Malformed EMG status RLE CSV at line {reader.line_num}") from exc

    if offset != expected_rows:
        raise ValueError(f"EMG status RLE covers {offset} samples, expected {expected_rows}")


def decode_rle_status(stream: TextIO, expected_rows: int) -> np.ndarray:
    """Decode a status sidecar and enforce its exact alignment with emg.csv."""
    status = np.empty(expected_rows, dtype=np.uint8)
    for start, count, mask, _epoch in iter_rle_status(stream, expected_rows):
        status[start:start + count] = mask
    return status


class ResamplingQualityAccumulator:
    """Keep scalar counts for raw gaps and the statuses of one output stream."""

    def __init__(self, target_sample_rate_hz: float | None = None) -> None:
        self.raw_samples_received = 0
        self.standardized_samples_written = 0
        self.clock_epoch_breaks = 0
        self.dropout_interval_count = 0
        self.dropout_total_duration_s = 0.0
        self.max_single_gap_ms = 0.0
        self._gap_buckets = dict.fromkeys(("(0,5]", "(5,20]", "(20,100]", ">100"), 0)
        self._status_counts = dict.fromkeys(("native_clean", *_STATUS_BITS), 0)
        self._target_fs = float(target_sample_rate_hz) if target_sample_rate_hz else 0.0
        self._min_stable_rows = (
            max(1, int(math.ceil(RAW_SLOT_WINDOW_SECONDS * self._target_fs - 1e-12)))
            if self._target_fs > 0.0
            else 0
        )
        self._completed_stable_rows = 0
        self._current_stable_run_rows = 0
        self.warmup_episode_count = 0
        self._in_warmup = False
        self.last_row_warming_up = False

    @property
    def stable_rows_total(self) -> int:
        if self._min_stable_rows <= 0:
            return 0
        active = (
            self._current_stable_run_rows
            if self._current_stable_run_rows >= self._min_stable_rows
            else 0
        )
        return self._completed_stable_rows + active

    @property
    def stable_usable_seconds(self) -> float:
        if self._target_fs <= 0.0:
            return 0.0
        return self.stable_rows_total / self._target_fs

    def _close_stable_run(self) -> None:
        if self._min_stable_rows > 0 and self._current_stable_run_rows >= self._min_stable_rows:
            self._completed_stable_rows += self._current_stable_run_rows
        self._current_stable_run_rows = 0

    def observe_gap(self, missing_ms: float, *, dropout: bool = False) -> None:
        """Observe one within-epoch gap by missing duration, excluding one hardware period."""
        if not math.isfinite(missing_ms) or missing_ms <= 0.0:
            raise ValueError("Missing duration must be finite and positive")
        self.max_single_gap_ms = max(self.max_single_gap_ms, missing_ms)
        if dropout:
            self.dropout_interval_count += 1
            self.dropout_total_duration_s += missing_ms / 1000
        # Round off subtraction noise at exact hardware-grid bucket boundaries.
        missing_ms = round(missing_ms, 8)
        if missing_ms <= 5:
            bucket = "(0,5]"
        elif missing_ms <= 20:
            bucket = "(5,20]"
        elif missing_ms <= 100:
            bucket = "(20,100]"
        else:
            bucket = ">100"
        self._gap_buckets[bucket] += 1

    def observe_status(self, status_mask: np.ndarray) -> None:
        n = len(status_mask)
        self.standardized_samples_written += n
        self._status_counts["native_clean"] += int(np.count_nonzero(status_mask == STATUS_NATIVE))
        for name, bit in _STATUS_BITS.items():
            self._status_counts[name] += int(np.count_nonzero(status_mask & bit))
        if n == 0:
            return
        warmup = (status_mask & BIT_FILTER_WARMUP) != 0
        if not np.any(warmup):
            self._in_warmup = False
            self.last_row_warming_up = False
        elif np.all(warmup):
            if not self._in_warmup:
                self.warmup_episode_count += 1
            self._in_warmup = True
            self.last_row_warming_up = True
        else:
            prev = np.empty(n, dtype=np.bool_)
            prev[0] = self._in_warmup
            prev[1:] = warmup[:-1]
            self.warmup_episode_count += int(np.count_nonzero(warmup & ~prev))
            self._in_warmup = bool(warmup[-1])
            self.last_row_warming_up = self._in_warmup

        if self._min_stable_rows <= 0:
            return
        stable = (status_mask & UNSTABLE_STATUS_MASK) == 0
        breaks = (status_mask & BIT_AFTER_EPOCH_BREAK) != 0
        if np.all(stable) and not np.any(breaks):
            self._current_stable_run_rows += n
            return
        if not np.any(stable):
            self._close_stable_run()
            return
        # Transition-only scan (O(transitions), typically 1-4 per batch).
        change_idx = np.flatnonzero(
            (stable[1:] != stable[:-1]) | breaks[1:]
        ) + 1
        starts = [0, *change_idx.tolist()]
        ends = [*change_idx.tolist(), n]
        for s_idx, e_idx in zip(starts, ends, strict=True):
            if breaks[s_idx]:
                self._close_stable_run()
            if stable[s_idx]:
                self._current_stable_run_rows += e_idx - s_idx
            else:
                self._close_stable_run()

    def observe_run(self, mask: int, count: int) -> None:
        """Count a validated RLE run without expanding it."""
        self.standardized_samples_written += count
        self._status_counts["native_clean"] += count if mask == 0 else 0
        for name, bit in _STATUS_BITS.items():
            if mask & int(bit):
                self._status_counts[name] += count
        if count <= 0:
            return
        is_warmup = bool(mask & int(BIT_FILTER_WARMUP))
        if is_warmup and not self._in_warmup:
            self.warmup_episode_count += 1
        self._in_warmup = is_warmup
        self.last_row_warming_up = is_warmup
        if self._min_stable_rows > 0:
            if mask & int(BIT_AFTER_EPOCH_BREAK):
                self._close_stable_run()
            if (mask & int(UNSTABLE_STATUS_MASK)) == 0:
                self._current_stable_run_rows += count
            else:
                self._close_stable_run()

    def snapshot(self) -> dict[str, Any]:
        total = self.standardized_samples_written
        return {
            "raw_samples_received": self.raw_samples_received,
            "standardized_samples_written": total,
            "clock_epoch_breaks": self.clock_epoch_breaks,
            "dropout_interval_count": self.dropout_interval_count,
            "dropout_total_duration_s": self.dropout_total_duration_s,
            "max_single_gap_ms": self.max_single_gap_ms,
            "raw_gap_buckets_ms": self._gap_buckets.copy(),
            "sample_status_counts": self._status_counts.copy(),
            "sample_status_ratios": {
                name: count / total if total else 0.0
                for name, count in self._status_counts.items()
            },
            "stable_usable_seconds": self.stable_usable_seconds,
            "warmup_episode_count": self.warmup_episode_count,
            "is_currently_warming_up": self.last_row_warming_up,
        }


# ---------------------------------------------------------------------------
# Layer 1: Standardized-Stream Stable Segment Extraction ((mask & 0x18) == 0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StableSegment:
    """Contiguous standardized EMG segment passing (status_mask & 0x18) == 0 and >= 200 ms."""

    start_row: int
    end_row: int
    clock_epoch: int
    start_s: float
    end_s: float

    @property
    def row_count(self) -> int:
        return self.end_row - self.start_row

    def duration_s(self, target_fs: float) -> float:
        return self.row_count / float(target_fs)

    def window_count(self, window_rows: int, step_rows: int = 1) -> int:
        if window_rows <= 0 or step_rows <= 0 or self.row_count < window_rows:
            return 0
        return 1 + (self.row_count - window_rows) // step_rows


@dataclass(frozen=True, slots=True)
class StableStreamSummary:
    """Layer-1 standardized-stream continuity metrics (distinct from DEC-032/033 raw support)."""

    target_fs: float
    total_rows: int
    window_rows: int
    segments: tuple[StableSegment, ...]
    stable_rows: int
    stable_usable_seconds: float
    max_contiguous_stable_seconds: float
    stable_200ms_windows: int
    unstable_union_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_sample_rate_hz": self.target_fs,
            "total_rows": self.total_rows,
            "window_rows": self.window_rows,
            "stable_segment_count": len(self.segments),
            "stable_rows": self.stable_rows,
            "stable_usable_seconds": self.stable_usable_seconds,
            "max_contiguous_stable_seconds": self.max_contiguous_stable_seconds,
            "stable_200ms_windows": self.stable_200ms_windows,
            "unstable_union_rows": self.unstable_union_rows,
            "unstable_union_ratio": (
                self.unstable_union_rows / self.total_rows if self.total_rows else 0.0
            ),
        }


def extract_stable_segments(
    t_stream_s: np.ndarray,
    status_mask: np.ndarray,
    target_fs: float,
    *,
    clock_epochs: np.ndarray | None = None,
    edit_segment_start_rows: Sequence[int] | np.ndarray | None = None,
    trial_intervals: Sequence[tuple[float, float]] | None = None,
    window_s: float = RAW_SLOT_WINDOW_SECONDS,
    step_tolerance_s: float = GRID_STEP_TOLERANCE_S,
) -> list[StableSegment]:
    """Extract standardized-stream stable segments matching 05 §5.1 and platform nuhdf5.py.

    Rules:
    1. Row usable iff `(status_mask & 0x18) == 0` (bitwise union of DROPOUT_FILL | FILTER_WARMUP).
    2. Segment breaks at clock_epoch change, BIT_AFTER_EPOCH_BREAK (0x40), step deviation
       `> step_tolerance_s` (1.1e-6 s), edit boundaries, or discrete detected trial bounds.
    3. Only segments with `row_count >= ceil(window_s * target_fs)` (>= 200 ms) are kept.
    """
    times = np.asarray(t_stream_s, dtype=np.float64)
    masks = np.asarray(status_mask)
    fs = float(target_fs)
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"target_fs must be finite and positive, got {target_fs!r}")
    if times.ndim != 1 or masks.shape != times.shape or masks.dtype != np.uint8:
        raise ValueError("t_stream_s (float64) and status_mask (uint8) must be 1D aligned arrays")
    if masks.size and int(masks.max()) >= int(BIT_RESERVED):
        raise ValueError("status_mask values must be in [0, 127]")
    n = len(times)
    if n == 0:
        return []
    if not np.all(np.isfinite(times)):
        raise ValueError("t_stream_s must contain finite timestamps")

    epochs = (
        np.zeros(n, dtype=np.int64)
        if clock_epochs is None
        else np.asarray(clock_epochs, dtype=np.int64)
    )
    if epochs.shape != (n,):
        raise ValueError("clock_epochs must have the same length as t_stream_s")

    period = 1.0 / fs
    w_grid = int(math.ceil(window_s * fs - 1e-12))
    steps = np.diff(times)
    same_epoch = epochs[1:] == epochs[:-1]
    if np.any(same_epoch & (steps <= 0.0)):
        raise ValueError("t_stream_s must strictly increase within each clock_epoch")

    discontinuity = (~same_epoch) | (np.abs(steps - period) > step_tolerance_s)
    usable = (masks & UNSTABLE_STATUS_MASK) == 0
    linked = (
        usable[1:]
        & usable[:-1]
        & ((masks[1:] & BIT_AFTER_EPOCH_BREAK) == 0)
        & ~discontinuity
    )

    if edit_segment_start_rows is not None:
        edited = np.asarray(edit_segment_start_rows, dtype=np.int64)
        if edited.size:
            if np.any((edited <= 0) | (edited >= n)):
                raise ValueError("edit_segment_start_rows must be within (0, N)")
            linked[edited - 1] = False

    starts = np.flatnonzero(usable & np.r_[True, ~linked])
    ends = np.flatnonzero(usable & np.r_[~linked, True]) + 1

    raw_segments: list[StableSegment] = []
    for start_i, end_i in zip(starts.tolist(), ends.tolist(), strict=True):
        if end_i - start_i >= w_grid:
            raw_segments.append(
                StableSegment(
                    start_row=start_i,
                    end_row=end_i,
                    clock_epoch=int(epochs[start_i]),
                    start_s=float(times[start_i]),
                    end_s=float(times[end_i - 1]) + period,
                )
            )

    if trial_intervals is None:
        return raw_segments

    # Discrete mode: truncate to each detected trial interval without merging across trials.
    clipped: list[StableSegment] = []
    for t_lo, t_hi in trial_intervals:
        lo_s, hi_s = float(t_lo), float(t_hi)
        if not (math.isfinite(lo_s) and math.isfinite(hi_s) and hi_s > lo_s):
            continue
        for seg in raw_segments:
            if seg.end_s <= lo_s + 1e-9 or seg.start_s >= hi_s - 1e-9:
                continue
            seg_times = times[seg.start_row:seg.end_row]
            sub_lo = int(np.searchsorted(seg_times, lo_s - 1e-9, side="left"))
            sub_hi = int(np.searchsorted(seg_times, hi_s - period + 1e-9, side="right"))
            r0 = seg.start_row + sub_lo
            r1 = seg.start_row + sub_hi
            if r1 - r0 >= w_grid:
                clipped.append(
                    StableSegment(
                        start_row=r0,
                        end_row=r1,
                        clock_epoch=seg.clock_epoch,
                        start_s=float(times[r0]),
                        end_s=float(times[r1 - 1]) + period,
                    )
                )
    return clipped


def summarize_stable_segments(
    t_stream_s: np.ndarray,
    status_mask: np.ndarray,
    target_fs: float,
    *,
    clock_epochs: np.ndarray | None = None,
    edit_segment_start_rows: Sequence[int] | np.ndarray | None = None,
    trial_intervals: Sequence[tuple[float, float]] | None = None,
    window_s: float = RAW_SLOT_WINDOW_SECONDS,
    step_rows: int = 1,
) -> StableStreamSummary:
    """Compute Layer-1 standardized-stream stability summary."""
    masks = np.asarray(status_mask)
    fs = float(target_fs)
    w_grid = int(math.ceil(window_s * fs - 1e-12))
    segments = extract_stable_segments(
        t_stream_s,
        masks,
        fs,
        clock_epochs=clock_epochs,
        edit_segment_start_rows=edit_segment_start_rows,
        trial_intervals=trial_intervals,
        window_s=window_s,
    )
    stable_rows = sum(seg.row_count for seg in segments)
    max_rows = max((seg.row_count for seg in segments), default=0)
    windows = sum(seg.window_count(w_grid, step_rows=step_rows) for seg in segments)
    unstable_union = int(np.count_nonzero((masks & UNSTABLE_STATUS_MASK) != 0))
    return StableStreamSummary(
        target_fs=fs,
        total_rows=int(len(masks)),
        window_rows=w_grid,
        segments=tuple(segments),
        stable_rows=stable_rows,
        stable_usable_seconds=stable_rows / fs,
        max_contiguous_stable_seconds=max_rows / fs,
        stable_200ms_windows=windows,
        unstable_union_rows=unstable_union,
    )


# ---------------------------------------------------------------------------
# Layer 2: DEC-032 / DEC-033 O(K log K) / O(N + K) 200 ms Raw-Slot Support
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RawSlotSegmentSpec:
    """Confirmed raw hardware-slot span for one continuous clock segment."""

    clock_epoch: int
    stream_id: int
    hardware_sample_rate_hz: float
    start_slot: int
    end_slot: int
    start_s: float
    end_s: float
    tail_verified: bool = True


@dataclass(frozen=True, slots=True)
class RawSlotSupportReport:
    """Two-layer quality report separating Layer-1 stable stream from Layer-2 raw-slot support."""

    stable_summary: StableStreamSummary
    supported_segments: tuple[StableSegment, ...]
    raw_supported_rows: int
    raw_supported_usable_seconds: float
    max_contiguous_raw_supported_seconds: float
    raw_supported_200ms_windows: int
    rejected_by_raw_slot_seconds: float

    @property
    def stable_usable_seconds(self) -> float:
        return self.stable_summary.stable_usable_seconds

    @property
    def max_contiguous_stable_seconds(self) -> float:
        return self.stable_summary.max_contiguous_stable_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable_stream": self.stable_summary.to_dict(),
            "raw_slot_supported": {
                "segment_count": len(self.supported_segments),
                "raw_supported_rows": self.raw_supported_rows,
                "raw_supported_usable_seconds": self.raw_supported_usable_seconds,
                "max_contiguous_raw_supported_seconds": self.max_contiguous_raw_supported_seconds,
                "raw_supported_200ms_windows": self.raw_supported_200ms_windows,
                "rejected_by_raw_slot_seconds": self.rejected_by_raw_slot_seconds,
            },
        }


def raw_slot_window_params(
    hardware_sample_rate_hz: float,
    *,
    window_s: float = RAW_SLOT_WINDOW_SECONDS,
    max_miss_ratio: float = RAW_SLOT_MAX_MISS_RATIO,
) -> tuple[int, int]:
    """Return `(W_hw, M_max)` matching 05 §5.2 and platform nuhdf5.py identically.

    Examples:
    - 1000 Hz -> (200, 10)  (DEC-032/033: >= 190 measured raw slots per 200 ms)
    - 500 Hz  -> (100, 5)
    - 250 Hz  -> (50, 2)
    - 1200 Hz -> (240, 12)
    - 2000 Hz -> (400, 20)
    """
    hw_fs = float(hardware_sample_rate_hz)
    if not math.isfinite(hw_fs) or hw_fs <= 0.0:
        raise ValueError(f"hardware_sample_rate_hz must be positive, got {hardware_sample_rate_hz}")
    if not math.isfinite(window_s) or window_s <= 0.0:
        raise ValueError(f"window_s must be positive, got {window_s}")
    if not math.isfinite(max_miss_ratio) or not (0.0 <= max_miss_ratio <= 1.0):
        raise ValueError(f"max_miss_ratio must be in [0, 1], got {max_miss_ratio}")
    w_hw = int(math.ceil(window_s * hw_fs - 1e-12))
    m_max = int(math.floor(max_miss_ratio * w_hw + 1e-12))
    return w_hw, m_max


def valid_raw_slot_ranges(
    start_slot: int,
    end_slot: int,
    missing_intervals: Sequence[tuple[int, int]],
    window_slots: int,
    max_missing: int,
) -> list[tuple[int, int]]:
    """Return maximal hardware-slot ranges `[u, v)` whose every W-slot subwindow misses <= M_max.

    Exact O(K log K) piecewise-linear sweep over K missing-slot intervals (DEC-032 / DEC-033),
    mathematically 100% identical to an O(N) prefix-sum check over every slot and to platform
    `nuhdf5.valid_slot_ranges`.
    """
    start_slot = int(start_slot)
    end_slot = int(end_slot)
    window_slots = int(window_slots)
    max_missing = int(max_missing)
    if window_slots <= 0 or max_missing < 0 or end_slot - start_slot < window_slots:
        return []

    clipped: list[tuple[int, int]] = []
    for a, b in missing_intervals:
        lo = max(start_slot, int(a))
        hi = min(end_slot, int(b))
        if hi > lo:
            clipped.append((lo, hi))
    if not clipped:
        return [(start_slot, end_slot)]

    clipped.sort()
    merged: list[tuple[int, int]] = []
    for lo, hi in clipped:
        if merged and lo <= merged[-1][1]:
            if hi > merged[-1][1]:
                merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))

    s_min = start_slot
    s_end = end_slot - window_slots + 1  # exclusive upper bound of valid window starts

    miss = 0
    deltas: dict[int, int] = {}
    for a, b in merged:
        overlap = min(s_min + window_slots, b) - max(s_min, a)
        if overlap > 0:
            miss += overlap
        for pos, delta in ((a - window_slots, 1), (b - window_slots, -1), (a, -1), (b, 1)):
            deltas[pos] = deltas.get(pos, 0) + delta

    slope = sum(delta for pos, delta in deltas.items() if pos <= s_min)
    breakpoints = sorted(pos for pos in deltas if s_min < pos < s_end)
    breakpoints.append(s_end)

    valid_starts: list[tuple[int, int]] = []
    x = s_min
    for y in breakpoints:
        if y > x:
            if slope == 0:
                if miss <= max_missing:
                    valid_starts.append((x, y))
            elif slope == 1:
                if miss <= max_missing:
                    hi = min(y, x + (max_missing - miss) + 1)
                    if hi > x:
                        valid_starts.append((x, hi))
            elif slope == -1:
                lo = max(x, x + (miss - max_missing))
                if lo < y:
                    valid_starts.append((lo, y))
            miss += slope * (y - x)
            x = y
        if y < s_end:
            slope += deltas[y]

    if not valid_starts:
        return []

    merged_starts: list[tuple[int, int]] = []
    for lo, hi in valid_starts:
        if merged_starts and lo <= merged_starts[-1][1]:
            merged_starts[-1] = (merged_starts[-1][0], max(merged_starts[-1][1], hi))
        else:
            merged_starts.append((lo, hi))
    return [(lo, hi - 1 + window_slots) for lo, hi in merged_starts]


def evaluate_raw_slot_support(
    t_stream_s: np.ndarray,
    status_mask: np.ndarray,
    target_fs: float,
    raw_slot_segments: Sequence[RawSlotSegmentSpec],
    missing_slot_gaps: Sequence[SlotGapInterval | tuple[int, int, int, int, float, float]] = (),
    *,
    clock_epochs: np.ndarray | None = None,
    edit_segment_start_rows: Sequence[int] | np.ndarray | None = None,
    trial_intervals: Sequence[tuple[float, float]] | None = None,
    window_s: float = RAW_SLOT_WINDOW_SECONDS,
    max_miss_ratio: float = RAW_SLOT_MAX_MISS_RATIO,
    step_rows: int = 1,
) -> RawSlotSupportReport:
    """Evaluate both Layer-1 stable stream and Layer-2 DEC-032/033 raw-slot supported segments.

    Supports cross-rate mapping (e.g. 1000 Hz hardware -> 500 Hz standardized grid) using the
    exact same common-timeline projection as platform `nuhdf5.apply_raw_slot_support_filter`.
    """
    times = np.asarray(t_stream_s, dtype=np.float64)
    fs = float(target_fs)
    dt_grid = 1.0 / fs
    w_grid = int(math.ceil(window_s * fs - 1e-12))

    stable_summary = summarize_stable_segments(
        times,
        status_mask,
        fs,
        clock_epochs=clock_epochs,
        edit_segment_start_rows=edit_segment_start_rows,
        trial_intervals=trial_intervals,
        window_s=window_s,
        step_rows=step_rows,
    )

    gaps_by_key: dict[tuple[int, int], list[tuple[int, int, float, float]]] = {}
    for item in missing_slot_gaps:
        if isinstance(item, SlotGapInterval):
            key = (int(item.clock_epoch), int(item.stream_id))
            gaps_by_key.setdefault(key, []).append(
                (int(item.start_slot), int(item.end_slot), float(item.start_s), float(item.end_s))
            )
        else:
            epoch_i, stream_i, gs, ge, gt0, gt1 = item
            key = (int(epoch_i), int(stream_i))
            gaps_by_key.setdefault(key, []).append((int(gs), int(ge), float(gt0), float(gt1)))

    supported: list[StableSegment] = []
    for seg in stable_summary.segments:
        r0, r1 = seg.start_row, seg.end_row
        seg_t_start = seg.start_s
        seg_t_end = seg.end_s
        seg_times = times[r0:r1]

        for rss in raw_slot_segments:
            if rss.clock_epoch != seg.clock_epoch:
                continue
            if rss.end_s <= seg_t_start + 1e-9 or rss.start_s >= seg_t_end - 1e-9:
                continue
            hw_fs = float(rss.hardware_sample_rate_hz)
            if not math.isfinite(hw_fs) or hw_fs <= 0.0:
                raise ValueError("RawSlotSegmentSpec requires positive hardware_sample_rate_hz")
            if rss.end_slot <= rss.start_slot:
                continue

            ov_start_s = max(seg_t_start, rss.start_s)
            ov_end_s = min(seg_t_end, rss.end_s)
            if ov_end_s <= ov_start_s + 1e-9:
                continue

            s0 = rss.start_slot + int(math.floor((ov_start_s - rss.start_s) * hw_fs + 1e-9))
            s1 = rss.start_slot + int(math.ceil((ov_end_s - rss.start_s) * hw_fs - 1e-9))
            s0 = max(rss.start_slot, min(rss.end_slot, s0))
            s1 = max(s0, min(rss.end_slot, s1))

            w_hw, m_max = raw_slot_window_params(
                hw_fs, window_s=window_s, max_miss_ratio=max_miss_ratio,
            )
            if s1 - s0 < w_hw:
                continue

            key = (int(rss.clock_epoch), int(rss.stream_id))
            seg_gaps = [
                (gs, ge)
                for gs, ge, gt0, gt1 in gaps_by_key.get(key, ())
                if ge > s0
                and gs < s1
                and (
                    (gt0 == 0.0 and gt1 == 0.0)
                    or (gt1 >= rss.start_s - 1e-6 and gt0 <= rss.end_s + 1e-6)
                )
            ]
            for u_slot, v_slot in valid_raw_slot_ranges(s0, s1, seg_gaps, w_hw, m_max):
                t_u = rss.start_s + (u_slot - rss.start_slot) / hw_fs
                t_v = rss.start_s + (v_slot - rss.start_slot) / hw_fs
                local_lo = int(np.searchsorted(seg_times, t_u - 1e-9, side="left"))
                local_hi = int(np.searchsorted(seg_times, t_v - dt_grid + 1e-9, side="right"))
                sub_r0 = r0 + local_lo
                sub_r1 = r0 + local_hi
                if sub_r1 - sub_r0 >= w_grid:
                    supported.append(
                        StableSegment(
                            start_row=sub_r0,
                            end_row=sub_r1,
                            clock_epoch=seg.clock_epoch,
                            start_s=float(times[sub_r0]),
                            end_s=float(times[sub_r1 - 1]) + dt_grid,
                        )
                    )

    supported_rows = sum(s.row_count for s in supported)
    max_sup_rows = max((s.row_count for s in supported), default=0)
    sup_windows = sum(s.window_count(w_grid, step_rows=step_rows) for s in supported)
    sup_seconds = supported_rows / fs
    rejected_seconds = max(0.0, stable_summary.stable_usable_seconds - sup_seconds)
    return RawSlotSupportReport(
        stable_summary=stable_summary,
        supported_segments=tuple(supported),
        raw_supported_rows=supported_rows,
        raw_supported_usable_seconds=sup_seconds,
        max_contiguous_raw_supported_seconds=max_sup_rows / fs,
        raw_supported_200ms_windows=sup_windows,
        rejected_by_raw_slot_seconds=rejected_seconds,
    )
