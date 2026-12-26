"""Pure V5 (0x05) gap-only bounded EMG resequencing (DEC-017) and independent MARK tail drain.

Zero 24-bit/32-bit wrap or coarse-ms bypass paths. Contiguous slots pass through with
0 ms wait; only exposed missing-slot gaps wait up to `reorder_window_seconds` (default
0.15 s, range [0.0, 0.5] s), anchored to the earliest callback `recv_host_ns` that exposed
the gap and never extended by later packets. Confirmed gaps emit compact `SlotGapInterval`
records without allocating memory proportional to gap length.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from emg_client.config.models import EmgConfig
from emg_client.emg.contracts import (
    BleConstants,
    EmgBatch,
    RawQualityInterval,
    SlotGapInterval,
)

_MOD32 = 1 << 32


class LatencyDistribution:
    """Single-consumer reservoir. Count and maximum cover the entire run."""

    def __init__(self) -> None:
        self._values: list[float] = []
        self._count = 0
        self._maximum = 0.0
        self._rng = random.Random(0)

    def observe(self, milliseconds: float) -> None:
        self._count += 1
        self._maximum = max(self._maximum, milliseconds)
        if len(self._values) < 4096:
            self._values.append(milliseconds)
        else:
            index = self._rng.randrange(self._count)
            if index < len(self._values):
                self._values[index] = milliseconds

    def snapshot(self) -> dict[str, int | float | None]:
        if not self._values:
            return {"count": 0, "p50": None, "p95": None, "p99": None, "max": None}
        p50, p95, p99 = np.percentile(self._values, (50, 95, 99)).tolist()
        return {"count": self._count, "p50": p50, "p95": p95, "p99": p99, "max": self._maximum}


@dataclass(slots=True)
class _BufferedSlot:
    slot: int
    tick_raw: int
    recv_host_ns: int
    raw_uv: np.ndarray
    raw_adc: np.ndarray | None
    packet_seq: int | None
    frame_flags: int
    anchor_eligible: bool


@dataclass(slots=True)
class MarkDrainState:
    """Independent MARK(RECORD_END) tail-drain state decoupled from the 150 ms reorder window."""

    active: bool = False
    stream_id: int | None = None
    start_slot: int | None = None
    end_slot: int | None = None
    deadline_ns: int | None = None
    pending_device_samples: int = 0
    completed: bool = False
    timed_out: bool = False


@dataclass(slots=True)
class EmgReorderDiagnostics:
    reorder_window_seconds: float
    reorder_mode: str
    buffer_capacity_samples: int
    peak_occupancy_samples: int = 0
    unique_samples_accepted: int = 0
    frontier_samples_count: int = 0
    backfilled_samples_count: int = 0
    duplicate_skipped_count: int = 0
    pre_session_filtered_count: int = 0
    late_dropped_count: int = 0
    wrong_stream_dropped_count: int = 0
    slot_value_conflicts: int = 0
    buffer_overflow_evicted_count: int = 0
    confirmed_missing_slots: int = 0
    settled_gap_count: int = 0
    max_backfill_lateness_ms: float = 0.0
    emitted_samples: int = 0
    clock_epochs: list[dict] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ReorderPushResult:
    batches: list[EmgBatch]
    accepted_unique_count: int
    arrival_host_ns: int
    settled_gaps: tuple[SlotGapInterval, ...] = ()
    conflict_intervals: tuple[RawQualityInterval, ...] = ()


@dataclass(frozen=True, slots=True)
class StopTailReconciliation:
    """Result of reconciling a normal V5 STOP_STREAM exclusive upper bound [start, end_slot)."""

    status: str  # "complete" | "empty" | "tail_missing" | "unknown"
    reason: str | None
    stream_id: int | None
    end_slot: int | None
    observed_next_expected_slot: int | None
    missing_gap: SlotGapInterval | None = None


class PacketSeqTracker:
    """Bounded per-stream V5 packet_seq loss/reorder/duplicate tracker."""

    def __init__(self, history_capacity: int = 4096) -> None:
        self.history_capacity = history_capacity
        self.confirmed_missing_packets = 0
        self.duplicate_packets_count = 0
        self.recovered_out_of_order_packets = 0
        self.tracking_overflow_count = 0
        self.first_packet_seq: int | None = None
        self.last_packet_seq: int | None = None
        self._max_seq: int | None = None
        self._next_seq: int | None = None
        self._first_seq: int | None = None
        self._pending: list[tuple[int, int]] = []
        self._pending_seqs: set[int] = set()
        self._recent: set[int] = set()
        self._recent_order: deque[int] = deque()

    @property
    def pending_packets(self) -> int:
        return len(self._pending)

    def observe(self, raw_seq: int, first_slot: int, *, window_closed: bool = False) -> None:
        if self.tracking_overflow_count:
            return
        if self._max_seq is None:
            seq = raw_seq
            self._max_seq = self._next_seq = self._first_seq = seq
            self.first_packet_seq = raw_seq
        else:
            seq = (
                self._max_seq
                + (raw_seq - self._max_seq % _MOD32 + _MOD32 // 2) % _MOD32
                - _MOD32 // 2
            )
        if seq in self._pending_seqs or seq in self._recent:
            self.duplicate_packets_count += 1
            return
        assert self._first_seq is not None and self._next_seq is not None
        if seq < self._first_seq or seq < self._next_seq or window_closed:
            return
        if len(self._pending) >= self.history_capacity:
            self.tracking_overflow_count += 1
            self._pending.clear()
            self._pending_seqs.clear()
            return
        if seq < self._max_seq:
            self.recovered_out_of_order_packets += 1
        if seq >= self._max_seq:
            self._max_seq = seq
            self.last_packet_seq = raw_seq
        heapq.heappush(self._pending, (seq, first_slot))
        self._pending_seqs.add(seq)

    def settle(self, next_expected_slot: int | None = None, *, flush: bool = False) -> None:
        while self._pending and (
            flush or (next_expected_slot is not None and self._pending[0][1] < next_expected_slot)
        ):
            seq, _ = heapq.heappop(self._pending)
            self._pending_seqs.remove(seq)
            assert self._next_seq is not None
            self.confirmed_missing_packets += max(0, seq - self._next_seq)
            self._next_seq = seq + 1
            self._recent.add(seq)
            self._recent_order.append(seq)
        while len(self._recent_order) > self.history_capacity:
            self._recent.remove(self._recent_order.popleft())

    def snapshot(self) -> dict:
        return {
            "supported": True,
            "confirmed_missing_packets": (
                None if self.tracking_overflow_count else self.confirmed_missing_packets
            ),
            "tracking_complete": not self.tracking_overflow_count,
            "tracking_overflow_count": self.tracking_overflow_count,
            "duplicate_packets_count": self.duplicate_packets_count,
            "recovered_out_of_order_packets": self.recovered_out_of_order_packets,
            "first_packet_seq": self.first_packet_seq,
            "last_packet_seq": self.last_packet_seq,
        }


def slice_batch_by_slot_range(
    batch: EmgBatch,
    *,
    start_slot: int | None = None,
    end_slot: int | None = None,
) -> tuple[EmgBatch | None, EmgBatch | None]:
    """Split a V5 EmgBatch cleanly by half-open slot range [start_slot, end_slot).

    Returns (in_range_batch, after_end_batch). Slots < start_slot are excluded.
    """
    if batch.sample_count == 0 or batch.slot_nums is None:
        return None, None
    slots = batch.slot_nums
    in_mask = np.ones(batch.sample_count, dtype=np.bool_)
    if start_slot is not None:
        in_mask &= slots >= start_slot
    if end_slot is not None:
        in_mask &= slots < end_slot
    after_mask = (slots >= end_slot) if end_slot is not None else np.zeros(
        batch.sample_count, dtype=np.bool_
    )

    def _take(mask: np.ndarray) -> EmgBatch | None:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return None
        return EmgBatch(
            source_kind=batch.source_kind,
            device_id=batch.device_id,
            seq_start=batch.seq_start + int(idx[0]),
            t_host_mono_ns=batch.t_host_mono_ns[idx].copy(),
            t_device_s=batch.t_device_s[idx].copy(),
            raw_uv=batch.raw_uv[idx].copy(),
            tick_ms=None if batch.tick_ms is None else batch.tick_ms[idx].copy(),
            filtered_uv=None if batch.filtered_uv is None else batch.filtered_uv[idx].copy(),
            tick_raw=None if batch.tick_raw is None else batch.tick_raw[idx].copy(),
            tick_unit=batch.tick_unit,
            clock_epoch_id=batch.clock_epoch_id,
            t_stream_s=None if batch.t_stream_s is None else batch.t_stream_s[idx].copy(),
            anchor_eligible=(
                None if batch.anchor_eligible is None else batch.anchor_eligible[idx].copy()
            ),
            packet_seq=None if batch.packet_seq is None else batch.packet_seq[idx].copy(),
            wire_protocol=batch.wire_protocol,
            stream_id=batch.stream_id,
            slot_nums=batch.slot_nums[idx].copy(),
            raw_adc=None if batch.raw_adc is None else batch.raw_adc[idx].copy(),
            frame_flags=None if batch.frame_flags is None else batch.frame_flags[idx].copy(),
            _trusted=True,
        )

    return _take(in_mask), _take(after_mask)


def _validate_reorder_window(window_seconds: float) -> float:
    if (
        isinstance(window_seconds, bool)
        or not isinstance(window_seconds, (int, float))
        or not math.isfinite(window_seconds)
    ):
        raise ValueError(f"reorder_window_seconds must be a finite number, got {window_seconds!r}")
    val = float(window_seconds)
    if not (BleConstants.REORDER_WINDOW_MIN_S <= val <= BleConstants.REORDER_WINDOW_MAX_S):
        raise ValueError(
            f"reorder_window_seconds must be in "
            f"[{BleConstants.REORDER_WINDOW_MIN_S}, {BleConstants.REORDER_WINDOW_MAX_S}] s, "
            f"got {val}"
        )
    return val


class EmgReorderBuffer:
    """DEC-017 gap-only V5 slot resequencer with 0 ms contiguous pass-through & MARK drain."""

    def __init__(
        self,
        config: EmgConfig | None = None,
        *,
        sample_rate_hz: int | None = None,
        reorder_window_seconds: float | None = None,
        session_start_slot_floor: int | None = None,
        session_start_tick_floor: int | None = None,
        session_start_clock_epoch_id: int | None = None,
        initial_expected_slot: int | None = None,
        max_buffered_slots: int | None = None,
    ) -> None:
        if config is not None:
            config.validate()
            resolved_rate = config.sample_rate_hz if sample_rate_hz is None else int(sample_rate_hz)
            resolved_window = (
                config.reorder_window_seconds
                if reorder_window_seconds is None
                else reorder_window_seconds
            )
        else:
            resolved_rate = (
                BleConstants.DEFAULT_SAMPLE_RATE_HZ
                if sample_rate_hz is None
                else int(sample_rate_hz)
            )
            resolved_window = (
                BleConstants.REORDER_WINDOW_DEFAULT_S
                if reorder_window_seconds is None
                else reorder_window_seconds
            )

        if session_start_slot_floor is not None and (
            type(session_start_slot_floor) is not int or session_start_slot_floor < 0
        ):
            raise ValueError("session_start_slot_floor must be a nonnegative integer")
        if session_start_tick_floor is not None and (
            type(session_start_tick_floor) is not int or session_start_tick_floor < 0
        ):
            raise ValueError("session_start_tick_floor must be a nonnegative integer")
        if initial_expected_slot is not None and (
            type(initial_expected_slot) is not int or initial_expected_slot < 0
        ):
            raise ValueError("initial_expected_slot must be a nonnegative integer")

        self.sample_rate_hz = resolved_rate
        self.tick_unit = "us"
        self.window_seconds = _validate_reorder_window(resolved_window)
        self._window_ns = round(self.window_seconds * 1_000_000_000)
        self.mode = "active" if self.window_seconds > 0.0 else "zero_delay_dedup"

        default_cap = max(
            1024, math.ceil(self.sample_rate_hz * max(self.window_seconds, 0.5) * 4.0)
        )
        self.capacity = (
            default_cap if max_buffered_slots is None else max(16, int(max_buffered_slots))
        )
        self.history_capacity = min(
            65536, max(4096, math.ceil(self.sample_rate_hz * max(2.0, 4.0 * self.window_seconds)))
        )

        self._buffered: dict[int, _BufferedSlot] = {}
        self._slot_heap: list[int] = []
        self._recent_emitted: dict[int, tuple[bytes, bool, float]] = {}
        self._recent_order: deque[int] = deque()
        self._pending_conflicts: list[RawQualityInterval] = []
        self.diagnostics = EmgReorderDiagnostics(self.window_seconds, self.mode, self.capacity)
        self._backfill_lateness = LatencyDistribution()

        self._slot_floor = session_start_slot_floor
        self._tick_floor = session_start_tick_floor
        self._floor_epoch = session_start_clock_epoch_id
        self._configured_initial_slot = initial_expected_slot
        self._fresh_stream: tuple[int, int] | None = None

        self._identity: tuple[str, str] | None = None
        self._epoch: int | None = None
        self._source_epoch: int | None = None
        self._stream_id: int | None = None
        self._retired_streams: set[tuple[int, int]] = set()
        self._epoch_reason = "initial"

        self._packet_tracker: PacketSeqTracker | None = None
        self._packet_totals = {
            "confirmed_missing_packets": 0,
            "duplicate_packets_count": 0,
            "recovered_out_of_order_packets": 0,
            "tracking_overflow_count": 0,
        }

        self._next_seq = 0
        self._last_stream: float | None = None
        self._last_frontier_stream: float | None = None
        self._last_frontier_host: int | None = None
        self._arrival_host = 0
        self._settled_gaps_history: list[SlotGapInterval] = []

        self._mark_drain = MarkDrainState()
        self._clear_stream_state()

    def _clear_stream_state(self) -> None:
        self._buffered.clear()
        self._slot_heap.clear()
        self._recent_emitted.clear()
        self._recent_order.clear()
        self._next_expected_slot: int | None = None
        self._max_seen_slot: int | None = None
        self._max_seen_tick: int | None = None
        self._frontier_host: int | None = None
        self._gap_exposed_host_ns: int | None = None
        self._gap_deadline_ns: int | None = None
        self._first_frontier: tuple[int, int] | None = None
        self._origin_tick: int | None = None
        self._origin_stream = 0.0
        self._epoch_previous_tail = self._last_stream
        self._stream_unique_accepted: int = 0

    @property
    def pending_samples(self) -> int:
        return len(self._buffered)

    @property
    def next_expected_slot(self) -> int | None:
        return self._next_expected_slot

    @property
    def active_stream_id(self) -> int | None:
        return self._stream_id

    @property
    def gap_deadline_ns(self) -> int | None:
        return self._gap_deadline_ns

    @property
    def gap_exposed_host_ns(self) -> int | None:
        return self._gap_exposed_host_ns

    @property
    def max_seen_tick(self) -> int | None:
        if self._max_seen_tick is not None:
            return self._max_seen_tick
        return self._tick_floor if self._epoch is None or self._epoch == self._floor_epoch else None

    @property
    def max_seen_slot(self) -> int | None:
        if self._max_seen_slot is not None:
            return self._max_seen_slot
        return self._slot_floor if self._epoch is None or self._epoch == self._floor_epoch else None

    @property
    def clock_epoch_id(self) -> int | None:
        return self._epoch if self._epoch is not None else self._floor_epoch

    @property
    def source_epoch_id(self) -> int | None:
        return self._source_epoch if self._source_epoch is not None else self._floor_epoch

    @property
    def mark_drain_state(self) -> MarkDrainState:
        return self._mark_drain

    @property
    def settled_gaps(self) -> tuple[SlotGapInterval, ...]:
        return tuple(self._settled_gaps_history)

    def take_conflict_intervals(self) -> tuple[RawQualityInterval, ...]:
        """Consume newly detected slot_value_conflict intervals exactly once."""
        intervals = tuple(self._pending_conflicts)
        self._pending_conflicts.clear()
        return intervals

    def expect_fresh_stream(self, source_epoch_id: int, stream_id: int) -> None:
        """Bind slot zero to the acknowledged START_STREAM, even after a device reboot."""
        self._fresh_stream = (source_epoch_id, stream_id)

    # ------------------------------------------------------------------
    # Independent MARK(RECORD_START / RECORD_END) Tail Drain Control
    # ------------------------------------------------------------------

    def begin_mark_record_start(
        self, stream_id: int, start_slot: int, *, source_epoch_id: int | None = None,
    ) -> None:
        """Record MARK(RECORD_START) boundary [start_slot, ...) for active stream."""
        if self._stream_id is None and source_epoch_id is not None:
            # Even a recording with no received packet has a known lower bound.
            self._begin_stream_epoch(source_epoch_id, stream_id, "initial")
            self._next_expected_slot = start_slot
        self._mark_drain = MarkDrainState(
            active=False,
            stream_id=int(stream_id),
            start_slot=int(start_slot),
            end_slot=None,
            deadline_ns=None,
            pending_device_samples=0,
            completed=False,
            timed_out=False,
        )

    def begin_mark_record_end(
        self,
        stream_id: int,
        end_slot: int,
        now_host_ns: int,
        *,
        pending_device_samples: int = 0,
        drain_timeout_s: float = BleConstants.MARK_DRAIN_MAX_S,
    ) -> int:
        """Arm independent tail-drain deadline for MARK(RECORD_END), decoupled from 150 ms window.

        Returns the computed `mark_drain_deadline_ns`.
        """
        clamped_s = max(0.0, min(float(drain_timeout_s), BleConstants.MARK_DRAIN_MAX_S))
        deadline_ns = int(now_host_ns) + round(clamped_s * 1_000_000_000)
        start_slot = (
            self._mark_drain.start_slot if self._mark_drain.stream_id == int(stream_id) else None
        )
        already_reached = (
            self._stream_id == int(stream_id)
            and self._next_expected_slot is not None
            and self._next_expected_slot >= int(end_slot)
        )
        self._mark_drain = MarkDrainState(
            active=not already_reached,
            stream_id=int(stream_id),
            start_slot=start_slot,
            end_slot=int(end_slot),
            deadline_ns=deadline_ns,
            pending_device_samples=max(0, int(pending_device_samples)),
            completed=already_reached,
            timed_out=False,
        )
        return deadline_ns

    def interrupt_mark_drain(self, now_host_ns: int) -> list[EmgBatch]:
        """Release known slots on disconnect without claiming the tail was verified."""
        batches, _ = self._finish_mark_drain(int(now_host_ns), timed_out=False)
        return batches

    def is_mark_drain_complete(self, now_host_ns: int | None = None) -> bool:
        """Return True when MARK(RECORD_END) has drained to S_end or reached mark_drain_deadline."""
        md = self._mark_drain
        if not md.active:
            return md.completed or md.timed_out
        if (
            md.end_slot is not None
            and self._stream_id == md.stream_id
            and self._next_expected_slot is not None
            and self._next_expected_slot >= md.end_slot
        ):
            md.active = False
            md.completed = True
            md.timed_out = False
            return True
        if now_host_ns is not None and md.deadline_ns is not None and now_host_ns >= md.deadline_ns:
            return True
        return False

    def _effective_gap_deadline_ns(self) -> int | None:
        if self._gap_deadline_ns is None:
            return None
        md = self._mark_drain
        if (
            md.active
            and md.end_slot is not None
            and md.deadline_ns is not None
            and self._stream_id == md.stream_id
            and self._next_expected_slot is not None
            and self._next_expected_slot < md.end_slot
        ):
            # P0-7 fix: never truncate missing slots before S_end at the 150 ms reorder window.
            return max(self._gap_deadline_ns, md.deadline_ns)
        return self._gap_deadline_ns

    def _check_mark_drain_reached(self) -> None:
        md = self._mark_drain
        if (
            md.active
            and md.end_slot is not None
            and self._stream_id == md.stream_id
            and self._next_expected_slot is not None
            and self._next_expected_slot >= md.end_slot
        ):
            md.active = False
            md.completed = True
            md.timed_out = False

    def _finish_mark_drain(
        self, now_host_ns: int, *, timed_out: bool
    ) -> tuple[list[EmgBatch], tuple[SlotGapInterval, ...]]:
        md = self._mark_drain
        ready: list[EmgBatch] = []
        gaps: list[SlotGapInterval] = []
        if not md.active or md.end_slot is None:
            return ready, ()
        target_end = md.end_slot
        # Release any buffered slots < target_end in slot order, recording missing gaps compactly.
        while self._slot_heap and self._slot_heap[0] < target_end:
            first_buf = self._slot_heap[0]
            if self._next_expected_slot is not None and first_buf > self._next_expected_slot:
                gap = self._record_gap(
                    self._next_expected_slot,
                    first_buf,
                    now_host_ns,
                    reason="mark_drain_timeout" if timed_out else "mark_drain_disconnect",
                )
                gaps.append(gap)
                self._next_expected_slot = first_buf
            emitted = self._emit_contiguous_prefix()
            if emitted is not None:
                ready.append(emitted)
        # If next_expected_slot is still < target_end, record trailing missing range up to S_end.
        if self._next_expected_slot is not None and self._next_expected_slot < target_end:
            gap = self._record_gap(
                self._next_expected_slot,
                target_end,
                now_host_ns,
                reason="mark_drain_timeout" if timed_out else "mark_drain_disconnect",
            )
            gaps.append(gap)
            self._next_expected_slot = target_end
        md.active = False
        md.completed = False
        md.timed_out = timed_out
        # Release any contiguous preview samples starting at/after target_end immediately.
        emitted = self._emit_contiguous_prefix()
        if emitted is not None:
            ready.append(emitted)
        self._refresh_gap_timer()
        return ready, tuple(gaps)

    # ------------------------------------------------------------------
    # Diagnostics & PacketSeq Snapshots
    # ------------------------------------------------------------------

    def packet_seq_quality(self) -> dict:
        current = (
            self._packet_tracker.snapshot()
            if self._packet_tracker
            else {
                "supported": True,
                "confirmed_missing_packets": 0,
                "duplicate_packets_count": 0,
                "recovered_out_of_order_packets": 0,
                "first_packet_seq": None,
                "last_packet_seq": None,
                "tracking_complete": True,
                "tracking_overflow_count": 0,
            }
        )
        for name, total in self._packet_totals.items():
            current[name] = total + (current[name] or 0)
        if current["tracking_overflow_count"]:
            current["confirmed_missing_packets"] = None
            current["tracking_complete"] = False
        return current

    def diagnostics_snapshot(self, *, full_audit: bool = True) -> dict:
        result = {
            key: getattr(self.diagnostics, key)
            for key in self.diagnostics.__dataclass_fields__
            if key != "clock_epochs"
        }
        if full_audit:
            result["clock_epochs"] = [dict(epoch) for epoch in self.diagnostics.clock_epochs]
            result["settled_gaps"] = [
                {
                    "clock_epoch": g.clock_epoch,
                    "stream_id": g.stream_id,
                    "start_slot": g.start_slot,
                    "end_slot": g.end_slot,
                    "missing_count": g.missing_count,
                    "settled_host_ns": g.settled_host_ns,
                    "reason": g.reason,
                }
                for g in self._settled_gaps_history
            ]
        result["pending_samples"] = self.pending_samples
        result["backfill_lateness_ms"] = self._backfill_lateness.snapshot()
        result["next_expected_slot"] = self._next_expected_slot
        result["active_stream_id"] = self._stream_id
        result["wire_protocol"] = BleConstants.WIRE_PROTOCOL_V5
        result["effective_tick_unit"] = "us"
        result["packet_seq_quality"] = self.packet_seq_quality()
        result["packet_seq_supported"] = True
        result["confirmed_missing_packets"] = result["packet_seq_quality"][
            "confirmed_missing_packets"
        ]
        result["dedup_supported"] = True
        result["limited_reason"] = None
        result["unique_valid_slots_accepted"] = self.diagnostics.unique_samples_accepted
        result["current_stream_unique_accepted"] = self._stream_unique_accepted
        result["duplicate_slots_dropped"] = self.diagnostics.duplicate_skipped_count
        result["late_slots_dropped"] = self.diagnostics.late_dropped_count
        return result

    # ------------------------------------------------------------------
    # Internal Epoch, Gap Settlement, and Prefix Emission
    # ------------------------------------------------------------------

    def _begin_stream_epoch(self, source_epoch: int, stream_id: int, reason: str) -> None:
        if self._packet_tracker is not None:
            if self.diagnostics.clock_epochs:
                self.diagnostics.clock_epochs[-1]["packet_seq_quality"] = (
                    self._packet_tracker.snapshot()
                )
            for name in self._packet_totals:
                self._packet_totals[name] += getattr(self._packet_tracker, name)
        if self._source_epoch is not None and self._stream_id is not None:
            self._retired_streams.add((self._source_epoch, self._stream_id))
        self._clear_stream_state()
        if self._epoch is None and self._floor_epoch is None:
            self._floor_epoch = source_epoch
        self._epoch = source_epoch if self._epoch is None else max(self._epoch + 1, source_epoch)
        self._source_epoch = source_epoch
        self._stream_id = stream_id
        self._epoch_reason = reason
        self._packet_tracker = PacketSeqTracker(self.history_capacity)
        if self._fresh_stream == (source_epoch, stream_id):
            self._next_expected_slot = 0
            self._fresh_stream = None
        elif reason == "initial":
            self._next_expected_slot = self._configured_initial_slot

    def _remember_emitted(
        self, entries: list[_BufferedSlot], stream_s: np.ndarray,
    ) -> None:
        for entry, ts in zip(entries, stream_s.tolist(), strict=True):
            has_adc = entry.raw_adc is not None
            payload = entry.raw_adc.tobytes() if has_adc else entry.raw_uv.tobytes()
            self._recent_emitted[entry.slot] = (payload, has_adc, float(ts))
            self._recent_order.append(entry.slot)
        while len(self._recent_order) > self.history_capacity:
            self._recent_emitted.pop(self._recent_order.popleft(), None)

    def _record_slot_conflict(
        self, slot: int, tick_raw: int, conflicts: list[RawQualityInterval],
        *, ref_stream_s: float | None = None,
    ) -> None:
        self.diagnostics.slot_value_conflicts += 1
        period_s = 1.0 / self.sample_rate_hz
        if ref_stream_s is not None:
            start_s = ref_stream_s
        elif self._origin_tick is not None:
            start_s = (tick_raw - self._origin_tick) / 1_000_000.0 + self._origin_stream
        else:
            start_s = tick_raw / 1_000_000.0
        interval = RawQualityInterval(
            start_s=start_s,
            end_s=start_s + period_s,
            clock_epoch=0 if self._epoch is None else self._epoch,
            interval_type="slot_value_conflict",
            detail=f"slot={slot};stream_id={self._stream_id or 0}",
        )
        conflicts.append(interval)
        self._pending_conflicts.append(interval)

    def _record_gap(
        self,
        start_slot: int,
        end_slot: int,
        settled_host_ns: int,
        *,
        reason: str,
        stream_id: int | None = None,
        clock_epoch: int | None = None,
        start_s: float = 0.0,
        end_s: float = 0.0,
    ) -> SlotGapInterval:
        gap = SlotGapInterval(
            stream_id=(self._stream_id or 0) if stream_id is None else int(stream_id),
            start_slot=int(start_slot),
            end_slot=int(end_slot),
            settled_host_ns=int(settled_host_ns),
            reason=reason,
            clock_epoch=(0 if self._epoch is None else self._epoch)
            if clock_epoch is None
            else int(clock_epoch),
            start_s=float(start_s),
            end_s=float(end_s),
        )
        self._settled_gaps_history.append(gap)
        self.diagnostics.confirmed_missing_slots += gap.missing_count
        self.diagnostics.settled_gap_count += 1
        return gap

    def reconcile_stop_upper_bound(
        self,
        *,
        stream_id: int,
        end_slot: int,
        now_host_ns: int,
        source_epoch_id: int | None = None,
        start_slot_bound: int | None = None,
        output_clock_epoch: int | None = None,
        stream_last_s: float | None = None,
    ) -> StopTailReconciliation:
        """Reconcile flushed reorder state against a drained V5 STOP_STREAM exclusive end_slot.

        Must be called after draining all received packets and flushing buffered slots.
        Records an exact half-open missing-slot interval [cur, end_slot) only when identity
        and recording bounds conclusively prove tail loss; returns status='unknown' without
        fabricating gaps whenever the boundary cannot be verified.
        """
        if (
            isinstance(stream_id, bool)
            or not isinstance(stream_id, int)
            or stream_id <= 0
            or isinstance(end_slot, bool)
            or not isinstance(end_slot, int)
            or end_slot < 0
        ):
            return StopTailReconciliation(
                status="unknown",
                reason="stop_stream_invalid_bound",
                stream_id=None if isinstance(stream_id, bool) else int(stream_id),
                end_slot=None if isinstance(end_slot, bool) else int(end_slot),
                observed_next_expected_slot=self._next_expected_slot,
            )

        if self._buffered:
            return StopTailReconciliation(
                status="unknown",
                reason="stop_stream_unflushed_buffer",
                stream_id=stream_id,
                end_slot=end_slot,
                observed_next_expected_slot=self._next_expected_slot,
            )

        period_s = 1.0 / float(self.sample_rate_hz)
        matches_active_stream = (
            self._stream_id == stream_id
            and self._next_expected_slot is not None
            and (source_epoch_id is None or self._source_epoch == source_epoch_id)
        )

        if matches_active_stream:
            assert self._next_expected_slot is not None
            cur = int(self._next_expected_slot)
            if cur == end_slot:
                return StopTailReconciliation(
                    status="complete",
                    reason=None,
                    stream_id=stream_id,
                    end_slot=end_slot,
                    observed_next_expected_slot=cur,
                )
            if cur < end_slot:
                base_last_s = stream_last_s if stream_last_s is not None else self._last_stream
                gap_start_s = (
                    max(0.0, float(base_last_s) + period_s) if base_last_s is not None else 0.0
                )
                gap_end_s = gap_start_s + (end_slot - cur) * period_s
                gap_epoch = (
                    int(output_clock_epoch)
                    if output_clock_epoch is not None
                    else (0 if self._epoch is None else int(self._epoch))
                )
                gap = self._record_gap(
                    cur,
                    end_slot,
                    int(now_host_ns),
                    reason="stop_stream_tail_missing",
                    stream_id=stream_id,
                    clock_epoch=gap_epoch,
                    start_s=gap_start_s,
                    end_s=gap_end_s,
                )
                self._next_expected_slot = end_slot
                return StopTailReconciliation(
                    status="tail_missing",
                    reason="stop_stream_tail_missing",
                    stream_id=stream_id,
                    end_slot=end_slot,
                    observed_next_expected_slot=cur,
                    missing_gap=gap,
                )
            return StopTailReconciliation(
                status="unknown",
                reason="stop_stream_end_slot_behind_received",
                stream_id=stream_id,
                end_slot=end_slot,
                observed_next_expected_slot=cur,
            )

        # No samples were accepted by reorder for this (source_epoch_id, stream_id).
        if end_slot == 0:
            return StopTailReconciliation(
                status="empty",
                reason=None,
                stream_id=stream_id,
                end_slot=0,
                observed_next_expected_slot=0 if start_slot_bound == 0 else None,
            )

        if start_slot_bound is None:
            return StopTailReconciliation(
                status="unknown",
                reason="stop_stream_start_boundary_unknown",
                stream_id=stream_id,
                end_slot=end_slot,
                observed_next_expected_slot=None,
            )

        lower = int(start_slot_bound)
        if lower == end_slot:
            return StopTailReconciliation(
                status="empty",
                reason=None,
                stream_id=stream_id,
                end_slot=end_slot,
                observed_next_expected_slot=lower,
            )
        if lower > end_slot:
            return StopTailReconciliation(
                status="unknown",
                reason="stop_stream_end_slot_behind_start_bound",
                stream_id=stream_id,
                end_slot=end_slot,
                observed_next_expected_slot=lower,
            )

        if output_clock_epoch is not None:
            gap_epoch = int(output_clock_epoch)
        elif self._epoch is not None:
            gap_epoch = (
                max(self._epoch + 1, int(source_epoch_id or 0))
                if source_epoch_id is not None and source_epoch_id != self._source_epoch
                else int(self._epoch)
            )
        else:
            gap_epoch = int(source_epoch_id or 0)
        base_last_s = stream_last_s if stream_last_s is not None else self._last_stream
        gap_start_s = max(0.0, float(base_last_s) + period_s) if base_last_s is not None else 0.0
        gap_end_s = gap_start_s + (end_slot - lower) * period_s
        gap = self._record_gap(
            lower,
            end_slot,
            int(now_host_ns),
            reason="stop_stream_tail_missing",
            stream_id=stream_id,
            clock_epoch=gap_epoch,
            start_s=gap_start_s,
            end_s=gap_end_s,
        )
        return StopTailReconciliation(
            status="tail_missing",
            reason="stop_stream_tail_missing",
            stream_id=stream_id,
            end_slot=end_slot,
            observed_next_expected_slot=lower,
            missing_gap=gap,
        )

    def _emit_entries(self, entries: list[_BufferedSlot]) -> EmgBatch:
        assert self._identity is not None
        first_entry = entries[0]
        if self._origin_tick is None:
            self._first_frontier = (first_entry.tick_raw, first_entry.recv_host_ns)
            self._origin_tick = first_entry.tick_raw
            self._origin_stream = (
                first_entry.tick_raw / 1_000_000.0
                if first_entry.tick_raw < (1 << 53)
                else 0.0
            )
            if (
                self._last_frontier_stream is not None
                and self._last_frontier_host is not None
            ):
                gap_s = max(
                    1.0 / self.sample_rate_hz,
                    (first_entry.recv_host_ns - self._last_frontier_host) / 1_000_000_000.0,
                )
                self._origin_stream = self._last_frontier_stream + gap_s
            if self._epoch_previous_tail is not None:
                self._origin_stream = max(
                    self._origin_stream,
                    self._epoch_previous_tail + 1.0 / self.sample_rate_hz,
                )

        if not self.diagnostics.clock_epochs or (
            self.diagnostics.clock_epochs[-1]["epoch_id"] != self._epoch
        ):
            assert self._first_frontier is not None
            f_tick, f_host = self._first_frontier
            self.diagnostics.clock_epochs.append(
                {
                    "epoch_id": self._epoch,
                    "source_epoch_id": self._source_epoch,
                    "stream_id": self._stream_id,
                    "reason": self._epoch_reason,
                    "wire_protocol": BleConstants.WIRE_PROTOCOL_V5,
                    "reorder_mode": self.mode,
                    "seq_start": self._next_seq,
                    "first_slot": first_entry.slot,
                    "first_tick_raw": first_entry.tick_raw,
                    "tick_unit": "us",
                    "first_host_mono_ns": f_host,
                    "frontier_unwrapped_tick": f_tick,
                    "device_origin_tick": self._origin_tick,
                    "stream_origin_s": self._origin_stream,
                    "stream_offset_s": self._origin_stream - self._origin_tick / 1_000_000.0,
                    "mapping": "V5 64-bit device microsecond delta from stream origin",
                }
            )

        n = len(entries)
        slots_list = [e.slot for e in entries]
        ticks_list = [e.tick_raw for e in entries]
        ticks_u64 = np.array(ticks_list, dtype=np.uint64)
        hosts_i64 = np.array([e.recv_host_ns for e in entries], dtype=np.int64)
        raw_uv = np.vstack([e.raw_uv for e in entries]).astype(np.float64, copy=False)
        anchors = np.array([e.anchor_eligible for e in entries], dtype=np.bool_)
        slots_u32 = np.array(slots_list, dtype=np.uint32)
        flags_u8 = np.array([e.frame_flags for e in entries], dtype=np.uint8)
        has_pseq = entries[0].packet_seq is not None
        pseq_u32 = (
            np.array([e.packet_seq or 0 for e in entries], dtype=np.uint32)
            if has_pseq
            else None
        )
        has_adc = entries[0].raw_adc is not None
        raw_adc = (
            np.vstack([e.raw_adc for e in entries if e.raw_adc is not None]).astype(
                np.uint16, copy=False
            )
            if has_adc
            else None
        )

        stream_s = (
            np.array([t - self._origin_tick for t in ticks_list], dtype=np.float64) / 1_000_000.0
            + self._origin_stream
        )
        device_s = np.array(ticks_list, dtype=np.float64) / 1_000_000.0

        assert self._epoch is not None
        result = EmgBatch(
            source_kind=self._identity[0],
            device_id=self._identity[1],
            seq_start=self._next_seq,
            t_host_mono_ns=hosts_i64,
            t_device_s=device_s,
            raw_uv=raw_uv,
            tick_ms=device_s * 1000.0,
            tick_raw=ticks_u64,
            tick_unit="us",
            clock_epoch_id=self._epoch,
            t_stream_s=stream_s,
            anchor_eligible=anchors,
            wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
            packet_seq=pseq_u32,
            stream_id=self._stream_id,
            slot_nums=slots_u32,
            raw_adc=raw_adc,
            frame_flags=flags_u8,
            _trusted=True,
        )
        self._next_seq += n
        self.diagnostics.emitted_samples += n
        self._last_stream = float(stream_s[-1])
        eligible = np.flatnonzero(anchors)
        if eligible.size:
            idx = int(eligible[-1])
            self._last_frontier_stream = float(stream_s[idx])
            self._last_frontier_host = int(hosts_i64[idx])
        self._remember_emitted(entries, stream_s)
        return result

    def _emit_contiguous_prefix(self) -> EmgBatch | None:
        if self._next_expected_slot is None:
            return None
        entries: list[_BufferedSlot] = []
        while self._slot_heap and self._slot_heap[0] == self._next_expected_slot:
            slot = heapq.heappop(self._slot_heap)
            entry = self._buffered.pop(slot)
            # Only a still-buffered callback can expose the next gap. Re-arm once
            # after the prefix, never from the time the missing packet arrived.
            if entry.recv_host_ns == self._gap_exposed_host_ns:
                self._gap_exposed_host_ns = None
                self._gap_deadline_ns = None
            entries.append(entry)
            self._next_expected_slot += 1
        if not entries:
            return None
        if self._packet_tracker is not None:
            self._packet_tracker.settle(self._next_expected_slot)
        self._check_mark_drain_reached()
        return self._emit_entries(entries)

    def _refresh_gap_timer(self) -> None:
        """Maintain gap deadline: clear if empty; arm once at earliest exposing recv_host_ns."""
        if not self._slot_heap:
            self._gap_exposed_host_ns = None
            self._gap_deadline_ns = None
            return
        if self._gap_deadline_ns is None:
            min_recv_ns = min(e.recv_host_ns for e in self._buffered.values())
            self._gap_exposed_host_ns = min_recv_ns
            self._gap_deadline_ns = min_recv_ns + self._window_ns

    def _settle_expired_gaps(
        self, ref_host_ns: int
    ) -> tuple[list[EmgBatch], list[SlotGapInterval]]:
        ready: list[EmgBatch] = []
        gaps: list[SlotGapInterval] = []
        while self._slot_heap and self._next_expected_slot is not None:
            self._refresh_gap_timer()
            eff_deadline = self._effective_gap_deadline_ns()
            if eff_deadline is None or ref_host_ns < eff_deadline:
                break
            first_buf = self._slot_heap[0]
            if first_buf > self._next_expected_slot:
                gap = self._record_gap(
                    self._next_expected_slot,
                    first_buf,
                    ref_host_ns,
                    reason="zero_window" if self._window_ns == 0 else "reorder_timeout",
                )
                gaps.append(gap)
                self._next_expected_slot = first_buf
            emitted = self._emit_contiguous_prefix()
            if emitted is not None:
                ready.append(emitted)
        return ready, gaps

    def _evict_for_capacity(
        self, ref_host_ns: int
    ) -> tuple[list[EmgBatch], list[SlotGapInterval]]:
        ready: list[EmgBatch] = []
        gaps: list[SlotGapInterval] = []
        if not self._slot_heap or self._next_expected_slot is None:
            return ready, gaps
        self.diagnostics.buffer_overflow_evicted_count += 1
        first_buf = self._slot_heap[0]
        if first_buf > self._next_expected_slot:
            gaps.append(
                self._record_gap(
                    self._next_expected_slot,
                    first_buf,
                    ref_host_ns,
                    reason="buffer_capacity_eviction",
                )
            )
            self._next_expected_slot = first_buf
        emitted = self._emit_contiguous_prefix()
        if emitted is not None:
            ready.append(emitted)
        self._refresh_gap_timer()
        return ready, gaps

    # ------------------------------------------------------------------
    # Public API: push / pop_due / flush_all
    # ------------------------------------------------------------------

    def pop_due(self, now_host_ns: int) -> list[EmgBatch]:
        """Settle any gap whose deadline <= now_host_ns (respecting independent MARK drain)."""
        now_ns = int(now_host_ns)
        ready, _ = self.pop_due_with_gaps(now_ns)
        return ready

    def pop_due_with_gaps(
        self, now_host_ns: int
    ) -> tuple[list[EmgBatch], tuple[SlotGapInterval, ...]]:
        """Settle due gaps and return (emitted_batches, settled_gaps)."""
        now_ns = int(now_host_ns)
        ready: list[EmgBatch] = []
        gaps: list[SlotGapInterval] = []

        # Check independent MARK(RECORD_END) deadline expiry
        md = self._mark_drain
        if md.active and md.deadline_ns is not None and now_ns >= md.deadline_ns:
            md_batches, md_gaps = self._finish_mark_drain(now_ns, timed_out=True)
            ready.extend(md_batches)
            gaps.extend(md_gaps)

        exp_batches, exp_gaps = self._settle_expired_gaps(now_ns)
        ready.extend(exp_batches)
        gaps.extend(exp_gaps)
        return ready, tuple(gaps)

    def flush_all(self) -> list[EmgBatch]:
        """Drain all remaining buffered slots in slot order, settling intermediate gaps."""
        ready, _ = self.flush_all_with_gaps()
        return ready

    def flush_all_with_gaps(self) -> tuple[list[EmgBatch], tuple[SlotGapInterval, ...]]:
        ready: list[EmgBatch] = []
        gaps: list[SlotGapInterval] = []
        while self._slot_heap:
            first_buf = self._slot_heap[0]
            if self._next_expected_slot is None:
                self._next_expected_slot = first_buf
            elif first_buf > self._next_expected_slot:
                gaps.append(
                    self._record_gap(
                        self._next_expected_slot,
                        first_buf,
                        self._arrival_host,
                        reason="flush",
                    )
                )
                self._next_expected_slot = first_buf
            emitted = self._emit_contiguous_prefix()
            if emitted is not None:
                ready.append(emitted)
        self._gap_exposed_host_ns = None
        self._gap_deadline_ns = None
        if self._packet_tracker is not None:
            self._packet_tracker.settle(flush=True)
        return ready, tuple(gaps)

    def push(self, batch: EmgBatch, now_host_ns: int) -> ReorderPushResult:
        """Accept a decoded V5 EmgBatch, immediately passing contiguous slots with 0 ms wait.

        Expiry checks during packet ingestion use each packet's original callback
        `recv_host_ns` (preventing P2 dequeue lag from causing false late drops).
        """
        identity = (batch.source_kind, batch.device_id)
        if self._identity is not None and self._identity != identity:
            raise ValueError("Reorder buffer cannot mix sources or devices")
        self._identity = identity
        now_ns = int(now_host_ns)
        self._arrival_host = max(self._arrival_host, now_ns)

        ready: list[EmgBatch] = []
        gaps: list[SlotGapInterval] = []
        conflicts: list[RawQualityInterval] = []
        accepted_before = self.diagnostics.unique_samples_accepted

        if batch.sample_count == 0:
            due_batches, due_gaps = self.pop_due_with_gaps(now_ns)
            return ReorderPushResult(due_batches, 0, self._arrival_host, due_gaps)

        if batch.wire_protocol not in (None, BleConstants.WIRE_PROTOCOL_V5):
            raise ValueError(
                f"V5 EmgReorderBuffer rejects non-V5 wire_protocol={batch.wire_protocol!r}"
            )
        if batch.tick_unit != "us":
            raise ValueError(
                f"V5 EmgReorderBuffer requires tick_unit='us', got {batch.tick_unit!r}"
            )

        stream_id = batch.stream_id if batch.stream_id is not None else 1
        if self._source_epoch is not None and batch.clock_epoch_id < self._source_epoch:
            self.diagnostics.late_dropped_count += batch.sample_count
            self.diagnostics.wrong_stream_dropped_count += batch.sample_count
            due_batches, due_gaps = self.pop_due_with_gaps(now_ns)
            return ReorderPushResult(due_batches, 0, self._arrival_host, due_gaps)
        if (batch.clock_epoch_id, stream_id) in self._retired_streams:
            self.diagnostics.wrong_stream_dropped_count += batch.sample_count
            self.diagnostics.late_dropped_count += batch.sample_count
            due_batches, due_gaps = self.pop_due_with_gaps(now_ns)
            return ReorderPushResult(due_batches, 0, self._arrival_host, due_gaps)

        if self._source_epoch != batch.clock_epoch_id or self._stream_id != stream_id:
            flushed_b, flushed_g = self.flush_all_with_gaps()
            ready.extend(flushed_b)
            gaps.extend(flushed_g)
            reason = (
                "initial"
                if self._epoch is None
                else (
                    "source_epoch_changed"
                    if self._source_epoch != batch.clock_epoch_id
                    else "stream_id_changed"
                )
            )
            self._begin_stream_epoch(batch.clock_epoch_id, stream_id, reason)

        if batch.slot_nums is None:
            raise ValueError(
                "V5 EmgReorderBuffer requires EmgBatch.slot_nums (uint32 slot indices)"
            )

        slots_list = batch.slot_nums.tolist()
        ticks_list = (
            batch.tick_raw.tolist() if batch.tick_raw is not None else [0] * batch.sample_count
        )
        hosts_list = batch.t_host_mono_ns.tolist()
        pseq_list = batch.packet_seq.tolist() if batch.packet_seq is not None else None
        flags_list = (
            batch.frame_flags.tolist()
            if batch.frame_flags is not None
            else [0] * batch.sample_count
        )

        # Group contiguous rows belonging to the same callback packet (same host_ns & packet_seq)
        # so gap expiry is evaluated at each packet's original callback arrival timestamp.
        n = batch.sample_count
        idx = 0
        while idx < n:
            pkt_host = int(hosts_list[idx])
            pkt_pseq = None if pseq_list is None else int(pseq_list[idx])
            end = idx + 1
            while end < n and int(hosts_list[end]) == pkt_host and (
                pseq_list is None or int(pseq_list[end]) == pkt_pseq
            ):
                end += 1

            # 1. Settle any already-expired gap BEFORE ingesting a packet whose callback
            # arrived at or after the deadline (but never expire ahead of an earlier packet!).
            if self._mark_drain.active:
                exp_b, exp_g = self.pop_due_with_gaps(pkt_host)
            else:
                exp_b, exp_g = self._settle_expired_gaps(pkt_host)
            ready.extend(exp_b)
            gaps.extend(exp_g)

            # Observe packet_seq once per packet
            if self._packet_tracker is not None and pkt_pseq is not None:
                first_pkt_slot = int(slots_list[idx])
                closed = (
                    self._next_expected_slot is not None
                    and first_pkt_slot < self._next_expected_slot
                )
                self._packet_tracker.observe(pkt_pseq, first_pkt_slot, window_closed=closed)

            # 2. Ingest every slot in this packet
            for i in range(idx, end):
                slot = int(slots_list[i])
                tick_raw = int(ticks_list[i])
                d = self.diagnostics

                if (
                    self._floor_epoch == self._epoch
                    and (
                        (self._slot_floor is not None and slot <= self._slot_floor)
                        or (self._tick_floor is not None and tick_raw <= self._tick_floor)
                    )
                ):
                    d.pre_session_filtered_count += 1
                    continue

                if self._next_expected_slot is None:
                    self._next_expected_slot = slot

                # Check slot < next_expected_slot -> duplicate vs late
                if slot < self._next_expected_slot:
                    emitted_rec = self._recent_emitted.get(slot)
                    if emitted_rec is not None:
                        d.duplicate_skipped_count += 1
                        prev_bytes, prev_has_adc, prev_stream_s = emitted_rec
                        incoming_adc = None if batch.raw_adc is None else batch.raw_adc[i]
                        if prev_has_adc and incoming_adc is not None:
                            if incoming_adc.tobytes() != prev_bytes:
                                self._record_slot_conflict(
                                    slot, tick_raw, conflicts, ref_stream_s=prev_stream_s,
                                )
                        elif not prev_has_adc and batch.raw_uv[i].tobytes() != prev_bytes:
                            self._record_slot_conflict(
                                slot, tick_raw, conflicts, ref_stream_s=prev_stream_s,
                            )
                    else:
                        d.late_dropped_count += 1
                    continue

                # Check duplicate already buffered -> detect ADC value conflict, keep first-arrived
                existing = self._buffered.get(slot)
                if existing is not None:
                    d.duplicate_skipped_count += 1
                    incoming_adc = None if batch.raw_adc is None else batch.raw_adc[i]
                    if existing.raw_adc is not None and incoming_adc is not None:
                        if not np.array_equal(existing.raw_adc, incoming_adc):
                            self._record_slot_conflict(slot, existing.tick_raw, conflicts)
                    elif not np.array_equal(existing.raw_uv, batch.raw_uv[i]):
                        self._record_slot_conflict(slot, existing.tick_raw, conflicts)
                    continue

                # Ensure bounded buffer capacity (evict oldest gap/slot if pathological burst)
                if len(self._buffered) >= self.capacity:
                    ev_b, ev_g = self._evict_for_capacity(pkt_host)
                    ready.extend(ev_b)
                    gaps.extend(ev_g)
                    if slot < self._next_expected_slot:
                        d.late_dropped_count += 1
                        continue

                frontier = self._max_seen_slot is None or slot > self._max_seen_slot
                if frontier:
                    self._max_seen_slot = slot
                    self._max_seen_tick = (
                        tick_raw
                        if self._max_seen_tick is None
                        else max(self._max_seen_tick, tick_raw)
                    )
                    self._frontier_host = (
                        pkt_host
                        if self._frontier_host is None
                        else max(self._frontier_host, pkt_host)
                    )
                    d.frontier_samples_count += 1
                else:
                    d.backfilled_samples_count += 1
                    assert self._max_seen_slot is not None
                    lateness_ms = (self._max_seen_slot - slot) * 1000.0 / self.sample_rate_hz
                    d.max_backfill_lateness_ms = max(d.max_backfill_lateness_ms, lateness_ms)
                    # Keep the legacy slot-distance metric above. EXP-03 measures actual
                    # callback elapsed time against the same gap exposure as DEC-017.
                    exposed = self._gap_exposed_host_ns
                    if exposed is not None:
                        self._backfill_lateness.observe(max(0, pkt_host - exposed) / 1e6)

                d.unique_samples_accepted += 1
                self._stream_unique_accepted += 1
                entry = _BufferedSlot(
                    slot=slot,
                    tick_raw=tick_raw,
                    recv_host_ns=pkt_host,
                    raw_uv=batch.raw_uv[i].copy(),
                    raw_adc=None if batch.raw_adc is None else batch.raw_adc[i].copy(),
                    packet_seq=pkt_pseq,
                    frame_flags=int(flags_list[i]),
                    anchor_eligible=frontier,
                )
                self._buffered[slot] = entry
                heapq.heappush(self._slot_heap, slot)
                d.peak_occupancy_samples = max(d.peak_occupancy_samples, len(self._buffered))

            # 3. Immediately release longest contiguous prefix (0 ms wait!)
            emitted = self._emit_contiguous_prefix()
            if emitted is not None:
                ready.append(emitted)

            # 4. Arm gap deadline if a gap is now exposed (never extend existing deadline!)
            self._refresh_gap_timer()

            # 5. If window is 0.0 s (or deadline already reached at pkt_host), settle immediately
            exp_b2, exp_g2 = self._settle_expired_gaps(pkt_host)
            ready.extend(exp_b2)
            gaps.extend(exp_g2)

            idx = end

        # Final idle-time settlement against caller's `now_host_ns`
        due_batches, due_gaps = self.pop_due_with_gaps(now_ns)
        ready.extend(due_batches)
        gaps.extend(due_gaps)

        return ReorderPushResult(
            batches=ready,
            accepted_unique_count=self.diagnostics.unique_samples_accepted - accepted_before,
            arrival_host_ns=self._arrival_host,
            settled_gaps=tuple(gaps),
            conflict_intervals=tuple(conflicts),
        )
