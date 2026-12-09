"""Bounded, epoch-local EMG deduplication and event-time resequencing.

Wire ticks and watermarks remain integers. Slab storage is never exposed to
consumers; returned batches own their arrays and can outlive slot reuse.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from emg_client.config.models import EmgConfig
from emg_client.emg.contracts import BleConstants, EmgBatch

_MOD32 = 1 << 32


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
    buffer_overflow_evicted_count: int = 0
    future_outlier_dropped_count: int = 0
    max_backfill_lateness_ms: float = 0.0
    wrap32_rollover_count: int = 0
    wrap24_rollover_count: int = 0
    wrap24_silence_epoch_breaks: int = 0
    emitted_samples: int = 0
    clock_epochs: list[dict] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ReorderPushResult:
    batches: list[EmgBatch]
    accepted_unique_count: int
    arrival_host_ns: int


class PacketSeqTracker:
    """Settle sequence gaps only once a received successor's window has closed.

    Pending entries scale with the time window, never with the size of a sequence
    jump. A bounded recent set recognizes retransmissions after commitment; arrivals
    older than that history cannot reopen a confirmed gap.
    """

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

    def observe(self, raw_seq: int, first_tick: int, *, window_closed: bool = False) -> None:
        if self.tracking_overflow_count:
            return
        if self._max_seq is None:
            seq = raw_seq
            self._max_seq = self._next_seq = self._first_seq = seq
            self.first_packet_seq = raw_seq
        else:
            seq = self._max_seq + (raw_seq - self._max_seq % _MOD32 + _MOD32 // 2
                                   ) % _MOD32 - _MOD32 // 2
        if seq in self._pending_seqs or seq in self._recent:
            self.duplicate_packets_count += 1
            return
        if seq < self._first_seq or seq < self._next_seq or window_closed:
            return
        if len(self._pending) >= self.history_capacity:
            # A pathological sequence stream must not grow memory or manufacture
            # exact loss claims after evidence has been discarded.
            self.tracking_overflow_count += 1
            self._pending.clear()
            self._pending_seqs.clear()
            return
        if seq < self._max_seq:
            self.recovered_out_of_order_packets += 1
        if seq >= self._max_seq:
            self._max_seq = seq
            self.last_packet_seq = raw_seq
        heapq.heappush(self._pending, (seq, first_tick))
        self._pending_seqs.add(seq)

    def settle(self, watermark: int | None = None, *, flush: bool = False) -> None:
        while self._pending and (flush or (watermark is not None
                                           and self._pending[0][1] <= watermark)):
            seq, _ = heapq.heappop(self._pending)
            self._pending_seqs.remove(seq)
            self.confirmed_missing_packets += max(0, seq - self._next_seq)
            self._next_seq = seq + 1
            self._recent.add(seq)
            self._recent_order.append(seq)
        while len(self._recent_order) > self.history_capacity:
            self._recent.remove(self._recent_order.popleft())

    def snapshot(self) -> dict:
        return {"supported": True,
                "confirmed_missing_packets": (None if self.tracking_overflow_count else
                                              self.confirmed_missing_packets),
                "tracking_complete": not self.tracking_overflow_count,
                "tracking_overflow_count": self.tracking_overflow_count,
                "duplicate_packets_count": self.duplicate_packets_count,
                "recovered_out_of_order_packets": self.recovered_out_of_order_packets,
                "first_packet_seq": self.first_packet_seq, "last_packet_seq": self.last_packet_seq}


class EmgReorderBuffer:
    def __init__(self, config: EmgConfig, *, session_start_tick_floor: int | None = None,
                 session_start_clock_epoch_id: int | None = None) -> None:
        config.validate()
        if session_start_tick_floor is not None and (
            type(session_start_tick_floor) is not int or session_start_tick_floor < 0
        ):
            raise ValueError("session_start_tick_floor must be a nonnegative unwrapped integer")
        self.sample_rate_hz = config.sample_rate_hz
        self._config = config
        self.tick_unit = config.tick_unit
        self.window_seconds = float(config.reorder_window_seconds)
        self.mode = config.reorder_mode
        self._tps = 1_000_000 if self.tick_unit == "us" else 1000
        # ceil ensures a nonintegral configured tick never shortens the window.
        self._window_ticks = math.ceil(self.window_seconds * self._tps)
        self._future_margin_ticks = math.ceil(max(5.0, 2 * self.window_seconds) * self._tps)
        self._wrap_guard = 30 * self._tps
        expected = math.ceil(self.sample_rate_hz * max(self.window_seconds, 0.25))
        self.capacity = max(256, math.ceil(expected * 2.5) + 128)
        self.history_capacity = min(65536, max(4096, math.ceil(
            self.sample_rate_hz * max(2.0, 2 * self.window_seconds))))
        self._raw_uv = np.empty((self.capacity, 16), dtype=np.float64)
        self._tick_raw = np.empty(self.capacity, dtype=np.uint64)
        self._host_ns = np.empty(self.capacity, dtype=np.int64)
        self._packet_seq = np.empty(self.capacity, dtype=np.uint32)
        self._anchor_eligible = np.empty(self.capacity, dtype=np.bool_)
        self._free_slots = deque(range(self.capacity))
        self._active_slots: dict[int, int] = {}
        self._heap: list[tuple[int, int]] = []
        self._recent_emitted: set[int] = set()
        self._recent_order: deque[int] = deque()
        self.diagnostics = EmgReorderDiagnostics(self.window_seconds, self.mode, self.capacity)
        self._floor = session_start_tick_floor
        self._floor_epoch: int | None = session_start_clock_epoch_id
        self._epoch: int | None = None
        self._source_epoch: int | None = None
        self._wire_protocol: str | None = None
        self._epoch_reason = "initial"
        self._packet_tracker: PacketSeqTracker | None = None
        self._packet_totals = {"confirmed_missing_packets": 0, "duplicate_packets_count": 0,
                               "recovered_out_of_order_packets": 0, "tracking_overflow_count": 0}
        self._packet_seq_supported = False
        self._identity: tuple[str, str] | None = None
        self._next_seq = 0
        self._last_stream: float | None = None
        self._last_frontier_stream: float | None = None
        self._last_frontier_host: int | None = None
        self._arrival_host = 0
        self._clear_epoch()

    @property
    def pending_samples(self) -> int:
        return len(self._heap)

    @property
    def max_seen_tick(self) -> int | None:
        """Unwrapped frontier suitable for the next session's start floor."""
        if self._max_seen is not None:
            return self._max_seen
        return self._floor if self._epoch is None or self._epoch == self._floor_epoch else None

    @property
    def clock_epoch_id(self) -> int | None:
        return self._epoch if self._epoch is not None else self._floor_epoch

    @property
    def source_epoch_id(self) -> int | None:
        """Source identity for cutover floors, independent of silence-induced epochs."""
        return self._source_epoch if self._source_epoch is not None else self._floor_epoch

    def diagnostics_snapshot(self, *, full_audit: bool = True) -> dict:
        result = {key: getattr(self.diagnostics, key) for key in
                  self.diagnostics.__dataclass_fields__ if key != "clock_epochs"}
        if full_audit:
            result["clock_epochs"] = [dict(epoch) for epoch in self.diagnostics.clock_epochs]
        result["pending_samples"] = self.pending_samples
        result["wire_protocol"] = self._wire_protocol
        result["effective_tick_unit"] = self.tick_unit
        result["packet_seq_quality"] = self.packet_seq_quality()
        result["packet_seq_supported"] = self._packet_seq_supported
        result["confirmed_missing_packets"] = (
            result["packet_seq_quality"]["confirmed_missing_packets"])
        result["dedup_supported"] = self.mode != "bypassed_coarse_ms_high_rate"
        result["limited_reason"] = (
            "millisecond ticks cannot distinguish multiple samples per millisecond"
            if self.mode == "bypassed_coarse_ms_high_rate" else None)
        return result

    def packet_seq_quality(self) -> dict:
        current = (self._packet_tracker.snapshot() if self._packet_tracker else
                   {"supported": False, "confirmed_missing_packets": None,
                    "duplicate_packets_count": 0, "recovered_out_of_order_packets": 0,
                    "first_packet_seq": None, "last_packet_seq": None,
                    "tracking_complete": True, "tracking_overflow_count": 0})
        current["supported"] = self._packet_seq_supported
        if self._packet_seq_supported:
            for name, total in self._packet_totals.items():
                current[name] = total + (current[name] or 0)
            if current["tracking_overflow_count"]:
                current["confirmed_missing_packets"] = None
                current["tracking_complete"] = False
        return current

    def _begin_epoch(self, source_epoch: int, protocol: str | None, reason: str) -> None:
        if self._packet_tracker is not None:
            if self.diagnostics.clock_epochs:
                self.diagnostics.clock_epochs[-1]["packet_seq_quality"] = (
                    self._packet_tracker.snapshot())
            for name in self._packet_totals:
                self._packet_totals[name] += getattr(self._packet_tracker, name)
        self._clear_epoch()
        if self._epoch is None and self._floor_epoch is None:
            self._floor_epoch = source_epoch
        self._epoch = source_epoch if self._epoch is None else max(self._epoch + 1, source_epoch)
        self._source_epoch = source_epoch
        self._wire_protocol = protocol
        self._epoch_reason = reason
        self._packet_tracker = (PacketSeqTracker(self.history_capacity)
                                if protocol == BleConstants.WIRE_PROTOCOL_V3 else None)
        self._packet_seq_supported = self._packet_tracker is not None
        if self._floor_epoch == self._epoch and self._floor is not None:
            modulus = (BleConstants.FAD3_V4_MOD24 if protocol == BleConstants.WIRE_PROTOCOL_V4
                       else _MOD32)
            self._wrap_offset = self._floor // modulus * modulus

    def _clear_epoch(self) -> None:
        self._max_seen: int | None = None
        self._frontier_host: int | None = None
        self._last_emitted: int | None = None
        self._watermark: int | None = None
        self._first_frontier: tuple[int, int] | None = None
        self._origin_tick: int | None = None
        self._origin_stream = 0.0
        self._epoch_previous_tail = self._last_stream
        self._wrap_offset = 0
        self._wide_timer = False
        self._recent_emitted.clear()
        self._recent_order.clear()

    @staticmethod
    def _slot_key(unwrapped_tick: int) -> int:
        """Single key seam for a future firmware sample sequence field."""
        return unwrapped_tick

    def _unwrap(self, raw: int) -> int:
        reference = self._max_seen
        if reference is None and self._floor_epoch == self._epoch:
            reference = self._floor
        if self._wire_protocol == BleConstants.WIRE_PROTOCOL_V4:
            if reference is None:
                return raw
            modulus = BleConstants.FAD3_V4_MOD24
            return reference + (raw - reference % modulus + modulus // 2) % modulus - modulus // 2
        if raw >= _MOD32 or self._wide_timer or reference is None:
            return raw
        offset = (reference // _MOD32) * _MOD32
        low = reference % _MOD32
        if low >= _MOD32 - self._wrap_guard and raw <= self._wrap_guard:
            return offset + _MOD32 + raw
        if offset and low <= self._wrap_guard and raw >= _MOD32 - self._wrap_guard:
            return offset - _MOD32 + raw
        return offset + raw

    def _advance_watermark(self, now_host_ns: int) -> None:
        if self._max_seen is None or self._frontier_host is None:
            return
        elapsed_ticks = max(0, now_host_ns - self._frontier_host) * self._tps // 1_000_000_000
        candidate = self._max_seen + elapsed_ticks - self._window_ticks
        if self.mode == "zero_delay_dedup":
            candidate = self._max_seen
        self._watermark = candidate if self._watermark is None else max(self._watermark, candidate)

    def _remember(self, keys: list[int]) -> None:
        for key in keys:
            self._recent_emitted.add(key)
            self._recent_order.append(key)
        while len(self._recent_order) > self.history_capacity:
            self._recent_emitted.remove(self._recent_order.popleft())

    def _emit(self, keys: list[int], ticks: np.ndarray, hosts: np.ndarray,
              uv: np.ndarray, anchors: np.ndarray,
              packet_seq: np.ndarray | None = None) -> EmgBatch:
        assert self._first_frontier is not None and self._identity is not None
        assert self._origin_tick is not None
        if not self.diagnostics.clock_epochs or (
            self.diagnostics.clock_epochs[-1]["epoch_id"] != self._epoch
        ):
            first_tick, first_host = self._first_frontier
            self.diagnostics.clock_epochs.append({
                "epoch_id": self._epoch, "source_epoch_id": self._source_epoch,
                "reason": self._epoch_reason, "wire_protocol": self._wire_protocol,
                "reorder_mode": self.mode,
                "seq_start": self._next_seq,
                "first_tick_raw": int(ticks[0]), "tick_unit": self.tick_unit,
                "first_host_mono_ns": first_host, "frontier_unwrapped_tick": first_tick,
                "device_origin_tick": self._origin_tick, "stream_origin_s": self._origin_stream,
                "stream_offset_s": self._origin_stream - self._origin_tick / self._tps,
                "mapping": "integer tick delta from origin; frontier host gap between epochs",
            })
        stream = (np.asarray([key - self._origin_tick for key in keys], dtype=np.float64)
                  / self._tps + self._origin_stream)
        device = np.asarray(keys, dtype=np.float64) / self._tps
        result = EmgBatch(
            source_kind=self._identity[0], device_id=self._identity[1], seq_start=self._next_seq,
            t_host_mono_ns=hosts, t_device_s=device, raw_uv=uv,
            tick_raw=ticks, tick_ms=ticks.astype(np.float64) * 1000 / self._tps,
            tick_unit=self.tick_unit, clock_epoch_id=self._epoch, t_stream_s=stream,
            anchor_eligible=anchors, wire_protocol=self._wire_protocol,
            packet_seq=packet_seq, _trusted=True,
        )
        self._next_seq += len(keys)
        self.diagnostics.emitted_samples += len(keys)
        self._last_emitted = keys[-1]
        self._last_stream = float(stream[-1])
        eligible = np.flatnonzero(anchors)
        if eligible.size:
            i = int(eligible[-1])
            self._last_frontier_stream = float(stream[i])
            self._last_frontier_host = int(hosts[i])
        if self.mode != "bypassed_coarse_ms_high_rate":
            self._remember(keys)
        return result

    def _drain(self, watermark: int | None = None, *, count: int | None = None) -> list[EmgBatch]:
        keys, slots = [], []
        while self._heap and (watermark is None or self._heap[0][0] <= watermark):
            key, slot = heapq.heappop(self._heap)
            keys.append(key)
            slots.append(slot)
            del self._active_slots[key]
            if count is not None and len(keys) >= count:
                break
        if not slots:
            return []
        indices = np.asarray(slots, dtype=np.intp)
        batch = self._emit(keys, self._tick_raw[indices], self._host_ns[indices],
                           self._raw_uv[indices], self._anchor_eligible[indices],
                           self._packet_seq[indices] if self._packet_tracker else None)
        self._free_slots.extend(slots)
        return [batch]

    def pop_due(self, now_host_ns: int) -> list[EmgBatch]:
        self._advance_watermark(int(now_host_ns))
        if self._packet_tracker is not None:
            self._packet_tracker.settle(self._watermark)
        return [] if self._watermark is None else self._drain(self._watermark)

    def flush_all(self) -> list[EmgBatch]:
        if self._packet_tracker is not None:
            self._packet_tracker.settle(flush=True)
        return self._drain()

    def push(self, batch: EmgBatch, now_host_ns: int) -> ReorderPushResult:
        """Accept rows and release due output.

        When draining multiple queued batches, pass each batch's latest arrival
        as now_host_ns; call pop_due(real_now) only after the source queue is empty.
        Otherwise real_now would close the window ahead of already received rows.
        """
        identity = (batch.source_kind, batch.device_id)
        if self._identity is not None and self._identity != identity:
            raise ValueError("Reorder buffer cannot mix sources, devices or tick units")
        self._identity = identity
        self._arrival_host = max(self._arrival_host, int(now_host_ns))
        ready: list[EmgBatch] = []
        accepted_before = self.diagnostics.unique_samples_accepted
        if not batch.sample_count:
            return ReorderPushResult(self.pop_due(now_host_ns), 0, self._arrival_host)
        if self._source_epoch is not None and batch.clock_epoch_id < self._source_epoch:
            self.diagnostics.late_dropped_count += batch.sample_count
            return ReorderPushResult(self.pop_due(now_host_ns), 0, self._arrival_host)
        if self._source_epoch != batch.clock_epoch_id:
            ready.extend(self.flush_all())
            # Drain using the old scale before a reconnect changes protocol units.
            # Keep the sequence, host anchoring and cumulative audit across epochs.
            self.tick_unit = batch.tick_unit
            self.mode = replace(self._config, tick_unit=batch.tick_unit).reorder_mode
            self.diagnostics.reorder_mode = self.mode
            self._tps = 1_000_000 if self.tick_unit == "us" else 1000
            self._window_ticks = math.ceil(self.window_seconds * self._tps)
            self._future_margin_ticks = math.ceil(max(5., 2 * self.window_seconds) * self._tps)
            self._wrap_guard = 30 * self._tps
            self._begin_epoch(batch.clock_epoch_id, batch.wire_protocol,
                              "initial" if self._epoch is None else "source_epoch_changed")
        elif batch.wire_protocol != self._wire_protocol:
            raise ValueError("Reorder buffer cannot mix wire protocols in one source epoch")
        if batch.tick_unit != self.tick_unit:
            raise ValueError("Reorder buffer cannot mix tick units within a source epoch")
        compact = batch.wire_protocol in (BleConstants.WIRE_PROTOCOL_V3,
                                           BleConstants.WIRE_PROTOCOL_V4)
        if compact and batch.sample_count % 7:
            raise ValueError("Compact wire input must contain complete seven-sample packets")
        if batch.wire_protocol == BleConstants.WIRE_PROTOCOL_V3 and batch.packet_seq is None:
            raise ValueError("0x03 wire input requires packet_seq")
        v4 = batch.wire_protocol == BleConstants.WIRE_PROTOCOL_V4
        packet_base = 0
        packet_first_raw = 0
        # Advance by each row's arrival, not the dequeue time: notifications already
        # waiting in the source queue must still be able to fill their original window.
        previous_host = None
        for i, raw in enumerate(batch.tick_raw.tolist()):
            host = int(batch.t_host_mono_ns[i])
            if compact and i % 7 == 0:
                if (v4 and self._frontier_host is not None
                        and host - self._frontier_host >= round(
                            BleConstants.FAD3_V4_EPOCH_BREAK_SILENCE_S * 1e9)):
                    ready.extend(self.flush_all())
                    self.diagnostics.wrap24_silence_epoch_breaks += 1
                    self._begin_epoch(batch.clock_epoch_id, batch.wire_protocol,
                                      "wrap24_long_silence_break")
                packet_first_raw = raw
                packet_base = self._unwrap(raw)
            if self.mode != "bypassed_coarse_ms_high_rate":
                self._advance_watermark(host)
                if host != previous_host:
                    ready.extend(self.pop_due(host))
            previous_host = host
            key = self._slot_key(packet_base + raw - packet_first_raw if v4 else self._unwrap(raw))
            d = self.diagnostics
            if key < 0:
                d.late_dropped_count += 1
                continue
            if self._floor_epoch == self._epoch and self._floor is not None and key <= self._floor:
                d.pre_session_filtered_count += 1
                continue
            if self._max_seen is not None:
                elapsed = max(0, host - self._frontier_host) * self._tps // 1_000_000_000
                if key - self._max_seen > elapsed + self._future_margin_ticks:
                    d.future_outlier_dropped_count += 1
                    continue
            if self._packet_tracker is not None and i % 7 == 0:
                self._packet_tracker.observe(int(batch.packet_seq[i]), key, window_closed=(
                    self._watermark is not None and self._max_seen is not None
                    and key <= min(self._watermark, self._max_seen)))
            if self.mode != "bypassed_coarse_ms_high_rate":
                if key in self._active_slots or key in self._recent_emitted:
                    d.duplicate_skipped_count += 1
                    continue
                cutoff = self._last_emitted
                # The watermark closes empty slots too, even if no row was emitted there.
                if (self._watermark is not None and self._max_seen is not None
                        and key <= self._max_seen):
                    cutoff = self._watermark if cutoff is None else max(cutoff, self._watermark)
                if cutoff is not None and key <= cutoff:
                    d.late_dropped_count += 1
                    continue
            elif self._last_emitted is not None and key < self._last_emitted:
                # Coarse ticks cannot deduplicate, but regressions cannot form an ordered stream.
                d.late_dropped_count += 1
                continue
            if (self._origin_tick is not None and self._epoch_previous_tail is not None
                    and self._origin_stream + (key - self._origin_tick) / self._tps
                    <= self._epoch_previous_tail):
                # An epoch-local late row must not move the new frontier anchor to
                # make room across a previous epoch's already committed timeline.
                d.late_dropped_count += 1
                continue
            frontier = self._max_seen is None or key > self._max_seen
            if frontier:
                if self._first_frontier is None:
                    self._first_frontier = (key, host)
                    self._origin_tick = key
                    # Subtract integer ticks before converting to seconds, preserving
                    # microsecond spacing even for uint64 timers beyond float precision.
                    self._origin_stream = key / self._tps if key < (1 << 53) else 0.0
                    if (self._last_frontier_stream is not None
                            and self._last_frontier_host is not None):
                        gap = max(1 / self.sample_rate_hz,
                                  (host - self._last_frontier_host) / 1e9)
                        self._origin_stream = self._last_frontier_stream + gap
                    if self._epoch_previous_tail is not None:
                        self._origin_stream = max(
                            self._origin_stream,
                            self._epoch_previous_tail + 1 / self.sample_rate_hz)
                if v4:
                    modulus = BleConstants.FAD3_V4_MOD24
                    # First packet may start in the high region; only crossings count.
                    previous_cycle = (self._max_seen if self._max_seen is not None
                                      else packet_base) // modulus
                    d.wrap24_rollover_count += max(0, key // modulus - previous_cycle)
                elif raw >= _MOD32:
                    self._wide_timer = True
                elif key // _MOD32 > self._wrap_offset // _MOD32:
                    d.wrap32_rollover_count += key // _MOD32 - self._wrap_offset // _MOD32
                    self._wrap_offset = key - raw
                self._max_seen = key
                self._frontier_host = host if self._frontier_host is None else max(
                    self._frontier_host, host)
                d.frontier_samples_count += 1
            elif self.mode != "bypassed_coarse_ms_high_rate":
                d.backfilled_samples_count += 1
                d.max_backfill_lateness_ms = max(
                    d.max_backfill_lateness_ms, (self._max_seen - key) * 1000 / self._tps)
            d.unique_samples_accepted += 1
            if self.mode == "bypassed_coarse_ms_high_rate":
                # No deduplication or delay. Equal ms buckets remain intact for _MillisecondTicks.
                ready.append(self._emit([key], np.array([key if v4 else raw], dtype=np.uint64),
                                        batch.t_host_mono_ns[i:i+1].copy(),
                                        batch.raw_uv[i:i+1].copy(), np.array([frontier]),
                                        None if batch.packet_seq is None else
                                        batch.packet_seq[i:i+1].copy()))
                continue
            if not self._free_slots:
                d.buffer_overflow_evicted_count += 1
                if key < self._heap[0][0]:
                    ready.append(self._emit([key], np.array([key if v4 else raw], dtype=np.uint64),
                                            batch.t_host_mono_ns[i:i+1].copy(),
                                            batch.raw_uv[i:i+1].copy(), np.array([frontier]),
                                            None if batch.packet_seq is None else
                                            batch.packet_seq[i:i+1].copy()))
                    continue
                ready.extend(self._drain(count=1))
            slot = self._free_slots.popleft()
            self._raw_uv[slot] = batch.raw_uv[i]
            self._tick_raw[slot] = key if v4 else raw
            if batch.packet_seq is not None:
                self._packet_seq[slot] = batch.packet_seq[i]
            self._host_ns[slot] = host
            self._anchor_eligible[slot] = frontier
            self._active_slots[key] = slot
            heapq.heappush(self._heap, (key, slot))
            d.peak_occupancy_samples = max(d.peak_occupancy_samples, self.pending_samples)
        ready.extend(self.pop_due(now_host_ns))
        return ReorderPushResult(ready, self.diagnostics.unique_samples_accepted - accepted_before,
                                 self._arrival_host)
