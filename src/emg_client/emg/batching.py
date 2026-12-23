"""Bounded micro-window coalescing without crossing source, sequence or clock epochs."""

from __future__ import annotations

import math

import numpy as np

from emg_client.emg.contracts import EmgBatch


class EmgMicroBatcher:
    def __init__(self, window_seconds: float = 0.02) -> None:
        if not math.isfinite(window_seconds) or window_seconds < 0:
            raise ValueError("micro-window must be finite and nonnegative")
        self.window_seconds = window_seconds
        self._pending: list[EmgBatch] = []
        self.sample_count = 0
        self._started = 0.0

    @staticmethod
    def _compatible(first: EmgBatch, second: EmgBatch) -> bool:
        return (
            (
                first.source_kind,
                first.device_id,
                first.clock_epoch_id,
                first.stream_id,
                first.tick_unit,
                first.wire_protocol,
                first.packet_seq is None,
                first.slot_nums is None,
                first.raw_adc is None,
                first.seq_end,
            )
            == (
                second.source_kind,
                second.device_id,
                second.clock_epoch_id,
                second.stream_id,
                second.tick_unit,
                second.wire_protocol,
                second.packet_seq is None,
                second.slot_nums is None,
                second.raw_adc is None,
                second.seq_start,
            )
        )

    def remaining(self, now: float) -> float:
        return max(0.0, self.window_seconds - (now - self._started))

    def pending_arrivals(self, start_s: float, end_s: float) -> int:
        """Count received rows still waiting for their processing micro-batch."""
        start_ns, end_ns = round(start_s * 1e9), round(end_s * 1e9)
        return sum(
            int(np.count_nonzero((batch.t_host_mono_ns > start_ns)
                                 & (batch.t_host_mono_ns <= end_ns)))
            for batch in self._pending
        )

    def push(self, batch: EmgBatch, *, now: float, sample_rate_hz: int) -> list[EmgBatch]:
        ready: list[EmgBatch] = []
        if not batch.sample_count:
            return ready
        if self._pending and (not self._compatible(self._pending[-1], batch)
                              or self.remaining(now) <= 0):
            ready.append(self.flush())
        if not self._pending:
            self._started = now
        self._pending.append(batch)
        self.sample_count += batch.sample_count
        if self.sample_count >= max(1, math.ceil(sample_rate_hz * self.window_seconds)):
            ready.append(self.flush())
        return ready

    def flush_due(self, now: float) -> EmgBatch | None:
        return self.flush() if self._pending and self.remaining(now) <= 0 else None

    def clear(self) -> None:
        """Discard buffered samples without emitting them (used at preview/session boundaries)."""
        self._pending = []
        self.sample_count = 0
        self._started = 0.0

    def flush(self) -> EmgBatch | None:
        if not self._pending:
            return None
        result = self.concatenate(self._pending)
        self._pending = []
        self.sample_count = 0
        return result

    @staticmethod
    def concatenate(batches: list[EmgBatch]) -> EmgBatch:
        """Join compatible consecutive output, preserving uint64 ticks and anchor masks."""
        first = batches[0]
        if any(not EmgMicroBatcher._compatible(a, b)
               for a, b in zip(batches, batches[1:], strict=False)):
            raise ValueError("Cannot concatenate incompatible EMG batches")
        if len(batches) == 1:
            result = first
        else:
            arrays = {key: np.concatenate([getattr(b, key) for b in batches])
                      for key in ("t_host_mono_ns", "t_device_s", "raw_uv", "tick_ms",
                                  "tick_raw", "t_stream_s")}
            result = EmgBatch(
                source_kind=first.source_kind,
                device_id=first.device_id,
                seq_start=first.seq_start,
                tick_unit=first.tick_unit,
                clock_epoch_id=first.clock_epoch_id,
                anchor_eligible=EmgBatch.concatenate_anchors(batches),
                wire_protocol=first.wire_protocol,
                packet_seq=EmgBatch.concatenate_packet_seqs(batches),
                stream_id=first.stream_id,
                slot_nums=EmgBatch.concatenate_slot_nums(batches),
                raw_adc=EmgBatch.concatenate_raw_adc(batches),
                frame_flags=EmgBatch.concatenate_frame_flags(batches),
                **arrays,
                _trusted=True,
            )
        return result
