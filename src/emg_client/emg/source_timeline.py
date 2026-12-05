"""Source-side arrival timeline until P2 owns the reorder output (S022).

The wire decoder does not own ordering or session time. This adapter preserves
existing source consumers' reconnect timing without activating the reorder delay.
S022 replaces it with the shared preview/recording EmgReorderBuffer timeline.
"""
from __future__ import annotations

import numpy as np

from emg_client.emg.contracts import EmgBatch
from emg_client.emg.parser import EmgPacketParser


class SourcePacketParser(EmgPacketParser):
    def _decoded(self, ticks: np.ndarray, raw_uv: np.ndarray,
                 hosts: list[int], counts: list[int]) -> EmgBatch:
        batch = super()._decoded(ticks, raw_uv, hosts, counts)
        if batch.seq_start == 0:
            self._source_epoch = None
            self._source_last_tick = None
            self._source_last_stream = None
            self._source_last_host = None
        if self._source_epoch != batch.clock_epoch_id:
            self._source_offset = 0.0
            if self._source_last_stream is not None:
                gap = max(1 / self.sample_rate_hz, (hosts[0] - self._source_last_host) / 1e9)
                self._source_offset = self._source_last_stream + gap - batch.t_device_s[0]
            self._source_epoch = batch.clock_epoch_id
            self._source_last_tick = None
            self.diagnostics.clock_epochs[-1].update(
                stream_offset_s=float(self._source_offset),
                mapping="source arrival timeline; new epoch anchored to host gap",
            )
        # Legacy source diagnostics only; final gap auditing moves to reorder output in S022.
        batch.t_stream_s = batch.t_device_s + self._source_offset
        previous = self._source_last_tick
        row_hosts = batch.t_host_mono_ns
        frontier_index = None
        expected_ms = 1000 / self.sample_rate_hz
        for index, tick in enumerate(ticks.tolist()):
            if previous is None or tick > previous:
                frontier_index = index
            if previous is not None and tick >= previous:
                delta_ms = (tick - previous) * 1000 / self._ticks_per_second
                self.diagnostics.duplicate_tick_count += int(tick == previous)
                self.diagnostics.max_gap_ms = max(self.diagnostics.max_gap_ms, delta_ms)
                if delta_ms > max(2, 2.5 * expected_ms):
                    self.diagnostics.tick_jump_count += 1
                    self.diagnostics.estimated_missing_samples += max(
                        0, int(round(delta_ms / expected_ms)) - 1)
            previous = tick if previous is None else max(previous, tick)
        self._source_last_tick = previous
        if frontier_index is not None:
            self._source_last_stream = float(batch.t_stream_s[frontier_index])
            self._source_last_host = int(row_hosts[frontier_index])
        return batch
