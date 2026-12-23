"""Pure V5 (0x05) MockEmgSource with 20-byte FAD3 binary round-trip and fault injection."""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from emg_client.emg.contracts import (
    RHS2116_LSB_UV,
    BleConstants,
    EmgBatch,
    EmgSourceKind,
    EmgStreamDiagnostics,
    V5ClockProbeSample,
    V5DeviceStatsSnapshot,
    V5Fad3Flags,
    V5MarkKind,
    V5MarkResponse,
    V5StatsPage0,
    V5StatsPage1,
    V5StatsPage2,
)
from emg_client.emg.parser import (
    EmgPacketParser,
    encode_fad3_v5_packet,
    v5_next_stream_id,
)
from emg_client.emg.source import EmgDeviceSource, StreamSessionBoundary
from emg_client.platform_adapters.base import BleAdapter
from emg_client.platform_adapters.clock import host_monotonic_ns

DEFAULT_MOCK_DEVICE_ID = "mock:wristband-v5"
DEFAULT_MOCK_SAMPLE_RATE_HZ = BleConstants.DEFAULT_SAMPLE_RATE_HZ


@dataclass(frozen=True, slots=True)
class MockWaveformConfig:
    """Deterministic multi-component synthetic EMG waveform parameters for filter tests."""

    base_freq_hz: float = 80.0
    base_amplitude_uv: float = 250.0
    powerline_freq_hz: float = 50.0
    powerline_amplitude_uv: float = 100.0
    harmonic_150_amplitude_uv: float = 40.0
    dc_offset_uv: float = 120.0
    high_freq_hz: float = 480.0
    high_freq_amplitude_uv: float = 60.0
    channel_phase_step_rad: float = 0.2
    noise_std_uv: float = 0.0
    random_seed: int = 42


class MockEmgSource(EmgDeviceSource):
    """Pure V5 (0x05) mock EMG source generating and decoding real 20 B header FAD3 frames."""

    def __init__(
        self,
        device_id: str = DEFAULT_MOCK_DEVICE_ID,
        *,
        sample_rate_hz: int = DEFAULT_MOCK_SAMPLE_RATE_HZ,
        segments_per_packet: int = BleConstants.FAD3_DEFAULT_MAX_N,
        start_tick_ms: int = 1_000,
        start_tick_us: int | None = None,
        realtime_pacing: bool = True,
        waveform_config: MockWaveformConfig | None = None,
        ble_adapter: BleAdapter | None = None,
        clock_fn: Callable[[], int] = host_monotonic_ns,
        sleep_fn: Callable[[float], None] = time.sleep,
        tick_unit: str = "us",
        stream_id: int = 1,
        start_packet_seq: int = 0,
    ) -> None:
        super().__init__(
            device_id=device_id,
            sample_rate_hz=sample_rate_hz,
            ble_adapter=ble_adapter,
        )
        if not (BleConstants.FAD3_MIN_N <= segments_per_packet <= BleConstants.FAD3_ABS_MAX_N):
            raise ValueError(
                f"V5 segments_per_packet (N) must be in "
                f"{BleConstants.FAD3_MIN_N}..{BleConstants.FAD3_ABS_MAX_N}, "
                f"got {segments_per_packet}"
            )
        if tick_unit != "us":
            raise ValueError(f"V5 MockEmgSource requires tick_unit='us', got {tick_unit!r}")
        if not (1 <= int(stream_id) <= 0xFFFF):
            raise ValueError(f"stream_id must be in 1..65535, got {stream_id}")
        if not (0 <= int(start_packet_seq) < (1 << 32)):
            raise ValueError("start_packet_seq must be uint32")
        if start_tick_us is not None:
            if start_tick_us < 0:
                raise ValueError("start_tick_us must be nonnegative")
            self._origin_us = int(start_tick_us)
        else:
            if start_tick_ms <= 0:
                raise ValueError(f"start_tick_ms must be > 0, got {start_tick_ms}")
            self._origin_us = int(start_tick_ms) * 1_000

        self.wire_protocol = BleConstants.WIRE_PROTOCOL_V5
        self._segments_per_packet = int(segments_per_packet)
        self._realtime_pacing = bool(realtime_pacing)
        self._waveform_config = waveform_config or MockWaveformConfig()
        self._channel_phases = (
            np.arange(BleConstants.EMG_CHANNEL_COUNT, dtype=np.float64)[np.newaxis, :]
            * self._waveform_config.channel_phase_step_rad
        )
        self._powerline_phases = 0.5 * self._channel_phases
        self._harmonic_phases = 0.25 * self._channel_phases
        cfg = self._waveform_config
        two_pi = 2.0 * np.pi
        self._angular_frequencies = np.array(
            [
                two_pi * cfg.base_freq_hz,
                two_pi * cfg.powerline_freq_hz,
                two_pi * (3.0 * cfg.powerline_freq_hz),
                two_pi * cfg.high_freq_hz,
            ]
        )[:, None, None]
        self._amplitudes = np.array(
            [
                cfg.base_amplitude_uv,
                cfg.powerline_amplitude_uv,
                cfg.harmonic_150_amplitude_uv,
                cfg.high_freq_amplitude_uv,
            ]
        )[:, None, None]
        self._phases = np.stack(
            [
                self._channel_phases,
                self._powerline_phases,
                self._harmonic_phases,
                self._channel_phases,
            ]
        )
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._rng = np.random.default_rng(self._waveform_config.random_seed)

        self._parser = EmgPacketParser(
            source_kind="mock",
            device_id=self._device_id,
            sample_rate_hz=self._sample_rate_hz,
            tick_unit="us",
        )

        self._stream_id = int(stream_id)
        self._started_once = False
        self._next_packet_seq = int(start_packet_seq)
        self._next_txn_id = 1
        self._snapshot_id = 0

        self._stream_start_mono_ns: int = 0
        self._paced_samples: int = 0
        self._device_slot_cursor: int = 0
        self._total_encoded_packets: int = 0
        self._total_encoded_segments: int = 0
        self._missed_period_slots: int = 0
        self._timing_anomaly_slots: int = 0
        self._last_encoded_packet: bytes | None = None

        # Programmable V5 fault injection state
        self._stalled: bool = False
        self._stall_until_mono_ns: int | None = None
        self._pending_invalid_headers: list[int] = []
        self._pending_reserved_flag: int = 0
        self._pending_truncations: list[int] = []
        self._pending_deltas: list[tuple[int, ...]] = []
        self._pending_flags: list[int] = []
        self._pending_short_counts: list[int] = []
        self._pending_delays: list[float] = []
        self._delayed_packets: list[tuple[int, int, bytes]] = []
        self._delivery_order = 0
        self._pending_drop_packets = 0
        self._pending_retransmissions: list[bytes] = []

    @property
    def source_kind(self) -> EmgSourceKind:
        return "mock"

    @property
    def stream_id(self) -> int:
        return self._stream_id

    @property
    def segments_per_packet(self) -> int:
        return self._segments_per_packet

    @property
    def parser(self) -> EmgPacketParser:
        return self._parser

    @property
    def diagnostics(self) -> EmgStreamDiagnostics:
        return self._parser.diagnostics

    @property
    def configured_tick_unit(self) -> str:
        return "us"

    @property
    def total_encoded_packets(self) -> int:
        return self._total_encoded_packets

    @property
    def total_encoded_segments(self) -> int:
        return self._total_encoded_segments

    @property
    def last_encoded_packet(self) -> bytes | None:
        return self._last_encoded_packet

    def connect(self) -> None:
        self._connected = True

    def start_stream(self) -> None:
        if not self._connected:
            raise RuntimeError("Cannot start_stream() before connect()")
        if self._started_once:
            self._stream_id = v5_next_stream_id(self._stream_id)
            self._parser.begin_clock_epoch("mock_stream_restart")
        self._started_once = True
        self._streaming = True
        self._stream_start_mono_ns = self._clock_fn()
        self._paced_samples = 0
        self._device_slot_cursor = 0
        self._next_packet_seq = 0

    def stop_stream(self) -> None:
        self._streaming = False

    def disconnect(self) -> None:
        self._streaming = False
        self._connected = False

    @property
    def clock_epoch_id(self) -> int:
        return self._parser.clock_epoch_id

    def clock_mono_ns(self) -> int:
        if self._realtime_pacing:
            return self._clock_fn()
        return self._stream_start_mono_ns + (
            self._paced_samples * 1_000_000_000 // self.sample_rate_hz
        )

    def reset_stream_session_boundary(self) -> StreamSessionBoundary:
        epoch = self._parser.clock_epoch_id
        self._parser.reset(preserve_protocol=True)
        self._delayed_packets.clear()
        self._pending_delays.clear()
        self._pending_retransmissions.clear()
        self._pending_drop_packets = 0
        if self._streaming:
            self._stream_start_mono_ns = self._clock_fn()
            self._paced_samples = 0
        return StreamSessionBoundary(None, epoch)

    # ------------------------------------------------------------------
    # Simulated V5 Control Commands (MARK / CLOCK_PROBE / GET_STATS)
    # ------------------------------------------------------------------

    def _alloc_txn_id(self) -> int:
        tid = self._next_txn_id
        self._next_txn_id = 1 if tid >= 0xFFFF else tid + 1
        return tid

    def send_mark(self, mark_kind: V5MarkKind) -> V5MarkResponse:
        if not self._streaming:
            raise RuntimeError("Cannot send MARK while not streaming")
        slot = self._device_slot_cursor
        return V5MarkResponse(
            txn_id=self._alloc_txn_id(),
            status=0,
            mark_kind=V5MarkKind(mark_kind),
            stream_id=self._stream_id,
            mark_slot=slot,
            mark_time_us=self._slot_to_us(slot),
        )

    def send_clock_probe(self) -> V5ClockProbeSample:
        t1_ns = self._clock_fn()
        dev_us = self._slot_to_us(self._device_slot_cursor)
        t4_ns = self._clock_fn()
        return V5ClockProbeSample(
            txn_id=self._alloc_txn_id(),
            t1_host_ns=t1_ns,
            t2_dev_us=dev_us,
            t3_dev_us=dev_us + 50,
            t4_host_ns=max(t4_ns, t1_ns + 100_000),
        )

    def get_device_stats(self) -> V5DeviceStatsSnapshot:
        self._snapshot_id = 1 if self._snapshot_id >= 255 else self._snapshot_id + 1
        return V5DeviceStatsSnapshot(
            stream_id=self._stream_id,
            snapshot_id=self._snapshot_id,
            page0=V5StatsPage0(
                total_sched_slots=self._device_slot_cursor,
                missed_period_slots=self._missed_period_slots,
                spi_error_slots=0,
            ),
            page1=V5StatsPage1(
                ring_drop_slots=0,
                tx_discard_slots=0,
                first_submit_samples=self._total_encoded_segments,
            ),
            page2=V5StatsPage2(
                tx_packets_submitted=self._total_encoded_packets,
                ring_high_watermark=min(
                    BleConstants.RING_CAPACITY_DEFAULT, self._segments_per_packet
                ),
                pending_samples=0,
                oldest_age_ms=0,
                timing_anomaly_slots=self._timing_anomaly_slots,
            ),
        )

    # ------------------------------------------------------------------
    # Programmable V5 Fault Injection Hooks
    # ------------------------------------------------------------------

    def inject_stall(self, duration_s: float | None = None) -> None:
        self._stalled = True
        if duration_s is not None:
            if duration_s <= 0:
                raise ValueError(f"duration_s must be > 0, got {duration_s}")
            self._stall_until_mono_ns = self._clock_fn() + int(duration_s * 1_000_000_000)
        else:
            self._stall_until_mono_ns = None

    def clear_stall(self) -> None:
        self._stalled = False
        self._stall_until_mono_ns = None
        if self._streaming:
            self._stream_start_mono_ns = self._clock_fn()
            self._paced_samples = 0

    def inject_packet_drop(self, *, count: int = 1) -> None:
        if count < 1:
            raise ValueError("count must be positive")
        self._pending_drop_packets += count

    def inject_packet_retransmission(self, *, count: int = 1) -> None:
        if self._last_encoded_packet is None or count < 1:
            raise ValueError("retransmission requires a preceding packet and positive count")
        self._pending_retransmissions.extend([self._last_encoded_packet] * count)

    def inject_slot_value_conflict(self, *, channel: int = 0, adc_delta: int = 500) -> None:
        """Queue a duplicate of the last packet with one mutated ADC channel value."""
        if self._last_encoded_packet is None:
            raise ValueError("slot conflict injection requires a preceding packet")
        pkt = bytearray(self._last_encoded_packet)
        count = pkt[1] & BleConstants.FAD3_COUNT_MASK
        adc_offset = BleConstants.FAD3_HDR_LEN + 2 * (count - 1) + 2 * int(channel)
        orig = (pkt[adc_offset] << 8) | pkt[adc_offset + 1]
        mutated = (orig + int(adc_delta)) & 0xFFFF
        if mutated == orig:
            mutated = (orig ^ 0x00FF) & 0xFFFF
        pkt[adc_offset] = (mutated >> 8) & 0xFF
        pkt[adc_offset + 1] = mutated & 0xFF
        self._pending_retransmissions.append(bytes(pkt))

    def inject_invalid_header(self, *, header_byte: int = 0xFF, count: int = 1) -> None:
        if (header_byte & 0xFF) == BleConstants.PROTO_VER:
            raise ValueError("header_byte must differ from 0x05")
        if count <= 0:
            raise ValueError("count must be > 0")
        self._pending_invalid_headers.extend([header_byte & 0xFF] * count)

    def inject_reserved_flag_bit(self, *, count: int = 1) -> None:
        if count <= 0:
            raise ValueError("count must be > 0")
        self._pending_reserved_flag += count

    def inject_truncated_packet(self, *, truncate_bytes: int = 12, count: int = 1) -> None:
        if truncate_bytes <= 0 or count <= 0:
            raise ValueError("truncate_bytes and count must be > 0")
        self._pending_truncations.extend([int(truncate_bytes)] * count)

    def inject_invalid_deltas(self, deltas_us: tuple[int, ...] = (1000, 1000)) -> None:
        self._pending_deltas.append(tuple(int(d) & 0xFFFF for d in deltas_us))

    def inject_sequence_jump(self, *, skip_samples: int = 20) -> None:
        if skip_samples <= 0:
            raise ValueError(f"skip_samples must be > 0, got {skip_samples}")
        self._device_slot_cursor += int(skip_samples)
        self._missed_period_slots += int(skip_samples)

    def inject_short_tail_packet(self, *, count: int = 2) -> None:
        if not (1 <= count < self._segments_per_packet):
            raise ValueError(f"short tail count must be in 1..{self._segments_per_packet - 1}")
        self._pending_short_counts.append(int(count))
        self._pending_flags.append(int(V5Fad3Flags.SHORT_TAIL))

    def inject_timing_anomaly_flag(self, *, count: int = 1) -> None:
        self._pending_flags.extend([int(V5Fad3Flags.TIMING_ANOMALY)] * count)

    def inject_queue_warn_flag(self, *, count: int = 1) -> None:
        self._pending_flags.extend([int(V5Fad3Flags.QUEUE_WARN)] * count)

    def inject_delayed_packet(self, *, delay_seconds: float, count: int = 1) -> None:
        if not math.isfinite(delay_seconds) or delay_seconds <= 0 or count < 1:
            raise ValueError("packet delay and count must be positive")
        self._pending_delays.extend([delay_seconds] * count)

    def inject_out_of_order_burst(self, *, packets: int = 3) -> None:
        if not 2 <= packets <= 256:
            raise ValueError("out-of-order burst must contain 2..256 packets")
        period = self._segments_per_packet / self._sample_rate_hz
        self._pending_delays.extend(2 * (packets - i) * period for i in range(packets))

    def _has_pending_fault(self) -> bool:
        return bool(
            self._pending_invalid_headers
            or self._pending_reserved_flag
            or self._pending_truncations
            or self._pending_deltas
            or self._pending_flags
            or self._pending_short_counts
            or self._pending_delays
            or self._delayed_packets
            or self._pending_drop_packets
            or self._pending_retransmissions
        )

    def _is_stalled(self, now_ns: int) -> bool:
        if not self._stalled:
            return False
        if self._stall_until_mono_ns is not None and now_ns >= self._stall_until_mono_ns:
            self.clear_stall()
            return False
        return True

    # ------------------------------------------------------------------
    # Waveform Synthesis & Pure V5 FAD3 Packet Construction
    # ------------------------------------------------------------------

    def synthesize_raw_uv(self, sample_indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(sample_indices, dtype=np.float64)
        t_s = idx[:, np.newaxis] / float(self._sample_rate_hz)
        cfg = self._waveform_config
        components = self._angular_frequencies * t_s[None, :, :] + self._phases
        np.sin(components, out=components)
        components *= self._amplitudes
        uv = cfg.dc_offset_uv + components[0]
        uv += components[1]
        uv += components[2]
        uv += components[3]
        if cfg.noise_std_uv > 0.0:
            uv = uv + self._rng.normal(0.0, cfg.noise_std_uv, size=uv.shape)
        return uv

    def _slot_to_us(self, slot_index: int) -> int:
        # Exact rational microsecond timing matching firmware fractional scheduler (0.000 ppm).
        return self._origin_us + (slot_index * 1_000_000) // self._sample_rate_hz

    def build_next_fad3_packet(self, n_segments: int | None = None) -> bytes:
        if self._pending_retransmissions:
            return self._pending_retransmissions.pop(0)

        if self._pending_short_counts and n_segments is None:
            seg_count = self._pending_short_counts.pop(0)
        else:
            seg_count = self._segments_per_packet if n_segments is None else int(n_segments)

        if not (BleConstants.FAD3_MIN_N <= seg_count <= BleConstants.FAD3_ABS_MAX_N):
            raise ValueError(f"V5 FAD3 packet sample count must be in 1..14, got {seg_count}")

        first_slot = self._device_slot_cursor
        indices = np.arange(first_slot, first_slot + seg_count, dtype=np.int64)
        self._device_slot_cursor += seg_count

        uv_matrix = self.synthesize_raw_uv(indices)
        uv_matrix /= RHS2116_LSB_UV
        uv_matrix += float(BleConstants.EMG_RAW_MIDPOINT)
        np.rint(uv_matrix, out=uv_matrix)
        np.clip(uv_matrix, 0, 65535, out=uv_matrix)
        raw_u16 = uv_matrix.astype(np.uint16)

        ticks_us = [self._slot_to_us(int(i)) for i in indices.tolist()]
        flags = self._pending_flags.pop(0) if self._pending_flags else 0
        if flags & int(V5Fad3Flags.TIMING_ANOMALY):
            self._timing_anomaly_slots += seg_count

        pkt_seq = self._next_packet_seq
        self._next_packet_seq = (self._next_packet_seq + 1) & 0xFFFFFFFF

        packet = bytearray(
            encode_fad3_v5_packet(
                stream_id=self._stream_id,
                packet_seq=pkt_seq,
                first_slot=first_slot & 0xFFFFFFFF,
                timestamps_us=ticks_us,
                raw_adc=raw_u16,
                flags=flags,
            )
        )

        # Apply optional wire-level fault mutations after legal encoding
        if self._pending_deltas:
            bad_deltas = self._pending_deltas.pop(0)
            for i in range(min(len(bad_deltas), seg_count - 1)):
                pos = BleConstants.FAD3_HDR_LEN + 2 * i
                d = bad_deltas[i] & 0xFFFF
                packet[pos] = (d >> 8) & 0xFF
                packet[pos + 1] = d & 0xFF
        if self._pending_reserved_flag:
            self._pending_reserved_flag -= 1
            packet[1] |= int(V5Fad3Flags.RESERVED)
        if self._pending_invalid_headers:
            packet[0] = self._pending_invalid_headers.pop(0)
        if self._pending_truncations:
            trim = self._pending_truncations.pop(0)
            packet = packet[: max(0, len(packet) - trim)]

        raw_bytes = bytes(packet)
        self._last_encoded_packet = raw_bytes
        self._total_encoded_packets += 1
        self._total_encoded_segments += seg_count
        return raw_bytes

    def _emit_single_packet_batch(self, packet_due_ns: int) -> EmgBatch | None:
        raw_packet = self.build_next_fad3_packet()
        packets: list[tuple[int, bytes]] = []
        if self._pending_drop_packets:
            self._pending_drop_packets -= 1
        elif self._pending_delays:
            delay = self._pending_delays.pop(0)
            self._delivery_order += 1
            heapq.heappush(
                self._delayed_packets,
                (packet_due_ns + round(delay * 1e9), self._delivery_order, raw_packet),
            )
        else:
            packets.append((packet_due_ns, raw_packet))
        while self._delayed_packets and self._delayed_packets[0][0] <= packet_due_ns:
            _, _, delayed = heapq.heappop(self._delayed_packets)
            packets.append((packet_due_ns, delayed))
        return self._parser.parse_packets_to_batch(packets)

    @staticmethod
    def _concat_batches(batches: list[EmgBatch]) -> EmgBatch:
        if len(batches) == 1:
            return batches[0]
        first = batches[0]
        return EmgBatch(
            source_kind="mock",
            device_id=first.device_id,
            seq_start=first.seq_start,
            t_host_mono_ns=np.concatenate([b.t_host_mono_ns for b in batches]),
            t_device_s=np.concatenate([b.t_device_s for b in batches]),
            raw_uv=np.vstack([b.raw_uv for b in batches]),
            tick_ms=np.concatenate([b.tick_ms for b in batches if b.tick_ms is not None]),
            tick_raw=np.concatenate([b.tick_raw for b in batches if b.tick_raw is not None]),
            tick_unit="us",
            clock_epoch_id=first.clock_epoch_id,
            t_stream_s=np.concatenate([b.t_stream_s for b in batches if b.t_stream_s is not None]),
            anchor_eligible=EmgBatch.concatenate_anchors(batches),
            wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
            packet_seq=EmgBatch.concatenate_packet_seqs(batches),
            stream_id=first.stream_id,
            slot_nums=EmgBatch.concatenate_slot_nums(batches),
            raw_adc=EmgBatch.concatenate_raw_adc(batches),
            frame_flags=EmgBatch.concatenate_frame_flags(batches),
            _trusted=True,
        )

    def read_batch(self, timeout_s: float = 0.05) -> EmgBatch | None:
        if not self._connected or not self._streaming:
            raise RuntimeError("MockEmgSource must be connected and streaming before read_batch()")

        now_ns = self._clock_fn()
        if self._is_stalled(now_ns):
            if self._realtime_pacing and timeout_s > 0.0:
                self._sleep_fn(min(timeout_s, 0.01))
            return None

        if not self._realtime_pacing:
            step = (
                self._pending_short_counts[0]
                if self._pending_short_counts
                else self._segments_per_packet
            )
            self._paced_samples += step
            packet_due_ns = self._stream_start_mono_ns + int(
                (self._paced_samples * 1_000_000_000) // self._sample_rate_hz
            )
            return self._emit_single_packet_batch(packet_due_ns)

        next_target_samples = self._paced_samples + self._segments_per_packet
        next_due_ns = self._stream_start_mono_ns + int(
            (next_target_samples * 1_000_000_000) // self._sample_rate_hz
        )

        if now_ns < next_due_ns:
            wait_s = (next_due_ns - now_ns) / 1_000_000_000.0
            if timeout_s <= 0.0 or wait_s > timeout_s:
                if timeout_s > 0.0:
                    self._sleep_fn(timeout_s)
                return None
            self._sleep_fn(wait_s)
            now_ns = max(next_due_ns, self._clock_fn())

        if self._has_pending_fault():
            num_packets = 1
        else:
            due_total_samples = int(
                ((now_ns - self._stream_start_mono_ns) * self._sample_rate_hz) // 1_000_000_000
            )
            available_samples = max(
                self._segments_per_packet,
                due_total_samples - self._paced_samples,
            )
            num_packets = max(1, available_samples // self._segments_per_packet)

        batches: list[EmgBatch] = []
        for _ in range(num_packets):
            self._paced_samples += self._segments_per_packet
            packet_due_ns = self._stream_start_mono_ns + int(
                (self._paced_samples * 1_000_000_000) // self._sample_rate_hz
            )
            batch = self._emit_single_packet_batch(packet_due_ns)
            if batch is not None:
                batches.append(batch)

        if not batches:
            return None
        return self._concat_batches(batches)
