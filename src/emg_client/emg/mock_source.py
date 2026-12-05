"""First-class 50..4000Hz MockEmgSource with FAD3 binary round-trip and fault injection."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from emg_client.emg.contracts import (
    BleConstants,
    EmgBatch,
    EmgSourceKind,
    EmgStreamDiagnostics,
)
from emg_client.emg.parser import (
    EmgPacketParser,
    Fad3Segment,
    encode_fad3_packet,
)
from emg_client.emg.source import EmgDeviceSource
from emg_client.platform_adapters.base import BleAdapter
from emg_client.platform_adapters.clock import host_monotonic_ns

DEFAULT_MOCK_DEVICE_ID = "mock:wristband-2000hz"
DEFAULT_MOCK_SAMPLE_RATE_HZ = 2000
_WIRE_SEGMENT = np.dtype([("tick", ">u8"), ("channels", ">u2"), ("adc", ">u2", (16,))])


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
    """Wide-rate (50..4000Hz) mock EMG source generating and decoding real FAD3 frames."""

    def __init__(
        self,
        device_id: str = DEFAULT_MOCK_DEVICE_ID,
        *,
        sample_rate_hz: int = DEFAULT_MOCK_SAMPLE_RATE_HZ,
        segments_per_packet: int = 10,
        start_tick_ms: int = 1_000,
        realtime_pacing: bool = True,
        waveform_config: MockWaveformConfig | None = None,
        ble_adapter: BleAdapter | None = None,
        clock_fn: Callable[[], int] = host_monotonic_ns,
        sleep_fn: Callable[[float], None] = time.sleep,
        tick_unit: str = "ms",
    ) -> None:
        super().__init__(
            device_id=device_id,
            sample_rate_hz=sample_rate_hz,
            ble_adapter=ble_adapter,
        )
        if not (1 <= segments_per_packet <= BleConstants.MAX_SEGMENT_CHANNELS):
            raise ValueError(
                f"segments_per_packet must be in 1..{BleConstants.MAX_SEGMENT_CHANNELS}, "
                f"got {segments_per_packet}"
            )
        if start_tick_ms <= 0:
            raise ValueError(f"start_tick_ms must be > 0, got {start_tick_ms}")

        self._segments_per_packet = int(segments_per_packet)
        self._start_tick_ms = int(start_tick_ms)
        self._tick_multiplier = 1000 if tick_unit == "us" else 1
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
        self._angular_frequencies = np.array([
            two_pi * cfg.base_freq_hz, two_pi * cfg.powerline_freq_hz,
            two_pi * (3.0 * cfg.powerline_freq_hz), two_pi * cfg.high_freq_hz,
        ])[:, None, None]
        self._amplitudes = np.array([
            cfg.base_amplitude_uv, cfg.powerline_amplitude_uv,
            cfg.harmonic_150_amplitude_uv, cfg.high_freq_amplitude_uv,
        ])[:, None, None]
        self._phases = np.stack([
            self._channel_phases, self._powerline_phases,
            self._harmonic_phases, self._channel_phases,
        ])
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._rng = np.random.default_rng(self._waveform_config.random_seed)

        self._parser = EmgPacketParser(
            source_kind="mock",
            device_id=self._device_id,
            sample_rate_hz=self._sample_rate_hz,
            tick_unit=tick_unit,
        )

        self._stream_start_mono_ns: int = 0
        self._paced_samples: int = 0
        self._device_sample_cursor: int = 0
        self._total_encoded_packets: int = 0
        self._total_encoded_segments: int = 0
        self._last_encoded_packet: bytes | None = None

        # Programmable fault injection state
        self._stalled: bool = False
        self._stall_until_mono_ns: int | None = None
        self._pending_invalid_headers: list[int] = []
        self._pending_truncations: list[int] = []
        self._pending_channel_mismatches: list[int] = []
        self._pending_non_positive_ticks: list[int] = []
        self._pending_tick_regressions: list[int] = []

    @property
    def source_kind(self) -> EmgSourceKind:
        return "mock"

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
        self._streaming = True
        self._stream_start_mono_ns = self._clock_fn()
        self._paced_samples = 0

    def stop_stream(self) -> None:
        """Stop streaming while preserving connection state (matches cmd=5 persistent BLE link)."""
        self._streaming = False

    def disconnect(self) -> None:
        self._streaming = False
        self._connected = False

    def reset_stream_session_boundary(self) -> None:
        """Reset parser state and re-anchor pacing when cutting over from preview to a session."""
        self._parser.reset()
        if self._streaming:
            self._stream_start_mono_ns = self._clock_fn()
            self._paced_samples = 0

    # ------------------------------------------------------------------
    # Programmable fault injection hooks
    # ------------------------------------------------------------------

    def inject_stall(self, duration_s: float | None = None) -> None:
        """Simulate BLE notification stream stall (indefinite if duration_s is None)."""
        self._stalled = True
        if duration_s is not None:
            if duration_s <= 0:
                raise ValueError(f"duration_s must be > 0, got {duration_s}")
            self._stall_until_mono_ns = self._clock_fn() + int(duration_s * 1_000_000_000)
        else:
            self._stall_until_mono_ns = None

    def clear_stall(self) -> None:
        """Resume streaming after an injected stall and re-anchor deficit accumulator."""
        self._stalled = False
        self._stall_until_mono_ns = None
        if self._streaming:
            self._stream_start_mono_ns = self._clock_fn()
            self._paced_samples = 0

    def inject_invalid_header(self, *, header_byte: int = 0xFF, count: int = 1) -> None:
        """Queue `count` FAD3 packets with a corrupted header byte (!= 0x02)."""
        if (header_byte & 0xFF) == BleConstants.PACKET_HEADER:
            raise ValueError("header_byte for fault injection must not equal 0x02")
        if count <= 0:
            raise ValueError("count must be > 0")
        self._pending_invalid_headers.extend([header_byte & 0xFF] * count)

    def inject_truncated_packet(self, *, truncate_bytes: int = 12, count: int = 1) -> None:
        """Queue `count` FAD3 packets with `truncate_bytes` stripped from the end."""
        if truncate_bytes <= 0:
            raise ValueError("truncate_bytes must be > 0")
        if count <= 0:
            raise ValueError("count must be > 0")
        self._pending_truncations.extend([int(truncate_bytes)] * count)

    def inject_channel_mismatch(self, *, channel_count: int = 8, count: int = 1) -> None:
        """Queue `count` FAD3 packets whose segments declare `channel_count != 16`."""
        if channel_count == BleConstants.EMG_CHANNEL_COUNT:
            raise ValueError("channel_count for fault injection must not equal 16")
        if count <= 0:
            raise ValueError("count must be > 0")
        self._pending_channel_mismatches.extend([int(channel_count)] * count)

    def inject_non_positive_tick(self, *, tick_ms: int = 0, count: int = 1) -> None:
        """Queue `count` FAD3 segments with a non-positive device tick (<= 0, A-02 anomaly)."""
        if tick_ms > 0:
            raise ValueError(f"tick_ms for non-positive tick injection must be <= 0, got {tick_ms}")
        if count <= 0:
            raise ValueError("count must be > 0")
        self._pending_non_positive_ticks.extend([int(tick_ms)] * count)

    def inject_tick_regression(self, *, backstep_ms: int = 50, count: int = 1) -> None:
        """Queue `count` FAD3 segments whose device tick steps backward by `backstep_ms`."""
        if backstep_ms <= 0:
            raise ValueError(f"backstep_ms must be > 0, got {backstep_ms}")
        if count <= 0:
            raise ValueError("count must be > 0")
        self._pending_tick_regressions.extend([int(backstep_ms)] * count)

    def inject_sequence_jump(self, *, skip_samples: int = 20) -> None:
        """Advance device sample/tick cursor by `skip_samples` to simulate radio packet loss."""
        if skip_samples <= 0:
            raise ValueError(f"skip_samples must be > 0, got {skip_samples}")
        self._device_sample_cursor += int(skip_samples)

    def _has_pending_packet_fault(self) -> bool:
        return bool(
            self._pending_invalid_headers
            or self._pending_truncations
            or self._pending_channel_mismatches
            or self._pending_non_positive_ticks
            or self._pending_tick_regressions
        )

    def _is_stalled(self, now_ns: int) -> bool:
        if not self._stalled:
            return False
        if self._stall_until_mono_ns is not None and now_ns >= self._stall_until_mono_ns:
            self.clear_stall()
            return False
        return True

    # ------------------------------------------------------------------
    # Waveform synthesis & FAD3 packet construction
    # ------------------------------------------------------------------

    def synthesize_raw_uv(self, sample_indices: np.ndarray) -> np.ndarray:
        """Synthesize (N, 16) float64 microvolt waveform for given sample indices."""
        idx = np.asarray(sample_indices, dtype=np.float64)
        t_s = idx[:, np.newaxis] / float(self._sample_rate_hz)
        cfg = self._waveform_config

        # Evaluate independent components together, but preserve every scalar
        # multiply and the original left-to-right summation/quantization order.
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

    def _sample_index_to_tick_ms(self, sample_index: int) -> int:
        return (self._start_tick_ms * self._tick_multiplier
                + (sample_index * 1000 * self._tick_multiplier) // self._sample_rate_hz)

    def build_next_fad3_packet(self, n_segments: int | None = None) -> bytes:
        """Build the next big-endian FAD3 packet (including any queued fault injection)."""
        seg_count = self._segments_per_packet if n_segments is None else int(n_segments)
        indices = np.arange(
            self._device_sample_cursor,
            self._device_sample_cursor + seg_count,
            dtype=np.int64,
        )
        self._device_sample_cursor += seg_count

        uv_matrix = self.synthesize_raw_uv(indices)
        # Synthesis returns a private float64 matrix. Quantize that temporary
        # in place with the public converter's exact operation order.
        uv_matrix /= BleConstants.EMG_UV_SCALE
        uv_matrix += float(BleConstants.EMG_RAW_MIDPOINT)
        np.rint(uv_matrix, out=uv_matrix)
        np.clip(uv_matrix, 0, 65535, out=uv_matrix)
        raw_u16_matrix = uv_matrix.astype(np.uint16)

        if seg_count > 0 and not self._has_pending_packet_fault():
            # Still exercise the real wire encoder/decoder, without per-sample
            # segment objects. Python integer arithmetic preserves uint64 wrap
            # even for deliberately extreme start ticks used in diagnostics.
            buffer = bytearray(1 + seg_count * _WIRE_SEGMENT.itemsize)
            buffer[0] = BleConstants.PACKET_HEADER
            wire = np.ndarray(seg_count, dtype=_WIRE_SEGMENT, buffer=buffer, offset=1)
            wire["tick"] = [self._sample_index_to_tick_ms(i) & 0xFFFFFFFFFFFFFFFF
                            for i in indices.tolist()]
            wire["channels"] = BleConstants.EMG_CHANNEL_COUNT
            wire["adc"] = raw_u16_matrix
            packet = bytes(buffer)
            self._last_encoded_packet = packet
            self._total_encoded_packets += 1
            self._total_encoded_segments += seg_count
            return packet

        override_ch_count: int | None = None
        if self._pending_channel_mismatches:
            override_ch_count = self._pending_channel_mismatches.pop(0)

        segments: list[Fad3Segment] = []
        for row_idx, sample_idx in enumerate(indices.tolist()):
            normal_tick = self._sample_index_to_tick_ms(int(sample_idx))
            if self._pending_non_positive_ticks:
                tick_ms = self._pending_non_positive_ticks.pop(0)
            elif self._pending_tick_regressions:
                backstep = self._pending_tick_regressions.pop(0)
                tick_ms = max(1, normal_tick - backstep * self._tick_multiplier)
            else:
                tick_ms = normal_tick

            raw_row = raw_u16_matrix[row_idx].tolist()
            if override_ch_count is not None:
                if override_ch_count > 0 and override_ch_count <= BleConstants.MAX_SEGMENT_CHANNELS:
                    adjusted_raw = (raw_row * 4)[:override_ch_count]
                else:
                    adjusted_raw = raw_row
                segments.append(
                    Fad3Segment(
                        tick_ms=tick_ms,
                        raw_channels=adjusted_raw,
                        channel_count=override_ch_count,
                    )
                )
            else:
                segments.append(
                    Fad3Segment(
                        tick_ms=tick_ms,
                        raw_channels=raw_row,
                        channel_count=BleConstants.EMG_CHANNEL_COUNT,
                    )
                )

        header = BleConstants.PACKET_HEADER
        if self._pending_invalid_headers:
            header = self._pending_invalid_headers.pop(0)

        truncate_bytes = 0
        if self._pending_truncations:
            truncate_bytes = self._pending_truncations.pop(0)

        packet = encode_fad3_packet(
            segments,
            header=header,
            truncate_bytes=truncate_bytes,
        )
        self._last_encoded_packet = packet
        self._total_encoded_packets += 1
        self._total_encoded_segments += seg_count
        return packet

    def _emit_single_packet_batch(self, packet_due_ns: int) -> EmgBatch | None:
        raw_packet = self.build_next_fad3_packet(self._segments_per_packet)
        return self._parser.parse_packet_to_batch(raw_packet, t_host_mono_ns=packet_due_ns)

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
            tick_raw=np.concatenate([b.tick_raw for b in batches]),
            tick_unit=first.tick_unit, clock_epoch_id=first.clock_epoch_id,
            t_stream_s=np.concatenate([b.t_stream_s for b in batches]),
        )

    def read_batch(self, timeout_s: float = 0.05) -> EmgBatch | None:
        """Read next decoded EmgBatch via real FAD3 byte encoding + EmgPacketParser."""
        if not self._connected or not self._streaming:
            raise RuntimeError("MockEmgSource must be connected and streaming before read_batch()")

        now_ns = self._clock_fn()
        if self._is_stalled(now_ns):
            if self._realtime_pacing and timeout_s > 0.0:
                self._sleep_fn(min(timeout_s, 0.01))
            return None

        if not self._realtime_pacing:
            self._paced_samples += self._segments_per_packet
            packet_due_ns = self._stream_start_mono_ns + int(
                (self._paced_samples * 1_000_000_000) // self._sample_rate_hz
            )
            return self._emit_single_packet_batch(packet_due_ns)

        # Real-time deficit accumulator pacing against monotonic clock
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

        if self._has_pending_packet_fault():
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
