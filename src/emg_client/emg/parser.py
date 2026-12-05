"""FAD3 wire decoding only; ordering and final stream time belong to reorder.py."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emg_client.emg.contracts import (
    BleConstants,
    EmgBatch,
    EmgSample,
    EmgSourceKind,
    EmgStreamDiagnostics,
    validate_sample_rate_hz,
)
from emg_client.platform_adapters.base import normalize_ble_device_id
from emg_client.platform_adapters.clock import host_monotonic_ns

_SEGMENT_HEADER_STRUCT = struct.Struct(">QH")
_CHANNELS_16_STRUCT = struct.Struct(">16H")
_FULL_SEGMENT_16_STRUCT = struct.Struct(">QH16H")

_SEGMENT_DTYPE = np.dtype([("tick", ">u8"), ("channels", ">u2"), ("adc", ">u2", (16,))])

_UINT64_MASK = 0xFFFFFFFFFFFFFFFF


def raw_uint16_to_uv(raw: np.ndarray | Sequence[int]) -> np.ndarray:
    """Convert raw uint16 ADC codes (0..65535) to microvolts: (raw - 32768) * 0.195."""
    arr = np.asarray(raw, dtype=np.float64)
    return (arr - float(BleConstants.EMG_RAW_MIDPOINT)) * BleConstants.EMG_UV_SCALE


def uv_to_raw_uint16(uv: np.ndarray | Sequence[float]) -> np.ndarray:
    """Quantize microvolt values back to raw uint16 ADC codes clipped to [0, 65535]."""
    arr = np.asarray(uv, dtype=np.float64)
    codes = np.rint(arr / BleConstants.EMG_UV_SCALE + float(BleConstants.EMG_RAW_MIDPOINT))
    return np.clip(codes, 0, 65535).astype(np.uint16)


@dataclass(frozen=True, slots=True)
class Fad3Segment:
    """FAD3 wire segment; legacy tick_ms field holds raw ticks in the caller's configured unit."""

    tick_ms: int
    raw_channels: tuple[int, ...]
    channel_count: int = BleConstants.EMG_CHANNEL_COUNT

    def __init__(
        self,
        tick_ms: int,
        raw_channels: Sequence[int] | np.ndarray,
        channel_count: int | None = None,
    ) -> None:
        raw_tuple = tuple(int(v) & 0xFFFF for v in raw_channels)
        resolved_count = len(raw_tuple) if channel_count is None else int(channel_count)
        object.__setattr__(self, "tick_ms", int(tick_ms))
        object.__setattr__(self, "raw_channels", raw_tuple)
        object.__setattr__(self, "channel_count", resolved_count)

    @classmethod
    def from_uv(
        cls,
        tick_ms: int,
        uv_channels: Sequence[float] | np.ndarray,
        *,
        channel_count: int | None = None,
    ) -> Fad3Segment:
        raw_arr = uv_to_raw_uint16(uv_channels)
        return cls(
            tick_ms=tick_ms,
            raw_channels=raw_arr.tolist(),
            channel_count=channel_count,
        )


SegmentInput = (
    Fad3Segment
    | tuple[int, Sequence[int | float] | np.ndarray]
    | tuple[int, int, Sequence[int | float] | np.ndarray]
)


def _coerce_raw_channels(channels: Sequence[int | float] | np.ndarray) -> tuple[int, ...]:
    arr = np.asarray(channels)
    if np.issubdtype(arr.dtype, np.floating):
        raw_arr = uv_to_raw_uint16(arr)
        return tuple(int(v) for v in raw_arr.tolist())
    return tuple(int(v) & 0xFFFF for v in arr.tolist())


def encode_fad3_packet(
    segments: Sequence[SegmentInput],
    *,
    header: int = BleConstants.PACKET_HEADER,
    truncate_bytes: int = 0,
) -> bytes:
    """Encode 1..N segments into a big-endian FAD3 binary frame (0x02 + N * [>Q H 16H])."""
    buf = bytearray()
    buf.append(int(header) & 0xFF)

    for seg in segments:
        if isinstance(seg, Fad3Segment):
            tick_ms = seg.tick_ms
            channel_count = seg.channel_count
            raw_tuple = seg.raw_channels
        elif len(seg) == 2:
            tick_ms, channels = seg
            raw_tuple = _coerce_raw_channels(channels)
            channel_count = len(raw_tuple)
        elif len(seg) == 3:
            tick_ms, channel_count, channels = seg
            raw_tuple = _coerce_raw_channels(channels)
        else:
            raise ValueError(f"Unsupported segment descriptor: {seg!r}")

        tick_u64 = int(tick_ms) & _UINT64_MASK
        ch_u16 = int(channel_count) & 0xFFFF

        if (
            ch_u16 == BleConstants.EMG_CHANNEL_COUNT
            and len(raw_tuple) == BleConstants.EMG_CHANNEL_COUNT
        ):
            buf.extend(_FULL_SEGMENT_16_STRUCT.pack(tick_u64, ch_u16, *raw_tuple))
        else:
            buf.extend(_SEGMENT_HEADER_STRUCT.pack(tick_u64, ch_u16))
            if raw_tuple:
                buf.extend(struct.pack(f">{len(raw_tuple)}H", *raw_tuple))

    if truncate_bytes > 0:
        keep = max(0, len(buf) - int(truncate_bytes))
        return bytes(buf[:keep])
    return bytes(buf)


class EmgPacketParser:
    """Decode legal wire rows, including repeats and regressions, without reordering.

    seq_start is a decoded-row ordinal, t_stream_s is an unshifted device-time
    placeholder. Consumers requiring a final timeline must use EmgReorderBuffer.
    """

    def __init__(self, *, source_kind: EmgSourceKind = "ble",
                 device_id: str = "00:00:00:00:00:00",
                 sample_rate_hz: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ,
                 diagnostics: EmgStreamDiagnostics | None = None,
                 drop_invalid_tick_segments: bool = True, tick_unit: str = "ms") -> None:
        if source_kind not in ("mock", "ble"):
            raise ValueError(f"Invalid source_kind {source_kind!r}")
        validate_sample_rate_hz(sample_rate_hz)
        if tick_unit not in ("ms", "us"):
            raise ValueError("tick_unit must be ms or us")
        self._source_kind = source_kind
        self._device_id = normalize_ble_device_id(device_id)
        self._sample_rate_hz = sample_rate_hz
        self._tick_unit = tick_unit
        self._ticks_per_second = 1_000_000 if tick_unit == "us" else 1_000
        self._diagnostics = diagnostics if diagnostics is not None else EmgStreamDiagnostics()
        self._diagnostics.nominal_sample_rate_hz = sample_rate_hz
        self._diagnostics.tick_unit = tick_unit
        # Kept as a constructor compatibility argument; zero is always invalid on wire.
        self._next_seq_num = 0
        self._clock_epoch_id = 0
        self._epoch_reason = "initial"
        self._epoch_open = False

    @property
    def source_kind(self) -> EmgSourceKind:
        return self._source_kind

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def diagnostics(self) -> EmgStreamDiagnostics:
        return self._diagnostics

    @property
    def clock_epoch_id(self) -> int:
        return self._clock_epoch_id

    @property
    def next_seq_num(self) -> int:
        return self._next_seq_num

    def reset(self) -> None:
        self._diagnostics.reset()
        self._next_seq_num = 0
        self._clock_epoch_id = 0
        self._epoch_reason = "initial"
        self._epoch_open = False

    def begin_clock_epoch(self, reason: str) -> None:
        if self._epoch_open:
            self._clock_epoch_id += 1
        self._epoch_open = False
        self._epoch_reason = reason

    def _decoded(self, ticks: np.ndarray, raw_uv: np.ndarray,
                 hosts: list[int], counts: list[int]) -> EmgBatch:
        diag = self._diagnostics
        first_tick, last_tick = int(ticks[0]), int(ticks[-1])
        if diag.first_tick_raw is None:
            diag.first_tick_raw = first_tick
            diag.first_tick_ms = first_tick * 1000.0 / self._ticks_per_second
        diag.last_tick_raw = last_tick
        diag.last_tick_ms = last_tick * 1000.0 / self._ticks_per_second
        diag.valid_packets += len(hosts)
        diag.valid_samples += len(ticks)
        for host, count in zip(hosts, counts, strict=True):
            if diag.first_host_mono_ns is None:
                diag.first_host_mono_ns = host
                diag.first_packet_samples = count
            elif diag.last_host_mono_ns is not None and host >= diag.last_host_mono_ns:
                diag.max_host_gap_ms = max(diag.max_host_gap_ms,
                                          (host - diag.last_host_mono_ns) / 1_000_000.0)
            diag.last_host_mono_ns = host
        if not self._epoch_open:
            diag.clock_epochs.append({
                "epoch_id": self._clock_epoch_id, "reason": self._epoch_reason,
                "seq_start": self._next_seq_num, "first_tick_raw": first_tick,
                "tick_unit": self._tick_unit, "first_host_mono_ns": hosts[0],
                "stream_offset_s": 0.0, "mapping": "wire device time; not a final stream timeline",
            })
            diag.clock_epoch_count += 1
            self._epoch_open = True
        diag.update_effective_hz()
        seq_start = self._next_seq_num
        self._next_seq_num += len(ticks)
        tick_float = ticks.astype(np.float64)
        device = tick_float / self._ticks_per_second
        return EmgBatch(
            source_kind=self._source_kind, device_id=self._device_id, seq_start=seq_start,
            t_host_mono_ns=(np.full(len(ticks), hosts[0], dtype=np.int64) if len(hosts) == 1
                            else np.repeat(np.asarray(hosts, dtype=np.int64), counts)),
            t_device_s=device, raw_uv=raw_uv,
            tick_ms=tick_float * 1000.0 / self._ticks_per_second,
            tick_raw=ticks, tick_unit=self._tick_unit, clock_epoch_id=self._clock_epoch_id,
            t_stream_s=device.copy(), _trusted=True,
        )

    def _fast_batch(self, packets: Sequence[tuple[int, bytes | bytearray | memoryview]],
                    ) -> EmgBatch | None:
        payloads, hosts, counts = [], [], []
        for host, packet in packets:
            try:
                view = memoryview(packet).cast("B")
            except (TypeError, ValueError):
                return None
            if (len(view) <= 1 or view[0] != BleConstants.PACKET_HEADER
                    or (len(view) - 1) % _SEGMENT_DTYPE.itemsize):
                return None
            payloads.append(view[1:])
            hosts.append(int(host))
            counts.append((len(view) - 1) // _SEGMENT_DTYPE.itemsize)
        if not payloads:
            return None
        wire = np.frombuffer(payloads[0] if len(payloads) == 1 else b"".join(payloads),
                             dtype=_SEGMENT_DTYPE)
        if np.any(wire["tick"] == 0) or np.any(wire["channels"] != 16):
            return None
        ticks = wire["tick"].astype(np.uint64)
        raw_uv = raw_uint16_to_uv(wire["adc"])
        self._diagnostics.total_packets += len(packets)
        return self._decoded(ticks, raw_uv, hosts, counts)

    def _fast_packet(self, packet: bytes | bytearray | memoryview, host: int) -> EmgBatch | None:
        return self._fast_batch([(host, packet)])

    def _parse_segments(self, packet: bytes | bytearray | memoryview,
                        t_host_mono_ns: int | None = None) -> EmgBatch | None:
        host = host_monotonic_ns() if t_host_mono_ns is None else int(t_host_mono_ns)
        diag = self._diagnostics
        diag.total_packets += 1
        try:
            view = memoryview(packet).cast("B")
        except (TypeError, ValueError):
            diag.invalid_header_count += 1
            diag.malformed_packets += 1
            return None
        if not view or view[0] != BleConstants.PACKET_HEADER:
            diag.empty_packets += int(not view)
            diag.invalid_header_count += 1
            diag.malformed_packets += 1
            return None
        ticks, rows = [], []
        offset, malformed = 1, False
        if len(view) == 1:
            diag.truncated_segment_count += 1
            malformed = True
        while offset < len(view):
            if offset + BleConstants.FAD3_SEGMENT_HEADER_BYTES > len(view):
                diag.truncated_segment_count += 1
                malformed = True
                break
            tick, channels = _SEGMENT_HEADER_STRUCT.unpack_from(view, offset)
            if channels != BleConstants.EMG_CHANNEL_COUNT:
                diag.channel_mismatch_count += 1
                malformed = True
                break
            if offset + BleConstants.FAD3_SEGMENT_BYTES > len(view):
                diag.truncated_segment_count += 1
                malformed = True
                break
            raw = _CHANNELS_16_STRUCT.unpack_from(view, offset + 10)
            offset += BleConstants.FAD3_SEGMENT_BYTES
            if tick == 0:
                diag.non_positive_tick_count += 1
                malformed = True
                continue
            ticks.append(tick)
            rows.append(raw)
        diag.malformed_packets += int(malformed)
        if not ticks:
            return None
        return self._decoded(np.asarray(ticks, dtype=np.uint64), raw_uint16_to_uv(rows),
                             [host], [len(ticks)])

    def parse_packet(self, packet: bytes | bytearray | memoryview,
                     t_host_mono_ns: int | None = None) -> list[EmgSample]:
        batch = self._parse_segments(packet, t_host_mono_ns)
        return [] if batch is None else batch.to_samples()

    def parse_packet_to_batch(self, packet: bytes | bytearray | memoryview,
                              t_host_mono_ns: int | None = None) -> EmgBatch | None:
        host = host_monotonic_ns() if t_host_mono_ns is None else int(t_host_mono_ns)
        fast = self._fast_packet(packet, host)
        return fast if fast is not None else self._parse_segments(packet, host)

    def parse_packets_to_batch(self, packets: Sequence[tuple[int, bytes]]) -> EmgBatch | None:
        if len(packets) == 1:
            host, packet = packets[0]
            return self.parse_packet_to_batch(packet, host)
        fast = self._fast_batch(packets)
        if fast is not None:
            return fast
        batches = [batch for host, packet in packets
                   if (batch := self.parse_packet_to_batch(packet, host)) is not None]
        if not batches:
            return None
        if len(batches) == 1:
            return batches[0]
        first = batches[0]
        arrays = {name: np.concatenate([getattr(batch, name) for batch in batches])
                  for name in ("t_host_mono_ns", "t_device_s", "raw_uv", "tick_ms",
                               "tick_raw", "t_stream_s")}
        return EmgBatch(source_kind=first.source_kind, device_id=first.device_id,
                        seq_start=first.seq_start, tick_unit=first.tick_unit,
                        clock_epoch_id=first.clock_epoch_id,
                        anchor_eligible=EmgBatch.concatenate_anchors(batches),
                        **arrays, _trusted=True)
