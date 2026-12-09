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
_PROTOCOLS = {
    BleConstants.PACKET_HEADER_V2: BleConstants.WIRE_PROTOCOL_V2,
    BleConstants.PACKET_HEADER_V3: BleConstants.WIRE_PROTOCOL_V3,
    BleConstants.PACKET_HEADER_V4: BleConstants.WIRE_PROTOCOL_V4,
}


def _compact_dtype(header: int) -> np.dtype:
    endian = (BleConstants.FAD3_V3_ENDIAN if header == BleConstants.PACKET_HEADER_V3
              else BleConstants.FAD3_V4_ENDIAN)
    prefix = ([("seq", endian + "u4"), ("first", endian + "u8")]
              if header == BleConstants.PACKET_HEADER_V3 else [("first", "u1", (3,))])
    return np.dtype([("header", "u1"), *prefix,
                     ("deltas", endian + "u2", (6,)), ("adc", endian + "u2", (7, 16))])


def _encode_compact(header: int, first: int, deltas: Sequence[int], adc: np.ndarray,
                    packet_seq: int = 0) -> bytes:
    deltas = [int(d) for d in deltas]
    if len(deltas) != 6 or not all(0 < d <= 65535 for d in deltas) or any(
        a >= b for a, b in zip(deltas, deltas[1:], strict=False)
    ):
        raise ValueError("Six strictly increasing uint16 deltas are required")
    raw = np.asarray(adc)
    if raw.shape != (7, 16) or raw.dtype.kind not in "ui" or np.any(raw > 65535):
        raise ValueError("ADC must contain (7, 16) uint16 codes")
    if np.any(raw < 0):
        raise ValueError("ADC codes must be nonnegative")
    v3 = header == BleConstants.PACKET_HEADER_V3
    if not (0 <= first < (1 << (64 if v3 else 24))):
        raise ValueError("First timestamp is outside the wire range")
    if v3 and (first == 0 or first + deltas[-1] > _UINT64_MASK):
        raise ValueError("First timestamp must be positive and deltas must not overflow uint64")
    if not 0 <= packet_seq < (1 << 32):
        raise ValueError("packet_seq must be uint32")
    wire = np.zeros(1, dtype=_compact_dtype(header))
    wire["header"] = header
    if v3:
        wire["seq"] = packet_seq
        wire["first"] = first
    else:
        byteorder = "big" if BleConstants.FAD3_V4_ENDIAN == ">" else "little"
        wire["first"] = list(first.to_bytes(3, byteorder))
    wire["deltas"] = deltas
    wire["adc"] = raw
    return wire.tobytes()


def _compact_times(first: int | None, deltas: Sequence[int] | None,
                   ticks_us: Sequence[int] | None) -> tuple[int, Sequence[int]]:
    if ticks_us is not None:
        if first is not None or deltas is not None or len(ticks_us) != 7:
            raise ValueError("Provide seven absolute ticks_us or first timestamp plus deltas")
        ticks = [int(t) for t in ticks_us]
        return ticks[0], [t - ticks[0] for t in ticks[1:]]
    if first is None or deltas is None:
        raise ValueError("Provide first timestamp and deltas")
    return int(first), deltas


def encode_fad3_v3_packet(packet_seq: int, first_tick_us: int | None = None,
                          deltas_us: Sequence[int] | None = None,
                          raw_adc_7x16: np.ndarray | None = None, *,
                          ticks_us: Sequence[int] | None = None) -> bytes:
    """Encode 0x03 using a first tick plus offsets, or seven absolute ticks_us."""
    first, deltas = _compact_times(first_tick_us, deltas_us, ticks_us)
    return _encode_compact(BleConstants.PACKET_HEADER_V3, first, deltas,
                           raw_adc_7x16, packet_seq)


def encode_fad3_v4_packet(first_tick_us_24: int | None = None,
                          deltas_us: Sequence[int] | None = None,
                          raw_adc_7x16: np.ndarray | None = None, *,
                          ticks_us: Sequence[int] | None = None) -> bytes:
    """Encode 0x04, reducing an absolute ticks_us origin to its low 24 wire bits."""
    first, deltas = _compact_times(first_tick_us_24, deltas_us, ticks_us)
    if ticks_us is not None:
        if first < 0:
            raise ValueError("Absolute ticks_us must be nonnegative")
        first %= BleConstants.FAD3_V4_MOD24
    return _encode_compact(BleConstants.PACKET_HEADER_V4, first, deltas, raw_adc_7x16)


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
        self._configured_tick_unit = tick_unit
        self._tick_unit = tick_unit
        self._ticks_per_second = 1_000_000 if tick_unit == "us" else 1_000
        self._diagnostics = diagnostics if diagnostics is not None else EmgStreamDiagnostics()
        self._diagnostics.nominal_sample_rate_hz = sample_rate_hz
        self._diagnostics.tick_unit = tick_unit
        # drop_invalid_tick_segments is retained for constructor compatibility.
        self._next_seq_num = 0
        self._clock_epoch_id = 0
        self._epoch_reason = "initial"
        self._epoch_open = False
        self._locked_protocol: str | None = None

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
    def configured_tick_unit(self) -> str:
        return self._configured_tick_unit

    @property
    def clock_epoch_id(self) -> int:
        return self._clock_epoch_id

    @property
    def next_seq_num(self) -> int:
        return self._next_seq_num

    def reset(self, *, preserve_protocol: bool = False) -> None:
        protocol = self._locked_protocol if preserve_protocol else None
        epoch, epoch_open = self._clock_epoch_id, self._epoch_open
        self._diagnostics.reset()
        self._next_seq_num = 0
        self._clock_epoch_id = 0
        self._epoch_reason = "initial"
        self._epoch_open = False
        self._unlock_protocol()
        if protocol is not None:
            # A preview/recording boundary does not restart the wire stream.
            self._lock_protocol(protocol)
            self._clock_epoch_id = epoch
            # Keep reconnect identity even if no new packet arrives after cutover.
            self._epoch_open = epoch_open

    def begin_clock_epoch(self, reason: str) -> None:
        if self._epoch_open:
            self._clock_epoch_id += 1
        self._epoch_open = False
        self._epoch_reason = reason
        self._unlock_protocol()

    def _unlock_protocol(self) -> None:
        self._locked_protocol = None
        self._diagnostics.active_wire_protocol = None
        self._tick_unit = self._configured_tick_unit
        self._ticks_per_second = 1_000_000 if self._tick_unit == "us" else 1000
        self._diagnostics.tick_unit = self._tick_unit

    def _lock_protocol(self, protocol: str) -> None:
        self._locked_protocol = protocol
        self._diagnostics.active_wire_protocol = protocol
        self._tick_unit = (self._configured_tick_unit if protocol == BleConstants.WIRE_PROTOCOL_V2
                           else "us")
        self._ticks_per_second = 1_000_000 if self._tick_unit == "us" else 1000
        self._diagnostics.tick_unit = self._tick_unit

    def _decoded(self, ticks: np.ndarray, raw_uv: np.ndarray,
                 hosts: list[int], counts: list[int], *,
                 protocol: str = BleConstants.WIRE_PROTOCOL_V2,
                 packet_seq: np.ndarray | None = None) -> EmgBatch:
        diag = self._diagnostics
        # Legacy 0x02 keeps validated rows before a damaged suffix. Once those
        # rows are emitted, their protocol must also be locked to prevent mixing.
        self._lock_protocol(protocol)
        counter = {BleConstants.WIRE_PROTOCOL_V2: "v2_packets",
                   BleConstants.WIRE_PROTOCOL_V3: "v3_packets",
                   BleConstants.WIRE_PROTOCOL_V4: "v4_packets"}[protocol]
        setattr(diag, counter, getattr(diag, counter) + len(hosts))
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
        if not diag.clock_epochs or diag.clock_epochs[-1]["epoch_id"] != self._clock_epoch_id:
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
            wire_protocol=protocol, packet_seq=packet_seq,
            t_stream_s=device.copy(), _trusted=True,
        )

    def _fast_batch(self, packets: Sequence[tuple[int, bytes | bytearray | memoryview]],
                    ) -> EmgBatch | None:
        if not packets:
            return None
        try:
            header = memoryview(packets[0][1]).cast("B")[0]
        except (TypeError, ValueError, IndexError):
            return None
        protocol = _PROTOCOLS.get(header)
        if protocol is None or self._locked_protocol not in (None, protocol):
            return None
        if header != BleConstants.PACKET_HEADER_V2:
            return self._compact_batch(packets, header)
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

    def _compact_batch(self, packets: Sequence[tuple[int, bytes | bytearray | memoryview]],
                       header: int) -> EmgBatch | None:
        dtype = _compact_dtype(header)
        views, hosts = [], []
        for host, packet in packets:
            try:
                view = memoryview(packet).cast("B")
            except (TypeError, ValueError):
                return None
            if len(view) != dtype.itemsize or view[0] != header:
                return None
            views.append(view)
            hosts.append(int(host))
        wire = np.frombuffer(views[0] if len(views) == 1 else b"".join(views), dtype=dtype)
        deltas = wire["deltas"].astype(np.uint64)
        if np.any(deltas[:, 0] == 0) or np.any(deltas[:, 1:] <= deltas[:, :-1]):
            return None
        v3 = header == BleConstants.PACKET_HEADER_V3
        if v3:
            first = wire["first"].astype(np.uint64)
            if np.any(first == 0) or np.any(first > _UINT64_MASK - deltas[:, -1]):
                return None
            seq = np.repeat(wire["seq"].astype(np.uint32), 7)
        else:
            octets = wire["first"].astype(np.uint64)
            if BleConstants.FAD3_V4_ENDIAN == "<":
                octets = octets[:, ::-1]
            first = (octets[:, 0] << 16) | (octets[:, 1] << 8) | octets[:, 2]
            seq = None
        ticks = np.empty((len(views), 7), dtype=np.uint64)
        ticks[:, 0] = first
        ticks[:, 1:] = first[:, None] + deltas
        self._diagnostics.total_packets += len(packets)
        return self._decoded(ticks.ravel(), raw_uint16_to_uv(wire["adc"].reshape(-1, 16)),
                             hosts, [7] * len(hosts), protocol=_PROTOCOLS[header], packet_seq=seq)

    def _parse_compact(self, view: memoryview, host: int) -> EmgBatch | None:
        """Scalar reference/failure path with exactly one diagnostic per rejected frame."""
        header = view[0]
        v3 = header == BleConstants.PACKET_HEADER_V3
        diag = self._diagnostics
        expected = BleConstants.FAD3_V3_PACKET_BYTES if v3 else BleConstants.FAD3_V4_PACKET_BYTES
        if len(view) != expected:
            diag.truncated_segment_count += 1
        else:
            endian = BleConstants.FAD3_V3_ENDIAN if v3 else BleConstants.FAD3_V4_ENDIAN
            if v3:
                seq, first = struct.unpack_from(endian + "IQ", view, 1)
            else:
                first = int.from_bytes(view[1:4], "big" if endian == ">" else "little")
            deltas = struct.unpack_from(endian + "6H", view, 13 if v3 else 4)
            if v3 and first == 0:
                diag.non_positive_tick_count += 1
            elif (deltas[0] == 0 or any(a >= b for a, b in zip(deltas, deltas[1:], strict=False))
                  or first + deltas[-1] > _UINT64_MASK):
                diag.invalid_delta_count += 1
            else:
                adc = struct.unpack_from(endian + "112H", view, 25 if v3 else 16)
                return self._decoded(np.array([first, *[first + d for d in deltas]], np.uint64),
                                     raw_uint16_to_uv(np.array(adc).reshape(7, 16)), [host], [7],
                                     protocol=_PROTOCOLS[header],
                                     packet_seq=np.full(7, seq, np.uint32) if v3 else None)
        diag.malformed_packets += 1
        return None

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
        if not view or view[0] not in _PROTOCOLS:
            diag.empty_packets += int(not view)
            diag.invalid_header_count += 1
            diag.malformed_packets += 1
            return None
        protocol = _PROTOCOLS[view[0]]
        if self._locked_protocol not in (None, protocol):
            diag.protocol_mismatch_count += 1
            diag.malformed_packets += 1
            return None
        if view[0] != BleConstants.PACKET_HEADER_V2:
            return self._parse_compact(view, host)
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
                        wire_protocol=first.wire_protocol,
                        packet_seq=EmgBatch.concatenate_packet_seqs(batches),
                        **arrays, _trusted=True)
