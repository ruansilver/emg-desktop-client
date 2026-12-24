"""Pure-V5 wire codec parity, uint32 packet_seq wrap/tracking, and bounded reorder regressions.

Legacy 0x02/0x03/0x04 compact codecs, 24-bit wrap, and 0x04 silence-split paths were
formally retired in 1.2.1 (S007); full V5 TV-01..08 byte vectors live in
`tests/test_v5_protocol_and_reorder.py`. This suite preserves packet_seq wrap,
reordering, duplicate, overflow, and cross-reconnect loss accumulation coverage.
"""

from __future__ import annotations

import numpy as np

from emg_client.config.models import EmgConfig, EmgResamplerConfig
from emg_client.emg.contracts import BleConstants, EmgBatch, V5Fad3Flags
from emg_client.emg.mock_source import MockEmgSource
from emg_client.emg.parser import (
    EmgPacketParser,
    decode_fad3_v5_frame,
    encode_fad3_v5_packet,
    v5_fad3_packet_len,
)
from emg_client.emg.reorder import EmgReorderBuffer, PacketSeqTracker


def _cfg(rate: int = 1000, window: float = 0.15) -> EmgConfig:
    return EmgConfig(
        sample_rate_hz=rate,
        tick_unit="us",
        reorder_window_seconds=window,
        enable_bandpass=False,
        notch_strategy="none",
        resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=rate),
    )


def _v5_pkt(
    *,
    stream_id: int = 1,
    packet_seq: int = 0,
    first_slot: int = 0,
    count: int = 6,
    t0_us: int = 1_000_000,
    step_us: int = 1000,
    flags: int = 0,
) -> bytes:
    ticks = [t0_us + i * step_us for i in range(count)]
    adc = np.full((count, 16), 33768, dtype=np.uint16)
    return encode_fad3_v5_packet(
        stream_id=stream_id,
        packet_seq=packet_seq,
        first_slot=first_slot,
        timestamps_us=ticks,
        raw_adc=adc,
        flags=flags,
    )


def test_v5_wire_rejects_legacy_headers_and_recovers_on_next_valid_frame() -> None:
    parser = EmgPacketParser(source_kind="ble", device_id="AA:BB:CC:DD:EE:01", sample_rate_hz=1000)
    valid = _v5_pkt(stream_id=1, packet_seq=0, first_slot=0, count=6)
    assert len(valid) == v5_fad3_packet_len(6)
    for bad in (
        b"",
        b"\x02" + valid[1:],
        b"\x03" + valid[1:],
        b"\x04" + valid[1:],
        valid[:-3],
        bytes([0x05, valid[1] | 0x80]) + valid[2:],
    ):
        assert parser.parse_packet_to_batch(bad, t_host_mono_ns=1_000_000_000) is None
    assert parser.diagnostics.malformed_packets == 6
    assert parser.diagnostics.empty_packets == 1
    recovered = parser.parse_packet_to_batch(valid, t_host_mono_ns=1_006_000_000)
    assert recovered is not None
    assert recovered.sample_count == 6
    assert recovered.wire_protocol == BleConstants.WIRE_PROTOCOL_V5
    assert parser.diagnostics.valid_packets == 1


def test_v5_frame_flags_roundtrip() -> None:
    flags = int(V5Fad3Flags.SHORT_TAIL | V5Fad3Flags.TIMING_ANOMALY | V5Fad3Flags.QUEUE_WARN)
    raw = _v5_pkt(stream_id=7, packet_seq=42, first_slot=100, count=3, flags=flags)
    frame = decode_fad3_v5_frame(raw)
    assert frame.stream_id == 7
    assert frame.packet_seq == 42
    assert frame.first_slot == 100
    assert frame.count == 3
    assert frame.is_short_tail and frame.has_timing_anomaly and frame.has_queue_warn


def test_packet_seq_tracker_uint32_wrap_recovery_duplicates_and_overflow() -> None:
    tracker = PacketSeqTracker(history_capacity=16)
    base = 0xFFFFFFFE
    # Arrive 0xFFFFFFFE, skip 0xFFFFFFFF, arrive 0, duplicate 0, backfill 0xFFFFFFFF
    tracker.observe(base, first_slot=0)
    tracker.observe(0, first_slot=12)
    tracker.observe(0, first_slot=12)
    tracker.observe(0xFFFFFFFF, first_slot=6)
    tracker.settle(flush=True)
    snap = tracker.snapshot()
    assert snap["supported"] is True
    assert snap["tracking_complete"] is True
    assert snap["confirmed_missing_packets"] == 0
    assert snap["duplicate_packets_count"] == 1
    assert snap["recovered_out_of_order_packets"] == 1

    # Overflow bounds memory and sets confirmed_missing_packets=None
    bounded = PacketSeqTracker(history_capacity=4)
    for i in range(10):
        bounded.observe(i * 2, first_slot=i * 12)
    snap_ovf = bounded.snapshot()
    assert snap_ovf["tracking_complete"] is False
    assert snap_ovf["tracking_overflow_count"] == 1
    assert snap_ovf["confirmed_missing_packets"] is None


def test_packet_seq_loss_accumulates_across_reconnect_without_cross_epoch_gap() -> None:
    parser = EmgPacketParser(source_kind="ble", device_id="AA:BB:CC:DD:EE:01", sample_rate_hz=1000)
    engine = EmgReorderBuffer(_cfg(1000, window=0.1))
    # Epoch 0 (stream_id=1): seq 0, skip seq 1, seq 2 -> 1 confirmed missing packet
    for seq, slot, host in ((0, 0, 1_000_000_000), (2, 12, 1_012_000_000)):
        b = parser.parse_packet_to_batch(
            _v5_pkt(stream_id=1, packet_seq=seq, first_slot=slot, t0_us=1_000_000 + slot * 1000),
            t_host_mono_ns=host,
        )
        assert b is not None
        engine.push(b, host)
    # Reconnect -> Epoch 1 (stream_id=2): seq 0, skip seq 1 & 2, seq 3 -> +2 missing packets
    parser.begin_clock_epoch("reconnect")
    for seq, slot, host in ((0, 0, 2_000_000_000), (3, 18, 2_018_000_000)):
        b = parser.parse_packet_to_batch(
            _v5_pkt(stream_id=2, packet_seq=seq, first_slot=slot, t0_us=500_000 + slot * 1000),
            t_host_mono_ns=host,
        )
        assert b is not None
        engine.push(b, host)
    engine.flush_all()
    snap = engine.diagnostics_snapshot()
    psq = snap["packet_seq_quality"]
    assert psq["supported"] is True
    assert psq["tracking_complete"] is True
    assert psq["confirmed_missing_packets"] == 3
    assert snap["confirmed_missing_slots"] == 18


def test_mock_v5_delayed_packet_recovers_and_keeps_metadata() -> None:
    source = MockEmgSource(sample_rate_hz=1000, segments_per_packet=6, realtime_pacing=False)
    source.connect()
    source.start_stream()
    engine = EmgReorderBuffer(_cfg(1000, window=0.15))
    emitted: list[EmgBatch] = []
    for i in range(20):
        if i == 5:
            source.inject_delayed_packet(delay_seconds=0.02, count=1)
        b = source.read_batch(0.0)
        if b is not None:
            emitted.extend(engine.push(b, int(b.t_host_mono_ns[-1])).batches)
    emitted.extend(engine.flush_all())
    slots = [int(s) for b in emitted for s in b.slot_nums]
    assert slots == sorted(slots)
    assert len(set(slots)) == len(slots)
    assert engine.diagnostics.backfilled_samples_count >= 6
    assert engine.diagnostics.late_dropped_count == 0
    assert all(b.wire_protocol == BleConstants.WIRE_PROTOCOL_V5 for b in emitted)
