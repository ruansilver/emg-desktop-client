"""Pure V5 wire fidelity and DEC-017 gap-only bounded ordering, without BLE hardware."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

from emg_client.config.models import (
    AppConfig,
    ConfigValidationError,
    EmgConfig,
    changed_locked_session_emg_fields,
)
from emg_client.emg.batching import EmgMicroBatcher
from emg_client.emg.contracts import BleConstants, EmgBatch
from emg_client.emg.mock_source import MockEmgSource
from emg_client.emg.parser import EmgPacketParser, encode_fad3_v5_packet, raw_uint16_to_uv
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.reorder import EmgReorderBuffer
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter


def config(window: float = 0.15, rate: int = 1000) -> EmgConfig:
    return EmgConfig(
        sample_rate_hz=rate,
        tick_unit="us",
        reorder_window_seconds=window,
        enable_bandpass=False,
        resampler={"enabled": True, "target_sample_rate_hz": rate},
    )


def batch(
    slots,
    host: int | list[int] = 1_000_000_000,
    epoch: int = 0,
    stream_id: int = 1,
    rate: int = 1000,
    adc_value: int = 33768,
    packet_seq: int = 0,
    ticks_us=None,
) -> EmgBatch:
    slot_arr = np.array(list(slots), dtype=np.uint32)
    n = len(slot_arr)
    if ticks_us is None:
        ticks = np.array(
            [1_000_000 + (int(s) * 1_000_000) // rate for s in slot_arr.tolist()], dtype=np.uint64
        )
    else:
        ticks = np.array(list(ticks_us), dtype=np.uint64)
    hosts = (
        np.full(n, host, dtype=np.int64)
        if np.isscalar(host)
        else np.array(host, dtype=np.int64)
    )
    adc = np.full((n, 16), adc_value, dtype=np.uint16)
    return EmgBatch(
        source_kind="mock",
        device_id="mock:reorder",
        seq_start=0,
        t_host_mono_ns=hosts,
        t_device_s=ticks.astype(np.float64) / 1_000_000.0,
        raw_uv=raw_uint16_to_uv(adc),
        tick_raw=ticks,
        tick_unit="us",
        clock_epoch_id=epoch,
        wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
        packet_seq=np.full(n, packet_seq, dtype=np.uint32),
        stream_id=stream_id,
        slot_nums=slot_arr,
        raw_adc=adc,
        frame_flags=np.zeros(n, dtype=np.uint8),
    )


def all_slots(batches: list[EmgBatch]) -> list[int]:
    return [int(s) for b in batches for s in b.slot_nums]


def feed(engine: EmgReorderBuffer, slots, host: int = 1_000_000_000, **kw):
    return engine.push(batch(slots, host, **kw), host)


@pytest.mark.parametrize("value", [-0.1, 0.51, 1.0, True, False, float("nan"), float("inf"), None])
def test_config_rejects_bad_reorder_window(value) -> None:
    with pytest.raises(ConfigValidationError, match="reorder_window_seconds"):
        config(value).validate()


@pytest.mark.parametrize("value", [0.0, 0.05, 0.15, 0.5, 0.12345])
def test_config_v5_roundtrip_and_session_lock(value: float) -> None:
    old = AppConfig().to_dict()
    old["emg"].pop("reorder_window_seconds")
    assert AppConfig.from_dict(old).emg.reorder_window_seconds == pytest.approx(0.15)
    before = config()
    after = replace(before, reorder_window_seconds=value)
    after.validate()
    assert changed_locked_session_emg_fields(before, after) == (
        () if value == 0.15 else ("reorder_window_seconds",)
    )


@pytest.mark.parametrize("rate", [250, 500, 1000, 1200, 2000])
@pytest.mark.parametrize("window", [0.0, 0.15])
def test_mode_matrix_pure_v5(rate: int, window: float) -> None:
    cfg = config(window, rate)
    assert cfg.reorder_dedup_supported is True
    expected = "active" if window > 0 else "zero_delay_dedup"
    assert cfg.reorder_mode == EmgReorderBuffer(cfg).mode == expected


def test_wire_fast_path_v5_uniform_batch_and_high_uint64_ticks(monkeypatch) -> None:
    parser = EmgPacketParser(source_kind="mock", device_id="mock:wire", tick_unit="us")

    def forbidden(*args, **kwargs):
        pytest.fail("legal uniform V5 packets must stay on vectorized fast path")

    monkeypatch.setattr(parser, "_parse_single_scalar", forbidden)
    t0 = (1 << 63) + 1_000
    adc = np.full((2, 16), 33768, dtype=np.uint16)
    wire = encode_fad3_v5_packet(
        stream_id=1, packet_seq=0, first_slot=0, timestamps_us=(t0, t0 + 1000), raw_adc=adc
    )
    decoded = parser.parse_packet_to_batch(wire, 1000)
    assert decoded is not None
    assert decoded.tick_raw.tolist() == [t0, t0 + 1000]
    assert decoded.slot_nums.tolist() == [0, 1]
    np.testing.assert_allclose(decoded.raw_uv, 195.0, atol=1e-12)
    grouped = parser.parse_packets_to_batch([(1000, wire), (2000, wire)])
    assert grouped is not None and grouped.sample_count == 4
    assert parser.diagnostics.malformed_packets == 0


def test_anchor_mask_validation_and_roundtrip() -> None:
    raw = batch([0, 1])
    with pytest.raises(ValueError, match="boolean mask"):
        replace(raw, anchor_eligible=np.array([1, 0]))
    with pytest.raises(ValueError, match="boolean mask"):
        replace(raw, anchor_eligible=np.array([True]))
    raw.anchor_eligible = np.array([True, False])
    raw.seq_start = 0
    first = EmgBatch.from_samples(EmgPipeline().process_batch(raw).to_samples())
    np.testing.assert_array_equal(first.anchor_eligible, [True, False])
    second = batch([2])
    second.seq_start = 2
    mb = EmgMicroBatcher(1)
    mb.push(first, now=0, sample_rate_hz=1000)
    mb.push(second, now=0, sample_rate_hz=1000)
    flushed = mb.flush()
    assert flushed is not None
    np.testing.assert_array_equal(flushed.anchor_eligible, [True, False, True])
    assert flushed.slot_nums.tolist() == [0, 1, 2]


def test_unsigned_tick_survives_samples_pipeline_and_shm() -> None:
    raw = batch([0, 1], ticks_us=[2**63 + 1, 2**64 - 1])
    copied = EmgBatch.from_samples(EmgPipeline().process_batch(raw).to_samples())
    assert copied.tick_raw.tolist() == raw.tick_raw.tolist()
    owner = EmgWaveformShmWriter.create(32)
    reader = EmgWaveformShmReader(owner.spec)
    try:
        assert owner.publish(copied)
        assert reader.read()[0][0].tick_raw.tolist() == raw.tick_raw.tolist()
    finally:
        reader.close()
        owner.close()


def test_gap_only_backfill_anchors_and_array_ownership() -> None:
    engine = EmgReorderBuffer(config(0.15))
    r0 = feed(engine, [0], 1_000_000_000, adc_value=33000)
    assert all_slots(r0.batches) == [0]  # 0 ms passthrough!
    r1 = feed(engine, [2], 1_002_000_000, adc_value=33200, packet_seq=2)
    assert r1.batches == []  # Waiting for missing slot 1
    r2 = feed(engine, [1], 1_010_000_000, adc_value=33100, packet_seq=1)
    assert all_slots(r2.batches) == [1, 2]
    np.testing.assert_array_equal(r2.batches[0].anchor_eligible, [False, True])
    np.testing.assert_array_equal(r2.batches[0].t_host_mono_ns, [1_010_000_000, 1_002_000_000])
    assert engine.diagnostics.backfilled_samples_count == 1
    assert engine.pending_samples == 0


def test_window_expiry_classifies_duplicate_and_unseen_late() -> None:
    engine = EmgReorderBuffer(config(0.1))
    assert all_slots(feed(engine, [0], 1_000_000_000).batches) == [0]
    assert feed(engine, [2], 1_002_000_000, packet_seq=2).batches == []
    # Packet arrives at 1.200s (> 1.102s deadline): gap [1, 2) settles first, then 0=dup, 1=late!
    result = feed(engine, [0, 1], 1_200_000_000, packet_seq=3)
    assert all_slots(result.batches) == [2]
    assert result.accepted_unique_count == 0
    assert engine.diagnostics.duplicate_skipped_count == 1
    assert engine.diagnostics.late_dropped_count == 1
    assert not engine.flush_all()


def test_zero_delay_dedup_keeps_first_and_drops_unseen_regression() -> None:
    engine = EmgReorderBuffer(config(0.0))
    out = []
    for i, s in enumerate([0, 2, 1, 0, 3]):
        out += feed(engine, [s], 1_000_000_000 + i * 1_000_000, packet_seq=i).batches
    assert all_slots(out) == [0, 2, 3]
    assert engine.diagnostics.duplicate_skipped_count == 1
    assert engine.diagnostics.late_dropped_count == 1
    assert engine.pending_samples == 0


def test_epoch_flush_frontier_anchor_and_old_epoch_rejection() -> None:
    engine = EmgReorderBuffer(config(0.15))
    out0 = feed(engine, [0], 1_000_000_000).batches
    feed(engine, [2], 1_010_000_000, packet_seq=2)
    # Epoch 1 starts -> flushes old epoch buffered slot 2, starts new stream_id=2 cleanly
    res1 = feed(engine, [0, 1], 6_000_000_000, epoch=1, stream_id=2, packet_seq=0)
    assert all_slots(out0) == [0]
    assert [s for b in res1.batches for s in b.slot_nums.tolist()] == [2, 0, 1]
    new_b = res1.batches[-1]
    assert new_b.stream_id == 2
    assert new_b.t_stream_s[0] > out0[-1].t_stream_s[-1]
    # Late packet from old epoch 0 is dropped
    assert feed(engine, [3], 7_000_000_000, epoch=0, stream_id=1).batches == []
    assert engine.diagnostics.late_dropped_count == 1


def test_recent_emitted_history_is_bounded() -> None:
    engine = EmgReorderBuffer(config(0.0, 2000))
    for second in range(4):
        slots = list(range(second * 2000, (second + 1) * 2000))
        feed(engine, slots, 1_000_000_000 + second * 1_000_000_000, rate=2000)
    assert len(engine._recent_emitted) == engine.history_capacity
    assert len(engine._recent_order) == engine.history_capacity
    assert engine.pending_samples == 0


def test_mock_v5_out_of_order_burst_and_late_drop() -> None:
    source = MockEmgSource(
        sample_rate_hz=1000,
        realtime_pacing=False,
        clock_fn=lambda: 1_000_000_000,
        segments_per_packet=6,
    )
    source.connect()
    source.start_stream()
    engine = EmgReorderBuffer(config(0.15, 1000))

    def read() -> list[EmgBatch]:
        raw = source.read_batch()
        if raw is not None:
            return engine.push(raw, int(raw.t_host_mono_ns[-1])).batches
        return []

    out = read()
    source.inject_out_of_order_burst(packets=3)
    for _ in range(15):
        out += read()
    assert engine.diagnostics.backfilled_samples_count >= 18

    # Delay one packet by 0.30s (> 0.15s window) -> dropped as late!
    source.inject_delayed_packet(delay_seconds=0.30)
    for _ in range(60):
        out += read()
    out += engine.flush_all()
    assert engine.diagnostics.late_dropped_count == 6
    assert np.all(np.diff(np.concatenate([b.t_stream_s for b in out])) > 0)
    source.disconnect()


def test_2000hz_double_duplicate_is_fast_and_bounded() -> None:
    engine = EmgReorderBuffer(config(0.15, 2000))
    count = 0
    seconds = 5
    elapsed = 0.0
    for n in range(seconds * 200):
        slots = list(range(n * 10, (n + 1) * 10))
        raw = batch(slots + slots, 1_000_000_000 + n * 5_000_000, rate=2000, packet_seq=n)
        start = time.perf_counter()
        result = engine.push(raw, int(raw.t_host_mono_ns[-1]))
        elapsed += time.perf_counter() - start
        count += sum(b.sample_count for b in result.batches)
    count += sum(b.sample_count for b in engine.flush_all())
    assert count == seconds * 2000
    assert engine.diagnostics.duplicate_skipped_count == seconds * 2000
    assert engine.diagnostics.backfilled_samples_count == 0
    assert elapsed < seconds * 0.4
    assert engine.pending_samples == 0
