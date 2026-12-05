"""Wire fidelity and bounded event-time ordering, without BLE hardware."""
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
from emg_client.emg.contracts import EmgBatch
from emg_client.emg.mock_source import MockEmgSource
from emg_client.emg.parser import EmgPacketParser, encode_fad3_packet
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.reorder import EmgReorderBuffer
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter


def config(window=1.0, rate=1000, unit="us"):
    return EmgConfig(sample_rate_hz=rate, tick_unit=unit, reorder_window_seconds=window,
                     enable_bandpass=False, resampler={"enabled": False})


def batch(ticks, host=1_000_000_000, epoch=0, unit="us", values=None):
    tps = 1_000_000 if unit == "us" else 1000
    ticks = np.array(ticks, dtype=np.uint64)
    n = len(ticks)
    hosts = np.full(n, host, dtype=np.int64) if np.isscalar(host) else np.array(host)
    return EmgBatch("mock", "mock:reorder", 999, hosts, ticks.astype(float) / tps,
                    np.full((n, 16), 7.0) if values is None else np.asarray(values),
                    tick_raw=ticks, tick_unit=unit, clock_epoch_id=epoch)


def all_ticks(batches):
    return [int(tick) for b in batches for tick in b.tick_raw]


def feed(engine, ticks, host=1_000_000_000, **kw):
    return engine.push(batch(ticks, host, **kw), host)


@pytest.mark.parametrize("value", [-0.1, 5.1, True, False, float("nan"), float("inf"), "1", None])
def test_config_rejects_bad_reorder_window(value):
    with pytest.raises(ConfigValidationError, match="reorder_window_seconds"):
        config(value).validate()


@pytest.mark.parametrize("value", [0.0, 0.1, 1.0, 5.0, 0.12345])
def test_config_legacy_roundtrip_and_session_lock(value):
    old = AppConfig().to_dict()
    old["emg"].pop("reorder_window_seconds")
    assert AppConfig.from_dict(old).emg.reorder_window_seconds == 1.0
    before = config()
    after = replace(before, reorder_window_seconds=value)
    after.validate()
    assert changed_locked_session_emg_fields(before, after) == (
        () if value == 1.0 else ("reorder_window_seconds",))


@pytest.mark.parametrize("rate", [50, 100, 300, 500, 750, 1000, 2000, 4000])
@pytest.mark.parametrize("unit", ["us", "ms"])
@pytest.mark.parametrize("window", [0.0, 1.0])
def test_mode_matrix(rate, unit, window):
    cfg = config(window, rate, unit)
    supported = unit == "us" or rate <= 1000
    assert cfg.reorder_dedup_supported == supported
    expected = ("active" if window else "zero_delay_dedup") if supported else (
        "bypassed_coarse_ms_high_rate")
    assert cfg.reorder_mode == EmgReorderBuffer(cfg).mode == expected


def test_wire_fast_path_keeps_overlap_regressions_and_unsigned_ticks(monkeypatch):
    parser = EmgPacketParser(source_kind="mock", device_id="mock:wire", tick_unit="us")
    def forbidden(*args, **kwargs):
        pytest.fail("legal overlapping packets must not fall back to scalar decoding")
    monkeypatch.setattr(parser, "_parse_segments", forbidden)
    ticks = [1000, 2000, 1000, 1500, 2**63 + 1, 2**64 - 1]
    wire = encode_fad3_packet([(t, [32868] * 16) for t in ticks])
    decoded = parser.parse_packet_to_batch(wire, 1000)
    assert decoded.tick_raw.tolist() == ticks
    grouped = parser.parse_packets_to_batch([(1000, wire), (1000, wire)])
    assert grouped.tick_raw.tolist() == ticks * 2
    np.testing.assert_allclose(decoded.raw_uv, 19.5)
    assert parser.diagnostics.malformed_packets == parser.diagnostics.regression_tick_count == 0
    assert parser.diagnostics.tick_jump_count == parser.diagnostics.duplicate_tick_count == 0


@pytest.mark.parametrize("wire", [b"", b"\xff", b"\x02", b"\x02\x00",
    encode_fad3_packet([(1000, 8, [32768] * 8)]),
    encode_fad3_packet([(0, [32768] * 16)])])
def test_wire_rejects_only_real_damage(wire):
    parser = EmgPacketParser()
    assert parser.parse_packet_to_batch(wire) is None
    assert parser.diagnostics.malformed_packets == 1


def test_anchor_mask_validation_and_roundtrip():
    raw = batch([1000, 2000])
    with pytest.raises(ValueError, match="boolean mask"):
        replace(raw, anchor_eligible=np.array([1, 0]))
    with pytest.raises(ValueError, match="boolean mask"):
        replace(raw, anchor_eligible=np.array([True]))
    raw.anchor_eligible = np.array([True, False])
    raw.seq_start = 0
    first = EmgBatch.from_samples(EmgPipeline().process_batch(raw).to_samples())
    np.testing.assert_array_equal(first.anchor_eligible, [True, False])
    second = batch([3000])
    second.seq_start = 2
    mb = EmgMicroBatcher(1)
    mb.push(first, now=0, sample_rate_hz=1000)
    mb.push(second, now=0, sample_rate_hz=1000)
    np.testing.assert_array_equal(mb.flush().anchor_eligible, [True, False, True])


def test_unsigned_tick_survives_samples_pipeline_and_shm():
    raw = batch([2**63 + 1, 2**64 - 1])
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


def test_put_if_absent_backfill_anchors_and_array_ownership():
    engine = EmgReorderBuffer(config())
    assert feed(engine, [1_000_000, 1_002_000]).accepted_unique_count == 2
    changed = batch([1_000_000, 1_001_000, 1_002_000], 1_010_000_000,
                    values=np.full((3, 16), 88.0))
    assert engine.push(changed, 1_010_000_000).accepted_unique_count == 1
    out = engine.flush_all()
    assert all_ticks(out) == [1_000_000, 1_001_000, 1_002_000]
    np.testing.assert_array_equal(out[0].raw_uv[:, 0], [7, 88, 7])
    np.testing.assert_array_equal(out[0].anchor_eligible, [True, False, True])
    np.testing.assert_array_equal(out[0].t_host_mono_ns, [1e9, 1.01e9, 1e9])
    assert out[0].seq_start == 0
    saved = out[0].raw_uv.copy()
    for i in range(5):
        feed(engine, range(2_000_000 + i * 100_000, 2_100_000 + i * 100_000, 100),
             2_000_000_000 + i * 100_000_000)
        engine.flush_all()
    np.testing.assert_array_equal(out[0].raw_uv, saved)
    assert engine.diagnostics.duplicate_skipped_count == 2
    assert engine.diagnostics.backfilled_samples_count == 1
    assert engine.diagnostics.max_backfill_lateness_ms == 1


def test_window_expiry_classifies_duplicate_and_unseen_late_without_idle_poll():
    engine = EmgReorderBuffer(config(0.1))
    feed(engine, [1_000_000, 1_002_000])
    result = feed(engine, [1_000_000, 1_001_000], 1_200_000_000)
    assert all_ticks(result.batches) == [1_000_000, 1_002_000]
    assert result.accepted_unique_count == 0
    assert engine.diagnostics.duplicate_skipped_count == 1
    assert engine.diagnostics.late_dropped_count == 1
    assert not engine.flush_all()


def test_queued_arrivals_use_arrival_time_not_late_dequeue_time():
    engine = EmgReorderBuffer(config(0.1))
    raw = batch([1_000_000, 1_002_000, 1_001_000], [1e9, 1e9, 1.01e9])
    out = engine.push(raw, 2_000_000_000)
    assert all_ticks(out.batches) == [1_000_000, 1_001_000, 1_002_000]
    assert engine.diagnostics.backfilled_samples_count == 1


def test_zero_delay_dedup_keeps_first_and_drops_unseen_regression():
    engine = EmgReorderBuffer(config(0))
    out = feed(engine, [1000, 3000, 2000, 1000, 4000])
    assert all_ticks(out.batches) == [1000, 3000, 4000]
    assert out.accepted_unique_count == 3
    assert engine.diagnostics.duplicate_skipped_count == 1
    assert engine.diagnostics.late_dropped_count == 1
    assert engine.pending_samples == 0


@pytest.mark.parametrize("rate", [2000, 4000])
def test_coarse_ms_high_rate_preserves_all_equal_time_rows(rate):
    engine = EmgReorderBuffer(config(1, rate, "ms"))
    ticks = [1000] * (rate // 1000) + [1001] * (rate // 1000)
    out = feed(engine, ticks, unit="ms")
    assert all_ticks(out.batches) == ticks
    assert engine.diagnostics.duplicate_skipped_count == 0
    assert engine.pending_samples == 0
    assert engine.diagnostics_snapshot()["limited_reason"]


def test_floor_filters_only_initial_epoch_and_seeds_wrap():
    mod = 2**32
    engine = EmgReorderBuffer(config(0), session_start_tick_floor=mod - 1000)
    out = feed(engine, [mod - 2000, mod - 1000, 500, mod - 1500, 1000])
    assert all_ticks(out.batches) == [500, 1000]
    assert engine.diagnostics.pre_session_filtered_count == 3
    assert engine.max_seen_tick == mod + 1000
    assert all_ticks(feed(engine, [100], 2_000_000_000, epoch=1).batches) == [100]


def test_wrap32_late_high_region_and_repeat_are_unwrapped_once():
    mod = 2**32
    engine = EmgReorderBuffer(config())
    feed(engine, [mod - 2000, 500])
    feed(engine, [mod - 1000, 1000, 500], 1_003_000_000)
    out = engine.flush_all()
    assert all_ticks(out) == [mod - 2000, mod - 1000, 500, 1000]
    np.testing.assert_allclose(np.diff(out[0].t_device_s), [0.001, 0.0015, 0.0005])
    assert engine.diagnostics.wrap32_rollover_count == 1
    assert engine.diagnostics.backfilled_samples_count == 1
    assert engine.diagnostics.duplicate_skipped_count == 1


def test_uint64_high_ticks_have_exact_keys_watermarks_and_relative_stream():
    first = 2**63 + 7
    engine = EmgReorderBuffer(config(0.001, 4000))
    feed(engine, [first, first + 500, first + 250])
    assert engine.pop_due(1_000_499_999) == []
    out = engine.pop_due(1_001_000_000) + engine.flush_all()
    assert all_ticks(out) == [first, first + 250, first + 500]
    stream = np.concatenate([b.t_stream_s for b in out])
    np.testing.assert_allclose(np.diff(stream), [0.00025, 0.00025])
    assert engine.diagnostics.wrap32_rollover_count == 0


def test_bad_future_tick_cannot_move_frontier_even_with_same_packet_host():
    engine = EmgReorderBuffer(config())
    feed(engine, [1_000_000, 3_601_000_000, 1_001_000])
    assert engine.max_seen_tick == 1_001_000
    assert engine.diagnostics.future_outlier_dropped_count == 1
    # Three-second genuine silence is allowed because both clocks advanced.
    out = feed(engine, [4_001_000], 4_000_000_000).batches + engine.flush_all()
    assert all_ticks(out) == [1_000_000, 1_001_000, 4_001_000]
    assert engine.diagnostics.future_outlier_dropped_count == 1


def test_duplicate_storm_does_not_postpone_idle_drain():
    engine = EmgReorderBuffer(config(0.1))
    feed(engine, [1_000_000])
    for host in [1_020_000_000, 1_050_000_000, 1_099_999_999]:
        assert not feed(engine, [1_000_000], host).batches
    assert all_ticks(engine.pop_due(1_100_000_000)) == [1_000_000]
    assert engine.pending_samples == 0


def test_epoch_flush_frontier_anchor_and_old_epoch_rejection():
    engine = EmgReorderBuffer(config())
    feed(engine, [10_000_000, 10_002_000])
    feed(engine, [10_001_000], 1_500_000_000)
    old = feed(engine, [2000, 1000], 6_000_000_000, epoch=1).batches
    new = engine.flush_all()
    assert all_ticks(old) == [10_000_000, 10_001_000, 10_002_000]
    assert all_ticks(new) == [1000, 2000]
    assert new[0].seq_start == 3
    assert new[0].t_stream_s[1] == pytest.approx(15.002)
    assert new[0].t_stream_s[0] > old[-1].t_stream_s[-1]
    assert engine.diagnostics.clock_epochs[1]["first_host_mono_ns"] == 6_000_000_000
    assert not feed(engine, [10_003_000], 7_000_000_000, epoch=0).batches
    assert engine.diagnostics.late_dropped_count == 1


def test_capacity_evicts_oldest_including_incoming_backfill_and_stays_bounded():
    engine = EmgReorderBuffer(config(5, 50))
    cap = engine.capacity
    feed(engine, range(10_000, 10_000 + cap))
    assert engine.pending_samples == cap
    out = feed(engine, [9999]).batches
    assert all_ticks(out) == [9999]
    out += feed(engine, [10_000 + cap]).batches
    assert all_ticks(out) == [9999, 10_000]
    out += engine.flush_all()
    assert all_ticks(out) == list(range(9999, 10_000 + cap + 1))
    assert engine.diagnostics.buffer_overflow_evicted_count == 2
    assert engine.diagnostics.peak_occupancy_samples == cap
    assert len(engine._free_slots) == cap
    assert not engine._heap and not engine._active_slots


def test_recent_emitted_history_is_bounded():
    engine = EmgReorderBuffer(config(0, 4000))
    for second in range(4):
        ticks = range(1_000_000 + second * 1_000_000, 2_000_000 + second * 1_000_000, 250)
        feed(engine, ticks, 1_000_000_000 + second * 1_000_000_000)
    assert len(engine._recent_emitted) == engine.history_capacity
    assert len(engine._recent_order) == engine.history_capacity
    assert engine.pending_samples == 0


@pytest.mark.parametrize("rate,unit", [(50, "us"), (750, "us"), (4000, "us"), (1000, "ms")])
def test_mock_overlap_and_delayed_packets_byte_roundtrip(rate, unit):
    source = MockEmgSource(sample_rate_hz=rate, tick_unit=unit, realtime_pacing=False,
                           clock_fn=lambda: 1_000_000_000, segments_per_packet=2)
    engine = EmgReorderBuffer(config(1, rate, unit))
    source.connect()
    source.start_stream()
    outputs = []
    def read():
        raw = source.read_batch()
        if raw is not None:
            outputs.extend(engine.push(raw, int(raw.t_host_mono_ns[-1])).batches)
        return raw
    initial = read()
    wire = source.last_encoded_packet
    source.inject_packet_overlap(segments=1)
    overlap = read()
    assert overlap.tick_raw[0] == initial.tick_raw[-1]
    assert source.last_encoded_packet[1:43] == wire[-42:]
    source.inject_delayed_packet(delay_seconds=0.2)
    assert read() is None
    for _ in range(math_ceil_packets(rate, 0.3)):
        read()
    outputs += engine.flush_all()
    assert engine.diagnostics.duplicate_skipped_count == 1
    assert engine.diagnostics.backfilled_samples_count == 2
    assert engine.diagnostics.late_dropped_count == 0
    assert all(np.diff(np.concatenate([b.t_stream_s for b in outputs])) > 0)
    source.disconnect()


def math_ceil_packets(rate, seconds):
    return int(np.ceil(rate * seconds / 2)) + 2


def test_mock_out_of_order_late_and_future_faults():
    source = MockEmgSource(sample_rate_hz=1000, tick_unit="us", realtime_pacing=False,
                           clock_fn=lambda: 1_000_000_000, segments_per_packet=10)
    source.connect()
    source.start_stream()
    engine = EmgReorderBuffer(config(0.1))
    def read():
        raw = source.read_batch()
        if raw is not None:
            return engine.push(raw, int(raw.t_host_mono_ns[-1])).batches
        return []
    out = read()
    source.inject_out_of_order_burst(packets=3)
    for _ in range(12):
        out += read()
    assert engine.diagnostics.backfilled_samples_count >= 30
    source.inject_delayed_packet(delay_seconds=0.3)
    for _ in range(40):
        out += read()
    assert engine.diagnostics.late_dropped_count == 10
    source.inject_future_tick_outlier()
    out += read()
    out += engine.flush_all()
    assert engine.diagnostics.future_outlier_dropped_count == 1
    assert engine.diagnostics.buffer_overflow_evicted_count == 0
    assert np.all(np.diff(np.concatenate([b.t_stream_s for b in out])) > 0)
    source.disconnect()


def test_4000_hz_double_overlap_is_well_below_realtime_and_bounded():
    engine = EmgReorderBuffer(config(1, 4000))
    count = 0
    seconds = 5
    elapsed = 0.0
    for n in range(seconds * 400):
        ticks = list(range(1_000_000 + n * 2500, 1_000_000 + (n+1) * 2500, 250))
        raw = batch(ticks * 2, 1_000_000_000 + n * 2_500_000)
        start = time.perf_counter()
        result = engine.push(raw, int(raw.t_host_mono_ns[-1]))
        elapsed += time.perf_counter() - start
        count += sum(b.sample_count for b in result.batches)
    count += sum(b.sample_count for b in engine.flush_all())
    assert count == seconds * 4000
    assert engine.diagnostics.duplicate_skipped_count == seconds * 4000
    assert engine.diagnostics.backfilled_samples_count == 0
    assert engine.diagnostics.buffer_overflow_evicted_count == 0
    assert elapsed < seconds * 0.4
    assert engine.pending_samples == 0
    assert len(engine._free_slots) == engine.capacity
    print(f"reorder_4000hz_2x: seconds={seconds}, elapsed={elapsed:.6f}, "
          f"ms_per_second={elapsed / seconds * 1000:.3f}, "
          f"capacity={engine.capacity}, peak={engine.diagnostics.peak_occupancy_samples}")


def test_cross_epoch_backfill_cannot_shift_frontier_mapping():
    engine = EmgReorderBuffer(config())
    feed(engine, [10_000_000])
    engine.flush_all()
    feed(engine, [5_000_000], 1_010_000_000, epoch=1)
    feed(engine, [4_500_000], 1_020_000_000, epoch=1)
    result = engine.flush_all()[0]
    assert result.tick_raw.tolist() == [5_000_000]
    assert result.t_stream_s[0] == pytest.approx(10.01)
    assert engine.diagnostics.late_dropped_count == 1
    assert engine.diagnostics.backfilled_samples_count == 0


def test_session_floor_existing_wrap_cycles_are_not_new_rollovers():
    engine = EmgReorderBuffer(config(0), session_start_tick_floor=2 * 2**32 + 1_000_000)
    assert all_ticks(feed(engine, [1_001_000]).batches) == [1_001_000]
    assert engine.max_seen_tick == 2 * 2**32 + 1_001_000
    assert engine.diagnostics.wrap32_rollover_count == 0


def test_numpy_boolean_sample_mask_stays_ineligible():
    sample = batch([1000]).to_samples()[0]
    sample.anchor_eligible = np.bool_(False)
    assert EmgBatch.from_samples([sample]).anchor_eligible.tolist() == [False]


def test_reorder_preserves_frontier_anchor_across_late_rows_and_reconnect():
    parser = EmgPacketParser(tick_unit="us")
    engine = EmgReorderBuffer(config(0))
    def parse(tick, host):
        decoded = parser.parse_packet_to_batch(
            encode_fad3_packet([(tick, [32768] * 16)]), host)
        result = engine.push(decoded, host).batches
        return result[0] if result else None
    first = parse(10_000_000, 1_000_000_000)
    parse(1_000_000, 1_001_000_000)
    parser.begin_clock_epoch("reconnect")
    after = parse(1000, 1_002_000_000)
    assert after.t_stream_s[0] == pytest.approx(first.t_stream_s[0] + 0.002)


def test_window_shorter_than_one_wire_packet_does_not_discard_new_frontier():
    engine = EmgReorderBuffer(config(0.001))
    out = feed(engine, range(1_000_000, 1_010_000, 1000)).batches
    out += feed(engine, range(1_010_000, 1_020_000, 1000), 1_010_000_000).batches
    out += engine.flush_all()
    assert all_ticks(out) == list(range(1_000_000, 1_020_000, 1000))
    assert engine.diagnostics.late_dropped_count == 0


def test_queued_batches_drain_arrivals_before_advancing_wall_time():
    engine = EmgReorderBuffer(config(0.1))
    feed(engine, [1_000_000, 1_002_000], 1_000_000_000)
    feed(engine, [1_001_000], 1_010_000_000)
    assert all_ticks(engine.pop_due(2_000_000_000)) == [1_000_000, 1_001_000, 1_002_000]
    assert engine.diagnostics.backfilled_samples_count == 1


def test_random_delays_duplicates_and_fractional_tick_periods_have_no_false_loss():
    rng = np.random.default_rng(113)
    rate = 750
    ticks = 1_000_000 + np.arange(rate * 8, dtype=np.int64) * 1_000_000 // rate
    packets = []
    for start in range(0, len(ticks), 10):
        group = ticks[start:start+10]
        host = 1_000_000_000 + int((group[-1] - ticks[0]) * 1000)
        # All arrivals are within the one-second window, regardless of ordering.
        delayed = host + int(rng.integers(0, 800_000_000))
        packets.append((delayed, group))
        packets.append((delayed + 50_000_000, group))
    engine = EmgReorderBuffer(config(1, rate))
    out = []
    for host, group in sorted(packets, key=lambda p: p[0]):
        out += feed(engine, group, host).batches
    out += engine.flush_all()
    assert all_ticks(out) == ticks.tolist()
    assert engine.diagnostics.late_dropped_count == 0
    assert engine.diagnostics.duplicate_skipped_count == len(ticks)
    assert engine.diagnostics.unique_samples_accepted == len(ticks)
    assert engine.diagnostics.backfilled_samples_count > 0
