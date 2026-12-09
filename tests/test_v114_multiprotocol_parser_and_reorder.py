"""Independent compact-wire fixtures, recovery boundaries and sustained wrap24 audit."""
from __future__ import annotations

import json
import struct
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from emg_client.config.models import EmgConfig
from emg_client.emg.batching import EmgMicroBatcher
from emg_client.emg.contracts import BleConstants as C
from emg_client.emg.contracts import EmgBatch
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.mock_source import MockEmgSource
from emg_client.emg.parser import (
    EmgPacketParser,
    encode_fad3_v3_packet,
    encode_fad3_v4_packet,
)
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.recording import EmgRecordingStream
from emg_client.emg.reorder import EmgReorderBuffer, PacketSeqTracker

ADC = np.arange(112, dtype=np.uint16).reshape(7, 16) * 590
DELTAS = [2000, 4000, 6000, 8000, 10000, 12000]


def packet(version=4, first=1_000_000, seq=0, deltas=DELTAS):
    """Test oracle uses struct, never the production encoder."""
    if version == 2:
        return b'\x02' + b''.join(struct.pack('>QH16H', first + i * 2000, 16, *ADC[i])
                                 for i in range(7))
    prefix = (b'\x03' + struct.pack('>IQ', seq, first) if version == 3 else
              b'\x04' + (first % (1 << 24)).to_bytes(3, 'big'))
    return prefix + struct.pack('>6H112H', *[d & 65535 for d in deltas], *ADC.ravel())


def parser():
    return EmgPacketParser(source_kind='mock', device_id='mock:v114', sample_rate_hz=500)


def config(window=1):
    return EmgConfig(sample_rate_hz=500, tick_unit='us', reorder_window_seconds=window,
                     enable_bandpass=False, resampler={'enabled': False})


def feed(engine, decoder, wire, host):
    batch = decoder.parse_packet_to_batch(wire, host)
    assert batch is not None
    return engine.push(batch, host).batches


def ticks(batches):
    return [int(t) for b in batches for t in b.tick_raw]


@pytest.mark.parametrize('version', [2, 3, 4])
def test_independent_wire_oracle_and_scalar_vectorized_equivalence(version, monkeypatch):
    wires = [(1_000_000_000 + i * 14_000_000, packet(version, 1_000_000 + i * 14000, i))
             for i in range(12)]
    fast, slow = parser(), parser()
    def forbidden(*args, **kwargs):
        pytest.fail('valid homogeneous batch must use vectorized path')
    monkeypatch.setattr(fast, '_parse_segments', forbidden)
    result = fast.parse_packets_to_batch(wires)
    expected = EmgBatch.from_samples([sample for host, wire in wires
                                     for sample in slow.parse_packet(wire, host)])
    for name in ('tick_raw', 'raw_uv', 't_host_mono_ns', 't_stream_s', 'packet_seq'):
        np.testing.assert_array_equal(getattr(result, name), getattr(expected, name))
    assert result.wire_protocol == f'fad3_v{version}_0x0{version}'
    assert result.tick_unit == ('ms' if version == 2 else 'us')
    # Capture time is the only nondeterministic snapshot value.
    a = asdict(fast.diagnostics.to_quality_metrics(source_kind='mock', device_id='mock:v114'))
    b = asdict(slow.diagnostics.to_quality_metrics(source_kind='mock', device_id='mock:v114'))
    a.pop('captured_mono_ns')
    b.pop('captured_mono_ns')
    assert a == b


def test_compact_encoders_match_reference_and_each_other():
    assert encode_fad3_v3_packet(42, 16_770_000, DELTAS, ADC) == packet(3, 16_770_000, 42)
    assert encode_fad3_v4_packet(16_770_000, DELTAS, ADC) == packet(4, 16_770_000)
    a = parser().parse_packet_to_batch(packet(3, 16_770_000, 42), 10)
    b = parser().parse_packet_to_batch(packet(4, 16_770_000), 10)
    np.testing.assert_array_equal(a.raw_uv, b.raw_uv)
    np.testing.assert_array_equal(a.tick_raw - a.tick_raw[0], b.tick_raw - b.tick_raw[0])
    assert b.tick_raw[-1] > 1 << 24  # Wide intra-packet offsets survive the parser.
    for encode in (lambda d: encode_fad3_v3_packet(1, 1, d, ADC),
                   lambda d: encode_fad3_v4_packet(0, d, ADC)):
        with pytest.raises(ValueError, match='deltas'):
            encode([20000, 40000, 60000, 80000, 100000, 120000])


@pytest.mark.parametrize('version', [3, 4])
@pytest.mark.parametrize('damage,counter', [
    ('short', 'truncated_segment_count'), ('long', 'truncated_segment_count'),
    ('header', 'invalid_header_count'), ('zero_delta', 'invalid_delta_count'),
    ('equal_delta', 'invalid_delta_count'), ('reverse', 'invalid_delta_count'),
    ('overflow50hz', 'invalid_delta_count'),
])
def test_bad_frame_dropped_whole_and_next_frame_recovers(version, damage, counter):
    wire = packet(version)
    if damage == 'short':
        wire = wire[:-1]
    elif damage == 'long':
        wire += b'\0'
    elif damage == 'header':
        wire = b'\xff' + wire[1:]
    else:
        ds = {'zero_delta': [0, 4000, 6000, 8000, 10000, 12000],
              'equal_delta': [2000, 2000, 6000, 8000, 10000, 12000],
              'reverse': list(reversed(DELTAS)),
              'overflow50hz': [20000, 40000, 60000, 80000, 100000, 120000]}[damage]
        wire = packet(version, deltas=ds)
    decoder = parser()
    batch = decoder.parse_packets_to_batch(
        [(10, wire), (20, packet(version)), (30, packet(version))])
    assert batch.sample_count == 14
    assert decoder.diagnostics.malformed_packets == 1
    assert getattr(decoder.diagnostics, counter) == 1
    assert decoder.diagnostics.valid_packets == 2


def test_zero_and_uint64_addition_overflow():
    for version in [2, 3]:
        decoder = parser()
        batch = decoder.parse_packet_to_batch(packet(version, 0))
        if version == 2:
            assert batch.sample_count == 6
        else:
            assert batch is None
        assert decoder.diagnostics.non_positive_tick_count == 1
    assert parser().parse_packet_to_batch(packet(4, 0)).tick_raw[0] == 0
    decoder = parser()
    assert decoder.parse_packet_to_batch(packet(3, (1 << 64) - 100)) is None
    assert decoder.diagnostics.invalid_delta_count == 1


@pytest.mark.parametrize('version', [2, 3, 4])
def test_epoch_protocol_lock_and_restore_configured_unit(version):
    decoder = parser()
    assert decoder.parse_packet_to_batch(packet(version)) is not None
    for other in [v for v in [2, 3, 4] if v != version]:
        assert decoder.parse_packet_to_batch(packet(other)) is None
    assert decoder.diagnostics.protocol_mismatch_count == 2
    assert decoder.parse_packet_to_batch(packet(version)) is not None
    decoder.begin_clock_epoch('reconnect')
    assert decoder.parse_packet_to_batch(packet(2)).tick_unit == 'ms'
    assert decoder.clock_epoch_id == 1
    decoder.reset()
    assert decoder.diagnostics.active_wire_protocol is None
    assert decoder.diagnostics.protocol_mismatch_count == 0
    assert decoder.parse_packet_to_batch(packet(4)).tick_unit == 'us'


def test_sample_and_microbatch_metadata_roundtrip_and_validation():
    decoder = parser()
    batches = [decoder.parse_packet_to_batch(packet(3, 1000000 + i * 14000, i), i)
               for i in range(2)]
    joined = EmgMicroBatcher.concatenate(batches)
    restored = EmgBatch.from_samples(joined.to_samples())
    np.testing.assert_array_equal(restored.packet_seq, [0] * 7 + [1] * 7)
    assert restored.wire_protocol == C.WIRE_PROTOCOL_V3
    for seq in (np.array([0], dtype=np.uint32), np.zeros(14, dtype=np.int64)):
        with pytest.raises(ValueError, match='packet_seq'):
            replace(joined, packet_seq=seq)
    with pytest.raises(ValueError, match='wire_protocol'):
        replace(joined, wire_protocol='unknown')
    different = replace(batches[1], wire_protocol=None, packet_seq=None)
    assert not EmgMicroBatcher._compatible(batches[0], different)
    with pytest.raises(ValueError, match='incompatible'):
        EmgMicroBatcher.concatenate([batches[0], different])


def test_wrap24_example_intra_packet_late_old_packet_and_retransmission():
    engine, decoder = EmgReorderBuffer(config()), parser()
    out = feed(engine, decoder, packet(4, 16_756_000), 1_000_000_000)
    out += feed(engine, decoder, packet(4, 6784), 1_028_000_000)
    frontier = engine.max_seen_tick
    out += feed(engine, decoder, packet(4, 16_770_000), 1_040_000_000)
    out += feed(engine, decoder, packet(4, 16_770_000), 1_050_000_000)
    assert engine.max_seen_tick == frontier == 16_796_000
    out += engine.flush_all()
    assert ticks(out) == list(range(16_756_000, 16_798_000, 2000))
    assert engine.diagnostics.wrap24_rollover_count == 1
    assert engine.diagnostics.backfilled_samples_count == 7
    assert engine.diagnostics.duplicate_skipped_count == 7
    assert out[0].tick_raw.dtype == np.uint64
    assert out[0].anchor_eligible.tolist() == [True] * 7 + [False] * 7 + [True] * 7


@pytest.mark.parametrize('gap_ns,breaks', [(7_999_999_999, 0), (8_000_000_000, 1),
                                          (8_000_000_001, 1), (40_000_000_000, 1)])
def test_silence_threshold_and_effective_epoch_does_not_reject_next_source_packet(gap_ns, breaks):
    engine, decoder = EmgReorderBuffer(config()), parser()
    first = 16_770_000
    out = feed(engine, decoder, packet(4, first), 1_000_000_000)
    next_tick = first + gap_ns // 1000
    out += feed(engine, decoder, packet(4, next_tick), 1_000_000_000 + gap_ns)
    out += feed(engine, decoder, packet(4, next_tick + 14000), 1_014_000_000 + gap_ns)
    decoder.begin_clock_epoch('reconnect')
    out += feed(engine, decoder, packet(4, 0), 2_014_000_000 + gap_ns)
    out += engine.flush_all()
    assert sum(b.sample_count for b in out) == 28
    assert np.all(np.diff(np.concatenate([b.t_stream_s for b in out])) > 0)
    assert engine.diagnostics.wrap24_silence_epoch_breaks == breaks
    epochs = engine.diagnostics.clock_epochs
    assert len(epochs) == 2 + breaks
    if breaks:
        assert epochs[1]['reason'] == 'wrap24_long_silence_break'
        assert epochs[1]['source_epoch_id'] == epochs[0]['source_epoch_id'] == 0
    assert epochs[-1]['source_epoch_id'] == 1


def test_grouped_packets_split_silence_at_original_arrival_and_recover_zero():
    decoder, engine = parser(), EmgReorderBuffer(config())
    batch = decoder.parse_packets_to_batch([(1_000_000_000, packet(4, 0)),
                                           (9_000_000_000, packet(4, 0)),
                                           (9_014_000_000, packet(4, 14000))])
    out = engine.push(batch, 9_014_000_000).batches + engine.flush_all()
    assert sum(b.sample_count for b in out) == 21
    assert engine.diagnostics.wrap24_silence_epoch_breaks == 1
    assert len({b.clock_epoch_id for b in out}) == 2
    assert engine.diagnostics.late_dropped_count == 0


@pytest.mark.parametrize('version', [3, 4])
@pytest.mark.parametrize('window', [0., 1.])
def test_missing_packet_and_ordered_gap_audit(version, window):
    cfg = config(window)
    engine, decoder = EmgReorderBuffer(cfg), parser()
    pipeline = EmgPipeline(EmgPipelineConfig.from_emg_config(cfg), segmented=True)
    recorder = EmgRecordingStream(cfg, 500, pipeline)
    out = []
    for index in [0, 2, 3]:
        out += feed(engine, decoder, packet(version, 1000000 + index * 14000, index),
                    1000000000 + index * 14000000)
    if window:
        assert engine.diagnostics_snapshot()['confirmed_missing_packets'] == (
            0 if version == 3 else None)
    out += engine.flush_all()
    for batch in out:
        recorder.push(batch)
        if version == 3:
            assert batch.packet_seq is not None
    audit = engine.diagnostics_snapshot()
    assert audit['packet_seq_supported'] == (version == 3)
    assert audit['confirmed_missing_packets'] == (1 if version == 3 else None)
    assert recorder.gap_metrics['estimated_missing_samples'] == 7
    assert recorder.gap_metrics['tick_jump_count'] == 1


@pytest.mark.parametrize('window,recovered,missing', [(1., 1, 0), (0., 0, 1)])
@pytest.mark.parametrize('start_seq', [0, 1, (1 << 32) - 2])
def test_packet_sequence_wrap_recovery_duplicates_and_closed_window(window, recovered, missing,
                                                                  start_seq):
    engine, decoder = EmgReorderBuffer(config(window)), parser()
    out = []
    for arrival, index in enumerate([0, 2, 1, 2, 3]):
        out += feed(engine, decoder, packet(3, 1_000_000 + index * 14000,
                                            (start_seq + index) % (1 << 32)),
                    1_000_000_000 + arrival * 14000000)
    out += engine.flush_all()
    audit = engine.packet_seq_quality()
    assert audit['confirmed_missing_packets'] == missing
    assert audit['recovered_out_of_order_packets'] == recovered
    assert audit['duplicate_packets_count'] == 1
    assert sum(b.sample_count for b in out) == (28 if window else 21)
    assert audit['first_packet_seq'] == start_seq
    assert audit['last_packet_seq'] == (start_seq + 3) % (1 << 32)


def test_packet_gap_settles_on_successor_watermark_not_arrival():
    tracker = PacketSeqTracker()
    tracker.observe(100, 1000)
    tracker.observe(102, 29000)
    tracker.settle(28999)
    assert tracker.confirmed_missing_packets == 0
    tracker.settle(29000)
    assert tracker.confirmed_missing_packets == 1
    tracker.observe(101, 15000)
    tracker.settle(flush=True)
    assert tracker.confirmed_missing_packets == 1
    assert tracker.recovered_out_of_order_packets == 0


@pytest.mark.parametrize('version', [3, 4])
def test_mock_new_protocols_and_faults(version):
    source = MockEmgSource(sample_rate_hz=500, wire_protocol=f'fad3_v{version}_0x0{version}',
                           start_tick_us=16_770_000, start_packet_seq=(1 << 32) - 1,
                           realtime_pacing=False, clock_fn=lambda: 1_000_000_000)
    source.connect()
    source.start_stream()
    first = source.read_batch()
    assert first.sample_count == 7 and first.tick_unit == 'us'
    assert len(source.last_encoded_packet) == (249 if version == 3 else 240)
    if version == 3:
        assert first.packet_seq[0] == (1 << 32) - 1
    source.inject_packet_drop()
    assert source.read_batch() is None
    next_batch = source.read_batch()
    if version == 3:
        assert next_batch.packet_seq[0] == 1
        source.inject_packet_seq_jump(skip_packets=2)
        assert source.read_batch().packet_seq[0] == 4
    source.inject_packet_retransmission()
    before = source.last_encoded_packet
    assert source.read_batch() is not None
    assert source.last_encoded_packet == before
    source.inject_invalid_deltas()
    assert source.read_batch() is None
    source.inject_invalid_header()
    assert source.read_batch() is None
    source.inject_truncated_packet()
    assert source.read_batch() is None
    source.inject_mixed_protocol(C.WIRE_PROTOCOL_V2)
    assert source.read_batch() is None
    assert source.diagnostics.protocol_mismatch_count == 1
    assert source.read_batch().sample_count == 7


@pytest.mark.parametrize('version', [3, 4])
def test_mock_low_rate_wraps_uint16_and_is_rejected(version):
    source = MockEmgSource(sample_rate_hz=50, wire_protocol=f'fad3_v{version}_0x0{version}')
    assert source.parser.parse_packet_to_batch(source.build_next_fad3_packet()) is None
    assert source.diagnostics.invalid_delta_count == 1


def test_structured_hex_fixture_contract():
    """Drop firmware-provided objects into this JSON list without changing the assertion code."""
    fixture_path = Path(__file__).parent / 'fixtures/fad3_compact_reference.json'
    fixtures = json.loads(fixture_path.read_text())
    for item in fixtures:
        batch = parser().parse_packet_to_batch(bytes.fromhex(item['hex']), 100)
        assert batch.wire_protocol == item['wire_protocol']
        assert batch.tick_raw.tolist() == item['ticks_us']
        np.testing.assert_array_equal(batch.raw_uv, (np.array(item['adc']) - 32768) * .195)


def test_wrap24_30_minutes_500hz(tmp_path):
    cfg = config()
    engine, decoder = EmgReorderBuffer(cfg), parser()
    pipeline = EmgPipeline(EmgPipelineConfig.from_emg_config(cfg), segmented=True)
    recorder = EmgRecordingStream(cfg, 500, pipeline)
    # A fixed seven-row wire frame cannot represent exactly 900000 rows.
    # Use the first complete frame after 30 minutes: 900004 rows / 128572 frames.
    packets = (500 * 1800 + 6) // 7
    emitted = 0
    previous_stream = -1.
    started = time.perf_counter()
    peaks = []

    def consume(batches):
        nonlocal emitted, previous_stream
        for batch in batches:
            expected = np.arange(emitted, emitted + batch.sample_count, dtype=np.uint64) * 2000
            np.testing.assert_array_equal(batch.tick_raw, expected)
            assert batch.t_stream_s[0] > previous_stream
            assert np.all(np.diff(batch.t_stream_s) > 0)
            previous_stream = batch.t_stream_s[-1]
            emitted += batch.sample_count
            recorder.push(batch)

    # Group byte decoding without losing per-notification receive timestamps.
    for start in range(0, packets, 64):
        wires = [(1_000_000_000 + (i + 1) * 14000000, packet(4, i * 14000))
                 for i in range(start, min(start + 64, packets))]
        batch = decoder.parse_packets_to_batch(wires)
        consume(engine.push(batch, wires[-1][0]).batches)
        if start % (64 * 100) == 0:
            peaks.append({'packet': start, 'pending': engine.pending_samples,
                          'history': len(engine._recent_order),
                          'slots': len(engine._free_slots) + len(engine._active_slots)})
    consume(engine.flush_all())
    assert emitted == packets * 7 == 900004
    assert recorder.gap_metrics['tick_jump_count'] == 0
    assert recorder.gap_metrics['estimated_missing_samples'] == 0
    assert engine.diagnostics.wrap24_rollover_count == 107
    assert engine.diagnostics.wrap24_silence_epoch_breaks == 0
    assert engine.diagnostics.future_outlier_dropped_count == 0
    assert engine.diagnostics.late_dropped_count == 0
    assert engine.diagnostics.buffer_overflow_evicted_count == 0
    assert engine.diagnostics.peak_occupancy_samples < engine.capacity
    assert all(p['slots'] == engine.capacity and p['history'] <= engine.history_capacity
               for p in peaks)
    evidence = {'packets': packets, 'samples': emitted, 'simulated_seconds': emitted / 500,
                'elapsed_seconds': time.perf_counter() - started, 'memory_samples': peaks,
                'gap_metrics': recorder.gap_metrics, 'reorder': engine.diagnostics_snapshot()}
    (tmp_path / 'wrap24-30min.json').write_text(json.dumps(evidence, indent=2))


def test_legacy_partial_prefix_locks_accepted_stream_and_rejects_mixed_compact():
    decoder = parser()
    batch = decoder.parse_packets_to_batch([(10, packet(2)[:-8]), (20, packet(3)),
                                            (30, packet(2))])
    assert batch.sample_count == 13
    assert batch.wire_protocol == C.WIRE_PROTOCOL_V2
    assert decoder.diagnostics.protocol_mismatch_count == 1


def test_new_protocol_after_source_epoch_reports_packet_seq_not_applicable():
    decoder, engine = parser(), EmgReorderBuffer(config())
    out = feed(engine, decoder, packet(3, seq=5), 1_000_000_000)
    out += feed(engine, decoder, packet(3, first=1028000, seq=7), 1_028_000_000)
    decoder.begin_clock_epoch('reconnect')
    out += feed(engine, decoder, packet(4, 0), 2_000_000_000)
    out += engine.flush_all()
    assert engine.packet_seq_quality()['supported'] is False
    assert engine.packet_seq_quality()['confirmed_missing_packets'] is None
    assert out[-1].packet_seq is None
    assert out[-1].wire_protocol == C.WIRE_PROTOCOL_V4


def test_packet_sequence_storage_is_bounded_even_with_repeated_tick():
    tracker = PacketSeqTracker(history_capacity=32)
    for i in range(1000):
        tracker.observe(i, 1000)
    assert tracker.pending_packets <= 32
    assert tracker.snapshot()['tracking_overflow_count'] == 1
    assert tracker.snapshot()['confirmed_missing_packets'] is None
    assert tracker.snapshot()['tracking_complete'] is False


@pytest.mark.parametrize('version', [3, 4])
def test_mock_delayed_packet_recovers_and_realtime_batch_keeps_metadata(version):
    clock = [1_000_000_000]
    source = MockEmgSource(sample_rate_hz=500, wire_protocol=f'fad3_v{version}_0x0{version}',
                           realtime_pacing=True, clock_fn=lambda: clock[0], sleep_fn=lambda _: None)
    source.connect()
    source.start_stream()
    engine = EmgReorderBuffer(config())
    output = []
    source.inject_delayed_packet(delay_seconds=.06)
    for _ in range(10):
        clock[0] += 14_000_000
        batch = source.read_batch(0)
        if batch is not None:
            output += engine.push(batch, int(batch.t_host_mono_ns[-1])).batches
    clock[0] += 140_000_000
    combined = source.read_batch(0)
    assert combined.sample_count == 70
    assert combined.wire_protocol == source.wire_protocol
    if version == 3:
        assert combined.packet_seq.shape == (70,)
    output += engine.push(combined, int(combined.t_host_mono_ns[-1])).batches
    output += engine.flush_all()
    assert sum(b.sample_count for b in output) == 140
    # The late first packet predates the sequence tracking origin; no loss before origin.
    assert engine.packet_seq_quality()['confirmed_missing_packets'] == (0 if version == 3 else None)
    assert engine.diagnostics.backfilled_samples_count == 7


@pytest.mark.parametrize('version', [3, 4])
def test_endian_constants_control_fast_slow_decode_and_encoder(version, monkeypatch):
    monkeypatch.setattr(C, f'FAD3_V{version}_ENDIAN', '<')
    wire = (encode_fad3_v3_packet(0xAABBCCDD, 0x102030, DELTAS, ADC) if version == 3 else
            encode_fad3_v4_packet(0x102030, DELTAS, ADC))
    fast = parser().parse_packet_to_batch(wire, 10)
    slow = EmgBatch.from_samples(parser().parse_packet(wire, 10))
    assert fast.tick_raw.tolist() == [0x102030] + [0x102030 + d for d in DELTAS]
    np.testing.assert_array_equal(fast.raw_uv, (ADC.astype(float) - 32768) * .195)
    np.testing.assert_array_equal(fast.tick_raw, slow.tick_raw)
    np.testing.assert_array_equal(fast.raw_uv, slow.raw_uv)


def test_mock_long_silence_creates_quality_epoch_break():
    clock = [1_000_000_000]
    source = MockEmgSource(sample_rate_hz=500, wire_protocol=C.WIRE_PROTOCOL_V4,
                           start_tick_us=0, clock_fn=lambda: clock[0], sleep_fn=lambda _: None)
    source.connect()
    source.start_stream()
    cfg = config(0)
    engine = EmgReorderBuffer(cfg)
    recorder = EmgRecordingStream(cfg, 500, EmgPipeline(segmented=True))
    clock[0] += 14_000_000
    first = source.read_batch(0)
    out = engine.push(first, int(first.t_host_mono_ns[-1])).batches
    source.inject_stall(duration_s=8.)
    assert source.read_batch(0) is None
    clock[0] += 8_000_000_000
    assert source.read_batch(0) is None  # Resume reanchors pacing.
    clock[0] += 14_000_000
    second = source.read_batch(0)
    out += engine.push(second, int(second.t_host_mono_ns[-1])).batches
    out += engine.flush_all()
    for b in out:
        recorder.push(b)
    assert engine.diagnostics.wrap24_silence_epoch_breaks == 1
    assert recorder.gap_metrics['estimated_missing_samples'] == 0
    assert recorder.resampler.quality_snapshot()['clock_epoch_breaks'] == 1


def test_encode_absolute_ticks_matches_explicit_offsets():
    times = [16_784_000 + i * 2000 for i in range(7)]
    assert encode_fad3_v3_packet(5, ticks_us=times, raw_adc_7x16=ADC) == packet(3, times[0], 5)
    assert encode_fad3_v4_packet(ticks_us=times, raw_adc_7x16=ADC) == packet(4, times[0])
    with pytest.raises(ValueError):
        encode_fad3_v4_packet(6784, ticks_us=times, raw_adc_7x16=ADC)


def test_packet_sequence_loss_accumulates_across_reconnect_without_cross_epoch_gap():
    decoder, engine = parser(), EmgReorderBuffer(config())
    feed(engine, decoder, packet(3, 1_000_000, 5000), 1_000_000_000)
    feed(engine, decoder, packet(3, 1_028_000, 5002), 1_028_000_000)
    decoder.begin_clock_epoch('reconnect')
    feed(engine, decoder, packet(3, 1, 0), 2_000_000_000)
    feed(engine, decoder, packet(3, 28001, 2), 2_028_000_000)
    engine.flush_all()
    assert engine.packet_seq_quality()['confirmed_missing_packets'] == 2
    assert engine.packet_seq_quality()['first_packet_seq'] == 0
    epoch_quality = engine.diagnostics.clock_epochs[0]['packet_seq_quality']
    assert epoch_quality['confirmed_missing_packets'] == 1


def test_old_source_epoch_after_internal_silence_break_is_rejected():
    decoder, engine = parser(), EmgReorderBuffer(config())
    feed(engine, decoder, packet(4, 0), 1_000_000_000)
    old = decoder.parse_packet_to_batch(packet(4, 14000), 1_014_000_000)
    feed(engine, decoder, packet(4, 0), 9_000_000_000)
    decoder.begin_clock_epoch('reconnect')
    feed(engine, decoder, packet(4, 0), 10_000_000_000)
    before = engine.max_seen_tick
    engine.push(old, 10_010_000_000)
    assert engine.max_seen_tick == before
    assert engine.diagnostics.late_dropped_count == 7
