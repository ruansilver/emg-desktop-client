"""Role isolation, wire parity and numerical invariants for the S027 compute kernel."""
from __future__ import annotations

import importlib
import json
import math
import os
import pickle
import subprocess
import sys
from dataclasses import asdict, replace

import numpy as np
import pytest

from emg_client.emg.contracts import EmgBatch
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.parser import EmgPacketParser, encode_fad3_v5_packet
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.stages import NormalizeStage, RectifyStage


@pytest.mark.parametrize(('module', 'forbidden'), [
    ('__main__', ['numpy', 'scipy', 'cv2', 'sqlite3', 'bleak', 'mediapipe']),
    ('processes.workers', ['numpy', 'scipy', 'cv2', 'sqlite3', 'bleak', 'mediapipe']),
    ('processes.p2_emg', ['cv2', 'sqlite3', 'mediapipe']),
    ('processes.p3_vision', ['scipy', 'sqlite3', 'bleak']),
    ('processes.p4_storage', ['cv2', 'scipy', 'bleak']),
    ('gui.controller', ['cv2', 'scipy', 'bleak']),
])
def test_fresh_interpreter_role_boundaries(module, forbidden):
    env = dict(os.environ, PYTHONPATH=os.path.abspath('src'))
    result = subprocess.run([sys.executable, '-c',
                             f'import emg_client.{module}; import sys,json; '
                             f'print(json.dumps([n for n in {forbidden!r} if n in sys.modules]))'],
                            env=env, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == []


@pytest.mark.parametrize('package', ['emg', 'vision', 'storage', 'platform_adapters', 'processes'])
def test_public_exports_and_pickle_identity(package):
    module = importlib.import_module('emg_client.' + package)
    assert set(module.__all__) <= set(dir(module))
    for name in module.__all__:
        exported = getattr(module, name)
        assert getattr(module, name) is exported
        if isinstance(exported, type):
            assert pickle.loads(pickle.dumps(exported)) is exported
    with pytest.raises(AttributeError):
        _ = module.does_not_exist


def _packet(ticks, *, stream_id=1, packet_seq=0, first_slot=0, flags=0):
    ticks_list = [int(t) for t in ticks]
    adc = np.tile((np.arange(16, dtype=np.uint16) * 4096), (len(ticks_list), 1))
    return encode_fad3_v5_packet(
        stream_id=stream_id,
        packet_seq=packet_seq,
        first_slot=first_slot,
        timestamps_us=ticks_list,
        raw_adc=adc,
        flags=flags,
    )


def _parser(unit='us'):
    return EmgPacketParser(
        source_kind='mock', device_id='mock:parity', sample_rate_hz=2000, tick_unit=unit
    )


def _assert_batch(batch, samples):
    if not samples:
        assert batch is None
        return
    expected = EmgBatch.from_samples(samples)
    for key in ('raw_uv', 't_device_s', 't_host_mono_ns', 'tick_raw', 'tick_ms', 't_stream_s'):
        np.testing.assert_array_equal(getattr(batch, key), getattr(expected, key))
    assert (batch.seq_start, batch.clock_epoch_id) == (expected.seq_start, expected.clock_epoch_id)
    pickle_roundtrip = pickle.loads(pickle.dumps(batch))
    np.testing.assert_array_equal(pickle_roundtrip.raw_uv, expected.raw_uv)


def test_vector_parser_matches_reference_for_epochs_anomalies_and_groups():
    rng = np.random.default_rng(27)
    scalar, vector = _parser(), _parser()
    for epoch in range(3):
        scalar.begin_clock_epoch('test-boundary')
        vector.begin_clock_epoch('test-boundary')
        tick = 1000
        slot = 0
        pseq = 0
        sid = epoch + 1
        for group in range(25):
            packets, samples = [], []
            for i in range(4):
                n = int(rng.integers(1, 15))
                ticks = tick + np.arange(n, dtype=np.int64) * 500
                tick = int(ticks[-1]) + 500
                packet = _packet(ticks, stream_id=sid, packet_seq=pseq, first_slot=slot)
                slot += n
                pseq += 1
                if group % 7 == 0 and i == 2:
                    bad_cases = [
                        b'',
                        b'\x05',
                        b'\x02bad',
                        packet[:-3],
                        bytes([0x05, packet[1] | 0x80]) + packet[2:],
                        bytes([0x05, 0x00]) + packet[2:],
                    ]
                    packet = bad_cases[(group // 7) % len(bad_cases)]
                host = 1_000_000_000 * (epoch + 1) + (group * 4 + i) * 5_000_000
                packets.append((host, packet))
                samples.extend(scalar.parse_packet(packet, host))
            batch = vector.parse_packets_to_batch(packets)
            _assert_batch(batch, samples)
            assert asdict(vector.diagnostics) == asdict(scalar.diagnostics)
            assert vector.next_seq_num == scalar.next_seq_num


def test_notification_host_order_and_owned_arrays():
    for hosts in ([50, 50, 49], [50, 49, 50], [0, 0, 0]):
        a, b = _parser(), _parser()
        packets = [
            (host, bytearray(_packet([1 + i * 500], stream_id=1, packet_seq=i, first_slot=i)))
            for i, host in enumerate(hosts)
        ]
        expected = [sample for host, packet in packets for sample in a.parse_packet(packet, host)]
        actual = b.parse_packets_to_batch(packets)
        for _, packet in packets:
            packet[:] = b'\xff' * len(packet)
        _assert_batch(actual, expected)
        assert asdict(a.diagnostics) == asdict(b.diagnostics)


def _reference_window(values, window, mode):
    # Accurate summation also works where longdouble has only float64 precision.
    result = np.empty_like(values)
    for i in range(len(values)):
        w = values[max(0, i-window+1):i+1].astype(np.longdouble)
        if mode == 'rms':
            result[i] = [
                math.sqrt(math.fsum(float(value) ** 2 for value in channel) / len(w))
                for channel in w.T
            ]
        else:
            centered = w-w[0]
            mean = centered.mean(axis=0)
            std = np.sqrt(np.mean((centered-mean)**2, axis=0))
            result[i] = (centered[-1]-mean)/np.maximum(std, 1e-8)
    return result


@pytest.mark.parametrize('mode', ['rms', 'zscore'])
@pytest.mark.parametrize('offset', [0.0, 1e9])
@pytest.mark.parametrize('block', [1, 10, 277])
def test_rolling_statistics_match_stable_reference(mode, offset, block):
    values = np.random.default_rng(28).normal(0, 30, (2300, 16)) + offset
    if mode == 'rms':
        stage = RectifyStage(mode=mode, rms_window_ms=101)
    else:
        stage = NormalizeStage(mode=mode, zscore_window_ms=101)
    actual = np.concatenate([stage.process_chunk(values[i:i+block])
                             for i in range(0, len(values), block)])
    expected = _reference_window(values, 101, mode)
    # RMS at 1e9 is outside physical ADC range; compare in ulps for that case.
    tolerance = 3e-7 if offset and mode == 'rms' else 1e-10
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)
    stage.reset()
    np.testing.assert_array_equal(stage.process_chunk(np.zeros((4, 16))), np.zeros((4, 16)))


@pytest.mark.parametrize('mode', ['rms', 'zscore'])
def test_rolling_constant_long_stream_and_window_migration(mode):
    cls = RectifyStage if mode == 'rms' else NormalizeStage
    key = 'rms_window_ms' if mode == 'rms' else 'zscore_window_ms'
    stage = cls(mode=mode, **{key: 100})
    constant = np.full((37, 16), 4321.25)
    expected = constant if mode == 'rms' else np.zeros_like(constant)
    for _ in range(5000):
        np.testing.assert_allclose(stage.process_chunk(constant), expected, atol=1e-10, rtol=0)
    values = np.random.default_rng(29).normal(size=(300, 16))
    stage.reset()
    stage.process_chunk(values[:171])
    for window in (35, 200):
        migrated = cls(mode=mode, **{key: window})
        migrated.migrate_state_from(stage)
        keep = min(window-1, 99)
        all_values = np.concatenate([values[171-keep:171], values[171:]])
        expected = _reference_window(all_values, window, mode)[keep:]
        np.testing.assert_allclose(migrated.process_chunk(values[171:]), expected,
                                   atol=1e-10, rtol=0)


@pytest.mark.parametrize('strategy', ['reset', 'preserve_zi', 'warm_start'])
def test_postprocessing_update_reuses_design_and_obeys_state_strategy(monkeypatch, strategy):
    from scipy import signal
    cfg = EmgPipelineConfig(update_strategy=strategy)
    pipeline = EmgPipeline(cfg)
    raw = np.random.default_rng(30).normal(size=(40, 16))
    pipeline.process_array(raw)
    before = pipeline.full_zi.copy()
    sos = pipeline.full_sos.copy()
    original = signal.butter
    calls = []
    def counted(*args, **kwargs):
        calls.append('butter')
        return original(*args, **kwargs)
    monkeypatch.setattr(signal, 'butter', counted)
    monkeypatch.setattr(signal, 'cheby1', lambda *a, **kw: pytest.fail('notch redesigned'))
    pipeline.update_config(replace(cfg, rectify_mode='rms'))
    assert calls == []
    np.testing.assert_array_equal(pipeline.full_sos, sos)
    np.testing.assert_array_equal(pipeline.full_zi, before if strategy != 'reset'
                                  else np.zeros_like(before))
    pipeline.update_config(replace(cfg, lowcut_hz=30))
    assert calls == ['butter']


def test_uniform_v5_packets_use_vector_path_without_losing_diagnostics():
    a, b = _parser(), _parser()
    packets = [
        (
            10_000 + i,
            _packet(
                [1_000 + (i * 6 + j) * 500 for j in range(6)],
                stream_id=1,
                packet_seq=i,
                first_slot=i * 6,
            ),
        )
        for i in range(5)
    ]
    expected = [sample for h, p in packets for sample in a.parse_packet(p, h)]
    _assert_batch(b.parse_packets_to_batch(packets), expected)
    assert asdict(a.diagnostics) == asdict(b.diagnostics)


def test_rms_recovers_exact_silence_after_large_signal():
    stage = RectifyStage(mode='rms', rms_window_ms=100)
    stage.process_chunk(np.full((145, 16), 6000.0))
    actual = np.concatenate([stage.process_chunk(np.zeros((7, 16))) for _ in range(50)])
    np.testing.assert_array_equal(actual[100:], np.zeros_like(actual[100:]))


def test_sliding_matches_previous_chunk_formula_on_adc_scale():
    values = np.random.default_rng(31).normal(0, 1500, (6000, 16))
    rect, norm = RectifyStage(mode='rms', fs=2000), NormalizeStage(mode='zscore', fs=2000)
    r_history, n_history = np.zeros((99, 16)), np.zeros((999, 16))
    max_r, max_n = 0.0, 0.0
    for start in range(0, len(values), 10):
        block = values[start:start+10]
        sq = np.concatenate([r_history, block**2])
        prefix = np.concatenate([np.zeros((1, 16)), np.cumsum(sq, axis=0)])
        counts = np.minimum(100, np.arange(start+1, start+11))[:, None]
        expected_r = np.sqrt((prefix[100:]-prefix[:10])/counts)
        r_history = sq[-99:]
        actual_r = rect.process_chunk(block)
        # Isolate the normalization error from small differences in upstream RMS.
        padded = np.concatenate([n_history, actual_r])
        prefix = np.concatenate([np.zeros((1, 16)), np.cumsum(padded, axis=0)])
        prefix_sq = np.concatenate([np.zeros((1, 16)), np.cumsum(padded**2, axis=0)])
        counts = np.minimum(1000, np.arange(start+1, start+11))[:, None]
        mean = (prefix[1000:]-prefix[:10])/counts
        var = np.maximum((prefix_sq[1000:]-prefix_sq[:10])/counts-mean**2, 0)
        expected_n = (actual_r-mean)/np.maximum(np.sqrt(var), 1e-8)
        n_history = padded[-999:]
        actual_n = norm.process_chunk(actual_r)
        max_r = max(max_r, float(abs(actual_r-expected_r).max()))
        max_n = max(max_n, float(abs(actual_n-expected_n).max()))
    assert max_r < 1e-10
    assert max_n < 1e-10


def test_zscore_recovers_exact_constant_after_signal_transition():
    stage = NormalizeStage(mode='zscore', zscore_window_ms=100)
    stage.process_chunk(np.random.default_rng(1).normal(size=(143, 16))*6000)
    actual = np.concatenate([stage.process_chunk(np.full((7, 16), 3210.123)) for _ in range(40)])
    np.testing.assert_allclose(actual[100:], 0, atol=1e-10, rtol=0)


def test_trusted_batch_path_preserves_external_stage_output_validation():
    from emg_client.emg.stages import EmgStage

    class Stage(EmgStage):
        bad_shape = False

        def reset(self):
            pass

        def process_chunk(self, data):
            return data[:, :2] if self.bad_shape else data.astype(np.float32)

    stage = Stage('external')
    pipeline = EmgPipeline(extra_stages=[stage])
    batch = _parser().parse_packet_to_batch(_packet([1, 501]))
    output = pipeline.process_batch(batch)
    assert output.raw_uv is batch.raw_uv
    assert batch.filtered_uv is None
    assert output.filtered_uv.dtype == np.float64
    stage.bad_shape = True
    with pytest.raises(ValueError, match='filtered_uv shape'):
        pipeline.process_batch(batch)
