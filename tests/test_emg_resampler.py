"""Offline numerical and streaming coverage for the frozen Scheme A."""

import numpy as np
import pytest
from scipy import signal

from emg_client.config import EmgResamplerConfig
from emg_client.emg.contracts import EmgBatch, EmgResampledBatch
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
    BIT_FIR_INTERP_INFLUENCED,
    BIT_RATE_DEGRADED,
)
from emg_client.emg.resampler import (
    GridPolyphaseResampler,
    SlidingRateMonitor,
)


def _raw(times, values, *, epoch=0, unit="us") -> EmgBatch:
    uv = np.resize(np.reshape(values, (len(times), -1)).T, (16, len(times))).T.copy()
    return EmgBatch(
        "mock", "mock:resampler", 0, np.zeros(len(times), dtype=np.int64), times, uv,
        clock_epoch_id=epoch, tick_unit=unit,
    )


def _collect(
    engine, times, values, *, batch_size, epoch=0, unit="us",
) -> list[EmgResampledBatch]:
    outputs = []
    for start in range(0, len(times), batch_size):
        stop = start + batch_size
        if (batch := engine.push(_raw(times[start:stop], values[start:stop],
                                      epoch=epoch, unit=unit))) is not None:
            outputs.append(batch)
    return outputs


def _flatten(outputs):
    start = 0
    for batch in outputs:
        assert batch.seq_start == start
        start += batch.sample_count
    return tuple(np.concatenate([getattr(batch, field) for batch in outputs]) for field in (
        "t_stream_s", "resampled_uv", "status_mask", "clock_epoch_ids",
    ))


def test_d0_frozen_fir_passband_stopband_center_and_chunk_invariance():
    t = np.arange(4001) / 1000
    frequencies = np.array([20, 37, 65, 99, 123, 151, 180, 190, 200])
    gains = np.array([1.0, 1, 1, 1, 1, 1, 0.5, 0.2, 0.1])

    def passband(times):
        return np.sin(2 * np.pi * times[:, None] * frequencies) @ gains

    def stopband(times):
        return np.cos(2 * np.pi * times[:, None] * [275, 300, 330, 395, 465]).sum(axis=1)

    def gabor(times):
        return np.exp(-0.5 * ((times - 2) / 0.06) ** 2) * np.exp(2j * np.pi * 95 * (times - 2))

    pulse = gabor(t)
    values = np.column_stack((passband(t), stopband(t), pulse.real, pulse.imag))
    streaming = GridPolyphaseResampler(1000, EmgResamplerConfig(target_sample_rate_hz=500))
    outputs = _collect(streaming, t, values, batch_size=20)
    tail = streaming.flush_session()
    assert tail is not None and tail.sample_count == 12
    assert streaming.flush_session() is None
    out_t, out, status, _ = _flatten([*outputs, tail])

    whole = GridPolyphaseResampler(1000, EmgResamplerConfig(target_sample_rate_hz=500))
    bulk = _collect(whole, t, values, batch_size=len(t))
    bulk_t, bulk_out, bulk_status, _ = _flatten([*bulk, whole.flush_session()])
    np.testing.assert_array_equal(out_t, bulk_t)
    np.testing.assert_array_equal(status, bulk_status)
    np.testing.assert_allclose(out, bulk_out, atol=1e-12, rtol=0)
    assert streaming.lookahead_ms == 24
    assert streaming.fir_influence_half_samples == 12
    assert not status.any()

    valid = (out_t >= 1) & (out_t <= 3)
    sos = signal.butter(4, [20, 200], btype="bandpass", fs=500, output="sos")
    expected = signal.sosfiltfilt(sos, passband(out_t))[valid]
    observed = signal.sosfiltfilt(sos, out[:, 0])[valid]
    nrmse = np.linalg.norm(observed - expected) / np.linalg.norm(expected)
    suppression_db = 20 * np.log10(np.linalg.norm(stopband(out_t[valid])) /
                                    np.linalg.norm(out[valid, 1]))
    envelope = np.hypot(out[:, 2], out[:, 3])
    center = np.sum(out_t * envelope) / np.sum(envelope)
    assert nrmse <= 0.01
    assert suppression_db >= 70
    assert abs(center - 2) <= 0.00005


@pytest.mark.parametrize(("hardware", "target"), [
    (2000, 1000), (2000, 500), (1800, 1000), (1000, 1000), (2000, 101),
])
def test_rate_ratios_preserve_dc_and_exact_output_extent(hardware, target):
    cfg = EmgResamplerConfig(target_sample_rate_hz=target)
    resampler = GridPolyphaseResampler(hardware, cfg)
    t = np.arange(hardware + 1) / hardware
    data = np.arange(16, dtype=np.float64) + 2
    outputs = _collect(resampler, t, np.tile(data, (len(t), 1)), batch_size=hardware // 50)
    tail = resampler.flush_session()
    if tail is not None:
        outputs.append(tail)
    out_t, values, status, _ = _flatten(outputs)
    np.testing.assert_array_equal(out_t, np.arange(target + 1) / target)
    np.testing.assert_allclose(values, np.tile(data, (len(out_t), 1)), atol=1e-12, rtol=0)
    assert not status.any()
    if hardware == target:
        assert tail is None
        assert resampler.lookahead_ms == resampler.fir_influence_half_samples == 0


def test_short_gap_exact_fir_support_and_large_gap_has_zero_isolated_rows():
    resampler = GridPolyphaseResampler(1000, EmgResamplerConfig(target_sample_rate_hz=500))
    all_n = np.arange(301)
    kept = (all_n < 81) | ((all_n > 85) & (all_n <= 190)) | (all_n >= 197)
    t = all_n[kept] / 1000
    values = np.where(t < 0.197, 11.0, 29.0)
    outputs = _collect(resampler, t, values, batch_size=13)
    out_t, out, flags, _ = _flatten([*outputs, resampler.flush_session()])
    slots = np.rint(out_t * 1000).astype(int)
    direct = np.isin(slots, [82, 84])
    influenced = (slots >= 81 - 24) & (slots <= 85 + 24) & ~direct
    fill = (slots > 190) & (slots < 197)
    np.testing.assert_array_equal((flags & BIT_DIRECT_INTERPOLATED) != 0, direct)
    np.testing.assert_array_equal((flags & BIT_FIR_INTERP_INFLUENCED) != 0, influenced)
    np.testing.assert_array_equal((flags & BIT_DROPOUT_FILL) != 0, fill)
    np.testing.assert_array_equal(out[fill], 0.0)
    np.testing.assert_allclose(out[slots <= 190], 11.0, atol=1e-12)
    np.testing.assert_allclose(out[slots >= 197], 29.0, atol=1e-12)
    stats = resampler.quality_snapshot()
    assert stats["raw_samples_received"] == kept.sum()
    assert stats["dropout_interval_count"] == 1
    assert stats["max_single_gap_ms"] == pytest.approx(6.0)
    assert list(stats["raw_gap_buckets_ms"].values()) == [1, 1, 0, 0]


@pytest.mark.parametrize(("extra_s", "dropout"), [(0.00019, False), (0.0002, False),
                                                 (0.00021, True)])
def test_macro_rule_counts_missing_time_and_includes_physical_tolerance(extra_s, dropout):
    engine = GridPolyphaseResampler(1000, EmgResamplerConfig(target_sample_rate_hz=500))
    times = np.array([0, 0.001, 0.007 + extra_s, 0.008 + extra_s])
    head = engine.push(_raw(times, np.ones(len(times))))
    outputs = [batch for batch in (head, engine.flush_session()) if batch is not None]
    _, _, masks, _ = _flatten(outputs)
    assert (masks & BIT_DROPOUT_FILL != 0).any() == dropout
    assert engine.quality_snapshot()["dropout_interval_count"] == int(dropout)


def test_d5_drift_random_holes_two_epoch_breaks_and_noninteger_ratio():
    rng = np.random.default_rng(1938)
    hardware = 1800
    resampler = GridPolyphaseResampler(hardware, EmgResamplerConfig(target_sample_rate_hz=1000))
    outputs = []
    epochs = []
    offset = 0.25
    frequency = 75
    for epoch in range(3):
        t = offset + np.arange(12 * hardware) / hardware * (1 + 200e-6)
        kept = np.ones(len(t), dtype=bool)
        for hole in rng.choice(np.arange(100, len(t) - 100, 72), 12, replace=False):
            kept[hole:hole + rng.integers(15, 36)] = False
        t = t[kept]
        phase = 2 * np.pi * frequency * t
        epochs.append(t)
        outputs.extend(_collect(
            resampler, t, np.column_stack((np.cos(phase), np.sin(phase))),
            batch_size=36, epoch=epoch,
        ))
        offset = t[-1] + 0.37
    outputs.append(resampler.flush_session())
    assert any(np.unique(batch.clock_epoch_ids).size == 2 for batch in outputs)
    out_t, uv, flags, out_epoch = _flatten(outputs)
    assert np.isfinite(uv).all()
    assert np.count_nonzero(flags & BIT_AFTER_EPOCH_BREAK) == 2

    delays = []
    for epoch, raw_t in enumerate(epochs):
        times = out_t[out_epoch == epoch]
        mask = flags[out_epoch == epoch]
        assert times[0] == raw_t[0]
        assert 0 <= raw_t[-1] - times[-1] < 0.001
        assert np.max(np.abs(np.diff(times) - 0.001)) < 1e-9
        assert bool(mask[0] & BIT_AFTER_EPOCH_BREAK) == (epoch != 0)
        assert not (mask & (BIT_DIRECT_INTERPOLATED | BIT_FIR_INTERP_INFLUENCED)).any()
        assert (mask & BIT_DROPOUT_FILL).any()
        np.testing.assert_array_equal(uv[out_epoch == epoch][mask & BIT_DROPOUT_FILL != 0], 0)
        wave = uv[out_epoch == epoch, 0] + 1j * uv[out_epoch == epoch, 1]
        for start in (0.1, 10.5):
            usable = (times > raw_t[0] + start) & (times < raw_t[0] + start + 1) & (mask == 0)
            residual = wave[usable] * np.exp(-2j * np.pi * frequency * times[usable])
            error = np.angle(np.mean(residual))
            delays.append(error / (2 * np.pi * frequency))
    assert np.ptp(delays) < 0.00005
    assert resampler.quality_snapshot()["clock_epoch_breaks"] == 2
    assert resampler.quality_snapshot()["dropout_interval_count"] == 36


def test_v5_slot_decimation_is_chunk_invariant():
    res = EmgResamplerConfig(target_sample_rate_hz=1000)
    slots = np.arange(301, dtype=np.uint32)
    times = 0.125 + slots.astype(np.float64) / 2000.0
    values = np.sin(np.arange(len(times)) / 12.0)
    captures = []
    for size in (1, 9, len(times)):
        engine = GridPolyphaseResampler(2000, res)
        outputs = []
        for start in range(0, len(times), size):
            stop = min(len(times), start + size)
            uv = np.repeat(values[start:stop, None], 16, axis=1)
            batch = EmgBatch(
                "mock", "mock:resampler", start, np.zeros(stop - start, dtype=np.int64),
                times[start:stop], uv, clock_epoch_id=0, tick_unit="us",
                slot_nums=slots[start:stop],
            )
            if (out := engine.push(batch)) is not None:
                outputs.append(out)
        captures.append(_flatten([*outputs, engine.flush_session()]))
        assert engine.quality_snapshot()["raw_samples_received"] == len(times)
    for capture in captures[1:]:
        np.testing.assert_array_equal(capture[0], captures[0][0])
        np.testing.assert_allclose(capture[1], captures[0][1], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(capture[2], captures[0][2])


def test_epoch_tail_retains_its_rate_flags_when_new_epoch_is_degraded():
    resampler = GridPolyphaseResampler(1000, EmgResamplerConfig(target_sample_rate_hz=500))
    t = np.arange(80) / 1000
    previous = resampler.push(_raw(t, np.ones(len(t))))
    mixed = resampler.push(_raw(t + 1, 2 * np.ones(len(t)), epoch=1), rate_degraded=True)
    times, uv, status, epoch = _flatten([previous, mixed, resampler.flush_session()])
    assert mixed.clock_epoch_ids[0] == 0 and mixed.clock_epoch_ids[-1] == 1
    np.testing.assert_array_equal(status[epoch == 0], 0)
    np.testing.assert_allclose(uv[epoch == 0], 1)
    np.testing.assert_allclose(uv[epoch == 1], 2)
    assert (status[epoch == 1] & BIT_RATE_DEGRADED).all()
    assert status[epoch == 1][0] == BIT_RATE_DEGRADED | BIT_AFTER_EPOCH_BREAK
    assert len(times) == 80


def test_half_second_arrival_monitor_ignores_bursts_then_detects_sustained_dip():
    monitor = SlidingRateMonitor(500)
    for i in range(100):
        assert not monitor.observe(i * 0.015, 12)
    start = 100 * 0.015
    low_hz_seen = False
    for i in range(36):
        low_hz_seen |= monitor.observe(start + i * 0.015, 5 + (i % 4 == 0))
    assert low_hz_seen
    # The left-open window contains 34 of these discrete bursts, or 178 samples.
    assert monitor.rate_hz == 356
    assert monitor.snapshot()["rate_below_target_duration_s"] > 0
    monitor.reset()
    assert monitor.rate_hz is None
    assert monitor.snapshot()["rate_below_target_duration_s"] == 0


def test_device_uptime_does_not_clip_exact_terminal_grid_row():
    start = 100_000.0
    times = start + np.arange(151) / 1000
    engine = GridPolyphaseResampler(1000, EmgResamplerConfig(target_sample_rate_hz=500))
    outputs = _collect(engine, times, np.ones(len(times)), batch_size=20)
    out_t, values, status, _ = _flatten([*outputs, engine.flush_session()])
    np.testing.assert_array_equal(out_t, start + np.arange(76) / 500)
    np.testing.assert_allclose(values, 1.0, atol=1e-12)
    assert not status.any()


def test_epoch_transition_anchors_strictly_increasing_grid_times():
    engine = GridPolyphaseResampler(2000, EmgResamplerConfig(target_sample_rate_hz=2000))
    first = engine.push(_raw(np.array([1.0, 1.0005]), [1.0, 2.0]))
    second = engine.push(_raw(np.array([1.001, 1.0015]), [3.0, 4.0], epoch=1))
    times, _, status, epochs = _flatten([first, second])
    assert (np.diff(times) > 0).all()
    np.testing.assert_array_equal(epochs, [0, 0, 1, 1])
    assert status[2] & BIT_AFTER_EPOCH_BREAK
    assert not (status & BIT_DROPOUT_FILL).any()


def test_grid_keeps_first_support_at_coincident_us_ticks_and_counts_all_arrivals():
    engine = GridPolyphaseResampler(1000, EmgResamplerConfig(target_sample_rate_hz=1000))
    first = engine.push(_raw(np.array([0.0, 0.001]), [1, 2]))
    second = engine.push(_raw(np.array([0.001, 0.002, 0.002]), [3, 4, 5]))
    _, values, status, _ = _flatten([first, second])
    np.testing.assert_array_equal(values[:, 0], [1, 2, 4])
    assert not status.any()
    assert engine.quality_snapshot()["raw_samples_received"] == 5
    assert engine.flush_session() is None
    with pytest.raises(ValueError, match="Reset"):
        engine.push(_raw(np.array([0.003]), [6]))
    engine.reset()
    assert engine.push(_raw(np.array([0.003]), [6])).seq_start == 0


@pytest.mark.parametrize("batch_size", [1, 15, 300])
def test_low_target_dropout_between_ticks_resets_first_valid_iir_row(batch_size):
    engine = GridPolyphaseResampler(1000, EmgResamplerConfig(target_sample_rate_hz=100))
    times = np.r_[0, np.arange(7, 261)] / 1000
    values = np.where(times == 0, 2.0, 100.0)
    blocks = _collect(engine, times, values, batch_size=batch_size)
    blocks.append(engine.flush_session())
    grid, _, masks, _ = _flatten(blocks)
    np.testing.assert_array_equal(grid, np.arange(27) / 100)
    assert not masks.any()
    assert engine.quality_snapshot()["max_single_gap_ms"] == pytest.approx(6.0)
    assert [block.seq_start + i for block in blocks for i in block.reset_before_indices] == [1]

    pipeline = EmgPipeline(EmgPipelineConfig(
        fs=100, notch_strategy="none", lowcut_hz=5, highcut_hz=30, warmup_seconds=.02,
    ), segmented=True)
    output, status = zip(*(pipeline.process_segmented_batch(
        block.resampled_uv, block.status_mask, reset_before_indices=block.reset_before_indices,
    ) for block in blocks), strict=True)
    np.testing.assert_allclose(np.concatenate(output), 0.0, atol=1e-10)
    np.testing.assert_array_equal(np.concatenate(status) & BIT_FILTER_WARMUP != 0,
                                  np.arange(27) < 3)


def test_rate_flags_follow_raw_notification_rows_1to1():
    config = EmgResamplerConfig(target_sample_rate_hz=2000)
    engine = GridPolyphaseResampler(2000, config)
    times = np.arange(8, dtype=np.float64) / 2000.0
    flags = np.array([False, True, True, False, True, True, False, True])
    outputs = []
    for start, stop in [(0, 3), (3, 6), (6, 8)]:
        raw = _raw(times[start:stop], np.ones(stop - start))
        out = engine.push(raw, rate_degraded=flags[start:stop])
        if out is not None:
            outputs.append(out)
    if (tail := engine.flush_session()) is not None:
        outputs.append(tail)
    np.testing.assert_array_equal(_flatten(outputs)[2] & BIT_RATE_DEGRADED != 0, flags)


def test_host_rate_distribution_replaces_split_notifications_and_counts_low_runs():
    monitor = SlidingRateMonitor(10)
    for at, count in [(0, 10), (.5, 1), (.5, 9), (1., 2), (1.5, 5), (2., 1)]:
        monitor.observe(at, count)
    audit = monitor.snapshot()
    expected = np.array([20, 4, 10, 2])
    assert audit["instant_rate_hz_min"] == expected.min()
    assert audit["instant_rate_hz_p05"] == pytest.approx(np.percentile(expected, 5))
    assert audit["instant_rate_hz_median"] == np.median(expected)
    assert audit["instant_rate_hz_mean"] == expected.mean()
    assert audit["rate_below_target_window_count"] == audit["rate_below_target_event_count"] == 2
    assert audit["rate_below_target_duration_s"] == .5
    assert audit["effective_arrival_hz_mean"] == 9
    monitor.reset()
    assert monitor.snapshot()["instant_rate_hz_p05"] is None


def test_device_rate_audit_excludes_epoch_breaks_and_counts_complete_empty_intervals():
    from emg_client.emg.rate_audit import DeviceWindowRates

    rates = DeviceWindowRates(8, .5)
    # Epoch 3 has complete window sample counts [4, 0, 0, 0, 1], and an unfinished tail.
    times = np.array([10., 10.1, 10.2, 10.3, 12., 12.5])
    for part in np.array_split(times, 3):
        rates.observe(part, 3)
    # The full gap between epochs is excluded. Epoch 4 contributes a new low event.
    rates.observe(np.array([100., 100.5]), 4)
    snapshot = rates.snapshot()
    assert snapshot["complete_window_count"] == 6
    assert snapshot["min_window_range_s"] == {"clock_epoch": 3, "start_s": 10.5, "end_s": 11.}
    assert snapshot["below_target_window_count"] == 5 and snapshot["below_target_event_count"] == 2
    expected = np.array([8, 0, 0, 0, 2, 2])
    assert snapshot["mean_arrival_hz"] == expected.mean()
    assert snapshot["p05_window_rate_hz"] == np.percentile(expected, 5)
    assert snapshot["p50_window_rate_hz"] == np.median(expected)
    assert snapshot["below_target_ratio"] == 5 / 6


def test_physical_gap_boundaries_follow_v5_slots_and_epoch_drain():
    engine = GridPolyphaseResampler(2000)
    b1 = EmgBatch(
        "mock", "mock:resampler", 0, np.zeros(2, dtype=np.int64),
        np.array([0.0, 0.0005]), np.full((2, 16), 1.0),
        clock_epoch_id=0, tick_unit="us", slot_nums=np.array([0, 1], dtype=np.uint32),
    )
    engine.push(b1)
    assert engine.take_raw_quality_intervals() == ()
    b2 = EmgBatch(
        "mock", "mock:resampler", 2, np.zeros(2, dtype=np.int64),
        np.array([0.009, 0.0095]), np.full((2, 16), 3.0),
        clock_epoch_id=0, tick_unit="us", slot_nums=np.array([18, 19], dtype=np.uint32),
    )
    engine.push(b2)
    gap, = engine.take_raw_quality_intervals()
    assert (gap.interval_type, gap.clock_epoch) == ("dropout_gap", 0)
    assert gap.start_s == pytest.approx(0.001) and gap.end_s == pytest.approx(0.009)
    assert engine.take_raw_quality_intervals() == ()
    b3 = EmgBatch(
        "mock", "mock:resampler", 4, np.zeros(1, dtype=np.int64),
        np.array([1.0]), np.full((1, 16), 5.0),
        clock_epoch_id=1, tick_unit="us", slot_nums=np.array([0], dtype=np.uint32),
    )
    engine.push(b3)
    epoch, = engine.take_raw_quality_intervals()
    assert (epoch.interval_type, epoch.clock_epoch) == ("epoch_break", 1)
    assert epoch.start_s == pytest.approx(0.0095) and epoch.end_s == 1.0
    engine.flush_session()
    assert engine.take_raw_quality_intervals() == ()
