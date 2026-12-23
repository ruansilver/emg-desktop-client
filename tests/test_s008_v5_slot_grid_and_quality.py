"""S008 acceptance tests: V5 slot-direct 1:1 grid, bounded gap tiers, physical anomalies,
explicit physical units, 1.0 s dual-notch warmup, and DEC-032/033 sliding 200 ms raw-slot support.
"""

from __future__ import annotations

import csv
import math
import tracemalloc

import numpy as np
import pytest

from emg_client.config.models import EmgConfig, EmgResamplerConfig
from emg_client.emg import resampler as resampler_mod
from emg_client.emg.contracts import (
    RHS2116_LSB_UV,
    EmgBatch,
    RawQualityInterval,
    SlotGapInterval,
    V5Fad3Flags,
)
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
    BIT_IIR_INTERP_INFLUENCED,
    RawSlotSegmentSpec,
    RleStatusWriter,
    evaluate_raw_slot_support,
    extract_stable_segments,
    raw_slot_window_params,
    summarize_stable_segments,
    valid_raw_slot_ranges,
)
from emg_client.emg.recording import EmgRecordingStream
from emg_client.emg.reorder import EmgReorderBuffer
from emg_client.emg.resampler import GridPolyphaseResampler
from emg_client.storage.quality_intervals import (
    QUALITY_INTERVAL_COLUMNS,
    finalize_quality_intervals,
    write_raw_interval,
)


def _v5_batch(
    slots: np.ndarray,
    uv: np.ndarray,
    *,
    hw_fs: int = 1000,
    t0_offset_us: float = 0.0,
    t_origin_s: float = 10.0,
    epoch: int = 0,
    stream_id: int = 1,
    seq_start: int = 0,
    raw_adc: np.ndarray | None = None,
    frame_flags: np.ndarray | None = None,
    dev_us_override: np.ndarray | None = None,
) -> EmgBatch:
    slots_i64 = np.asarray(slots, dtype=np.int64)
    if uv.ndim == 1:
        uv_2d = np.repeat(uv[:, None], 16, axis=1).astype(np.float64)
    else:
        uv_2d = np.asarray(uv, dtype=np.float64)
    period_us = 1_000_000.0 / hw_fs
    if dev_us_override is not None:
        dev_us = np.asarray(dev_us_override, dtype=np.float64)
    else:
        dev_us = t_origin_s * 1_000_000.0 + t0_offset_us + slots_i64 * period_us
    t_s = dev_us / 1_000_000.0
    host_ns = np.rint(dev_us * 1000.0).astype(np.int64)
    return EmgBatch(
        source_kind="mock",
        device_id="mock:s008",
        seq_start=seq_start,
        t_host_mono_ns=host_ns,
        t_device_s=t_s,
        raw_uv=uv_2d,
        tick_raw=np.rint(dev_us).astype(np.uint64),
        tick_unit="us",
        clock_epoch_id=epoch,
        t_stream_s=t_s,
        stream_id=stream_id,
        slot_nums=slots_i64.astype(np.uint32),
        raw_adc=raw_adc,
        frame_flags=frame_flags,
    )


def _brute_force_valid_slot_ranges(
    start_slot: int,
    end_slot: int,
    missing_intervals: list[tuple[int, int]],
    window_slots: int,
    max_missing: int,
) -> list[tuple[int, int]]:
    """O(N) prefix-sum reference oracle for DEC-032/033."""
    n = end_slot - start_slot
    if window_slots <= 0 or max_missing < 0 or n < window_slots:
        return []
    miss_arr = np.zeros(n, dtype=np.int64)
    for a, b in missing_intervals:
        lo = max(0, a - start_slot)
        hi = min(n, b - start_slot)
        if hi > lo:
            miss_arr[lo:hi] = 1
    prefix = np.concatenate(([0], np.cumsum(miss_arr)))
    win_miss = prefix[window_slots:] - prefix[:-window_slots]
    good_starts = np.flatnonzero(win_miss <= max_missing)
    if good_starts.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(good_starts) != 1) + 1
    runs = np.split(good_starts, breaks)
    return [
        (start_slot + int(run[0]), start_slot + int(run[-1]) + window_slots)
        for run in runs
    ]


# ---------------------------------------------------------------------------
# 1. Removal of PassthroughResampler & _MillisecondTicks + Upsampling Rejection
# ---------------------------------------------------------------------------


def test_legacy_passthrough_and_ms_ticks_removed_and_upsampling_rejected() -> None:
    assert not hasattr(resampler_mod, "PassthroughResampler")
    assert not hasattr(resampler_mod, "_MillisecondTicks")

    with pytest.raises(ValueError, match="grid resampling"):
        GridPolyphaseResampler(1000, EmgResamplerConfig(enabled=False, target_sample_rate_hz=1000))

    with pytest.raises(ValueError, match="Upsampling is forbidden"):
        GridPolyphaseResampler(
            500, EmgResamplerConfig(target_sample_rate_hz=1000, allow_static_upsampling=True),
        )


# ---------------------------------------------------------------------------
# 2. P0-4 Closure: V5 Slot-Direct 1:1 Grid (450 Hz Amplitude = 1.000) & FIR Decimation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t0_offset_us", [0.0, 100.0, 250.0, 500.0])
def test_p0_4_v5_slot_direct_1to1_450hz_amplitude_invariant_to_t0_offset(
    t0_offset_us: float,
) -> None:
    """No secondary time linear interpolation in 1000 -> 1000 Hz mode under any t_0 offset."""
    hw_fs = 1000
    n = 2000
    slots = np.arange(n, dtype=np.int64)
    # 450 Hz sine sampled cleanly on ideal hardware slots (even with timestamp offset/jitter)
    t_ideal = slots / float(hw_fs)
    sine_450 = np.sin(2.0 * np.pi * 450.0 * t_ideal)
    # Add realistic +/- 120 us timestamp jitter on top of t_0 offset to prove slot-direct immunity
    rng = np.random.default_rng(121)
    jitter_us = rng.uniform(-120.0, 120.0, size=n)
    dev_us = 10_000_000.0 + t0_offset_us + slots * 1000.0 + jitter_us

    batch = _v5_batch(slots, sine_450, hw_fs=hw_fs, dev_us_override=dev_us)
    engine = GridPolyphaseResampler(hw_fs, EmgResamplerConfig(target_sample_rate_hz=hw_fs))

    out = engine.push(batch)
    assert out is not None
    assert engine.flush_session() is None
    assert out.sample_count == n
    assert not out.status_mask.any()

    # Every single sample matches measured value bit-for-bit -> 450 Hz DFT amplitude = 1.000
    np.testing.assert_allclose(out.resampled_uv[:, 0], sine_450, atol=1e-12, rtol=0.0)
    # Verify exact 450 Hz spectral amplitude equals 1.000 (< 1e-9 error)
    basis = np.exp(-2j * np.pi * 450.0 * t_ideal)
    measured_amp = 2.0 * abs(np.mean(out.resampled_uv[:, 0] * basis))
    assert abs(measured_amp - 1.0) < 1e-9

    # Grid timestamps strictly follow t_origin + k / hw_fs
    expected_grid_t = float(dev_us[0]) / 1_000_000.0 + slots / float(hw_fs)
    np.testing.assert_allclose(out.t_stream_s, expected_grid_t, atol=1e-12, rtol=0.0)


def test_v5_slot_aligned_kaiser_fir_decimation_1000_to_500_hz() -> None:
    """1000 -> 500 Hz slot-aligned Kaiser-FIR preserves passband and suppresses 400 Hz alias."""
    hw_fs, target_fs = 1000, 500
    n = 2001
    slots = np.arange(n, dtype=np.int64)
    t_ideal = slots / float(hw_fs)
    passband = np.sin(2.0 * np.pi * 80.0 * t_ideal)
    stopband = np.cos(2.0 * np.pi * 400.0 * t_ideal)
    uv = np.zeros((n, 16), dtype=np.float64)
    uv[:, 0] = passband
    uv[:, 1] = stopband

    engine = GridPolyphaseResampler(hw_fs, EmgResamplerConfig(target_sample_rate_hz=target_fs))
    parts = []
    for start in range(0, n, 37):
        b = _v5_batch(
            slots[start:start + 37],
            uv[start:start + 37],
            hw_fs=hw_fs,
            t0_offset_us=250.0,
            seq_start=start,
        )
        res = engine.push(b)
        if res is not None:
            parts.append(res)
    tail = engine.flush_session()
    assert tail is not None
    parts.append(tail)

    out_uv = np.concatenate([p.resampled_uv for p in parts])
    out_mask = np.concatenate([p.status_mask for p in parts])
    assert len(out_uv) == 1001
    assert not out_mask.any()

    mid = slice(100, 900)
    t_out = np.arange(len(out_uv)) / float(target_fs)
    expected_pass = np.sin(2.0 * np.pi * 80.0 * t_out[mid])
    err = np.linalg.norm(out_uv[mid, 0] - expected_pass) / np.linalg.norm(expected_pass)
    assert err < 1e-3
    suppression_db = 20.0 * math.log10(
        np.linalg.norm(stopband[::2][mid]) / np.linalg.norm(out_uv[mid, 1])
    )
    assert suppression_db >= 70.0


# ---------------------------------------------------------------------------
# 3. Three-Tier Gap Handling & P1-3 Ultra-Long Gap O(1) Memory Closure
# ---------------------------------------------------------------------------


def test_gap_tiers_1_to_5_interp_6_dropout_and_steady_init_warmup() -> None:
    """1000 Hz: 1..5 missing slots interpolate (0x01 + SlotGapInterval); 6 slots zero-fill (0x08)
    and trigger steady_init filter reset + warmup (0x10).
    """
    hw_fs = 1000
    # Slots 0..19, skip 5 slots (20..24), 25..49, skip 6 slots (50..55), 56..199
    slots = np.concatenate([np.arange(0, 20), np.arange(25, 50), np.arange(56, 200)])
    # Use nonzero DC offset before/after macro gap to confirm steady_init suppresses step transient
    uv = np.where(slots < 50, 200.0 + slots.astype(np.float64), -350.0)
    batch = _v5_batch(slots, uv, hw_fs=hw_fs)

    cfg = EmgConfig(
        sample_rate_hz=hw_fs,
        enable_bandpass=True,
        bandpass_low_hz=20.0,
        bandpass_high_hz=450.0,
        notch_strategy="none",
        resampler=EmgResamplerConfig(target_sample_rate_hz=hw_fs, max_interp_gap_ms=5.0),
    )
    pipeline = EmgPipeline(
        EmgPipelineConfig.from_emg_config(cfg, effective_rate=True), segmented=True,
    )
    stream = EmgRecordingStream(cfg, hw_fs, pipeline)
    resampled = stream.push(batch)
    assert resampled is not None
    assert stream.flush_session() is None

    # Resampler output checks
    assert resampled.sample_count == 200
    assert np.all((resampled.status_mask[20:25] & BIT_DIRECT_INTERPOLATED) != 0)
    assert not np.any((resampled.status_mask[20:25] & BIT_DROPOUT_FILL) != 0)
    # Linear interpolation values between slot 19 (219.0) and slot 25 (225.0)
    np.testing.assert_allclose(
        resampled.resampled_uv[20:25, 0], [220, 221, 222, 223, 224], atol=1e-9,
    )

    assert np.all((resampled.status_mask[50:56] & BIT_DROPOUT_FILL) != 0)
    assert not np.any((resampled.status_mask[50:56] & BIT_DIRECT_INTERPOLATED) != 0)
    np.testing.assert_array_equal(resampled.resampled_uv[50:56], 0.0)
    assert 56 in resampled.reset_before_indices

    # SlotGapIntervals recorded for BOTH interpolated micro-gap [20, 25) AND macro-gap [50, 56)
    slot_gaps = stream.take_slot_gap_intervals()
    assert [(g.start_slot, g.end_slot, g.missing_count) for g in slot_gaps] == [
        (20, 25, 5),
        (50, 56, 6),
    ]
    raw_intervals = stream.take_raw_quality_intervals()
    assert [iv.interval_type for iv in raw_intervals] == ["dropout_gap"]

    # Pipeline filtering: steady_init reset on slot 56 suppresses step transient + sets warmup 0x10
    std_batches = list(stream.filter(resampled))
    assert len(std_batches) == 1
    std = std_batches[0]
    assert std.filtered_uv is not None
    # Bandpass steady_init on constant -350 uV yields exact 0.0 on first recovered sample
    np.testing.assert_allclose(std.filtered_uv[56], 0.0, atol=1e-10)
    assert (std.sample_status[56] & BIT_FILTER_WARMUP) != 0
    # Warmup length for BP only at 1000 Hz = 150 samples -> slots 56..199 (144 rows) all in warmup
    assert np.all((std.sample_status[56:] & BIT_FILTER_WARMUP) != 0)
    # IIR interpolation tail (0.10 s = 100 rows) stops at macro dropout slot 50
    assert np.all((std.sample_status[25:50] & BIT_IIR_INTERP_INFLUENCED) != 0)
    assert not np.any((std.sample_status[50:56] & BIT_IIR_INTERP_INFLUENCED) != 0)


def test_p1_3_ultra_long_1h_gap_splits_clock_epoch_without_zero_matrix_oom() -> None:
    """1-hour gap (3,600,000 missing slots @ 1000 Hz) MUST split clock_epoch with 0x40 and
    use tiny bounded memory (< 5 MiB) instead of allocating a ~461 MB zero matrix.
    """
    hw_fs = 1000
    pre_slots = np.arange(0, 50, dtype=np.int64)
    # 1 hour = 3,600,000 missing slots
    post_slots = np.arange(3_600_050, 3_600_100, dtype=np.int64)
    slots = np.concatenate([pre_slots, post_slots])
    uv = np.ones((len(slots), 16), dtype=np.float64) * 42.0

    batch = _v5_batch(slots, uv, hw_fs=hw_fs, epoch=0)
    engine = GridPolyphaseResampler(
        hw_fs, EmgResamplerConfig(target_sample_rate_hz=hw_fs), max_zero_fill_seconds=10.0,
    )

    tracemalloc.start()
    try:
        out = engine.push(batch)
        _current, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert out is not None
    # Strictly NO zero-filled rows for the 1-hour gap!
    assert out.sample_count == 100
    assert not np.any((out.status_mask & BIT_DROPOUT_FILL) != 0)
    np.testing.assert_array_equal(out.clock_epoch_ids[:50], 0)
    np.testing.assert_array_equal(out.clock_epoch_ids[50:], 1)
    assert (out.status_mask[50] & BIT_AFTER_EPOCH_BREAK) != 0
    assert 50 in out.reset_before_indices
    assert peak_bytes < 5 * 1024 * 1024, f"Unexpectedly high peak memory: {peak_bytes} bytes"

    # Compact interval recording
    raw_ivs = engine.take_raw_quality_intervals()
    assert len(raw_ivs) == 1
    assert raw_ivs[0].interval_type == "epoch_break"
    assert raw_ivs[0].clock_epoch == 1
    assert "long_gap_slots=3600000" in raw_ivs[0].detail

    slot_gaps = engine.take_slot_gap_intervals()
    assert len(slot_gaps) == 1
    assert (slot_gaps[0].start_slot, slot_gaps[0].end_slot, slot_gaps[0].missing_count) == (
        50, 3_600_050, 3_600_000,
    )
    snap = engine.quality_snapshot()
    assert snap["long_gap_epoch_breaks"] == 1
    assert snap["clock_epoch_breaks"] == 1
    assert snap["dropout_interval_count"] == 0


# ---------------------------------------------------------------------------
# 4. Physical Anomaly Intervals (rail_saturation, scan_timing_anomaly, slot_value_conflict)
# ---------------------------------------------------------------------------


def test_physical_anomaly_intervals_preserve_raw_values_and_7bit_mask(tmp_path) -> None:
    """Detect all-channel rail (>=2 slots), single-channel rail (>50 ms), scan_timing_anomaly
    (bit5 & >0.25*T), and slot_value_conflict while keeping raw values intact & mask in 0..127.
    """
    hw_fs = 1000
    n = 120
    slots = np.arange(n, dtype=np.int64)
    adc = np.full((n, 16), 32768, dtype=np.uint16)
    # 1) All 16 channels hit rail (65535) for 3 consecutive slots (10..12)
    adc[10:13, :] = 65535
    # 2) Single channel ch3 hits rail (0) for 55 consecutive slots (> 50 ms) (30..84)
    adc[30:85, 3] = 0
    # 3) Single slot all-channel hit (1 slot < 2) should NOT create all_channel_rail_run
    adc[5, :] = 65535
    uv = (adc.astype(np.float64) - 32768.0) * RHS2116_LSB_UV
    raw_uv_before = uv.copy()

    # 4) Timing anomalies: fw bit5 on slots 90..91, and +350 us (> 250 us) deviation on slot 100
    flags = np.zeros(n, dtype=np.uint8)
    flags[90:92] = int(V5Fad3Flags.TIMING_ANOMALY)
    dev_us = 10_000_000.0 + slots * 1000.0
    dev_us[100] += 350.0

    batch = _v5_batch(
        slots, uv, hw_fs=hw_fs, raw_adc=adc, frame_flags=flags, dev_us_override=dev_us,
    )

    cfg = EmgConfig(
        sample_rate_hz=hw_fs,
        enable_bandpass=False,
        notch_strategy="none",
        resampler=EmgResamplerConfig(target_sample_rate_hz=hw_fs),
    )
    pipeline = EmgPipeline(
        EmgPipelineConfig.from_emg_config(cfg, effective_rate=True), segmented=True,
    )
    stream = EmgRecordingStream(cfg, hw_fs, pipeline)
    resampled = stream.push(batch)
    assert resampled is not None
    stream.flush_session()

    # Raw values MUST NOT be altered or deleted
    np.testing.assert_array_equal(batch.raw_uv, raw_uv_before)
    np.testing.assert_array_equal(resampled.resampled_uv, raw_uv_before)
    assert int(resampled.status_mask.max()) < 128

    # Also test slot_value_conflict via EmgReorderBuffer -> stream forwarding
    reorder = EmgReorderBuffer(sample_rate_hz=hw_fs, reorder_window_seconds=0.15)
    b1 = _v5_batch(np.array([0, 1]), np.full((2, 16), 10.0), hw_fs=hw_fs,
                   raw_adc=np.full((2, 16), 32800, dtype=np.uint16))
    b_conflict = _v5_batch(np.array([1]), np.full((1, 16), 99.0), hw_fs=hw_fs,
                           raw_adc=np.full((1, 16), 33500, dtype=np.uint16))
    r1 = reorder.push(b1, int(b1.t_host_mono_ns[-1]))
    assert r1.conflict_intervals == ()
    r2 = reorder.push(b_conflict, int(b_conflict.t_host_mono_ns[-1]) + 1000)
    assert len(r2.conflict_intervals) == 1
    assert r2.conflict_intervals[0].interval_type == "slot_value_conflict"
    assert reorder.diagnostics.slot_value_conflicts == 1
    stream.record_slot_value_conflicts(r2.conflict_intervals)

    intervals = stream.take_raw_quality_intervals()
    by_type: dict[str, list[RawQualityInterval]] = {}
    for iv in intervals:
        by_type.setdefault(iv.interval_type, []).append(iv)

    assert len(by_type["rail_saturation"]) == 2
    details = sorted(iv.detail for iv in by_type["rail_saturation"])
    assert details == ["all_channels;samples=3", "ch=3;samples=55"]

    assert len(by_type["scan_timing_anomaly"]) == 2
    timing_details = [iv.detail for iv in by_type["scan_timing_anomaly"]]
    assert "fw_flag;samples=2" in timing_details
    assert "interval_deviation;samples=1" in timing_details

    assert len(by_type["slot_value_conflict"]) == 1

    snap = stream.quality_snapshot()
    assert snap["adc_rail_hit_samples"] == 1 + 3 + 55
    assert snap["all_channel_rail_runs"] == 1
    assert snap["single_channel_rail_runs"] == 1
    assert snap["scan_timing_anomaly_samples"] == 3
    assert snap["scan_timing_anomaly_intervals"] == 2
    assert snap["slot_value_conflict_intervals"] == 1

    # Round-trip write + finalize through storage/quality_intervals.py
    with (
        (tmp_path / "emg.csv").open("w", newline="") as wave_f,
        (tmp_path / "emg_status.rle.csv").open("w", newline="") as rle_f,
    ):
        writer = csv.writer(wave_f)
        writer.writerow(["timestamp", "emg_ch0"])
        for t in resampled.t_stream_s:
            writer.writerow([f"{t:.6f}", "0.0"])
        rle = RleStatusWriter(rle_f)
        rle.append(resampled.status_mask, 0)
        rle.finish()

    iv_path = tmp_path / "emg_quality_intervals.csv"
    with iv_path.open("w", newline="") as iv_f:
        csv.writer(iv_f, lineterminator="\n").writerow(QUALITY_INTERVAL_COLUMNS)
        for iv in intervals:
            write_raw_interval(iv_f, iv, resampling_enabled=True)

    total_rows = finalize_quality_intervals(
        tmp_path,
        filter_epochs=[],
        sample_rate_hz=hw_fs,
        expected_rows=n,
        raw_interval_bytes=iv_path.stat().st_size,
        raw_interval_count=len(intervals),
        resampling_enabled=True,
    )
    assert total_rows == len(intervals)
    with iv_path.open(newline="") as iv_f:
        written = list(csv.DictReader(iv_f))
    assert {r["interval_type"] for r in written} == {
        "rail_saturation",
        "scan_timing_anomaly",
        "slot_value_conflict",
    }
    assert all(r["fill_policy"] == "none" for r in written)


# ---------------------------------------------------------------------------
# 5. P0-1 Physical Units & Dual-Notch 1.00 s Warmup Contract
# ---------------------------------------------------------------------------


def test_p0_1_explicit_physical_units_and_exact_warmup_policy() -> None:
    off = EmgPipelineConfig(
        fs=1000.0, enable_bandpass=False, notch_strategy="none",
        rectify_mode="none", normalize_mode="none",
    )
    assert off.output_unit == "uV"
    assert off.voltage_scale_to_v == 1e-6
    assert off.signal_stage == "resampled_unfiltered"
    assert off.warmup_sample_count(segmented=True) == 0
    assert off.physical_warmup_seconds == 0.0

    bp_only = EmgPipelineConfig(
        fs=1000.0, enable_bandpass=True, lowcut_hz=20.0, highcut_hz=450.0,
        notch_strategy="none", normalize_mode="none",
    )
    assert bp_only.output_unit == "uV"
    assert bp_only.voltage_scale_to_v == 1e-6
    assert bp_only.signal_stage == "filtered"
    assert bp_only.warmup_sample_count(segmented=True) == 150
    assert bp_only.physical_warmup_seconds == pytest.approx(0.15)

    single_notch = EmgPipelineConfig(
        fs=1000.0, enable_bandpass=True, notch_strategy="single", notch_freq_hz=50.0,
    )
    assert single_notch.warmup_sample_count(segmented=True) == 1000
    assert single_notch.physical_warmup_seconds == pytest.approx(1.0)

    comb_notch = EmgPipelineConfig(
        fs=1000.0, enable_bandpass=True, notch_strategy="comb", notch_freq_hz=50.0,
    )
    assert comb_notch.warmup_sample_count(segmented=True) == 1000
    assert comb_notch.physical_warmup_seconds == pytest.approx(1.0)

    for norm in ("scale", "zscore"):
        norm_cfg = EmgPipelineConfig(
            fs=1000.0, enable_bandpass=True, notch_strategy="none", normalize_mode=norm,
        )
        assert norm_cfg.output_unit == "dimensionless"
        assert norm_cfg.voltage_scale_to_v is None
        assert norm_cfg.signal_stage == "filtered"
        pipe = EmgPipeline(norm_cfg, segmented=True)
        assert pipe.output_unit == "dimensionless"
        assert pipe.voltage_scale_to_v is None
        assert pipe.signal_stage == "filtered"


# ---------------------------------------------------------------------------
# 6. Layer-1 Stable Segments & Layer-2 DEC-032/033 Sliding 200 ms Raw-Slot Support
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hw_fs", "expected_w", "expected_m"),
    [(250, 50, 2), (500, 100, 5), (1000, 200, 10), (1200, 240, 12), (2000, 400, 20)],
)
def test_dec032_raw_slot_window_params_table(
    hw_fs: int, expected_w: int, expected_m: int,
) -> None:
    assert raw_slot_window_params(hw_fs) == (expected_w, expected_m)


def test_dec032_1000hz_miss_10_passes_miss_11_fails_and_dense_interp_caught() -> None:
    """1000 Hz: 10 missing slots per 200 ms pass, 11 fail; 'miss 5 every 10 slots' passes Layer-1
    (0x18 == 0) yet is 100% rejected by Layer-2 DEC-032 raw-slot support.
    """
    # Exact threshold on a single 200 ms window [0, 200)
    assert valid_raw_slot_ranges(0, 200, [(10, 15), (100, 105)], 200, 10) == [(0, 200)]
    assert valid_raw_slot_ranges(0, 200, [(10, 15), (100, 106)], 200, 10) == []

    # Anti-loophole: 1.0 s @ 1000 Hz, missing 5 of every 10 slots (interpolated 0x01, no 0x18)
    n = 1000
    t = np.arange(n, dtype=np.float64) / 1000.0
    status = np.zeros(n, dtype=np.uint8)
    gaps: list[SlotGapInterval] = []
    for base in range(0, n, 10):
        status[base + 5:base + 10] = BIT_DIRECT_INTERPOLATED
        gaps.append(
            SlotGapInterval(
                stream_id=1, start_slot=base + 5, end_slot=base + 10, settled_host_ns=0,
                reason="link_or_late", clock_epoch=0,
                start_s=(base + 5) / 1000.0, end_s=(base + 10) / 1000.0,
            )
        )

    rss = [
        RawSlotSegmentSpec(
            clock_epoch=0, stream_id=1, hardware_sample_rate_hz=1000.0,
            start_slot=0, end_slot=n, start_s=0.0, end_s=1.0,
        )
    ]
    report = evaluate_raw_slot_support(t, status, 1000.0, rss, gaps)
    # Layer-1 sees 1.0 s stable (no 0x08/0x10 bit set)
    assert report.stable_usable_seconds == pytest.approx(1.0)
    assert report.max_contiguous_stable_seconds == pytest.approx(1.0)
    # Layer-2 rejects ALL 200 ms windows (each misses 100 > 10 raw slots!)
    assert report.raw_supported_usable_seconds == 0.0
    assert report.raw_supported_200ms_windows == 0
    assert report.rejected_by_raw_slot_seconds == pytest.approx(1.0)


def test_dec033_long_segment_local_excess_splits_and_preserves_good_subsegments() -> None:
    """1.0 s segment with concentrated 12-slot loss in [450, 462) splits into [0, 460) & [452, 1000)
    without discarding good prefix/suffix or letting whole-second average pass the bad core.
    """
    n = 1000
    t = np.arange(n, dtype=np.float64) / 1000.0
    status = np.zeros(n, dtype=np.uint8)
    rss = [
        RawSlotSegmentSpec(
            clock_epoch=0, stream_id=1, hardware_sample_rate_hz=1000.0,
            start_slot=0, end_slot=n, start_s=0.0, end_s=1.0,
        )
    ]
    gaps = [
        SlotGapInterval(
            stream_id=1, start_slot=450, end_slot=462, settled_host_ns=0,
            reason="link_or_late", clock_epoch=0, start_s=0.450, end_s=0.462,
        )
    ]
    report = evaluate_raw_slot_support(t, status, 1000.0, rss, gaps)
    assert report.stable_usable_seconds == pytest.approx(1.0)
    assert [(s.start_row, s.end_row) for s in report.supported_segments] == [
        (0, 460),
        (452, 1000),
    ]
    # Cross-rate mapping test: 1000 Hz hardware -> 500 Hz standardized grid
    t_500 = np.arange(500, dtype=np.float64) / 500.0
    status_500 = np.zeros(500, dtype=np.uint8)
    report_500 = evaluate_raw_slot_support(t_500, status_500, 500.0, rss, gaps)
    assert [(s.start_row, s.end_row) for s in report_500.supported_segments] == [
        (0, 230),
        (226, 500),
    ]


def test_valid_raw_slot_ranges_matches_brute_force_prefix_sum_on_100_random_cases() -> None:
    """Randomized property test proving exact equivalence with O(N) prefix-sum oracle."""
    rng = np.random.default_rng(20261223)
    for _ in range(100):
        start_slot = int(rng.integers(0, 500))
        length = int(rng.integers(150, 1500))
        end_slot = start_slot + length
        window_slots = int(rng.choice([50, 100, 200, 240]))
        max_missing = int(math.floor(0.05 * window_slots))
        n_gaps = int(rng.integers(0, 25))
        intervals: list[tuple[int, int]] = []
        for _g in range(n_gaps):
            a = int(rng.integers(start_slot - 20, end_slot + 20))
            b = a + int(rng.integers(1, 18))
            intervals.append((a, b))

        fast = valid_raw_slot_ranges(start_slot, end_slot, intervals, window_slots, max_missing)
        oracle = _brute_force_valid_slot_ranges(
            start_slot, end_slot, intervals, window_slots, max_missing,
        )
        assert fast == oracle


def test_layer1_stable_segments_break_on_epoch_step_edit_and_discrete_trials() -> None:
    fs = 500.0
    t0 = np.arange(300) / fs
    t1 = 2.0 + np.arange(200) / fs
    times = np.concatenate([t0, t1])
    epochs = np.concatenate([np.zeros(300, dtype=np.int64), np.ones(200, dtype=np.int64)])
    status = np.zeros(500, dtype=np.uint8)
    status[300] = BIT_AFTER_EPOCH_BREAK
    status[140:150] = BIT_DROPOUT_FILL | BIT_FILTER_WARMUP  # bitwise union counted once

    segs = extract_stable_segments(
        times, status, fs, clock_epochs=epochs, edit_segment_start_rows=[400],
    )
    # [0, 140) (140 >= 100), [150, 300) (150 >= 100), [300, 400) (100 >= 100), [400, 500) (100)
    assert [(s.start_row, s.end_row, s.clock_epoch) for s in segs] == [
        (0, 140, 0),
        (150, 300, 0),
        (300, 400, 1),
        (400, 500, 1),
    ]
    summary = summarize_stable_segments(
        times, status, fs, clock_epochs=epochs, edit_segment_start_rows=[400],
    )
    assert summary.unstable_union_rows == 10
    assert summary.stable_usable_seconds == pytest.approx(490 / fs)
    assert summary.max_contiguous_stable_seconds == pytest.approx(150 / fs)
    assert summary.stable_200ms_windows == (140 - 100 + 1) + (150 - 100 + 1) + 1 + 1

    # Discrete trial truncation never bridges across two trials
    trial_segs = extract_stable_segments(
        t0, np.zeros(300, dtype=np.uint8), fs, trial_intervals=[(0.0, 0.24), (0.30, 0.56)],
    )
    assert [(s.start_row, s.end_row) for s in trial_segs] == [(0, 120), (150, 280)]
