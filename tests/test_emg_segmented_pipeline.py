from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from emg_client.config.models import AppConfig, ConfigValidationError, EmgConfig, EmgResamplerConfig
from emg_client.emg import quality_status
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.stages import EmgStage

DIRECT = quality_status.BIT_DIRECT_INTERPOLATED
FIR = quality_status.BIT_FIR_INTERP_INFLUENCED
IIR = quality_status.BIT_IIR_INTERP_INFLUENCED
HOLE = quality_status.BIT_DROPOUT_FILL
WARMUP = quality_status.BIT_FILTER_WARMUP
RATE = quality_status.BIT_RATE_DEGRADED
EPOCH = quality_status.BIT_AFTER_EPOCH_BREAK


def _config(**changes: object) -> EmgPipelineConfig:
    return EmgPipelineConfig(fs=500, highcut_hz=200, notch_strategy="none").with_changes(**changes)


def _data(count: int) -> np.ndarray:
    offsets = np.linspace(-600.0, 600.0, 16)
    rows = np.arange(count, dtype=np.float64)[:, None]
    return offsets + 9.0 * np.sin(rows * (np.arange(16) + 1) / 4.0)


class _CountingStage(EmgStage):
    def __init__(self) -> None:
        super().__init__("counting")
        self.reset_count = 0
        self.samples_seen = 0

    def reset(self) -> None:
        self.reset_count += 1
        self.samples_seen = 0

    def process_chunk(self, chunk_uv: np.ndarray) -> np.ndarray:
        rows = np.arange(self.samples_seen + 1, self.samples_seen + len(chunk_uv) + 1)
        self.samples_seen += len(chunk_uv)
        return chunk_uv + rows[:, None]


@pytest.mark.parametrize("reset_mode", ["steady_init", "zero"])
def test_discontinuities_match_independent_scipy_segments(reset_mode: str) -> None:
    pipeline = EmgPipeline(_config(segment_reset_mode=reset_mode))
    raw = _data(24)
    raw[7:10] = 1e5
    raw[10:] += 1e3
    raw[14:] -= 2e3
    status = np.zeros(len(raw), dtype=np.uint8)
    status[7:10] = HOLE | DIRECT | FIR | IIR | WARMUP | RATE
    status[14] = EPOCH
    original = status.copy()

    output, quality = pipeline.process_segmented_batch(raw, status, reset_before_indices=(19,))

    expected = np.zeros_like(raw)
    unit_zi = signal.sosfilt_zi(pipeline.full_sos)[:, :, None]
    zero_zi = np.zeros_like(pipeline.full_zi)
    for start, stop in ((0, 7), (10, 14), (14, 19), (19, 24)):
        zi = unit_zi * raw[start] if reset_mode == "steady_init" else zero_zi
        expected[start:stop], _ = signal.sosfilt(pipeline.full_sos, raw[start:stop], axis=0, zi=zi)
    np.testing.assert_allclose(output, expected, atol=1e-12)
    if reset_mode == "steady_init":
        np.testing.assert_allclose(output[[0, 10, 14, 19]], 0.0, atol=1e-10)
    np.testing.assert_array_equal(status, original)
    np.testing.assert_array_equal(quality[7:10], HOLE | RATE)
    assert quality[14] == EPOCH | WARMUP
    assert np.count_nonzero(quality & WARMUP) == 21


def test_dropouts_and_pending_resets_survive_empty_and_fragmented_batches() -> None:
    config = _config(rectify_mode="rms", normalize_mode="zscore")
    stage = _CountingStage()
    pipeline = EmgPipeline(config, extra_stages=(stage,))
    raw = _data(26)
    raw[8:13] = 1e6
    status = np.zeros(len(raw), dtype=np.uint8)
    status[8:13] = HOLE
    status[23] = EPOCH
    reference = EmgPipeline(config, extra_stages=(_CountingStage(),))
    expected, expected_status = reference.process_segmented_batch(
        raw, status, reset_before_indices=(18,),
    )

    chunks = [
        (0, 4, ()), (4, 9, ()), (9, 13, ()), (13, 13, ()),
        (13, 18, (5,)), (18, 18, (0,)), (18, 26, ()),
    ]
    results = [
        pipeline.process_segmented_batch(raw[a:b], status[a:b], reset_before_indices=cuts)
        for a, b, cuts in chunks
    ]
    values, masks = zip(*results, strict=True)
    np.testing.assert_allclose(np.concatenate(values), expected)
    np.testing.assert_array_equal(np.concatenate(masks), expected_status)
    np.testing.assert_array_equal(expected[8:13], 0.0)
    np.testing.assert_allclose(expected[[0, 13, 18, 23]], 1.0)
    assert stage.reset_count == 4


@pytest.mark.parametrize(
    ("changes", "warmup", "tail"),
    [
        ({}, 75, 50),
        ({"notch_strategy": "comb"}, 500, 500),
        ({"notch_strategy": "single"}, 500, 500),
        ({"warmup_seconds": 0.024, "warmup_samples": 500}, 12, 50),
        ({"warmup_samples": 17}, 17, 50),
        ({"enable_bandpass": False, "rectify_mode": "full_wave"}, 0, 0),
        ({"enable_bandpass": False, "rectify_mode": "rms", "rms_window_ms": 160}, 0, 80),
        ({"rectify_mode": "rms", "rms_window_ms": 160, "normalize_mode": "zscore"}, 75, 250),
    ],
)
def test_exact_warmup_and_interpolation_tail_cross_batches(
    changes: dict[str, object], warmup: int, tail: int,
) -> None:
    pipeline = EmgPipeline(_config(**changes), segmented=True)
    assert pipeline.latest_epoch.warmup_samples == warmup
    raw = _data(510)
    input_status = np.zeros(len(raw), dtype=np.uint8)
    input_status[1] = DIRECT
    input_status[3] = FIR | RATE
    input_status[4] = RATE
    output = np.concatenate([
        pipeline.process_segmented_batch(raw[:3], input_status[:3])[1],
        pipeline.process_segmented_batch(raw[3:13], input_status[3:13])[1],
        pipeline.process_segmented_batch(raw[13:], input_status[13:])[1],
    ])
    expected = input_status.copy()
    expected[:warmup] |= WARMUP
    if tail:
        expected[2] |= IIR
        expected[4:4 + tail] |= IIR
    np.testing.assert_array_equal(output, expected)


def test_iir_tail_stops_at_dropouts_and_all_reset_types() -> None:
    pipeline = EmgPipeline(_config(warmup_seconds=0), segmented=True)
    raw = _data(19)
    status = np.zeros(len(raw), dtype=np.uint8)
    status[[0, 5, 9, 13]] = DIRECT
    status[2:4] = HOLE
    status[7] = EPOCH
    result = pipeline.process_segmented_batch(raw[:15], status[:15], reset_before_indices=(11,))[1]
    np.testing.assert_array_equal(np.flatnonzero(result & IIR), [1, 6, 10, 14])
    pipeline.process_segmented_batch(raw[15:15], status[15:15], reset_at_start=True)
    final = pipeline.process_segmented_batch(raw[15:], status[15:])[1]
    np.testing.assert_array_equal(final, 0)


@pytest.mark.parametrize("strategy", ["reset", "preserve_zi", "warm_start"])
def test_hot_update_audits_standardized_rows_and_rewarms(strategy: str) -> None:
    config = _config()
    pipeline = EmgPipeline(config, segmented=True, clock_fn=lambda: 123)
    raw = _data(25)
    status = np.zeros(len(raw), dtype=np.uint8)
    status[2] = HOLE
    status[4] = DIRECT
    pipeline.process_segmented_batch(raw[:6], status[:6])

    event = pipeline.update_config(config.with_changes(
        warmup_seconds=0.010, update_strategy=strategy,
    ))
    assert event == pipeline.latest_epoch
    assert (event.epoch_id, event.applied_mono_ns, event.sample_seq_at_change) == (1, 123, 6)
    assert event.warmup_samples == 5
    assert pipeline.total_samples_processed == 6

    out, quality = pipeline.process_segmented_batch(raw[6:], status[6:])
    np.testing.assert_array_equal(np.flatnonzero(quality & WARMUP), np.arange(5))
    if strategy == "reset":
        assert not np.any(quality & IIR)
        np.testing.assert_allclose(out[0], 0.0, atol=1e-12)
    else:
        assert np.all(quality & IIR)


def test_effective_factory_and_harmonic_edge_compatibility() -> None:
    app = AppConfig(emg=EmgConfig(
        notch_strategy="comb",
        warmup_seconds=0.2,
        segment_reset_mode="zero",
        bandpass_high_hz=200.0,
        resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=500),
    ))
    cfg = EmgPipelineConfig.from_emg_config(app.emg, effective_rate=True)
    hardware_cfg = EmgPipelineConfig.from_emg_config(app.emg)
    assert cfg.fs == 500 and hardware_cfg.fs == 1000
    assert cfg.segment_reset_mode == "zero" and cfg.warmup_seconds == 0.2
    assert hardware_cfg.comb_exclude_highcut_edge is False
    assert AppConfig.from_dict(app.to_dict()).emg == app.emg

    pipeline = EmgPipeline(cfg, segmented=True)
    assert pipeline.latest_epoch.warmup_samples == 100
    assert pipeline.notch_stage.harmonic_specs == cfg.comb_harmonic_specs()
    assert pipeline.notch_stage.harmonic_frequencies_hz == (50.0, 100.0, 150.0)
    pipeline.update_config(cfg.with_changes(comb_exclude_highcut_edge=False))
    assert pipeline.notch_stage.harmonic_frequencies_hz == (50.0, 100.0, 150.0, 200.0)
    pipeline.update_config(cfg.with_changes(comb_max_freq_hz=200.0))
    assert pipeline.notch_stage.harmonic_frequencies_hz == (50.0, 100.0, 150.0, 200.0)
    with pytest.raises(ValueError, match="fundamental must be below the excluded highcut"):
        cfg.with_changes(notch_freq_hz=200)
    legacy = EmgPipeline(EmgPipelineConfig.from_dict({}))
    assert legacy.notch_stage.harmonic_frequencies_hz[-1] == 450.0
    assert legacy.latest_epoch.warmup_samples == 500

    default_1to1 = EmgConfig()
    assert EmgPipelineConfig.from_emg_config(default_1to1, effective_rate=True).fs == 1000
    with pytest.raises(ConfigValidationError, match="sample_rate_hz must be between 50 and 4000"):
        EmgConfig(sample_rate_hz=49).validate()
    with pytest.raises(ConfigValidationError, match="warmup_seconds"):
        EmgConfig(warmup_seconds=1e308).validate()


def test_invalid_segmented_input_leaves_stream_untouched() -> None:
    pipeline = EmgPipeline(_config(), segmented=True)
    raw = _data(3)
    status = np.zeros(len(raw), dtype=np.uint8)
    with pytest.raises(ValueError, match="status_mask"):
        pipeline.process_segmented_batch(raw, status.astype(np.int64))
    with pytest.raises(ValueError, match="reset_before_indices"):
        pipeline.process_segmented_batch(raw, status, reset_before_indices=(4,))
    assert pipeline.total_samples_processed == 0
    assert pipeline.warmup_remaining == 75
