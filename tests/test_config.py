"""Unit tests for configuration models and JSON serialization/validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from emg_client.config import (
    AppConfig,
    ConfigValidationError,
    DiscreteCollectionConfig,
    EmgConfig,
    EmgResamplerConfig,
    VisionConfig,
)


def test_default_app_config_validates_and_roundtrips(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.validate()
    assert cfg.emg.sample_rate_hz == 1000
    assert cfg.emg.resampler.target_sample_rate_hz == 1000
    assert cfg.emg.bandpass_low_hz == 20.0
    assert cfg.emg.bandpass_high_hz == 450.0
    assert cfg.emg.channels == 16
    assert cfg.vision.target_fps == 30
    assert cfg.vision.record_raw_video is False
    assert cfg.vision.offline_full_frame_backfill is False
    assert cfg.vision.camera_id == "cam0"
    assert cfg.discrete.sub_mode == "fast_transition"
    assert cfg.gui.theme == "light"
    assert cfg.gui.waveform_refresh_hz == 30
    assert cfg.gui.preview_unthrottled is False
    assert cfg.cloud.base_url == "https://oemg.ruansilver.com/api/v1"
    example = Path(__file__).resolve().parents[1] / "config/example.json"
    assert AppConfig.load_json(example).cloud.base_url == cfg.cloud.base_url
    assert cfg.cloud.source == "desktop"
    assert cfg.collection_mode == "continuous"
    assert cfg.emg_only_auto_resume_on_disconnect is False

    json_path = tmp_path / "config.json"
    cfg.save_json(json_path)
    loaded = AppConfig.load_json(json_path)
    assert loaded.to_dict() == cfg.to_dict()


@pytest.mark.parametrize("sample_rate_hz", [50, 100, 1000, 1500, 2000, 4000])
def test_emg_sample_rate_50_to_4000_accepted(sample_rate_hz: int) -> None:
    resampler = EmgResamplerConfig(
        target_sample_rate_hz=min(1000, sample_rate_hz),
    )
    high = min(450.0, resampler.target_sample_rate_hz / 2.0 - 5.0)
    low = min(20.0, max(0.1, round(high * 0.1, 1)))
    cfg = EmgConfig(
        sample_rate_hz=sample_rate_hz,
        bandpass_low_hz=low,
        bandpass_high_hz=high,
        resampler=resampler,
    )
    cfg.validate()


@pytest.mark.parametrize("bad_rate", [0, 49, 4001, 8000])
def test_emg_sample_rate_out_of_bounds_rejected(bad_rate: int) -> None:
    cfg = EmgConfig(sample_rate_hz=bad_rate)
    with pytest.raises(ConfigValidationError):
        cfg.validate()


@pytest.mark.parametrize("fps", [15, 24, 30, 60, 90, 120])
def test_vision_fps_15_to_120_accepted(fps: int) -> None:
    cfg = VisionConfig(target_fps=fps)
    cfg.validate()


@pytest.mark.parametrize("bad_fps", [0, 14, 121, 240])
def test_vision_fps_out_of_bounds_rejected(bad_fps: int) -> None:
    cfg = VisionConfig(target_fps=bad_fps)
    with pytest.raises(ConfigValidationError):
        cfg.validate()


def test_discrete_dual_sub_modes_and_bounds() -> None:
    fast = DiscreteCollectionConfig(sub_mode="fast_transition")
    fast.validate()
    assert fast.max_schedulable_actions == 46

    fixed = DiscreteCollectionConfig(sub_mode="fixed_window")
    fixed.validate()
    assert fixed.max_schedulable_actions == 49

    long_fast = DiscreteCollectionConfig(
        sub_mode="fast_transition",
        max_session_duration_sec=1800,
        max_actions_per_session=276,
    )
    long_fast.validate()

    long_fixed = DiscreteCollectionConfig(
        sub_mode="fixed_window",
        max_session_duration_sec=1800,
        max_actions_per_session=299,
    )
    long_fixed.validate()

    with pytest.raises(ConfigValidationError):
        DiscreteCollectionConfig(sub_mode="invalid_mode").validate()

    with pytest.raises(ConfigValidationError):
        DiscreteCollectionConfig(max_actions_per_session=47).validate()

    with pytest.raises(ConfigValidationError):
        DiscreteCollectionConfig(max_session_duration_sec=1801).validate()
