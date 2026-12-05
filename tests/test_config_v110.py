"""Standardized EMG defaults, legacy configuration, and session lock coverage."""

from dataclasses import asdict, replace

import pytest

from emg_client.config import AppConfig, ConfigValidationError, EmgConfig, EmgResamplerConfig
from emg_client.config.models import LOCKED_SESSION_EMG_FIELDS, changed_locked_session_emg_fields
from emg_client.emg.contracts import validate_sample_rate_hz
from emg_client.emg.filter_config import EmgPipelineConfig


def test_research_defaults_and_ipc_round_trip() -> None:
    default = EmgConfig()
    assert default.sample_rate_hz == 1000
    assert default.effective_sample_rate_hz == 500
    bandpass = (default.bandpass_low_hz, default.bandpass_high_hz, default.bandpass_order)
    assert bandpass == (20, 200, 4)
    assert not default.enable_notch and default.notch_strategy == "none"
    assert default.segment_reset_mode == "steady_init"
    assert default.rate_window_seconds == 0.5
    assert asdict(default.resampler) == {
        "enabled": True, "algorithm": "grid_polyphase_fir", "target_sample_rate_hz": 500,
        "allow_static_upsampling": False, "n_half": 12, "kaiser_beta": 7.0, "cutoff_ratio": 0.45,
        "max_interp_gap_ms": 5.0, "filter_reset_gap_ms": 10.0, "prefill_mode": "linear",
    }
    restored = EmgConfig(**asdict(default))
    restored.validate()
    assert isinstance(restored.resampler, EmgResamplerConfig)
    assert restored == default


@pytest.mark.parametrize("strategy", [None, "comb", "single", "none"])
def test_legacy_config_preserves_notch_and_clamps_cutoff(tmp_path, caplog, strategy) -> None:
    config = tmp_path / "legacy.json"
    config.write_text(
        '{"emg":{"sample_rate_hz":2000,"bandpass_high_hz":450,'
        '"enable_notch":true,"notch_strategy":'
        + ('null' if strategy is None else f'"{strategy}"') + '}}',
        encoding="utf-8",
    )
    with caplog.at_level("INFO"):
        emg = AppConfig.load_json(config).emg
    assert emg.sample_rate_hz == 2000
    assert emg.resampler == EmgResamplerConfig()
    assert emg.bandpass_high_hz == 200
    assert emg.enable_notch and emg.notch_strategy == strategy
    assert EmgPipelineConfig.from_emg_config(emg).notch_strategy == (strategy or "comb")
    log, = caplog.records
    assert (log.old_high_hz, log.new_high_hz, log.target_sample_rate_hz) == (450, 200, 500)


def test_legacy_notch_boolean_without_strategy_stays_enabled() -> None:
    emg = AppConfig.from_dict({"emg": {"enable_notch": True}}).emg
    assert EmgPipelineConfig.from_emg_config(emg).notch_strategy == "comb"


def test_old_explicit_notch_above_500_hz_grid_uses_hardware_rate() -> None:
    emg = AppConfig.from_dict({"emg": {
        "sample_rate_hz": 2000, "bandpass_low_hz": 100, "bandpass_high_hz": 450,
        "notch_strategy": "single", "enable_notch": True, "notch_freq_hz": 300,
    }}).emg
    assert not emg.resampler.enabled
    assert emg.effective_sample_rate_hz == 2000
    assert emg.bandpass_high_hz == 450 and emg.notch_freq_hz == 300


def test_effective_nyquist_and_static_upsampling() -> None:
    EmgConfig(
        bandpass_high_hz=40, resampler=EmgResamplerConfig(target_sample_rate_hz=100),
    ).validate()
    with pytest.raises(ConfigValidationError, match="Nyquist"):
        EmgConfig(bandpass_high_hz=246).validate()
    passthrough = EmgConfig(bandpass_high_hz=450, resampler=EmgResamplerConfig(enabled=False))
    passthrough.validate()
    with pytest.raises(ConfigValidationError, match="allow_static_upsampling"):
        EmgConfig(resampler=EmgResamplerConfig(target_sample_rate_hz=1500)).validate()
    EmgConfig(
        resampler=EmgResamplerConfig(target_sample_rate_hz=1500, allow_static_upsampling=True),
    ).validate()
    with pytest.raises(ValueError, match="between 50 and 4000"):
        validate_sample_rate_hz(49)
    with pytest.raises(ValueError, match="between 50 and 4000"):
        validate_sample_rate_hz(4001)


@pytest.mark.parametrize(("field", "value"), [
    ("target_sample_rate_hz", 500.0), ("target_sample_rate_hz", 19),
    ("target_sample_rate_hz", 4001), ("n_half", True),
    ("kaiser_beta", float("nan")), ("cutoff_ratio", 0.35), ("prefill_mode", "pchip"),
    ("max_interp_gap_ms", 8.1), ("filter_reset_gap_ms", 1.9), ("enabled", "false"),
])
def test_invalid_resampler_setting(field, value) -> None:
    with pytest.raises(ConfigValidationError):
        EmgConfig(resampler=EmgResamplerConfig(**{field: value})).validate()


def test_session_lock_diffs_only_core_fields() -> None:
    before = EmgConfig()
    after = replace(
        before, source_kind="ble", sample_rate_hz=2000, tick_unit="us", target_device_id="device",
        rate_window_seconds=1.0, reorder_window_seconds=0.2,
        resampler=replace(
            before.resampler, enabled=False, algorithm="other", target_sample_rate_hz=800,
            allow_static_upsampling=True, n_half=16, kaiser_beta=8.0, cutoff_ratio=0.48,
            max_interp_gap_ms=4.0, filter_reset_gap_ms=20.0,
        ),
    )
    assert changed_locked_session_emg_fields(before, after) == LOCKED_SESSION_EMG_FIELDS
    filters_only = replace(before, bandpass_high_hz=180, enable_notch=True, notch_strategy="single")
    assert changed_locked_session_emg_fields(before, filters_only) == ()
