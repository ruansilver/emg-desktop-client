"""Unit tests for S004: real-time EMG preprocessing pipeline (1000-2000Hz) and hot reload."""

from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from emg_client.config.models import EmgConfig
from emg_client.emg import (
    EMG_CHANNEL_COUNT,
    BandpassStage,
    EmgBatch,
    EmgPipeline,
    EmgPipelineConfig,
    EmgStage,
    MockEmgSource,
    NormalizeStage,
    NotchStage,
    RectifyStage,
)

ANDROID_CPP_DIR = (
    Path("/mnt/ext_drive/workspace/Your WorkSpace/wristbandDataSys/androidDev")
    / "EMGCollector/app/src/main/cpp"
)
ANDROID_MAX_SECTIONS = 40
EMG_FILTER_SUCCESS = 0
EMG_FILTER_ERROR_CAPACITY = -2


class _NativeSOSSection(ctypes.Structure):
    _fields_ = [
        ("b0", ctypes.c_double),
        ("b1", ctypes.c_double),
        ("b2", ctypes.c_double),
        ("a0", ctypes.c_double),
        ("a1", ctypes.c_double),
        ("a2", ctypes.c_double),
    ]


class _NativeFilterState(ctypes.Structure):
    _fields_ = [
        ("z1", ctypes.c_double),
        ("z2", ctypes.c_double),
    ]


class _NativeEMGFilter(ctypes.Structure):
    _fields_ = [
        ("sections", _NativeSOSSection * ANDROID_MAX_SECTIONS),
        ("num_sections", ctypes.c_int),
        ("states", (_NativeFilterState * ANDROID_MAX_SECTIONS) * EMG_CHANNEL_COUNT),
        ("num_channels", ctypes.c_int),
        ("scale_factor", ctypes.c_double),
        ("use_normalization", ctypes.c_int),
    ]


def _compile_readonly_android_c99_library(tmp_path: Path) -> ctypes.CDLL | None:
    """Compile Android C99 filter sources into `tmp_path` without touching the read-only repo."""
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None or not ANDROID_CPP_DIR.is_dir():
        return None

    so_path = tmp_path / "libemg_filter_test.so"
    cmd = [
        compiler,
        "-std=c99",
        "-O2",
        "-shared",
        "-fPIC",
        "-I",
        str(ANDROID_CPP_DIR),
        str(ANDROID_CPP_DIR / "emg_filter.c"),
        str(ANDROID_CPP_DIR / "filter_design.c"),
        "-lm",
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))

    lib.design_butterworth_bandpass.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(_NativeSOSSection),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.design_butterworth_bandpass.restype = ctypes.c_int

    lib.design_full_filter.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(_NativeSOSSection),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.design_full_filter.restype = ctypes.c_int

    lib.emg_filter_init.argtypes = [
        ctypes.POINTER(_NativeEMGFilter),
        ctypes.POINTER(_NativeSOSSection),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.emg_filter_init.restype = ctypes.c_int

    lib.emg_filter_process.argtypes = [
        ctypes.POINTER(_NativeEMGFilter),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.emg_filter_process.restype = ctypes.c_int
    return lib


def _c99_reference_df2t_double(
    sos: np.ndarray,
    samples: np.ndarray,
    *,
    use_normalization: bool = False,
    scale_factor: float = 100.0,
) -> np.ndarray:
    """Double-precision emulation of `emg_filter.c:filter_sample` (Direct Form II Transposed)."""
    n_samples, n_channels = samples.shape
    n_sections = sos.shape[0]
    z1 = np.zeros((n_sections, n_channels), dtype=np.float64)
    z2 = np.zeros((n_sections, n_channels), dtype=np.float64)
    out = np.zeros((n_samples, n_channels), dtype=np.float64)

    for idx in range(n_samples):
        y = samples[idx].astype(np.float64, copy=True)
        for sec in range(n_sections):
            b0, b1, b2, _a0, a1, a2 = sos[sec]
            y_sec = (b0 * y) + z1[sec]
            next_z1 = (b1 * y) - (a1 * y_sec) + z2[sec]
            next_z2 = (b2 * y) - (a2 * y_sec)
            z1[sec] = next_z1
            z2[sec] = next_z2
            y = y_sec
        if use_normalization and scale_factor != 0.0:
            y = y / scale_factor
        out[idx] = y
    return out


def test_default_1000hz_equivalence_with_android_c99(tmp_path: Path) -> None:
    """Verify < 1e-10 SOS and double-precision output equivalence with Android C99 filter."""
    pipeline = EmgPipeline(EmgPipelineConfig())
    assert pipeline.total_sos_sections == 40
    assert pipeline.bandpass_stage.num_sections == 4
    assert pipeline.notch_stage.num_sections == 36
    assert pipeline.notch_stage.harmonic_frequencies_hz == (
        50.0,
        100.0,
        150.0,
        200.0,
        250.0,
        300.0,
        350.0,
        400.0,
        450.0,
    )

    rng = np.random.default_rng(20260410)
    sample_count = 1000
    t_s = np.arange(sample_count, dtype=np.float64) / 1000.0
    base_signal = (
        0.5 * np.sin(2.0 * math.pi * 10.0 * t_s)
        + 0.9 * np.sin(2.0 * math.pi * 50.0 * t_s)
        + 0.2 * np.sin(2.0 * math.pi * 120.0 * t_s)
        + 0.05 * rng.standard_normal(sample_count)
    ).astype(np.float32)

    samples_f32 = np.zeros((sample_count, EMG_CHANNEL_COUNT), dtype=np.float32)
    for ch in range(EMG_CHANNEL_COUNT):
        samples_f32[:, ch] = base_signal * (1.0 + (ch * 0.01))
    samples_f64 = samples_f32.astype(np.float64)

    # Pure double-precision DF2T reference equivalence (< 1e-10)
    pipeline_out = pipeline.process_array(samples_f64)
    df2t_ref_out = _c99_reference_df2t_double(pipeline.full_sos, samples_f64)
    double_diff = float(np.max(np.abs(pipeline_out - df2t_ref_out)))
    assert double_diff < 1e-10, f"Double-precision output diff {double_diff} >= 1e-10"

    # Host-compiled Android C99 shared library verification (when available)
    lib = _compile_readonly_android_c99_library(tmp_path)
    if lib is not None:
        native_sections = (_NativeSOSSection * ANDROID_MAX_SECTIONS)()
        native_count = ctypes.c_int()
        status = lib.design_full_filter(
            1000.0,
            20.0,
            450.0,
            4,
            50.0,
            4.0,
            4,
            1.0,
            native_sections,
            ctypes.byref(native_count),
        )
        assert status == EMG_FILTER_SUCCESS
        assert native_count.value == 40

        c_sos = np.array(
            [
                [
                    native_sections[i].b0,
                    native_sections[i].b1,
                    native_sections[i].b2,
                    native_sections[i].a0,
                    native_sections[i].a1,
                    native_sections[i].a2,
                ]
                for i in range(native_count.value)
            ],
            dtype=np.float64,
        )
        sos_diff = float(np.max(np.abs(pipeline.full_sos - c_sos)))
        assert sos_diff < 1e-10, f"SOS coefficient diff vs C99 {sos_diff} >= 1e-10"

        native_filter = _NativeEMGFilter()
        init_status = lib.emg_filter_init(
            ctypes.byref(native_filter),
            native_sections,
            native_count.value,
            EMG_CHANNEL_COUNT,
            0,
            100.0,
        )
        assert init_status == EMG_FILTER_SUCCESS

        c_outputs = np.zeros_like(samples_f64)
        in_row = (ctypes.c_float * EMG_CHANNEL_COUNT)()
        out_row = (ctypes.c_float * EMG_CHANNEL_COUNT)()
        for idx in range(sample_count):
            for ch in range(EMG_CHANNEL_COUNT):
                in_row[ch] = float(samples_f32[idx, ch])
            proc_status = lib.emg_filter_process(
                ctypes.byref(native_filter),
                in_row,
                out_row,
                EMG_CHANNEL_COUNT,
            )
            assert proc_status == EMG_FILTER_SUCCESS
            for ch in range(EMG_CHANNEL_COUNT):
                c_outputs[idx, ch] = out_row[ch]

        # Compare float32-cast pipeline output against C99 float output (< 1e-8)
        pipeline_f32_cast = pipeline_out.astype(np.float32).astype(np.float64)
        f32_diff = float(np.max(np.abs(c_outputs - pipeline_f32_cast)))
        assert f32_diff < 1e-8, f"Float32 quantized output diff vs C99 {f32_diff} >= 1e-8"


def test_channel_isolation_and_comb_harmonic_attenuation_1000hz() -> None:
    """Verify zero cross-channel leakage (< 1e-12) and > 20dB attenuation at 50..450Hz."""
    pipeline = EmgPipeline(EmgPipelineConfig(fs=1000.0))

    # Channel isolation check: excite only channel 0
    samples = np.zeros((512, EMG_CHANNEL_COUNT), dtype=np.float64)
    t_s = np.arange(512, dtype=np.float64) / 1000.0
    samples[:, 0] = np.sin(2.0 * math.pi * 80.0 * t_s)
    out = pipeline.process_array(samples)
    max_leak = float(np.max(np.abs(out[:, 1:])))
    assert max_leak < 1e-12

    # All 9 comb harmonics (50..450 Hz) must be attenuated by > 20 dB
    duration_samples = 4000
    t_long = np.arange(duration_samples, dtype=np.float64) / 1000.0
    for freq in (50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0):
        pipeline.reset()
        test_in = np.zeros((duration_samples, EMG_CHANNEL_COUNT), dtype=np.float64)
        sine = np.sin(2.0 * math.pi * freq * t_long)
        test_in[:, 0] = sine
        test_out = pipeline.process_array(test_in)
        settled = test_out[1000:, 0]
        in_rms = float(np.sqrt(np.mean(np.square(sine[1000:]))))
        out_rms = float(np.sqrt(np.mean(np.square(settled))))
        attenuation_db = 20.0 * math.log10(max(out_rms / in_rms, 1e-15))
        assert attenuation_db < -20.0, (
            f"Harmonic {freq}Hz attenuation {attenuation_db:.2f}dB >= -20dB"
        )


def test_break_40_section_limit_at_2000hz_high_order(tmp_path: Path) -> None:
    """Verify >40 SOS sections (up to 84 sections at 2000Hz order=8 comb 50..950Hz) run stably."""
    # 1. Confirm Android C99 rejects >40 sections with EMG_FILTER_ERROR_CAPACITY (-2)
    lib = _compile_readonly_android_c99_library(tmp_path)
    if lib is not None:
        native_filter = _NativeEMGFilter()
        dummy_sections = (_NativeSOSSection * 44)()
        status = lib.emg_filter_init(
            ctypes.byref(native_filter),
            dummy_sections,
            44,
            EMG_CHANNEL_COUNT,
            0,
            100.0,
        )
        assert status == EMG_FILTER_ERROR_CAPACITY

    # 2. Verify 84-section configuration (fs=2000Hz, order=8, comb 50..950Hz)
    cfg_2000 = EmgPipelineConfig(
        fs=2000.0,
        lowcut_hz=20.0,
        highcut_hz=350.0,
        bandpass_order=8,
        notch_strategy="comb",
        notch_freq_hz=50.0,
        notch_bandwidth_hz=4.0,
        notch_order=4,
        comb_max_freq_hz=950.0,
    )
    pipeline = EmgPipeline(cfg_2000)
    assert len(pipeline.notch_stage.harmonic_frequencies_hz) == 19
    assert pipeline.notch_stage.harmonic_frequencies_hz[0] == 50.0
    assert pipeline.notch_stage.harmonic_frequencies_hz[-1] == 950.0
    assert pipeline.total_sos_sections == 8 + 19 * 4 == 84

    # Frequency response check across DC (0Hz), powerline (50/150/950Hz), high-freq (480Hz), 80Hz
    freqs_to_check = [0.0, 50.0, 80.0, 150.0, 480.0, 950.0]
    _, h = signal.sosfreqz(pipeline.full_sos, worN=freqs_to_check, fs=2000.0)
    gain_db = {
        f: float(20.0 * np.log10(max(abs(resp), 1e-15)))
        for f, resp in zip(freqs_to_check, h, strict=True)
    }
    # Relative to 80Hz passband carrier, all unwanted components are attenuated > 20 dB
    passband_80_db = gain_db[80.0]
    assert gain_db[0.0] - passband_80_db < -20.0
    assert gain_db[50.0] - passband_80_db < -20.0
    assert gain_db[150.0] - passband_80_db < -20.0
    assert gain_db[480.0] - passband_80_db < -20.0
    assert gain_db[950.0] - passband_80_db < -20.0

    # Time-domain verification with multi-component synthetic signal at 2000 Hz
    n_samples = 6000
    t_s = np.arange(n_samples, dtype=np.float64) / 2000.0
    carrier_80 = 250.0 * np.sin(2.0 * math.pi * 80.0 * t_s)
    interf_50 = 100.0 * np.sin(2.0 * math.pi * 50.0 * t_s)
    interf_150 = 40.0 * np.sin(2.0 * math.pi * 150.0 * t_s)
    interf_480 = 60.0 * np.sin(2.0 * math.pi * 480.0 * t_s)
    dc_offset = 120.0

    composite = np.tile(
        (dc_offset + carrier_80 + interf_50 + interf_150 + interf_480)[:, np.newaxis],
        (1, EMG_CHANNEL_COUNT),
    )
    filtered = pipeline.process_array(composite)
    assert not np.any(np.isnan(filtered))
    assert not np.any(np.isinf(filtered))

    settled = filtered[2000:, 0]
    # DC offset must be near zero
    assert abs(float(np.mean(settled))) < 1.0
    # FFT spectral check on settled segment (4000 samples @ 2000Hz => 0.5Hz resolution)
    spectrum = np.abs(np.fft.rfft(settled)) / (len(settled) / 2.0)
    fft_freqs = np.fft.rfftfreq(len(settled), d=1.0 / 2000.0)
    idx_80 = int(np.argmin(np.abs(fft_freqs - 80.0)))
    idx_50 = int(np.argmin(np.abs(fft_freqs - 50.0)))
    idx_150 = int(np.argmin(np.abs(fft_freqs - 150.0)))
    idx_480 = int(np.argmin(np.abs(fft_freqs - 480.0)))

    assert spectrum[idx_80] > 20.0  # 80Hz physiological base passes strongly
    assert 20.0 * math.log10(max(spectrum[idx_50] / 100.0, 1e-15)) < -20.0
    assert 20.0 * math.log10(max(spectrum[idx_150] / 40.0, 1e-15)) < -20.0
    assert 20.0 * math.log10(max(spectrum[idx_480] / 60.0, 1e-15)) < -20.0


def test_nyquist_validation_and_sample_rate_linkage() -> None:
    """Verify Nyquist safety boundary checks and `with_sample_rate(fs)` dynamic clamping."""
    # Out-of-bounds fs
    with pytest.raises(ValueError, match="fs must be within"):
        EmgPipelineConfig(fs=19.0, lowcut_hz=0.5, highcut_hz=4.0, notch_strategy="none")
    assert (
        EmgPipelineConfig(fs=20.0, lowcut_hz=0.5, highcut_hz=5.0, notch_strategy="none").fs
        == 20.0
    )
    assert EmgPipelineConfig(fs=100.0, highcut_hz=40.0, notch_strategy="none").fs == 100.0
    assert EmgPipelineConfig(fs=4000.0, highcut_hz=1995.0, notch_strategy="none").fs == 4000.0
    with pytest.raises(ValueError, match="fs must be within"):
        EmgPipelineConfig(fs=4001.0)

    # highcut exceeding fs/2 - nyquist_margin_hz (1000/2 - 5 = 495 Hz)
    with pytest.raises(ValueError, match="Bandpass edges must satisfy"):
        EmgPipelineConfig(fs=1000.0, lowcut_hz=20.0, highcut_hz=498.0, nyquist_margin_hz=5.0)

    # lowcut >= highcut
    with pytest.raises(ValueError, match="Bandpass edges must satisfy"):
        EmgPipelineConfig(fs=1000.0, lowcut_hz=300.0, highcut_hz=200.0)

    # Valid at 2000Hz (highcut=900Hz <= 995Hz), clamped safely when switching down to 1000Hz
    cfg_2k = EmgPipelineConfig(fs=2000.0, lowcut_hz=20.0, highcut_hz=900.0)
    cfg_1k = cfg_2k.with_sample_rate(1000.0, clamp_highcut=True)
    assert cfg_1k.fs == 1000.0
    assert cfg_1k.highcut_hz == 495.0

    with pytest.raises(ValueError, match="Bandpass edges must satisfy"):
        cfg_2k.with_sample_rate(1000.0, clamp_highcut=False)

    # EmgConfig conversion check
    app_emg_cfg = EmgConfig(sample_rate_hz=2000, bandpass_low_hz=25.0, bandpass_high_hz=450.0)
    from_app = EmgPipelineConfig.from_emg_config(app_emg_cfg)
    assert from_app.fs == 2000.0
    assert from_app.lowcut_hz == 25.0


def test_notch_q_vs_bandwidth_modes_and_pluggable_stages() -> None:
    """Verify `notch_q` and `notch_bandwidth` both work, plus Rectify/Normalize/Custom stages."""
    # 1. Verify notch_q is live (not a dead control as in Android)
    cfg_narrow_q = EmgPipelineConfig(
        fs=1000.0,
        enable_bandpass=False,
        notch_strategy="single",
        notch_freq_hz=50.0,
        notch_width_mode="q",
        notch_q=50.0,  # bw = 50 / 50 = 1.0 Hz
    )
    cfg_wide_q = EmgPipelineConfig(
        fs=1000.0,
        enable_bandpass=False,
        notch_strategy="single",
        notch_freq_hz=50.0,
        notch_width_mode="q",
        notch_q=5.0,  # bw = 50 / 5 = 10.0 Hz
    )
    p_narrow = EmgPipeline(cfg_narrow_q)
    p_wide = EmgPipeline(cfg_wide_q)

    # At 53 Hz (3 Hz from 50 Hz), wide Q=5 (bw=10Hz) attenuates much more than narrow Q=50 (bw=1Hz)
    _, h_narrow = signal.sosfreqz(p_narrow.full_sos, worN=[53.0], fs=1000.0)
    _, h_wide = signal.sosfreqz(p_wide.full_sos, worN=[53.0], fs=1000.0)
    assert abs(h_wide[0]) < abs(h_narrow[0]) * 0.25

    # In comb + q mode, harmonic bandwidth scales as f_k / Q
    cfg_comb_q = EmgPipelineConfig(
        fs=1000.0,
        notch_strategy="comb",
        notch_freq_hz=50.0,
        notch_width_mode="q",
        notch_q=10.0,
    )
    specs = cfg_comb_q.comb_harmonic_specs()
    assert specs[0] == (50.0, 5.0)
    assert specs[1] == (100.0, 10.0)
    assert specs[2] == (150.0, 15.0)

    # 2. Verify RectifyStage (full_wave and batch-invariant sliding RMS)
    rng = np.random.default_rng(123)
    raw = rng.standard_normal((200, EMG_CHANNEL_COUNT)) * 50.0

    rect_fw = RectifyStage(mode="full_wave", fs=1000.0)
    assert np.allclose(rect_fw.process_chunk(raw), np.abs(raw))

    rect_rms_one_shot = RectifyStage(mode="rms", fs=1000.0, rms_window_ms=25.0)
    expected_rms = rect_rms_one_shot.process_chunk(raw)

    rect_rms_chunked = RectifyStage(mode="rms", fs=1000.0, rms_window_ms=25.0)
    chunked_rms = np.vstack(
        [rect_rms_chunked.process_chunk(raw[i : i + 10]) for i in range(0, 200, 10)]
    )
    assert np.max(np.abs(expected_rms - chunked_rms)) < 1e-12

    # 3. Verify NormalizeStage (scale and batch-invariant sliding Z-score)
    norm_scale = NormalizeStage(mode="scale", scale_factor=100.0)
    assert np.allclose(norm_scale.process_chunk(raw), raw / 100.0)

    norm_z_one_shot = NormalizeStage(mode="zscore", fs=1000.0, zscore_window_ms=50.0)
    expected_z = norm_z_one_shot.process_chunk(raw)

    norm_z_chunked = NormalizeStage(mode="zscore", fs=1000.0, zscore_window_ms=50.0)
    chunked_z = np.vstack(
        [norm_z_chunked.process_chunk(raw[i : i + 10]) for i in range(0, 200, 10)]
    )
    assert np.max(np.abs(expected_z - chunked_z)) < 1e-12

    # 4. Verify custom EmgStage pluggability
    class _GainClampStage(EmgStage):
        def __init__(self) -> None:
            super().__init__("gain_clamp", enabled=True)

        def reset(self) -> None:
            pass

        def process_chunk(self, chunk_uv: np.ndarray) -> np.ndarray:
            return np.clip(chunk_uv * 2.0, -500.0, 500.0)

    custom_pipeline = EmgPipeline(
        EmgPipelineConfig(
            enable_bandpass=False,
            notch_strategy="none",
            rectify_mode="full_wave",
        ),
        extra_stages=(_GainClampStage(),),
    )
    custom_out = custom_pipeline.process_array(np.full((4, EMG_CHANNEL_COUNT), -300.0))
    assert np.allclose(custom_out, 500.0)

    # 5. Verify standalone BandpassStage -> NotchStage matches fused EmgPipeline bit-for-bit
    cfg_fused = EmgPipelineConfig(fs=1000.0)
    bp_solo = BandpassStage.from_config(cfg_fused)
    notch_solo = NotchStage.from_config(cfg_fused)
    seq_out = notch_solo.process_chunk(bp_solo.process_chunk(raw))
    fused_out = EmgPipeline(cfg_fused).process_array(raw)
    assert np.max(np.abs(seq_out - fused_out)) == 0.0


def test_dynamic_hot_reload_and_dual_stream_conservation_at_2000hz() -> None:
    """Verify <1ms batch hot reload, 100% raw_uv preservation (with warmup), and epoch audit."""
    source = MockEmgSource(
        sample_rate_hz=2000,
        segments_per_packet=10,
        realtime_pacing=False,
    )
    source.connect()
    source.start_stream()

    pipeline = EmgPipeline(
        EmgPipelineConfig(
            fs=2000.0,
            lowcut_hz=20.0,
            highcut_hz=450.0,
            bandpass_order=4,
            notch_strategy="comb",
            warmup_samples=500,
            update_strategy="reset",
        )
    )
    assert pipeline.epoch_id == 0
    assert pipeline.warmup_remaining == 500

    total_raw_rows = 0
    total_filtered_rows = 0
    batch_times_ms: list[float] = []

    for step in range(100):  # 100 batches * 10 samples = 1000 samples
        batch = source.read_batch(timeout_s=0.0)
        assert batch is not None
        raw_snapshot = batch.raw_uv.copy()

        if step == 30:
            # Hot-update 1: preserve_zi / warm_start transition to higher bandpass order + Q mode
            ev1 = pipeline.update_config(
                pipeline.config.with_changes(
                    bandpass_order=6,
                    notch_width_mode="q",
                    notch_q=15.0,
                    warmup_samples=200,
                    update_strategy="preserve_zi",
                )
            )
            assert ev1.epoch_id == 1
            assert ev1.sample_seq_at_change == 300
            assert pipeline.warmup_remaining == 200

            # Invalid update attempt must raise ValueError and leave active pipeline intact
            with pytest.raises(ValueError):
                pipeline.update_config(
                    {"fs": 2000.0, "lowcut_hz": 500.0, "highcut_hz": 100.0}
                )
            assert pipeline.epoch_id == 1
            assert pipeline.config.bandpass_order == 6

        elif step == 70:
            # Hot-update 2: reset transition enabling full_wave rectify + linear scale normalization
            ev2 = pipeline.update_config(
                pipeline.config.with_changes(
                    notch_strategy="single",
                    rectify_mode="full_wave",
                    normalize_mode="scale",
                    scale_factor=100.0,
                    warmup_samples=100,
                    update_strategy="reset",
                )
            )
            assert ev2.epoch_id == 2
            assert ev2.sample_seq_at_change == 700
            assert pipeline.warmup_remaining == 100

        out_batch: EmgBatch = pipeline.process_batch(batch)
        batch_times_ms.append(pipeline.last_process_time_ms)

        # DEC-011 / D-11: raw_uv is 100% preserved and never drops warmup samples
        assert out_batch.sample_count == 10
        assert np.array_equal(out_batch.raw_uv, raw_snapshot)
        assert out_batch.filtered_uv is not None
        assert out_batch.filtered_uv.shape == (10, EMG_CHANNEL_COUNT)
        assert not np.any(np.isnan(out_batch.filtered_uv))
        assert not np.any(np.isinf(out_batch.filtered_uv))

        total_raw_rows += out_batch.raw_uv.shape[0]
        total_filtered_rows += out_batch.filtered_uv.shape[0]

    source.stop_stream()
    source.disconnect()

    assert total_raw_rows == 1000
    assert total_filtered_rows == 1000
    assert pipeline.total_samples_processed == 1000
    assert pipeline.warmup_remaining == 0
    assert len(pipeline.epoch_history) == 3
    assert [e.epoch_id for e in pipeline.epoch_history] == [0, 1, 2]
    assert [e.sample_seq_at_change for e in pipeline.epoch_history] == [0, 300, 700]

    # Batch processing latency check (< 1 ms average per 10-sample batch)
    mean_batch_ms = float(np.mean(batch_times_ms))
    assert mean_batch_ms < 1.0, (
        f"Mean 10-sample batch processing latency {mean_batch_ms:.3f}ms >= 1.0ms"
    )
