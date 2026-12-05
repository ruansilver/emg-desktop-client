"""S018 regression suite: wide EMG sample rate range (50..4000 / 20..4000 Hz) and filter linkage."""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import time
import uuid
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from emg_client.acceptance.evidence import inspect_bundle
from emg_client.config import (
    MAX_HARDWARE_SAMPLE_RATE_HZ,
    MAX_TARGET_SAMPLE_RATE_HZ,
    MIN_HARDWARE_SAMPLE_RATE_HZ,
    MIN_TARGET_SAMPLE_RATE_HZ,
    AppConfig,
    ConfigValidationError,
    EmgConfig,
    EmgResamplerConfig,
)
from emg_client.contracts.ipc import ProcessRole, StatusEventType
from emg_client.emg.contracts import (
    BleConstants,
    BleDeviceConfig,
    BleGattCommandBuilder,
    EmgBatch,
    EmgStandardizedBatch,
    validate_sample_rate_hz,
)
from emg_client.emg.filter_config import MIN_PIPELINE_SAMPLE_RATE_HZ, EmgPipelineConfig
from emg_client.emg.mock_source import DEFAULT_MOCK_SAMPLE_RATE_HZ, MockEmgSource
from emg_client.emg.parser import EmgPacketParser
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.quality_status import iter_rle_status
from emg_client.emg.resampler import GridPolyphaseResampler, PassthroughResampler
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.gui.waveform import _VIEW_WINDOW_STEPS, EmgWaveformMonitor
from emg_client.gui.waveform_model import DEFAULT_WAVEFORM_SAMPLE_RATE_HZ, EmgRingBufferModel
from emg_client.processes.supervisor import ProcessSupervisor


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _emg_config_for(
    hardware_hz: int,
    target_hz: int,
    *,
    enabled: bool = True,
    allow_static_upsampling: bool = False,
    enable_bandpass: bool = True,
) -> EmgConfig:
    effective = target_hz if enabled else hardware_hz
    limit = round(effective / 2.0 - 5.0, 1)
    high = min(200.0, limit)
    low = 20.0 if 20.0 < high else max(0.1, round(limit * 0.1, 1))
    return EmgConfig(
        sample_rate_hz=hardware_hz,
        bandpass_low_hz=low,
        bandpass_high_hz=high,
        enable_bandpass=enable_bandpass,
        notch_strategy="none",
        enable_notch=False,
        resampler=EmgResamplerConfig(
            enabled=enabled,
            target_sample_rate_hz=target_hz,
            allow_static_upsampling=allow_static_upsampling,
        ),
    )


def test_wide_sample_rate_constants_and_legacy_defaults() -> None:
    assert (MIN_HARDWARE_SAMPLE_RATE_HZ, MAX_HARDWARE_SAMPLE_RATE_HZ) == (50, 4000)
    assert (MIN_TARGET_SAMPLE_RATE_HZ, MAX_TARGET_SAMPLE_RATE_HZ) == (20, 4000)
    assert (BleConstants.MIN_SAMPLE_RATE_HZ, BleConstants.MAX_SAMPLE_RATE_HZ) == (50, 4000)
    assert BleConstants.DEFAULT_SAMPLE_RATE_HZ == 1000
    assert MIN_PIPELINE_SAMPLE_RATE_HZ == 20
    assert DEFAULT_MOCK_SAMPLE_RATE_HZ == 2000
    assert DEFAULT_WAVEFORM_SAMPLE_RATE_HZ == 2000

    # Existing default constructors must stay at 2000 Hz for backward compatibility.
    _qapp()
    assert MockEmgSource(realtime_pacing=False).sample_rate_hz == 2000
    model = EmgRingBufferModel()
    assert model.sample_rate_hz == 2000 and model.capacity == 12_000
    monitor = EmgWaveformMonitor()
    assert monitor.sample_rate_hz == 2000 and monitor.capacity == 12_000
    monitor.release_history()
    monitor.deleteLater()


@pytest.mark.parametrize("rate", [50, 100, 1000, 2000, 4000])
def test_hardware_rate_bounds_and_cmd8_encoding(rate: int) -> None:
    assert validate_sample_rate_hz(rate) == rate
    dev_cfg = BleDeviceConfig(sampling_rate=rate)
    cmd = BleGattCommandBuilder.build_config_command_from_config(dev_cfg)
    decoded = json.loads(cmd.decode("utf-8"))
    assert decoded == {"cmd": 8, "req": 100, "sr": rate, "u": True, "m": True, "d": False}

    parser = EmgPacketParser(source_kind="ble", sample_rate_hz=rate)
    assert parser.sample_rate_hz == rate

    cfg = _emg_config_for(rate, min(rate, 500))
    cfg.validate()


@pytest.mark.parametrize("bad_rate", [49, 4001, True, False, 1000.0])
def test_hardware_rate_rejects_out_of_range_and_non_int(bad_rate: object) -> None:
    with pytest.raises(ValueError):
        validate_sample_rate_hz(bad_rate)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BleConstants.build_config_command(sampling_rate=bad_rate)  # type: ignore[arg-type]
    with pytest.raises(ConfigValidationError):
        EmgConfig(sample_rate_hz=bad_rate).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GridPolyphaseResampler(bad_rate)  # type: ignore[arg-type]


@pytest.mark.parametrize("target", [20, 50, 100, 500, 4000])
def test_target_rate_bounds_and_static_upsampling_guard(target: int) -> None:
    hardware = max(100, target)
    _emg_config_for(hardware, target).validate()

    if target > 100:
        with pytest.raises(ConfigValidationError, match="allow_static_upsampling"):
            _emg_config_for(100, target, allow_static_upsampling=False).validate()
        _emg_config_for(100, target, allow_static_upsampling=True).validate()


@pytest.mark.parametrize("bad_target", [19, 4001, True, 20.0])
def test_target_rate_rejects_out_of_range_and_non_int(bad_target: object) -> None:
    cfg = EmgConfig(
        sample_rate_hz=1000,
        enable_bandpass=False,
        resampler=EmgResamplerConfig(
            target_sample_rate_hz=bad_target,  # type: ignore[arg-type]
            allow_static_upsampling=True,
        ),
    )
    with pytest.raises(ConfigValidationError):
        cfg.validate()
    with pytest.raises(ValueError):
        GridPolyphaseResampler(1000, cfg.resampler)
    if bad_target != 20.0:
        with pytest.raises(ValueError):
            EmgPipelineConfig(
                fs=bad_target,  # type: ignore[arg-type]
                enable_bandpass=False,
                notch_strategy="none",
            )


@pytest.mark.parametrize("bad_fs", [19.0, 19.9, 4000.1, 4001.0, True, float("nan")])
def test_pipeline_fs_rejects_out_of_range_and_invalid_values(bad_fs: object) -> None:
    with pytest.raises(ValueError):
        EmgPipelineConfig(
            fs=bad_fs,  # type: ignore[arg-type]
            enable_bandpass=False,
            notch_strategy="none",
        )


def test_disabled_bandpass_allows_low_rate_validation_and_pipeline() -> None:
    cfg = EmgConfig(
        sample_rate_hz=50,
        bandpass_low_hz=20.0,
        bandpass_high_hz=200.0,
        enable_bandpass=False,
        notch_strategy="none",
        resampler=EmgResamplerConfig(target_sample_rate_hz=20),
    )
    cfg.validate()

    pipe_cfg = EmgPipelineConfig.from_emg_config(cfg, effective_rate=True)
    assert pipe_cfg.fs == 20.0
    assert not pipe_cfg.enable_bandpass
    assert (pipe_cfg.lowcut_hz, pipe_cfg.highcut_hz) == (20.0, 200.0)
    assert pipe_cfg.with_sample_rate(20.0).highcut_hz == 200.0

    pipeline = EmgPipeline(pipe_cfg, segmented=True)
    assert pipeline.total_sos_sections == 0
    raw = np.ones((10, 16), dtype=np.float64) * 12.5
    filtered, status = pipeline.process_segmented_batch(raw, np.zeros(10, dtype=np.uint8))
    np.testing.assert_allclose(filtered, raw)
    assert not status.any()
    assert pipeline.iir_group_delay_ms_by_frequency_hz == {"5": 0.0}

    # Disabled bandpass still rejects invalid edge ordering or non-finite values.
    for low, high in ((0.0, 10.0), (50.0, 50.0), (100.0, 20.0), (float("nan"), 20.0)):
        with pytest.raises(ConfigValidationError):
            EmgConfig(
                sample_rate_hz=50,
                bandpass_low_hz=low,
                bandpass_high_hz=high,
                enable_bandpass=False,
                resampler=EmgResamplerConfig(target_sample_rate_hz=20),
            ).validate()
        with pytest.raises(ValueError):
            EmgPipelineConfig(
                fs=20.0,
                enable_bandpass=False,
                lowcut_hz=low,
                highcut_hz=high,
                notch_strategy="none",
            )

    # Disabled bandpass with low leftover highcut (20 Hz) must not block 50 Hz comb notch at 500 Hz.
    comb_cfg = EmgPipelineConfig(
        fs=500.0,
        enable_bandpass=False,
        lowcut_hz=2.0,
        highcut_hz=20.0,
        notch_strategy="comb",
        notch_freq_hz=50.0,
        comb_exclude_highcut_edge=True,
    )
    comb_pipe = EmgPipeline(comb_cfg, segmented=True)
    assert comb_pipe.notch_stage.harmonic_frequencies_hz == (50.0, 100.0, 150.0, 200.0)


@pytest.mark.parametrize(
    ("hardware", "target", "tick_unit"),
    [
        (50, 50, "ms"),
        (100, 50, "ms"),
        (100, 20, "ms"),
        (1000, 50, "us"),
        (4000, 500, "ms"),
        (4000, 4000, "ms"),
        (4000, 4000, "us"),
    ],
)
def test_wideband_mock_resampler_and_pipeline_numerics(
    hardware: int,
    target: int,
    tick_unit: str,
) -> None:
    emg_cfg = _emg_config_for(hardware, target)
    source = MockEmgSource(
        sample_rate_hz=hardware,
        segments_per_packet=10,
        realtime_pacing=False,
        tick_unit=tick_unit,
    )
    source.connect()
    source.start_stream()
    resampler = GridPolyphaseResampler(hardware, emg_cfg.resampler)
    pipeline = EmgPipeline(
        EmgPipelineConfig.from_emg_config(emg_cfg, effective_rate=True),
        segmented=True,
    )

    total_raw = 0
    out_times: list[np.ndarray] = []
    out_filtered: list[np.ndarray] = []
    packets_needed = max(6, hardware // 10)  # >= 1.0 s of data
    for _ in range(packets_needed):
        batch = source.read_batch(timeout_s=0.0)
        assert batch is not None
        total_raw += batch.sample_count
        resampled = resampler.push(batch)
        if resampled is not None:
            filt, _ = pipeline.process_segmented_batch(
                resampled.resampled_uv,
                resampled.status_mask,
                reset_before_indices=resampled.reset_before_indices,
            )
            out_times.append(resampled.t_stream_s)
            out_filtered.append(filt)
    tail = resampler.flush_session()
    if tail is not None:
        filt, _ = pipeline.process_segmented_batch(
            tail.resampled_uv,
            tail.status_mask,
            reset_before_indices=tail.reset_before_indices,
        )
        out_times.append(tail.t_stream_s)
        out_filtered.append(filt)

    times = np.concatenate(out_times)
    filtered = np.vstack(out_filtered)
    assert np.isfinite(filtered).all()
    assert resampler.quality_snapshot()["dropout_interval_count"] == 0
    assert resampler.quality_snapshot()["raw_samples_received"] == total_raw
    np.testing.assert_allclose(np.diff(times), 1.0 / target, rtol=0, atol=1e-9)
    expected_rows = int(round((total_raw - 1) * target / hardware)) + 1
    assert abs(len(times) - expected_rows) <= 1


@pytest.mark.parametrize(("hardware", "target"), [(4000, 3999), (1000, 21), (4000, 21)])
def test_coprime_wideband_resampler_init_speed_and_finite_output(
    hardware: int,
    target: int,
) -> None:
    t0 = time.perf_counter()
    resampler = GridPolyphaseResampler(
        hardware,
        EmgResamplerConfig(target_sample_rate_hz=target),
    )
    init_ms = (time.perf_counter() - t0) * 1000.0
    assert init_ms < 500.0, f"{hardware}->{target} init took {init_ms:.1f} ms"

    n = hardware // 2  # 0.5 s
    times = np.arange(n, dtype=np.float64) / hardware
    uv = np.sin(2.0 * np.pi * 4.0 * times)[:, None] * np.ones((1, 16))
    batch = EmgBatch(
        source_kind="mock",
        device_id="mock:coprime",
        seq_start=0,
        t_host_mono_ns=np.arange(n, dtype=np.int64) * (1_000_000_000 // hardware),
        t_device_s=times,
        raw_uv=uv,
        tick_unit="us",
    )
    parts = [p for p in (resampler.push(batch), resampler.flush_session()) if p is not None]
    assert parts
    values = np.vstack([p.resampled_uv for p in parts])
    out_t = np.concatenate([p.t_stream_s for p in parts])
    assert np.isfinite(values).all()
    np.testing.assert_allclose(np.diff(out_t), 1.0 / target, rtol=0, atol=1e-9)


def test_passthrough_low_rate_does_not_falsely_reset_on_normal_intervals() -> None:
    engine = PassthroughResampler(50, filter_reset_gap_ms=10.0)
    # Normal 50 Hz spacing (20 ms) + slight jitter (21 ms), then 1 missing sample (40 ms).
    t = np.array([1.000, 1.020, 1.041, 1.060, 1.100, 1.120], dtype=np.float64)
    batch = EmgBatch(
        source_kind="mock",
        device_id="mock:50hz",
        seq_start=0,
        t_host_mono_ns=(t * 1e9).astype(np.int64),
        t_device_s=t,
        raw_uv=np.ones((len(t), 16), dtype=np.float64),
        tick_unit="ms",
    )
    out = engine.push(batch)
    assert out is not None
    assert out.reset_before_indices == (4,)
    assert engine.quality_snapshot()["dropout_interval_count"] == 1


def test_shm_waveform_ring_4000hz_wraparound() -> None:
    writer = EmgWaveformShmWriter.create(capacity=16_384)
    reader = EmgWaveformShmReader(writer.spec)
    try:
        seq = 0
        # Write 24,000 samples (6 s @ 4000 Hz) in 80-sample micro-batches, reading periodically.
        consumed = 0
        for step in range(300):
            n = 80
            t = np.arange(seq, seq + n, dtype=np.float64) / 4000.0
            uv = np.full((n, 16), float(step), dtype=np.float64)
            batch = EmgStandardizedBatch(
                source_kind="mock",
                device_id="mock:4000hz",
                seq_start=seq,
                clock_epoch_id=0,
                sample_rate_hz=4000,
                t_stream_s=t,
                resampled_uv=uv,
                filtered_uv=uv,
                sample_status=np.zeros(n, dtype=np.uint8),
            )
            assert writer.publish(batch)
            seq += n
            if step % 10 == 9:
                drained = reader.read()
                assert drained
                assert all(item.sample_rate_hz == 4000 for item, _ in drained)
                consumed += sum(item.sample_count for item, _ in drained)
        assert consumed == 24_000
        assert reader.overwritten_samples == 0
    finally:
        reader.close()
        writer.close()


def test_gui_panels_wideband_linkage_and_roundtrip(tmp_path: Path) -> None:
    app = _qapp()
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path / "sessions")))
    emitted: list[dict] = []
    window.processing_panel.update_requested.connect(emitted.append)
    try:
        ble = window.ble_panel
        proc = window.processing_panel
        cfg = window.config.emg

        assert (ble.sample_rate.spinbox.minimum(), ble.sample_rate.spinbox.maximum()) == (50, 4000)
        assert ble.target_sample_rate.spinbox.minimum() == 20

        # 1000/500 -> 100/50: default 20-200 Hz must converge smoothly, not to [19.9, 20.0].
        ble.sample_rate.spinbox.setValue(100)
        ble.target_sample_rate.spinbox.setValue(50)
        assert cfg.effective_sample_rate_hz == 50
        assert proc.highcut.spinbox.maximum() == 20.0
        assert proc.highcut.value() == 20.0
        assert proc.lowcut.value() == 2.0
        assert cfg.bandpass_high_hz - cfg.bandpass_low_hz >= 10.0
        assert cfg.notch_strategy == "none"
        assert not proc.notch.model().item(proc.notch.findData("single")).isEnabled()
        assert not proc.notch.model().item(proc.notch.findData("comb")).isEnabled()
        window.config.validate()

        # 100/50 -> 50/20: limit=5.0 Hz, valid passband, no collapse to [4.9, 5.0].
        ble.sample_rate.spinbox.setValue(50)
        ble.target_sample_rate.spinbox.setValue(20)
        assert cfg.effective_sample_rate_hz == 20
        assert proc.highcut.spinbox.maximum() == 5.0
        assert 0.1 <= proc.lowcut.value() < proc.highcut.value() <= 5.0
        assert proc.highcut.value() - proc.lowcut.value() >= 1.0
        window.config.validate()

        # 50/20 -> 4000/4000: cutoffs unlock up to 1995.0 Hz and notch options re-enable.
        ble.sample_rate.spinbox.setValue(4000)
        ble.target_sample_rate.spinbox.setValue(4000)
        assert cfg.effective_sample_rate_hz == 4000
        assert proc.highcut.spinbox.maximum() == 1995.0
        assert proc.notch.model().item(proc.notch.findData("single")).isEnabled()
        assert proc.notch.model().item(proc.notch.findData("comb")).isEnabled()
        proc.highcut.spinbox.setValue(1500.0)
        proc.lowcut.spinbox.setValue(30.0)
        assert (cfg.bandpass_low_hz, cfg.bandpass_high_hz) == (30.0, 1500.0)

        # Static upsampling toggle lifts target cap to 4000 Hz even at 50 Hz hardware.
        ble.sample_rate.spinbox.setValue(50)
        assert ble.target_sample_rate.spinbox.maximum() == 50
        ble.allow_static_upsampling.setChecked(True)
        assert ble.target_sample_rate.spinbox.maximum() == 4000
        ble.target_sample_rate.spinbox.setValue(4000)
        assert cfg.effective_sample_rate_hz == 4000
        ble.allow_static_upsampling.setChecked(False)
        assert cfg.effective_sample_rate_hz == 50

        # Disable bandpass, drop to 50/20, save/reload JSON, then re-enable bandpass cleanly.
        proc.bandpass.setChecked(False)
        ble.target_sample_rate.spinbox.setValue(20)
        saved_path = tmp_path / "wideband-disabled-bp.json"
        window.config.save_json(saved_path)
        reloaded = AppConfig.load_json(saved_path)
        assert reloaded.emg == cfg

        emitted.clear()
        proc.bandpass.setChecked(True)
        assert emitted
        pipe_cfg = EmgPipelineConfig.from_dict(emitted[-1]["pipeline_config"])
        assert pipe_cfg.fs == 20.0 and pipe_cfg.enable_bandpass
        assert 0.1 <= pipe_cfg.lowcut_hz < pipe_cfg.highcut_hz <= 5.0
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_gui_loads_low_rate_disabled_bandpass_with_high_stored_cutoffs(tmp_path: Path) -> None:
    app = _qapp()
    cfg = AppConfig(
        data_root_dir=str(tmp_path / "sessions"),
        emg=EmgConfig(
            sample_rate_hz=50,
            bandpass_low_hz=20.0,
            bandpass_high_hz=200.0,
            enable_bandpass=False,
            notch_strategy="none",
            resampler=EmgResamplerConfig(target_sample_rate_hz=20),
        ),
    )
    cfg.validate()
    window = EmgMainWindow(cfg)
    emitted: list[dict] = []
    window.processing_panel.update_requested.connect(emitted.append)
    try:
        proc = window.processing_panel
        assert not proc.bandpass.isChecked()
        assert proc.highcut.spinbox.maximum() == 5.0
        assert (proc.lowcut.value(), proc.highcut.value()) == (0.5, 5.0)
        proc.bandpass.setChecked(True)
        assert emitted
        pipe_cfg = EmgPipelineConfig.from_dict(emitted[-1]["pipeline_config"])
        assert pipe_cfg.fs == 20.0
        assert (pipe_cfg.lowcut_hz, pipe_cfg.highcut_hz) == (0.5, 5.0)
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()


@pytest.mark.parametrize("rate_hz", [20, 4000])
def test_waveform_monitor_renders_and_zooms_at_extreme_rates(rate_hz: int) -> None:
    app = _qapp()
    monitor = EmgWaveformMonitor(sample_rate_hz=rate_hz, history_seconds=6.0)
    monitor.resize(900, 420)
    monitor.show()
    try:
        assert monitor.capacity == rate_hz * 6
        n = rate_hz * 6
        t = np.arange(n, dtype=np.float64) / rate_hz
        wave = (150.0 * np.sin(2.0 * np.pi * 2.0 * t))[:, None] * np.ones((1, 16))
        batch = EmgStandardizedBatch(
            source_kind="mock",
            device_id=f"mock:{rate_hz}hz",
            seq_start=0,
            clock_epoch_id=0,
            sample_rate_hz=rate_hz,
            t_stream_s=t,
            resampled_uv=wave,
            filtered_uv=wave,
            sample_status=np.zeros(n, dtype=np.uint8),
        )
        monitor.append_batch(batch)
        assert monitor.sample_count == n

        for step_s in _VIEW_WINDOW_STEPS:
            monitor.set_view_seconds(step_s)
            pixmap = monitor.canvas.grab()
            assert not pixmap.isNull()
            assert monitor.painted_frames > 0

        if rate_hz == 20:
            # Sparse 16-channel view must connect consecutive samples rather than isolated dots.
            monitor.set_view_seconds(None)
            monitor.canvas.grab()
            trace_img = monitor._renderer._layers["trace"].toImage()
            alpha = np.frombuffer(
                trace_img.convertToFormat(trace_img.Format.Format_RGBA8888).constBits(),
                np.uint8,
            ).reshape(trace_img.height(), trace_img.width(), 4)[:, :, 3]
            x0, _, plot_w, _ = monitor._plot_geometry(
                monitor.canvas.width(), monitor.canvas.height()
            )
            mid_cols = alpha[:, round(x0 + 10) : round(x0 + plot_w - 10)]
            assert np.count_nonzero(mid_cols.any(axis=0)) > (mid_cols.shape[1] * 0.8)

        # Scrubbing and focused single-channel render at shortest 25 ms zoom step.
        monitor.set_view_seconds(0.025)
        monitor.begin_scrub(0.5)
        monitor.set_pan_offset(min(10, monitor.sample_count - 1))
        assert not monitor.canvas.grab().isNull()
        monitor.zoom_time_at_cursor(True, 0.5)
        monitor.zoom_time_at_cursor(False, 0.5)
        monitor.end_scrub()
        monitor.set_focused_channel(0)
        assert not monitor.canvas.grab().isNull()
    finally:
        monitor.release_history()
        monitor.close()
        monitor.deleteLater()
        QCoreApplication.sendPostedEvents(monitor, QEvent.Type.DeferredDelete)
        app.processEvents()


def _wait_qt(predicate, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Timed out waiting for four-process workbench state"
        QTest.qWait(25)


def test_four_process_wideband_recording_bundle_conservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = _qapp()
    config = AppConfig(
        data_root_dir=str(tmp_path / "sessions"),
        emg=_emg_config_for(100, 50),
    )
    config.vision.width = 64
    config.vision.height = 48
    config.vision.target_fps = 30
    config.vision.shm_preview_name = f"emg_s018_{uuid.uuid4().hex}"
    config.validate()

    window = EmgMainWindow(config)
    supervisor = ProcessSupervisor(AppConfig.from_dict(config.to_dict()))
    controller = WorkbenchController(window, supervisor, tmp_path / "settings.json")
    stopped: dict[ProcessRole, dict] = {}

    def on_status(event) -> None:
        if event.event_type == StatusEventType.SESSION_STOPPED:
            stopped[event.source_role] = event.payload

    controller.status_received.connect(on_status)
    window.show()
    controller.start()
    try:
        task = window.task_panel
        ble = window.ble_panel
        _wait_qt(task.start_button.isEnabled)
        ble.connect_button.click()
        _wait_qt(lambda: ble.connect_button.text() == "断开")

        for hardware, target in ((100, 50), (50, 20), (4000, 500)):
            stopped.clear()
            ble.sample_rate.spinbox.setValue(hardware)
            ble.target_sample_rate.spinbox.setValue(target)
            assert window.config.emg.sample_rate_hz == hardware
            assert window.config.emg.effective_sample_rate_hz == target
            expected_emg = replace(window.config.emg)
            expected_emg.validate()

            task.mode.setCurrentIndex(task.mode.findData("continuous"))
            task.start_button.click()
            _wait_qt(task.stop_button.isEnabled)
            min_samples = max(12, target // 2)
            _wait_qt(lambda n=min_samples: window.waveform_monitor.sample_count >= n, timeout=10.0)
            task.stop_button.click()
            _wait_qt(task.start_button.isEnabled, timeout=25.0)

            assert set(stopped) == {
                ProcessRole.P2_EMG,
                ProcessRole.P3_VISION,
                ProcessRole.P4_STORAGE,
            }
            assert stopped[ProcessRole.P2_EMG]["session_success"]
            zip_path = Path(stopped[ProcessRole.P4_STORAGE]["bundle_summary"]["zip_path"])
            assert zip_path.is_file()

            with ZipFile(zip_path) as zf:
                manifest = json.loads(zf.read("manifest.json"))
                quality = json.loads(zf.read("quality.json"))
                assert manifest["hardware_sample_rate_hz"] == hardware
                assert manifest["sample_rate_hz"] == target
                assert manifest["resampling"]["enabled"] is True
                assert manifest["resampling"]["target_sample_rate_hz"] == target

                emg_lines = zf.read("emg.csv").decode("utf-8").splitlines()
                raw_lines = zf.read("emg_raw.csv").decode("utf-8").splitlines()
                emg_rows = len(emg_lines) - 1
                raw_rows = len(raw_lines) - 1
                assert emg_rows > 0 and raw_rows > 0
                assert quality["emg_rows_written"] == emg_rows
                assert quality["emg_raw_rows_written"] == raw_rows
                assert quality["resampling_quality"]["standardized_samples_written"] == emg_rows
                assert quality["resampling_quality"]["raw_samples_received"] == raw_rows

                with io.TextIOWrapper(zf.open("emg_status.rle.csv"), encoding="utf-8") as sidecar:
                    runs = list(iter_rle_status(sidecar, emg_rows))
                assert sum(count for _, count, _, _ in runs) == emg_rows

            inspected = inspect_bundle(zip_path, expected_emg=expected_emg)
            assert all(inspected["checks"].values()), inspected["check_errors"]
    finally:
        window.close()
        _wait_qt(lambda: not window.isVisible(), timeout=20.0)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()
    assert mp.active_children() == []
