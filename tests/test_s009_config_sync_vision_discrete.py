"""S009 acceptance tests: 1.2.1 config calibration & non-destructive migration,
single-segment joint time sync (ED-010 / P0-6), 30 FPS vision accounting & lazy
VideoFramePool (DEC-022), and discrete complete-trial isolation + event queue
accounting (DEC-028 / P0-3).
"""

from __future__ import annotations

import csv
import io
import json
import queue
import threading
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.config import (
    CONFIG_SCHEMA_VERSION,
    DISCRETE_MAX_SESSION_DURATION_SEC,
    AppConfig,
    ConfigValidationError,
    DiscreteCollectionConfig,
    EmgConfig,
    EmgResamplerConfig,
    GuiConfig,
    VisionConfig,
)
from emg_client.contracts.ipc import ControlCommand, ControlCommandType, ProcessRole
from emg_client.emg.contracts import EmgBatch, V5ClockProbeSample
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.storage.bundle_writer import SessionBundleWriter
from emg_client.storage.final_alignment import ANCHOR_COLUMNS, FinalAlignmentSpool
from emg_client.vision.capture import SyntheticCameraSource
from emg_client.vision.contracts import HAND_LANDMARK_COUNT, HandLandmarkFrame
from emg_client.vision.discrete_gesture import (
    DiscreteDetectionStatus,
    DiscreteGestureEvent,
    DiscreteTrialPlan,
)
from emg_client.vision.mediapipe_runner import (
    MediaPipeHandRunner,
    RawHandDetection,
    SimulatedDetectorBackend,
)
from emg_client.vision.time_alignment import (
    ClockProbeRecord,
    SingleSegmentTimeAligner,
    fit_single_segment_joint_alignment,
)
from emg_client.vision.video_recorder import StreamingVideoRecorder, VideoFramePool


def _make_valid_hand_frame(seq: int, host_ns: int, ts_s: float) -> HandLandmarkFrame:
    world = np.linspace(0.01, 0.25, HAND_LANDMARK_COUNT * 3, dtype=np.float64).reshape(
        HAND_LANDMARK_COUNT, 3
    )
    norm = np.full((HAND_LANDMARK_COUNT, 2), 0.5, dtype=np.float64)
    return HandLandmarkFrame(
        camera_id="cam0",
        seq_num=seq,
        t_host_mono_ns=host_ns,
        timestamp_s=ts_s,
        hand_detected=True,
        world_landmarks_m=world,
        norm_landmarks_xy=norm,
        handedness="right",
        handedness_score=0.97,
        inference_latency_ms=4.0,
    )


def _read_zip_csv(zip_path: Path, member: str) -> list[dict[str, str]]:
    with ZipFile(zip_path) as zf:
        return list(csv.DictReader(io.StringIO(zf.read(member).decode("utf-8"))))


# ---------------------------------------------------------------------------
# 1. Config calibration, validation, dynamic discrete formula & migration
# ---------------------------------------------------------------------------


def test_121_research_defaults_and_constraints(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.validate()

    assert cfg.config_schema_version == CONFIG_SCHEMA_VERSION
    assert cfg.emg.sample_rate_hz == 1000
    assert cfg.emg.resampler.enabled is True
    assert cfg.emg.resampler.target_sample_rate_hz == 1000
    assert cfg.emg.bandpass_low_hz == 20.0
    assert cfg.emg.bandpass_high_hz == 450.0
    assert cfg.emg.bandpass_order == 4
    assert cfg.emg.enable_notch is False
    assert cfg.emg.notch_strategy == "none"
    assert cfg.emg.reorder_window_seconds == 0.15

    assert cfg.vision.target_fps == 30
    assert cfg.vision.record_raw_video is False
    assert cfg.vision.offline_full_frame_backfill is False
    assert cfg.vision.mediapipe_workers == 1

    assert cfg.gui.waveform_refresh_hz == 30
    assert cfg.gui.preview_unthrottled is False

    assert cfg.collection_mode == "continuous"
    assert cfg.emg_only_auto_resume_on_disconnect is False
    assert cfg.effective_auto_resume_on_disconnect is False

    # Formal capture forbids passthrough and upsampling
    with pytest.raises(ConfigValidationError):
        EmgConfig(resampler=EmgResamplerConfig(enabled=False)).validate()
    with pytest.raises(ConfigValidationError):
        EmgConfig(
            sample_rate_hz=500,
            resampler=EmgResamplerConfig(target_sample_rate_hz=1000),
        ).validate()
    with pytest.raises(ConfigValidationError):
        EmgConfig(
            sample_rate_hz=500,
            resampler=EmgResamplerConfig(
                target_sample_rate_hz=1000, allow_static_upsampling=True
            ),
        ).validate()

    # GUI refresh range [15, 60] and preview_unthrottled unlocked
    GuiConfig(waveform_refresh_hz=20, preview_unthrottled=False).validate()
    GuiConfig(waveform_refresh_hz=60, preview_unthrottled=True).validate()
    with pytest.raises(ConfigValidationError):
        GuiConfig(waveform_refresh_hz=14).validate()
    with pytest.raises(ConfigValidationError):
        GuiConfig(waveform_refresh_hz=61).validate()

    # emg_only_auto_resume_on_disconnect strictly restricted to emg_only (DEC-026)
    emg_only_cfg = AppConfig(
        collection_mode="emg_only", emg_only_auto_resume_on_disconnect=True
    )
    emg_only_cfg.validate()
    assert emg_only_cfg.effective_auto_resume_on_disconnect is True

    for forbidden_mode in ("continuous", "discrete"):
        with pytest.raises(ConfigValidationError, match="emg_only"):
            AppConfig(
                collection_mode=forbidden_mode,
                emg_only_auto_resume_on_disconnect=True,
            ).validate()

    # Roundtrip preserves 1.2.1 explicit selections without re-migrating
    custom_121 = AppConfig(
        emg=EmgConfig(
            sample_rate_hz=1000,
            bandpass_high_hz=200.0,
            resampler=EmgResamplerConfig(target_sample_rate_hz=500),
        ),
        vision=VisionConfig(target_fps=60, offline_full_frame_backfill=True),
        gui=GuiConfig(waveform_refresh_hz=60, preview_unthrottled=True),
        collection_mode="emg_only",
        emg_only_auto_resume_on_disconnect=True,
    )
    out_file = tmp_path / "custom_121.json"
    custom_121.save_json(out_file)
    reloaded = AppConfig.load_json(out_file)
    assert reloaded.emg.resampler.target_sample_rate_hz == 500
    assert reloaded.emg.bandpass_high_hz == 200.0
    assert reloaded.vision.target_fps == 60
    assert reloaded.vision.offline_full_frame_backfill is True
    assert reloaded.gui.waveform_refresh_hz == 60
    assert reloaded.gui.preview_unthrottled is True
    assert reloaded.collection_mode == "emg_only"
    assert reloaded.emg_only_auto_resume_on_disconnect is True


def test_discrete_1800s_dynamic_max_trials_formula() -> None:
    assert DISCRETE_MAX_SESSION_DURATION_SEC == 1800

    fixed_1800 = DiscreteCollectionConfig(
        sub_mode="fixed_window",
        max_session_duration_sec=1800,
        max_actions_per_session=299,
    )
    assert fixed_1800.max_schedulable_actions == 299
    fixed_1800.validate()

    fast_1800 = DiscreteCollectionConfig(
        sub_mode="fast_transition",
        max_session_duration_sec=1800,
        max_actions_per_session=276,
    )
    assert fast_1800.max_schedulable_actions == 276
    fast_1800.validate()

    # Trial plan generation now supports > 20 trials up to dynamic cap
    plan = DiscreteTrialPlan.generate(fast_1800, num_trials=120, strategy="balanced_random", seed=7)
    assert len(plan) == 120
    assert plan[-1].trial_no == 120

    with pytest.raises(ConfigValidationError):
        DiscreteCollectionConfig(
            sub_mode="fast_transition",
            max_session_duration_sec=1800,
            max_actions_per_session=277,
        ).validate()
    with pytest.raises(ConfigValidationError):
        DiscreteCollectionConfig(max_session_duration_sec=1801).validate()


def test_legacy_11x_non_destructive_migration_preserves_custom_settings(tmp_path: Path) -> None:
    # Case A: Untouched 1.1.x factory defaults migrate cleanly to 1.2.1 defaults
    legacy_default_payload = {
        "emg": {
            "sample_rate_hz": 1000,
            "bandpass_low_hz": 20.0,
            "bandpass_high_hz": 200.0,
            "reorder_window_seconds": 1.0,
            "resampler": {
                "enabled": True,
                "target_sample_rate_hz": 500,
            },
        },
        "vision": {
            "target_fps": 60,
            "record_raw_video": False,
            "offline_full_frame_backfill": True,
            "mediapipe_workers": 2,
        },
        "gui": {
            "waveform_refresh_hz": 60,
            "preview_unthrottled": True,
        },
    }
    legacy_path = tmp_path / "legacy_default.json"
    legacy_path.write_text(json.dumps(legacy_default_payload), encoding="utf-8")
    migrated = AppConfig.load_json(legacy_path)
    assert migrated.emg.resampler.target_sample_rate_hz == 1000
    assert migrated.emg.bandpass_high_hz == 450.0
    assert migrated.emg.reorder_window_seconds == 0.15
    assert migrated.vision.target_fps == 30
    assert migrated.vision.offline_full_frame_backfill is False
    assert migrated.vision.mediapipe_workers == 1
    assert migrated.gui.waveform_refresh_hz == 30
    assert migrated.gui.preview_unthrottled is False

    # Case B: Explicit user overrides in legacy file MUST NOT be overwritten
    legacy_custom_payload = {
        "emg": {
            "sample_rate_hz": 1000,
            "bandpass_low_hz": 20.0,
            "bandpass_high_hz": 180.0,
            "reorder_window_seconds": 0.25,
            "resampler": {
                "enabled": True,
                "target_sample_rate_hz": 500,
            },
        },
        "vision": {
            "target_fps": 90,
            "record_raw_video": True,
            "offline_full_frame_backfill": True,
            "mediapipe_workers": 2,
        },
        "gui": {
            "waveform_refresh_hz": 45,
            "preview_unthrottled": True,
        },
    }
    custom_path = tmp_path / "legacy_custom.json"
    custom_path.write_text(json.dumps(legacy_custom_payload), encoding="utf-8")
    preserved = AppConfig.load_json(custom_path)
    assert preserved.emg.resampler.target_sample_rate_hz == 500
    assert preserved.emg.bandpass_high_hz == 180.0
    assert preserved.emg.reorder_window_seconds == 0.25
    assert preserved.vision.target_fps == 90
    assert preserved.vision.record_raw_video is True
    assert preserved.vision.offline_full_frame_backfill is True
    assert preserved.gui.waveform_refresh_hz == 45

    # Case C: User custom target_sample_rate_hz=250 with bandpass_high_hz=100 preserved
    low_rate_custom = AppConfig.from_dict(
        {
            "emg": {
                "sample_rate_hz": 1000,
                "bandpass_high_hz": 100.0,
                "resampler": {"enabled": True, "target_sample_rate_hz": 250},
            }
        }
    )
    assert low_rate_custom.emg.resampler.target_sample_rate_hz == 250
    assert low_rate_custom.emg.bandpass_high_hz == 100.0


def test_legacy_windows_upgrade_clamps_tightened_fields_and_accepts_utf8_bom(
    tmp_path: Path,
) -> None:
    """Regression for Windows v1.1.x -> v1.2.x upgrade startup crash (settings.json migration)."""
    # Exact field shape seen on real Windows v1.1.4 machine
    # (reorder_window_seconds=0.7, allow_static_upsampling=True).
    windows_legacy_payload = {
        "emg": {
            "source_kind": "ble",
            "sample_rate_hz": 1949,
            "channels": 16,
            "tick_unit": "ms",
            "bandpass_low_hz": 16.3,
            "bandpass_high_hz": 49.9,
            "enable_bandpass": True,
            "enable_notch": False,
            "notch_strategy": "none",
            "resampler": {
                "enabled": True,
                "algorithm": "grid_polyphase_fir",
                "target_sample_rate_hz": 798,
                "allow_static_upsampling": True,
                "n_half": 12,
                "kaiser_beta": 7.0,
                "cutoff_ratio": 0.45,
                "max_interp_gap_ms": 5.2,
                "filter_reset_gap_ms": 10.0,
                "prefill_mode": "linear",
            },
            "reorder_window_seconds": 0.7,
        },
        "vision": {
            "source_kind": "synthetic",
            "target_fps": 58,
            "mediapipe_workers": 4,
            "record_raw_video": False,
            "offline_full_frame_backfill": True,
        },
        "discrete": {
            "sub_mode": "fast_transition",
            "max_session_duration_sec": 60,
            "max_actions_per_session": 20,
        },
        "gui": {
            "theme": "light",
            "waveform_refresh_hz": 120,
            "preview_unthrottled": True,
        },
    }
    bom_path = tmp_path / "windows_legacy_bom.json"
    bom_path.write_bytes(b"\xef\xbb\xbf" + json.dumps(windows_legacy_payload).encode("utf-8"))

    migrated = AppConfig.load_json(bom_path)
    assert migrated.config_schema_version == CONFIG_SCHEMA_VERSION
    assert migrated.emg.tick_unit == "us"
    assert migrated.emg.reorder_window_seconds == pytest.approx(0.5)
    assert migrated.emg.resampler.allow_static_upsampling is False
    assert migrated.emg.resampler.target_sample_rate_hz == 798
    assert migrated.emg.sample_rate_hz == 1949
    assert migrated.vision.offline_full_frame_backfill is False
    assert migrated.gui.waveform_refresh_hz == 60
    assert migrated.discrete.max_actions_per_session == migrated.discrete.max_schedulable_actions
    assert migrated.discrete.max_actions_per_session < 20

    # Legacy static upsampling (target > hardware) clamps down to hardware rate & Nyquist
    upsampling_legacy = AppConfig.from_dict(
        {
            "emg": {
                "sample_rate_hz": 500,
                "bandpass_low_hz": 20.0,
                "bandpass_high_hz": 400.0,
                "enable_bandpass": True,
                "enable_notch": True,
                "notch_strategy": "single",
                "notch_freq_hz": 300.0,
                "resampler": {
                    "enabled": True,
                    "target_sample_rate_hz": 1000,
                    "allow_static_upsampling": True,
                },
            }
        }
    )
    assert upsampling_legacy.emg.resampler.allow_static_upsampling is False
    assert upsampling_legacy.emg.resampler.target_sample_rate_hz == 500
    assert upsampling_legacy.emg.bandpass_high_hz <= 245.0
    assert upsampling_legacy.emg.notch_strategy == "none"

    # Current schema_version configs MUST remain strictly validated (no silent clamping)
    strict_base = AppConfig().to_dict()
    assert strict_base["config_schema_version"] == CONFIG_SCHEMA_VERSION
    for mutator in (
        lambda d: d["emg"].__setitem__("reorder_window_seconds", 0.7),
        lambda d: d["emg"].__setitem__("tick_unit", "ms"),
        lambda d: d["emg"]["resampler"].__setitem__("allow_static_upsampling", True),
        lambda d: d["gui"].__setitem__("waveform_refresh_hz", 90),
    ):
        bad = json.loads(json.dumps(strict_base))
        mutator(bad)
        with pytest.raises(ConfigValidationError):
            AppConfig.from_dict(bad)


@pytest.mark.parametrize("grid", [615, 798])
def test_s027_bom_rate_correction_to_ble_preview_and_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grid: int,
) -> None:
    from PySide6.QtWidgets import QApplication

    from emg_client.contracts.ipc import StatusEventType
    from emg_client.emg.contracts import V5Opcode
    from emg_client.gui.panels.devices import BleDevicePanel
    from emg_client.gui.panels.emg_processing import EmgProcessingPanel
    from tests.test_s010_orchestration_bundle12_gc_upload_gate import (
        _make_ble_p2_and_p4,
        _make_v5_fad3_packet,
        _send_cmd,
    )

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    p2, p4, source, transport, clock, _ = _make_ble_p2_and_p4(tmp_path, mode="emg_only")
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "data_root_dir": str(tmp_path / "sessions"),
        "collection_mode": "emg_only",
        "emg": {
            "source_kind": "ble", "target_device_id": source.device_id,
            "sample_rate_hz": 1949, "tick_unit": "ms", "reorder_window_seconds": 0.7,
            "bandpass_low_hz": 16.3, "bandpass_high_hz": 49.9,
            "resampler": {"target_sample_rate_hz": grid, "allow_static_upsampling": True,
                          "max_interp_gap_ms": 5.2},
        },
    }), encoding="utf-8-sig")
    cfg = AppConfig.load_json(path)
    before = cfg.to_dict()
    panel = BleDevicePanel(cfg.emg, downgrade_confirmer=lambda _: True)
    filters = EmgProcessingPanel(cfg.emg)
    panel.sampling_changed.connect(filters.refresh_sampling)
    requests = []
    panel.connection_requested.connect(requests.append)
    try:
        panel.set_devices([{"device_id": source.device_id, "name": "Test"}])
        panel._connect_scanned_device(source.device_id)
        panel.connect_button.click()
        assert not requests and not panel.connect_button.isEnabled()
        assert cfg.to_dict() == before and cfg.emg.sample_rate_hz == 1949
        assert panel.high_rate_hint.isHidden()
        assert "改为 1000 Hz" in panel.hover_help.resolve_text(panel.ble_rate)
        assert "可选 250、500、1000、1200、2000 Hz" in panel.protocol_rate_hint.label.text()
        assert not transport.written_opcodes
        panel.ble_rate.setCurrentIndex(panel.ble_rate.findData(1000))
        before["emg"]["sample_rate_hz"] = 1000
        assert cfg.to_dict() == before
        assert (filters.lowcut.value(), filters.highcut.value()) == (16.3, 49.9)
        assert panel.protocol_rate_hint.isHidden()
        panel.connect_button.click()
        assert len(requests) == 1 and requests[0]["emg_config"] == before["emg"]
        cmd = ControlCommandType
        role = ProcessRole.P2_EMG
        ready = _send_cmd(p2, role, cmd.CONFIGURE_DEVICE, requests[0])[-1]
        assert ready.event_type == StatusEventType.DEVICE_CONFIGURED
        assert transport.written_opcodes[-2:] == [V5Opcode.SET_CONFIG, V5Opcode.START_STREAM]
        assert source.last_set_config_response.sample_rate_hz == 1000
        assert p2.pipeline.config.fs == grid
        assert (p2.pipeline.config.lowcut_hz, p2.pipeline.config.highcut_hz) == (16.3, 49.9)

        payload = {"session_id": "s027", "mode": "emg_only", "config": cfg.to_dict()}
        storage = ProcessRole.P4_STORAGE
        _send_cmd(p4, storage, cmd.START_SESSION, payload)
        started = _send_cmd(p2, role, cmd.START_SESSION, payload)[-1]
        assert started.event_type == StatusEventType.SESSION_STARTED
        for i in range(500):
            transport.push_fad3_packet(_make_v5_fad3_packet(
                stream_id=source.active_stream_id, pkt_seq=i,
                start_slot=6 * i, t0_us=1_000_000 + 6000 * i,
            ))
            clock.sleep(0.006)
            p2.acquire_and_process_once(0)
            p4.drain_and_write_once()
        stopped = _send_cmd(p2, role, cmd.STOP_SESSION)[-1].payload
        assert stopped["confirmed_missing_slots"] == 0
        assert stopped["tail_integrity"] == "verified"
        result = _send_cmd(p4, storage, cmd.STOP_SESSION, {
            "session_id": "s027", "producers_complete": stopped["session_success"],
            "emg_batches_enqueued": stopped["data_accounting"]["enqueued"],
            "emg_samples_enqueued": stopped["sample_accounting"]["enqueued"],
            "emg_quality_metrics": stopped["quality_metrics"],
            **{k: stopped[k] for k in ("standardized_rows", "resampling_quality",
                                       "reorder_quality", "filter_epochs", "tail_integrity",
                                       "raw_slot_segments", "disconnect_count",
                                       "recording_duration_sec")},
        })[-1]
        with ZipFile(result.payload["bundle_summary"]["zip_path"]) as bundle:
            assert len(bundle.read("emg_raw.csv").splitlines()) - 1 == 3000
            assert len(bundle.read("emg.csv").splitlines()) - 1 == 3 * grid
    finally:
        source.disconnect()
        panel.deleteLater()
        filters.deleteLater()
        app.processEvents()


# ---------------------------------------------------------------------------
# 2. Single-segment joint time alignment (ED-010 / P0-6) & emg_only bypass
# ---------------------------------------------------------------------------


def test_single_segment_joint_sync_drift_delay_jitter_and_zero_compressed_frames(
    tmp_path: Path,
) -> None:
    """Inject +35 ppm drift, 18 ms fixed downlink delay, +200 ms burst BLE queue spikes,
    and low-frequency CLOCK_PROBE samples; verify < 2 ppm slope error, < 2 ms intercept error,
    high confidence, and zero < 1 ms compressed 30 FPS vision frames.
    """
    true_drift_ppm = 35.0
    a_true = 1.0 + true_drift_ppm * 1e-6  # host_s = a_true * stream_s + b_true
    b_true = 500.0  # host clock starts at 500 s when stream_s = 0 s
    d0_down_s = 0.018  # 18 ms fixed downlink delay
    stream_origin_s = 1234.5  # hardware timer was already at 1234.5 s when session started

    spool = FinalAlignmentSpool(tmp_path, mode="continuous")
    try:
        # 120 seconds of FAD3 packets at ~6 ms cadence with periodic +200 ms BLE queue spikes
        anchors = []
        for idx in range(0, 12000):
            stream_s = idx * 0.010  # 10 ms per anchor over 120 s
            jitter_s = 0.200 if (idx % 11 == 3 or idx % 17 == 5) else (idx % 5) * 0.0002
            host_s = a_true * stream_s + b_true + d0_down_s + jitter_s
            dev_us = int(round((stream_origin_s + stream_s) * 1e6))
            anchors.append((int(round(host_s * 1e9)), stream_s, idx * 6 + 5, dev_us))
        spool.anchors(anchors)

        # Low-frequency CLOCK_PROBE at t=0, 60, 120 s (plus one high-RTT outlier and one conflict)
        probe_specs = [
            (1, 0.5, 0.010, 0.0004),    # 10 ms RTT (symmetric 5 ms each way)
            (2, 60.0, 0.012, 0.0004),   # 12 ms RTT
            (3, 120.0, 0.011, 0.0004),  # 11 ms RTT
            (4, 90.0, 0.070, 0.0004),   # 70 ms RTT outlier (must be filtered out)
        ]
        for txn_id, stream_s, rtt_s, dwell_s in probe_specs:
            t2_dev_us = int(round((stream_origin_s + stream_s) * 1e6))
            t3_dev_us = int(round((stream_origin_s + stream_s + dwell_s) * 1e6))
            t2_host_true = a_true * stream_s + b_true
            t3_host_true = a_true * (stream_s + dwell_s) + b_true
            # Symmetric uplink/downlink for clean ground-truth verification
            t1_host_ns = int(round((t2_host_true - rtt_s / 2.0) * 1e9))
            t4_host_ns = int(round((t3_host_true + rtt_s / 2.0) * 1e9))
            spool.clock_probe(
                V5ClockProbeSample(
                    txn_id=txn_id,
                    t1_host_ns=t1_host_ns,
                    t2_dev_us=t2_dev_us,
                    t3_dev_us=t3_dev_us,
                    t4_host_ns=t4_host_ns,
                )
            )
        # Ambiguous retransmitted txn_id=99 with conflicting timestamps must be rejected
        spool.clock_probe(
            ClockProbeRecord(99, 505_000_000_000, 1239_500_000, 1239_500_400, 505_010_000_000)
        )
        spool.clock_probe(
            ClockProbeRecord(99, 505_100_000_000, 1239_600_000, 1239_600_400, 505_110_000_000)
        )

        # 30 FPS vision frames across 30 seconds (900 frames)
        coords = np.linspace(0.01, 0.30, HAND_LANDMARK_COUNT * 3, dtype=np.float64).reshape(
            HAND_LANDMARK_COUNT, 3
        )
        frames = [
            spool.pack_frame(
                int(round((b_true + i / 30.0) * 1e9)),
                i + 1,
                i / 30.0,
                i / 30.0,
                coords,
                True,
            )
            for i in range(900)
        ]
        spool.frames(frames)

        summary = spool.finalize(tmp_path, "continuous")
    finally:
        spool.close(remove=True)

    assert summary["valid"] is True
    assert summary["method"] == "single_segment_joint_fit"
    assert summary["alignment_confidence"] == "high"
    assert abs(summary["slope_ppm"] - true_drift_ppm) < 2.0
    assert abs(summary["b_hat"] - b_true) < 0.002  # < 2 ms
    assert abs(summary["d0_down_ms"] - 18.0) < 2.0
    assert summary["clock_probes"] == 4
    assert summary["selected_clock_probes"] == 3
    assert summary["rejected_clock_probes"] == 2
    assert summary["compressed_frames_lt_1ms"] == 0
    assert summary["timestamp_regressions"] == 0

    with (tmp_path / "hand_landmarks.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 900
    ts = np.array([float(r["timestamp"]) for r in rows], dtype=np.float64)
    dts = np.diff(ts)
    assert np.all(dts > 0.030) and np.all(dts < 0.036)

    with (tmp_path / "alignment_anchors.csv").open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == ANCHOR_COLUMNS
        kinds = {r["kind"] for r in reader}
    assert kinds == {"fad3_last_env", "clock_probe"}


def test_alignment_confidence_tiers_and_degraded_modes() -> None:
    anchors = [(int((100.0 + i) * 1e9), float(i), i, i * 1_000_000) for i in range(40)]

    # No CLOCK_PROBE -> degraded_oneway_only
    oneway = fit_single_segment_joint_alignment(anchors, ())
    assert oneway.alignment_confidence == "degraded_oneway_only"
    assert oneway.b_hat == pytest.approx(100.0, abs=1e-6)
    assert oneway.rtt_min_ms is None

    # 1 probe with 55 ms RTT -> moderate
    mod = fit_single_segment_joint_alignment(
        anchors,
        [ClockProbeRecord(1, 109_972_500_000, 10_000_000, 10_000_000, 110_027_500_000)],
    )
    assert mod.alignment_confidence == "moderate"
    assert mod.rtt_min_ms == pytest.approx(55.0, abs=0.1)

    # High RTT > 80 ms -> degraded_high_rtt
    high_rtt = fit_single_segment_joint_alignment(
        anchors,
        [
            ClockProbeRecord(1, 109_950_000_000, 10_000_000, 10_000_000, 110_050_000_000),
            ClockProbeRecord(2, 119_950_000_000, 20_000_000, 20_000_000, 120_050_000_000),
        ],
    )
    assert high_rtt.alignment_confidence == "degraded_high_rtt"

    # Out-of-bounds physical slope (> 1.001) clamps to 1.0 and degrades confidence
    bad_slope_anchors = [
        (int((100.0 + i * 1.005) * 1e9), float(i), i, i * 1_000_000) for i in range(40)
    ]
    clamped = fit_single_segment_joint_alignment(
        bad_slope_anchors,
        [
            ClockProbeRecord(1, 109_995_000_000, 10_000_000, 10_000_000, 110_005_000_000),
            ClockProbeRecord(2, 119_995_000_000, 20_000_000, 20_000_000, 120_005_000_000),
        ],
    )
    assert clamped.slope_clamped is True
    assert clamped.a_hat == 1.0
    assert clamped.alignment_confidence == "degraded_high_rtt"


def test_emg_only_bypasses_alignment_spool_and_sqlite(tmp_path: Path) -> None:
    aligner = SingleSegmentTimeAligner(mode="emg_only")
    assert aligner.bypassed is True
    aligner.add_fad3_last_anchor(1_000_000_000, 0.0)
    assert aligner.fit().alignment_confidence == "not_applicable"

    spool_dir = tmp_path / "direct_spool"
    spool_dir.mkdir()
    spool = FinalAlignmentSpool(spool_dir, mode="emg_only")
    assert spool.bypassed is True
    assert not (spool_dir / "alignment.sqlite3").exists()
    res = spool.finalize(spool_dir, "emg_only")
    assert res["method"] == "bypassed_emg_only"
    assert res["alignment_confidence"] == "not_applicable"
    assert not (spool_dir / "alignment_anchors.csv").exists()
    spool.close(remove=True)

    writer = SessionBundleWriter(
        data_root_dir=tmp_path,
        session_id="emg_only_session",
        mode="emg_only",
        sample_rate_hz=1000,
    )
    batch = EmgBatch(
        source_kind="mock",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        t_host_mono_ns=np.array([10_000_000_000, 10_001_000_000], dtype=np.int64),
        t_device_s=np.array([0.0, 0.001], dtype=np.float64),
        raw_uv=np.zeros((2, 16), dtype=np.float64),
    )
    writer.write_emg_batch(batch)
    assert not (writer.partial_dir / "alignment.sqlite3").exists()
    summary = writer.finalize()
    assert summary.quality["cross_stream_alignment"]["method"] == "bypassed_emg_only"
    with ZipFile(summary.zip_path) as zf:
        names = set(zf.namelist())
        assert "alignment_anchors.csv" not in names
        assert "hand_landmarks.csv" not in names
        assert "events.csv" not in names
        assert "emg.csv" in names and "emg_raw.csv" in names


# ---------------------------------------------------------------------------
# 3. Vision 30 FPS accounting separation, zero fake-hand, lazy VideoFramePool
# ---------------------------------------------------------------------------


def test_vision_busy_skip_and_no_hand_accounting_conservation_and_no_zero_fake_hand() -> None:
    started = threading.Event()
    release_first = threading.Event()

    class MixedBackend(SimulatedDetectorBackend):
        def detect(self, frame, timestamp_ms):
            if frame.seq_num == 1:
                started.set()
                assert release_first.wait(3.0)
            if frame.seq_num % 2 == 0:
                return RawHandDetection(
                    hand_detected=False,
                    world_landmarks_m=None,
                    norm_landmarks_xy=None,
                    handedness=None,
                    handedness_score=None,
                )
            return super().detect(frame, timestamp_ms)

    cfg = AppConfig(vision=VisionConfig(width=32, height=24, target_fps=30, record_raw_video=False))
    source = SyntheticCameraSource(width=32, height=24, target_fps=30.0, realtime_pacing=False)
    runtime = P3VisionRuntime(
        cfg,
        queue.Queue(),
        queue.Queue(),
        source=source,
        detector_backend=MixedBackend(),
        enable_shm_preview=False,
        async_inference=True,
        realtime_synthetic_pacing=False,
    )
    try:
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.START_SESSION,
                target_role=ProcessRole.P3_VISION,
                command_id="start-vis",
                payload={"session_id": "vis-accounting", "mode": "continuous"},
            )
        )
        # Frame 1 starts inference and blocks inside MixedBackend
        runtime.capture_and_dispatch_once()
        assert started.wait(1.0)
        # Frames 2..15 arrive while worker is busy -> 13 busy overwrites, frame 15 stays pending
        for _ in range(14):
            runtime.capture_and_dispatch_once()
        release_first.set()
        assert runtime.runner.wait_until_idle(3.0)
        # Send 6 more frames paced one-by-one so even frames hit no_hand and odd frames detect hand
        for _ in range(6):
            runtime.capture_and_dispatch_once()
            assert runtime.runner.wait_until_idle(2.0)

        diag = runtime.build_diagnostics()
        assert diag.captured_frames == 21
        assert diag.skipped_busy_frames == 13
        assert diag.submitted_frames == 8
        assert diag.captured_frames == diag.submitted_frames + diag.skipped_busy_frames
        assert diag.hand_detected_frames > 0
        assert diag.no_hand_frames > 0
        assert diag.submitted_frames >= diag.hand_detected_frames + diag.no_hand_frames
        assert diag.inferred_frames == diag.hand_detected_frames + diag.no_hand_frames
        assert diag.hand_detected_frames == diag.tracked_hand_frames
    finally:
        release_first.set()
        runtime.close_resources()

    # Zero-coordinate fake-hand and non-finite coordinates are rejected for hand_landmarks.csv
    zero_fake = HandLandmarkFrame(
        camera_id="cam0",
        seq_num=1,
        t_host_mono_ns=1_000_000_000,
        timestamp_s=1.0,
        hand_detected=True,
        world_landmarks_m=np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float64),
        norm_landmarks_xy=np.full((HAND_LANDMARK_COUNT, 2), 0.5, dtype=np.float64),
        handedness="right",
        handedness_score=0.9,
        inference_latency_ms=3.0,
    )
    assert zero_fake.should_write_csv_row() is False
    assert zero_fake.to_csv_row() is None

    nan_world = np.ones((HAND_LANDMARK_COUNT, 3), dtype=np.float64) * 0.05
    nan_world[5, 2] = float("nan")
    nan_frame = HandLandmarkFrame(
        camera_id="cam0",
        seq_num=2,
        t_host_mono_ns=1_033_333_333,
        timestamp_s=1.033333,
        hand_detected=True,
        world_landmarks_m=nan_world,
        norm_landmarks_xy=np.full((HAND_LANDMARK_COUNT, 2), 0.5, dtype=np.float64),
        handedness="right",
        handedness_score=0.9,
        inference_latency_ms=3.0,
    )
    assert nan_frame.should_write_csv_row() is False
    assert _make_valid_hand_frame(3, 1_066_666_666, 1.066667).should_write_csv_row() is True


def test_video_frame_pool_lazy_allocation_and_release_on_disable_or_emg_only(
    tmp_path: Path,
) -> None:
    # Direct VideoFramePool lazy contract
    pool = VideoFramePool(640, 480, 32 * 1024 * 1024, capacity=4)
    assert pool.allocated_bytes == 0
    assert pool.is_allocated is False

    # StreamingVideoRecorder does not allocate until start()
    rec = StreamingVideoRecorder(
        data_root_dir=tmp_path,
        session_id="lazy_rec",
        width=640,
        height=480,
        frame_pool=pool,
        buffer_budget_bytes=32 * 1024 * 1024,
    )
    assert pool.allocated_bytes == 0
    rec.start()
    assert pool.allocated_bytes == 4 * 640 * 480 * 3
    assert pool.is_allocated is True
    with pytest.raises(RuntimeError, match="in use"):
        pool.release()
    rec.close()
    assert pool.in_use is False
    pool.release()
    assert pool.allocated_bytes == 0
    assert pool.is_allocated is False

    # P3VisionRuntime: record_raw_video=False allocates 0 bytes; switching to emg_only releases pool
    cfg_no_vid = AppConfig(
        data_root_dir=str(tmp_path),
        vision=VisionConfig(width=32, height=24, record_raw_video=False),
    )
    runtime = P3VisionRuntime(
        cfg_no_vid,
        queue.Queue(),
        queue.Queue(),
        enable_shm_preview=False,
        async_inference=False,
        realtime_synthetic_pacing=False,
    )
    try:
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.START_SESSION,
                target_role=ProcessRole.P3_VISION,
                command_id="s1",
                payload={"session_id": "no-vid", "mode": "continuous"},
            )
        )
        assert runtime._recorder_frame_pool is None
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.STOP_SESSION,
                target_role=ProcessRole.P3_VISION,
                command_id="s1-stop",
            )
        )
        runtime._stop_thread.join(timeout=5)

        # Start one session with raw video -> allocates pool
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.START_SESSION,
                target_role=ProcessRole.P3_VISION,
                command_id="s2",
                payload={"session_id": "with-vid", "mode": "continuous", "record_raw_video": True},
            )
        )
        allocated_pool = runtime._recorder_frame_pool
        assert allocated_pool is not None and allocated_pool.allocated_bytes > 0
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.STOP_SESSION,
                target_role=ProcessRole.P3_VISION,
                command_id="s2-stop",
            )
        )
        runtime._stop_thread.join(timeout=5)

        # Switching config to emg_only immediately releases VideoFramePool memory
        emg_only_cfg = AppConfig(
            data_root_dir=str(tmp_path),
            collection_mode="emg_only",
            vision=VisionConfig(width=32, height=24, record_raw_video=False),
        )
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.UPDATE_CONFIG,
                target_role=ProcessRole.P3_VISION,
                command_id="switch-emg-only",
                payload={"config": emg_only_cfg.to_dict()},
            )
        )
        assert runtime._recorder_frame_pool is None
        assert allocated_pool.allocated_bytes == 0
    finally:
        runtime.close_resources()


# ---------------------------------------------------------------------------
# 4. Discrete complete-trial isolation (DEC-028 / P0-3) & event queue accounting
# ---------------------------------------------------------------------------


def test_discrete_events_csv_isolates_complete_detected_trials_only(tmp_path: Path) -> None:
    writer = SessionBundleWriter(
        data_root_dir=tmp_path,
        session_id="discrete_isolation",
        mode="discrete",
        sample_rate_hz=1000,
    )
    for idx in range(20):
        t_s = float(idx)
        writer.write_emg_batch(
            EmgBatch(
                source_kind="mock",
                device_id="AA:BB:CC:DD:EE:01",
                seq_start=idx,
                t_host_mono_ns=np.array([int((100.0 + t_s) * 1e9)], dtype=np.int64),
                t_device_s=np.array([t_s], dtype=np.float64),
                raw_uv=np.zeros((1, 16), dtype=np.float64),
            )
        )

    mixed_trials = [
        DiscreteGestureEvent(
            start=1.0,
            end=1.8,
            name="左",
            trial_no=1,
            onset_host_mono_ns=101_000_000_000,
            offset_host_mono_ns=101_800_000_000,
            detection_status=DiscreteDetectionStatus.DETECTED.value,
        ),
        DiscreteGestureEvent(
            start=3.0,
            end=4.5,
            name="右",
            trial_no=2,
            onset_host_mono_ns=103_000_000_000,
            offset_host_mono_ns=104_500_000_000,
            detection_status=DiscreteDetectionStatus.TIMEOUT_TRUNCATED.value,
        ),
        DiscreteGestureEvent(
            start=6.0,
            end=9.0,
            name="前",
            trial_no=3,
            window_start_host_mono_ns=106_000_000_000,
            detection_status=DiscreteDetectionStatus.TIMEOUT_NO_MOTION.value,
        ),
        DiscreteGestureEvent(
            start=10.0,
            end=13.0,
            name="后",
            trial_no=4,
            window_start_host_mono_ns=110_000_000_000,
            detection_status=DiscreteDetectionStatus.UNCERTAIN.value,
        ),
        DiscreteGestureEvent(
            start=14.0,
            end=15.0,
            name="左",
            trial_no=5,
            onset_host_mono_ns=114_000_000_000,
            offset_host_mono_ns=115_000_000_000,
            detection_status=DiscreteDetectionStatus.ABORTED.value,
        ),
        DiscreteGestureEvent(
            start=16.0,
            end=16.7,
            name="右",
            trial_no=6,
            onset_host_mono_ns=116_000_000_000,
            offset_host_mono_ns=116_700_000_000,
            detection_status=DiscreteDetectionStatus.DETECTED.value,
        ),
    ]
    for ev in mixed_trials:
        writer.write_discrete_event(ev)

    summary = writer.finalize()
    events_rows = _read_zip_csv(summary.zip_path, "events.csv")
    timing_rows = _read_zip_csv(summary.zip_path, "events_timing.csv")

    assert len(events_rows) == 2
    assert [r["name"] for r in events_rows] == ["左", "右"]
    assert all(float(r["end"]) > float(r["start"]) for r in events_rows)

    assert len(timing_rows) == 6
    assert [r["detection_status"] for r in timing_rows] == [
        "detected",
        "timeout_truncated",
        "timeout_no_motion",
        "uncertain",
        "aborted",
        "detected",
    ]
    assert [r["row"] for r in timing_rows] == ["1", "", "", "", "", "2"]
    align_q = summary.quality["cross_stream_alignment"]
    assert align_q["complete_detected_trials"] == 2
    assert align_q["total_discrete_trials"] == 6
    assert summary.quality["discrete_events_written"] == 2
    assert summary.quality["discrete_events_received"] == 6


def test_discrete_event_queue_overflow_accounting_conservation() -> None:
    bounded_ev_q: queue.Queue[DiscreteGestureEvent] = queue.Queue(maxsize=2)
    runtime = P3VisionRuntime(
        AppConfig(),
        queue.Queue(),
        queue.Queue(),
        discrete_event_queue=bounded_ev_q,
        enable_shm_preview=False,
        async_inference=False,
        realtime_synthetic_pacing=False,
    )
    try:
        for idx in range(5):
            runtime._enqueue_discrete_event(
                DiscreteGestureEvent(
                    start=float(idx),
                    end=float(idx) + 0.5,
                    name="左",
                    trial_no=idx + 1,
                )
            )
        diag = runtime.build_diagnostics()
        telemetry = runtime.build_telemetry_payload()

        assert diag.generated_events == 5
        assert diag.enqueued_events == 2
        assert diag.event_queue_drop_overflow == 3
        assert diag.generated_events == diag.enqueued_events + diag.event_queue_drop_overflow

        assert telemetry["generated_events"] == 5
        assert telemetry["enqueued_events"] == 2
        assert telemetry["event_queue_drop_overflow"] == 3
        assert bounded_ev_q.qsize() == 2
    finally:
        runtime.close_resources()


def test_mediapipe_runner_sync_infer_maintains_submitted_accounting() -> None:
    runner = MediaPipeHandRunner(backend=SimulatedDetectorBackend())
    source = SyntheticCameraSource(width=16, height=12, no_hand_every_n=2)
    source.start_session()
    try:
        for _ in range(4):
            pkt = source.read_frame()
            assert pkt is not None
            runner.infer_frame(pkt)
        assert runner.submitted_frames == 4
        assert runner.skipped_busy_frames == 0
        assert runner.hand_detected_frames == 2
        assert runner.no_hand_frames == 2
        assert runner.submitted_frames == runner.hand_detected_frames + runner.no_hand_frames
    finally:
        runner.close()
        source.close()
