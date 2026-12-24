"""S008 tests for P4 output merging, constant-memory dual-EMG bundle writer, and GC engine."""

from __future__ import annotations

import csv
import json
import os
import queue
import time
import zipfile
from pathlib import Path

import numpy as np

from emg_client.config.models import AppConfig, GarbageCollectionConfig, VisionConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.emg.contracts import EmgBatch
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.pipeline import EmgPipeline
from emg_client.processes.p4_storage import P4StorageRuntime
from emg_client.processes.supervisor import ProcessSupervisor
from emg_client.storage.bundle_writer import (
    BUNDLE_FILE_FORMAT,
    BUNDLE_SCHEMA,
    BUNDLE_SCHEMA_VERSION,
    DEFAULT_PRODUCER,
    DEFAULT_SOURCE,
    EMG_CSV_COLUMNS,
    EVENTS_FILENAME,
    HAND_LANDMARKS_FILENAME,
    MANIFEST_FILENAME,
    PRIMARY_FILTERED_EMG_FILENAME,
    QUALITY_FILENAME,
    SIDECAR_RAW_EMG_FILENAME,
    SessionBundleWriter,
    compute_file_sha256,
)
from emg_client.storage.garbage_collector import StorageGarbageCollector
from emg_client.vision.contracts import (
    HAND_LANDMARK_COUNT,
    HAND_LANDMARK_CSV_COLUMNS,
    HandLandmarkFrame,
)
from emg_client.vision.discrete_gesture import (
    EVENT_CSV_COLUMNS,
    DiscreteDetectionStatus,
    DiscreteGestureEvent,
)
from emg_client.vision.offline_backfill import OfflineBackfillSummary
from emg_client.vision.quality import CaptureQuality
from emg_client.vision.time_alignment import EmgTimeAnchorBuffer
from emg_client.vision.video_recorder import VideoRecordingSummary

NS_PER_SEC = 1_000_000_000


def _current_rss_mib() -> float:
    """Read current process resident set size (RSS) in MiB on Linux/POSIX."""
    statm = Path("/proc/self/statm")
    if statm.is_file():
        parts = statm.read_text(encoding="utf-8").split()
        if len(parts) >= 2:
            resident_pages = int(parts[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (resident_pages * page_size) / (1024.0 * 1024.0)
    return 0.0


def _make_hand_frame(
    seq_num: int,
    t_host_mono_ns: int,
    timestamp_s: float,
    *,
    hand_detected: bool = True,
    handedness: str = "Right",
    handedness_score: float = 0.96,
    base_val: float = 0.01,
) -> HandLandmarkFrame:
    if not hand_detected:
        return HandLandmarkFrame(
            camera_id="cam0",
            seq_num=seq_num,
            t_host_mono_ns=t_host_mono_ns,
            timestamp_s=timestamp_s,
            hand_detected=False,
            world_landmarks_m=None,
            norm_landmarks_xy=None,
            handedness=None,
            handedness_score=None,
            inference_latency_ms=3.2,
            quality=CaptureQuality.no_hand(),
        )
    world = np.full((HAND_LANDMARK_COUNT, 3), base_val, dtype=np.float64)
    for idx in range(HAND_LANDMARK_COUNT):
        world[idx, 0] = base_val + idx * 0.001
        world[idx, 1] = -base_val - idx * 0.001
        world[idx, 2] = base_val * 0.5
    norm_xy = np.full((HAND_LANDMARK_COUNT, 2), 0.5, dtype=np.float64)
    return HandLandmarkFrame(
        camera_id="cam0",
        seq_num=seq_num,
        t_host_mono_ns=t_host_mono_ns,
        timestamp_s=timestamp_s,
        hand_detected=True,
        world_landmarks_m=world,
        norm_landmarks_xy=norm_xy,
        handedness=handedness,
        handedness_score=handedness_score,
        inference_latency_ms=4.1,
        quality=CaptureQuality.evaluate(
            handedness=handedness,
            handedness_score=handedness_score,
            points_xy=norm_xy,
            fps=60.0,
        ),
    )


def test_continuous_bundle_writer_dual_emg_flat_zip_and_offline_backfill(
    tmp_path: Path,
) -> None:
    """Verify DEC-011 dual-EMG CSVs, real manifest config, flat ZIP root, and S016 backfill."""
    data_root = tmp_path / "sessions"
    pipeline = EmgPipeline(EmgPipelineConfig(fs=1500.0))
    aligner = EmgTimeAnchorBuffer()

    writer = SessionBundleWriter(
        data_root_dir=data_root,
        session_id="cont_session_001",
        mode="continuous",
        sample_rate_hz=1500,
        rate_hint_fps=90,
        subject_id="SUBJ-08",
        time_aligner=aligner,
        buffer_rows=64,
    )
    writer.start()
    assert writer.partial_dir.is_dir()

    # Feed 600 samples across 6 batches (intentionally > 500 Android warmup threshold)
    host_base_ns = 10 * NS_PER_SEC
    emg_base_s = 500.0
    all_raw_rows: list[np.ndarray] = []
    all_filtered_rows: list[np.ndarray] = []

    for b_idx in range(6):
        n = 100
        seq_start = b_idx * n
        idx_arr = np.arange(seq_start, seq_start + n, dtype=np.float64)
        t_dev = emg_base_s + idx_arr / 1500.0
        t_host = host_base_ns + np.rint((idx_arr / 1500.0) * NS_PER_SEC).astype(np.int64)
        # Create raw waveform with DC offset + 50Hz powerline + 80Hz EMG so filtering alters it
        raw_uv = np.empty((n, 16), dtype=np.float64)
        for ch in range(16):
            raw_uv[:, ch] = (
                250.0
                + 40.0 * np.sin(2.0 * np.pi * 80.0 * (idx_arr / 1500.0) + ch * 0.1)
                + 15.0 * np.sin(2.0 * np.pi * 50.0 * (idx_arr / 1500.0))
            )
        raw_batch = EmgBatch(
            source_kind="mock",
            device_id="AA:BB:CC:DD:EE:08",
            seq_start=seq_start,
            t_host_mono_ns=t_host,
            t_device_s=t_dev,
            raw_uv=raw_uv,
        )
        processed = pipeline.process_batch(raw_batch)
        assert processed.filtered_uv is not None
        all_raw_rows.append(raw_uv)
        all_filtered_rows.append(processed.filtered_uv)
        writer.write_emg_batch(processed)

    expected_raw = np.vstack(all_raw_rows)
    expected_filtered = np.vstack(all_filtered_rows)
    assert not np.allclose(expected_raw, expected_filtered)

    # Stream real-time vision frames (including 1 no-hand frame that must be skipped)
    writer.write_hand_landmark_frame(
        _make_hand_frame(1, host_base_ns + int(0.05 * NS_PER_SEC), 0.05, hand_detected=True)
    )
    writer.write_hand_landmark_frame(
        _make_hand_frame(2, host_base_ns + int(0.10 * NS_PER_SEC), 0.10, hand_detected=False)
    )
    writer.write_hand_landmark_frame(
        _make_hand_frame(3, host_base_ns + int(0.15 * NS_PER_SEC), 0.15, hand_detected=True)
    )
    assert writer.hand_landmark_rows_written == 2

    # Simulate S016 post-capture offline full-frame backfill replacing hand_landmarks.csv
    backfilled_frames = [
        _make_hand_frame(
            seq_num=i + 1,
            t_host_mono_ns=host_base_ns + int((i * 0.02) * NS_PER_SEC),
            timestamp_s=i * 0.02,
            hand_detected=(i != 2),  # 1 no-hand frame out of 6
            handedness="Left",
            base_val=0.05 + i * 0.01,
        )
        for i in range(6)
    ]
    replaced_rows = writer.replace_hand_landmarks(backfilled_frames)
    assert replaced_rows == 5

    rec_summary = VideoRecordingSummary(
        session_id="cont_session_001",
        camera_id="cam0",
        enabled=True,
        codec_fourcc="MJPG",
        container_ext=".avi",
        video_path=str(data_root / "videos" / "cont_session_001" / "cam0_raw.avi"),
        frames_csv_path=str(data_root / "videos" / "cont_session_001" / "cam0_frames.csv"),
        width=1920,
        height=1080,
        target_fps=90.0,
        submitted_frames=6,
        written_frames=6,
        dropped_frames=0,
        bytes_written=123456,
        write_errors=0,
        peak_queue_depth=2,
        finalized=True,
        partial_cleaned=True,
    )
    bf_summary = OfflineBackfillSummary(
        session_id="cont_session_001",
        camera_id="cam0",
        video_path=rec_summary.video_path or "",
        frames_csv_path=rec_summary.frames_csv_path or "",
        output_csv_path=None,
        total_video_frames=6,
        inferred_frames=6,
        tracked_hand_frames=5,
        no_hand_frames=1,
        csv_rows_written=5,
        elapsed_ms=12.4,
        active_delegate="simulated",
        completed=True,
    )

    summary = writer.finalize(
        filter_epochs=[ep.to_dict() for ep in pipeline.epoch_history],
        video_recording=rec_summary,
        offline_backfill=bf_summary,
    )

    # 1. Verify .partial cleanup and whole-bundle SHA-256
    assert summary.partial_dir_cleaned is True
    assert not writer.partial_dir.exists()
    assert not (data_root / "cont_session_001.zip.partial").exists()
    zip_path = Path(summary.zip_path)
    assert zip_path.is_file()
    actual_size, actual_sha = compute_file_sha256(zip_path)
    assert summary.zip_size_bytes == actual_size
    assert summary.zip_sha256 == actual_sha
    assert summary.emg_rows == 600
    assert summary.emg_raw_rows == 600
    assert summary.hand_landmark_rows == 5
    assert summary.hand_side == "left"
    assert summary.offline_backfill_applied is True

    # 2. Verify flat ZIP structure compatible with SessionBundleReader.java
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert names == {
            "emg_timing.csv",
            "emg_quality_intervals.csv",
            "emg_slot_gaps.csv",
            "emg_status.rle.csv",
            "alignment_anchors.csv",
            "vision_timing.csv",
            MANIFEST_FILENAME,
            PRIMARY_FILTERED_EMG_FILENAME,
            SIDECAR_RAW_EMG_FILENAME,
            HAND_LANDMARKS_FILENAME,
            QUALITY_FILENAME,
        }
        assert all("/" not in name and "\\" not in name for name in names)

        manifest_data = json.loads(zf.read(MANIFEST_FILENAME).decode("utf-8"))
        assert manifest_data["schema"] == BUNDLE_SCHEMA
        assert manifest_data["schema_version"] == BUNDLE_SCHEMA_VERSION
        assert manifest_data["file_format"] == BUNDLE_FILE_FORMAT
        assert manifest_data["producer"] == DEFAULT_PRODUCER
        assert manifest_data["source"] == DEFAULT_SOURCE
        assert manifest_data["sample_rate_hz"] == 1500
        assert manifest_data["rate_hint_fps"] == 90
        assert manifest_data["hand_side"] == "left"
        assert manifest_data["mode"] == "continuous"
        assert manifest_data["subject_id"] == "SUBJ-08"

        files_by_stream = {fd["stream"]: fd for fd in manifest_data["files"]}
        assert set(files_by_stream.keys()) == {
            "emg", "emg_raw", "emg_timing", "emg_slot_gaps", "hand_landmarks", "quality",
            "alignment_anchors", "vision_timing", "emg_status", "emg_quality_intervals"
        }
        assert files_by_stream["emg"]["path"] == "emg.csv"
        assert files_by_stream["emg"]["sample_rate_hz"] == 1500
        assert files_by_stream["emg"]["signal_stage"] == "passthrough_filtered"
        assert files_by_stream["emg"]["rows"] == 600
        assert files_by_stream["emg_raw"]["path"] == "emg_raw.csv"
        assert files_by_stream["emg_raw"]["signal_stage"] == "raw_arrival"
        assert files_by_stream["emg_raw"]["rows"] == 600
        assert files_by_stream["hand_landmarks"]["rate_hint_fps"] == 90
        assert files_by_stream["hand_landmarks"]["coord_frame"] == "mediapipe_world"
        assert files_by_stream["hand_landmarks"]["units"] == "m"
        assert files_by_stream["hand_landmarks"]["landmark_layout"] == "mediapipe21"
        assert files_by_stream["hand_landmarks"]["rows"] == 5

        # 3. Verify emg.csv (filtered) vs emg_raw.csv (100% raw unfiltered) sample-by-sample
        emg_lines = zf.read(PRIMARY_FILTERED_EMG_FILENAME).decode("utf-8").strip().splitlines()
        raw_lines = zf.read(SIDECAR_RAW_EMG_FILENAME).decode("utf-8").strip().splitlines()
        assert emg_lines[0].split(",") == list(EMG_CSV_COLUMNS)
        assert raw_lines[0].split(",") == list(EMG_CSV_COLUMNS)
        assert len(emg_lines) == 601
        assert len(raw_lines) == 601

        parsed_filt = np.loadtxt(emg_lines[1:], delimiter=",")
        parsed_raw = np.loadtxt(raw_lines[1:], delimiter=",")
        assert parsed_filt.shape == (600, 17)
        assert parsed_raw.shape == (600, 17)
        np.testing.assert_allclose(parsed_filt[:, 0], parsed_raw[:, 0], atol=1e-6)
        np.testing.assert_allclose(parsed_filt[:, 1:], expected_filtered, atol=1e-5)
        np.testing.assert_allclose(parsed_raw[:, 1:], expected_raw, atol=1e-5)

        # 4. Verify hand_landmarks.csv aligned timestamps and 64 columns
        hand_lines = zf.read(HAND_LANDMARKS_FILENAME).decode("utf-8").strip().splitlines()
        assert hand_lines[0].split(",") == list(HAND_LANDMARK_CSV_COLUMNS)
        assert len(hand_lines) == 6  # 1 header + 5 tracked rows
        parsed_hand = np.loadtxt(hand_lines[1:], delimiter=",")
        assert parsed_hand.shape == (5, 64)
        # Timestamps should be aligned to EMG time axis (~500.0s .. 500.10s)
        assert np.all(parsed_hand[:, 0] >= 500.0 - 1e-6)
        assert np.all(parsed_hand[:, 0] <= 500.2 + 1e-6)

        # 5. Verify quality.json metadata and zero embedded video
        quality_data = json.loads(zf.read(QUALITY_FILENAME).decode("utf-8"))
        assert quality_data["source_kind"] == "mock"
        assert quality_data["is_mock_emg"] is True
        assert quality_data["offline_backfill_applied"] is True
        assert quality_data["video_recording"]["embedded_in_zip"] is False
        assert quality_data["emg_rows_written"] == 600
        assert quality_data["emg_raw_rows_written"] == 600


def test_discrete_bundle_writer_events_csv_alignment_and_contract(tmp_path: Path) -> None:
    """Verify discrete mode bundle (`emg.csv` + `emg_raw.csv` + `events.csv`) and alignment."""
    data_root = tmp_path / "sessions"
    aligner = EmgTimeAnchorBuffer()
    writer = SessionBundleWriter(
        data_root_dir=data_root,
        session_id="disc_session_001",
        mode="discrete",
        sample_rate_hz=2000,
        rate_hint_fps=60,
        time_aligner=aligner,
    )
    writer.start()

    host_base_ns = 20 * NS_PER_SEC
    emg_base_s = 1000.0
    n = 400
    idx_arr = np.arange(n, dtype=np.float64)
    t_dev = emg_base_s + idx_arr / 2000.0
    t_host = host_base_ns + np.rint((idx_arr / 2000.0) * NS_PER_SEC).astype(np.int64)
    raw_uv = np.ones((n, 16), dtype=np.float64) * 50.0
    filt_uv = np.ones((n, 16), dtype=np.float64) * 12.5

    writer.write_emg_batch(
        EmgBatch(
            source_kind="mock",
            device_id="AA:BB:CC:DD:EE:09",
            seq_start=0,
            t_host_mono_ns=t_host,
            t_device_s=t_dev,
            raw_uv=raw_uv,
            filtered_uv=filt_uv,
        )
    )

    # Event 1: detected gesture within [host_base + 0.04s, host_base + 0.14s]
    ev1 = DiscreteGestureEvent(
        start=0.0,
        end=0.0,
        name="左",
        kind="gesture",
        trial_no=1,
        gesture_code=1,
        onset_host_mono_ns=host_base_ns + int(0.04 * NS_PER_SEC),
        offset_host_mono_ns=host_base_ns + int(0.14 * NS_PER_SEC),
        detection_status=DiscreteDetectionStatus.DETECTED,
    )
    # Event 2: timeout_no_motion -> skipped from events.csv, recorded in quality.json
    ev2 = DiscreteGestureEvent(
        start=0.0,
        end=0.0,
        name="右",
        kind="gesture",
        trial_no=2,
        gesture_code=2,
        onset_host_mono_ns=None,
        offset_host_mono_ns=None,
        detection_status=DiscreteDetectionStatus.TIMEOUT_NO_MOTION,
    )
    # Event 3: timeout_truncated -> excluded from events.csv per DEC-028, kept in events_timing.csv
    ev3 = DiscreteGestureEvent(
        start=0.0,
        end=0.0,
        name="超时截断",
        kind="gesture",
        trial_no=3,
        gesture_code=3,
        onset_host_mono_ns=host_base_ns + int(0.06 * NS_PER_SEC),
        offset_host_mono_ns=host_base_ns + int(0.16 * NS_PER_SEC),
        detection_status=DiscreteDetectionStatus.TIMEOUT_TRUNCATED,
    )
    # Event 4: detected gesture with comma in name to verify CSV escaping
    ev4 = DiscreteGestureEvent(
        start=0.0,
        end=0.0,
        name="前,后",
        kind="gesture",
        trial_no=4,
        gesture_code=4,
        onset_host_mono_ns=host_base_ns + int(0.08 * NS_PER_SEC),
        offset_host_mono_ns=host_base_ns + int(0.18 * NS_PER_SEC),
        detection_status=DiscreteDetectionStatus.DETECTED,
    )

    assert writer.write_discrete_event(ev1) is True
    assert writer.write_discrete_event(ev2) is False
    assert writer.write_discrete_event(ev3) is False
    assert writer.write_discrete_event(ev4) is True

    summary = writer.finalize()
    assert summary.event_rows == 2
    assert summary.partial_dir_cleaned is True

    with zipfile.ZipFile(summary.zip_path, "r") as zf:
        assert set(zf.namelist()) == {
            "emg_timing.csv",
            "emg_quality_intervals.csv",
            "emg_slot_gaps.csv",
            "emg_status.rle.csv",
            "alignment_anchors.csv",
            "events_timing.csv",
            "motion_diagnostics.jsonl",
            MANIFEST_FILENAME,
            PRIMARY_FILTERED_EMG_FILENAME,
            SIDECAR_RAW_EMG_FILENAME,
            EVENTS_FILENAME,
            QUALITY_FILENAME,
        }
        events_text = zf.read(EVENTS_FILENAME).decode("utf-8").strip().splitlines()
        reader = list(csv.reader(events_text))
        assert tuple(reader[0]) == EVENT_CSV_COLUMNS
        assert len(reader) == 3
        assert abs(float(reader[1][0]) - 1000.04) < 1e-4
        assert abs(float(reader[1][1]) - 1000.14) < 1e-4
        assert reader[1][2] == "左"
        assert reader[1][3] == "gesture"
        assert abs(float(reader[2][0]) - 1000.08) < 1e-4
        assert abs(float(reader[2][1]) - 1000.18) < 1e-4
        assert reader[2][2] == "前,后"

        quality_data = json.loads(zf.read(QUALITY_FILENAME).decode("utf-8"))
        assert quality_data["discrete_events_received"] == 4
        assert quality_data["discrete_events_written"] == 2
        assert quality_data["discrete_status_counts"] == {
            "detected": 2,
            "timeout_no_motion": 1,
            "timeout_truncated": 1,
        }


def test_five_minute_2000hz_emg_120hz_vision_constant_memory_streaming(
    tmp_path: Path,
) -> None:
    """Stress-test 5-minute equivalent (600,000 EMG samples + 120Hz vision) streaming in P4.

    Verifies constant bounded memory (no OOM / linear heap growth) and 0 queue overflow drops.
    """
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cmd_q: queue.Queue[ControlCommand] = queue.Queue()
    status_q: queue.Queue = queue.Queue()

    runtime = P4StorageRuntime(
        config=cfg,
        cmd_queue=cmd_q,
        status_queue=status_q,
        buffer_rows=4000,
        vision_buffer_rows=512,
        run_gc_on_startup=True,
    )

    host_base_ns = 100 * NS_PER_SEC
    runtime.handle_command(
        ControlCommand(
            command_type=ControlCommandType.START_SESSION,
            target_role=ProcessRole.P4_STORAGE,
            command_id="start-5min",
            payload={
                "session_id": "stress_5min_2000hz",
                "mode": "continuous",
                "sample_rate_hz": 2000,
                "rate_hint_fps": 120,
                "start_host_mono_ns": host_base_ns,
            },
        )
    )
    assert runtime.session_active is True

    # 5 minutes @ 2000Hz = 600,000 EMG samples (300 chunks * 2000 = 1.2M dual-EMG rows)
    chunk_samples = 2000
    num_chunks = 300
    template_raw = np.linspace(-100.0, 100.0, chunk_samples * 16, dtype=np.float64).reshape(
        (chunk_samples, 16)
    )
    template_filt = template_raw * 0.8
    template_frame = _make_hand_frame(1, host_base_ns, 0.0, hand_detected=True)

    # Warm up first 10 chunks before measuring steady-state RSS delta
    for c_idx in range(num_chunks):
        if c_idx == 10:
            rss_after_warmup_mib = _current_rss_mib()
            peak_rss_mib = rss_after_warmup_mib

        seq_start = c_idx * chunk_samples
        t0_s = float(c_idx)
        t_dev = np.linspace(t0_s, t0_s + 0.9995, chunk_samples, dtype=np.float64)
        t_host = host_base_ns + np.rint(t_dev * NS_PER_SEC).astype(np.int64)
        batch = EmgBatch(
            source_kind="mock",
            device_id="AA:BB:CC:DD:EE:01",
            seq_start=seq_start,
            t_host_mono_ns=t_host,
            t_device_s=t_dev,
            raw_uv=template_raw,
            filtered_uv=template_filt,
        )
        runtime.ingest_emg_batch(batch)

        # Ingest representative 120Hz vision frames per second
        for f_sub in range(4):
            f_seq = c_idx * 4 + f_sub + 1
            f_host_ns = int(t_host[0]) + f_sub * int(0.25 * NS_PER_SEC)
            frame = HandLandmarkFrame(
                camera_id="cam0",
                seq_num=f_seq,
                t_host_mono_ns=f_host_ns,
                timestamp_s=t0_s + f_sub * 0.25,
                hand_detected=True,
                world_landmarks_m=template_frame.world_landmarks_m,
                norm_landmarks_xy=template_frame.norm_landmarks_xy,
                handedness="Right",
                handedness_score=0.98,
                inference_latency_ms=3.5,
                quality=template_frame.quality,
            )
            runtime.ingest_vision_item(frame)

        if c_idx >= 10 and (c_idx % 50 == 0 or c_idx == num_chunks - 1):
            cur_rss = _current_rss_mib()
            if cur_rss > peak_rss_mib:
                peak_rss_mib = cur_rss

    rss_delta_mib = peak_rss_mib - rss_after_warmup_mib
    assert rss_delta_mib < 35.0, (
        f"Unexpected RSS growth during 5-min streaming: {rss_delta_mib:.2f} MiB"
    )

    runtime.handle_command(
        ControlCommand(
            command_type=ControlCommandType.STOP_SESSION,
            target_role=ProcessRole.P4_STORAGE,
            command_id="stop-5min",
            payload={},
        )
    )
    assert runtime.session_active is False
    summary = runtime.last_finalize_summary
    assert summary is not None
    assert summary.emg_rows == 600_000
    assert summary.emg_raw_rows == 600_000
    assert summary.hand_landmark_rows == 1200
    assert summary.partial_dir_cleaned is True
    assert Path(summary.zip_path).is_file()
    assert runtime.emg_batch_accounting.drop_overflow == 0
    assert runtime.emg_sample_accounting.drop_overflow == 0
    assert runtime.vision_frame_accounting.drop_overflow == 0
    assert runtime.emg_sample_accounting.is_conserved()


def test_storage_garbage_collector_startup_sweep_quota_and_unuploaded_protection(
    tmp_path: Path,
) -> None:
    """Verify DEC-009 GC rules: clean partials/logs/uploaded/videos, protect unuploaded ZIPs."""
    data_root = tmp_path / "sessions"
    videos_dir = data_root / "videos"
    logs_dir = data_root / "logs"
    videos_dir.mkdir(parents=True)
    logs_dir.mkdir(parents=True)

    now_ts = 1_800_000_000.0
    ten_days_ago = now_ts - 10 * 86400.0
    two_days_ago = now_ts - 2 * 86400.0

    # 1. Orphaned partial directories & files vs active session partial
    orphan_partial_dir = data_root / "crashed_session_01.partial"
    orphan_partial_dir.mkdir()
    (orphan_partial_dir / "emg.csv").write_bytes(b"x" * 2048)

    orphan_zip_partial = data_root / "crashed_session_02.zip.partial"
    orphan_zip_partial.write_bytes(b"y" * 1024)

    orphan_video_partial = videos_dir / "crashed_video_01.partial"
    orphan_video_partial.mkdir()
    (orphan_video_partial / "cam0_raw.partial.avi").write_bytes(b"v" * 4096)

    active_partial_dir = data_root / "active_live_session.partial"
    active_partial_dir.mkdir()
    (active_partial_dir / "emg.csv").write_bytes(b"a" * 512)

    # 2. Expired log (10 days old) vs fresh log (2 days old)
    expired_log = logs_dir / "p2_emg_old.log"
    expired_log.write_bytes(b"L" * 1000)
    os.utime(expired_log, (ten_days_ago, ten_days_ago))

    fresh_log = logs_dir / "p2_emg_recent.log"
    fresh_log.write_bytes(b"L" * 500)
    os.utime(fresh_log, (two_days_ago, two_days_ago))

    # 3. Formal ZIPs: 2 unuploaded (even if 10 days old!) vs 1 confirmed uploaded
    unuploaded_old_zip = data_root / "session_unuploaded_old.zip"
    unuploaded_old_zip.write_bytes(b"U" * 8192)
    os.utime(unuploaded_old_zip, (ten_days_ago, ten_days_ago))

    unuploaded_new_zip = data_root / "session_unuploaded_new.zip"
    unuploaded_new_zip.write_bytes(b"N" * 4096)

    uploaded_cache_zip = data_root / "session_uploaded_cache.zip"
    uploaded_cache_zip.write_bytes(b"C" * 8192)
    os.utime(uploaded_cache_zip, (ten_days_ago, ten_days_ago))

    # 4. Raw video directories: 1 expired (10 days old) vs 1 recent (2 days old)
    old_video_dir = videos_dir / "session_vid_old"
    old_video_dir.mkdir()
    old_vid_file = old_video_dir / "cam0_raw.avi"
    old_vid_file.write_bytes(b"V" * 16384)
    os.utime(old_vid_file, (ten_days_ago, ten_days_ago))
    os.utime(old_video_dir, (ten_days_ago, ten_days_ago))

    recent_video_dir = videos_dir / "session_vid_recent"
    recent_video_dir.mkdir()
    recent_vid_file = recent_video_dir / "cam0_raw.avi"
    recent_vid_file.write_bytes(b"V" * 8192)
    os.utime(recent_vid_file, (two_days_ago, two_days_ago))
    os.utime(recent_video_dir, (two_days_ago, two_days_ago))

    # Configure GC with tight quota to trigger quota_exceeded warning
    gc_cfg = GarbageCollectionConfig(
        clean_partial_on_startup=True,
        clean_expired_logs_on_startup=True,
        log_retention_days=7,
        storage_quota_gib=0.00001,  # ~10.7 KiB quota to force quota_exceeded
        auto_clean_uploaded_cache=False,
        auto_clean_raw_video_days=None,
    )
    collector = StorageGarbageCollector(
        data_root_dir=data_root,
        config=gc_cfg,
        uploaded_session_ids=("session_uploaded_cache",),
        low_disk_threshold_bytes=100 * 1024 * 1024,
        free_bytes_provider=lambda _p: 50 * 1024 * 1024,  # 50 MiB free -> low disk warning
        clock_fn=lambda: now_ts,
        persist_registry=True,
    )

    usage_before = collector.inspect_usage()
    assert usage_before.unuploaded_zip_count == 2
    assert usage_before.uploaded_cache_zip_count == 1
    assert usage_before.raw_video_session_count == 2
    assert usage_before.partial_item_count == 4
    assert usage_before.log_file_count == 2
    assert usage_before.quota_exceeded is True
    assert usage_before.low_disk_space_warning is True
    assert len(usage_before.recommendations) >= 4

    # Run startup sweep (DEC-030: unique non-empty .partial without formal ZIP is PROTECTED;
    # .zip.partial temp archive & video .partial & expired log are cleaned; active partial skipped)
    startup_res = collector.run_startup_sweep(active_session_ids=("active_live_session",))
    assert len(startup_res.removed_partial_paths) == 2
    assert str(orphan_partial_dir) in startup_res.protected_unpacked_partial_paths
    assert len(startup_res.skipped_active_partial_paths) == 1
    assert active_partial_dir.exists()
    assert orphan_partial_dir.exists()
    assert not orphan_zip_partial.exists()
    assert not orphan_video_partial.exists()
    assert not expired_log.exists()
    assert fresh_log.exists()
    assert uploaded_cache_zip.exists()
    assert old_video_dir.exists()
    assert recent_video_dir.exists()
    # Both unuploaded ZIPs are 100% intact
    assert unuploaded_old_zip.exists()
    assert unuploaded_new_zip.exists()

    # Now enable auto_clean_uploaded_cache + auto_clean_raw_video_days=5 and run policy sweep
    gc_cfg.auto_clean_uploaded_cache = True
    gc_cfg.auto_clean_raw_video_days = 5
    collector.update_config(gc_cfg)
    policy_res = collector.run_policy_sweep(active_session_ids=("active_live_session",))

    assert str(uploaded_cache_zip) in policy_res.removed_uploaded_zip_paths
    assert not uploaded_cache_zip.exists()
    assert str(old_video_dir) in policy_res.removed_raw_video_paths
    assert not old_video_dir.exists()
    assert recent_video_dir.exists()

    # IRON RULE: Even after one-click cleanup with clean_all_raw_videos & clean_uploaded_cache,
    # unuploaded formal ZIPs (even 10 days old and exceeding quota) MUST NEVER be deleted!
    one_click_res = collector.run_one_click_cleanup(
        clean_uploaded_cache=True,
        clean_all_raw_videos=True,
    )
    assert not recent_video_dir.exists()
    assert unuploaded_old_zip.exists()
    assert unuploaded_new_zip.exists()
    assert len(one_click_res.protected_unuploaded_zip_paths) == 2
    assert one_click_res.protected_unuploaded_zip_bytes == 8192 + 4096


def test_spawn_p2_p3_p4_end_to_end_pipeline_session_bundle_creation(
    tmp_path: Path,
) -> None:
    """Verify spawned P2 + P3 streaming directly into spawned P4 to produce a valid flat ZIP."""
    shm_name = f"emg_s008_shm_{os.getpid()}"
    data_root = tmp_path / "spawn_sessions"
    cfg = AppConfig(
        data_root_dir=str(data_root),
        vision=VisionConfig(
            source_kind="synthetic",
            camera_id="cam0",
            width=320,
            height=240,
            target_fps=60,
            shm_preview_name=shm_name,
        ),
    )

    supervisor = ProcessSupervisor(config=cfg, heartbeat_interval_sec=0.1)
    try:
        ready_pids = supervisor.start_all(timeout_sec=10.0)
        assert set(ready_pids.keys()) == {
            ProcessRole.P2_EMG,
            ProcessRole.P3_VISION,
            ProcessRole.P4_STORAGE,
        }

        session_id = "e2e_spawn_bundle_01"
        # Start P4 storage first, then P2 EMG and P3 Vision
        for role in (ProcessRole.P4_STORAGE, ProcessRole.P2_EMG, ProcessRole.P3_VISION):
            supervisor.send_command(
                role,
                ControlCommandType.START_SESSION,
                {
                    "session_id": session_id,
                    "mode": "continuous",
                    "data_root_dir": str(data_root),
                },
            )

        # Let P2 (2000Hz EMG) and P3 (60Hz Vision) stream into P4 for ~0.25s
        t_end = time.monotonic() + 0.25
        while time.monotonic() < t_end:
            supervisor.drain_status_events()
            time.sleep(0.02)

        # Stop P2 and P3 producers first, then stop P4 to drain and finalize ZIP
        stop_ids = {
            supervisor.send_command(role, ControlCommandType.STOP_SESSION)
            for role in (ProcessRole.P2_EMG, ProcessRole.P3_VISION)
        }
        stopped = {}
        deadline = time.monotonic() + 5
        while len(stopped) < 2 and time.monotonic() < deadline:
            for event in supervisor.drain_status_events():
                if (event.event_type == StatusEventType.SESSION_STOPPED
                        and event.correlation_id in stop_ids):
                    stopped[event.source_role] = event.payload
            time.sleep(.005)
        emg_stop = stopped[ProcessRole.P2_EMG]
        stop_p4_cmd_id = supervisor.send_command(
            ProcessRole.P4_STORAGE, ControlCommandType.STOP_SESSION, {
                "emg_samples_enqueued": emg_stop["sample_accounting"]["enqueued"],
                "standardized_rows": emg_stop["standardized_rows"],
                "vision_frames_enqueued": stopped[ProcessRole.P3_VISION]["data_accounting"]
                    ["enqueued"],
            },
        )

        p4_stopped_ev = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and p4_stopped_ev is None:
            for ev in supervisor.drain_status_events():
                if (
                    ev.source_role == ProcessRole.P4_STORAGE
                    and ev.event_type == StatusEventType.SESSION_STOPPED
                    and ev.correlation_id == stop_p4_cmd_id
                ):
                    p4_stopped_ev = ev
            if p4_stopped_ev is None:
                time.sleep(0.02)

        assert p4_stopped_ev is not None
        bundle_summary = p4_stopped_ev.payload["bundle_summary"]
        assert bundle_summary is not None
        assert bundle_summary["session_id"] == session_id
        assert bundle_summary["emg_raw_rows"] == emg_stop["sample_accounting"]["enqueued"] > 100
        assert bundle_summary["emg_rows"] == emg_stop["standardized_rows"]
        assert bundle_summary["emg_rows"] == bundle_summary["emg_raw_rows"]
        assert bundle_summary["hand_landmark_rows"] >= 1
        assert bundle_summary["partial_dir_cleaned"] is True

        zip_path = Path(bundle_summary["zip_path"])
        assert zip_path.is_file()
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Standard continuous capture has no unrequested per-frame tuning trace.
            assert set(zf.namelist()) == {
                "emg_timing.csv",
                "emg_quality_intervals.csv",
                "emg_slot_gaps.csv",
                "emg_status.rle.csv",
                "alignment_anchors.csv",
                "vision_timing.csv",
                MANIFEST_FILENAME,
                PRIMARY_FILTERED_EMG_FILENAME,
                SIDECAR_RAW_EMG_FILENAME,
                HAND_LANDMARKS_FILENAME,
                QUALITY_FILENAME,
            }
    finally:
        exit_codes = supervisor.shutdown_all(timeout_sec=5.0)
        assert exit_codes == {
            ProcessRole.P2_EMG: 0,
            ProcessRole.P3_VISION: 0,
            ProcessRole.P4_STORAGE: 0,
        }
