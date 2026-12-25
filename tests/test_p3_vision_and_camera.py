"""Unit and hardware integration tests for S006: P3 camera, zero-lag SHM preview, and MediaPipe."""

from __future__ import annotations

import queue
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from emg_client.config.models import AppConfig, VisionConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.platform_adapters.base import (
    AcceleratorDecision,
    ComputeAcceleratorPolicy,
    HostPlatform,
)
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.platform_adapters.registry import LinuxCameraAdapter
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.processes.supervisor import ProcessSupervisor
from emg_client.vision import (
    EXPECTED_HAND_LANDMARKER_SHA256,
    HAND_LANDMARK_COUNT,
    HAND_LANDMARK_CSV_COLUMNS,
    CallableAugmentationHook,
    CaptureQuality,
    CaptureQualityState,
    HandLandmarkFrame,
    MediaPipeHandRunner,
    MediaPipeTasksBackend,
    NoOpAugmentationHook,
    OpenCvCameraSource,
    SharedMemoryPreviewReader,
    SharedMemoryPreviewWriter,
    SimulatedDetectorBackend,
    SyntheticCameraSource,
    VisionFramePacket,
    apply_continuous_hook_if_enabled,
    capture,
    load_hand_landmarker_model_bytes,
    resolve_hand_landmarker_model_path,
)


def test_capture_quality_three_states_and_thumb_first_tie_breaker() -> None:
    # 1. NO_HAND when points_xy is None or < 21 points
    q_none = CaptureQuality.evaluate(None, None, None, fps=30.0)
    assert q_none.state == CaptureQualityState.NO_HAND
    assert q_none.visible_points == 0
    assert q_none.near_edge is False
    assert q_none.weakest_group is None

    q_short = CaptureQuality.evaluate("right", 0.95, [(0.5, 0.5)] * 10, fps=30.0)
    assert q_short.state == CaptureQualityState.NO_HAND

    # 2. TRACKED when all 21 points are well within [0.04, 0.96], score >= 0.60, fps >= 15.0
    healthy_pts = [(0.5, 0.5)] * HAND_LANDMARK_COUNT
    q_tracked = CaptureQuality.evaluate("Right", 0.92, healthy_pts, fps=30.0)
    assert q_tracked.state == CaptureQualityState.TRACKED
    assert q_tracked.handedness == "right"
    assert q_tracked.visible_points == 21
    assert q_tracked.near_edge is False
    assert q_tracked.weakest_group is None

    # 3. WEAK due to low handedness score (< 0.60)
    q_low_score = CaptureQuality.evaluate("left", 0.55, healthy_pts, fps=30.0)
    assert q_low_score.state == CaptureQualityState.WEAK
    assert q_low_score.near_edge is False

    # 4. WEAK due to low FPS (< 15.0 when fps > 0)
    q_low_fps = CaptureQuality.evaluate("left", 0.95, healthy_pts, fps=12.0)
    assert q_low_fps.state == CaptureQualityState.WEAK

    # 5. WEAK due to edge points & thumb-first tie-breaking (Android D10)
    tie_pts = list(healthy_pts)
    tie_pts[1] = (0.01, 0.5)  # Thumb (1..4): 1 edge point
    tie_pts[5] = (0.99, 0.5)  # Index (5..8): 1 edge point
    q_tie = CaptureQuality.evaluate("right", 0.95, tie_pts, fps=60.0)
    assert q_tie.state == CaptureQualityState.WEAK
    assert q_tie.near_edge is True
    assert q_tie.weakest_group == "拇指"

    # Index finger strictly worse (2 edge points vs thumb 1 edge point)
    index_worse_pts = list(tie_pts)
    index_worse_pts[6] = (0.5, 0.02)
    q_index = CaptureQuality.evaluate("right", 0.95, index_worse_pts, fps=60.0)
    assert q_index.state == CaptureQualityState.WEAK
    assert q_index.weakest_group == "食指"

    # Point outside [0, 1] reduces visible_points below 21
    out_pts = list(healthy_pts)
    out_pts[20] = (1.05, 0.5)
    q_out = CaptureQuality.evaluate("right", 0.95, out_pts, fps=60.0)
    assert q_out.state == CaptureQualityState.WEAK
    assert q_out.visible_points == 20
    assert q_out.weakest_group == "小指"


def test_hand_landmark_frame_csv_contract_and_zero_overhead_augmentation_hook() -> None:
    assert len(HAND_LANDMARK_CSV_COLUMNS) == 64
    assert HAND_LANDMARK_CSV_COLUMNS[0] == "timestamp"
    assert HAND_LANDMARK_CSV_COLUMNS[1:4] == ("lm0_x", "lm0_y", "lm0_z")
    assert HAND_LANDMARK_CSV_COLUMNS[-3:] == ("lm20_x", "lm20_y", "lm20_z")

    # No-hand frame must not produce a CSV row (no empty rows or forward filling)
    no_hand_frame = HandLandmarkFrame(
        camera_id="cam0",
        seq_num=1,
        t_host_mono_ns=1_000_000_000,
        timestamp_s=1.0,
        hand_detected=False,
        world_landmarks_m=None,
        norm_landmarks_xy=None,
        handedness=None,
        handedness_score=None,
        inference_latency_ms=12.0,
    )
    assert not no_hand_frame.should_write_csv_row()
    assert no_hand_frame.to_csv_row() is None

    world = np.arange(63, dtype=np.float64).reshape(21, 3) * 0.001
    norm = np.full((21, 2), 0.5, dtype=np.float64)
    tracked_frame = HandLandmarkFrame(
        camera_id="cam0",
        seq_num=2,
        t_host_mono_ns=1_500_000_000,
        timestamp_s=1.5,
        hand_detected=True,
        world_landmarks_m=world,
        norm_landmarks_xy=norm,
        handedness="right",
        handedness_score=0.98,
        inference_latency_ms=11.5,
        quality=CaptureQuality.evaluate("right", 0.98, norm, fps=60.0),
    )
    assert tracked_frame.should_write_csv_row()
    csv_row = tracked_frame.to_csv_row()
    assert csv_row is not None
    fields = csv_row.split(",")
    assert len(fields) == 64
    assert fields[0] == "1.500000"
    assert fields[1] == "0.000000"
    assert fields[2] == "0.001000"
    assert fields[-1] == "0.062000"

    # Zero-overhead disabled hook returns identical object reference
    noop = NoOpAugmentationHook(enabled=False)
    same_ref = apply_continuous_hook_if_enabled(tracked_frame, noop)
    assert same_ref is tracked_frame

    calls = 0

    def _custom_aug(f: HandLandmarkFrame) -> HandLandmarkFrame:
        nonlocal calls
        calls += 1
        f.augmented = True
        return f

    disabled_custom = CallableAugmentationHook(enabled=False, continuous_fn=_custom_aug)
    assert apply_continuous_hook_if_enabled(tracked_frame, disabled_custom) is tracked_frame
    assert calls == 0

    enabled_custom = CallableAugmentationHook(enabled=True, continuous_fn=_custom_aug)
    aug_out = apply_continuous_hook_if_enabled(tracked_frame, enabled_custom)
    assert calls == 1
    assert aug_out.augmented is True


def test_shared_memory_preview_double_buffer_zero_lag_and_stale_recovery() -> None:
    shm_name = "emg_test_shm_preview_s006"
    # Create an intentionally un-unlinked writer first to verify stale recovery
    stale_writer = SharedMemoryPreviewWriter(name=shm_name, width=64, height=48, channels=3)
    stale_writer.publish_frame(np.zeros((48, 64, 3), dtype=np.uint8), seq_num=1)
    stale_writer.close(unlink=False)

    with (
        SharedMemoryPreviewWriter(
            name=shm_name,
            width=64,
            height=48,
            channels=3,
            unlink_existing=True,
        ) as writer,
        SharedMemoryPreviewReader(name=shm_name) as reader,
    ):
        assert reader.read_latest() is None

        # Publish 40 frames rapidly without reading; reader must immediately jump to latest (#40)
        for seq in range(1, 41):
            frame_in = np.full((48, 64, 3), seq, dtype=np.uint8)
            hdr = writer.publish_frame(
                frame_in,
                seq_num=seq,
                timestamp_mono_ns=seq * 1_000_000,
            )
            assert hdr.active_slot == ((seq - 1) % 2)

        latest = reader.read_latest(only_if_new=True)
        assert latest is not None
        header, frame_out = latest
        assert header.seq_num == 40
        assert header.timestamp_mono_ns == 40_000_000
        assert frame_out.shape == (48, 64, 3)
        assert int(frame_out[0, 0, 0]) == 40

        # Calling read_latest(only_if_new=True) again before new frame returns None
        assert reader.read_latest(only_if_new=True) is None

        # Publish frame #41 and verify slot flips and reader immediately observes #41
        writer.publish_frame(
            np.full((48, 64, 3), 41, dtype=np.uint8),
            seq_num=41,
            timestamp_mono_ns=41_000_000,
        )
        latest2 = reader.read_latest(only_if_new=True)
        assert latest2 is not None
        assert latest2[0].seq_num == 41
        assert latest2[0].active_slot != header.active_slot
        assert int(latest2[1][0, 0, 0]) == 41

    # Segment must be unlinked after context exit
    with pytest.raises(FileNotFoundError):
        SharedMemoryPreviewReader(name=shm_name)


def test_opencv_camera_source_mjpeg_negotiation_and_cross_session_keep_alive() -> None:
    created_captures: list[Any] = []

    class FakeVideoCapture:
        def __init__(self, target: str | int, api_pref: int) -> None:
            self.target = target
            self.api_pref = api_pref
            self.opened = True
            self.released = False
            self.grab_calls = 0
            self.read_calls = 0
            self.props: dict[int, float] = {
                cv2.CAP_PROP_FRAME_WIDTH: 640.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
                cv2.CAP_PROP_FPS: 5.0,
                cv2.CAP_PROP_FOURCC: 0.0,
            }
            self.set_history: list[tuple[int, float]] = []

        def isOpened(self) -> bool:
            return self.opened and not self.released

        def set(self, prop_id: int, value: float) -> bool:
            self.set_history.append((prop_id, float(value)))
            self.props[prop_id] = float(value)
            return True

        def get(self, prop_id: int) -> float:
            return self.props.get(prop_id, 0.0)

        def grab(self) -> bool:
            self.grab_calls += 1
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            self.read_calls += 1
            bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
            bgr[:, :, 0] = 10  # B
            bgr[:, :, 1] = 20  # G
            bgr[:, :, 2] = 30  # R
            return True, bgr

        def release(self) -> None:
            self.released = True
            self.opened = False

    def _factory(target: str | int, api_pref: int) -> FakeVideoCapture:
        cap = FakeVideoCapture(target, api_pref)
        created_captures.append(cap)
        return cap

    src = OpenCvCameraSource(
        camera_id="cam0",
        device_index=0,
        device_path="/dev/video0",
        width=1920,
        height=1080,
        target_fps=30.0,
        prefer_mjpeg=True,
        capture_factory=_factory,
    )

    # Run 3 separate collection sessions; underlying camera handle must open ONLY ONCE
    for session_idx in range(1, 4):
        profile = src.start_session()
        assert profile.actual_fourcc == "MJPG"
        assert profile.is_mjpeg is True
        assert profile.actual_width == 1920
        assert profile.actual_height == 1080
        assert src.open_count == 1
        assert src.session_start_count == session_idx
        assert src.is_open is True
        assert src.is_streaming is True

        pkt = src.read_frame()
        assert pkt is not None
        assert pkt.seq_num == session_idx
        # Native BGR pixels must reach the recorder without a color round trip.
        assert tuple(int(c) for c in pkt.pixels[0, 0]) == (10, 20, 30)

        src.stop_session()
        assert src.is_open is True  # Keep-alive: still open!
        assert src.is_streaming is False
        assert src.session_stop_count == session_idx
        assert src.read_frame() is None

    assert len(created_captures) == 1
    assert created_captures[0].released is False
    # Three captures plus sessions 2 and 3 flushing a stale driver frame
    assert created_captures[0].grab_calls == 5

    src.close()
    assert src.is_open is False
    assert created_captures[0].released is True


def test_real_hand_landmarker_model_buffer_loading_and_gpu_fallback_policy() -> None:
    assert len(EXPECTED_HAND_LANDMARKER_SHA256) == 64
    model_path = resolve_hand_landmarker_model_path()
    assert model_path.is_file()
    model_bytes = load_hand_landmarker_model_bytes(model_path, verify_sha256=True)
    assert len(model_bytes) == 7_819_105

    # Policy that forces a GPU delegate attempt so we can verify runtime fallback or execution
    class BrokenGpuPolicy(ComputeAcceleratorPolicy):
        @property
        def platform(self) -> HostPlatform:
            return HostPlatform.LINUX

        def resolve(
            self,
            preference: str = "auto",
            requested_workers: int = 2,
            *,
            simulate_gpu_available: bool | None = None,
        ) -> AcceleratorDecision:
            return AcceleratorDecision(
                requested_preference=preference,
                selected_delegate="gpu",
                gpu_available=True,
                recommended_cpu_workers=requested_workers,
                fallback_reason=None,
            )

    # Standard auto policy on this development machine resolves cleanly to CPU
    backend = MediaPipeTasksBackend(
        model_asset_buffer=model_bytes,
        accelerator_preference="cpu",
        mediapipe_workers=2,
    )
    runner = MediaPipeHandRunner(backend=backend)
    try:
        assert backend.active_delegate == "cpu"
        assert backend.model_size_bytes == 7_819_105

        blank_frame = VisionFramePacket(
            camera_id="cam0",
            seq_num=1,
            t_host_mono_ns=host_monotonic_ns(),
            timestamp_s=1.0,
            pixels=np.zeros((480, 640, 3), dtype=np.uint8),
            width=640,
            height=480,
        )
        lm_frame = runner.infer_frame(blank_frame)
        assert lm_frame.hand_detected is False
        assert lm_frame.world_landmarks_m is None
        assert lm_frame.quality.state == CaptureQualityState.NO_HAND
    finally:
        runner.close()

    # Verify invalid flatbuffer bytes raise RuntimeError/ValueError after GPU->CPU fallback attempt
    with pytest.raises((RuntimeError, ValueError)):
        MediaPipeTasksBackend(
            model_asset_buffer=b"not_a_flatbuffer",
            accelerator_policy=BrokenGpuPolicy(),
        )


def test_real_v4l2_2k_usb_camera_mjpeg_and_keep_alive_if_present() -> None:
    adapter = LinuxCameraAdapter()
    devices = adapter.discover_devices()
    if not Path("/dev/video0").exists() or not devices:
        pytest.skip("Real V4L2 camera /dev/video0 not attached on this host")

    # Verify LinuxCameraAdapter filtered out /dev/video1 metadata node
    paths = [d.device_path for d in devices]
    assert "/dev/video0" in paths
    assert "/dev/video1" not in paths

    src = OpenCvCameraSource(
        camera_id="cam0",
        device_index=0,
        width=1920,
        height=1080,
        target_fps=30.0,
        prefer_mjpeg=True,
        camera_adapter=adapter,
    )
    try:
        profile1 = src.start_session()
        assert profile1.backend_name == "v4l2"
        assert profile1.actual_fourcc == "MJPG"
        assert profile1.is_mjpeg is True
        assert profile1.actual_width == 1920
        assert profile1.actual_height == 1080
        assert profile1.actual_fps >= 25.0
        assert src.open_count == 1

        pkt1 = src.read_frame()
        assert pkt1 is not None
        assert pkt1.pixels.shape == (1080, 1920, 3)
        assert pkt1.pixels.dtype == np.uint8

        src.stop_session()
        assert src.is_open is True
        assert src.is_streaming is False

        # Second session must reuse open handle without reopening V4L2 device
        profile2 = src.start_session()
        assert profile2.open_count == 1
        assert src.open_count == 1
        assert src.session_start_count == 2
        pkt2 = src.read_frame()
        assert pkt2 is not None
        assert pkt2.seq_num == 2
        assert pkt2.t_host_mono_ns > pkt1.t_host_mono_ns
        src.stop_session()
    finally:
        src.close()
        assert src.is_open is False


def test_host_clock_retains_frame_resolution_with_coarse_windows_monotonic(monkeypatch):
    from emg_client.platform_adapters import clock

    ticks = iter(range(1_000_000_000, 1_000_000_010))
    monkeypatch.setattr(clock.time, "monotonic_ns", lambda: 1_000_000_000)
    monkeypatch.setattr(clock.time, "perf_counter_ns", lambda: next(ticks))
    source = SyntheticCameraSource(width=4, height=4, realtime_pacing=False)
    try:
        source.start_session()
        frames = [source.read_frame() for _ in range(4)]
        stamps = [frame.t_host_mono_ns for frame in frames]
        assert stamps == sorted(set(stamps))
        assert stamps[-1] > stamps[0]
    finally:
        source.close()


@pytest.mark.parametrize("late_periods", [0, 4])
def test_synthetic_pacing_keeps_phase_after_late_reads(
    monkeypatch: pytest.MonkeyPatch, late_periods: int,
) -> None:
    period_ns = 8_333_333
    start_ns = 1_000_000_000
    now_ns = start_ns
    requests: list[int] = []

    def sleep(seconds: float) -> None:
        nonlocal now_ns
        sleep_ns = round(seconds * 1e9)
        requests.append(sleep_ns)
        now_ns += sleep_ns

    monkeypatch.setattr(capture, "host_monotonic_ns", lambda: now_ns)
    monkeypatch.setattr(capture, "time", SimpleNamespace(sleep=sleep))
    source = SyntheticCameraSource(width=8, height=8, target_fps=120, realtime_pacing=True)
    source.start_session()
    first = source.read_frame()
    next_slot = start_ns + (late_periods + 1) * period_ns
    now_ns = next_slot + 1_000_000
    late = source.read_frame()
    now_ns += 2_000_000
    following = source.read_frame()
    assert first is not None and late is not None and following is not None
    assert [first.seq_num, late.seq_num, following.seq_num] == [1, 2, 3]
    assert late.t_host_mono_ns == next_slot + 1_000_000
    assert requests == [period_ns - 3_000_000]
    assert following.t_host_mono_ns == next_slot + period_ns
    assert tuple(following.pixels[0, 0]) == (3, 0, 0)


def test_synthetic_pacing_uses_observed_wakeup_and_resets_for_new_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    period_ns = 8_333_333
    start_ns = 1_000_000_000
    now_ns = start_ns
    requests: list[int] = []

    def sleep(seconds: float) -> None:
        nonlocal now_ns
        sleep_ns = round(seconds * 1e9)
        requests.append(sleep_ns)
        now_ns += sleep_ns
        if len(requests) == 1:
            now_ns += 2 * period_ns + 100_000

    monkeypatch.setattr(capture, "host_monotonic_ns", lambda: now_ns)
    monkeypatch.setattr(capture, "time", SimpleNamespace(sleep=sleep))
    source = SyntheticCameraSource(width=8, height=8, target_fps=120, realtime_pacing=True)
    source.start_session()
    source.read_frame()
    delayed = source.read_frame()
    resumed = source.read_frame()
    assert delayed is not None and resumed is not None
    assert delayed.t_host_mono_ns == start_ns + 3 * period_ns + 100_000
    assert resumed.t_host_mono_ns == start_ns + 4 * period_ns
    assert requests == [period_ns, period_ns - 100_000]

    source.stop_session()
    now_ns += 10_000_000_000
    source.start_session()
    restarted = source.read_frame()
    assert restarted is not None and restarted.t_host_mono_ns == now_ns
    assert restarted.seq_num == 4
    assert source.open_count == 1
    assert len(requests) == 2


def test_120hz_synthetic_capture_decoupled_from_100ms_no_hand_inference_spike() -> None:
    """Verify 120Hz capture and shared_memory preview have zero lag under 100ms no-hand spikes."""
    shm_name = "emg_test_120hz_spike_s006"
    cmd_q: queue.Queue[Any] = queue.Queue()
    status_q: queue.Queue[Any] = queue.Queue()
    vision_data_q: queue.Queue[Any] = queue.Queue(maxsize=4096)

    cfg = AppConfig(
        vision=VisionConfig(
            source_kind="synthetic",
            camera_id="cam0",
            width=320,
            height=240,
            target_fps=120,
            shm_preview_name=shm_name,
        )
    )
    source = SyntheticCameraSource(
        camera_id="cam0",
        width=320,
        height=240,
        target_fps=120.0,
        realtime_pacing=False,
        no_hand_every_n=15,  # Every 15th frame triggers a 100ms no-hand inference spike
    )
    backend = SimulatedDetectorBackend(
        tracked_delay_ms=1.0,
        no_hand_spike_delay_ms=100.0,
    )
    runtime = P3VisionRuntime(
        config=cfg,
        cmd_queue=cmd_q,
        status_queue=status_q,
        vision_data_queue=vision_data_q,
        source=source,
        detector_backend=backend,
        shm_preview_name=shm_name,
        enable_shm_preview=True,
        async_inference=True,
    )

    tracemalloc.start()
    try:
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.START_SESSION,
                target_role=ProcessRole.P3_VISION,
                command_id="start-120hz",
                payload={"session_id": "stress-120hz"},
            )
        )
        assert runtime.session_active is True

        with SharedMemoryPreviewReader(name=shm_name) as preview_reader:
            _, baseline_peak = tracemalloc.get_traced_memory()
            max_capture_step_ms = 0.0
            total_frames = 120  # 1 second of 120Hz frames containing 8 x 100ms no-hand spikes

            for expected_seq in range(1, total_frames + 1):
                t0 = time.perf_counter()
                pkt = runtime.capture_and_dispatch_once()
                step_ms = (time.perf_counter() - t0) * 1000.0
                if step_ms > max_capture_step_ms:
                    max_capture_step_ms = step_ms

                assert pkt is not None
                assert pkt.seq_num == expected_seq

                # Preview reader must IMMEDIATELY see the brand-new frame with zero queue backlog
                latest_preview = preview_reader.read_latest()
                assert latest_preview is not None
                hdr, preview_img = latest_preview
                assert hdr.seq_num == expected_seq
                assert int(preview_img[0, 0, 2]) == (expected_seq & 0xFF)

                # Pace at ~2ms/frame (500Hz burst) so several frames arrive during each 100ms spike
                time.sleep(0.002)

            current_mem, peak_mem = tracemalloc.get_traced_memory()
            mem_growth_mib = (current_mem - baseline_peak) / (1024.0 * 1024.0)

        # Capture + SHM publish must never wait for the 100ms inference spike
        assert max_capture_step_ms < 25.0
        assert runtime.captured_frames == total_frames
        assert runtime.preview_published_frames == total_frames
        assert mem_growth_mib < 5.0

        # Stop session and wait for in-flight inference frame to settle
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.STOP_SESSION,
                target_role=ProcessRole.P3_VISION,
                command_id="stop-120hz",
            )
        )
        runtime.runner.wait_until_idle(timeout_s=1.0)

        diag = runtime.build_diagnostics()
        assert diag.captured_frames == total_frames
        assert diag.preview_published_frames == total_frames
        assert diag.skipped_busy_frames > 0
        assert diag.inferred_frames > 0
        assert diag.no_hand_frames >= 1
        assert diag.max_inference_latency_ms >= 80.0
        # Strict frame accounting conservation
        assert diag.captured_frames == diag.inferred_frames + diag.skipped_busy_frames
    finally:
        tracemalloc.stop()
        runtime.close_resources()


def test_spawn_p3_vision_worker_process_cross_session_and_shm_preview() -> None:
    shm_name = "emg_test_spawn_p3_s006"
    cfg = AppConfig(
        vision=VisionConfig(
            source_kind="synthetic",
            camera_id="cam0",
            width=320,
            height=240,
            target_fps=60,
            shm_preview_name=shm_name,
        )
    )
    supervisor = ProcessSupervisor(config=cfg, heartbeat_interval_sec=0.1)
    try:
        ready_pids = supervisor.start_all(roles=(ProcessRole.P3_VISION,), timeout_sec=10.0)
        assert ProcessRole.P3_VISION in ready_pids

        # Session 1
        supervisor.send_command(
            ProcessRole.P3_VISION,
            ControlCommandType.START_SESSION,
            {"session_id": "p3-s1"},
        )

        # Wait for P3 to produce frames and publish to shared_memory
        deadline = time.monotonic() + 5.0
        frames: list[HandLandmarkFrame] = []
        preview_verified = False
        while time.monotonic() < deadline and (len(frames) < 5 or not preview_verified):
            supervisor.drain_status_events()
            frames.extend(supervisor.drain_vision_frames(retain=True))
            if not preview_verified:
                try:
                    with SharedMemoryPreviewReader(name=shm_name) as reader:
                        latest = reader.read_latest()
                        if latest is not None and latest[0].seq_num >= 1:
                            assert latest[1].shape == (240, 320, 3)
                            preview_verified = True
                except FileNotFoundError:
                    pass
            time.sleep(0.02)

        assert preview_verified is True
        assert len(frames) >= 5
        assert all(f.camera_id == "cam0" for f in frames)
        assert all(f.should_write_csv_row() for f in frames)

        first_stop = supervisor.send_command(
            ProcessRole.P3_VISION, ControlCommandType.STOP_SESSION,
        )
        # STOP is accepted asynchronously; a new generation is legal only after
        # the previous session's correlated complete terminal.
        stopped_events = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not stopped_events:
            stopped_events.extend(
                ev for ev in supervisor.drain_status_events()
                if ev.event_type == StatusEventType.SESSION_STOPPED
                and ev.correlation_id == first_stop
            )
            time.sleep(.01)
        assert stopped_events and stopped_events[0].payload["session_success"]

        # Session 2: verify camera handle was kept open across sessions (device_open_count == 1)
        supervisor.send_command(
            ProcessRole.P3_VISION,
            ControlCommandType.START_SESSION,
            {"session_id": "p3-s2"},
        )
        time.sleep(0.1)
        supervisor.send_command(ProcessRole.P3_VISION, ControlCommandType.STOP_SESSION)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and len(stopped_events) < 2:
            for ev in supervisor.drain_status_events():
                if (
                    ev.source_role == ProcessRole.P3_VISION
                    and ev.event_type == StatusEventType.SESSION_STOPPED
                ):
                    stopped_events.append(ev)
            if len(stopped_events) < 2:
                time.sleep(0.02)

        assert len(stopped_events) >= 2
        last_diag = stopped_events[-1].payload["diagnostics"]
        assert last_diag["device_open_count"] == 1
        assert last_diag["session_start_count"] == 2
        assert last_diag["session_stop_count"] == 2
    finally:
        exit_codes = supervisor.shutdown_all(timeout_sec=5.0)
        assert exit_codes.get(ProcessRole.P3_VISION) == 0

    # Shared memory segment must be unlinked by P3 on SHUTDOWN
    with pytest.raises(FileNotFoundError):
        SharedMemoryPreviewReader(name=shm_name)


@pytest.mark.parametrize("backend_fails", [False, True])
def test_p3_close_resources_releases_camera_and_shm_before_backend_close(
    backend_fails: bool,
) -> None:
    """Camera handle and preview SHM must release after runner.stop() and before backend.close()."""
    shm_name = f"emg_test_p3_close_order_{'err' if backend_fails else 'ok'}"
    events: list[str] = []

    class TrackingSource(SyntheticCameraSource):
        def stop_session(self) -> None:
            events.append("source.stop_session")
            super().stop_session()

        def close(self) -> None:
            events.append("source.close")
            super().close()

    class TrackingBackend(SimulatedDetectorBackend):
        def close(self) -> None:
            events.append("backend.close.enter")
            if backend_fails:
                raise RuntimeError("native backend close failed")
            super().close()
            events.append("backend.close.exit")

    cfg = AppConfig(
        vision=VisionConfig(
            source_kind="synthetic",
            camera_id="cam0",
            width=64,
            height=48,
            target_fps=30,
            shm_preview_name=shm_name,
        )
    )
    source = TrackingSource(width=64, height=48, target_fps=30.0, realtime_pacing=False)
    backend = TrackingBackend(tracked_delay_ms=0.0)
    runtime = P3VisionRuntime(
        config=cfg,
        cmd_queue=queue.Queue(),
        status_queue=queue.Queue(),
        source=source,
        detector_backend=backend,
        shm_preview_name=shm_name,
        enable_shm_preview=True,
        async_inference=True,
    )
    runtime.handle_command(
        ControlCommand(
            command_type=ControlCommandType.START_SESSION,
            target_role=ProcessRole.P3_VISION,
            command_id="start-order",
            payload={"session_id": "close-order"},
        )
    )
    assert runtime.capture_and_dispatch_once() is not None
    assert runtime.shm_writer is not None

    orig_runner_stop = runtime.runner.stop
    orig_shm_close = runtime.shm_writer.close

    def tracked_runner_stop(*args: Any, **kwargs: Any) -> None:
        events.append("runner.stop")
        orig_runner_stop(*args, **kwargs)

    def tracked_shm_close(*, unlink: bool = True) -> None:
        events.append(f"shm_writer.close(unlink={unlink})")
        orig_shm_close(unlink=unlink)

    runtime.runner.stop = tracked_runner_stop  # type: ignore[method-assign]
    runtime.shm_writer.close = tracked_shm_close  # type: ignore[method-assign]

    if backend_fails:
        with pytest.raises(RuntimeError, match="native backend close failed"):
            runtime.close_resources()
        assert runtime._closed is False
    else:
        runtime.close_resources()
        assert runtime._closed is True

    assert "runner.stop" in events
    assert "source.close" in events
    assert "shm_writer.close(unlink=True)" in events
    assert "backend.close.enter" in events
    assert events.index("runner.stop") < events.index("source.close")
    assert events.index("runner.stop") < events.index("shm_writer.close(unlink=True)")
    assert events.index("source.close") < events.index("backend.close.enter")
    assert events.index("shm_writer.close(unlink=True)") < events.index("backend.close.enter")
    assert source.is_open is False
    assert runtime.shm_writer is None
    with pytest.raises(FileNotFoundError):
        SharedMemoryPreviewReader(name=shm_name)


def test_p3_close_resources_still_releases_camera_and_shm_on_runner_stop_timeout() -> None:
    """Release camera and preview SHM on runner.stop() timeout without closing backend."""
    shm_name = "emg_test_p3_close_stop_timeout"
    backend_closed = 0

    class GuardedBackend(SimulatedDetectorBackend):
        def close(self) -> None:
            nonlocal backend_closed
            backend_closed += 1

    cfg = AppConfig(
        vision=VisionConfig(
            source_kind="synthetic",
            camera_id="cam0",
            width=64,
            height=48,
            target_fps=30,
            shm_preview_name=shm_name,
        )
    )
    source = SyntheticCameraSource(width=64, height=48, target_fps=30.0, realtime_pacing=False)
    runtime = P3VisionRuntime(
        config=cfg,
        cmd_queue=queue.Queue(),
        status_queue=queue.Queue(),
        source=source,
        detector_backend=GuardedBackend(),
        shm_preview_name=shm_name,
        enable_shm_preview=True,
        async_inference=False,
    )
    runtime.handle_command(
        ControlCommand(
            command_type=ControlCommandType.START_SESSION,
            target_role=ProcessRole.P3_VISION,
            command_id="start-timeout",
            payload={"session_id": "close-timeout"},
        )
    )
    assert runtime.capture_and_dispatch_once() is not None

    def fail_stop(*_args: Any, **_kwargs: Any) -> None:
        raise TimeoutError("inference thread hung")

    runtime.runner.stop = fail_stop  # type: ignore[method-assign]
    with pytest.raises(TimeoutError, match="inference thread hung"):
        runtime.close_resources()

    assert runtime._closed is False
    assert source.is_open is False
    assert runtime.shm_writer is None
    assert backend_closed == 0
    with pytest.raises(FileNotFoundError):
        SharedMemoryPreviewReader(name=shm_name)
