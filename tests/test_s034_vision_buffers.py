"""Native-pixel ownership, byte budgets, overload accounting and layered preview contracts."""
from __future__ import annotations

import os
import queue
import threading
import time

import cv2
import numpy as np
import pytest

from emg_client.config.models import AppConfig, ConfigValidationError, VisionConfig
from emg_client.contracts.ipc import ControlCommand, ControlCommandType, ProcessRole
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.vision.capture import OpenCvCameraSource, RgbFrameTransform, SyntheticCameraSource
from emg_client.vision.contracts import VisionFramePacket
from emg_client.vision.mediapipe_runner import MediaPipeHandRunner, SimulatedDetectorBackend
from emg_client.vision.offline_backfill import iter_recorded_video_frames
from emg_client.vision.shm_preview import SharedMemoryPreviewReader, SharedMemoryPreviewWriter
from emg_client.vision.video_recorder import StreamingVideoRecorder, VideoFramePool


def packet(seq: int = 1, width: int = 16, height: int = 12) -> VisionFramePacket:
    return VisionFramePacket("cam0", seq, seq * 1_000_000, seq / 1000,
                             np.full((height, width, 3), (10, 20, 30), dtype=np.uint8),
                             width, height, pixel_format="BGR")


class Writer:
    def __init__(self, *, blocked: bool = False, fail: bool = False):
        self.entered = threading.Event()
        self.allow = threading.Event()
        if not blocked:
            self.allow.set()
        self.fail = fail
        self.released = False
        self.pixels = []

    def isOpened(self):
        return True

    def write(self, pixels):
        self.entered.set()
        assert self.allow.wait(3)
        assert not self.released
        if self.fail:
            raise OSError("injected disk failure")
        self.pixels.append(pixels.copy())

    def release(self):
        self.released = True


def recorder(tmp_path, writer, **kwargs):
    return StreamingVideoRecorder(data_root_dir=tmp_path, session_id="native", width=16,
                                  height=12, video_writer_factory=lambda *_: writer, **kwargs)


def test_bgr_recorder_no_color_conversion_and_exclusive_slots(tmp_path, monkeypatch):
    writer = Writer(blocked=True)
    rec = recorder(tmp_path, writer, queue_capacity=2)
    src = packet()
    rec.start()
    monkeypatch.setattr(cv2, "cvtColor", lambda *_a, **_kw: pytest.fail("native color round trip"))
    try:
        assert rec.submit_frame(src)
        assert writer.entered.wait(1)
        src.pixels.fill(77)
        writer.allow.set()
        summary = rec.stop_and_finalize()
        np.testing.assert_array_equal(writer.pixels[0][0, 0], [10, 20, 30])
        assert summary.written_frames == summary.submitted_frames == 1
    finally:
        writer.allow.set()
        rec.close()


def test_full_queue_is_nonblocking_and_timeout_keeps_writer_owned(tmp_path):
    writer = Writer(blocked=True)
    rec = recorder(tmp_path, writer, queue_capacity=2)
    rec.start()
    try:
        assert rec.submit_frame(packet())
        assert writer.entered.wait(1)
        assert rec.submit_frame(packet(2))
        t = time.perf_counter()
        for seq in range(3, 23):
            assert not rec.submit_frame(packet(seq))
        assert time.perf_counter() - t < .1
        with pytest.raises(TimeoutError):
            rec.stop_and_finalize(timeout_s=.005)
        assert not writer.released
        assert rec.frame_pool.in_use
        assert not rec.is_finalized and rec.partial_dir.is_dir()
        assert not rec.final_dir.exists()
        with pytest.raises(RuntimeError, match="still draining"):
            rec.start()
        with pytest.raises(RuntimeError, match="still held"):
            recorder(tmp_path, Writer(), frame_pool=rec.frame_pool)
        writer.allow.set()
        summary = rec.close()
        assert summary.submitted_frames == 22
        assert summary.written_frames == 2 and summary.dropped_frames == 20
        assert summary.write_errors == 0 and summary.finalized
    finally:
        writer.allow.set()
        rec.close()


@pytest.mark.parametrize("width,height", [(1920, 1080), (2560, 1440), (3840, 2160)])
def test_pool_hard_byte_limit(width, height):
    budget = 192 * 1024 * 1024
    pool = VideoFramePool(width, height, budget)
    # 1.2.1 lazy allocation: 0 bytes allocated until recording starts
    assert pool.allocated_bytes == 0
    assert pool.is_allocated is False
    expected_cap = min(64, (budget - pool.encoded_budget_bytes) // (width * height * 3))
    assert pool.capacity == expected_cap
    pool.ensure_allocated()
    assert pool.allocated_bytes + pool.encoded_budget_bytes <= budget
    assert len(pool.frames) == expected_cap
    pool.release()
    assert pool.allocated_bytes == 0
    assert pool.is_allocated is False
    with pytest.raises(ValueError, match="at least two"):
        VideoFramePool(width, height, width * height * 3)


def test_invalid_and_failed_writes_conserve_and_return_slots(tmp_path):
    writer = Writer(fail=True)
    rec = recorder(tmp_path, writer, queue_capacity=2)
    rec.start()
    try:
        assert not rec.submit_frame(packet(width=17))
        assert rec.submit_frame(packet())
        s = rec.stop_and_finalize()
        assert s.submitted_frames == s.written_frames + s.dropped_frames + s.write_errors
        assert s.write_errors == 2 and rec._free_slots.qsize() == 2
    finally:
        rec.close()


@pytest.mark.parametrize("codec", ["RAW_RGB", "RAW_BGR"])
def test_raw_formats_keep_color_sequence_and_original_time(tmp_path, codec):
    rec = StreamingVideoRecorder(data_root_dir=tmp_path, session_id=codec, width=16, height=12,
                                 codec_candidates=[(codec, ".rawframes")])
    original = packet(31)
    rec.start()
    assert rec.submit_frame(original)
    s = rec.close()
    restored = next(iter_recorded_video_frames(s.video_path, s.frames_csv_path))
    rgb = RgbFrameTransform().convert(restored, 16, 12)
    np.testing.assert_array_equal(rgb.pixels[0, 0], [30, 20, 10])
    assert (rgb.seq_num, rgb.t_host_mono_ns, rgb.timestamp_s) == (31, 31_000_000, .031)


def test_async_runner_never_reads_overwritten_source_or_pending_slot():
    started, allow = threading.Event(), threading.Event()
    observed = []

    class SlowBackend(SimulatedDetectorBackend):
        def detect(self, frame, timestamp_ms):
            assert frame.pixel_format == "RGB"
            before = frame.pixels.copy()
            if frame.seq_num == 1:
                started.set()
                assert allow.wait(3)
            np.testing.assert_array_equal(frame.pixels, before)
            observed.append((frame.seq_num, int(frame.pixels[0, 0, 2])))
            return super().detect(frame, timestamp_ms)

    source = SyntheticCameraSource(width=16, height=12)
    runner = MediaPipeHandRunner(backend=SlowBackend())
    source.start_session()
    runner.start()
    try:
        runner.submit_frame(source.read_frame())
        assert started.wait(1)
        for _ in range(90):
            runner.submit_frame(source.read_frame())
        allow.set()
        assert runner.wait_until_idle(3)
        assert observed == [(1, 1), (91, 91)]
        assert runner.skipped_busy_frames == 89
    finally:
        allow.set()
        runner.close()
        source.close()


@pytest.mark.parametrize("width,height", [(1920, 1080), (2560, 1440), (1440, 2560)])
def test_layered_preview_color_aspect_timestamp_and_reused_output(width, height):
    cfg = AppConfig(vision=VisionConfig(width=width, height=height,
                                       shm_preview_name=f"s034_{os.getpid()}"))
    source = SyntheticCameraSource(width=width, height=height)
    runtime = P3VisionRuntime(cfg, queue.Queue(), queue.Queue(), source=source,
                              async_inference=False)
    try:
        runtime._ensure_shm_writer(source.start_session())
        runtime._session_active = True
        native = packet(73, width, height)
        runtime._publish_preview(native)
        with SharedMemoryPreviewReader(cfg.vision.shm_preview_name) as reader:
            header, rgb = reader.read_latest()
            assert width * height / (header.width * header.height) >= 4
            assert abs(header.width / header.height - width / height) < .003
            assert header.seq_num == 73 and header.timestamp_mono_ns == 73_000_000
            np.testing.assert_array_equal(rgb[0, 0], [30, 20, 10])
            reusable = np.empty_like(rgb)
            assert reader.read_latest(out=reusable)[1] is reusable
            np.testing.assert_array_equal(rgb, reusable)
            with pytest.raises(ValueError):
                reader.read_latest(out=np.empty((1, 1, 3), dtype=np.uint8))
    finally:
        runtime.close_resources()


def test_p3_reuses_recorder_pool_between_sessions(tmp_path):
    cfg = AppConfig(data_root_dir=str(tmp_path), vision=VisionConfig(
        width=16, height=12, record_raw_video=True, offline_full_frame_backfill=False))
    runtime = P3VisionRuntime(cfg, queue.Queue(), queue.Queue(), enable_shm_preview=False,
                              async_inference=False, realtime_synthetic_pacing=False)
    pool = None
    try:
        for session in ["first", "second"]:
            runtime.handle_command(ControlCommand(command_id=session,
                command_type=ControlCommandType.START_SESSION,
                target_role=ProcessRole.P3_VISION, payload={"session_id": session}))
            current = runtime.video_recorder.frame_pool
            if pool is not None:
                assert current is pool
            pool = current
            runtime.capture_and_dispatch_once()
            runtime.handle_command(ControlCommand(command_id=session+"stop",
                command_type=ControlCommandType.STOP_SESSION, target_role=ProcessRole.P3_VISION))
            runtime._stop_thread.join(timeout=5)
            assert not runtime._stop_thread.is_alive()
            assert not pool.in_use
            assert runtime.last_recording_summary.written_frames == 1
    finally:
        runtime.close_resources()


def test_grab_timestamp_before_retrieve_failures_do_not_increment_sequence(monkeypatch):
    order = []

    class Capture:
        grab_ok = True
        retrieve_ok = True

        def grab(self):
            order.append("grab")
            return self.grab_ok

        def retrieve(self):
            order.append("retrieve")
            return self.retrieve_ok, np.zeros((12, 16, 3), np.uint8)

        def release(self):
            pass

    def now():
        order.append("timestamp")
        return 123456789

    cap = Capture()
    source = OpenCvCameraSource()
    source._cap = cap
    source._is_open = source._is_streaming = True
    monkeypatch.setattr("emg_client.vision.capture.host_monotonic_ns", now)
    try:
        frame = source.read_frame()
        assert order == ["grab", "timestamp", "retrieve"]
        assert frame.t_host_mono_ns == 123456789 and frame.pixel_format == "BGR"
        cap.grab_ok = False
        order.clear()
        assert source.read_frame() is None and order == ["grab"]
        cap.grab_ok = True
        cap.retrieve_ok = False
        assert source.read_frame() is None
        assert source._seq_num == 1
    finally:
        source.close()


def test_preview_reused_output_stays_consistent_during_concurrent_publish():
    name = f"s034_torn_{os.getpid()}"
    done = threading.Event()
    with SharedMemoryPreviewWriter(name, 320, 240) as writer:
        reader = SharedMemoryPreviewReader(name)
        out = np.empty((240, 320, 3), dtype=np.uint8)

        def publish():
            pixels = np.empty_like(out)
            for seq in range(1, 101):
                pixels.fill(seq)
                writer.publish_frame(pixels, seq_num=seq)
            done.set()

        thread = threading.Thread(target=publish)
        thread.start()
        try:
            while not done.is_set() or reader.last_seq_num < 100:
                frame = reader.read_latest(out=out)
                if frame:
                    assert np.all(frame[1] == frame[0].seq_num)
        finally:
            thread.join(2)
            reader.close()


def test_new_config_fields_roundtrip_and_validation():
    cfg = AppConfig.from_dict(AppConfig().to_dict())
    assert cfg.vision.preview_max_width == 960
    cfg.vision.recording_buffer_bytes = 0
    with pytest.raises(ConfigValidationError):
        cfg.validate()


def test_mjpeg_backend_failure_uses_platform_writer(tmp_path, monkeypatch):
    calls = []
    fallback = Writer()

    class Closed(Writer):
        def isOpened(self):
            return False

    closed = Closed()

    def factory(*args):
        calls.append(args)
        return closed if len(args) == 6 else fallback

    monkeypatch.setattr(cv2, "VideoWriter", factory)
    rec = StreamingVideoRecorder(data_root_dir=tmp_path, session_id="fallback", width=16, height=12)
    rec.start()
    try:
        assert len(calls) == 2 and calls[0][1] == cv2.CAP_FFMPEG
        assert closed.released
        assert rec.submit_frame(packet())
        assert rec.close().written_frames == 1
        assert fallback.released
    finally:
        rec.close()


def test_jpeg_packets_are_muxed_without_reencoding_or_global_thread_changes(tmp_path, monkeypatch):
    calls = []
    writer = Writer()

    def factory(*args):
        calls.append(args)
        return writer

    monkeypatch.setattr(cv2, "VideoWriter", factory)
    monkeypatch.setattr(cv2, "setNumThreads", lambda *_: pytest.fail("changed global threads"))
    rec = StreamingVideoRecorder(data_root_dir=tmp_path, session_id="packets", width=16, height=12)
    rec.start()
    try:
        assert calls[0][-1] == [cv2.VIDEOWRITER_PROP_RAW_VIDEO, 1]
        assert rec.submit_frame(packet())
        summary = rec.close()
        assert summary.codec_backend == "JPEG+FFMPEG_AVI" and summary.written_frames == 1
        encoded = writer.pixels[0]
        assert encoded.shape[0] == 1 and encoded[0, :2].tolist() == [255, 216]
        restored = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        np.testing.assert_allclose(restored[0, 0], [10, 20, 30], atol=2)
    finally:
        rec.close()


@pytest.mark.parametrize("budget", [192 * 1024 * 1024, 2 * 16 * 12 * 3 + 640])
def test_parallel_jpeg_keeps_order_and_held_pixels_until_mux(tmp_path, monkeypatch, budget):
    from emg_client.vision.video_recorder import _EncodedMjpegWriter

    entered, allow = threading.Event(), threading.Event()
    original_encode = _EncodedMjpegWriter.encode

    def slow_first(pixels):
        before = pixels.copy()
        if pixels[0, 0, 0] == 10:
            entered.set()
            assert allow.wait(3)
        np.testing.assert_array_equal(pixels, before)
        return original_encode(pixels)

    monkeypatch.setattr(_EncodedMjpegWriter, "encode", staticmethod(slow_first))
    rec = StreamingVideoRecorder(data_root_dir=tmp_path, session_id="ordered", width=16, height=12,
                                 queue_capacity=2, buffer_budget_bytes=budget)
    rec.start()
    first, second = packet(1), packet(2)
    second.pixels[:] = (80, 90, 100)
    try:
        assert rec.submit_frame(first)
        assert entered.wait(1)
        first.pixels.fill(255)
        assert rec.submit_frame(second)
        second.pixels.fill(0)
        with pytest.raises(TimeoutError):
            rec.stop_and_finalize(.01)
        assert rec.frame_pool.in_use and rec._free_slots.empty()
        allow.set()
        summary = rec.close()
        frames = iter_recorded_video_frames(summary.video_path, summary.frames_csv_path)
        frame = next(frames)
        assert frame.seq_num == 1
        np.testing.assert_allclose(frame.pixels[0, 0], [30, 20, 10], atol=2)
        frame = next(frames)
        assert frame.seq_num == 2
        np.testing.assert_allclose(frame.pixels[0, 0], [100, 90, 80], atol=2)
        assert list(frames) == []
        assert not any(t.name.startswith("P3-Jpeg") for t in threading.enumerate())
    finally:
        allow.set()
        rec.close()


def test_parallel_jpeg_error_counts_and_next_frame_can_finish(tmp_path, monkeypatch):
    from emg_client.vision.video_recorder import _EncodedMjpegWriter

    original_encode = _EncodedMjpegWriter.encode

    def fail_first(pixels):
        if pixels[0, 0, 0] == 10:
            raise OSError("injected jpeg encoder failure")
        return original_encode(pixels)

    monkeypatch.setattr(_EncodedMjpegWriter, "encode", staticmethod(fail_first))
    rec = StreamingVideoRecorder(data_root_dir=tmp_path, session_id="failure", width=16, height=12)
    rec.start()
    assert rec.submit_frame(packet())
    second = packet(2)
    second.pixels.fill(80)
    assert rec.submit_frame(second)
    summary = rec.close()
    assert summary.submitted_frames == 2 and summary.write_errors == summary.written_frames == 1
    restored = next(iter_recorded_video_frames(summary.video_path, summary.frames_csv_path))
    assert restored.seq_num == 2 and restored.t_host_mono_ns == 2_000_000
    assert not any(t.name.startswith("P3-Jpeg") for t in threading.enumerate())


def test_tiny_jpeg_metadata_backlog_is_bounded_and_mux_errors_conserve(tmp_path, monkeypatch):
    writer = Writer(blocked=True, fail=True)
    monkeypatch.setattr(cv2, "VideoWriter", lambda *_: writer)
    rec = StreamingVideoRecorder(data_root_dir=tmp_path, session_id="bounded-count", width=16,
                                 height=12, queue_capacity=2)
    rec.start()
    accepted = 0
    try:
        for seq in range(1, 101):
            accepted += rec.submit_frame(packet(seq))
            if seq == 1:
                assert writer.entered.wait(1)
            time.sleep(.003)
        assert 2 <= accepted <= 66
        assert rec._encoded_frames <= 64
        assert rec._write_queue.qsize() <= 65
    finally:
        writer.allow.set()
        summary = rec.close()
    assert summary.submitted_frames == summary.write_errors + summary.dropped_frames == 100
    assert summary.write_errors == accepted and summary.written_frames == 0
    assert rec._encoded_bytes == rec._encoded_frames == 0
    assert rec._free_slots.qsize() == 2


def test_jpeg_second_encoder_starts_while_mux_waits_for_first_frame(tmp_path, monkeypatch):
    """Normal paced arrival must not serialize both encoders behind a slow first frame."""
    from emg_client.vision.video_recorder import _EncodedMjpegWriter

    allow_first = threading.Event()
    waiting_first = threading.Event()
    second_encoding = threading.Event()
    original_encode = _EncodedMjpegWriter.encode

    def encode(pixels):
        if pixels[0, 0, 0] == 10:
            assert allow_first.wait(3)
        else:
            second_encoding.set()
        return original_encode(pixels)

    monkeypatch.setattr(_EncodedMjpegWriter, "encode", staticmethod(encode))
    rec = StreamingVideoRecorder(data_root_dir=tmp_path, session_id="paced", width=16,
                                 height=12, queue_capacity=2)
    original_write = rec._write_slot

    def write(slot_idx, encoded=None):
        waiting_first.set()
        return original_write(slot_idx, encoded)

    monkeypatch.setattr(rec, "_write_slot", write)
    rec.start()
    try:
        assert rec.submit_frame(packet())
        assert waiting_first.wait(1)
        second = packet(2)
        second.pixels.fill(80)
        assert rec.submit_frame(second)
        assert second_encoding.wait(.5), "idle second encoder is blocked by ordered mux"
        assert rec.written_frames == 0
    finally:
        allow_first.set()
        summary = rec.close()
    assert summary.written_frames == 2 and summary.dropped_frames == 0


def test_blocked_mux_reuses_native_slots_and_preserves_order(tmp_path, monkeypatch):
    """A 200ms disk pause must not require 24 full-size pixel slots at 120Hz."""
    writer = Writer(blocked=True)
    monkeypatch.setattr(cv2, "VideoWriter", lambda *_: writer)
    rec = StreamingVideoRecorder(data_root_dir=tmp_path, session_id="slow-disk", width=16,
                                 height=12, queue_capacity=2)
    rec.start()
    try:
        for seq in range(1, 25):
            frame = packet(seq)
            frame.pixels.fill(seq * 5)
            assert rec.submit_frame(frame)
            frame.pixels.fill(255)
            if seq == 1:
                assert writer.entered.wait(1)
            time.sleep(1 / 120)
        with pytest.raises(TimeoutError):
            rec.stop_and_finalize(.01)
        assert rec.frame_pool.in_use and not writer.released
        assert not rec.is_finalized
        with pytest.raises(RuntimeError, match="still draining"):
            rec.start()
    finally:
        writer.allow.set()
        summary = rec.close()
    assert summary.written_frames == summary.submitted_frames == 24
    assert summary.dropped_frames == summary.write_errors == 0
    assert summary.peak_encoded_buffer_frames > 2
    assert summary.buffer_bytes <= summary.buffer_budget_bytes
    assert summary.peak_encoded_buffer_bytes <= summary.encoded_buffer_budget_bytes
    assert not rec.frame_pool.in_use and rec._free_slots.qsize() == 2
    for seq, encoded in enumerate(writer.pixels, 1):
        pixels = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        np.testing.assert_allclose(pixels[0, 0], seq * 5, atol=2)


@pytest.mark.parametrize("reserve", [0, 640, 1280])
def test_jpeg_byte_backpressure_timeout_and_oversized_handoff(tmp_path, monkeypatch, reserve):
    """Small byte credits cannot deadlock ordered publication or free active pixels."""
    writer = Writer(blocked=True)
    monkeypatch.setattr(cv2, "VideoWriter", lambda *_: writer)
    budget = 2 * 16 * 12 * 3 + reserve
    rec = StreamingVideoRecorder(data_root_dir=tmp_path, session_id="bounded", width=16,
                                 height=12, buffer_budget_bytes=budget)
    rec.start()
    accepted = 0
    try:
        for seq in range(1, 21):
            accepted += rec.submit_frame(packet(seq))
            if seq == 1:
                assert writer.entered.wait(1)
            time.sleep(.005)
        assert 2 <= accepted < 20
        assert rec._encoded_bytes <= reserve
        assert rec.snapshot_summary().peak_encoded_buffer_bytes <= reserve
        with pytest.raises(TimeoutError):
            rec.stop_and_finalize(.01)
        assert rec.frame_pool.in_use and not writer.released
    finally:
        writer.allow.set()
        summary = rec.close()
    assert summary.submitted_frames == summary.written_frames + summary.dropped_frames
    assert summary.written_frames == accepted
    assert rec._encoded_bytes == rec._encoded_frames == 0
    assert rec._free_slots.qsize() == 2
    assert not any(t.name.startswith("P3-Jpeg") for t in threading.enumerate())
