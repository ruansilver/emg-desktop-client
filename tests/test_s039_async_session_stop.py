"""Product stop identity, asynchronous ownership, and fail-closed storage."""

import csv
import json
import queue
import threading
import time
from functools import partial
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand
from emg_client.contracts.ipc import ControlCommandType as C
from emg_client.contracts.ipc import ProcessRole as R
from emg_client.contracts.ipc import StatusEventType as E
from emg_client.emg.contracts import EmgBatch, EmgRecordedPacket, EmgStandardizedBatch
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.processes.p4_storage import P4StorageRuntime
from emg_client.vision.backfill_pool import BackfillCancelled
from emg_client.vision.backfill_results import iter_backfill_results
from emg_client.vision.capture import SyntheticCameraSource
from emg_client.vision.mediapipe_runner import MediaPipeHandRunner, SimulatedDetectorBackend


def command(kind, identity="command", payload=None, role=R.P3_VISION):
    return ControlCommand(kind, role, identity, payload or {})


def terminal(runtime, statuses, identity="stop", timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        event = statuses.get(timeout=max(.01, deadline - time.monotonic()))
        if event.event_type == E.SESSION_STOPPED and event.correlation_id == identity:
            if runtime._stop_thread is not None:
                runtime._stop_thread.join(1)
            return event.payload
    raise TimeoutError("Missing stop terminal")


@pytest.fixture
def vision(tmp_path):
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.vision.width = 32
    cfg.vision.height = 24
    cfg.vision.target_fps = 120
    cfg.vision.record_raw_video = True
    cfg.vision.offline_full_frame_backfill = True
    cfg.vision.mediapipe_workers = 2
    statuses = queue.Queue()
    runtime = P3VisionRuntime(
        cfg, queue.Queue(), statuses, enable_shm_preview=False,
        realtime_synthetic_pacing=False,
        detector_backend=SimulatedDetectorBackend(tracked_delay_ms=0),
        offline_backend_factory=partial(SimulatedDetectorBackend, tracked_delay_ms=0),
    )
    runtime.handle_command(command(C.START_SESSION, payload={"session_id": "current"}))
    for _ in range(12):
        runtime.capture_and_dispatch_once()
        time.sleep(.002)
    yield runtime, statuses, cfg
    runtime.close_resources()


def test_async_stop_keeps_ping_anchor_and_preview_responsive_and_rejects_new_session(vision):
    runtime, statuses, cfg = vision
    entered, release = threading.Event(), threading.Event()
    pool = runtime._ensure_backfill_pool()
    original = pool.backfill_session

    def blocked(**kwargs):
        entered.set()
        assert release.wait(4)
        return original(**kwargs)

    pool.backfill_session = blocked
    try:
        started = time.monotonic()
        runtime.handle_command(command(C.STOP_SESSION, "stop", {"session_id": "current"}))
        assert time.monotonic() - started < .2
        assert entered.wait(3)
        runtime.handle_command(command(C.PING, "ping"))
        runtime.handle_command(command(C.UPDATE_CONFIG, "anchor", {"emg_anchor": {
            "t_host_mono_ns": host_monotonic_ns(), "emg_timestamp_s": 1.0,
        }}))
        runtime.handle_command(command(C.START_SESSION, "next", {"session_id": "next"}))
        runtime.handle_command(command(C.UPDATE_CONFIG, "unsafe", {"config": cfg.to_dict()}))
        runtime.handle_command(command(C.PREPARE_CAMERA, "camera", {
            "vision_config": cfg.to_dict()["vision"],
        }))
        runtime.handle_command(command(C.STOP_SESSION, "stop-again"))
        events = list(statuses.queue)
        assert any(e.event_type == E.PONG and e.correlation_id == "ping" for e in events)
        assert any(e.event_type == E.CONFIG_UPDATED and e.correlation_id == "anchor"
                   for e in events)
        assert all(any(e.event_type == E.ERROR and e.correlation_id == identity for e in events)
                   for identity in ("next", "unsafe", "camera"))
        assert not any(e.event_type == E.SESSION_STOPPED for e in events)
        assert runtime.session_id == "current"
    finally:
        release.set()
    payload = terminal(runtime, statuses)
    duplicate = terminal(runtime, statuses, "stop-again")
    assert payload["session_success"] is True
    assert payload["backfill_required"] is True
    assert duplicate["backfill_results_dir"] == payload["backfill_results_dir"]
    frames = list(iter_backfill_results(payload["backfill_results_dir"],
                                      session_id="current", camera_id=cfg.vision.camera_id))
    assert len(frames) == payload["video_recording"]["written_frames"] == 12
    assert len({f.seq_num for f in frames}) == 12
    assert runtime._backfill_pool is pool


@pytest.mark.parametrize("failure", [ValueError("bad video"), BackfillCancelled("cancelled")])
def test_stop_failure_is_explicit_and_duplicate_cannot_turn_it_into_success(vision, failure):
    runtime, statuses, _ = vision
    pool = runtime._ensure_backfill_pool()
    pool.backfill_session = Mock(side_effect=failure)
    runtime.handle_command(command(C.STOP_SESSION, "stop"))
    result = terminal(runtime, statuses)
    assert result["session_success"] is False
    assert result["stop_state"] == ("cancelled" if isinstance(failure, BackfillCancelled)
                                    else "failed")
    assert Path(result["video_recording"]["video_path"]).is_file()
    assert Path(result["video_recording"]["frames_csv_path"]).is_file()
    runtime.handle_command(command(C.STOP_SESSION, "again"))
    assert terminal(runtime, statuses, "again")["session_success"] is False


def test_stopping_recorder_timeout_retains_owner_and_close_can_retry(vision, monkeypatch):
    runtime, statuses, _ = vision
    recorder = runtime.video_recorder
    stop = recorder.stop_and_finalize
    monkeypatch.setattr(recorder, "stop_and_finalize", Mock(side_effect=TimeoutError("slow mux")))
    runtime.handle_command(command(C.STOP_SESSION, "stop"))
    result = terminal(runtime, statuses)
    assert result["session_success"] is False
    assert runtime._stopping_recorder is recorder
    with pytest.raises(TimeoutError, match="slow mux"):
        runtime.close_resources()
    assert not runtime._closed
    assert runtime._stopping_recorder is recorder
    monkeypatch.setattr(recorder, "stop_and_finalize", stop)
    runtime.close_resources()
    assert runtime._closed


def test_shutdown_cancels_active_pool_and_keeps_original_stop_correlation(vision):
    runtime, statuses, _ = vision
    entered = threading.Event()
    pool = runtime._ensure_backfill_pool()

    def wait_for_cancel(**kwargs):
        entered.set()
        assert kwargs["cancel_event"].wait(3)
        raise BackfillCancelled("shutdown")

    pool.backfill_session = wait_for_cancel
    runtime.handle_command(command(C.STOP_SESSION, "stop"))
    assert entered.wait(3)
    assert runtime.handle_command(command(C.SHUTDOWN, "shutdown"))
    payload = terminal(runtime, statuses)
    assert payload["stop_state"] == "cancelled"
    runtime.close_resources()
    assert runtime._stop_thread is None
    assert not runtime._closed or runtime._backfill_pool is None


def test_runner_timeout_cannot_close_or_forget_live_backend():
    entered, release = threading.Event(), threading.Event()

    class BlockingBackend(SimulatedDetectorBackend):
        closed = 0

        def detect(self, frame, timestamp_ms):
            entered.set()
            assert release.wait(5)
            return super().detect(frame, timestamp_ms)

        def close(self):
            assert release.is_set()
            self.closed += 1

    source = SyntheticCameraSource(width=8, height=8, realtime_pacing=False)
    source.start_session()
    backend = BlockingBackend(tracked_delay_ms=0)
    runner = MediaPipeHandRunner(backend)
    runner.start()
    runner.submit_frame(source.read_frame())
    assert entered.wait(1)
    thread = runner._worker_thread
    try:
        with pytest.raises(TimeoutError):
            runner.stop(timeout_s=.01)
        assert runner._worker_thread is thread and thread.is_alive()
        assert runner._active_frame is not None
        assert not runner.wait_until_idle(.01)
        with pytest.raises(RuntimeError):
            runner.submit_frame(source.read_frame())
        assert backend.closed == 0
    finally:
        release.set()
        runner.close()
        source.close()
    runner.close()
    assert backend.closed == 1 and runner._worker_thread is None


def test_binary_results_reach_p4_and_are_removed_only_after_official_zip(vision):
    runtime, statuses, cfg = vision
    storage_status = queue.Queue()
    storage = P4StorageRuntime(cfg, queue.Queue(), storage_status, run_gc_on_startup=False)
    storage.handle_command(command(C.START_SESSION, payload={
        "session_id": "current", "require_stop_proof": True,
    }, role=R.P4_STORAGE))
    runtime.handle_command(command(C.STOP_SESSION, "stop"))
    result = terminal(runtime, statuses)
    assert result["session_success"], result.get("stop_error")
    directory = Path(result["backfill_results_dir"])
    payload = {**result, "producers_complete": True, "vision_stop_success": True}
    storage.handle_command(command(C.STOP_SESSION, "save", payload, R.P4_STORAGE))
    saved = storage_status.get_nowait()
    assert saved.event_type == E.SESSION_STARTED
    saved = storage_status.get_nowait()
    assert saved.event_type == E.SESSION_STOPPED, saved.payload
    assert not directory.exists()
    with ZipFile(saved.payload["bundle_summary"]["zip_path"]) as bundle:
        assert bundle.testzip() is None
        assert len(bundle.read("hand_landmarks.csv").splitlines()) == 13
        quality = json.loads(bundle.read("quality.json"))
        assert quality["offline_backfill"]["inferred_frames"] == 12


@pytest.mark.parametrize("payload", [
    {},
    {"vision_stop_success": False},
    {"vision_stop_success": True, "producers_complete": False},
    {"vision_stop_success": True, "producers_complete": True,
     "backfill_frames_path": "legacy.jsonl", "video_recording": {"written_frames": 12}},
])
@pytest.mark.parametrize("kind", [C.STOP_SESSION, C.SHUTDOWN])
def test_incomplete_results_never_publish_zip_and_received_data_is_recoverable(
    tmp_path, payload, kind,
):
    from emg_client.emg.mock_source import MockEmgSource

    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.vision.record_raw_video = True
    statuses = queue.Queue()
    storage = P4StorageRuntime(cfg, queue.Queue(), statuses)
    storage.handle_command(command(C.START_SESSION, payload={
        "session_id": "current", "require_stop_proof": True,
    }, role=R.P4_STORAGE))
    source = MockEmgSource()
    source.connect()
    source.start_stream()
    batch = source.read_batch()
    source.disconnect()
    storage.ingest_emg_batch(batch)
    storage.handle_command(command(
        kind, "stop", {"session_id": "current", **payload}, R.P4_STORAGE,
    ))
    assert not list(tmp_path.glob("*.zip"))
    recovery = tmp_path / "current.recovery"
    assert recovery.is_dir()
    assert (recovery / "recovery.json").is_file()
    assert len((recovery / "emg_raw.csv").read_text().splitlines()) == 1 + batch.sample_count
    P4StorageRuntime(cfg, queue.Queue(), queue.Queue())
    assert recovery.is_dir(), "Startup GC must retain attributable recovery files"


def test_start_cannot_finalize_previous_session_and_stale_stop_cannot_steal_it(tmp_path):
    cfg = AppConfig(data_root_dir=str(tmp_path))
    statuses = queue.Queue()
    storage = P4StorageRuntime(cfg, queue.Queue(), statuses)
    storage.handle_command(command(C.START_SESSION, payload={"session_id": "first"}))
    writer = storage.writer
    storage.handle_command(command(C.START_SESSION, "second", {"session_id": "second"}))
    assert storage.writer is writer and storage.session_active
    storage.handle_command(command(C.STOP_SESSION, payload={"session_id": "stale"}))
    assert storage.writer is writer and storage.session_id == "first"
    assert not list(tmp_path.glob("*.zip"))
    storage.handle_command(command(C.SHUTDOWN, payload={"abort_session": True}))


@pytest.mark.parametrize("corruption", [
    "wrong_session", "wrong_camera", "bad_hash", "truncate", "missing", "count", "incomplete",
])
def test_p4_rejects_corrupt_binary_handoff_without_publishing_or_deleting_sources(
    vision, corruption,
):
    runtime, statuses, cfg = vision
    storage = P4StorageRuntime(cfg, queue.Queue(), queue.Queue(), run_gc_on_startup=False)
    storage.handle_command(command(C.START_SESSION, payload={
        "session_id": "current", "require_stop_proof": True,
    }))
    runtime.handle_command(command(C.STOP_SESSION, "stop"))
    result = terminal(runtime, statuses)
    assert result["session_success"], result.get("stop_error")
    directory = Path(result["backfill_results_dir"])
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if corruption == "wrong_session":
        manifest["session_id"] = "previous"
    elif corruption == "wrong_camera":
        manifest["camera_id"] = "another-camera"
    elif corruption == "bad_hash":
        manifest["frames_sha256"] = "0" * 64
    elif corruption == "count":
        manifest["frame_count"] += 1
    elif corruption == "incomplete":
        manifest["completed"] = False
    elif corruption == "truncate":
        frames = directory / "frames.npy"
        frames.write_bytes(frames.read_bytes()[:-1])
    elif corruption == "missing":
        (directory / "frames.npy").unlink()
    manifest_path.write_text(json.dumps(manifest))
    storage.handle_command(command(C.STOP_SESSION, "save", {
        **result, "vision_stop_success": True, "producers_complete": True,
    }, R.P4_STORAGE))
    assert not list(Path(cfg.data_root_dir).glob("*.zip"))
    assert (Path(cfg.data_root_dir) / "current.recovery" / "recovery.json").is_file()
    assert Path(result["video_recording"]["video_path"]).is_file()
    assert directory.is_dir()


def test_product_pool_reuses_workers_across_sessions_and_worker_count_does_not_reload_live(vision):
    runtime, statuses, cfg = vision
    live = runtime.runner
    runtime.handle_command(command(C.STOP_SESSION, "stop"))
    first = terminal(runtime, statuses)
    assert first["session_success"], first.get("stop_error")
    pool = runtime._backfill_pool
    pids = pool.worker_pids
    assert len(pids) == cfg.vision.mediapipe_workers
    runtime.handle_command(command(C.START_SESSION, "start-again", {"session_id": "second"}))
    for _ in range(12):
        runtime.capture_and_dispatch_once()
        time.sleep(.002)
    runtime.handle_command(command(C.STOP_SESSION, "second-stop"))
    second = terminal(runtime, statuses, "second-stop")
    assert second["session_success"], second.get("stop_error")
    assert runtime._backfill_pool is pool
    assert pool.worker_pids == pids
    from dataclasses import replace

    updated = AppConfig.from_dict(cfg.to_dict())
    updated.vision = replace(updated.vision, mediapipe_workers=1)
    runtime._configure_session(updated)
    assert runtime.runner is live
    assert not pool.worker_pids


def test_storage_waits_for_late_data_feeder_before_formal_zip(tmp_path):
    from emg_client.emg.mock_source import MockEmgSource

    data = queue.Queue()
    storage = P4StorageRuntime(AppConfig(data_root_dir=str(tmp_path)), queue.Queue(),
                               queue.Queue(), emg_data_queue=data)
    storage.handle_command(command(C.START_SESSION, payload={"session_id": "late"}))
    source = MockEmgSource()
    source.connect()
    source.start_stream()
    batch = source.read_batch()
    source.disconnect()
    writer = threading.Thread(target=lambda: (time.sleep(.05), data.put(batch)))
    writer.start()
    try:
        storage.handle_command(command(C.STOP_SESSION, payload={
            "session_id": "late", "emg_samples_enqueued": batch.sample_count,
        }))
        with ZipFile(tmp_path / "late.zip") as bundle:
            assert len(bundle.read("emg_raw.csv").splitlines()) == 1 + batch.sample_count
    finally:
        writer.join(1)


def test_storage_waits_for_standardized_only_tail_and_keeps_raw_time_anchors(tmp_path):
    class LateTailQueue(queue.Queue):
        def __init__(self):
            super().__init__()
            self.empty_after_stop = threading.Event()

        def get_nowait(self):
            try:
                return super().get_nowait()
            except queue.Empty:
                self.empty_after_stop.set()
                raise

    data = LateTailQueue()
    storage = P4StorageRuntime(AppConfig(data_root_dir=str(tmp_path)), queue.Queue(),
                               queue.Queue(), emg_data_queue=data, buffer_rows=2)
    storage.handle_command(command(C.START_SESSION, payload={"session_id": "tail",
                                                            "require_stop_proof": True}))
    times = np.arange(5) / 1000 + 1
    raw = EmgBatch("mock", "mock:dual", 0, (times * 1e9).astype(np.int64), times,
                   np.full((5, 16), 3.0), tick_unit="us")
    output = EmgStandardizedBatch("mock", "mock:dual", 0, 0, 1000, times[::2][:2],
                                  np.zeros((2, 16)), np.full((2, 16), 8.0), np.zeros(2, "u1"))
    tail = EmgStandardizedBatch("mock", "mock:dual", 2, 0, 1000, times[-1:],
                                np.full((1, 16), 9.0), None, np.zeros(1, "u1"))
    data.put(EmgRecordedPacket(raw, output))
    assert storage.drain_and_write_once(max_emg_batches=1) == (1, 0)
    assert storage.writer.emg_raw_rows_written == 5
    assert storage.writer.emg_rows_written == 2

    def deliver_tail():
        assert data.empty_after_stop.wait(1.0)
        data.put(EmgRecordedPacket(standardized_batch=tail))

    producer = threading.Thread(target=deliver_tail)
    producer.start()
    try:
        storage.handle_command(command(C.STOP_SESSION, payload={
            "session_id": "tail", "emg_samples_enqueued": 5, "standardized_rows": 3,
            "vision_stop_success": True, "producers_complete": True,
        }))
    finally:
        producer.join(1.0)
    with ZipFile(tmp_path / "tail.zip") as bundle:
        primary = np.loadtxt(bundle.open("emg.csv"), delimiter=",", skiprows=1)
        np.testing.assert_array_equal(primary[:, 0], times[::2])
        np.testing.assert_array_equal(primary[:, 1:], [[8.] * 16, [8.] * 16, [9.] * 16])
        arrivals = np.loadtxt(bundle.open("emg_raw.csv"), delimiter=",", skiprows=1)
        np.testing.assert_array_equal(arrivals[:, 0], times)
        np.testing.assert_array_equal(arrivals[:, 1:], 3.)
        timing = list(csv.DictReader(bundle.read("emg_timing.csv").decode().splitlines()))
        assert [int(row["host_mono_ns"]) for row in timing] == raw.t_host_mono_ns.tolist()
        assert len(bundle.read("alignment_anchors.csv").splitlines()) >= 2
        descriptors = {d["stream"]: d for d in json.loads(bundle.read("manifest.json"))["files"]}
        assert descriptors["emg"]["rows"] == 3
        assert descriptors["emg"]["sample_rate_hz"] == 1000
        assert descriptors["emg_raw"]["sample_rate_hz"] == 1000
        assert descriptors["emg_timing"]["rows"] == descriptors["emg_raw"]["rows"] == 5


def test_compressed_prefix_reports_actual_decoder_progress_and_releases_on_cancel(
    tmp_path, monkeypatch,
):
    import numpy as np

    from emg_client.vision import offline_backfill
    from tests.test_s038_parallel_backfill import recording

    video, index = recording(tmp_path, 12)
    compressed = video.with_suffix(".avi")
    compressed.touch()

    class Decoder:
        grabbed = 0
        released = False

        def isOpened(self):
            return True

        def grab(self):
            self.grabbed += 1
            return True

        def read(self):
            self.grabbed += 1
            return True, np.zeros((12, 16, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    decoder = Decoder()
    monkeypatch.setattr(offline_backfill.cv2, "VideoCapture", lambda _: decoder)
    progress = []

    def advanced():
        progress.append(decoder.grabbed)
        if decoder.grabbed == 5:
            raise BackfillCancelled("cancel prefix before any inference")

    with pytest.raises(BackfillCancelled, match="cancel prefix"):
        next(offline_backfill.iter_recorded_video_frames(
            compressed, index, start_index=8, stop_index=10, on_progress=advanced,
        ))
    assert progress == [1, 2, 3, 4, 5]
    assert decoder.released


def test_worker_reports_prefix_progress_over_its_existing_control_pipe(tmp_path, monkeypatch):
    from emg_client.vision import backfill_pool
    from tests.test_s038_parallel_backfill import recording

    video, index = recording(tmp_path, 12)
    messages = []
    jobs = iter([{
        "video": str(video), "index": str(index),
        "start": 8, "warm_start": 6, "stop": 12,
        "output": str(tmp_path / "result.npy"),
    }, None])
    connection = Mock()
    connection.recv.side_effect = lambda: next(jobs)
    connection.send.side_effect = messages.append
    original = backfill_pool.iter_recorded_video_frames

    def slow_prefix(*args, **kwargs):
        callback = kwargs.get("on_progress")
        assert callback is not None
        # The decoder has made progress but has not yielded an inference frame.
        callback()
        yield from original(*args, **kwargs)

    monkeypatch.setattr(backfill_pool, "iter_recorded_video_frames", slow_prefix)
    ticks = iter(i * .6 for i in range(1000))
    monkeypatch.setattr(backfill_pool.time, "monotonic", lambda: next(ticks))
    backfill_pool._worker_main(connection, partial(SimulatedDetectorBackend, tracked_delay_ms=0))
    assert [item["kind"] for item in messages][:2] == ["ready", "progress"]
    assert messages[-1]["kind"] == "done", messages
    assert messages[-1]["count"] == 4
    connection.close.assert_called_once()


@pytest.fixture
def gui_controller(tmp_path):
    from types import SimpleNamespace

    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController

    app = QApplication.instance() or QApplication([])
    sent = []

    def send(role, kind, payload=None, **kwargs):
        sent.append((role, kind, payload))
        return str(len(sent))

    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    controller = WorkbenchController(
        window, SimpleNamespace(send_command=send), None, prepare_camera_on_start=False,
    )
    controller._ready = True
    controller._session = {"session_id": "current", "require_stop_proof": True}
    controller._state = "active"
    yield controller, sent
    controller._ready = False
    controller._state = "idle"
    controller._closing = False
    controller.close()
    controller._background.shutdown(wait=True)
    app.processEvents()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_controller_freezes_one_capture_configuration_for_all_start_commands(gui_controller):
    from dataclasses import replace

    from emg_client.contracts.ipc import StatusEvent

    controller, sent = gui_controller
    controller._state = "idle"
    controller.config.emg.sample_rate_hz = 2000
    emg = controller.config.emg
    emg.resampler = replace(emg.resampler, max_interp_gap_ms=3.0)
    controller.start_session({"collection_mode": "continuous"})
    stored = sent[-1][2]["config"]
    assert stored["emg"]["sample_rate_hz"] == 2000
    assert stored["emg"]["resampler"]["max_interp_gap_ms"] == 3.0
    # P4 starts before the producers; subsequent UI changes apply to the next run.
    emg.resampler = replace(emg.resampler, max_interp_gap_ms=4.0)
    for role, correlation in ((R.P4_STORAGE, "1"), (R.P2_EMG, "2")):
        controller.handle_status(StatusEvent(
            E.SESSION_STARTED, role, 1, correlation_id=correlation,
        ))
    assert [role for role, _, _ in sent] == [R.P4_STORAGE, R.P2_EMG, R.P3_VISION]
    assert all(message["config"] == stored for _, _, message in sent)


def test_stop_hint_requires_current_session_backfill_event(gui_controller):
    from emg_client.contracts.ipc import StatusEvent

    controller, _ = gui_controller
    controller.stop_session()
    label = controller.window.live_phase_label

    def stopping(session_id, state):
        controller.handle_status(StatusEvent(
            E.SESSION_STOPPING, R.P3_VISION, 1, correlation_id="2",
            payload={"session_id": session_id, "stop_state": state},
        ))

    stopping("current", "draining")
    assert label.text() == "正在结束采集，请稍候…"
    stopping("previous", "backfilling")
    assert label.text() == "正在结束采集，请稍候…"
    stopping("current", "backfilling")
    assert "已保存视频的每一帧" in label.text()
    assert controller._pending["2"] == C.STOP_SESSION


def test_controller_keeps_stop_pending_until_identity_checked_producers_and_storage_finish(
    gui_controller,
):
    from emg_client.contracts.ipc import StatusEvent

    controller, sent = gui_controller
    controller.stop_session()
    controller.handle_status(StatusEvent(E.SESSION_STOPPING, R.P3_VISION, 1,
        correlation_id="2", payload={"session_id": "current"}))
    assert controller._pending["2"] == C.STOP_SESSION
    assert not any(kind == C.STOP_SESSION and role == R.P4_STORAGE
                   for role, kind, _ in sent)
    controller.handle_status(StatusEvent(E.SESSION_STOPPED, R.P3_VISION, 1,
        correlation_id="2", payload={"session_id": "previous", "session_success": True}))
    assert controller._pending["2"] == C.STOP_SESSION
    controller.handle_status(StatusEvent(E.SESSION_STOPPED, R.P2_EMG, 1,
        correlation_id="1", payload={"session_id": "previous"}))
    assert controller._pending["1"] == C.STOP_SESSION
    controller.handle_status(StatusEvent(E.SESSION_STOPPED, R.P2_EMG, 1,
        correlation_id="1", payload={"session_id": "current",
            "quality_metrics": {"stop_ack_missing": True},
            "resampling_quality": {"sample_status_counts": {"native_clean": 7}}}))
    assert controller._state == "stopping"
    controller.handle_status(StatusEvent(E.SESSION_STOPPED, R.P3_VISION, 1,
        correlation_id="2", payload={"session_id": "current", "session_success": True}))
    assert sent[-1][:2] == (R.P4_STORAGE, C.STOP_SESSION)
    assert sent[-1][2]["producers_complete"] is True
    assert sent[-1][2]["resampling_quality"] == {"sample_status_counts": {"native_clean": 7}}
    assert controller._state == "stopping"
    controller.handle_status(StatusEvent(E.SESSION_STOPPED, R.P4_STORAGE, 1,
        correlation_id="3", payload={"session_id": "previous"}))
    assert controller._state == "stopping"
    controller.handle_status(StatusEvent(E.SESSION_STOPPED, R.P4_STORAGE, 1,
        correlation_id="3", payload={"session_id": "current"}))
    assert controller._state == "idle"


@pytest.mark.parametrize("already_stopping", [False, True])
def test_controller_close_cancels_visual_stop_instead_of_waiting_for_full_backfill(
    gui_controller, already_stopping,
):
    controller, sent = gui_controller
    if already_stopping:
        controller.stop_session()
    controller.close()
    assert any(role == R.P3_VISION and kind == C.SHUTDOWN for role, kind, _ in sent)
    assert controller._state == "stopping"
    assert not any(role == R.P4_STORAGE for role, _, _ in sent)


def test_gc_protects_active_and_recoverable_recording_owners(tmp_path):
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.vision.record_raw_video = True
    runtime = P4StorageRuntime(cfg, queue.Queue(), queue.Queue())
    runtime.handle_command(command(C.START_SESSION, payload={
        "session_id": "current", "require_stop_proof": True,
    }))
    source = tmp_path / "videos" / "current"
    source.mkdir(parents=True)
    (source / "source.avi").write_bytes(b"owned recording")
    pending = source.with_suffix(".partial")
    pending.mkdir()
    (pending / "pending.avi").touch()
    sweep = {"run_gc_sweep": True, "clean_partials": True, "clean_all_raw_videos": True}
    runtime.handle_command(command(C.UPDATE_CONFIG, payload=sweep))
    assert source.is_dir() and pending.is_dir()
    assert runtime.writer.partial_dir.is_dir()
    runtime.handle_command(command(C.STOP_SESSION, payload={"session_id": "current"}))
    assert not list(tmp_path.glob("*.zip"))
    restarted = P4StorageRuntime(cfg, queue.Queue(), queue.Queue())
    restarted.handle_command(command(C.UPDATE_CONFIG, payload=sweep))
    assert source.is_dir() and pending.is_dir()
    assert (tmp_path / "current.recovery" / "recovery.json").is_file()


def test_startup_abort_accepts_correlated_idle_producer_without_fabricating_session_success(
    gui_controller,
):
    from emg_client.contracts.ipc import StatusEvent

    controller, sent = gui_controller
    controller._state = "starting"
    controller._finish_session(abort=True)
    controller.handle_status(StatusEvent(E.SESSION_STOPPED, R.P2_EMG, 1,
        correlation_id="1", payload={"session_id": None, "session_active": False}))
    controller.handle_status(StatusEvent(E.SESSION_STOPPED, R.P3_VISION, 1,
        correlation_id="2", payload={"session_id": "current", "session_success": True}))
    assert sent[-1][:2] == (R.P4_STORAGE, C.STOP_SESSION)
    assert sent[-1][2]["abort_session"] is True


def test_expected_p3_exit_after_close_terminal_does_not_overwrite_its_outcome(gui_controller):
    from types import SimpleNamespace

    controller, _ = gui_controller
    outcome = {"session_id": "current", "session_success": False, "stop_state": "cancelled"}
    controller._closing = True
    controller._state = "stopping"
    controller._stops[R.P3_VISION] = outcome
    controller.supervisor.workers = {R.P3_VISION: SimpleNamespace(
        process=SimpleNamespace(exitcode=0),
    )}
    controller._check_workers()
    assert not controller._failed_roles
    assert controller._stops[R.P3_VISION] is outcome


@pytest.mark.parametrize("stop_first", [False, True])
def test_normal_qt_controller_close_cancels_recording_or_backfill_and_preserves_emg(
    tmp_path, stop_first,
):
    import multiprocessing as mp
    import uuid

    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController
    from emg_client.processes.supervisor import ProcessSupervisor
    from emg_client.vision.shm_preview import SharedMemoryPreviewReader
    from tests.test_s009_workbench_integration import _wait

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.vision.width, cfg.vision.height, cfg.vision.target_fps = 2560, 1440, 120
    cfg.vision.record_raw_video = True
    cfg.vision.offline_full_frame_backfill = True
    cfg.vision.mediapipe_workers = 2
    cfg.vision.shm_preview_name = "s039_close_" + uuid.uuid4().hex
    window = EmgMainWindow(cfg)
    supervisor = ProcessSupervisor(AppConfig.from_dict(cfg.to_dict()), heartbeat_interval_sec=.1)
    controller = WorkbenchController(window, supervisor, None)
    events = []
    controller.status_received.connect(events.append)
    window.show()
    controller.start()
    try:
        _wait(window.task_panel.start_button.isEnabled)
        window.task_panel.start_button.click()
        _wait(lambda: any(e.source_role == R.P3_VISION and
            e.payload.get("diagnostics", {}).get("captured_frames", 0) >= 120 for e in events))
        if stop_first:
            controller.stop_session()
            _wait(lambda: any(e.event_type == E.SESSION_STOPPING and
                e.payload.get("stop_state") == "backfilling" for e in events))
        started = time.monotonic()
        window.close()
        _wait(lambda: not controller._poll.isActive(), timeout=20)
        assert time.monotonic() - started < 10
        assert all(w.process.exitcode == 0 for w in supervisor.workers.values())
        terminal_event = next(e for e in events
            if e.source_role == R.P3_VISION and e.event_type == E.SESSION_STOPPED)
        assert terminal_event.payload["session_success"] is False
        assert terminal_event.payload["stop_state"] == "cancelled"
        assert not list(tmp_path.glob("*.zip"))
        recovery = next(tmp_path.glob("*.recovery"))
        assert (recovery / "recovery.json").is_file()
        emg_stop = next(e.payload for e in events
            if e.source_role == R.P2_EMG and e.event_type == E.SESSION_STOPPED)
        raw_rows = emg_stop["sample_accounting"]["enqueued"]
        output_rows = emg_stop["standardized_rows"]
        proof = json.loads((recovery / "recovery.json").read_text())["stop_payload"]
        assert proof["emg_samples_enqueued"] == raw_rows
        assert proof["standardized_rows"] == output_rows
        assert proof["resampling_quality"] == emg_stop["resampling_quality"]
        for name, expected in (("emg.csv", output_rows), ("emg_raw.csv", raw_rows),
                               ("emg_timing.csv", raw_rows)):
            with (recovery / name).open() as stream:
                assert sum(1 for _ in stream) - 1 == expected
        assert not mp.active_children()
        with pytest.raises(FileNotFoundError):
            SharedMemoryPreviewReader(name=cfg.vision.shm_preview_name)
    finally:
        if controller._poll.isActive():
            window.close()
            _wait(lambda: not controller._poll.isActive(), timeout=20)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_streaming_storage_failure_drains_to_terminal_audit_and_allows_next_session(
    tmp_path, monkeypatch,
):
    from emg_client.emg.mock_source import MockEmgSource

    cfg = AppConfig(data_root_dir=str(tmp_path))
    data, commands, statuses = queue.Queue(), queue.Queue(), queue.Queue()
    runtime = P4StorageRuntime(cfg, commands, statuses, emg_data_queue=data, buffer_rows=1)
    source = MockEmgSource()
    source.connect()
    source.start_stream()
    batch = source.read_batch()
    source.disconnect()

    def fail_write(_batch):
        raise OSError("sidecar staging failed")

    worker = threading.Thread(target=runtime.run_forever)
    worker.start()

    def next_event(kind):
        deadline = time.monotonic() + 5
        while True:
            event = statuses.get(timeout=max(0, deadline - time.monotonic()))
            if event.event_type == kind:
                return event

    try:
        next_event(E.READY)
        commands.put(command(C.START_SESSION, payload={
            "session_id": "disk-failure", "config": cfg.to_dict(),
        }, role=R.P4_STORAGE))
        next_event(E.SESSION_STARTED)
        monkeypatch.setattr(runtime.writer, "write_emg_batch", fail_write)
        data.put(batch)
        failure = next_event(E.ERROR)
        assert failure.payload["session_terminal"]
        assert failure.payload["session_id"] == "disk-failure"
        data.put(batch)
        proof = {
            "session_id": "disk-failure", "emg_samples_enqueued": 2 * batch.sample_count,
            "standardized_rows": 2 * batch.sample_count, "resampling_quality": {"example": 1},
        }
        commands.put(command(C.STOP_SESSION, payload=proof, role=R.P4_STORAGE))
        recovery = Path(next_event(E.ERROR).payload["recovery_path"])
        preserved = json.loads((recovery / "recovery.json").read_text())
        assert "sidecar staging failed" in preserved["error"]
        assert preserved["stop_payload"] == proof
        assert not (tmp_path / "disk-failure.zip").exists()

        commands.put(command(C.START_SESSION, payload={"session_id": "another"}, role=R.P4_STORAGE))
        next_event(E.SESSION_STARTED)
        commands.put(command(C.STOP_SESSION, payload={}, role=R.P4_STORAGE))
        assert next_event(E.SESSION_STOPPED).payload["bundle_summary"]["emg_rows"] == 0
    finally:
        commands.put(command(C.SHUTDOWN, role=R.P4_STORAGE))
        worker.join(5)
    assert not worker.is_alive()


@pytest.mark.parametrize("stop", [C.STOP_SESSION, C.SHUTDOWN])
@pytest.mark.parametrize("metadata_full", [False, True])
def test_recovery_retains_closed_prefix_when_rle_seal_and_metadata_fail(
    tmp_path, monkeypatch, stop, metadata_full,
):
    cfg, statuses = AppConfig(data_root_dir=str(tmp_path)), queue.Queue()
    storage = P4StorageRuntime(cfg, queue.Queue(), statuses, buffer_rows=1)
    storage.handle_command(command(C.START_SESSION, payload={"session_id": "full"}))
    assert statuses.get_nowait().event_type == E.SESSION_STARTED
    times = np.arange(4) / 1000
    storage.ingest_emg_batch(EmgBatch("mock", "mock:recovery", 0, (times * 1e9).astype(np.int64),
                                      times, np.ones((4, 16))))
    handles = (storage.writer._status_fh, storage.writer._emg_filtered_fh)
    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(storage.writer, "_finish_rle", full)
    if metadata_full:
        write = Path.write_text
        def write_text(path, *args, **kwargs):
            if path.name == "recovery.json":
                full()
            return write(path, *args, **kwargs)
        monkeypatch.setattr(Path, "write_text", write_text)

    assert storage.handle_command(command(stop, payload={"session_id": "full"})) == (
        stop == C.STOP_SESSION
    )
    event = statuses.get_nowait()
    assert event.event_type == E.ERROR
    recovery = Path(event.payload["recovery_path"])
    assert recovery.suffix == ".recovery"
    assert "unsealed" in event.payload["error"]
    if metadata_full:
        assert "recovery.json" in event.payload["error"]
    else:
        note = json.loads((recovery / "recovery.json").read_text())
        assert "unsealed" in note["error"]
    assert all(handle.closed for handle in handles)
    P4StorageRuntime(cfg, queue.Queue(), queue.Queue())
    assert len((recovery / "emg.csv").read_bytes().splitlines()) == 5
    assert not (tmp_path / "full.zip").exists()


def test_failed_recovery_rename_protects_marked_partial_across_restart(tmp_path, monkeypatch):
    cfg, statuses = AppConfig(data_root_dir=str(tmp_path)), queue.Queue()
    runtime = P4StorageRuntime(cfg, queue.Queue(), statuses)
    runtime.handle_command(command(C.START_SESSION, payload={"session_id": "retained"}))
    assert statuses.get_nowait().event_type == E.SESSION_STARTED
    partial = runtime.writer.partial_dir
    rename = Path.rename

    def no_rename(path, target):
        if path == partial:
            raise PermissionError("directory is locked")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", no_rename)
    runtime.handle_command(command(C.STOP_SESSION, payload={"producers_complete": False}))
    error = statuses.get_nowait()
    assert "directory is locked" in error.payload["error"]
    assert Path(error.payload["recovery_path"]) == partial
    assert (partial / "recovery.json").is_file()
    fresh_status = queue.Queue()
    fresh = P4StorageRuntime(cfg, queue.Queue(), fresh_status)
    assert partial.is_dir()
    fresh.handle_command(command(C.START_SESSION, payload={"session_id": "retained"}))
    assert fresh_status.get_nowait().event_type == E.ERROR
