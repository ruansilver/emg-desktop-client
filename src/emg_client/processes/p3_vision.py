"""Independent P3 vision acquisition runtime and spawn worker loop (30-120Hz + SHM + MediaPipe)."""

from __future__ import annotations

import os
import queue
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import cv2

from emg_client.config.models import (
    AppConfig,
    ConfigValidationError,
    DiscreteCollectionConfig,
    VisionConfig,
)
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    QueueAccounting,
    StatusEvent,
    StatusEventType,
)
from emg_client.logging_setup import configure_process_logging
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.platform_adapters.registry import get_platform_bundle
from emg_client.vision.augmentation_hook import (
    DataAugmentationHook,
    NoOpAugmentationHook,
)
from emg_client.vision.backfill_pool import BackfillCancelled, OfflineBackfillPool
from emg_client.vision.capture import (
    CameraFrameSource,
    RgbFrameTransform,
    build_camera_source_from_config,
)
from emg_client.vision.contracts import (
    CameraNegotiatedProfile,
    HandLandmarkFrame,
    VisionFramePacket,
    VisionStreamDiagnostics,
)
from emg_client.vision.discrete_gesture import (
    DiscreteGestureEvent,
    DiscreteTrialItem,
    DiscreteTrialPlan,
)
from emg_client.vision.gesture_state_machine import (
    DiscreteGestureStateMachine,
    DiscreteUiSnapshot,
)
from emg_client.vision.mediapipe_runner import (
    LandmarkDetectorBackend,
    MediaPipeHandRunner,
    MediaPipeTasksBackend,
    SimulatedDetectorBackend,
)
from emg_client.vision.motion_detector import DtNormalizedMotionDetector
from emg_client.vision.offline_backfill import (
    OfflineBackfillSummary,
    OfflineLandmarkBackfiller,
)
from emg_client.vision.shm_preview import SharedMemoryPreviewWriter
from emg_client.vision.time_alignment import EmgTimeAnchorBuffer
from emg_client.vision.video_recorder import (
    StreamingVideoRecorder,
    VideoFramePool,
    VideoRecordingSummary,
)

_CAMERA_CONFIG = (
    "source_kind", "camera_id", "device_index", "device_path",
    "width", "height", "target_fps", "prefer_mjpeg",
)
_DETECTOR_CONFIG = (
    "source_kind", "model_asset_path", "accelerator_preference",
)


def build_detector_backend_from_config(
    vision_cfg: VisionConfig,
    *,
    use_real_mediapipe: bool = False,
) -> LandmarkDetectorBackend:
    """Instantiate MediaPipeTasksBackend or SimulatedDetectorBackend from VisionConfig."""
    if vision_cfg.source_kind == "opencv" or use_real_mediapipe:
        return MediaPipeTasksBackend(
            model_asset_path=vision_cfg.model_asset_path,
            accelerator_preference=vision_cfg.accelerator_preference,
            mediapipe_workers=vision_cfg.mediapipe_workers,
        )
    return SimulatedDetectorBackend(
        accelerator_preference=vision_cfg.accelerator_preference,
        mediapipe_workers=vision_cfg.mediapipe_workers,
    )


class P3VisionRuntime:
    """Core runtime for P3 camera capture, zero-lag shared_memory preview, and decoupled MediaPipe.

    Can be driven directly in-process for deterministic 120Hz stress tests or executed
    inside the spawned `P3-VISION` worker process.
    """

    def __init__(
        self,
        config: AppConfig,
        cmd_queue: Any,
        status_queue: Any,
        *,
        vision_data_queue: Any | None = None,
        vision_gui_queue: Any | None = None,
        preview_ready_event: Any | None = None,
        discrete_event_queue: Any | None = None,
        source: CameraFrameSource | None = None,
        detector_backend: LandmarkDetectorBackend | None = None,
        offline_backfill_backend: LandmarkDetectorBackend | None = None,
        offline_backend_factory: Callable[[], LandmarkDetectorBackend] | None = None,
        augmentation_hook: DataAugmentationHook | None = None,
        discrete_state_machine: DiscreteGestureStateMachine | None = None,
        time_aligner: EmgTimeAnchorBuffer | None = None,
        shm_preview_name: str | None = None,
        enable_shm_preview: bool = True,
        async_inference: bool = True,
        use_real_mediapipe: bool = False,
        heartbeat_interval_sec: float = 0.5,
        idle_cmd_timeout_sec: float = 0.02,
        realtime_synthetic_pacing: bool = True,
        recorder_queue_capacity: int = 64,
        recorder_block_timeout_s: float = 0.0,
        collect_backfill_frames_in_memory: bool = True,
        pid: int | None = None,
    ) -> None:
        self._config = config
        self._config.validate()
        self._cmd_queue = cmd_queue
        self._status_queue = status_queue
        self._vision_data_queue = vision_data_queue
        self._vision_gui_queue = vision_gui_queue
        self._preview_ready_event = preview_ready_event
        self._discrete_event_queue = discrete_event_queue
        self._enable_shm_preview = bool(enable_shm_preview)
        self._shm_preview_override = shm_preview_name
        self._shm_preview_name = shm_preview_name or self._config.vision.shm_preview_name
        self._shm_preview_created = False
        self._uses_config_source = source is None
        self._uses_config_detector = detector_backend is None
        self._use_real_mediapipe = use_real_mediapipe
        self._realtime_synthetic_pacing = realtime_synthetic_pacing
        self._async_inference = bool(async_inference)
        self._heartbeat_interval_sec = float(heartbeat_interval_sec)
        self._idle_cmd_timeout_sec = float(idle_cmd_timeout_sec)
        # Display interpolation is independent of AREA inference preprocessing.
        # Fractional AREA downscaling of 2K frames can consume the capture period.
        self._preview_transform = RgbFrameTransform(cv2.INTER_LINEAR)
        self._sync_inference_transform = RgbFrameTransform()
        self._last_idle_preview_ns = 0
        self._recorder_frame_pool: VideoFramePool | None = None
        self._recorder_queue_capacity = int(recorder_queue_capacity)
        self._recorder_block_timeout_s = float(recorder_block_timeout_s)
        self._collect_backfill_frames_in_memory = bool(collect_backfill_frames_in_memory)
        self._pid = os.getpid() if pid is None else int(pid)
        self._role = ProcessRole.P3_VISION
        self._bundle = get_platform_bundle()

        self._source: CameraFrameSource = (
            source
            if source is not None
            else build_camera_source_from_config(
                self._config.vision,
                camera_adapter=self._bundle.camera,
                realtime_synthetic_pacing=realtime_synthetic_pacing,
            )
        )
        model_started = host_monotonic_ns()
        backend: LandmarkDetectorBackend = (
            detector_backend
            if detector_backend is not None
            else build_detector_backend_from_config(
                self._config.vision,
                use_real_mediapipe=use_real_mediapipe,
            )
        )
        self._model_initialization = {
            "started_mono_ns": model_started, "finished_mono_ns": host_monotonic_ns(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "backend_type": type(backend).__name__,
        }
        self._offline_backfill_backend: LandmarkDetectorBackend | None = (
            offline_backfill_backend
        )
        self._offline_backend_factory = offline_backend_factory
        self._backfill_pool: OfflineBackfillPool | None = None
        hook: DataAugmentationHook = (
            augmentation_hook
            if augmentation_hook is not None
            else NoOpAugmentationHook(
                enabled=bool(
                    self._config.vision.enable_augmentation_hook
                    or self._config.discrete.enable_augmentation_hook
                )
            )
        )

        self._queue_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self.status_accounting = QueueAccounting(queue_name="P3-VISION->P1.status")
        self.data_accounting = QueueAccounting(queue_name="P3-VISION->P4.vision_data")
        self.tracked_frame_accounting = QueueAccounting(
            queue_name="P3-VISION->P4.tracked_landmarks"
        )
        self.gui_accounting = QueueAccounting(queue_name="P3-VISION->P1.vision_gui")
        self.discrete_event_accounting = QueueAccounting(
            queue_name="P3-VISION->P4.discrete_events"
        )
        self._session_discrete_base: tuple[int, int, int] = (0, 0, 0)

        self._time_aligner: EmgTimeAnchorBuffer = (
            time_aligner if time_aligner is not None else EmgTimeAnchorBuffer()
        )
        self._discrete_state_machine: DiscreteGestureStateMachine = (
            discrete_state_machine
            if discrete_state_machine is not None
            else self._build_discrete_state_machine(self._config.discrete, hook)
        )
        self._collection_mode: str = "continuous"
        self._motion_monitor = DtNormalizedMotionDetector.from_config(self._config.discrete)
        self._motion_revision = 0
        self._motion_completed = 0
        self._motion_feedback: dict[str, Any] = {}
        self._motion_applied_after_ns = 0
        self._motion_last_frame_ns = -1
        self._motion_diagnostics_enabled = False
        self._last_gui_publish_ns = 0
        self._last_gui_state = None

        self._runner = MediaPipeHandRunner(
            backend=backend,
            augmentation_hook=hook,
            on_result=self._on_landmark_result,
        )
        self._shm_writer: SharedMemoryPreviewWriter | None = None
        self._video_recorder: StreamingVideoRecorder | None = None
        self._last_recording_summary: VideoRecordingSummary | None = None
        self._last_backfill_summary: OfflineBackfillSummary | dict[str, Any] | None = None
        self._last_backfilled_frames: list[HandLandmarkFrame] = []
        self._backfill_frames_path: Path | None = None
        self._backfill_results_dir: Path | None = None
        self._stream_backfill = False

        self._session_active = False
        self._session_stopping = False
        self._stop_lock = threading.Lock()
        self._stop_cancel = threading.Event()
        self._stop_thread: threading.Thread | None = None
        self._stopping_recorder: StreamingVideoRecorder | None = None
        self._last_stop_outcome: dict[str, Any] | None = None
        self._stop_command_ids: list[str] = []
        self._stop_shutdown_id: str | None = None
        self._shutdown_after_stop = False
        self._preview_enabled = False
        self._idle_preview_frames = 0
        self._preview_read_failures = 0
        self._session_id: str | None = None
        self._last_heartbeat_mono = time.monotonic()

        self._captured_frames = 0
        self._preview_published_frames = 0
        self._capture_errors = 0
        self._capture_timestamps_s: deque[float] = deque(maxlen=256)
        self._capture_fps = 0.0
        self._closed = False

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def source(self) -> CameraFrameSource:
        return self._source

    @property
    def runner(self) -> MediaPipeHandRunner:
        return self._runner

    @property
    def shm_writer(self) -> SharedMemoryPreviewWriter | None:
        return self._shm_writer

    @property
    def shm_preview_name(self) -> str:
        return self._shm_writer.name if self._shm_writer is not None else self._shm_preview_name

    @property
    def video_recorder(self) -> StreamingVideoRecorder | None:
        return self._video_recorder

    @property
    def last_recording_summary(self) -> VideoRecordingSummary | None:
        return self._last_recording_summary

    @property
    def last_backfill_summary(self) -> OfflineBackfillSummary | dict[str, Any] | None:
        return self._last_backfill_summary

    @property
    def last_backfilled_frames(self) -> list[HandLandmarkFrame]:
        return self._last_backfilled_frames

    @property
    def session_active(self) -> bool:
        return self._session_active

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def captured_frames(self) -> int:
        return self._captured_frames

    @property
    def preview_published_frames(self) -> int:
        return self._preview_published_frames

    @property
    def collection_mode(self) -> str:
        return self._collection_mode

    @property
    def time_aligner(self) -> EmgTimeAnchorBuffer:
        return self._time_aligner

    @property
    def discrete_state_machine(self) -> DiscreteGestureStateMachine:
        return self._discrete_state_machine

    @property
    def discrete_events(self) -> list[DiscreteGestureEvent]:
        return self._discrete_state_machine.events

    def record_emg_time_anchor(
        self,
        t_host_mono_ns: int,
        emg_timestamp_s: float,
    ) -> None:
        """Record a `(t_host_mono_ns, emg_timestamp_s)` time anchor for discrete event alignment."""
        self._time_aligner.record_anchor(t_host_mono_ns, emg_timestamp_s)

    def start_discrete_collection(
        self,
        now_host_mono_ns: int | None = None,
        *,
        trial_plan: DiscreteTrialPlan | None = None,
    ) -> DiscreteUiSnapshot:
        """Switch P3 runtime to discrete mode and start the discrete gesture state machine."""
        self._collection_mode = "discrete"
        now_ns = host_monotonic_ns() if now_host_mono_ns is None else int(now_host_mono_ns)
        return self._discrete_state_machine.start(now_ns, trial_plan=trial_plan)

    def _build_discrete_state_machine(
        self,
        config: DiscreteCollectionConfig,
        hook: DataAugmentationHook,
        trial_plan: DiscreteTrialPlan | None = None,
    ) -> DiscreteGestureStateMachine:
        if trial_plan is None and not any(label.code > 0 for label in config.labels):
            # The catalog can have zero schedulable gestures while continuous mode is usable.
            idle_plan_config = DiscreteCollectionConfig(
                max_actions_per_session=config.max_actions_per_session,
            )
            trial_plan = DiscreteTrialPlan.generate(idle_plan_config, num_trials=1)
        return DiscreteGestureStateMachine(
            config=config,
            trial_plan=trial_plan,
            time_aligner=self._time_aligner,
            augmentation_hook=hook,
        )

    def _configure_session(self, config: AppConfig) -> None:
        previous = self._config.vision
        current = config.vision
        replace_camera = self._uses_config_source and any(
            getattr(previous, field) != getattr(current, field) for field in _CAMERA_CONFIG
        )
        replace_detector = self._uses_config_detector and any(
            getattr(previous, field) != getattr(current, field) for field in _DETECTOR_CONFIG
        )
        if replace_detector:
            self._runner.close()
            backend = build_detector_backend_from_config(
                current, use_real_mediapipe=self._use_real_mediapipe,
            )
            runner = MediaPipeHandRunner(
                backend=backend,
                augmentation_hook=self._runner.augmentation_hook,
                on_result=self._on_landmark_result,
            )
            self._runner = runner
        if replace_camera:
            source = build_camera_source_from_config(
                current,
                camera_adapter=self._bundle.camera,
                realtime_synthetic_pacing=self._realtime_synthetic_pacing,
            )
            self._source.close()
            self._source = source
        if (self._backfill_pool is not None
                and (previous.mediapipe_workers != current.mediapipe_workers
                     or replace_detector)):
            self._backfill_pool.close()
            self._backfill_pool = None
        name = self._shm_preview_override or current.shm_preview_name
        if self._shm_writer is not None and (replace_camera or name != self._shm_preview_name):
            self._shm_writer.close(unlink=True)
            self._shm_writer = None
        self._shm_preview_name = name
        self._config = config

    def _ensure_backfill_pool(self) -> OfflineBackfillPool:
        workers = int(self._config.vision.mediapipe_workers)
        if self._backfill_pool is not None and self._backfill_pool.workers != workers:
            self._backfill_pool.close()
            self._backfill_pool = None
        if self._backfill_pool is None:
            factory = self._offline_backend_factory or partial(
                build_detector_backend_from_config,
                replace(self._config.vision, accelerator_preference="cpu", mediapipe_workers=1),
                use_real_mediapipe=self._use_real_mediapipe,
            )
            self._backfill_pool = OfflineBackfillPool(
                workers=workers, backend_factory=factory,
            )
        return self._backfill_pool

    def _complete_stop(self, cmd: ControlCommand, recorder: StreamingVideoRecorder | None) -> None:
        command_ids = [cmd.command_id]
        session_id = str(cmd.payload.get("session_id") or self._session_id or "")
        outcome: dict[str, Any] = {
            "session_id": session_id,
            "session_success": False,
            "stop_state": "failed",
            "backfill_required": False,
            "backfill_results_dir": None,
            "stop_error": None,
        }
        try:
            deadline = time.monotonic() + 60.0
            while not self._runner.wait_until_idle(timeout_s=0.05):
                if self._stop_cancel.is_set() or time.monotonic() >= deadline:
                    raise TimeoutError("Live vision inference did not drain; owner retained")
            if self._discrete_state_machine.is_active:
                self._discrete_state_machine.reset_to_idle(host_monotonic_ns())
            recording = recorder.stop_and_finalize() if recorder is not None else None
            self._last_recording_summary = recording
            self._stopping_recorder = None
            if recording is not None and (
                not recording.finalized or recording.write_errors
                or recording.submitted_frames != recording.written_frames
                or recording.dropped_frames
            ):
                raise ValueError("Recording did not drain without frame loss")
            run_backfill = bool(cmd.payload.get(
                "offline_full_frame_backfill", self._config.vision.offline_full_frame_backfill,
            ))
            required = bool(
                run_backfill and recording is not None and recording.written_frames > 0
            )
            outcome["backfill_required"] = required
            if required:
                if not recording.video_path or not recording.frames_csv_path:
                    raise RuntimeError("Finalized video is missing its frame index")
                output_dir = Path(recording.video_path).parent / (
                    f"{session_id}_{recording.camera_id}_backfill"
                )
                self.emit_status(
                    StatusEventType.SESSION_STOPPING, correlation_id=cmd.command_id,
                    payload={"session_id": session_id, "stop_state": "backfilling"},
                )
                summary = self._ensure_backfill_pool().backfill_session(
                    video_path=recording.video_path,
                    frames_csv_path=recording.frames_csv_path,
                    output_dir=output_dir,
                    session_id=session_id,
                    camera_id=recording.camera_id,
                    cancel_event=self._stop_cancel,
                )
                if int(summary.get("inferred_frames", -1)) != recording.written_frames:
                    raise ValueError("Backfill result count does not match finalized recording")
                self._last_backfill_summary = summary
                self._backfill_results_dir = Path(summary["result_dir"])
                outcome["backfill_results_dir"] = str(self._backfill_results_dir)
            self._backfill_frames_path = None
            outcome["session_success"] = True
            outcome["stop_state"] = "completed"
        except BackfillCancelled as exc:
            outcome["stop_state"] = "cancelled"
            outcome["stop_error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            outcome["stop_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            with self._stop_lock:
                self._session_active = False
                self._last_stop_outcome = outcome
                command_ids = list(dict.fromkeys((*self._stop_command_ids, *command_ids)))
                self._stop_command_ids.clear()

        for command_id in command_ids:
            if not outcome["session_success"]:
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=command_id,
                    payload={**outcome, "session_terminal": True,
                             "error": outcome["stop_error"] or "Session stop failed"},
                )
            self.emit_status(
                StatusEventType.SESSION_STOPPED,
                correlation_id=command_id,
                payload=self.build_telemetry_payload(**outcome),
            )
        with self._stop_lock:
            self._session_stopping = False

    def _begin_stop(self, cmd: ControlCommand) -> None:
        requested_session = str(cmd.payload.get("session_id") or self._session_id or "")
        if self._session_id and requested_session != self._session_id:
            self.emit_status(
                StatusEventType.ERROR,
                correlation_id=cmd.command_id,
                payload={"session_id": requested_session, "session_terminal": True,
                         "error": "STOP_SESSION does not match the active session"},
            )
            return
        with self._stop_lock:
            if self._session_stopping and self._last_stop_outcome is not None:
                command_ids = []
                recorder = None
            elif self._session_stopping:
                self._stop_command_ids.append(cmd.command_id)
                command_ids = list(self._stop_command_ids)
                recorder = None
            elif not self._session_active:
                command_ids = []
                recorder = None
            else:
                self._session_stopping = True
                self._session_active = False
                self._stop_command_ids = [cmd.command_id]
                command_ids = list(self._stop_command_ids)
                recorder = self._video_recorder
                self._stopping_recorder = recorder
                self._video_recorder = None
                if not self._preview_enabled and self._source.is_streaming:
                    self._source.stop_session()
        if not command_ids:
            self.emit_status(
                StatusEventType.SESSION_STOPPED,
                correlation_id=cmd.command_id,
                payload=self.build_telemetry_payload(
                    **(self._last_stop_outcome or {
                        "session_id": requested_session, "session_success": True,
                        "stop_state": "completed", "backfill_required": False,
                        "backfill_results_dir": None,
                    }),
                ),
            )
            return
        for command_id in command_ids:
            self.emit_status(
                StatusEventType.SESSION_STOPPING,
                correlation_id=command_id,
                payload={"session_id": requested_session, "stop_state": "draining"},
            )
        with self._stop_lock:
            if self._stop_thread is not None and self._stop_thread.is_alive():
                return
            self._stop_thread = threading.Thread(
                target=self._complete_stop,
                args=(cmd, recorder),
                name=f"P3-SessionStop-{requested_session}",
                daemon=False,
            )
            self._stop_thread.start()

    def _prepare_session(self, payload: dict[str, Any]) -> int:
        config_payload = payload.get("config")
        config = AppConfig.from_dict(config_payload) if config_payload is not None else self._config
        mode = str(payload.get("mode", payload.get("collection_mode", "continuous"))).lower()
        plan = None
        discrete = config.discrete
        if mode == "discrete":
            if not any(label.code > 0 for label in discrete.labels):
                raise ConfigValidationError("No active gesture labels for discrete collection")
            if "trial_plan" in payload:
                plan = DiscreteTrialPlan(
                    (DiscreteTrialItem(**item) for item in payload["trial_plan"]),
                    strategy=str(payload.get("trial_strategy", "balanced_random")),
                    max_actions_per_session=discrete.max_actions_per_session,
                )
                per_trial = discrete.prepare_countdown_sec + discrete.action_window_sec
                if discrete.sub_mode == "fast_transition":
                    per_trial += discrete.fast_transition_delay_sec
                if discrete.start_pause_sec + len(plan) * per_trial > (
                    discrete.max_session_duration_sec + 1e-9
                ):
                    raise ConfigValidationError("Trial plan exceeds discrete session duration")

        if self._async_inference and not self._runner.wait_until_idle(timeout_s=2.0):
            raise RuntimeError("Previous vision inference is still running")
        if config_payload is not None:
            self._configure_session(config)
            self._discrete_state_machine = self._build_discrete_state_machine(
                discrete, self._runner.augmentation_hook, plan,
            )
        elif plan is not None:
            self._discrete_state_machine.set_trial_plan(plan)
        self._collection_mode = "discrete" if mode == "discrete" else "continuous"
        start_ns = int(payload.get("start_host_mono_ns", host_monotonic_ns()))
        if config_payload is not None:
            self._time_aligner.clear(session_start_host_mono_ns=start_ns)
        for t_ns, emg_s in payload.get("emg_anchors", ()):
            self._time_aligner.record_anchor(int(t_ns), float(emg_s))
        self._motion_monitor = DtNormalizedMotionDetector.from_config(config.discrete)
        self._motion_revision = 0
        self._motion_completed = 0
        self._motion_feedback = {}
        self._motion_applied_after_ns = 0
        self._motion_last_frame_ns = -1
        self._motion_diagnostics_enabled = False
        self._last_gui_publish_ns = 0
        self._last_gui_state = None
        self._last_recording_summary = None
        self._last_backfill_summary = None
        self._last_backfilled_frames = []
        self._backfill_frames_path = None
        self._backfill_results_dir = None
        self._last_stop_outcome = None
        if not self._shutdown_after_stop:
            self._stop_cancel.clear()
        self._stream_backfill = config_payload is not None
        self._capture_timestamps_s.clear()
        self._capture_fps = 0.0
        with self._queue_lock:
            self._session_discrete_base = (
                self.discrete_event_accounting.produced,
                self.discrete_event_accounting.enqueued,
                self.discrete_event_accounting.drop_overflow,
            )
        return start_ns

    def _ensure_shm_writer(self, profile: CameraNegotiatedProfile) -> None:
        if not self._enable_shm_preview:
            return
        w, h = RgbFrameTransform.dimensions(
            max(1, profile.actual_width), max(1, profile.actual_height),
            self._config.vision.preview_max_width, self._config.vision.preview_max_height,
        )
        if (
            self._shm_writer is not None
            and not self._shm_writer.is_closed
            and self._shm_writer.width == w
            and self._shm_writer.height == h
        ):
            return
        if self._shm_writer is not None:
            self._shm_writer.close(unlink=True)
        # Windows keeps a named mapping alive while any reader still has it open.
        # Publish replacements under a fresh name, then consumers detach the old one.
        name = (f"{self._shm_preview_name}_{uuid.uuid4().hex}"
                if self._shm_preview_created else self._shm_preview_name)
        self._shm_preview_created = True
        try:
            self._shm_writer = SharedMemoryPreviewWriter(name=name, width=w, height=h)
        except FileExistsError:
            self._shm_writer = SharedMemoryPreviewWriter(
                name=f"{self._shm_preview_name}_{uuid.uuid4().hex}", width=w, height=h,
            )

    def release_video_frame_pool(self) -> None:
        """Explicitly release any idle raw-video VideoFramePool buffers (DEC-022)."""
        pool = self._recorder_frame_pool
        if pool is None or pool.in_use:
            return
        pool.release()
        self._recorder_frame_pool = None

    def _start_video_recorder_if_enabled(
        self,
        profile: CameraNegotiatedProfile,
        *,
        session_id: str,
        cmd_payload: dict[str, Any],
    ) -> None:
        if self._video_recorder is not None:
            self._last_recording_summary = self._video_recorder.stop_and_finalize()
            self._video_recorder = None

        record_raw_video = bool(
            cmd_payload.get("record_raw_video", self._config.vision.record_raw_video)
        )
        if not record_raw_video:
            self.release_video_frame_pool()
            return

        data_root_dir = Path(str(cmd_payload.get("data_root_dir", self._config.data_root_dir)))
        target_fps = float(profile.actual_fps or self._config.vision.target_fps)
        pool = self._recorder_frame_pool
        shape = (max(1, profile.actual_height), max(1, profile.actual_width), 3)
        if pool is not None and (
            pool.shape != shape
            or pool.budget_bytes != self._config.vision.recording_buffer_bytes
        ):
            self.release_video_frame_pool()
            pool = None
        self._video_recorder = StreamingVideoRecorder(
            data_root_dir=data_root_dir,
            session_id=session_id,
            camera_id=self._source.camera_id,
            width=max(1, profile.actual_width),
            height=max(1, profile.actual_height),
            target_fps=max(1.0, target_fps),
            queue_capacity=self._recorder_queue_capacity,
            block_timeout_s=self._recorder_block_timeout_s,
            buffer_budget_bytes=self._config.vision.recording_buffer_bytes,
            frame_pool=pool,
        )
        self._recorder_frame_pool = self._video_recorder.frame_pool
        self._video_recorder.start()

    def run_offline_backfill(
        self,
        *,
        recording_summary: VideoRecordingSummary | None = None,
        output_csv_path: str | Path | None = None,
        collect_frames: bool | None = None,
        on_frame: Callable[[HandLandmarkFrame], None] | None = None,
    ) -> tuple[OfflineBackfillSummary, list[HandLandmarkFrame]]:
        """Run full-frame offline MediaPipe backfill on the recorded video of the session."""
        rec_summary = (
            recording_summary
            if recording_summary is not None
            else self._last_recording_summary
        )
        if rec_summary is None:
            raise RuntimeError("No finalized VideoRecordingSummary available for offline backfill")

        backend = (
            self._offline_backfill_backend
            if self._offline_backfill_backend is not None
            else self._runner.backend
        )
        backfiller = OfflineLandmarkBackfiller(
            detector_backend=backend,
            augmentation_hook=self._runner.augmentation_hook,
            reset_backend_before_run=True,
        )
        should_collect = (
            self._collect_backfill_frames_in_memory
            if collect_frames is None
            else bool(collect_frames)
        )
        summary, frames = backfiller.backfill_from_recording_summary(
            rec_summary,
            output_csv_path=output_csv_path,
            collect_frames=should_collect,
            on_frame=on_frame,
        )
        self._last_backfill_summary = summary
        self._last_backfilled_frames = frames
        return summary, frames

    def _on_landmark_result(self, frame: HandLandmarkFrame) -> None:
        diagnostic = None
        snapshot = None
        event = None
        sample = None
        feedback = None
        continuous_feature = None
        with self._queue_lock:
            if self._collection_mode == "discrete" and self._discrete_state_machine.is_active:
                (snapshot, sample, event), diagnostic = (
                    self._discrete_state_machine.process_landmark_frame_deferred(frame)
                )
                if sample is not None and sample.offset_host_mono_ns is not None:
                    self._motion_completed += 1
            elif self._collection_mode == "discrete":
                snapshot = self._discrete_state_machine.snapshot()

            fresh = frame.t_host_mono_ns > self._motion_last_frame_ns
            if self._collection_mode == "continuous" and self._motion_diagnostics_enabled:
                if fresh:
                    if self._motion_monitor.latched:
                        self._motion_monitor.reset()
                    continuous_feature = self._motion_monitor.extract_point_from_frame(frame)
                    sample = self._motion_monitor._update_validated_point(
                        continuous_feature, frame.t_host_mono_ns,
                    )
                    if sample.latched:
                        self._motion_completed += 1
                else:
                    frame.motion_diagnostics = {
                        "config_revision": self._motion_revision,
                        "input_status": "stale_ignored", "sample": None,
                        "purpose": "live_tuning",
                    }
            if fresh:
                self._motion_last_frame_ns = frame.t_host_mono_ns
            if sample is not None and fresh:
                detector = (self._discrete_state_machine.motion_detector
                            if diagnostic is not None else self._motion_monitor)
                feedback = {
                    **detector.settings(), "config_revision": self._motion_revision,
                    "applied_after_host_mono_ns": self._motion_applied_after_ns,
                    "completed_count": self._motion_completed,
                    "host_mono_ns": frame.t_host_mono_ns,
                }

            gui_state = (
                snapshot.phase, snapshot.current_trial_index, snapshot.action_completed_check,
                snapshot.session_completed, self._motion_revision,
            ) if snapshot is not None else (self._motion_revision, self._motion_completed)
            now_ns = host_monotonic_ns()
            publish_gui = self._vision_gui_queue is not None and (
                gui_state != self._last_gui_state
                or now_ns - self._last_gui_publish_ns >= 1_000_000_000 // 30
            )
            if publish_gui:
                self._last_gui_publish_ns = now_ns
                self._last_gui_state = gui_state

        # State is consistent now. Serialize owned observations and publish without
        # holding the control/config lock (queues can trigger arbitrary consumer work).
        if diagnostic is not None:
            frame.motion_diagnostics = diagnostic.to_dict()
        if feedback is not None:
            feedback["sample"] = (
                frame.motion_diagnostics["sample"] if diagnostic is not None else sample.to_dict()
            )
            if diagnostic is None:
                frame.motion_diagnostics = {
                    **feedback, "purpose": "live_tuning",
                    "feature": (continuous_feature.tolist()
                                if continuous_feature is not None else None),
                }
            with self._queue_lock:
                if (feedback["config_revision"] == self._motion_revision
                        and feedback["host_mono_ns"] == self._motion_last_frame_ns):
                    self._motion_feedback = feedback

        if event is not None:
            self._enqueue_discrete_event(event)
        enqueued = True
        if self._vision_data_queue is not None:
            try:
                self._vision_data_queue.put_nowait(frame)
            except queue.Full:
                enqueued = False
        with self._queue_lock:
            if enqueued:
                self.data_accounting.record_put_success(1)
                if frame.should_write_csv_row():
                    self.tracked_frame_accounting.record_put_success(1)
            else:
                self.data_accounting.record_put_drop(1)
                if frame.should_write_csv_row():
                    self.tracked_frame_accounting.record_put_drop(1)
            motion_feedback = self._motion_feedback
        if publish_gui:
            self._enqueue_latest_gui_update({
                "landmark_frame": frame,
                "motion_feedback": motion_feedback,
                "discrete_snapshot": snapshot.to_dict() if snapshot is not None else None,
            })

    def _enqueue_discrete_event(self, event: DiscreteGestureEvent) -> None:
        target = (self._discrete_event_queue if self._discrete_event_queue is not None
                  else self._vision_data_queue)
        try:
            if target is not None:
                target.put_nowait(event)
            enqueued = True
        except queue.Full:
            enqueued = False
        with self._queue_lock:
            if enqueued:
                self.discrete_event_accounting.record_put_success(1)
            else:
                self.discrete_event_accounting.record_put_drop(1)

    def _update_motion_settings(self, payload: dict[str, Any]) -> None:
        if not self._session_active or payload.get("session_id") != self._session_id:
            raise ConfigValidationError("Motion update belongs to an inactive session")
        config = self._config.discrete.with_motion_settings(payload["motion_settings"])
        monitor = DtNormalizedMotionDetector.from_config(config)
        with self._queue_lock:
            revision = self._motion_revision + 1
            after_ns = max(0, self._motion_last_frame_ns)
            event = self._discrete_state_machine.update_motion_settings(
                config.motion_settings(), after_ns, revision=revision,
            )
            self._config.discrete = config
            self._motion_monitor = monitor
            self._motion_revision = revision
            self._motion_applied_after_ns = after_ns
            self._motion_feedback = {}
            self._motion_diagnostics_enabled = True
        if event is not None:
            self._enqueue_discrete_event(event)

    def _enqueue_latest_gui_update(self, update: dict[str, Any]) -> None:
        """Replace stale render results when the GUI briefly falls behind inference."""
        try:
            self._vision_gui_queue.put_nowait(update)
        except queue.Full:
            dropped = 0
            while True:
                try:
                    self._vision_gui_queue.get_nowait()
                except queue.Empty:
                    break
                dropped += 1
            if dropped:
                with self._queue_lock:
                    self.gui_accounting.record_put_drop(dropped)
            try:
                self._vision_gui_queue.put_nowait(update)
            except queue.Full:
                with self._queue_lock:
                    self.gui_accounting.record_put_drop(1)
                return
        with self._queue_lock:
            self.gui_accounting.record_put_success(1)

    def build_diagnostics(self) -> VisionStreamDiagnostics:
        p50_ms, p95_ms = self._runner.latency_percentiles_ms()
        latest_q = self._runner.latest_quality
        rec_summary = (
            self._video_recorder.snapshot_summary()
            if self._video_recorder is not None
            else self._last_recording_summary
        )
        bf_summary = self._last_backfill_summary
        with self._queue_lock:
            base_prod, base_enq, base_drop = self._session_discrete_base
            generated_events = self.discrete_event_accounting.produced - base_prod
            enqueued_events = self.discrete_event_accounting.enqueued - base_enq
            event_queue_drop_overflow = self.discrete_event_accounting.drop_overflow - base_drop
        return VisionStreamDiagnostics(
            camera_id=self._source.camera_id,
            source_kind=self._source.source_kind,
            captured_frames=self._captured_frames,
            submitted_frames=self._runner.submitted_frames,
            preview_published_frames=self._preview_published_frames,
            inferred_frames=self._runner.inferred_frames,
            tracked_hand_frames=self._runner.tracked_hand_frames,
            hand_detected_frames=self._runner.hand_detected_frames,
            no_hand_frames=self._runner.no_hand_frames,
            skipped_busy_frames=self._runner.skipped_busy_frames,
            generated_events=generated_events,
            enqueued_events=enqueued_events,
            event_queue_drop_overflow=event_queue_drop_overflow,
            capture_errors=self._capture_errors,
            inference_errors=self._runner.inference_errors,
            session_start_count=self._source.session_start_count,
            session_stop_count=self._source.session_stop_count,
            device_open_count=self._source.open_count,
            capture_fps=self._capture_fps,
            inference_fps=self._runner.inference_fps,
            last_inference_latency_ms=self._runner.last_inference_latency_ms,
            p50_inference_latency_ms=p50_ms,
            p95_inference_latency_ms=p95_ms,
            max_inference_latency_ms=self._runner.max_inference_latency_ms,
            active_delegate=self._runner.backend.active_delegate,
            latest_quality_state=latest_q.state.value,
            video_submitted_frames=(
                rec_summary.submitted_frames if rec_summary is not None else 0
            ),
            video_written_frames=(
                rec_summary.written_frames if rec_summary is not None else 0
            ),
            video_dropped_frames=(
                rec_summary.dropped_frames if rec_summary is not None else 0
            ),
            video_write_errors=(
                rec_summary.write_errors if rec_summary is not None else 0
            ),
            offline_backfilled_frames=(
                (bf_summary.get("inferred_frames", 0) if isinstance(bf_summary, dict)
                 else bf_summary.inferred_frames) if bf_summary is not None else 0
            ),
            offline_backfilled_tracked_frames=(
                (bf_summary.get("tracked_hand_frames", 0) if isinstance(bf_summary, dict)
                 else bf_summary.tracked_hand_frames) if bf_summary is not None else 0
            ),
        )

    def build_telemetry_payload(self, **extra: Any) -> dict[str, Any]:
        diag = self.build_diagnostics()
        profile = self._source.negotiated_profile
        rec_summary = (
            self._video_recorder.snapshot_summary()
            if self._video_recorder is not None
            else self._last_recording_summary
        )
        bf_summary = self._last_backfill_summary
        with self._queue_lock:
            accounts = [replace(account) for account in (
                self.data_accounting, self.tracked_frame_accounting,
                self.gui_accounting, self.discrete_event_accounting,
            )]
            motion_feedback = dict(self._motion_feedback)
            motion_config = {
                "revision": self._motion_revision,
                "settings": self._config.discrete.motion_settings(),
                "applied_after_host_mono_ns": self._motion_applied_after_ns,
            }

            discrete_snapshot = self._discrete_state_machine.snapshot()
        data_acc, tracked_acc, gui_acc, disc_acc = (asdict(account) for account in accounts)

        payload: dict[str, Any] = {
            "platform": self._bundle.platform.value,
            "session_active": self._session_active,
            "session_stopping": self._session_stopping,
            "preview_enabled": self._preview_enabled,
            "idle_preview_frames": self._idle_preview_frames,
            "session_id": self._session_id,
            "collection_mode": self._collection_mode,
            "camera_id": self._source.camera_id,
            "source_kind": self._source.source_kind,
            "is_open": self._source.is_open,
            "is_streaming": self._source.is_streaming,
            "shm_preview_name": self.shm_preview_name if self._enable_shm_preview else None,
            "negotiated_profile": profile.to_dict() if profile is not None else None,
            "accelerator_decision": asdict(self._runner.backend.accelerator_decision),
            "latest_quality": self._runner.latest_quality.to_dict(),
            "diagnostics": diag.to_dict(),
            "data_accounting": data_acc,
            "tracked_frame_accounting": tracked_acc,
            "gui_accounting": gui_acc,
            "discrete_event_accounting": disc_acc,
            "generated_events": diag.generated_events,
            "enqueued_events": diag.enqueued_events,
            "event_queue_drop_overflow": diag.event_queue_drop_overflow,
            "motion_config": motion_config,
            "motion_feedback": motion_feedback,
            "discrete_snapshot": discrete_snapshot.to_dict(),
            "backfill_frames_path": (
                str(self._backfill_frames_path) if self._backfill_frames_path else None
            ),
            "backfill_results_dir": (
                str(self._backfill_results_dir) if self._backfill_results_dir else None
            ),
            "video_recording_enabled": bool(self._config.vision.record_raw_video),
            "offline_backfill_enabled": bool(
                self._config.vision.offline_full_frame_backfill
            ),
            "video_recording": (
                rec_summary.to_dict() if rec_summary is not None else None
            ),
            "offline_backfill": (
                (dict(bf_summary) if isinstance(bf_summary, dict) else bf_summary.to_dict())
                if bf_summary is not None else None
            ),
        }
        payload.update(extra)
        return payload

    def emit_status(
        self,
        event_type: StatusEventType,
        *,
        correlation_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> StatusEvent:
        """Emit a StatusEvent to P1 while maintaining strict status_accounting conservation."""
        with self._status_lock:
            return self._emit_status(event_type, correlation_id=correlation_id, payload=payload)

    def _emit_status(
        self, event_type: StatusEventType, *, correlation_id: str | None,
        payload: dict[str, Any] | None,
    ) -> StatusEvent:
        self.status_accounting.record_put_success(1)
        snapshot = QueueAccounting(
            queue_name=self.status_accounting.queue_name,
            produced=self.status_accounting.produced,
            enqueued=self.status_accounting.enqueued,
            consumed=self.status_accounting.consumed,
            drop_overflow=self.status_accounting.drop_overflow,
        )
        event = StatusEvent(
            event_type=event_type,
            source_role=self._role,
            pid=self._pid,
            correlation_id=correlation_id,
            accounting=snapshot,
            payload=payload if payload is not None else {},
        )
        try:
            self._status_queue.put_nowait(event)
        except queue.Full:
            self.status_accounting.enqueued -= 1
            self.status_accounting.drop_overflow += 1
        return event

    def capture_and_dispatch_once(self) -> VisionFramePacket | None:
        """Grab one frame, publish to SHM preview, stream to recorder, and submit to MediaPipe."""
        if not (self._session_active or self._preview_enabled) or not self._source.is_streaming:
            return None

        try:
            packet = self._source.read_frame()
        except Exception as exc:
            if self._session_active:
                raise
            self._preview_enabled = False
            self._source.close()
            self.emit_status(StatusEventType.ERROR, payload={
                "error": f"Camera preview failed: {exc}", "preview_enabled": False,
            })
            return None
        if packet is None:
            if self._session_active:
                self._capture_errors += 1
                time.sleep(0.002)
            else:
                self._preview_read_failures += 1
                if self._preview_read_failures >= 10:
                    self._preview_enabled = False
                    self._source.close()
                    self.emit_status(StatusEventType.ERROR, payload={
                        "error": "Camera stopped providing preview frames; retry preview",
                        "preview_enabled": False,
                    })
                time.sleep(0.02)
            return None
        self._preview_read_failures = 0

        if not self._session_active:
            self._idle_preview_frames += 1
            self._publish_preview(packet)
            return packet

        self._captured_frames += 1
        now_s = packet.timestamp_s
        self._capture_timestamps_s.append(now_s)
        while (
            len(self._capture_timestamps_s) > 2
            and (now_s - self._capture_timestamps_s[0]) > 2.0
        ):
            self._capture_timestamps_s.popleft()
        if len(self._capture_timestamps_s) >= 2:
            span = self._capture_timestamps_s[-1] - self._capture_timestamps_s[0]
            if span > 1e-6:
                self._capture_fps = (len(self._capture_timestamps_s) - 1) / span

        self._publish_preview(packet)

        if self._video_recorder is not None and self._video_recorder.is_recording:
            self._video_recorder.submit_frame(packet)

        cfg = self._config.vision
        self._runner.inference_max_width = cfg.inference_max_width
        self._runner.inference_max_height = cfg.inference_max_height
        if not self._session_stopping:
            if self._async_inference:
                self._runner.submit_frame(packet)
            else:
                self._runner.infer_frame(self._sync_inference_transform.convert(
                    packet, cfg.inference_max_width, cfg.inference_max_height,
                ))

        return packet

    def _publish_preview(self, packet: VisionFramePacket) -> None:
        if self._shm_writer is not None and not self._shm_writer.is_closed:
            if not self._session_active:
                now = host_monotonic_ns()
                period = 1_000_000_000 // self._config.vision.idle_preview_fps
                if now - self._last_idle_preview_ns < period:
                    return
                self._last_idle_preview_ns = now
            preview = self._preview_transform.convert(
                packet, self._shm_writer.width, self._shm_writer.height,
            )
            self._shm_writer.publish_frame(
                preview.pixels,
                seq_num=packet.seq_num,
                timestamp_mono_ns=packet.t_host_mono_ns,
            )
            if self._session_active:
                self._preview_published_frames += 1
            if self._preview_ready_event is not None:
                self._preview_ready_event.set()

    def _prepare_camera(self, payload: dict[str, Any]) -> None:
        if self._session_active:
            raise RuntimeError("Stop collection before changing the camera")
        raw = self._config.to_dict()
        raw["vision"] = payload["vision_config"]
        config = AppConfig.from_dict(raw)
        if self._async_inference and not self._runner.wait_until_idle(timeout_s=2.0):
            raise RuntimeError("Previous vision inference is still running")
        self._configure_session(config)
        profile = (self._source.negotiated_profile if self._source.is_streaming
                   else self._source.start_session())
        self._ensure_shm_writer(profile)
        self._preview_enabled = True
        self._last_idle_preview_ns = 0
        self._preview_read_failures = 0
        # Success means a usable frame exists, not merely that the OS handle opened.
        packet = self._source.read_frame()
        if packet is None:
            raise RuntimeError("Camera opened but did not provide a preview frame")
        self._idle_preview_frames += 1
        self._publish_preview(packet)

    def handle_command(self, cmd: ControlCommand) -> bool:
        """Process a single ControlCommand. Returns False when SHUTDOWN is processed."""
        if cmd.command_type == ControlCommandType.PING:
            self.emit_status(
                StatusEventType.PONG,
                correlation_id=cmd.command_id,
                payload={
                    "echo": cmd.payload,
                    "camera_id": self._source.camera_id,
                    "source_kind": self._source.source_kind,
                    "is_open": self._source.is_open,
                    "is_streaming": self._source.is_streaming,
                    "shm_preview_name": (
                        self.shm_preview_name if self._enable_shm_preview else None
                    ),
                },
            )
            return True

        if cmd.command_type == ControlCommandType.PREPARE_CAMERA:
            if self._session_active or self._session_stopping:
                self.emit_status(StatusEventType.ERROR, correlation_id=cmd.command_id,
                                 payload={"error": "Stop collection before changing the camera"})
                return True
            try:
                self._prepare_camera(cmd.payload)
                self.emit_status(StatusEventType.CAMERA_PREPARED,
                                 correlation_id=cmd.command_id,
                                 payload=self.build_telemetry_payload())
            except Exception as exc:
                self._preview_enabled = False
                self._source.close()
                self.emit_status(StatusEventType.ERROR, correlation_id=cmd.command_id,
                                 payload={"error": f"Camera preview failed: {exc}",
                                          "preview_enabled": False})
            return True

        if cmd.command_type == ControlCommandType.START_SESSION:
            if (self._session_active or self._session_stopping
                    or self._stopping_recorder is not None
                    or (self._stop_thread is not None and self._stop_thread.is_alive())):
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=cmd.command_id,
                    payload={"error": "A vision session is already active"},
                )
                return True
            try:
                start_ns = self._prepare_session(cmd.payload)
                profile = self._source.start_session()
                self._ensure_shm_writer(profile)
                self._session_id = str(cmd.payload.get("session_id", "default"))
                if self._collection_mode == "discrete" and bool(
                    cmd.payload.get("auto_start_discrete", True)
                ):
                    if "start_host_mono_ns" not in cmd.payload:
                        start_ns = host_monotonic_ns()
                        if self._stream_backfill:
                            self._time_aligner.set_session_start_host_mono_ns(start_ns)
                    self._discrete_state_machine.start(start_ns)
                self._start_video_recorder_if_enabled(
                    profile,
                    session_id=self._session_id,
                    cmd_payload=cmd.payload,
                )
                if self._async_inference:
                    self._runner.start()
                self._session_active = True
                self.emit_status(
                    StatusEventType.SESSION_STARTED,
                    correlation_id=cmd.command_id,
                    payload=self.build_telemetry_payload(),
                )
            except Exception as exc:
                self._session_active = False
                if self._source.is_streaming:
                    self._source.stop_session()
                if self._discrete_state_machine.is_active:
                    self._discrete_state_machine.reset_to_idle(host_monotonic_ns())
                if self._video_recorder is not None:
                    try:
                        self._video_recorder.close()
                    except Exception:
                        pass
                    self._video_recorder = None
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=cmd.command_id,
                    payload={"error": f"Failed to start P3 vision session: {exc}"},
                )
            return True

        if cmd.command_type == ControlCommandType.STOP_SESSION:
            self._begin_stop(cmd)
            return True

        if cmd.command_type == ControlCommandType.UPDATE_CONFIG:
            try:
                if self._session_stopping and any(
                    key in cmd.payload for key in (
                        "config", "vision_config", "discrete_config", "motion_settings",
                    )
                ):
                    raise ValueError("Configuration cannot change while session data is draining")
                if "motion_settings" in cmd.payload:
                    self._update_motion_settings(cmd.payload)
                elif "config" in cmd.payload:
                    new_cfg = AppConfig.from_dict(cmd.payload["config"])
                    self._config = new_cfg
                    if (not new_cfg.vision.record_raw_video
                            or new_cfg.collection_mode == "emg_only"):
                        self.release_video_frame_pool()
                elif "vision_config" in cmd.payload:
                    raw_vis = cmd.payload["vision_config"]
                    vis_cfg = (
                        raw_vis if isinstance(raw_vis, VisionConfig) else VisionConfig(**raw_vis)
                    )
                    vis_cfg.validate()
                    self._config.vision = vis_cfg
                    if not vis_cfg.record_raw_video:
                        self.release_video_frame_pool()
                elif "discrete_config" in cmd.payload:
                    raw_disc = cmd.payload["discrete_config"]
                    disc_cfg = (
                        raw_disc
                        if isinstance(raw_disc, DiscreteCollectionConfig)
                        else DiscreteCollectionConfig(**raw_disc)
                    )
                    disc_cfg.validate()
                    self._config.discrete = disc_cfg
                    self._discrete_state_machine.set_sub_mode(disc_cfg.sub_mode)
                if "emg_anchor" in cmd.payload:
                    anchor = cmd.payload["emg_anchor"]
                    self._time_aligner.record_anchor(
                        int(anchor["t_host_mono_ns"]),
                        float(anchor["emg_timestamp_s"]),
                    )
                self.emit_status(
                    StatusEventType.CONFIG_UPDATED,
                    correlation_id=cmd.command_id,
                    payload=self.build_telemetry_payload(),
                )
            except (ConfigValidationError, ValueError, TypeError, KeyError) as exc:
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=cmd.command_id,
                    payload={"error": str(exc)},
                )
            return True

        if cmd.command_type == ControlCommandType.SHUTDOWN:
            if self._session_active or self._session_stopping:
                self._shutdown_after_stop = True
                self._stop_shutdown_id = cmd.command_id
                self._stop_cancel.set()
                if self._backfill_pool is not None:
                    self._backfill_pool.cancel()
                if self._session_active:
                    self._begin_stop(ControlCommand(
                        ControlCommandType.STOP_SESSION, ProcessRole.P3_VISION,
                        f"{cmd.command_id}:session-stop", {"session_id": self._session_id},
                    ))
                return True
            self.close_resources()
            self.emit_status(
                StatusEventType.SHUTTING_DOWN,
                correlation_id=cmd.command_id,
                payload=self.build_telemetry_payload(),
            )
            return False

        return True

    def process_pending_commands(self, wait_timeout_s: float = 0.0) -> bool:
        """Drain and handle pending control commands. Returns False if SHUTDOWN received."""
        first = True
        while True:
            try:
                if first and wait_timeout_s > 0.0:
                    cmd = self._cmd_queue.get(timeout=wait_timeout_s)
                else:
                    cmd = self._cmd_queue.get_nowait()
                first = False
            except queue.Empty:
                break

            if isinstance(cmd, ControlCommand):
                keep_running = self.handle_command(cmd)
                if not keep_running:
                    return False
        return True

    def maybe_emit_heartbeat(self, now_mono: float | None = None) -> bool:
        """Emit periodic HEARTBEAT status event if heartbeat_interval_sec has elapsed."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        if (now - self._last_heartbeat_mono) >= self._heartbeat_interval_sec:
            self.emit_status(
                StatusEventType.HEARTBEAT,
                payload=self.build_telemetry_payload(),
            )
            self._last_heartbeat_mono = now
            return True
        return False

    def close_resources(self) -> None:
        """Release resources only after every owner has confirmed it stopped."""
        if self._closed:
            return
        self._preview_enabled = False
        self._stop_cancel.set()
        if self._backfill_pool is not None:
            self._backfill_pool.cancel()
        if self._stop_thread is not None:
            self._stop_thread.join(timeout=3.0)
            if self._stop_thread.is_alive():
                raise TimeoutError("Session stop coordinator still owns recording resources")
            self._stop_thread = None
        if self._stopping_recorder is not None:
            self._last_recording_summary = self._stopping_recorder.stop_and_finalize(timeout_s=1.0)
            self._stopping_recorder = None
        if self._video_recorder is not None:
            self._last_recording_summary = self._video_recorder.stop_and_finalize(timeout_s=1.0)
            self._video_recorder = None
        self.release_video_frame_pool()
        if self._source.is_streaming:
            self._source.stop_session()
        # Drain async inference first, then release fast OS handles (camera + preview SHM)
        # before slow native MediaPipe/LiteRT teardown so an interrupted shutdown never leaks them.
        try:
            self._runner.stop()
        finally:
            try:
                self._source.close()
            finally:
                if self._shm_writer is not None:
                    shm_writer = self._shm_writer
                    self._shm_writer = None
                    shm_writer.close(unlink=True)
        if self._backfill_pool is not None:
            self._backfill_pool.close()
            self._backfill_pool = None
        self._runner.close()
        if (self._offline_backfill_backend is not None
                and self._offline_backfill_backend is not self._runner.backend):
            self._offline_backfill_backend.close()
            self._offline_backfill_backend = None
        self._closed = True

    def run_forever(self) -> None:
        """Execute the main P3 vision worker event loop until SHUTDOWN command."""
        logger = configure_process_logging(process_role=self._role.value)
        try:
            with self._bundle.timer:
                logger.info(
                    "P3 Vision worker started on platform=%s source_kind=%s camera_id=%s",
                    self._bundle.platform.value,
                    self._source.source_kind,
                    self._source.camera_id,
                )
                self.emit_status(
                    StatusEventType.READY,
                    payload={**self.build_telemetry_payload(),
                             "model_initialization": self._model_initialization},
                )
                self._last_heartbeat_mono = time.monotonic()

                while True:
                    if self._shutdown_after_stop and not self._session_stopping:
                        self.close_resources()
                        self.emit_status(
                            StatusEventType.SHUTTING_DOWN,
                            correlation_id=self._stop_shutdown_id,
                            payload=self.build_telemetry_payload(**(self._last_stop_outcome or {})),
                        )
                        break
                    self.maybe_emit_heartbeat()

                    if (self._session_active or self._preview_enabled) and (
                        self._source.is_streaming
                    ):
                        if not self.process_pending_commands(wait_timeout_s=0.0):
                            logger.info(
                                "P3 Vision worker shutting down cleanly from active session"
                            )
                            break
                        if (self._session_active or self._preview_enabled) and (
                            self._source.is_streaming
                        ):
                            self.capture_and_dispatch_once()
                    else:
                        if not self.process_pending_commands(
                            wait_timeout_s=self._idle_cmd_timeout_sec
                        ):
                            logger.info("P3 Vision worker shutting down cleanly from idle state")
                            break
        finally:
            self.close_resources()


def run_p3_vision_worker(
    cmd_queue: Any,
    status_queue: Any,
    config_dict: dict[str, Any],
    heartbeat_interval_sec: float = 0.5,
    vision_data_queue: Any | None = None,
    vision_gui_queue: Any | None = None,
    preview_ready_event: Any | None = None,
) -> None:
    """Top-level picklable entrypoint for the spawned P3-VISION worker process."""
    config = AppConfig.from_dict(config_dict)
    runtime = P3VisionRuntime(
        config=config,
        cmd_queue=cmd_queue,
        status_queue=status_queue,
        vision_data_queue=vision_data_queue,
        vision_gui_queue=vision_gui_queue,
        preview_ready_event=preview_ready_event,
        heartbeat_interval_sec=heartbeat_interval_sec,
    )
    runtime.run_forever()


__all__ = [
    "P3VisionRuntime",
    "build_detector_backend_from_config",
    "run_p3_vision_worker",
]
