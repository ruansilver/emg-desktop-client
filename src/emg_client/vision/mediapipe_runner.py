"""Decoupled MediaPipe HandLandmarker runner with model_asset_buffer and latest-frame gating."""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emg_client.platform_adapters.base import AcceleratorDecision, ComputeAcceleratorPolicy
from emg_client.platform_adapters.registry import get_platform_bundle
from emg_client.vision.augmentation_hook import (
    DataAugmentationHook,
    NoOpAugmentationHook,
    apply_continuous_hook_if_enabled,
)
from emg_client.vision.capture import RgbFrameTransform
from emg_client.vision.contracts import (
    HAND_LANDMARK_COUNT,
    HandLandmarkFrame,
    VisionFramePacket,
)
from emg_client.vision.quality import CaptureQuality

EXPECTED_HAND_LANDMARKER_SHA256 = (
    "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
)

_FALLBACK_REFERENCE_MODEL_PATH = Path(
    "/mnt/ext_drive/workspace/Your WorkSpace/wristbandDataSys/"
    "androidDev/EMGCollector/app/src/main/assets/hand_landmarker.task"
)


def resolve_hand_landmarker_model_path(explicit_path: str | Path | None = None) -> Path:
    """Locate hand_landmarker.task across config, env var, repo assets, or reference repo."""
    candidates: list[Path] = []
    if explicit_path is not None and str(explicit_path).strip():
        candidates.append(Path(explicit_path))

    env_path = os.environ.get("EMG_HAND_LANDMARKER_MODEL_PATH")
    if env_path and env_path.strip():
        candidates.append(Path(env_path))

    bundled_root = getattr(sys, "_MEIPASS", None)
    if bundled_root is not None:
        candidates.append(Path(bundled_root) / "assets" / "hand_landmarker.task")

    # Relative to <C>/src/emg_client/vision/mediapipe_runner.py
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    candidates.append(repo_root / "assets" / "hand_landmarker.task")

    # Relative to workspace root wristbandDataSys/
    if len(here.parents) >= 6:
        ws_sys_root = here.parents[5]
        candidates.append(
            ws_sys_root
            / "androidDev"
            / "EMGCollector"
            / "app"
            / "src"
            / "main"
            / "assets"
            / "hand_landmarker.task"
        )

    candidates.append(_FALLBACK_REFERENCE_MODEL_PATH)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Unable to locate hand_landmarker.task; searched: {searched}")


def load_hand_landmarker_model_bytes(
    model_path: str | Path | None = None,
    *,
    verify_sha256: bool = False,
) -> bytes:
    """Read hand_landmarker.task as raw bytes for BaseOptions(model_asset_buffer=...) loading.

    Loading via model_asset_buffer avoids MediaPipe C++ file I/O issues on Windows
    paths containing spaces or non-ASCII characters (REQ-004).
    """
    resolved = resolve_hand_landmarker_model_path(model_path)
    data = resolved.read_bytes()
    if not data:
        raise ValueError(f"Model asset file is empty: {resolved}")
    if verify_sha256:
        digest = hashlib.sha256(data).hexdigest()
        if digest != EXPECTED_HAND_LANDMARKER_SHA256:
            raise ValueError(
                f"hand_landmarker.task SHA-256 mismatch: expected "
                f"{EXPECTED_HAND_LANDMARKER_SHA256}, got {digest}"
            )
    return data


@dataclass(slots=True)
class RawHandDetection:
    """Backend-neutral single-frame hand landmark detection output."""

    hand_detected: bool
    world_landmarks_m: np.ndarray | None
    norm_landmarks_xy: np.ndarray | None
    handedness: str | None
    handedness_score: float | None


class LandmarkDetectorBackend(ABC):
    """Abstract detector backend supporting real MediaPipe Tasks and deterministic simulation."""

    @property
    @abstractmethod
    def active_delegate(self) -> str:
        """Return active delegate name ('cpu', 'gpu', or 'simulated')."""

    @property
    @abstractmethod
    def accelerator_decision(self) -> AcceleratorDecision:
        """Return resolved accelerator decision and fallback metadata."""

    @abstractmethod
    def detect(self, frame: VisionFramePacket, timestamp_ms: int) -> RawHandDetection:
        """Run single-frame hand landmark inference."""

    def reset_temporal_state(self) -> None:
        """Reset any per-session temporal tracking state before offline video backfill."""
        return None

    @abstractmethod
    def close(self) -> None:
        """Release underlying native detector resources."""


class MediaPipeTasksBackend(LandmarkDetectorBackend):
    """Real MediaPipe HandLandmarker backend initialized from model_asset_buffer bytes."""

    def __init__(
        self,
        *,
        model_asset_buffer: bytes | None = None,
        model_asset_path: str | Path | None = None,
        verify_model_sha256: bool = False,
        accelerator_preference: str = "auto",
        mediapipe_workers: int = 2,
        accelerator_policy: ComputeAcceleratorPolicy | None = None,
        simulate_gpu_available: bool | None = None,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._model_bytes = (
            model_asset_buffer
            if model_asset_buffer is not None
            else load_hand_landmarker_model_bytes(
                model_asset_path,
                verify_sha256=verify_model_sha256,
            )
        )
        policy = accelerator_policy or get_platform_bundle().accelerator
        self._decision = policy.resolve(
            preference=accelerator_preference,
            requested_workers=mediapipe_workers,
            simulate_gpu_available=simulate_gpu_available,
        )
        self._num_hands = int(num_hands)
        self._min_detection_confidence = float(min_detection_confidence)
        self._min_presence_confidence = float(min_presence_confidence)
        self._min_tracking_confidence = float(min_tracking_confidence)

        self._lock = threading.Lock()
        self._last_timestamp_ms = 0
        self._landmarker = self._create_landmarker_with_fallback()

    def _build_landmarker(self, delegate_name: str) -> object:
        import mediapipe as mp

        base_options_cls = mp.tasks.BaseOptions
        hand_landmarker_cls = mp.tasks.vision.HandLandmarker
        options_cls = mp.tasks.vision.HandLandmarkerOptions
        running_mode_cls = mp.tasks.vision.RunningMode

        mp_delegate = (
            base_options_cls.Delegate.GPU
            if delegate_name == "gpu"
            else base_options_cls.Delegate.CPU
        )
        base_opts = base_options_cls(
            model_asset_buffer=self._model_bytes,
            delegate=mp_delegate,
        )
        opts = options_cls(
            base_options=base_opts,
            running_mode=running_mode_cls.VIDEO,
            num_hands=self._num_hands,
            min_hand_detection_confidence=self._min_detection_confidence,
            min_hand_presence_confidence=self._min_presence_confidence,
            min_tracking_confidence=self._min_tracking_confidence,
        )
        return hand_landmarker_cls.create_from_options(opts)

    def _create_landmarker_with_fallback(self) -> object:
        target_delegate = self._decision.selected_delegate
        if target_delegate == "gpu":
            try:
                return self._build_landmarker("gpu")
            except Exception as exc:
                self._decision = AcceleratorDecision(
                    requested_preference=self._decision.requested_preference,
                    selected_delegate="cpu",
                    gpu_available=False,
                    recommended_cpu_workers=self._decision.recommended_cpu_workers,
                    fallback_reason=f"GPU delegate initialization failed ({exc}); fell back to CPU",
                )
        return self._build_landmarker("cpu")

    @property
    def active_delegate(self) -> str:
        return self._decision.selected_delegate

    @property
    def accelerator_decision(self) -> AcceleratorDecision:
        return self._decision

    @property
    def model_size_bytes(self) -> int:
        return len(self._model_bytes)

    def detect(self, frame: VisionFramePacket, timestamp_ms: int) -> RawHandDetection:
        import mediapipe as mp

        with self._lock:
            if self._landmarker is None:
                raise RuntimeError("MediaPipeTasksBackend is closed")

            # Guarantee strictly increasing timestamp_ms for RunningMode.VIDEO
            safe_ts_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
            self._last_timestamp_ms = safe_ts_ms

            rgb = frame.pixels
            if frame.pixel_format == "BGR":
                import cv2

                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            elif frame.pixel_format != "RGB":
                raise ValueError(f"Unsupported inference pixel format: {frame.pixel_format}")
            if not rgb.flags["C_CONTIGUOUS"] or rgb.dtype != np.uint8:
                rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect_for_video(mp_image, safe_ts_ms)

        if (
            not result.hand_landmarks
            or not result.hand_world_landmarks
            or len(result.hand_world_landmarks[0]) < HAND_LANDMARK_COUNT
            or len(result.hand_landmarks[0]) < HAND_LANDMARK_COUNT
        ):
            return RawHandDetection(
                hand_detected=False,
                world_landmarks_m=None,
                norm_landmarks_xy=None,
                handedness=None,
                handedness_score=None,
            )

        world_list = result.hand_world_landmarks[0][:HAND_LANDMARK_COUNT]
        norm_list = result.hand_landmarks[0][:HAND_LANDMARK_COUNT]

        world_arr = np.array(
            [[float(lm.x), float(lm.y), float(lm.z)] for lm in world_list],
            dtype=np.float64,
        )
        norm_arr = np.array(
            [[float(lm.x), float(lm.y)] for lm in norm_list],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(world_arr)) or not np.any(world_arr != 0.0):
            return RawHandDetection(
                hand_detected=False,
                world_landmarks_m=None,
                norm_landmarks_xy=None,
                handedness=None,
                handedness_score=None,
            )

        handedness_name: str | None = None
        handedness_score: float | None = None
        if result.handedness and result.handedness[0]:
            cat = result.handedness[0][0]
            raw_name = getattr(cat, "category_name", None) or getattr(cat, "display_name", None)
            if raw_name:
                handedness_name = str(raw_name).strip().lower()
            raw_score = getattr(cat, "score", None)
            if raw_score is not None:
                handedness_score = float(raw_score)

        return RawHandDetection(
            hand_detected=True,
            world_landmarks_m=world_arr,
            norm_landmarks_xy=norm_arr,
            handedness=handedness_name,
            handedness_score=handedness_score,
        )

    def reset_temporal_state(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                except Exception:
                    pass
            self._last_timestamp_ms = 0
            self._landmarker = self._create_landmarker_with_fallback()

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                except Exception:
                    pass
                self._landmarker = None


class SimulatedDetectorBackend(LandmarkDetectorBackend):
    """Deterministic landmark backend for 120Hz stress tests and no-hand latency spikes."""

    def __init__(
        self,
        *,
        tracked_delay_ms: float = 0.0,
        no_hand_spike_delay_ms: float = 0.0,
        default_handedness: str = "right",
        default_handedness_score: float = 0.96,
        accelerator_preference: str = "cpu",
        mediapipe_workers: int = 2,
    ) -> None:
        self._tracked_delay_s = max(0.0, float(tracked_delay_ms) / 1000.0)
        self._no_hand_spike_delay_s = max(0.0, float(no_hand_spike_delay_ms) / 1000.0)
        self._default_handedness = default_handedness.strip().lower()
        self._default_handedness_score = float(default_handedness_score)
        self._decision = AcceleratorDecision(
            requested_preference=accelerator_preference,
            selected_delegate="cpu",
            gpu_available=False,
            recommended_cpu_workers=mediapipe_workers,
            fallback_reason=None,
        )
        # Pre-compute canonical 21-point template in center of frame [0.25..0.75]
        base_norm = np.zeros((HAND_LANDMARK_COUNT, 2), dtype=np.float64)
        base_world = np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float64)
        for idx in range(HAND_LANDMARK_COUNT):
            finger = idx // 4
            joint = idx % 4
            nx = 0.35 + 0.06 * finger
            ny = 0.70 - 0.08 * joint
            base_norm[idx] = (nx, ny)
            base_world[idx] = ((nx - 0.5) * 0.20, (ny - 0.5) * 0.20, -0.01 * joint)
        self._base_norm = base_norm
        self._base_world = base_world

    @property
    def active_delegate(self) -> str:
        return self._decision.selected_delegate

    @property
    def accelerator_decision(self) -> AcceleratorDecision:
        return self._decision

    def detect(self, frame: VisionFramePacket, timestamp_ms: int) -> RawHandDetection:
        hand_present = frame.synthetic_hand_present is not False
        if not hand_present:
            if self._no_hand_spike_delay_s > 0.0:
                time.sleep(self._no_hand_spike_delay_s)
            return RawHandDetection(
                hand_detected=False,
                world_landmarks_m=None,
                norm_landmarks_xy=None,
                handedness=None,
                handedness_score=None,
            )

        if self._tracked_delay_s > 0.0:
            time.sleep(self._tracked_delay_s)

        phase = (frame.seq_num % 120) * (2.0 * np.pi / 120.0)
        dx_norm = 0.05 * float(np.sin(phase))
        dy_norm = 0.03 * float(np.cos(phase))

        norm_xy = self._base_norm.copy()
        norm_xy[:, 0] += dx_norm
        norm_xy[:, 1] += dy_norm

        world_m = self._base_world.copy()
        world_m[:, 0] += dx_norm * 0.20
        world_m[:, 1] += dy_norm * 0.20

        return RawHandDetection(
            hand_detected=True,
            world_landmarks_m=world_m,
            norm_landmarks_xy=norm_xy,
            handedness=self._default_handedness,
            handedness_score=self._default_handedness_score,
        )

    def close(self) -> None:
        pass


class MediaPipeHandRunner:
    """Decoupled hand landmark inference runner with in-flight latest-frame gating (REQ-004).

    Guarantees that capture and shared_memory preview threads never block on inference spikes
    (e.g. 82-134ms no-hand CPU latency). When the inference thread is busy, incoming frames
    atomically overwrite the single pending slot and increment `skipped_busy_frames`.
    """

    def __init__(
        self,
        backend: LandmarkDetectorBackend,
        *,
        augmentation_hook: DataAugmentationHook | None = None,
        on_result: Callable[[HandLandmarkFrame], None] | None = None,
    ) -> None:
        self._backend = backend
        self._augmentation_hook: DataAugmentationHook = (
            augmentation_hook if augmentation_hook is not None else NoOpAugmentationHook()
        )
        self._on_result = on_result

        self._gate_lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._backend_lock = threading.Lock()
        self._backend_owner: int | None = None
        self._accepting_frames = True
        self._closed = False
        self._pending_frame: VisionFramePacket | None = None
        self._active_frame: VisionFramePacket | None = None
        self._rgb_slots = [RgbFrameTransform(), RgbFrameTransform()]
        self.inference_max_width = 640
        self.inference_max_height = 640
        self._frame_ready_event = threading.Event()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._in_flight = False
        self._stop_requested = False
        self._worker_thread: threading.Thread | None = None

        self._stats_lock = threading.Lock()
        self._submitted_frames = 0
        self._inferred_frames = 0
        self._tracked_hand_frames = 0
        self._no_hand_frames = 0
        self._skipped_busy_frames = 0
        self._inference_errors = 0
        self._last_latency_ms = 0.0
        self._max_latency_ms = 0.0
        self._latency_window: deque[float] = deque(maxlen=512)
        self._infer_timestamps_s: deque[float] = deque(maxlen=128)
        self._inference_fps = 0.0
        self._latest_quality = CaptureQuality.no_hand()

    @property
    def backend(self) -> LandmarkDetectorBackend:
        return self._backend

    @property
    def augmentation_hook(self) -> DataAugmentationHook:
        return self._augmentation_hook

    @property
    def submitted_frames(self) -> int:
        with self._stats_lock:
            return self._submitted_frames

    @property
    def inferred_frames(self) -> int:
        with self._stats_lock:
            return self._inferred_frames

    @property
    def tracked_hand_frames(self) -> int:
        with self._stats_lock:
            return self._tracked_hand_frames

    @property
    def hand_detected_frames(self) -> int:
        with self._stats_lock:
            return self._tracked_hand_frames

    @property
    def no_hand_frames(self) -> int:
        with self._stats_lock:
            return self._no_hand_frames

    @property
    def skipped_busy_frames(self) -> int:
        with self._stats_lock:
            return self._skipped_busy_frames

    @property
    def inference_errors(self) -> int:
        with self._stats_lock:
            return self._inference_errors

    @property
    def last_inference_latency_ms(self) -> float:
        with self._stats_lock:
            return self._last_latency_ms

    @property
    def max_inference_latency_ms(self) -> float:
        with self._stats_lock:
            return self._max_latency_ms

    @property
    def inference_fps(self) -> float:
        with self._stats_lock:
            return self._inference_fps

    @property
    def latest_quality(self) -> CaptureQuality:
        with self._stats_lock:
            return self._latest_quality

    def latency_percentiles_ms(self) -> tuple[float, float]:
        """Return (p50_ms, p95_ms) over the recent inference latency window."""
        with self._stats_lock:
            if not self._latency_window:
                return 0.0, 0.0
            arr = np.array(self._latency_window, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        return p50, p95

    def start(self) -> None:
        """Start the background decoupled inference worker thread."""
        with self._lifecycle_lock, self._gate_lock:
            if self._closed:
                raise RuntimeError("Inference runner is closed")
            if self._worker_thread is not None and self._worker_thread.is_alive():
                if not self._accepting_frames:
                    raise RuntimeError("Previous inference worker is still stopping")
                return
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=0)
            self._stop_requested = False
            self._accepting_frames = True
            thread = threading.Thread(
                target=self._inference_worker_loop,
                name="P3-MediaPipeInferenceWorker",
                daemon=True,
            )
            self._worker_thread = thread
            thread.start()

    def submit_frame(self, frame: VisionFramePacket) -> bool:
        """Non-blocking latest-frame submission from the capture thread.

        Returns True if the slot was previously empty, or False if an unconsumed
        pending frame was overwritten while the inference thread was busy.
        """
        overwrote_pending = False
        with self._gate_lock:
            if self._closed or not self._accepting_frames:
                raise RuntimeError("Inference runner is stopping or closed")
            if self._pending_frame is not None:
                overwrote_pending = True
            # The worker exclusively holds one RGB slot; the other can replace
            # pending frames indefinitely without touching in-flight pixels.
            transform = next(
                slot for slot in self._rgb_slots
                if self._active_frame is None or slot._rgb is not self._active_frame.pixels
            )
            self._pending_frame = transform.convert(
                frame, self.inference_max_width, self.inference_max_height,
            )
            self._idle_event.clear()
            self._frame_ready_event.set()

        with self._stats_lock:
            if overwrote_pending:
                # Pending frame was dropped before inference; net frames delivered to inference
                # stay equal to (received - skipped_busy_frames).
                self._skipped_busy_frames += 1
            else:
                self._submitted_frames += 1

        return not overwrote_pending

    def infer_frame(
        self,
        frame: VisionFramePacket,
        *,
        notify_listener: bool = True,
        video_timestamp_ms: int | None = None,
        _from_worker: bool = False,
    ) -> HandLandmarkFrame:
        """Synchronously infer a single VisionFramePacket and evaluate CaptureQuality."""
        with self._backend_lock:
            if self._closed:
                raise RuntimeError("Inference runner is closed")
            if not _from_worker:
                with self._stats_lock:
                    self._submitted_frames += 1
            self._backend_owner = threading.get_ident()
            try:
                return self._infer_frame(
                    frame, notify_listener=notify_listener, video_timestamp_ms=video_timestamp_ms,
                )
            finally:
                self._backend_owner = None

    def _infer_frame(
        self, frame: VisionFramePacket, *, notify_listener: bool,
        video_timestamp_ms: int | None,
    ) -> HandLandmarkFrame:
        t0 = time.perf_counter()
        # Offline workers retain their VIDEO graph across recordings. Its private
        # clock must advance independently of the original capture clock in output.
        timestamp_ms = max(1, int(
            frame.t_host_mono_ns // 1_000_000
            if video_timestamp_ms is None else video_timestamp_ms
        ))
        detection = self._backend.detect(frame, timestamp_ms)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        now_mono_s = time.monotonic()

        with self._stats_lock:
            self._inferred_frames += 1
            if detection.hand_detected:
                self._tracked_hand_frames += 1
            else:
                self._no_hand_frames += 1
            self._last_latency_ms = latency_ms
            if latency_ms > self._max_latency_ms:
                self._max_latency_ms = latency_ms
            self._latency_window.append(latency_ms)

            self._infer_timestamps_s.append(now_mono_s)
            while (
                len(self._infer_timestamps_s) > 2
                and (now_mono_s - self._infer_timestamps_s[0]) > 2.0
            ):
                self._infer_timestamps_s.popleft()
            if len(self._infer_timestamps_s) >= 2:
                span = self._infer_timestamps_s[-1] - self._infer_timestamps_s[0]
                if span > 1e-6:
                    self._inference_fps = (len(self._infer_timestamps_s) - 1) / span
            current_fps = self._inference_fps

        quality = CaptureQuality.evaluate(
            handedness=detection.handedness,
            handedness_score=detection.handedness_score,
            points_xy=detection.norm_landmarks_xy,
            fps=current_fps,
        )
        with self._stats_lock:
            self._latest_quality = quality

        landmark_frame = HandLandmarkFrame(
            camera_id=frame.camera_id,
            seq_num=frame.seq_num,
            t_host_mono_ns=frame.t_host_mono_ns,
            timestamp_s=frame.timestamp_s,
            hand_detected=detection.hand_detected,
            world_landmarks_m=detection.world_landmarks_m,
            norm_landmarks_xy=detection.norm_landmarks_xy,
            handedness=detection.handedness,
            handedness_score=detection.handedness_score,
            inference_latency_ms=latency_ms,
            quality=quality,
            augmented=False,
        )
        landmark_frame = apply_continuous_hook_if_enabled(landmark_frame, self._augmentation_hook)

        if notify_listener and self._on_result is not None:
            self._on_result(landmark_frame)

        return landmark_frame

    def _inference_worker_loop(self) -> None:
        while not self._stop_requested:
            self._frame_ready_event.wait(timeout=0.02)
            while True:
                with self._gate_lock:
                    frame = self._pending_frame
                    self._pending_frame = None
                    if frame is None:
                        self._frame_ready_event.clear()
                        self._in_flight = False
                        self._idle_event.set()
                        break
                    self._in_flight = True
                    self._active_frame = frame

                try:
                    self.infer_frame(frame, _from_worker=True)
                except Exception:
                    with self._stats_lock:
                        self._inference_errors += 1
                finally:
                    with self._gate_lock:
                        self._active_frame = None
                        if self._pending_frame is None:
                            self._in_flight = False
                            self._idle_event.set()

    def wait_until_idle(self, timeout_s: float = 2.0) -> bool:
        """Wait until any pending or in-flight frame finishes inference."""
        return self._idle_event.wait(timeout=timeout_s)

    def stop(self, timeout_s: float = 2.0) -> None:
        """Drain inference and retain thread ownership if bounded shutdown times out."""
        with self._lifecycle_lock:
            if self._backend_owner == threading.get_ident():
                raise RuntimeError("Inference callback cannot close its own backend")
            with self._gate_lock:
                self._accepting_frames = False
                thread = self._worker_thread
            if thread is None:
                return
            if not self.wait_until_idle(timeout_s=timeout_s):
                raise TimeoutError("Vision inference did not drain before shutdown")
            self._stop_requested = True
            self._frame_ready_event.set()
            if thread.is_alive():
                thread.join(timeout=timeout_s)
            if thread.is_alive():
                raise TimeoutError("Vision inference worker did not exit before shutdown")
            if self._worker_thread is thread:
                self._worker_thread = None

    def close(self) -> None:
        """Stop worker thread and release native detector backend."""
        with self._lifecycle_lock:
            if self._closed:
                return
            self.stop()
            if not self._backend_lock.acquire(timeout=2.0):
                raise TimeoutError("Synchronous inference still owns the detector backend")
            try:
                self._backend.close()
                self._closed = True
            finally:
                self._backend_lock.release()


__all__ = [
    "EXPECTED_HAND_LANDMARKER_SHA256",
    "LandmarkDetectorBackend",
    "MediaPipeHandRunner",
    "MediaPipeTasksBackend",
    "RawHandDetection",
    "SimulatedDetectorBackend",
    "load_hand_landmarker_model_bytes",
    "resolve_hand_landmarker_model_path",
]
