"""Vision domain package (30-120Hz capture, zero-lag SHM preview, MediaPipe, video & backfill).

Exports are resolved on first access so spawned roles only load their own dependencies.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "CallableAugmentationHook": ("emg_client.vision.augmentation_hook", "CallableAugmentationHook"),
    "CameraFrameSource": ("emg_client.vision.capture", "CameraFrameSource"),
    "CameraNegotiatedProfile": ("emg_client.vision.contracts", "CameraNegotiatedProfile"),
    "CaptureQuality": ("emg_client.vision.quality", "CaptureQuality"),
    "CaptureQualityState": ("emg_client.vision.quality", "CaptureQualityState"),
    "ClockProbeRecord": ("emg_client.vision.time_alignment", "ClockProbeRecord"),
    "DEFAULT_CODEC_CANDIDATES": ("emg_client.vision.video_recorder", "DEFAULT_CODEC_CANDIDATES"),
    "DEFAULT_EMA_ALPHA_AT_REF_FPS": (
        "emg_client.vision.motion_detector",
        "DEFAULT_EMA_ALPHA_AT_REF_FPS",
    ),
    "DEFAULT_EMA_TAU_S": ("emg_client.vision.motion_detector", "DEFAULT_EMA_TAU_S"),
    "DEFAULT_EVENT_KIND": ("emg_client.vision.discrete_gesture", "DEFAULT_EVENT_KIND"),
    "DEFAULT_REFERENCE_FPS": ("emg_client.vision.motion_detector", "DEFAULT_REFERENCE_FPS"),
    "DEFAULT_SHM_PREVIEW_NAME": ("emg_client.vision.shm_preview", "DEFAULT_SHM_PREVIEW_NAME"),
    "DataAugmentationHook": ("emg_client.vision.augmentation_hook", "DataAugmentationHook"),
    "DiscreteDetectionStatus": ("emg_client.vision.discrete_gesture", "DiscreteDetectionStatus"),
    "DiscreteGestureEvent": ("emg_client.vision.discrete_gesture", "DiscreteGestureEvent"),
    "DiscreteGestureStateMachine": (
        "emg_client.vision.gesture_state_machine",
        "DiscreteGestureStateMachine",
    ),
    "DiscretePhase": ("emg_client.vision.gesture_state_machine", "DiscretePhase"),
    "DiscreteTrialItem": ("emg_client.vision.discrete_gesture", "DiscreteTrialItem"),
    "DiscreteTrialPlan": ("emg_client.vision.discrete_gesture", "DiscreteTrialPlan"),
    "DiscreteUiSnapshot": ("emg_client.vision.gesture_state_machine", "DiscreteUiSnapshot"),
    "DtNormalizedMotionDetector": (
        "emg_client.vision.motion_detector",
        "DtNormalizedMotionDetector",
    ),
    "EDGE_MARGIN": ("emg_client.vision.quality", "EDGE_MARGIN"),
    "EVENT_COLUMNS": ("emg_client.vision.discrete_gesture", "EVENT_COLUMNS"),
    "EVENT_CSV_COLUMNS": ("emg_client.vision.discrete_gesture", "EVENT_CSV_COLUMNS"),
    "EXPECTED_HAND_LANDMARKER_SHA256": (
        "emg_client.vision.mediapipe_runner",
        "EXPECTED_HAND_LANDMARKER_SHA256",
    ),
    "EmgTimeAnchor": ("emg_client.vision.time_alignment", "EmgTimeAnchor"),
    "EmgTimeAnchorBuffer": ("emg_client.vision.time_alignment", "EmgTimeAnchorBuffer"),
    "FINGER_GROUPS": ("emg_client.vision.quality", "FINGER_GROUPS"),
    "FRAME_INDEX_CSV_COLUMNS": ("emg_client.vision.video_recorder", "FRAME_INDEX_CSV_COLUMNS"),
    "FrameTimestampRecord": ("emg_client.vision.video_recorder", "FrameTimestampRecord"),
    "GestureLabelCatalog": ("emg_client.vision.discrete_gesture", "GestureLabelCatalog"),
    "HAND_LANDMARK_COUNT": ("emg_client.vision.contracts", "HAND_LANDMARK_COUNT"),
    "HAND_LANDMARK_CSV_COLUMNS": ("emg_client.vision.contracts", "HAND_LANDMARK_CSV_COLUMNS"),
    "HandLandmarkFrame": ("emg_client.vision.contracts", "HandLandmarkFrame"),
    "JointAlignmentFit": ("emg_client.vision.time_alignment", "JointAlignmentFit"),
    "LOW_FPS_THRESHOLD": ("emg_client.vision.quality", "LOW_FPS_THRESHOLD"),
    "LandmarkDetectorBackend": ("emg_client.vision.mediapipe_runner", "LandmarkDetectorBackend"),
    "MAX_VALID_SLOPE_S_PER_NS": ("emg_client.vision.time_alignment", "MAX_VALID_SLOPE_S_PER_NS"),
    "MIDDLE_MCP_INDEX": ("emg_client.vision.motion_detector", "MIDDLE_MCP_INDEX"),
    "MIN_VALID_SLOPE_S_PER_NS": ("emg_client.vision.time_alignment", "MIN_VALID_SLOPE_S_PER_NS"),
    "MediaPipeHandRunner": ("emg_client.vision.mediapipe_runner", "MediaPipeHandRunner"),
    "MediaPipeTasksBackend": ("emg_client.vision.mediapipe_runner", "MediaPipeTasksBackend"),
    "MotionSampleResult": ("emg_client.vision.motion_detector", "MotionSampleResult"),
    "MotionState": ("emg_client.vision.motion_detector", "MotionState"),
    "MotionWindowResult": ("emg_client.vision.motion_detector", "MotionWindowResult"),
    "NOMINAL_NS_TO_S_SLOPE": ("emg_client.vision.time_alignment", "NOMINAL_NS_TO_S_SLOPE"),
    "NoOpAugmentationHook": ("emg_client.vision.augmentation_hook", "NoOpAugmentationHook"),
    "OfflineBackfillSummary": ("emg_client.vision.contracts", "OfflineBackfillSummary"),
    "OfflineLandmarkBackfiller": (
        "emg_client.vision.offline_backfill",
        "OfflineLandmarkBackfiller",
    ),
    "OpenCvCameraSource": ("emg_client.vision.capture", "OpenCvCameraSource"),
    "RAW_FALLBACK_HEADER_STRUCT": (
        "emg_client.vision.video_recorder",
        "RAW_FALLBACK_HEADER_STRUCT",
    ),
    "RAW_FALLBACK_MAGIC": ("emg_client.vision.video_recorder", "RAW_FALLBACK_MAGIC"),
    "RawHandDetection": ("emg_client.vision.mediapipe_runner", "RawHandDetection"),
    "SUPPORTED_ASSET_EXTENSIONS": (
        "emg_client.vision.discrete_gesture",
        "SUPPORTED_ASSET_EXTENSIONS",
    ),
    "SharedMemoryPreviewReader": ("emg_client.vision.shm_preview", "SharedMemoryPreviewReader"),
    "SharedMemoryPreviewWriter": ("emg_client.vision.shm_preview", "SharedMemoryPreviewWriter"),
    "SimulatedDetectorBackend": ("emg_client.vision.mediapipe_runner", "SimulatedDetectorBackend"),
    "SingleSegmentTimeAligner": ("emg_client.vision.time_alignment", "SingleSegmentTimeAligner"),
    "StreamingVideoRecorder": ("emg_client.vision.video_recorder", "StreamingVideoRecorder"),
    "SyntheticCameraSource": ("emg_client.vision.capture", "SyntheticCameraSource"),
    "THUMB_TIP_INDEX": ("emg_client.vision.motion_detector", "THUMB_TIP_INDEX"),
    "TOTAL_LANDMARKS": ("emg_client.vision.quality", "TOTAL_LANDMARKS"),
    "VALID_TRIAL_STRATEGIES": ("emg_client.vision.discrete_gesture", "VALID_TRIAL_STRATEGIES"),
    "VideoFramePool": ("emg_client.vision.video_recorder", "VideoFramePool"),
    "VideoRecordingSummary": ("emg_client.vision.contracts", "VideoRecordingSummary"),
    "VisionFramePacket": ("emg_client.vision.contracts", "VisionFramePacket"),
    "VisionStreamDiagnostics": ("emg_client.vision.contracts", "VisionStreamDiagnostics"),
    "WEAK_SCORE_THRESHOLD": ("emg_client.vision.quality", "WEAK_SCORE_THRESHOLD"),
    "WRIST_INDEX": ("emg_client.vision.motion_detector", "WRIST_INDEX"),
    "apply_continuous_hook_if_enabled": (
        "emg_client.vision.augmentation_hook",
        "apply_continuous_hook_if_enabled",
    ),
    "apply_discrete_event_hook": (
        "emg_client.vision.discrete_gesture",
        "apply_discrete_event_hook",
    ),
    "apply_discrete_hook_if_enabled": (
        "emg_client.vision.augmentation_hook",
        "apply_discrete_hook_if_enabled",
    ),
    "build_camera_source_from_config": (
        "emg_client.vision.capture",
        "build_camera_source_from_config",
    ),
    "decode_fourcc": ("emg_client.vision.capture", "decode_fourcc"),
    "fit_single_segment_joint_alignment": (
        "emg_client.vision.time_alignment",
        "fit_single_segment_joint_alignment",
    ),
    "is_edge_point": ("emg_client.vision.quality", "is_edge_point"),
    "iter_frame_timestamp_records": (
        "emg_client.vision.video_recorder",
        "iter_frame_timestamp_records",
    ),
    "iter_recorded_video_frames": (
        "emg_client.vision.offline_backfill",
        "iter_recorded_video_frames",
    ),
    "load_frame_timestamp_records": (
        "emg_client.vision.video_recorder",
        "load_frame_timestamp_records",
    ),
    "load_hand_landmarker_model_bytes": (
        "emg_client.vision.mediapipe_runner",
        "load_hand_landmarker_model_bytes",
    ),
    "resolve_hand_landmarker_model_path": (
        "emg_client.vision.mediapipe_runner",
        "resolve_hand_landmarker_model_path",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = import_module(module)
    for part in attribute.split("."):
        value = getattr(value, part)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
