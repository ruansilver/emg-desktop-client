"""Discrete gesture collection state machine with dual transition sub-modes (DEC-001, REQ-005)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from emg_client.config.models import (
    VALID_DISCRETE_SUB_MODES,
    ConfigValidationError,
    DiscreteCollectionConfig,
)
from emg_client.vision.augmentation_hook import DataAugmentationHook
from emg_client.vision.contracts import HandLandmarkFrame
from emg_client.vision.discrete_gesture import (
    EVENT_CSV_COLUMNS,
    DiscreteDetectionStatus,
    DiscreteGestureEvent,
    DiscreteTrialItem,
    DiscreteTrialPlan,
    apply_discrete_event_hook,
)
from emg_client.vision.motion_detector import (
    DtNormalizedMotionDetector,
    MotionSampleResult,
    MotionState,
)
from emg_client.vision.quality import CaptureQuality
from emg_client.vision.time_alignment import EmgTimeAnchorBuffer


class DiscretePhase(StrEnum):
    """Lifecycle phases of the discrete gesture collection state machine (DEC-001)."""

    IDLE = "IDLE"
    START_PAUSE = "START_PAUSE"
    PREPARE = "PREPARE"
    ACTION_WINDOW = "ACTION_WINDOW"
    FAST_TRANSITION_HOLD = "FAST_TRANSITION_HOLD"
    COMPLETED = "COMPLETED"


@dataclass(frozen=True, slots=True)
class DiscreteUiSnapshot:
    """Immutable snapshot of discrete state machine for zero-lag camera overlay and task panel."""

    phase: DiscretePhase
    sub_mode: str
    current_trial: DiscreteTrialItem | None
    current_trial_index: int
    total_trials: int
    prompt_title: str
    prompt_subtitle: str
    countdown_remaining_ms: int
    phase_progress_ratio: float
    action_completed_check: bool
    can_click_start: bool
    session_completed: bool
    motion_state: MotionState
    motion_velocity_m_s: float
    motion_progress_ratio: float
    completed_events_count: int
    last_detection_status: str | None
    asset_path: str | None
    t_host_mono_ns: int
    phase_duration_ms: float = 0.0
    motion_mode: str = "finger_wrist"
    motion_metric_unit: str = "m/s"
    motion_evidence_state: str = "idle"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["phase"] = self.phase.value
        payload["motion_state"] = self.motion_state.value
        payload["current_trial"] = (
            self.current_trial.to_dict() if self.current_trial is not None else None
        )
        return payload


@dataclass(frozen=True, slots=True)
class MotionFrameDiagnostics:
    """Owned observation captured with state; serialize after releasing the runtime lock."""

    payload: dict[str, Any]
    feature: np.ndarray | None
    sample: MotionSampleResult | None
    quality: CaptureQuality

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.payload,
            "capture_quality": self.quality.to_dict(),
            "feature": self.feature.tolist() if self.feature is not None else None,
            "sample": self.sample.to_dict() if self.sample is not None else None,
        }


class DiscreteGestureStateMachine:
    """Discrete gesture collection state machine aligned with high-res design diagram & DEC-001.

    Lifecycle:
      IDLE (Start button enabled)
        -> click start()
      START_PAUSE (1.0s pause)
        ->
      PREPARE ("第X个手势：手势名" + countdown)
        ->
      ACTION_WINDOW (dt-normalized physical velocity onset/offset detection;
                     single-window single-record latch;
                     action_completed_check=True ONLY after valid onset->offset latch)
        -> [fast_transition]: enter FAST_TRANSITION_HOLD (0.5s "动作完成 ✓") -> next PREPARE
        -> [fixed_window]: show "动作完成 ✓" immediately, wait full action_window -> next PREPARE
        -> [timeout]: auto-mark timeout_no_motion or timeout_truncated -> next PREPARE
        -> after all trials finish: return to IDLE (or COMPLETED if auto_return_to_idle=False).
    """

    def __init__(
        self,
        config: DiscreteCollectionConfig | None = None,
        *,
        trial_plan: DiscreteTrialPlan | None = None,
        motion_detector: DtNormalizedMotionDetector | None = None,
        time_aligner: EmgTimeAnchorBuffer | None = None,
        augmentation_hook: DataAugmentationHook | None = None,
        auto_return_to_idle: bool = True,
    ) -> None:
        self._config = config if config is not None else DiscreteCollectionConfig()
        self._config.validate()
        self._trial_plan: DiscreteTrialPlan = (
            trial_plan
            if trial_plan is not None
            else DiscreteTrialPlan.generate(
                self._config,
                num_trials=min(4, self._config.max_actions_per_session),
                strategy="sequential",
            )
        )
        self._motion_detector = (
            motion_detector if motion_detector is not None
            else DtNormalizedMotionDetector.from_config(self._config)
        )
        self._time_aligner = (
            time_aligner if time_aligner is not None else EmgTimeAnchorBuffer()
        )
        self._augmentation_hook = augmentation_hook
        self._auto_return_to_idle = bool(auto_return_to_idle)

        self._phase: DiscretePhase = DiscretePhase.IDLE
        self._current_trial_index: int = 0
        self._session_start_ns: int = 0
        self._phase_start_ns: int = 0
        self._action_window_start_ns: int = 0
        self._last_update_ns: int = 0

        self._action_completed_check: bool = False
        self._current_trial_event_emitted: bool = False
        self._session_completed: bool = False
        self._completed_run_count: int = 0
        self._last_detection_status: str | None = None
        self._events: list[DiscreteGestureEvent] = []
        self._last_emitted_event: DiscreteGestureEvent | None = None
        self._window_settings_changed = False
        self._motion_revision = 0
        self._motion_update_cutoff_ns = -1

    def update_motion_settings(
        self, values: dict[str, Any], now_ns: int, *, revision: int,
    ) -> DiscreteGestureEvent | None:
        """Apply atomically; discard unfinished evidence, preserve already confirmed intervals."""
        config = self._config.with_motion_settings(values)
        detector = DtNormalizedMotionDetector.from_config(config)
        event = None
        if self._phase == DiscretePhase.ACTION_WINDOW:
            old = self._motion_detector.get_window_result()
            if old.latched and not self._current_trial_event_emitted:
                event = self._finalize_current_trial_event(
                    now_ns, status=DiscreteDetectionStatus.DETECTED,
                    onset_ns=old.onset_host_mono_ns, offset_ns=old.offset_host_mono_ns,
                    peak_velocity_m_s=old.peak_velocity_m_s,
                )
            self._window_settings_changed = True
        self._config = config
        self._motion_detector = detector
        self._motion_revision = revision
        self._motion_update_cutoff_ns = max(now_ns, self._last_update_ns)
        return event

    @property
    def config(self) -> DiscreteCollectionConfig:
        return self._config

    @property
    def sub_mode(self) -> str:
        return self._config.sub_mode

    def set_sub_mode(self, sub_mode: str) -> None:
        """Switch between 'fast_transition' (0.5s hold) and 'fixed_window' (wait full window)."""
        if sub_mode not in VALID_DISCRETE_SUB_MODES:
            raise ConfigValidationError(
                f"Invalid discrete sub_mode={sub_mode!r}; "
                f"expected one of {VALID_DISCRETE_SUB_MODES}"
            )
        self._config.sub_mode = sub_mode

    @property
    def trial_plan(self) -> DiscreteTrialPlan:
        return self._trial_plan

    def set_trial_plan(self, trial_plan: DiscreteTrialPlan) -> None:
        """Replace the trial plan while in IDLE or COMPLETED phase."""
        if self.is_active:
            raise RuntimeError("Cannot replace trial_plan while discrete collection is active")
        self._trial_plan = trial_plan

    @property
    def motion_detector(self) -> DtNormalizedMotionDetector:
        return self._motion_detector

    @property
    def time_aligner(self) -> EmgTimeAnchorBuffer:
        return self._time_aligner

    @property
    def augmentation_hook(self) -> DataAugmentationHook | None:
        return self._augmentation_hook

    def set_augmentation_hook(self, hook: DataAugmentationHook | None) -> None:
        self._augmentation_hook = hook

    @property
    def phase(self) -> DiscretePhase:
        return self._phase

    @property
    def is_active(self) -> bool:
        return self._phase in {
            DiscretePhase.START_PAUSE,
            DiscretePhase.PREPARE,
            DiscretePhase.ACTION_WINDOW,
            DiscretePhase.FAST_TRANSITION_HOLD,
        }

    @property
    def action_completed_check(self) -> bool:
        return self._action_completed_check

    @property
    def session_completed(self) -> bool:
        return self._session_completed

    @property
    def completed_run_count(self) -> int:
        return self._completed_run_count

    @property
    def events(self) -> list[DiscreteGestureEvent]:
        return list(self._events)

    @property
    def generated_events_count(self) -> int:
        return len(self._events)

    @property
    def detected_events(self) -> list[DiscreteGestureEvent]:
        """Return complete 'detected' trials eligible for events.csv (DEC-028 / P0-3)."""
        return [ev for ev in self._events if ev.should_write_csv_row(include_no_motion=False)]

    def get_current_trial(self) -> DiscreteTrialItem | None:
        if not self.is_active and self._phase != DiscretePhase.PREPARE:
            return None
        if self._phase == DiscretePhase.START_PAUSE:
            return self._trial_plan[0] if len(self._trial_plan) > 0 else None
        if 0 <= self._current_trial_index < len(self._trial_plan):
            return self._trial_plan[self._current_trial_index]
        return None

    def _start_pause_duration_ns(self) -> int:
        return int(round(self._config.start_pause_sec * 1_000_000_000.0))

    def _prepare_duration_ns(self) -> int:
        return int(round(self._config.prepare_countdown_sec * 1_000_000_000.0))

    def _action_window_duration_ns(self) -> int:
        return int(round(self._config.action_window_sec * 1_000_000_000.0))

    def _fast_hold_duration_ns(self) -> int:
        return int(round(self._config.fast_transition_delay_sec * 1_000_000_000.0))

    def start(
        self,
        now_host_mono_ns: int,
        *,
        trial_plan: DiscreteTrialPlan | None = None,
    ) -> DiscreteUiSnapshot:
        """Click 'Start': enter START_PAUSE (1.0s) before trial 1 PREPARE."""
        now_ns = int(now_host_mono_ns)
        if trial_plan is not None:
            self._trial_plan = trial_plan

        self._events.clear()
        self._motion_revision = 0
        self._motion_update_cutoff_ns = -1
        self._window_settings_changed = False
        self._last_emitted_event = None
        self._session_completed = False
        self._current_trial_index = 0
        self._action_completed_check = False
        self._current_trial_event_emitted = False
        self._last_detection_status = None
        self._session_start_ns = now_ns
        self._phase_start_ns = now_ns
        self._action_window_start_ns = 0
        self._last_update_ns = now_ns

        if self._time_aligner.session_start_host_mono_ns is None:
            self._time_aligner.set_session_start_host_mono_ns(now_ns)

        self._motion_detector.reset()
        self._phase = DiscretePhase.START_PAUSE
        return self.snapshot(now_ns)

    def reset_to_idle(self, now_host_mono_ns: int = 0) -> DiscreteUiSnapshot:
        """Stop or reset state machine back to IDLE (waiting for collection)."""
        now_ns = int(now_host_mono_ns)
        self._phase = DiscretePhase.IDLE
        self._current_trial_index = 0
        self._action_completed_check = False
        self._current_trial_event_emitted = False
        self._motion_detector.reset()
        self._last_update_ns = now_ns
        return self.snapshot(now_ns)

    def _enter_prepare_for_current_trial(self, now_ns: int) -> None:
        self._phase = DiscretePhase.PREPARE
        self._phase_start_ns = now_ns
        self._action_completed_check = False
        self._current_trial_event_emitted = False
        self._motion_detector.reset()

    def _enter_action_window(self, now_ns: int) -> None:
        self._window_settings_changed = False
        self._phase = DiscretePhase.ACTION_WINDOW
        self._phase_start_ns = now_ns
        self._action_window_start_ns = now_ns
        self._action_completed_check = False
        self._current_trial_event_emitted = False
        self._motion_detector.reset()

    def _advance_to_next_trial_or_finish(self, now_ns: int) -> None:
        self._current_trial_index += 1
        if self._current_trial_index >= len(self._trial_plan):
            self._session_completed = True
            self._completed_run_count += 1
            self._action_completed_check = False
            self._motion_detector.reset()
            self._phase_start_ns = now_ns
            self._phase = (
                DiscretePhase.IDLE
                if self._auto_return_to_idle
                else DiscretePhase.COMPLETED
            )
        else:
            self._enter_prepare_for_current_trial(now_ns)

    def _finalize_current_trial_event(
        self,
        now_ns: int,
        *,
        status: DiscreteDetectionStatus,
        onset_ns: int | None,
        offset_ns: int | None,
        peak_velocity_m_s: float,
    ) -> DiscreteGestureEvent | None:
        if self._current_trial_event_emitted:
            return None
        if not (0 <= self._current_trial_index < len(self._trial_plan)):
            return None

        trial = self._trial_plan[self._current_trial_index]
        win_start_ns = self._action_window_start_ns
        win_end_ns = now_ns

        if onset_ns is not None and offset_ns is not None:
            start_s, end_s = self._time_aligner.align_interval(onset_ns, offset_ns)
        else:
            start_s, end_s = self._time_aligner.align_interval(win_start_ns, win_end_ns)

        event = DiscreteGestureEvent(
            start=start_s,
            end=end_s,
            name=trial.gesture_name,
            kind="gesture",
            trial_no=trial.trial_no,
            gesture_code=trial.gesture_code,
            onset_host_mono_ns=onset_ns,
            offset_host_mono_ns=offset_ns,
            window_start_host_mono_ns=win_start_ns,
            window_end_host_mono_ns=win_end_ns,
            detection_status=status.value,
            peak_velocity_m_s=peak_velocity_m_s,
            sub_mode=self._config.sub_mode,
            asset_path=trial.asset_path,
            augmented=False,
            motion_diagnostics={**self._motion_detector.settings(),
                                "config_revision": self._motion_revision,
                                "parameters_changed_in_window": self._window_settings_changed,
                                **self._motion_detector.get_window_result(
                                    now_ns, window_start_ns=win_start_ns,
                                ).to_dict()},
        )
        event = apply_discrete_event_hook(event, self._augmentation_hook)
        self._events.append(event)
        self._last_emitted_event = event
        self._last_detection_status = event.detection_status
        self._current_trial_event_emitted = True
        return event

    def _handle_action_window_timeout_or_completion(self, now_ns: int) -> None:
        win_res = self._motion_detector.get_window_result(
            now_ns, window_start_ns=self._action_window_start_ns,
        )
        if (
            win_res.latched
            and win_res.onset_host_mono_ns is not None
            and win_res.offset_host_mono_ns is not None
        ):
            self._action_completed_check = True
            self._finalize_current_trial_event(
                now_ns,
                status=DiscreteDetectionStatus.DETECTED,
                onset_ns=win_res.onset_host_mono_ns,
                offset_ns=win_res.offset_host_mono_ns,
                peak_velocity_m_s=win_res.peak_velocity_m_s,
            )
        elif win_res.active_onset_host_mono_ns is not None:
            # Motion started during window but did not settle before timeout -> truncate at end
            self._finalize_current_trial_event(
                now_ns,
                status=DiscreteDetectionStatus.TIMEOUT_TRUNCATED,
                onset_ns=win_res.active_onset_host_mono_ns,
                offset_ns=now_ns,
                peak_velocity_m_s=win_res.peak_velocity_m_s,
            )
        elif win_res.uncertain or self._window_settings_changed:
            self._finalize_current_trial_event(
                now_ns, status=DiscreteDetectionStatus.UNCERTAIN,
                onset_ns=None, offset_ns=None, peak_velocity_m_s=win_res.peak_velocity_m_s,
            )
        else:
            # No valid motion onset detected during the entire action window
            self._finalize_current_trial_event(
                now_ns,
                status=DiscreteDetectionStatus.TIMEOUT_NO_MOTION,
                onset_ns=None,
                offset_ns=None,
                peak_velocity_m_s=win_res.peak_velocity_m_s,
            )
        self._advance_to_next_trial_or_finish(now_ns)

    def advance_time(self, now_host_mono_ns: int) -> DiscreteUiSnapshot:
        """Advance timer-driven phase transitions without feeding a new landmark sample."""
        now_ns = int(now_host_mono_ns)
        self._last_emitted_event = None
        if now_ns < self._last_update_ns:
            return self.snapshot()
        self._last_update_ns = now_ns

        if self._phase == DiscretePhase.START_PAUSE:
            if (now_ns - self._phase_start_ns) >= self._start_pause_duration_ns():
                self._enter_prepare_for_current_trial(now_ns)
        elif self._phase == DiscretePhase.PREPARE:
            if (now_ns - self._phase_start_ns) >= self._prepare_duration_ns():
                self._enter_action_window(now_ns)
        elif self._phase == DiscretePhase.ACTION_WINDOW:
            if (now_ns - self._action_window_start_ns) >= self._action_window_duration_ns():
                self._handle_action_window_timeout_or_completion(
                    self._action_window_start_ns + self._action_window_duration_ns(),
                )
        elif self._phase == DiscretePhase.FAST_TRANSITION_HOLD:
            if (now_ns - self._phase_start_ns) >= self._fast_hold_duration_ns():
                self._advance_to_next_trial_or_finish(now_ns)

        return self.snapshot(now_ns)

    def update(
        self,
        point_m: tuple[float, float, float] | Sequence[float] | np.ndarray | None,
        now_host_mono_ns: int,
    ) -> tuple[DiscreteUiSnapshot, MotionSampleResult | None, DiscreteGestureEvent | None]:
        """Process one timestamped 3D landmark point and update phase & motion detection."""
        return self._update(point_m, now_host_mono_ns)

    def _update(
        self, point_m, now_host_mono_ns: int, *, features_validated: bool = False,
    ) -> tuple[DiscreteUiSnapshot, MotionSampleResult | None, DiscreteGestureEvent | None]:
        now_ns = int(now_host_mono_ns)
        self._last_emitted_event = None
        if now_ns < self._last_update_ns or now_ns <= self._motion_update_cutoff_ns:
            return (self.snapshot(), None, None)
        self._last_update_ns = now_ns
        sample_result: MotionSampleResult | None = None

        if self._phase in {
            DiscretePhase.START_PAUSE,
            DiscretePhase.PREPARE,
            DiscretePhase.FAST_TRANSITION_HOLD,
        }:
            snap = self.advance_time(now_ns)
            return (snap, None, self._last_emitted_event)

        if self._phase != DiscretePhase.ACTION_WINDOW:
            return (self.snapshot(now_ns), None, None)

        deadline_ns = self._action_window_start_ns + self._action_window_duration_ns()
        if now_ns > deadline_ns:
            self._handle_action_window_timeout_or_completion(deadline_ns)
            return (self.snapshot(now_ns), None, self._last_emitted_event)

        sample_result = (
            self._motion_detector._update_validated_point(point_m, now_ns)
            if features_validated else self._motion_detector.update(point_m, now_ns)
        )
        win_res = self._motion_detector.get_window_result()

        if (
            win_res.latched
            and win_res.onset_host_mono_ns is not None
            and win_res.offset_host_mono_ns is not None
            and not self._action_completed_check
        ):
            self._action_completed_check = True
            if self._config.sub_mode == "fast_transition":
                self._finalize_current_trial_event(
                    now_ns,
                    status=DiscreteDetectionStatus.DETECTED,
                    onset_ns=win_res.onset_host_mono_ns,
                    offset_ns=win_res.offset_host_mono_ns,
                    peak_velocity_m_s=win_res.peak_velocity_m_s,
                )
                if self._fast_hold_duration_ns() > 0:
                    self._phase = DiscretePhase.FAST_TRANSITION_HOLD
                    self._phase_start_ns = now_ns
                else:
                    self._advance_to_next_trial_or_finish(now_ns)
                return (self.snapshot(now_ns), sample_result, self._last_emitted_event)

        # In fixed_window mode (or if not yet latched), check if full action_window_sec expired
        if (now_ns - self._action_window_start_ns) >= self._action_window_duration_ns():
            self._handle_action_window_timeout_or_completion(deadline_ns)

        return (self.snapshot(now_ns), sample_result, self._last_emitted_event)

    def process_landmark_frame(
        self,
        frame: HandLandmarkFrame,
    ) -> tuple[DiscreteUiSnapshot, MotionSampleResult | None, DiscreteGestureEvent | None]:
        """Process a MediaPipe HandLandmarkFrame using its capture timestamp `t_host_mono_ns`."""
        result, diagnostic = self.process_landmark_frame_deferred(frame)
        frame.motion_diagnostics = diagnostic.to_dict()
        return result

    def process_landmark_frame_deferred(
        self, frame: HandLandmarkFrame,
    ) -> tuple[
        tuple[DiscreteUiSnapshot, MotionSampleResult | None, DiscreteGestureEvent | None],
        MotionFrameDiagnostics,
    ]:
        """Process once and return a serialization-free, owned diagnostic observation."""
        point = self._motion_detector.extract_point_from_frame(frame)
        phase = self._phase.value
        trial = self.get_current_trial()
        result = self._update(point, int(frame.t_host_mono_ns), features_validated=True)
        settings = self._motion_detector.settings()
        payload = {
            **settings, "phase_before": phase,
            "config_revision": self._motion_revision,
            "parameters_changed_in_window": self._window_settings_changed,
            "phase_after": result[0].phase.value,
            "trial_no": trial.trial_no if trial else None,
            "feature_kind": settings["feature"],
            "handedness": frame.handedness,
            "inference_latency_ms": frame.inference_latency_ms,
        }
        return result, MotionFrameDiagnostics(payload, point, result[1], frame.quality)

    def _compute_remaining_and_progress(self, now_ns: int) -> tuple[int, float, float]:
        if self._phase == DiscretePhase.START_PAUSE:
            total_ns = self._start_pause_duration_ns()
            elapsed_ns = max(0, now_ns - self._phase_start_ns)
        elif self._phase == DiscretePhase.PREPARE:
            total_ns = self._prepare_duration_ns()
            elapsed_ns = max(0, now_ns - self._phase_start_ns)
        elif self._phase == DiscretePhase.ACTION_WINDOW:
            total_ns = self._action_window_duration_ns()
            elapsed_ns = max(0, now_ns - self._action_window_start_ns)
        elif self._phase == DiscretePhase.FAST_TRANSITION_HOLD:
            total_ns = self._fast_hold_duration_ns()
            elapsed_ns = max(0, now_ns - self._phase_start_ns)
        else:
            return (0, 0.0, 0.0)

        if total_ns <= 0:
            return (0, 1.0, 0.0)
        rem_ns = max(0, total_ns - elapsed_ns)
        rem_ms = int(round(rem_ns / 1_000_000.0))
        ratio = min(1.0, max(0.0, elapsed_ns / float(total_ns)))
        return (rem_ms, ratio, total_ns / 1_000_000.0)

    def snapshot(self, now_host_mono_ns: int | None = None) -> DiscreteUiSnapshot:
        """Build an immutable UI snapshot for camera overlay and control panel rendering."""
        now_ns = self._last_update_ns if now_host_mono_ns is None else int(now_host_mono_ns)
        trial = self.get_current_trial()
        rem_ms, phase_ratio, duration_ms = self._compute_remaining_and_progress(now_ns)

        if self._phase == DiscretePhase.IDLE:
            title = "已完成全部手势 · 待采集" if self._session_completed else "待采集"
            subtitle = "点击「开始」按钮启动离散手势采集"
        elif self._phase == DiscretePhase.START_PAUSE:
            title = "准备开始"
            subtitle = f"停顿倒计时 {rem_ms / 1000.0:.1f}s"
        elif self._phase == DiscretePhase.PREPARE and trial is not None:
            title = f"第{trial.trial_no}个手势：{trial.gesture_name}"
            subtitle = f"准备倒计时 {rem_ms / 1000.0:.1f}s"
        elif self._phase == DiscretePhase.ACTION_WINDOW and trial is not None:
            if self._action_completed_check:
                title = "动作完成 ✓"
                subtitle = (
                    f"第{trial.trial_no}个手势：{trial.gesture_name}"
                    f"（等待窗口结束 {rem_ms / 1000.0:.1f}s）"
                )
            else:
                title = f"请做动作：{trial.gesture_name}"
                subtitle = (
                    f"第{trial.trial_no}/{len(self._trial_plan)}个手势 · "
                    f"剩余 {rem_ms / 1000.0:.1f}s"
                )
        elif self._phase == DiscretePhase.FAST_TRANSITION_HOLD and trial is not None:
            title = "动作完成 ✓"
            subtitle = f"第{trial.trial_no}个手势：{trial.gesture_name}（即将切换下一手势）"
        else:
            title = "采集完成"
            subtitle = "全部手势采集结束"

        if self._last_detection_status == DiscreteDetectionStatus.UNCERTAIN.value and (
            self._phase in {DiscretePhase.IDLE, DiscretePhase.COMPLETED, DiscretePhase.PREPARE}
        ):
            subtitle += " · 上一试次无法确认动作，请检查手部跟踪"
        if self._phase == DiscretePhase.ACTION_WINDOW and not self._action_completed_check:
            evidence = self._motion_detector.evidence_state
            if evidence == "candidate":
                subtitle += " · 正在确认动作"
            elif evidence in {"confirmed", "settling"}:
                subtitle += " · 已确认运动，请停稳"

        vel_m_s = self._motion_detector.smoothed_velocity_m_s
        thresh_on = self._motion_detector.threshold_on_m_s
        motion_ratio = min(1.0, max(0.0, vel_m_s / thresh_on)) if thresh_on > 0 else 0.0

        return DiscreteUiSnapshot(
            phase=self._phase,
            sub_mode=self._config.sub_mode,
            current_trial=trial,
            current_trial_index=self._current_trial_index,
            total_trials=len(self._trial_plan),
            prompt_title=title,
            prompt_subtitle=subtitle,
            countdown_remaining_ms=rem_ms,
            phase_progress_ratio=phase_ratio,
            action_completed_check=self._action_completed_check,
            can_click_start=self._phase in {DiscretePhase.IDLE, DiscretePhase.COMPLETED},
            session_completed=self._session_completed,
            motion_state=self._motion_detector.current_state,
            motion_velocity_m_s=vel_m_s,
            motion_progress_ratio=motion_ratio,
            completed_events_count=len(self._events),
            last_detection_status=self._last_detection_status,
            asset_path=trial.asset_path if trial is not None else None,
            t_host_mono_ns=now_ns,
            phase_duration_ms=duration_ms,
            motion_mode=self._motion_detector.motion_mode,
            motion_metric_unit=self._motion_detector.metric_unit,
            motion_evidence_state=self._motion_detector.evidence_state,
        )

    def export_events_csv_lines(self, *, include_no_motion: bool = False) -> list[str]:
        """Export header + formatted events.csv lines matching BundleWriter.kt EVENT_COLUMNS."""
        lines = [",".join(EVENT_CSV_COLUMNS)]
        for ev in self._events:
            if ev.should_write_csv_row(include_no_motion=include_no_motion):
                lines.append(ev.to_csv_row())
        return lines


__all__ = [
    "DiscreteGestureStateMachine",
    "DiscretePhase",
    "DiscreteUiSnapshot",
]
