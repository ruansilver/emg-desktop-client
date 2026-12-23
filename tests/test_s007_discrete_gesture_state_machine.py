"""S007 unit & integration tests: discrete gesture catalog, trial plan drag-swap, dt-normalized
motion detector (30/60/120Hz equivalence), dual sub-mode state machine, EMG bracketed time
alignment, and P3VisionRuntime discrete mode integration.
"""

from __future__ import annotations

import math
import queue
from pathlib import Path

import numpy as np
import pytest

from emg_client.config.models import (
    AppConfig,
    ConfigValidationError,
    DiscreteCollectionConfig,
)
from emg_client.contracts.ipc import ControlCommand, ControlCommandType, ProcessRole
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.vision import (
    EVENT_CSV_COLUMNS,
    HAND_LANDMARK_COUNT,
    THUMB_TIP_INDEX,
    CallableAugmentationHook,
    CaptureQuality,
    DiscreteDetectionStatus,
    DiscreteGestureEvent,
    DiscreteGestureStateMachine,
    DiscretePhase,
    DiscreteTrialPlan,
    DtNormalizedMotionDetector,
    EmgTimeAnchorBuffer,
    GestureLabelCatalog,
    HandLandmarkFrame,
    NoOpAugmentationHook,
)

NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000


def _continuous_hand_trajectory_m(t_s: float) -> tuple[float, float, float]:
    """Smooth physical 3D hand trajectory (meters):
    - [0.00s, 0.40s]: still at (0.0, 0.0, 0.0)
    - [0.40s, 0.90s]: raised-cosine velocity bell curve v(t) = v_peak * sin^2(pi*(t-0.4)/0.5)
                      with v_peak = 0.60 m/s (integral displacement = 0.15 m along X)
    - [0.90s, +inf):  still at (0.15, 0.0, 0.0)
    """
    t0 = 0.40
    duration = 0.50
    v_peak = 0.60  # m/s
    if t_s <= t0:
        return (0.0, 0.0, 0.0)
    if t_s >= t0 + duration:
        total_disp = 0.5 * v_peak * duration
        return (total_disp, 0.0, 0.0)
    tau = t_s - t0
    # Integral of v_peak * sin^2(pi * u / duration) du from 0 to tau:
    sin_term = (duration / (4.0 * math.pi)) * math.sin(2.0 * math.pi * tau / duration)
    disp = v_peak * (0.5 * tau - sin_term)
    return (disp, 0.0, 0.0)


def _make_landmark_frame(
    seq_num: int,
    t_host_mono_ns: int,
    thumb_tip_m: tuple[float, float, float] | None,
) -> HandLandmarkFrame:
    if thumb_tip_m is None:
        return HandLandmarkFrame(
            camera_id="cam0",
            seq_num=seq_num,
            t_host_mono_ns=t_host_mono_ns,
            timestamp_s=t_host_mono_ns / 1e9,
            hand_detected=False,
            world_landmarks_m=None,
            norm_landmarks_xy=None,
            handedness=None,
            handedness_score=None,
            inference_latency_ms=2.0,
            quality=CaptureQuality.no_hand(),
        )

    world = np.zeros((HAND_LANDMARK_COUNT, 3), dtype=np.float32)
    world[THUMB_TIP_INDEX] = np.array(thumb_tip_m, dtype=np.float32)
    norm_xy = np.full((HAND_LANDMARK_COUNT, 2), 0.5, dtype=np.float32)
    return HandLandmarkFrame(
        camera_id="cam0",
        seq_num=seq_num,
        t_host_mono_ns=t_host_mono_ns,
        timestamp_s=t_host_mono_ns / 1e9,
        hand_detected=True,
        world_landmarks_m=world,
        norm_landmarks_xy=norm_xy,
        handedness="Right",
        handedness_score=0.98,
        inference_latency_ms=2.0,
        quality=CaptureQuality.evaluate(
            handedness="Right",
            handedness_score=0.98,
            points_xy=norm_xy,
            fps=60.0,
        ),
    )


def test_gesture_label_catalog_crud_and_trial_plan_drag_reorder(tmp_path: Path) -> None:
    """1. Verify label catalog CRUD, GIF/image asset binding, sequential/balanced_random
    trial generation, and mouse drag swap/move order synchronization.
    """
    catalog = GestureLabelCatalog()
    # Default 0:无, 1:左, 2:右, 3:前, 4:后
    all_labels = catalog.list_labels(include_idle=True)
    assert [item.code for item in all_labels] == [0, 1, 2, 3, 4]
    active = catalog.active_labels()
    assert [item.name for item in active] == ["左", "右", "前", "后"]

    # Create a dummy GIF file to test asset binding
    gif_file = tmp_path / " fist_hold.gif"
    gif_file.write_bytes(b"GIF89a")

    added = catalog.add_label(
        "握拳",
        asset_path=gif_file,
        verify_asset_exists=True,
    )
    assert added.code == 5
    assert added.name == "握拳"
    assert added.asset_path == str(gif_file).strip()

    # Update label name and bind/unbind asset
    updated = catalog.update_label(5, name="紧握拳")
    assert updated.name == "紧握拳"
    assert updated.asset_path == str(gif_file).strip()

    unbound = catalog.bind_asset(5, None)
    assert unbound.asset_path is None

    # Reject invalid asset extension or removing idle code=0
    with pytest.raises(ConfigValidationError):
        catalog.bind_asset(5, tmp_path / "bad.exe", verify_exists=False)
    with pytest.raises(ConfigValidationError):
        catalog.remove_label(0)

    removed = catalog.remove_label(5)
    assert removed.code == 5
    assert len(catalog.active_labels()) == 4

    # Sequential plan generation excludes code=0 and numbers 1..N
    seq_plan = DiscreteTrialPlan.generate(catalog, num_trials=6, strategy="sequential")
    assert len(seq_plan) == 6
    assert [item.trial_no for item in seq_plan] == [1, 2, 3, 4, 5, 6]
    assert [item.gesture_name for item in seq_plan] == ["左", "右", "前", "后", "左", "右"]

    # Balanced random plan generation (20 trials across 4 active gestures -> 5 each)
    rand_plan = DiscreteTrialPlan.generate(
        catalog,
        num_trials=20,
        strategy="balanced_random",
        seed=42,
    )
    assert len(rand_plan) == 20
    counts: dict[str, int] = {}
    for item in rand_plan:
        assert item.gesture_code != 0
        counts[item.gesture_name] = counts.get(item.gesture_name, 0) + 1
    assert counts == {"左": 5, "右": 5, "前": 5, "后": 5}

    # Drag-and-drop swap_items and move_item must renumber trial_no and sync execution order
    custom_plan = DiscreteTrialPlan.generate(catalog, num_trials=4, strategy="sequential")
    assert [it.gesture_name for it in custom_plan] == ["左", "右", "前", "后"]

    swapped = custom_plan.swap_items(0, 2)
    assert [it.gesture_name for it in swapped] == ["前", "右", "左", "后"]
    assert [it.trial_no for it in swapped] == [1, 2, 3, 4]

    moved = custom_plan.move_item(3, 1)
    assert [it.gesture_name for it in moved] == ["前", "后", "右", "左"]
    assert [it.trial_no for it in moved] == [1, 2, 3, 4]


def test_dt_normalized_motion_detector_cross_fps_equivalence_30_60_120hz() -> None:
    """6. Verify 30Hz, 60Hz, and 120Hz sampling of the exact same physical hand motion trajectory
    produce equivalent onset and offset timestamps (cross-FPS deviation < 25ms).
    """
    onset_by_fps: dict[int, int] = {}
    offset_by_fps: dict[int, int] = {}

    for fps in (30, 60, 120):
        detector = DtNormalizedMotionDetector(
            threshold_on_m_s=0.15,
            threshold_off_m_s=0.08,
            min_motion_duration_ms=80.0,
            min_still_duration_ms=50.0,
        )
        dt_ns = int(round(NS_PER_SEC / float(fps)))
        total_steps = int(round(1.6 * fps))
        for step in range(total_steps + 1):
            t_ns = step * dt_ns
            t_s = t_ns / 1e9
            pt = _continuous_hand_trajectory_m(t_s)
            detector.update(pt, t_ns)

        win = detector.get_window_result()
        assert win.latched is True, f"Detector failed to latch at {fps}Hz"
        assert win.onset_host_mono_ns is not None
        assert win.offset_host_mono_ns is not None
        assert win.offset_host_mono_ns > win.onset_host_mono_ns
        onset_by_fps[fps] = win.onset_host_mono_ns
        offset_by_fps[fps] = win.offset_host_mono_ns

    onset_values_ms = [ns / 1e6 for ns in onset_by_fps.values()]
    offset_values_ms = [ns / 1e6 for ns in offset_by_fps.values()]

    onset_spread_ms = max(onset_values_ms) - min(onset_values_ms)
    offset_spread_ms = max(offset_values_ms) - min(offset_values_ms)

    assert onset_spread_ms < 25.0, (
        f"Cross-FPS onset spread {onset_spread_ms:.2f}ms >= 25ms: {onset_by_fps}"
    )
    assert offset_spread_ms < 25.0, (
        f"Cross-FPS offset spread {offset_spread_ms:.2f}ms >= 25ms: {offset_by_fps}"
    )


def test_single_window_single_record_and_completion_check_invariant() -> None:
    """3. Verify a single action window records at most ONCE (second shake is ignored)
    and action_completed_check becomes True ONLY after valid onset->offset detection.
    """
    cfg = DiscreteCollectionConfig(
        sub_mode="fixed_window",
        start_pause_sec=1.0,
        prepare_countdown_sec=1.0,
        action_window_sec=3.0,
    )
    plan = DiscreteTrialPlan.generate(cfg, num_trials=1, strategy="sequential")
    sm = DiscreteGestureStateMachine(config=cfg, trial_plan=plan)

    # Start at t=0 -> START_PAUSE (1.0s)
    snap = sm.start(0)
    assert snap.phase == DiscretePhase.START_PAUSE
    assert snap.action_completed_check is False

    # t=1.0s -> PREPARE (1.0s)
    snap = sm.advance_time(1 * NS_PER_SEC)
    assert snap.phase == DiscretePhase.PREPARE
    assert snap.prompt_title == "第1个手势：左"
    assert snap.action_completed_check is False

    # t=2.0s -> enter ACTION_WINDOW (window is [2.0s, 5.0s])
    win_start_ns = 2 * NS_PER_SEC
    snap = sm.advance_time(win_start_ns)
    assert snap.phase == DiscretePhase.ACTION_WINDOW
    assert snap.action_completed_check is False

    # Feed first motion in [2.2s, 2.7s], settling by ~3.0s, then a SECOND shake in [3.5s, 4.0s]
    dt_ns = int(round(NS_PER_SEC / 60.0))
    first_latched_onset_ns: int | None = None
    first_latched_offset_ns: int | None = None

    t_ns = win_start_ns
    while t_ns < win_start_ns + 3 * NS_PER_SEC:
        rel_s = (t_ns - win_start_ns) / 1e9
        if rel_s < 1.3:
            # First gesture trajectory
            pt = _continuous_hand_trajectory_m(rel_s + 0.2)
        else:
            # Second shake inside the same action window!
            pt_second = _continuous_hand_trajectory_m(rel_s - 1.1)
            pt = (0.15 + pt_second[0], 0.0, 0.0)

        snap, sample, _ev = sm.update(pt, t_ns)
        if snap.action_completed_check and first_latched_onset_ns is None:
            win_res = sm.motion_detector.get_window_result()
            first_latched_onset_ns = win_res.onset_host_mono_ns
            first_latched_offset_ns = win_res.offset_host_mono_ns
        t_ns += dt_ns

    assert first_latched_onset_ns is not None
    assert first_latched_offset_ns is not None

    # Finish the 3.0s fixed action window at t=5.0s
    final_snap, _, emitted = sm.update((0.30, 0.0, 0.0), win_start_ns + 3 * NS_PER_SEC)
    assert final_snap.phase == DiscretePhase.IDLE
    assert final_snap.session_completed is True
    assert emitted is not None
    assert len(sm.events) == 1
    assert emitted.onset_host_mono_ns == first_latched_onset_ns
    assert emitted.offset_host_mono_ns == first_latched_offset_ns
    assert emitted.detection_status == DiscreteDetectionStatus.DETECTED.value


def test_fast_transition_vs_fixed_window_dual_sub_modes_and_drag_order() -> None:
    """2 & 4. Verify complete lifecycle and dual sub-mode switching:
    - fast_transition: switches to FAST_TRANSITION_HOLD immediately on detection and enters next
      PREPARE after 0.5s (well before the 3.0s action window ends);
    - fixed_window: shows '动作完成 ✓' immediately on detection but waits the full 3.0s window;
    - execution order strictly follows drag-swapped trial plan.
    """
    cfg = DiscreteCollectionConfig(
        sub_mode="fast_transition",
        start_pause_sec=1.0,
        prepare_countdown_sec=2.0,
        action_window_sec=3.0,
        fast_transition_delay_sec=0.5,
    )
    plan = DiscreteTrialPlan.generate(cfg, num_trials=2, strategy="sequential")
    # Default sequential is ["左", "右"]; swap them via drag-reorder to ["右", "左"]
    plan.swap_items(0, 1)
    assert [it.gesture_name for it in plan] == ["右", "左"]

    sm = DiscreteGestureStateMachine(config=cfg, trial_plan=plan)
    assert sm.phase == DiscretePhase.IDLE
    assert sm.snapshot(0).can_click_start is True

    # Click Start at t=0 -> START_PAUSE (1.0s)
    snap = sm.start(0)
    assert snap.phase == DiscretePhase.START_PAUSE
    assert snap.can_click_start is False
    assert snap.countdown_remaining_ms == 1000

    # t=1.0s -> Trial 1 PREPARE ("第1个手势：右", 2.0s countdown)
    t_ns = 1 * NS_PER_SEC
    snap = sm.advance_time(t_ns)
    assert snap.phase == DiscretePhase.PREPARE
    assert snap.prompt_title == "第1个手势：右"
    assert snap.countdown_remaining_ms == 2000

    # t=3.0s -> Trial 1 ACTION_WINDOW
    t_ns = 3 * NS_PER_SEC
    snap = sm.advance_time(t_ns)
    assert snap.phase == DiscretePhase.ACTION_WINDOW
    assert snap.action_completed_check is False

    # Feed motion during [3.0s, 4.2s] at 60Hz under fast_transition mode
    dt_ns = int(round(NS_PER_SEC / 60.0))
    hold_entered_ns: int | None = None
    step_ns = t_ns
    while step_ns <= 3 * NS_PER_SEC + int(1.3 * NS_PER_SEC):
        rel_s = (step_ns - 3 * NS_PER_SEC) / 1e9
        pt = _continuous_hand_trajectory_m(rel_s + 0.2)
        snap, _, _ = sm.update(pt, step_ns)
        if snap.phase == DiscretePhase.FAST_TRANSITION_HOLD:
            hold_entered_ns = step_ns
            break
        step_ns += dt_ns

    assert hold_entered_ns is not None
    # Fast transition triggered around ~1.0s into the 3.0s window (well before 3.0s!)
    assert (hold_entered_ns - 3 * NS_PER_SEC) < int(1.5 * NS_PER_SEC)
    assert snap.action_completed_check is True
    assert snap.prompt_title == "动作完成 ✓"
    assert len(sm.events) == 1
    assert sm.events[0].name == "右"

    # Wait 0.5s in FAST_TRANSITION_HOLD -> automatically enters Trial 2 PREPARE ("第2个手势：左")
    t_trial2_prep_ns = hold_entered_ns + int(0.5 * NS_PER_SEC)
    snap = sm.advance_time(t_trial2_prep_ns)
    assert snap.phase == DiscretePhase.PREPARE
    assert snap.prompt_title == "第2个手势：左"
    assert snap.action_completed_check is False

    # Switch sub_mode dynamically to "fixed_window" for Trial 2!
    sm.set_sub_mode("fixed_window")
    assert sm.sub_mode == "fixed_window"

    # Advance 2.0s countdown -> Trial 2 ACTION_WINDOW
    t_trial2_win_ns = t_trial2_prep_ns + 2 * NS_PER_SEC
    snap = sm.advance_time(t_trial2_win_ns)
    assert snap.phase == DiscretePhase.ACTION_WINDOW

    # Perform gesture early in Trial 2 window (within first 1.2s)
    step_ns = t_trial2_win_ns
    detected_at_ns: int | None = None
    while step_ns <= t_trial2_win_ns + int(1.3 * NS_PER_SEC):
        rel_s = (step_ns - t_trial2_win_ns) / 1e9
        pt = _continuous_hand_trajectory_m(rel_s + 0.2)
        snap, _, _ = sm.update(pt, step_ns)
        if snap.action_completed_check and detected_at_ns is None:
            detected_at_ns = step_ns
        step_ns += dt_ns

    assert detected_at_ns is not None
    # In fixed_window mode, action_completed_check is True ("动作完成 ✓")
    # but phase MUST remain ACTION_WINDOW!
    assert snap.phase == DiscretePhase.ACTION_WINDOW
    assert snap.action_completed_check is True
    assert snap.prompt_title == "动作完成 ✓"

    # Even 0.6s after detection (when fast_transition would have already switched),
    # fixed_window stays in ACTION_WINDOW
    snap_mid = sm.advance_time(detected_at_ns + int(0.6 * NS_PER_SEC))
    assert snap_mid.phase == DiscretePhase.ACTION_WINDOW
    assert snap_mid.action_completed_check is True

    # Only when full 3.0s action_window_sec expires does fixed_window finish Trial 2 -> IDLE
    snap_end = sm.advance_time(t_trial2_win_ns + 3 * NS_PER_SEC)
    assert snap_end.phase == DiscretePhase.IDLE
    assert snap_end.session_completed is True
    assert snap_end.can_click_start is True
    assert [ev.name for ev in sm.events] == ["右", "左"]
    assert [ev.trial_no for ev in sm.events] == [1, 2]


def test_timeout_no_motion_and_timeout_truncated_auto_advance() -> None:
    """5. Verify action window timeout handling never hangs:
    - Trial 1: no hand movement -> marks 'timeout_no_motion' and advances to Trial 2;
    - Trial 2: motion starts near end of window and hasn't settled -> marks 'timeout_truncated'
      with offset truncated at window end and returns to IDLE.
    """
    cfg = DiscreteCollectionConfig(
        sub_mode="fast_transition",
        start_pause_sec=0.5,
        prepare_countdown_sec=1.0,
        action_window_sec=2.0,
    )
    plan = DiscreteTrialPlan.generate(cfg, num_trials=2, strategy="sequential")
    sm = DiscreteGestureStateMachine(config=cfg, trial_plan=plan)

    sm.start(0)
    # 0.5s pause -> Trial 1 PREPARE
    sm.advance_time(int(0.5 * NS_PER_SEC))
    # +1.0s -> Trial 1 ACTION_WINDOW ([1.5s, 3.5s])
    t_win1_start = int(1.5 * NS_PER_SEC)
    snap = sm.advance_time(t_win1_start)
    assert snap.phase == DiscretePhase.ACTION_WINDOW

    # Stay completely still throughout Trial 1 window
    dt_ns = int(round(NS_PER_SEC / 30.0))
    t_ns = t_win1_start
    while t_ns < t_win1_start + 2 * NS_PER_SEC:
        sm.update((0.0, 0.0, 0.0), t_ns)
        t_ns += dt_ns

    # Window 1 expires at 3.5s -> auto-marks timeout_no_motion and enters Trial 2 PREPARE
    t_win1_end = t_win1_start + 2 * NS_PER_SEC
    snap = sm.advance_time(t_win1_end)
    assert snap.phase == DiscretePhase.PREPARE
    assert snap.current_trial is not None and snap.current_trial.trial_no == 2
    assert len(sm.events) == 1
    ev1 = sm.events[0]
    assert ev1.detection_status == DiscreteDetectionStatus.TIMEOUT_NO_MOTION.value
    assert ev1.onset_host_mono_ns is None
    assert ev1.offset_host_mono_ns is None
    assert ev1.should_write_csv_row(include_no_motion=False) is False

    # +1.0s -> Trial 2 ACTION_WINDOW ([4.5s, 6.5s])
    t_win2_start = t_win1_end + 1 * NS_PER_SEC
    snap = sm.advance_time(t_win2_start)
    assert snap.phase == DiscretePhase.ACTION_WINDOW

    # Stay still until 6.1s, then move rapidly at 0.50 m/s from 6.1s right through window end 6.5s
    t_ns = t_win2_start
    t_win2_end = t_win2_start + 2 * NS_PER_SEC
    while t_ns < t_win2_end:
        rel_s = (t_ns - t_win2_start) / 1e9
        if rel_s < 1.6:
            pt = (0.0, 0.0, 0.0)
        else:
            pt = ((rel_s - 1.6) * 0.50, 0.0, 0.0)
        sm.update(pt, t_ns)
        t_ns += dt_ns

    # Window 2 expires at 6.5s while hand is still moving -> timeout_truncated
    snap_done = sm.advance_time(t_win2_end)
    assert snap_done.phase == DiscretePhase.IDLE
    assert snap_done.session_completed is True
    assert len(sm.events) == 2
    ev2 = sm.events[1]
    assert ev2.detection_status == DiscreteDetectionStatus.TIMEOUT_TRUNCATED.value
    assert ev2.onset_host_mono_ns is not None
    assert ev2.offset_host_mono_ns == t_win2_end
    # 1.2.1 (DEC-028 / P0-3): timeout_truncated stays in events_timing.csv audit sidecar
    # and is strictly excluded from primary training events.csv.
    assert ev2.has_motion_interval is True
    assert ev2.should_write_csv_row(include_no_motion=False) is False

    # CSV export includes only complete 'detected' trials (header only when none detected)
    csv_lines = sm.export_events_csv_lines(include_no_motion=False)
    assert csv_lines == [",".join(EVENT_CSV_COLUMNS)]


def test_emg_bracketed_time_alignment_fixes_android_anchor_bug_and_augmentation_hook() -> None:
    """7. Verify EmgTimeAnchorBuffer bracketed linear interpolation achieves < 5ms error,
    fixes Android's end-of-trial anchoring bug, and integrates with DataAugmentationHook
    and P3VisionRuntime.
    """
    aligner = EmgTimeAnchorBuffer(max_anchors=1024)
    # Simulate EMG device clock starting at 100.000s when host monotonic clock is at 10.000s,
    # with a realistic 1.0002x crystal drift, anchoring every 20ms (50 anchors/s)
    host_base_ns = 10 * NS_PER_SEC
    emg_base_s = 100.0
    drift = 1.0002

    for i in range(300):  # 6 seconds of anchors
        dt_s = i * 0.020
        t_ns = host_base_ns + int(round(dt_s * NS_PER_SEC))
        emg_s = emg_base_s + dt_s * drift
        aligner.record_anchor(t_ns, emg_s)

    # Suppose a 3.0s trial runs during host [11.0s, 14.0s], and actual hand motion occurs
    # early in the window at host [11.4123s, 11.8876s]:
    onset_ns = host_base_ns + int(round(1.4123 * NS_PER_SEC))
    offset_ns = host_base_ns + int(round(1.8876 * NS_PER_SEC))

    expected_start_s = emg_base_s + 1.4123 * drift
    expected_end_s = emg_base_s + 1.8876 * drift

    start_s, end_s = aligner.align_interval(onset_ns, offset_ns)
    assert abs(start_s - expected_start_s) < 0.0005  # < 0.5ms (far better than < 5ms requirement)
    assert abs(end_s - expected_end_s) < 0.0005

    # Contrast with Android's buggy end-of-trial formula (anchoring end_s at trial end 104.0s)
    android_buggy_end_s = emg_base_s + 4.0 * drift
    assert abs(end_s - android_buggy_end_s) > 2.0

    # Test DataAugmentationHook zero-overhead pass-through when disabled vs active transform
    ev = DiscreteGestureEvent(
        start=start_s,
        end=end_s,
        name="左",
        trial_no=1,
        gesture_code=1,
        onset_host_mono_ns=onset_ns,
        offset_host_mono_ns=offset_ns,
    )
    noop = NoOpAugmentationHook(enabled=False)
    from emg_client.vision.discrete_gesture import apply_discrete_event_hook

    assert apply_discrete_event_hook(ev, noop) is ev

    active_hook = CallableAugmentationHook(
        enabled=True,
        discrete_fn=lambda payload: {
            **payload,
            "name": f"{payload['name']}_aug",
            "augmented": True,
        },
    )
    aug_ev = apply_discrete_event_hook(ev, active_hook)
    assert aug_ev.augmented is True
    assert aug_ev.name == "左_aug"
    assert aug_ev.to_csv_row() == f"{start_s:.6f},{end_s:.6f},左_aug,gesture"

    # Verify P3VisionRuntime discrete mode integration
    app_cfg = AppConfig()
    app_cfg.discrete.sub_mode = "fast_transition"
    app_cfg.discrete.start_pause_sec = 0.2
    app_cfg.discrete.prepare_countdown_sec = 0.2
    app_cfg.discrete.action_window_sec = 2.0
    app_cfg.discrete.fast_transition_delay_sec = 0.2

    cmd_q: queue.Queue[ControlCommand] = queue.Queue()
    status_q: queue.Queue = queue.Queue()
    disc_ev_q: queue.Queue[DiscreteGestureEvent] = queue.Queue()

    runtime = P3VisionRuntime(
        config=app_cfg,
        cmd_queue=cmd_q,
        status_queue=status_q,
        discrete_event_queue=disc_ev_q,
        time_aligner=aligner,
        enable_shm_preview=False,
        async_inference=False,
        realtime_synthetic_pacing=False,
    )
    plan = DiscreteTrialPlan.generate(app_cfg.discrete, num_trials=1, strategy="sequential")
    runtime.discrete_state_machine.set_trial_plan(plan)

    t0_ns = host_base_ns + 1 * NS_PER_SEC
    runtime.handle_command(
        ControlCommand(
            command_type=ControlCommandType.START_SESSION,
            target_role=ProcessRole.P3_VISION,
            command_id="cmd-s007-start",
            payload={
                "session_id": "s007-disc-test",
                "mode": "discrete",
                "start_host_mono_ns": t0_ns,
            },
        )
    )
    assert runtime.collection_mode == "discrete"
    assert runtime.discrete_state_machine.phase == DiscretePhase.START_PAUSE

    # Feed frames through P3VisionRuntime._on_landmark_result to drive phases
    runtime._on_landmark_result(_make_landmark_frame(1, t0_ns + int(0.25 * NS_PER_SEC), None))
    assert runtime.discrete_state_machine.phase == DiscretePhase.PREPARE

    t_win_ns = t0_ns + int(0.50 * NS_PER_SEC)
    runtime._on_landmark_result(_make_landmark_frame(2, t_win_ns, (0.0, 0.0, 0.0)))
    assert runtime.discrete_state_machine.phase == DiscretePhase.ACTION_WINDOW

    dt_ns = int(round(NS_PER_SEC / 60.0))
    seq = 3
    for step in range(80):
        cur_ns = t_win_ns + step * dt_ns
        pt = _continuous_hand_trajectory_m((cur_ns - t_win_ns) / 1e9 + 0.2)
        runtime._on_landmark_result(_make_landmark_frame(seq, cur_ns, pt))
        seq += 1

    assert len(runtime.discrete_events) == 1
    queued_ev = disc_ev_q.get_nowait()
    assert queued_ev.name == "左"
    assert queued_ev.detection_status == DiscreteDetectionStatus.DETECTED.value
    assert queued_ev.start > emg_base_s + 1.0
    runtime.close_resources()
