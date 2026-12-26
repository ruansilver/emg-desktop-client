"""S033: the edited list, saved selection and actual START_SESSION must agree."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from queue import Queue

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication, QDoubleSpinBox

from emg_client.config.models import AppConfig, ConfigValidationError, DiscreteCollectionConfig
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEvent
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.gui.panels.collection import CollectionTaskPanel
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.vision.discrete_gesture import DiscreteTrialPlan
from tests.test_s009_gui_framework_and_panels import _InternalTrialDrop
from tests.test_s012_workbench_mon_guardrails_unpacked_help import _FakeSupervisor


@pytest.fixture
def controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> Iterator[WorkbenchController]:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    config = AppConfig(
        data_root_dir=str(tmp_path / "sessions"),
        collection_mode="discrete",
        discrete=DiscreteCollectionConfig(**getattr(request, "param", {})),
    )
    window = EmgMainWindow(config)
    window._credential_restore_active = False
    ctrl = WorkbenchController(
        window, _FakeSupervisor(), tmp_path / "settings.json",
        prepare_camera_on_start=False, prepare_emg_on_start=False,
    )
    ctrl._ready = True
    ctrl._refresh_controls()
    window.show()
    window.open_drawer_section("task")
    app.processEvents()
    try:
        yield ctrl
    finally:
        # No workers were spawned. Release the controller after intercepting the request.
        ctrl._state = "idle"
        ctrl._ready = False
        ctrl.close()
        if ctrl._settings_write is not None:
            ctrl._settings_write.result(timeout=5)
            ctrl.poll()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def _save(ctrl: WorkbenchController) -> AppConfig:
    assert ctrl._save_timer.isActive()
    ctrl._save_timer.stop()
    ctrl._save()
    ctrl._settings_write.result(timeout=5)
    ctrl.poll()
    return AppConfig.load_json(ctrl.settings_path)


def _start(ctrl: WorkbenchController) -> dict:
    task = ctrl.window.task_panel
    assert task.start_button.isEnabled()
    task.start_button.click()
    for role in (Role.P4_STORAGE, Role.P2_EMG):
        target, cmd, payload, cid = ctrl.supervisor.sent[-1]
        assert (target, cmd) == (role, Command.START_SESSION)
        ctrl.handle_status(StatusEvent(Event.SESSION_STARTED, role, 1, cid, payload={}))
    if task.current_mode == "emg_only":
        assert ctrl._state == "active" and len(ctrl.supervisor.sent) == 2
        return payload
    target, cmd, vision, _ = ctrl.supervisor.sent[-1]
    assert (target, cmd) == (Role.P3_VISION, Command.START_SESSION)
    assert vision == payload
    return vision


def _prepare(payload: dict) -> None:
    p3 = P3VisionRuntime(
        AppConfig(), Queue(), Queue(), enable_shm_preview=False, async_inference=False,
    )
    try:
        p3._prepare_session(payload)
        if payload["collection_mode"] == "discrete":
            machine = p3.discrete_state_machine
            assert machine.trial_plan.to_list() == payload["trial_plan"]
            assert machine.config == AppConfig.from_dict(payload["config"]).discrete
    finally:
        p3.close_resources()


@pytest.mark.parametrize(("seconds", "sub_mode", "selected", "maximum"), [
    (300, "fast_transition", 20, 46),
    (300, "fast_transition", 21, 46),
    (300, "fast_transition", 46, 46),
    (1800, "fast_transition", 276, 276),
    (1800, "fixed_window", 299, 299),
])
def test_reordered_plan_reaches_p3(
    controller: WorkbenchController, seconds: int, sub_mode: str, selected: int, maximum: int,
) -> None:
    task = controller.window.task_panel
    assert task.trial_count.value() == 20
    task.max_session_duration.spinbox.setValue(seconds)
    task.sub_mode.setCurrentIndex(task.sub_mode.findData(sub_mode))
    assert task.trial_count.maximum() == maximum
    task.strategy.setCurrentIndex(task.strategy.findData("sequential"))
    task.trial_count.setValue(selected)
    task.generate_button.click()
    view = task.trial_list
    original = [view.item(i).data(Qt.ItemDataRole.UserRole) for i in range(selected)]
    drop = _InternalTrialDrop(view, 0, 2)
    view.dropEvent(drop)
    assert drop.isAccepted()
    original[0], original[2] = original[2], original[0]
    saved = _save(controller)
    payload = _start(controller)
    assert [trial["gesture_code"] for trial in payload["trial_plan"]] == original
    assert payload["max_session_duration_sec"] == seconds
    _prepare(payload)
    assert saved.discrete == AppConfig.from_dict(payload["config"]).discrete
    assert saved.discrete.max_actions_per_session == selected
    assert saved.discrete.max_schedulable_actions == maximum
    assert view.plan.max_actions_per_session == selected


@pytest.mark.parametrize("controller", [{"max_actions_per_session": 7}], indirect=True)
def test_restore_and_reject_stale_or_oversized_plan(controller: WorkbenchController) -> None:
    task = controller.window.task_panel
    limit = task.max_session_duration.spinbox
    assert task.trial_count.value() == 7
    task.trial_count.setValue(46)
    task.generate_button.click()
    assert task.trial_list.swap_rows(0, 2)
    original = task.trial_list.plan.to_list()
    limit.setValue(30)
    assert task.trial_count.maximum() == task.trial_count.value() == 4
    assert not task.start_button.isEnabled()
    task._start()
    assert not controller.supervisor.sent
    assert _save(controller).discrete.max_actions_per_session == 4
    limit.setValue(300)
    assert task.trial_count.maximum() == task.trial_count.value() == 46
    assert task.trial_list.plan.to_list() == original
    task.trial_count.setValue(21)
    assert not task.start_button.isEnabled()
    task.trial_count.setValue(46)
    valid = task.trial_list.plan
    oversized = DiscreteTrialPlan([*valid, valid[0]], max_actions_per_session=47)
    task.trial_list.set_plan(oversized)
    task.start_button.click()
    assert not controller.supervisor.sent
    task.trial_list.set_plan(valid)
    bad = {"collection_mode": "discrete", "trial_plan": oversized.to_list()}
    controller.start_session(bad)
    assert not controller.supervisor.sent
    with pytest.raises(ConfigValidationError, match="length 47"):
        _prepare(dict(bad, config=controller.config.to_dict()))
    payload = _start(controller)
    assert payload["trial_plan"] == original
    _prepare(payload)


@pytest.mark.parametrize("mode", ["continuous", "emg_only", "discrete"])
def test_zero_capacity_is_only_a_draft(controller: WorkbenchController, mode: str) -> None:
    task = controller.window.task_panel
    task.generate_button.click()
    task.max_session_duration.spinbox.setValue(30)
    last_valid = _save(controller).discrete
    action = next(
        spin for spin in task.timing_section.findChildren(QDoubleSpinBox)
        if spin.accessibleName() == "动作窗口"
    )
    action.setValue(40)
    assert task.trial_count.maximum() == task.trial_count.value() == 0
    assert "0" in task.plan_status.text() and "缩短" in task.plan_status.text()
    assert not task.generate_button.isEnabled() and not task.start_button.isEnabled()
    assert "0" in task.readiness_label.text()
    task.generate_trials()
    task._start()
    assert not controller.supervisor.sent and len(task.trial_list.plan) == 20
    assert _save(controller).discrete == last_valid
    task.mode.setCurrentIndex(task.mode.findData("continuous"))
    task.mode.setCurrentIndex(task.mode.findData(mode))
    if mode != "discrete":
        saved = _save(controller)
        assert saved.collection_mode == mode and saved.discrete == last_valid
        payload = _start(controller)
        assert "trial_plan" not in payload and payload["max_session_duration_sec"] is None
        assert AppConfig.from_dict(payload["config"]).discrete == last_valid
        if mode == "continuous":
            _prepare(payload)
        return

    # 1 + 3 + 26 + 0.5 > 30. The fixed window fits exactly.
    action.setValue(26)
    assert task.trial_count.maximum() == 0
    task.sub_mode.setCurrentIndex(task.sub_mode.findData("fixed_window"))
    assert task.trial_count.maximum() == task.trial_count.value() == 1
    assert task.generate_button.isEnabled() and not task.start_button.isEnabled()
    task.generate_button.click()
    saved = _save(controller)
    assert saved.discrete.action_window_sec == 26
    assert saved.discrete.max_actions_per_session == 1
    _prepare(_start(controller))
    reopened = CollectionTaskPanel(saved.discrete, collection_mode=saved.collection_mode)
    try:
        reopened.generate_button.click()
        assert reopened.start_button.isEnabled() and len(reopened.trial_list.plan) == 1
    finally:
        reopened.deleteLater()
        QCoreApplication.sendPostedEvents(reopened, QEvent.Type.DeferredDelete)


def test_catalog_edit_preserves_order_until_regeneration(controller: WorkbenchController) -> None:
    task = controller.window.task_panel
    task.strategy.setCurrentIndex(task.strategy.findData("sequential"))
    task.generate_button.click()
    task.trial_list.swap_rows(0, 2)
    codes = [trial.gesture_code for trial in task.trial_list.plan]
    task.max_session_duration.spinbox.setValue(30)
    task.labels.setCurrentIndex(task.labels.findData(codes[0]))
    task.label_name.setText("测试动作")
    task.save_label_button.click()
    assert [trial.gesture_code for trial in task.trial_list.plan] == codes
    assert task.trial_list.plan[0].gesture_name == "测试动作"
    assert not task.start_button.isEnabled()
    task.generate_button.click()
    task.max_session_duration.spinbox.setValue(300)
    assert task.trial_count.value() == len(task.trial_list.plan) == 4
    task.strategy.setCurrentIndex(task.strategy.findData("balanced_random"))
    assert not task.start_button.isEnabled()
    task.generate_button.click()
    assert _save(controller).discrete.max_actions_per_session == 4
    _prepare(_start(controller))
