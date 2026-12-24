"""Live detector changes must reach P3, preserve provenance and persist only on request."""

from __future__ import annotations

import json
import queue
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from emg_client.config.models import AppConfig, ConfigValidationError, DiscreteCollectionConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.processes.supervisor import ProcessSupervisor
from emg_client.storage.bundle_writer import SessionBundleWriter
from emg_client.vision.motion_detector import DEFAULT_EMA_TAU_S, DtNormalizedMotionDetector
from tests.test_s009_workbench_integration import _wait
from tests.test_s015_motion_evidence import state_machine
from tests.test_s015_motion_modes import frame


@pytest.mark.parametrize("key,value", [
    ("min_motion_duration_ms", float("nan")), ("min_still_duration_ms", 0),
    ("motion_ema_tau_s", float("inf")), ("max_tracking_gap_ms", 49),
    ("finger_z_weight", -1), ("image_z_weight", 3), ("min_motion_duration_ms", True),
])
def test_invalid_motion_config_is_rejected(key, value):
    with pytest.raises(ConfigValidationError):
        DiscreteCollectionConfig().with_motion_settings({key: value})


def test_legacy_defaults_unchanged_and_all_values_reach_detector(tmp_path):
    cfg = AppConfig.from_dict({})
    assert cfg.discrete.motion_ema_tau_s == DEFAULT_EMA_TAU_S
    cfg.discrete = cfg.discrete.with_motion_settings({
        "motion_mode": "whole_hand", "image_motion_on": .22, "image_motion_off": .11,
        "min_motion_duration_ms": 120, "min_still_duration_ms": 75,
        "motion_ema_tau_s": .12, "max_tracking_gap_ms": 100, "image_z_weight": .3,
    })
    cfg.save_json(tmp_path / "config.json")
    restored = AppConfig.load_json(tmp_path / "config.json")
    assert restored.discrete.motion_settings() == cfg.discrete.motion_settings()
    det = DtNormalizedMotionDetector.from_config(restored.discrete)
    settings = det.settings()
    assert settings["threshold_on"] == .22 and settings["threshold_off"] == .11
    assert settings["min_motion_duration_ms"] == 120
    assert settings["min_still_duration_ms"] == 75
    assert settings["ema_tau_s"] == .12 and settings["z_weight"] == .3
    det.update((0, 0, 0), 1_000_000_000)
    sample = det.update((1, 0, 0), 1_101_000_000)
    assert sample.raw_velocity_m_s == 0  # configured gap breaks velocity segment


def test_update_mid_window_resets_pending_motion_and_marks_incomplete_evidence():
    sm = state_machine()
    for i in range(8):
        sm.update((i * .02, 0, 0), 1_200_000_000 + i * 33_333_333)
    assert sm.motion_detector.get_window_result().active_onset_host_mono_ns
    assert sm.update_motion_settings({"finger_motion_on": .5}, 1_450_000_000, revision=1) is None
    assert sm.motion_detector.threshold_on_m_s == .5
    assert sm.update((99, 0, 0), 1_450_000_000)[1] is None
    assert sm.motion_detector.get_window_result().active_onset_host_mono_ns is None
    for i in range(20):
        sm.update((.2, 0, 0), 1_500_000_000 + i * 33_333_333)
    sm.advance_time(2_200_000_000)
    assert sm.events[0].detection_status == "uncertain"
    assert sm.events[0].motion_diagnostics["parameters_changed_in_window"]
    assert sm.events[0].motion_diagnostics["config_revision"] == 1


def test_fixed_window_confirmed_interval_survives_live_update_once():
    sm = state_machine()
    for i in range(28):
        sm.update((min(i, 8) * .02, 0, 0), 1_200_000_000 + i * 33_333_333)
    before = sm.motion_detector.get_window_result()
    assert before.latched
    event = sm.update_motion_settings({"motion_mode": "whole_hand"}, 2_100_000_000, revision=1)
    assert event is not None and event.detection_status == "detected"
    assert event.onset_host_mono_ns == before.onset_host_mono_ns
    assert event.offset_host_mono_ns == before.offset_host_mono_ns
    assert event.motion_diagnostics["motion_mode"] == "finger_wrist"
    sm.update_motion_settings({"image_motion_on": .4}, 2_120_000_000, revision=2)
    sm.advance_time(2_200_000_000)
    assert sm.events == [event]
    sm.start(3_000_000_000)
    assert sm._motion_revision == 0 and not sm._window_settings_changed
    assert sm._motion_update_cutoff_ns == -1


def test_p3_active_update_and_continuous_repeat_feedback_archive(tmp_path):
    statuses = queue.Queue()
    runtime = P3VisionRuntime(AppConfig(), queue.Queue(), statuses, enable_shm_preview=False)
    runtime._session_active = True
    runtime._session_id = "tune"
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="tune", mode="continuous")
    try:
        def update(values, session="tune"):
            runtime.handle_command(ControlCommand(
                ControlCommandType.UPDATE_CONFIG, ProcessRole.P3_VISION, "test",
                {"session_id": session, "motion_settings": values},
            ))
            return statuses.get_nowait()

        status = update({"motion_mode": "whole_hand"})
        assert status.event_type == StatusEventType.CONFIG_UPDATED
        assert status.payload["motion_config"]["revision"] == 1
        for i in range(120):
            local = (i % 60) / 30
            position = min(max(local - .2, 0), .4) * .8 + (i // 60) * .32
            f = frame(i, i / 30, translation=position)
            runtime._on_landmark_result(f)
            writer.write_hand_landmark_frame(f)
        assert runtime._motion_feedback["completed_count"] == 2
        prior = runtime._motion_monitor
        assert update({"image_motion_on": -1}).event_type == StatusEventType.ERROR
        assert runtime._motion_monitor is prior
        assert update({"image_motion_on": .3}, "old").event_type == StatusEventType.ERROR
        assert runtime._motion_revision == 1
        assert update({"image_motion_on": .3}).event_type == StatusEventType.CONFIG_UPDATED
        runtime._on_landmark_result(frame(5, 5 / 30, translation=100))
        assert not runtime._motion_feedback  # old frame cannot seed the new detector
        f = frame(121, 121 / 30, translation=.64)
        runtime._on_landmark_result(f)
        writer.write_hand_landmark_frame(f)
        assert f.motion_diagnostics["config_revision"] == 2
        assert f.motion_diagnostics["sample"]["raw_velocity_m_s"] == 0
        summary = writer.finalize()
        with ZipFile(summary.zip_path) as bundle:
            rows = [json.loads(line)
                    for line in bundle.read("motion_diagnostics.jsonl").splitlines()]
            assert rows[0]["config_revision"] == 1 and rows[-1]["config_revision"] == 2
            assert rows[-1]["threshold_on"] == .3
            assert rows[-1]["applied_after_host_mono_ns"] == rows[-2]["host_mono_ns"]
    finally:
        runtime.close_resources()


def test_workbench_live_apply_save_and_restart_defaults(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.vision.width, cfg.vision.height = 64, 48
    cfg.vision.target_fps = 30
    settings = tmp_path / "settings.json"
    cfg.save_json(settings)
    window = EmgMainWindow(cfg)
    supervisor = ProcessSupervisor(AppConfig.from_dict(cfg.to_dict()))
    controller = WorkbenchController(window, supervisor, settings)
    observed = []
    controller.status_received.connect(observed.append)
    window.show()
    controller.start()
    try:
        task = window.task_panel
        tuning = task.motion_section
        _wait(task.start_button.isEnabled)
        task.start_button.click()
        _wait(task.stop_button.isEnabled)
        assert tuning.isEnabled() and not task.task_fields.isEnabled()
        tuning.mode.setCurrentIndex(tuning.mode.findData("whole_hand"))
        tuning.controls["image_motion_on"].setValue(.05)
        tuning.apply_button.click()
        assert "参数无效" in tuning.status.text() and controller._motion_request is None
        tuning.controls["image_motion_on"].setValue(.27)
        tuning.controls["min_motion_duration_ms"].setValue(110)
        tuning.apply_button.click()
        _wait(lambda: "即时生效" in tuning.status.text())
        _wait(lambda: "#1" in tuning.feedback.text())
        assert controller.config.discrete.image_motion_on == .27
        assert "整手" in tuning.feedback.text()
        # Other auto-saved settings (theme toggle) must not persist un-saved tuning draft values.
        window.theme_button.click()
        _wait(lambda: AppConfig.load_json(settings).gui.theme == "dark")
        assert AppConfig.load_json(settings).discrete.image_motion_on == .15
        tuning.save_button.click()
        _wait(lambda: "默认值已保存" in tuning.status.text())
        restored = AppConfig.load_json(settings)
        assert restored.discrete.image_motion_on == .27
        assert restored.discrete.min_motion_duration_ms == 110
        assert restored.discrete.motion_mode == "whole_hand"
        # A failed write must be explicit and leave the previous file intact.
        from emg_client.gui import controller as controller_module
        original = controller_module._save_settings

        def fail(*args):
            raise OSError("read-only test destination")

        monkeypatch.setattr(controller_module, "_save_settings", fail)
        tuning.controls["image_motion_on"].setValue(.35)
        tuning.save_button.click()
        _wait(lambda: "保存失败" in tuning.status.text())
        assert AppConfig.load_json(settings).discrete.image_motion_on == .27
        monkeypatch.setattr(controller_module, "_save_settings", original)
        assert controller._motion_defaults["image_motion_on"] == .27
        # A lost acknowledgement must not leave the apply button permanently disabled.
        with monkeypatch.context() as patch:
            patch.setattr(supervisor, "send_command", lambda *a, **k: "lost-ack")
            tuning.apply_button.click()
            assert not tuning.apply_button.isEnabled()
            controller._motion_update_timeout()
            assert tuning.apply_button.isEnabled() and "未收到" in tuning.status.text()
            assert controller.config.discrete.image_motion_on == .27
        task.stop_button.click()
        _wait(task.start_button.isEnabled)
        with ZipFile(next((tmp_path / "sessions").glob("*.zip"))) as bundle:
            rows = [json.loads(row) for row in bundle.read("motion_diagnostics.jsonl").splitlines()]
            assert any(row["config_revision"] == 1 for row in rows)
        reopened = type(tuning)(restored.discrete)
        assert reopened.controls["image_motion_on"].value() == .27
        reopened.close()
        reopened.deleteLater()
        QCoreApplication.sendPostedEvents(reopened, QEvent.Type.DeferredDelete)
    finally:
        window.close()
        _wait(lambda: not window.isVisible(), timeout=20)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()
