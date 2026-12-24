"""Exercise P1 controls against the spawned mock acquisition workers."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from collections.abc import Callable
from pathlib import Path
from zipfile import ZipFile

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ProcessRole, StatusEventType
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.processes.supervisor import ProcessSupervisor


def _wait(check: Callable[[], bool], timeout: float = 12.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline
        QTest.qWait(25)


def test_workbench_discrete_start_hot_update_and_finalize(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    config = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    config.vision.width = 64
    config.vision.height = 48
    config.vision.target_fps = 30
    config.discrete.start_pause_sec = 0.1
    config.discrete.prepare_countdown_sec = 0.15
    config.discrete.action_window_sec = 0.4
    config.discrete.sub_mode = "fixed_window"
    window = EmgMainWindow(config)
    supervisor = ProcessSupervisor(AppConfig.from_dict(config.to_dict()))
    controller = WorkbenchController(window, supervisor, tmp_path / "settings.json")
    observed = []
    controller.status_received.connect(observed.append)
    window.show()
    controller.start()

    try:
        task = window.task_panel
        device = window.ble_panel
        _wait(task.start_button.isEnabled)
        assert window.waveform_monitor.sample_rate_hz == 1000
        _wait(lambda: device.connect_button.text() == "断开")
        device.sample_rate.spinbox.setValue(1500)
        device.target_sample_rate.spinbox.setValue(750)
        device.max_interp_gap.spinbox.setValue(4.5)
        assert window.waveform_monitor.sample_rate_hz == 750
        # Wait for debounced preview refresh after sampling change before sending filter update.
        _wait(lambda: not controller._emg_sampling_timer.isActive()
              and controller._emg_preview_request is None)
        # 1.2.1 DEC-013: configure preprocessing in preview; locked during recording.
        processing = window.processing_panel
        assert processing.rectify.isEnabled()
        processing.rectify.setCurrentIndex(processing.rectify.findData("rms"))
        _wait(lambda: any(
            status.event_type == StatusEventType.CONFIG_UPDATED
            and status.source_role == ProcessRole.P2_EMG
            and status.payload.get("latest_epoch", {}).get("config_snapshot", {}).get(
                "rectify_mode"
            ) == "rms"
            for status in observed
        ))
        task.mode.setCurrentIndex(task.mode.findData("discrete"))
        task.subject_id.setText("S009-Mock")
        task.hand_side.setCurrentIndex(task.hand_side.findData("left"))
        task.trial_count.setValue(3)
        task.strategy.setCurrentIndex(task.strategy.findData("sequential"))
        task.generate_button.click()
        assert task.trial_list.swap_rows(0, 2)
        task.start_button.click()
        core = (device.sample_rate, device.target_sample_rate,
                device.max_interp_gap, device.reorder_window, processing.rectify)
        assert all(not control.isEnabled() for control in core)
        _wait(task.stop_button.isEnabled)
        started = next(status for status in observed if status.source_role == ProcessRole.P2_EMG
                       and status.event_type == StatusEventType.SESSION_STARTED)
        assert started.payload["sample_rate_hz"] == 1500
        assert started.payload["resampling_quality"]["target_sample_rate_hz"] == 750
        assert started.payload["filter_epochs"][0]["config_snapshot"]["fs"] == 750
        _wait(lambda: bool(list((tmp_path / "sessions").glob("*.zip"))))
        _wait(task.start_button.isEnabled)
        with ZipFile(next((tmp_path / "sessions").glob("*.zip"))) as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
            assert manifest["mode"] == "discrete"
            assert manifest["subject_id"] == "S009-Mock"
            assert manifest["hand_side"] == "left"
            streams = {f["stream"]: f for f in manifest["files"]}
            assert manifest["sample_rate_hz"] == streams["emg"]["sample_rate_hz"] == 750
            assert streams["emg_raw"]["sample_rate_hz"] == 1500
            assert manifest["resampling"]["max_interp_gap_ms"] == 4.5
            epochs = json.loads(bundle.read("quality.json"))["filter_epochs"]
            stopped = next(status for status in observed if status.source_role == ProcessRole.P2_EMG
                           and status.event_type == StatusEventType.SESSION_STOPPED)
            assert epochs == json.loads(json.dumps(stopped.payload["filter_epochs"]))
            assert epochs[-1]["config_snapshot"]["rectify_mode"] == "rms"
            for key in ("emg", "emg_raw", "emg_timing"):
                descriptor = streams[key]
                assert descriptor["rows"] == len(bundle.read(descriptor["path"]).splitlines()) - 1
            assert streams["emg_raw"]["rows"] == streams["emg_timing"]["rows"]
            assert streams["emg_raw"]["rows"] > streams["emg"]["rows"] > 0
            assert "events.csv" in bundle.namelist()
        snapshots = [
            status.payload.get("discrete_snapshot", {})
            for status in observed if status.source_role == ProcessRole.P3_VISION
        ]
        first_trial = next(snap["current_trial"] for snap in snapshots if snap.get("current_trial"))
        assert first_trial["gesture_name"] == "前"

        assert all(control.isEnabled() for control in core)
        # Switch to 1:1 slot-direct grid (1500 Hz -> 1500 Hz) for continuous run.
        device.target_sample_rate.spinbox.setValue(1500)
        assert window.waveform_monitor.sample_rate_hz == 1500
        task.mode.setCurrentIndex(task.mode.findData("continuous"))
        window.camera_panel.record.setChecked(True)
        window.camera_panel.backfill.setChecked(True)
        _wait(task.start_button.isEnabled)
        task.start_button.click()
        _wait(task.stop_button.isEnabled)
        _wait(lambda: window.emg_quality.arrival_hz is not None
              and "网格 1500 Hz" in window.emg_quality.text())
        assert window.emg_badge.text().endswith(window.emg_quality.arrival_text)
        _wait(lambda: any(
            status.source_role == ProcessRole.P3_VISION
            and status.payload.get("collection_mode") == "continuous"
            and status.payload.get("video_recording", {}).get("written_frames", 0) > 5
            for status in observed if status.payload.get("video_recording")
        ))
        task.stop_button.click()
        assert not device.target_sample_rate.isEnabled()
        _wait(lambda: len(list((tmp_path / "sessions").glob("*.zip"))) == 2)
        _wait(task.start_button.isEnabled)
        for artifact in (tmp_path / "sessions").glob("*.zip"):
            with ZipFile(artifact) as bundle:
                manifest = json.loads(bundle.read("manifest.json"))
                if manifest["mode"] != "continuous":
                    continue
                assert manifest["sample_rate_hz"] == manifest["hardware_sample_rate_hz"] == 1500
                assert manifest["resampling"]["enabled"] is True
                quality = json.loads(bundle.read("quality.json"))
                assert quality["filter_epochs"][0]["config_snapshot"]["fs"] == 1500
                assert quality["offline_backfill_applied"]
                assert quality["offline_backfill"]["inferred_frames"] >= 6
                assert len(bundle.read("hand_landmarks.csv").splitlines()) >= 6
                break
        else:
            raise AssertionError("Continuous session bundle was not written")
        _wait(lambda: AppConfig.load_json(tmp_path / "settings.json").vision.record_raw_video)
        saved = AppConfig.load_json(tmp_path / "settings.json").emg
        assert saved.rectify_mode == "rms" and saved.resampler.enabled
        assert saved.resampler.target_sample_rate_hz == 1500
        assert saved.resampler.max_interp_gap_ms == 4.5
        _wait(
            lambda: window.emg_quality.is_preview
            and window.emg_quality.arrival_hz is not None
        )
        device.connect_button.click()
        _wait(lambda: device.connect_button.text() == "连接")
        assert window.emg_quality.arrival_text == "待采集"
    finally:
        window.close()
        _wait(lambda: not window.isVisible(), timeout=20)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()
    assert mp.active_children() == []
