"""Short end-to-end coverage for the S011 multi-session workbench flow.

The long five-minute run is kept as an operator acceptance check in the S011
step document.  This test exercises the same normal GUI entry point with
short sessions so regressions are caught by the regular offline gate.
"""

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


def _bundle_paths(root: Path) -> list[Path]:
    return sorted(root.glob("*.zip"))


def test_s011_workbench_mode_matrix_hot_reload_and_clean_shutdown(tmp_path: Path) -> None:
    """Exercise continuous, fast discrete, fixed discrete, and continuous again."""

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    config = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    config.emg.sample_rate_hz = 2000
    config.vision.width = 64
    config.vision.height = 48
    config.vision.target_fps = 60
    config.vision.record_raw_video = True
    config.vision.offline_full_frame_backfill = True
    config.discrete.start_pause_sec = 0.05
    config.discrete.prepare_countdown_sec = 0.05
    config.discrete.action_window_sec = 0.2
    config.discrete.fast_transition_delay_sec = 0.05
    config.discrete.max_actions_per_session = 2

    window = EmgMainWindow(config)
    supervisor = ProcessSupervisor(AppConfig.from_dict(config.to_dict()))
    controller = WorkbenchController(window, supervisor, tmp_path / "settings.json")
    observed = []
    controller.status_received.connect(observed.append)
    window.show()
    controller.start()

    try:
        task = window.task_panel
        _wait(task.start_button.isEnabled)
        _wait(lambda: window.ble_panel.connect_button.text() == "断开")

        # Preview preprocessing hot-update (DEC-013 locks preprocessing during active recording).
        processing = window.processing_panel
        processing.rectify.setCurrentIndex(processing.rectify.findData("rms"))
        _wait(
            lambda: any(
                status.source_role == ProcessRole.P2_EMG
                and status.event_type == StatusEventType.CONFIG_UPDATED
                and status.payload.get("latest_epoch", {})
                .get("config_snapshot", {})
                .get("rectify_mode")
                == "rms"
                for status in observed
            )
        )

        # Continuous session with preprocessing locked during recording.
        task.mode.setCurrentIndex(task.mode.findData("continuous"))
        task.start_button.click()
        _wait(task.stop_button.isEnabled)
        assert not processing.rectify.isEnabled()
        QTest.qWait(250)
        task.stop_button.click()
        _wait(lambda: len(_bundle_paths(tmp_path / "sessions")) == 1)
        _wait(task.start_button.isEnabled)

        # Video is session-local.  Disable it before the discrete runs so the
        # mode matrix also proves the recorder does not leak into later ZIPs.
        window.camera_panel.record.setChecked(False)
        _wait(task.start_button.isEnabled)

        # Run both discrete sub-modes through the same controller entry point.
        for sub_mode in ("fast_transition", "fixed_window"):
            task.mode.setCurrentIndex(task.mode.findData("discrete"))
            task.sub_mode.setCurrentIndex(task.sub_mode.findData(sub_mode))
            task.trial_count.setValue(1)
            task.strategy.setCurrentIndex(task.strategy.findData("sequential"))
            task.generate_button.click()
            task.start_button.click()
            _wait(task.stop_button.isEnabled)
            _wait(
                lambda sub_mode=sub_mode: any(
                    status.source_role == ProcessRole.P3_VISION
                    and status.event_type == StatusEventType.SESSION_STARTED
                    and status.payload.get("collection_mode") == "discrete"
                    and status.payload.get("discrete_snapshot", {}).get("sub_mode")
                    == sub_mode
                    for status in observed
                )
            )
            QTest.qWait(250)
            task.stop_button.click()
            expected_bundles = 2 if sub_mode == "fast_transition" else 3
            _wait(
                lambda expected_bundles=expected_bundles: len(
                    _bundle_paths(tmp_path / "sessions")
                )
                == expected_bundles
            )
            _wait(task.start_button.isEnabled)

        # Return to continuous mode after both discrete sessions.
        task.mode.setCurrentIndex(task.mode.findData("continuous"))
        task.start_button.click()
        _wait(task.stop_button.isEnabled)
        QTest.qWait(250)
        task.stop_button.click()
        _wait(lambda: len(_bundle_paths(tmp_path / "sessions")) == 4)
        _wait(task.start_button.isEnabled)

        p2_heartbeats = [
            status.payload
            for status in observed
            if status.source_role == ProcessRole.P2_EMG
            and status.event_type == StatusEventType.HEARTBEAT
        ]
        p3_heartbeats = [
            status.payload
            for status in observed
            if status.source_role == ProcessRole.P3_VISION
            and status.event_type == StatusEventType.HEARTBEAT
        ]
        assert any(
            payload.get("data_accounting", {}).get("produced", 0) > 0
            for payload in p2_heartbeats
        )
        assert any(
            payload.get("diagnostics", {}).get("captured_frames", 0) > 0
            and payload.get("diagnostics", {}).get("inferred_frames", 0) > 0
            for payload in p3_heartbeats
        )

        bundles = _bundle_paths(tmp_path / "sessions")
        modes: list[str] = []
        video_bundles = 0
        for path in bundles:
            with ZipFile(path) as bundle:
                manifest = json.loads(bundle.read("manifest.json"))
                modes.append(manifest["mode"])
                quality = json.loads(bundle.read("quality.json"))
                assert len(bundle.read("emg.csv").splitlines()) > 2
                assert len(bundle.read("emg_raw.csv").splitlines()) > 2
                assert not any(
                    name.lower().endswith((".avi", ".mp4", ".mkv"))
                    for name in bundle.namelist()
                )
                for accounting in quality["queue_accounting"].values():
                    assert accounting["produced"] == (
                        accounting["enqueued"] + accounting["drop_overflow"]
                    )
                    assert accounting["enqueued"] >= accounting["consumed"]
                if manifest["mode"] == "discrete":
                    assert "events.csv" in bundle.namelist()
                else:
                    assert "hand_landmarks.csv" in bundle.namelist()
                    if quality["video_recording"] is not None:
                        video_bundles += 1
                        assert quality["offline_backfill_applied"] is True
                        assert quality["video_recording"]["embedded_in_zip"] is False
                        assert quality["offline_backfill"]["completed"] is True
        assert modes.count("continuous") == 2
        assert modes.count("discrete") == 2
        assert video_bundles == 1

        p3_stops = [
            status.payload
            for status in observed
            if status.source_role == ProcessRole.P3_VISION
            and status.event_type == StatusEventType.SESSION_STOPPED
        ]
        p4_stops = [
            status.payload
            for status in observed
            if status.source_role == ProcessRole.P4_STORAGE
            and status.event_type == StatusEventType.SESSION_STOPPED
        ]
        assert len(p3_stops) == 4
        assert len(p4_stops) == 4
        final_summary = p4_stops[-1]["bundle_summary"]
        with ZipFile(final_summary["zip_path"]) as final_bundle:
            final_quality = json.loads(final_bundle.read("quality.json"))
        final_p3_data = p3_stops[-1]["data_accounting"]
        final_p4_data = final_quality["queue_accounting"]["vision_frame_accounting"]
        assert final_p3_data["produced"] == (
            final_p3_data["enqueued"] + final_p3_data["drop_overflow"]
        )
        assert final_p3_data["produced"] == final_p4_data["produced"]
        assert final_p4_data["produced"] == final_p4_data["consumed"]
    finally:
        window.close()
        _wait(lambda: not window.isVisible(), timeout=20)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()

    assert mp.active_children() == []
