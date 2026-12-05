"""S023 controls, accepted telemetry, and real controller/four-process round trips."""

from __future__ import annotations

import multiprocessing as mp
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtTest import QTest

from emg_client.acceptance.evidence import inspect_bundle
from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEvent
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.processes.supervisor import ProcessSupervisor
from tests.test_v112_emg_live_preview import _qapp, _wait_qt


@pytest.fixture
def workbench(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = _qapp()
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.emg.tick_unit = "us"
    window = EmgMainWindow(cfg)
    window.show()
    app.processEvents()
    yield window
    window.close()
    _wait_qt(lambda: not window.isVisible(), timeout=20)
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0, 2.0, 5.0])
def test_window_controls_and_settings_round_trip(workbench, tmp_path, value):
    panel = workbench.ble_panel
    assert panel.reorder_window.value() == 1.0
    assert panel.reorder_window.spinbox.singleStep() == 0.1
    panel.reorder_window.spinbox.setValue(value)
    assert panel.config.reorder_window_seconds == value
    assert panel.reorder_window.slider.value() == round(value * 10)
    path = tmp_path / "settings.json"
    workbench.config.save_json(path)
    restored = AppConfig.load_json(path)
    assert restored.emg.reorder_window_seconds == value
    from emg_client.gui.panels.devices import BleDevicePanel
    reloaded = BleDevicePanel(restored.emg)
    assert reloaded.reorder_window.value() == value
    reloaded.deleteLater()


def test_window_bounds_passthrough_lock_and_no_filter_refresh(workbench, monkeypatch):
    panel = workbench.ble_panel
    panel.resampling_enabled.setChecked(False)
    assert panel.reorder_window.isEnabled()
    refresh = Mock()
    monkeypatch.setattr(workbench.processing_panel, "refresh_sampling", refresh)
    filter_before = asdict(panel.config)
    panel.reorder_window.spinbox.setValue(-1)
    assert panel.config.reorder_window_seconds == 0
    panel.reorder_window.spinbox.setValue(8)
    assert panel.config.reorder_window_seconds == 5
    assert asdict(replace(panel.config, reorder_window_seconds=1)) == filter_before
    refresh.assert_not_called()
    panel.set_locked(True)
    assert not panel.reorder_window.isEnabled()
    assert panel.reorder_window.toolTip() == panel.lock_hint.text()
    QTest.keyClick(panel.reorder_window.spinbox, Qt.Key.Key_Down)
    assert panel.config.reorder_window_seconds == 5
    panel.set_locked(False)
    assert panel.reorder_window.isEnabled()
    assert not panel.reorder_window.toolTip()


def test_coarse_ms_limit_tracks_hardware_rate_and_tick_unit(workbench):
    panel = workbench.ble_panel
    panel.sample_rate.spinbox.setValue(2000)
    assert panel.reorder_limit_hint.isHidden()
    panel.tick_unit.setCurrentIndex(panel.tick_unit.findData("ms"))
    assert not panel.reorder_limit_hint.isHidden()
    assert "同毫秒多帧" in panel.reorder_limit_hint.label.text()
    assert "µs" in panel.reorder_limit_hint.label.text()
    assert panel.reorder_window.isEnabled()
    panel.sample_rate.spinbox.setValue(1000)
    assert panel.reorder_limit_hint.isHidden()
    panel.sample_rate.spinbox.setValue(4000)
    assert not panel.reorder_limit_hint.isHidden()
    panel.tick_unit.setCurrentIndex(panel.tick_unit.findData("us"))
    assert panel.reorder_limit_hint.isHidden()


def _telemetry(**overrides):
    return {
        "source_kind": "mock", "preview_active": True, "session_active": False,
        "session_id": None,
        "resampling_quality": {"instant_rate_hz": 1000},
        "reorder_quality": {
            "reorder_mode": "active", "reorder_window_seconds": 1.0,
            "buffer_capacity_samples": 2628, "pending_samples": 1000,
            "duplicate_skipped_count": 2400, "backfilled_samples_count": 80,
            "max_backfill_lateness_ms": 750.5, "late_dropped_count": 0,
            "buffer_overflow_evicted_count": 0, "future_outlier_dropped_count": 0,
        },
        **overrides,
    }


@pytest.mark.parametrize("event", [Event.EMG_QUALITY, Event.HEARTBEAT])
def test_accepted_sparse_and_full_diagnostics_preserve_connection(workbench, event):
    supervisor = ProcessSupervisor(AppConfig.from_dict(workbench.config.to_dict()))
    controller = WorkbenchController(workbench, supervisor, None)
    panel = workbench.ble_panel
    controller._emg_preview_active = True
    panel.update_status({
        "source_kind": "mock", "is_connected": True, "is_streaming": True,
        "preview_active": True, "quality_metrics": {"non_positive_tick_count": 2},
        "sample_accounting": {"drop_overflow": 3},
    })
    payload = _telemetry()
    if event == Event.HEARTBEAT:
        payload.update(is_connected=True, is_streaming=True,
                       quality_metrics={"non_positive_tick_count": 2, "malformed_packets": 4},
                       sample_accounting={"drop_overflow": 3})
    controller.handle_status(StatusEvent(event, Role.P2_EMG, pid=123, payload=payload))
    assert panel.connection_ready and panel._connected
    assert panel.summary.text() == "预览中"
    assert panel.connect_button.text() == "断开"
    assert panel.ticks.text().endswith(" 2")
    assert panel.drops.text().endswith(" 3")
    assert panel.reorder_metrics["duplicate_skipped_count"].text() == "2400"
    assert panel.reorder_metrics["backfilled_samples_count"].text() == "80"
    assert panel.reorder_metrics["max_backfill_lateness_ms"].text() == "750.5 ms"
    assert all(badge.property("tone") == "neutral" for badge in panel.reorder_metrics.values())
    assert workbench.emg_quality.arrival_text == "1000 Hz"
    if event == Event.EMG_QUALITY:
        assert not workbench.drop_badge.isVisible()
    payload["reorder_quality"].update(late_dropped_count=3, buffer_overflow_evicted_count=1,
                                      future_outlier_dropped_count=2)
    controller.handle_status(StatusEvent(Event.EMG_QUALITY, Role.P2_EMG, pid=123, payload=payload))
    for key in ("late_dropped_count", "buffer_overflow_evicted_count",
                "future_outlier_dropped_count"):
        assert panel.reorder_metrics[key].property("tone") == "warning"
    assert panel.reorder_metrics["backfilled_samples_count"].property("tone") == "neutral"
    panel.source.setCurrentIndex(panel.source.findData("ble"))
    assert all(b.text() == "—" for b in panel.reorder_metrics.values())


@pytest.mark.parametrize("event", [Event.EMG_QUALITY, Event.HEARTBEAT])
@pytest.mark.parametrize("invalid", ["session", "source", "preview", "debounce", "request"])
def test_diagnostics_reject_stale_session_source_and_pending_preview(workbench, invalid, event):
    controller = WorkbenchController(
        workbench, ProcessSupervisor(AppConfig.from_dict(workbench.config.to_dict())), None,
    )
    controller._emg_preview_active = True
    controller.handle_status(StatusEvent(
        Event.EMG_QUALITY, Role.P2_EMG, pid=123, payload=_telemetry(),
    ))
    payload = _telemetry()
    payload["reorder_quality"]["duplicate_skipped_count"] = 9999
    if invalid in ("session", "preview"):
        controller._state = "active"
        controller._session = {"session_id": "current"}
        if invalid == "session":
            payload.update(session_active=True, preview_active=False, session_id="old")
    elif invalid == "source":
        payload["source_kind"] = "ble"
    elif invalid == "debounce":
        controller._emg_sampling_timer.start()
    else:
        controller._emg_preview_request = "refresh-in-flight"
    if event == Event.HEARTBEAT:
        payload.update(is_connected=True, is_streaming=True)
    controller.handle_status(StatusEvent(event, Role.P2_EMG, pid=123, payload=payload))
    assert workbench.ble_panel.reorder_metrics["duplicate_skipped_count"].text() == "2400"
    controller._state = "idle"
    controller._emg_sampling_timer.stop()


@pytest.mark.parametrize("identity", ["current", "old-session", "unmatched-request"])
def test_stop_proof_refreshes_final_flush_diagnostics(workbench, identity):
    controller = WorkbenchController(
        workbench, ProcessSupervisor(AppConfig.from_dict(workbench.config.to_dict())), None,
    )
    controller._state = "stopping"
    controller._session = {"session_id": "current", "require_stop_proof": True}
    controller._pending["stop"] = Command.STOP_SESSION
    workbench.ble_panel.update_quality(_telemetry())
    payload = _telemetry(preview_active=True, session_active=False,
                         session_id="old" if identity == "old-session" else "current")
    payload["reorder_quality"].update(pending_samples=0, late_dropped_count=4)
    try:
        controller.handle_status(StatusEvent(
            Event.SESSION_STOPPED, Role.P2_EMG, pid=123,
            correlation_id="unknown" if identity == "unmatched-request" else "stop",
            payload=payload,
        ))
        metric = workbench.ble_panel.reorder_metrics["late_dropped_count"]
        assert metric.text() == ("4" if identity == "current" else "0")
        if identity == "current":
            assert "缓冲 0 /" in workbench.ble_panel.reorder_status.text()
    finally:
        controller._state = "idle"


@pytest.mark.parametrize("window_seconds", [0.0, 1.0])
def test_four_process_window_refresh_capture_stop_and_zip(tmp_path, monkeypatch, window_seconds):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = _qapp()
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.emg.tick_unit = "us"
    cfg.emg.reorder_window_seconds = 1.0 - window_seconds
    cfg.vision.width, cfg.vision.height, cfg.vision.target_fps = 64, 48, 30
    cfg.vision.shm_preview_name = f"emg_s023_{uuid.uuid4().hex}"
    main = EmgMainWindow(cfg)
    supervisor = ProcessSupervisor(AppConfig.from_dict(cfg.to_dict()))
    settings = tmp_path / "settings.json"
    controller = WorkbenchController(main, supervisor, settings)
    observed = []
    controller.status_received.connect(observed.append)
    main.show()
    controller.start()
    try:
        _wait_qt(lambda: main.waveform_monitor.sample_count >= 100
                 and main.emg_quality.arrival_text.endswith(" Hz"))
        assert controller._state == "idle"
        assert main.ble_panel.summary.text() == "预览中"
        assert not list((tmp_path / "sessions").glob("*.zip"))
        assert not any(e.event_type == Event.SESSION_STARTED for e in observed)
        assert len({w.process.pid for w in supervisor.workers.values()}) == 3

        # A burst of UI edits produces one preview refresh and an atomic settings save.
        sends = []
        original_send = supervisor.send_command

        def send(role, kind, payload=None, **kwargs):
            sends.append((role, kind, payload))
            return original_send(role, kind, payload, **kwargs)

        monkeypatch.setattr(supervisor, "send_command", send)
        main.ble_panel.reorder_window.spinbox.setValue(2.0)
        main.ble_panel.reorder_window.spinbox.setValue(0.5)
        main.ble_panel.reorder_window.spinbox.setValue(window_seconds)
        assert controller._emg_sampling_timer.isActive()
        assert not sends
        _wait_qt(lambda: not controller._emg_sampling_timer.isActive()
                 and controller._emg_preview_request is None)
        refreshes = [s for s in sends if s[:2] == (Role.P2_EMG, Command.CONFIGURE_DEVICE)]
        assert len(refreshes) == 1
        assert refreshes[0][2]["emg_config"]["reorder_window_seconds"] == window_seconds
        assert not any(s[1] == Command.UPDATE_CONFIG for s in sends)
        _wait_qt(lambda: any(
            e.source_role == Role.P2_EMG and e.payload.get("preview_active")
            and e.payload.get("reorder_quality", {}).get("reorder_window_seconds") == window_seconds
            for e in observed
        ))
        _wait_qt(lambda: settings.exists()
                 and AppConfig.load_json(settings).emg.reorder_window_seconds == window_seconds)
        assert AppConfig.load_json(settings).emg.reorder_window_seconds == window_seconds
        _wait_qt(main.task_panel.start_button.isEnabled)
        main.task_panel.start_button.click()
        _wait_qt(lambda: controller._state == "active")
        session = controller._session["session_id"]
        started = next(e for e in observed if e.event_type == Event.SESSION_STARTED
                       and e.source_role == Role.P2_EMG and e.payload["session_id"] == session)
        assert started.payload["seamless_from_preview"] is True
        assert not main.ble_panel.reorder_window.isEnabled()

        def session_telemetry():
            return [e.payload for e in observed if e.source_role == Role.P2_EMG
                    and e.payload.get("session_id") == session
                    and e.event_type in (Event.HEARTBEAT, Event.EMG_QUALITY)]

        _wait_qt(lambda: any(p.get("reorder_quality", {}).get("unique_samples_accepted", 0)
                            >= 1500 for p in session_telemetry()))
        assert main.waveform_monitor.sample_count > 0
        if window_seconds == 1.0:
            assert any(p.get("resampling_quality", {}).get("instant_rate_hz", 0)
                       and p["reorder_quality"]["emitted_samples"] == 0
                       for p in session_telemetry())
        main.task_panel.stop_button.click()
        _wait_qt(lambda: controller._state == "idle", timeout=20)
        stops = {e.source_role: e.payload for e in observed if e.event_type == Event.SESSION_STOPPED
                 and e.payload.get("session_id") == session}
        terminal = stops[Role.P2_EMG]
        path = Path(stops[Role.P4_STORAGE]["bundle_summary"]["zip_path"])
        report = inspect_bundle(path, expected_emg=cfg.emg)
        assert all(report["checks"].values()), report["check_errors"]
        quality, manifest = report["quality"], report["manifest"]
        reorder = quality["reorder_quality"]
        assert reorder == terminal["reorder_quality"]
        assert reorder["pending_samples"] == 0
        assert reorder["unique_samples_accepted"] == reorder["emitted_samples"]
        assert reorder["emitted_samples"] == quality["emg_raw_rows_written"]
        assert quality["emg_raw_rows_written"] == terminal["sample_accounting"]["enqueued"]
        assert quality["emg_rows_written"] == terminal["standardized_rows"]
        assert manifest["reorder_window_seconds"] == reorder["reorder_window_seconds"]
        assert reorder["reorder_window_seconds"] == window_seconds
        assert manifest["reorder_mode"] == ("active" if window_seconds else "zero_delay_dedup")
        assert all(reorder[key] == 0 for key in (
            "late_dropped_count", "buffer_overflow_evicted_count", "future_outlier_dropped_count",
        ))
        assert quality["cross_stream_alignment"]["valid"]
        assert quality["cross_stream_alignment"]["anchor_regressions"] == 0
        assert terminal["preview_active"]
        _wait_qt(lambda: main.ble_panel.summary.text() == "预览中"
                 and main.ble_panel.reorder_window.isEnabled())
        sample_count = main.waveform_monitor.sample_count
        _wait_qt(lambda: main.waveform_monitor.sample_count > sample_count)
        assert len(list((tmp_path / "sessions").glob("*.zip"))) == 1
    finally:
        main.close()
        _wait_qt(lambda: not main.isVisible(), timeout=20)
        main.deleteLater()
        QCoreApplication.sendPostedEvents(main, QEvent.Type.DeferredDelete)
        app.processEvents()
    assert mp.active_children() == []
