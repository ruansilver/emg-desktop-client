"""Power-cycle recovery and device NACKs must not leave a half-started workbench."""

import json
import queue
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_client.acceptance.ble import VirtualClock
from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand, StatusEvent
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.emg.ble_source import BleakEmgSource, SimulatedBleGattTransport
from emg_client.emg.contracts import BleDeviceConfig
from emg_client.emg.mock_source import MockEmgSource
from emg_client.processes.p2_emg import P2EmgRuntime


class RejectingTransport(SimulatedBleGattTransport):
    reject_start = False

    def write_fad1(self, payload, **kwargs):
        command = json.loads(payload)
        rejecting = self.reject_start and command["cmd"] == 3
        self.auto_ack_fad2 = not rejecting
        super().write_fad1(payload, **kwargs)
        self.auto_ack_fad2 = True
        if rejecting:
            self._fad2_cb(json.dumps({
                "cmd": 3, "req": 201, "status": "fail", "ok": 0,
                "data": "", "error": "RHS2116 unavailable",
            }).encode())


def runtime_at(tmp_path):
    clock, transport = VirtualClock(), RejectingTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", clock_fn=clock.now, sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(tick_unit="us", handshake_timeout_ms=100),
    )
    source.connect()
    statuses = queue.Queue()
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.reorder_window_seconds = 0.0  # This fixture tests immediate rejection/retry.
    runtime = P2EmgRuntime(cfg, queue.Queue(), statuses,
                           source=source, emg_data_queue=queue.Queue())
    return runtime, source, transport, statuses


def test_recovery_rejection_saves_received_samples_and_error_in_the_real_bundle(tmp_path):
    from zipfile import ZipFile

    from emg_client.processes.p4_storage import P4StorageRuntime

    runtime, source, transport, statuses = runtime_at(tmp_path)
    storage_status = queue.Queue()
    storage = P4StorageRuntime(runtime.config, queue.Queue(), storage_status,
                               emg_data_queue=runtime._emg_data_queue)
    start = {"session_id": "keep-before-rejection"}
    try:
        storage.handle_command(ControlCommand(Command.START_SESSION, Role.P4_STORAGE,
                                              "storage-start", start))
        assert storage_status.get_nowait().event_type == Event.SESSION_STARTED
        runtime.handle_command(ControlCommand(Command.START_SESSION, Role.P2_EMG, "start", start))
        statuses.get_nowait()
        packets = MockEmgSource(sample_rate_hz=runtime.config.emg.sample_rate_hz, tick_unit="us")
        for _ in range(3):
            transport.push_fad3_packet(packets.build_next_fad3_packet())
        runtime.acquire_and_process_once(0)
        transport.simulate_unexpected_disconnect()
        transport.reject_start = True
        runtime.acquire_and_process_once(0)
        assert statuses.get_nowait().event_type == Event.ERROR
        runtime.handle_command(ControlCommand(Command.STOP_SESSION, Role.P2_EMG, "stop"))
        stopped = statuses.get_nowait().payload
        storage.handle_command(ControlCommand(Command.STOP_SESSION, Role.P4_STORAGE, "save", {
            "abort_session": False, "emg_quality_metrics": stopped["quality_metrics"],
            "filter_epochs": stopped["filter_epochs"],
        }))
        saved = storage_status.get_nowait()
        assert saved.event_type == Event.SESSION_STOPPED
        with ZipFile(saved.payload["bundle_summary"]["zip_path"]) as bundle:
            quality = json.loads(bundle.read("quality.json"))
            assert quality["emg_raw_rows_written"] == 30
            assert quality["emg_rows_written"] == stopped["standardized_rows"] == 15
            errors = quality["emg_quality_metrics"]["session_errors"]
            assert "RHS2116 unavailable" in json.dumps(errors)
    finally:
        source.disconnect()


def test_report_write_failure_still_delivers_original_error_and_stopped_state(tmp_path):
    runtime, source, transport, statuses = runtime_at(tmp_path)
    (tmp_path / "diagnostics").write_text("blocked path")
    transport.reject_start = True
    try:
        runtime.handle_command(ControlCommand(Command.START_SESSION, Role.P2_EMG, "start"))
        failed = statuses.get_nowait()
        assert failed.event_type == Event.ERROR
        assert "RHS2116 unavailable" in failed.payload["error"]
        assert failed.payload["diagnostic_write_error"]
        assert "diagnostic_path" not in failed.payload
        assert not source.connection_requested and not runtime.session_active
    finally:
        source.disconnect()


@pytest.mark.parametrize("during_active_recovery", [False, True])
def test_power_cycle_start_rejection_is_terminal_and_manual_retry_can_succeed(
    tmp_path, during_active_recovery,
):
    runtime, source, transport, statuses = runtime_at(tmp_path)
    try:
        runtime.handle_command(ControlCommand(Command.START_SESSION, Role.P2_EMG, "first",
                                              {"session_id": "first"}))
        assert statuses.get_nowait().event_type == Event.SESSION_STARTED
        if not during_active_recovery:
            runtime.handle_command(ControlCommand(Command.STOP_SESSION, Role.P2_EMG, "stop"))
            statuses.get_nowait()
        transport.simulate_unexpected_disconnect()
        if not during_active_recovery:
            runtime.maintain_idle_connection()
            assert source.is_connected
        transport.reject_start = True
        if during_active_recovery:
            runtime.acquire_and_process_once(0)
        else:
            runtime.handle_command(ControlCommand(Command.START_SESSION, Role.P2_EMG, "again",
                                                  {"session_id": "again"}))
        failed = statuses.get_nowait()
        assert failed.event_type == Event.ERROR
        assert failed.payload["is_connected"] is False
        assert failed.payload["connection_requested"] is False
        assert not runtime.session_active and not source.is_streaming
        assert failed.payload["device_response"]["error"] == "RHS2116 unavailable"
        assert failed.payload["session_terminal"] is True
        assert "腕带" in failed.payload["user_message"]
        report = json.loads(Path(failed.payload["diagnostic_path"]).read_text())
        assert report["device_response"] == failed.payload["device_response"]
        assert report["session_id"] == ("first" if during_active_recovery else "again")
        assert "RHS2116 unavailable" in report["traceback"]
        connects, commands = transport.connect_call_count, len(transport.written_commands)
        for _ in range(3):
            runtime.maintain_idle_connection()
        assert (transport.connect_call_count, len(transport.written_commands)) == (
            connects, commands,
        )
        runtime.handle_command(ControlCommand(Command.STOP_SESSION, Role.P2_EMG, "cleanup"))
        assert statuses.get_nowait().payload["quality_metrics"]["session_errors"]
        transport.reject_start = False
        source.connect()  # operator reconnects after device recovery
        runtime.handle_command(ControlCommand(Command.START_SESSION, Role.P2_EMG, "retry",
                                              {"session_id": "retry"}))
        assert statuses.get_nowait().event_type == Event.SESSION_STARTED
        assert runtime.session_active and source.is_streaming
        transport.push_fad3_packet(MockEmgSource(tick_unit="us").build_next_fad3_packet())
        assert runtime.acquire_and_process_once(0).sample_count == 10
        assert not runtime.build_telemetry_payload()["quality_metrics"].get("session_errors")
    finally:
        source.disconnect()


@pytest.fixture
def workbench(tmp_path):
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.source_kind = "ble"
    cfg.emg.target_device_id = "AA:BB:CC:DD:EE:01"
    sent = []

    def send(role, kind, payload=None, **kwargs):
        sent.append((role, kind, payload))
        return str(len(sent))

    supervisor = SimpleNamespace(enable_gui_streams=False, send_command=send,
                                 preview_ready_event=None)
    window = EmgMainWindow(cfg)
    controller = WorkbenchController(window, supervisor, None, prepare_camera_on_start=False)
    controller._ready = True
    yield window, controller, sent
    controller._ready = False
    controller._state = "idle"
    controller._background.shutdown(wait=True)
    window.close()
    app.processEvents()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.mark.parametrize("state", ["starting", "active"])
def test_rejected_start_or_recovery_finishes_all_workers_and_preserves_active_data(
    workbench, state,
):
    window, controller, sent = workbench
    controller._state = state
    controller._session = {"session_id": "current"}
    window.cloud_upload_manager.set_collection_active(True)
    if state == "starting":
        controller._pending["start"] = Command.START_SESSION
    controller.handle_status(StatusEvent(Event.ERROR, Role.P2_EMG, 1, correlation_id="start",
        payload={"error": "raw protocol traceback",
                 "user_message": "腕带拒绝启动：RHS2116 unavailable",
                 "session_terminal": True, "session_id": "current",
                 "is_connected": False, "connection_requested": False, "source_kind": "ble"}))
    assert controller._state == "stopping"
    assert "腕带拒绝启动" in window.notice.text()
    assert not window.ble_panel.connection_ready
    assert [row[:2] for row in sent] == [
        (Role.P2_EMG, Command.STOP_SESSION), (Role.P3_VISION, Command.STOP_SESSION),
    ]
    for i, role in enumerate((Role.P2_EMG, Role.P3_VISION), 1):
        controller.handle_status(StatusEvent(Event.SESSION_STOPPED, role, 1,
                                             correlation_id=str(i), payload={}))
    assert sent[-1][:2] == (Role.P4_STORAGE, Command.STOP_SESSION)
    assert sent[-1][2]["abort_session"] is (state == "starting")
    controller.handle_status(StatusEvent(Event.SESSION_STOPPED, Role.P4_STORAGE, 1,
                                         correlation_id="3", payload={}))
    assert controller._state == "idle"
    assert window.ble_panel.connect_button.text() == "连接"
    assert not window.task_panel.start_button.isEnabled()


def test_idle_preview_resets_previous_streaming_label(workbench, monkeypatch):
    window, controller, _ = workbench
    window.camera_monitor.set_camera_state("streaming")
    window.camera_monitor.set_session_started(123)
    monkeypatch.setattr(controller._preview_bridge, "attach", lambda *a, **k: None)
    monkeypatch.setattr(controller._preview_bridge, "trigger", lambda: None)
    controller._attach_idle_preview({"shm_preview_name": "synthetic-test"})
    assert window.camera_monitor.camera_state == "waiting_frame"
    assert window.camera_monitor._session_started_mono_ns == 0


def test_waveform_names_rectification_and_keeps_raw_choice_and_zoom_in_sync(workbench):
    from emg_client.gui.app import EmgZoomDialog

    window, _, _ = workbench
    monitor = window.waveform_monitor
    dialog = EmgZoomDialog(monitor, window)
    try:
        for mode, label in [("full_wave", "全波整流"), ("rms", "RMS"), ("none", "滤波波形")]:
            window.processing_panel.rectify.setCurrentIndex(
                window.processing_panel.rectify.findData(mode)
            )
            assert label in monitor.mode_combo.currentText()
            assert label in dialog.monitor.mode_combo.currentText()
        monitor.set_display_mode("raw")
        window.processing_panel.rectify.setCurrentIndex(
            window.processing_panel.rectify.findData("full_wave")
        )
        assert monitor.mode_combo.currentData() == "raw"
        assert monitor.mode_combo.currentText() == "原始波形"
        assert "未滤波" in monitor.processing_label.text()
    finally:
        dialog.close()
