"""Pure-V5 power-cycle recovery and device NACKs must not leave a half-started workbench."""

from __future__ import annotations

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
from emg_client.emg.contracts import BleConstants, BleDeviceConfig, V5ErrCode, V5Opcode
from emg_client.emg.mock_source import MockEmgSource
from emg_client.processes.p2_emg import P2EmgRuntime


class RejectingTransport(SimulatedBleGattTransport):
    @property
    def reject_start(self) -> bool:
        return V5Opcode.START_STREAM in self.reject_opcodes

    @reject_start.setter
    def reject_start(self, enabled: bool) -> None:
        if enabled:
            self.reject_opcodes[V5Opcode.START_STREAM] = V5ErrCode.HW_NOT_READY
        else:
            self.reject_opcodes.pop(V5Opcode.START_STREAM, None)


def runtime_at(tmp_path):
    clock, transport = VirtualClock(), RejectingTransport()
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(tick_unit="us", handshake_timeout_ms=100),
    )
    source.connect()
    statuses = queue.Queue()
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.reorder_window_seconds = 0.0  # Immediate rejection/retry tests.
    runtime = P2EmgRuntime(
        cfg, queue.Queue(), statuses, source=source, emg_data_queue=queue.Queue()
    )
    return runtime, source, transport, statuses


def _drain_until(q: queue.Queue, target_type: Event) -> StatusEvent:
    seen = []
    while not q.empty():
        ev = q.get_nowait()
        seen.append(ev.event_type)
        if ev.event_type == target_type:
            return ev
    raise AssertionError(f"Expected {target_type}, saw {seen}")


def test_recovery_rejection_saves_received_samples_and_error_in_the_real_bundle(tmp_path):
    from zipfile import ZipFile

    from emg_client.processes.p4_storage import P4StorageRuntime

    runtime, source, transport, statuses = runtime_at(tmp_path)
    storage_status = queue.Queue()
    storage = P4StorageRuntime(
        runtime.config, queue.Queue(), storage_status, emg_data_queue=runtime._emg_data_queue
    )
    start = {
        "session_id": "keep-before-rejection",
        "collection_mode": "emg_only",
        "emg_only_auto_resume_on_disconnect": True,
    }
    pkt_n = BleConstants.FAD3_DEFAULT_MAX_N
    try:
        storage.handle_command(
            ControlCommand(Command.START_SESSION, Role.P4_STORAGE, "storage-start", start)
        )
        assert storage_status.get_nowait().event_type == Event.SESSION_STARTED
        runtime.handle_command(
            ControlCommand(Command.START_SESSION, Role.P2_EMG, "start", start)
        )
        assert statuses.get_nowait().event_type == Event.SESSION_STARTED
        packets = MockEmgSource(
            sample_rate_hz=runtime.config.emg.sample_rate_hz,
            tick_unit="us",
            stream_id=source.active_stream_id,
        )
        for _ in range(3):
            transport.push_fad3_packet(packets.build_next_fad3_packet(pkt_n))
        runtime.acquire_and_process_once(0)
        transport.simulate_unexpected_disconnect()
        transport.reject_start = True
        # Step 1: detect disconnect -> enter emg_only reconnecting state
        runtime.acquire_and_process_once(0)
        # Step 2: attempt reconnect -> START_STREAM rejected -> safe session closure
        runtime.acquire_and_process_once(0)
        stopped_ev = _drain_until(statuses, Event.SESSION_STOPPED)
        stopped = stopped_ev.payload
        assert not runtime.session_active
        storage.handle_command(
            ControlCommand(
                Command.STOP_SESSION,
                Role.P4_STORAGE,
                "save",
                {
                    "abort_session": False,
                    "emg_quality_metrics": stopped["quality_metrics"],
                    "filter_epochs": stopped["filter_epochs"],
                    "tail_integrity": stopped["tail_integrity"],
                },
            )
        )
        saved = storage_status.get_nowait()
        assert saved.event_type == Event.SESSION_STOPPED
        with ZipFile(saved.payload["bundle_summary"]["zip_path"]) as bundle:
            quality = json.loads(bundle.read("quality.json"))
            assert quality["emg_raw_rows_written"] == 3 * pkt_n
            assert quality["emg_rows_written"] == stopped["standardized_rows"] == 3 * pkt_n
            assert quality["tail_integrity"] == "unknown"
            assert stopped["resume_rejected"] is True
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
        assert "HW_NOT_READY" in failed.payload["error"]
        assert failed.payload["diagnostic_write_error"]
        assert "diagnostic_path" not in failed.payload
        assert not source.connection_requested and not runtime.session_active
    finally:
        source.disconnect()


@pytest.mark.parametrize("during_active_recovery", [False, True])
def test_power_cycle_start_rejection_is_terminal_and_manual_retry_can_succeed(
    tmp_path, during_active_recovery
):
    runtime, source, transport, statuses = runtime_at(tmp_path)
    pkt_n = BleConstants.FAD3_DEFAULT_MAX_N
    try:
        start_payload = (
            {
                "session_id": "first",
                "collection_mode": "emg_only",
                "emg_only_auto_resume_on_disconnect": True,
            }
            if during_active_recovery
            else {"session_id": "first"}
        )
        runtime.handle_command(
            ControlCommand(Command.START_SESSION, Role.P2_EMG, "first", start_payload)
        )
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
            runtime.acquire_and_process_once(0)
            stopped = _drain_until(statuses, Event.SESSION_STOPPED).payload
            assert stopped["resume_rejected"] is True
            assert not runtime.session_active and not source.is_streaming
        else:
            runtime.handle_command(
                ControlCommand(Command.START_SESSION, Role.P2_EMG, "again", {"session_id": "again"})
            )
            failed = statuses.get_nowait()
            assert failed.event_type == Event.ERROR
            assert failed.payload["is_connected"] is False
            assert failed.payload["connection_requested"] is False
            assert not runtime.session_active and not source.is_streaming
            assert failed.payload["device_response"]["err_code"] == int(V5ErrCode.HW_NOT_READY)
            assert failed.payload["session_terminal"] is True
            assert "腕带" in failed.payload["user_message"]
            report = json.loads(Path(failed.payload["diagnostic_path"]).read_text())
            assert report["device_response"] == failed.payload["device_response"]
            assert report["session_id"] == "again"
            assert "HW_NOT_READY" in report["traceback"]
            connects, opcodes = transport.connect_call_count, len(transport.written_opcodes)
            for _ in range(3):
                runtime.maintain_idle_connection()
            assert (transport.connect_call_count, len(transport.written_opcodes)) == (
                connects,
                opcodes,
            )
            runtime.handle_command(ControlCommand(Command.STOP_SESSION, Role.P2_EMG, "cleanup"))
            assert statuses.get_nowait().payload["quality_metrics"]["session_errors"]
        transport.reject_start = False
        if not source.is_connected:
            source.connect()  # operator reconnects after device recovery
        runtime.handle_command(
            ControlCommand(Command.START_SESSION, Role.P2_EMG, "retry", {"session_id": "retry"})
        )
        assert _drain_until(statuses, Event.SESSION_STARTED).event_type == Event.SESSION_STARTED
        assert runtime.session_active and source.is_streaming
        packets = MockEmgSource(tick_unit="us", stream_id=source.active_stream_id)
        transport.push_fad3_packet(packets.build_next_fad3_packet(pkt_n))
        batch = runtime.acquire_and_process_once(0)
        assert batch is not None and batch.sample_count == pkt_n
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

    supervisor = SimpleNamespace(
        enable_gui_streams=False, send_command=send, preview_ready_event=None
    )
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
    workbench, state
):
    window, controller, sent = workbench
    controller._state = state
    controller._session = {"session_id": "current"}
    window.cloud_upload_manager.set_collection_active(True)
    if state == "starting":
        controller._pending["start"] = Command.START_SESSION
    controller.handle_status(
        StatusEvent(
            Event.ERROR,
            Role.P2_EMG,
            1,
            correlation_id="start",
            payload={
                "error": "raw protocol traceback",
                "user_message": "腕带拒绝启动：HW_NOT_READY",
                "session_terminal": True,
                "session_id": "current",
                "is_connected": False,
                "connection_requested": False,
                "source_kind": "ble",
            },
        )
    )
    assert controller._state == "stopping"
    assert "腕带拒绝启动" in window.notice.text()
    assert not window.ble_panel.connection_ready
    assert [row[:2] for row in sent] == [
        (Role.P2_EMG, Command.STOP_SESSION),
        (Role.P3_VISION, Command.STOP_SESSION),
    ]
    for i, role in enumerate((Role.P2_EMG, Role.P3_VISION), 1):
        controller.handle_status(
            StatusEvent(Event.SESSION_STOPPED, role, 1, correlation_id=str(i), payload={})
        )
    assert sent[-1][:2] == (Role.P4_STORAGE, Command.STOP_SESSION)
    assert sent[-1][2]["abort_session"] is (state == "starting")
    controller.handle_status(
        StatusEvent(Event.SESSION_STOPPED, Role.P4_STORAGE, 1, correlation_id="3", payload={})
    )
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
        for mode, label in [("full_wave", "全波整流"), ("rms", "RMS"), ("none", "最终滤波输出")]:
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
        assert "原始" in monitor.processing_label.text()
    finally:
        dialog.close()
