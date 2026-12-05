"""A failed device stop must preserve samples and finish the desktop save lifecycle."""

from __future__ import annotations

import json
import queue
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from emg_client.acceptance.ble import LinkAcceptance, LinkOptions, VirtualClock
from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun
from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand, StatusEvent
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.emg.ble_source import BleakEmgSource, SimulatedBleGattTransport
from emg_client.emg.contracts import BleDeviceConfig
from emg_client.emg.mock_source import MockEmgSource
from emg_client.processes.p2_emg import P2EmgRuntime


def _runtime(config, failure):
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", clock_fn=clock.now, sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(tick_unit="us", handshake_timeout_ms=100),
        max_packets_per_read=2,
    )
    source.connect()
    statuses, data = queue.Queue(), queue.Queue()
    runtime = P2EmgRuntime(config, queue.Queue(), statuses, source=source, emg_data_queue=data)
    runtime.handle_command(ControlCommand(Command.START_SESSION, Role.P2_EMG, "start"))
    assert statuses.get_nowait().event_type == Event.SESSION_STARTED
    packets = MockEmgSource(sample_rate_hz=config.emg.sample_rate_hz, tick_unit="us")
    for _ in range(2):
        transport.push_fad3_packet(packets.build_next_fad3_packet())
    write = transport.write_fad1

    def stop_with_tail(payload, **kwargs):
        if json.loads(payload)["cmd"] == 5:
            # Model the 18 tail notifications seen in the user's HCI recording.
            for _ in range(18):
                transport.push_fad3_packet(packets.build_next_fad3_packet())
            if failure == "write":
                raise OSError("Stop write failed")
            transport.auto_ack_fad2 = failure is None
            write(payload, **kwargs)
            if failure == "rejected":
                transport._fad2_cb(b'{"cmd":5,"req":202,"status":"error","ok":0}')
        else:
            write(payload, **kwargs)

    transport.write_fad1 = stop_with_tail
    return runtime, source, transport, statuses, data, write


@pytest.mark.parametrize("failure", ["missing_ack", "rejected", "write", None])
def test_p2_stop_preserves_queued_tail_even_when_device_confirmation_fails(tmp_path, failure):
    config = AppConfig(data_root_dir=str(tmp_path))
    runtime, source, transport, statuses, data, write = _runtime(config, failure)
    try:
        runtime.handle_command(ControlCommand(Command.STOP_SESSION, Role.P2_EMG, "stop"))
        events = list(statuses.queue)
        assert events[-1].event_type == Event.SESSION_STOPPED
        assert [e.event_type for e in events[:-1]] == ([Event.ERROR] if failure == "write" else [])
        assert source.notification_accounting()["pending"] == 0
        assert source.notification_accounting()["discarded"] == 0
        packets = list(data.queue)
        raw = [p.raw_batch for p in packets if p.raw_batch is not None]
        output = [p.standardized_batch for p in packets if p.standardized_batch is not None]
        assert [i for b in raw for i in range(b.seq_start, b.seq_end)] == list(range(200))
        assert [i for b in output for i in range(b.seq_start, b.seq_start + b.sample_count)] == (
            list(range(100))
        )
        assert packets[-1].raw_batch is None
        assert packets[-1].standardized_batch.t_stream_s[-1] == pytest.approx(
            raw[0].t_stream_s[0] + 0.198,
        )
        stopped = events[-1].payload
        assert stopped["sample_accounting"]["enqueued"] == 200
        assert stopped["standardized_rows"] == 100
        assert stopped["is_connected"]
        assert not stopped["is_streaming"] and not runtime.session_active
        errors = stopped["quality_metrics"].get("stop_errors", [])
        assert len(errors) == (1 if failure == "write" else 0)
        if failure == "write":
            assert errors[0]["operation"] == "stop_stream"
            assert errors[0]["error_type"] == "OSError"
        assert stopped["quality_metrics"]["stop_command"]["response_status"] == {
            None: "acknowledged", "missing_ack": "unconfirmed",
            "rejected": "rejected", "write": "write_failed",
        }[failure]
        transport.write_fad1 = write
        transport.auto_ack_fad2 = True
        runtime.handle_command(ControlCommand(Command.START_SESSION, Role.P2_EMG, "restart"))
        assert runtime.session_active
        assert source.notification_accounting()["discarded"] == 0
    finally:
        transport.write_fad1 = write
        transport.auto_ack_fad2 = True
        source.disconnect()


@pytest.mark.parametrize("failure", ["write", "drain"])
def test_acceptance_records_terminal_snapshot_and_accounts_tail_before_raising(tmp_path, failure):
    evidence = EvidenceRun(tmp_path, "mock", {})

    def hook(phase, runner):
        if phase != "stop_hold":
            return
        for _ in range(18):
            runner.transport.push_fad3_packet(runner.mock_packets.build_next_fad3_packet())
        if failure == "write":
            write = runner.transport.write_fad1

            def fail_stop(payload, **kwargs):
                if json.loads(payload)["cmd"] == 5:
                    raise OSError("Injected stop write failure")
                write(payload, **kwargs)

            runner.transport.write_fad1 = fail_stop
        else:
            drain = runner.source.drain_buffered_batch

            def fail_once(*args, **kwargs):
                runner.source.drain_buffered_batch = drain
                raise OSError("Injected tail read failure")

            runner.source.drain_buffered_batch = fail_once

    runner = LinkAcceptance(
        LinkOptions(duration_seconds=0.1, skip_disconnect=True), evidence, phase_hook=hook,
    )
    with pytest.raises(AcceptanceFailure) as caught:
        runner.run()
    assert caught.value.outcome == (
        "stream_stop_failed" if failure == "write" else "stream_drain_failed"
    )
    final = evidence.report["link_final"]
    assert final["notifications"]["pending"] == 0
    assert final["p2_samples"]["enqueued"] == final["p2_samples"]["consumed"]
    assert runner.data_queue.empty() and runner.status_queue.empty()
    events = [json.loads(line) for line in
              (evidence.path / "timeline.jsonl").read_text().splitlines()]
    assert any("session_stopped" in json.dumps(event) and "stop_errors" in json.dumps(event)
               for event in events)
    expected_error = "Injected tail read failure" if failure == "drain" else "stop write failure"
    assert expected_error in str(caught.value)


@pytest.fixture
def workbench(tmp_path, monkeypatch):
    # The remote BLE-only environment runs the source/report cases without GUI/cloud extras.
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path / "sessions")))
    supervisor = Mock()
    supervisor.send_command.side_effect = ["p2-stop", "p3-stop", "p4-stop"]
    controller = WorkbenchController(
        window, supervisor, None, prepare_camera_on_start=False,
    )
    controller._ready = True
    controller._state = "active"
    controller._session = {"session_id": "stop-failure"}
    window.cloud_upload_manager.set_collection_active(True)
    monkeypatch.setattr(window, "show_notice", Mock())
    monkeypatch.setattr(window.session_panel, "accept_bundle_summary", Mock())
    controller.stop_session()
    yield controller, supervisor
    controller._ready = False
    controller._state = "idle"
    controller.close()
    app.processEvents()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("failure", ["missing_ack", "write"])
def test_failed_ble_stop_reaches_real_zip_and_returns_gui_to_idle(workbench, failure):
    from emg_client.processes.p4_storage import P4StorageRuntime

    controller, supervisor = workbench
    config = controller.config
    runtime, source, transport, statuses, data, write = _runtime(config, failure)
    storage_status = queue.Queue()
    storage = P4StorageRuntime(config, queue.Queue(), storage_status, emg_data_queue=data)
    storage.handle_command(ControlCommand(Command.START_SESSION, Role.P4_STORAGE, "save-start",
                                         {"session_id": "stop-failure"}))
    assert storage_status.get_nowait().event_type == Event.SESSION_STARTED
    try:
        runtime.handle_command(ControlCommand(Command.STOP_SESSION, Role.P2_EMG, "p2-stop"))
        for event in list(statuses.queue):
            controller.handle_status(event)
        controller.handle_status(StatusEvent(Event.SESSION_STOPPED, Role.P3_VISION, 3,
                                             correlation_id="p3-stop"))
        assert supervisor.send_command.call_count == 3, "P4 must finalize after producer errors"
        role, command, payload = supervisor.send_command.call_args.args
        assert role == Role.P4_STORAGE and command == Command.STOP_SESSION
        assert not payload["abort_session"]
        storage.handle_command(ControlCommand(command, role, "p4-stop", payload))
        saved = storage_status.get_nowait()
        assert saved.event_type == Event.SESSION_STOPPED
        path = saved.payload["bundle_summary"]["zip_path"]
        with ZipFile(path) as bundle:
            assert payload["standardized_rows"] == 100
            assert len(bundle.read("emg.csv").splitlines()) == 101
            for name in ("emg_raw.csv", "emg_timing.csv"):
                assert len(bundle.read(name).splitlines()) == 201
            metrics = json.loads(bundle.read("quality.json"))["emg_quality_metrics"]
            if failure == "write":
                assert metrics["stop_errors"][0]["error_type"] == "OSError"
            else:
                assert "stop_errors" not in metrics
                assert metrics["stop_command"]["response_status"] == "unconfirmed"
                assert metrics["stop_command"]["ack_required"] is False
        controller.handle_status(saved)
        assert controller._state == "idle"
        assert not controller._pending
        assert controller.window.task_panel.start_button.isEnabled()
        controller.window.session_panel.accept_bundle_summary.assert_called_once_with(
            saved.payload["bundle_summary"],
        )
        assert controller.window.show_notice.call_args.kwargs.get("error", False) is (
            failure == "write"
        )
        assert "已保存" in controller.window.show_notice.call_args.args[0]
    finally:
        transport.write_fad1 = write
        transport.auto_ack_fad2 = True
        source.disconnect()


@pytest.mark.parametrize("role, correlation", [(Role.P2_EMG, "p2-stop"),
                                              (Role.P3_VISION, "p3-stop")])
def test_producer_error_waits_for_terminal_stop_and_duplicate_cannot_finalize_twice(
    workbench, role, correlation,
):
    controller, supervisor = workbench
    error = StatusEvent(Event.ERROR, role, 2, correlation_id=correlation,
                        payload={"error": "Producer failed to stop"})
    controller.handle_status(error)
    assert correlation in controller._pending
    assert supervisor.send_command.call_count == 2
    # Heartbeats without a correlation and stale completions must not satisfy this stop.
    controller.handle_status(StatusEvent(Event.HEARTBEAT, role, 2))
    controller.handle_status(StatusEvent(Event.SESSION_STOPPED, role, 2,
                                         correlation_id="previous-session"))
    assert not controller._stops
    for producer, command_id in ((Role.P2_EMG, "p2-stop"), (Role.P3_VISION, "p3-stop")):
        stopped = StatusEvent(Event.SESSION_STOPPED, producer, 2, correlation_id=command_id)
        controller.handle_status(stopped)
        controller.handle_status(stopped)
    assert supervisor.send_command.call_count == 3
    controller.handle_status(StatusEvent(Event.ERROR, Role.P4_STORAGE, 4,
                                         correlation_id="p4-stop", payload={"error": "Disk full"}))
    assert controller._state == "idle"
    assert not controller._pending
