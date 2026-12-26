"""A failed pure-V5 device stop must preserve samples and finish the desktop save lifecycle."""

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
from emg_client.emg.contracts import BleConstants, BleDeviceConfig, V5ErrCode, V5Opcode
from emg_client.emg.mock_source import MockEmgSource
from emg_client.gui.controller import build_session_stop_summary
from emg_client.processes.p2_emg import P2EmgRuntime


def _runtime(config, failure):
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(
            sampling_rate=config.emg.sample_rate_hz,
            tick_unit="us",
            handshake_timeout_ms=100,
            command_timeout_ms=100,
            drain_timeout_ms=100,
        ),
        max_packets_per_read=2,
    )
    source.connect()
    statuses, data = queue.Queue(), queue.Queue()
    runtime = P2EmgRuntime(config, queue.Queue(), statuses, source=source, emg_data_queue=data)
    runtime.handle_command(ControlCommand(Command.START_SESSION, Role.P2_EMG, "start"))
    assert statuses.get_nowait().event_type == Event.SESSION_STARTED
    pkt_n = BleConstants.FAD3_DEFAULT_MAX_N
    packets = MockEmgSource(
        sample_rate_hz=config.emg.sample_rate_hz, tick_unit="us", stream_id=source.active_stream_id
    )
    for _ in range(2):
        transport.push_fad3_packet(packets.build_next_fad3_packet(pkt_n))
    write = transport.write_fad1
    injected_tail = False

    def stop_with_tail(payload, **kwargs):
        nonlocal injected_tail
        if len(payload) >= 2 and payload[1] == int(V5Opcode.STOP_STREAM):
            if not injected_tail:
                injected_tail = True
                # Model 18 tail notifications queued right as stop executes.
                for _ in range(18):
                    transport.push_fad3_packet(packets.build_next_fad3_packet(pkt_n))
            if failure == "write":
                raise OSError("Stop write failed")
            if failure == "rejected":
                transport.reject_opcodes[V5Opcode.STOP_STREAM] = V5ErrCode.STREAM_MISMATCH
                write(payload, **kwargs)
                transport.reject_opcodes.pop(V5Opcode.STOP_STREAM, None)
                return
            transport.auto_ack_fad2 = failure is None
            try:
                write(payload, **kwargs)
            finally:
                transport.auto_ack_fad2 = True
        elif (
            len(payload) >= 2
            and payload[1] == int(V5Opcode.QUERY_TXN)
            and failure == "missing_ack"
        ):
            transport.auto_ack_fad2 = False
            try:
                write(payload, **kwargs)
            finally:
                transport.auto_ack_fad2 = True
        else:
            write(payload, **kwargs)

    transport.write_fad1 = stop_with_tail
    return runtime, source, transport, statuses, data, write


@pytest.mark.parametrize("failure", ["missing_ack", "rejected", "write", None])
def test_p2_stop_preserves_queued_tail_even_when_device_confirmation_fails(tmp_path, failure):
    config = AppConfig(data_root_dir=str(tmp_path))
    runtime, source, transport, statuses, data, write = _runtime(config, failure)
    total_samples = 20 * BleConstants.FAD3_DEFAULT_MAX_N  # 20 * 6 = 120 samples @ 1000 Hz (1:1)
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
        assert [i for b in raw for i in range(b.seq_start, b.seq_end)] == list(range(total_samples))
        assert [
            i for b in output for i in range(b.seq_start, b.seq_start + b.sample_count)
        ] == list(range(total_samples))
        assert output[-1].t_stream_s[-1] == pytest.approx(
            raw[0].t_stream_s[0] + (total_samples - 1) / config.emg.sample_rate_hz
        )
        stopped = events[-1].payload
        assert stopped["sample_accounting"]["enqueued"] == total_samples
        assert stopped["standardized_rows"] == total_samples
        assert stopped["is_connected"]
        assert not stopped["is_streaming"] and not runtime.session_active
        errors = stopped["quality_metrics"].get("stop_errors", [])
        assert len(errors) == (1 if failure == "write" else 0)
        if failure == "write":
            assert errors[0]["operation"] == "stop_stream"
            assert errors[0]["error_type"] == "OSError"
        assert stopped["quality_metrics"]["stop_command"]["response_status"] == {
            None: "acknowledged",
            "missing_ack": "timeout",
            "rejected": "rejected",
            "write": "write_failed",
        }[failure]
        transport.write_fad1 = write
        transport.auto_ack_fad2 = True
        transport._streaming = False
        transport._active_stream_id = 0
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
            runner.transport.push_fad3_packet(
                runner.mock_packets.build_next_fad3_packet(BleConstants.FAD3_DEFAULT_MAX_N)
            )
        if failure == "write":
            write = runner.transport.write_fad1

            def fail_stop(payload, **kwargs):
                if len(payload) >= 2 and payload[1] == int(V5Opcode.STOP_STREAM):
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
        LinkOptions(duration_seconds=0.1, skip_disconnect=True), evidence, phase_hook=hook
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
    events = [
        json.loads(line)
        for line in (evidence.path / "timeline.jsonl").read_text().splitlines()
    ]
    assert any(
        "session_stopped" in json.dumps(event) and "stop_errors" in json.dumps(event)
        for event in events
    )
    expected_error = "Injected tail read failure" if failure == "drain" else "stop write failure"
    assert expected_error in str(caught.value)


@pytest.fixture
def workbench(tmp_path, monkeypatch):
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path / "sessions")))
    supervisor = Mock()
    supervisor.send_command.side_effect = ["p2-stop", "p3-stop", "p4-stop"]
    controller = WorkbenchController(window, supervisor, None, prepare_camera_on_start=False)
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
    total_samples = 20 * BleConstants.FAD3_DEFAULT_MAX_N
    storage_status = queue.Queue()
    storage = P4StorageRuntime(config, queue.Queue(), storage_status, emg_data_queue=data)
    storage.handle_command(
        ControlCommand(
            Command.START_SESSION, Role.P4_STORAGE, "save-start", {"session_id": "stop-failure"}
        )
    )
    assert storage_status.get_nowait().event_type == Event.SESSION_STARTED
    try:
        runtime.handle_command(ControlCommand(Command.STOP_SESSION, Role.P2_EMG, "p2-stop"))
        for event in list(statuses.queue):
            controller.handle_status(event)
        controller.handle_status(
            StatusEvent(Event.SESSION_STOPPED, Role.P3_VISION, 3, correlation_id="p3-stop")
        )
        assert supervisor.send_command.call_count == 3, "P4 must finalize after producer errors"
        role, command, payload = supervisor.send_command.call_args.args
        assert role == Role.P4_STORAGE and command == Command.STOP_SESSION
        assert not payload["abort_session"]
        storage.handle_command(ControlCommand(command, role, "p4-stop", payload))
        saved = storage_status.get_nowait()
        assert saved.event_type == Event.SESSION_STOPPED
        path = saved.payload["bundle_summary"]["zip_path"]
        with ZipFile(path) as bundle:
            assert payload["standardized_rows"] == total_samples
            assert len(bundle.read("emg.csv").splitlines()) == total_samples + 1
            for name in ("emg_raw.csv", "emg_timing.csv"):
                assert len(bundle.read(name).splitlines()) == total_samples + 1
            metrics = json.loads(bundle.read("quality.json"))["emg_quality_metrics"]
            if failure == "write":
                assert metrics["stop_errors"][0]["error_type"] == "OSError"
            else:
                assert "stop_errors" not in metrics
                assert metrics["stop_command"]["response_status"] == "timeout"
                assert metrics["stop_command"]["ack_required"] is False
        controller.handle_status(saved)
        assert controller._state == "idle"
        assert not controller._pending
        assert controller.window.task_panel.start_button.isEnabled()
        controller.window.session_panel.accept_bundle_summary.assert_called_once_with(
            saved.payload["bundle_summary"]
        )
        assert controller.window.show_notice.call_args.kwargs.get("error", False) is (
            failure == "write"
        )
        assert "已保存" in controller.window.show_notice.call_args.args[0]
    finally:
        transport.write_fad1 = write
        transport.auto_ack_fad2 = True
        source.disconnect()


@pytest.mark.parametrize(
    "role, correlation", [(Role.P2_EMG, "p2-stop"), (Role.P3_VISION, "p3-stop")]
)
def test_producer_error_waits_for_terminal_stop_and_duplicate_cannot_finalize_twice(
    workbench, role, correlation
):
    controller, supervisor = workbench
    error = StatusEvent(
        Event.ERROR,
        role,
        2,
        correlation_id=correlation,
        payload={"error": "Producer failed to stop"},
    )
    controller.handle_status(error)
    assert correlation in controller._pending
    assert supervisor.send_command.call_count == 2
    controller.handle_status(StatusEvent(Event.HEARTBEAT, role, 2))
    controller.handle_status(
        StatusEvent(Event.SESSION_STOPPED, role, 2, correlation_id="previous-session")
    )
    assert not controller._stops
    for producer, command_id in ((Role.P2_EMG, "p2-stop"), (Role.P3_VISION, "p3-stop")):
        stopped = StatusEvent(Event.SESSION_STOPPED, producer, 2, correlation_id=command_id)
        controller.handle_status(stopped)
        controller.handle_status(stopped)
    assert supervisor.send_command.call_count == 3
    controller.handle_status(
        StatusEvent(
            Event.ERROR,
            Role.P4_STORAGE,
            4,
            correlation_id="p4-stop",
            payload={"error": "Disk full"},
        )
    )
    assert controller._state == "idle"
    assert not controller._pending


def test_s030_overflow_then_two_saves_keep_cumulative_p4_barrier(tmp_path):
    from emg_client.processes.p4_storage import P4StorageRuntime

    config = AppConfig(data_root_dir=str(tmp_path))
    runtime, source, transport, statuses, data, write = _runtime(config, None)
    saved = queue.Queue()
    storage = P4StorageRuntime(config, queue.Queue(), saved, emg_data_queue=data)
    try:
        for index, sid in enumerate(("default", "second", "third")):
            info = {"session_id": sid}
            storage.handle_command(
                ControlCommand(Command.START_SESSION, Role.P4_STORAGE, sid, info)
            )
            assert saved.get_nowait().event_type == Event.SESSION_STARTED
            if not index:
                # The first queue entry is the CLOCK_PROBE, leaving no room for samples.
                data.maxsize = 1
            else:
                data.maxsize = 0
                transport.write_fad1 = write
                runtime.handle_command(
                    ControlCommand(Command.START_SESSION, Role.P2_EMG, sid, info)
                )
                start = statuses.get_nowait().payload
                assert start["session_write_accounting"]["raw_write_drops"] == 0
                mock = MockEmgSource(sample_rate_hz=1000, stream_id=source.active_stream_id)
                for _ in range(20):
                    transport.push_fad3_packet(mock.build_next_fad3_packet(6))

            runtime.handle_command(ControlCommand(Command.STOP_SESSION, Role.P2_EMG, sid))
            stop = statuses.get_nowait().payload
            assert stop["sample_accounting"]["drop_overflow"] == 120
            assert stop["standardized_accounting"]["drop_overflow"] == 120
            assert stop["sample_accounting"]["enqueued"] == index * 120
            assert stop["session_success"] == bool(index)
            pending = build_session_stop_summary(
                session=info, emg_stop=stop, vision_stop={}, storage_payload=None,
                save_failed=not index,
            )
            assert pending["written_raw_samples"] is pending["effective_raw_sec"] is None
            assert pending["received_raw_samples"] == 120
            assert pending["enqueued_raw_samples"] == (120 if index else 0)
            assert pending["raw_write_drops"] == pending["std_write_drops"] == (0 if index else 120)
            assert pending["should_popup"] == (index == 0)

            storage.handle_command(ControlCommand(Command.STOP_SESSION, Role.P4_STORAGE, sid, {
                **info, "producers_complete": stop["session_success"],
                "emg_batches_enqueued": stop["data_accounting"]["enqueued"],
                "emg_samples_enqueued": stop["sample_accounting"]["enqueued"],
                "standardized_rows": stop["standardized_rows"],
                "resampling_quality": stop["resampling_quality"],
                "reorder_quality": stop["reorder_quality"],
                "emg_quality_metrics": stop["quality_metrics"],
            }))
            result = saved.get_nowait()
            assert data.empty()
            assert storage.emg_sample_accounting.consumed == index * 120
            assert storage.standardized_accounting.consumed == index * 120
            summary = build_session_stop_summary(
                session=info, emg_stop=stop, vision_stop={}, storage_payload=result.payload,
                save_failed=result.event_type == Event.ERROR,
            )
            if not index:
                assert result.event_type == Event.ERROR
                assert summary["written_raw_samples"] is None and summary["should_popup"]
                assert result.payload["recovery_path"] in summary["detail_text"]
                continue
            assert result.event_type == Event.SESSION_STOPPED
            bundle = result.payload["bundle_summary"]
            with ZipFile(bundle["zip_path"]) as archive:
                assert len(archive.read("emg_raw.csv").splitlines()) - 1 == 120
            assert summary["written_raw_samples"] == bundle["emg_raw_rows"] == 120
            assert not summary["should_popup"]
    finally:
        transport.write_fad1 = write
        source.disconnect()


def test_s030_terminal_evidence_and_loss_partition(tmp_path):
    session = {"session_id": "current"}
    ledger = {
        "planned_slots_s": 100, "mark_start_slot": 200, "mark_end_slot": 300,
        "delta_missed": 1, "delta_spi_err": 1, "delta_ring_drop": 1, "delta_tx_drop": 1,
    }
    stop = {
        "session_id": "current", "quality_metrics": {"stop_command": ledger},
        "reorder_quality": {"emitted_samples": 94, "confirmed_missing_slots": 6},
        "session_write_accounting": {
            "raw_enqueued": 90, "raw_write_drops": 4, "std_write_drops": 0,
        },
    }

    def summarize(storage, failed=False):
        return build_session_stop_summary(
            session=session, emg_stop=stop, vision_stop={}, storage_payload=storage,
            save_failed=failed, save_error="disk full" if failed else "",
        )

    saved = {**session, "bundle_summary": {**session, "emg_raw_rows": 90}}
    summary = summarize(saved)
    assert summary["missing_slots"] == 10
    # Four device losses + two unexplained slots + four write drops. No double counting.
    assert summary["air_unknown_slots"] == 2
    assert summary["raw_write_drops"] == 4
    assert summary["should_popup"]
    assert summarize(None)["write_status"] == "待结算"
    for payload in (
        {**session, "emg_raw_rows_written": 90, "last_finalize_summary": saved["bundle_summary"]},
        {**saved, "session_id": "previous"},
        {**saved, "session_active": True},
        {**session, "bundle_summary": {"session_id": "previous", "emg_raw_rows": 90}},
        {**session, "bundle_summary": {"emg_raw_rows": -1}},
    ):
        unverified = summarize(payload)
        assert unverified["written_raw_samples"] is unverified["effective_raw_sec"] is None
        assert unverified["raw_gap_ratio"] is None and unverified["write_status"] == "未知"

    partial = tmp_path / "current.partial"
    partial.mkdir()
    failure = summarize({**saved, "partial_dir": str(partial)}, failed=True)
    assert failure["written_raw_samples"] is None and not failure["upload_eligible"]
    assert failure["should_popup"] and "current.partial" in failure["detail_text"]
    assert failure["save_error"] == "disk full" and "disk full" not in failure["detail_text"]
    stop["session_write_accounting"].update(raw_write_drops=0, std_write_drops=1)
    assert summarize(None)["should_popup"]  # standard rows alone, without a save failure
    stop["session_write_accounting"].update(raw_write_drops=4, std_write_drops=0)
    ledger["device_stats_end"] = {"page0": {"total_sched_slots": 304}}
    assert summarize(saved)["device_missed_slots"] is None  # includes preview beyond MARK
    ledger["mark_end_slot"] = 301
    assert summarize(saved)["planned_slots"] is None
