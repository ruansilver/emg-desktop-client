"""P008: local stop, optional cmd5 response, and connection maintenance without radio access."""

from __future__ import annotations

import json
import queue
import threading

import pytest

from emg_client.acceptance.ble import LinkAcceptance, LinkOptions, VirtualClock
from emg_client.acceptance.evidence import EvidenceRun
from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand, ControlCommandType, ProcessRole
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
)
from emg_client.emg.contracts import BleConstants, BleDeviceConfig
from emg_client.emg.mock_source import MockEmgSource
from emg_client.processes.p2_emg import P2EmgRuntime


def connected_source():
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", clock_fn=clock.now, sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(tick_unit="us", handshake_timeout_ms=100),
    )
    source.connect()
    return source, transport, clock


def no_stop_ack(transport):
    write = transport.write_fad1

    def submit(payload, **kwargs):
        transport.auto_ack_fad2 = json.loads(payload)["cmd"] != 5
        try:
            write(payload, **kwargs)
        finally:
            transport.auto_ack_fad2 = True

    transport.write_fad1 = submit


def test_stop_without_ack_returns_immediately_keeps_link_and_has_no_cross_session_packets():
    source, transport, clock = connected_source()
    no_stop_ack(transport)
    packets = MockEmgSource(tick_unit="us")
    try:
        source.start_stream()
        transport.push_fad3_packet(packets.build_next_fad3_packet())
        before = clock.now()
        source.stop_stream()
        assert clock.now() == before
        assert source.is_connected and not source.is_streaming
        assert transport.disconnect_call_count == 0
        assert source.link_diagnostics.stop_response_status == "unconfirmed"
        assert source.link_diagnostics.command_ack_timeout_count == 0
        assert source.drain_buffered_batch().sample_count == 10
        old_epoch = source.diagnostics.clock_epoch_count
        transport.push_fad3_packet(packets.build_next_fad3_packet())
        assert source.notification_accounting()["inactive"] == 1
        assert source.notification_accounting()["pending"] == 0
        clock.sleep(0.2)
        source.maintain_connection()
        assert source.link_diagnostics.stop_ack_timeout_count == 1
        source.start_stream()
        transport.push_fad3_packet(MockEmgSource(tick_unit="us").build_next_fad3_packet())
        batch = source.read_batch(0)
        assert batch.sample_count == 10 and batch.seq_start == 10
        assert source.diagnostics.clock_epoch_count == old_epoch + 1
        assert source.notification_accounting()["discarded"] == 0
    finally:
        source.disconnect()


@pytest.mark.parametrize("status", ["ok", "error"])
def test_delayed_stop_response_is_observed_without_changing_local_stop(status):
    source, transport, _ = connected_source()
    no_stop_ack(transport)
    try:
        source.start_stream()
        source.stop_stream()
        transport._fad2_cb(json.dumps({"cmd": 5, "req": 202, "status": status}).encode())
        assert source.link_diagnostics.stop_response_status == (
            "acknowledged" if status == "ok" else "rejected"
        )
        assert source.is_connected and not source.is_streaming
        assert source.link_diagnostics.command_rejected_count == 0
        source.start_stream()
        assert source.is_streaming
    finally:
        source.disconnect()


@pytest.mark.parametrize("started", [False, True])
def test_connection_heartbeat_runs_before_first_capture_and_after_stop(started):
    source, transport, clock = connected_source()
    try:
        if started:
            source.start_stream()
            source.stop_stream()
        transport.auto_ack_fad2 = False
        for _ in range(3):
            clock.sleep(5.1)
            source.maintain_connection()
        assert source.link_diagnostics.cmd4_heartbeat_sent_count == 3
        assert source.link_diagnostics.heartbeat_ack_timeout_count == 2
        assert source.is_connected and not source.is_streaming
        assert transport.disconnect_call_count == 0
        assert source.link_diagnostics.watchdog_trigger_count == 0
    finally:
        source.disconnect()


def test_idle_disconnect_releases_stale_transport_and_recovers_phase1_only():
    source, transport, clock = connected_source()
    try:
        source.start_stream()
        source.stop_stream()
        transport.simulate_unexpected_disconnect()
        starts = source.link_diagnostics.cmd3_start_sent_count
        before = clock.now()
        source.maintain_connection()
        assert clock.now() == before, "Idle recovery has no initial backoff sleep"
        assert transport.disconnect_call_count == 1
        assert source.is_connected and not source.is_streaming
        assert source.link_diagnostics.reconnect_success_count == 1
        assert source.link_diagnostics.cmd3_start_sent_count == starts
        source.start_stream()
        assert source.is_streaming
    finally:
        source.disconnect()


def test_powered_off_idle_target_uses_bounded_scans_and_cancellable_backoff():
    source, transport, clock = connected_source()
    devices = transport.discovered_devices
    transport.simulate_unexpected_disconnect()
    transport.discovered_devices = []
    calls = []
    scan = transport.scan_devices

    def record_scan(timeout_s, **kwargs):
        calls.append(timeout_s)
        clock.sleep(timeout_s)
        return scan(timeout_s, **kwargs)

    transport.scan_devices = record_scan
    try:
        source.maintain_connection()
        assert calls == [1.0]
        assert transport.connect_call_count == 1
        # No blocking sleeps or repeated scans before the next retry is due.
        before = clock.now()
        for _ in range(10):
            source.maintain_connection()
        assert calls == [1.0] and clock.now() == before
        clock.sleep(2.0)
        transport.discovered_devices = devices
        source.maintain_connection()
        assert source.is_connected and transport.connect_call_count == 2
        source.disconnect()
        clock.sleep(60)
        source.maintain_connection()
        assert transport.connect_call_count == 2 and len(calls) == 2
    finally:
        source.disconnect()


def test_p2_idle_loop_drives_connection_maintenance_and_keeps_stop_snapshot_honest():
    source, transport, clock = connected_source()
    no_stop_ack(transport)
    statuses = queue.Queue()
    runtime = P2EmgRuntime(AppConfig(), queue.Queue(), statuses, source=source)
    try:
        runtime.handle_command(ControlCommand(ControlCommandType.START_SESSION, ProcessRole.P2_EMG,
                                              "start"))
        runtime.handle_command(ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG,
                                              "stop"))
        stopped = list(statuses.queue)[-1].payload
        assert stopped["quality_metrics"]["stop_command"]["ack_required"] is False
        assert stopped["quality_metrics"]["stop_command"]["response_status"] == "unconfirmed"
        clock.sleep(5.1)
        runtime.maintain_idle_connection()
        assert source.link_diagnostics.cmd4_heartbeat_sent_count == 1
    finally:
        source.disconnect()


def test_operator_readiness_keeps_connection_serviced_without_starting_recovery_timer(tmp_path):
    evidence = EvidenceRun(tmp_path, "mock", {})
    serviced = threading.Event()

    def confirm(_):
        assert serviced.wait(2), "Waiting for Enter must not suspend the connection heartbeat"
        return ""

    runner = LinkAcceptance(LinkOptions(), evidence, confirmation_fn=confirm)
    source, _, clock = connected_source()
    runner.source = source
    runner.runtime = P2EmgRuntime(AppConfig(), queue.Queue(), runner.status_queue, source=source)
    maintain = runner.runtime.maintain_idle_connection

    def tick():
        clock.sleep(5.1)
        maintain()
        if source.link_diagnostics.cmd4_heartbeat_sent_count:
            serviced.set()

    runner.runtime.maintain_idle_connection = tick
    try:
        runner.wait_for_operator("Press Enter")
        assert serviced.is_set()
        assert not runner._recovery_window_active
        assert not source.is_streaming
    finally:
        source.disconnect()


def test_link_suite_without_stop_replies_still_restarts_and_recovers_new_samples(tmp_path):
    evidence = EvidenceRun(tmp_path, "mock", {})
    transport = SimulatedBleGattTransport()
    no_stop_ack(transport)
    runner = LinkAcceptance(
        LinkOptions(device_id="AA:BB:CC:DD:EE:01", duration_seconds=0.1,
                    stop_seconds=6, restart_seconds=0.1,
                    recovery_seconds=10, tick_unit="us"), evidence, transport=transport,
    )
    runner.run()
    phases = {phase["name"]: phase for phase in evidence.report["phases"]}
    assert phases["stop_hold"]["stop_ack_required"] is False
    assert phases["stop_hold"]["local_collection_stopped"]
    assert phases["stop_hold"]["still_connected"]
    assert phases["stop_hold"]["counter_deltas"]["link"]["cmd4_heartbeat_sent_count"] >= 1
    assert phases["restart_stream"]["samples"] > 0
    assert phases["controlled_disconnect"]["recovery_observed"]
    assert phases["controlled_disconnect"]["post_reconnect_samples"] > 0
    final = evidence.report["link_final"]
    assert final["link"]["stop_ack_count"] == 0
    assert final["link"]["command_ack_timeout_count"] == 0
    assert final["link"]["reconnect_success_count"] == 1
    assert final["notifications"]["pending"] == final["notifications"]["discarded"] == 0


def test_idle_physical_disconnect_cleanup_does_not_reconnect_when_disabled():
    source, transport, _ = connected_source()
    source._enable_auto_reconnect = False
    transport.simulate_unexpected_disconnect()
    source.maintain_connection()
    assert transport.disconnect_call_count == 1
    source.maintain_connection()
    assert transport.connect_call_count == 1
    assert not source.is_connected


def test_idle_heartbeat_write_failure_releases_link_and_recovers_without_opening_stream():
    source, transport, clock = connected_source()
    write = transport.write_fad1

    def fail_heartbeat(payload, **kwargs):
        if json.loads(payload)["cmd"] == 4:
            raise OSError("Heartbeat transport write failed")
        write(payload, **kwargs)

    transport.write_fad1 = fail_heartbeat
    try:
        clock.sleep(5.1)
        source.maintain_connection()
        source.maintain_connection()
        assert transport.disconnect_call_count == 1
        assert source.link_diagnostics.reconnect_success_count == 1
        assert source.is_connected and not source.is_streaming
    finally:
        source.disconnect()


def test_start_pressed_before_idle_reconnect_refreshes_native_descriptor():
    source, transport, _ = connected_source()
    old, fresh = object(), object()

    def device(raw):
        return BleDiscoveredDevice(source.device_id, "wristband2", raw_device=raw,
                                   service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,))

    runtime = P2EmgRuntime(AppConfig(), queue.Queue(), queue.Queue(), source=source)
    runtime._ble_devices[source.device_id] = device(old)
    source.cache_discovered_device(device(old))
    transport.simulate_unexpected_disconnect()
    transport.discovered_devices = [device(fresh)]
    try:
        runtime.handle_command(ControlCommand(ControlCommandType.START_SESSION, ProcessRole.P2_EMG,
                                              "restart-before-idle-poll"))
        assert runtime.session_active and source.is_streaming
        assert transport._last_raw_device is fresh
    finally:
        source.disconnect()


def test_active_session_retries_after_phase2_failure_exhausts_one_recovery_cycle():
    source, transport, _ = connected_source()
    source._max_reconnect_attempts = 1
    runtime = P2EmgRuntime(AppConfig(), queue.Queue(), queue.Queue(), source=source)
    write = transport.write_fad1

    def fail_config(payload, **kwargs):
        transport.auto_ack_fad2 = json.loads(payload)["cmd"] != 8
        write(payload, **kwargs)
        transport.auto_ack_fad2 = True

    try:
        runtime.handle_command(ControlCommand(ControlCommandType.START_SESSION, ProcessRole.P2_EMG,
                                              "start"))
        transport.simulate_unexpected_disconnect()
        transport.write_fad1 = fail_config
        runtime.acquire_and_process_once(0)
        assert source.link_diagnostics.reconnect_failure_count == 1
        assert runtime.session_active
        transport.write_fad1 = write
        runtime.acquire_and_process_once(0)
        assert source.link_diagnostics.reconnect_success_count == 1
        transport.push_fad3_packet(MockEmgSource(tick_unit="us").build_next_fad3_packet())
        assert runtime.acquire_and_process_once(0) is None
        assert runtime._reorder.pending_samples == 10
        runtime.handle_command(ControlCommand(ControlCommandType.STOP_SESSION,
                                              ProcessRole.P2_EMG, "flush"))
        assert runtime.sample_accounting.enqueued == 10
    finally:
        transport.write_fad1 = write
        transport.auto_ack_fad2 = True
        source.disconnect()
