"""Control responsiveness with deterministic, cancellable GATT waits; no radios."""

import json
import queue
import threading
import time

import pytest

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.emg.ble_source import BleakEmgSource, SimulatedBleGattTransport
from emg_client.emg.contracts import BleDeviceConfig
from emg_client.emg.mock_source import MockEmgSource
from emg_client.processes.p2_emg import P2EmgRuntime


class WaitingTransport(SimulatedBleGattTransport):
    """A cmd4 write that will take ten seconds unless cancellation reaches it."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def write_fad1(self, payload, **kwargs):
        if json.loads(payload)["cmd"] == 4:
            self.entered.set()
            if not self.release.wait(10):
                raise TimeoutError("injected ten-second GATT wait")
        super().write_fad1(payload, **kwargs)

    def cancel_pending(self):
        self.release.set()


def take_event(statuses, kind, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        event = statuses.get(timeout=max(.001, deadline - time.monotonic()))
        if event.event_type == kind:
            return event
    raise AssertionError(f"Missing {kind}")


@pytest.mark.parametrize("terminal", [Command.STOP_SESSION, Command.SHUTDOWN])
def test_gatt_heartbeat_does_not_block_samples_ping_or_stop(tmp_path, terminal):
    transport = WaitingTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", config_to_start_delay_s=0,
        start_to_subscribe_delay_s=0,
        ble_config=BleDeviceConfig(time_sync_interval_ms=50, stall_timeout_ms=30_000),
    )
    commands, statuses, data = queue.Queue(), queue.Queue(), queue.Queue()
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.reorder_window_seconds = 0.0  # Measure GATT control latency independently.
    runtime = P2EmgRuntime(cfg, commands, statuses,
                           source=source, emg_data_queue=data, heartbeat_interval_sec=.05)
    thread = threading.Thread(target=runtime.run_forever)
    thread.start()
    try:
        take_event(statuses, Event.READY)
        commands.put(ControlCommand(Command.START_SESSION, Role.P2_EMG, "start"))
        take_event(statuses, Event.SESSION_STARTED)
        assert transport.entered.wait(1)
        assert not transport.release.is_set()
        packets = MockEmgSource(sample_rate_hz=source.sample_rate_hz)
        transport.push_fad3_packet(packets.build_next_fad3_packet())
        # Reader must still deliver notifications while cmd4 is waiting.
        assert data.get(timeout=.5).raw_batch.sample_count == 10
        started = time.monotonic()
        commands.put(ControlCommand(Command.PING, Role.P2_EMG, "ping"))
        assert take_event(statuses, Event.PONG, .5).correlation_id == "ping"
        commands.put(ControlCommand(terminal, Role.P2_EMG, "stop"))
        stopped = take_event(statuses, Event.SESSION_STOPPED, .5)
        assert stopped.payload["sample_accounting"]["enqueued"] == 10
        assert time.monotonic() - started < .5
        if terminal == Command.STOP_SESSION:
            assert source.is_connected and not source.is_streaming
    finally:
        transport.release.set()
        commands.put(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "cleanup"))
        thread.join(3)
        assert not thread.is_alive()


def test_periodic_telemetry_is_bounded_but_terminal_audit_is_complete(tmp_path):
    source = BleakEmgSource(transport=SimulatedBleGattTransport(), source_kind="mock")
    statuses = queue.Queue()
    runtime = P2EmgRuntime(AppConfig(data_root_dir=str(tmp_path)), queue.Queue(), statuses,
                           source=source)
    source.link_diagnostics.fad2_responses.extend(["x" * 100] * 10_000)
    source.link_diagnostics.last_error = "x" * 1_000_000
    runtime._reorder.diagnostics.clock_epochs.extend(
        [{"epoch_id": n} for n in range(10_000)])
    runtime.maybe_emit_heartbeat(time.monotonic() + 1)
    heartbeat = statuses.get_nowait().payload
    assert len(json.dumps(heartbeat)) < 10_000
    assert "filter_epochs" not in heartbeat
    complete = runtime.build_telemetry_payload()
    assert len(complete["ble_link_diagnostics"]["fad2_responses"]) == 10_000
    assert len(complete["quality_metrics"]["clock_epochs"]) == 10_000


@pytest.mark.parametrize("delay_ms", [2_000, 30_000])
@pytest.mark.parametrize("terminal", [Command.STOP_SESSION, Command.SHUTDOWN])
def test_reconnect_backoff_is_interruptible_without_restarting_stream(tmp_path, delay_ms, terminal):
    attempted = threading.Event()
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", config_to_start_delay_s=0,
        start_to_subscribe_delay_s=0,
        ble_config=BleDeviceConfig(reconnect_backoff_base_ms=delay_ms,
                                  reconnect_backoff_max_ms=delay_ms),
        event_callback=lambda name, *args: attempted.set() if name == "reconnect_attempt" else None,
    )
    commands, statuses = queue.Queue(), queue.Queue()
    runtime = P2EmgRuntime(AppConfig(data_root_dir=str(tmp_path)), commands, statuses,
                           source=source)
    thread = threading.Thread(target=runtime.run_forever)
    thread.start()
    try:
        take_event(statuses, Event.READY)
        commands.put(ControlCommand(Command.START_SESSION, Role.P2_EMG, "start"))
        take_event(statuses, Event.SESSION_STARTED)
        transport.simulate_unexpected_disconnect()
        assert attempted.wait(1)
        before = time.monotonic()
        commands.put(ControlCommand(Command.PING, Role.P2_EMG, "ping"))
        take_event(statuses, Event.PONG, .5)
        commands.put(ControlCommand(terminal, Role.P2_EMG, "stop"))
        take_event(statuses, Event.SESSION_STOPPED, .5)
        assert time.monotonic() - before < .5
        assert sum(c["cmd"] == 3 for c in transport.written_commands) == 1
        assert not source.is_streaming
    finally:
        commands.put(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "cleanup"))
        thread.join(3)
        assert not thread.is_alive()


def test_cancelled_reconnect_late_success_cannot_reopen_sampling(tmp_path):
    class LateConnectTransport(WaitingTransport):
        def connect(self, *args, **kwargs):
            result = super().connect(*args, **kwargs)
            if self.connect_call_count > 1:
                self.entered.set()
                self.release.wait(10)
            return result

    transport = LateConnectTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", config_to_start_delay_s=0,
        start_to_subscribe_delay_s=0,
        ble_config=BleDeviceConfig(reconnect_backoff_base_ms=1, reconnect_backoff_max_ms=1),
    )
    commands, statuses = queue.Queue(), queue.Queue()
    runtime = P2EmgRuntime(AppConfig(data_root_dir=str(tmp_path)), commands, statuses,
                           source=source)
    thread = threading.Thread(target=runtime.run_forever)
    thread.start()
    try:
        take_event(statuses, Event.READY)
        commands.put(ControlCommand(Command.START_SESSION, Role.P2_EMG, "start"))
        take_event(statuses, Event.SESSION_STARTED)
        transport.simulate_unexpected_disconnect()
        assert transport.entered.wait(1)
        commands.put(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "shutdown"))
        take_event(statuses, Event.SHUTTING_DOWN, .5)
        thread.join(.5)
        assert not thread.is_alive()
        assert not source.is_connected and not source.is_streaming
        assert sum(c["cmd"] == 3 for c in transport.written_commands) == 1
    finally:
        transport.release.set()
        commands.put(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "cleanup"))
        thread.join(3)


def test_async_rejection_is_terminal_and_preserves_original_audit(tmp_path):
    from tests.test_s015_start_rejection import RejectingTransport

    transport = RejectingTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", config_to_start_delay_s=0,
        start_to_subscribe_delay_s=0,
        ble_config=BleDeviceConfig(reconnect_backoff_base_ms=1, reconnect_backoff_max_ms=1),
    )
    commands, statuses = queue.Queue(), queue.Queue()
    runtime = P2EmgRuntime(AppConfig(data_root_dir=str(tmp_path)), commands, statuses,
                           source=source)
    thread = threading.Thread(target=runtime.run_forever)
    thread.start()
    try:
        take_event(statuses, Event.READY)
        commands.put(ControlCommand(Command.START_SESSION, Role.P2_EMG, "start"))
        take_event(statuses, Event.SESSION_STARTED)
        transport.reject_start = True
        transport.simulate_unexpected_disconnect()
        failed = take_event(statuses, Event.ERROR)
        assert failed.payload["device_response"]["error"] == "RHS2116 unavailable"
        assert not source.connection_requested and not runtime.session_active
        assert source.link_diagnostics.reconnect_attempt_count == 1
        commands.put(ControlCommand(Command.STOP_SESSION, Role.P2_EMG, "stop"))
        final = take_event(statuses, Event.SESSION_STOPPED).payload
        assert final["quality_metrics"]["session_errors"]
        assert "RHS2116 unavailable" in str(final["quality_metrics"]["ble_link_diagnostics"])
    finally:
        commands.put(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "cleanup"))
        thread.join(3)
        assert not thread.is_alive()


def test_real_transport_cancellation_waits_for_coroutine_cleanup():
    import asyncio

    from emg_client.emg.ble_source import BleakGattTransport

    entered, settled = threading.Event(), threading.Event()
    transport = BleakGattTransport()
    errors = []

    async def wait_gatt():
        try:
            entered.set()
            await asyncio.sleep(10)
        finally:
            await asyncio.sleep(.02)
            settled.set()

    def run():
        try:
            transport._run_coro(wait_gatt(), timeout_s=10)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(1)
        transport.cancel_pending()
        thread.join(.5)
        assert not thread.is_alive() and settled.is_set() and errors
    finally:
        transport.close()
        thread.join(1)


def test_reconnect_drains_old_epoch_before_background_reset():
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", config_to_start_delay_s=0,
        start_to_subscribe_delay_s=0,
        ble_config=BleDeviceConfig(reconnect_backoff_base_ms=1, reconnect_backoff_max_ms=1),
    )
    packets = MockEmgSource(sample_rate_hz=source.sample_rate_hz)
    source.connect()
    source.start_stream()
    source.enable_background_control()
    try:
        transport.push_fad3_packet(packets.build_next_fad3_packet())
        assert not source._attempt_auto_reconnect(recover_phase2=True)
        assert not source.control_busy
        old = source.read_batch(0)
        assert old.sample_count == 10
        source._attempt_auto_reconnect(recover_phase2=True)
        source._control_thread.join(1)
        assert not source.control_busy
        source.poll_control()
        transport.push_fad3_packet(packets.build_next_fad3_packet())
        new = source.read_batch(0)
        assert new.clock_epoch_id > old.clock_epoch_id
        assert new.seq_start == old.seq_start + old.sample_count
        assert source.notification_accounting()["discarded"] == 0
    finally:
        source.disconnect()


def test_background_missing_heartbeat_ack_does_not_drop_notifications():
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", config_to_start_delay_s=0,
        start_to_subscribe_delay_s=0,
        ble_config=BleDeviceConfig(time_sync_interval_ms=10, handshake_timeout_ms=10),
    )
    source.connect()
    source.start_stream()
    transport.auto_ack_fad2 = False
    source.enable_background_control()
    packets = MockEmgSource(sample_rate_hz=source.sample_rate_hz)
    try:
        for n in range(2):
            source._maybe_send_time_sync_heartbeat(source._last_heartbeat_mono_ns + 20_000_000)
            source._control_thread.join(1)
            source.poll_control()
            transport.push_fad3_packet(packets.build_next_fad3_packet())
            assert source.read_batch(0).seq_start == n * 10
        assert source.link_diagnostics.heartbeat_ack_timeout_count == 1
        assert transport.connect_call_count == 1
        source.stop_stream()
        assert source.is_connected and not source.is_streaming
    finally:
        source.disconnect()
