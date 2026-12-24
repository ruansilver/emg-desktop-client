"""Control responsiveness with deterministic, cancellable V5 GATT waits; no radios."""

from __future__ import annotations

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
from emg_client.emg.contracts import BleDeviceConfig, V5ErrCode, V5Opcode
from emg_client.emg.mock_source import MockEmgSource
from emg_client.processes.p2_emg import P2EmgRuntime


class WaitingConnectTransport(SimulatedBleGattTransport):
    """A reconnect GATT connect that waits ten seconds unless cancellation reaches it."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def connect(self, *args, **kwargs):
        result = super().connect(*args, **kwargs)
        if self.connect_call_count > 1:
            self.entered.set()
            self.release.wait(10)
        return result

    def cancel_pending(self) -> None:
        self.release.set()


class RejectingV5Transport(SimulatedBleGattTransport):
    """Rejects V5 START_STREAM with HW_NOT_READY once toggled."""

    def __init__(self) -> None:
        super().__init__()
        self.reject_start = False

    def write_fad1(self, payload: bytes, **kwargs) -> None:
        if self.reject_start:
            self.reject_opcodes[V5Opcode.START_STREAM] = V5ErrCode.HW_NOT_READY
        else:
            self.reject_opcodes.pop(V5Opcode.START_STREAM, None)
        super().write_fad1(payload, **kwargs)


def take_event(statuses: queue.Queue, kind: Event, timeout: float = 1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        event = statuses.get(timeout=max(0.001, deadline - time.monotonic()))
        if event.event_type == kind:
            return event
    raise AssertionError(f"Missing {kind}")


def test_periodic_telemetry_is_bounded_but_terminal_audit_is_complete(tmp_path) -> None:
    source = BleakEmgSource(transport=SimulatedBleGattTransport(), source_kind="mock")
    statuses = queue.Queue()
    runtime = P2EmgRuntime(
        AppConfig(data_root_dir=str(tmp_path)), queue.Queue(), statuses, source=source
    )
    source.link_diagnostics.fad2_responses.extend(["ab" * 40] * 10_000)
    source.link_diagnostics.last_error = "x" * 1_000_000
    runtime._reorder.diagnostics.clock_epochs.extend([{"epoch_id": n} for n in range(10_000)])
    runtime.maybe_emit_heartbeat(time.monotonic() + 1)
    heartbeat = statuses.get_nowait().payload
    assert len(json.dumps(heartbeat)) < 16_000
    assert "filter_epochs" not in heartbeat
    complete = runtime.build_telemetry_payload()
    assert len(complete["ble_link_diagnostics"]["fad2_responses"]) == 10_000
    assert len(complete["quality_metrics"]["clock_epochs"]) == 10_000


@pytest.mark.parametrize("delay_ms", [2_000, 30_000])
@pytest.mark.parametrize("terminal", [Command.STOP_SESSION, Command.SHUTDOWN])
def test_reconnect_backoff_is_interruptible_without_restarting_stream(
    tmp_path, delay_ms: int, terminal: Command
) -> None:
    transport = SimulatedBleGattTransport()
    transport.connect_failures_remaining = 10
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        ble_config=BleDeviceConfig(
            reconnect_backoff_base_ms=delay_ms, reconnect_backoff_max_ms=delay_ms
        ),
    )
    # Allow initial connect to succeed before injecting reconnect failures.
    transport.connect_failures_remaining = 0
    commands, statuses = queue.Queue(), queue.Queue()
    runtime = P2EmgRuntime(
        AppConfig(data_root_dir=str(tmp_path)), commands, statuses, source=source
    )
    thread = threading.Thread(target=runtime.run_forever)
    thread.start()
    try:
        take_event(statuses, Event.READY)
        commands.put(
            ControlCommand(
                Command.START_SESSION,
                Role.P2_EMG,
                "start",
                {"collection_mode": "emg_only", "emg_only_auto_resume_on_disconnect": True},
            )
        )
        take_event(statuses, Event.SESSION_STARTED)
        transport.connect_failures_remaining = 10
        transport.simulate_unexpected_disconnect()
        take_event(statuses, Event.EMG_LINK_STATE, 1.0)
        before = time.monotonic()
        commands.put(ControlCommand(Command.PING, Role.P2_EMG, "ping"))
        take_event(statuses, Event.PONG, 0.5)
        commands.put(ControlCommand(terminal, Role.P2_EMG, "stop"))
        if terminal == Command.STOP_SESSION:
            take_event(statuses, Event.SESSION_STOPPED, 0.5)
        else:
            take_event(statuses, Event.SHUTTING_DOWN, 0.5)
        assert time.monotonic() - before < 0.5
        assert transport.executed_start_count == 1
        assert not source.is_streaming
    finally:
        commands.put(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "cleanup"))
        thread.join(3)
        assert not thread.is_alive()


def test_cancelled_reconnect_late_success_cannot_reopen_sampling(tmp_path) -> None:
    transport = WaitingConnectTransport()
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        ble_config=BleDeviceConfig(reconnect_backoff_base_ms=1, reconnect_backoff_max_ms=1),
    )
    commands, statuses = queue.Queue(), queue.Queue()
    runtime = P2EmgRuntime(
        AppConfig(data_root_dir=str(tmp_path)), commands, statuses, source=source
    )
    thread = threading.Thread(target=runtime.run_forever)
    thread.start()
    try:
        take_event(statuses, Event.READY)
        commands.put(
            ControlCommand(
                Command.START_SESSION,
                Role.P2_EMG,
                "start",
                {"collection_mode": "emg_only", "emg_only_auto_resume_on_disconnect": True},
            )
        )
        take_event(statuses, Event.SESSION_STARTED)
        transport.simulate_unexpected_disconnect()
        assert transport.entered.wait(1)
        commands.put(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "shutdown"))
        take_event(statuses, Event.SHUTTING_DOWN, 0.5)
        thread.join(0.5)
        assert not thread.is_alive()
        assert not source.is_connected and not source.is_streaming
        assert transport.executed_start_count == 1
    finally:
        transport.release.set()
        commands.put(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "cleanup"))
        thread.join(3)


def test_async_rejection_is_terminal_and_preserves_original_audit(tmp_path) -> None:
    transport = RejectingV5Transport()
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        ble_config=BleDeviceConfig(reconnect_backoff_base_ms=1, reconnect_backoff_max_ms=1),
    )
    commands, statuses = queue.Queue(), queue.Queue()
    runtime = P2EmgRuntime(
        AppConfig(data_root_dir=str(tmp_path)), commands, statuses, source=source
    )
    thread = threading.Thread(target=runtime.run_forever)
    thread.start()
    try:
        take_event(statuses, Event.READY)
        commands.put(
            ControlCommand(
                Command.START_SESSION,
                Role.P2_EMG,
                "start",
                {"collection_mode": "emg_only", "emg_only_auto_resume_on_disconnect": True},
            )
        )
        take_event(statuses, Event.SESSION_STARTED)
        transport.reject_start = True
        transport.simulate_unexpected_disconnect()
        final = take_event(statuses, Event.SESSION_STOPPED, 1.5).payload
        assert final["resume_rejected"] is True
        assert not runtime.session_active
        assert source.link_diagnostics.reconnect_attempt_count >= 1
        assert "HW_NOT_READY" in str(final.get("resume_rejection_reason", ""))
    finally:
        commands.put(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "cleanup"))
        thread.join(3)
        assert not thread.is_alive()


def test_real_transport_cancellation_waits_for_coroutine_cleanup() -> None:
    import asyncio

    from emg_client.emg.ble_source import BleakGattTransport

    entered, settled = threading.Event(), threading.Event()
    transport = BleakGattTransport()
    errors: list[Exception] = []

    async def wait_gatt() -> None:
        try:
            entered.set()
            await asyncio.sleep(10)
        finally:
            await asyncio.sleep(0.02)
            settled.set()

    def run() -> None:
        try:
            transport._run_coro(wait_gatt(), timeout_s=10)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(1)
        transport.cancel_pending()
        thread.join(0.5)
        assert not thread.is_alive() and settled.is_set() and errors
    finally:
        transport.close()
        thread.join(1)


def test_reconnect_drains_old_epoch_before_background_reset() -> None:
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        ble_config=BleDeviceConfig(reconnect_backoff_base_ms=1, reconnect_backoff_max_ms=1),
    )
    packets = MockEmgSource(sample_rate_hz=source.sample_rate_hz, segments_per_packet=6)
    source.connect()
    source.start_stream()
    source.enable_background_control()
    try:
        transport.push_fad3_packet(packets.build_next_fad3_packet())
        assert not source._attempt_auto_reconnect(recover_phase2=True)
        assert not source.control_busy
        old = source.read_batch(0)
        assert old is not None and old.sample_count == 6
        source._attempt_auto_reconnect(recover_phase2=True)
        assert source._control_thread is not None
        source._control_thread.join(1)
        assert not source.control_busy
        source.poll_control()
        # Next stream_id after reconnect is 2
        packets2 = MockEmgSource(
            sample_rate_hz=source.sample_rate_hz,
            segments_per_packet=6,
            stream_id=source.active_stream_id,
        )
        transport.push_fad3_packet(packets2.build_next_fad3_packet())
        new = source.read_batch(0)
        assert new is not None
        assert new.clock_epoch_id > old.clock_epoch_id
        assert new.stream_id == 2
        assert new.seq_start == old.seq_start + old.sample_count
        assert source.notification_accounting()["discarded"] == 0
    finally:
        source.disconnect()
