"""Recovery regressions use simulated advertisements/clients only; no radio access."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from emg_client.acceptance.ble import LinkAcceptance, LinkOptions, VirtualClock
from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleakGattTransport,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
)
from emg_client.emg.contracts import BleConstants
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import get_platform_bundle

TARGET = "AA:BB:CC:DD:EE:01"


def descriptor(raw):
    return BleDiscoveredDevice(
        TARGET, "wristband2", service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,), raw_device=raw
    )


@pytest.mark.parametrize("advertising", [True, False])
def test_reconnect_requires_fresh_exact_target_advertisement(advertising):
    old, fresh = object(), object()
    clock = VirtualClock()
    transport = SimulatedBleGattTransport(discovered_devices=[descriptor(old)])
    source = BleakEmgSource(
        TARGET, transport=transport, source_kind="mock", max_reconnect_attempts=1,
        clock_fn=clock.now, sleep_fn=clock.sleep,
    )
    source.cache_discovered_device(descriptor(old))
    source.connect()
    source.start_stream()
    transport.simulate_unexpected_disconnect()
    # Power cycling can replace the platform descriptor or leave the target absent.
    transport.discovered_devices = [descriptor(fresh)] if advertising else [
        BleDiscoveredDevice("AA:BB:CC:DD:EE:02", "wristband2-other")
    ]
    try:
        source.read_batch(0)
        if advertising:
            assert transport._last_raw_device is fresh
            assert source.is_connected
        else:
            assert transport.connect_call_count == 1
            assert not source.is_connected
    finally:
        source.disconnect()


def fake_clients(monkeypatch, *, fail_connect=False, fail_cleanup=False):
    clients = []

    class Client:
        def __init__(self, target, **kwargs):
            self.callback = kwargs["disconnected_callback"]
            self.services = SimpleNamespace(
                get_service=lambda _: object(),
                get_characteristic=lambda _: object(),
            )
            self.is_connected = False
            self.mtu_size = 247
            clients.append(self)

        async def connect(self):
            if fail_connect:
                self.callback(self)
                raise RuntimeError("failed to discover services, device disconnected")
            self.is_connected = True

        async def disconnect(self):
            self.is_connected = False
            self.callback(self)
            if fail_cleanup:
                raise BrokenPipeError("cleanup pipe closed")

    monkeypatch.setattr("bleak.BleakClient", Client)
    transport = BleakGattTransport(get_platform_bundle(HostPlatform.WINDOWS).ble)
    return transport, clients


def test_failed_connect_cleanup_preserves_original_error_and_releases_owner(monkeypatch):
    transport, clients = fake_clients(monkeypatch, fail_connect=True, fail_cleanup=True)
    disconnects = []
    try:
        with pytest.raises(RuntimeError, match="failed to discover services"):
            transport.connect(TARGET, disconnect_cb=lambda: disconnects.append(1))
        assert not disconnects
        assert transport._client is None
        events = transport.connection_events
        assert [event["event"] for event in events] == [
            "native_connect_started", "native_disconnected", "native_connect_failed",
            "native_disconnect_requested",
        ]
        assert events[1]["connection_ready"] is False
        assert events[2]["error"] == "failed to discover services, device disconnected"
        assert events[3]["reason"] == "connect_failed"
        assert all(event["host_mono_ns"] > 0 and event["wall_time_ns"] > 0 for event in events)
    finally:
        transport.close()


def test_old_and_intentional_disconnect_callbacks_cannot_break_new_connection(monkeypatch):
    transport, clients = fake_clients(monkeypatch)
    disconnects = []
    try:
        transport.connect(TARGET, disconnect_cb=lambda: disconnects.append("old"))
        transport.disconnect()
        transport.connect(TARGET, disconnect_cb=lambda: disconnects.append("new"))
        clients[0].callback(clients[0])
        assert disconnects == []
        clients[1].callback(clients[1])
        clients[1].callback(clients[1])
        assert disconnects == ["new"]
    finally:
        transport.close()


def test_timeout_waits_for_cancelled_operation_cleanup():
    finished = []

    async def operation():
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.03)
            finished.append(True)

    transport = BleakGattTransport()
    try:
        with pytest.raises(TimeoutError):
            transport._run_coro(operation(), timeout_s=0.01)
        assert finished == [True]
    finally:
        transport.close()


@pytest.mark.parametrize("failures", [3, 100])
def test_recovery_uses_time_window_instead_of_three_attempt_limit(tmp_path, failures):
    evidence = EvidenceRun(tmp_path, "mock", {})

    def hook(phase, runner):
        if phase == "controlled_disconnect":
            runner.transport.connect_failures_remaining = failures

    runner = LinkAcceptance(
        LinkOptions(duration_seconds=0.1, restart_seconds=0.1, stop_seconds=0.1,
                    recovery_seconds=90),
        evidence, phase_hook=hook,
    )
    if failures == 3:
        runner.run()
        assert runner.source.link_diagnostics.reconnect_attempt_count == 4
        assert runner.source.link_diagnostics.unexpected_disconnect_count == 1
    else:
        with pytest.raises(AcceptanceFailure, match="See disconnect"):
            runner.run()
    phase = next(p for p in evidence.report["phases"] if p["name"] == "controlled_disconnect")
    if failures == 100:
        assert phase["elapsed_s"] == pytest.approx(90)
        assert not phase["reconnect_observed"]
    else:
        assert phase["elapsed_s"] < 90 and phase["post_reconnect_samples"] > 0


def test_backend_logging_covers_connect_recovery_and_cleanup(tmp_path):
    logger = logging.getLogger("bleak.backends.bluezdbus.client")
    original = logging.getLogger("bleak").level
    evidence = EvidenceRun(tmp_path, "mock", {})
    transport = SimulatedBleGattTransport()

    def hook(phase, runner):
        if phase in ("connect_start", "controlled_disconnect"):
            logger.debug("backend evidence %s", phase)

    original_close = transport.close

    def close():
        logger.debug("backend evidence cleanup")
        original_close()

    transport.close = close
    runner = LinkAcceptance(
        LinkOptions(device_id=TARGET, duration_seconds=0.1, restart_seconds=0.1, stop_seconds=0.1),
        evidence, transport=transport, phase_hook=hook,
    )
    runner.run()
    log = (evidence.path / "bleak-link.log").read_text()
    for phase in ("connect_start", "controlled_disconnect", "cleanup"):
        assert f"backend evidence {phase}" in log
    assert logging.getLogger("bleak").level == original


def test_async_backend_errors_are_recorded_not_silently_discarded(caplog):
    transport = BleakGattTransport()

    async def fail_future():
        future = asyncio.get_running_loop().create_future()
        future.set_exception(BrokenPipeError("offline injected D-Bus write failure"))
        del future
        await asyncio.sleep(0)

    try:
        transport._run_coro(fail_future())
        assert any("D-Bus write failure" in error for error in transport.async_errors)
        assert "D-Bus write failure" in caplog.text
    finally:
        transport.close()


def test_rediscovery_spends_only_remaining_window_and_never_connects_late():
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        TARGET, transport=transport, source_kind="mock", clock_fn=clock.now, sleep_fn=clock.sleep
    )
    source.connect()
    source.start_stream()
    transport.simulate_unexpected_disconnect()
    start = clock.now()
    source.set_reconnect_deadline(start + 10_000_000_000)
    timeouts = []

    def scan(seconds, **kwargs):
        timeouts.append(seconds)
        clock.sleep(seconds)
        return [descriptor(object())]

    transport.scan_devices = scan
    try:
        assert source.read_batch(0) is None
        assert timeouts == [8.0]
        assert clock.now() == start + 10_000_000_000
        assert transport.connect_call_count == 1
        assert source.link_diagnostics.reconnect_success_count == 0
    finally:
        source.disconnect()


@pytest.mark.parametrize("monitor_fails", [False, True])
def test_recovery_monitor_starts_after_confirmation_and_always_stops(tmp_path, monitor_fails):
    evidence = EvidenceRun(tmp_path, "mock", {})
    events = []

    class Monitor:
        def start(self):
            assert events == ["confirmed"]
            assert not runner.source.is_streaming
            events.append("monitor_started")
            if monitor_fails:
                raise AcceptanceFailure("monitor_unavailable", "fake monitor failure")

        def stop(self):
            events.append("monitor_stopped")

    def confirm(prompt):
        events.append("confirmed")
        return ""

    def hook(phase, runner):
        if phase == "controlled_disconnect":
            assert events[-1] == "monitor_started"
        if phase == "recovered_stream":
            assert events[-1] == "monitor_started"

    runner = LinkAcceptance(
        LinkOptions(duration_seconds=0.1, restart_seconds=0.1, stop_seconds=0.1),
        evidence, confirmation_fn=confirm, phase_hook=hook, recovery_monitor=Monitor(),
    )
    if monitor_fails:
        with pytest.raises(AcceptanceFailure, match="fake monitor"):
            runner.run()
        assert not any(p["name"] == "controlled_disconnect" for p in evidence.report["phases"])
    else:
        runner.run()
    assert events == ["confirmed", "monitor_started", "monitor_stopped"]
    assert evidence.report["cleanup"]["ble"]["disconnected"]
