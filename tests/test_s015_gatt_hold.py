"""Matched L/P probes must stop before application initialization and retain failures."""

from __future__ import annotations

import json
import queue
from types import SimpleNamespace

import pytest

from emg_client.acceptance.gatt_probe import GattProbe, run_direct_probe, run_p2_probe
from emg_client.config.models import AppConfig
from emg_client.emg.ble_source import (
    BleakGattTransport,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
)
from emg_client.emg.contracts import BleConstants
from emg_client.processes.p2_emg import P2EmgRuntime

TARGET = "AA:BB:CC:DD:EE:01"


@pytest.fixture(autouse=True)
def forbid_radio(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Mock must not construct native BLE or HCI")
    monkeypatch.setattr("bleak.BleakClient", forbidden)
    monkeypatch.setattr("bleak.BleakScanner", forbidden)
    monkeypatch.setattr(BleakGattTransport, "__init__", forbidden)
    monkeypatch.setattr("emg_client.acceptance.host_scan.HciMonitor.start", forbidden)


class Transport(SimulatedBleGattTransport):
    def __init__(self, failure=None):
        self.descriptor = object()
        super().__init__(discovered_devices=[BleDiscoveredDevice(
            TARGET, "probe", -50, (BleConstants.SERVICE_UUID_PRIMARY,),
            raw_device=self.descriptor,
        )])
        self.failure = failure
        self.calls = []
        self.reads = 0

    def scan_devices(self, timeout_s, **kwargs):
        self.calls.append(("scan", timeout_s, kwargs["device_id"]))
        return super().scan_devices(timeout_s, **kwargs)

    def connect(self, device_id, **kwargs):
        self.calls.append(("connect", device_id, kwargs["timeout_s"], tuple(kwargs["services"])))
        if self.failure == "services":
            raise RuntimeError("service discovery failed")
        return super().connect(device_id, **kwargs)

    def read_gatt_probe(self, timeout_s=3):
        self.reads += 1
        assert timeout_s == 3
        if self.failure == "read":
            raise TimeoutError("read timed out")
        if self.failure == "missing":
            return None
        return {"uuid": BleConstants.CHAR_BATTERY_LEVEL, "handle": 12,
                "value_hex": "58", "use_cached": False}


def options(path):
    return {"directory": str(path), "mode": "mock", "device_id": TARGET,
            "adapter": "hci0"}


@pytest.mark.parametrize("route", ["L", "P"])
def test_same_scan_descriptor_connect_and_hold_before_any_fad(tmp_path, route):
    transport = Transport()
    if route == "L":
        result = run_direct_probe(options(tmp_path), transport=transport)
    else:
        runtime = P2EmgRuntime(AppConfig(), queue.Queue(), queue.Queue())
        result = run_p2_probe(runtime, options(tmp_path), transport=transport)
        assert not runtime.source.is_connected
        assert not runtime.source.link_diagnostics.phase1_ready
        assert not runtime.source._keep_connection
    assert result["outcome"] == "gatt_hold_completed"
    assert result["hold_elapsed_seconds"] >= 12
    assert transport.calls == [("scan", 20, TARGET), (
        "connect", TARGET, 15, (BleConstants.SERVICE_UUID_PRIMARY,))]
    assert transport._last_raw_device is transport.descriptor
    assert transport.connect_call_count == 1 and transport.reads == 1
    assert not transport.written_opcodes
    assert not transport.fad2_subscribed and not transport.fad3_subscribed
    assert not transport.is_connected() and result["cleanup"]["disconnected"]
    assert result["simulated"] and result["att_evidence"] == "simulated"
    events = [json.loads(line) for line in
              (tmp_path / "gatt-timeline.jsonl").read_text().splitlines()]
    assert all("pid" in e and "utc" in e and "host_mono_ns" in e for e in events)
    names = [e["event"] for e in events]
    assert names.index("hold_started") < names.index("hold_finished") < names.index("read_started")
    assert names[-2:] == ["cleanup_started", "cleanup_finished"]


@pytest.mark.parametrize("failure,outcome", [
    ("services", "gatt_connect_failed"), ("read", "liveness_read_failed"),
    ("missing", "liveness_unavailable"), ("drop", "hold_disconnected"),
    ("cancel", "cancelled"),
])
@pytest.mark.parametrize("route", ["L", "P"])
def test_failure_stages_cancel_and_cleanup(tmp_path, monkeypatch, failure, outcome, route):
    transport = Transport(failure)
    original = GattProbe.sleep

    def sleep(self, seconds):
        original(self, seconds)
        if failure == "drop":
            transport.simulate_unexpected_disconnect()
        elif failure == "cancel":
            (self.directory / "cancel-probe").touch()
    monkeypatch.setattr(GattProbe, "sleep", sleep)
    if route == "L":
        result = run_direct_probe(options(tmp_path), transport=transport)
    else:
        runtime = P2EmgRuntime(AppConfig(), queue.Queue(), queue.Queue())
        result = run_p2_probe(runtime, options(tmp_path), transport=transport)
    assert result["outcome"] == outcome
    assert result["cleanup"]["disconnected"]
    assert not transport.written_opcodes and transport.reads <= 1
    assert transport.connect_call_count <= 1
    assert not transport.fad2_subscribed
    assert json.loads((tmp_path / "gatt-probe.json").read_text())["outcome"] == outcome


@pytest.mark.parametrize("route", ["L", "P"])
@pytest.mark.parametrize("case", ["no_target", "wrong_adapter", "already_connected"])
def test_invalid_target_conditions_never_enter_gatt(tmp_path, route, case):
    transport = Transport()
    if case == "no_target":
        transport.discovered_devices = []
    else:
        raw = SimpleNamespace(details={
            "path": "/org/bluez/hci1/dev_target" if case == "wrong_adapter"
                    else "/org/bluez/hci0/dev_target",
            "props": {"Connected": case == "already_connected"},
        })
        transport.discovered_devices = [BleDiscoveredDevice(TARGET, "probe", raw_device=raw)]
    if route == "L":
        result = run_direct_probe(options(tmp_path), transport=transport)
    else:
        runtime = P2EmgRuntime(AppConfig(), queue.Queue(), queue.Queue())
        result = run_p2_probe(runtime, options(tmp_path), transport=transport)
    assert result["outcome"] == {"no_target": "no_target", "wrong_adapter": "descriptor_mismatch",
                                 "already_connected": "target_already_connected"}[case]
    assert transport.connect_call_count == 0 and transport.reads == 0
