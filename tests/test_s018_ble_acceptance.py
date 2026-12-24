"""Mock-only acceptance, failure evidence, notification accounting and transport cancellation."""

from __future__ import annotations

import asyncio
import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from emg_client.acceptance import cli
from emg_client.acceptance.ble import LinkAcceptance, VirtualClock
from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand, ControlCommandType, ProcessRole
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleakGattTransport,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
)
from emg_client.emg.contracts import BleConstants
from emg_client.emg.mock_source import MockEmgSource
from emg_client.processes.p2_emg import P2EmgRuntime


def forbid_real_ble(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Mock acceptance touched a real BLE constructor or scanner")

    monkeypatch.setattr(BleakGattTransport, "__init__", forbidden)
    monkeypatch.setattr("bleak.BleakClient", forbidden)
    monkeypatch.setattr("bleak.BleakScanner", forbidden)


def run_link(tmp_path, monkeypatch, *, transport=None, phase_hook=None, selection="1", extra=()):
    forbid_real_ble(monkeypatch)
    monkeypatch.setattr(
        cli,
        "LinkAcceptance",
        lambda options, evidence: LinkAcceptance(
            options,
            evidence,
            transport=transport,
            input_fn=lambda _: selection,
            phase_hook=phase_hook,
        ),
    )
    code = cli.main(
        [
            "--mode",
            "mock",
            "--suite",
            "link",
            "--duration-seconds",
            "6",
            "--restart-seconds",
            "0.1",
            "--stop-seconds",
            "0.1",
            "--recovery-seconds",
            "10",
            "--output-root",
            str(tmp_path / "with spaces"),
            *extra,
        ]
    )
    (report_path,) = (tmp_path / "with spaces").glob("*/report.json")
    return code, json.loads(report_path.read_text()), report_path.parent


def test_full_mock_link_phases_heartbeat_and_separate_rate_windows(tmp_path, monkeypatch):
    code, report, directory = run_link(tmp_path, monkeypatch)
    assert code == 0
    assert report["simulated"] and report["hardware_acceptance"] == "not_evaluated"
    assert report["outcome"] == "completed"
    phases = {item["name"]: item for item in report["phases"]}
    stable = phases["stable_stream"]
    assert stable["samples"] == 12000
    assert stable["arrival_hz"] == 2000
    assert stable["after"]["link"]["wire_protocol"] == BleConstants.WIRE_PROTOCOL_V5
    assert stable["after"]["link"]["set_config_sent_count"] >= 1
    assert stable["after"]["link"]["start_stream_sent_count"] >= 1
    assert stable["counter_deltas"]["stream"]["duplicate_tick_count"] == 0
    assert stable["after"]["reorder_quality"]["reorder_mode"] == "active"
    assert phases["stop_hold"]["still_connected"]
    assert phases["controlled_disconnect"]["recovery_observed"]
    assert not phases["controlled_disconnect"]["stable_rate_window"]
    assert phases["recovered_stream"]["max_host_gap_ms"] <= 10
    assert phases["recovered_stream"]["arrival_hz"] == pytest.approx(2000.0)
    counts = report["link_final"]["notifications"]
    assert counts["received"] == counts["dequeued"]
    assert counts["pending"] == counts["overflow"] == counts["discarded"] == 0
    assert report["cleanup"]["ble"] == {"disconnected": True, "errors": []}
    assert (directory / "timeline.jsonl").is_file()
    assert Path(report["environment"]["executable"]).is_file()


@pytest.mark.parametrize(
    "fault, expected",
    [
        ("no_target", "no_target"),
        ("connect", "connection_failed"),
        ("zero", "zero_samples"),
        ("reconnect", "reconnect_not_completed"),
        ("cancel", "cancelled"),
        ("scan_error", "error"),
        ("cleanup", "cleanup_failed"),
    ],
)
def test_failure_paths_keep_report_and_cleanup(tmp_path, monkeypatch, fault, expected):
    transport = SimulatedBleGattTransport(discovered_devices=[] if fault == "no_target" else None)
    if fault == "connect":
        transport.connect_failures_remaining = 1
    if fault == "scan_error":

        def fail_scan(_):
            raise RuntimeError("simulated scan failure")

        transport.discover = fail_scan
    if fault == "cleanup":

        def fail_close():
            raise RuntimeError("simulated cleanup failure")

        transport.close = fail_close

    def hook(phase, runner):
        if fault == "cancel" and phase == "stable_stream":
            raise KeyboardInterrupt()
        if fault == "zero":
            runner.emit_mock_packets = False
        if fault == "reconnect" and phase == "controlled_disconnect":
            transport.connect_failures_remaining = 3

    code, report, directory = run_link(tmp_path, monkeypatch, transport=transport, phase_hook=hook)
    assert code == (130 if fault == "cancel" else 2)
    assert report["outcome"] == expected
    assert report["errors"]
    assert report["cleanup"]["ble"]["disconnected"]
    assert not transport.is_connected()
    assert (directory / "errors.log").read_text()
    assert report["finished_utc"]


def test_multiple_targets_require_selection_and_reuse_identity(tmp_path, monkeypatch):
    class DeviceHandle:
        def __deepcopy__(self, memo):
            raise AssertionError("Native device handles must never be copied for JSON evidence")

    handle = DeviceHandle()
    target = BleDiscoveredDevice("AA:BB:CC:DD:EE:02", "wristband2", raw_device=handle)
    transport = SimulatedBleGattTransport(
        discovered_devices=[
            BleDiscoveredDevice("AA:BB:CC:DD:EE:01", "wristband2"),
            target,
        ]
    )
    code, report, _ = run_link(tmp_path, monkeypatch, transport=transport, selection="2")
    assert code == 0
    assert report["device"]["device_id"] == target.device_id
    assert transport._last_raw_device is handle


def test_multiple_targets_invalid_selection_is_not_auto_connected(tmp_path, monkeypatch):
    transport = SimulatedBleGattTransport()
    code, report, _ = run_link(tmp_path, monkeypatch, transport=transport, selection="99")
    assert code == 2 and report["outcome"] == "multiple_targets"
    assert transport.connect_call_count == 0


def test_exact_target_uses_fast_discovery_on_initial_connect_and_reconnect(tmp_path, monkeypatch):
    class TargetTransport(SimulatedBleGattTransport):
        find_calls = 0

        def find_device(self, device_id, timeout_s):
            self.find_calls += 1
            return self.discovered_devices[0]

        def discover(self, timeout_s):
            pytest.fail("Known target should not wait for a complete scan")

    transport = TargetTransport()
    code, _, _ = run_link(
        tmp_path, monkeypatch, transport=transport, extra=("--device-id", "AA:BB:CC:DD:EE:01")
    )
    assert code == 0 and transport.find_calls == 2


def test_malformed_packet_is_preserved_in_phase_diagnostics(tmp_path, monkeypatch):
    def hook(phase, runner):
        if phase == "stable_stream":
            runner.mock_packets.inject_invalid_header()

    code, report, _ = run_link(tmp_path, monkeypatch, phase_hook=hook)
    assert code == 0
    phase = next(p for p in report["phases"] if p["name"] == "stable_stream")
    assert phase["counter_deltas"]["link"]["ingress_bad_header_count"] == 1
    assert 0 < phase["samples"] < 12000
    assert phase["arrival_hz"] < 2000
    assert report["hardware_acceptance"] == "not_evaluated"


def test_notification_overflow_discard_and_stop_drain_are_accounted(monkeypatch):
    forbid_real_ble(monkeypatch)
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        notification_queue_size=2,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
    )
    packets = MockEmgSource(sample_rate_hz=source.sample_rate_hz)
    source.connect()
    source.start_stream()
    for _ in range(4):
        transport.push_fad3_packet(packets.build_next_fad3_packet())
    assert source.notification_accounting() == {
        "received": 4,
        "enqueued": 2,
        "dequeued": 0,
        "overflow": 2,
        "discarded": 0,
        "inactive": 0,
        "bad_header": 0,
        "wrong_stream": 0,
        "pending": 2,
    }
    source.stop_stream()
    source.start_stream()
    assert source.notification_accounting()["discarded"] == 2
    packets._stream_id = source.active_stream_id
    packets._device_slot_cursor = 0
    packets._next_packet_seq = 0
    output = queue.Queue()
    runtime = P2EmgRuntime(
        AppConfig(), queue.Queue(), queue.Queue(), source=source, emg_data_queue=output
    )
    transport.push_fad3_packet(b"invalid")
    transport.push_fad3_packet(packets.build_next_fad3_packet())
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.STOP_SESSION,
            ProcessRole.P2_EMG,
            "stop",
        )
    )
    batch = output.get_nowait().raw_batch
    assert batch.sample_count == BleConstants.FAD3_DEFAULT_MAX_N and batch.source_kind == "mock"
    assert runtime.sample_accounting.enqueued == BleConstants.FAD3_DEFAULT_MAX_N
    counts = source.notification_accounting()
    assert (
        counts["received"]
        == counts["dequeued"]
        + counts["discarded"]
        + counts["overflow"]
        + counts["bad_header"]
        + counts["wrong_stream"]
    )
    assert counts["pending"] == 0
    assert counts["bad_header"] == 1
    source.disconnect()


def test_plain_mock_p2_does_not_construct_real_transport(monkeypatch):
    forbid_real_ble(monkeypatch)
    runtime = P2EmgRuntime(AppConfig(), queue.Queue(), queue.Queue())
    assert runtime.source.source_kind == "mock"
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.SHUTDOWN,
            ProcessRole.P2_EMG,
            "shutdown",
        )
    )


def test_adapter_fast_find_preserves_raw_ble_device(monkeypatch):
    raw = SimpleNamespace(address="AA:BB:CC:DD:EE:01", name="late-name")
    adv = SimpleNamespace(
        local_name=None, rssi=-40, service_uuids=[BleConstants.SERVICE_UUID_PRIMARY]
    )

    class Scanner:
        def __init__(self, detection_callback, *, scanning_mode):
            self.callback = detection_callback

        async def start(self):
            self.callback(raw, adv)

        async def stop(self):
            pass

    monkeypatch.setattr("bleak.BleakScanner", Scanner)
    transport = BleakGattTransport()
    try:
        found = transport.find_device("aa:bb:cc:dd:ee:01", 30)
        assert found.raw_device is raw
        assert found.rssi == -40 and found.matched_by_service
    finally:
        transport.close()
    assert not any(t.name == "bleak-gatt-loop" for t in threading.enumerate())


def test_adapter_timeout_cancels_pending_operation_and_closes_loop():
    cancelled = threading.Event()

    async def operation():
        try:
            await asyncio.sleep(30)
        finally:
            cancelled.set()

    transport = BleakGattTransport()
    with pytest.raises(TimeoutError):
        transport._run_coro(operation(), timeout_s=0.01)
    transport.close()
    assert cancelled.is_set()
    assert not any(t.name == "bleak-gatt-loop" for t in threading.enumerate())


def test_partial_reconnect_failure_releases_each_established_link(monkeypatch):
    forbid_real_ble(monkeypatch)
    transport = SimulatedBleGattTransport()
    clock = VirtualClock()
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        max_reconnect_attempts=2,
    )
    source.connect()
    source.start_stream()
    transport.simulate_unexpected_disconnect()

    def fail_subscription(callback):
        raise RuntimeError("FAD2 subscription failed after connection")

    transport.subscribe_fad2 = fail_subscription
    assert source.read_batch(0) is None
    assert source.link_diagnostics.reconnect_failure_count == 2
    assert not transport.is_connected()
    assert transport.disconnect_call_count >= 3
    source.disconnect()


def test_cli_help_and_invalid_duration_from_path_with_spaces(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "ble_acceptance.py"
    help_run = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_run.returncode == 0 and "--review-run" in help_run.stdout
    invalid = subprocess.run(
        [sys.executable, str(script), "--duration-seconds", "nan"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode == 2 and "finite" in invalid.stderr
