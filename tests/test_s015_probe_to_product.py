"""A passed probe must resume FAD on its existing connection, without another scan."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
from pathlib import Path

import pytest

from emg_client.acceptance.gatt_probe import run_p2_probe
from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand, ControlCommandType, ProcessRole
from emg_client.emg.contracts import V5Opcode
from emg_client.processes.p2_emg import P2EmgRuntime
from tests.test_s015_gatt_hold import Transport, forbid_radio, options

_radio_guard = forbid_radio


def command(kind, config=None):
    return ControlCommand(kind, ProcessRole.P2_EMG, "test",
                          {"session_id": "test", "config": config.to_dict()} if config else {})


def test_hold_resumes_phase1_and_three_sessions_on_exact_same_transport(tmp_path):
    config = AppConfig()
    config.emg.target_device_id = "AA:BB:CC:DD:EE:01"
    config.emg.tick_unit = "us"
    transport = Transport()
    original = transport.write_fad1

    def write(payload, **kwargs):
        assert transport.reads == 1, "No FAD before hold and fresh read"
        return original(payload, **kwargs)

    transport.write_fad1 = write
    runtime = P2EmgRuntime(config, queue.Queue(), queue.Queue())
    result = run_p2_probe(runtime, {**options(tmp_path), "continue_to_product": True},
                          transport=transport)
    try:
        assert result["outcome"] == "product_phase1_ready"
        assert result["cleanup"]["retained_for_product"]
        assert runtime.source.is_connected and runtime.source.link_diagnostics.phase1_ready
        assert transport.disconnect_call_count == 0
        assert transport.written_opcodes == [
            V5Opcode.GET_INFO_PAGE, V5Opcode.GET_INFO_PAGE, V5Opcode.GET_INFO_PAGE,
        ]
        source = runtime.source
        for _ in range(3):
            runtime.handle_command(command(ControlCommandType.START_SESSION, config))
            assert runtime.source is source and runtime.session_active
            batch = runtime.source.read_batch(0.02)
            assert batch is not None and batch.sample_count > 0
            runtime.handle_command(command(ControlCommandType.STOP_SESSION))
            assert transport.is_connected() and not runtime.session_active
        assert transport.connect_call_count == 1
        assert transport.disconnect_call_count == 0
        opcodes = transport.written_opcodes
        assert opcodes.count(V5Opcode.SET_CONFIG) == 3
        assert opcodes.count(V5Opcode.START_STREAM) == 3
        assert opcodes.count(V5Opcode.STOP_STREAM) == 3
    finally:
        runtime.handle_command(command(ControlCommandType.SHUTDOWN))
    assert not transport.is_connected()


@pytest.mark.parametrize("failure", ["services", "read", "missing", "phase1"])
def test_probe_or_phase1_failure_releases_link_and_cannot_start_collection(tmp_path, failure):
    config = AppConfig()
    config.emg.target_device_id = "AA:BB:CC:DD:EE:01"
    runtime = P2EmgRuntime(config, queue.Queue(), queue.Queue())
    transport = Transport(failure)
    if failure == "phase1":
        def fail(payload, **kwargs):
            assert payload[0] == 0x05 and payload[1] == int(V5Opcode.GET_INFO_PAGE)
            raise RuntimeError("GET_INFO_PAGE rejected")
        transport.write_fad1 = fail
    result = run_p2_probe(runtime, {**options(tmp_path), "continue_to_product": True},
                          transport=transport)
    assert result["outcome"] != "product_phase1_ready"
    assert not transport.is_connected() and not runtime.source.is_connected
    assert not runtime.session_active
    if failure == "phase1":
        assert result["outcome"] == "phase1_failed"
    runtime.handle_command(command(ControlCommandType.START_SESSION, config))
    assert not runtime.session_active
    assert transport.connect_call_count <= 1


def test_retained_link_loss_cannot_trigger_a_second_product_connection(tmp_path):
    config = AppConfig()
    config.emg.target_device_id = "AA:BB:CC:DD:EE:01"
    runtime = P2EmgRuntime(config, queue.Queue(), queue.Queue())
    transport = Transport()
    result = run_p2_probe(runtime, {**options(tmp_path), "continue_to_product": True},
                          transport=transport)
    assert result["outcome"] == "product_phase1_ready"
    transport.simulate_unexpected_disconnect()
    runtime.maintain_idle_connection()
    runtime.handle_command(command(ControlCommandType.START_SESSION, config))
    assert transport.connect_call_count == 1 and not runtime.session_active


@pytest.mark.parametrize(
    "case", ["success", "services", "phase1", "drop", "cancel", "motion_modes"],
)
def test_four_process_probe_product_stays_on_one_link_and_preserves_failure(tmp_path, case):
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text('''
import bleak, json, os
from emg_client.emg.ble_source import BleakGattTransport, SimulatedBleGattTransport
from emg_client.acceptance.host_scan import HciMonitor
def forbidden(*a, **k):
    raise AssertionError("Mock attempted native BLE or HCI")
BleakGattTransport.__init__ = forbidden
bleak.BleakScanner = forbidden
bleak.BleakClient = forbidden
HciMonitor.start = forbidden
original_connect = SimulatedBleGattTransport.connect
def once(self, *a, **k):
    if self.connect_call_count:
        raise AssertionError("Attempted a second connection")
    if os.environ["CASE"] == "services":
        raise ConnectionError("Injected service discovery failure")
    return original_connect(self, *a, **k)
SimulatedBleGattTransport.connect = once
if os.environ["CASE"] == "phase1":
    from emg_client.emg.contracts import V5Opcode
    original_write = SimulatedBleGattTransport.write_fad1
    def write(self, data, **kwargs):
        if len(data) >= 2 and data[0] == 0x05 and data[1] == int(V5Opcode.GET_INFO_PAGE):
            raise RuntimeError("Injected GET_INFO_PAGE failure")
        return original_write(self, data, **kwargs)
    SimulatedBleGattTransport.write_fad1 = write
if os.environ["CASE"] == "drop":
    from emg_client.acceptance.gatt_probe import SimulatedProductBleSource
    original_read = SimulatedProductBleSource.read_batch
    def read(self, *a, **k):
        result = original_read(self, *a, **k)
        self.transport.simulate_unexpected_disconnect()
        return result
    SimulatedProductBleSource.read_batch = read
if os.environ["CASE"] == "cancel":
    from emg_client.acceptance.gatt_probe import GattProbe
    original_sleep = GattProbe.sleep
    def sleep(self, seconds):
        original_sleep(self, seconds)
        (self.directory / "cancel-probe").touch()
    GattProbe.sleep = sleep
''')
    repo = Path(__file__).resolve().parents[1]
    out = tmp_path / "reports"
    extra_args = ["--motion-modes", "both"] if case == "motion_modes" else []
    result = subprocess.run([
        sys.executable, str(repo / "scripts/ble_acceptance.py"), "--mode", "mock",
        "--suite", "product", "--probe-before-product", "--close-after-product",
        "--tick-unit", "us", "--output-root", str(out), *extra_args,
    ], env={**os.environ, "CASE": case, "QT_QPA_PLATFORM": "offscreen",
            "PYTHONPATH": os.pathsep.join((str(guard), str(repo / "src")))},
        capture_output=True, text=True, timeout=60)
    (path,) = out.glob("*/report.json")
    report = json.loads(path.read_text())
    expected_exit = 0 if case in ("success", "motion_modes") else 2
    assert result.returncode == expected_exit, result.stdout + result.stderr
    assert report["simulated"] and report["hardware_acceptance"] == "not_evaluated"
    assert report["cleanup"]["workers"] == {"P2-EMG": 0, "P3-VISION": 0, "P4-STORAGE": 0}
    final = report["same_connection_acceptance"]["p2_final"]
    assert not final["is_connected"]
    assert final["ble_link_diagnostics"]["reconnect_attempt_count"] == 0
    if case in ("success", "motion_modes"):
        sessions = 5 if case == "motion_modes" else 3
        assert report["outcome"] == "completed"
        assert report["same_connection_acceptance"]["status"] == "same_connection_evidence_complete"
        assert len(report["artifacts"]) == sessions
        if case == "motion_modes":
            phases = [p for p in report["phases"] if p.get("motion_mode")]
            assert [p["motion_mode"] for p in phases] == [
                "whole_hand", "whole_hand", "finger_wrist", "finger_wrist",
            ]
            from zipfile import ZipFile
            for phase, artifact in zip(phases, report["artifacts"][1:], strict=True):
                with ZipFile(artifact["path"]) as bundle:
                    lines = bundle.read("motion_diagnostics.jsonl").splitlines()
                    assert lines
                    assert all(json.loads(row)["motion_mode"] == phase["motion_mode"]
                               for row in lines)
        for artifact in report["artifacts"]:
            assert all(artifact["checks"].values())
            assert artifact["quality"]["source_kind"] == "mock"
            assert artifact["csv_rows"]["emg.csv"] > 0
        diagnostics = final["ble_link_diagnostics"]
        assert diagnostics["set_config_sent_count"] == sessions
        assert diagnostics["start_stream_sent_count"] == sessions
        assert diagnostics["stop_stream_sent_count"] == sessions
        events = [json.loads(line) for line in
                  (path.parent / "gatt-timeline.jsonl").read_text().splitlines()]
        names = [item["event"] for item in events]
        assert names.index("read_finished") < names.index("phase1_connected")
        assert names.index("phase1_connected") < names.index("phase2_started")
    else:
        assert report["outcome"] == {
            "services": "gatt_connect_failed", "phase1": "phase1_failed",
            "drop": "product_error", "cancel": "cancelled",
        }[case]
        if case != "drop":
            assert not report["artifacts"]
            assert final["ble_link_diagnostics"]["start_stream_sent_count"] == 0


@pytest.mark.parametrize("args", [
    ["--suite", "link"], ["--suite", "product"],
    ["--suite", "product", "--close-after-product", "--mode", "real",
     "--device-id", "AA:BB:CC:DD:EE:01"],
])
def test_cli_rejects_unbounded_or_unmonitored_probe_product(args):
    from emg_client.acceptance.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--probe-before-product", *args])
    assert exc.value.code == 2


@pytest.mark.parametrize("failure,expected", [
    (None, None), ("capture", "incomparable"), ("read", "liveness_evidence_insufficient"),
    ("window", "hold_window_insufficient"), ("interval", "interval_counterexample"),
    ("timeout", "incomparable"), ("disconnect", "retained_connection_lost"),
    ("cleanup", "connection_cleanup_unconfirmed"),
])
def test_real_final_report_requires_trace_liveness_single_link_and_cleanup(
    tmp_path, monkeypatch, failure, expected,
):
    from emg_client.acceptance.evidence import EvidenceRun, write_json
    from emg_client.acceptance.gatt_probe import finalize_product_probe

    evidence = EvidenceRun(tmp_path, "real", {})
    write_json(evidence.path / "gatt-probe.json", {
        "outcome": "product_phase1_ready", "device_id": "AA:BB:CC:DD:EE:01",
        "read_finished_utc": "2026-11-28T10:00:00+00:00",
    })
    evidence.report["hci_monitor"] = {
        "ready": True, "stopped": True, "exit_code": 124 if failure == "timeout" else 0}
    evidence.report["same_connection_acceptance"] = {"p2_final": {
        "is_connected": failure == "cleanup", "acceptance_transport_errors": [],
        "ble_link_diagnostics": {"reconnect_attempt_count": 0},
    }}

    def extract(*args, **kwargs):
        assert kwargs["att_until_utc"] == "2026-11-28T10:00:00+00:00"
        return {"classification": "incomparable" if failure == "capture"
                else "target_trace_recorded", "issues": [],
                "fresh_read_confirmed": failure != "read",
                "hold_supervision_windows": 2 if failure == "window" else 3,
                "interval_within_request": failure != "interval",
                "disconnects": [{"reason": 8 if failure == "disconnect" else 0x16}]}
    monkeypatch.setattr("emg_client.acceptance.gatt_trace.extract_trace", extract)
    assert finalize_product_probe(evidence, "hci0") == expected
    assert (evidence.path / "gatt-hci-analysis.json").exists()
