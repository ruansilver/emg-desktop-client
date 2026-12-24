"""Initial GATT failures must be captured before any wristband command or collection."""

from __future__ import annotations

import json

import pytest

from emg_client.acceptance import cli
from emg_client.acceptance.ble import LinkAcceptance, LinkOptions
from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun
from emg_client.emg.ble_source import BleakGattTransport, SimulatedBleGattTransport
from emg_client.platform_adapters.base import HostPlatform


def forbid_native_ble(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Connection probe tests must use injected transports only")

    monkeypatch.setattr("bleak.BleakClient", forbidden)
    monkeypatch.setattr("bleak.BleakScanner", forbidden)
    monkeypatch.setattr(BleakGattTransport, "__init__", forbidden)


@pytest.mark.parametrize("fails", [False, True])
def test_connection_probe_does_not_enter_application_protocol(tmp_path, monkeypatch, fails):
    forbid_native_ble(monkeypatch)
    transport = SimulatedBleGattTransport(connect_failures_remaining=int(fails))
    evidence = EvidenceRun(tmp_path, "mock", {})
    runner = LinkAcceptance(
        LinkOptions(device_id="AA:BB:CC:DD:EE:01"), evidence, transport=transport,
    )
    if fails:
        with pytest.raises(AcceptanceFailure) as error:
            runner.run(connect_only=True)
        assert error.value.outcome == "gatt_connect_failed"
        assert evidence.report["gatt_probe"]["error_type"] == "ConnectionError"
    else:
        assert runner.run(connect_only=True) == "AA:BB:CC:DD:EE:01"
        assert evidence.report["gatt_probe"]["connected"]
        assert evidence.report["gatt_probe"]["active_service_uuid"].startswith("0000fade-")
    assert not transport.is_connected()
    assert not transport.written_opcodes
    assert not transport.fad2_subscribed and not transport.fad3_subscribed
    assert transport.connect_call_count == 1
    assert [p["name"] for p in evidence.report["phases"]] == ["discovery", "gatt_connect"]
    assert not (evidence.path / "fad3-packets.bin").exists()
    assert evidence.report["cleanup"]["ble"]["disconnected"]


@pytest.mark.parametrize("result", ["success", "connect_failure", "monitor_failure", "cancel"])
def test_cli_initial_monitor_precedes_probe_and_stops_after_transport_cleanup(
    tmp_path, monkeypatch, capsys, result,
):
    monkeypatch.setattr(cli, "detect_host_platform", lambda: HostPlatform.LINUX)
    forbid_native_ble(monkeypatch)
    evidence = EvidenceRun(tmp_path, "real", {})
    order = []

    class Monitor:
        def __init__(self, path, adapter, seconds):
            assert adapter == "hci0"
            assert seconds >= 30 + 15  # discovery + native connect, before teardown margin
            self.ready = False
            self.result = {"ready": False}

        def start(self):
            order.append("monitor_started")
            if result == "monitor_failure":
                raise AcceptanceFailure("monitor_unavailable", "fake monitor permission failure")
            self.ready = True
            self.result["ready"] = True

        def stop(self):
            order.append("monitor_stopped")
            self.result.update(stopped=True, exit_code=0)

    class Runner:
        def __init__(self, options, evidence):
            assert options.scan_adapter == "hci0"

        def run(self, *, connect_only):
            assert connect_only
            assert order == ["monitor_started"]
            order.append("probe")
            try:
                if result == "connect_failure":
                    raise AcceptanceFailure("gatt_connect_failed", "services disconnected")
                if result == "cancel":
                    raise KeyboardInterrupt()
                return "AA:BB:CC:DD:EE:01"
            finally:
                order.append("transport_closed")

    monkeypatch.setattr(cli, "EvidenceRun", lambda *args: evidence)
    monkeypatch.setattr(cli, "HciMonitor", Monitor)
    monkeypatch.setattr(cli, "LinkAcceptance", Runner)
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {})
    code = cli.main(["--mode", "real", "--suite", "connect", "--hci-monitor",
                     "--device-id", "AA:BB:CC:DD:EE:01", "--output-root", str(tmp_path)])
    if result == "monitor_failure":
        assert order == ["monitor_started", "monitor_stopped"]
    else:
        assert order == ["monitor_started", "probe", "transport_closed", "monitor_stopped"]
        assert evidence.report["hci_analysis"]["classification"] == "connection_trace_recorded"
    assert code == (0 if result == "success" else 130 if result == "cancel" else 2)
    assert evidence.report["hci_scope"] == "initial_connection"
    if result == "success":
        assert evidence.report["outcome"] == "gatt_connected"
    if result == "connect_failure":
        assert "services disconnected" in capsys.readouterr().out


def test_mock_connection_cli_stays_offline_and_preserves_simulated_label(tmp_path, monkeypatch):
    forbid_native_ble(monkeypatch)
    code = cli.main(["--mode", "mock", "--suite", "connect", "--output-root", str(tmp_path)])
    (report_path,) = tmp_path.glob("*/report.json")
    report = json.loads(report_path.read_text())
    assert code == 0 and report["outcome"] == "gatt_connected"
    assert report["simulated"] and report["hardware_acceptance"] == "not_evaluated"
    assert report["gatt_probe"]["connected"]


def test_connection_probe_cannot_enable_privileged_monitor_in_mock(tmp_path):
    with pytest.raises(SystemExit) as error:
        cli.main(["--mode", "mock", "--suite", "connect", "--hci-monitor",
                  "--output-root", str(tmp_path)])
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_probe_does_not_claim_success_when_link_drops_during_mtu_query(tmp_path, monkeypatch):
    forbid_native_ble(monkeypatch)

    class DropDuringMtu(SimulatedBleGattTransport):
        def connect(self, *args, **kwargs):
            result = super().connect(*args, **kwargs)
            self.simulate_unexpected_disconnect()
            return result

    evidence = EvidenceRun(tmp_path, "mock", {})
    runner = LinkAcceptance(LinkOptions(device_id="AA:BB:CC:DD:EE:01"), evidence,
                            transport=DropDuringMtu())
    with pytest.raises(AcceptanceFailure, match="link lost"):
        runner.run(connect_only=True)
    assert evidence.report["gatt_probe"]["connected"] is False
    assert evidence.report["cleanup"]["ble"]["disconnected"]
