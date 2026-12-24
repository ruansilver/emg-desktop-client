"""Two bounded HCI windows cover early command failures without timing out at the prompt."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from emg_client.acceptance import cli
from emg_client.acceptance.ble import LinkAcceptance, LinkOptions
from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun
from emg_client.emg.ble_source import BleakGattTransport
from emg_client.platform_adapters.base import HostPlatform


class Monitor:
    def __init__(self, name, events):
        self.name = name
        self.events = events
        self.ready = False
        self.result = {}

    def start(self):
        self.ready = True
        self.result["ready"] = True
        self.events.append(self.name + "_start")

    def stop(self):
        if not self.result.get("stopped"):
            self.events.append(self.name + "_stop")
            self.result.update(stopped=True, exit_code=0)


@pytest.mark.parametrize("failure", [None, "stop", "cancel"])
def test_initial_capture_covers_stop_failure_and_does_not_run_during_operator_wait(
    tmp_path, failure,
):
    events = []
    initial, recovery = Monitor("initial", events), Monitor("recovery", events)
    initial.start()
    evidence = EvidenceRun(tmp_path, "mock", {})

    def confirm(prompt):
        assert initial.result["stopped"]
        assert not recovery.ready
        events.append("confirmation")
        if failure == "cancel":
            raise KeyboardInterrupt()
        return ""

    def hook(phase, runner):
        if phase == "stop_hold" and failure == "stop":
            assert not initial.result.get("stopped")
            raise AcceptanceFailure("stream_stop_failed", "injected no stop ACK")
        if phase == "recovered_stream":
            assert recovery.ready and not recovery.result.get("stopped")

    runner = LinkAcceptance(
        LinkOptions(duration_seconds=0.1, restart_seconds=0.1, stop_seconds=0.1), evidence,
        initial_monitor=initial, recovery_monitor=recovery,
        confirmation_fn=confirm, phase_hook=hook,
    )
    if failure is not None:
        with pytest.raises(KeyboardInterrupt if failure == "cancel" else AcceptanceFailure):
            runner.run()
    else:
        runner.run()
        assert events == ["initial_start", "initial_stop", "confirmation",
                          "recovery_start", "recovery_stop"]
    assert initial.result["stopped"] and recovery.result["stopped"]
    assert evidence.report["cleanup"]["ble"]["disconnected"]


def test_cli_link_starts_initial_capture_before_discovery_and_keeps_both_results(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(cli, "detect_host_platform", lambda: HostPlatform.LINUX)
    def no_radio(*args, **kwargs):
        pytest.fail("No native BLE in monitoring regression")

    monkeypatch.setattr(BleakGattTransport, "__init__", no_radio)
    events = []
    evidence = EvidenceRun(tmp_path, "real", {})

    class FakeMonitor(Monitor):
        def __init__(self, directory, controller, seconds):
            assert controller == "hci0"
            super().__init__("initial" if Path(directory).name == "hci-initial" else "recovery",
                             events)

    class Runner:
        def __init__(self, options, evidence, *, initial_monitor, recovery_monitor):
            assert initial_monitor.ready and not recovery_monitor.ready

        def run(self):
            events.append("runner")
            raise AcceptanceFailure("stream_stop_failed", "injected no stop ACK")

    monkeypatch.setattr(cli, "EvidenceRun", lambda *args: evidence)
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {})
    monkeypatch.setattr(cli, "HciMonitor", FakeMonitor)
    monkeypatch.setattr(cli, "LinkAcceptance", Runner)
    assert cli.main(["--mode", "real", "--suite", "link", "--hci-monitor",
                     "--duration-seconds", "30", "--output-root", str(tmp_path)]) == 2
    report = json.loads((evidence.path / "report.json").read_text())
    assert events.index("initial_start") < events.index("runner") < events.index("initial_stop")
    assert report["hci_initial_monitor"]["ready"]
    assert report["hci_initial_monitor"]["stopped"]
    assert report["hci_initial_analysis"]["classification"] == "initial_link_trace_recorded"
    assert not report["hci_monitor"].get("ready")


@pytest.mark.parametrize("failure", [None, "stop", "cancel", "monitor"])
def test_cli_stop_only_capture_never_prepares_recovery_and_keeps_failures(
    tmp_path, monkeypatch, failure,
):
    monkeypatch.setattr(cli, "detect_host_platform", lambda: HostPlatform.LINUX)
    def no_radio(*args, **kwargs):
        pytest.fail("No native BLE in monitoring regression")

    monkeypatch.setattr(BleakGattTransport, "__init__", no_radio)
    events = []
    evidence = EvidenceRun(tmp_path, "real", {})

    class FakeMonitor(Monitor):
        def __init__(self, directory, controller, seconds):
            assert Path(directory).name == "hci-initial", "No recovery capture is needed"
            assert controller == "hci0"
            assert 30 + 30 + 5 + 10 <= seconds <= 300
            super().__init__("initial", events)

        def start(self):
            if failure == "monitor":
                raise AcceptanceFailure("monitor_unavailable", "injected monitor failure")
            super().start()

    class Runner:
        def __init__(self, options, evidence, *, initial_monitor, recovery_monitor):
            assert options.skip_disconnect and options.sample_rate == 1000
            assert initial_monitor.ready and recovery_monitor is None

        def run(self):
            events.append("runner")
            try:
                if failure == "stop":
                    raise AcceptanceFailure("stream_stop_failed", "injected no stop ACK")
                if failure == "cancel":
                    raise KeyboardInterrupt()
            finally:
                events.append("transport_closed")

    monkeypatch.setattr(cli, "EvidenceRun", lambda *args: evidence)
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {})
    monkeypatch.setattr(cli, "HciMonitor", FakeMonitor)
    monkeypatch.setattr(cli, "LinkAcceptance", Runner)
    code = cli.main(["--mode", "real", "--suite", "link", "--hci-monitor",
                     "--skip-disconnect", "--sample-rate", "1000",
                     "--duration-seconds", "30", "--output-root", str(tmp_path)])
    report = json.loads((evidence.path / "report.json").read_text())
    assert code == (0 if failure is None else 130 if failure == "cancel" else 2)
    if failure == "monitor":
        assert events == ["initial_stop"]
    else:
        assert events == ["initial_start", "runner", "transport_closed", "initial_stop"]
        assert report["hci_initial_analysis"]["classification"] == "initial_link_trace_recorded"
    assert report["hci_initial_scope"] == "scan_through_final_stop"
    assert report["recovery_validation"] == "skipped_by_operator"
    assert "hci_monitor" not in report
    if failure == "stop":
        assert report["outcome"] == "stream_stop_failed"


def test_stop_only_mock_keeps_capture_until_cleanup_and_never_requests_power_cycle(tmp_path):
    events = []
    initial = Monitor("initial", events)
    initial.start()
    evidence = EvidenceRun(tmp_path, "mock", {})

    def no_prompt(prompt):
        pytest.fail("Stop-only diagnostics must not ask the user to cycle power")

    def hook(phase, runner):
        assert phase not in ("disconnect_readiness", "controlled_disconnect")
        assert not initial.result.get("stopped")

    runner = LinkAcceptance(
        LinkOptions(sample_rate=1000, duration_seconds=0.1, restart_seconds=0.1,
                    stop_seconds=0.1, skip_disconnect=True),
        evidence, initial_monitor=initial, confirmation_fn=no_prompt, phase_hook=hook,
    )
    runner.run()
    assert events == ["initial_start", "initial_stop"]
    assert evidence.report["recovery_validation"] == "skipped_by_operator"
    assert evidence.report["cleanup"]["ble"]["disconnected"]
    assert evidence.report["link_final"]["link"]["stop_stream_sent_count"] == 2
