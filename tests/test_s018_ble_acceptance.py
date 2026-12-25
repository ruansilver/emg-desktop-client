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
from emg_client.emg.contracts import BleConstants, V5ErrCode, V5Opcode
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


@pytest.mark.parametrize("max_pkt_n", [6, 14])
def test_max_pkt_n_default_and_large_packet_mock_with_device_info_and_stats(
    tmp_path, monkeypatch, max_pkt_n
):
    code, report, _ = run_link(
        tmp_path,
        monkeypatch,
        extra=(
            "--sample-rate",
            "1000",
            "--max-pkt-n",
            str(max_pkt_n),
            "--duration-seconds",
            "1",
            "--restart-seconds",
            "0.5",
            "--stop-seconds",
            "0.2",
            "--skip-disconnect",
        ),
    )
    assert code == 0
    assert report["outcome"] == "completed"
    assert report["ble_config"]["max_pkt_n"] == max_pkt_n
    expected_mtu = 498 if max_pkt_n > BleConstants.FAD3_DEFAULT_MAX_N else BleConstants.REQUEST_MTU
    assert report["link_final"]["link"]["negotiated_mtu"] == expected_mtu
    assert report["link_final"]["link"]["effective_n_max"] == max_pkt_n
    assert report["link_final"]["link"]["max_notification_bytes"] == 18 + 34 * max_pkt_n

    info = report["device_info"]
    assert info == report["link_final"]["device_info"]
    assert info["fw_version_str"] == "1.2.1"
    assert info["device_uid_hex"] == "1122334455667788"
    assert info["rhs_regs"] == [0x00C6, 0x0010, 0x0000, 0x0000, 0x0000, 0x00A8]
    assert info["rhs_regs_hex"] == ["0x00C6", "0x0010", "0x0000", "0x0000", "0x0000", "0x00A8"]
    assert set(info["rhs_regs_named"]) == {"R0", "R1", "R4", "R5", "R6", "R7"}
    assert info["rhs_regs_named"]["R0"]["hex"] == "0x00C6"
    assert info["rhs_regs_named"]["R7"]["hex"] == "0x00A8"
    assert info["conn_interval_1250us"] == 6
    assert info["conn_interval_ms"] == pytest.approx(7.5)

    for phase_name in ("stable_stream", "stop_hold", "restart_stream", "final_stop"):
        stats = report["device_stats"][phase_name]
        assert "error" not in stats
        assert stats["stream_id"] >= 1 and stats["snapshot_id"] >= 1
        assert set(stats["page0"]) == {
            "total_sched_slots",
            "missed_period_slots",
            "spi_error_slots",
        }
        assert set(stats["page1"]) == {
            "ring_drop_slots",
            "tx_discard_slots",
            "first_submit_samples",
        }
        assert set(stats["page2"]) == {
            "tx_packets_submitted",
            "ring_high_watermark",
            "pending_samples",
            "oldest_age_ms",
            "timing_anomaly_slots",
        }

    phases = {item["name"]: item for item in report["phases"]}
    assert phases["stable_stream"]["device_stats"] == report["device_stats"]["stable_stream"]
    assert phases["final_stop"]["device_stats"] == report["device_stats"]["final_stop"]

    summary = report["exp_summary"]
    assert summary["requested_max_pkt_n"] == max_pkt_n
    assert summary["effective_n_max"] == max_pkt_n
    assert summary["primary_phase"] == "stable_stream"
    assert summary["primary_stop_interval"] == "stop_hold"
    assert summary["S"] == summary["U"] == summary["p2_output_samples"]
    assert summary["S"] >= 1000
    assert summary["W"] is None
    assert summary["w_over_s"] is None
    assert summary["u_minus_w"] is None
    assert summary["w_verification_status"] == "unverified_no_p4"
    assert summary["u_over_s"] == pytest.approx(1.0)
    assert summary["s_minus_u"] == 0
    assert summary["u_minus_p2_output"] == 0
    assert summary["firmware_unaccounted_slots"] == 0
    assert summary["tail_integrity"] == "verified"
    assert summary["tail_reconciliation"] == "complete"
    assert summary["tail_missing_slots"] == 0
    assert summary["ring_high_watermark"] >= 6
    assert summary["ring_drop_slots"] == 0
    assert summary["spi_error_slots"] == 0
    assert summary["missed_period_slots"] == 0
    assert summary["tx_discard_slots"] == 0
    assert summary["oldest_age_ms"] == 0
    assert summary["backfilled_samples_count"] == 0
    assert summary["max_backfill_lateness_ms"] == 0.0
    assert summary["late_dropped_count"] == 0
    assert summary["confirmed_missing_slots"] == 0
    assert summary["settled_gap_count"] == 0
    assert summary["max_slot_gap"] == 0

    # Live phases preserve in-flight observations and never fabricate cross-section ratios or W
    live_stable = phases["stable_stream"]["exp_summary"]
    assert live_stable["section_scope"] == "live_in_flight"
    assert live_stable["W"] is None
    assert live_stable["w_over_s"] is None
    assert live_stable["u_over_s"] is None
    assert live_stable["phase_u_delta"] >= 1000
    assert live_stable["p2_output_samples"] == live_stable["phase_u_delta"]

    # Post-stop intervals record same-interval S, U, pending, losses, and quality verdict
    assert set(summary["stop_intervals"]) == {"stop_hold", "final_stop"}
    assert summary["stop_intervals"]["stop_hold"] == phases["stop_hold"]["stop_interval_summary"]
    assert summary["stop_intervals"]["final_stop"] == phases["final_stop"]["stop_interval_summary"]
    qa = report["quality_assessment"]
    assert qa == summary["quality_assessment"]
    assert qa["execution_completed"] is True
    assert qa["quality_passed"] is True
    assert qa["verdict"] == "passed"
    assert qa["w_verification_status"] == "unverified_no_p4"
    assert qa["failed_checks"] == []
    assert any(u["check"] == "raw_disk_write_W_and_W_over_S" for u in qa["unverified_checks"])

    interval = summary["packet_interval_ms"]
    assert interval["count"] >= 70
    assert interval["p50"] == pytest.approx(float(max_pkt_n))
    assert interval["p95"] == pytest.approx(float(max_pkt_n))
    assert interval["p99"] == pytest.approx(float(max_pkt_n))
    assert interval["max"] == pytest.approx(float(max_pkt_n))
    assert summary["phases"]["stable_stream"] == phases["stable_stream"]["exp_summary"]
    assert summary["phases"]["restart_stream"] == phases["restart_stream"]["exp_summary"]


def test_max_pkt_n_respects_explicit_small_mtu_clamp(tmp_path, monkeypatch):
    transport = SimulatedBleGattTransport(negotiated_mtu=BleConstants.REQUEST_MTU)
    code, report, _ = run_link(
        tmp_path,
        monkeypatch,
        transport=transport,
        extra=(
            "--sample-rate",
            "1000",
            "--max-pkt-n",
            "14",
            "--duration-seconds",
            "0.5",
            "--restart-seconds",
            "0.2",
            "--stop-seconds",
            "0.1",
            "--skip-disconnect",
        ),
    )
    assert code == 0
    assert report["ble_config"]["max_pkt_n"] == 14
    assert report["exp_summary"]["effective_n_max"] == 6
    assert report["link_final"]["link"]["max_notification_bytes"] == 18 + 34 * 6


@pytest.mark.parametrize(
    "notch_mode, expected_enabled",
    [("none", False), ("single", True), ("comb", True)],
)
def test_notch_modes_populate_emg_processing_and_summary(
    tmp_path, monkeypatch, notch_mode, expected_enabled
):
    code, report, _ = run_link(
        tmp_path,
        monkeypatch,
        extra=(
            "--sample-rate",
            "1200",
            "--notch-mode",
            notch_mode,
            "--notch-freq",
            "50",
            "--duration-seconds",
            "0.5",
            "--restart-seconds",
            "0.2",
            "--stop-seconds",
            "0.1",
            "--skip-disconnect",
        ),
    )
    assert code == 0
    proc = report["emg_processing"]
    assert proc["sample_rate_hz"] == 1200
    assert proc["bandpass_low_hz"] == pytest.approx(20.0)
    assert proc["bandpass_high_hz"] == pytest.approx(450.0)
    assert proc["enable_notch"] is expected_enabled
    assert proc["notch_mode"] == notch_mode
    assert proc["notch_strategy"] == notch_mode
    assert proc["notch_freq_hz"] == pytest.approx(50.0)
    assert proc["filter_epoch_initial"]["config_snapshot"]["notch_strategy"] == notch_mode
    assert proc["filter_epoch_initial"]["config_snapshot"]["notch_freq_hz"] == pytest.approx(50.0)
    assert report["exp_summary"]["notch_mode"] == notch_mode
    assert report["exp_summary"]["notch_freq_hz"] == pytest.approx(50.0)


def test_cli_validates_duration_3600_max_pkt_n_and_notch_constraints():
    parser = cli.build_parser()
    parsed = parser.parse_args(
        [
            "--duration-seconds",
            "1800",
            "--max-pkt-n",
            "14",
            "--notch-mode",
            "comb",
            "--notch-freq",
            "60",
        ]
    )
    assert parsed.duration_seconds == 1800.0
    assert parsed.max_pkt_n == 14
    assert parsed.notch_mode == "comb"
    assert parsed.notch_freq == 60.0
    assert parser.parse_args(["--duration-seconds", "3600"]).duration_seconds == 3600.0

    for bad_argv in (
        ["--duration-seconds", "3601"],
        ["--duration-seconds", "0"],
        ["--restart-seconds", "301"],
        ["--max-pkt-n", "0"],
        ["--max-pkt-n", "15"],
        ["--notch-mode", "invalid"],
        ["--notch-freq", "0"],
        ["--notch-freq", "nan"],
        ["--sample-rate", "250", "--notch-mode", "comb", "--notch-freq", "150"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(bad_argv)
        assert exc.value.code == 2


def test_device_stats_error_does_not_break_cleanup_and_yields_none_ratios(tmp_path, monkeypatch):
    transport = SimulatedBleGattTransport()
    transport.reject_opcodes[V5Opcode.GET_STATS] = V5ErrCode.NO_SUCH_PAGE
    code, report, _ = run_link(
        tmp_path,
        monkeypatch,
        transport=transport,
        extra=(
            "--sample-rate",
            "1000",
            "--duration-seconds",
            "0.5",
            "--restart-seconds",
            "0.2",
            "--stop-seconds",
            "0.1",
            "--skip-disconnect",
        ),
    )
    assert code == 0
    assert report["outcome"] == "completed"
    assert report["cleanup"]["ble"] == {"disconnected": True, "errors": []}
    assert "error" in report["device_stats"]["stable_stream"]
    assert "error" in report["device_stats"]["final_stop"]
    summary = report["exp_summary"]
    assert summary["S"] is None
    assert summary["u_over_s"] is None
    assert summary["W"] is None
    assert summary["w_over_s"] is None
    assert summary["w_verification_status"] == "unverified_no_p4"
    assert summary["ring_high_watermark"] is None
    assert summary["U"] > 0 and summary["p2_output_samples"] > 0
    assert summary["packet_interval_ms"]["count"] > 0
    qa = report["quality_assessment"]
    assert qa["execution_completed"] is True
    assert qa["quality_passed"] is False
    assert qa["verdict"] == "failed"
    assert any(c["check"] == "post_stop_device_stats_available" for c in qa["failed_checks"])


def test_exp_summary_captures_packet_stall_backfill_and_confirmed_slot_gap(tmp_path, monkeypatch):
    class FaultyStreamTransport(SimulatedBleGattTransport):
        def __init__(self) -> None:
            super().__init__()
            self.capture_active = False
            self.seen = 0
            self.held_packet: bytes | None = None
            self.clock: VirtualClock | None = None

        def push_fad3_packet(self, packet: bytes) -> None:
            if not self.capture_active:
                super().push_fad3_packet(packet)
                return
            self.seen += 1
            if self.seen == 10:
                # Simulate one lost packet (6 slots) while device still scheduled them.
                self._next_slot += BleConstants.FAD3_DEFAULT_MAX_N
                self.tx_packets_submitted += 1
                self.first_submit_samples += BleConstants.FAD3_DEFAULT_MAX_N
                return
            if self.seen == 50:
                # Hold packet #50 briefly to exercise gap-only backfill lateness (< 150 ms).
                self.held_packet = packet
                return
            if self.seen == 70 and self.clock is not None:
                # Inject a 50 ms packet arrival stall into the host clock.
                self.clock.sleep(0.05)
            super().push_fad3_packet(packet)
            if self.seen == 53 and self.held_packet is not None:
                delayed = self.held_packet
                self.held_packet = None
                super().push_fad3_packet(delayed)

    transport = FaultyStreamTransport()

    def hook(phase: str, runner: LinkAcceptance) -> None:
        transport.clock = runner.clock
        transport.capture_active = phase == "stable_stream"

    code, report, _ = run_link(
        tmp_path,
        monkeypatch,
        transport=transport,
        phase_hook=hook,
        extra=(
            "--sample-rate",
            "1000",
            "--duration-seconds",
            "1",
            "--restart-seconds",
            "0.2",
            "--stop-seconds",
            "0.1",
            "--skip-disconnect",
        ),
    )
    assert code == 0
    summary = report["exp_summary"]
    assert summary["confirmed_missing_slots"] == BleConstants.FAD3_DEFAULT_MAX_N
    assert summary["settled_gap_count"] == 1
    assert summary["max_slot_gap"] == BleConstants.FAD3_DEFAULT_MAX_N
    assert summary["backfilled_samples_count"] == BleConstants.FAD3_DEFAULT_MAX_N
    assert summary["max_backfill_lateness_ms"] > 0.0
    assert summary["S"] > summary["U"]
    assert 0.9 < summary["u_over_s"] < 1.0
    assert summary["W"] is None
    assert summary["w_over_s"] is None
    assert report["quality_assessment"]["execution_completed"] is True
    assert report["quality_assessment"]["quality_passed"] is False
    assert summary["packet_interval_ms"]["p50"] == pytest.approx(6.0)
    assert summary["packet_interval_ms"]["max"] >= 50.0


def test_s021_link_acceptance_detects_s014_counterexample_and_separates_completion_from_quality(
    tmp_path, monkeypatch
):
    """Reproduce S014 epoch 0 (end_slot=U+1, drained=1, timing anomalies) in link acceptance."""
    transport = SimulatedBleGattTransport(boot_id=1667771626, device_uid=0xD69B45CDE37F5EDA)
    transport.timing_anomaly_slots = 1002

    def hook(phase: str, runner: LinkAcceptance) -> None:
        if phase == "stop_hold":
            # Simulate S014 firmware leaving 1 scheduled slot unaccounted at STOP_STREAM
            transport.stop_stream_end_slot_override = transport._next_slot + 1
        elif phase == "restart":
            transport.stop_stream_end_slot_override = None

    code, report, _ = run_link(
        tmp_path,
        monkeypatch,
        transport=transport,
        phase_hook=hook,
        extra=(
            "--sample-rate",
            "1000",
            "--max-pkt-n",
            "6",
            "--duration-seconds",
            "1",
            "--restart-seconds",
            "0.2",
            "--stop-seconds",
            "0.1",
            "--skip-disconnect",
        ),
    )
    # Script completes cleanly while quality_assessment clearly fails on S014 counterexample!
    assert code == 0
    assert report["outcome"] == "completed"
    qa = report["quality_assessment"]
    assert qa["execution_completed"] is True
    assert qa["quality_passed"] is False
    assert qa["verdict"] == "failed"
    assert qa["w_verification_status"] == "unverified_no_p4"

    failed_names = {(c["interval"], c["check"]) for c in qa["failed_checks"]}
    assert ("stop_hold", "tail_reconciliation_no_deficit") in failed_names
    assert ("stop_hold", "firmware_four_layer_conservation") in failed_names
    assert ("stop_hold", "post_stop_s_equals_u") in failed_names
    assert ("stop_hold", "host_confirmed_missing_slots_zero") in failed_names
    assert ("stop_hold", "device_timing_anomaly_slots_zero") in failed_names

    stop_hold = report["exp_summary"]["stop_intervals"]["stop_hold"]
    assert stop_hold["W"] is None
    assert stop_hold["w_over_s"] is None
    assert stop_hold["tail_reconciliation"] == "tail_missing"
    assert stop_hold["tail_missing_slots"] == 1
    assert stop_hold["losses"]["firmware_unaccounted_slots"] == 1
    assert stop_hold["losses"]["s_minus_u"] == 1
    assert stop_hold["losses"]["confirmed_missing_slots"] == 1
    assert stop_hold["u_over_s"] < 1.0


def test_s021_link_acceptance_recovery_tracks_all_three_stop_intervals_cleanly(
    tmp_path, monkeypatch
):
    """Verify stop_hold, disconnect_readiness, and final_stop across disconnect+reboot."""
    transport = SimulatedBleGattTransport(boot_id=1667771626, device_uid=0xD69B45CDE37F5EDA)

    def hook(phase: str, runner: LinkAcceptance) -> None:
        if phase == "controlled_disconnect":
            # Reboot on disconnect: new boot_id, stream_id resets to 1
            transport.boot_id = 1083165654
            transport._last_stream_id = 0

    code, report, _ = run_link(
        tmp_path,
        monkeypatch,
        transport=transport,
        phase_hook=hook,
        extra=(
            "--sample-rate",
            "1000",
            "--max-pkt-n",
            "6",
            "--duration-seconds",
            "0.5",
            "--restart-seconds",
            "0.2",
            "--stop-seconds",
            "0.1",
            "--recovery-seconds",
            "10",
        ),
    )
    assert code == 0
    assert report["outcome"] == "completed"
    intervals = report["exp_summary"]["stop_intervals"]
    assert set(intervals) == {"stop_hold", "disconnect_readiness", "final_stop"}
    assert intervals["stop_hold"]["boot_id"] == 1667771626
    assert intervals["final_stop"]["boot_id"] == 1083165654
    assert intervals["final_stop"]["stream_id"] == 1
    assert intervals["final_stop"]["tail_integrity"] == "unknown"
    assert intervals["final_stop"]["tail_integrity_reason"] == "ble_unexpected_disconnect"
    assert intervals["final_stop"]["losses"]["s_minus_u"] == 0
    assert intervals["final_stop"]["losses"]["u_minus_p2_output"] == 0
    assert intervals["final_stop"]["W"] is None
    assert intervals["final_stop"]["w_over_s"] is None
    assert report["quality_assessment"]["execution_completed"] is True
    assert report["quality_assessment"]["quality_passed"] is True

