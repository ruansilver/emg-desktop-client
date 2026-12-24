"""Phased BLE acceptance using the product source, parser and P2 preprocessing runtime."""

from __future__ import annotations

import logging
import queue
import struct
import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun
from emg_client.acceptance.host_scan import HciMonitor
from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleakGattTransport,
    BleConnectionPhase,
    BleDiscoveredDevice,
    BleGattTransport,
    SimulatedBleGattTransport,
    filter_and_rank_discovered_devices,
)
from emg_client.emg.contracts import BleConstants, BleDeviceConfig, EmgBatch, EmgRecordedPacket
from emg_client.emg.mock_source import MockEmgSource
from emg_client.platform_adapters.base import normalize_ble_device_id
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.processes.p2_emg import P2EmgRuntime


@dataclass(frozen=True)
class LinkOptions:
    mode: str = "mock"
    device_id: str | None = None
    device_name: str = "wristband2"
    sample_rate: int = 2000
    scan_seconds: float = 30
    duration_seconds: float = 300
    restart_seconds: float = 10
    stop_seconds: float = 5
    recovery_seconds: float = 90
    skip_disconnect: bool = False
    scan_adapter: str | None = None
    tick_unit: str = "us"
    mock_wire_protocol: str = "0x05"


class VirtualClock:
    """Explicit simulated time; wall runtime is recorded separately in every phase."""

    def __init__(self) -> None:
        self.ns = 1_000_000_000

    def now(self) -> int:
        return self.ns

    def sleep(self, seconds: float) -> None:
        self.ns += int(seconds * 1_000_000_000)


class WindowSamples:
    def __init__(self) -> None:
        self.samples = 0
        self.first_host_ns: int | None = None
        self.last_host_ns: int | None = None
        self.first_tick_ms: float | None = None
        self.last_tick_ms: float | None = None
        self.first_tick_raw: int | None = None
        self.last_tick_raw: int | None = None
        self.tick_unit: str | None = None
        self.clock_epochs: list[int] = []
        self.max_host_gap_ms = 0.0
        self.max_tick_gap_ms = 0.0

    def add(self, batch: EmgBatch) -> None:
        host = batch.t_host_mono_ns
        ticks = batch.tick_ms
        self.samples += batch.sample_count
        if self.first_host_ns is None:
            self.first_host_ns = int(host[0])
        host_diffs = np.diff(host, prepend=self.last_host_ns if self.last_host_ns else host[0])
        self.max_host_gap_ms = max(self.max_host_gap_ms, float(host_diffs.max()) / 1_000_000)
        self.last_host_ns = int(host[-1])
        if ticks is not None:
            if self.first_tick_ms is None:
                self.first_tick_ms = float(ticks[0])
                self.first_tick_raw = int(batch.tick_raw[0])
            same_epoch = bool(self.clock_epochs and self.clock_epochs[-1] == batch.clock_epoch_id)
            if not same_epoch:
                self.clock_epochs.append(batch.clock_epoch_id)
            diffs = np.diff(
                ticks.astype(np.float64),
                prepend=(self.last_tick_ms if same_epoch else float(ticks[0])),
            )
            self.max_tick_gap_ms = max(self.max_tick_gap_ms, float(diffs.max()))
            self.last_tick_ms = float(ticks[-1])
            self.last_tick_raw = int(batch.tick_raw[-1])
            self.tick_unit = batch.tick_unit


def counter_delta(before: dict, after: dict) -> dict:
    """Only counters are subtracted; rates, timestamps, maxima and flags remain raw snapshots."""
    return {
        key: after[key] - value
        for key, value in before.items()
        if type(value) is int
        and type(after.get(key)) is int
        and (
            key.endswith("_count")
            or key
            in {
                "total_packets",
                "valid_packets",
                "malformed_packets",
                "empty_packets",
                "valid_samples",
                "estimated_missing_samples",
                "produced",
                "enqueued",
                "consumed",
                "drop_overflow",
                "received",
                "dequeued",
                "overflow",
                "discarded",
            }
        )
    }


class LinkAcceptance:
    def __init__(
        self,
        options: LinkOptions,
        evidence: EvidenceRun,
        *,
        transport: BleGattTransport | None = None,
        input_fn: Callable[[str], str] = input,
        confirmation_fn: Callable[[str], str] | None = None,
        phase_hook: Callable[[str, LinkAcceptance], None] | None = None,
        recovery_monitor: HciMonitor | None = None,
        initial_monitor: HciMonitor | None = None,
    ):
        self.options = options
        self.evidence = evidence
        self.clock = VirtualClock() if options.mode == "mock" else None
        self.now = self.clock.now if self.clock else host_monotonic_ns
        self.sleep = self.clock.sleep if self.clock else time.sleep
        if options.mode == "mock":
            if transport is not None and not isinstance(transport, SimulatedBleGattTransport):
                raise ValueError("Mock mode only accepts SimulatedBleGattTransport")
            self.transport = (
                transport
                if transport is not None
                else SimulatedBleGattTransport(
                    discovered_devices=[
                        BleDiscoveredDevice(
                            "AA:BB:CC:DD:EE:01",
                            "wristband2-mock",
                            -40,
                            (BleConstants.SERVICE_UUID_PRIMARY,),
                            raw_device=object(),
                        )
                    ],
                )
            )
        else:
            self.transport = (
                transport
                if transport is not None
                else BleakGattTransport(bluez_adapter=options.scan_adapter)
            )
        self.input = input_fn
        self.confirm_disconnect = confirmation_fn
        if self.confirm_disconnect is None and options.mode == "real":
            self.confirm_disconnect = input_fn
        self.phase_hook = phase_hook
        self.recovery_monitor = recovery_monitor
        self.initial_monitor = initial_monitor
        self.source: BleakEmgSource | None = None
        self.runtime: P2EmgRuntime | None = None
        self.data_queue: queue.Queue = queue.Queue(maxsize=256)
        self.status_queue: queue.Queue = queue.Queue()
        if options.mock_wire_protocol != "0x05":
            raise ValueError(
                f"Pure V5 acceptance only supports mock_wire_protocol='0x05', "
                f"got {options.mock_wire_protocol!r}"
            )
        self.mock_packets = MockEmgSource(
            sample_rate_hz=options.sample_rate,
            tick_unit=options.tick_unit,
        )
        self.emit_mock_packets = True
        self._raw_packets_file = None
        self._raw_packets_count = 0
        self._raw_capture_epoch: int | None = None
        self._recovery_window_active = False

    @contextmanager
    def _backend_logging(self):
        """Keep connection failures and final cleanup; raw FAD3 has its own binary capture."""
        loggers = [logging.getLogger(name) for name in
                   ("bleak", "dbus_fast", "asyncio", "emg_client.emg.ble_source")]
        levels = [logger.level for logger in loggers]
        handler = logging.FileHandler(self.evidence.path / "bleak-link.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))

        def without_sample_payloads(record: logging.LogRecord) -> bool:
            args = record.args
            if (record.name == "bleak.backends.bluezdbus.manager" and isinstance(args, tuple)
                    and len(args) == 4 and isinstance(args[3], list)):
                body = args[3]
                if (len(body) == 3 and body[0] == "org.bluez.GattCharacteristic1"
                        and isinstance(body[1], dict) and set(body[1]) == {"Value"}):
                    return False
            return True

        handler.addFilter(without_sample_payloads)
        self.evidence.report["backend_log"] = {
            "file": "bleak-link.log", "scope": "discovery through final transport cleanup",
            "omitted": "characteristic Value-only signals; FAD3 bytes in fad3-packets.bin",
        }
        try:
            for logger in loggers:
                logger.addHandler(handler)
                logger.setLevel(logging.DEBUG)
            yield
        finally:
            for logger, level in zip(loggers, levels, strict=True):
                logger.removeHandler(handler)
                logger.setLevel(level)
            handler.close()

    def _link_event(self, name: str, at: int, details: dict[str, Any]) -> None:
        self.evidence.event(name, at, **details)
        if name == "unexpected_disconnect":
            print("已观察到断连，等待腕带恢复供电与广播。", flush=True)
        elif name == "reconnect_attempt":
            print(
                f"重连第 {details['attempt']} 次："
                f"等待 {details['delay_ms'] / 1000:g} 秒后重新发现。", flush=True,
            )
        elif name == "reconnect_scan_ready":
            print("重连扫描已就绪，正在等待同一腕带广播。", flush=True)
        elif name == "reconnect_target_found":
            print("已重新发现腕带，正在连接并发现服务。", flush=True)
        elif name == "reconnect_failed":
            print(f"本次重连失败（{details['stage']}）：{details['error']}", flush=True)
        elif name == "reconnect_succeeded":
            print("重连与开流完成，等待有效样本。" if details.get("recovered_stream", True)
                  else "连接已恢复，保持待采集。", flush=True)

    def _record_packet(self, received_ns: int, payload: bytes) -> None:
        assert self._raw_packets_file is not None
        if self.source is not None and self._raw_capture_epoch != self.source.clock_epoch_id:
            self._raw_capture_epoch = self.source.clock_epoch_id
            self.evidence.report["raw_fad3_capture"]["source_epoch_starts"].append({
                "packet_index": self._raw_packets_count,
                "source_epoch_id": self._raw_capture_epoch})
        self._raw_packets_file.write(struct.pack("<QI", received_ns, len(payload)))
        self._raw_packets_file.write(payload)
        self._raw_packets_count += 1

    def snapshot(self) -> dict[str, Any]:
        if self.source is None:
            return {}
        result = {
            "stream": asdict(self.source.diagnostics),
            "link": self.source.link_snapshot(),
            "notifications": self.source.notification_accounting(),
        }
        if self.runtime:
            result["p2_samples"] = asdict(self.runtime.sample_accounting)
            telemetry = self.runtime.build_telemetry_payload(live_rate=False)
            result["reorder_quality"] = telemetry["reorder_quality"]
            result["resampling_quality"] = telemetry["resampling_quality"]
            result["recovered_stream"] = telemetry["quality_metrics"]
        return result

    @contextmanager
    def phase(self, name: str):
        with self.evidence.phase(name) as phase:
            started = self.now()
            wall_started = host_monotonic_ns()
            before = self.snapshot()
            phase.update(
                start_mono_ns=started,
                before=before,
                clock="virtual" if self.clock else "host_monotonic",
            )
            try:
                if self.phase_hook:
                    self.phase_hook(name, self)
                yield phase
            finally:
                after = self.snapshot()
                phase.update(
                    end_mono_ns=self.now(),
                    elapsed_s=(self.now() - started) / 1e9,
                    wall_elapsed_s=(host_monotonic_ns() - wall_started) / 1e9,
                    after=after,
                    counter_deltas={
                        key: counter_delta(value, after.get(key, {}))
                        for key, value in before.items()
                    },
                )

    def command(self, command: ControlCommandType) -> None:
        assert self.runtime is not None
        payload: dict[str, Any] = {"session_id": "ble-link-diagnostics"}
        if command == ControlCommandType.START_SESSION:
            payload["collection_mode"] = "emg_only"
            payload["emg_only_auto_resume_on_disconnect"] = True
        self.runtime.handle_command(
            ControlCommand(
                command,
                ProcessRole.P2_EMG,
                command.value,
                payload,
            )
        )
        failure: AcceptanceFailure | None = None
        while not self.status_queue.empty():
            status = self.status_queue.get_nowait()
            self.evidence.event("p2_status", payload=asdict(status))
            if status.event_type == StatusEventType.ERROR:
                if status.payload.get("traceback"):
                    with (self.evidence.path / "errors.log").open("a", encoding="utf-8") as log:
                        log.write(status.payload["traceback"] + "\n")
                outcome = {
                    "start_stream": "stream_start_failed", "stop_stream": "stream_stop_failed",
                    "drain_buffered_stream": "stream_drain_failed",
                }.get(status.payload.get("operation"), "connection_failed")
                if failure is None:
                    failure = AcceptanceFailure(outcome, status.payload["error"])
        # A producer may emit ERROR then SESSION_STOPPED with preserved tail data.
        # Record both and consume its output before reporting the original failure.
        self.drain()
        if failure is not None:
            raise failure

    def drain(self, samples: WindowSamples | None = None) -> None:
        assert self.runtime is not None
        while not self.data_queue.empty():
            packet = self.data_queue.get_nowait()
            batch = packet
            if isinstance(packet, EmgRecordedPacket):
                batch = packet.raw_batch
                if packet.standardized_batch is not None:
                    self.runtime.standardized_accounting.record_get(
                        packet.standardized_batch.sample_count
                    )
            self.runtime.data_accounting.record_get()
            if batch is not None:
                self.runtime.sample_accounting.record_get(batch.sample_count)
                if samples is not None:
                    samples.add(batch)

    def read(self, samples: WindowSamples) -> None:
        assert self.source is not None and self.runtime is not None
        if self.clock:
            count = BleConstants.FAD3_DEFAULT_MAX_N
            self.sleep(count / self.options.sample_rate)
            if self.emit_mock_packets and self.transport.is_connected():
                assert isinstance(self.transport, SimulatedBleGattTransport)
                active_sid = self.source.active_stream_id
                if active_sid and self.mock_packets._stream_id != active_sid:
                    self.mock_packets._stream_id = active_sid
                    self.mock_packets._device_slot_cursor = 0
                    self.mock_packets._next_packet_seq = 0
                self.transport.push_fad3_packet(self.mock_packets.build_next_fad3_packet(count))
        self.runtime.acquire_and_process_once(read_timeout_s=0.01)
        self.drain(samples)
        diag = self.source.link_diagnostics
        if (not self.source.is_connected and diag.reconnect_failure_count
                and diag.phase == BleConnectionPhase.IDLE
                and not self._recovery_window_active):
            raise AcceptanceFailure("reconnect_exhausted", diag.last_error or "Reconnect exhausted")

    def wait_for_operator(self, prompt: str) -> None:
        """Read operator input without suspending the idle BLE keepalive loop."""
        assert self.confirm_disconnect is not None and self.runtime is not None
        completed = threading.Event()
        errors: list[BaseException] = []

        def read_confirmation() -> None:
            try:
                self.confirm_disconnect(prompt)
            except BaseException as exc:
                errors.append(exc)
            finally:
                completed.set()

        # Only the main thread touches the source/runtime. A daemon input reader
        # allows Ctrl+C to still reach normal cleanup if stdin remains blocked.
        threading.Thread(target=read_confirmation, name="ble-operator-input", daemon=True).start()
        while not completed.wait(0.05):
            self.runtime.maintain_idle_connection()
        if errors:
            raise errors[0]

    def prepare_disconnect_test(self) -> None:
        """Wait for the operator with acquisition stopped, then verify a fresh live baseline."""
        with self.phase("disconnect_readiness") as phase:
            self.command(ControlCommandType.STOP_SESSION)
            if self.initial_monitor is not None:
                self.initial_monitor.stop()
                self.evidence.event("initial_hci_monitor_stopped", self.now())
            phase["acquisition_stopped"] = not self.source.is_streaming
            phase["operator_ready"] = False
            phase["confirmation_mode"] = "operator" if self.confirm_disconnect else "mock"
            self.evidence.event("waiting_for_disconnect_readiness", self.now())
            self.evidence.save()
            if self.confirm_disconnect is not None:
                self.wait_for_operator(
                    "\n即将进行断电恢复测试。当前已停采，恢复计时尚未开始。\n"
                    "先保持腕带供电；准备好操作后按 Enter，等下一条“现在断电”提示再断电："
                )
            phase["operator_ready"] = True
            self.evidence.event("disconnect_readiness_confirmed", self.now())
        if self.recovery_monitor is not None:
            with self.phase("recovery_monitor_ready"):
                print("准备断电窗口的只读 HCI 抓包，请等待“现在断电”。", flush=True)
                self.recovery_monitor.start()
                self.evidence.event("hci_monitor_ready", self.now(), scope="controlled_disconnect")
        with self.phase("disconnect_resume"):
            self.command(ControlCommandType.START_SESSION)
        # Recheck data after an arbitrarily long wait, outside the controlled recovery window.
        self.collect("disconnect_baseline", min(2.0, self.options.restart_seconds))

    def collect(self, name: str, seconds: float, *, recovery: bool = False) -> None:
        with self.phase(name) as phase:
            assert self.source is not None and self.runtime is not None
            samples = WindowSamples()
            ingress_start = self.runtime._reorder.diagnostics.unique_samples_accepted
            def accepted():
                return self.runtime._reorder.diagnostics.unique_samples_accepted - ingress_start
            started = self.now()
            deadline = started + int(seconds * 1e9)
            next_snapshot = started + 1_000_000_000
            disconnects = self.source.link_diagnostics.unexpected_disconnect_count
            successes = self.source.link_diagnostics.reconnect_success_count
            samples_at_reconnect: int | None = None
            notifications_at_reconnect: int | None = None
            if recovery:
                self._recovery_window_active = True
                self.source.set_reconnect_deadline(deadline)
                phase["reconnect_policy"] = "retry_until_observation_deadline"
                self.evidence.event(
                    "user_disconnect_requested", self.now(), interval_excluded_from_stable_rate=True
                )
                print(
                    "模拟一次断链恢复。"
                    if self.clock
                    else "现在断电：请将腕带断电，保持 3 秒，再恢复供电与广播；无需再次按 Enter。",
                    flush=True,
                )
                if isinstance(self.transport, SimulatedBleGattTransport):
                    self.transport.simulate_unexpected_disconnect()
            try:
                while self.now() < deadline:
                    samples_before_read = accepted()
                    notifications_before_read = self.source.link_diagnostics.fad3_notification_count
                    self.read(samples)
                    if (
                        recovery
                        and samples_at_reconnect is None
                        and self.source.link_diagnostics.reconnect_success_count > successes
                    ):
                        samples_at_reconnect = samples_before_read
                        notifications_at_reconnect = notifications_before_read
                    if recovery and (
                        self.source.link_diagnostics.unexpected_disconnect_count > disconnects
                        and self.source.link_diagnostics.reconnect_success_count > successes
                        and samples_at_reconnect is not None
                        and accepted() > samples_at_reconnect
                    ):
                        phase["recovery_observed"] = True
                        break
                    if self.now() >= next_snapshot:
                        self.evidence.event(
                            "link_snapshot",
                            self.now(),
                            phase=name,
                            snapshot=self.snapshot(),
                            samples=samples.samples,
                        )
                        phase["progress_samples"] = samples.samples
                        self.evidence.save()
                        next_snapshot = self.now() + 1_000_000_000
                if recovery and not phase.get("recovery_observed"):
                    diag = self.source.link_diagnostics
                    if diag.unexpected_disconnect_count <= disconnects:
                        failure = "disconnect_not_observed"
                    elif diag.reconnect_success_count <= successes:
                        failure = "reconnect_not_completed"
                    elif diag.fad3_notification_count <= (notifications_at_reconnect or 0):
                        failure = "reconnected_no_notifications"
                    else:
                        failure = "reconnected_without_valid_samples"
                    raise AcceptanceFailure(
                        failure, "See disconnect/reconnect/notification/sample evidence separately"
                    )
                if not accepted():
                    raise AcceptanceFailure("zero_samples", f"{name}: no valid EMG samples")
            finally:
                if recovery:
                    self.source.set_reconnect_deadline(None)
                    self._recovery_window_active = False
                elapsed = (self.now() - started) / 1e9
                phase.update(vars(samples))
                phase["output_samples"] = samples.samples
                phase["samples"] = accepted()
                phase["pending_reorder_samples"] = self.runtime._reorder.pending_samples
                phase["arrival_hz"] = accepted() / elapsed if elapsed else 0.0
                baseline = phase["before"].get("link", {})
                invalid = []
                if recovery:
                    invalid.append("controlled_recovery")
                if (self.source.link_diagnostics.reconnect_attempt_count
                        > baseline.get("reconnect_attempt_count", 0)):
                    invalid.append("automatic_recovery")
                if (self.source.link_diagnostics.unexpected_disconnect_count
                        > baseline.get("unexpected_disconnect_count", 0)):
                    invalid.append("link_disconnect")
                phase["stable_rate_window"] = not invalid
                phase["rate_window_invalid_reasons"] = invalid
                if recovery:
                    phase.update(
                        disconnect_observed=(
                            self.source.link_diagnostics.unexpected_disconnect_count > disconnects
                        ),
                        reconnect_observed=(
                            self.source.link_diagnostics.reconnect_success_count > successes
                        ),
                        post_reconnect_samples=(
                            accepted() - samples_at_reconnect
                            if samples_at_reconnect is not None
                            else 0
                        ),
                        post_reconnect_notifications=(
                            self.source.link_diagnostics.fad3_notification_count
                            - notifications_at_reconnect
                            if notifications_at_reconnect is not None
                            else 0
                        ),
                    )

    def _scan_event(self, name: str, details: dict[str, Any]) -> None:
        scan = self.evidence.report["scan"]
        if name == "scan_advertisement":
            row = details.get("merged_device", details)
            rows = {item["device_id"]: item for item in scan["raw_devices"]}
            rows[row["device_id"]] = row
            scan["raw_devices"] = list(rows.values())
            scan["advertisement_count"] += 1
        elif name == "scan_finished":
            scan.update(details)
        elif name == "scan_ready":
            scan["ready_mono_ns"] = host_monotonic_ns()
            print(
                "模拟扫描已就绪。" if self.clock else "扫描已就绪：请现在开启腕带广播。", flush=True
            )
        self.evidence.event(name, **details)
        if name != "scan_advertisement":
            self.evidence.save()

    def _discover(self, phase: dict[str, Any]) -> list[BleDiscoveredDevice]:
        self.evidence.report["scan"] = {
            "classification": "pending",
            "raw_devices": [],
            "matched_devices": [],
            "advertisement_count": 0,
            "invalid_id_count": 0,
            "target_device_id": self.options.device_id,
            "target_device_name": self.options.device_name,
        }
        self.evidence.save()
        print(
            "正在使用模拟广播和模拟 GATT。"
            if self.clock
            else "正在启动扫描器，请等待“扫描已就绪”。",
            flush=True,
        )
        # Keep backend diagnostics for the operator's run. Creating a handler does no radio I/O.
        logger = logging.getLogger("bleak")
        old_level = logger.level
        handler = logging.FileHandler(self.evidence.path / "bleak-scan.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            raw = self.transport.scan_devices(
                self.options.scan_seconds,
                device_id=self.options.device_id,
                on_event=self._scan_event,
            )
        except BaseException as exc:
            self.evidence.report["scan"]["classification"] = (
                "scan_cancelled" if isinstance(exc, (KeyboardInterrupt, EOFError)) else "scan_error"
            )
            raise
        finally:
            logger.removeHandler(handler)
            handler.close()
            logger.setLevel(old_level)
            self.evidence.save()
        if self.options.device_id:
            target = normalize_ble_device_id(self.options.device_id)
            devices = [d for d in raw if d.device_id == target]
        else:
            devices = filter_and_rank_discovered_devices(
                raw,
                target_device_name=self.options.device_name,
            )
        matched = {d.device_id for d in devices}
        rows = []
        for item in raw:
            row = item.scan_record()
            reasons = []
            if item.device_id in matched:
                if self.options.device_id:
                    reasons.append("configured_device_id")
                else:
                    if item.matched_by_service:
                        reasons.append("advertised_wristband_service")
                    if self.options.device_name.lower() in item.name.lower():
                        reasons.append("configured_device_name")
            row.update(candidate=bool(reasons), match_reasons=reasons)
            rows.append(row)
            print(
                f"发现: {item.device_id}  {item.name}  RSSI={item.rssi}  "
                f"服务={','.join(item.service_uuids) or '无'}  "
                f"匹配={','.join(reasons) or '未匹配'}",
                flush=True,
            )
        scan = self.evidence.report["scan"]
        scan.update(
            raw_devices=rows,
            matched_devices=[d.scan_record() for d in devices],
            classification=(
                "target_candidates"
                if devices
                else "advertisements_without_match"
                if scan["advertisement_count"]
                else "no_advertisements"
            ),
        )
        phase["discovered_devices"] = scan["matched_devices"]
        phase["scan_classification"] = scan["classification"]
        self.evidence.save()
        return devices

    def run(self, *, scan_only: bool = False, connect_only: bool = False) -> str | None:
        if scan_only and connect_only:
            raise ValueError("scan_only and connect_only are mutually exclusive")
        with self._backend_logging():
            return self._run(scan_only=scan_only, connect_only=connect_only)

    def _probe_gatt(self, selected: BleDiscoveredDevice) -> str:
        """Isolate native service discovery from FAD commands, notifications and power cycling."""
        probe = {"device_id": selected.device_id, "connected": False,
                 "scope": "native connect, FADE service validation, MTU observation, cleanup"}
        self.evidence.report["gatt_probe"] = probe
        with self.phase("gatt_connect"):
            print("目标已发现：正在连接并发现 GATT 服务，本轮不启动采集。", flush=True)
            try:
                service, mtu = self.transport.connect(
                    selected.device_id, raw_device=selected.raw_device,
                    timeout_s=BleDeviceConfig().connect_timeout_ms / 1000.0,
                    services=(BleConstants.SERVICE_UUID_PRIMARY,),
                    disconnect_cb=lambda: self.evidence.event(
                        "gatt_probe_disconnected", self.now()
                    ),
                )
                if not self.transport.is_connected():
                    raise ConnectionError("GATT link lost before service/MTU probe completed")
                probe.update(connected=True, active_service_uuid=service, negotiated_mtu=mtu,
                             mtu_details=self.transport.mtu_details)
            except Exception as exc:
                probe.update(error_type=type(exc).__name__, error=str(exc))
                raise AcceptanceFailure("gatt_connect_failed",
                                        f"{type(exc).__name__}: {exc}") from exc
        print("GATT 服务验证完成，正在释放连接。", flush=True)
        return selected.device_id

    def _run(self, *, scan_only: bool = False, connect_only: bool = False) -> str | None:
        selected: BleDiscoveredDevice | None = None
        try:
            with self.phase("discovery") as phase:
                devices = self._discover(phase)
                if scan_only:
                    return None
                rows = [d.scan_record() for d in devices]
                if not devices:
                    raise AcceptanceFailure(
                        "no_target",
                        "No matching wristband; see scan.classification, "
                        "raw_devices, timeline.jsonl and bleak-scan.log",
                    )
                index = 0
                if len(devices) > 1:
                    for number, row in enumerate(rows, 1):
                        print(f"{number}: {row['name']}  {row['device_id']}  RSSI={row['rssi']}")
                    try:
                        index = int(self.input("请选择腕带序号（多设备不会自动选择）：")) - 1
                    except ValueError as exc:
                        raise AcceptanceFailure(
                            "multiple_targets", "Invalid target selection"
                        ) from exc
                    if not 0 <= index < len(devices):
                        raise AcceptanceFailure("multiple_targets", "Target selection out of range")
                selected = devices[index]
                self.evidence.report["device"] = rows[index]
            if connect_only:
                return self._probe_gatt(selected)
            self._raw_packets_file = (self.evidence.path / "fad3-packets.bin").open("xb")
            self._raw_packets_file.write(b"EMGFAD3\x01")
            self.evidence.report["raw_fad3_capture"] = {
                "file": "fad3-packets.bin",
                "format": ("EMGFAD3 version 1; repeated uint64 LE host_ns, "
                           "uint32 LE length, bytes"),
                "tick_unit": self.options.tick_unit,
                "source_epoch_starts": [],
                "scope": "dequeued notifications before parsing, including malformed packets",
            }
            kwargs: dict[str, Any] = {}
            if self.clock:
                kwargs.update(
                    clock_fn=self.now,
                    sleep_fn=self.sleep,
                )
            self.source = BleakEmgSource(
                selected.device_id,
                transport=self.transport,
                source_kind="mock" if self.options.mode == "mock" else "ble",
                ble_config=BleDeviceConfig(
                    sampling_rate=self.options.sample_rate, tick_unit=self.options.tick_unit
                ),
                event_callback=self._link_event,
                packet_observer=self._record_packet,
                **kwargs,
            )
            self.source.cache_discovered_device(selected)
            config = AppConfig()
            config.emg.source_kind = self.source.source_kind
            config.emg.target_device_id = selected.device_id
            config.emg.sample_rate_hz = self.options.sample_rate
            config.emg.resampler = replace(
                config.emg.resampler, target_sample_rate_hz=self.options.sample_rate
            )
            nyquist_cap = self.options.sample_rate / 2.0 - 10.0
            if config.emg.bandpass_high_hz > nyquist_cap:
                config.emg.bandpass_high_hz = max(config.emg.bandpass_low_hz + 10.0, nyquist_cap)
            config.emg.tick_unit = self.options.tick_unit
            self.runtime = P2EmgRuntime(
                config,
                queue.Queue(),
                self.status_queue,
                source=self.source,
                emg_data_queue=self.data_queue,
                ble_transport=self.transport,
            )
            self.evidence.report["ble_config"] = asdict(self.source.ble_config)
            self.evidence.report["link_scope"] = (
                "BLE state machine + in-process P2; P4 in product suite"
            )
            with self.phase("connect_start"):
                self.command(ControlCommandType.START_SESSION)
            print(
                f"稳定采集 {self.options.duration_seconds:g} 秒，自动记录心跳与逐阶段统计。",
                flush=True,
            )
            self.collect("stable_stream", self.options.duration_seconds)
            with self.phase("stop_hold") as phase:
                self.command(ControlCommandType.STOP_SESSION)
                phase["stop_ack_required"] = False
                phase["local_collection_stopped"] = not self.source.is_streaming
                start = self.now()
                while (self.now() - start) / 1e9 < self.options.stop_seconds:
                    if not self.transport.is_connected():
                        raise AcceptanceFailure(
                            "stop_disconnected", "Link lost during stopped interval"
                        )
                    self.runtime.maintain_idle_connection()
                    self.sleep(0.05)
                phase["still_connected"] = self.transport.is_connected()
            with self.phase("restart"):
                self.command(ControlCommandType.START_SESSION)
            self.collect("restart_stream", self.options.restart_seconds)
            if not self.options.skip_disconnect:
                self.prepare_disconnect_test()
                self.collect("controlled_disconnect", self.options.recovery_seconds,
                             recovery=True)
                self.collect("recovered_stream", self.options.restart_seconds)
            else:
                self.evidence.report["recovery_validation"] = "skipped_by_operator"
            with self.phase("final_stop"):
                self.command(ControlCommandType.STOP_SESSION)
            return selected.device_id
        finally:
            active_error = sys.exc_info()[0] is not None
            errors = []
            drained_packets = drained_samples = 0
            if self.runtime is not None and self.runtime.session_active:
                try:
                    self.command(ControlCommandType.STOP_SESSION)
                except Exception as exc:
                    errors.append(f"Final session stop: {type(exc).__name__}: {exc}")
            if self.source is not None:
                try:
                    self.source.disconnect()
                except Exception as exc:
                    errors.append(str(exc))
            try:
                self.transport.close()
            except Exception as exc:
                errors.append(str(exc))
            for monitor in (self.initial_monitor, self.recovery_monitor):
                if monitor is not None:
                    monitor.stop()
            errors.extend(self.transport.async_errors)
            if self.source is not None:
                # A StartNotify timeout can leave real notifications in the queue even
                # though no SESSION_STARTED was emitted. Save them after radio teardown;
                # they are cleanup evidence, not samples from an accepted P2 session.
                before = self.source.notification_accounting()["dequeued"]
                try:
                    while self.source.notification_accounting()["pending"]:
                        batch = self.source.drain_buffered_batch()
                        if batch is not None:
                            drained_samples += batch.sample_count
                    drained_packets = self.source.notification_accounting()["dequeued"] - before
                except Exception as exc:
                    errors.append(f"Final notification drain: {type(exc).__name__}: {exc}")
                if drained_packets:
                    self.evidence.event("cleanup_notification_drain", self.now(),
                                        packets=drained_packets, samples=drained_samples)
            if self._raw_packets_file is not None:
                self._raw_packets_file.close()
                self._raw_packets_file = None
                self.evidence.report["raw_fad3_capture"]["packet_count"] = self._raw_packets_count
            self.evidence.report["link_final"] = self.snapshot()
            self.evidence.report["cleanup"]["ble"] = {
                "disconnected": not self.transport.is_connected(),
                "errors": errors,
            }
            if drained_packets:
                self.evidence.report["cleanup"]["ble"].update(
                    drained_packets=drained_packets, drained_samples=drained_samples,
                )
            self.evidence.save()
            if errors:
                failure = AcceptanceFailure("cleanup_failed", "; ".join(errors))
                if active_error:
                    self.evidence.error(failure)
                else:
                    raise failure
