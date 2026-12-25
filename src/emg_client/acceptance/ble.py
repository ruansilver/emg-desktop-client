"""Phased BLE acceptance using the product source, parser and P2 preprocessing runtime."""

from __future__ import annotations

import array
import logging
import math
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
from emg_client.emg.contracts import (
    BleConstants,
    BleDeviceConfig,
    EmgBatch,
    EmgRecordedPacket,
    V5DeviceInfo,
    V5DeviceStatsSnapshot,
)
from emg_client.emg.mock_source import MockEmgSource
from emg_client.platform_adapters.base import normalize_ble_device_id
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.processes.p2_emg import P2EmgRuntime

_RHS_REG_NAMES: tuple[str, ...] = ("R0", "R1", "R4", "R5", "R6", "R7")
_MOCK_LARGE_PKT_MTU: int = 498


def _serialize_device_info(info: V5DeviceInfo | None) -> dict[str, Any] | None:
    if info is None:
        return None
    regs = [int(v) for v in info.rhs_regs]
    regs_hex = [f"0x{v:04X}" for v in regs]
    return {
        "device_uid_hex": info.device_uid_hex,
        "git_commit_hex": info.git_commit_hex,
        "board_type": int(info.board_type),
        "hw_rev": int(info.hw_rev),
        "fw_version": [int(v) for v in info.fw_version],
        "fw_version_str": info.fw_version_str,
        "build_flags": int(info.build_flags),
        "build_flags_hex": f"0x{int(info.build_flags):02X}",
        "build_date": info.build_date,
        "tx_phy": int(info.tx_phy),
        "rx_phy": int(info.rx_phy),
        "dle_tx_len": int(info.dle_tx_len),
        "dle_rx_len": int(info.dle_rx_len),
        "conn_interval_1250us": int(info.conn_interval_1250us),
        "conn_interval_ms": float(info.conn_interval_ms),
        "rhs_regs": regs,
        "rhs_regs_hex": regs_hex,
        "rhs_regs_named": {
            name: {"dec": dec_val, "hex": hex_val}
            for name, dec_val, hex_val in zip(_RHS_REG_NAMES, regs, regs_hex, strict=True)
        },
        "reg_flags": int(info.reg_flags),
        "reg_flags_hex": f"0x{int(info.reg_flags):02X}",
        "hw_ready_mask": int(info.hw_ready_mask),
        "hw_ready_mask_hex": f"0x{int(info.hw_ready_mask):02X}",
    }


def _serialize_device_stats(snap: V5DeviceStatsSnapshot) -> dict[str, Any]:
    return {
        "stream_id": int(snap.stream_id),
        "snapshot_id": int(snap.snapshot_id),
        "page0": asdict(snap.page0),
        "page1": asdict(snap.page1),
        "page2": asdict(snap.page2),
    }


def _empty_interval_summary() -> dict[str, Any]:
    return {"count": 0, "p50": None, "p95": None, "p99": None, "max": None}


def _summarize_intervals_ms(intervals: array.array | None) -> dict[str, Any]:
    if not intervals:
        return _empty_interval_summary()
    arr = np.frombuffer(intervals, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return {
        "count": int(arr.size),
        "p50": round(float(p50), 4),
        "p95": round(float(p95), 4),
        "p99": round(float(p99), 4),
        "max": round(float(arr.max()), 4),
    }


@dataclass(frozen=True)
class LinkOptions:
    mode: str = "mock"
    device_id: str | None = None
    device_name: str = "wristband2"
    sample_rate: int = 2000
    max_pkt_n: int = BleConstants.FAD3_DEFAULT_MAX_N
    notch_mode: str = "none"
    notch_freq: float = 50.0
    scan_seconds: float = 30
    duration_seconds: float = 300
    restart_seconds: float = 10
    stop_seconds: float = 5
    recovery_seconds: float = 90
    skip_disconnect: bool = False
    scan_adapter: str | None = None
    tick_unit: str = "us"
    mock_wire_protocol: str = "0x05"

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_pkt_n, bool)
            or not isinstance(self.max_pkt_n, int)
            or not (BleConstants.FAD3_MIN_N <= self.max_pkt_n <= BleConstants.FAD3_ABS_MAX_N)
        ):
            raise ValueError(
                f"max_pkt_n must be an int in "
                f"{BleConstants.FAD3_MIN_N}..{BleConstants.FAD3_ABS_MAX_N}, "
                f"got {self.max_pkt_n!r}"
            )
        if self.notch_mode not in ("none", "single", "comb"):
            raise ValueError(
                f"notch_mode must be 'none', 'single', or 'comb', got {self.notch_mode!r}"
            )
        if (
            isinstance(self.notch_freq, bool)
            or not isinstance(self.notch_freq, (int, float))
            or not (math.isfinite(self.notch_freq) and self.notch_freq >= 1.0)
        ):
            raise ValueError(
                f"notch_freq must be finite and >= 1.0 Hz, got {self.notch_freq!r}"
            )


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
            mock_mtu = (
                _MOCK_LARGE_PKT_MTU
                if options.max_pkt_n > BleConstants.FAD3_DEFAULT_MAX_N
                else BleConstants.REQUEST_MTU
            )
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
                    negotiated_mtu=mock_mtu,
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
        self._active_packet_intervals_ms: array.array | None = None
        self._active_packet_prev_ns: int | None = None
        self._active_packet_prev_epoch: int | None = None
        self._active_packet_count: int = 0
        self._phase_exp_summaries: dict[str, dict[str, Any]] = {}
        self._stop_interval_summaries: dict[str, dict[str, Any]] = {}
        self._last_session_stopped_payload: dict[str, Any] | None = None
        self._session_p2_output_start: int = 0
        self._session_p2_drop_start: int = 0
        self._session_std_output_start: int = 0
        self._session_notif_overflow_start: int = 0
        self._session_had_controlled_disconnect: bool = False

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
        curr_epoch = self.source.clock_epoch_id if self.source is not None else None
        if self.source is not None and self._raw_capture_epoch != curr_epoch:
            self._raw_capture_epoch = curr_epoch
            self.evidence.report["raw_fad3_capture"]["source_epoch_starts"].append({
                "packet_index": self._raw_packets_count,
                "source_epoch_id": self._raw_capture_epoch})
        if self._active_packet_intervals_ms is not None:
            self._active_packet_count += 1
            if (
                self._active_packet_prev_ns is not None
                and self._active_packet_prev_epoch == curr_epoch
                and received_ns >= self._active_packet_prev_ns
            ):
                self._active_packet_intervals_ms.append(
                    (received_ns - self._active_packet_prev_ns) / 1_000_000.0
                )
            self._active_packet_prev_ns = received_ns
            self._active_packet_prev_epoch = curr_epoch
        self._raw_packets_file.write(struct.pack("<QI", received_ns, len(payload)))
        self._raw_packets_file.write(payload)
        self._raw_packets_count += 1

    def snapshot(self) -> dict[str, Any]:
        if self.source is None:
            return {}
        result: dict[str, Any] = {
            "stream": asdict(self.source.diagnostics),
            "link": self.source.link_snapshot(),
            "notifications": self.source.notification_accounting(),
        }
        info = _serialize_device_info(self.source.device_info)
        if info is not None:
            result["device_info"] = info
        if self.runtime:
            result["p2_samples"] = asdict(self.runtime.sample_accounting)
            telemetry = self.runtime.build_telemetry_payload(live_rate=False)
            result["reorder_quality"] = telemetry["reorder_quality"]
            result["resampling_quality"] = telemetry["resampling_quality"]
            result["recovered_stream"] = telemetry["quality_metrics"]
        return result

    def _capture_device_stats(self, phase_name: str, phase: dict[str, Any]) -> dict[str, Any]:
        if self.source is None:
            entry: dict[str, Any] = {"error": "BLE source not initialized"}
        elif not self.source.is_connected or not self.transport.is_connected():
            entry = {"error": "BLE link disconnected before GET_STATS"}
        elif (self.source.active_stream_id or self.source.last_stream_id) == 0:
            entry = {"error": "No active or recently stopped stream_id for GET_STATS"}
        else:
            try:
                snap = self.source.get_device_stats()
                entry = _serialize_device_stats(snap)
            except Exception as exc:
                entry = {"error": f"{type(exc).__name__}: {exc}"}
        phase["device_stats"] = entry
        stats_map = self.evidence.report.setdefault("device_stats", {})
        stats_map[phase_name] = entry
        return entry

    def _build_phase_exp_summary(
        self,
        *,
        packet_count: int,
        packet_interval_ms: dict[str, Any],
        backfilled_samples_count: int,
        max_backfill_lateness_ms: float,
        late_dropped_count: int,
        confirmed_missing_slots: int,
        settled_gap_count: int,
        max_slot_gap: int,
        unique_accepted: int,
        output_samples: int,
        standardized_output_samples: int,
        pending_micro_batch_samples: int,
        pending_reorder_samples: int,
        elapsed_s: float,
        arrival_hz: float,
        max_host_gap_ms: float,
        max_tick_gap_ms: float,
        stable_rate_window: bool,
        device_stats: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Build live-phase observations without fabricating cross-section ratios or P4 W."""
        page0 = device_stats.get("page0") if isinstance(device_stats, dict) else None
        page1 = device_stats.get("page1") if isinstance(device_stats, dict) else None
        page2 = device_stats.get("page2") if isinstance(device_stats, dict) else None
        has_stats = isinstance(page0, dict) and isinstance(page1, dict) and isinstance(page2, dict)
        s_live = int(page0["total_sched_slots"]) if has_stats else None
        return {
            "section_scope": "live_in_flight",
            "packet_count": int(packet_count),
            "packet_interval_ms": packet_interval_ms,
            "backfilled_samples_count": int(backfilled_samples_count),
            "max_backfill_lateness_ms": round(float(max_backfill_lateness_ms), 4),
            "late_dropped_count": int(late_dropped_count),
            "confirmed_missing_slots": int(confirmed_missing_slots),
            "settled_gap_count": int(settled_gap_count),
            "max_slot_gap": int(max_slot_gap),
            "phase_u_delta": int(unique_accepted),
            "p2_output_samples": int(output_samples),
            "live_device_sched_slots": s_live,
            "W": None,
            "w_over_s": None,
            "w_verification_status": "unverified_no_p4",
            "u_over_s": None,
            "live_section_note": (
                "in-flight phase counters; live GET_STATS S and host phase_u_delta are not "
                "from the same closed section; see stop_intervals for post-stop reconciliation"
            ),
            "standardized_output_samples": int(standardized_output_samples),
            "pending_micro_batch_samples": int(pending_micro_batch_samples),
            "pending_reorder_samples": int(pending_reorder_samples),
            "ring_high_watermark": int(page2["ring_high_watermark"]) if has_stats else None,
            "ring_drop_slots": int(page1["ring_drop_slots"]) if has_stats else None,
            "spi_error_slots": int(page0["spi_error_slots"]) if has_stats else None,
            "missed_period_slots": int(page0["missed_period_slots"]) if has_stats else None,
            "tx_discard_slots": int(page1["tx_discard_slots"]) if has_stats else None,
            "oldest_age_ms": int(page2["oldest_age_ms"]) if has_stats else None,
            "timing_anomaly_slots": int(page2["timing_anomaly_slots"]) if has_stats else None,
            "first_submit_samples": int(page1["first_submit_samples"]) if has_stats else None,
            "tx_packets_submitted": int(page2["tx_packets_submitted"]) if has_stats else None,
            "pending_samples_device": int(page2["pending_samples"]) if has_stats else None,
            "elapsed_s": float(elapsed_s),
            "arrival_hz": float(arrival_hz),
            "max_host_gap_ms": float(max_host_gap_ms),
            "max_tick_gap_ms": float(max_tick_gap_ms),
            "stable_rate_window": bool(stable_rate_window),
        }

    def _record_stop_interval_summary(
        self,
        stop_phase_name: str,
        phase: dict[str, Any],
        device_stats: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Record post-stop same-interval terminal values, pending counts, and losses."""
        assert self.runtime is not None and self.source is not None
        stop_payload = self._last_session_stopped_payload or self.runtime.build_telemetry_payload(
            live_rate=False
        )
        qm = stop_payload.get("quality_metrics") if isinstance(stop_payload, dict) else {}
        stop_cmd = qm.get("stop_command") if isinstance(qm, dict) else {}
        if not isinstance(stop_cmd, dict):
            stop_cmd = {}
        reorder_q = stop_payload.get("reorder_quality") if isinstance(stop_payload, dict) else {}
        if not isinstance(reorder_q, dict):
            reorder_q = {}

        stop_stream_id = stop_cmd.get("stream_id")
        stop_source_epoch = stop_cmd.get("source_epoch_id")
        stop_end_slot = stop_cmd.get("end_slot")
        stop_drained_flag = stop_cmd.get("drained_flag")
        stop_response_status = stop_cmd.get("response_status")
        tail_reconciliation = stop_cmd.get("tail_reconciliation")
        tail_reconciliation_reason = stop_cmd.get("tail_reconciliation_reason")
        tail_missing_slots = int(stop_cmd.get("tail_missing_slots") or 0)
        tail_missing_range = stop_cmd.get("tail_missing_range")
        boot_id = stop_cmd.get("boot_id")

        session_u_total = int(reorder_q.get("unique_valid_slots_accepted", 0))
        reorder_matches_stopped = (
            stop_stream_id is not None
            and self.runtime._reorder.active_stream_id == stop_stream_id
            and (
                stop_source_epoch is None
                or self.runtime._reorder.source_epoch_id == stop_source_epoch
            )
        )
        stream_u = (
            int(reorder_q.get("current_stream_unique_accepted", session_u_total))
            if reorder_matches_stopped
            else 0
        )

        p2_output_samples = int(
            self.runtime.sample_accounting.consumed - self._session_p2_output_start
        )
        p2_standardized_output_samples = int(
            self.runtime.standardized_accounting.consumed - self._session_std_output_start
        )
        p2_write_queue_dropped_raw = int(
            self.runtime.sample_accounting.drop_overflow - self._session_p2_drop_start
        )
        notif = self.source.notification_accounting()
        notification_overflow = int(notif["overflow"] - self._session_notif_overflow_start)
        pending_notifications = int(notif["pending"])
        pending_reorder_samples = int(reorder_q.get("pending_samples", 0))
        pending_micro_batch_samples = int(stop_payload.get("pending_micro_batch_samples", 0))

        page0 = device_stats.get("page0") if isinstance(device_stats, dict) else None
        page1 = device_stats.get("page1") if isinstance(device_stats, dict) else None
        page2 = device_stats.get("page2") if isinstance(device_stats, dict) else None
        stats_stream_id = (
            int(device_stats["stream_id"])
            if isinstance(device_stats, dict) and "stream_id" in device_stats
            else None
        )
        stats_valid = (
            isinstance(page0, dict)
            and isinstance(page1, dict)
            and isinstance(page2, dict)
            and (stop_stream_id is None or stats_stream_id == int(stop_stream_id))
        )

        s_total = int(page0["total_sched_slots"]) if stats_valid else None
        missed = int(page0["missed_period_slots"]) if stats_valid else None
        spi_err = int(page0["spi_error_slots"]) if stats_valid else None
        ring_drop = int(page1["ring_drop_slots"]) if stats_valid else None
        tx_discard = int(page1["tx_discard_slots"]) if stats_valid else None
        first_submit = int(page1["first_submit_samples"]) if stats_valid else None
        tx_packets = int(page2["tx_packets_submitted"]) if stats_valid else None
        ring_hwm = int(page2["ring_high_watermark"]) if stats_valid else None
        pending_dev = int(page2["pending_samples"]) if stats_valid else None
        oldest_age_ms = int(page2["oldest_age_ms"]) if stats_valid else None
        timing_anom = int(page2["timing_anomaly_slots"]) if stats_valid else None

        fw_unaccounted = (
            s_total - (missed + spi_err + ring_drop + tx_discard + first_submit + pending_dev)
            if stats_valid
            and s_total is not None
            and missed is not None
            and spi_err is not None
            and ring_drop is not None
            and tx_discard is not None
            and first_submit is not None
            and pending_dev is not None
            else None
        )
        stop_end_slot_minus_s = (
            int(stop_end_slot) - s_total
            if stop_end_slot is not None and s_total is not None
            else None
        )
        s_minus_u = (s_total - stream_u) if s_total is not None else None
        same_closed_interval = bool(
            stats_valid
            and stop_response_status == "acknowledged"
            and stop_drained_flag == 1
            and stop_end_slot is not None
            and s_total is not None
            and int(stop_end_slot) == s_total
            and pending_dev == 0
        )
        u_over_s = (
            round(stream_u / s_total, 6)
            if same_closed_interval and s_total is not None and s_total > 0
            else None
        )

        settled_gaps = reorder_q.get("settled_gaps", [])
        if not isinstance(settled_gaps, list):
            settled_gaps = []
        confirmed_missing_slots = int(reorder_q.get("confirmed_missing_slots", 0))
        settled_gap_count = int(reorder_q.get("settled_gap_count", 0))
        max_slot_gap = max((int(g.get("missing_count", 0)) for g in settled_gaps), default=0)

        summary: dict[str, Any] = {
            "section_scope": "post_stop_same_interval",
            "stop_phase": stop_phase_name,
            "stream_id": stop_stream_id,
            "stats_stream_id": stats_stream_id,
            "boot_id": boot_id,
            "source_epoch_id": stop_source_epoch,
            "session_has_disconnect": bool(stop_payload.get("has_disconnect", False)),
            "expected_disconnect_session": bool(self._session_had_controlled_disconnect),
            "tail_integrity": stop_payload.get("tail_integrity"),
            "tail_integrity_reason": stop_payload.get("tail_integrity_reason"),
            "stop_response_status": stop_response_status,
            "stop_end_slot": stop_end_slot,
            "stop_drained_flag": stop_drained_flag,
            "tail_reconciliation": tail_reconciliation,
            "tail_reconciliation_reason": tail_reconciliation_reason,
            "tail_missing_slots": tail_missing_slots,
            "tail_missing_range": tail_missing_range,
            "observed_next_expected_slot": stop_cmd.get("observed_next_expected_slot"),
            "final_next_expected_slot": stop_cmd.get("final_next_expected_slot"),
            "same_closed_interval": same_closed_interval,
            "S": s_total,
            "U": stream_u,
            "session_u_total": session_u_total,
            "p2_output_samples": p2_output_samples,
            "p2_standardized_output_samples": p2_standardized_output_samples,
            "W": None,
            "w_over_s": None,
            "w_verification_status": "unverified_no_p4",
            "u_over_s": u_over_s,
            "pending": {
                "device_pending_samples": pending_dev,
                "reorder_pending_samples": pending_reorder_samples,
                "micro_batch_pending_samples": pending_micro_batch_samples,
                "notification_pending_packets": pending_notifications,
            },
            "losses": {
                "missed_period_slots": missed,
                "spi_error_slots": spi_err,
                "ring_drop_slots": ring_drop,
                "tx_discard_slots": tx_discard,
                "firmware_unaccounted_slots": fw_unaccounted,
                "stop_end_slot_minus_s": stop_end_slot_minus_s,
                "s_minus_u": s_minus_u,
                "confirmed_missing_slots": confirmed_missing_slots,
                "settled_gap_count": settled_gap_count,
                "max_slot_gap": max_slot_gap,
                "tail_missing_slots": tail_missing_slots,
                "late_dropped_count": int(reorder_q.get("late_dropped_count", 0)),
                "slot_value_conflicts": int(reorder_q.get("slot_value_conflicts", 0)),
                "notification_overflow": notification_overflow,
                "p2_write_queue_dropped_raw": p2_write_queue_dropped_raw,
                "u_minus_p2_output": session_u_total - p2_output_samples,
                "u_minus_w": None,
            },
            "device_terminal": {
                "first_submit_samples": first_submit,
                "tx_packets_submitted": tx_packets,
                "ring_high_watermark": ring_hwm,
                "oldest_age_ms": oldest_age_ms,
                "timing_anomaly_slots": timing_anom,
            },
            "settled_gaps": settled_gaps,
        }
        phase["stop_interval_summary"] = summary
        self._stop_interval_summaries[stop_phase_name] = summary
        self.evidence.report["exp_summary"] = self._build_report_exp_summary()
        return summary

    def _build_quality_assessment(self, *, execution_completed: bool) -> dict[str, Any]:
        """Separate script completion from quality pass; detect S014-class failures."""
        failed_checks: list[dict[str, Any]] = []
        unverified_checks: list[dict[str, Any]] = [
            {
                "check": "raw_disk_write_W_and_W_over_S",
                "reason": (
                    "link suite runs without P4 storage writer; W and W/S are unverified "
                    "(use product suite for real raw disk write verification)"
                ),
            }
        ]

        if not self._stop_interval_summaries:
            unverified_checks.append(
                {
                    "check": "post_stop_interval_reconciliation",
                    "reason": "no post-stop interval has been recorded yet",
                }
            )

        for name, iv in self._stop_interval_summaries.items():
            losses = iv["losses"]
            pending = iv["pending"]
            dev = iv["device_terminal"]

            if iv["stop_response_status"] != "acknowledged" or iv["stop_drained_flag"] != 1:
                failed_checks.append(
                    {
                        "interval": name,
                        "check": "stop_ack_received_and_drained",
                        "detail": (
                            f"response_status={iv['stop_response_status']!r}, "
                            f"drained_flag={iv['stop_drained_flag']!r}"
                        ),
                    }
                )
            if (
                iv["tail_reconciliation"] not in ("complete", "empty")
                or iv["tail_missing_slots"] != 0
            ):
                failed_checks.append(
                    {
                        "interval": name,
                        "check": "tail_reconciliation_no_deficit",
                        "detail": (
                            f"status={iv['tail_reconciliation']!r}, "
                            f"reason={iv['tail_reconciliation_reason']!r}, "
                            f"tail_missing_slots={iv['tail_missing_slots']}, "
                            f"range={iv['tail_missing_range']!r}"
                        ),
                    }
                )
            if not iv["expected_disconnect_session"] and iv["tail_integrity"] != "verified":
                failed_checks.append(
                    {
                        "interval": name,
                        "check": "tail_integrity_verified",
                        "detail": (
                            f"tail_integrity={iv['tail_integrity']!r}, "
                            f"reason={iv['tail_integrity_reason']!r}"
                        ),
                    }
                )
            if iv["S"] is None:
                msg = "post-stop GET_STATS unavailable or mismatched stream_id"
                failed_checks.append(
                    {"interval": name, "check": "post_stop_device_stats_available", "detail": msg}
                )
                unverified_checks.append(
                    {"interval": name, "check": "post_stop_device_stats_available", "reason": msg}
                )
            else:
                if losses["stop_end_slot_minus_s"] != 0:
                    failed_checks.append(
                        {
                            "interval": name,
                            "check": "stop_end_slot_matches_stats_s",
                            "detail": (
                                f"stop_end_slot={iv['stop_end_slot']}, S={iv['S']}, "
                                f"diff={losses['stop_end_slot_minus_s']}"
                            ),
                        }
                    )
                if (
                    losses["firmware_unaccounted_slots"] != 0
                    or pending["device_pending_samples"] != 0
                ):
                    fw_un = losses["firmware_unaccounted_slots"]
                    dev_pend = pending["device_pending_samples"]
                    failed_checks.append(
                        {
                            "interval": name,
                            "check": "firmware_four_layer_conservation",
                            "detail": (
                                f"firmware_unaccounted_slots={fw_un}, "
                                f"device_pending_samples={dev_pend}"
                            ),
                        }
                    )
                for dev_loss_key in (
                    "missed_period_slots",
                    "spi_error_slots",
                    "ring_drop_slots",
                    "tx_discard_slots",
                ):
                    if losses[dev_loss_key]:
                        failed_checks.append(
                            {
                                "interval": name,
                                "check": f"device_{dev_loss_key}_zero",
                                "detail": f"{dev_loss_key}={losses[dev_loss_key]}",
                            }
                        )
                if losses["s_minus_u"] != 0:
                    failed_checks.append(
                        {
                            "interval": name,
                            "check": "post_stop_s_equals_u",
                            "detail": f"S={iv['S']}, U={iv['U']}, S-U={losses['s_minus_u']}",
                        }
                    )
                if dev["timing_anomaly_slots"]:
                    failed_checks.append(
                        {
                            "interval": name,
                            "check": "device_timing_anomaly_slots_zero",
                            "detail": f"timing_anomaly_slots={dev['timing_anomaly_slots']}",
                        }
                    )

            for host_loss_key in (
                "confirmed_missing_slots",
                "late_dropped_count",
                "slot_value_conflicts",
                "notification_overflow",
                "p2_write_queue_dropped_raw",
            ):
                if losses[host_loss_key]:
                    failed_checks.append(
                        {
                            "interval": name,
                            "check": f"host_{host_loss_key}_zero",
                            "detail": f"{host_loss_key}={losses[host_loss_key]}",
                        }
                    )
            if (
                pending["reorder_pending_samples"] != 0
                or pending["micro_batch_pending_samples"] != 0
                or pending["notification_pending_packets"] != 0
            ):
                failed_checks.append(
                    {
                        "interval": name,
                        "check": "host_pending_zero_after_stop",
                        "detail": str(pending),
                    }
                )
            if losses["u_minus_p2_output"] != 0:
                failed_checks.append(
                    {
                        "interval": name,
                        "check": "session_u_equals_p2_output",
                        "detail": (
                            f"session_u_total={iv['session_u_total']}, "
                            f"p2_output_samples={iv['p2_output_samples']}, "
                            f"diff={losses['u_minus_p2_output']}"
                        ),
                    }
                )

        if self.source is not None and self.source.link_diagnostics.ingress_bad_header_count > 0:
            failed_checks.append(
                {
                    "interval": "link",
                    "check": "ingress_bad_header_count_zero",
                    "detail": (
                        f"ingress_bad_header_count="
                        f"{self.source.link_diagnostics.ingress_bad_header_count}"
                    ),
                }
            )

        quality_passed = bool(
            execution_completed and self._stop_interval_summaries and not failed_checks
        )
        verdict = (
            "passed" if quality_passed else ("failed" if execution_completed else "incomplete")
        )
        return {
            "execution_completed": bool(execution_completed),
            "quality_passed": quality_passed,
            "verdict": verdict,
            "w_verification_status": "unverified_no_p4",
            "failed_checks": failed_checks,
            "unverified_checks": unverified_checks,
        }

    def _build_report_exp_summary(self, *, execution_completed: bool = False) -> dict[str, Any]:
        primary_name: str | None = None
        if "stable_stream" in self._phase_exp_summaries:
            primary_name = "stable_stream"
        elif self._phase_exp_summaries:
            primary_name = next(iter(self._phase_exp_summaries))
        primary = self._phase_exp_summaries.get(primary_name) if primary_name else None

        primary_stop_name: str | None = None
        if "stop_hold" in self._stop_interval_summaries:
            primary_stop_name = "stop_hold"
        elif self._stop_interval_summaries:
            primary_stop_name = next(iter(self._stop_interval_summaries))
        primary_stop = (
            self._stop_interval_summaries.get(primary_stop_name) if primary_stop_name else None
        )
        stop_losses = primary_stop["losses"] if primary_stop else {}
        stop_pending = primary_stop["pending"] if primary_stop else {}
        stop_dev = primary_stop["device_terminal"] if primary_stop else {}
        assessment = self._build_quality_assessment(execution_completed=execution_completed)

        return {
            "sample_rate_hz": int(self.options.sample_rate),
            "requested_max_pkt_n": int(self.options.max_pkt_n),
            "effective_n_max": (
                int(self.source.link_diagnostics.effective_n_max)
                if self.source is not None and self.source.link_diagnostics.effective_n_max > 0
                else None
            ),
            "negotiated_mtu": (
                self.source.link_diagnostics.negotiated_mtu if self.source is not None else None
            ),
            "notch_mode": self.options.notch_mode,
            "notch_freq_hz": float(self.options.notch_freq),
            "primary_phase": primary_name,
            "primary_stop_interval": primary_stop_name,
            "packet_interval_ms": (
                primary["packet_interval_ms"] if primary else _empty_interval_summary()
            ),
            "backfilled_samples_count": primary["backfilled_samples_count"] if primary else 0,
            "max_backfill_lateness_ms": primary["max_backfill_lateness_ms"] if primary else 0.0,
            "late_dropped_count": (
                stop_losses.get("late_dropped_count", 0)
                if primary_stop
                else (primary["late_dropped_count"] if primary else 0)
            ),
            "confirmed_missing_slots": (
                stop_losses.get("confirmed_missing_slots", 0)
                if primary_stop
                else (primary["confirmed_missing_slots"] if primary else 0)
            ),
            "settled_gap_count": (
                stop_losses.get("settled_gap_count", 0)
                if primary_stop
                else (primary["settled_gap_count"] if primary else 0)
            ),
            "max_slot_gap": (
                stop_losses.get("max_slot_gap", 0)
                if primary_stop
                else (primary["max_slot_gap"] if primary else 0)
            ),
            "S": primary_stop["S"] if primary_stop else None,
            "U": (
                primary_stop["U"]
                if primary_stop
                else (primary["phase_u_delta"] if primary else 0)
            ),
            "p2_output_samples": (
                primary_stop["p2_output_samples"]
                if primary_stop
                else (primary["p2_output_samples"] if primary else 0)
            ),
            "W": None,
            "u_over_s": primary_stop["u_over_s"] if primary_stop else None,
            "w_over_s": None,
            "w_verification_status": "unverified_no_p4",
            "live_phase_u_delta": primary["phase_u_delta"] if primary else 0,
            "live_phase_p2_output_samples": primary["p2_output_samples"] if primary else 0,
            "live_phase_device_sched_slots": (
                primary["live_device_sched_slots"] if primary else None
            ),
            "tail_integrity": primary_stop["tail_integrity"] if primary_stop else None,
            "tail_integrity_reason": (
                primary_stop["tail_integrity_reason"] if primary_stop else None
            ),
            "tail_reconciliation": primary_stop["tail_reconciliation"] if primary_stop else None,
            "tail_missing_slots": primary_stop["tail_missing_slots"] if primary_stop else 0,
            "tail_missing_range": primary_stop["tail_missing_range"] if primary_stop else None,
            "s_minus_u": stop_losses.get("s_minus_u") if primary_stop else None,
            "u_minus_p2_output": stop_losses.get("u_minus_p2_output") if primary_stop else None,
            "u_minus_w": None,
            "firmware_unaccounted_slots": (
                stop_losses.get("firmware_unaccounted_slots") if primary_stop else None
            ),
            "pending_samples_device": (
                stop_pending.get("device_pending_samples")
                if primary_stop
                else (primary["pending_samples_device"] if primary else None)
            ),
            "ring_high_watermark": (
                stop_dev.get("ring_high_watermark")
                if primary_stop
                else (primary["ring_high_watermark"] if primary else None)
            ),
            "ring_drop_slots": (
                stop_losses.get("ring_drop_slots")
                if primary_stop
                else (primary["ring_drop_slots"] if primary else None)
            ),
            "spi_error_slots": (
                stop_losses.get("spi_error_slots")
                if primary_stop
                else (primary["spi_error_slots"] if primary else None)
            ),
            "missed_period_slots": (
                stop_losses.get("missed_period_slots")
                if primary_stop
                else (primary["missed_period_slots"] if primary else None)
            ),
            "tx_discard_slots": (
                stop_losses.get("tx_discard_slots")
                if primary_stop
                else (primary["tx_discard_slots"] if primary else None)
            ),
            "oldest_age_ms": (
                stop_dev.get("oldest_age_ms")
                if primary_stop
                else (primary["oldest_age_ms"] if primary else None)
            ),
            "timing_anomaly_slots": (
                stop_dev.get("timing_anomaly_slots")
                if primary_stop
                else (primary["timing_anomaly_slots"] if primary else None)
            ),
            "final_stop_device_stats": (
                self.evidence.report.get("device_stats", {}).get("final_stop")
            ),
            "phases": dict(self._phase_exp_summaries),
            "stop_intervals": dict(self._stop_interval_summaries),
            "quality_assessment": assessment,
        }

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
            self._session_p2_output_start = self.runtime.sample_accounting.consumed
            self._session_p2_drop_start = self.runtime.sample_accounting.drop_overflow
            self._session_std_output_start = self.runtime.standardized_accounting.consumed
            self._session_notif_overflow_start = (
                self.source.notification_accounting()["overflow"]
                if self.source is not None
                else 0
            )
            self._last_session_stopped_payload = None
            self._session_had_controlled_disconnect = False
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
            if status.event_type == StatusEventType.SESSION_STOPPED:
                self._last_session_stopped_payload = dict(status.payload)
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
            eff_n = self.source.link_diagnostics.effective_n_max
            count = (
                eff_n
                if BleConstants.FAD3_MIN_N <= eff_n <= BleConstants.FAD3_ABS_MAX_N
                else self.options.max_pkt_n
            )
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
            stop_stats = self._capture_device_stats("disconnect_readiness", phase)
            self._record_stop_interval_summary("disconnect_readiness", phase, stop_stats)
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
            reorder_diag = self.runtime._reorder.diagnostics
            ingress_start = reorder_diag.unique_samples_accepted
            backfilled_start = reorder_diag.backfilled_samples_count
            late_dropped_start = reorder_diag.late_dropped_count
            confirmed_missing_start = reorder_diag.confirmed_missing_slots
            settled_gap_start = reorder_diag.settled_gap_count
            gaps_start_idx = len(self.runtime._reorder.settled_gaps)
            std_out_start = self.runtime.standardized_accounting.consumed
            self._active_packet_intervals_ms = array.array("d")
            self._active_packet_prev_ns = None
            self._active_packet_prev_epoch = None
            self._active_packet_count = 0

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
                self._session_had_controlled_disconnect = True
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
                intervals = self._active_packet_intervals_ms
                packet_count = self._active_packet_count
                self._active_packet_intervals_ms = None
                self._active_packet_prev_ns = None
                self._active_packet_prev_epoch = None
                self._active_packet_count = 0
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
                device_stats: dict[str, Any] | None = None
                if name in ("stable_stream", "restart_stream", "recovered_stream"):
                    device_stats = self._capture_device_stats(name, phase)
                curr_diag = self.runtime._reorder.diagnostics
                phase_gaps = self.runtime._reorder.settled_gaps[gaps_start_idx:]
                backfilled_delta = int(curr_diag.backfilled_samples_count - backfilled_start)
                phase_summary = self._build_phase_exp_summary(
                    packet_count=packet_count,
                    packet_interval_ms=_summarize_intervals_ms(intervals),
                    backfilled_samples_count=backfilled_delta,
                    max_backfill_lateness_ms=(
                        float(curr_diag.max_backfill_lateness_ms) if backfilled_delta > 0 else 0.0
                    ),
                    late_dropped_count=int(curr_diag.late_dropped_count - late_dropped_start),
                    confirmed_missing_slots=int(
                        curr_diag.confirmed_missing_slots - confirmed_missing_start
                    ),
                    settled_gap_count=int(curr_diag.settled_gap_count - settled_gap_start),
                    max_slot_gap=max((int(g.missing_count) for g in phase_gaps), default=0),
                    unique_accepted=phase["samples"],
                    output_samples=phase["output_samples"],
                    standardized_output_samples=int(
                        self.runtime.standardized_accounting.consumed - std_out_start
                    ),
                    pending_micro_batch_samples=int(self.runtime._micro_batcher.sample_count),
                    pending_reorder_samples=int(self.runtime._reorder.pending_samples),
                    elapsed_s=elapsed,
                    arrival_hz=phase["arrival_hz"],
                    max_host_gap_ms=samples.max_host_gap_ms,
                    max_tick_gap_ms=samples.max_tick_gap_ms,
                    stable_rate_window=phase["stable_rate_window"],
                    device_stats=device_stats,
                )
                phase["exp_summary"] = phase_summary
                self._phase_exp_summaries[name] = phase_summary
                self.evidence.report["exp_summary"] = self._build_report_exp_summary()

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
                    sampling_rate=self.options.sample_rate,
                    max_pkt_n=self.options.max_pkt_n,
                    tick_unit=self.options.tick_unit,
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
            config.emg.enable_notch = self.options.notch_mode != "none"
            config.emg.notch_strategy = self.options.notch_mode
            config.emg.notch_freq_hz = float(self.options.notch_freq)
            config.emg.validate()
            self.runtime = P2EmgRuntime(
                config,
                queue.Queue(),
                self.status_queue,
                source=self.source,
                emg_data_queue=self.data_queue,
                ble_transport=self.transport,
            )
            self.evidence.report["ble_config"] = asdict(self.source.ble_config)
            self.evidence.report["emg_processing"] = {
                "sample_rate_hz": config.emg.sample_rate_hz,
                "effective_sample_rate_hz": config.emg.effective_sample_rate_hz,
                "enable_bandpass": config.emg.enable_bandpass,
                "bandpass_low_hz": config.emg.bandpass_low_hz,
                "bandpass_high_hz": config.emg.bandpass_high_hz,
                "bandpass_order": config.emg.bandpass_order,
                "enable_notch": config.emg.enable_notch,
                "notch_mode": self.options.notch_mode,
                "notch_strategy": config.emg.notch_strategy,
                "notch_freq_hz": config.emg.notch_freq_hz,
                "notch_q": config.emg.notch_q,
                "comb_exclude_highcut_edge": config.emg.comb_exclude_highcut_edge,
                "reorder_window_seconds": config.emg.reorder_window_seconds,
                "filter_epoch_initial": (
                    self.runtime._pipeline.epoch_history[0].to_dict()
                    if self.runtime._pipeline.epoch_history
                    else None
                ),
            }
            self.evidence.report["link_scope"] = (
                "BLE state machine + in-process P2; P4 in product suite"
            )
            with self.phase("connect_start"):
                self.command(ControlCommandType.START_SESSION)
            info = _serialize_device_info(self.source.device_info)
            if info is not None:
                self.evidence.report["device_info"] = info
                self.evidence.save()
            print(
                f"稳定采集 {self.options.duration_seconds:g} 秒，自动记录心跳与逐阶段统计。",
                flush=True,
            )
            self.collect("stable_stream", self.options.duration_seconds)
            with self.phase("stop_hold") as phase:
                self.command(ControlCommandType.STOP_SESSION)
                phase["stop_ack_required"] = False
                phase["local_collection_stopped"] = not self.source.is_streaming
                stop_stats = self._capture_device_stats("stop_hold", phase)
                self._record_stop_interval_summary("stop_hold", phase, stop_stats)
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
            with self.phase("final_stop") as phase:
                self.command(ControlCommandType.STOP_SESSION)
                final_stats = self._capture_device_stats("final_stop", phase)
                self._record_stop_interval_summary("final_stop", phase, final_stats)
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
            if self.source is not None:
                info = _serialize_device_info(self.source.device_info)
                if info is not None:
                    self.evidence.report["device_info"] = info
                completed_ok = (not active_error) and (not errors)
                summary = self._build_report_exp_summary(execution_completed=completed_ok)
                self.evidence.report["exp_summary"] = summary
                self.evidence.report["quality_assessment"] = summary["quality_assessment"]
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
