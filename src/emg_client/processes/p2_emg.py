"""Independent P2 EMG acquisition runtime and spawn worker loop (2000Hz batching + hot reload)."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback
from collections import deque
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from emg_client.config.models import (
    AppConfig,
    ConfigValidationError,
    EmgConfig,
    changed_locked_session_emg_fields,
)
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    QueueAccounting,
    SessionParticipants,
    StatusEvent,
    StatusEventType,
)
from emg_client.emg.batching import EmgMicroBatcher
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleakGattTransport,
    BleCommandRejected,
    BleDiscoveredDevice,
    BleGattTransport,
    NonV5FirmwareError,
    V5HardwareFaultError,
    V5StopStreamContext,
    calculate_reconnect_backoff_ms,
    filter_and_rank_discovered_devices,
)
from emg_client.emg.contracts import (
    BleConstants,
    BleDeviceConfig,
    EmgBatch,
    EmgRecordedPacket,
    EmgResampledBatch,
    RawQualityInterval,
    SlotGapInterval,
    V5ClockProbeSample,
    V5DeviceStatsSnapshot,
    V5MarkKind,
    V5MarkResponse,
    V5Opcode,
    ble_rate_error,
    rate_hz_to_v5_code,
)
from emg_client.emg.filter_config import EmgPipelineConfig, FilterEpochEvent
from emg_client.emg.mock_source import DEFAULT_MOCK_DEVICE_ID, MockEmgSource
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.recording import EmgRecordingStream
from emg_client.emg.reorder import EmgReorderBuffer, slice_batch_by_slot_range
from emg_client.emg.resampler import SlidingRateMonitor
from emg_client.emg.ring_ipc import EmgWaveformShmSpec, EmgWaveformShmWriter
from emg_client.emg.source import EmgDeviceSource
from emg_client.logging_setup import configure_process_logging
from emg_client.platform_adapters.base import BleAdapter
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.platform_adapters.registry import get_platform_bundle

_LIVE_QUALITY_INTERVAL_S = 0.1


class _DeviceConfigError(ConfigValidationError):
    """Local validation with a field-specific correction safe for the operator."""

    def __init__(self, message: str, *, detail: str = "") -> None:
        super().__init__(detail or message)
        self.user_message = message


def _validate_device_config(config: EmgConfig) -> None:
    if reason := ble_rate_error(config):
        raise _DeviceConfigError(reason)
    try:
        config.validate()
    except ConfigValidationError as exc:
        hw, grid = config.sample_rate_hz, config.resampler.target_sample_rate_hz
        if type(hw) is int and type(grid) is int and grid > hw:
            raise _DeviceConfigError(
                f"输出频率不能超过 {hw} Hz。请调低输出网格采样率。", detail=str(exc),
            ) from exc
        raise


def _device_failure_message(exc: Exception, *, ble: bool, preview: bool = True) -> str:
    if not ble:
        return "模拟设备操作失败。请检查采样设置后重试。"
    if isinstance(exc, BleCommandRejected):
        if exc.error_response.orig_opcode == V5Opcode.SET_CONFIG:
            return "腕带未接受这组设置。请检查采样率后重新连接。"
        return "腕带未接受这次请求。请检查腕带状态后重新连接。"
    if isinstance(exc, NonV5FirmwareError):
        return "所选设备不支持 V5 协议。请选择兼容的腕带。"
    if isinstance(exc, V5HardwareFaultError):
        return "腕带报告硬件故障，无法采集。请检查腕带。"
    cause = exc.__cause__ or exc
    if isinstance(cause, TimeoutError):
        return "等待腕带响应超时。请重新连接腕带。"
    if isinstance(cause, ConnectionError):
        return "腕带连接已断开。请重新连接腕带。"
    if preview:
        return "预览启动失败。请重新连接腕带。"
    return "腕带操作失败。请检查连接后重试。"


def build_emg_source_from_config(
    emg_cfg: EmgConfig,
    *,
    ble_adapter: BleAdapter | None = None,
    realtime_pacing: bool = True,
    segments_per_packet: int = BleConstants.FAD3_DEFAULT_MAX_N,
    ble_transport: BleGattTransport | None = None,
) -> EmgDeviceSource:
    """Instantiate MockEmgSource or BleakEmgSource from top-level EmgConfig."""
    adapter = ble_adapter or get_platform_bundle().ble
    if emg_cfg.source_kind == "mock":
        device_id = emg_cfg.target_device_id or DEFAULT_MOCK_DEVICE_ID
        return MockEmgSource(
            device_id=device_id,
            sample_rate_hz=emg_cfg.sample_rate_hz,
            segments_per_packet=segments_per_packet,
            realtime_pacing=realtime_pacing,
            ble_adapter=adapter,
            tick_unit="us",
        )
    if emg_cfg.source_kind == "ble":
        device_id = emg_cfg.target_device_id or "AA:BB:CC:DD:EE:01"
        ble_cfg = BleDeviceConfig(sampling_rate=emg_cfg.sample_rate_hz, tick_unit="us")
        return BleakEmgSource(
            device_id=device_id,
            sample_rate_hz=emg_cfg.sample_rate_hz,
            ble_config=ble_cfg,
            ble_adapter=adapter,
            transport=(ble_transport if ble_transport is not None else
                       BleakGattTransport(adapter, bluez_adapter=emg_cfg.bluez_adapter)),
        )
    raise ConfigValidationError(f"Unsupported emg.source_kind: {emg_cfg.source_kind!r}")


class P2EmgRuntime:
    """Core runtime for P2 EMG acquisition, dual-stream preprocessing, and queue accounting.

    Can be driven directly in-process for deterministic 2000Hz stress tests or executed
    inside the spawned `P2-EMG` worker process.
    """

    def __init__(
        self,
        config: AppConfig,
        cmd_queue: Any,
        status_queue: Any,
        *,
        emg_data_queue: Any | None = None,
        emg_waveform_spec: EmgWaveformShmSpec | None = None,
        micro_batch_seconds: float = 0.0,
        source: EmgDeviceSource | None = None,
        ble_transport: BleGattTransport | None = None,
        pipeline: EmgPipeline | None = None,
        heartbeat_interval_sec: float = 0.5,
        read_timeout_sec: float = 0.005,
        idle_cmd_timeout_sec: float = 0.02,
        realtime_mock_pacing: bool = True,
        segments_per_packet: int = BleConstants.FAD3_DEFAULT_MAX_N,
        clock_probe_interval_sec: float = 60.0,
        pid: int | None = None,
    ) -> None:
        self._config = config
        self._config.validate()
        self._cmd_queue = cmd_queue
        self._status_queue = status_queue
        self._emg_data_queue = emg_data_queue
        self._waveform = (EmgWaveformShmWriter(emg_waveform_spec)
                          if emg_waveform_spec is not None else None)
        # Direct callers keep the original one-read/one-output API; spawned
        # product workers explicitly enable the 20 ms micro-window below.
        self._micro_batcher = EmgMicroBatcher(micro_batch_seconds)
        self._heartbeat_interval_sec = float(heartbeat_interval_sec)
        self._read_timeout_sec = float(read_timeout_sec)
        self._idle_cmd_timeout_sec = float(idle_cmd_timeout_sec)
        self._pid = os.getpid() if pid is None else int(pid)
        self._role = ProcessRole.P2_EMG
        self._bundle = get_platform_bundle()
        self._realtime_mock_pacing = realtime_mock_pacing
        self._segments_per_packet = segments_per_packet
        self._ble_transport = ble_transport
        self._bluez_adapter = config.emg.bluez_adapter
        self._ble_devices: dict[str, BleDiscoveredDevice] = {}
        self._acceptance_single_connection = False
        self._scan_thread: threading.Thread | None = None
        self._scan_stop = threading.Event()
        self._scan_updates: queue.Queue = queue.Queue(maxsize=32)
        self._scan_result: tuple | None = None
        self._scan_command_id: str | None = None
        self._scan_summary: dict[str, Any] = {}

        self._source: EmgDeviceSource = (
            source
            if source is not None
            else build_emg_source_from_config(
                self._config.emg,
                ble_adapter=self._bundle.ble,
                realtime_pacing=realtime_mock_pacing,
                segments_per_packet=segments_per_packet,
                ble_transport=self._ble_transport,
            )
        )
        if isinstance(self._source, BleakEmgSource):
            self._ble_transport = self._source.transport
        self._pipeline: EmgPipeline = (
            pipeline
            if pipeline is not None
            else EmgPipeline(
                EmgPipelineConfig.from_emg_config(config.emg, effective_rate=True), segmented=True,
            )
        )

        self._recording = EmgRecordingStream(
            config.emg, self._source.sample_rate_hz, self._pipeline,
        )
        self._reset_reorder(config.emg)
        self._locked_capture_spec: EmgConfig | None = None
        self.standardized_accounting = QueueAccounting(queue_name="P2-EMG->P4.standardized_rows")
        self.status_accounting = QueueAccounting(queue_name="P2-EMG->P1.status")
        self.data_accounting = QueueAccounting(queue_name="P2-EMG->P4.emg_data")
        self.sample_accounting = QueueAccounting(queue_name="P2-EMG->P4.emg_samples")
        self.gui_accounting = QueueAccounting(queue_name="P2-EMG->P1.emg_gui")
        self._raw_write_base = replace(self.sample_accounting)
        self._std_write_base = replace(self.standardized_accounting)

        self._session_active: bool = False
        self._preview_enabled: bool = False
        self._preview_output_epoch: int | None = None
        self._shutting_down: bool = False
        self._session_id: str | None = None
        self._collection_mode: str = config.collection_mode
        self._emg_only_auto_resume: bool = False
        self._tail_integrity: str = "verified"
        self._tail_integrity_reason: str | None = None
        self._disconnect_count: int = 0
        self._disconnect_ended_session: bool = False
        self._resume_rejected: bool = False
        self._resume_rejection_reason: str | None = None
        self._reconnecting_for_resume: bool = False
        self._reconnect_attempt_index: int = 0
        self._next_resume_attempt_ns: int = 0
        self._disconnect_start_host_ns: int | None = None
        self._disconnect_start_stream_s: float = 0.0
        self._disconnect_clock_epoch: int = 0
        self._disconnect_stream_id: int = 0
        self._disconnect_last_slot: int = 0
        self._session_device_id: str | None = None
        self._session_device_uid_hex: str | None = None
        self._session_hardware_rate_hz: int = self._source.sample_rate_hz
        self._active_stream_boot_id: int | None = None
        self._active_stream_source_epoch: int | None = None
        self._active_stream_id_started: int = 0
        self._active_stream_start_slot_bound: int | None = None
        self._sealed_segments: list[dict[str, Any]] = []
        self._device_stats_start: V5DeviceStatsSnapshot | None = None
        self._start_mark: V5MarkResponse | None = None
        self._last_stop_reconciliation: dict[str, Any] | None = None
        self._saved_source_auto_reconnect: bool | None = None
        self._clock_probe_interval_sec: float = max(0.001, float(clock_probe_interval_sec))
        self._last_clock_probe_mono_ns: int = 0
        self._clock_probe_count: int = 0
        self._session_wall_start_mono_ns: int | None = None
        self._session_wall_end_mono_ns: int | None = None
        self._session_errors: list[dict[str, Any]] = []
        self._recording_complete = True
        self._last_heartbeat_mono: float = time.monotonic()
        self._session_start_mono = 0.0
        self._preview_start_mono = 0.0
        self._last_live_quality_mono = 0.0
        self._background_mode = False
        self._lifecycle_thread: threading.Thread | None = None
        self._lifecycle_result = True
        self._deferred_commands: deque[ControlCommand] = deque()
        self._status_lock = threading.Lock()

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def source(self) -> EmgDeviceSource:
        return self._source

    @property
    def pipeline(self) -> EmgPipeline:
        return self._pipeline

    @property
    def session_active(self) -> bool:
        return self._session_active

    @property
    def preview_enabled(self) -> bool:
        return self._preview_enabled

    @property
    def preview_active(self) -> bool:
        return bool(
            self._preview_enabled
            and not self._session_active
            and self._source.is_streaming
        )

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def _is_streaming_active(self) -> bool:
        return bool(
            (self._session_active or self._preview_enabled)
            and (self._source.is_streaming or self._reconnecting_for_resume)
        )

    def _is_ble_session_disconnected(self) -> bool:
        if not isinstance(self._source, BleakEmgSource):
            return False
        return bool(
            not self._source.is_connected
            or not self._source.transport.is_connected()
            or self._source._unexpected_disconnect_pending
        )

    def _save_and_disable_source_auto_reconnect(self) -> None:
        if isinstance(self._source, BleakEmgSource) and self._saved_source_auto_reconnect is None:
            self._saved_source_auto_reconnect = bool(self._source._enable_auto_reconnect)
            self._source._enable_auto_reconnect = False

    def _restore_source_auto_reconnect(self) -> None:
        if (
            isinstance(self._source, BleakEmgSource)
            and self._saved_source_auto_reconnect is not None
        ):
            self._source._enable_auto_reconnect = self._saved_source_auto_reconnect
            self._saved_source_auto_reconnect = None

    def _mark_tail_unknown(self, reason: str) -> None:
        """Mark session tail integrity as unknown without overwriting an earlier unknown reason."""
        if self._tail_integrity != "unknown":
            self._tail_integrity = "unknown"
            self._tail_integrity_reason = reason
        elif not self._tail_integrity_reason:
            self._tail_integrity_reason = reason

    def _record_started_ble_stream_boundary(
        self, *, start_slot_bound: int | None = None, started_fresh: bool = False,
    ) -> None:
        """Capture started/resumed BLE stream identity and recording slot lower bound."""
        if not isinstance(self._source, BleakEmgSource):
            self._active_stream_boot_id = None
            self._active_stream_source_epoch = None
            self._active_stream_id_started = 0
            self._active_stream_start_slot_bound = None
            return
        ident = self._source.active_stream_identity
        if ident is not None:
            self._active_stream_boot_id = ident.boot_id
            self._active_stream_source_epoch = ident.source_epoch_id
            self._active_stream_id_started = ident.stream_id
            if started_fresh:
                start_slot_bound = 0
                self._reorder.expect_fresh_stream(ident.source_epoch_id, ident.stream_id)
        else:
            fad0 = self._source.fad0_capabilities
            self._active_stream_boot_id = (
                fad0.boot_id if fad0 is not None else self._source.link_diagnostics.fad0_boot_id
            )
            self._active_stream_source_epoch = self._source.clock_epoch_id
            self._active_stream_id_started = self._source.active_stream_id
        self._active_stream_start_slot_bound = start_slot_bound

    def _device_ledger(self, end_slot: int | None, *, frozen: bool) -> dict[str, Any]:
        """Snapshot counters are observed around MARKs. Only the slots define duration."""
        assert isinstance(self._source, BleakEmgSource)
        sid = self._active_stream_id_started
        lower = self._active_stream_start_slot_bound
        start = self._device_stats_start
        result: dict[str, Any] = {
            "planned_slots_s": (
                end_slot - lower if end_slot is not None and lower is not None
                and end_slot >= lower and not self._disconnect_count else None
            ),
            "device_stats_start": asdict(start) if start else None,
            "device_stats_end": None,
            "delta_missed": None,
            "delta_spi_err": None,
            "delta_ring_drop": None,
            "delta_tx_drop": None,
            "delta_timing_anomaly": None,
        }
        if not sid or self._is_ble_session_disconnected():
            self._mark_tail_unknown("device_stats_disconnected")
            return result
        try:
            end = self._source.get_device_stats(sid)
        except Exception as exc:  # Driver-specific GATT errors also invalidate the snapshot.
            self._mark_tail_unknown("device_stats_end_failed")
            result["device_stats_error"] = str(exc)
            return result
        result["device_stats_end"] = asdict(end)
        if end_slot is not None and (
            end.page0.total_sched_slots < end_slot
            or (frozen and end.page0.total_sched_slots != end_slot)
        ):
            self._mark_tail_unknown("device_stats_slot_mismatch")
        if self._disconnect_count or (start is not None and start.stream_id != sid):
            return result
        # A fresh START_STREAM begins at zero. Its frozen counters cover the entire stream.
        if start is None and lower != 0:
            return result
        for name, page, field in (
            ("delta_missed", "page0", "missed_period_slots"),
            ("delta_spi_err", "page0", "spi_error_slots"),
            ("delta_ring_drop", "page1", "ring_drop_slots"),
            ("delta_tx_drop", "page1", "tx_discard_slots"),
            ("delta_timing_anomaly", "page2", "timing_anomaly_slots"),
        ):
            baseline = getattr(getattr(start, page), field) if start else 0
            result[name] = getattr(getattr(end, page), field) - baseline
        return result

    def _drain_mark_tail(self, preview: list[EmgBatch]) -> dict[str, Any]:
        """Wait for the exclusive end slot, even if the firmware ring was already empty."""
        assert isinstance(self._source, BleakEmgSource)
        source = self._source
        start = self._active_stream_start_slot_bound
        sid = self._active_stream_id_started
        meta: dict[str, Any] = {
            "ack_required": False,
            "response_status": "kept_streaming_for_preview",
            "stream_id": sid,
            "boot_id": self._active_stream_boot_id,
            "source_epoch_id": self._active_stream_source_epoch,
            "mark_start_slot": start,
            "mark_end_slot": None,
            "mark_drain_completed": False,
            "mark_drain_elapsed_ms": None,
        }
        try:
            mark = source.send_mark(V5MarkKind.RECORD_END)
            if mark.stream_id != sid or start is None or mark.mark_slot < start:
                raise RuntimeError("MARK outside the active recording interval")
        except Exception as exc:  # A failed native GATT write must not abort local finalization.
            self._mark_tail_unknown("mark_record_end_failed")
            meta["mark_error"] = str(exc)
            self._drain_received_tail(record_to_storage=True, start_slot=start)
            return meta

        end = mark.mark_slot
        meta["mark_end_slot"] = end
        t0 = source.clock_mono_ns()
        deadline = self._reorder.begin_mark_record_end(sid, end, t0)
        md = self._reorder.mark_drain_state
        if self._reorder.max_seen_slot is not None and self._reorder.max_seen_slot >= end:
            self._mark_tail_unknown("mark_end_before_received_slots")
        while md.active:
            now = source.clock_mono_ns()
            if now >= deadline:
                self._consume_ordered(self._reorder.pop_due(now), record_to_storage=True)
                break
            try:
                batch = source.read_batch(timeout_s=min(0.01, (deadline - now) / 1e9))
            except (RuntimeError, OSError) as exc:
                meta["mark_error"] = str(exc)
                self._mark_tail_unknown("mark_drain_read_failed")
                break
            if batch is not None:
                recorded, following = slice_batch_by_slot_range(
                    batch, start_slot=start, end_slot=end,
                )
                if following is not None:
                    preview.append(following)
                if recorded is not None:
                    self._accept_raw(recorded, record_to_storage=True)
            elif self._is_ble_session_disconnected():
                break
        if md.active:
            self._consume_ordered(
                self._reorder.interrupt_mark_drain(source.clock_mono_ns()), record_to_storage=True,
            )
        if self._is_ble_session_disconnected():
            self._mark_tail_unknown("mark_drain_disconnected")
        elif not md.completed:
            self._mark_tail_unknown("mark_drain_timeout" if md.timed_out else "mark_drain_failed")
        meta["mark_drain_elapsed_ms"] = (source.clock_mono_ns() - t0) / 1e6
        meta["mark_drain_completed"] = md.completed and self._tail_integrity == "verified"
        return meta

    def _seal_stream_segments(self, mark_end: int | None = None) -> None:
        """Extend only this stream's observed spans. Interior gaps come from the resampler."""
        start = self._active_stream_start_slot_bound
        if start is None and not self._disconnect_count:
            return
        # A reconnect keeps the resampler history, even when the next stream reuses an ID.
        spans = self._recording.resampler.raw_slot_segments()
        segments = [asdict(seg) for seg in spans[len(self._sealed_segments):]]
        rate = self._session_hardware_rate_hz
        if not segments:
            if (self._disconnect_count or self._start_mark is None or mark_end is None
                    or start is None or mark_end <= start):
                return
            origin = self._start_mark.mark_time_us / 1e6
            segments.append({
                "clock_epoch": self._active_stream_source_epoch or 0,
                "stream_id": self._active_stream_id_started,
                "hardware_sample_rate_hz": rate, "start_slot": start, "end_slot": start,
                "start_s": origin, "end_s": origin,
            })
        first, last = segments[0], segments[-1]
        if start is None:
            start = first["start_slot"]
        # STOP_STREAM's upper bound is handled separately after validating the ACK.
        end = last["end_slot"] if mark_end is None else mark_end
        if first["start_slot"] < start or last["end_slot"] > end:
            self._mark_tail_unknown("recorded_outside_mark_range")
            return
        start_reason = "mark_start_missing" if mark_end is not None else "stream_start_missing"
        edges = (
            (first, start, first["start_slot"], start_reason),
            (last, last["end_slot"], end, "mark_drain_incomplete"),
        )
        for segment, low, high, reason in edges:
            if high <= low:
                continue
            origin = segment["start_s"]
            slot = segment["start_slot"]
            gap = SlotGapInterval(
                stream_id=segment["stream_id"], clock_epoch=segment["clock_epoch"],
                start_slot=low, end_slot=high, reason=reason,
                start_s=origin + (low - slot) / rate, end_s=origin + (high - slot) / rate,
                settled_host_ns=self._source.clock_mono_ns(),
            )
            self._enqueue_recording(EmgRecordedPacket(slot_gap_intervals=(gap,)))
        first["start_s"] -= (first["start_slot"] - start) / rate
        first["start_slot"] = start
        last["end_s"] += (end - last["end_slot"]) / rate
        last["end_slot"] = end
        last["tail_verified"] = self._tail_integrity == "verified"
        self._sealed_segments.extend(segments)

    def _reconcile_stop_stream_tail(
        self,
        *,
        stop_resp: Any,
        stop_ctx: V5StopStreamContext | None,
        stop_errors: list[dict[str, str]],
        record_to_storage: bool,
    ) -> dict[str, Any]:
        """Reconcile normal V5 STOP_STREAM exclusive upper bound after draining & flushing tail."""
        assert isinstance(self._source, BleakEmgSource)
        response_status = (
            stop_ctx.response_status
            if stop_ctx is not None
            else self._source.link_diagnostics.stop_response_status
        )
        result: dict[str, Any] = {
            "status": "unknown",
            "reason": None,
            "response_status": response_status,
            "device_id": stop_ctx.device_id if stop_ctx is not None else self._source.device_id,
            "device_uid_hex": stop_ctx.device_uid_hex if stop_ctx is not None else None,
            "boot_id": stop_ctx.boot_id if stop_ctx is not None else None,
            "expected_boot_id": self._active_stream_boot_id,
            "stream_id": getattr(stop_resp, "stream_id", None) if stop_resp is not None else None,
            "requested_stream_id": (
                stop_ctx.requested_stream_id
                if stop_ctx is not None
                else self._active_stream_id_started
            ),
            "source_epoch_id": stop_ctx.source_epoch_id if stop_ctx is not None else None,
            "end_slot": getattr(stop_resp, "end_slot", None) if stop_resp is not None else None,
            "drained_flag": (
                getattr(stop_resp, "drained_flag", None) if stop_resp is not None else None
            ),
            "observed_next_expected_slot": self._reorder.next_expected_slot,
            "final_next_expected_slot": self._reorder.next_expected_slot,
            "tail_missing_slots": 0,
            "tail_missing_range": None,
        }

        def _fail_unknown(reason: str) -> dict[str, Any]:
            result["status"] = "unknown"
            result["reason"] = reason
            self._mark_tail_unknown(reason)
            return result

        if stop_errors:
            ops = [e.get("operation", "") for e in stop_errors]
            reason = (
                "stop_stream_drain_failed"
                if "drain_buffered_stream" in ops
                else "stop_stream_failed"
            )
            return _fail_unknown(reason)

        if stop_ctx is None or stop_resp is None:
            reason_map = {
                "timeout": "stop_stream_timeout",
                "rejected": "stop_stream_rejected",
                "disconnected_before_write": "stop_stream_disconnected",
                "write_failed": "stop_stream_write_failed",
                "not_requested": "stop_stream_not_requested",
            }
            return _fail_unknown(reason_map.get(response_status, "stop_stream_missing_ack"))

        if stop_ctx.disconnected_during_stop:
            return _fail_unknown("stop_stream_disconnected")

        if (
            self._session_device_id is not None
            and stop_ctx.device_id != self._session_device_id
        ):
            return _fail_unknown("stop_stream_device_mismatch")

        if (
            self._session_device_uid_hex is not None
            and stop_ctx.device_uid_hex is not None
            and stop_ctx.device_uid_hex != self._session_device_uid_hex
        ):
            return _fail_unknown("stop_stream_device_uid_mismatch")

        expected_boot = self._active_stream_boot_id
        if expected_boot is None and stop_ctx.started_identity is not None:
            expected_boot = stop_ctx.started_identity.boot_id
        if (
            stop_ctx.boot_id is None
            or expected_boot is None
            or stop_ctx.boot_id != expected_boot
        ):
            return _fail_unknown("stop_stream_boot_id_mismatch")

        if (
            stop_ctx.response_status == "stream_mismatch"
            or stop_ctx.requested_stream_id <= 0
            or stop_resp.stream_id != stop_ctx.requested_stream_id
            or (
                self._active_stream_id_started > 0
                and stop_resp.stream_id != self._active_stream_id_started
            )
        ):
            return _fail_unknown("stop_stream_id_mismatch")

        if (
            stop_ctx.source_epoch_id is not None
            and self._reorder.source_epoch_id == stop_ctx.source_epoch_id
        ):
            epoch_ident = self._source.stream_identity_for_epoch(stop_ctx.source_epoch_id)
            if epoch_ident is not None and (
                epoch_ident.boot_id != stop_ctx.boot_id
                or epoch_ident.stream_id != stop_resp.stream_id
                or epoch_ident.device_id != stop_ctx.device_id
            ):
                return _fail_unknown("stop_stream_epoch_identity_mismatch")

        if int(getattr(stop_resp, "drained_flag", 0)) != 1:
            return _fail_unknown("stop_stream_not_drained")

        matches_resampler_epoch = (
            self._reorder.source_epoch_id == stop_ctx.source_epoch_id
            and self._reorder.active_stream_id == stop_resp.stream_id
        )
        out_epoch = (
            self._recording.resampler.active_output_epoch
            if matches_resampler_epoch
            else None
        )
        last_s = self._recording._gap_last_s if matches_resampler_epoch else None

        rec = self._reorder.reconcile_stop_upper_bound(
            stream_id=int(stop_resp.stream_id),
            end_slot=int(stop_resp.end_slot),
            now_host_ns=self._source.clock_mono_ns(),
            source_epoch_id=stop_ctx.source_epoch_id,
            start_slot_bound=self._active_stream_start_slot_bound,
            output_clock_epoch=out_epoch,
            stream_last_s=last_s,
        )
        result["status"] = rec.status
        result["reason"] = rec.reason
        result["observed_next_expected_slot"] = rec.observed_next_expected_slot
        result["final_next_expected_slot"] = self._reorder.next_expected_slot

        if rec.status == "unknown":
            self._mark_tail_unknown(rec.reason or "stop_stream_tail_unverified")
            return result

        if rec.status == "tail_missing" and rec.missing_gap is not None:
            result["tail_missing_slots"] = rec.missing_gap.missing_count
            result["tail_missing_range"] = [
                rec.missing_gap.start_slot,
                rec.missing_gap.end_slot,
            ]
            if matches_resampler_epoch and self._sealed_segments:
                last = self._sealed_segments[-1]
                last["end_slot"] = rec.missing_gap.end_slot
                last["end_s"] = rec.missing_gap.end_s
            if record_to_storage:
                self._enqueue_recording(
                    EmgRecordedPacket(slot_gap_intervals=(rec.missing_gap,)),
                    record_to_storage=True,
                )
        return result

    def _compute_recording_duration_sec(self) -> float | None:
        wall_s: float | None = None
        if self._session_wall_start_mono_ns is not None:
            end_ns = (
                self._session_wall_end_mono_ns
                if self._session_wall_end_mono_ns is not None
                else self._source.clock_mono_ns()
            )
            wall_s = max(0.0, (end_ns - self._session_wall_start_mono_ns) / 1_000_000_000.0)
        segments = self._recording.resampler.raw_slot_segments()
        stream_s: float | None = None
        if segments:
            stream_s = max(0.0, float(segments[-1].end_s) - float(segments[0].start_s))
        if wall_s is None and stream_s is None:
            return None
        return round(max(wall_s or 0.0, stream_s or 0.0), 6)

    def _maybe_send_clock_probe(self, *, force: bool = False) -> V5ClockProbeSample | None:
        """Issue V5 CLOCK_PROBE for continuous/discrete BLE sessions and forward to P4."""
        if not self._session_active or self._collection_mode == "emg_only":
            return None
        if not isinstance(self._source, BleakEmgSource):
            return None
        if not self._source.is_connected or not self._source.transport.is_connected():
            return None
        now_ns = self._source.clock_mono_ns()
        interval_ns = round(self._clock_probe_interval_sec * 1_000_000_000)
        if not force and self._last_clock_probe_mono_ns > 0 and (
            now_ns - self._last_clock_probe_mono_ns
        ) < interval_ns:
            return None
        probe = self._read_clock_probe()
        if probe is not None:
            self._record_clock_probe(probe)
        return probe

    def _read_clock_probe(self) -> V5ClockProbeSample | None:
        assert isinstance(self._source, BleakEmgSource)
        try:
            return self._source.send_clock_probe()
        except Exception:  # Probes are optional, including on native transport failure.
            return None

    def _record_clock_probe(self, probe: V5ClockProbeSample) -> None:
        self._clock_probe_count += 1
        self._last_clock_probe_mono_ns = probe.t4_host_ns
        self._enqueue_recording(
            EmgRecordedPacket(clock_probes=(probe,)),
            record_to_storage=True,
        )

    def _emit_disconnect_gap_to_storage(
        self,
        *,
        end_host_ns: int,
        resumed: bool,
        reason_detail: str = "",
    ) -> None:
        start_host_ns = (
            self._disconnect_start_host_ns
            if self._disconnect_start_host_ns is not None
            else end_host_ns
        )
        period_s = 1.0 / float(max(1, self._session_hardware_rate_hz))
        gap_s = max(period_s, (end_host_ns - start_host_ns) / 1_000_000_000.0)
        start_s = float(self._disconnect_start_stream_s)
        end_s = start_s + gap_s
        est_slots = max(1, round(gap_s * self._session_hardware_rate_hz))
        detail = (
            f"disconnect_index={self._disconnect_count};"
            f"host_start_ns={start_host_ns};host_end_ns={end_host_ns};"
            f"resumed={'true' if resumed else 'false'}"
        )
        if reason_detail:
            detail += f";reason={reason_detail}"
        disc_interval = RawQualityInterval(
            start_s=start_s,
            end_s=end_s,
            clock_epoch=self._disconnect_clock_epoch,
            interval_type="disconnect_gap",
            detail=detail,
        )
        disc_slot_gap = SlotGapInterval(
            clock_epoch=self._disconnect_clock_epoch,
            stream_id=self._disconnect_stream_id,
            start_slot=self._disconnect_last_slot,
            end_slot=self._disconnect_last_slot + est_slots,
            settled_host_ns=end_host_ns,
            start_s=start_s,
            end_s=end_s,
            reason="disconnect_unknown",
        )
        self._enqueue_recording(
            EmgRecordedPacket(
                raw_quality_intervals=(disc_interval,),
                slot_gap_intervals=(disc_slot_gap,),
            ),
            record_to_storage=True,
        )

    def _handle_active_session_ble_disconnect(self) -> None:
        """Tiered BLE disconnect handling per DEC-026 & DEC-011."""
        assert isinstance(self._source, BleakEmgSource)
        self._drain_received_tail(record_to_storage=True)
        disconnect_host_ns = self._source.clock_mono_ns()
        self._source._unexpected_disconnect_pending = False

        last_stream_s = (
            float(self._reorder._last_stream)
            if self._reorder._last_stream is not None
            else float(self._recording._gap_last_s or 0.0)
        )
        last_epoch = (
            int(self._recording.resampler.active_output_epoch)
            if self._recording.resampler.active_output_epoch is not None
            else (
                int(self._reorder.clock_epoch_id)
                if self._reorder.clock_epoch_id is not None
                else 0
            )
        )
        last_stream_id = (
            int(self._reorder.active_stream_id)
            if self._reorder.active_stream_id is not None
            else int(self._source.last_stream_id)
        )
        last_slot = (
            int(self._reorder.max_seen_slot) + 1
            if self._reorder.max_seen_slot is not None
            else 0
        )

        self._disconnect_count += 1
        self._tail_integrity = "unknown"
        self._tail_integrity_reason = "ble_unexpected_disconnect"
        self._disconnect_start_host_ns = disconnect_host_ns
        self._disconnect_start_stream_s = last_stream_s
        self._disconnect_clock_epoch = last_epoch
        self._disconnect_stream_id = last_stream_id
        self._disconnect_last_slot = last_slot

        if self._collection_mode == "emg_only" and self._emg_only_auto_resume:
            # Flush pre-disconnect reorder/micro-batcher without sealing the resampler yet;
            # next resumed epoch triggers clean resampler epoch break + 0x40 + IIR reset.
            self._consume_ordered(self._reorder.flush_all(), record_to_storage=True)
            self.flush_pending_samples(record_to_storage=True)
            self._seal_stream_segments()
            self._reconnecting_for_resume = True
            self._reconnect_attempt_index = 0
            self._next_resume_attempt_ns = disconnect_host_ns
            self.emit_status(
                StatusEventType.EMG_LINK_STATE,
                payload={
                    "session_id": self._session_id,
                    "collection_mode": self._collection_mode,
                    "state": "disconnected_reconnecting",
                    "has_disconnect": True,
                    "disconnect_count": self._disconnect_count,
                    "tail_integrity": "unknown",
                    "auto_resume_enabled": True,
                    "banner_text": (
                        f"数据存在断联（已断连 {self._disconnect_count} 次，"
                        "正在重连并校验同设备与同配置）"
                    ),
                },
            )
            return

        # continuous / discrete (or emg_only without auto-resume): end safely & mark unknown
        self._finish_recording(record_to_storage=True)
        self._session_wall_end_mono_ns = disconnect_host_ns
        self._disconnect_ended_session = True
        self._session_active = False
        self._source._streaming = False
        self._source._stream_start_requested = False
        self._restore_source_auto_reconnect()
        self.emit_status(
            StatusEventType.EMG_LINK_STATE,
            payload={
                "session_id": self._session_id,
                "collection_mode": self._collection_mode,
                "state": "disconnected_session_ended",
                "has_disconnect": True,
                "disconnect_count": self._disconnect_count,
                "tail_integrity": "unknown",
                "disconnect_ended_session": True,
                "auto_resume_enabled": False,
                "banner_text": (
                    "蓝牙已断连，本次采集已安全结束并存盘（尾部完整性未核实，仅保留本地）"
                ),
            },
        )
        self.emit_status(
            StatusEventType.SESSION_STOPPED,
            payload=self._session_stopped_payload(
                session_terminal=True,
                disconnect_ended_session=True,
            ),
        )

    def _verify_resume_identity_and_config(self) -> tuple[bool, str]:
        """Strictly verify same device identity & core hardware config before emg_only resume."""
        assert isinstance(self._source, BleakEmgSource)
        if (
            self._session_device_id is not None
            and self._source.device_id != self._session_device_id
        ):
            return (
                False,
                f"断连重连设备地址不匹配（原 {self._session_device_id}，"
                f"现 {self._source.device_id}），拒绝续录",
            )
        reconnected_uid = (
            self._source.device_info.device_uid_hex
            if self._source.device_info is not None
            else self._source.link_diagnostics.device_uid_hex
        )
        if (
            self._session_device_uid_hex is not None
            and reconnected_uid != self._session_device_uid_hex
        ):
            return (
                False,
                f"断连重连设备 UID 不匹配（原 {self._session_device_uid_hex}，"
                f"现 {reconnected_uid}），禁止跨设备拼接续录",
            )
        fad0 = self._source.fad0_capabilities
        if fad0 is not None:
            if fad0.is_hw_fault:
                return (
                    False,
                    f"重连设备处于硬件故障态（hw_state=0x{fad0.hw_state:02X}），拒绝续录",
                )
            expected_rate_code = rate_hz_to_v5_code(self._session_hardware_rate_hz)
            if not (fad0.supported_rates_mask & (1 << expected_rate_code)):
                return (
                    False,
                    f"重连设备不支持原核心采样率 {self._session_hardware_rate_hz} Hz，拒绝续录",
                )
        if self._source.sample_rate_hz != self._session_hardware_rate_hz:
            return (
                False,
                f"重连核心采样率不一致（原 {self._session_hardware_rate_hz} Hz，"
                f"现 {self._source.sample_rate_hz} Hz），拒绝续录",
            )
        return True, ""

    def _reject_emg_only_resume(self, reason: str) -> None:
        """Reject mismatched device/config on emg_only reconnect and safely close the session."""
        assert isinstance(self._source, BleakEmgSource)
        now_ns = self._source.clock_mono_ns()
        try:
            self._source.disconnect()
        except Exception:
            pass
        self._emit_disconnect_gap_to_storage(
            end_host_ns=now_ns, resumed=False, reason_detail="resume_rejected"
        )
        self._finish_recording(record_to_storage=True)
        self._reconnecting_for_resume = False
        self._resume_rejected = True
        self._resume_rejection_reason = reason
        self._disconnect_ended_session = True
        self._session_active = False
        self._session_wall_end_mono_ns = now_ns
        self._restore_source_auto_reconnect()
        self.emit_status(
            StatusEventType.EMG_LINK_STATE,
            payload={
                "session_id": self._session_id,
                "collection_mode": self._collection_mode,
                "state": "resume_rejected",
                "has_disconnect": True,
                "disconnect_count": self._disconnect_count,
                "tail_integrity": "unknown",
                "resume_rejected": True,
                "reason": reason,
                "banner_text": f"断连续录校验失败并已安全收尾：{reason}",
            },
        )
        self.emit_status(
            StatusEventType.ERROR,
            payload=self.build_telemetry_payload(
                live_rate=False,
                error=reason,
                resume_rejected=True,
                session_terminal=True,
            ),
        )
        self.emit_status(
            StatusEventType.SESSION_STOPPED,
            payload=self._session_stopped_payload(
                session_terminal=True,
                disconnect_ended_session=True,
                resume_rejected=True,
            ),
        )

    def _emg_only_resume_backoff_ms(self) -> int:
        assert isinstance(self._source, BleakEmgSource)
        base_ms = min(self._source.ble_config.reconnect_backoff_base_ms, 5000)
        max_ms = max(base_ms, min(self._source.ble_config.reconnect_backoff_max_ms, 5000))
        return calculate_reconnect_backoff_ms(
            self._reconnect_attempt_index,
            base_ms=base_ms,
            max_ms=max_ms,
        )

    def _execute_emg_only_resume_attempt(self) -> None:
        assert isinstance(self._source, BleakEmgSource)
        self._reconnect_attempt_index += 1
        with self._source._notification_lock:
            self._source._link_diagnostics.reconnect_attempt_count += 1
        try:
            self._source._prepare_reconnect()
            connected_p1 = self._source._reconnect_once(
                recover_phase2=False,
                scan_timeout_s=min(1.0, self._source.ble_config.scan_timeout_ms / 1000.0),
            )
        except (BleCommandRejected, NonV5FirmwareError, V5HardwareFaultError) as exc:
            self._reject_emg_only_resume(f"重连握手被设备拒绝或硬件异常：{exc}")
            return

        if self._source._control_cancel.is_set() or self._shutting_down or not self._session_active:
            try:
                self._source.disconnect()
            except Exception:
                pass
            return

        if not connected_p1:
            delay_ms = self._emg_only_resume_backoff_ms()
            self._next_resume_attempt_ns = self._source.clock_mono_ns() + delay_ms * 1_000_000
            return

        ok, reason = self._verify_resume_identity_and_config()
        if not ok:
            self._reject_emg_only_resume(reason)
            return

        if self._source._control_cancel.is_set() or self._shutting_down or not self._session_active:
            try:
                self._source.disconnect()
            except Exception:
                pass
            return

        try:
            self._source._perform_phase2_start()
        except (BleCommandRejected, NonV5FirmwareError, V5HardwareFaultError) as exc:
            self._reject_emg_only_resume(f"重连启动采样流失败：{exc}")
            return
        except Exception as exc:
            if "effective rate mismatch" in str(exc):
                self._reject_emg_only_resume(f"重连后设备生效采样率码不匹配，拒绝续录：{exc}")
                return
            delay_ms = self._emg_only_resume_backoff_ms()
            self._next_resume_attempt_ns = self._source.clock_mono_ns() + delay_ms * 1_000_000
            return

        cfg_resp = self._source.last_set_config_response
        expected_rc = rate_hz_to_v5_code(self._session_hardware_rate_hz)
        if cfg_resp is not None and cfg_resp.rate_code != expected_rc:
            self._reject_emg_only_resume(
                f"重连后设备生效采样率码不匹配（期望 {expected_rc}，"
                f"实际 {cfg_resp.rate_code}），拒绝续录"
            )
            return

        resume_host_ns = self._source.clock_mono_ns()
        self._record_started_ble_stream_boundary(started_fresh=True)
        self._emit_disconnect_gap_to_storage(end_host_ns=resume_host_ns, resumed=True)
        self._reconnecting_for_resume = False
        self._reconnect_attempt_index = 0
        self._disconnect_start_host_ns = None
        self.emit_status(
            StatusEventType.EMG_LINK_STATE,
            payload={
                "session_id": self._session_id,
                "collection_mode": self._collection_mode,
                "state": "reconnected_resumed",
                "has_disconnect": True,
                "disconnect_count": self._disconnect_count,
                "tail_integrity": "unknown",
                "auto_resume_enabled": True,
                "resumed_stream_id": self._source.active_stream_id,
                "device_uid_hex": self._session_device_uid_hex,
                "banner_text": f"数据存在断联（已断连 {self._disconnect_count} 次，已校验并续录）",
            },
        )

    def _step_emg_only_resume(self) -> None:
        """Attempt one non-blocking reconnect + identity/config verification for emg_only."""
        assert isinstance(self._source, BleakEmgSource)
        if self._source._background_control:
            self._source.poll_control()
            if self._source.control_busy:
                return
        now_ns = self._source.clock_mono_ns()
        if now_ns < self._next_resume_attempt_ns:
            return
        if self._source._background_control:
            self._source._schedule_control(
                "emg_only_resume", self._execute_emg_only_resume_attempt
            )
            return
        self._execute_emg_only_resume_attempt()

    def _live_arrival_rate(self, now: float) -> float | None:
        start_mono = self._session_start_mono if self._session_active else self._preview_start_mono
        return self._ingress_rate.live_rate_hz(now, start_mono)

    def _reset_reorder(
        self, config: EmgConfig, floor: int | None = None, *, start_slot: int | None = None,
    ) -> None:
        self._reorder = EmgReorderBuffer(
            replace(config, sample_rate_hz=self._source.sample_rate_hz,
                    tick_unit=self._source.diagnostics.tick_unit),
            session_start_tick_floor=floor,
            session_start_slot_floor=start_slot - 1 if start_slot else None,
            initial_expected_slot=start_slot,
            session_start_clock_epoch_id=self._source.clock_epoch_id,
        )
        self._reorder_source = self._source
        self._ingress_rate = SlidingRateMonitor(
            config.effective_sample_rate_hz, window_seconds=config.rate_window_seconds)

    def _session_write_accounting(self) -> dict[str, int]:
        return {
            "raw_enqueued": self.sample_accounting.enqueued - self._raw_write_base.enqueued,
            "raw_write_drops": (
                self.sample_accounting.drop_overflow - self._raw_write_base.drop_overflow
            ),
            "std_write_drops": (
                self.standardized_accounting.drop_overflow - self._std_write_base.drop_overflow
            ),
        }

    def _ble_status(self, *, full_audit: bool = False, preview_only: bool = False) -> dict:
        source = self._source
        if not isinstance(source, BleakEmgSource):
            return {}
        link = source.link_snapshot(full_audit=full_audit, preview_only=preview_only)
        first = link.pop("first_packet_received")
        return {
            "device_id": source.device_id,
            "is_connected": link["connected"],
            "is_streaming": source.is_streaming,
            "connection_requested": source.connection_requested,
            "ble_link_diagnostics": link,
            "first_packet_received": first,
            "preview_output_received": (
                first and self._preview_output_epoch is not None
                and self._reorder.source_epoch_id == source.clock_epoch_id
                and self._preview_output_epoch == self._reorder.clock_epoch_id
            ),
        }

    def build_telemetry_payload(
        self,
        *,
        full_audit: bool = True,
        now_mono: float | None = None,
        live_rate: bool | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Construct a rich telemetry snapshot of stream quality, filter epochs, and queues."""
        quality = self._recording.quality_snapshot()
        quality["egress_effective_rate"] = self._recording.rate.snapshot()
        quality.update(self._ingress_rate.snapshot())
        quality["instant_rate_hz"] = self._ingress_rate.rate_hz
        reorder_quality = self._reorder.diagnostics_snapshot(full_audit=full_audit)
        metrics = asdict(self._source.quality_snapshot(full_audit=full_audit))
        metrics.update(self._recording.gap_metrics)
        metrics["wire_valid_samples"] = metrics["valid_samples"]
        metrics["valid_samples"] = reorder_quality["emitted_samples"]
        metrics["effective_hz"] = quality["effective_arrival_hz_mean"] or 0.0
        metrics["clock_epochs"] = reorder_quality.get("clock_epochs", [])
        # A reconnect can reset the parser before any new packet is captured.
        # Terminal metadata must describe the output we actually recorded.
        metrics["tick_unit"] = reorder_quality["effective_tick_unit"]
        metrics["clock_epoch_count"] = len(self._reorder.diagnostics.clock_epochs)
        include_live = (
            (self._session_active or self.preview_active) if live_rate is None else bool(live_rate)
        )
        if include_live:
            now = self._source.clock_mono_ns() / 1e9 if now_mono is None else now_mono
            quality["instant_rate_hz"] = self._live_arrival_rate(now)
        payload: dict[str, Any] = {
            "platform": self._bundle.platform.value,
            "session_active": self._session_active,
            "preview_enabled": self._preview_enabled,
            "preview_active": self.preview_active,
            "session_success": self._recording_complete,
            "session_id": self._session_id,
            "collection_mode": self._collection_mode,
            "emg_only_auto_resume_on_disconnect": self._emg_only_auto_resume,
            "tail_integrity": self._tail_integrity,
            "tail_integrity_reason": self._tail_integrity_reason,
            "disconnect_count": self._disconnect_count,
            "has_disconnect": self._disconnect_count > 0,
            "disconnect_ended_session": self._disconnect_ended_session,
            "resume_rejected": self._resume_rejected,
            "resume_rejection_reason": self._resume_rejection_reason,
            "reconnecting_for_resume": self._reconnecting_for_resume,
            "clock_probe_count": self._clock_probe_count,
            "recording_duration_sec": self._compute_recording_duration_sec(),
            "source_kind": self._source.source_kind,
            "device_id": self._source.device_id,
            "bluez_adapter": self._bluez_adapter,
            "sample_rate_hz": self._source.sample_rate_hz,
            "is_connected": self._source.is_connected,
            "is_streaming": self._source.is_streaming,
            "quality_metrics": metrics,
            "reorder_quality": reorder_quality,
            "wire_protocol": reorder_quality["wire_protocol"],
            "effective_tick_unit": reorder_quality["effective_tick_unit"],
            "packet_seq_quality": reorder_quality["packet_seq_quality"],
            "slot_value_conflicts": reorder_quality["slot_value_conflicts"],
            "confirmed_missing_slots": reorder_quality["confirmed_missing_slots"],
            "data_accounting": asdict(self.data_accounting),
            "sample_accounting": asdict(self.sample_accounting),
            "session_write_accounting": (
                self._session_write_accounting() if self._session_active else {}
            ),
            "standardized_rows": self.standardized_accounting.enqueued,
            "standardized_accounting": asdict(self.standardized_accounting),
            "resampling_quality": quality,
            "gui_accounting": asdict(self.gui_accounting),
            "filter_epoch_id": self._pipeline.epoch_id,
            "filter_epoch_count": self._pipeline.epoch_id + 1,
            "total_samples_processed": self._pipeline.total_samples_processed,
            "last_process_time_ms": self._pipeline.last_process_time_ms,
            "max_process_time_ms": self._pipeline.max_process_time_ms,
        }
        if full_audit:
            payload["filter_epochs"] = [ep.to_dict() for ep in self._pipeline.epoch_history]
        else:
            payload["quality_metrics"].pop("clock_epochs", None)
            payload["reorder_quality"].pop("clock_epochs", None)
        if isinstance(self._source, BleakEmgSource):
            payload.update(self._ble_status(full_audit=full_audit))
            if full_audit:
                # P4 persists this exact terminal audit in quality.json.
                payload["quality_metrics"]["ble_link_diagnostics"] = payload["ble_link_diagnostics"]
            payload["notification_accounting"] = self._source.notification_accounting()
            if self._acceptance_single_connection and full_audit:
                payload["acceptance_transport_errors"] = self._source.transport.async_errors
        if self._session_errors and full_audit:
            payload["quality_metrics"]["session_errors"] = list(self._session_errors)
        payload.update(extra)
        payload["pending_micro_batch_samples"] = self._micro_batcher.sample_count
        if self._waveform is not None:
            payload["waveform_transport"] = {
                "kind": "shared_memory",
                "version": 3,
                "name": self._waveform.spec.name,
                "capacity_samples": self._waveform.spec.capacity,
                "raw_capacity_samples": self._waveform.spec.effective_raw_capacity,
                "std_capacity_samples": self._waveform.spec.effective_std_capacity,
                "size_bytes": self._waveform.size_bytes,
                "produced_samples": self._waveform.produced_samples,
                "published_samples": self._waveform.published_samples,
                "contention_dropped_samples": self._waveform.contention_dropped_samples,
                "raw_produced_samples": self._waveform.raw_produced_samples,
                "raw_published_samples": self._waveform.raw_published_samples,
                "raw_contention_dropped_samples": self._waveform.raw_contention_dropped_samples,
                "std_produced_samples": self._waveform.std_produced_samples,
                "std_published_samples": self._waveform.std_published_samples,
                "std_contention_dropped_samples": self._waveform.std_contention_dropped_samples,
            }
        return payload

    def _session_stopped_payload(self, **extra: Any) -> dict[str, Any]:
        payload = self.build_telemetry_payload(live_rate=False, **extra)
        # SESSION_STOPPED is built after session_active has already been cleared.
        payload["session_write_accounting"] = self._session_write_accounting()
        if self._sealed_segments:
            # STOP validation and the final stats read can still invalidate the tail.
            self._sealed_segments[-1]["tail_verified"] = self._tail_integrity == "verified"
            payload["raw_slot_segments"] = self._sealed_segments
            payload["quality_metrics"]["raw_slot_segments"] = self._sealed_segments
        return payload

    def emit_status(
        self,
        event_type: StatusEventType,
        *,
        correlation_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> StatusEvent:
        """Emit a StatusEvent to P1 while maintaining strict status_accounting conservation."""
        with self._status_lock:
            self.status_accounting.record_put_success(1)
            snapshot = QueueAccounting(
                queue_name=self.status_accounting.queue_name,
                produced=self.status_accounting.produced,
                enqueued=self.status_accounting.enqueued,
                consumed=self.status_accounting.consumed,
                drop_overflow=self.status_accounting.drop_overflow,
            )
            event = StatusEvent(
                event_type=event_type,
                source_role=self._role,
                pid=self._pid,
                correlation_id=correlation_id,
                accounting=snapshot,
                payload=payload if payload is not None else {},
            )
            try:
                self._status_queue.put_nowait(event)
            except queue.Full:
                self.status_accounting.enqueued -= 1
                self.status_accounting.drop_overflow += 1
            return event

    def _enqueue_recording(
        self, packet: EmgRecordedPacket, *, record_to_storage: bool | None = None,
    ) -> None:
        to_storage = self._session_active if record_to_storage is None else bool(record_to_storage)
        raw = packet.raw_batch
        standard = packet.standardized_batch
        if to_storage:
            accounts = ((self.data_accounting, 1),
                        (self.sample_accounting, raw.sample_count if raw else 0),
                        (self.standardized_accounting, standard.sample_count if standard else 0))
            try:
                if self._emg_data_queue is not None:
                    # Allow a busy storage consumer to catch up without holding the
                    # acquisition loop indefinitely if P4 has stopped responding.
                    self._emg_data_queue.put(packet, timeout=0.05)
                for counter, size in accounts:
                    counter.record_put_success(size)
            except queue.Full:
                self._recording_complete = False
                for counter, size in accounts:
                    counter.record_put_drop(size)

        if standard is not None and self._waveform is not None:
            if self._waveform.publish_std(standard):
                self.gui_accounting.record_put_success(1)
            else:
                self.gui_accounting.record_put_drop(1)

    def _publish_output(
        self,
        raw: EmgBatch | None,
        output: EmgResampledBatch | None,
        *,
        record_to_storage: bool | None = None,
    ) -> None:
        to_storage = self._session_active if record_to_storage is None else bool(record_to_storage)
        if raw is not None and raw.sample_count and self._waveform is not None:
            if self._waveform.publish_raw(raw, sample_rate_hz=self._source.sample_rate_hz):
                self.gui_accounting.record_put_success(1)
            else:
                self.gui_accounting.record_put_drop(1)
        intervals = self._recording.take_raw_quality_intervals()
        slot_gaps = self._recording.take_slot_gap_intervals()
        if output is not None:
            for standard in self._recording.filter(output):
                if to_storage:
                    self._enqueue_recording(
                        EmgRecordedPacket(raw, standard, intervals, slot_gaps),
                        record_to_storage=True,
                    )
                    # A mixed-epoch FIR result can require additional standard-only packets.
                    raw = None
                    intervals = ()
                    slot_gaps = ()
                else:
                    self._preview_output_epoch = standard.clock_epoch_id
                    self._enqueue_recording(
                        EmgRecordedPacket(None, standard), record_to_storage=False,
                    )
        if to_storage and (raw is not None or intervals or slot_gaps):
            self._enqueue_recording(
                EmgRecordedPacket(
                    raw_batch=raw,
                    raw_quality_intervals=intervals,
                    slot_gap_intervals=slot_gaps,
                ),
                record_to_storage=True,
            )

    def _process_raw_batch(
        self, batch: EmgBatch | None, *, record_to_storage: bool | None = None,
    ) -> EmgBatch | None:
        if batch is not None and batch.sample_count:
            self._publish_output(
                batch, self._recording.push(batch), record_to_storage=record_to_storage,
            )
        return batch

    def _finish_recording(
        self, *, record_to_storage: bool = True, mark_end: int | None = None,
    ) -> None:
        self._consume_ordered(self._reorder.flush_all(), record_to_storage=record_to_storage)
        self.flush_pending_samples(record_to_storage=record_to_storage)
        # Snapshot before flush_session seals the still-current segment into history.
        if record_to_storage and self._session_active:
            self._seal_stream_segments(mark_end)
        self._publish_output(
            None, self._recording.flush_session(), record_to_storage=record_to_storage,
        )

    def _consume_ordered(
        self, batches: list[EmgBatch], *, record_to_storage: bool | None = None,
    ) -> EmgBatch | None:
        result = None
        group: list[EmgBatch] = []
        for batch in batches:
            if group and not EmgMicroBatcher._compatible(group[-1], batch):
                result = self._accept_ordered(EmgMicroBatcher.concatenate(group), record_to_storage)
                group = []
            group.append(batch)
        if group:
            result = self._accept_ordered(EmgMicroBatcher.concatenate(group), record_to_storage)
        return result

    def _accept_ordered(self, batch: EmgBatch, record_to_storage: bool | None) -> EmgBatch | None:
        result = None
        for ready in self._micro_batcher.push(
            batch, now=time.monotonic(), sample_rate_hz=self._source.sample_rate_hz,
        ):
            result = self._process_raw_batch(ready, record_to_storage=record_to_storage)
        return result

    def _accept_raw(
        self, batch: EmgBatch, *, record_to_storage: bool | None = None,
    ) -> EmgBatch | None:
        ordered = []
        # Queue reads can combine notifications. Retain each arrival's unique count
        # instead of charging the entire backlog to the last notification's timestamp.
        boundaries = np.flatnonzero(np.diff(batch.t_host_mono_ns) != 0) + 1
        start = 0
        for stop in [*boundaries.tolist(), batch.sample_count]:
            part = replace(
                batch,
                seq_start=batch.seq_start + start,
                **{
                    key: getattr(batch, key)[start:stop]
                    for key in (
                        "t_host_mono_ns",
                        "t_device_s",
                        "raw_uv",
                        "tick_ms",
                        "tick_raw",
                        "t_stream_s",
                    )
                },
                packet_seq=None if batch.packet_seq is None else batch.packet_seq[start:stop],
                slot_nums=None if batch.slot_nums is None else batch.slot_nums[start:stop],
                raw_adc=None if batch.raw_adc is None else batch.raw_adc[start:stop],
                frame_flags=None if batch.frame_flags is None else batch.frame_flags[start:stop],
                anchor_eligible=None,
                _trusted=True,
            )
            result = self._reorder.push(part, int(part.t_host_mono_ns[-1]))
            if result.conflict_intervals:
                self._recording.record_slot_value_conflicts(result.conflict_intervals)
            self._ingress_rate.observe(result.arrival_host_ns / 1e9, result.accepted_unique_count)
            ordered.extend(result.batches)
            start = stop
        return self._consume_ordered(ordered, record_to_storage=record_to_storage)

    def _drain_received_tail(
        self, *, record_to_storage: bool, start_slot: int | None = None,
    ) -> None:
        if not isinstance(self._source, BleakEmgSource):
            return
        # Capture a finite boundary while the radio continues previewing. New
        # notifications after this snapshot belong to the subsequent preview.
        remaining = self._source.notification_accounting()["pending"]
        while remaining > 0:
            before = self._source.notification_accounting()["dequeued"]
            batch = self._source.drain_buffered_batch(max_packets=remaining)
            consumed = self._source.notification_accounting()["dequeued"] - before
            if batch is not None and start_slot is not None:
                batch, _ = slice_batch_by_slot_range(batch, start_slot=start_slot)
            if batch is not None:
                self._accept_raw(batch, record_to_storage=record_to_storage)
            if not consumed:
                break
            remaining -= consumed

    def _pop_due_reorder(self) -> EmgBatch | None:
        now = self._source.clock_mono_ns()
        if (isinstance(self._source, BleakEmgSource)
                and self._source.notification_accounting()["pending"]):
            return None
        return self._consume_ordered(self._reorder.pop_due(now))

    def flush_pending_samples(self, *, record_to_storage: bool | None = None) -> EmgBatch | None:
        return self._process_raw_batch(
            self._micro_batcher.flush(), record_to_storage=record_to_storage,
        )

    def acquire_and_process_once(self, read_timeout_s: float | None = None) -> EmgBatch | None:
        """Read once, flushing a full/due micro-window without blocking commands."""
        if self._session_active and self._reconnecting_for_resume:
            self._step_emg_only_resume()
            return None

        if self._session_active and self._is_ble_session_disconnected():
            self._handle_active_session_ble_disconnect()
            return None

        if not self._is_streaming_active():
            if self._session_active or self._preview_enabled:
                due = self._pop_due_reorder()
                return self.flush_pending_samples() or due
            return None

        self._maybe_send_clock_probe(force=False)

        timeout = self._read_timeout_sec if read_timeout_s is None else float(read_timeout_s)
        if self._micro_batcher.sample_count:
            now = time.monotonic()
            due = self._micro_batcher.flush_due(now)
            if due is not None:
                return self._process_raw_batch(due)
            timeout = min(timeout, self._micro_batcher.remaining(now))
        try:
            raw_batch = self._source.read_batch(timeout_s=timeout)
        except BleCommandRejected as exc:
            self._handle_ble_rejection(exc, operation="recover_stream")
            return None
        if raw_batch is None or raw_batch.sample_count == 0:
            if self._session_active and self._is_ble_session_disconnected():
                self._handle_active_session_ble_disconnect()
                return None
            due = self._pop_due_reorder()
            return self._process_raw_batch(self._micro_batcher.flush_due(time.monotonic())) or due
        accepted = self._accept_raw(raw_batch)
        return self._pop_due_reorder() or accepted

    def _handle_ble_rejection(
        self,
        exc: BleCommandRejected,
        *,
        operation: str,
        correlation_id: str | None = None,
    ) -> None:
        if self._session_active:
            self._report_session_failure(exc, operation=operation, correlation_id=correlation_id)
        else:
            self._report_preview_failure(exc, operation=operation, correlation_id=correlation_id)

    def _report_preview_failure(
        self, exc: Exception, *, operation: str, correlation_id: str | None = None,
    ) -> None:
        """Stop preview cleanly and surface device rejection without polluting session audit."""
        self._preview_enabled = False
        self._micro_batcher.clear()
        detail: dict[str, Any] = {
            "error": f"EMG preview failed ({operation}, {type(exc).__name__}): {exc}",
            "cause_type": type(exc.__cause__).__name__ if exc.__cause__ else None,
            "operation": operation,
            "error_type": type(exc).__name__,
            "traceback": traceback.format_exc(),
            "preview_enabled": False,
            "preview_active": False,
        }
        if isinstance(exc, BleCommandRejected):
            detail["device_response"] = exc.response
        detail["user_message"] = _device_failure_message(
            exc, ble=isinstance(self._source, BleakEmgSource),
        )
        payload = self.build_telemetry_payload(live_rate=False, **detail)
        self._write_error_report(payload)
        self.emit_status(StatusEventType.ERROR, correlation_id=correlation_id, payload=payload)

    def _report_session_failure(
        self, exc: Exception, *, operation: str, correlation_id: str | None = None,
    ) -> None:
        """Publish terminal state immediately and keep the original reply outside aborted ZIPs."""
        if self._session_active:
            self._finish_recording(record_to_storage=True)
        else:
            self._micro_batcher.clear()
        self._recording_complete = False
        self._session_active = False
        if operation != "mark_record_start" or not self._source.is_connected:
            self._preview_enabled = False
        self._reconnecting_for_resume = False
        self._restore_source_auto_reconnect()
        detail: dict[str, Any] = {
            "error": f"Failed to start EMG session ({operation}, {type(exc).__name__}): {exc}",
            "operation": operation, "error_type": type(exc).__name__,
            "traceback": traceback.format_exc(), "session_terminal": True,
        }
        if isinstance(exc, BleCommandRejected):
            detail["device_response"] = exc.response
            detail["user_message"] = (
                "腕带未接受采集请求。本次采集已停止，自动重连已暂停。"
                "请确认腕带已开机，重新连接后再开始采集。"
            )
        payload = self.build_telemetry_payload(live_rate=False, **detail)
        self._write_error_report(payload)
        self._session_errors.append({
            key: payload[key] for key in (
                "error", "operation", "error_type", "device_response", "diagnostic_path",
                "diagnostic_write_error",
            ) if key in payload
        })
        self.emit_status(StatusEventType.ERROR, correlation_id=correlation_id, payload=payload)

    def _write_error_report(self, payload: dict[str, Any]) -> None:
        if isinstance(self._source, BleakEmgSource):
            payload["last_native_connection_events"] = self._source.transport.connection_events
            payload["backend_errors"] = self._source.transport.async_errors
        directory = Path(self._config.data_root_dir) / "diagnostics" / "emg-errors"
        report = directory / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + f"-{self._pid}.json")
        try:
            directory.mkdir(parents=True, exist_ok=True)
            payload["diagnostic_path"] = str(report)
            with report.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        except OSError as write_error:
            payload.pop("diagnostic_path", None)
            payload["diagnostic_write_error"] = str(write_error)

    def _resolve_pipeline_update_config(
        self, payload: dict[str, Any],
    ) -> tuple[AppConfig, EmgPipelineConfig]:
        """Validate the complete command before mutating the source, filter or micro-window."""
        app = self._config
        current = self._pipeline.config
        wrapped = payload.keys() & {"config", "emg_config", "pipeline_config"}
        if wrapped and len(payload) != 1:
            raise ConfigValidationError("Send a single EMG configuration payload")
        if "config" in wrapped:
            if not isinstance(payload["config"], dict):
                raise ConfigValidationError("config must be an application configuration object")
            app = AppConfig.from_dict(payload["config"])
            _validate_device_config(app.emg)
            target = EmgPipelineConfig.from_emg_config(app.emg, effective_rate=True)
        elif "pipeline_config" in wrapped:
            value = payload["pipeline_config"]
            target = (value if isinstance(value, EmgPipelineConfig)
                      else current.with_changes(**value))
        else:
            updates = payload.get("emg_config", payload)
            if isinstance(updates, EmgConfig):
                emg = updates
                overrides = {}
            else:
                # Flat commands historically use filter field names. Acquisition
                # fields share the same checks as their nested configuration forms.
                if not isinstance(updates, dict):
                    raise ConfigValidationError("emg_config must be an EMG configuration object")
                emg_changes, overrides, resampler_changes = {}, {}, {}
                for key, value in updates.items():
                    if key.startswith("resampler."):
                        resampler_changes[key.removeprefix("resampler.")] = value
                    elif key == "target_sample_rate_hz":
                        resampler_changes[key] = value
                    elif key == "resampler" and isinstance(value, dict):
                        resampler_changes.update(value)
                    elif "emg_config" in wrapped or key not in current.__dataclass_fields__:
                        emg_changes[key] = value
                    else:
                        overrides[key] = value
                if resampler_changes:
                    emg_changes["resampler"] = replace(app.emg.resampler, **resampler_changes)
                emg = replace(app.emg, **emg_changes)
            _validate_device_config(emg)
            app = replace(app, emg=emg)
            target = (EmgPipelineConfig.from_emg_config(emg, effective_rate=True)
                      if "emg_config" in wrapped or emg != self._config.emg else current)
            if overrides:
                target = target.with_changes(**overrides)

        if self._session_active:
            assert self._locked_capture_spec is not None
            locked = changed_locked_session_emg_fields(self._locked_capture_spec, app.emg)
            if self._locked_capture_spec.bluez_adapter != app.emg.bluez_adapter:
                locked += ("bluez_adapter",)
            if locked or target.fs != self._recording.resampler.target_sample_rate_hz:
                fields = ", ".join(locked or ("fs",))
                raise _DeviceConfigError(
                    "正在采集。停止后可更改采样设置。",
                    detail=f"核心采集与重采样配置仅允许在实验开始前修改 ({fields})",
                )
        return app, target

    def _normalized_device_id(self, config: EmgConfig) -> str:
        target_id = config.target_device_id or (
            DEFAULT_MOCK_DEVICE_ID if config.source_kind == "mock" else "AA:BB:CC:DD:EE:01"
        )
        return self._bundle.ble.normalize_device_id(target_id)

    def _hardware_matches(self, config: EmgConfig) -> bool:
        return (
            self._bluez_adapter == config.bluez_adapter
            and (
                self._source.source_kind,
                self._source.device_id,
                self._source.sample_rate_hz,
                self._source.configured_tick_unit,
            ) == (
                config.source_kind,
                self._normalized_device_id(config),
                config.sample_rate_hz,
                config.tick_unit,
            )
        )

    def _rebuild_preview_stream(
        self,
        *,
        target_pipeline: EmgPipelineConfig | None = None,
        reset_waveform: bool = False,
        reset_raw_waveform: bool | None = None,
        reset_reorder: bool = True,
    ) -> None:
        capture = replace(self._config.emg, sample_rate_hz=self._source.sample_rate_hz)
        capture.validate()
        self._config.emg = replace(capture)
        target = (
            target_pipeline
            if target_pipeline is not None
            else self._pipeline.config.with_sample_rate(capture.effective_sample_rate_hz)
        )
        self._pipeline = EmgPipeline(
            target, extra_stages=self._pipeline.extra_stages, segmented=True,
        )
        self._pipeline.reset()
        self._recording = EmgRecordingStream(
            capture, self._source.sample_rate_hz, self._pipeline,
        )
        self._preview_output_epoch = None
        if reset_reorder:
            floor = (self._reorder.max_seen_tick if self._reorder_source is self._source
                     and self._reorder.source_epoch_id == self._source.clock_epoch_id
                     and self._reorder.sample_rate_hz == capture.sample_rate_hz
                     and self._reorder.tick_unit == self._source.diagnostics.tick_unit else None)
            self._reset_reorder(capture, floor)
            self._preview_start_mono = self._source.clock_mono_ns() / 1e9
        self._last_live_quality_mono = time.monotonic()
        if reset_waveform and self._waveform is not None:
            reset_raw = reset_waveform if reset_raw_waveform is None else bool(reset_raw_waveform)
            self._waveform.reset(raw=reset_raw, std=True)

    def _start_or_refresh_preview(self, config: EmgConfig) -> None:
        _validate_device_config(config)
        hardware_same = self._hardware_matches(config)
        resampler_changed = config.resampler != self._config.emg.resampler
        reorder_changed = (
            config.rate_window_seconds != self._config.emg.rate_window_seconds
            or config.reorder_window_seconds != self._config.emg.reorder_window_seconds
        )
        if hardware_same and self._source.is_connected and self._source.is_streaming:
            target = EmgPipelineConfig.from_emg_config(config, effective_rate=True)
            self._preview_enabled = True
            if not resampler_changed and not reorder_changed:
                self._config.emg = replace(config)
                if self._pipeline.config != target:
                    self.flush_pending_samples(record_to_storage=False)
                    self._pipeline.update_config(target)
                return
            self._micro_batcher.clear()
            self._config.emg = replace(config)
            self._rebuild_preview_stream(
                target_pipeline=target,
                reset_waveform=True,
                reset_raw_waveform=reorder_changed,
                reset_reorder=reorder_changed,
            )
            return

        self._micro_batcher.clear()

        self._configure_source(config)
        self._connect_source()
        capture = replace(self._config.emg, sample_rate_hz=self._source.sample_rate_hz)
        capture.validate()
        self._config.emg = replace(capture)
        target = EmgPipelineConfig.from_emg_config(capture, effective_rate=True)
        self._rebuild_preview_stream(target_pipeline=target, reset_waveform=True)
        if not self._source.is_streaming:
            self._source.start_stream()
        self._preview_enabled = True
        self._preview_start_mono = self._source.clock_mono_ns() / 1e9
        self._last_live_quality_mono = time.monotonic()

    def _configure_source(self, config: EmgConfig) -> None:
        _validate_device_config(config)
        target = EmgPipelineConfig.from_emg_config(config, effective_rate=True)
        self._set_source(config)
        if self._pipeline.config != target:
            self._pipeline.update_config(target)
        self._config.emg = replace(config)

    def _set_source(self, config: EmgConfig) -> None:
        target_id = self._normalized_device_id(config)
        current = self._source
        controller_changed = self._bluez_adapter != config.bluez_adapter
        if (
            not controller_changed
            and isinstance(current, BleakEmgSource)
            and current.is_connected
            and (current.source_kind, current.device_id) == (config.source_kind, target_id)
            and (current.sample_rate_hz, current.configured_tick_unit)
            != (config.sample_rate_hz, config.tick_unit)
        ):
            # Reconfigure BLE sampling rate / tick unit in place via cmd=5 without GATT teardown.
            current.reconfigure_stream_parameters(
                sample_rate_hz=config.sample_rate_hz, tick_unit=config.tick_unit,
            )
            return
        if controller_changed or (current.source_kind, current.device_id, current.sample_rate_hz,
            current.configured_tick_unit) != (
            config.source_kind, target_id, config.sample_rate_hz, config.tick_unit
        ):
            transport = None
            if config.source_kind == "ble":
                transport = (
                    BleakGattTransport(self._bundle.ble, bluez_adapter=config.bluez_adapter)
                    if controller_changed else self._get_ble_transport()
                )
            candidate = build_emg_source_from_config(
                config,
                ble_adapter=self._bundle.ble,
                realtime_pacing=self._realtime_mock_pacing,
                segments_per_packet=self._segments_per_packet,
                ble_transport=transport,
            )
            if isinstance(candidate, BleakEmgSource) and not controller_changed:
                discovered = self._ble_devices.get(candidate.device_id)
                if discovered is not None:
                    candidate.cache_discovered_device(discovered)
            current.disconnect()
            if controller_changed:
                # Native device descriptors and asyncio clients belong to a controller.
                # Never carry them from an old adapter into the newly selected one.
                if self._ble_transport is not None:
                    self._ble_transport.close()
                self._ble_devices.clear()
                self._ble_transport = transport
                self._bluez_adapter = config.bluez_adapter
            self._source = candidate
            if self._background_mode and isinstance(candidate, BleakEmgSource):
                candidate.enable_background_control()

    def _connect_source(
        self, *, gatt_probe=None, scan_seconds=None, on_scan_event=None, on_device_selected=None,
        continue_after_probe=False,
    ) -> None:
        if self._source.is_connected:
            return
        if self._acceptance_single_connection and gatt_probe is None:
            raise ConnectionError("Acceptance link was lost; another connection is not allowed")
        try:
            if isinstance(self._source, BleakEmgSource):
                target = self._source.device_id
                recovering = bool(
                    self._source.link_diagnostics.unexpected_disconnect_count
                    or self._source.link_diagnostics.reconnect_attempt_count
                )
                if recovering:
                    # The operator may press Start before the next idle retry.
                    # Do not reinsert P2's stale pre-power-cycle native descriptor.
                    self._ble_devices.pop(target, None)
                    self._source.transport.disconnect()
                if target not in self._ble_devices:
                    discovered = (None if recovering or gatt_probe is not None
                                  else self._source.discovered_device)
                    if discovered is None:
                        if gatt_probe is None:
                            discovered = self._source.transport.find_device(
                                target, self._source.ble_config.scan_timeout_ms / 1000.0
                            )
                        else:
                            discovered = next((item for item in self._source.transport.scan_devices(
                                scan_seconds, device_id=target, on_event=on_scan_event,
                            ) if item.device_id == target), None)
                    if discovered is None:
                        if on_device_selected is not None:
                            on_device_selected(None)
                        raise ConnectionError(f"BLE target was not discovered: {target}")
                    self._ble_devices[target] = discovered
                self._source.cache_discovered_device(self._ble_devices[target])
                if on_device_selected is not None:
                    on_device_selected(self._ble_devices[target])
            if gatt_probe is None:
                self._source.connect()
            else:
                self._source.connect(gatt_probe=gatt_probe,
                                     continue_after_probe=continue_after_probe)
        except Exception:
            # Phase 1 can fail after the underlying GATT link is established.
            if gatt_probe is None:
                if isinstance(self._source, BleakEmgSource):
                    self._ble_devices.pop(self._source.device_id, None)
                    self._source.forget_discovered_device()
                self._source.disconnect()
            raise

    def _get_ble_transport(self) -> BleGattTransport:
        if self._ble_transport is None:
            self._ble_transport = BleakGattTransport(
                self._bundle.ble, bluez_adapter=self._bluez_adapter,
            )
        return self._ble_transport

    def _scan_rows(self, devices) -> list[dict[str, Any]]:
        rows = []
        target = self._config.emg.target_device_id
        for device in devices:
            reasons = []
            if device.matched_by_service:
                reasons.append("腕带服务")
            elif filter_and_rank_discovered_devices([device]):
                reasons.append("名称匹配")
            if target and device.device_id.casefold() == target.casefold():
                reasons.append("已选设备")
            rows.append({**device.scan_record(), "match_reasons": reasons,
                         "is_candidate": bool(reasons),
                         "recognition": " / ".join(reasons) or "服务待验证"})
        return sorted(rows, key=lambda r: (not r["is_candidate"],
                                          -(r["rssi"] if r["rssi"] is not None else -999),
                                          r["device_id"]))

    def _start_device_scan(self, cmd: ControlCommand, config: EmgConfig | None) -> None:
        if self._session_active or self._source.is_connected or self._scan_thread is not None:
            raise RuntimeError("Stop collection and disconnect before scanning; one scan at a time")
        if config is not None:
            self._configure_source(config)
        transport = self._get_ble_transport()
        self._scan_stop.clear()
        self._scan_command_id = cmd.command_id
        self._scan_updates = queue.Queue(maxsize=32)
        self._scan_result = None
        self._ble_devices.clear()
        self._scan_summary = {}
        scan_dir = (Path(self._config.data_root_dir) / "diagnostics" / "ble-scans" /
                    (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + f"-{self._pid}"))

        def scan() -> None:
            observed: dict[str, BleDiscoveredDevice] = {}
            last_emit = 0.0
            stats = {"advertisement_count": 0, "invalid_id_count": 0,
                     "scanner_ready": False, "controller": self._bluez_adapter or "system_default",
                     "observed_controllers": [], "report_path": None, "evidence_error": None}
            stream = None
            try:
                scan_dir.mkdir(parents=True)
                stream = (scan_dir / "events.jsonl").open("w", encoding="utf-8")
                stats["report_path"] = str(scan_dir / "report.json")
            except OSError as exc:
                stats["evidence_error"] = str(exc)

            def progress(name, details):
                nonlocal last_emit, stream
                if stream is not None:
                    try:
                        stream.write(json.dumps({"event": name, "host_mono_ns": host_monotonic_ns(),
                                                 **details}, ensure_ascii=False) + "\n")
                    except OSError as exc:
                        stats["evidence_error"] = str(exc)
                        try:
                            stream.close()
                        except OSError:
                            pass
                        stream = None
                if name == "scan_ready":
                    stats["scanner_ready"] = True
                    stats["controller"] = details.get("controller", stats["controller"])
                row = details.get("merged_device", details)
                identity_changed = False
                if name == "scan_advertisement":
                    stats["advertisement_count"] += 1
                    if not details.get("valid_id", True):
                        stats["invalid_id_count"] += 1
                        return
                    try:
                        item = BleDiscoveredDevice(
                            device_id=row["device_id"], name=row.get("name", ""),
                            rssi=row.get("rssi"), service_uuids=tuple(row.get("service_uuids", [])),
                            matched_by_service=row.get("matched_by_service", False),
                        )
                        old = observed.get(item.device_id)
                        identity_changed = (old is None or old.name != item.name
                                            or old.service_uuids != item.service_uuids)
                        observed[item.device_id] = item
                        path = details.get("platform_path", "")
                        if path.startswith("/org/bluez/"):
                            controller = path.split("/")[3]
                            if controller not in stats["observed_controllers"]:
                                stats["observed_controllers"].append(controller)
                    except (ValueError, KeyError):
                        stats["invalid_id_count"] += 1
                        return
                elif name != "scan_ready":
                    return
                now = time.monotonic()
                if name != "scan_ready" and not identity_changed and now - last_emit < .1:
                    return
                last_emit = now
                rows = self._scan_rows(observed.values())
                matched = sum(row["is_candidate"] for row in rows)
                message = ("扫描已就绪：请按需开启腕带广播。" if name == "scan_ready"
                           else f"扫描中：收到 {len(rows)} 台BLE设备，匹配 {matched} 台；"
                           "可选择连接。")
                try:
                    self._scan_updates.put_nowait({
                        **stats, "devices": rows, "message": message,
                        "observed_count": len(rows), "matched_count": matched,
                    })
                except queue.Full:
                    pass  # terminal report is complete; never create an unbounded GUI queue

            devices, error = [], None
            try:
                devices = transport.scan_devices(
                    20.0, on_event=progress, stop_event=self._scan_stop,
                )
            except Exception as exc:
                error = str(exc)
            finally:
                if stream is not None:
                    try:
                        stream.close()
                    except OSError as exc:
                        stats["evidence_error"] = str(exc)
            rows = self._scan_rows(devices if devices else observed.values())
            matched = sum(row["is_candidate"] for row in rows)
            outcome = ("error" if error else "cancelled" if self._scan_stop.is_set() else
                       "no_advertisements" if not stats["advertisement_count"] and not rows else
                       "no_valid_device_ids" if not rows else
                       "no_recognized_wristband" if not matched else "devices_found")
            summary = {**stats, "outcome": outcome, "devices": rows,
                       "observed_count": len(rows), "matched_count": matched,
                       "cancelled": self._scan_stop.is_set(), "error": error}
            if stats["report_path"]:
                try:
                    Path(stats["report_path"]).write_text(
                        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                    )
                except OSError as exc:
                    summary.update(report_path=None, evidence_error=str(exc))
            self._scan_summary = summary
            self._scan_result = (devices, error)

        scan_thread = threading.Thread(target=scan, name="ble-device-scan", daemon=True)
        # The worker loop polls concurrently with the lifecycle thread.
        scan_thread.start()
        self._scan_thread = scan_thread

    def poll_device_scan(self) -> None:
        scan_thread = self._scan_thread
        if scan_thread is None:
            return
        while True:
            try:
                progress = self._scan_updates.get_nowait()
            except queue.Empty:
                break
            self.emit_status(StatusEventType.SCAN_PROGRESS,
                             correlation_id=self._scan_command_id, payload=progress)
        if scan_thread.is_alive():
            return
        scan_thread.join()
        devices, error = self._scan_result
        self._ble_devices = {device.device_id: device for device in devices}
        self.emit_status(
            StatusEventType.ERROR if error else StatusEventType.DEVICES_DISCOVERED,
            correlation_id=self._scan_command_id,
            payload=self.build_telemetry_payload(
                **{k: v for k, v in self._scan_summary.items() if k != "error"},
                **({"error": f"BLE scan failed: {error}"} if error else {}),
            ),
        )
        self._scan_command_id = None
        self._scan_thread = None

    def _handle_device_command(self, cmd: ControlCommand, new_emg: EmgConfig | None) -> None:
        try:
            if self._session_active:
                raise RuntimeError("Stop collection before changing device settings")
            if cmd.command_type == ControlCommandType.DISCOVER_DEVICES:
                self._start_device_scan(cmd, new_emg)
                return
            else:
                if self._scan_thread is not None:
                    raise RuntimeError("Stop scanning before connecting")
                if cmd.payload["connect"]:
                    if "gatt_probe" in cmd.payload:
                        from emg_client.acceptance.gatt_probe import run_p2_probe

                        result = run_p2_probe(self, cmd.payload["gatt_probe"])
                        self.emit_status(
                            StatusEventType.DEVICE_CONFIGURED, correlation_id=cmd.command_id,
                            payload=self.build_telemetry_payload(gatt_probe=result),
                        )
                        return
                    assert new_emg is not None
                    if cmd.payload.get("preview", False):
                        self._start_or_refresh_preview(new_emg)
                    else:
                        self._preview_enabled = False
                        self._micro_batcher.clear()
                        self._configure_source(new_emg)
                        self._connect_source()
                else:
                    self._preview_enabled = False
                    self._micro_batcher.clear()
                    self._source.disconnect()
                    if new_emg is not None:
                        self._configure_source(new_emg)
                    if self._waveform is not None:
                        self._waveform.reset()
                event = StatusEventType.DEVICE_CONFIGURED
                payload = self.build_telemetry_payload()
        except BleCommandRejected as exc:
            self._report_preview_failure(
                exc, operation=cmd.command_type.value, correlation_id=cmd.command_id,
            )
            return
        except Exception as exc:
            self._preview_enabled = False
            self._micro_batcher.clear()
            event = StatusEventType.ERROR
            payload = self.build_telemetry_payload(
                live_rate=False,
                error=f"EMG device operation failed: {exc}",
                cause_type=type(exc.__cause__).__name__ if exc.__cause__ else None,
                operation=cmd.command_type.value, error_type=type(exc).__name__,
                traceback=traceback.format_exc(),
            )
            payload["user_message"] = _device_failure_message(
                exc, ble=isinstance(self._source, BleakEmgSource),
                preview=bool(cmd.payload.get("preview")),
            )
            self._write_error_report(payload)
        self.emit_status(event, correlation_id=cmd.command_id, payload=payload)

    def _reject_config(self, cmd: ControlCommand, exc: Exception) -> None:
        """Report a local validation error without touching the live stream or its buffers."""
        message = (
            exc.user_message if isinstance(exc, _DeviceConfigError)
            else "采集设置无效。请检查采样率和滤波参数。"
        )
        self.emit_status(
            StatusEventType.ERROR,
            correlation_id=cmd.command_id,
            payload={
                "error": str(exc), "operation": cmd.command_type.value,
                "error_type": type(exc).__name__, "preview_active": self.preview_active,
                "user_message": message, "local_validation": True,
            },
        )

    def handle_command(self, cmd: ControlCommand) -> bool:
        """Process a command; the worker keeps GATT lifecycle waits off its command loop."""
        # Reject locally before cancelling background control or clearing a live preview.
        # A plain disconnect must still work when the saved BLE rate needs correction.
        device_config = None
        if cmd.command_type in (
            ControlCommandType.DISCOVER_DEVICES, ControlCommandType.CONFIGURE_DEVICE,
        ):
            try:
                raw = cmd.payload.get("emg_config")
                if raw is not None:
                    device_config = raw if isinstance(raw, EmgConfig) else EmgConfig(**raw)
                elif cmd.payload.get("connect"):
                    device_config = self._config.emg
                if device_config is not None:
                    _validate_device_config(device_config)
            except (ValueError, TypeError) as exc:
                self._reject_config(cmd, exc)
                return True

        if (self._background_mode and threading.current_thread() is not self._lifecycle_thread
                and cmd.command_type not in (ControlCommandType.PING,
                                             ControlCommandType.CANCEL_DISCOVERY)):
            if (cmd.command_type in (ControlCommandType.STOP_SESSION, ControlCommandType.SHUTDOWN)
                    or (cmd.command_type == ControlCommandType.CONFIGURE_DEVICE
                        and not self._session_active)):
                if isinstance(self._source, BleakEmgSource):
                    self._source.cancel_control()
            self._deferred_commands.append(cmd)
            return True
        if cmd.command_type == ControlCommandType.PING:
            self.emit_status(
                StatusEventType.PONG,
                correlation_id=cmd.command_id,
                payload={
                    "echo": cmd.payload,
                    "source_kind": self._source.source_kind,
                    "device_id": self._source.device_id,
                    "is_connected": self._source.is_connected,
                    "is_streaming": self._source.is_streaming,
                    "preview_enabled": self._preview_enabled,
                    "preview_active": self.preview_active,
                },
            )
            return True

        if cmd.command_type == ControlCommandType.CANCEL_DISCOVERY:
            self._scan_stop.set()
            return True

        if cmd.command_type in (
            ControlCommandType.DISCOVER_DEVICES, ControlCommandType.CONFIGURE_DEVICE
        ):
            self._handle_device_command(cmd, device_config)
            return True

        if cmd.command_type == ControlCommandType.START_SESSION:
            if self._session_active:
                self.emit_status(StatusEventType.ERROR, correlation_id=cmd.command_id,
                                 payload={"error": "Stop the active EMG session before starting"})
                return True
            try:
                session_app_cfg = self._config
                if "config" in cmd.payload:
                    if not isinstance(cmd.payload["config"], dict):
                        raise ConfigValidationError("config must be an application configuration")
                    session_app_cfg = AppConfig.from_dict(cmd.payload["config"])
                _validate_device_config(session_app_cfg.emg)
                # Only the workbench requires the same live preview across P4 startup.
                # Explicit headless callers may still start a cold stream.
                if "required_ble_preview_ns" in cmd.payload:
                    required = cmd.payload["required_ble_preview_ns"]
                    status = self._ble_status(preview_only=True)
                    link = status.get("ble_link_diagnostics", {})
                    if not (
                        self.preview_active and self._hardware_matches(session_app_cfg.emg)
                        and link.get("connected") and link.get("phase2_streaming")
                        and status.get("first_packet_received")
                        and link["preview_deadline_ns"] > link["status_mono_ns"]
                        and link["configured_rate_hz"] == session_app_cfg.emg.sample_rate_hz
                        and required and link["stream_started_mono_ns"] == required
                    ):
                        raise _DeviceConfigError("腕带预览已变化，请确认有数据后再开始采集。")
            except (ValueError, TypeError) as exc:
                self._reject_config(cmd, exc)
                return True
            operation = "connect"
            self._session_id = str(cmd.payload.get("session_id", "default"))
            # Snapshot before the START/MARK drain. P4 still needs the monotonic totals.
            self._raw_write_base = replace(self.sample_accounting)
            self._std_write_base = replace(self.standardized_accounting)
            self._session_errors = []
            self._recording_complete = True
            self._tail_integrity = "verified"
            self._tail_integrity_reason = None
            self._active_stream_boot_id = None
            self._active_stream_source_epoch = None
            self._active_stream_id_started = 0
            self._active_stream_start_slot_bound = None
            self._sealed_segments = []
            self._device_stats_start = None
            self._start_mark = None
            self._last_stop_reconciliation = None
            self._disconnect_count = 0
            self._disconnect_ended_session = False
            self._resume_rejected = False
            self._resume_rejection_reason = None
            self._reconnecting_for_resume = False
            self._reconnect_attempt_index = 0
            self._next_resume_attempt_ns = 0
            self._disconnect_start_host_ns = None
            self._disconnect_start_stream_s = 0.0
            self._disconnect_clock_epoch = 0
            self._disconnect_stream_id = 0
            self._disconnect_last_slot = 0
            self._clock_probe_count = 0
            self._last_clock_probe_mono_ns = 0
            self._session_wall_start_mono_ns = None
            self._session_wall_end_mono_ns = None
            try:
                if self._scan_thread is not None:
                    raise RuntimeError("Stop scanning before starting collection")
                raw_mode = str(
                    cmd.payload.get(
                        "mode",
                        cmd.payload.get("collection_mode", session_app_cfg.collection_mode),
                    )
                ).strip().lower()
                participants = SessionParticipants.for_mode(raw_mode)
                self._collection_mode = participants.mode
                req_auto_resume = (
                    bool(cmd.payload["emg_only_auto_resume_on_disconnect"])
                    if "emg_only_auto_resume_on_disconnect" in cmd.payload
                    else bool(session_app_cfg.emg_only_auto_resume_on_disconnect)
                )
                # DEC-026: disconnect auto-resume is strictly restricted to emg_only mode.
                self._emg_only_auto_resume = bool(
                    self._collection_mode == "emg_only" and req_auto_resume
                )
                requested_emg = session_app_cfg.emg
                seamless = (
                    self._preview_enabled
                    and self._source.is_connected
                    and self._source.is_streaming
                    and self._hardware_matches(requested_emg)
                )
                if "required_ble_preview_ns" in cmd.payload and not seamless:
                    raise ConfigValidationError("腕带已断开，请重新连接并确认预览。")
                self._micro_batcher.clear()
                start_probe = None
                if seamless:
                    floor = start_slot = None
                    if isinstance(self._source, BleakEmgSource):
                        operation = "mark_record_start"
                        if self._collection_mode != "emg_only":
                            start_probe = self._read_clock_probe()
                        mark = self._source.send_mark(V5MarkKind.RECORD_START)
                        self._device_stats_start = self._source.get_device_stats(mark.stream_id)
                        self._start_mark = mark
                        start_slot = mark.mark_slot
                    else:
                        boundary = self._source.reset_stream_session_boundary()
                        if boundary.discarded is not None:
                            self._accept_raw(boundary.discarded, record_to_storage=False)
                        if self._reorder.source_epoch_id == boundary.clock_epoch_id:
                            floor = self._reorder.max_seen_tick
                        self._micro_batcher.clear()
                    capture = replace(requested_emg, sample_rate_hz=self._source.sample_rate_hz)
                    capture.validate()
                    self._config.emg = replace(capture)
                    target = (
                        EmgPipelineConfig.from_emg_config(capture, effective_rate=True)
                        if "config" in cmd.payload
                        else self._pipeline.config.with_sample_rate(
                            capture.effective_sample_rate_hz,
                        )
                    )
                    self._pipeline = EmgPipeline(
                        target, extra_stages=self._pipeline.extra_stages, segmented=True,
                    )
                    self._pipeline.reset()
                    self._recording = EmgRecordingStream(
                        capture, self._source.sample_rate_hz, self._pipeline,
                    )
                    self._reset_reorder(capture, floor, start_slot=start_slot)
                    self._locked_capture_spec = capture
                    self._record_started_ble_stream_boundary(start_slot_bound=start_slot)
                    if self._start_mark is not None:
                        self._reorder.begin_mark_record_start(
                            self._start_mark.stream_id, self._start_mark.mark_slot,
                            source_epoch_id=self._source.clock_epoch_id,
                        )
                else:
                    if "config" in cmd.payload:
                        self._configure_source(requested_emg)
                    self._connect_source()
                    capture = replace(self._config.emg, sample_rate_hz=self._source.sample_rate_hz)
                    capture.validate()
                    self._config.emg = replace(capture)
                    target = self._pipeline.config.with_sample_rate(
                        capture.effective_sample_rate_hz,
                    )
                    self._pipeline = EmgPipeline(
                        target, extra_stages=self._pipeline.extra_stages, segmented=True,
                    )
                    self._pipeline.reset()
                    self._recording = EmgRecordingStream(
                        capture, self._source.sample_rate_hz, self._pipeline,
                    )
                    self._reset_reorder(capture)
                    self._locked_capture_spec = capture
                    if self._preview_enabled and self._source.is_streaming:
                        self._source.reset_stream_session_boundary()
                    started_fresh = False
                    if not self._source.is_streaming:
                        operation = "start_stream"
                        self._source.start_stream()
                        started_fresh = True
                    self._record_started_ble_stream_boundary(started_fresh=started_fresh)
                self._session_active = True
                self._session_device_id = self._source.device_id
                self._session_hardware_rate_hz = self._source.sample_rate_hz
                if isinstance(self._source, BleakEmgSource):
                    self._source.begin_recording_metrics()
                    info = self._source.device_info
                    self._session_device_uid_hex = (
                        info.device_uid_hex
                        if info is not None
                        else self._source.link_diagnostics.device_uid_hex
                    )
                    self._save_and_disable_source_auto_reconnect()
                else:
                    self._session_device_uid_hex = None
                self._session_wall_start_mono_ns = self._source.clock_mono_ns()
                self._session_start_mono = self._session_wall_start_mono_ns / 1e9
                self._last_live_quality_mono = time.monotonic()
                if self._waveform is not None:
                    self._waveform.reset()
                if self._start_mark is not None:
                    if start_probe is not None:
                        self._record_clock_probe(start_probe)
                    self._drain_received_tail(
                        record_to_storage=True, start_slot=self._start_mark.mark_slot,
                    )
                else:
                    self._maybe_send_clock_probe(force=True)
                self.emit_status(
                    StatusEventType.SESSION_STARTED,
                    correlation_id=cmd.command_id,
                    payload=self.build_telemetry_payload(seamless_from_preview=seamless),
                )
            except Exception as exc:
                self._report_session_failure(exc, operation=operation,
                                             correlation_id=cmd.command_id)
            return True

        if cmd.command_type == ControlCommandType.STOP_SESSION:
            if self._session_active and self._reconnecting_for_resume:
                if isinstance(self._source, BleakEmgSource):
                    self._source.cancel_control()
                    self._source._streaming = False
                    self._source._stream_start_requested = False
                now_ns = self._source.clock_mono_ns()
                self._emit_disconnect_gap_to_storage(
                    end_host_ns=now_ns, resumed=False, reason_detail="stopped_while_reconnecting"
                )
                self._finish_recording(record_to_storage=True)
                self._reconnecting_for_resume = False
                self._session_active = False
                self._tail_integrity = "unknown"
                self._session_wall_end_mono_ns = now_ns
                self._restore_source_auto_reconnect()
                self.emit_status(
                    StatusEventType.SESSION_STOPPED,
                    correlation_id=cmd.command_id,
                    payload=self._session_stopped_payload(),
                )
                return True

            if not self._session_active and self._disconnect_ended_session:
                self._restore_source_auto_reconnect()
                self.emit_status(
                    StatusEventType.SESSION_STOPPED,
                    correlation_id=cmd.command_id,
                    payload=self._session_stopped_payload(),
                )
                return True

            # When preview is enabled and the link is still alive (not shutting down),
            # seal the session boundary cleanly and immediately return to live preview.
            keep_preview = (
                self._preview_enabled
                and not self._shutting_down
                and self._session_active
                and self._source.is_connected
                and self._source.is_streaming
            )
            if keep_preview:
                self._maybe_send_clock_probe(force=True)
                preview_batches: list[EmgBatch] = []
                stop_meta = None
                if isinstance(self._source, BleakEmgSource):
                    stop_meta = self._drain_mark_tail(preview_batches)
                    end_slot = stop_meta["mark_end_slot"]
                    stop_meta.update(self._device_ledger(end_slot, frozen=False))
                    stop_meta["connected_after_local_stop"] = self._source.is_connected
                self._finish_recording(
                    mark_end=stop_meta["mark_end_slot"] if stop_meta else None,
                )
                self._session_wall_end_mono_ns = self._source.clock_mono_ns()
                self._session_active = False
                self._restore_source_auto_reconnect()
                payload = self._session_stopped_payload()
                if stop_meta is not None:
                    payload["quality_metrics"]["stop_command"] = stop_meta
                self.emit_status(
                    StatusEventType.SESSION_STOPPED,
                    correlation_id=cmd.command_id,
                    payload=payload,
                )
                self._rebuild_preview_stream(reset_waveform=False)
                for batch in preview_batches:
                    self._accept_raw(batch, record_to_storage=False)
                return True

            # Standard stop path (low-level callers without preview, or SHUTDOWN):
            # send V5 STOP_STREAM while keeping the Phase 1 link alive, drain & flush received
            # tail packets first, then reconcile exclusive upper bound [start, end_slot).
            stop_errors: list[dict[str, str]] = []
            stop_resp: Any = None
            stop_ctx: V5StopStreamContext | None = None
            was_session_active = self._session_active
            if was_session_active:
                self._maybe_send_clock_probe(force=True)
            try:
                if self._source.is_streaming:
                    stop_resp = self._source.stop_stream()
                    if isinstance(self._source, BleakEmgSource):
                        stop_ctx = self._source.last_stop_context
            except Exception as exc:
                if isinstance(self._source, BleakEmgSource):
                    stop_ctx = self._source.last_stop_context
                error = {"error": f"Error stopping EMG stream ({type(exc).__name__}): {exc}",
                         "operation": "stop_stream", "error_type": type(exc).__name__}
                stop_errors.append(error)
                self.emit_status(
                    StatusEventType.ERROR, correlation_id=cmd.command_id,
                    payload={**error, "traceback": traceback.format_exc()},
                )
            record_stop_tail = self._session_active or not self._preview_enabled
            try:
                self._drain_received_tail(record_to_storage=record_stop_tail)
            except Exception as exc:
                self._recording_complete = False
                error = {"error": f"Error draining EMG tail ({type(exc).__name__}): {exc}",
                         "operation": "drain_buffered_stream", "error_type": type(exc).__name__}
                stop_errors.append(error)
                self.emit_status(
                    StatusEventType.ERROR, correlation_id=cmd.command_id,
                    payload={**error, "traceback": traceback.format_exc()},
                )
            if record_stop_tail:
                self._finish_recording(record_to_storage=True)
            else:
                self._micro_batcher.clear()
            stop_reconciliation: dict[str, Any] | None = None
            if was_session_active and isinstance(self._source, BleakEmgSource):
                stop_reconciliation = self._reconcile_stop_stream_tail(
                    stop_resp=stop_resp,
                    stop_ctx=stop_ctx,
                    stop_errors=stop_errors,
                    record_to_storage=record_stop_tail,
                )
                stop_ledger = self._device_ledger(stop_reconciliation["end_slot"], frozen=True)
                if self._start_mark is not None and not self._disconnect_count:
                    stop_ledger["mark_start_slot"] = self._start_mark.mark_slot
                self._last_stop_reconciliation = stop_reconciliation
            if was_session_active:
                self._session_wall_end_mono_ns = self._source.clock_mono_ns()
            self._session_active = False
            self._restore_source_auto_reconnect()
            payload = self._session_stopped_payload()
            if isinstance(self._source, BleakEmgSource):
                stop_cmd_meta: dict[str, Any] = {
                    "ack_required": False,
                    "response_status": (
                        stop_ctx.response_status
                        if stop_ctx is not None
                        else self._source.link_diagnostics.stop_response_status
                    ),
                    "connected_after_local_stop": self._source.is_connected,
                }
                if stop_reconciliation is not None:
                    stop_cmd_meta.update(stop_ledger)
                    stop_cmd_meta.update(
                        stream_id=stop_reconciliation["stream_id"],
                        requested_stream_id=stop_reconciliation["requested_stream_id"],
                        boot_id=stop_reconciliation["boot_id"],
                        source_epoch_id=stop_reconciliation["source_epoch_id"],
                        end_slot=stop_reconciliation["end_slot"],
                        drained_flag=stop_reconciliation["drained_flag"],
                        observed_next_expected_slot=stop_reconciliation[
                            "observed_next_expected_slot"
                        ],
                        final_next_expected_slot=stop_reconciliation["final_next_expected_slot"],
                        tail_reconciliation=stop_reconciliation["status"],
                        tail_reconciliation_reason=stop_reconciliation["reason"],
                        tail_missing_slots=stop_reconciliation["tail_missing_slots"],
                        tail_missing_range=stop_reconciliation["tail_missing_range"],
                    )
                payload["quality_metrics"]["stop_command"] = stop_cmd_meta
            if stop_errors:
                # The final snapshot is persisted in quality.json by the normal P4 path.
                # SESSION_STOPPED marks producer completion, not a successful device ACK.
                payload["quality_metrics"]["stop_errors"] = stop_errors
            self.emit_status(
                StatusEventType.SESSION_STOPPED,
                correlation_id=cmd.command_id,
                payload=payload,
            )
            return True

        if cmd.command_type == ControlCommandType.UPDATE_CONFIG:
            try:
                app, target_cfg = self._resolve_pipeline_update_config(cmd.payload)
            except (ValueError, TypeError, RuntimeError, OSError) as exc:
                self._reject_config(cmd, exc)
                return True
            try:
                if (
                    not self._session_active
                    and self._preview_enabled
                    and app.emg != self._config.emg
                ):
                    hardware_changed = not self._hardware_matches(app.emg)
                    resampler_changed = app.emg.resampler != self._config.emg.resampler
                    reorder_changed = (
                        app.emg.rate_window_seconds != self._config.emg.rate_window_seconds
                        or app.emg.reorder_window_seconds != self._config.emg.reorder_window_seconds
                    )
                    if hardware_changed:
                        self._micro_batcher.clear()
                        self._set_source(app.emg)
                        self._connect_source()
                        self._config = app
                        self._rebuild_preview_stream(
                            target_pipeline=target_cfg,
                            reset_waveform=True,
                            reset_raw_waveform=True,
                            reset_reorder=True,
                        )
                        if not self._source.is_streaming:
                            self._source.start_stream()
                        self._preview_start_mono = self._source.clock_mono_ns() / 1e9
                        self._last_live_quality_mono = time.monotonic()
                        epoch_event: FilterEpochEvent = self._pipeline.epoch_history[-1]
                    elif reorder_changed or resampler_changed:
                        self._micro_batcher.clear()
                        self._config = app
                        self._rebuild_preview_stream(
                            target_pipeline=target_cfg,
                            reset_waveform=True,
                            reset_raw_waveform=reorder_changed,
                            reset_reorder=reorder_changed,
                        )
                        epoch_event = self._pipeline.epoch_history[-1]
                    else:
                        self.flush_pending_samples()
                        epoch_event = self._pipeline.update_config(target_cfg)
                        self._config = app
                else:
                    if not self._session_active and app.emg != self._config.emg:
                        self._set_source(app.emg)
                    self.flush_pending_samples()
                    epoch_event = self._pipeline.update_config(target_cfg)
                    self._config = app
                self.emit_status(
                    StatusEventType.CONFIG_UPDATED,
                    correlation_id=cmd.command_id,
                    payload=self.build_telemetry_payload(
                        latest_epoch=epoch_event.to_dict(),
                    ),
                )
            except BleCommandRejected as exc:
                self._report_preview_failure(
                    exc, operation="update_config", correlation_id=cmd.command_id,
                )
            except (ConfigValidationError, ValueError, TypeError, RuntimeError, OSError) as exc:
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=cmd.command_id,
                    payload={
                        "error": str(exc), "error_type": type(exc).__name__,
                        "operation": cmd.command_type.value,
                        "user_message": _device_failure_message(
                            exc, ble=isinstance(self._source, BleakEmgSource),
                        ),
                    },
                )
            return True

        if cmd.command_type == ControlCommandType.SHUTDOWN:
            self._shutting_down = True
            self._preview_enabled = False
            if self._session_active:
                self.handle_command(ControlCommand(
                    command_type=ControlCommandType.STOP_SESSION,
                    target_role=self._role, command_id=cmd.command_id,
                ))
            self._micro_batcher.clear()
            self._scan_stop.set()
            if self._scan_thread is not None:
                self._scan_thread.join(timeout=5.0)
            try:
                self._source.disconnect()
            except Exception:
                pass
            finally:
                if self._ble_transport is not None:
                    self._ble_transport.close()
            self._session_active = False
            self.emit_status(
                StatusEventType.SHUTTING_DOWN,
                correlation_id=cmd.command_id,
                payload=self.build_telemetry_payload(live_rate=False),
            )
            if self._waveform is not None:
                self._waveform.close()
            return False

        return True

    def process_pending_commands(self, wait_timeout_s: float = 0.0) -> bool:
        """Drain and handle pending control commands. Returns False if SHUTDOWN received."""
        first = True
        while True:
            if self._background_mode and len(self._deferred_commands) >= 256:
                if self._lifecycle_thread is not None and wait_timeout_s > 0:
                    self._lifecycle_thread.join(timeout=wait_timeout_s)
                break
            try:
                if first and wait_timeout_s > 0.0:
                    cmd = self._cmd_queue.get(timeout=wait_timeout_s)
                else:
                    cmd = self._cmd_queue.get_nowait()
                first = False
            except queue.Empty:
                break

            if isinstance(cmd, ControlCommand):
                keep_running = self.handle_command(cmd)
                if not keep_running:
                    return False
        return True

    def maybe_emit_heartbeat(self, now_mono: float | None = None) -> bool:
        """Publish live quality every 100 ms while preserving the full heartbeat cadence."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        if (now - self._last_heartbeat_mono) >= self._heartbeat_interval_sec:
            self.emit_status(
                StatusEventType.HEARTBEAT,
                payload=self.build_telemetry_payload(
                    full_audit=False, now_mono=(now_mono if now_mono is not None
                                              else self._source.clock_mono_ns() / 1e9)),
            )
            self._last_heartbeat_mono = now
            self._last_live_quality_mono = now
            return True
        if (
            self._waveform is not None
            and (self._session_active or self.preview_active)
            and now - self._last_live_quality_mono >= _LIVE_QUALITY_INTERVAL_S
        ):
            self.emit_status(
                StatusEventType.EMG_QUALITY,
                payload={
                    "session_id": self._session_id if self._session_active else None,
                    "session_active": self._session_active,
                    "preview_active": self.preview_active,
                    "source_kind": self._source.source_kind,
                    **self._ble_status(preview_only=True),
                    "reorder_quality": self._reorder.diagnostics_snapshot(full_audit=False),
                    "session_write_accounting": (
                        self._session_write_accounting() if self._session_active else {}
                    ),
                    "resampling_quality": self._recording.live_quality_snapshot(
                        self._live_arrival_rate(now if now_mono is not None
                                                else self._source.clock_mono_ns() / 1e9),
                    ),
                },
            )
            self._last_live_quality_mono = now
            return True
        return False

    def maintain_idle_connection(self) -> None:
        """Keep the selected BLE link alive while no collection session is active."""
        if (not self._session_active and self._scan_thread is None
                and isinstance(self._source, BleakEmgSource)):
            try:
                self._source.maintain_connection()
            except BleCommandRejected as exc:
                self._handle_ble_rejection(exc, operation="recover_connection")

    def _poll_lifecycle(self) -> bool:
        thread = self._lifecycle_thread
        if thread is not None:
            if thread.is_alive():
                return True
            thread.join()
            self._lifecycle_thread = None
            if not self._lifecycle_result:
                return False
        if self._deferred_commands:
            cmd = self._deferred_commands.popleft()

            def run() -> None:
                try:
                    if isinstance(self._source, BleakEmgSource):
                        try:
                            self._source.settle_control()
                        except BleCommandRejected as exc:
                            self._handle_ble_rejection(exc, operation="recover_stream")
                    self._lifecycle_result = self.handle_command(cmd)
                except Exception as exc:
                    if self._session_active or cmd.command_type == ControlCommandType.START_SESSION:
                        self._report_session_failure(
                            exc, operation=cmd.command_type.value, correlation_id=cmd.command_id,
                        )
                    else:
                        self._report_preview_failure(
                            exc, operation=cmd.command_type.value, correlation_id=cmd.command_id,
                        )
                    self._lifecycle_result = cmd.command_type != ControlCommandType.SHUTDOWN

            self._lifecycle_thread = threading.Thread(target=run, name="p2-device-control")
            self._lifecycle_thread.start()
        return True

    def run_forever(self) -> None:
        """Execute the main P2 EMG worker event loop until SHUTDOWN command."""
        logger = configure_process_logging(process_role=self._role.value)
        self._background_mode = True
        if isinstance(self._source, BleakEmgSource):
            self._source.enable_background_control()
        with self._bundle.timer:
            logger.info(
                "P2 EMG worker started on platform=%s source_kind=%s sample_rate_hz=%d",
                self._bundle.platform.value,
                self._source.source_kind,
                self._source.sample_rate_hz,
            )
            self.emit_status(
                StatusEventType.READY,
                payload=self.build_telemetry_payload(),
            )
            self._last_heartbeat_mono = time.monotonic()

            while True:
                if not self._poll_lifecycle():
                    break
                self.poll_device_scan()
                if self._lifecycle_thread is not None or self._deferred_commands:
                    self.process_pending_commands(wait_timeout_s=self._idle_cmd_timeout_sec)
                    continue
                if isinstance(self._source, BleakEmgSource):
                    try:
                        self._source.poll_control()
                    except BleCommandRejected as exc:
                        self._handle_ble_rejection(exc, operation="recover_stream")
                self.maybe_emit_heartbeat()

                if self._is_streaming_active():
                    if not self.process_pending_commands(wait_timeout_s=0.0):
                        logger.info("P2 EMG worker shutting down cleanly from streaming state")
                        break
                    if not self._deferred_commands and self._is_streaming_active():
                        self.acquire_and_process_once(read_timeout_s=self._read_timeout_sec)
                        if self._reconnecting_for_resume:
                            time.sleep(0.005)
                else:
                    if self._session_active:
                        self.flush_pending_samples()
                    else:
                        self._micro_batcher.clear()
                    if not self.process_pending_commands(
                        wait_timeout_s=self._idle_cmd_timeout_sec
                    ):
                        logger.info("P2 EMG worker shutting down cleanly from idle state")
                        break
                    if not self._deferred_commands:
                        self.maintain_idle_connection()


def run_p2_emg_worker(
    cmd_queue: Any,
    status_queue: Any,
    config_dict: dict[str, Any],
    heartbeat_interval_sec: float = 0.5,
    emg_data_queue: Any | None = None,
    emg_waveform_spec: EmgWaveformShmSpec | None = None,
) -> None:
    """Top-level picklable entrypoint for the spawned P2-EMG worker process."""
    config = AppConfig.from_dict(config_dict)
    runtime = P2EmgRuntime(
        config=config,
        cmd_queue=cmd_queue,
        status_queue=status_queue,
        emg_data_queue=emg_data_queue,
        emg_waveform_spec=emg_waveform_spec,
        micro_batch_seconds=0.02,
        heartbeat_interval_sec=heartbeat_interval_sec,
    )
    try:
        runtime.run_forever()
    finally:
        if runtime._waveform is not None:
            runtime._waveform.close()


__all__ = [
    "BleConstants",
    "P2EmgRuntime",
    "build_emg_source_from_config",
    "run_p2_emg_worker",
]
