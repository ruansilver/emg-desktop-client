"""Pure V5 (0x05) BleakEmgSource with FAD0 capability verification, serialized idempotent
FAD1/FAD2 control plane (QUERY_TXN), minimal-callback FAD3 ingress metering, and
pure-V5 SimulatedBleGattTransport.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import re
import struct
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from enum import StrEnum
from typing import Any

from emg_client.emg.contracts import (
    V5_DEFAULT_FH_BY_RATE,
    BleConstants,
    BleDeviceConfig,
    EmgBatch,
    EmgSourceKind,
    EmgStreamDiagnostics,
    V5CapFlags,
    V5ClockProbeResponse,
    V5ClockProbeSample,
    V5DeviceInfo,
    V5DeviceStatsSnapshot,
    V5ErrCode,
    V5ErrorResponse,
    V5Fad0Capabilities,
    V5GetStatsPageResponse,
    V5HwState,
    V5InfoPageResponse,
    V5MarkKind,
    V5MarkResponse,
    V5Opcode,
    V5SetConfigResponse,
    V5StartStreamResponse,
    V5StatsPage0,
    V5StatsPage1,
    V5StatsPage2,
    V5StopStreamResponse,
    rate_hz_to_v5_code,
    v5_code_to_rate_hz,
    validate_sample_rate_hz,
)
from emg_client.emg.parser import (
    EmgPacketParser,
    V5ControlResponse,
    decode_ctrl_req,
    decode_fad0,
    decode_fad2_response,
    decode_fad3_deltas,
    encode_clock_probe_req,
    encode_clock_probe_resp,
    encode_error_resp,
    encode_fad0,
    encode_fad3_v5_packet,
    encode_get_info_page_req,
    encode_get_stats_req,
    encode_get_stats_resp,
    encode_info_page_resp,
    encode_mark_req,
    encode_mark_resp,
    encode_query_txn_req,
    encode_set_config_req,
    encode_set_config_resp,
    encode_start_stream_req,
    encode_start_stream_resp,
    encode_stop_stream_req,
    encode_stop_stream_resp,
    pack_stats_page0,
    pack_stats_page1,
    pack_stats_page2,
    parse_v5_info_pages,
    unpack_stats_page0,
    unpack_stats_page1,
    unpack_stats_page2,
    v5_crc16_ccitt,
    v5_fad3_calc_n_max,
    v5_next_stream_id,
    validate_fad3_header_fast,
)
from emg_client.emg.reorder import LatencyDistribution
from emg_client.emg.source import EmgDeviceSource, StreamSessionBoundary
from emg_client.platform_adapters.base import (
    BleAdapter,
    HostPlatform,
    is_valid_ble_device_id,
    normalize_ble_device_id,
)
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.platform_adapters.registry import get_platform_bundle

logger = logging.getLogger(__name__)


class NonV5FirmwareError(RuntimeError):
    """Raised when a connected device lacks 0xFAD0 or does not speak V5 (0x05)."""


class V5HardwareFaultError(RuntimeError):
    """Raised when FAD0 reports hw_state >= 0x80 (hardware fault; streaming forbidden)."""

    def __init__(self, hw_state: int, message: str | None = None) -> None:
        self.hw_state = int(hw_state)
        self.fault_code = self.hw_state - int(V5HwState.FAULT_BASE)
        super().__init__(
            message
            or (
                f"腕带硬件故障 (hw_state=0x{self.hw_state:02X}, "
                f"code={self.fault_code})，禁止启动采集"
            )
        )


class BleCommandRejected(RuntimeError):
    """A matching V5 FAD2 error response (0xFF) explicitly rejected a control command."""

    def __init__(self, error_response: V5ErrorResponse) -> None:
        self.error_response = error_response
        self.err_code = error_response.err_code
        self.response: dict[str, Any] = {
            "txn_id": error_response.txn_id,
            "orig_opcode": error_response.orig_opcode,
            "err_code": int(error_response.err_code),
            "err_name": error_response.err_code.name,
            "detail_u16": error_response.detail_u16,
            "error": f"{error_response.err_code.name} (detail=0x{error_response.detail_u16:04X})",
        }
        super().__init__(
            f"V5 FAD2 rejected opcode=0x{error_response.orig_opcode:02X} "
            f"txn={error_response.txn_id}: {error_response.err_code.name} "
            f"(0x{int(error_response.err_code):02X}, detail=0x{error_response.detail_u16:04X})"
        )


class BleConnectionPhase(StrEnum):
    """Lifecycle phases for the V5 wristband BLE GATT connection."""

    IDLE = "idle"
    SCANNING = "scanning"
    CONNECTING = "connecting"
    CONNECTED_PHASE1 = "connected_phase1"
    STARTING_PHASE2 = "starting_phase2"
    STREAMING = "streaming"
    RECONNECTING = "reconnecting"
    DISCONNECTING = "disconnecting"


@dataclass(frozen=True, slots=True)
class BleDiscoveredDevice:
    """Platform-neutral BLE scan result compatible with MAC and macOS CoreBluetooth UUID."""

    device_id: str
    name: str
    rssi: int | None = None
    service_uuids: tuple[str, ...] = ()
    matched_by_service: bool = False
    raw_device: Any = None

    def __post_init__(self) -> None:
        normalized_id = normalize_ble_device_id(self.device_id)
        normalized_uuids = tuple(
            str(u).strip().lower() for u in self.service_uuids if str(u).strip()
        )
        has_target_svc = BleConstants.SERVICE_UUID_PRIMARY in normalized_uuids
        object.__setattr__(self, "device_id", normalized_id)
        object.__setattr__(self, "service_uuids", normalized_uuids)
        object.__setattr__(
            self,
            "matched_by_service",
            bool(self.matched_by_service or has_target_svc),
        )

    def scan_record(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "rssi": self.rssi,
            "service_uuids": list(self.service_uuids),
            "matched_by_service": self.matched_by_service,
        }


@dataclass(slots=True)
class BleLinkDiagnostics:
    """Mutable diagnostics for pure V5 BLE discovery, control plane, ingress, and reconnects."""

    phase: BleConnectionPhase = BleConnectionPhase.IDLE
    connected: bool = False
    phase1_ready: bool = False
    phase2_streaming: bool = False
    backend_name: str = "unknown"
    active_service_uuid: str | None = None
    requested_services: tuple[str, ...] = ()
    negotiated_mtu: int | None = None
    mtu_observation: str = "not_observed"
    mtu_error: str | None = None
    battery_level: int | None = None
    fad0_proto_ver: int | None = None
    fad0_proto_minor: int | None = None
    fad0_hw_state: int | None = None
    fad0_boot_id: int | None = None
    fad0_ring_capacity: int | None = None
    fad0_default_max_pkt_n: int | None = None
    device_uid_hex: str | None = None
    fw_version: str | None = None
    active_cfg_ver: int = 0
    active_stream_id: int = 0
    effective_n_max: int = 0
    conn_gen: int = 0
    fad2_subscribed: bool = False
    fad3_subscribed: bool = False
    set_config_sent_count: int = 0
    start_stream_sent_count: int = 0
    stop_stream_sent_count: int = 0
    mark_sent_count: int = 0
    clock_probe_sent_count: int = 0
    get_stats_sent_count: int = 0
    query_txn_sent_count: int = 0
    query_txn_recovered_count: int = 0
    last_configured_rate_hz: int | None = None
    fad2_responses: list[str] = field(default_factory=list)
    fad3_notification_count: int = 0
    max_notification_bytes: int = 0
    ingress_packets: int = 0
    ingress_samples_nominal: int = 0
    ingress_bytes: int = 0
    ingress_bad_header_count: int = 0
    early_packet_buffered_count: int = 0
    early_packet_accepted_count: int = 0
    early_packet_discarded_count: int = 0
    early_packet_overflow_count: int = 0
    wrong_stream_dropped_count: int = 0
    notification_enqueued_count: int = 0
    notification_dequeued_count: int = 0
    notification_overflow_count: int = 0
    notification_discarded_count: int = 0
    notification_inactive_count: int = 0
    command_ack_count: int = 0
    command_ack_timeout_count: int = 0
    command_rejected_count: int = 0
    stop_ack_count: int = 0
    stop_ack_timeout_count: int = 0
    stop_rejected_count: int = 0
    stop_response_status: str = "not_requested"
    last_stop_stream_id: int | None = None
    last_stop_end_slot: int | None = None
    last_stop_drained_flag: int | None = None
    watchdog_trigger_count: int = 0
    unexpected_disconnect_count: int = 0
    reconnect_attempt_count: int = 0
    reconnect_success_count: int = 0
    reconnect_failure_count: int = 0
    reconnect_backoff_delays_ms: list[int] = field(default_factory=list)
    last_reconnect_delay_ms: int = 0
    last_error: str | None = None

    def to_dict(self, *, full_audit: bool = True) -> dict[str, Any]:
        if full_audit:
            payload = asdict(self)
        else:
            histories = {"fad2_responses", "reconnect_backoff_delays_ms"}
            payload = {
                f.name: getattr(self, f.name) for f in fields(self) if f.name not in histories
            }
            payload = {k: v[:1024] if isinstance(v, str) else v for k, v in payload.items()}
            for name in histories:
                values = getattr(self, name)
                payload[name + "_count"] = len(values)
                payload[name + "_recent"] = [
                    v[:256] if isinstance(v, str) else v for v in values[-4:]
                ]
        payload["phase"] = self.phase.value
        return payload


@dataclass(frozen=True, slots=True)
class V5StreamIdentity:
    """Immutable identity for one started V5 physical stream."""

    device_id: str
    device_uid_hex: str | None
    boot_id: int | None
    stream_id: int
    conn_gen: int
    source_epoch_id: int
    start_t_us: int


@dataclass(frozen=True, slots=True)
class V5StopStreamContext:
    """Snapshot of the stopped V5 stream identity, ACK payload, and stop status."""

    device_id: str
    device_uid_hex: str | None
    boot_id: int | None
    conn_gen: int
    source_epoch_id: int | None
    requested_stream_id: int
    response: V5StopStreamResponse | None
    response_status: str
    was_connected: bool
    disconnected_during_stop: bool
    started_identity: V5StreamIdentity | None = None


def calculate_reconnect_backoff_ms(
    attempt: int,
    *,
    base_ms: int = 2_000,
    max_ms: int = 30_000,
) -> int:
    """Compute exponential backoff delay (2s -> 4s -> 8s -> 16s -> 30s cap)."""
    if attempt < 1:
        raise ValueError(f"attempt must be >= 1, got {attempt}")
    if base_ms <= 0:
        raise ValueError(f"base_ms must be > 0, got {base_ms}")
    if max_ms < base_ms:
        raise ValueError(f"max_ms ({max_ms}) must be >= base_ms ({base_ms})")
    exponent = min(attempt - 1, 16)
    return min(int(max_ms), int(base_ms) * (1 << exponent))


def filter_and_rank_discovered_devices(
    candidates: Sequence[BleDiscoveredDevice],
    *,
    target_device_name: str = "wristband2",
    ble_adapter: BleAdapter | None = None,
) -> list[BleDiscoveredDevice]:
    """Filter and prioritize BLE scan results by 0xFADE service UUID > device_name."""
    name_needle = target_device_name.strip().lower()
    deduped: dict[str, BleDiscoveredDevice] = {}

    for item in candidates:
        norm_id = (
            ble_adapter.normalize_device_id(item.device_id)
            if ble_adapter is not None
            else normalize_ble_device_id(item.device_id)
        )
        uuids = tuple(u.lower() for u in item.service_uuids)
        has_primary = BleConstants.SERVICE_UUID_PRIMARY in uuids
        matches_service = has_primary or item.matched_by_service
        matches_name = bool(name_needle and name_needle in (item.name or "").lower())
        if not (matches_service or matches_name):
            continue

        normalized_item = BleDiscoveredDevice(
            device_id=norm_id,
            name=item.name or target_device_name,
            rssi=item.rssi,
            service_uuids=uuids,
            matched_by_service=matches_service,
            raw_device=item.raw_device,
        )
        existing = deduped.get(norm_id)
        if existing is None:
            deduped[norm_id] = normalized_item
        else:
            merged_uuids = tuple(
                dict.fromkeys((*existing.service_uuids, *normalized_item.service_uuids))
            )
            best_rssi = (
                normalized_item.rssi
                if existing.rssi is None
                else (
                    existing.rssi
                    if normalized_item.rssi is None
                    else max(existing.rssi, normalized_item.rssi)
                )
            )
            deduped[norm_id] = BleDiscoveredDevice(
                device_id=norm_id,
                name=normalized_item.name or existing.name,
                rssi=best_rssi,
                service_uuids=merged_uuids,
                matched_by_service=(
                    existing.matched_by_service or normalized_item.matched_by_service
                ),
                raw_device=normalized_item.raw_device or existing.raw_device,
            )

    def _sort_key(dev: BleDiscoveredDevice) -> tuple[int, int, str]:
        if BleConstants.SERVICE_UUID_PRIMARY in dev.service_uuids:
            priority = 0
        elif dev.matched_by_service:
            priority = 1
        else:
            priority = 2
        rssi_score = -(dev.rssi if dev.rssi is not None else -999)
        return (priority, rssi_score, dev.device_id)

    return sorted(deduped.values(), key=_sort_key)


class BleGattTransport(ABC):
    """Injectable pure-V5 GATT client transport interface for BleakEmgSource."""

    diagnostic_callback: Callable[[str, dict[str, Any]], None] | None = None

    def _diagnostic_event(self, name: str, **details: Any) -> None:
        if self.diagnostic_callback is not None:
            self.diagnostic_callback(name, details)

    def read_gatt_probe(self, timeout_s: float = 3.0) -> dict[str, Any] | None:
        return None

    @abstractmethod
    def discover(self, timeout_s: float) -> list[BleDiscoveredDevice]:
        """Scan for nearby BLE devices and return raw discovered descriptors."""

    def find_device(self, device_id: str, timeout_s: float) -> BleDiscoveredDevice | None:
        target = normalize_ble_device_id(device_id)
        return next((d for d in self.discover(timeout_s) if d.device_id == target), None)

    def scan_devices(
        self,
        timeout_s: float,
        *,
        device_id: str | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[BleDiscoveredDevice]:
        emit = on_event or (lambda name, details: None)
        emit("scan_requested", {"timeout_s": timeout_s, "device_id": device_id})
        devices: list[BleDiscoveredDevice] = []
        try:
            emit("scan_ready", {"backend": "injected", "scanning_mode": "simulated"})
            if device_id:
                found = self.find_device(device_id, timeout_s)
                devices = [found] if found is not None else []
            else:
                devices = self.discover(timeout_s)
            for item in devices:
                emit("scan_advertisement", item.scan_record())
            return devices
        finally:
            emit(
                "scan_finished",
                {
                    "raw_devices": [d.scan_record() for d in devices],
                    "advertisement_count": len(devices),
                    "invalid_id_count": 0,
                },
            )

    def cancel_pending(self) -> None:
        return None

    def close(self) -> None:
        self.disconnect()

    @property
    def mtu_details(self) -> dict[str, Any]:
        return {"observation": "transport_reported", "error": None}

    @property
    def async_errors(self) -> list[str]:
        return []

    @property
    def connection_events(self) -> list[dict[str, Any]]:
        return []

    @abstractmethod
    def connect(
        self,
        device_id: str,
        *,
        raw_device: Any = None,
        timeout_s: float = 15.0,
        services: Sequence[str] = (),
        disconnect_cb: Callable[[], None] | None = None,
    ) -> tuple[str, int | None]:
        """Connect, validate 0xFADE + 0xFAD0 presence, and return (service_uuid, mtu)."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the underlying BLE GATT connection."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the GATT transport is currently connected."""

    @abstractmethod
    def read_fad0(self) -> bytes:
        """Read 20-byte 0xFAD0 capability summary; raise NonV5FirmwareError if absent."""

    @abstractmethod
    def subscribe_fad2(self, callback: Callable[[bytes], None]) -> None:
        """Enable notifications on CHAR_RESP_NOTIFY (0xFAD2)."""

    @abstractmethod
    def unsubscribe_fad2(self) -> None:
        """Disable notifications on CHAR_RESP_NOTIFY (0xFAD2)."""

    @abstractmethod
    def subscribe_fad3(self, callback: Callable[[bytes], None]) -> None:
        """Enable notifications on CHAR_EMG_NOTIFY (0xFAD3)."""

    @abstractmethod
    def unsubscribe_fad3(self) -> None:
        """Disable notifications on CHAR_EMG_NOTIFY (0xFAD3)."""

    @abstractmethod
    def write_fad1(self, payload: bytes, *, response: bool = False) -> None:
        """Write binary V5 command bytes (4..20 B) to CHAR_CMD_WRITE (0xFAD1)."""

    @abstractmethod
    def read_battery_level(self) -> int | None:
        """Read optional battery level (0..100) from BAS 0x2A19, or None if unavailable."""


class BleakGattTransport(BleGattTransport):
    """Real `bleak`-backed cross-platform GATT transport (BlueZ / WinRT / CoreBluetooth)."""

    def __init__(
        self, ble_adapter: BleAdapter | None = None, *, bluez_adapter: str | None = None
    ) -> None:
        self._ble_adapter = ble_adapter or get_platform_bundle().ble
        if bluez_adapter is not None and (
            self._ble_adapter.platform != HostPlatform.LINUX
            or not re.fullmatch(r"hci\d+", bluez_adapter)
        ):
            raise ValueError("bluez_adapter requires Linux and an hciN controller name")
        self._bluez_adapter = bluez_adapter
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._client: Any = None
        self._lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: set[Any] = set()
        self._mtu_details: dict[str, Any] = {"observation": "not_observed", "error": None}
        self._async_errors: list[str] = []
        self._connection_events_lock = threading.Lock()
        self._connection_events: deque[dict[str, Any]] = deque(maxlen=32)

    @property
    def connection_events(self) -> list[dict[str, Any]]:
        with self._connection_events_lock:
            return [dict(event) for event in self._connection_events]

    def _diagnostic_event(self, name: str, **details: Any) -> None:
        with self._connection_events_lock:
            self._connection_events.append(
                {
                    "event": name,
                    "host_mono_ns": host_monotonic_ns(),
                    "wall_time_ns": time.time_ns(),
                    **details,
                }
            )
        super()._diagnostic_event(name, **details)

    @property
    def mtu_details(self) -> dict[str, Any]:
        return dict(self._mtu_details)

    @property
    def async_errors(self) -> list[str]:
        return list(self._async_errors)

    def _record_backend_error(self, message: str, exc: BaseException | None = None) -> None:
        self._async_errors.append(f"{message}: {type(exc).__name__}: {exc}")
        logger.error(message, exc_info=(type(exc), exc, exc.__traceback__) if exc else None)

    def _on_loop_error(self, loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        _ = loop
        self._record_backend_error(
            context.get("message", "Async BLE error"), context.get("exception")
        )

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and self._loop.is_running():
                return self._loop
            loop = asyncio.new_event_loop()
            loop.set_exception_handler(self._on_loop_error)
            thread = threading.Thread(target=loop.run_forever, name="bleak-gatt-loop", daemon=True)
            thread.start()
            self._loop = loop
            self._loop_thread = thread
            return loop

    def _run_coro(self, coro: Any, timeout_s: float = 20.0) -> Any:
        loop = self._ensure_loop()
        settled = threading.Event()

        async def run() -> Any:
            try:
                return await coro
            finally:
                settled.set()

        future = asyncio.run_coroutine_threadsafe(run(), loop)
        with self._pending_lock:
            self._pending.add(future)
        try:
            return future.result(timeout=max(1.0, timeout_s))
        except BaseException:
            future.cancel()
            if not settled.wait(timeout=5.0):
                self._record_backend_error("BLE operation cancellation did not settle within 5s")
            raise
        finally:
            with self._pending_lock:
                self._pending.discard(future)

    def cancel_pending(self) -> None:
        with self._pending_lock:
            for future in self._pending:
                future.cancel()

    def find_device(self, device_id: str, timeout_s: float) -> BleDiscoveredDevice | None:
        target = normalize_ble_device_id(device_id)
        return next(
            (d for d in self.scan_devices(timeout_s, device_id=target) if d.device_id == target),
            None,
        )

    def discover(self, timeout_s: float) -> list[BleDiscoveredDevice]:
        return self.scan_devices(timeout_s)

    def scan_devices(
        self,
        timeout_s: float,
        *,
        device_id: str | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[BleDiscoveredDevice]:
        from bleak import BleakScanner

        target = normalize_ble_device_id(device_id) if device_id else None
        emit = on_event or (lambda name, details: None)

        async def _scan() -> list[BleDiscoveredDevice]:
            observed: dict[str, BleDiscoveredDevice] = {}
            finished = asyncio.Event()
            callback_error: Exception | None = None
            advertisement_count = 0
            invalid_id_count = 0

            def on_detection(ble_dev: Any, adv_data: Any) -> None:
                nonlocal callback_error
                try:
                    receive(ble_dev, adv_data)
                except Exception as exc:
                    callback_error = exc
                    finished.set()

            def receive(ble_dev: Any, adv_data: Any) -> None:
                nonlocal advertisement_count, invalid_id_count
                advertisement_count += 1
                addr = getattr(ble_dev, "address", "") or ""
                valid_id = is_valid_ble_device_id(addr)
                local_name = getattr(adv_data, "local_name", None)
                device_name = getattr(ble_dev, "name", None)
                rssi = getattr(adv_data, "rssi", None)
                service_uuids = tuple(
                    str(u).lower() for u in (getattr(adv_data, "service_uuids", None) or ())
                )
                row: dict[str, Any] = {
                    "device_id": normalize_ble_device_id(addr) if valid_id else addr,
                    "name": local_name or device_name or "unknown",
                    "valid_id": valid_id,
                    "local_name": local_name,
                    "device_name": device_name,
                    "rssi": rssi,
                    "service_uuids": list(service_uuids),
                    "manufacturer_data": {
                        str(k): bytes(v).hex()
                        for k, v in (getattr(adv_data, "manufacturer_data", {}) or {}).items()
                    },
                    "service_data": {
                        str(k): bytes(v).hex()
                        for k, v in (getattr(adv_data, "service_data", {}) or {}).items()
                    },
                    "tx_power": getattr(adv_data, "tx_power", None),
                }
                details = getattr(ble_dev, "details", None)
                if isinstance(details, dict):
                    row["platform_path"] = details.get("path")
                if valid_id:
                    key = row["device_id"]
                    previous = observed.get(key)
                    observed[key] = BleDiscoveredDevice(
                        device_id=key,
                        name=(
                            local_name
                            or device_name
                            or (previous.name if previous else "unknown")
                        ),
                        rssi=rssi,
                        raw_device=ble_dev,
                        service_uuids=tuple(
                            dict.fromkeys(
                                (*(previous.service_uuids if previous else ()), *service_uuids)
                            )
                        ),
                    )
                    row["merged_device"] = observed[key].scan_record()
                else:
                    invalid_id_count += 1
                emit("scan_advertisement", row)
                if valid_id and target == row["device_id"]:
                    finished.set()

            emit(
                "scan_requested",
                {
                    "timeout_s": timeout_s,
                    "device_id": target,
                    "backend": self._ble_adapter.backend_name(),
                },
            )
            backend_args = (
                {"bluez": {"adapter": self._bluez_adapter}} if self._bluez_adapter else {}
            )
            scanner = BleakScanner(
                detection_callback=on_detection, scanning_mode="active", **backend_args
            )
            try:
                await scanner.start()
                emit(
                    "scan_ready",
                    {
                        "scanning_mode": "active",
                        "backend": self._ble_adapter.backend_name(),
                        "controller": self._bluez_adapter or "system_default",
                    },
                )
                deadline = asyncio.get_running_loop().time() + float(timeout_s)
                while not finished.is_set() and not (stop_event and stop_event.is_set()):
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        break
                    try:
                        await asyncio.wait_for(finished.wait(), timeout=min(0.05, remaining))
                    except TimeoutError:
                        pass
                if callback_error is not None:
                    raise callback_error
                return list(observed.values())
            finally:
                try:
                    await scanner.stop()
                finally:
                    emit(
                        "scan_finished",
                        {
                            "raw_devices": [d.scan_record() for d in observed.values()],
                            "advertisement_count": advertisement_count,
                            "invalid_id_count": invalid_id_count,
                        },
                    )

        return self._run_coro(_scan(), timeout_s=timeout_s + 5.0)

    def connect(
        self,
        device_id: str,
        *,
        raw_device: Any = None,
        timeout_s: float = 15.0,
        services: Sequence[str] = (),
        disconnect_cb: Callable[[], None] | None = None,
    ) -> tuple[str, int | None]:
        from bleak import BleakClient

        target = raw_device if raw_device is not None else device_id
        requested_services = list(services) if services else [BleConstants.SERVICE_UUID_PRIMARY]

        async def _do_connect() -> tuple[str, int | None]:
            with self._connection_events_lock:
                self._connection_events.clear()
            ready = False

            def _on_disconnected(disconnected_client: Any) -> None:
                nonlocal ready
                if disconnected_client is not self._client:
                    return
                self._diagnostic_event("native_disconnected", connection_ready=ready)
                if not ready:
                    return
                ready = False
                if disconnect_cb is not None:
                    disconnect_cb()

            kwargs: dict[str, Any] = {
                "disconnected_callback": _on_disconnected,
                "timeout": max(1.0, float(timeout_s)),
            }
            if self._ble_adapter.platform == HostPlatform.WINDOWS or requested_services:
                kwargs["services"] = requested_services
            if self._bluez_adapter:
                kwargs["bluez"] = {"adapter": self._bluez_adapter}

            client = BleakClient(target, **kwargs)
            self._client = client
            try:
                self._diagnostic_event(
                    "native_connect_started",
                    device_id=device_id,
                    timeout_s=timeout_s,
                    services=requested_services,
                )
                await client.connect()
                self._diagnostic_event("native_connect_finished")

                gatt_services = getattr(client, "services", None)
                if gatt_services is not None:
                    if gatt_services.get_service(BleConstants.SERVICE_UUID_PRIMARY) is None:
                        raise NonV5FirmwareError(
                            f"设备 {device_id} 未暴露 0xFADE 主服务：非 1.2.1 V5 固件"
                        )
                    if gatt_services.get_characteristic(BleConstants.CHAR_CAPS_READ) is None:
                        raise NonV5FirmwareError(
                            f"设备 {device_id} 缺少 0xFAD0 能力特征："
                            "非 1.2.1 V5 固件，禁止回退旧协议"
                        )

                self._mtu_details = {"observation": "not_observed", "error": None}
                if self._ble_adapter.platform == HostPlatform.LINUX:
                    acquire = getattr(getattr(client, "_backend", None), "_acquire_mtu", None)
                    if acquire is not None:
                        try:
                            await asyncio.wait_for(acquire(), timeout=3.0)
                            self._mtu_details["observation"] = "bluez_acquired"
                        except Exception as exc:
                            self._mtu_details["error"] = f"{type(exc).__name__}: {exc}"
                            ready = True
                            return BleConstants.SERVICE_UUID_PRIMARY, None
                    else:
                        self._mtu_details["error"] = "BlueZ MTU acquisition unavailable"
                        ready = True
                        return BleConstants.SERVICE_UUID_PRIMARY, None
                else:
                    self._mtu_details["observation"] = "backend_reported"
                mtu = int(client.mtu_size)
                ready = True
                return BleConstants.SERVICE_UUID_PRIMARY, mtu
            except BaseException as exc:
                self._diagnostic_event(
                    "native_connect_failed", error_type=type(exc).__name__, error=str(exc)
                )
                if self._client is client:
                    self._client = None
                try:
                    self._diagnostic_event("native_disconnect_requested", reason="connect_failed")
                    await asyncio.wait_for(client.disconnect(), timeout=5.0)
                except Exception as cleanup_exc:
                    self._record_backend_error("Failed connection cleanup", cleanup_exc)
                raise

        return self._run_coro(_do_connect(), timeout_s=timeout_s + 5.0)

    def disconnect(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            try:
                self._diagnostic_event("native_disconnect_requested", reason="disconnect")
                self._run_coro(client.disconnect(), timeout_s=5.0)
            except Exception as exc:
                self._record_backend_error("GATT disconnect cleanup", exc)

    def close(self) -> None:
        self.disconnect()

        async def cancel_pending() -> None:
            pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await asyncio.get_running_loop().shutdown_asyncgens()

        if self._loop is not None and self._loop.is_running():
            self._run_coro(cancel_pending(), timeout_s=5.0)
        with self._lock:
            loop, thread = self._loop, self._loop_thread
            self._loop = None
            self._loop_thread = None
        if loop is not None and thread is not None:
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()

    def is_connected(self) -> bool:
        client = self._client
        return bool(client is not None and getattr(client, "is_connected", False))

    def read_fad0(self) -> bytes:
        client = self._client
        if client is None:
            raise RuntimeError("GATT client is not connected")

        async def _read() -> bytes:
            services = getattr(client, "services", None)
            if services is not None:
                char = services.get_characteristic(BleConstants.CHAR_CAPS_READ)
                if char is None:
                    raise NonV5FirmwareError(
                        "设备缺少 0xFAD0 能力特征：非 1.2.1 V5 固件，禁止回退旧协议"
                    )
            try:
                raw = await client.read_gatt_char(BleConstants.CHAR_CAPS_READ, use_cached=False)
            except TypeError:
                raw = await client.read_gatt_char(BleConstants.CHAR_CAPS_READ)
            return bytes(raw)

        return self._run_coro(_read(), timeout_s=5.0)

    def subscribe_fad2(self, callback: Callable[[bytes], None]) -> None:
        client = self._client
        if client is None:
            raise RuntimeError("GATT client is not connected")

        def _handler(_sender: Any, data: bytearray) -> None:
            callback(bytes(data))

        async def _sub() -> None:
            try:
                await client.stop_notify(BleConstants.CHAR_RESP_NOTIFY)
            except Exception:
                pass
            await client.start_notify(BleConstants.CHAR_RESP_NOTIFY, _handler)

        self._run_coro(_sub(), timeout_s=10.0)

    def unsubscribe_fad2(self) -> None:
        client = self._client
        if client is None:
            return
        try:
            self._run_coro(client.stop_notify(BleConstants.CHAR_RESP_NOTIFY), timeout_s=5.0)
        except Exception:
            pass

    def subscribe_fad3(self, callback: Callable[[bytes], None]) -> None:
        client = self._client
        if client is None:
            raise RuntimeError("GATT client is not connected")

        def _handler(_sender: Any, data: bytearray) -> None:
            callback(bytes(data))

        self._run_coro(
            client.start_notify(BleConstants.CHAR_EMG_NOTIFY, _handler),
            timeout_s=10.0,
        )

    def unsubscribe_fad3(self) -> None:
        client = self._client
        if client is None:
            return
        try:
            self._run_coro(client.stop_notify(BleConstants.CHAR_EMG_NOTIFY), timeout_s=5.0)
        except Exception:
            pass

    def write_fad1(self, payload: bytes, *, response: bool = False) -> None:
        client = self._client
        if client is None:
            raise RuntimeError("GATT client is not connected")
        self._run_coro(
            client.write_gatt_char(BleConstants.CHAR_CMD_WRITE, payload, response=response),
            timeout_s=10.0,
        )

    def read_battery_level(self) -> int | None:
        client = self._client
        if client is None:
            return None
        try:
            raw = self._run_coro(
                client.read_gatt_char(BleConstants.CHAR_BATTERY_LEVEL),
                timeout_s=5.0,
            )
            if raw and len(raw) >= 1:
                val = int(raw[0]) & 0xFF
                return None if val == BleConstants.BATTERY_UNKNOWN or val > 100 else val
        except Exception:
            return None
        return None

    def read_gatt_probe(self, timeout_s: float = 3.0) -> dict[str, Any] | None:
        client = self._client
        if client is None or not client.is_connected:
            raise ConnectionError("GATT disconnected before fresh read")

        async def _read() -> dict[str, Any] | None:
            services = client.services
            characteristic = services.get_characteristic(BleConstants.CHAR_BATTERY_LEVEL)
            if characteristic is None and self._ble_adapter.platform == HostPlatform.LINUX:
                from bleak.backends.bluezdbus.manager import get_global_bluez_manager

                manager = await get_global_bluez_manager()
                services = await manager.get_services(client._backend._device_path, False, None)
                characteristic = services.get_characteristic(BleConstants.CHAR_BATTERY_LEVEL)
            if characteristic is None or "read" not in characteristic.properties:
                return None
            raw = await client.read_gatt_char(characteristic, use_cached=False)
            return {
                "uuid": characteristic.uuid,
                "handle": characteristic.handle,
                "handle_scope": "backend characteristic; HCI value handle may differ",
                "value_hex": bytes(raw).hex(),
                "use_cached": False,
            }

        return self._run_coro(_read(), timeout_s=timeout_s)


class SimulatedBleGattTransport(BleGattTransport):
    """Deterministic in-memory pure-V5 GATT firmware simulator for offline testing."""

    def __init__(
        self,
        *,
        discovered_devices: Sequence[BleDiscoveredDevice] | None = None,
        supported_service_uuid: str = BleConstants.SERVICE_UUID_PRIMARY,
        has_fad0: bool = True,
        proto_ver: int = BleConstants.PROTO_VER,
        proto_minor: int = BleConstants.PROTO_MINOR,
        hw_state: int = int(V5HwState.IDLE_READY),
        boot_id: int = 0xA55A1234,
        negotiated_mtu: int = BleConstants.REQUEST_MTU,
        battery_pct: int = BleConstants.BATTERY_UNKNOWN,
        auto_ack_fad2: bool = True,
        connect_failures_remaining: int = 0,
        device_uid: int = 0x1122334455667788,
        fw_version: tuple[int, int, int] = (1, 2, 1),
        device_clock_us_fn: Callable[[], int] | None = None,
    ) -> None:
        if discovered_devices is not None:
            self.discovered_devices: list[BleDiscoveredDevice] = list(discovered_devices)
        else:
            self.discovered_devices = [
                BleDiscoveredDevice(
                    device_id="AA:BB:CC:DD:EE:01",
                    name="wristband2-v5-primary",
                    rssi=-52,
                    service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
                ),
                BleDiscoveredDevice(
                    device_id="3F2504E0-4F89-11D3-9A0C-0305E82C3301",
                    name="wristband2-v5-macos",
                    rssi=-60,
                    service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
                ),
            ]
        self.supported_service_uuid = supported_service_uuid
        self.has_fad0 = bool(has_fad0)
        self.proto_ver = int(proto_ver)
        self.proto_minor = int(proto_minor)
        self.hw_state = int(hw_state)
        self.boot_id = int(boot_id)
        self.negotiated_mtu = int(negotiated_mtu)
        self.battery_pct = int(battery_pct)
        self.auto_ack_fad2 = bool(auto_ack_fad2)
        self.connect_failures_remaining = int(connect_failures_remaining)
        self.device_uid = int(device_uid)
        self.fw_version = fw_version
        self._dev_clock_us = 1_000_000
        self._device_clock_us_fn = device_clock_us_fn

        # Fault injection knobs for V5 tests
        self.drop_next_fad2_acks: int = 0
        self.reject_opcodes: dict[V5Opcode, V5ErrCode] = {}
        self.early_fad3_on_start: list[bytes] = []
        self.supported_rates_mask: int = BleConstants.SUPPORTED_RATES_MASK_ALL
        self.override_set_config_rate_code: int | None = None
        self.stop_stream_drained_flag: int = 1
        self.stop_stream_end_slot_override: int | None = None
        self.stop_stream_response_stream_id_override: int | None = None
        self.stop_stream_tail_packets: list[bytes] = []
        self.timing_anomaly_slots: int = 0

        # Simulated firmware state machine
        self._connected: bool = False
        self._connected_device_id: str | None = None
        self._last_raw_device: Any = None
        self._last_requested_services: tuple[str, ...] = ()
        self._disconnect_cb: Callable[[], None] | None = None
        self._fad2_cb: Callable[[bytes], None] | None = None
        self._fad3_cb: Callable[[bytes], None] | None = None

        self._active_cfg_ver: int = 0
        self._rate_code: int = 2  # 1000 Hz
        self._eff_fl_code: int = 10
        self._eff_fh_code = V5_DEFAULT_FH_BY_RATE[1000][1]
        self._eff_dsp: int = 0x0B
        self._eff_max_pkt_n: int = BleConstants.FAD3_DEFAULT_MAX_N
        self._streaming: bool = False
        self._active_stream_id: int = 0
        self._last_stream_id: int = 0
        self._next_slot: int = 0
        self._snapshot_id: int = 0
        self._frozen_stats: (
            tuple[int, int, V5StatsPage0, V5StatsPage1, V5StatsPage2] | None
        ) = None
        self._live_stats_snap: (
            tuple[int, int, V5StatsPage0, V5StatsPage1, V5StatsPage2] | None
        ) = None

        # Last-transaction idempotent cache (matching firmware v5_txn_cache_t)
        self._txn_cache: tuple[int, int, int, int, bytes] | None = None

        # Telemetry / test observation lists
        self.raw_written_payloads: list[bytes] = []
        self.written_opcodes: list[V5Opcode] = []
        self.executed_start_count: int = 0
        self.executed_mark_count: int = 0
        self.connect_call_count: int = 0
        self.disconnect_call_count: int = 0
        self.tx_packets_submitted: int = 0
        self.first_submit_samples: int = 0
        self.pending_samples: int = 0

    def _now_dev_us(self) -> int:
        if self._device_clock_us_fn is not None:
            return int(self._device_clock_us_fn())
        self._dev_clock_us += 200
        return self._dev_clock_us

    @property
    def connected_device_id(self) -> str | None:
        return self._connected_device_id

    @property
    def last_requested_services(self) -> tuple[str, ...]:
        return self._last_requested_services

    @property
    def fad2_subscribed(self) -> bool:
        return self._fad2_cb is not None

    @property
    def fad3_subscribed(self) -> bool:
        return self._fad3_cb is not None

    @property
    def active_stream_id(self) -> int:
        return self._active_stream_id

    def discover(self, timeout_s: float) -> list[BleDiscoveredDevice]:
        _ = timeout_s
        return list(self.discovered_devices)

    def connect(
        self,
        device_id: str,
        *,
        raw_device: Any = None,
        timeout_s: float = 15.0,
        services: Sequence[str] = (),
        disconnect_cb: Callable[[], None] | None = None,
    ) -> tuple[str, int]:
        _ = timeout_s
        self.connect_call_count += 1
        self._last_raw_device = raw_device
        self._last_requested_services = tuple(services)
        if self.connect_failures_remaining > 0:
            self.connect_failures_remaining -= 1
            raise ConnectionError("Simulated BLE GATT connect failure")
        if self.supported_service_uuid != BleConstants.SERVICE_UUID_PRIMARY:
            raise NonV5FirmwareError(f"Simulated device {device_id} lacks 0xFADE service")
        if not self.has_fad0:
            raise NonV5FirmwareError(
                f"Simulated device {device_id} 缺少 0xFAD0 能力特征：非 1.2.1 V5 固件"
            )
        self._connected = True
        self._connected_device_id = normalize_ble_device_id(device_id)
        self._disconnect_cb = disconnect_cb
        self._txn_cache = None
        return self.supported_service_uuid, self.negotiated_mtu

    def disconnect(self) -> None:
        self.disconnect_call_count += 1
        self._connected = False
        self._streaming = False
        self._active_stream_id = 0
        self._fad2_cb = None
        self._fad3_cb = None
        self._txn_cache = None

    def is_connected(self) -> bool:
        return self._connected

    def read_fad0(self) -> bytes:
        if not self._connected:
            raise RuntimeError("Cannot read FAD0 when disconnected")
        if not self.has_fad0:
            raise NonV5FirmwareError("缺少 0xFAD0 能力特征：非 1.2.1 V5 固件")
        caps = V5Fad0Capabilities(
            proto_ver=self.proto_ver,
            proto_minor=self.proto_minor,
            cap_flags=int(
                V5CapFlags.HW_TIMER
                | V5CapFlags.CLOCK_PROBE
                | V5CapFlags.MARK
                | V5CapFlags.LARGE_PKT_TEST
                | V5CapFlags.OTA
            ),
            hw_state=(
                int(V5HwState.STREAMING)
                if self._streaming and self.hw_state < int(V5HwState.FAULT_BASE)
                else self.hw_state
            ),
            supported_rates_mask=self.supported_rates_mask,
            effective_mtu=self.negotiated_mtu,
            boot_id=self.boot_id,
            active_stream_id=self._active_stream_id,
            active_cfg_ver=self._active_cfg_ver,
            ring_capacity=BleConstants.RING_CAPACITY_DEFAULT,
            default_max_pkt_n=BleConstants.FAD3_DEFAULT_MAX_N,
            battery_pct=self.battery_pct,
        )
        if self.proto_ver != BleConstants.PROTO_VER or self.proto_minor != BleConstants.PROTO_MINOR:
            # Allow tests to inject non-V5 proto_ver bytes directly
            raw = bytearray(20)
            raw[0] = self.proto_ver & 0xFF
            raw[1] = self.proto_minor & 0xFF
            return bytes(raw)
        return encode_fad0(caps)

    def subscribe_fad2(self, callback: Callable[[bytes], None]) -> None:
        if not self._connected:
            raise RuntimeError("Cannot subscribe FAD2 when disconnected")
        self._fad2_cb = callback

    def unsubscribe_fad2(self) -> None:
        self._fad2_cb = None

    def subscribe_fad3(self, callback: Callable[[bytes], None]) -> None:
        if not self._connected:
            raise RuntimeError("Cannot subscribe FAD3 when disconnected")
        self._fad3_cb = callback

    def unsubscribe_fad3(self) -> None:
        self._fad3_cb = None

    def _send_fad2(self, resp_bytes: bytes) -> None:
        if not self.auto_ack_fad2 or self._fad2_cb is None:
            return
        if self.drop_next_fad2_acks > 0:
            self.drop_next_fad2_acks -= 1
            return
        self._fad2_cb(resp_bytes)

    def _build_info_page(self, page_id: int) -> bytes:
        if page_id == 0:
            return struct.pack(
                ">IIIBB",
                (self.device_uid >> 32) & 0xFFFFFFFF,
                self.device_uid & 0xFFFFFFFF,
                0xCF7C482E,
                1,
                1,
            )
        if page_id == 1:
            return struct.pack(
                ">BBBBHBBBBBBH",
                self.fw_version[0],
                self.fw_version[1],
                self.fw_version[2],
                0x05,
                2026,
                12,
                23,
                2,
                2,
                251,
                251,
                6,
            )
        return struct.pack(">6HBB", 0x00C6, 0x0010, 0x0000, 0x0000, 0x0000, 0x00A8, 0x03, 0x01)

    def _make_stats_snapshot(
        self, stream_id: int
    ) -> tuple[int, int, V5StatsPage0, V5StatsPage1, V5StatsPage2]:
        self._snapshot_id = 1 if self._snapshot_id >= 255 else self._snapshot_id + 1
        return (
            stream_id,
            self._snapshot_id,
            V5StatsPage0(
                total_sched_slots=self._next_slot,
                missed_period_slots=0,
                spi_error_slots=0,
            ),
            V5StatsPage1(
                ring_drop_slots=0,
                tx_discard_slots=0,
                first_submit_samples=self.first_submit_samples,
            ),
            V5StatsPage2(
                tx_packets_submitted=self.tx_packets_submitted,
                ring_high_watermark=min(512, max(self.pending_samples, 6)),
                pending_samples=self.pending_samples,
                oldest_age_ms=0,
                timing_anomaly_slots=int(self.timing_anomaly_slots),
            ),
        )

    def write_fad1(self, payload: bytes, *, response: bool = False) -> None:
        _ = response
        if not self._connected:
            raise RuntimeError("Cannot write FAD1 when disconnected")
        raw = bytes(payload)
        self.raw_written_payloads.append(raw)

        err, req = decode_ctrl_req(raw)
        if err != V5ErrCode.OK or req is None:
            tid = (raw[2] << 8) | raw[3] if len(raw) >= 4 else 0
            orig_op = raw[1] if len(raw) >= 2 else 0
            self._send_fad2(encode_error_resp(V5ErrorResponse(tid, orig_op, err, len(raw))))
            return

        self.written_opcodes.append(req.opcode)
        req_crc = v5_crc16_ccitt(raw)

        # Idempotent last-transaction replay / conflict check (except QUERY_TXN)
        if req.opcode != V5Opcode.QUERY_TXN and self._txn_cache is not None:
            c_tid, c_op, c_len, c_crc, c_resp = self._txn_cache
            if req.txn_id == c_tid:
                if int(req.opcode) == c_op and len(raw) == c_len and req_crc == c_crc:
                    self._send_fad2(c_resp)
                else:
                    self._send_fad2(
                        encode_error_resp(
                            V5ErrorResponse(req.txn_id, int(req.opcode), V5ErrCode.TXN_CONFLICT, 0)
                        )
                    )
                return

        resp_bytes: bytes | None = None
        should_cache = req.opcode != V5Opcode.QUERY_TXN

        if req.opcode in self.reject_opcodes:
            resp_bytes = encode_error_resp(
                V5ErrorResponse(
                    req.txn_id, int(req.opcode), self.reject_opcodes[req.opcode], 0
                )
            )
        elif req.opcode == V5Opcode.GET_INFO_PAGE:
            pid = req.fields["page_id"]
            resp_bytes = encode_info_page_resp(
                V5InfoPageResponse(
                    txn_id=req.txn_id,
                    page_id=pid,
                    total_pages=BleConstants.INFO_PAGE_COUNT,
                    data=self._build_info_page(pid),
                )
            )
        elif req.opcode == V5Opcode.SET_CONFIG:
            if self.hw_state >= int(V5HwState.FAULT_BASE):
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(req.txn_id, int(req.opcode), V5ErrCode.HW_NOT_READY, 0)
                )
            elif self._streaming:
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(req.txn_id, int(req.opcode), V5ErrCode.BUSY_STREAMING, 0)
                )
            else:
                self._active_cfg_ver = (self._active_cfg_ver + 1) & 0xFFFF or 1
                self._rate_code = (
                    int(self.override_set_config_rate_code)
                    if self.override_set_config_rate_code is not None
                    else req.fields["rate_code"]
                )
                self._eff_fl_code = (
                    10 if req.fields["fl_code"] == 0xFF else req.fields["fl_code"]
                )
                self._eff_fh_code = (
                    V5_DEFAULT_FH_BY_RATE[v5_code_to_rate_hz(self._rate_code)][1]
                    if req.fields["fh_code"] == BleConstants.FILTER_CODE_AUTO
                    else req.fields["fh_code"]
                )
                self._eff_dsp = req.fields["dsp_flags"] & 0x1F
                req_n = req.fields["max_pkt_n"]
                self._eff_max_pkt_n = BleConstants.FAD3_DEFAULT_MAX_N if req_n == 0 else req_n
                resp_bytes = encode_set_config_resp(
                    V5SetConfigResponse(
                        txn_id=req.txn_id,
                        cfg_ver=self._active_cfg_ver,
                        rate_code=self._rate_code,
                        eff_fl_code=self._eff_fl_code,
                        eff_fh_code=self._eff_fh_code,
                        eff_dsp=self._eff_dsp,
                        eff_max_pkt_n=self._eff_max_pkt_n,
                    )
                )
        elif req.opcode == V5Opcode.START_STREAM:
            if self.hw_state >= int(V5HwState.FAULT_BASE):
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(req.txn_id, int(req.opcode), V5ErrCode.HW_NOT_READY, 0)
                )
            elif not self.fad2_subscribed or not self.fad3_subscribed:
                detail = (0 if self.fad2_subscribed else 1) | (0 if self.fad3_subscribed else 2)
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(req.txn_id, int(req.opcode), V5ErrCode.NOT_SUBSCRIBED, detail)
                )
            elif self.negotiated_mtu < BleConstants.FAD3_MIN_MTU:
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(
                        req.txn_id, int(req.opcode), V5ErrCode.MTU_TOO_SMALL, self.negotiated_mtu
                    )
                )
            elif self._streaming:
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(req.txn_id, int(req.opcode), V5ErrCode.BUSY_STREAMING, 0)
                )
            elif req.fields["expected_cfg_ver"] != self._active_cfg_ver:
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(
                        req.txn_id,
                        int(req.opcode),
                        V5ErrCode.INVALID_PARAM,
                        self._active_cfg_ver,
                    )
                )
            else:
                self._last_stream_id = v5_next_stream_id(self._last_stream_id)
                self._active_stream_id = self._last_stream_id
                self._streaming = True
                self._next_slot = 0
                self.pending_samples = 0
                self.tx_packets_submitted = 0
                self.first_submit_samples = 0
                self._live_stats_snap = None
                self._frozen_stats = None
                self.executed_start_count += 1
                eff_n = v5_fad3_calc_n_max(self.negotiated_mtu, self._eff_max_pkt_n)
                # Optionally push early FAD3 packets BEFORE sending START_STREAM FAD2 ACK
                if self.early_fad3_on_start and self._fad3_cb is not None:
                    early = list(self.early_fad3_on_start)
                    self.early_fad3_on_start.clear()
                    for pkt in early:
                        self.push_fad3_packet(pkt)
                resp_bytes = encode_start_stream_resp(
                    V5StartStreamResponse(
                        txn_id=req.txn_id,
                        stream_id=self._active_stream_id,
                        active_cfg_ver=self._active_cfg_ver,
                        eff_n_max=eff_n,
                        flags=0,
                        start_t_us=self._now_dev_us(),
                    )
                )
        elif req.opcode == V5Opcode.MARK:
            if not self._streaming or req.fields["stream_id"] != self._active_stream_id:
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(
                        req.txn_id,
                        int(req.opcode),
                        V5ErrCode.STREAM_MISMATCH,
                        self._active_stream_id,
                    )
                )
            else:
                self.executed_mark_count += 1
                resp_bytes = encode_mark_resp(
                    V5MarkResponse(
                        txn_id=req.txn_id,
                        status=0,
                        mark_kind=V5MarkKind(req.fields["mark_kind"]),
                        stream_id=self._active_stream_id,
                        mark_slot=self._next_slot,
                        mark_time_us=(
                            1_000_000 + self._next_slot * 1_000_000
                            // v5_code_to_rate_hz(self._rate_code)
                        ),
                    )
                )
        elif req.opcode == V5Opcode.STOP_STREAM:
            if not self._streaming or req.fields["stream_id"] != self._active_stream_id:
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(
                        req.txn_id,
                        int(req.opcode),
                        V5ErrCode.STREAM_MISMATCH,
                        self._active_stream_id,
                    )
                )
            else:
                sid = self._active_stream_id
                if self.stop_stream_tail_packets and self._fad3_cb is not None:
                    tail_pkts = list(self.stop_stream_tail_packets)
                    self.stop_stream_tail_packets.clear()
                    for pkt in tail_pkts:
                        self.push_fad3_packet(pkt)
                end_slot = (
                    int(self.stop_stream_end_slot_override)
                    if self.stop_stream_end_slot_override is not None
                    else self._next_slot
                )
                drained_flag = int(self.stop_stream_drained_flag)
                resp_sid = (
                    int(self.stop_stream_response_stream_id_override)
                    if self.stop_stream_response_stream_id_override is not None
                    else sid
                )
                prev_next_slot = self._next_slot
                if self.stop_stream_end_slot_override is not None:
                    self._next_slot = end_slot
                self._frozen_stats = self._make_stats_snapshot(sid)
                self._next_slot = prev_next_slot
                self._streaming = False
                self._active_stream_id = 0
                resp_bytes = encode_stop_stream_resp(
                    V5StopStreamResponse(
                        txn_id=req.txn_id,
                        stream_id=resp_sid,
                        end_slot=end_slot,
                        drained_flag=drained_flag,
                        rsv=0,
                        stop_t_us=self._now_dev_us(),
                    )
                )
        elif req.opcode == V5Opcode.CLOCK_PROBE:
            t2 = self._now_dev_us()
            t3 = t2 + 120
            resp_bytes = encode_clock_probe_resp(
                V5ClockProbeResponse(txn_id=req.txn_id, t2_us=t2, t3_us=t3)
            )
        elif req.opcode == V5Opcode.GET_STATS:
            sid = req.fields["stream_id"]
            req_snap = req.fields["snapshot_id"]
            page_id = req.fields["page_id"]
            snap = None
            if self._streaming and sid == self._active_stream_id:
                if (
                    req_snap == 0
                    or self._live_stats_snap is None
                    or self._live_stats_snap[0] != sid
                    or self._live_stats_snap[1] != req_snap
                ):
                    self._live_stats_snap = self._make_stats_snapshot(sid)
                snap = self._live_stats_snap
            elif self._frozen_stats is not None and sid == self._frozen_stats[0]:
                snap = self._frozen_stats
            if snap is None:
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(
                        req.txn_id,
                        int(req.opcode),
                        V5ErrCode.STREAM_MISMATCH,
                        self._active_stream_id,
                    )
                )
            else:
                s_sid, s_id, p0, p1, p2 = snap
                metrics = (
                    pack_stats_page0(p0)
                    if page_id == 0
                    else (pack_stats_page1(p1) if page_id == 1 else pack_stats_page2(p2))
                )
                resp_bytes = encode_get_stats_resp(
                    V5GetStatsPageResponse(
                        txn_id=req.txn_id,
                        stream_id=s_sid,
                        snapshot_id=s_id,
                        page_id=page_id,
                        metrics=metrics,
                    )
                )
        elif req.opcode == V5Opcode.QUERY_TXN:
            target_tid = req.fields["target_txn_id"]
            if self._txn_cache is not None and self._txn_cache[0] == target_tid:
                resp_bytes = self._txn_cache[4]
            else:
                resp_bytes = encode_error_resp(
                    V5ErrorResponse(
                        req.txn_id,
                        int(V5Opcode.QUERY_TXN),
                        V5ErrCode.TXN_CONFLICT,
                        target_tid,
                    )
                )

        if resp_bytes is not None:
            if should_cache:
                self._txn_cache = (req.txn_id, int(req.opcode), len(raw), req_crc, resp_bytes)
            self._send_fad2(resp_bytes)

    def read_battery_level(self) -> int | None:
        if not self._connected:
            return None
        if self.battery_pct == BleConstants.BATTERY_UNKNOWN or self.battery_pct > 100:
            return None
        return self.battery_pct

    def read_gatt_probe(self, timeout_s: float = 3.0) -> dict[str, Any] | None:
        if not self._connected:
            raise ConnectionError("Simulated link disconnected")
        if self.battery_pct == BleConstants.BATTERY_UNKNOWN or self.battery_pct > 100:
            return None
        return {
            "uuid": BleConstants.CHAR_BATTERY_LEVEL,
            "handle": 12,
            "value_hex": bytes([int(self.battery_pct)]).hex(),
            "use_cached": False,
        }

    def advance_schedule(self, count: int, *, pending_samples: int = 0) -> None:
        """Model sampled slots ahead of delivery. In-flight notifications are not pending."""
        if not self._streaming or count < 0 or not 0 <= pending_samples <= 512:
            raise ValueError("Invalid simulated streaming schedule")
        self._next_slot += count
        self.pending_samples = pending_samples

    def push_fad3_packet(self, packet: bytes) -> None:
        if not self._connected or self._fad3_cb is None:
            raise RuntimeError("FAD3 notification pushed while not connected or not subscribed")
        raw = bytes(packet)
        ok, count, sid = validate_fad3_header_fast(raw)
        if ok and sid == self._active_stream_id:
            self.tx_packets_submitted += 1
            self.first_submit_samples += count
            # A delayed or duplicate notification cannot advance the sampling clock.
            first_slot = int.from_bytes(raw[8:12], "big")
            self._next_slot = max(self._next_slot, first_slot + count)
        self._fad3_cb(raw)

    def push_fad3_v5_samples(
        self,
        raw_adc: Any,
        *,
        t0_us: int | None = None,
        sample_rate_hz: int = 1000,
        stream_id: int | None = None,
        first_slot: int | None = None,
        packet_seq: int | None = None,
        flags: int = 0,
    ) -> bytes:
        import numpy as np

        adc_arr = np.asarray(raw_adc, dtype=np.uint16)
        if adc_arr.ndim == 1:
            adc_arr = adc_arr.reshape(1, BleConstants.EMG_CHANNEL_COUNT)
        count = int(adc_arr.shape[0])
        sid = self._active_stream_id if stream_id is None else int(stream_id)
        fslot = self._next_slot if first_slot is None else int(first_slot)
        pseq = self.tx_packets_submitted if packet_seq is None else int(packet_seq)
        origin = (
            1_000_000 + (fslot * 1_000_000) // sample_rate_hz if t0_us is None else int(t0_us)
        )
        timestamps = [origin + (i * 1_000_000) // sample_rate_hz for i in range(count)]
        pkt = encode_fad3_v5_packet(
            stream_id=sid,
            packet_seq=pseq,
            first_slot=fslot,
            timestamps_us=timestamps,
            raw_adc=adc_arr,
            flags=flags,
        )
        self.push_fad3_packet(pkt)
        return pkt

    def simulate_unexpected_disconnect(self) -> None:
        self._connected = False
        self._streaming = False
        self._active_stream_id = 0
        self._fad2_cb = None
        self._fad3_cb = None
        self._txn_cache = None
        if self._disconnect_cb is not None:
            self._disconnect_cb()


class BleakEmgSource(EmgDeviceSource):
    """Cross-platform pure-V5 BLE EMG source with minimal-callback ingress & QUERY_TXN control."""

    def __init__(
        self,
        device_id: str = "AA:BB:CC:DD:EE:01",
        *,
        sample_rate_hz: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ,
        ble_config: BleDeviceConfig | None = None,
        ble_adapter: BleAdapter | None = None,
        transport: BleGattTransport | None = None,
        enable_auto_reconnect: bool = True,
        max_reconnect_attempts: int = 5,
        max_packets_per_read: int = 256,
        notification_queue_size: int = BleConstants.NOTIFICATION_QUEUE_SIZE_DEFAULT,
        source_kind: EmgSourceKind = "ble",
        event_callback: Callable[[str, int, dict[str, Any]], None] | None = None,
        packet_observer: Callable[[int, bytes], None] | None = None,
        clock_fn: Callable[[], int] = host_monotonic_ns,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_adapter = ble_adapter or get_platform_bundle().ble
        if source_kind not in ("ble", "mock"):
            raise ValueError("source_kind must be ble or mock")
        if source_kind == "mock" and not isinstance(transport, SimulatedBleGattTransport):
            raise ValueError("Mock BLE evidence requires an explicitly simulated GATT transport")
        if notification_queue_size < 1:
            raise ValueError("notification_queue_size must be positive")
        self._source_kind: EmgSourceKind = source_kind
        self._event_callback = event_callback
        self._packet_observer = packet_observer

        resolved_sample_rate = (
            ble_config.sampling_rate if ble_config is not None else sample_rate_hz
        )
        validate_sample_rate_hz(resolved_sample_rate)

        super().__init__(
            device_id=device_id,
            sample_rate_hz=resolved_sample_rate,
            ble_adapter=resolved_adapter,
        )

        if ble_config is not None and ble_config.sampling_rate != resolved_sample_rate:
            self._ble_config = replace(ble_config, sampling_rate=resolved_sample_rate)
        else:
            self._ble_config = ble_config or BleDeviceConfig(sampling_rate=resolved_sample_rate)

        self._transport: BleGattTransport = (
            transport if transport is not None else BleakGattTransport(resolved_adapter)
        )
        self._enable_auto_reconnect = bool(enable_auto_reconnect)
        self._max_reconnect_attempts = max(1, int(max_reconnect_attempts))
        self._reconnect_deadline_ns: int | None = None
        self._max_packets_per_read = max(1, int(max_packets_per_read))
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._uses_custom_sleep = sleep_fn is not time.sleep

        self._parser = EmgPacketParser(
            source_kind=self._source_kind,
            device_id=self._device_id,
            sample_rate_hz=self._sample_rate_hz,
            tick_unit="us",
        )
        self._link_diagnostics = BleLinkDiagnostics(backend_name=resolved_adapter.backend_name())

        # Decoupled callback -> consumer queue + head timestamp mirror for O(1) oldest_age_ms
        self._packet_queue: queue.Queue[tuple[int, bytes]] = queue.Queue(
            maxsize=notification_queue_size
        )
        self._queue_timestamps: deque[int] = deque()
        self._dequeue_lag = LatencyDistribution()
        self._ingress_window: deque[tuple[int, int]] = deque()

        # Bounded early-packet buffer (<= 64 packets) while awaiting START_STREAM FAD2 ACK
        self._early_packets: deque[tuple[int, int, int, int, bytes]] = deque()
        self._awaiting_start_ack = False

        self._parser_lock = threading.Lock()
        self._notification_lock = threading.RLock()
        self._ctrl_lock = threading.RLock()

        # Connection generation, V5 protocol state, and idempotent transaction tracking
        self._conn_gen: int = 0
        self._next_txn_id: int = 1
        self._fad0_caps: V5Fad0Capabilities | None = None
        self._device_info: V5DeviceInfo | None = None
        self._active_cfg_ver: int = 0
        self._last_set_config_resp: V5SetConfigResponse | None = None
        self._active_stream_id: int = 0
        self._last_stream_id: int = 0
        self._effective_n_max: int = 0
        self._has_received_first_stream_packet: bool = False
        self._stream_started_mono_ns: int | None = None
        self._epoch_stream_identities: dict[int, V5StreamIdentity] = {}
        self._active_stream_identity: V5StreamIdentity | None = None
        self._last_stop_response: V5StopStreamResponse | None = None
        self._last_stop_context: V5StopStreamContext | None = None

        # Serialized FAD2 response waiting
        self._ack_event = threading.Event()
        self._expected_txn_id: int | None = None
        self._pending_query_target_txn: int | None = None
        self._received_resp: V5ControlResponse | None = None
        self._received_resp_host_ns: int = 0

        # Background maintenance thread (for P2 worker non-blocking reconnect)
        self._background_control = False
        self._control_thread: threading.Thread | None = None
        self._control_kind: str | None = None
        self._control_error: Exception | None = None
        self._control_cancel = threading.Event()
        self._accept_fad3 = False
        self._stream_start_requested = False

        self._discovered_cache: dict[str, BleDiscoveredDevice] = {}
        self._keep_connection = False
        self._idle_reconnect_attempt = 0
        self._idle_reconnect_after_ns = 0
        self._manual_disconnect = False
        self._unexpected_disconnect_pending = False
        self._stream_start_mono_ns = 0
        self._last_packet_mono_ns = 0

    # ------------------------------------------------------------------
    # Properties & Background Control Plumbing
    # ------------------------------------------------------------------

    def enable_background_control(self) -> None:
        self._background_control = True

    @property
    def control_busy(self) -> bool:
        return self._control_thread is not None and self._control_thread.is_alive()

    def cancel_control(self) -> None:
        self._control_cancel.set()
        self._ack_event.set()
        self._transport.cancel_pending()

    def settle_control(self) -> None:
        thread = self._control_thread
        if thread is not None and thread is not threading.current_thread():
            self.cancel_control()
            thread.join()
        self._control_thread = None
        self._control_kind = None
        error, self._control_error = self._control_error, None
        if error is not None:
            raise error

    def _check_control_cancelled(self) -> None:
        if (
            threading.current_thread() is self._control_thread
            and self._control_cancel.is_set()
        ):
            raise InterruptedError("BLE maintenance cancelled")

    def _control_sleep(self, seconds: float) -> None:
        self._check_control_cancelled()
        if threading.current_thread() is self._control_thread and not self._uses_custom_sleep:
            if self._control_cancel.wait(seconds):
                raise InterruptedError("BLE maintenance cancelled")
        else:
            self._sleep_fn(seconds)
        self._check_control_cancelled()

    def _poll_control(self) -> None:
        if self._control_thread is not None and not self._control_thread.is_alive():
            self._control_thread.join()
            self._control_thread = None
            self._control_kind = None
            error, self._control_error = self._control_error, None
            if error is not None:
                raise error

    def _schedule_control(self, kind: str, operation: Callable[[], Any]) -> None:
        self._poll_control()
        if self.control_busy:
            return
        self._control_cancel.clear()
        self._control_kind = kind

        def run() -> None:
            try:
                operation()
            except Exception as exc:
                if not self._control_cancel.is_set() or isinstance(exc, BleCommandRejected):
                    self._control_error = exc

        self._control_thread = threading.Thread(target=run, name="ble-maintenance", daemon=True)
        self._control_thread.start()

    def poll_control(self) -> None:
        self._poll_control()

    def quality_snapshot(self, *, full_audit: bool = True):
        with self._parser_lock:
            return super().quality_snapshot(full_audit=full_audit)

    @property
    def source_kind(self) -> EmgSourceKind:
        return self._source_kind

    @property
    def ble_config(self) -> BleDeviceConfig:
        return self._ble_config

    @property
    def configured_tick_unit(self) -> str:
        return "us"

    @property
    def transport(self) -> BleGattTransport:
        return self._transport

    @property
    def parser(self) -> EmgPacketParser:
        return self._parser

    @property
    def diagnostics(self) -> EmgStreamDiagnostics:
        return self._parser.diagnostics

    @property
    def link_diagnostics(self) -> BleLinkDiagnostics:
        return self._link_diagnostics

    @property
    def phase(self) -> BleConnectionPhase:
        return self._link_diagnostics.phase

    @property
    def fad0_capabilities(self) -> V5Fad0Capabilities | None:
        return self._fad0_caps

    @property
    def device_info(self) -> V5DeviceInfo | None:
        return self._device_info

    @property
    def active_stream_id(self) -> int:
        return self._active_stream_id

    @property
    def active_cfg_ver(self) -> int:
        return self._active_cfg_ver

    @property
    def last_set_config_response(self) -> V5SetConfigResponse | None:
        return self._last_set_config_resp

    @property
    def last_stream_id(self) -> int:
        return self._last_stream_id

    @property
    def active_stream_identity(self) -> V5StreamIdentity | None:
        return self._active_stream_identity

    @property
    def last_stop_response(self) -> V5StopStreamResponse | None:
        return self._last_stop_response

    @property
    def last_stop_context(self) -> V5StopStreamContext | None:
        return self._last_stop_context

    def stream_identity_for_epoch(self, source_epoch_id: int | None) -> V5StreamIdentity | None:
        if source_epoch_id is None:
            return None
        return self._epoch_stream_identities.get(int(source_epoch_id))

    @property
    def conn_gen(self) -> int:
        return self._conn_gen

    @property
    def has_received_first_stream_packet(self) -> bool:
        return self._has_received_first_stream_packet

    @property
    def connection_requested(self) -> bool:
        return self._keep_connection and not self._manual_disconnect

    def cache_discovered_device(self, device: BleDiscoveredDevice) -> None:
        self._discovered_cache[device.device_id] = device

    def forget_discovered_device(self) -> None:
        self._discovered_cache.pop(self._device_id, None)

    @property
    def discovered_device(self) -> BleDiscoveredDevice | None:
        return self._discovered_cache.get(self._device_id)

    def discover_devices(self, timeout_s: float | None = None) -> list[BleDiscoveredDevice]:
        prev_phase = self._link_diagnostics.phase
        if prev_phase == BleConnectionPhase.IDLE:
            with self._notification_lock:
                self._link_diagnostics.phase = BleConnectionPhase.SCANNING
        scan_timeout = (
            float(timeout_s)
            if timeout_s is not None
            else (self._ble_config.scan_timeout_ms / 1000.0)
        )
        try:
            raw_candidates = self._transport.discover(scan_timeout)
            ranked = filter_and_rank_discovered_devices(
                raw_candidates,
                target_device_name=self._ble_config.device_name,
                ble_adapter=self._ble_adapter,
            )
            for dev in ranked:
                self.cache_discovered_device(dev)
            return ranked
        finally:
            if self._link_diagnostics.phase == BleConnectionPhase.SCANNING:
                with self._notification_lock:
                    self._link_diagnostics.phase = prev_phase

    # ------------------------------------------------------------------
    # Four-Layer Ingress Metering & Snapshots (04-上位机软件架构.md §3.1)
    # ------------------------------------------------------------------

    def ingress_snapshot(self, now_host_ns: int | None = None) -> dict[str, Any]:
        """Layer 1 & 2 callback ingress and queue depth/age telemetry."""
        now_ns = self._clock_fn() if now_host_ns is None else int(now_host_ns)
        cutoff = now_ns - 500_000_000
        with self._notification_lock:
            while self._ingress_window and self._ingress_window[0][0] < cutoff:
                self._ingress_window.popleft()
            samples_win = sum(c for _, c in self._ingress_window)
            if len(self._ingress_window) >= 2:
                span_s = max(
                    0.001, (self._ingress_window[-1][0] - self._ingress_window[0][0]) / 1e9
                )
                rate_hz = (samples_win - self._ingress_window[0][1]) / span_s
            else:
                rate_hz = samples_win / 0.5 if samples_win else 0.0
            q_depth = self._packet_queue.qsize()
            oldest_age_ms = (
                max(0.0, (now_ns - self._queue_timestamps[0]) / 1_000_000.0)
                if self._queue_timestamps
                else 0.0
            )
            d = self._link_diagnostics
            return {
                "ingress_packets": d.ingress_packets,
                "ingress_samples_nominal": d.ingress_samples_nominal,
                "ingress_bytes": d.ingress_bytes,
                "ingress_bad_header_count": d.ingress_bad_header_count,
                "ingress_rate_hz_0_5s": rate_hz,
                "queue_depth": q_depth,
                "oldest_queued_age_ms": oldest_age_ms,
                "notification_overflow_count": d.notification_overflow_count,
                "early_packet_buffered_count": d.early_packet_buffered_count,
                "early_packet_accepted_count": d.early_packet_accepted_count,
                "early_packet_discarded_count": d.early_packet_discarded_count,
                "wrong_stream_dropped_count": d.wrong_stream_dropped_count,
            }

    def notification_accounting(self) -> dict[str, int]:
        with self._notification_lock:
            diag = self._link_diagnostics
            return {
                "received": diag.fad3_notification_count,
                "enqueued": diag.notification_enqueued_count,
                "dequeued": diag.notification_dequeued_count,
                "overflow": diag.notification_overflow_count,
                "discarded": diag.notification_discarded_count,
                "inactive": diag.notification_inactive_count,
                "bad_header": diag.ingress_bad_header_count,
                "wrong_stream": diag.wrong_stream_dropped_count,
                "pending": (
                    diag.notification_enqueued_count
                    - diag.notification_dequeued_count
                    - diag.notification_discarded_count
                ),
            }

    def _invalidate_link_locked(self) -> None:
        self._last_set_config_resp = None
        self._has_received_first_stream_packet = False
        self._stream_started_mono_ns = None
        self._link_diagnostics.phase2_streaming = False

    def link_snapshot(
        self, *, full_audit: bool = True, preview_only: bool = False,
    ) -> dict[str, Any]:
        with self._notification_lock:
            d = self._link_diagnostics
            # FAD0 can report a previous connection's cfg_ver. Only our SET_CONFIG
            # response proves this connection's effective rate.
            cfg = self._last_set_config_resp
            stamp = host_monotonic_ns()
            # Expire queued UI events on the same deadline as the link watchdog.
            # The source clock may be virtual in offline acceptance tests.
            deadline = None
            if self._has_received_first_stream_packet:
                age_ns = max(0, self._clock_fn() - self._last_packet_mono_ns)
                deadline = stamp + self._ble_config.stall_timeout_ms * 1_000_000 - age_ns
            snapshot = {
                "status_mono_ns": stamp,
                "preview_deadline_ns": deadline,
                "configured_rate_hz": cfg.sample_rate_hz if cfg is not None else None,
                "stream_started_mono_ns": self._stream_started_mono_ns,
                "first_packet_received": self._has_received_first_stream_packet,
            }
            if preview_only:
                snapshot.update(
                    phase=d.phase.value, connected=d.connected, phase1_ready=d.phase1_ready,
                    phase2_streaming=d.phase2_streaming, active_stream_id=d.active_stream_id,
                    conn_gen=d.conn_gen, negotiated_mtu=d.negotiated_mtu,
                    unexpected_disconnect_count=d.unexpected_disconnect_count,
                    reconnect_attempt_count=d.reconnect_attempt_count,
                    reconnect_success_count=d.reconnect_success_count,
                )
                return snapshot
            snapshot.update(d.to_dict(full_audit=full_audit))
        mtu = snapshot.get("negotiated_mtu")
        snapshot.update(
            wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
            required_att_mtu=BleConstants.FAD3_MIN_MTU,
            mtu_sufficient=(mtu >= BleConstants.FAD3_MIN_MTU if mtu is not None else None),
            ingress_metrics=self.ingress_snapshot(),
            dequeue_lag_ms=self._dequeue_lag.snapshot(),
        )
        return snapshot

    # ------------------------------------------------------------------
    # Minimal BLE Notification Callbacks (bleak-gatt-loop)
    # ------------------------------------------------------------------

    def _record_event(self, event_name: str, **details: Any) -> None:
        if self._event_callback is not None:
            self._event_callback(event_name, self._clock_fn(), details)

    def _on_fad2_notification(self, payload: bytes, conn_gen: int) -> None:
        now_ns = self._clock_fn()
        raw = bytes(payload)
        with self._notification_lock:
            if conn_gen != self._conn_gen:
                return
            self._link_diagnostics.fad2_responses.append(raw.hex())
            self._record_event("fad2_response", payload_hex=raw.hex())
            try:
                resp = decode_fad2_response(raw)
            except ValueError:
                return
            if self._expected_txn_id is None:
                return
            matched = resp.txn_id == self._expected_txn_id or (
                self._pending_query_target_txn is not None
                and resp.txn_id == self._pending_query_target_txn
            )
            if matched and self._received_resp is None:
                self._received_resp = resp
                self._received_resp_host_ns = now_ns
                self._ack_event.set()

    def _enqueue_valid_fad3_locked(self, now_ns: int, count: int, raw: bytes) -> None:
        self._link_diagnostics.ingress_packets += 1
        self._link_diagnostics.ingress_samples_nominal += count
        self._ingress_window.append((now_ns, count))
        cutoff = now_ns - 500_000_000
        while self._ingress_window and self._ingress_window[0][0] < cutoff:
            self._ingress_window.popleft()
        if not self._has_received_first_stream_packet:
            # The fast header check does not validate timestamp deltas. Keep invalid
            # packets in the normal parser/accounting path, but never arm preview.
            try:
                decode_fad3_deltas(raw, count, int.from_bytes(raw[12:20], "big"))
            except ValueError:
                pass
            else:
                self._has_received_first_stream_packet = True
        self._last_packet_mono_ns = now_ns
        try:
            self._packet_queue.put_nowait((now_ns, raw))
            self._queue_timestamps.append(now_ns)
            self._link_diagnostics.notification_enqueued_count += 1
        except queue.Full:
            self._link_diagnostics.notification_overflow_count += 1

    def _on_fad3_notification(self, payload: bytes, conn_gen: int) -> None:
        """Minimal callback: read mono_ns, O(1) V5 header check, meter, enqueue non-blocking."""
        now_ns = self._clock_fn()
        ok, count, stream_id = validate_fad3_header_fast(payload)
        with self._notification_lock:
            if conn_gen != self._conn_gen:
                return
            self._link_diagnostics.fad3_notification_count += 1
            self._link_diagnostics.ingress_bytes += len(payload)
            if len(payload) > self._link_diagnostics.max_notification_bytes:
                self._link_diagnostics.max_notification_bytes = len(payload)
            if not ok:
                self._link_diagnostics.ingress_bad_header_count += 1
                return
            raw = bytes(payload)
            if self._awaiting_start_ack:
                if len(self._early_packets) < BleConstants.EARLY_PACKET_BUFFER_MAX:
                    self._early_packets.append((self._conn_gen, now_ns, count, stream_id, raw))
                    self._link_diagnostics.early_packet_buffered_count += 1
                else:
                    self._link_diagnostics.early_packet_overflow_count += 1
                return
            if not self._accept_fad3:
                self._link_diagnostics.notification_inactive_count += 1
                return
            if self._active_stream_id != 0 and stream_id != self._active_stream_id:
                self._link_diagnostics.wrong_stream_dropped_count += 1
                return
            self._enqueue_valid_fad3_locked(now_ns, count, raw)

    def _on_transport_disconnected(self, conn_gen: int) -> None:
        with self._notification_lock:
            if conn_gen != self._conn_gen:
                return
            self._invalidate_link_locked()
            was_connected = self._connected
            self._conn_gen += 1
            self._link_diagnostics.conn_gen = self._conn_gen
            self._connected = False
            self._accept_fad3 = False
            self._awaiting_start_ack = False
            self._early_packets.clear()
            self._active_stream_id = 0
            self._active_stream_identity = None
            self._link_diagnostics.connected = False
            self._link_diagnostics.phase1_ready = False
            self._link_diagnostics.fad2_subscribed = False
            self._link_diagnostics.fad3_subscribed = False
            self._link_diagnostics.active_stream_id = 0
            self._ack_event.set()
            if not self._manual_disconnect and was_connected:
                self._unexpected_disconnect_pending = True
                self._link_diagnostics.unexpected_disconnect_count += 1
                self._record_event("unexpected_disconnect")
            elif not self._manual_disconnect:
                self._record_event("connection_attempt_disconnected")

    # ------------------------------------------------------------------
    # Serialized V5 Control Plane with Idempotent QUERY_TXN Recovery
    # ------------------------------------------------------------------

    def _alloc_txn_id(self) -> int:
        tid = self._next_txn_id
        self._next_txn_id = 1 if tid >= 0xFFFF else tid + 1
        return tid

    def _wait_for_response(
        self, expected_txn_id: int, deadline_ns: int, *, query_target_txn: int | None = None
    ) -> tuple[V5ControlResponse | None, int]:
        while not self._ack_event.is_set():
            self._check_control_cancelled()
            remaining_s = (deadline_ns - self._clock_fn()) / 1e9
            if remaining_s <= 0.0:
                return None, self._clock_fn()
            if not self._transport.is_connected():
                raise ConnectionError(
                    f"Disconnected while awaiting V5 FAD2 txn={expected_txn_id}"
                )
            if self._uses_custom_sleep:
                self._sleep_fn(min(0.01, remaining_s))
            else:
                self._ack_event.wait(min(0.05, remaining_s))
        self._check_control_cancelled()
        with self._notification_lock:
            return self._received_resp, self._received_resp_host_ns

    def _execute_ctrl_txn(
        self,
        opcode: V5Opcode,
        payload: bytes,
        txn_id: int,
        *,
        timeout_s: float | None = None,
        allow_query_txn: bool = True,
    ) -> tuple[V5ControlResponse, int]:
        """Execute one serialized FAD1->FAD2 transaction; recover dropped ACKs via QUERY_TXN."""
        self._check_control_cancelled()
        base_timeout_s = (
            float(timeout_s)
            if timeout_s is not None
            else self._ble_config.command_timeout_ms / 1000.0
        )
        with self._ctrl_lock:
            deadline = self._clock_fn() + round(base_timeout_s * 1_000_000_000)
            if self._reconnect_deadline_ns is not None:
                deadline = min(deadline, self._reconnect_deadline_ns)
            if self._clock_fn() >= deadline:
                raise TimeoutError(f"No time remaining for V5 {opcode.name} txn={txn_id}")

            with self._notification_lock:
                self._expected_txn_id = txn_id
                self._pending_query_target_txn = None
                self._received_resp = None
                self._ack_event.clear()

            try:
                self._transport.write_fad1(payload)
                self._record_event("v5_cmd_sent", opcode=opcode.name, txn_id=txn_id)
                resp, resp_ns = self._wait_for_response(txn_id, deadline)
            finally:
                with self._notification_lock:
                    self._expected_txn_id = None
                    self._pending_query_target_txn = None

            # If primary FAD2 ACK timed out while link is still up, query firmware txn cache!
            if resp is None and allow_query_txn and self._transport.is_connected():
                with self._notification_lock:
                    self._link_diagnostics.command_ack_timeout_count += 1
                for _ in range(max(1, self._ble_config.query_txn_retries)):
                    q_txn = self._alloc_txn_id()
                    q_payload = encode_query_txn_req(q_txn, txn_id)
                    q_deadline = self._clock_fn() + round(base_timeout_s * 1_000_000_000)
                    if self._reconnect_deadline_ns is not None:
                        q_deadline = min(q_deadline, self._reconnect_deadline_ns)
                    with self._notification_lock:
                        self._expected_txn_id = q_txn
                        self._pending_query_target_txn = txn_id
                        self._received_resp = None
                        self._ack_event.clear()
                        self._link_diagnostics.query_txn_sent_count += 1
                    try:
                        self._transport.write_fad1(q_payload)
                        q_resp, q_ns = self._wait_for_response(
                            q_txn, q_deadline, query_target_txn=txn_id
                        )
                    finally:
                        with self._notification_lock:
                            self._expected_txn_id = None
                            self._pending_query_target_txn = None
                    if q_resp is not None:
                        if isinstance(q_resp, V5ErrorResponse) and q_resp.txn_id == q_txn:
                            # Firmware does not have original txn cached -> never blindly re-run!
                            raise TimeoutError(
                                f"V5 {opcode.name} txn={txn_id} timed out and QUERY_TXN "
                                f"returned {q_resp.err_code.name}"
                            )
                        with self._notification_lock:
                            self._link_diagnostics.query_txn_recovered_count += 1
                        resp, resp_ns = q_resp, q_ns
                        break

            if resp is None:
                if not self._transport.is_connected():
                    raise ConnectionError(f"Disconnected during V5 {opcode.name} txn={txn_id}")
                raise TimeoutError(f"V5 {opcode.name} txn={txn_id} timed out awaiting FAD2")

            if isinstance(resp, V5ErrorResponse):
                with self._notification_lock:
                    self._link_diagnostics.command_rejected_count += 1
                raise BleCommandRejected(resp)

            with self._notification_lock:
                self._link_diagnostics.command_ack_count += 1
            self._record_event("v5_cmd_ack", opcode=opcode.name, txn_id=txn_id)
            return resp, resp_ns

    def read_info_pages(self) -> V5DeviceInfo:
        """Serially read GET_INFO_PAGE(0..2) over FAD1/FAD2."""
        pages: dict[int, bytes] = {}
        for page_id in range(BleConstants.INFO_PAGE_COUNT):
            tid = self._alloc_txn_id()
            resp, _ = self._execute_ctrl_txn(
                V5Opcode.GET_INFO_PAGE, encode_get_info_page_req(tid, page_id), tid
            )
            if not isinstance(resp, V5InfoPageResponse):
                raise RuntimeError(f"Unexpected response to GET_INFO_PAGE({page_id}): {resp!r}")
            pages[resp.page_id] = resp.data
        info = parse_v5_info_pages(pages)
        self._device_info = info
        with self._notification_lock:
            self._link_diagnostics.device_uid_hex = info.device_uid_hex
            self._link_diagnostics.fw_version = info.fw_version_str
        return info

    def send_set_config(
        self,
        *,
        sample_rate_hz: int | None = None,
        fl_code: int | None = None,
        fh_code: int | None = None,
        dsp_flags: int | None = None,
        max_pkt_n: int | None = None,
    ) -> V5SetConfigResponse:
        rate_hz = self._sample_rate_hz if sample_rate_hz is None else sample_rate_hz
        rc = rate_hz_to_v5_code(rate_hz)
        tid = self._alloc_txn_id()
        payload = encode_set_config_req(
            tid,
            rc,
            fl_code=self._ble_config.fl_code if fl_code is None else int(fl_code),
            fh_code=self._ble_config.fh_code if fh_code is None else int(fh_code),
            dsp_flags=self._ble_config.dsp_flags if dsp_flags is None else int(dsp_flags),
            max_pkt_n=self._ble_config.max_pkt_n if max_pkt_n is None else int(max_pkt_n),
        )
        with self._notification_lock:
            conn_gen = self._conn_gen
            self._last_set_config_resp = None
            self._link_diagnostics.set_config_sent_count += 1
        resp, _ = self._execute_ctrl_txn(V5Opcode.SET_CONFIG, payload, tid)
        if not isinstance(resp, V5SetConfigResponse):
            raise RuntimeError(f"Unexpected response to SET_CONFIG: {resp!r}")
        if resp.rate_code != rc:
            raise RuntimeError(
                f"V5 SET_CONFIG effective rate mismatch: requested code={rc} ({rate_hz} Hz), "
                f"got code={resp.rate_code}"
            )
        with self._notification_lock:
            if not self._connected or conn_gen != self._conn_gen:
                raise ConnectionError("BLE disconnected during SET_CONFIG")
            self._active_cfg_ver = resp.cfg_ver
            self._last_set_config_resp = resp
            self._link_diagnostics.active_cfg_ver = resp.cfg_ver
            self._link_diagnostics.last_configured_rate_hz = rate_hz
        return resp

    def send_mark(self, mark_kind: V5MarkKind) -> V5MarkResponse:
        if not self._streaming or self._active_stream_id == 0:
            raise RuntimeError("Cannot send V5 MARK while not streaming")
        tid = self._alloc_txn_id()
        payload = encode_mark_req(tid, self._active_stream_id, mark_kind)
        with self._notification_lock:
            self._link_diagnostics.mark_sent_count += 1
        resp, _ = self._execute_ctrl_txn(V5Opcode.MARK, payload, tid)
        if (
            not isinstance(resp, V5MarkResponse) or resp.status != 0
            or resp.stream_id != self._active_stream_id or resp.mark_kind != mark_kind
        ):
            raise RuntimeError(f"Unexpected response to MARK: {resp!r}")
        return resp

    def send_clock_probe(self) -> V5ClockProbeSample:
        if not self._connected or not self._transport.is_connected():
            raise RuntimeError("Cannot send CLOCK_PROBE when disconnected")
        tid = self._alloc_txn_id()
        payload = encode_clock_probe_req(tid)
        with self._notification_lock:
            self._link_diagnostics.clock_probe_sent_count += 1
        t1_ns = self._clock_fn()
        resp, t4_ns = self._execute_ctrl_txn(V5Opcode.CLOCK_PROBE, payload, tid)
        if not isinstance(resp, V5ClockProbeResponse):
            raise RuntimeError(f"Unexpected response to CLOCK_PROBE: {resp!r}")
        return V5ClockProbeSample(
            txn_id=resp.txn_id,
            t1_host_ns=t1_ns,
            t2_dev_us=resp.t2_us,
            t3_dev_us=resp.t3_us,
            t4_host_ns=t4_ns,
        )

    def get_device_stats(self, stream_id: int | None = None) -> V5DeviceStatsSnapshot:
        """Serially fetch GET_STATS pages 0..2 sharing one atomic snapshot_id."""
        sid = (
            (self._active_stream_id or self._last_stream_id)
            if stream_id is None
            else int(stream_id)
        )
        if sid == 0:
            raise RuntimeError("No active or recently stopped stream_id for GET_STATS")
        pages: dict[int, bytes] = {}
        snap_id = 0
        for page_id in range(BleConstants.STATS_PAGE_COUNT):
            tid = self._alloc_txn_id()
            payload = encode_get_stats_req(tid, sid, snap_id, page_id)
            with self._notification_lock:
                self._link_diagnostics.get_stats_sent_count += 1
            resp, _ = self._execute_ctrl_txn(V5Opcode.GET_STATS, payload, tid)
            if (
                not isinstance(resp, V5GetStatsPageResponse)
                or resp.stream_id != sid or resp.page_id != page_id
            ):
                raise RuntimeError(f"Unexpected response to GET_STATS(page={page_id}): {resp!r}")
            if page_id == 0:
                snap_id = resp.snapshot_id
            elif resp.snapshot_id != snap_id:
                raise RuntimeError(
                    f"GET_STATS snapshot_id mismatch across pages: {snap_id} vs {resp.snapshot_id}"
                )
            pages[resp.page_id] = resp.metrics
        return V5DeviceStatsSnapshot(
            stream_id=sid,
            snapshot_id=snap_id,
            page0=unpack_stats_page0(pages[0]),
            page1=unpack_stats_page1(pages[1]),
            page2=unpack_stats_page2(pages[2]),
        )

    # ------------------------------------------------------------------
    # Phase 1 Connect / Phase 2 Start / Stop / Reconfigure / Disconnect
    # ------------------------------------------------------------------

    def _clear_packet_queue_locked(self) -> int:
        discarded = 0
        while True:
            try:
                self._packet_queue.get_nowait()
                if self._queue_timestamps:
                    self._queue_timestamps.popleft()
                discarded += 1
            except queue.Empty:
                break
        self._queue_timestamps.clear()
        self._link_diagnostics.notification_discarded_count += discarded
        return discarded

    def _perform_phase1_connect(
        self,
        *,
        timeout_s: float | None = None,
        gatt_probe: Callable[[str, int | None], None] | None = None,
        continue_after_probe: bool = False,
    ) -> None:
        """Strict V5 connect: GATT 0xFADE/FAD0 -> Read FAD0 -> Sub FAD2 -> GET_INFO(0..2)."""
        rate_hz_to_v5_code(self._sample_rate_hz)
        self._check_control_cancelled()
        with self._notification_lock:
            self._invalidate_link_locked()
            self._conn_gen += 1
            conn_gen = self._conn_gen
            self._next_txn_id = 1
            self._link_diagnostics.conn_gen = self._conn_gen
            self._link_diagnostics.phase = BleConnectionPhase.CONNECTING
            self._link_diagnostics.requested_services = (BleConstants.SERVICE_UUID_PRIMARY,)

        cached_dev = self._discovered_cache.get(self._device_id)
        raw_dev = cached_dev.raw_device if cached_dev is not None else None

        active_service, mtu = self._transport.connect(
            self._device_id,
            raw_device=raw_dev,
            timeout_s=(
                timeout_s
                if timeout_s is not None
                else self._ble_config.connect_timeout_ms / 1000.0
            ),
            services=(BleConstants.SERVICE_UUID_PRIMARY,),
            disconnect_cb=lambda: self._on_transport_disconnected(conn_gen),
        )

        try:
            self._check_control_cancelled()
            if gatt_probe is not None:
                gatt_probe(active_service, mtu)
                if not continue_after_probe:
                    return

            # 1. Read & validate 0xFAD0 capability summary (zero fallback to legacy firmware!)
            fad0_bytes = self._transport.read_fad0()
            try:
                fad0 = decode_fad0(fad0_bytes)
            except ValueError as exc:
                raise NonV5FirmwareError(
                    f"0xFAD0 能力校验失败（非 1.2.1 V5 固件，禁止回退旧协议）：{exc}"
                ) from exc

            self._fad0_caps = fad0
            eff_mtu = int(mtu) if mtu is not None else fad0.effective_mtu
            with self._notification_lock:
                self._link_diagnostics.active_service_uuid = active_service
                self._link_diagnostics.negotiated_mtu = eff_mtu
                self._link_diagnostics.mtu_observation = self._transport.mtu_details["observation"]
                self._link_diagnostics.mtu_error = self._transport.mtu_details["error"]
                self._link_diagnostics.fad0_proto_ver = fad0.proto_ver
                self._link_diagnostics.fad0_proto_minor = fad0.proto_minor
                self._link_diagnostics.fad0_hw_state = fad0.hw_state
                self._link_diagnostics.fad0_boot_id = fad0.boot_id
                self._link_diagnostics.fad0_ring_capacity = fad0.ring_capacity
                self._link_diagnostics.fad0_default_max_pkt_n = fad0.default_max_pkt_n
                self._link_diagnostics.battery_level = fad0.battery_level
                self._active_cfg_ver = fad0.active_cfg_ver
                self._link_diagnostics.active_cfg_ver = fad0.active_cfg_ver
                if fad0.is_hw_fault:
                    self._link_diagnostics.last_error = (
                        f"Hardware fault reported in FAD0: hw_state=0x{fad0.hw_state:02X}"
                    )

            # 2. Subscribe 0xFAD2 and serially fetch GET_INFO_PAGE(0..2)
            self._transport.subscribe_fad2(
                lambda data: self._on_fad2_notification(data, conn_gen)
            )
            with self._notification_lock:
                self._link_diagnostics.fad2_subscribed = True
            self.read_info_pages()
        except BaseException:
            try:
                self._transport.disconnect()
            except Exception:
                pass
            self._connected = False
            with self._notification_lock:
                self._link_diagnostics.connected = False
                self._link_diagnostics.phase1_ready = False
                self._link_diagnostics.fad2_subscribed = False
                self._link_diagnostics.phase = BleConnectionPhase.IDLE
            raise

        self._check_control_cancelled()
        with self._notification_lock:
            if conn_gen != self._conn_gen:
                raise ConnectionError("BLE disconnected during phase 1")
            self._connected = True
            self._unexpected_disconnect_pending = False
            self._link_diagnostics.connected = True
            self._link_diagnostics.phase1_ready = True
            self._link_diagnostics.phase = BleConnectionPhase.CONNECTED_PHASE1
        self._idle_reconnect_attempt = 0
        self._idle_reconnect_after_ns = 0
        self._record_event("phase1_connected")

    def _perform_phase2_start(self) -> None:
        """Strict V5 start: hw_state guard -> Subscribe FAD3 -> SET_CONFIG -> START_STREAM."""
        if not self._connected or not self._transport.is_connected():
            raise RuntimeError("Cannot start Phase 2 stream before Phase 1 connect()")
        if self._fad0_caps is not None and self._fad0_caps.is_hw_fault:
            raise V5HardwareFaultError(self._fad0_caps.hw_state)

        self._check_control_cancelled()
        eff_mtu = self._link_diagnostics.negotiated_mtu or (
            self._fad0_caps.effective_mtu if self._fad0_caps is not None else 23
        )
        if eff_mtu < BleConstants.FAD3_MIN_MTU:
            raise RuntimeError(
                f"Negotiated ATT MTU {eff_mtu} < minimum V5 MTU {BleConstants.FAD3_MIN_MTU}"
            )

        with self._notification_lock:
            start_conn_gen = self._conn_gen
            self._invalidate_link_locked()
            self._link_diagnostics.phase = BleConnectionPhase.STARTING_PHASE2
            self._clear_packet_queue_locked()
            self._early_packets.clear()

        with self._parser_lock:
            self._parser.begin_clock_epoch(
                "initial_start"
                if self._link_diagnostics.start_stream_sent_count == 0
                else "stream_restart_or_reconnect"
            )

        stage = "FAD3 StartNotify"
        try:
            # 1. FW-08 mandatory: subscribe FAD3 BEFORE SET_CONFIG / START_STREAM
            if not self._link_diagnostics.fad3_subscribed:
                self._transport.subscribe_fad3(
                    lambda data: self._on_fad3_notification(data, start_conn_gen)
                )
                with self._notification_lock:
                    self._link_diagnostics.fad3_subscribed = True

            # 2. SET_CONFIG -> active cfg_ver
            stage = "V5 SET_CONFIG"
            cfg_resp = self.send_set_config(sample_rate_hz=self._sample_rate_hz)

            # 3. Arm early-packet buffer (<= 64 packets, tagged with conn_gen) -> START_STREAM
            stage = "V5 START_STREAM"
            with self._notification_lock:
                if start_conn_gen != self._conn_gen:
                    raise ConnectionError("BLE disconnected before START_STREAM")
                self._early_packets.clear()
                self._awaiting_start_ack = True
                self._link_diagnostics.start_stream_sent_count += 1
            self._stream_start_requested = True

            tid = self._alloc_txn_id()
            start_resp, _ = self._execute_ctrl_txn(
                V5Opcode.START_STREAM,
                encode_start_stream_req(tid, cfg_resp.cfg_ver),
                tid,
            )
            if not isinstance(start_resp, V5StartStreamResponse):
                raise RuntimeError(f"Unexpected response to START_STREAM: {start_resp!r}")

            if not start_resp.stream_id or start_resp.active_cfg_ver != cfg_resp.cfg_ver:
                raise RuntimeError("START_STREAM stream ID or active configuration mismatch")

            # 4. Reconcile early FAD3 packets received before START_STREAM FAD2 ACK
            with self._parser_lock:
                started_epoch_id = self._parser.clock_epoch_id
            started_boot_id = (
                self._fad0_caps.boot_id
                if self._fad0_caps is not None
                else self._link_diagnostics.fad0_boot_id
            )
            started_uid_hex = (
                self._device_info.device_uid_hex
                if self._device_info is not None
                else self._link_diagnostics.device_uid_hex
            )
            started_identity = V5StreamIdentity(
                device_id=self._device_id,
                device_uid_hex=started_uid_hex,
                boot_id=started_boot_id,
                stream_id=start_resp.stream_id,
                conn_gen=start_conn_gen,
                source_epoch_id=started_epoch_id,
                start_t_us=start_resp.start_t_us,
            )
            with self._notification_lock:
                if start_conn_gen != self._conn_gen or not self._connected:
                    raise ConnectionError("BLE disconnected during START_STREAM")
                self._active_stream_id = start_resp.stream_id
                self._last_stream_id = start_resp.stream_id
                self._active_stream_identity = started_identity
                self._epoch_stream_identities[started_epoch_id] = started_identity
                self._effective_n_max = start_resp.eff_n_max
                self._link_diagnostics.active_stream_id = start_resp.stream_id
                self._link_diagnostics.effective_n_max = start_resp.eff_n_max
                self._awaiting_start_ack = False
                self._accept_fad3 = True

                while self._early_packets:
                    pkt_gen, pkt_ns, pkt_count, pkt_sid, pkt_bytes = self._early_packets.popleft()
                    if pkt_gen == start_conn_gen and pkt_sid == start_resp.stream_id:
                        self._link_diagnostics.early_packet_accepted_count += 1
                        self._enqueue_valid_fad3_locked(pkt_ns, pkt_count, pkt_bytes)
                    else:
                        self._link_diagnostics.early_packet_discarded_count += 1
                        self._link_diagnostics.wrong_stream_dropped_count += 1

        except Exception as exc:
            error = f"V5 BLE stream start failed at {stage}: {type(exc).__name__}: {exc}"
            with self._notification_lock:
                self._awaiting_start_ack = False
                self._early_packets.clear()
                self._link_diagnostics.last_error = error
            self._record_event(
                "stream_start_failed", stage=stage, error_type=type(exc).__name__, error=error
            )
            manual_disconnect = self._manual_disconnect
            keep_connection = self._keep_connection
            try:
                self.disconnect()
            except Exception as cleanup_exc:
                self._record_event(
                    "stream_start_cleanup_failed",
                    error=str(cleanup_exc),
                    error_type=type(cleanup_exc).__name__,
                )
            finally:
                if not isinstance(exc, (BleCommandRejected, V5HardwareFaultError)):
                    self._manual_disconnect = manual_disconnect
                    self._keep_connection = keep_connection
            if isinstance(exc, (BleCommandRejected, V5HardwareFaultError)):
                raise
            raise RuntimeError(error) from exc

        self._check_control_cancelled()
        now_ns = self._clock_fn()
        self._stream_start_mono_ns = now_ns
        if self._last_packet_mono_ns < now_ns:
            self._last_packet_mono_ns = now_ns
        with self._notification_lock:
            if start_conn_gen != self._conn_gen or not self._connected:
                raise ConnectionError("BLE disconnected after START_STREAM")
            self._streaming = True
            self._stream_started_mono_ns = host_monotonic_ns()
            self._link_diagnostics.phase2_streaming = True
            self._link_diagnostics.phase = BleConnectionPhase.STREAMING
        self._record_event("phase2_started", stream_id=self._active_stream_id)

    def connect(
        self,
        *,
        gatt_probe: Callable[[str, int | None], None] | None = None,
        continue_after_probe: bool = False,
    ) -> None:
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        self._manual_disconnect = False
        self._perform_phase1_connect(
            gatt_probe=gatt_probe, continue_after_probe=continue_after_probe
        )
        self._keep_connection = gatt_probe is None or continue_after_probe

    def start_stream(self) -> None:
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        if not self._connected:
            raise RuntimeError("Cannot start_stream() before connect()")
        self._perform_phase2_start()

    def stop_stream(self, *, drain_timeout_ms: int | None = None) -> V5StopStreamResponse | None:
        """Send V5 STOP_STREAM(stream_id, drain_timeout_ms) while keeping persistent GATT link."""
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        if not self._streaming and not self._stream_start_requested:
            return None

        stop_resp: V5StopStreamResponse | None = None
        drain_ms = (
            self._ble_config.drain_timeout_ms
            if drain_timeout_ms is None
            else min(2000, max(0, int(drain_timeout_ms)))
        )
        with self._notification_lock:
            expected_sid = self._active_stream_id
            started_identity = self._active_stream_identity
            stop_conn_gen = self._conn_gen
            stop_boot_id = (
                self._fad0_caps.boot_id
                if self._fad0_caps is not None
                else self._link_diagnostics.fad0_boot_id
            )
            stop_uid_hex = (
                self._device_info.device_uid_hex
                if self._device_info is not None
                else self._link_diagnostics.device_uid_hex
            )
            was_connected = bool(self._connected and self._transport.is_connected())
        with self._parser_lock:
            stop_source_epoch = (
                started_identity.source_epoch_id
                if started_identity is not None
                else self._parser.clock_epoch_id
            )
        response_status = "not_requested"
        try:
            if was_connected and expected_sid != 0:
                tid = self._alloc_txn_id()
                payload = encode_stop_stream_req(tid, expected_sid, drain_ms)
                with self._notification_lock:
                    self._link_diagnostics.stop_stream_sent_count += 1
                    self._link_diagnostics.stop_response_status = "pending"
                response_status = "pending"
                try:
                    resp, _ = self._execute_ctrl_txn(
                        V5Opcode.STOP_STREAM,
                        payload,
                        tid,
                        timeout_s=max(
                            self._ble_config.command_timeout_ms / 1000.0,
                            drain_ms / 1000.0 + 1.0,
                        ),
                    )
                    if isinstance(resp, V5StopStreamResponse):
                        stop_resp = resp
                        with self._notification_lock:
                            self._link_diagnostics.last_stop_stream_id = resp.stream_id
                            self._link_diagnostics.last_stop_end_slot = resp.end_slot
                            self._link_diagnostics.last_stop_drained_flag = resp.drained_flag
                            if resp.stream_id != expected_sid:
                                self._link_diagnostics.stop_response_status = "stream_mismatch"
                                response_status = "stream_mismatch"
                            else:
                                self._link_diagnostics.stop_ack_count += 1
                                self._link_diagnostics.stop_response_status = "acknowledged"
                                response_status = "acknowledged"
                except TimeoutError:
                    with self._notification_lock:
                        self._link_diagnostics.stop_ack_timeout_count += 1
                        self._link_diagnostics.stop_response_status = "timeout"
                    response_status = "timeout"
                except BleCommandRejected:
                    with self._notification_lock:
                        self._link_diagnostics.stop_rejected_count += 1
                        self._link_diagnostics.stop_response_status = "rejected"
                    response_status = "rejected"
                except Exception:
                    with self._notification_lock:
                        self._link_diagnostics.stop_response_status = "write_failed"
                    response_status = "write_failed"
                    raise
            else:
                with self._notification_lock:
                    self._link_diagnostics.stop_response_status = "disconnected_before_write"
                response_status = "disconnected_before_write"
        finally:
            with self._notification_lock:
                disconnected_during_stop = was_connected and (
                    not self._connected
                    or not self._transport.is_connected()
                    or self._conn_gen != stop_conn_gen
                )
                self._last_stop_response = stop_resp
                self._last_stop_context = V5StopStreamContext(
                    device_id=self._device_id,
                    device_uid_hex=stop_uid_hex,
                    boot_id=stop_boot_id,
                    conn_gen=stop_conn_gen,
                    source_epoch_id=stop_source_epoch,
                    requested_stream_id=expected_sid,
                    response=stop_resp,
                    response_status=response_status,
                    was_connected=was_connected,
                    disconnected_during_stop=disconnected_during_stop,
                    started_identity=started_identity,
                )
                self._accept_fad3 = False
                self._awaiting_start_ack = False
                self._early_packets.clear()
                self._active_stream_id = 0
                self._active_stream_identity = None
                self._link_diagnostics.active_stream_id = 0
                self._has_received_first_stream_packet = False
                self._stream_started_mono_ns = None
                self._link_diagnostics.phase2_streaming = False
                self._link_diagnostics.phase = (
                    BleConnectionPhase.CONNECTED_PHASE1
                    if self._connected
                    else BleConnectionPhase.IDLE
                )
            self._stream_start_requested = False
            self._streaming = False
        return stop_resp

    def reconfigure_stream_parameters(
        self, *, sample_rate_hz: int, tick_unit: str = "us"
    ) -> None:
        resolved_rate = validate_sample_rate_hz(sample_rate_hz)
        rate_hz_to_v5_code(resolved_rate)  # Reject before stopping the old stream.
        if tick_unit != "us":
            raise ValueError(f"V5 protocol requires tick_unit='us', got {tick_unit!r}")
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        if self._streaming or self._stream_start_requested:
            self.stop_stream()
        with self._notification_lock:
            self._clear_packet_queue_locked()
            self._invalidate_link_locked()
            self._sample_rate_hz = resolved_rate
            self._ble_config = replace(
                self._ble_config, sampling_rate=resolved_rate, tick_unit="us"
            )
            with self._parser_lock:
                self._parser = EmgPacketParser(
                    source_kind=self._source_kind,
                    device_id=self._device_id,
                    sample_rate_hz=self._sample_rate_hz,
                    tick_unit="us",
                )

    @property
    def clock_epoch_id(self) -> int:
        return self._parser.clock_epoch_id

    def clock_mono_ns(self) -> int:
        return self._clock_fn()

    def begin_recording_metrics(self) -> None:
        """Reset session-local metrics without discarding in-flight MARK notifications."""
        self._dequeue_lag = LatencyDistribution()
        with self._parser_lock:
            self._parser.reset(preserve_protocol=True)

    def reset_stream_session_boundary(self) -> StreamSessionBoundary:
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        packets: list[tuple[int, bytes]] = []
        now_ns = self._clock_fn()
        with self._notification_lock:
            while True:
                try:
                    packets.append(self._packet_queue.get_nowait())
                    if self._queue_timestamps:
                        self._queue_timestamps.popleft()
                    self._link_diagnostics.notification_discarded_count += 1
                except queue.Empty:
                    break
            self._queue_timestamps.clear()
            self._stream_start_mono_ns = now_ns
            self._last_packet_mono_ns = now_ns
        with self._parser_lock:
            boundary = self._parser.parse_packets_to_batch(packets)
            epoch = self._parser.clock_epoch_id
            self._parser.reset(preserve_protocol=True)
        self._record_event("session_boundary_from_preview", discarded_packets=len(packets))
        return StreamSessionBoundary(boundary, epoch)

    def disconnect(self) -> None:
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        self._manual_disconnect = True
        self._keep_connection = False
        self._idle_reconnect_attempt = 0
        self._idle_reconnect_after_ns = 0
        self._unexpected_disconnect_pending = False
        if self._streaming or self._stream_start_requested:
            try:
                self.stop_stream()
            except Exception as exc:
                self._record_event(
                    "stop_during_disconnect_failed",
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
                self._streaming = False
                with self._notification_lock:
                    self._link_diagnostics.phase2_streaming = False
                    self._link_diagnostics.fad3_subscribed = False

        with self._notification_lock:
            self._conn_gen += 1
            self._link_diagnostics.conn_gen = self._conn_gen
            self._invalidate_link_locked()
            self._link_diagnostics.phase = BleConnectionPhase.DISCONNECTING
        try:
            self._transport.unsubscribe_fad2()
        except Exception:
            pass
        self._transport.disconnect()

        self._connected = False
        self._stream_start_requested = False
        with self._notification_lock:
            self._accept_fad3 = False
            self._awaiting_start_ack = False
            self._early_packets.clear()
            self._active_stream_id = 0
            self._active_stream_identity = None
            self._link_diagnostics.connected = False
            self._link_diagnostics.phase1_ready = False
            self._link_diagnostics.fad2_subscribed = False
            self._link_diagnostics.fad3_subscribed = False
            self._link_diagnostics.active_stream_id = 0
            self._link_diagnostics.phase = BleConnectionPhase.IDLE

    # ------------------------------------------------------------------
    # Reconnect & Watchdog Recovery
    # ------------------------------------------------------------------

    def maintain_connection(self) -> None:
        if self._background_control and threading.current_thread() is not self._control_thread:
            self._poll_control()
            if self._streaming or self._manual_disconnect or not self._keep_connection:
                return
            if not (self._connected and not self._unexpected_disconnect_pending):
                if self._clock_fn() >= self._idle_reconnect_after_ns:
                    self._schedule_control("reconnect", self.maintain_connection)
            return
        self._check_control_cancelled()
        if self._streaming or self._manual_disconnect or not self._keep_connection:
            return
        now_ns = self._clock_fn()
        if (
            self._connected
            and self._transport.is_connected()
            and not self._unexpected_disconnect_pending
        ):
            return
        if now_ns < self._idle_reconnect_after_ns:
            return
        self._prepare_reconnect()
        if not self._enable_auto_reconnect:
            self._keep_connection = False
            with self._notification_lock:
                self._link_diagnostics.phase = BleConnectionPhase.IDLE
            return
        self._idle_reconnect_attempt += 1
        with self._notification_lock:
            self._link_diagnostics.reconnect_attempt_count += 1
        self._record_event(
            "reconnect_attempt", attempt=self._idle_reconnect_attempt, delay_ms=0, scope="idle"
        )
        if self._reconnect_once(recover_phase2=False, scan_timeout_s=1.0):
            return
        delay_ms = calculate_reconnect_backoff_ms(
            self._idle_reconnect_attempt,
            base_ms=self._ble_config.reconnect_backoff_base_ms,
            max_ms=self._ble_config.reconnect_backoff_max_ms,
        )
        self._idle_reconnect_after_ns = self._clock_fn() + delay_ms * 1_000_000
        with self._notification_lock:
            self._link_diagnostics.last_reconnect_delay_ms = delay_ms
            self._link_diagnostics.reconnect_backoff_delays_ms.append(delay_ms)

    def set_reconnect_deadline(self, deadline_ns: int | None) -> None:
        self._reconnect_deadline_ns = deadline_ns

    def _reconnect_timeout(self, maximum_s: float) -> float:
        self._check_control_cancelled()
        if self._reconnect_deadline_ns is None:
            return maximum_s
        remaining = (self._reconnect_deadline_ns - self._clock_fn()) / 1e9
        if remaining <= 0:
            raise TimeoutError("Reconnect observation window expired")
        return min(maximum_s, remaining)

    def _prepare_reconnect(self) -> None:
        self._check_control_cancelled()
        with self._notification_lock:
            self._invalidate_link_locked()
            self._link_diagnostics.phase = BleConnectionPhase.RECONNECTING
            self._accept_fad3 = False
            self._awaiting_start_ack = False
            self._early_packets.clear()
            self._link_diagnostics.fad3_subscribed = False
        self._connected = False
        try:
            self._transport.disconnect()
        except Exception:
            pass
        with self._notification_lock:
            self._link_diagnostics.connected = False
            self._link_diagnostics.phase1_ready = False
            self._link_diagnostics.fad2_subscribed = False
        self._unexpected_disconnect_pending = False
        self._discovered_cache.pop(self._device_id, None)

    def _reconnect_once(self, *, recover_phase2: bool, scan_timeout_s: float) -> bool:
        stage = "rediscovery"
        try:
            self._discovered_cache.pop(self._device_id, None)
            devices = self._transport.scan_devices(
                self._reconnect_timeout(scan_timeout_s),
                device_id=self._device_id,
                on_event=lambda name, details: self._record_event(f"reconnect_{name}", **details),
                stop_event=self._control_cancel if self._background_control else None,
            )
            self._check_control_cancelled()
            found = next((d for d in devices if d.device_id == self._device_id), None)
            if found is None:
                raise ConnectionError("Target has not resumed advertising during rediscovery")
            self.cache_discovered_device(found)
            stage = "phase1"
            self._perform_phase1_connect(
                timeout_s=self._reconnect_timeout(self._ble_config.connect_timeout_ms / 1000.0)
            )
            if recover_phase2:
                self._reconnect_timeout(self._ble_config.handshake_timeout_ms / 1000.0)
                stage = "phase2"
                self._perform_phase2_start()
            with self._notification_lock:
                self._link_diagnostics.reconnect_success_count += 1
                self._link_diagnostics.last_error = None
            self._record_event("reconnect_succeeded", recovered_stream=recover_phase2)
            return True
        except Exception as exc:
            with self._notification_lock:
                self._link_diagnostics.reconnect_failure_count += 1
                self._link_diagnostics.last_error = str(exc)
            try:
                self._transport.disconnect()
            except Exception:
                pass
            self._connected = False
            with self._notification_lock:
                self._link_diagnostics.connected = False
                self._link_diagnostics.phase1_ready = False
                self._link_diagnostics.fad2_subscribed = False
                self._link_diagnostics.fad3_subscribed = False
                self._link_diagnostics.phase2_streaming = False
            self._record_event("reconnect_failed", stage=stage, error=str(exc))
            if isinstance(exc, (BleCommandRejected, NonV5FirmwareError, V5HardwareFaultError)):
                self._keep_connection = False
                self._manual_disconnect = True
                self._streaming = False
                self._stream_start_requested = False
                with self._notification_lock:
                    self._link_diagnostics.phase = BleConnectionPhase.IDLE
                raise
            return False

    def _attempt_auto_reconnect(self, *, recover_phase2: bool) -> bool:
        if self._background_control and threading.current_thread() is not self._control_thread:
            if self.control_busy:
                return False
            with self._notification_lock:
                self._accept_fad3 = False
                if not self._packet_queue.empty():
                    return False
            self._schedule_control(
                "reconnect",
                lambda: self._attempt_auto_reconnect(recover_phase2=recover_phase2),
            )
            return False
        self._prepare_reconnect()
        attempt = 0
        while self._reconnect_deadline_ns is not None or attempt < self._max_reconnect_attempts:
            self._check_control_cancelled()
            attempt += 1
            delay_ms = calculate_reconnect_backoff_ms(
                attempt,
                base_ms=self._ble_config.reconnect_backoff_base_ms,
                max_ms=self._ble_config.reconnect_backoff_max_ms,
            )
            if self._reconnect_deadline_ns is not None:
                remaining_s = (self._reconnect_deadline_ns - self._clock_fn()) / 1e9
                if remaining_s <= delay_ms / 1000.0:
                    self._control_sleep(max(0.0, remaining_s))
                    break
            with self._notification_lock:
                self._link_diagnostics.reconnect_attempt_count += 1
                self._link_diagnostics.last_reconnect_delay_ms = delay_ms
                self._link_diagnostics.reconnect_backoff_delays_ms.append(delay_ms)
            self._record_event("reconnect_attempt", attempt=attempt, delay_ms=delay_ms)
            self._control_sleep(delay_ms / 1000.0)
            if self._reconnect_once(
                recover_phase2=recover_phase2,
                scan_timeout_s=self._ble_config.scan_timeout_ms / 1000.0,
            ):
                return True

        with self._notification_lock:
            self._link_diagnostics.phase = BleConnectionPhase.IDLE
        if recover_phase2 and self._keep_connection and not self._manual_disconnect:
            self._streaming = True
        return False

    # ------------------------------------------------------------------
    # Packet Queue Drain & Read Batch
    # ------------------------------------------------------------------

    def _drain_pending_packets(
        self, timeout_s: float, max_packets: int | None = None
    ) -> list[tuple[int, bytes]]:
        packets: list[tuple[int, bytes]] = []
        try:
            packets.append(self._packet_queue.get_nowait())
        except queue.Empty:
            if timeout_s > 0.0:
                if self._uses_custom_sleep:
                    self._sleep_fn(timeout_s)
                    try:
                        packets.append(self._packet_queue.get_nowait())
                    except queue.Empty:
                        return []
                else:
                    try:
                        packets.append(self._packet_queue.get(timeout=timeout_s))
                    except queue.Empty:
                        return []
            else:
                return []

        limit = (
            self._max_packets_per_read
            if max_packets is None
            else min(self._max_packets_per_read, max_packets)
        )
        while len(packets) < limit:
            try:
                packets.append(self._packet_queue.get_nowait())
            except queue.Empty:
                break
        dequeued_ns = self._clock_fn()
        for recv_ns, _ in packets:
            self._dequeue_lag.observe(max(0, dequeued_ns - recv_ns) / 1e6)
        with self._notification_lock:
            self._link_diagnostics.notification_dequeued_count += len(packets)
            for _ in range(len(packets)):
                if self._queue_timestamps:
                    self._queue_timestamps.popleft()
        return packets

    def drain_buffered_batch(self, max_packets: int | None = None) -> EmgBatch | None:
        return self._decode_packets(self._drain_pending_packets(0.0, max_packets))

    def _decode_packets(self, packets: list[tuple[int, bytes]]) -> EmgBatch | None:
        if not packets:
            return None
        if self._packet_observer is not None:
            for pkt_ns, raw_bytes in packets:
                self._packet_observer(pkt_ns, raw_bytes)
        with self._parser_lock:
            return self._parser.parse_packets_to_batch(packets)

    def read_batch(self, timeout_s: float = 0.05) -> EmgBatch | None:
        if self._background_control:
            self._poll_control()
            if self._control_kind == "reconnect":
                self._control_cancel.wait(max(0.0, timeout_s))
                return None
        if not self._streaming:
            raise RuntimeError("BleakEmgSource must be streaming before read_batch()")

        if self._unexpected_disconnect_pending or not self._transport.is_connected():
            buffered = self._drain_pending_packets(0.0)
            if buffered:
                return self._decode_packets(buffered)
            self._unexpected_disconnect_pending = False
            if self._enable_auto_reconnect and not self._manual_disconnect:
                recovered = self._attempt_auto_reconnect(recover_phase2=True)
                if not recovered:
                    return None
            else:
                return None

        packets = self._drain_pending_packets(timeout_s)
        if not packets:
            now_ns = self._clock_fn()
            anchor_ns = (
                self._last_packet_mono_ns
                if self._last_packet_mono_ns > 0
                else self._stream_start_mono_ns
            )
            stall_timeout_ns = int(self._ble_config.stall_timeout_ms) * 1_000_000
            if anchor_ns > 0 and (now_ns - anchor_ns) >= stall_timeout_ns:
                with self._notification_lock:
                    self._link_diagnostics.watchdog_trigger_count += 1
                if self._enable_auto_reconnect and not self._manual_disconnect:
                    recovered = self._attempt_auto_reconnect(recover_phase2=True)
                    if recovered:
                        packets = self._drain_pending_packets(0.0)
                else:
                    self._transport.disconnect()
                    self._connected = False
                    with self._notification_lock:
                        self._link_diagnostics.connected = False
            if not packets:
                return None

        return self._decode_packets(packets)
