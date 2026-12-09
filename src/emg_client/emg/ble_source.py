"""Cross-platform BleakEmgSource with 2-phase GATT handshake, persistent link, and watchdog."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from enum import StrEnum
from typing import Any

from emg_client.emg.contracts import (
    BleConstants,
    BleDeviceConfig,
    BleGattCommandBuilder,
    EmgBatch,
    EmgSourceKind,
    EmgStreamDiagnostics,
    validate_sample_rate_hz,
)
from emg_client.emg.parser import EmgPacketParser, SegmentInput, encode_fad3_packet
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


class BleCommandRejected(RuntimeError):
    """A matching device reply explicitly rejected a command, rather than a link timeout."""

    def __init__(self, response: dict[str, Any]) -> None:
        self.response = dict(response)
        super().__init__(
            f"FAD2 rejected cmd={response.get('cmd')} req={response.get('req')}: {response}"
        )


class BleConnectionPhase(StrEnum):
    """Lifecycle phases for the two-phase wristband2 BLE GATT protocol."""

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
        has_target_svc = any(
            u in (BleConstants.SERVICE_UUID_PRIMARY, BleConstants.SERVICE_UUID_ALTERNATE)
            for u in normalized_uuids
        )
        object.__setattr__(self, "device_id", normalized_id)
        object.__setattr__(self, "service_uuids", normalized_uuids)
        object.__setattr__(
            self,
            "matched_by_service",
            bool(self.matched_by_service or has_target_svc),
        )

    def scan_record(self) -> dict[str, Any]:
        """Serializable identity fields, without copying the native BLEDevice handle."""
        return {
            "device_id": self.device_id, "name": self.name, "rssi": self.rssi,
            "service_uuids": list(self.service_uuids),
            "matched_by_service": self.matched_by_service,
        }


@dataclass(slots=True)
class BleLinkDiagnostics:
    """Mutable diagnostics for BLE discovery, 2-phase handshake, heartbeats, and reconnects."""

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
    fad2_subscribed: bool = False
    fad3_subscribed: bool = False
    cmd8_config_sent_count: int = 0
    cmd3_start_sent_count: int = 0
    cmd4_heartbeat_sent_count: int = 0
    cmd5_stop_sent_count: int = 0
    cmd7_load_config_sent_count: int = 0
    last_cmd8_sampling_rate: int | None = None
    fad2_responses: list[str] = field(default_factory=list)
    fad3_notification_count: int = 0
    max_notification_bytes: int = 0
    notification_enqueued_count: int = 0
    notification_dequeued_count: int = 0
    notification_overflow_count: int = 0
    notification_discarded_count: int = 0
    notification_inactive_count: int = 0
    command_ack_count: int = 0
    command_ack_timeout_count: int = 0
    command_rejected_count: int = 0
    heartbeat_ack_count: int = 0
    heartbeat_ack_timeout_count: int = 0
    heartbeat_rejected_count: int = 0
    stop_ack_count: int = 0
    stop_ack_timeout_count: int = 0
    stop_rejected_count: int = 0
    stop_response_status: str = "not_requested"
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
            payload = {f.name: getattr(self, f.name) for f in fields(self)
                       if f.name not in histories}
            payload = {k: v[:1024] if isinstance(v, str) else v for k, v in payload.items()}
            for name in histories:
                values = getattr(self, name)
                payload[name + "_count"] = len(values)
                # Bound both the number and byte length of device supplied strings.
                payload[name + "_recent"] = [v[:256] if isinstance(v, str) else v
                                               for v in values[-4:]]
        payload["phase"] = self.phase.value
        return payload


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
    """Filter and prioritize BLE scan results by FADE > FADD > device_name (REQ-002 / Exp 01)."""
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
        has_alternate = BleConstants.SERVICE_UUID_ALTERNATE in uuids
        matches_service = has_primary or has_alternate or item.matched_by_service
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
            matched_svc = existing.matched_by_service or normalized_item.matched_by_service
            deduped[norm_id] = BleDiscoveredDevice(
                device_id=norm_id,
                name=normalized_item.name or existing.name,
                rssi=best_rssi,
                service_uuids=merged_uuids,
                matched_by_service=matched_svc,
                raw_device=normalized_item.raw_device or existing.raw_device,
            )

    def _sort_key(dev: BleDiscoveredDevice) -> tuple[int, int, str]:
        if BleConstants.SERVICE_UUID_PRIMARY in dev.service_uuids:
            priority = 0
        elif BleConstants.SERVICE_UUID_ALTERNATE in dev.service_uuids or dev.matched_by_service:
            priority = 1
        else:
            priority = 2
        rssi_score = -(dev.rssi if dev.rssi is not None else -999)
        return (priority, rssi_score, dev.device_id)

    return sorted(deduped.values(), key=_sort_key)


class BleGattTransport(ABC):
    """Injectable GATT client transport interface for BleakEmgSource."""

    diagnostic_callback: Callable[[str, dict[str, Any]], None] | None = None

    def _diagnostic_event(self, name: str, **details: Any) -> None:
        if self.diagnostic_callback is not None:
            self.diagnostic_callback(name, details)

    def read_gatt_probe(self, timeout_s: float = 3.0) -> dict[str, Any] | None:
        """Optional fresh read for acceptance; unsupported transports provide no evidence."""
        return None

    @abstractmethod
    def discover(self, timeout_s: float) -> list[BleDiscoveredDevice]:
        """Scan for nearby BLE devices and return raw discovered descriptors."""

    def find_device(self, device_id: str, timeout_s: float) -> BleDiscoveredDevice | None:
        """Find an exact target; transports may stop scanning at its first advertisement."""
        target = normalize_ble_device_id(device_id)
        return next((d for d in self.discover(timeout_s) if d.device_id == target), None)

    def scan_devices(
        self, timeout_s: float, *, device_id: str | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[BleDiscoveredDevice]:
        """Snapshot fallback for injected transports; native scanning overrides readiness/events."""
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
            emit("scan_finished", {"raw_devices": [d.scan_record() for d in devices],
                                   "advertisement_count": len(devices), "invalid_id_count": 0})

    def cancel_pending(self) -> None:
        """Request cancellation of in-flight I/O; the caller still waits for settlement."""
        return None

    def close(self) -> None:
        """Release this transport after its final use."""
        self.disconnect()

    @property
    def mtu_details(self) -> dict[str, Any]:
        return {"observation": "transport_reported", "error": None}

    @property
    def async_errors(self) -> list[str]:
        return []

    @property
    def connection_events(self) -> list[dict[str, Any]]:
        """Bounded native connection evidence, when provided by the backend."""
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
        """Connect to device, validate FADE/FADD service, and return (active_service_uuid, mtu)."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the underlying BLE GATT connection."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the GATT transport is currently connected."""

    @abstractmethod
    def subscribe_fad2(self, callback: Callable[[bytes], None]) -> None:
        """Enable notifications on CHAR_RESP_NOTIFY (FAD2)."""

    @abstractmethod
    def unsubscribe_fad2(self) -> None:
        """Disable notifications on CHAR_RESP_NOTIFY (FAD2)."""

    @abstractmethod
    def subscribe_fad3(self, callback: Callable[[bytes], None]) -> None:
        """Enable notifications on CHAR_EMG_NOTIFY (FAD3)."""

    @abstractmethod
    def unsubscribe_fad3(self) -> None:
        """Disable notifications on CHAR_EMG_NOTIFY (FAD3)."""

    @abstractmethod
    def write_fad1(self, payload: bytes, *, response: bool = False) -> None:
        """Write UTF-8 JSON command bytes to CHAR_CMD_WRITE (FAD1)."""

    @abstractmethod
    def read_battery_level(self) -> int | None:
        """Read optional battery level percentage (0..100) from CHAR_BATTERY_LEVEL (0x2a19)."""


class BleakGattTransport(BleGattTransport):
    """Real `bleak`-backed cross-platform GATT transport (BlueZ / WinRT / CoreBluetooth)."""

    def __init__(self, ble_adapter: BleAdapter | None = None, *,
                 bluez_adapter: str | None = None) -> None:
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
            self._connection_events.append({
                "event": name, "host_mono_ns": host_monotonic_ns(),
                "wall_time_ns": time.time_ns(), **details,
            })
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
        # D-Bus can fail an unawaited internal Future outside connect()/disconnect().
        # Preserve it in the run evidence as well as the backend log.
        self._record_backend_error(context.get("message", "Async BLE error"),
                                   context.get("exception"))

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and self._loop.is_running():
                return self._loop
            loop = asyncio.new_event_loop()
            loop.set_exception_handler(self._on_loop_error)
            thread = threading.Thread(
                target=loop.run_forever,
                name="bleak-gatt-loop",
                daemon=True,
            )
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
            # Timeout and Ctrl+C must not leave a scanner/connection running in the loop.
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
        return next((d for d in self.scan_devices(timeout_s, device_id=target)
                     if d.device_id == target), None)

    def discover(self, timeout_s: float) -> list[BleDiscoveredDevice]:
        return self.scan_devices(timeout_s)

    def scan_devices(
        self, timeout_s: float, *, device_id: str | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> list[BleDiscoveredDevice]:
        """Retain every observed identity across partial updates and BlueZ device removals."""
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
                    "name": local_name or device_name or "unknown", "valid_id": valid_id,
                    "local_name": local_name, "device_name": device_name, "rssi": rssi,
                    "service_uuids": list(service_uuids),
                    "manufacturer_data": {
                        str(k): bytes(v).hex()
                        for k, v in (getattr(adv_data, "manufacturer_data", {}) or {}).items()
                    },
                    "service_data": {str(k): bytes(v).hex() for k, v in
                                     (getattr(adv_data, "service_data", {}) or {}).items()},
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
                        name=(local_name or device_name
                              or (previous.name if previous else "unknown")),
                        rssi=rssi, raw_device=ble_dev,
                        service_uuids=tuple(dict.fromkeys((
                            *(previous.service_uuids if previous else ()), *service_uuids,
                        ))),
                    )
                    row["merged_device"] = observed[key].scan_record()
                else:
                    invalid_id_count += 1
                emit("scan_advertisement", row)
                if valid_id and target == row["device_id"]:
                    finished.set()

            emit("scan_requested", {"timeout_s": timeout_s, "device_id": target,
                                    "backend": self._ble_adapter.backend_name()})
            backend_args = (
                {"bluez": {"adapter": self._bluez_adapter}} if self._bluez_adapter else {}
            )
            scanner = BleakScanner(detection_callback=on_detection, scanning_mode="active",
                                   **backend_args)
            try:
                await scanner.start()
                emit("scan_ready", {"scanning_mode": "active",
                                    "backend": self._ble_adapter.backend_name(),
                                    "controller": self._bluez_adapter or "system_default"})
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
                    emit("scan_finished", {
                        "raw_devices": [d.scan_record() for d in observed.values()],
                        "advertisement_count": advertisement_count,
                        "invalid_id_count": invalid_id_count,
                    })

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
        requested_services = list(services) if services else [
            BleConstants.SERVICE_UUID_PRIMARY,
            BleConstants.SERVICE_UUID_ALTERNATE,
        ]

        async def _do_connect() -> tuple[str, int | None]:
            with self._connection_events_lock:
                self._connection_events.clear()
            ready = False

            def _on_disconnected(disconnected_client: Any) -> None:
                nonlocal ready
                if disconnected_client is not self._client:
                    logger.debug("Ignoring inactive client's disconnect: %s", device_id)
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
                logger.debug("GATT connect/services begin: %s", device_id)
                details = getattr(raw_device, "details", None)
                self._diagnostic_event(
                    "native_connect_started", device_id=device_id,
                    timeout_s=timeout_s, services=requested_services,
                    controller=self._bluez_adapter,
                    descriptor_path=details.get("path") if isinstance(details, dict) else None,
                )
                await client.connect()
                self._diagnostic_event("native_connect_finished")
                logger.debug("GATT services resolved: %s", device_id)

                # Resolve FADE primary vs FADD alternate service
                active_service: str | None = None
                gatt_services = getattr(client, "services", None)
                if gatt_services is not None:
                    if gatt_services.get_service(BleConstants.SERVICE_UUID_PRIMARY) is not None:
                        active_service = BleConstants.SERVICE_UUID_PRIMARY
                    elif gatt_services.get_service(BleConstants.SERVICE_UUID_ALTERNATE) is not None:
                        active_service = BleConstants.SERVICE_UUID_ALTERNATE
                    else:
                        raise RuntimeError(
                            f"Device {device_id} does not expose FADE or FADD wristband service"
                        )
                else:
                    active_service = BleConstants.SERVICE_UUID_PRIMARY

                self._mtu_details = {"observation": "not_observed", "error": None}
                self._diagnostic_event("mtu_started", timeout_s=3.0)
                if self._ble_adapter.platform == HostPlatform.LINUX:
                    # Query the actual MTU before notify; this does not request a particular MTU.
                    acquire = getattr(getattr(client, "_backend", None), "_acquire_mtu", None)
                    if acquire is None:
                        self._mtu_details["error"] = "BlueZ MTU acquisition unavailable"
                        self._diagnostic_event("mtu_finished", mtu=None, **self._mtu_details)
                        ready = True
                        return active_service, None
                    try:
                        await asyncio.wait_for(acquire(), timeout=3.0)
                    except Exception as exc:
                        self._mtu_details["error"] = f"{type(exc).__name__}: {exc}"
                        self._diagnostic_event("mtu_finished", mtu=None, **self._mtu_details)
                        ready = True
                        return active_service, None
                    self._mtu_details["observation"] = "bluez_acquired"
                else:
                    self._mtu_details["observation"] = "backend_reported"
                mtu = int(client.mtu_size)
                self._diagnostic_event("mtu_finished", mtu=mtu, **self._mtu_details)
                ready = True
                return active_service, mtu
            except BaseException as exc:
                self._diagnostic_event("native_connect_failed", error_type=type(exc).__name__,
                                       error=str(exc))
                logger.debug("GATT connection failed: %s", device_id, exc_info=True)
                # Detach before cleanup: neither a late callback nor a cleanup error may
                # overwrite another client or hide the original service-discovery failure.
                if self._client is client:
                    self._client = None
                try:
                    self._diagnostic_event("native_disconnect_requested", reason="connect_failed")
                    await asyncio.wait_for(client.disconnect(), timeout=5.0)
                except Exception as exc:
                    self._record_backend_error("Failed connection cleanup", exc)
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
        """Release the worker-owned asyncio loop after the final disconnect."""
        self.disconnect()

        async def cancel_pending() -> None:
            pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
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
                return int(raw[0]) & 0xFF
        except Exception:
            return None
        return None

    def read_gatt_probe(self, timeout_s: float = 3.0) -> dict[str, Any] | None:
        client = self._client
        if client is None or not client.is_connected:
            raise ConnectionError("GATT disconnected before fresh read")

        async def read():
            services = client.services
            characteristic = services.get_characteristic(BleConstants.CHAR_BATTERY_LEVEL)
            if characteristic is None and self._ble_adapter.platform == HostPlatform.LINUX:
                from bleak.backends.bluezdbus.manager import get_global_bluez_manager

                # Bleak 3.1 filters the collection to FADE/FADD. Build metadata from
                # already resolved BlueZ objects without changing the connect filter.
                manager = await get_global_bluez_manager()
                services = await manager.get_services(client._backend._device_path, False, None)
                characteristic = services.get_characteristic(BleConstants.CHAR_BATTERY_LEVEL)
            if characteristic is None or "read" not in characteristic.properties:
                return None
            # Explicitly call ReadValue, never the BlueZ Value cache. Errors propagate.
            raw = await client.read_gatt_char(characteristic, use_cached=False)
            return {"uuid": characteristic.uuid, "handle": characteristic.handle,
                    "handle_scope": "backend characteristic; HCI value handle may differ",
                    "value_hex": bytes(raw).hex(), "use_cached": False}

        return self._run_coro(read(), timeout_s=timeout_s)


class SimulatedBleGattTransport(BleGattTransport):
    """Deterministic in-memory GATT transport for offline BLE state machine tests (DEC-012)."""

    def __init__(
        self,
        *,
        discovered_devices: Sequence[BleDiscoveredDevice] | None = None,
        supported_service_uuid: str = BleConstants.SERVICE_UUID_PRIMARY,
        negotiated_mtu: int = BleConstants.REQUEST_MTU,
        battery_level: int | None = 88,
        auto_ack_fad2: bool = True,
        connect_failures_remaining: int = 0,
    ) -> None:
        if discovered_devices is not None:
            self.discovered_devices: list[BleDiscoveredDevice] = list(discovered_devices)
        else:
            self.discovered_devices = [
                BleDiscoveredDevice(
                    device_id="AA:BB:CC:DD:EE:01",
                    name="wristband2-primary",
                    rssi=-52,
                    service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
                ),
                BleDiscoveredDevice(
                    device_id="AA:BB:CC:DD:EE:02",
                    name="wristband2-alt",
                    rssi=-48,
                    service_uuids=(BleConstants.SERVICE_UUID_ALTERNATE,),
                ),
                BleDiscoveredDevice(
                    device_id="3F2504E0-4F89-11D3-9A0C-0305E82C3301",
                    name="wristband2-macos",
                    rssi=-60,
                    service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
                ),
            ]
        self.supported_service_uuid = supported_service_uuid
        self.negotiated_mtu = int(negotiated_mtu)
        self.battery_level = battery_level
        self.auto_ack_fad2 = bool(auto_ack_fad2)
        self.connect_failures_remaining = int(connect_failures_remaining)

        self._connected: bool = False
        self._connected_device_id: str | None = None
        self._last_requested_services: tuple[str, ...] = ()
        self._last_raw_device: Any = None
        self._disconnect_cb: Callable[[], None] | None = None
        self._fad2_cb: Callable[[bytes], None] | None = None
        self._fad3_cb: Callable[[bytes], None] | None = None

        self.raw_written_payloads: list[bytes] = []
        self.written_commands: list[dict[str, Any]] = []
        self.connect_call_count: int = 0
        self.disconnect_call_count: int = 0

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
        self._last_requested_services = tuple(services)
        self._last_raw_device = raw_device

        if self.connect_failures_remaining > 0:
            self.connect_failures_remaining -= 1
            raise ConnectionError(
                f"Simulated BLE GATT connect failure (remaining={self.connect_failures_remaining})"
            )

        if self.supported_service_uuid not in (
            BleConstants.SERVICE_UUID_PRIMARY,
            BleConstants.SERVICE_UUID_ALTERNATE,
        ):
            raise RuntimeError(
                f"Simulated device {device_id} does not support FADE or FADD service"
            )

        self._connected = True
        self._connected_device_id = normalize_ble_device_id(device_id)
        self._disconnect_cb = disconnect_cb
        return self.supported_service_uuid, self.negotiated_mtu

    def disconnect(self) -> None:
        self.disconnect_call_count += 1
        self._connected = False
        self._fad2_cb = None
        self._fad3_cb = None

    def is_connected(self) -> bool:
        return self._connected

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

    def write_fad1(self, payload: bytes, *, response: bool = False) -> None:
        _ = response
        if not self._connected:
            raise RuntimeError("Cannot write FAD1 when disconnected")
        raw = bytes(payload)
        self.raw_written_payloads.append(raw)
        parsed = json.loads(raw.decode("utf-8"))
        self.written_commands.append(parsed)

        if self.auto_ack_fad2 and self._fad2_cb is not None:
            ack = {
                "cmd": parsed.get("cmd"),
                "req": parsed.get("req", 4 if parsed.get("cmd") == 4 else -1),
                "status": "ok",
                "data": "{}",
            }
            self._fad2_cb(json.dumps(ack, separators=(",", ":")).encode("utf-8"))

    def read_battery_level(self) -> int | None:
        if not self._connected:
            return None
        return self.battery_level

    def read_gatt_probe(self, timeout_s: float = 3.0) -> dict[str, Any] | None:
        if not self._connected:
            raise ConnectionError("Simulated link disconnected")
        if self.battery_level is None:
            return None
        return {"uuid": BleConstants.CHAR_BATTERY_LEVEL, "handle": 12,
                "value_hex": bytes([self.battery_level]).hex(), "use_cached": False}

    def push_fad3_packet(self, packet: bytes) -> None:
        """Push a raw FAD3 notification frame into the active FAD3 subscription callback."""
        if not self._connected or self._fad3_cb is None:
            raise RuntimeError("FAD3 notification pushed while not connected or not subscribed")
        self._fad3_cb(bytes(packet))

    def push_fad3_segments(self, segments: Sequence[SegmentInput]) -> bytes:
        """Encode 1..N FAD3 segments and deliver the frame via FAD3 notification."""
        packet = encode_fad3_packet(segments)
        self.push_fad3_packet(packet)
        return packet

    def simulate_unexpected_disconnect(self) -> None:
        """Simulate radio link loss and fire the transport disconnect callback."""
        self._connected = False
        self._fad2_cb = None
        self._fad3_cb = None
        if self._disconnect_cb is not None:
            self._disconnect_cb()


class BleakEmgSource(EmgDeviceSource):
    """Cross-platform BLE EMG source implementing 2-phase GATT handshake and persistent link.

    Fixes three Android 10.4.0 BLE defects:
    1. FADE/FADD service UUID priority discovery + opaque device_id (MAC and macOS UUID);
    2. Persistent Phase 1 connection across `stop_stream()` (`cmd=5` without GATT disconnect);
    3. Watchdog stall detection & exponential backoff reconnect that automatically replays
       Phase 2 (`cmd=8` -> `cmd=3` -> `FAD3`) when a disconnect occurs during active streaming.
    """

    def __init__(
        self,
        device_id: str = "AA:BB:CC:DD:EE:01",
        *,
        sample_rate_hz: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ,
        ble_config: BleDeviceConfig | None = None,
        ble_adapter: BleAdapter | None = None,
        transport: BleGattTransport | None = None,
        load_config_on_connect: bool = True,
        enable_auto_reconnect: bool = True,
        max_reconnect_attempts: int = 5,
        config_to_start_delay_s: float | None = None,
        start_to_subscribe_delay_s: float | None = None,
        max_packets_per_read: int = 256,
        notification_queue_size: int = 16384,
        source_kind: EmgSourceKind = "ble",
        event_callback: Callable[[str, int, dict[str, Any]], None] | None = None,
        packet_observer: Callable[[int, bytes], None] | None = None,
        clock_fn: Callable[[], int] = host_monotonic_ns,
        wall_clock_ms_fn: Callable[[], int] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_adapter = ble_adapter or get_platform_bundle().ble
        if source_kind not in ("ble", "mock"):
            raise ValueError("source_kind must be ble or mock")
        if source_kind == "mock" and not isinstance(transport, SimulatedBleGattTransport):
            raise ValueError("Mock BLE evidence requires an explicitly simulated GATT transport")
        if notification_queue_size < 1:
            raise ValueError("notification_queue_size must be positive")
        self._source_kind = source_kind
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
            self._ble_config = BleDeviceConfig(
                device_name=ble_config.device_name,
                sampling_rate=resolved_sample_rate,
                config_u=ble_config.config_u,
                config_m=ble_config.config_m,
                config_d=ble_config.config_d,
                enable_time_sync=ble_config.enable_time_sync,
                time_sync_interval_ms=ble_config.time_sync_interval_ms,
                time_sync_secret=ble_config.time_sync_secret,
                scan_timeout_ms=ble_config.scan_timeout_ms,
                connect_timeout_ms=ble_config.connect_timeout_ms,
                handshake_timeout_ms=ble_config.handshake_timeout_ms,
                stall_timeout_ms=ble_config.stall_timeout_ms,
                reconnect_backoff_base_ms=ble_config.reconnect_backoff_base_ms,
                reconnect_backoff_max_ms=ble_config.reconnect_backoff_max_ms,
                tick_unit=ble_config.tick_unit,
            )
        else:
            self._ble_config = ble_config or BleDeviceConfig(sampling_rate=resolved_sample_rate)

        self._transport: BleGattTransport = (
            transport if transport is not None else BleakGattTransport(resolved_adapter)
        )
        self._load_config_on_connect = bool(load_config_on_connect)
        self._enable_auto_reconnect = bool(enable_auto_reconnect)
        self._max_reconnect_attempts = max(1, int(max_reconnect_attempts))
        self._reconnect_deadline_ns: int | None = None
        self._config_to_start_delay_s = (
            float(config_to_start_delay_s)
            if config_to_start_delay_s is not None
            else BleConstants.CONFIG_TO_START_DELAY_MS / 1000.0
        )
        self._start_to_subscribe_delay_s = (
            float(start_to_subscribe_delay_s)
            if start_to_subscribe_delay_s is not None
            else BleConstants.START_TO_SUBSCRIBE_DELAY_MS / 1000.0
        )
        self._max_packets_per_read = max(1, int(max_packets_per_read))
        self._clock_fn = clock_fn
        self._wall_clock_ms_fn = (
            wall_clock_ms_fn
            if wall_clock_ms_fn is not None
            else (lambda: int(time.time() * 1000))
        )
        self._sleep_fn = sleep_fn
        self._uses_custom_sleep = sleep_fn is not time.sleep

        self._parser = EmgPacketParser(
            source_kind=self._source_kind,
            device_id=self._device_id,
            sample_rate_hz=self._sample_rate_hz,
            tick_unit=self._ble_config.tick_unit,
        )
        self._link_diagnostics = BleLinkDiagnostics(
            backend_name=resolved_adapter.backend_name(),
        )
        self._packet_queue: queue.Queue[tuple[int, bytes]] = queue.Queue(
            maxsize=notification_queue_size
        )
        self._parser_lock = threading.Lock()
        self._notification_lock = threading.RLock()
        # Only the maintenance thread touches GATT while a job is running. P2
        # owns decoding; it pauses decoding during reconnect's epoch transition.
        self._background_control = False
        self._control_thread: threading.Thread | None = None
        self._control_kind: str | None = None
        self._control_error: Exception | None = None
        self._control_cancel = threading.Event()
        self._accept_fad3 = False
        self._stream_start_requested = False
        self._ack_lock = self._notification_lock
        self._ack_event = threading.Event()
        self._expected_ack: tuple[int, int] | None = None
        self._command_ack: dict[str, Any] | None = None
        self._heartbeat_deadline_ns: int | None = None
        self._stop_ack_deadline_ns: int | None = None
        self._discovered_cache: dict[str, BleDiscoveredDevice] = {}
        self._keep_connection = False
        self._idle_reconnect_attempt = 0
        self._idle_reconnect_after_ns = 0

        self._manual_disconnect: bool = False
        self._unexpected_disconnect_pending: bool = False
        self._stream_start_mono_ns: int = 0
        self._last_packet_mono_ns: int = 0
        self._last_heartbeat_mono_ns: int = 0

    def enable_background_control(self) -> None:
        """P2 worker mode; synchronous acceptance callers keep their deterministic API."""
        self._background_control = True

    @property
    def control_busy(self) -> bool:
        return self._control_thread is not None and self._control_thread.is_alive()

    def cancel_control(self) -> None:
        self._control_cancel.set()
        self._ack_event.set()
        self._transport.cancel_pending()

    def settle_control(self) -> None:
        """Called by the lifecycle worker, never by the P2 command loop."""
        thread = self._control_thread
        if thread is not None and thread is not threading.current_thread():
            self.cancel_control()
            thread.join()
        self._control_thread = None
        self._control_kind = None
        # A device rejection is a terminal audit event even if STOP races it.
        error, self._control_error = self._control_error, None
        if error is not None:
            raise error

    def _check_control_cancelled(self) -> None:
        if (threading.current_thread() is self._control_thread
                and self._control_cancel.is_set()):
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

    def quality_snapshot(self, *, full_audit: bool = True):
        with self._parser_lock:
            return super().quality_snapshot(full_audit=full_audit)

    def poll_control(self) -> None:
        """Deliver maintenance errors even while recovery has cleared streaming state."""
        self._poll_control()

    def link_snapshot(self, *, full_audit: bool = True) -> dict[str, Any]:
        with self._notification_lock:
            snapshot = self._link_diagnostics.to_dict(full_audit=full_audit)
        protocol = self.diagnostics.active_wire_protocol
        minimum = {BleConstants.WIRE_PROTOCOL_V3: BleConstants.FAD3_V3_MIN_ATT_MTU,
                   BleConstants.WIRE_PROTOCOL_V4: BleConstants.FAD3_V4_MIN_ATT_MTU}.get(protocol)
        mtu = snapshot.get("negotiated_mtu")
        snapshot.update(wire_protocol=protocol, required_att_mtu=minimum,
                        mtu_sufficient=(mtu >= minimum if mtu is not None
                                        and minimum is not None else None))
        return snapshot

    @property
    def source_kind(self) -> EmgSourceKind:
        return self._source_kind

    @property
    def ble_config(self) -> BleDeviceConfig:
        return self._ble_config

    @property
    def configured_tick_unit(self) -> str:
        return self._ble_config.tick_unit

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
    def connection_requested(self) -> bool:
        """Whether the operator still wants this persistent link (including idle recovery)."""
        return self._keep_connection and not self._manual_disconnect

    def cache_discovered_device(self, device: BleDiscoveredDevice) -> None:
        """Reuse a device descriptor scanned by the worker on this transport."""
        self._discovered_cache[device.device_id] = device

    def forget_discovered_device(self) -> None:
        """Require fresh discovery of this target after a failed connection."""
        self._discovered_cache.pop(self._device_id, None)

    @property
    def discovered_device(self) -> BleDiscoveredDevice | None:
        return self._discovered_cache.get(self._device_id)

    def discover_devices(self, timeout_s: float | None = None) -> list[BleDiscoveredDevice]:
        """Discover nearby BLE devices prioritizing FADE/FADD service UUIDs over name."""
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

    def _on_fad2_notification(self, payload: bytes) -> None:
        with self._notification_lock:
            text = payload.decode("utf-8", errors="replace")
            self._link_diagnostics.fad2_responses.append(text)
            self._record_event("fad2_response", payload_hex=payload.hex(), text=text)
            try:
                response = json.loads(text)
            except (ValueError, TypeError):
                return
            if not isinstance(response, dict):
                return
            with self._ack_lock:
                if (response.get("cmd"), response.get("req")) == (5, BleConstants.STOP_REQUEST_ID):
                    if self._stop_ack_deadline_ns is not None:
                        self._stop_ack_deadline_ns = None
                        accepted = self._ack_is_success(response)
                        self._link_diagnostics.stop_response_status = (
                            "acknowledged" if accepted else "rejected"
                        )
                        if accepted:
                            self._link_diagnostics.stop_ack_count += 1
                        else:
                            self._link_diagnostics.stop_rejected_count += 1
                        self._record_event("stop_response_observed", response=response,
                                           ack_required=False)
                    return
                if (response.get("cmd"), response.get("req")) == (4, 4):
                    if self._heartbeat_deadline_ns is not None:
                        self._heartbeat_deadline_ns = None
                        if self._ack_is_success(response):
                            self._link_diagnostics.heartbeat_ack_count += 1
                            self._record_event("heartbeat_acknowledged", response=response)
                        else:
                            self._link_diagnostics.heartbeat_rejected_count += 1
                            self._record_event("heartbeat_rejected", response=response)
                    return
                if (self._expected_ack == (response.get("cmd"), response.get("req"))
                        and self._command_ack is None):
                    self._command_ack = response
                    self._ack_event.set()

    @staticmethod
    def _ack_is_success(response: dict[str, Any]) -> bool:
        return (
            response.get("status") in ("ok", "success") or response.get("ok") in (1, True)
        ) and response.get("ok") not in (0, False) and response.get("status") not in (
            "error", "fail", "failed", "failure"
        )

    def _write_acknowledged_command(self, payload: bytes) -> None:
        """Serialize application commands using matching FAD2 replies, not write completion."""
        self._check_control_cancelled()
        command = json.loads(payload)
        cmd, req = command["cmd"], command.get("req", 4)
        deadline = self._clock_fn() + self._ble_config.handshake_timeout_ms * 1_000_000
        if self._reconnect_deadline_ns is not None:
            deadline = min(deadline, self._reconnect_deadline_ns)
        with self._ack_lock:
            self._expected_ack = (cmd, req)
            self._command_ack = None
            self._ack_event.clear()
        try:
            if self._clock_fn() >= deadline:
                raise TimeoutError(f"No time remaining for FAD2 cmd={cmd} req={req}")
            self._transport.write_fad1(payload)
            counter = {
                7: "cmd7_load_config_sent_count", 8: "cmd8_config_sent_count",
                3: "cmd3_start_sent_count", 5: "cmd5_stop_sent_count",
            }[cmd]
            with self._notification_lock:
                setattr(self._link_diagnostics, counter,
                        getattr(self._link_diagnostics, counter) + 1)
            self._record_event("command_sent", cmd=cmd, req=req)
            while not self._ack_event.is_set():
                self._check_control_cancelled()
                remaining_s = (deadline - self._clock_fn()) / 1e9
                if remaining_s <= 0:
                    with self._notification_lock:
                        self._link_diagnostics.command_ack_timeout_count += 1
                    raise TimeoutError(f"FAD2 acknowledgement timed out: cmd={cmd} req={req}")
                if not self._transport.is_connected():
                    raise ConnectionError(f"Disconnected while awaiting FAD2 cmd={cmd} req={req}")
                if self._uses_custom_sleep:
                    self._sleep_fn(min(0.01, remaining_s))
                else:
                    self._ack_event.wait(min(0.05, remaining_s))
            self._check_control_cancelled()
            with self._ack_lock:
                response = self._command_ack
            if response is None:
                raise ConnectionError(f"Disconnected while awaiting FAD2 cmd={cmd} req={req}")
            accepted = self._ack_is_success(response)
            if not accepted:
                with self._notification_lock:
                    self._link_diagnostics.command_rejected_count += 1
                raise BleCommandRejected(response)
            if cmd == 8 and "sr" in response and response["sr"] != command["sr"]:
                with self._notification_lock:
                    self._link_diagnostics.command_rejected_count += 1
                raise RuntimeError(f"FAD2 rejected/mismatched cmd={cmd} req={req}: {response}")
            with self._notification_lock:
                self._link_diagnostics.command_ack_count += 1
            self._record_event("command_acknowledged", cmd=cmd, req=req, response=response)
        finally:
            with self._ack_lock:
                self._expected_ack = None

    def _on_fad3_notification(self, payload: bytes) -> None:
        with self._notification_lock:
            # Timestamp and enqueue share the lock used by the empty-queue watermark check.
            now_ns = self._clock_fn()
            self._link_diagnostics.fad3_notification_count += 1
            self._link_diagnostics.max_notification_bytes = max(
                self._link_diagnostics.max_notification_bytes, len(payload)
            )
            if not self._accept_fad3:
                self._link_diagnostics.notification_inactive_count += 1
                return
            self._last_packet_mono_ns = now_ns
            try:
                self._packet_queue.put_nowait((now_ns, bytes(payload)))
                self._link_diagnostics.notification_enqueued_count += 1
            except queue.Full:
                self._link_diagnostics.notification_overflow_count += 1

    def notification_accounting(self) -> dict[str, int]:
        """Snapshot notification counts, including intentional discards between stream epochs."""
        with self._notification_lock:
            diag = self._link_diagnostics
            return {
                "received": diag.fad3_notification_count,
                "enqueued": diag.notification_enqueued_count,
                "dequeued": diag.notification_dequeued_count,
                "overflow": diag.notification_overflow_count,
                "discarded": diag.notification_discarded_count,
                "inactive": diag.notification_inactive_count,
                "pending": (diag.notification_enqueued_count
                            - diag.notification_dequeued_count - diag.notification_discarded_count),
            }

    def _on_transport_disconnected(self) -> None:
        with self._notification_lock:
            was_connected = self._connected
            self._connected = False
            self._link_diagnostics.connected = False
            self._link_diagnostics.phase1_ready = False
            self._link_diagnostics.fad2_subscribed = False
            self._link_diagnostics.fad3_subscribed = False
            with self._notification_lock:
                self._accept_fad3 = False
            self._ack_event.set()
            with self._ack_lock:
                self._heartbeat_deadline_ns = None
                self._stop_ack_deadline_ns = None
            if not self._manual_disconnect and was_connected:
                self._unexpected_disconnect_pending = True
                self._link_diagnostics.unexpected_disconnect_count += 1
                self._record_event("unexpected_disconnect")
            elif not self._manual_disconnect:
                self._record_event("connection_attempt_disconnected")

    def _record_event(self, event_name: str, **details: Any) -> None:
        if self._event_callback is not None:
            self._event_callback(event_name, self._clock_fn(), details)

    def _perform_phase1_connect(
        self, *, timeout_s: float | None = None,
        gatt_probe: Callable[[str, int | None], None] | None = None,
        continue_after_probe: bool = False,
    ) -> None:
        """Execute Phase 1 GATT connection, FAD2 subscription, and optional battery/cmd=7."""
        self._check_control_cancelled()
        with self._notification_lock:
            self._link_diagnostics.phase = BleConnectionPhase.CONNECTING
        requested_services = (
            BleConstants.SERVICE_UUID_PRIMARY,
            BleConstants.SERVICE_UUID_ALTERNATE,
        )
        with self._notification_lock:
            self._link_diagnostics.requested_services = requested_services

        cached_dev = self._discovered_cache.get(self._device_id)
        raw_dev = cached_dev.raw_device if cached_dev is not None else None

        active_service, mtu = self._transport.connect(
            self._device_id,
            raw_device=raw_dev,
            timeout_s=(timeout_s if timeout_s is not None
                       else self._ble_config.connect_timeout_ms / 1000.0),
            services=requested_services,
            disconnect_cb=self._on_transport_disconnected,
        )

        self._check_control_cancelled()
        if gatt_probe is not None:
            # Acceptance may stop here or resume phase1 on this exact native link.
            gatt_probe(active_service, mtu)
            if not continue_after_probe:
                return

        self._transport.subscribe_fad2(self._on_fad2_notification)
        with self._notification_lock:
            self._link_diagnostics.fad2_subscribed = True
            self._link_diagnostics.active_service_uuid = active_service
            self._link_diagnostics.negotiated_mtu = int(mtu) if mtu is not None else None
            self._link_diagnostics.mtu_observation = self._transport.mtu_details["observation"]
            self._link_diagnostics.mtu_error = self._transport.mtu_details["error"]

        battery = self._transport.read_battery_level()
        if battery is not None:
            with self._notification_lock:
                self._link_diagnostics.battery_level = int(battery)

        if self._load_config_on_connect:
            cmd7 = BleGattCommandBuilder.build_load_config_command()
            self._write_acknowledged_command(cmd7)

        self._check_control_cancelled()
        self._connected = True
        self._unexpected_disconnect_pending = False
        with self._notification_lock:
            self._link_diagnostics.connected = True
            self._link_diagnostics.phase1_ready = True
            self._link_diagnostics.phase = BleConnectionPhase.CONNECTED_PHASE1
        self._last_heartbeat_mono_ns = self._clock_fn()
        self._idle_reconnect_attempt = 0
        self._idle_reconnect_after_ns = 0
        self._record_event("phase1_connected")

    def _perform_phase2_start(self) -> None:
        """Acknowledge configuration/start, subscribing once per connection to FAD3."""
        if not self._connected or not self._transport.is_connected():
            raise RuntimeError("Cannot start Phase 2 stream before Phase 1 connect()")

        self._check_control_cancelled()
        with self._notification_lock:
            self._link_diagnostics.phase = BleConnectionPhase.STARTING_PHASE2
        with self._parser_lock:
            self._parser.begin_clock_epoch(
                "initial_start" if self._link_diagnostics.cmd3_start_sent_count == 0
                else "stream_restart_or_reconnect"
            )

        # Clear any stale notification frames from previous stream epoch
        while True:
            try:
                self._packet_queue.get_nowait()
                with self._notification_lock:
                    self._link_diagnostics.notification_discarded_count += 1
            except queue.Empty:
                break

        stage = "cmd=8 configuration"
        try:
            cmd8 = BleGattCommandBuilder.build_config_command(
                sampling_rate=self._sample_rate_hz,
                config_u=self._ble_config.config_u,
                config_m=self._ble_config.config_m,
                config_d=self._ble_config.config_d,
            )
            self._write_acknowledged_command(cmd8)
            with self._notification_lock:
                self._link_diagnostics.last_cmd8_sampling_rate = self._sample_rate_hz

            if self._config_to_start_delay_s > 0.0:
                self._control_sleep(self._config_to_start_delay_s)

            stage = "cmd=3 start"
            # Accept early samples while awaiting the start response. A failed start
            # still owns an active device stream and its queued evidence until cleanup.
            with self._notification_lock:
                self._accept_fad3 = True
            self._stream_start_requested = True
            self._write_acknowledged_command(BleGattCommandBuilder.build_start_command())

            if self._start_to_subscribe_delay_s > 0.0:
                self._control_sleep(self._start_to_subscribe_delay_s)

            stage = "FAD3 StartNotify"
            if not self._link_diagnostics.fad3_subscribed:
                self._transport.subscribe_fad3(self._on_fad3_notification)
                with self._notification_lock:
                    self._link_diagnostics.fad3_subscribed = True
        except Exception as exc:
            error = f"BLE stream start failed at {stage}: {type(exc).__name__}: {exc}"
            with self._notification_lock:
                self._link_diagnostics.last_error = error
            self._record_event("stream_start_failed", stage=stage,
                               error_type=type(exc).__name__, error=error)
            manual_disconnect = self._manual_disconnect
            keep_connection = self._keep_connection
            try:
                self.disconnect()
            except Exception as cleanup_exc:
                self._record_event("stream_start_cleanup_failed", error=str(cleanup_exc),
                                   error_type=type(cleanup_exc).__name__)
            finally:
                if not isinstance(exc, BleCommandRejected):
                    self._manual_disconnect = manual_disconnect
                    self._keep_connection = keep_connection
            if isinstance(exc, BleCommandRejected):
                # The device answered: another GATT connection is not a remedy for
                # a rejected hardware command. Require an explicit operator retry.
                raise
            raise RuntimeError(error) from exc

        self._check_control_cancelled()
        now_ns = self._clock_fn()
        self._stream_start_mono_ns = now_ns
        self._last_packet_mono_ns = now_ns
        self._last_heartbeat_mono_ns = now_ns

        self._streaming = True
        with self._notification_lock:
            self._link_diagnostics.phase2_streaming = True
            self._link_diagnostics.phase = BleConnectionPhase.STREAMING
        self._record_event("phase2_started")

    def connect(
        self, *, gatt_probe: Callable[[str, int | None], None] | None = None,
        continue_after_probe: bool = False,
    ) -> None:
        """Establish Phase 1 persistent BLE GATT connection."""
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        self._manual_disconnect = False
        self._perform_phase1_connect(gatt_probe=gatt_probe,
                                     continue_after_probe=continue_after_probe)
        self._keep_connection = gatt_probe is None or continue_after_probe

    def start_stream(self) -> None:
        """Execute Phase 2 handshake (cmd=8 -> cmd=3 -> FAD3) on an active Phase 1 link."""
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        if not self._connected:
            raise RuntimeError("Cannot start_stream() before connect()")
        self._perform_phase2_start()

    def stop_stream(self) -> None:
        """Submit cmd5 once and stop local collection; its optional reply cannot close GATT."""
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        if not self._streaming and not self._stream_start_requested:
            return

        try:
            if self._connected and self._transport.is_connected():
                with self._ack_lock:
                    self._link_diagnostics.stop_response_status = "unconfirmed"
                    self._stop_ack_deadline_ns = (
                        self._clock_fn() + self._ble_config.handshake_timeout_ms * 1_000_000
                    )
                self._transport.write_fad1(BleGattCommandBuilder.build_stop_command())
                with self._notification_lock:
                    self._link_diagnostics.cmd5_stop_sent_count += 1
                self._record_event("command_sent", cmd=5, req=BleConstants.STOP_REQUEST_ID,
                                   acknowledgement_policy="optional_observation")
            else:
                with self._notification_lock:
                    self._link_diagnostics.stop_response_status = "disconnected_before_write"
        except Exception as exc:
            with self._ack_lock:
                self._stop_ack_deadline_ns = None
                self._link_diagnostics.stop_response_status = "write_failed"
            self._record_event("stop_write_failed", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            # CCCD subscription belongs to the connection. StopNotify/StartNotify
            # churn is unnecessary and can hang even while the device is notifying.
            with self._notification_lock:
                self._accept_fad3 = False
            self._stream_start_requested = False
            self._streaming = False
            with self._notification_lock:
                self._link_diagnostics.phase2_streaming = False
                self._link_diagnostics.phase = (
                    BleConnectionPhase.CONNECTED_PHASE1 if self._connected
                    else BleConnectionPhase.IDLE
                )

    def reconfigure_stream_parameters(self, *, sample_rate_hz: int, tick_unit: str) -> None:
        """Stop active streaming via cmd=5 and update rate/tick_unit without GATT disconnect."""
        resolved_rate = validate_sample_rate_hz(sample_rate_hz)
        if tick_unit not in ("ms", "us"):
            raise ValueError("tick_unit must be ms or us")
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        if self._streaming or self._stream_start_requested:
            self.stop_stream()
        with self._notification_lock:
            while True:
                try:
                    self._packet_queue.get_nowait()
                    self._link_diagnostics.notification_discarded_count += 1
                except queue.Empty:
                    break
            self._sample_rate_hz = resolved_rate
            self._ble_config = replace(
                self._ble_config, sampling_rate=resolved_rate, tick_unit=tick_unit,
            )
            with self._parser_lock:
                self._parser = EmgPacketParser(
                    source_kind=self._source_kind,
                    device_id=self._device_id,
                    sample_rate_hz=self._sample_rate_hz,
                    tick_unit=tick_unit,
                )

    @property
    def clock_epoch_id(self) -> int:
        return self._parser.clock_epoch_id

    def clock_mono_ns(self) -> int:
        return self._clock_fn()

    def reset_stream_session_boundary(self) -> StreamSessionBoundary:
        """Atomically drop pre-session preview packets and reset parser/diagnostics."""
        if self._background_control and threading.current_thread() is not self._control_thread:
            self.settle_control()
        packets = []
        now_ns = self._clock_fn()
        with self._notification_lock:
            while True:
                try:
                    packets.append(self._packet_queue.get_nowait())
                    self._link_diagnostics.notification_discarded_count += 1
                except queue.Empty:
                    break
            self._stream_start_mono_ns = now_ns
            self._last_packet_mono_ns = now_ns
        # Decode outside the notification lock: callbacks stay free to enqueue.
        with self._parser_lock:
            boundary = self._parser.parse_packets_to_batch(packets)
            epoch = self._parser.clock_epoch_id
            self._parser.reset(preserve_protocol=True)
        self._record_event("session_boundary_from_preview", discarded_packets=len(packets))
        return StreamSessionBoundary(boundary, epoch)

    def disconnect(self) -> None:
        """Gracefully stop active streaming (if any) and close the BLE GATT connection."""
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
                self._record_event("stop_during_disconnect_failed", error=str(exc),
                                   error_type=type(exc).__name__)
                self._streaming = False
                with self._notification_lock:
                    self._link_diagnostics.phase2_streaming = False
                    self._link_diagnostics.fad3_subscribed = False

        with self._notification_lock:
            self._link_diagnostics.phase = BleConnectionPhase.DISCONNECTING
        try:
            self._transport.unsubscribe_fad2()
        except Exception:
            pass
        self._transport.disconnect()

        self._connected = False
        with self._notification_lock:
            self._accept_fad3 = False
        self._stream_start_requested = False
        with self._ack_lock:
            self._heartbeat_deadline_ns = None
            self._stop_ack_deadline_ns = None
        with self._notification_lock:
            self._link_diagnostics.connected = False
            self._link_diagnostics.phase1_ready = False
            self._link_diagnostics.fad2_subscribed = False
            self._link_diagnostics.fad3_subscribed = False
            self._link_diagnostics.phase = BleConnectionPhase.IDLE

    def _maybe_send_time_sync_heartbeat(self, now_ns: int) -> None:
        if self._background_control and threading.current_thread() is not self._control_thread:
            if (now_ns - self._last_heartbeat_mono_ns >=
                    self._ble_config.time_sync_interval_ms * 1_000_000):
                self._schedule_control("heartbeat", lambda: self._maybe_send_time_sync_heartbeat(
                    now_ns))
            return
        self._check_control_cancelled()
        with self._ack_lock:
            if self._stop_ack_deadline_ns is not None and now_ns >= self._stop_ack_deadline_ns:
                self._stop_ack_deadline_ns = None
                self._link_diagnostics.stop_ack_timeout_count += 1
                self._record_event("stop_ack_missing", ack_required=False)
        if not self._ble_config.enable_time_sync:
            return
        if (not self._connected or not self._transport.is_connected()
                or self._unexpected_disconnect_pending):
            return
        with self._ack_lock:
            if self._heartbeat_deadline_ns is not None:
                if now_ns < self._heartbeat_deadline_ns:
                    return
                self._heartbeat_deadline_ns = None
                self._link_diagnostics.heartbeat_ack_timeout_count += 1
                self._record_event("heartbeat_ack_missing", cmd=4, req=4,
                                   last_notification_mono_ns=self._last_packet_mono_ns)
        interval_ns = int(self._ble_config.time_sync_interval_ms) * 1_000_000
        if (now_ns - self._last_heartbeat_mono_ns) >= interval_ns:
            cmd4 = BleGattCommandBuilder.build_time_sync_command(
                secret=self._ble_config.time_sync_secret,
                timestamp_ms=self._wall_clock_ms_fn(),
            )
            with self._ack_lock:
                self._heartbeat_deadline_ns = (
                    now_ns + min(self._ble_config.handshake_timeout_ms,
                                 self._ble_config.time_sync_interval_ms) * 1_000_000
                )
            try:
                # FAD2 notifications are not guaranteed delivery. Missing cmd=4 ACK
                # does not prove a dead link; keep reading FAD3 and let the data
                # watchdog / actual disconnect callback decide recovery.
                self._transport.write_fad1(cmd4)
                with self._notification_lock:
                    self._link_diagnostics.cmd4_heartbeat_sent_count += 1
                self._record_event("command_sent", cmd=4, req=4,
                                   acknowledgement_policy="observed_without_blocking_reader")
            except Exception as exc:
                with self._ack_lock:
                    self._heartbeat_deadline_ns = None
                self._check_control_cancelled()
                self._record_event("heartbeat_failed", error_type=type(exc).__name__,
                                   error=str(exc))
                if not self._enable_auto_reconnect or self._manual_disconnect:
                    raise
                # Power loss can arrive while waiting for cmd=4, between read_batch's
                # initial link check and packet drain. Let its normal recovery path run.
                self._unexpected_disconnect_pending = True
                with self._notification_lock:
                    self._link_diagnostics.last_error = str(exc)
                return
            self._last_heartbeat_mono_ns = now_ns

    def maintain_connection(self) -> None:
        """Service idle connections without sampling or sleeping through a retry backoff.

        Re-discovery is bounded to one second per due attempt; GATT establishment
        retains its normal timeout. Active acquisition owns its existing recovery path.
        """
        if self._background_control and threading.current_thread() is not self._control_thread:
            self._poll_control()
            if self._streaming or self._manual_disconnect or not self._keep_connection:
                return
            if self._connected and not self._unexpected_disconnect_pending:
                self._maybe_send_time_sync_heartbeat(self._clock_fn())
            elif self._clock_fn() >= self._idle_reconnect_after_ns:
                self._schedule_control("reconnect", self.maintain_connection)
            return
        self._check_control_cancelled()
        if self._streaming or self._manual_disconnect or not self._keep_connection:
            return
        now_ns = self._clock_fn()
        if (self._connected and self._transport.is_connected()
                and not self._unexpected_disconnect_pending):
            self._maybe_send_time_sync_heartbeat(now_ns)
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
        self._record_event("reconnect_attempt", attempt=self._idle_reconnect_attempt,
                           delay_ms=0, scope="idle_connection")
        if self._reconnect_once(recover_phase2=False, scan_timeout_s=1.0):
            return
        delay_ms = calculate_reconnect_backoff_ms(
            self._idle_reconnect_attempt, base_ms=self._ble_config.reconnect_backoff_base_ms,
            max_ms=self._ble_config.reconnect_backoff_max_ms,
        )
        self._idle_reconnect_after_ns = self._clock_fn() + delay_ms * 1_000_000
        with self._notification_lock:
            self._link_diagnostics.last_reconnect_delay_ms = delay_ms
            self._link_diagnostics.reconnect_backoff_delays_ms.append(delay_ms)
        self._record_event("idle_reconnect_scheduled", delay_ms=delay_ms)

    def set_reconnect_deadline(self, deadline_ns: int | None) -> None:
        """Use a caller's monotonic observation deadline instead of the attempt limit.

        None restores normal bounded-attempt recovery. A deadline prevents starting
        more work after expiry; in-flight GATT teardown retains its own timeout.
        """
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
            self._link_diagnostics.phase = BleConnectionPhase.RECONNECTING
        with self._ack_lock:
            self._heartbeat_deadline_ns = None
        self._connected = False
        with self._notification_lock:
            self._accept_fad3 = False
            self._link_diagnostics.fad3_subscribed = False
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
            # A power cycle may replace the native descriptor. Always rediscover
            # this exact target rather than reusing a stale GATT/native device.
            self._discovered_cache.pop(self._device_id, None)
            devices = self._transport.scan_devices(
                self._reconnect_timeout(scan_timeout_s), device_id=self._device_id,
                on_event=lambda name, details: self._record_event(f"reconnect_{name}", **details),
                stop_event=self._control_cancel if self._background_control else None,
            )
            self._check_control_cancelled()
            found = next((d for d in devices if d.device_id == self._device_id), None)
            if found is None:
                raise ConnectionError("Target has not resumed advertising during rediscovery")
            self.cache_discovered_device(found)
            self._record_event("reconnect_target_found", device=found.scan_record())
            stage = "phase1"
            self._perform_phase1_connect(
                timeout_s=self._reconnect_timeout(self._ble_config.connect_timeout_ms / 1000.0)
            )
            if recover_phase2:
                self._reconnect_timeout(self._ble_config.handshake_timeout_ms / 1000.0)
                stage = "phase2"
                self._perform_phase2_start()
            self._reconnect_timeout(self._ble_config.connect_timeout_ms / 1000.0)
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
            except Exception as cleanup_exc:
                self._record_event("reconnect_cleanup_failed", error=str(cleanup_exc))
            self._connected = False
            with self._notification_lock:
                self._link_diagnostics.connected = False
                self._link_diagnostics.phase1_ready = False
                self._link_diagnostics.fad2_subscribed = False
                self._link_diagnostics.fad3_subscribed = False
                self._link_diagnostics.phase2_streaming = False
            self._record_event("reconnect_failed", stage=stage, error=str(exc))
            if isinstance(exc, BleCommandRejected):
                self._keep_connection = False
                self._manual_disconnect = True
                self._streaming = False
                self._stream_start_requested = False
                with self._notification_lock:
                    self._link_diagnostics.phase = BleConnectionPhase.IDLE
                raise
            return False

    def _attempt_auto_reconnect(self, *, recover_phase2: bool) -> bool:
        """Run exponential backoff reconnection (2s..30s) and optionally recover Phase 2 stream."""
        if self._background_control and threading.current_thread() is not self._control_thread:
            if self.control_busy:
                return False
            # Freeze the notification boundary before moving epoch creation off
            # thread. A packet racing the watchdog belongs to the old epoch and
            # must be delivered by P2 before phase2 can clear the input queue.
            with self._notification_lock:
                self._accept_fad3 = False
                if not self._packet_queue.empty():
                    return False
            self._schedule_control("reconnect", lambda: self._attempt_auto_reconnect(
                recover_phase2=recover_phase2))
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
                    self._record_event("reconnect_window_expired")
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
            # Failed phase2 cleanup stops the local source. Keep the active
            # session's read/recovery intent after this retry cycle is exhausted,
            # otherwise P2 never calls read_batch again when the hardware returns.
            self._streaming = True
        return False

    def _drain_pending_packets(
        self, timeout_s: float, max_packets: int | None = None,
    ) -> list[tuple[int, bytes]]:
        packets: list[tuple[int, bytes]] = []
        try:
            first_item = self._packet_queue.get_nowait()
            packets.append(first_item)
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

        limit = self._max_packets_per_read if max_packets is None else min(
            self._max_packets_per_read, max_packets)
        while len(packets) < limit:
            try:
                packets.append(self._packet_queue.get_nowait())
            except queue.Empty:
                break
        with self._notification_lock:
            self._link_diagnostics.notification_dequeued_count += len(packets)
        return packets

    def drain_buffered_batch(self, max_packets: int | None = None) -> EmgBatch | None:
        """Decode queued notifications after cmd=5, without sending heartbeats or reconnecting."""
        return self._decode_packets(self._drain_pending_packets(0.0, max_packets))

    def _decode_packets(self, packets: list[tuple[int, bytes]]) -> EmgBatch | None:
        if self._packet_observer is not None:
            for pkt_ns, raw_bytes in packets:
                self._packet_observer(pkt_ns, raw_bytes)
        with self._parser_lock:
            return self._parser.parse_packets_to_batch(packets)

    def read_batch(self, timeout_s: float = 0.05) -> EmgBatch | None:
        """Read next decoded EmgBatch while driving 5s cmd=4 heartbeat and stall watchdog."""
        if self._background_control:
            self._poll_control()
            if self._control_kind == "reconnect":
                # No parser access until the maintenance epoch transition settles.
                self._control_cancel.wait(max(0.0, timeout_s))
                return None
        if not self._streaming:
            raise RuntimeError("BleakEmgSource must be streaming before read_batch()")

        # 1. Check for unexpected transport disconnect during active collection
        if self._unexpected_disconnect_pending or not self._transport.is_connected():
            # Deliver already received samples in their original clock epoch before
            # reconnect/start can clear the queue and begin a new epoch.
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

        # 2. Drive 5s cmd=4 time-sync heartbeat if due
        now_ns = self._clock_fn()
        self._maybe_send_time_sync_heartbeat(now_ns)

        # 3. Drain available FAD3 notification packets
        packets = self._drain_pending_packets(timeout_s)
        if not packets:
            # 4. Check watchdog stall condition
            now_ns = self._clock_fn()
            self._maybe_send_time_sync_heartbeat(now_ns)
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
