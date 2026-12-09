"""Cross-platform EMG device source abstraction compatible with MAC, macOS UUID, and mock:<id>."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from emg_client.emg.contracts import (
    BleConstants,
    EmgBatch,
    EmgQualityMetrics,
    EmgSourceKind,
    EmgStreamDiagnostics,
    validate_sample_rate_hz,
)
from emg_client.platform_adapters.base import BleAdapter, normalize_ble_device_id
from emg_client.platform_adapters.clock import host_monotonic_ns


@dataclass(frozen=True)
class StreamSessionBoundary:
    discarded: EmgBatch | None
    clock_epoch_id: int | None


class EmgDeviceSource(ABC):
    """Abstract base class for EMG data sources (BleakEmgSource and MockEmgSource)."""

    def __init__(
        self,
        device_id: str,
        *,
        sample_rate_hz: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ,
        ble_adapter: BleAdapter | None = None,
    ) -> None:
        if ble_adapter is not None:
            self._device_id = ble_adapter.normalize_device_id(device_id)
        else:
            self._device_id = normalize_ble_device_id(device_id)
        self._sample_rate_hz = validate_sample_rate_hz(sample_rate_hz)
        self._ble_adapter = ble_adapter
        self._connected = False
        self._streaming = False

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    @abstractmethod
    def source_kind(self) -> EmgSourceKind:
        """Return 'mock' or 'ble' (D-08 / DEC-012 source evidence isolation)."""

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    @property
    @abstractmethod
    def diagnostics(self) -> EmgStreamDiagnostics:
        """Return live stream parser and arrival diagnostics."""

    @property
    def quality_metrics(self) -> EmgQualityMetrics:
        """Snapshot current stream diagnostics with explicit source_kind and device_id."""
        return self.quality_snapshot()

    @property
    def configured_tick_unit(self) -> str:
        """Requested legacy unit, independent of protocol auto-detection."""
        return self.diagnostics.tick_unit

    def quality_snapshot(self, *, full_audit: bool = True) -> EmgQualityMetrics:
        return self.diagnostics.to_quality_metrics(
            source_kind=self.source_kind, device_id=self._device_id,
            include_clock_epochs=full_audit,
        )

    @abstractmethod
    def connect(self) -> None:
        """Connect to the EMG device source."""

    @abstractmethod
    def start_stream(self) -> None:
        """Start EMG packet streaming."""

    @abstractmethod
    def read_batch(self, timeout_s: float = 0.05) -> EmgBatch | None:
        """Read next decoded EmgBatch, or None on timeout/stall/malformed drop."""

    @abstractmethod
    def stop_stream(self) -> None:
        """Stop EMG packet streaming without forcibly tearing down persistent link."""

    @abstractmethod
    def disconnect(self) -> None:
        """Disconnect and release device resources."""

    @property
    def clock_epoch_id(self) -> int | None:
        return None

    def clock_mono_ns(self) -> int:
        """Current time in the same domain as decoded arrival timestamps."""
        return host_monotonic_ns()

    def reset_stream_session_boundary(self) -> StreamSessionBoundary:
        """Reset the parser; return discarded preview rows for the cutover frontier only."""
        return StreamSessionBoundary(None, self.clock_epoch_id)

    def __enter__(self) -> EmgDeviceSource:
        if not self._connected:
            self.connect()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self._streaming:
            self.stop_stream()
        if self._connected:
            self.disconnect()
