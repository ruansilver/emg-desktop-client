"""EMG BLE GATT constants, command builders, sample/batch data contracts, and stream diagnostics."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field
from typing import Literal

import numpy as np

from emg_client.config.models import MAX_HARDWARE_SAMPLE_RATE_HZ, MIN_HARDWARE_SAMPLE_RATE_HZ
from emg_client.platform_adapters.base import is_valid_ble_device_id, normalize_ble_device_id
from emg_client.platform_adapters.clock import host_monotonic_ns

EmgSourceKind = Literal["mock", "ble"]
VALID_SOURCE_KINDS: tuple[EmgSourceKind, ...] = ("mock", "ble")


class BleConstants:
    """BLE protocol constants aligned bit-for-bit with Android BleConstants.kt."""

    PACKET_HEADER_V2: int = 0x02
    PACKET_HEADER_V3: int = 0x03
    PACKET_HEADER_V4: int = 0x04
    PACKET_HEADER: int = PACKET_HEADER_V2
    WIRE_PROTOCOL_V2: str = "fad3_v2_0x02"
    WIRE_PROTOCOL_V3: str = "fad3_v3_0x03"
    WIRE_PROTOCOL_V4: str = "fad3_v4_0x04"
    FAD3_V3_PACKET_BYTES: int = 249
    FAD3_V4_PACKET_BYTES: int = 240
    FAD3_COMPACT_SAMPLES_PER_PACKET: int = 7
    FAD3_COMPACT_DELTA_COUNT: int = 6
    FAD3_V3_ENDIAN: str = ">"
    FAD3_V4_ENDIAN: str = ">"
    FAD3_V4_MOD24: int = 1 << 24
    FAD3_V4_EPOCH_BREAK_SILENCE_S: float = 8.0
    FAD3_V3_MIN_ATT_MTU: int = 252
    FAD3_V4_MIN_ATT_MTU: int = 243
    EMG_CHANNEL_COUNT: int = 16
    EMG_RAW_MIDPOINT: int = 32768
    EMG_UV_SCALE: float = 0.195
    EMG_SCALE_UV: float = 0.195
    MAX_SEGMENT_CHANNELS: int = 64

    FAD3_SEGMENT_HEADER_BYTES: int = 10
    # uint64 raw tick (configured ms/us), uint16 ch_count, 16xuint16 ADC.
    FAD3_SEGMENT_BYTES: int = 42

    MIN_SAMPLE_RATE_HZ: int = MIN_HARDWARE_SAMPLE_RATE_HZ
    MAX_SAMPLE_RATE_HZ: int = MAX_HARDWARE_SAMPLE_RATE_HZ
    DEFAULT_SAMPLE_RATE_HZ: int = 1000

    REQUEST_MTU: int = 502

    CONFIG_REQUEST_ID: int = 100
    START_REQUEST_ID: int = 201
    STOP_REQUEST_ID: int = 202
    LOAD_CONFIG_REQUEST_ID: int = 300

    CONFIG_TO_START_DELAY_MS: int = 800
    START_TO_SUBSCRIBE_DELAY_MS: int = 300

    SERVICE_UUID_PRIMARY: str = "0000fade-0000-1000-8000-00805f9b34fb"
    SERVICE_UUID_ALTERNATE: str = "0000fadd-0000-1000-8000-00805f9b34fb"
    CHAR_CMD_WRITE: str = "0000fad1-0000-1000-8000-00805f9b34fb"
    CHAR_RESP_NOTIFY: str = "0000fad2-0000-1000-8000-00805f9b34fb"
    CHAR_EMG_NOTIFY: str = "0000fad3-0000-1000-8000-00805f9b34fb"

    SERVICE_UUID_BATTERY: str = "0000180f-0000-1000-8000-00805f9b34fb"
    CHAR_BATTERY_LEVEL: str = "00002a19-0000-1000-8000-00805f9b34fb"

    @staticmethod
    def build_config_command(
        sampling_rate: int = DEFAULT_SAMPLE_RATE_HZ,
        *,
        config_u: bool = True,
        config_m: bool = True,
        config_d: bool = False,
        req_id: int = CONFIG_REQUEST_ID,
    ) -> bytes:
        return BleGattCommandBuilder.build_config_command(
            sampling_rate=sampling_rate,
            config_u=config_u,
            config_m=config_m,
            config_d=config_d,
            req_id=req_id,
        )

    @staticmethod
    def build_start_command(req_id: int = START_REQUEST_ID) -> bytes:
        return BleGattCommandBuilder.build_start_command(req_id=req_id)

    @staticmethod
    def build_time_sync_command(secret: str, timestamp_ms: int) -> bytes:
        return BleGattCommandBuilder.build_time_sync_command(
            secret=secret,
            timestamp_ms=timestamp_ms,
        )

    @staticmethod
    def build_stop_command(req_id: int = STOP_REQUEST_ID) -> bytes:
        return BleGattCommandBuilder.build_stop_command(req_id=req_id)

    @staticmethod
    def build_load_config_command(req_id: int = LOAD_CONFIG_REQUEST_ID) -> bytes:
        return BleGattCommandBuilder.build_load_config_command(req_id=req_id)


def validate_sample_rate_hz(sample_rate_hz: int) -> int:
    """Validate that EMG sample rate is an integer within 50..4000 Hz."""
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise ValueError(f"sample_rate_hz must be an integer, got {sample_rate_hz!r}")
    if not (BleConstants.MIN_SAMPLE_RATE_HZ <= sample_rate_hz <= BleConstants.MAX_SAMPLE_RATE_HZ):
        raise ValueError(
            f"sample_rate_hz must be between {BleConstants.MIN_SAMPLE_RATE_HZ} and "
            f"{BleConstants.MAX_SAMPLE_RATE_HZ} Hz, got {sample_rate_hz}"
        )
    return sample_rate_hz


@dataclass(frozen=True, slots=True)
class BleDeviceConfig:
    """BLE wristband configuration aligned with Android AppConfig.BleConfig and CTX-010."""

    device_name: str = "wristband2"
    sampling_rate: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ
    config_u: bool = True
    config_m: bool = True
    config_d: bool = False
    enable_time_sync: bool = True
    time_sync_interval_ms: int = 5_000
    time_sync_secret: str = "emg"
    scan_timeout_ms: int = 20_000
    connect_timeout_ms: int = 15_000
    handshake_timeout_ms: int = 10_000
    stall_timeout_ms: int = 15_000
    reconnect_backoff_base_ms: int = 2_000
    reconnect_backoff_max_ms: int = 30_000
    tick_unit: str = "ms"

    def __post_init__(self) -> None:
        validate_sample_rate_hz(self.sampling_rate)
        if self.tick_unit not in ("ms", "us"):
            raise ValueError("tick_unit must be ms or us")


class BleGattCommandBuilder:
    """UTF-8 JSON GATT command builder for wristband FAD1 characteristic (cmd=8/3/4/5/7)."""

    @staticmethod
    def build_config_command(
        sampling_rate: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ,
        *,
        config_u: bool = True,
        config_m: bool = True,
        config_d: bool = False,
        req_id: int = BleConstants.CONFIG_REQUEST_ID,
    ) -> bytes:
        validate_sample_rate_hz(sampling_rate)
        payload = {
            "cmd": 8,
            "req": int(req_id),
            "sr": int(sampling_rate),
            "u": bool(config_u),
            "m": bool(config_m),
            "d": bool(config_d),
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    @staticmethod
    def build_config_command_from_config(
        config: BleDeviceConfig,
        *,
        req_id: int = BleConstants.CONFIG_REQUEST_ID,
    ) -> bytes:
        return BleGattCommandBuilder.build_config_command(
            sampling_rate=config.sampling_rate,
            config_u=config.config_u,
            config_m=config.config_m,
            config_d=config.config_d,
            req_id=req_id,
        )

    @staticmethod
    def build_start_command(req_id: int = BleConstants.START_REQUEST_ID) -> bytes:
        payload = {"cmd": 3, "req": int(req_id)}
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @staticmethod
    def build_time_sync_command(secret: str, timestamp_ms: int) -> bytes:
        if not secret:
            raise ValueError("secret must not be empty for cmd=4 time sync")
        payload = {"cmd": 4, "secret": str(secret), "ts": int(timestamp_ms)}
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    @staticmethod
    def build_stop_command(req_id: int = BleConstants.STOP_REQUEST_ID) -> bytes:
        payload = {"cmd": 5, "req": int(req_id)}
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @staticmethod
    def build_load_config_command(req_id: int = BleConstants.LOAD_CONFIG_REQUEST_ID) -> bytes:
        payload = {"cmd": 7, "req": int(req_id)}
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _validate_wire_protocol(protocol: str | None) -> None:
    if protocol not in (None, BleConstants.WIRE_PROTOCOL_V2, BleConstants.WIRE_PROTOCOL_V3,
                        BleConstants.WIRE_PROTOCOL_V4):
        raise ValueError("Unknown EMG wire_protocol")


@dataclass(slots=True)
class EmgSample:
    """Single 16-channel EMG sample bound to (t_host_mono_ns, t_device_s) and source_kind."""

    source_kind: EmgSourceKind
    device_id: str
    seq_num: int
    t_host_mono_ns: int
    t_device_s: float
    tick_ms: float
    channels_uv: np.ndarray
    tick_raw: int | None = None
    tick_unit: str = "ms"
    clock_epoch_id: int = 0
    t_stream_s: float | None = None
    anchor_eligible: bool | None = None
    packet_seq: int | None = None
    wire_protocol: str | None = None

    def __post_init__(self) -> None:
        if self.source_kind not in VALID_SOURCE_KINDS:
            raise ValueError(
                f"Invalid source_kind {self.source_kind!r}; expected one of {VALID_SOURCE_KINDS}"
            )
        if not is_valid_ble_device_id(self.device_id):
            raise ValueError(f"Invalid device_id {self.device_id!r}")
        if (self.anchor_eligible is not None
                and not isinstance(self.anchor_eligible, (bool, np.bool_))):
            raise ValueError("anchor_eligible must be boolean or None")
        _validate_wire_protocol(self.wire_protocol)
        if self.packet_seq is not None and (
            not isinstance(self.packet_seq, (int, np.integer))
            or isinstance(self.packet_seq, (bool, np.bool_))
            or not 0 <= self.packet_seq < (1 << 32)
        ):
            raise ValueError("packet_seq must be uint32 or None")
        arr = np.asarray(self.channels_uv, dtype=np.float64)
        if arr.shape != (BleConstants.EMG_CHANNEL_COUNT,):
            raise ValueError(
                f"channels_uv must have shape ({BleConstants.EMG_CHANNEL_COUNT},), got {arr.shape}"
            )
        self.channels_uv = arr
        if self.tick_unit not in ("ms", "us"):
            raise ValueError("tick_unit must be ms or us")
        if self.tick_raw is None:
            self.tick_raw = round(self.tick_ms * (1000 if self.tick_unit == "us" else 1))
        if self.t_stream_s is None:
            self.t_stream_s = self.t_device_s


@dataclass(slots=True)
class EmgBatch:
    """Batch of 16-channel EMG samples with explicit source_kind isolation (D-08 / DEC-012)."""

    source_kind: EmgSourceKind
    device_id: str
    seq_start: int
    t_host_mono_ns: np.ndarray
    t_device_s: np.ndarray
    raw_uv: np.ndarray
    tick_ms: np.ndarray | None = None
    filtered_uv: np.ndarray | None = None
    tick_raw: np.ndarray | None = None
    tick_unit: str = "ms"
    clock_epoch_id: int = 0
    t_stream_s: np.ndarray | None = None
    anchor_eligible: np.ndarray | None = None
    packet_seq: np.ndarray | None = None
    wire_protocol: str | None = None

    # Internal producers have already checked identity, dtype and array shapes.
    _trusted: InitVar[bool] = field(default=False, kw_only=True)

    def __post_init__(self, _trusted: bool) -> None:
        if _trusted:
            return
        if self.source_kind not in VALID_SOURCE_KINDS:
            raise ValueError(
                f"Invalid source_kind {self.source_kind!r}; expected one of {VALID_SOURCE_KINDS}"
            )
        self.device_id = normalize_ble_device_id(self.device_id)
        if self.seq_start < 0:
            raise ValueError(f"seq_start must be >= 0, got {self.seq_start}")

        self.t_host_mono_ns = np.asarray(self.t_host_mono_ns, dtype=np.int64)
        self.t_device_s = np.asarray(self.t_device_s, dtype=np.float64)
        self.raw_uv = np.asarray(self.raw_uv, dtype=np.float64)
        if self.tick_unit not in ("ms", "us"):
            raise ValueError("tick_unit must be ms or us")

        if self.raw_uv.ndim != 2 or self.raw_uv.shape[1] != BleConstants.EMG_CHANNEL_COUNT:
            raise ValueError(
                f"raw_uv must have shape (N, {BleConstants.EMG_CHANNEL_COUNT}), "
                f"got {self.raw_uv.shape}"
            )
        n_samples = self.raw_uv.shape[0]
        if self.t_host_mono_ns.shape != (n_samples,):
            raise ValueError(
                f"t_host_mono_ns shape {self.t_host_mono_ns.shape} != ({n_samples},)"
            )
        if self.t_device_s.shape != (n_samples,):
            raise ValueError(f"t_device_s shape {self.t_device_s.shape} != ({n_samples},)")

        if self.tick_ms is None:
            self.tick_ms = self.t_device_s * 1000.0
        else:
            self.tick_ms = np.asarray(self.tick_ms, dtype=np.float64)
            if self.tick_ms.shape != (n_samples,):
                raise ValueError(f"tick_ms shape {self.tick_ms.shape} != ({n_samples},)")

        self.tick_raw = (
            np.rint(self.tick_ms * (1000 if self.tick_unit == "us" else 1)).astype(np.uint64)
            if self.tick_raw is None else np.asarray(self.tick_raw, dtype=np.uint64)
        )
        self.t_stream_s = (
            self.t_device_s.copy() if self.t_stream_s is None
            else np.asarray(self.t_stream_s, dtype=np.float64)
        )
        if self.tick_raw.shape != (n_samples,) or self.t_stream_s.shape != (n_samples,):
            raise ValueError("Raw tick and stream timestamp shapes must match sample count")

        if self.anchor_eligible is not None:
            self.anchor_eligible = np.asarray(self.anchor_eligible)
            if (self.anchor_eligible.shape != (n_samples,)
                    or self.anchor_eligible.dtype != np.bool_):
                raise ValueError("anchor_eligible must be a boolean mask of shape (N,)")

        _validate_wire_protocol(self.wire_protocol)
        if self.packet_seq is not None:
            self.packet_seq = np.asarray(self.packet_seq)
            if self.packet_seq.shape != (n_samples,) or self.packet_seq.dtype != np.uint32:
                raise ValueError("packet_seq must be uint32 of shape (N,)")

        if self.filtered_uv is not None:
            self.filtered_uv = np.asarray(self.filtered_uv, dtype=np.float64)
            if self.filtered_uv.shape != (n_samples, BleConstants.EMG_CHANNEL_COUNT):
                raise ValueError(
                    f"filtered_uv shape {self.filtered_uv.shape} != "
                    f"({n_samples}, {BleConstants.EMG_CHANNEL_COUNT})"
                )

    @property
    def sample_count(self) -> int:
        return int(self.raw_uv.shape[0])

    @property
    def seq_end(self) -> int:
        return self.seq_start + self.sample_count

    @property
    def is_mock(self) -> bool:
        return self.source_kind == "mock"

    def to_samples(self) -> list[EmgSample]:
        assert self.tick_ms is not None
        return [
            EmgSample(
                source_kind=self.source_kind,
                device_id=self.device_id,
                seq_num=self.seq_start + idx,
                t_host_mono_ns=int(self.t_host_mono_ns[idx]),
                t_device_s=float(self.t_device_s[idx]),
                tick_ms=float(self.tick_ms[idx]),
                channels_uv=self.raw_uv[idx].copy(),
                tick_raw=int(self.tick_raw[idx]), tick_unit=self.tick_unit,
                clock_epoch_id=self.clock_epoch_id, t_stream_s=float(self.t_stream_s[idx]),
                packet_seq=None if self.packet_seq is None else int(self.packet_seq[idx]),
                wire_protocol=self.wire_protocol,
                anchor_eligible=(None if self.anchor_eligible is None
                                 else bool(self.anchor_eligible[idx])),
            )
            for idx in range(self.sample_count)
        ]

    @classmethod
    def from_samples(
        cls,
        samples: Sequence[EmgSample],
        *,
        source_kind: EmgSourceKind | None = None,
        device_id: str | None = None,
        seq_start: int | None = None,
    ) -> EmgBatch:
        if not samples:
            resolved_kind: EmgSourceKind = source_kind if source_kind is not None else "mock"
            resolved_device = device_id if device_id is not None else "mock:empty"
            resolved_seq = seq_start if seq_start is not None else 0
            return cls(
                source_kind=resolved_kind,
                device_id=resolved_device,
                seq_start=resolved_seq,
                t_host_mono_ns=np.empty((0,), dtype=np.int64),
                t_device_s=np.empty((0,), dtype=np.float64),
                raw_uv=np.empty((0, BleConstants.EMG_CHANNEL_COUNT), dtype=np.float64),
                tick_ms=np.empty((0,), dtype=np.int64),
            )
        first = samples[0]
        if any((s.tick_unit, s.clock_epoch_id, s.wire_protocol, s.packet_seq is None)
               != (first.tick_unit, first.clock_epoch_id,
                   first.wire_protocol, first.packet_seq is None)
               for s in samples):
            raise ValueError("An EMG batch cannot mix clock units, epochs or wire metadata")
        resolved_kind = source_kind if source_kind is not None else first.source_kind
        resolved_device = device_id if device_id is not None else first.device_id
        resolved_seq = seq_start if seq_start is not None else first.seq_num
        return cls(
            source_kind=resolved_kind,
            device_id=resolved_device,
            seq_start=resolved_seq,
            t_host_mono_ns=np.array([s.t_host_mono_ns for s in samples], dtype=np.int64),
            t_device_s=np.array([s.t_device_s for s in samples], dtype=np.float64),
            raw_uv=np.vstack([s.channels_uv for s in samples]).astype(np.float64, copy=False),
            tick_ms=np.array([s.tick_ms for s in samples], dtype=np.float64),
            tick_raw=np.array([s.tick_raw for s in samples], dtype=np.uint64),
            tick_unit=first.tick_unit, clock_epoch_id=first.clock_epoch_id,
            wire_protocol=first.wire_protocol,
            packet_seq=(None if first.packet_seq is None else
                        np.array([s.packet_seq for s in samples], dtype=np.uint32)),
            t_stream_s=np.array([s.t_stream_s for s in samples], dtype=np.float64),
            anchor_eligible=(None if all(s.anchor_eligible is None for s in samples)
                             else np.array([
                                 True if s.anchor_eligible is None else bool(s.anchor_eligible)
                                 for s in samples])),
        )

    @staticmethod
    def concatenate_packet_seqs(batches: Sequence[EmgBatch]) -> np.ndarray | None:
        first = batches[0]
        if any((b.wire_protocol, b.packet_seq is None) !=
               (first.wire_protocol, first.packet_seq is None) for b in batches):
            raise ValueError("Cannot concatenate different wire metadata")
        return (None if first.packet_seq is None else
                np.concatenate([b.packet_seq for b in batches]))

    @staticmethod
    def concatenate_anchors(batches: Sequence[EmgBatch]) -> np.ndarray | None:
        """An omitted mask is the legacy all-eligible contract."""
        if all(batch.anchor_eligible is None for batch in batches):
            return None
        return np.concatenate([
            np.ones(batch.sample_count, dtype=np.bool_) if batch.anchor_eligible is None
            else batch.anchor_eligible for batch in batches
        ])


@dataclass(slots=True)
class EmgResampledBatch:
    """Output of one resampler call, which may include the previous epoch's tail."""

    source_kind: EmgSourceKind
    device_id: str
    seq_start: int
    sample_rate_hz: int
    t_stream_s: np.ndarray
    resampled_uv: np.ndarray
    status_mask: np.ndarray
    clock_epoch_ids: np.ndarray
    reset_before_indices: tuple[int, ...] = ()

    @property
    def sample_count(self) -> int:
        return len(self.t_stream_s)


@dataclass(slots=True)
class EmgStandardizedBatch:
    """Session-global output rows from one clock epoch after business filtering."""

    source_kind: EmgSourceKind
    device_id: str
    seq_start: int
    clock_epoch_id: int
    sample_rate_hz: int
    t_stream_s: np.ndarray
    resampled_uv: np.ndarray
    filtered_uv: np.ndarray | None
    sample_status: np.ndarray

    @property
    def sample_count(self) -> int:
        return len(self.t_stream_s)


@dataclass(frozen=True, slots=True)
class RawQualityInterval:
    """Physical gap or epoch transition on the raw stream clock."""

    start_s: float
    end_s: float
    clock_epoch: int
    interval_type: Literal["dropout_gap", "epoch_break"]


@dataclass(slots=True)
class EmgRecordedPacket:
    """Independently deliver raw arrivals or standardized rows to storage."""

    raw_batch: EmgBatch | None = None
    standardized_batch: EmgStandardizedBatch | None = None
    raw_quality_intervals: tuple[RawQualityInterval, ...] = ()


@dataclass(frozen=True, slots=True)
class EmgQualityMetrics:
    """Immutable EMG stream quality and anomaly snapshot for GUI telemetry and quality.json."""

    source_kind: EmgSourceKind
    device_id: str
    nominal_sample_rate_hz: int
    effective_hz: float
    total_packets: int
    valid_packets: int
    malformed_packets: int
    empty_packets: int
    valid_samples: int
    invalid_header_count: int
    truncated_segment_count: int
    channel_mismatch_count: int
    non_positive_tick_count: int
    regression_tick_count: int
    duplicate_tick_count: int
    tick_jump_count: int
    estimated_missing_samples: int
    max_gap_ms: float
    max_host_gap_ms: float
    first_tick_ms: float | None
    last_tick_ms: float | None
    first_host_mono_ns: int | None
    last_host_mono_ns: int | None
    captured_mono_ns: int = field(default_factory=host_monotonic_ns)
    tick_unit: str = "ms"
    first_tick_raw: int | None = None
    last_tick_raw: int | None = None
    clock_epoch_count: int = 0
    clock_epochs: tuple[dict, ...] = ()
    active_wire_protocol: str | None = None
    v2_packets: int = 0
    v3_packets: int = 0
    v4_packets: int = 0
    protocol_mismatch_count: int = 0
    invalid_delta_count: int = 0


    @property
    def is_mock(self) -> bool:
        return self.source_kind == "mock"

    @property
    def has_tick_anomalies(self) -> bool:
        return (self.non_positive_tick_count + self.regression_tick_count) > 0


@dataclass(slots=True)
class EmgStreamDiagnostics:
    """Mutable FAD3 parser and stream arrival diagnostics accumulator."""

    nominal_sample_rate_hz: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ
    total_packets: int = 0
    valid_packets: int = 0
    malformed_packets: int = 0
    empty_packets: int = 0
    valid_samples: int = 0
    invalid_header_count: int = 0
    truncated_segment_count: int = 0
    channel_mismatch_count: int = 0
    non_positive_tick_count: int = 0
    regression_tick_count: int = 0
    duplicate_tick_count: int = 0
    tick_jump_count: int = 0
    estimated_missing_samples: int = 0
    max_gap_ms: float = 0.0
    max_host_gap_ms: float = 0.0
    first_host_mono_ns: int | None = None
    last_host_mono_ns: int | None = None
    first_packet_samples: int = 0
    first_tick_ms: float | None = None
    last_tick_ms: float | None = None
    effective_hz: float = 0.0
    tick_unit: str = "ms"
    first_tick_raw: int | None = None
    last_tick_raw: int | None = None
    clock_epoch_count: int = 0
    clock_epochs: list[dict] = field(default_factory=list)
    active_wire_protocol: str | None = None
    v2_packets: int = 0
    v3_packets: int = 0
    v4_packets: int = 0
    protocol_mismatch_count: int = 0
    invalid_delta_count: int = 0


    def reset(self) -> None:
        self.total_packets = 0
        self.valid_packets = 0
        self.malformed_packets = 0
        self.empty_packets = 0
        self.valid_samples = 0
        self.invalid_header_count = 0
        self.truncated_segment_count = 0
        self.channel_mismatch_count = 0
        self.non_positive_tick_count = 0
        self.regression_tick_count = 0
        self.duplicate_tick_count = 0
        self.tick_jump_count = 0
        self.estimated_missing_samples = 0
        self.max_gap_ms = 0.0
        self.max_host_gap_ms = 0.0
        self.first_host_mono_ns = None
        self.last_host_mono_ns = None
        self.first_packet_samples = 0
        self.first_tick_ms = None
        self.last_tick_ms = None
        self.effective_hz = 0.0
        self.first_tick_raw = None
        self.last_tick_raw = None
        self.clock_epoch_count = 0
        self.clock_epochs.clear()
        self.active_wire_protocol = None
        self.v2_packets = self.v3_packets = self.v4_packets = 0
        self.protocol_mismatch_count = self.invalid_delta_count = 0

    def update_effective_hz(self) -> float:
        """Recompute real-time effective arrival rate (Hz) from host or device tick span."""
        if (
            self.first_host_mono_ns is not None
            and self.last_host_mono_ns is not None
            and self.last_host_mono_ns > self.first_host_mono_ns
        ):
            elapsed_s = (self.last_host_mono_ns - self.first_host_mono_ns) / 1_000_000_000.0
            samples_after_first = self.valid_samples - self.first_packet_samples
            if elapsed_s > 0.0 and samples_after_first > 0:
                self.effective_hz = samples_after_first / elapsed_s
                return self.effective_hz

        if (
            self.clock_epoch_count <= 1
            and self.first_tick_ms is not None
            and self.last_tick_ms is not None
            and self.last_tick_ms > self.first_tick_ms
            and self.valid_samples > 1
        ):
            device_elapsed_s = (self.last_tick_ms - self.first_tick_ms) / 1000.0
            if device_elapsed_s > 0.0:
                self.effective_hz = (self.valid_samples - 1) / device_elapsed_s
                return self.effective_hz

        return self.effective_hz

    def to_quality_metrics(
        self,
        *,
        source_kind: EmgSourceKind,
        device_id: str,
        include_clock_epochs: bool = True,
    ) -> EmgQualityMetrics:
        return EmgQualityMetrics(
            source_kind=source_kind,
            device_id=normalize_ble_device_id(device_id),
            nominal_sample_rate_hz=self.nominal_sample_rate_hz,
            effective_hz=self.effective_hz,
            active_wire_protocol=self.active_wire_protocol,
            v2_packets=self.v2_packets, v3_packets=self.v3_packets, v4_packets=self.v4_packets,
            protocol_mismatch_count=self.protocol_mismatch_count,
            invalid_delta_count=self.invalid_delta_count,
            total_packets=self.total_packets,
            valid_packets=self.valid_packets,
            malformed_packets=self.malformed_packets,
            empty_packets=self.empty_packets,
            valid_samples=self.valid_samples,
            invalid_header_count=self.invalid_header_count,
            truncated_segment_count=self.truncated_segment_count,
            channel_mismatch_count=self.channel_mismatch_count,
            non_positive_tick_count=self.non_positive_tick_count,
            regression_tick_count=self.regression_tick_count,
            duplicate_tick_count=self.duplicate_tick_count,
            tick_jump_count=self.tick_jump_count,
            estimated_missing_samples=self.estimated_missing_samples,
            max_gap_ms=self.max_gap_ms,
            max_host_gap_ms=self.max_host_gap_ms,
            first_tick_ms=self.first_tick_ms,
            last_tick_ms=self.last_tick_ms,
            first_host_mono_ns=self.first_host_mono_ns,
            last_host_mono_ns=self.last_host_mono_ns,
            tick_unit=self.tick_unit, first_tick_raw=self.first_tick_raw,
            last_tick_raw=self.last_tick_raw, clock_epoch_count=self.clock_epoch_count,
            clock_epochs=(tuple(dict(epoch) for epoch in self.clock_epochs)
                          if include_clock_epochs else ()),
        )
