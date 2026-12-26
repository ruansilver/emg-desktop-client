"""Pure V5 (0x05) EMG BLE GATT constants, protocol contracts, batch models, and diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field, replace
from enum import IntEnum, IntFlag
from typing import Literal

import numpy as np

from emg_client.config.models import (
    MAX_HARDWARE_SAMPLE_RATE_HZ,
    MIN_HARDWARE_SAMPLE_RATE_HZ,
    ConfigValidationError,
    EmgConfig,
)
from emg_client.platform_adapters.base import is_valid_ble_device_id, normalize_ble_device_id
from emg_client.platform_adapters.clock import host_monotonic_ns

EmgSourceKind = Literal["mock", "ble"]
VALID_SOURCE_KINDS: tuple[EmgSourceKind, ...] = ("mock", "ble")

# Intan RHS2116 AC amplifier fixed gain scale: 0.195 uV/LSB (offset binary midpoint 32768).
RHS2116_LSB_UV: float = 0.195

V5_SUPPORTED_RATES_HZ: tuple[int, ...] = (250, 500, 1000, 1200, 2000)
V5_RATE_CODE_TO_HZ = dict(enumerate(V5_SUPPORTED_RATES_HZ))
# RHS2116 k_rate_default_bw: hardware Hz -> (analog fH in Hz, register table index).
V5_DEFAULT_FH_BY_RATE = {
    250: (100, 16), 500: (200, 14), 1000: (500, 11), 1200: (500, 11), 2000: (500, 11),
}
V5_HZ_TO_RATE_CODE: dict[int, int] = {hz: code for code, hz in V5_RATE_CODE_TO_HZ.items()}


class V5Opcode(IntEnum):
    """V5 FAD1/FAD2 control-plane opcodes (03-上下位机通信协议.md §4)."""

    GET_INFO_PAGE = 0x01
    SET_CONFIG = 0x02
    START_STREAM = 0x03
    MARK = 0x04
    STOP_STREAM = 0x05
    CLOCK_PROBE = 0x06
    GET_STATS = 0x07
    QUERY_TXN = 0x08
    RESP_FLAG = 0x80
    ERROR = 0xFF


class V5ErrCode(IntEnum):
    """Unified V5 FAD2 error codes (0x00..0x0B)."""

    OK = 0x00
    BAD_FORMAT = 0x01
    HW_NOT_READY = 0x02
    NOT_SUBSCRIBED = 0x03
    MTU_TOO_SMALL = 0x04
    BUSY_STREAMING = 0x05
    INVALID_PARAM = 0x06
    REG_VERIFY_FAIL = 0x07
    STREAM_MISMATCH = 0x08
    TXN_CONFLICT = 0x09
    OTA_ACTIVE = 0x0A
    NO_SUCH_PAGE = 0x0B


class V5CapFlags(IntFlag):
    """FAD0 capability bitmask (bytes 2..3)."""

    HW_TIMER = 1 << 0
    CLOCK_PROBE = 1 << 1
    MARK = 1 << 2
    LARGE_PKT_TEST = 1 << 3
    OTA = 1 << 4
    VALID_MASK = 0x001F


class V5HwState(IntEnum):
    """FAD0 hardware state byte (byte 4)."""

    IDLE_READY = 0x00
    STREAMING = 0x01
    DRAINING = 0x02
    FAULT_BASE = 0x80


class V5MarkKind(IntEnum):
    """MARK command kind byte."""

    RECORD_START = 0x01
    RECORD_END = 0x02


class V5DspFlags(IntFlag):
    """SET_CONFIG dsp_flags byte."""

    ENABLE = 1 << 0
    RESET_ONCE = 1 << 5
    VALID_MASK = 0x3F


class V5Fad3Flags(IntFlag):
    """FAD3 flags_count byte flag bits (bits 4..7)."""

    SHORT_TAIL = 1 << 4
    TIMING_ANOMALY = 1 << 5
    QUEUE_WARN = 1 << 6
    RESERVED = 1 << 7
    VALID_MASK = 0x70


def encode_v5_dsp_flags(*, enable: bool = True, cutoff: int = 5, reset_once: bool = True) -> int:
    """Pack RHS2116 on-chip DSP offset removal settings into V5 SET_CONFIG dsp_flags byte."""
    if not (0 <= int(cutoff) <= 15):
        raise ValueError(f"dsp cutoff must be in 0..15, got {cutoff}")
    val = (int(cutoff) << 1)
    if enable:
        val |= int(V5DspFlags.ENABLE)
    if reset_once:
        val |= int(V5DspFlags.RESET_ONCE)
    return val


def decode_v5_dsp_flags(flags: int) -> tuple[bool, int, bool]:
    """Unpack V5 SET_CONFIG dsp_flags into (enable, cutoff, reset_once)."""
    raw = int(flags)
    if raw & ~int(V5DspFlags.VALID_MASK):
        raise ValueError(f"Reserved bits set in V5 dsp_flags: 0x{raw:02X}")
    return (
        bool(raw & int(V5DspFlags.ENABLE)),
        (raw >> 1) & 0x0F,
        bool(raw & int(V5DspFlags.RESET_ONCE)),
    )


def ble_rate_suggestion(config: EmgConfig) -> int | None:
    """Suggest a correction only if it preserves the entire output and filter setup."""
    try:
        replace(config, sample_rate_hz=1000).validate()
    except ConfigValidationError:
        return None
    return 1000


def ble_rate_error(config: EmgConfig) -> str:
    """Legacy and Mock rates are loadable. Only an executable BLE request needs a V5 code."""
    hz = config.sample_rate_hz
    if config.source_kind != "ble" or (type(hz) is int and hz in V5_SUPPORTED_RATES_HZ):
        return ""
    reason = f"腕带不支持 {hz} Hz。"
    suggestion = ble_rate_suggestion(config)
    if suggestion is None:
        return reason + "请重新选择硬件采样率。"
    return reason + f"请把“硬件标称采样率”改为 {suggestion} Hz 后重新连接。"


def rate_hz_to_v5_code(sample_rate_hz: int) -> int:
    """Convert V5 supported hardware sampling rate (Hz) to rate_code (0..4)."""
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise ValueError(f"sample_rate_hz must be int, got {sample_rate_hz!r}")
    if sample_rate_hz not in V5_HZ_TO_RATE_CODE:
        raise ValueError(
            f"Unsupported V5 sample rate {sample_rate_hz} Hz; "
            f"supported rates: {V5_SUPPORTED_RATES_HZ}"
        )
    return V5_HZ_TO_RATE_CODE[sample_rate_hz]


def v5_code_to_rate_hz(rate_code: int) -> int:
    """Convert V5 rate_code (0..4) to hardware sampling rate in Hz."""
    if isinstance(rate_code, bool) or not isinstance(rate_code, int):
        raise ValueError(f"rate_code must be int, got {rate_code!r}")
    if rate_code not in V5_RATE_CODE_TO_HZ:
        raise ValueError(f"Unsupported V5 rate_code {rate_code}; expected 0..4")
    return V5_RATE_CODE_TO_HZ[rate_code]


class BleConstants:
    """Pure V5 (0x05) BLE GATT protocol constants aligned byte-for-byte with firmware v5_proto.h."""

    PROTO_VER: int = 0x05
    PROTO_MINOR: int = 0x01
    PACKET_HEADER: int = PROTO_VER
    WIRE_PROTOCOL_V5: str = "fad3_v5_0x05"

    # Frame & ATT MTU bounds
    ATT_HEADER_BYTES: int = 3
    FAD0_LEN: int = 20
    CTRL_HDR_LEN: int = 4
    CTRL_MAX_LEN: int = 20
    ERR_RESP_LEN: int = 8
    FAD3_HDR_LEN: int = 20
    FAD3_MIN_N: int = 1
    FAD3_DEFAULT_MAX_N: int = 6
    FAD3_ABS_MAX_N: int = 14
    FAD3_MIN_MTU: int = 55   # 21 + 34 * 1
    FAD3_MAX_LEN: int = 494  # 18 + 34 * 14
    FAD3_MAX_DELTA_US: int = 65535
    FAD3_COUNT_MASK: int = 0x0F

    # Request / response exact byte lengths
    REQ_GET_INFO_PAGE_LEN: int = 5
    RESP_GET_INFO_PAGE_LEN: int = 20
    REQ_SET_CONFIG_LEN: int = 10
    RESP_SET_CONFIG_LEN: int = 12
    REQ_START_STREAM_LEN: int = 6
    RESP_START_STREAM_LEN: int = 18
    REQ_MARK_LEN: int = 8
    RESP_MARK_LEN: int = 20
    REQ_STOP_STREAM_LEN: int = 8
    RESP_STOP_STREAM_LEN: int = 20
    REQ_CLOCK_PROBE_LEN: int = 4
    RESP_CLOCK_PROBE_LEN: int = 20
    REQ_GET_STATS_LEN: int = 8
    RESP_GET_STATS_LEN: int = 20
    REQ_QUERY_TXN_LEN: int = 6

    # Physical & hardware constants
    EMG_CHANNEL_COUNT: int = 16
    EMG_RAW_MIDPOINT: int = 32768
    RHS2116_LSB_UV: float = RHS2116_LSB_UV
    EMG_UV_SCALE: float = RHS2116_LSB_UV
    EMG_SCALE_UV: float = RHS2116_LSB_UV
    RING_CAPACITY_DEFAULT: int = 512
    SUPPORTED_RATES_MASK_ALL: int = 0x1F
    BATTERY_UNKNOWN: int = 0xFF
    FILTER_CODE_AUTO: int = 0xFF
    INFO_PAGE_COUNT: int = 3
    STATS_PAGE_COUNT: int = 3

    # Buffering & DEC-017 reorder bounds
    NOTIFICATION_QUEUE_SIZE_DEFAULT: int = 16384
    EARLY_PACKET_BUFFER_MAX: int = 64
    REORDER_WINDOW_DEFAULT_S: float = 0.15
    REORDER_WINDOW_MIN_S: float = 0.0
    REORDER_WINDOW_MAX_S: float = 0.5
    MARK_DRAIN_MAX_S: float = 2.5

    MIN_SAMPLE_RATE_HZ: int = MIN_HARDWARE_SAMPLE_RATE_HZ
    MAX_SAMPLE_RATE_HZ: int = MAX_HARDWARE_SAMPLE_RATE_HZ
    DEFAULT_SAMPLE_RATE_HZ: int = 1000
    REQUEST_MTU: int = 247

    # GATT Service & Characteristics (0xFADE: 0xFAD0..0xFAD3)
    SERVICE_UUID_PRIMARY: str = "0000fade-0000-1000-8000-00805f9b34fb"
    CHAR_CAPS_READ: str = "0000fad0-0000-1000-8000-00805f9b34fb"
    CHAR_CMD_WRITE: str = "0000fad1-0000-1000-8000-00805f9b34fb"
    CHAR_RESP_NOTIFY: str = "0000fad2-0000-1000-8000-00805f9b34fb"
    CHAR_EMG_NOTIFY: str = "0000fad3-0000-1000-8000-00805f9b34fb"

    SERVICE_UUID_BATTERY: str = "0000180f-0000-1000-8000-00805f9b34fb"
    CHAR_BATTERY_LEVEL: str = "00002a19-0000-1000-8000-00805f9b34fb"


def validate_sample_rate_hz(sample_rate_hz: int) -> int:
    """Validate that EMG sample rate is an integer within configured bounds."""
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise ValueError(f"sample_rate_hz must be an integer, got {sample_rate_hz!r}")
    if not (BleConstants.MIN_SAMPLE_RATE_HZ <= sample_rate_hz <= BleConstants.MAX_SAMPLE_RATE_HZ):
        raise ValueError(
            f"sample_rate_hz must be between {BleConstants.MIN_SAMPLE_RATE_HZ} and "
            f"{BleConstants.MAX_SAMPLE_RATE_HZ} Hz, got {sample_rate_hz}"
        )
    return sample_rate_hz


# ---------------------------------------------------------------------------
# Pure V5 GATT Structured Models (FAD0 / FAD1 / FAD2 / FAD3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class V5Fad0Capabilities:
    """Decoded 20-byte 0xFAD0 read-only capability summary."""

    proto_ver: int
    proto_minor: int
    cap_flags: int
    hw_state: int
    supported_rates_mask: int
    effective_mtu: int
    boot_id: int
    active_stream_id: int
    active_cfg_ver: int
    ring_capacity: int
    default_max_pkt_n: int
    battery_pct: int

    @property
    def is_hw_fault(self) -> bool:
        return self.hw_state >= int(V5HwState.FAULT_BASE)

    @property
    def hw_fault_code(self) -> int | None:
        return (self.hw_state - int(V5HwState.FAULT_BASE)) if self.is_hw_fault else None

    @property
    def battery_level(self) -> int | None:
        return None if self.battery_pct == BleConstants.BATTERY_UNKNOWN else self.battery_pct

    @property
    def supported_rates_hz(self) -> tuple[int, ...]:
        return tuple(
            hz
            for code, hz in V5_RATE_CODE_TO_HZ.items()
            if (self.supported_rates_mask & (1 << code)) != 0
        )


@dataclass(frozen=True, slots=True)
class V5ErrorResponse:
    """Decoded 8-byte 0xFAD2 unified error response (opcode = 0xFF)."""

    txn_id: int
    orig_opcode: int
    err_code: V5ErrCode
    detail_u16: int


@dataclass(frozen=True, slots=True)
class V5InfoPageResponse:
    """Decoded 20-byte 0xFAD2 GET_INFO_PAGE response."""

    txn_id: int
    page_id: int
    total_pages: int
    data: bytes


@dataclass(frozen=True, slots=True)
class V5DeviceInfo:
    """Combined parsed metadata from GET_INFO_PAGE(0..2)."""

    device_uid_hex: str
    git_commit_hex: str
    board_type: int
    hw_rev: int
    fw_version: tuple[int, int, int]
    build_flags: int
    build_date: str
    tx_phy: int
    rx_phy: int
    dle_tx_len: int
    dle_rx_len: int
    conn_interval_1250us: int
    rhs_regs: tuple[int, int, int, int, int, int]
    reg_flags: int
    hw_ready_mask: int

    @property
    def fw_version_str(self) -> str:
        return f"{self.fw_version[0]}.{self.fw_version[1]}.{self.fw_version[2]}"

    @property
    def conn_interval_ms(self) -> float:
        return self.conn_interval_1250us * 1.25


@dataclass(frozen=True, slots=True)
class V5SetConfigResponse:
    """Decoded 12-byte 0xFAD2 SET_CONFIG response."""

    txn_id: int
    cfg_ver: int
    rate_code: int
    eff_fl_code: int
    eff_fh_code: int
    eff_dsp: int
    eff_max_pkt_n: int
    rsv: int = 0

    @property
    def sample_rate_hz(self) -> int:
        return v5_code_to_rate_hz(self.rate_code)


@dataclass(frozen=True, slots=True)
class V5StartStreamResponse:
    """Decoded 18-byte 0xFAD2 START_STREAM response."""

    txn_id: int
    stream_id: int
    active_cfg_ver: int
    eff_n_max: int
    flags: int
    start_t_us: int


@dataclass(frozen=True, slots=True)
class V5MarkResponse:
    """Decoded 20-byte 0xFAD2 MARK response."""

    txn_id: int
    status: int
    mark_kind: V5MarkKind
    stream_id: int
    mark_slot: int
    mark_time_us: int


@dataclass(frozen=True, slots=True)
class V5StopStreamResponse:
    """Decoded 20-byte 0xFAD2 STOP_STREAM response."""

    txn_id: int
    stream_id: int
    end_slot: int
    drained_flag: int
    rsv: int
    stop_t_us: int


@dataclass(frozen=True, slots=True)
class V5ClockProbeResponse:
    """Decoded 20-byte 0xFAD2 CLOCK_PROBE response."""

    txn_id: int
    t2_us: int
    t3_us: int


@dataclass(frozen=True, slots=True)
class V5ClockProbeSample:
    """Host-paired 4-timestamp CLOCK_PROBE sample (T1_ns, T2_us, T3_us, T4_ns)."""

    txn_id: int
    t1_host_ns: int
    t2_dev_us: int
    t3_dev_us: int
    t4_host_ns: int

    @property
    def host_rtt_us(self) -> float:
        return (self.t4_host_ns - self.t1_host_ns) / 1000.0

    @property
    def device_dwell_us(self) -> int:
        return self.t3_dev_us - self.t2_dev_us

    @property
    def net_rtt_us(self) -> float:
        return self.host_rtt_us - float(self.device_dwell_us)


@dataclass(frozen=True, slots=True)
class V5StatsPage0:
    """GET_STATS page 0 metrics."""

    total_sched_slots: int
    missed_period_slots: int
    spi_error_slots: int


@dataclass(frozen=True, slots=True)
class V5StatsPage1:
    """GET_STATS page 1 metrics."""

    ring_drop_slots: int
    tx_discard_slots: int
    first_submit_samples: int


@dataclass(frozen=True, slots=True)
class V5StatsPage2:
    """GET_STATS page 2 metrics."""

    tx_packets_submitted: int
    ring_high_watermark: int
    pending_samples: int
    oldest_age_ms: int
    timing_anomaly_slots: int


@dataclass(frozen=True, slots=True)
class V5GetStatsPageResponse:
    """Decoded 20-byte 0xFAD2 GET_STATS single-page response."""

    txn_id: int
    stream_id: int
    snapshot_id: int
    page_id: int
    metrics: bytes


@dataclass(frozen=True, slots=True)
class V5DeviceStatsSnapshot:
    """Consistent 3-page GET_STATS snapshot sharing one snapshot_id."""

    stream_id: int
    snapshot_id: int
    page0: V5StatsPage0
    page1: V5StatsPage1
    page2: V5StatsPage2


@dataclass(frozen=True, slots=True)
class V5Fad3Frame:
    """Decoded V5 0xFAD3 data frame (20-byte fixed header + delta_us + adc[N][16])."""

    version: int
    count: int
    flags: int
    stream_id: int
    packet_seq: int
    first_slot: int
    t0_us: int
    delta_us: tuple[int, ...]
    adc: np.ndarray
    t_host_mono_ns: int | None = None

    @property
    def slots(self) -> tuple[int, ...]:
        return tuple((self.first_slot + i) & 0xFFFFFFFF for i in range(self.count))

    @property
    def timestamps_us(self) -> tuple[int, ...]:
        return (self.t0_us, *(self.t0_us + d for d in self.delta_us))

    @property
    def is_short_tail(self) -> bool:
        return bool(self.flags & int(V5Fad3Flags.SHORT_TAIL))

    @property
    def has_timing_anomaly(self) -> bool:
        return bool(self.flags & int(V5Fad3Flags.TIMING_ANOMALY))

    @property
    def has_queue_warn(self) -> bool:
        return bool(self.flags & int(V5Fad3Flags.QUEUE_WARN))


@dataclass(frozen=True, slots=True)
class SlotGapInterval:
    """Compact confirmed missing-slot interval [start_slot, end_slot) (zero gap array alloc)."""

    stream_id: int
    start_slot: int
    end_slot: int
    settled_host_ns: int
    reason: str = "reorder_timeout"
    clock_epoch: int = 0
    start_s: float = 0.0
    end_s: float = 0.0

    @property
    def missing_count(self) -> int:
        return max(0, self.end_slot - self.start_slot)


@dataclass(frozen=True, slots=True)
class BleDeviceConfig:
    """Pure V5 BLE wristband device & control-plane configuration."""

    device_name: str = "wristband2"
    sampling_rate: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ
    fl_code: int = BleConstants.FILTER_CODE_AUTO
    fh_code: int = BleConstants.FILTER_CODE_AUTO
    dsp_enable: bool = True
    dsp_cutoff: int = 5
    dsp_reset_once: bool = True
    max_pkt_n: int = BleConstants.FAD3_DEFAULT_MAX_N
    scan_timeout_ms: int = 20_000
    connect_timeout_ms: int = 15_000
    handshake_timeout_ms: int = 3_000
    command_timeout_ms: int = 2_000
    query_txn_retries: int = 2
    drain_timeout_ms: int = 1_500
    stall_timeout_ms: int = 15_000
    reconnect_backoff_base_ms: int = 2_000
    reconnect_backoff_max_ms: int = 30_000
    tick_unit: str = "us"

    def __post_init__(self) -> None:
        validate_sample_rate_hz(self.sampling_rate)
        if self.tick_unit != "us":
            raise ValueError(f"V5 protocol requires tick_unit='us', got {self.tick_unit!r}")
        if not (0 <= self.max_pkt_n <= BleConstants.FAD3_ABS_MAX_N):
            raise ValueError(f"max_pkt_n must be in 0..{BleConstants.FAD3_ABS_MAX_N}")
        if not (0 <= self.dsp_cutoff <= 15):
            raise ValueError("dsp_cutoff must be in 0..15")
        if not (0 <= self.fl_code <= 0xFF and 0 <= self.fh_code <= 0xFF):
            raise ValueError("fl_code and fh_code must be uint8")

    @property
    def dsp_flags(self) -> int:
        return encode_v5_dsp_flags(
            enable=self.dsp_enable,
            cutoff=self.dsp_cutoff,
            reset_once=self.dsp_reset_once,
        )


def _validate_wire_protocol(protocol: str | None) -> None:
    if protocol not in (None, BleConstants.WIRE_PROTOCOL_V5):
        raise ValueError(
            f"Unsupported EMG wire_protocol {protocol!r}; "
            f"only pure V5 ({BleConstants.WIRE_PROTOCOL_V5!r}) is supported"
        )


@dataclass(slots=True)
class EmgSample:
    """Single 16-channel V5 EMG sample bound to (t_host_mono_ns, t_device_s, stream_id, slot)."""

    source_kind: EmgSourceKind
    device_id: str
    seq_num: int
    t_host_mono_ns: int
    t_device_s: float
    tick_ms: float
    channels_uv: np.ndarray
    tick_raw: int | None = None
    tick_unit: str = "us"
    clock_epoch_id: int = 0
    t_stream_s: float | None = None
    anchor_eligible: bool | None = None
    packet_seq: int | None = None
    wire_protocol: str | None = BleConstants.WIRE_PROTOCOL_V5
    stream_id: int | None = None
    slot_num: int | None = None
    raw_adc: np.ndarray | None = None
    frame_flags: int = 0

    def __post_init__(self) -> None:
        if self.source_kind not in VALID_SOURCE_KINDS:
            raise ValueError(
                f"Invalid source_kind {self.source_kind!r}; expected one of {VALID_SOURCE_KINDS}"
            )
        if not is_valid_ble_device_id(self.device_id):
            raise ValueError(f"Invalid device_id {self.device_id!r}")
        if (
            self.anchor_eligible is not None
            and not isinstance(self.anchor_eligible, (bool, np.bool_))
        ):
            raise ValueError("anchor_eligible must be boolean or None")
        _validate_wire_protocol(self.wire_protocol)
        if self.packet_seq is not None and (
            not isinstance(self.packet_seq, (int, np.integer))
            or isinstance(self.packet_seq, (bool, np.bool_))
            or not 0 <= int(self.packet_seq) < (1 << 32)
        ):
            raise ValueError("packet_seq must be uint32 or None")
        if self.stream_id is not None and not (1 <= int(self.stream_id) <= 0xFFFF):
            raise ValueError("stream_id must be in 1..65535 or None")
        if self.slot_num is not None and not (0 <= int(self.slot_num) < (1 << 32)):
            raise ValueError("slot_num must be uint32 or None")
        arr = np.asarray(self.channels_uv, dtype=np.float64)
        if arr.shape != (BleConstants.EMG_CHANNEL_COUNT,):
            raise ValueError(
                f"channels_uv must have shape ({BleConstants.EMG_CHANNEL_COUNT},), got {arr.shape}"
            )
        self.channels_uv = arr
        if self.raw_adc is not None:
            adc = np.asarray(self.raw_adc, dtype=np.uint16)
            if adc.shape != (BleConstants.EMG_CHANNEL_COUNT,):
                raise ValueError(
                    f"raw_adc must have shape ({BleConstants.EMG_CHANNEL_COUNT},), got {adc.shape}"
                )
            self.raw_adc = adc
        if self.tick_unit != "us":
            raise ValueError(f"V5 EmgSample requires tick_unit='us', got {self.tick_unit!r}")
        if self.tick_raw is None:
            self.tick_raw = round(self.tick_ms * 1000)
        if self.t_stream_s is None:
            self.t_stream_s = self.t_device_s


@dataclass(slots=True)
class EmgBatch:
    """Batch of 16-channel V5 EMG samples with explicit source_kind and slot/stream identity."""

    source_kind: EmgSourceKind
    device_id: str
    seq_start: int
    t_host_mono_ns: np.ndarray
    t_device_s: np.ndarray
    raw_uv: np.ndarray
    tick_ms: np.ndarray | None = None
    filtered_uv: np.ndarray | None = None
    tick_raw: np.ndarray | None = None
    tick_unit: str = "us"
    clock_epoch_id: int = 0
    t_stream_s: np.ndarray | None = None
    anchor_eligible: np.ndarray | None = None
    packet_seq: np.ndarray | None = None
    wire_protocol: str | None = BleConstants.WIRE_PROTOCOL_V5
    stream_id: int | None = None
    slot_nums: np.ndarray | None = None
    raw_adc: np.ndarray | None = None
    frame_flags: np.ndarray | None = None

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
        if self.tick_unit != "us":
            raise ValueError(f"V5 EmgBatch requires tick_unit='us', got {self.tick_unit!r}")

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
            np.rint(self.tick_ms * 1000.0).astype(np.uint64)
            if self.tick_raw is None
            else np.asarray(self.tick_raw, dtype=np.uint64)
        )
        self.t_stream_s = (
            self.t_device_s.copy()
            if self.t_stream_s is None
            else np.asarray(self.t_stream_s, dtype=np.float64)
        )
        if self.tick_raw.shape != (n_samples,) or self.t_stream_s.shape != (n_samples,):
            raise ValueError("Raw tick and stream timestamp shapes must match sample count")

        if self.anchor_eligible is not None:
            self.anchor_eligible = np.asarray(self.anchor_eligible)
            if (
                self.anchor_eligible.shape != (n_samples,)
                or self.anchor_eligible.dtype != np.bool_
            ):
                raise ValueError("anchor_eligible must be a boolean mask of shape (N,)")

        _validate_wire_protocol(self.wire_protocol)
        if self.packet_seq is not None:
            self.packet_seq = np.asarray(self.packet_seq)
            if self.packet_seq.shape != (n_samples,) or self.packet_seq.dtype != np.uint32:
                raise ValueError("packet_seq must be uint32 of shape (N,)")

        if self.stream_id is not None and not (1 <= int(self.stream_id) <= 0xFFFF):
            raise ValueError("stream_id must be in 1..65535 or None")

        if self.slot_nums is not None:
            self.slot_nums = np.asarray(self.slot_nums, dtype=np.uint32)
            if self.slot_nums.shape != (n_samples,):
                raise ValueError(f"slot_nums shape {self.slot_nums.shape} != ({n_samples},)")

        if self.raw_adc is not None:
            self.raw_adc = np.asarray(self.raw_adc, dtype=np.uint16)
            if self.raw_adc.shape != (n_samples, BleConstants.EMG_CHANNEL_COUNT):
                raise ValueError(
                    f"raw_adc shape {self.raw_adc.shape} != "
                    f"({n_samples}, {BleConstants.EMG_CHANNEL_COUNT})"
                )

        if self.frame_flags is not None:
            self.frame_flags = np.asarray(self.frame_flags, dtype=np.uint8)
            if self.frame_flags.shape != (n_samples,):
                raise ValueError(
                    f"frame_flags shape {self.frame_flags.shape} != ({n_samples},)"
                )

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
        assert self.tick_raw is not None
        assert self.t_stream_s is not None
        return [
            EmgSample(
                source_kind=self.source_kind,
                device_id=self.device_id,
                seq_num=self.seq_start + idx,
                t_host_mono_ns=int(self.t_host_mono_ns[idx]),
                t_device_s=float(self.t_device_s[idx]),
                tick_ms=float(self.tick_ms[idx]),
                channels_uv=self.raw_uv[idx].copy(),
                tick_raw=int(self.tick_raw[idx]),
                tick_unit=self.tick_unit,
                clock_epoch_id=self.clock_epoch_id,
                t_stream_s=float(self.t_stream_s[idx]),
                packet_seq=None if self.packet_seq is None else int(self.packet_seq[idx]),
                wire_protocol=self.wire_protocol,
                anchor_eligible=(
                    None if self.anchor_eligible is None else bool(self.anchor_eligible[idx])
                ),
                stream_id=self.stream_id,
                slot_num=None if self.slot_nums is None else int(self.slot_nums[idx]),
                raw_adc=None if self.raw_adc is None else self.raw_adc[idx].copy(),
                frame_flags=0 if self.frame_flags is None else int(self.frame_flags[idx]),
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
                tick_ms=np.empty((0,), dtype=np.float64),
            )
        first = samples[0]
        if any(
            (
                s.tick_unit,
                s.clock_epoch_id,
                s.wire_protocol,
                s.packet_seq is None,
                s.stream_id,
                s.slot_num is None,
                s.raw_adc is None,
            )
            != (
                first.tick_unit,
                first.clock_epoch_id,
                first.wire_protocol,
                first.packet_seq is None,
                first.stream_id,
                first.slot_num is None,
                first.raw_adc is None,
            )
            for s in samples
        ):
            raise ValueError("An EMG batch cannot mix clock units, epochs, streams or wire meta")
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
            tick_unit=first.tick_unit,
            clock_epoch_id=first.clock_epoch_id,
            wire_protocol=first.wire_protocol,
            packet_seq=(
                None
                if first.packet_seq is None
                else np.array([s.packet_seq for s in samples], dtype=np.uint32)
            ),
            t_stream_s=np.array([s.t_stream_s for s in samples], dtype=np.float64),
            anchor_eligible=(
                None
                if all(s.anchor_eligible is None for s in samples)
                else np.array(
                    [
                        True if s.anchor_eligible is None else bool(s.anchor_eligible)
                        for s in samples
                    ]
                )
            ),
            stream_id=first.stream_id,
            slot_nums=(
                None
                if first.slot_num is None
                else np.array([s.slot_num for s in samples], dtype=np.uint32)
            ),
            raw_adc=(
                None
                if first.raw_adc is None
                else np.vstack([s.raw_adc for s in samples]).astype(np.uint16, copy=False)
            ),
            frame_flags=np.array([s.frame_flags for s in samples], dtype=np.uint8),
        )

    @staticmethod
    def concatenate_packet_seqs(batches: Sequence[EmgBatch]) -> np.ndarray | None:
        first = batches[0]
        if any(
            (b.wire_protocol, b.packet_seq is None)
            != (first.wire_protocol, first.packet_seq is None)
            for b in batches
        ):
            raise ValueError("Cannot concatenate different wire metadata")
        return (
            None
            if first.packet_seq is None
            else np.concatenate([b.packet_seq for b in batches if b.packet_seq is not None])
        )

    @staticmethod
    def concatenate_slot_nums(batches: Sequence[EmgBatch]) -> np.ndarray | None:
        first = batches[0]
        if any((b.slot_nums is None) != (first.slot_nums is None) for b in batches):
            raise ValueError("Cannot concatenate batches with mixed slot_nums presence")
        return (
            None
            if first.slot_nums is None
            else np.concatenate([b.slot_nums for b in batches if b.slot_nums is not None])
        )

    @staticmethod
    def concatenate_raw_adc(batches: Sequence[EmgBatch]) -> np.ndarray | None:
        first = batches[0]
        if any((b.raw_adc is None) != (first.raw_adc is None) for b in batches):
            raise ValueError("Cannot concatenate batches with mixed raw_adc presence")
        return (
            None
            if first.raw_adc is None
            else np.vstack([b.raw_adc for b in batches if b.raw_adc is not None])
        )

    @staticmethod
    def concatenate_frame_flags(batches: Sequence[EmgBatch]) -> np.ndarray | None:
        if all(b.frame_flags is None for b in batches):
            return None
        return np.concatenate(
            [
                np.zeros(b.sample_count, dtype=np.uint8)
                if b.frame_flags is None
                else b.frame_flags
                for b in batches
            ]
        )

    @staticmethod
    def concatenate_anchors(batches: Sequence[EmgBatch]) -> np.ndarray | None:
        """An omitted mask means all-eligible."""
        if all(batch.anchor_eligible is None for batch in batches):
            return None
        return np.concatenate(
            [
                np.ones(batch.sample_count, dtype=np.bool_)
                if batch.anchor_eligible is None
                else batch.anchor_eligible
                for batch in batches
            ]
        )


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


RawQualityIntervalType = Literal[
    "dropout_gap",
    "epoch_break",
    "rail_saturation",
    "scan_timing_anomaly",
    "slot_value_conflict",
    "disconnect_gap",
]
RAW_QUALITY_INTERVAL_TYPES: tuple[RawQualityIntervalType, ...] = (
    "dropout_gap",
    "epoch_break",
    "rail_saturation",
    "scan_timing_anomaly",
    "slot_value_conflict",
    "disconnect_gap",
)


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
    output_unit: str = "uV"
    voltage_scale_to_v: float | None = 1e-6

    @property
    def sample_count(self) -> int:
        return len(self.t_stream_s)


@dataclass(frozen=True, slots=True)
class RawQualityInterval:
    """Physical gap, epoch transition, or raw anomaly interval on the raw stream clock."""

    start_s: float
    end_s: float
    clock_epoch: int
    interval_type: RawQualityIntervalType
    detail: str = ""
    severity: str = ""


@dataclass(slots=True)
class EmgRecordedPacket:
    """Independently deliver raw arrivals, standardized rows, gaps, or CLOCK_PROBEs to storage."""

    raw_batch: EmgBatch | None = None
    standardized_batch: EmgStandardizedBatch | None = None
    raw_quality_intervals: tuple[RawQualityInterval, ...] = ()
    slot_gap_intervals: tuple[SlotGapInterval, ...] = ()
    clock_probes: tuple[V5ClockProbeSample, ...] = ()


@dataclass(frozen=True, slots=True)
class EmgQualityMetrics:
    """Immutable pure-V5 EMG stream quality and anomaly snapshot."""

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
    tick_unit: str = "us"
    first_tick_raw: int | None = None
    last_tick_raw: int | None = None
    clock_epoch_count: int = 0
    clock_epochs: tuple[dict, ...] = ()
    active_wire_protocol: str | None = BleConstants.WIRE_PROTOCOL_V5
    v5_packets: int = 0
    protocol_mismatch_count: int = 0
    invalid_delta_count: int = 0
    reserved_flag_count: int = 0
    invalid_count_field_count: int = 0
    invalid_stream_id_count: int = 0
    short_tail_packets: int = 0
    timing_anomaly_packets: int = 0
    queue_warn_packets: int = 0

    @property
    def is_mock(self) -> bool:
        return self.source_kind == "mock"

    @property
    def has_tick_anomalies(self) -> bool:
        return (
            self.non_positive_tick_count
            + self.regression_tick_count
            + self.invalid_delta_count
        ) > 0


@dataclass(slots=True)
class EmgStreamDiagnostics:
    """Mutable pure-V5 FAD3 parser and stream arrival diagnostics accumulator."""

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
    tick_unit: str = "us"
    first_tick_raw: int | None = None
    last_tick_raw: int | None = None
    clock_epoch_count: int = 0
    clock_epochs: list[dict] = field(default_factory=list)
    active_wire_protocol: str | None = BleConstants.WIRE_PROTOCOL_V5
    v5_packets: int = 0
    protocol_mismatch_count: int = 0
    invalid_delta_count: int = 0
    reserved_flag_count: int = 0
    invalid_count_field_count: int = 0
    invalid_stream_id_count: int = 0
    short_tail_packets: int = 0
    timing_anomaly_packets: int = 0
    queue_warn_packets: int = 0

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
        self.tick_unit = "us"
        self.first_tick_raw = None
        self.last_tick_raw = None
        self.clock_epoch_count = 0
        self.clock_epochs.clear()
        self.active_wire_protocol = BleConstants.WIRE_PROTOCOL_V5
        self.v5_packets = 0
        self.protocol_mismatch_count = 0
        self.invalid_delta_count = 0
        self.reserved_flag_count = 0
        self.invalid_count_field_count = 0
        self.invalid_stream_id_count = 0
        self.short_tail_packets = 0
        self.timing_anomaly_packets = 0
        self.queue_warn_packets = 0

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
            v5_packets=self.v5_packets,
            protocol_mismatch_count=self.protocol_mismatch_count,
            invalid_delta_count=self.invalid_delta_count,
            reserved_flag_count=self.reserved_flag_count,
            invalid_count_field_count=self.invalid_count_field_count,
            invalid_stream_id_count=self.invalid_stream_id_count,
            short_tail_packets=self.short_tail_packets,
            timing_anomaly_packets=self.timing_anomaly_packets,
            queue_warn_packets=self.queue_warn_packets,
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
            tick_unit="us",
            first_tick_raw=self.first_tick_raw,
            last_tick_raw=self.last_tick_raw,
            clock_epoch_count=self.clock_epoch_count,
            clock_epochs=(
                tuple(dict(epoch) for epoch in self.clock_epochs)
                if include_clock_epochs
                else ()
            ),
        )
