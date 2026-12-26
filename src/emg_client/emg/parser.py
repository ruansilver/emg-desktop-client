"""Pure V5 (0x05) EMG wire protocol codec (FAD0/FAD1/FAD2/FAD3) and fast packet parser."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from emg_client.emg.contracts import (
    RHS2116_LSB_UV,
    BleConstants,
    EmgBatch,
    EmgSample,
    EmgSourceKind,
    EmgStreamDiagnostics,
    V5CapFlags,
    V5ClockProbeResponse,
    V5DeviceInfo,
    V5DspFlags,
    V5ErrCode,
    V5ErrorResponse,
    V5Fad0Capabilities,
    V5Fad3Flags,
    V5Fad3Frame,
    V5GetStatsPageResponse,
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
    validate_sample_rate_hz,
)
from emg_client.platform_adapters.base import normalize_ble_device_id
from emg_client.platform_adapters.clock import host_monotonic_ns

_UINT64_MASK = 0xFFFFFFFFFFFFFFFF
_UINT32_MASK = 0xFFFFFFFF
_UINT16_MASK = 0xFFFF

# Struct definitions (all Big-Endian, aligned 1:1 with firmware src/core/v5_proto.c)
_FAD0_STRUCT = struct.Struct(">BBHBBHIHHHBB")
_CTRL_HDR_STRUCT = struct.Struct(">BBH")
_REQ_GET_INFO_PAGE_STRUCT = struct.Struct(">BBHB")
_REQ_SET_CONFIG_STRUCT = struct.Struct(">BBHBBBBBB")
_REQ_START_STREAM_STRUCT = struct.Struct(">BBHH")
_REQ_MARK_STRUCT = struct.Struct(">BBHHBB")
_REQ_STOP_STREAM_STRUCT = struct.Struct(">BBHHH")
_REQ_CLOCK_PROBE_STRUCT = struct.Struct(">BBH")
_REQ_GET_STATS_STRUCT = struct.Struct(">BBHHBB")
_REQ_QUERY_TXN_STRUCT = struct.Struct(">BBHH")

_RESP_ERR_STRUCT = struct.Struct(">BBHBBH")
_RESP_INFO_PAGE_STRUCT = struct.Struct(">BBHBB14s")
_RESP_SET_CONFIG_STRUCT = struct.Struct(">BBHHBBBBBB")
_RESP_START_STREAM_STRUCT = struct.Struct(">BBHHHBBQ")
_RESP_MARK_STRUCT = struct.Struct(">BBHBBHIQ")
_RESP_STOP_STREAM_STRUCT = struct.Struct(">BBHHIBBQ")
_RESP_CLOCK_PROBE_STRUCT = struct.Struct(">BBHQQ")
_RESP_GET_STATS_STRUCT = struct.Struct(">BBHHBB12s")

_STATS_PAGE0_STRUCT = struct.Struct(">III")
_STATS_PAGE1_STRUCT = struct.Struct(">III")
_STATS_PAGE2_STRUCT = struct.Struct(">IHHHH")

_INFO_PAGE0_STRUCT = struct.Struct(">IIIBB")
_INFO_PAGE1_STRUCT = struct.Struct(">BBBBHBBBBBBH")
_INFO_PAGE2_STRUCT = struct.Struct(">6HBB")

_FAD3_HDR_STRUCT = struct.Struct(">BBHIIQ")

# Prebuilt numpy structured dtypes for vectorized uniform-N FAD3 decoding (N = 1..14)
_FAD3_DTYPES: dict[int, np.dtype[Any]] = {}
for _n in range(BleConstants.FAD3_MIN_N, BleConstants.FAD3_ABS_MAX_N + 1):
    _fields: list[tuple[Any, ...]] = [
        ("version", "u1"),
        ("flags_count", "u1"),
        ("stream_id", ">u2"),
        ("packet_seq", ">u4"),
        ("first_slot", ">u4"),
        ("t0_us", ">u8"),
    ]
    if _n > 1:
        _fields.append(("deltas", ">u2", (_n - 1,)))
    _fields.append(("adc", ">u2", (_n, BleConstants.EMG_CHANNEL_COUNT)))
    _FAD3_DTYPES[_n] = np.dtype(_fields)


class V5ParseError(ValueError):
    """Structured V5 wire frame parse failure."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


# ---------------------------------------------------------------------------
# Pure V5 Math, MTU Boundaries, CRC-16, and Physical Unit Conversions
# ---------------------------------------------------------------------------


def v5_fad3_packet_len(count: int) -> int:
    """Exact FAD3 frame byte length L(N) = 18 + 34*N for N in 1..14."""
    n = int(count)
    if not (BleConstants.FAD3_MIN_N <= n <= BleConstants.FAD3_ABS_MAX_N):
        raise ValueError(
            f"V5 FAD3 sample count N must be in "
            f"{BleConstants.FAD3_MIN_N}..{BleConstants.FAD3_ABS_MAX_N}, got {count}"
        )
    return 18 + 34 * n


def v5_fad3_min_mtu(count: int) -> int:
    """Minimum ATT MTU required for N samples/packet: MTU_min(N) = 21 + 34*N."""
    return v5_fad3_packet_len(count) + BleConstants.ATT_HEADER_BYTES


def v5_fad3_calc_n_max(att_mtu: int, n_cap: int = BleConstants.FAD3_DEFAULT_MAX_N) -> int:
    """Compute effective samples/packet upper bound from ATT MTU and N_cap (TV-08)."""
    mtu = int(att_mtu)
    if mtu < BleConstants.FAD3_MIN_MTU:
        return 0
    cap = BleConstants.FAD3_DEFAULT_MAX_N if int(n_cap) == 0 else min(
        int(n_cap), BleConstants.FAD3_ABS_MAX_N
    )
    if cap < BleConstants.FAD3_MIN_N:
        return 0
    by_mtu = (mtu - 21) // 34
    return min(cap, by_mtu)


def v5_next_stream_id(current: int) -> int:
    """Increment V5 stream_id in 1..65535 (wraps 65535 -> 1; 0 reserved for no stream)."""
    nxt = (int(current) + 1) & _UINT16_MASK
    return 1 if nxt == 0 else nxt


def v5_crc16_ccitt(data: bytes | bytearray | memoryview) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF), matching firmware v5_crc16_ccitt()."""
    crc = 0xFFFF
    for b in memoryview(data).cast("B"):
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def raw_uint16_to_uv(raw: np.ndarray | Sequence[int] | int) -> np.ndarray:
    """Convert raw RHS2116 uint16 AC codes to microvolts: (code - 32768) * 0.195."""
    arr = np.asarray(raw, dtype=np.float64)
    return (arr - float(BleConstants.EMG_RAW_MIDPOINT)) * RHS2116_LSB_UV


def uv_to_raw_uint16(uv: np.ndarray | Sequence[float] | float) -> np.ndarray:
    """Quantize microvolt values back to raw uint16 ADC codes clipped to [0, 65535]."""
    arr = np.asarray(uv, dtype=np.float64)
    codes = np.rint(arr / RHS2116_LSB_UV + float(BleConstants.EMG_RAW_MIDPOINT))
    return np.clip(codes, 0, 65535).astype(np.uint16)


# ---------------------------------------------------------------------------
# 0xFAD0 Capability Summary Codec (20 B)
# ---------------------------------------------------------------------------


def _validate_fad0(caps: V5Fad0Capabilities) -> None:
    if caps.proto_ver != BleConstants.PROTO_VER:
        raise ValueError(
            f"Unsupported protocol version 0x{caps.proto_ver:02X}; expected 0x05 (V5)"
        )
    if caps.proto_minor != BleConstants.PROTO_MINOR:
        raise ValueError(
            f"Unsupported V5 proto_minor 0x{caps.proto_minor:02X}; expected 0x01"
        )
    if caps.cap_flags & ~int(V5CapFlags.VALID_MASK):
        raise ValueError(f"Reserved bits set in FAD0 cap_flags: 0x{caps.cap_flags:04X}")
    if caps.supported_rates_mask & ~BleConstants.SUPPORTED_RATES_MASK_ALL:
        raise ValueError(
            f"Reserved bits set in FAD0 supported_rates_mask: 0x{caps.supported_rates_mask:02X}"
        )
    if caps.boot_id == 0:
        raise ValueError("FAD0 boot_id must be non-zero")
    if not (BleConstants.FAD3_MIN_N <= caps.default_max_pkt_n <= BleConstants.FAD3_ABS_MAX_N):
        raise ValueError(f"Invalid FAD0 default_max_pkt_n: {caps.default_max_pkt_n}")
    if caps.battery_pct > 100 and caps.battery_pct != BleConstants.BATTERY_UNKNOWN:
        raise ValueError(f"Invalid FAD0 battery_pct: {caps.battery_pct}")


def encode_fad0(caps: V5Fad0Capabilities) -> bytes:
    """Encode 20-byte big-endian 0xFAD0 capability summary."""
    _validate_fad0(caps)
    return _FAD0_STRUCT.pack(
        caps.proto_ver,
        caps.proto_minor,
        caps.cap_flags,
        caps.hw_state,
        caps.supported_rates_mask,
        caps.effective_mtu,
        caps.boot_id,
        caps.active_stream_id,
        caps.active_cfg_ver,
        caps.ring_capacity,
        caps.default_max_pkt_n,
        caps.battery_pct,
    )


def decode_fad0(payload: bytes | bytearray | memoryview) -> V5Fad0Capabilities:
    """Decode and strictly validate 20-byte big-endian 0xFAD0 capability summary."""
    view = memoryview(payload).cast("B")
    if len(view) != BleConstants.FAD0_LEN:
        raise ValueError(
            f"FAD0 payload must be exactly {BleConstants.FAD0_LEN} bytes, got {len(view)}"
        )
    vals = _FAD0_STRUCT.unpack_from(view, 0)
    caps = V5Fad0Capabilities(
        proto_ver=vals[0],
        proto_minor=vals[1],
        cap_flags=vals[2],
        hw_state=vals[3],
        supported_rates_mask=vals[4],
        effective_mtu=vals[5],
        boot_id=vals[6],
        active_stream_id=vals[7],
        active_cfg_ver=vals[8],
        ring_capacity=vals[9],
        default_max_pkt_n=vals[10],
        battery_pct=vals[11],
    )
    _validate_fad0(caps)
    return caps


# ---------------------------------------------------------------------------
# 0xFAD1 Control Request Encoders & Decoder (4..20 B)
# ---------------------------------------------------------------------------


def _check_txn_id(txn_id: int) -> int:
    tid = int(txn_id)
    if not (1 <= tid <= _UINT16_MASK):
        raise ValueError(f"V5 txn_id must be in 1..65535, got {txn_id}")
    return tid


def encode_get_info_page_req(txn_id: int, page_id: int) -> bytes:
    return _REQ_GET_INFO_PAGE_STRUCT.pack(
        BleConstants.PROTO_VER, int(V5Opcode.GET_INFO_PAGE), _check_txn_id(txn_id), int(page_id)
    )


def encode_set_config_req(
    txn_id: int,
    rate_code: int,
    *,
    fl_code: int = BleConstants.FILTER_CODE_AUTO,
    fh_code: int = BleConstants.FILTER_CODE_AUTO,
    dsp_flags: int = 0,
    max_pkt_n: int = BleConstants.FAD3_DEFAULT_MAX_N,
    rsv: int = 0,
) -> bytes:
    if not (0 <= int(rate_code) < 5):
        raise ValueError(f"rate_code must be in 0..4, got {rate_code}")
    if int(dsp_flags) & ~int(V5DspFlags.VALID_MASK):
        raise ValueError(f"Reserved bits set in dsp_flags: 0x{int(dsp_flags):02X}")
    if not (0 <= int(max_pkt_n) <= BleConstants.FAD3_ABS_MAX_N):
        raise ValueError(f"max_pkt_n must be in 0..14, got {max_pkt_n}")
    if int(rsv) != 0:
        raise ValueError("SET_CONFIG rsv byte must be 0")
    return _REQ_SET_CONFIG_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.SET_CONFIG),
        _check_txn_id(txn_id),
        int(rate_code),
        int(fl_code) & 0xFF,
        int(fh_code) & 0xFF,
        int(dsp_flags) & 0xFF,
        int(max_pkt_n) & 0xFF,
        0,
    )


def encode_start_stream_req(txn_id: int, expected_cfg_ver: int) -> bytes:
    return _REQ_START_STREAM_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.START_STREAM),
        _check_txn_id(txn_id),
        int(expected_cfg_ver) & _UINT16_MASK,
    )


def encode_mark_req(
    txn_id: int, stream_id: int, mark_kind: V5MarkKind | int, *, rsv: int = 0
) -> bytes:
    sid = int(stream_id)
    if not (1 <= sid <= _UINT16_MASK):
        raise ValueError(f"MARK stream_id must be in 1..65535, got {stream_id}")
    mk = V5MarkKind(int(mark_kind))
    if int(rsv) != 0:
        raise ValueError("MARK rsv byte must be 0")
    return _REQ_MARK_STRUCT.pack(
        BleConstants.PROTO_VER, int(V5Opcode.MARK), _check_txn_id(txn_id), sid, int(mk), 0
    )


def encode_stop_stream_req(
    txn_id: int, stream_id: int, drain_timeout_ms: int = 1500
) -> bytes:
    sid = int(stream_id)
    if not (1 <= sid <= _UINT16_MASK):
        raise ValueError(f"STOP_STREAM stream_id must be in 1..65535, got {stream_id}")
    return _REQ_STOP_STREAM_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.STOP_STREAM),
        _check_txn_id(txn_id),
        sid,
        int(drain_timeout_ms) & _UINT16_MASK,
    )


def encode_clock_probe_req(txn_id: int) -> bytes:
    return _REQ_CLOCK_PROBE_STRUCT.pack(
        BleConstants.PROTO_VER, int(V5Opcode.CLOCK_PROBE), _check_txn_id(txn_id)
    )


def encode_get_stats_req(
    txn_id: int, stream_id: int, snapshot_id: int, page_id: int
) -> bytes:
    return _REQ_GET_STATS_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.GET_STATS),
        _check_txn_id(txn_id),
        int(stream_id) & _UINT16_MASK,
        int(snapshot_id) & 0xFF,
        int(page_id) & 0xFF,
    )


def encode_query_txn_req(txn_id: int, target_txn_id: int) -> bytes:
    return _REQ_QUERY_TXN_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.QUERY_TXN),
        _check_txn_id(txn_id),
        _check_txn_id(target_txn_id),
    )


@dataclass(frozen=True, slots=True)
class V5DecodedCtrlReq:
    """Decoded FAD1 control request (used by tests and SimulatedBleGattTransport)."""

    opcode: V5Opcode
    txn_id: int
    fields: dict[str, int]


def decode_ctrl_req(
    payload: bytes | bytearray | memoryview,
) -> tuple[V5ErrCode, V5DecodedCtrlReq | None]:
    """Decode FAD1 request matching firmware v5_ctrl_req_decode() validation rules."""
    view = memoryview(payload).cast("B")
    n = len(view)
    if n < BleConstants.CTRL_HDR_LEN or n > BleConstants.CTRL_MAX_LEN:
        return V5ErrCode.BAD_FORMAT, None
    ver, op_raw, txn_id = _CTRL_HDR_STRUCT.unpack_from(view, 0)
    if ver != BleConstants.PROTO_VER or txn_id == 0:
        return V5ErrCode.BAD_FORMAT, None
    try:
        opcode = V5Opcode(op_raw)
    except ValueError:
        return V5ErrCode.BAD_FORMAT, None

    if opcode == V5Opcode.GET_INFO_PAGE:
        if n != BleConstants.REQ_GET_INFO_PAGE_LEN:
            return V5ErrCode.BAD_FORMAT, None
        page_id = int(view[4])
        if page_id >= BleConstants.INFO_PAGE_COUNT:
            return V5ErrCode.NO_SUCH_PAGE, None
        return V5ErrCode.OK, V5DecodedCtrlReq(opcode, txn_id, {"page_id": page_id})

    if opcode == V5Opcode.SET_CONFIG:
        if n != BleConstants.REQ_SET_CONFIG_LEN:
            return V5ErrCode.BAD_FORMAT, None
        rate_code, fl_code, fh_code, dsp_flags, max_pkt_n, rsv = struct.unpack_from(
            ">BBBBBB", view, 4
        )
        if (
            rate_code >= 5
            or (dsp_flags & ~int(V5DspFlags.VALID_MASK)) != 0
            or max_pkt_n > BleConstants.FAD3_ABS_MAX_N
            or rsv != 0
        ):
            return V5ErrCode.INVALID_PARAM, None
        return V5ErrCode.OK, V5DecodedCtrlReq(
            opcode,
            txn_id,
            {
                "rate_code": rate_code,
                "fl_code": fl_code,
                "fh_code": fh_code,
                "dsp_flags": dsp_flags,
                "max_pkt_n": max_pkt_n,
                "rsv": rsv,
            },
        )

    if opcode == V5Opcode.START_STREAM:
        if n != BleConstants.REQ_START_STREAM_LEN:
            return V5ErrCode.BAD_FORMAT, None
        (expected_cfg_ver,) = struct.unpack_from(">H", view, 4)
        return V5ErrCode.OK, V5DecodedCtrlReq(
            opcode, txn_id, {"expected_cfg_ver": expected_cfg_ver}
        )

    if opcode == V5Opcode.MARK:
        if n != BleConstants.REQ_MARK_LEN:
            return V5ErrCode.BAD_FORMAT, None
        stream_id, mark_kind, rsv = struct.unpack_from(">HBB", view, 4)
        if (
            stream_id == 0
            or mark_kind not in (int(V5MarkKind.RECORD_START), int(V5MarkKind.RECORD_END))
            or rsv != 0
        ):
            return V5ErrCode.INVALID_PARAM, None
        return V5ErrCode.OK, V5DecodedCtrlReq(
            opcode, txn_id, {"stream_id": stream_id, "mark_kind": mark_kind, "rsv": rsv}
        )

    if opcode == V5Opcode.STOP_STREAM:
        if n != BleConstants.REQ_STOP_STREAM_LEN:
            return V5ErrCode.BAD_FORMAT, None
        stream_id, drain_timeout_ms = struct.unpack_from(">HH", view, 4)
        if stream_id == 0:
            return V5ErrCode.INVALID_PARAM, None
        return V5ErrCode.OK, V5DecodedCtrlReq(
            opcode, txn_id, {"stream_id": stream_id, "drain_timeout_ms": drain_timeout_ms}
        )

    if opcode == V5Opcode.CLOCK_PROBE:
        if n != BleConstants.REQ_CLOCK_PROBE_LEN:
            return V5ErrCode.BAD_FORMAT, None
        return V5ErrCode.OK, V5DecodedCtrlReq(opcode, txn_id, {})

    if opcode == V5Opcode.GET_STATS:
        if n != BleConstants.REQ_GET_STATS_LEN:
            return V5ErrCode.BAD_FORMAT, None
        stream_id, snapshot_id, page_id = struct.unpack_from(">HBB", view, 4)
        if page_id >= BleConstants.STATS_PAGE_COUNT:
            return V5ErrCode.NO_SUCH_PAGE, None
        return V5ErrCode.OK, V5DecodedCtrlReq(
            opcode,
            txn_id,
            {"stream_id": stream_id, "snapshot_id": snapshot_id, "page_id": page_id},
        )

    if opcode == V5Opcode.QUERY_TXN:
        if n != BleConstants.REQ_QUERY_TXN_LEN:
            return V5ErrCode.BAD_FORMAT, None
        (target_txn_id,) = struct.unpack_from(">H", view, 4)
        if target_txn_id == 0:
            return V5ErrCode.INVALID_PARAM, None
        return V5ErrCode.OK, V5DecodedCtrlReq(
            opcode, txn_id, {"target_txn_id": target_txn_id}
        )

    return V5ErrCode.BAD_FORMAT, None


# ---------------------------------------------------------------------------
# 0xFAD2 Control Response Encoders & Decoders (4..20 B)
# ---------------------------------------------------------------------------


def encode_error_resp(resp: V5ErrorResponse) -> bytes:
    return _RESP_ERR_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.ERROR),
        resp.txn_id & _UINT16_MASK,
        resp.orig_opcode & 0xFF,
        int(resp.err_code) & 0xFF,
        resp.detail_u16 & _UINT16_MASK,
    )


def decode_error_resp(payload: bytes | bytearray | memoryview) -> V5ErrorResponse:
    view = memoryview(payload).cast("B")
    if len(view) != BleConstants.ERR_RESP_LEN:
        raise ValueError(f"V5 error response must be 8 bytes, got {len(view)}")
    ver, op, txn_id, orig_op, err_raw, detail = _RESP_ERR_STRUCT.unpack_from(view, 0)
    if ver != BleConstants.PROTO_VER or op != int(V5Opcode.ERROR):
        raise ValueError("Invalid V5 error response header")
    return V5ErrorResponse(
        txn_id=txn_id, orig_opcode=orig_op, err_code=V5ErrCode(err_raw), detail_u16=detail
    )


def encode_info_page_resp(resp: V5InfoPageResponse) -> bytes:
    if len(resp.data) != 14:
        raise ValueError("GET_INFO_PAGE data must be exactly 14 bytes")
    return _RESP_INFO_PAGE_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.GET_INFO_PAGE) | int(V5Opcode.RESP_FLAG),
        resp.txn_id & _UINT16_MASK,
        resp.page_id & 0xFF,
        resp.total_pages & 0xFF,
        resp.data,
    )


def decode_info_page_resp(payload: bytes | bytearray | memoryview) -> V5InfoPageResponse:
    view = memoryview(payload).cast("B")
    if len(view) != BleConstants.RESP_GET_INFO_PAGE_LEN:
        raise ValueError(f"GET_INFO_PAGE response must be 20 bytes, got {len(view)}")
    ver, op, txn_id, page_id, total_pages, data = _RESP_INFO_PAGE_STRUCT.unpack_from(view, 0)
    if ver != BleConstants.PROTO_VER or op != (
        int(V5Opcode.GET_INFO_PAGE) | int(V5Opcode.RESP_FLAG)
    ):
        raise ValueError("Invalid GET_INFO_PAGE response header")
    return V5InfoPageResponse(
        txn_id=txn_id, page_id=page_id, total_pages=total_pages, data=bytes(data)
    )


def parse_v5_info_pages(pages: dict[int, bytes]) -> V5DeviceInfo:
    """Parse GET_INFO_PAGE pages 0..2 into V5DeviceInfo matching firmware task_bt.c."""
    p0 = pages.get(0, b"\x00" * 14)
    p1 = pages.get(1, b"\x00" * 14)
    p2 = pages.get(2, b"\x00" * 14)
    if len(p0) != 14 or len(p1) != 14 or len(p2) != 14:
        raise ValueError("Each V5 info page data block must be 14 bytes")
    uid_hi, uid_lo, git_u32, board_type, hw_rev = _INFO_PAGE0_STRUCT.unpack(p0)
    (
        fw_maj,
        fw_min,
        fw_pat,
        build_flags,
        year,
        month,
        day,
        tx_phy,
        rx_phy,
        dle_tx,
        dle_rx,
        ci_1250us,
    ) = _INFO_PAGE1_STRUCT.unpack(p1)
    r0, r1, r4, r5, r6, r7, reg_flags, hw_ready_mask = _INFO_PAGE2_STRUCT.unpack(p2)
    return V5DeviceInfo(
        device_uid_hex=f"{uid_hi:08X}{uid_lo:08X}",
        git_commit_hex=f"{git_u32:08x}",
        board_type=board_type,
        hw_rev=hw_rev,
        fw_version=(fw_maj, fw_min, fw_pat),
        build_flags=build_flags,
        build_date=f"{year:04d}-{month:02d}-{day:02d}",
        tx_phy=tx_phy,
        rx_phy=rx_phy,
        dle_tx_len=dle_tx,
        dle_rx_len=dle_rx,
        conn_interval_1250us=ci_1250us,
        rhs_regs=(r0, r1, r4, r5, r6, r7),
        reg_flags=reg_flags,
        hw_ready_mask=hw_ready_mask,
    )


def encode_set_config_resp(resp: V5SetConfigResponse) -> bytes:
    return _RESP_SET_CONFIG_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.SET_CONFIG) | int(V5Opcode.RESP_FLAG),
        resp.txn_id & _UINT16_MASK,
        resp.cfg_ver & _UINT16_MASK,
        resp.rate_code & 0xFF,
        resp.eff_fl_code & 0xFF,
        resp.eff_fh_code & 0xFF,
        resp.eff_dsp & 0xFF,
        resp.eff_max_pkt_n & 0xFF,
        resp.rsv & 0xFF,
    )


def decode_set_config_resp(payload: bytes | bytearray | memoryview) -> V5SetConfigResponse:
    view = memoryview(payload).cast("B")
    if len(view) != BleConstants.RESP_SET_CONFIG_LEN:
        raise ValueError(f"SET_CONFIG response must be 12 bytes, got {len(view)}")
    vals = _RESP_SET_CONFIG_STRUCT.unpack_from(view, 0)
    if vals[0] != BleConstants.PROTO_VER or vals[1] != (
        int(V5Opcode.SET_CONFIG) | int(V5Opcode.RESP_FLAG)
    ):
        raise ValueError("Invalid SET_CONFIG response header")
    return V5SetConfigResponse(
        txn_id=vals[2],
        cfg_ver=vals[3],
        rate_code=vals[4],
        eff_fl_code=vals[5],
        eff_fh_code=vals[6],
        eff_dsp=vals[7],
        eff_max_pkt_n=vals[8],
        rsv=vals[9],
    )


def encode_start_stream_resp(resp: V5StartStreamResponse) -> bytes:
    return _RESP_START_STREAM_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.START_STREAM) | int(V5Opcode.RESP_FLAG),
        resp.txn_id & _UINT16_MASK,
        resp.stream_id & _UINT16_MASK,
        resp.active_cfg_ver & _UINT16_MASK,
        resp.eff_n_max & 0xFF,
        resp.flags & 0xFF,
        resp.start_t_us & _UINT64_MASK,
    )


def decode_start_stream_resp(payload: bytes | bytearray | memoryview) -> V5StartStreamResponse:
    view = memoryview(payload).cast("B")
    if len(view) != BleConstants.RESP_START_STREAM_LEN:
        raise ValueError(f"START_STREAM response must be 18 bytes, got {len(view)}")
    vals = _RESP_START_STREAM_STRUCT.unpack_from(view, 0)
    if vals[0] != BleConstants.PROTO_VER or vals[1] != (
        int(V5Opcode.START_STREAM) | int(V5Opcode.RESP_FLAG)
    ):
        raise ValueError("Invalid START_STREAM response header")
    return V5StartStreamResponse(
        txn_id=vals[2],
        stream_id=vals[3],
        active_cfg_ver=vals[4],
        eff_n_max=vals[5],
        flags=vals[6],
        start_t_us=vals[7],
    )


def encode_mark_resp(resp: V5MarkResponse) -> bytes:
    return _RESP_MARK_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.MARK) | int(V5Opcode.RESP_FLAG),
        resp.txn_id & _UINT16_MASK,
        resp.status & 0xFF,
        int(resp.mark_kind) & 0xFF,
        resp.stream_id & _UINT16_MASK,
        resp.mark_slot & _UINT32_MASK,
        resp.mark_time_us & _UINT64_MASK,
    )


def decode_mark_resp(payload: bytes | bytearray | memoryview) -> V5MarkResponse:
    view = memoryview(payload).cast("B")
    if len(view) != BleConstants.RESP_MARK_LEN:
        raise ValueError(f"MARK response must be 20 bytes, got {len(view)}")
    vals = _RESP_MARK_STRUCT.unpack_from(view, 0)
    if vals[0] != BleConstants.PROTO_VER or vals[1] != (
        int(V5Opcode.MARK) | int(V5Opcode.RESP_FLAG)
    ):
        raise ValueError("Invalid MARK response header")
    return V5MarkResponse(
        txn_id=vals[2],
        status=vals[3],
        mark_kind=V5MarkKind(vals[4]),
        stream_id=vals[5],
        mark_slot=vals[6],
        mark_time_us=vals[7],
    )


def encode_stop_stream_resp(resp: V5StopStreamResponse) -> bytes:
    return _RESP_STOP_STREAM_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.STOP_STREAM) | int(V5Opcode.RESP_FLAG),
        resp.txn_id & _UINT16_MASK,
        resp.stream_id & _UINT16_MASK,
        resp.end_slot & _UINT32_MASK,
        resp.drained_flag & 0xFF,
        resp.rsv & 0xFF,
        resp.stop_t_us & _UINT64_MASK,
    )


def decode_stop_stream_resp(payload: bytes | bytearray | memoryview) -> V5StopStreamResponse:
    view = memoryview(payload).cast("B")
    if len(view) != BleConstants.RESP_STOP_STREAM_LEN:
        raise ValueError(f"STOP_STREAM response must be 20 bytes, got {len(view)}")
    vals = _RESP_STOP_STREAM_STRUCT.unpack_from(view, 0)
    if vals[0] != BleConstants.PROTO_VER or vals[1] != (
        int(V5Opcode.STOP_STREAM) | int(V5Opcode.RESP_FLAG)
    ):
        raise ValueError("Invalid STOP_STREAM response header")
    return V5StopStreamResponse(
        txn_id=vals[2],
        stream_id=vals[3],
        end_slot=vals[4],
        drained_flag=vals[5],
        rsv=vals[6],
        stop_t_us=vals[7],
    )


def encode_clock_probe_resp(resp: V5ClockProbeResponse) -> bytes:
    return _RESP_CLOCK_PROBE_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.CLOCK_PROBE) | int(V5Opcode.RESP_FLAG),
        resp.txn_id & _UINT16_MASK,
        resp.t2_us & _UINT64_MASK,
        resp.t3_us & _UINT64_MASK,
    )


def decode_clock_probe_resp(payload: bytes | bytearray | memoryview) -> V5ClockProbeResponse:
    view = memoryview(payload).cast("B")
    if len(view) != BleConstants.RESP_CLOCK_PROBE_LEN:
        raise ValueError(f"CLOCK_PROBE response must be 20 bytes, got {len(view)}")
    vals = _RESP_CLOCK_PROBE_STRUCT.unpack_from(view, 0)
    if vals[0] != BleConstants.PROTO_VER or vals[1] != (
        int(V5Opcode.CLOCK_PROBE) | int(V5Opcode.RESP_FLAG)
    ):
        raise ValueError("Invalid CLOCK_PROBE response header")
    return V5ClockProbeResponse(txn_id=vals[2], t2_us=vals[3], t3_us=vals[4])


def pack_stats_page0(p0: V5StatsPage0) -> bytes:
    return _STATS_PAGE0_STRUCT.pack(
        p0.total_sched_slots & _UINT32_MASK,
        p0.missed_period_slots & _UINT32_MASK,
        p0.spi_error_slots & _UINT32_MASK,
    )


def unpack_stats_page0(metrics: bytes | bytearray | memoryview) -> V5StatsPage0:
    a, b, c = _STATS_PAGE0_STRUCT.unpack_from(metrics, 0)
    return V5StatsPage0(total_sched_slots=a, missed_period_slots=b, spi_error_slots=c)


def pack_stats_page1(p1: V5StatsPage1) -> bytes:
    return _STATS_PAGE1_STRUCT.pack(
        p1.ring_drop_slots & _UINT32_MASK,
        p1.tx_discard_slots & _UINT32_MASK,
        p1.first_submit_samples & _UINT32_MASK,
    )


def unpack_stats_page1(metrics: bytes | bytearray | memoryview) -> V5StatsPage1:
    a, b, c = _STATS_PAGE1_STRUCT.unpack_from(metrics, 0)
    return V5StatsPage1(ring_drop_slots=a, tx_discard_slots=b, first_submit_samples=c)


def pack_stats_page2(p2: V5StatsPage2) -> bytes:
    return _STATS_PAGE2_STRUCT.pack(
        p2.tx_packets_submitted & _UINT32_MASK,
        p2.ring_high_watermark & _UINT16_MASK,
        p2.pending_samples & _UINT16_MASK,
        p2.oldest_age_ms & _UINT16_MASK,
        p2.timing_anomaly_slots & _UINT16_MASK,
    )


def unpack_stats_page2(metrics: bytes | bytearray | memoryview) -> V5StatsPage2:
    a, b, c, d, e = _STATS_PAGE2_STRUCT.unpack_from(metrics, 0)
    return V5StatsPage2(
        tx_packets_submitted=a,
        ring_high_watermark=b,
        pending_samples=c,
        oldest_age_ms=d,
        timing_anomaly_slots=e,
    )


def encode_get_stats_resp(resp: V5GetStatsPageResponse) -> bytes:
    if len(resp.metrics) != 12:
        raise ValueError("GET_STATS metrics payload must be 12 bytes")
    return _RESP_GET_STATS_STRUCT.pack(
        BleConstants.PROTO_VER,
        int(V5Opcode.GET_STATS) | int(V5Opcode.RESP_FLAG),
        resp.txn_id & _UINT16_MASK,
        resp.stream_id & _UINT16_MASK,
        resp.snapshot_id & 0xFF,
        resp.page_id & 0xFF,
        resp.metrics,
    )


def decode_get_stats_resp(payload: bytes | bytearray | memoryview) -> V5GetStatsPageResponse:
    view = memoryview(payload).cast("B")
    if len(view) != BleConstants.RESP_GET_STATS_LEN:
        raise ValueError(f"GET_STATS response must be 20 bytes, got {len(view)}")
    vals = _RESP_GET_STATS_STRUCT.unpack_from(view, 0)
    if vals[0] != BleConstants.PROTO_VER or vals[1] != (
        int(V5Opcode.GET_STATS) | int(V5Opcode.RESP_FLAG)
    ):
        raise ValueError("Invalid GET_STATS response header")
    return V5GetStatsPageResponse(
        txn_id=vals[2],
        stream_id=vals[3],
        snapshot_id=vals[4],
        page_id=vals[5],
        metrics=bytes(vals[6]),
    )


V5ControlResponse = (
    V5ErrorResponse
    | V5InfoPageResponse
    | V5SetConfigResponse
    | V5StartStreamResponse
    | V5MarkResponse
    | V5StopStreamResponse
    | V5ClockProbeResponse
    | V5GetStatsPageResponse
)


def decode_fad2_response(payload: bytes | bytearray | memoryview) -> V5ControlResponse:
    """Dispatch any 0xFAD2 binary notification to its typed V5 response dataclass."""
    view = memoryview(payload).cast("B")
    if len(view) < BleConstants.CTRL_HDR_LEN or len(view) > BleConstants.CTRL_MAX_LEN:
        raise ValueError(f"Invalid FAD2 response length: {len(view)}")
    if view[0] != BleConstants.PROTO_VER:
        raise ValueError(f"Unexpected FAD2 protocol version: 0x{view[0]:02X}")
    op = int(view[1])
    if op == int(V5Opcode.ERROR):
        return decode_error_resp(view)
    if op == (int(V5Opcode.GET_INFO_PAGE) | int(V5Opcode.RESP_FLAG)):
        return decode_info_page_resp(view)
    if op == (int(V5Opcode.SET_CONFIG) | int(V5Opcode.RESP_FLAG)):
        return decode_set_config_resp(view)
    if op == (int(V5Opcode.START_STREAM) | int(V5Opcode.RESP_FLAG)):
        return decode_start_stream_resp(view)
    if op == (int(V5Opcode.MARK) | int(V5Opcode.RESP_FLAG)):
        return decode_mark_resp(view)
    if op == (int(V5Opcode.STOP_STREAM) | int(V5Opcode.RESP_FLAG)):
        return decode_stop_stream_resp(view)
    if op == (int(V5Opcode.CLOCK_PROBE) | int(V5Opcode.RESP_FLAG)):
        return decode_clock_probe_resp(view)
    if op == (int(V5Opcode.GET_STATS) | int(V5Opcode.RESP_FLAG)):
        return decode_get_stats_resp(view)
    raise ValueError(f"Unknown V5 FAD2 response opcode: 0x{op:02X}")


# ---------------------------------------------------------------------------
# 0xFAD3 V5 Data Frame Codec (20 B Fixed Header, L(N) = 18 + 34N)
# ---------------------------------------------------------------------------


def validate_fad3_header_fast(payload: bytes | bytearray | memoryview) -> tuple[bool, int, int]:
    """O(1) zero-NumPy header & length check for BLE callback ingress.

    Returns (is_valid, count, stream_id).
    """
    n_bytes = len(payload)
    if n_bytes < BleConstants.FAD3_HDR_LEN:
        return False, 0, 0
    if payload[0] != BleConstants.PROTO_VER:
        return False, 0, 0
    flags_count = payload[1]
    if (flags_count & int(V5Fad3Flags.RESERVED)) != 0:
        return False, 0, 0
    count = flags_count & BleConstants.FAD3_COUNT_MASK
    if count < BleConstants.FAD3_MIN_N or count > BleConstants.FAD3_ABS_MAX_N:
        return False, 0, 0
    stream_id = (payload[2] << 8) | payload[3]
    if stream_id == 0:
        return False, 0, 0
    if n_bytes != 18 + 34 * count:
        return False, 0, 0
    return True, count, stream_id


def encode_fad3_v5_packet(
    stream_id: int,
    packet_seq: int,
    first_slot: int,
    t0_us: int | None = None,
    deltas_us: Sequence[int] | None = None,
    raw_adc: np.ndarray | Sequence[Sequence[int]] | None = None,
    *,
    flags: int = 0,
    timestamps_us: Sequence[int] | None = None,
) -> bytes:
    """Encode a pure V5 0xFAD3 data packet (L = 18 + 34N, Big-Endian)."""
    sid = int(stream_id)
    if not (1 <= sid <= _UINT16_MASK):
        raise ValueError(f"stream_id must be in 1..65535, got {stream_id}")
    pseq = int(packet_seq)
    if not (0 <= pseq <= _UINT32_MASK):
        raise ValueError(f"packet_seq must be uint32, got {packet_seq}")
    fslot = int(first_slot)
    if not (0 <= fslot <= _UINT32_MASK):
        raise ValueError(f"first_slot must be uint32, got {first_slot}")
    fl = int(flags)
    if (fl & ~int(V5Fad3Flags.VALID_MASK)) != 0:
        raise ValueError(f"Invalid V5 FAD3 flags 0x{fl:02X}; only bits 4..6 allowed")
    if raw_adc is None:
        raise ValueError("raw_adc must be provided with shape (N, 16)")

    adc_arr = np.asarray(raw_adc)
    if adc_arr.ndim == 1 and adc_arr.size == BleConstants.EMG_CHANNEL_COUNT:
        adc_arr = adc_arr.reshape(1, BleConstants.EMG_CHANNEL_COUNT)
    if (
        adc_arr.ndim != 2
        or adc_arr.shape[1] != BleConstants.EMG_CHANNEL_COUNT
        or adc_arr.dtype.kind not in "ui"
    ):
        raise ValueError(
            f"raw_adc must be integer array with shape (N, 16), got {adc_arr.shape}"
        )
    count = int(adc_arr.shape[0])
    if not (BleConstants.FAD3_MIN_N <= count <= BleConstants.FAD3_ABS_MAX_N):
        raise ValueError(f"V5 FAD3 sample count must be in 1..14, got {count}")
    if np.any(adc_arr < 0) or np.any(adc_arr > _UINT16_MASK):
        raise ValueError("raw_adc values must be in uint16 range 0..65535")

    if timestamps_us is not None:
        if t0_us is not None or deltas_us is not None:
            raise ValueError("Provide either timestamps_us or (t0_us, deltas_us)")
        ts_list = [int(t) for t in timestamps_us]
        if len(ts_list) != count:
            raise ValueError(f"timestamps_us length {len(ts_list)} != sample count {count}")
        origin_us = ts_list[0]
        delta_list = [t - origin_us for t in ts_list[1:]]
    else:
        if t0_us is None:
            raise ValueError("Provide t0_us or timestamps_us")
        origin_us = int(t0_us)
        delta_list = [int(d) for d in (deltas_us or ())]
        if len(delta_list) != count - 1:
            raise ValueError(f"Expected {count - 1} delta_us values, got {len(delta_list)}")

    if not (0 <= origin_us <= _UINT64_MASK):
        raise ValueError("t0_us must fit in uint64")

    prev_d = 0
    for d in delta_list:
        if d <= prev_d or d > BleConstants.FAD3_MAX_DELTA_US:
            raise ValueError(
                f"delta_us must be strictly increasing in 1..65535, got {delta_list}"
            )
        prev_d = d
    if delta_list and origin_us + delta_list[-1] > _UINT64_MASK:
        raise ValueError("t0_us + delta_us[-1] overflows uint64")

    buf = bytearray(v5_fad3_packet_len(count))
    _FAD3_HDR_STRUCT.pack_into(
        buf, 0, BleConstants.PROTO_VER, fl | count, sid, pseq, fslot, origin_us
    )
    pos = BleConstants.FAD3_HDR_LEN
    if delta_list:
        struct.pack_into(f">{len(delta_list)}H", buf, pos, *delta_list)
        pos += 2 * len(delta_list)
    buf[pos:] = np.ascontiguousarray(adc_arr, dtype=">u2").tobytes()
    return bytes(buf)


# Alias for clean callers
encode_fad3_packet = encode_fad3_v5_packet


def decode_fad3_deltas(
    view: bytes | memoryview, count: int, t0_us: int,
) -> tuple[int, ...]:
    """Validate timing after the fixed header/length check, without decoding ADC values."""
    pos = BleConstants.FAD3_HDR_LEN
    deltas: tuple[int, ...]
    if count > 1:
        deltas = struct.unpack_from(f">{count - 1}H", view, pos)
        prev = 0
        for d in deltas:
            if d <= prev:
                raise V5ParseError(
                    "non_monotonic_delta",
                    f"FAD3 delta_us not strictly increasing: {deltas}",
                )
            prev = d
        if t0_us + deltas[-1] > _UINT64_MASK:
            raise V5ParseError("non_monotonic_delta", "FAD3 t0_us + delta_us overflows uint64")
    else:
        deltas = ()
    return deltas


def decode_fad3_v5_frame(
    payload: bytes | bytearray | memoryview,
    *,
    t_host_mono_ns: int | None = None,
) -> V5Fad3Frame:
    """Strictly decode a single V5 0xFAD3 data frame, raising V5ParseError on any defect."""
    try:
        view = memoryview(payload).cast("B")
    except (TypeError, ValueError) as exc:
        raise V5ParseError("invalid_header", "FAD3 payload is not a bytes-like object") from exc
    n_bytes = len(view)
    if n_bytes == 0:
        raise V5ParseError("empty", "FAD3 packet is empty")
    if n_bytes < BleConstants.FAD3_HDR_LEN:
        raise V5ParseError("too_short", f"FAD3 packet shorter than 20 B header ({n_bytes} B)")

    version, flags_count, stream_id, packet_seq, first_slot, t0_us = (
        _FAD3_HDR_STRUCT.unpack_from(view, 0)
    )
    if version != BleConstants.PROTO_VER:
        raise V5ParseError(
            "bad_version", f"Unsupported FAD3 version 0x{version:02X}; expected 0x05"
        )
    if (flags_count & int(V5Fad3Flags.RESERVED)) != 0:
        raise V5ParseError(
            "reserved_bit", f"FAD3 reserved bit7 is set (flags_count=0x{flags_count:02X})"
        )
    count = flags_count & BleConstants.FAD3_COUNT_MASK
    if count < BleConstants.FAD3_MIN_N or count > BleConstants.FAD3_ABS_MAX_N:
        raise V5ParseError("bad_count", f"FAD3 count N={count} outside 1..14")
    if stream_id == 0:
        raise V5ParseError("bad_stream_id", "FAD3 stream_id=0 is reserved/illegal")

    expected_len = 18 + 34 * count
    if n_bytes != expected_len:
        raise V5ParseError(
            "bad_length",
            f"FAD3 packet length {n_bytes} B != expected {expected_len} B for N={count}",
        )

    deltas = decode_fad3_deltas(view, count, t0_us)
    pos = BleConstants.FAD3_HDR_LEN + 2 * (count - 1)
    adc = (
        np.frombuffer(view[pos:], dtype=">u2")
        .reshape(count, BleConstants.EMG_CHANNEL_COUNT)
        .astype(np.uint16, copy=True)
    )
    return V5Fad3Frame(
        version=version,
        count=count,
        flags=flags_count & int(V5Fad3Flags.VALID_MASK),
        stream_id=stream_id,
        packet_seq=packet_seq,
        first_slot=first_slot,
        t0_us=t0_us,
        delta_us=deltas,
        adc=adc,
        t_host_mono_ns=t_host_mono_ns,
    )


# ---------------------------------------------------------------------------
# Pure V5 EmgPacketParser
# ---------------------------------------------------------------------------


class EmgPacketParser:
    """Pure V5 (0x05) FAD3 wire decoder; ordering and gap settlement belong to reorder.py."""

    def __init__(
        self,
        *,
        source_kind: EmgSourceKind = "ble",
        device_id: str = "00:00:00:00:00:00",
        sample_rate_hz: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ,
        diagnostics: EmgStreamDiagnostics | None = None,
        tick_unit: str = "us",
    ) -> None:
        if source_kind not in ("mock", "ble"):
            raise ValueError(f"Invalid source_kind {source_kind!r}")
        validate_sample_rate_hz(sample_rate_hz)
        if tick_unit != "us":
            raise ValueError(f"V5 EmgPacketParser requires tick_unit='us', got {tick_unit!r}")
        self._source_kind: EmgSourceKind = source_kind
        self._device_id = normalize_ble_device_id(device_id)
        self._sample_rate_hz = sample_rate_hz
        self._diagnostics = diagnostics if diagnostics is not None else EmgStreamDiagnostics()
        self._diagnostics.nominal_sample_rate_hz = sample_rate_hz
        self._diagnostics.tick_unit = "us"
        self._diagnostics.active_wire_protocol = BleConstants.WIRE_PROTOCOL_V5
        self._next_seq_num = 0
        self._clock_epoch_id = 0
        self._epoch_reason = "initial"
        self._epoch_open = False

    @property
    def source_kind(self) -> EmgSourceKind:
        return self._source_kind

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def diagnostics(self) -> EmgStreamDiagnostics:
        return self._diagnostics

    @property
    def configured_tick_unit(self) -> str:
        return "us"

    @property
    def clock_epoch_id(self) -> int:
        return self._clock_epoch_id

    @property
    def next_seq_num(self) -> int:
        return self._next_seq_num

    def reset(self, *, preserve_protocol: bool = False) -> None:
        epoch, epoch_open = self._clock_epoch_id, self._epoch_open
        self._diagnostics.reset()
        self._next_seq_num = 0
        self._clock_epoch_id = epoch if preserve_protocol else 0
        self._epoch_reason = "initial"
        self._epoch_open = epoch_open if preserve_protocol else False

    def begin_clock_epoch(self, reason: str) -> None:
        if self._epoch_open:
            self._clock_epoch_id += 1
        self._epoch_open = False
        self._epoch_reason = reason

    def _record_parse_error(self, err: V5ParseError) -> None:
        diag = self._diagnostics
        diag.malformed_packets += 1
        if err.reason == "empty":
            diag.empty_packets += 1
            diag.invalid_header_count += 1
        elif err.reason in ("bad_version", "invalid_header"):
            diag.invalid_header_count += 1
        elif err.reason == "reserved_bit":
            diag.reserved_flag_count += 1
            diag.invalid_header_count += 1
        elif err.reason == "bad_count":
            diag.invalid_count_field_count += 1
        elif err.reason == "bad_stream_id":
            diag.invalid_stream_id_count += 1
        elif err.reason in ("too_short", "bad_length"):
            diag.truncated_segment_count += 1
        elif err.reason == "non_monotonic_delta":
            diag.invalid_delta_count += 1

    def _commit_decoded(
        self,
        *,
        stream_id: int,
        ticks_us: np.ndarray,
        raw_adc: np.ndarray,
        slots: np.ndarray,
        packet_seq: np.ndarray,
        frame_flags: np.ndarray,
        hosts: list[int],
        counts: list[int],
        per_packet_flags: Sequence[int],
    ) -> EmgBatch:
        diag = self._diagnostics
        n_packets = len(hosts)
        n_samples = int(ticks_us.shape[0])
        diag.v5_packets += n_packets
        diag.valid_packets += n_packets
        diag.valid_samples += n_samples
        for fl in per_packet_flags:
            if fl & int(V5Fad3Flags.SHORT_TAIL):
                diag.short_tail_packets += 1
            if fl & int(V5Fad3Flags.TIMING_ANOMALY):
                diag.timing_anomaly_packets += 1
            if fl & int(V5Fad3Flags.QUEUE_WARN):
                diag.queue_warn_packets += 1

        first_tick = int(ticks_us[0])
        last_tick = int(ticks_us[-1])
        if diag.first_tick_raw is None:
            diag.first_tick_raw = first_tick
            diag.first_tick_ms = first_tick / 1000.0
        diag.last_tick_raw = last_tick
        diag.last_tick_ms = last_tick / 1000.0

        for host, count in zip(hosts, counts, strict=True):
            if diag.first_host_mono_ns is None:
                diag.first_host_mono_ns = host
                diag.first_packet_samples = count
            elif diag.last_host_mono_ns is not None and host >= diag.last_host_mono_ns:
                diag.max_host_gap_ms = max(
                    diag.max_host_gap_ms, (host - diag.last_host_mono_ns) / 1_000_000.0
                )
            diag.last_host_mono_ns = host

        if not diag.clock_epochs or diag.clock_epochs[-1]["epoch_id"] != self._clock_epoch_id:
            diag.clock_epochs.append(
                {
                    "epoch_id": self._clock_epoch_id,
                    "reason": self._epoch_reason,
                    "stream_id": stream_id,
                    "seq_start": self._next_seq_num,
                    "first_tick_raw": first_tick,
                    "tick_unit": "us",
                    "first_host_mono_ns": hosts[0],
                    "stream_offset_s": 0.0,
                    "mapping": "V5 64-bit device microseconds",
                }
            )
            diag.clock_epoch_count += 1
            self._epoch_open = True

        diag.update_effective_hz()
        seq_start = self._next_seq_num
        self._next_seq_num += n_samples

        raw_uv = raw_uint16_to_uv(raw_adc)
        tick_float = ticks_us.astype(np.float64)
        device_s = tick_float / 1_000_000.0
        host_arr = (
            np.full(n_samples, hosts[0], dtype=np.int64)
            if len(hosts) == 1
            else np.repeat(np.asarray(hosts, dtype=np.int64), counts)
        )
        return EmgBatch(
            source_kind=self._source_kind,
            device_id=self._device_id,
            seq_start=seq_start,
            t_host_mono_ns=host_arr,
            t_device_s=device_s,
            raw_uv=raw_uv,
            tick_ms=tick_float / 1000.0,
            tick_raw=ticks_us,
            tick_unit="us",
            clock_epoch_id=self._clock_epoch_id,
            t_stream_s=device_s.copy(),
            packet_seq=packet_seq,
            wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
            stream_id=stream_id,
            slot_nums=slots,
            raw_adc=raw_adc,
            frame_flags=frame_flags,
            _trusted=True,
        )

    def _fast_uniform_batch(
        self, packets: Sequence[tuple[int, bytes | bytearray | memoryview]]
    ) -> EmgBatch | None:
        """Vectorized fast path when all packets share one valid count N and one stream_id."""
        if not packets:
            return None
        first_pkt = packets[0][1]
        ok0, count, first_sid = validate_fad3_header_fast(first_pkt)
        if not ok0:
            return None
        expected_len = 18 + 34 * count
        views: list[memoryview] = []
        hosts: list[int] = []
        for host, pkt in packets:
            try:
                view = memoryview(pkt).cast("B")
            except (TypeError, ValueError):
                return None
            if len(view) != expected_len:
                return None
            ok, c, sid = validate_fad3_header_fast(view)
            if not ok or c != count or sid != first_sid:
                return None
            views.append(view)
            hosts.append(int(host))

        dtype = _FAD3_DTYPES[count]
        wire = np.frombuffer(
            views[0] if len(views) == 1 else b"".join(views), dtype=dtype
        )
        t0 = wire["t0_us"].astype(np.uint64)
        if count > 1:
            deltas = wire["deltas"].astype(np.uint64)
            if np.any(deltas[:, 0] == 0):
                return None
            if count > 2 and np.any(deltas[:, 1:] <= deltas[:, :-1]):
                return None
            if np.any(t0 > _UINT64_MASK - deltas[:, -1]):
                return None
            ticks = np.empty((len(views), count), dtype=np.uint64)
            ticks[:, 0] = t0
            ticks[:, 1:] = t0[:, None] + deltas
            ticks_flat = ticks.ravel()
        else:
            ticks_flat = t0.copy()

        first_slots = wire["first_slot"].astype(np.uint32)
        offsets = np.arange(count, dtype=np.uint32)
        slots = (first_slots[:, None] + offsets[None, :]).ravel()
        pseq = np.repeat(wire["packet_seq"].astype(np.uint32), count)
        pkt_flags = (wire["flags_count"] & int(V5Fad3Flags.VALID_MASK)).astype(np.uint8)
        flags_flat = np.repeat(pkt_flags, count)
        raw_adc = wire["adc"].reshape(-1, BleConstants.EMG_CHANNEL_COUNT).astype(
            np.uint16, copy=True
        )

        self._diagnostics.total_packets += len(packets)
        return self._commit_decoded(
            stream_id=first_sid,
            ticks_us=ticks_flat,
            raw_adc=raw_adc,
            slots=slots,
            packet_seq=pseq,
            frame_flags=flags_flat,
            hosts=hosts,
            counts=[count] * len(hosts),
            per_packet_flags=pkt_flags.tolist(),
        )

    def _parse_single_scalar(
        self, packet: bytes | bytearray | memoryview, host: int
    ) -> EmgBatch | None:
        self._diagnostics.total_packets += 1
        try:
            frame = decode_fad3_v5_frame(packet, t_host_mono_ns=host)
        except V5ParseError as err:
            self._record_parse_error(err)
            return None

        ticks = np.array(frame.timestamps_us, dtype=np.uint64)
        slots = np.array(frame.slots, dtype=np.uint32)
        pseq = np.full(frame.count, frame.packet_seq, dtype=np.uint32)
        flags_arr = np.full(frame.count, frame.flags, dtype=np.uint8)
        return self._commit_decoded(
            stream_id=frame.stream_id,
            ticks_us=ticks,
            raw_adc=frame.adc,
            slots=slots,
            packet_seq=pseq,
            frame_flags=flags_arr,
            hosts=[host],
            counts=[frame.count],
            per_packet_flags=(frame.flags,),
        )

    def parse_packet_to_batch(
        self,
        packet: bytes | bytearray | memoryview,
        t_host_mono_ns: int | None = None,
    ) -> EmgBatch | None:
        host = host_monotonic_ns() if t_host_mono_ns is None else int(t_host_mono_ns)
        fast = self._fast_uniform_batch([(host, packet)])
        if fast is not None:
            return fast
        return self._parse_single_scalar(packet, host)

    def parse_packet(
        self,
        packet: bytes | bytearray | memoryview,
        t_host_mono_ns: int | None = None,
    ) -> list[EmgSample]:
        batch = self.parse_packet_to_batch(packet, t_host_mono_ns)
        return [] if batch is None else batch.to_samples()

    def parse_packets_to_batch(
        self, packets: Sequence[tuple[int, bytes | bytearray | memoryview]]
    ) -> EmgBatch | None:
        if not packets:
            return None
        if len(packets) == 1:
            host, packet = packets[0]
            return self.parse_packet_to_batch(packet, host)
        fast = self._fast_uniform_batch(packets)
        if fast is not None:
            return fast
        batches = [
            b
            for host, packet in packets
            if (b := self.parse_packet_to_batch(packet, host)) is not None
        ]
        if not batches:
            return None
        if len(batches) == 1:
            return batches[0]
        # Note: if mixed stream_ids appear in a single call, keep only packets matching
        # each stream in separate chunks or return first stream group if called directly;
        # normally BleakEmgSource filters stream_id at ingress.
        first = batches[0]
        if any(b.stream_id != first.stream_id for b in batches):
            # Keep deterministic concat per stream: return earliest stream_id's batches
            # only if all match; otherwise raise to prevent silent stream mixing.
            raise ValueError("Cannot concatenate V5 EmgBatches from different stream_ids")
        arrays = {
            name: np.concatenate([getattr(batch, name) for batch in batches])
            for name in (
                "t_host_mono_ns",
                "t_device_s",
                "raw_uv",
                "tick_ms",
                "tick_raw",
                "t_stream_s",
            )
        }
        return EmgBatch(
            source_kind=first.source_kind,
            device_id=first.device_id,
            seq_start=first.seq_start,
            tick_unit="us",
            clock_epoch_id=first.clock_epoch_id,
            anchor_eligible=EmgBatch.concatenate_anchors(batches),
            wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
            packet_seq=EmgBatch.concatenate_packet_seqs(batches),
            stream_id=first.stream_id,
            slot_nums=EmgBatch.concatenate_slot_nums(batches),
            raw_adc=EmgBatch.concatenate_raw_adc(batches),
            frame_flags=EmgBatch.concatenate_frame_flags(batches),
            **arrays,
            _trusted=True,
        )
