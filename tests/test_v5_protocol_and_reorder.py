"""S007 pure V5 (0x05) protocol, TV-01..TV-08 shared vectors, BLE control/ingress,
DEC-017 gap-only reorder, and independent MARK tail drain unit tests.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from emg_client.config.models import ConfigValidationError, EmgConfig
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleCommandRejected,
    BleConnectionPhase,
    NonV5FirmwareError,
    SimulatedBleGattTransport,
    V5HardwareFaultError,
)
from emg_client.emg.contracts import (
    RHS2116_LSB_UV,
    BleConstants,
    BleDeviceConfig,
    EmgBatch,
    V5CapFlags,
    V5ClockProbeResponse,
    V5ErrCode,
    V5ErrorResponse,
    V5Fad0Capabilities,
    V5Fad3Flags,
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
)
from emg_client.emg.mock_source import MockEmgSource
from emg_client.emg.parser import (
    EmgPacketParser,
    V5ParseError,
    decode_clock_probe_resp,
    decode_ctrl_req,
    decode_error_resp,
    decode_fad0,
    decode_fad3_v5_frame,
    decode_get_stats_resp,
    decode_info_page_resp,
    decode_mark_resp,
    decode_set_config_resp,
    decode_start_stream_resp,
    decode_stop_stream_resp,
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
    raw_uint16_to_uv,
    unpack_stats_page0,
    unpack_stats_page1,
    unpack_stats_page2,
    v5_fad3_calc_n_max,
    v5_fad3_min_mtu,
    v5_fad3_packet_len,
    v5_next_stream_id,
)
from emg_client.emg.reorder import EmgReorderBuffer, slice_batch_by_slot_range


class VirtualClock:
    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        self.mono_ns = int(start_ns)

    def now_ns(self) -> int:
        return self.mono_ns

    def advance_ms(self, delta_ms: float) -> None:
        self.mono_ns += round(delta_ms * 1_000_000)

    def sleep(self, seconds: float) -> None:
        self.mono_ns += round(seconds * 1_000_000_000)


# =========================================================================
# 1. Shared Protocol Test Vectors TV-01 .. TV-08 (byte-identical to C)
# =========================================================================


def test_tv01_fad3_min_short_tail() -> None:
    expected = bytes(
        [
            0x05, 0x11,
            0x00, 0x01,
            0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0xE8,
            0x80, 0x00,
        ]
    ) + (b"\x00" * 30)
    assert len(expected) == 52

    adc = np.zeros((1, 16), dtype=np.uint16)
    adc[0, 0] = 0x8000
    encoded = encode_fad3_v5_packet(
        stream_id=1,
        packet_seq=0,
        first_slot=0,
        t0_us=1000,
        deltas_us=(),
        raw_adc=adc,
        flags=int(V5Fad3Flags.SHORT_TAIL),
    )
    assert encoded == expected

    frame = decode_fad3_v5_frame(expected)
    assert frame.version == 0x05
    assert frame.count == 1
    assert frame.flags == int(V5Fad3Flags.SHORT_TAIL)
    assert frame.is_short_tail is True
    assert frame.stream_id == 1
    assert frame.packet_seq == 0
    assert frame.first_slot == 0
    assert frame.t0_us == 1000
    assert frame.adc[0, 0] == 0x8000

    uv = raw_uint16_to_uv(frame.adc[0])
    assert uv[0] == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(uv[1:], -6389.76, atol=1e-9)


def test_tv02_fad3_n2_contiguous_and_uv_conversion() -> None:
    expected = bytes(
        [
            0x05, 0x02,
            0x00, 0x02,
            0x00, 0x00, 0x00, 0x0A,
            0x00, 0x00, 0x00, 0x64,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x86, 0xA0,
            0x03, 0xE8,
        ]
    ) + (b"\x83\xE8" * 32)
    assert len(expected) == 86

    adc = np.full((2, 16), 33768, dtype=np.uint16)
    encoded = encode_fad3_v5_packet(
        stream_id=2,
        packet_seq=10,
        first_slot=100,
        timestamps_us=(100_000, 101_000),
        raw_adc=adc,
        flags=0,
    )
    assert encoded == expected

    parser = EmgPacketParser(source_kind="ble", device_id="AA:BB:CC:DD:EE:01", sample_rate_hz=1000)
    batch = parser.parse_packet_to_batch(expected, t_host_mono_ns=5_000_000)
    assert batch is not None
    assert batch.stream_id == 2
    assert batch.slot_nums.tolist() == [100, 101]
    assert batch.tick_raw.tolist() == [100_000, 101_000]
    assert batch.packet_seq.tolist() == [10, 10]
    assert batch.raw_adc.tolist() == [[33768] * 16, [33768] * 16]
    assert RHS2116_LSB_UV == 0.195
    np.testing.assert_allclose(batch.raw_uv, 195.0, atol=1e-12)


def test_tv03_tv04_tv05_fad3_rejections() -> None:
    parser = EmgPacketParser(source_kind="ble", device_id="AA:BB:CC:DD:EE:01", sample_rate_hz=1000)

    # TV-03: reserved bit7 = 1 (flags_count = 0x81)
    tv03 = bytearray(52)
    tv03[0] = 0x05
    tv03[1] = 0x81
    tv03[3] = 0x01
    with pytest.raises(V5ParseError) as e3:
        decode_fad3_v5_frame(tv03)
    assert e3.value.reason == "reserved_bit"
    assert parser.parse_packet_to_batch(tv03) is None
    assert parser.diagnostics.reserved_flag_count == 1

    # TV-04: non-increasing delta_us (N=3, [1000, 1000], [0, 1000], [2000, 1000])
    tv04 = bytearray(120)
    tv04[0] = 0x05
    tv04[1] = 0x03
    tv04[3] = 0x01
    for d0, d1 in ((1000, 1000), (0, 1000), (2000, 1000)):
        tv04[20:24] = d0.to_bytes(2, "big") + d1.to_bytes(2, "big")
        with pytest.raises(V5ParseError) as e4:
            decode_fad3_v5_frame(tv04)
        assert e4.value.reason == "non_monotonic_delta"
        assert parser.parse_packet_to_batch(tv04) is None
    assert parser.diagnostics.invalid_delta_count == 3

    # TV-05: declared N=2 expects 86 B, received 85 B
    tv05 = bytearray(85)
    tv05[0] = 0x05
    tv05[1] = 0x02
    tv05[3] = 0x01
    tv05[20:22] = (1000).to_bytes(2, "big")
    with pytest.raises(V5ParseError) as e5:
        decode_fad3_v5_frame(tv05)
    assert e5.value.reason == "bad_length"
    assert parser.parse_packet_to_batch(tv05) is None
    assert parser.diagnostics.truncated_segment_count == 1

    # Structural rejections: legacy version 0x04, N=0, N=15, stream_id=0, too short
    bad = bytearray(52)
    bad[0], bad[1], bad[3] = 0x04, 0x01, 0x01
    assert parser.parse_packet_to_batch(bad) is None
    bad[0], bad[1], bad[3] = 0x05, 0x00, 0x01
    assert parser.parse_packet_to_batch(bad) is None
    bad[1] = 0x0F
    assert parser.parse_packet_to_batch(bad) is None
    bad[1], bad[3] = 0x01, 0x00
    assert parser.parse_packet_to_batch(bad) is None
    assert parser.parse_packet_to_batch(bad[:19]) is None
    assert parser.diagnostics.malformed_packets == 10


def test_tv06_tv07_mark_and_clock_probe_vectors() -> None:
    # TV-06: MARK(RECORD_START) response (20 B)
    tv06 = bytes.fromhex("05840007000100010000138800000000004C4B40")
    mark = V5MarkResponse(
        txn_id=7,
        status=0,
        mark_kind=V5MarkKind.RECORD_START,
        stream_id=1,
        mark_slot=5000,
        mark_time_us=5_000_000,
    )
    assert encode_mark_resp(mark) == tv06
    decoded_mark = decode_mark_resp(tv06)
    assert decoded_mark == mark

    # TV-07: CLOCK_PROBE response (20 B)
    tv07 = bytes.fromhex("0586000800000000000F424000000000000F4308")
    probe = V5ClockProbeResponse(txn_id=8, t2_us=1_000_000, t3_us=1_000_200)
    assert encode_clock_probe_resp(probe) == tv07
    decoded_probe = decode_clock_probe_resp(tv07)
    assert decoded_probe == probe
    assert decoded_probe.t3_us - decoded_probe.t2_us == 200


def test_tv08_mtu_boundaries_and_formulas() -> None:
    # Default cap (0 or 6)
    expected_default = [
        (23, 6, 0),
        (54, 6, 0),
        (55, 6, 1),
        (88, 6, 1),
        (89, 6, 2),
        (122, 6, 2),
        (123, 6, 3),
        (156, 6, 3),
        (157, 6, 4),
        (185, 6, 4),
        (190, 6, 4),
        (191, 6, 5),
        (224, 6, 5),
        (225, 6, 6),
        (247, 0, 6),
        (498, 6, 6),
        # Large-packet test mode (N_cap = 14)
        (496, 14, 13),
        (497, 14, 14),
        (517, 14, 14),
    ]
    for mtu, cap, exp in expected_default:
        assert v5_fad3_calc_n_max(mtu, cap) == exp

    assert v5_fad3_packet_len(1) == 52
    assert v5_fad3_packet_len(6) == 222
    assert v5_fad3_packet_len(14) == 494
    assert v5_fad3_min_mtu(1) == 55
    assert v5_fad3_min_mtu(4) == 157
    assert v5_fad3_min_mtu(6) == 225
    assert v5_fad3_min_mtu(14) == 497
    assert v5_next_stream_id(0) == 1
    assert v5_next_stream_id(65535) == 1


def test_fad0_and_all_8_control_commands_roundtrip() -> None:
    caps = V5Fad0Capabilities(
        proto_ver=0x05,
        proto_minor=0x01,
        cap_flags=int(
            V5CapFlags.HW_TIMER
            | V5CapFlags.CLOCK_PROBE
            | V5CapFlags.MARK
            | V5CapFlags.LARGE_PKT_TEST
            | V5CapFlags.OTA
        ),
        hw_state=int(V5HwState.IDLE_READY),
        supported_rates_mask=0x1F,
        effective_mtu=247,
        boot_id=0xA55A1234,
        active_stream_id=0,
        active_cfg_ver=3,
        ring_capacity=512,
        default_max_pkt_n=6,
        battery_pct=0xFF,
    )
    raw = encode_fad0(caps)
    assert len(raw) == 20
    assert raw[16:18] == b"\x02\x00"
    assert decode_fad0(raw) == caps
    assert caps.battery_level is None
    assert caps.supported_rates_hz == (250, 500, 1000, 1200, 2000)

    # Reject invalid FAD0 fields
    for idx, val in ((0, 0x04), (2, 0x01), (19, 101)):
        bad = bytearray(raw)
        bad[idx] = val
        with pytest.raises(ValueError):
            decode_fad0(bad)
    bad_boot = bytearray(raw)
    bad_boot[8:12] = b"\x00\x00\x00\x00"
    with pytest.raises(ValueError):
        decode_fad0(bad_boot)

    # All 8 FAD1 requests + FAD2 responses
    reqs = [
        (encode_get_info_page_req(1, 2), V5Opcode.GET_INFO_PAGE, 5),
        (encode_set_config_req(2, 3, dsp_flags=0x2B, max_pkt_n=6), V5Opcode.SET_CONFIG, 10),
        (encode_start_stream_req(3, 4), V5Opcode.START_STREAM, 6),
        (encode_mark_req(4, 1, V5MarkKind.RECORD_END), V5Opcode.MARK, 8),
        (encode_stop_stream_req(5, 1, 1500), V5Opcode.STOP_STREAM, 8),
        (encode_clock_probe_req(6), V5Opcode.CLOCK_PROBE, 4),
        (encode_get_stats_req(7, 1, 9, 2), V5Opcode.GET_STATS, 8),
        (encode_query_txn_req(8, 7), V5Opcode.QUERY_TXN, 6),
    ]
    for payload, op, exp_len in reqs:
        assert len(payload) == exp_len
        err, dec = decode_ctrl_req(payload)
        assert err == V5ErrCode.OK and dec is not None and dec.opcode == op

    # Response roundtrips
    info = V5InfoPageResponse(1, 0, 3, bytes(range(14)))
    assert decode_info_page_resp(encode_info_page_resp(info)) == info
    cfg = V5SetConfigResponse(2, 4, 3, 10, 5, 0x0B, 6, 0)
    assert decode_set_config_resp(encode_set_config_resp(cfg)) == cfg
    start = V5StartStreamResponse(3, 1, 4, 6, 0, 1234567890123)
    assert decode_start_stream_resp(encode_start_stream_resp(start)) == start
    stop = V5StopStreamResponse(5, 1, 60000, 1, 0, 60123456)
    assert decode_stop_stream_resp(encode_stop_stream_resp(stop)) == stop
    p0 = V5StatsPage0(100_000, 2, 1)
    p1 = V5StatsPage1(3, 0, 99_994)
    p2 = V5StatsPage2(16_666, 412, 5, 18, 4)
    assert unpack_stats_page0(pack_stats_page0(p0)) == p0
    assert unpack_stats_page1(pack_stats_page1(p1)) == p1
    assert unpack_stats_page2(pack_stats_page2(p2)) == p2
    st = V5GetStatsPageResponse(7, 1, 9, 2, pack_stats_page2(p2))
    assert decode_get_stats_resp(encode_get_stats_resp(st)) == st
    err_r = V5ErrorResponse(8, int(V5Opcode.QUERY_TXN), V5ErrCode.TXN_CONFLICT, 7)
    assert decode_error_resp(encode_error_resp(err_r)) == err_r


# =========================================================================
# 2. BLE Control Plane: FAD0 Guard, FW-08, QUERY_TXN Idempotency, Early Packets
# =========================================================================


def test_missing_fad0_or_non_v5_rejected_without_fallback() -> None:
    t_no_fad0 = SimulatedBleGattTransport(has_fad0=False)
    src = BleakEmgSource(transport=t_no_fad0, source_kind="mock")
    with pytest.raises(NonV5FirmwareError, match="FAD0|V5"):
        src.connect()
    assert not src.is_connected

    t_v4 = SimulatedBleGattTransport(proto_ver=0x04)
    src_v4 = BleakEmgSource(transport=t_v4, source_kind="mock")
    with pytest.raises(NonV5FirmwareError, match="V5"):
        src_v4.connect()
    assert not src_v4.is_connected


def test_hw_fault_blocks_start_stream_and_mtu_guard() -> None:
    t_fault = SimulatedBleGattTransport(hw_state=int(V5HwState.FAULT_BASE) + 3)
    src = BleakEmgSource(transport=t_fault, source_kind="mock")
    src.connect()
    assert src.fad0_capabilities is not None and src.fad0_capabilities.is_hw_fault
    assert src.fad0_capabilities.hw_fault_code == 3
    with pytest.raises(V5HardwareFaultError):
        src.start_stream()
    src.disconnect()

    t_low_mtu = SimulatedBleGattTransport(negotiated_mtu=54)
    src2 = BleakEmgSource(transport=t_low_mtu, source_kind="mock")
    src2.connect()
    with pytest.raises(RuntimeError, match="MTU"):
        src2.start_stream()
    src2.disconnect()


def test_v5_connect_fw08_subscribe_order_mark_probe_stats_and_query_txn_recovery() -> None:
    clock = VirtualClock()
    transport = SimulatedBleGattTransport(negotiated_mtu=247)
    cfg = BleDeviceConfig(sampling_rate=1000, command_timeout_ms=50, query_txn_retries=2)
    src = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        ble_config=cfg,
        clock_fn=clock.now_ns,
        sleep_fn=clock.sleep,
    )

    # Track subscribe vs write ordering to prove FW-08 (FAD3 subscribed BEFORE SET_CONFIG/START)
    events: list[str] = []
    orig_sub3 = transport.subscribe_fad3
    orig_write1 = transport.write_fad1

    def tracked_sub3(cb):
        events.append("SUBSCRIBE_FAD3")
        return orig_sub3(cb)

    def tracked_write1(payload, **kw):
        _, req = decode_ctrl_req(payload)
        if req is not None:
            events.append(req.opcode.name)
        return orig_write1(payload, **kw)

    transport.subscribe_fad3 = tracked_sub3  # type: ignore[method-assign]
    transport.write_fad1 = tracked_write1  # type: ignore[method-assign]

    src.connect()
    assert src.phase == BleConnectionPhase.CONNECTED_PHASE1
    assert src.device_info is not None
    assert src.device_info.device_uid_hex == "1122334455667788"
    assert src.device_info.fw_version_str == "1.2.1"
    assert src.link_diagnostics.battery_level is None  # 0xFF -> unknown (never fake 100%)

    # Drop the START_STREAM FAD2 ACK so host MUST recover via QUERY_TXN without re-executing START
    orig_start_trigger = {"armed": True}

    def drop_start_ack_once(payload, **kw):
        _, req = decode_ctrl_req(payload)
        if req is not None and req.opcode == V5Opcode.START_STREAM and orig_start_trigger["armed"]:
            orig_start_trigger["armed"] = False
            transport.drop_next_fad2_acks = 1
        return tracked_write1(payload, **kw)

    transport.write_fad1 = drop_start_ack_once  # type: ignore[method-assign]

    src.start_stream()
    assert src.is_streaming
    assert src.active_stream_id == 1
    assert transport.executed_start_count == 1  # Never re-executed START_STREAM!
    assert src.link_diagnostics.query_txn_recovered_count == 1

    # Verify FW-08 ordering: SUBSCRIBE_FAD3 before SET_CONFIG and START_STREAM
    sub_idx = events.index("SUBSCRIBE_FAD3")
    cfg_idx = events.index("SET_CONFIG")
    start_idx = events.index("START_STREAM")
    assert sub_idx < cfg_idx < start_idx

    # MARK(RECORD_START) with dropped FAD2 ACK -> QUERY_TXN recovers without duplicate MARK
    transport.drop_next_fad2_acks = 1
    m_start = src.send_mark(V5MarkKind.RECORD_START)
    assert m_start.mark_kind == V5MarkKind.RECORD_START
    assert m_start.stream_id == 1
    assert transport.executed_mark_count == 1
    assert src.link_diagnostics.query_txn_recovered_count == 2

    # CLOCK_PROBE pairs host T1/T4 with firmware T2/T3
    probe = src.send_clock_probe()
    assert probe.t3_dev_us > probe.t2_dev_us
    assert probe.t4_host_ns >= probe.t1_host_ns

    # GET_STATS(0..2) returns consistent snapshot sharing one snapshot_id
    transport.push_fad3_v5_samples(np.full((6, 16), 33768, dtype=np.uint16))
    stats = src.get_device_stats()
    assert stats.stream_id == 1
    assert stats.snapshot_id >= 1
    assert stats.page1.first_submit_samples == 6
    assert stats.page2.tx_packets_submitted == 1

    # STOP_STREAM returns end_slot and preserves persistent GATT link
    stop_resp = src.stop_stream()
    assert stop_resp is not None
    assert stop_resp.stream_id == 1
    assert stop_resp.drained_flag == 1
    assert src.is_connected and not src.is_streaming

    # Frozen stats still readable after STOP_STREAM
    frozen = src.get_device_stats(stream_id=1)
    assert frozen.stream_id == 1
    src.disconnect()


def test_early_packet_buffering_bounded_and_stream_filtered() -> None:
    transport = SimulatedBleGattTransport()
    src = BleakEmgSource(transport=transport, source_kind="mock")
    src.connect()

    # Prepare 2 matching early packets (next stream_id will be 1) + 1 wrong stream_id=99
    adc = np.full((2, 16), 33768, dtype=np.uint16)
    good_0 = encode_fad3_v5_packet(1, 0, 0, timestamps_us=(1000, 2000), raw_adc=adc)
    good_1 = encode_fad3_v5_packet(1, 1, 2, timestamps_us=(3000, 4000), raw_adc=adc)
    wrong = encode_fad3_v5_packet(99, 0, 0, timestamps_us=(1000, 2000), raw_adc=adc)
    transport.early_fad3_on_start = [wrong, good_0, good_1]

    src.start_stream()
    assert src.link_diagnostics.early_packet_buffered_count == 3
    assert src.link_diagnostics.early_packet_accepted_count == 2
    assert src.link_diagnostics.early_packet_discarded_count == 1
    assert src.has_received_first_stream_packet is True

    batch = src.read_batch(timeout_s=0.0)
    assert batch is not None
    assert batch.stream_id == 1
    assert batch.slot_nums.tolist() == [0, 1, 2, 3]
    src.disconnect()

    # Verify early-packet buffer hard cap of 64 packets
    transport2 = SimulatedBleGattTransport()
    src2 = BleakEmgSource(transport=transport2, source_kind="mock")
    src2.connect()
    transport2.early_fad3_on_start = [
        encode_fad3_v5_packet(
            1, i, i * 2, timestamps_us=(1000 + i * 2000, 2000 + i * 2000), raw_adc=adc
        )
        for i in range(70)
    ]
    src2.start_stream()
    assert src2.link_diagnostics.early_packet_buffered_count == 64
    assert src2.link_diagnostics.early_packet_overflow_count == 6
    src2.disconnect()


def test_callback_ingress_metering_and_nonblocking_queue_overflow() -> None:
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    src = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        notification_queue_size=2,
        clock_fn=clock.now_ns,
        sleep_fn=clock.sleep,
    )
    src.connect()
    src.start_stream()

    adc = np.full((6, 16), 33768, dtype=np.uint16)
    # Push 3 valid packets into queue of maxsize=2 -> 3rd drops non-blocking!
    for i in range(3):
        clock.advance_ms(6.0)
        transport.push_fad3_v5_samples(adc, first_slot=i * 6, packet_seq=i)
    # Also push 1 bad-header packet (version=0x04) -> counted at callback, never enters queue
    bad_pkt = bytearray(52)
    bad_pkt[0], bad_pkt[1], bad_pkt[3] = 0x04, 0x01, 0x01
    transport.push_fad3_packet(bytes(bad_pkt))

    clock.advance_ms(20.0)
    ingress = src.ingress_snapshot()
    assert ingress["ingress_packets"] == 3
    assert ingress["ingress_samples_nominal"] == 18
    assert ingress["ingress_bad_header_count"] == 1
    assert ingress["queue_depth"] == 2
    assert ingress["notification_overflow_count"] == 1
    assert ingress["oldest_queued_age_ms"] == pytest.approx(32.0, abs=0.5)
    assert ingress["ingress_rate_hz_0_5s"] > 0.0

    # Drain the 2 queued packets
    batch = src.read_batch(timeout_s=0.0)
    assert batch is not None and batch.sample_count == 12
    assert src.ingress_snapshot()["queue_depth"] == 0
    src.disconnect()


def test_v5_command_rejection_raises_ble_command_rejected() -> None:
    transport = SimulatedBleGattTransport()
    transport.reject_opcodes[V5Opcode.START_STREAM] = V5ErrCode.OTA_ACTIVE
    src = BleakEmgSource(transport=transport, source_kind="mock")
    src.connect()
    with pytest.raises(BleCommandRejected) as exc_info:
        src.start_stream()
    assert exc_info.value.err_code == V5ErrCode.OTA_ACTIVE
    assert src.link_diagnostics.command_rejected_count == 1


# =========================================================================
# 3. DEC-017 Gap-Only Reorder & Independent MARK Tail Drain (P0-7 Fix)
# =========================================================================


def _make_v5_batch(
    slots: list[int],
    recv_host_ns: int | list[int],
    *,
    stream_id: int = 1,
    rate_hz: int = 1000,
    adc_value: int = 33768,
    packet_seq: int | list[int] = 0,
    clock_epoch_id: int = 0,
) -> EmgBatch:
    n = len(slots)
    ticks_us = np.array([1_000_000 + (s * 1_000_000) // rate_hz for s in slots], dtype=np.uint64)
    hosts = (
        np.full(n, int(recv_host_ns), dtype=np.int64)
        if isinstance(recv_host_ns, int)
        else np.array(recv_host_ns, dtype=np.int64)
    )
    pseq = (
        np.full(n, int(packet_seq), dtype=np.uint32)
        if isinstance(packet_seq, int)
        else np.array(packet_seq, dtype=np.uint32)
    )
    raw_adc = np.full((n, 16), adc_value, dtype=np.uint16)
    return EmgBatch(
        source_kind="ble",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        t_host_mono_ns=hosts,
        t_device_s=ticks_us.astype(np.float64) / 1_000_000.0,
        raw_uv=raw_uint16_to_uv(raw_adc),
        tick_raw=ticks_us,
        tick_unit="us",
        clock_epoch_id=clock_epoch_id,
        wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
        packet_seq=pseq,
        stream_id=stream_id,
        slot_nums=np.array(slots, dtype=np.uint32),
        raw_adc=raw_adc,
        frame_flags=np.zeros(n, dtype=np.uint8),
    )


def test_reorder_window_bounds_and_default_150ms() -> None:
    cfg = EmgConfig()
    assert cfg.reorder_window_seconds == pytest.approx(0.15)
    assert cfg.tick_unit == "us"
    assert cfg.reorder_mode == "active"

    for bad in (-0.01, 0.51, 1.0, float("nan"), float("inf"), True):
        with pytest.raises((ValueError, ConfigValidationError)):
            EmgReorderBuffer(reorder_window_seconds=bad)  # type: ignore[arg-type]


def test_dec017_contiguous_zero_ms_passthrough() -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    for pkt_idx in range(5):
        slots = list(range(pkt_idx * 6, (pkt_idx + 1) * 6))
        t_ns = 1_000_000_000 + pkt_idx * 6_000_000
        res = rb.push(_make_v5_batch(slots, t_ns, packet_seq=pkt_idx), t_ns)
        # Every contiguous packet emits immediately with ZERO reorder wait!
        assert sum(b.sample_count for b in res.batches) == 6
        assert rb.pending_samples == 0
        assert rb.gap_deadline_ns is None
        assert rb.next_expected_slot == (pkt_idx + 1) * 6


def test_dec017_gap_deadline_not_extended_and_anti_lag_backfill() -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    # 1. Contiguous slots 0..5 arrive at t=1.000s -> immediate emit, next_expected=6
    res0 = rb.push(_make_v5_batch([0, 1, 2, 3, 4, 5], 1_000_000_000, packet_seq=0), 1_000_000_000)
    assert [s for b in res0.batches for s in b.slot_nums.tolist()] == [0, 1, 2, 3, 4, 5]

    # 2. Slots 12..17 arrive at t=1.012s -> exposes gap [6, 12), deadline = 1.162s
    res1 = rb.push(
        _make_v5_batch([12, 13, 14, 15, 16, 17], 1_012_000_000, packet_seq=2),
        1_012_000_000,
    )
    assert res1.batches == []
    assert rb.gap_exposed_host_ns == 1_012_000_000
    assert rb.gap_deadline_ns == 1_162_000_000

    # 3. Further-ahead packet 18..23 arrives at t=1.100s -> MUST NOT extend deadline!
    res2 = rb.push(
        _make_v5_batch([18, 19, 20, 21, 22, 23], 1_100_000_000, packet_seq=3),
        1_100_000_000,
    )
    assert res2.batches == []
    assert rb.gap_deadline_ns == 1_162_000_000

    # 4. At t=1.161999999s (1 ns before deadline), gap still open
    assert rb.pop_due(1_161_999_999) == []

    # 5. Anti-lag check: backfill packet 6..11 had callback recv_host_ns=1.150s (< 1.162s),
    #    even though P2 main loop dequeues late at now_host_ns=2.000s!
    res3 = rb.push(_make_v5_batch([6, 7, 8, 9, 10, 11], 1_150_000_000, packet_seq=1), 2_000_000_000)
    emitted_slots = [s for b in res3.batches for s in b.slot_nums.tolist()]
    assert emitted_slots == list(range(6, 24))
    assert rb.pending_samples == 0
    assert rb.diagnostics.backfilled_samples_count == 6
    assert rb.diagnostics_snapshot()["backfill_lateness_ms"] == {
        "count": 6, "p50": 138, "p95": 138, "p99": 138, "max": 138,
    }
    assert rb.diagnostics.late_dropped_count == 0
    assert rb.diagnostics.confirmed_missing_slots == 0


@pytest.mark.parametrize(
    "last_ns", [150_000_000, 170_000_000, 189_999_999, 190_000_000, 190_000_001]
)
def test_dec017_successive_gaps_use_their_own_callback_deadlines(last_ns: int) -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    start = 1_000_000_000
    emitted = []
    for seq, ms in [(0, 0), (2, 12), (4, 40), (1, 100)]:
        host = start + ms * 1_000_000
        packet = _make_v5_batch(list(range(seq * 6, seq * 6 + 6)), host, packet_seq=seq)
        res = rb.push(packet, host)
        emitted.extend(s for b in res.batches for s in b.slot_nums.tolist())
        assert not res.settled_gaps
        if seq in (2, 4):
            assert rb.gap_deadline_ns == 1_162_000_000

    assert emitted == list(range(18))
    assert rb.gap_exposed_host_ns == 1_040_000_000
    assert rb.gap_deadline_ns == 1_190_000_000
    host = start + last_ns
    res = rb.push(_make_v5_batch(list(range(18, 24)), host, packet_seq=3), host)
    emitted.extend(s for b in res.batches for s in b.slot_nums.tolist())

    expired = last_ns >= 190_000_000
    assert emitted == [s for s in range(30) if not (expired and 18 <= s < 24)]
    assert [(g.start_slot, g.end_slot, g.reason) for g in res.settled_gaps] == (
        [(18, 24, "reorder_timeout")] if expired else []
    )
    assert rb.pop_due_with_gaps(2_000_000_000) == ([], ())
    assert rb.settled_gaps == res.settled_gaps
    assert rb.next_expected_slot == 30 and rb.pending_samples == 0
    assert rb.gap_deadline_ns is None and rb.gap_exposed_host_ns is None
    diag = rb.diagnostics_snapshot()
    assert diag["emitted_samples"] == diag["unique_samples_accepted"] == len(emitted)
    assert diag["duplicate_skipped_count"] == 0
    assert diag["late_dropped_count"] == diag["confirmed_missing_slots"] == (6 if expired else 0)
    assert diag["settled_gap_count"] == diag["confirmed_missing_packets"] == int(expired)
    assert diag["packet_seq_quality"]["recovered_out_of_order_packets"] == (1 if expired else 2)
    assert diag["packet_seq_quality"]["duplicate_packets_count"] == 0


def test_dec017_successive_backfills_in_one_delayed_queue_read() -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    batch = _make_v5_batch(
        [0, 2, 4, 1, 3],
        [1_000_000_000, 1_012_000_000, 1_040_000_000, 1_100_000_000, 1_170_000_000],
        packet_seq=[0, 2, 4, 1, 3],
    )
    res = rb.push(batch, 2_000_000_000)
    assert [s for b in res.batches for s in b.slot_nums.tolist()] == list(range(5))
    assert not res.settled_gaps
    assert rb.diagnostics_snapshot()["backfill_lateness_ms"]["max"] == 130


def test_dec017_partial_fill_keeps_earliest_exposure_even_beyond_nearer_packet() -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    rb.push(_make_v5_batch([0], 1_000_000_000), 1_000_000_000)
    # Slot 5 exposed every hole before it. Filling 1 and then 2 also releases 3.
    for slot, ms in [(5, 12), (3, 40), (6, 50), (1, 100), (2, 110)]:
        host = 1_000_000_000 + ms * 1_000_000
        rb.push(_make_v5_batch([slot], host, packet_seq=slot), host)
        assert rb.gap_exposed_host_ns == 1_012_000_000
        assert rb.gap_deadline_ns == 1_162_000_000
    assert rb.next_expected_slot == 4
    assert not rb.pop_due(1_161_999_999)
    batches, gaps = rb.pop_due_with_gaps(1_162_000_000)
    assert [(g.start_slot, g.end_slot) for g in gaps] == [(4, 5)]
    assert batches[0].slot_nums.tolist() == [5, 6]


def test_dec017_capacity_eviction_rearms_from_remaining_callbacks() -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15, max_buffered_slots=16)
    for seq, first, ms in [(0, 0, 0), (2, 12, 12), (4, 24, 40), (5, 30, 50)]:
        host = 1_000_000_000 + ms * 1_000_000
        res = rb.push(_make_v5_batch(list(range(first, first + 6)), host, packet_seq=seq), host)
    assert [(g.start_slot, g.end_slot, g.reason) for g in res.settled_gaps] == [
        (6, 12, "buffer_capacity_eviction")
    ]
    assert res.batches[0].slot_nums.tolist() == list(range(12, 18))
    assert rb.diagnostics.peak_occupancy_samples == rb.capacity == 16
    assert rb.diagnostics.buffer_overflow_evicted_count == 1
    assert rb.gap_deadline_ns == 1_190_000_000
    batches, gaps = rb.pop_due_with_gaps(1_190_000_000)
    assert [(g.start_slot, g.end_slot) for g in gaps] == [(18, 24)]
    assert batches[0].slot_nums.tolist() == list(range(24, 36))
    assert rb.pending_samples == 0 and rb.gap_deadline_ns is None


def test_dec017_mark_timeout_preserves_later_preview_gap_deadline() -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    for slot, ms in [(0, 0), (2, 12), (4, 40)]:
        host = 1_000_000_000 + ms * 1_000_000
        rb.push(_make_v5_batch([slot], host, packet_seq=slot), host)
    deadline = rb.begin_mark_record_end(1, 3, 1_100_000_000, drain_timeout_s=0.07)
    assert not rb.pop_due(1_162_000_000)
    batches, gaps = rb.pop_due_with_gaps(deadline)
    assert [(g.start_slot, g.end_slot, g.reason) for g in gaps] == [(1, 2, "mark_drain_timeout")]
    assert batches[0].slot_nums.tolist() == [2]
    assert rb.mark_drain_state.timed_out
    assert rb.gap_deadline_ns == 1_190_000_000
    res = rb.push(_make_v5_batch([3], 1_180_000_000, packet_seq=3), 1_180_000_000)
    assert res.batches[0].slot_nums.tolist() == [3, 4]
    assert not res.settled_gaps


def test_dec017_slot_value_conflict_and_duplicate_vs_late() -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    rb.push(_make_v5_batch([0, 1], 1_000_000_000, packet_seq=0, adc_value=33000), 1_000_000_000)
    # Expose gap [2, 4) with slot 4, 5 at adc=34000
    rb.push(_make_v5_batch([4, 5], 1_010_000_000, packet_seq=2, adc_value=34000), 1_010_000_000)
    # Duplicate slot 4, 5 arrives with DIFFERENT adc=35000 -> conflict counted, first kept!
    rb.push(_make_v5_batch([4, 5], 1_020_000_000, packet_seq=2, adc_value=35000), 1_020_000_000)
    assert rb.diagnostics.slot_value_conflicts == 2
    assert rb.diagnostics.duplicate_skipped_count == 2

    # Expire gap [2, 4) at t=1.200s
    batches, gaps = rb.pop_due_with_gaps(1_200_000_000)
    assert len(gaps) == 1
    assert (gaps[0].start_slot, gaps[0].end_slot, gaps[0].missing_count) == (2, 4, 2)
    assert batches[0].slot_nums.tolist() == [4, 5]
    # First-arrived ADC code 34000 preserved!
    assert np.all(batches[0].raw_adc == 34000)

    # Now send already-emitted slot 0 -> duplicate; and never-emitted settled-gap slot 2 -> late!
    rb.push(_make_v5_batch([0], 1_210_000_000, packet_seq=0, adc_value=33000), 1_210_000_000)
    rb.push(_make_v5_batch([2], 1_215_000_000, packet_seq=1, adc_value=33000), 1_215_000_000)
    assert rb.diagnostics.duplicate_skipped_count == 3
    assert rb.diagnostics.late_dropped_count == 1


def test_dec017_huge_100k_slot_gap_uses_o1_compact_interval_memory() -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    rb.push(_make_v5_batch([0, 1], 1_000_000_000, packet_seq=0), 1_000_000_000)
    # Jump 100,000 missing slots!
    rb.push(_make_v5_batch([100_002, 100_003], 1_050_000_000, packet_seq=1), 1_050_000_000)
    assert rb.pending_samples == 2  # O(arrived), NOT O(gap)

    batches, gaps = rb.pop_due_with_gaps(1_250_000_000)
    assert len(gaps) == 1
    assert gaps[0].start_slot == 2
    assert gaps[0].end_slot == 100_002
    assert gaps[0].missing_count == 100_000
    assert rb.diagnostics.confirmed_missing_slots == 100_000
    assert batches[0].slot_nums.tolist() == [100_002, 100_003]


def test_p0_7_independent_mark_tail_drain_not_truncated_by_150ms_window() -> None:
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    # Stream starts, MARK(RECORD_START) at slot 10, receives slots 0..99
    rb.begin_mark_record_start(stream_id=1, start_slot=10)
    res0 = rb.push(_make_v5_batch(list(range(0, 100)), 1_000_000_000, packet_seq=0), 1_000_000_000)
    assert rb.next_expected_slot == 100
    rec0, _ = slice_batch_by_slot_range(res0.batches[0], start_slot=10, end_slot=120)
    assert rec0 is not None and rec0.slot_nums[0] == 10 and rec0.slot_nums[-1] == 99

    # Stop recording (keep preview): MARK(RECORD_END) returns S_end = 120.
    # Slots 100..119 are still draining from wristband 512-slot ring; meanwhile a preview packet
    # [118..123] arrives out-of-order at t=1.100s exposing gap [100, 118).
    deadline_ns = rb.begin_mark_record_end(
        stream_id=1,
        end_slot=120,
        now_host_ns=1_100_000_000,
        pending_device_samples=20,
        drain_timeout_s=2.0,
    )
    assert deadline_ns == 3_100_000_000
    rb.push(
        _make_v5_batch([118, 119, 120, 121, 122, 123], 1_100_000_000, packet_seq=20),
        1_100_000_000,
    )
    assert rb.is_mark_drain_complete(1_100_000_000) is False

    # Advance 400 ms (well beyond 150 ms reorder window!): MUST NOT prematurely truncate [100, 118)!
    early_due, early_gaps = rb.pop_due_with_gaps(1_500_000_000)
    assert early_due == []
    assert early_gaps == ()
    assert rb.is_mark_drain_complete(1_500_000_000) is False

    # Delayed tail [100..117] arrives at t=1.550s -> completes drain cleanly with 0 missing slots!
    res_tail = rb.push(
        _make_v5_batch(list(range(100, 118)), 1_550_000_000, packet_seq=19), 1_550_000_000
    )
    assert rb.is_mark_drain_complete(1_550_000_000) is True
    assert rb.mark_drain_state.timed_out is False
    assert rb.diagnostics.confirmed_missing_slots == 0
    assert len(res_tail.batches) == 1
    assert res_tail.batches[0].slot_nums.tolist() == list(range(100, 124))

    # Cross-boundary split accurately separates [100..119] (recording) vs [120..123] (preview)
    rec_tail, preview_head = slice_batch_by_slot_range(
        res_tail.batches[0], start_slot=10, end_slot=120
    )
    assert rec_tail is not None and rec_tail.slot_nums.tolist() == list(range(100, 120))
    assert preview_head is not None and preview_head.slot_nums.tolist() == [120, 121, 122, 123]


# =========================================================================
# 4. Pure V5 MockEmgSource (5 Rates, Fault Injection, V5 Control Helpers)
# =========================================================================


@pytest.mark.parametrize("rate_hz", [250, 500, 1000, 1200, 2000])
def test_mock_emg_source_v5_all_5_rates_and_1200hz_fractional_timing(rate_hz: int) -> None:
    src = MockEmgSource(
        sample_rate_hz=rate_hz,
        segments_per_packet=6,
        realtime_pacing=False,
        start_tick_us=1_000_000,
    )
    with src:
        src.start_stream()
        b = src.read_batch()
        assert b is not None
        assert b.wire_protocol == BleConstants.WIRE_PROTOCOL_V5
        assert b.stream_id == 1
        assert b.slot_nums.tolist() == [0, 1, 2, 3, 4, 5]
        assert src.last_encoded_packet is not None
        assert len(src.last_encoded_packet) == v5_fad3_packet_len(6)
        assert src.last_encoded_packet[0] == 0x05
        if rate_hz == 1200:
            deltas = np.diff(b.tick_raw).tolist()
            assert deltas == [833, 833, 834, 833, 833]
        mark = src.send_mark(V5MarkKind.RECORD_START)
        assert mark.mark_slot == 6
        probe = src.send_clock_probe()
        assert probe.t3_dev_us > probe.t2_dev_us
        stats = src.get_device_stats()
        assert stats.page1.first_submit_samples == 6


def test_mock_v5_fault_injection_short_tail_conflict_and_reorder() -> None:
    clock = VirtualClock()
    src = MockEmgSource(
        sample_rate_hz=1000,
        segments_per_packet=6,
        realtime_pacing=False,
        clock_fn=clock.now_ns,
    )
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    with src:
        src.start_stream()
        b0 = src.read_batch()
        assert b0 is not None
        rb.push(b0, int(b0.t_host_mono_ns[-1]))

        # Short-tail packet before slot jump
        src.inject_short_tail_packet(count=2)
        b_short = src.read_batch()
        assert b_short is not None and b_short.sample_count == 2
        assert bool(b_short.frame_flags[0] & int(V5Fad3Flags.SHORT_TAIL))
        rb.push(b_short, int(b_short.t_host_mono_ns[-1]))

        # Reserved flag bit rejected by parser
        src.inject_reserved_flag_bit(count=1)
        assert src.read_batch() is None
        assert src.diagnostics.reserved_flag_count == 1

        # Invalid non-monotonic delta rejected by parser
        src.inject_invalid_deltas((1000, 1000, 2000, 3000, 4000))
        assert src.read_batch() is None
        assert src.diagnostics.invalid_delta_count == 1
        assert math.isfinite(src.diagnostics.effective_hz)


# =========================================================================
# 5. S021 Normal STOP_STREAM Upper-Bound Tail Reconciliation
# =========================================================================


def test_s021_reorder_reconcile_stop_upper_bound_cases() -> None:
    # 1. Exact normal short tail (S014 epoch 1: end_slot=10151, last slot 10150)
    rb = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    rb.push(_make_v5_batch(list(range(10146, 10151)), 1_000_000_000, stream_id=2), 1_000_000_000)
    rb.flush_all()
    rec_ok = rb.reconcile_stop_upper_bound(
        stream_id=2, end_slot=10151, now_host_ns=1_010_000_000, source_epoch_id=0
    )
    assert rec_ok.status == "complete"
    assert rec_ok.missing_gap is None
    assert rb.diagnostics.confirmed_missing_slots == 0
    assert rb.next_expected_slot == 10151

    # 2. Tail missing 1 (S014 epoch 0: end_slot=30163, last slot 30161 -> next_expected=30162)
    rb_miss = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    rb_miss.push(
        _make_v5_batch(list(range(30156, 30162)), 2_000_000_000, stream_id=1),
        2_000_000_000,
    )
    rb_miss.flush_all()
    assert rb_miss.next_expected_slot == 30162
    rec_miss = rb_miss.reconcile_stop_upper_bound(
        stream_id=1, end_slot=30163, now_host_ns=2_010_000_000, source_epoch_id=0
    )
    assert rec_miss.status == "tail_missing"
    assert rec_miss.observed_next_expected_slot == 30162
    assert rec_miss.missing_gap is not None
    assert (rec_miss.missing_gap.start_slot, rec_miss.missing_gap.end_slot) == (30162, 30163)
    assert rec_miss.missing_gap.missing_count == 1
    assert rb_miss.diagnostics.confirmed_missing_slots == 1
    assert rb_miss.diagnostics.settled_gap_count == 1
    assert rb_miss.next_expected_slot == 30163

    # 3. Cross-epoch same stream_id=1 (reboot with new source_epoch_id=1):
    #    must NOT compare old epoch's next_expected_slot (30163) against new end_slot (5)!
    rec_cross_empty_miss = rb_miss.reconcile_stop_upper_bound(
        stream_id=1,
        end_slot=5,
        now_host_ns=3_000_000_000,
        source_epoch_id=1,
        start_slot_bound=0,
    )
    assert rec_cross_empty_miss.status == "tail_missing"
    assert rec_cross_empty_miss.missing_gap is not None
    assert (
        rec_cross_empty_miss.missing_gap.start_slot,
        rec_cross_empty_miss.missing_gap.end_slot,
    ) == (0, 5)
    assert rb_miss.diagnostics.confirmed_missing_slots == 6

    # 4. Empty stream with end_slot=0 vs end_slot>0 without known start boundary
    rb_empty = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    rec_zero = rb_empty.reconcile_stop_upper_bound(
        stream_id=1, end_slot=0, now_host_ns=1_000_000_000, source_epoch_id=0, start_slot_bound=0
    )
    assert rec_zero.status == "empty"
    assert rb_empty.diagnostics.confirmed_missing_slots == 0

    rec_unk = rb_empty.reconcile_stop_upper_bound(
        stream_id=1,
        end_slot=10,
        now_host_ns=1_000_000_000,
        source_epoch_id=0,
        start_slot_bound=None,
    )
    assert rec_unk.status == "unknown"
    assert rec_unk.reason == "stop_stream_start_boundary_unknown"
    assert rb_empty.diagnostics.confirmed_missing_slots == 0

    # 5. Contradictory end_slot behind received -> unknown, no fabricated gap
    rb_behind = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    rb_behind.push(_make_v5_batch([0, 1, 2, 3, 4, 5], 1_000_000_000, stream_id=1), 1_000_000_000)
    rb_behind.flush_all()
    rec_behind = rb_behind.reconcile_stop_upper_bound(
        stream_id=1, end_slot=4, now_host_ns=1_010_000_000, source_epoch_id=0
    )
    assert rec_behind.status == "unknown"
    assert rec_behind.reason == "stop_stream_end_slot_behind_received"
    assert rb_behind.diagnostics.confirmed_missing_slots == 0

    # 6. Multi-epoch current_stream_unique_accepted vs cumulative unique_valid_slots_accepted
    rb_multi = EmgReorderBuffer(sample_rate_hz=1000, reorder_window_seconds=0.15)
    rb_multi.push(
        _make_v5_batch([0, 1, 2, 3], 1_000_000_000, stream_id=1, clock_epoch_id=0),
        1_000_000_000,
    )
    rb_multi.push(
        _make_v5_batch([0, 1], 2_000_000_000, stream_id=1, clock_epoch_id=1),
        2_000_000_000,
    )
    snap = rb_multi.diagnostics_snapshot()
    assert snap["unique_valid_slots_accepted"] == 6
    assert snap["current_stream_unique_accepted"] == 2



def test_dequeue_lag_percentiles_reset_without_discarding_queued_data():
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    src = BleakEmgSource(
        device_id="AA:BB:CC:DD:EE:01", sample_rate_hz=1000, transport=transport,
        clock_fn=clock.now_ns, sleep_fn=clock.sleep,
    )
    with src:
        src.start_stream()
        for _ in range(3):
            transport.push_fad3_v5_samples(np.full((6, 16), 33000))
            clock.advance_ms(5)
        src.read_batch(0)
        lag = src.link_snapshot(full_audit=False)["dequeue_lag_ms"]
        assert lag == pytest.approx(dict(count=3, p50=10, p95=14.5, p99=14.9, max=15))
        transport.push_fad3_v5_samples(np.full((6, 16), 33000))
        src.begin_recording_metrics()
        assert src.link_snapshot()["dequeue_lag_ms"]["p50"] is None
        assert src.read_batch(0).sample_count == 6
        assert src.link_snapshot()["dequeue_lag_ms"]["count"] == 1


def test_latency_summary_memory_bounded_and_maximum_retained():
    from emg_client.emg.reorder import LatencyDistribution

    latency = LatencyDistribution()
    latency.observe(500)
    for _ in range(20_000):
        latency.observe(2)
    assert len(latency._values) == 4096
    assert latency.snapshot() == dict(count=20_001, p50=2, p95=2, p99=2, max=500)
