"""Unit tests for pure V5 EMG data contracts, big-endian FAD3 codec, and MockEmgSource."""

from __future__ import annotations

import numpy as np
import pytest

from emg_client.emg import (
    DEFAULT_MOCK_DEVICE_ID,
    RHS2116_LSB_UV,
    BleConstants,
    BleDeviceConfig,
    EmgBatch,
    EmgPacketParser,
    EmgSample,
    MockEmgSource,
    MockWaveformConfig,
    V5Fad3Flags,
    V5Opcode,
    encode_fad3_packet,
    raw_uint16_to_uv,
    uv_to_raw_uint16,
    v5_fad3_packet_len,
)
from emg_client.emg.contracts import encode_v5_dsp_flags, rate_hz_to_v5_code
from emg_client.emg.parser import (
    encode_clock_probe_req,
    encode_get_info_page_req,
    encode_mark_req,
    encode_set_config_req,
    encode_start_stream_req,
    encode_stop_stream_req,
)


def test_ble_constants_and_v5_binary_command_encoders() -> None:
    """Verify pure V5 GATT UUIDs (0xFADE / 0xFAD0..0xFAD3) and binary control encoders."""
    assert BleConstants.PROTO_VER == 0x05
    assert BleConstants.PROTO_MINOR == 0x01
    assert BleConstants.PACKET_HEADER == 0x05
    assert BleConstants.EMG_CHANNEL_COUNT == 16
    assert BleConstants.EMG_RAW_MIDPOINT == 32768
    assert BleConstants.EMG_UV_SCALE == pytest.approx(0.195)
    assert RHS2116_LSB_UV == pytest.approx(0.195)
    assert BleConstants.SERVICE_UUID_PRIMARY == "0000fade-0000-1000-8000-00805f9b34fb"
    assert BleConstants.CHAR_CAPS_READ == "0000fad0-0000-1000-8000-00805f9b34fb"
    assert BleConstants.CHAR_CMD_WRITE == "0000fad1-0000-1000-8000-00805f9b34fb"
    assert BleConstants.CHAR_RESP_NOTIFY == "0000fad2-0000-1000-8000-00805f9b34fb"
    assert BleConstants.CHAR_EMG_NOTIFY == "0000fad3-0000-1000-8000-00805f9b34fb"

    cfg = BleDeviceConfig(sampling_rate=1000)
    assert cfg.tick_unit == "us"
    with pytest.raises(ValueError, match="tick_unit"):
        BleDeviceConfig(sampling_rate=1000, tick_unit="ms")

    set_cfg = encode_set_config_req(
        txn_id=1,
        rate_code=rate_hz_to_v5_code(1000),
        dsp_flags=encode_v5_dsp_flags(enable=True, cutoff=5, reset_once=True),
        max_pkt_n=6,
    )
    assert len(set_cfg) == 10
    assert set_cfg[0] == 0x05 and set_cfg[1] == int(V5Opcode.SET_CONFIG)

    with pytest.raises(ValueError, match="Unsupported V5 sample rate"):
        rate_hz_to_v5_code(750)

    assert len(encode_get_info_page_req(1, 0)) == 5
    assert len(encode_start_stream_req(2, 1)) == 6
    assert len(encode_mark_req(3, 1, 1)) == 8
    assert len(encode_stop_stream_req(4, 1, 1500)) == 8
    assert len(encode_clock_probe_req(5)) == 4


def test_fad3_v5_multi_sample_precision_and_boundaries() -> None:
    """Verify big-endian V5 FAD3 layout (18 + 34*N) and (code - 32768) * 0.195 accuracy."""
    raw_seg0 = [0, 32768, 65535] + [32768 + i * 100 for i in range(1, 14)]
    raw_seg1 = [32768 - i * 50 for i in range(16)]
    tick0 = (1 << 33) + 12_345_000
    tick1 = tick0 + 1000

    packet = encode_fad3_packet(
        stream_id=1,
        packet_seq=0,
        first_slot=0,
        timestamps_us=(tick0, tick1),
        raw_adc=np.array([raw_seg0, raw_seg1], dtype=np.uint16),
    )
    assert len(packet) == v5_fad3_packet_len(2) == 86
    assert packet[0] == 0x05

    parser = EmgPacketParser(
        source_kind="ble",
        device_id="aa-bb-cc-dd-ee-ff",
        sample_rate_hz=1000,
    )
    samples = parser.parse_packet(packet, t_host_mono_ns=500_000_000)
    assert len(samples) == 2
    assert samples[0].device_id == "AA:BB:CC:DD:EE:FF"
    assert samples[0].source_kind == "ble"
    assert samples[0].seq_num == 0
    assert samples[1].seq_num == 1
    assert samples[0].stream_id == 1
    assert samples[0].slot_num == 0
    assert samples[1].slot_num == 1
    assert samples[0].t_host_mono_ns == 500_000_000
    assert samples[0].tick_raw == tick0
    assert samples[0].t_device_s == pytest.approx(tick0 / 1_000_000.0, abs=1e-12)

    expected_uv0 = np.array([(r - 32768) * 0.195 for r in raw_seg0], dtype=np.float64)
    expected_uv1 = np.array([(r - 32768) * 0.195 for r in raw_seg1], dtype=np.float64)
    assert np.max(np.abs(samples[0].channels_uv - expected_uv0)) < 1e-12
    assert np.max(np.abs(samples[1].channels_uv - expected_uv1)) < 1e-12
    assert samples[0].channels_uv[0] == pytest.approx(-32768 * 0.195, abs=1e-9)
    assert samples[0].channels_uv[1] == pytest.approx(0.0, abs=1e-12)
    assert samples[0].channels_uv[2] == pytest.approx(32767 * 0.195, abs=1e-9)

    re_encoded_raw = uv_to_raw_uint16(expected_uv0)
    assert re_encoded_raw.tolist() == raw_seg0
    assert np.allclose(raw_uint16_to_uv(re_encoded_raw), expected_uv0, atol=1e-12)


def test_fad3_v5_parser_anomaly_auditing_and_crash_resilience() -> None:
    """Verify malformed V5 frames (empty, bad version, reserved bit, N=0/15, stream=0, trunc)."""
    parser = EmgPacketParser(
        source_kind="mock",
        device_id="mock:audit-test",
        sample_rate_hz=1000,
    )
    diag = parser.diagnostics

    assert parser.parse_packet(b"") == []
    assert diag.empty_packets == 1
    assert diag.invalid_header_count == 1

    valid = bytearray(
        encode_fad3_packet(
            stream_id=1,
            packet_seq=0,
            first_slot=0,
            timestamps_us=(1000, 2000),
            raw_adc=np.full((2, 16), 32768, dtype=np.uint16),
        )
    )
    bad_ver = bytes([0x02]) + bytes(valid[1:])
    assert parser.parse_packet(bad_ver) == []
    assert diag.invalid_header_count == 2

    bad_rsv = bytes([0x05, 0x82]) + bytes(valid[2:])
    assert parser.parse_packet(bad_rsv) == []
    assert diag.reserved_flag_count == 1

    assert parser.parse_packet(bytes(valid[:-1])) == []
    assert diag.truncated_segment_count == 1

    bad_n0 = bytes([0x05, 0x00]) + bytes(valid[2:])
    assert parser.parse_packet(bad_n0) == []
    assert diag.invalid_count_field_count == 1

    bad_sid = bytes([0x05, 0x02, 0x00, 0x00]) + bytes(valid[4:])
    assert parser.parse_packet(bad_sid) == []
    assert diag.invalid_stream_id_count == 1
    assert diag.malformed_packets == 6


def test_cross_platform_device_id_and_batch_contract() -> None:
    """Verify EmgBatch and MockEmgSource accept Linux/Win MAC, macOS UUID, and mock:<id>."""
    macos_uuid = "12345678-1234-1234-1234-123456789abc"
    win_mac = "aa-bb-cc-11-22-33"

    for raw_id, expected_norm in [
        (DEFAULT_MOCK_DEVICE_ID, DEFAULT_MOCK_DEVICE_ID),
        (macos_uuid, macos_uuid.upper()),
        (win_mac, "AA:BB:CC:11:22:33"),
    ]:
        src = MockEmgSource(device_id=raw_id, sample_rate_hz=2000, realtime_pacing=False)
        assert src.device_id == expected_norm
        assert src.source_kind == "mock"
        with src:
            src.start_stream()
            batch = src.read_batch()
            assert batch is not None
            assert batch.source_kind == "mock"
            assert batch.is_mock is True
            assert batch.device_id == expected_norm
            samples = batch.to_samples()
            rebuilt = EmgBatch.from_samples(samples)
            assert rebuilt.sample_count == batch.sample_count
            assert np.allclose(rebuilt.raw_uv, batch.raw_uv)
            assert np.array_equal(rebuilt.slot_nums, batch.slot_nums)

    with pytest.raises(ValueError, match="Invalid BLE device_id"):
        MockEmgSource(device_id="invalid_device_id_without_prefix")

    with pytest.raises(ValueError, match="Invalid source_kind"):
        EmgSample(
            source_kind="invalid",  # type: ignore[arg-type]
            device_id=DEFAULT_MOCK_DEVICE_ID,
            seq_num=0,
            t_host_mono_ns=1,
            t_device_s=1.0,
            tick_ms=1000,
            channels_uv=np.zeros(16, dtype=np.float64),
        )


@pytest.mark.parametrize("sample_rate_hz", [1000, 2000])
def test_mock_emg_source_deterministic_1000_and_2000hz_conservation(sample_rate_hz: int) -> None:
    """Verify MockEmgSource V5 1000/2000Hz FAD3 round-trip, effective_hz, and conservation."""
    segments_per_packet = 6
    total_packets = 200

    source = MockEmgSource(
        device_id=f"mock:wristband-{sample_rate_hz}hz",
        sample_rate_hz=sample_rate_hz,
        segments_per_packet=segments_per_packet,
        realtime_pacing=False,
        waveform_config=MockWaveformConfig(noise_std_uv=0.0),
    )

    with source:
        source.start_stream()
        collected_samples = 0
        expected_seq = 0

        for _ in range(total_packets):
            batch = source.read_batch()
            assert batch is not None
            assert batch.source_kind == "mock"
            assert batch.sample_count == segments_per_packet
            assert batch.raw_uv.shape == (segments_per_packet, 16)
            assert batch.seq_start == expected_seq
            expected_seq += batch.sample_count
            collected_samples += batch.sample_count

            assert source.last_encoded_packet is not None
            assert len(source.last_encoded_packet) == v5_fad3_packet_len(segments_per_packet)
            assert source.last_encoded_packet[0] == 0x05

        source.stop_stream()
        assert source.is_connected is True
        assert source.is_streaming is False

    diag = source.diagnostics
    metrics = source.quality_metrics
    assert collected_samples == total_packets * segments_per_packet
    assert source.total_encoded_packets == total_packets
    assert source.total_encoded_segments == collected_samples
    assert diag.total_packets == total_packets
    assert diag.valid_packets == total_packets
    assert diag.v5_packets == total_packets
    assert diag.valid_samples == collected_samples
    assert diag.malformed_packets == 0
    assert diag.effective_hz == pytest.approx(float(sample_rate_hz), rel=1e-6)
    assert metrics.is_mock is True
    assert metrics.has_tick_anomalies is False


def test_mock_emg_source_realtime_deficit_accumulator_2000hz() -> None:
    """Verify real-time monotonic deficit accumulator achieves ~2000Hz arrival without drift."""
    source = MockEmgSource(
        device_id=DEFAULT_MOCK_DEVICE_ID,
        sample_rate_hz=2000,
        segments_per_packet=6,
        realtime_pacing=True,
    )
    total_samples = 0
    with source:
        source.start_stream()
        while total_samples < 200:
            batch = source.read_batch(timeout_s=0.05)
            if batch is not None:
                assert batch.source_kind == "mock"
                total_samples += batch.sample_count

    assert total_samples >= 200
    assert source.diagnostics.valid_samples == total_samples
    assert source.diagnostics.effective_hz == pytest.approx(2000.0, rel=0.05)


def test_mock_emg_source_v5_fault_injection_hooks() -> None:
    """Verify V5 stall, bad header, reserved bit, truncation, delta, flags, and slot jump."""
    source = MockEmgSource(
        device_id=DEFAULT_MOCK_DEVICE_ID,
        sample_rate_hz=2000,
        segments_per_packet=4,
        realtime_pacing=False,
    )

    with source:
        source.start_stream()

        b0 = source.read_batch()
        assert b0 is not None and b0.sample_count == 4

        source.inject_stall()
        assert source.read_batch() is None
        source.clear_stall()

        source.inject_invalid_header(header_byte=0xEE, count=1)
        assert source.read_batch() is None
        assert source.diagnostics.invalid_header_count == 1

        source.inject_reserved_flag_bit(count=1)
        assert source.read_batch() is None
        assert source.diagnostics.reserved_flag_count == 1

        source.inject_truncated_packet(truncate_bytes=10, count=1)
        assert source.read_batch() is None
        assert source.diagnostics.truncated_segment_count == 1

        source.inject_invalid_deltas((500, 500, 1000))
        assert source.read_batch() is None
        assert source.diagnostics.invalid_delta_count == 1

        source.inject_timing_anomaly_flag(count=1)
        b_anom = source.read_batch()
        assert b_anom is not None
        assert bool(b_anom.frame_flags[0] & int(V5Fad3Flags.TIMING_ANOMALY))
        assert source.diagnostics.timing_anomaly_packets == 1

        source.inject_sequence_jump(skip_samples=40)
        b_jump = source.read_batch()
        assert b_jump is not None
        assert int(b_jump.slot_nums[0]) - int(b_anom.slot_nums[-1]) == 41
        assert float(b_jump.t_device_s[0] - b_anom.t_device_s[-1]) >= 0.020
