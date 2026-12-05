"""Unit tests for S003: EMG data contracts, big-endian FAD3 codec, and 1000/2000Hz MockEmgSource."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from emg_client.emg import (
    DEFAULT_MOCK_DEVICE_ID,
    BleConstants,
    BleDeviceConfig,
    BleGattCommandBuilder,
    EmgBatch,
    EmgPacketParser,
    EmgSample,
    Fad3Segment,
    MockEmgSource,
    MockWaveformConfig,
    encode_fad3_packet,
    raw_uint16_to_uv,
    uv_to_raw_uint16,
)


def test_ble_constants_and_command_builder_exact_android_match() -> None:
    """Verify GATT UUIDs and cmd=8/3/4/5/7 UTF-8 JSON match Android BleConstants.kt."""
    assert BleConstants.PACKET_HEADER == 0x02
    assert BleConstants.EMG_CHANNEL_COUNT == 16
    assert BleConstants.EMG_RAW_MIDPOINT == 32768
    assert BleConstants.EMG_UV_SCALE == pytest.approx(0.195)
    assert BleConstants.SERVICE_UUID_PRIMARY == "0000fade-0000-1000-8000-00805f9b34fb"
    assert BleConstants.SERVICE_UUID_ALTERNATE == "0000fadd-0000-1000-8000-00805f9b34fb"
    assert BleConstants.CHAR_CMD_WRITE == "0000fad1-0000-1000-8000-00805f9b34fb"
    assert BleConstants.CHAR_RESP_NOTIFY == "0000fad2-0000-1000-8000-00805f9b34fb"
    assert BleConstants.CHAR_EMG_NOTIFY == "0000fad3-0000-1000-8000-00805f9b34fb"
    assert BleConstants.SERVICE_UUID_BATTERY == "0000180f-0000-1000-8000-00805f9b34fb"
    assert BleConstants.CHAR_BATTERY_LEVEL == "00002a19-0000-1000-8000-00805f9b34fb"

    cmd8_1000 = BleConstants.build_config_command(sampling_rate=1000)
    assert cmd8_1000 == b'{"cmd":8,"req":100,"sr":1000,"u":true,"m":true,"d":false}'

    cmd8_2000 = BleGattCommandBuilder.build_config_command_from_config(
        BleDeviceConfig(sampling_rate=2000, config_u=True, config_m=False, config_d=True)
    )
    assert cmd8_2000 == b'{"cmd":8,"req":100,"sr":2000,"u":true,"m":false,"d":true}'

    with pytest.raises(ValueError, match="between 50 and 4000"):
        BleConstants.build_config_command(sampling_rate=49)
    with pytest.raises(ValueError, match="between 50 and 4000"):
        BleConstants.build_config_command(sampling_rate=4001)

    cmd3 = BleConstants.build_start_command()
    assert cmd3 == b'{"cmd":3,"req":201}'

    cmd4 = BleConstants.build_time_sync_command("wristband-secret", 1732262400123)
    assert cmd4 == b'{"cmd":4,"secret":"wristband-secret","ts":1732262400123}'
    assert json.loads(cmd4.decode("utf-8"))["cmd"] == 4

    cmd5 = BleConstants.build_stop_command()
    assert cmd5 == b'{"cmd":5,"req":202}'

    cmd7 = BleConstants.build_load_config_command()
    assert cmd7 == b'{"cmd":7,"req":300}'


def test_fad3_single_and_multi_segment_precision_and_boundaries() -> None:
    """Verify big-endian FAD3 layout (1 + N*42 bytes) and (raw - 32768) * 0.195 accuracy < 1e-6."""
    raw_seg0 = [0, 32768, 65535] + [32768 + i * 100 for i in range(1, 14)]
    raw_seg1 = [32768 - i * 50 for i in range(16)]
    tick0 = (1 << 33) + 12345  # Exercise >32-bit high/low word combination
    tick1 = tick0 + 1

    packet = encode_fad3_packet(
        [
            Fad3Segment(tick_ms=tick0, raw_channels=raw_seg0),
            (tick1, raw_seg1),
        ]
    )
    assert len(packet) == 1 + 2 * 42
    assert packet[0] == 0x02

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
    assert samples[0].t_host_mono_ns == 500_000_000
    assert samples[0].tick_ms == tick0
    assert samples[0].t_device_s == pytest.approx(tick0 / 1000.0, abs=1e-12)

    expected_uv0 = np.array([(r - 32768) * 0.195 for r in raw_seg0], dtype=np.float64)
    expected_uv1 = np.array([(r - 32768) * 0.195 for r in raw_seg1], dtype=np.float64)

    assert np.max(np.abs(samples[0].channels_uv - expected_uv0)) < 1e-12
    assert np.max(np.abs(samples[1].channels_uv - expected_uv1)) < 1e-12
    assert samples[0].channels_uv[0] == pytest.approx(-32768 * 0.195, abs=1e-9)
    assert samples[0].channels_uv[1] == pytest.approx(0.0, abs=1e-12)
    assert samples[0].channels_uv[2] == pytest.approx(32767 * 0.195, abs=1e-9)

    # Verify round-trip quantization helper
    re_encoded_raw = uv_to_raw_uint16(expected_uv0)
    assert re_encoded_raw.tolist() == raw_seg0
    assert np.allclose(raw_uint16_to_uv(re_encoded_raw), expected_uv0, atol=1e-12)


def test_fad3_parser_anomaly_auditing_and_crash_resilience() -> None:
    """Verify malformed frames (empty, bad header, truncated, channel mismatch, A-02 ticks)."""
    parser = EmgPacketParser(
        source_kind="mock",
        device_id="mock:audit-test",
        sample_rate_hz=1000,
    )
    diag = parser.diagnostics

    # 1. Empty packet
    assert parser.parse_packet(b"") == []
    assert diag.empty_packets == 1
    assert diag.invalid_header_count == 1

    # 2. Invalid header byte
    bad_hdr = encode_fad3_packet([(1000, [32768] * 16)], header=0x03)
    assert parser.parse_packet(bad_hdr) == []
    assert diag.invalid_header_count == 2

    # 3. Header-only and partial 10-byte segment header
    assert parser.parse_packet(b"\x02") == []
    assert parser.parse_packet(b"\x02\x00\x00\x00\x01") == []
    assert diag.truncated_segment_count == 2

    # 4. Valid first segment + truncated second segment -> preserves first segment
    two_seg = encode_fad3_packet(
        [
            (1000, [32768] * 16),
            (1001, [32768] * 16),
        ],
        truncate_bytes=10,
    )
    partial_samples = parser.parse_packet(two_seg, t_host_mono_ns=1_000_000_000)
    assert len(partial_samples) == 1
    assert partial_samples[0].tick_ms == 1000
    assert diag.valid_samples == 1
    assert diag.truncated_segment_count == 3

    # 5. Channel count mismatch: 0, 8 (!=16), and 65 (>64)
    ch0_pkt = bytes([0x02]) + struct.pack(">QH", 1002, 0)
    ch8_pkt = encode_fad3_packet([(1002, 8, [32768] * 8)])
    ch65_pkt = bytes([0x02]) + struct.pack(">QH", 1002, 65) + b"\x00" * 130
    assert parser.parse_packet(ch0_pkt) == []
    assert parser.parse_packet(ch8_pkt) == []
    assert parser.parse_packet(ch65_pkt) == []
    assert diag.channel_mismatch_count == 3

    # Zero is invalid; negative encoder input is a legal uint64 bit pattern.
    # Temporal regressions and gaps are now evaluated after the wire decoder.
    mixed_ticks_pkt = encode_fad3_packet([
        (0, [32768] * 16), (-15, [32768] * 16),
        (950, [32768] * 16), (1005, [32868] * 16),
    ])
    batch = parser.parse_packet_to_batch(mixed_ticks_pkt, t_host_mono_ns=1_005_000_000)
    assert batch is not None
    assert batch.tick_raw.tolist() == [2**64 - 15, 950, 1005]
    assert diag.non_positive_tick_count == 1
    assert diag.regression_tick_count == 0
    assert diag.valid_samples == 4
    assert diag.max_gap_ms == 0
    assert diag.tick_jump_count == 0
    assert diag.estimated_missing_samples == 0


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
    """Verify MockEmgSource 1000/2000Hz FAD3 round-trip, effective_hz, and sample conservation."""
    segments_per_packet = 10
    total_packets = 200  # 2000 samples (2.0s @ 1000Hz, 1.0s @ 2000Hz)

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
            assert len(source.last_encoded_packet) == 1 + segments_per_packet * 42
            assert source.last_encoded_packet[0] == 0x02

        # Stop stream must preserve connection (cmd=5 semantics)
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
    assert diag.valid_samples == collected_samples
    assert diag.malformed_packets == 0
    assert diag.non_positive_tick_count == 0
    assert diag.regression_tick_count == 0
    assert diag.effective_hz == pytest.approx(float(sample_rate_hz), rel=1e-6)
    assert metrics.is_mock is True
    assert metrics.has_tick_anomalies is False
    assert metrics.effective_hz == pytest.approx(float(sample_rate_hz), rel=1e-6)


def test_mock_emg_source_realtime_deficit_accumulator_2000hz() -> None:
    """Verify real-time monotonic deficit accumulator achieves ~2000Hz arrival without drift."""
    source = MockEmgSource(
        device_id=DEFAULT_MOCK_DEVICE_ID,
        sample_rate_hz=2000,
        segments_per_packet=10,
        realtime_pacing=True,
    )
    total_samples = 0
    with source:
        source.start_stream()
        while total_samples < 200:  # ~100ms at 2000Hz
            batch = source.read_batch(timeout_s=0.05)
            if batch is not None:
                assert batch.source_kind == "mock"
                total_samples += batch.sample_count

    assert total_samples >= 200
    assert source.diagnostics.valid_samples == total_samples
    assert source.diagnostics.effective_hz == pytest.approx(2000.0, rel=0.02)


def test_mock_emg_source_fault_injection_hooks() -> None:
    """Verify stall, bad header, truncation, channel mismatch, A-02 tick, and jump injection."""
    source = MockEmgSource(
        device_id=DEFAULT_MOCK_DEVICE_ID,
        sample_rate_hz=2000,
        segments_per_packet=4,
        realtime_pacing=False,
    )

    with source:
        source.start_stream()

        # Baseline valid batch
        b0 = source.read_batch()
        assert b0 is not None
        assert b0.sample_count == 4

        # 1. Stall injection
        source.inject_stall()
        assert source.read_batch() is None
        source.clear_stall()

        # 2. Invalid header injection
        source.inject_invalid_header(header_byte=0xEE, count=1)
        assert source.read_batch() is None
        assert source.diagnostics.invalid_header_count == 1

        # 3. Truncated packet injection (strip 10 bytes -> 3 valid segments + 1 truncated)
        source.inject_truncated_packet(truncate_bytes=10, count=1)
        b_trunc = source.read_batch()
        assert b_trunc is not None
        assert b_trunc.sample_count == 3
        assert source.diagnostics.truncated_segment_count == 1

        # 4. Channel mismatch injection
        source.inject_channel_mismatch(channel_count=12, count=1)
        assert source.read_batch() is None
        assert source.diagnostics.channel_mismatch_count == 1

        # 5. Non-positive tick injection (2 bad segments out of 4)
        source.inject_non_positive_tick(tick_ms=0, count=1)
        source.inject_non_positive_tick(tick_ms=-5, count=1)
        b_nonpos = source.read_batch()
        assert b_nonpos is not None
        assert b_nonpos.sample_count == 2
        assert source.diagnostics.non_positive_tick_count == 2

        # 6. Tick regression injection (1 regressed segment out of 4)
        source.inject_tick_regression(backstep_ms=100, count=1)
        b_reg = source.read_batch()
        assert b_reg is not None
        assert b_reg.sample_count == 4
        assert b_reg.tick_raw[0] < b_nonpos.tick_raw[-1]
        assert source.diagnostics.regression_tick_count == 0

        # 7. Sequence jump injection (skip 40 samples @ 2000Hz -> +20ms gap)
        source.inject_sequence_jump(skip_samples=40)
        b_jump = source.read_batch()
        assert b_jump is not None
        assert b_jump.sample_count == 4
        # The wire source preserves the jump; recovered-stream auditing belongs to P2.
        assert float(b_jump.t_device_s[0] - b_reg.t_device_s[-1]) >= .020
        assert source.diagnostics.max_gap_ms == 0
        assert source.diagnostics.tick_jump_count == 0
        assert source.diagnostics.estimated_missing_samples == 0
        assert source.quality_metrics.has_tick_anomalies is True
