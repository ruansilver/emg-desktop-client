"""Microsecond V5 firmware and reboot clock epochs must not discard recovered EMG samples."""

from __future__ import annotations

import csv
import io
import json
import queue
import struct
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.acceptance.ble import VirtualClock
from emg_client.config.models import AppConfig, ConfigValidationError, EmgConfig
from emg_client.emg.ble_source import BleakEmgSource, SimulatedBleGattTransport
from emg_client.emg.contracts import BleConstants, EmgBatch
from emg_client.emg.parser import EmgPacketParser, encode_fad3_v5_packet
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.reorder import EmgReorderBuffer
from emg_client.processes.p2_emg import P2EmgRuntime, build_emg_source_from_config


def v5_packet(*ticks: int, stream_id: int = 1, packet_seq: int = 0, first_slot: int = 0) -> bytes:
    adc = np.full((len(ticks), 16), 32768, dtype=np.uint16)
    return encode_fad3_v5_packet(
        stream_id=stream_id,
        packet_seq=packet_seq,
        first_slot=first_slot,
        timestamps_us=list(ticks),
        raw_adc=adc,
    )


def test_reconnect_after_device_reboot_accepts_lower_tick_without_resetting_counts():
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", clock_fn=clock.now, sleep_fn=clock.sleep
    )
    source.connect()
    source.start_stream()
    transport.push_fad3_packet(
        v5_packet(
            336_952_000,
            336_953_000,
            stream_id=source.active_stream_id,
            packet_seq=0,
            first_slot=0,
        )
    )
    before = source.read_batch(0)
    assert before is not None
    transport.simulate_unexpected_disconnect()
    source.read_batch(0)
    transport.push_fad3_packet(
        v5_packet(1000, 2000, stream_id=source.active_stream_id, packet_seq=0, first_slot=0)
    )
    after = source.read_batch(0)
    assert after is not None
    assert after.seq_start == before.seq_end
    assert source.diagnostics.valid_samples == 4
    assert source.diagnostics.regression_tick_count == 0
    # Source time is pure wire data; only the reorder output owns epoch mapping.
    engine = EmgReorderBuffer(
        EmgConfig(sample_rate_hz=source.sample_rate_hz, tick_unit="us", reorder_window_seconds=0.0)
    )
    old = engine.push(before, int(before.t_host_mono_ns[-1])).batches
    new = engine.push(after, int(after.t_host_mono_ns[-1])).batches
    assert new[0].t_stream_s[0] > old[-1].t_stream_s[-1]
    assert after.tick_raw.tolist() == [1000, 2000]
    assert after.clock_epoch_id > before.clock_epoch_id
    source.disconnect()


def test_microsecond_conversion_and_missing_samples_use_same_unit():
    parser = EmgPacketParser(sample_rate_hz=2000, tick_unit="us")
    batch = parser.parse_packet_to_batch(
        v5_packet(3_688_085, 3_688_585, 3_689_085, stream_id=1, packet_seq=0, first_slot=0),
        t_host_mono_ns=10_000_000_000,
    )
    assert batch is not None
    np.testing.assert_allclose(batch.t_device_s, [3.688085, 3.688585, 3.689085])
    np.testing.assert_allclose(batch.tick_ms, [3688.085, 3688.585, 3689.085])
    assert batch.tick_raw.tolist() == [3688085, 3688585, 3689085]
    assert batch.tick_unit == "us"
    assert parser.diagnostics.tick_jump_count == 0
    assert parser.diagnostics.estimated_missing_samples == 0
    tail = parser.parse_packet_to_batch(
        v5_packet(3_699_085, stream_id=1, packet_seq=1, first_slot=22),
        t_host_mono_ns=10_010_000_000,
    )
    assert tail is not None
    engine = EmgReorderBuffer(EmgConfig(sample_rate_hz=2000, tick_unit="us"))
    first = engine.push(batch, 10_000_000_000).batches
    engine.push(tail, 10_010_000_000)
    flushed = engine.flush_all()
    all_times = np.concatenate([b.t_device_s for b in [*first, *flushed]])
    gap = all_times[-1] - all_times[-2]
    assert round(gap * 2000) - 1 == 19
    assert gap * 1000 == pytest.approx(10)
    assert engine.diagnostics.confirmed_missing_slots == 19


def test_clock_epoch_preserves_raw_time_and_maps_restart_gap():
    parser = EmgPacketParser(sample_rate_hz=2000, tick_unit="us")
    before = parser.parse_packet_to_batch(
        v5_packet(10_000_000, 10_000_500, stream_id=1, packet_seq=0, first_slot=0),
        t_host_mono_ns=1_000_000_000,
    )
    parser.begin_clock_epoch("restart")
    after = parser.parse_packet_to_batch(
        v5_packet(1000, 1500, stream_id=2, packet_seq=0, first_slot=0),
        t_host_mono_ns=6_000_000_000,
    )
    assert before is not None and after is not None
    np.testing.assert_allclose(after.t_device_s, [0.001, 0.0015])
    np.testing.assert_array_equal(after.t_stream_s, after.t_device_s)
    engine = EmgReorderBuffer(
        EmgConfig(sample_rate_hz=2000, tick_unit="us", reorder_window_seconds=0.0)
    )
    first = engine.push(before, 1_000_000_000).batches[0]
    second = engine.push(after, 6_000_000_000).batches[0]
    assert second.t_stream_s[0] == pytest.approx(first.t_stream_s[-1] + 5)
    assert np.diff(second.t_stream_s)[0] == pytest.approx(0.0005)
    assert parser.diagnostics.clock_epoch_count == 2
    assert parser.diagnostics.valid_samples == 4
    # A duplicate/late slot in zero-delay mode is rejected without regressing parser counts.
    late = parser.parse_packet_to_batch(
        v5_packet(1200, stream_id=2, packet_seq=1, first_slot=0),
        t_host_mono_ns=6_001_000_000,
    )
    assert late is not None
    assert not engine.push(late, 6_001_000_000).batches
    assert engine.diagnostics.duplicate_skipped_count + engine.diagnostics.late_dropped_count == 1
    assert parser.diagnostics.regression_tick_count == 0
    assert parser.diagnostics.valid_samples == 5


def test_stop_start_new_epoch_does_not_require_gatt_disconnect():
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        transport=transport, source_kind="mock", clock_fn=clock.now, sleep_fn=clock.sleep
    )
    source.connect()
    source.start_stream()
    transport.push_fad3_packet(
        v5_packet(100_000, stream_id=source.active_stream_id, packet_seq=0, first_slot=0)
    )
    source.read_batch(0)
    source.stop_stream()
    source.start_stream()
    transport.push_fad3_packet(
        v5_packet(100, stream_id=source.active_stream_id, packet_seq=0, first_slot=0)
    )
    assert source.read_batch(0) is not None
    assert source.diagnostics.clock_epoch_count == 2
    assert transport.connect_call_count == 1
    assert source.notification_accounting()["discarded"] == 0
    source.disconnect()


def test_time_metadata_survives_preprocessing_sample_roundtrip_and_p2_config():
    parser = EmgPacketParser(sample_rate_hz=2000, tick_unit="us")
    batch = parser.parse_packet_to_batch(
        v5_packet(1000, 1500, stream_id=1, packet_seq=0, first_slot=0)
    )
    assert batch is not None
    processed = EmgPipeline().process_batch(batch)
    rebuilt = EmgBatch.from_samples(processed.to_samples())
    assert rebuilt.tick_raw.tolist() == [1000, 1500]
    assert rebuilt.tick_unit == "us"
    np.testing.assert_array_equal(rebuilt.t_stream_s, batch.t_stream_s)
    cfg = AppConfig()
    cfg.emg.source_kind = "ble"
    cfg.emg.tick_unit = "us"
    transport = SimulatedBleGattTransport()
    source = build_emg_source_from_config(cfg.emg, ble_transport=transport)
    assert source.ble_config.tick_unit == "us"
    runtime = P2EmgRuntime(cfg, queue.Queue(), queue.Queue(), source=source)
    changed = AppConfig.from_dict(cfg.to_dict()).emg
    changed.sample_rate_hz = 2000
    runtime._configure_source(changed)
    assert runtime.source.ble_config.tick_unit == "us"
    assert runtime.source.sample_rate_hz == 2000
    invalid = AppConfig.from_dict(cfg.to_dict()).emg
    invalid.tick_unit = "ms"
    with pytest.raises(ConfigValidationError, match="us"):
        invalid.validate()


def test_bundle_preserves_raw_clock_and_monotonic_export_after_restart(tmp_path):
    from emg_client.storage.bundle_writer import SessionBundleWriter

    parser = EmgPacketParser(sample_rate_hz=2000, tick_unit="us")
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="clock", mode="continuous")
    engine = EmgReorderBuffer(
        EmgConfig(sample_rate_hz=2000, tick_unit="us", reorder_window_seconds=0.0)
    )
    for sid, (ticks, host) in enumerate(
        [((10_000_000, 10_000_500), 1_000_000_000), ((1000, 1500), 6_000_000_000)],
        start=1,
    ):
        decoded = parser.parse_packet_to_batch(
            v5_packet(*ticks, stream_id=sid, packet_seq=0, first_slot=0),
            t_host_mono_ns=host,
        )
        assert decoded is not None
        for ordered in engine.push(decoded, host).batches:
            writer.write_emg_batch(ordered)
        parser.begin_clock_epoch("reconnect")
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        raw = list(csv.DictReader(io.StringIO(bundle.read("emg_timing.csv").decode())))
        assert [int(row["device_us"]) for row in raw] == [10000000, 10000500, 1000, 1500]
        assert [int(row["clock_epoch"]) for row in raw] == [0, 0, 1, 1]
        times = np.loadtxt(io.BytesIO(bundle.read("emg.csv")), delimiter=",", skiprows=1)[:, 0]
        assert np.all(np.diff(times) > 0)
        assert times[2] - times[1] == pytest.approx(5)
        np.testing.assert_allclose(times, [float(row["stream_seconds"]) for row in raw])
        manifest = json.loads(bundle.read("manifest.json"))
        assert any(item["path"] == "emg_timing.csv" for item in manifest["files"])


def test_full_acceptance_recovers_from_resetting_mock_device_and_records_wire_bytes(
    tmp_path,
    monkeypatch,
):
    from emg_client.acceptance import cli
    from emg_client.acceptance.ble import LinkAcceptance
    from emg_client.emg.mock_source import MockEmgSource

    def factory(options, evidence):
        runner = LinkAcceptance(options, evidence)
        original = runner.transport.simulate_unexpected_disconnect

        def reboot():
            runner.mock_packets = MockEmgSource(
                sample_rate_hz=2000, tick_unit="us", start_tick_ms=1
            )
            original()

        runner.transport.simulate_unexpected_disconnect = reboot
        return runner

    monkeypatch.setattr(cli, "LinkAcceptance", factory)
    result = cli.main(
        [
            "--mode",
            "mock",
            "--suite",
            "link",
            "--tick-unit",
            "us",
            "--duration-seconds",
            "6",
            "--restart-seconds",
            "0.1",
            "--stop-seconds",
            "0.1",
            "--recovery-seconds",
            "10",
            "--output-root",
            str(tmp_path),
        ]
    )
    (path,) = tmp_path.glob("*/report.json")
    report = json.loads(path.read_text())
    assert result == 0
    phase = next(p for p in report["phases"] if p["name"] == "controlled_disconnect")
    assert phase["disconnect_observed"] and phase["reconnect_observed"]
    assert phase["post_reconnect_samples"] > 0
    assert report["link_final"]["stream"]["regression_tick_count"] == 0
    assert report["link_final"]["stream"]["estimated_missing_samples"] == 0
    with (path.parent / "fad3-packets.bin").open("rb") as stream:
        assert stream.read(8) == b"EMGFAD3\x01"
        count = 0
        while header := stream.read(12):
            received_ns, size = struct.unpack("<QI", header)
            payload = stream.read(size)
            assert received_ns > 0 and payload[0] == BleConstants.PROTO_VER and len(payload) == size
            count += 1
    assert count == report["link_final"]["notifications"]["dequeued"]


def test_recovery_error_distinguishes_link_from_data_loss(tmp_path):
    from emg_client.acceptance.ble import LinkAcceptance, LinkOptions
    from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun

    evidence = EvidenceRun(tmp_path, "mock", {})
    runner = LinkAcceptance(
        LinkOptions(
            duration_seconds=0.1, restart_seconds=0.1, stop_seconds=0.1, recovery_seconds=5
        ),
        evidence,
    )

    def corrupt_after_reconnect(phase, subject):
        if phase == "controlled_disconnect":
            subject.mock_packets.build_next_fad3_packet = lambda count: b"\xff"

    runner.phase_hook = corrupt_after_reconnect
    with pytest.raises(AcceptanceFailure) as caught:
        runner.run()
    assert caught.value.outcome == "reconnected_without_valid_samples"
    phase = evidence.report["phases"][-1]
    assert phase["disconnect_observed"] and phase["reconnect_observed"]
    assert phase["post_reconnect_notifications"] > 0 and phase["post_reconnect_samples"] == 0
