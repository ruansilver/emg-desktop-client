"""S026: production P2/P4, protocol audits and offline replay; no real devices."""
from __future__ import annotations

import csv
import io
import json
import queue
import struct
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.acceptance.evidence import inspect_bundle
from emg_client.acceptance.fad3_replay import replay_fad3_capture
from emg_client.contracts.ipc import ControlCommandType as Cmd
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.emg.contracts import BleConstants as C
from emg_client.emg.mock_source import DEFAULT_MOCK_DEVICE_ID, MockEmgSource
from emg_client.emg.parser import Fad3Segment, encode_fad3_packet
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.processes.workers import worker_entrypoint
from emg_client.storage.bundle_writer import SessionBundleWriter
from tests.test_v112_emg_live_preview import _make_ble_runtime, _send_p2
from tests.test_v113_reorder_pipeline_integration import config, packets, send

PROTOCOLS = (C.WIRE_PROTOCOL_V2, C.WIRE_PROTOCOL_V3, C.WIRE_PROTOCOL_V4)


def wire(version, tick=1_000_000, seq=0, rate=500):
    if version == 2:
        return encode_fad3_packet([
            Fad3Segment.from_uv((tick + i * 1_000_000 // rate) // 1000, np.zeros(16))
            for i in range(7)])
    source = MockEmgSource(sample_rate_hz=rate, wire_protocol=PROTOCOLS[version - 2],
                           start_tick_us=tick, start_tick_ms=max(1, tick // 1000),
                           start_packet_seq=seq, segments_per_packet=7)
    return source.build_next_fad3_packet()


@contextmanager
def ble_runtime(tmp_path, *, rate=500, window=1.):
    runtime, source, transport, clock, owner, reader, _, _ = _make_ble_runtime(
        tmp_path, sample_rate_hz=rate, target_rate_hz=rate)
    cfg = replace(runtime.config.emg, reorder_window_seconds=window,
                  enable_bandpass=False, warmup_seconds=0)
    try:
        _send_p2(runtime, Cmd.CONFIGURE_DEVICE,
                 {"connect": True, "preview": True, "emg_config": asdict(cfg)})
        yield runtime, source, transport, clock, reader, cfg
    finally:
        _send_p2(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def save(runtime, terminal, root, cfg, name="capture"):
    writer = SessionBundleWriter(data_root_dir=root, session_id=name, emg_config=cfg)
    for packet in packets(runtime):
        writer.write_emg_batch(packet)
    return finish(writer, terminal, cfg)


def finish(writer, terminal, cfg):
    result = writer.finalize(emg_quality_metrics=terminal["quality_metrics"],
                             reorder_quality=terminal["reorder_quality"],
                             resampling_quality=terminal["resampling_quality"],
                             filter_epochs=terminal["filter_epochs"])
    path = Path(result.zip_path)
    inspected = inspect_bundle(path, expected_emg=cfg)
    assert all(inspected["checks"].values()), inspected["check_errors"]
    return path, inspected


@pytest.mark.parametrize("version", [2, 3, 4])
@pytest.mark.parametrize("rate", [500, 2000])
@pytest.mark.parametrize("window", [0., 1.])
def test_default_ms_preview_cutover_packet_backlog_and_stop(tmp_path, version, rate, window):
    with ble_runtime(tmp_path, rate=rate, window=window) as (runtime, source, radio, clock, _, cfg):
        for i in range(3):
            radio.push_fad3_packet(wire(version, 1_000_000 + i * 7_000_000 // rate, i, rate))
            clock.sleep(7 / rate)
        runtime.acquire_and_process_once(0)
        assert runtime._emg_data_queue.empty()
        assert runtime.config.emg.tick_unit == source.configured_tick_unit == "ms"
        commands_before = len(radio.written_commands)
        started = _send_p2(runtime, Cmd.START_SESSION,
                           {"config": runtime.config.to_dict()})[-1].payload
        assert started["seamless_from_preview"]
        assert len(radio.written_commands) == commands_before
        for i in range(3, 10):
            radio.push_fad3_packet(wire(version, 1_000_000 + i * 7_000_000 // rate, i, rate))
            clock.sleep(7 / rate)
        # The source coalesces several notification timestamps into a single batch.
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        # Legacy coarse-ms cutovers conservatively discard the shared boundary
        # tick: it cannot distinguish a fresh 0.5 ms row from a preview retransmit.
        coarse_boundary = int(version == 2 and rate > 1000)
        assert final["sample_accounting"]["enqueued"] == 49 - coarse_boundary
        assert final["reorder_quality"]["pre_session_filtered_count"] == coarse_boundary
        assert final["reorder_quality"]["pending_samples"] == 0
        assert final["wire_protocol"] == PROTOCOLS[version - 2]
        assert final["effective_tick_unit"] == ("ms" if version == 2 else "us")
        expected_mode = ("bypassed_coarse_ms_high_rate" if version == 2 and rate > 1000 else
                         "active" if window else "zero_delay_dedup")
        assert final["reorder_quality"]["reorder_mode"] == expected_mode
        assert final["packet_seq_quality"]["confirmed_missing_packets"] == (
            0 if version == 3 else None)
        if version == 3:
            assert final["packet_seq_quality"]["first_packet_seq"] == 3
            assert final["packet_seq_quality"]["last_packet_seq"] == 9
        path, _ = save(runtime, final, tmp_path, cfg)
        with ZipFile(path) as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
            quality = json.loads(bundle.read("quality.json"))
            assert manifest["wire_protocol"] == quality["wire_protocol"] == final["wire_protocol"]
            assert quality["packet_seq_quality"] == final["packet_seq_quality"]
            assert quality["cross_stream_alignment"]["anchor_regressions"] == 0
        assert runtime.preview_active and runtime.config.emg.tick_unit == "ms"


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("recover", [False, True])
def test_single_packet_loss_and_window_recovery(tmp_path, version, recover):
    with ble_runtime(tmp_path) as (runtime, _, radio, clock, _, cfg):
        _send_p2(runtime, Cmd.START_SESSION)
        for i in (0, 2, 1) if recover else (0, 2):
            radio.push_fad3_packet(wire(version, 1_000_000 + i * 14000, 100 + i))
            clock.sleep(.014)
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert final["quality_metrics"]["estimated_missing_samples"] == (0 if recover else 7)
        seq = final["packet_seq_quality"]
        assert seq["confirmed_missing_packets"] == (
            int(not recover) if version == 3 else None)
        assert seq["recovered_out_of_order_packets"] == int(recover and version == 3)
        save(runtime, final, tmp_path, cfg)


@pytest.mark.parametrize("version", [3, 4])
def test_invalid_frames_do_not_unlock_or_displace_valid_notifications(tmp_path, version):
    with ble_runtime(tmp_path) as (runtime, _, radio, clock, _, cfg):
        _send_p2(runtime, Cmd.START_SESSION)
        good = wire(version)
        delta_offset = 13 if version == 3 else 4
        bad_delta = bytearray(good)
        bad_delta[delta_offset:delta_offset + 2] = b"\x00\x00"
        for packet in (good, good[:-1], b"\xff", bytes(bad_delta), wire(2),
                       wire(version, 1_014_000, 1)):
            radio.push_fad3_packet(packet)
            clock.sleep(.001)
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert final["sample_accounting"]["enqueued"] == 14
        assert final["quality_metrics"]["malformed_packets"] == 4
        assert final["quality_metrics"]["protocol_mismatch_count"] == 1
        save(runtime, final, tmp_path, cfg)


@pytest.mark.parametrize("boundary", ["silence", "reconnect"])
def test_wrap24_epoch_break_and_capture_floor_survive_preview(tmp_path, boundary):
    with ble_runtime(tmp_path, window=0.) as (runtime, source, radio, clock, _, cfg):
        radio.push_fad3_packet(wire(4, 16_770_000))
        runtime.acquire_and_process_once(0)
        if boundary == "silence":
            clock.sleep(8.0)
        else:
            radio.simulate_unexpected_disconnect()
            runtime.acquire_and_process_once(0)
            assert source.is_streaming
        radio.push_fad3_packet(wire(4, 3_000_000))
        runtime.acquire_and_process_once(0)
        assert runtime._reorder.clock_epoch_id == 1
        if boundary == "silence":
            assert runtime._reorder.source_epoch_id == 0
        floor = runtime._reorder.max_seen_tick
        _send_p2(runtime, Cmd.START_SESSION)
        # A retransmission of the last preview packet must not enter the ZIP.
        clock.sleep(.014)
        radio.push_fad3_packet(wire(4, 3_000_000))
        radio.push_fad3_packet(wire(4, 3_014_000))
        runtime.acquire_and_process_once(0)
        clock.sleep(8.0)
        radio.push_fad3_packet(wire(4, 11_028_000))
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert final["reorder_quality"]["pre_session_filtered_count"] == 7
        assert final["reorder_quality"]["wrap24_silence_epoch_breaks"] == 1
        assert final["sample_accounting"]["enqueued"] == 14
        assert int(packets(runtime)[0].raw_batch.tick_raw[0]) > floor
        path, _ = save(runtime, final, tmp_path, cfg)
        with ZipFile(path) as bundle:
            assert "epoch_break" in bundle.read("emg_quality_intervals.csv").decode()


@pytest.mark.parametrize("first,last", [(3, 2), (4, 2), (2, 3), (2, 4)])
def test_reconnect_restores_protocol_unit_without_losing_session_audit(tmp_path, first, last):
    with ble_runtime(tmp_path, rate=2000) as (runtime, source, radio, clock, _, cfg):
        _send_p2(runtime, Cmd.START_SESSION)
        for i in range(2):
            radio.push_fad3_packet(wire(first, 1_000_000 + i * 3500, i, 2000))
            clock.sleep(.0035)
        runtime.acquire_and_process_once(0)
        radio.simulate_unexpected_disconnect()
        runtime.acquire_and_process_once(0)
        assert source.is_streaming
        clock.sleep(.1)
        for i in range(2):
            radio.push_fad3_packet(wire(last, 1_000_000 + i * 3500, i, 2000))
            clock.sleep(.0035)
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert final["effective_tick_unit"] == ("ms" if last == 2 else "us")
        assert final["reorder_quality"]["reorder_mode"] == (
            "bypassed_coarse_ms_high_rate" if last == 2 else "active")
        assert final["sample_accounting"]["enqueued"] == 28
        assert len(final["reorder_quality"]["clock_epochs"]) == 2
        assert final["packet_seq_quality"]["confirmed_missing_packets"] == (
            0 if last == 3 else None)
        save(runtime, final, tmp_path, cfg)


def test_cutover_preserves_protocol_lock_and_reconnect_identity_before_first_row(tmp_path):
    with ble_runtime(tmp_path) as (runtime, source, radio, clock, _, cfg):
        radio.push_fad3_packet(wire(4, 15_000_000))
        runtime.acquire_and_process_once(0)
        _send_p2(runtime, Cmd.START_SESSION)
        radio.push_fad3_packet(wire(3, 15_014_000))
        runtime.acquire_and_process_once(0)
        assert source.diagnostics.protocol_mismatch_count == 1
        radio.simulate_unexpected_disconnect()
        runtime.acquire_and_process_once(0)
        assert source.clock_epoch_id == 1
        radio.push_fad3_packet(wire(4, 1000))
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert final["sample_accounting"]["enqueued"] == 7
        assert final["reorder_quality"]["pre_session_filtered_count"] == 0
        save(runtime, final, tmp_path, cfg)


def test_stop_after_reconnect_without_new_packet_uses_captured_protocol(tmp_path):
    with ble_runtime(tmp_path, rate=2000) as (runtime, _, radio, _, _, cfg):
        _send_p2(runtime, Cmd.START_SESSION)
        radio.push_fad3_packet(wire(4, rate=2000))
        runtime.acquire_and_process_once(0)
        radio.simulate_unexpected_disconnect()
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert final["quality_metrics"]["tick_unit"] == "us"
        save(runtime, final, tmp_path, cfg)


@pytest.mark.parametrize("version,required", [(3, 252), (4, 243)])
def test_mtu_is_observational_and_resets_on_reconnect(tmp_path, version, required):
    with ble_runtime(tmp_path) as (runtime, source, radio, _, _, _):
        assert source.link_snapshot()["required_att_mtu"] is None
        radio.push_fad3_packet(wire(version))
        runtime.acquire_and_process_once(0)
        link = source.link_snapshot()
        assert link["required_att_mtu"] == required
        assert link["mtu_sufficient"] == (link["negotiated_mtu"] >= required)
        assert runtime.build_telemetry_payload()["wire_protocol"] == PROTOCOLS[version - 2]
        radio.simulate_unexpected_disconnect()
        runtime.acquire_and_process_once(0)
        assert source.link_snapshot()["required_att_mtu"] is None


def test_incomplete_packet_tracking_stays_null_in_zip(tmp_path):
    with ble_runtime(tmp_path) as (runtime, _, radio, clock, _, cfg):
        _send_p2(runtime, Cmd.START_SESSION)
        runtime._reorder.history_capacity = 2
        for seq in range(5):
            radio.push_fad3_packet(wire(3, seq=seq))  # Distinct sequence, duplicate sample ticks.
            clock.sleep(.001)
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert final["packet_seq_quality"]["tracking_complete"] is False
        assert final["packet_seq_quality"]["confirmed_missing_packets"] is None
        path, _ = save(runtime, final, tmp_path, cfg)
        with ZipFile(path) as bundle:
            audit = json.loads(bundle.read("quality.json"))["packet_seq_quality"]
            assert audit == final["packet_seq_quality"]


@pytest.mark.parametrize("corrupt", ["protocol", "unit", "packet_loss", "tick"])
def test_inspector_rejects_inconsistent_protocol_audit_and_wrapped_ticks(tmp_path, corrupt):
    with ble_runtime(tmp_path) as (runtime, _, radio, _, _, cfg):
        _send_p2(runtime, Cmd.START_SESSION)
        radio.push_fad3_packet(wire(4, 16_770_000))
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        path, _ = save(runtime, final, tmp_path, cfg)
    with ZipFile(path) as source, ZipFile(tmp_path / "damaged.zip", "w") as target:
        q = json.loads(source.read("quality.json"))
        if corrupt == "protocol":
            q["wire_protocol"] = C.WIRE_PROTOCOL_V3
        elif corrupt == "unit":
            q["effective_tick_unit"] = "ms"
        elif corrupt == "packet_loss":
            q["packet_seq_quality"]["confirmed_missing_packets"] = 0
            q["reorder_quality"]["packet_seq_quality"]["confirmed_missing_packets"] = 0
        for name in source.namelist():
            data = source.read(name)
            if name == "quality.json":
                data = json.dumps(q).encode()
            elif name == "emg_timing.csv" and corrupt == "tick":
                rows = list(csv.reader(io.StringIO(data.decode())))
                rows[-1][3] = str(int(rows[-1][3]) % (1 << 24))
                output = io.StringIO()
                csv.writer(output).writerows(rows)
                data = output.getvalue().encode()
            target.writestr(name, data)
    result = inspect_bundle(tmp_path / "damaged.zip", expected_emg=cfg)
    stage = "raw_timing_aligned" if corrupt == "tick" else "reorder_audit_valid"
    assert result["checks"][stage] is False


def test_legacy_zip_without_protocol_metadata_keeps_original_review_semantics(tmp_path):
    with ble_runtime(tmp_path) as (runtime, _, radio, _, _, cfg):
        _send_p2(runtime, Cmd.START_SESSION)
        radio.push_fad3_packet(wire(2))
        runtime.acquire_and_process_once(0)
        final = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        path, _ = save(runtime, final, tmp_path, cfg)
    legacy = tmp_path / "legacy.zip"
    with ZipFile(path) as source, ZipFile(legacy, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name in ("manifest.json", "quality.json"):
                document = json.loads(data)
                for key in ("wire_protocol", "effective_tick_unit", "packet_seq_quality",
                            "reorder_mode", "reorder_window_seconds", "reorder_quality"):
                    document.pop(key, None)
                if name == "manifest.json":
                    # A historical package has its own member hashes; omit the
                    # new fixture's hashes after editing its sidecar metadata.
                    for member in document["files"]:
                        member.pop("sha256", None)
                        member.pop("size_bytes", None)
                data = json.dumps(document).encode()
            target.writestr(name, data)
    inspected = inspect_bundle(legacy, expected_emg=cfg)
    assert all(inspected["checks"].values()), inspected["check_errors"]


@pytest.mark.parametrize("version", [2, 3, 4])
def test_binary_capture_replay_preserves_protocol_and_rows(tmp_path, version):
    path = tmp_path / "fad3-packets.bin"
    with path.open("wb") as stream:
        stream.write(b"EMGFAD3\x01")
        for i in range(10):
            packet = wire(version, 16_770_000 + i * 14000, i)
            stream.write(struct.pack("<QI", 1_000_000_000 + i * 14_000_000, len(packet)))
            stream.write(packet)
    result = replay_fad3_capture(path, config(rate=500, unit="ms").emg)
    assert result["rows"] == 70
    assert result["wire_protocol"] == PROTOCOLS[version - 2]
    assert result["reorder_quality"]["wrap24_rollover_count"] == int(version == 4)
    assert result["reorder_quality"]["confirmed_missing_packets"] == (0 if version == 3 else None)


@pytest.mark.parametrize("version", [3, 4])
def test_acceptance_cli_mock_protocol_and_recorded_replay(tmp_path, monkeypatch, version):
    from tests.test_s018_ble_acceptance import run_link

    code, report, directory = run_link(tmp_path, monkeypatch, extra=(
        "--sample-rate", "500", "--mock-wire-protocol", f"0x0{version}"))
    assert code == 0
    assert report["link_final"]["reorder_quality"]["wire_protocol"] == PROTOCOLS[version - 2]
    capture = report["raw_fad3_capture"]
    starts = tuple(item["packet_index"] for item in capture["source_epoch_starts"]
                   if item["packet_index"])
    assert starts
    result = replay_fad3_capture(directory / "fad3-packets.bin", config(rate=500, unit="ms").emg,
                                 epoch_start_packets=starts)
    assert result["packets"] == capture["packet_count"]
    assert result["rows"] == capture["packet_count"] * 7
    assert result["reorder_quality"]["late_dropped_count"] == 0
    assert result["parser_quality"]["malformed_packets"] == 0


@pytest.mark.parametrize("data", [b"bad", b"EMGFAD3\x01\x00",
                                 b"EMGFAD3\x01" + struct.pack("<QI", 1, 1000000),
                                 b"EMGFAD3\x01" + struct.pack("<QI", 1, 240) + b"\x04"])
def test_replay_rejects_corrupt_record_framing(tmp_path, data):
    path = tmp_path / "invalid.bin"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        replay_fad3_capture(path, config().emg)


def test_cli_replay_never_accesses_radio(tmp_path, monkeypatch, capsys):
    from emg_client.acceptance.cli import main
    from tests.test_s018_ble_acceptance import forbid_real_ble

    forbid_real_ble(monkeypatch)
    path = tmp_path / "fad3-packets.bin"
    data = wire(4)
    path.write_bytes(b"EMGFAD3\x01" + struct.pack("<QI", 1000000000, len(data)) + data)
    assert main(["--replay-fad3", str(path), "--sample-rate", "500"]) == 0
    assert json.loads(capsys.readouterr().out)["rows"] == 7


def _protocol_worker(version, role, *args):
    if role != Role.P2_EMG.value:
        return worker_entrypoint(role, *args)
    from emg_client.processes import p2_emg

    def source(cfg, *, ble_adapter=None, realtime_pacing=True, **_):
        return MockEmgSource(device_id=cfg.target_device_id or DEFAULT_MOCK_DEVICE_ID,
                             sample_rate_hz=cfg.sample_rate_hz, tick_unit=cfg.tick_unit,
                             wire_protocol=PROTOCOLS[version - 2], start_tick_ms=16770,
                             start_tick_us=16_770_000 if version != 2 else None,
                             realtime_pacing=realtime_pacing, ble_adapter=ble_adapter)

    with patch.object(p2_emg, "build_emg_source_from_config", source):
        return worker_entrypoint(role, *args)


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
@pytest.mark.parametrize("version", [2, 3, 4])
def test_four_process_three_protocols_with_default_ms(tmp_path, monkeypatch, version, mode):
    from tests import test_s007_resampling_end_to_end as harness

    # Use the established GUI/spawn lifecycle with the actual default millisecond
    # configuration. Its internal constructor otherwise explicitly requests us.
    original_window = harness.EmgMainWindow

    def window(cfg):
        cfg.emg.tick_unit = "ms"
        return original_window(cfg)

    def verify(path, mode, hardware, target, terminal):
        with ZipFile(path) as bundle:
            q = json.loads(bundle.read("quality.json"))
            m = json.loads(bundle.read("manifest.json"))
            assert q["wire_protocol"] == m["wire_protocol"] == PROTOCOLS[version - 2]
            assert q["emg_raw_rows_written"] == terminal["sample_accounting"]["enqueued"] > 100
            assert q["emg_rows_written"] == terminal["standardized_rows"]
            assert q["packet_seq_quality"]["confirmed_missing_packets"] == (
                0 if version == 3 else None)
            assert q["reorder_quality"]["pending_samples"] == 0
            assert q["cross_stream_alignment"]["valid"]
            assert q["cross_stream_alignment"]["anchor_regressions"] == 0
            assert q["resampling_quality"]["dropout_interval_count"] == 0
            assert q["hand_landmark_rows_written"] > 0 if mode == "continuous" else (
                q["discrete_events_written"] > 0)
        print(f"S026 {version=} {mode=} raw={q['emg_raw_rows_written']} "
              f"standard={q['emg_rows_written']} path={path}", flush=True)

    monkeypatch.setattr(harness, "EmgMainWindow", window)
    monkeypatch.setattr(harness, "_interrupted_mock_worker", partial(_protocol_worker, version))
    monkeypatch.setattr(harness, "_verify_bundle", verify)
    harness.test_s007_workbench_resampling_matrix(tmp_path, monkeypatch, mode, 2000, 500)


def test_wrap24_30_minutes_p2_writer_zip_and_review(tmp_path):
    cfg = config(window=1., rate=500, unit="ms")
    source = MockEmgSource(sample_rate_hz=500, wire_protocol=C.WIRE_PROTOCOL_V4,
                           realtime_pacing=False)
    runtime = P2EmgRuntime(cfg, queue.Queue(), queue.Queue(), emg_data_queue=queue.Queue(),
                           source=source, realtime_mock_pacing=False, micro_batch_seconds=.02)
    send(runtime, Cmd.START_SESSION)
    decoder = source.parser
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="wrap24-30min",
                                  emg_config=cfg.emg)
    total_packets = (500 * 1800 + 6) // 7
    emitted = 0
    started = time.perf_counter()
    peak_pending = 0

    def drain():
        nonlocal emitted
        while not runtime._emg_data_queue.empty():
            packet = runtime._emg_data_queue.get_nowait()
            raw = packet.raw_batch
            if raw is not None:
                np.testing.assert_array_equal(
                    raw.tick_raw, np.arange(emitted, emitted + raw.sample_count,
                                             dtype=np.uint64) * 2000)
                emitted += raw.sample_count
            writer.write_emg_batch(packet)

    # Real 240-byte frames, batched decode, per-notification P2 split and P4 writer.
    from tests.test_v114_multiprotocol_parser_and_reorder import packet
    for start in range(0, total_packets, 64):
        wires = [(1_000_000_000 + (i + 1) * 14_000_000, packet(4, i * 14000))
                 for i in range(start, min(start + 64, total_packets))]
        runtime._accept_raw(decoder.parse_packets_to_batch(wires))
        peak_pending = max(peak_pending, runtime._reorder.pending_samples)
        drain()
    final = send(runtime, Cmd.STOP_SESSION).payload
    drain()
    assert emitted == 900004
    assert final["reorder_quality"]["wrap24_rollover_count"] == 107
    assert final["reorder_quality"]["wrap24_silence_epoch_breaks"] == 0
    assert final["quality_metrics"]["estimated_missing_samples"] == 0
    path, inspected = finish(writer, final, cfg.emg)
    with ZipFile(path) as bundle:
        q = json.loads(bundle.read("quality.json"))
        assert q["emg_raw_rows_written"] == q["emg_rows_written"] == emitted
        assert q["resampling_quality"]["dropout_interval_count"] == 0
        assert q["cross_stream_alignment"]["anchor_regressions"] == 0
        with io.TextIOWrapper(bundle.open("emg_timing.csv")) as stream:
            for i, row in enumerate(csv.DictReader(stream)):
                assert int(row["tick_raw"]) == i * 2000
                assert row["tick_unit"] == "us"
            assert i + 1 == emitted
    evidence = {"packets": total_packets, "samples": emitted,
                "simulated_seconds": emitted / 500,
                "elapsed_seconds": time.perf_counter() - started,
                "peak_pending": peak_pending, "terminal": final, "inspection": inspected}
    (tmp_path / "wrap24-30min-review.json").write_text(json.dumps(evidence, indent=2))
