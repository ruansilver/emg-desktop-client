"""Pure-V5 BLE preview/cutover, single-packet loss, replay CLI, and bundle review integration.

Legacy 0x02/0x03/0x04 multiprotocol switching and 24-bit wrap tests were retired in
1.2.1 (S007). This suite preserves end-to-end pure-V5 packet loss/recovery, invalid
frame isolation, MTU observation, legacy ZIP review compatibility, binary FAD3 replay
framing/no-radio checks, and four-process capture verification.
"""

from __future__ import annotations

import json
import struct
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.acceptance import cli
from emg_client.acceptance.evidence import inspect_bundle
from emg_client.acceptance.fad3_replay import replay_fad3_capture
from emg_client.config.models import EmgConfig, EmgResamplerConfig
from emg_client.contracts.ipc import ControlCommandType as Cmd
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.emg.ble_source import SimulatedBleGattTransport
from emg_client.emg.contracts import BleConstants
from emg_client.emg.mock_source import MockEmgSource
from emg_client.emg.parser import encode_fad3_v5_packet
from emg_client.processes.workers import worker_entrypoint
from emg_client.storage.bundle_writer import SessionBundleWriter
from tests.test_v112_emg_live_preview import _make_ble_runtime
from tests.test_v113_reorder_pipeline_integration import packets, send

PROTOCOLS = (BleConstants.WIRE_PROTOCOL_V5,)


def wire(
    t0_us: int,
    packet_seq: int,
    *,
    stream_id: int = 1,
    first_slot: int | None = None,
    count: int = BleConstants.FAD3_DEFAULT_MAX_N,
    step_us: int = 1000,
) -> bytes:
    slot = packet_seq * count if first_slot is None else first_slot
    ticks = [t0_us + i * step_us for i in range(count)]
    adc = np.full((count, 16), 33768, dtype=np.uint16)
    return encode_fad3_v5_packet(
        stream_id=stream_id,
        packet_seq=packet_seq,
        first_slot=slot,
        timestamps_us=ticks,
        raw_adc=adc,
    )


@contextmanager
def ble_runtime(tmp_path: Path, *, rate: int = 1000, target: int = 500, window: float = 0.25):
    runtime, source, transport, clock, owner, reader, _data_q, _status_q = _make_ble_runtime(
        tmp_path, sample_rate_hz=rate, target_rate_hz=target, tick_unit="us"
    )
    runtime.config.emg.reorder_window_seconds = window
    try:
        send(
            runtime,
            Cmd.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(runtime.config.emg)},
        )
        yield runtime, source, transport, clock, reader, runtime.config.emg
    finally:
        send(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def save(runtime, final: dict, root: Path, cfg: EmgConfig) -> tuple[Path, dict]:
    writer = SessionBundleWriter(data_root_dir=root, session_id="v5-int", emg_config=cfg)
    for pkt in packets(runtime):
        writer.write_emg_batch(pkt)
    summary = writer.finalize(
        resampling_quality=final["resampling_quality"],
        reorder_quality=final["reorder_quality"],
        emg_quality_metrics=final["quality_metrics"],
        filter_epochs=final["filter_epochs"],
    )
    path = Path(summary.zip_path)
    return path, inspect_bundle(path, expected_emg=cfg)


def _protocol_worker(role, *args):
    if role != Role.P2_EMG.value:
        return worker_entrypoint(role, *args)
    from emg_client.processes import p2_emg

    def make_source(
        cfg,
        *,
        ble_adapter=None,
        realtime_pacing=True,
        segments_per_packet=BleConstants.FAD3_DEFAULT_MAX_N,
        ble_transport=None,
    ):
        return MockEmgSource(
            sample_rate_hz=cfg.sample_rate_hz,
            tick_unit="us",
            ble_adapter=ble_adapter,
            realtime_pacing=realtime_pacing,
            segments_per_packet=segments_per_packet,
        )

    with patch.object(p2_emg, "build_emg_source_from_config", make_source):
        return worker_entrypoint(role, *args)


@pytest.mark.parametrize("recover", [True, False])
def test_single_packet_loss_and_window_recovery(tmp_path: Path, recover: bool) -> None:
    with ble_runtime(tmp_path, rate=1000, target=1000, window=0.15) as (
        runtime,
        source,
        radio,
        clock,
        _reader,
        cfg,
    ):
        send(runtime, Cmd.START_SESSION)
        sid = source.active_stream_id
        for seq in range(20):
            if seq == 5:
                clock.sleep(0.006)
                continue
            radio.push_fad3_packet(wire(1_000_000 + seq * 6000, seq, stream_id=sid))
            runtime.acquire_and_process_once(0)
            clock.sleep(0.006)
            if recover and seq == 10:
                # Arrives 30 ms late (well inside 150 ms window)
                radio.push_fad3_packet(wire(1_000_000 + 5 * 6000, 5, stream_id=sid))
                runtime.acquire_and_process_once(0)
        final = send(runtime, Cmd.STOP_SESSION).payload
        path, review = save(runtime, final, tmp_path / "out", cfg)
        assert all(review["checks"].values()), review["check_errors"]
        psq = final["reorder_quality"]["packet_seq_quality"]
        assert psq["supported"] is True and psq["tracking_complete"] is True
        if recover:
            assert psq["confirmed_missing_packets"] == 0
            assert psq["recovered_out_of_order_packets"] == 1
            assert final["reorder_quality"]["confirmed_missing_slots"] == 0
        else:
            assert psq["confirmed_missing_packets"] == 1
            assert final["reorder_quality"]["confirmed_missing_slots"] == 6
        assert path.is_file()


def test_invalid_frames_do_not_displace_valid_notifications(tmp_path: Path) -> None:
    with ble_runtime(tmp_path, rate=1000, target=1000, window=0.1) as (
        runtime,
        source,
        radio,
        clock,
        _reader,
        cfg,
    ):
        send(runtime, Cmd.START_SESSION)
        sid = source.active_stream_id
        radio.push_fad3_packet(b"\x02legacy-garbage")
        radio.push_fad3_packet(b"\x03legacy-compact")
        for seq in range(10):
            radio.push_fad3_packet(wire(1_000_000 + seq * 6000, seq, stream_id=sid))
            clock.sleep(0.006)
        runtime.acquire_and_process_once(0)
        final = send(runtime, Cmd.STOP_SESSION).payload
        assert final["sample_accounting"]["enqueued"] == 60
        assert final["ble_link_diagnostics"]["ingress_bad_header_count"] == 2
        assert final["reorder_quality"]["wire_protocol"] == BleConstants.WIRE_PROTOCOL_V5
        _, review = save(runtime, final, tmp_path / "out", cfg)
        assert all(review["checks"].values()), review["check_errors"]


def test_mtu_is_observational_and_resets_on_reconnect(tmp_path: Path) -> None:
    with ble_runtime(tmp_path, rate=1000, target=1000, window=0.1) as (
        runtime,
        source,
        radio,
        _clock,
        _reader,
        _cfg,
    ):
        assert source.link_diagnostics.negotiated_mtu == 247
        assert source.link_snapshot()["mtu_sufficient"] is True
        radio.negotiated_mtu = 128
        radio.simulate_unexpected_disconnect()
        runtime.acquire_and_process_once(0)
        assert source.is_connected and source.link_diagnostics.negotiated_mtu == 128
        assert source.link_snapshot()["mtu_sufficient"] is True


def test_legacy_zip_without_protocol_metadata_keeps_original_review_semantics(tmp_path: Path):
    with ble_runtime(tmp_path, rate=1000, target=500, window=0.1) as (
        runtime,
        source,
        radio,
        clock,
        _reader,
        cfg,
    ):
        send(runtime, Cmd.START_SESSION)
        sid = source.active_stream_id
        for seq in range(20):
            radio.push_fad3_packet(wire(1_000_000 + seq * 6000, seq, stream_id=sid))
            clock.sleep(0.006)
        runtime.acquire_and_process_once(0)
        final = send(runtime, Cmd.STOP_SESSION).payload
        path, _ = save(runtime, final, tmp_path / "src", cfg)
    legacy = tmp_path / "legacy.zip"
    with ZipFile(path) as src, ZipFile(legacy, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name in ("manifest.json", "quality.json"):
                obj = json.loads(data)
                for key in (
                    "wire_protocol",
                    "effective_tick_unit",
                    "packet_seq_quality",
                    "reorder_quality",
                    "reorder_mode",
                    "reorder_window_seconds",
                ):
                    obj.pop(key, None)
                data = json.dumps(obj).encode()
            dst.writestr(name, data)
    review = inspect_bundle(legacy, expected_emg=cfg)
    assert all(review["checks"].values()), review["check_errors"]


def test_binary_capture_replay_preserves_v5_protocol_and_rows(tmp_path: Path) -> None:
    capture = tmp_path / "fad3-packets.bin"
    with capture.open("wb") as stream:
        stream.write(b"EMGFAD3\x01")
        for seq in range(15):
            pkt = wire(1_000_000 + seq * 6000, seq, stream_id=1)
            stream.write(struct.pack("<QI", 10_000_000_000 + seq * 6_000_000, len(pkt)))
            stream.write(pkt)
    cfg = EmgConfig(
        sample_rate_hz=1000,
        tick_unit="us",
        enable_bandpass=False,
        resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=1000),
    )
    report = replay_fad3_capture(capture, cfg)
    assert report["packets"] == 15
    assert report["rows"] == 90
    assert report["wire_protocol"] == BleConstants.WIRE_PROTOCOL_V5
    assert report["reorder_quality"]["packet_seq_quality"]["confirmed_missing_packets"] == 0


def test_acceptance_cli_mock_v5_protocol_and_recorded_replay(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    def no_real(*args, **kwargs):
        pytest.fail("Replay/mock must never touch real BLE")

    monkeypatch.setattr("bleak.BleakScanner", no_real)
    monkeypatch.setattr("bleak.BleakClient", no_real)
    code = cli.main(
        [
            "--mode",
            "mock",
            "--suite",
            "link",
            "--sample-rate",
            "1000",
            "--tick-unit",
            "us",
            "--mock-wire-protocol",
            "0x05",
            "--duration-seconds",
            "0.2",
            "--restart-seconds",
            "0.1",
            "--stop-seconds",
            "0.1",
            "--skip-disconnect",
            "--output-root",
            str(tmp_path),
        ]
    )
    assert code == 0
    (report_path,) = tmp_path.glob("*/report.json")
    report = json.loads(report_path.read_text())
    capsys.readouterr()
    epoch_starts = [
        item["packet_index"]
        for item in report["raw_fad3_capture"]["source_epoch_starts"]
        if item["packet_index"] > 0
    ]
    args = ["--replay-fad3", str(report_path.parent / "fad3-packets.bin"), "--sample-rate", "1000"]
    for idx in epoch_starts:
        args.extend(["--replay-epoch-start", str(idx)])
    assert cli.main(args) == 0
    replayed = json.loads(capsys.readouterr().out)
    assert replayed["wire_protocol"] == BleConstants.WIRE_PROTOCOL_V5
    assert replayed["rows"] > 0


@pytest.mark.parametrize(
    "data",
    [
        b"WRONGHDR",
        b"EMGFAD3\x01\x01\x02",
        b"EMGFAD3\x01" + struct.pack("<QI", 100, 99999),
        b"EMGFAD3\x01" + struct.pack("<QI", 100, 10) + b"short",
    ],
)
def test_replay_rejects_corrupt_record_framing(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "corrupt.bin"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        replay_fad3_capture(path, EmgConfig())


def test_cli_replay_never_accesses_radio(tmp_path: Path, monkeypatch, capsys) -> None:
    def no_radio(*args, **kwargs):
        pytest.fail("CLI replay must never touch BLE transport")

    monkeypatch.setattr("bleak.BleakScanner", no_radio)
    monkeypatch.setattr("bleak.BleakClient", no_radio)
    monkeypatch.setattr(SimulatedBleGattTransport, "__init__", no_radio)
    capture = tmp_path / "sample.bin"
    pkt = wire(1_000_000, 0, stream_id=1)
    capture.write_bytes(b"EMGFAD3\x01" + struct.pack("<QI", 1_000_000_000, len(pkt)) + pkt)
    assert cli.main(["--replay-fad3", str(capture), "--sample-rate", "1000"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["packets"] == 1 and out["rows"] == BleConstants.FAD3_DEFAULT_MAX_N
