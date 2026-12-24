"""Pure-V5 P2/P4 gap-only ordering (DEC-017), arrival-rate, and cross-stream alignment contract."""

from __future__ import annotations

import csv
import io
import json
import queue
import time
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.acceptance.evidence import inspect_bundle
from emg_client.config.models import AppConfig, EmgConfig, EmgResamplerConfig
from emg_client.contracts.ipc import ControlCommand
from emg_client.contracts.ipc import ControlCommandType as Cmd
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.emg.contracts import BleConstants, EmgBatch
from emg_client.emg.mock_source import MockEmgSource
from emg_client.emg.quality_status import decode_rle_status
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.processes.workers import worker_entrypoint
from emg_client.storage.bundle_writer import EMG_TIMING_COLUMNS, SessionBundleWriter
from tests.test_v112_emg_live_preview import _constant_fad3_packet, _make_ble_runtime, _send_p2


def config(window: float = 0.25, rate: int = 1000, unit: str = "us") -> AppConfig:
    return AppConfig(
        emg=EmgConfig(
            sample_rate_hz=rate,
            tick_unit=unit,
            reorder_window_seconds=window,
            enable_bandpass=False,
            notch_strategy="none",
            warmup_seconds=0,
            resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=rate),
        )
    )


def send(runtime: P2EmgRuntime, kind: Cmd, payload: dict | None = None):
    runtime.handle_command(ControlCommand(kind, Role.P2_EMG, kind.value, payload or {}))
    events = []
    while not runtime._status_queue.empty():
        events.append(runtime._status_queue.get_nowait())
    return events[-1]


def create_runtime(cfg: AppConfig, **kw) -> P2EmgRuntime:
    return P2EmgRuntime(
        cfg,
        queue.Queue(),
        queue.Queue(),
        emg_data_queue=queue.Queue(),
        realtime_mock_pacing=False,
        **kw,
    )


def raw(indices, host: int, *, epoch: int = 0, stream_id: int = 1, packet_seq: int = 0) -> EmgBatch:
    slot_arr = np.asarray(list(indices), dtype=np.uint32)
    ticks = (1_000_000 + slot_arr.astype(np.uint64) * 1000).astype(np.uint64)
    n = len(slot_arr)
    return EmgBatch(
        source_kind="mock",
        device_id="mock:integration",
        seq_start=999,
        t_host_mono_ns=np.full(n, host, dtype=np.int64),
        t_device_s=ticks.astype(float) / 1e6,
        raw_uv=np.full((n, 16), 19.5),
        tick_raw=ticks,
        tick_unit="us",
        clock_epoch_id=epoch,
        wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
        stream_id=stream_id,
        slot_nums=slot_arr,
        packet_seq=np.full(n, packet_seq, dtype=np.uint32),
        frame_flags=np.zeros(n, dtype=np.uint8),
    )


def packets(runtime: P2EmgRuntime):
    return list(runtime._emg_data_queue.queue)


def mask(runtime: P2EmgRuntime) -> np.ndarray:
    return np.concatenate(
        [
            p.standardized_batch.sample_status
            for p in packets(runtime)
            if p.standardized_batch is not None
        ]
    )


def raw_rows(runtime: P2EmgRuntime) -> list[EmgBatch]:
    return [p.raw_batch for p in packets(runtime) if p.raw_batch is not None]


@pytest.mark.parametrize("window", [0.0, 0.15, 0.5])
def test_mock_preview_capture_zero_wait_contiguous_and_stop_flushes(window: float):
    cfg = config(window)
    owner = EmgWaveformShmWriter.create(16000)
    reader = EmgWaveformShmReader(owner.spec)
    runtime = create_runtime(cfg, emg_waveform_spec=owner.spec)
    pkt_n = BleConstants.FAD3_DEFAULT_MAX_N
    try:
        send(runtime, Cmd.CONFIGURE_DEVICE, {"connect": True, "preview": True})
        for _ in range(60):
            runtime.acquire_and_process_once(0)
        # DEC-017: contiguous V5 slots pass through immediately with 0 ms wait.
        assert reader.read_std()
        assert runtime._emg_data_queue.empty()
        floor = runtime._reorder.max_seen_slot
        assert floor is not None
        send(runtime, Cmd.START_SESSION)
        for _ in range(60):
            runtime.acquire_and_process_once(0)
        assert runtime.sample_accounting.enqueued > 0
        started = time.monotonic()
        final = send(runtime, Cmd.STOP_SESSION).payload
        assert time.monotonic() - started < 0.5
        assert final["reorder_quality"]["pending_samples"] == 0
        assert final["sample_accounting"]["enqueued"] == 60 * pkt_n
        assert final["standardized_rows"] == 60 * pkt_n
        assert min(int(b.slot_nums[0]) for b in raw_rows(runtime)) > floor
        assert not mask(runtime).any()
        assert runtime.preview_active
    finally:
        send(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def test_backfill_original_host_reversals_are_native_and_ingress_counts_unique():
    runtime = create_runtime(config(window=0.25))
    send(runtime, Cmd.START_SESSION)
    for i in range(200):
        host = 10_000_000_000 + i * 10_000_000
        if i != 30:
            runtime._accept_raw(raw(range(i * 10, i * 10 + 10), host, packet_seq=i))
            runtime._accept_raw(raw(range(i * 10, i * 10 + 10), host, packet_seq=i))
        if i == 40:  # 100 ms later (within 250 ms reorder window)
            runtime._accept_raw(raw(range(300, 310), host, packet_seq=30))
    final = send(runtime, Cmd.STOP_SESSION).payload
    audit = final["reorder_quality"]
    assert audit["backfilled_samples_count"] == 10
    assert audit["duplicate_skipped_count"] == 1990
    assert audit["late_dropped_count"] == 0
    assert final["resampling_quality"]["instant_rate_hz"] == pytest.approx(1000.0)
    assert final["quality_metrics"]["estimated_missing_samples"] == 0
    assert not mask(runtime).any()
    rows = raw_rows(runtime)
    np.testing.assert_array_equal(
        np.concatenate([b.tick_raw for b in rows]),
        1_000_000 + np.arange(2000) * 1000,
    )
    assert np.any(np.diff(np.concatenate([b.t_host_mono_ns for b in rows])) < 0)


def test_preview_window_rebuild_hot_filter_preserves_pool_and_session_locks_window():
    runtime = create_runtime(config(window=0.25))
    send(runtime, Cmd.CONFIGURE_DEVICE, {"connect": True, "preview": True})
    # Inject a gap so slots wait in the gap-only reorder buffer during preview.
    runtime._accept_raw(raw([0, 1, 2], 1_000_000_000, packet_seq=0))
    runtime._accept_raw(raw([6, 7, 8], 1_006_000_000, packet_seq=2))
    before = runtime._reorder
    assert before.pending_samples == 3
    send(runtime, Cmd.UPDATE_CONFIG, {"rectify_mode": "full_wave"})
    assert runtime._reorder is before and before.pending_samples == 3
    send(runtime, Cmd.UPDATE_CONFIG, {"reorder_window_seconds": 0.4})
    assert runtime._reorder is not before and runtime._reorder.window_seconds == pytest.approx(0.4)
    send(runtime, Cmd.START_SESSION)
    runtime.acquire_and_process_once(0)
    before = runtime._reorder
    send(runtime, Cmd.UPDATE_CONFIG, {"reorder_window_seconds": 0.1})
    assert runtime._reorder is before
    assert runtime.config.emg.reorder_window_seconds == pytest.approx(0.4)
    send(runtime, Cmd.SHUTDOWN)


def test_late_drop_is_separate_from_wire_damage():
    runtime = create_runtime(config(window=0.1))
    send(runtime, Cmd.START_SESSION)
    runtime._accept_raw(raw([0, 2], 1_000_000_000, packet_seq=0))
    runtime._accept_raw(raw([200], 1_200_000_000, packet_seq=1))
    runtime._accept_raw(raw([1], 1_210_000_000, packet_seq=2))
    final = send(runtime, Cmd.STOP_SESSION).payload
    assert final["reorder_quality"]["late_dropped_count"] == 1
    assert final["reorder_quality"]["confirmed_missing_slots"] == 198
    assert final["quality_metrics"]["malformed_packets"] == 0


def test_ble_backlog_drains_before_idle_watermark_and_keep_preview_tail(tmp_path: Path):
    runtime, source, transport, clock, owner, reader, _, _ = _make_ble_runtime(tmp_path)
    cfg = replace(runtime.config.emg, reorder_window_seconds=0.3)
    try:
        _send_p2(
            runtime,
            Cmd.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(cfg)},
        )
        _send_p2(runtime, Cmd.START_SESSION)
        sid = source.active_stream_id
        source._max_packets_per_read = 1
        # Slot 0, then slot 2 (exposing missing slot 1), then slot 1 arrives on time.
        transport.push_fad3_packet(
            _constant_fad3_packet(1_000_000, 1, 20.0, stream_id=sid, packet_seq=0, first_slot=0)
        )
        clock.sleep(0.001)
        transport.push_fad3_packet(
            _constant_fad3_packet(1_002_000, 1, 20.0, stream_id=sid, packet_seq=2, first_slot=2)
        )
        clock.sleep(0.001)
        transport.push_fad3_packet(
            _constant_fad3_packet(1_001_000, 1, 20.0, stream_id=sid, packet_seq=1, first_slot=1)
        )
        clock.sleep(1.0)  # Processing stalled, but queued arrival timestamp was within 0.3 s!
        runtime.acquire_and_process_once(0)
        runtime.acquire_and_process_once(0)
        assert runtime._reorder.pending_samples == 1  # Slot 2 waiting for slot 1
        runtime.acquire_and_process_once(0)
        assert runtime._reorder.diagnostics.backfilled_samples_count == 1
        transport.push_fad3_packet(
            _constant_fad3_packet(
                1_003_000, 10, 20.0, tick_step=1000, stream_id=sid, packet_seq=3, first_slot=3
            )
        )
        stop = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert stop["sample_accounting"]["enqueued"] == 13
        assert stop["reorder_quality"]["pending_samples"] == 0
        assert source.is_streaming
    finally:
        _send_p2(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def test_ble_stall_auto_drains_and_preview_queue_frontier_filters_old_overlap(tmp_path: Path):
    runtime, source, transport, clock, owner, reader, _, _ = _make_ble_runtime(tmp_path)
    cfg = replace(
        runtime.config.emg,
        reorder_window_seconds=0.2,
        resampler=replace(runtime.config.emg.resampler, target_sample_rate_hz=1000),
    )
    try:
        _send_p2(
            runtime,
            Cmd.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(cfg)},
        )
        sid = source.active_stream_id
        # Emit slot 0..5 then skip to slot 10..15 so slot 10..15 waits on missing 6..9.
        transport.push_fad3_packet(
            _constant_fad3_packet(1_000_000, 6, 2500.0, stream_id=sid, packet_seq=0, first_slot=0)
        )
        transport.push_fad3_packet(
            _constant_fad3_packet(1_010_000, 6, 2500.0, stream_id=sid, packet_seq=2, first_slot=10)
        )
        runtime.acquire_and_process_once(0)
        assert runtime._reorder.pending_samples == 6
        clock.sleep(0.25)
        runtime.acquire_and_process_once(0)
        runtime.flush_pending_samples()
        assert reader.read_std()
        assert runtime._reorder.pending_samples == 0
        # Preview packet still sitting in BLE queue advances the session slot floor on cutover.
        transport.push_fad3_packet(
            _constant_fad3_packet(1_020_000, 10, 2500.0, stream_id=sid, packet_seq=3, first_slot=20)
        )
        _send_p2(runtime, Cmd.START_SESSION)
        clock.sleep(0.02)
        # Overlap slots 25..34 (slots 25..29 <= preview floor 29 must be filtered; 30..34 kept).
        transport.push_fad3_packet(
            _constant_fad3_packet(1_025_000, 10, -20.0, stream_id=sid, packet_seq=4, first_slot=25)
        )
        runtime.acquire_and_process_once(0)
        stop = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert stop["reorder_quality"]["pre_session_filtered_count"] == 5
        assert stop["sample_accounting"]["enqueued"] == 5
        assert min(int(b.slot_nums.min()) for b in raw_rows(runtime)) == 30
    finally:
        _send_p2(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def test_epoch_transition_flushes_previous_pool_and_preserves_sequence():
    runtime = create_runtime(config())
    send(runtime, Cmd.START_SESSION)
    runtime._accept_raw(raw(range(20), 1_000_000_000, epoch=0, stream_id=1))
    runtime._accept_raw(raw(range(20), 2_000_000_000, epoch=1, stream_id=2))
    final = send(runtime, Cmd.SHUTDOWN).payload
    rows = raw_rows(runtime)
    assert [b.seq_start for b in rows] == [0, 20]
    assert rows[1].t_stream_s[0] > rows[0].t_stream_s[-1]
    assert len(final["quality_metrics"]["clock_epochs"]) == 2
    assert final["resampling_quality"]["clock_epoch_breaks"] == 1


@pytest.mark.parametrize("tamper", ["regression", "shift", "reorder_count", "window"])
def test_bundle_frontier_masks_and_review_rejects_tampered_anchors(tmp_path: Path, tamper: str):
    cfg = config(window=0.25)
    runtime = create_runtime(cfg)
    send(runtime, Cmd.START_SESSION)
    # Missing block arrives 100 ms later (within 250 ms window) and must not pollute anchors.
    for i in range(160):
        host = 10_000_000_000 + i * 10_000_000
        if i != 30:
            runtime._accept_raw(raw(range(i * 10, i * 10 + 10), host, packet_seq=i))
        if i == 40:
            runtime._accept_raw(raw(range(300, 310), host, packet_seq=30))
    final = send(runtime, Cmd.STOP_SESSION).payload
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="frontier", emg_config=cfg.emg)
    for packet in packets(runtime):
        writer.write_emg_batch(packet)
    summary = writer.finalize(
        resampling_quality=final["resampling_quality"],
        reorder_quality=final["reorder_quality"],
        emg_quality_metrics=final["quality_metrics"],
        filter_epochs=final["filter_epochs"],
    )
    check = inspect_bundle(Path(summary.zip_path), expected_emg=cfg.emg)
    assert all(check["checks"].values()), check["check_errors"]
    with ZipFile(summary.zip_path) as bundle:
        files = {name: bundle.read(name) for name in bundle.namelist()}
        anchors = list(csv.DictReader(io.StringIO(files["alignment_anchors.csv"].decode())))
        assert len(anchors) >= 100
        for anchor in anchors:
            assert float(anchor["stream_seconds"]) == pytest.approx(
                1 + (int(anchor["host_mono_ns"]) - 10_000_000_000) / 1e9, abs=0.02
            )
        assert files["emg_timing.csv"].splitlines()[0].count(b",") == len(EMG_TIMING_COLUMNS) - 1
        quality = json.loads(files["quality.json"])
        assert quality["reorder_quality"]["backfilled_samples_count"] == 10
    lines = files["alignment_anchors.csv"].decode().splitlines()
    if tamper == "regression":
        lines[2] = lines[1]
    elif tamper == "shift":
        for i in range(1, len(lines)):
            parts = lines[i].split(",")
            parts[1] = str(float(parts[1]) + 1.0)
            lines[i] = ",".join(parts)
    else:
        if tamper == "reorder_count":
            quality["reorder_quality"]["emitted_samples"] += 1
        else:
            quality["reorder_quality"]["reorder_window_seconds"] = 0.5
        files["quality.json"] = json.dumps(quality).encode()
    files["alignment_anchors.csv"] = ("\n".join(lines) + "\n").encode()
    tampered = tmp_path / "tampered.zip"
    with ZipFile(tampered, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    check = inspect_bundle(tampered, expected_emg=cfg.emg)
    assert not check["checks"][
        "frontier_alignment_valid" if tamper in ("regression", "shift") else "reorder_audit_valid"
    ]


class _DelayedDuplicateMock(MockEmgSource):
    _burst_stage: int = 0
    _retrans_stage: int = 0

    def read_batch(self, timeout_s: float = 0.05):
        retrans_stage = self._total_encoded_packets // 5
        if self.last_encoded_packet is not None and retrans_stage > self._retrans_stage:
            self._retrans_stage = retrans_stage
            self.inject_packet_retransmission(count=1)
        stage = self._total_encoded_packets // 20
        if stage > self._burst_stage:
            self._burst_stage = stage
            self.inject_out_of_order_burst(packets=3)
        return super().read_batch(timeout_s)


def _reorder_worker(role, *args):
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
        return _DelayedDuplicateMock(
            sample_rate_hz=cfg.sample_rate_hz,
            tick_unit="us",
            ble_adapter=ble_adapter,
            realtime_pacing=realtime_pacing,
            segments_per_packet=segments_per_packet,
        )

    with patch.object(p2_emg, "build_emg_source_from_config", make_source):
        return worker_entrypoint(role, *args)


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_four_process_backfill_vision_and_events(tmp_path: Path, monkeypatch, mode: str):
    from tests import test_s007_resampling_end_to_end as harness

    def verify(path, mode, hardware, target, terminal):
        with ZipFile(path) as bundle:
            q = json.loads(bundle.read("quality.json"))
            assert q["reorder_quality"]["backfilled_samples_count"] >= 6
            assert q["reorder_quality"]["duplicate_skipped_count"] >= 6
            assert q["reorder_quality"]["late_dropped_count"] == 0
            assert q["reorder_quality"]["pending_samples"] == 0
            assert q["cross_stream_alignment"]["valid"] is True
            assert q["cross_stream_alignment"]["anchor_regressions"] == 0
            assert q["resampling_quality"]["dropout_interval_count"] == 0
            assert q["emg_raw_rows_written"] == terminal["sample_accounting"]["enqueued"]
            with io.TextIOWrapper(bundle.open("emg_status.rle.csv")) as stream:
                status = decode_rle_status(stream, q["emg_rows_written"])
            assert not np.any(status & (0x01 | 0x08 | 0x20))

    monkeypatch.setattr(harness, "_interrupted_mock_worker", _reorder_worker)
    monkeypatch.setattr(harness, "_verify_bundle", verify)
    harness.test_s007_workbench_resampling_matrix(tmp_path, monkeypatch, mode, 1000, 1000)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pending_samples", 1),
        ("emitted_samples", 5),
        ("unique_samples_accepted", 7),
        ("reorder_window_seconds", 0.5),
        ("reorder_mode", "zero_delay_dedup"),
    ],
)
def test_storage_rejects_incomplete_or_inconsistent_reorder_audit(
    tmp_path: Path, field: str, value
):
    runtime = create_runtime(config(window=0.25))
    send(runtime, Cmd.START_SESSION)
    runtime.acquire_and_process_once(0)
    final = send(runtime, Cmd.STOP_SESSION).payload
    writer = SessionBundleWriter(
        data_root_dir=tmp_path, session_id="bad-proof", emg_config=runtime.config.emg
    )
    for packet in packets(runtime):
        writer.write_emg_batch(packet)
    audit = {**final["reorder_quality"], field: value}
    with pytest.raises(ValueError, match="reorder audit"):
        writer.finalize(reorder_quality=audit)
    assert not list(tmp_path.glob("*.zip"))
    writer.finalize(reorder_quality=final["reorder_quality"])


def test_preview_reconnect_without_new_packet_does_not_reuse_previous_epoch_floor(tmp_path: Path):
    runtime, source, transport, _clock, owner, reader, _, _ = _make_ble_runtime(tmp_path)
    try:
        _send_p2(runtime, Cmd.CONFIGURE_DEVICE, {"connect": True, "preview": True})
        sid1 = source.active_stream_id
        transport.push_fad3_packet(
            _constant_fad3_packet(
                100_000_000, 10, 2500.0, stream_id=sid1, packet_seq=0, first_slot=100
            )
        )
        runtime.acquire_and_process_once(0)
        transport.simulate_unexpected_disconnect()
        runtime.acquire_and_process_once(0)
        assert source.is_connected and source.is_streaming
        sid2 = source.active_stream_id
        assert sid2 != sid1
        _send_p2(runtime, Cmd.START_SESSION)
        transport.push_fad3_packet(
            _constant_fad3_packet(
                1_000_000, 10, -20.0, stream_id=sid2, packet_seq=0, first_slot=0
            )
        )
        runtime.acquire_and_process_once(0)
        stop = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert stop["reorder_quality"]["pre_session_filtered_count"] == 0
        assert stop["sample_accounting"]["enqueued"] == 10
    finally:
        _send_p2(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def test_immediate_second_session_filters_previous_tail_without_preview_reads(tmp_path: Path):
    runtime, source, transport, _clock, owner, reader, _, _ = _make_ble_runtime(tmp_path)
    try:
        _send_p2(runtime, Cmd.CONFIGURE_DEVICE, {"connect": True, "preview": True})
        sid = source.active_stream_id
        _send_p2(runtime, Cmd.START_SESSION)
        transport.push_fad3_packet(
            _constant_fad3_packet(1_040_000, 10, 2500.0, stream_id=sid, packet_seq=0, first_slot=40)
        )
        runtime.acquire_and_process_once(0)
        _send_p2(runtime, Cmd.STOP_SESSION)
        runtime._emg_data_queue.queue.clear()
        _send_p2(runtime, Cmd.START_SESSION)
        # Overlap slots 45..54 (slots 45..49 <= previous session end slot 49 must be filtered)
        transport.push_fad3_packet(
            _constant_fad3_packet(1_045_000, 10, -20.0, stream_id=sid, packet_seq=1, first_slot=45)
        )
        runtime.acquire_and_process_once(0)
        stop = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert stop["reorder_quality"]["pre_session_filtered_count"] == 5
        assert stop["sample_accounting"]["enqueued"] == 15  # Lifetime P2 queue accounting.
        assert min(int(b.slot_nums.min()) for b in raw_rows(runtime)) == 50
    finally:
        _send_p2(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()
