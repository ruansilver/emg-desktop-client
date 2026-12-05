"""Final P2/P4 ordering, arrival-rate and cross-stream alignment contract (no hardware)."""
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
from emg_client.emg.contracts import EmgBatch
from emg_client.emg.mock_source import MockEmgSource
from emg_client.emg.quality_status import decode_rle_status
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.processes.workers import worker_entrypoint
from emg_client.storage.bundle_writer import SessionBundleWriter
from tests.test_v112_emg_live_preview import _constant_fad3_packet, _make_ble_runtime, _send_p2


def config(window=1., rate=1000, unit="us"):
    return AppConfig(emg=EmgConfig(
        sample_rate_hz=rate, tick_unit=unit, reorder_window_seconds=window,
        enable_bandpass=False, notch_strategy="none", warmup_seconds=0,
        resampler=EmgResamplerConfig(target_sample_rate_hz=rate),
    ))


def send(runtime, kind, payload=None):
    runtime.handle_command(ControlCommand(kind, Role.P2_EMG, kind.value, payload or {}))
    events = []
    while not runtime._status_queue.empty():
        events.append(runtime._status_queue.get_nowait())
    return events[-1]


def create_runtime(cfg, **kw):
    return P2EmgRuntime(cfg, queue.Queue(), queue.Queue(), emg_data_queue=queue.Queue(),
                       realtime_mock_pacing=False, **kw)


def raw(indices, host, epoch=0):
    ticks = (1_000_000 + np.asarray(indices) * 1000).astype(np.uint64)
    return EmgBatch("mock", "mock:integration", 999, np.full(len(ticks), host, dtype=np.int64),
                    ticks.astype(float) / 1e6, np.full((len(ticks), 16), 19.5),
                    tick_raw=ticks, tick_unit="us", clock_epoch_id=epoch)


def packets(runtime):
    return list(runtime._emg_data_queue.queue)


def mask(runtime):
    return np.concatenate([p.standardized_batch.sample_status for p in packets(runtime)
                           if p.standardized_batch is not None])


def raw_rows(runtime):
    return [p.raw_batch for p in packets(runtime) if p.raw_batch is not None]


@pytest.mark.parametrize("window", [0., .5, 1., 2.])
def test_mock_preview_capture_share_delay_and_stop_immediately_flushes(window):
    cfg = config(window)
    owner = EmgWaveformShmWriter.create(16000)
    reader = EmgWaveformShmReader(owner.spec)
    runtime = create_runtime(cfg, emg_waveform_spec=owner.spec)
    try:
        send(runtime, Cmd.CONFIGURE_DEVICE, {"connect": True, "preview": True})
        for _ in range(60):
            runtime.acquire_and_process_once(0)
        assert bool(reader.read()) == (window < .6)
        assert runtime._emg_data_queue.empty()
        floor = runtime._reorder.max_seen_tick
        send(runtime, Cmd.START_SESSION)
        for _ in range(60):
            runtime.acquire_and_process_once(0)
        assert (runtime.sample_accounting.enqueued > 0) == (window < .6)
        started = time.monotonic()
        final = send(runtime, Cmd.STOP_SESSION).payload
        assert time.monotonic() - started < .5
        assert final["reorder_quality"]["pending_samples"] == 0
        assert final["sample_accounting"]["enqueued"] == 600
        assert final["standardized_rows"] == 600
        assert min(int(b.tick_raw[0]) for b in raw_rows(runtime)) > floor
        assert not mask(runtime).any()
        assert runtime.preview_active
    finally:
        send(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def test_backfill_original_host_reversals_are_native_and_ingress_counts_unique():
    runtime = create_runtime(config())
    send(runtime, Cmd.START_SESSION)
    for i in range(200):
        host = 10_000_000_000 + i * 10_000_000
        if i != 30:
            runtime._accept_raw(raw(range(i*10, i*10+10), host))
            runtime._accept_raw(raw(range(i*10, i*10+10), host))
        if i == 110:
            runtime._accept_raw(raw(range(300, 310), host))
    final = send(runtime, Cmd.STOP_SESSION).payload
    audit = final["reorder_quality"]
    assert audit["backfilled_samples_count"] == 10
    assert audit["duplicate_skipped_count"] == 1990
    assert audit["late_dropped_count"] == 0
    assert final["resampling_quality"]["instant_rate_hz"] == 1000
    assert final["resampling_quality"]["egress_effective_rate"]["instant_rate_hz_min"] == 1000
    assert final["quality_metrics"]["estimated_missing_samples"] == 0
    assert not mask(runtime).any()
    rows = raw_rows(runtime)
    np.testing.assert_array_equal(np.concatenate([b.tick_raw for b in rows]),
                                  1_000_000 + np.arange(2000) * 1000)
    assert np.any(np.diff(np.concatenate([b.t_host_mono_ns for b in rows])) < 0)


@pytest.mark.parametrize("unit,rate", [("ms", 1000), ("ms", 2000), ("ms", 4000), ("us", 4000)])
def test_coarse_tick_bypass_keeps_every_legal_row_and_has_no_false_low_rate(unit, rate):
    runtime = create_runtime(config(0, rate, unit))
    send(runtime, Cmd.START_SESSION)
    for _ in range(rate // 5):
        runtime.acquire_and_process_once(0)
    final = send(runtime, Cmd.STOP_SESSION).payload
    assert final["sample_accounting"]["enqueued"] == rate * 2
    assert final["standardized_rows"] == rate * 2
    assert not mask(runtime).any()
    assert final["reorder_quality"]["dedup_supported"] == (unit == "us" or rate <= 1000)


def test_preview_window_rebuild_hot_filter_preserves_pool_and_session_locks_window():
    runtime = create_runtime(config())
    send(runtime, Cmd.CONFIGURE_DEVICE, {"connect": True, "preview": True})
    runtime.acquire_and_process_once(0)
    before = runtime._reorder
    send(runtime, Cmd.UPDATE_CONFIG, {"rectify_mode": "full_wave"})
    assert runtime._reorder is before and before.pending_samples == 10
    send(runtime, Cmd.UPDATE_CONFIG, {"reorder_window_seconds": .5})
    assert runtime._reorder is not before and runtime._reorder.window_seconds == .5
    send(runtime, Cmd.START_SESSION)
    runtime.acquire_and_process_once(0)
    before = runtime._reorder
    send(runtime, Cmd.UPDATE_CONFIG, {"reorder_window_seconds": 2.})
    assert runtime._reorder is before and runtime.config.emg.reorder_window_seconds == .5
    send(runtime, Cmd.SHUTDOWN)


def test_late_and_future_faults_are_separate_from_wire_damage():
    runtime = create_runtime(config(.1))
    send(runtime, Cmd.START_SESSION)
    runtime._accept_raw(raw([0, 2], 1_000_000_000))
    runtime._accept_raw(raw([200], 1_200_000_000))
    runtime._accept_raw(raw([1], 1_210_000_000))
    runtime._accept_raw(raw([3_600_000], 1_220_000_000))
    final = send(runtime, Cmd.STOP_SESSION).payload
    assert final["reorder_quality"]["late_dropped_count"] == 1
    assert final["reorder_quality"]["future_outlier_dropped_count"] == 1
    assert final["quality_metrics"]["malformed_packets"] == 0
    assert final["quality_metrics"]["estimated_missing_samples"] == 197


def test_ble_backlog_drains_before_idle_watermark_and_keep_preview_tail(tmp_path):
    runtime, source, transport, clock, owner, reader, _, _ = _make_ble_runtime(tmp_path)
    cfg = replace(runtime.config.emg, reorder_window_seconds=1.)
    try:
        _send_p2(runtime, Cmd.CONFIGURE_DEVICE,
                 {"connect": True, "preview": True, "emg_config": asdict(cfg)})
        _send_p2(runtime, Cmd.START_SESSION)
        source._max_packets_per_read = 1
        for tick in (1000, 1002):
            transport.push_fad3_packet(_constant_fad3_packet(tick, 1, 20))
            clock.sleep(.001)
        transport.push_fad3_packet(_constant_fad3_packet(1001, 1, 20))
        clock.sleep(2.)  # Processing was stalled; queued arrivals were actually on time.
        runtime.acquire_and_process_once(0)
        runtime.acquire_and_process_once(0)
        assert runtime._reorder.pending_samples == 2
        runtime.acquire_and_process_once(0)
        assert runtime._reorder.diagnostics.backfilled_samples_count == 1
        transport.push_fad3_packet(_constant_fad3_packet(4000, 10, 20))
        stop = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert stop["sample_accounting"]["enqueued"] == 13
        assert stop["reorder_quality"]["pending_samples"] == 0
        assert source.is_streaming
    finally:
        _send_p2(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def test_ble_stall_auto_drains_and_preview_queue_frontier_filters_old_overlap(tmp_path):
    runtime, source, transport, clock, owner, reader, _, _ = _make_ble_runtime(tmp_path)
    cfg = replace(runtime.config.emg, reorder_window_seconds=.5,
                  resampler=replace(runtime.config.emg.resampler, target_sample_rate_hz=1000))
    try:
        _send_p2(runtime, Cmd.CONFIGURE_DEVICE,
                 {"connect": True, "preview": True, "emg_config": asdict(cfg)})
        transport.push_fad3_packet(_constant_fad3_packet(1000, 20, 2500))
        runtime.acquire_and_process_once(0)
        assert not reader.read()
        clock.sleep(.51)
        runtime.acquire_and_process_once(0)
        runtime.flush_pending_samples()
        assert reader.read()
        assert runtime._reorder.pending_samples == 0
        # Preview data still in the source queue must also contribute to the floor.
        transport.push_fad3_packet(_constant_fad3_packet(1020, 20, 2500))
        _send_p2(runtime, Cmd.START_SESSION)
        clock.sleep(.02)
        transport.push_fad3_packet(_constant_fad3_packet(1030, 30, -20))
        runtime.acquire_and_process_once(0)
        stop = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert stop["reorder_quality"]["pre_session_filtered_count"] == 10
        assert stop["sample_accounting"]["enqueued"] == 20
        assert min(b.tick_raw.min() for b in raw_rows(runtime)) == 1040
    finally:
        _send_p2(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def test_epoch_transition_flushes_previous_pool_and_preserves_sequence():
    runtime = create_runtime(config())
    send(runtime, Cmd.START_SESSION)
    runtime._accept_raw(raw(range(20), 1_000_000_000))
    runtime._accept_raw(raw(range(20), 2_000_000_000, epoch=1))
    final = send(runtime, Cmd.SHUTDOWN).payload
    rows = raw_rows(runtime)
    assert [b.seq_start for b in rows] == [0, 20]
    assert rows[1].t_stream_s[0] > rows[0].t_stream_s[-1]
    assert len(final["quality_metrics"]["clock_epochs"]) == 2
    assert final["resampling_quality"]["clock_epoch_breaks"] == 1


@pytest.mark.parametrize("tamper", ["regression", "shift", "reorder_count", "window"])
def test_bundle_frontier_masks_and_review_rejects_tampered_anchors(tmp_path, tamper):
    cfg = config()
    runtime = create_runtime(cfg)
    send(runtime, Cmd.START_SESSION)
    # Same host-clock/device mapping as an undelayed 1 kHz signal. The missing
    # block arrives 800 ms later and must never influence the mapping.
    for i in range(160):
        host = 10_000_000_000 + i * 10_000_000
        if i != 30:
            runtime._accept_raw(raw(range(i*10, i*10+10), host))
        if i == 110:
            runtime._accept_raw(raw(range(300, 310), host))
    final = send(runtime, Cmd.STOP_SESSION).payload
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="frontier", emg_config=cfg.emg)
    for packet in packets(runtime):
        writer.write_emg_batch(packet)
    summary = writer.finalize(resampling_quality=final["resampling_quality"],
                              reorder_quality=final["reorder_quality"],
                              emg_quality_metrics=final["quality_metrics"],
                              filter_epochs=final["filter_epochs"])
    check = inspect_bundle(Path(summary.zip_path), expected_emg=cfg.emg)
    assert all(check["checks"].values()), check["check_errors"]
    with ZipFile(summary.zip_path) as bundle:
        files = {name: bundle.read(name) for name in bundle.namelist()}
        anchors = list(csv.DictReader(io.StringIO(files["alignment_anchors.csv"].decode())))
        assert len(anchors) == 159
        for anchor in anchors:
            assert float(anchor["stream_seconds"]) == pytest.approx(
                1 + (int(anchor["host_mono_ns"]) - 10_000_000_000) / 1e9, abs=1e-9)
        assert files["emg_timing.csv"].splitlines()[0].count(b",") == 6
        quality = json.loads(files["quality.json"])
        assert quality["reorder_quality"]["backfilled_samples_count"] == 10
    lines = files["alignment_anchors.csv"].decode().splitlines()
    if tamper == "regression":
        lines[2] = lines[1]
    elif tamper == "shift":
        for i in range(1, len(lines)):
            parts = lines[i].split(",")
            parts[1] = str(float(parts[1]) + 1.)
            lines[i] = ",".join(parts)
    else:
        if tamper == "reorder_count":
            quality["reorder_quality"]["emitted_samples"] += 1
        else:
            quality["reorder_quality"]["reorder_window_seconds"] = .5
        files["quality.json"] = json.dumps(quality).encode()
    files["alignment_anchors.csv"] = ("\n".join(lines) + "\n").encode()
    tampered = tmp_path / "tampered.zip"
    with ZipFile(tampered, "w") as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    check = inspect_bundle(tampered, expected_emg=cfg.emg)
    assert not check["checks"]["frontier_alignment_valid" if tamper in ("regression", "shift")
                                else "reorder_audit_valid"]


class _DelayedOverlapMock(MockEmgSource):
    def read_batch(self, timeout_s=.05):
        if self.last_encoded_packet is not None:
            self.inject_packet_overlap(segments=self.segments_per_packet)
        if self._paced_samples in (200, 400, 600, 800):
            self.inject_delayed_packet(delay_seconds=.8)
        return super().read_batch(timeout_s)


def _reorder_worker(role, *args):
    if role != Role.P2_EMG.value:
        return worker_entrypoint(role, *args)
    from emg_client.processes import p2_emg
    def make_source(cfg, *, ble_adapter=None, realtime_pacing=True, segments_per_packet=10,
                    ble_transport=None):
        return _DelayedOverlapMock(sample_rate_hz=cfg.sample_rate_hz, tick_unit=cfg.tick_unit,
                                   ble_adapter=ble_adapter, realtime_pacing=realtime_pacing,
                                   segments_per_packet=segments_per_packet)
    with patch.object(p2_emg, "build_emg_source_from_config", make_source):
        return worker_entrypoint(role, *args)


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_four_process_backfill_vision_and_events(tmp_path, monkeypatch, mode):
    # Reuse the established real GUI/spawn orchestration while asserting the new
    # no-loss semantics instead of S007's deliberately missing-data scenario.
    from tests import test_s007_resampling_end_to_end as harness
    def verify(path, mode, hardware, target, terminal):
        with ZipFile(path) as bundle:
            q = json.loads(bundle.read("quality.json"))
            assert q["reorder_quality"]["backfilled_samples_count"] >= 20
            assert q["reorder_quality"]["duplicate_skipped_count"] > 100
            assert q["reorder_quality"]["late_dropped_count"] == 0
            assert q["reorder_quality"]["pending_samples"] == 0
            assert q["cross_stream_alignment"]["valid"] is True
            assert q["cross_stream_alignment"]["anchor_regressions"] == 0
            assert q["resampling_quality"]["dropout_interval_count"] == 0
            assert q["emg_raw_rows_written"] == terminal["sample_accounting"]["enqueued"]
            with io.TextIOWrapper(bundle.open("emg_status.rle.csv")) as stream:
                status = decode_rle_status(stream, q["emg_rows_written"])
            assert not np.any(status & (0x01 | 0x08 | 0x20))
            anchors = harness._numeric_csv(bundle, "alignment_anchors.csv", (0, 1), dtype=[
                ("host", "i8"), ("seconds", "f8")])
            # Baseline mapping: nominal mock pacing. Late arrival anchors would
            # break this relation by hundreds of ms even if CSV stayed monotonic.
            np.testing.assert_allclose(anchors["seconds"] - anchors["seconds"][0],
                                       (anchors["host"] - anchors["host"][0]) / 1e9,
                                       rtol=0, atol=1e-8)
            if mode == "continuous":
                rows = harness._read_rows(bundle, "vision_timing.csv")
                harness._assert_bracket_alignment(anchors, rows, "host_mono_ns", "timestamp",
                                                  "mapping")
            else:
                rows = [r for r in harness._read_rows(bundle, "events_timing.csv") if r["row"]]
                harness._assert_bracket_alignment(anchors, rows, "onset_host_mono_ns", "start",
                                                  "start_mapping")
                harness._assert_bracket_alignment(anchors, rows, "offset_host_mono_ns", "end",
                                                  "end_mapping")
    monkeypatch.setattr(harness, "_interrupted_mock_worker", _reorder_worker)
    monkeypatch.setattr(harness, "_verify_bundle", verify)
    harness.test_s007_workbench_resampling_matrix(tmp_path, monkeypatch, mode, 1000, 1000)


def test_coarse_bypass_overlap_cannot_push_rate_clock_past_next_epoch():
    runtime = create_runtime(config(0, 4000, "ms"))
    send(runtime, Cmd.START_SESSION)
    for epoch in (0, 1):
        ticks = np.repeat(np.arange(1000, 1100), 8).astype(np.uint64)
        runtime._accept_raw(EmgBatch(
            "mock", "mock:integration", 0, np.repeat(np.arange(100, 200), 8) * 1_000_000
            + epoch * 100_000_000, ticks.astype(float) / 1000, np.zeros((800, 16)),
            tick_raw=ticks, tick_unit="ms", clock_epoch_id=epoch))
    final = send(runtime, Cmd.STOP_SESSION).payload
    assert final["sample_accounting"]["enqueued"] == 1600


@pytest.mark.parametrize("field,value", [
    ("pending_samples", 1), ("emitted_samples", 9), ("unique_samples_accepted", 11),
    ("reorder_window_seconds", 2), ("reorder_mode", "zero_delay_dedup"),
])
def test_storage_rejects_incomplete_or_inconsistent_reorder_audit(tmp_path, field, value):
    runtime = create_runtime(config())
    send(runtime, Cmd.START_SESSION)
    runtime.acquire_and_process_once(0)
    final = send(runtime, Cmd.STOP_SESSION).payload
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="bad-proof",
                                 emg_config=runtime.config.emg)
    for packet in packets(runtime):
        writer.write_emg_batch(packet)
    audit = {**final["reorder_quality"], field: value}
    with pytest.raises(ValueError, match="reorder audit"):
        writer.finalize(reorder_quality=audit)
    assert not list(tmp_path.glob("*.zip"))
    # A corrected proof can finish the preserved writer without data loss.
    writer.finalize(reorder_quality=final["reorder_quality"])


def test_preview_reconnect_without_new_packet_does_not_reuse_previous_epoch_floor(tmp_path):
    runtime, source, transport, clock, owner, reader, _, _ = _make_ble_runtime(tmp_path)
    try:
        _send_p2(runtime, Cmd.CONFIGURE_DEVICE, {"connect": True, "preview": True})
        transport.push_fad3_packet(_constant_fad3_packet(100000, 10, 2500))
        runtime.acquire_and_process_once(0)
        transport.simulate_unexpected_disconnect()
        runtime.acquire_and_process_once(0)
        assert source.is_connected and source.is_streaming
        _send_p2(runtime, Cmd.START_SESSION)
        transport.push_fad3_packet(_constant_fad3_packet(1000, 10, -20))
        runtime.acquire_and_process_once(0)
        stop = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert stop["reorder_quality"]["pre_session_filtered_count"] == 0
        assert stop["sample_accounting"]["enqueued"] == 10
    finally:
        _send_p2(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()


def test_immediate_second_session_filters_previous_tail_without_preview_reads(tmp_path):
    runtime, source, transport, clock, owner, reader, _, _ = _make_ble_runtime(tmp_path)
    try:
        _send_p2(runtime, Cmd.CONFIGURE_DEVICE, {"connect": True, "preview": True})
        _send_p2(runtime, Cmd.START_SESSION)
        transport.push_fad3_packet(_constant_fad3_packet(1040, 20, 2500))
        runtime.acquire_and_process_once(0)
        _send_p2(runtime, Cmd.STOP_SESSION)
        runtime._emg_data_queue.queue.clear()
        _send_p2(runtime, Cmd.START_SESSION)
        transport.push_fad3_packet(_constant_fad3_packet(1050, 30, -20))
        runtime.acquire_and_process_once(0)
        stop = _send_p2(runtime, Cmd.STOP_SESSION)[-1].payload
        assert stop["reorder_quality"]["pre_session_filtered_count"] == 10
        assert stop["sample_accounting"]["enqueued"] == 40  # Lifetime P2 queue accounting.
        assert min(b.tick_raw.min() for b in raw_rows(runtime)) == 1060
    finally:
        _send_p2(runtime, Cmd.SHUTDOWN)
        reader.close()
        owner.close()
