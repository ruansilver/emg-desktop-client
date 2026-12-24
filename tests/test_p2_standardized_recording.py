"""Session locks, source-arrival clocks and FIR/filter boundaries through P2 commands."""

import csv
import io
import queue
from contextlib import ExitStack
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.config.models import AppConfig, EmgConfig, EmgResamplerConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.emg.contracts import EmgBatch
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
    BIT_IIR_INTERP_INFLUENCED,
    BIT_RATE_DEGRADED,
    ResamplingQualityAccumulator,
    decode_rle_status,
)
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.storage.bundle_writer import SessionBundleWriter


def command(runtime, kind, payload=None):
    runtime.handle_command(ControlCommand(kind, ProcessRole.P2_EMG, kind.value, payload or {}))
    return runtime._status_queue.get_nowait()


def runtime_for(config=None, *, target_rate_hz: int = 500, **kwargs):
    if config is None:
        config = AppConfig()
        config.emg = replace(
            config.emg,
            bandpass_high_hz=min(config.emg.bandpass_high_hz, target_rate_hz / 2.0 - 10.0),
            resampler=replace(config.emg.resampler, target_sample_rate_hz=target_rate_hz),
        )
    # These tests exercise the post-reorder micro-window/filter contract.
    config.emg = replace(config.emg, reorder_window_seconds=0.0, tick_unit="us")
    return P2EmgRuntime(config, queue.Queue(), queue.Queue(),
                        emg_data_queue=queue.Queue(), realtime_mock_pacing=False, **kwargs)


def raw(times_ms, epoch, seq, *, arrivals=None):
    times_arr = np.asarray(times_ms, dtype=np.float64)
    times = times_arr / 1000
    host = np.asarray(arrivals) if arrivals is not None else np.rint(times * 1e9)
    uv = np.full((len(times), 16), 10.0 + 50 * epoch)
    slots = np.rint(times_arr).astype(np.uint32)
    return EmgBatch(
        "mock",
        "mock:p2",
        seq,
        host,
        times,
        uv,
        tick_unit="us",
        clock_epoch_id=epoch,
        stream_id=epoch + 1,
        slot_nums=slots,
    )


@pytest.mark.parametrize("payload", [
    {"sample_rate_hz": 2000}, {"resampler.enabled": False}, {"target_sample_rate_hz": 550},
    {"resampler": {"n_half": 10}}, {"emg_config": {"resampler": {"max_interp_gap_ms": 3}}},
    {"config": AppConfig(emg=EmgConfig(source_kind="ble")).to_dict()},
    {"pipeline_config": {"fs": 1000}}, {"fs": 1000}, {"emg_config": {"bluez_adapter": "hci2"}},
    {"fs": 1000, "pipeline_config": {"rectify_mode": "full_wave"}},
    {"pipeline_config": {"lowcut_hz": 245}},
])
def test_rejected_update_preserves_pending_raw_filter_and_session(payload):
    runtime = runtime_for(micro_batch_seconds=5)
    command(runtime, ControlCommandType.START_SESSION)
    runtime.acquire_and_process_once(0)
    original = runtime.config.to_dict()
    event = command(runtime, ControlCommandType.UPDATE_CONFIG, payload)
    assert event.event_type == StatusEventType.ERROR
    assert runtime.config.to_dict() == original
    assert runtime.pipeline.epoch_id == runtime.pipeline.total_samples_processed == 0
    assert runtime.build_telemetry_payload()["pending_micro_batch_samples"] == 6
    assert runtime.session_active and runtime._emg_data_queue.empty()
    for kind in (ControlCommandType.START_SESSION, ControlCommandType.CONFIGURE_DEVICE):
        event = command(runtime, kind, {"connect": False})
        assert event.event_type == StatusEventType.ERROR
        assert runtime.session_active and runtime._emg_data_queue.empty()
    command(runtime, ControlCommandType.STOP_SESSION)


def test_prestart_acquisition_update_applies_to_source_and_new_session():
    runtime = runtime_for()
    update = command(runtime, ControlCommandType.UPDATE_CONFIG, {
        "sample_rate_hz": 2000, "resampler.target_sample_rate_hz": 1000,
    })
    assert update.event_type == StatusEventType.CONFIG_UPDATED
    start = command(runtime, ControlCommandType.START_SESSION)
    assert start.payload["sample_rate_hz"] == 2000
    assert start.payload["filter_epoch_id"] == 0
    assert start.payload["filter_epochs"][0]["config_snapshot"]["fs"] == 1000
    assert start.payload["resampling_quality"]["target_sample_rate_hz"] == 1000
    command(runtime, ControlCommandType.STOP_SESSION)


@pytest.mark.parametrize("wrapper", ["config", "emg_config", "pipeline_config", "flat"])
def test_filter_only_commands_use_next_output_row_and_reset_session_audit(wrapper):
    runtime = runtime_for()
    command(runtime, ControlCommandType.START_SESSION)
    for _ in range(10):
        runtime.acquire_and_process_once(0)
    before = runtime.pipeline.total_samples_processed
    assert 0 < before < 30
    cfg = replace(runtime.config.emg, rectify_mode="full_wave")
    payload = {
        "config": {"config": AppConfig(emg=cfg).to_dict()},
        "emg_config": {"emg_config": cfg},
        "pipeline_config": {"pipeline_config": EmgPipelineConfig.from_emg_config(
            cfg, effective_rate=True,
        ).to_dict()},
        "flat": {"rectify_mode": "full_wave"},
    }[wrapper]
    event = command(runtime, ControlCommandType.UPDATE_CONFIG, payload)
    assert event.event_type == StatusEventType.CONFIG_UPDATED
    assert event.payload["latest_epoch"]["sample_seq_at_change"] == before
    stopped = command(runtime, ControlCommandType.STOP_SESSION)
    assert stopped.payload["standardized_rows"] == 30
    tail = list(runtime._emg_data_queue.queue)[-1]
    assert tail.raw_batch is None and tail.standardized_batch.seq_start == before
    assert np.all(tail.standardized_batch.sample_status & BIT_FILTER_WARMUP)
    started = command(runtime, ControlCommandType.START_SESSION)
    assert started.payload["total_samples_processed"] == started.payload["filter_epoch_id"] == 0
    assert started.payload["resampling_quality"]["raw_samples_received"] == 0
    assert started.payload["resampling_quality"]["instant_rate_hz"] is None
    runtime.acquire_and_process_once(0)
    closed = command(runtime, ControlCommandType.SHUTDOWN)
    assert closed.event_type == StatusEventType.SESSION_STOPPED
    assert closed.payload["standardized_rows"] == 33
    assert list(runtime._emg_data_queue.queue)[-1].standardized_batch.seq_start == 0


def test_mixed_epoch_output_final_status_and_shm_share_grid(tmp_path):
    owner = EmgWaveformShmWriter.create(1024)
    reader = EmgWaveformShmReader(owner.spec)
    runtime = runtime_for(emg_waveform_spec=owner.spec)
    command(runtime, ControlCommandType.START_SESSION)
    try:
        first = np.r_[np.arange(96), np.arange(100, 200), np.arange(225, 324)]
        second = np.arange(600, 800)
        runtime._process_raw_batch(raw(first, 0, 0))
        runtime._process_raw_batch(raw(second, 1, len(first)))
        stopped = command(runtime, ControlCommandType.STOP_SESSION)
        packets = list(runtime._emg_data_queue.queue)
        recorded = [p.standardized_batch for p in packets if p.standardized_batch is not None]
        assert [s.clock_epoch_id for s in recorded] == [0, 0, 1, 1]
        raw_starts = [p.raw_batch.seq_start for p in packets if p.raw_batch is not None]
        assert raw_starts == [0, len(first)]
        np.testing.assert_allclose(np.concatenate([b.t_stream_s for b in recorded]),
                                   np.r_[np.arange(0, 324, 2), second[::2]] / 1000)
        status = np.concatenate([s.sample_status for s in recorded])
        assert status.size == stopped.payload["standardized_rows"] == 262
        assert np.count_nonzero(status & BIT_AFTER_EPOCH_BREAK) == 1
        assert np.any(status & BIT_IIR_INTERP_INFLUENCED) and np.any(status & BIT_DROPOUT_FILL)
        assert np.any(status & BIT_DIRECT_INTERPOLATED)
        values = np.vstack([s.filtered_uv for s in recorded])
        assert not values[status & BIT_DROPOUT_FILL != 0].any()
        final = ResamplingQualityAccumulator()
        final.observe_status(status)
        metrics = stopped.payload["resampling_quality"]
        assert metrics["sample_status_counts"] == final.snapshot()["sample_status_counts"]
        assert metrics["raw_samples_received"] == len(first) + len(second)
        assert metrics["clock_epoch_breaks"] == metrics["dropout_interval_count"] == 1
        writer = SessionBundleWriter(
            data_root_dir=tmp_path, session_id="radio-gaps", emg_config=runtime.config.emg,
        )
        for packet in packets:
            writer.write_emg_batch(packet)
        summary = writer.finalize(resampling_quality=metrics,
                                  filter_epochs=stopped.payload["filter_epochs"])
        with ZipFile(summary.zip_path) as bundle:
            with bundle.open("emg_status.rle.csv") as stream:
                decoded = decode_rle_status(io.TextIOWrapper(stream), summary.emg_rows)
            assert decoded.tobytes() == status.tobytes()
            with bundle.open("emg_quality_intervals.csv") as stream:
                events = list(csv.DictReader(io.TextIOWrapper(stream)))
            by_type = {kind: [event for event in events if event["interval_type"] == kind]
                       for kind in ("dropout_gap", "epoch_break", "filter_warmup")}
            assert len(by_type["dropout_gap"]) == len(by_type["epoch_break"]) == 1
            assert by_type["filter_warmup"]
            assert int(by_type["dropout_gap"][0]["clock_epoch"]) == 0
            assert float(by_type["dropout_gap"][0]["duration_ms"]) == pytest.approx(25.0)
        shown = [batch for batch, _ in reader.read_std(max_batches=32)]
        assert all(batch.sample_rate_hz == 500 for batch in shown)
        np.testing.assert_array_equal(np.concatenate([b.sample_status for b in shown]), status)
        np.testing.assert_array_equal(np.vstack([b.filtered_uv for b in shown]), values)
        offset = 0
        for batch in recorded:
            assert batch.seq_start == offset
            offset += batch.sample_count
    finally:
        command(runtime, ControlCommandType.SHUTDOWN)
        reader.close()
        owner.close()


def test_merged_arrival_timestamps_drive_rate_bits_and_gap_reset():
    emg = EmgConfig(
        sample_rate_hz=1000,
        resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=1000),
        warmup_seconds=.002,
    )
    runtime = runtime_for(AppConfig(emg=emg))
    command(runtime, ControlCommandType.START_SESSION)
    # 1000 nominal device rows/s. Host notifications slow to 20 rows per 100 ms.
    host = np.repeat(np.r_[np.arange(0, 500, 20), np.arange(500, 1600, 100)], 20) * 1_000_000
    t = np.arange(len(host))
    t[600:] += 15
    runtime._accept_raw(raw(t, 0, 0, arrivals=host))
    stopped = command(runtime, ControlCommandType.STOP_SESSION)
    metrics = stopped.payload["resampling_quality"]
    assert metrics["instant_rate_hz"] == 200
    packets = list(runtime._emg_data_queue.queue)
    status = np.concatenate(
        [
            p.standardized_batch.sample_status
            for p in packets
            if p.standardized_batch is not None
        ]
    )
    assert not np.any(status[:500] & BIT_RATE_DEGRADED)
    assert np.any(status[-20:] & BIT_RATE_DEGRADED)
    assert np.any(status[600:] & BIT_FILTER_WARMUP)
    assert np.any(status & BIT_DROPOUT_FILL)


def test_full_recording_queue_marks_incomplete_even_if_only_fir_tail_dropped():
    cfg = AppConfig()
    cfg.emg = replace(
        cfg.emg,
        bandpass_high_hz=200.0,
        resampler=replace(cfg.emg.resampler, target_sample_rate_hz=500),
    )
    runtime = P2EmgRuntime(cfg, queue.Queue(), queue.Queue(),
                           emg_data_queue=queue.Queue(maxsize=1), realtime_mock_pacing=False)
    command(runtime, ControlCommandType.START_SESSION)
    runtime.acquire_and_process_once(0)
    final = command(runtime, ControlCommandType.STOP_SESSION).payload
    assert final["sample_accounting"]["drop_overflow"] == 0
    assert final["standardized_accounting"]["drop_overflow"] == 3
    assert final["session_success"] is False
    runtime._emg_data_queue.get_nowait()
    command(runtime, ControlCommandType.START_SESSION)
    assert command(runtime, ControlCommandType.STOP_SESSION).payload["session_success"]


def test_two_clocks_rate_distributions_and_filter_delay_follow_session_boundaries():
    runtime = runtime_for()
    start = command(runtime, ControlCommandType.START_SESSION)
    audit = start.payload["resampling_quality"]
    assert audit["effective_arrival_hz_mean"] is audit["instant_rate_hz_p05"] is None
    assert audit["device_window_rates"]["complete_window_count"] == 0
    delay = audit["delay_calibration_ms"]
    assert delay["resampler_lookahead_ms"] == 24
    assert delay["resampler_residual_delay_ms"] == 0
    baseline = delay["iir_group_delay_ms_by_frequency_hz"]
    assert 0 < baseline["75"] < 10

    # The device samples are continuous at 1 kHz, the notifications arrive at 500 Hz.
    times = np.arange(1501)
    host = times * 2_000_000
    for seq in range(0, len(times), 21):
        part = slice(seq, seq + 21)
        runtime._accept_raw(raw(times[part], 1, seq, arrivals=host[part]))
    event = command(runtime, ControlCommandType.UPDATE_CONFIG, {"bandpass_order": 2})
    assert event.event_type == StatusEventType.CONFIG_UPDATED
    audit = command(runtime, ControlCommandType.SHUTDOWN).payload["resampling_quality"]
    assert audit["effective_arrival_hz_mean"] == pytest.approx(500)
    assert audit["instant_rate_hz_p05"] == audit["instant_rate_hz_median"] == 500
    device = audit["device_window_rates"]
    assert device["complete_window_count"] == 3
    assert device["p05_window_rate_hz"] == device["p50_window_rate_hz"] == 1000
    delay = audit["delay_calibration_ms"]
    assert delay["filter_epoch_id"] == 1
    assert delay["iir_group_delay_ms_by_frequency_hz"]["75"] < baseline["75"]


def test_live_host_window_expires_during_silence_without_adding_audit_observations(
    monkeypatch, request,
):
    origin = 1_000.0
    monkeypatch.setattr("emg_client.processes.p2_emg.time.monotonic", lambda: origin)
    cleanup = ExitStack()
    request.addfinalizer(cleanup.close)
    owner = EmgWaveformShmWriter.create(1024)
    cleanup.callback(owner.close)
    runtime = runtime_for(emg_waveform_spec=owner.spec)
    cleanup.callback(runtime._waveform.close)
    start = command(runtime, ControlCommandType.START_SESSION, {"session_id": "radio"})
    assert start.payload["resampling_quality"]["instant_rate_hz"] is None
    runtime._session_start_mono = origin

    def tick(offset, kind):
        assert runtime.maybe_emit_heartbeat(origin + offset)
        event = runtime._status_queue.get_nowait()
        assert event.event_type == kind
        assert event.payload["session_active"] and event.payload["session_id"] == "radio"
        return event.payload["resampling_quality"]

    assert not runtime.maybe_emit_heartbeat(origin + .09)
    assert tick(.101, StatusEventType.EMG_QUALITY)["instant_rate_hz"] is None
    empty = tick(.50, StatusEventType.HEARTBEAT)
    assert empty["instant_rate_hz"] == 0 and empty["standardized_samples_written"] == 0
    # Two delayed radio notifications; missing device ticks include a short and a large gap.
    times = np.r_[np.arange(50), np.arange(54, 104), np.arange(126, 226)]
    hosts = np.repeat(np.array([1_000_520, 1_000_770], dtype=np.int64) * 1_000_000, 100)
    runtime._accept_raw(raw(times, 0, 0, arrivals=hosts))
    live = tick(.9, StatusEventType.EMG_QUALITY)
    assert live["instant_rate_hz"] == 400
    assert live["sample_status_ratios"]["direct_interpolated"] > 0
    assert live["sample_status_ratios"]["dropout_fill"] > 0
    assert tick(1.1, StatusEventType.HEARTBEAT)["instant_rate_hz"] == 200
    stalled = tick(1.28, StatusEventType.EMG_QUALITY)
    assert stalled["instant_rate_hz"] == 0
    assert stalled["sample_status_ratios"] == live["sample_status_ratios"]
    stopped = command(runtime, ControlCommandType.STOP_SESSION)
    assert stopped.payload["resampling_quality"]["instant_rate_hz_min"] is None
    assert not runtime.maybe_emit_heartbeat(origin + 1.4)


def test_headless_recording_emits_only_regular_heartbeat():
    runtime = runtime_for()
    command(runtime, ControlCommandType.START_SESSION)
    runtime._last_heartbeat_mono = runtime._session_start_mono
    assert not runtime.maybe_emit_heartbeat(runtime._session_start_mono + .11)
    assert runtime.maybe_emit_heartbeat(runtime._session_start_mono + .5)
    assert runtime._status_queue.get_nowait().event_type == StatusEventType.HEARTBEAT
    command(runtime, ControlCommandType.STOP_SESSION)


def test_live_rate_counts_pending_arrivals_once_at_the_host_window_edges():
    runtime = runtime_for(micro_batch_seconds=1)
    command(runtime, ControlCommandType.START_SESSION)
    observe_at = runtime._session_start_mono + 1
    right = round(observe_at * 1e9)
    left = right - 500_000_000
    runtime._accept_raw(raw([0, 1, 2], 0, 0, arrivals=[left, left + 100, right]))
    before = runtime.build_telemetry_payload(now_mono=observe_at)
    assert before["pending_micro_batch_samples"] == 3
    assert before["resampling_quality"]["instant_rate_hz"] == 4
    runtime.flush_pending_samples()
    after = runtime.build_telemetry_payload(now_mono=observe_at)
    assert after["pending_micro_batch_samples"] == 0
    assert after["resampling_quality"]["instant_rate_hz"] == 4
    command(runtime, ControlCommandType.STOP_SESSION)


def test_physical_events_reach_storage_once_when_a_gap_falls_between_standardized_ticks():
    config = AppConfig(emg=EmgConfig(
        bandpass_high_hz=30, resampler=EmgResamplerConfig(target_sample_rate_hz=100),
    ))
    runtime = runtime_for(config)
    command(runtime, ControlCommandType.START_SESSION)
    runtime._process_raw_batch(raw([0, 7, 8], 0, 0))
    runtime._process_raw_batch(raw([1000, 1001], 1, 3))
    stopped = command(runtime, ControlCommandType.STOP_SESSION).payload["resampling_quality"]
    packets = list(runtime._emg_data_queue.queue)
    intervals = [event for packet in packets for event in packet.raw_quality_intervals]
    assert [event.interval_type for event in intervals] == ["dropout_gap", "epoch_break"]
    assert [event.clock_epoch for event in intervals] == [0, 1]
    assert [event.start_s for event in intervals] == pytest.approx([.001, .008])
    assert [event.end_s for event in intervals] == pytest.approx([.007, 1.])
    assert stopped["dropout_interval_count"] == stopped["clock_epoch_breaks"] == 1
    assert stopped["sample_status_counts"]["dropout_fill"] == 0
