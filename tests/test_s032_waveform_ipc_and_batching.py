"""Waveform SHM ownership/coherence and bounded P2 batching, without real devices."""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand, ControlCommandType, ProcessRole
from emg_client.emg import ring_ipc
from emg_client.emg.batching import EmgMicroBatcher
from emg_client.emg.contracts import EmgBatch, EmgStandardizedBatch
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.quality_status import BIT_DROPOUT_FILL, BIT_FILTER_WARMUP
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.processes.supervisor import ProcessSupervisor


def _batch(start=0, count=10, **overrides):
    seq = np.arange(start, start + count)
    values = seq[:, None] + np.arange(16)[None, :] / 16
    return EmgBatch(**{
        "source_kind": "mock", "device_id": "mock:ipc", "seq_start": start,
        "t_host_mono_ns": seq * 500_000 + 1_000_000_000,
        "t_device_s": (seq + 1) / 2000, "tick_raw": (seq + 1) * 500,
        "tick_unit": "us", "raw_uv": values, "filtered_uv": -values,
        **overrides,
    })


def _assert_equal(actual, expected):
    for name in ("source_kind", "device_id", "seq_start", "tick_unit", "clock_epoch_id"):
        assert getattr(actual, name) == getattr(expected, name)
    for name in ("raw_uv", "filtered_uv", "t_host_mono_ns", "t_device_s", "tick_ms",
                 "tick_raw", "t_stream_s"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


@pytest.fixture
def shm():
    owner = EmgWaveformShmWriter.create(16)
    writer = EmgWaveformShmWriter(owner.spec)
    reader = EmgWaveformShmReader(owner.spec)
    try:
        yield owner, writer, reader
    finally:
        reader.close()
        writer.close()
        owner.close()


def test_ring_empty_wrap_tail_snapshot_and_exact_timing(shm):
    owner, writer, reader = shm
    assert reader.read() == []
    for start in (0, 10, 20):
        batch = _batch(start)
        assert writer.publish(batch, warmup_samples=3)
        got = reader.read()
        assert len(got) == 1 and got[0][1] == 3
        _assert_equal(got[0][0], batch)
    saved = got[0][0]
    writer.publish(_batch(30, 40), warmup_samples=30)
    got = reader.read()
    _assert_equal(got[0][0], _batch(54, 16))
    assert got[0][1] == 6  # the retained tail starts within warmup
    _assert_equal(saved, _batch(20))  # consumer arrays cannot alias reused SHM
    assert reader.consumed_samples == 46
    assert reader.overwritten_samples == 24
    assert reader.cursor == writer.published_samples == 70
    assert owner.size_bytes < 6 * 1024 * 1024


def test_ring_slow_reader_limit_identity_epoch_and_session_reset(shm):
    _, writer, reader = shm
    writer.publish(_batch(0, 6), 4)
    writer.publish(_batch(6, 6, clock_epoch_id=2), 2)
    first = reader.read(max_batches=1)
    _assert_equal(first[0][0], _batch(0, 6))
    second = reader.read(max_batches=1)
    assert second[0][0].clock_epoch_id == 2 and second[0][1] == 2
    writer.publish(_batch(12, 4))
    switched = _batch(0, 3, source_kind="ble", device_id="AA:BB:CC:DD:EE:01",
                      tick_unit="us", filtered_uv=None)
    writer.publish(switched)
    _assert_equal(reader.read()[0][0], switched)
    assert reader.overwritten_samples == 4
    writer.publish(_batch(3, 2))
    writer.reset()
    assert reader.read() == []
    assert reader.overwritten_samples == 6
    writer.publish(_batch(0, 2), 2)
    assert reader.read()[0][1] == 2


def test_ring_writer_and_reader_never_wait_on_other_side(shm):
    owner, writer, reader = shm
    owner.spec.lock.acquire()
    try:
        started = time.monotonic()
        assert writer.publish(_batch()) is False
        assert reader.read() == []
        writer.reset()
        assert time.monotonic() - started < 0.1
    finally:
        owner.spec.lock.release()
    assert writer.produced_samples == writer.contention_dropped_samples == 10
    assert reader.busy_reads == 1
    writer.publish(_batch(10))
    assert reader.read()[0][0].seq_start == 10
    assert writer.produced_samples == writer.published_samples + writer.contention_dropped_samples


def test_standardized_ring_wrap_exact_masks_and_waveform_history(shm):
    from emg_client.gui.waveform_model import EmgRingBufferModel

    _, writer, reader = shm
    raw = _batch(0, 24)
    source = EmgStandardizedBatch(
        "mock", "mock:ipc", 0, 3, 500, 2.3 + np.arange(24) / 500, raw.raw_uv,
        raw.filtered_uv, (np.arange(24, dtype=np.uint8) * 23) % 128,
    )
    assert writer.publish(source)
    (shown, warmup), = reader.read()
    assert shown.seq_start == 8
    assert shown.clock_epoch_id == 3
    assert shown.sample_rate_hz == 500
    assert reader.overwritten_samples == 8
    assert warmup == np.count_nonzero(source.sample_status[8:] & BIT_FILTER_WARMUP)
    for field in ("sample_status", "t_stream_s", "resampled_uv", "filtered_uv"):
        np.testing.assert_array_equal(getattr(shown, field), getattr(source, field)[8:])

    model = EmgRingBufferModel(history_seconds=.02)
    model.append_batch(shown, warmup_samples=warmup)
    assert model.sample_rate_hz == 500 and model.capacity == 10
    kept = model.ordered_indices()
    np.testing.assert_array_equal(model.sample_status[kept], source.sample_status[-10:])
    expected_warmup = (source.sample_status[-10:] & BIT_FILTER_WARMUP) != 0
    np.testing.assert_array_equal(model.warmup[kept], expected_warmup)
    dropout = (source.sample_status[-10:, None] & BIT_DROPOUT_FILL) != 0
    np.testing.assert_array_equal(
        model.raw[kept], np.where(dropout, np.nan, source.resampled_uv[-10:]),
    )
    np.testing.assert_array_equal(
        model.filtered[kept], np.where(dropout, np.nan, source.filtered_uv[-10:]),
    )

    with writer.spec.lock:
        writer.reset()
        assert not writer.publish(source)
    next_session = replace(source, seq_start=0, clock_epoch_id=0, sample_rate_hz=1000)
    assert writer.publish(next_session)
    (restarted, _), = reader.read()
    assert restarted.sample_rate_hz == 1000 and restarted.clock_epoch_id == 0
    assert reader.cursor == writer.published_samples == 48
    assert writer.contention_dropped_samples == 24
    np.testing.assert_array_equal(shown.sample_status, source.sample_status[-16:])


def test_only_owner_unlinks_and_attach_survives_writer_close(shm):
    owner, writer, reader = shm
    writer.publish(_batch())
    writer.close()
    writer.close()
    _assert_equal(reader.read()[0][0], _batch())
    reader.close()
    attached = EmgWaveformShmReader(owner.spec)
    try:
        _assert_equal(attached.read()[0][0], _batch())
    finally:
        attached.close()
    owner.close()
    owner.close()
    with pytest.raises(FileNotFoundError):
        EmgWaveformShmReader(owner.spec)


@pytest.mark.parametrize(("platform", "version", "expected"), [
    ("nt", (3, 12), {"create": False}),
    ("nt", (3, 13), {"create": False}),
    ("posix", (3, 13), {"create": False, "track": False}),
])
def test_windows_and_new_python_attachment_arguments(monkeypatch, platform, version, expected):
    calls = []
    monkeypatch.setattr(ring_ipc, "os", SimpleNamespace(name=platform))
    monkeypatch.setattr(ring_ipc, "sys", SimpleNamespace(version_info=version))
    monkeypatch.setattr(ring_ipc, "shared_memory", SimpleNamespace(
        SharedMemory=lambda **kwargs: calls.append(kwargs),
    ))
    ring_ipc._attach("test-waveform", readonly=False)
    ring_ipc._attach("test-waveform", readonly=True)
    assert calls == [{"name": "test-waveform", **expected}] * 2


def _publish_spawn(spec, done, results):
    writer = EmgWaveformShmWriter(spec)
    try:
        for i in range(1200):
            writer.publish(_batch(i * 10))
            if i % 20 == 0:
                time.sleep(0.0005)
        results.put((writer.produced_samples, writer.published_samples,
                     writer.contention_dropped_samples))
    finally:
        writer.close()
        done.set()


def test_spawn_concurrent_wrap_and_conservation():
    ctx = mp.get_context("spawn")
    owner = EmgWaveformShmWriter.create(127)
    reader = EmgWaveformShmReader(owner.spec)
    done, results = ctx.Event(), ctx.Queue()
    proc = ctx.Process(target=_publish_spawn, args=(owner.spec, done, results))
    proc.start()
    last_end = 0
    try:
        deadline = time.monotonic() + 15
        while True:
            final = done.is_set()
            for batch, warmup in reader.read():
                assert batch.seq_start >= last_end
                _assert_equal(batch, _batch(batch.seq_start, batch.sample_count))
                assert warmup == 0
                last_end = batch.seq_end
            if final:
                break
            assert time.monotonic() < deadline
        proc.join(5)
        assert proc.exitcode == 0
        produced, published, dropped = results.get(timeout=2)
        assert produced == 12000 == published + dropped
        assert published == reader.consumed_samples + reader.overwritten_samples
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        results.close()
        results.join_thread()
        reader.close()
        owner.close()


@pytest.mark.parametrize("boundary", [
    {"clock_epoch_id": 3}, {"device_id": "mock:new"},
    {"source_kind": "ble", "device_id": "AA:BB:CC:DD:EE:01"}, {"seq_start": 20},
])
def test_micro_batches_never_cross_clock_source_or_sequence_boundary(boundary):
    batcher = EmgMicroBatcher()
    first = _batch(filtered_uv=None)
    assert batcher.push(first, now=1, sample_rate_hz=2000) == []
    next_batch = replace(_batch(10, filtered_uv=None), **boundary)
    assert batcher.push(next_batch, now=1.005, sample_rate_hz=2000) == [first]
    assert batcher.flush() is next_batch
    assert batcher.sample_count == 0 and batcher.flush() is None


@pytest.mark.parametrize("size", [10, 40, 100])
def test_micro_batch_times_and_numerical_parity(size):
    rng = np.random.default_rng(32)
    raw = rng.normal(0, 80, (1600, 16))
    cfg = EmgPipelineConfig(fs=2000, rectify_mode="rms", normalize_mode="zscore")
    direct, grouped = EmgPipeline(cfg), EmgPipeline(cfg)
    expected = np.concatenate([direct.process_array(raw[i:i + 10]) for i in range(0, 1600, 10)])
    batcher = EmgMicroBatcher(size / 2000)
    inputs, actual = [], []
    for i in range(0, 1600, 10):
        inputs.extend(batcher.push(_batch(i, raw_uv=raw[i:i + 10], filtered_uv=None),
                                   now=i / 2000, sample_rate_hz=2000))
    tail = batcher.flush()
    if tail is not None:
        inputs.append(tail)
    for batch in inputs:
        actual.append(grouped.process_batch(batch).filtered_uv)
    np.testing.assert_allclose(np.concatenate(actual), expected, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(np.concatenate([x.raw_uv for x in inputs]), raw)
    np.testing.assert_array_equal(np.concatenate([x.tick_raw for x in inputs]),
                                  (np.arange(1600) + 1) * 500)
    timed = EmgMicroBatcher()
    one = _batch(0, 1)
    timed.push(one, now=0, sample_rate_hz=2000)
    assert timed.flush_due(0.019) is None
    assert timed.flush_due(0.020) is one


def _command(kind, payload=None):
    return ControlCommand(command_type=kind, target_role=ProcessRole.P2_EMG,
                          command_id=kind.value, payload=payload or {})


def _runtime(*, spec=None, config=None):
    data, status = queue.Queue(), queue.Queue()
    cfg = config or AppConfig()
    cfg.emg.sample_rate_hz = 2000
    cfg.emg.resampler = replace(cfg.emg.resampler, enabled=True, target_sample_rate_hz=2000)
    runtime = P2EmgRuntime(cfg, queue.Queue(), status, emg_data_queue=data,
                           emg_waveform_spec=spec, micro_batch_seconds=.02,
                           realtime_mock_pacing=False)
    runtime.handle_command(_command(ControlCommandType.START_SESSION))
    return runtime, data, status


def test_runtime_config_stop_shutdown_flush_and_warmup(shm):
    owner, _, reader = shm
    runtime, data, _ = _runtime(spec=owner.spec)
    try:
        runtime.acquire_and_process_once(0)
        assert data.empty()
        runtime.handle_command(_command(ControlCommandType.UPDATE_CONFIG, {
            "pipeline_config": {"rectify_mode": "full_wave"},
        }))
        packet = data.get_nowait()
        n = packet.raw_batch.sample_count
        assert n == packet.standardized_batch.sample_count == 6
        shown, warm = reader.read_std()[0]
        assert shown.sample_rate_hz == packet.standardized_batch.sample_rate_hz == 2000
        np.testing.assert_array_equal(shown.sample_status, packet.standardized_batch.sample_status)
        np.testing.assert_allclose(
            shown.filtered_uv, packet.standardized_batch.filtered_uv, rtol=1e-6, atol=1e-5,
        )
        assert warm == n
        assert runtime.pipeline.latest_epoch.sample_seq_at_change == n
        runtime.acquire_and_process_once(0)
        runtime.handle_command(_command(ControlCommandType.STOP_SESSION))
        tail = data.get_nowait().standardized_batch
        assert tail.seq_start == n and tail.sample_count == n
        assert np.all(tail.filtered_uv >= 0)
        assert reader.read_std()[0][1] == n
        runtime.handle_command(_command(ControlCommandType.START_SESSION, {"reset_pipeline": True}))
        runtime.acquire_and_process_once(0)
        runtime.handle_command(_command(ControlCommandType.SHUTDOWN))
        assert data.get_nowait().standardized_batch.seq_start == 0
        assert runtime.pipeline.latest_epoch.sample_seq_at_change == 0
        assert reader.read_std()[0][1] == n
        assert data.empty()
        assert runtime.sample_accounting.produced == 3 * n
    finally:
        runtime._waveform.close()


def test_gui_contention_does_not_drop_recording(shm):
    owner, _, _ = shm
    runtime, data, _ = _runtime(spec=owner.spec)
    try:
        with owner.spec.lock:
            for _ in range(4):
                runtime.acquire_and_process_once(0)
            runtime.flush_pending_samples()
        expected = 24
        assert runtime.sample_accounting.enqueued == expected
        assert runtime.sample_accounting.drop_overflow == 0
        assert runtime.gui_accounting.drop_overflow >= 1
        packets = [data.get_nowait() for _ in range(data.qsize())]
        assert sum(p.raw_batch.sample_count for p in packets) == expected
        assert sum(p.standardized_batch.sample_count for p in packets) == expected
        transport = runtime.build_telemetry_payload()["waveform_transport"]
        assert transport["raw_contention_dropped_samples"] == expected
        assert transport["std_contention_dropped_samples"] == expected
        assert transport["contention_dropped_samples"] == 2 * expected
    finally:
        runtime.handle_command(_command(ControlCommandType.SHUTDOWN))


def test_micro_window_5min_2000hz_equivalent_no_loss():
    runtime, data, _ = _runtime()
    consumed = standardized = batches = 0

    def drain():
        nonlocal consumed, standardized, batches
        while not data.empty():
            packet = data.get_nowait()
            assert packet.raw_batch.seq_start == consumed
            assert packet.standardized_batch.seq_start == standardized
            consumed += packet.raw_batch.sample_count
            standardized += packet.standardized_batch.sample_count
            batches += 1

    for i in range(100_000):
        runtime.process_pending_commands()  # polling must not flush each tiny packet
        runtime.acquire_and_process_once(0)
        if i == 50_001:
            runtime.handle_command(_command(ControlCommandType.UPDATE_CONFIG, {
                "pipeline_config": {"rectify_mode": "full_wave"},
            }))
            assert runtime.pipeline.latest_epoch.sample_seq_at_change == 300_012
        drain()
    runtime.handle_command(_command(ControlCommandType.STOP_SESSION))
    drain()
    runtime.sample_accounting.record_get(consumed)
    runtime.data_accounting.record_get(batches)
    assert consumed == standardized == 600_000
    assert 14_000 <= batches < 16_000
    assert runtime.sample_accounting.is_conserved()
    assert runtime.data_accounting.is_conserved()
    assert runtime.sample_accounting.drop_overflow == 0
    assert runtime.build_telemetry_payload()["pending_micro_batch_samples"] == 0
    runtime.handle_command(_command(ControlCommandType.SHUTDOWN))


def test_spawn_p2_restart_uses_new_shm_and_owner_cleans(tmp_path):
    cfg = AppConfig(data_root_dir=str(tmp_path))
    supervisor = ProcessSupervisor(cfg)
    supervisor.enable_gui_streams = True
    names = []
    try:
        for iteration in range(2):
            supervisor.start_all(roles=(ProcessRole.P2_EMG,))
            names.append(supervisor._waveform_owner.spec.name)
            supervisor.send_command(ProcessRole.P2_EMG, ControlCommandType.START_SESSION)
            deadline = time.monotonic() + 5
            while not supervisor.drain_emg_gui_batches():
                assert time.monotonic() < deadline
                time.sleep(.01)
            if iteration == 0:
                worker = supervisor.workers[ProcessRole.P2_EMG]
                worker.process.terminate()
                worker.process.join(5)
        assert names[0] != names[1]
    finally:
        exits = supervisor.shutdown_all()
    assert exits[ProcessRole.P2_EMG] == 0
    for name in names:
        with pytest.raises(FileNotFoundError):
            ring_ipc._attach(name, readonly=True)


def test_control_poll_not_blocked_by_waiting_for_micro_window():
    runtime, data, _ = _runtime()
    runtime.acquire_and_process_once(0)
    started = time.monotonic()
    for _ in range(20):
        runtime.handle_command(_command(ControlCommandType.PING))
    assert time.monotonic() - started < .1
    assert data.empty()
    runtime.handle_command(_command(ControlCommandType.SHUTDOWN))


def test_reader_cannot_observe_mid_publication(shm, monkeypatch):
    owner, writer, reader = shm
    original = ring_ipc._HEADER
    entered, finish = threading.Event(), threading.Event()

    class PauseCommit:
        size = original.size
        unpack_from = original.unpack_from

        @staticmethod
        def pack_into(*args):
            entered.set()
            assert finish.wait(2)
            original.pack_into(*args)

    monkeypatch.setattr(ring_ipc, "_HEADER", PauseCommit)
    thread = threading.Thread(target=writer.publish, args=(_batch(),))
    thread.start()
    try:
        assert entered.wait(2)
        assert reader.read() == []
    finally:
        finish.set()
        thread.join(2)
    _assert_equal(reader.read()[0][0], _batch())
