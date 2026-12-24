"""Single-notification pure-V5 wire parity and short, owned SHM v3 display snapshots."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest

from emg_client.emg.mock_source import MockEmgSource, MockWaveformConfig
from emg_client.emg.parser import encode_fad3_v5_packet, uv_to_raw_uint16
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter
from tests.test_s027_compute_and_imports import _assert_batch, _packet, _parser
from tests.test_s032_waveform_ipc_and_batching import _assert_equal, _batch


@pytest.mark.parametrize("bad_case", ["none", "bad_ver", "reserved_flag", "truncated", "bad_delta"])
def test_single_notification_matches_reference_for_v5_frames(bad_case):
    scalar, fast = _parser(), _parser()
    saved = []
    for epoch in range(2):
        if epoch:
            scalar.begin_clock_epoch("reconnect")
            fast.begin_clock_epoch("reconnect")
        sid = epoch + 1
        for i, host in enumerate([1_000_000_000, 1_000_000_000, 999_000_000, 1_010_000_000]):
            ticks = [1_000 + (i * 6 + j) * 500 for j in range(6)]
            packet = bytearray(
                _packet(ticks, stream_id=sid, packet_seq=i, first_slot=i * 6)
            )
            if i == 1:
                if bad_case == "bad_ver":
                    packet[0] = 0x02
                elif bad_case == "reserved_flag":
                    packet[1] |= 0x80
                elif bad_case == "truncated":
                    packet = packet[:-5]
                elif bad_case == "bad_delta":
                    # Make second delta < first delta (non-increasing)
                    packet[20] = 0x00
                    packet[21] = 0x00
            expected = scalar.parse_packet(packet, host)
            actual = fast.parse_packet_to_batch(memoryview(packet), host)
            packet[:] = b"\xff" * len(packet)
            _assert_batch(actual, expected)
            assert asdict(fast.diagnostics) == asdict(scalar.diagnostics)
            assert fast.next_seq_num == scalar.next_seq_num
            if actual is not None:
                assert not np.shares_memory(actual.t_device_s, actual.t_stream_s)
                saved.append((actual, expected))
    for actual, expected in saved:
        _assert_batch(actual, expected)


@pytest.mark.parametrize("rate", [500, 1000, 1200, 2000])
@pytest.mark.parametrize("start_us", [1_000_000, 10_000_000])
def test_mock_normal_v5_encoding_is_byte_exact_with_noise_and_jumps(rate, start_us):
    cfg = MockWaveformConfig(noise_std_uv=13.5)
    source = MockEmgSource(
        sample_rate_hz=rate,
        tick_unit="us",
        start_tick_us=start_us,
        realtime_pacing=False,
        waveform_config=cfg,
    )
    rng = np.random.default_rng(cfg.random_seed)
    cursor = 0
    for pkt_seq, count in enumerate([1, 6, 14, 7]):
        source.inject_sequence_jump(skip_samples=3)
        cursor += 3
        idx = np.arange(cursor, cursor + count, dtype=np.int64)
        t = idx.astype(float)[:, None] / float(rate)
        phase = np.arange(16, dtype=float)[None, :] * cfg.channel_phase_step_rad
        two_pi = 2 * np.pi
        uv = (
            cfg.dc_offset_uv
            + cfg.base_amplitude_uv * np.sin(two_pi * cfg.base_freq_hz * t + phase)
            + cfg.powerline_amplitude_uv * np.sin(two_pi * cfg.powerline_freq_hz * t + 0.5 * phase)
            + cfg.harmonic_150_amplitude_uv
            * np.sin(two_pi * (3 * cfg.powerline_freq_hz) * t + 0.25 * phase)
            + cfg.high_freq_amplitude_uv * np.sin(two_pi * cfg.high_freq_hz * t + phase)
        )
        uv += rng.normal(0, cfg.noise_std_uv, size=uv.shape)
        adc = uv_to_raw_uint16(uv)
        ticks_us = [start_us + (int(i) * 1_000_000) // rate for i in idx.tolist()]
        expected = encode_fad3_v5_packet(
            stream_id=source.stream_id,
            packet_seq=pkt_seq,
            first_slot=cursor,
            timestamps_us=ticks_us,
            raw_adc=adc,
        )
        assert source.build_next_fad3_packet(count) == expected
        assert source.last_encoded_packet == expected
        cursor += count
    assert source.total_encoded_packets == 4
    assert source.total_encoded_segments == 28


class _ObservedLock:
    def __init__(self, lock):
        self.lock, self.held = lock, False

    def acquire(self, block=True):
        assert block is False
        self.held = self.lock.acquire(block)
        return self.held

    def release(self):
        self.held = False
        self.lock.release()


@pytest.mark.parametrize("side", ["writer", "reader"])
def test_snapshot_array_allocation_and_sequence_preparation_are_outside_lock(monkeypatch, side):
    owner = EmgWaveformShmWriter.create(100)
    lock = _ObservedLock(owner.spec.lock)
    spec = replace(owner.spec, lock=lock)
    writer = EmgWaveformShmWriter(spec)
    reader = EmgWaveformShmReader(spec)
    batch = _batch(0, 40)
    try:
        if side == "reader":
            writer.publish(batch)
        for name in ["empty", "arange"]:
            original = getattr(np, name)

            def guarded(*args, _original=original, **kwargs):
                assert not lock.held, "array allocation/preparation while holding SHM lock"
                return _original(*args, **kwargs)

            monkeypatch.setattr(np, name, guarded)
        if side == "writer":
            assert writer.publish(batch)
        else:
            _assert_equal(reader.read()[0][0], batch)
    finally:
        reader.close()
        writer.close()
        owner.close()


def test_partial_snapshot_stays_owned_after_wrap_reset_and_failed_identity_change():
    owner = EmgWaveformShmWriter.create(83)
    writer = EmgWaveformShmWriter(owner.spec)
    reader = EmgWaveformShmReader(owner.spec)
    try:
        initial = _batch(0, 40)
        writer.publish(initial, 8)
        writer.publish(_batch(40, 40, clock_epoch_id=2), 3)
        saved = reader.read(max_batches=1)[0][0]
        writer.publish(_batch(90, 40, filtered_uv=None), 2)
        assert reader.read(max_batches=1)[0][0].seq_start == 40
        owner.spec.lock.acquire()
        try:
            assert not writer.publish(_batch(0, 5, device_id="mock:other"))
            writer.reset()
        finally:
            owner.spec.lock.release()
        writer.publish(_batch(0, 120), 60)
        tail = reader.read()[0]
        _assert_equal(tail[0], _batch(37, 83))
        assert tail[1] == 23
        _assert_equal(saved, initial)
        assert (
            writer.produced_samples == writer.published_samples + writer.contention_dropped_samples
        )
        assert writer.published_samples == reader.consumed_samples + reader.overwritten_samples
    finally:
        reader.close()
        writer.close()
        owner.close()


def test_failed_identity_switch_does_not_discard_unread_publications():
    owner = EmgWaveformShmWriter.create(100)
    writer = EmgWaveformShmWriter(owner.spec)
    reader = EmgWaveformShmReader(owner.spec)
    try:
        writer.publish(_batch(0, 10))
        owner.spec.lock.acquire()
        try:
            assert not writer.publish(_batch(10, 10, device_id="mock:other"))
        finally:
            owner.spec.lock.release()
        writer.publish(_batch(20, 10))
        batches = reader.read()
        assert [b.seq_start for b, _ in batches] == [0, 20]
        assert reader.overwritten_samples == 0
        writer.publish(_batch(30, 10))
        other = _batch(40, 10, device_id="mock:other")
        writer.publish(other)
        _assert_equal(reader.read()[0][0], other)
        assert reader.overwritten_samples == 10
        assert writer.published_samples == reader.consumed_samples + reader.overwritten_samples
    finally:
        reader.close()
        writer.close()
        owner.close()


def test_private_preparation_leaves_previous_publication_readable(monkeypatch):
    import threading

    owner = EmgWaveformShmWriter.create(100)
    writer = EmgWaveformShmWriter(owner.spec)
    reader = EmgWaveformShmReader(owner.spec)
    entered, resume = threading.Event(), threading.Event()
    original = writer._prepare_rows

    def paused(*args):
        result = original(*args)
        entered.set()
        assert resume.wait(3)
        return result

    thread = None
    try:
        first, second = _batch(0, 40), _batch(40, 40)
        writer.publish(first)
        monkeypatch.setattr(writer, "_prepare_rows", paused)
        thread = threading.Thread(target=writer.publish, args=(second,))
        thread.start()
        assert entered.wait(3)
        _assert_equal(reader.read()[0][0], first)
        resume.set()
        thread.join(3)
        assert not thread.is_alive()
        _assert_equal(reader.read()[0][0], second)
    finally:
        resume.set()
        if thread is not None:
            thread.join(3)
        reader.close()
        writer.close()
        owner.close()


def test_mock_pending_v5_faults_return_to_identical_normal_wire():
    a = MockEmgSource(realtime_pacing=False)
    b = MockEmgSource(realtime_pacing=False)
    for source in (a, b):
        source.inject_invalid_header(count=1)
        source.inject_reserved_flag_bit(count=1)
        source.inject_truncated_packet(count=2)
        source.inject_invalid_deltas((500, 200))
    for _ in range(6):
        assert a.build_next_fad3_packet() == b.build_next_fad3_packet()
    assert not a._has_pending_fault()
    assert a.total_encoded_segments == b.total_encoded_segments == 36


@pytest.mark.parametrize("count", [0, 1, 6, 14])
@pytest.mark.parametrize("noise", [0.0, 13.5])
@pytest.mark.parametrize("custom", [False, True])
def test_synthesized_float64_matches_original_formula_and_remains_owned(count, noise, custom):
    cfg = MockWaveformConfig(noise_std_uv=noise)
    if custom:
        cfg = replace(
            cfg,
            base_freq_hz=71.321,
            base_amplitude_uv=-212.7,
            powerline_freq_hz=60.17,
            channel_phase_step_rad=-0.317,
            high_freq_hz=411.2,
            dc_offset_uv=-371.7,
        )
    source = MockEmgSource(sample_rate_hz=1200, waveform_config=cfg)
    rng = np.random.default_rng(cfg.random_seed)
    saved = []
    for offset in [0, 1_000_000_001]:
        indices = np.arange(count * 2, dtype=float)[::2] + offset
        t = indices[:, None] / 1200.0
        phase = np.arange(16, dtype=float)[None, :] * cfg.channel_phase_step_rad
        two_pi = 2.0 * np.pi
        expected = (
            cfg.dc_offset_uv
            + cfg.base_amplitude_uv * np.sin(two_pi * cfg.base_freq_hz * t + phase)
            + cfg.powerline_amplitude_uv * np.sin(two_pi * cfg.powerline_freq_hz * t + 0.5 * phase)
            + cfg.harmonic_150_amplitude_uv
            * np.sin(two_pi * (3.0 * cfg.powerline_freq_hz) * t + 0.25 * phase)
            + cfg.high_freq_amplitude_uv * np.sin(two_pi * cfg.high_freq_hz * t + phase)
        )
        if noise:
            expected += rng.normal(0, noise, size=expected.shape)
        actual = source.synthesize_raw_uv(indices)
        np.testing.assert_array_equal(actual, expected)
        saved.append((actual, expected))
    source.build_next_fad3_packet()
    for actual, expected in saved:
        np.testing.assert_array_equal(actual, expected)
