from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import stat
import zipfile
from pathlib import Path

import numpy as np
import pytest

from emg_client import __producer__
from emg_client.config.models import EmgConfig, EmgResamplerConfig
from emg_client.emg.contracts import EmgBatch, EmgRecordedPacket, EmgStandardizedBatch
from emg_client.emg.quality_status import STATUS_RLE_COLUMNS, decode_rle_status
from emg_client.storage.bundle_writer import (
    EMG_CSV_COLUMNS,
    EMG_TIMING_COLUMNS,
    SessionBundleWriter,
)


def _legacy_waveform(timestamps, values):
    output = io.StringIO()
    output.write(",".join(EMG_CSV_COLUMNS) + "\n")
    np.savetxt(output, np.column_stack((timestamps, values)), fmt="%.6f", delimiter=",")
    return output.getvalue().replace("\n", os.linesep).encode()


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_chunked_writer_preserves_csv_bytes_and_verifies_all_members(tmp_path, monkeypatch, mode):
    writer = SessionBundleWriter(
        data_root_dir=tmp_path, session_id=mode, mode=mode, buffer_rows=269,
    )
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1024)
    raw_blocks, filtered_blocks, times = [], [], []
    timing = [",".join(EMG_TIMING_COLUMNS) + "\n"]
    start = 0
    batches = [(3, 0, "us", False), (547, 1, "us", True), (29, 1, "us", False)]
    for count, epoch, unit, use_filter in batches:
        signal = np.arange(count * 32, dtype=np.float64) / 10000
        raw = signal.reshape(count, 32)[:, ::2]
        raw[0, :6] = [-0.0, -0.0000005, 0.0000015, float("nan"), float("inf"), 1.5e20]
        filtered = -raw if use_filter else None
        stream = (start + np.arange(count)) / 2000
        device = stream + 0.000000001
        host = 2**53 + start + np.arange(count, dtype=np.int64)
        tick = 2**53 + start + np.arange(count, dtype=np.int64) * 17
        seq = 2**53 + start
        slots = np.arange(start, start + count, dtype=np.uint32)
        batch = EmgBatch(
            "mock", "mock:00", seq, host, device, raw, filtered_uv=filtered,
            t_stream_s=stream, tick_raw=tick, clock_epoch_id=epoch, tick_unit=unit,
            slot_nums=slots, stream_id=epoch + 1,
        )
        raw_blocks.append(raw)
        filtered_blocks.append(filtered if use_filter else raw)
        times.append(stream)
        for index in range(count):
            timing.append(
                f"{seq + index},{int(slots[index])},{int(host[index])},{epoch},"
                f"{int(tick[index])},{stream[index]:.9f},0\n"
            )
        assert writer.write_emg_batch(batch) == count
        start += count

    summary = writer.finalize()
    archive = Path(summary.zip_path).read_bytes()
    assert summary.zip_sha256 == hashlib.sha256(archive).hexdigest()
    assert summary.zip_size_bytes == len(archive)
    assert summary.emg_rows == summary.emg_raw_rows == start
    with zipfile.ZipFile(summary.zip_path) as bundle:
        assert bundle.testzip() is None
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest == summary.manifest
        assert set(bundle.namelist()) == {item["path"] for item in manifest["files"]} | {
            "manifest.json"
        }
        for descriptor in manifest["files"]:
            payload = bundle.read(descriptor["path"])
            assert descriptor["size_bytes"] == len(payload)
            assert descriptor["sha256"] == hashlib.sha256(payload).hexdigest()
        timestamps = np.concatenate(times)
        assert bundle.read("emg.csv") == _legacy_waveform(
            timestamps, np.concatenate(filtered_blocks),
        )
        assert bundle.read("emg_raw.csv") == _legacy_waveform(
            timestamps, np.concatenate(raw_blocks),
        )
        assert bundle.read("emg_timing.csv") == "".join(timing).replace("\n", os.linesep).encode()
        assert all(not info.flag_bits & 0x08 for info in bundle.infolist())


def test_archive_sync_failure_never_publishes_and_retains_readable_rows(tmp_path, monkeypatch):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="failed-zip", buffer_rows=5)
    samples = np.arange(7, dtype=np.float64)
    writer.write_emg_batch(EmgBatch(
        "mock", "mock:00", 0, 1_000_000 + samples.astype(np.int64), samples,
        np.repeat(samples[:, None], 16, axis=1),
    ))
    synced = []

    def fail_zip_sync(fd):
        assert stat.S_ISREG(os.fstat(fd).st_mode)
        assert not writer.final_zip_path.exists()
        synced.append(fd)
        raise OSError("archive sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_zip_sync)
        with pytest.raises(OSError, match="archive sync failed"):
            writer.finalize()
    assert len(synced) == 1
    assert not writer.final_zip_path.exists()
    assert not writer.is_finalized

    recovery = writer.preserve_partial()
    for name in ("emg.csv", "emg_raw.csv", "emg_timing.csv"):
        assert len((recovery / name).read_text().splitlines()) == 8

    with (recovery / "emg_status.rle.csv").open(newline="") as stream:
        assert decode_rle_status(stream, 7).tobytes() == bytes(7)

    # The same inputs can finish through the normal path after the storage failure clears.
    summary = writer.finalize()
    assert summary.emg_rows == summary.emg_raw_rows == 7
    with zipfile.ZipFile(summary.zip_path) as bundle:
        assert bundle.testzip() is None
        with bundle.open("emg_status.rle.csv") as stream:
            assert decode_rle_status(io.TextIOWrapper(stream), 7).tobytes() == bytes(7)


@pytest.mark.parametrize("during_ingest", [False, True])
def test_csv_block_failure_preserves_complete_rows(tmp_path, monkeypatch, during_ingest):
    buffer_rows = 300 if during_ingest else 800
    writer = SessionBundleWriter(
        data_root_dir=tmp_path, session_id="failed-block", buffer_rows=buffer_rows,
    )
    writer.start()
    start = 300 if during_ingest else 0
    if during_ingest:
        prefix = np.arange(start, dtype=np.float64)
        writer.write_emg_batch(EmgBatch(
            "mock", "mock:00", 0, 1_000_000 + prefix.astype(np.int64), prefix,
            np.repeat(prefix[:, None], 16, axis=1),
        ))
    samples = np.arange(600, dtype=np.float64)
    batch = EmgBatch(
        "mock", "mock:00", start, 1_000_000 + start + samples.astype(np.int64), samples + start,
        np.repeat(samples[:, None], 16, axis=1),
    )
    if not during_ingest:
        writer.write_emg_batch(batch)
    raw = writer._emg_raw_fh
    write_raw = raw.write
    writes = 0

    def fail_second_block(block):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("second raw block failed")
        return write_raw(block)

    with monkeypatch.context() as patch:
        patch.setattr(raw, "write", fail_second_block)
        with pytest.raises(OSError, match="second raw block failed"):
            if during_ingest:
                writer.write_emg_batch(batch)
            else:
                writer.finalize()
    assert not writer.final_zip_path.exists()

    names = ("emg.csv", "emg_raw.csv", "emg_timing.csv")
    if during_ingest:
        with pytest.raises(OSError, match="requires session recovery"):
            writer.finalize()
        recovery = writer.preserve_partial()
        for name in names:
            assert len((recovery / name).read_text().splitlines()) == 301, name
        return

    summary = writer.finalize()
    with zipfile.ZipFile(summary.zip_path) as bundle:
        for name in names:
            assert len(bundle.read(name).splitlines()) == 601, name


@pytest.mark.parametrize("output_rate", [1000, 500])
def test_empty_bundle_declares_frozen_grid_and_zero_decoded_rows(tmp_path, output_rate):
    cfg = EmgConfig(
        bandpass_high_hz=min(450.0, output_rate / 2.0 - 10.0),
        resampler=EmgResamplerConfig(
            enabled=True, target_sample_rate_hz=output_rate, max_interp_gap_ms=3.0
        ),
    )
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="empty", emg_config=cfg)
    writer.start()
    cfg.sample_rate_hz = 2000
    cfg.resampler = EmgResamplerConfig(enabled=True, target_sample_rate_hz=250)
    summary = writer.finalize()
    with zipfile.ZipFile(summary.zip_path) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest["hardware_sample_rate_hz"] == 1000
        assert manifest["sample_rate_hz"] == output_rate
        assert manifest["producer"] == __producer__
        assert manifest["resampling"]["enabled"] is True
        assert manifest["time_grid_semantics"] == "piecewise_uniform_across_clock_epochs"
        assert manifest["resampling"]["max_interp_gap_ms"] == 3.0
        streams = {fd["stream"]: fd for fd in manifest["files"]}
        descriptor = streams["emg_status"]
        assert descriptor["encoding"] == "rle_uint8_v1"
        assert descriptor["status_bitmask_version"] == "1.1.0"
        assert descriptor["columns"] == list(STATUS_RLE_COLUMNS)
        assert descriptor["rows"] == descriptor["decoded_samples"] == 0
        assert streams["emg"]["sample_rate_hz"] == output_rate
        assert streams["emg_raw"]["sample_rate_hz"] == 1000
        assert streams["emg_quality_intervals"]["rows"] == 0
        with bundle.open(descriptor["path"]) as stream:
            assert decode_rle_status(io.TextIOWrapper(stream), 0).size == 0


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_standardized_sidecars_and_raw_clock_alignment_across_epochs(tmp_path, mode):
    from emg_client.vision.discrete_gesture import DiscreteGestureEvent
    from tests.test_s008_p4_storage_bundle_and_gc import _make_hand_frame

    writer = SessionBundleWriter(
        data_root_dir=tmp_path,
        session_id="epochs",
        mode=mode,
        emg_config=EmgConfig(
            bandpass_high_hz=200.0,
            resampler=EmgResamplerConfig(target_sample_rate_hz=500),
        ),
        buffer_rows=3,
    )
    raw_seq = out_seq = 0
    masks = []
    # Feed each stream separately so P4 cannot use the paired packet's length or epoch id.
    for epoch, origin, raw_count, chunks in (
        (0, 1.0, 8, [[0, 16], [16, 16]]),
        (1, 5.0, 10, [[16, 39, 40, 0], [0]]),
    ):
        raw_time = origin + np.arange(raw_count) * 0.001
        raw = EmgBatch(
            "mock", "mock:00", raw_seq, np.rint((10 + raw_time) * 1e9).astype(np.int64),
            raw_time - origin, np.zeros((raw_count, 16)), t_stream_s=raw_time, clock_epoch_id=epoch,
        )
        assert writer.write_emg_batch(EmgRecordedPacket(raw_batch=raw)) == raw_count
        raw_seq += raw_count
        segment_seq = 0
        for chunk in chunks:
            count = len(chunk)
            values = np.full((count, 16), out_seq, dtype=np.float64)
            standard = EmgStandardizedBatch(
                "mock", "mock:00", out_seq, epoch, 500,
                origin + (segment_seq + np.arange(count)) / 500,
                values, -values, np.array(chunk, dtype=np.uint8),
            )
            assert writer.write_emg_batch(EmgRecordedPacket(standardized_batch=standard)) == 0
            masks.extend(chunk)
            out_seq += count
            segment_seq += count

    # Choose raw arrivals halfway between standardized rows for both labels.
    if mode == "continuous":
        writer.write_hand_landmark_frame(_make_hand_frame(1, 11_001_000_000, 9.5))
    else:
        writer.write_discrete_event(DiscreteGestureEvent(
            start=0, end=0, name="gesture", onset_host_mono_ns=11_001_000_000,
            offset_host_mono_ns=11_003_000_000,
        ))
    summary = writer.finalize()
    with zipfile.ZipFile(summary.zip_path) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        audit = json.loads(bundle.read("quality.json"))["resampling_quality"]
        assert audit["resampling_epochs"] == [
            {"clock_epoch": 0, "start_row": 0, "origin_s": 1.0},
            {"clock_epoch": 1, "start_row": 4, "origin_s": 5.0},
        ]
        descriptors = {fd["path"]: fd for fd in manifest["files"]}
        data = bundle.read("emg_status.rle.csv")
        descriptor = descriptors["emg_status.rle.csv"]
        assert descriptor["size_bytes"] == len(data)
        assert descriptor["sha256"] == hashlib.sha256(data).hexdigest()
        assert descriptor["rows"] == 6
        assert descriptor["decoded_samples"] == summary.emg_rows == 9
        assert decode_rle_status(io.StringIO(data.decode()), 9).tobytes() == bytes(masks)
        runs = list(csv.reader(io.StringIO(data.decode())))
        # Merge across micro-batches; split the same mask on either side of a clock break.
        assert runs[2:4] == [["1", "3", "16", "0"], ["4", "1", "16", "1"]]
        assert runs[-1] == ["7", "2", "0", "1"]
        assert descriptors["emg_raw.csv"]["rows"] == descriptors["emg_timing.csv"]["rows"] == 18
        assert len(bundle.read("emg_timing.csv").splitlines()) == 19
        with bundle.open("emg.csv") as stream:
            emg = np.loadtxt(stream, delimiter=",", skiprows=1)
        np.testing.assert_allclose(emg[:, 0], [1, 1.002, 1.004, 1.006, 5, 5.002, 5.004, 5.006,
                                             5.008], rtol=0, atol=1e-9)
        np.testing.assert_array_equal(emg[:, 1], [0, 0, -2, -2, -4, -4, -4, -4, -8])
        with bundle.open("emg_quality_intervals.csv") as stream:
            intervals = list(csv.DictReader(io.TextIOWrapper(stream)))
        types = {r["interval_type"] for r in intervals}
        assert {"filter_warmup", "rate_degraded"} <= types
        if mode == "continuous":
            rows = list(csv.DictReader(io.StringIO(bundle.read("hand_landmarks.csv").decode())))
            assert float(rows[0]["timestamp"]) == 1.001
        else:
            rows = list(csv.DictReader(io.StringIO(bundle.read("events.csv").decode())))
            assert (float(rows[0]["start"]), float(rows[0]["end"])) == (1.001, 1.003)


@pytest.mark.parametrize(
    "name, rewrite",
    [
        ("emg_status.rle.csv", lambda data: data.replace(b"0,4,0,0", b"1,4,0,0")),
        ("emg.csv", lambda data: data + data.splitlines(keepends=True)[-1]),
    ],
)
def test_finalize_rejects_corrupt_staged_row_coverage(tmp_path, monkeypatch, name, rewrite):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="corrupt")
    writer.write_emg_batch(EmgBatch(
        "mock", "mock:00", 0, np.arange(4), np.arange(4), np.zeros((4, 16)),
    ))

    def transient_zip_error(_manifest):
        raise OSError("archive unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(writer, "_pack_zip", transient_zip_error)
        with pytest.raises(OSError, match="archive unavailable"):
            writer.finalize()

    path = writer.partial_dir / name
    original = path.read_bytes()
    changed = rewrite(original)
    assert original != changed
    path.write_bytes(changed)
    with pytest.raises((OSError, ValueError, RuntimeError)):
        writer.finalize()
    assert not writer.final_zip_path.exists()
    assert path.is_file()


def test_formal_passthrough_is_rejected_and_uniform_grid_is_guaranteed(tmp_path):
    from emg_client.config.models import ConfigValidationError

    bad_cfg = EmgConfig(resampler=EmgResamplerConfig(enabled=False))
    with pytest.raises(ConfigValidationError, match="passthrough"):
        SessionBundleWriter(data_root_dir=tmp_path, session_id="bad", emg_config=bad_cfg)

    cfg = EmgConfig(resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=1000))
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="grid", emg_config=cfg)
    for index, timestamp in enumerate([1.0, 1.001]):
        t = np.array([timestamp])
        raw = EmgBatch(
            "mock", "mock:00", index, (t * 1e9).astype(np.int64), t, np.zeros((1, 16)),
            slot_nums=np.array([index], dtype=np.uint32), stream_id=1,
        )
        writer.write_emg_batch(EmgRecordedPacket(raw_batch=raw))
    report = writer.finalize(emg_quality_metrics={"tick_jump_count": 2}).quality
    assert report["resampling_quality"]["filter_uniform_grid_guaranteed"] is True
