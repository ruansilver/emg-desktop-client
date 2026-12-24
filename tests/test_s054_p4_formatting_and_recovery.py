from __future__ import annotations

import io
import os
import zipfile

import numpy as np
import pytest

from emg_client.emg.contracts import EmgBatch
from emg_client.storage.bundle_writer import (
    EMG_CSV_COLUMNS,
    EMG_TIMING_COLUMNS,
    SessionBundleWriter,
)


def _batch(start, count, *, epoch=0, unit="us", filtered=True):
    seq = start + np.arange(count, dtype=np.int64)
    raw = np.arange(count * 32, dtype=np.float64).reshape(count, 32)[:, ::2] / 13
    return EmgBatch(
        "mock", "mock:format", start, 2**53 + seq, seq / 2000,
        raw, filtered_uv=-raw if filtered else None, tick_raw=2**53 + seq * 17,
        tick_unit=unit, clock_epoch_id=epoch, t_stream_s=seq / 2000 + 3,
    )


def _reference(batch):
    result = {}
    for name, values in [("emg_raw.csv", batch.raw_uv), ("emg.csv", batch.filtered_uv
                         if batch.filtered_uv is not None else batch.raw_uv)]:
        output = io.StringIO()
        output.write(",".join(EMG_CSV_COLUMNS) + "\n")
        np.savetxt(output, np.column_stack((batch.t_stream_s, values)), fmt="%.6f", delimiter=",")
        result[name] = output.getvalue().replace("\n", os.linesep).encode()
    lines = [",".join(EMG_TIMING_COLUMNS) + "\n"]
    for i in range(batch.sample_count):
        slot = int(batch.slot_nums[i]) if batch.slot_nums is not None else batch.seq_start + i
        flags = int(batch.frame_flags[i]) if batch.frame_flags is not None else 0
        lines.append(
            f"{batch.seq_start + i},{slot},{int(batch.t_host_mono_ns[i])},"
            f"{batch.clock_epoch_id},{int(batch.tick_raw[i])},"
            f"{batch.t_stream_s[i]:.9f},{flags}\n"
        )
    result["emg_timing.csv"] = "".join(lines).replace("\n", os.linesep).encode()
    return result


@pytest.mark.parametrize("filtered", [False, True])
def test_default_precision_matches_legacy_for_float64_bit_patterns(tmp_path, filtered):
    rng = np.random.default_rng(20261201)
    values = rng.bit_generator.random_raw(8192).view(np.float64)
    # Adjacent binary floats around decimal ties, both signs of zero, denormals,
    # the largest finite float and special values exercise rounding and spelling.
    ties = np.array([0.0000005, 0.0000015, 0.9999995, 999999.9999995])
    edges = np.concatenate((ties, -ties, np.nextafter(ties, np.inf),
                            np.nextafter(ties, -np.inf), [0.0, -0.0, np.nan, np.inf,
                            -np.inf, np.finfo(float).max, np.finfo(float).tiny,
                            np.nextafter(0.0, 1.0)]))
    values[:len(edges)] = edges
    batch = _batch(0, len(values) // 16, filtered=filtered)
    batch.raw_uv[:] = values.reshape(-1, 16)
    if filtered:
        batch.filtered_uv[:] = batch.raw_uv[::-1]
    expected = _reference(batch)
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="bits", buffer_rows=269)
    writer.write_emg_batch(batch)
    summary = writer.finalize()
    with zipfile.ZipFile(summary.zip_path) as bundle:
        for name, payload in expected.items():
            assert bundle.read(name) == payload


def test_buffer_owns_timing_and_waveforms_across_metadata_changes(tmp_path):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="ownership", buffer_rows=269)
    expected = {}
    start = 0
    for count, epoch, unit, filtered in [(40, 2**63, "us", False),
                                          (241, 2**63 + 1, "us", True),
                                          (3, 0, "us", False)]:
        batch = _batch(start, count, epoch=epoch, unit=unit, filtered=filtered)
        for name, payload in _reference(batch).items():
            expected[name] = expected.get(name, payload.splitlines(keepends=True)[0]) + (
                payload.split(os.linesep.encode(), 1)[1]
            )
        writer.write_emg_batch(batch)
        for values in (batch.raw_uv, batch.filtered_uv, batch.t_host_mono_ns,
                       batch.tick_raw, batch.t_device_s, batch.t_stream_s):
            if values is not None:
                values[:] = 0
        start += count
    summary = writer.finalize()
    with zipfile.ZipFile(summary.zip_path) as bundle:
        for name, payload in expected.items():
            assert bundle.read(name) == payload


@pytest.mark.parametrize("target", ["_emg_filtered_fh", "_emg_raw_fh", "_emg_timing_fh"])
@pytest.mark.parametrize("operation", ["write", "flush"])
@pytest.mark.parametrize("during_ingest", [False, True])
def test_three_stream_failure_rolls_back_and_respects_recovery(
    tmp_path, monkeypatch, target, operation, during_ingest,
):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="failure", buffer_rows=40)
    prefix = _batch(0, 40)
    expected_prefix = _reference(prefix)
    writer.write_emg_batch(prefix)
    incoming = _batch(40, 40 if during_ingest else 7)
    if not during_ingest:
        writer.write_emg_batch(incoming)
    stream = getattr(writer, target)

    def fail(*args):
        raise OSError("injected stream failure")

    with monkeypatch.context() as patch:
        patch.setattr(stream, operation, fail)
        with pytest.raises(OSError, match="injected stream failure"):
            if during_ingest:
                writer.write_emg_batch(incoming)
            else:
                writer.flush()
    for name, payload in expected_prefix.items():
        assert (writer.partial_dir / name).read_bytes() == payload
    assert not writer.final_zip_path.exists()
    if during_ingest:
        with pytest.raises(OSError, match="requires session recovery"):
            writer.finalize()
        recovery = writer.preserve_partial()
        for name, payload in expected_prefix.items():
            assert (recovery / name).read_bytes() == payload
    else:
        summary = writer.finalize()
        with zipfile.ZipFile(summary.zip_path) as bundle:
            for name, payload in _reference(incoming).items():
                assert bundle.read(name) == expected_prefix[name] + payload.split(
                    os.linesep.encode(), 1,
                )[1]


@pytest.mark.parametrize("operation", ["seek", "truncate"])
def test_failed_rollback_requires_recovery_and_never_publishes(tmp_path, monkeypatch, operation):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="rollback", buffer_rows=40)
    writer.write_emg_batch(_batch(0, 7))

    def fail_write(*args):
        raise OSError("timing failed")

    def fail_rollback(*args):
        raise OSError("rollback failed")

    with monkeypatch.context() as patch:
        patch.setattr(writer._emg_timing_fh, "write", fail_write)
        patch.setattr(writer._emg_raw_fh, operation, fail_rollback)
        with pytest.raises(OSError, match="timing failed") as caught:
            writer.flush()
    assert any("rollback failed" in note for note in caught.value.__notes__)
    with pytest.raises(OSError, match="requires session recovery"):
        writer.finalize()
    with pytest.raises(OSError, match="requires session recovery"):
        writer.write_emg_batch(_batch(7, 1))
    assert not writer.final_zip_path.exists()
    writer.preserve_partial()
