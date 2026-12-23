"""Final archive alignment must not depend on interleaved queue arrival order."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from contextlib import closing
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.emg.contracts import EmgBatch
from emg_client.storage.bundle_writer import SessionBundleWriter
from emg_client.storage.final_alignment import FinalAlignmentSpool
from emg_client.vision.discrete_gesture import DiscreteGestureEvent
from emg_client.vision.time_alignment import EmgTimeAnchorBuffer
from tests.test_s008_p4_storage_bundle_and_gc import _make_hand_frame


def batch(host, seconds, seq):
    return EmgBatch(
        source_kind="mock",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=seq,
        t_host_mono_ns=np.array([int(host * 1e9)], dtype=np.int64),
        t_device_s=np.array([seconds]),
        raw_uv=np.zeros((1, 16)),
    )


@pytest.mark.parametrize("interleaved", [False, True])
def test_late_right_anchor_cannot_leave_extrapolated_time_reversal(tmp_path, interleaved):
    writer = SessionBundleWriter(
        data_root_dir=tmp_path,
        session_id="test",
        mode="continuous",
        sample_rate_hz=1000,
        rate_hint_fps=30,
    )
    # Realistic 1:1 clock offset (host_s = dev_s - 90.0) with a +15 ms jitter on seq=2
    writer.write_emg_batch(batch(10.00, 100.00, 0))
    writer.write_emg_batch(batch(10.02, 100.02, 1))
    first = _make_hand_frame(1, 10_030_000_000, 0.03, base_val=0.1)
    second = _make_hand_frame(2, 10_050_000_000, 0.05, base_val=0.2)
    if interleaved:
        writer.write_hand_landmark_frame(first)
    writer.write_emg_batch(batch(10.055, 100.04, 2))
    if not interleaved:
        writer.write_hand_landmark_frame(first)
    writer.write_hand_landmark_frame(second)
    writer.write_emg_batch(batch(10.08, 100.08, 3))
    summary = writer.finalize()
    with ZipFile(summary.zip_path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("hand_landmarks.csv").decode())))
        times = [float(row["timestamp"]) for row in rows]
        assert times == pytest.approx([100.03, 100.05], abs=1e-4)
        assert float(rows[0]["lm0_x"]) == pytest.approx(0.1)
        assert "vision_timing.csv" in z.namelist()
        timing = list(csv.DictReader(io.StringIO(z.read("vision_timing.csv").decode())))
        assert [int(r["host_mono_ns"]) for r in timing] == [10_030_000_000, 10_050_000_000]
        assert all(r["mapping"] == "envelope_linear" for r in timing)
        assert not any(name.endswith(".sqlite3") for name in z.namelist())
    assert summary.quality["cross_stream_alignment"]["method"] == "single_segment_joint_fit"
    assert summary.quality["cross_stream_alignment"]["compressed_frames_lt_1ms"] == 0


def test_full_session_anchors_survive_small_preview_buffer_and_backfill(tmp_path):
    writer = SessionBundleWriter(
        data_root_dir=tmp_path,
        session_id="long",
        mode="continuous",
        sample_rate_hz=1000,
        rate_hint_fps=30,
        time_aligner=EmgTimeAnchorBuffer(max_anchors=2),
    )
    for seq in range(10):
        writer.write_emg_batch(batch(10.0 + seq, 100.0 + seq, seq))
    writer.replace_hand_landmarks(
        [
            _make_hand_frame(2, 11_500_000_000, 1.5, base_val=0.2),
            _make_hand_frame(1, 10_500_000_000, 0.5, base_val=0.1),
        ]
    )
    result = writer.finalize()
    with ZipFile(result.zip_path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("hand_landmarks.csv").decode())))
        assert [float(r["timestamp"]) for r in rows] == pytest.approx([100.5, 101.5], abs=1e-6)
        assert [float(r["lm0_x"]) for r in rows] == pytest.approx([0.1, 0.2])
        quality = json.loads(z.read("quality.json"))
        assert quality["cross_stream_alignment"]["anchors"] == 10


def read_csv(bundle, name):
    return list(csv.DictReader(io.StringIO(bundle.read(name).decode())))


def test_discrete_endpoints_wait_for_final_anchors_and_preserve_empty_trials(tmp_path):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="events", mode="discrete")
    writer.write_emg_batch(batch(10.00, 100.00, 0))
    writer.write_emg_batch(batch(10.02, 100.02, 1))
    writer.write_discrete_event(
        DiscreteGestureEvent(
            start=0.03,
            end=0.05,
            name='动作,"一"\n下一行',
            trial_no=1,
            onset_host_mono_ns=10_030_000_000,
            offset_host_mono_ns=10_050_000_000,
        )
    )
    writer.write_discrete_event(
        DiscreteGestureEvent(
            start=0,
            end=0,
            name="静止",
            trial_no=2,
            detection_status="timeout_no_motion",
            window_start_host_mono_ns=10_060_000_000,
        )
    )
    writer.write_emg_batch(batch(10.04, 100.04, 2))
    writer.write_emg_batch(batch(10.08, 100.08, 3))
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        events = read_csv(bundle, "events.csv")
        assert len(events) == 1
        assert events[0]["name"] == '动作,"一"\n下一行'
        assert float(events[0]["start"]) == pytest.approx(100.03, abs=1e-5)
        assert float(events[0]["end"]) == pytest.approx(100.05, abs=1e-5)
        timing = read_csv(bundle, "events_timing.csv")
        assert len(timing) == 2 and timing[1]["row"] == ""
        assert timing[0]["start_mapping"] == timing[0]["end_mapping"] == "envelope_linear"
        assert timing[1]["detection_status"] == "timeout_no_motion"
        assert json.loads(timing[0]["source_event"])["start"] == 0.03
    assert result.quality["cross_stream_alignment"]["valid"]
    assert result.quality["cross_stream_alignment"]["complete_detected_trials"] == 1
    from emg_client.acceptance.evidence import inspect_bundle

    assert inspect_bundle(tmp_path / "events.zip")["csv_rows"]["events.csv"] == 1


@pytest.mark.parametrize(
    "anchors,host,expected,mapping",
    [
        ([], 10, 0.25, "no_anchors"),
        ([(10, 100)], 10.5, 100.5, "single_anchor"),
        ([(10, 100), (12, 102)], 10, 100.0, "envelope_linear"),
        ([(10, 100), (12, 102)], 9, 99.0, "envelope_linear"),
        ([(10, 100), (12, 102)], 13, 103.0, "envelope_linear"),
        ([(10, 100), (12, 102)], 0, 0.25, "missing_host"),
    ],
)
def test_boundaries_and_fallback_are_explicit(tmp_path, anchors, host, expected, mapping):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="boundary")
    for seq, (h, seconds) in enumerate(anchors):
        writer.write_emg_batch(batch(h, seconds, seq))
    writer.write_hand_landmark_frame(_make_hand_frame(1, int(host * 1e9), 0.25))
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        assert float(read_csv(bundle, "hand_landmarks.csv")[0]["timestamp"]) == pytest.approx(
            expected, abs=1e-6
        )
        assert read_csv(bundle, "vision_timing.csv")[0]["mapping"] == mapping
        assert not any("sqlite" in name or "journal" in name for name in bundle.namelist())
        assert set(bundle.namelist()) == {"manifest.json"} | {
            d["path"] for d in result.manifest["files"]
        }
    assert result.quality["cross_stream_alignment"]["valid"]


def test_duplicate_notification_host_uses_last_sample_even_across_batch_split(tmp_path):
    from emg_client.acceptance.evidence import inspect_bundle

    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="duplicate")
    writer.write_emg_batch(batch(10, 100, 0))
    writer.write_emg_batch(batch(10, 100.0045, 9))
    writer.write_emg_batch(batch(11, 101.0045, 10))
    writer.write_hand_landmark_frame(_make_hand_frame(1, 10_000_000_000, 0))
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        assert float(read_csv(bundle, "hand_landmarks.csv")[0]["timestamp"]) == pytest.approx(
            100.0045, abs=1e-6
        )
        anchor_rows = read_csv(bundle, "alignment_anchors.csv")
        assert anchor_rows[0]["kind"] == "fad3_last_env"
        assert anchor_rows[0]["sample_seq"] == "9"
    review = inspect_bundle(tmp_path / "duplicate.zip")
    assert all(review["checks"].values()), review["check_errors"]


def test_disabling_backfill_alignment_is_preserved(tmp_path):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="disabled")
    writer.write_emg_batch(batch(10, 100, 0))
    writer.replace_hand_landmarks([_make_hand_frame(1, 10_000_000_000, 0.75)], align_to_emg=False)
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        assert float(read_csv(bundle, "hand_landmarks.csv")[0]["timestamp"]) == 0.75
        assert read_csv(bundle, "vision_timing.csv")[0]["mapping"] == "disabled"


def test_invalid_anchors_are_reported_without_fabricating_times(tmp_path):
    from emg_client.acceptance.evidence import inspect_bundle

    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="regression")
    writer.write_emg_batch(batch(10, 100, 0))
    writer.write_emg_batch(batch(11, 99, 1))
    writer.write_hand_landmark_frame(_make_hand_frame(1, 10_000_000_000, 0))
    writer.write_hand_landmark_frame(_make_hand_frame(2, 11_000_000_000, 1))
    result = writer.finalize()
    alignment = result.quality["cross_stream_alignment"]
    assert not alignment["valid"]
    assert alignment["anchor_regressions"] == 1
    assert alignment["slope_clamped"] is True
    assert not inspect_bundle(tmp_path / "regression.zip")["checks"]["final_alignment_valid"]


@pytest.mark.parametrize("clean", [False, True])
def test_abort_releases_alignment_database(tmp_path, clean):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="abort")
    writer.write_emg_batch(batch(10, 100, 0))
    writer.write_hand_landmark_frame(_make_hand_frame(1, 10_000_000_000, 0))
    writer.abort(clean_partial=clean)
    assert not list(tmp_path.glob("*.zip"))
    if clean:
        assert not writer.partial_dir.exists()
    else:
        with sqlite3.connect(writer.partial_dir / "alignment.sqlite3", timeout=0) as db:
            assert db.execute("SELECT COUNT(*) FROM frames").fetchone()[0] == 1
            db.execute("BEGIN EXCLUSIVE")
            db.rollback()


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_alignment_select_count_is_independent_of_row_count(tmp_path, mode):
    def finalize(size):
        writer = SessionBundleWriter(data_root_dir=tmp_path, session_id=str(size), mode=mode)
        for seq in range(10):
            writer.write_emg_batch(batch(10 + seq, 20 + seq, seq))
        for i in reversed(range(size)):
            host = 10_000_000_000 + i * 10_000_000
            if mode == "continuous":
                writer.write_hand_landmark_frame(_make_hand_frame(i, host, 0.0))
            else:
                writer.write_discrete_event(DiscreteGestureEvent(
                    start=0.0,
                    end=1.0,
                    name=f"trial-{i}",
                    onset_host_mono_ns=host,
                    offset_host_mono_ns=19_000_000_000 - i * 10_000_000,
                ))
        statements = []
        writer._alignment.db.set_trace_callback(statements.append)
        result = writer.finalize()
        if mode == "discrete":
            with ZipFile(result.zip_path) as archive:
                rows = read_csv(archive, "events_timing.csv")
                assert [row["arrival"] for row in rows] == [str(i) for i in range(size, 0, -1)]
                np.testing.assert_allclose(
                    [float(row["end"]) for row in rows],
                    [29 - i * 0.01 for i in range(size)],
                    rtol=0,
                    atol=1e-12,
                )
        return sum(query.lstrip().startswith("SELECT") for query in statements)

    assert 0 < finalize(1) == finalize(128) <= 5


def test_binary_landmarks_snapshot_preserves_float64_and_stable_order(tmp_path):
    writer = SessionBundleWriter(
        data_root_dir=tmp_path, session_id="bytes", vision_buffer_rows=2,
    )
    original = np.zeros((21, 6), dtype=">f8")
    coords = original[:, ::2]
    # Non-finite coordinates are rejected (1.2.1 06 §3.2); finite non-zero coordinates pass.
    coords[0] = [-0.0, np.nextafter(0.0000005, 1.0), float("inf")]
    bad_frame = _make_hand_frame(0, 0, float("nan"))
    bad_frame.world_landmarks_m = coords.copy()
    assert not writer.write_hand_landmark_frame(bad_frame)

    coords[0] = [-0.0, np.nextafter(0.0000005, 1.0), 0.123456]
    frame = _make_hand_frame(1, 0, float("nan"))
    frame.world_landmarks_m = coords
    assert writer.write_hand_landmark_frame(frame)
    coords[0] = [1.0, 2.0, 3.0]
    assert writer.write_hand_landmark_frame(frame)
    coords.fill(4)
    writer.flush()
    assert writer.hand_landmark_rows_written == 2
    assert not (writer.partial_dir / "hand_landmarks.csv").exists()
    with closing(sqlite3.connect(writer.partial_dir / "alignment.sqlite3")) as db:
        assert db.execute("SELECT DISTINCT typeof(payload) FROM frames").fetchall() == [("blob",)]
    result = writer.finalize()
    with ZipFile(result.zip_path) as archive:
        rows = read_csv(archive, "hand_landmarks.csv")
        assert [(row["timestamp"], row["lm0_x"], row["lm0_y"], row["lm0_z"]) for row in rows] == [
            ("nan", "-0.000000", "0.000001", "0.123456"),
            ("nan", "1.000000", "2.000000", "3.000000"),
        ]
        timing = read_csv(archive, "vision_timing.csv")
        assert [(row["arrival"], row["mapping"]) for row in timing] == [
            ("1", "missing_host"), ("2", "missing_host"),
        ]
    alignment = result.quality["cross_stream_alignment"]
    assert alignment["nonfinite_timestamps"] == 2
    assert not alignment["valid"]


def test_failed_frame_batch_rolls_back_inserted_prefix(tmp_path):
    spool = FinalAlignmentSpool(tmp_path)
    coords = np.zeros((21, 3))
    valid = spool.pack_frame(1, 1, 0.0, 0.0, coords, True)
    invalid = spool.pack_frame(2, 2**63, 0.0, 0.0, coords, True)
    try:
        with pytest.raises(OverflowError):
            spool.frames([valid, invalid])
        spool.frames([valid])
        assert spool.db.execute("SELECT id, host FROM frames").fetchall() == [(1, 1)]
    finally:
        spool.close()


@pytest.mark.parametrize("csv_write_fails", [False, True])
def test_controlled_recovery_keeps_buffered_frames(tmp_path, monkeypatch, csv_write_fails):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="recover", vision_buffer_rows=2)
    writer.write_hand_landmark_frame(_make_hand_frame(1, 9_000_000_000, -0.0, base_val=0.1))
    writer.write_emg_batch(batch(8, 20, 0))
    writer.write_hand_landmark_frame(_make_hand_frame(2, 9_000_000_000, 0.5, base_val=0.2))
    writer.write_hand_landmark_frame(_make_hand_frame(3, 0, 0.6, base_val=0.3))

    if csv_write_fails:
        def fail_write(_directory):
            raise OSError("injected recovery CSV failure")

        monkeypatch.setattr(writer._alignment, "write_recovery_frames", fail_write)
    directory = writer.preserve_partial()
    with sqlite3.connect(directory / "alignment.sqlite3", timeout=0) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("SELECT COUNT(*) FROM frames").fetchone() == (3,)
        db.execute("BEGIN EXCLUSIVE")
        db.rollback()
    if not csv_write_fails:
        with (directory / "hand_landmarks.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["timestamp"] for row in rows] == ["-0.000000", "21.000000", "0.600000"]
    assert not list(tmp_path.glob("*.zip"))


def test_acceptance_catches_legacy_backward_and_nonfinite_visual_timestamps(tmp_path):
    from emg_client.acceptance.evidence import inspect_bundle

    path = tmp_path / "legacy.zip"
    with ZipFile(path, "w") as bundle:
        bundle.writestr("manifest.json", json.dumps({"mode": "continuous"}))
        bundle.writestr("quality.json", "{}")
        bundle.writestr("emg.csv", "timestamp,emg_ch0\n1,0\n2,0\n")
        bundle.writestr("emg_raw.csv", "timestamp,emg_ch0\n1,0\n2,0\n")
        bundle.writestr("hand_landmarks.csv", "timestamp,lm0_x\n1.8,0\n1.2,0\nnan,0\n")
    result = inspect_bundle(path)
    assert not result["checks"]["timestamps_valid"]
    assert result["timestamp_checks"]["hand_landmarks.csv"]["regressions"] == 1
    assert result["timestamp_checks"]["hand_landmarks.csv"]["nonfinite"] == 1
