import csv

import numpy as np
import pytest

from emg_client.emg.contracts import RawQualityInterval
from emg_client.emg.quality_status import RleStatusWriter
from emg_client.storage.quality_intervals import (
    QUALITY_INTERVAL_COLUMNS,
    finalize_quality_intervals,
    write_raw_interval,
)


def _stage(directory, groups, gaps, *, resampling_enabled):
    with (
        (directory / "emg.csv").open("w", newline="") as signal,
        (directory / "emg_status.rle.csv").open("w", newline="") as status,
    ):
        rows = csv.writer(signal)
        rows.writerow(["timestamp", "emg_ch0"])
        writer = RleStatusWriter(status)
        for epoch, times, masks in groups:
            rows.writerows((time, 0) for time in times)
            writer.append(np.array(masks, dtype=np.uint8), epoch)
        writer.finish()
    path = directory / "emg_quality_intervals.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerow(QUALITY_INTERVAL_COLUMNS)
        for gap in gaps:
            write_raw_interval(stream, gap, resampling_enabled=resampling_enabled)
    return path, dict(
        sample_rate_hz=500,
        expected_rows=sum(len(times) for _, times, _ in groups),
        raw_interval_bytes=path.stat().st_size,
        raw_interval_count=len(gaps),
        resampling_enabled=resampling_enabled,
    )


def test_raw_gaps_output_grid_and_reload_in_the_same_run(tmp_path):
    path, options = _stage(
        tmp_path,
        [
            (0, [1.000, 1.002, 1.004, 1.006, 1.008, 1.010], [16, 16, 8, 48, 48, 32]),
            (1, [8.000, 8.002], [112, 32]),
        ],
        [
            RawQualityInterval(1.004, 1.006, 0, "dropout_gap"),
            RawQualityInterval(1.010, 8, 1, "epoch_break"),
        ],
        resampling_enabled=True,
    )
    raw_prefix = path.read_bytes()
    # One update is superseded at the same row and the last one has no output at all.
    epochs = [{"epoch_id": i, "sample_seq_at_change": seq} for i, seq in enumerate([0, 4, 4, 8])]
    count = finalize_quality_intervals(tmp_path, filter_epochs=epochs, **options)
    data = path.read_bytes()
    assert data.startswith(raw_prefix)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == count
    assert rows[0]["fill_policy"] == "zero_fill" and rows[1]["fill_policy"] == "none"
    warmups = [
        (float(r["start_s"]), float(r["end_s"]), int(r["clock_epoch"]), r["detail"])
        for r in rows
        if r["interval_type"] == "filter_warmup"
    ]
    assert warmups == [
        (1, 1.004, 0, "session_start"),
        (1.006, 1.008, 0, "post_dropout_rewarmup"),
        (1.008, 1.010, 0, "post_filter_hot_reload"),
        (8, 8.002, 1, "post_epoch_break"),
    ]
    rates = [
        (float(r["start_s"]), float(r["end_s"]))
        for r in rows
        if r["interval_type"] == "rate_degraded"
    ]
    assert rates == [(1.006, 1.012), (8, 8.004)]
    reloads = [r for r in rows if r["interval_type"] == "filter_hot_reload"]
    assert len(reloads) == 1 and float(reloads[0]["start_s"]) == 1.008
    assert reloads[0]["detail"] == "filter_epoch=2"
    assert finalize_quality_intervals(tmp_path, filter_epochs=epochs, **options) == count
    assert data == path.read_bytes()


def test_passthrough_gap_splits_equal_flags_and_recovery_keeps_raw_events(tmp_path):
    path, options = _stage(
        tmp_path,
        [
            (0, [1, 1.002, 2, 2.002], [48, 48, 48, 48]),
        ],
        [RawQualityInterval(1.004, 2.0, 0, "dropout_gap")],
        resampling_enabled=False,
    )
    raw_prefix = path.read_bytes()
    count = finalize_quality_intervals(tmp_path, filter_epochs=[], **options)
    assert count == 5
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["fill_policy"] == "none"
    assert {(float(r["start_s"]), float(r["end_s"])) for r in rows[1:]} == {(1, 1.004), (2, 2.004)}
    assert any(r["detail"] == "post_dropout_rewarmup" for r in rows)
    with (tmp_path / "emg.csv").open("a") as wave:
        wave.write("3,0\n")
    with pytest.raises(ValueError, match="More emg.csv rows"):
        finalize_quality_intervals(tmp_path, filter_epochs=[], **options)
    assert path.read_bytes() == raw_prefix


def test_physical_anomaly_intervals_roundtrip_without_splitting_output_warmups(tmp_path):
    path, options = _stage(
        tmp_path,
        [(0, [1.000, 1.002, 1.004, 1.006], [16, 16, 0, 0])],
        [
            RawQualityInterval(1.000, 1.004, 0, "rail_saturation", detail="all_channels;samples=2"),
            RawQualityInterval(1.004, 1.006, 0, "scan_timing_anomaly", detail="fw_flag;samples=1"),
            RawQualityInterval(1.006, 1.008, 0, "slot_value_conflict", detail="slot=3;stream_id=1"),
        ],
        resampling_enabled=True,
    )
    count = finalize_quality_intervals(tmp_path, filter_epochs=[], **options)
    assert count == 4
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["interval_type"] for r in rows] == [
        "rail_saturation",
        "scan_timing_anomaly",
        "slot_value_conflict",
        "filter_warmup",
    ]
    assert rows[0]["severity"] == "warning" and rows[0]["source_stage"] == "raw_arrival"
    assert rows[0]["detail"] == "all_channels;samples=2"
    assert rows[1]["severity"] == "warning" and rows[1]["source_stage"] == "raw_arrival"
    assert rows[2]["severity"] == "warning" and rows[2]["source_stage"] == "raw_reorder"
    assert rows[3]["detail"] == "session_start"

