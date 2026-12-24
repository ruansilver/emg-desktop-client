"""Write physical EMG gaps and project output quality flags onto the recorded stream clock."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from emg_client.emg.contracts import RAW_QUALITY_INTERVAL_TYPES
from emg_client.emg.quality_status import (
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
    BIT_RATE_DEGRADED,
    iter_rle_status,
)

if TYPE_CHECKING:
    from emg_client.emg.contracts import RawQualityInterval

QUALITY_INTERVAL_COLUMNS = (
    "start_s",
    "end_s",
    "duration_ms",
    "interval_type",
    "severity",
    "source_stage",
    "fill_policy",
    "clock_epoch",
    "detail",
)
_INTERVAL_FILE = "emg_quality_intervals.csv"
_WARMUP = int(BIT_FILTER_WARMUP)
_LOW_RATE = int(BIT_RATE_DEGRADED)
_OUTPUT_INTERVALS = {
    _WARMUP: ("filter_warmup", "business_filter"),
    _LOW_RATE: ("rate_degraded", "arrival_rate_monitor"),
}
_RAW_INTERVAL_DEFAULTS: dict[str, tuple[str, str]] = {
    "dropout_gap": ("invalid", "raw_arrival"),
    "epoch_break": ("invalid", "raw_arrival"),
    "rail_saturation": ("warning", "raw_arrival"),
    "scan_timing_anomaly": ("warning", "raw_arrival"),
    "slot_value_conflict": ("warning", "raw_reorder"),
    "disconnect_gap": ("invalid", "ble_link"),
}


def _interval_row(
    start: float,
    end: float,
    kind: str,
    severity: str,
    stage: str,
    fill: str,
    epoch: int,
    detail: str,
) -> tuple:
    return (
        f"{start:.9f}",
        f"{end:.9f}",
        f"{(end - start) * 1000:.6f}",
        kind,
        severity,
        stage,
        fill,
        epoch,
        detail,
    )


def write_raw_interval(
    stream: TextIO, interval: RawQualityInterval, *, resampling_enabled: bool = True
) -> None:
    """Append one physical event or raw anomaly measured by the producer."""
    if interval.interval_type not in RAW_QUALITY_INTERVAL_TYPES:
        raise ValueError(f"Unsupported raw EMG quality interval type: {interval.interval_type!r}")
    default_severity, source_stage = _RAW_INTERVAL_DEFAULTS[interval.interval_type]
    severity = interval.severity or default_severity
    fill = "none"
    if interval.interval_type == "dropout_gap" and resampling_enabled:
        fill = "zero_fill"
    csv.writer(stream, lineterminator="\n").writerow(
        _interval_row(
            interval.start_s,
            interval.end_s,
            interval.interval_type,
            severity,
            source_stage,
            fill,
            interval.clock_epoch,
            interval.detail,
        )
    )


def _raw_gap_ends(stream: TextIO, count: int) -> Iterator[tuple[int, float]]:
    reader = csv.DictReader(stream)
    if tuple(reader.fieldnames or ()) != QUALITY_INTERVAL_COLUMNS:
        raise ValueError("Invalid EMG quality intervals header")
    for _ in range(count):
        row = next(reader, None)
        if row is None:
            raise ValueError("Missing recorded EMG quality interval")
        kind = row["interval_type"]
        if kind == "dropout_gap":
            yield int(row["clock_epoch"]), float(row["end_s"])
        elif kind not in RAW_QUALITY_INTERVAL_TYPES:
            raise ValueError(f"Unexpected event in raw EMG quality intervals: {kind!r}")


def _samples(directory: Path, expected: int) -> Iterator[tuple[int, float, int, int]]:
    with (
        (directory / "emg.csv").open("rb") as wave,
        (directory / "emg_status.rle.csv").open(encoding="utf-8", newline="") as status,
    ):
        if wave.readline().partition(b",")[0] != b"timestamp":
            raise ValueError("Missing EMG timestamp column")
        for start, count, mask, epoch in iter_rle_status(status, expected):
            for index in range(start, start + count):
                line = wave.readline()
                if not line:
                    raise ValueError("Fewer emg.csv rows than the status sidecar")
                timestamp = float(line.partition(b",")[0])
                yield index, timestamp, mask, epoch
        if wave.readline():
            raise ValueError("More emg.csv rows than the status sidecar")


def _output_intervals(
    directory: Path,
    filter_epochs: list[dict],
    sample_rate_hz: int,
    expected_rows: int,
    raw_gaps: Iterator[tuple[int, float]],
    resampling_enabled: bool,
    resampling_epochs: list[dict],
) -> Iterator[tuple]:
    # P2 emits epochs in command order. The initial configuration applies from row zero.
    updates = (ep for ep in filter_epochs if ep.get("epoch_id", 0) > 0)
    update = next(updates, None)
    next_gap = next(raw_gaps, None)
    period = 1.0 / sample_rate_hz
    # emg.csv uses six decimal places. A one-microsecond rounding discrepancy on a
    # standardized grid must not split an interval. Passthrough also allows tick jitter.
    tolerance = 1.1e-6 if resampling_enabled else min(0.25 * period, 0.0002) + 1.1e-6
    active: dict[int, tuple[float, str]] = {}
    previous_time = None
    previous_epoch = 0
    previous_mask = 0
    for index, timestamp, mask, epoch in _samples(directory, expected_rows):
        if not math.isfinite(timestamp):
            raise ValueError("Nonfinite EMG stream timestamp")
        boundary = previous_time is None or epoch != previous_epoch
        if boundary:
            resampling_epochs.append(
                {"clock_epoch": epoch, "start_row": index, "origin_s": timestamp}
            )
        if previous_time is not None:
            elapsed = timestamp - previous_time
            boundary |= elapsed < 0 or elapsed > period + tolerance
        post_dropout = bool(previous_mask & int(BIT_DROPOUT_FILL))
        while next_gap is not None and next_gap <= (epoch, timestamp + 0.5e-6):
            post_dropout |= next_gap[0] == epoch
            next_gap = next(raw_gaps, None)
        # Several commands may arrive before the next output row. Only the last
        # configuration reaches that row; quality.json retains every command.
        hot_reload = None
        while update is not None and update["sample_seq_at_change"] == index:
            hot_reload = update
            update = next(updates, None)
        if hot_reload is not None:
            yield _interval_row(
                timestamp,
                timestamp,
                "filter_hot_reload",
                "info",
                "business_filter",
                "none",
                epoch,
                f"filter_epoch={hot_reload['epoch_id']}",
            )
        for bit, (kind, stage) in _OUTPUT_INTERVALS.items():
            restart = boundary or (bit == _WARMUP and (hot_reload is not None or post_dropout))
            if bit in active and (restart or not mask & bit):
                start, detail = active.pop(bit)
                end = timestamp
                if boundary:
                    end = previous_time + period
                    if timestamp >= previous_time:
                        end = min(end, timestamp)
                yield _interval_row(
                    start, end, kind, "degraded", stage, "none", previous_epoch, detail
                )
            if mask & bit and bit not in active:
                detail = ""
                if bit == _WARMUP:
                    if hot_reload is not None:
                        detail = "post_filter_hot_reload"
                    elif previous_time is None:
                        detail = "session_start"
                    elif epoch != previous_epoch:
                        detail = "post_epoch_break"
                    elif post_dropout:
                        detail = "post_dropout_rewarmup"
                active[bit] = (timestamp, detail)
        previous_time, previous_epoch, previous_mask = timestamp, epoch, mask

    # Validate any raw tail beyond the last output grid location.
    for _ in raw_gaps:
        pass
    for bit, (start, detail) in active.items():
        kind, stage = _OUTPUT_INTERVALS[bit]
        yield _interval_row(
            start, previous_time + period, kind, "degraded", stage, "none", previous_epoch, detail
        )


def finalize_quality_intervals(
    directory: Path,
    *,
    filter_epochs: list[dict],
    sample_rate_hz: int,
    expected_rows: int,
    raw_interval_bytes: int,
    raw_interval_count: int,
    resampling_enabled: bool,
    resampling_epochs: list[dict] | None = None,
) -> int:
    """Rebuild the derived suffix from disk. Keep the physical-event prefix intact on retry."""
    path = directory / _INTERVAL_FILE
    if not 0 <= raw_interval_bytes <= path.stat().st_size:
        raise ValueError("Incomplete EMG quality intervals file")
    count = raw_interval_count
    epochs: list[dict] = []
    with path.open("r+b") as raw_file:
        raw_file.truncate(raw_interval_bytes)
        try:
            with (
                path.open(encoding="utf-8", newline="") as source,
                path.open("a", encoding="utf-8", newline="") as target,
            ):
                writer = csv.writer(target, lineterminator="\n")
                rows = _output_intervals(
                    directory,
                    filter_epochs,
                    sample_rate_hz,
                    expected_rows,
                    _raw_gap_ends(source, raw_interval_count),
                    resampling_enabled,
                    epochs,
                )
                for row in rows:
                    writer.writerow(row)
                    count += 1
        except (OSError, ValueError, csv.Error):
            raw_file.truncate(raw_interval_bytes)
            raise
    if resampling_epochs is not None:
        resampling_epochs[:] = epochs
    return count
