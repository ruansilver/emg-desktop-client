"""Disk-backed single-segment joint session alignment (1.2.1 ED-010 / DEC-019 / DEC-025)."""

from __future__ import annotations

import csv
import json
import math
import sqlite3
import struct
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from emg_client.vision.contracts import HAND_LANDMARK_CSV_COLUMNS
from emg_client.vision.discrete_gesture import DiscreteDetectionStatus
from emg_client.vision.time_alignment import (
    ClockProbeRecord,
    fit_single_segment_joint_alignment,
)

ANCHOR_COLUMNS = (
    "kind",
    "host_mono_ns",
    "device_us",
    "rtt_us",
    "stream_seconds",
    "sample_seq",
)
VISION_COLUMNS = ("row", "arrival", "seq", "host_mono_ns", "source_seconds", "timestamp", "mapping")
EVENT_COLUMNS = (
    "row",
    "arrival",
    "trial_no",
    "detection_status",
    "onset_host_mono_ns",
    "offset_host_mono_ns",
    "source_start",
    "source_end",
    "start",
    "end",
    "start_mapping",
    "end_mapping",
    "source_event",
)
TIMING_COLUMNS = {
    "alignment_anchors.csv": ANCHOR_COLUMNS,
    "vision_timing.csv": VISION_COLUMNS,
    "events_timing.csv": EVENT_COLUMNS,
}
_DOUBLE = struct.Struct("<d")
_LANDMARK_FRAME = struct.Struct(f"<{len(HAND_LANDMARK_CSV_COLUMNS)}d")
_LANDMARK_COORDINATES = struct.Struct(f"<{len(HAND_LANDMARK_CSV_COLUMNS) - 1}d")
_LANDMARK_HEADER = ",".join(HAND_LANDMARK_CSV_COLUMNS) + "\n"
_LANDMARK_ROW = ",".join(["%.6f"] * len(HAND_LANDMARK_CSV_COLUMNS)) + "\n"
_ANCHORS_BY_HOST = "SELECT host, seconds, seq, device_us FROM anchors ORDER BY host"
_PROBES_BY_ID = (
    "SELECT txn_id, t1_host_ns, t2_dev_us, t3_dev_us, t4_host_ns, "
    "conn_gen, boot_id, stream_origin_s FROM clock_probes ORDER BY id"
)
_COMPRESSED_FRAME_THRESHOLD_S = 0.001

Anchor = tuple[int, float, int | None] | tuple[int, float, int | None, int | None]
StagedFrame = tuple[int, int, float, bytes, bool]


def _coerce_clock_probe(item: Any) -> ClockProbeRecord:
    if isinstance(item, ClockProbeRecord):
        return item
    if isinstance(item, dict):
        return ClockProbeRecord(
            txn_id=int(item["txn_id"]),
            t1_host_ns=int(item["t1_host_ns"]),
            t2_dev_us=int(item["t2_dev_us"]),
            t3_dev_us=int(item["t3_dev_us"]),
            t4_host_ns=int(item["t4_host_ns"]),
            conn_gen=int(item.get("conn_gen", 0)),
            boot_id=int(item.get("boot_id", 0)),
            stream_origin_s=(
                float(item["stream_origin_s"])
                if item.get("stream_origin_s") is not None
                else None
            ),
        )
    return ClockProbeRecord(
        txn_id=int(item.txn_id),
        t1_host_ns=int(item.t1_host_ns),
        t2_dev_us=int(item.t2_dev_us),
        t3_dev_us=int(item.t3_dev_us),
        t4_host_ns=int(item.t4_host_ns),
        conn_gen=int(getattr(item, "conn_gen", 0)),
        boot_id=int(getattr(item, "boot_id", 0)),
        stream_origin_s=(
            float(item.stream_origin_s)
            if getattr(item, "stream_origin_s", None) is not None
            else None
        ),
    )


class FinalAlignmentSpool:
    """One writer, bounded SQLite cache, single-segment joint fit and streamed final output.

    1.2.1 rules:
    - A shared FAD3 notification host timestamp represents its **last** sample (highest
      sequence) to eliminate variable-length packetization latency (06 §2.1).
    - Seed anchors have NULL sequence and are superseded by observed session samples.
    - `emg_only` mode completely bypasses cross-stream sync and never creates `alignment.sqlite3`.
    - Discrete `events.csv` strictly includes only `detection_status == "detected"` trials
      with finite `end > start`; all trials remain preserved in `events_timing.csv` (DEC-028).
    """

    def __init__(self, directory: Path, *, mode: str = "continuous") -> None:
        self._mode = str(mode).strip().lower()
        self.path = directory / "alignment.sqlite3"
        self.db: sqlite3.Connection | None = None
        if self._mode == "emg_only":
            return
        self.db = sqlite3.connect(self.path)
        self.db.executescript("""
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=-2048;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE anchors(
                host INTEGER PRIMARY KEY,
                seconds REAL NOT NULL,
                seq INTEGER,
                device_us INTEGER
            );
            CREATE TABLE clock_probes(
                id INTEGER PRIMARY KEY,
                txn_id INTEGER NOT NULL,
                t1_host_ns INTEGER NOT NULL,
                t2_dev_us INTEGER NOT NULL,
                t3_dev_us INTEGER NOT NULL,
                t4_host_ns INTEGER NOT NULL,
                conn_gen INTEGER NOT NULL DEFAULT 0,
                boot_id INTEGER NOT NULL DEFAULT 0,
                stream_origin_s REAL
            );
            CREATE TABLE frames(id INTEGER PRIMARY KEY, host INTEGER, seq INTEGER,
                                seconds REAL, payload BLOB, align INTEGER);
            CREATE INDEX frames_capture ON frames(host, seq, id);
            CREATE TABLE events(id INTEGER PRIMARY KEY, host INTEGER, offset_host INTEGER,
                                payload TEXT, included INTEGER, align INTEGER);
            CREATE INDEX events_capture ON events(host, id);
        """)

    @property
    def bypassed(self) -> bool:
        return self.db is None

    def anchors(self, rows: Iterable[Anchor]) -> None:
        if self.db is None:
            return

        def validated_rows():
            for row in rows:
                if len(row) == 3:
                    host, seconds, seq = row
                    device_us = None
                elif len(row) == 4:
                    host, seconds, seq, device_us = row
                else:
                    raise ValueError("Anchor tuple must have 3 or 4 elements")
                if host < 0 or not math.isfinite(seconds):
                    raise ValueError("Invalid EMG alignment anchor")
                yield host, seconds, seq, device_us

        # Same FAD3 packet shares one host receive timestamp; retain the LAST sample
        # (highest seq) to remove variable packetization wait (06 §2.1).
        self.db.executemany(
            """
            INSERT INTO anchors VALUES (?, ?, ?, ?)
            ON CONFLICT(host) DO UPDATE SET
                seconds=excluded.seconds,
                seq=excluded.seq,
                device_us=excluded.device_us
            WHERE anchors.seq IS NULL
               OR (excluded.seq IS NOT NULL AND excluded.seq > anchors.seq)
            """,
            validated_rows(),
        )

    def clock_probe(self, probe: Any) -> None:
        self.clock_probes((probe,))

    def clock_probes(self, probes: Iterable[Any]) -> None:
        if self.db is None:
            return

        def normalized():
            for item in probes:
                rec = _coerce_clock_probe(item)
                yield (
                    rec.txn_id,
                    rec.t1_host_ns,
                    rec.t2_dev_us,
                    rec.t3_dev_us,
                    rec.t4_host_ns,
                    rec.conn_gen,
                    rec.boot_id,
                    rec.stream_origin_s,
                )

        self.db.executemany(
            """
            INSERT INTO clock_probes(
                txn_id, t1_host_ns, t2_dev_us, t3_dev_us, t4_host_ns,
                conn_gen, boot_id, stream_origin_s
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            normalized(),
        )

    @staticmethod
    def pack_frame(
        host: int, seq: int, source: float, provisional: float, landmarks: np.ndarray, align: bool,
    ) -> StagedFrame:
        # Recovery needs the provisional timestamp bit for bit, including -0.0 and NaN.
        payload = _DOUBLE.pack(provisional) + np.asarray(landmarks, dtype="<f8").tobytes()
        return host, seq, source, payload, align

    def frames(self, rows: Iterable[StagedFrame]) -> None:
        if self.db is None:
            return
        # Keep a retry from appending the successful prefix of a failed batch again.
        self.db.execute("SAVEPOINT frame_batch")
        try:
            self.db.executemany("INSERT INTO frames VALUES (NULL, ?, ?, ?, ?, ?)", rows)
            self.db.execute("RELEASE frame_batch")
        except Exception:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK TO frame_batch")
                self.db.execute("RELEASE frame_batch")
            raise

    def event(self, event: dict, included: bool, align: bool) -> None:
        if self.db is None:
            return
        host = event["onset_host_mono_ns"]
        if host is None:
            host = event["window_start_host_mono_ns"]
        payload = json.dumps(event, ensure_ascii=False)
        self.db.execute(
            "INSERT INTO events VALUES (NULL, ?, ?, ?, ?, ?)",
            (host, event["offset_host_mono_ns"], payload, bool(included), bool(align)),
        )

    def clear_frames(self) -> None:
        if self.db is None:
            return
        self.db.execute("DELETE FROM frames")

    def flush(self) -> None:
        if self.db is None:
            return
        self.db.commit()

    def close(self, *, remove: bool = False) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
        if remove:
            self.path.unlink(missing_ok=True)

    def write_recovery_frames(self, directory: Path) -> None:
        """Materialize accepted frames in arrival order with their provisional timestamps."""
        if self.db is None:
            return
        path = directory / "hand_landmarks.csv"
        pending = path.with_suffix(".csv.partial")
        with pending.open("w", encoding="utf-8") as out:
            out.write(_LANDMARK_HEADER)
            for (payload,) in self.db.execute("SELECT payload FROM frames ORDER BY id"):
                out.write(_LANDMARK_ROW % _LANDMARK_FRAME.unpack(payload))
        pending.replace(path)

    @staticmethod
    def bypassed_quality_summary() -> dict[str, Any]:
        return {
            "method": "bypassed_emg_only",
            "anchor_policy": "bypassed_emg_only",
            "a_hat": 1.0,
            "a_raw": 1.0,
            "b_hat": None,
            "b_env": None,
            "slope_ppm": 0.0,
            "slope_clamped": False,
            "alignment_confidence": "not_applicable",
            "anchors": 0,
            "envelope_points": 0,
            "clock_probes": 0,
            "selected_clock_probes": 0,
            "rejected_clock_probes": 0,
            "anchor_regressions": 0,
            "rtt_min_ms": None,
            "asymmetry_bound_ms": None,
            "d0_down_ms": None,
            "mad_env_ms": None,
            "timestamp_regressions": 0,
            "nonfinite_timestamps": 0,
            "invalid_intervals": 0,
            "reordered_frames": 0,
            "compressed_frames_lt_1ms": 0,
            "complete_detected_trials": 0,
            "total_discrete_trials": 0,
            "discrete_status_counts": {},
            "mapping_counts": {},
            "sidecar_rows": {},
            "valid": True,
        }

    def finalize(self, directory: Path, mode: str) -> dict[str, Any]:
        """Materialize final CSVs with single-segment joint alignment (O(1) SQL queries).

        Invalid time axes are retained and flagged, never clamped to fabricate validity.
        """
        clean_mode = str(mode).strip().lower()
        if clean_mode == "emg_only" or self.db is None:
            return self.bypassed_quality_summary()

        self.flush()
        anchor_rows = list(self.db.execute(_ANCHORS_BY_HOST))
        probe_rows = [
            ClockProbeRecord(
                txn_id=int(row[0]),
                t1_host_ns=int(row[1]),
                t2_dev_us=int(row[2]),
                t3_dev_us=int(row[3]),
                t4_host_ns=int(row[4]),
                conn_gen=int(row[5]),
                boot_id=int(row[6]),
                stream_origin_s=float(row[7]) if row[7] is not None else None,
            )
            for row in self.db.execute(_PROBES_BY_ID)
        ]

        fit = fit_single_segment_joint_alignment(anchor_rows, probe_rows)

        counts = Counter(
            {
                "alignment_anchors.csv": 0,
                "vision_timing.csv" if clean_mode == "continuous" else "events_timing.csv": 0,
            }
        )
        mappings: Counter[str] = Counter()

        # Write unified alignment_anchors.csv combining FAD3 last-sample anchors and CLOCK_PROBEs.
        csv_obs: list[tuple[int, tuple[str, int, Any, Any, str, Any]]] = []
        for host, seconds, seq, device_us in anchor_rows:
            dev_us_val = "" if device_us is None else int(device_us)
            seq_val = "" if seq is None else int(seq)
            csv_obs.append(
                (
                    int(host),
                    ("fad3_last_env", int(host), dev_us_val, "", format(seconds, ".17g"), seq_val),
                )
            )
        for p in probe_rows:
            mid_host = (p.t1_host_ns + p.t4_host_ns) // 2
            mid_dev_us = (p.t2_dev_us + p.t3_dev_us) // 2
            origin = p.stream_origin_s if p.stream_origin_s is not None else fit.stream_origin_s
            mid_stream_s = 0.5 * ((p.t2_dev_us + p.t3_dev_us) * 1e-6) - origin
            rtt_us = ((p.t4_host_ns - p.t1_host_ns) * 1e-3) - (p.t3_dev_us - p.t2_dev_us)
            csv_obs.append(
                (
                    mid_host,
                    (
                        "clock_probe",
                        mid_host,
                        mid_dev_us,
                        f"{rtt_us:.3f}",
                        format(mid_stream_s, ".17g"),
                        p.txn_id,
                    ),
                )
            )
        csv_obs.sort(key=lambda item: item[0])

        with (directory / "alignment_anchors.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(ANCHOR_COLUMNS)
            for _sort_key, row_vals in csv_obs:
                writer.writerow(row_vals)
                counts["alignment_anchors.csv"] += 1

        timestamp_regressions = 0
        nonfinite = 0
        reordered = 0
        invalid_intervals = 0
        compressed_frames_lt_1ms = 0
        complete_detected_trials = 0
        status_counts: Counter[str] = Counter()
        previous: float | None = None

        if clean_mode == "continuous":
            with (
                (directory / "hand_landmarks.csv").open("w", encoding="utf-8", newline="") as out,
                (directory / "vision_timing.csv").open("w", encoding="utf-8", newline="") as side,
            ):
                out.write(_LANDMARK_HEADER)
                provenance = csv.writer(side)
                provenance.writerow(VISION_COLUMNS)
                for row, (arrival, host, seq, source, payload, align) in enumerate(
                    self.db.execute("SELECT * FROM frames ORDER BY host, seq, id"), 1
                ):
                    fallback = math.nan if source is None else float(source)
                    stamp, mapping = fit.map_host_ns(host, fallback, bool(align))
                    if previous is not None and math.isfinite(previous) and math.isfinite(stamp):
                        if stamp < previous:
                            timestamp_regressions += 1
                        elif (stamp - previous) < _COMPRESSED_FRAME_THRESHOLD_S:
                            compressed_frames_lt_1ms += 1
                    nonfinite += int(not math.isfinite(stamp))
                    previous = stamp
                    reordered += int(arrival != row)
                    coordinates = _LANDMARK_COORDINATES.unpack_from(payload, _DOUBLE.size)
                    out.write(_LANDMARK_ROW % ((stamp,) + coordinates))
                    provenance.writerow((row, arrival, seq, host, source, stamp, mapping))
                    mappings[mapping] += 1
                    counts["vision_timing.csv"] += 1
        else:
            with (
                (directory / "events.csv").open("w", encoding="utf-8", newline="") as out,
                (directory / "events_timing.csv").open("w", encoding="utf-8", newline="") as side,
            ):
                writer, provenance = csv.writer(out), csv.writer(side)
                writer.writerow(("start", "end", "name", "kind"))
                provenance.writerow(EVENT_COLUMNS)
                row = 0
                for arrival, payload, included, align in self.db.execute(
                    "SELECT id, payload, included, align FROM events ORDER BY host, id"
                ):
                    event = json.loads(payload)
                    status = str(event.get("detection_status", ""))
                    status_counts[status] += 1

                    align_flag = bool(align)
                    start, start_map = fit.map_host_ns(
                        event.get("onset_host_mono_ns"), float(event["start"]), align_flag
                    )
                    end, end_map = fit.map_host_ns(
                        event.get("offset_host_mono_ns"), float(event["end"]), align_flag
                    )

                    # 1.2.1 (DEC-028 / P0-3): events.csv strictly contains only complete
                    # 'detected' trials with finite end > start.
                    is_complete_detected = (
                        bool(included) and status == DiscreteDetectionStatus.DETECTED.value
                    )
                    written_row_idx: int | str = ""
                    if is_complete_detected:
                        finite_pair = math.isfinite(start) and math.isfinite(end)
                        if not finite_pair:
                            nonfinite += 1
                        elif end <= start:
                            invalid_intervals += 1
                        else:
                            row += 1
                            complete_detected_trials += 1
                            written_row_idx = row
                            if previous is not None and start < previous:
                                timestamp_regressions += 1
                            previous = start
                            writer.writerow(
                                (f"{start:.6f}", f"{end:.6f}", event["name"], event["kind"])
                            )
                            mappings[start_map] += 1
                            mappings[end_map] += 1

                    provenance.writerow(
                        (
                            written_row_idx,
                            arrival,
                            event["trial_no"],
                            status,
                            event.get("onset_host_mono_ns"),
                            event.get("offset_host_mono_ns"),
                            event["start"],
                            event["end"],
                            start,
                            end,
                            start_map,
                            end_map,
                            payload,
                        )
                    )
                    counts["events_timing.csv"] += 1

        quality = fit.to_quality_dict()
        quality.update(
            {
                "timestamp_regressions": timestamp_regressions,
                "nonfinite_timestamps": nonfinite,
                "invalid_intervals": invalid_intervals,
                "reordered_frames": reordered,
                "compressed_frames_lt_1ms": compressed_frames_lt_1ms,
                "complete_detected_trials": complete_detected_trials,
                "total_discrete_trials": counts["events_timing.csv"],
                "discrete_status_counts": dict(status_counts),
                "mapping_counts": dict(mappings),
                "sidecar_rows": dict(counts),
                "valid": not (
                    fit.anchor_regressions
                    or timestamp_regressions
                    or nonfinite
                    or invalid_intervals
                ),
            }
        )
        return quality
