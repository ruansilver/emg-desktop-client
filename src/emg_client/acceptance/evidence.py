"""Incremental evidence for manual hardware acceptance and offline rehearsals."""

from __future__ import annotations

import csv
import io
import json
import math
import platform
import sqlite3
import subprocess
import sys
import threading
import traceback
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path, PureWindowsPath
from typing import Any
from zipfile import BadZipFile, ZipFile

from emg_client.acceptance.resampling_review import (
    has_dual_stream_contract,
    inspect_dual_stream,
)
from emg_client.config.models import EmgConfig
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.storage.bundle_writer import compute_file_sha256
from emg_client.storage.sqlite_repo import DB_FILENAME
from emg_client.storage.upload_eligibility import evaluate_upload_eligibility


class AcceptanceFailure(RuntimeError):
    def __init__(self, outcome: str, message: str):
        super().__init__(message)
        self.outcome = outcome


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class EvidenceRun:
    def __init__(self, output_root: Path, mode: str, config: dict[str, Any]):
        self.path = output_root.resolve() / (
            datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        )
        self.path.mkdir(parents=True, exist_ok=False)
        self._lock = threading.RLock()
        self.report: dict[str, Any] = {
            "schema": "emg-ble-acceptance-v1",
            "mode": mode,
            "simulated": mode == "mock",
            "hardware_acceptance": "not_evaluated",
            "outcome": "running",
            "started_utc": datetime.now(UTC).isoformat(),
            "config": config,
            "phases": [],
            "errors": [],
            "cleanup": {},
            "artifacts": [],
            "platform_validation": "not_run",
        }
        self.save()
        repo = Path(__file__).resolve().parents[3]
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
        self.report["environment"] = {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "code_root": str(repo),
            "code_hash": git.stdout.strip(),
            "dirty_paths": dirty.stdout.splitlines(),
            "dependencies": {name: version(name) for name in ("bleak", "numpy", "PySide6")},
        }
        self.save()

    def save(self) -> None:
        with self._lock:
            write_json(self.path / "report.json", self.report)

    def event(self, event_name: str, mono_ns: int | None = None, **details: Any) -> None:
        with self._lock, (self.path / "timeline.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "event": event_name,
                        "host_mono_ns": host_monotonic_ns() if mono_ns is None else mono_ns,
                        "utc": datetime.now(UTC).isoformat(),
                        **details,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def error(self, exc: BaseException) -> None:
        error = {"type": type(exc).__name__, "message": str(exc)}
        self.report["errors"].append(error)
        self.event("error", **error)
        with (self.path / "errors.log").open("a", encoding="utf-8") as stream:
            traceback.print_exception(exc, file=stream)
        self.save()

    @contextmanager
    def phase(self, name: str):
        phase: dict[str, Any] = {"name": name, "outcome": "running"}
        self.report["phases"].append(phase)
        self.event("phase_started", name=name)
        self.save()
        try:
            yield phase
            phase["outcome"] = "completed"
        except BaseException as exc:
            phase["outcome"] = (
                "cancelled"
                if isinstance(exc, (KeyboardInterrupt, EOFError))
                else getattr(exc, "outcome", "error")
            )
            phase["error"] = str(exc)
            raise
        finally:
            self.event("phase_finished", name=name, outcome=phase["outcome"])
            self.save()

    def finish(self, outcome: str) -> None:
        self.report["outcome"] = outcome
        self.report["finished_utc"] = datetime.now(UTC).isoformat()
        self.save()


def _inspect_timestamps(bundle: ZipFile, name: str) -> dict[str, Any]:
    """Bounded row-by-row checks; empty event/hand streams remain valid observations."""
    previous = None
    rows = regressions = invalid = nonfinite = 0
    with bundle.open(name) as stream:
        for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")):
            rows += 1
            try:
                start = float(row["start"] if name == "events.csv" else row["timestamp"])
                end = float(row["end"]) if name == "events.csv" else start
                if not (math.isfinite(start) and math.isfinite(end)):
                    nonfinite += 1
                    continue
                regressions += int(previous is not None and start < previous)
                invalid += int(end < start)
                previous = start
            except (KeyError, ValueError, TypeError):
                invalid += 1
    return {"rows": rows, "regressions": regressions, "invalid_intervals_or_values": invalid,
            "nonfinite": nonfinite, "valid": not (regressions or invalid or nonfinite)}


_MODE_FILES = {
    "continuous": {"hand_landmarks.csv", "vision_timing.csv", "alignment_anchors.csv"},
    "discrete": {"events.csv", "events_timing.csv", "alignment_anchors.csv"},
    "emg_only": set(),
}


def _slot_accounting(quality: dict, written: int | None) -> dict:
    """Keep unknown hardware boundaries unknown, including Mock runs without device MARK."""
    stop = quality.get("emg_quality_metrics", {}).get("stop_command") or {}
    audit = quality.get("reorder_quality") or {}
    emitted = audit.get("emitted_samples")
    missing = audit.get("confirmed_missing_slots", 0)
    planned = stop.get("planned_slots_s")
    start = stop.get("mark_start_slot", 0)
    end = stop.get("mark_end_slot", stop.get("end_slot"))
    if end is not None and type(start) is int and type(end) is int:
        if "planned_slots_s" not in stop:
            planned = end - start
        valid_range = 0 <= start <= end and (
            planned is None or (type(planned) is int and planned == end - start)
        )
    else:
        valid_range = end is None and (
            planned is None or (type(planned) is int and planned >= 0)
        )
    measured = planned is not None and emitted is not None
    return {
        "planned_slots_s": planned,
        "emitted_samples_u": emitted,
        "raw_rows_w": written,
        "confirmed_missing_slots": missing,
        "s_u_w_equal": valid_range and planned == emitted == written if measured else None,
        # A fault-injection bundle may be internally consistent with *known* missing slots.
        # The product suite separately requires exact equality for steady-state BLE.
        "consistent": (
            valid_range
            and (emitted is None or emitted == written)
            and (not measured or (type(missing) is int and missing >= 0
                                  and planned == emitted + missing))
        ),
    }


def _timing_rows(bundle: ZipFile, quality: dict) -> tuple[int, bool]:
    """Count rows and rule out duplicates or preview leakage within one known stream."""
    stop = quality.get("emg_quality_metrics", {}).get("stop_command") or {}
    start = stop.get("mark_start_slot", 0)
    end = stop.get("mark_end_slot", stop.get("end_slot"))
    with bundle.open("emg_timing.csv") as stream:
        rows = csv.reader(io.TextIOWrapper(stream, encoding="utf-8"))
        header = next(rows, [])
        if type(stop.get("planned_slots_s")) is not int or type(end) is not int:
            # No device boundary (Mock) or several streams after a disconnect.
            return sum(1 for _ in rows), True
        if type(start) is not int or "slot" not in header:
            return sum(1 for _ in rows), False
        index = header.index("slot")
        previous = start - 1
        count = 0
        valid = True
        for row in rows:
            count += 1
            try:
                slot = int(row[index])
            except (ValueError, IndexError):
                valid = False
                continue
            valid &= previous < slot < end
            previous = slot
    return count, valid


def inspect_bundle(
    path: Path, *, expected_emg: EmgConfig | None = None,
) -> dict[str, Any]:
    """Stream CSV row counts; preserve diagnostic values without inventing hardware thresholds."""
    size, digest = compute_file_sha256(path)
    with ZipFile(path) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        quality = json.loads(bundle.read("quality.json"))
        files = bundle.namelist()
        names = set(files)
        dual_stream = has_dual_stream_contract(manifest, quality, names)
        alignment = quality.get("cross_stream_alignment", {})
        alignment_valid = (alignment.get("valid", not dual_stream) is True
                           and alignment.get("anchor_regressions", 0) == 0)
        mode = manifest["mode"]
        v12 = "1.2" in (manifest.get("schema_version"), quality.get("schema_version"))
        required = {"manifest.json", "quality.json", "emg.csv", "emg_raw.csv"}
        if v12:
            required.update({"emg_timing.csv", "emg_slot_gaps.csv", "emg_status.rle.csv",
                             "emg_quality_intervals.csv"})
            required.update(_MODE_FILES.get(mode, ()))
        elif mode != "emg_only":
            required.add("events.csv" if mode == "discrete" else "hand_landmarks.csv")
        counts = {}
        timing = {}
        for name in ("emg.csv", "emg_raw.csv", "hand_landmarks.csv", "events.csv"):
            if name in files:
                timing[name] = _inspect_timestamps(bundle, name)
        counts.update((name, item["rows"]) for name, item in timing.items())
        if "emg_timing.csv" in names:
            counts["emg_timing.csv"], slots_valid = _timing_rows(bundle, quality)
        slots = _slot_accounting(quality, counts.get("emg_raw.csv"))
        checks = {
            "timestamps_valid": all(item["valid"] for item in timing.values()),
            "final_alignment_valid": alignment_valid,
            "required_files": required <= names and len(names) == len(files),
            "flat_zip": all("/" not in name and "\\" not in name for name in files),
            "emg_row_counts_valid": all(
                counts.get(name, 0) > 0 and counts[name] == quality.get(field, counts[name])
                for name, field in (("emg.csv", "emg_rows_written"),
                                    ("emg_raw.csv", "emg_raw_rows_written"))
            ),
            "video_outside_zip": not any(
                name.lower().endswith((".avi", ".mkv", ".mp4")) for name in files
            ),
        }
        if v12:
            expected = evaluate_upload_eligibility(manifest, quality, size)
            descriptors = {item["path"] for item in manifest["files"]}
            checks["schema_version"] = (
                manifest.get("schema_version") == quality.get("schema_version") == "1.2"
            )
            checks["mode_files"] = (
                mode in _MODE_FILES and quality.get("mode") == mode
                and names & set.union(*_MODE_FILES.values()) == _MODE_FILES[mode]
                and descriptors == names - {"manifest.json"}
                and (alignment.get("method") == "bypassed_emg_only") == (mode == "emg_only")
            )
            checks["upload_eligibility"] = (
                expected.code != "bundle_corrupted"
                and manifest.get("upload_eligibility")
                == quality.get("upload_eligibility") == expected.code
                and all(manifest.get(key) == quality.get(key) for key in (
                    "is_simulated_session", "emg_source_kind", "vision_source_kind",
                    "tail_integrity",
                ))
            )
            checks["slot_accounting_valid"] = slots["consistent"]
        errors = {}
        if dual_stream or expected_emg is not None:
            dual_checks, errors = inspect_dual_stream(
                bundle, manifest, quality, counts, expected_emg,
            )
            checks.update(dual_checks)
    if "emg_timing.csv" in names:
        checks["timing_rows_equal"] = counts["emg_timing.csv"] == counts.get("emg_raw.csv")
        checks["timing_slots_valid"] = slots_valid
    return {
        "path": str(path.resolve()),
        "size_bytes": size,
        "sha256": digest,
        "manifest": manifest,
        "quality": quality,
        "slot_accounting": slots,
        "csv_rows": counts,
        "timestamp_checks": timing,
        "checks": checks,
        "check_errors": errors,
    }


def review_run(path: Path, *, already_inspected: set[str] | None = None) -> dict[str, Any]:
    """Read finalized data and available upload IDs without BLE, HTTP or credential access."""
    path = path.resolve()
    report_path = path / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    emg = report.get("product_config", {}).get("emg", {})
    expected_emg = EmgConfig(**emg) if "resampler" in emg else None

    sessions = path / "sessions"
    bundles = sorted(sessions.glob("*.zip"))
    artifacts = []
    for bundle in bundles:
        if already_inspected and str(bundle) in already_inspected:
            continue
        try:
            artifacts.append(inspect_bundle(bundle, expected_emg=expected_emg))
        except (BadZipFile, OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
            artifacts.append({
                "path": str(bundle),
                "checks": {"bundle_readable": False},
                "check_errors": {"bundle_readable": str(exc)},
            })
    recorded = {PureWindowsPath(item["path"]).name for item in report.get("artifacts", [])}
    for missing in sorted(recorded - {bundle.name for bundle in bundles}):
        artifacts.append({
            "path": str(sessions / missing),
            "checks": {"bundle_readable": False},
            "check_errors": {"bundle_readable": "Bundle listed in report.json is missing"},
        })
    result: dict[str, Any] = {
        "artifacts": artifacts,
        "upload_jobs": [],
        "cloud_mirrors": [],
        "platform_validation": "not_run",
    }
    db_path = path / "sessions" / DB_FILENAME
    if db_path.exists():
        with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            result["upload_jobs"] = [dict(row) for row in db.execute("SELECT * FROM upload_jobs")]
            result["cloud_mirrors"] = [
                dict(row) for row in db.execute("SELECT * FROM cloud_experiment_mirror")
            ]
            if result["upload_jobs"]:
                result["platform_validation"] = "upload_records_available_replay_needs_observation"
    return result
