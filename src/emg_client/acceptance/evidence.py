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
        required = {"manifest.json", "quality.json", "emg.csv", "emg_raw.csv"}
        if "emg_timing.csv" in files:
            required.add("emg_timing.csv")
        required.add("events.csv" if manifest["mode"] == "discrete" else "hand_landmarks.csv")
        counts = {}
        timing = {}
        for name in ("emg.csv", "emg_raw.csv", "hand_landmarks.csv", "events.csv"):
            if name in files:
                timing[name] = _inspect_timestamps(bundle, name)
        counts.update((name, item["rows"]) for name, item in timing.items())
        for name in (required & names) - counts.keys():
            if name.endswith(".csv"):
                with bundle.open(name) as stream:
                    counts[name] = sum(1 for _ in csv.DictReader(
                        io.TextIOWrapper(stream, encoding="utf-8")
                    ))
        checks = {
            "timestamps_valid": all(item["valid"] for item in timing.values()),
            "final_alignment_valid": alignment_valid,
            "required_files": required <= names and len(names) == len(files),
            "flat_zip": all("/" not in name for name in files),
            "emg_row_counts_valid": all(
                counts.get(name, 0) > 0 and counts[name] == quality.get(field, counts[name])
                for name, field in (("emg.csv", "emg_rows_written"),
                                    ("emg_raw.csv", "emg_raw_rows_written"))
            ),
            "video_outside_zip": not any(
                name.lower().endswith((".avi", ".mkv", ".mp4")) for name in files
            ),
        }
        errors = {}
        if dual_stream or expected_emg is not None:
            dual_checks, errors = inspect_dual_stream(
                bundle, manifest, quality, counts, expected_emg,
            )
            checks.update(dual_checks)
    if "emg_timing.csv" in names:
        checks["timing_rows_equal"] = counts["emg_timing.csv"] == counts.get("emg_raw.csv")
    return {
        "path": str(path.resolve()),
        "size_bytes": size,
        "sha256": digest,
        "manifest": manifest,
        "quality": quality,
        "csv_rows": counts,
        "timestamp_checks": timing,
        "checks": checks,
        "check_errors": errors,
    }


def review_run(path: Path) -> dict[str, Any]:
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
