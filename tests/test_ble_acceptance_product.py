"""S024 offline product acceptance, including DEC-010 and EXP-06 instrumentation."""

import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from emg_client.acceptance.cli import build_parser
from emg_client.acceptance.evidence import _slot_accounting, _timing_rows, inspect_bundle
from emg_client.acceptance.product import (
    _ble_preserved,
    _cpu_percent,
    _cpu_seconds,
    _device_stats_clean,
)


def test_product_options_preserve_default_and_allow_long_sessions():
    parser = build_parser()
    assert parser.parse_args([]).product_modes == "continuous_and_discrete"
    for seconds in ("0.5", "1800", "3600"):
        assert parser.parse_args(["--product-seconds", seconds]).product_seconds == float(seconds)
    for invalid in ("0", "-1", "3601", "inf", "nan"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--product-seconds", invalid])


def test_preview_notifications_can_remain_pending_only_after_mark_completed():
    before = {"overflow": 2, "discarded": 1}
    after = {**before, "pending": 5}
    complete = {"mark_drain_completed": True}
    assert _ble_preserved(before, after, complete, keep_preview=True)
    assert not _ble_preserved(before, after, {}, keep_preview=True)
    assert not _ble_preserved(before, after, complete, keep_preview=False)
    assert _ble_preserved(before, {**after, "pending": 0}, {}, keep_preview=False)
    for key in before:
        assert not _ble_preserved(before, {**after, key: 9}, complete, keep_preview=True)


def test_cpu_counter_linux_comm_and_unavailable_pid(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    data = b"42 (a ) b) R " + b"0 " * 10 + b"20 10"
    monkeypatch.setattr(Path, "read_bytes", lambda _: data)
    monkeypatch.setattr(os, "sysconf", lambda _: 100, raising=False)
    assert _cpu_seconds(-1) == 0.3
    monkeypatch.setattr(sys, "platform", "win32")
    assert _cpu_seconds(-1) is None
    assert _cpu_percent({"a": 2, "b": None}, {"a": 5, "b": None}, 2) == {
        "a": 150, "b": None,
    }


def test_device_snapshot_and_ledger_checks_fail_closed():
    stats = {f"page{i}": {"snapshot_id": 1} for i in range(3)}
    command = {
        "end_slot": 50, "device_stats_start": stats, "device_stats_end": stats,
        "delta_missed": 0, "delta_spi_err": 0, "delta_ring_drop": 0,
        "delta_tx_drop": 0, "delta_timing_anomaly": 0,
    }
    assert _device_stats_clean(command)
    assert not _device_stats_clean({**command, "delta_ring_drop": 1})
    assert not _device_stats_clean({**command, "device_stats_end": {"page0": {}}})
    fresh = {**command, "planned_slots_s": 50, "device_stats_start": None,
             "device_stats_end": {**stats, "page0": {"total_sched_slots": 50}}}
    assert _device_stats_clean(fresh)
    assert not _device_stats_clean({**fresh, "mark_start_slot": 0})
    assert not _device_stats_clean({**fresh, "end_slot": 49})
    quality = {"emg_quality_metrics": {"stop_command": command},
               "reorder_quality": {"emitted_samples": 50}}
    assert _slot_accounting(quality, 50)["s_u_w_equal"]
    assert not _slot_accounting(quality, 49)["consistent"]
    command.pop("end_slot")
    command.update(mark_start_slot=20, mark_end_slot=70, planned_slots_s=50)
    assert _slot_accounting(quality, 50)["s_u_w_equal"]
    command.update(mark_end_slot=71)
    assert not _slot_accounting(quality, 50)["consistent"]
    command.update(planned_slots_s=51)
    assert not _slot_accounting(quality, 50)["consistent"]
    quality["reorder_quality"]["confirmed_missing_slots"] = 1
    audit = _slot_accounting(quality, 50)
    assert audit["consistent"] and not audit["s_u_w_equal"]
    command.update(planned_slots_s=None)
    assert _slot_accounting(quality, 50)["s_u_w_equal"] is None


@pytest.mark.parametrize("slots,valid", [([7, 8], True), ([7, 7], False), ([7, 9], False)])
def test_timing_rejects_duplicates_and_out_of_range_at_equal_counts(tmp_path, slots, valid):
    command = {"mark_start_slot": 7, "mark_end_slot": 9, "planned_slots_s": 2}
    path = tmp_path / "timing.zip"
    with ZipFile(path, "w") as dest:
        dest.writestr("emg_timing.csv", "slot\n" + "".join(f"{slot}\n" for slot in slots))
    with ZipFile(path) as bundle:
        quality = {"emg_quality_metrics": {"stop_command": command}}
        assert _timing_rows(bundle, quality) == (2, valid)


def test_mock_all_modes_product_telemetry_and_bundle_checks(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/ble_acceptance.py"
    result = subprocess.run([
        sys.executable, str(script), "--mode", "mock", "--suite", "product",
        "--close-after-product", "--product-modes", "all", "--sample-rate", "500",
        "--product-seconds", "1.2", "--vision-resolution", "720p",
        "--waveform-profile", "three_layer", "--output-root", str(tmp_path),
    ], env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, capture_output=True, text=True,
        timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    (path,) = tmp_path.glob("*/report.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["cleanup"]["workers"] == {"P2-EMG": 0, "P3-VISION": 0, "P4-STORAGE": 0}
    assert isinstance(report["cleanup"]["shutdown_elapsed_s"], float)
    assert report["cleanup"]["shutdown_elapsed_s"] >= 0.0
    assert report["waveform"]["layers"] == ["raw_arrival", "unfiltered_grid", "filtered"]
    vision = report["product_config"]["vision"]
    assert (vision["width"], vision["height"], vision["target_fps"]) == (1280, 720, 30)
    modes = ["continuous", "discrete", "discrete", "emg_only"]
    phases = [p for p in report["phases"] if "runtime_samples" in p]
    for phase, artifact, mode in zip(phases, report["artifacts"], modes, strict=True):
        assert phase["collection_mode"] == artifact["manifest"]["mode"] == mode
        assert artifact["manifest"]["hardware_sample_rate_hz"] == 500
        assert all(artifact["checks"].values())
        if mode != "discrete":
            assert phase["stopped_by_timer"] and artifact["checks"]["duration_reached"]
        assert artifact["slot_accounting"]["s_u_w_equal"] is None
        assert artifact["manifest"]["upload_eligibility"] == (
            "local_only_emg_only" if mode == "emg_only" else "local_only_simulated"
        )
        assert phase["dequeue_lag_ms"] is None  # No BLE callbacks in the regular Mock source.
        assert phase["runtime_samples"] and phase["display_age_ms"]["count"] > 0
        assert set(phase["cpu_percent"]) == (
            {"P1-GUI", "P2-EMG", "P4-STORAGE"} | ({"P3-VISION"} if mode != "emg_only" else set())
        )
    # Re-evaluate the actual archive rather than trusting either of its declared gates.
    damaged = tmp_path / "bad-emg-only.zip"
    with ZipFile(report["artifacts"][-1]["path"]) as source, ZipFile(damaged, "w") as dest:
        for member in source.namelist():
            body = source.read(member)
            if member in ("manifest.json", "quality.json"):
                metadata = json.loads(body)
                metadata["upload_eligibility"] = "eligible"
                if member == "quality.json":
                    metadata["emg_quality_metrics"]["stop_command"] = {
                        "planned_slots_s": metadata["emg_raw_rows_written"] + 1,
                    }
                body = json.dumps(metadata).encode()
            dest.writestr(member, body)
        dest.writestr("hand_landmarks.csv", "timestamp\n")
    checks = inspect_bundle(damaged)["checks"]
    assert not any(checks[key] for key in (
        "slot_accounting_valid", "mode_files", "upload_eligibility",
    ))
