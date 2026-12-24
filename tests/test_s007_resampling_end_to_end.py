"""GUI/spawn regression with real desktop ZIP outputs.

Set EMG_S007_SOAK_SECONDS=300 and select 2000-to-1000 for five-minute runs.
Use pytest --basetemp to place the captured bundles in a known directory.
"""
from __future__ import annotations

import csv
import io
import json
import multiprocessing as mp
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from emg_client.acceptance.evidence import inspect_bundle
from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ProcessRole, StatusEventType
from emg_client.emg.contracts import BleConstants
from emg_client.emg.mock_source import DEFAULT_MOCK_DEVICE_ID, MockEmgSource
from emg_client.emg.parser import v5_next_stream_id
from emg_client.emg.quality_status import iter_rle_status
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.processes import supervisor as supervisor_module
from emg_client.processes.supervisor import ProcessSupervisor
from emg_client.processes.workers import worker_entrypoint

BITS = ("direct_interpolated", "fir_interp_influenced", "iir_interp_influenced",
        "dropout_fill", "filter_warmup", "rate_degraded", "after_epoch_break")


class _InterruptedMock(MockEmgSource):
    """Exercise real FAD3 input with two losses and a clock reconnect."""

    def start_stream(self) -> None:
        super().start_stream()
        self._gaps = iter(((0.25, 0.002), (0.50, 0.025), (0.75, None)))
        self._next_gap = next(self._gaps, None)

    def read_batch(self, timeout_s: float = 0.05):
        if self._next_gap and self._paced_samples >= self.sample_rate_hz * self._next_gap[0]:
            _, duration = self._next_gap
            self._next_gap = next(self._gaps, None)
            if duration is None:
                self.inject_stall(1.10)
                self._stream_id = v5_next_stream_id(self._stream_id)
                self._device_slot_cursor = 0
                self._next_packet_seq = 0
                self.parser.begin_clock_epoch("mock_reconnect")
            else:
                skipped = round(duration * self.sample_rate_hz)
                self.inject_sequence_jump(skip_samples=skipped)
                self._paced_samples += skipped
        return super().read_batch(timeout_s)


def _interrupted_mock_worker(role, *args):
    if role != ProcessRole.P2_EMG.value:
        return worker_entrypoint(role, *args)

    from emg_client.processes import p2_emg

    def make_source(config, *, ble_adapter=None, realtime_pacing=True,
                    segments_per_packet=BleConstants.FAD3_DEFAULT_MAX_N, ble_transport=None):
        assert config.source_kind == "mock"
        return _InterruptedMock(
            device_id=config.target_device_id or DEFAULT_MOCK_DEVICE_ID,
            sample_rate_hz=config.sample_rate_hz,
            tick_unit=config.tick_unit,
            ble_adapter=ble_adapter,
            realtime_pacing=realtime_pacing,
            segments_per_packet=segments_per_packet,
        )

    with patch.object(p2_emg, "build_emg_source_from_config", make_source):
        return worker_entrypoint(role, *args)


def _wait(check: Callable[[], bool], timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "Timed out waiting for workbench state"
        QTest.qWait(25)


def _numeric_csv(bundle, name, usecols, dtype=np.float64):
    with bundle.open(name) as stream:
        return np.loadtxt(stream, delimiter=",", skiprows=1, usecols=usecols, dtype=dtype)


def _read_rows(bundle, name):
    with io.TextIOWrapper(bundle.open(name), encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _assert_bracket_alignment(anchors, rows, host_key, time_key, mapping_key):
    bracketed = [row for row in rows if row[mapping_key] in ("exact", "bracket")]
    assert bracketed
    hosts = np.array([int(row[host_key]) for row in bracketed], dtype=np.int64)
    timestamps = np.array([float(row[time_key]) for row in bracketed])
    # Subtract the host origin before converting nanoseconds to float.
    origin = anchors["host"][0]
    expected = np.interp(hosts - origin, anchors["host"] - origin, anchors["seconds"])
    np.testing.assert_allclose(timestamps, expected, rtol=0, atol=1e-9)


def _verify_bundle(path, mode, hardware, target, terminal):
    with ZipFile(path) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        quality = json.loads(bundle.read("quality.json"))
        assert manifest["mode"] == mode
        assert manifest["hardware_sample_rate_hz"] == hardware
        assert manifest["sample_rate_hz"] == target
        assert manifest["time_grid_semantics"] == "piecewise_uniform_across_clock_epochs"

        raw_time = _numeric_csv(bundle, "emg_raw.csv", 0)
        timing_rows = _read_rows(bundle, "emg_timing.csv")
        timing = np.array(
            [
                (
                    int(r["seq"]),
                    int(r["host_mono_ns"]),
                    int(r["clock_epoch"]),
                    float(r["stream_seconds"]),
                )
                for r in timing_rows
            ],
            dtype=[("seq", "i8"), ("host", "i8"), ("epoch", "i8"), ("seconds", "f8")],
        )
        np.testing.assert_allclose(raw_time, timing["seconds"], rtol=0, atol=5.1e-7)
        np.testing.assert_array_equal(np.diff(timing["seq"]), 1)
        raw_breaks = np.diff(timing["epoch"]) != 0
        assert np.count_nonzero(raw_breaks) == 1
        raw_steps = np.diff(timing["seconds"])[~raw_breaks]
        assert np.count_nonzero(abs(raw_steps - (0.002 + 1 / hardware)) < 1e-4) >= 1
        assert np.count_nonzero(abs(raw_steps - (0.025 + 1 / hardware)) < 1e-4) >= 1

        standard = _numeric_csv(bundle, "emg.csv", tuple(range(17)))
        timestamps = standard[:, 0]
        with io.TextIOWrapper(bundle.open("emg_status.rle.csv"), encoding="utf-8") as sidecar:
            runs = np.array(list(iter_rle_status(sidecar, len(timestamps))), dtype=np.int64)
        masks = np.repeat(runs[:, 2].astype(np.uint8), runs[:, 1])
        epochs = np.repeat(runs[:, 3], runs[:, 1])
        breaks = np.diff(epochs) != 0
        assert np.count_nonzero(breaks) == 1
        steps = np.diff(timestamps)
        assert steps[breaks][0] >= 1
        np.testing.assert_allclose(steps[~breaks], 1 / target, rtol=0, atol=1.1e-6)
        assert abs(timestamps[-1] - raw_time[-1]) < 1 / target + 1.1e-6
        np.testing.assert_array_equal(np.flatnonzero(masks & 0x40), np.flatnonzero(breaks) + 1)
        np.testing.assert_array_equal(standard[(masks & 0x08) != 0, 1:], 0.0)
        counts = {name: int(np.count_nonzero(masks & (1 << i))) for i, name in enumerate(BITS)}
        counts["native_clean"] = int(np.count_nonzero(masks == 0))
        assert counts["direct_interpolated"] > 0
        assert (counts["fir_interp_influenced"] > 0) == (hardware != target)
        assert counts["iir_interp_influenced"] > 0
        assert counts["dropout_fill"] > 0
        assert counts["filter_warmup"] > 0
        audit = quality["resampling_quality"]
        assert audit["sample_status_counts"] == counts
        assert audit["raw_samples_received"] == len(raw_time)
        assert audit["standardized_samples_written"] == terminal["standardized_rows"] == len(masks)
        assert terminal["sample_accounting"]["enqueued"] == len(raw_time)
        assert audit["clock_epoch_breaks"] == audit["dropout_interval_count"] == 1
        intervals = _read_rows(bundle, "emg_quality_intervals.csv")
        assert {"epoch_break", "dropout_gap", "filter_warmup"} <= {
            row["interval_type"] for row in intervals
        }
        for name, accounting in quality["queue_accounting"].items():
            assert accounting["produced"] == accounting["enqueued"], name
            if name != "status_accounting":
                assert accounting["enqueued"] == accounting["consumed"], name
            assert accounting["drop_overflow"] == 0

        anchor_rows = _read_rows(bundle, "alignment_anchors.csv")
        assert len(anchor_rows) >= 2
        assert quality["cross_stream_alignment"]["valid"]
        if mode == "continuous":
            rows = _read_rows(bundle, "vision_timing.csv")
            assert rows
            vision = _numeric_csv(bundle, "hand_landmarks.csv", 0)
            np.testing.assert_allclose(vision, [float(row["timestamp"]) for row in rows],
                                       rtol=0, atol=5.1e-7)
        else:
            rows = [row for row in _read_rows(bundle, "events_timing.csv") if row["row"]]
            if rows:
                events = _numeric_csv(bundle, "events.csv", (0, 1))
                np.testing.assert_allclose(
                    np.atleast_2d(events),
                    [(float(row["start"]), float(row["end"])) for row in rows],
                    rtol=0,
                    atol=5.1e-7,
                )
        print(f"{path} {mode} {hardware}→{target} Hz raw={len(raw_time)} rows={len(masks)} "
              f"span={timestamps[-1] - timestamps[0]:.3f}s "
              f"epoch_gap={steps[breaks][0]:.3f}s masks={counts}", flush=True)


@pytest.mark.parametrize("hardware,target", [(1000, 500), (2000, 1000), (1000, 1000)],
                         ids=["1000-to-500", "2000-to-1000", "1000-to-1000"])
@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_s007_workbench_resampling_matrix(tmp_path, monkeypatch, mode, hardware, target):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(supervisor_module, "worker_entrypoint", _interrupted_mock_worker)
    duration = float(os.environ.get("EMG_S007_SOAK_SECONDS", "3"))
    assert 3 <= duration <= 300
    short_run = duration <= 5
    app = QApplication.instance() or QApplication([])
    config = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    config.emg.sample_rate_hz = hardware
    config.emg.tick_unit = "us"
    config.emg.bandpass_high_hz = min(450.0, target / 2.0 - 10.0)
    config.emg.resampler = replace(config.emg.resampler, target_sample_rate_hz=target)
    config.vision.width = 64
    config.vision.height = 48
    config.vision.shm_preview_name = f"emg_s007_{uuid.uuid4().hex}"
    config.vision.target_fps = 60 if short_run else 120
    config.discrete.start_pause_sec = 0.05
    config.discrete.prepare_countdown_sec = 0.15
    config.discrete.action_window_sec = 0.8 if short_run else 14.8
    config.discrete.motion_mode = "whole_hand"
    config.discrete.image_motion_on = 0.005
    config.discrete.image_motion_off = 0.003

    window = EmgMainWindow(config)
    supervisor = ProcessSupervisor(AppConfig.from_dict(config.to_dict()))
    controller = WorkbenchController(window, supervisor, tmp_path / "settings.json")
    stopped = {}

    def record_stop(event):
        if event.event_type == StatusEventType.SESSION_STOPPED:
            stopped[event.source_role] = event.payload

    controller.status_received.connect(record_stop)
    window.show()
    controller.start()
    try:
        task = window.task_panel
        _wait(task.start_button.isEnabled)
        _wait(lambda: window.ble_panel.connect_button.text() == "断开")
        task.mode.setCurrentIndex(task.mode.findData(mode))
        if mode == "discrete":
            task.sub_mode.setCurrentIndex(task.sub_mode.findData("fixed_window"))
            task.trial_count.setValue(20)
            task.strategy.setCurrentIndex(task.strategy.findData("sequential"))
            task.generate_button.click()
        task.start_button.click()
        _wait(task.stop_button.isEnabled)
        pids = {worker.process.pid for worker in supervisor.workers.values()}
        assert len(pids) == 3 and os.getpid() not in pids
        started = time.monotonic()
        _wait(lambda: not task.stop_button.isEnabled() or time.monotonic() - started >= duration,
              timeout=duration + 3)
        assert time.monotonic() - started >= duration - (2 if not short_run else 0)
        if task.stop_button.isEnabled():
            task.stop_button.click()
        _wait(task.start_button.isEnabled, timeout=40)
        assert set(stopped) == {ProcessRole.P2_EMG, ProcessRole.P3_VISION, ProcessRole.P4_STORAGE}
        assert stopped[ProcessRole.P2_EMG]["session_success"]
        path = Path(stopped[ProcessRole.P4_STORAGE]["bundle_summary"]["zip_path"])
        _verify_bundle(path, mode, hardware, target, stopped[ProcessRole.P2_EMG])
        inspected = inspect_bundle(path, expected_emg=config.emg)
        assert all(inspected["checks"].values()), inspected["check_errors"]
    finally:
        window.close()
        _wait(lambda: not window.isVisible(), timeout=20)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()
    assert mp.active_children() == []
