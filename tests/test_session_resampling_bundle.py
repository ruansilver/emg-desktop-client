"""The terminal queue barrier is process-wide while the two ZIP audits are session-local."""

import io
import json
import queue
from dataclasses import replace
from zipfile import ZipFile

import numpy as np

from emg_client.acceptance.evidence import inspect_bundle
from emg_client.config.models import AppConfig, EmgConfig
from emg_client.contracts.ipc import ControlCommand
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.emg.quality_status import decode_rle_status
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.processes.p4_storage import P4StorageRuntime


def test_two_sessions_persist_their_own_configuration_terminal_audit_and_filtered_masks(tmp_path):
    cfg = AppConfig(data_root_dir=str(tmp_path))
    p2_status, p4_status, recording = queue.Queue(), queue.Queue(), queue.Queue()
    source = P2EmgRuntime(cfg, queue.Queue(), p2_status, emg_data_queue=recording,
                          realtime_mock_pacing=False, micro_batch_seconds=.01)
    disk_queue = queue.Queue()
    storage = P4StorageRuntime(AppConfig.from_dict(cfg.to_dict()), queue.Queue(), p4_status,
                               emg_data_queue=disk_queue, buffer_rows=8)
    cumulative_raw = cumulative_output = 0
    for session, hardware, target, gap, iterations, stop in (
        ("grid", 2000, 1000, 4.0, 51, Command.STOP_SESSION),
        ("slot_1to1", 1000, 1000, 3.0, 29, Command.SHUTDOWN),
    ):
        capture = AppConfig.from_dict(cfg.to_dict())
        capture.emg.sample_rate_hz = hardware
        capture.emg.tick_unit = "us"
        capture.emg.resampler = replace(
            capture.emg.resampler,
            enabled=True,
            target_sample_rate_hz=target,
            max_interp_gap_ms=gap,
        )
        start = {"session_id": session, "config": capture.to_dict(), "require_stop_proof": True}
        storage.handle_command(ControlCommand(
            Command.START_SESSION, Role.P4_STORAGE, "start", start,
        ))
        source.handle_command(ControlCommand(Command.START_SESSION, Role.P2_EMG, "start", start))
        assert p4_status.get_nowait().event_type == Event.SESSION_STARTED
        started = p2_status.get_nowait()
        assert started.event_type == Event.SESSION_STARTED
        assert started.payload["sample_rate_hz"] == hardware
        for iteration in range(iterations):
            if iteration == 10:
                source.handle_command(ControlCommand(Command.UPDATE_CONFIG, Role.P2_EMG, "filter", {
                    "pipeline_config": {"lowcut_hz": 25.0},
                }))
                assert p2_status.get_nowait().event_type == Event.CONFIG_UPDATED
            source.acquire_and_process_once(0)
        source.handle_command(ControlCommand(stop, Role.P2_EMG, "stop", {"session_id": session}))
        event = p2_status.get_nowait()
        assert event.event_type == Event.SESSION_STOPPED, event.payload
        end = event.payload

        filtered_masks = []
        while not recording.empty():
            packet = recording.get_nowait()
            if packet.standardized_batch is not None:
                filtered_masks.append(packet.standardized_batch.sample_status)
            disk_queue.put(packet)
        terminal = {
            "session_id": session, "producers_complete": True, "vision_stop_success": True,
            "emg_batches_enqueued": end["data_accounting"]["enqueued"],
            "emg_samples_enqueued": end["sample_accounting"]["enqueued"],
            "standardized_rows": end["standardized_rows"], "filter_epochs": end["filter_epochs"],
            "resampling_quality": end["resampling_quality"],
            "reorder_quality": end["reorder_quality"],
        }
        storage.handle_command(ControlCommand(stop, Role.P4_STORAGE, "save", terminal))
        result = p4_status.get_nowait()
        assert result.event_type in (Event.SESSION_STOPPED, Event.SHUTTING_DOWN), result.payload
        with ZipFile(tmp_path / f"{session}.zip") as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
            report = json.loads(bundle.read("quality.json"))
            raw_rows = len(bundle.read("emg_raw.csv").splitlines()) - 1
            output_rows = len(bundle.read("emg.csv").splitlines()) - 1
            output = decode_rle_status(io.StringIO(bundle.read("emg_status.rle.csv").decode()),
                                       output_rows)
        assert output.tobytes() == np.concatenate(filtered_masks).tobytes()
        assert raw_rows > 0 and output_rows > 0
        assert (output_rows < raw_rows) == (hardware != target)
        assert manifest["hardware_sample_rate_hz"] == hardware
        assert manifest["sample_rate_hz"] == capture.emg.effective_sample_rate_hz
        assert manifest["resampling"]["enabled"] is True
        assert manifest["resampling"]["max_interp_gap_ms"] == gap
        assert len(report["filter_epochs"]) == 2
        assert report["filter_epochs"] == json.loads(json.dumps(end["filter_epochs"]))
        audit = report["resampling_quality"]
        assert audit["raw_samples_received"] == raw_rows
        assert audit["standardized_samples_written"] == output_rows
        for key, expected in json.loads(json.dumps(end["resampling_quality"])).items():
            assert audit[key] == expected
        inspected = inspect_bundle(tmp_path / f"{session}.zip")
        assert all(inspected["checks"].values()), inspected["check_errors"]
        if hardware != target:
            _assert_review_detects_corruption(tmp_path, tmp_path / f"{session}.zip")
        cumulative_raw += raw_rows
        cumulative_output += output_rows
        assert terminal["emg_samples_enqueued"] == cumulative_raw
        assert terminal["standardized_rows"] == cumulative_output


def _assert_review_detects_corruption(tmp_path, path):
    corrupted = tmp_path / "corrupted.zip"
    with ZipFile(path) as source:
        quality = json.loads(source.read("quality.json"))
        quality["resampling_quality"]["sample_status_counts"]["native_clean"] += 1
        timing = source.read("emg_timing.csv").splitlines()
        first = timing[1].rsplit(b",", 1)[0]
        timing[1] = first + b",999.123456789"
        intervals = source.read("emg_quality_intervals.csv").splitlines()
        warmup = next(i for i, row in enumerate(intervals) if b",filter_warmup," in row)
        fields = intervals[warmup].split(b",")
        # Shift a full target tick on-grid and keep its duration and the epoch unchanged.
        fields[0:2] = [f"{float(value) + .001:.9f}".encode() for value in fields[0:2]]
        intervals[warmup] = b",".join(fields)
        for name, data, expected_failure in (
            ("quality.json", json.dumps(quality), "standardized_status_grid"),
            ("emg_timing.csv", b"\n".join(timing), "raw_timing_aligned"),
            ("emg_status.rle.csv", None, "standardized_status_grid"),
            ("emg_quality_intervals.csv", b"\n".join(intervals), "quality_intervals_aligned"),
        ):
            with ZipFile(corrupted, "w") as target:
                for member in source.namelist():
                    if member != name:
                        target.writestr(member, source.read(member))
                    elif data is not None:
                        target.writestr(member, data)
            result = inspect_bundle(corrupted)
            assert not result["checks"][expected_failure]
            assert expected_failure in result["check_errors"]

    wrong_product = inspect_bundle(path, expected_emg=EmgConfig(sample_rate_hz=1000))
    wrong_target = EmgConfig(sample_rate_hz=2000, tick_unit="us")
    wrong_target.resampler = replace(wrong_target.resampler, target_sample_rate_hz=500)
    assert not inspect_bundle(path, expected_emg=wrong_target)["checks"]["dual_stream_rates"]
    assert not wrong_product["checks"]["dual_stream_rates"]


def test_late_interval_only_packet_is_consumed_before_finalization(tmp_path):
    import csv
    import threading

    from emg_client.emg.contracts import EmgRecordedPacket, RawQualityInterval

    drain_started = threading.Event()

    class DelayedTail(queue.Queue):
        def get_nowait(self):
            try:
                return super().get_nowait()
            except queue.Empty:
                drain_started.set()
                raise

    recording, statuses = DelayedTail(), queue.Queue()
    storage = P4StorageRuntime(AppConfig(data_root_dir=str(tmp_path)), queue.Queue(), statuses,
                               emg_data_queue=recording)
    storage.handle_command(ControlCommand(Command.START_SESSION, Role.P4_STORAGE, "start",
                                          {"session_id": "gap-tail"}))
    assert statuses.get_nowait().event_type == Event.SESSION_STARTED

    def deliver_interval():
        if drain_started.wait(2):
            recording.put(EmgRecordedPacket(raw_quality_intervals=(
                RawQualityInterval(1., 1.25, 1, "epoch_break"),
            )))

    producer = threading.Thread(target=deliver_interval)
    producer.start()
    try:
        storage.handle_command(ControlCommand(Command.STOP_SESSION, Role.P4_STORAGE, "stop", {
            "session_id": "gap-tail", "emg_batches_enqueued": 1,
            "emg_samples_enqueued": 0, "standardized_rows": 0,
        }))
        assert statuses.get_nowait().event_type == Event.SESSION_STOPPED
    finally:
        producer.join(2)
    with ZipFile(tmp_path / "gap-tail.zip") as bundle:
        intervals = list(csv.DictReader(io.StringIO(bundle.read("emg_quality_intervals.csv")
                                                    .decode())))
        assert [row["interval_type"] for row in intervals] == ["epoch_break"]
        assert intervals[0]["clock_epoch"] == "1"
