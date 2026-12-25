"""The terminal queue barrier is process-wide while the two ZIP audits are session-local."""

import io
import json
import queue
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.acceptance.evidence import inspect_bundle
from emg_client.config.models import AppConfig, EmgConfig, EmgResamplerConfig
from emg_client.contracts.ipc import ControlCommand
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.emg.contracts import BleConstants, EmgBatch, EmgRecordedPacket
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.quality_status import decode_rle_status
from emg_client.emg.recording import EmgRecordingStream
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.processes.p4_storage import P4StorageRuntime
from emg_client.storage.bundle_writer import SessionBundleWriter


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


def _write_v5_bundle_from_epochs(
    data_root: Path,
    *,
    session_id: str,
    hardware_hz: int,
    target_hz: int,
    epoch_specs: list[dict],
) -> tuple[Path, EmgConfig]:
    """Drive real EmgRecordingStream + SessionBundleWriter with exact V5 slots & CH0 timestamps."""
    highcut = min(450.0, target_hz / 2.0 - 10.0)
    emg_cfg = EmgConfig(
        source_kind="ble",
        sample_rate_hz=hardware_hz,
        tick_unit="us",
        enable_bandpass=True,
        bandpass_low_hz=20.0,
        bandpass_high_hz=highcut,
        enable_notch=False,
        resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=target_hz),
    )
    emg_cfg.validate()
    pipeline = EmgPipeline(EmgPipelineConfig.from_emg_config(emg_cfg, effective_rate=True))
    stream = EmgRecordingStream(emg_cfg, hardware_hz, pipeline)
    writer = SessionBundleWriter(
        data_root_dir=data_root,
        session_id=session_id,
        mode="emg_only",
        sample_rate_hz=hardware_hz,
        emg_config=emg_cfg,
        vision_source_kind="disabled",
    )
    writer.start()

    seq_cursor = 0
    host_base_ns = 100_000_000_000
    for spec in epoch_specs:
        epoch_id = int(spec["epoch_id"])
        stream_id = int(spec.get("stream_id", epoch_id + 1))
        slots = np.asarray(spec["slots"], dtype=np.int64)
        device_us = np.asarray(spec["device_us"], dtype=np.int64)
        n = len(slots)
        t_s = device_us.astype(np.float64) / 1_000_000.0
        host_ns = host_base_ns + (device_us - int(device_us[0])) * 1_000
        host_base_ns = int(host_ns[-1]) + 2_000_000_000
        uv = np.full((n, 16), 25.0, dtype=np.float64)
        raw_batch = EmgBatch(
            source_kind="ble",
            device_id="FA:05:9D:5C:23:C4",
            seq_start=seq_cursor,
            t_host_mono_ns=host_ns,
            t_device_s=t_s,
            raw_uv=uv,
            clock_epoch_id=epoch_id,
            t_stream_s=t_s,
            tick_raw=device_us,
            tick_unit="us",
            wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
            stream_id=stream_id,
            slot_nums=slots,
            frame_flags=np.zeros(n, dtype=np.uint8),
        )
        seq_cursor += n
        resampled = stream.push(raw_batch)
        std_batches = list(stream.filter(resampled)) if resampled is not None else []
        raw_ivs = stream.take_raw_quality_intervals()
        slot_gaps = stream.take_slot_gap_intervals()
        if std_batches:
            writer.write_emg_batch(
                EmgRecordedPacket(
                    raw_batch=raw_batch,
                    standardized_batch=std_batches[0],
                    raw_quality_intervals=raw_ivs,
                    slot_gap_intervals=slot_gaps,
                )
            )
            for extra in std_batches[1:]:
                writer.write_emg_batch(EmgRecordedPacket(standardized_batch=extra))
        else:
            writer.write_emg_batch(
                EmgRecordedPacket(
                    raw_batch=raw_batch,
                    raw_quality_intervals=raw_ivs,
                    slot_gap_intervals=slot_gaps,
                )
            )

    tail = stream.flush_session()
    tail_stds = list(stream.filter(tail)) if tail is not None else []
    tail_ivs = stream.take_raw_quality_intervals()
    tail_gaps = stream.take_slot_gap_intervals()
    if tail_stds:
        writer.write_emg_batch(
            EmgRecordedPacket(
                standardized_batch=tail_stds[0],
                raw_quality_intervals=tail_ivs,
                slot_gap_intervals=tail_gaps,
            )
        )
        for extra in tail_stds[1:]:
            writer.write_emg_batch(EmgRecordedPacket(standardized_batch=extra))
    elif tail_ivs or tail_gaps:
        writer.write_emg_batch(
            EmgRecordedPacket(raw_quality_intervals=tail_ivs, slot_gap_intervals=tail_gaps)
        )

    summary = writer.finalize(
        resampling_quality=stream.quality_snapshot(),
        filter_epochs=[ep.to_dict() for ep in pipeline.epoch_history],
        vision_source_kind="disabled",
    )
    return Path(summary.zip_path), emg_cfg


def _nominal_v5_device_us(slots: np.ndarray, hardware_hz: int, origin_us: int) -> np.ndarray:
    """Exact firmware fractional scheduler timestamps before CH0 wakeup jitter."""
    return origin_us + ((slots - int(slots[0])) * 1_000_000) // hardware_hz


def _rewrite_zip_members(src_path: Path, dst_path: Path, replacements: dict[str, bytes | None]):
    with ZipFile(src_path) as src, ZipFile(dst_path, "w") as dst:
        for name in src.namelist():
            if name in replacements:
                data = replacements[name]
                if data is not None:
                    dst.writestr(name, data)
            else:
                dst.writestr(name, src.read(name))


@pytest.mark.parametrize(
    ("hardware_hz", "target_hz", "slot_span", "end_dev_us"),
    [
        (500, 500, 408, -6),
        (500, 500, 408, -75),
        (500, 500, 408, +75),
        (1000, 1000, 408, -6),
        (1000, 1000, 408, -75),
        (1000, 1000, 408, +75),
        (2000, 1000, 408, -75),
        (2000, 1000, 408, +75),
        (1200, 500, 408, -75),
        (1200, 500, 408, +75),
        (1200, 500, 403, +180),
    ],
)
def test_v5_slot_direct_ch0_jitter_1to1_and_decimation(
    tmp_path: Path, hardware_hz: int, target_hz: int, slot_span: int, end_dev_us: int
) -> None:
    """Real firmware CH0 edge jitter must pass V5 slot-direct review across 1:1 & decimation."""
    slots = np.arange(944, 944 + slot_span + 1, dtype=np.int64)
    origin_us = 343_246_820
    dev_us = _nominal_v5_device_us(slots, hardware_hz, origin_us)
    # Add realistic mid-stream jitter [-7, +75] us and set exact endpoint deviation.
    jitter = np.zeros(len(slots), dtype=np.int64)
    jitter[1:-1] = np.tile(np.array([-7, 0, 12, 48, 75, -3, 1, 0], dtype=np.int64), 60)[
        : len(slots) - 2
    ]
    jitter[-1] = end_dev_us
    dev_us = dev_us + jitter

    zip_path, cfg = _write_v5_bundle_from_epochs(
        tmp_path,
        session_id=f"v5_{hardware_hz}_{target_hz}_{slot_span}_{end_dev_us}",
        hardware_hz=hardware_hz,
        target_hz=target_hz,
        epoch_specs=[{"epoch_id": 0, "slots": slots, "device_us": dev_us}],
    )
    inspected = inspect_bundle(zip_path, expected_emg=cfg)
    assert inspected["check_errors"] == {}
    assert all(inspected["checks"].values()), inspected["checks"]


@pytest.mark.parametrize(
    ("hardware_hz", "target_hz", "final_slot"),
    [
        (1000, 1000, 320),
        (2000, 1000, 320),
        (2000, 1000, 321),
    ],
)
def test_v5_slot_direct_tail_dropout_gap_with_negative_ch0_jitter(
    tmp_path: Path, hardware_hz: int, target_hz: int, final_slot: int
) -> None:
    """A stream-tail dropout_gap ends on nominal slot grid even when final CH0 has dev = -50 us."""
    slots = np.concatenate([np.arange(100, 300, dtype=np.int64), np.array([final_slot])])
    dev_us = _nominal_v5_device_us(slots, hardware_hz, 50_000_000)
    dev_us[-1] -= 50

    zip_path, cfg = _write_v5_bundle_from_epochs(
        tmp_path,
        session_id=f"tail_gap_{hardware_hz}_{target_hz}_{final_slot}",
        hardware_hz=hardware_hz,
        target_hz=target_hz,
        epoch_specs=[{"epoch_id": 0, "slots": slots, "device_us": dev_us}],
    )
    inspected = inspect_bundle(zip_path, expected_emg=cfg)
    assert inspected["check_errors"] == {}
    assert all(inspected["checks"].values()), inspected["checks"]


def test_v5_slot_direct_multi_epoch_with_gaps_and_ch0_jitter(tmp_path: Path) -> None:
    """Multi-epoch V5 decimation with micro-gap, macro-gap, epoch_break, and negative CH0 jitter."""
    slots_e0 = np.concatenate([
        np.arange(50, 120, dtype=np.int64),
        np.arange(122, 180, dtype=np.int64),  # 2-slot micro-gap (<= 5 ms)
        np.arange(195, 250, dtype=np.int64),  # 15-slot dropout_gap (> 5 ms)
    ])
    dev_e0 = _nominal_v5_device_us(slots_e0, 1000, 10_000_000)
    dev_e0[-1] -= 40

    slots_e1 = np.arange(0, 200, dtype=np.int64)
    dev_e1 = _nominal_v5_device_us(slots_e1, 1000, int(dev_e0[-1]) + 500_000)
    dev_e1[-1] -= 60

    zip_path, cfg = _write_v5_bundle_from_epochs(
        tmp_path,
        session_id="v5_multi_epoch_jitter",
        hardware_hz=1000,
        target_hz=500,
        epoch_specs=[
            {"epoch_id": 0, "stream_id": 1, "slots": slots_e0, "device_us": dev_e0},
            {"epoch_id": 1, "stream_id": 2, "slots": slots_e1, "device_us": dev_e1},
        ],
    )
    inspected = inspect_bundle(zip_path, expected_emg=cfg)
    assert inspected["check_errors"] == {}
    assert all(inspected["checks"].values()), inspected["checks"]


def test_v5_slot_direct_review_rejects_grid_and_ch0_corruption(tmp_path: Path) -> None:
    """Strict 1.1 us V5 grid check, 1-period CH0 bound, and slot monotonicity catch tampering."""
    # Baseline 1: 1000->1000 Hz clean bundle (>0.5 s so bandpass warmup completes before tail)
    slots = np.arange(100, 900, dtype=np.int64)
    dev_us = _nominal_v5_device_us(slots, 1000, 20_000_000)
    base_zip, cfg = _write_v5_bundle_from_epochs(
        tmp_path / "base",
        session_id="v5_base",
        hardware_hz=1000,
        target_hz=1000,
        epoch_specs=[{"epoch_id": 0, "slots": slots, "device_us": dev_us}],
    )
    assert all(inspect_bundle(base_zip, expected_emg=cfg)["checks"].values())

    def _mutate_std_row_count(delta_rows: int, out_zip: Path) -> None:
        with ZipFile(base_zip) as src:
            emg_lines = src.read("emg.csv").decode("utf-8").splitlines()
            rle_lines = src.read("emg_status.rle.csv").decode("utf-8").splitlines()
            manifest = json.loads(src.read("manifest.json"))
            quality = json.loads(src.read("quality.json"))

        last_fields = emg_lines[-1].split(",")
        if delta_rows > 0:
            extra_t = float(last_fields[0]) + 0.001
            emg_lines.append(",".join([f"{extra_t:.6f}", *last_fields[1:]]))
        else:
            emg_lines.pop()

        # Adjust final RLE run, manifest descriptor, and quality counts so _standardized() passes,
        # ensuring _intervals() strictly catches the 1-grid-step span disagreement.
        last_rle = rle_lines[-1].split(",")
        last_rle_count = int(last_rle[1]) + delta_rows
        assert last_rle_count > 0
        last_rle[1] = str(last_rle_count)
        rle_lines[-1] = ",".join(last_rle)

        new_total = len(emg_lines) - 1
        for fdesc in manifest["files"]:
            if fdesc["path"] == "emg.csv":
                fdesc["rows"] = new_total
            elif fdesc["path"] == "emg_status.rle.csv":
                fdesc["decoded_samples"] = new_total
        quality["emg_rows_written"] = new_total
        rq = quality["resampling_quality"]
        rq["standardized_samples_written"] = new_total
        last_mask = int(last_rle[2])
        assert last_mask == 0, "Expected tail samples to be native_clean"
        rq["sample_status_counts"]["native_clean"] += delta_rows
        for key, count in rq["sample_status_counts"].items():
            rq["sample_status_ratios"][key] = count / new_total

        _rewrite_zip_members(
            base_zip,
            out_zip,
            {
                "emg.csv": ("\n".join(emg_lines) + "\n").encode("utf-8"),
                "emg_status.rle.csv": ("\n".join(rle_lines) + "\n").encode("utf-8"),
                "manifest.json": json.dumps(manifest).encode("utf-8"),
                "quality.json": json.dumps(quality).encode("utf-8"),
            },
        )

    # 1) Standardized stream +1 grid row and -1 grid row must both fail quality_intervals_aligned.
    for delta, name in ((+1, "std_plus_one.zip"), (-1, "std_minus_one.zip")):
        bad_zip = tmp_path / name
        _mutate_std_row_count(delta, bad_zip)
        res = inspect_bundle(bad_zip, expected_emg=cfg)
        assert res["checks"]["standardized_status_grid"] is True
        assert res["checks"]["quality_intervals_aligned"] is False
        assert "quality_intervals_aligned" in res["check_errors"]

    # 2) Raw CH0 endpoint shift > 1 hardware period (+1500 us at 1000 Hz, monotonic) must fail.
    pos_drift_us = dev_us.copy()
    pos_drift_us[-1] += 1500
    pos_zip, _ = _write_v5_bundle_from_epochs(
        tmp_path / "pos_drift",
        session_id="v5_pos_drift",
        hardware_hz=1000,
        target_hz=1000,
        epoch_specs=[{"epoch_id": 0, "slots": slots, "device_us": pos_drift_us}],
    )
    res_pos = inspect_bundle(pos_zip, expected_emg=cfg)
    assert res_pos["checks"]["raw_timing_aligned"] is True
    assert res_pos["checks"]["quality_intervals_aligned"] is False
    assert "quality_intervals_aligned" in res_pos["check_errors"]

    # 3) Gradual negative CH0 drift > 1 hardware period (-1500 us total, strictly monotonic) fails.
    neg_drift_us = dev_us - np.linspace(0, 1500, len(slots), dtype=np.int64)
    assert np.all(np.diff(neg_drift_us) > 0)
    neg_zip, _ = _write_v5_bundle_from_epochs(
        tmp_path / "neg_drift",
        session_id="v5_neg_drift",
        hardware_hz=1000,
        target_hz=1000,
        epoch_specs=[{"epoch_id": 0, "slots": slots, "device_us": neg_drift_us}],
    )
    res_neg = inspect_bundle(neg_zip, expected_emg=cfg)
    assert res_neg["checks"]["raw_timing_aligned"] is True
    assert res_neg["checks"]["quality_intervals_aligned"] is False
    assert "quality_intervals_aligned" in res_neg["check_errors"]

    # 4) Duplicate / non-monotonic slot in emg_timing.csv must fail raw_timing_aligned.
    with ZipFile(base_zip) as src:
        timing_lines = src.read("emg_timing.csv").decode("utf-8").splitlines()
    dup_fields = timing_lines[2].split(",")
    dup_fields[1] = timing_lines[1].split(",")[1]
    timing_lines[2] = ",".join(dup_fields)
    dup_slot_zip = tmp_path / "dup_slot.zip"
    _rewrite_zip_members(
        base_zip,
        dup_slot_zip,
        {"emg_timing.csv": ("\n".join(timing_lines) + "\n").encode("utf-8")},
    )
    res_dup = inspect_bundle(dup_slot_zip, expected_emg=cfg)
    assert res_dup["checks"]["raw_timing_aligned"] is False
    assert "raw_timing_aligned" in res_dup["check_errors"]

    # 5) Corrupting quality/timing/RLE/intervals on V5 1:1 bundle still fails at expected stage.
    with ZipFile(base_zip) as src:
        bad_q = json.loads(src.read("quality.json"))
        bad_q["resampling_quality"]["sample_status_counts"]["native_clean"] += 1
        bad_timing = src.read("emg_timing.csv").decode("utf-8").splitlines()
        bt_fields = bad_timing[1].split(",")
        bt_fields[5] = "999.123456789"
        bad_timing[1] = ",".join(bt_fields)
        bad_ivs = src.read("emg_quality_intervals.csv").decode("utf-8").splitlines()
        warmup_i = next(i for i, row in enumerate(bad_ivs) if ",filter_warmup," in row)
        wf = bad_ivs[warmup_i].split(",")
        wf[0:2] = [f"{float(v) + 0.001:.9f}" for v in wf[0:2]]
        bad_ivs[warmup_i] = ",".join(wf)

    for tag, member, payload, expected_stage in (
        ("q", "quality.json", json.dumps(bad_q).encode("utf-8"), "standardized_status_grid"),
        ("t", "emg_timing.csv", ("\n".join(bad_timing) + "\n").encode("utf-8"),
         "raw_timing_aligned"),
        ("rle", "emg_status.rle.csv", None, "standardized_status_grid"),
        ("iv", "emg_quality_intervals.csv", ("\n".join(bad_ivs) + "\n").encode("utf-8"),
         "quality_intervals_aligned"),
    ):
        corrupted = tmp_path / f"v5_corrupt_{tag}.zip"
        _rewrite_zip_members(base_zip, corrupted, {member: payload})
        res_c = inspect_bundle(corrupted, expected_emg=cfg)
        assert res_c["checks"][expected_stage] is False
        assert expected_stage in res_c["check_errors"]

    # 6) Tampering a dropout_gap end past the V5 nominal epoch end must fail.
    gap_slots = np.concatenate([np.arange(100, 300, dtype=np.int64), np.array([320])])
    gap_dev_us = _nominal_v5_device_us(gap_slots, 1000, 50_000_000)
    gap_zip, gap_cfg = _write_v5_bundle_from_epochs(
        tmp_path / "gap_base",
        session_id="v5_gap_base",
        hardware_hz=1000,
        target_hz=1000,
        epoch_specs=[{"epoch_id": 0, "slots": gap_slots, "device_us": gap_dev_us}],
    )
    with ZipFile(gap_zip) as src:
        iv_lines = src.read("emg_quality_intervals.csv").decode("utf-8").splitlines()
        gap_quality = json.loads(src.read("quality.json"))
    gap_idx = next(i for i, row in enumerate(iv_lines) if ",dropout_gap," in row)
    gap_fields = iv_lines[gap_idx].split(",")
    new_end = float(gap_fields[1]) + 0.005
    new_dur_s = new_end - float(gap_fields[0])
    gap_fields[1] = f"{new_end:.9f}"
    gap_fields[2] = f"{new_dur_s * 1000.0:.6f}"
    iv_lines[gap_idx] = ",".join(gap_fields)
    gap_quality["resampling_quality"]["dropout_total_duration_s"] = new_dur_s
    bad_gap_zip = tmp_path / "bad_dropout_end.zip"
    _rewrite_zip_members(
        gap_zip,
        bad_gap_zip,
        {
            "emg_quality_intervals.csv": ("\n".join(iv_lines) + "\n").encode("utf-8"),
            "quality.json": json.dumps(gap_quality).encode("utf-8"),
        },
    )
    res_gap = inspect_bundle(bad_gap_zip, expected_emg=gap_cfg)
    assert res_gap["checks"]["quality_intervals_aligned"] is False
    assert "quality_intervals_aligned" in res_gap["check_errors"]
