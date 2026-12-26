"""S010 acceptance tests: three-mode orchestration, disconnect tiering, 1.2 bundle, DEC-030 GC,
and unified upload eligibility gate across single, batch, and resumable-retry entrypoints.
"""

from __future__ import annotations

import csv
import io
import json
import queue
import time
import uuid
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from emg_client import __producer__
from emg_client.acceptance.ble import VirtualClock
from emg_client.acceptance.resampling_review import inspect_dual_stream
from emg_client.cloud.auth_client import AuthClient, AuthTokens
from emg_client.cloud.upload_worker import (
    MAX_UPLOAD_DURATION_SEC,
    MAX_UPLOAD_SIZE_BYTES,
    CloudUploadManager,
    ResumableUploadWorker,
    UploadEligibilityError,
    evaluate_upload_eligibility,
)
from emg_client.config.models import (
    AppConfig,
    EmgConfig,
    EmgResamplerConfig,
    GarbageCollectionConfig,
    VisionConfig,
)
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    SessionParticipants,
    StatusEvent,
    StatusEventType,
)
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
)
from emg_client.emg.contracts import (
    BleConstants,
    BleDeviceConfig,
    EmgBatch,
    EmgRecordedPacket,
    EmgStandardizedBatch,
    SlotGapInterval,
    V5Opcode,
)
from emg_client.emg.parser import encode_fad3_v5_packet
from emg_client.emg.quality_status import BIT_AFTER_EPOCH_BREAK, decode_rle_status
from emg_client.gui.controller import build_session_stop_summary
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.processes.p4_storage import P4StorageRuntime
from emg_client.processes.supervisor import ProcessSupervisor
from emg_client.storage.bundle_writer import (
    BUNDLE_FILE_FORMAT,
    BUNDLE_SCHEMA,
    BUNDLE_SCHEMA_VERSION,
    EMG_SLOT_GAP_COLUMNS,
    EMG_SLOT_GAPS_FILENAME,
    EMG_TIMING_COLUMNS,
    EMG_TIMING_FILENAME,
    MANIFEST_FILENAME,
    QUALITY_FILENAME,
    QUALITY_SCHEMA_VERSION,
    InsufficientDiskSpaceError,
    SessionBundleWriter,
)
from emg_client.storage.garbage_collector import StorageGarbageCollector
from emg_client.storage.sqlite_repo import SessionLedger
from emg_client.vision.contracts import HandLandmarkFrame
from emg_client.vision.discrete_gesture import DiscreteDetectionStatus, DiscreteGestureEvent
from emg_client.vision.quality import CaptureQuality, CaptureQualityState

NS_PER_SEC = 1_000_000_000


class _MemoryCredentials:
    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self._store.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self._store[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        self._store.pop((service, username), None)


def _drain_events(q: queue.Queue) -> list[StatusEvent]:
    events: list[StatusEvent] = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break
    return events


def _send_cmd(
    runtime: P2EmgRuntime | P3VisionRuntime | P4StorageRuntime,
    role: ProcessRole,
    kind: ControlCommandType,
    payload: dict[str, Any] | None = None,
) -> list[StatusEvent]:
    runtime.handle_command(
        ControlCommand(
            command_type=kind,
            target_role=role,
            command_id=uuid.uuid4().hex,
            payload=payload or {},
        )
    )
    return _drain_events(runtime._status_queue)


def _make_v5_fad3_packet(
    *,
    stream_id: int,
    pkt_seq: int,
    start_slot: int,
    t0_us: int,
    count: int = 6,
    sample_rate_hz: int = 1000,
    adc_offset: int = 33000,
) -> bytes:
    step_us = round(1_000_000 / sample_rate_hz)
    raw_adc = np.empty((count, 16), dtype=np.uint16)
    for i in range(count):
        raw_adc[i, :] = adc_offset + i
    deltas_us = [step_us * i for i in range(1, count)]
    return encode_fad3_v5_packet(
        stream_id=stream_id,
        packet_seq=pkt_seq,
        first_slot=start_slot,
        t0_us=t0_us,
        deltas_us=deltas_us,
        raw_adc=raw_adc,
    )


def _make_ble_p2_and_p4(
    tmp_path: Path,
    *,
    mode: str,
    auto_resume: bool = False,
    sample_rate_hz: int = 1000,
    clock_probe_interval_sec: float = 0.05,
    device_uid: int = 0x1122334455667788,
):
    clock = VirtualClock()
    clock.sleep(100.0)
    dev_id = "AA:BB:CC:DD:EE:01"
    transport = SimulatedBleGattTransport(
        discovered_devices=[
            BleDiscoveredDevice(
                device_id=dev_id,
                name="wristband2-v5-s010",
                rssi=-48,
                service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
            )
        ],
        device_uid=device_uid,
    )
    cfg = AppConfig(
        data_root_dir=str(tmp_path / "sessions"),
        collection_mode=mode,
        emg_only_auto_resume_on_disconnect=(auto_resume if mode == "emg_only" else False),
        emg=EmgConfig(
            source_kind="ble",
            target_device_id=dev_id,
            sample_rate_hz=sample_rate_hz,
            tick_unit="us",
            reorder_window_seconds=0.0,
            resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=sample_rate_hz),
        ),
        vision=VisionConfig(source_kind="opencv"),
    )
    cfg.validate()
    source = BleakEmgSource(
        device_id=dev_id,
        sample_rate_hz=sample_rate_hz,
        ble_config=BleDeviceConfig(
            sampling_rate=sample_rate_hz,
            tick_unit="us",
            scan_timeout_ms=200,
            connect_timeout_ms=200,
            command_timeout_ms=200,
            handshake_timeout_ms=200,
            reconnect_backoff_base_ms=10,
            reconnect_backoff_max_ms=50,
        ),
        transport=transport,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
    )
    emg_q: queue.Queue = queue.Queue(maxsize=4096)
    p2_status_q: queue.Queue = queue.Queue()
    p4_status_q: queue.Queue = queue.Queue()
    p2 = P2EmgRuntime(
        cfg,
        queue.Queue(),
        p2_status_q,
        emg_data_queue=emg_q,
        source=source,
        ble_transport=transport,
        clock_probe_interval_sec=clock_probe_interval_sec,
    )
    p4 = P4StorageRuntime(
        cfg,
        queue.Queue(),
        p4_status_q,
        emg_data_queue=emg_q,
        run_gc_on_startup=False,
    )
    return p2, p4, source, transport, clock, cfg


def _make_hand_frame(seq: int, host_ns: int, ts_s: float) -> HandLandmarkFrame:
    return HandLandmarkFrame(
        camera_id="cam0",
        seq_num=seq,
        t_host_mono_ns=host_ns,
        timestamp_s=ts_s,
        hand_detected=True,
        world_landmarks_m=np.full((21, 3), 0.02, dtype=np.float64),
        norm_landmarks_xy=np.full((21, 2), 0.5, dtype=np.float64),
        handedness="Right",
        handedness_score=0.98,
        inference_latency_ms=2.5,
        quality=CaptureQuality(
            state=CaptureQualityState.TRACKED,
            handedness="Right",
            handedness_score=0.98,
            visible_points=21,
        ),
    )


def _build_v12_bundle(
    data_root: Path,
    *,
    session_id: str,
    mode: str = "continuous",
    emg_source_kind: str = "ble",
    vision_source_kind: str = "opencv",
    tail_integrity: str = "verified",
    recording_duration_sec: float = 120.0,
    enable_normalize: bool = False,
    slot_gaps: tuple[SlotGapInterval, ...] = (),
    free_bytes_provider=None,
) -> Path:
    emg_cfg = EmgConfig(
        source_kind=emg_source_kind,
        sample_rate_hz=1000,
        tick_unit="us",
        enable_bandpass=True,
        enable_notch=True,
        enable_normalize=enable_normalize,
        resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=1000),
    )
    writer = SessionBundleWriter(
        data_root_dir=data_root,
        session_id=session_id,
        mode=mode,
        sample_rate_hz=1000,
        emg_config=emg_cfg,
        rate_hint_fps=None if mode == "emg_only" else 60,
        vision_source_kind="disabled" if mode == "emg_only" else vision_source_kind,
        free_bytes_provider=free_bytes_provider,
    )
    writer.start()
    n = 250
    base_host_ns = 50 * NS_PER_SEC
    slots = np.arange(n, dtype=np.int64)
    tick_raw = 1_000_000 + slots * 1000
    t_s = slots / 1000.0
    t_host = base_host_ns + slots * 1_000_000
    raw_uv = np.full((n, 16), 25.0, dtype=np.float64)
    raw_batch = EmgBatch(
        source_kind=emg_source_kind,
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        t_host_mono_ns=t_host,
        t_device_s=t_s,
        raw_uv=raw_uv,
        t_stream_s=t_s,
        tick_raw=tick_raw,
        tick_unit="us",
        wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
        stream_id=1,
        slot_nums=slots,
        frame_flags=np.zeros(n, dtype=np.uint8),
    )
    std_batch = EmgStandardizedBatch(
        source_kind=emg_source_kind,
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        clock_epoch_id=0,
        sample_rate_hz=1000,
        t_stream_s=t_s,
        resampled_uv=raw_uv.copy(),
        filtered_uv=(raw_uv * 0.5) if not enable_normalize else (raw_uv / 25.0),
        sample_status=np.zeros(n, dtype=np.uint8),
        output_unit="dimensionless" if enable_normalize else "uV",
        voltage_scale_to_v=None if enable_normalize else 1e-6,
    )
    writer.write_emg_batch(
        EmgRecordedPacket(
            raw_batch=raw_batch,
            standardized_batch=std_batch,
            slot_gap_intervals=slot_gaps,
        )
    )
    if mode == "continuous":
        writer.write_hand_landmark_frame(_make_hand_frame(1, base_host_ns + 20_000_000, 0.02))
    elif mode == "discrete":
        writer.write_discrete_event(
            DiscreteGestureEvent(
                start=0.0,
                end=0.0,
                name="握拳",
                kind="gesture",
                trial_no=1,
                gesture_code=1,
                onset_host_mono_ns=base_host_ns + 20_000_000,
                offset_host_mono_ns=base_host_ns + 120_000_000,
                detection_status=DiscreteDetectionStatus.DETECTED,
            )
        )
    summary = writer.finalize(
        tail_integrity=tail_integrity,
        vision_source_kind="disabled" if mode == "emg_only" else vision_source_kind,
        recording_duration_sec=recording_duration_sec,
    )
    return Path(summary.zip_path)


# ---------------------------------------------------------------------------
# 1. Three-Mode Dynamic SessionParticipants & No-Camera emg_only E2E
# ---------------------------------------------------------------------------


def test_session_participants_contract_for_all_three_modes() -> None:
    cont = SessionParticipants.for_mode("continuous")
    disc = SessionParticipants.for_mode("discrete")
    emg_only = SessionParticipants.for_mode("emg_only")

    assert cont.producers == frozenset({ProcessRole.P2_EMG, ProcessRole.P3_VISION})
    assert cont.worker_roles == (ProcessRole.P2_EMG, ProcessRole.P3_VISION, ProcessRole.P4_STORAGE)
    assert cont.includes_vision is True
    assert cont.vision_status == "active"
    assert cont.alignment_enabled is True

    assert disc.producers == frozenset({ProcessRole.P2_EMG, ProcessRole.P3_VISION})
    assert disc.includes_vision is True
    assert disc.vision_status == "active"

    assert emg_only.producers == frozenset({ProcessRole.P2_EMG})
    assert emg_only.worker_roles == (ProcessRole.P2_EMG, ProcessRole.P4_STORAGE)
    assert emg_only.includes_vision is False
    assert emg_only.vision_status == "not_applicable"
    assert emg_only.alignment_enabled is False

    with pytest.raises(ValueError, match="Invalid session mode"):
        SessionParticipants.for_mode("invalid_mode")


def test_emg_only_spawn_supervisor_omits_p3_without_camera_and_packs_v12_bundle(
    tmp_path: Path,
) -> None:
    """emg_only starts only {P2, P4}, never spawns P3, needs no camera, produces 1.2 ZIP."""
    data_root = tmp_path / "emg_only_sessions"
    cfg = AppConfig(
        data_root_dir=str(data_root),
        collection_mode="emg_only",
        emg=EmgConfig(
            source_kind="mock",
            sample_rate_hz=1000,
            tick_unit="us",
            resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=1000),
        ),
        # Intentionally configure a nonexistent real camera: P3 must NEVER be spawned!
        vision=VisionConfig(source_kind="opencv", camera_id="nonexistent_cam_999"),
    )
    supervisor = ProcessSupervisor(config=cfg, heartbeat_interval_sec=0.1)
    try:
        ready_pids = supervisor.start_all(timeout_sec=10.0)
        assert set(ready_pids.keys()) == {ProcessRole.P2_EMG, ProcessRole.P4_STORAGE}
        assert ProcessRole.P3_VISION not in supervisor.workers

        session_id = "emg_only_nocam_01"
        for role in (ProcessRole.P4_STORAGE, ProcessRole.P2_EMG):
            supervisor.send_command(
                role,
                ControlCommandType.START_SESSION,
                {
                    "session_id": session_id,
                    "mode": "emg_only",
                    "data_root_dir": str(data_root),
                    "config": cfg.to_dict(),
                    "require_stop_proof": True,
                },
            )

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            events = supervisor.drain_status_events()
            if any(
                ev.source_role == ProcessRole.P2_EMG
                and ev.payload.get("sample_accounting", {}).get("enqueued", 0) >= 120
                for ev in events
            ):
                break
            time.sleep(0.02)

        exit_codes = supervisor.shutdown_all(timeout_sec=8.0)
        assert exit_codes == {ProcessRole.P2_EMG: 0, ProcessRole.P4_STORAGE: 0}

        zip_path = data_root / f"{session_id}.zip"
        assert zip_path.is_file()
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            assert names == {
                "emg.csv",
                "emg_raw.csv",
                EMG_TIMING_FILENAME,
                "emg_status.rle.csv",
                "emg_quality_intervals.csv",
                EMG_SLOT_GAPS_FILENAME,
                MANIFEST_FILENAME,
                QUALITY_FILENAME,
            }
            for forbidden in (
                "hand_landmarks.csv",
                "events.csv",
                "alignment_anchors.csv",
                "vision_timing.csv",
                "events_timing.csv",
                "alignment.sqlite3",
            ):
                assert forbidden not in names

            manifest = json.loads(zf.read(MANIFEST_FILENAME).decode("utf-8"))
            quality = json.loads(zf.read(QUALITY_FILENAME).decode("utf-8"))
            assert manifest["schema"] == BUNDLE_SCHEMA
            assert manifest["schema_version"] == "1.2"
            assert manifest["file_format"] == BUNDLE_FILE_FORMAT
            assert manifest["producer"] == __producer__
            assert manifest["mode"] == "emg_only"
            assert manifest["rate_hint_fps"] is None
            assert manifest["vision_source_kind"] == "disabled"
            assert manifest["upload_eligibility"] == "local_only_emg_only"
            assert quality["schema_version"] == "1.2"
            assert quality["vision_status"] == "not_applicable"
            assert quality["vision_source_kind"] == "disabled"
            assert quality["alignment_confidence"] == "not_applicable"
            assert quality["cross_stream_alignment"]["method"] == "bypassed_emg_only"
            assert quality["cross_stream_alignment"]["alignment_confidence"] == "not_applicable"
            assert quality["emg_rows_written"] >= 120
    finally:
        supervisor.shutdown_all(timeout_sec=5.0)


# ---------------------------------------------------------------------------
# 2. Tiered BLE Disconnect (continuous/discrete vs emg_only auto-resume) + CLOCK_PROBE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_continuous_and_discrete_ble_disconnect_ends_safely_with_tail_unknown_and_clock_probes(
    tmp_path: Path, mode: str
) -> None:
    """DEC-026/011: continuous/discrete end immediately on BLE disconnect with tail_unknown."""
    p2, p4, source, transport, clock, cfg = _make_ble_p2_and_p4(
        tmp_path, mode=mode, auto_resume=False, clock_probe_interval_sec=0.05
    )
    sid = f"ble_disc_{mode}"
    _send_cmd(
        p4,
        ProcessRole.P4_STORAGE,
        ControlCommandType.START_SESSION,
        {"session_id": sid, "mode": mode, "config": cfg.to_dict()},
    )
    # Even if a caller passes emg_only_auto_resume_on_disconnect=True, DEC-026 MUST force False!
    started_evs = _send_cmd(
        p2,
        ProcessRole.P2_EMG,
        ControlCommandType.START_SESSION,
        {
            "session_id": sid,
            "mode": mode,
            "config": cfg.to_dict(),
            "emg_only_auto_resume_on_disconnect": True,
        },
    )
    assert started_evs[-1].event_type == StatusEventType.SESSION_STARTED
    assert started_evs[-1].payload["emg_only_auto_resume_on_disconnect"] is False
    assert V5Opcode.CLOCK_PROBE in transport.written_opcodes

    stream_id = source.active_stream_id
    for idx in range(5):
        transport.push_fad3_packet(
            _make_v5_fad3_packet(
                stream_id=stream_id,
                pkt_seq=idx,
                start_slot=idx * 6,
                t0_us=1_000_000 + idx * 6000,
                count=6,
            )
        )
        clock.sleep(0.02)
        p2.acquire_and_process_once(0.0)
        p4.drain_and_write_once()

    # Periodic CLOCK_PROBE should have been sent (initial + >= 1 periodic over 100 ms)
    probe_op_count = sum(1 for op in transport.written_opcodes if op == V5Opcode.CLOCK_PROBE)
    assert probe_op_count >= 2

    # Simulate unexpected BLE disconnect during recording
    transport.simulate_unexpected_disconnect()
    p2.acquire_and_process_once(0.0)
    disc_events = _drain_events(p2._status_queue)
    link_ev = next(ev for ev in disc_events if ev.event_type == StatusEventType.EMG_LINK_STATE)
    stop_ev = next(ev for ev in disc_events if ev.event_type == StatusEventType.SESSION_STOPPED)

    assert p2.session_active is False
    assert link_ev.payload["state"] == "disconnected_session_ended"
    assert link_ev.payload["tail_integrity"] == "unknown"
    assert link_ev.payload["disconnect_count"] == 1
    assert stop_ev.payload["session_success"] is True
    assert stop_ev.payload["disconnect_ended_session"] is True
    assert stop_ev.payload["tail_integrity"] == "unknown"
    assert stop_ev.payload["reconnecting_for_resume"] is False

    # Finalize P4 with P2 terminal telemetry -> formal local ZIP with tail_integrity="unknown"
    p4_evs = _send_cmd(
        p4,
        ProcessRole.P4_STORAGE,
        ControlCommandType.STOP_SESSION,
        {
            "session_id": sid,
            "producers_complete": True,
            "vision_stop_success": True,
            "vision_source_kind": "opencv",
            "emg_batches_enqueued": stop_ev.payload["data_accounting"]["enqueued"],
            "emg_samples_enqueued": stop_ev.payload["sample_accounting"]["enqueued"],
            "standardized_rows": stop_ev.payload["standardized_rows"],
            "emg_quality_metrics": stop_ev.payload["quality_metrics"],
            "resampling_quality": stop_ev.payload["resampling_quality"],
            "reorder_quality": stop_ev.payload["reorder_quality"],
            "filter_epochs": stop_ev.payload["filter_epochs"],
            "tail_integrity": stop_ev.payload["tail_integrity"],
            "disconnect_count": stop_ev.payload["disconnect_count"],
            "recording_duration_sec": stop_ev.payload["recording_duration_sec"],
        },
    )
    assert p4_evs[-1].event_type == StatusEventType.SESSION_STOPPED
    zip_path = Path(p4_evs[-1].payload["bundle_summary"]["zip_path"])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read(MANIFEST_FILENAME).decode("utf-8"))
        quality = json.loads(zf.read(QUALITY_FILENAME).decode("utf-8"))
        anchors_csv = zf.read("alignment_anchors.csv").decode("utf-8")
        assert manifest["tail_integrity"] == "unknown"
        assert manifest["upload_eligibility"] == "local_only_integrity_unknown"
        assert manifest["raw_slot_segments"][-1]["tail_verified"] is False
        assert quality["disconnect_count"] == 1
        assert quality["tail_integrity"] == "unknown"
        assert "clock_probe" in anchors_csv


def _stop_emg_only_storage(p4, sid, stop_payload):
    p4_evs = _send_cmd(
        p4,
        ProcessRole.P4_STORAGE,
        ControlCommandType.STOP_SESSION,
        {
            "session_id": sid,
            "producers_complete": stop_payload["session_success"],
            "emg_batches_enqueued": stop_payload["data_accounting"]["enqueued"],
            "emg_samples_enqueued": stop_payload["sample_accounting"]["enqueued"],
            "standardized_rows": stop_payload["standardized_rows"],
            "emg_quality_metrics": stop_payload["quality_metrics"],
            "resampling_quality": stop_payload["resampling_quality"],
            "reorder_quality": stop_payload["reorder_quality"],
            "filter_epochs": stop_payload["filter_epochs"],
            "raw_slot_segments": stop_payload.get("raw_slot_segments"),
            "tail_integrity": stop_payload["tail_integrity"],
            "disconnect_count": stop_payload["disconnect_count"],
            "recording_duration_sec": stop_payload["recording_duration_sec"],
        },
    )
    assert p4_evs[-1].event_type == StatusEventType.SESSION_STOPPED
    return p4_evs[-1].payload["bundle_summary"]


@pytest.mark.parametrize("case", ["ordered", "swapped", "missing", "head_interior_tail"])
def test_fresh_ble_stream_preserves_planned_slots_and_exact_raw_rows(tmp_path: Path, case: str):
    p2, p4, source, transport, clock, cfg = _make_ble_p2_and_p4(tmp_path, mode="emg_only")
    cfg.emg.reorder_window_seconds = 0.15
    info = {"session_id": case, "mode": "emg_only", "config": cfg.to_dict()}
    _send_cmd(p4, ProcessRole.P4_STORAGE, ControlCommandType.START_SESSION, info)
    _send_cmd(p2, ProcessRole.P2_EMG, ControlCommandType.START_SESSION, info)
    stream = source.active_stream_id
    order = list(range(20))
    missed = 6 if case in ("missing", "head_interior_tail") else 0
    gaps = [(0, 6)] if missed else []
    end = 120
    if case == "swapped":
        order[:2] = [1, 0]
    if missed:
        order.remove(0)  # Missed scans consume slots but no packet sequence numbers.
        snapshot = transport._make_stats_snapshot

        def missed_scans(sid):
            sid, num, page, page1, page2 = snapshot(sid)
            return sid, num, replace(page, missed_period_slots=missed), page1, page2

        transport._make_stats_snapshot = missed_scans
    if case == "head_interior_tail":
        order.remove(9)
        end = transport.stop_stream_end_slot_override = 121
        gaps.extend([(54, 60), (120, 121)])
    try:
        for index in order:
            transport.push_fad3_packet(
                _make_v5_fad3_packet(
                    stream_id=stream, pkt_seq=index - missed // 6, start_slot=index * 6,
                    t0_us=1_000_000 + index * 6000, adc_offset=33000 + index * 6,
                )
            )
            clock.sleep(0.006)
            p2.acquire_and_process_once(0)
            p4.drain_and_write_once()
        stop = _send_cmd(p2, ProcessRole.P2_EMG, ControlCommandType.STOP_SESSION)[-1].payload
        bundle = _stop_emg_only_storage(p4, case, stop)
    finally:
        source.disconnect()

    slots = [i for i in range(end) if not any(lo <= i < hi for lo, hi in gaps)]
    ledger = stop["quality_metrics"]["stop_command"]
    reorder = stop["reorder_quality"]
    assert stop["session_success"] and stop["tail_integrity"] == "verified"
    assert ledger["planned_slots_s"] == end
    assert ledger["delta_missed"] == missed
    assert reorder["late_dropped_count"] == reorder["duplicate_slots_dropped"] == 0
    assert reorder["emitted_samples"] == stop["sample_accounting"]["enqueued"] == len(slots)
    assert stop["confirmed_missing_slots"] == end - len(slots)
    assert [(g["start_slot"], g["end_slot"]) for g in reorder["settled_gaps"]] == gaps

    with zipfile.ZipFile(bundle["zip_path"]) as zf:
        manifest = json.loads(zf.read(MANIFEST_FILENAME))
        quality = json.loads(zf.read(QUALITY_FILENAME))
        timing = list(csv.DictReader(io.StringIO(zf.read(EMG_TIMING_FILENAME).decode())))
        raw = np.loadtxt(io.BytesIO(zf.read("emg_raw.csv")), delimiter=",", skiprows=1)
        rows = list(csv.DictReader(io.StringIO(zf.read(EMG_SLOT_GAPS_FILENAME).decode())))
    assert bundle["emg_raw_rows"] == quality["emg_raw_rows_written"] == len(slots)
    summary = build_session_stop_summary(
        session=info, emg_stop=stop, vision_stop={}, storage_payload={"bundle_summary": bundle},
        save_failed=False,
    )
    assert summary["written_raw_samples"] == len(raw)
    assert summary["planned_slots"] == end
    assert summary["device_missed_slots"] == missed
    assert summary["air_unknown_slots"] == end - len(slots) - missed
    assert summary["should_popup"] == bool(gaps)
    if case == "missing":
        assert summary["raw_gap_ratio"] == 0.05
        assert "114/120" in summary["one_line"] and "5.00%" in summary["one_line"]
        assert "设备漏扫 6" in summary["detail_text"]
    assert [int(row["slot"]) for row in timing] == slots
    assert [int(row["seq"]) for row in timing] == list(range(len(slots)))
    expected = np.array([[1 + i / 1000, *[(33000 + i - 32768) * 0.195] * 16] for i in slots])
    np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-6)
    assert manifest["raw_slot_segments"] == stop["raw_slot_segments"]
    assert quality["emg_quality_metrics"]["raw_slot_segments"] == stop["raw_slot_segments"]
    segment, = manifest["raw_slot_segments"]
    assert (segment["stream_id"], segment["start_slot"], segment["end_slot"]) == (stream, 0, end)
    assert (segment["start_s"], segment["end_s"]) == pytest.approx((1, 1 + end / 1000))
    assert segment["tail_verified"]
    assert quality["emg_slot_gap_count"] == len(gaps)
    assert quality["emg_slot_gap_total_slots"] == end - len(slots)
    for row, (lo, hi) in zip(sorted(rows, key=lambda r: int(r["start_slot"])), gaps, strict=True):
        assert int(row["stream_id"]) == stream
        assert int(row["clock_epoch"]) == segment["clock_epoch"]
        assert (int(row["start_slot"]), int(row["end_slot"]), int(row["gap_slots"])) == (
            lo, hi, hi - lo,
        )
        assert (float(row["start_s"]), float(row["end_s"])) == pytest.approx(
            (1 + lo / 1000, 1 + hi / 1000)
        )


@pytest.mark.parametrize("received", [0, 97, 98, 100])
def test_s030_saved_coverage_and_strict_threshold(tmp_path, received):
    p2, p4, source, transport, clock, cfg = _make_ble_p2_and_p4(tmp_path, mode="emg_only")
    info = {"session_id": "threshold", "collection_mode": "emg_only", "config": cfg.to_dict()}
    try:
        _send_cmd(p4, ProcessRole.P4_STORAGE, ControlCommandType.START_SESSION, info)
        _send_cmd(p2, ProcessRole.P2_EMG, ControlCommandType.START_SESSION, info)
        transport.stop_stream_end_slot_override = 100
        for slot in range(0, received, 6):
            transport.push_fad3_packet(_make_v5_fad3_packet(
                stream_id=source.active_stream_id, pkt_seq=slot // 6, start_slot=slot,
                t0_us=1_000_000 + slot * 1000, count=min(6, received - slot),
            ))
            clock.sleep(0.006)
            p2.acquire_and_process_once(0)
            p4.drain_and_write_once()
        stop = _send_cmd(p2, ProcessRole.P2_EMG, ControlCommandType.STOP_SESSION)[-1].payload
        bundle = _stop_emg_only_storage(p4, info["session_id"], stop)
    finally:
        source.disconnect()

    summary = build_session_stop_summary(
        session=info, emg_stop=stop, vision_stop={}, storage_payload={"bundle_summary": bundle},
        save_failed=False,
    )
    with zipfile.ZipFile(bundle["zip_path"]) as archive:
        assert len(archive.read("emg_raw.csv").splitlines()) - 1 == received
    assert summary["written_raw_samples"] == bundle["emg_raw_rows"] == received
    assert summary["effective_raw_sec"] == received / 1000
    assert f"已写入 {received}/100" in summary["one_line"]
    assert summary["raw_gap_ratio"] == (100 - received) / 100
    assert summary["should_popup"] == (received < 98)


def test_already_streaming_without_mark_does_not_infer_zero_or_verified_tail(tmp_path: Path):
    p2, _, source, transport, clock, _ = _make_ble_p2_and_p4(tmp_path, mode="emg_only")
    source.connect()
    source.start_stream()
    try:
        _send_cmd(p2, ProcessRole.P2_EMG, ControlCommandType.START_SESSION)
        transport.push_fad3_packet(
            _make_v5_fad3_packet(
                stream_id=source.active_stream_id, pkt_seq=20, start_slot=120, t0_us=1_120_000,
            )
        )
        clock.sleep(0.006)
        p2.acquire_and_process_once(0)
        transport.stop_stream_drained_flag = 0
        stop = _send_cmd(p2, ProcessRole.P2_EMG, ControlCommandType.STOP_SESSION)[-1].payload
        assert stop["quality_metrics"]["stop_command"]["planned_slots_s"] is None
        assert stop["tail_integrity"] == "unknown"
        assert stop["confirmed_missing_slots"] == 0
        assert stop["sample_accounting"]["enqueued"] == 6
        assert not stop.get("raw_slot_segments")
    finally:
        source.disconnect()


@pytest.mark.parametrize(
    "resume_order", [tuple(range(7)), (1, 0, 2, 3, 4, 5, 6), tuple(range(1, 7))]
)
def test_emg_only_auto_resume_across_device_reboot_is_monotonic_with_0x40_and_zero_probes(
    tmp_path: Path, resume_order: tuple[int, ...],
) -> None:
    """emg_only auto-resume verifies identity+rate, survives reboot clock reset monotonically."""
    p2, p4, source, transport, clock, cfg = _make_ble_p2_and_p4(
        tmp_path, mode="emg_only", auto_resume=True, clock_probe_interval_sec=0.01
    )
    cfg.emg.reorder_window_seconds = 0.15
    sid = "emg_only_reboot_resume"
    _send_cmd(
        p4,
        ProcessRole.P4_STORAGE,
        ControlCommandType.START_SESSION,
        {"session_id": sid, "mode": "emg_only", "config": cfg.to_dict()},
    )
    _send_cmd(
        p2,
        ProcessRole.P2_EMG,
        ControlCommandType.START_SESSION,
        {
            "session_id": sid,
            "mode": "emg_only",
            "config": cfg.to_dict(),
            "emg_only_auto_resume_on_disconnect": True,
        },
    )
    assert V5Opcode.CLOCK_PROBE not in transport.written_opcodes

    # Segment 1: 42 samples (slots 0..41), device clock starting at 5_000_000 us
    stream_1 = source.active_stream_id
    for idx in range(7):
        transport.push_fad3_packet(
            _make_v5_fad3_packet(
                stream_id=stream_1,
                pkt_seq=idx,
                start_slot=idx * 6,
                t0_us=5_000_000 + idx * 6000,
                count=6,
            )
        )
        clock.sleep(0.006)
        p2.acquire_and_process_once(0.0)
        p4.drain_and_write_once()

    # Unexpected disconnect + device reboot (device clock resets to 0, boot_id changes, same UID!)
    transport.simulate_unexpected_disconnect()
    p2.acquire_and_process_once(0.0)
    disc_evs = _drain_events(p2._status_queue)
    link_ev = next(ev for ev in disc_evs if ev.event_type == StatusEventType.EMG_LINK_STATE)
    assert link_ev.payload["state"] == "disconnected_reconnecting"
    assert link_ev.payload["has_disconnect"] is True
    assert link_ev.payload["disconnect_count"] == 1
    assert "数据存在断联" in link_ev.payload["banner_text"]
    assert p2.session_active is True

    # Simulate wristband reboot: clock resets to 0, boot_id increments, same UID & rate
    transport.boot_id += 1
    reuse_id = 0 not in resume_order
    if reuse_id:
        transport._last_stream_id = 0
    transport._dev_clock_us = 0
    clock.sleep(2.5)  # 2.5 s host wall-clock disconnect gap

    # Trigger reconnect + identity/config verification + Phase 2 resume
    p2.acquire_and_process_once(0.0)
    resumed_evs = _drain_events(p2._status_queue)
    resumed_link = next(ev for ev in resumed_evs if ev.event_type == StatusEventType.EMG_LINK_STATE)
    assert resumed_link.payload["state"] == "reconnected_resumed"
    assert resumed_link.payload["has_disconnect"] is True
    assert resumed_link.payload["disconnect_count"] == 1
    stream_2 = source.active_stream_id
    assert stream_2 != 0 and (stream_2 == stream_1) == reuse_id

    # Segment 2 starts at slot zero even if its first packet arrives late or never.
    for idx in resume_order:
        transport.push_fad3_packet(
            _make_v5_fad3_packet(
                stream_id=stream_2,
                pkt_seq=idx,
                start_slot=idx * 6,
                t0_us=idx * 6000,
                count=6,
                adc_offset=33500,
            )
        )
        clock.sleep(0.006)
        p2.acquire_and_process_once(0.0)
        p4.drain_and_write_once()

    # Stop cleanly
    stop_evs = _send_cmd(p2, ProcessRole.P2_EMG, ControlCommandType.STOP_SESSION)
    stop_payload = stop_evs[-1].payload
    assert stop_payload["disconnect_count"] == 1
    assert stop_payload["tail_integrity"] == "unknown"
    assert stop_payload["clock_probe_count"] == 0
    assert V5Opcode.CLOCK_PROBE not in transport.written_opcodes

    bundle = _stop_emg_only_storage(p4, sid, stop_payload)
    summary = build_session_stop_summary(
        session={"session_id": sid, "collection_mode": "emg_only"}, emg_stop=stop_payload,
        vision_stop={}, storage_payload={"bundle_summary": bundle}, save_failed=False,
    )
    assert summary["written_raw_samples"] == 42 + 6 * len(resume_order)
    assert summary["planned_slots"] is summary["raw_gap_ratio"] is None
    assert summary["device_missed_slots"] is summary["air_unknown_slots"] is None
    assert summary["should_popup"] and not summary["upload_eligible"]
    zip_path = Path(bundle["zip_path"])

    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read(MANIFEST_FILENAME).decode("utf-8"))
        quality = json.loads(zf.read(QUALITY_FILENAME).decode("utf-8"))

        # Verify monotonic relative seconds across device reboot clock reset
        raw_lines = zf.read("emg_raw.csv").decode("utf-8").strip().splitlines()
        emg_lines = zf.read("emg.csv").decode("utf-8").strip().splitlines()
        raw_ts = np.array([float(line.split(",")[0]) for line in raw_lines[1:]], dtype=np.float64)
        emg_ts = np.array([float(line.split(",")[0]) for line in emg_lines[1:]], dtype=np.float64)
        expected_rows = 42 + 6 * len(resume_order)
        assert len(raw_ts) == len(emg_ts) == expected_rows
        assert np.all(np.diff(raw_ts) > 0.0), "Raw timestamps must be strictly monotonic on reboot"
        assert np.all(np.diff(emg_ts) > 0.0), "EMG timestamps must be strictly monotonic on reboot"
        assert (raw_ts[42] - raw_ts[41]) >= 2.0, "Host-clock disconnect gap must advance timeline"

        # Verify 0x40 BIT_AFTER_EPOCH_BREAK emitted at resumed segment start
        status = decode_rle_status(
            io.StringIO(zf.read("emg_status.rle.csv").decode("utf-8")), expected_rows=len(emg_ts)
        )
        assert (int(status[42]) & BIT_AFTER_EPOCH_BREAK) != 0

        # Verify disconnect_gap in emg_quality_intervals.csv & disconnect_unknown in slot gaps
        iv_rows = list(
            csv.DictReader(io.StringIO(zf.read("emg_quality_intervals.csv").decode("utf-8")))
        )
        assert any(row["interval_type"] == "disconnect_gap" for row in iv_rows)

        gap_rows = list(
            csv.DictReader(io.StringIO(zf.read(EMG_SLOT_GAPS_FILENAME).decode("utf-8")))
        )
        assert any(row["reason"] == "disconnect_unknown" for row in gap_rows)

        assert manifest["raw_slot_segments"] == stop_payload["raw_slot_segments"]
        first, second = manifest["raw_slot_segments"]
        assert (first["stream_id"], first["start_slot"], first["end_slot"]) == (stream_1, 0, 42)
        assert (second["stream_id"], second["start_slot"], second["end_slot"]) == (stream_2, 0, 42)
        assert second["clock_epoch"] != first["clock_epoch"]
        assert not second["tail_verified"]
        assert stop_payload["confirmed_missing_slots"] == 84 - expected_rows
        resumed_gaps = [row for row in gap_rows if int(row["clock_epoch"]) == second["clock_epoch"]]
        assert len(resumed_gaps) == int(0 not in resume_order)
        if resumed_gaps:
            gap, = resumed_gaps
            assert int(gap["stream_id"]) == stream_2
            assert (int(gap["start_slot"]), int(gap["end_slot"])) == (0, 6)
        assert not first["tail_verified"]
        assert manifest["tail_integrity"] == "unknown"
        assert manifest["upload_eligibility"] == "local_only_emg_only"
        assert quality["disconnect_count"] == 1


@pytest.mark.parametrize(
    "mismatch_kind",
    ["different_uid", "different_rate", "different_effective_rate", "stop_while_reconn"],
)
def test_emg_only_auto_resume_rejects_mismatched_identity_or_rate_and_handles_stop(
    tmp_path: Path, mismatch_kind: str
) -> None:
    p2, p4, source, transport, clock, cfg = _make_ble_p2_and_p4(
        tmp_path, mode="emg_only", auto_resume=True
    )
    sid = f"emg_only_{mismatch_kind}"
    _send_cmd(
        p4,
        ProcessRole.P4_STORAGE,
        ControlCommandType.START_SESSION,
        {"session_id": sid, "mode": "emg_only", "config": cfg.to_dict()},
    )
    _send_cmd(
        p2,
        ProcessRole.P2_EMG,
        ControlCommandType.START_SESSION,
        {
            "session_id": sid,
            "mode": "emg_only",
            "config": cfg.to_dict(),
            "emg_only_auto_resume_on_disconnect": True,
        },
    )
    stream_1 = source.active_stream_id
    transport.push_fad3_packet(
        _make_v5_fad3_packet(stream_id=stream_1, pkt_seq=0, start_slot=0, t0_us=1_000_000, count=6)
    )
    clock.sleep(0.01)
    p2.acquire_and_process_once(0.0)
    p4.drain_and_write_once()

    transport.simulate_unexpected_disconnect()
    p2.acquire_and_process_once(0.0)
    _drain_events(p2._status_queue)
    clock.sleep(1.0)

    if mismatch_kind == "different_uid":
        transport.device_uid = 0xAABBCCDDEEFF0011  # Different physical wristband!
        p2.acquire_and_process_once(0.0)
        evs = _drain_events(p2._status_queue)
        assert any(
            ev.event_type == StatusEventType.EMG_LINK_STATE
            and ev.payload.get("state") == "resume_rejected"
            for ev in evs
        )
        assert any(ev.event_type == StatusEventType.ERROR and ev.payload.get("resume_rejected")
                   for ev in evs)
        stop_ev = next(ev for ev in evs if ev.event_type == StatusEventType.SESSION_STOPPED)
        assert stop_ev.payload["resume_rejected"] is True
        assert p2.session_active is False
        assert transport.executed_start_count == 1  # Never started Phase 2 on mismatched UID!
    elif mismatch_kind == "different_rate":
        # Device no longer supports the session's original 1000 Hz rate code (bit 2)
        transport.supported_rates_mask = 0x01  # Only 250 Hz supported
        p2.acquire_and_process_once(0.0)
        evs = _drain_events(p2._status_queue)
        stop_ev = next(ev for ev in evs if ev.event_type == StatusEventType.SESSION_STOPPED)
        assert stop_ev.payload["resume_rejected"] is True
        assert p2.session_active is False
        assert transport.executed_start_count == 1
    elif mismatch_kind == "different_effective_rate":
        # Device accepts SET_CONFIG but returns a mismatched effective rate_code (500 Hz = 1)
        transport.override_set_config_rate_code = 1
        p2.acquire_and_process_once(0.0)
        evs = _drain_events(p2._status_queue)
        stop_ev = next(ev for ev in evs if ev.event_type == StatusEventType.SESSION_STOPPED)
        assert stop_ev.payload["resume_rejected"] is True
        assert p2.session_active is False
        assert source.is_connected is False
    else:
        # User clicks Stop while still reconnecting (device never comes back)
        transport.connect_failures_remaining = 99
        stop_evs = _send_cmd(p2, ProcessRole.P2_EMG, ControlCommandType.STOP_SESSION)
        stop_ev = stop_evs[-1]
        assert stop_ev.event_type == StatusEventType.SESSION_STOPPED
        assert stop_ev.payload["tail_integrity"] == "unknown"
        assert p2.session_active is False

    # Captured Segment 1 still finalizes cleanly into local ZIP
    p4_evs = _send_cmd(
        p4,
        ProcessRole.P4_STORAGE,
        ControlCommandType.STOP_SESSION,
        {
            "session_id": sid,
            "producers_complete": True,
            "emg_batches_enqueued": stop_ev.payload["data_accounting"]["enqueued"],
            "emg_samples_enqueued": stop_ev.payload["sample_accounting"]["enqueued"],
            "standardized_rows": stop_ev.payload["standardized_rows"],
            "tail_integrity": stop_ev.payload["tail_integrity"],
            "disconnect_count": stop_ev.payload["disconnect_count"],
        },
    )
    assert p4_evs[-1].event_type == StatusEventType.SESSION_STOPPED
    assert p4_evs[-1].payload["bundle_summary"]["emg_raw_rows"] == 6


# ---------------------------------------------------------------------------
# 3. P3 -> P4 Discrete Event Terminal Closure (P0-3)
# ---------------------------------------------------------------------------


def test_discrete_event_terminal_closure_normal_and_overflow_caught(tmp_path: Path) -> None:
    """Verify exact closure equations on normal flow & failure capture on queue drop_overflow."""
    # Case A: Normal discrete flow over shared vision_data_queue (real supervisor topology)
    cfg = AppConfig(
        data_root_dir=str(tmp_path / "disc_ok"),
        collection_mode="discrete",
        emg=EmgConfig(source_kind="ble", sample_rate_hz=1000, tick_unit="us"),
        vision=VisionConfig(source_kind="synthetic"),
    )
    shared_vis_q: queue.Queue = queue.Queue(maxsize=64)
    p3 = P3VisionRuntime(
        cfg,
        queue.Queue(),
        queue.Queue(),
        vision_data_queue=shared_vis_q,
        enable_shm_preview=False,
        async_inference=False,
    )
    p4 = P4StorageRuntime(
        cfg,
        queue.Queue(),
        queue.Queue(),
        vision_data_queue=shared_vis_q,
        discrete_event_queue=None,  # Explicitly None just like ProcessSupervisor!
        run_gc_on_startup=False,
    )
    try:
        base_ns = 30 * NS_PER_SEC
        _send_cmd(
            p4,
            ProcessRole.P4_STORAGE,
            ControlCommandType.START_SESSION,
            {"session_id": "disc_ok", "mode": "discrete", "sample_rate_hz": 1000},
        )
        # Ingest EMG anchors
        n = 500
        slots = np.arange(n, dtype=np.int64)
        t_s = slots / 1000.0
        t_host = base_ns + slots * 1_000_000
        p4.ingest_emg_batch(
            EmgBatch(
                source_kind="ble",
                device_id="AA:BB:CC:DD:EE:01",
                seq_start=0,
                t_host_mono_ns=t_host,
                t_device_s=t_s,
                raw_uv=np.full((n, 16), 20.0),
                t_stream_s=t_s,
                tick_raw=1_000_000 + slots * 1000,
                tick_unit="us",
                wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
                stream_id=1,
                slot_nums=slots,
            )
        )
        events = [
            DiscreteGestureEvent(
                0.0, 0.0, "握拳", "gesture", 1, 1,
                onset_host_mono_ns=base_ns + 50_000_000,
                offset_host_mono_ns=base_ns + 150_000_000,
                detection_status=DiscreteDetectionStatus.DETECTED,
            ),
            DiscreteGestureEvent(
                0.0, 0.0, "张开", "gesture", 2, 2,
                onset_host_mono_ns=None,
                offset_host_mono_ns=None,
                detection_status=DiscreteDetectionStatus.TIMEOUT_NO_MOTION,
            ),
            DiscreteGestureEvent(
                0.0, 0.0, "左翻", "gesture", 3, 3,
                onset_host_mono_ns=base_ns + 200_000_000,
                offset_host_mono_ns=base_ns + 300_000_000,
                detection_status=DiscreteDetectionStatus.TIMEOUT_TRUNCATED,
            ),
            DiscreteGestureEvent(
                0.0, 0.0, "右翻", "gesture", 4, 4,
                onset_host_mono_ns=base_ns + 320_000_000,
                offset_host_mono_ns=base_ns + 420_000_000,
                detection_status=DiscreteDetectionStatus.DETECTED,
            ),
        ]
        for ev in events:
            p3._enqueue_discrete_event(ev)

        p3_tel = p3.build_telemetry_payload()
        assert p3_tel["generated_events"] == 4
        assert p3_tel["enqueued_events"] == 4
        assert p3_tel["event_queue_drop_overflow"] == 0

        stop_evs = _send_cmd(
            p4,
            ProcessRole.P4_STORAGE,
            ControlCommandType.STOP_SESSION,
            {
                "session_id": "disc_ok",
                "vision_diagnostics": p3_tel["diagnostics"],
                "discrete_events_generated": p3_tel["generated_events"],
                "discrete_events_enqueued": p3_tel["discrete_event_accounting"]["enqueued"],
                "discrete_event_drop_overflow": p3_tel["event_queue_drop_overflow"],
            },
        )
        assert stop_evs[-1].event_type == StatusEventType.SESSION_STOPPED
        zip_path = Path(stop_evs[-1].payload["bundle_summary"]["zip_path"])
        with zipfile.ZipFile(zip_path, "r") as zf:
            quality = json.loads(zf.read(QUALITY_FILENAME).decode("utf-8"))
            closure = quality["discrete_event_closure"]
            assert closure["generated_events"] == 4
            assert closure["enqueued_events"] == 4
            assert closure["event_queue_drop_overflow"] == 0
            assert closure["p4_events_received"] == 4
            assert closure["events_timing_rows"] == 4
            assert closure["events_csv_rows"] == 2
            assert closure["complete_detected_trials"] == 2
            assert closure["conserved"] is True
            assert closure["complete"] is True

            ev_rows = list(csv.DictReader(io.StringIO(zf.read("events.csv").decode("utf-8"))))
            timing_rows = list(
                csv.DictReader(io.StringIO(zf.read("events_timing.csv").decode("utf-8")))
            )
            assert len(ev_rows) == 2
            assert len(timing_rows) == 4
    finally:
        p3.close_resources()

    # Case B: Queue overflow drops discrete events -> P4 MUST catch & mark incomplete (.recovery)
    tiny_q: queue.Queue = queue.Queue(maxsize=1)
    cfg_ovf = replace(cfg, data_root_dir=str(tmp_path / "disc_ovf"))
    p3_ovf = P3VisionRuntime(
        cfg_ovf,
        queue.Queue(),
        queue.Queue(),
        vision_data_queue=tiny_q,
        enable_shm_preview=False,
        async_inference=False,
    )
    p4_ovf = P4StorageRuntime(
        cfg_ovf,
        queue.Queue(),
        queue.Queue(),
        vision_data_queue=tiny_q,
        run_gc_on_startup=False,
    )
    try:
        _send_cmd(
            p4_ovf,
            ProcessRole.P4_STORAGE,
            ControlCommandType.START_SESSION,
            {"session_id": "disc_ovf", "mode": "discrete", "sample_rate_hz": 1000},
        )
        for trial in range(1, 4):
            p3_ovf._enqueue_discrete_event(
                DiscreteGestureEvent(
                    0.0, 0.0, f"动作{trial}", "gesture", trial, trial,
                    onset_host_mono_ns=base_ns + trial * 10_000_000,
                    offset_host_mono_ns=base_ns + trial * 10_000_000 + 5_000_000,
                    detection_status=DiscreteDetectionStatus.DETECTED,
                )
            )
        p3_tel = p3_ovf.build_telemetry_payload()
        assert p3_tel["generated_events"] == 3
        assert p3_tel["enqueued_events"] == 1
        assert p3_tel["event_queue_drop_overflow"] == 2

        err_evs = _send_cmd(
            p4_ovf,
            ProcessRole.P4_STORAGE,
            ControlCommandType.STOP_SESSION,
            {
                "session_id": "disc_ovf",
                "vision_diagnostics": p3_tel["diagnostics"],
                "discrete_events_generated": p3_tel["generated_events"],
                "discrete_events_enqueued": p3_tel["discrete_event_accounting"]["enqueued"],
                "discrete_event_drop_overflow": p3_tel["event_queue_drop_overflow"],
            },
        )
        assert err_evs[-1].event_type == StatusEventType.ERROR
        assert "overflow" in err_evs[-1].payload["error"].lower()
        assert not (tmp_path / "disc_ovf" / "disc_ovf.zip").exists()
        assert (tmp_path / "disc_ovf" / "disc_ovf.recovery" / "recovery.json").is_file()
    finally:
        p3_ovf.close_resources()


# ---------------------------------------------------------------------------
# 4. schema_version="1.2" Bundle, emg_slot_gaps.csv, ZIP64 & 1.2x Disk Pre-check
# ---------------------------------------------------------------------------


def test_bundle_12_schema_units_slot_gaps_timing_zip64_and_resampling_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1024)

    # A. Standard physical uV bundle with 0 gaps (emg_slot_gaps.csv header still emitted)
    zip_uv = _build_v12_bundle(
        tmp_path / "uv",
        session_id="v12_uv_zero_gaps",
        mode="continuous",
        emg_source_kind="ble",
        vision_source_kind="opencv",
        enable_normalize=False,
    )
    with zipfile.ZipFile(zip_uv, "r") as zf:
        assert zf.testzip() is None
        manifest = json.loads(zf.read(MANIFEST_FILENAME).decode("utf-8"))
        quality = json.loads(zf.read(QUALITY_FILENAME).decode("utf-8"))
        assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION == "1.2"
        assert manifest["file_format"] == BUNDLE_FILE_FORMAT
        assert manifest["producer"] == __producer__
        assert manifest["emg_source_kind"] == "ble"
        assert manifest["vision_source_kind"] == "opencv"
        assert manifest["is_simulated_session"] is False
        assert manifest["tail_integrity"] == "verified"
        assert manifest["upload_eligibility"] == "eligible"
        assert manifest["recording_duration_sec"] == 120.0
        assert "processing_snapshot" in manifest
        assert manifest["processing_snapshot"]["grid_mapping"] == "v5_slot_direct_1to1"
        assert len(manifest["raw_slot_segments"]) == 1
        assert manifest["raw_slot_segments"][0]["tail_verified"] is True

        files_by_stream = {f["stream"]: f for f in manifest["files"]}
        assert files_by_stream["emg"]["units"] == "uV"
        assert files_by_stream["emg"]["voltage_scale_to_v"] == 1e-6
        assert files_by_stream["emg_raw"]["units"] == "uV"
        assert files_by_stream["emg_raw"]["voltage_scale_to_v"] == 1e-6
        assert files_by_stream["emg_slot_gaps"]["path"] == EMG_SLOT_GAPS_FILENAME
        assert files_by_stream["emg_slot_gaps"]["rows"] == 0

        gap_lines = zf.read(EMG_SLOT_GAPS_FILENAME).decode("utf-8").strip().splitlines()
        assert tuple(gap_lines[0].split(",")) == EMG_SLOT_GAP_COLUMNS
        assert len(gap_lines) == 1  # Header-only when 0 gaps

        timing_lines = zf.read(EMG_TIMING_FILENAME).decode("utf-8").strip().splitlines()
        assert tuple(timing_lines[0].split(",")) == EMG_TIMING_COLUMNS
        assert len(timing_lines) == 251
        first_row = timing_lines[1].split(",")
        assert int(first_row[1]) == 0  # integer slot
        assert int(first_row[4]) == 1_000_000  # integer 64-bit device_us

        assert quality["schema_version"] == QUALITY_SCHEMA_VERSION == "1.2"
        assert quality["emg_slot_gap_count"] == 0
        assert quality["stable_usable_seconds"] > 0.0
        assert quality["raw_supported_200ms_windows"] >= 1
        assert "adc_rail_hit_samples" in quality
        assert "all_channel_rail_runs" in quality
        assert "alignment_confidence" in quality

    # Reviewer compatibility check (7-column emg_timing.csv + 8-column emg_slot_gaps.csv)
    with zipfile.ZipFile(zip_uv, "r") as zf:
        manifest = json.loads(zf.read(MANIFEST_FILENAME).decode("utf-8"))
        quality = json.loads(zf.read(QUALITY_FILENAME).decode("utf-8"))
        counts = {"emg.csv": 250, "emg_raw.csv": 250, "emg_timing.csv": 250}
        checks, errors = inspect_dual_stream(zf, manifest, quality, counts, None)
        assert errors == {}, f"inspect_dual_stream reported errors: {errors}"
        assert all(checks.values())

    # B. Normalized bundle (units="dimensionless", voltage_scale_to_v=None) + slot gap normalization
    gaps = (
        SlotGapInterval(
            clock_epoch=0, stream_id=1, start_slot=50, end_slot=55,
            settled_host_ns=50 * NS_PER_SEC + 55_000_000,
            start_s=0.05, end_s=0.055, reason="reorder_timeout",
        ),
        SlotGapInterval(
            clock_epoch=0, stream_id=1, start_slot=120, end_slot=130,
            settled_host_ns=50 * NS_PER_SEC + 130_000_000,
            start_s=0.12, end_s=0.13, reason="dev_spi_err",
        ),
    )
    zip_norm = _build_v12_bundle(
        tmp_path / "norm",
        session_id="v12_norm_gaps",
        mode="emg_only",
        emg_source_kind="ble",
        enable_normalize=True,
        slot_gaps=gaps,
    )
    with zipfile.ZipFile(zip_norm, "r") as zf:
        manifest = json.loads(zf.read(MANIFEST_FILENAME).decode("utf-8"))
        files_by_stream = {f["stream"]: f for f in manifest["files"]}
        assert files_by_stream["emg"]["units"] == "dimensionless"
        assert "voltage_scale_to_v" in files_by_stream["emg"]
        assert files_by_stream["emg"]["voltage_scale_to_v"] is None

        gap_rows = list(
            csv.DictReader(io.StringIO(zf.read(EMG_SLOT_GAPS_FILENAME).decode("utf-8")))
        )
        assert len(gap_rows) == 2
        assert gap_rows[0]["reason"] == "link_or_late"
        assert int(gap_rows[0]["gap_slots"]) == 5
        assert gap_rows[1]["reason"] == "dev_spi_err"
        assert int(gap_rows[1]["gap_slots"]) == 10


def test_disk_space_1_2x_precheck_refuses_pack_and_preserves_partial_intact(
    tmp_path: Path,
) -> None:
    """When free disk < 1.2 * staging_bytes, pack MUST fail & keep .partial 100% intact."""
    data_root = tmp_path / "low_disk_sessions"
    with pytest.raises(InsufficientDiskSpaceError) as exc_info:
        _build_v12_bundle(
            data_root,
            session_id="low_disk_01",
            mode="emg_only",
            free_bytes_provider=lambda _p: 1024,  # Far below 1.2 * staging dir bytes
        )
    err = exc_info.value
    assert err.required_bytes >= int(err.staging_bytes * 1.2)
    assert err.free_bytes == 1024
    partial_dir = data_root / "low_disk_01.partial"
    assert partial_dir.is_dir()
    assert (partial_dir / "emg_raw.csv").stat().st_size > 0
    assert (partial_dir / "emg.csv").stat().st_size > 0
    assert not (data_root / "low_disk_01.zip").exists()
    assert not (data_root / "low_disk_01.zip.partial").exists()

    # DEC-030 GC MUST protect this unpacked .partial across every sweep!
    gc = StorageGarbageCollector(data_root)
    res_start = gc.run_startup_sweep()
    res_one = gc.run_one_click_cleanup(clean_uploaded_cache=True, clean_all_raw_videos=True)
    assert partial_dir.is_dir()
    assert str(partial_dir) in res_start.protected_unpacked_partial_paths
    assert str(partial_dir) in res_one.protected_unpacked_partial_paths
    unpacked = gc.list_unpacked_sessions()
    assert len(unpacked) == 1
    assert unpacked[0].session_id == "low_disk_01"
    assert unpacked[0].status == "incomplete_unpacked"
    assert unpacked[0].upload_allowed is False

    # Also verify P4StorageRuntime.handle_command(STOP_SESSION) preserves .partial without
    # renaming or deleting it when disk space is insufficient.
    p4_root = tmp_path / "p4_low_disk"
    p4 = P4StorageRuntime(
        AppConfig(data_root_dir=str(p4_root), collection_mode="emg_only"),
        queue.Queue(),
        queue.Queue(),
        run_gc_on_startup=False,
    )
    _send_cmd(
        p4,
        ProcessRole.P4_STORAGE,
        ControlCommandType.START_SESSION,
        {"session_id": "p4_low_disk_01", "mode": "emg_only"},
    )
    assert p4.writer is not None
    p4.writer._free_bytes_provider = lambda _p: 512
    slots = np.arange(32, dtype=np.int64)
    p4.ingest_emg_batch(
        EmgBatch(
            source_kind="ble",
            device_id="AA:BB:CC:DD:EE:01",
            seq_start=0,
            t_host_mono_ns=50 * NS_PER_SEC + slots * 1_000_000,
            t_device_s=slots / 1000.0,
            raw_uv=np.full((32, 16), 10.0),
            t_stream_s=slots / 1000.0,
            tick_raw=1_000_000 + slots * 1000,
            tick_unit="us",
            wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
            stream_id=1,
            slot_nums=slots,
        )
    )
    stop_evs = _send_cmd(
        p4,
        ProcessRole.P4_STORAGE,
        ControlCommandType.STOP_SESSION,
        {"session_id": "p4_low_disk_01"},
    )
    assert stop_evs[-1].event_type == StatusEventType.ERROR
    assert stop_evs[-1].payload["error_code"] == "insufficient_disk_space"
    assert (p4_root / "p4_low_disk_01.partial" / "emg_raw.csv").is_file()
    assert not (p4_root / "p4_low_disk_01.recovery").exists()
    assert not (p4_root / "p4_low_disk_01.zip").exists()


# ---------------------------------------------------------------------------
# 5. DEC-030 GC Zero Accidental Deletion & Unpacked Session Listing
# ---------------------------------------------------------------------------


def test_dec030_gc_protects_unique_unpacked_partials_across_all_sweeps(tmp_path: Path) -> None:
    data_root = tmp_path / "dec030"
    data_root.mkdir()

    # 1. Force-killed .partial WITHOUT recovery.json, containing non-empty emg_raw.csv, NO ZIP
    crash_unique = data_root / "force_killed_no_marker.partial"
    crash_unique.mkdir()
    (crash_unique / "emg_raw.csv").write_text(
        "timestamp,emg_ch0\n0.000000,12.5\n0.001000,13.0\n", encoding="utf-8"
    )

    # 2. .partial WITH recovery.json, NO ZIP
    with_marker = data_root / "has_recovery_marker.partial"
    with_marker.mkdir()
    (with_marker / "recovery.json").write_text('{"error": "test"}\n', encoding="utf-8")

    # 3. .recovery directory
    recovery_dir = data_root / "preserved_err.recovery"
    recovery_dir.mkdir()
    (recovery_dir / "emg_raw.csv").write_text("timestamp,emg_ch0\n0.0,1.0\n", encoding="utf-8")

    # 4. .partial with corrupt/0-byte .zip on disk -> MUST STILL BE PROTECTED!
    corrupt_zip_partial = data_root / "corrupt_zip_sibling.partial"
    corrupt_zip_partial.mkdir()
    (corrupt_zip_partial / "emg.csv").write_text("timestamp,emg_ch0\n0.0,5.0\n", encoding="utf-8")
    (data_root / "corrupt_zip_sibling.zip").write_bytes(b"not-a-valid-zip")

    # 5. Empty .partial & header-only .partial -> safe to reclaim!
    empty_partial = data_root / "empty_dir.partial"
    empty_partial.mkdir()
    header_only_partial = data_root / "header_only.partial"
    header_only_partial.mkdir()
    (header_only_partial / "emg_raw.csv").write_text(
        "timestamp,emg_ch0,emg_ch1\n", encoding="utf-8"
    )

    # 6. Orphan .partial whose valid completed formal ZIP ALREADY exists -> safe to reclaim!
    packaged_partial = data_root / "already_packaged.partial"
    packaged_partial.mkdir()
    (packaged_partial / "emg_raw.csv").write_text("timestamp,emg_ch0\n0.0,9.0\n", encoding="utf-8")
    with zipfile.ZipFile(data_root / "already_packaged.zip", "w") as zf:
        zf.writestr("manifest.json", '{"session_id": "already_packaged"}')

    # 7. Active session .partial
    active_partial = data_root / "live_recording.partial"
    active_partial.mkdir()
    (active_partial / "emg_raw.csv").write_text("timestamp,emg_ch0\n0.0,7.0\n", encoding="utf-8")

    gc = StorageGarbageCollector(
        data_root,
        config=GarbageCollectionConfig(clean_partial_on_startup=True),
    )

    for res in (
        gc.run_startup_sweep(active_session_ids=("live_recording",)),
        gc.run_one_click_cleanup(
            active_session_ids=("live_recording",),
            clean_uploaded_cache=True,
            clean_all_raw_videos=True,
        ),
        gc.run_policy_sweep(
            active_session_ids=("live_recording",),
            clean_partials=True,
        ),
    ):
        assert crash_unique.is_dir()
        assert (crash_unique / "emg_raw.csv").is_file()
        assert with_marker.is_dir()
        assert recovery_dir.is_dir()
        assert corrupt_zip_partial.is_dir()
        assert active_partial.is_dir()
        assert (data_root / "already_packaged.zip").is_file()
        assert str(crash_unique) in res.protected_unpacked_partial_paths
        assert str(corrupt_zip_partial) in res.protected_unpacked_partial_paths

    # Empty, header-only, and already-packaged .partial dirs were safely reclaimed
    assert not empty_partial.exists()
    assert not header_only_partial.exists()
    assert not packaged_partial.exists()

    # Read-only listing exposes all 4 unique unpacked/recovery dirs with incomplete_unpacked status
    unpacked = gc.list_unpacked_sessions(active_session_ids=("live_recording",))
    by_sid = {item.session_id: item for item in unpacked}
    assert set(by_sid.keys()) == {
        "force_killed_no_marker",
        "has_recovery_marker",
        "preserved_err",
        "corrupt_zip_sibling",
    }
    assert all(item.status == "incomplete_unpacked" for item in unpacked)
    assert all(item.upload_allowed is False for item in unpacked)
    assert "emg_raw.csv" in by_sid["force_killed_no_marker"].files

    # Manual user-confirmed deletion removes ONLY selected item & rejects active/escape paths
    with pytest.raises(ValueError, match="active session"):
        gc.delete_unpacked_session("live_recording", active_session_ids=("live_recording",))
    with pytest.raises(ValueError, match="outside data_root_dir"):
        gc.delete_unpacked_session(tmp_path)
    assert gc.delete_unpacked_session("force_killed_no_marker") is True
    assert not crash_unique.exists()
    assert with_marker.is_dir()


# ---------------------------------------------------------------------------
# 6. Unified Upload Eligibility Gate (Pure Function + Single / Batch / Retry)
# ---------------------------------------------------------------------------


def test_unified_upload_eligibility_pure_function_blocks_all_rules() -> None:
    valid_manifest = {
        "schema": BUNDLE_SCHEMA,
        "schema_version": "1.2",
        "file_format": BUNDLE_FILE_FORMAT,
        "mode": "continuous",
        "emg_source_kind": "ble",
        "vision_source_kind": "opencv",
        "is_simulated_session": False,
        "tail_integrity": "verified",
        "recording_duration_sec": 3600.0,
    }
    assert evaluate_upload_eligibility(valid_manifest, {}, MAX_UPLOAD_SIZE_BYTES).eligible is True

    # 1. emg_only
    r1 = evaluate_upload_eligibility({**valid_manifest, "mode": "emg_only"}, {}, 1024)
    assert not r1.eligible and r1.code == "local_only_emg_only"

    # 2. Simulated sources (mock EMG / synthetic vision / is_simulated_session)
    for bad in (
        {"emg_source_kind": "mock"},
        {"vision_source_kind": "synthetic"},
        {"is_simulated_session": True},
    ):
        r2 = evaluate_upload_eligibility({**valid_manifest, **bad}, {}, 1024)
        assert not r2.eligible and r2.code == "local_only_simulated"

    # 3. tail_integrity != verified
    r3 = evaluate_upload_eligibility({**valid_manifest, "tail_integrity": "unknown"}, {}, 1024)
    assert not r3.eligible and r3.code == "local_only_integrity_unknown"

    # 4. recording_duration_sec > 3600.0
    r4 = evaluate_upload_eligibility(
        {**valid_manifest, "recording_duration_sec": MAX_UPLOAD_DURATION_SEC + 0.1}, {}, 1024
    )
    assert not r4.eligible and r4.code == "local_only_duration_exceeded"

    # 5. file_size > 2 GiB
    r5 = evaluate_upload_eligibility(valid_manifest, {}, MAX_UPLOAD_SIZE_BYTES + 1)
    assert not r5.eligible and r5.code == "local_only_size_exceeded"


def test_upload_gate_enforced_across_single_batch_and_resumable_retry(tmp_path: Path) -> None:
    """Single upload, batch upload, and resumable retry all block ineligible/corrupt ZIPs
    with ZERO HTTP requests, while admitting compliant real 1.2 bundles.
    """
    data_root = tmp_path / "upload_gate"
    ledger = SessionLedger(data_root)

    valid_zip = _build_v12_bundle(
        data_root,
        session_id="valid_real_cont",
        mode="continuous",
        emg_source_kind="ble",
        vision_source_kind="opencv",
        tail_integrity="verified",
        recording_duration_sec=120.0,
    )
    valid_disc_zip = _build_v12_bundle(
        data_root,
        session_id="valid_real_disc",
        mode="discrete",
        emg_source_kind="ble",
        vision_source_kind="opencv",
        tail_integrity="verified",
        recording_duration_sec=90.0,
    )
    emg_only_zip = _build_v12_bundle(
        data_root,
        session_id="blocked_emg_only",
        mode="emg_only",
        emg_source_kind="ble",
        tail_integrity="verified",
        recording_duration_sec=60.0,
    )
    mock_emg_zip = _build_v12_bundle(
        data_root,
        session_id="blocked_mock_emg",
        mode="continuous",
        emg_source_kind="mock",
        vision_source_kind="opencv",
        tail_integrity="verified",
        recording_duration_sec=60.0,
    )
    synth_vis_zip = _build_v12_bundle(
        data_root,
        session_id="blocked_synth_vis",
        mode="continuous",
        emg_source_kind="ble",
        vision_source_kind="synthetic",
        tail_integrity="verified",
        recording_duration_sec=60.0,
    )
    unknown_tail_zip = _build_v12_bundle(
        data_root,
        session_id="blocked_tail_unknown",
        mode="continuous",
        emg_source_kind="ble",
        vision_source_kind="opencv",
        tail_integrity="unknown",
        recording_duration_sec=60.0,
    )
    over_1h_zip = _build_v12_bundle(
        data_root,
        session_id="blocked_over_1h",
        mode="continuous",
        emg_source_kind="ble",
        vision_source_kind="opencv",
        tail_integrity="verified",
        recording_duration_sec=3601.0,
    )
    corrupt_zip = _build_v12_bundle(
        data_root,
        session_id="blocked_corrupt_sha",
        mode="continuous",
        emg_source_kind="ble",
        vision_source_kind="opencv",
        tail_integrity="verified",
        recording_duration_sec=60.0,
    )
    # Tamper with emg.csv inside corrupt_zip without updating manifest.files SHA-256
    corrupt_tmp = data_root / "corrupt_repack.zip"
    with zipfile.ZipFile(corrupt_zip, "r") as zin, zipfile.ZipFile(corrupt_tmp, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "emg.csv":
                data = data + b"tampered\n"
            zout.writestr(info.filename, data)
    corrupt_tmp.replace(corrupt_zip)

    records = {
        path.stem: ledger.register_bundle(path)
        for path in (
            valid_zip,
            valid_disc_zip,
            emg_only_zip,
            mock_emg_zip,
            synth_vis_zip,
            unknown_tail_zip,
            over_1h_zip,
            corrupt_zip,
        )
    }

    http_requests: list[tuple[str, str]] = []
    init_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_requests.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path.endswith("/uploads"):
            init_payloads.append(json.loads(request.content))
            return httpx.Response(
                201,
                json={
                    "uploadId": f"u-{len(init_payloads)}",
                    "chunkSize": 65536,
                    "uploadedChunks": [],
                },
            )
        if request.method == "PUT" and "/chunks/" in request.url.path:
            return httpx.Response(200, json={"receivedBytes": len(request.content)})
        if request.method == "POST" and request.url.path.endswith("/complete"):
            return httpx.Response(200, json={"status": "completed"})
        if request.method == "GET" and "/uploads/" in request.url.path:
            return httpx.Response(
                200, json={"status": "completed", "ingest_status": "succeeded", "experiment_id": 77}
            )
        return httpx.Response(404)

    client = AuthClient(
        "http://platform/api/v1",
        credentials=_MemoryCredentials(),
        transport=httpx.MockTransport(handler),
    )
    client._tokens = AuthTokens("access", "refresh")
    worker = ResumableUploadWorker(client, ledger, poll_interval=0.0, sleep=lambda _: None)

    # 1. Direct / single worker blocks all 6 bad bundles with ZERO HTTP calls
    expected_codes = {
        "blocked_emg_only": "local_only_emg_only",
        "blocked_mock_emg": "local_only_simulated",
        "blocked_synth_vis": "local_only_simulated",
        "blocked_tail_unknown": "local_only_integrity_unknown",
        "blocked_over_1h": "local_only_duration_exceeded",
        "blocked_corrupt_sha": "bundle_corrupted",
    }
    for sid, expected_code in expected_codes.items():
        with pytest.raises(UploadEligibilityError) as exc_info:
            worker.upload(records[sid])
        assert exc_info.value.code == expected_code
    assert http_requests == [], f"Ineligible bundles must fire 0 HTTP calls, saw {http_requests}"

    # 2. Resumable retry with pre-existing paused server upload_id STILL blocks before GET/PUT!
    corrupt_rec = records["blocked_corrupt_sha"]
    ledger.save_upload_job(
        "paused-retry-job",
        corrupt_rec.session_id,
        status="paused",
        upload_id="stale-server-upload-99",
        file_hash=corrupt_rec.sha256,
        bytes_sent=1024,
        total_bytes=corrupt_rec.size_bytes,
        error="paused",
    )
    with pytest.raises(UploadEligibilityError) as retry_exc:
        worker.upload(corrupt_rec)
    assert retry_exc.value.code == "bundle_corrupted"
    assert http_requests == [], "Resumable retry on corrupted bundle must fire 0 HTTP calls"

    # 3. Batch upload via CloudUploadManager skips ineligible items & uploads compliant 1.2 bundles
    manager = CloudUploadManager(client, ledger, max_concurrent_uploads=2)
    try:
        batch = manager.submit_bundles(
            [
                records["blocked_emg_only"],
                records["blocked_mock_emg"],
                records["blocked_synth_vis"],
                records["blocked_tail_unknown"],
                records["blocked_over_1h"],
                records["blocked_corrupt_sha"],
                records["valid_real_cont"],
                records["valid_real_disc"],
            ]
        )
        skipped_by_sid = {item.session_id: item.reason for item in batch.skipped}
        assert skipped_by_sid == {
            "blocked_emg_only": "local_only_emg_only",
            "blocked_mock_emg": "local_only_simulated",
            "blocked_synth_vis": "local_only_simulated",
            "blocked_tail_unknown": "local_only_integrity_unknown",
            "blocked_over_1h": "local_only_duration_exceeded",
        }
        accepted_by_sid = {item.session_id: item.future for item in batch.accepted}
        assert set(accepted_by_sid.keys()) == {
            "blocked_corrupt_sha",
            "valid_real_cont",
            "valid_real_disc",
        }
        # Corrupt bundle passed fast ledger metadata check, then blocked by full ZIP gate!
        with pytest.raises(UploadEligibilityError) as batch_corrupt_exc:
            accepted_by_sid["blocked_corrupt_sha"].result(timeout=5.0)
        assert batch_corrupt_exc.value.code == "bundle_corrupted"

        # Compliant real 1.2 continuous & discrete bundles succeed with bundleSchemaVersion == "1.2"
        res_cont = accepted_by_sid["valid_real_cont"].result(timeout=5.0)
        res_disc = accepted_by_sid["valid_real_disc"].result(timeout=5.0)
        assert res_cont.ingest_status == "succeeded"
        assert res_disc.ingest_status == "succeeded"
        assert len(init_payloads) == 2
        assert all(p["bundleSchemaVersion"] == "1.2" for p in init_payloads)

        # Single upload via CloudUploadManager.submit_bundle also rejects ineligible with 0 new HTTP
        before_calls = len(http_requests)
        fut = manager.submit_bundle(records["blocked_emg_only"])
        with pytest.raises(UploadEligibilityError) as single_exc:
            fut.result(timeout=5.0)
        assert single_exc.value.code == "local_only_emg_only"
        assert len(http_requests) == before_calls
    finally:
        manager.shutdown()
        manager.wait_closed(timeout=5.0)
