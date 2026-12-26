"""S019 regression tests (pure V5): EMG live preview, seamless cutover, and GUI sync."""

from __future__ import annotations

import csv
import io
import json
import multiprocessing as mp
import queue
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from emg_client.acceptance.ble import VirtualClock
from emg_client.config.models import AppConfig, EmgConfig, EmgResamplerConfig
from emg_client.contracts.ipc import ControlCommand, StatusEvent
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
)
from emg_client.emg.contracts import BleConstants, BleDeviceConfig, V5ErrCode, V5Opcode
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.emg.parser import encode_fad3_v5_packet, uv_to_raw_uint16
from emg_client.emg.quality_status import decode_rle_status
from emg_client.emg.ring_ipc import EmgWaveformShmReader, EmgWaveformShmWriter
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.processes.p4_storage import P4StorageRuntime
from emg_client.processes.supervisor import ProcessSupervisor
from emg_client.storage.bundle_writer import SessionBundleWriter


def _qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def _wait_qt(predicate: Callable[[], bool], timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Timed out waiting for Qt/workbench condition"
        QTest.qWait(25)


def _send_p2(
    runtime: P2EmgRuntime, kind: Command, payload: dict | None = None,
) -> list[StatusEvent]:
    runtime.handle_command(ControlCommand(kind, Role.P2_EMG, uuid.uuid4().hex, payload or {}))
    events: list[StatusEvent] = []
    while True:
        try:
            events.append(runtime._status_queue.get_nowait())
        except queue.Empty:
            break
    return events


def _constant_fad3_packet(
    start_tick: int,
    n_segments: int,
    uv_value: float,
    *,
    tick_step: int = 1000,
    stream_id: int = 1,
    packet_seq: int = 0,
    first_slot: int = 0,
) -> bytes:
    uv = np.full((n_segments, BleConstants.EMG_CHANNEL_COUNT), float(uv_value), dtype=np.float64)
    adc = uv_to_raw_uint16(uv)
    ticks_us = [start_tick + i * tick_step for i in range(n_segments)]
    return encode_fad3_v5_packet(
        stream_id=stream_id,
        packet_seq=packet_seq,
        first_slot=first_slot,
        timestamps_us=ticks_us,
        raw_adc=adc,
    )


def _make_ble_runtime(
    tmp_path: Path,
    *,
    transport: SimulatedBleGattTransport | None = None,
    sample_rate_hz: int = 1000,
    target_rate_hz: int = 500,
    tick_unit: str = "us",
    micro_batch_seconds: float = 0.0,
    shm_capacity: int = 4096,
):
    clock = VirtualClock()
    ble_transport = transport or SimulatedBleGattTransport(
        discovered_devices=[
            BleDiscoveredDevice(
                device_id="AA:BB:CC:DD:EE:01",
                name="wristband2-s019",
                rssi=-48,
                service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
            ),
        ]
    )
    highcut = min(450.0, target_rate_hz / 2.0 - 10.0)
    lowcut = min(20.0, max(1.0, highcut * 0.1))
    cfg = AppConfig(
        data_root_dir=str(tmp_path),
        emg=EmgConfig(
            reorder_window_seconds=0.0,  # S019 tests the immediate preview lifecycle.
            source_kind="ble",
            target_device_id="AA:BB:CC:DD:EE:01",
            sample_rate_hz=sample_rate_hz,
            tick_unit=tick_unit,
            bandpass_low_hz=lowcut,
            bandpass_high_hz=highcut,
            resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=target_rate_hz),
        ),
    )
    cfg.validate()
    source = BleakEmgSource(
        device_id="AA:BB:CC:DD:EE:01",
        sample_rate_hz=sample_rate_hz,
        ble_config=BleDeviceConfig(
            sampling_rate=sample_rate_hz,
            tick_unit=tick_unit,
            handshake_timeout_ms=100,
        ),
        transport=ble_transport,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
    )
    owner = EmgWaveformShmWriter.create(shm_capacity)
    reader = EmgWaveformShmReader(owner.spec)
    data_q: queue.Queue = queue.Queue()
    status_q: queue.Queue = queue.Queue()
    runtime = P2EmgRuntime(
        cfg,
        queue.Queue(),
        status_q,
        emg_data_queue=data_q,
        emg_waveform_spec=owner.spec,
        micro_batch_seconds=micro_batch_seconds,
        source=source,
        ble_transport=ble_transport,
    )
    return runtime, source, ble_transport, clock, owner, reader, data_q, status_q


# ---------------------------------------------------------------------------
# 1. P2 preview state machine (Mock + simulated BLE transport)
# ---------------------------------------------------------------------------


def test_p2_mock_preview_publishes_shm_without_touching_storage_or_accounting(tmp_path: Path):
    owner = EmgWaveformShmWriter.create(4096)
    reader = EmgWaveformShmReader(owner.spec)
    data_q: queue.Queue = queue.Queue()
    status_q: queue.Queue = queue.Queue()
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.reorder_window_seconds = 0.0
    runtime = P2EmgRuntime(
        cfg,
        queue.Queue(),
        status_q,
        emg_data_queue=data_q,
        emg_waveform_spec=owner.spec,
        realtime_mock_pacing=False,
    )
    try:
        events = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(cfg.emg)},
        )
        assert len(events) == 1
        ev = events[0]
        assert ev.event_type == Event.DEVICE_CONFIGURED
        assert ev.payload["is_connected"] is True
        assert ev.payload["is_streaming"] is True
        assert ev.payload["preview_enabled"] is True
        assert ev.payload["preview_active"] is True
        assert runtime.preview_active and not runtime.session_active

        for _ in range(15):
            assert runtime.acquire_and_process_once(0.0) is not None

        batches = reader.read_std()
        assert batches, "Preview must publish filtered waveform batches to SHM"
        assert all(b.sample_rate_hz == 1000 for b, _ in batches)
        assert all(b.filtered_uv is not None for b, _ in batches)

        assert data_q.empty(), "Preview must NEVER enqueue packets to P4 storage"
        assert runtime.data_accounting.produced == 0
        assert runtime.data_accounting.enqueued == 0
        assert runtime.sample_accounting.produced == 0
        assert runtime.standardized_accounting.produced == 0
        assert runtime.gui_accounting.enqueued > 0

        emitted = runtime.maybe_emit_heartbeat(now_mono=runtime._preview_start_mono + 0.15)
        assert emitted is True
        quality_ev = status_q.get_nowait()
        assert quality_ev.event_type == Event.EMG_QUALITY
        assert quality_ev.payload["preview_active"] is True
        assert quality_ev.payload["session_active"] is False
        assert quality_ev.payload["session_id"] is None
        assert quality_ev.payload["source_kind"] == "mock"
    finally:
        _send_p2(runtime, Command.SHUTDOWN)
        reader.close()
        owner.close()


def test_p2_ble_connect_preview_executes_phase1_and_phase2_with_legacy_compat(tmp_path: Path):
    runtime, source, transport, _clock, owner, reader, data_q, _status_q = _make_ble_runtime(
        tmp_path
    )
    try:
        # Legacy CONFIGURE_DEVICE without preview=True keeps Phase 1 only.
        events = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "emg_config": asdict(runtime.config.emg)},
        )
        assert events[-1].event_type == Event.DEVICE_CONFIGURED
        assert source.is_connected and not source.is_streaming
        assert not runtime.preview_active
        assert source.link_diagnostics.set_config_sent_count == 0
        assert source.link_diagnostics.start_stream_sent_count == 0

        # Explicit preview=True opens Phase 2 immediately without starting a session.
        events = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(runtime.config.emg)},
        )
        assert events[-1].event_type == Event.DEVICE_CONFIGURED
        assert events[-1].payload["preview_active"] is True
        assert source.is_connected and source.is_streaming
        assert transport.fad3_subscribed is True
        assert source.link_diagnostics.set_config_sent_count == 1
        assert source.link_diagnostics.start_stream_sent_count == 1

        sid = source.active_stream_id
        for idx in range(6):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    1_000_000 + idx * 10_000,
                    10,
                    180.0,
                    tick_step=1000,
                    stream_id=sid,
                    packet_seq=idx,
                    first_slot=idx * 10,
                )
            )
        assert runtime.acquire_and_process_once(0.0) is not None

        shown = reader.read_std()
        assert shown and sum(b.sample_count for b, _ in shown) > 0
        assert data_q.empty()
        assert runtime.data_accounting.produced == 0
        assert runtime.sample_accounting.produced == 0
        assert runtime.standardized_accounting.produced == 0
    finally:
        _send_p2(runtime, Command.SHUTDOWN)
        reader.close()
        owner.close()


def test_p2_preview_filter_hot_update_target_rate_and_hardware_rate_refresh(tmp_path: Path):
    runtime, source, transport, _clock, owner, reader, data_q, _status_q = _make_ble_runtime(
        tmp_path, sample_rate_hz=1000, target_rate_hz=500, tick_unit="us",
    )
    try:
        events = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(runtime.config.emg)},
        )
        assert events[-1].event_type == Event.DEVICE_CONFIGURED
        assert transport.connect_call_count == 1
        assert source.link_diagnostics.set_config_sent_count == 1
        assert source.link_diagnostics.start_stream_sent_count == 1
        assert source.link_diagnostics.stop_stream_sent_count == 0

        # 1) Filter hot update in preview: full_wave rectification without restarting BLE stream.
        fw_cfg = EmgPipelineConfig.from_emg_config(
            replace(runtime.config.emg, rectify_mode="full_wave", enable_bandpass=False),
            effective_rate=True,
        )
        upd = _send_p2(runtime, Command.UPDATE_CONFIG, {"pipeline_config": fw_cfg.to_dict()})
        assert upd[-1].event_type == Event.CONFIG_UPDATED
        assert source.link_diagnostics.stop_stream_sent_count == 0
        assert source.link_diagnostics.set_config_sent_count == 1

        sid = source.active_stream_id
        for idx in range(8):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    1_000_000 + idx * 10_000,
                    10,
                    -240.0,
                    tick_step=1000,
                    stream_id=sid,
                    packet_seq=idx,
                    first_slot=idx * 10,
                )
            )
        runtime.acquire_and_process_once(0.0)
        shown = reader.read_std()
        assert shown
        filtered = np.vstack([b.filtered_uv for b, _ in shown])
        assert np.all(filtered >= -1e-6), "Full-wave rectification must take effect in preview"
        assert np.max(filtered) > 100.0
        assert data_q.empty()

        # 2) Target sample rate change only (500 -> 250 Hz): keeps BLE stream alive, no V5 restart.
        new_target_emg = replace(
            runtime.config.emg,
            bandpass_low_hz=10.0,
            bandpass_high_hz=100.0,
            resampler=replace(runtime.config.emg.resampler, target_sample_rate_hz=250),
        )
        refreshed = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(new_target_emg)},
        )
        assert refreshed[-1].event_type == Event.DEVICE_CONFIGURED
        assert refreshed[-1].payload["preview_active"] is True
        assert source.link_diagnostics.stop_stream_sent_count == 0
        assert source.link_diagnostics.set_config_sent_count == 1
        assert source.link_diagnostics.start_stream_sent_count == 1
        assert transport.connect_call_count == 1
        reader.read_std()  # drain any prior cursor

        for idx in range(8):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    2_000_000 + idx * 10_000,
                    10,
                    150.0,
                    tick_step=1000,
                    stream_id=sid,
                    packet_seq=10 + idx,
                    first_slot=100 + idx * 10,
                )
            )
        runtime.acquire_and_process_once(0.0)
        shown_250 = reader.read_std()
        assert shown_250 and all(b.sample_rate_hz == 250 for b, _ in shown_250)
        assert data_q.empty()

        # 3) Hardware rate change (1000 -> 500 Hz): STOP -> SET_CONFIG(500) -> START.
        new_hw_emg = replace(
            new_target_emg,
            sample_rate_hz=500,
            resampler=replace(new_target_emg.resampler, target_sample_rate_hz=250),
        )
        hw_events = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(new_hw_emg)},
        )
        assert hw_events[-1].event_type == Event.DEVICE_CONFIGURED
        assert hw_events[-1].payload["sample_rate_hz"] == 500
        assert hw_events[-1].payload["preview_active"] is True
        assert transport.connect_call_count == 1, "Hardware rate change must not tear down GATT"
        assert transport.disconnect_call_count == 0
        assert source.link_diagnostics.stop_stream_sent_count == 1
        assert source.link_diagnostics.set_config_sent_count == 2
        assert source.link_diagnostics.last_configured_rate_hz == 500
        assert source.link_diagnostics.start_stream_sent_count == 2
        assert transport.written_opcodes[-3:] == [
            V5Opcode.STOP_STREAM,
            V5Opcode.SET_CONFIG,
            V5Opcode.START_STREAM,
        ]
        assert data_q.empty()
    finally:
        _send_p2(runtime, Command.SHUTDOWN)
        reader.close()
        owner.close()


def test_p2_ble_preview_set_config_rejection_stops_preview_without_reconnect_loop(tmp_path: Path):
    transport = SimulatedBleGattTransport(
        discovered_devices=[
            BleDiscoveredDevice(
                device_id="AA:BB:CC:DD:EE:01",
                name="wristband2-s019",
                rssi=-45,
                service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
            ),
        ]
    )
    runtime, source, transport, _clock, owner, reader, data_q, _status_q = _make_ble_runtime(
        tmp_path, transport=transport, sample_rate_hz=1000, target_rate_hz=500,
    )
    try:
        ok = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(runtime.config.emg)},
        )
        assert ok[-1].event_type == Event.DEVICE_CONFIGURED
        assert runtime.preview_active

        transport.reject_opcodes[V5Opcode.SET_CONFIG] = V5ErrCode.INVALID_PARAM
        bad_emg = replace(runtime.config.emg, sample_rate_hz=2000)
        failed = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(bad_emg)},
        )
        assert failed[-1].event_type == Event.ERROR
        payload = failed[-1].payload
        assert payload["preview_enabled"] is False
        assert payload["preview_active"] is False
        assert payload["is_connected"] is False
        assert payload["connection_requested"] is False
        assert payload["device_response"]["err_code"] == int(V5ErrCode.INVALID_PARAM)
        assert "腕带未接受这组设置" in payload["user_message"]
        assert Path(payload["diagnostic_path"]).is_file()
        assert not runtime.preview_enabled and not runtime.preview_active
        assert not runtime.session_active
        assert data_q.empty()

        # No silent retry or infinite reconnect loop after explicit firmware rejection.
        connects = transport.connect_call_count
        writes = len(transport.written_opcodes)
        for _ in range(5):
            runtime.maintain_idle_connection()
        assert transport.connect_call_count == connects
        assert len(transport.written_opcodes) == writes
    finally:
        _send_p2(runtime, Command.SHUTDOWN)
        reader.close()
        owner.close()


def test_p2_ble_preview_unexpected_disconnect_recovers_stream_without_p4_writes(tmp_path: Path):
    runtime, source, transport, _clock, owner, reader, data_q, _status_q = _make_ble_runtime(
        tmp_path, sample_rate_hz=1000, target_rate_hz=500,
    )
    try:
        ev = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(runtime.config.emg)},
        )
        assert ev[-1].event_type == Event.DEVICE_CONFIGURED
        assert runtime.preview_active

        transport.simulate_unexpected_disconnect()
        assert not source.is_connected and source.is_streaming

        # acquire_and_process_once drives Phase 1 + Phase 2 reconnect during preview.
        runtime.acquire_and_process_once(0.0)
        assert source.is_connected and source.is_streaming and runtime.preview_active
        assert source.link_diagnostics.reconnect_success_count == 1

        sid = source.active_stream_id
        for idx in range(6):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    5_000_000 + idx * 10_000,
                    10,
                    120.0,
                    tick_step=1000,
                    stream_id=sid,
                    packet_seq=idx,
                    first_slot=idx * 10,
                )
            )
        assert runtime.acquire_and_process_once(0.0) is not None
        assert reader.read_std()
        assert data_q.empty()
        assert runtime.sample_accounting.produced == 0
    finally:
        _send_p2(runtime, Command.SHUTDOWN)
        reader.close()
        owner.close()


def test_p2_ble_seamless_start_zero_preview_leakage_and_stop_resumes_preview(tmp_path: Path):
    runtime, source, transport, _clock, owner, reader, data_q, _status_q = _make_ble_runtime(
        tmp_path,
        sample_rate_hz=1000,
        target_rate_hz=500,
        tick_unit="us",
        micro_batch_seconds=1.0,  # Hold preview micro-batch to prove cutover discards it!
    )
    try:
        ev = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(runtime.config.emg)},
        )
        assert ev[-1].event_type == Event.DEVICE_CONFIGURED
        assert runtime.preview_active
        sid = source.active_stream_id

        # 1) Feed +2500 uV sentinel preview packets (micro-batcher + BLE queue).
        for idx in range(5):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    1_000_000 + idx * 10_000,
                    10,
                    2500.0,
                    tick_step=1000,
                    stream_id=sid,
                    packet_seq=idx,
                    first_slot=idx * 10,
                )
            )
        runtime.acquire_and_process_once(0.0)
        assert runtime._micro_batcher.sample_count > 0, (
            "Preview samples should sit in micro-batcher"
        )
        for idx in range(5, 8):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    1_000_000 + idx * 10_000,
                    10,
                    2500.0,
                    tick_step=1000,
                    stream_id=sid,
                    packet_seq=idx,
                    first_slot=idx * 10,
                )
            )
        assert source.notification_accounting()["pending"] == 3
        assert data_q.empty()

        cfg_before = source.link_diagnostics.set_config_sent_count
        start_before = source.link_diagnostics.start_stream_sent_count
        stop_before = source.link_diagnostics.stop_stream_sent_count

        # 2) START_SESSION with identical hardware params -> seamless cutover (zero re-handshake!).
        started = _send_p2(
            runtime,
            Command.START_SESSION,
            {"session_id": "seamless-zero-leak", "config": runtime.config.to_dict()},
        )
        assert len(started) == 1 and started[0].event_type == Event.SESSION_STARTED
        assert started[0].payload["seamless_from_preview"] is True
        assert source.link_diagnostics.set_config_sent_count == cfg_before
        assert source.link_diagnostics.start_stream_sent_count == start_before
        assert source.link_diagnostics.stop_stream_sent_count == stop_before
        assert source.notification_accounting()["pending"] == 0
        assert runtime._micro_batcher.sample_count == 0
        assert all(
            p.raw_batch is None and p.standardized_batch is None for p in list(data_q.queue)
        )

        # 3) Feed 100 session samples at +50 uV (distinct from +2500 uV preview sentinel).
        for idx in range(10):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    5_000_000 + idx * 10_000,
                    10,
                    50.0,
                    tick_step=1000,
                    stream_id=sid,
                    packet_seq=10 + idx,
                    first_slot=100 + idx * 10,
                )
            )
        runtime.acquire_and_process_once(0.0)

        # 4) STOP_SESSION seals session into P4 and keeps stream alive for preview.
        stopped = _send_p2(runtime, Command.STOP_SESSION, {"session_id": "seamless-zero-leak"})
        assert len(stopped) == 1 and stopped[0].event_type == Event.SESSION_STOPPED
        stop_payload = stopped[0].payload
        assert stop_payload["session_active"] is False
        assert stop_payload["preview_active"] is True
        assert stop_payload["is_streaming"] is True
        assert stop_payload["sample_accounting"]["enqueued"] == 100
        assert stop_payload["standardized_rows"] == 50
        assert (
            stop_payload["quality_metrics"]["stop_command"]["response_status"]
            == "kept_streaming_for_preview"
        )
        assert source.link_diagnostics.stop_stream_sent_count == stop_before

        # Verify bundle contains ONLY the 100 session samples (+50 uV) and ZERO +2500 uV preview!
        packets = []
        while not data_q.empty():
            packets.append(data_q.get_nowait())
        writer = SessionBundleWriter(
            data_root_dir=tmp_path / "bundles",
            session_id="seamless-zero-leak",
            emg_config=runtime.config.emg,
        )
        for pkt in packets:
            writer.write_emg_batch(pkt)
        summary = writer.finalize(
            emg_quality_metrics=stop_payload["quality_metrics"],
            resampling_quality=stop_payload["resampling_quality"],
            filter_epochs=stop_payload["filter_epochs"],
        )
        with ZipFile(summary.zip_path) as zf:
            raw_rows = list(csv.DictReader(io.StringIO(zf.read("emg_raw.csv").decode("utf-8"))))
            timing_rows = list(
                csv.DictReader(io.StringIO(zf.read("emg_timing.csv").decode("utf-8")))
            )
            std_rows = list(csv.DictReader(io.StringIO(zf.read("emg.csv").decode("utf-8"))))
            assert len(raw_rows) == len(timing_rows) == 100
            assert len(std_rows) == 50
            assert int(timing_rows[0]["seq"]) == 0
            assert int(timing_rows[-1]["seq"]) == 99
            ch0_vals = [float(r["emg_ch0"]) for r in raw_rows]
            assert all(abs(v - 50.0) < 1.0 for v in ch0_vals), (
                f"Preview leaked into emg_raw.csv: min={min(ch0_vals)}, max={max(ch0_vals)}"
            )
            with zf.open("emg_status.rle.csv") as rle_stream:
                decoded = decode_rle_status(io.TextIOWrapper(rle_stream), len(std_rows))
            assert decoded.size == len(std_rows) == 50

        # 5) Post-stop preview continues pushing to SHM without adding a single packet to P4.
        reader.read_std()  # clear SHM cursor
        data_enq = runtime.data_accounting.enqueued
        sample_enq = runtime.sample_accounting.enqueued
        std_enq = runtime.standardized_accounting.enqueued
        runtime._micro_batcher.window_seconds = 0.0
        for idx in range(6):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    9_000_000 + idx * 10_000,
                    10,
                    -1800.0,
                    tick_step=1000,
                    stream_id=sid,
                    packet_seq=30 + idx,
                    first_slot=300 + idx * 10,
                )
            )
        runtime.acquire_and_process_once(0.0)
        assert reader.read_std(), "Post-stop preview must continue updating SHM"
        assert data_q.empty()
        assert runtime.data_accounting.enqueued == data_enq
        assert runtime.sample_accounting.enqueued == sample_enq
        assert runtime.standardized_accounting.enqueued == std_enq
    finally:
        _send_p2(runtime, Command.SHUTDOWN)
        reader.close()
        owner.close()


def test_p2_ble_preview_disconnect_and_shutdown_send_stop_stream_cleanly(tmp_path: Path):
    runtime, source, transport, _clock, owner, reader, data_q, _status_q = _make_ble_runtime(
        tmp_path
    )
    try:
        _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(runtime.config.emg)},
        )
        assert runtime.preview_active and source.is_streaming

        # Disconnect stops stream via V5 STOP_STREAM and disconnects GATT.
        disc = _send_p2(runtime, Command.CONFIGURE_DEVICE, {"connect": False})
        assert disc[-1].event_type == Event.DEVICE_CONFIGURED
        assert not runtime.preview_enabled and not runtime.preview_active
        assert not source.is_connected and not source.is_streaming
        assert source.link_diagnostics.stop_stream_sent_count == 1

        # Reconnect into preview, start session, then SHUTDOWN must send STOP_STREAM and exit!
        _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(runtime.config.emg)},
        )
        _send_p2(runtime, Command.START_SESSION, {"session_id": "shutdown-during-session"})
        transport.push_fad3_packet(
            _constant_fad3_packet(
                1_000_000, 10, 80.0, tick_step=1000, stream_id=source.active_stream_id
            )
        )
        runtime.acquire_and_process_once(0.0)

        keep_running = runtime.handle_command(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "bye"))
        assert keep_running is False
        events = []
        while not runtime._status_queue.empty():
            events.append(runtime._status_queue.get_nowait())
        assert [e.event_type for e in events] == [Event.SESSION_STOPPED, Event.SHUTTING_DOWN]
        assert not source.is_connected and not source.is_streaming
        assert source.link_diagnostics.stop_stream_sent_count == 2
        assert not data_q.empty()
    finally:
        reader.close()
        owner.close()


# ---------------------------------------------------------------------------
# 2. Four-process & offscreen Qt GUI workbench integration
# ---------------------------------------------------------------------------


def test_workbench_mock_auto_preview_filter_zoom_switch_to_ble_and_seamless_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = _qapp()
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.vision.width = 64
    cfg.vision.height = 48
    cfg.vision.target_fps = 30
    cfg.vision.shm_preview_name = f"emg_s019_mock_{uuid.uuid4().hex}"
    window = EmgMainWindow(cfg)
    window.ble_panel._downgrade_confirmer = lambda _: True
    supervisor = ProcessSupervisor(AppConfig.from_dict(cfg.to_dict()))
    controller = WorkbenchController(window, supervisor, tmp_path / "settings.json")
    observed: list[StatusEvent] = []
    controller.status_received.connect(observed.append)
    window.show()
    controller.start()
    zoom_dlg = None
    try:
        ble = window.ble_panel
        wf = window.waveform_monitor

        # 1) Startup auto-preview in Mock mode without clicking Connect or Start!
        _wait_qt(lambda: wf.sample_count >= 100)
        _wait_qt(
            lambda: window.emg_quality.is_preview
            and "Hz" in window.emg_quality.arrival_text
        )
        assert controller._state == "idle"
        assert ble.summary.text() in ("预览就绪", "预览中")
        assert ble.connect_button.text() == "断开"
        assert ble.source.isEnabled(), "Mock auto-preview must allow switching directly to BLE"
        assert "实时预览" in wf.sample_label.text()
        assert "预览" in window.emg_quality.text()
        assert "预览" in window.emg_badge.text()
        assert not list((tmp_path / "sessions").glob("*.zip"))
        assert not any(e.event_type == Event.SESSION_STARTED for e in observed)

        # 2) Zoom dialog + live filter hot-update during preview.
        zoom_dlg = window.open_emg_zoom_dialog()
        app.processEvents()
        assert zoom_dlg.monitor.sample_count == wf.sample_count
        assert "实时预览" in zoom_dlg.monitor.sample_label.text()
        window.processing_panel.rectify.setCurrentIndex(
            window.processing_panel.rectify.findData("full_wave")
        )
        _wait_qt(
            lambda: any(
                e.source_role == Role.P2_EMG
                and e.event_type == Event.CONFIG_UPDATED
                and e.payload.get("latest_epoch", {}).get("config_snapshot", {}).get("rectify_mode")
                == "full_wave"
                for e in observed
            )
        )
        assert "全波整流" in wf.mode_combo.currentText()
        assert "全波整流" in zoom_dlg.monitor.mode_combo.currentText()
        zoom_dlg.close()
        zoom_dlg = None

        # 3) Preview rate adjustment (debounced refresh to 500 -> 250 Hz, DEC-012 confirmed).
        ble.sample_rate.spinbox.setValue(500)
        ble.target_sample_rate.spinbox.setValue(250)
        _wait_qt(
            lambda: wf.sample_rate_hz == 250 and wf.sample_count >= 30,
            timeout=10.0,
        )

        # 4) Direct Mock -> BLE source switch auto-stops Mock preview and leaves BLE blank.
        ble.source.setCurrentIndex(ble.source.findData("ble"))
        assert wf.sample_count == 0
        assert window.emg_quality.arrival_text == "待采集"
        assert not ble.connection_ready
        assert ble.connect_button.text() == "连接"
        assert ble.device_row.refresh.isEnabled()
        assert not window.task_panel.start_button.isEnabled()
        QTest.qWait(250)
        assert wf.sample_count == 0, "BLE idle state must stay blank with no Mock bleed-through"

        # 5) Switch BLE -> Mock auto-resumes Mock preview.
        ble.source.setCurrentIndex(ble.source.findData("mock"))
        _wait_qt(lambda: ble.summary.text() in ("预览就绪", "预览中") and wf.sample_count >= 30)
        _wait_qt(window.task_panel.start_button.isEnabled)

        # 6) Start -> seamless cutover -> Stop -> clean ZIP + auto return to preview.
        window.task_panel.start_button.click()
        _wait_qt(window.task_panel.stop_button.isEnabled)
        p2_starts = [
            e for e in observed
            if e.source_role == Role.P2_EMG and e.event_type == Event.SESSION_STARTED
        ]
        assert p2_starts and p2_starts[-1].payload.get("seamless_from_preview") is True
        _wait_qt(lambda: wf.sample_count >= 40)
        assert "采集中" in wf.sample_label.text()
        assert ble.summary.text() == "采集中"

        window.task_panel.stop_button.click()
        _wait_qt(lambda: len(list((tmp_path / "sessions").glob("*.zip"))) == 1, timeout=20.0)
        _wait_qt(window.task_panel.start_button.isEnabled)
        _wait_qt(
            lambda: ble.summary.text() in ("预览就绪", "预览中")
            and "实时预览" in wf.sample_label.text()
        )
        post_stop_samples = wf.sample_count
        _wait_qt(lambda: wf.sample_count > post_stop_samples or wf.sample_count == wf.capacity)
    finally:
        if zoom_dlg is not None:
            zoom_dlg.close()
        window.close()
        _wait_qt(lambda: not window.isVisible(), timeout=20.0)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()
    assert mp.active_children() == []


def test_workbench_ble_starts_blank_connect_previews_and_clean_session_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-process BLE workbench harness: blank startup -> Connect preview -> rate edit -> ZIP."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = _qapp()
    runtime, source, transport, _clock, owner, reader, data_q, p2_status = _make_ble_runtime(
        tmp_path / "sessions", sample_rate_hz=1000, target_rate_hz=500, tick_unit="us",
    )
    p4_status: queue.Queue = queue.Queue()
    storage = P4StorageRuntime(
        AppConfig.from_dict(runtime.config.to_dict()),
        queue.Queue(),
        p4_status,
        emg_data_queue=data_q,
    )
    out_events: queue.Queue = queue.Queue()

    starts = []

    class InlineBleSupervisor:
        vision_polls = 0
        enable_gui_streams = True
        preview_ready_event = None
        workers: dict = {}

        def send_command(self, role, kind, payload=None, **kwargs):
            cmd_id = uuid.uuid4().hex
            cmd = ControlCommand(kind, role, cmd_id, payload or {})
            if kind == Command.START_SESSION:
                starts.append(cmd)
            if role == Role.P2_EMG:
                runtime.handle_command(cmd)
                while not p2_status.empty():
                    out_events.put(p2_status.get_nowait())
            elif role == Role.P4_STORAGE:
                storage.handle_command(cmd)
                while not p4_status.empty():
                    out_events.put(p4_status.get_nowait())
            elif role == Role.P3_VISION:
                if kind == Command.START_SESSION:
                    out_events.put(
                        StatusEvent(
                            Event.SESSION_STARTED,
                            Role.P3_VISION,
                            3,
                            correlation_id=cmd_id,
                            payload={"session_id": (payload or {}).get("session_id")},
                        )
                    )
                elif kind == Command.STOP_SESSION:
                    out_events.put(
                        StatusEvent(
                            Event.SESSION_STOPPED,
                            Role.P3_VISION,
                            3,
                            correlation_id=cmd_id,
                            payload={
                                "session_id": (payload or {}).get("session_id"),
                                "session_success": True,
                                "preview_enabled": False,
                            },
                        )
                    )
            return cmd_id

        def drain_status_events(self, max_items=64, retain=False):
            drained = []
            while len(drained) < max_items:
                try:
                    drained.append(out_events.get_nowait())
                except queue.Empty:
                    break
            return drained

        def drain_emg_waveform_snapshot(self):
            return reader.read_dual()

        def drain_emg_gui_batches(self):
            return reader.read_std()

        def drain_vision_gui_updates(self):
            self.vision_polls += 1
            return []

        def shutdown_all(self):
            runtime.handle_command(ControlCommand(Command.SHUTDOWN, Role.P2_EMG, "bye"))
            return {}

    cfg = AppConfig.from_dict(runtime.config.to_dict())
    window = EmgMainWindow(cfg)
    window.ble_panel._downgrade_confirmer = lambda _: True
    supervisor = InlineBleSupervisor()
    controller = WorkbenchController(
        window, supervisor, None, prepare_camera_on_start=False, prepare_emg_on_start=True,
    )
    controller._ready = True
    controller._refresh_controls()
    window.show()
    app.processEvents()

    def pump() -> None:
        for ev in supervisor.drain_status_events():
            controller.handle_status(ev)
        controller._drain_monitor_updates()
        app.processEvents()

    def heartbeat() -> StatusEvent:
        status = StatusEvent(Event.HEARTBEAT, Role.P2_EMG, 2,
                             payload=runtime.build_telemetry_payload(full_audit=False))
        controller.handle_status(status)
        return status

    def assert_blocked(summary: str, hint: str) -> None:
        assert not ble.connection_ready and ble.summary.text() == summary
        assert summary in window.emg_badge.text()
        assert hint in window.task_panel.readiness_label.text()
        assert hint in ble.link_summary.text()
        assert not window.task_panel.start_button.isEnabled()
        assert not wf._preview_active
        controller.start_session({"collection_mode": "emg_only"})
        assert controller._state == "idle" and not starts

    try:
        ble = window.ble_panel
        wf = window.waveform_monitor

        # 1) BLE starts disconnected & blank; no automatic connection attempted.
        assert not source.is_connected and not source.is_streaming
        assert wf.sample_count == 0
        assert ble.summary.text() == "未连接"
        assert not window.task_panel.start_button.isEnabled()

        # 2) Select device & click Connect -> Phase 1 + Phase 2 preview immediately.
        ble.set_devices(
            [{"name": "wristband2-s019", "device_id": "AA:BB:CC:DD:EE:01", "rssi": -48}]
        )
        ble.device_row.device.setCurrentIndex(ble.device_row.device.findData("AA:BB:CC:DD:EE:01"))
        transport.reject_opcodes[V5Opcode.SET_CONFIG] = V5ErrCode.INVALID_PARAM
        ble.connect_button.click()
        pump()
        assert "腕带未接受这组设置" in window.notice.text()
        assert_blocked("未连接", "连接腕带")
        assert ble.connect_button.isEnabled()
        transport.reject_opcodes.clear()

        # A timeout keeps the connection intent. Idle recovery sees the previous
        # FAD0 cfg_ver, which is not a successful readback on this connection.
        controller._configure_device({"connect": True, "preview": False})
        pump()
        assert_blocked("已连接", "尚未设置采样率")
        transport.drop_next_fad2_acks = 1 + max(1, source.ble_config.query_txn_retries)
        controller._start_emg_preview()
        pump()
        assert source.connection_requested and not source.is_connected
        assert "超时" in window.notice.text() and "TimeoutError" in window.notice.toolTip()
        runtime.maintain_idle_connection()
        recovered = heartbeat().payload["ble_link_diagnostics"]
        assert recovered["active_cfg_ver"] and recovered["configured_rate_hz"] is None
        assert_blocked("已连接", "尚未设置采样率")
        assert "超时" in window.notice.text()
        source.send_set_config()
        heartbeat()
        assert_blocked("配置已回读", "等待开流确认")
        assert ble.connect_button.isEnabled() and ble.connect_button.text() == "断开"
        ble.connect_button.click()
        pump()
        ble.connect_button.click()
        pump()
        assert source.is_connected and source.is_streaming
        assert_blocked("等待首包", "1000 Hz，正在等待腕带数据")
        assert "正在等待腕带数据" in wf.empty_message

        sid = source.active_stream_id
        transport.push_fad3_packet(_constant_fad3_packet(0, 2, 1, stream_id=sid + 1))
        transport.push_fad3_packet(b"bad")
        assert not heartbeat().payload["first_packet_received"]
        assert_blocked("等待首包", "正在等待腕带数据")
        for idx in range(6):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    1_000_000 + idx * 10_000,
                    10,
                    2200.0,
                    tick_step=1000,
                    stream_id=sid,
                    packet_seq=idx,
                    first_slot=idx * 10,
                )
            )
        # Live event before the micro-batch reaches the pipeline.
        runtime._last_heartbeat_mono = runtime._last_live_quality_mono
        assert runtime.maybe_emit_heartbeat(runtime._last_live_quality_mono + 0.11)
        first = p2_status.get_nowait()
        assert first.event_type == Event.EMG_QUALITY and first.payload["first_packet_received"]
        assert not first.payload["resampling_quality"]["standardized_samples_written"]
        assert not first.payload["preview_output_received"]
        controller.handle_status(first)
        assert ble.connection_ready and ble.summary.text() == "预览就绪"
        assert "预览" in window.emg_badge.text()
        assert window.emg_quality.stability_state == "processing"
        assert "等待处理" in wf.empty_message and "未收首包" not in window.emg_quality.text()
        assert window.task_panel.start_button.isEnabled()
        assert "就绪" in window.task_panel.readiness_label.text()
        runtime.acquire_and_process_once(0.0)
        old = heartbeat()
        assert old.payload["preview_output_received"]
        pump()
        wf._refresh_meta_if_needed()
        assert wf.sample_count > 0
        assert "实时预览" in wf.sample_label.text()
        assert data_q.empty()

        # 3) Adjust target sample rate (500 -> 250 Hz) during preview: no V5 restart.
        cfg_before = source.link_diagnostics.set_config_sent_count
        ble.target_sample_rate.spinbox.setValue(250)
        controller._emg_sampling_timer.stop()
        controller._send_emg_preview_refresh()
        pump()
        assert source.link_diagnostics.set_config_sent_count == cfg_before
        assert runtime.config.emg.resampler.target_sample_rate_hz == 250

        # 4) Adjust hardware rate (1000 -> 500 Hz) during preview: STOP -> SET_CONFIG -> START.
        ble.sample_rate.spinbox.setValue(500)
        controller.handle_status(old)
        assert_blocked("正在更新预览", "正在更新预览")
        controller._emg_sampling_timer.stop()
        controller._send_emg_preview_refresh()
        pump()
        assert source.link_diagnostics.stop_stream_sent_count == 1
        assert source.link_diagnostics.set_config_sent_count == cfg_before + 1
        assert source.link_diagnostics.last_configured_rate_hz == 500
        assert source.is_streaming

        controller.handle_status(first)
        controller.handle_status(replace(old, created_mono_ns=time.monotonic_ns()))
        assert_blocked("等待首包", "500 Hz，正在等待腕带数据")
        assert wf.sample_count == 0
        sid2 = source.active_stream_id
        transport.push_fad3_packet(_constant_fad3_packet(4_996_000, 2, 40, tick_step=2000,
                                                        stream_id=sid2))
        # Reverse the earlier race: the waveform is available before telemetry.
        runtime.acquire_and_process_once(0.0)
        before = supervisor.vision_polls
        pump()
        assert supervisor.vision_polls > before and wf.sample_count == 0
        current = heartbeat()
        pump()
        assert wf.sample_count == 2
        missing = runtime.build_telemetry_payload()
        del missing["first_packet_received"]
        controller.handle_status(replace(current, payload=missing,
                                         created_mono_ns=time.monotonic_ns()))
        assert_blocked("等待首包", "正在等待腕带数据")
        heartbeat()
        assert window.task_panel.start_button.isEnabled()

        # 5) Start collection -> seamless cutover (no extra SET_CONFIG), record +40 uV samples.
        cfg_pre_session = source.link_diagnostics.set_config_sent_count
        window.task_panel.start_button.click()
        for _ in range(5):
            pump()
        assert controller._state == "active"
        assert [c.target_role for c in starts] == [Role.P4_STORAGE, Role.P2_EMG, Role.P3_VISION]
        assert starts[1].payload["required_ble_preview_ns"] == (
            current.payload["ble_link_diagnostics"]["stream_started_mono_ns"]
        )
        assert source.link_diagnostics.set_config_sent_count == cfg_pre_session

        sid2 = source.active_stream_id
        for idx in range(8):
            transport.push_fad3_packet(
                _constant_fad3_packet(
                    5_000_000 + idx * 20_000,
                    10,
                    40.0,
                    tick_step=2000,
                    stream_id=sid2,
                    packet_seq=idx + 1,
                    first_slot=2 + idx * 10,
                )
            )
        runtime.acquire_and_process_once(0.0)
        storage.drain_all_queues()
        pump()

        window.task_panel.stop_button.click()
        for _ in range(8):
            storage.drain_all_queues()
            pump()
        assert controller._state == "idle"
        assert ble.summary.text() in ("预览就绪", "预览中")
        assert source.is_streaming and runtime.preview_active

        zips = list((tmp_path / "sessions").glob("*.zip"))
        assert len(zips) == 1
        with ZipFile(zips[0]) as zf:
            manifest = json.loads(zf.read("manifest.json"))
            assert manifest["hardware_sample_rate_hz"] == 500
            assert manifest["sample_rate_hz"] == 250
            raw_rows = list(csv.DictReader(io.StringIO(zf.read("emg_raw.csv").decode("utf-8"))))
            timing_rows = list(
                csv.DictReader(io.StringIO(zf.read("emg_timing.csv").decode("utf-8")))
            )
            assert len(raw_rows) == len(timing_rows) == 80
            assert int(timing_rows[0]["seq"]) == 0
            assert all(abs(float(r["emg_ch0"]) - 40.0) < 1.0 for r in raw_rows)

        # Same window and retained terminal values, even if a reboot reuses the ID.
        starts.clear()
        terminal = window.emg_quality.last_session_label.text()
        assert terminal
        delayed = transport._fad3_cb
        delayed_disconnect = transport._disconnect_cb
        transport.simulate_unexpected_disconnect()
        heartbeat()
        assert_blocked("正在重连", "等待腕带重新连接")
        assert ble.connect_button.text() == "取消重连"
        transport._last_stream_id = sid2 - 1
        runtime.acquire_and_process_once(0.0)
        assert source.active_stream_id == sid2
        packet = _constant_fad3_packet(6_000_000, 2, 2, stream_id=sid2)
        delayed(packet)
        delayed_disconnect()
        assert not heartbeat().payload["first_packet_received"]
        controller.handle_status(current)
        assert_blocked("等待首包", "正在等待腕带数据")
        transport.push_fad3_packet(packet)
        assert heartbeat().payload["first_packet_received"]
        assert ble.connection_ready and window.task_panel.start_button.isEnabled()
        assert window.emg_quality.last_session_label.text() == terminal
        # An event too old for the existing BLE watchdog must not authorize a start.
        _clock.sleep(source.ble_config.stall_timeout_ms / 1000 + 0.01)
        heartbeat()
        assert_blocked("预览已停更", "预览已停更")

        # 6) Disconnect -> STOP_STREAM + GATT disconnect + waveform cleared to blank.
        ble.connect_button.click()
        pump()
        assert not source.is_connected and not source.is_streaming
        assert wf.sample_count == 0
        assert_blocked("未连接", "连接腕带")
        assert source.link_diagnostics.stop_stream_sent_count == 2
    finally:
        controller._ready = False
        controller._state = "idle"
        window.close()
        controller._background.shutdown(wait=True)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()
        if source.is_connected:
            source.disconnect()
        reader.close()
        owner.close()


def test_p2_update_config_in_preview_and_gui_rejection_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UPDATE_CONFIG in preview refreshes target/hardware rate and surfaces SET_CONFIG rejection."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = _qapp()

    transport = SimulatedBleGattTransport(
        discovered_devices=[
            BleDiscoveredDevice(
                device_id="AA:BB:CC:DD:EE:01",
                name="wristband2-s019",
                rssi=-46,
                service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
            ),
        ]
    )
    runtime, source, transport, _clock, owner, reader, data_q, _status_q = _make_ble_runtime(
        tmp_path, transport=transport, sample_rate_hz=1000, target_rate_hz=500,
    )
    window = EmgMainWindow(AppConfig.from_dict(runtime.config.to_dict()))
    controller = WorkbenchController(
        window,
        ProcessSupervisor(AppConfig.from_dict(runtime.config.to_dict())),
        None,
        prepare_camera_on_start=False,
        prepare_emg_on_start=False,
    )
    controller._ready = True
    try:
        ev = _send_p2(
            runtime,
            Command.CONFIGURE_DEVICE,
            {"connect": True, "preview": True, "emg_config": asdict(runtime.config.emg)},
        )
        assert ev[-1].event_type == Event.DEVICE_CONFIGURED
        controller.handle_status(ev[-1])
        assert controller._emg_preview_active is True
        assert window.ble_panel.summary.text() == "等待首包"
        assert not window.task_panel.start_button.isEnabled()

        # UPDATE_CONFIG with target rate change only keeps BLE stream running (no V5 restart).
        cfg_before = source.link_diagnostics.set_config_sent_count
        upd_target = _send_p2(
            runtime,
            Command.UPDATE_CONFIG,
            {"resampler.target_sample_rate_hz": 250, "bandpass_high_hz": 100.0},
        )
        assert upd_target[-1].event_type == Event.CONFIG_UPDATED
        assert source.link_diagnostics.set_config_sent_count == cfg_before
        assert source.link_diagnostics.stop_stream_sent_count == 0

        # UPDATE_CONFIG with hardware rate rejected by firmware stops preview & notifies GUI.
        transport.reject_opcodes[V5Opcode.SET_CONFIG] = V5ErrCode.INVALID_PARAM
        upd_reject = _send_p2(
            runtime,
            Command.UPDATE_CONFIG,
            {
                "sample_rate_hz": 250,
                "resampler.target_sample_rate_hz": 250,
                "bandpass_low_hz": 10.0,
                "bandpass_high_hz": 100.0,
            },
        )
        assert upd_reject[-1].event_type == Event.ERROR
        controller.handle_status(upd_reject[-1])
        assert not runtime.preview_enabled and not runtime.preview_active
        assert not controller._emg_preview_active
        assert "腕带未接受这组设置" in window.notice.text()
        assert "错误报告：" in window.notice.toolTip()
        assert window.emg_quality.arrival_text == "待采集"
        assert data_q.empty()
    finally:
        controller._ready = False
        controller._state = "idle"
        window.close()
        controller._background.shutdown(wait=True)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()
        _send_p2(runtime, Command.SHUTDOWN)
        reader.close()
        owner.close()


def test_waveform_display_age_uses_rendered_callback_and_paint_completion(monkeypatch):
    from emg_client.gui import waveform
    from tests.test_v5_protocol_and_reorder import _make_v5_batch

    app = _qapp()
    monitor = waveform.EmgWaveformMonitor()
    monitor.show()
    app.processEvents()
    try:
        now = 1_000_000_000
        monkeypatch.setattr(waveform, "host_monotonic_ns", lambda: now)
        monitor.reset_display_age()
        for i, delay_ms in enumerate((10, 20, 30)):
            now += 100_000_000
            batch = _make_v5_batch([i * 2, i * 2 + 1], now - delay_ms * 1_000_000, packet_seq=i)
            monitor.append_raw_batch(batch)
            monitor.canvas.grab()
        assert monitor.display_age_snapshot() == pytest.approx(
            dict(count=3, p50=20, p95=29, p99=29.8, max=30)
        )
        monitor.reset_display_age()
        monitor.canvas.grab()
        assert monitor.display_age_snapshot()["count"] == 0
    finally:
        monitor.close()


@pytest.mark.parametrize(("exception", "correction"), [
    (ConnectionError("native disconnected"), "腕带连接已断开"),
    (TimeoutError("no response"), "等待腕带响应超时"),
    (RuntimeError("unknown native error"), "预览启动失败"),
])
def test_s036_preview_errors_without_report(tmp_path, exception, correction):
    runtime, source, transport, _, owner, reader, _, statuses = _make_ble_runtime(tmp_path)
    (tmp_path / "diagnostics").write_text("blocked")
    try:
        params = asdict(runtime.config.emg)
        params["resampler"]["target_sample_rate_hz"] = 1200
        local = _send_p2(runtime, Command.CONFIGURE_DEVICE, {
            "connect": True, "preview": True, "emg_config": params,
        })[-1].payload
        assert local["local_validation"] and "调低输出网格采样率" in local["user_message"]
        assert not transport.written_opcodes and not source.is_connected
        runtime._report_preview_failure(exception, operation="recover_stream")
        error = statuses.get_nowait().payload
        assert correction in error["user_message"] and "报告" not in error["user_message"]
        assert error["operation"] == "recover_stream" and error["diagnostic_write_error"]
        assert str(exception) in error["error"] and "diagnostic_path" not in error
    finally:
        _send_p2(runtime, Command.SHUTDOWN)
        reader.close()
        owner.close()
