"""Unit and integration tests for pure V5 BleakEmgSource and P2-EMG runtime."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import multiprocessing as mp
import queue
import time
from dataclasses import asdict, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.emg import (
    BleakEmgSource,
    BleConnectionPhase,
    BleConstants,
    BleDeviceConfig,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
    V5Opcode,
    calculate_reconnect_backoff_ms,
    uv_to_raw_uint16,
)
from emg_client.emg.quality_status import decode_rle_status
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import get_platform_bundle
from emg_client.processes import P2EmgRuntime, P4StorageRuntime, ProcessSupervisor
from tests.test_s008_p4_storage_bundle_and_gc import _current_rss_mib


class VirtualClock:
    """Deterministic monotonic clock for instant BLE control and watchdog tests."""

    def __init__(self, start_mono_ns: int = 1_000_000_000) -> None:
        self.mono_ns = int(start_mono_ns)
        self.sleep_calls_s: list[float] = []

    def now_mono_ns(self) -> int:
        return self.mono_ns

    def advance_ms(self, delta_ms: float) -> None:
        self.mono_ns += int(round(delta_ms * 1_000_000.0))

    def sleep(self, seconds: float) -> None:
        self.sleep_calls_s.append(float(seconds))
        self.advance_ms(seconds * 1000.0)


def test_ble_discovery_priority_fade_name_and_three_platform_ids() -> None:
    """Verify 0xFADE > device_name discovery ranking and MAC/macOS UUID normalization."""
    candidates = [
        BleDiscoveredDevice(
            device_id="11:22:33:44:55:99",
            name="Unrelated Speaker",
            rssi=-30,
            service_uuids=("0000180a-0000-1000-8000-00805f9b34fb",),
        ),
        BleDiscoveredDevice(
            device_id="aa-bb-cc-dd-ee-03",
            name="Wristband2-NameOnly",
            rssi=-40,
            service_uuids=(),
        ),
        BleDiscoveredDevice(
            device_id="3f2504e0-4f89-11d3-9a0c-0305e82c3301",
            name="Unknown",
            rssi=-70,
            service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
        ),
        BleDiscoveredDevice(
            device_id="aa:bb:cc:dd:ee:01",
            name="wristband2-primary",
            rssi=-60,
            service_uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
        ),
    ]
    transport = SimulatedBleGattTransport(discovered_devices=candidates)

    for platform_enum, expected_backend in (
        (HostPlatform.LINUX, "bluez"),
        (HostPlatform.WINDOWS, "winrt"),
        (HostPlatform.MACOS, "corebluetooth"),
    ):
        adapter = get_platform_bundle(platform_enum).ble
        assert adapter.backend_name() == expected_backend

        source = BleakEmgSource(
            device_id="3f2504e0-4f89-11d3-9a0c-0305e82c3301"
            if platform_enum == HostPlatform.MACOS
            else "aa-bb-cc-dd-ee-01",
            sample_rate_hz=2000,
            ble_adapter=adapter,
            transport=transport,
        )
        assert source.source_kind == "ble"
        assert source.link_diagnostics.backend_name == expected_backend

        discovered = source.discover_devices(timeout_s=1.0)
        assert [d.device_id for d in discovered] == [
            "AA:BB:CC:DD:EE:01",
            "3F2504E0-4F89-11D3-9A0C-0305E82C3301",
            "AA:BB:CC:DD:EE:03",
        ]
        assert discovered[0].matched_by_service is True
        assert discovered[1].matched_by_service is True
        assert discovered[2].matched_by_service is False


def test_ble_v5_handshake_clock_probe_and_stop_stream_persistent_link() -> None:
    """Verify V5 Phase 1 FAD0+GET_INFO, Phase 2 FAD3->SET_CONFIG->START, and persistent STOP."""
    clock = VirtualClock()
    transport = SimulatedBleGattTransport(battery_pct=91, negotiated_mtu=247)
    ble_cfg = BleDeviceConfig(sampling_rate=2000)
    source = BleakEmgSource(
        device_id="aa:bb:cc:dd:ee:01",
        sample_rate_hz=2000,
        ble_config=ble_cfg,
        transport=transport,
        clock_fn=clock.now_mono_ns,
        sleep_fn=clock.sleep,
    )

    with pytest.raises(RuntimeError, match="before connect"):
        source.start_stream()

    source.connect()
    assert source.is_connected is True
    assert source.is_streaming is False
    assert source.phase == BleConnectionPhase.CONNECTED_PHASE1
    assert source.link_diagnostics.phase1_ready is True
    assert source.link_diagnostics.fad2_subscribed is True
    assert source.link_diagnostics.fad3_subscribed is False
    assert source.link_diagnostics.battery_level == 91
    assert source.link_diagnostics.negotiated_mtu == 247
    assert transport.last_requested_services == (BleConstants.SERVICE_UUID_PRIMARY,)
    assert transport.written_opcodes == [
        V5Opcode.GET_INFO_PAGE,
        V5Opcode.GET_INFO_PAGE,
        V5Opcode.GET_INFO_PAGE,
    ]
    assert clock.sleep_calls_s == []  # Zero 800ms+300ms blind delays!

    source.start_stream()
    assert source.is_connected is True
    assert source.is_streaming is True
    assert source.phase == BleConnectionPhase.STREAMING
    assert source.link_diagnostics.set_config_sent_count == 1
    assert source.link_diagnostics.start_stream_sent_count == 1
    assert source.link_diagnostics.fad3_subscribed is True
    assert transport.written_opcodes[-2:] == [V5Opcode.SET_CONFIG, V5Opcode.START_STREAM]

    seg0_uv = np.linspace(-100.0, 100.0, 16)
    seg1_uv = np.linspace(-50.0, 150.0, 16)
    adc = np.vstack([uv_to_raw_uint16(seg0_uv), uv_to_raw_uint16(seg1_uv)])
    transport.push_fad3_v5_samples(adc, sample_rate_hz=2000)

    batch1 = source.read_batch(timeout_s=0.01)
    assert batch1 is not None
    assert batch1.source_kind == "ble"
    assert batch1.device_id == "AA:BB:CC:DD:EE:01"
    assert batch1.sample_count == 2
    assert batch1.raw_uv.shape == (2, 16)
    np.testing.assert_allclose(batch1.raw_uv[0], seg0_uv, atol=BleConstants.EMG_UV_SCALE)
    np.testing.assert_allclose(batch1.raw_uv[1], seg1_uv, atol=BleConstants.EMG_UV_SCALE)

    # Low-frequency CLOCK_PROBE works on demand during streaming
    probe = source.send_clock_probe()
    assert probe.t3_dev_us > probe.t2_dev_us
    assert source.link_diagnostics.clock_probe_sent_count == 1

    # Stop collection: V5 STOP_STREAM preserves persistent GATT connection
    stop_resp = source.stop_stream()
    assert stop_resp is not None and stop_resp.stream_id == 1
    assert source.is_streaming is False
    assert source.is_connected is True
    assert source.phase == BleConnectionPhase.CONNECTED_PHASE1
    assert source.link_diagnostics.stop_stream_sent_count == 1
    assert source.link_diagnostics.fad3_subscribed is True
    assert transport.is_connected() is True
    assert transport.disconnect_call_count == 0

    # Restart collection on existing Phase 1 link without reconnecting GATT
    source.start_stream()
    assert source.is_connected is True
    assert source.is_streaming is True
    assert source.active_stream_id == 2
    assert transport.connect_call_count == 1
    assert source.link_diagnostics.set_config_sent_count == 2
    assert source.link_diagnostics.start_stream_sent_count == 2

    source.disconnect()
    assert source.is_streaming is False
    assert source.is_connected is False
    assert source.phase == BleConnectionPhase.IDLE
    assert source.link_diagnostics.stop_stream_sent_count == 2
    assert transport.disconnect_call_count == 1


def test_ble_watchdog_stall_and_unexpected_disconnect_auto_reconnect_recovers_phase2() -> None:
    """Verify exponential backoff (2s..30s) and automatic Phase 2 replay on stall or link loss."""
    assert [
        calculate_reconnect_backoff_ms(attempt, base_ms=2_000, max_ms=30_000)
        for attempt in range(1, 7)
    ] == [2_000, 4_000, 8_000, 16_000, 30_000, 30_000]

    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    ble_cfg = BleDeviceConfig(
        sampling_rate=2000,
        stall_timeout_ms=15_000,
        reconnect_backoff_base_ms=2_000,
        reconnect_backoff_max_ms=30_000,
    )
    source = BleakEmgSource(
        device_id="AA:BB:CC:DD:EE:01",
        sample_rate_hz=2000,
        ble_config=ble_cfg,
        transport=transport,
        max_reconnect_attempts=4,
        clock_fn=clock.now_mono_ns,
        sleep_fn=clock.sleep,
    )

    source.connect()
    source.start_stream()
    transport.push_fad3_v5_samples(np.full((1, 16), 32768, dtype=np.uint16), sample_rate_hz=2000)
    assert source.read_batch(timeout_s=0.01) is not None

    transport.connect_failures_remaining = 2
    clock.advance_ms(15_500)

    assert source.read_batch(timeout_s=0.01) is None
    diag = source.link_diagnostics
    assert diag.watchdog_trigger_count == 1
    assert diag.reconnect_attempt_count == 3
    assert diag.reconnect_failure_count == 2
    assert diag.reconnect_success_count == 1
    assert diag.reconnect_backoff_delays_ms == [2_000, 4_000, 8_000]
    assert source.is_connected is True
    assert source.is_streaming is True
    assert source.phase == BleConnectionPhase.STREAMING
    assert diag.set_config_sent_count == 2
    assert diag.start_stream_sent_count == 2

    transport.push_fad3_v5_samples(np.full((1, 16), 32900, dtype=np.uint16), sample_rate_hz=2000)
    recovered_batch = source.read_batch(timeout_s=0.01)
    assert recovered_batch is not None and recovered_batch.sample_count == 1

    transport.simulate_unexpected_disconnect()
    assert diag.unexpected_disconnect_count == 1

    assert source.read_batch(timeout_s=0.01) is None
    assert diag.reconnect_success_count == 2
    assert source.is_connected is True
    assert source.is_streaming is True
    assert diag.set_config_sent_count == 3
    assert diag.start_stream_sent_count == 3

    transport.push_fad3_v5_samples(np.full((1, 16), 33000, dtype=np.uint16), sample_rate_hz=2000)
    post_loss_batch = source.read_batch(timeout_s=0.01)
    assert post_loss_batch is not None and post_loss_batch.sample_count == 1
    source.disconnect()


def test_p2_emg_runtime_2000hz_5min_equivalent_conservation_and_hot_reload(
    tmp_path: Path, monkeypatch
) -> None:
    """Drive 300 s of pure V5 Mock FAD3 data (N=12) through P2 and P4 recording queues."""
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.sample_rate_hz = 2000
    cfg.emg.tick_unit = "us"

    status_q, data_q = queue.Queue(), queue.Queue(maxsize=512)
    runtime = P2EmgRuntime(
        cfg,
        queue.Queue(),
        status_q,
        emg_data_queue=data_q,
        realtime_mock_pacing=False,
        segments_per_packet=12,
        micro_batch_seconds=0.020,
    )
    storage = P4StorageRuntime(cfg, queue.Queue(), queue.Queue(), emg_data_queue=data_q)
    session = {"session_id": "stress-2000hz-5min-v5"}
    storage.handle_command(
        ControlCommand(ControlCommandType.START_SESSION, ProcessRole.P4_STORAGE, "start", session)
    )
    runtime.handle_command(
        ControlCommand(ControlCommandType.START_SESSION, ProcessRole.P2_EMG, "start", session)
    )
    assert storage.session_active and runtime.session_active
    assert status_q.get_nowait().event_type == StatusEventType.SESSION_STARTED

    expected_status = hashlib.sha256()
    filter_batch = runtime.pipeline.process_segmented_batch

    def observe_filter_output(*args, **kwargs):
        signal, status = filter_batch(*args, **kwargs)
        expected_status.update(status)
        return signal, status

    monkeypatch.setattr(runtime.pipeline, "process_segmented_batch", observe_filter_output)
    rss = []
    # 50,000 V5 packets * 12 samples = 600,000 samples (300 s @ 2000 Hz)
    for i in range(50_000):
        if i == 25_000:
            next_row = runtime.pipeline.total_samples_processed
            assert 0 < next_row < 160_000
            t0 = time.monotonic()
            runtime.handle_command(
                ControlCommand(
                    ControlCommandType.UPDATE_CONFIG,
                    ProcessRole.P2_EMG,
                    "hot-reload-mid",
                    {
                        "pipeline_config": {
                            "lowcut_hz": 25.0,
                            "highcut_hz": 190.0,
                            "rectify_mode": "full_wave",
                            "update_strategy": "preserve_zi",
                        }
                    },
                )
            )
            assert time.monotonic() - t0 < 0.2
            assert status_q.get_nowait().event_type == StatusEventType.CONFIG_UPDATED
            assert runtime.pipeline.epoch_id == 1
            assert runtime.pipeline.latest_epoch.sample_seq_at_change == next_row

        runtime.acquire_and_process_once(read_timeout_s=0)
        if (i + 1) % 300 == 0:
            storage.drain_all_queues()
        if (i + 1) % 5_000 == 0:
            rss.append(_current_rss_mib())

    assert max(rss) - rss[0] < 35, f"5-minute RSS samples (MiB): {rss}"
    assert runtime.sample_accounting.enqueued + runtime._reorder.pending_samples == 600_000
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop", session)
    )
    stopped = status_q.get_nowait()
    assert stopped.event_type == StatusEventType.SESSION_STOPPED
    assert stopped.payload["is_connected"] and not stopped.payload["is_streaming"]
    assert stopped.payload["sample_accounting"]["enqueued"] == 600_000
    assert stopped.payload["standardized_rows"] == 300_000
    for account in (
        runtime.data_accounting,
        runtime.sample_accounting,
        runtime.standardized_accounting,
    ):
        assert account.drop_overflow == 0 and account.is_conserved()
    storage.handle_command(
        ControlCommand(
            ControlCommandType.STOP_SESSION,
            ProcessRole.P4_STORAGE,
            "stop",
            {
                **session,
                "emg_samples_enqueued": stopped.payload["sample_accounting"]["enqueued"],
                "standardized_rows": stopped.payload["standardized_rows"],
                "resampling_quality": stopped.payload["resampling_quality"],
                "reorder_quality": stopped.payload["reorder_quality"],
                "filter_epochs": stopped.payload["filter_epochs"],
            },
        )
    )
    summary = storage.last_finalize_summary
    assert summary is not None
    assert (summary.emg_raw_rows, summary.emg_rows) == (600_000, 300_000)
    with ZipFile(summary.zip_path) as bundle:
        quality = json.loads(bundle.read("quality.json"))
        assert quality["filter_epochs"] == stopped.payload["filter_epochs"]
        audit = quality["resampling_quality"]
        assert audit["raw_samples_received"] == 600_000
        assert audit["standardized_samples_written"] == 300_000
        with bundle.open("emg_status.rle.csv") as stream:
            status = decode_rle_status(io.TextIOWrapper(stream), summary.emg_rows)
        assert hashlib.sha256(status).digest() == expected_status.digest()
        with bundle.open("emg_quality_intervals.csv") as stream:
            intervals = list(csv.DictReader(io.TextIOWrapper(stream)))
        reloads = [r for r in intervals if r["interval_type"] == "filter_hot_reload"]
        assert len(reloads) == 1
        assert float(reloads[0]["start_s"]) == pytest.approx(1 + next_row / 1000, abs=1e-6)


def test_spawn_p2_emg_process_2000hz_live_streaming_hot_reload_and_clean_exit() -> None:
    """Verify spawned P2-EMG subprocess at 2000Hz over mp.Queue with hot reload and 0 drops."""
    cfg = AppConfig()
    cfg.emg.source_kind = "mock"
    cfg.emg.sample_rate_hz = 2000

    supervisor = ProcessSupervisor(
        config=cfg,
        emg_data_queue_maxsize=8192,
        heartbeat_interval_sec=0.1,
    )
    ready_pids = supervisor.start_all(roles=(ProcessRole.P2_EMG,), timeout_sec=10.0)
    assert ProcessRole.P2_EMG in ready_pids

    start_cmd_id = supervisor.send_command(
        ProcessRole.P2_EMG,
        ControlCommandType.START_SESSION,
        {"session_id": "spawn-2000hz-v5"},
    )

    started_ev = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and started_ev is None:
        for ev in supervisor.drain_status_events():
            if (
                ev.event_type == StatusEventType.SESSION_STARTED
                and ev.correlation_id == start_cmd_id
            ):
                started_ev = ev
        supervisor.drain_emg_batches(retain=True)
        if started_ev is None:
            time.sleep(0.01)

    assert started_ev is not None
    assert started_ev.payload["source_kind"] == "mock"
    assert started_ev.payload["sample_rate_hz"] == 2000
    assert started_ev.payload["is_connected"] is True
    assert started_ev.payload["is_streaming"] is True

    t_collect1 = time.monotonic() + 0.15
    while time.monotonic() < t_collect1:
        supervisor.drain_emg_batches(retain=True)
        time.sleep(0.01)

    t_update_sent = time.monotonic()
    update_cmd_id = supervisor.send_command(
        ProcessRole.P2_EMG,
        ControlCommandType.UPDATE_CONFIG,
        {
            "pipeline_config": {
                "lowcut_hz": 30.0,
                "highcut_hz": 190.0,
                "rectify_mode": "full_wave",
                "update_strategy": "preserve_zi",
            }
        },
    )
    updated_ev = None
    while time.monotonic() < t_update_sent + 2.0 and updated_ev is None:
        for ev in supervisor.drain_status_events():
            if (
                ev.event_type == StatusEventType.CONFIG_UPDATED
                and ev.correlation_id == update_cmd_id
            ):
                updated_ev = ev
        supervisor.drain_emg_batches(retain=True)
        if updated_ev is None:
            time.sleep(0.002)

    assert updated_ev is not None
    assert (time.monotonic() - t_update_sent) * 1000.0 < 200.0
    assert updated_ev.payload["filter_epoch_id"] == 1

    bad_cmd_id = supervisor.send_command(
        ProcessRole.P2_EMG,
        ControlCommandType.UPDATE_CONFIG,
        {"pipeline_config": {"highcut_hz": 1200.0}},
    )
    error_ev = None
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and error_ev is None:
        for ev in supervisor.drain_status_events():
            if ev.event_type == StatusEventType.ERROR and ev.correlation_id == bad_cmd_id:
                error_ev = ev
        supervisor.drain_emg_batches(retain=True)
        if error_ev is None:
            time.sleep(0.005)
    assert error_ev is not None

    t_collect2 = time.monotonic() + 0.15
    while time.monotonic() < t_collect2:
        supervisor.drain_emg_batches(retain=True)
        time.sleep(0.01)

    stop_cmd_id = supervisor.send_command(ProcessRole.P2_EMG, ControlCommandType.STOP_SESSION)
    stopped_ev = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and stopped_ev is None:
        supervisor.drain_emg_batches(retain=True)
        for ev in supervisor.drain_status_events():
            if (
                ev.event_type == StatusEventType.SESSION_STOPPED
                and ev.correlation_id == stop_cmd_id
            ):
                stopped_ev = ev
        if stopped_ev is None:
            time.sleep(0.005)

    time.sleep(0.02)
    supervisor.drain_emg_batches(max_items=5000, retain=True)

    assert stopped_ev is not None
    assert stopped_ev.payload["is_connected"] is True
    assert stopped_ev.payload["is_streaming"] is False
    p2_sample_acc = stopped_ev.payload["sample_accounting"]
    assert p2_sample_acc["drop_overflow"] == 0
    assert p2_sample_acc["produced"] == p2_sample_acc["enqueued"]
    assert p2_sample_acc["produced"] >= 400
    assert supervisor.emg_sample_accounting.consumed == p2_sample_acc["enqueued"]

    expected_seq = 0
    for batch in supervisor.received_emg_batches:
        assert batch.source_kind == "mock"
        assert batch.seq_start == expected_seq
        assert batch.raw_uv.shape == (batch.sample_count, 16)
        assert batch.filtered_uv is None
        assert np.all(np.isfinite(batch.raw_uv))
        expected_seq = batch.seq_end
    assert expected_seq == p2_sample_acc["enqueued"]

    exit_codes = supervisor.shutdown_all(timeout_sec=5.0)
    assert exit_codes == {ProcessRole.P2_EMG: 0}
    assert mp.active_children() == []


# =========================================================================
# S021 · Real P2 Normal STOP_STREAM Tail Reconciliation Regression Suite
# =========================================================================


def _drain_status_until(status_q: queue.Queue, target: StatusEventType) -> dict:
    found = None
    while not status_q.empty():
        ev = status_q.get_nowait()
        if ev.event_type == target:
            found = ev.payload
    assert found is not None, f"Expected status event {target}"
    return found


def _make_p2_ble_runtime(
    tmp_path: Path,
    transport: SimulatedBleGattTransport,
    clock: VirtualClock,
    *,
    sample_rate_hz: int = 1000,
) -> tuple[P2EmgRuntime, BleakEmgSource, queue.Queue, queue.Queue]:
    cfg = AppConfig()
    cfg.data_root_dir = str(tmp_path)
    cfg.collection_mode = "emg_only"
    cfg.emg.source_kind = "ble"
    cfg.emg.target_device_id = "FA:05:9D:5C:23:C4"
    cfg.emg.sample_rate_hz = sample_rate_hz
    cfg.emg.resampler = cfg.emg.resampler.__class__(
        enabled=True, target_sample_rate_hz=sample_rate_hz
    )
    cfg.emg.enable_bandpass = False
    cfg.emg.enable_notch = False
    cfg.emg.validate()
    source = BleakEmgSource(
        device_id="FA:05:9D:5C:23:C4",
        sample_rate_hz=sample_rate_hz,
        ble_config=BleDeviceConfig(sampling_rate=sample_rate_hz),
        transport=transport,
        clock_fn=clock.now_mono_ns,
        sleep_fn=clock.sleep,
    )
    data_q: queue.Queue = queue.Queue(maxsize=1024)
    status_q: queue.Queue = queue.Queue()
    runtime = P2EmgRuntime(
        cfg,
        queue.Queue(),
        status_q,
        emg_data_queue=data_q,
        source=source,
        ble_transport=transport,
    )
    return runtime, source, data_q, status_q


def test_s021_p2_stop_reproduces_s014_tail_missing_1_and_writes_slot_gap(tmp_path: Path) -> None:
    """Reproduce S014 epoch 0 (boot_id=1667771626, drained=1, end_slot=30163, next=30162)."""
    from emg_client.emg.contracts import V5Fad3Flags
    from emg_client.emg.parser import decode_stop_stream_resp, encode_fad3_v5_packet

    # Real S014 epoch 0 STOP_STREAM ACK bytes from 证据/S014/20261225-实测摘要.json
    s014_stop = decode_stop_stream_resp(bytes.fromhex("058500090001000075d301000000000001cc4bde"))
    assert (s014_stop.stream_id, s014_stop.end_slot, s014_stop.drained_flag) == (1, 30163, 1)

    clock = VirtualClock()
    dev = BleDiscoveredDevice(
        "FA:05:9D:5C:23:C4", "CQUT BCI", -45, (BleConstants.SERVICE_UUID_PRIMARY,)
    )
    transport = SimulatedBleGattTransport(
        discovered_devices=[dev],
        boot_id=1667771626,
        device_uid=0xD69B45CDE37F5EDA,
        negotiated_mtu=247,
    )
    runtime, source, data_q, status_q = _make_p2_ble_runtime(tmp_path, transport, clock)
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "start-s014-e0",
            {"session_id": "s014-e0", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)

    # Deliver tail packet ending at slot 30161 (so next_expected_slot == 30162),
    # while STOP_STREAM reports drained_flag=1 and end_slot=30163.
    adc = np.full((6, 16), 33768, dtype=np.uint16)
    pkt = encode_fad3_v5_packet(
        stream_id=1,
        packet_seq=5026,
        first_slot=30156,
        timestamps_us=[30_159_000 + i * 1000 for i in range(6)],
        raw_adc=adc,
        flags=int(V5Fad3Flags.TIMING_ANOMALY),
    )
    transport.push_fad3_packet(pkt)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    # This tail-only replay omitted [0, 30156) of a freshly started V5 stream.
    assert runtime._reorder.next_expected_slot == 0
    clock.advance_ms(runtime.config.emg.reorder_window_seconds * 1000)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    assert runtime._reorder.next_expected_slot == 30162

    transport.stop_stream_end_slot_override = 30163
    transport.stop_stream_drained_flag = 1
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-s014-e0")
    )
    stopped = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)

    # Known missing tail slot [30162, 30163) recorded; zero fake raw points synthesized!
    assert stopped["confirmed_missing_slots"] == 30156 + 1
    assert stopped["reorder_quality"]["confirmed_missing_slots"] == 30156 + 1
    assert stopped["reorder_quality"]["settled_gap_count"] == 2
    assert stopped["reorder_quality"]["next_expected_slot"] == 30163
    assert stopped["sample_accounting"]["enqueued"] == 6
    assert stopped["tail_integrity"] == "verified"
    stop_cmd = stopped["quality_metrics"]["stop_command"]
    assert stop_cmd["tail_reconciliation"] == "tail_missing"
    assert stop_cmd["tail_missing_slots"] == 1
    assert stop_cmd["tail_missing_range"] == [30162, 30163]
    assert stop_cmd["observed_next_expected_slot"] == 30162
    assert stop_cmd["final_next_expected_slot"] == 30163
    assert stop_cmd["end_slot"] == 30163
    assert stop_cmd["boot_id"] == 1667771626

    # Verify exact half-open SlotGapInterval [30162, 30163) is emitted to P4 and persisted to CSV!
    packets = []
    while not data_q.empty():
        packets.append(data_q.get_nowait())
    emitted_gaps = [g for p in packets for g in p.slot_gap_intervals]
    assert [(g.stream_id, g.start_slot, g.end_slot) for g in emitted_gaps] == [
        (1, 0, 30156), (1, 30162, 30163),
    ]

    p4_q: queue.Queue = queue.Queue()
    for p in packets:
        p4_q.put(p)
    p4_status: queue.Queue = queue.Queue()
    p4 = P4StorageRuntime(runtime.config, queue.Queue(), p4_status, emg_data_queue=p4_q)
    p4.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P4_STORAGE,
            "p4-start",
            {"session_id": "s014-e0", "mode": "emg_only"},
        )
    )
    p4.drain_all_queues()
    p4.handle_command(
        ControlCommand(
            ControlCommandType.STOP_SESSION,
            ProcessRole.P4_STORAGE,
            "p4-stop",
            {
                "emg_quality_metrics": stopped["quality_metrics"],
                "raw_slot_segments": stopped["raw_slot_segments"],
                "resampling_quality": stopped["resampling_quality"],
                "reorder_quality": stopped["reorder_quality"],
                "filter_epochs": stopped["filter_epochs"],
                "tail_integrity": stopped["tail_integrity"],
            },
        )
    )
    _drain_status_until(p4_status, StatusEventType.SESSION_STOPPED)
    assert p4._last_finalize_summary is not None
    with ZipFile(p4._last_finalize_summary.zip_path, "r") as zf:
        gap_rows = list(csv.DictReader(io.StringIO(zf.read("emg_slot_gaps.csv").decode("utf-8"))))
        segment, = json.loads(zf.read("manifest.json"))["raw_slot_segments"]
    assert (segment["start_slot"], segment["end_slot"]) == (0, 30163)
    assert [(int(g["start_slot"]), int(g["end_slot"]), int(g["gap_slots"])) for g in gap_rows] == [
        (0, 30156, 30156), (30162, 30163, 1),
    ]
    source.disconnect()


def test_s021_p2_stop_normal_short_tail_10151_and_late_final_packets(tmp_path: Path) -> None:
    """Cover S014 epoch 1 short tail 10151 and both late-final-packet drain paths."""
    from emg_client.emg.contracts import V5Fad3Flags
    from emg_client.emg.parser import decode_stop_stream_resp, encode_fad3_v5_packet

    s014_e1_stop = decode_stop_stream_resp(
        bytes.fromhex("058500120002000027a701000000000002673eff")
    )
    assert (s014_e1_stop.stream_id, s014_e1_stop.end_slot, s014_e1_stop.drained_flag) == (
        2,
        10151,
        1,
    )

    clock = VirtualClock()
    dev = BleDiscoveredDevice(
        "FA:05:9D:5C:23:C4", "CQUT BCI", -45, (BleConstants.SERVICE_UUID_PRIMARY,)
    )
    transport = SimulatedBleGattTransport(
        discovered_devices=[dev],
        boot_id=1667771626,
        device_uid=0xD69B45CDE37F5EDA,
    )
    runtime, source, _, status_q = _make_p2_ble_runtime(tmp_path, transport, clock)

    # Case A: Normal short tail 10151 arriving during STOP_STREAM drain before FAD2 ACK
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "s1",
            {"session_id": "short-tail-10151", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    adc6 = np.full((6, 16), 33768, dtype=np.uint16)
    adc5 = np.full((5, 16), 33768, dtype=np.uint16)
    pkt_prev = encode_fad3_v5_packet(
        stream_id=1,
        packet_seq=1690,
        first_slot=10140,
        timestamps_us=[10_140_000 + i * 1000 for i in range(6)],
        raw_adc=adc6,
    )
    pkt_short_tail = encode_fad3_v5_packet(
        stream_id=1,
        packet_seq=1691,
        first_slot=10146,
        timestamps_us=[10_146_000 + i * 1000 for i in range(5)],
        raw_adc=adc5,
        flags=int(V5Fad3Flags.SHORT_TAIL),
    )
    transport.push_fad3_packet(pkt_prev)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    # Deliver short tail during STOP_STREAM before ACK (simulating firmware ring drain)
    transport.stop_stream_tail_packets = [pkt_short_tail]
    transport.stop_stream_end_slot_override = 10151
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-s1")
    )
    stopped1 = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert stopped1["tail_integrity"] == "verified"
    # Only the omitted prefix is missing. The short tail itself is complete.
    assert stopped1["confirmed_missing_slots"] == 10140
    prefix, = stopped1["reorder_quality"]["settled_gaps"]
    assert (prefix["start_slot"], prefix["end_slot"]) == (0, 10140)
    assert stopped1["quality_metrics"]["stop_command"]["tail_missing_slots"] == 0
    assert stopped1["reorder_quality"]["next_expected_slot"] == 10151
    assert stopped1["quality_metrics"]["stop_command"]["tail_reconciliation"] == "complete"
    ledger = stopped1["quality_metrics"]["stop_command"]
    assert ledger["device_stats_end"]["page0"]["total_sched_slots"] == 10151
    assert ledger["device_stats_end"]["page1"]["first_submit_samples"] == 11
    assert ledger["device_stats_end"]["page2"]["pending_samples"] == 0
    assert ledger["planned_slots_s"] == 10151
    assert transport.written_opcodes[-4:] == [V5Opcode.STOP_STREAM] + [V5Opcode.GET_STATS] * 3

    # Case B: Out-of-order late packet fills exposed gap before reorder flush on STOP_STREAM
    transport.stop_stream_end_slot_override = None
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "s2",
            {"session_id": "late-ooo", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    p0 = encode_fad3_v5_packet(
        stream_id=2, packet_seq=0, first_slot=0,
        timestamps_us=[1000 + i * 1000 for i in range(6)], raw_adc=adc6,
    )
    p1 = encode_fad3_v5_packet(
        stream_id=2, packet_seq=1, first_slot=6,
        timestamps_us=[7000 + i * 1000 for i in range(6)], raw_adc=adc6,
    )
    p2 = encode_fad3_v5_packet(
        stream_id=2, packet_seq=2, first_slot=12,
        timestamps_us=[13000 + i * 1000 for i in range(6)], raw_adc=adc6,
    )
    transport.push_fad3_packet(p0)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    transport.push_fad3_packet(p2)  # Exposes gap [6, 12); p2 buffered in reorder
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    assert runtime._reorder.pending_samples == 6
    # Late p1 arrives during STOP_STREAM -> must backfill BEFORE flush & reconcile!
    transport.stop_stream_tail_packets = [p1]
    transport.stop_stream_end_slot_override = 18
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-s2")
    )
    stopped2 = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert stopped2["tail_integrity"] == "verified"
    assert stopped2["confirmed_missing_slots"] == 0
    assert stopped2["reorder_quality"]["next_expected_slot"] == 18
    assert stopped2["quality_metrics"]["stop_command"]["tail_reconciliation"] == "complete"
    source.disconnect()


def test_s021_p2_stop_empty_stream_not_drained_timeout_and_mismatches(tmp_path: Path) -> None:
    """Cover empty stream, drained_flag=0, STOP timeout, and stream_id/boot_id mismatch."""
    clock = VirtualClock()
    dev = BleDiscoveredDevice(
        "FA:05:9D:5C:23:C4", "CQUT BCI", -45, (BleConstants.SERVICE_UUID_PRIMARY,)
    )
    transport = SimulatedBleGattTransport(discovered_devices=[dev], boot_id=0x11112222)
    runtime, source, _, status_q = _make_p2_ble_runtime(tmp_path, transport, clock)

    # 1. Empty stream with end_slot=0, drained=1 -> verified, 0 missing
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "empty0",
            {"session_id": "empty0", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-empty0")
    )
    s_empty0 = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert s_empty0["tail_integrity"] == "verified"
    assert s_empty0["confirmed_missing_slots"] == 0
    assert not s_empty0.get("raw_slot_segments")
    assert s_empty0["sample_accounting"]["enqueued"] == 0
    assert s_empty0["quality_metrics"]["stop_command"]["tail_reconciliation"] == "empty"

    # 2. Empty stream with end_slot=4, drained=1 -> exact missing [0, 4)
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "empty4",
            {"session_id": "empty4", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    transport.stop_stream_end_slot_override = 4
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-empty4")
    )
    s_empty4 = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert s_empty4["confirmed_missing_slots"] == 4
    assert s_empty4["sample_accounting"]["enqueued"] == 0
    assert s_empty4["reorder_quality"]["settled_gap_count"] == 1
    assert s_empty4["quality_metrics"]["stop_command"]["tail_missing_range"] == [0, 4]

    # 3. Timeout / not drained (drained_flag=0) -> unknown, NO fabricated gap
    transport.stop_stream_end_slot_override = 10
    transport.stop_stream_drained_flag = 0
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "undrained",
            {"session_id": "undrained", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    transport.push_fad3_v5_samples(np.full((6, 16), 33768, dtype=np.uint16), sample_rate_hz=1000)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-undrained")
    )
    s_undrained = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert s_undrained["tail_integrity"] == "unknown"
    assert s_undrained["tail_integrity_reason"] == "stop_stream_not_drained"
    assert s_undrained["confirmed_missing_slots"] == 0
    segment, = s_undrained["raw_slot_segments"]
    assert segment["end_slot"] == 6 and not segment["tail_verified"]

    # 4. STOP_STREAM ACK timeout -> unknown, NO fabricated gap
    transport.stop_stream_drained_flag = 1
    transport.stop_stream_end_slot_override = None
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "timeout",
            {"session_id": "timeout", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    transport.push_fad3_v5_samples(np.full((6, 16), 33768, dtype=np.uint16), sample_rate_hz=1000)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    transport.drop_next_fad2_acks = 10  # Drop STOP_STREAM and QUERY_TXN ACKs
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-timeout")
    )
    s_timeout = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert s_timeout["tail_integrity"] == "unknown"
    assert s_timeout["tail_integrity_reason"] == "stop_stream_timeout"
    assert s_timeout["confirmed_missing_slots"] == 0
    assert not s_timeout["raw_slot_segments"][-1]["tail_verified"]

    # 5. Mismatched stream_id in STOP_STREAM ACK -> unknown, NO fabricated gap
    transport.drop_next_fad2_acks = 0
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "mismatch",
            {"session_id": "mismatch", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    transport.push_fad3_v5_samples(np.full((6, 16), 33768, dtype=np.uint16), sample_rate_hz=1000)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    transport.stop_stream_response_stream_id_override = 99
    transport.stop_stream_end_slot_override = 20
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-mismatch")
    )
    s_mis = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert s_mis["tail_integrity"] == "unknown"
    assert s_mis["tail_integrity_reason"] == "stop_stream_id_mismatch"
    assert s_mis["confirmed_missing_slots"] == 0

    # 6. Mismatched boot_id between started stream and stop context -> unknown, NO fabricated gap
    transport.stop_stream_response_stream_id_override = None
    transport.stop_stream_end_slot_override = 20
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "boot-mismatch",
            {"session_id": "boot-mismatch", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    transport.push_fad3_v5_samples(np.full((6, 16), 33768, dtype=np.uint16), sample_rate_hz=1000)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    runtime._active_stream_boot_id = 0xDEADBEEF  # Simulate cross-boot identity divergence
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-boot-mismatch")
    )
    s_boot_mis = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert s_boot_mis["tail_integrity"] == "unknown"
    assert s_boot_mis["tail_integrity_reason"] == "stop_stream_boot_id_mismatch"
    assert s_boot_mis["confirmed_missing_slots"] == 0
    source.disconnect()


def test_s021_p2_disconnect_reboot_same_stream_id_different_boot_id_and_mark_preview(
    tmp_path: Path,
) -> None:
    """Cover S014 epoch 2->3 reboot (same stream_id=1, different boot_id) & preserved MARK."""
    clock = VirtualClock()
    dev = BleDiscoveredDevice(
        "FA:05:9D:5C:23:C4", "CQUT BCI", -45, (BleConstants.SERVICE_UUID_PRIMARY,)
    )
    transport = SimulatedBleGattTransport(
        discovered_devices=[dev],
        boot_id=1667771626,
        device_uid=0xD69B45CDE37F5EDA,
    )
    runtime, source, _, status_q = _make_p2_ble_runtime(tmp_path, transport, clock)

    # Start emg_only with auto-resume enabled
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "start-reboot",
            {
                "session_id": "s014-reboot",
                "collection_mode": "emg_only",
                "emg_only_auto_resume_on_disconnect": True,
            },
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    adc6 = np.full((6, 16), 33768, dtype=np.uint16)
    transport.push_fad3_v5_samples(adc6, sample_rate_hz=1000)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    assert runtime._reorder.active_stream_id == 1

    # Unexpected disconnect + device reboot (new boot_id=1083165654, stream_id resets to 1!)
    transport.simulate_unexpected_disconnect()
    runtime.acquire_and_process_once(read_timeout_s=0.0)  # Detects disconnect -> unknown
    transport.boot_id = 1083165654
    transport._last_stream_id = 0  # Reboot resets firmware stream_id counter -> next stream_id == 1
    clock.advance_ms(100.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)  # Reconnects & resumes stream_id=1
    assert source.active_stream_id == 1
    assert source.fad0_capabilities is not None and source.fad0_capabilities.boot_id == 1083165654

    # Deliver 12 samples on rebooted stream_id=1, then STOP with end_slot=13 (tail missing 1)
    transport.push_fad3_v5_samples(adc6, sample_rate_hz=1000)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    transport.push_fad3_v5_samples(adc6, sample_rate_hz=1000)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    transport.stop_stream_end_slot_override = 13
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-reboot")
    )
    stopped = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    # Must preserve prior disconnect unknown status AND record rebooted stream's tail gap [12, 13)!
    assert stopped["tail_integrity"] == "unknown"
    assert stopped["tail_integrity_reason"] == "ble_unexpected_disconnect"
    assert stopped["disconnect_count"] == 1
    assert stopped["confirmed_missing_slots"] == 1
    assert stopped["reorder_quality"]["unique_valid_slots_accepted"] == 18
    assert stopped["reorder_quality"]["current_stream_unique_accepted"] == 12
    stop_cmd = stopped["quality_metrics"]["stop_command"]
    assert stop_cmd["boot_id"] == 1083165654
    assert stop_cmd["stream_id"] == 1
    assert stop_cmd["tail_reconciliation"] == "tail_missing"
    assert stop_cmd["tail_missing_range"] == [12, 13]

    # Same stream_id=1 on a third boot with 0 received packets before STOP_STREAM(end_slot=5):
    # must NOT compare old boot's next_expected_slot against new boot's end_slot!
    transport.stop_stream_end_slot_override = None
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "start-reboot-zero",
            {
                "session_id": "s014-reboot-zero",
                "collection_mode": "emg_only",
                "emg_only_auto_resume_on_disconnect": True,
            },
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    transport.push_fad3_v5_samples(adc6, sample_rate_hz=1000)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    transport.simulate_unexpected_disconnect()
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    transport.boot_id = 2020202020
    transport._last_stream_id = 0
    clock.advance_ms(100.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    assert source.active_stream_id == 1
    transport.stop_stream_end_slot_override = 5
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop-reboot-zero")
    )
    stopped_zero = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert stopped_zero["tail_integrity"] == "unknown"
    assert stopped_zero["tail_integrity_reason"] == "ble_unexpected_disconnect"
    assert stopped_zero["confirmed_missing_slots"] == 5
    assert stopped_zero["quality_metrics"]["stop_command"]["tail_missing_range"] == [0, 5]

    # Preserved preview MARK path remains untouched (no STOP_STREAM sent when keep_preview=True)
    transport.stop_stream_end_slot_override = None
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.CONFIGURE_DEVICE,
            ProcessRole.P2_EMG,
            "preview-on",
            {"connect": True, "preview": True},
        )
    )
    _drain_status_until(status_q, StatusEventType.DEVICE_CONFIGURED)
    stop_count_before = source.link_diagnostics.stop_stream_sent_count
    runtime.handle_command(
        ControlCommand(
            ControlCommandType.START_SESSION,
            ProcessRole.P2_EMG,
            "mark-start",
            {"session_id": "mark-keep-preview", "collection_mode": "emg_only"},
        )
    )
    _drain_status_until(status_q, StatusEventType.SESSION_STARTED)
    transport.push_fad3_v5_samples(adc6, sample_rate_hz=1000)
    clock.advance_ms(6.0)
    runtime.acquire_and_process_once(read_timeout_s=0.0)
    runtime.handle_command(
        ControlCommand(ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "mark-stop")
    )
    mark_stopped = _drain_status_until(status_q, StatusEventType.SESSION_STOPPED)
    assert source.link_diagnostics.stop_stream_sent_count == stop_count_before
    assert source.is_streaming is True
    assert mark_stopped["tail_integrity"] == "verified"
    assert (
        mark_stopped["quality_metrics"]["stop_command"]["response_status"]
        == "kept_streaming_for_preview"
    )
    source.disconnect()



def _preview_session(tmp_path, clock):
    dev = BleDiscoveredDevice(
        "FA:05:9D:5C:23:C4", "CQUT BCI", -45, (BleConstants.SERVICE_UUID_PRIMARY,)
    )
    transport = SimulatedBleGattTransport(discovered_devices=[dev])
    runtime, source, data, status = _make_p2_ble_runtime(tmp_path, transport, clock)

    def command(kind, target, **payload):
        runtime.handle_command(ControlCommand(kind, ProcessRole.P2_EMG, kind.value, payload))
        return _drain_status_until(status, target)

    command(
        ControlCommandType.CONFIGURE_DEVICE, StatusEventType.DEVICE_CONFIGURED,
        connect=True, preview=True,
    )
    return runtime, source, transport, data, command


def test_s031_preview_proof_requires_valid_timing_and_same_stream_at_mark(tmp_path):
    runtime, source, transport, _, command = _preview_session(tmp_path, VirtualClock())
    try:
        waiting = runtime.build_telemetry_payload()
        link = waiting["ble_link_diagnostics"]
        assert link["configured_rate_hz"] == 1000 and link["phase2_streaming"]
        assert not waiting["first_packet_received"]
        start = {
            "session_id": "s031", "collection_mode": "emg_only",
            "required_ble_preview_ns": link["stream_started_mono_ns"],
        }
        from emg_client.emg.parser import encode_fad3_v5_packet

        packet = encode_fad3_v5_packet(
            source.active_stream_id, 0, 0, timestamps_us=[1000, 2000],
            raw_adc=np.zeros((2, 16), dtype=np.uint16),
        )
        transport.push_fad3_packet(packet[:20] + bytes(2) + packet[22:])
        assert not source.has_received_first_stream_packet
        command(ControlCommandType.START_SESSION, StatusEventType.ERROR, **start)
        assert runtime.preview_active and not runtime.session_active
        transport.push_fad3_packet(packet)
        assert runtime.build_telemetry_payload()["first_packet_received"]

        # The user clicked Start, then the stream changed while storage was preparing.
        source.stop_stream()
        assert not source.has_received_first_stream_packet
        source.send_set_config()
        configured = runtime.build_telemetry_payload()["ble_link_diagnostics"]
        assert configured["configured_rate_hz"] == 1000
        assert not configured["phase2_streaming"] and not configured["stream_started_mono_ns"]
        source.start_stream()
        transport.push_fad3_v5_samples(np.zeros((2, 16), dtype=np.uint16))
        assert source.has_received_first_stream_packet
        command(ControlCommandType.START_SESSION, StatusEventType.ERROR, **start)
        assert runtime.preview_active and not runtime.session_active
        assert V5Opcode.MARK not in transport.written_opcodes
    finally:
        source.disconnect()


@pytest.mark.parametrize("rate,fh_code", [(250, 16), (500, 14), (1000, 11), (1200, 11), (2000, 11)])
def test_s027_ble_hardware_rates_round_trip(rate: int, fh_code: int) -> None:
    transport = SimulatedBleGattTransport()
    source = BleakEmgSource(
        device_id="AA:BB:CC:DD:EE:01", sample_rate_hz=rate, transport=transport,
    )
    try:
        source.connect()
        source.start_stream()
        assert source.last_set_config_response.sample_rate_hz == rate
        assert source.last_set_config_response.eff_fh_code == fh_code
        assert transport.written_opcodes.count(V5Opcode.SET_CONFIG) == 1
        assert transport.written_opcodes.count(V5Opcode.START_STREAM) == 1
    finally:
        source.disconnect()


@pytest.mark.parametrize("rate", [1949, 999, 249, 4000])
def test_s027_invalid_ble_rate_never_connects_or_stops_preview(tmp_path, rate):
    idle = SimulatedBleGattTransport()
    cfg = AppConfig()
    cfg.emg.source_kind = "ble"
    cfg.emg.sample_rate_hz = rate
    cfg.emg.enable_bandpass = False
    cfg.emg.resampler = replace(cfg.emg.resampler, target_sample_rate_hz=min(rate, 798))
    cfg.validate()
    legacy = P2EmgRuntime(cfg, queue.Queue(), queue.Queue(), ble_transport=idle)
    with pytest.raises(ValueError, match=str(rate)):
        legacy.source.connect()
    assert not idle.written_opcodes and not idle.is_connected()

    runtime, source, transport, _, command = _preview_session(tmp_path, VirtualClock())
    before = runtime.config.to_dict()
    commands = list(transport.written_opcodes)
    sid = source.active_stream_id
    try:
        cfg.emg.target_device_id = source.device_id
        with pytest.raises(ValueError, match=str(rate)):
            source.reconfigure_stream_parameters(sample_rate_hz=rate)
        for kind, payload in (
            (ControlCommandType.CONFIGURE_DEVICE,
             {"connect": True, "preview": True, "emg_config": asdict(cfg.emg)}),
            (ControlCommandType.CONFIGURE_DEVICE, {"connect": True, "emg_config": cfg.emg}),
            (ControlCommandType.CONFIGURE_DEVICE, {"connect": False, "emg_config": cfg.emg}),
            (ControlCommandType.DISCOVER_DEVICES, {"emg_config": asdict(cfg.emg)}),
            (ControlCommandType.UPDATE_CONFIG, {"emg_config": asdict(cfg.emg)}),
            (ControlCommandType.START_SESSION, {"config": cfg.to_dict()}),
        ):
            rejected = command(kind, StatusEventType.ERROR, **payload)
            assert f"腕带不支持 {rate} Hz" in rejected["error"]
            assert runtime.preview_active and source.active_stream_id == sid
            assert transport.written_opcodes == commands
            assert runtime.config.to_dict() == before
    finally:
        source.disconnect()


def test_s027_bad_preview_request_does_not_cancel_background_control(tmp_path, monkeypatch):
    runtime, source, transport, _, command = _preview_session(tmp_path, VirtualClock())
    commands = list(transport.written_opcodes)
    try:
        bad = command(ControlCommandType.START_SESSION, StatusEventType.ERROR, config=None)
        assert bad["preview_active"]
        with pytest.raises(ValueError):
            source.send_set_config(sample_rate_hz=1000.1)
        invalid = replace(runtime.config.emg, sample_rate_hz=1949)
        runtime._background_mode = True
        monkeypatch.setattr(source, "cancel_control", lambda: pytest.fail("cancelled valid stream"))
        result = command(ControlCommandType.CONFIGURE_DEVICE, StatusEventType.ERROR,
                         connect=True, preview=True, emg_config=asdict(invalid))
        assert result["preview_active"] and runtime.preview_active
        assert not runtime._deferred_commands and transport.written_opcodes == commands
    finally:
        source.disconnect()


def _preview_zip(tmp_path, runtime, data, stopped):
    from emg_client.storage.bundle_writer import SessionBundleWriter

    # Local fixture exercising the BLE/OpenCV metadata gate, never sent to a server.
    writer = SessionBundleWriter(
        data_root_dir=tmp_path, session_id="fixture", mode="continuous",
        sample_rate_hz=1000, emg_config=runtime.config.emg, vision_source_kind="opencv",
    )
    while not data.empty():
        writer.write_emg_batch(data.get_nowait())
    return writer.finalize(
        emg_quality_metrics=stopped["quality_metrics"],
        resampling_quality=stopped["resampling_quality"],
        reorder_quality=stopped["reorder_quality"],
        filter_epochs=stopped["filter_epochs"],
        raw_slot_segments=stopped.get("raw_slot_segments"),
        tail_integrity=stopped["tail_integrity"],
    ).zip_path


@pytest.mark.parametrize("pending,delay_ms", [(3, 80), (0, 20), (3, 0), (3, 400)])
def test_preview_mark_inflight_and_crossing_packets(tmp_path, pending, delay_ms):
    from emg_client.storage.upload_eligibility import evaluate_upload_eligibility

    clock = VirtualClock()
    runtime, source, transport, data, command = _preview_session(tmp_path, clock)

    def push(first, n=6):
        adc = np.full((n, 16), 32768 + 100, dtype=np.uint16)
        slots = np.arange(first, first + n)
        adc[(slots < 30) | (slots >= 96)] = 40000
        transport.push_fad3_v5_samples(adc, first_slot=first)

    push(21)
    # Three sampled but still unsubmitted slots. MARK latches before its ACK is delivered.
    transport.advance_schedule(3, pending_samples=3)
    send_ack = transport._send_fad2

    def with_crossing_notifications(response):
        if transport.written_opcodes[-1] == V5Opcode.MARK:
            if transport.executed_mark_count == 1:
                push(27)
            elif not delay_ms:
                push(93)
            elif delay_ms == 400:
                push(93)  # Expose a real gap, then receive its backfill after 150 ms.
        send_ack(response)

    transport._send_fad2 = with_crossing_notifications
    command(ControlCommandType.START_SESSION, StatusEventType.SESSION_STARTED, mode="continuous")
    for first in range(33, 93 if delay_ms != 400 else 87, 6):
        push(first)
    clock.advance_ms(6)
    runtime.acquire_and_process_once(0.0)
    transport.advance_schedule(9 if delay_ms == 400 else 3, pending_samples=pending)
    start_ns = clock.now_mono_ns()
    delivered = False

    def wait_for_tail(seconds):
        nonlocal delivered
        clock.sleep(seconds)
        if not delivered and clock.now_mono_ns() >= start_ns + delay_ms * 1_000_000:
            push(87 if delay_ms == 400 else 93)
            delivered = True

    source._sleep_fn = wait_for_tail
    stopped = command(ControlCommandType.STOP_SESSION, StatusEventType.SESSION_STOPPED)
    assert transport.executed_mark_count == 2
    assert stopped["tail_integrity"] == "verified"
    assert stopped["confirmed_missing_slots"] == 0
    assert stopped["reorder_quality"]["emitted_samples"] == 66
    assert stopped["notification_accounting"]["discarded"] == 0
    assert stopped["clock_probe_count"] == 2
    assert transport.written_opcodes[-10:] == (
        [V5Opcode.CLOCK_PROBE, V5Opcode.MARK] + [V5Opcode.GET_STATS] * 3
    ) * 2
    assert stopped["preview_active"] and runtime._reorder.next_expected_slot == 99
    assert runtime._reorder.diagnostics.emitted_samples == 3
    assert source.is_streaming
    path = _preview_zip(tmp_path, runtime, data, stopped)
    with ZipFile(path) as zf:
        quality = json.loads(zf.read("quality.json"))
        manifest = json.loads(zf.read("manifest.json"))
        segment, = manifest["raw_slot_segments"]
        assert (segment["start_slot"], segment["end_slot"]) == (30, 96)
        metrics = quality["emg_quality_metrics"]
        lag = metrics["ble_link_diagnostics"]["dequeue_lag_ms"]
        assert lag["count"] > 0 and lag["max"] == 6
        stop = metrics["stop_command"]
        assert stop["mark_drain_completed"] is True
        assert stop["mark_drain_elapsed_ms"] == delay_ms
        assert (stop["mark_start_slot"], stop["mark_end_slot"]) == (30, 96)
        assert stop["planned_slots_s"] == 66
        assert stop["device_stats_start"]["stream_id"] == stop["stream_id"]
        assert stop["device_stats_end"]["page2"]["pending_samples"] == pending
        assert stop["device_stats_end"]["page0"]["total_sched_slots"] == 99
        for key in ("missed", "spi_err", "ring_drop", "tx_drop", "timing_anomaly"):
            assert stop[f"delta_{key}"] == 0
        assert manifest["upload_eligibility"] == "eligible"
        timing = csv.DictReader(io.StringIO(zf.read("emg_timing.csv").decode()))
        assert [int(row["slot"]) for row in timing] == list(range(30, 96))
        for filename in ("emg_raw.csv", "emg.csv"):
            rows = list(csv.DictReader(io.StringIO(zf.read(filename).decode())))
            assert len(rows) == 66
            assert all(abs(float(row["emg_ch0"])) < 100 for row in rows)
    assert evaluate_upload_eligibility(path).eligible
    source.disconnect()


def test_preview_start_timeout_queries_original_mark_once_and_aborts(tmp_path):
    clock = VirtualClock()
    runtime, source, transport, data, command = _preview_session(tmp_path, clock)
    transport.drop_next_fad2_acks = 10
    failure = command(ControlCommandType.START_SESSION, StatusEventType.ERROR, mode="emg_only")
    assert failure["operation"] == "mark_record_start"
    assert transport.executed_mark_count == 1
    assert V5Opcode.QUERY_TXN in transport.written_opcodes
    assert not runtime.session_active and data.empty()
    assert runtime.preview_active
    transport.drop_next_fad2_acks = 0
    source.disconnect()


@pytest.mark.parametrize("failure", ["disconnect", "timeout", "stats", "no_data", "driver"])
def test_preview_unverified_tail_blocks_upload(tmp_path, failure):
    from emg_client.storage.upload_eligibility import evaluate_upload_eligibility

    clock = VirtualClock()
    runtime, source, transport, data, command = _preview_session(tmp_path, clock)
    command(ControlCommandType.START_SESSION, StatusEventType.SESSION_STARTED, mode="continuous")
    if failure != "no_data":
        transport.push_fad3_v5_samples(np.full((6, 16), 33768, dtype=np.uint16))
    if failure == "disconnect":
        send = transport._send_fad2

        def disconnect_at_mark(response):
            if transport.written_opcodes[-1] == V5Opcode.MARK:
                transport.simulate_unexpected_disconnect()
            else:
                send(response)

        transport._send_fad2 = disconnect_at_mark
    elif failure == "driver":
        from bleak.exc import BleakError

        def write_failed(*args, **kwargs):
            raise BleakError("native GATT write failed")

        transport.write_fad1 = write_failed
    elif failure == "stats":
        from emg_client.emg.contracts import V5ErrCode

        transport.reject_opcodes[V5Opcode.GET_STATS] = V5ErrCode.INVALID_PARAM
    else:
        transport.advance_schedule(12 if failure == "no_data" else 6)
    stopped = command(ControlCommandType.STOP_SESSION, StatusEventType.SESSION_STOPPED)
    assert stopped["tail_integrity"] == "unknown"
    stop = stopped["quality_metrics"]["stop_command"]
    if failure in ("timeout", "no_data"):
        assert not stop["mark_drain_completed"]
        assert stop["mark_drain_elapsed_ms"] == 2500
        assert stopped["confirmed_missing_slots"] == (12 if failure == "no_data" else 6)
    if failure != "no_data":
        assert stopped["reorder_quality"]["emitted_samples"] == 6
        path = _preview_zip(tmp_path, runtime, data, stopped)
        assert evaluate_upload_eligibility(path).code == "local_only_integrity_unknown"
        if failure == "timeout":
            with ZipFile(path) as zf:
                gaps = list(csv.DictReader(io.StringIO(zf.read("emg_slot_gaps.csv").decode())))
                assert [(g["start_slot"], g["end_slot"]) for g in gaps] == [("6", "12")]
    source.disconnect()


def test_repeated_preview_sessions_use_new_bounds_and_stats(tmp_path):
    clock = VirtualClock()
    runtime, source, transport, data, command = _preview_session(tmp_path, clock)
    adc = np.full((6, 16), 33000, dtype=np.uint16)
    transport.timing_anomaly_slots = 4
    for lower in (0, 12):
        command(ControlCommandType.START_SESSION, StatusEventType.SESSION_STARTED, mode="emg_only")
        if lower:
            # A stale preview notification may arrive after the start transaction.
            transport.push_fad3_v5_samples(adc, first_slot=lower - 6)
            runtime.acquire_and_process_once(0)
        transport.push_fad3_v5_samples(adc, first_slot=lower)
        transport.timing_anomaly_slots += int(lower == 0)
        stopped = command(ControlCommandType.STOP_SESSION, StatusEventType.SESSION_STOPPED)
        ledger = stopped["quality_metrics"]["stop_command"]
        assert ledger["mark_start_slot"] == lower
        assert ledger["mark_end_slot"] == lower + 6
        assert ledger["delta_timing_anomaly"] == int(lower == 0)
        assert stopped["reorder_quality"]["emitted_samples"] == 6
        assert stopped["clock_probe_count"] == 0
        assert stopped["tail_integrity"] == "verified"
        transport.push_fad3_v5_samples(adc)
    assert runtime.sample_accounting.enqueued == 12
    assert transport.executed_start_count == 1
    source.disconnect()


def test_tail_received_at_deadline_is_unverified(tmp_path):
    clock = VirtualClock()
    runtime, source, transport, data, command = _preview_session(tmp_path, clock)
    command(ControlCommandType.START_SESSION, StatusEventType.SESSION_STARTED, mode="emg_only")
    transport.advance_schedule(6)
    deadline = clock.now_mono_ns() + 2_500_000_000

    def at_deadline(seconds):
        clock.sleep(seconds)
        if clock.now_mono_ns() == deadline:
            transport.push_fad3_v5_samples(np.full((6, 16), 33000), first_slot=0)

    source._sleep_fn = at_deadline
    stopped = command(ControlCommandType.STOP_SESSION, StatusEventType.SESSION_STOPPED)
    assert stopped["tail_integrity"] == "unknown"
    assert not stopped["quality_metrics"]["stop_command"]["mark_drain_completed"]
    assert stopped["confirmed_missing_slots"] == 6
    assert stopped["reorder_quality"]["emitted_samples"] == 0
    source.disconnect()
