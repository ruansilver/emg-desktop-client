"""Unit and integration tests for pure V5 BleakEmgSource and P2-EMG runtime."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import multiprocessing as mp
import queue
import time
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
