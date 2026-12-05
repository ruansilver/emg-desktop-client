"""Unit and integration tests for BleakEmgSource (3-platform BLE state machine) and P2-EMG."""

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
    calculate_reconnect_backoff_ms,
)
from emg_client.emg.quality_status import decode_rle_status
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import get_platform_bundle
from emg_client.processes import P2EmgRuntime, P4StorageRuntime, ProcessSupervisor
from tests.test_s008_p4_storage_bundle_and_gc import _current_rss_mib


class VirtualClock:
    """Deterministic monotonic & wall clock for instant BLE heartbeat and watchdog tests."""

    def __init__(
        self,
        start_mono_ns: int = 1_000_000_000,
        start_wall_ms: int = 1_700_000_000_000,
    ) -> None:
        self.mono_ns = int(start_mono_ns)
        self.wall_ms = int(start_wall_ms)
        self.sleep_calls_s: list[float] = []

    def now_mono_ns(self) -> int:
        return self.mono_ns

    def now_wall_ms(self) -> int:
        return self.wall_ms

    def advance_ms(self, delta_ms: float) -> None:
        delta_ns = int(round(delta_ms * 1_000_000.0))
        self.mono_ns += delta_ns
        self.wall_ms += int(round(delta_ms))

    def sleep(self, seconds: float) -> None:
        self.sleep_calls_s.append(float(seconds))
        self.advance_ms(seconds * 1000.0)


def test_ble_discovery_priority_fade_fadd_name_and_three_platform_ids() -> None:
    """Verify FADE > FADD > device_name discovery ranking and MAC/macOS UUID normalization."""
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
            device_id="aa-bb-cc-dd-ee-02",
            name="Unknown",
            rssi=-55,
            service_uuids=(BleConstants.SERVICE_UUID_ALTERNATE,),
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
        # Unrelated device filtered out; remaining 4 ranked by FADE (RSSI -60, -70) -> FADD -> Name
        assert [d.device_id for d in discovered] == [
            "AA:BB:CC:DD:EE:01",
            "3F2504E0-4F89-11D3-9A0C-0305E82C3301",
            "AA:BB:CC:DD:EE:02",
            "AA:BB:CC:DD:EE:03",
        ]
        assert discovered[0].matched_by_service is True
        assert discovered[1].matched_by_service is True
        assert discovered[2].matched_by_service is True
        assert discovered[3].matched_by_service is False


def test_ble_two_phase_handshake_5s_heartbeat_and_stop_stream_persistent_link() -> None:
    """Verify Phase 1 connect, Phase 2 2000Hz start, 5s cmd=4 heartbeat, and cmd=5 persistence."""
    clock = VirtualClock()
    transport = SimulatedBleGattTransport(battery_level=91, negotiated_mtu=502)
    ble_cfg = BleDeviceConfig(
        sampling_rate=2000,
        time_sync_interval_ms=5_000,
        time_sync_secret="emg_sync",
    )
    source = BleakEmgSource(
        device_id="aa:bb:cc:dd:ee:01",
        sample_rate_hz=2000,
        ble_config=ble_cfg,
        transport=transport,
        clock_fn=clock.now_mono_ns,
        wall_clock_ms_fn=clock.now_wall_ms,
        sleep_fn=clock.sleep,
    )

    # Cannot start stream before Phase 1 connect
    with pytest.raises(RuntimeError, match="before connect"):
        source.start_stream()

    # Phase 1: connect() establishes GATT, subscribes FAD2, reads battery, sends cmd=7
    source.connect()
    assert source.is_connected is True
    assert source.is_streaming is False
    assert source.phase == BleConnectionPhase.CONNECTED_PHASE1
    assert source.link_diagnostics.phase1_ready is True
    assert source.link_diagnostics.phase2_streaming is False
    assert source.link_diagnostics.fad2_subscribed is True
    assert source.link_diagnostics.fad3_subscribed is False
    assert source.link_diagnostics.battery_level == 91
    assert source.link_diagnostics.negotiated_mtu == 502
    assert source.link_diagnostics.cmd7_load_config_sent_count == 1
    assert transport.last_requested_services == (
        BleConstants.SERVICE_UUID_PRIMARY,
        BleConstants.SERVICE_UUID_ALTERNATE,
    )

    # Phase 2: start_stream() sends cmd=8 (sr=2000) -> delay -> cmd=3 -> delay -> subscribes FAD3
    source.start_stream()
    assert source.is_connected is True
    assert source.is_streaming is True
    assert source.phase == BleConnectionPhase.STREAMING
    assert source.link_diagnostics.cmd8_config_sent_count == 1
    assert source.link_diagnostics.last_cmd8_sampling_rate == 2000
    assert source.link_diagnostics.cmd3_start_sent_count == 1
    assert source.link_diagnostics.fad3_subscribed is True
    assert [c["cmd"] for c in transport.written_commands] == [7, 8, 3]
    assert transport.written_commands[1]["sr"] == 2000

    # Deliver a 2-segment FAD3 notification packet
    seg0_uv = np.linspace(-100.0, 100.0, 16)
    seg1_uv = np.linspace(-50.0, 150.0, 16)
    transport.push_fad3_segments([(1000, seg0_uv), (1001, seg1_uv)])

    batch1 = source.read_batch(timeout_s=0.01)
    assert batch1 is not None
    assert batch1.source_kind == "ble"
    assert batch1.device_id == "AA:BB:CC:DD:EE:01"
    assert batch1.sample_count == 2
    assert batch1.raw_uv.shape == (2, 16)
    np.testing.assert_allclose(batch1.raw_uv[0], seg0_uv, atol=BleConstants.EMG_UV_SCALE)
    np.testing.assert_allclose(batch1.raw_uv[1], seg1_uv, atol=BleConstants.EMG_UV_SCALE)

    # Advance virtual clock by 5.1s -> read_batch triggers cmd=4 time-sync heartbeat
    clock.advance_ms(5_100)
    transport.push_fad3_segments([(6100, seg0_uv)])
    batch2 = source.read_batch(timeout_s=0.01)
    assert batch2 is not None
    assert source.link_diagnostics.cmd4_heartbeat_sent_count == 1
    assert transport.written_commands[-1]["cmd"] == 4
    assert transport.written_commands[-1]["secret"] == "emg_sync"

    # Stop collection: acknowledge cmd=5, retain the subscription and close sample ingress.
    source.stop_stream()
    assert source.is_streaming is False
    assert source.is_connected is True
    assert source.phase == BleConnectionPhase.CONNECTED_PHASE1
    assert source.link_diagnostics.cmd5_stop_sent_count == 1
    assert source.link_diagnostics.fad3_subscribed is True
    assert not source._accept_fad3
    assert transport.is_connected() is True
    assert transport.disconnect_call_count == 0

    # Restart collection immediately on existing Phase 1 link without reconnecting GATT
    source.start_stream()
    assert source.is_connected is True
    assert source.is_streaming is True
    assert source.phase == BleConnectionPhase.STREAMING
    assert transport.connect_call_count == 1
    assert source.link_diagnostics.cmd8_config_sent_count == 2
    assert source.link_diagnostics.cmd3_start_sent_count == 2

    # Full disconnect stops stream and closes GATT link
    source.disconnect()
    assert source.is_streaming is False
    assert source.is_connected is False
    assert source.phase == BleConnectionPhase.IDLE
    assert source.link_diagnostics.cmd5_stop_sent_count == 2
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
        wall_clock_ms_fn=clock.now_wall_ms,
        sleep_fn=clock.sleep,
    )

    source.connect()
    source.start_stream()
    transport.push_fad3_segments([(1000, np.zeros(16))])
    assert source.read_batch(timeout_s=0.01) is not None

    # 1. Inject 2 transient connect failures, then advance clock past 15s stall_timeout_ms
    transport.connect_failures_remaining = 2
    clock.advance_ms(15_500)

    # read_batch detects stall -> triggers watchdog -> retries with 2s, 4s (fail), 8s (succeeds!)
    assert source.read_batch(timeout_s=0.01) is None
    diag = source.link_diagnostics
    assert diag.watchdog_trigger_count == 1
    assert diag.reconnect_attempt_count == 3
    assert diag.reconnect_failure_count == 2
    assert diag.reconnect_success_count == 1
    assert diag.reconnect_backoff_delays_ms == [2_000, 4_000, 8_000]
    # Phase 2 was automatically replayed upon reconnect!
    assert source.is_connected is True
    assert source.is_streaming is True
    assert source.phase == BleConnectionPhase.STREAMING
    assert diag.cmd8_config_sent_count == 2
    assert diag.cmd3_start_sent_count == 2

    # Push packet after watchdog recovery and confirm streaming works immediately
    transport.push_fad3_segments([(2000, np.ones(16) * 25.0)])
    recovered_batch = source.read_batch(timeout_s=0.01)
    assert recovered_batch is not None
    assert recovered_batch.sample_count == 1

    # 2. Simulate unexpected radio link loss callback during active streaming
    transport.simulate_unexpected_disconnect()
    assert diag.unexpected_disconnect_count == 1

    # Next read_batch automatically reconnects Phase 1 + replays Phase 2
    assert source.read_batch(timeout_s=0.01) is None
    assert diag.reconnect_success_count == 2
    assert source.is_connected is True
    assert source.is_streaming is True
    assert diag.cmd8_config_sent_count == 3
    assert diag.cmd3_start_sent_count == 3

    transport.push_fad3_segments([(3000, np.ones(16) * 50.0)])
    post_loss_batch = source.read_batch(timeout_s=0.01)
    assert post_loss_batch is not None
    assert post_loss_batch.sample_count == 1
    source.disconnect()


def test_p2_emg_runtime_2000hz_5min_equivalent_conservation_and_hot_reload(
    tmp_path: Path, monkeypatch,
) -> None:
    """Drive 300 s of Mock FAD3 data through the production P2 and P4 recording queues."""
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.sample_rate_hz = 2000
    cfg.emg.tick_unit = "us"

    status_q, data_q = queue.Queue(), queue.Queue(maxsize=512)
    runtime = P2EmgRuntime(
        cfg, queue.Queue(), status_q, emg_data_queue=data_q, realtime_mock_pacing=False,
        segments_per_packet=40, micro_batch_seconds=.020,
    )
    storage = P4StorageRuntime(cfg, queue.Queue(), queue.Queue(), emg_data_queue=data_q)
    session = {"session_id": "stress-2000hz-5min"}
    storage.handle_command(
        ControlCommand(ControlCommandType.START_SESSION, ProcessRole.P4_STORAGE, "start", session)
    )
    runtime.handle_command(
        ControlCommand(ControlCommandType.START_SESSION, ProcessRole.P2_EMG, "start", session)
    )
    assert storage.session_active and runtime.session_active
    assert status_q.get_nowait().event_type == StatusEventType.SESSION_STARTED

    # Hash the filter's output before IPC, independent of P4 and the RLE encoder.
    expected_status = hashlib.sha256()
    filter_batch = runtime.pipeline.process_segmented_batch

    def observe_filter_output(*args, **kwargs):
        signal, status = filter_batch(*args, **kwargs)
        expected_status.update(status)
        return signal, status

    monkeypatch.setattr(runtime.pipeline, "process_segmented_batch", observe_filter_output)
    rss = []
    for i in range(15_000):
        if i == 7_500:
            # The FIR retains lookahead at the midpoint. Audit the first output
            # row with the new settings, in the standardized stream's numbering.
            next_row = runtime.pipeline.total_samples_processed
            assert 0 < next_row < 75_000
            t0 = time.monotonic()
            runtime.handle_command(ControlCommand(
                ControlCommandType.UPDATE_CONFIG, ProcessRole.P2_EMG, "hot-reload-mid",
                {"pipeline_config": {
                    "lowcut_hz": 25.0, "highcut_hz": 190.0,
                    "rectify_mode": "full_wave", "update_strategy": "preserve_zi",
                }},
            ))
            assert time.monotonic() - t0 < .2
            assert status_q.get_nowait().event_type == StatusEventType.CONFIG_UPDATED
            assert runtime.pipeline.epoch_id == 1
            assert runtime.pipeline.latest_epoch.sample_seq_at_change == next_row

        runtime.acquire_and_process_once(read_timeout_s=0)
        if (i + 1) % 100 == 0:
            storage.drain_all_queues()
        if (i + 1) % 1_000 == 0:
            rss.append(_current_rss_mib())

    assert max(rss) - rss[0] < 35, f"5-minute RSS samples (MiB): {rss}"
    assert runtime.sample_accounting.enqueued + runtime._reorder.pending_samples == 600_000
    assert 0 < runtime.standardized_accounting.enqueued < 150_000
    runtime.handle_command(ControlCommand(
        ControlCommandType.STOP_SESSION, ProcessRole.P2_EMG, "stop", session,
    ))
    stopped = status_q.get_nowait()
    assert stopped.event_type == StatusEventType.SESSION_STOPPED
    assert stopped.payload["is_connected"] and not stopped.payload["is_streaming"]
    assert stopped.payload["sample_accounting"]["enqueued"] == 600_000
    assert stopped.payload["standardized_rows"] == 150_000
    for account in (runtime.data_accounting, runtime.sample_accounting,
                    runtime.standardized_accounting):
        assert account.drop_overflow == 0 and account.is_conserved()
    storage.handle_command(ControlCommand(
        ControlCommandType.STOP_SESSION, ProcessRole.P4_STORAGE, "stop",
        {**session, "emg_samples_enqueued": stopped.payload["sample_accounting"]["enqueued"],
         "standardized_rows": stopped.payload["standardized_rows"],
         "resampling_quality": stopped.payload["resampling_quality"],
         "reorder_quality": stopped.payload["reorder_quality"],
         "filter_epochs": stopped.payload["filter_epochs"]},
    ))
    summary = storage.last_finalize_summary
    assert summary is not None
    assert (summary.emg_raw_rows, summary.emg_rows) == (600_000, 150_000)
    with ZipFile(summary.zip_path) as bundle:
        quality = json.loads(bundle.read("quality.json"))
        assert quality["filter_epochs"] == stopped.payload["filter_epochs"]
        audit = quality["resampling_quality"]
        assert audit["raw_samples_received"] == 600_000
        assert audit["standardized_samples_written"] == 150_000
        assert audit["sample_status_counts"] == stopped.payload["resampling_quality"][
            "sample_status_counts"
        ]
        assert audit["delay_calibration_ms"]["resampler_lookahead_ms"] == 24.0
        assert audit["delay_calibration_ms"]["resampler_residual_delay_ms"] == 0.0
        with bundle.open("emg_status.rle.csv") as stream:
            status = decode_rle_status(io.TextIOWrapper(stream), summary.emg_rows)
        assert hashlib.sha256(status).digest() == expected_status.digest()
        with bundle.open("emg_quality_intervals.csv") as stream:
            intervals = list(csv.DictReader(io.TextIOWrapper(stream)))
        reloads = [r for r in intervals if r["interval_type"] == "filter_hot_reload"]
        assert len(reloads) == 1
        assert float(reloads[0]["start_s"]) == pytest.approx(1 + next_row / 500, abs=1e-6)
        with bundle.open("emg_timing.csv") as rows:
            assert sum(1 for _ in rows) - 1 == summary.emg_raw_rows
        for member, rate, expected in (
            ("emg_raw.csv", 2000, 600_000), ("emg.csv", 500, 150_000),
        ):
            with bundle.open(member) as rows:
                next(rows)  # CSV header
                count = 0
                for count, row in enumerate(rows, start=1):
                    timestamp, _, values = row.partition(b",")
                    assert float(timestamp) == (rate + count - 1) / rate
                    if member == "emg.csv" and count > next_row:
                        assert all(float(value) >= 0 for value in values.split(b","))
                assert count == expected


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

    # Start 2000Hz session in spawned P2 process
    start_cmd_id = supervisor.send_command(
        ProcessRole.P2_EMG,
        ControlCommandType.START_SESSION,
        {"session_id": "spawn-2000hz"},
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

    # Collect ~0.15s of real-time 2000Hz data before hot-reload
    t_collect1 = time.monotonic() + 0.15
    while time.monotonic() < t_collect1:
        supervisor.drain_emg_batches(retain=True)
        time.sleep(0.01)

    # Hot-update filter config in spawned P2 process and verify <200ms round-trip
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

    update_latency_ms = (time.monotonic() - t_update_sent) * 1000.0
    assert updated_ev is not None
    assert update_latency_ms < 200.0
    assert updated_ev.payload["filter_epoch_id"] == 1
    assert updated_ev.payload["latest_epoch"]["config_snapshot"]["rectify_mode"] == "full_wave"

    # Send an invalid filter config (above Nyquist) and verify ERROR event without stream crash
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

    # Collect another ~0.15s of real-time 2000Hz data
    t_collect2 = time.monotonic() + 0.15
    while time.monotonic() < t_collect2:
        supervisor.drain_emg_batches(retain=True)
        time.sleep(0.01)

    # Stop session and verify persistent link + 100% queue conservation
    stop_cmd_id = supervisor.send_command(
        ProcessRole.P2_EMG,
        ControlCommandType.STOP_SESSION,
    )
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

    # Drain any final in-flight batches flushed before SESSION_STOPPED
    time.sleep(0.02)
    supervisor.drain_emg_batches(max_items=5000, retain=True)

    assert stopped_ev is not None
    assert stopped_ev.payload["is_connected"] is True
    assert stopped_ev.payload["is_streaming"] is False

    p2_data_acc = stopped_ev.payload["data_accounting"]
    p2_sample_acc = stopped_ev.payload["sample_accounting"]
    assert p2_data_acc["drop_overflow"] == 0
    assert p2_data_acc["produced"] == p2_data_acc["enqueued"]
    assert p2_sample_acc["drop_overflow"] == 0
    assert p2_sample_acc["produced"] == p2_sample_acc["enqueued"]
    assert p2_sample_acc["produced"] >= 400  # >=0.2s at 2000Hz

    assert supervisor.emg_data_accounting.consumed == p2_data_acc["enqueued"]
    assert supervisor.emg_sample_accounting.consumed == p2_sample_acc["enqueued"]

    assert (
        supervisor.emg_standardized_accounting.consumed == stopped_ev.payload["standardized_rows"]
    )

    # Raw diagnostics retain the original sequence, sign and full hardware rate.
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
