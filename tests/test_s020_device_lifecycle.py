"""S020 UI/device lifecycle contracts, using injected BLE and synthetic cameras only."""

from __future__ import annotations

import queue
import time
import uuid
from dataclasses import asdict

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.processes.p3_vision import P3VisionRuntime


def command(kind, payload=None, role=Role.P3_VISION):
    return ControlCommand(kind, role, "test", payload or {})


def test_camera_preload_and_idle_preview_never_write_session_data(tmp_path):
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.vision.width, cfg.vision.height = 64, 48
    cfg.vision.record_raw_video = True
    runtime = P3VisionRuntime(
        cfg,
        queue.Queue(),
        queue.Queue(),
        vision_data_queue=queue.Queue(),
        enable_shm_preview=False,
        realtime_synthetic_pacing=False,
        async_inference=False,
    )
    try:
        runtime.handle_command(
            command(Command.PREPARE_CAMERA, {"vision_config": asdict(cfg.vision)})
        )
        assert runtime.source.is_open and runtime.source.is_streaming
        for _ in range(5):
            assert runtime.capture_and_dispatch_once() is not None
        assert runtime.data_accounting.produced == 0
        assert runtime.captured_frames == 0
        assert runtime._video_recorder is None
        assert not list(tmp_path.rglob("*.avi"))
        runtime.handle_command(command(Command.START_SESSION, {"session_id": "one"}))
        assert runtime.session_active
        runtime.handle_command(command(Command.PREPARE_CAMERA, {
            "vision_config": asdict(cfg.vision),
        }))
        assert runtime.session_active and runtime.source.is_streaming
        runtime.capture_and_dispatch_once()
        runtime.handle_command(
            command(Command.STOP_SESSION, {"offline_full_frame_backfill": False})
        )
        count = runtime.data_accounting.produced
        assert not runtime.session_active and runtime.source.is_streaming
        for _ in range(5):
            runtime.capture_and_dispatch_once()
        assert runtime.data_accounting.produced == count
        assert runtime.source.open_count == 1
    finally:
        runtime.close_resources()
    assert not runtime.source.is_open


def test_native_scan_cancellation_stops_scanner_and_keeps_native_device(monkeypatch):
    import threading

    from emg_client.emg.ble_source import BleakGattTransport
    from emg_client.emg.contracts import BleConstants
    from tests.test_s015_scan_diagnostics import advertisement, device, install_scanner

    raw = device()
    scanner = install_scanner(
        monkeypatch,
        [
            (
                raw,
                advertisement(
                    uuids=(BleConstants.SERVICE_UUID_PRIMARY,),
                ),
            )
        ],
    )
    stop = threading.Event()
    transport = BleakGattTransport()
    try:
        start = time.monotonic()
        result = transport.scan_devices(
            20,
            stop_event=stop,
            on_event=lambda name, row: stop.set() if name == "scan_advertisement" else None,
        )
        assert time.monotonic() - start < 1
        assert scanner.instance.stopped == 1
        assert result[0].raw_device is raw
    finally:
        transport.close()


def test_p2_scan_progress_cancel_connection_keeps_native_handle_and_idle_heartbeat():
    import threading

    from emg_client.emg.ble_source import BleDiscoveredDevice, SimulatedBleGattTransport
    from emg_client.emg.contracts import BleConstants
    from emg_client.processes.p2_emg import P2EmgRuntime

    raw = object()
    target = "AA:BB:CC:DD:EE:01"

    class Transport(SimulatedBleGattTransport):
        def scan_devices(self, timeout_s, *, on_event=None, stop_event=None, **kwargs):
            found = BleDiscoveredDevice(
                target, "late-name", -61, (BleConstants.SERVICE_UUID_PRIMARY,), raw_device=raw
            )
            on_event("scan_ready", {})
            on_event("scan_advertisement", found.scan_record())
            self.waiting.set()
            assert stop_event.wait(2)
            self.scan_stopped = True
            return [found]

        def connect(self, device_id, **kwargs):
            assert self.scan_stopped
            assert kwargs["raw_device"] is raw
            return super().connect(device_id, **kwargs)

    transport = Transport()
    transport.waiting = threading.Event()
    transport.scan_stopped = False
    cfg = AppConfig()
    cfg.emg.source_kind = "ble"
    cfg.emg.target_device_id = target
    statuses = queue.Queue()
    runtime = P2EmgRuntime(cfg, queue.Queue(), statuses, ble_transport=transport)
    try:
        request = command(Command.DISCOVER_DEVICES, {"emg_config": asdict(cfg.emg)}, Role.P2_EMG)
        runtime.handle_command(request)
        assert transport.waiting.wait(1)
        runtime.poll_device_scan()
        progress = []
        while not statuses.empty():
            progress.append(statuses.get_nowait())
        assert progress[0].event_type == Event.SCAN_PROGRESS
        assert any(e.payload["devices"] for e in progress), "first device must appear during scan"
        runtime.handle_command(command(Command.PING, role=Role.P2_EMG))
        assert statuses.get_nowait().event_type == Event.PONG  # worker responds during scan
        runtime.handle_command(command(Command.CANCEL_DISCOVERY, role=Role.P2_EMG))
        runtime._scan_thread.join(1)
        runtime.poll_device_scan()
        result = statuses.get_nowait()
        assert result.event_type == Event.DEVICES_DISCOVERED
        assert result.payload["cancelled"] and result.payload["devices"][0]["rssi"] == -61
        runtime.handle_command(
            command(
                Command.CONFIGURE_DEVICE,
                {
                    "connect": True,
                    "emg_config": asdict(cfg.emg),
                },
                Role.P2_EMG,
            )
        )
        assert runtime.source.is_connected and not runtime.source.is_streaming
        assert runtime.source.link_diagnostics.phase1_ready
        # Idle maintenance must keep phase1 connected without ever starting acquisition.
        runtime.maintain_idle_connection()
        assert runtime.source.is_connected and not runtime.source.is_streaming
        assert runtime.source.link_diagnostics.start_stream_sent_count == 0
        runtime.handle_command(command(Command.CONFIGURE_DEVICE, {"connect": False}, Role.P2_EMG))
        calls = transport.connect_call_count
        runtime.maintain_idle_connection()
        assert not runtime.source.is_connected and transport.connect_call_count == calls
    finally:
        runtime.handle_command(command(Command.SHUTDOWN, role=Role.P2_EMG))


def test_camera_preload_failure_is_retriable_without_a_collection(tmp_path, monkeypatch):
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.vision.width, cfg.vision.height = 32, 24
    statuses = queue.Queue()
    runtime = P3VisionRuntime(cfg, queue.Queue(), statuses, enable_shm_preview=False)
    original = runtime.source.read_frame
    try:
        monkeypatch.setattr(runtime.source, "read_frame", lambda: None)
        runtime.handle_command(
            command(Command.PREPARE_CAMERA, {"vision_config": asdict(cfg.vision)})
        )
        assert statuses.get_nowait().event_type == Event.ERROR
        assert not runtime._preview_enabled and not runtime.source.is_open
        monkeypatch.setattr(runtime.source, "read_frame", original)
        runtime.handle_command(
            command(Command.PREPARE_CAMERA, {"vision_config": asdict(cfg.vision)})
        )
        assert statuses.get_nowait().event_type == Event.CAMERA_PREPARED
        assert not runtime.session_active and runtime.data_accounting.produced == 0
    finally:
        runtime.close_resources()


def test_camera_resize_replaces_segment_while_previous_reader_is_open(tmp_path):
    from emg_client.vision.shm_preview import SharedMemoryPreviewReader

    config = AppConfig(data_root_dir=str(tmp_path))
    config.vision.width, config.vision.height = 64, 48
    config.vision.shm_preview_name = "resize_" + uuid.uuid4().hex
    statuses = queue.Queue()
    runtime = P3VisionRuntime(config, queue.Queue(), statuses, async_inference=False)
    reader = None
    try:
        runtime.handle_command(command(Command.PREPARE_CAMERA, {
            "vision_config": asdict(config.vision),
        }))
        prepared = statuses.get_nowait()
        assert prepared.event_type == Event.CAMERA_PREPARED
        previous_name = prepared.payload["shm_preview_name"]
        reader = SharedMemoryPreviewReader(name=previous_name)
        assert reader.read_latest()[0].width == 64
        changed = asdict(config.vision)
        changed.update(width=640, height=480)
        runtime.handle_command(command(Command.PREPARE_CAMERA, {"vision_config": changed}))
        prepared = statuses.get_nowait()
        assert prepared.event_type == Event.CAMERA_PREPARED
        assert prepared.payload["shm_preview_name"] != previous_name
        with SharedMemoryPreviewReader(name=prepared.payload["shm_preview_name"]) as current:
            header, pixels = current.read_latest()
            assert (header.width, header.height) == (640, 480)
            assert pixels.shape == (480, 640, 3)
        assert reader.read_header().width == 64
    finally:
        if reader is not None:
            reader.close()
        runtime.close_resources()


def test_workbench_previews_before_ble_connection_and_after_stop(tmp_path):
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController
    from emg_client.processes.supervisor import ProcessSupervisor
    from tests.test_s009_workbench_integration import _wait

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.vision.width, cfg.vision.height, cfg.vision.target_fps = 64, 48, 30
    window = EmgMainWindow(cfg)
    supervisor = ProcessSupervisor(AppConfig.from_dict(cfg.to_dict()))
    controller = WorkbenchController(window, supervisor, tmp_path / "settings.json")
    events = []
    controller.status_received.connect(events.append)
    window.show()
    controller.start()
    try:
        _wait(lambda: controller._camera_ready and window.camera_monitor._header is not None)
        initial = window.camera_monitor._header.seq_num
        _wait(lambda: window.camera_monitor._header.seq_num > initial + 3)
        assert controller._state == "idle"
        assert not list((tmp_path / "sessions").glob("*.zip"))
        assert not any(e.event_type == Event.SESSION_STARTED for e in events)
        # Selecting BLE must not start scans/radio or remove the already running preview.
        panel = window.ble_panel
        panel.source.setCurrentIndex(panel.source.findData("ble"))
        assert not window.task_panel.start_button.isEnabled()
        assert panel.device_row.refresh.isEnabled()
        seq = window.camera_monitor._header.seq_num
        _wait(lambda: window.camera_monitor._header.seq_num > seq)
        panel.source.setCurrentIndex(panel.source.findData("mock"))
        _wait(window.task_panel.start_button.isEnabled)
        window.task_panel.start_button.click()
        _wait(window.task_panel.stop_button.isEnabled)
        _wait(
            lambda: any(
                e.event_type == Event.HEARTBEAT
                and e.source_role == Role.P3_VISION
                and e.payload.get("session_active")
                for e in events
            )
        )
        window.task_panel.stop_button.click()
        _wait(window.task_panel.start_button.isEnabled)
        _wait(lambda: window.camera_monitor._header is not None)
        seq = window.camera_monitor._header.seq_num
        _wait(lambda: window.camera_monitor._header.seq_num > seq + 3)
        prepared = [e for e in events if e.event_type == Event.CAMERA_PREPARED]
        assert prepared
        stopped = [e for e in events if e.source_role == Role.P3_VISION
                   and e.event_type == Event.SESSION_STOPPED]
        assert stopped[-1].payload["preview_enabled"] is True
        assert stopped[-1].payload["session_success"] is True
        assert prepared[-1].payload["negotiated_profile"]["open_count"] == 1
        # Changing capture dimensions re-preloads in idle and updates the shared memory shape.
        box = window.camera_panel.resolution
        box.setCurrentIndex(next(i for i in range(box.count()) if box.itemData(i) == (640, 480)))
        assert not window.task_panel.start_button.isEnabled()
        _wait(lambda: window.camera_monitor._header is not None
              and window.camera_monitor._header.width == 640)
        _wait(window.task_panel.start_button.isEnabled)
        assert controller._state == "idle"
    finally:
        window.close()
        _wait(lambda: not window.isVisible(), timeout=20)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_gui_scan_result_can_connect_before_timeout_and_cancel_idle_recovery(tmp_path):
    from types import SimpleNamespace

    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.contracts.ipc import StatusEvent
    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.source_kind = "ble"
    sent = []

    def send(role, kind, payload=None, **kwargs):
        sent.append((role, kind, payload))
        return str(len(sent))

    supervisor = SimpleNamespace(enable_gui_streams=False, send_command=send)
    window = EmgMainWindow(cfg)
    controller = WorkbenchController(window, supervisor, None, prepare_camera_on_start=False)
    controller._ready = True
    controller._refresh_controls()
    target = "AA:BB:CC:DD:EE:01"
    try:
        panel = window.ble_panel
        panel.device_row.refresh.click()
        request = controller._ble_scan_request
        assert request and panel.device_row.refresh.text() == "停止扫描"
        assert not window.task_panel.start_button.isEnabled()
        devices = [{"name": "腕带", "device_id": target, "rssi": -55}]
        controller.handle_status(
            StatusEvent(
                Event.SCAN_PROGRESS,
                Role.P2_EMG,
                1,
                correlation_id=request,
                payload={"devices": devices, "message": "扫描已就绪"},
            )
        )
        assert controller._pending[request] == Command.DISCOVER_DEVICES
        panel.device_row.device.setCurrentIndex(panel.device_row.device.findData(target))
        assert "-55 dBm" in panel.device_row.device.currentText()
        assert target in panel.device_details.text()
        panel.set_devices([{**devices[0], "rssi": -60}])
        assert panel.device_row.device.currentData() == target
        assert "-60 dBm" in panel.device_details.text()
        panel.connect_button.click()
        assert sent[-1][1] == Command.CANCEL_DISCOVERY
        assert not any(item[1] == Command.CONFIGURE_DEVICE for item in sent)
        controller.handle_status(
            StatusEvent(
                Event.DEVICES_DISCOVERED,
                Role.P2_EMG,
                1,
                correlation_id=request,
                payload={"devices": devices, "cancelled": True},
            )
        )
        assert sent[-1][1] == Command.CONFIGURE_DEVICE
        controller.handle_status(
            StatusEvent(
                Event.DEVICE_CONFIGURED,
                Role.P2_EMG,
                1,
                correlation_id=str(len(sent)),
                payload={
                    "source_kind": "ble",
                    "is_connected": True,
                    "connection_requested": True,
                    "ble_link_diagnostics": {"phase1_ready": True, "phase": "connected_phase1"},
                },
            )
        )
        assert not panel.connection_ready and not window.task_panel.start_button.isEnabled()
        assert panel.summary.text() == "已连接"
        assert "尚未设置采样率" in panel.link_summary.text()
        assert "尚未设置采样率" in window.task_panel.readiness_label.text()
        assert "已连接" in window.emg_badge.text()
        assert panel.connect_button.isEnabled() and panel.connect_button.text() == "断开"
        controller.start_session({"collection_mode": "emg_only"})
        assert not any(item[1] == Command.START_SESSION for item in sent)
        controller.handle_status(
            StatusEvent(
                Event.HEARTBEAT,
                Role.P2_EMG,
                1,
                payload={
                    "source_kind": "ble",
                    "is_connected": False,
                    "connection_requested": True,
                    "ble_link_diagnostics": {
                        "phase1_ready": False,
                        "phase": "reconnecting",
                        "cmd4_heartbeat_sent_count": 2,
                        "heartbeat_ack_count": 2,
                    },
                },
            )
        )
        assert panel.connect_button.text() == "取消重连"
        assert not window.task_panel.start_button.isEnabled()
        panel.connect_button.click()
        assert sent[-1][2]["connect"] is False
    finally:
        controller._ready = False
        window.close()
        controller._background.shutdown(wait=True)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_p2_poll_during_background_scan_start(tmp_path, monkeypatch):
    import threading

    from emg_client.emg.ble_source import SimulatedBleGattTransport
    from emg_client.processes.p2_emg import P2EmgRuntime

    scan_starting = threading.Event()
    allow_scan_start = threading.Event()
    start_thread = threading.Thread.start

    def delay_scan_start(thread):
        if thread.name == "ble-device-scan":
            scan_starting.set()
            assert allow_scan_start.wait(3)
        return start_thread(thread)

    monkeypatch.setattr(threading.Thread, "start", delay_scan_start)
    config = AppConfig(data_root_dir=str(tmp_path))
    config.emg.source_kind = "ble"
    statuses = queue.Queue()
    runtime = P2EmgRuntime(config, queue.Queue(), statuses,
                           ble_transport=SimulatedBleGattTransport())
    runtime._background_mode = True
    request = command(Command.DISCOVER_DEVICES, {"emg_config": asdict(config.emg)}, Role.P2_EMG)
    runtime.handle_command(request)
    runtime._poll_lifecycle()
    try:
        assert scan_starting.wait(3)
        runtime.poll_device_scan()
        runtime.handle_command(command(Command.CANCEL_DISCOVERY, role=Role.P2_EMG))
        assert runtime._scan_stop.is_set()
    finally:
        allow_scan_start.set()
        runtime._lifecycle_thread.join(3)
        if runtime._scan_thread is not None:
            runtime._scan_stop.set()
            runtime._scan_thread.join(3)

    runtime.poll_device_scan()
    events = list(statuses.queue)
    assert len(events) >= 2
    assert all(event.event_type == Event.SCAN_PROGRESS for event in events[:-1])
    assert all(event.correlation_id == request.command_id for event in events)
    assert events[-1].event_type == Event.DEVICES_DISCOVERED
    assert events[-1].payload["cancelled"]
    assert runtime._scan_thread is None


def test_scan_failure_and_shutdown_clear_inflight_work():
    import threading

    from emg_client.emg.ble_source import SimulatedBleGattTransport
    from emg_client.processes.p2_emg import P2EmgRuntime

    class Transport(SimulatedBleGattTransport):
        fail = True

        def scan_devices(self, timeout_s, *, stop_event, **kwargs):
            if self.fail:
                raise RuntimeError("adapter unavailable")
            self.ready.set()
            assert stop_event.wait(2)
            self.cleaned = True
            return []

    transport = Transport()
    transport.ready = threading.Event()
    transport.cleaned = False
    cfg = AppConfig()
    statuses = queue.Queue()
    runtime = P2EmgRuntime(cfg, queue.Queue(), statuses, ble_transport=transport)
    runtime.handle_command(command(Command.DISCOVER_DEVICES, role=Role.P2_EMG))
    runtime._scan_thread.join(1)
    runtime.poll_device_scan()
    assert statuses.get_nowait().event_type == Event.ERROR
    assert runtime._scan_thread is None
    transport.fail = False
    runtime.handle_command(command(Command.DISCOVER_DEVICES, role=Role.P2_EMG))
    assert transport.ready.wait(1)
    runtime.handle_command(command(Command.SHUTDOWN, role=Role.P2_EMG))
    assert transport.cleaned and not runtime._scan_thread.is_alive()
