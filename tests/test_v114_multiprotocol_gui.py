"""Pure-V5 accepted protocol diagnostics, MTU tristate, and workbench/spawn/save/replay entry."""

from __future__ import annotations

import json
import multiprocessing as mp
import uuid
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QDesktopServices
from PySide6.QtTest import QSignalSpy

from emg_client.acceptance.evidence import inspect_bundle
from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEvent
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.emg.contracts import BleConstants
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.processes import supervisor as supervisor_module
from emg_client.processes.supervisor import ProcessSupervisor
from tests.test_v112_emg_live_preview import _qapp, _wait_qt
from tests.test_v113_reorder_gui import _telemetry
from tests.test_v114_multiprotocol_pipeline_integration import _protocol_worker


@pytest.fixture
def workbench(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = _qapp()
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path / "sessions")))
    window.ble_panel._downgrade_confirmer = lambda _: True
    window.show()
    app.processEvents()
    yield window
    window.close()
    _wait_qt(lambda: not window.isVisible(), timeout=20)
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    app.processEvents()


def telemetry(*, missing: int = 0, complete: bool = True, missing_slots: int = 0, **overrides):
    payload = _telemetry(**overrides)
    payload["reorder_quality"].update(
        wire_protocol=BleConstants.WIRE_PROTOCOL_V5,
        effective_tick_unit="us",
        confirmed_missing_slots=missing_slots,
        packet_seq_quality={
            "supported": True,
            "tracking_complete": complete,
            "confirmed_missing_packets": missing if complete else None,
            "duplicate_packets_count": 3,
            "recovered_out_of_order_packets": 2,
            "tracking_overflow_count": 0 if complete else 1,
        },
    )
    return payload


def test_v5_protocol_telemetry_never_edits_user_config_or_emits_settings(workbench):
    panel = workbench.ble_panel
    panel.sample_rate.spinbox.setValue(2000)
    original = asdict(panel.config)
    spies = [
        QSignalSpy(signal)
        for signal in (panel.changed, panel.sampling_changed, panel.reorder_window_changed)
    ]
    panel.update_quality(telemetry())
    panel.set_locked(True)
    panel.set_locked(False)
    assert "0x05" in panel.protocol_status.text()
    assert asdict(panel.config) == original
    assert all(spy.count() == 0 for spy in spies)
    assert panel.protocol_metrics["confirmed_missing_packets"].text() == "0"
    assert panel.protocol_metrics["confirmed_missing_slots"].text() == "0"


def test_loss_units_sparse_packets_incomplete_tracking_and_reset(workbench):
    panel = workbench.ble_panel
    panel.update_quality(
        telemetry(missing=2, missing_slots=12, quality_metrics={"tick_jump_count": 14})
    )
    assert panel.protocol_metrics["confirmed_missing_packets"].text() == "2"
    assert panel.protocol_metrics["confirmed_missing_packets"].property("tone") == "warning"
    assert panel.protocol_metrics["confirmed_missing_slots"].text() == "12"
    assert panel.protocol_metrics["confirmed_missing_slots"].property("tone") == "warning"
    assert panel.protocol_metrics["duplicate_packets_count"].text() == "3"
    assert panel.protocol_metrics["duplicate_packets_count"].property("tone") == "neutral"
    assert panel.protocol_metrics["recovered_out_of_order_packets"].text() == "2"
    assert panel.protocol_metrics["estimated_missing_samples"].text() == "14"
    panel.update_quality({"reorder_quality": {"pending_samples": 3}})
    assert panel.protocol_metrics["confirmed_missing_packets"].text() == "2"
    assert panel.protocol_metrics["estimated_missing_samples"].text() == "14"
    panel.update_quality(telemetry(complete=False))
    assert panel.protocol_metrics["confirmed_missing_packets"].text() == "跟踪不完整"
    assert panel.protocol_metrics["confirmed_missing_packets"].property("tone") == "warning"
    panel.update_quality({"reorder_quality": {"wire_protocol": None}})
    assert "待识别" in panel.protocol_status.text()


@pytest.mark.parametrize(
    "rate", [50, 200, 249, 999, 1949, 4000],
)
def test_ble_rejects_unsupported_numeric_edits_without_restarting(workbench, rate):
    panel = workbench.ble_panel
    panel.source.setCurrentIndex(panel.source.findData("ble"))
    before = asdict(panel.config)
    changes = QSignalSpy(panel.sampling_changed)
    for control in (panel.sample_rate.spinbox, panel.sample_rate.slider):
        control.setValue(rate)
        assert asdict(panel.config) == before
        assert panel.sample_rate.value() == panel.ble_rate.currentData() == 1000
        assert changes.count() == 0
        assert f"腕带不支持 {rate} Hz" in panel.protocol_rate_hint.label.text()
        assert panel.high_rate_hint.isHidden()


@pytest.mark.parametrize("mtu_delta", [-1, 0, 1, None])
def test_mtu_tristate_and_sparse_preservation(workbench, mtu_delta):
    panel = workbench.ble_panel
    panel.source.setCurrentIndex(panel.source.findData("ble"))
    required = BleConstants.FAD3_MIN_MTU
    mtu = None if mtu_delta is None else required + mtu_delta
    sufficient = None if mtu is None else mtu >= required
    payload = telemetry(
        source_kind="ble",
        is_connected=True,
        is_streaming=True,
        ble_link_diagnostics={
            "phase": "streaming",
            "negotiated_mtu": mtu,
            "required_att_mtu": required,
            "mtu_sufficient": sufficient,
        },
    )
    panel.update_status(payload)
    assert (not panel.mtu_hint.isHidden()) == (sufficient is False)
    assert f"需要 ≥ {required}" in panel.mtu_status.text()
    if sufficient is None:
        assert "未知" in panel.mtu_status.text() and "尚未确认" in panel.mtu_status.text()
    before = panel.mtu_status.text()
    panel.update_quality(telemetry(source_kind="ble"))
    assert panel.mtu_status.text() == before
    panel.update_status({"source_kind": "ble", "is_connected": False})
    assert "待识别" in panel.protocol_status.text()
    assert panel.mtu_hint.isHidden()
    panel.update_status({"source_kind": "ble", "is_connected": True})
    assert "未知" in panel.mtu_status.text()


@pytest.mark.parametrize("event", [Event.EMG_QUALITY, Event.HEARTBEAT])
@pytest.mark.parametrize("invalid", ["session", "source", "preview", "debounce", "request"])
def test_stale_protocol_mtu_and_disconnect_never_override_accepted_diagnostics(
    workbench, event, invalid
):
    controller = WorkbenchController(workbench, ProcessSupervisor(workbench.config), None)
    controller._emg_preview_active = True
    panel = workbench.ble_panel
    panel.update_status(telemetry(missing=2, is_connected=True, is_streaming=True))
    payload = telemetry(
        missing=99,
        is_connected=False,
        ble_link_diagnostics={
            "required_att_mtu": 55,
            "negotiated_mtu": 23,
            "mtu_sufficient": False,
        },
    )
    if invalid in ("session", "preview"):
        controller._state = "active"
        controller._session = {"session_id": "current"}
        if invalid == "session":
            payload.update(session_active=True, preview_active=False, session_id="old")
    elif invalid == "source":
        payload["source_kind"] = "ble"
    elif invalid == "debounce":
        controller._emg_sampling_timer.start()
    else:
        controller._emg_preview_request = "pending"
    try:
        controller.handle_status(StatusEvent(event, Role.P2_EMG, pid=123, payload=payload))
        assert "0x05" in panel.protocol_status.text()
        assert panel.protocol_metrics["confirmed_missing_packets"].text() == "2"
        assert panel.mtu_hint.isHidden()
    finally:
        controller._state = "idle"
        controller._emg_sampling_timer.stop()


@pytest.mark.parametrize("identity", ["current", "old-session", "unmatched-request"])
def test_stop_flush_protocol_and_packet_loss_require_matching_proof(workbench, identity):
    controller = WorkbenchController(workbench, ProcessSupervisor(workbench.config), None)
    controller._state = "stopping"
    controller._session = {"session_id": "current", "require_stop_proof": True}
    controller._pending["stop"] = Command.STOP_SESSION
    panel = workbench.ble_panel
    panel.update_quality(telemetry())
    payload = telemetry(
        missing=5,
        preview_active=True,
        session_active=False,
        session_id="old" if identity == "old-session" else "current",
    )
    try:
        controller.handle_status(
            StatusEvent(
                Event.SESSION_STOPPED,
                Role.P2_EMG,
                pid=123,
                payload=payload,
                correlation_id="unknown" if identity == "unmatched-request" else "stop",
            )
        )
        assert panel.protocol_metrics["confirmed_missing_packets"].text() == (
            "5" if identity == "current" else "0"
        )
    finally:
        controller._state = "idle"


def test_four_process_preview_capture_save_inspect_and_replay_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(supervisor_module, "worker_entrypoint", _protocol_worker)
    app = _qapp()
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.emg.sample_rate_hz = 1000
    cfg.emg.tick_unit = "us"
    cfg.vision.width, cfg.vision.height, cfg.vision.target_fps = 64, 48, 30
    cfg.vision.shm_preview_name = f"emg_s027_{uuid.uuid4().hex}"
    main = EmgMainWindow(cfg)
    supervisor = ProcessSupervisor(AppConfig.from_dict(cfg.to_dict()))
    controller = WorkbenchController(main, supervisor, tmp_path / "settings.json")
    observed = []
    controller.status_received.connect(observed.append)
    main.show()
    controller.start()
    try:
        _wait_qt(
            lambda: main.waveform_monitor.sample_count >= 100
            and "0x05" in main.ble_panel.protocol_status.text()
        )
        assert main.ble_panel.summary.text() in ("预览就绪", "预览中")
        assert not list((tmp_path / "sessions").glob("*.zip"))
        _wait_qt(main.task_panel.start_button.isEnabled)
        main.task_panel.start_button.click()
        _wait_qt(lambda: controller._state == "active")
        sid = controller._session["session_id"]
        assert not main.ble_panel.sample_rate.isEnabled()
        _wait_qt(
            lambda: any(
                e.source_role == Role.P2_EMG
                and e.payload.get("session_id") == sid
                and e.payload.get("reorder_quality", {}).get("emitted_samples", 0) > 400
                for e in observed
            )
        )
        assert "0x05" in main.ble_panel.protocol_status.text()
        main.task_panel.stop_button.click()
        _wait_qt(lambda: controller._state == "idle", timeout=25)
        stops = {
            e.source_role: e.payload
            for e in observed
            if e.event_type == Event.SESSION_STOPPED and e.payload.get("session_id") == sid
        }
        path = Path(stops[Role.P4_STORAGE]["bundle_summary"]["zip_path"])
        report = inspect_bundle(path, expected_emg=cfg.emg)
        assert all(report["checks"].values()), report["check_errors"]
        assert report["quality"]["wire_protocol"] == BleConstants.WIRE_PROTOCOL_V5
        assert report["quality"]["reorder_quality"] == stops[Role.P2_EMG]["reorder_quality"]
        _wait_qt(lambda: main.ble_panel.summary.text() in ("预览就绪", "预览中"))
        panel = main.session_panel
        _wait_qt(lambda: panel.table_model.rowCount() == 1)
        panel.table.selectRow(0)
        _wait_qt(lambda: panel.inspector.session_id == sid)
        assert "1000 Hz" in panel.inspector.summary_source_label.text()
        panel._cloud_state[sid] = {"mirror": {"experiment_id": "27"}}
        opened = Mock(return_value=True)
        monkeypatch.setattr(QDesktopServices, "openUrl", opened)
        panel.open_replay()
        opened.assert_called_once()
        assert opened.call_args.args[0].toString() == main.cloud_upload_manager.replay_url("27")
    finally:
        main.close()
        _wait_qt(lambda: not main.isVisible(), timeout=25)
        main.deleteLater()
        QCoreApplication.sendPostedEvents(main, QEvent.Type.DeferredDelete)
        app.processEvents()
    assert mp.active_children() == []


def test_historical_zip_without_protocol_fields_displays_in_inspector(workbench, tmp_path):
    from emg_client.storage.sqlite_repo import SessionLedger
    from tests.test_v113_reorder_pipeline_integration import send
    from tests.test_v114_multiprotocol_pipeline_integration import ble_runtime, save, wire

    with ble_runtime(tmp_path) as (runtime, source, radio, clock, _, cfg):
        send(runtime, Command.START_SESSION)
        sid = source.active_stream_id
        for i in range(30):
            radio.push_fad3_packet(wire(1_000_000 + i * 6000, i, stream_id=sid))
            clock.sleep(0.006)
        runtime.acquire_and_process_once(0)
        final = send(runtime, Command.STOP_SESSION).payload
        path, _ = save(runtime, final, tmp_path / "new", cfg)
    legacy = tmp_path / "legacy.zip"
    with ZipFile(path) as source_zip, ZipFile(legacy, "w") as dest:
        for name in source_zip.namelist():
            data = source_zip.read(name)
            if name in ("manifest.json", "quality.json"):
                value = json.loads(data)
                for key in (
                    "wire_protocol",
                    "effective_tick_unit",
                    "packet_seq_quality",
                    "reorder_quality",
                    "reorder_mode",
                    "reorder_window_seconds",
                ):
                    value.pop(key, None)
                data = json.dumps(value).encode()
            dest.writestr(name, data)
    inspected = inspect_bundle(legacy, expected_emg=cfg)
    assert all(inspected["checks"].values()), inspected["check_errors"]
    record = SessionLedger(tmp_path).register_bundle(legacy)
    panel = workbench.session_panel
    panel.inspector.show_record(record)
    assert panel.inspector.session_id == record.session_id
    assert "500 Hz" in panel.inspector.summary_source_label.text()
    assert panel.inspector.summary_mode_label.text() == "连续采集"


def test_rejected_disconnect_preserves_ble_mtu_warning_then_current_disconnect_clears(workbench):
    panel = workbench.ble_panel
    panel.source.setCurrentIndex(panel.source.findData("ble"))
    payload = telemetry(
        source_kind="ble",
        is_connected=True,
        is_streaming=True,
        ble_link_diagnostics={
            "required_att_mtu": 55,
            "negotiated_mtu": 23,
            "mtu_sufficient": False,
        },
    )
    panel.update_status(payload)
    controller = WorkbenchController(workbench, ProcessSupervisor(workbench.config), None)
    controller._emg_preview_active = True
    controller._emg_preview_request = "pending"
    before = panel.mtu_status.text()
    stale = telemetry(source_kind="ble", is_connected=False)
    controller.handle_status(StatusEvent(Event.HEARTBEAT, Role.P2_EMG, 123, payload=stale))
    assert panel.mtu_status.text() == before
    assert not panel.mtu_hint.isHidden()
    controller._emg_preview_request = None
    controller.handle_status(
        StatusEvent(
            Event.HEARTBEAT,
            Role.P2_EMG,
            123,
            payload={"source_kind": "ble", "is_connected": False, "preview_active": False},
        )
    )
    assert panel.mtu_hint.isHidden()
    assert "待识别" in panel.protocol_status.text()
    panel.update_status(payload)
    panel.source.setCurrentIndex(panel.source.findData("mock"))
    assert "待识别" in panel.protocol_status.text()
    assert panel.mtu_hint.isHidden()
    assert all(metric.text() in ("待识别", "—") for metric in panel.protocol_metrics.values())
