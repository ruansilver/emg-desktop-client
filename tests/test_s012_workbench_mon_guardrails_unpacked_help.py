"""S012 offscreen GUI suite: 3-mode workbench, MON-01..15, guardrails, unpacked, hover help."""

from __future__ import annotations

import json
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from emg_client.cloud.auth_client import AuthClient
from emg_client.cloud.upload_worker import CloudUploadManager
from emg_client.config.models import AppConfig, EmgConfig, EmgResamplerConfig
from emg_client.contracts.ipc import (
    ControlCommandType as Command,
)
from emg_client.contracts.ipc import (
    ProcessRole as Role,
)
from emg_client.contracts.ipc import (
    SharedMemoryPreviewHeader,
    StatusEvent,
)
from emg_client.contracts.ipc import (
    StatusEventType as Event,
)
from emg_client.emg.quality_status import (
    BIT_FILTER_WARMUP,
    STATUS_NATIVE,
    ResamplingQualityAccumulator,
)
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.components.emg_quality import classify_arrival_alert
from emg_client.gui.components.hover_help import DEFAULT_HOVER_DELAY_MS
from emg_client.gui.controller import WorkbenchController
from emg_client.gui.panels.devices import analog_fh_for_rate, plan_hardware_rate_downgrade
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.storage.sqlite_repo import SessionLedger
from emg_client.vision.gesture_state_machine import DiscretePhase


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_qt(ms: int = 30) -> None:
    app = _qapp()
    done = False

    def _stop() -> None:
        nonlocal done
        done = True

    QTimer.singleShot(ms, _stop)
    while not done:
        app.processEvents()


@dataclass
class _FakeSupervisor:
    enable_gui_streams: bool = True
    preview_ready_event: Any = None
    workers: dict[Role, Any] = field(default_factory=dict)
    sent: list[tuple[Role, Command, dict[str, Any] | None, str]] = field(default_factory=list)
    events: list[StatusEvent] = field(default_factory=list)
    _counter: int = 0

    def start_all(self) -> None:
        return None

    def shutdown_all(self) -> dict[Role, int]:
        return {}

    def send_command(
        self,
        role: Role,
        command: Command,
        payload: dict[str, Any] | None = None,
        *,
        timeout_sec: float = 0.0,
    ) -> str:
        del timeout_sec
        self._counter += 1
        cid = f"cmd-{self._counter}"
        self.sent.append((role, command, payload, cid))
        return cid

    def drain_status_events(
        self, *, max_items: int = 64, retain: bool = False
    ) -> list[StatusEvent]:
        del retain
        out = self.events[:max_items]
        del self.events[:max_items]
        return out

    def drain_emg_gui_batches(self) -> list[Any]:
        return []

    def drain_vision_gui_updates(self) -> list[Any]:
        return []


def _make_window(tmp_path: Path, **kwargs: Any) -> EmgMainWindow:
    _qapp()
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"), **kwargs)
    win = EmgMainWindow(cfg)
    win._credential_restore_active = False
    return win


def _close_window(win: EmgMainWindow) -> None:
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(win, QEvent.Type.DeferredDelete)
    _qapp().processEvents()


def _make_bundle_zip(
    root: Path,
    session_id: str,
    *,
    mode: str = "continuous",
    emg_source: str = "ble",
    vision_source: str = "opencv",
    is_simulated: bool = False,
    tail_integrity: str = "verified",
    duration_sec: float = 120.0,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / f"{session_id}.zip"
    manifest = {
        "schema": "emg-session-bundle",
        "schema_version": "1.2",
        "file_format": "emg_session_bundle_v1",
        "session_id": session_id,
        "mode": mode,
        "task": "test",
        "hand_side": "right",
        "sample_rate_hz": 1000,
        "rate_hint_fps": 30.0,
        "emg_source_kind": emg_source,
        "vision_source_kind": "disabled" if mode == "emg_only" else vision_source,
        "is_simulated_session": is_simulated,
        "tail_integrity": tail_integrity,
        "recording_duration_sec": duration_sec,
        "files": [],
    }
    quality = {
        "schema_version": "1.2",
        "source_kind": emg_source,
        "emg_source_kind": emg_source,
        "vision_source_kind": "disabled" if mode == "emg_only" else vision_source,
        "is_simulated_session": is_simulated,
        "tail_integrity": tail_integrity,
        "recording_duration_sec": duration_sec,
        "quality_state": "TRACKED",
    }
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("quality.json", json.dumps(quality))
    return zip_path


# ---------------------------------------------------------------------------
# 1. Three modes, emg_only without camera, auto-resume checkbox, disconnect banner,
#    removal of /05:00 & 300 s hard stop, dynamic discrete max_schedulable_actions
# ---------------------------------------------------------------------------


def test_three_modes_emg_only_layout_auto_resume_and_no_camera_start(tmp_path: Path) -> None:
    win = _make_window(tmp_path)
    sup = _FakeSupervisor()
    now = [100.0]
    ctrl = WorkbenchController(
        win, sup, None,
        prepare_camera_on_start=True,
        prepare_emg_on_start=False,
        clock_fn=lambda: now[0],
    )
    ctrl._ready = True
    ctrl._camera_ready = False  # No camera available!
    ctrl._refresh_controls(force_display=True)

    # Continuous mode requires camera -> start disabled; auto-resume hidden & unchecked.
    assert win.task_panel.mode.count() == 3
    assert not win.task_panel.emg_only_auto_resume.isVisibleTo(win)
    assert not win.task_panel.emg_only_auto_resume.isChecked()
    assert not win.task_panel.start_button.isEnabled()
    assert not win.camera_pane.isHidden()

    # Switch to emg_only -> hides camera pane & vision badge, shows auto-resume (default off),
    # and enables Start even with _camera_ready == False!
    idx_emg = win.task_panel.mode.findData("emg_only")
    assert idx_emg >= 0
    win.task_panel.mode.setCurrentIndex(idx_emg)
    _qapp().processEvents()

    assert win.config.collection_mode == "emg_only"
    assert win.camera_pane.isHidden()
    assert win.vision_badge.isHidden()
    assert not win.camera_display_visible
    assert not win.task_panel.emg_only_auto_resume.isHidden()
    assert not win.task_panel.emg_only_auto_resume.isChecked()
    assert win.task_panel.start_button.isEnabled()

    # Check auto-resume, then switch back to continuous -> hidden and forced False (DEC-026).
    win.task_panel.emg_only_auto_resume.setChecked(True)
    assert win.config.emg_only_auto_resume_on_disconnect is True
    win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("continuous"))
    _qapp().processEvents()
    assert not win.task_panel.emg_only_auto_resume.isChecked()
    assert win.config.emg_only_auto_resume_on_disconnect is False
    assert not win.camera_pane.isHidden()

    # Switch back to emg_only, check auto-resume, and start session without camera.
    win.task_panel.mode.setCurrentIndex(idx_emg)
    win.task_panel.emg_only_auto_resume.setChecked(True)
    _qapp().processEvents()
    win.task_panel.start_button.click()
    _qapp().processEvents()

    # Should send START_SESSION to P4 then P2, never P3!
    assert len(sup.sent) == 1
    role, cmd, payload, cid_p4 = sup.sent[-1]
    assert role == Role.P4_STORAGE and cmd == Command.START_SESSION
    assert payload is not None and payload["collection_mode"] == "emg_only"
    assert payload["emg_only_auto_resume_on_disconnect"] is True
    assert not win.task_panel.emg_only_auto_resume.isEnabled()

    ctrl.handle_status(StatusEvent(Event.SESSION_STARTED, Role.P4_STORAGE, 1, cid_p4, payload={}))
    assert len(sup.sent) == 2
    role2, cmd2, _, cid_p2 = sup.sent[-1]
    assert role2 == Role.P2_EMG and cmd2 == Command.START_SESSION

    ctrl.handle_status(StatusEvent(Event.SESSION_STARTED, Role.P2_EMG, 2, cid_p2, payload={}))
    assert ctrl._state == "active"
    assert all(r != Role.P3_VISION for r, _, _, _ in sup.sent)

    # Simulate EMG_LINK_STATE disconnect & resume -> persistent banner stays visible!
    sid = ctrl._session["session_id"]
    ctrl.handle_status(
        StatusEvent(
            Event.EMG_LINK_STATE,
            Role.P2_EMG,
            2,
            payload={
                "session_id": sid,
                "state": "disconnected_reconnecting",
                "disconnect_count": 1,
                "tail_integrity": "unknown",
                "banner_text": "数据存在断联（已断连 1 次，正在重连）",
            },
        )
    )
    assert not win.disconnect_banner.isHidden()
    assert "数据存在断联" in win.disconnect_banner.label.text()
    assert "1 次" in win.disconnect_banner.label.text()

    ctrl.handle_status(
        StatusEvent(
            Event.EMG_LINK_STATE,
            Role.P2_EMG,
            2,
            payload={
                "session_id": sid,
                "state": "resumed_new_epoch",
                "disconnect_count": 1,
                "tail_integrity": "unknown",
                "banner_text": "数据存在断联（已断连 1 次，已校验并续录）",
            },
        )
    )
    assert not win.disconnect_banner.isHidden()
    assert "数据存在断联" in win.disconnect_banner.label.text()

    # Virtual clock > 300 s (3605 s) in emg_only must NOT auto-stop & shows HH:MM:SS!
    now[0] = 100.0 + 3605.0
    ctrl.poll()
    assert ctrl._state == "active"
    assert "/ 05:00" not in win.task_panel.readiness_label.text()
    assert "01:00:05" in win.task_panel.readiness_label.text()

    ctrl.close()
    _close_window(win)


def test_continuous_no_300s_cap_and_discrete_dynamic_cap(tmp_path: Path) -> None:
    win = _make_window(tmp_path)
    sup = _FakeSupervisor()
    now = [1000.0]
    ctrl = WorkbenchController(
        win, sup, None,
        prepare_camera_on_start=False,
        prepare_emg_on_start=False,
        clock_fn=lambda: now[0],
    )
    ctrl._ready = True

    # 1) Continuous mode: no / 05:00, stays active past 301 s & 3601 s.
    ctrl.start_session({"collection_mode": "continuous", "subject_id": "S1", "hand_side": "right"})
    for role in (Role.P4_STORAGE, Role.P2_EMG, Role.P3_VISION):
        cid = sup.sent[-1][3]
        ctrl.handle_status(StatusEvent(Event.SESSION_STARTED, role, 1, cid, payload={}))
    assert ctrl._state == "active"
    for elapsed in (299, 300, 301, 3605):
        now[0] = 1000.0 + elapsed
        ctrl.poll()
        assert ctrl._state == "active"
        assert "/ 05:00" not in win.task_panel.readiness_label.text()

    # Force back to idle for discrete test
    ctrl._state = "idle"
    ctrl._refresh_controls()

    # 2) Discrete mode: 1800 s (30:00) cap, dynamic max_schedulable_actions, single stop.
    win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("discrete"))
    win.task_panel.max_session_duration.spinbox.setValue(1800)
    _qapp().processEvents()
    expected_max = win.config.discrete.max_schedulable_actions
    assert expected_max > 200
    assert win.task_panel.trial_count.maximum() == expected_max
    assert "30:00" in win.task_panel.plan_status.text()
    assert str(expected_max) in win.task_panel.plan_status.text()

    win.task_panel.generate_trials()
    plan = win.task_panel.trial_list.plan
    assert plan is not None
    sup.sent.clear()
    now[0] = 5000.0
    ctrl.start_session({
        "collection_mode": "discrete",
        "trial_plan": plan.to_list(),
        "trial_strategy": plan.strategy,
    })
    for role in (Role.P4_STORAGE, Role.P2_EMG, Role.P3_VISION):
        cid = sup.sent[-1][3]
        ctrl.handle_status(StatusEvent(Event.SESSION_STARTED, role, 1, cid, payload={}))
    assert ctrl._state == "active"
    now[0] = 5000.0 + 305.0
    ctrl.poll()
    assert ctrl._state == "active"
    assert "/ 上限 30:00" in win.task_panel.readiness_label.text()

    # Reaching configured 1800 s triggers exactly one stop (merged with completion/manual).
    now[0] = 5000.0 + 1800.0
    ctrl.poll()
    assert ctrl._state == "stopping"
    stop_cmds = [c for _, c, _, _ in sup.sent if c == Command.STOP_SESSION]
    assert len(stop_cmds) == 2  # P2 + P3 once
    ctrl.stop_session()  # Idempotent second call ignored
    assert len([c for _, c, _, _ in sup.sent if c == Command.STOP_SESSION]) == 2

    ctrl.close()
    _close_window(win)


# ---------------------------------------------------------------------------
# 2. DEC-012 downgrade confirmation, DEC-007 >1000 Hz hint, DEC-013 recording lock
# ---------------------------------------------------------------------------


def test_s027_source_switch_blocks_invalid_ble_requests_and_clears_notice(tmp_path):
    win = _make_window(tmp_path, emg=EmgConfig(sample_rate_hz=1949))
    panel = win.ble_panel
    supervisor = _FakeSupervisor()
    ctrl = WorkbenchController(
        win, supervisor, None, prepare_camera_on_start=False, prepare_emg_on_start=False,
    )
    try:
        ctrl._ready = True
        assert panel.high_rate_hint.isHidden() and "带宽" not in panel._dynamic_sample_rate_help()
        panel.source.setCurrentIndex(panel.source.findData("ble"))
        assert panel.config.sample_rate_hz == 1949 and panel.high_rate_hint.isHidden()
        assert "腕带不支持 1949 Hz" in win.notice.text()
        assert "更改硬件采样率" in win.task_panel.readiness_label.text()
        assert not win.task_panel.start_button.isEnabled()
        ctrl._start_emg_preview()
        ctrl._configure_device({"connect": True, "emg_config": asdict(panel.config)})
        ctrl.start_session({"collection_mode": "emg_only"})
        assert all(payload == {"connect": False} for _, _, payload, _ in supervisor.sent)
        assert panel.ble_rate.currentIndex() == -1
        assert [panel.ble_rate.itemData(i) for i in range(panel.ble_rate.count())] == [
            250, 500, 1000, 1200, 2000,
        ]
        panel.ble_rate.setCurrentIndex(panel.ble_rate.findData(1000))
        assert panel.config.sample_rate_hz == 1000
        assert win.notice_banner.isHidden()
        assert "连接" in win.task_panel.readiness_label.text()
        panel.ble_rate.setCurrentIndex(panel.ble_rate.findData(1200))
        assert not panel.high_rate_hint.isHidden()
        assert "1200 Hz" in panel.high_rate_hint.label.text()
        panel.source.setCurrentIndex(panel.source.findData("mock"))
        assert panel.high_rate_hint.isHidden()
        count = len(supervisor.sent)
        panel.scan_dialog.scan_requested.emit()
        assert len(supervisor.sent) == count
        panel.sample_rate.spinbox.setValue(1949)
        assert panel.config.sample_rate_hz == 1949
    finally:
        _close_window(win)


def test_s027_correction_does_not_recommend_incompatible_rate(tmp_path):
    cfg = EmgConfig(source_kind="ble", sample_rate_hz=1949, bandpass_high_hz=600,
                    resampler=EmgResamplerConfig(target_sample_rate_hz=1500))
    win = _make_window(tmp_path, emg=cfg)
    try:
        panel = win.ble_panel
        assert "请重新选择硬件采样率" in panel.hover_help.resolve_text(panel.ble_rate)
        assert "请重新选择硬件采样率" in panel.hover_help.resolve_text(panel.target_sample_rate)
        assert "可选 250、500、1000、1200、2000 Hz" in panel.protocol_rate_hint.label.text()
        assert "改为 1000 Hz" not in panel.protocol_rate_hint.label.text()
        assert "推荐 1000 Hz" not in panel.hover_help.resolve_text(panel.ble_rate)
        assert panel.high_rate_hint.isHidden()
        assert (cfg.sample_rate_hz, cfg.effective_sample_rate_hz) == (1949, 1500)
    finally:
        _close_window(win)


def test_s027_downgrade_preview_matches_confirmed_snapshot(tmp_path):
    from emg_client.emg.contracts import V5Opcode
    from emg_client.emg.filter_config import EmgPipelineConfig
    from tests.test_p2_emg_and_ble_source import VirtualClock, _preview_session

    p2, source, tr, _, command = _preview_session(tmp_path, VirtualClock())
    cfg = EmgConfig(source_kind="ble", target_device_id=source.device_id,
                    bandpass_low_hz=220, bandpass_high_hz=450,
                    notch_freq_hz=300, enable_notch=True, notch_strategy="comb")
    command(Command.CONFIGURE_DEVICE, Event.DEVICE_CONFIGURED,
            connect=True, preview=True, emg_config=asdict(cfg))
    win = _make_window(tmp_path, emg=cfg)
    panel = win.ble_panel
    supervisor = _FakeSupervisor()
    ctrl = WorkbenchController(
        win, supervisor, None, prepare_camera_on_start=False, prepare_emg_on_start=False,
    )
    try:
        ctrl._ready = ctrl._emg_preview_active = True
        panel.update_status(p2.build_telemetry_payload())
        ctrl._refresh_controls()
        before = asdict(cfg)
        writes = len(tr.written_opcodes)
        plans = []
        panel._downgrade_confirmer = lambda plan: plans.append(plan) or False
        panel.sample_rate.spinbox.setValue(500)
        assert asdict(cfg) == before and panel.sample_rate.value() == 1000
        assert not ctrl._emg_sampling_timer.isActive() and not supervisor.sent
        assert len(tr.written_opcodes) == writes
        assert ("带通低截止", "220 Hz", "24.5 Hz") in plans[0]["changes"]
        assert ("带通高截止", "450 Hz", "245 Hz") in plans[0]["changes"]
        assert ("陷波策略", "梳状", "关闭") in plans[0]["changes"]
        panel._downgrade_confirmer = lambda plan: plans.append(plan) or True
        panel.ble_rate.setCurrentIndex(panel.ble_rate.findData(500))
        assert plans[0] == plans[1]
        assert asdict(cfg) == asdict(plans[1]["candidate"])
        assert (win.processing_panel.lowcut.value(), win.processing_panel.highcut.value()) == (
            24.5, 245.0,
        )
        assert win.processing_panel.notch.currentData() == "none"
        assert ctrl._emg_sampling_timer.isActive()
        ctrl._emg_sampling_timer.stop()
        ctrl._send_emg_preview_refresh()
        [(role, kind, payload, _)] = supervisor.sent
        assert role == Role.P2_EMG and kind == Command.CONFIGURE_DEVICE
        assert payload["emg_config"] == asdict(cfg)
        command(kind, Event.DEVICE_CONFIGURED, **payload)
        assert tr.written_opcodes[writes:] == [
            V5Opcode.STOP_STREAM, V5Opcode.SET_CONFIG, V5Opcode.START_STREAM,
        ]
        assert source.last_set_config_response.sample_rate_hz == 500
        assert p2.config.emg == cfg
        assert p2.pipeline.config == EmgPipelineConfig.from_emg_config(cfg, effective_rate=True)
        ctrl.handle_status(StatusEvent(
            Event.DEVICE_CONFIGURED, Role.P2_EMG, 1, supervisor.sent[-1][-1],
            payload=p2.build_telemetry_payload(),
        ))
        ctrl._start_emg_preview()
        rejected = command(
            Command.CONFIGURE_DEVICE, Event.ERROR, connect=True, preview=True,
            emg_config={**asdict(cfg), "sample_rate_hz": 999},
        )
        ctrl.handle_status(StatusEvent(
            Event.ERROR, Role.P2_EMG, 1, supervisor.sent[-1][-1], payload=rejected,
        ))
        assert ctrl._emg_preview_active and p2.preview_active
        assert "腕带不支持 999 Hz" in win.notice.text()
        panel.set_locked(True)
        panel.sample_rate.spinbox.setValue(250)
        assert not panel.ble_rate.isEnabled() and cfg.sample_rate_hz == 500
    finally:
        source.disconnect()
        _close_window(win)


def test_s031_ble_recheck_after_soft_confirmation_and_terminal_disconnect(tmp_path):
    from tests.test_p2_emg_and_ble_source import VirtualClock, _preview_session

    p2, source, transport, _, _ = _preview_session(tmp_path, VirtualClock())
    win = _make_window(tmp_path, emg=p2.config.emg)
    supervisor = _FakeSupervisor()
    confirmations = []

    def confirm(ratio, hz, target):
        confirmations.append((ratio, hz, target))
        transport.simulate_unexpected_disconnect()
        ctrl.handle_status(StatusEvent(
            Event.HEARTBEAT, Role.P2_EMG, 2, payload=p2.build_telemetry_payload(),
        ))
        return True

    ctrl = WorkbenchController(
        win, supervisor, None, prepare_camera_on_start=False, low_arrival_confirmer=confirm,
    )
    try:
        ctrl._ready = True
        transport.push_fad3_v5_samples(np.zeros((2, 16), dtype=np.uint16))
        payload = p2.build_telemetry_payload()
        payload["resampling_quality"]["instant_rate_hz"] = 850.0
        ctrl.handle_status(StatusEvent(Event.HEARTBEAT, Role.P2_EMG, 2, payload=payload))
        assert win.task_panel.start_button.isEnabled()
        ctrl.start_session({"collection_mode": "continuous"})
        assert confirmations == [(0.85, 850.0, 1000)]
        assert not supervisor.sent and not win.task_panel.start_button.isEnabled()
        assert not win.ble_panel.connection_ready

        # An unsolicited terminal stop belongs to this recording even after a later
        # snapshot. It must still cause the remaining producer to drain.
        ctrl._state = "active"
        ctrl._session = {"session_id": "live", "collection_mode": "continuous"}
        terminal = dict(p2.build_telemetry_payload(), session_id="live", session_terminal=True)
        ctrl.handle_status(StatusEvent(
            Event.HEARTBEAT, Role.P2_EMG, 2, payload=p2.build_telemetry_payload(),
        ))
        ctrl.handle_status(StatusEvent(Event.SESSION_STOPPED, Role.P2_EMG, 2, payload=terminal))
        assert ctrl._state == "stopping" and ctrl._stops[Role.P2_EMG] is terminal
        assert supervisor.sent[-1][:2] == (Role.P3_VISION, Command.STOP_SESSION)
    finally:
        ctrl._state = "idle"
        ctrl._ready = False
        source.disconnect()
        _close_window(win)


def test_s027_downgrade_dialog_cancel_and_confirm(tmp_path):
    win = _make_window(tmp_path, emg=EmgConfig(source_kind="ble", bandpass_low_hz=220))
    panel = win.ble_panel
    before = asdict(panel.config)
    dialogs = []

    def answer(label):
        box = QApplication.activeModalWidget()
        assert isinstance(box, QMessageBox)
        dialogs.append((box.text(), box.informativeText(), box.defaultButton().text()))
        for button in box.buttons():
            if button.text() == label:
                button.click()
                return
        box.reject()

    try:
        for label in ("取消", "确认更改"):
            QTimer.singleShot(0, lambda name=label: answer(name))
            panel.ble_rate.setCurrentIndex(panel.ble_rate.findData(500))
            if label == "取消":
                assert asdict(panel.config) == before and panel.ble_rate.currentData() == 1000
        assert len(dialogs) == 2 and dialogs[0] == dialogs[1]
        title, details, default = dialogs[0]
        assert "改为 500 Hz" in title and default == "取消"
        assert "220 Hz  →  24.5 Hz" in details and "450 Hz  →  245 Hz" in details
        assert "腕带模拟低通 fH：500 Hz  →  200 Hz" in details
        assert panel.config.sample_rate_hz == 500
    finally:
        _close_window(win)


def test_downgrade_confirmation_high_rate_hint_and_recording_lock(tmp_path: Path) -> None:
    win = _make_window(tmp_path)
    ble = win.ble_panel
    proc = win.processing_panel

    # No legacy passthrough or ms tick_unit controls on BleDevicePanel
    assert not hasattr(ble, "resampling_enabled")
    assert not hasattr(ble, "allow_static_upsampling")
    assert not hasattr(ble, "tick_unit")
    assert analog_fh_for_rate(1000) == 500
    assert analog_fh_for_rate(500) == 200
    assert analog_fh_for_rate(2000) == 500

    ble.source.setCurrentIndex(ble.source.findData("ble"))
    ble.sample_rate.spinbox.setValue(2000)
    _qapp().processEvents()
    assert not ble.high_rate_hint.isHidden()
    assert "2000 Hz 需要传输更多数据" in ble.high_rate_hint.label.text()

    # The three upper rates share the same 500 Hz analog low-pass setting.
    assert plan_hardware_rate_downgrade(win.config.emg, 1000) is None
    ble._downgrade_confirmer = lambda _plan: True
    ble.sample_rate.spinbox.setValue(1000)
    _qapp().processEvents()
    assert win.config.emg.sample_rate_hz == 1000
    assert ble.high_rate_hint.isHidden()

    # Plan downgrade 1000 -> 500 Hz must list grid, bandpass, and analog fH changes
    plan = plan_hardware_rate_downgrade(win.config.emg, 500)
    assert plan is not None
    change_names = [name for name, _, _ in plan["changes"]]
    assert "输出网格" in change_names
    assert "带通高截止" in change_names
    assert "腕带模拟低通 fH" in change_names

    # Cancel downgrade -> all values preserved untouched, no sampling_changed emitted
    seen_plans: list[dict[str, Any]] = []
    emitted: list[str] = []
    ble.sampling_changed.connect(lambda: emitted.append("sampling"))
    ble._downgrade_confirmer = lambda p: (seen_plans.append(p), False)[1]
    ble.sample_rate.spinbox.setValue(500)
    _qapp().processEvents()
    assert len(seen_plans) == 1
    assert win.config.emg.sample_rate_hz == 1000
    assert win.config.emg.resampler.target_sample_rate_hz == 1000
    assert win.config.emg.bandpass_high_hz == 450.0
    assert int(ble.sample_rate.value()) == 1000
    assert emitted == []

    # Confirm downgrade -> atomically lowers hw rate, output grid, bandpass highcut, and fH
    ble._downgrade_confirmer = lambda _p: True
    ble.sample_rate.spinbox.setValue(500)
    _qapp().processEvents()
    assert win.config.emg.sample_rate_hz == 500
    assert win.config.emg.resampler.target_sample_rate_hz == 500
    assert win.config.emg.bandpass_high_hz <= 245.0
    assert "200 Hz" in ble.analog_fh_status.text()
    assert emitted == ["sampling"]

    # DEC-013 recording lock: locks sampling/processing/auto-resume, keeps waveform display free
    sup = _FakeSupervisor()
    ctrl = WorkbenchController(
        win, sup, None, prepare_camera_on_start=False, prepare_emg_on_start=False,
    )
    ctrl._ready = True
    ctrl._state = "active"
    ctrl._refresh_controls()
    assert not ble.sample_rate.isEnabled()
    assert not ble.target_sample_rate.isEnabled()
    assert not ble.max_interp_gap.isEnabled()
    assert not ble.reorder_window.isEnabled()
    assert not proc.bandpass.isEnabled()
    assert not proc.lowcut.isEnabled()
    assert not proc.highcut.isEnabled()
    assert not proc.notch.isEnabled()
    assert not proc.rectify.isEnabled()
    assert not proc.normalize.isEnabled()
    # Pure display controls remain interactive during recording
    assert win.waveform_monitor.raw_layer_check.isEnabled()
    assert win.waveform_monitor.grid_layer_check.isEnabled()
    assert win.waveform_monitor.filtered_layer_check.isEnabled()
    assert win.emg_popout_button.isEnabled()

    ctrl._state = "idle"
    ctrl.close()
    _close_window(win)


# ---------------------------------------------------------------------------
# 3. Top badge MON-12, first-screen 3 metrics, DEC-018 repeated warmup, MON-01..15
# ---------------------------------------------------------------------------


def test_mon_metrics_badge_navigation_dec018_and_camera_fps_latency(tmp_path: Path) -> None:
    win = _make_window(tmp_path)

    # MON-12: Top badge named "EMG 到达率" & clicking navigates to device diagnostics
    assert win.emg_badge.metric_label == "EMG 到达率"
    win.emg_badge.clicked.emit()
    _qapp().processEvents()
    assert not win.drawer.isHidden()
    assert win.ble_panel.expanded
    assert win.ble_panel.diagnostics_section.expanded

    # DEC-006 strict inequality alert thresholds
    assert classify_arrival_alert(0.90) == "positive"
    assert classify_arrival_alert(0.899) == "warning"
    assert classify_arrival_alert(0.80) == "warning"
    assert classify_arrival_alert(0.799) == "danger"
    assert classify_arrival_alert(0.99, continuous_gap_ms=200.0) == "positive"
    assert classify_arrival_alert(0.99, continuous_gap_ms=200.1) == "danger"

    # MON-01 write-queue drop naming & DEC-018 repeated warmup notice
    win.emg_quality.update_quality(
        {
            "hardware_sample_rate_hz": 1000,
            "target_sample_rate_hz": 1000,
            "rate_window_seconds": 0.5,
            "instant_rate_hz": 980.0,
            "raw_samples_received": 1960,
            "confirmed_missing_slots": 40,
            "standardized_samples_written": 2000,
            "stable_usable_seconds": 0.0,
            "repeated_warmup_no_stable": True,
            "is_currently_warming_up": True,
            "preprocessing_enabled": True,
            "sample_status_ratios": {
                "direct_interpolated": 0.0,
                "dropout_fill": 0.0,
                "filter_warmup": 1.0,
            },
            "adc_rail_hit_samples": 3,
        },
        preview=False,
        telemetry={
            "sample_accounting": {"enqueued": 3960, "drop_overflow": 102},
            "standardized_accounting": {"enqueued": 4000, "drop_overflow": 101},
            "session_write_accounting": {"raw_write_drops": 2, "std_write_drops": 1},
        },
        wall_elapsed_sec=2.0,
    )
    assert win.emg_quality.repeated_warmup_active
    assert not win.emg_quality.repeated_warmup_label.isHidden()
    assert "滤波器多次重新预热，暂时没有稳定数据。" in win.emg_quality.text()
    assert "写队列丢样 原始 2 点 / 标准 1 行" in win.emg_quality.text()
    assert "ADC 触端异常" in win.emg_quality.text()
    assert "原始覆盖 已写入点数待确认" in win.emg_quality.text()
    assert "1960/" not in win.emg_quality.text()

    # MON-11: last session summary survives subsequent preview reset & updates
    win.emg_quality.set_last_session_summary("continuous · 实写 120.0s · 可上传")
    win.emg_quality.set_config(win.config.emg, preview=True)
    assert not win.emg_quality.last_session_label.isHidden()
    assert "上场终值" in win.emg_quality.last_session_label.text()
    assert "120.0s" in win.emg_quality.last_session_label.text()

    # Stable-segment online accumulator sanity check
    acc = ResamplingQualityAccumulator(target_sample_rate_hz=1000)
    acc.observe_status(np.full(500, BIT_FILTER_WARMUP, dtype=np.uint8))
    assert acc.stable_usable_seconds == 0.0 and acc.warmup_episode_count == 1
    acc.observe_status(np.full(250, STATUS_NATIVE, dtype=np.uint8))
    assert acc.stable_usable_seconds == pytest.approx(0.25)

    # MON-06/07/08: Camera resolution split, >2.0 s FPS zeroing, same-frame_id paint latency
    cam = win.camera_monitor
    cam.set_expected_resolution(1920, 1080)
    painted: list[tuple[int, float]] = []
    cam.frame_painted.connect(lambda fid, lat: painted.append((fid, lat)))
    t0_ns = host_monotonic_ns()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    hdr = SharedMemoryPreviewHeader(
        active_slot=0,
        seq_num=42,
        timestamp_mono_ns=t0_ns - 15_000_000,
        width=640,
        height=360,
        channels=3,
        slot_stride_bytes=640 * 360 * 3,
    )
    cam.set_preview_frame(frame, hdr)
    win._update_camera_res_label(hdr.width, hdr.height)
    assert "采集 1920×1080" in win.camera_res_label.text()
    assert "预览 640×360" in win.camera_res_label.text()
    cam.resize(320, 180)
    cam.grab()  # triggers paintEvent synchronously offscreen
    assert len(painted) == 1
    assert painted[0][0] == 42
    assert painted[0][1] >= 15.0
    assert cam.last_painted_frame_id == 42
    assert "采帧打戳→绘制完成预览延迟" in cam.diagnostic_summary()

    # MON-07: > 2.0 s after last frame -> FPS drops to 0.0 FPS
    assert cam.current_fps(now_ns=cam._last_frame_arrival_ns + 2_100_000_000) == 0.0

    # MON-09: DiscretePhase enum mapping & unified FPS suffix
    assert win.camera_panel.fps.spinbox.suffix() == " FPS"
    sup = _FakeSupervisor()
    ctrl = WorkbenchController(
        win, sup, None, prepare_camera_on_start=False, prepare_emg_on_start=False,
    )
    ctrl._update_live_motion_card(
        discrete_snapshot={
            "phase": DiscretePhase.ACTION_WINDOW,
            "prompt_title": "向右伸展",
            "current_trial": {"trial_no": 3},
            "total_trials": 10,
            "motion_progress_ratio": 0.5,
            "motion_velocity_m_s": 0.123,
            "motion_metric_unit": "image/s",
        },
        force=True,
    )
    assert "第 3/10 个手势" in win.live_phase_label.text()
    assert "图像/s" in win.live_motion_bar.format()

    ctrl.close()
    _close_window(win)


# ---------------------------------------------------------------------------
# 4. Guardrails: <90% pre-start soft confirm + stop summary popup rules (DEC-006/011/018)
# ---------------------------------------------------------------------------


def test_guardrails_prestart_soft_confirm_and_stop_summary_rules(tmp_path: Path) -> None:
    win = _make_window(tmp_path)
    sup = _FakeSupervisor()
    confirm_calls: list[tuple[float, float, int]] = []
    popups: list[dict[str, Any]] = []
    allow_start = [False]

    ctrl = WorkbenchController(
        win,
        sup,
        None,
        prepare_camera_on_start=False,
        prepare_emg_on_start=False,
        low_arrival_confirmer=lambda r, hz, target: (
            confirm_calls.append((r, hz, target)),
            allow_start[0],
        )[1],
        stop_summary_presenter=lambda s: popups.append(s),
    )
    ctrl._ready = True
    ctrl._emg_preview_active = True
    win.emg_quality.update_quality(
        {
            "hardware_sample_rate_hz": 1000,
            "target_sample_rate_hz": 1000,
            "rate_window_seconds": 0.5,
            "instant_rate_hz": 850.0,
            "standardized_samples_written": 100,
            "sample_status_ratios": {
                "direct_interpolated": 0.0,
                "dropout_fill": 0.0,
                "filter_warmup": 0.0,
            },
        },
        preview=True,
    )

    # Cancel on <90% soft confirm -> session does NOT start
    ctrl.start_session({"collection_mode": "continuous"})
    assert len(confirm_calls) == 1
    assert ctrl._state == "idle"
    assert sup.sent == []

    # Force continue on <90% soft confirm -> session starts
    allow_start[0] = True
    ctrl.start_session({"collection_mode": "continuous"})
    assert len(confirm_calls) == 2
    assert ctrl._state == "starting"

    def _run_stop_case(emg_stop: dict[str, Any], storage_payload: dict[str, Any]) -> dict[str, Any]:
        popups.clear()
        sup.sent.clear()
        ctrl._state = "active"
        ctrl._session = {
            "collection_mode": "continuous",
            "session_id": "sess-guard",
            "sample_rate_hz": 1000,
            "require_stop_proof": True,
            "config": {
                "emg": {"source_kind": "ble"},
                "vision": {"source_kind": "opencv"},
            },
        }
        ctrl._session_participants = ctrl._session_participants.for_mode("continuous")
        ctrl.stop_session()
        assert ctrl._stop_stage == "stopped_waiting_drain"
        p2_cid = sup.sent[0][3]
        p3_cid = sup.sent[1][3]
        ctrl.handle_status(
            StatusEvent(
                Event.SESSION_STOPPED,
                Role.P2_EMG,
                2,
                p2_cid,
                payload={"session_id": "sess-guard", "source_kind": "ble", **emg_stop},
            )
        )
        ctrl.handle_status(
            StatusEvent(
                Event.SESSION_STOPPED,
                Role.P3_VISION,
                3,
                p3_cid,
                payload={
                    "session_id": "sess-guard",
                    "source_kind": "opencv",
                    "session_success": True,
                },
            )
        )
        assert ctrl._stop_stage == "packing"
        p4_cid = sup.sent[-1][3]
        ctrl.handle_status(
            StatusEvent(
                Event.SESSION_STOPPED,
                Role.P4_STORAGE,
                4,
                p4_cid,
                payload={"session_id": "sess-guard", **storage_payload},
            )
        )
        assert ctrl.last_stop_summary is not None
        return ctrl.last_stop_summary

    # Case A (DEC-018): repeated warmup with <=2% gap & 0 drops -> NO popup, upload eligible
    summary_a = _run_stop_case(
        {
            "sample_rate_hz": 1000,
            "recording_duration_sec": 10.0,
            "tail_integrity": "verified",
            "sample_accounting": {"enqueued": 9900, "drop_overflow": 0},
            "standardized_accounting": {"enqueued": 10000, "drop_overflow": 0},
            "reorder_quality": {"confirmed_missing_slots": 100},  # 1.0% <= 2%
            "resampling_quality": {
                "raw_samples_received": 9900,
                "stable_usable_seconds": 0.0,
                "repeated_warmup_no_stable": True,
            },
        },
        {"bundle_summary": {"zip_path": str(tmp_path / "ok.zip"), "session_id": "sess-guard"}},
    )
    assert summary_a["should_popup"] is False
    assert summary_a["upload_eligible"] is True
    assert popups == []
    assert "反复预热" in win.emg_quality.last_session_label.text()

    # Case B: raw gap > 2% -> auto popup
    summary_b = _run_stop_case(
        {
            "sample_rate_hz": 1000,
            "recording_duration_sec": 10.0,
            "tail_integrity": "verified",
            "sample_accounting": {"enqueued": 9700, "drop_overflow": 0},
            "standardized_accounting": {"enqueued": 10000, "drop_overflow": 0},
            "reorder_quality": {"confirmed_missing_slots": 300},  # 3.0% > 2%
            "resampling_quality": {"raw_samples_received": 9700, "stable_usable_seconds": 8.0},
        },
        {"bundle_summary": {"zip_path": str(tmp_path / "gap.zip"), "session_id": "sess-guard"}},
    )
    assert summary_b["should_popup"] is True
    assert summary_b["observed_gap_ratio"] == 0.03
    assert summary_b["written_raw_samples"] is summary_b["planned_slots"] is None
    assert len(popups) == 1

    # Case C: tail_integrity == "unknown" -> auto popup, local path & upload blocked
    summary_c = _run_stop_case(
        {
            "sample_rate_hz": 1000,
            "recording_duration_sec": 10.0,
            "tail_integrity": "unknown",
            "tail_integrity_reason": "ble_unexpected_disconnect",
            "disconnect_count": 1,
            "sample_accounting": {"enqueued": 9950, "drop_overflow": 0},
            "standardized_accounting": {"enqueued": 10000, "drop_overflow": 0},
            "reorder_quality": {"confirmed_missing_slots": 50},
            "resampling_quality": {"raw_samples_received": 9950, "stable_usable_seconds": 9.0},
        },
        {"bundle_summary": {"zip_path": str(tmp_path / "disc.zip"), "session_id": "sess-guard"}},
    )
    assert summary_c["should_popup"] is True
    assert summary_c["upload_eligible"] is False
    assert "disc.zip" in summary_c["detail_text"]
    assert len(popups) == 1

    # A genuine final count, zero new drops, and exactly 2% missing despite old totals.
    summary_d = _run_stop_case(
        {
            "tail_integrity": "verified",
            "sample_accounting": {"enqueued": 198, "drop_overflow": 120},
            "standardized_accounting": {"enqueued": 198, "drop_overflow": 120},
            "session_write_accounting": {
                "raw_enqueued": 98, "raw_write_drops": 0, "std_write_drops": 0,
            },
            "reorder_quality": {"emitted_samples": 98, "confirmed_missing_slots": 2},
            "quality_metrics": {"stop_command": {
                "planned_slots_s": 100, "mark_start_slot": 12, "mark_end_slot": 112,
                "delta_missed": 0, "delta_ring_drop": 2, "delta_spi_err": 0, "delta_tx_drop": 0,
            }},
        },
        {"bundle_summary": {
            "zip_path": str(tmp_path / "exact.zip"), "session_id": "sess-guard", "emg_raw_rows": 98,
        }},
    )
    assert summary_d["raw_gap_ratio"] == 0.02
    assert summary_d["device_ring_overflow_drops"] == 2
    assert summary_d["air_unknown_slots"] == 0
    assert not summary_d["should_popup"] and not popups
    assert "98/100" in win.emg_quality.last_session_label.text()
    assert win.drop_badge.isHidden()

    ctrl._emg_preview_active = True
    ctrl.handle_status(StatusEvent(Event.EMG_QUALITY, Role.P2_EMG, 2, payload={
        "preview_active": True, "session_active": False,
        "resampling_quality": {"instant_rate_hz": 1000, "raw_samples_received": 30},
        "session_write_accounting": {},
    }))
    assert win.emg_quality.is_preview
    assert "98/100" in win.emg_quality.last_session_label.text()

    ctrl._state = "active"
    live = {
        "session_id": "sess-guard", "session_active": True,
        "resampling_quality": {"instant_rate_hz": None, "raw_samples_received": 6},
        "sample_accounting": {"enqueued": 198, "drop_overflow": 120},
        "session_write_accounting": {"raw_enqueued": 0, "raw_write_drops": 6, "std_write_drops": 1},
    }
    ctrl.handle_status(StatusEvent(Event.EMG_QUALITY, Role.P2_EMG, 2, payload=live))
    assert "[本场]" in win.emg_quality.text() and "采集中" in win.emg_quality.text()
    assert "已写入点数待确认" in win.emg_quality.text() and "未收首包" not in win.emg_quality.text()
    assert "原始 6 点 / 标准 1 行" in win.ble_panel.drops.text()
    assert not win.drop_badge.isHidden()
    assert live["sample_accounting"]["drop_overflow"] == 120
    ctrl.handle_status(StatusEvent(Event.HEARTBEAT, Role.P2_EMG, 2, payload={
        **live, "session_id": "old", "is_connected": True, "session_write_accounting": {},
    }))
    assert not win.drop_badge.isHidden()
    ctrl._state = "idle"
    ctrl.close()
    _close_window(win)


# ---------------------------------------------------------------------------
# 5. DEC-030 unpacked session manual management & unified upload eligibility UI gating
# ---------------------------------------------------------------------------


def test_unpacked_session_manual_management_and_upload_gating(tmp_path: Path) -> None:
    _qapp()
    data_root = tmp_path / "sessions"
    data_root.mkdir()

    # Create 1 eligible session + 4 ineligible sessions (emg_only, simulated, unknown tail, >1h)
    z_ok = _make_bundle_zip(data_root, "sess_ok", mode="continuous", duration_sec=120.0)
    z_emg = _make_bundle_zip(data_root, "sess_emg_only", mode="emg_only", duration_sec=120.0)
    z_sim = _make_bundle_zip(data_root, "sess_sim", emg_source="mock", is_simulated=True)
    z_unk = _make_bundle_zip(data_root, "sess_unk", tail_integrity="unknown")
    z_long = _make_bundle_zip(data_root, "sess_long", duration_sec=3601.0)

    # Create a unique unpacked .partial directory with real measured CSV data (DEC-030)
    unpacked_dir = data_root / "sess_unpacked_crash.partial"
    unpacked_dir.mkdir()
    (unpacked_dir / "emg_raw.csv").write_text("timestamp,emg_ch0\n0.0,1.0\n", encoding="utf-8")

    cfg = AppConfig(data_root_dir=str(data_root))
    ledger = SessionLedger(data_root)
    for zp in (z_ok, z_emg, z_sim, z_unk, z_long):
        ledger.register_bundle(zp)

    auth = AuthClient("http://127.0.0.1:1/api/v1")
    uploader = CloudUploadManager(auth, ledger)
    panel = SessionManagementPanel(cfg, upload_manager=uploader)
    panel.refresh(discover=False)
    for _ in range(40):
        _wait_qt(20)
        if panel.table_model.rowCount() == 5 and len(panel.unpacked_sessions) == 1:
            break

    assert panel.table_model.rowCount() == 5
    # DEC-030: unique unpacked session listed with "不完整（未封包）" & preserved
    assert len(panel.unpacked_sessions) == 1
    assert panel.unpacked_sessions[0].session_id == "sess_unpacked_crash"
    assert not panel.unpacked_section.isHidden()
    assert unpacked_dir.exists()

    # Check mode filter includes emg_only and model displays "仅肌电"
    assert panel.mode_filter.findData("emg_only") >= 0
    emg_row = panel.table_model.row_for_session("sess_emg_only")
    emg_mode_idx = panel.table_model.index(emg_row, panel.table_model.MODE_COLUMN)
    assert panel.table_model.data(emg_mode_idx) == "仅肌电"

    # Single-select upload button disabled with clear reason for all 4 ineligible sessions
    for sid in ("sess_emg_only", "sess_sim", "sess_unk", "sess_long"):
        row = panel.table_model.row_for_session(sid)
        panel.table.selectRow(row)
        _qapp().processEvents()
        assert not panel.upload_button.isEnabled(), f"{sid} must disable upload button"
        assert "仅本地" in panel.upload_button.text()
        assert panel.upload_button.toolTip().strip() != ""
        assert panel.upload_status.text() == panel.upload_button.toolTip()

    # Eligible session enables upload button
    ok_row = panel.table_model.row_for_session("sess_ok")
    panel.table.selectRow(ok_row)
    _qapp().processEvents()
    assert panel.upload_button.isEnabled()
    assert panel.upload_button.text() == "上传到平台"

    # Batch upload disabled when only ineligible sessions are checked; enabled when eligible checked
    panel.table_model.clear_checked()
    for sid in ("sess_emg_only", "sess_sim", "sess_unk", "sess_long"):
        r = panel.table_model.row_for_session(sid)
        panel.table_model.setData(
            panel.table_model.index(r, panel.table_model.CHECK_COLUMN),
            2,  # Checked
            10,  # CheckStateRole
        )
    _qapp().processEvents()
    assert not panel.batch_upload_button.isEnabled()
    assert panel.batch_upload_button.toolTip().strip() != ""

    # Retry failed button disabled if failed items are all ineligible
    panel._batch_outcomes = {"sess_emg_only": False, "sess_unk": False}
    panel._update_batch_controls()
    assert not panel.retry_failed_button.isEnabled()

    # Manual deletion removes unpacked directory explicitly
    panel.delete_unpacked_session(panel.unpacked_sessions[0], confirm=False)
    for _ in range(40):
        _wait_qt(20)
        if not unpacked_dir.exists() and len(panel.unpacked_sessions) == 0:
            break
    assert not unpacked_dir.exists()
    assert len(panel.unpacked_sessions) == 0

    panel.shutdown()
    uploader.shutdown()
    ledger.close()
    panel.deleteLater()
    _qapp().processEvents()


# ---------------------------------------------------------------------------
# 6. Four-panel 500 ms on-demand hover help with dynamic-restriction priority
# ---------------------------------------------------------------------------


def test_four_panel_500ms_hover_help_and_dynamic_priority(tmp_path: Path) -> None:
    win = _make_window(tmp_path)
    win.show()
    win.open_drawer_section("ble")
    _qapp().processEvents()

    ble = win.ble_panel
    proc = win.processing_panel
    motion = win.task_panel.motion_section
    cam = win.camera_panel

    # Verify default delay is strictly 500 ms across all four panels
    for panel in (ble, proc, motion, cam):
        assert panel.hover_help.delay_ms == DEFAULT_HOVER_DELAY_MS == 500

    # 1) Timing test: hover < 500 ms then leave -> never pops up
    mgr = ble.hover_help
    mgr.delay_ms = 60  # tighten for fast deterministic test while contract verified == 500 ms above
    target = ble.reorder_window
    _qapp().sendEvent(target, QEvent(QEvent.Type.Enter))
    assert mgr.is_pending
    _wait_qt(20)
    _qapp().sendEvent(target, QEvent(QEvent.Type.Leave))
    assert not mgr.is_pending
    assert mgr.shown_count == 0
    assert mgr.cancelled_count >= 1

    # 2) Hover >= delay -> shows accurate 1.2.1 DEC-017 text (no legacy "统一延迟"/"透传")
    _qapp().sendEvent(target, QEvent(QEvent.Type.Enter))
    _wait_qt(90)
    assert mgr.shown_count == 1
    assert "发现缺失的采样点时，最多等 0.15 秒" in mgr.last_shown_text
    assert "按顺序到达时无需等待" in ble.reorder_hint.text()
    assert "统一延迟" not in mgr.last_shown_text
    assert "透传" not in mgr.last_shown_text

    # 3) Dynamic restriction takes precedence over static help (e.g. locked state / >0.30s window)
    ble.reorder_window.set_value(0.40)
    _qapp().processEvents()
    dyn_reorder = mgr.resolve_text(ble.reorder_window)
    assert "最多等 0.40 秒" in dyn_reorder
    assert "超过 0.30 秒" in dyn_reorder and "预览延迟" in dyn_reorder

    ble.set_locked(True)
    locked_text = mgr.resolve_text(ble.sample_rate)
    assert locked_text == "正在采集。停止后可更改硬件标称采样率。"
    assert mgr.resolve_text(ble.reorder_window) == "正在采集。停止后可更改重排回填窗口。"
    ble.set_locked(False)

    # 4) All four panels cover key parameters with 1.2.1 accurate copy
    notch_help = proc.hover_help.resolve_text(proc.notch)
    assert "陷波已关闭" in notch_help and "单频或梳状陷波" in notch_help
    assert "预热 1 秒（默认）" in notch_help and "短试次" in notch_help
    norm_help = proc.hover_help.resolve_text(proc.normalize)
    assert "没有单位" in norm_help and "原始信号仍以 µV 保存" in norm_help

    proc.set_locked(True)
    assert proc.hover_help.resolve_text(proc.bandpass) == proc._dynamic_bandpass_help()
    assert "已锁定" in proc.hover_help.resolve_text(proc.bandpass)

    motion_help = motion.hover_help.resolve_text(motion.controls["finger_motion_on"])
    assert "调低" in motion_help and "轻微抖动" in motion_help and "m/s" in motion_help
    assert "events_timing.csv" not in motion_help and "events.csv" not in motion_help
    motion.controls["finger_motion_off"].setValue(motion.controls["finger_motion_on"].value())
    assert "必须严格小于" in motion.hover_help.resolve_text(motion.controls["finger_motion_on"])

    workers_help = cam.hover_help.resolve_text(cam.workers)
    assert "离线" in workers_help
    record_help = cam.hover_help.resolve_text(cam.record)
    assert "192 MiB" in record_help
    backfill_help = cam.hover_help.resolve_text(cam.backfill)
    assert backfill_help == cam._dynamic_backfill_help()
    assert "保存本地原始视频" in backfill_help

    _close_window(win)
