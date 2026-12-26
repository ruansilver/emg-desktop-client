"""S036: device corrections, stale worker replies and evidence-based EMG feedback."""

from dataclasses import asdict, replace

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from emg_client.config.models import EmgConfig, EmgResamplerConfig
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEvent
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.gui.controller import WorkbenchController, build_session_stop_summary
from emg_client.platform_adapters.clock import host_monotonic_ns
from tests.test_s012_workbench_mon_guardrails_unpacked_help import (
    _close_window,
    _FakeSupervisor,
    _make_window,
)

A = "AA:BB:CC:DD:EE:01"
B = "AA:BB:CC:DD:EE:02"


@pytest.fixture
def workbench(tmp_path, request):
    cfg = getattr(request, "param", EmgConfig(source_kind="ble", target_device_id=A))
    win = _make_window(tmp_path, emg=cfg, collection_mode="emg_only")
    ctrl = WorkbenchController(
        win, _FakeSupervisor(), None, prepare_camera_on_start=False, prepare_emg_on_start=False,
    )
    ctrl._ready = True
    ctrl._refresh_controls()
    try:
        yield win, ctrl
    finally:
        ctrl._state = "idle"
        ctrl.close()
        _close_window(win)


@pytest.mark.parametrize("workbench", [
    EmgConfig(source_kind="ble", sample_rate_hz=1949, bandpass_high_hz=49.9,
              resampler=EmgResamplerConfig(target_sample_rate_hz=grid, max_interp_gap_ms=5.2))
    for grid in (615, 798)
], indirect=True)
def test_correct_only_hardware_then_select_same_rate_and_mock(workbench):
    win, ctrl = workbench
    panel, wf = win.ble_panel, win.waveform_monitor
    help_for = panel.hover_help.resolve_text
    grid = panel.config.effective_sample_rate_hz
    assert "腕带不支持 1949 Hz" in win.notice.text() and "1000 Hz" in win.notice.text()
    assert "请先更改硬件采样率" in win.task_panel.readiness_label.text()
    assert wf.empty_message == "预览未启动"
    for text in ("尚未采集", "到达率 —", "原始覆盖 —", "标准输出 —"):
        assert text in win.emg_quality.text()
    assert panel.high_rate_hint.isHidden() and not panel.connect_button.isEnabled()
    assert panel.scan_status.isHidden()
    assert "不支持 1949" in help_for(panel.ble_rate_label)
    assert help_for(panel.target_sample_rate.spinbox) == (
        f"硬件改为 1000 Hz 后，这里的 {grid} Hz 可以保留。"
    )
    assert "5.2 ms" in help_for(panel.max_interp_gap)
    assert "原始数据保留缺口" in help_for(panel.max_interp_gap)
    panel.ble_rate.setCurrentIndex(panel.ble_rate.findData(1000))
    assert win.notice_banner.isHidden() and not win.notice.toolTip()
    assert wf.empty_message == "连接腕带后即可预览，无需开始采集。"
    assert "将采样 1000 次" in help_for(panel.ble_rate)
    assert f"将按 1000 Hz 采样、{grid} Hz 输出" in help_for(panel.target_sample_rate)
    assert not ctrl.supervisor.sent
    panel.target_sample_rate.spinbox.setValue(1000)
    assert "每个采样点对应一行输出" in help_for(panel.target_sample_rate)
    for rate in (1200, 2000):
        panel.ble_rate.setCurrentIndex(panel.ble_rate.findData(rate))
        assert f"{rate} Hz 需要传输更多数据" in help_for(panel.ble_rate)
        assert not panel.high_rate_hint.isHidden()
    panel.source.setCurrentIndex(panel.source.findData("mock"))
    panel.sample_rate.spinbox.setValue(1949)
    assert help_for(panel.sample_rate) == "模拟数据仅供测试。"
    assert panel.scan_status.isHidden() and "仅供测试" in panel.link_summary.text()
    assert panel.high_rate_hint.isHidden() and "腕带" not in wf.empty_message


def test_reorder_boundary_and_waveform_layers(workbench):
    win, _ = workbench
    panel, wf = win.ble_panel, win.waveform_monitor
    for seconds in (0, 0.30, 0.50):
        panel.reorder_window.spinbox.setValue(seconds)
        text = panel.hover_help.resolve_text(panel.reorder_window)
        if seconds:
            assert f"最多等 {seconds:.2f} 秒" in text and "预览可能暂停" in text
            assert "按顺序到达时无需等待" in panel.reorder_hint.text()
        else:
            assert "不等迟到" in text and "重复" in text
            assert "窗口越长" not in panel.reorder_hint.text()
        assert ("超过 0.30 秒" in text) == (seconds > 0.30)
    panel.set_locked(True)
    for control in (panel.ble_rate, panel.target_sample_rate, panel.max_interp_gap,
                    panel.reorder_window):
        text = panel.hover_help.resolve_text(control)
        assert text.startswith("正在采集。停止后可更改") and "Hz" not in text
    wf.set_visible_layers(["raw_arrival"])
    assert wf.processing_label.text() == wf.raw_layer_check.toolTip()
    assert wf.raw_layer_check.toolTip() == "原始信号（µV）。缺失处留空。"
    wf.set_visible_layers([])
    assert wf._renderer._message_state() == "no_layers"
    assert wf.sample_label.text() == wf.processing_label.text() == "请在上方选择要显示的波形。"


def test_errors_follow_the_device_and_preserve_the_newer_request(workbench):
    win, ctrl = workbench
    panel = win.ble_panel
    panel.set_devices([{"device_id": A}, {"device_id": B}])
    error = StatusEvent(Event.ERROR, Role.P2_EMG, 2, payload={
        "error": "raw traceback", "operation": "configure_device", "device_id": A,
        "source_kind": "ble", "error_type": "RuntimeError", "is_connected": False,
        "diagnostic_write_error": "blocked", "device_response": {"err_code": 6},
    })
    ctrl.handle_status(error)
    assert win.notice.text() == "预览启动失败。请重新连接腕带。"
    assert "诊断码：6" in win.notice.toolTip() and "configure_device" in win.notice.toolTip()
    assert "报告" not in win.notice.toolTip() and "traceback" not in win.notice.toolTip()
    panel.device_row.device.setCurrentIndex(panel.device_row.device.findData(B))
    assert win.notice_banner.isHidden() and not win.notice.toolTip()
    ctrl.handle_status(replace(error, created_mono_ns=ctrl._ble_status_ns + 1))
    assert win.notice_banner.isHidden()
    ctrl._start_emg_preview()
    old = ctrl._emg_preview_request
    panel.source.setCurrentIndex(panel.source.findData("mock"))
    ctrl._configure_device({"connect": True, "preview": True, "emg_config": asdict(panel.config)})
    current = ctrl.supervisor.sent[-1][-1]
    ctrl.handle_status(replace(error, correlation_id=old))
    assert ctrl._device_busy and old not in ctrl._pending
    assert "正在连接模拟设备" in win.notice.text()
    ctrl.handle_status(StatusEvent(Event.DEVICE_CONFIGURED, Role.P2_EMG, 2, current, payload={
        "source_kind": "mock", "is_connected": True, "preview_active": True,
    }))
    ctrl.handle_status(error)
    assert not ctrl._device_busy and ctrl._emg_preview_active and "模拟" in win.notice.text()


def test_old_error_does_not_reset_new_stream_or_cancel_debounced_edit(workbench):
    win, ctrl = workbench
    panel = win.ble_panel

    now = host_monotonic_ns()
    link = {"phase1_ready": True, "phase2_streaming": True, "active_stream_id": 1,
            "configured_rate_hz": 1000, "stream_started_mono_ns": now, "status_mono_ns": now,
            "preview_deadline_ns": now + 5_000_000_000}
    ctrl.handle_status(StatusEvent(Event.HEARTBEAT, Role.P2_EMG, 2, payload={
        "device_id": A, "source_kind": "ble", "is_connected": True, "is_streaming": True,
        "first_packet_received": True, "preview_active": True, "ble_link_diagnostics": link,
    }))
    error = StatusEvent(Event.ERROR, Role.P2_EMG, 2, payload={
        "error": "obsolete", "source_kind": "ble", "is_connected": False,
        "ble_link_diagnostics": {"status_mono_ns": now - 1},
    })
    ctrl.handle_status(error)
    assert ctrl._ble_preview_ready() and win.notice_banner.isHidden()
    assert "已设为 1000 Hz" in panel.hover_help.resolve_text(panel.ble_rate)
    ctrl._start_emg_preview()
    old = ctrl._emg_preview_request
    panel.target_sample_rate.spinbox.setValue(800)
    ctrl.handle_status(replace(error, correlation_id=old))
    assert old not in ctrl._pending and ctrl._emg_sampling_timer.isActive()
    assert win.notice_banner.isHidden()
    ctrl._emg_sampling_timer.stop()
    ctrl._send_emg_preview_refresh()
    assert ctrl._emg_preview_request not in (None, old)
    assert ctrl.supervisor.sent[-1][2]["emg_config"]["resampler"]["target_sample_rate_hz"] == 800


def test_ble_continue_button_and_near_threshold_rounding(workbench):
    _, ctrl = workbench
    dialogs = []

    def proceed():
        box = QApplication.activeModalWidget()
        dialogs.append((box.text(), box.informativeText(), box.defaultButton().text()))
        for button in box.buttons():
            if button.text() == "继续采集":
                button.click()
                return
        box.reject()

    QTimer.singleShot(0, proceed)
    assert ctrl._confirm_low_arrival_start(0.899999, 899.999, 1000)
    text, advice, default = dialogs[0]
    assert "略低于 90%" in text and "硬件标称采样率" in advice and default == "返回检查"


def test_arrival_confirmation_boundary_and_default(workbench):
    win, ctrl = workbench
    dialogs = []

    def answer():
        box = QApplication.activeModalWidget()
        dialogs.append((box.text(), box.informativeText(), box.defaultButton().text(),
                        {b.text() for b in box.buttons()}))
        box.defaultButton().click()

    panel = win.ble_panel
    panel.source.setCurrentIndex(panel.source.findData("mock"))
    ctrl._emg_preview_active = True
    for rate in (899, 900):
        win.emg_quality.update_quality({"instant_rate_hz": rate}, preview=True)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(answer)
        timer.start(0)
        ctrl.start_session({"collection_mode": "emg_only"})
        timer.stop()
        assert ctrl._state == ("idle" if rate == 899 else "starting")
    assert dialogs == [("预览到达率为 89.9%，低于 90%。继续采集可能缺少数据。",
                        "", "返回检查", {"返回检查", "继续采集"})]


def test_raw_window_output_and_storage_have_independent_evidence(workbench):
    win, ctrl = workbench
    ctrl._state = "active"
    ctrl._session = {"session_id": "s"}
    live = {"session_id": "s", "session_active": True, "first_packet_received": True,
            "resampling_quality": {"standardized_samples_written": 0}}
    ctrl.handle_status(StatusEvent(Event.EMG_QUALITY, Role.P2_EMG, 2, payload=live))
    text = win.emg_quality.text()
    assert "采集中 · 到达率统计中" in text and "已写入点数待确认" in text
    assert win.emg_badge.text() == "EMG 到达率 统计中"
    assert "已收到原始信号，正在等待处理结果。" in text
    assert win.waveform_monitor.empty_message == "已收到原始信号，正在等待处理结果。"
    live["resampling_quality"].update(standardized_samples_written=1, raw_samples_received=6)
    ctrl.handle_status(StatusEvent(Event.EMG_QUALITY, Role.P2_EMG, 2, payload=live))
    assert "等待处理结果" not in win.waveform_monitor.empty_message
    stop = {"session_id": "s", "quality_metrics": {"stop_command": {"planned_slots_s": 120}},
            "reorder_quality": {"emitted_samples": 120}, "session_write_accounting": {
                "raw_enqueued": 114, "raw_write_drops": 6}}
    for storage in (None, {"session_id": "s", "bundle_summary": {"emg_raw_rows": 114}}):
        summary = build_session_stop_summary(
            session=ctrl._session, emg_stop=stop, vision_stop={}, storage_payload=storage,
            save_failed=False,
        )
        if storage:
            assert "已写入 114/120 点，缺少 6 点（5.00%）" in summary["one_line"]
        else:
            assert "已写入点数待确认" in summary["one_line"]
