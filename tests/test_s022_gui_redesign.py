"""S022 comprehensive tests for redesigned GUI layout, scales, focus modes, and async HTTP."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile

import httpx
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from emg_client.cloud.auth_client import AuthClient
from emg_client.cloud.upload_worker import CloudUploadManager
from emg_client.config.models import AppConfig, EmgResamplerConfig
from emg_client.contracts.ipc import SharedMemoryPreviewHeader
from emg_client.emg.contracts import EmgBatch
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.storage.sqlite_repo import SessionLedger
from tests.gui_wait import wait_panel, wait_until
from tests.test_s013_cloud_integration import MemoryCredentials


@pytest.fixture
def qapp(monkeypatch: pytest.MonkeyPatch) -> QApplication:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import bleak
    import cv2

    def _forbid_hw(*_args, **_kwargs):
        raise AssertionError("S022 GUI tests must not invoke real BLE or camera hardware")

    monkeypatch.setattr(bleak, "BleakScanner", _forbid_hw)
    monkeypatch.setattr(bleak, "BleakClient", _forbid_hw)
    monkeypatch.setattr(cv2, "VideoCapture", _forbid_hw)
    return QApplication.instance() or QApplication([])


@pytest.fixture
def workbench(tmp_path: Path, qapp: QApplication) -> Iterator[EmgMainWindow]:
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.emg.sample_rate_hz = 2000  # Match the synthetic 2 kHz waveform batches.
    cfg.emg.resampler = EmgResamplerConfig(target_sample_rate_hz=2000)
    win = EmgMainWindow(cfg)
    win.show()
    qapp.processEvents()
    yield win
    win.cloud_upload_manager.shutdown()
    win.session_panel.shutdown()
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(win, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def _corner_frame(width: int, height: int) -> np.ndarray:
    img = QImage(width, height, QImage.Format.Format_RGB888)
    img.fill(QColor("#1F2C38"))
    p = QPainter(img)
    m = max(48, width // 24)
    p.fillRect(0, 0, m, m, QColor("#FF0000"))
    p.fillRect(width - m, 0, m, m, QColor("#00FF00"))
    p.fillRect(0, height - m, m, m, QColor("#0000FF"))
    p.fillRect(width - m, height - m, m, m, QColor("#FFFF00"))
    p.end()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=img.sizeInBytes()).reshape(
        (height, img.bytesPerLine())
    )
    return arr[:, : width * 3].reshape((height, width, 3)).copy()


def _feed_frame(win: EmgMainWindow, app: QApplication, w: int, h: int, seq: int = 1) -> None:
    frame = _corner_frame(w, h)
    now = host_monotonic_ns()
    win.camera_monitor.set_preview_frame(
        frame,
        SharedMemoryPreviewHeader(
            active_slot=0,
            seq_num=seq,
            timestamp_mono_ns=now,
            width=w,
            height=h,
            channels=3,
            slot_stride_bytes=frame.nbytes,
        ),
    )
    app.processEvents()


def _emg_batch(seq: int, n: int = 2000, amp: float = 120.0) -> EmgBatch:
    t = np.linspace(0, 1.0, n, endpoint=False)
    raw = np.tile((amp * np.sin(2 * np.pi * 25 * t))[:, None], (1, 16))
    filt = raw * 0.8
    return EmgBatch(
        source_kind="mock",
        device_id="mock:emg",
        seq_start=seq,
        t_host_mono_ns=np.arange(n, dtype=np.int64) * 500_000 + host_monotonic_ns(),
        t_device_s=np.arange(seq, seq + n, dtype=np.float64) / 2000.0,
        raw_uv=raw,
        filtered_uv=filt,
    )


def _bundle(root: Path, sid: str, mode: str = "continuous") -> Path:
    path = root / f"{sid}.zip"
    with ZipFile(path, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps({"session_id": sid, "mode": mode, "task": "free", "sample_rate_hz": 2000}),
        )
        zf.writestr(
            "quality.json",
            json.dumps(
                {
                    "source_kind": "ble",
                    "emg_source_kind": "ble",
                    "vision_source_kind": "opencv",
                    "tail_integrity": "verified",
                    "emg_quality_metrics": {"quality_state": "TRACKED"},
                }
            ),
        )
        zf.writestr("payload.bin", b"x" * 160_000)
    return path


@pytest.mark.parametrize("win_size", [(1380, 840), (1280, 720), (960, 600), (1920, 1080)])
def test_camera_aspect_fit_and_pinned_task_bar_across_sizes(
    workbench: EmgMainWindow, qapp: QApplication, win_size: tuple[int, int]
) -> None:
    workbench.resize(*win_size)
    qapp.processEvents()

    for w, h in ((1920, 1080), (640, 480)):
        _feed_frame(workbench, qapp, w, h, seq=w)
        cm = workbench.camera_monitor
        assert cm.height() >= 150
        rect = cm.last_image_rect
        assert abs(rect.width() - cm.width()) <= 2.0
        assert abs(rect.height() - cm.height()) <= 2.0
        assert rect.width() / rect.height() == pytest.approx(w / h, rel=0.03)
        assert f"{w}×{h}" in workbench.camera_res_label.text()

        # Verify all 4 corner markers remain uncropped in the painted widget
        shot = cm.grab().toImage()
        assert shot.pixelColor(4, 4).red() > 200
        assert shot.pixelColor(shot.width() - 5, 4).green() > 200
        assert shot.pixelColor(4, shot.height() - 5).blue() > 200
        assert shot.pixelColor(shot.width() - 5, shot.height() - 5).red() > 200

    # Primary task bar stays visible and within window bounds across all breakpoints
    bar = workbench.task_panel.task_bar
    assert bar.isVisible()
    assert workbench.task_panel.start_button.isVisible()
    assert workbench.task_panel.stop_button.isVisible()
    assert bar.geometry().bottom() < workbench.height()


def test_narrow_overlay_drawer_and_focus_modes_keep_controls_reachable(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    workbench.resize(960, 600)
    qapp.processEvents()
    workbench.open_drawer_section("motion")
    qapp.processEvents()
    assert workbench._drawer_overlay is True
    assert workbench.drawer.isVisible()
    assert workbench.task_panel.stop_button.isVisible()

    # Motion mode switching hides irrelevant mode thresholds in visible UI
    tuning = workbench.task_panel.motion_section
    assert tuning.controls["finger_motion_on"].isVisible()
    assert not tuning.controls["image_motion_on"].isVisible()
    tuning.mode.setCurrentIndex(tuning.mode.findData("whole_hand"))
    qapp.processEvents()
    assert not tuning.controls["finger_motion_on"].isVisible()
    assert tuning.controls["image_motion_on"].isVisible()

    workbench.drawer_button.click()
    assert workbench.drawer.isHidden()

    # Focus modes toggle cleanly without obscuring stop control
    workbench.emg_focus_button.click()
    qapp.processEvents()
    assert workbench.waveform_pane.isVisible()
    assert workbench.camera_pane.isHidden()
    assert workbench.task_panel.stop_button.isVisible()

    workbench.camera_focus_button.click()
    qapp.processEvents()
    assert workbench.waveform_pane.isHidden()
    assert workbench.camera_pane.isVisible()
    assert workbench.task_panel.stop_button.isVisible()

    workbench.camera_focus_button.click()
    qapp.processEvents()
    assert workbench.waveform_pane.isVisible() and workbench.camera_pane.isVisible()


def test_camera_error_state_shows_retry_and_emits_signal(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    retries = []
    workbench.camera_monitor.retry_requested.connect(lambda: retries.append(True))
    workbench.camera_monitor.clear_preview()
    workbench.camera_monitor.set_camera_state("error", "模拟打开设备失败")
    qapp.processEvents()
    assert workbench.camera_monitor.retry_button.isVisible()
    workbench.camera_monitor.retry_button.click()
    assert retries == [True]


def test_emg_waveform_scales_units_window_and_channel_focus(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    wf = workbench.waveform_monitor
    for i in range(6):
        wf.append_batch(_emg_batch(i * 2000, 2000, amp=180.0))
    assert wf.sample_count == 12_000
    wf._paint_if_needed()
    qapp.processEvents()

    assert wf.current_unit == "µV"
    assert "µV" in wf.scale_label.text()
    assert wf.last_paint_duration_ms < 50.0

    # Normalization updates displayed unit honestly without mutating raw ring
    workbench.processing_panel.normalize.setChecked(True)
    qapp.processEvents()
    assert wf.current_unit == "归一化"
    assert "归一化" in wf.scale_label.text()

    # Window duration combo changes visible slice without shrinking capacity
    wf.window_combo.setCurrentIndex(wf.window_combo.findData(2.0))
    assert wf._visible_count() == 4000
    assert wf.sample_count == 12_000

    # Channel focus combo and back button work cleanly
    wf.channel_combo.setCurrentIndex(wf.channel_combo.findData(3))
    assert wf.focused_channel == 3
    assert wf.all_channels_button.isVisible()
    wf.all_channels_button.click()
    assert wf.focused_channel is None
    assert wf.all_channels_button.isHidden()


def test_async_session_management_slow_http_upload_and_isolation(
    tmp_path: Path, qapp: QApplication
) -> None:
    _bundle(tmp_path, "sess-1", "continuous")
    _bundle(tmp_path, "sess-2", "discrete")
    ledger = SessionLedger(tmp_path)
    state = {"fail_upload": True, "polls": 0, "upload_calls": 0}

    def slow_handler(request: httpx.Request) -> httpx.Response:
        time.sleep(0.15)
        path = request.url.path
        if path.endswith("/auth/login"):
            return httpx.Response(200, json={"access_token": "tok", "refresh_token": "ref"})
        if path.endswith("/users/me/devices"):
            return httpx.Response(200, json=[{"deviceLabel": "desktop-01", "isCurrent": True}])
        if path.endswith("/uploads") and request.method == "POST":
            state["upload_calls"] += 1
            if state["fail_upload"]:
                return httpx.Response(502, json={"detail": "网关维护中"})
            return httpx.Response(
                201, json={"uploadId": "u1", "chunkSize": 65536, "uploadedChunks": []}
            )
        if "/chunks/" in path:
            return httpx.Response(200, json={"receivedBytes": len(request.content)})
        if path.endswith("/complete"):
            return httpx.Response(200, json={"uploadId": "u1"})
        if path.endswith("/uploads/u1"):
            state["polls"] += 1
            if state["polls"] == 1:
                return httpx.Response(200, json={"ingest_status": "pending"})
            return httpx.Response(200, json={"ingest_status": "succeeded", "experiment_id": 77})
        return httpx.Response(404)

    client = AuthClient(
        "http://mock-platform/api/v1",
        credentials=MemoryCredentials(),
        transport=httpx.MockTransport(slow_handler),
    )
    manager = CloudUploadManager(client, ledger, chunk_size=65536)
    cfg = AppConfig(data_root_dir=str(tmp_path))
    panel = SessionManagementPanel(cfg, upload_manager=manager)
    panel.show()
    panel.refresh()
    wait_panel(panel)
    panel.table.selectRow(0)
    selected_before = panel._selected_id()

    try:
        # Unauthenticated upload preserves selection, guides login, never creates upload task
        panel.upload_selected()
        assert panel._selected_id() == selected_before
        dialog = panel.account_controller.dialog
        assert dialog.isVisible()
        assert state["upload_calls"] == 0

        # Async login must NOT block Qt timer ticks on the main thread
        ticks = []
        probe_timer = QTimer()
        probe_timer.setInterval(25)
        probe_timer.timeout.connect(lambda: ticks.append(1))
        probe_timer.start()

        dialog.username.setText("researcher")
        dialog.password.setText("secret")
        t0 = time.monotonic()
        dialog.submit()
        elapsed_call = time.monotonic() - t0
        assert elapsed_call < 0.05
        assert dialog.busy

        deadline = time.monotonic() + 3.0
        while dialog.busy and time.monotonic() < deadline:
            QTest.qWait(20)
        probe_timer.stop()
        assert not dialog.busy
        assert len(ticks) >= 2
        assert "已登录" in panel.account_status.text()
        assert state["upload_calls"] == 0  # Login never auto-uploads without explicit user click

        # Failed upload must NOT overwrite logged-in account status
        panel.upload_selected()
        wait_until(lambda: "上传失败" in panel.upload_status.text())
        assert not manager.active_session_ids
        assert "已登录" in panel.account_status.text()
        assert client.access_token == "tok"
        assert not panel.replay_button.isEnabled()

        # Retry succeeds, replay only enables after experiment_id returns, duplicate upload blocked
        state["fail_upload"] = False
        panel.upload_selected()
        wait_until(lambda: "77" in panel.upload_status.text())
        assert not manager.active_session_ids
        wait_panel(panel)
        assert panel.replay_button.isEnabled()
        assert not panel.upload_button.isEnabled()
        assert panel.upload_button.text() == "已上传"
    finally:
        panel.shutdown()
        manager.shutdown()
        panel.close()
        panel.deleteLater()
        QCoreApplication.sendPostedEvents(panel, QEvent.Type.DeferredDelete)
        qapp.processEvents()


def test_ble_scan_dialog_unnamed_filter_and_diagnostics(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    dialog = workbench.ble_panel.scan_dialog
    workbench.ble_panel.set_devices([
        {
            "device_id": "FA:05:9D:5C:23:C4",
            "name": "CQUT BCI LowPower",
            "rssi": -45,
            "recognition": "腕带服务",
        },
        {
            "device_id": "4A:98:20:75:B0:6C",
            "name": "unknown",
            "rssi": -68,
            "recognition": "服务待验证",
        },
    ])
    workbench.ble_panel.set_scan_status(
        "扫描完成：收到 2 台设备，匹配 1 台。",
        {"observed_count": 2, "matched_count": 1, "report_path": "/tmp/scan/report.json"},
    )
    dialog.show()
    qapp.processEvents()

    assert dialog.table.item(1, 0).text() == "未命名设备"
    assert dialog.table.item(1, 2).text() == "-68 dBm"
    assert not dialog.diagnostics_card.expanded

    # Non-matching filter shows explicit recovery prompt without deleting devices
    dialog.filter_input.setText("NONEXISTENT")
    assert dialog.empty.isVisible()
    assert "匹配 0 台" in dialog.empty.text()
    dialog.clear_filter_button.click()
    assert not dialog.empty.isVisible()
    assert dialog.table.rowCount() == 2

    dialog.copy_path_button.click()
    assert QApplication.clipboard().text() == "/tmp/scan/report.json"
    dialog.hide()


@pytest.mark.parametrize(("channel", "sample_count"), [(None, 0), (None, 200), (7, 200)])
def test_emg_popout_button_opens_current_view(
    workbench: EmgMainWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch,
    channel: int | None, sample_count: int,
) -> None:
    errors: list[BaseException] = []
    monkeypatch.setattr(sys, "excepthook", lambda _kind, exc, _tb: errors.append(exc))
    wf = workbench.waveform_monitor
    if sample_count:
        wf.append_batch(_emg_batch(0, sample_count))
    wf.set_focused_channel(channel)

    # Exercise clicked(bool), which is absent when calling the opening method directly.
    QTest.mouseClick(workbench.emg_popout_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert not errors
    dlg = workbench._emg_zoom_dialog
    assert dlg is not None and dlg.isVisible()
    assert dlg.monitor.focused_channel is channel
    assert dlg.monitor.sample_count == sample_count
    assert not dlg.isModal()
    assert workbench.camera_pane.isVisible()

    # Another click must show the same window, preserving its independently chosen channel.
    dlg.monitor.set_focused_channel(4)
    dlg.hide()
    QTest.mouseClick(workbench.emg_popout_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert not errors
    assert workbench._emg_zoom_dialog is dlg and dlg.isVisible()
    assert dlg.monitor.focused_channel == 4

    dlg.close()
    qapp.processEvents()
    assert workbench._emg_zoom_dialog is None
    QTest.mouseClick(workbench.emg_popout_button, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert not errors
    reopened = workbench._emg_zoom_dialog
    assert reopened is not None and reopened.isVisible()
    assert reopened.monitor.focused_channel is channel


def test_emg_gain_zoom_channel_step_double_click_and_popout(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    wf = workbench.waveform_monitor
    for i in range(3):
        wf.append_batch(_emg_batch(i * 2000, 2000, amp=120.0))
    wf._paint_if_needed()
    qapp.processEvents()

    # Amplitude gain zoom tightens/expands both all-channel and single-channel view
    assert not wf.auto_scale_button.isEnabled()
    wf.zoom_in_button.click()
    assert wf._fixed_scale is not None
    zoomed_in = wf._fixed_scale
    assert wf.auto_scale_button.isEnabled()
    wf.zoom_in_button.click()
    assert wf._fixed_scale < zoomed_in
    wf.zoom_out_button.click()
    assert wf._fixed_scale == zoomed_in
    wf.auto_scale_button.click()
    assert wf._fixed_scale is None

    # Finer time window (0.5s) stretches waveform horizontally without shrinking history
    assert wf.window_combo.findData(0.5) >= 0
    wf.window_combo.setCurrentIndex(wf.window_combo.findData(0.5))
    assert wf._visible_count() == 1000
    assert wf.sample_count == 6000

    # Double-clicking any channel row zooms into that channel; prev/next steps cleanly
    canvas = wf.canvas
    target_pos = QPoint(canvas.width() // 2, max(20, canvas.height() // 4))
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=target_pos)
    qapp.processEvents()
    assert wf.focused_channel is not None
    ch0 = wf.focused_channel
    assert wf.next_channel_button.isVisible()
    wf.next_channel_button.click()
    assert wf.focused_channel == (ch0 + 1) % wf.channels
    wf.prev_channel_button.click()
    assert wf.focused_channel == ch0

    # Left gutter single click restores all 16 channels
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(18, canvas.height() // 2))
    qapp.processEvents()
    assert wf.focused_channel is None

    # Standalone zoom window mirrors existing + live batches and syncs theme cleanly
    dlg = workbench.open_emg_zoom_dialog()
    qapp.processEvents()
    assert dlg.monitor.sample_count == wf.sample_count
    wf.append_batch(_emg_batch(6000, 2000, amp=140.0))
    qapp.processEvents()
    assert dlg.monitor.sample_count == wf.sample_count
    workbench.apply_theme("dark")
    assert dlg.monitor._theme == "dark"
    dlg.monitor.set_focused_channel(4)
    assert "CH05" in dlg.view_pill.text()
    dlg.close()
    qapp.processEvents()
    assert workbench._emg_zoom_dialog is None


def test_drawer_spinbox_text_and_arrows_do_not_overlap(
    workbench: EmgMainWindow, qapp: QApplication
) -> None:
    from PySide6.QtWidgets import QLineEdit, QStyle, QStyleOptionSpinBox

    workbench.open_drawer_section("processing")
    workbench.processing_panel.advanced_section.set_expanded(True)
    qapp.processEvents()

    spinboxes = [
        workbench.processing_panel.lowcut.spinbox,
        workbench.processing_panel.highcut.spinbox,
        workbench.processing_panel.order.spinbox,
        workbench.camera_panel.fps.spinbox,
    ]
    workbench.open_drawer_section("camera")
    qapp.processEvents()

    for sb in spinboxes:
        assert sb.width() >= 96
        line_edit = sb.findChild(QLineEdit)
        assert line_edit is not None
        opt = QStyleOptionSpinBox()
        sb.initStyleOption(opt)
        up_rect = sb.style().subControlRect(
            QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxUp, sb
        )
        assert line_edit.geometry().right() <= up_rect.left()
        assert sb.width() - line_edit.geometry().right() >= up_rect.width()
