"""S042 acceptance tests: UI-006 adaptive drawer/sync/focus & UI-007 session summary/tags."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea, QSizePolicy, QWidget

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import SharedMemoryPreviewHeader
from emg_client.emg.contracts import EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import STATUS_NATIVE
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.components import MetricBadge, StatusPill
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.storage.sqlite_repo import LocalSessionRecord, SessionLedger
from tests.gui_wait import wait_panel


@pytest.fixture
def qapp(monkeypatch: pytest.MonkeyPatch) -> QApplication:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _dispose(widget: QWidget, app: QApplication) -> None:
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)
    app.processEvents()


def _pump(app: QApplication, count: int = 4) -> None:
    for _ in range(count):
        app.processEvents()


def _make_sample_batches(
    n: int = 1000, sr: int = 1000,
) -> tuple[EmgBatch, EmgStandardizedBatch]:
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * 40.0 * t)[:, None] * np.linspace(30.0, 120.0, 16)[None, :]
    raw = EmgBatch(
        source_kind="ble",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        t_host_mono_ns=(1_000_000_000 + (t * 1e9).astype(np.int64)),
        t_device_s=t,
        raw_uv=sig,
        filtered_uv=None,
        slot_nums=np.arange(n, dtype=np.int64),
        t_stream_s=t,
    )
    std = EmgStandardizedBatch(
        source_kind="ble",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        clock_epoch_id=0,
        sample_rate_hz=sr,
        t_stream_s=t,
        resampled_uv=sig.copy(),
        filtered_uv=sig * 0.8,
        sample_status=np.full(n, STATUS_NATIVE, dtype=np.uint8),
    )
    return raw, std


def _make_session_zip(
    root: Path,
    session_id: str,
    *,
    mode: str = "continuous",
    emg_source: str = "ble",
    vision_source: str = "opencv",
    quality_state: str | None = "TRACKED",
    is_simulated: bool = False,
) -> Path:
    path = root / f"{session_id}.zip"
    manifest = {
        "schema": "emg-session-bundle",
        "schema_version": "1.2",
        "file_format": "emg_session_bundle_v1",
        "session_id": session_id,
        "mode": mode,
        "task": "free",
        "subject_id": "S01",
        "sample_rate_hz": 1000,
        "rate_hint_fps": 30.0,
        "emg_source_kind": emg_source,
        "vision_source_kind": "disabled" if mode == "emg_only" else vision_source,
        "is_simulated_session": is_simulated,
        "created_utc": "2026-12-26T01:00:00Z",
    }
    quality: dict[str, object] = {
        "schema_version": "1.2",
        "source_kind": emg_source,
        "emg_source_kind": emg_source,
        "vision_source_kind": "disabled" if mode == "emg_only" else vision_source,
        "is_simulated_session": is_simulated,
    }
    if quality_state is not None:
        quality["vision_diagnostics"] = {
            "source_kind": "disabled" if mode == "emg_only" else vision_source,
            "latest_quality_state": quality_state,
        }
    with ZipFile(path, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("quality.json", json.dumps(quality))
    return path


def test_ui006_mode_adaptive_drawer_docking_and_esc_dismiss(
    tmp_path: Path, qapp: QApplication,
) -> None:
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.collection_mode = "continuous"
    win = EmgMainWindow(cfg)
    win._credential_restore_active = False
    try:
        raw, std = _make_sample_batches()
        win.waveform_monitor.append_raw_batch(raw, sample_rate_hz=1000)
        win.waveform_monitor.append_std_batch(std, warmup_samples=0)

        # 1380x840 dual-monitor (>= 1360) stays docked side by side.
        win.resize(1380, 840)
        win.show()
        win.drawer_button.setChecked(True)
        _pump(qapp, 5)
        assert win.drawer.isVisible()
        assert win._drawer_overlay is False
        assert win.drawer.property("overlay") is False
        # Docked drawer is not dismissed by Escape.
        QTest.keyClick(win.drawer, Qt.Key.Key_Escape)
        _pump(qapp, 3)
        assert win.drawer.isVisible()

        # 1280x806 dual-monitor (< 1360) switches to overlay without squeezing EMG.
        win.resize(1280, 806)
        _pump(qapp, 5)
        assert win.drawer.isVisible()
        assert win._drawer_overlay is True
        assert win.drawer.property("overlay") is True
        assert win.waveform_pane.width() >= 700
        assert win.task_panel.stop_button.isVisible()

        # Switching to emg_only at 1280x806 (>= 1060) docks immediately & stays visible.
        win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("emg_only"))
        _pump(qapp, 5)
        assert win.drawer.isVisible()
        assert win._drawer_overlay is False
        assert win.waveform_pane.width() >= 860

        # Narrowing emg_only to 960x600 (< 1060) switches back to overlay.
        win.resize(960, 600)
        _pump(qapp, 5)
        assert win.drawer.isVisible()
        assert win._drawer_overlay is True

        # Focusing a single monitor in continuous mode at 1280x806 (>= 1060) docks cleanly.
        win.resize(1280, 806)
        win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("continuous"))
        _pump(qapp, 5)
        assert win._drawer_overlay is True
        win.emg_focus_button.click()
        _pump(qapp, 5)
        assert win.drawer.isVisible()
        assert win._drawer_overlay is False
        win.emg_focus_button.click()
        _pump(qapp, 5)
        assert win.drawer.isVisible()
        assert win._drawer_overlay is True

        # 1280x720 dual-monitor is also overlay.
        win.resize(1280, 720)
        _pump(qapp, 5)
        assert win._drawer_overlay is True

        # When waveform canvas is frozen, first Esc unfreezes canvas, second Esc closes overlay.
        win.waveform_monitor.set_freeze_locked(True)
        win.waveform_monitor.canvas.setFocus()
        QTest.keyClick(win.waveform_monitor.canvas, Qt.Key.Key_Escape)
        _pump(qapp, 3)
        assert not win.waveform_monitor.is_frozen
        assert win.drawer.isVisible()
        QTest.keyClick(win.waveform_monitor.canvas, Qt.Key.Key_Escape)
        _pump(qapp, 3)
        assert win.drawer.isHidden()
        assert not win.drawer_button.isChecked()

        # Re-open overlay and dismiss directly from inside drawer via Escape.
        win.open_drawer_section("ble")
        _pump(qapp, 4)
        assert win._drawer_overlay is True and win.drawer.isVisible()
        QTest.keyClick(win.drawer, Qt.Key.Key_Escape)
        _pump(qapp, 3)
        assert win.drawer.isHidden()
        assert not win.drawer_button.isChecked()
    finally:
        _dispose(win, qapp)


def test_ui006_emg_only_drawer_fallback_and_manual_accordion_tab_sync(
    tmp_path: Path, qapp: QApplication,
) -> None:
    win = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path / "sessions")))
    win._credential_restore_active = False
    try:
        win.resize(1280, 806)
        win.show()
        _pump(qapp, 4)

        # Open camera tab, then switch to emg_only -> lands on ble tab with ble expanded.
        win.open_drawer_section("camera")
        _pump(qapp, 3)
        assert win._drawer_tabs["camera"].isChecked() and win.camera_panel.expanded
        win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("emg_only"))
        _pump(qapp, 4)
        assert win._drawer_tabs["camera"].isHidden()
        assert win._drawer_tabs["motion"].isHidden()
        assert win._drawer_tabs["ble"].isChecked()
        assert win.ble_panel.expanded
        assert not win.processing_panel.expanded
        assert not win.task_panel.expanded

        # Open motion tab in discrete, close drawer, then switch to emg_only -> stays closed,
        # but internally falls back to ble so reopening shows ble instead of empty drawer.
        win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("discrete"))
        win.open_drawer_section("motion")
        win.drawer_button.setChecked(False)
        _pump(qapp, 3)
        win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("emg_only"))
        _pump(qapp, 3)
        assert win.drawer.isHidden()
        assert win._drawer_tabs["ble"].isChecked() and win.ble_panel.expanded

        # Stay on visible task tab when switching to emg_only.
        win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("continuous"))
        win.open_drawer_section("task")
        _pump(qapp, 3)
        win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("emg_only"))
        _pump(qapp, 3)
        assert win._drawer_tabs["task"].isChecked() and win.task_panel.expanded

        # Manual accordion expand synchronizes top drawer tab highlight without collapsing peers.
        win.task_panel.mode.setCurrentIndex(win.task_panel.mode.findData("continuous"))
        win.open_drawer_section("ble")
        _pump(qapp, 3)
        assert win._drawer_tabs["ble"].isChecked()
        assert not win._drawer_tabs["processing"].isChecked()
        win.processing_panel.toggle.click()
        _pump(qapp, 3)
        assert win.processing_panel.expanded and win.ble_panel.expanded
        assert win._drawer_tabs["processing"].isChecked()
        assert not win._drawer_tabs["ble"].isChecked()
        # Collapsing processing falls tab highlight back to remaining expanded section (ble).
        win.processing_panel.toggle.click()
        _pump(qapp, 3)
        assert not win.processing_panel.expanded and win.ble_panel.expanded
        assert win._drawer_tabs["ble"].isChecked()
    finally:
        _dispose(win, qapp)


def test_ui006_camera_label_page_drawer_hiding_and_badge_keyboard_activation(
    tmp_path: Path, qapp: QApplication,
) -> None:
    win = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path / "sessions")))
    win._credential_restore_active = False
    try:
        win.resize(1280, 806)
        win.show()
        _pump(qapp, 4)

        # camera_res_label: no double "预览", Ignored horizontal policy, rich tooltip.
        assert win.camera_res_label.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
        win.camera_monitor.clear_preview()
        win.camera_monitor.set_camera_state("waiting_frame")
        win._update_camera_res_label()
        assert win.camera_res_label.text() == "采集 1920×1080 · 等待首帧"
        assert win.camera_res_label.text().count("预览") == 0
        assert "1920×1080" in win.camera_res_label.toolTip()

        scaled = np.zeros((360, 640, 3), dtype=np.uint8)
        win.camera_monitor.set_preview_frame(
            scaled, SharedMemoryPreviewHeader(0, 1, 1_000_000_000, 640, 360, 3, scaled.nbytes)
        )
        win._update_camera_res_label(640, 360)
        assert win.camera_res_label.text() == "采集 1920×1080（预览 640×360）· 预览中"
        assert "640×360" in win.camera_res_label.toolTip()

        win.camera_monitor.set_camera_state("streaming")
        win._update_camera_res_label(640, 360)
        assert win.camera_res_label.text() == "采集 1920×1080（预览 640×360）· 采集中"

        full = np.zeros((1080, 1920, 3), dtype=np.uint8)
        win.camera_monitor.set_preview_frame(
            full, SharedMemoryPreviewHeader(0, 2, 2_000_000_000, 1920, 1080, 3, full.nbytes)
        )
        win.camera_monitor.set_camera_state("ready")
        win._update_camera_res_label(1920, 1080)
        assert win.camera_res_label.text() == "采集 1920×1080 · 预览中"
        assert "未缩放" in win.camera_res_label.toolTip()

        # Data page hides drawer_button & blocks Ctrl+Shift+D; returning restores button.
        win.drawer_button.setChecked(False)
        win._select_page(1)
        _pump(qapp, 4)
        assert not win.drawer_button.isVisible()
        assert not win._drawer_shortcut.isEnabled()
        win._drawer_shortcut.activated.emit()
        _pump(qapp, 2)
        assert not win.drawer_button.isChecked()
        win._select_page(0)
        _pump(qapp, 4)
        assert win.drawer_button.isVisible()
        assert win._drawer_shortcut.isEnabled()

        # Clickable StatusPill & MetricBadge use TabFocus and activate on Enter/Space.
        for badge in (
            win.source_badge,
            win.emg_badge,
            win.vision_badge,
            win.emg_quality.arrival_block,
        ):
            assert isinstance(badge, (StatusPill, MetricBadge))
            assert badge.focusPolicy() == Qt.FocusPolicy.TabFocus
        assert win.session_badge.focusPolicy() == Qt.FocusPolicy.NoFocus

        win.drawer_button.setChecked(False)
        win.source_badge.setFocus()
        QTest.keyClick(win.source_badge, Qt.Key.Key_Return)
        _pump(qapp, 3)
        assert win.drawer.isVisible() and win.ble_panel.expanded

        win.drawer_button.setChecked(False)
        win.vision_badge.setFocus()
        QTest.keyClick(win.vision_badge, Qt.Key.Key_Space)
        _pump(qapp, 3)
        assert win.drawer.isVisible() and win.camera_panel.expanded

        win.drawer_button.setChecked(False)
        win.ble_panel.diagnostics_section.set_expanded(False)
        win.emg_badge.setFocus()
        QTest.keyClick(win.emg_badge, Qt.Key.Key_Enter)
        _pump(qapp, 3)
        assert win.drawer.isVisible() and win.ble_panel.diagnostics_section.expanded

        # Stylesheet defines explicit focus & hover feedback for clickable pills and overlay drawer.
        qss = win.styleSheet()
        assert 'QLabel[role="metric"][clickable="true"]:focus' in qss
        assert 'QFrame#parameterDrawer[overlay="true"]' in qss
    finally:
        _dispose(win, qapp)


@pytest.mark.parametrize("emg_only_quality", [None, "unknown"])
def test_ui007_emg_only_summary_quality_i18n_filter_and_wrapping_tags(
    tmp_path: Path, qapp: QApplication, emg_only_quality: str | None,
) -> None:
    data_root = tmp_path / "sessions"
    data_root.mkdir()
    z_emg = _make_session_zip(
        data_root, "sess_emg_only", mode="emg_only", quality_state=emg_only_quality,
    )
    z_tracked = _make_session_zip(
        data_root, "sess_tracked", mode="continuous", emg_source="ble", quality_state="TRACKED"
    )
    z_weak = _make_session_zip(
        data_root,
        "sess_weak_hybrid",
        mode="discrete",
        emg_source="ble",
        vision_source="synthetic",
        quality_state="WEAK",
        is_simulated=True,
    )
    z_nohand = _make_session_zip(
        data_root,
        "sess_nohand_mock",
        mode="continuous",
        emg_source="mock",
        vision_source="opencv",
        quality_state="NO_HAND",
        is_simulated=True,
    )

    ledger = SessionLedger(data_root)
    for zp in (z_emg, z_tracked, z_weak, z_nohand):
        ledger.register_bundle(zp)
    ledger.set_tags(
        "sess_emg_only",
        {
            "cohort": "pilot_2026",
            "electrode": "dry_16ch",
            "posture": "seated_rest",
            "session_group": "baseline_v122",
            "operator": "lab_member_a",
            "impedance": "verified_ok",
        },
    )

    cfg = AppConfig(data_root_dir=str(data_root))
    panel = SessionManagementPanel(cfg)
    try:
        panel.resize(1280, 806)
        panel.show()
        panel.refresh(discover=False)
        wait_panel(panel)
        assert panel.table_model.rowCount() == 4

        # Preserve UI-009 account controls untouched.
        assert panel.account_pill is not None
        assert panel.account_toggle is not None

        # quality_filter uses Chinese labels while keeping exact SQLite itemData codes.
        items = [
            (panel.quality_filter.itemText(i), panel.quality_filter.itemData(i))
            for i in range(panel.quality_filter.count())
        ]
        assert items == [
            ("全部质量", "all"),
            ("已追踪", "TRACKED"),
            ("追踪较弱", "WEAK"),
            ("未检出手部", "NO_HAND"),
            ("无视觉/未知", "unknown"),
        ]

        # SQLite filter queries still match underlying quality codes accurately.
        for code, expected_sid in (
            ("TRACKED", "sess_tracked"),
            ("WEAK", "sess_weak_hybrid"),
            ("NO_HAND", "sess_nohand_mock"),
            ("unknown", "sess_emg_only"),
        ):
            panel.quality_filter.setCurrentIndex(panel.quality_filter.findData(code))
            assert panel._filter_snapshot()["quality_state"] == code
            wait_panel(panel)
            expected_ids = [r.session_id for r in ledger.list_sessions(quality_state=code)]
            assert expected_ids == [expected_sid]
            assert [r.session_id for r in panel.table_model.records] == expected_ids
        panel.quality_filter.setCurrentIndex(panel.quality_filter.findData("all"))
        wait_panel(panel)
        assert panel.table_model.rowCount() == 4

        # Table quality column shows localized Chinese text and preserves raw code in tooltip.
        expected_table = {
            "sess_emg_only": ("无视觉（仅肌电）", "unknown"),
            "sess_tracked": ("已追踪", "TRACKED"),
            "sess_weak_hybrid": ("追踪较弱", "WEAK"),
            "sess_nohand_mock": ("未检出手部", "NO_HAND"),
        }
        for sid, (label, raw_code) in expected_table.items():
            row = panel.table_model.row_for_session(sid)
            idx = panel.table_model.index(row, panel.table_model.QUALITY_COLUMN)
            assert panel.table_model.data(idx, Qt.ItemDataRole.DisplayRole) == label
            assert raw_code in panel.table_model.data(idx, Qt.ItemDataRole.ToolTipRole)

        # Inspector summary accurately renders emg_only, continuous, discrete, and hybrid sources.
        emg_rec = LocalSessionRecord(
            session_id="emg_only_probe",
            bundle_path="/tmp/test.zip",
            mode="emg_only",
            subject_id="S01",
            hand_side="right",
            task="free",
            sample_rate_hz=1000,
            rate_hint_fps=30.0,
            source_kind="ble",
            quality={"overall_state": "unknown"},
            size_bytes=123456,
            sha256="a" * 64,
        )
        panel.inspector.show_record(emg_rec)
        assert panel.inspector.summary_mode_label.text() == "仅采集肌电（仅本地）"
        assert "蓝牙腕带" in panel.inspector.summary_source_label.text()
        assert "无视觉链路" in panel.inspector.summary_source_label.text()
        assert "视觉 30" not in panel.inspector.summary_source_label.text()
        assert panel.inspector.selected_quality_pill.text() == "无视觉（仅肌电）"
        assert "unknown" in panel.inspector.selected_quality_pill.toolTip()

        panel.inspector.show_record(panel._records["sess_tracked"])
        assert panel.inspector.summary_mode_label.text() == "连续采集"
        assert (
            panel.inspector.summary_source_label.text()
            == "蓝牙腕带 · EMG 1000 Hz · 视觉 30 FPS"
        )
        assert panel.inspector.selected_quality_pill.text() == "已追踪"
        assert panel.inspector.selected_quality_pill.property("tone") == "positive"

        panel.inspector.show_record(panel._records["sess_weak_hybrid"])
        assert panel.inspector.summary_mode_label.text() == "离散手势"
        assert "模拟视觉" in panel.inspector.summary_source_label.text()
        assert panel.inspector.selected_quality_pill.text() == "追踪较弱"
        assert panel.inspector.selected_quality_pill.property("tone") == "warning"

        panel.inspector.show_record(panel._records["sess_nohand_mock"])
        assert "Mock 模拟" in panel.inspector.summary_source_label.text()
        assert panel.inspector.selected_quality_pill.text() == "未检出手部"
        assert panel.inspector.selected_quality_pill.property("tone") == "danger"

        # 6 tags wrap cleanly without horizontal scrollbar or viewport overflow.
        emg_row = panel.table_model.row_for_session("sess_emg_only")
        panel.table.selectRow(emg_row)
        _pump(qapp, 4)
        inspector_scroll = panel.splitter.widget(1)
        assert isinstance(inspector_scroll, QScrollArea)

        for size in ((1280, 806), (960, 600)):
            panel.resize(*size)
            _pump(qapp, 6)
            chips = [
                btn for btn in panel.tags_container.findChildren(QPushButton) if btn.isVisible()
            ]
            assert len(chips) == 6
            rows_y = {chip.y() for chip in chips}
            assert len(rows_y) >= 2
            assert inspector_scroll.horizontalScrollBar().maximum() == 0
            vp = inspector_scroll.viewport()
            for chip in chips:
                right_x = chip.mapTo(vp, QPoint(chip.width() - 1, 0)).x()
                assert right_x <= vp.width(), f"{chip.text()} overflowed viewport at {size}"
    finally:
        panel.shutdown()
        ledger.close()
        _dispose(panel, qapp)
