"""S039 acceptance tests: UI-001 compact EMG header/overflow fix & UI-005 tiered quality bar."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QLabel,
    QPushButton,
    QStyle,
    QStyleOptionComboBox,
    QWidget,
)

from emg_client.config.models import AppConfig
from emg_client.emg.contracts import EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import BIT_DROPOUT_FILL, STATUS_NATIVE
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.components.emg_quality import REPEATED_WARMUP, classify_arrival_alert
from emg_client.gui.waveform import EmgWaveformMonitor


@pytest.fixture
def qapp(monkeypatch: pytest.MonkeyPatch) -> QApplication:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _dispose(widget: QWidget, app: QApplication) -> None:
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)
    app.processEvents()


def _make_sample_batches(
    n: int = 2000, sr: int = 1000,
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
    status = np.full(n, STATUS_NATIVE, dtype=np.uint8)
    status[800:900] = BIT_DROPOUT_FILL
    filt = sig * 0.85
    filt[800:900] = np.nan
    std = EmgStandardizedBatch(
        source_kind="ble",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        clock_epoch_id=0,
        sample_rate_hz=sr,
        t_stream_s=t,
        resampled_uv=sig.copy(),
        filtered_uv=filt,
        sample_status=status,
    )
    return raw, std


def _combo_fits_current_text(combo: QComboBox) -> bool:
    opt = QStyleOptionComboBox()
    combo.initStyleOption(opt)
    edit = combo.style().subControlRect(
        QStyle.ComplexControl.CC_ComboBox,
        opt,
        QStyle.SubControl.SC_ComboBoxEditField,
        combo,
    )
    text_w = combo.fontMetrics().horizontalAdvance(combo.currentText())
    return edit.width() >= text_w and combo.width() >= text_w + 18


def _assert_no_pane_overflow(pane: QWidget) -> None:
    rect = pane.rect()
    for child in pane.findChildren(QWidget):
        if not child.isVisible():
            continue
        if isinstance(child, (QPushButton, QComboBox, QCheckBox)):
            tl = child.mapTo(pane, QPoint(0, 0))
            br = child.mapTo(pane, QPoint(child.width() - 1, child.height() - 1))
            assert tl.x() >= 0, f"{child} overflows left of waveform_pane"
            assert br.x() <= rect.right(), f"{child} overflows right of waveform_pane"


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize(
    ("size", "drawer_open", "mode", "max_top_to_canvas"),
    [
        ((1380, 840), False, "continuous", 96),
        ((1280, 806), False, "continuous", 96),
        ((1280, 806), True, "continuous", 126),
        ((1280, 806), True, "emg_only", 96),
        ((1280, 720), False, "continuous", 96),
        ((960, 600), False, "continuous", 116),
    ],
)
def test_ui001_compact_header_readable_combos_and_no_axis_overflow(
    tmp_path: Path,
    qapp: QApplication,
    theme: str,
    size: tuple[int, int],
    drawer_open: bool,
    mode: str,
    max_top_to_canvas: int,
) -> None:
    cfg = AppConfig(data_root_dir=str(tmp_path / "sessions"))
    cfg.collection_mode = mode
    win = EmgMainWindow(cfg)
    win._credential_restore_active = False
    try:
        win.apply_theme(theme)
        raw, std = _make_sample_batches()
        win.waveform_monitor.append_raw_batch(raw, sample_rate_hz=1000)
        win.waveform_monitor.append_std_batch(std, warmup_samples=0)
        win.waveform_monitor.set_preview_active(True)
        win.drawer_button.setChecked(drawer_open)
        win.resize(*size)
        win.show()
        for _ in range(5):
            qapp.processEvents()

        wf = win.waveform_monitor
        canvas = wf.canvas
        canvas.repaint()
        qapp.processEvents()

        top_to_canvas = canvas.mapTo(win.waveform_pane, QPoint(0, 0)).y()
        assert top_to_canvas <= max_top_to_canvas, (
            f"{theme} {size} drawer={drawer_open} mode={mode}: top_to_canvas={top_to_canvas}px"
        )
        assert not wf.processing_label.isVisible()

        for combo in (wf.channel_combo, wf.window_combo, wf.scale_combo):
            assert combo.isVisible()
            assert _combo_fits_current_text(combo), (
                f"{combo.accessibleName()} crushed at {size} drawer={drawer_open}: "
                f"w={combo.width()}, text={combo.currentText()!r}"
            )

        _assert_no_pane_overflow(win.waveform_pane)

        if wf.width() < 640:
            assert wf.raw_layer_check.text() == "原始"
            assert wf.grid_layer_check.text() == "网格"
            assert wf.filtered_layer_check.text() == "滤波"
        else:
            assert wf.raw_layer_check.text() == "原始信号"
            assert wf.grid_layer_check.text() == "未滤波网格"
            assert wf.filtered_layer_check.text() == "滤波输出"
        assert wf.raw_layer_check.toolTip() == "原始信号（µV）。缺失处留空。"

        _x0, y0, _pw, ph = wf._plot_geometry(canvas.width(), canvas.height())
        inner_y = y0 + 3.0
        inner_h = max(24.0, ph - 6.0)
        axis_y = y0 + ph
        row_h = wf._channel_row_height(inner_h, 16)
        assert inner_y + 16 * row_h <= axis_y + 1e-6

        stop_rect = QRect(
            win.task_panel.stop_button.mapTo(win, QPoint(0, 0)),
            win.task_panel.stop_button.size(),
        )
        assert win.task_panel.stop_button.isVisible()
        assert win.rect().contains(stop_rect)
    finally:
        _dispose(win, qapp)


def test_ui001_conditional_processing_notice_states(qapp: QApplication) -> None:
    wf = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000)
    try:
        wf.resize(760, 420)
        raw, std = _make_sample_batches()
        wf.append_raw_batch(raw, sample_rate_hz=1000)
        wf.append_std_batch(std, warmup_samples=0)
        wf.show()
        qapp.processEvents()

        # Normal state: hidden while text remains populated.
        assert not wf.processing_label.isVisible()
        assert "原始信号" in wf.processing_label.text()

        # Preprocessing disabled -> visible notice.
        wf.set_preprocessing_enabled(False)
        qapp.processEvents()
        assert wf.processing_label.isVisible()
        assert "预处理已停用" in wf.processing_label.text()

        # Re-enabled -> hidden again.
        wf.set_preprocessing_enabled(True)
        qapp.processEvents()
        assert not wf.processing_label.isVisible()

        # Mixed µV + normalized filtered -> visible notice.
        wf.set_signal_normalized(True)
        qapp.processEvents()
        assert wf.processing_label.isVisible()
        wf.set_signal_normalized(False)
        qapp.processEvents()
        assert not wf.processing_label.isVisible()

        # No layers selected -> visible notice.
        wf.set_visible_layers([])
        qapp.processEvents()
        assert wf.processing_label.isVisible()
        assert wf.processing_label.text() == "请在上方选择要显示的波形。"
    finally:
        _dispose(wf, qapp)


@pytest.mark.parametrize("dpr", [1.0, 1.5, 2.0])
def test_ui001_tiny_canvas_clipping_bottom_channels_hit_test_and_hover_cache(
    qapp: QApplication, dpr: float,
) -> None:
    wf = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000)
    try:
        wf.canvas.setMinimumHeight(140)
        wf.resize(460, 260)
        raw, std = _make_sample_batches()
        wf.append_raw_batch(raw, sample_rate_hz=1000)
        wf.append_std_batch(std, warmup_samples=0)
        wf.show()
        qapp.processEvents()

        # Force tight canvas height (170 px -> inner_h = 120 px -> row_h = 7.5 px < 12 px).
        wf.canvas.setFixedSize(440, 170)
        qapp.processEvents()
        cw, ch = wf.canvas.width(), wf.canvas.height()
        x0, y0, _pw, ph = wf._plot_geometry(cw, ch)
        inner_y = y0 + 3.0
        inner_h = max(24.0, ph - 6.0)
        axis_y = y0 + ph
        row_h = wf._channel_row_height(inner_h, 16)
        assert row_h == pytest.approx(inner_h / 16.0)
        assert row_h < 12.0
        assert inner_y + 16 * row_h <= axis_y + 1e-6

        # Hit-test every channel including bottom two (CH15=14, CH16=15) and below axis.
        for idx in (0, 7, 14, 15):
            cy = inner_y + (idx + 0.5) * row_h
            in_gutter, hit_ch = wf.canvas._hit_test(x0 * 0.5, cy)
            assert in_gutter is True and hit_ch == idx
            in_plot_gutter, hit_plot_ch = wf.canvas._hit_test(x0 + 20.0, cy)
            assert in_plot_gutter is False and hit_plot_ch == idx

        # Point inside time axis below inner_y + inner_h must NOT hit CH16.
        assert wf.canvas._hit_test(x0 * 0.5, axis_y + 6.0) == (False, None)
        assert wf.canvas._hit_test(x0 + 20.0, axis_y + 6.0) == (False, None)

        # Clicking bottom two channels in gutter focuses CH15 then CH16 accurately.
        ch15_pt = QPoint(round(x0 * 0.5), round(inner_y + 14.5 * row_h))
        QTest.mouseClick(wf.canvas, Qt.MouseButton.LeftButton, pos=ch15_pt)
        assert wf.focused_channel == 14
        wf.set_focused_channel(None)
        ch16_pt = QPoint(round(x0 * 0.5), round(inner_y + 15.5 * row_h))
        QTest.mouseClick(wf.canvas, Qt.MouseButton.LeftButton, pos=ch16_pt)
        assert wf.focused_channel == 15
        wf.set_focused_channel(None)

        # Render at dpr (1.0 / 1.5 / 2.0) and verify cached hover partial refresh on CH15/CH16
        # stays within frame & never rebuilds traces or leaks into the time axis below axis_y.
        def _render_img() -> QImage:
            img = QImage(math.ceil(cw * dpr), math.ceil(ch * dpr), QImage.Format.Format_ARGB32)
            img.setDevicePixelRatio(dpr)
            img.fill(Qt.GlobalColor.transparent)
            p = QPainter(img)
            wf._draw(p, cw, ch)
            p.end()
            return img

        base_img = _render_img()
        stats_before = wf._renderer.stats()

        # Hover CH15 (14) and CH16 (15) twice to exercise both draw and cached readback tile.
        for hover_ch in (14, 15, 14, 15, None):
            wf._hovered_channel = hover_ch
            img = _render_img()
            # Axis region below axis_y + 2 must remain identical during bottom-row hover!
            axis_start_px = math.ceil((axis_y + 2.0) * dpr)
            if axis_start_px < img.height():
                base_arr = np.frombuffer(base_img.constBits(), np.uint8).reshape(
                    base_img.height(), base_img.bytesPerLine()
                )
                cur_arr = np.frombuffer(img.constBits(), np.uint8).reshape(
                    img.height(), img.bytesPerLine()
                )
                assert np.array_equal(base_arr[axis_start_px:, :], cur_arr[axis_start_px:, :])

        stats_after = wf._renderer.stats()
        assert stats_after["frame_builds"] == stats_before["frame_builds"]
        assert stats_after["trace_builds"] == stats_before["trace_builds"]
        assert stats_after["cache_hits"] >= stats_before["cache_hits"] + 5
    finally:
        _dispose(wf, qapp)


def test_ui005_tiered_quality_boundaries_dedup_diagnostics_and_collapsible_summary(
    tmp_path: Path, qapp: QApplication,
) -> None:
    win = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path / "sessions")))
    win._credential_restore_active = False
    try:
        win.resize(1280, 806)
        win.show()
        qapp.processEvents()
        q = win.emg_quality

        # Strict DEC-006 boundaries: 95%, exact 90%, 89.9%, 85%, exact 80%, 79.9%, 68%, 200/200.1ms
        cases = [
            (950.0, 0.0, "positive"),
            (900.0, 0.0, "positive"),
            (899.0, 0.0, "warning"),
            (850.0, 0.0, "warning"),
            (800.0, 0.0, "warning"),
            (799.0, 0.0, "danger"),
            (680.0, 0.0, "danger"),
            (950.0, 200.0, "positive"),
            (950.0, 200.1, "danger"),
            (None, 200.1, "danger"),
        ]
        for rate_hz, gap_ms, expected_tone in cases:
            ratio = None if rate_hz is None else rate_hz / 1000.0
            assert classify_arrival_alert(ratio, continuous_gap_ms=gap_ms) == expected_tone
            q.update_quality(
                {
                    "hardware_sample_rate_hz": 1000,
                    "target_sample_rate_hz": 1000,
                    "instant_rate_hz": rate_hz,
                    "recent_continuous_gap_ms": gap_ms,
                    "standardized_samples_written": 1000,
                    "stable_usable_seconds": 1.0,
                },
                preview=False,
                telemetry={"session_active": True},
            )
            assert q.arrival_alert_level == expected_tone
            assert q.arrival_block.property("tone") == expected_tone

        # Write drops: 0/0 neutral -> std-only warning -> raw>0 danger.
        q.update_quality(
            {"instant_rate_hz": 980.0, "standardized_samples_written": 1000},
            preview=False,
            telemetry={
                "session_active": True,
                "session_write_accounting": {"raw_write_drops": 0, "std_write_drops": 0},
            },
        )
        assert q.write_drop_block.isVisible()
        assert q.write_drop_block.property("tone") == "neutral"

        q.update_quality(
            {"instant_rate_hz": 980.0, "standardized_samples_written": 1000},
            preview=False,
            telemetry={
                "session_active": True,
                "session_write_accounting": {"raw_write_drops": 0, "std_write_drops": 3},
            },
        )
        assert q.write_drop_block.property("tone") == "warning"

        # Combined danger: 68% arrival + raw drops >0 + repeated warmup (deduplicated) + ADC rail.
        q.update_quality(
            {
                "hardware_sample_rate_hz": 1000,
                "target_sample_rate_hz": 1000,
                "instant_rate_hz": 680.0,
                "standardized_samples_written": 2000,
                "stable_usable_seconds": 0.0,
                "repeated_warmup_no_stable": True,
                "adc_rail_hit_samples": 142,
                "all_channel_rail_runs": 2,
                "preprocessing_enabled": True,
            },
            preview=False,
            telemetry={
                "session_active": True,
                "session_write_accounting": {"raw_write_drops": 6, "std_write_drops": 2},
            },
            wall_elapsed_sec=2.0,
        )
        qapp.processEvents()
        assert q.arrival_block.property("tone") == "danger"
        assert q.write_drop_block.property("tone") == "danger"
        assert q.stability_block.property("tone") == "warning"
        assert q.rail_block.isVisible() and q.rail_block.property("tone") == "danger"
        assert q.repeated_warmup_active and not q.repeated_warmup_label.isHidden()

        # Verify repeated warmup sentence is NOT duplicated in visible labels!
        visible_warmup_labels = [
            lbl
            for lbl in q.findChildren(QLabel)
            if lbl.isVisible() and REPEATED_WARMUP in lbl.text()
        ]
        assert len(visible_warmup_labels) == 1
        assert REPEATED_WARMUP in q.text()
        assert "写队列丢样 原始 6 点 / 标准 2 行" in q.text()
        assert "ADC 触端异常（142 点 / 全通道 2 段）" in q.text()

        # Rail warning tone when rail_hits > 0 and all_channel_rail_runs == 0.
        q.update_quality(
            {
                "instant_rate_hz": 960.0,
                "standardized_samples_written": 1000,
                "adc_rail_hit_samples": 5,
                "all_channel_rail_runs": 0,
            },
            preview=False,
            telemetry={"session_active": True},
        )
        assert q.rail_block.isVisible() and q.rail_block.property("tone") == "warning"

        # Clicking arrival_block or rail_block opens BLE diagnostics section.
        assert win.drawer.isHidden()
        QTest.mouseClick(q.arrival_block, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert win.drawer.isVisible()
        assert win.ble_panel.expanded and win.ble_panel.diagnostics_section.expanded

        win.drawer_button.setChecked(False)
        win.ble_panel.diagnostics_section.set_expanded(False)
        qapp.processEvents()
        assert win.drawer.isHidden()
        QTest.mouseClick(q.rail_block, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert win.drawer.isVisible()
        assert win.ble_panel.expanded and win.ble_panel.diagnostics_section.expanded

        # Narrow 960x600: every visible metric block stays cleanly within emg_quality bounds.
        win.drawer_button.setChecked(False)
        win.resize(960, 600)
        for _ in range(4):
            qapp.processEvents()
        for blk in (
            q.stage_block,
            q.arrival_block,
            q.coverage_block,
            q.stability_block,
            q.rail_block,
        ):
            if blk.isVisible():
                r = QRect(blk.mapTo(q, QPoint(0, 0)), blk.size())
                assert q.rect().contains(r), f"{blk} clipped inside emg_quality at 960x600"

        # MON-11 collapsible last-session summary: persists across preview, collapses & re-expands.
        save_line = "已保存在本机。可在“实验数据”页上传。 · 实写 120.0s · 缺口 0.00%"
        q.set_last_session_summary(save_line, tone="neutral")
        qapp.processEvents()
        assert q.last_session_bar.isVisible() and q.last_session_label.isVisible()
        assert not q.last_session_expand_button.isVisible()
        assert save_line in q.last_session_label.text()
        expanded_h = q.height()

        # Resumed preview must never wipe or collapse MON-11.
        q.set_config(win.config.emg, preview=True)
        q.update_quality(
            {"instant_rate_hz": 995.0, "standardized_samples_written": 500}, preview=True
        )
        qapp.processEvents()
        assert q.last_session_bar.isVisible() and save_line in q.last_session_label.text()

        # Manual collapse hides row, frees height, shows compact trigger pill.
        q.last_session_collapse_button.click()
        for _ in range(4):
            qapp.processEvents()
        assert q.last_session_collapsed is True
        assert q.last_session_bar.isHidden()
        assert q.last_session_expand_button.isVisible()
        assert save_line in q.last_session_label.text()
        assert q.height() < expanded_h

        # Manual re-expand restores full row.
        q.last_session_expand_button.click()
        for _ in range(4):
            qapp.processEvents()
        assert q.last_session_collapsed is False
        assert q.last_session_bar.isVisible()
        assert q.last_session_expand_button.isHidden()

        # Collapse again, then next session stop auto-expands with the new summary!
        q.last_session_collapse_button.click()
        qapp.processEvents()
        assert q.last_session_collapsed is True
        next_line = "已保存在本机。仅采集肌电模式暂不支持上传。 · 实写 60.0s"
        q.set_last_session_summary(next_line, tone="neutral")
        qapp.processEvents()
        assert q.last_session_collapsed is False
        assert q.last_session_bar.isVisible()
        assert next_line in q.last_session_label.text()
    finally:
        _dispose(win, qapp)
