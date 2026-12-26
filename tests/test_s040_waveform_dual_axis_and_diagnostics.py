"""S040 acceptance tests: UI-002 dual Y-axis & unit-aware scale; UI-003 per-channel scale,
channel rail/outlier markers, static vertical time grid, and theme/zoom palette consistency.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter
from PySide6.QtWidgets import QApplication, QWidget

from emg_client.emg.contracts import EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import STATUS_NATIVE
from emg_client.gui.app import EmgZoomDialog
from emg_client.gui.waveform import EmgWaveformMonitor, _time_axis_tick_count


@pytest.fixture
def qapp(monkeypatch: pytest.MonkeyPatch) -> QApplication:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _dispose(widget: QWidget, app: QApplication) -> None:
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)
    app.processEvents()


def _render_canvas(wf: EmgWaveformMonitor) -> QImage:
    w, h = wf.canvas.width(), wf.canvas.height()
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    wf._draw(painter, w, h)
    painter.end()
    return img


def _trace_span_ratio(
    wf: EmgWaveformMonitor,
    row_index: int,
    row_count: int,
    target_color: QColor | None = None,
    color_tol: int = 36,
) -> float:
    w, h = wf.canvas.width(), wf.canvas.height()
    x0, y0, pw, ph = wf._plot_geometry(w, h)
    inner_y = y0 + 3.0
    inner_h = max(24.0, ph - 6.0)
    row_h = wf._channel_row_height(inner_h, row_count)
    top = inner_y + row_index * row_h
    bottom = top + row_h
    trace_img = wf._renderer._layers["trace"].toImage().convertToFormat(
        QImage.Format.Format_RGBA8888
    )
    arr = np.frombuffer(trace_img.constBits(), np.uint8).reshape(
        trace_img.height(), trace_img.width(), 4
    )
    sub = arr[
        max(0, int(math.floor(top))):min(arr.shape[0], int(math.ceil(bottom))),
        max(0, int(math.ceil(x0 + 4))):min(arr.shape[1], int(math.floor(x0 + pw - 4))),
    ]
    mask = sub[:, :, 3] > 20
    if target_color is not None:
        rgb = sub[:, :, :3].astype(np.int16)
        mask = (
            mask
            & (np.abs(rgb[:, :, 0] - target_color.red()) <= color_tol)
            & (np.abs(rgb[:, :, 1] - target_color.green()) <= color_tol)
            & (np.abs(rgb[:, :, 2] - target_color.blue()) <= color_tol)
        )
    ys = np.flatnonzero(mask.any(axis=1))
    if not ys.size:
        return 0.0
    span_px = float(ys[-1] - ys[0] + 1)
    eff_h = max(1.0, row_h * (0.84 if row_count == 1 else 0.78))
    return span_px / eff_h


def _make_dual_batches(
    n: int = 1600,
    sr: int = 1000,
    *,
    raw_fn=None,
    filt_fn=None,
    output_unit: str = "uV",
) -> tuple[EmgBatch, EmgStandardizedBatch]:
    t = np.arange(n, dtype=np.float64) / sr
    if raw_fn is None:
        raw = np.column_stack(
            [500.0 * np.sin(2.0 * np.pi * (8.0 + ch) * t) for ch in range(16)]
        )
    else:
        raw = raw_fn(t)
    if filt_fn is None:
        filt = np.column_stack(
            [1.0 * np.cos(2.0 * np.pi * (12.0 + ch) * t) for ch in range(16)]
        )
    else:
        filt = filt_fn(t)
    raw_batch = EmgBatch(
        source_kind="ble",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        t_host_mono_ns=(1_000_000_000 + (t * 1e9).astype(np.int64)),
        t_device_s=t,
        raw_uv=raw,
        filtered_uv=None,
        slot_nums=np.arange(n, dtype=np.int64),
        t_stream_s=t,
    )
    std_batch = EmgStandardizedBatch(
        source_kind="ble",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        clock_epoch_id=0,
        sample_rate_hz=sr,
        t_stream_s=t,
        resampled_uv=raw.copy(),
        filtered_uv=filt,
        sample_status=np.full(n, STATUS_NATIVE, dtype=np.uint8),
        output_unit=output_unit,
        voltage_scale_to_v=None if output_unit == "dimensionless" else 1e-6,
    )
    return raw_batch, std_batch


def _color_distance(c1: QColor, c2: QColor) -> tuple[float, float]:
    dr = c1.red() - c2.red()
    dg = c1.green() - c2.green()
    db = c1.blue() - c2.blue()
    rmean = 0.5 * (c1.red() + c2.red())
    redmean = math.sqrt(
        (2.0 + rmean / 256.0) * dr * dr
        + 4.0 * dg * dg
        + (2.0 + (255.0 - rmean) / 256.0) * db * db
    )
    h1, h2 = c1.hsvHue(), c2.hsvHue()
    hue_diff = min(abs(h1 - h2), 360 - abs(h1 - h2)) if (h1 >= 0 and h2 >= 0) else 0.0
    return redmean, float(hue_diff)


def test_ui002_mixed_normalized_and_uv_dual_axes_16ch_1ch_and_overlay(qapp: QApplication) -> None:
    wf = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000, history_seconds=2.0)
    try:
        wf.resize(820, 560)
        raw_b, std_b = _make_dual_batches(output_unit="dimensionless")
        wf.append_raw_batch(raw_b, sample_rate_hz=1000)
        wf.append_std_batch(std_b, warmup_samples=0)
        wf.set_signal_normalized(True)
        wf.set_visible_layers(("raw_arrival", "filtered"))
        wf.show()
        qapp.processEvents()

        # Dual units honestly reported; not collapsed to single "µV".
        assert wf.is_mixed_units is True
        assert wf.primary_unit == "µV"
        assert wf.secondary_unit == "无量纲"
        assert wf.current_unit == "µV / 无量纲"
        assert "µV" in wf.scale_label.text() and "无量纲" in wf.scale_label.text()
        assert wf.processing_label.isVisible()
        assert "无量纲" in wf.processing_label.text()

        # Primary (µV) and secondary (dimensionless) bounds are independent.
        p_lo, p_hi = wf.display_y_bounds(0)
        s_lo, s_hi = wf.display_y_bounds(0, layer="filtered")
        assert p_hi >= 400.0 and p_lo <= -400.0
        assert 0.8 <= s_hi <= 2.0 and -2.0 <= s_lo <= -0.8
        assert wf.secondary_y_bounds(0) == (s_lo, s_hi)

        # 16-channel overview: normalized filtered trace spans >= 20% of effective row height.
        _render_canvas(wf)
        filt_ratio_16 = _trace_span_ratio(wf, 0, 16, wf._layer_color("filtered"))
        raw_ratio_16 = _trace_span_ratio(wf, 0, 16, wf._layer_color("raw_arrival"))
        assert filt_ratio_16 >= 0.60, f"16ch filtered crushed: {filt_ratio_16}"
        assert raw_ratio_16 >= 0.60, f"16ch raw crushed: {raw_ratio_16}"

        # Single-channel focused view: right-side dimensionless Y-axis ticks drawn + >= 20% span.
        wf.set_focused_channel(0)
        qapp.processEvents()
        img_1ch = _render_canvas(wf)
        filt_ratio_1 = _trace_span_ratio(wf, 0, 1, wf._layer_color("filtered"))
        assert filt_ratio_1 >= 0.80, f"1ch filtered crushed: {filt_ratio_1}"
        x0, y0, pw, ph = wf._plot_geometry(wf.canvas.width(), wf.canvas.height())
        right_start = int(math.ceil(x0 + pw + 2))
        bg = img_1ch.pixelColor(2, 2)
        right_ink = sum(
            1
            for x in range(right_start, img_1ch.width() - 1)
            for y in range(int(y0), int(y0 + ph))
            if img_1ch.pixelColor(x, y) != bg
        )
        assert right_ink >= 30, f"missing right-hand dimensionless Y ticks (ink={right_ink})"

        # Verify cached vs direct fallback parity across plot, left gutter, hover & right Y-axis.
        font = QFont(wf.font())
        font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
        wf.setFont(font)
        wf.set_focused_channel(None)
        wf.set_visible_channels((0, 1, 2, 3))
        for layout in ("stacked", "overlay"):
            wf.set_compare_layout(layout)
            wf._hovered_channel = 1 if layout == "stacked" else None
            wf._renderer.cache_limit_bytes = 64 * 1024 * 1024
            cached_img = _render_canvas(wf)
            wf._renderer.cache_limit_bytes = 1
            direct_img = _render_canvas(wf)
            wf._renderer.cache_limit_bytes = 64 * 1024 * 1024
            c_arr = np.frombuffer(cached_img.constBits(), np.uint8).reshape(
                cached_img.height(), cached_img.bytesPerLine() // 4, 4
            )[20:, :, :].astype(int)
            d_arr = np.frombuffer(direct_img.constBits(), np.uint8).reshape(
                direct_img.height(), direct_img.bytesPerLine() // 4, 4
            )[20:, :, :].astype(int)
            assert np.abs(c_arr - d_arr).max() <= 2
    finally:
        _dispose(wf, qapp)


def test_ui002_scale_combo_filters_by_unit_and_avoids_cross_unit_leak(qapp: QApplication) -> None:
    wf = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000, history_seconds=2.0)
    try:
        wf.resize(760, 460)
        raw_b, std_b = _make_dual_batches(output_unit="uV")
        wf.append_raw_batch(raw_b, sample_rate_hz=1000)
        wf.append_std_batch(std_b, warmup_samples=0)
        wf.show()
        qapp.processEvents()

        # µV mode lists only 自动幅度 + µV steps.
        uv_items = [wf.scale_combo.itemText(i) for i in range(wf.scale_combo.count())]
        assert uv_items[0] == "自动幅度"
        assert all("µV" in item for item in uv_items[1:])
        assert all("无量纲" not in item and "归一化" not in item for item in uv_items)

        # Select fixed ±500 µV, then switch to pure normalized filtered-only view.
        wf.set_fixed_scale(500.0)
        assert wf.scale_combo.currentText() == "±500 µV"

        wf.set_signal_normalized(True)
        wf.set_visible_layers(("filtered",))
        qapp.processEvents()

        assert wf.current_unit == "无量纲"
        assert "无量纲" in wf.scale_label.text()
        norm_items = [wf.scale_combo.itemText(i) for i in range(wf.scale_combo.count())]
        assert norm_items[0] == "自动幅度"
        assert all("无量纲" in item for item in norm_items[1:])
        assert all("µV" not in item for item in norm_items)
        # Must NOT carry over 500 µV into dimensionless fixed scale!
        assert wf._fixed_scale is None
        assert wf.scale_combo.currentText() == "自动幅度"

        # Choose ±2.0 无量纲, then switch back to µV (un-normalized): must NOT carry over 2.0 µV.
        wf.set_fixed_scale(2.0)
        assert wf.scale_combo.currentText() == "±2.0 无量纲"

        wf.set_signal_normalized(False)
        qapp.processEvents()
        assert wf.current_unit == "µV"
        assert wf._fixed_scale == pytest.approx(500.0)
        assert wf.scale_combo.currentText() == "±500 µV"

        # Mixed mode keeps µV presets for primary axis while secondary normalized stays auto-scaled.
        wf.set_visible_layers(("raw_arrival", "filtered"))
        wf.set_signal_normalized(True)
        qapp.processEvents()
        mixed_items = [wf.scale_combo.itemText(i) for i in range(wf.scale_combo.count())]
        assert all("µV" in item for item in mixed_items[1:])
        assert wf.display_y_bounds(0) == (-500.0, 500.0)
        s_lo, s_hi = wf.display_y_bounds(0, layer="filtered")
        assert 0.8 <= s_hi <= 2.0 and -2.0 <= s_lo <= -0.8
    finally:
        _dispose(wf, qapp)


def test_ui003_per_channel_scale_toggle_fixed_fallback_and_channel_alerts(
    qapp: QApplication,
) -> None:
    wf = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000, history_seconds=2.0)
    try:
        wf.resize(820, 580)
        rng = np.random.default_rng(11)

        def _loose_and_rail(t: np.ndarray, *, filt_scale: float = 1.0) -> np.ndarray:
            arr = np.zeros((t.size, 16), dtype=np.float64)
            for ch in range(16):
                sig = (
                    40.0 * np.sin(2.0 * np.pi * (18.0 + ch * 2.0) * t)
                    + rng.normal(0, 2.0, t.size)
                ) * filt_scale
                if ch == 3:
                    arr[:, ch] = 2500.0 + sig  # CH04 loose electrode DC offset
                elif ch == 5:
                    arr[:, ch] = sig.copy()
                    if filt_scale == 1.0:
                        arr[400:520, ch] = 6389.565  # CH06 positive ADC rail (code 65535)
                elif ch == 8:
                    arr[:, ch] = sig.copy()
                    if filt_scale == 1.0:
                        arr[800:860, ch] = -6389.76  # CH09 negative ADC rail (code 0)
                else:
                    arr[:, ch] = sig
            return arr

        raw_b, std_b = _make_dual_batches(
            raw_fn=lambda t: _loose_and_rail(t, filt_scale=1.0),
            filt_fn=lambda t: _loose_and_rail(t, filt_scale=0.9),
            output_unit="uV",
        )
        wf.append_raw_batch(raw_b, sample_rate_hz=1000)
        wf.append_std_batch(std_b, warmup_samples=0)
        wf.set_visible_layers(("raw_arrival", "filtered"))
        wf.show()
        qapp.processEvents()

        # Main workbench exposes per-channel toggle, defaulting to shared scale.
        assert wf.per_channel_scale_button.isVisible()
        assert wf.per_channel_scale_button.isEnabled()
        assert not wf.per_channel_scale_button.isChecked()
        assert wf.per_channel_scale is False

        _render_canvas(wf)
        # Channel anomalies accurately flag CH04 (outlier warning) and CH06/CH09 (rail danger).
        anomalies = wf.channel_anomalies()
        assert anomalies[3]["kind"] == "outlier" and anomalies[3]["severity"] == "warning"
        assert anomalies[5]["kind"] == "rail" and anomalies[5]["severity"] == "danger"
        assert anomalies[8]["kind"] == "rail" and anomalies[8]["severity"] == "danger"
        assert all(ch not in anomalies for ch in (0, 1, 2, 4, 6, 7, 9, 10, 15))

        # Hovering CH04 & CH06 in gutter updates tooltip with anomaly detail.
        x0, y0, _pw, ph = wf._plot_geometry(wf.canvas.width(), wf.canvas.height())
        inner_y, inner_h = y0 + 3.0, max(24.0, ph - 6.0)
        row_h = wf._channel_row_height(inner_h, 16)
        for ch, keyword in ((3, "CH04"), (5, "触端")):
            pt = QPointF(x0 * 0.5, inner_y + (ch + 0.5) * row_h)
            ev = QMouseEvent(
                QEvent.Type.MouseMove,
                pt,
                pt,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            wf.canvas.mouseMoveEvent(ev)
            assert keyword in wf.canvas.toolTip()

        # Under shared scale, CH01 is squashed by the ±7500 µV global range.
        b0_shared = wf.display_y_bounds(0)
        assert b0_shared[1] >= 2500.0
        assert _trace_span_ratio(wf, 0, 16) < 0.15

        # One-click "各道独立" expands all 13 normal channels clearly while keeping CH04 alert.
        wf.per_channel_scale_button.click()
        qapp.processEvents()
        assert wf.per_channel_scale is True
        assert wf.per_channel_scale_button.isChecked()
        assert "各道独立" in wf.scale_label.text()
        _render_canvas(wf)
        for ch in (0, 1, 2, 4, 6, 7, 9, 10, 15):
            lo, hi = wf.display_y_bounds(ch)
            assert hi <= 80.0 and lo >= -80.0
            assert _trace_span_ratio(wf, ch, 16) >= 0.55
        ch3_lo, ch3_hi = wf.display_y_bounds(3)
        assert ch3_lo > 2400.0 and ch3_hi < 2600.0

        # Selecting a fixed manual scale reverts to shared scale automatically.
        wf.set_fixed_scale(500.0)
        qapp.processEvents()
        assert wf.per_channel_scale is False
        assert not wf.per_channel_scale_button.isChecked()
        assert wf.display_y_bounds(0) == (-500.0, 500.0)
        assert wf.display_y_bounds(3) == (-500.0, 500.0)

        # Clicking "各道独立" while fixed scale is active clears fixed scale & re-enables per-ch.
        wf.per_channel_scale_button.click()
        qapp.processEvents()
        assert wf.per_channel_scale is True
        assert wf._fixed_scale is None

        # EmgZoomDialog hides redundant Row-2 per-channel button and stays bidirectionally synced.
        dlg = EmgZoomDialog(wf)
        try:
            dlg.show()
            qapp.processEvents()
            assert dlg.monitor.per_channel_scale_button.isHidden()
            assert dlg.per_ch_scale_btn.isChecked() is True
            dlg.monitor.set_fixed_scale(250.0)
            qapp.processEvents()
            assert dlg.monitor.per_channel_scale is False
            assert dlg.per_ch_scale_btn.isChecked() is False
            dlg.per_ch_scale_btn.click()
            qapp.processEvents()
            assert dlg.monitor.per_channel_scale is True
            assert dlg.monitor._fixed_scale is None
        finally:
            dlg.close()
            _dispose(dlg, qapp)
    finally:
        _dispose(wf, qapp)


def test_ui003_theme_contrast_static_vertical_grid_and_zoom_chip_colors(qapp: QApplication) -> None:
    wf = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000, history_seconds=2.0)
    try:
        wf.resize(820, 560)
        raw_b, std_b = _make_dual_batches(
            raw_fn=lambda t: np.column_stack(
                [120.0 * np.sin(2.0 * np.pi * (10.0 + ch) * t) + 20.0 for ch in range(16)]
            ),
            filt_fn=lambda t: np.column_stack(
                [100.0 * np.sin(2.0 * np.pi * (10.0 + ch) * t + 0.5) for ch in range(16)]
            ),
            output_unit="uV",
        )
        wf.append_raw_batch(raw_b, sample_rate_hz=1000)
        wf.append_std_batch(std_b, warmup_samples=0)
        wf.set_visible_layers(("raw_arrival", "unfiltered_grid", "filtered"))
        wf.show()
        qapp.processEvents()

        # 1) Both light and dark themes maintain strong hue & perceptual separation.
        for theme in ("light", "dark"):
            wf.set_theme(theme)
            c_raw = wf._layer_color("raw_arrival")
            c_grid = wf._layer_color("unfiltered_grid")
            c_filt = wf._layer_color("filtered")
            dist_rf, hue_rf = _color_distance(c_raw, c_filt)
            dist_rg, hue_rg = _color_distance(c_raw, c_grid)
            dist_gf, hue_gf = _color_distance(c_grid, c_filt)
            assert dist_rf >= 180.0 and hue_rf >= 60.0, (theme, dist_rf, hue_rf)
            assert dist_rg >= 250.0 and hue_rg >= 120.0, (theme, dist_rg, hue_rg)
            assert dist_gf >= 250.0 and hue_gf >= 100.0, (theme, dist_gf, hue_gf)

            # 2) Vertical time grid lines appear in static `guides` layer aligned with time ticks.
            wf.set_fixed_scale(250.0)
            _render_canvas(wf)
            guides_img = wf._renderer._layers["guides"].toImage().convertToFormat(
                QImage.Format.Format_RGBA8888
            )
            arr = np.frombuffer(guides_img.constBits(), np.uint8).reshape(
                guides_img.height(), guides_img.width(), 4
            )
            x0, y0, pw, ph = wf._plot_geometry(wf.canvas.width(), wf.canvas.height())
            ticks = _time_axis_tick_count(pw)
            assert ticks == 4
            for i in range(1, ticks):
                tx = round(x0 + (i / ticks) * pw)
                col = arr[int(y0 + 8):int(y0 + ph - 8), tx - 1:tx + 2, 3]
                coverage = float((col.max(axis=1) > 0).mean())
                assert coverage >= 0.25, f"{theme} missing vertical grid at tick {i} ({coverage})"

        # Verify static vertical grid stays cached when new batches arrive under fixed scale.
        before = wf._renderer.stats()
        t_next = np.arange(1600, 1640, dtype=np.float64) / 1000.0
        next_raw = EmgBatch(
            source_kind="ble",
            device_id="AA:BB:CC:DD:EE:01",
            seq_start=1600,
            t_host_mono_ns=(1_000_000_000 + (t_next * 1e9).astype(np.int64)),
            t_device_s=t_next,
            raw_uv=np.full((40, 16), 80.0, dtype=np.float64),
            filtered_uv=None,
            slot_nums=np.arange(1600, 1640, dtype=np.int64),
            t_stream_s=t_next,
        )
        wf.append_raw_batch(next_raw, sample_rate_hz=1000)
        _render_canvas(wf)
        after = wf._renderer.stats()
        assert after["static_builds"] == before["static_builds"]
        assert after["trace_builds"] == before["trace_builds"] + 1

        # 3) EmgZoomDialog 4ch stacked multi-layer vs single-layer gutter chip color consistency.
        wf.set_theme("light")
        wf.set_fixed_scale(None)
        dlg = EmgZoomDialog(wf)
        try:
            dlg.resize(1180, 740)
            dlg.show()
            dlg.set_compared_channels([0, 1, 2, 3])
            dlg.stacked_mode_btn.click()
            dlg.monitor.set_visible_layers(("raw_arrival", "filtered"))
            qapp.processEvents()

            def _chip_border_colors() -> list[str]:
                img = _render_canvas(dlg.monitor)
                _x0, y0, _pw, ph = dlg.monitor._plot_geometry(
                    dlg.monitor.canvas.width(), dlg.monitor.canvas.height()
                )
                inner_y, inner_h = y0 + 3.0, max(24.0, ph - 6.0)
                rh = dlg.monitor._channel_row_height(inner_h, 4)
                return [
                    img.pixelColor(4, int(round(inner_y + (i + 0.5) * rh))).name()
                    for i in range(4)
                ]

            # Stacked multi-layer: neutral chips (no conflicting rainbow channel colors).
            multi_borders = _chip_border_colors()
            assert len(set(multi_borders)) == 1, f"unexpected rainbow chips: {multi_borders}"

            # Stacked single-layer: rainbow channel chips matching per-channel curves.
            dlg.monitor.set_visible_layers(("filtered",))
            qapp.processEvents()
            single_borders = _chip_border_colors()
            assert len(set(single_borders)) == 4, f"expected 4 rainbow chips: {single_borders}"

            # Overlay mode: legend retains rainbow channel colors.
            dlg.overlay_mode_btn.click()
            dlg.monitor.set_visible_layers(("raw_arrival", "filtered"))
            qapp.processEvents()
            overlay_img = _render_canvas(dlg.monitor)
            assert not overlay_img.isNull()
        finally:
            dlg.close()
            _dispose(dlg, qapp)
    finally:
        _dispose(wf, qapp)
