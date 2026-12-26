"""S041 acceptance tests: UI-004 locked freeze, anti-gap cursor readout, canvas keyboard
navigation, and compact EmgZoomDialog chrome without duplicate channel controls.
"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import SIGNAL, QCoreApplication, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QFont, QImage, QKeyEvent, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from emg_client.config.models import AppConfig
from emg_client.emg.contracts import EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
    STATUS_NATIVE,
)
from emg_client.gui.app import EmgMainWindow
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


def _render_canvas(wf: EmgWaveformMonitor) -> QImage:
    w, h = wf.canvas.width(), wf.canvas.height()
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    wf._draw(painter, w, h)
    painter.end()
    return img


def _send_mouse(
    widget: QWidget,
    ev_type: QEvent.Type,
    pos: QPointF,
    button: Qt.MouseButton,
    buttons: Qt.MouseButton,
) -> None:
    ev = QMouseEvent(ev_type, pos, pos, button, buttons, Qt.KeyboardModifier.NoModifier)
    if ev_type == QEvent.Type.MouseButtonPress:
        widget.mousePressEvent(ev)
    elif ev_type == QEvent.Type.MouseMove:
        widget.mouseMoveEvent(ev)
    elif ev_type == QEvent.Type.MouseButtonRelease:
        widget.mouseReleaseEvent(ev)


def _send_key(widget: QWidget, key: Qt.Key) -> QKeyEvent:
    ev = QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
    widget.keyPressEvent(ev)
    return ev


def _make_quality_gap_batches(
    n: int = 2000,
    sr: int = 1000,
    *,
    output_unit: str = "uV",
) -> tuple[EmgBatch, EmgStandardizedBatch, np.ndarray, np.ndarray, np.ndarray]:
    """2.0 s dual batches containing native, interpolated, warmup, and real dropout gap zones."""
    t = np.arange(n, dtype=np.float64) / sr
    raw_full = np.zeros((n, 16), dtype=np.float64)
    grid_full = np.zeros((n, 16), dtype=np.float64)
    filt_full = np.zeros((n, 16), dtype=np.float64)
    for ch in range(16):
        sig = 180.0 * np.sin(2.0 * np.pi * (8.0 + ch * 1.1) * t) + 20.0 * (ch - 7.5)
        raw_full[:, ch] = sig
        grid_full[:, ch] = sig
        if output_unit == "dimensionless":
            filt_full[:, ch] = 1.2 * np.cos(2.0 * np.pi * (10.0 + ch * 0.9) * t)
        else:
            filt_full[:, ch] = 135.0 * np.sin(2.0 * np.pi * (8.0 + ch * 1.1) * t + 0.3)

    raw_keep = np.ones(n, dtype=bool)
    raw_keep[500:600] = False  # short interpolated gap in raw
    raw_keep[700:1100] = False  # real dropout gap in raw
    valid_raw = np.flatnonzero(raw_keep)
    raw_batch = EmgBatch(
        source_kind="ble",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        t_host_mono_ns=(1_000_000_000 + (t[valid_raw] * 1e9).astype(np.int64)),
        t_device_s=t[valid_raw],
        raw_uv=raw_full[valid_raw],
        filtered_uv=None,
        slot_nums=valid_raw.astype(np.int64),
        t_stream_s=t[valid_raw],
    )

    status = np.full(n, STATUS_NATIVE, dtype=np.uint8)
    status[500:600] = BIT_DIRECT_INTERPOLATED
    status[600:700] = BIT_FILTER_WARMUP
    status[700:1100] = BIT_DROPOUT_FILL
    status[1100] = BIT_AFTER_EPOCH_BREAK
    grid_out = grid_full.copy()
    filt_out = filt_full.copy()
    grid_out[700:1100] = 0.0
    filt_out[700:1100] = np.nan

    std_batch = EmgStandardizedBatch(
        source_kind="ble",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=0,
        clock_epoch_id=0,
        sample_rate_hz=sr,
        t_stream_s=t,
        resampled_uv=grid_out,
        filtered_uv=filt_out,
        sample_status=status,
        output_unit=output_unit,
        voltage_scale_to_v=None if output_unit == "dimensionless" else 1e-6,
    )
    return raw_batch, std_batch, raw_full, grid_full, filt_full


def test_ui004_locked_freeze_coexists_with_hold_scrub_and_live_ring_writes(
    qapp: QApplication,
) -> None:
    wf = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000, history_seconds=4.0)
    try:
        wf.resize(840, 560)
        raw_b, std_b, _, _, _ = _make_quality_gap_batches()
        wf.append_raw_batch(raw_b, sample_rate_hz=1000)
        wf.append_std_batch(std_b, warmup_samples=0)
        wf.set_preview_active(True)
        wf.show()
        qapp.processEvents()

        assert wf.freeze_button.isVisible()
        assert wf.freeze_button.isEnabled()
        assert not wf.freeze_button.isChecked()
        assert wf.freeze_button.text() == "冻结"
        live_btn_w = wf.freeze_button.width()

        canvas = wf.canvas
        x0, y0, pw, ph = wf._plot_geometry(canvas.width(), canvas.height())
        mid = QPointF(x0 + pw * 0.5, y0 + ph * 0.5)

        # 1) Non-locked press-hold-drag-release still snaps immediately back to live 0.0 s.
        _send_mouse(
            canvas, QEvent.Type.MouseButtonPress, mid,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
        )
        _send_mouse(
            canvas, QEvent.Type.MouseMove, QPointF(mid.x() + 90.0, mid.y()),
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
        )
        assert wf.is_scrubbing is True
        assert wf.is_freeze_locked is False
        assert wf.pan_offset_samples > 0
        _send_mouse(
            canvas, QEvent.Type.MouseButtonRelease, QPointF(mid.x() + 90.0, mid.y()),
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
        )
        assert wf.is_scrubbing is False
        assert wf.is_freeze_locked is False
        assert wf.pan_offset_samples == 0

        # 2) Toggle locked freeze: button width stays fixed (no toolbar reflow).
        lock_events: list[bool] = []
        wf.freeze_locked_changed.connect(lock_events.append)
        wf.freeze_button.click()
        qapp.processEvents()
        assert wf.is_freeze_locked is True
        assert wf.is_scrubbing is True
        assert wf.freeze_button.isChecked() is True
        assert wf.freeze_button.text() == "恢复实时"
        assert wf.freeze_button.width() == live_btn_w
        assert lock_events == [True]

        # Drag & release mouse while locked frozen: viewport stays frozen at panned offset.
        _send_mouse(
            canvas, QEvent.Type.MouseButtonPress, mid,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
        )
        _send_mouse(
            canvas, QEvent.Type.MouseMove, QPointF(mid.x() + 100.0, mid.y()),
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
        )
        _send_mouse(
            canvas, QEvent.Type.MouseButtonRelease, QPointF(mid.x() + 100.0, mid.y()),
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
        )
        kept_pan = wf.pan_offset_samples
        assert wf.is_freeze_locked is True
        assert wf.is_scrubbing is True
        assert kept_pan > 0

        # While locked frozen, freely toggle layers, change scale, wheel zoom & move focus away.
        wf.grid_layer_check.click()
        wf.set_fixed_scale(250.0)
        wheel_in = QWheelEvent(
            mid,
            mid,
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        canvas.wheelEvent(wheel_in)
        qapp.processEvents()
        assert wf.is_freeze_locked is True
        assert "unfiltered_grid" in wf.visible_layers
        assert wf._fixed_scale == pytest.approx(250.0)
        assert wf.view_seconds is not None

        # Incoming batches keep appending without blocking/dropping & hold frozen slice steady.
        pan_before = wf.pan_offset_samples
        frozen_last_seq = int(wf._seq[wf._visible_indices()[-1]])
        t_extra = np.arange(2000, 2200, dtype=np.float64) / 1000.0
        extra_vals = np.full((200, 16), 45.0, dtype=np.float64)
        wf.append_raw_batch(
            EmgBatch(
                source_kind="ble",
                device_id="AA:BB:CC:DD:EE:01",
                seq_start=2000,
                t_host_mono_ns=(1_000_000_000 + (t_extra * 1e9).astype(np.int64)),
                t_device_s=t_extra,
                raw_uv=extra_vals,
                filtered_uv=None,
                slot_nums=np.arange(2000, 2200, dtype=np.int64),
                t_stream_s=t_extra,
            ),
            sample_rate_hz=1000,
        )
        wf.append_std_batch(
            EmgStandardizedBatch(
                source_kind="ble",
                device_id="AA:BB:CC:DD:EE:01",
                seq_start=2000,
                clock_epoch_id=0,
                sample_rate_hz=1000,
                t_stream_s=t_extra,
                resampled_uv=extra_vals.copy(),
                filtered_uv=extra_vals.copy(),
                sample_status=np.full(200, STATUS_NATIVE, dtype=np.uint8),
            ),
            warmup_samples=0,
        )
        qapp.processEvents()
        assert wf.sample_count == 2200
        assert wf.pan_offset_samples == pan_before + 200
        assert int(wf._seq[wf._visible_indices()[-1]]) == frozen_last_seq

        # Distinct style from stall alert: freeze HUD uses accent_soft while stall sits below it.
        wf._last_data_arrival_ns = 1_000_000
        wf.refresh_stream_status(now_ns=900_000_000)
        assert "已停更" in wf.stream_status_badge_text
        img_frozen = _render_canvas(wf)
        assert not img_frozen.isNull()

        # Clicking the locked-freeze HUD badge resumes live immediately.
        hud_rect = wf._scrub_hud_rect(x0, y0, pw)
        assert hud_rect is not None
        _send_mouse(
            canvas, QEvent.Type.MouseButtonPress, hud_rect.center(),
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
        )
        qapp.processEvents()
        assert wf.is_freeze_locked is False
        assert wf.is_scrubbing is False
        assert wf.pan_offset_samples == 0
        assert wf.freeze_button.text() == "冻结"
        assert lock_events == [True, False]
        assert int(wf._seq[wf._visible_indices()[-1]]) == 2199
    finally:
        _dispose(wf, qapp)


def test_ui004_anti_gap_cursor_readout_states_units_wrap_and_zero_trace_builds(
    qapp: QApplication,
) -> None:
    wf = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000, history_seconds=2.0)
    try:
        wf.resize(840, 520)
        raw_b, std_b, raw_full, grid_full, filt_full = _make_quality_gap_batches(output_unit="uV")
        wf.append_raw_batch(raw_b, sample_rate_hz=1000)
        wf.append_std_batch(std_b, warmup_samples=0)
        wf.set_visible_layers(("raw_arrival", "unfiltered_grid", "filtered"))
        wf.set_focused_channel(2)  # CH03
        wf.show()
        qapp.processEvents()

        # 1) Native continuous point (t = 0.300 s -> idx 300).
        r_native = wf.inspect_cursor_readout(0.300 / 2.0, channel=2)
        assert r_native is not None
        assert r_native["all_gap"] is False
        assert r_native["channel_label"] == "CH03"
        assert r_native["layers"]["raw_arrival"]["state"] == "valid"
        assert r_native["layers"]["raw_arrival"]["value"] == pytest.approx(
            raw_full[300, 2], abs=1e-6
        )
        assert r_native["layers"]["unfiltered_grid"]["state"] == "valid"
        assert r_native["layers"]["unfiltered_grid"]["value"] == pytest.approx(
            grid_full[300, 2], abs=1e-6
        )
        assert r_native["layers"]["filtered"]["state"] == "valid"
        assert r_native["layers"]["filtered"]["value"] == pytest.approx(filt_full[300, 2], abs=1e-6)
        assert "µV" in r_native["display_text"]

        # 2) Interpolated zone (t = 0.550 s -> idx 550): raw is gap, std grid/filt are interpolated.
        r_interp = wf.inspect_cursor_readout(0.550 / 2.0, channel=2)
        assert r_interp is not None
        assert r_interp["all_gap"] is False
        assert r_interp["layers"]["raw_arrival"]["state"] == "gap"
        assert r_interp["layers"]["raw_arrival"]["value"] is None
        assert r_interp["layers"]["unfiltered_grid"]["state"] == "interpolated"
        assert r_interp["layers"]["unfiltered_grid"]["status_label"] == "插值"
        assert r_interp["layers"]["unfiltered_grid"]["value"] == pytest.approx(
            grid_full[550, 2], abs=1e-6
        )
        assert r_interp["layers"]["filtered"]["state"] == "interpolated"
        assert "插值" in r_interp["display_text"]

        # 3) Warmup zone (t = 0.650 s -> idx 650): raw & grid valid, filtered is warmup.
        r_warm = wf.inspect_cursor_readout(0.650 / 2.0, channel=2)
        assert r_warm is not None
        assert r_warm["layers"]["raw_arrival"]["state"] == "valid"
        assert r_warm["layers"]["unfiltered_grid"]["state"] == "valid"
        assert r_warm["layers"]["filtered"]["state"] == "warmup"
        assert r_warm["layers"]["filtered"]["value"] is None
        assert r_warm["layers"]["filtered"]["status_label"] == "预热"
        assert "预热" in r_warm["display_text"]

        # 4) Real gap / BIT_DROPOUT_FILL zone: middle & near both edges NEVER snap across gap!
        for t_gap in (0.702, 0.900, 1.098):
            r_gap = wf.inspect_cursor_readout(t_gap / 2.0, channel=2)
            assert r_gap is not None
            assert r_gap["all_gap"] is True
            for layer_name in ("raw_arrival", "unfiltered_grid", "filtered"):
                assert r_gap["layers"][layer_name]["state"] == "gap"
                assert r_gap["layers"][layer_name]["value"] is None
                assert r_gap["layers"][layer_name]["status_label"] == "缺口（无数据）"
            assert "缺口（无数据）" in r_gap["display_text"]

        # 5) Hover sweeps update interaction layer ONLY: zero trace/frame/static/decimator growth.
        _render_canvas(wf)
        before = wf._renderer.stats()
        before_comp = wf.model.decimator.computations
        x0, y0, pw, ph = wf._plot_geometry(wf.canvas.width(), wf.canvas.height())
        for frac in (0.10, 0.15, 0.275, 0.325, 0.45, 0.50, 0.70, 0.85):
            pt = QPointF(x0 + frac * pw, y0 + ph * 0.5)
            _send_mouse(
                wf.canvas, QEvent.Type.MouseMove, pt,
                Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
            )
            _render_canvas(wf)
        after = wf._renderer.stats()
        assert after["frame_builds"] == before["frame_builds"]
        assert after["trace_builds"] == before["trace_builds"]
        assert after["static_builds"] == before["static_builds"]
        assert wf.model.decimator.computations == before_comp

        # 6) Mixed µV + dimensionless normalized readout displays both honest units.
        raw_n, std_n, _, _, filt_n = _make_quality_gap_batches(output_unit="dimensionless")
        wf.clear()
        wf.append_raw_batch(raw_n, sample_rate_hz=1000)
        wf.append_std_batch(std_n, warmup_samples=0)
        wf.set_signal_normalized(True)
        wf.set_visible_layers(("raw_arrival", "filtered"))
        r_mix = wf.inspect_cursor_readout(0.300 / 2.0, channel=0)
        assert r_mix is not None
        assert r_mix["layers"]["raw_arrival"]["unit"] == "µV"
        assert r_mix["layers"]["filtered"]["unit"] == "无量纲"
        assert r_mix["layers"]["filtered"]["value"] == pytest.approx(filt_n[300, 0], abs=1e-6)
        assert "µV" in r_mix["display_text"] and "无量纲" in r_mix["display_text"]

        # 7) Single missing raw slot (slot 100 absent between 99 & 101) never snaps across gap.
        wf.clear()
        wf.set_signal_normalized(False)
        slots = np.array([*range(0, 100), *range(101, 200)], dtype=np.int64)
        t_single = slots.astype(np.float64) / 1000.0
        vals = np.full((slots.size, 16), 88.0, dtype=np.float64)
        wf.append_raw_batch(
            EmgBatch(
                source_kind="ble",
                device_id="AA:BB:CC:DD:EE:01",
                seq_start=0,
                t_host_mono_ns=(1_000_000_000 + (t_single * 1e9).astype(np.int64)),
                t_device_s=t_single,
                raw_uv=vals,
                filtered_uv=None,
                slot_nums=slots,
                t_stream_s=t_single,
            ),
            sample_rate_hz=1000,
        )
        wf.set_visible_layers(("raw_arrival",))
        hit_gap = wf.model.sample_layer_at_time("raw_arrival", 0.100, 0)
        assert hit_gap.state == "gap" and hit_gap.value is None
        hit_left = wf.model.sample_layer_at_time("raw_arrival", 0.099, 0)
        assert hit_left.state == "valid" and hit_left.value == pytest.approx(88.0)

        # 8) Ring wraparound (2 slices in model.spans) stays accurate across both slices & seam.
        wf.clear()
        for start in (0, 1200, 2400):
            t_w = np.arange(start, start + 1200, dtype=np.float64) / 1000.0
            vals_w = np.repeat(t_w[:, None] * 100.0, 16, axis=1)
            wf.append_std_batch(
                EmgStandardizedBatch(
                    source_kind="ble",
                    device_id="AA:BB:CC:DD:EE:01",
                    seq_start=start,
                    clock_epoch_id=0,
                    sample_rate_hz=1000,
                    t_stream_s=t_w,
                    resampled_uv=vals_w,
                    filtered_uv=vals_w * 0.5,
                    sample_status=np.full(1200, STATUS_NATIVE, dtype=np.uint8),
                ),
                warmup_samples=0,
            )
        # Capacity=2000, 3600 written -> ring wraps across [1600..2000) and [0..1600).
        assert len(list(wf.model.spans(0, wf.model.count))) == 2
        for t_check in (1.750, 1.999, 2.000, 2.001, 3.450):
            s = wf.model.sample_layer_at_time("filtered", t_check, 0)
            assert s.state == "valid"
            assert s.value == pytest.approx(t_check * 50.0, abs=1e-4)

        # 9) Overlay 4-channel comparison returns per-channel readout & gap text cleanly.
        wf.set_focused_channel(None)
        wf.set_visible_channels((0, 1, 2, 3))
        wf.set_compare_layout("overlay")
        wf.set_visible_layers(("filtered",))
        r_ov = wf.inspect_cursor_readout(0.5)
        assert r_ov is not None
        assert "CH01" in r_ov["display_text"] and "CH04" in r_ov["display_text"]
    finally:
        _dispose(wf, qapp)


def test_ui004_canvas_keyboard_focus_navigation_and_focus_ring(qapp: QApplication) -> None:
    wf = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000, history_seconds=2.0)
    try:
        wf.resize(800, 500)
        raw_b, std_b, _, _, _ = _make_quality_gap_batches()
        wf.append_raw_batch(raw_b, sample_rate_hz=1000)
        wf.append_std_batch(std_b, warmup_samples=0)
        wf.show()
        qapp.processEvents()

        canvas = wf.canvas
        assert canvas.focusPolicy() == Qt.FocusPolicy.StrongFocus
        canvas.setFocus()
        qapp.processEvents()

        # Space toggles locked freeze on/off.
        ev_sp1 = _send_key(canvas, Qt.Key.Key_Space)
        assert ev_sp1.isAccepted()
        assert wf.is_freeze_locked is True

        # Single-channel focus + direction keys step channels cleanly with wraparound.
        wf.set_focused_channel(0)
        _send_key(canvas, Qt.Key.Key_Down)
        assert wf.focused_channel == 1
        _send_key(canvas, Qt.Key.Key_Right)
        assert wf.focused_channel == 2
        _send_key(canvas, Qt.Key.Key_Up)
        assert wf.focused_channel == 1
        _send_key(canvas, Qt.Key.Key_Left)
        assert wf.focused_channel == 0
        _send_key(canvas, Qt.Key.Key_Up)
        assert wf.focused_channel == 15

        # Esc priority: 1st exits freeze (keeps single-channel focus), 2nd returns to 16ch,
        # 3rd propagates unhandled (so parent dialogs like EmgZoomDialog can close on Esc).
        ev_esc1 = _send_key(canvas, Qt.Key.Key_Escape)
        assert ev_esc1.isAccepted()
        assert wf.is_freeze_locked is False
        assert wf.focused_channel == 15

        ev_esc2 = _send_key(canvas, Qt.Key.Key_Escape)
        assert ev_esc2.isAccepted()
        assert wf.focused_channel is None

        ev_esc3 = _send_key(canvas, Qt.Key.Key_Escape)
        assert not ev_esc3.isAccepted()

        # Verify cached vs direct render parity even when canvas has keyboard focus ring.
        font = QFont(wf.font())
        font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
        wf.setFont(font)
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


def test_ui004_zoom_dialog_compact_chrome_single_channel_source_and_clean_unbind(
    qapp: QApplication,
) -> None:
    cfg = AppConfig()
    win = EmgMainWindow(cfg)
    win._credential_restore_active = False
    try:
        raw_b, std_b, _, _, _ = _make_quality_gap_batches()
        win.waveform_monitor.append_raw_batch(raw_b, sample_rate_hz=1000)
        win.waveform_monitor.append_std_batch(std_b, warmup_samples=0)
        win.resize(1380, 840)
        win.show()
        qapp.processEvents()

        before_receivers = win.waveform_monitor.model.receivers(SIGNAL("appended(PyObject,int)"))
        dlg = win.open_emg_zoom_dialog()
        dlg.resize(1180, 740)
        dlg.show()
        for _ in range(4):
            qapp.processEvents()

        # 1) 16-channel overview: top chrome <= 135 px and canvas height >= 560 px.
        top_to_canvas = dlg.monitor.canvas.mapTo(dlg, QPoint(0, 0)).y()
        assert top_to_canvas <= 135, f"EmgZoomDialog top chrome too tall: {top_to_canvas}px"
        assert dlg.monitor.canvas.height() >= 560, (
            f"EmgZoomDialog canvas too short: {dlg.monitor.canvas.height()}px"
        )

        # 2) 4-channel compare: no conflicting embedded "全部通道" dropdown or duplicate return btn.
        dlg.set_compared_channels([0, 1, 2, 3])
        qapp.processEvents()
        assert dlg.monitor.visible_channels == (0, 1, 2, 3)
        assert not dlg.monitor.channel_combo.isVisible()
        assert not dlg.monitor.all_channels_button.isVisible()
        assert not dlg.monitor.per_channel_scale_button.isVisible()
        # Attribute remains programmatically accessible for backward compatibility.
        assert dlg.monitor.channel_combo.count() == 17

        # 3) Single-channel focus: top header prev/next/all controls act as sole channel source.
        dlg.focus_ch_btn.click()
        qapp.processEvents()
        assert dlg.monitor.focused_channel == 0
        assert dlg.prev_ch_btn.isVisible()
        assert not dlg.monitor.all_channels_button.isVisible()
        assert not dlg.monitor.channel_combo.isVisible()
        dlg.focus_ch_btn.click()
        assert dlg.monitor.focused_channel == 1
        dlg.prev_ch_btn.click()
        assert dlg.monitor.focused_channel == 0
        dlg.all_btn.click()
        assert dlg.monitor.focused_channel is None
        assert not dlg.prev_ch_btn.isVisible()

        # 4) Zoom dialog freeze lock is independent of main workbench monitor.
        dlg.monitor.freeze_button.click()
        qapp.processEvents()
        assert dlg.monitor.is_freeze_locked is True
        assert win.waveform_monitor.is_freeze_locked is False

        # 5) Esc while canvas focused unfreezes first without closing dialog, next Esc closes it.
        dlg.monitor.canvas.setFocus()
        qapp.processEvents()
        QTest.keyClick(dlg.monitor.canvas, Qt.Key.Key_Escape)
        qapp.processEvents()
        assert dlg.isVisible()
        assert dlg.monitor.is_freeze_locked is False

        QTest.keyClick(dlg.monitor.canvas, Qt.Key.Key_Escape)
        qapp.processEvents()
        assert not dlg.isVisible()
        assert not dlg.monitor._model_attached
        assert win.waveform_monitor.model.receivers(
            SIGNAL("appended(PyObject,int)")
        ) == before_receivers
    finally:
        _dispose(win, qapp)
