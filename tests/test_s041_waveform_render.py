"""Render invalidation, real canvas paints, idle wakeups, and independent view lifetime."""
from __future__ import annotations

import math

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QFont, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStackedWidget, QWidget

from emg_client.emg.contracts import EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import BIT_DROPOUT_FILL
from emg_client.gui.app import EmgZoomDialog
from emg_client.gui.waveform import EmgWaveformMonitor


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def batch(seq=0, count=12000):
    t = np.arange(seq, seq+count)[:, None]
    raw = np.sin(t * .01) * np.ones((1, 16)) * 100
    return EmgBatch(source_kind="mock", device_id="mock:s041", seq_start=seq,
                    t_host_mono_ns=np.arange(seq, seq+count, dtype=np.int64),
                    t_device_s=np.arange(seq, seq+count)/2000,
                    raw_uv=raw, filtered_uv=raw*.7)


def dispose(w):
    if shiboken6.isValid(w):
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(w, QEvent.Type.DeferredDelete)


@pytest.fixture
def monitor(app):
    m = EmgWaveformMonitor(sample_rate_hz=2000)
    m.resize(760, 540)
    m.append_batch(batch())
    m.show()
    app.processEvents()
    yield m
    dispose(m)


def paint(m):
    # Match the widget's backing-store ratio; painting a 2x widget into a 1x
    # export resamples the cached raster but rerasterizes the direct fallback.
    dpr = m.canvas.devicePixelRatioF()
    image = QImage(math.ceil(m.canvas.width() * dpr), math.ceil(m.canvas.height() * dpr),
                   QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(dpr)
    m.canvas.render(image)
    return image


def test_hover_cursor_and_static_paints_reuse_data_and_static_layers(monitor):
    m = monitor
    m.set_visible_channels((0, 3, 8, 15))
    m.set_view_seconds(.5)
    m.begin_scrub(.2)
    paint(m)
    before = m._renderer.stats()
    computations = m.model.decimator.computations
    for ch in [0, 3, 8, 15, None]:
        m._hovered_channel = ch
        m.set_scrub_cursor_frac(.8)
        paint(m)
    after = m._renderer.stats()
    assert after["frame_builds"] == before["frame_builds"]
    assert after["trace_builds"] == before["trace_builds"]
    assert after["static_builds"] == before["static_builds"]
    assert m.model.decimator.computations == computations
    assert after["cache_hits"] >= before["cache_hits"] + 5


@pytest.mark.parametrize("change", [
    lambda m: m.set_display_mode("raw"),
    lambda m: m.set_visible_channels((0, 3, 8, 15)),
    lambda m: m.set_view_seconds(.5),
    lambda m: m.set_fixed_scale(500),
    lambda m: m.set_compare_layout("overlay"),
    lambda m: m.set_per_channel_scale(True),
    lambda m: m.set_signal_normalized(True),
    lambda m: m.set_rectify_mode("rms"),
    lambda m: m.set_theme("dark"),
    lambda m: m.setFont(QFont("Sans Serif", 12)),
    lambda m: m.set_sample_rate(1000),
    lambda m: m.canvas.resize(640, 340),
    lambda m: m.append_batch(batch(12000, 40)),
    lambda m: m.clear(),
])
def test_every_visual_input_invalidates_current_frame(monitor, change):
    paint(monitor)
    builds = monitor._renderer.frame_builds
    change(monitor)
    paint(monitor)
    assert monitor._renderer.frame_builds > builds
    assert monitor._renderer.stats()["cache_bytes"] <= monitor._renderer.cache_limit_bytes


def test_static_surfaces_survive_new_data_with_same_bounds_and_view(monitor):
    m = monitor
    m.set_fixed_scale(250)
    paint(m)
    before = m._renderer.stats()
    m.append_batch(batch(12000, 40))
    paint(m)
    after = m._renderer.stats()
    assert after["static_builds"] == before["static_builds"]
    assert after["trace_builds"] == before["trace_builds"] + 1


@pytest.mark.parametrize("mode", ["raw", "filtered"])
@pytest.mark.parametrize("layout", ["stacked", "overlay"])
def test_actual_trace_layer_leaves_dropout_blank_and_refreshes_cache(monitor, mode, layout):
    m = monitor
    m.clear()
    m.set_display_mode(mode)
    m.set_visible_channels((0, 3))
    m.set_compare_layout(layout)
    m.set_fixed_scale(125)
    m.set_sample_rate(500)
    raw = batch(count=3000).raw_uv
    status = np.zeros(3000, dtype=np.uint8)
    data = EmgStandardizedBatch("mock", "mock:s006", 0, 0, 500, np.arange(3000)/500,
                                raw, raw * .7, status)
    m.append_batch(data)
    paint(m)
    builds = m._renderer.trace_builds
    data.seq_start = 3000
    status[600:1500] = BIT_DROPOUT_FILL
    m.append_batch(data)
    paint(m)
    assert m._renderer.trace_builds == builds + 1
    image = m._renderer._layers["trace"].toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)
    x, _, w, _ = m._plot_geometry(m.canvas.width(), m.canvas.height())
    scale = image.devicePixelRatio()

    def alpha(start, end):
        return pixels[:, round((x + start*w)*scale):round((x + end*w)*scale), 3]

    assert alpha(.05, .15).any() and alpha(.65, .75).any()
    assert not alpha(.23, .47).any()
    status[:] = BIT_DROPOUT_FILL
    data.seq_start = 6000
    m.append_batch(data)
    paint(m)
    assert m._renderer._message_state() == "dropout"


def test_font_hinting_change_invalidates_even_when_qfont_string_is_equal(monitor):
    paint(monitor)
    before = monitor._renderer.frame_builds
    old = monitor.font()
    font = QFont(old)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    assert font.toString() == old.toString() and font != old
    monitor.setFont(font)
    paint(monitor)
    assert monitor._renderer.frame_builds > before


def test_full_history_message_switches_between_missing_filtered_and_warmup(monitor):
    m = monitor
    missing = batch(12000)
    missing.filtered_uv = None
    m.append_batch(missing)
    first = paint(m)
    m.append_batch(batch(24000), warmup_samples=12000)
    warmup = paint(m)
    assert first != warmup
    missing.seq_start = 36000
    m.append_batch(missing)
    assert paint(m) == first


@pytest.mark.parametrize("dpr", [1., 1.5, 2.])
def test_dpr_cache_dimensions_background_and_budget(monitor, dpr):
    m = monitor
    image = QImage(round(760*dpr), round(440*dpr), QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(dpr)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    m._draw(p, 760, 440)
    p.end()
    assert image.pixelColor(0, 0).alpha() == 255
    layer = m._renderer._layers["frame"]
    assert layer.width() == round(760*dpr) and layer.height() == round(440*dpr)
    assert layer.devicePixelRatioF() == dpr
    assert m._renderer.stats()["cache_bytes"] <= m._renderer.cache_limit_bytes


def test_dpr_change_invalidates_cached_layers_on_the_same_view(monitor):
    m = monitor

    def render_at(dpr):
        image = QImage(round(760*dpr), round(540*dpr), QImage.Format.Format_ARGB32)
        image.setDevicePixelRatio(dpr)
        p = QPainter(image)
        m._draw(p, 760, 540)
        p.end()

    render_at(1.0)
    builds = m._renderer.frame_builds
    render_at(2.0)

    assert m._renderer.frame_builds == builds + 1
    layer = m._renderer._layers["frame"]
    assert layer.width() == 1520 and layer.height() == 1080
    assert layer.devicePixelRatioF() == 2.0


def test_large_surface_fallback_paints_content_without_unbounded_cache(monitor):
    monitor._renderer.cache_limit_bytes = 1
    image = paint(monitor)
    assert monitor._renderer.stats()["cache_bytes"] == 0
    assert image.pixelColor(0, 0).alpha() == 255
    assert monitor.last_paint_sample_count == 12000


@pytest.mark.parametrize("layout", ["stacked", "overlay"])
def test_budget_fallback_preserves_trace_and_foreground_order(monitor, layout):
    m = monitor
    font = QFont(m.font())
    font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
    m.setFont(font)
    m.set_visible_channels((0, 3, 8, 15))
    m.set_compare_layout(layout)
    m._hovered_channel = 3
    cached = paint(m)
    m._renderer.cache_limit_bytes = 1
    direct = paint(m)
    # Transparent overlay/legend composition rounds premultiplied alpha by at most 2/255.
    # An ordering error (e.g. traces over the foreground legend) differs far more.
    def pixels(image):
        dpr = image.devicePixelRatioF()
        return np.frombuffer(image.bits(), np.uint8).reshape(
            image.height(), image.bytesPerLine() // 4, 4)[
                round(24*dpr):round(404*dpr), round(90*dpr):round(730*dpr),
            ].astype(int)
    assert np.abs(pixels(cached) - pixels(direct)).max() <= 2


def test_alternating_row_fill_preserves_legacy_separator_occlusion(monitor):
    # At fractional row boundaries the following lane covers the preceding separator.
    # This is a fixed pixel from S040's 760x438 canvas, away from traces and labels.
    image = QImage(760, 438, QImage.Format.Format_ARGB32)
    p = QPainter(image)
    monitor._draw(p, 760, 438)
    p.end()
    assert image.pixelColor(100, 47).name() == "#ffffff"
    assert image.pixelColor(100, 71).name() == "#e2e8f0"


def test_paint_never_updates_labels_and_batches_throttle_metadata(monitor, monkeypatch):
    m = monitor
    m._refresh_meta_labels()
    calls = []
    original = m._refresh_meta_labels
    def refreshed():
        calls.append(m.sample_count)
        original()
    monkeypatch.setattr(m, "_refresh_meta_labels", refreshed)
    for i in range(20):
        m.append_batch(batch(12000+i*40, 40))
        paint(m)
    assert calls == []
    QTest.qWait(100)
    assert len(calls) == 1
    m.clear()
    assert m.sample_label.text() == "等待 EMG 数据"
    assert m.scale_label.text() == "单位 µV"


def test_idle_hidden_page_and_zoom_have_independent_scheduling(app):
    pages = QStackedWidget()
    m = EmgWaveformMonitor()
    pages.addWidget(m)
    pages.addWidget(QWidget())
    pages.resize(760, 540)
    pages.show()
    m.append_batch(batch())
    zoom = EmgZoomDialog(m)
    zoom.show()
    app.processEvents()
    QTest.qWait(120)
    assert not m._timer.isActive() and not m._meta_timer.isActive()
    idle_frames = m.painted_frames
    QTest.qWait(80)
    assert m.painted_frames == idle_frames
    pages.setCurrentIndex(1)
    app.processEvents()
    hidden_frames, zoom_frames = m.painted_frames, zoom.monitor.painted_frames
    for i in range(6):
        m.append_batch(batch(12000+i*40, 40))
        QTest.qWait(20)
    assert not m._timer.isActive() and not m._meta_timer.isActive()
    assert m.painted_frames == hidden_frames
    assert zoom.monitor.painted_frames > zoom_frames
    assert m.model.write_batches == 7
    pages.setCurrentIndex(0)
    QTest.qWait(100)
    assert m.painted_frames > hidden_frames and m.last_paint_sample_count == m.sample_count
    m.stop()
    m.append_batch(batch(12240, 40))
    assert not m._timer.isActive()
    m.start()
    assert m._timer.isActive() and m._timer.interval() == round(1000 / m.refresh_hz)
    zoom.close()
    assert not zoom.monitor._timer.isActive() and not zoom.monitor._meta_timer.isActive()
    assert zoom.monitor._renderer.stats()["cache_bytes"] == 0
    dispose(zoom)
    dispose(pages)
    QTest.qWait(100)  # No callback may touch the deleted child timers/observers.
