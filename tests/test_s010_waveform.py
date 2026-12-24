"""Offscreen tests for bounded EMG history and min/max-preserving rendering."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from emg_client.emg.contracts import EmgBatch
from emg_client.gui.waveform import EmgWaveformMonitor


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> QApplication:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance
    instance.processEvents()


def _batch(
    seq: int,
    raw: np.ndarray,
    filtered: np.ndarray | None = None,
) -> EmgBatch:
    count = raw.shape[0]
    return EmgBatch(
        source_kind="mock",
        device_id="mock:waveform",
        seq_start=seq,
        t_host_mono_ns=np.arange(count, dtype=np.int64) + seq,
        t_device_s=np.arange(seq, seq + count, dtype=np.float64) / 2000,
        raw_uv=raw,
        filtered_uv=filtered,
    )


@pytest.fixture
def monitor(app: QApplication) -> EmgWaveformMonitor:
    widget = EmgWaveformMonitor(history_seconds=1.0, sample_rate_hz=2000)
    widget.resize(480, 520)
    widget.show()
    app.processEvents()
    yield widget
    widget.stop()
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_ring_wrap_and_trim_keep_latest_samples(monitor: EmgWaveformMonitor) -> None:
    monitor.history_seconds = 0.005
    monitor.set_sample_rate(2000)
    first = np.zeros((7, 16))
    second = np.ones((8, 16))
    monitor.append_batch(_batch(0, first, first))
    monitor.append_batch(_batch(7, second, second))
    assert monitor.capacity == 10
    assert monitor.sample_count == 10
    indices = monitor._ordered_indices()
    assert monitor._seq[indices].tolist() == list(range(5, 15))
    minima, maxima, gaps, _warmup = monitor.envelope(5)
    np.testing.assert_array_equal(minima[0], 0.0)
    np.testing.assert_array_equal(maxima[0], 0.0)
    np.testing.assert_array_equal(minima[1:], 1.0)
    np.testing.assert_array_equal(maxima[1:], 1.0)
    assert not gaps.any()


def test_narrow_emg_pulse_survives_min_max_bucket(monitor: EmgWaveformMonitor) -> None:
    raw = np.zeros((2000, 16))
    raw[1017, 3] = 180.0
    monitor.append_batch(_batch(0, raw, raw))
    monitor.set_display_mode("raw")
    minima, maxima, _gaps, _warmup = monitor.envelope(40)
    assert maxima[:, 3].max() == pytest.approx(180.0)
    monitor.set_display_mode("raw")
    image = monitor.canvas.grab().toImage()
    assert monitor.painted_frames > 0
    assert image.pixelColor(0, 0) != QColor(0, 0, 0)


def test_filtered_warmup_is_a_gap_and_raw_remains_visible(monitor: EmgWaveformMonitor) -> None:
    raw = np.tile(np.arange(10, dtype=float)[:, None], (1, 16))
    filtered = np.full_like(raw, 42.0)
    monitor.append_batch(_batch(0, raw, filtered), warmup_samples=4)
    minima, maxima, _gaps, warmup_bins = monitor.envelope(10)
    assert np.isnan(minima[:4]).all()
    assert np.isnan(maxima[:4]).all()
    assert warmup_bins[:4].all()
    assert np.all(minima[4:] == 42.0)
    monitor.set_display_mode("raw")
    minima, maxima, _gaps, _warmup = monitor.envelope(10)
    assert np.all(minima[:, 0] == np.arange(10))
    assert np.all(maxima[:, 0] == np.arange(10))


def test_dropped_sequence_does_not_draw_across_gap(monitor: EmgWaveformMonitor) -> None:
    zero = np.zeros((4, 16))
    high = np.full((4, 16), 100.0)
    monitor.append_batch(_batch(0, zero, zero))
    monitor.append_batch(_batch(8, high, high))
    minima, maxima, gaps, _warmup = monitor.envelope(8)
    assert gaps[4]
    assert minima[4, 0] == pytest.approx(100.0)
    assert maxima[4, 0] == pytest.approx(100.0)


def test_60hz_paint_batches_without_repainting_each_batch(monitor: EmgWaveformMonitor) -> None:
    assert monitor._timer.interval() == round(1000 / monitor.refresh_hz)
    raw = np.zeros((20, 16))
    for batch in range(20):
        monitor.append_batch(_batch(batch * 20, raw, raw))
    app = QApplication.instance()
    assert app is not None
    QTest.qWait(50)
    app.processEvents()
    assert monitor.painted_frames <= 4
    assert monitor.last_paint_sample_count == monitor.sample_count == 400
    assert monitor.last_paint_duration_ms >= 0.0
