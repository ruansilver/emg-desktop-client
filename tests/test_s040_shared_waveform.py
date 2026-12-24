"""Shared history ownership, exact legacy envelopes, and Qt observer lifetime."""

from __future__ import annotations

import threading

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import SIGNAL, QCoreApplication, QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QWidget

from emg_client.emg.contracts import EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
)
from emg_client.gui.app import EmgMainWindow, EmgZoomDialog
from emg_client.gui.waveform import EmgWaveformMonitor
from emg_client.gui.waveform_model import EmgRingBufferModel


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    instance = QApplication.instance() or QApplication([])
    yield instance
    instance.processEvents()


def batch(seq, count, *, filtered=True):
    rng = np.random.default_rng(seq)
    raw = rng.normal(size=(count, 16)) * 100
    return EmgBatch(
        source_kind="mock", device_id="mock:s040", seq_start=seq,
        t_host_mono_ns=np.arange(seq, seq + count, dtype=np.int64),
        t_device_s=np.arange(seq, seq + count, dtype=np.float64) / 2000,
        raw_uv=raw, filtered_uv=raw * 0.7 if filtered else None,
    )


def dispose(widget):
    if shiboken6.isValid(widget):
        widget.close()
        widget.deleteLater()
        QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)


def legacy(model, start, stop, width, mode):
    """Independent S039 algorithm, including its distinct marker bin mapping."""
    indices = model.ordered_indices()[start:stop]
    count = len(indices)
    bins = min(max(0, width), count)
    if bins == 0:
        return np.empty((0, 16)), np.empty((0, 16)), np.zeros(0, bool), np.zeros(0, bool)
    values = (model.raw if mode == "raw" else model.filtered)[indices]
    if mode == "filtered":
        values = values.copy()
        values[model.warmup[indices]] = np.nan
    starts = np.arange(bins + 1) * count // bins
    minima = np.fmin.reduceat(values, starts[:-1], axis=0)
    maxima = np.fmax.reduceat(values, starts[:-1], axis=0)
    minima[~np.isfinite(minima)] = np.nan
    maxima[~np.isfinite(maxima)] = np.nan
    gaps = np.zeros(bins, bool)
    gap_bins = np.flatnonzero(model.break_before[indices]) * bins // count
    gaps[gap_bins[gap_bins > 0]] = True
    warmup = np.zeros(bins, bool)
    if mode == "filtered":
        np.logical_or.at(warmup, np.arange(count) * bins // count, model.warmup[indices])
    return minima, maxima, gaps, warmup


def test_ring_matches_plain_history_through_wrap_trim_resize_and_clear(app):
    model = EmgRingBufferModel(sample_rate_hz=2000, history_seconds=0.005)
    expected_raw, expected_filtered, expected_seq = [], [], []
    for seq, count, filtered in [(0, 7, True), (7, 8, False), (19, 24, True), (43, 3, True)]:
        item = batch(seq, count, filtered=filtered)
        model.append_batch(item, warmup_samples=5)
        expected_raw.extend(item.raw_uv)
        expected_filtered.extend(item.filtered_uv if filtered else np.full((count, 16), np.nan))
        expected_seq.extend(range(seq, seq + count))
        indices = model.ordered_indices()
        np.testing.assert_array_equal(model.raw[indices], expected_raw[-10:])
        np.testing.assert_array_equal(model.filtered[indices], expected_filtered[-10:])
        np.testing.assert_array_equal(model.seq[indices], expected_seq[-10:])
    model.set_sample_rate(1000)
    np.testing.assert_array_equal(model.seq[model.ordered_indices()], expected_seq[-5:])
    model.set_sample_rate(4000)
    np.testing.assert_array_equal(model.seq[model.ordered_indices()], expected_seq[-5:])
    model.clear()
    assert model.count == 0 and model.next_seq is None
    assert model.decimator.cache_bytes == 0


def standardized(seq, masks, epoch=0):
    status = np.array(masks, dtype=np.uint8)
    rows = np.arange(seq, seq + len(status))
    raw = np.repeat(rows[:, None], 16, axis=1).astype(float)
    raw[(status & BIT_DROPOUT_FILL) != 0] = 0.
    return EmgStandardizedBatch("mock", "mock:s006", seq, epoch, 500, rows / 500,
                                raw, -raw, status)


def test_quality_breaks_cross_batch_and_ring_boundaries_without_changing_input(app):
    model = EmgRingBufferModel(sample_rate_hz=500, history_seconds=.02)
    first = standardized(0, [0] * 7 + [BIT_DROPOUT_FILL | BIT_FILTER_WARMUP])
    second = standardized(8, [BIT_DROPOUT_FILL, BIT_DROPOUT_FILL, 0, BIT_DIRECT_INTERPOLATED])
    third = standardized(12, [BIT_AFTER_EPOCH_BREAK, 0], epoch=1)
    model.append_batch(first)
    cached = model.decimator.envelope(0, 8, 8, "raw")
    model.append_batch(second)
    model.append_batch(third)
    idx = model.ordered_indices()
    assert model.seq[idx].tolist() == list(range(4, 14))
    assert model.seq[idx][model.break_before[idx]].tolist() == [10, 12]
    for array in (model.raw, model.filtered):
        assert np.isnan(array[idx]).all(axis=1).tolist() == [False] * 3 + [True] * 3 + [False] * 4
    assert (first.resampled_uv[-1] == 0.).all()
    assert (second.filtered_uv[:2] == 0.).all()
    assert model.decimator.envelope(0, 8, 8, "raw") is not cached
    model.append_batch(standardized(14, [0, 0], epoch=2))
    assert model.break_before[model.ordered_indices()[-2]]
    model.clear()
    model.append_batch(standardized(0, [0]))
    assert not model.break_before[model.ordered_indices()].any()


@pytest.mark.parametrize("mode", ["raw", "filtered"])
def test_dense_columns_never_combine_values_across_a_standardized_break(app, mode):
    model = EmgRingBufferModel()
    # The three columns contain [0,3), [3,6), [6,10). Breaks can fall on an
    # exact boundary (keep the first value) or inside a pixel (omit the column).
    model.append_batch(standardized(0, [0] * 3))
    model.append_batch(standardized(3, [BIT_AFTER_EPOCH_BREAK, 0, 0, 0, BIT_DROPOUT_FILL, 0, 0],
                                    epoch=1))
    low, high, gaps, _ = model.decimator.envelope(0, 10, 3, mode)
    assert gaps.tolist() == [False, True, True]
    assert np.isnan(low[2]).all() and np.isnan(high[2]).all()
    assert (low[1, 0], high[1, 0]) == ((3., 5.) if mode == "raw" else (-5., -3.))


@pytest.mark.parametrize("mode", ["raw", "filtered"])
@pytest.mark.parametrize("channels", [(3,), (0, 3, 8, 15), tuple(range(16))])
@pytest.mark.parametrize("seconds", [0.5, 1, 6])
def test_envelopes_match_legacy_every_bin_across_wrap_warmup_and_views(
    app, mode, channels, seconds,
):
    model = EmgRingBufferModel(sample_rate_hz=2000)
    for seq, count, warm in [(0, 6501, 130), (6510, 900, 600), (7410, 7500, 30)]:
        model.append_batch(batch(seq, count), warmup_samples=warm)
    # NaNs/infinities and narrow peaks have the same legacy finite reduction semantics.
    model.raw[9, 3] = model.filtered[9, 3] = 1e6
    model.raw[15, 8] = model.filtered[15, 8] = np.nan
    model.raw[17, 8] = model.filtered[17, 8] = np.inf
    count = round(seconds * 2000)
    for offset in [0, 1, 731, model.count - count]:
        end = model.count - min(offset, model.count - count)
        start = end - count
        for width in [1, 3, 317, 720, 1401, count + 1]:
            expected = legacy(model, start, end, width, mode)
            actual = model.decimator.envelope(start, end, width, mode, channels)
            for old, new in zip(expected[:2], actual[:2], strict=True):
                np.testing.assert_array_equal(old[:, channels], new[:, channels])
            for old, new in zip(expected[2:], actual[2:], strict=True):
                np.testing.assert_array_equal(old, new)
            assert all(not a.flags.writeable for a in actual)


def test_short_missing_filtered_all_warmup_empty_and_nondivisible_flags(app):
    model = EmgRingBufferModel()
    assert model.decimator.envelope(0, 0, 720, "filtered")[0].shape == (0, 16)
    model.append_batch(batch(0, 3, filtered=False), warmup_samples=3)
    model.append_batch(batch(5, 7), warmup_samples=2)
    for mode in ["raw", "filtered"]:
        actual = model.decimator.envelope(0, 10, 3, mode)
        for old, new in zip(legacy(model, 0, 10, 3, mode), actual, strict=True):
            np.testing.assert_array_equal(old, new)
    # This marker intentionally precedes the extrema's bin, as in S039.
    assert not actual[2].any()  # sample index 3 maps to marker bin 0, which is suppressed.
    model.clear()
    model.append_batch(batch(0, 10), warmup_samples=10)
    result = model.decimator.envelope(0, 10, 3, "filtered")
    assert np.isnan(result[0]).all() and result[3].all()


def test_cache_shares_results_invalidates_and_keeps_old_outputs_stable(app):
    model = EmgRingBufferModel(sample_rate_hz=2000, history_seconds=0.01)
    model.append_batch(batch(0, 20))
    result = model.decimator.envelope(0, 20, 3, "raw", (3,))
    old = tuple(a.copy() for a in result)
    assert model.decimator.envelope(0, 20, 3, "raw", [3]) is result
    assert model.decimator.hits == 1
    assert model.decimator.sample_values_read == 20
    assert np.isnan(result[0][:, 0]).all()
    assert model.decimator.envelope(0, 20, 3, "filtered", (3,)) is not result
    assert model.decimator.envelope(0, 19, 3, "raw", (3,)) is not result
    assert model.decimator.envelope(0, 20, 4, "raw", (3,)) is not result
    assert model.decimator.envelope(0, 20, 3, "raw", (8,)) is not result
    model.append_batch(batch(20, 30))
    assert model.decimator.envelope(0, 20, 3, "raw", (3,)) is not result
    model.set_sample_rate(1000)
    assert model.decimator.cache_bytes == 0
    for before, after in zip(old, result, strict=True):
        np.testing.assert_array_equal(before, after)
    for width in range(1, 20):
        model.decimator.envelope(0, 10, width, "raw")
    assert len(model.decimator._cache) <= 8
    assert model.decimator.cache_bytes <= model.decimator.cache_limit_bytes


def test_shared_views_write_once_keep_independent_scrub_and_receive_resize_clear(app):
    source = EmgWaveformMonitor()
    zoom = EmgZoomDialog(source)
    other = EmgZoomDialog(source)
    try:
        source.append_batch(batch(0, 12000), warmup_samples=100)
        assert source.model is zoom.monitor.model is other.monitor.model
        assert source.model.write_batches == 1
        assert source._raw is zoom.monitor._raw
        zoom.monitor.set_view_seconds(0.5)
        zoom.monitor.set_focused_channel(3)
        zoom.monitor.set_fixed_scale(100)
        zoom.monitor.set_compare_layout("overlay")
        zoom.monitor.begin_scrub(0.5)
        zoom.monitor.set_pan_offset(500)
        seq = zoom.monitor._seq[zoom.monitor._visible_indices()[-1]]
        source.append_batch(batch(12000, 40))
        assert source.model.write_batches == 2
        assert zoom.monitor._seq[zoom.monitor._visible_indices()[-1]] == seq
        assert source.view_seconds is None and source.focused_channel is None
        assert other.monitor._fixed_scale is None and source.compare_layout == "stacked"
        before = source.model.decimator.computations
        zoom.monitor.envelope(700)
        zoom.monitor.set_scrub_cursor_frac(0.8)
        zoom.monitor.envelope(700)
        assert source.model.decimator.computations == before + 1
        with pytest.raises(RuntimeError, match="source monitor"):
            zoom.monitor.append_batch(batch(12040, 40))
        source.set_sample_rate(1000)
        assert zoom.monitor.sample_rate_hz == other.monitor.sample_rate_hz == 1000
        assert zoom.monitor.capacity == 6000
        source.set_acquisition_active(True)
        assert zoom.monitor._acquisition_active
        source.clear()
        assert zoom.monitor.sample_count == other.monitor.sample_count == 0
        assert not zoom.monitor.is_scrubbing
    finally:
        dispose(zoom)
        dispose(other)
        source.stop()
        dispose(source)


@pytest.mark.parametrize("exit_method", ["close", "reject", "accept", "done", "esc"])
def test_all_zoom_exits_are_idempotent_and_leave_other_observers_live(app, exit_method):
    source = EmgWaveformMonitor()
    source.show()
    survivor = EmgZoomDialog(source)
    try:
        for _ in range(3):
            zoom = EmgZoomDialog(source)
            closed = []
            zoom.closed.connect(lambda closed=closed: closed.append(True))
            zoom.show()
            app.processEvents()
            if exit_method == "esc":
                QTest.keyClick(zoom, Qt.Key.Key_Escape)
            elif exit_method == "done":
                zoom.done(QDialog.DialogCode.Accepted)
            else:
                getattr(zoom, exit_method)()
            assert closed == [True]
            assert not zoom.monitor._model_attached and not zoom.monitor._timer.isActive()
            source.append_batch(batch(source.sample_count, 40))
            assert survivor.monitor._has_received_data
            assert survivor.monitor._model_attached and source._timer.isActive()
            source.set_rectify_mode("rms")
            zoom.close()
            assert closed == [True]
            dispose(zoom)
    finally:
        dispose(survivor)
        source.stop()
        dispose(source)


def test_direct_parent_or_view_destruction_removes_qt_receivers(app):
    source = EmgWaveformMonitor()
    source.append_batch(batch(0, 40))
    try:
        before = source.model.receivers(SIGNAL("appended(PyObject,int)"))
        parent = QWidget()
        zoom = EmgZoomDialog(source, parent)
        zoom.show()
        app.processEvents()
        timer = zoom.monitor._timer
        assert source.model.receivers(SIGNAL("appended(PyObject,int)")) == before + 1
        parent.deleteLater()
        QCoreApplication.sendPostedEvents(parent, QEvent.Type.DeferredDelete)
        assert not shiboken6.isValid(zoom) and not shiboken6.isValid(timer)
        assert source.model.receivers(SIGNAL("appended(PyObject,int)")) == before
        source.append_batch(batch(40, 40))
        source.set_signal_normalized(True)
        observer = EmgWaveformMonitor(model=source.model)
        model = observer.model
        dispose(source)
        model.append_batch(batch(80, 40))
        assert observer.sample_count == 120
        observer.stop()
        dispose(observer)
    finally:
        dispose(source)


def test_zoom_retains_history_after_source_destruction_and_delete_on_close(app):
    source = EmgWaveformMonitor()
    source.append_batch(batch(0, 40))
    zoom = EmgZoomDialog(source)
    zoom.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    zoom.show()
    app.processEvents()
    model = zoom.monitor.model
    dispose(source)
    model.append_batch(batch(40, 40))
    assert zoom.monitor.sample_count == 80
    zoom.reject()
    QCoreApplication.sendPostedEvents(zoom, QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(zoom)
    assert model.receivers(SIGNAL("appended(PyObject,int)")) == 0


def test_workbench_releases_shared_history_on_destruction(app):
    window = EmgMainWindow()
    model = window.waveform_monitor.model
    try:
        zoom = window.open_emg_zoom_dialog()
        assert zoom.monitor.model is model
        zoom.close()
        assert shiboken6.isValid(model)
    finally:
        dispose(window)
    assert not shiboken6.isValid(model)


def test_sync_shares_cache_but_theme_resize_and_views_stay_independent(app):
    source = EmgWaveformMonitor()
    target = EmgWaveformMonitor()
    source.append_batch(batch(0, 12000))
    try:
        target.sync_from(source)
        assert source.model is target.model
        assert not target._timer.isActive()  # Hidden views retain data without periodic wakeups.
        expected = source.envelope(720)
        assert target.envelope(720) is expected
        target.set_theme("dark")
        target.resize(960, 600)
        target.set_compare_layout("overlay")
        target.set_per_channel_scale(True)
        assert target.envelope(720) is expected
        assert target.envelope(960) is not expected
        assert source._theme == "light" and source.compare_layout == "stacked"
        target.set_display_mode("raw")
        assert target.envelope(720) is not expected
        assert source.envelope(720) is expected
    finally:
        target.release_history()
        dispose(target)
        source.stop()
        dispose(source)


def test_model_rejects_non_owner_thread_writes_without_mutation(app):
    model = EmgRingBufferModel()
    errors = []

    def write():
        try:
            model.append_batch(batch(0, 40))
        except RuntimeError as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=write)
    thread.start()
    thread.join()
    assert errors and "owning GUI thread" in errors[0]
    assert model.count == model.write_batches == 0
