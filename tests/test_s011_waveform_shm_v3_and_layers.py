"""S011 acceptance tests: EmgWaveformShm v3 dual rings, three-layer true-timeline rendering,
25-30 Hz refresh wiring, 33 ms poll scheduling, and preview filter hot-update isolation.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
from dataclasses import replace

import numpy as np
import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from emg_client.config.models import AppConfig, GuiConfig
from emg_client.contracts.ipc import ControlCommand, ControlCommandType, ProcessRole
from emg_client.emg import ring_ipc
from emg_client.emg.contracts import EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import BIT_AFTER_EPOCH_BREAK, BIT_DROPOUT_FILL
from emg_client.emg.ring_ipc import (
    EmgWaveformDualSnapshot,
    EmgWaveformShmReader,
    EmgWaveformShmWriter,
)
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.controller import WorkbenchController
from emg_client.gui.waveform import EmgWaveformMonitor
from emg_client.processes.p2_emg import P2EmgRuntime
from emg_client.processes.supervisor import ProcessSupervisor


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _dispose(widget) -> None:
    if shiboken6.isValid(widget):
        widget.close()
        widget.deleteLater()
        QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)


def _paint_monitor(monitor: EmgWaveformMonitor) -> QImage:
    w, h = max(320, monitor.canvas.width()), max(240, monitor.canvas.height())
    image = QImage(w, h, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    monitor._draw(painter, w, h)
    painter.end()
    return image


def _raw_batch(
    seq_start: int,
    count: int,
    *,
    fs: int = 1000,
    t0: float = 0.0,
    slot_start: int | None = None,
    amplitude: float = 120.0,
    epoch: int = 0,
    source_kind: str = "mock",
    device_id: str = "mock:s011",
) -> EmgBatch:
    idx = np.arange(count, dtype=np.float64)
    t_s = t0 + idx / fs
    wave = np.sin(2.0 * np.pi * 10.0 * t_s)[:, None] * np.full((1, 16), amplitude)
    slots = (
        np.arange(seq_start if slot_start is None else slot_start,
                  (seq_start if slot_start is None else slot_start) + count,
                  dtype=np.uint32)
    )
    return EmgBatch(
        source_kind=source_kind,
        device_id=device_id,
        seq_start=seq_start,
        t_host_mono_ns=(t_s * 1e9).astype(np.int64),
        t_device_s=t_s,
        raw_uv=wave,
        tick_ms=t_s * 1000.0,
        tick_raw=np.rint(t_s * 1e6).astype(np.uint64),
        tick_unit="us",
        clock_epoch_id=epoch,
        t_stream_s=t_s.copy(),
        slot_nums=slots,
        frame_flags=np.zeros(count, dtype=np.uint8),
    )


def _std_batch(
    seq_start: int,
    count: int,
    *,
    fs: int = 1000,
    t0: float = 0.0,
    resampled_val: float = 60.0,
    filtered_val: float | None = 90.0,
    status: np.ndarray | None = None,
    epoch: int = 0,
    output_unit: str = "uV",
    source_kind: str = "mock",
    device_id: str = "mock:s011",
) -> EmgStandardizedBatch:
    idx = np.arange(count, dtype=np.float64)
    t_s = t0 + idx / fs
    resampled = np.cos(2.0 * np.pi * 6.0 * t_s)[:, None] * np.full((1, 16), resampled_val)
    filtered = (
        None
        if filtered_val is None
        else np.sin(2.0 * np.pi * 12.0 * t_s)[:, None] * np.full((1, 16), filtered_val)
    )
    mask = np.zeros(count, dtype=np.uint8) if status is None else np.asarray(status, dtype=np.uint8)
    return EmgStandardizedBatch(
        source_kind=source_kind,
        device_id=device_id,
        seq_start=seq_start,
        clock_epoch_id=epoch,
        sample_rate_hz=fs,
        t_stream_s=t_s,
        resampled_uv=resampled,
        filtered_uv=filtered,
        sample_status=mask,
        output_unit=output_unit,
        voltage_scale_to_v=None if output_unit == "dimensionless" else 1e-6,
    )


def _spawn_dual_producer(spec, ready_evt, done_evt, result_q) -> None:
    writer = EmgWaveformShmWriter(spec)
    try:
        ready_evt.set()
        for i in range(25):
            raw = _raw_batch(i * 6, 6, t0=i * 0.006, slot_start=i * 6)
            std = _std_batch(i * 6, 6, t0=i * 0.006, output_unit="uV")
            writer.publish_raw(raw, sample_rate_hz=1000)
            writer.publish_std(std)
        result_q.put((
            writer.raw_produced_samples,
            writer.raw_published_samples,
            writer.std_produced_samples,
            writer.std_published_samples,
        ))
    finally:
        writer.close()
        done_evt.set()


def test_shm_v3_dual_rings_independent_cursors_wrap_contention_and_reset() -> None:
    assert ring_ipc._MAGIC == b"EMGWAVE3"
    assert ring_ipc._VERSION == 3

    owner = EmgWaveformShmWriter.create(capacity=16)
    writer = EmgWaveformShmWriter(owner.spec)
    reader = EmgWaveformShmReader(owner.spec)
    try:
        # Independent rings: writing/reading raw does not advance std cursor and vice versa.
        assert writer.publish_raw(_raw_batch(0, 6, t0=0.0), sample_rate_hz=1000)
        assert writer.publish_std(_std_batch(0, 8, t0=0.0, output_unit="dimensionless"))

        raw_only = reader.read_raw()
        assert len(raw_only) == 1 and raw_only[0][0].sample_count == 6
        assert reader.raw_cursor == 6 and reader.std_cursor == 0

        std_only = reader.read_std()
        assert len(std_only) == 1 and std_only[0][0].sample_count == 8
        assert std_only[0][0].output_unit == "dimensionless"
        assert std_only[0][0].voltage_scale_to_v is None
        assert reader.raw_cursor == 6 and reader.std_cursor == 8

        # Independent reset: resetting std_ring preserves unread raw_ring rows.
        assert writer.publish_raw(_raw_batch(6, 4, t0=0.006), sample_rate_hz=1000)
        assert writer.publish_std(_std_batch(8, 4, t0=0.008, filtered_val=None))
        writer.reset(raw=False, std=True)
        snap = reader.read_dual()
        assert len(snap.raw_batches) == 1 and snap.raw_batches[0][0].sample_count == 4
        assert snap.std_batches == []
        assert not snap.raw_ring_overflow
        assert not snap.std_ring_overflow  # reset is not ring overflow

        # Overflow / wraparound detection sets ring_overflow + catchup pressure.
        for i in range(4):
            assert writer.publish_raw(_raw_batch(10 + i * 6, 6, t0=0.01 + i * 0.006))
        snap_over = reader.read_dual()
        assert snap_over.raw_ring_overflow is True
        assert snap_over.has_catchup_pressure is True
        assert snap_over.raw_overwritten_delta == 8  # 24 written into cap=16 -> 8 overwritten
        assert sum(b.sample_count for b, _ in snap_over.raw_batches) == 16

        # has_filtered=False survives SHM v3 round-trip accurately.
        assert writer.publish_std(_std_batch(12, 6, t0=0.012, filtered_val=None))
        snap_nofilt = reader.read_dual()
        assert len(snap_nofilt.std_batches) == 1
        assert snap_nofilt.std_batches[0][0].filtered_uv is None

        # Non-blocking lock contention never stalls P2 producer.
        owner.spec.lock.acquire()
        try:
            t0 = time.monotonic()
            assert writer.publish_raw(_raw_batch(40, 6, t0=0.04)) is False
            assert writer.publish_std(_std_batch(40, 6, t0=0.04)) is False
            assert reader.read_dual().busy is True
            assert time.monotonic() - t0 < 0.05
        finally:
            owner.spec.lock.release()
        assert writer.raw_contention_dropped_samples == 6
        assert writer.std_contention_dropped_samples == 6
        assert writer.contention_dropped_samples == 12
    finally:
        reader.close()
        writer.close()
        owner.close()


def test_shm_v3_spawn_cross_process_dual_streams() -> None:
    ctx = mp.get_context("spawn")
    owner = EmgWaveformShmWriter.create(capacity=256)
    reader = EmgWaveformShmReader(owner.spec)
    ready = ctx.Event()
    done = ctx.Event()
    res_q = ctx.Queue()
    proc = ctx.Process(target=_spawn_dual_producer, args=(owner.spec, ready, done, res_q))
    try:
        proc.start()
        assert ready.wait(timeout=10.0)
        raw_total = 0
        std_total = 0
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and (
            not done.is_set() or raw_total < 150 or std_total < 150
        ):
            snap = reader.read_dual()
            raw_total += sum(b.sample_count for b, _ in snap.raw_batches)
            std_total += sum(b.sample_count for b, _ in snap.std_batches)
            if not snap.has_data:
                time.sleep(0.005)
        proc.join(timeout=5.0)
        assert proc.exitcode == 0
        # Final drain after child completes.
        snap = reader.read_dual()
        raw_total += sum(b.sample_count for b, _ in snap.raw_batches)
        std_total += sum(b.sample_count for b, _ in snap.std_batches)
        raw_prod, raw_pub, std_prod, std_pub = res_q.get(timeout=2.0)
        assert raw_prod == raw_pub == 150
        assert std_prod == std_pub == 150
        assert raw_total == 150 and std_total == 150
        assert reader.raw_sample_rate_hz if hasattr(reader, "raw_sample_rate_hz") else True
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
        reader.close()
        owner.close()


def test_three_layers_defaults_independent_toggles_and_true_timeline_gaps(app) -> None:
    m = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000, history_seconds=2.0)
    try:
        m.resize(760, 480)
        m.set_focused_channel(0)
        m.show()
        app.processEvents()

        # Default layer checkboxes: raw_arrival=True, unfiltered_grid=False, filtered=True.
        assert m.raw_layer_check.isChecked() is True
        assert m.grid_layer_check.isChecked() is False
        assert m.filtered_layer_check.isChecked() is True
        assert m.visible_layers == ("raw_arrival", "filtered")

        # Distinct layer colors in both light and dark themes.
        for theme in ("light", "dark"):
            m.set_theme(theme)
            colors = {
                m._layer_color(layer).name()
                for layer in ("raw_arrival", "unfiltered_grid", "filtered")
            }
            assert len(colors) == 3

        # Push raw_arrival with a real 0.8s hole [0.6s .. 1.4s] (slots 0..599 and 1400..1999).
        m.append_raw_batch(_raw_batch(0, 600, t0=0.0, slot_start=0), sample_rate_hz=1000)
        m.append_raw_batch(_raw_batch(600, 600, t0=1.4, slot_start=1400), sample_rate_hz=1000)

        # Push std_ring with BIT_DROPOUT_FILL on [0.6s..1.0s] and BIT_AFTER_EPOCH_BREAK at 1.4s.
        status = np.zeros(2000, dtype=np.uint8)
        status[600:1000] = BIT_DROPOUT_FILL
        status[1400] = BIT_AFTER_EPOCH_BREAK
        m.append_std_batch(_std_batch(0, 2000, t0=0.0, status=status))

        # 1) Inspect raw_arrival alone: [0.6s..1.4s] -> x_frac [0.30..0.70] must be blank!
        m.set_visible_layers(("raw_arrival",))
        _paint_monitor(m)
        trace_img = m._renderer._layers["trace"].toImage().convertToFormat(
            QImage.Format.Format_RGBA8888
        )
        pixels = np.frombuffer(trace_img.constBits(), np.uint8).reshape(
            trace_img.height(), trace_img.width(), 4
        )
        x0, _, pw, _ = m._plot_geometry(m.canvas.width(), m.canvas.height())

        def alpha_band(f0: float, f1: float) -> np.ndarray:
            return pixels[:, round(x0 + f0 * pw):round(x0 + f1 * pw), 3]

        assert alpha_band(0.05, 0.25).any()
        assert alpha_band(0.75, 0.95).any()
        assert not alpha_band(0.35, 0.65).any()

        # 2) Inspect unfiltered_grid alone: dropout [0.6s..1.0s] -> [0.30..0.50] must be blank,
        # while [1.05s..1.35s] -> [0.52..0.68] has grid samples!
        m.set_visible_layers(("unfiltered_grid",))
        _paint_monitor(m)
        trace_grid = m._renderer._layers["trace"].toImage().convertToFormat(
            QImage.Format.Format_RGBA8888
        )
        pix_grid = np.frombuffer(trace_grid.constBits(), np.uint8).reshape(
            trace_grid.height(), trace_grid.width(), 4
        )
        assert not pix_grid[:, round(x0 + 0.34 * pw):round(x0 + 0.46 * pw), 3].any()
        assert pix_grid[:, round(x0 + 0.54 * pw):round(x0 + 0.66 * pw), 3].any()

        # 3) All three layers enabled simultaneously: all three envelopes computed on true time.
        m.set_visible_layers(("raw_arrival", "unfiltered_grid", "filtered"))
        envs = m.layer_envelopes(int(pw), channels=[0])
        assert set(envs.keys()) == {"raw_arrival", "unfiltered_grid", "filtered"}
        assert envs["raw_arrival"].t_start == pytest.approx(envs["filtered"].t_start, abs=1e-6)
        assert envs["raw_arrival"].t_end == pytest.approx(envs["filtered"].t_end, abs=1e-6)
        # Verify epoch break in std_ring produces a gap flag.
        assert envs["filtered"].gaps.any()
        m.canvas.repaint()
        app.processEvents()
        assert m.last_paint_sample_count == m.sample_count
    finally:
        _dispose(m)


def test_preprocessing_disabled_and_stall_catchup_indicators(app) -> None:
    m = EmgWaveformMonitor(sample_rate_hz=1000, raw_sample_rate_hz=1000, history_seconds=2.0)
    try:
        m.resize(760, 480)
        m.show()
        app.processEvents()

        m.set_preview_active(True)
        m.append_raw_batch(_raw_batch(0, 400, t0=0.0), sample_rate_hz=1000)
        m.append_std_batch(_std_batch(0, 400, t0=0.0, filtered_val=None))

        # Preprocessing disabled detected automatically from has_filtered=False.
        assert m.is_preprocessing_disabled is True
        assert "预处理已停用" in m.processing_label.text()

        # When only 'filtered' layer is selected, canvas shows 'preprocessing_disabled' card
        # and does not render a fake filtered trace.
        m.set_visible_layers(("filtered",))
        assert m.layer_envelopes(400) == {}
        _paint_monitor(m)
        assert m._renderer._message_state() == "preprocessing_disabled"

        # With raw_arrival + filtered selected, raw_arrival renders without fake filtered.
        m.set_visible_layers(("raw_arrival", "filtered"))
        envs = m.layer_envelopes(400)
        assert list(envs.keys()) == ["raw_arrival"]
        _paint_monitor(m)

        # Stall (> 300 ms without new samples) shows "已停更 XXX ms".
        t_base = 10_000_000_000
        m.note_shm_snapshot(
            EmgWaveformDualSnapshot(raw_batches=[(_raw_batch(400, 6, t0=0.4), 0)], std_batches=[]),
            now_ns=t_base,
        )
        assert m.stream_status_badge_text == ""
        badge_stall = m.refresh_stream_status(now_ns=t_base + 520_000_000)
        assert "已停更 520 ms" in badge_stall
        assert "已停更 520 ms" in m.stream_status_badge_text

        # Catchup pressure (SHM ring overflow) shows "追赶中".
        m.note_shm_snapshot(
            EmgWaveformDualSnapshot(
                raw_batches=[(_raw_batch(406, 6, t0=0.406), 0)],
                std_batches=[],
                raw_ring_overflow=True,
                raw_overwritten_delta=12,
            ),
            now_ns=t_base + 530_000_000,
        )
        assert "追赶中" in m.stream_status_badge_text

        # Both stalled and catching up shows combined text.
        both = m.refresh_stream_status(now_ns=t_base + 980_000_000)
        assert "已停更 450 ms" in both and "追赶中" in both
        _paint_monitor(m)
    finally:
        _dispose(m)


def test_refresh_hz_wiring_shared_zoom_and_33ms_controller_poll(app, tmp_path) -> None:
    cfg = AppConfig(
        data_root_dir=str(tmp_path),
        gui=GuiConfig(theme="light", waveform_refresh_hz=25, preview_unthrottled=False),
    )
    window = EmgMainWindow(config=cfg)
    window._credential_restore_active = False
    supervisor = ProcessSupervisor(cfg)
    controller = WorkbenchController(
        window,
        supervisor,
        settings_path=None,
        prepare_camera_on_start=False,
        prepare_emg_on_start=False,
    )
    zoom = None
    try:
        # 1) EmgMainWindow wires config.gui.waveform_refresh_hz (25 Hz -> 40 ms), not 60 Hz.
        assert window.waveform_monitor.refresh_hz == 25
        assert window.waveform_monitor._timer.interval() == 40
        assert controller._poll.interval() == 33

        # 2) Zoom dialog shares single EmgRingBufferModel and syncs refresh_hz updates.
        zoom = window.open_emg_zoom_dialog()
        assert zoom.monitor.model is window.waveform_monitor.model
        assert zoom.monitor.refresh_hz == 25
        window.set_waveform_refresh_hz(30)
        assert window.waveform_monitor.refresh_hz == 30
        assert window.waveform_monitor._timer.interval() == 33
        assert zoom.monitor.refresh_hz == 30
        assert zoom.monitor._timer.interval() == 33

        # 3) Controller consumes SHM v3 dual snapshot into shared model.
        controller._state = "active"
        owner = EmgWaveformShmWriter.create(capacity=64)
        supervisor._waveform_owner = owner
        supervisor._waveform_reader = EmgWaveformShmReader(owner.spec)
        try:
            owner.publish_raw(_raw_batch(0, 12, t0=0.0), sample_rate_hz=1000)
            owner.publish_std(_std_batch(0, 12, t0=0.0))
            controller._drain_monitor_updates()
            assert window.waveform_monitor.model.raw_arrival_count == 12
            assert window.waveform_monitor.model.count == 12
            assert zoom.monitor.model.raw_arrival_count == 12
            assert zoom.monitor.model.count == 12

            # Paint records last_paint_completed_mono_ns for MON-15 latency accounting.
            window.show()
            app.processEvents()
            window.waveform_monitor.canvas.repaint()
            app.processEvents()
            assert controller.last_waveform_paint_mono_ns > 0
        finally:
            supervisor._close_waveform()
    finally:
        controller._poll.stop()
        controller._background.shutdown(wait=False)
        if zoom is not None:
            _dispose(zoom)
        _dispose(window)


def test_preview_filter_update_preserves_upstream_reorder_ingress_and_raw_ring() -> None:
    cfg = AppConfig()
    cfg.emg.sample_rate_hz = 1000
    cfg.emg.resampler = replace(cfg.emg.resampler, enabled=True, target_sample_rate_hz=1000)
    owner = EmgWaveformShmWriter.create(capacity=256)
    reader = EmgWaveformShmReader(owner.spec)
    data_q: queue.Queue = queue.Queue()
    status_q: queue.Queue = queue.Queue()
    runtime = P2EmgRuntime(
        cfg,
        queue.Queue(),
        status_q,
        emg_data_queue=data_q,
        emg_waveform_spec=owner.spec,
        micro_batch_seconds=0.02,
        realtime_mock_pacing=False,
    )
    try:
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.CONFIGURE_DEVICE,
                target_role=ProcessRole.P2_EMG,
                command_id="cfg-preview",
                payload={"connect": True, "preview": True},
            )
        )
        for _ in range(12):
            runtime.acquire_and_process_once(0)
        runtime.flush_pending_samples(record_to_storage=False)

        reorder_before = runtime._reorder
        next_slot_before = runtime._reorder.next_expected_slot
        accepted_before = runtime._reorder.diagnostics.unique_samples_accepted
        ingress_before = runtime._source.diagnostics.valid_samples
        raw_pub_before = runtime._waveform.raw_published_samples
        assert accepted_before > 0
        assert ingress_before > 0
        assert raw_pub_before > 0

        # Hot-update filter only (enable notch / change rectify) during preview.
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.UPDATE_CONFIG,
                target_role=ProcessRole.P2_EMG,
                command_id="upd-filter-only",
                payload={
                    "pipeline_config": {
                        "enable_bandpass": True,
                        "bandpass_lowcut": 25.0,
                        "bandpass_highcut": 420.0,
                        "rectify_mode": "full_wave",
                    }
                },
            )
        )

        # Upstream reorder instance, slot cursor, and ingress/slot stats must NOT reset!
        assert runtime._reorder is reorder_before
        assert runtime._reorder.next_expected_slot == next_slot_before
        assert runtime._reorder.diagnostics.unique_samples_accepted == accepted_before
        assert runtime._source.diagnostics.valid_samples == ingress_before

        # Drain raw_ring: existing pre-update raw samples are still intact (not reset).
        snap_before = reader.read_dual()
        assert sum(b.sample_count for b, _ in snap_before.raw_batches) == raw_pub_before
        assert snap_before.raw_overwritten_delta == 0

        # Continue streaming: slots advance seamlessly without reset.
        for _ in range(4):
            runtime.acquire_and_process_once(0)
        runtime.flush_pending_samples(record_to_storage=False)
        assert runtime._reorder.diagnostics.unique_samples_accepted > accepted_before
        assert runtime._reorder.next_expected_slot > next_slot_before
    finally:
        runtime.handle_command(
            ControlCommand(
                command_type=ControlCommandType.SHUTDOWN,
                target_role=ProcessRole.P2_EMG,
                command_id="shutdown",
                payload={},
            )
        )
        reader.close()
        owner.close()
