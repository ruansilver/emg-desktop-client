"""S025 regression tests for centering, scrub zoom, multi-channel compare, and metadata editing."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QWidget

from emg_client.cloud.auth_client import AuthClient, CredentialStore
from emg_client.cloud.upload_worker import CloudUploadManager
from emg_client.config.models import AppConfig
from emg_client.emg.contracts import EmgBatch
from emg_client.gui.app import EmgZoomDialog
from emg_client.gui.session_management import SessionManagementPanel
from emg_client.gui.waveform import EmgWaveformMonitor
from emg_client.storage.sqlite_repo import SessionLedger
from tests.gui_wait import wait_panel, wait_until


class _MemoryCredentials(CredentialStore):
    def __init__(self) -> None:
        self.store: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.store.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.store[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        self.store.pop((service, username), None)


def _app() -> QApplication:
    app = QApplication.instance()
    return app if app is not None else QApplication([])


def _cleanup(app: QApplication, *widgets: QWidget) -> None:
    for w in widgets:
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(w, QEvent.Type.DeferredDelete)
    app.processEvents()


def _batch(
    *,
    seq_start: int,
    count: int,
    raw_fn=None,
    filtered_fn=None,
) -> EmgBatch:
    idx = np.arange(seq_start, seq_start + count, dtype=np.float64)[:, None]
    if raw_fn is None:
        raw = np.broadcast_to(np.sin(idx * 0.05) * 100.0, (count, 16)).copy()
    else:
        raw = raw_fn(idx)
    if filtered_fn is None:
        filtered = raw.copy()
    else:
        filtered = filtered_fn(idx)
    t_ns = (seq_start + np.arange(count, dtype=np.int64)) * 1_000_000
    t_s = t_ns.astype(np.float64) * 1e-9
    return EmgBatch(
        source_kind="mock",
        device_id="00:11:22:33:44:55",
        seq_start=seq_start,
        t_host_mono_ns=t_ns,
        t_device_s=t_s,
        raw_uv=raw,
        filtered_uv=filtered,
    )


def _create_session_zip(
    root: Path,
    *,
    session_id: str = "sess-meta-001",
    mode: str = "discrete",
    subject_id: str | None = None,
    hand_side: str = "left",
    task: str | None = None,
    notes: str | None = None,
) -> Path:
    sessions_dir = root / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    zip_path = sessions_dir / f"{session_id}.zip"
    emg_bytes = b"seq_num,ch01\n0,1.25\n1,2.50\n"
    quality_obj = {
        "quality_grade": "TRACKED",
        "tracking_ratio": 1.0,
        "emg_loss_ratio": 0.0,
        "dropped_packets": 0,
    }
    quality_bytes = json.dumps(quality_obj).encode("utf-8")
    manifest = {
        "schema": "emg_session_bundle_v1",
        "session_id": session_id,
        "mode": mode,
        "source": "ble",
        "subject_id": subject_id,
        "hand_side": hand_side,
        "task": task,
        "created_utc": "2026-11-29T08:57:21Z",
        "emg_sample_rate_hz": 1000,
        "camera_fps": 30,
        "files": [
            {
                "role": "emg",
                "archive_name": "emg.csv",
                "sha256": hashlib.sha256(emg_bytes).hexdigest(),
                "size_bytes": len(emg_bytes),
            },
            {
                "role": "quality",
                "archive_name": "quality.json",
                "sha256": hashlib.sha256(quality_bytes).hexdigest(),
                "size_bytes": len(quality_bytes),
            },
        ],
        "quality": quality_obj,
    }
    if notes is not None:
        manifest["notes"] = notes

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("emg.csv", emg_bytes)
        zf.writestr("quality.json", quality_bytes)
    return zip_path


def test_single_channel_unipolar_and_dc_offset_are_vertically_centered() -> None:
    app = _app()
    monitor = EmgWaveformMonitor(history_seconds=2.0, sample_rate_hz=1000, refresh_hz=60)
    monitor.resize(720, 420)
    monitor.set_rectify_mode("rms")
    monitor.set_signal_normalized(True)
    monitor.set_display_mode("filtered")
    monitor.set_focused_channel(9)

    # Simulate RMS normalized EMG oscillating between +4.0 and +11.0 (like operator screenshot).
    monitor.append_batch(
        _batch(
            seq_start=0,
            count=1500,
            filtered_fn=lambda idx: np.broadcast_to(
                7.5 + 3.5 * np.sin(idx * 0.04), (idx.shape[0], 16)
            ).copy(),
        )
    )
    monitor.show()
    app.processEvents()

    y_low, y_high = monitor.display_y_bounds(9)
    assert y_low < 0.0 < y_high, f"expected explicit 0 axis inside ({y_low}, {y_high})"
    assert abs(y_low) <= 0.25 * y_high
    assert y_high <= 15.0

    # Verify painted waveform spans both upper & lower regions cleanly and includes top Y-unit.
    img = QImage(monitor.canvas.size(), QImage.Format.Format_ARGB32)
    monitor.canvas.render(img)
    plot_top = 20
    plot_bot = img.height() - 24
    mid_y = (plot_top + plot_bot) // 2
    from emg_client.gui.theme import get_theme_tokens

    tokens = get_theme_tokens("light")
    target_hex = tokens["signal"].lstrip("#")
    tr, tg, tb = int(target_hex[0:2], 16), int(target_hex[2:4], 16), int(target_hex[4:6], 16)
    upper_hits = 0
    lower_hits = 0
    for y in range(plot_top + 6, plot_bot - 6):
        row_hit = False
        for x in range(96, img.width() - 20, 4):
            c = img.pixelColor(x, y)
            if abs(c.red() - tr) <= 22 and abs(c.green() - tg) <= 22 and abs(c.blue() - tb) <= 22:
                row_hit = True
                break
        if row_hit:
            if y < mid_y:
                upper_hits += 1
            elif y > mid_y:
                lower_hits += 1
    assert upper_hits >= 10 and lower_hits >= 10, (upper_hits, lower_hits)

    # Top-left vertical Y-axis header must contain rendered ink (for "单位: 无量纲").
    bg_color = img.pixelColor(2, 2)
    header_ink = sum(
        1
        for x in range(10, 82)
        for y in range(3, 18)
        if img.pixelColor(x, y) != bg_color
    )
    assert header_ink >= 15

    # Verify DC-offset raw EMG (+1000 +- 40 uV) centers cleanly, while zero-centered stays sym.
    monitor.set_display_mode("raw")
    monitor.append_batch(
        _batch(
            seq_start=1500,
            count=2000,
            raw_fn=lambda idx: np.broadcast_to(
                1000.0 + 40.0 * np.sin(idx * 0.05), (idx.shape[0], 16)
            ).copy(),
        )
    )
    app.processEvents()
    raw_low, raw_high = monitor.display_y_bounds(9)
    assert raw_low > 900.0 and raw_high < 1100.0
    assert abs(0.5 * (raw_low + raw_high) - 1000.0) <= 10.0

    monitor.append_batch(_batch(seq_start=3500, count=2000))
    app.processEvents()
    sym_low, sym_high = monitor.display_y_bounds(9)
    assert abs(sym_low + sym_high) < 1e-6

    monitor.stop()
    _cleanup(app, monitor)


def test_hold_left_mouse_freezes_scrubs_zooms_and_release_resumes_live() -> None:
    app = _app()
    monitor = EmgWaveformMonitor(history_seconds=6.0, sample_rate_hz=1000, refresh_hz=60)
    monitor.resize(760, 420)
    monitor.set_display_mode("raw")
    monitor.append_batch(
        _batch(
            seq_start=0,
            count=6000,
            raw_fn=lambda idx: np.broadcast_to(idx, (idx.shape[0], 16)).copy(),
        )
    )
    monitor.show()
    app.processEvents()

    canvas = monitor.canvas
    center_pt = QPointF(canvas.width() * 0.55, canvas.height() * 0.5)

    # Left press inside plot starts scrub mode and freezes current inspected moment.
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        center_pt,
        center_pt,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(press)
    assert monitor.is_scrubbing is True
    assert monitor.pan_offset_samples == 0

    frozen_last_seq = int(monitor._seq[monitor._visible_indices()[-1]])
    assert frozen_last_seq == 5999

    # Streaming live batches while LMB is held must keep the frozen moment stationary.
    monitor.append_batch(
        _batch(
            seq_start=6000,
            count=300,
            raw_fn=lambda idx: np.broadcast_to(idx, (idx.shape[0], 16)).copy(),
        )
    )
    app.processEvents()
    assert monitor.pan_offset_samples == 300
    assert int(monitor._seq[monitor._visible_indices()[-1]]) == 5999

    # Horizontal drag rightward reveals earlier cached data (offset increases).
    drag_right = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPointF(center_pt.x() + 140.0, center_pt.y()),
        QPointF(center_pt.x() + 140.0, center_pt.y()),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mouseMoveEvent(drag_right)
    offset_after_drag = monitor.pan_offset_samples
    assert offset_after_drag > 300
    assert int(monitor._seq[monitor._visible_indices()[-1]]) < 5999

    # Mouse wheel zoom while holding LMB zooms anchored near cursor instead of resetting to 0.0 s.
    pre_vis = monitor._visible_indices()
    mid_cursor_seq = int(monitor._seq[pre_vis[len(pre_vis) // 2]])
    mid_pt = QPointF(68.0 + (canvas.width() - 80.0) * 0.5, center_pt.y())
    wheel_in = QWheelEvent(
        mid_pt,
        mid_pt,
        mid_pt.toPoint() * 0,
        mid_pt.toPoint() * 0 + type(mid_pt.toPoint())(0, 120),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    canvas.wheelEvent(wheel_in)
    assert monitor.view_seconds is not None
    assert monitor.view_seconds < 6.0
    post_vis = monitor._visible_indices()
    post_mid_seq = int(monitor._seq[post_vis[len(post_vis) // 2]])
    assert abs(post_mid_seq - mid_cursor_seq) <= 15

    # Release restores live tracking at latest moment (offset == 0).
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        mid_pt,
        mid_pt,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mouseReleaseEvent(release)
    assert monitor.is_scrubbing is False
    assert monitor.pan_offset_samples == 0
    assert int(monitor._seq[monitor._visible_indices()[-1]]) == 6299

    # Gutter click continues toggling single-channel focus without entering scrub mode.
    gutter_pt = QPointF(24.0, canvas.height() * 0.25)
    g_press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        gutter_pt,
        gutter_pt,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(g_press)
    assert monitor.is_scrubbing is False
    assert monitor.focused_channel is not None

    monitor.stop()
    _cleanup(app, monitor)


def test_zoom_dialog_multi_channel_stacked_and_overlay_comparison() -> None:
    app = _app()
    source = EmgWaveformMonitor(history_seconds=2.0, sample_rate_hz=1000, refresh_hz=60)
    def _multi_raw(idx: np.ndarray) -> np.ndarray:
        arr = np.zeros((idx.shape[0], 16), dtype=np.float64)
        arr[:, 0] = 40.0 * np.sin(idx[:, 0] * 0.05)
        arr[:, 3] = 400.0 * np.cos(idx[:, 0] * 0.04)
        arr[:, 8] = 120.0 + 30.0 * np.sin(idx[:, 0] * 0.03)
        return arr

    source.set_display_mode("raw")
    source.append_batch(_batch(seq_start=0, count=1000, raw_fn=_multi_raw))

    dialog = EmgZoomDialog(source)
    dialog.show()
    app.processEvents()

    # Select CH01, CH04, CH09 via channel chips for multi-channel comparison.
    dialog.set_compared_channels([0, 3, 8])
    app.processEvents()
    assert dialog.monitor.visible_channels == (0, 3, 8)
    assert dialog.monitor.focused_channel is None

    # Stacked shared scale vs independent per-channel scale.
    dialog.stacked_mode_btn.click()
    app.processEvents()
    assert dialog.monitor.compare_layout == "stacked"
    b0_shared = dialog.monitor.display_y_bounds(0)
    b3_shared = dialog.monitor.display_y_bounds(3)
    assert abs(b0_shared[1] - b3_shared[1]) < 1e-6

    dialog.per_ch_scale_btn.click()
    app.processEvents()
    assert dialog.monitor.per_channel_scale is True
    b0_ind = dialog.monitor.display_y_bounds(0)
    b3_ind = dialog.monitor.display_y_bounds(3)
    assert b3_ind[1] > b0_ind[1] * 3.0

    # Switch to overlay comparison mode.
    dialog.overlay_mode_btn.click()
    app.processEvents()
    assert dialog.monitor.compare_layout == "overlay"
    img = QImage(dialog.monitor.canvas.size(), QImage.Format.Format_ARGB32)
    dialog.monitor.canvas.render(img)
    assert not img.isNull()

    # Preset quick buttons & backwards-compatible all_btn / focus_ch_btn still work cleanly.
    dialog.all_btn.click()
    app.processEvents()
    assert dialog.monitor.visible_channels is None
    assert dialog.monitor.focused_channel is None

    dialog.focus_ch_btn.click()
    app.processEvents()
    assert dialog.monitor.focused_channel == 0

    source.stop()
    _cleanup(app, dialog, source)


def test_session_metadata_editing_zip_sqlite_and_cloud_sync(tmp_path: Path) -> None:
    app = _app()
    data_root = tmp_path / "sessions"
    zip_path = _create_session_zip(
        tmp_path,
        session_id="sess-meta-001",
        subject_id=None,
        hand_side="left",
        task=None,
    )
    ledger = SessionLedger(data_root)
    ledger.initialize()
    record = ledger.register_bundle(zip_path)
    assert record.subject_id is None
    assert record.hand_side == "left"
    assert record.notes is None

    updated = ledger.update_session_metadata(
        "sess-meta-001",
        subject_id="S042",
        hand_side="right",
        task="Pinch Hold",
        notes="gel reapplied",
    )
    assert updated.subject_id == "S042"
    assert updated.hand_side == "right"
    assert updated.task == "Pinch Hold"
    assert updated.notes == "gel reapplied"
    assert updated.metadata_pending
    updated = ledger.sync_metadata("sess-meta-001")
    assert updated.sha256 == hashlib.sha256(zip_path.read_bytes()).hexdigest()

    # Verify manifest.json inside ZIP updated while preserving CSV data bytes.
    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["subject_id"] == "S042"
        assert manifest["hand_side"] == "right"
        assert manifest["task"] == "Pinch Hold"
        assert manifest["notes"] == "gel reapplied"
        assert manifest["mode"] == "discrete"
        assert b"0,1.25" in zf.read("emg.csv")

    # Verify fresh ledger rediscovering from disk reads back edited metadata.
    fresh_dir = tmp_path / "fresh_sessions"
    fresh_dir.mkdir()
    (fresh_dir / zip_path.name).write_bytes(zip_path.read_bytes())
    fresh = SessionLedger(fresh_dir)
    fresh.initialize()
    fresh.discover_bundles()
    found = fresh.list_sessions(search="reapplied")
    assert len(found) == 1
    assert found[0].subject_id == "S042"
    assert found[0].hand_side == "right"

    # Guard against mutating ZIP while an active upload/ingest job is running.
    ledger.save_upload_job(
        "job-001",
        "sess-meta-001",
        file_hash=updated.sha256,
        total_bytes=updated.size_bytes,
        bytes_sent=0,
        status="uploading",
    )
    with pytest.raises(RuntimeError):
        ledger.update_session_metadata("sess-meta-001", subject_id="BLOCKED")

    # Reset upload state to completed + mirrored for UI panel metadata & cloud sync test.
    ledger.save_upload_job(
        "job-001",
        "sess-meta-001",
        file_hash=updated.sha256,
        total_bytes=updated.size_bytes,
        bytes_sent=updated.size_bytes,
        status="completed",
        experiment_id="exp-9001",
    )
    ledger.set_uploaded("sess-meta-001", uploaded=True)
    ledger.upsert_cloud_mirror(
        "exp-9001",
        3,
        {
            "session_id": "sess-meta-001",
            "experiment_id": "exp-9001",
            "name": "Pinch Hold",
            "status": "READY",
            "mode": "discrete",
            "change_seq": 3,
        },
    )

    put_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path == "/api/v1/experiments/exp-9001":
            body = json.loads(request.content.decode("utf-8"))
            put_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "experiment_id": "exp-9001",
                    "name": body.get("name", "Pinch Hold"),
                    "description": body.get("description", ""),
                    "tags": body.get("tags", []),
                    "status": "READY",
                    "mode": "discrete",
                    "change_seq": 4,
                },
            )
        return httpx.Response(404)

    creds = _MemoryCredentials()
    api_client = AuthClient(
        "http://platform.test",
        device_label="desktop-client-01",
        credentials=creds,
        transport=httpx.MockTransport(handler),
    )
    creds.set_password(
        api_client.credential_service,
        api_client.device_label,
        json.dumps(
            {
                "access_token": "test-token",
                "refresh_token": "test-refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
            }
        ),
    )
    api_client.load_saved_session()
    upload_manager = CloudUploadManager(api_client, ledger)

    panel = SessionManagementPanel(
        AppConfig(data_root_dir=str(data_root)),
        upload_manager=upload_manager,
    )
    panel.refresh()
    wait_panel(panel)
    panel.show()
    app.processEvents()

    # The summary remains editable while the list only supports upload check marks.
    assert panel.summary_title_label.text() == "实验摘要（可编辑）"
    model = panel.table_model
    assert model.columnCount() == model.UPLOAD_COLUMN + 1
    assert model.flags(model.index(0, model.CHECK_COLUMN)) & Qt.ItemFlag.ItemIsUserCheckable
    assert not model.flags(model.index(0, model.SUBJECT_COLUMN)) & Qt.ItemFlag.ItemIsEditable
    assert not hasattr(panel, "edit_meta_button")
    assert not hasattr(panel, "meta_editor_panel")
    assert bool(panel.summary_session_label.alignment() & Qt.AlignmentFlag.AlignLeft)
    assert bool(panel.meta_subject_edit.alignment() & Qt.AlignmentFlag.AlignLeft)

    # Edit directly in right "实验摘要（可编辑）" card -> auto-saves without separate save button.
    panel.meta_subject_edit.setText("S099")
    panel.meta_subject_edit.editingFinished.emit()
    panel.meta_hand_combo.setCurrentIndex(panel.meta_hand_combo.findData("left"))
    panel.meta_task_edit.setText("Fist Flex")
    panel.meta_task_edit.editingFinished.emit()
    panel.meta_notes_edit.setPlainText("clean signal")
    panel.meta_notes_edit.editing_committed.emit()
    app.processEvents()
    wait_until(lambda: not panel._metadata_tokens)
    wait_panel(panel)

    saved = ledger.get_session("sess-meta-001")
    assert saved is not None
    assert saved.subject_id == "S099"
    assert saved.hand_side == "left"
    assert saved.task == "Fist Flex"
    assert saved.notes == "clean signal"
    assert model.index(0, model.SUBJECT_COLUMN).data() == "S099"

    # Add & remove tag
    panel.tag_name.setText("cohort")
    panel.tag_value.setText("v2")
    panel.save_tag_button.click()
    app.processEvents()
    wait_until(lambda: ledger.get_session("sess-meta-001").tags == {"cohort": "v2"})
    wait_panel(panel)
    assert ledger.get_session("sess-meta-001").tags == {"cohort": "v2"}

    # Trigger async cloud metadata sync and wait briefly for _net_executor completion.
    panel.meta_name_edit.setText("  握拳实验新名称  ")
    panel.sync_meta_button.click()
    for _ in range(40):
        app.processEvents()
        if put_payloads:
            break
        import time

        time.sleep(0.02)
    assert len(put_payloads) == 1
    assert put_payloads[0]["name"] == "握拳实验新名称"
    assert "Fist Flex" in (put_payloads[0].get("description") or "")
    assert "cohort:v2" in (put_payloads[0].get("tags") or [])

    panel.remove_session_tag("cohort")
    app.processEvents()
    wait_until(lambda: ledger.get_session("sess-meta-001").tags == {})
    assert ledger.get_session("sess-meta-001").tags == {}

    panel.shutdown()
    upload_manager.shutdown()
    _cleanup(app, panel)
