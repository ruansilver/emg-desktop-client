"""Offscreen checks for the S009 native workbench."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QMimeData, QPointF, Qt
from PySide6.QtGui import QDropEvent, QImage
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from emg_client.config.models import AppConfig, EmgConfig, EmgResamplerConfig
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.components.trial_list import DraggableTrialListWidget
from emg_client.platform_adapters.base import CameraDeviceInfo
from emg_client.platform_adapters.clock import host_monotonic_ns


@pytest.fixture
def window(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> Iterator[EmgMainWindow]:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    workbench = EmgMainWindow(getattr(request, "param", None))
    workbench.show()
    app.processEvents()
    yield workbench
    workbench.close()
    workbench.deleteLater()
    QCoreApplication.sendPostedEvents(workbench, QEvent.Type.DeferredDelete)


def test_workbench_theme_drawer_and_collapsible_panel(window: EmgMainWindow) -> None:
    assert window.config.gui.theme == "light"
    assert "#F2F5F7" in window.styleSheet()
    assert window.monitor_splitter.count() == 2
    assert window.drawer.isHidden()

    window.drawer_button.click()
    assert window.drawer.isVisible()
    assert window.ble_panel.expanded
    assert not window.processing_panel.expanded
    window.processing_panel.toggle.click()
    assert window.processing_panel.body.isVisible()
    assert window.processing_panel.toggle.arrowType() == Qt.ArrowType.DownArrow
    window.processing_panel.toggle.click()
    assert window.processing_panel.body.isHidden()

    window.theme_button.click()
    assert window.config.gui.theme == "dark"
    assert "#F2F5F7" not in window.styleSheet()
    window.theme_button.click()
    assert window.config.gui.theme == "light"

    window.drawer_button.click()
    assert window.drawer.isHidden()


@pytest.mark.parametrize("window", [AppConfig(emg=EmgConfig(
    sample_rate_hz=2000,
    resampler=EmgResamplerConfig(enabled=True, target_sample_rate_hz=2000),
))], indirect=True)
def test_live_emg_controls_round_trip_config(window: EmgMainWindow) -> None:
    panel = window.processing_panel
    window.ble_panel._downgrade_confirmer = lambda _plan: True
    updates: list[dict] = []
    panel.update_requested.connect(updates.append)
    panel.highcut.spinbox.setValue(810)
    panel.lowcut.slider.setValue(6980)
    assert panel.lowcut.spinbox.value() == 698
    panel.lowcut.spinbox.setValue(700)
    assert panel.lowcut.slider.value() == 7000

    # Both edges must remain valid when the device rate is lowered (confirmed via DEC-012).
    window.ble_panel.sample_rate.spinbox.setValue(1000)
    cfg = window.config.emg
    assert cfg.sample_rate_hz == 1000
    assert 0.1 <= cfg.bandpass_low_hz < cfg.bandpass_high_hz <= 495
    assert panel.highcut.spinbox.maximum() == 495
    assert panel.lowcut.value() == cfg.bandpass_low_hz

    panel.notch.setCurrentIndex(panel.notch.findData("single"))
    panel.notch_freq.setCurrentIndex(panel.notch_freq.findData(60.0))
    panel.rectify.setCurrentIndex(panel.rectify.findData("rms"))
    panel.normalize.setChecked(True)
    pipeline = EmgPipelineConfig.from_dict(updates[-1]["pipeline_config"])
    assert pipeline.fs == 1000
    assert pipeline.notch_strategy == "single"
    assert pipeline.notch_freq_hz == 60
    assert pipeline.rectify_mode == "rms"
    assert pipeline.normalize_mode == "scale"
    restored = AppConfig.from_dict(window.config.to_dict())
    assert EmgPipelineConfig.from_emg_config(restored.emg, effective_rate=True) == pipeline


def test_sampling_controls_follow_mode_and_round_trip(
    window: EmgMainWindow, tmp_path: Path,
) -> None:
    panel = window.ble_panel
    panel._downgrade_confirmer = lambda _plan: True
    filters = window.processing_panel
    cfg = window.config.emg
    # 1.2.1 default: 1000 Hz hardware -> 1000 Hz 1:1 slot-direct grid, notch off.
    assert (panel.sample_rate.value(), panel.target_sample_rate.value()) == (1000, 1000)
    assert panel.max_interp_gap.value() == 5.0
    assert filters.bandpass.isChecked()
    assert filters.notch.currentData() == "none" and window.filter_warning.isHidden()

    panel.sample_rate.spinbox.setValue(2000)
    assert panel.high_rate_hint.isHidden()  # Mock has no BLE throughput constraint.
    panel.target_sample_rate.spinbox.setValue(1800)
    panel.max_interp_gap.spinbox.setValue(7.5)
    assert (cfg.effective_sample_rate_hz, filters.highcut.spinbox.maximum()) == (1800, 895)
    panel.sample_rate.spinbox.setValue(1000)
    assert panel.target_sample_rate.value() == cfg.effective_sample_rate_hz == 1000
    assert panel.target_sample_rate.spinbox.maximum() == 1000
    assert panel.high_rate_hint.isHidden()
    assert AppConfig.from_dict(window.config.to_dict()).emg == cfg
    gap = panel.max_interp_gap.spinbox
    assert (gap.minimum(), gap.maximum()) == (1, 8)

    panel.target_sample_rate.spinbox.setValue(500)
    assert cfg.effective_sample_rate_hz == 500
    assert filters.highcut.spinbox.maximum() == 245

    path = tmp_path / "config.json"
    window.config.save_json(path)
    assert AppConfig.load_json(path).emg == cfg
    assert cfg.resampler.enabled and cfg.resampler.target_sample_rate_hz == 500
    assert cfg.resampler.max_interp_gap_ms == 7.5
    panel.target_sample_rate.spinbox.setValue(100)
    assert filters.highcut.value() == 45
    assert cfg.notch_strategy == "none"
    assert not filters.notch.model().item(filters.notch.findData("single")).isEnabled()
    assert EmgPipelineConfig.from_emg_config(cfg, effective_rate=True).fs == 100


def test_sampling_lock_and_explicit_upsampling(window: EmgMainWindow) -> None:
    panel = window.ble_panel
    filters = window.processing_panel
    assert panel.target_sample_rate.value() == 1000
    assert panel.target_sample_rate.spinbox.maximum() == 1000
    panel.update_status({"is_connected": True, "is_streaming": False})
    panel.set_locked(True)
    filters.set_locked(True)
    controls = (panel.sample_rate, panel.target_sample_rate, panel.max_interp_gap,
                panel.reorder_window)
    assert all(not control.isEnabled() for control in controls)
    assert not panel.lock_hint.isHidden() and not filters.bandpass.isEnabled()
    panel.set_locked(False)
    filters.set_locked(False)
    assert panel.lock_hint.isHidden() and all(control.isEnabled() for control in controls)
    assert filters.bandpass.isEnabled()
    panel.target_sample_rate.spinbox.setValue(750)
    assert window.config.emg.effective_sample_rate_hz == 750


def test_ble_selection_accepts_opaque_core_bluetooth_id(window: EmgMainWindow) -> None:
    panel = window.ble_panel
    panel.source.setCurrentIndex(panel.source.findData("ble"))
    assert not panel.connect_button.isEnabled()
    device_id = "95CC157C-F679-44BD-85EF-B1742F8D8740"
    panel.set_devices([{"name": "EMG", "device_id": device_id}])
    panel.device_row.device.setCurrentIndex(panel.device_row.device.findData(device_id))
    requests: list[dict] = []
    panel.connection_requested.connect(requests.append)
    panel.connect_button.click()
    assert requests[-1]["connect"] is True
    assert requests[-1]["emg_config"]["target_device_id"] == device_id

    status = {
        "is_connected": True,
        "is_streaming": True,
        "quality_metrics": {"effective_hz": 1994.5, "non_positive_tick_count": 2},
        "sample_accounting": {"drop_overflow": 3},
    }
    panel.update_status(status)
    assert panel.summary.property("tone") == "neutral"
    assert not panel.connection_ready
    now = host_monotonic_ns()
    panel.update_status({
        **status,
        "device_id": device_id,
        "preview_active": True,
        "first_packet_received": True,
        "ble_link_diagnostics": {
            "phase1_ready": True,
            "configured_rate_hz": panel.config.sample_rate_hz,
            "phase2_streaming": True,
            "active_stream_id": 1,
            "stream_started_mono_ns": now,
            "preview_deadline_ns": now + 2_000_000_000,
        },
    })
    assert panel.connection_ready
    assert panel.summary.property("tone") == "positive"
    assert panel.drops.property("tone") == "warning"
    assert panel.ticks.text().endswith(" 2")
    panel.connect_button.click()
    assert requests[-1]["connect"] is False


def test_camera_profile_and_video_toggle_round_trip(window: EmgMainWindow) -> None:
    panel = window.camera_panel
    assert not panel.backfill.isEnabled()
    panel.record.setChecked(True)
    assert panel.backfill.isEnabled()
    panel.backfill.setChecked(False)
    panel.record.setChecked(False)
    assert not panel.backfill.isEnabled()
    panel.record.setChecked(True)
    assert panel.backfill.isEnabled()
    assert not panel.backfill.isChecked()
    panel.backfill.setChecked(True)
    panel.fps.spinbox.setValue(120)
    resolution_index = next(
        index for index in range(panel.resolution.count())
        if panel.resolution.itemData(index) == (1280, 720)
    )
    panel.resolution.setCurrentIndex(resolution_index)
    panel.accelerator.setCurrentIndex(panel.accelerator.findData("cpu"))
    panel.workers.spinbox.setValue(4)
    camera = CameraDeviceInfo("usb:one", 2, "USB camera", "/dev/video2")
    panel.set_devices([camera])
    device_box = panel.device_row.device
    camera_index = next(
        index for index in range(device_box.count()) if device_box.itemData(index) == camera
    )
    device_box.setCurrentIndex(camera_index)

    vision = AppConfig.from_dict(window.config.to_dict()).vision
    assert vision.source_kind == "opencv"
    assert (vision.camera_id, vision.device_index, vision.device_path) == (
        "usb:one", 2, "/dev/video2",
    )
    assert (vision.width, vision.height, vision.target_fps) == (1280, 720, 120)
    assert (vision.accelerator_preference, vision.mediapipe_workers) == ("cpu", 4)
    assert vision.record_raw_video and vision.offline_full_frame_backfill


def test_same_name_cameras_are_distinct_and_switch_back_to_mock(window: EmgMainWindow) -> None:
    panel = window.camera_panel
    cameras = [
        CameraDeviceInfo(f"cam{i}", index, "Web Camera", f"/dev/video{index}")
        for i, index in enumerate((6, 8, 10))
    ]
    panel.set_devices(cameras)
    box = panel.device_row.device
    assert box.count() == 4
    assert len({box.itemText(i) for i in range(box.count())}) == 4
    changes = []
    panel.changed.connect(lambda: changes.append(panel.config.device_path))
    for camera in cameras:
        index = box.findData(camera)
        assert camera.device_path in box.itemText(index)
        box.setCurrentIndex(index)
        assert panel.config.source_kind == "opencv"
        assert panel.config.device_path == camera.device_path
        assert panel.config.device_index == camera.device_index
    box.setCurrentIndex(box.findData(None))
    assert panel.config.source_kind == "synthetic"
    assert panel.config.device_path is None
    assert changes == [camera.device_path for camera in cameras] + [None]


def test_camera_refresh_preserves_path_when_scan_ids_change(window: EmgMainWindow) -> None:
    panel = window.camera_panel
    first = CameraDeviceInfo("cam0", 6, "Web Camera", "/dev/video6")
    selected = CameraDeviceInfo("cam1", 8, "Web Camera", "/dev/video8")
    panel.set_devices([first, selected])
    box = panel.device_row.device
    box.setCurrentIndex(box.findData(selected))
    changes = []
    panel.changed.connect(lambda: changes.append(panel.config.camera_id))
    renumbered = CameraDeviceInfo("cam0", 8, "Web Camera", "/dev/video8")
    unrelated = CameraDeviceInfo("cam1", 10, "Web Camera", "/dev/video10")
    panel.set_devices([renumbered, unrelated])
    assert box.currentData() == renumbered
    assert panel.config.device_path == "/dev/video8"
    assert panel.config.camera_id == "cam0"
    assert changes == ["cam0"]
    panel.set_devices([renumbered, unrelated])
    assert changes == ["cam0"]


def test_camera_refresh_keeps_missing_selection_explicit(window: EmgMainWindow) -> None:
    panel = window.camera_panel
    selected = CameraDeviceInfo("cam0", 6, "Web Camera", "/dev/video6")
    panel.set_devices([selected])
    box = panel.device_row.device
    box.setCurrentIndex(box.findData(selected))
    changes = []
    panel.changed.connect(lambda: changes.append(panel.config.device_path))
    replacement = CameraDeviceInfo("cam0", 8, "Web Camera", "/dev/video8")
    panel.set_devices([replacement])
    assert box.currentData().device_path == "/dev/video6"
    assert "未发现" in box.currentText()
    assert panel.config.device_path == "/dev/video6"
    assert changes == []
    box.setCurrentIndex(box.findData(replacement))
    assert panel.config.device_path == "/dev/video8"
    assert changes == ["/dev/video8"]


class _InternalTrialDrop(QDropEvent):
    def __init__(self, view: DraggableTrialListWidget, source: int, target: int):
        self.view = view
        self.mime = QMimeData()
        self.mime.setData("application/x-emg-trial-row", str(source).encode("ascii"))
        super().__init__(
            QPointF(view.visualItemRect(view.item(target)).center()),
            Qt.DropAction.MoveAction,
            self.mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )

    def source(self) -> DraggableTrialListWidget:
        return self.view


def test_discrete_trial_drop_order_reaches_start_request(window: EmgMainWindow) -> None:
    task = window.task_panel
    assert task.discrete_section.isHidden()
    task.mode.setCurrentIndex(task.mode.findData("discrete"))
    assert not task.discrete_section.isHidden()
    task.subject_id.setText("Participant-12")
    task.hand_side.setCurrentIndex(task.hand_side.findData("left"))
    task.sub_mode.setCurrentIndex(task.sub_mode.findData("fixed_window"))
    task.strategy.setCurrentIndex(task.strategy.findData("sequential"))
    task.trial_count.setValue(4)
    task.generate_button.click()
    QApplication.processEvents()
    view = task.trial_list
    original = [view.item(row).data(Qt.ItemDataRole.UserRole) for row in range(4)]
    drop = _InternalTrialDrop(view, 0, 2)
    view.dropEvent(drop)
    assert drop.isAccepted()

    requests: list[dict] = []
    task.start_requested.connect(requests.append)
    task.start_button.click()
    request = requests[0]
    assert request["collection_mode"] == "discrete"
    assert request["subject_id"] == "Participant-12"
    assert request["hand_side"] == "left"
    assert request["trial_strategy"] == "sequential"
    trials = request["trial_plan"]
    assert [item["gesture_code"] for item in trials] == [
        original[2], original[1], original[0], original[3],
    ]
    assert [item["trial_no"] for item in trials] == [1, 2, 3, 4]
    assert window.config.discrete.sub_mode == "fixed_window"

    task.strategy.setCurrentIndex(task.strategy.findData("balanced_random"))
    max_sched = window.config.discrete.max_schedulable_actions
    task.trial_count.setValue(max_sched + 5)
    task.generate_button.click()
    assert view.plan is not None
    counts = Counter(item.gesture_code for item in view.plan.items)
    assert sum(counts.values()) == max_sched
    assert max(counts.values()) - min(counts.values()) <= 1


def test_gesture_catalog_asset_and_edits_update_scheduled_trials(
    window: EmgMainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = window.task_panel
    asset = tmp_path / "open.png"
    image = QImage(2, 2, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    assert image.save(str(asset))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(asset), ""))
    task.label_name.setText("打开手掌")
    task.choose_asset_button.click()
    task.save_label_button.click()
    code = task.labels.currentData()
    assert code is not None
    label = task.catalog.get_label(code)
    assert label is not None and label.asset_path == str(asset)

    task.strategy.setCurrentIndex(task.strategy.findData("sequential"))
    task.trial_count.setValue(task.labels.count() - 1)
    task.generate_button.click()
    task.label_name.setText("伸展手掌")
    task.clear_asset_button.click()
    task.save_label_button.click()
    assert task.trial_list.plan is not None
    [trial] = [item for item in task.trial_list.plan.items if item.gesture_code == code]
    assert (trial.gesture_name, trial.asset_path) == ("伸展手掌", None)
    config_path = tmp_path / "config.json"
    window.config.save_json(config_path)
    [persisted] = [
        item for item in AppConfig.load_json(config_path).discrete.labels if item.code == code
    ]
    assert (persisted.name, persisted.asset_path) == ("伸展手掌", None)

    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    task.delete_label_button.click()
    assert task.catalog.get_label(code) is None
    assert task.trial_list.plan is not None
    assert all(item.gesture_code != code for item in task.trial_list.plan.items)


def test_processing_summary_follows_stages_and_output_unit(window: EmgMainWindow) -> None:
    panel = window.processing_panel
    help_for = panel.hover_help.resolve_text
    assert panel.summary.text() == "带通 · µV"
    assert "0.15 秒" in panel.processing_hint.text()
    assert "20～450 Hz" in help_for(panel.bandpass)
    assert "阶数越高" in help_for(panel.order.spinbox)
    assert "绝对值" in help_for(panel.rectify) and "均方根" in help_for(panel.rectify)
    panel.bandpass.click()
    assert panel.summary.text() == "未启用预处理 · µV"
    assert "无需预热" in panel.processing_hint.text()
    assert "先勾选" in help_for(panel.order)
    for mode, title in (("full_wave", "全波整流"), ("rms", "RMS")):
        panel.rectify.setCurrentIndex(panel.rectify.findData(mode))
        assert panel.summary.text() == f"{title} · µV"
        assert "无需预热" in panel.processing_hint.text()
    panel.normalize.click()
    assert panel.summary.text() == "归一化 · 无量纲"
    assert "RMS → 归一化" in panel.processing_hint.text()
    panel.rectify.setCurrentIndex(panel.rectify.findData("none"))
    assert "RMS" not in panel.processing_hint.text()
    assert panel.summary.text() == "归一化 · 无量纲"
    panel.normalize.click()
    assert panel.summary.text() == "未启用预处理 · µV"


@pytest.mark.parametrize("strategy", ["single", "comb"])
def test_filter_help_uses_segmented_grid_and_override(window: EmgMainWindow, strategy: str) -> None:
    panel = window.processing_panel
    help_for = panel.hover_help.resolve_text
    panel.notch.setCurrentIndex(panel.notch.findData(strategy))
    panel.notch_freq.setCurrentIndex(panel.notch_freq.findData(60.0))
    assert "60 Hz" in help_for(panel.notch)
    assert "带内谐波" in help_for(panel.notch_freq)
    assert "预热 1 秒（默认）" in help_for(panel.notch)
    panel.config.warmup_seconds = 0.35
    panel.refresh_sampling()
    for text in (help_for(panel.notch), panel.processing_hint.text()):
        assert "0.35 秒" in text and "默认" not in text and "1 秒" not in text
    grid = window.ble_panel.target_sample_rate.spinbox
    grid.setValue(615)
    assert "615 Hz" in help_for(panel.highcut) and "302.5 Hz" in help_for(panel.highcut)
    # 215 samples on this grid, not the requested 350 ms or 350 hardware samples.
    assert "0.3496 秒" in help_for(panel.notch) and "0.3496 秒" in panel.processing_hint.text()
    panel.config.warmup_seconds = 0.0
    panel.refresh_sampling()
    assert "无需预热" in help_for(panel.notch)
    assert "短试次" not in help_for(panel.notch)
    panel.bandpass.click()
    assert not window.waveform_monitor.is_preprocessing_disabled
    grid.setValue(100)
    assert "预处理已停用" in window.waveform_monitor.processing_label.text()
    assert "45 Hz" in help_for(panel.notch)
    assert panel.notch.currentData() == "none" and "陷波" not in panel.summary.text()
    panel.set_locked(True)
    assert all("锁定" in help_for(w) for w in panel.hover_help.registered_widgets)


def test_unavailable_comb_does_not_hide_single_notch_warmup(window: EmgMainWindow) -> None:
    panel = window.processing_panel
    window.ble_panel.target_sample_rate.spinbox.setValue(110)
    help_for = panel.hover_help.resolve_text
    assert "可改用单频陷波" in help_for(panel.notch)
    panel.notch.setCurrentIndex(panel.notch.findData("single"))
    assert "预热 1 秒" in help_for(panel.notch)


def test_invalid_saved_comb_does_not_claim_active_processing(window: EmgMainWindow) -> None:
    panel = window.processing_panel
    panel.config.notch_strategy = "comb"
    panel.config.bandpass_high_hz = panel.config.notch_freq_hz
    panel.refresh_sampling()
    assert panel.summary.text() == "设置无效"
    assert "请检查" in panel.hover_help.resolve_text(panel.notch)
    assert panel.config.bandpass_high_hz == panel.config.notch_freq_hz
    panel.notch.setCurrentIndex(panel.notch.findData("none"))
    assert panel.summary.text() == "带通 · µV"


def test_motion_help_direction_and_invalid_pair_priority(window: EmgMainWindow) -> None:
    panel = window.task_panel.motion_section
    help_for = panel.hover_help.resolve_text
    for mode, prefix, weight in (
        ("finger_wrist", "finger", "深度抖动"),
        ("whole_hand", "image", "变大或变小"),
    ):
        panel.mode.setCurrentIndex(panel.mode.findData(mode))
        on = panel.controls[f"{prefix}_motion_on"]
        off = panel.controls[f"{prefix}_motion_off"]
        assert "更容易" in help_for(on) and on.suffix().strip() in help_for(on)
        assert "越难判定" in help_for(off) and "低于开始阈值" in help_for(off)
        assert weight in help_for(panel.controls[f"{prefix}_z_weight"])
        old = off.value()
        off.setValue(on.value())
        assert "必须严格小于" in help_for(off)
        assert help_for(off) == help_for(on)
        panel.apply_button.click()
        assert help_for(off) in panel.status.text()
        off.setValue(old)
        assert "越难判定" in help_for(off)
    for name, expected in (
        ("min_motion_duration_ms", "净位移"),
        ("min_still_duration_ms", "原始速度和平滑速度"),
        ("motion_ema_tau_s", "更晚"),
        ("max_tracking_gap_ms", "重新检测"),
    ):
        assert expected in help_for(panel.controls[name])
    assert all(".csv" not in help_for(w) for w in panel.controls.values())
    assert "events_timing.csv" in panel.event_hint.text() and "截断" in panel.event_hint.text()
    assert "完整动作写入 events.csv" in panel.event_hint.text()


def test_recording_and_backfill_help_follows_actual_options(window: EmgMainWindow) -> None:
    panel = window.camera_panel
    help_for = panel.hover_help.resolve_text
    panel.config.recording_buffer_bytes = 96 * 1024**2
    panel.fps.spinbox.setValue(60)
    panel.update_status({"is_streaming": True, "preview_enabled": True,
                         "diagnostics": {"capture_fps": 23.5}})
    assert "目标帧率设为 60 FPS" in help_for(panel.fps.spinbox)
    assert "23.5 FPS" in panel.summary.text()
    assert "实际帧率请看预览" in help_for(panel.mjpeg)
    assert "优先使用的处理器" in help_for(panel.accelerator)
    assert "缓冲预算为 96 MiB" in help_for(panel.record)
    assert "先勾选" in help_for(panel.backfill) and not panel.backfill.isEnabled()
    panel.record.click()
    assert "不包含在实验压缩包中" in help_for(panel.record)
    assert "补算未开启" in panel.record_hint.text() and "未开启" in help_for(panel.workers)
    assert "开启后" in help_for(panel.backfill)
    panel.backfill.click()
    panel.workers.spinbox.setValue(3)
    assert "每一帧" in help_for(panel.backfill) and "更长时间" in panel.record_hint.text()
    assert "3 个进程" in help_for(panel.workers) and "只影响停止采集后" in help_for(panel.workers)
    assert all("漏检" not in help_for(w) for w in panel.hover_help.registered_widgets)
    panel.set_locked(True)
    assert all("锁定" in help_for(w) for w in panel.hover_help.registered_widgets)
    panel.set_locked(False)
    panel.record.click()
    assert not panel.backfill.isChecked() and not panel.config.offline_full_frame_backfill
    assert "先勾选" in help_for(panel.backfill) and "未开启" in help_for(panel.workers)


def test_mode_hints_do_not_promise_saving_or_resume_in_other_modes(window: EmgMainWindow) -> None:
    task = window.task_panel
    window.open_drawer_section("task")
    assert "没有定时上限" in task.continuous_hint.text()
    assert "超过 1 小时只能保存在本机" in task.continuous_hint.text()
    assert "尝试保存" in task.continuous_hint.text() and not task.discrete_hint.isVisible()
    resume = task.emg_only_auto_resume
    task.mode.setCurrentIndex(task.mode.findData("emg_only"))
    assert not task.continuous_hint.isVisible() and not task.discrete_hint.isVisible()
    assert "无需摄像头" in task.emg_only_hint.text()
    assert "不记录动作标签" in task.emg_only_hint.text()
    assert "只保存在本机" in task.emg_only_hint.text()
    assert "6 小时" not in task.emg_only_hint.text()
    assert "尝试保存" in resume.toolTip() and not resume.isChecked()
    resume.click()
    assert "尝试重连" in resume.toolTip() and "波形留空" in task.emg_only_hint.text()
    task.set_active(True)
    assert "锁定" in resume.toolTip() and not resume.isEnabled()
    task.set_active(False)
    task.mode.setCurrentIndex(task.mode.findData("discrete"))
    assert not resume.isChecked() and not resume.isVisible() and not task.emg_only_hint.isVisible()
    assert task.discrete_hint.isVisible() and "不计入完整试次" in task.discrete_hint.text()
    assert "尝试保存" in task.discrete_hint.text()
    task.mode.setCurrentIndex(task.mode.findData("emg_only"))
    assert "尝试重连" not in task.emg_only_hint.text() and "尝试保存" in resume.toolTip()
