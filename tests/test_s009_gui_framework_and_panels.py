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
    sample_rate_hz=2000, resampler=EmgResamplerConfig(enabled=False),
))], indirect=True)
def test_live_emg_controls_round_trip_config(window: EmgMainWindow) -> None:
    panel = window.processing_panel
    updates: list[dict] = []
    panel.update_requested.connect(updates.append)
    panel.highcut.spinbox.setValue(810)
    panel.lowcut.slider.setValue(6980)
    assert panel.lowcut.spinbox.value() == 698
    panel.lowcut.spinbox.setValue(700)
    assert panel.lowcut.slider.value() == 7000

    # Both edges must remain valid when the device rate is lowered.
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
    filters = window.processing_panel
    cfg = window.config.emg
    assert (panel.sample_rate.value(), panel.target_sample_rate.value()) == (1000, 500)
    assert panel.max_interp_gap.value() == 5.0
    assert panel.resampling_enabled.isChecked() and filters.bandpass.isChecked()
    assert filters.notch.currentData() == "none" and window.filter_warning.isHidden()

    panel.sample_rate.spinbox.setValue(2000)
    panel.target_sample_rate.spinbox.setValue(1800)
    panel.max_interp_gap.spinbox.setValue(7.5)
    assert (cfg.effective_sample_rate_hz, filters.highcut.spinbox.maximum()) == (1800, 895)
    panel.sample_rate.spinbox.setValue(1000)
    assert panel.target_sample_rate.value() == cfg.effective_sample_rate_hz == 1000
    assert panel.target_sample_rate.spinbox.maximum() == 1000
    assert not panel.upsampling_hint.isHidden() and "带宽" in panel.upsampling_hint.text()
    panel.allow_static_upsampling.click()
    panel.target_sample_rate.spinbox.setValue(1500)
    assert cfg.resampler.allow_static_upsampling and cfg.effective_sample_rate_hz == 1500
    assert not panel.upsampling_hint.isHidden()
    assert AppConfig.from_dict(window.config.to_dict()).emg == cfg
    panel.allow_static_upsampling.click()
    assert not cfg.resampler.allow_static_upsampling and cfg.effective_sample_rate_hz == 1000
    gap = panel.max_interp_gap.spinbox
    assert (gap.minimum(), gap.maximum()) == (1, 8)

    panel.target_sample_rate.spinbox.setValue(500)
    panel.resampling_enabled.setChecked(False)
    assert cfg.effective_sample_rate_hz == 1000
    assert filters.highcut.spinbox.maximum() == 495
    assert not panel.target_sample_rate.isEnabled() and not panel.max_interp_gap.isEnabled()
    assert window.drawer.isHidden() and window.filter_warning.isVisible()
    filters.bandpass.setChecked(False)
    assert window.filter_warning.isHidden()
    filters.notch.setCurrentIndex(filters.notch.findData("comb"))
    assert not window.filter_warning.isHidden()

    path = tmp_path / "config.json"
    window.config.save_json(path)
    assert AppConfig.load_json(path).emg == cfg
    assert not cfg.resampler.enabled and cfg.resampler.target_sample_rate_hz == 500
    assert cfg.resampler.max_interp_gap_ms == 7.5
    panel.resampling_enabled.setChecked(True)
    assert window.filter_warning.isHidden()
    assert filters.highcut.spinbox.maximum() == 245
    panel.target_sample_rate.spinbox.setValue(100)
    assert filters.highcut.value() == 45
    assert cfg.notch_strategy == "none"
    assert not filters.notch.model().item(filters.notch.findData("single")).isEnabled()
    assert EmgPipelineConfig.from_emg_config(cfg, effective_rate=True).fs == 100


@pytest.mark.parametrize("window", [AppConfig(emg=EmgConfig(
    resampler=EmgResamplerConfig(allow_static_upsampling=True, target_sample_rate_hz=1500),
))], indirect=True)
def test_sampling_lock_and_explicit_upsampling(window: EmgMainWindow) -> None:
    panel = window.ble_panel
    filters = window.processing_panel
    assert panel.target_sample_rate.value() == 1500
    assert panel.target_sample_rate.spinbox.maximum() == 4000
    panel.update_status({"is_connected": True, "is_streaming": False})
    panel.set_locked(True)
    controls = (panel.sample_rate, panel.target_sample_rate, panel.max_interp_gap,
                panel.resampling_enabled, panel.allow_static_upsampling)
    assert all(not control.isEnabled() and "停采后" in control.toolTip() for control in controls)
    assert not panel.lock_hint.isHidden() and filters.bandpass.isEnabled()
    panel.set_locked(False)
    assert panel.lock_hint.isHidden() and all(control.isEnabled() for control in controls)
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

    panel.update_status({
        "is_connected": True,
        "is_streaming": True,
        "quality_metrics": {"effective_hz": 1994.5, "non_positive_tick_count": 2},
        "sample_accounting": {"drop_overflow": 3},
    })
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
    task.trial_count.setValue(25)
    task.generate_button.click()
    assert view.plan is not None
    counts = Counter(item.gesture_code for item in view.plan.items)
    assert sum(counts.values()) == 20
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
