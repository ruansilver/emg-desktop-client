"""Camera selection, capture format, MediaPipe settings, and 500 ms hover help."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QFormLayout, QPushButton

from emg_client.config.models import (
    MAX_VISION_TARGET_FPS,
    MIN_VISION_TARGET_FPS,
    VisionConfig,
)
from emg_client.gui.components import (
    CollapsibleSectionCard,
    DeviceSelectorRow,
    HoverHelpManager,
    LabeledSliderSpin,
)
from emg_client.gui.panels.controls import combo
from emg_client.platform_adapters.base import CameraDeviceInfo


def _camera_label(device: CameraDeviceInfo) -> str:
    location = device.device_path or f"设备 {device.device_index + 1}"
    return f"{device.display_name} · {location}"


class CameraVisionPanel(CollapsibleSectionCard):
    changed = Signal()
    scan_requested = Signal()
    preview_requested = Signal()

    def __init__(self, config: VisionConfig):
        super().__init__("摄像头与 MediaPipe", "待机")
        self.config = config
        self._locked = False
        self.hover_help = HoverHelpManager(self)
        self._devices: list[CameraDeviceInfo] = []
        self.device_row = DeviceSelectorRow("摄像头")
        sizes = [
            (f"{w} × {h}", (w, h))
            for w, h in ((640, 480), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160))
        ]
        dimensions = (config.width, config.height)
        if dimensions not in [value for _, value in sizes]:
            sizes.append((f"{config.width} × {config.height}", dimensions))
        self.resolution = combo("分辨率", sizes, dimensions)
        # MON-09/15: unify camera frame-rate unit to FPS (15..120 FPS, default 30 FPS).
        self.fps = LabeledSliderSpin(
            "目标帧率",
            MIN_VISION_TARGET_FPS,
            MAX_VISION_TARGET_FPS,
            config.target_fps,
            suffix=" FPS",
        )
        self.mjpeg = QCheckBox("优先使用 MJPEG")
        self.mjpeg.setChecked(config.prefer_mjpeg)
        self.accelerator = combo(
            "加速策略",
            (("自动", "auto"), ("仅 CPU", "cpu"), ("优先 GPU", "gpu")),
            config.accelerator_preference,
        )
        self.workers = LabeledSliderSpin(
            "离线补算推理 Worker 数", 1, max(16, config.mediapipe_workers), config.mediapipe_workers
        )
        self.record = QCheckBox("保存本地原始视频（开启才分配 192 MiB 缓冲）")
        self.record.setChecked(config.record_raw_video)
        self.backfill = QCheckBox("采集后全帧离线补算（默认关闭）")
        self.backfill.setChecked(config.offline_full_frame_backfill)
        self._select_devices()
        self.backfill.setEnabled(self.record.isChecked())

        self.body_layout.addWidget(self.device_row)
        self.preview_button = QPushButton("重新加载预览")
        self.preview_button.clicked.connect(self.preview_requested)
        self.body_layout.addWidget(self.preview_button)

        common_form = QFormLayout()
        common_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        common_form.setSpacing(8)
        common_form.addRow("分辨率", self.resolution)
        self.body_layout.addLayout(common_form)
        self.body_layout.addWidget(self.fps)
        self.body_layout.addWidget(self.record)

        self.advanced_section = CollapsibleSectionCard(
            "高级视觉与补算设置", expanded=False, subtle=True
        )
        self._adv_form = QFormLayout()
        self._adv_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self._adv_form.setSpacing(8)
        self._adv_form.addRow("加速策略", self.accelerator)
        self.advanced_section.body_layout.addLayout(self._adv_form)
        for control in (self.mjpeg, self.workers, self.backfill):
            self.advanced_section.body_layout.addWidget(control)
        self.body_layout.addWidget(self.advanced_section)

        self._register_hover_help()

        self.device_row.refresh.clicked.connect(self.scan_requested)
        self.device_row.device.currentIndexChanged.connect(self._device_changed)
        for control in (self.resolution, self.accelerator):
            control.currentIndexChanged.connect(self._update)
        for control in (self.fps, self.workers):
            control.value_changed.connect(self._update)
        for control in (self.mjpeg, self.record, self.backfill):
            control.toggled.connect(self._update)

    def _register_hover_help(self) -> None:
        self.hover_help.register(
            self.mjpeg,
            "在高分辨率摄像头采集时优先请求 MJPEG 压缩流，"
            "可显著降低 USB 带宽占用并稳住 30 FPS 实时采集。",
            self._dynamic_lock_help,
        )
        self.hover_help.register(
            self.accelerator,
            "MediaPipe 手部关键点推理加速策略（自动 / 仅 CPU / 优先 GPU）。"
            "日常 30 FPS 实时推理在主流桌面 CPU 上即可稳定跟上。",
            self._dynamic_lock_help,
            form=self._adv_form,
        )
        self.hover_help.register(
            self.workers,
            "仅用于采集结束后的离线全帧补算进程池，不影响日常 30 FPS 实时推理路径。"
            "未启用离线补算时不会常驻额外推理进程。",
            self._dynamic_workers_help,
        )
        self.hover_help.register(
            self.record,
            "将原始摄像头视频保存至本地 videos/ 目录（不会打入实验 ZIP）。"
            "日常实时 MediaPipe 解算已足够，默认关闭；"
            "仅开启本选项时才懒分配 192 MiB 视频帧缓冲（DEC-022）。",
            self._dynamic_record_help,
        )
        self.hover_help.register(
            self.backfill,
            "仅在实时推理算力不足掉帧且已保存本地原始视频时，停采后离线补算漏检帧。"
            "日常 30 FPS 实时推理已足够，默认关闭（DEC-022）。",
            self._dynamic_backfill_help,
        )

    def _dynamic_lock_help(self) -> str:
        if self._locked:
            return "采集进行中或正在预加载摄像头，视觉参数已锁定。"
        return ""

    def _dynamic_record_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定原始视频录制开关。"
        if self.record.isChecked():
            return "已开启保存本地原始视频，采集时将按需分配 192 MiB 视频缓冲并写盘。"
        return "当前关闭，零视频缓冲占用（不分配 192 MiB）。"

    def _dynamic_workers_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定离线补算 Worker 数。"
        if not (self.record.isChecked() and self.backfill.isChecked()):
            return "离线全帧补算当前关闭，本参数仅在启用离线补算池时生效。"
        return f"停采后将使用 {int(self.workers.value())} 个离线补算 Worker 补全漏检帧。"

    def _dynamic_backfill_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定离线补算开关。"
        if not self.record.isChecked():
            return "未勾选“保存本地原始视频”，离线全帧补算当前不可用。"
        return ""

    def set_devices(self, devices: list[CameraDeviceInfo]) -> None:
        self._devices = devices
        self._select_devices()
        active = self.device_row.device.currentData()
        if active is not None and (
            active.camera_id, active.device_index, active.device_path
        ) != (self.config.camera_id, self.config.device_index, self.config.device_path):
            self._device_changed()
        self.device_row.status.set_status(
            f"{len(devices)} 台" if devices else "无实体设备",
            "neutral" if devices else "warning",
        )

    def _select_devices(self) -> None:
        choices = [("模拟摄像头", None)]
        choices.extend((_camera_label(device), device) for device in self._devices)
        active_camera = None
        if self.config.source_kind == "opencv":
            # Scan-local cam numbers may be reassigned when another device disappears.
            active_camera = next(
                (
                    device for device in self._devices
                    if (device.device_path == self.config.device_path
                        if self.config.device_path
                        else device.camera_id == self.config.camera_id
                        if self.config.camera_id.startswith(("windows-", "macos-"))
                        else device.device_index == self.config.device_index)
                ),
                None,
            )
            if active_camera is None:
                active_camera = CameraDeviceInfo(
                    self.config.camera_id,
                    self.config.device_index,
                    self.config.device_path or f"摄像头 {self.config.device_index}",
                    self.config.device_path,
                )
                choices.append((f"未发现 · {_camera_label(active_camera)}", active_camera))
        self.device_row.set_options(choices, active_camera)
        box = self.device_row.device
        for index in range(box.count()):
            box.setItemData(index, box.itemText(index), Qt.ItemDataRole.ToolTipRole)
        box.setToolTip(box.currentText())
        self.device_row.status.set_status(
            "模拟" if active_camera is None else "摄像头",
            "mock" if active_camera is None else "neutral",
        )

    def _device_changed(self) -> None:
        self.device_row.device.setToolTip(self.device_row.device.currentText())
        device = self.device_row.device.currentData()
        cfg = self.config
        if device is None:
            cfg.source_kind, cfg.camera_id, cfg.device_index, cfg.device_path = (
                "synthetic",
                "cam0",
                0,
                None,
            )
        else:
            cfg.source_kind = "opencv"
            cfg.camera_id = device.camera_id
            cfg.device_index = device.device_index
            cfg.device_path = device.device_path
        self.device_row.status.set_status(
            "模拟" if device is None else "摄像头",
            "mock" if device is None else "neutral",
        )
        self.changed.emit()

    def _update(self) -> None:
        cfg = self.config
        cfg.width, cfg.height = self.resolution.currentData()
        cfg.target_fps = int(self.fps.value())
        cfg.prefer_mjpeg = self.mjpeg.isChecked()
        cfg.accelerator_preference = self.accelerator.currentData()
        cfg.mediapipe_workers = int(self.workers.value())
        cfg.record_raw_video = self.record.isChecked()
        if not cfg.record_raw_video and self.backfill.isChecked():
            self.backfill.blockSignals(True)
            self.backfill.setChecked(False)
            self.backfill.blockSignals(False)
        cfg.offline_full_frame_backfill = cfg.record_raw_video and self.backfill.isChecked()
        self.backfill.setEnabled(cfg.record_raw_video)
        self.changed.emit()

    def set_locked(self, locked: bool) -> None:
        self._locked = bool(locked)
        self.body.setEnabled(not self._locked)

    def update_status(self, payload: dict, *, fps_override: float | None = None) -> None:
        active = bool(payload.get("is_streaming"))
        fps = (
            float(fps_override)
            if fps_override is not None
            else float(payload.get("diagnostics", {}).get("capture_fps", 0.0) or 0.0)
        )
        preview = bool(payload.get("preview_enabled"))
        text = (
            f"{fps:.1f} FPS"
            if payload.get("session_active")
            else (f"预览 {fps:.1f} FPS" if preview and active else "待机")
        )
        self.summary.set_status(text, "positive" if active else "neutral")
