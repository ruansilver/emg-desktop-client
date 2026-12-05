"""BLE and mock selection with worker-driven status."""

from dataclasses import asdict, replace

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QCheckBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy

from emg_client.config.models import (
    MAX_HARDWARE_SAMPLE_RATE_HZ,
    MAX_TARGET_SAMPLE_RATE_HZ,
    MIN_HARDWARE_SAMPLE_RATE_HZ,
    MIN_TARGET_SAMPLE_RATE_HZ,
    EmgConfig,
)
from emg_client.emg.mock_source import DEFAULT_MOCK_DEVICE_ID
from emg_client.gui.components import (
    CollapsibleSectionCard,
    DeviceSelectorRow,
    LabeledSliderSpin,
    MetricBadge,
)
from emg_client.gui.panels.ble_scan_dialog import BleScanDialog
from emg_client.gui.panels.controls import combo


class BleDevicePanel(CollapsibleSectionCard):
    changed = Signal()
    source_changed = Signal(str)
    scan_requested = Signal()
    cancel_scan_requested = Signal()
    connection_requested = Signal(object)
    sampling_changed = Signal()

    def __init__(self, config: EmgConfig):
        super().__init__("EMG 设备", "未连接", expanded=True)
        self.setObjectName("emgDevicePanel")
        self.config = config
        self._connected = False
        self._busy = False
        self._locked = False
        self._scanning = False
        self.connection_ready = False
        self._maintaining = False
        self._previewing = False
        self._ble_devices: list[tuple[str, str]] = []
        self.scan_dialog = BleScanDialog(self)
        self.scan_dialog.scan_requested.connect(self.scan_requested)
        self.scan_dialog.stop_requested.connect(self.cancel_scan_requested)
        self.scan_dialog.connect_requested.connect(self._connect_scanned_device)

        self.source = combo(
            "数据源", (("Mock 模拟设备", "mock"), ("蓝牙腕带", "ble")), config.source_kind
        )
        self.tick_unit = combo(
            "设备时间戳单位", (("毫秒 (ms)", "ms"), ("微秒 (µs)", "us")), config.tick_unit
        )
        self.device_row = DeviceSelectorRow("EMG 设备")
        self.device_row.refresh.setText("扫描设备")
        self.sample_rate = LabeledSliderSpin(
            "硬件标称采样率",
            MIN_HARDWARE_SAMPLE_RATE_HZ,
            MAX_HARDWARE_SAMPLE_RATE_HZ,
            config.sample_rate_hz,
            suffix=" Hz",
        )
        self.resampling_enabled = QCheckBox("启用重采样")
        self.resampling_enabled.setChecked(config.resampler.enabled)
        self.allow_static_upsampling = QCheckBox("允许静态上采样兼容模式")
        self.allow_static_upsampling.setChecked(config.resampler.allow_static_upsampling)
        self.target_sample_rate = LabeledSliderSpin(
            "目标记录采样率",
            MIN_TARGET_SAMPLE_RATE_HZ,
            self._target_rate_limit(),
            config.resampler.target_sample_rate_hz,
            suffix=" Hz",
        )
        self.max_interp_gap = LabeledSliderSpin(
            "允许插值的最大缺失时长", 1, 8, config.resampler.max_interp_gap_ms,
            decimals=1, suffix=" ms",
        )
        self.upsampling_hint = QLabel(
            "上采样仅增加记录点数，有效带宽仍受硬件限制。"
            "可在「高级采样与链路诊断」中设置。"
        )
        self.upsampling_hint.setProperty("role", "caption")
        self.upsampling_hint.setWordWrap(True)
        self.target_sample_rate.setToolTip(self.upsampling_hint.text())
        self.lock_hint = QLabel("采集期间锁定，停采后可修改")
        self.lock_hint.setProperty("role", "caption")
        self.connect_button = QPushButton("连接")
        self.connect_button.setProperty("role", "accent")
        self.connect_button.setToolTip("连接或断开选中的 EMG 设备")
        self.rate = MetricBadge("设备均率")
        self.drops = MetricBadge("丢包")
        self.ticks = MetricBadge("异常 tick")

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setSpacing(8)
        form.addRow("数据源", self.source)
        self.body_layout.addLayout(form)
        self.body_layout.addWidget(self.device_row)
        self.device_details = QLabel()
        self.device_details.setProperty("role", "caption")
        self.device_details.setWordWrap(True)
        self.device_details.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.body_layout.addWidget(self.device_details)

        self.scan_status = QLabel("点击“扫描设备”查看周围腕带，选择后连接。")
        self.scan_status.setProperty("role", "caption")
        self.scan_status.setWordWrap(True)
        self.scan_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.body_layout.addWidget(self.scan_status)
        self.body_layout.addWidget(self.lock_hint)
        self.body_layout.addWidget(self.sample_rate)
        self.body_layout.addWidget(self.resampling_enabled)
        self.body_layout.addWidget(self.target_sample_rate)
        self.body_layout.addWidget(self.upsampling_hint)
        self.body_layout.addWidget(self.max_interp_gap)
        self.body_layout.addWidget(self.connect_button)

        self.link_summary = QLabel("连接后自动预览并保活，停止采集保持长连接。")
        self.link_summary.setProperty("role", "caption")
        self.link_summary.setWordWrap(True)
        self.link_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.body_layout.addWidget(self.link_summary)

        # Keep detailed protocol metrics and tick unit cleanly tucked in an expandable section.
        self.diagnostics_section = CollapsibleSectionCard(
            "高级采样与链路诊断", expanded=False, subtle=True
        )
        diag_form = QFormLayout()
        diag_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        diag_form.setSpacing(6)
        diag_form.addRow("时间戳单位", self.tick_unit)
        self.diagnostics_section.body_layout.addLayout(diag_form)
        self.diagnostics_section.body_layout.addWidget(self.allow_static_upsampling)
        self.link_status = QLabel("尚未建立连接。")
        self.link_status.setProperty("role", "caption")
        self.link_status.setWordWrap(True)
        self.diagnostics_section.body_layout.addWidget(self.link_status)
        stats = QHBoxLayout()
        stats.setSpacing(6)
        for badge in (self.rate, self.drops, self.ticks):
            stats.addWidget(badge)
        stats.addStretch(1)
        self.diagnostics_section.body_layout.addLayout(stats)
        self.body_layout.addWidget(self.diagnostics_section)

        self._set_options()
        self._refresh_enabled()
        self.source.currentIndexChanged.connect(self._source_changed)
        self.tick_unit.currentIndexChanged.connect(self._tick_unit_changed)
        self.device_row.device.currentIndexChanged.connect(self._device_changed)
        self.device_row.refresh.clicked.connect(self.scan_requested)
        self.sample_rate.value_changed.connect(self._sampling_edited)
        self.resampling_enabled.toggled.connect(self._sampling_edited)
        self.allow_static_upsampling.toggled.connect(self._sampling_edited)
        self.target_sample_rate.value_changed.connect(self._sampling_edited)
        self.max_interp_gap.value_changed.connect(self._gap_edited)
        self.connect_button.clicked.connect(self._connect_clicked)

    def _target_rate_limit(self) -> int:
        if self.allow_static_upsampling.isChecked() or not self.resampling_enabled.isChecked():
            return MAX_TARGET_SAMPLE_RATE_HZ
        return int(self.sample_rate.value())

    def _sampling_edited(self) -> None:
        self.config.sample_rate_hz = int(self.sample_rate.value())
        self.target_sample_rate.set_range(MIN_TARGET_SAMPLE_RATE_HZ, self._target_rate_limit())
        self.config.resampler = replace(
            self.config.resampler,
            enabled=self.resampling_enabled.isChecked(),
            allow_static_upsampling=self.allow_static_upsampling.isChecked(),
            target_sample_rate_hz=int(self.target_sample_rate.value()),
        )
        self._refresh_enabled()
        self.sampling_changed.emit()
        self.changed.emit()

    def _gap_edited(self, value: float) -> None:
        self.config.resampler = replace(self.config.resampler, max_interp_gap_ms=value)
        self.sampling_changed.emit()
        self.changed.emit()

    def _reset_link_display(self) -> None:
        self.connect_button.setText("连接")
        if self.connect_button.property("role") != "accent":
            self.connect_button.setProperty("role", "accent")
            self.connect_button.style().unpolish(self.connect_button)
            self.connect_button.style().polish(self.connect_button)
        self.summary.set_status("未连接", "neutral")
        self.link_summary.setText("连接后自动预览并保活，停止采集保持长连接。")
        self.link_status.setText("尚未建立连接。")
        self.rate.set_value("—")
        self.drops.set_value("0", "neutral")
        self.ticks.set_value("0", "neutral")

    def _source_changed(self) -> None:
        self.config.source_kind = self.source.currentData()
        self.config.target_device_id = None
        self._connected = False
        self.connection_ready = False
        self._maintaining = False
        self._previewing = False
        self._reset_link_display()
        self._set_options()
        self._refresh_enabled()
        self.source_changed.emit(self.config.source_kind)
        self.changed.emit()

    def _tick_unit_changed(self) -> None:
        self.config.tick_unit = self.tick_unit.currentData()
        self.sampling_changed.emit()
        self.changed.emit()

    def _device_changed(self) -> None:
        self.config.target_device_id = self.device_row.device.currentData()
        self._show_device_details()
        self._refresh_enabled()
        self.changed.emit()

    def _set_options(self) -> None:
        target = self.config.target_device_id
        if self.config.source_kind == "mock":
            mock_id = target or DEFAULT_MOCK_DEVICE_ID
            candidates = [("模拟腕带", mock_id)]
            self.device_row.set_options(candidates, mock_id)
            self.device_row.status.set_status("Mock", "mock")
            self._show_device_details()
            return
        candidates = [("请选择腕带", None), *self._ble_devices]
        if target and target not in {device_id for _, device_id in candidates}:
            candidates.append((target, target))
        self.device_row.set_options(candidates, target)
        self.device_row.status.set_status("BLE")
        self._show_device_details()

    def _show_device_details(self) -> None:
        box = self.device_row.device
        text = box.currentText() if self.config.source_kind == "ble" and box.currentData() else ""
        self.device_details.setText(text)
        self.device_details.setVisible(bool(text))
        box.setToolTip(text)

    def set_devices(self, devices: list[dict]) -> None:
        self.scan_dialog.set_devices(devices)
        self._ble_devices = [
            (
                f"{self._short_name(item.get('name'))} · {item['device_id']} · "
                + (f"{item['rssi']} dBm" if item.get("rssi") is not None else "RSSI未知"),
                item["device_id"],
            )
            for item in devices
        ]
        if not self._ble_devices or self.config.source_kind != "ble":
            self._set_options()
        else:
            box = self.device_row.device
            with QSignalBlocker(box):
                for name, device_id in self._ble_devices:
                    index = box.findData(device_id)
                    if index < 0:
                        box.addItem(name, device_id)
                    else:
                        box.setItemText(index, name)
            self._show_device_details()
        if not self._ble_devices and self.config.source_kind == "ble":
            self.device_row.status.set_status("未发现", "warning")
        elif self.config.source_kind == "ble":
            self.device_row.status.set_status(f"{len(self._ble_devices)} 台")

    @staticmethod
    def _short_name(raw_name: object) -> str:
        text = str(raw_name or "").strip()
        return "未命名腕带" if not text or text.lower() == "unknown" else text

    def _connect_scanned_device(self, identity: str) -> None:
        index = self.device_row.device.findData(identity)
        if index < 0:
            return
        self.device_row.device.setCurrentIndex(index)
        self._connect_clicked()

    def set_scan_status(self, text: str, payload: dict | None = None) -> None:
        self.scan_status.setText(text)
        self.scan_dialog.update_status(text, payload)

    def _connect_clicked(self) -> None:
        connecting = not (self._connected or self._maintaining)
        payload: dict[str, object] = {
            "connect": connecting,
            "emg_config": asdict(self.config),
        }
        if connecting:
            payload["preview"] = True
        self.connection_requested.emit(payload)

    def set_scanning(self, scanning: bool) -> None:
        self._scanning = scanning
        self.scan_dialog.set_scanning(scanning)
        self.device_row.refresh.setText("停止扫描" if scanning else "扫描设备")
        if scanning:
            self.device_row.status.set_status("扫描中", "warning")
        self._refresh_enabled()

    def set_locked(self, locked: bool) -> None:
        self._locked = locked
        for control in (
            self.sample_rate, self.target_sample_rate, self.max_interp_gap, self.resampling_enabled,
            self.source, self.tick_unit, self.allow_static_upsampling,
        ):
            control.setToolTip(self.lock_hint.text() if locked else "")
        if not locked:
            self.target_sample_rate.setToolTip(self.upsampling_hint.text())
        self.device_row.device.setToolTip(
            self.lock_hint.text() if locked else self.device_details.text()
        )
        self.scan_dialog.set_busy(locked or self._busy or self._connected or self._maintaining)
        self._refresh_enabled()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.scan_dialog.set_busy(busy or self._locked or self._connected or self._maintaining)
        if busy and not self._connected:
            self.summary.set_status("正在连接／处理", "warning")
        elif not busy and not self._connected and not self._maintaining:
            self.summary.set_status("未连接", "neutral")
        self._refresh_enabled()

    def _refresh_enabled(self) -> None:
        idle = not self._locked and not self._busy
        is_ble = self.config.source_kind == "ble"
        editable = idle and not self._connected and not self._maintaining
        source_editable = idle and not self._scanning and (
            not is_ble or (not self._connected and not self._maintaining)
        )
        sampling_editable = idle and not self._scanning
        self.source.setEnabled(source_editable)
        self.tick_unit.setEnabled(sampling_editable)
        self.device_row.device.setEnabled(editable and is_ble)
        self.device_row.refresh.setEnabled(editable and is_ble)
        self.lock_hint.setVisible(self._locked)
        self.sample_rate.setEnabled(sampling_editable)
        self.resampling_enabled.setEnabled(sampling_editable)
        self.target_sample_rate.setEnabled(sampling_editable and self.config.resampler.enabled)
        self.max_interp_gap.setEnabled(sampling_editable and self.config.resampler.enabled)
        self.allow_static_upsampling.setEnabled(sampling_editable and self.config.resampler.enabled)
        self.upsampling_hint.setVisible(
            self.config.resampler.enabled
            and self.target_sample_rate.value() >= self.sample_rate.value()
        )
        self.connect_button.setEnabled(
            idle
            and (
                self._connected
                or self._maintaining
                or not is_ble
                or bool(self.config.target_device_id)
            )
        )

    def update_status(self, payload: dict) -> None:
        if payload.get("source_kind", self.config.source_kind) != self.config.source_kind:
            return
        self._connected = bool(payload.get("is_connected"))
        link = payload.get("ble_link_diagnostics", {})
        self._maintaining = bool(payload.get("connection_requested", self._connected))
        self.connection_ready = self._connected and bool(link.get("phase1_ready", True))
        streaming = bool(payload.get("is_streaming"))
        session_active = bool(payload.get("session_active"))
        preview_active = bool(payload.get("preview_active")) or (
            streaming and not session_active and bool(payload.get("preview_enabled"))
        )
        self._previewing = preview_active
        self.connect_button.setText(
            "断开" if self._connected else ("取消重连" if self._maintaining else "连接")
        )
        btn_role = "danger" if (self._connected or self._maintaining) else "accent"
        if self.connect_button.property("role") != btn_role:
            self.connect_button.setProperty("role", btn_role)
            self.connect_button.style().unpolish(self.connect_button)
            self.connect_button.style().polish(self.connect_button)

        if session_active:
            summary_text = "采集中"
        elif preview_active:
            summary_text = "预览中"
        elif streaming:
            summary_text = "采集中"
        elif self.connection_ready:
            summary_text = "连接就绪"
        elif self._busy:
            summary_text = "正在连接"
        else:
            summary_text = "未连接"
        self.summary.set_status(
            summary_text,
            "positive" if self._connected else "neutral",
        )
        if link:
            phase = {
                "idle": "未连接",
                "connecting": "正在连接",
                "reconnecting": "正在重连",
                "connected_phase1": "连接就绪",
                "streaming": "预览中" if preview_active else "采集中",
                "starting_phase2": "正在开流",
                "disconnecting": "正在断开",
            }.get(link.get("phase"), link.get("phase", ""))
            if (link.get("unexpected_disconnect_count") and not self._connected
                    and self._maintaining):
                phase = "连接中断／等待恢复"
            mtu = link.get("negotiated_mtu") or "未知"
            self.link_summary.setText(f"状态：{phase} · MTU {mtu}")
            self.link_status.setText(
                f"{phase} · 保活发送 {link.get('cmd4_heartbeat_sent_count', 0)} / "
                f"应答 {link.get('heartbeat_ack_count', 0)} / "
                f"缺应答 {link.get('heartbeat_ack_timeout_count', 0)}\n"
                f"重连 {link.get('reconnect_success_count', 0)} / "
                f"{link.get('reconnect_attempt_count', 0)} · MTU {mtu}"
            )
        elif self._connected and preview_active:
            self.link_summary.setText("状态：Mock 实时预览中")
        elif self._connected and session_active:
            self.link_summary.setText("状态：Mock 采集中")
        elif not self._connected:
            self.link_summary.setText("连接后自动预览并保活，停止采集保持长连接。")
        quality = payload.get("quality_metrics", {})
        drops = payload.get("sample_accounting", {}).get("drop_overflow", 0)
        ticks = quality.get("non_positive_tick_count", 0)
        self.rate.set_value(f'{quality.get("effective_hz", 0):.0f} Hz' if streaming else "—")
        self.drops.set_value(str(drops), "warning" if drops else "neutral")
        self.ticks.set_value(str(ticks), "warning" if ticks else "neutral")
        self._refresh_enabled()
