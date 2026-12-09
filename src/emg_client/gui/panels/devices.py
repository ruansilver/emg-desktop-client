"""BLE and mock selection with worker-driven status."""

from dataclasses import asdict, replace

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QCheckBox, QFormLayout, QLabel, QPushButton, QSizePolicy

from emg_client.config.models import (
    MAX_HARDWARE_SAMPLE_RATE_HZ,
    MAX_TARGET_SAMPLE_RATE_HZ,
    MIN_HARDWARE_SAMPLE_RATE_HZ,
    MIN_TARGET_SAMPLE_RATE_HZ,
    EmgConfig,
)
from emg_client.emg.contracts import BleConstants
from emg_client.emg.mock_source import DEFAULT_MOCK_DEVICE_ID
from emg_client.gui.components import (
    ActionBanner,
    CollapsibleSectionCard,
    DeviceSelectorRow,
    LabeledSliderSpin,
    MetricBadge,
    StatusPill,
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
    reorder_window_changed = Signal()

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
        self._wire_protocol: str | None = None
        self._effective_tick_unit: str | None = None
        self._reorder_mode: str | None = None
        self._packet_seq_quality: dict = {}
        self._mtu_diagnostics: dict = {}
        self._diagnostic_connected = False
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
        self.reorder_window = LabeledSliderSpin(
            "重排回填缓冲窗口", 0, 5, config.reorder_window_seconds,
            decimals=1, suffix=" s",
        )
        self.reorder_hint = QLabel("预览与记录统一延迟；0.0 s 关闭等待，保留轻量重叠去重。")
        self.reorder_hint.setProperty("role", "caption")
        self.reorder_hint.setWordWrap(True)
        self.reorder_limit_hint = ActionBanner()
        self.reorder_limit_hint.dismiss_button.hide()
        self.protocol_rate_hint = ActionBanner()
        self.protocol_rate_hint.dismiss_button.hide()
        self.mtu_hint = ActionBanner()
        self.mtu_hint.dismiss_button.hide()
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
        self.body_layout.addWidget(self.reorder_window)
        self.body_layout.addWidget(self.reorder_hint)
        self.body_layout.addWidget(self.reorder_limit_hint)
        self.body_layout.addWidget(self.protocol_rate_hint)
        self.body_layout.addWidget(self.mtu_hint)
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
        diag_form.addRow("旧协议时间戳单位", self.tick_unit)
        self.tick_unit.setToolTip("仅用于 0x02；0x03 / 0x04 自动使用微秒，不改写此配置。")
        self.protocol_status = QLabel("待识别")
        self.protocol_status.setWordWrap(True)
        diag_form.addRow("线缆协议", self.protocol_status)
        self.mtu_status = QLabel("待连接")
        self.mtu_status.setWordWrap(True)
        diag_form.addRow("链路 MTU", self.mtu_status)
        self.diagnostics_section.body_layout.addLayout(diag_form)
        self.diagnostics_section.body_layout.addWidget(self.allow_static_upsampling)
        self.link_status = QLabel("尚未建立连接。")
        self.link_status.setProperty("role", "caption")
        self.link_status.setWordWrap(True)
        self.diagnostics_section.body_layout.addWidget(self.link_status)
        self.diagnostics_section.body_layout.addWidget(self.rate)
        self.reorder_status = QLabel("重排回填：待接收数据")
        self.reorder_status.setProperty("role", "caption")
        self.reorder_status.setWordWrap(True)
        self.diagnostics_section.body_layout.addWidget(self.reorder_status)
        self.protocol_metrics: dict[str, StatusPill] = {}
        protocol_form = QFormLayout()
        protocol_form.setSpacing(6)
        for key, caption in (
            ("confirmed_missing_packets", "整包遗漏数"),
            ("duplicate_packets_count", "重复整包"),
            ("recovered_out_of_order_packets", "窗内补回整包"),
            ("wrap24_rollover_count", "24 位回绕次数"),
            ("estimated_missing_samples", "估计缺样数"),
        ):
            metric = StatusPill("待识别" if key != "estimated_missing_samples" else "—")
            metric.setWordWrap(True)
            metric.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            self.protocol_metrics[key] = metric
            protocol_form.addRow(caption, metric)
        self.protocol_metrics["confirmed_missing_packets"].setToolTip(
            "仅 0x03 支持：重排窗口关闭或停采排空后确认；待结算缺口不计入。"
        )
        self.protocol_metrics["estimated_missing_samples"].setToolTip(
            "按重排后的有序设备时间差估计，单位为采样组，不能等同于整包遗漏。"
        )
        self.diagnostics_section.body_layout.addLayout(protocol_form)
        self.reorder_metrics: dict[str, StatusPill] = {}
        for title, rows in (
            ("正常重叠与回填", (
                ("duplicate_skipped_count", "跳过重叠帧"),
                ("backfilled_samples_count", "窗内回填帧"),
                ("max_backfill_lateness_ms", "最大回填迟到"),
            )),
            ("真正异常", (
                ("late_dropped_count", "超窗晚到丢弃"),
                ("buffer_overflow_evicted_count", "缓冲溢出逐出"),
                ("future_outlier_dropped_count", "未来跳变丢弃"),
            )),
        ):
            label = QLabel(title)
            label.setProperty("role", "caption")
            self.diagnostics_section.body_layout.addWidget(label)
            metrics_form = QFormLayout()
            metrics_form.setSpacing(6)
            for key, caption in rows:
                metric = StatusPill("—")
                self.reorder_metrics[key] = metric
                metrics_form.addRow(caption, metric)
            self.diagnostics_section.body_layout.addLayout(metrics_form)
        self.malformed = MetricBadge("线缆错包")
        for badge in (self.drops, self.ticks, self.malformed):
            self.diagnostics_section.body_layout.addWidget(badge)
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
        self.reorder_window.value_changed.connect(self._reorder_window_edited)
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
        self._reorder_mode = None
        self._refresh_enabled()
        self.sampling_changed.emit()
        self.changed.emit()

    def _gap_edited(self, value: float) -> None:
        self.config.resampler = replace(self.config.resampler, max_interp_gap_ms=value)
        self.sampling_changed.emit()
        self.changed.emit()

    def _reorder_window_edited(self, value: float) -> None:
        self.config.reorder_window_seconds = value
        self.reorder_window_changed.emit()
        self.changed.emit()

    def _reset_link_display(self) -> None:
        self._reset_protocol_display()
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
        self.malformed.set_value("0", "neutral")
        self.reorder_status.setText("重排回填：待接收数据")
        for metric in self.reorder_metrics.values():
            metric.set_status("—")

    def _reset_protocol_display(self) -> None:
        self._wire_protocol = None
        self._effective_tick_unit = None
        self._reorder_mode = None
        self._packet_seq_quality.clear()
        self._mtu_diagnostics.clear()
        self._diagnostic_connected = False
        self.protocol_status.setText("待识别")
        self.mtu_status.setText("待连接")
        for key, metric in self.protocol_metrics.items():
            metric.set_status("—" if key == "estimated_missing_samples" else "待识别")
        self._refresh_protocol_hints()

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
        self._effective_tick_unit = None
        self._reorder_mode = None
        self._refresh_enabled()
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
            self.source, self.tick_unit, self.allow_static_upsampling, self.reorder_window,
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
        self.reorder_window.setEnabled(sampling_editable)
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
        self._refresh_protocol_hints()

    def _refresh_protocol_hints(self) -> None:
        compact = self._wire_protocol in (
            BleConstants.WIRE_PROTOCOL_V3, BleConstants.WIRE_PROTOCOL_V4,
        )
        unit = "us" if compact else self._effective_tick_unit or self.config.tick_unit
        limited = (
            self._reorder_mode == "bypassed_coarse_ms_high_rate"
            if self._reorder_mode is not None
            else unit == "ms" and self.config.sample_rate_hz > 1000
        )
        self.reorder_limit_hint.set_message(
            "毫秒精度无法区分同毫秒多帧，已自动旁路重叠去重与延迟回填。"
            "请切换至微秒（µs），或将硬件采样率降至 ≤ 1000 Hz。"
            if limited else "",
            tone="warning",
        )
        self.protocol_rate_hint.set_message(
            ("当前协议" if compact else "若设备使用 0x03 / 0x04，")
            + "固定 7 组的 2B 时间差上限为 65,535 µs（约 92 Hz 以上适用）。"
            "当前硬件采样率低于 100 Hz，存在时间差溢出风险；非法包将丢弃并计入线缆错包。"
            if self.config.sample_rate_hz < 100 and (compact or self._wire_protocol is None)
            else "", tone="warning",
        )
        link = self._mtu_diagnostics
        required, mtu = link.get("required_att_mtu"), link.get("negotiated_mtu")
        connected_ble = self._diagnostic_connected and self.config.source_kind == "ble"
        sufficient = link.get("mtu_sufficient")
        if not connected_ble:
            self.mtu_status.setText(
                "不适用（Mock）" if self.config.source_kind == "mock" else "待连接",
            )
        elif not required:
            detail = "等待协议需求" if self._wire_protocol is None else "按实际通知长度"
            self.mtu_status.setText(f"协商 {mtu or '未知'}\n{detail}")
        else:
            state = "满足" if sufficient is True else "不足" if sufficient is False else "尚未确认"
            self.mtu_status.setText(f"协商 {mtu or '未知'}\n需要 ≥ {required} · {state}")
        self.mtu_hint.set_message(
            f"当前协议需要 ATT MTU ≥ {required}，已协商 {mtu}，不足以容纳完整通知。"
            "请检查设备与蓝牙链路的 MTU 协商。"
            if connected_ble and required and mtu and sufficient is False else "", tone="warning",
        )

    def update_status(
        self, payload: dict, *, include_quality: bool = True, reset_quality: bool = True,
    ) -> None:
        if payload.get("source_kind", self.config.source_kind) != self.config.source_kind:
            return
        self._connected = bool(payload.get("is_connected"))
        if not self._connected and reset_quality:
            self._reset_protocol_display()
        if reset_quality:
            self._diagnostic_connected = self._connected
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
        if not link:
            self.link_status.setText(
                self.link_summary.text() if self._connected else "尚未建立连接。"
            )
        if include_quality and self._connected:
            self.update_quality(payload)
        if not streaming:
            self.rate.set_value("—")
        self._refresh_enabled()

    def update_quality(self, payload: dict) -> None:
        """Apply accepted telemetry without changing device/connection state.

        EMG_QUALITY omits wire diagnostics and accounting. Keep those readings until
        a complete heartbeat arrives; absence is not a new zero measurement.
        """
        if payload.get("source_kind", self.config.source_kind) != self.config.source_kind:
            return
        quality = payload.get("quality_metrics") or {}
        if "effective_hz" in quality:
            self.rate.set_value(f'{quality["effective_hz"]:.0f} Hz')
        for key, badge in (
            ("non_positive_tick_count", self.ticks), ("malformed_packets", self.malformed),
        ):
            if key in quality:
                value = quality[key]
                badge.set_value(str(value), "warning" if value else "neutral")
        accounting = payload.get("sample_accounting") or {}
        if "drop_overflow" in accounting:
            drops = accounting["drop_overflow"]
            self.drops.set_value(str(drops), "warning" if drops else "neutral")
        reorder = payload.get("reorder_quality") or {}
        self._update_protocol_quality(payload, reorder)
        for key, badge in self.reorder_metrics.items():
            if key not in reorder:
                continue
            value = reorder[key]
            text = f"{value:.1f} ms" if key == "max_backfill_lateness_ms" else str(value)
            anomalous = key in (
                "late_dropped_count", "buffer_overflow_evicted_count",
                "future_outlier_dropped_count",
            )
            badge.set_status(text, "warning" if anomalous and value else "neutral")
        if "reorder_mode" in reorder:
            mode = {
                "active": "时间窗回填",
                "zero_delay_dedup": "零等待 · 轻量去重",
                "bypassed_coarse_ms_high_rate": "毫秒高频受限 · 已旁路",
            }.get(reorder["reorder_mode"], reorder["reorder_mode"])
            self.reorder_status.setText(
                f"{mode} · 窗口 {reorder.get('reorder_window_seconds', 0):.1f} s\n"
                f"缓冲 {reorder.get('pending_samples', 0)} / "
                f"{reorder.get('buffer_capacity_samples', 0)} 帧"
            )
        self._refresh_protocol_hints()

    def _update_protocol_quality(self, payload: dict, reorder: dict) -> None:
        # Only called with accepted telemetry. Never infer a protocol from an ungated
        # heartbeat's link snapshot or persist the auto-detected unit into config.
        if "wire_protocol" in reorder and reorder["wire_protocol"] != self._wire_protocol:
            self._reset_protocol_display()
            self._wire_protocol = reorder["wire_protocol"]
        if "effective_tick_unit" in reorder:
            self._effective_tick_unit = reorder["effective_tick_unit"]
        if "reorder_mode" in reorder:
            self._reorder_mode = reorder["reorder_mode"]
        protocol = self._wire_protocol
        self.protocol_status.setText({
            BleConstants.WIRE_PROTOCOL_V2: "0x02（旧格式）",
            BleConstants.WIRE_PROTOCOL_V3:
                f"0x03（{BleConstants.FAD3_V3_PACKET_BYTES} B）· 已自动锁定 µs",
            BleConstants.WIRE_PROTOCOL_V4:
                f"0x04（{BleConstants.FAD3_V4_PACKET_BYTES} B）· 已自动锁定 µs",
        }.get(protocol, "待识别"))
        self._packet_seq_quality.update(reorder.get("packet_seq_quality") or {})
        packet = self._packet_seq_quality
        for key in ("confirmed_missing_packets", "duplicate_packets_count",
                    "recovered_out_of_order_packets"):
            value = packet.get(key)
            if protocol != BleConstants.WIRE_PROTOCOL_V3:
                text, tone = ("不适用" if protocol else "待识别"), "neutral"
            elif packet.get("tracking_complete") is False:
                text, tone = "跟踪不完整", "warning"
            elif value is None:
                text, tone = "待统计", "neutral"
            else:
                text = str(value)
                tone = "warning" if key == "confirmed_missing_packets" and value else "neutral"
            self.protocol_metrics[key].set_status(text, tone)
        self.protocol_metrics["confirmed_missing_packets"].setToolTip(
            "跟踪不完整，无法精确统计；跟踪溢出次数："
            f"{packet.get('tracking_overflow_count', 0)}"
            if (protocol == BleConstants.WIRE_PROTOCOL_V3
                and packet.get("tracking_complete") is False)
            else "仅 0x03 支持：重排窗口关闭或停采排空后确认；待结算缺口不计入。"
        )
        wrap = self.protocol_metrics["wrap24_rollover_count"]
        if protocol != BleConstants.WIRE_PROTOCOL_V4:
            wrap.set_status("不适用" if protocol else "待识别")
        elif "wrap24_rollover_count" in reorder:
            wrap.set_status(str(reorder["wrap24_rollover_count"]))
        quality = payload.get("quality_metrics") or {}
        if "estimated_missing_samples" in quality:
            missing = quality["estimated_missing_samples"]
            self.protocol_metrics["estimated_missing_samples"].set_status(
                str(missing), "warning" if missing else "neutral",
            )
        link = payload.get("ble_link_diagnostics") or {}
        if "is_connected" in payload:
            self._diagnostic_connected = bool(payload["is_connected"])
        # An explicit None means unknown on the new link; an absent field is sparse.
        for key in ("required_att_mtu", "negotiated_mtu", "mtu_sufficient"):
            if key in link:
                self._mtu_diagnostics[key] = link[key]
