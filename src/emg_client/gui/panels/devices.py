"""BLE and mock selection with V5 diagnostics, DEC-012 downgrade confirmation, and hover help."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
from math import ceil, floor
from typing import Any

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
)

from emg_client.config.models import (
    MAX_HARDWARE_SAMPLE_RATE_HZ,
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
    HoverHelpManager,
    LabeledSliderSpin,
    MetricBadge,
    StatusPill,
)
from emg_client.gui.panels.ble_scan_dialog import BleScanDialog
from emg_client.gui.panels.controls import combo


def analog_fh_for_rate(hardware_rate_hz: int) -> int:
    """RHS2116 on-chip analog upper cutoff fH matched to V5 hardware rate (02 §3.2)."""
    rate = int(hardware_rate_hz)
    if rate <= 250:
        return 100
    if rate <= 500:
        return 200
    if rate <= 1200:
        return 500
    return 1000


def plan_hardware_rate_downgrade(
    config: EmgConfig,
    new_hw_rate: int,
) -> dict[str, Any] | None:
    """Compute linked parameter changes when lowering hardware sample rate (DEC-012).

    Returns None if not a downgrade or no linked parameter needs adjustment.
    """
    old_hw = int(config.sample_rate_hz)
    target_hw = int(new_hw_rate)
    if target_hw >= old_hw:
        return None

    old_grid = int(config.resampler.target_sample_rate_hz)
    new_grid = min(old_grid, target_hw)

    new_limit = round(new_grid / 2.0 - 5.0, 1)
    old_bp_high = float(config.bandpass_high_hz)
    new_bp_high = (
        min(old_bp_high, new_limit) if config.enable_bandpass else old_bp_high
    )

    old_notch = config.notch_strategy or ("comb" if config.enable_notch else "none")
    notch_hz = float(config.notch_freq_hz)
    single_ok = 2.0 < notch_hz <= new_limit
    comb_min = (
        (floor(notch_hz * 10) + 1) / 10
        if (config.enable_bandpass and config.comb_exclude_highcut_edge)
        else ceil(notch_hz * 10) / 10
    )
    comb_ok = single_ok and comb_min <= new_limit
    new_notch = old_notch
    if (old_notch == "single" and not single_ok) or (old_notch == "comb" and not comb_ok):
        new_notch = "none"

    old_fh = analog_fh_for_rate(old_hw)
    new_fh = analog_fh_for_rate(target_hw)

    changes: list[tuple[str, str, str]] = [
        ("硬件采样率", f"{old_hw} Hz", f"{target_hw} Hz"),
    ]
    affected = False
    if new_grid != old_grid:
        affected = True
        changes.append(("输出网格", f"{old_grid} Hz", f"{new_grid} Hz"))
    if config.enable_bandpass and new_bp_high < old_bp_high - 1e-6:
        affected = True
        changes.append(("带通高截止", f"{old_bp_high:g} Hz", f"{new_bp_high:g} Hz"))
    if new_notch != old_notch:
        affected = True
        notch_names = {"none": "关闭", "single": "单频", "comb": "梳状"}
        changes.append((
            "陷波策略",
            notch_names.get(old_notch, old_notch),
            notch_names.get(new_notch, new_notch),
        ))
    if new_fh != old_fh:
        affected = True
        changes.append(("腕带模拟低通 fH", f"{old_fh} Hz", f"{new_fh} Hz"))

    if not affected:
        return None
    return {
        "old_hw_rate": old_hw,
        "new_hw_rate": target_hw,
        "old_grid_rate": old_grid,
        "new_grid_rate": new_grid,
        "old_bp_high": old_bp_high,
        "new_bp_high": new_bp_high,
        "old_notch": old_notch,
        "new_notch": new_notch,
        "old_analog_fh": old_fh,
        "new_analog_fh": new_fh,
        "changes": changes,
    }


class BleDevicePanel(CollapsibleSectionCard):
    changed = Signal()
    source_changed = Signal(str)
    scan_requested = Signal()
    cancel_scan_requested = Signal()
    connection_requested = Signal(object)
    sampling_changed = Signal()
    reorder_window_changed = Signal()

    def __init__(
        self,
        config: EmgConfig,
        *,
        downgrade_confirmer: Callable[[dict[str, Any]], bool] | None = None,
    ):
        super().__init__("EMG 设备", "未连接", expanded=True)
        self.setObjectName("emgDevicePanel")
        self.config = config
        self._downgrade_confirmer = downgrade_confirmer
        self.hover_help = HoverHelpManager(self)
        self._connected = False
        self._busy = False
        self._locked = False
        self._scanning = False
        self.connection_ready = False
        self._maintaining = False
        self._previewing = False
        self._wire_protocol: str | None = None
        self._reorder_mode: str | None = None
        self._packet_seq_quality: dict[str, Any] = {}
        self._mtu_diagnostics: dict[str, Any] = {}
        self._diagnostic_connected = False
        self._ble_devices: list[tuple[str, str]] = []
        self.scan_dialog = BleScanDialog(self)
        self.scan_dialog.scan_requested.connect(self.scan_requested)
        self.scan_dialog.stop_requested.connect(self.cancel_scan_requested)
        self.scan_dialog.connect_requested.connect(self._connect_scanned_device)

        self.source = combo(
            "数据源", (("Mock 模拟设备", "mock"), ("蓝牙腕带", "ble")), config.source_kind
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
        self.target_sample_rate = LabeledSliderSpin(
            "输出网格采样率",
            MIN_TARGET_SAMPLE_RATE_HZ,
            self._target_rate_limit(),
            config.resampler.target_sample_rate_hz,
            suffix=" Hz",
        )
        self.max_interp_gap = LabeledSliderSpin(
            "最大插值缺口",
            1.0,
            8.0,
            config.resampler.max_interp_gap_ms,
            decimals=1,
            suffix=" ms",
        )
        self.reorder_window = LabeledSliderSpin(
            "重排回填窗口",
            0.0,
            0.5,
            config.reorder_window_seconds,
            decimals=2,
            suffix=" s",
        )
        self.reorder_window.spinbox.setSingleStep(0.05)

        self.reorder_hint = QLabel(
            "仅在确有缺槽时限时等待，正常连续数据零等待直通；"
            "0.00 s 关闭等待并保留去重（超出 0.30 s 会增加缺槽时的预览延迟）。"
        )
        self.reorder_hint.setProperty("role", "caption")
        self.reorder_hint.setWordWrap(True)

        self.high_rate_hint = ActionBanner()
        self.high_rate_hint.dismiss_button.hide()
        self.protocol_rate_hint = ActionBanner()
        self.protocol_rate_hint.dismiss_button.hide()
        self.mtu_hint = ActionBanner()
        self.mtu_hint.dismiss_button.hide()

        self.lock_hint = QLabel("采集期间已锁定参数，停采后可修改")
        self.lock_hint.setProperty("role", "caption")

        self.connect_button = QPushButton("连接")
        self.connect_button.setProperty("role", "accent")
        self.connect_button.setToolTip("连接或断开选中的 EMG 设备")

        # MON-01 / MON-04 / MON-10 accurate metric names
        self.rate = MetricBadge("主机回调均率")
        self.device_rate = MetricBadge("设备扫描均率", "未知")
        self.drops = MetricBadge("写队列丢样", "原始 0 点 / 标准 0 行")
        self.ticks = MetricBadge("重排后时间倒退", "0")
        self.malformed = MetricBadge("线缆错包", "0")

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
        self.body_layout.addWidget(self.high_rate_hint)
        self.body_layout.addWidget(self.target_sample_rate)
        self.body_layout.addWidget(self.max_interp_gap)
        self.body_layout.addWidget(self.reorder_window)
        self.body_layout.addWidget(self.reorder_hint)
        self.body_layout.addWidget(self.protocol_rate_hint)
        self.body_layout.addWidget(self.mtu_hint)
        self.body_layout.addWidget(self.connect_button)

        self.link_summary = QLabel("连接后自动预览并保活，停止采集保持长连接。")
        self.link_summary.setProperty("role", "caption")
        self.link_summary.setWordWrap(True)
        self.link_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.body_layout.addWidget(self.link_summary)

        # Detailed V5 protocol & link diagnostics
        self.diagnostics_section = CollapsibleSectionCard(
            "设备与链路诊断", expanded=False, subtle=True
        )
        diag_form = QFormLayout()
        diag_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        diag_form.setSpacing(6)
        self.protocol_status = QLabel("待识别（V5 0x05）")
        self.protocol_status.setWordWrap(True)
        diag_form.addRow("线缆协议", self.protocol_status)
        self.mtu_status = QLabel("待连接")
        self.mtu_status.setWordWrap(True)
        diag_form.addRow("链路 MTU", self.mtu_status)
        self.analog_fh_status = QLabel(f"{analog_fh_for_rate(config.sample_rate_hz)} Hz")
        diag_form.addRow("腕带模拟 fH", self.analog_fh_status)
        self.diagnostics_section.body_layout.addLayout(diag_form)

        self.link_status = QLabel("尚未建立连接。")
        self.link_status.setProperty("role", "caption")
        self.link_status.setWordWrap(True)
        self.diagnostics_section.body_layout.addWidget(self.link_status)
        self.diagnostics_section.body_layout.addWidget(self.rate)
        self.diagnostics_section.body_layout.addWidget(self.device_rate)

        self.reorder_status = QLabel("重排回填：待接收数据")
        self.reorder_status.setProperty("role", "caption")
        self.reorder_status.setWordWrap(True)
        self.diagnostics_section.body_layout.addWidget(self.reorder_status)

        self.protocol_metrics: dict[str, StatusPill] = {}
        protocol_form = QFormLayout()
        protocol_form.setSpacing(6)
        for key, caption in (
            ("confirmed_missing_slots", "已确认缺槽（样本）"),
            ("confirmed_missing_packets", "整包遗漏数"),
            ("duplicate_packets_count", "重复整包"),
            ("recovered_out_of_order_packets", "窗内补回整包"),
            ("slot_value_conflicts", "同槽数值冲突"),
            ("estimated_missing_samples", "时间间隔异常计数"),
        ):
            metric = StatusPill("—")
            metric.setWordWrap(True)
            metric.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            self.protocol_metrics[key] = metric
            protocol_form.addRow(caption, metric)
        self.protocol_metrics["confirmed_missing_slots"].setToolTip(
            "V5 按计划槽号精确结算的已确认缺槽样本数；待结算缺口不计入。"
        )
        self.protocol_metrics["confirmed_missing_packets"].setToolTip(
            "V5 按 packet_seq 精确统计的已确认整包遗漏数。"
        )
        self.protocol_metrics["estimated_missing_samples"].setToolTip(
            "仅作实测设备时间间隔异常诊断，不作为 V5 缺槽结算依据。"
        )
        self.diagnostics_section.body_layout.addLayout(protocol_form)

        self.reorder_metrics: dict[str, StatusPill] = {}
        for title, rows in (
            ("正常重叠与回填", (
                ("duplicate_skipped_count", "跳过重复槽（样本）"),
                ("backfilled_samples_count", "窗内补回（样本）"),
                ("max_backfill_lateness_ms", "最大回填迟到"),
            )),
            ("异常统计", (
                ("late_dropped_count", "超窗晚到丢弃（样本）"),
                ("buffer_overflow_evicted_count", "缓冲逐出（乱序等待机会减少）"),
                ("future_outlier_dropped_count", "未来跳变丢弃（样本）"),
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
        self.reorder_metrics["buffer_overflow_evicted_count"].setToolTip(
            "重排缓冲触及上限时提前弹出最早等待槽，仅表示乱序等待机会减少，不等同于蓝牙丢包。"
        )

        for badge in (self.drops, self.ticks, self.malformed):
            self.diagnostics_section.body_layout.addWidget(badge)
        self.body_layout.addWidget(self.diagnostics_section)

        self._register_hover_help()
        self._set_options()
        self._refresh_enabled()
        self.source.currentIndexChanged.connect(self._source_changed)
        self.device_row.device.currentIndexChanged.connect(self._device_changed)
        self.device_row.refresh.clicked.connect(self.scan_requested)
        self.sample_rate.value_changed.connect(self._hardware_rate_edited)
        self.target_sample_rate.value_changed.connect(self._target_rate_edited)
        self.max_interp_gap.value_changed.connect(self._gap_edited)
        self.reorder_window.value_changed.connect(self._reorder_window_edited)
        self.connect_button.clicked.connect(self._connect_clicked)

    def _register_hover_help(self) -> None:
        self.hover_help.register(
            self.sample_rate,
            "设置腕带 Intan RHS2116 硬件采样档位。主力推荐 1000 Hz，"
            "与 1000 Hz 输出网格构成 1:1 槽直通映射，零插值衰减；"
            "调低采样率若影响输出网格、带通或腕带模拟 fH 将弹窗二次确认。",
            self._dynamic_sample_rate_help,
        )
        self.hover_help.register(
            self.target_sample_rate,
            "设置标准流（emg.csv）的规则时间网格频率。等于硬件采样率时采用 V5 1:1 槽直通，"
            "低于硬件采样率时采用槽对齐 Kaiser-FIR 抗混叠降采；禁止高于硬件采样率的上采样。",
            self._dynamic_target_rate_help,
        )
        self.hover_help.register(
            self.max_interp_gap,
            "允许对极短缺槽做线性插值的最大缺失时长（默认 5.0 ms，范围 1–8 ms）。"
            "插值区间仍会写入 emg_slot_gaps.csv 审计；"
            "超过此阈值的缺口填零并复位滤波器，避免长段伪造波形。",
            self._dynamic_locked_help,
        )
        self.hover_help.register(
            self.reorder_window,
            "仅在确有缺槽时按最早暴露回调时刻限时等待乱序补包，正常连续数据零等待直通（DEC-017）。"
            "默认 0.15 s（范围 0.00–0.50 s）；0.00 s 关闭等待并保留按槽去重；"
            "超出 0.30 s 会在缺槽时显著增加实时预览等待延迟。",
            self._dynamic_reorder_help,
        )

    def _dynamic_locked_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定采样与重排参数，停止采集后可修改。"
        return ""

    def _dynamic_sample_rate_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定硬件采样率，停止采集后可修改。"
        hw = int(self.sample_rate.value())
        fh = analog_fh_for_rate(hw)
        if hw > 1000:
            return (
                f"当前 {hw} Hz 高于主力 1000 Hz 档，BLE 带宽余量偏紧，"
                f"须先在预览中确认到达率稳定后再正式采集（联动模拟 fH = {fh} Hz）。"
            )
        return f"当前硬件档联动腕带模拟低通 fH = {fh} Hz，1:1 槽直通上限 {hw} Hz。"

    def _dynamic_target_rate_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定输出网格，停止采集后可修改。"
        hw = int(self.sample_rate.value())
        grid = int(self.target_sample_rate.value())
        mode = "1:1 槽直通（零插值衰减）" if grid == hw else f"Kaiser-FIR 降采（{hw}→{grid} Hz）"
        return f"当前硬件采样率允许的最高输出网格为 {hw} Hz（当前：{mode}）。"

    def _dynamic_reorder_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定重排回填窗口，停止采集后可修改。"
        win = float(self.reorder_window.value())
        if win > 0.30 + 1e-9:
            return (
                f"当前窗口 {win:.2f} s 超过 0.30 s，"
                f"发生缺槽时预览将额外等待最多 {int(win * 1000)} ms。"
            )
        return ""

    def _target_rate_limit(self) -> int:
        return int(self.sample_rate.value())

    def _confirm_rate_downgrade(self, plan: dict[str, Any]) -> bool:
        if self._downgrade_confirmer is not None:
            return bool(self._downgrade_confirmer(plan))
        lines = ["降低硬件采样率将联动调整以下参数，是否确认原子下发？", ""]
        for name, before, after in plan["changes"]:
            lines.append(f"• {name}：{before}  →  {after}")
        answer = QMessageBox.question(
            self,
            "确认降档与联动参数变更",
            "\n".join(lines),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _hardware_rate_edited(self, value: float) -> None:
        new_hw = int(value)
        old_hw = int(self.config.sample_rate_hz)
        if new_hw == old_hw:
            return
        plan = plan_hardware_rate_downgrade(self.config, new_hw)
        if plan is not None and not self._confirm_rate_downgrade(plan):
            with QSignalBlocker(self.sample_rate):
                self.sample_rate.set_value(old_hw)
            return

        self.config.sample_rate_hz = new_hw
        new_grid = min(int(self.config.resampler.target_sample_rate_hz), new_hw)
        with QSignalBlocker(self.target_sample_rate):
            self.target_sample_rate.set_range(MIN_TARGET_SAMPLE_RATE_HZ, new_hw)
            self.target_sample_rate.set_value(new_grid)
        self.config.resampler = replace(
            self.config.resampler,
            enabled=True,
            allow_static_upsampling=False,
            target_sample_rate_hz=new_grid,
        )
        self.analog_fh_status.setText(f"{analog_fh_for_rate(new_hw)} Hz")
        self._reorder_mode = None
        self._refresh_enabled()
        self.sampling_changed.emit()
        self.changed.emit()

    def _target_rate_edited(self, value: float) -> None:
        hw = int(self.config.sample_rate_hz)
        new_grid = min(int(value), hw)
        if new_grid != int(value):
            with QSignalBlocker(self.target_sample_rate):
                self.target_sample_rate.set_value(new_grid)
        self.config.resampler = replace(
            self.config.resampler,
            enabled=True,
            allow_static_upsampling=False,
            target_sample_rate_hz=new_grid,
        )
        self._reorder_mode = None
        self._refresh_enabled()
        self.sampling_changed.emit()
        self.changed.emit()

    def _gap_edited(self, value: float) -> None:
        self.config.resampler = replace(self.config.resampler, max_interp_gap_ms=float(value))
        self.sampling_changed.emit()
        self.changed.emit()

    def _reorder_window_edited(self, value: float) -> None:
        self.config.reorder_window_seconds = round(float(value), 3)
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
        self.device_rate.set_value("未知")
        self.drops.set_value("原始 0 点 / 标准 0 行", "neutral")
        self.ticks.set_value("0", "neutral")
        self.malformed.set_value("0", "neutral")
        self.reorder_status.setText("重排回填：待接收数据")
        for metric in self.reorder_metrics.values():
            metric.set_status("—")

    def _reset_protocol_display(self) -> None:
        self._wire_protocol = None
        self._reorder_mode = None
        self._packet_seq_quality.clear()
        self._mtu_diagnostics.clear()
        self._diagnostic_connected = False
        self.protocol_status.setText("待识别（V5 0x05）")
        self.mtu_status.setText("待连接")
        for metric in self.protocol_metrics.values():
            metric.set_status("—")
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
        self._locked = bool(locked)
        self.device_row.device.setToolTip(
            self.lock_hint.text() if locked else self.device_details.text()
        )
        self.scan_dialog.set_busy(locked or self._busy or self._connected or self._maintaining)
        self._refresh_enabled()

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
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
        self.device_row.device.setEnabled(editable and is_ble)
        self.device_row.refresh.setEnabled(editable and is_ble)
        self.lock_hint.setVisible(self._locked)
        self.sample_rate.setEnabled(sampling_editable)
        self.target_sample_rate.setEnabled(sampling_editable)
        self.max_interp_gap.setEnabled(sampling_editable)
        self.reorder_window.setEnabled(sampling_editable)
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
        hw = int(self.config.sample_rate_hz)
        self.analog_fh_status.setText(f"{analog_fh_for_rate(hw)} Hz")
        # DEC-007 high-rate bandwidth warning
        self.high_rate_hint.set_message(
            f"当前选择 {hw} Hz（> 1000 Hz 高档），BLE 带宽余量偏紧，"
            "请先在预览中确认到达率稳定后再正式采集。"
            if hw > 1000
            else "",
            tone="warning",
        )
        self.protocol_rate_hint.set_message(
            "当前采样率低于 250 Hz，不在 V5 标准固件档位（250/500/1000/1200/2000 Hz）内。"
            if hw < 250 and self.config.source_kind == "ble"
            else "",
            tone="warning",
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
            detail = "等待协议需求" if self._wire_protocol is None else "V5 至少需要 ATT MTU ≥ 55"
            self.mtu_status.setText(f"协商 {mtu or '未知'}\n{detail}")
        else:
            state = "满足" if sufficient is True else "不足" if sufficient is False else "尚未确认"
            self.mtu_status.setText(f"协商 {mtu or '未知'}\n需要 ≥ {required} · {state}")
        self.mtu_hint.set_message(
            f"当前协议需要 ATT MTU ≥ {required}，已协商 {mtu}，不足以容纳完整通知。"
            "请检查设备与蓝牙链路的 MTU 协商。"
            if connected_ble and required and mtu and sufficient is False
            else "",
            tone="warning",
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
            summary_text = "预览就绪" if payload.get("first_packet_received", True) else "等待首包"
        elif streaming:
            summary_text = "采集中"
        elif self.connection_ready:
            summary_text = "配置已生效"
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
                "read_fad0": "已读 FAD0 能力",
                "subscribed": "已订阅控制/数据",
                "configured": "配置已回读生效",
                "connected_phase1": "配置已回读生效",
                "waiting_first_packet": "等待首包",
                "streaming": "预览就绪（有数据）" if preview_active else "采集中",
                "starting_phase2": "正在开流",
                "disconnecting": "正在断开",
            }.get(link.get("phase"), link.get("phase", ""))
            if (
                link.get("unexpected_disconnect_count")
                and not self._connected
                and self._maintaining
            ):
                phase = "连接中断／等待恢复"
            mtu = link.get("negotiated_mtu") or "未知"
            self.link_summary.setText(f"状态：{phase} · MTU {mtu}")
            self.link_status.setText(
                f"{phase} · MTU {mtu} · "
                f"重连 {link.get('reconnect_success_count', 0)} / "
                f"{link.get('reconnect_attempt_count', 0)}"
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
        """Apply accepted telemetry without changing device/connection state."""
        if payload.get("source_kind", self.config.source_kind) != self.config.source_kind:
            return
        quality = payload.get("quality_metrics") or {}
        if "effective_hz" in quality:
            self.rate.set_value(f"{float(quality['effective_hz']):.0f} Hz")
        resampling = payload.get("resampling_quality") or {}
        dev_rates = resampling.get("device_window_rates") or {}
        dev_hz = dev_rates.get("mean_hz")
        if dev_hz is None:
            dev_hz = quality.get("device_scan_rate_hz")
        self.device_rate.set_value(
            f"{float(dev_hz):.1f} Hz" if dev_hz is not None else "未知"
        )
        for key, badge in (
            ("non_positive_tick_count", self.ticks),
            ("malformed_packets", self.malformed),
        ):
            if key in quality:
                value = quality[key]
                badge.set_value(str(value), "warning" if value else "neutral")
        sample_acc = payload.get("sample_accounting") or {}
        std_acc = payload.get("standardized_accounting") or {}
        if "drop_overflow" in sample_acc or "drop_overflow" in std_acc:
            raw_drops = int(sample_acc.get("drop_overflow", 0) or 0)
            std_drops = int(std_acc.get("drop_overflow", 0) or 0)
            self.drops.set_value(
                f"原始 {raw_drops} 点 / 标准 {std_drops} 行",
                "warning" if (raw_drops or std_drops) else "neutral",
            )
        reorder = payload.get("reorder_quality") or {}
        self._update_protocol_quality(payload, reorder)
        for key, badge in self.reorder_metrics.items():
            if key not in reorder:
                continue
            value = reorder[key]
            text = f"{value:.1f} ms" if key == "max_backfill_lateness_ms" else str(value)
            anomalous = key in (
                "late_dropped_count",
                "buffer_overflow_evicted_count",
                "future_outlier_dropped_count",
            )
            badge.set_status(text, "warning" if anomalous and value else "neutral")
        if "reorder_mode" in reorder:
            mode = {
                "active": "仅缺槽限时回填（连续直通）",
                "zero_delay_dedup": "零等待 · 按槽去重",
            }.get(reorder["reorder_mode"], reorder["reorder_mode"])
            self.reorder_status.setText(
                f"{mode} · 窗口 {float(reorder.get('reorder_window_seconds', 0)):.2f} s\n"
                f"待补缓冲 {reorder.get('pending_samples', 0)} / "
                f"{reorder.get('buffer_capacity_samples', 0)} 样本"
            )
        self._refresh_protocol_hints()

    def _update_protocol_quality(self, payload: dict, reorder: dict) -> None:
        if "wire_protocol" in reorder and reorder["wire_protocol"] != self._wire_protocol:
            self._reset_protocol_display()
            self._wire_protocol = reorder["wire_protocol"]
        if "reorder_mode" in reorder:
            self._reorder_mode = reorder["reorder_mode"]
        protocol = self._wire_protocol
        self.protocol_status.setText(
            f"0x05（V5 {BleConstants.FAD3_HDR_LEN} B 头 · µs 槽直通）"
            if protocol == BleConstants.WIRE_PROTOCOL_V5
            else "待识别（V5 0x05）"
        )
        self._packet_seq_quality.update(reorder.get("packet_seq_quality") or {})
        packet = self._packet_seq_quality
        for key in (
            "confirmed_missing_packets",
            "duplicate_packets_count",
            "recovered_out_of_order_packets",
        ):
            value = packet.get(key)
            if value is None:
                if key == "confirmed_missing_packets" and packet.get("tracking_complete") is False:
                    text, tone = "跟踪不完整", "warning"
                else:
                    text, tone = "待统计", "neutral"
            else:
                text = str(value)
                tone = "warning" if key == "confirmed_missing_packets" and value else "neutral"
            self.protocol_metrics[key].set_status(text, tone)
        if "confirmed_missing_slots" in reorder:
            miss_slots = int(reorder["confirmed_missing_slots"] or 0)
            self.protocol_metrics["confirmed_missing_slots"].set_status(
                str(miss_slots), "warning" if miss_slots else "neutral",
            )
        if "slot_value_conflicts" in reorder:
            conflicts = int(reorder["slot_value_conflicts"] or 0)
            self.protocol_metrics["slot_value_conflicts"].set_status(
                str(conflicts), "warning" if conflicts else "neutral",
            )
        quality = payload.get("quality_metrics") or {}
        if "tick_jump_count" in quality or "estimated_missing_samples" in quality:
            anom = int(quality.get("tick_jump_count", 0) or 0)
            self.protocol_metrics["estimated_missing_samples"].set_status(
                str(anom), "warning" if anom else "neutral",
            )
        link = payload.get("ble_link_diagnostics") or {}
        if "is_connected" in payload:
            self._diagnostic_connected = bool(payload["is_connected"])
        for key in ("required_att_mtu", "negotiated_mtu", "mtu_sufficient"):
            if key in link:
                self._mtu_diagnostics[key] = link[key]


__all__ = ["BleDevicePanel", "analog_fh_for_rate", "plan_hardware_rate_downgrade"]
