"""BLE and mock selection with V5 diagnostics, DEC-012 downgrade confirmation, and hover help."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, replace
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
from emg_client.emg.contracts import (
    V5_DEFAULT_FH_BY_RATE,
    V5_SUPPORTED_RATES_HZ,
    BleConstants,
    ble_rate_error,
    ble_rate_suggestion,
)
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
from emg_client.gui.panels.emg_processing import constrain_sampling_filters
from emg_client.platform_adapters.base import normalize_ble_device_id
from emg_client.platform_adapters.clock import host_monotonic_ns

_BLE_RATES_HINT = "可选 " + "、".join(map(str, V5_SUPPORTED_RATES_HZ)) + " Hz。"


def analog_fh_for_rate(hardware_rate_hz: int) -> int:
    """RHS2116 on-chip analog upper cutoff fH matched to V5 hardware rate (02 §3.2)."""
    return V5_DEFAULT_FH_BY_RATE[hardware_rate_hz][0]


def plan_hardware_rate_downgrade(
    config: EmgConfig,
    new_hw_rate: int,
) -> dict[str, Any] | None:
    """Compute linked parameter changes when lowering hardware sample rate (DEC-012).

    Returns None if not a downgrade or no linked parameter needs adjustment.
    """
    old_hw = int(config.sample_rate_hz)
    target_hw = int(new_hw_rate)
    if target_hw >= old_hw or (
        config.source_kind == "ble" and target_hw not in V5_SUPPORTED_RATES_HZ
    ):
        return None

    old_grid = int(config.resampler.target_sample_rate_hz)
    new_grid = min(old_grid, target_hw)

    candidate = replace(
        config, sample_rate_hz=target_hw,
        resampler=replace(config.resampler, target_sample_rate_hz=new_grid),
    )
    if new_grid != old_grid:
        constrain_sampling_filters(candidate)
    candidate.validate()

    old_notch = config.notch_strategy or ("comb" if config.enable_notch else "none")
    new_notch = candidate.notch_strategy or ("comb" if candidate.enable_notch else "none")
    is_ble = config.source_kind == "ble"
    old_fh = analog_fh_for_rate(old_hw) if is_ble and old_hw in V5_SUPPORTED_RATES_HZ else None
    new_fh = analog_fh_for_rate(target_hw) if is_ble else None
    changes: list[tuple[str, str, str]] = [
        ("硬件采样率", f"{old_hw} Hz", f"{target_hw} Hz"),
    ]
    if new_grid != old_grid:
        changes.append(("输出网格", f"{old_grid} Hz", f"{new_grid} Hz"))
    for label, before, after in (
        ("带通低截止", config.bandpass_low_hz, candidate.bandpass_low_hz),
        ("带通高截止", config.bandpass_high_hz, candidate.bandpass_high_hz),
    ):
        if before != after:
            changes.append((label, f"{before:g} Hz", f"{after:g} Hz"))
    if new_notch != old_notch:
        notch_names = {"none": "关闭", "single": "单频", "comb": "梳状"}
        changes.append((
            "陷波策略",
            notch_names.get(old_notch, old_notch),
            notch_names.get(new_notch, new_notch),
        ))
    if old_fh != new_fh and (old_fh is not None or new_grid != old_grid):
        before = "未设置" if old_fh is None else f"{old_fh} Hz"
        changes.append(("腕带模拟低通 fH", before, f"{new_fh} Hz"))

    if len(changes) == 1:
        return None
    return {
        "candidate": candidate,
        "old_hw_rate": old_hw,
        "new_hw_rate": target_hw,
        "old_grid_rate": old_grid,
        "new_grid_rate": new_grid,
        "old_bp_low": config.bandpass_low_hz,
        "new_bp_low": candidate.bandpass_low_hz,
        "old_bp_high": config.bandpass_high_hz,
        "new_bp_high": candidate.bandpass_high_hz,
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
        self.preview_stream_ns = None
        self.preview_deadline_ns = None
        self.configured_rate_hz = None
        self.preview_hint = "请连接腕带。"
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
        self.ble_rate = combo(
            "硬件标称采样率", ((f"{hz} Hz", hz) for hz in V5_SUPPORTED_RATES_HZ),
            config.sample_rate_hz,
        )
        self.ble_rate_label = QLabel("硬件标称采样率")
        self.ble_rate_label.setBuddy(self.ble_rate)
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

        self.reorder_hint = QLabel()
        self._refresh_reorder_hint()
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
        self.body_layout.addWidget(self.ble_rate_label)
        self.body_layout.addWidget(self.ble_rate)
        self.body_layout.addWidget(self.protocol_rate_hint)
        self.body_layout.addWidget(self.high_rate_hint)
        self.body_layout.addWidget(self.target_sample_rate)
        self.body_layout.addWidget(self.max_interp_gap)
        self.body_layout.addWidget(self.reorder_window)
        self.body_layout.addWidget(self.reorder_hint)
        self.body_layout.addWidget(self.mtu_hint)
        self.body_layout.addWidget(self.connect_button)

        self.link_summary = QLabel(
            "模拟数据仅供测试。" if config.source_kind == "mock" else "尚未连接腕带。"
        )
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
        self.analog_fh_status = QLabel("—")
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
        self._sync_hardware_rate()
        self._set_options()
        self._refresh_enabled()
        self.source.currentIndexChanged.connect(self._source_changed)
        self.device_row.device.currentIndexChanged.connect(self._device_changed)
        self.device_row.refresh.clicked.connect(self.scan_requested)
        self.sample_rate.value_changed.connect(self._hardware_rate_edited)
        self.ble_rate.currentIndexChanged.connect(self._ble_rate_selected)
        self.target_sample_rate.value_changed.connect(self._target_rate_edited)
        self.max_interp_gap.value_changed.connect(self._gap_edited)
        self.reorder_window.value_changed.connect(self._reorder_window_edited)
        self.connect_button.clicked.connect(self._connect_clicked)

    def _register_hover_help(self) -> None:
        self.hover_help.register(
            self.sample_rate, "模拟数据仅供测试。", self._dynamic_sample_rate_help,
        )
        self.hover_help.register(
            self.ble_rate, _BLE_RATES_HINT, self._dynamic_sample_rate_help,
            label=self.ble_rate_label,
        )
        self.hover_help.register(
            self.target_sample_rate, "输出频率不能高于硬件采样率。", self._dynamic_target_rate_help,
        )
        self.hover_help.register(
            self.max_interp_gap, "原始数据保留缺口。", self._dynamic_gap_help,
        )
        self.hover_help.register(
            self.reorder_window, "可设置 0.00～0.50 秒。", self._dynamic_reorder_help,
        )

    def _dynamic_sample_rate_help(self) -> str:
        if self._locked:
            return "正在采集。停止后可更改硬件标称采样率。"
        if self.config.source_kind == "mock":
            return "模拟数据仅供测试。"
        if reason := ble_rate_error(self.config):
            return reason + _BLE_RATES_HINT
        hw = self.config.sample_rate_hz
        if hw > 1000:
            return self.high_rate_hint.label.text()
        if self.configured_rate_hz == hw:
            return f"腕带采样率已设为 {hw} Hz。"
        return f"腕带每秒将采样 {hw} 次。"

    def _dynamic_target_rate_help(self) -> str:
        if self._locked:
            return "正在采集。停止后可更改输出网格采样率。"
        hw = self.config.sample_rate_hz
        grid = self.config.resampler.target_sample_rate_hz
        if reason := ble_rate_error(self.config):
            if suggestion := ble_rate_suggestion(self.config):
                return f"硬件改为 {suggestion} Hz 后，这里的 {grid} Hz 可以保留。"
            return reason + _BLE_RATES_HINT
        if grid > hw:
            return f"输出频率不能超过 {hw} Hz。请调低输出网格采样率。"
        if grid == hw:
            return f"采样和输出均为 {hw} Hz。数据连续时，每个采样点对应一行输出。"
        return f"将按 {hw} Hz 采样、{grid} Hz 输出。输出频率不能高于硬件采样率。"

    def _dynamic_gap_help(self) -> str:
        if self._locked:
            return "正在采集。停止后可更改最大插值缺口。"
        gap = self.max_interp_gap.value()
        return f"不超过 {gap:.1f} ms 的短缺口可用前后采样点补齐。原始数据保留缺口。"

    def _dynamic_reorder_help(self) -> str:
        if self._locked:
            return "正在采集。停止后可更改重排回填窗口。"
        win = self.reorder_window.value()
        if not win:
            return "不等迟到的数据。重复的采样点仍会去掉。"
        warning = "超过 0.30 秒，出现缺口时预览延迟会增加。" if win > 0.30 else ""
        return f"发现缺失的采样点时，最多等 {win:.2f} 秒。等待期间预览可能暂停。{warning}"

    def _refresh_reorder_hint(self) -> None:
        self.reorder_hint.setText(
            "数据按顺序到达时无需等待。窗口越长，出现缺口时预览可能停得越久。"
            if self.reorder_window.value() else "当前不等待迟到的数据，仍会去掉重复采样点。"
        )

    def _target_rate_limit(self) -> int:
        return int(self.sample_rate.value())

    def _confirm_rate_downgrade(self, plan: dict[str, Any]) -> bool:
        if self._downgrade_confirmer is not None:
            return bool(self._downgrade_confirmer(plan))
        box = QMessageBox(self)
        box.setWindowTitle("确认更改硬件采样率")
        box.setText(f"改为 {plan['new_hw_rate']} Hz 后，以下设置也会改变。继续吗？")
        box.setInformativeText("\n".join(
            f"• {name}：{before}  →  {after}" for name, before, after in plan["changes"]
        ))
        cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        confirm = box.addButton("确认更改", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(cancel)
        box.exec()
        accepted = box.clickedButton() is confirm
        box.deleteLater()
        return accepted

    def _ble_rate_selected(self, index: int) -> None:
        if index >= 0:
            self._hardware_rate_edited(self.ble_rate.itemData(index))

    def _sync_hardware_rate(self) -> None:
        hw = self.config.sample_rate_hz
        self.sample_rate.set_value(hw)
        with QSignalBlocker(self.ble_rate):
            self.ble_rate.setPlaceholderText(f"{hw} Hz（不支持）")
            self.ble_rate.setCurrentIndex(self.ble_rate.findData(hw))

    def _hardware_rate_edited(self, value: float) -> None:
        new_hw = int(value)
        cfg = self.config
        if self._locked or self._busy or self._scanning or new_hw == cfg.sample_rate_hz:
            self._sync_hardware_rate()
            return
        if reason := ble_rate_error(replace(cfg, sample_rate_hz=new_hw)):
            self._sync_hardware_rate()
            self.protocol_rate_hint.set_message(reason + _BLE_RATES_HINT, tone="danger")
            return
        plan = plan_hardware_rate_downgrade(cfg, new_hw)
        if plan is not None:
            if not self._confirm_rate_downgrade(plan) or self._locked:
                self._sync_hardware_rate()
                return
            candidate = plan["candidate"]
            cfg.resampler = candidate.resampler
            cfg.bandpass_low_hz = candidate.bandpass_low_hz
            cfg.bandpass_high_hz = candidate.bandpass_high_hz
            cfg.notch_strategy = candidate.notch_strategy
            cfg.enable_notch = candidate.enable_notch
        cfg.sample_rate_hz = new_hw
        self._sync_hardware_rate()
        self.target_sample_rate.set_range(MIN_TARGET_SAMPLE_RATE_HZ, new_hw)
        self.target_sample_rate.set_value(cfg.effective_sample_rate_hz)
        self._reorder_mode = None
        if not self._connected and not self._maintaining:
            self.preview_hint = "请连接腕带。"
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
        constrain_sampling_filters(self.config)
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
        self._refresh_reorder_hint()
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
        self.link_summary.setText(
            "模拟数据仅供测试。" if self.config.source_kind == "mock" else "尚未连接腕带。"
        )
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
        self._sync_hardware_rate()
        self.config.target_device_id = None
        self._connected = False
        self.connection_ready = False
        self.preview_stream_ns = None
        self.preview_deadline_ns = None
        self.configured_rate_hz = None
        self.preview_hint = "请连接腕带。"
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
        if self._locked or self._busy or self.config.source_kind != "ble":
            return
        if ble_rate_error(self.config):
            return
        index = self.device_row.device.findData(identity)
        if index < 0:
            return
        self.device_row.device.setCurrentIndex(index)
        self._connect_clicked()

    def set_scan_status(self, text: str, payload: dict | None = None) -> None:
        self.scan_status.setText(text)
        self.scan_dialog.update_status(text, payload)

    def _connect_clicked(self) -> None:
        if not self.connect_button.isEnabled():
            return
        connecting = not (self._connected or self._maintaining)
        rate_error = ble_rate_error(self.config)
        if connecting and rate_error:
            return
        payload: dict[str, object] = {"connect": connecting}
        if not rate_error:
            payload["emg_config"] = asdict(self.config)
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
        valid_rate = not ble_rate_error(self.config)
        self.device_row.refresh.setEnabled(editable and is_ble and valid_rate)
        self.scan_status.setVisible(editable and is_ble and valid_rate)
        self.lock_hint.setVisible(self._locked)
        self.sample_rate.setVisible(not is_ble)
        self.sample_rate.setEnabled(sampling_editable)
        self.ble_rate_label.setVisible(is_ble)
        self.ble_rate.setVisible(is_ble)
        self.ble_rate.setEnabled(sampling_editable)
        self.target_sample_rate.setEnabled(sampling_editable)
        self.max_interp_gap.setEnabled(sampling_editable)
        self.reorder_window.setEnabled(sampling_editable)
        self.connect_button.setEnabled(
            idle
            and (
                self._connected
                or self._maintaining
                or not is_ble
                or (valid_rate and bool(self.config.target_device_id))
            )
        )
        self._refresh_protocol_hints()

    def _refresh_protocol_hints(self) -> None:
        hw = int(self.config.sample_rate_hz)
        reason = ble_rate_error(self.config)
        supported = self.config.source_kind == "ble" and not reason
        self.analog_fh_status.setText(f"{analog_fh_for_rate(hw)} Hz" if supported else "—")
        self.high_rate_hint.set_message(
            f"{hw} Hz 需要传输更多数据。采集前请先查看预览到达率。"
            if supported and hw > 1000 and not self._locked else "",
            tone="warning",
        )
        self.protocol_rate_hint.set_message(
            _BLE_RATES_HINT if reason else "", tone="danger",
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

    @property
    def connected(self) -> bool:
        return self._connected

    def invalidate_preview(self, message: str) -> None:
        self.connection_ready = False
        self.preview_stream_ns = None
        self.preview_deadline_ns = None
        self.preview_hint = message
        self.summary.set_status(message, "neutral")
        self.link_summary.setText(message)
        self.link_status.setText(message)

    def _ble_phase(self, link: dict, payload: dict) -> tuple[str, str]:
        self.preview_stream_ns = None
        self.preview_deadline_ns = None
        self.configured_rate_hz = link.get("configured_rate_hz") if self._connected else None
        if not self._connected:
            if self._maintaining:
                return "正在重连", "连接中断，等待腕带重新连接。"
            if link.get("phase") == "connecting":
                return "正在连接", "正在连接腕带。"
            return "未连接", "未连接" if ble_rate_error(self.config) else "请连接腕带。"

        rate = self.configured_rate_hz
        if not link.get("phase1_ready") or rate is None:
            return "已连接", "已连接，尚未设置采样率。"
        if rate != self.config.sample_rate_hz or ble_rate_error(self.config):
            return "待重新配置", "采样率与当前设置不符，请重新连接腕带。"
        target = self.config.target_device_id
        if target and payload.get("device_id") != normalize_ble_device_id(target):
            return "设备不符", "请重新连接所选腕带。"
        started = link.get("stream_started_mono_ns")
        if not (
            payload.get("is_streaming") and link.get("phase2_streaming")
            and link.get("active_stream_id") and started
        ):
            return "配置已回读", f"采样率已设为 {rate} Hz，等待开流确认。"
        if payload.get("session_active"):
            return "采集中", "采集中"
        if not self._previewing:
            return "预览未启动", "预览未启动，请重新连接腕带。"
        if payload.get("first_packet_received") is not True:
            return "等待首包", f"采样率已设为 {rate} Hz，正在等待腕带数据。"
        deadline = link.get("preview_deadline_ns")
        if not deadline or deadline <= host_monotonic_ns():
            return "预览已停更", "预览已停更，请检查腕带连接。"
        self.preview_deadline_ns = deadline
        self.preview_stream_ns = started
        return "预览就绪", "正在预览"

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

        if self.config.source_kind == "ble":
            summary_text, phase = self._ble_phase(link, payload)
            self.preview_hint = phase
            self.connection_ready = self.preview_stream_ns is not None
            self.summary.set_status(
                summary_text, "positive" if self.connection_ready or session_active else "neutral",
            )
            mtu = link.get("negotiated_mtu") or "未知"
            self.link_summary.setText(f"状态：{phase} · MTU {mtu}")
            self.link_status.setText(
                f"{phase} · MTU {mtu} · "
                f"重连 {link.get('reconnect_success_count', 0)} / "
                f"{link.get('reconnect_attempt_count', 0)}"
            )
        else:
            self.connection_ready = self._connected
            if self._connected and preview_active:
                raw = (payload.get("resampling_quality") or {}).get("raw_samples_received")
                if raw == 0:
                    self.summary.set_status("等待模拟数据", "neutral")
                    self.link_summary.setText("模拟设备已连接，正在等待数据。")
                else:
                    self.summary.set_status("预览就绪", "positive")
                    self.link_summary.setText("模拟数据仅供测试。")
            elif self._connected:
                self.summary.set_status("采集中" if session_active else "已连接", "positive")
                self.link_summary.setText("状态：Mock 采集中" if session_active else "Mock 已连接")
            else:
                self.summary.set_status("未连接", "neutral")
                self.link_summary.setText("模拟数据仅供测试。")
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
        if (self.config.source_kind == "mock" and self._previewing
                and resampling.get("raw_samples_received") and not payload.get("session_active")):
            self.summary.set_status("预览就绪", "positive")
            self.link_summary.setText("模拟数据仅供测试。")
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
