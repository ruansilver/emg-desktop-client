"""Editable motion parameters, explicit runtime apply, default persistence, and 500 ms help."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from emg_client.config.models import DiscreteCollectionConfig
from emg_client.gui.components import CollapsibleSectionCard, HoverHelpManager, StatusPill
from emg_client.gui.panels.controls import combo


class MotionTuningPanel(CollapsibleSectionCard):
    apply_requested = Signal(object)
    save_requested = Signal(object)

    def __init__(self, config: DiscreteCollectionConfig) -> None:
        super().__init__("动作检测 · 实时调参", expanded=True)
        self._config = config
        self.hover_help = HoverHelpManager(self)
        self.mode = combo(
            "检测方式",
            (("手指／手腕动作", "finger_wrist"), ("整手平移", "whole_hand")),
            config.motion_mode,
        )

        # Live runtime feedback card on top
        feedback_card = QFrame()
        feedback_card.setProperty("role", "subtleCard")
        fb_layout = QVBoxLayout(feedback_card)
        fb_layout.setContentsMargins(10, 8, 10, 8)
        fb_layout.setSpacing(4)
        fb_header = QHBoxLayout()
        fb_title = QLabel("当前检测状态")
        fb_title.setProperty("role", "sectionTitle")
        self.state_badge = StatusPill("未运行")
        fb_header.addWidget(fb_title)
        fb_header.addStretch(1)
        fb_header.addWidget(self.state_badge)
        fb_layout.addLayout(fb_header)
        self._idle_feedback_text = "离散采集自动检测；连续采集中点击“应用参数”开启实时调参反馈。"
        self.feedback = QLabel(self._idle_feedback_text)
        self.feedback.setWordWrap(True)
        fb_layout.addWidget(self.feedback)
        self.body_layout.addWidget(feedback_card)

        self._primary_form = QFormLayout()
        self._primary_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self._primary_form.setSpacing(8)
        self._primary_form.addRow("检测方式", self.mode)

        self.controls: dict[str, QDoubleSpinBox] = {}
        self._primary_rows: dict[str, tuple[str, QDoubleSpinBox]] = {}
        self._advanced_rows: dict[str, tuple[str, QDoubleSpinBox]] = {}

        primary_specs = (
            ("finger_motion_on", "开始动作阈值", " m/s", 0.002, 10.0, 3, 0.01),
            ("finger_motion_off", "停稳结束阈值", " m/s", 0.001, 9.999, 3, 0.01),
            ("image_motion_on", "整手开始阈值", " 图像/s", 0.002, 10.0, 3, 0.01),
            ("image_motion_off", "整手停稳阈值", " 图像/s", 0.001, 9.999, 3, 0.01),
        )
        for key, title, unit, low, high, decimals, step in primary_specs:
            control = self._make_spin(key, unit, low, high, decimals, step, getattr(config, key))
            self._primary_rows[key] = (title, control)
            self._primary_form.addRow(title, control)
        self.body_layout.addLayout(self._primary_form)

        # Advanced timing & depth parameters collapsed by default
        self.advanced_section = CollapsibleSectionCard(
            "高级时间与深度参数", expanded=False, subtle=True
        )
        self._advanced_form = QFormLayout()
        self._advanced_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self._advanced_form.setSpacing(8)
        advanced_specs = (
            ("min_motion_duration_ms", "运动确认时长", " ms", 1.0, 2000.0, 1, 10.0),
            ("min_still_duration_ms", "停稳确认时长", " ms", 1.0, 2000.0, 1, 10.0),
            ("motion_ema_tau_s", "速度平滑常数", " s", 0.001, 2.0, 6, 0.01),
            ("max_tracking_gap_ms", "最大跟踪间隔", " ms", 50.0, 2000.0, 1, 10.0),
            ("finger_z_weight", "深度变化权重", "", 0.0, 2.0, 3, 0.05),
            ("image_z_weight", "尺度变化权重", "", 0.0, 2.0, 3, 0.05),
        )
        for key, title, unit, low, high, decimals, step in advanced_specs:
            control = self._make_spin(key, unit, low, high, decimals, step, getattr(config, key))
            self._advanced_rows[key] = (title, control)
            self._advanced_form.addRow(title, control)
        self.advanced_section.body_layout.addLayout(self._advanced_form)

        self.event_hint = QLabel(
            "离散试次的完整动作写入 events.csv。events_timing.csv 记录试次时间，"
            "也保留到时仍未停稳的截断记录。"
        )
        self.event_hint.setProperty("role", "caption")
        self.event_hint.setWordWrap(True)
        self.advanced_section.body_layout.addWidget(self.event_hint)
        self.body_layout.addWidget(self.advanced_section)

        self.apply_button = QPushButton("应用参数")
        self.apply_button.setProperty("role", "accent")
        self.save_button = QPushButton("保存为默认值")
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.apply_button, 1)
        buttons.addWidget(self.save_button, 1)
        self.body_layout.addLayout(buttons)

        self.status = QLabel(
            "采集中点击“应用参数”会重置未完成的检测，保留已确认动作。"
            "保存默认值不影响本场设置。"
        )
        self.status.setProperty("role", "caption")
        self.status.setWordWrap(True)
        self.body_layout.addWidget(self.status)

        self._register_hover_help()
        self.apply_button.clicked.connect(lambda: self._submit(self.apply_requested))
        self.save_button.clicked.connect(lambda: self._submit(self.save_requested))
        self.mode.currentIndexChanged.connect(self._mode_or_value_edited)
        for control in self.controls.values():
            control.valueChanged.connect(self._edited)
        self._sync_mode_rows()

    def _register_hover_help(self) -> None:
        for prefix, unit in (("finger", "m/s"), ("image", "图像/s")):
            for edge, text in (
                ("on", "调低后更容易检测到动作，也更容易把轻微抖动算作动作。"),
                ("off", "停稳阈值要低于开始阈值。调得越低，越难判定动作已经停止。"),
            ):
                self.hover_help.register(
                    self.controls[f"{prefix}_motion_{edge}"],
                    f"{text}单位为 {unit}。",
                    lambda prefix=prefix: self._threshold_error(prefix),
                    form=self._primary_form,
                )

        advanced_help = {
            "min_motion_duration_ms": (
                "平滑速度要连续达到开始阈值这么久。期间的净位移除以用时也要达到阈值，"
                "才确认动作开始。"
            ),
            "min_still_duration_ms": (
                "原始速度和平滑速度都不超过停稳阈值并持续这段时间，才确认动作结束。"
            ),
            "motion_ema_tau_s": "时间越长，速度曲线越平滑，动作开始和结束也可能更晚被识别。",
            "max_tracking_gap_ms": "跟丢手部超过这段时间后，重新检测动作。",
            "finger_z_weight": "调低可减小深度抖动的影响。",
            "image_z_weight": "调低可减小手在画面中变大或变小对测速的影响。",
        }
        for key, text in advanced_help.items():
            self.hover_help.register(self.controls[key], text, form=self._advanced_form)

    def _threshold_error(self, prefix: str) -> str:
        on = self.controls[f"{prefix}_motion_on"]
        off = self.controls[f"{prefix}_motion_off"]
        if off.value() < on.value():
            return ""
        mode = "整手平移" if prefix == "image" else "手指／手腕动作"
        return f"{mode}的停稳阈值（{off.text()}）必须严格小于开始阈值（{on.text()}）。"

    def _make_spin(
        self,
        key: str,
        unit: str,
        low: float,
        high: float,
        decimals: int,
        step: float,
        value: float,
    ) -> QDoubleSpinBox:
        control = QDoubleSpinBox()
        control.setDecimals(decimals)
        control.setRange(low, high)
        control.setSingleStep(step)
        control.setSuffix(unit)
        control.setAccessibleName(key)
        control.setValue(value)
        control.setKeyboardTracking(False)
        self.controls[key] = control
        return control

    def _sync_mode_rows(self) -> None:
        is_whole = self.mode.currentData() == "whole_hand"
        self._primary_form.setRowVisible(self.controls["finger_motion_on"], not is_whole)
        self._primary_form.setRowVisible(self.controls["finger_motion_off"], not is_whole)
        self._primary_form.setRowVisible(self.controls["image_motion_on"], is_whole)
        self._primary_form.setRowVisible(self.controls["image_motion_off"], is_whole)
        self._advanced_form.setRowVisible(self.controls["finger_z_weight"], not is_whole)
        self._advanced_form.setRowVisible(self.controls["image_z_weight"], is_whole)

    def values(self) -> dict:
        values = {key: control.value() for key, control in self.controls.items()}
        control = self.controls["motion_ema_tau_s"]
        if control.value() == round(self._config.motion_ema_tau_s, control.decimals()):
            values["motion_ema_tau_s"] = self._config.motion_ema_tau_s
        values["motion_mode"] = self.mode.currentData()
        return self._config.with_motion_settings(values).motion_settings()

    def _mode_or_value_edited(self) -> None:
        self._sync_mode_rows()
        self._edited()

    def _edited(self) -> None:
        self.status.setText("修改尚未应用。点击“应用参数”后，未完成的检测将重置。")

    def _submit(self, signal: Signal) -> None:
        try:
            values = self.values()
        except (ValueError, TypeError):
            reason = self._threshold_error("finger") or self._threshold_error("image")
            self.status.setText("参数无效。" + (reason or "请检查动作检测设置。"))
            return
        signal.emit(values)

    def show_feedback(self, data: dict | None) -> None:
        if not data or not data.get("sample"):
            self.feedback.setText(self._idle_feedback_text)
            self.state_badge.set_status("未运行", "neutral")
            return
        sample = data["sample"]
        raw_state = sample["evidence_state"]
        state = {
            "idle": "静止",
            "candidate": "运动候选",
            "confirmed": "运动已确认",
            "settling": "等待停稳",
            "latched": "动作完成",
            "invalid": "跟踪中断",
        }.get(raw_state, raw_state)
        tone = {
            "confirmed": "positive",
            "latched": "positive",
            "candidate": "accent",
            "settling": "warning",
            "invalid": "danger",
        }.get(raw_state, "neutral")
        if sample.get("input_status") == "missing_or_invalid":
            state = "未检测到手／跟踪无效"
            tone = "warning"
        self.state_badge.set_status(state, tone)
        mode = "整手" if data["motion_mode"] == "whole_hand" else "手指／手腕"
        raw_unit = str(data.get("metric_unit", "m/s"))
        unit = "图像/s" if raw_unit == "image/s" else raw_unit
        self.feedback.setText(
            f"当前生效 #{data['config_revision']} · {mode} · {state}\n"
            f"原始 {sample['raw_velocity_m_s']:.3f} / 平滑 "
            f"{sample['smoothed_velocity_m_s']:.3f} {unit}\n"
            f"开始 {data['threshold_on']:.3f} / 停稳 {data['threshold_off']:.3f} · "
            f"已完成 {data['completed_count']} 次"
        )
