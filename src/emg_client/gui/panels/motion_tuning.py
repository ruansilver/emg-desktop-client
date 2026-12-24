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

        note = QLabel(
            "采集中点击“应用参数”即时生效并重置未完成窗口（已确认动作保留）；"
            "若动作开始后到窗口截止仍未停稳，截断记录仅留审计旁表（events_timing.csv），不混入普通训练主表（events.csv）。"
        )
        note.setProperty("role", "caption")
        note.setWordWrap(True)
        self.advanced_section.body_layout.addWidget(note)
        self.body_layout.addWidget(self.advanced_section)

        self.apply_button = QPushButton("应用参数")
        self.apply_button.setProperty("role", "accent")
        self.save_button = QPushButton("保存为默认值")
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.apply_button, 1)
        buttons.addWidget(self.save_button, 1)
        self.body_layout.addLayout(buttons)

        self.status = QLabel("修改后点击应用；保存默认值不影响正在运行的阈值。")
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
        truncation_note = (
            "若动作开始后至窗口截止仍未停稳，将记为截断试次（timeout_truncated），"
            "仅保留在审计旁表 events_timing.csv，不会进入普通训练主表 events.csv（DEC-028）。"
        )
        primary_help = {
            "finger_motion_on": (
                "手指/手腕相对运动开始阈值（m/s）。调低更灵敏但易受抖动误触发，"
                f"调高可防微动但会推迟起点判定。{truncation_note}",
                lambda: self._dynamic_threshold_help(
                    "finger_motion_on", "finger_motion_off", "m/s"
                ),
            ),
            "finger_motion_off": (
                "手指/手腕运动停稳结束阈值（m/s），须严格低于开始阈值以形成滞回、"
                f"防止动作中误判结束。{truncation_note}",
                lambda: self._dynamic_threshold_help(
                    "finger_motion_on", "finger_motion_off", "m/s"
                ),
            ),
            "image_motion_on": (
                "整手平移开始阈值（图像/s）。调低提升启动灵敏度，"
                f"调高抑制小幅晃动误触发。{truncation_note}",
                lambda: self._dynamic_threshold_help(
                    "image_motion_on", "image_motion_off", "图像/s"
                ),
            ),
            "image_motion_off": (
                f"整手平移停稳结束阈值（图像/s），须严格低于整手开始阈值。{truncation_note}",
                lambda: self._dynamic_threshold_help(
                    "image_motion_on", "image_motion_off", "图像/s"
                ),
            ),
        }
        for key, (text, dyn) in primary_help.items():
            self.hover_help.register(
                self.controls[key], text, dyn, form=self._primary_form,
            )

        advanced_help = {
            "min_motion_duration_ms": (
                "速度持续超过开始阈值的最短确认时长（ms）。调大可滤除瞬时毛刺但会增加动作起点检出滞后。",
                self._dynamic_mode_help,
            ),
            "min_still_duration_ms": (
                "速度持续低于停稳阈值的最短确认时长（ms）。调大避免短暂减速误判完成，但过大可能导致窗口截止仍未停稳而被截断仅留审计旁表。",
                self._dynamic_mode_help,
            ),
            "motion_ema_tau_s": (
                "速度指数移动平均平滑时间常数（s）。值越大速度曲线越平滑抗噪，但启停边界滞后也越明显。",
                self._dynamic_mode_help,
            ),
            "max_tracking_gap_ms": (
                "手部短暂遮挡或丢失跟踪的最大容忍间隔（ms）。超过此间隔即判定跟踪中断并重置当前动作检测。",
                self._dynamic_mode_help,
            ),
            "finger_z_weight": (
                "手指/手腕模式中沿相机深度（Z 轴）位移变化的速度权重。调低可抑制单目深度估计抖动。",
                self._dynamic_mode_help,
            ),
            "image_z_weight": (
                "整手平移模式中手部画面尺度变化的速度权重。调低可减少前后微移带来的速度波动。",
                self._dynamic_mode_help,
            ),
        }
        for key, (text, dyn) in advanced_help.items():
            self.hover_help.register(
                self.controls[key], text, dyn, form=self._advanced_form,
            )

    def _dynamic_mode_help(self) -> str:
        is_whole = self.mode.currentData() == "whole_hand"
        mode = "整手平移（图像/s）" if is_whole else "手指／手腕（m/s）"
        return f"当前检测方式：{mode}；修改后须点击“应用参数”才会在运行期生效。"

    def _dynamic_threshold_help(self, on_key: str, off_key: str, unit: str) -> str:
        on_val = self.controls[on_key].value()
        off_val = self.controls[off_key].value()
        if off_val >= on_val:
            return (
                f"无效滞回：停稳阈值（{off_val:.3f} {unit}）"
                f"必须严格小于开始阈值（{on_val:.3f} {unit}）。"
            )
        return f"当前滞回区间：停稳 {off_val:.3f} < 开始 {on_val:.3f} {unit}。"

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
        self.status.setText("草稿已修改（未应用）；点击“应用参数”即时更新。")

    def _submit(self, signal: Signal) -> None:
        try:
            values = self.values()
        except (ValueError, TypeError) as exc:
            self.status.setText(f"参数无效：{exc}")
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
