"""Live controls for the EMG pipeline with DEC-013 recording lock and 500 ms hover help."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, floor

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QCheckBox, QFormLayout, QHBoxLayout, QLabel

from emg_client.config.models import MAX_TARGET_SAMPLE_RATE_HZ, EmgConfig
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.gui.components import (
    CollapsibleSectionCard,
    HoverHelpManager,
    LabeledSliderSpin,
)
from emg_client.gui.panels.controls import combo

_MAX_FILTER_CUTOFF_HZ = round(MAX_TARGET_SAMPLE_RATE_HZ / 2.0 - 5.0, 1)


def _filter_limits(config: EmgConfig) -> tuple[float, float, bool, bool]:
    limit = round(config.effective_sample_rate_hz / 2.0 - 5.0, 1)
    hz = config.notch_freq_hz
    single_allowed = 2.0 < hz <= limit
    comb_min = (
        (floor(hz * 10) + 1) / 10
        if config.enable_bandpass and config.comb_exclude_highcut_edge
        else ceil(hz * 10) / 10
    )
    return limit, comb_min, single_allowed, single_allowed and comb_min <= limit


def constrain_sampling_filters(config: EmgConfig) -> None:
    """Resolve the grid-dependent notch and both bandpass edges on the proposed config."""
    limit, comb_min, single_allowed, comb_allowed = _filter_limits(config)
    notch = config.notch_strategy or ("comb" if config.enable_notch else "none")
    if (notch == "single" and not single_allowed) or (notch == "comb" and not comb_allowed):
        notch = "none"
    min_high = comb_min if notch == "comb" and config.enable_bandpass else 0.2
    low = max(0.1, config.bandpass_low_hz)
    high = min(max(config.bandpass_high_hz, min_high), limit)
    min_span = max(1.0, round(limit * 0.2, 1))
    if low >= high or (config.bandpass_high_hz > limit and high - low < min_span):
        low = min(max(0.1, round(limit * 0.1, 1)), round(high - 0.1, 1))
    config.bandpass_low_hz = low
    config.bandpass_high_hz = max(high, round(low + 0.1, 1))
    config.notch_strategy = notch
    config.enable_notch = notch != "none"


class EmgProcessingPanel(CollapsibleSectionCard):
    update_requested = Signal(object)

    def __init__(self, config: EmgConfig):
        super().__init__("EMG 预处理", "实时")
        self.config = config
        self._locked = False
        self.hover_help = HoverHelpManager(self)

        self.lock_hint = QLabel("采集期间已锁定预处理参数，仅允许调整波形显示；停采后可修改。")
        self.lock_hint.setProperty("role", "caption")
        self.lock_hint.setWordWrap(True)
        self.lock_hint.hide()
        self.body_layout.addWidget(self.lock_hint)

        self.bandpass = QCheckBox("启用带通滤波")
        self.bandpass.setChecked(config.enable_bandpass)
        self.normalize = QCheckBox("启用归一化（无量纲）")
        self.normalize.setChecked(config.enable_normalize)

        self.lowcut = LabeledSliderSpin(
            "低截止频率",
            0.1,
            round(_MAX_FILTER_CUTOFF_HZ - 0.1, 1),
            config.bandpass_low_hz,
            decimals=1,
            suffix=" Hz",
        )
        self.highcut = LabeledSliderSpin(
            "高截止频率",
            0.2,
            _MAX_FILTER_CUTOFF_HZ,
            config.bandpass_high_hz,
            decimals=1,
            suffix=" Hz",
        )
        self.order = LabeledSliderSpin("带通阶数", 1, 10, config.bandpass_order)

        self.notch = combo(
            "陷波策略",
            (("关闭", "none"), ("单频", "single"), ("梳状", "comb")),
            config.notch_strategy or ("comb" if config.enable_notch else "none"),
        )
        self.notch_freq = combo(
            "工频", (("50 Hz", 50.0), ("60 Hz", 60.0)), config.notch_freq_hz
        )
        if self.notch_freq.currentIndex() < 0:
            self.notch_freq.addItem(f"{config.notch_freq_hz:g} Hz", config.notch_freq_hz)
            self.notch_freq.setCurrentIndex(self.notch_freq.count() - 1)
        self.rectify = combo(
            "整流方式",
            (("关闭", "none"), ("全波", "full_wave"), ("均方根 (RMS)", "rms")),
            config.rectify_mode or ("full_wave" if config.enable_rectify else "none"),
        )

        toggles = QHBoxLayout()
        toggles.addWidget(self.bandpass)
        toggles.addWidget(self.normalize)
        toggles.addStretch(1)
        self.body_layout.addLayout(toggles)

        for control in (self.lowcut, self.highcut):
            self.body_layout.addWidget(control)
            control.value_changed.connect(self._update)

        self._form = QFormLayout()
        self._form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self._form.setSpacing(8)
        self._form.addRow("陷波策略", self.notch)
        self._form.addRow("工频", self.notch_freq)
        self._form.addRow("整流方式", self.rectify)
        self.body_layout.addLayout(self._form)

        self.advanced_section = CollapsibleSectionCard(
            "高级滤波参数", expanded=False, subtle=True
        )
        self.advanced_section.body_layout.addWidget(self.order)
        hint = QLabel(
            "预览期修改实时生效且不重置上游重排统计；录制期强制锁定参数，"
            "单频与梳状陷波预热期均为 1.0 秒；原始未滤波数据始终独立保留。"
        )
        hint.setProperty("role", "caption")
        hint.setWordWrap(True)
        self.advanced_section.body_layout.addWidget(hint)
        self.order.value_changed.connect(self._update)
        self.body_layout.addWidget(self.advanced_section)

        for control in (self.notch, self.notch_freq, self.rectify):
            control.currentIndexChanged.connect(self._update)
        for control in (self.bandpass, self.normalize):
            control.toggled.connect(self._update)

        self._register_hover_help()
        self.refresh_sampling()

    def _register_hover_help(self) -> None:
        self.hover_help.register(
            self.bandpass,
            "零相位/因果 Butterworth 带通滤波（默认 20–450 Hz、4 阶），滤除基线漂移与带外高频噪声。"
            "录制期间强制锁定不可更改；原始流 emg_raw.csv 始终独立保存。",
            self._dynamic_bandpass_help,
        )
        self.hover_help.register(
            self.lowcut,
            "带通下截止频率（默认 20.0 Hz），抑制运动伪迹与低频基线漂移。录制期间锁定。",
            self._dynamic_bandpass_help,
        )
        self.hover_help.register(
            self.highcut,
            "带通上截止频率（主力 1000 Hz 网格默认 450.0 Hz），须严格低于当前输出网格奈奎斯特上限。"
            "录制期间锁定。",
            self._dynamic_bandpass_help,
        )
        self.hover_help.register(
            self.order,
            "带通滤波器阶数（默认 4 阶）。"
            "阶数越高阻带越陡峭，但相位延迟与瞬态预热更明显；录制期间锁定。",
            self._dynamic_bandpass_help,
        )
        self.hover_help.register(
            self.notch,
            "工频陷波策略（默认关闭）。注意：单频陷波与梳状陷波的预热期均为 1.0 秒；"
            "在 1–3 秒离散试次中若遇蓝牙断档复位，将吞噬大量稳定段，"
            "请仅在确有明显工频干扰时开启。录制期间锁定。",
            self._dynamic_notch_help,
            form=self._form,
        )
        self.hover_help.register(
            self.notch_freq,
            "工频基频（中国大陆 50 Hz / 北美 60 Hz）。"
            "单频陷波仅抑制基频，梳状陷波抑制带内各次谐波，"
            "二者预热期均为 1.0 秒。录制期间锁定。",
            self._dynamic_notch_help,
            form=self._form,
        )
        self.hover_help.register(
            self.rectify,
            "标准流整流与包络选项（关闭 / 全波整流 / RMS 均方根）。未开启归一化时输出单位仍为 µV。"
            "录制期间锁定。",
            self._dynamic_lock_help,
            form=self._form,
        )
        self.hover_help.register(
            self.normalize,
            "启用后对标准流输出执行归一化处理：输出单位变为无量纲（dimensionless），"
            "不再以伏特（V / µV）表示，平台转换与导出亦保持 dimensionless 标注。录制期间锁定。",
            self._dynamic_lock_help,
        )

    def _dynamic_lock_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定预处理参数，仅允许调整波形曲线显示与缩放，停止采集后可修改。"
        return ""

    def _dynamic_bandpass_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定带通滤波参数，停止采集后可修改。"
        limit = round(self.config.effective_sample_rate_hz / 2.0 - 5.0, 1)
        if not self.bandpass.isChecked():
            return f"带通滤波当前已关闭；启用后允许的最高截止频率为 {limit:g} Hz。"
        return (
            f"当前输出网格 {self.config.effective_sample_rate_hz} Hz "
            f"允许的最高滤波频率为 {limit:g} Hz。"
        )

    def _dynamic_notch_help(self) -> str:
        if self._locked:
            return "采集进行中已锁定陷波参数，停止采集后可修改。"
        limit = round(self.config.effective_sample_rate_hz / 2.0 - 5.0, 1)
        hz = float(self.notch_freq.currentData() or self.config.notch_freq_hz)
        if hz > limit:
            return f"当前输出网格上限 {limit:g} Hz 低于工频 {hz:g} Hz，陷波选项已自动禁用。"
        if self.notch.currentData() in ("single", "comb"):
            return f"当前已启用陷波（预热期 1.0 s），输出网格最高滤波频率 {limit:g} Hz。"
        return f"当前输出网格允许的最高滤波频率为 {limit:g} Hz（单频/梳状陷波预热期均为 1.0 s）。"

    def set_locked(self, locked: bool) -> None:
        """Enforce DEC-013: lock all preprocessing parameters during active recording."""
        self._locked = bool(locked)
        self.lock_hint.setVisible(self._locked)
        self._apply_enabled_state()

    def _apply_enabled_state(self) -> None:
        unlocked = not self._locked
        bandpass_enabled = self.bandpass.isChecked()
        notch = self.notch.currentData()
        _, _, _, comb_allowed = _filter_limits(self.config)
        self.bandpass.setEnabled(unlocked)
        self.normalize.setEnabled(unlocked)
        self.notch.setEnabled(unlocked)
        self.rectify.setEnabled(unlocked)
        self.notch_freq.setEnabled(unlocked and (notch != "none" or not comb_allowed))
        for control in (self.order, self.lowcut, self.highcut):
            control.setEnabled(unlocked and bandpass_enabled)

    def refresh_sampling(self) -> None:
        """Render the committed settings without applying a second adjustment."""
        cfg = self.config
        # Disabled legacy cutoffs may exceed this grid. Bound the inactive controls
        # for a future enable action without rewriting the saved settings on load.
        if not cfg.enable_bandpass and cfg.bandpass_high_hz > cfg.effective_sample_rate_hz / 2 - 5:
            cfg = replace(cfg)
            constrain_sampling_filters(cfg)
        limit, comb_min, single_allowed, comb_allowed = _filter_limits(cfg)
        self.notch.model().item(self.notch.findData("single")).setEnabled(single_allowed)
        self.notch.model().item(self.notch.findData("comb")).setEnabled(comb_allowed)
        notch = cfg.notch_strategy or ("comb" if cfg.enable_notch else "none")
        with QSignalBlocker(self.notch):
            self.notch.setCurrentIndex(self.notch.findData(notch))
        min_high = comb_min if notch == "comb" and cfg.enable_bandpass else 0.2
        self.lowcut.set_range(0.1, round(cfg.bandpass_high_hz - 0.1, 1))
        self.highcut.set_range(max(min_high, round(cfg.bandpass_low_hz + 0.1, 1)), limit)
        self.lowcut.set_value(cfg.bandpass_low_hz)
        self.highcut.set_value(cfg.bandpass_high_hz)
        self._apply_enabled_state()
        self.summary.set_status("无量纲归一化" if cfg.enable_normalize else "µV 滤波", "neutral")

    def _update(self) -> None:
        if self._locked:
            return
        cfg = self.config
        cfg.enable_bandpass = self.bandpass.isChecked()
        cfg.bandpass_low_hz = float(self.lowcut.value())
        cfg.bandpass_high_hz = float(self.highcut.value())
        cfg.notch_strategy = self.notch.currentData()
        cfg.notch_freq_hz = self.notch_freq.currentData()
        constrain_sampling_filters(cfg)
        self.refresh_sampling()
        cfg.bandpass_order = int(self.order.value())
        cfg.rectify_mode = self.rectify.currentData()
        cfg.enable_rectify = cfg.rectify_mode != "none"
        cfg.enable_normalize = self.normalize.isChecked()
        pipeline = EmgPipelineConfig.from_emg_config(cfg, effective_rate=True)
        self.summary.set_status("无量纲归一化" if cfg.enable_normalize else "µV 滤波", "neutral")
        self.update_requested.emit({"pipeline_config": pipeline.to_dict()})
