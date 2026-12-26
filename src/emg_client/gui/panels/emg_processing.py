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
        self.preprocessing_enabled: bool | None = None
        self._locked = False
        self.hover_help = HoverHelpManager(self)

        self.lock_hint = QLabel("采集期间已锁定预处理参数。仍可调整波形显示。")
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

        self.processing_hint = QLabel()
        self.processing_hint.setProperty("role", "caption")
        self.processing_hint.setWordWrap(True)
        self.body_layout.addWidget(self.processing_hint)

        self.advanced_section = CollapsibleSectionCard(
            "高级滤波参数", expanded=False, subtle=True
        )
        self.advanced_section.body_layout.addWidget(self.order)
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
            "实时带通滤波会减弱所选频段以外的信号。原始数据不受影响。",
            self._dynamic_bandpass_help,
        )
        self.hover_help.register(
            self.lowcut,
            "低截止频率要低于高截止频率。调高后会减弱更多低频信号。",
            self._bandpass_restriction,
        )
        self.hover_help.register(
            self.highcut, "高截止频率要高于低截止频率。", self._highcut_help,
        )
        self.hover_help.register(
            self.order,
            "阶数越高，越能分开频带内外的信号，也可能增加延迟。",
            self._bandpass_restriction,
        )
        self.hover_help.register(
            self.notch, "用于减弱工频干扰。", self._dynamic_notch_help, form=self._form,
        )
        self.hover_help.register(
            self.notch_freq,
            "按当地电网频率选 50 或 60 Hz。单频陷波只抑制该频率，"
            "梳状陷波还会抑制带内谐波。",
            self._frequency_restriction,
            form=self._form,
        )
        self.hover_help.register(
            self.rectify,
            "全波整流取绝对值。RMS 显示一段时间内的均方根。",
            self._dynamic_lock_help,
            form=self._form,
        )
        self.hover_help.register(
            self.normalize,
            "归一化后的数值没有单位。原始信号仍以 µV 保存。",
            self._dynamic_lock_help,
        )

    def _dynamic_lock_help(self) -> str:
        return "采集期间已锁定预处理参数。停止后可更改。" if self._locked else ""

    def _dynamic_bandpass_help(self) -> str:
        if self._locked:
            return self._dynamic_lock_help()
        if not self.config.enable_bandpass:
            return ""
        return (
            f"实时带通滤波会减弱 {self.config.bandpass_low_hz:g}～"
            f"{self.config.bandpass_high_hz:g} Hz 以外的信号。原始数据不受影响。"
        )

    def _bandpass_restriction(self) -> str:
        if self._locked:
            return self._dynamic_lock_help()
        return "" if self.config.enable_bandpass else "请先勾选“启用带通滤波”。"

    def _highcut_help(self) -> str:
        if self._locked:
            return self._dynamic_lock_help()
        return (
            f"{self._bandpass_restriction()}输出为 {self.config.effective_sample_rate_hz} Hz 时，"
            f"高截止频率不能超过 {self.highcut.spinbox.maximum():g} Hz。"
        )

    def _notch_restriction(self) -> str:
        if self._locked:
            return self._dynamic_lock_help()
        limit, _, single_allowed, comb_allowed = _filter_limits(self.config)
        hz = self.config.notch_freq_hz
        if not single_allowed:
            if hz <= 2:
                return "陷波工频须高于 2 Hz。请更改工频。"
            return f"工频 {hz:g} Hz 超过上限 {limit:g} Hz。请提高输出网格采样率。"
        if not comb_allowed and self.notch.currentData() != "single":
            return f"梳状陷波要求高截止频率高于 {hz:g} Hz。可改用单频陷波。"
        if self.preprocessing_enabled is None:
            return self.processing_hint.text()
        return ""

    def _frequency_restriction(self) -> str:
        if reason := self._notch_restriction():
            return reason
        return "请先选择单频或梳状陷波。" if self.notch.currentData() == "none" else ""

    @staticmethod
    def _warmup_text(pipeline: EmgPipelineConfig) -> str:
        seconds = pipeline.physical_warmup_seconds
        if not seconds:
            custom = "（自定义）" if pipeline.warmup_seconds is not None else ""
            return f"重置后无需预热{custom}。"
        policy = "默认" if pipeline.warmup_seconds is None else "自定义"
        return f"每次重置后需预热 {seconds:.4g} 秒（{policy}）。"

    def _dynamic_notch_help(self) -> str:
        if reason := self._notch_restriction():
            return reason
        pipeline = EmgPipelineConfig.from_emg_config(self.config, effective_rate=True)
        if pipeline.notch_strategy == "none":
            # Preview the cost of enabling either strategy, without changing the live settings.
            pipeline = pipeline.with_changes(notch_strategy="single")
            state = "陷波已关闭。若启用单频或梳状陷波，"
        else:
            state = f"{self.notch.currentText()}陷波（{pipeline.notch_freq_hz:g} Hz）。"
        cost = "预热会减少短试次的可用数据。" if pipeline.physical_warmup_seconds else ""
        return state + self._warmup_text(pipeline) + cost

    def _show_processing(self, pipeline: EmgPipelineConfig) -> None:
        self.preprocessing_enabled = pipeline.has_any_preprocessing
        stages = []
        if pipeline.enable_bandpass:
            stages.append("带通")
        if pipeline.notch_strategy != "none":
            stages.append(f"{self.notch.currentText()}陷波")
        if pipeline.rectify_mode != "none":
            stages.append("全波整流" if pipeline.rectify_mode == "full_wave" else "RMS")
        if pipeline.output_unit == "dimensionless":
            stages.append("归一化")
            summary = "归一化 · 无量纲"
        elif stages:
            summary = (stages[0] if len(stages) == 1 else "组合处理") + " · µV"
        else:
            summary = "未启用预处理 · µV"
        self.summary.set_status(summary, "neutral")
        chain = " → ".join(stages) + "。" if len(stages) > 1 else ""
        self.processing_hint.setText(
            f"输出 {pipeline.fs:g} Hz。{chain}{self._warmup_text(pipeline)}"
        )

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
        self._refresh_filter_controls()
        try:
            pipeline = EmgPipelineConfig.from_emg_config(self.config, effective_rate=True)
        except ValueError:
            # A legacy filter combination can be invalid even on a supported grid.
            self.preprocessing_enabled = None
            self.summary.set_status("设置无效", "warning")
            self.processing_hint.setText("请检查输出网格采样率、带通截止频率和陷波工频。")
            return
        self._show_processing(pipeline)

    def _refresh_filter_controls(self) -> None:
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
        self._refresh_filter_controls()
        cfg.bandpass_order = int(self.order.value())
        cfg.rectify_mode = self.rectify.currentData()
        cfg.enable_rectify = cfg.rectify_mode != "none"
        cfg.enable_normalize = self.normalize.isChecked()
        pipeline = EmgPipelineConfig.from_emg_config(cfg, effective_rate=True)
        self._show_processing(pipeline)
        self.update_requested.emit({"pipeline_config": pipeline.to_dict()})
