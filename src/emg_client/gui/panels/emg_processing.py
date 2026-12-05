"""Live controls for the EMG pipeline."""

from math import ceil, floor

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QCheckBox, QFormLayout, QHBoxLayout, QLabel

from emg_client.config.models import MAX_TARGET_SAMPLE_RATE_HZ, EmgConfig
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.gui.components import CollapsibleSectionCard, LabeledSliderSpin
from emg_client.gui.panels.controls import combo

_MAX_FILTER_CUTOFF_HZ = round(MAX_TARGET_SAMPLE_RATE_HZ / 2.0 - 5.0, 1)


class EmgProcessingPanel(CollapsibleSectionCard):
    update_requested = Signal(object)

    def __init__(self, config: EmgConfig):
        super().__init__("EMG 预处理", "实时")
        self.config = config
        self.bandpass = QCheckBox("启用带通滤波")
        self.bandpass.setChecked(config.enable_bandpass)
        self.normalize = QCheckBox("启用归一化")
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

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setSpacing(8)
        form.addRow("陷波策略", self.notch)
        form.addRow("工频", self.notch_freq)
        form.addRow("整流方式", self.rectify)
        self.body_layout.addLayout(form)

        self.advanced_section = CollapsibleSectionCard(
            "高级滤波参数", expanded=False, subtle=True
        )
        self.advanced_section.body_layout.addWidget(self.order)
        hint = QLabel("修改立即发送至采集进程；原始未滤波数据始终独立保留。")
        hint.setProperty("role", "caption")
        hint.setWordWrap(True)
        self.advanced_section.body_layout.addWidget(hint)
        self.order.value_changed.connect(self._update)
        self.body_layout.addWidget(self.advanced_section)

        for control in (self.notch, self.notch_freq, self.rectify):
            control.currentIndexChanged.connect(self._update)
        for control in (self.bandpass, self.normalize):
            control.toggled.connect(self._update)
        self.refresh_sampling()

    def refresh_sampling(self) -> None:
        """Constrain filter settings before the new acquisition configuration is saved."""
        notch = self.notch.currentData()
        hz = self.notch_freq.currentData()
        limit = round(self.config.effective_sample_rate_hz / 2.0 - 5.0, 1)
        bandpass_enabled = self.bandpass.isChecked()
        # The filter uses a 4 Hz stopband and, by default, excludes the highcut edge.
        single_allowed = 2.0 < hz <= limit
        comb_min = (
            (floor(hz * 10) + 1) / 10
            if (bandpass_enabled and self.config.comb_exclude_highcut_edge)
            else ceil(hz * 10) / 10
        )
        comb_allowed = single_allowed and comb_min <= limit
        self.notch.model().item(self.notch.findData("single")).setEnabled(single_allowed)
        self.notch.model().item(self.notch.findData("comb")).setEnabled(comb_allowed)
        if (notch == "single" and not single_allowed) or (notch == "comb" and not comb_allowed):
            with QSignalBlocker(self.notch):
                self.notch.setCurrentIndex(self.notch.findData("none"))
            notch = "none"
        min_high = comb_min if (notch == "comb" and bandpass_enabled) else 0.2
        cur_low = max(0.1, float(self.lowcut.value()))
        cur_high = float(self.highcut.value())
        clamped_high = min(max(cur_high, min_high), limit)
        min_span = max(1.0, round(limit * 0.2, 1))
        if (
            cur_low >= limit
            or cur_low >= clamped_high
            or (cur_high > limit and clamped_high - cur_low < min_span)
        ):
            target_low = max(0.1, round(limit * 0.1, 1))
            new_low = min(target_low, round(clamped_high - 0.1, 1))
        else:
            new_low = cur_low
        new_high = max(clamped_high, round(new_low + 0.1, 1))
        self.lowcut.set_range(0.1, round(limit - 0.1, 1))
        self.highcut.set_range(min_high, limit)
        self.lowcut.set_value(new_low)
        self.highcut.set_value(new_high)
        self.lowcut.set_range(0.1, round(self.highcut.value() - 0.1, 1))
        self.highcut.set_range(max(min_high, round(self.lowcut.value() + 0.1, 1)), limit)
        # Keep the frequency selector available if a different fundamental would fit.
        self.notch_freq.setEnabled(notch != "none" or not comb_allowed)
        self.notch.setToolTip(f"当前输出率允许的最高滤波频率为 {limit:g} Hz")
        for control in (self.order, self.lowcut, self.highcut):
            control.setEnabled(bandpass_enabled)

        cfg = self.config
        cfg.bandpass_low_hz = float(self.lowcut.value())
        cfg.bandpass_high_hz = float(self.highcut.value())
        cfg.notch_strategy = notch
        cfg.enable_notch = notch != "none"

    def _update(self) -> None:
        cfg = self.config
        cfg.enable_bandpass = self.bandpass.isChecked()
        self.refresh_sampling()
        cfg.bandpass_order = int(self.order.value())
        cfg.notch_freq_hz = self.notch_freq.currentData()
        cfg.rectify_mode = self.rectify.currentData()
        cfg.enable_rectify = cfg.rectify_mode != "none"
        cfg.enable_normalize = self.normalize.isChecked()
        pipeline = EmgPipelineConfig.from_emg_config(cfg, effective_rate=True)
        self.summary.set_status("归一化" if cfg.enable_normalize else "µV 滤波", "neutral")
        self.update_requested.emit({"pipeline_config": pipeline.to_dict()})
