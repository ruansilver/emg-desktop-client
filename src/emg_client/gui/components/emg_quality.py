"""Live host arrival rate and cumulative output quality for the workbench."""

from PySide6.QtWidgets import QLabel, QWidget

from emg_client.config.models import EmgConfig


class EmgQualityStatus(QLabel):
    def __init__(self, config: EmgConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "muted")
        self.setContentsMargins(8, 0, 8, 0)
        self.setWordWrap(True)
        self.setToolTip(
            "到达率按最近一个主机时间窗收到的入口唯一样本计算，"
            "重叠帧不重复计数，无需等待重排窗口出数；毫秒高频旁路时按实际收帧计数。"
            "直接插值和空洞占比分别为本场输出中直接插值行和空洞占位行的比例。"
        )
        self._preview = False
        self.set_config(config)

    @property
    def is_preview(self) -> bool:
        return self._preview

    def set_config(self, config: EmgConfig, *, preview: bool = False) -> None:
        self._hardware_hz = config.sample_rate_hz
        self._output_hz = config.effective_sample_rate_hz
        self._window_s = config.rate_window_seconds
        self._preview = bool(preview)
        self.arrival_text = "预览中" if self._preview else "待采集"
        self._show_values("—", "—")

    def update_quality(self, quality: dict, *, preview: bool = False) -> None:
        self._hardware_hz = quality.get("hardware_sample_rate_hz", self._hardware_hz)
        self._output_hz = quality.get("target_sample_rate_hz", self._output_hz)
        self._window_s = quality.get("rate_window_seconds", self._window_s)
        self._preview = bool(preview)
        rate = quality.get("instant_rate_hz")
        self.arrival_text = "窗口未满" if rate is None else f"{rate:g} Hz"
        percentages = quality.get("sample_status_ratios", {})
        if quality.get("standardized_samples_written", 0):
            self._show_values(
                f"{percentages['direct_interpolated']:.2%}", f"{percentages['dropout_fill']:.2%}"
            )
        else:
            self._show_values("—", "—")

    def _show_values(self, interpolated: str, dropout: str) -> None:
        prefix = "预览中    ·    " if self._preview else ""
        self.setText(
            f"{prefix}标称硬件 {self._hardware_hz} Hz    ·    到达率（{self._window_s:g} s）"
            f"{self.arrival_text}    ·    有效输出 {self._output_hz} Hz    ·    "
            f"直接插值 {interpolated}    ·    空洞 {dropout}"
        )
