"""Workbench EMG primary 3-metric status bar, DEC-018 warmup notice, and last-session retention."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from emg_client.config.models import EmgConfig

_WARN_ARRIVAL_RATIO = 0.90
_DANGER_ARRIVAL_RATIO = 0.80
_DANGER_GAP_MS = 200.0
WAITING_FOR_OUTPUT = "已收到原始信号，正在等待处理结果。"
REPEATED_WARMUP = "滤波器多次重新预热，暂时没有稳定数据。"


def classify_arrival_alert(
    arrival_ratio: float | None,
    *,
    continuous_gap_ms: float = 0.0,
) -> str:
    """Apply DEC-006 strict inequality alert thresholds (<90% warning, <80% or >200ms danger)."""
    if continuous_gap_ms > _DANGER_GAP_MS:
        return "danger"
    if arrival_ratio is None:
        return "neutral"
    if arrival_ratio < _DANGER_ARRIVAL_RATIO:
        return "danger"
    if arrival_ratio < _WARN_ARRIVAL_RATIO:
        return "warning"
    return "positive"


class EmgQualityStatus(QFrame):
    """First-screen 3 core EMG indicators (MON-01..05, MON-11, DEC-018).

    1. Current arrival rate (0.5 s ingress callback rate vs hardware rate + queue age/stall).
    2. Session raw coverage (confirmed W/S + effective/wall duration + write-queue drops).
    3. Standardized stream stability (>= 200 ms stable segments, warmup vs repeated-warmup, rail).
    Also preserves the previous session's terminal summary so resumed preview never wipes it.
    """

    def __init__(self, config: EmgConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("emgQualityStatus")
        self.setContentsMargins(0, 0, 0, 0)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 2, 8, 2)
        root.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(8)
        self.primary_label = QLabel(self)
        self.primary_label.setProperty("role", "muted")
        self.primary_label.setWordWrap(True)
        top_row.addWidget(self.primary_label, 1)

        self.repeated_warmup_label = QLabel("反复预热", self)
        self.repeated_warmup_label.setProperty("role", "banner")
        self.repeated_warmup_label.setProperty("tone", "warning")
        self.repeated_warmup_label.setContentsMargins(8, 2, 8, 2)
        self.repeated_warmup_label.hide()
        top_row.addWidget(self.repeated_warmup_label)
        root.addLayout(top_row)

        self.last_session_label = QLabel(self)
        self.last_session_label.setProperty("role", "caption")
        self.last_session_label.setWordWrap(True)
        self.last_session_label.hide()
        root.addWidget(self.last_session_label)

        self.setToolTip(
            "到达率按最近一个时间窗收到的原始采样点计算。原始覆盖以本场实际写入量为准。"
            "写队列丢样单独统计。稳定时长只累计至少 200 ms 的连续稳定输出。"
        )

        self._preview = False
        self._recording = False
        self._hardware_hz = config.sample_rate_hz
        self._output_hz = config.effective_sample_rate_hz
        self._window_s = config.rate_window_seconds
        self._preprocessing_enabled = self._infer_preprocessing_enabled(config)
        self.arrival_text = "待采集"
        self.arrival_ratio: float | None = None
        self.arrival_hz: float | None = None
        self.arrival_alert_level = "neutral"
        self.stability_state = "no_first_packet"
        self.repeated_warmup_active = False
        self.last_session_summary_text = ""
        self.set_config(config)

    @staticmethod
    def _infer_preprocessing_enabled(config: EmgConfig) -> bool:
        notch = (config.notch_strategy or ("comb" if config.enable_notch else "none")) != "none"
        rectify = bool(
            config.enable_rectify or (config.rectify_mode and config.rectify_mode != "none")
        )
        return bool(config.enable_bandpass or notch or rectify or config.enable_normalize)

    @property
    def is_preview(self) -> bool:
        return self._preview

    def text(self) -> str:
        return self.primary_label.text()

    def set_config(self, config: EmgConfig, *, preview: bool = False) -> None:
        self._hardware_hz = config.sample_rate_hz
        self._output_hz = config.effective_sample_rate_hz
        self._window_s = config.rate_window_seconds
        self._preprocessing_enabled = self._infer_preprocessing_enabled(config)
        self._preview = bool(preview)
        self._recording = False
        self.arrival_text = "统计中" if self._preview else "待采集"
        self.arrival_ratio = None
        self.arrival_hz = None
        self.arrival_alert_level = "neutral"
        self.stability_state = "no_first_packet"
        self.repeated_warmup_active = False
        self.repeated_warmup_label.hide()
        if not preview:
            self.primary_label.setText("尚未采集 · 到达率 —    |    原始覆盖 —    |    标准输出 —")
            return
        if config.source_kind == "ble":
            # BLE preview requires a valid first packet in the current stream.
            self.stability_state = "processing"
        self._render(
            coverage_text="—",
            write_drop_text="",
            stability_text=WAITING_FOR_OUTPUT if self.stability_state == "processing" else "—",
            queue_text="",
            rail_text="",
        )

    def set_last_session_summary(self, summary_text: str, *, tone: str = "neutral") -> None:
        """Persist previous session's terminal readout (MON-11); never wiped by resumed preview."""
        text = summary_text.strip()
        self.last_session_summary_text = text
        if not text:
            self.last_session_label.clear()
            self.last_session_label.hide()
            return
        self.last_session_label.setText(f"上场终值 · {text}")
        if self.last_session_label.property("tone") != tone:
            self.last_session_label.setProperty("tone", tone)
            self.last_session_label.style().unpolish(self.last_session_label)
            self.last_session_label.style().polish(self.last_session_label)
        self.last_session_label.show()

    def update_quality(
        self,
        quality: dict[str, Any],
        *,
        preview: bool = False,
        telemetry: dict[str, Any] | None = None,
        wall_elapsed_sec: float | None = None,
    ) -> None:
        self._hardware_hz = int(quality.get("hardware_sample_rate_hz", self._hardware_hz) or 1)
        self._output_hz = int(quality.get("target_sample_rate_hz", self._output_hz) or 1)
        self._window_s = float(quality.get("rate_window_seconds", self._window_s) or 0.5)
        self._preview = bool(preview)
        t = telemetry or {}
        self._recording = not preview and bool(t.get("session_active", True))
        if "preprocessing_enabled" in quality:
            self._preprocessing_enabled = bool(quality["preprocessing_enabled"])

        rate = quality.get("instant_rate_hz")
        if rate is None:
            self.arrival_hz = None
            self.arrival_ratio = None
            self.arrival_text = "统计中" if self._recording else "窗口未满"
        else:
            self.arrival_hz = float(rate)
            self.arrival_ratio = self.arrival_hz / max(1.0, float(self._hardware_hz))
            percent = f"{self.arrival_ratio:.1%}"
            for threshold in (_WARN_ARRIVAL_RATIO, _DANGER_ARRIVAL_RATIO):
                if self.arrival_ratio < threshold and percent == f"{threshold:.1%}":
                    percent = f"<{threshold:.0%}"
            self.arrival_text = f"{percent} ({self.arrival_hz:.0f} Hz)"

        link = (
            t.get("ble_link_diagnostics")
            if isinstance(t.get("ble_link_diagnostics"), dict)
            else {}
        )
        max_gap_ms = float(
            quality.get("recent_continuous_gap_ms")
            or quality.get("max_single_gap_ms")
            or 0.0
        )
        self.arrival_alert_level = classify_arrival_alert(
            self.arrival_ratio, continuous_gap_ms=max_gap_ms,
        )

        # Queue age / stall indicator
        queue_age_ms = link.get("device_queue_age_ms")
        if queue_age_ms is None:
            queue_age_ms = quality.get("queue_age_ms")
        queue_parts: list[str] = []
        if queue_age_ms is not None:
            queue_parts.append(f"队龄 {float(queue_age_ms):.0f} ms")
        if quality.get("slot_stalled"):
            queue_parts.append("槽停滞")
        queue_text = " · ".join(queue_parts)

        # P2 reports ingress and queue progress. P4 confirms W only at finalization,
        # when the controller publishes the terminal coverage in last_session_label.
        writes = t.get("session_write_accounting") or {}
        raw_drops = writes.get("raw_write_drops", 0)
        std_drops = writes.get("std_write_drops", 0)
        write_drop_text = f"原始 {raw_drops} 点 / 标准 {std_drops} 行" if writes else ""
        coverage_text = "已写入点数待确认" if self._recording else "—"
        if self._recording and wall_elapsed_sec is not None:
            coverage_text += f"（墙钟 {wall_elapsed_sec:.1f}s）"

        # Core Metric 3: Standardized stream stability & DEC-018 repeated warmup (MON-05)
        std_written = int(quality.get("standardized_samples_written", 0) or 0)
        stable_s = float(quality.get("stable_usable_seconds", 0.0) or 0.0)
        repeated_warmup = bool(quality.get("repeated_warmup_no_stable", False))
        warming_up = bool(quality.get("is_currently_warming_up", False))
        ratios = quality.get("sample_status_ratios") or {}
        warmup_ratio = float(ratios.get("filter_warmup", 0.0) or 0.0)

        self.repeated_warmup_active = False
        # The BLE stream can already have packets before this session's MARK.
        raw = quality.get("raw_samples_received")
        has_raw = bool(raw) or ((preview or raw is None) and t.get("first_packet_received") is True)
        has_output = std_written > 0 and not (preview and t.get("preview_output_received") is False)
        if not has_output and has_raw:
            self.stability_state = "processing"
            stability_text = WAITING_FOR_OUTPUT
        elif not has_output:
            self.stability_state = "no_first_packet"
            stability_text = "等待原始信号"
        elif not self._preprocessing_enabled:
            self.stability_state = "preprocessing_disabled"
            stability_text = "预处理已停用"
        elif repeated_warmup:
            self.stability_state = "repeated_warmup"
            self.repeated_warmup_active = True
            stability_text = REPEATED_WARMUP
        elif stable_s <= 0.0 and (warming_up or warmup_ratio > 0.0):
            self.stability_state = "warming_up"
            stability_text = "滤波预热中"
        else:
            self.stability_state = "stable"
            interp_pct = float(ratios.get("direct_interpolated", 0.0) or 0.0) * 100.0
            fill_pct = float(ratios.get("dropout_fill", 0.0) or 0.0) * 100.0
            stability_text = (
                f"稳定片段 {stable_s:.1f}s"
                f"（≥200ms · 插值 {interp_pct:.1f}% / 填充 {fill_pct:.1f}%）"
            )

        self.repeated_warmup_label.setVisible(self.repeated_warmup_active)

        rail_hits = int(quality.get("adc_rail_hit_samples", 0) or 0)
        all_rail_runs = int(quality.get("all_channel_rail_runs", 0) or 0)
        rail_text = (
            f"ADC 触端异常（{rail_hits} 点 / 全通道 {all_rail_runs} 段）"
            if (rail_hits > 0 or all_rail_runs > 0)
            else ""
        )

        self._render(
            coverage_text=coverage_text,
            write_drop_text=write_drop_text,
            stability_text=stability_text,
            queue_text=queue_text,
            rail_text=rail_text,
        )

    def _render(
        self,
        *,
        coverage_text: str,
        write_drop_text: str,
        stability_text: str,
        queue_text: str,
        rail_text: str,
    ) -> None:
        stage = "预览" if self._preview else ("本场" if self._recording else "待采集")
        arrival = (
            "采集中 · 到达率统计中" if self._recording and self.arrival_ratio is None
            else f"到达率（{self._window_s:g} s）{self.arrival_text}"
        )
        parts = [
            f"[{stage}] 硬件 {self._hardware_hz} Hz · 网格 {self._output_hz} Hz",
            f"① {arrival}"
            + (f"（{queue_text}）" if queue_text else ""),
            f"② 原始覆盖 {coverage_text}"
            + (f" · 写队列丢样 {write_drop_text}" if write_drop_text else ""),
            f"③ 标准输出 {stability_text}",
        ]
        if rail_text:
            parts.append(rail_text)
        self.primary_label.setText("    |    ".join(parts))


__all__ = ["EmgQualityStatus", "classify_arrival_alert"]
