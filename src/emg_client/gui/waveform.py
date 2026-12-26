"""Bounded 16-channel EMG history and min/max-preserving Qt waveform monitor."""

from __future__ import annotations

import math
import struct
import time
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import (
    QByteArray,
    QDataStream,
    QEvent,
    QPointF,
    QRectF,
    QSignalBlocker,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPolygonF,
    QRegion,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionComboBox,
    QVBoxLayout,
    QWidget,
)

from emg_client.emg.contracts import (
    RHS2116_LSB_UV,
    BleConstants,
    EmgBatch,
    EmgStandardizedBatch,
)
from emg_client.emg.reorder import LatencyDistribution
from emg_client.gui.components.controls import FlowLayout
from emg_client.gui.theme import get_theme_tokens
from emg_client.gui.waveform_model import (
    DEFAULT_WAVEFORM_SAMPLE_RATE_HZ,
    WAVEFORM_LAYERS,
    EmgRingBufferModel,
    TimeAxisLayerEnvelope,
)
from emg_client.gui.waveform_render import NO_LAYERS, WaveformRenderer
from emg_client.platform_adapters.clock import host_monotonic_ns

if TYPE_CHECKING:
    from emg_client.emg.ring_ipc import EmgWaveformDualSnapshot

_LEFT_GUTTER_PX = 86
_RIGHT_PAD_PX = 12
_TOP_PAD_PX = 20
_BOTTOM_AXIS_PX = 24
_TRACE_RASTER_CHUNK_BINS = 64
_UV_SCALE_STEPS = (10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0)
_NORM_SCALE_STEPS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
_UV_SCALE_ITEMS: tuple[tuple[str, float | None], ...] = (
    ("自动幅度", None),
    ("±10 µV", 10.0),
    ("±25 µV", 25.0),
    ("±50 µV", 50.0),
    ("±100 µV", 100.0),
    ("±250 µV", 250.0),
    ("±500 µV", 500.0),
    ("±1000 µV", 1000.0),
    ("±2000 µV", 2000.0),
)
_NORM_SCALE_ITEMS: tuple[tuple[str, float | None], ...] = (
    ("自动幅度", None),
    ("±0.1 无量纲", 0.1),
    ("±0.25 无量纲", 0.25),
    ("±0.5 无量纲", 0.5),
    ("±1.0 无量纲", 1.0),
    ("±2.0 无量纲", 2.0),
    ("±4.0 无量纲", 4.0),
    ("±8.0 无量纲", 8.0),
    ("±16.0 无量纲", 16.0),
    ("±32.0 无量纲", 32.0),
)
_VIEW_WINDOW_STEPS = (6.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.025)
_DEFAULT_VISIBLE_LAYERS: tuple[str, ...] = ("raw_arrival", "filtered")
_DEFAULT_STALL_THRESHOLD_MS = 300.0
_CATCHUP_HOLD_NS = 600_000_000
_LAYER_COLORS_LIGHT: dict[str, str] = {
    "raw_arrival": "#5A65A8",
    "unfiltered_grid": "#C96A09",
    "filtered": "#0A8754",
}
_LAYER_COLORS_DARK: dict[str, str] = {
    "raw_arrival": "#8E9AD4",
    "unfiltered_grid": "#F5B82E",
    "filtered": "#2DD496",
}
_COMPARE_COLORS_LIGHT = (
    "#1E6B7B",
    "#5746B2",
    "#B45309",
    "#15803D",
    "#B91C1C",
    "#0369A1",
    "#7E22CE",
    "#0F766E",
    "#9A3412",
    "#4338CA",
    "#3F6212",
    "#9D174D",
    "#0284C7",
    "#6D28D9",
    "#CA8A04",
    "#047857",
)
_COMPARE_COLORS_DARK = (
    "#4EB8CC",
    "#8E80F5",
    "#F59E0B",
    "#34D399",
    "#F87171",
    "#38BDF8",
    "#C084FC",
    "#2DD4BF",
    "#FB923C",
    "#818CF8",
    "#A3E635",
    "#F472B6",
    "#60A5FA",
    "#A78BFA",
    "#FACC15",
    "#4ADE80",
)


def _format_duration_label(seconds: float) -> str:
    if seconds >= 1.0 - 1e-6:
        return f"{seconds:g} 秒"
    ms = seconds * 1000.0
    if abs(ms - round(ms)) < 1e-3:
        return f"{round(ms):d} ms"
    return f"{ms:.1f} ms"


def _format_duration_compact(seconds: float) -> str:
    if seconds >= 1.0 - 1e-6:
        return f"{seconds:.1f} s"
    ms = seconds * 1000.0
    if abs(ms - round(ms)) < 0.05:
        return f"{round(ms):d} ms"
    return f"{ms:.1f} ms"


def _nice_scale(raw_max: float) -> float:
    if not math.isfinite(raw_max) or raw_max <= 1e-9:
        return 1.0
    exponent = math.floor(math.log10(raw_max))
    base = 10.0**exponent
    fraction = raw_max / base
    for step in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5, 8.0, 9.0, 10.0):
        if fraction <= step + 1e-9:
            return step * base
    return 10.0 * base


def _format_axis_value(value: float, unit: str) -> str:
    if not math.isfinite(value) or abs(value) < 1e-6:
        return "0"
    sign = "+" if value > 0 else "-"
    mag = abs(value)
    if unit == "µV":
        if mag >= 100:
            return f"{sign}{mag:.0f}"
        if mag >= 10:
            text = f"{mag:.1f}".rstrip("0").rstrip(".")
            return f"{sign}{text}"
        text = f"{mag:.2f}".rstrip("0").rstrip(".")
        return f"{sign}{text}"
    if mag >= 100:
        return f"{sign}{mag:.0f}"
    if mag >= 10:
        text = f"{mag:.1f}".rstrip("0").rstrip(".")
        return f"{sign}{text}"
    text = f"{mag:.2f}".rstrip("0").rstrip(".")
    return f"{sign}{text}"


def _format_scale(value: float, unit: str) -> str:
    if unit == "µV":
        if value >= 10:
            return f"±{value:.0f} µV"
        return f"±{value:.2g} µV"
    return f"±{value:.2f} {unit}"


def _format_compact_mag(value: float, unit: str) -> str:
    mag = abs(value)
    if not math.isfinite(mag) or mag < 1e-6:
        return "0"
    if unit == "µV":
        if mag >= 1000.0:
            scaled = f"{mag / 1000.0:.1f}".rstrip("0").rstrip(".")
            return f"{scaled}k"
        if mag >= 10.0:
            return f"{mag:.0f}"
        return f"{mag:.1f}".rstrip("0").rstrip(".")
    if mag >= 100.0:
        return f"{mag:.0f}"
    if mag >= 10.0:
        return f"{mag:.1f}".rstrip("0").rstrip(".")
    return f"{mag:.2f}".rstrip("0").rstrip(".")


def _format_compact_lane_scale(y_low: float, y_high: float, is_sym: bool, unit: str) -> str:
    if is_sym or abs(y_low + y_high) <= 1e-6 * max(1.0, abs(y_high)):
        return f"±{_format_compact_mag(max(abs(y_low), abs(y_high)), unit)}"
    if y_low <= 0.0 <= y_high:
        return f"0~{_format_compact_mag(y_high, unit)}"
    mid = 0.5 * (y_low + y_high)
    half = 0.5 * (y_high - y_low)
    sign = "-" if mid < 0.0 else ""
    return f"{sign}{_format_compact_mag(mid, unit)}±{_format_compact_mag(half, unit)}"


def _format_cursor_value(value: float, unit: str) -> str:
    if not math.isfinite(value):
        return "—"
    if abs(value) < 1e-6:
        return f"0 {unit}"
    sign = "+" if value > 0 else "-"
    mag = abs(value)
    if unit == "µV":
        if mag >= 100.0:
            return f"{sign}{mag:.0f} {unit}"
        if mag >= 10.0:
            return f"{sign}{mag:.1f} {unit}"
        return f"{sign}{mag:.2f} {unit}"
    if mag >= 100.0:
        return f"{sign}{mag:.0f} {unit}"
    if mag >= 10.0:
        return f"{sign}{mag:.1f} {unit}"
    return f"{sign}{mag:.2f} {unit}"


def _time_axis_tick_count(plot_w: float) -> int:
    return 4 if plot_w >= 260 else 2


@lru_cache(maxsize=128)
def _pen_for(rgba: int, width: float, style: Qt.PenStyle) -> QPen:
    return QPen(QColor.fromRgba(rgba), width, style)


def _pen(color: QColor, width: float, style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> QPen:
    return _pen_for(color.rgba(), width, style)


def _point_polygon(x: np.ndarray, y: np.ndarray) -> QPolygonF:
    """Load Qt's public double-precision point stream without Python Qt wrappers."""
    coordinates = np.empty((len(x), 2), dtype=">f8")
    coordinates[:, 0], coordinates[:, 1] = x, y
    # Qt_6_0 uses a uint32 length followed by two float64 coordinates per point.
    # The caller bounds point counts to the current viewport, far below 2**32.
    stream = QDataStream(QByteArray(struct.pack(">I", len(x)) + coordinates.tobytes()))
    stream.setVersion(QDataStream.Version.Qt_6_0)
    stream.setByteOrder(QDataStream.ByteOrder.BigEndian)
    stream.setFloatingPointPrecision(QDataStream.FloatingPointPrecision.DoublePrecision)
    polygon = QPolygonF()
    stream >> polygon
    return polygon


def _raster_trace_parts(
    painter: QPainter, x: np.ndarray, *,
    dense: bool, y: float, height: float,
):
    """Bound Qt's dense polygon/stroker work without changing the visible geometry.

    Disjoint integer clips avoid alpha overdraw. Two extra vertices on either
    side keep artificial path endpoints outside the visible strip, preserving
    joins, the envelope fill, and existing caller clipping at any device ratio.
    """
    count = len(x)
    if not dense or count <= 2 * _TRACE_RASTER_CHUNK_BINS:
        yield 0, count
        return
    for start in range(0, count, _TRACE_RASTER_CHUNK_BINS):
        end = min(count, start + _TRACE_RASTER_CHUNK_BINS)
        first, last = max(0, start - 2), min(count, end + 2)
        left = math.floor(x[start]) if start else math.floor(x[0]) - 3
        right = math.floor(x[end]) if end < count else math.ceil(x[-1]) + 3
        painter.save()
        try:
            painter.setClipRect(QRectF(left, y, right - left, height),
                                Qt.ClipOperation.IntersectClip)
            yield first, last
        finally:
            painter.restore()


class EmgWaveformMonitor(QWidget):
    """Display rolling three-layer EMG waveforms on a true timeline without dropping peaks."""

    channel_focus_changed = Signal(object)
    visible_channels_changed = Signal(object)
    compare_layout_changed = Signal(str)
    per_channel_scale_changed = Signal(bool)
    scrub_state_changed = Signal(bool)
    freeze_locked_changed = Signal(bool)
    view_seconds_changed = Signal(object)
    batch_appended = Signal(object, int)
    cleared = Signal()
    sample_rate_changed = Signal(int)
    processing_changed = Signal(str, bool)
    acquisition_active_changed = Signal(bool)
    preview_active_changed = Signal(bool)
    empty_message_changed = Signal(str)
    layers_changed = Signal(tuple)
    refresh_hz_changed = Signal(int)
    preprocessing_enabled_changed = Signal(bool)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        channels: int = BleConstants.EMG_CHANNEL_COUNT,
        sample_rate_hz: int = DEFAULT_WAVEFORM_SAMPLE_RATE_HZ,
        raw_sample_rate_hz: int | None = None,
        history_seconds: float = 6.0,
        refresh_hz: int = 30,
        model: EmgRingBufferModel | None = None,
        header_title: str | None = None,
    ) -> None:
        super().__init__(parent)
        if channels <= 0 or sample_rate_hz <= 0 or history_seconds <= 0:
            raise ValueError("channels, sample rate, and history duration must be positive")
        if not 1 <= refresh_hz <= 240:
            raise ValueError("refresh_hz must be between 1 and 240")

        self.refresh_hz = int(refresh_hz)
        self.model = model if model is not None else EmgRingBufferModel(
            channels=channels,
            sample_rate_hz=sample_rate_hz,
            raw_sample_rate_hz=raw_sample_rate_hz,
            history_seconds=history_seconds,
        )
        self._owns_model_writes = model is None
        self._model_attached = False
        self._theme = "light"
        self._display_mode = "filtered"
        self._legacy_raw_mode = False
        self._visible_layers: tuple[str, ...] = _DEFAULT_VISIBLE_LAYERS
        self._preprocessing_enabled: bool | None = None
        self._last_reported_preproc_disabled: bool = False
        self._view_seconds: float | None = None
        self._fixed_scale: float | None = None
        self._saved_fixed_scale_by_unit: dict[str, float | None] = {"µV": None, "无量纲": None}
        self._scale_combo_unit: str = ""
        self._focused_channel: int | None = None
        self._visible_channels: tuple[int, ...] | None = None
        self._compare_layout: str = "stacked"
        self._per_channel_scale: bool = False
        self._show_per_channel_scale_control: bool = True
        self._show_channel_control: bool = True
        self._compact_toolbar_mode: bool = False
        self._hovered_channel: int | None = None
        self._hover_cursor_frac: float | None = None
        self._hover_cursor_channel: int | None = None
        self._last_readout_rect: QRectF | None = None
        self._signal_normalized = False
        self._rectify_mode = "none"
        self._acquisition_active = False
        self._preview_active = False
        self.empty_message: str = ""
        self._has_received_data = self.model.has_any_data
        self._last_data_arrival_ns: int | None = None
        self._stall_threshold_ms: float = _DEFAULT_STALL_THRESHOLD_MS
        self._stall_ms: int = 0
        self._catchup_until_ns: int = 0
        self._manual_catching_up: bool = False
        self._stream_status_badge: str = ""
        self._last_scale_value = 0.0
        self._last_y_bounds: dict[int, tuple[float, float]] = {}
        self._last_bounds_symmetric: bool = True
        self._last_secondary_scale_value = 0.0
        self._last_secondary_y_bounds: dict[int, tuple[float, float]] = {}
        self._last_secondary_bounds_symmetric: bool = True
        self._channel_anomalies: dict[int, dict[str, str]] = {}
        self._scrub_active = False
        self._freeze_locked = False
        self._pan_offset_samples = 0
        self._scrub_window_samples: int | None = None
        self._scrub_cursor_frac: float | None = None
        self.painted_frames = 0
        self.last_paint_duration_ms = 0.0
        self.last_paint_sample_count = 0
        self.last_paint_completed_mono_ns = 0
        self.reset_display_age()
        self._dirty = True
        self._dirty_region: QRegion | None = None
        self._render_enabled = True
        self._meta_dirty = True
        self._renderer = WaveformRenderer(self)

        # Compatibility proxy combo (hidden; three-layer checkboxes are the primary 1.2.1 control).
        self.mode_combo = QComboBox(self)
        self.mode_combo.setAccessibleName("波形信号类型")
        self.mode_combo.addItem("滤波波形", userData="filtered")
        self.mode_combo.addItem("原始波形", userData="raw")
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.mode_combo.hide()

        self._compact_layer_labels = False
        self._header_title_text = header_title
        self.raw_layer_check = QCheckBox("原始信号", self)
        self.raw_layer_check.setAccessibleName("显示原始到包曲线")
        self.raw_layer_check.setToolTip("原始信号（µV）。缺失处留空。")
        self.raw_layer_check.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.raw_layer_check.setChecked("raw_arrival" in self._visible_layers)
        self.raw_layer_check.toggled.connect(
            lambda checked: self._on_layer_check_toggled("raw_arrival", checked)
        )

        self.grid_layer_check = QCheckBox("未滤波网格", self)
        self.grid_layer_check.setAccessibleName("显示未滤波网格曲线")
        self.grid_layer_check.setToolTip(
            "按输出频率排列的未滤波信号（µV），可核对插值和降采效果。"
        )
        self.grid_layer_check.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.grid_layer_check.setChecked("unfiltered_grid" in self._visible_layers)
        self.grid_layer_check.toggled.connect(
            lambda checked: self._on_layer_check_toggled("unfiltered_grid", checked)
        )

        self.filtered_layer_check = QCheckBox("滤波输出", self)
        self.filtered_layer_check.setAccessibleName("显示最终滤波输出曲线")
        self.filtered_layer_check.setToolTip(
            "按已启用的预处理设置显示信号。关闭全部预处理后无滤波输出。"
        )
        self.filtered_layer_check.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.filtered_layer_check.setChecked("filtered" in self._visible_layers)
        self.filtered_layer_check.toggled.connect(
            lambda checked: self._on_layer_check_toggled("filtered", checked)
        )
        self._layer_checks: dict[str, QCheckBox] = {
            "raw_arrival": self.raw_layer_check,
            "unfiltered_grid": self.grid_layer_check,
            "filtered": self.filtered_layer_check,
        }
        self._refresh_layer_check_styles()

        self.window_combo = QComboBox(self)
        self.window_combo.setProperty("role", "compactCombo")
        self.window_combo.setAccessibleName("波形时间窗")
        self.window_combo.setToolTip("选择最近显示的时间范围（也可在波形区直接滚动鼠标滚轮缩放）")
        self.window_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.window_combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        for seconds in self._view_steps():
            label = _format_duration_label(seconds)
            data = None if seconds >= self.history_seconds - 1e-6 else seconds
            self.window_combo.addItem(label, userData=data)
        self.window_combo.currentIndexChanged.connect(self._window_changed)

        self.scale_combo = QComboBox(self)
        self.scale_combo.setProperty("role", "compactCombo")
        self.scale_combo.setAccessibleName("波形幅度刻度")
        self.scale_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.scale_combo.setMinimumContentsLength(6)
        self.scale_combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.scale_combo.currentIndexChanged.connect(self._scale_changed)

        self.per_channel_scale_button = QPushButton("各道独立", self)
        self.per_channel_scale_button.setProperty("role", "compactGhost")
        self.per_channel_scale_button.setCheckable(True)
        self.per_channel_scale_button.setAccessibleName("各通道独立幅度刻度")
        self.per_channel_scale_button.toggled.connect(self.set_per_channel_scale)

        self.freeze_button = QPushButton("冻结", self)
        self.freeze_button.setProperty("role", "compactGhost")
        self.freeze_button.setCheckable(True)
        self.freeze_button.setEnabled(self.sample_count > 0)
        self.freeze_button.setAccessibleName("冻结或恢复实时波形")
        self.freeze_button.toggled.connect(self._on_freeze_button_toggled)

        self.zoom_out_button = QPushButton("－", self)
        self.zoom_out_button.setProperty("role", "compactGhost")
        self.zoom_out_button.setFixedWidth(26)
        self.zoom_out_button.setAccessibleName("缩小波形幅度")
        self.zoom_out_button.setToolTip("缩小波幅（增大显示量程，支持全通道与单通道；Ctrl+滚轮下）")
        self.zoom_out_button.clicked.connect(self.zoom_scale_out)

        self.zoom_in_button = QPushButton("＋", self)
        self.zoom_in_button.setProperty("role", "compactGhost")
        self.zoom_in_button.setFixedWidth(26)
        self.zoom_in_button.setAccessibleName("放大波形幅度")
        self.zoom_in_button.setToolTip("放大波幅（提高显示灵敏度，支持全通道与单通道；Ctrl+滚轮上）")
        self.zoom_in_button.clicked.connect(self.zoom_scale_in)

        self.auto_scale_button = QPushButton("自动", self)
        self.auto_scale_button.setProperty("role", "compactGhost")
        self.auto_scale_button.setEnabled(False)
        self.auto_scale_button.setToolTip("恢复自适应幅度刻度")
        self.auto_scale_button.clicked.connect(lambda: self.set_fixed_scale(None))

        self.channel_combo = QComboBox(self)
        self.channel_combo.setProperty("role", "compactCombo")
        self.channel_combo.setAccessibleName("波形通道聚焦")
        self.channel_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.channel_combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.channel_combo.addItem("全部通道", userData=None)
        for ch in range(self.channels):
            self.channel_combo.addItem(f"CH{ch + 1:02d}", userData=ch)
        self.channel_combo.currentIndexChanged.connect(self._channel_changed)

        self.prev_channel_button = QPushButton("◀", self)
        self.prev_channel_button.setProperty("role", "compactGhost")
        self.prev_channel_button.setFixedWidth(26)
        self.prev_channel_button.setAccessibleName("上一通道")
        self.prev_channel_button.setToolTip("查看上一通道")
        self.prev_channel_button.hide()
        self.prev_channel_button.clicked.connect(lambda: self.step_focused_channel(-1))

        self.next_channel_button = QPushButton("▶", self)
        self.next_channel_button.setProperty("role", "compactGhost")
        self.next_channel_button.setFixedWidth(26)
        self.next_channel_button.setAccessibleName("下一通道")
        self.next_channel_button.setToolTip("查看下一通道")
        self.next_channel_button.hide()
        self.next_channel_button.clicked.connect(lambda: self.step_focused_channel(1))

        self.all_channels_button = QPushButton("返回 16 通道", self)
        self.all_channels_button.setProperty("role", "compactGhost")
        self.all_channels_button.hide()
        self.all_channels_button.clicked.connect(lambda: self.set_focused_channel(None))

        # Kept hidden as a compatibility attribute; canvas tooltip holds full interaction help.
        self.hint_label = QLabel(
            "点 CHxx 放大 · 按住左键拖动看历史并滚轮缩放（松开回最新）", self
        )
        self.hint_label.setProperty("role", "caption")
        self.hint_label.hide()

        self.scale_label = QLabel("单位 µV", self)
        self.scale_label.setProperty("role", "muted")
        self.scale_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.sample_label = QLabel("等待 EMG 数据", self)
        self.sample_label.setProperty("role", "muted")
        self.sample_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.processing_label = QLabel(self)
        self.processing_label.setProperty("role", "caption")
        self.processing_label.setWordWrap(True)
        self.processing_label.setContentsMargins(2, 1, 2, 2)
        self.processing_label.hide()

        # Row 1: optional title + compact view status + three color-coded layer toggles + actions.
        self._header_bar = QWidget(self)
        self._header_bar.setMinimumHeight(28)
        self._header_layout = QHBoxLayout(self._header_bar)
        self._header_layout.setContentsMargins(0, 0, 0, 3)
        self._header_layout.setSpacing(6)
        self.header_title_label: QLabel | None = None
        if header_title:
            self.header_title_label = QLabel(header_title, self._header_bar)
            self.header_title_label.setProperty("role", "monitorTitle")
            self.header_title_label.setSizePolicy(
                QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
            )
            self._header_layout.addWidget(self.header_title_label)
        self._header_layout.addWidget(self.scale_label)
        self._header_layout.addWidget(self.raw_layer_check)
        self._header_layout.addWidget(self.grid_layer_check)
        self._header_layout.addWidget(self.filtered_layer_check)
        self._header_layout.addStretch(1)
        self._compact_layers_group: QWidget | None = None
        self._header_actions_layout = QHBoxLayout()
        self._header_actions_layout.setContentsMargins(0, 0, 0, 0)
        self._header_actions_layout.setSpacing(4)
        self._header_layout.addLayout(self._header_actions_layout)

        # Row 2: instrument controls wrapped cleanly by atomic group (no blank/crushed combos).
        self._channel_group = QWidget(self)
        ch_group_layout = QHBoxLayout(self._channel_group)
        ch_group_layout.setContentsMargins(0, 0, 0, 0)
        ch_group_layout.setSpacing(4)
        self._channel_caption = QLabel("通道", self._channel_group)
        self._channel_caption.setProperty("role", "caption")
        ch_group_layout.addWidget(self._channel_caption)
        ch_group_layout.addWidget(self.channel_combo)
        ch_group_layout.addWidget(self.prev_channel_button)
        ch_group_layout.addWidget(self.next_channel_button)
        ch_group_layout.addWidget(self.all_channels_button)

        self._window_group = QWidget(self)
        win_group_layout = QHBoxLayout(self._window_group)
        win_group_layout.setContentsMargins(0, 0, 0, 0)
        win_group_layout.setSpacing(4)
        self._window_caption = QLabel("时间窗", self._window_group)
        self._window_caption.setProperty("role", "caption")
        win_group_layout.addWidget(self._window_caption)
        win_group_layout.addWidget(self.window_combo)

        self._scale_group = QWidget(self)
        scale_group_layout = QHBoxLayout(self._scale_group)
        scale_group_layout.setContentsMargins(0, 0, 0, 0)
        scale_group_layout.setSpacing(4)
        self._scale_caption = QLabel("幅度", self._scale_group)
        self._scale_caption.setProperty("role", "caption")
        scale_group_layout.addWidget(self._scale_caption)
        scale_group_layout.addWidget(self.scale_combo)
        scale_group_layout.addWidget(self.zoom_out_button)
        scale_group_layout.addWidget(self.zoom_in_button)
        scale_group_layout.addWidget(self.auto_scale_button)

        # Extension slot for S040 (per-channel scale) & S041 (freeze lock).
        self._extension_group = QWidget(self)
        self._extension_layout = QHBoxLayout(self._extension_group)
        self._extension_layout.setContentsMargins(0, 0, 0, 0)
        self._extension_layout.setSpacing(4)
        self._extension_group.hide()

        self._instrument_bar = QWidget(self)
        self._instrument_bar.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        )
        self._instrument_layout = FlowLayout(self._instrument_bar, h_spacing=8, v_spacing=4)
        self._instrument_layout.setContentsMargins(0, 0, 0, 4)
        self._instrument_layout.addWidget(self._channel_group)
        self._instrument_layout.addWidget(self._window_group)
        self._instrument_layout.addWidget(self._scale_group)
        self._instrument_layout.addWidget(self._extension_group)
        self._instrument_layout.addWidget(self.sample_label)

        self.canvas = _WaveformCanvas(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._header_bar)
        layout.addWidget(self._instrument_bar)
        layout.addWidget(self.processing_label)
        layout.addWidget(self.canvas, 1)

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(max(1, round(1000 / self.refresh_hz)))
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._paint_if_needed)
        self._meta_timer = QTimer(self)
        self._meta_timer.setSingleShot(True)
        self._meta_timer.setInterval(80)
        self._meta_timer.timeout.connect(self._refresh_meta_if_needed)
        self.add_toolbar_widget(self.per_channel_scale_button)
        self.add_toolbar_widget(self.freeze_button)
        self._sync_scale_combo_unit(preserve_scale=False)
        self._refresh_per_channel_scale_button()
        self._refresh_freeze_button()
        self._update_combo_min_widths()
        self._refresh_processing_label()
        self._attach_history()

    def add_header_action(self, widget: QWidget) -> None:
        """Mount a right-aligned action button into Row 1 of the compact waveform header."""
        widget.setParent(self._header_bar)
        self._header_actions_layout.addWidget(widget)

    def add_toolbar_widget(self, widget: QWidget) -> None:
        """Mount an extension instrument control (e.g., per-channel scale / freeze) on Row 2."""
        widget.setParent(self._extension_group)
        self._extension_layout.addWidget(widget)
        self._sync_extension_group_visibility()
        self._instrument_layout.invalidate()

    def _sync_extension_group_visibility(self) -> None:
        any_visible = any(
            self._extension_layout.itemAt(i).widget() is not None
            and not self._extension_layout.itemAt(i).widget().isHidden()
            for i in range(self._extension_layout.count())
        )
        self._extension_group.setVisible(any_visible)

    def set_per_channel_scale_control_visible(self, visible: bool) -> None:
        """Show or hide the embedded Row-2 per-channel button (e.g. zoom dialog has its own)."""
        self._show_per_channel_scale_control = bool(visible)
        self.per_channel_scale_button.setVisible(self._show_per_channel_scale_control)
        self._sync_extension_group_visibility()
        self._instrument_layout.invalidate()

    def set_channel_control_visible(self, visible: bool) -> None:
        """Show or hide embedded Row-2 channel selector group (attributes stay accessible)."""
        self._show_channel_control = bool(visible)
        self._channel_group.setVisible(self._show_channel_control)
        self._update_responsive_toolbar()
        self._instrument_layout.invalidate()

    def set_compact_toolbar_mode(self, compact: bool) -> None:
        """Merge layer toggles and scale status into the instrument bar (for EmgZoomDialog)."""
        compact = bool(compact)
        if compact == self._compact_toolbar_mode:
            return
        self._compact_toolbar_mode = compact
        if compact:
            self._header_layout.removeWidget(self.scale_label)
            for cb in (self.raw_layer_check, self.grid_layer_check, self.filtered_layer_check):
                self._header_layout.removeWidget(cb)
            if self._compact_layers_group is None:
                grp = QWidget(self._instrument_bar)
                lay = QHBoxLayout(grp)
                lay.setContentsMargins(0, 0, 0, 0)
                lay.setSpacing(6)
                self._compact_layers_group = grp
            grp_lay = self._compact_layers_group.layout()
            for cb in (self.raw_layer_check, self.grid_layer_check, self.filtered_layer_check):
                cb.setParent(self._compact_layers_group)
                grp_lay.addWidget(cb)
            self._compact_layers_group.show()
            self.scale_label.setParent(self._instrument_bar)
            # Order: layers -> channel -> window -> scale -> extension -> scale_label -> sample
            while self._instrument_layout.count():
                self._instrument_layout.takeAt(0)
            for widget in (
                self._compact_layers_group,
                self._channel_group,
                self._window_group,
                self._scale_group,
                self._extension_group,
                self.scale_label,
                self.sample_label,
            ):
                self._instrument_layout.addWidget(widget)
            self._header_bar.hide()
        else:
            while self._instrument_layout.count():
                self._instrument_layout.takeAt(0)
            if self._compact_layers_group is not None:
                grp_lay = self._compact_layers_group.layout()
                for cb in (
                    self.raw_layer_check,
                    self.grid_layer_check,
                    self.filtered_layer_check,
                ):
                    grp_lay.removeWidget(cb)
                self._compact_layers_group.hide()
            self.scale_label.setParent(self._header_bar)
            insert_idx = 1 if self.header_title_label is not None else 0
            self._header_layout.insertWidget(insert_idx, self.scale_label)
            for offset, cb in enumerate(
                (self.raw_layer_check, self.grid_layer_check, self.filtered_layer_check),
                start=1,
            ):
                cb.setParent(self._header_bar)
                self._header_layout.insertWidget(insert_idx + offset, cb)
            for widget in (
                self._channel_group,
                self._window_group,
                self._scale_group,
                self._extension_group,
                self.sample_label,
            ):
                self._instrument_layout.addWidget(widget)
            self._header_bar.show()
        self._update_responsive_toolbar()
        self._instrument_layout.invalidate()

    def _combo_chrome_width(self, combo: QComboBox) -> int:
        opt = QStyleOptionComboBox()
        combo.initStyleOption(opt)
        edit = combo.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            opt,
            QStyle.SubControl.SC_ComboBoxEditField,
            combo,
        )
        if combo.width() > 0 and edit.width() > 0:
            return max(34, combo.width() - edit.width())
        return 42

    def _update_combo_min_widths(self) -> None:
        changed = False
        win_fm = self.window_combo.fontMetrics()
        win_text_w = max(
            (win_fm.horizontalAdvance(self.window_combo.itemText(i))
             for i in range(self.window_combo.count())),
            default=44,
        )
        win_min = win_text_w + self._combo_chrome_width(self.window_combo) + 6
        if self.window_combo.minimumWidth() != win_min:
            self.window_combo.setMinimumWidth(win_min)
            changed = True

        ch_fm = self.channel_combo.fontMetrics()
        ch_text_w = max(
            (ch_fm.horizontalAdvance(self.channel_combo.itemText(i))
             for i in range(self.channel_combo.count())),
            default=52,
        )
        ch_min = ch_text_w + self._combo_chrome_width(self.channel_combo) + 6
        if self.channel_combo.minimumWidth() != ch_min:
            self.channel_combo.setMinimumWidth(ch_min)
            changed = True

        scale_fm = self.scale_combo.fontMetrics()
        item_widths = [
            scale_fm.horizontalAdvance(self.scale_combo.itemText(i))
            for i in range(self.scale_combo.count())
        ]
        cur_scale_w = scale_fm.horizontalAdvance(self.scale_combo.currentText() or "自动幅度")
        base_scale_w = max(
            [scale_fm.horizontalAdvance("自动幅度"), cur_scale_w, *item_widths]
        )
        scale_min = base_scale_w + self._combo_chrome_width(self.scale_combo) + 6
        if self.scale_combo.minimumWidth() != scale_min:
            self.scale_combo.setMinimumWidth(scale_min)
            changed = True

        freeze_fm = self.freeze_button.fontMetrics()
        freeze_w = (
            max(
                freeze_fm.horizontalAdvance("冻结"),
                freeze_fm.horizontalAdvance("恢复实时"),
            )
            + 18
        )
        if self.freeze_button.minimumWidth() != freeze_w or (
            self.freeze_button.maximumWidth() != freeze_w
        ):
            self.freeze_button.setFixedWidth(freeze_w)
            changed = True
        if changed:
            self._instrument_layout.invalidate()

    def _update_layer_check_texts(self) -> None:
        compact = self._compact_layer_labels
        self.raw_layer_check.setText("原始" if compact else "原始信号")
        self.grid_layer_check.setText("网格" if compact else "未滤波网格")
        filt_wide = {
            "none": "滤波输出",
            "full_wave": "滤波·全波",
            "rms": "滤波·RMS",
        }[self._rectify_mode]
        filt_compact = {
            "none": "滤波",
            "full_wave": "全波",
            "rms": "RMS",
        }[self._rectify_mode]
        self.filtered_layer_check.setText(filt_compact if compact else filt_wide)

    def _should_show_processing_notice(self) -> bool:
        if not self._visible_layers:
            return True
        if "filtered" in self._visible_layers and self.is_preprocessing_disabled:
            return True
        return self.is_mixed_units

    def _update_responsive_toolbar(self) -> None:
        width = self.width()
        changed = False
        compact_layers = 0 < width < 640
        if compact_layers != self._compact_layer_labels:
            self._compact_layer_labels = compact_layers
            self._update_layer_check_texts()
            changed = True
        show_scale = width == 0 or width >= 560
        if (not self.scale_label.isHidden()) != show_scale:
            self.scale_label.setVisible(show_scale)
            changed = True
        show_win_cap = width == 0 or width >= (
            1060 if self._compact_toolbar_mode else (960 if self._show_channel_control else 760)
        )
        if (not self._window_caption.isHidden()) != show_win_cap:
            self._window_caption.setVisible(show_win_cap)
            changed = True
        show_compact_caps = width == 0 or width >= (
            1020 if self._compact_toolbar_mode else (900 if self._show_channel_control else 700)
        )
        if (not self._channel_caption.isHidden()) != show_compact_caps:
            self._channel_caption.setVisible(show_compact_caps)
            changed = True
        if (not self._scale_caption.isHidden()) != show_compact_caps:
            self._scale_caption.setVisible(show_compact_caps)
            changed = True
        show_sample = width == 0 or width >= (
            960 if self._compact_toolbar_mode else (750 if self._show_channel_control else 560)
        )
        if (not self.sample_label.isHidden()) != show_sample:
            self.sample_label.setVisible(show_sample)
            changed = True
        if changed:
            self._instrument_layout.invalidate()

    @property
    def channels(self) -> int:
        return self.model.channels

    @property
    def sample_rate_hz(self) -> int:
        return self.model.sample_rate_hz

    @property
    def history_seconds(self) -> float:
        return self.model.history_seconds

    @property
    def capacity(self) -> int:
        return self.model.capacity

    @property
    def _raw(self) -> np.ndarray:
        return self.model.raw

    @property
    def _filtered(self) -> np.ndarray:
        return self.model.filtered

    @property
    def _seq(self) -> np.ndarray:
        return self.model.seq

    @property
    def _break_before(self) -> np.ndarray:
        return self.model.break_before

    @property
    def _warmup(self) -> np.ndarray:
        return self.model.warmup

    @property
    def _head(self) -> int:
        return self.model.head

    @property
    def _count(self) -> int:
        return self.model.count

    @property
    def _next_seq(self) -> int | None:
        return self.model.next_seq

    @history_seconds.setter
    def history_seconds(self, seconds: float) -> None:
        if seconds <= 0:
            raise ValueError("history duration must be positive")
        self.model.history_seconds = float(seconds)

    def _attach_history(self) -> None:
        self.model.appended.connect(self._history_appended)
        self.model.raw_appended.connect(self._history_raw_appended)
        self.model.std_cleared.connect(self._history_std_cleared)
        self.model.cleared.connect(self._history_cleared)
        self.model.sample_rate_changed.connect(self._history_sample_rate_changed)
        self._model_attached = True

    def release_history(self) -> None:
        """Detach this observer; other views retain the model and their own timers."""
        if not self._model_attached:
            return
        self._model_attached = False
        for signal, slot in (
            (self.model.appended, self._history_appended),
            (self.model.raw_appended, self._history_raw_appended),
            (self.model.std_cleared, self._history_std_cleared),
            (self.model.cleared, self._history_cleared),
            (self.model.sample_rate_changed, self._history_sample_rate_changed),
        ):
            signal.disconnect(slot)
        self.stop()
        self._renderer.clear()

    @property
    def display_mode(self) -> str:
        return self._display_mode

    @property
    def visible_layers(self) -> tuple[str, ...]:
        return self._visible_layers

    @property
    def is_preprocessing_disabled(self) -> bool:
        if self._preprocessing_enabled is False:
            return True
        return self.model.last_std_has_filtered is False

    @property
    def stream_status_badge_text(self) -> str:
        return self._stream_status_badge

    @property
    def sample_count(self) -> int:
        return self.model.total_sample_count

    @property
    def focused_channel(self) -> int | None:
        return self._focused_channel

    @property
    def view_seconds(self) -> float | None:
        return self._view_seconds

    @property
    def visible_channels(self) -> tuple[int, ...] | None:
        return self._visible_channels

    @property
    def compare_layout(self) -> str:
        return self._compare_layout

    @property
    def per_channel_scale(self) -> bool:
        return self._per_channel_scale

    @property
    def is_scrubbing(self) -> bool:
        return self._scrub_active

    @property
    def is_freeze_locked(self) -> bool:
        return self._freeze_locked

    @property
    def is_frozen(self) -> bool:
        return self._scrub_active or self._freeze_locked

    @property
    def pan_offset_samples(self) -> int:
        return self._clamped_pan_offset()

    def _is_filtered_normalized(self) -> bool:
        return bool(
            (self._signal_normalized or self.model.output_unit == "dimensionless")
            and not self.is_preprocessing_disabled
        )

    def _is_secondary_layer(self, layer: str) -> bool:
        return self.is_mixed_units and layer == "filtered"

    @property
    def is_mixed_units(self) -> bool:
        if not self._is_filtered_normalized():
            return False
        eff = self._effective_layers()
        return "filtered" in eff and any(
            layer in ("raw_arrival", "unfiltered_grid") for layer in eff
        )

    @property
    def primary_unit(self) -> str:
        eff = self._effective_layers()
        if eff == ("filtered",) and self._is_filtered_normalized():
            return "无量纲"
        return "µV"

    @property
    def secondary_unit(self) -> str | None:
        return "无量纲" if self.is_mixed_units else None

    @property
    def current_unit(self) -> str:
        if self.is_mixed_units:
            return "µV / 无量纲"
        return self.primary_unit

    def _sync_scale_combo_unit(self, *, preserve_scale: bool = True) -> None:
        target_unit = self.primary_unit
        if target_unit == self._scale_combo_unit:
            return
        if preserve_scale and self._scale_combo_unit:
            self._saved_fixed_scale_by_unit[self._scale_combo_unit] = self._fixed_scale
            restored = self._saved_fixed_scale_by_unit.get(target_unit)
            self._fixed_scale = restored
            self.auto_scale_button.setEnabled(self._fixed_scale is not None)
            if self._fixed_scale is not None and self._per_channel_scale:
                self._per_channel_scale = False
                self.per_channel_scale_changed.emit(False)
        items = _NORM_SCALE_ITEMS if target_unit == "无量纲" else _UV_SCALE_ITEMS
        with QSignalBlocker(self.scale_combo):
            self.scale_combo.clear()
            for label, value in items:
                self.scale_combo.addItem(label, userData=value)
            if self._fixed_scale is None:
                self.scale_combo.setCurrentIndex(0)
            else:
                idx = self.scale_combo.findData(self._fixed_scale)
                self.scale_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._scale_combo_unit = target_unit
        self._update_combo_min_widths()
        self._refresh_per_channel_scale_button()

    def _refresh_per_channel_scale_button(self) -> None:
        channels = self._channels_to_draw()
        multi_stacked = len(channels) > 1 and self._compare_layout == "stacked"
        self.per_channel_scale_button.setEnabled(multi_stacked)
        effective_checked = bool(
            self._per_channel_scale and multi_stacked and self._fixed_scale is None
        )
        with QSignalBlocker(self.per_channel_scale_button):
            self.per_channel_scale_button.setChecked(effective_checked)
        if not multi_stacked:
            tip = "仅 16 通道总览或多道分行对比可用（单通道或同轴叠加不适用）"
        elif self._fixed_scale is not None:
            tip = "当前为固定幅度（同刻度）；点击恢复自动幅度并启用各道独立刻度"
        elif effective_checked:
            tip = "已启用各道独立刻度（各通道按自身有效波幅自适应居中）；点击切回同刻度"
        else:
            tip = "当前为同刻度（便于跨通道比较强弱）；点击切为各道独立，防止单道大偏置压平其余通道"
        self.per_channel_scale_button.setToolTip(tip)

    def _refresh_freeze_button(self) -> None:
        has_data = self.sample_count > 0 or self._freeze_locked
        self.freeze_button.setEnabled(has_data)
        with QSignalBlocker(self.freeze_button):
            self.freeze_button.setChecked(self._freeze_locked)
        if self._freeze_locked:
            self.freeze_button.setText("恢复实时")
            self.freeze_button.setToolTip(
                "已锁定冻结当前波形（后台采集持续不中断）；"
                "点击或按 Space / Esc 立即恢复最新实时画面"
            )
        else:
            self.freeze_button.setText("冻结")
            self.freeze_button.setToolTip(
                "锁定冻结当前波形视窗（松开鼠标后仍保持冻结，可自由切三层、调幅、拖动与滚轮缩放；"
                "快捷键 Space，后台采集不受影响）"
            )

    def _on_freeze_button_toggled(self, checked: bool) -> None:
        self.set_freeze_locked(checked)

    def set_freeze_locked(self, locked: bool, *, emit_signal: bool = True) -> bool:
        """Lock or release persistent viewport freeze without affecting background acquisition."""
        target = bool(locked)
        if target:
            if self.sample_count <= 0:
                self._refresh_freeze_button()
                return False
            was_locked = self._freeze_locked
            self._freeze_locked = True
            if not self._scrub_active:
                self.begin_scrub(cursor_frac=self._hover_cursor_frac)
            else:
                self._refresh_meta_labels()
                self._request_repaint()
            self._refresh_freeze_button()
            if emit_signal and not was_locked:
                self.freeze_locked_changed.emit(True)
            return True

        was_locked = self._freeze_locked
        self._freeze_locked = False
        self.end_scrub(emit_signal=emit_signal)
        self._refresh_freeze_button()
        if emit_signal and was_locked:
            self.freeze_locked_changed.emit(False)
        return False

    def toggle_freeze_locked(self) -> bool:
        """Toggle persistent freeze mode (bound to toolbar button and Space key)."""
        return self.set_freeze_locked(not self._freeze_locked)

    def _layer_color(self, layer: str) -> QColor:
        palette = _LAYER_COLORS_DARK if self._theme == "dark" else _LAYER_COLORS_LIGHT
        return QColor(palette[layer])

    def _refresh_layer_check_styles(self) -> None:
        palette = _LAYER_COLORS_DARK if self._theme == "dark" else _LAYER_COLORS_LIGHT
        for layer, cb in self._layer_checks.items():
            color = palette[layer]
            cb.setStyleSheet(
                f"QCheckBox {{ color: {color}; font-weight: 600; }}"
                f"QCheckBox::indicator:checked {{ background-color: {color}; "
                f"border: 1px solid {color}; }}"
            )

    def _effective_layers(self) -> tuple[str, ...]:
        layers = self._visible_layers
        if (
            self._legacy_raw_mode
            and layers == ("raw_arrival",)
            and self.model._has_dedicated_std
            and not self.model._has_dedicated_raw
        ):
            # Legacy callers using set_display_mode("raw") with EmgStandardizedBatch only.
            return ("unfiltered_grid",)
        if (
            not self.model._has_dedicated_raw
            and "raw_arrival" in layers
            and "filtered" in layers
        ):
            # Legacy single-stream callers push only EmgBatch into the primary ring;
            # do not duplicate model.raw as raw_arrival when filtered is also checked.
            return tuple(layer for layer in layers if layer != "raw_arrival")
        return layers

    def is_layer_visible(self, layer: str) -> bool:
        if layer not in WAVEFORM_LAYERS:
            raise ValueError(f"Unknown waveform layer {layer!r}; expected one of {WAVEFORM_LAYERS}")
        return layer in self._visible_layers

    def set_layer_visible(self, layer: str, enabled: bool) -> None:
        if layer not in WAVEFORM_LAYERS:
            raise ValueError(f"Unknown waveform layer {layer!r}; expected one of {WAVEFORM_LAYERS}")
        current = set(self._visible_layers)
        if enabled:
            current.add(layer)
        else:
            current.discard(layer)
        self.set_visible_layers([item for item in WAVEFORM_LAYERS if item in current])

    def set_visible_layers(self, layers: Sequence[str]) -> None:
        ordered = tuple(layer for layer in WAVEFORM_LAYERS if layer in set(layers))
        invalid = [layer for layer in layers if layer not in WAVEFORM_LAYERS]
        if invalid:
            raise ValueError(
                f"Unknown waveform layer(s) {invalid!r}; expected subset of {WAVEFORM_LAYERS}"
            )
        if ordered == self._visible_layers:
            return
        self._legacy_raw_mode = False
        self._visible_layers = ordered
        self._display_mode = "filtered" if "filtered" in ordered else "raw"
        for layer, cb in self._layer_checks.items():
            should_check = layer in ordered
            if cb.isChecked() != should_check:
                with QSignalBlocker(cb):
                    cb.setChecked(should_check)
        combo_idx = self.mode_combo.findData(self._display_mode)
        if combo_idx >= 0 and self.mode_combo.currentIndex() != combo_idx:
            with QSignalBlocker(self.mode_combo):
                self.mode_combo.setCurrentIndex(combo_idx)
        self._last_y_bounds.clear()
        self._last_secondary_y_bounds.clear()
        self._sync_scale_combo_unit()
        if self.sample_count > 0:
            self.display_y_bounds()
        self._refresh_processing_label()
        self._refresh_meta_labels()
        self._request_repaint()
        self.layers_changed.emit(self._visible_layers)

    def _on_layer_check_toggled(self, layer: str, checked: bool) -> None:
        self.set_layer_visible(layer, checked)

    def set_refresh_hz(self, refresh_hz: int) -> None:
        hz = int(refresh_hz)
        if not 1 <= hz <= 240:
            raise ValueError("refresh_hz must be between 1 and 240")
        if hz == self.refresh_hz:
            return
        self.refresh_hz = hz
        self._timer.setInterval(max(1, round(1000 / self.refresh_hz)))
        self.refresh_hz_changed.emit(self.refresh_hz)

    def set_preprocessing_enabled(self, enabled: bool | None) -> None:
        new_val = None if enabled is None else bool(enabled)
        if new_val == self._preprocessing_enabled:
            return
        self._preprocessing_enabled = new_val
        self._last_y_bounds.clear()
        self._last_secondary_y_bounds.clear()
        self._sync_scale_combo_unit()
        self._refresh_processing_label()
        self._refresh_meta_labels()
        self._request_repaint()
        if new_val is not None:
            self.preprocessing_enabled_changed.emit(new_val)

    def set_catching_up(self, active: bool, *, now_ns: int | None = None) -> None:
        self._manual_catching_up = bool(active)
        if not active:
            self._catchup_until_ns = 0
        self.refresh_stream_status(now_ns=now_ns)

    def note_shm_snapshot(
        self, snapshot: EmgWaveformDualSnapshot, *, now_ns: int | None = None,
    ) -> None:
        now = host_monotonic_ns() if now_ns is None else int(now_ns)
        if snapshot.has_data:
            self._last_data_arrival_ns = now
            self._stall_ms = 0
        if snapshot.has_catchup_pressure:
            self._catchup_until_ns = max(self._catchup_until_ns, now + _CATCHUP_HOLD_NS)
        self.refresh_stream_status(now_ns=now)

    def refresh_stream_status(self, *, now_ns: int | None = None) -> str:
        now = host_monotonic_ns() if now_ns is None else int(now_ns)
        active_stream = self._acquisition_active or self._preview_active
        stall_ms = 0
        if active_stream and self._last_data_arrival_ns is not None:
            elapsed_ms = (now - self._last_data_arrival_ns) / 1_000_000.0
            if elapsed_ms >= self._stall_threshold_ms:
                stall_ms = int(round(elapsed_ms))
        catching = self._manual_catching_up or (now < self._catchup_until_ns)
        if stall_ms > 0 and catching:
            badge = f"已停更 {stall_ms} ms · 追赶中"
        elif stall_ms > 0:
            badge = f"已停更 {stall_ms} ms"
        elif catching:
            badge = "追赶中"
        else:
            badge = ""
        changed = (badge != self._stream_status_badge) or (stall_ms != self._stall_ms)
        self._stall_ms = stall_ms
        self._stream_status_badge = badge
        if changed:
            self._meta_dirty = True
            self._request_repaint()
        return badge

    def set_signal_normalized(self, normalized: bool) -> None:
        normalized = bool(normalized)
        if normalized != self._signal_normalized:
            self._signal_normalized = normalized
            self._last_y_bounds.clear()
            self._last_secondary_y_bounds.clear()
            self._sync_scale_combo_unit()
            self._request_repaint()
            self._refresh_meta_labels()
            self._refresh_processing_label()
            self.processing_changed.emit(self._rectify_mode, self._signal_normalized)

    def set_rectify_mode(self, mode: str) -> None:
        if mode == self._rectify_mode:
            return
        self._rectify_mode = mode
        self._last_y_bounds.clear()
        self._last_secondary_y_bounds.clear()
        self._refresh_processing_label()
        self._refresh_meta_labels()
        self._request_repaint()
        self.processing_changed.emit(self._rectify_mode, self._signal_normalized)

    def _refresh_processing_label(self) -> None:
        name = {"none": "最终滤波输出", "full_wave": "全波整流输出", "rms": "RMS 输出"}[
            self._rectify_mode
        ]
        self.mode_combo.setItemText(self.mode_combo.findData("filtered"), name)
        self._update_layer_check_texts()
        parts: list[str] = []
        if "raw_arrival" in self._visible_layers:
            parts.append(self.raw_layer_check.toolTip())
        if "unfiltered_grid" in self._visible_layers:
            parts.append("未滤波网格（µV）")
        filt_tip = (
            "预处理已停用（未生成滤波输出）"
            if self.is_preprocessing_disabled
            else (
                {
                    "none": "最终滤波输出：保留正负值",
                    "full_wave": "全波整流：取绝对值，负半波翻至零线上方",
                    "rms": "RMS：显示窗口均方根，为非负幅值",
                }[self._rectify_mode]
                + (
                    "（无量纲归一化）"
                    if (self._signal_normalized or self.model.output_unit == "dimensionless")
                    else "（µV）"
                )
            )
        )
        self.filtered_layer_check.setToolTip(filt_tip)
        if "filtered" in self._visible_layers:
            parts.append(filt_tip)
        if self.is_mixed_units:
            text = "双纵轴独立刻度：左轴 原始信号（µV） · 右轴 滤波输出（无量纲），各按独立量程显示"
        elif not parts:
            text = NO_LAYERS
        else:
            text = " · ".join(parts)
        self._last_reported_preproc_disabled = self.is_preprocessing_disabled
        self.processing_label.setText(text)
        self.processing_label.setVisible(self._should_show_processing_notice())
        self.mode_combo.setToolTip(text)

    @Slot(bool)
    def set_acquisition_active(self, active: bool) -> None:
        active = bool(active)
        if active != self._acquisition_active:
            if active:
                self.reset_display_age()
            self._acquisition_active = active
            self.acquisition_active_changed.emit(active)
            self._refresh_meta_labels()
            self._request_repaint()

    def set_empty_message(self, message: str) -> None:
        if self.empty_message != message:
            self.empty_message = message
            self.empty_message_changed.emit(message)
            self._refresh_meta_labels()
            self._request_repaint()

    @Slot(bool)
    def set_preview_active(self, active: bool) -> None:
        active = bool(active)
        if active != self._preview_active:
            self._preview_active = active
            self.preview_active_changed.emit(active)
            self._refresh_meta_labels()
            self._request_repaint()

    def reset_display_age(self) -> None:
        self._display_age = LatencyDistribution()
        self._latest_sample_host_ns: int | None = None

    def display_age_snapshot(self) -> dict[str, int | float | None]:
        return self._display_age.snapshot()

    def _drawn_sample_host_ns(self) -> int | None:
        # Only the raw ring carries actual callback stamps. A grid-only frame can
        # use that stamp only when it ends on the same sample (no FIR lag).
        layers = self._effective_layers()
        if not self._render_enabled or self._scrub_active or not layers:
            return None
        if "raw_arrival" not in layers:
            if layers == ("filtered",) and self.is_preprocessing_disabled:
                return None
            if self.model._has_dedicated_std and (
                self.model._last_time_s != self.model._raw_last_time_s
            ):
                return None
        return self._latest_sample_host_ns

    def start(self) -> None:
        """Resume demand-driven rendering, independently of history production."""
        self._render_enabled = True
        self._request_repaint()

    def stop(self) -> None:
        """Stop both view timers without affecting the shared model or acquisition."""
        self._render_enabled = False
        self._timer.stop()
        self._meta_timer.stop()

    def _request_repaint(self, region: QRegion | None = None) -> None:
        # A full invalidation supersedes queued cursor damage.
        if not self._dirty or region is None:
            self._dirty_region = region
        elif self._dirty_region is not None:
            self._dirty_region |= region
        self._dirty = True
        if self._render_enabled and self.isVisible():
            if not self._timer.isActive():
                self._timer.start()
            if self._meta_dirty and not self._meta_timer.isActive():
                self._meta_timer.start()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._update_combo_min_widths()
        self._update_responsive_toolbar()
        self._request_repaint()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self._meta_timer.stop()
        super().hideEvent(event)

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._update_combo_min_widths()

    @Slot()
    def _refresh_meta_if_needed(self) -> None:
        if self._meta_dirty and self.isVisible() and self._render_enabled:
            self._refresh_meta_labels()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_responsive_toolbar()
        self._refresh_hint_visibility()

    def _refresh_hint_visibility(self) -> None:
        self.hint_label.setVisible(False)

    def _view_steps(self) -> tuple[float, ...]:
        steps = [self.history_seconds]
        steps.extend(s for s in _VIEW_WINDOW_STEPS if s < self.history_seconds - 1e-6)
        return tuple(steps)

    def zoom_time_in(self) -> float:
        """Zoom into a shorter recent time window."""
        self._scrub_window_samples = None
        steps = self._view_steps()
        current = self._view_seconds if self._view_seconds is not None else self.history_seconds
        if self._view_seconds is None and self._count > 0:
            buffered_s = self._count / max(1, self.sample_rate_hz)
            current = min(current, buffered_s)
        smaller = [s for s in steps if s < current * 0.99]
        target = smaller[0] if smaller else steps[-1]
        self.set_view_seconds(target)
        return target

    def zoom_time_out(self) -> float | None:
        """Expand the displayed time window back toward full history."""
        self._scrub_window_samples = None
        if self._view_seconds is None:
            return None
        steps = self._view_steps()
        current = self._view_seconds
        larger = [s for s in steps if s > current * 1.01]
        buffered_s = self._count / max(1, self.sample_rate_hz) if self._count > 0 else None
        if not larger or larger[-1] >= self.history_seconds - 1e-6:
            self.set_view_seconds(None)
            return None
        target = larger[-1]
        if buffered_s is not None and target >= buffered_s - 1e-6:
            self.set_view_seconds(None)
            return None
        self.set_view_seconds(target)
        return target

    def zoom_time_at_cursor(self, zoom_in: bool, cursor_frac: float = 1.0) -> float | None:
        """Zoom horizontally, keeping the hovered moment anchored during left-button scrub."""
        if not self._scrub_active or self._count <= 0:
            return self.zoom_time_in() if zoom_in else self.zoom_time_out()
        old_vis = max(1, int(self._visible_indices().size))
        old_off = self._clamped_pan_offset()
        frac = min(1.0, max(0.0, float(cursor_frac)))
        anchor_from_end = old_off + (1.0 - frac) * old_vis
        result = self.zoom_time_in() if zoom_in else self.zoom_time_out()
        new_vis = self._visible_count()
        new_off = round(anchor_from_end - (1.0 - frac) * new_vis)
        self.set_pan_offset(new_off)
        return result

    def _max_pan_offset(self, visible_count: int | None = None) -> int:
        total = self.sample_count
        vis = self._visible_count() if visible_count is None else visible_count
        if self._scrub_active and self._view_seconds is None and total > 1:
            min_keep = min(total, max(16, total // 4))
            return max(0, total - min_keep)
        return max(0, total - vis)

    def _clamped_pan_offset(self, visible_count: int | None = None) -> int:
        return min(max(0, self._pan_offset_samples), self._max_pan_offset(visible_count))

    def begin_scrub(self, cursor_frac: float | None = None) -> None:
        """Freeze the inspected moment while the left mouse button is held down."""
        if self.sample_count <= 0:
            return
        if self._view_seconds is None and self.sample_count < self.capacity:
            self._scrub_window_samples = self._visible_count()
        if cursor_frac is not None:
            self._scrub_cursor_frac = min(1.0, max(0.0, float(cursor_frac)))
        was_active = self._scrub_active
        self._scrub_active = True
        self._refresh_meta_labels()
        self._request_repaint()
        if not was_active:
            self.scrub_state_changed.emit(True)

    def set_scrub_cursor_frac(self, cursor_frac: float | None) -> None:
        new_val = None if cursor_frac is None else min(1.0, max(0.0, float(cursor_frac)))
        if new_val != self._scrub_cursor_frac:
            previous = self._scrub_cursor_frac
            self._scrub_cursor_frac = new_val
            canvas = self.canvas
            if (self.is_scrubbing and self._render_enabled and self.isVisible()
                    and (not self._dirty or self._dirty_region is not None)
                    and self._renderer.has_cached_view(
                        canvas.width(), canvas.height(), canvas.devicePixelRatioF(),
                    )):
                self._request_repaint(canvas.scrub_cursor_damage(previous, new_val))
            else:
                self._request_repaint()

    def set_hover_cursor(
        self,
        cursor_frac: float | None,
        channel: int | None = None,
    ) -> None:
        """Track hover inspection crosshair & channel in the interaction layer only."""
        new_frac = None if cursor_frac is None else min(1.0, max(0.0, float(cursor_frac)))
        new_ch = None if new_frac is None else channel
        if new_frac == self._hover_cursor_frac and new_ch == self._hover_cursor_channel:
            return
        prev_frac = self._active_cursor_frac()
        had_readout = self._last_readout_rect is not None
        self._hover_cursor_frac = new_frac
        self._hover_cursor_channel = new_ch
        if not (self._cursor_readout_eligible() or had_readout):
            return
        curr_frac = self._active_cursor_frac()
        canvas = self.canvas
        if (
            self._render_enabled
            and self.isVisible()
            and (not self._dirty or self._dirty_region is not None)
            and self._renderer.has_cached_view(
                canvas.width(), canvas.height(), canvas.devicePixelRatioF(),
            )
        ):
            self._request_repaint(canvas.scrub_cursor_damage(prev_frac, curr_frac))
        else:
            self._request_repaint()

    def _active_cursor_frac(self) -> float | None:
        if self._scrub_active and self._scrub_cursor_frac is not None:
            return self._scrub_cursor_frac
        return self._hover_cursor_frac

    def _active_cursor_channel(self) -> int | None:
        channels = self._channels_to_draw()
        if not channels:
            return None
        if len(channels) == 1:
            return channels[0]
        if self._compare_layout == "overlay":
            return None
        if self._hover_cursor_channel in channels:
            return self._hover_cursor_channel
        if self._hovered_channel in channels:
            return self._hovered_channel
        return None

    def _cursor_readout_eligible(self) -> bool:
        if self.sample_count <= 0 or not self._effective_layers():
            return False
        channels = self._channels_to_draw()
        if not channels:
            return False
        if len(channels) == 1:
            return True
        if len(channels) <= 4:
            if self._compare_layout == "overlay":
                return True
            return self._active_cursor_channel() is not None
        if self._freeze_locked or self._scrub_active:
            return self._active_cursor_channel() is not None
        return False

    def inspect_cursor_readout(
        self,
        cursor_frac: float,
        *,
        channel: int | None = None,
    ) -> dict[str, object] | None:
        """Query anti-gap per-layer values and quality states at `cursor_frac` in `[0, 1]`."""
        eff_layers = self._effective_layers()
        if not eff_layers or self.sample_count <= 0:
            return None
        vis_bounds = self.visible_time_bounds()
        full_bounds = self.model.time_bounds(eff_layers)
        if vis_bounds is None or full_bounds is None:
            return None
        t0, t1 = vis_bounds
        span_s = max(1e-6, t1 - t0)
        frac = min(1.0, max(0.0, float(cursor_frac)))
        t_query = t0 + frac * span_s
        t_latest = full_bounds[1]
        rel_s = t_query - t_latest
        if abs(rel_s) < 1e-6:
            rel_s = 0.0
        elif rel_s > 0.0:
            rel_s = 0.0
        if span_s < 1.0 - 1e-6 and abs(rel_s) < 1.0:
            rel_ms = rel_s * 1000.0
            rel_text = "0.0 ms" if abs(rel_ms) < 0.05 else f"{rel_ms:.1f} ms"
        else:
            rel_text = "0.000 s" if abs(rel_s) < 5e-4 else f"{rel_s:.3f} s"

        filtered_unit = "无量纲" if self._is_filtered_normalized() else "µV"
        short_names = {
            "raw_arrival": "原始",
            "unfiltered_grid": "网格",
            "filtered": "滤波",
        }

        target_ch = channel if channel is not None else self._active_cursor_channel()
        if target_ch is not None:
            ch = int(target_ch)
            layer_results: dict[str, dict[str, object]] = {}
            fragments: list[str] = []
            for layer in eff_layers:
                short = short_names[layer]
                if layer == "filtered" and self.is_preprocessing_disabled:
                    item: dict[str, object] = {
                        "state": "disabled",
                        "value": None,
                        "unit": filtered_unit,
                        "sample_time_s": None,
                        "status_label": "预处理已停用",
                        "text": f"{short} 预处理已停用",
                    }
                else:
                    sample = self.model.sample_layer_at_time(
                        layer, t_query, ch, filtered_unit=filtered_unit,
                    )
                    if sample.state == "gap":
                        frag = f"{short} 缺口（无数据）"
                    elif sample.state == "warmup":
                        frag = f"{short} 预热"
                    elif sample.state == "interpolated" and sample.value is not None:
                        frag = f"{short} {_format_cursor_value(sample.value, sample.unit)}（插值）"
                    elif sample.value is not None:
                        frag = f"{short} {_format_cursor_value(sample.value, sample.unit)}"
                    else:
                        frag = f"{short} 缺口（无数据）"
                    item = {
                        "state": sample.state,
                        "value": sample.value,
                        "unit": sample.unit,
                        "sample_time_s": sample.sample_time_s,
                        "status_label": sample.status_label,
                        "text": frag,
                    }
                layer_results[layer] = item
                fragments.append(str(item["text"]))

            all_gap = bool(layer_results) and all(
                item["state"] == "gap" for item in layer_results.values()
            )
            ch_label = f"CH{ch + 1:02d}"
            display_text = (
                f"{ch_label} {rel_text} · 缺口（无数据）"
                if all_gap
                else f"{ch_label} {rel_text} · {' · '.join(fragments)}"
            )
            return {
                "cursor_frac": frac,
                "t_query_s": t_query,
                "rel_time_s": rel_s,
                "rel_time_text": rel_text,
                "channel": ch,
                "channel_label": ch_label,
                "all_gap": all_gap,
                "layers": layer_results,
                "display_text": display_text,
            }

        # Overlay multi-channel (2..4 channels) readout across visible channels on primary layer.
        channels = self._channels_to_draw()
        if self._compare_layout == "overlay" and 1 < len(channels) <= 4:
            primary_layer = (
                "filtered"
                if ("filtered" in eff_layers and not self.is_preprocessing_disabled)
                else eff_layers[0]
            )
            ch_results: dict[int, dict[str, object]] = {}
            fragments = []
            for ch in channels:
                sample = self.model.sample_layer_at_time(
                    primary_layer, t_query, ch, filtered_unit=filtered_unit,
                )
                ch_label = f"CH{ch + 1:02d}"
                if sample.state == "gap":
                    frag = f"{ch_label} 缺口"
                elif sample.state == "warmup":
                    frag = f"{ch_label} 预热"
                elif sample.state == "interpolated" and sample.value is not None:
                    frag = f"{ch_label} {_format_cursor_value(sample.value, sample.unit)}(插值)"
                elif sample.value is not None:
                    frag = f"{ch_label} {_format_cursor_value(sample.value, sample.unit)}"
                else:
                    frag = f"{ch_label} 缺口"
                ch_results[ch] = {
                    "state": sample.state,
                    "value": sample.value,
                    "unit": sample.unit,
                    "sample_time_s": sample.sample_time_s,
                    "status_label": sample.status_label,
                    "text": frag,
                }
                fragments.append(frag)
            all_gap = bool(ch_results) and all(
                item["state"] == "gap" for item in ch_results.values()
            )
            display_text = (
                f"{rel_text} · 缺口（无数据）"
                if all_gap
                else f"{rel_text} · {' · '.join(fragments)}"
            )
            return {
                "cursor_frac": frac,
                "t_query_s": t_query,
                "rel_time_s": rel_s,
                "rel_time_text": rel_text,
                "channel": None,
                "channel_label": f"同轴{len(channels)}",
                "layer": primary_layer,
                "all_gap": all_gap,
                "channels": ch_results,
                "display_text": display_text,
            }
        return None

    def _cursor_readout_rect(
        self,
        plot_x0: float,
        plot_y0: float,
        plot_w: float,
        plot_h: float,
        text: str,
    ) -> QRectF | None:
        if not text or plot_h < 56.0 or plot_w < 140.0:
            return None
        fm = QFontMetrics(self._renderer.text_font(9))
        pill_w = min(plot_w - 16.0, float(fm.horizontalAdvance(text) + 18))
        return QRectF(plot_x0 + 8.0, plot_y0 + plot_h - 24.0, pill_w, 20.0)

    def _draw_cursor_readout(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_y0: float,
        plot_w: float,
        plot_h: float,
        *,
        accent_color: QColor,
        border_color: QColor,
        surface: QColor,
        text_color: QColor,
        warning_color: QColor,
        warning_bg: QColor,
        draw_hover_line: bool,
    ) -> QRectF | None:
        if not self._cursor_readout_eligible():
            self._last_readout_rect = None
            return None
        frac = self._active_cursor_frac()
        if frac is None:
            self._last_readout_rect = None
            return None
        if draw_hover_line:
            cx = plot_x0 + frac * plot_w
            guide = QColor(accent_color)
            guide.setAlpha(130)
            painter.setPen(_pen(guide, 1.0, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(cx, plot_y0 + 3), QPointF(cx, plot_y0 + plot_h - 3))
        info = self.inspect_cursor_readout(frac)
        if info is None:
            self._last_readout_rect = None
            return None
        text = str(info["display_text"])
        rect = self._cursor_readout_rect(plot_x0, plot_y0, plot_w, plot_h, text)
        if rect is None:
            self._last_readout_rect = None
            return None
        all_gap = bool(info["all_gap"])
        bg = QColor(warning_bg if all_gap else surface)
        bg.setAlpha(240)
        border = (
            warning_color
            if all_gap
            else (accent_color if self._freeze_locked else border_color)
        )
        fg = warning_color if all_gap else text_color
        painter.save()
        painter.setFont(self._renderer.text_font(9))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(_pen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, 5, 5)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(fg)
        painter.setClipRect(rect.adjusted(4.0, 0.0, -4.0, 0.0), Qt.ClipOperation.IntersectClip)
        painter.drawText(
            rect.adjusted(6.0, 0.0, -6.0, 0.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )
        painter.restore()
        self._last_readout_rect = QRectF(rect)
        return rect

    def set_pan_offset(self, offset_samples: int) -> int:
        """Shift the displayed history window backward by `offset_samples` from latest."""
        clamped = min(max(0, int(offset_samples)), self._max_pan_offset())
        if clamped != self._pan_offset_samples:
            self._pan_offset_samples = clamped
            self._refresh_meta_labels()
            self._request_repaint()
        return self._pan_offset_samples

    def end_scrub(self, *, emit_signal: bool = True) -> None:
        """Release scrub/locked freeze and immediately snap back to live trailing data."""
        was_active = self._scrub_active
        was_locked = self._freeze_locked
        changed = (
            was_active
            or was_locked
            or self._pan_offset_samples != 0
            or self._scrub_window_samples is not None
        )
        self._scrub_active = False
        self._freeze_locked = False
        self._pan_offset_samples = 0
        self._scrub_window_samples = None
        self._scrub_cursor_frac = None
        self._refresh_freeze_button()
        if changed:
            self._refresh_meta_labels()
            self._request_repaint()
        if emit_signal and was_active:
            self.scrub_state_changed.emit(False)
        if emit_signal and was_locked:
            self.freeze_locked_changed.emit(False)

    def _scale_steps(self) -> tuple[float, ...]:
        return _NORM_SCALE_STEPS if self.primary_unit == "无量纲" else _UV_SCALE_STEPS

    def _effective_scale(self) -> float:
        if self._fixed_scale is not None:
            return self._fixed_scale
        if self._last_scale_value > 0:
            return self._last_scale_value
        return 1.0 if self.primary_unit == "无量纲" else 250.0

    def zoom_scale_in(self) -> float:
        """Halve/tighten amplitude range (magnify signal peaks)."""
        current = self._effective_scale()
        steps = self._scale_steps()
        smaller = [s for s in steps if s < current * 0.99]
        target = smaller[-1] if smaller else steps[0]
        self.set_fixed_scale(target)
        return target

    def zoom_scale_out(self) -> float:
        """Expand amplitude range (shrink tall peaks to fit)."""
        current = self._effective_scale()
        steps = self._scale_steps()
        larger = [s for s in steps if s > current * 1.01]
        target = larger[0] if larger else steps[-1]
        self.set_fixed_scale(target)
        return target

    def step_focused_channel(self, delta: int) -> None:
        """Cycle through channels in single-channel magnified view."""
        if self._focused_channel is None:
            self.set_focused_channel(0 if delta >= 0 else self.channels - 1)
            return
        self.set_focused_channel((self._focused_channel + delta) % self.channels)

    def set_sample_rate(self, sample_rate_hz: int) -> None:
        self.model.set_sample_rate(sample_rate_hz)

    @Slot(int)
    def _history_sample_rate_changed(self, _sample_rate_hz: int) -> None:
        self._refresh_meta_labels()
        self._request_repaint()
        self.sample_rate_changed.emit(self.sample_rate_hz)

    def set_display_mode(self, mode: str) -> None:
        if mode not in {"raw", "filtered"}:
            raise ValueError("display mode must be 'raw' or 'filtered'")
        self._display_mode = mode
        self._legacy_raw_mode = mode == "raw"
        target_layers = ("raw_arrival",) if mode == "raw" else ("filtered",)
        self._visible_layers = target_layers
        for layer, cb in self._layer_checks.items():
            should_check = layer in target_layers
            if cb.isChecked() != should_check:
                with QSignalBlocker(cb):
                    cb.setChecked(should_check)
        index = self.mode_combo.findData(mode)
        if index >= 0 and self.mode_combo.currentIndex() != index:
            with QSignalBlocker(self.mode_combo):
                self.mode_combo.setCurrentIndex(index)
        self._last_y_bounds.clear()
        self._last_secondary_y_bounds.clear()
        self._sync_scale_combo_unit()
        if self.sample_count > 0:
            self.display_y_bounds()
        self._refresh_processing_label()
        self._refresh_meta_labels()
        self._request_repaint()
        self.layers_changed.emit(self._visible_layers)

    def set_view_seconds(self, seconds: float | None) -> None:
        if seconds is None or float(seconds) >= self.history_seconds - 1e-6:
            self._view_seconds = None
        else:
            self._view_seconds = max(0.01, float(seconds))
        target = self._view_seconds
        idx = -1
        for i in range(self.window_combo.count()):
            data = self.window_combo.itemData(i)
            if target is None and data is None:
                idx = i
                break
            if target is not None and data is not None and abs(float(data) - target) < 1e-4:
                idx = i
                break
        if idx >= 0 and self.window_combo.currentIndex() != idx:
            with QSignalBlocker(self.window_combo):
                self.window_combo.setCurrentIndex(idx)
        self._refresh_meta_labels()
        self._request_repaint()
        self.view_seconds_changed.emit(self._view_seconds)

    def set_fixed_scale(self, scale: float | None) -> None:
        self._fixed_scale = None if scale is None else max(1e-6, float(scale))
        self._saved_fixed_scale_by_unit[self.primary_unit] = self._fixed_scale
        per_ch_cleared = False
        if self._fixed_scale is not None and self._per_channel_scale:
            self._per_channel_scale = False
            per_ch_cleared = True
        self.auto_scale_button.setEnabled(self._fixed_scale is not None)
        with QSignalBlocker(self.scale_combo):
            if self._fixed_scale is None:
                self.scale_combo.setCurrentIndex(0)
            else:
                idx = self.scale_combo.findData(self._fixed_scale)
                if idx >= 0:
                    self.scale_combo.setCurrentIndex(idx)
        self._update_combo_min_widths()
        self._refresh_per_channel_scale_button()
        self._refresh_meta_labels()
        if per_ch_cleared:
            self.per_channel_scale_changed.emit(False)
        self._request_repaint()

    def set_focused_channel(self, channel: int | None) -> None:
        if channel is not None and not (0 <= channel < self.channels):
            raise ValueError(f"channel must be in 0..{self.channels - 1}")
        self._focused_channel = channel
        if channel is not None and self._visible_channels is not None:
            self._visible_channels = None
            self.visible_channels_changed.emit(None)
        idx = self.channel_combo.findData(channel)
        if idx >= 0 and self.channel_combo.currentIndex() != idx:
            with QSignalBlocker(self.channel_combo):
                self.channel_combo.setCurrentIndex(idx)
        focused = channel is not None
        self.prev_channel_button.setVisible(focused)
        self.next_channel_button.setVisible(focused)
        self.all_channels_button.setVisible(focused)
        self._refresh_per_channel_scale_button()
        self._refresh_hint_visibility()
        self._refresh_meta_labels()
        self.channel_focus_changed.emit(channel)
        self._request_repaint()

    def set_visible_channels(self, channels: Sequence[int] | None) -> None:
        """Display a custom channel subset (for comparison) or None for default view."""
        normalized: tuple[int, ...] | None
        if channels is None:
            normalized = None
        else:
            unique = sorted({int(ch) for ch in channels})
            for ch in unique:
                if not (0 <= ch < self.channels):
                    raise ValueError(f"channel must be in 0..{self.channels - 1}, got {ch}")
            normalized = tuple(unique) if unique else None
        self._visible_channels = normalized
        if normalized is not None and self._focused_channel is not None:
            self._focused_channel = None
            with QSignalBlocker(self.channel_combo):
                self.channel_combo.setCurrentIndex(0)
            self.prev_channel_button.setVisible(False)
            self.next_channel_button.setVisible(False)
            self.all_channels_button.setVisible(False)
            self.channel_focus_changed.emit(None)
        self._refresh_per_channel_scale_button()
        self._refresh_hint_visibility()
        self._refresh_meta_labels()
        self.visible_channels_changed.emit(self._visible_channels)
        self._request_repaint()

    def set_compare_layout(self, layout: str) -> None:
        """Switch multi-channel comparison layout between 'stacked' and 'overlay'."""
        if layout not in {"stacked", "overlay"}:
            raise ValueError("compare_layout must be 'stacked' or 'overlay'")
        if layout != self._compare_layout:
            self._compare_layout = layout
            self._refresh_per_channel_scale_button()
            self._refresh_meta_labels()
            self.compare_layout_changed.emit(layout)
            self._request_repaint()

    def set_per_channel_scale(self, enabled: bool) -> None:
        """Toggle independent per-lane vertical scaling in 16-ch overview & stacked compare."""
        enabled = bool(enabled)
        cleared_fixed = False
        if enabled and self._fixed_scale is not None:
            self._fixed_scale = None
            self._saved_fixed_scale_by_unit[self.primary_unit] = None
            self.auto_scale_button.setEnabled(False)
            with QSignalBlocker(self.scale_combo):
                self.scale_combo.setCurrentIndex(0)
            self._update_combo_min_widths()
            cleared_fixed = True
        if enabled != self._per_channel_scale or cleared_fixed:
            changed = enabled != self._per_channel_scale
            self._per_channel_scale = enabled
            self._refresh_per_channel_scale_button()
            self._refresh_meta_labels()
            if changed:
                self.per_channel_scale_changed.emit(enabled)
            self._request_repaint()

    def _channels_to_draw(self) -> list[int]:
        if self._focused_channel is not None:
            return [self._focused_channel]
        if self._visible_channels:
            return list(self._visible_channels)
        return list(range(self.channels))

    def sync_from(self, source: EmgWaveformMonitor) -> None:
        """Share source history, copying only the initial independent view settings."""
        if source is self:
            return
        if self.model is not source.model:
            self.release_history()
            self.model = source.model
            self._owns_model_writes = False
            self._attach_history()
            self.start()
        self._has_received_data = source._has_received_data
        self._last_data_arrival_ns = source._last_data_arrival_ns
        self._stall_ms = source._stall_ms
        self._catchup_until_ns = source._catchup_until_ns
        self._manual_catching_up = source._manual_catching_up
        self._stream_status_badge = source._stream_status_badge
        self.set_theme(source._theme)
        self.set_refresh_hz(source.refresh_hz)
        self.set_preprocessing_enabled(source._preprocessing_enabled)
        self.set_signal_normalized(source._signal_normalized)
        self.set_rectify_mode(source._rectify_mode)
        self.set_acquisition_active(source._acquisition_active)
        self.set_empty_message(source.empty_message)
        self.set_preview_active(source._preview_active)
        self.set_visible_layers(source._visible_layers)
        self.set_view_seconds(source._view_seconds)
        self.set_fixed_scale(source._fixed_scale)
        self.set_compare_layout(source._compare_layout)
        self.set_per_channel_scale(source._per_channel_scale)
        self.set_visible_channels(source._visible_channels)
        self.set_focused_channel(source._focused_channel)
        self._refresh_meta_labels()
        self._request_repaint()

    def _mode_changed(self, index: int) -> None:
        self.set_display_mode(str(self.mode_combo.itemData(index)))

    def _window_changed(self, index: int) -> None:
        self.set_view_seconds(self.window_combo.itemData(index))

    def _scale_changed(self, index: int) -> None:
        self.set_fixed_scale(self.scale_combo.itemData(index))

    def _channel_changed(self, index: int) -> None:
        self.set_focused_channel(self.channel_combo.itemData(index))

    def append_raw_batch(
        self, batch: EmgBatch, *, sample_rate_hz: int | None = None,
    ) -> None:
        """Write real arrived raw samples to shared model's independent raw_arrival ring."""
        if not self._owns_model_writes:
            raise RuntimeError("append to the source monitor, not a shared observer")
        self.model.append_raw_batch(batch, sample_rate_hz=sample_rate_hz)

    def append_std_batch(
        self, batch: EmgStandardizedBatch, *, warmup_samples: int = 0,
    ) -> None:
        """Write standardized grid & filtered rows to shared model's std ring."""
        if not self._owns_model_writes:
            raise RuntimeError("append to the source monitor, not a shared observer")
        self.model.append_std_batch(batch, warmup_samples=warmup_samples)

    def append_batch(
        self, batch: EmgBatch | EmgStandardizedBatch, *, warmup_samples: int = 0,
    ) -> None:
        """Write once; all attached views receive the model's invalidation signal."""
        if not self._owns_model_writes:
            raise RuntimeError("append to the source monitor, not a shared observer")
        self.model.append_batch(batch, warmup_samples=warmup_samples)

    @Slot(object)
    def _history_raw_appended(self, batch: EmgBatch) -> None:
        self._latest_sample_host_ns = int(batch.t_host_mono_ns[-1])
        self._has_received_data = True
        self._last_data_arrival_ns = host_monotonic_ns()
        self._stall_ms = 0
        if self._scrub_active and not self.model._has_dedicated_std:
            size = min(batch.sample_count, self.model.raw_arrival_capacity)
            self._pan_offset_samples = min(
                self._max_pan_offset(), self._pan_offset_samples + size
            )
        self._meta_dirty = True
        self._request_repaint()

    @Slot()
    def _history_std_cleared(self) -> None:
        self._last_scale_value = 0.0
        self._last_y_bounds.clear()
        self._last_bounds_symmetric = True
        self._last_secondary_scale_value = 0.0
        self._last_secondary_y_bounds.clear()
        self._last_secondary_bounds_symmetric = True
        self._channel_anomalies.clear()
        self._sync_scale_combo_unit()
        self._refresh_processing_label()
        self._meta_dirty = True
        self._request_repaint()

    @Slot(object, int)
    def _history_appended(
        self, batch: EmgBatch | EmgStandardizedBatch, warmup_samples: int,
    ) -> None:
        if isinstance(batch, EmgBatch):
            self._latest_sample_host_ns = int(batch.t_host_mono_ns[-1])
        self._has_received_data = True
        self._last_data_arrival_ns = host_monotonic_ns()
        self._stall_ms = 0
        size = min(batch.sample_count, self.capacity)
        if self._scrub_active:
            self._pan_offset_samples = min(
                self._max_pan_offset(), self._pan_offset_samples + size
            )
        disabled_now = self.is_preprocessing_disabled
        if disabled_now != self._last_reported_preproc_disabled:
            self._last_reported_preproc_disabled = disabled_now
            self._sync_scale_combo_unit()
            self._refresh_processing_label()
        elif self.primary_unit != self._scale_combo_unit:
            self._sync_scale_combo_unit()
            self._refresh_processing_label()
        self._meta_dirty = True
        self._request_repaint()
        self.batch_appended.emit(batch, int(warmup_samples))

    def clear(self) -> None:
        self.model.clear()

    @Slot()
    def _history_cleared(self) -> None:
        self._latest_sample_host_ns = None
        self._has_received_data = False
        self._last_data_arrival_ns = None
        self._stall_ms = 0
        self._catchup_until_ns = 0
        self._manual_catching_up = False
        self._stream_status_badge = ""
        self._last_scale_value = 0.0
        self._last_y_bounds.clear()
        self._last_bounds_symmetric = True
        self._last_secondary_scale_value = 0.0
        self._last_secondary_y_bounds.clear()
        self._last_secondary_bounds_symmetric = True
        self._channel_anomalies.clear()
        was_scrubbing = self._scrub_active
        was_locked = self._freeze_locked
        self._scrub_active = False
        self._freeze_locked = False
        self._pan_offset_samples = 0
        self._scrub_window_samples = None
        self._scrub_cursor_frac = None
        self._hover_cursor_frac = None
        self._hover_cursor_channel = None
        self._last_readout_rect = None
        self._refresh_freeze_button()
        self._sync_scale_combo_unit()
        self._refresh_processing_label()
        self._request_repaint()
        self._refresh_meta_labels()
        if was_scrubbing:
            self.scrub_state_changed.emit(False)
        if was_locked:
            self.freeze_locked_changed.emit(False)
        self.cleared.emit()

    def _refresh_meta_labels(self) -> None:
        # Never called from paint: explicit controls refresh immediately, batches at 12.5Hz.
        self._meta_dirty = False
        self._refresh_processing_label()
        self._refresh_freeze_button()
        total_samples = self.sample_count
        if total_samples:
            self.display_y_bounds()
        if not total_samples:
            base_msg = self.empty_message or "等待 EMG 数据"
            if not self._visible_layers:
                base_msg = NO_LAYERS
            if self._stream_status_badge:
                base_msg = f"{base_msg} · {self._stream_status_badge}"
            self.sample_label.setText(base_msg)
            self.scale_label.setText(f"单位 {self.current_unit}")
            return
        rate = self.sample_rate_hz if self._count > 0 else self.model.raw_sample_rate_hz
        visible = self._visible_count() if self._count > 0 else (
            min(
                self.model.raw_arrival_count,
                max(1, round(rate * self._view_seconds)),
            )
            if self._view_seconds is not None
            else self.model.raw_arrival_count
        )
        offset = self._clamped_pan_offset(visible)
        bounds = self.visible_time_bounds()
        duration_s = (
            max(0.001, bounds[1] - bounds[0])
            if bounds is not None
            else visible / max(1, rate)
        )
        dur_text = _format_duration_compact(duration_s)
        status_suffix = f" · {self._stream_status_badge}" if self._stream_status_badge else ""
        if self._scrub_active or offset > 0:
            right_s = offset / max(1, rate)
            left_s = right_s + duration_s
            self.sample_label.setText(
                f"冻结 -{left_s:.2f}~-{right_s:.2f} s ({visible:,}/{total_samples:,})"
            )
        else:
            state = (
                "采集中"
                if self._acquisition_active
                else ("实时预览" if self._preview_active else "末段")
            )
            if visible < total_samples:
                self.sample_label.setText(
                    f"{state} · {dur_text} ({visible:,}/{total_samples:,} 样本){status_suffix}"
                )
            else:
                self.sample_label.setText(
                    f"{state} · {dur_text} · {total_samples:,} 样本{status_suffix}"
                )
        channels = self._channels_to_draw()
        per_ch_active = (
            len(channels) > 1
            and self._compare_layout == "stacked"
            and self._per_channel_scale
            and self._fixed_scale is None
        )
        if self._focused_channel is not None:
            view_tag = f"CH{self._focused_channel + 1:02d} · "
        elif self._visible_channels:
            mode_txt = "同轴" if self._compare_layout == "overlay" else (
                "分行·独立刻度" if per_ch_active else "分行·同刻度"
            )
            view_tag = f"对比 {len(channels)} 道 ({mode_txt}) · "
        else:
            view_tag = f"{self.channels} 通道 · "
        p_unit = self.primary_unit
        if self.is_mixed_units:
            if self._fixed_scale is not None:
                p_txt = f"原始 固定 {_format_scale(self._fixed_scale, p_unit)}"
            elif per_ch_active:
                p_txt = f"原始 各道独立 ({p_unit})"
            elif (
                len(channels) == 1
                and channels[0] in self._last_y_bounds
                and not self._last_bounds_symmetric
            ):
                y_low, y_high = self._last_y_bounds[channels[0]]
                p_txt = (
                    f"原始 {_format_axis_value(y_low, p_unit)}~"
                    f"{_format_axis_value(y_high, p_unit)} {p_unit}"
                )
            elif self._last_scale_value > 0:
                p_txt = f"原始 {_format_scale(self._last_scale_value, p_unit)}"
            else:
                p_txt = f"原始 自动 ({p_unit})"
            s_unit = "无量纲"
            if (
                len(channels) == 1
                and channels[0] in self._last_secondary_y_bounds
                and not self._last_secondary_bounds_symmetric
            ):
                s_lo, s_hi = self._last_secondary_y_bounds[channels[0]]
                s_txt = (
                    f"滤波 {_format_axis_value(s_lo, s_unit)}~"
                    f"{_format_axis_value(s_hi, s_unit)} {s_unit}"
                )
            elif per_ch_active:
                s_txt = f"滤波 各道独立 ({s_unit})"
            elif self._last_secondary_scale_value > 0:
                s_txt = f"滤波 {_format_scale(self._last_secondary_scale_value, s_unit)}"
            else:
                s_txt = f"滤波 自动 ({s_unit})"
            self.scale_label.setText(f"{view_tag}{p_txt} · {s_txt}")
        elif self._fixed_scale is not None:
            self.scale_label.setText(
                f"{view_tag}固定 {_format_scale(self._fixed_scale, p_unit)}"
            )
        elif per_ch_active:
            if self._visible_channels:
                self.scale_label.setText(f"{view_tag}{p_unit}")
            else:
                self.scale_label.setText(f"{view_tag}各道独立 · {p_unit}")
        elif (
            len(channels) == 1
            and channels[0] in self._last_y_bounds
            and not self._last_bounds_symmetric
        ):
            y_low, y_high = self._last_y_bounds[channels[0]]
            lo_txt = _format_axis_value(y_low, p_unit)
            hi_txt = _format_axis_value(y_high, p_unit)
            self.scale_label.setText(f"{view_tag}自动 {lo_txt}~{hi_txt} {p_unit}")
        elif self._last_scale_value > 0:
            self.scale_label.setText(
                f"{view_tag}自动 {_format_scale(self._last_scale_value, p_unit)}"
            )
        else:
            self.scale_label.setText(f"{view_tag}自动 · {p_unit}")
        if self.header_title_label is not None:
            self.header_title_label.setToolTip(
                f"{self.scale_label.text()} · {self.sample_label.text()}"
            )

    def _ordered_indices(self) -> np.ndarray:
        return self.model.ordered_indices()

    def _visible_count(self) -> int:
        total = self.sample_count
        rate = self.sample_rate_hz if self._count > 0 else self.model.raw_sample_rate_hz
        if self._view_seconds is None:
            if self._scrub_active and self._scrub_window_samples is not None:
                return min(total, max(1, self._scrub_window_samples))
            return total
        return min(total, max(1, round(rate * self._view_seconds)))

    def _visible_indices(self) -> np.ndarray:
        ordered = self._ordered_indices()
        total = ordered.size
        if total == 0:
            return ordered
        keep = self._visible_count()
        offset = self._clamped_pan_offset(keep)
        end = max(0, total - offset)
        start = max(0, end - keep)
        return ordered[start:end]

    def _uses_right_y_axis(self, width: int, height: int) -> bool:
        if not self.is_mixed_units or width < 260:
            return False
        channels = self._channels_to_draw()
        if len(channels) == 1 or self._compare_layout == "overlay":
            return True
        if self._visible_channels is not None:
            plot_h = float(max(32, height - _TOP_PAD_PX - _BOTTOM_AXIS_PX))
            inner_h = max(24.0, plot_h - 6.0)
            return self._channel_row_height(inner_h, len(channels)) >= 56.0
        return False

    def _plot_geometry(self, width: int, height: int) -> tuple[float, float, float, float]:
        plot_x0 = float(min(_LEFT_GUTTER_PX, max(54, width // 5)))
        right_pad = (
            float(min(52, max(40, width // 11)))
            if self._uses_right_y_axis(width, height)
            else float(_RIGHT_PAD_PX)
        )
        plot_w = float(max(20, width - plot_x0 - right_pad))
        plot_y0 = float(_TOP_PAD_PX)
        plot_h = float(max(32, height - _TOP_PAD_PX - _BOTTOM_AXIS_PX))
        return plot_x0, plot_y0, plot_w, plot_h

    @staticmethod
    def _channel_row_height(inner_h: float, channel_count: int) -> float:
        return float(inner_h) / max(1, int(channel_count))

    def _channel_y_bounds(
        self,
        minima_slice: np.ndarray,
        maxima_slice: np.ndarray,
        *,
        allow_auto_center: bool,
        use_fixed_scale: bool = True,
    ) -> tuple[float, float, float, bool]:
        fixed_scale = self._fixed_scale if use_fixed_scale else None
        finite_min = minima_slice[np.isfinite(minima_slice)]
        finite_max = maxima_slice[np.isfinite(maxima_slice)]
        if not finite_min.size or not finite_max.size:
            scale = fixed_scale if fixed_scale is not None else 1.0
            return (-scale, scale, 0.0, True)
        v_min = float(np.min(finite_min))
        v_max = float(np.max(finite_max))
        v_mid = 0.5 * (v_min + v_max)
        v_span = max(0.0, v_max - v_min)
        v_half = 0.5 * v_span
        abs_peak = max(abs(v_min), abs(v_max))
        is_zero_centered = abs_peak <= 1e-9 or (
            (v_min < 0.0 < v_max) and abs(v_mid) <= 0.25 * max(abs_peak, 1e-9)
        )
        if not allow_auto_center or is_zero_centered:
            max_abs = (
                fixed_scale
                if fixed_scale is not None
                else _nice_scale(abs_peak)
            )
            return (-max_abs, max_abs, 0.0, True)

        # For unipolar / low-offset signals (e.g. RMS & full_wave), keep an explicit zero axis
        # near the bottom (~12% headroom below 0) while letting peaks span upward cleanly.
        if v_min >= -1e-9 and v_min <= 1.5 * max(v_span, 1e-6):
            if fixed_scale is not None:
                scale = float(fixed_scale)
                y_high = max(1e-6, round(scale * 1.85, 6))
                y_low = -max(1e-6, round(scale * 0.15, 6))
            else:
                y_high = max(1e-6, _nice_scale(max(v_max * 1.12, 1e-6)))
                y_low = -max(1e-6, _nice_scale(y_high * 0.14))
            return (y_low, y_high, 0.5 * (y_low + y_high), False)

        # Pure high DC-offset signals center vertically around their midpoint.
        if fixed_scale is not None:
            half_span = float(fixed_scale)
        else:
            effective_half = (
                max(1e-6, v_half * 1.15)
                if v_half > 1e-6 * max(1.0, abs_peak)
                else max(1e-6, 0.1 * abs_peak)
            )
            half_span = _nice_scale(effective_half)
        y_low = v_mid - half_span
        y_high = v_mid + half_span
        return (y_low, y_high, 0.5 * (y_low + y_high), False)

    def _compute_layout_bounds(
        self,
        minima: np.ndarray,
        maxima: np.ndarray,
        channels_to_draw: list[int],
        *,
        use_fixed_scale: bool = True,
    ) -> tuple[dict[int, tuple[float, float, float, bool]], float]:
        row_count = len(channels_to_draw)
        allow_center = (
            row_count == 1
            or self._visible_channels is not None
            or self._compare_layout == "overlay"
        )
        per_ch_active = (
            row_count > 1
            and self._compare_layout == "stacked"
            and self._per_channel_scale
            and not (use_fixed_scale and self._fixed_scale is not None)
        )
        if per_ch_active:
            bounds = {
                ch: self._channel_y_bounds(
                    minima[:, ch],
                    maxima[:, ch],
                    allow_auto_center=True,
                    use_fixed_scale=False,
                )
                for ch in channels_to_draw
            }
            rep_scale = max(
                max(abs(lo), abs(hi)) for lo, hi, _mid, _sym in bounds.values()
            )
            return bounds, rep_scale
        shared = self._channel_y_bounds(
            minima[:, channels_to_draw],
            maxima[:, channels_to_draw],
            allow_auto_center=allow_center,
            use_fixed_scale=use_fixed_scale,
        )
        rep_scale = 0.5 * (shared[1] - shared[0]) if not shared[3] else shared[1]
        return {ch: shared for ch in channels_to_draw}, rep_scale

    def visible_time_bounds(self) -> tuple[float, float] | None:
        """Return active true-timeline window `(t_start, t_end)` across visible layers."""
        eff_layers = self._effective_layers()
        bounds = self.model.time_bounds(eff_layers if eff_layers else None)
        if bounds is None:
            return None
        t_min, t_max = bounds
        rate = max(1, self.sample_rate_hz if self._count > 0 else self.model.raw_sample_rate_hz)
        offset_s = self._clamped_pan_offset() / rate
        t_end = t_max - offset_s
        if self._view_seconds is not None:
            span_s = max(1.0 / rate, float(self._view_seconds))
        elif self._scrub_active and self._scrub_window_samples is not None:
            span_s = max(1.0 / rate, self._scrub_window_samples / rate)
        else:
            span_s = min(self.history_seconds, max(1.0 / rate, t_max - t_min))
        return (t_end - span_s, t_end)

    def layer_envelopes(
        self, width: int, *, channels: Sequence[int] | None = None,
    ) -> dict[str, TimeAxisLayerEnvelope]:
        """Return immutable true-timeline envelopes for each active display layer."""
        eff_layers = self._effective_layers()
        if not eff_layers:
            return {}
        bounds = self.visible_time_bounds()
        if bounds is None:
            return {}
        t0, t1 = bounds
        result: dict[str, TimeAxisLayerEnvelope] = {}
        for layer in eff_layers:
            if layer == "filtered" and self.is_preprocessing_disabled:
                continue
            result[layer] = self.model.decimator.layer_envelope(
                layer, t0, t1, width, channels,
            )
        return result

    def _combine_layer_extrema(
        self,
        envelopes: dict[str, TimeAxisLayerEnvelope],
        channels_to_draw: list[int],
        *,
        unit_group: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        mins: list[np.ndarray] = []
        maxs: list[np.ndarray] = []
        for layer, env in envelopes.items():
            if unit_group == "secondary" and not self._is_secondary_layer(layer):
                continue
            if unit_group == "primary" and self._is_secondary_layer(layer):
                continue
            if env.minima.size:
                mins.append(env.minima)
                maxs.append(env.maxima)
        if not mins:
            empty = np.empty((0, self.channels), dtype=np.float64)
            return empty, empty
        if len(mins) == 1:
            return mins[0], maxs[0]
        return np.vstack(mins), np.vstack(maxs)

    def _compute_dual_layout_bounds(
        self,
        envelopes: dict[str, TimeAxisLayerEnvelope],
        channels_to_draw: list[int],
    ) -> tuple[
        dict[int, tuple[float, float, float, bool]],
        float,
        dict[int, tuple[float, float, float, bool]],
        float,
        bool,
    ]:
        if not self.is_mixed_units:
            minima, maxima = self._combine_layer_extrema(envelopes, channels_to_draw)
            finite = bool(minima.size and (np.isfinite(minima).any() or np.isfinite(maxima).any()))
            if not finite:
                return {}, 0.0, {}, 0.0, False
            bounds, scale = self._compute_layout_bounds(minima, maxima, channels_to_draw)
            return bounds, scale, {}, 0.0, True

        p_min, p_max = self._combine_layer_extrema(
            envelopes, channels_to_draw, unit_group="primary",
        )
        s_min, s_max = self._combine_layer_extrema(
            envelopes, channels_to_draw, unit_group="secondary",
        )
        p_finite = bool(p_min.size and (np.isfinite(p_min).any() or np.isfinite(p_max).any()))
        s_finite = bool(s_min.size and (np.isfinite(s_min).any() or np.isfinite(s_max).any()))
        if not (p_finite or s_finite):
            return {}, 0.0, {}, 0.0, False
        if p_finite:
            p_bounds, p_scale = self._compute_layout_bounds(
                p_min, p_max, channels_to_draw, use_fixed_scale=True,
            )
        else:
            fallback = self._fixed_scale if self._fixed_scale is not None else 250.0
            p_bounds = {ch: (-fallback, fallback, 0.0, True) for ch in channels_to_draw}
            p_scale = fallback
        if s_finite:
            s_bounds, s_scale = self._compute_layout_bounds(
                s_min, s_max, channels_to_draw, use_fixed_scale=False,
            )
        else:
            s_bounds = {ch: (-1.0, 1.0, 0.0, True) for ch in channels_to_draw}
            s_scale = 1.0
        return p_bounds, p_scale, s_bounds, s_scale, True

    def _detect_channel_anomalies(
        self,
        envelopes: dict[str, TimeAxisLayerEnvelope],
        channels_to_draw: list[int],
    ) -> dict[int, dict[str, str]]:
        """Detect per-channel ADC rail saturation and dominant-amplitude suppression in viewport."""
        if not envelopes or not channels_to_draw:
            return {}
        uv_layers: list[TimeAxisLayerEnvelope] = []
        for name in ("raw_arrival", "unfiltered_grid", "filtered"):
            env = envelopes.get(name)
            if env is None or not env.minima.size:
                continue
            if name == "filtered" and self._is_filtered_normalized():
                continue
            uv_layers.append(env)
        is_uv = bool(uv_layers)
        if uv_layers:
            minima = (
                uv_layers[0].minima
                if len(uv_layers) == 1
                else np.vstack([e.minima for e in uv_layers])
            )
            maxima = (
                uv_layers[0].maxima
                if len(uv_layers) == 1
                else np.vstack([e.maxima for e in uv_layers])
            )
        else:
            minima, maxima = self._combine_layer_extrema(envelopes, channels_to_draw)
        if not minima.size:
            return {}

        anomalies: dict[int, dict[str, str]] = {}
        abs_peaks: dict[int, float] = {}
        for ch in channels_to_draw:
            col_min = minima[:, ch]
            col_max = maxima[:, ch]
            f_min = col_min[np.isfinite(col_min)]
            f_max = col_max[np.isfinite(col_max)]
            if not f_min.size or not f_max.size:
                continue
            lo = float(np.min(f_min))
            hi = float(np.max(f_max))
            peak = max(abs(lo), abs(hi))
            abs_peaks[ch] = peak
            if is_uv:
                mid_code = BleConstants.EMG_RAW_MIDPOINT
                code_lo = int(np.clip(np.rint(lo / RHS2116_LSB_UV + mid_code), 0, 65535))
                code_hi = int(np.clip(np.rint(hi / RHS2116_LSB_UV + mid_code), 0, 65535))
                if code_lo <= 0 or code_hi >= 65535:
                    anomalies[ch] = {
                        "kind": "rail",
                        "severity": "danger",
                        "peak_text": f"{peak:.0f} µV",
                        "detail": (
                            f"CH{ch + 1:02d}：ADC 触端饱和（峰值 {peak:.0f} µV），"
                            "请检查电极接触与佩戴压力"
                        ),
                    }

        if len(channels_to_draw) >= 3 and len(abs_peaks) >= 3:
            unit = "µV" if is_uv else "无量纲"
            min_floor = 10.0 if is_uv else 0.2
            abs_threshold = 250.0 if is_uv else 2.0
            for ch in channels_to_draw:
                if ch in anomalies or ch not in abs_peaks:
                    continue
                others = [abs_peaks[k] for k in channels_to_draw if k != ch and k in abs_peaks]
                if len(others) < 2:
                    continue
                med = float(np.median(others))
                peak = abs_peaks[ch]
                if peak > 5.0 * max(med, min_floor) and peak >= abs_threshold:
                    ratio = peak / max(med, 1e-6)
                    peak_str = f"{peak:.0f} {unit}" if is_uv else f"{peak:.2f} {unit}"
                    anomalies[ch] = {
                        "kind": "outlier",
                        "severity": "warning",
                        "peak_text": peak_str,
                        "detail": (
                            f"CH{ch + 1:02d}：幅值异常偏高（{peak_str}，约为其余通道中位数的 "
                            f"{ratio:.1f}×），同刻度下会压平其余通道；可启用“各道独立”排查"
                        ),
                    }
        return anomalies

    def channel_anomalies(self) -> dict[int, dict[str, str]]:
        """Return viewport-detected channel anomaly map `{ch: {kind, severity, detail}}`."""
        if not self._channel_anomalies and self.sample_count > 0:
            self.display_y_bounds()
        return {ch: dict(info) for ch, info in self._channel_anomalies.items()}

    def secondary_y_bounds(self, channel: int | None = None) -> tuple[float, float] | None:
        """Return secondary (dimensionless filtered) bounds in mixed-unit mode, else None."""
        if not self.is_mixed_units:
            return None
        channels_to_draw = self._channels_to_draw()
        ch = channels_to_draw[0] if channel is None else int(channel)
        if not self._last_secondary_y_bounds and self.sample_count > 0:
            self.display_y_bounds(ch)
        if ch in self._last_secondary_y_bounds:
            return self._last_secondary_y_bounds[ch]
        return (-1.0, 1.0)

    def display_y_bounds(
        self, channel: int | None = None, *, layer: str | None = None,
    ) -> tuple[float, float]:
        """Return currently active vertical bounds `(y_low, y_high)` for a channel/layer."""
        channels_to_draw = self._channels_to_draw()
        ch = channels_to_draw[0] if channel is None else int(channel)
        if not self.sample_count:
            if layer is not None and self._is_secondary_layer(layer):
                return (-1.0, 1.0)
            scale = self._fixed_scale if self._fixed_scale is not None else 1.0
            return (-scale, scale)
        _x0, _y0, plot_w, _h = self._plot_geometry(
            max(160, self.canvas.width()), max(160, self.canvas.height())
        )
        requested = channels_to_draw if ch in channels_to_draw else [*channels_to_draw, ch]
        envelopes = self.layer_envelopes(int(plot_w), channels=requested)
        p_bounds, p_scale, s_bounds, s_scale, finite = self._compute_dual_layout_bounds(
            envelopes, channels_to_draw,
        )
        self._channel_anomalies = (
            self._detect_channel_anomalies(envelopes, channels_to_draw) if finite else {}
        )
        if not finite:
            if layer is not None and self._is_secondary_layer(layer):
                return (-1.0, 1.0)
            scale = self._fixed_scale if self._fixed_scale is not None else 1.0
            return (-scale, scale)
        self._last_y_bounds = {k: (v[0], v[1]) for k, v in p_bounds.items()}
        self._last_bounds_symmetric = all(v[3] for v in p_bounds.values())
        self._last_scale_value = p_scale
        self._last_secondary_y_bounds = {k: (v[0], v[1]) for k, v in s_bounds.items()}
        self._last_secondary_bounds_symmetric = (
            all(v[3] for v in s_bounds.values()) if s_bounds else True
        )
        self._last_secondary_scale_value = s_scale
        if layer is not None and self._is_secondary_layer(layer):
            if ch in s_bounds:
                return (s_bounds[ch][0], s_bounds[ch][1])
            s_min, s_max = self._combine_layer_extrema(
                envelopes, requested, unit_group="secondary",
            )
            single = self._channel_y_bounds(
                s_min[:, ch], s_max[:, ch], allow_auto_center=True, use_fixed_scale=False,
            )
            return (single[0], single[1])
        if ch in p_bounds:
            lo, hi, _mid, _sym = p_bounds[ch]
            return (lo, hi)
        p_min, p_max = self._combine_layer_extrema(
            envelopes, requested, unit_group="primary" if self.is_mixed_units else None,
        )
        single = self._channel_y_bounds(p_min[:, ch], p_max[:, ch], allow_auto_center=True)
        return (single[0], single[1])

    def envelope(
        self, width: int, *, channels: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return immutable peak envelopes; omitted channels preserve the legacy full view."""
        keep = self._visible_count() if self._count > 0 else 0
        end = max(0, self._count - self._clamped_pan_offset(keep))
        start = max(0, end - keep)
        return self.model.decimator.envelope(start, end, width, self._display_mode, channels)

    @Slot()
    def _paint_if_needed(self) -> None:
        if self._dirty and self.isVisible() and self._render_enabled:
            self._dirty = False
            region, self._dirty_region = self._dirty_region, None
            if region is None:
                self.canvas.update()
            else:
                self.canvas.update(region)

    def set_theme(self, theme: str) -> None:
        self._theme = "dark" if theme == "dark" else "light"
        self._refresh_layer_check_styles()
        self._request_repaint()

    def _theme_tokens(self) -> dict[str, str]:
        return get_theme_tokens(self._theme)

    def _draw(self, painter: QPainter, width: int, height: int) -> None:
        self._renderer.draw(painter, width, height)

    def _channel_trace_color(
        self, channel: int, is_compare_multi: bool, default_wave: QColor
    ) -> QColor:
        if not is_compare_multi:
            return default_wave
        palette = _COMPARE_COLORS_DARK if self._theme == "dark" else _COMPARE_COLORS_LIGHT
        return QColor(palette[channel % len(palette)])

    def _draw_y_axis_header(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_y0: float,
        text_color: QColor,
        muted_color: QColor,
        *,
        plot_w: float = 0.0,
        canvas_width: int = 0,
        canvas_height: int = 0,
    ) -> None:
        header_h = max(14.0, plot_y0 - 3)
        if not self.is_mixed_units:
            unit = self.primary_unit
            unit_text = f"单位: {unit}" if plot_x0 >= 74 else unit
            painter.setPen(text_color if unit == "µV" else muted_color)
            painter.drawText(
                QRectF(2, 2, max(20.0, plot_x0 - 6), header_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                unit_text,
            )
            return

        left_text = "左: µV" if plot_x0 >= 58 else "µV"
        painter.setPen(self._layer_color("raw_arrival"))
        painter.drawText(
            QRectF(2, 2, max(20.0, plot_x0 - 6), header_h),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            left_text,
        )
        right_edge = float(canvas_width - 4) if canvas_width > 0 else (plot_x0 + plot_w)
        avail = max(40.0, right_edge - plot_x0 - 4.0)
        filt_color = self._layer_color("filtered")
        eff_h = canvas_height if canvas_height > 0 else max(160, self.canvas.height())
        if self._uses_right_y_axis(canvas_width, eff_h):
            right_label = "右: 无量纲"
        else:
            s_scale = self._last_secondary_scale_value
            if s_scale > 0 and avail >= 220.0:
                right_label = f"单位: 左 µV / 右 无量纲（滤波 {_format_scale(s_scale, '无量纲')}）"
            else:
                right_label = "单位: 左 µV / 右 无量纲"
        painter.setPen(filt_color)
        painter.drawText(
            QRectF(plot_x0 + 4.0, 2, avail, header_h),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            right_label,
        )

    def _draw_vertical_time_grid(
        self,
        painter: QPainter,
        plot_x0: float,
        inner_y: float,
        plot_w: float,
        inner_h: float,
        grid_color: QColor,
    ) -> None:
        ticks = _time_axis_tick_count(plot_w)
        v_col = QColor(grid_color)
        v_col.setAlpha(120 if self._theme == "dark" else 115)
        painter.setPen(_pen(v_col, 1.0, Qt.PenStyle.DotLine))
        y_top = inner_y
        y_bot = inner_y + inner_h
        for i in range(1, ticks):
            tx = plot_x0 + (i / ticks) * plot_w
            painter.drawLine(QPointF(tx, y_top), QPointF(tx, y_bot))

    def _draw_guides(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_w: float,
        center: float,
        half_height: float,
        y_low: float,
        y_high: float,
        y_mid_val: float,
        is_sym: bool,
        *,
        show_quarters: bool,
        show_mid_badge: bool,
        strong_zero: bool,
        grid_color: QColor,
        surface_color: QColor,
        text_color: QColor,
        muted_color: QColor,
    ) -> None:
        painter.setPen(_pen(grid_color, 1, Qt.PenStyle.DotLine))
        painter.drawLine(QPointF(plot_x0 + 2, center), QPointF(plot_x0 + plot_w - 2, center))
        if show_quarters:
            for factor in (-0.5, 0.5):
                y_ref = center - factor * half_height
                painter.drawLine(
                    QPointF(plot_x0 + 2, y_ref), QPointF(plot_x0 + plot_w - 2, y_ref)
                )

        # Draw explicit 0 baseline whenever 0 lies within the displayed amplitude range.
        if y_low <= 0.0 <= y_high:
            y_half_val = max(1e-9, 0.5 * (y_high - y_low))
            zero_norm = (0.0 - y_mid_val) / y_half_val
            y_zero = center - zero_norm * half_height
            zero_color = QColor(text_color if strong_zero else muted_color)
            zero_color.setAlpha(140 if strong_zero else 105)
            painter.setPen(_pen(zero_color, 1.15 if strong_zero else 1.0, Qt.PenStyle.DashLine))
            painter.drawLine(
                QPointF(plot_x0 + 2, y_zero), QPointF(plot_x0 + plot_w - 2, y_zero)
            )
        elif not is_sym and show_quarters and show_mid_badge and plot_w >= 200:
            mid_label = f"偏置 {_format_axis_value(y_mid_val, self.primary_unit)}"
            badge_rect = QRectF(plot_x0 + plot_w - 88, center - 19, 80, 16)
            badge_bg = QColor(surface_color)
            badge_bg.setAlpha(224)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(_pen(grid_color, 1))
            painter.setBrush(badge_bg)
            painter.drawRoundedRect(badge_rect, 4, 4)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(muted_color)
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, mid_label)

    def _draw_markers(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_w: float,
        top: float,
        bottom: float,
        bins: int,
        gaps: np.ndarray,
        warmup_bins: np.ndarray,
        warning_color: QColor,
    ) -> None:
        if self._display_mode == "filtered" and warmup_bins.any():
            marker = QColor(warning_color)
            marker.setAlpha(150)
            painter.setPen(_pen(marker, 2.5))
            for bin_index in np.flatnonzero(warmup_bins):
                x0 = plot_x0 + bin_index * plot_w / bins
                x1 = plot_x0 + (bin_index + 1) * plot_w / bins
                painter.drawLine(QPointF(x0, top + 3), QPointF(max(x0 + 1.0, x1), top + 3))
        if gaps.any():
            painter.setPen(_pen(warning_color, 1.0, Qt.PenStyle.DashLine))
            for bin_index in np.flatnonzero(gaps):
                gx = plot_x0 + bin_index * plot_w / bins
                painter.drawLine(QPointF(gx, top + 1), QPointF(gx, bottom - 1))

    def _draw_time_layer_markers(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_w: float,
        top: float,
        bottom: float,
        env: TimeAxisLayerEnvelope,
        warning_color: QColor,
    ) -> None:
        if not env.point_count:
            return
        if env.layer == "filtered" and env.warmup_bins.any():
            marker = QColor(warning_color)
            marker.setAlpha(150)
            painter.setPen(_pen(marker, 2.5))
            half_w = 0.5 * env.bin_width_frac * plot_w
            for idx in np.flatnonzero(env.warmup_bins):
                cx = plot_x0 + float(env.x_frac[idx]) * plot_w
                x0 = max(plot_x0, cx - half_w)
                x1 = min(plot_x0 + plot_w, cx + half_w)
                painter.drawLine(QPointF(x0, top + 3), QPointF(max(x0 + 1.0, x1), top + 3))
        if env.gaps.any():
            painter.setPen(_pen(warning_color, 1.0, Qt.PenStyle.DashLine))
            half_w = 0.5 * env.bin_width_frac * plot_w if env.is_binned else 0.0
            for idx in np.flatnonzero(env.gaps):
                gx = max(plot_x0, plot_x0 + float(env.x_frac[idx]) * plot_w - half_w)
                painter.drawLine(QPointF(gx, top + 1), QPointF(gx, bottom - 1))

    def _draw_time_layer_trace(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_w: float,
        env: TimeAxisLayerEnvelope,
        channel: int,
        center: float,
        half_height: float,
        y_low: float,
        y_high: float,
        wave: QColor,
        *,
        smooth: bool,
        fill_alpha: int,
        pen_width: float | None = None,
        pen_style: Qt.PenStyle = Qt.PenStyle.SolidLine,
    ) -> None:
        if not env.point_count:
            return
        ch_min = env.minima[:, channel]
        ch_max = env.maxima[:, channel]
        valid = np.isfinite(ch_min) & np.isfinite(ch_max)
        valid_indices = np.flatnonzero(valid)
        if not valid_indices.size:
            return
        y_mid_val = 0.5 * (y_low + y_high)
        y_half_val = max(1e-9, 0.5 * (y_high - y_low))
        split_points = (
            np.flatnonzero((np.diff(valid_indices) != 1) | env.gaps[valid_indices[1:]]) + 1
        )
        px_per_bin = max(0.5, env.bin_width_frac * plot_w) if env.bin_width_frac > 0 else (
            plot_w / max(1, env.point_count)
        )
        for segment in np.split(valid_indices, split_points):
            if not segment.size:
                continue
            x_coords = plot_x0 + env.x_frac[segment] * plot_w
            max_norm = np.clip((ch_max[segment] - y_mid_val) / y_half_val, -1.0, 1.0)
            min_norm = np.clip((ch_min[segment] - y_mid_val) / y_half_val, -1.0, 1.0)
            y_max = center - max_norm * half_height
            y_min = center - min_norm * half_height
            if smooth:
                is_single_sample_bins = bool(np.allclose(y_max, y_min, atol=1e-6))
                for first, last in _raster_trace_parts(
                    painter, x_coords, dense=px_per_bin < 2.0,
                    y=center - half_height - 3, height=2 * half_height + 6,
                ):
                    part_x = x_coords[first:last]
                    top_part = _point_polygon(part_x, y_max[first:last])
                    bot_part = top_part if is_single_sample_bins else _point_polygon(
                        part_x, y_min[first:last],
                    )
                    if not is_single_sample_bins and fill_alpha > 0:
                        fill = QColor(wave)
                        fill.setAlpha(fill_alpha)
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(fill)
                        painter.drawPolygon(_point_polygon(
                            np.concatenate((part_x, part_x[::-1])),
                            np.concatenate((y_max[first:last], y_min[first:last][::-1])),
                        ))
                    if px_per_bin >= 2.0:
                        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    width_val = (
                        pen_width
                        if pen_width is not None
                        else (1.45 if px_per_bin >= 2.0 else 1.15)
                    )
                    painter.setPen(_pen(wave, width_val, pen_style))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    if len(top_part) == 1:
                        if is_single_sample_bins:
                            painter.drawEllipse(top_part[0], 2.0, 2.0)
                        else:
                            painter.drawLine(top_part[0], bot_part[0])
                    elif is_single_sample_bins:
                        painter.drawPolyline(top_part)
                    else:
                        painter.drawPolyline(top_part)
                        painter.drawPolyline(bot_part)
                    if is_single_sample_bins and px_per_bin >= 6.0:
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(wave)
                        for pt in top_part:
                            painter.drawEllipse(pt, 2.2, 2.2)
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            else:
                width_val = pen_width if pen_width is not None else 1.15
                if px_per_bin > 1.5 and bool(np.allclose(y_max, y_min, atol=1e-6)):
                    painter.setPen(_pen(wave, width_val, pen_style))
                    if len(x_coords) == 1:
                        painter.drawLine(
                            QPointF(x_coords[0], y_max[0] - 1.5),
                            QPointF(x_coords[0], y_max[0] + 1.5),
                        )
                    else:
                        painter.drawPolyline(_point_polygon(x_coords, y_max))
                else:
                    hi = y_max.copy()
                    lo = y_min.copy()
                    if hi.size > 1:
                        hi[1:] = np.minimum(hi[1:], y_min[:-1])
                        lo[1:] = np.maximum(lo[1:], y_max[:-1])
                    lo = np.maximum(lo, hi + 0.6)
                    stroke_w = pen_width if pen_width is not None else 1.0
                    painter.setPen(_pen(wave, stroke_w, pen_style))
                    points = _point_polygon(
                        np.repeat(x_coords, 2),
                        np.column_stack((hi, lo)).reshape(-1),
                    )
                    painter.drawLines(points.data(), len(points) // 2)

    def _draw_stream_status_overlay(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_y0: float,
        plot_w: float,
        surface: QColor,
        warning_color: QColor,
        text_color: QColor,
    ) -> None:
        badges: list[tuple[str, QColor]] = []
        if "filtered" in self._visible_layers and self.is_preprocessing_disabled:
            badges.append(("预处理已停用", warning_color))
        if self._stream_status_badge:
            badges.append((self._stream_status_badge, warning_color))
        if not badges or plot_w < 120.0:
            return
        font = self._renderer.text_font(9, True)
        painter.setFont(font)
        right_edge = plot_x0 + plot_w - 8.0
        top_y = plot_y0 + (30.0 if self.is_scrubbing else 6.0)
        fm = painter.fontMetrics()
        for text, border_col in badges:
            pill_w = min(plot_w - 16.0, float(fm.horizontalAdvance(text) + 18))
            rect = QRectF(right_edge - pill_w, top_y, pill_w, 20.0)
            bg = QColor(surface)
            bg.setAlpha(232)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(_pen(border_col, 1.0))
            painter.setBrush(bg)
            painter.drawRoundedRect(rect, 5, 5)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(text_color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
            right_edge -= pill_w + 6.0
            if right_edge - plot_x0 < 80.0:
                break

    def _draw_channel_trace(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_w: float,
        bins: int,
        ch_min: np.ndarray,
        ch_max: np.ndarray,
        gaps: np.ndarray,
        center: float,
        half_height: float,
        y_low: float,
        y_high: float,
        wave: QColor,
        *,
        smooth: bool,
        fill_alpha: int,
    ) -> None:
        valid = np.isfinite(ch_min) & np.isfinite(ch_max)
        valid_indices = np.flatnonzero(valid)
        if not valid_indices.size:
            return
        y_mid_val = 0.5 * (y_low + y_high)
        y_half_val = max(1e-9, 0.5 * (y_high - y_low))
        split_points = np.flatnonzero((np.diff(valid_indices) != 1) | gaps[valid_indices[1:]]) + 1
        for segment in np.split(valid_indices, split_points):
            if not segment.size:
                continue
            x_coords = plot_x0 + (segment + 0.5) * plot_w / bins
            max_norm = np.clip((ch_max[segment] - y_mid_val) / y_half_val, -1.0, 1.0)
            min_norm = np.clip((ch_min[segment] - y_mid_val) / y_half_val, -1.0, 1.0)
            y_max = center - max_norm * half_height
            y_min = center - min_norm * half_height
            if smooth:
                px_per_bin = plot_w / max(1, bins)
                is_single_sample_bins = bool(np.allclose(y_max, y_min, atol=1e-6))
                for first, last in _raster_trace_parts(
                    painter, x_coords, dense=px_per_bin < 2.0,
                    y=center - half_height - 3, height=2 * half_height + 6,
                ):
                    part_x = x_coords[first:last]
                    top_part = _point_polygon(part_x, y_max[first:last])
                    bot_part = top_part if is_single_sample_bins else _point_polygon(
                        part_x, y_min[first:last],
                    )
                    if not is_single_sample_bins and fill_alpha > 0:
                        fill = QColor(wave)
                        fill.setAlpha(fill_alpha)
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(fill)
                        painter.drawPolygon(_point_polygon(
                            np.concatenate((part_x, part_x[::-1])),
                            np.concatenate((y_max[first:last], y_min[first:last][::-1])),
                        ))
                    if px_per_bin >= 2.0:
                        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    painter.setPen(_pen(wave, 1.45 if px_per_bin >= 2.0 else 1.15))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    if len(top_part) == 1:
                        if is_single_sample_bins:
                            painter.drawEllipse(top_part[0], 2.0, 2.0)
                        else:
                            painter.drawLine(top_part[0], bot_part[0])
                    elif is_single_sample_bins:
                        painter.drawPolyline(top_part)
                    else:
                        painter.drawPolyline(top_part)
                        painter.drawPolyline(bot_part)
                    if is_single_sample_bins and px_per_bin >= 6.0:
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(wave)
                        for pt in top_part:
                            painter.drawEllipse(pt, 2.2, 2.2)
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            else:
                px_per_bin = plot_w / max(1, bins)
                if px_per_bin > 1.5 and bool(np.allclose(y_max, y_min, atol=1e-6)):
                    painter.setPen(_pen(wave, 1.15))
                    if len(x_coords) == 1:
                        painter.drawLine(
                            QPointF(x_coords[0], y_max[0] - 1.5),
                            QPointF(x_coords[0], y_max[0] + 1.5),
                        )
                    else:
                        painter.drawPolyline(_point_polygon(x_coords, y_max))
                else:
                    hi = y_max.copy()
                    lo = y_min.copy()
                    if hi.size > 1:
                        hi[1:] = np.minimum(hi[1:], y_min[:-1])
                        lo[1:] = np.maximum(lo[1:], y_max[:-1])
                    lo = np.maximum(lo, hi + 0.6)
                    painter.setPen(_pen(wave, 1))
                    points = _point_polygon(np.repeat(x_coords, 2),
                                            np.column_stack((hi, lo)).reshape(-1))
                    painter.drawLines(points.data(), len(points) // 2)

    def _draw_y_ticks(
        self,
        painter: QPainter,
        plot_x0: float,
        top: float,
        bottom: float,
        center: float,
        half_height: float,
        y_low: float,
        y_high: float,
        text_color: QColor,
        muted_color: QColor,
    ) -> None:
        unit = self.primary_unit
        tick_x0 = 42.0 if plot_x0 >= 76.0 else 3.0
        tick_w = max(20.0, plot_x0 - tick_x0 - 6.0)
        y_top_tick = center - half_height
        y_bot_tick = center + half_height
        y_zero: float | None = None
        if y_low <= 0.0 <= y_high:
            y_mid_val = 0.5 * (y_low + y_high)
            y_half_val = max(1e-9, 0.5 * (y_high - y_low))
            y_zero = center - ((0.0 - y_mid_val) / y_half_val) * half_height

        painter.setPen(_pen(muted_color, 1))
        painter.drawLine(QPointF(plot_x0 - 4, y_top_tick), QPointF(plot_x0, y_top_tick))
        painter.setPen(muted_color)
        painter.drawText(
            QRectF(tick_x0, max(top, y_top_tick - 8), tick_w, 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            _format_axis_value(y_high, unit),
        )
        show_bot_label = y_zero is None or abs(y_zero - y_bot_tick) >= 13.0
        if show_bot_label:
            painter.setPen(_pen(muted_color, 1))
            painter.drawLine(QPointF(plot_x0 - 4, y_bot_tick), QPointF(plot_x0, y_bot_tick))
            painter.drawText(
                QRectF(tick_x0, min(bottom - 16, y_bot_tick - 8), tick_w, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                _format_axis_value(y_low, unit),
            )
        if y_zero is not None and abs(y_zero - y_top_tick) >= 13.0:
            painter.setPen(_pen(text_color, 1))
            painter.drawLine(QPointF(plot_x0 - 4, y_zero), QPointF(plot_x0, y_zero))
            painter.drawText(
                QRectF(tick_x0, min(bottom - 16, y_zero - 8), tick_w, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                "0",
            )

    def _draw_right_y_ticks(
        self,
        painter: QPainter,
        right_x: float,
        canvas_width: int,
        top: float,
        bottom: float,
        center: float,
        half_height: float,
        y_low: float,
        y_high: float,
        accent_color: QColor,
    ) -> None:
        unit = "无量纲"
        label_x = right_x + 6.0
        label_w = max(18.0, float(canvas_width) - label_x - 2.0)
        y_top_tick = center - half_height
        y_bot_tick = center + half_height
        y_zero: float | None = None
        if y_low <= 0.0 <= y_high:
            y_mid_val = 0.5 * (y_low + y_high)
            y_half_val = max(1e-9, 0.5 * (y_high - y_low))
            y_zero = center - ((0.0 - y_mid_val) / y_half_val) * half_height

        tick_col = QColor(accent_color)
        tick_col.setAlpha(215)
        painter.setPen(_pen(tick_col, 1))
        painter.drawLine(QPointF(right_x, y_top_tick), QPointF(right_x + 4.0, y_top_tick))
        painter.drawText(
            QRectF(label_x, max(top, y_top_tick - 8), label_w, 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            _format_axis_value(y_high, unit),
        )
        show_bot_label = y_zero is None or abs(y_zero - y_bot_tick) >= 13.0
        if show_bot_label:
            painter.drawLine(QPointF(right_x, y_bot_tick), QPointF(right_x + 4.0, y_bot_tick))
            painter.drawText(
                QRectF(label_x, min(bottom - 16, y_bot_tick - 8), label_w, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                _format_axis_value(y_low, unit),
            )
        if y_zero is not None and abs(y_zero - y_top_tick) >= 13.0:
            painter.setPen(_pen(accent_color, 1))
            painter.drawLine(QPointF(right_x, y_zero), QPointF(right_x + 4.0, y_zero))
            painter.drawText(
                QRectF(label_x, min(bottom - 16, y_zero - 8), label_w, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                "0",
            )

    def _draw_gutter_labels(
        self,
        painter: QPainter,
        plot_x0: float,
        top: float,
        bottom: float,
        center: float,
        row_count: int,
        row_height: float,
        channel: int,
        hovered: bool,
        is_compare_multi: bool,
        y_low: float,
        y_high: float,
        trace_color: QColor,
        accent_color: QColor,
        accent_soft: QColor,
        grid_color: QColor,
        surface: QColor,
        text_color: QColor,
        muted_color: QColor,
        *,
        use_channel_color: bool | None = None,
        show_lane_scale: bool = False,
        anomaly: dict[str, str] | None = None,
        warning_color: QColor | None = None,
        warning_bg: QColor | None = None,
        danger_color: QColor | None = None,
        danger_bg: QColor | None = None,
    ) -> None:
        color_by_channel = is_compare_multi if use_channel_color is None else use_channel_color
        show_bounds = row_count == 1 or (is_compare_multi and row_height >= 56)
        has_lane_scale = bool(
            show_lane_scale and not show_bounds and row_count > 1 and plot_x0 >= 76.0
        )
        half_height = max(1.0, row_height * (0.42 if row_count == 1 else 0.39))
        chip_w = (
            min(35.0 if has_lane_scale else 38.0, max(26.0, plot_x0 - 46.0))
            if ((show_bounds or has_lane_scale) and plot_x0 >= 76.0)
            else max(24.0, plot_x0 - 8.0)
        )
        v_pad = 1.0 if row_height < 12.0 else (2.0 if row_height < 15.0 else 3.0)
        chip_h = 22.0 if row_count == 1 else min(max(6.0, row_height - v_pad), 20.0)
        chip_y = (
            center - chip_h / 2.0
            if (not show_bounds or plot_x0 >= 76.0)
            else max(top + 20.0, min(bottom - 20.0 - chip_h, center - chip_h / 2.0))
        )
        chip_rect = QRectF(3.0, chip_y, chip_w, chip_h)
        is_active = row_count == 1 or hovered
        alert_fg: QColor | None = None
        if anomaly is not None:
            is_danger = anomaly.get("severity") == "danger"
            alert_fg = (
                (danger_color or accent_color)
                if is_danger
                else (warning_color or accent_color)
            )
            alert_bg = (
                (danger_bg or accent_soft)
                if is_danger
                else (warning_bg or accent_soft)
            )
            chip_border = alert_fg
            chip_fill = QColor(alert_bg)
            border_w = 1.4
            chip_pen = alert_fg
        elif color_by_channel:
            chip_border = trace_color
            chip_fill = QColor(trace_color)
            chip_fill.setAlpha(32)
            border_w = 1.0
            chip_pen = trace_color
        else:
            chip_border = accent_color if is_active else grid_color
            chip_fill = QColor(accent_soft if is_active else surface)
            border_w = 1.0
            chip_pen = accent_color if is_active else text_color
        radius = 3.0 if chip_h < 13.0 else 5.0
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(_pen(chip_border, border_w))
        painter.setBrush(chip_fill)
        painter.drawRoundedRect(chip_rect, radius, radius)
        if alert_fg is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(alert_fg)
            if chip_w >= 54.0:
                dot_r = min(2.6, max(1.6, chip_h * 0.22))
                dot_center = QPointF(chip_rect.left() + 8.0, chip_rect.center().y())
                painter.drawEllipse(dot_center, dot_r, dot_r)
            else:
                dot_r = min(2.1, max(1.4, chip_h * 0.18))
                painter.drawEllipse(
                    QPointF(chip_rect.right() - 3.6, chip_rect.top() + 3.6), dot_r, dot_r,
                )
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(chip_pen)
        saved_font = painter.font()
        if row_count > 1 and row_height < 15.0:
            pt = 6 if row_height < 11.0 else (7 if row_height < 13.0 else 8)
            painter.setFont(self._renderer.text_font(pt))
        elif has_lane_scale and chip_w <= 40.0:
            painter.setFont(self._renderer.text_font(8, hovered or alert_fg is not None))
        painter.drawText(chip_rect, Qt.AlignmentFlag.AlignCenter, f"CH{channel + 1:02d}")
        painter.setFont(saved_font)
        if show_bounds:
            self._draw_y_ticks(
                painter,
                plot_x0,
                top,
                bottom,
                center,
                half_height,
                y_low,
                y_high,
                text_color,
                muted_color,
            )
        elif has_lane_scale:
            is_sym_lane = abs(y_low + y_high) <= 1e-6 * max(1.0, abs(y_high))
            lane_txt = _format_compact_lane_scale(
                y_low, y_high, is_sym_lane, self.primary_unit,
            )
            avail_w = max(16.0, plot_x0 - chip_rect.right() - 5.0)
            scale_pt = 6 if row_height < 13.0 else (7 if row_height < 22.0 else 8)
            lane_font = self._renderer.text_font(scale_pt)
            painter.setFont(lane_font)
            if scale_pt > 6 and painter.fontMetrics().horizontalAdvance(lane_txt) > avail_w:
                painter.setFont(self._renderer.text_font(scale_pt - 1))
            base_lane_pen = text_color if hovered else muted_color
            painter.setPen(alert_fg if alert_fg is not None else base_lane_pen)
            painter.drawText(
                QRectF(chip_rect.right() + 2.0, top, avail_w, row_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                lane_txt,
            )
            painter.setFont(saved_font)

    def _draw_overlay_labels(
        self, painter: QPainter, plot_x0: float, plot_w: float, inner_y0: float,
        inner_h: float, channels_to_draw: list[int], y_low: float, y_high: float,
        surface: QColor, text_color: QColor, muted_color: QColor,
        accent_color: QColor, accent_soft: QColor,
    ) -> None:
        top = inner_y0
        bottom = top + inner_h
        center = (top + bottom) / 2.0
        half_height = max(2.0, inner_h * 0.42)

        # Gutter summary pill + shared numeric bounds & zero tick
        chip_w = min(40.0, max(28.0, plot_x0 - 46.0)) if plot_x0 >= 76.0 else (
            max(28.0, plot_x0 - 8.0)
        )
        chip_rect = QRectF(3.0, center - 12.0, chip_w, 24.0)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(_pen(accent_color, 1))
        painter.setBrush(accent_soft)
        painter.drawRoundedRect(chip_rect, 5, 5)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(accent_color)
        painter.drawText(chip_rect, Qt.AlignmentFlag.AlignCenter, f"同轴{len(channels_to_draw)}")
        self._draw_y_ticks(
            painter,
            plot_x0,
            top,
            bottom,
            center,
            half_height,
            y_low,
            y_high,
            text_color,
            muted_color,
        )

        # Compact legend pills at top-left inside plot
        lx = plot_x0 + 10.0
        ly = top + 6.0
        for ch in channels_to_draw:
            label = f"CH{ch + 1:02d}"
            item_w = 54.0
            if lx + item_w > plot_x0 + plot_w - 8:
                lx = plot_x0 + 10.0
                ly += 20.0
            if ly + 18 > bottom - 8:
                break
            trace_color = self._channel_trace_color(ch, True, text_color)
            pill = QRectF(lx, ly, item_w - 4, 17)
            pill_bg = QColor(surface)
            pill_bg.setAlpha(220)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(_pen(trace_color, 1))
            painter.setBrush(pill_bg)
            painter.drawRoundedRect(pill, 4, 4)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(trace_color)
            painter.drawEllipse(QPointF(lx + 8.0, ly + 8.5), 3.2, 3.2)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(text_color)
            painter.drawText(
                QRectF(lx + 14, ly, item_w - 20, 17),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            lx += item_w

    def _draw_scrub_hud(
        self,
        painter: QPainter,
        plot_x0: float,
        plot_y0: float,
        plot_w: float,
        plot_h: float,
        visible_samples: int,
        accent_color: QColor,
        surface: QColor,
        text_color: QColor,
    ) -> None:
        self._draw_scrub_cursor(painter, plot_x0, plot_y0, plot_w, plot_h, accent_color)
        rect = self._scrub_hud_rect(plot_x0, plot_y0, plot_w)
        if rect is not None:
            self._draw_scrub_label(
                painter, rect, visible_samples, accent_color, surface, text_color,
            )

    _scrub_cursor_width = 1.2

    @staticmethod
    def _scrub_cursor_color(accent_color: QColor) -> QColor:
        color = QColor(accent_color)
        color.setAlpha(155)
        return color

    def _draw_scrub_cursor(self, painter, plot_x0, plot_y0, plot_w, plot_h, accent_color):
        if self._scrub_cursor_frac is not None:
            cx = plot_x0 + self._scrub_cursor_frac * plot_w
            guide = self._scrub_cursor_color(accent_color)
            painter.setPen(_pen(guide, self._scrub_cursor_width, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(cx, plot_y0 + 3), QPointF(cx, plot_y0 + plot_h - 3))

    @staticmethod
    def _scrub_hud_rect(plot_x0, plot_y0, plot_w):
        hud_w = min(plot_w - 16.0, 326.0)
        if hud_w < 110.0:
            return None
        return QRectF(plot_x0 + plot_w - hud_w - 8.0, plot_y0 + 6.0, hud_w, 20.0)

    @staticmethod
    def _scrub_cursor_crosses_hud(rect: QRectF, cursor_x: float) -> bool:
        return rect.left() - 3 <= cursor_x <= rect.right() + 3

    def _draw_scrub_label(
        self, painter, hud_rect, visible_samples, accent_color, surface, text_color,
    ):
        offset = self._clamped_pan_offset(visible_samples)
        offset_s = offset / max(1, self.sample_rate_hz)
        if self._freeze_locked:
            hud_text = (
                f"已冻结 {-offset_s:.2f} s（点击或按 Space 恢复实时）"
                if offset > 0
                else "已冻结（点击或按 Space 恢复实时）"
            )
            bg = QColor(self._renderer.colors.get("accent_soft", surface))
            bg.setAlpha(242)
            border_w = 1.4
            fg = accent_color
        else:
            hud_text = (
                f"冻结回看 ({-offset_s:.2f} s) · 拖动/滚轮缩放 · 松开恢复最新"
                if offset > 0
                else "已冻结当前时刻 · 左右拖动/滚轮缩放 · 松开恢复最新"
            )
            bg = QColor(surface)
            bg.setAlpha(232)
            border_w = 1.0
            fg = text_color
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(_pen(accent_color, border_w))
        painter.setBrush(bg)
        painter.drawRoundedRect(hud_rect, 6, 6)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(fg)
        self._renderer.draw_hud_text(painter, hud_rect, hud_text)

    def _draw_time_axis(
        self,
        painter: QPainter,
        x0: float,
        axis_y: float,
        plot_w: float,
        visible_samples: int,
        muted_color: QColor,
        text_color: QColor,
    ) -> None:
        span_s = max(0.005, visible_samples / max(1, self.sample_rate_hz))
        offset_samples = self._clamped_pan_offset(visible_samples)
        offset_s = offset_samples / max(1, self.sample_rate_hz)
        sub_second = span_s < 1.0 - 1e-6 and offset_s < 1.0 - 1e-6
        font = self._renderer.text_font(9)
        painter.setFont(font)
        ticks = _time_axis_tick_count(plot_w)
        for i in range(ticks + 1):
            frac = i / ticks
            tx = x0 + frac * plot_w
            painter.setPen(_pen(muted_color, 1))
            painter.drawLine(QPointF(tx, axis_y), QPointF(tx, axis_y + 4))
            rel_s = -(1.0 - frac) * span_s - offset_s
            if sub_second:
                rel_ms = rel_s * 1000.0
                if abs(rel_ms) < 0.05:
                    lbl = "0 ms"
                elif abs(rel_ms - round(rel_ms)) < 0.05:
                    lbl = f"{round(rel_ms):d} ms"
                else:
                    lbl = f"{rel_ms:.1f} ms"
            else:
                if abs(rel_s) < 1e-4:
                    lbl = "0.0 s"
                elif span_s < 0.5:
                    lbl = f"{rel_s:.2f} s"
                else:
                    lbl = f"{rel_s:.1f} s"
            align = (
                Qt.AlignmentFlag.AlignLeft
                if i == 0
                else (Qt.AlignmentFlag.AlignRight if i == ticks else Qt.AlignmentFlag.AlignHCenter)
            )
            rect = QRectF(
                tx + 4 if i == 0 else (tx - 70 if i == ticks else tx - 35),
                axis_y + 4,
                70,
                18,
            )
            painter.setPen(text_color if (i == ticks and offset_samples == 0) else muted_color)
            painter.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, lbl)

    def _draw_message(
        self,
        painter: QPainter,
        width: int,
        height: int,
        border_color: QColor,
        card_bg: QColor,
        title_color: QColor,
        muted_color: QColor,
        title: str,
        subtitle: str,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(_pen(border_color, 1))
        painter.setBrush(card_bg)
        painter.drawRoundedRect(QRectF(4, 4, max(20, width - 8), max(20, height - 8)), 12, 12)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        title_font = self._renderer.text_font(11, True)
        painter.setFont(title_font)
        painter.setPen(title_color)
        painter.drawText(
            QRectF(24, height / 2 - 26, width - 48, 24),
            Qt.AlignmentFlag.AlignCenter,
            title,
        )
        sub_font = self._renderer.text_font(9)
        painter.setFont(sub_font)
        painter.setPen(muted_color)
        painter.drawText(
            QRectF(24, height / 2 + 2, width - 48, 24),
            Qt.AlignmentFlag.AlignCenter,
            subtitle,
        )


class _WaveformCanvas(QWidget):
    def __init__(self, monitor: EmgWaveformMonitor) -> None:
        super().__init__(monitor)
        self.monitor = monitor
        self._wheel_accum = 0
        self._scrub_drag_active = False
        self._drag_start_x = 0.0
        self._drag_start_offset = 0
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setMinimumHeight(200)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("EMG 波形画布")
        self._default_tooltip = (
            "点左侧 CHxx 或双击放大单道 · 按住左键快看或点“冻结”/Space 锁定回看"
            " · 滚轮缩放时间 · Ctrl+滚轮调幅 · Esc 恢复"
        )
        self._active_tooltip = self._default_tooltip
        self.setToolTip(self._default_tooltip)

    def _update_hover_tooltip(self, row: int | None) -> None:
        tip = self._default_tooltip
        if row is not None and self.monitor.sample_count > 0:
            parts: list[str] = []
            anomaly = self.monitor._channel_anomalies.get(row)
            if anomaly is not None:
                parts.append(anomaly["detail"])
            if self.monitor.per_channel_scale and self.monitor._fixed_scale is None:
                bounds = self.monitor._last_y_bounds.get(row)
                if bounds is not None:
                    p_unit = self.monitor.primary_unit
                    lo_txt = _format_axis_value(bounds[0], p_unit)
                    hi_txt = _format_axis_value(bounds[1], p_unit)
                    parts.append(f"CH{row + 1:02d} 独立量程：{lo_txt}~{hi_txt} {p_unit}")
            if self.monitor.is_mixed_units and row in self.monitor._last_secondary_y_bounds:
                s_lo, s_hi = self.monitor._last_secondary_y_bounds[row]
                parts.append(
                    f"滤波右轴：{_format_axis_value(s_lo, '无量纲')}~"
                    f"{_format_axis_value(s_hi, '无量纲')} 无量纲"
                )
            if parts:
                tip = " · ".join(parts)
        if tip != self._active_tooltip:
            self._active_tooltip = tip
            self.setToolTip(tip)

    def _hit_test(self, x: float, y: float) -> tuple[bool, int | None]:
        plot_x0, plot_y0, _plot_w, plot_h = self.monitor._plot_geometry(
            self.width(), self.height()
        )
        inner_y0 = plot_y0 + 3.0
        inner_h = max(24.0, plot_h - 6.0)
        if not (inner_y0 <= y <= inner_y0 + inner_h):
            return False, None
        in_gutter = x <= plot_x0
        channels = self.monitor._channels_to_draw()
        if len(channels) == 1:
            return in_gutter, channels[0]
        if self.monitor.compare_layout == "overlay" and len(channels) > 1:
            return in_gutter, None
        row_h = self.monitor._channel_row_height(inner_h, len(channels))
        if row_h <= 0.0:
            return False, None
        row = min(len(channels) - 1, max(0, int((y - inner_y0) / row_h)))
        return in_gutter, channels[row]

    def _cursor_frac(self, x: float) -> float:
        plot_x0, _plot_y0, plot_w, _plot_h = self.monitor._plot_geometry(
            self.width(), self.height()
        )
        return min(1.0, max(0.0, (x - plot_x0) / max(1.0, plot_w)))

    def scrub_cursor_damage(self, previous: float | None, current: float | None) -> QRegion:
        m = self.monitor
        x, y, w, h = m._plot_geometry(self.width(), self.height())
        hud = m._scrub_hud_rect(x, y, w)
        damage = QRegion()
        for fraction in (previous, current):
            if fraction is not None:
                cursor_x = x + fraction * w
                damage |= QRegion(QRectF(cursor_x - 3, y, 6, h).toAlignedRect())
                if hud is not None and m._scrub_cursor_crosses_hud(hud, cursor_x):
                    # Restore both label rendering paths, including the padded readback tile.
                    damage |= QRegion(hud.adjusted(-3, -3, 3, 3).toAlignedRect())
        if m._last_readout_rect is not None:
            damage |= QRegion(m._last_readout_rect.adjusted(-3, -3, 3, 3).toAlignedRect())
        if current is not None and m._cursor_readout_eligible():
            info = m.inspect_cursor_readout(current)
            if info is not None:
                new_rect = m._cursor_readout_rect(x, y, w, h, str(info["display_text"]))
                if new_rect is not None:
                    damage |= QRegion(new_rect.adjusted(-3, -3, 3, 3).toAlignedRect())
        return damage

    def resizeEvent(self, event) -> None:  # noqa: N802
        self.monitor._request_repaint()
        super().resizeEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        x = event.position().x()
        y = event.position().y()
        if self._scrub_drag_active:
            _plot_x0, _plot_y0, plot_w, _plot_h = self.monitor._plot_geometry(
                self.width(), self.height()
            )
            _in_gutter, drag_row = self._hit_test(x, y)
            if drag_row is not None:
                self.monitor._hover_cursor_channel = drag_row
            self.monitor.set_scrub_cursor_frac(self._cursor_frac(x))
            dx = x - self._drag_start_x
            vis = max(1, self.monitor._visible_count())
            delta_samples = round((dx / max(1.0, plot_w)) * vis)
            self.monitor.set_pan_offset(self._drag_start_offset + delta_samples)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if self.monitor.sample_count > 0:
            in_gutter, row = self._hit_test(x, y)
            channels = self.monitor._channels_to_draw()
            can_row_hover = (
                len(channels) > 1
                and self.monitor.focused_channel is None
                and self.monitor.compare_layout != "overlay"
            )
            new_hover = row if (row is not None and can_row_hover) else None
            if new_hover != self.monitor._hovered_channel:
                self.monitor._hovered_channel = new_hover
                self.monitor._request_repaint()
            plot_x0, plot_y0, plot_w, plot_h = self.monitor._plot_geometry(
                self.width(), self.height()
            )
            in_plot = (
                not in_gutter
                and plot_x0 < x <= plot_x0 + plot_w
                and plot_y0 <= y <= plot_y0 + plot_h
            )
            if in_plot:
                frac = self._cursor_frac(x)
                if self.monitor.is_freeze_locked:
                    self.monitor._hover_cursor_channel = row
                    self.monitor._hover_cursor_frac = frac
                    self.monitor.set_scrub_cursor_frac(frac)
                else:
                    self.monitor.set_hover_cursor(frac, row)
            else:
                if self.monitor.is_freeze_locked:
                    self.monitor._hover_cursor_frac = None
                    self.monitor._hover_cursor_channel = None
                    self.monitor.set_scrub_cursor_frac(None)
                else:
                    self.monitor.set_hover_cursor(None, None)
            self._update_hover_tooltip(row)
            hud_rect = (
                self.monitor._scrub_hud_rect(plot_x0, plot_y0, plot_w)
                if self.monitor.is_freeze_locked
                else None
            )
            if hud_rect is not None and hud_rect.contains(QPointF(x, y)):
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            elif in_gutter and row is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            elif in_plot:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self.monitor._hovered_channel is not None:
            self.monitor._hovered_channel = None
            self.monitor._request_repaint()
        if self.monitor.is_freeze_locked and not self._scrub_drag_active:
            self.monitor._hover_cursor_frac = None
            self.monitor._hover_cursor_channel = None
            self.monitor.set_scrub_cursor_frac(None)
        elif not self._scrub_drag_active:
            self.monitor.set_hover_cursor(None, None)
        self._update_hover_tooltip(None)
        if not self._scrub_drag_active:
            self.unsetCursor()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.monitor.sample_count > 0:
            x = event.position().x()
            y = event.position().y()
            in_gutter, row = self._hit_test(x, y)
            if in_gutter:
                if row is not None:
                    if self.monitor.focused_channel is not None:
                        self.monitor.set_focused_channel(None)
                    elif self.monitor.visible_channels is None:
                        self.monitor.set_focused_channel(row)
                    event.accept()
                    return
            plot_x0, plot_y0, plot_w, plot_h = self.monitor._plot_geometry(
                self.width(), self.height()
            )
            if self.monitor.is_freeze_locked:
                hud_rect = self.monitor._scrub_hud_rect(plot_x0, plot_y0, plot_w)
                if hud_rect is not None and hud_rect.contains(QPointF(x, y)):
                    self.monitor.set_freeze_locked(False)
                    event.accept()
                    return
            if x > plot_x0 and plot_y0 <= y <= plot_y0 + plot_h:
                self._scrub_drag_active = True
                self._drag_start_x = x
                self._drag_start_offset = self.monitor.pan_offset_samples
                if row is not None:
                    self.monitor._hover_cursor_channel = row
                self.monitor.begin_scrub(self._cursor_frac(x))
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._scrub_drag_active:
            self._scrub_drag_active = False
            if not self.monitor.is_freeze_locked:
                self.monitor.end_scrub()
            x = event.position().x()
            y = event.position().y()
            in_gutter, row = self._hit_test(x, y)
            if in_gutter and row is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            elif not in_gutter and _TOP_PAD_PX <= y <= self.height() - _BOTTOM_AXIS_PX:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def focusInEvent(self, event) -> None:  # noqa: N802
        self.monitor._request_repaint()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        if self._scrub_drag_active:
            self._scrub_drag_active = False
            if not self.monitor.is_freeze_locked:
                self.monitor.end_scrub()
            self.unsetCursor()
        self.monitor._request_repaint()
        super().focusOutEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        if self._scrub_drag_active:
            self._scrub_drag_active = False
            if not self.monitor.is_freeze_locked:
                self.monitor.end_scrub(emit_signal=False)
            self.unsetCursor()
        super().hideEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Space:
            if self.monitor.sample_count > 0 or self.monitor.is_freeze_locked:
                self.monitor.toggle_freeze_locked()
                event.accept()
                return
        elif key == Qt.Key.Key_Escape:
            if self.monitor.is_freeze_locked or self.monitor.is_scrubbing:
                self._scrub_drag_active = False
                self.monitor.set_freeze_locked(False)
                event.accept()
                return
            if self.monitor.focused_channel is not None:
                self.monitor.set_focused_channel(None)
                event.accept()
                return
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Left):
            if self.monitor.focused_channel is not None:
                self.monitor.step_focused_channel(-1)
                event.accept()
                return
        elif key in (Qt.Key.Key_Down, Qt.Key.Key_Right):
            if self.monitor.focused_channel is not None:
                self.monitor.step_focused_channel(1)
                event.accept()
                return
        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.monitor.sample_count > 0:
            self._scrub_drag_active = False
            if not self.monitor.is_freeze_locked:
                self.monitor.end_scrub()
            _in_gutter, row = self._hit_test(event.position().x(), event.position().y())
            if row is not None:
                if self.monitor.focused_channel is not None:
                    self.monitor.set_focused_channel(None)
                else:
                    self.monitor.set_focused_channel(row)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if delta > 0:
                self.monitor.zoom_scale_in()
            else:
                self.monitor.zoom_scale_out()
            event.accept()
            return
        # Accumulate high-resolution trackpad deltas; discrete mouse notches (120) step immediately.
        if (delta > 0 > self._wheel_accum) or (delta < 0 < self._wheel_accum):
            self._wheel_accum = 0
        self._wheel_accum += delta
        step_unit = 120
        if abs(self._wheel_accum) >= step_unit:
            frac = self._cursor_frac(event.position().x())
            while self._wheel_accum >= step_unit:
                self.monitor.zoom_time_at_cursor(True, frac)
                self._wheel_accum -= step_unit
            while self._wheel_accum <= -step_unit:
                self.monitor.zoom_time_at_cursor(False, frac)
                self._wheel_accum += step_unit
            if self._scrub_drag_active:
                self._drag_start_x = event.position().x()
                self._drag_start_offset = self.monitor.pan_offset_samples
        event.accept()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        start_ns = time.perf_counter_ns()
        drawn_ns = self.monitor._drawn_sample_host_ns()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.monitor._draw(painter, self.width(), self.height())
        painter.end()
        self.monitor.last_paint_duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000
        self.monitor.last_paint_completed_mono_ns = host_monotonic_ns()
        if drawn_ns is not None and 0 < drawn_ns <= self.monitor.last_paint_completed_mono_ns:
            age_ns = self.monitor.last_paint_completed_mono_ns - drawn_ns
            self.monitor._display_age.observe(age_ns / 1_000_000)
        self.monitor.last_paint_sample_count = self.monitor.sample_count
        self.monitor.painted_frames += 1


__all__ = ["EmgWaveformMonitor"]
