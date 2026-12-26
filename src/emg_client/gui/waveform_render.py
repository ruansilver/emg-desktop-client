"""Bounded, DPR-aware waveform raster layers; no history ownership or Qt callbacks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QRegion,
    QTextLayout,
    QTextOption,
)

from emg_client.emg.quality_status import BIT_DROPOUT_FILL
from emg_client.gui.components.emg_quality import WAITING_FOR_OUTPUT

NO_LAYERS = "请在上方选择要显示的波形。"

_SOURCE = QPainter.CompositionMode.CompositionMode_Source
_SOURCE_OVER = QPainter.CompositionMode.CompositionMode_SourceOver
_RGB32 = QImage.Format.Format_RGB32
_ARGB32 = QImage.Format.Format_ARGB32
_PREMULTIPLIED = QImage.Format.Format_ARGB32_Premultiplied
_RASTER_FORMATS = (_RGB32, _ARGB32, _PREMULTIPLIED)
_CROSS_HUD_LAYERS = ("hud-clear", "hud-guide", "hud-mixed")


if TYPE_CHECKING:
    from emg_client.gui.waveform import EmgWaveformMonitor


class WaveformRenderer:
    """One frame per view. Hover reuses layers beneath the trace, preserving colors."""

    cache_limit_bytes = 64 * 1024 * 1024

    def __init__(self, monitor: EmgWaveformMonitor) -> None:
        self.monitor = monitor
        self._frame_key = None
        self._static_key = None
        self._layers: dict[str, QPixmap | QImage] = {}
        self._bounds = {}
        self._secondary_bounds = {}
        self._anomalies: dict[int, dict[str, str]] = {}
        self._multi_layer = False
        self._style_key = None
        self.colors: dict[str, QColor] = {}
        self._fonts: dict[tuple[int, bool | None], QFont] = {}
        self.font = QFont()
        self.frame_builds = self.static_builds = self.trace_builds = 0
        self.cache_hits = 0
        self._hud_text_key = None
        self._hud_text_layout = None
        self._hud_text_rect = None
        self._hud_text_line = None
        self._hud_key = None
        self._cross_hud_key = None
        self._cross_hud_seen = None
        self._hover_key = None

    def clear(self) -> None:
        self._layers.clear()
        self._frame_key = self._static_key = None
        self._hud_text_key = self._hud_text_layout = self._hud_text_rect = None
        self._hud_text_line = None
        self._hud_key = None
        self._cross_hud_key = None
        self._cross_hud_seen = None
        self._hover_key = None

    def draw_hud_text(self, painter: QPainter, rect: QRectF, text: str) -> None:
        """Reuse one shaped line with drawText's exact centering and clipping."""
        device = painter.device()
        key = (text, painter.font(), painter.layoutDirection(),
               device.logicalDpiX(), device.logicalDpiY())
        if key != self._hud_text_key:
            layout = QTextLayout(text, key[1])
            option = QTextOption(Qt.AlignmentFlag.AlignLeft)
            option.setTextDirection(key[2])
            layout.setTextOption(option)
            layout.setCacheEnabled(True)
            layout.beginLayout()
            line = layout.createLine()
            line.setLineWidth(0x01000000)
            line.setPosition(QPointF(0., 0.))
            layout.endLayout()
            # Keep the owning layout alive as long as we reuse its QTextLine.
            self._hud_text_layout = layout
            self._hud_text_line = line
            self._hud_text_key = key
            self._hud_text_rect = None
        line = self._hud_text_line
        if rect != self._hud_text_rect:
            # QTextLine.height() rounds up; drawText centers the unrounded metrics.
            height = line.ascent() + line.descent()
            y = rect.y() + (rect.height() - height) / 2
            width = line.naturalTextWidth()
            bounds = QRectF(rect.x() + (rect.width() - width) / 2, y, width, height)
            self._hud_text_clipped = not rect.contains(bounds)
            self._hud_text_origin = QPointF(
                rect.x() + (rect.width() - line.horizontalAdvance()) / 2, y,
            )
            self._hud_text_rect = QRectF(rect)
        if self._hud_text_clipped:
            painter.save()
            painter.setClipRect(rect, Qt.ClipOperation.IntersectClip)
        line.draw(painter, self._hud_text_origin)
        if self._hud_text_clipped:
            painter.restore()

    def stats(self) -> dict[str, int]:
        return dict(frame_builds=self.frame_builds, static_builds=self.static_builds,
                    trace_builds=self.trace_builds, cache_hits=self.cache_hits,
                    cache_bytes=sum(p.width() * p.height() * p.depth() // 8
                                    for p in self._layers.values()))

    def _style(self) -> None:
        m = self.monitor
        # QFont.toString omits hinting preferences; retain the full value snapshot.
        key = (m._theme, m.font())
        if key != self._style_key:
            self.colors = {k: QColor(v) for k, v in m._theme_tokens().items()}
            self.font = QFont(m.font())
            self.font.setPointSize(9)
            self._fonts.clear()
            self._style_key = key

    def text_font(self, points: int, bold: bool | None = None) -> QFont:
        self._style()
        key = (points, bold)
        if key not in self._fonts:
            font = QFont(self.monitor.font())
            font.setPointSize(points)
            if bold is not None:
                font.setBold(bold)
            self._fonts[key] = font
        return self._fonts[key]

    def _new_layer(self, width: int, height: int, dpr: float, *, opaque=False) -> QPixmap:
        result = QPixmap(math.ceil(width * dpr), math.ceil(height * dpr))
        result.setDevicePixelRatio(dpr)
        # A transparent initial fill permanently adds an alpha channel to a raster
        # pixmap. The background covers every pixel: keep Qt's opaque copy path.
        result.fill(self.colors["surface"] if opaque else Qt.GlobalColor.transparent)
        return result

    def _painter(self, layer: QPixmap | QImage) -> QPainter:
        p = QPainter(layer)
        p.setFont(self.font)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        return p

    def draw(self, painter: QPainter, width: int, height: int) -> None:
        m = self.monitor
        self._style()
        painter.setFont(self.font)
        dpr = painter.device().devicePixelRatioF()
        view = (width, height, dpr, self._style_key, m.current_unit, m.is_mixed_units,
                m.sample_rate_hz, m.model.raw_sample_rate_hz,
                m._display_mode, m._effective_layers(), m.is_preprocessing_disabled,
                m.stream_status_badge_text, m._rectify_mode, m._fixed_scale, m.empty_message,
                tuple(m._channels_to_draw()), m._visible_channels, m._compare_layout,
                m._per_channel_scale, m._visible_count(), m.pan_offset_samples)
        key = (id(m.model), m.model.generation, view)
        # Keep the original frame admission threshold; hover uses only spare bytes.
        frame_bytes = math.ceil(width*dpr) * math.ceil(height*dpr) * 5 * 4
        fits = frame_bytes + self._hud_reserve_bytes(dpr) <= self.cache_limit_bytes
        if not fits:
            self.clear()
            self._render(painter, width, height, view, None)
            self._interaction(painter, width, height, layered=False)
            return
        if key != self._frame_key:
            self._clear_cross_hud()
            self._render(painter, width, height, view, dpr)
            self._frame_key = key
        else:
            self.cache_hits += 1
        self._blit_frame(painter, dpr)
        self._interaction(painter, width, height, layered=True)

    def has_cached_view(self, width: int, height: int, dpr: float) -> bool:
        return self._frame_key is not None and self._frame_key[2][:3] == (width, height, dpr)

    def _blit_frame(self, painter: QPainter, dpr: float) -> None:
        frame = self._layers["frame"]
        raster = painter.paintEngine().paintDevice()
        if (isinstance(raster, QImage) and painter.opacity() == 1.
                and painter.compositionMode() == _SOURCE_OVER
                and self._pixel_aligned(painter.deviceTransform(), dpr)):
            fmt = raster.format()
            if fmt == _RGB32:
                # Qt's 32-bit raster engine can copy premultiplied pixels to RGB32 directly.
                fmt = _PREMULTIPLIED
            if fmt in (_ARGB32, _PREMULTIPLIED):
                # The frame is fully opaque. Reinterpret its bytes without
                # allocating another full-size layer or converting the colors.
                if frame.format() != fmt:
                    frame.reinterpretAsFormat(fmt)
                if fmt == _ARGB32 and dpr > 1.:
                    # Give Qt equal physical source and target rectangles so straight
                    # ARGB32 uses a copy instead of high-DPI transformed sampling.
                    pixels = QRectF(frame.rect())
                    painter.save()
                    painter.scale(1/dpr, 1/dpr)
                    painter.setCompositionMode(_SOURCE)
                    painter.drawImage(pixels, frame, pixels)
                    painter.restore()
                    return
                painter.setCompositionMode(_SOURCE)
                painter.drawImage(0, 0, frame)
                painter.setCompositionMode(_SOURCE_OVER)
                return
        frame.reinterpretAsFormat(_RGB32)
        painter.drawImage(0, 0, frame)

    @staticmethod
    def _hud_reserve_bytes(dpr: float) -> int:
        return (math.ceil(330*dpr)+1) * (math.ceil(24*dpr)+1) * 4

    @staticmethod
    def _pixel_aligned(transform, dpr: float) -> bool:
        return (
            transform.isAffine()
            and transform.m11() == dpr and transform.m22() == dpr
            and transform.m12() == 0. and transform.m21() == 0.
            and transform.dx().is_integer() and transform.dy().is_integer()
        )

    def _layer_style(
        self, layer: str, ch: int, *, multi_layer: bool, compare: bool, single_channel: bool,
    ) -> tuple[QColor, int, float | None, Qt.PenStyle]:
        m, c = self.monitor, self.colors
        if multi_layer:
            color = m._layer_color(layer)
            if layer == "raw_arrival":
                col = QColor(color)
                col.setAlpha(205)
                return col, 16 if single_channel else 0, 1.15, Qt.PenStyle.SolidLine
            if layer == "unfiltered_grid":
                col = QColor(color)
                col.setAlpha(200)
                return col, 0, 1.15, Qt.PenStyle.DashLine
            return (
                color,
                34 if single_channel else 22,
                1.45 if single_channel else 1.25,
                Qt.PenStyle.SolidLine,
            )
        base = m._layer_color(layer) if layer != "filtered" else c["signal"]
        color = m._channel_trace_color(ch, compare, base)
        fill = 46 if single_channel else 36
        return color, fill, None, Qt.PenStyle.SolidLine

    def _row_height(self, inner_h: float, channel_count: int) -> float:
        return self.monitor._channel_row_height(inner_h, channel_count)

    def _render(self, target, width, height, view, dpr) -> None:
        m, c = self.monitor, self.colors
        x, y, w, h = m._plot_geometry(width, height)
        channels = m._channels_to_draw()
        envelopes = m.layer_envelopes(int(w), channels=channels)
        bounds, scale, sec_bounds, sec_scale, finite = m._compute_dual_layout_bounds(
            envelopes, channels,
        )
        anomalies = m._detect_channel_anomalies(envelopes, channels) if finite else {}
        self._bounds = bounds
        self._secondary_bounds = sec_bounds
        self._anomalies = anomalies
        m._channel_anomalies = anomalies
        m._last_y_bounds = {ch: (b[0], b[1]) for ch, b in bounds.items()}
        m._last_bounds_symmetric = all(b[3] for b in bounds.values()) if bounds else True
        m._last_scale_value = scale
        m._last_secondary_y_bounds = {ch: (b[0], b[1]) for ch, b in sec_bounds.items()}
        m._last_secondary_bounds_symmetric = (
            all(b[3] for b in sec_bounds.values()) if sec_bounds else True
        )
        m._last_secondary_scale_value = sec_scale
        message = self._message_state() if not finite else None
        anomaly_sig = tuple(sorted((ch, info["kind"]) for ch, info in anomalies.items()))
        static_key = (
            view, tuple(bounds.items()), tuple(sec_bounds.items()), anomaly_sig, finite, message,
        )
        cached = dpr is not None
        static_dirty = not cached or static_key != self._static_key
        self.frame_builds += 1
        if cached:
            # Drop old-size surfaces before allocation so resizing cannot accumulate caches.
            if static_dirty:
                self.clear()
                for name in ("background", "guides", "labels"):
                    self._layers[name] = self._new_layer(
                        width, height, dpr, opaque=name == "background",
                    )
            if "trace" in self._layers:
                self._layers["trace"].fill(Qt.GlobalColor.transparent)
            else:
                self._layers["trace"] = self._new_layer(width, height, dpr)
                frame = QImage(math.ceil(width*dpr), math.ceil(height*dpr), _RGB32)
                frame.setDevicePixelRatio(dpr)
                frame.fill(c["surface"])
                self._layers["frame"] = frame
            bg = self._painter(self._layers["background"]) if static_dirty else None
            guides = self._painter(self._layers["guides"]) if static_dirty else None
            labels = self._painter(self._layers["labels"]) if static_dirty else None
            trace = self._painter(self._layers["trace"])
        else:
            bg = guides = labels = trace = target
        try:
            if static_dirty:
                self.static_builds += 1
                bg.fillRect(0, 0, width, height, c["surface"])
            if not finite:
                self._multi_layer = False
                if static_dirty:
                    self._message(bg, width, height, message)
                    m._draw_stream_status_overlay(
                        labels, x, y, w, c["surface"], c["warning"], c["text"],
                    )
            else:
                self.trace_builds += 1
                compare = len(channels) > 1 and (
                    m._visible_channels is not None or m._compare_layout == "overlay")
                active_envs = list(envelopes.items())
                multi_layer = len(active_envs) > 1
                self._multi_layer = multi_layer
                use_channel_color = compare and (
                    not multi_layer or m._compare_layout == "overlay"
                )
                show_lane_scale = bool(m._per_channel_scale and m._fixed_scale is None)
                show_right_axis = m._uses_right_y_axis(width, height) and bool(sec_bounds)
                if static_dirty:
                    bg.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    bg.setPen(QPen(c["border_subtle"], 1))
                    bg.setBrush(c["surface_subtle"])
                    bg.drawRoundedRect(QRectF(x, y, w, h), 10, 10)
                    bg.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                    m._draw_y_axis_header(
                        labels, x, y, c["text"], c["muted"],
                        plot_w=w, canvas_width=width, canvas_height=height,
                    )
                inner_y, inner_h = y + 3, max(24., h - 6)
                channel_clip = QRectF(0, inner_y, width, inner_h)
                if compare and m._compare_layout == "overlay":
                    self._overlay(guides, trace, labels, x, w, width, inner_y, inner_h,
                                  active_envs, channels, bounds, sec_bounds,
                                  show_right_axis, static_dirty)
                else:
                    row_h = self._row_height(inner_h, len(channels))
                    single_ch = len(channels) == 1
                    clipped = list(dict.fromkeys(
                        p for p in (bg, guides, labels, trace) if p is not None
                    ))
                    for p in clipped:
                        p.save()
                        p.setClipRect(channel_clip, Qt.ClipOperation.IntersectClip)
                    try:
                        if static_dirty and cached:
                            m._draw_vertical_time_grid(
                                guides, x, inner_y, w, inner_h, c["border"],
                            )
                        for i, ch in enumerate(channels):
                            top = inner_y + i * row_h
                            bottom, center = top + row_h, top + row_h/2
                            half = max(1., row_h * (.42 if single_ch else .39))
                            lo, hi, mid, sym = bounds[ch]
                            gutter_color = m._channel_trace_color(
                                ch, use_channel_color, c["signal"],
                            )
                            if static_dirty:
                                if not cached and m._hovered_channel == ch and len(channels) > 1:
                                    hover = QColor(c["accent_soft"])
                                    hover.setAlpha(145)
                                    bg.fillRect(QRectF(x+2, top, max(1., w-4), row_h), hover)
                                elif not cached and i % 2 == 1 and len(channels) > 1:
                                    bg.fillRect(QRectF(x+2, top, max(1., w-4), row_h), c["surface"])
                                if i < len(channels)-1:
                                    # The next alternating fill may cover this fractional edge,
                                    # as in the original per-row painter order.
                                    bg.setPen(QPen(c["border_subtle"], 1))
                                    bg.drawLine(QPointF(4, bottom), QPointF(x+w-2, bottom))
                                if not cached:
                                    guides.save()
                                    guides.setClipRect(
                                        QRectF(x, top, w, row_h), Qt.ClipOperation.IntersectClip,
                                    )
                                    m._draw_vertical_time_grid(
                                        guides, x, inner_y, w, inner_h, c["border"],
                                    )
                                    guides.restore()
                                self._guides(guides, x, w, center, half, lo, hi, mid, sym,
                                             single_ch or (compare and row_h >= 54),
                                             single_ch, single_ch or compare)
                                if cached:
                                    self._gutter(
                                        labels, x, top, bottom, center, len(channels),
                                        row_h, ch, False, compare, lo, hi, gutter_color,
                                        use_channel_color=use_channel_color,
                                        show_lane_scale=show_lane_scale,
                                        anomaly=anomalies.get(ch),
                                    )
                                    if show_right_axis and ch in sec_bounds and (
                                        single_ch or (compare and row_h >= 56)
                                    ):
                                        s_lo, s_hi, _, _ = sec_bounds[ch]
                                        m._draw_right_y_ticks(
                                            labels, x + w, width, top, bottom, center, half,
                                            s_lo, s_hi, m._layer_color("filtered"),
                                        )
                            smooth = single_ch or (compare and row_h >= 40)
                            for layer_name, env in active_envs:
                                m._draw_time_layer_markers(
                                    trace, x, w, top, bottom, env, c["warning"],
                                )
                                color, fill_alpha, pen_w, pen_style = self._layer_style(
                                    layer_name,
                                    ch,
                                    multi_layer=multi_layer,
                                    compare=compare,
                                    single_channel=single_ch,
                                )
                                if sec_bounds and m._is_secondary_layer(layer_name):
                                    l_lo, l_hi = sec_bounds[ch][0], sec_bounds[ch][1]
                                else:
                                    l_lo, l_hi = lo, hi
                                m._draw_time_layer_trace(
                                    trace, x, w, env, ch, center, half, l_lo, l_hi, color,
                                    smooth=smooth,
                                    fill_alpha=fill_alpha,
                                    pen_width=pen_w,
                                    pen_style=pen_style,
                                )
                            if not cached:
                                self._gutter(
                                    labels, x, top, bottom, center, len(channels),
                                    row_h, ch, m._hovered_channel == ch,
                                    compare, lo, hi, gutter_color,
                                    use_channel_color=use_channel_color,
                                    show_lane_scale=show_lane_scale,
                                    anomaly=anomalies.get(ch),
                                )
                                if show_right_axis and ch in sec_bounds and (
                                    single_ch or (compare and row_h >= 56)
                                ):
                                    s_lo, s_hi, _, _ = sec_bounds[ch]
                                    m._draw_right_y_ticks(
                                        labels, x + w, width, top, bottom, center, half,
                                        s_lo, s_hi, m._layer_color("filtered"),
                                    )
                    finally:
                        for p in clipped:
                            p.restore()
                if static_dirty:
                    m._draw_time_axis(labels, x, y+h, w, m._visible_count(),
                                      c["muted"], c["text"])
                    m._draw_stream_status_overlay(
                        labels, x, y, w, c["surface"], c["warning"], c["text"],
                    )
        finally:
            if cached:
                for p in (bg, guides, labels, trace):
                    if p is not None:
                        p.end()
        if cached:
            frame = self._layers["frame"]
            frame.reinterpretAsFormat(_RGB32)
            p = self._painter(frame)
            p.drawPixmap(0, 0, self._layers["background"])
            if len(channels) > 1 and m._compare_layout != "overlay" and finite:
                inner_y, inner_h = y + 3, max(24., h - 6)
                row_h = self._row_height(inner_h, len(channels))
                p.save()
                p.setClipRect(QRectF(0, inner_y, width, inner_h), Qt.ClipOperation.IntersectClip)
                for i in range(1, len(channels), 2):
                    p.fillRect(QRectF(x+2, inner_y+i*row_h, max(1., w-4), row_h), c["surface"])
                    if i < len(channels)-1:
                        p.setPen(QPen(c["border_subtle"], 1))
                        bottom = inner_y+(i+1)*row_h
                        p.drawLine(QPointF(4, bottom), QPointF(x+w-2, bottom))
                p.restore()
            for name in ("guides", "trace", "labels"):
                p.drawPixmap(0, 0, self._layers[name])
            p.end()
            self._static_key = static_key

    def _guides(self, p, x, w, center, half, lo, hi, mid, sym, quarters, badge, strong):
        c = self.colors
        self.monitor._draw_guides(p, x, w, center, half, lo, hi, mid, sym,
            show_quarters=quarters, show_mid_badge=badge, strong_zero=strong,
            grid_color=c["border_subtle"], surface_color=c["surface"],
            text_color=c["text"], muted_color=c["muted"])

    def _gutter(
        self, p, x, top, bottom, center, rows, row_h, ch, hover, compare, lo, hi, color,
        *, use_channel_color: bool | None = None, show_lane_scale: bool = False,
        anomaly: dict[str, str] | None = None,
    ):
        c = self.colors
        self.monitor._draw_gutter_labels(
            p, x, top, bottom, center, rows, row_h,
            ch, hover, compare, lo, hi, color, c["accent"], c["accent_soft"],
            c["border_subtle"], c["surface"], c["text"], c["muted"],
            use_channel_color=use_channel_color,
            show_lane_scale=show_lane_scale,
            anomaly=anomaly,
            warning_color=c["warning"],
            warning_bg=c["warning_bg"],
            danger_color=c["danger"],
            danger_bg=c["danger_bg"],
        )

    def _overlay(
        self, guides, trace, labels, x, w, width, y, h, active_envs,
        channels, bounds, sec_bounds, show_right_axis, static_dirty,
    ):
        m, c = self.monitor, self.colors
        lo, hi, mid, sym = bounds[channels[0]]
        center, half = y + h/2, max(2., h*.42)
        if static_dirty:
            m._draw_vertical_time_grid(guides, x, y, w, h, c["border"])
            self._guides(guides, x, w, center, half, lo, hi, mid, sym, True, False, True)
        for layer_name, env in active_envs:
            m._draw_time_layer_markers(trace, x, w, y, y+h, env, c["warning"])
            pen_style = (
                Qt.PenStyle.DashLine if layer_name == "unfiltered_grid"
                else Qt.PenStyle.SolidLine
            )
            if sec_bounds and m._is_secondary_layer(layer_name):
                l_lo, l_hi = sec_bounds[channels[0]][0], sec_bounds[channels[0]][1]
            else:
                l_lo, l_hi = lo, hi
            for ch in channels:
                base_col = m._channel_trace_color(ch, True, c["text"])
                if len(active_envs) > 1 and layer_name != "filtered":
                    base_col = QColor(base_col)
                    base_col.setAlpha(155)
                m._draw_time_layer_trace(
                    trace, x, w, env, ch, center, half, l_lo, l_hi, base_col,
                    smooth=True, fill_alpha=24 if layer_name == "filtered" else 0,
                    pen_style=pen_style,
                )
        if static_dirty:
            m._draw_overlay_labels(labels, x, w, y, h, channels,
                lo, hi, c["surface"], c["text"], c["muted"], c["accent"], c["accent_soft"])
            if show_right_axis and channels[0] in sec_bounds:
                s_lo, s_hi, _, _ = sec_bounds[channels[0]]
                m._draw_right_y_ticks(
                    labels, x + w, width, y, y + h, center, half,
                    s_lo, s_hi, m._layer_color("filtered"),
                )

    def _message_state(self):
        m = self.monitor
        if not m.visible_layers:
            return "no_layers"
        if not m.sample_count:
            return "empty"
        eff_layers = m._effective_layers()
        if eff_layers == ("filtered",) and m.is_preprocessing_disabled:
            return "preprocessing_disabled"
        if not m._count:
            return "processing" if m.model.raw_arrival_count else "empty"
        end = m._count - min(m._count, m.pan_offset_samples)
        start = max(0, end - min(m._count, m._visible_count()))
        if start >= end:
            return "empty"
        spans = [span for span, _ in m.model.spans(start, end)]
        if all(np.all(m.model.sample_status[span] & BIT_DROPOUT_FILL) for span in spans):
            return "dropout"
        missing = "filtered" in eff_layers and len(eff_layers) == 1 and not any(
            np.isfinite(m._filtered[span]).any() for span in spans)
        if not missing and any(m.model.break_before[span].any() for span in spans):
            if "filtered" not in eff_layers or any(
                np.any(np.isfinite(m._filtered[span]) & ~m.model.warmup[span, None])
                for span in spans
            ):
                return "discontinuous"
        return "missing" if missing else "warmup"

    def _message(self, p, width, height, state):
        m, c = self.monitor, self.colors
        if state == "empty" and m.empty_message:
            title, subtitle, color = m.empty_message, "", c["text"]
        elif state == "empty":
            title, subtitle, color = "等待 EMG 波形数据", "", c["text"]
        elif state == "no_layers":
            title, subtitle, color = NO_LAYERS, "", c["muted"]
        elif state == "preprocessing_disabled":
            title, subtitle, color = (
                "预处理已停用",
                "请选择“原始到包”或“未滤波网格”查看信号。",
                c["warning"],
            )
        elif state == "processing":
            title, subtitle, color = WAITING_FOR_OUTPUT, "", c["text"]
        elif state == "dropout":
            title, subtitle, color = ("当前时间窗全部为缺失样本",
                "收到有效样本后，波形将从新的一段继续绘制。", c["warning"])
        elif state == "discontinuous":
            title, subtitle, color = ("当前时间窗的波形被断点分隔",
                "缩短显示时间窗可查看各段的有效样本。", c["warning"])
        else:
            missing = state == "missing"
            title = "正在等待滤波输出" if missing else "滤波器正在预热"
            subtitle = (
                "可选择“原始到包”或“未滤波网格”查看信号。"
                if missing
                else "可勾选“原始到包”核对未滤波信号，预热完成后自动恢复滤波曲线。"
            )
            color = c["text"] if missing else c["warning"]
        m._draw_message(p, width, height, c["border"], c["surface_subtle"], color,
                        c["muted"], title, subtitle)

    def _interaction(self, p, width, height, *, layered):
        m, c = self.monitor, self.colors
        if not self._bounds:
            m._last_readout_rect = None
            if m.canvas.hasFocus():
                self._draw_focus_ring(
                    p,
                    QRectF(5.0, 5.0, max(18.0, width - 10.0), max(18.0, height - 10.0)),
                    11.0,
                )
            return
        if layered and m._hovered_channel is not None:
            self._hover(p, width, height)
        x, y, w, h = m._plot_geometry(width, height)
        if m.is_scrubbing:
            if layered:
                self._scrub(p, width, height, x, y, w, h)
            else:
                p.setFont(self.font)
                m._draw_scrub_hud(p, x, y, w, h, m._visible_count(),
                                  c["accent"], c["surface"], c["text"])
        m._draw_cursor_readout(
            p,
            x,
            y,
            w,
            h,
            accent_color=c["accent"],
            border_color=c["border"],
            surface=c["surface"],
            text_color=c["text"],
            warning_color=c["warning"],
            warning_bg=c["warning_bg"],
            draw_hover_line=not (m.is_scrubbing and m._scrub_cursor_frac is not None),
        )
        if m.canvas.hasFocus():
            self._draw_focus_ring(
                p,
                QRectF(x + 1.0, y + 1.0, max(2.0, w - 2.0), max(2.0, h - 2.0)),
                9.0,
            )

    def _draw_focus_ring(self, p: QPainter, rect: QRectF, radius: float) -> None:
        focus_col = QColor(self.colors["focus"])
        focus_col.setAlpha(215)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(focus_col, 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(rect, radius, radius)
        p.restore()

    def _hover(self, p, width, height):
        m = self.monitor
        channels = m._channels_to_draw()
        ch = m._hovered_channel
        if ch not in channels or len(channels) == 1 or m._compare_layout == "overlay":
            return
        device, engine = p.device(), p.paintEngine()
        raster = engine.paintDevice()
        transform = p.deviceTransform()
        dpr = device.devicePixelRatioF()
        # Read back the actual target after its first draw. QWidget text may use
        # LCD glyphs that cannot be reproduced by drawing into a fresh QImage.
        if (not isinstance(raster, QImage)
                or raster.format() not in _RASTER_FORMATS
                or p.hasClipping() or p.opacity() != 1.
                or p.compositionMode() != _SOURCE_OVER
                or not self._pixel_aligned(transform, dpr)):
            self._draw_hover(p, width, height)
            return
        key = (self._frame_key, raster.format(), device.devType(),
               device.logicalDpiX(), device.logicalDpiY(), p.font(),
               p.layoutDirection(), p.renderHints())
        if self._hover_key != key:
            for name in tuple(self._layers):
                if name.startswith("hover-"):
                    del self._layers[name]
            self._hover_key = key
        _, y, _, h = m._plot_geometry(width, height)
        inner_y, inner_h = y + 3, max(24., h - 6)
        row_h = self._row_height(inner_h, len(channels))
        top = inner_y + channels.index(ch)*row_h
        min_px = math.floor(inner_y * dpr)
        max_px = math.ceil((inner_y + inner_h) * dpr)
        first = max(min_px, math.floor(top * dpr))
        last = min(max_px, math.ceil((top + row_h) * dpr))
        if not 0 <= first < last <= self._layers["frame"].height():
            self._draw_hover(p, width, height)
            return
        name = f"hover-{ch}"
        if name in self._layers:
            p.drawImage(QPointF(0, first/dpr), self._layers[name])
            return
        self._draw_hover(p, width, height)
        source = QRect(int(transform.dx()), int(transform.dy())+first,
                       math.ceil(width*dpr), last-first)
        # System clips can contain just the dirty portion of a QWidget. Cache
        # only a fully rendered row; contains(rect) tests overlap, not coverage.
        if not self._source_covered(raster, engine, source):
            return
        reserve_hud = self._hud_reserve_bytes(dpr)
        required = self.stats()["cache_bytes"] + source.width()*source.height()*4 + reserve_hud
        if required > self.cache_limit_bytes:
            return
        # Keep the owned readback image itself: a QPixmap conversion would need
        # another temporary row allocation and reduce useful high-DPI cache space.
        tile = raster.copy(source)
        tile.setDevicePixelRatio(dpr)
        self._layers[name] = tile

    def _draw_hover(self, p, width, height):
        m, c = self.monitor, self.colors
        x, y, w, h = m._plot_geometry(width, height)
        channels = m._channels_to_draw()
        ch = m._hovered_channel
        p.setFont(self.font)
        if ch in channels and len(channels) > 1 and m._compare_layout != "overlay":
            inner_y, inner_h = y + 3, max(24., h - 6)
            row_h = self._row_height(inner_h, len(channels))
            top = inner_y + channels.index(ch)*row_h
            clip_rect = QRectF(0, top, width, row_h).intersected(QRectF(0, inner_y, width, inner_h))
            p.save()
            p.setClipRect(clip_rect, Qt.ClipOperation.IntersectClip)
            p.drawPixmap(0, 0, self._layers["background"])
            color = QColor(c["accent_soft"])
            color.setAlpha(145)
            p.fillRect(QRectF(x+2, top, max(1., w-4), row_h), color)
            if channels.index(ch) < len(channels)-1:
                p.setPen(QPen(c["border_subtle"], 1))
                p.drawLine(QPointF(4, top+row_h), QPointF(x+w-2, top+row_h))
            for name in ("guides", "trace"):
                p.drawPixmap(0, 0, self._layers[name])
            compare = m._visible_channels is not None
            use_channel_color = compare and not self._multi_layer
            show_lane_scale = bool(m._per_channel_scale and m._fixed_scale is None)
            lo, hi, _, _ = self._bounds[ch]
            self._gutter(
                p, x, top, top+row_h, top+row_h/2, len(channels), row_h,
                ch, True, compare, lo, hi,
                m._channel_trace_color(ch, use_channel_color, c["signal"]),
                use_channel_color=use_channel_color,
                show_lane_scale=show_lane_scale,
                anomaly=self._anomalies.get(ch),
            )
            if (
                m._uses_right_y_axis(width, height)
                and ch in self._secondary_bounds
                and compare
                and row_h >= 56
            ):
                s_lo, s_hi, _, _ = self._secondary_bounds[ch]
                half = max(1., row_h * .39)
                m._draw_right_y_ticks(
                    p, x + w, width, top, top+row_h, top+row_h/2, half,
                    s_lo, s_hi, m._layer_color("filtered"),
                )
            p.restore()

    def _scrub(self, p, width, height, x, y, w, h):
        m, c = self.monitor, self.colors
        rect = m._scrub_hud_rect(x, y, w)
        if rect is None:
            m._draw_scrub_cursor(p, x, y, w, h, c["accent"])
            return
        cursor = m._scrub_cursor_frac
        frame = self._layers["frame"]
        device = p.device()
        different_dpi = (device.logicalDpiX(), device.logicalDpiY()) != (
            frame.logicalDpiX(), frame.logicalDpiY(),
        )
        crosses = cursor is not None and m._scrub_cursor_crosses_hud(rect, x+cursor*w)
        dpr = device.devicePixelRatioF()
        # Align the tile's origin to physical pixels so fractional DPR does not
        # move glyphs, rounded edges, or underlying trace pixels when copying.
        left, top = math.floor((rect.x()-2)*dpr), math.floor((rect.y()-2)*dpr)
        right, bottom = math.ceil((rect.right()+2)*dpr), math.ceil((rect.bottom()+2)*dpr)
        tile_rect = QRect(left, top, right-left, bottom-top)
        origin = QPointF(left/dpr, top/dpr)
        if crosses and self._draw_cross_hud(
                p, device, dpr, rect, origin, tile_rect, x, y, w, h):
            return
        m._draw_scrub_cursor(p, x, y, w, h, c["accent"])
        if different_dpi or crosses:
            m._draw_scrub_label(p, rect, m._visible_count(), c["accent"], c["surface"], c["text"])
            return
        key = (self._frame_key, m._hovered_channel, m.is_freeze_locked)
        if key != self._hud_key:
            self._layers.pop("hud", None)
            pixels = frame.copy(tile_rect)
            pixels.reinterpretAsFormat(_RGB32)
            tile = QPixmap.fromImage(pixels)
            q = self._painter(tile)
            q.translate(-origin)
            self._draw_hover(q, width, height)
            m._draw_scrub_label(q, rect, m._visible_count(), c["accent"], c["surface"], c["text"])
            q.end()
            self._layers["hud"] = tile
            self._hud_key = key
        p.drawPixmap(origin, self._layers["hud"])

    @staticmethod
    def _source_covered(raster, engine, source: QRect) -> bool:
        if not raster.rect().contains(source):
            return False
        clip = engine.systemClip()
        return clip.isEmpty() or QRegion(source).subtracted(clip).isEmpty()

    @staticmethod
    def _raster_pixels(image: QImage, *, writable: bool = False) -> np.ndarray:
        return np.ndarray(
            (image.height(), image.width()), dtype=np.uint32,
            buffer=image.bits() if writable else image.constBits(),
            strides=(image.bytesPerLine(), 4),
        )

    def _clear_cross_hud(self) -> None:
        if self._cross_hud_key is not None:
            for name in _CROSS_HUD_LAYERS:
                del self._layers[name]
            self._cross_hud_key = None
        self._cross_hud_seen = None

    def _draw_cross_hud(self, p, device, dpr, rect, origin, tile, x, y, w, h):
        m, c = self.monitor, self.colors
        engine = p.paintEngine()
        raster = engine.paintDevice()
        transform = p.deviceTransform()
        if (not isinstance(raster, QImage)
                or raster.format() not in _RASTER_FORMATS
                or p.hasClipping() or p.opacity() != 1.
                or p.testRenderHint(QPainter.RenderHint.Antialiasing)
                or p.backgroundMode() != Qt.BGMode.TransparentMode
                or p.compositionMode() != _SOURCE_OVER
                or not self._pixel_aligned(transform, dpr)):
            return False
        source = tile.translated(int(transform.dx()), int(transform.dy()))
        if not self._source_covered(raster, engine, source):
            return False
        key = (self._frame_key, m._hovered_channel, m.is_freeze_locked,
               raster.format(), device.devType(),
               device.logicalDpiX(), device.logicalDpiY(), p.font(),
               p.layoutDirection(), p.renderHints())
        if key != self._cross_hud_key:
            # Draw directly on the first crossing of a new frame. A moving
            # pan builds a new frame every time and would never reuse the tiles.
            if self._cross_hud_seen != key:
                self._clear_cross_hud()
                self._cross_hud_seen = key
                return False
            reserve_hud = self._hud_reserve_bytes(dpr)
            if (self.stats()["cache_bytes"] + 3*source.width()*source.height()*4 + reserve_hud
                    > self.cache_limit_bytes):
                return False

            def label():
                m._draw_scrub_label(
                    p, rect, m._visible_count(), c["accent"], c["surface"], c["text"],
                )

            # Build two opaque versions with the actual device's glyph rasterizer.
            original = raster.copy(source)
            original.setDevicePixelRatio(dpr)
            label()
            without_guide = raster.copy(source)
            p.drawImage(origin, original)
            guide = m._scrub_cursor_color(c["accent"])
            p.fillRect(QRectF(origin.x(), origin.y(), tile.width()/dpr, tile.height()/dpr), guide)
            label()
            with_guide = raster.copy(source)
            p.drawImage(origin, original)
            self._layers.update({
                "hud-clear": without_guide, "hud-guide": with_guide, "hud-mixed": original,
            })
            self._cross_hud_key = key

        # The guide is an aliased dashed vertical line: each changed pixel gets
        # the same guide blend. Use the real stroke for subpixel x and dash/cap coverage.
        middle = (x + m._scrub_cursor_frac*w)*dpr - tile.x()
        margin = math.ceil(m._scrub_cursor_width*dpr/2) + 2
        first = min(tile.width(), max(0, math.floor(middle)-margin))
        last = max(0, min(tile.width(), math.ceil(middle)+margin))
        rows = slice(source.top(), source.bottom()+1)
        columns = slice(source.left()+first, source.left()+last)
        actual = self._raster_pixels(raster)[rows, columns]
        before = actual.copy()
        m._draw_scrub_cursor(p, x, y, w, h, c["accent"])
        mixed = self._layers["hud-mixed"]
        output = self._raster_pixels(mixed, writable=True)
        np.copyto(output, self._raster_pixels(self._layers["hud-clear"]))
        tinted = self._raster_pixels(self._layers["hud-guide"])
        np.copyto(output[:, first:last], tinted[:, first:last], where=actual != before)
        p.drawImage(origin, mixed)
        return True
