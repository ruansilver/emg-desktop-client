"""Latest-frame camera preview with aspect-fitted stage, hand tracking, and discrete cues."""

from __future__ import annotations

from collections import OrderedDict, deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QImageReader,
    QMovie,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import QPushButton, QWidget

from emg_client.contracts.ipc import SharedMemoryPreviewHeader
from emg_client.gui.theme import get_theme_tokens
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.vision.contracts import HAND_LANDMARK_COUNT, HandLandmarkFrame
from emg_client.vision.gesture_state_machine import DiscretePhase, DiscreteUiSnapshot
from emg_client.vision.quality import CaptureQualityState

_LANDMARK_MAX_AGE_NS = 150_000_000
_FPS_WINDOW_NS = 1_000_000_000
_FPS_STALL_TIMEOUT_NS = 2_000_000_000
_SKELETON = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (5, 9, 10, 11, 12),
    (9, 13, 14, 15, 16),
    (13, 17, 18, 19, 20),
    (0, 17),
)
_DIRECTIONS = {"左": (-1, 0), "右": (1, 0), "前": (0, -1), "后": (0, 1)}
_SCRIM = QColor(16, 24, 34, 225)
_TEXT = QColor("#F4F8FB")
_MUTED = QColor("#C9D6DF")
_POSITIVE = QColor("#67D8A1")
_WARNING = QColor("#F5C15C")
_ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter
_ALIGN_LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


def _fraction(value: float) -> float:
    return min(1.0, max(0.0, value))


def _aspect_fit(size: QSize, bounds: QRectF) -> QRectF:
    scaled = size.scaled(bounds.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio)
    result = QRectF(0, 0, scaled.width(), scaled.height())
    result.moveCenter(bounds.center())
    return result


class CameraMonitor(QWidget):
    """Display one frame at a time and drive trial countdowns from P3's monotonic clock."""

    aspect_changed = Signal(float)
    frame_dimensions_changed = Signal(int, int)
    frame_painted = Signal(int, float)
    fps_updated = Signal(float)
    mode_changed = Signal(str)
    retry_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(228, 150)
        self.setAccessibleName("摄像头实时监视")
        self.setObjectName("cameraMonitor")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

        self._theme = "light"
        self._display_visible = True
        self._pixels: np.ndarray | None = None
        self._image = QImage()
        self._scaled_image = QImage()
        self._preview_cache_key: tuple | None = None
        self._preview_cache_bytes = 0
        self.preview_cache_rebuilds = 0
        self.preview_cache_releases = 0
        self._header: SharedMemoryPreviewHeader | None = None
        self._landmarks: HandLandmarkFrame | None = None
        self._mode = "continuous"
        self._session_started_mono_ns = 0
        self._snapshot: dict | None = None
        self._asset_key: tuple | None = None
        self._asset = QImage()
        self._asset_cache: OrderedDict[tuple[str, int, int], QImage] = OrderedDict()
        self._asset_metadata_cache: OrderedDict[str, tuple[QSize, bytes]] = OrderedDict()
        self.asset_cache_evictions = 0
        self.asset_metadata_cache_evictions = 0
        self._movie: QMovie | None = None
        self._expected_aspect = 16.0 / 9.0
        self._camera_state = "preloading"
        self._camera_message = "正在初始化摄像头预览…"
        self.last_image_rect = QRectF()

        self._clock = QTimer(self)
        self._clock.setInterval(33)
        self._clock.timeout.connect(self._request_update)
        self._landmark_expiry = QTimer(self)
        self._landmark_expiry.setSingleShot(True)
        self._landmark_expiry.timeout.connect(self._request_update)

        self.retry_button = QPushButton("重试预览", self)
        self.retry_button.setProperty("role", "accent")
        self.retry_button.clicked.connect(self.retry_requested)
        self.retry_button.hide()

        self.last_painted_seq = 0
        self.last_paint_latency_ms: float | None = None
        self.last_painted_frame_id: int | None = None
        self.painted_frames = 0
        self._capture_resolution: tuple[int, int] = (1920, 1080)
        self._preview_resolution: tuple[int, int] | None = None
        self._frame_times_ns: deque[int] = deque()
        self._last_frame_arrival_ns: int = 0
        self._last_emitted_fps: float = -1.0
        self._fps_stall_timer = QTimer(self)
        self._fps_stall_timer.setInterval(250)
        self._fps_stall_timer.timeout.connect(self._check_fps_stall)
        self._fps_stall_timer.start()

    @property
    def frame_aspect_ratio(self) -> float:
        if not self._image.isNull() and self._image.height() > 0:
            return self._image.width() / self._image.height()
        return self._expected_aspect

    @property
    def camera_state(self) -> str:
        return self._camera_state

    @property
    def display_visible(self) -> bool:
        return self._display_visible

    @property
    def preview_cache_bytes(self) -> int:
        return self._preview_cache_bytes

    def set_display_visible(self, visible: bool) -> None:
        """Pause visual timers while hidden while retaining the latest model state."""
        visible = bool(visible)
        if visible == self._display_visible:
            return
        self._display_visible = visible
        if not visible:
            self._clock.stop()
            self._landmark_expiry.stop()
            if self._movie is not None:
                self._movie.stop()
            return
        self._refresh_cue()
        self._arm_landmark_expiry()
        if self._movie is not None and not self._movie.state() == QMovie.MovieState.Running:
            self._movie.start()
        self._request_update()

    def set_expected_resolution(self, width: int, height: int) -> None:
        if width > 0 and height > 0:
            self._capture_resolution = (int(width), int(height))
            aspect = width / height
            if abs(aspect - self._expected_aspect) > 1e-3:
                self._expected_aspect = aspect
                if self._image.isNull():
                    self.aspect_changed.emit(self._expected_aspect)

    @property
    def capture_resolution(self) -> tuple[int, int]:
        return self._capture_resolution

    @property
    def preview_resolution(self) -> tuple[int, int] | None:
        return self._preview_resolution

    def current_fps(self, now_ns: int | None = None) -> float:
        """MON-07: Host-monotonic rolling FPS; drops to 0.0 FPS after >2.0 s without frames."""
        now = host_monotonic_ns() if now_ns is None else int(now_ns)
        stalled = (now - self._last_frame_arrival_ns) > _FPS_STALL_TIMEOUT_NS
        if self._last_frame_arrival_ns <= 0 or stalled:
            self._frame_times_ns.clear()
            return 0.0
        cutoff = now - _FPS_WINDOW_NS
        while self._frame_times_ns and self._frame_times_ns[0] < cutoff:
            self._frame_times_ns.popleft()
        count = len(self._frame_times_ns)
        if count <= 1:
            return 0.0 if stalled else float(count)
        span_s = max(0.05, (self._frame_times_ns[-1] - self._frame_times_ns[0]) / 1e9)
        return (count - 1) / span_s

    def _check_fps_stall(self) -> None:
        fps = self.current_fps()
        if abs(fps - self._last_emitted_fps) >= 0.05:
            self._last_emitted_fps = fps
            self.fps_updated.emit(fps)

    def set_camera_state(self, state: str, message: str = "") -> None:
        self._camera_state = state
        default_messages = {
            "preloading": "正在初始化摄像头预览…",
            "waiting_frame": "等待摄像头首帧画面…",
            "ready": "摄像头预览已就绪",
            "streaming": "正在采集视觉数据",
            "unavailable": "未检测到可用摄像头或设备被占用",
            "error": "摄像头预览加载失败",
        }
        self._camera_message = message or default_messages.get(state, "")
        show_retry = self._image.isNull() and state in {"unavailable", "error"}
        self.retry_button.setVisible(show_retry)
        if show_retry:
            self._position_retry_button()
        self._request_update()

    def diagnostic_summary(self) -> str:
        if self._header is None or self.last_painted_frame_id is None:
            return "尚未接收帧"
        latency = (
            f"{self.last_paint_latency_ms:.1f} ms"
            if self.last_paint_latency_ms is not None
            else "—"
        )
        cap_w, cap_h = self._capture_resolution
        prev_w, prev_h = self._preview_resolution or (self._header.width, self._header.height)
        return (
            f"帧 #{self.last_painted_frame_id} · 采集 {cap_w}×{cap_h} / 预览 {prev_w}×{prev_h} · "
            f"{self.current_fps():.1f} FPS · 采帧打戳→绘制完成预览延迟 {latency}"
        )

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._invalidate_preview_cache()
        if self.retry_button.isVisible():
            self._position_retry_button()

    def _position_retry_button(self) -> None:
        hint = self.retry_button.sizeHint()
        bw = max(96, hint.width())
        bh = max(30, hint.height())
        self.retry_button.setGeometry(
            max(8, (self.width() - bw) // 2),
            min(self.height() - bh - 12, self.height() // 2 + 24),
            bw,
            bh,
        )

    def set_mode(self, mode: str) -> None:
        if mode != self._mode:
            self._mode = mode
            self._refresh_cue()
            self.mode_changed.emit(mode)
            self._request_update()

    def set_session_started(self, timestamp_mono_ns: int) -> None:
        self._session_started_mono_ns = int(timestamp_mono_ns)
        self._landmarks = None
        self._request_update()

    def set_theme(self, theme: str) -> None:
        next_theme = "dark" if theme == "dark" else "light"
        if next_theme != self._theme:
            self._theme = next_theme
            self._invalidate_preview_cache()
        self._request_update()

    def set_preview_frame(
        self, frame_rgb: np.ndarray, header: SharedMemoryPreviewHeader
    ) -> None:
        """Retain the RGB buffer returned by the preview reader until Qt finishes with it."""
        prev_aspect = self.frame_aspect_ratio
        prev_dims = (
            (self._header.width, self._header.height) if self._header is not None else None
        )
        pixels = np.ascontiguousarray(frame_rgb)
        self._image = QImage(
            pixels.data, header.width, header.height, pixels.strides[0],
            QImage.Format.Format_RGB888,
        )
        self._pixels = pixels
        self._header = header
        self._preview_resolution = (int(header.width), int(header.height))
        now_ns = host_monotonic_ns()
        self._last_frame_arrival_ns = now_ns
        self._frame_times_ns.append(now_ns)
        cutoff = now_ns - _FPS_WINDOW_NS
        while self._frame_times_ns and self._frame_times_ns[0] < cutoff:
            self._frame_times_ns.popleft()
        self._invalidate_preview_cache()
        if header.height > 0:
            self._expected_aspect = header.width / header.height
        self.retry_button.hide()
        if self._camera_state in {"preloading", "waiting_frame", "unavailable", "error"}:
            self._camera_state = "ready"
        if prev_dims != (header.width, header.height):
            self.frame_dimensions_changed.emit(header.width, header.height)
        if abs(self.frame_aspect_ratio - prev_aspect) > 1e-3:
            self.aspect_changed.emit(self.frame_aspect_ratio)
        self._request_update()

    def set_landmarks(self, frame: HandLandmarkFrame | None) -> None:
        self._landmarks = frame
        self._arm_landmark_expiry()
        self._request_update()

    def set_discrete_snapshot(self, snapshot: dict | DiscreteUiSnapshot | None) -> None:
        if isinstance(snapshot, DiscreteUiSnapshot):
            self._snapshot = snapshot.to_dict()
        else:
            self._snapshot = snapshot
        self._refresh_cue()
        self._request_update()

    def clear_preview(self) -> None:
        self._invalidate_preview_cache()
        self._image = QImage()
        self._pixels = None
        self._header = None
        self._landmarks = None
        self._session_started_mono_ns = 0
        self.last_image_rect = QRectF()
        self._landmark_expiry.stop()
        self.last_painted_seq = 0
        self.last_painted_frame_id = None
        self.last_paint_latency_ms = None
        self._preview_resolution = None
        self._frame_times_ns.clear()
        self._last_frame_arrival_ns = 0
        self._last_emitted_fps = -1.0
        self._request_update()

    def close_monitor(self) -> None:
        self.set_discrete_snapshot(None)
        self.clear_preview()

    def _refresh_cue(self) -> None:
        active = self._mode == "discrete" and self._snapshot and self._snapshot["phase"] in {
            DiscretePhase.START_PAUSE, DiscretePhase.PREPARE, DiscretePhase.ACTION_WINDOW,
            DiscretePhase.FAST_TRANSITION_HOLD,
        }
        if active and self._display_visible:
            if not self._clock.isActive():
                self._clock.start()
        else:
            self._clock.stop()
        snapshot = self._snapshot if active else None
        path = snapshot["asset_path"] if snapshot else None
        show_asset = (
            path and snapshot["phase"] != DiscretePhase.START_PAUSE
            and not snapshot["action_completed_check"]
        )
        key = (snapshot["current_trial_index"], path) if show_asset else None
        if key != self._asset_key:
            self._asset_key = key
            self._load_asset(path if show_asset else None)

    def _load_asset(self, path: str | None) -> None:
        if self._movie is not None:
            self._movie.stop()
            self._movie.deleteLater()
            self._movie = None
        self._asset = QImage()
        if not path:
            return
        resolved_path = str(Path(path).expanduser())
        metadata = self._asset_metadata_cache.pop(resolved_path, None)
        if metadata is None:
            reader = QImageReader(resolved_path)
            metadata = (reader.size(), reader.format())
            while len(self._asset_metadata_cache) >= 8:
                self._asset_metadata_cache.popitem(last=False)
                self.asset_metadata_cache_evictions += 1
        size, image_format = metadata
        self._asset_metadata_cache[resolved_path] = metadata
        if not size.isValid():
            return
        size.scale(QSize(144, 96), Qt.AspectRatioMode.KeepAspectRatio)
        if image_format == b"gif":
            movie = QMovie(resolved_path, parent=self)
            if movie.isValid():
                movie.setScaledSize(size)
                movie.frameChanged.connect(self._request_update)
                self._movie = movie
                if self._display_visible:
                    movie.start()
                return
            movie.deleteLater()
        cache_key = (resolved_path, size.width(), size.height())
        cached = self._asset_cache.pop(cache_key, None)
        if cached is not None:
            self._asset_cache[cache_key] = cached
            self._asset = cached
            return
        reader = QImageReader(resolved_path)
        reader.setScaledSize(size)
        self._asset = reader.read()
        if not self._asset.isNull():
            self._asset_cache[cache_key] = self._asset
            while len(self._asset_cache) > 8:
                self._asset_cache.popitem(last=False)
                self.asset_cache_evictions += 1

    def _fresh_landmarks(self, now_ns: int) -> HandLandmarkFrame | None:
        frame, header = self._landmarks, self._header
        if (
            frame is None or header is None
            or frame.t_host_mono_ns < self._session_started_mono_ns
            or frame.seq_num > header.seq_num
            or not 0 <= header.timestamp_mono_ns - frame.t_host_mono_ns <= _LANDMARK_MAX_AGE_NS
            or now_ns - frame.t_host_mono_ns >= _LANDMARK_MAX_AGE_NS
        ):
            return None
        return frame

    def _theme_tokens(self) -> dict[str, str]:
        return get_theme_tokens(self._theme)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        now_ns = host_monotonic_ns()
        tokens = self._theme_tokens()
        with QPainter(self) as painter:
            bounds = QRectF(self.rect())
            if self._image.isNull():
                self.last_image_rect = QRectF()
                self._draw_empty_state(painter, bounds, tokens)
            else:
                painter.fillRect(bounds, QColor(tokens["video_stage"]))
                image_rect = _aspect_fit(self._image.size(), bounds)
                self.last_image_rect = image_rect
                self._ensure_preview_cache(image_rect)
                painter.drawImage(image_rect, self._scaled_image)
                if self._mode == "continuous":
                    frame = self._fresh_landmarks(now_ns)
                    self._draw_tracking(painter, image_rect, frame)
            if self._mode == "discrete" and self._snapshot is not None:
                self._draw_guidance(painter, bounds, self._snapshot, now_ns)

        if self._header is not None and self._header.seq_num != self.last_painted_seq:
            # MON-08: compute capture-to-paint preview latency on the exact painted frame_id.
            frame_id = int(self._header.seq_num)
            latency_ms = max(
                0.0, (host_monotonic_ns() - self._header.timestamp_mono_ns) / 1_000_000
            )
            self.last_painted_seq = frame_id
            self.last_painted_frame_id = frame_id
            self.last_paint_latency_ms = latency_ms
            self.painted_frames += 1
            self.frame_painted.emit(frame_id, latency_ms)

    def _draw_empty_state(
        self, painter: QPainter, bounds: QRectF, tokens: dict[str, str]
    ) -> None:
        painter.fillRect(bounds, QColor(tokens["surface"]))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        card = bounds.adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(tokens["border_subtle"]), 1))
        painter.setBrush(QColor(tokens["surface_subtle"]))
        painter.drawRoundedRect(card, 12, 12)
        # Subtle viewfinder reticle so the aspect-fitted stage reads cleanly before frames arrive.
        pen_color = QColor(tokens["border"])
        painter.setPen(QPen(pen_color, 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inset = bounds.adjusted(14, 14, -14, -14)
        corner = min(18.0, inset.width() * 0.08, inset.height() * 0.08)
        for sx, sy, dx, dy in (
            (inset.left(), inset.top(), 1, 1),
            (inset.right(), inset.top(), -1, 1),
            (inset.left(), inset.bottom(), 1, -1),
            (inset.right(), inset.bottom(), -1, -1),
        ):
            painter.drawLine(QPointF(sx, sy), QPointF(sx + dx * corner, sy))
            painter.drawLine(QPointF(sx, sy), QPointF(sx, sy + dy * corner))

        title = {
            "preloading": "正在预加载摄像头预览",
            "waiting_frame": "等待摄像头首帧画面",
            "unavailable": "摄像头暂不可用",
            "error": "摄像头预览加载失败",
        }.get(self._camera_state, "等待摄像头画面")
        painter.setPen(
            QColor(tokens["danger"])
            if self._camera_state in {"unavailable", "error"}
            else QColor(tokens["text"])
        )
        painter.setFont(self._font(11, bold=True))
        title_rect = QRectF(24, bounds.center().y() - 32, bounds.width() - 48, 24)
        painter.drawText(title_rect, _ALIGN_CENTER, title)
        if self._camera_message:
            painter.setPen(QColor(tokens["muted"]))
            painter.setFont(self._font(9))
            msg_rect = QRectF(24, bounds.center().y() - 4, bounds.width() - 48, 28)
            painter.drawText(
                msg_rect, _ALIGN_CENTER, self._elide(painter, self._camera_message, msg_rect)
            )

    def _draw_tracking(
        self, painter: QPainter, image_rect: QRectF, frame: HandLandmarkFrame | None
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        badge_x = image_rect.left() + 10
        badge_y = image_rect.top() + 10
        if frame is None:
            return
        if frame.quality.state == CaptureQualityState.NO_HAND or not frame.hand_detected:
            self._badge(painter, QRectF(badge_x, badge_y, 102, 24), "未检测到手部", _MUTED)
            return

        tracked = frame.quality.state == CaptureQualityState.TRACKED
        status = "已追踪" if tracked else "追踪较弱"
        color = _POSITIVE if tracked else _WARNING
        self._badge(
            painter,
            QRectF(badge_x, badge_y, 108, 24),
            f"{status} {frame.quality.visible_points}/{HAND_LANDMARK_COUNT}",
            color,
        )
        coordinates = frame.norm_landmarks_xy
        if coordinates is None or coordinates.shape != (HAND_LANDMARK_COUNT, 2):
            return
        if not np.isfinite(coordinates).all():
            return
        points = [
            QPointF(
                image_rect.left() + x * image_rect.width(),
                image_rect.top() + y * image_rect.height(),
            )
            for x, y in coordinates
        ]
        painter.save()
        painter.setClipRect(image_rect)
        painter.setPen(QPen(color, 1.8))
        for chain in _SKELETON:
            painter.drawPolyline([points[index] for index in chain])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_TEXT)
        for point in points:
            painter.drawEllipse(point, 2.3, 2.3)
        painter.restore()

    def _badge(self, painter: QPainter, bounds: QRectF, text: str, color: QColor) -> None:
        self._card(painter, bounds, _SCRIM, 11)
        painter.setPen(color)
        painter.setFont(self._font(9, bold=True))
        painter.drawText(bounds, _ALIGN_CENTER, text)

    def _draw_guidance(
        self, painter: QPainter, bounds: QRectF, snapshot: dict, now_ns: int
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        phase = snapshot["phase"]
        if phase in {DiscretePhase.IDLE, DiscretePhase.COMPLETED}:
            if snapshot["session_completed"]:
                done = QRectF(0, 0, min(228, bounds.width() - 24), 32)
                done.moveCenter(bounds.center())
                self._badge(painter, done, snapshot["prompt_title"], _POSITIVE)
            return

        remaining, progress = self._countdown(snapshot, now_ns)
        trial = snapshot["current_trial"] or {}
        gesture = trial.get("gesture_name", "")
        success = snapshot["action_completed_check"]
        title = snapshot["prompt_title"]
        max_card_h = max(92.0, bounds.height() - 56.0)
        card = QRectF(0, 0, min(326.0, bounds.width() - 24), min(172.0, max_card_h))
        card.moveCenter(bounds.center() - QPointF(0, 12))
        if card.bottom() > bounds.bottom() - 42:
            card.moveBottom(bounds.bottom() - 42)
        self._card(painter, card, _SCRIM, 14)

        label = QRectF(card.left() + 14, card.top() + 7, card.width() - 62, 20)
        painter.setFont(self._font(9))
        painter.setPen(_MUTED)
        painter.drawText(label, _ALIGN_LEFT, "界面提示")
        ring = QRectF(card.right() - 45, card.top() + 9, 33, 33)
        self._draw_countdown_ring(painter, ring, remaining, progress)

        title_area = QRectF(card.left() + 13, card.bottom() - 45, card.width() - 26, 26)
        painter.setFont(self._font(14 if card.height() >= 135 else 12, bold=True))
        painter.setPen(_POSITIVE if success else _TEXT)
        painter.drawText(title_area, _ALIGN_CENTER, self._elide(painter, title, title_area))
        if trial and phase != DiscretePhase.START_PAUSE:
            trial_number = trial.get("trial_no", snapshot["current_trial_index"] + 1)
            detail = f"第 {trial_number}/{snapshot['total_trials']} 个手势"
            if success:
                detail += f"  {gesture}"
            area = QRectF(card.left() + 13, card.bottom() - 20, card.width() - 26, 17)
            painter.setFont(self._font(9))
            painter.setPen(_MUTED)
            painter.drawText(area, _ALIGN_CENTER, self._elide(painter, detail, area))

        if phase != DiscretePhase.START_PAUSE and not success:
            cue = QRectF(
                card.left() + 12,
                card.top() + 31,
                card.width() - 24,
                max(24.0, card.height() - 80),
            )
            self._draw_cue(painter, cue, gesture, now_ns)
        self._draw_motion_bar(painter, bounds, snapshot)

    @staticmethod
    def _countdown(snapshot: dict, now_ns: int) -> tuple[float, float]:
        remaining_ms = snapshot["countdown_remaining_ms"]
        initial_progress = _fraction(snapshot["phase_progress_ratio"])
        elapsed_ms = max(0, now_ns - snapshot["t_host_mono_ns"]) / 1_000_000
        remaining = max(0.0, remaining_ms - elapsed_ms)
        duration_ms = snapshot.get("phase_duration_ms")
        if duration_ms:
            progress = 1.0 - remaining / duration_ms
        elif remaining_ms > 0:
            progress = 1.0 - remaining / remaining_ms * (1.0 - initial_progress)
        else:
            progress = 1.0
        return remaining / 1000.0, _fraction(progress)

    def _draw_countdown_ring(
        self, painter: QPainter, bounds: QRectF, remaining: float, progress: float
    ) -> None:
        painter.setPen(QPen(QColor(201, 221, 230, 85), 2.4))
        painter.drawArc(bounds, 0, 360 * 16)
        painter.setPen(QPen(_POSITIVE, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(bounds, 90 * 16, -int(360 * 16 * (1 - progress)))
        painter.setPen(_TEXT)
        painter.setFont(self._font(9, bold=True))
        painter.drawText(bounds, _ALIGN_CENTER, f"{remaining:.1f}")

    def _draw_cue(self, painter: QPainter, bounds: QRectF, gesture: str, now_ns: int) -> None:
        image = self._movie.currentImage() if self._movie is not None else self._asset
        if not image.isNull():
            painter.drawImage(_aspect_fit(image.size(), bounds), image)
            return

        direction = _DIRECTIONS.get(gesture.strip().removeprefix("向"))
        if direction is None:
            return
        dx, dy = direction
        animation = (now_ns % 800_000_000) / 800_000_000
        axis = QPointF(dx, dy)
        side = QPointF(-dy, dx)
        center = bounds.center() + axis * (16 * animation - 8)
        tip = center + axis * 16
        elbow = tip - axis * 12
        painter.setPen(QPen(_POSITIVE, 3.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(center - axis * 17, tip)
        painter.drawLine(tip, elbow + side * 9)
        painter.drawLine(tip, elbow - side * 9)

    def _draw_motion_bar(self, painter: QPainter, bounds: QRectF, snapshot: dict) -> None:
        bar = QRectF(12, bounds.bottom() - 37, bounds.width() - 24, 25)
        self._card(painter, bar, QColor(13, 49, 35, 234), 12)
        fill = QRectF(bar)
        fill.setWidth(bar.width() * _fraction(snapshot["motion_progress_ratio"]))
        if fill.width() > 0:
            self._card(painter, fill, QColor(33, 131, 77, 235), 12)
        painter.setPen(_TEXT)
        painter.setFont(self._font(9, bold=True))
        evidence = snapshot.get("motion_evidence_state", "idle")
        label = {
            "candidate": "确认动作中",
            "confirmed": "已确认运动",
            "settling": "确认停稳中",
            "latched": "动作完成",
        }.get(evidence, "运动检测")
        painter.drawText(bar.adjusted(9, 0, -9, 0), _ALIGN_LEFT, label)
        unit = "图像/s" if snapshot.get("motion_metric_unit") == "image/s" else "m/s"
        text = f"{snapshot['motion_velocity_m_s']:.3f} {unit}"
        painter.drawText(
            bar.adjusted(9, 0, -9, 0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            text,
        )

    def _font(self, point_size: int, *, bold: bool = False) -> QFont:
        font = self.font()
        font.setPointSize(point_size)
        font.setBold(bold)
        return font

    def _request_update(self) -> None:
        if self._display_visible:
            self.update()

    def _arm_landmark_expiry(self) -> None:
        self._landmark_expiry.stop()
        if not self._display_visible or self._landmarks is None:
            return
        expires_ns = self._landmarks.t_host_mono_ns + _LANDMARK_MAX_AGE_NS
        remaining_ns = expires_ns - host_monotonic_ns()
        if remaining_ns > 0:
            self._landmark_expiry.start(1 + remaining_ns // 1_000_000)

    def _invalidate_preview_cache(self) -> None:
        if not self._scaled_image.isNull():
            self.preview_cache_releases += 1
        self._scaled_image = QImage()
        self._preview_cache_key = None
        self._preview_cache_bytes = 0

    def _ensure_preview_cache(self, image_rect: QRectF) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        target_w = max(1, round(image_rect.width() * dpr))
        target_h = max(1, round(image_rect.height() * dpr))
        key = (
            self._header.width if self._header is not None else 0,
            self._header.height if self._header is not None else 0,
            target_w,
            target_h,
            round(dpr * 100),
            self._theme,
        )
        if key == self._preview_cache_key and not self._scaled_image.isNull():
            return
        self._invalidate_preview_cache()
        self._scaled_image = self._image.scaled(
            QSize(target_w, target_h),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._scaled_image.setDevicePixelRatio(dpr)
        self._preview_cache_key = key
        self._preview_cache_bytes = self._scaled_image.sizeInBytes()
        self.preview_cache_rebuilds += 1

    @staticmethod
    def _elide(painter: QPainter, text: str, bounds: QRectF) -> str:
        width = int(bounds.width())
        return painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width)

    @staticmethod
    def _card(painter: QPainter, bounds: QRectF, color: QColor, radius: float) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(bounds, radius, radius)


class CameraViewportStage(QWidget):
    """Host widget that sizes CameraMonitor strictly to the live frame's aspect ratio."""

    def __init__(self, monitor: CameraMonitor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.monitor = monitor
        self.monitor.setParent(self)
        self._focus_mode = False
        self.monitor.aspect_changed.connect(lambda _ratio: self._relayout_child())

    def set_focus_mode(self, focused: bool) -> None:
        self._focus_mode = focused
        self._relayout_child()

    def target_height_for_width(self, width: int, max_height: int) -> int:
        aspect = max(0.25, self.monitor.frame_aspect_ratio)
        ideal = round(max(1, width) / aspect)
        return max(150, min(max_height, ideal))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._relayout_child()

    def _relayout_child(self) -> None:
        w = max(1, self.width())
        h = max(1, self.height())
        aspect = max(0.25, self.monitor.frame_aspect_ratio)
        fit_w = w
        fit_h = round(w / aspect)
        if fit_h > h:
            fit_h = h
            fit_w = min(w, round(h * aspect))
        x = (w - fit_w) // 2
        y = (h - fit_h) // 2 if self._focus_mode else 0
        self.monitor.setGeometry(QRect(x, y, fit_w, fit_h))


__all__ = ["CameraMonitor", "CameraViewportStage"]
