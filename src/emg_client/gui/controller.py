"""Drive the acquisition workers from the desktop workbench."""

from __future__ import annotations

import json
import logging
import math
import queue
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PySide6.QtCore import QIODevice, QObject, QSaveFile, Qt, QTimer, Signal
from PySide6.QtWidgets import QMessageBox

from emg_client.config.models import EmgConfig
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import SessionParticipants, StatusEvent
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.emg.contracts import ble_rate_error
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.components.emg_quality import REPEATED_WARMUP, WAITING_FOR_OUTPUT
from emg_client.gui.preview_bridge import CameraPreviewBridge
from emg_client.platform_adapters.base import normalize_ble_device_id
from emg_client.platform_adapters.clock import host_monotonic_ns
from emg_client.platform_adapters.registry import get_platform_bundle
from emg_client.processes.supervisor import ProcessSupervisor
from emg_client.storage.upload_eligibility import evaluate_upload_eligibility
from emg_client.vision.contracts import HandLandmarkFrame
from emg_client.vision.gesture_state_machine import DiscretePhase

_LOG = logging.getLogger(__name__)


_DISCRETE_ACTIVE_PHASES = frozenset({
    DiscretePhase.START_PAUSE,
    DiscretePhase.PREPARE,
    DiscretePhase.ACTION_WINDOW,
    DiscretePhase.FAST_TRANSITION_HOLD,
    DiscretePhase.START_PAUSE.value,
    DiscretePhase.PREPARE.value,
    DiscretePhase.ACTION_WINDOW.value,
    DiscretePhase.FAST_TRANSITION_HOLD.value,
})
_DISCRETE_PHASE_LABELS = {
    DiscretePhase.IDLE: "待机",
    DiscretePhase.START_PAUSE: "开始停顿",
    DiscretePhase.PREPARE: "准备动作",
    DiscretePhase.ACTION_WINDOW: "动作采集窗",
    DiscretePhase.FAST_TRANSITION_HOLD: "动作完成过渡",
    DiscretePhase.COMPLETED: "离散试次已完成",
}
_MOTION_UPDATE_INTERVAL_NS = 100_000_000  # 10 Hz (MON-09)


def _format_duration_clock(elapsed_sec: int, *, force_hours: bool = False) -> str:
    total = max(0, int(elapsed_sec))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if force_hours or hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _device_losses(
    stop: dict[str, Any], missing: int | None,
) -> tuple[int | None, int | None, int | None, int | None, int | None]:
    """Attribute only gaps before the write queue and inside the recorded slot interval."""
    unknown = (None, None, None, None, None)
    if missing is None:
        return unknown
    # MARK does not freeze sampling. A later GET_STATS can include resumed preview.
    for key, boundary in (
        ("device_stats_start", stop.get("mark_start_slot", 0)),
        ("device_stats_end", stop.get("mark_end_slot", stop.get("end_slot"))),
    ):
        snapshot = stop.get(key)
        if snapshot and (
            snapshot.get("stream_id") != stop.get("stream_id")
            or (snapshot.get("page0") or {}).get("total_sched_slots") != boundary
        ):
            return unknown

    missed = _count(stop.get("delta_missed"))
    ring = _count(stop.get("delta_ring_drop"))
    spi = _count(stop.get("delta_spi_err"))
    tx = _count(stop.get("delta_tx_drop"))
    losses = (missed, ring, spi, tx)
    known = sum(n for n in losses if n is not None)
    if known > missing:
        return unknown
    remainder = missing - known
    return (*losses, remainder if not remainder or None not in losses else None)


def _retained_directory(storage: dict[str, Any]) -> str:
    # A failed rename or recovery write can leave P4 with a path that no longer exists.
    for key in ("recovery_path", "partial_dir", "preserved_path"):
        candidate = storage.get(key)
        if candidate:
            try:
                if Path(candidate).is_dir():
                    return str(candidate)
            except (OSError, ValueError, TypeError):
                _LOG.warning("Could not confirm retained directory %r", candidate, exc_info=True)
    return ""


def build_session_stop_summary(
    *,
    session: dict[str, Any],
    emg_stop: dict[str, Any],
    vision_stop: dict[str, Any],
    storage_payload: dict[str, Any] | None,
    save_failed: bool,
    save_error: str = "",
) -> dict[str, Any]:
    """Assemble structured post-stop quality summary and guardrail popup decision (07 §3.3)."""
    sid = session.get("session_id") or emg_stop.get("session_id")
    if sid and emg_stop.get("session_id", sid) != sid:
        emg_stop = {}
    if sid and vision_stop.get("session_id", sid) != sid:
        vision_stop = {}
    mode = str(session.get("collection_mode") or emg_stop.get("collection_mode") or "continuous")
    hw_hz = max(1, int(emg_stop.get("sample_rate_hz") or session.get("sample_rate_hz") or 1000))
    resampling = emg_stop.get("resampling_quality") or {}
    reorder = emg_stop.get("reorder_quality") or {}
    stop = (emg_stop.get("quality_metrics") or {}).get("stop_command") or {}
    writes = emg_stop.get("session_write_accounting") or {}
    enqueued_raw = _count(writes.get("raw_enqueued"))
    raw_write_drops = int(writes.get("raw_write_drops", 0))
    std_write_drops = int(writes.get("std_write_drops", 0))
    total_write_drops = raw_write_drops + std_write_drops
    received_raw = _count(reorder.get("emitted_samples", resampling.get("raw_samples_received")))

    # Only the terminal bundle count excludes pending buffers and previous sessions.
    storage = storage_payload or {}
    bundle_summary = storage.get("bundle_summary") or {}
    if sid and storage.get("session_id", sid) != sid:
        storage = {}
        bundle_summary = {}
    save_failed = save_failed or bool(storage.get("save_failed"))
    if (
        save_failed or storage.get("session_active")
        or (sid and bundle_summary.get("session_id", storage.get("session_id")) != sid)
        or (sid and any(
            (bundle_summary.get(key) or {}).get("session_id", sid) != sid
            for key in ("manifest", "quality")
        ))
    ):
        bundle_summary = {}
    written_raw = _count(bundle_summary.get("emg_raw_rows"))
    effective_raw_sec = written_raw / hw_hz if written_raw is not None else None
    zip_path = str(bundle_summary.get("zip_path") or "")
    local_path = zip_path or (_retained_directory(storage) if save_failed else "")

    # Use the published metadata, including the event closure and the actual ZIP size.
    # Older stop receipts without metadata can only attest to observed producer sources.
    manifest = {"schema_version": "1.2", "mode": mode, **(bundle_summary.get("manifest") or {})}
    quality = bundle_summary.get("quality") or {}
    if "manifest" not in bundle_summary and "quality" not in bundle_summary:
        manifest.update(
            emg_source_kind=emg_stop.get("source_kind"),
            vision_source_kind=vision_stop.get("source_kind"),
            tail_integrity=emg_stop.get("tail_integrity") or storage.get("tail_integrity"),
            recording_duration_sec=emg_stop.get(
                "recording_duration_sec", storage.get("recording_duration_sec"),
            ),
        )
    duration = manifest.get("recording_duration_sec")
    if duration is None:
        duration = quality.get("recording_duration_sec", storage.get("recording_duration_sec"))
    wall_duration_sec = (
        float(duration) if type(duration) in (int, float) and math.isfinite(duration)
        and duration >= 0 else None
    )
    duration_text = f"{wall_duration_sec} s" if wall_duration_sec is not None else "未知"
    stable_usable_sec = float(resampling.get("stable_usable_seconds", 0.0) or 0.0)
    repeated_warmup_no_stable = bool(resampling.get("repeated_warmup_no_stable", False))
    disconnect_count = int(emg_stop.get("disconnect_count", 0) or 0)
    disconnect_duration_sec = float(resampling.get("dropout_total_duration_s", 0.0) or 0.0)
    tail_evidence = manifest.get("tail_integrity") or quality.get("tail_integrity")
    # A published 1.2 ZIP must attest to its tail. Before publication the stop
    # counters can still be shown while the storage verdict is pending.
    tail_integrity = str(tail_evidence or ("unknown" if zip_path else "pending")).strip().lower()
    tail_reason = str(emg_stop.get("tail_integrity_reason") or "")

    planned_slots = _count(stop.get("planned_slots_s"))
    start = _count(stop.get("mark_start_slot", 0))
    end = _count(stop.get("mark_end_slot", stop.get("end_slot")))
    if (
        disconnect_count or tail_integrity not in ("verified", "pending")
        or (end is not None and (start is None or end - start != planned_slots))
        or (planned_slots is not None and max(received_raw or 0, written_raw or 0) > planned_slots)
    ):
        planned_slots = None

    # S-W is the saved deficit. Only S-U can be attributed to the device or link.
    missing_slots = (
        planned_slots - written_raw
        if planned_slots is not None and written_raw is not None else None
    )
    raw_gap_ratio = (
        missing_slots / planned_slots if planned_slots and missing_slots is not None else None
    )
    upstream_gap = (
        planned_slots - received_raw
        if planned_slots is not None and received_raw is not None else None
    )
    dev_missed, dev_ring_drop, spi_errors, tx_drops, air_unknown = _device_losses(
        stop, upstream_gap,
    )

    eligibility_ok = False
    if save_failed:
        save_error = save_error or str(storage.get("error") or "")
        if local_path:
            save_message = "实验包未生成，无法上传。"
            eligibility_reason = "实验包未生成。"
        else:
            save_message = "保存失败。尚未确认文件是否保留。"
            eligibility_reason = "保存失败，无法上传。"
        if storage.get("error_code") == "insufficient_disk_space":
            save_message += "磁盘空间不足，请检查可用空间。"
    elif not zip_path:
        save_message = "尚未确认本场保存结果，暂时无法上传。"
        eligibility_reason = save_message
    else:
        elig = evaluate_upload_eligibility(manifest, quality, bundle_summary.get("zip_size_bytes"))
        eligibility_ok = elig.eligible
        eligibility_reason = elig.user_message
        save_message = f"已保存在本机。{eligibility_reason}"

    # Vision / discrete trial summary
    vision_diag = vision_stop.get("diagnostics") or {}
    complete_trials = int(
        vision_diag.get("detected_trials", vision_stop.get("detected_trials", 0)) or 0
    )
    truncated_trials = int(
        vision_diag.get("truncated_trials", vision_stop.get("truncated_trials", 0)) or 0
    )
    valid_pose_ratio = vision_diag.get("valid_pose_ratio")

    # Without device boundaries (e.g. Mock), retain the reorder gap warning for
    # the observed span only. This is neither a device plan nor a storage count.
    observed_missing = _count(reorder.get("confirmed_missing_slots"))
    observed_gap_ratio = None
    if not stop and not disconnect_count and received_raw is not None and observed_missing:
        observed_gap_ratio = observed_missing / (received_raw + observed_missing)
    should_popup = bool(
        save_failed
        or tail_integrity == "unknown"
        or (raw_gap_ratio is not None and raw_gap_ratio > 0.02)
        or (observed_gap_ratio is not None and observed_gap_ratio > 0.02)
        or total_write_drops > 0
    )

    def display(count: int | None) -> str:
        return "未知" if count is None else str(count)

    if written_raw is None:
        write_status = "待结算" if storage_payload is None and not save_failed else "未知"
        coverage = "已写入点数待确认" if write_status == "待结算" else "已写入点数未知"
    else:
        write_status = "已确认"
        coverage = f"已写入 {written_raw}"
        if planned_slots is not None:
            coverage += f"/{planned_slots}"
        coverage += " 点"
        if raw_gap_ratio is not None:
            coverage += f"，缺少 {missing_slots} 点（{raw_gap_ratio:.2%}）"
        coverage += f" · 有效 {effective_raw_sec:.2f} s"
    gap = (
        f"{missing_slots}/{planned_slots} 槽（{raw_gap_ratio:.2%}）"
        if raw_gap_ratio is not None else "未知"
    )
    mode_name = {"continuous": "连续采集", "discrete": "离散采集", "emg_only": "仅采集肌电"}.get(
        mode, "未知模式",
    )
    lines = [
        save_message + (f"文件保留在“{local_path}”。" if save_failed and local_path else ""),
        f"采集模式：{mode_name} · 硬件 {hw_hz} Hz · 墙钟时长 {duration_text}",
        f"计划 {display(planned_slots)} 槽 · 唯一接收 {display(received_raw)} 点"
        f" · 入队 {display(enqueued_raw)} 点 · {coverage}",
        f"原始缺口：{gap} · 设备漏扫 {display(dev_missed)} / 队满 {display(dev_ring_drop)}"
        f" / 空口未知差额 {display(air_unknown)}",
        f"设备 SPI 错误 {display(spi_errors)} 槽 / 发送丢弃 {display(tx_drops)} 槽",
        f"写队列丢样：原始 {raw_write_drops} 点 / 标准 {std_write_drops} 行",
        f"标准流 ≥200 ms 稳定片段累计：{stable_usable_sec:.2f} s"
        + (f"（{REPEATED_WARMUP}）" if repeated_warmup_no_stable else ""),
    ]
    if observed_gap_ratio is not None:
        lines.append(f"已观测区间缺槽 {observed_missing} 槽（{observed_gap_ratio:.2%}）")
    if disconnect_count > 0:
        lines.append(
            f"断连记录：断连 {disconnect_count} 次"
            f"（累计断连/空白约 {disconnect_duration_sec:.2f} s）"
        )
    if mode == "discrete":
        lines.append(f"离散试次：完整检测 {complete_trials} 次 / 截断审计 {truncated_trials} 次")
    elif mode == "continuous" and valid_pose_ratio is not None:
        lines.append(f"连续有效姿态覆盖率：{float(valid_pose_ratio) * 100.0:.1f}%")
    lines.append("末尾数据：" + ("完整性已核实" if tail_integrity == "verified" else "完整性未知"))
    if zip_path:
        lines.append(f"本地路径：{zip_path}")

    one_line = (
        f"{save_message} {mode_name} · {coverage} · 墙钟 {duration_text} · "
        + ("" if raw_gap_ratio is not None else "缺口未知 · ")
        + f"写队列丢样 {raw_write_drops}/{std_write_drops} · "
        f"稳定段 {stable_usable_sec:.1f}s"
        + ("（反复预热无稳定输出）" if repeated_warmup_no_stable else "")
        + (f" · 断连 {disconnect_count} 次" if disconnect_count else "")
    )
    return {
        "mode": mode,
        "effective_raw_sec": effective_raw_sec,
        "wall_duration_sec": wall_duration_sec,
        "received_raw_samples": received_raw,
        "enqueued_raw_samples": enqueued_raw,
        "written_raw_samples": written_raw,
        "write_status": write_status,
        "device_missed_slots": dev_missed,
        "device_ring_overflow_drops": dev_ring_drop,
        "device_spi_errors": spi_errors,
        "device_tx_drops": tx_drops,
        "air_unknown_slots": air_unknown,
        "missing_slots": missing_slots,
        "planned_slots": planned_slots,
        "raw_gap_ratio": raw_gap_ratio,
        "observed_gap_ratio": observed_gap_ratio,
        "raw_write_drops": raw_write_drops,
        "std_write_drops": std_write_drops,
        "total_write_drops": total_write_drops,
        "stable_usable_sec": stable_usable_sec,
        "repeated_warmup_no_stable": repeated_warmup_no_stable,
        "disconnect_count": disconnect_count,
        "tail_integrity": tail_integrity,
        "tail_integrity_reason": tail_reason,
        "local_path": local_path,
        "save_message": save_message,
        "save_failed": save_failed,
        "save_error": save_error,
        "save_error_code": storage.get("error_code"),
        "upload_eligible": eligibility_ok,
        "upload_reason": eligibility_reason,
        "should_popup": should_popup,
        "one_line": one_line,
        "detail_text": "\n".join(lines),
    }


def _save_settings(path: Path, snapshot: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n").encode()
    output = QSaveFile(str(path))
    if not output.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())
    if output.write(content) != len(content) or not output.commit():
        raise OSError(output.errorString())


class WorkbenchController(QObject):
    """Translate UI actions to nonblocking IPC and consume worker acknowledgements."""

    status_received = Signal(object)

    def __init__(
        self,
        window: EmgMainWindow,
        supervisor: ProcessSupervisor,
        settings_path: Path | None,
        *,
        prepare_camera_on_start: bool = True,
        prepare_emg_on_start: bool = True,
        clock_fn: Callable[[], float] | None = None,
        low_arrival_confirmer: Callable[[float, float, int], bool] | None = None,
        stop_summary_presenter: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        super().__init__(window)
        self.window = window
        self.config = window.config
        self.supervisor = supervisor
        self.settings_path = settings_path
        self._clock_fn = clock_fn or time.monotonic
        self._low_arrival_confirmer = low_arrival_confirmer
        self._stop_summary_presenter = stop_summary_presenter
        self.supervisor.enable_gui_streams = True
        self._preview_bridge = CameraPreviewBridge(self)
        self._preview_bridge.frame_ready.connect(self._show_preview_frame)
        self._preview_bridge.read_failed.connect(
            lambda error: _LOG.debug("Camera preview read failed: %s", error)
        )
        self._background = ThreadPoolExecutor(max_workers=2, thread_name_prefix="emg-workbench")
        self._startup: Future | None = None
        self._shutdown: Future | None = None
        self._camera_scan: Future | None = None
        self._settings_write: Future | None = None
        self._settings_dirty = False
        self._motion_defaults = self.config.discrete.motion_settings()
        self._motion_defaults_saved = dict(self._motion_defaults)
        self._settings_snapshot_motion: dict | None = None
        self._motion_save_pending = False
        self._motion_save_inflight = False
        self._motion_request: str | None = None
        self._motion_sent: dict | None = None
        self._ready = False
        self._prepare_camera_on_start = prepare_camera_on_start
        self._prepare_emg_on_start = prepare_emg_on_start
        self._camera_request: str | None = None
        self._camera_pending = False
        self._camera_ready = False
        self._emg_preview_active = False
        self._emg_preview_request: str | None = None
        self._rate_notice = ""
        self._ble_status_ns = 0
        self._ble_notice = ""
        self._emg_preview_pending = False
        self._emg_manually_disconnected = False
        self._p2_session_started = False
        self._ble_scan_request: str | None = None
        self._connect_after_scan: dict | None = None
        self._failed_roles: set[Role] = set()
        self._closing = False
        self._state = "idle"
        self._stop_stage = ""
        self._session: dict[str, Any] = {}
        self._session_participants = SessionParticipants.for_mode(self.config.collection_mode)
        self._session_clock = 0.0
        self._session_disconnect_count = 0
        self._session_tail_integrity = "verified"
        self.last_stop_summary: dict[str, Any] | None = None
        self._active_summary_dialog: QMessageBox | None = None
        self._pending: dict[str, Command] = {}
        self._device_request: str | None = None
        self._filter_payload: dict | None = None
        self._stops: dict[Role, dict] = {}
        self._storage_finalizing = False
        self._abort = False
        self._session_error = False
        self._filter_epochs: list[dict] = []
        self._cloud_closed = False
        self._readiness_display_key: tuple | None = None
        self._motion_display_key: tuple | None = None
        self._motion_display_at_ns = 0
        self._motion_feedback_key: tuple | None = None
        self._motion_feedback_at_ns = 0
        self._camera_status_key: tuple | None = None
        self._camera_status_at_ns = 0

        self._poll = QTimer(self)
        self._poll.setInterval(33)
        self._poll.timeout.connect(self.poll)
        self._save_timer = QTimer(self)
        self._save_timer.setInterval(350)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._save)
        self._filter_timer = QTimer(self)
        self._filter_timer.setInterval(60)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.timeout.connect(self._send_filter)
        self._motion_timer = QTimer(self)
        self._motion_timer.setSingleShot(True)
        self._motion_timer.setInterval(5000)
        self._motion_timer.timeout.connect(self._motion_update_timeout)

        self._camera_timer = QTimer(self)
        self._camera_timer.setInterval(300)
        self._camera_timer.setSingleShot(True)
        self._camera_timer.timeout.connect(self._prepare_camera)

        self._emg_sampling_timer = QTimer(self)
        self._emg_sampling_timer.setInterval(300)
        self._emg_sampling_timer.setSingleShot(True)
        self._emg_sampling_timer.timeout.connect(self._send_emg_preview_refresh)

        window.changed.connect(self._settings_changed)
        window.processing_panel.update_requested.connect(self._queue_filter)
        window.ble_panel.connection_requested.connect(self._configure_device)
        window.ble_panel.source_changed.connect(self._on_emg_source_changed)
        window.ble_panel.sampling_changed.connect(self._queue_emg_sampling_refresh)
        window.ble_panel.reorder_window_changed.connect(self._queue_emg_sampling_refresh)
        window.ble_panel.scan_requested.connect(self._discover_ble)
        window.ble_panel.cancel_scan_requested.connect(self._stop_ble_scan)
        window.camera_panel.scan_requested.connect(self._discover_cameras)
        window.camera_panel.preview_requested.connect(self._prepare_camera)
        window.camera_panel.changed.connect(self._queue_camera_preview)
        window.camera_monitor.retry_requested.connect(self._prepare_camera)
        window.camera_monitor.frame_painted.connect(self._on_camera_frame_painted)
        window.camera_monitor.fps_updated.connect(self._on_camera_fps_updated)
        window.ble_panel.changed.connect(self._refresh_controls)
        window.ble_panel.device_row.device.currentIndexChanged.connect(self._on_device_selected)
        window.task_panel.changed.connect(self._refresh_controls)
        window.task_panel.mode_changed.connect(self._on_task_mode_changed)
        window.task_panel.start_requested.connect(self.start_session)
        window.task_panel.stop_requested.connect(self.stop_session)
        window.task_panel.readiness_action_requested.connect(self._handle_readiness_action)
        window.task_panel.motion_section.apply_requested.connect(self._apply_motion)
        window.task_panel.motion_section.save_requested.connect(self._save_motion_defaults)
        window.closing.connect(self.close)
        window.camera_display_visibility_changed.connect(self._set_camera_display_visible)
        self._refresh_controls()
        self._set_camera_display_visible(window.camera_display_visible)

    def start(self) -> None:
        self.window.show_notice("正在启动采集进程…")
        self._startup = self._background.submit(self.supervisor.start_all)
        self._poll.start()

    def _handle_readiness_action(self, action_key: str) -> None:
        if action_key == "open_ble":
            self.window.open_drawer_section("ble")
        elif action_key == "retry_camera":
            self._prepare_camera()
        elif action_key == "open_task":
            self.window.open_drawer_section("task")

    def _set_camera_display_visible(self, visible: bool) -> None:
        visible = bool(visible)
        self._preview_bridge.set_preview_visible(visible)
        self.window.camera_monitor.set_display_visible(visible)
        if visible:
            self._preview_bridge.trigger()

    def _on_task_mode_changed(self, _mode: str) -> None:
        self._refresh_controls(force_display=True)

    def _on_camera_frame_painted(self, frame_id: int, latency_ms: float) -> None:
        """MON-08: update diagnostic readout on exact painted frame_id completion."""
        if self.window.camera_diag_label.isVisible():
            self.window.camera_diag_label.setText(
                f"帧诊断：{self.window.camera_monitor.diagnostic_summary()}"
            )
        del frame_id, latency_ms

    def _on_camera_fps_updated(self, fps: float) -> None:
        """MON-07: keep vision badge / panel synced when 2.0 s stall zeroes FPS to 0.0."""
        if self.config.collection_mode == "emg_only":
            return
        if fps <= 0.0 and self.window.camera_monitor.camera_state in ("ready", "streaming"):
            self.window.vision_badge.set_value("0.0 FPS", "warning")
            self.window.camera_panel.update_status(
                {
                    "is_streaming": self._state == "active",
                    "session_active": self._state == "active",
                    "preview_enabled": True,
                    "diagnostics": {"capture_fps": 0.0},
                },
                fps_override=0.0,
            )

    def _show_preview_frame(self) -> None:
        if not self.window.camera_display_visible:
            self._preview_bridge.take_latest()
            return
        latest = self._preview_bridge.take_latest()
        if latest is None:
            return
        header, frame = latest
        self.window.camera_monitor.set_preview_frame(frame, header)
        self.window._update_camera_res_label(header.width, header.height)

    def _set_preview_session(self, payload: dict, started_mono_ns: int) -> None:
        shm_name = payload.get("shm_preview_name")
        if not shm_name:
            return
        self.window.camera_monitor.set_mode(
            "discrete" if self._session.get("collection_mode") == "discrete" else "continuous"
        )
        self.window.camera_monitor.set_camera_state("streaming")
        self.window._update_camera_res_label()
        self.window.camera_monitor.set_session_started(started_mono_ns)
        self.window.camera_monitor.set_discrete_snapshot(payload.get("discrete_snapshot"))
        self._preview_bridge.attach(
            str(shm_name),
            ready_event=self.supervisor.preview_ready_event,
            started_mono_ns=started_mono_ns,
        )
        self._preview_bridge.trigger()

    def _clear_preview_session(self) -> None:
        self._preview_bridge.detach()
        self.window.camera_monitor.close_monitor()

    def _warmup_samples_for(self, seq_start: int) -> int:
        applicable = [
            epoch
            for epoch in self._filter_epochs
            if int(epoch.get("sample_seq_at_change", 0)) <= seq_start
        ]
        if not applicable:
            return 0
        epoch = max(applicable, key=lambda item: int(item.get("sample_seq_at_change", 0)))
        elapsed = max(0, seq_start - int(epoch.get("sample_seq_at_change", 0)))
        return max(0, int(epoch.get("warmup_samples", 0)) - elapsed)

    def _update_live_motion_card(
        self,
        *,
        feedback: dict | None = None,
        discrete_snapshot: dict | None = None,
        force: bool = False,
    ) -> None:
        if discrete_snapshot:
            phase = discrete_snapshot.get("phase")
            title = discrete_snapshot.get("prompt_title", "")
            trial = discrete_snapshot.get("current_trial") or {}
            idx = trial.get("trial_no", discrete_snapshot.get("current_trial_index", 0) + 1)
            total = discrete_snapshot.get("total_trials", 0)
            ratio = float(discrete_snapshot.get("motion_progress_ratio", 0.0))
            vel = float(discrete_snapshot.get("motion_velocity_m_s", 0.0))
            unit = "图像/s" if discrete_snapshot.get("motion_metric_unit") == "image/s" else "m/s"
            key = (
                "discrete", phase, idx, total, title,
                round(ratio, 2),
                round(vel, 3),
                bool(discrete_snapshot.get("action_completed_check")),
                bool(discrete_snapshot.get("session_completed")),
            )
            now_ns = host_monotonic_ns()
            if (
                not force
                and key == self._motion_display_key
                and now_ns - self._motion_display_at_ns < _MOTION_UPDATE_INTERVAL_NS
            ):
                return
            self._motion_display_key = key
            self._motion_display_at_ns = now_ns
            self.window.live_motion_bar.setValue(min(100, max(0, int(round(ratio * 100)))))
            self.window.live_motion_bar.setFormat(f"运动检测 · {vel:.3f} {unit}")
            phase_label = _DISCRETE_PHASE_LABELS.get(phase, "")
            if phase in _DISCRETE_ACTIVE_PHASES and total:
                suffix = title or phase_label
                self.window.live_phase_label.setText(f"第 {idx}/{total} 个手势 · {suffix}")
            elif title:
                self.window.live_phase_label.setText(title)
            elif phase_label:
                self.window.live_phase_label.setText(phase_label)
            return
        if feedback and feedback.get("sample"):
            self.window.set_motion_feedback_active(True)
            sample = feedback["sample"]
            vel = float(sample.get("smoothed_velocity_m_s", 0.0))
            th_on = max(1e-6, float(feedback.get("threshold_on", 0.1)))
            ratio = min(1.0, max(0.0, vel / th_on))
            raw_unit = str(feedback.get("metric_unit", "m/s"))
            unit = "图像/s" if raw_unit == "image/s" else raw_unit
            key = (
                "continuous", sample.get("evidence_state"),
                round(vel, 3),
                feedback.get("completed_count", 0),
                feedback.get("config_revision", 0),
                sample.get("input_status"),
            )
            now_ns = host_monotonic_ns()
            if (
                not force
                and key == self._motion_display_key
                and now_ns - self._motion_display_at_ns < _MOTION_UPDATE_INTERVAL_NS
            ):
                return
            self._motion_display_key = key
            self._motion_display_at_ns = now_ns
            self.window.live_motion_bar.setValue(int(round(ratio * 100)))
            cnt = feedback.get("completed_count", 0)
            self.window.live_motion_bar.setFormat(
                f"运动检测 · {vel:.3f} / {th_on:.3f} {unit} · 已完成 {cnt} 次"
            )
        else:
            self.window.set_motion_feedback_active(False)

    def _show_motion_feedback(self, feedback: dict | None) -> None:
        sample = feedback.get("sample") if feedback else None
        key = (
            "idle",
        ) if not sample else (
            sample.get("evidence_state"),
            feedback.get("completed_count", 0),
            feedback.get("config_revision", 0),
            sample.get("input_status"),
        )
        now_ns = host_monotonic_ns()
        if (
            key == self._motion_feedback_key
            and now_ns - self._motion_feedback_at_ns < 1_000_000_000
        ):
            return
        self._motion_feedback_key = key
        self._motion_feedback_at_ns = now_ns
        self.window.task_panel.motion_section.show_feedback(feedback)

    def _update_camera_status(self, payload: dict) -> None:
        diagnostics = payload.get("diagnostics") or {}
        key = (
            bool(payload.get("session_active")),
            bool(payload.get("is_streaming")),
            bool(payload.get("preview_enabled")),
            round(float(diagnostics.get("capture_fps", 0.0)), 1),
        )
        now_ns = host_monotonic_ns()
        if key == self._camera_status_key and now_ns - self._camera_status_at_ns < 1_000_000_000:
            return
        self._camera_status_key = key
        self._camera_status_at_ns = now_ns
        self.window.camera_panel.update_status(payload)

    @property
    def last_waveform_paint_mono_ns(self) -> int:
        return self.window.waveform_monitor.last_paint_completed_mono_ns

    def _drain_waveform_updates(self) -> None:
        monitor = self.window.waveform_monitor
        active_source = self.config.emg.source_kind
        expected_rate = self.config.emg.effective_sample_rate_hz
        expected_raw_rate = self.config.emg.sample_rate_hz
        session_accepting = self._state in ("active", "stopping") or (
            self._state == "starting" and self._p2_session_started
        )
        preview_accepting = (
            self._state == "idle"
            and self._emg_preview_active
            and (active_source != "ble" or self._ble_preview_ready())
            and not self._emg_sampling_timer.isActive()
            and not self._emg_preview_pending
            and self._emg_preview_request is None
        )
        if hasattr(self.supervisor, "drain_emg_waveform_snapshot"):
            # SHM can lead the first quality event. Reading advances both cursors,
            # so leave the first burst in the bounded rings until P2 confirms it.
            if (active_source == "ble" and self._state == "idle" and not preview_accepting
                    and (self.window.ble_panel.connected or self._device_busy
                         or self._emg_preview_request is not None)):
                return
            snapshot = self.supervisor.drain_emg_waveform_snapshot()
            raw_rate = snapshot.raw_sample_rate_hz or expected_raw_rate
            for batch, _warmup in snapshot.raw_batches:
                if session_accepting or (preview_accepting and batch.source_kind == active_source):
                    monitor.append_raw_batch(batch, sample_rate_hz=raw_rate)
            for batch, warmup_samples in snapshot.std_batches:
                if session_accepting:
                    monitor.append_std_batch(batch, warmup_samples=warmup_samples)
                elif preview_accepting and batch.source_kind == active_source:
                    if batch.sample_rate_hz != expected_rate:
                        continue
                    monitor.append_std_batch(batch, warmup_samples=warmup_samples)
            monitor.note_shm_snapshot(snapshot)
        else:
            for batch, warmup_samples in self.supervisor.drain_emg_gui_batches():
                if session_accepting:
                    monitor.append_batch(batch, warmup_samples=warmup_samples)
                elif preview_accepting and batch.source_kind == active_source:
                    if hasattr(batch, "sample_rate_hz") and batch.sample_rate_hz != expected_rate:
                        continue
                    monitor.append_batch(batch, warmup_samples=warmup_samples)
            monitor.refresh_stream_status()

    def _drain_monitor_updates(self) -> None:
        self._drain_waveform_updates()
        for update in self.supervisor.drain_vision_gui_updates():
            if isinstance(update, HandLandmarkFrame):
                self.window.camera_monitor.set_landmarks(update)
            elif isinstance(update, dict):
                motion_fb = update.get("motion_feedback")
                self._show_motion_feedback(motion_fb)
                frame = update.get("landmark_frame")
                if isinstance(frame, HandLandmarkFrame):
                    self.window.camera_monitor.set_landmarks(frame)
                snap = update.get("discrete_snapshot")
                self.window.camera_monitor.set_discrete_snapshot(snap)
                self._update_live_motion_card(feedback=motion_fb, discrete_snapshot=snap)

    def _settings_changed(self) -> None:
        self._settings_dirty = True
        self._save_timer.start()

    def _save(self) -> None:
        if not self.settings_path or not self._settings_dirty:
            return
        if self._settings_write is not None:
            return
        self._settings_dirty = False
        snapshot = self.config.to_dict()
        snapshot["discrete"].update(self._motion_defaults)
        self._settings_snapshot_motion = dict(self._motion_defaults)
        self._motion_save_inflight = self._motion_save_pending
        self._motion_save_pending = False
        self._settings_write = self._background.submit(
            _save_settings, self.settings_path, snapshot,
        )

    def _apply_motion(self, values: dict) -> None:
        panel = self.window.task_panel.motion_section
        try:
            self.config.discrete.with_motion_settings(values)
            if self._state == "idle":
                for key, value in values.items():
                    setattr(self.config.discrete, key, value)
                panel.status.setText("已应用，下次采集使用；尚未保存为默认值。")
                return
            if self._state != "active" or self._closing or self._motion_request:
                panel.status.setText("正在处理采集或参数更新，请稍候。")
                return
            request = self._request(
                Role.P3_VISION,
                Command.UPDATE_CONFIG,
                {
                    "session_id": self._session["session_id"],
                    "motion_settings": values,
                },
            )
        except (ValueError, TypeError, RuntimeError, queue.Full) as exc:
            panel.status.setText(f"参数未应用：{exc}")
            return
        self._motion_request = request
        self._motion_sent = dict(values)
        self._motion_timer.start()
        panel.apply_button.setEnabled(False)
        panel.status.setText("正在应用，等待采集进程确认…")

    def _motion_update_timeout(self) -> None:
        self._pending.pop(self._motion_request, None)
        self._motion_request = None
        self._motion_sent = None
        panel = self.window.task_panel.motion_section
        panel.apply_button.setEnabled(True)
        panel.status.setText("未收到参数确认，请检查下方实际生效值后重新应用。")

    def _save_motion_defaults(self, values: dict) -> None:
        panel = self.window.task_panel.motion_section
        if self.settings_path is None:
            panel.status.setText("此测试入口不保存默认值，请使用正常客户端或调参入口。")
            return
        try:
            self.config.discrete.with_motion_settings(values)
        except (TypeError, ValueError) as exc:
            panel.status.setText(f"默认值未保存：{exc}")
            return
        self._motion_defaults = dict(values)
        self._motion_save_pending = True
        self._settings_dirty = True
        panel.save_button.setEnabled(False)
        panel.status.setText("正在保存默认值…")
        self._save_timer.stop()
        self._save()

    def _queue_camera_preview(self) -> None:
        self.window.camera_monitor.set_expected_resolution(
            self.config.vision.width, self.config.vision.height
        )
        self.window._update_camera_res_label()
        self._camera_pending = True
        if self._state == "idle":
            self._camera_ready = False
            self._refresh_controls()
        self._camera_timer.start()

    def _prepare_camera(self) -> None:
        if not self._ready or self._closing or self._state != "idle":
            return
        if self._camera_request is not None:
            self._camera_pending = True
            return
        self.window.camera_monitor.set_expected_resolution(
            self.config.vision.width, self.config.vision.height
        )
        self.window.camera_monitor.set_camera_state("preloading")
        try:
            self._camera_request = self._request(
                Role.P3_VISION,
                Command.PREPARE_CAMERA,
                {"vision_config": asdict(self.config.vision)},
            )
        except (RuntimeError, queue.Full) as exc:
            self.window.camera_monitor.set_camera_state("error", str(exc))
            self.window.show_notice(f"无法预加载摄像头：{exc}", error=True)
            return
        self._camera_pending = False
        self._camera_ready = False
        self.window.camera_panel.summary.set_status("正在预加载", "warning")
        self._refresh_controls()

    def _attach_idle_preview(self, payload: dict) -> None:
        name = payload.get("shm_preview_name")
        if not name:
            return
        self.window.camera_monitor.set_mode("continuous")
        self.window.camera_monitor.set_discrete_snapshot(None)
        self.window.camera_monitor.set_session_started(0)
        self.window.camera_monitor.set_camera_state("waiting_frame")
        self._preview_bridge.attach(str(name), ready_event=self.supervisor.preview_ready_event)
        self._preview_bridge.trigger()

    def _discover_cameras(self) -> None:
        if self._camera_scan is None and not self._closing:
            self.window.camera_panel.device_row.refresh.setEnabled(False)
            self._camera_scan = self._background.submit(
                lambda: get_platform_bundle().camera.discover_devices()
            )

    def _request(self, role: Role, command: Command, payload: dict | None = None) -> str:
        request = self.supervisor.send_command(role, command, payload, timeout_sec=0)
        self._pending[request] = command
        return request

    @property
    def _device_busy(self) -> bool:
        return self._device_request is not None

    def _on_device_selected(self) -> None:
        self._ble_status_ns = host_monotonic_ns()
        self._clear_device_notice()

    def _clear_device_notice(self) -> None:
        if self._ble_notice and self.window.notice.text() == self._ble_notice:
            self.window.show_notice("")
        self._ble_notice = ""

    def _request_device(self, command: Command, payload: dict | None = None) -> None:
        if not self._ready or self._closing or self._device_busy or self._state != "idle":
            return
        try:
            self._device_request = self._request(Role.P2_EMG, command, payload)
        except (RuntimeError, queue.Full):
            _LOG.exception("Unable to queue EMG device request")
            self.window.show_notice("无法发送设备请求，请稍后重试。", error=True)
            return
        self._emg_preview_request = None
        if command == Command.CONFIGURE_DEVICE and self.config.emg.source_kind == "ble":
            self.window.ble_panel.invalidate_preview(
                "正在连接" if (payload or {}).get("connect") else "正在断开"
            )
        self._refresh_controls()

    def _stop_ble_scan(self) -> None:
        if not self._ble_scan_request:
            return
        try:
            self.supervisor.send_command(Role.P2_EMG, Command.CANCEL_DISCOVERY, timeout_sec=0)
            self.window.ble_panel.set_scan_status("正在停止扫描…")
        except (RuntimeError, queue.Full) as exc:
            self.window.show_notice(f"停止扫描失败：{exc}", error=True)

    def _discover_ble(self) -> None:
        if self._ble_scan_request:
            self._stop_ble_scan()
            return
        if not self._ready or self._closing or self._device_busy or self._state != "idle":
            return
        if self.config.emg.source_kind != "ble" or ble_rate_error(self.config.emg):
            return
        try:
            self._ble_scan_request = self._request(
                Role.P2_EMG,
                Command.DISCOVER_DEVICES,
                {"emg_config": asdict(self.config.emg)},
            )
        except (RuntimeError, queue.Full) as exc:
            self.window.show_notice(f"扫描失败：{exc}", error=True)
            return
        self.window.ble_panel.set_devices([])
        self.window.ble_panel.set_scanning(True)
        self.window.ble_panel.set_scan_status("正在启动扫描；就绪后按需开启腕带广播。")
        self._refresh_controls()

    def _configure_device(self, payload: dict) -> None:
        if payload.get("connect"):
            raw = payload.get("emg_config", self.config.emg)
            requested = raw if isinstance(raw, EmgConfig) else EmgConfig(**raw)
            if reason := ble_rate_error(self.config.emg) or ble_rate_error(requested):
                self.window.show_notice(reason, error=True)
                return
        if self._ble_scan_request:
            self._connect_after_scan = payload
            self._discover_ble()
            return
        self._emg_sampling_timer.stop()
        self._emg_preview_pending = False
        self._clear_device_notice()
        name = "腕带" if self.config.emg.source_kind == "ble" else "模拟设备"
        if payload.get("connect"):
            self._emg_manually_disconnected = False
            self.window.show_notice(
                f"正在连接{name}并启动预览…"
                if payload.get("preview")
                else f"正在连接{name}…"
            )
        else:
            self._emg_manually_disconnected = True
            self._emg_preview_active = False
            self.window.waveform_monitor.set_preview_active(False)
            self.window.waveform_monitor.clear()
            self.window.emg_quality.set_config(self.config.emg, preview=False)
            self.window.emg_badge.set_value("—")
            self.window.show_notice(f"正在断开{name}…")
        self._request_device(Command.CONFIGURE_DEVICE, payload)

    def _start_emg_preview(self) -> None:
        if (
            ble_rate_error(self.config.emg)
            or not self._ready
            or self._closing
            or self._state != "idle"
            or self._device_busy
            or self._ble_scan_request
            or self._failed_roles
        ):
            return
        if self._emg_preview_request is not None:
            self._emg_preview_pending = True
            return
        self._filter_timer.stop()
        self._filter_payload = None
        try:
            self._emg_preview_request = self._request(
                Role.P2_EMG,
                Command.CONFIGURE_DEVICE,
                {
                    "connect": True,
                    "preview": True,
                    "emg_config": asdict(self.config.emg),
                },
            )
        except (RuntimeError, queue.Full):
            _LOG.exception("Unable to queue EMG preview request")
            self.window.show_notice("无法发送预览请求，请稍后重试。", error=True)
            return
        self._emg_preview_pending = False

    def _on_emg_source_changed(self, source_kind: str) -> None:
        self._clear_device_notice()
        self._emg_preview_request = None
        self._ble_status_ns = host_monotonic_ns()
        self._emg_sampling_timer.stop()
        self._emg_preview_pending = False
        self._emg_preview_active = False
        self._emg_manually_disconnected = False
        self.window.waveform_monitor.clear()
        self.window.waveform_monitor.set_preview_active(False)
        self.window.emg_quality.set_config(self.config.emg, preview=False)
        self.window.emg_badge.set_value("—")
        if (
            self._ready
            and not self._closing
            and self._state == "idle"
            and not self._failed_roles
            and not self._device_busy
            and not self._ble_scan_request
        ):
            if source_kind == "ble":
                # Leave the Mock preview without installing a non-executable BLE preset.
                payload = {"connect": False}
                if not ble_rate_error(self.config.emg):
                    payload["emg_config"] = asdict(self.config.emg)
                try:
                    self._emg_preview_request = self._request(
                        Role.P2_EMG, Command.CONFIGURE_DEVICE, payload,
                    )
                except (RuntimeError, queue.Full) as exc:
                    self.window.show_notice(f"切换数据源失败：{exc}", error=True)
            elif source_kind == "mock" and self._prepare_emg_on_start:
                self._start_emg_preview()
        self._refresh_controls()

    def _queue_emg_sampling_refresh(self) -> None:
        self._clear_device_notice()
        self._ble_status_ns = host_monotonic_ns()
        if not self._ready or self._closing or self._state != "idle":
            return
        ble = self.config.emg.source_kind == "ble"
        panel = self.window.ble_panel
        if ble and not (panel.connected or self._emg_preview_active):
            # A pending disconnect of the previous Mock source needs no BLE refresh.
            return
        if not ble and not self._emg_preview_active and self._emg_preview_request is None:
            return
        if ble:
            if panel.configured_rate_hz != self.config.emg.sample_rate_hz:
                self.window.waveform_monitor.clear()
            panel.invalidate_preview("正在更新预览")
        self.window.emg_quality.set_config(
            self.config.emg, preview=self._emg_preview_active and not ble,
        )
        self._emg_preview_pending = True
        self._emg_sampling_timer.start()

    def _send_emg_preview_refresh(self) -> None:
        should_preview = self._emg_preview_active or (
            self.config.emg.source_kind == "ble" and self.window.ble_panel.connected
        ) or (
            self.config.emg.source_kind == "mock"
            and self._prepare_emg_on_start
            and not self._emg_manually_disconnected
        )
        if (
            not self._ready
            or self._closing
            or self._state != "idle"
            or self._device_busy
            or self._ble_scan_request
            or self._failed_roles
            or not should_preview
        ):
            self._emg_preview_pending = False
            return
        if self._emg_preview_request is not None:
            self._emg_preview_pending = True
            return
        self._start_emg_preview()

    def _queue_filter(self, payload: dict) -> None:
        # DEC-013: preprocessing parameters are locked during active recording.
        if self._state != "idle":
            return
        self._clear_device_notice()
        self._filter_payload = payload
        self._filter_timer.start()

    def _send_filter(self) -> None:
        if (not self._ready or self._state != "idle"
                or self._filter_payload is None or self._closing or self._failed_roles):
            return
        if self._state == "idle" and (
            self._emg_sampling_timer.isActive() or self._emg_preview_request is not None
        ):
            return
        if Command.UPDATE_CONFIG in self._pending.values():
            return
        try:
            self._request(Role.P2_EMG, Command.UPDATE_CONFIG, self._filter_payload)
        except queue.Full:
            self._filter_timer.start()
        except RuntimeError as exc:
            self.window.show_notice(str(exc), error=True)
        else:
            self._filter_payload = None

    def _confirm_low_arrival_start(
        self, arrival_ratio: float, arrival_hz: float, target_hz: int
    ) -> bool:
        if self._low_arrival_confirmer is not None:
            return bool(self._low_arrival_confirmer(arrival_ratio, arrival_hz, target_hz))
        pct = f"{arrival_ratio:.2%}".rstrip("%").rstrip("0").rstrip(".")
        rate = f"为 {pct}%，低于 90%" if pct != "90" else "略低于 90%"
        box = QMessageBox(self.window)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("预览到达率偏低")
        box.setText(f"预览到达率{rate}。继续采集可能缺少数据。")
        if self.config.emg.source_kind == "ble":
            box.setInformativeText(
                "腕带离电脑较远、无线干扰或采样率较高都可能影响传输。"
                "可以先靠近电脑，或调低硬件标称采样率后再看预览。"
            )
        cancel_btn = box.addButton("返回检查", QMessageBox.ButtonRole.RejectRole)
        force_btn = box.addButton("继续采集", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(cancel_btn)
        box.exec()
        accepted = box.clickedButton() is force_btn
        box.deleteLater()
        return accepted

    def _present_stop_summary(self, summary: dict[str, Any]) -> None:
        self.last_stop_summary = summary
        notice = summary["save_message"]
        if summary["save_failed"]:
            _LOG.error(
                "Session %s save failed [%s]: %s", self._session.get("session_id"),
                summary["save_error_code"], summary["save_error"],
            )
            self.window.show_notice(notice, error=True)
            if summary["local_path"]:
                self.window.refresh_session_panel_if_created()
        elif not summary["local_path"]:
            self.window.show_notice(notice, tone="warning")
        elif self._session_error or self._failed_roles:
            self.window.show_notice(notice + "停采异常，请检查质量记录与日志。", error=True)
        else:
            self.window.show_notice(
                notice, tone="positive" if summary["upload_eligible"] else "neutral",
            )
        if summary["save_failed"] or summary["tail_integrity"] == "unknown":
            tone = "danger"
        elif summary["should_popup"] or summary["repeated_warmup_no_stable"]:
            tone = "warning"
        else:
            tone = "neutral"
        self.window.emg_quality.set_last_session_summary(summary["one_line"], tone=tone)
        if not summary["should_popup"]:
            return
        if self._stop_summary_presenter is not None:
            self._stop_summary_presenter(summary)
            return
        title = "本场保存失败" if summary["save_failed"] else "本场采集质量摘要"
        icon = (
            QMessageBox.Icon.Critical
            if summary["save_failed"]
            else QMessageBox.Icon.Warning
        )
        box = QMessageBox(
            icon, title, summary["detail_text"], QMessageBox.StandardButton.Ok, self.window
        )
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.button(QMessageBox.StandardButton.Ok).setText("确定")
        # Non-blocking open() keeps the dialog visible to operators without deadlocking
        # worker shutdown or offscreen automated tests.
        self._active_summary_dialog = box
        box.finished.connect(lambda _res: setattr(self, "_active_summary_dialog", None))
        box.open()

    def _ble_preview_ready(self) -> bool:
        return bool(
            self._emg_preview_active and self.window.ble_panel.connection_ready
            and host_monotonic_ns() < (self.window.ble_panel.preview_deadline_ns or 0)
            and not self._failed_roles
            and not self._device_busy and not self._ble_scan_request
            and not self._emg_preview_pending and self._emg_preview_request is None
            and not self._emg_sampling_timer.isActive()
            and not ble_rate_error(self.config.emg)
        )

    def _expire_ble_preview(self) -> None:
        panel = self.window.ble_panel
        if (self._state == "idle" and panel.preview_deadline_ns is not None
                and host_monotonic_ns() >= panel.preview_deadline_ns):
            panel.invalidate_preview("预览已停更")
            self.window.emg_quality.set_config(self.config.emg)
            self._refresh_controls()

    def _update_waveform_wait(self) -> None:
        panel = self.window.ble_panel
        quality = self.window.emg_quality
        if (self._state == "idle" and self.config.emg.source_kind == "ble"
                and not self._ble_preview_ready()):
            if ble_rate_error(self.config.emg):
                text = "预览未启动"
            elif panel.preview_hint == "请连接腕带。":
                text = "连接腕带后即可预览，无需开始采集。"
            else:
                text = panel.preview_hint
        elif self._state == "idle" and not self._emg_preview_active:
            text = "连接模拟设备后即可预览。"
        elif quality.stability_state == "processing":
            text = WAITING_FOR_OUTPUT
        elif quality.stability_state == "no_first_packet":
            text = (
                "正在等待模拟数据。" if self.config.emg.source_kind == "mock"
                else "正在等待腕带数据。"
            )
        else:
            text = "正在等待波形数据。"
        self.window.waveform_monitor.set_empty_message(text)

    def _refresh_controls(self, *, force_display: bool = False) -> None:
        idle = self._state == "idle"
        blocked = not self._ready or self._closing or self._failed_roles
        selected_mode = self.window.task_panel.current_mode
        needs_camera = selected_mode != "emg_only"
        self.window.task_panel.set_active(
            self._state == "active",
            pending=blocked
            or self._device_busy
            or bool(self._ble_scan_request)
            or (needs_camera and bool(self._camera_request))
            or not (idle or self._state == "active"),
        )
        self.window.ble_panel.set_busy(blocked or self._device_busy)
        self.window.ble_panel.set_locked(not idle)
        # DEC-013: lock preprocessing parameters during active recording/starting/stopping.
        self.window.processing_panel.set_locked(not idle)
        self.window.camera_panel.set_locked(not idle or self._closing or bool(self._camera_request))
        rate_error = ble_rate_error(self.config.emg)
        if idle and not blocked and rate_error != self._rate_notice:
            if rate_error or self.window.notice.text() == self._rate_notice:
                self.window.show_notice(rate_error, error=bool(rate_error))
            self._rate_notice = rate_error
        preview = idle and self._emg_preview_active
        if idle and self.config.emg.source_kind == "ble":
            panel = self.window.ble_panel
            preview = self._ble_preview_ready()
            self.window.task_panel.start_button.setEnabled(
                self.window.task_panel.start_button.isEnabled() and preview
            )
            if not preview:
                self.window.emg_badge.set_value(panel.summary.text())
        self._update_waveform_wait()
        if idle and needs_camera and self._prepare_camera_on_start and not self._camera_ready:
            self.window.task_panel.start_button.setEnabled(False)

        stop_badge = {
            "stopped_waiting_drain": ("尾部排空核实中", "warning"),
            "packing": ("原子封包中", "warning"),
        }.get(self._stop_stage, ("录制已停止", "warning"))
        text, tone = {
            "idle": ("待采集", "neutral"),
            "starting": ("正在启动", "warning"),
            "active": ("采集中", "positive"),
            "stopping": stop_badge,
        }[self._state]
        self.window.session_badge.set_status(text, tone)
        self.window.waveform_monitor.set_acquisition_active(self._state == "active")
        self.window.waveform_monitor.set_preview_active(preview)

        self._update_readiness_display(force=force_display)

    def _update_readiness_display(self, *, force: bool = False) -> None:
        task = self.window.task_panel
        selected_mode = task.current_mode
        needs_camera = selected_mode != "emg_only"
        text: str
        tone: str
        action_label: str | None = None
        action_key = ""
        if self._state == "active":
            elapsed = max(0, int(self._clock_fn() - self._session_clock))
            active_mode = str(self._session.get("collection_mode") or "continuous")
            if active_mode == "discrete":
                limit_sec = int(
                    self._session.get("max_session_duration_sec")
                    or self.config.discrete.max_session_duration_sec
                )
                clock_txt = _format_duration_clock(elapsed)
                limit_txt = _format_duration_clock(limit_sec)
                text, tone = f"离散手势进行中 · {clock_txt} / 上限 {limit_txt}", "positive"
            elif active_mode == "emg_only":
                clock_txt = _format_duration_clock(elapsed, force_hours=True)
                text, tone = f"仅采集肌电进行中 · {clock_txt}", "positive"
            else:
                clock_txt = _format_duration_clock(elapsed)
                text, tone = f"连续采集进行中 · {clock_txt}", "positive"
                if force or self._readiness_display_key != (text, tone, None, ""):
                    self.window.live_phase_label.setText(
                        f"连续采集进行中（已采 {clock_txt}）"
                    )
        elif self._state == "starting":
            text, tone = "正在启动采集进程…", "warning"
        elif self._state == "stopping":
            stop_hint = {
                "stopped_waiting_drain": "录制已停止 · 尾部排空核实中…",
                "packing": "原子封包中，请稍候…",
            }.get(self._stop_stage, "录制已停止，正在安全收尾…")
            text, tone = stop_hint, "warning"
        elif not self._ready:
            text, tone = "正在初始化后台进程…", "muted"
        elif self._ble_scan_request:
            text, tone = "正在扫描蓝牙设备…", "warning"
        elif ble_rate_error(self.config.emg):
            text, tone = "请先更改硬件采样率。", "danger"
            action_label, action_key = "更改采样率", "open_ble"
        elif self.config.emg.source_kind == "ble" and not self._ble_preview_ready():
            text, tone = self.window.ble_panel.preview_hint, "warning"
            action_label, action_key = "查看腕带", "open_ble"
        elif needs_camera and self._prepare_camera_on_start and not self._camera_ready:
            if self._camera_request:
                text, tone = "正在预加载摄像头预览…", "warning"
            else:
                text, tone = "摄像头预览未就绪", "danger"
                action_label, action_key = "重试预览", "retry_camera"
        elif selected_mode == "discrete" and (error := task.discrete_plan_error):
            text, tone = error, "warning"
            action_label = "生成试次" if task.trial_count.maximum() else "调整时序"
            action_key = "open_task"
        elif selected_mode == "discrete" and task.trial_list.plan is not None:
            text, tone = f"就绪 · {len(task.trial_list.plan)} 个离散试次", "positive"
        elif selected_mode == "emg_only":
            text, tone = "就绪 · 可开始仅采集肌电（仅本地保存）", "positive"
        else:
            text, tone = "就绪 · 可开始连续采集", "positive"

        key = (text, tone, action_label, action_key)
        if force or key != self._readiness_display_key:
            task.set_readiness_hint(
                text, tone=tone, action_label=action_label, action_key=action_key,
            )
            self._readiness_display_key = key

    def start_session(self, payload: dict) -> None:
        if not self._ready or self._closing or self._device_busy or self._state != "idle":
            return
        self._expire_ble_preview()
        mode = str(payload.get("collection_mode") or self.config.collection_mode or "continuous")
        participants = SessionParticipants.for_mode(mode)
        if reason := ble_rate_error(self.config.emg):
            self.window.show_notice(reason, error=True)
            self.window.open_drawer_section("ble")
            return
        if self.config.emg.source_kind == "ble" and not self._ble_preview_ready():
            if not self._ble_notice or self.window.notice.text() != self._ble_notice:
                self._ble_notice = self.window.ble_panel.preview_hint
                self.window.show_notice(self._ble_notice, error=True)
            self.window.open_drawer_section("ble")
            return
        if participants.includes_vision and (
            self._camera_request or (self._prepare_camera_on_start and not self._camera_ready)
        ):
            self.window.show_notice("请先等待摄像头预览就绪，失败时点击重试预览。", error=True)
            return

        preview_ns = self.window.ble_panel.preview_stream_ns
        # Guardrail 2 (DEC-006): pre-record soft confirmation when preview arrival < 90%.
        ratio = self.window.emg_quality.arrival_ratio
        arrival_hz = self.window.emg_quality.arrival_hz
        if (
            self._emg_preview_active
            and ratio is not None
            and arrival_hz is not None
            and ratio < 0.90
        ):
            if not self._confirm_low_arrival_start(
                ratio, arrival_hz, self.config.emg.sample_rate_hz
            ):
                return

        # A modal confirmation can run the event loop and change the link.
        if self.config.emg.source_kind == "ble" and (
            not self._ble_preview_ready() or preview_ns != self.window.ble_panel.preview_stream_ns
        ):
            return
        if mode == "discrete":
            error = self.window.task_panel.discrete_plan_error
            trials = payload.get("trial_plan")
            if (
                error or not isinstance(trials, list)
                or len(trials) != self.config.discrete.max_actions_per_session
            ):
                self.window.show_notice(error or "试次列表与当前设置不符，请重新生成。", error=True)
                self.window.open_drawer_section("task")
                return
        self.window.show_notice("")
        self.window.set_disconnect_warning("")
        # The start snapshot includes all idle edits, even those still being debounced.
        self._filter_timer.stop()
        self._filter_payload = None
        self._emg_sampling_timer.stop()
        self._emg_preview_pending = False
        self._p2_session_started = False
        self._session_participants = participants
        self._session_disconnect_count = 0
        self._session_tail_integrity = "verified"
        self._stop_stage = ""

        auto_resume = bool(
            mode == "emg_only"
            and payload.get(
                "emg_only_auto_resume_on_disconnect",
                self.config.emg_only_auto_resume_on_disconnect,
            )
        )
        self.config.collection_mode = mode
        self.config.emg_only_auto_resume_on_disconnect = auto_resume
        self._session = {
            **payload,
            "collection_mode": mode,
            "participants": participants.to_dict(),
            "vision_status": participants.vision_status,
            "emg_only_auto_resume_on_disconnect": auto_resume,
            "max_session_duration_sec": (
                self.config.discrete.max_session_duration_sec if mode == "discrete" else None
            ),
            "infer_hand_side": False,
            "session_id": uuid.uuid4().hex,
            "config": self.config.to_dict(),
            "sample_rate_hz": self.config.emg.sample_rate_hz,
            "rate_hint_fps": (
                self.config.vision.target_fps if participants.includes_vision else None
            ),
            "data_root_dir": self.config.data_root_dir,
            "require_stop_proof": True,
            "record_raw_video": (
                self.config.vision.record_raw_video if participants.includes_vision else False
            ),
            "offline_full_frame_backfill": (
                self.config.vision.offline_full_frame_backfill
                if participants.includes_vision
                else False
            ),
            "camera_id": self.config.vision.camera_id if participants.includes_vision else None,
        }
        if self.config.emg.source_kind == "ble":
            self._session["required_ble_preview_ns"] = preview_ns
        self.window.cloud_upload_manager.set_collection_active(True)
        self._state = "starting"
        self._abort = False
        self._session_error = False
        self._refresh_controls()
        self._request_start(Role.P4_STORAGE)

    def _request_start(self, role: Role) -> None:
        try:
            self._request(role, Command.START_SESSION, dict(self._session))
        except (RuntimeError, queue.Full) as exc:
            self.window.show_notice(f"启动失败。{exc}", error=True)
            self._finish_session(abort=True)

    def stop_session(self) -> None:
        if self._state == "active":
            self._finish_session()

    def _finish_session(
        self,
        *,
        abort: bool = False,
        pre_stopped: dict[Role, dict[str, Any]] | None = None,
    ) -> None:
        if self._state == "stopping":
            return
        self._state = "stopping"
        self._stop_stage = "stopped_waiting_drain"
        self._filter_timer.stop()
        self._filter_payload = None
        self._emg_sampling_timer.stop()
        self._emg_preview_pending = False
        self._abort = abort
        self._stops = dict(pre_stopped or {})
        self._refresh_controls()
        producers = [Role.P2_EMG]
        if self._session_participants.includes_vision:
            producers.append(Role.P3_VISION)
        for role in producers:
            if role in self._stops:
                continue
            try:
                self._request(
                    role,
                    Command.STOP_SESSION,
                    {"session_id": self._session.get("session_id")},
                )
            except (RuntimeError, queue.Full) as exc:
                self.window.show_notice(f"无法停止 {role.value}。{exc}", error=True)
                self._session_error = True
                self._stops[role] = {"session_success": False, "stop_state": "failed"}
        if self._closing and self._session_participants.includes_vision:
            self._cancel_visual_stop_for_close()
        self._finalize_if_ready()

    def _cancel_visual_stop_for_close(self) -> None:
        # P3 cancels its owned coordinator and still publishes the original STOP
        # correlation. P4 must receive that terminal before preserving/finalizing.
        try:
            self._request(Role.P3_VISION, Command.SHUTDOWN)
        except (RuntimeError, queue.Full) as exc:
            self.window.show_notice(f"无法取消视觉补算。{exc}", error=True)

    def _finalize_if_ready(self) -> None:
        expected = set(self._session_participants.producers)
        if self._storage_finalizing or not expected.issubset(self._stops):
            return
        self._stop_stage = "packing"
        self._refresh_controls(force_display=True)
        has_vision = self._session_participants.includes_vision
        emg = self._stops[Role.P2_EMG]
        vision = self._stops.get(Role.P3_VISION, {}) if has_vision else {}
        producer_payloads = (emg, vision) if has_vision else (emg,)
        disc_acc = vision.get("discrete_event_accounting") or {}
        payload = {
            "abort_session": self._abort,
            "session_id": self._session.get("session_id"),
            "producers_complete": all(
                data.get("session_success") is not False for data in producer_payloads
            ),
            "vision_status": self._session_participants.vision_status,
            "vision_source_kind": (
                vision.get("source_kind") if has_vision else "disabled"
            ),
            "vision_stop_success": (
                vision.get("session_success", not self._session.get("require_stop_proof", False))
                if has_vision
                else None
            ),
            "backfill_required": vision.get("backfill_required", False) if has_vision else False,
            "backfill_results_dir": vision.get("backfill_results_dir") if has_vision else None,
            "emg_batches_enqueued": (emg.get("data_accounting") or {}).get("enqueued"),
            "emg_samples_enqueued": (emg.get("sample_accounting") or {}).get("enqueued"),
            "standardized_rows": emg.get("standardized_rows"),
            "vision_frames_enqueued": (
                (vision.get("data_accounting") or {}).get("enqueued") if has_vision else None
            ),
            "discrete_events_generated": (
                vision.get("generated_events", disc_acc.get("produced")) if has_vision else None
            ),
            "discrete_events_enqueued": (
                disc_acc.get("enqueued", vision.get("enqueued_events")) if has_vision else None
            ),
            "session_discrete_events_generated": (
                vision.get("generated_events") if has_vision else None
            ),
            "session_discrete_events_enqueued": (
                vision.get("enqueued_events") if has_vision else None
            ),
            "session_discrete_event_drop_overflow": (
                vision.get("event_queue_drop_overflow") if has_vision else None
            ),
            "discrete_event_drop_overflow": (
                vision.get("event_queue_drop_overflow", disc_acc.get("drop_overflow"))
                if has_vision
                else None
            ),
            "emg_quality_metrics": emg.get("quality_metrics"),
            "resampling_quality": emg.get("resampling_quality"),
            "reorder_quality": emg.get("reorder_quality"),
            "filter_epochs": emg.get("filter_epochs"),
            "tail_integrity": emg.get("tail_integrity", self._session_tail_integrity),
            "tail_integrity_reason": emg.get("tail_integrity_reason"),
            "recording_duration_sec": emg.get("recording_duration_sec"),
            "raw_slot_segments": emg.get("raw_slot_segments"),
            "disconnect_count": emg.get("disconnect_count", self._session_disconnect_count),
            "vision_diagnostics": (
                {
                    **(vision.get("diagnostics") or {}),
                    "motion_config_at_stop": vision.get("motion_config"),
                }
                if has_vision
                else None
            ),
            "video_recording": vision.get("video_recording") if has_vision else None,
            "offline_backfill": vision.get("offline_backfill") if has_vision else None,
            "backfill_frames_path": vision.get("backfill_frames_path") if has_vision else None,
        }
        self._storage_finalizing = True
        try:
            self._request(Role.P4_STORAGE, Command.STOP_SESSION, payload)
        except (RuntimeError, queue.Full) as exc:
            summary = build_session_stop_summary(
                session=self._session,
                emg_stop=emg,
                vision_stop=vision,
                storage_payload=None,
                save_failed=True,
                save_error=str(exc),
            )
            self._present_stop_summary(summary)
            self._return_to_idle()

    def _return_to_idle(self) -> None:
        self._storage_finalizing = False
        self._stop_stage = ""
        self._p2_session_started = False
        self._motion_timer.stop()
        if self._motion_request:
            self.window.task_panel.motion_section.status.setText("采集已结束，请重新应用参数。")
            self._motion_request = None
            self._motion_sent = None
        self.window.task_panel.motion_section.apply_button.setEnabled(True)
        self.window.task_panel.motion_section.feedback.setText("采集已停止。")
        self.window.task_panel.motion_section.state_badge.set_status("未运行", "neutral")
        self.window.set_motion_feedback_active(False)
        self.window.live_motion_bar.setValue(0)
        self.window.live_motion_bar.setFormat("运动检测 · 待采集")
        self.window.live_phase_label.setText("采集已结束，可查看实验数据或继续下一次采集。")
        self.window.set_disconnect_warning("")
        p2_stop = self._stops.get(Role.P2_EMG, {})
        emg_preview_resumed = bool(
            p2_stop.get("preview_active")
            and p2_stop.get("source_kind", self.config.emg.source_kind)
            == self.config.emg.source_kind
        )
        if self.config.emg.source_kind == "ble":
            emg_preview_resumed = emg_preview_resumed and self.window.ble_panel.connection_ready
        self._emg_preview_active = emg_preview_resumed
        self._state = "idle"
        # Note: EmgQualityStatus.set_config preserves last_session_label (MON-11).
        self.window.emg_quality.set_config(self.config.emg, preview=emg_preview_resumed)
        self.window.emg_badge.set_value("等待预览数据" if emg_preview_resumed else "—")
        self.window.cloud_upload_manager.set_collection_active(False)
        self._refresh_controls()

    def _update_emg_diagnostics(self, payload: dict[str, Any]) -> None:
        # The panel accepts queue snapshots. Project the same session deltas as the
        # quality bar without changing the producer totals forwarded to P4.
        counts = payload.get("session_write_accounting")
        if counts is not None:
            raw = counts.get("raw_write_drops", 0)
            std = counts.get("std_write_drops", 0)
            self.window.drop_badge.set_value(
                f"原始 {raw}/标准 {std}", "warning" if raw or std else "neutral",
            )
            self.window.drop_badge.setVisible(bool(raw or std))
            payload = {
                **payload,
                "sample_accounting": {"drop_overflow": raw},
                "standardized_accounting": {"drop_overflow": std},
            }
        self.window.ble_panel.update_quality(payload)

    def _apply_ble_status(self, status: StatusEvent, request: Command | None) -> bool:
        """Admit one P2 snapshot before applying either its link or its quality."""
        payload = status.payload
        link = payload.get("ble_link_diagnostics") or {}
        stamp = link.get("status_mono_ns", status.created_mono_ns)
        if stamp < self._ble_status_ns or status.created_mono_ns < self._ble_status_ns:
            return False
        if payload.get("session_active") and (
            self._state == "idle" or payload.get("session_id") != self._session.get("session_id")
        ):
            return False
        if status.event_type == Event.SESSION_STOPPED and (
            (request != Command.STOP_SESSION and not payload.get("session_terminal"))
            or payload.get("session_id") != self._session.get("session_id")
        ):
            return False
        if self._state == "idle" and request != Command.CONFIGURE_DEVICE and (
            self._device_busy or self._emg_preview_request is not None
            or self._emg_preview_pending or self._emg_sampling_timer.isActive()
            or status.event_type in (Event.SESSION_STARTED, Event.SESSION_STOPPED)
        ):
            return False
        self._ble_status_ns = stamp
        panel = self.window.ble_panel
        previous = panel.preview_stream_ns
        previous_hint = panel.preview_hint
        panel.update_status(payload, include_quality=False)
        if self._state != "idle":
            return True

        self._emg_preview_active = bool(payload.get("preview_active"))
        if previous != panel.preview_stream_ns or previous_hint != panel.preview_hint:
            if previous is not None:
                self.window.waveform_monitor.clear()
            self.window.emg_quality.set_config(self.config.emg, preview=panel.connection_ready)
            if panel.connection_ready:
                self.window.emg_badge.set_value("预览就绪")
            if (self._ble_notice and self.window.notice.text() == self._ble_notice
                    and (panel.connection_ready or previous_hint == self._ble_notice)):
                self._clear_device_notice()
            self._refresh_controls()
        return True

    def _finish_device_request(self, request_id: str) -> None:
        if request_id == self._device_request:
            self._device_request = None
        elif request_id == self._emg_preview_request:
            self._emg_preview_request = None
            if self._state == "idle" and not self._closing:
                if self._emg_preview_pending:
                    self._emg_preview_pending = False
                    self._emg_sampling_timer.start()
                elif self._filter_payload is not None:
                    self._filter_timer.start()

    def _obsolete_device_reply(self, status: StatusEvent, request: Command | None) -> bool:
        """Old device replies may release their own request, never a newer one."""
        payload = status.payload
        if request == Command.CONFIGURE_DEVICE and (
            status.correlation_id not in (self._device_request, self._emg_preview_request)
            or self._emg_preview_pending
        ):
            return True
        if self._state != "idle":
            return False
        if payload.get("source_kind", self.config.emg.source_kind) != self.config.emg.source_kind:
            return True
        if status.event_type != Event.ERROR:
            return False
        if request is None and (self._device_busy or self._emg_preview_request is not None):
            return True
        if status.created_mono_ns < self._ble_status_ns:
            return True
        target = self.config.emg.target_device_id
        return bool(
            self.config.emg.source_kind == "ble" and target and payload.get("device_id")
            and normalize_ble_device_id(target) != payload["device_id"]
        )

    def handle_status(self, status: StatusEvent) -> None:
        self.status_received.emit(status)
        role, event, payload = status.source_role, status.event_type, status.payload
        quality_accepted = False
        request = self._pending.get(status.correlation_id)
        ble_status = (
            role == Role.P2_EMG and self.config.emg.source_kind == "ble"
            and payload.get("source_kind", "ble") == "ble" and "is_connected" in payload
        )
        device_reply = (
            role == Role.P2_EMG and not payload.get("session_terminal")
            and request in (None, Command.CONFIGURE_DEVICE, Command.UPDATE_CONFIG)
            and event in (Event.DEVICE_CONFIGURED, Event.CONFIG_UPDATED, Event.ERROR)
        )
        fresh = not (device_reply and self._obsolete_device_reply(status, request))
        if fresh and ble_status and event != Event.PONG:
            fresh = self._apply_ble_status(status, request)
        if not fresh and device_reply:
            self._pending.pop(status.correlation_id, None)
            if request == Command.CONFIGURE_DEVICE:
                self._finish_device_request(status.correlation_id)
                self._refresh_controls()
            elif request == Command.UPDATE_CONFIG and self._filter_payload is not None:
                self._filter_timer.start()
            return
        # Never discard terminal recording proof just because a newer preview arrived.
        if not fresh and request is None and not payload.get("session_terminal"):
            return
        if role == Role.P2_EMG and event == Event.EMG_LINK_STATE:
            if (
                self._state in ("starting", "active", "stopping")
                and (
                    payload.get("session_id") is None
                    or payload.get("session_id") == self._session.get("session_id")
                )
            ):
                count = int(payload.get("disconnect_count", self._session_disconnect_count) or 0)
                self._session_disconnect_count = max(self._session_disconnect_count, count)
                if payload.get("tail_integrity"):
                    self._session_tail_integrity = str(payload["tail_integrity"])
                banner = str(
                    payload.get("banner_text")
                    or f"数据存在断联（已断连 {max(1, self._session_disconnect_count)} 次）"
                )
                self.window.set_disconnect_warning(banner)
            return
        if fresh and role == Role.P2_EMG and any(
            key in payload for key in ("resampling_quality", "reorder_quality", "quality_metrics")
        ):
            if (
                self._state in ("starting", "active", "stopping")
                and payload.get("session_active")
                and payload.get("session_id") == self._session.get("session_id")
                and payload.get("source_kind", self.config.emg.source_kind)
                == self.config.emg.source_kind
            ):
                quality_accepted = True
                if "resampling_quality" in payload:
                    wall_elapsed = (
                        max(0.0, self._clock_fn() - self._session_clock)
                        if self._state == "active"
                        else None
                    )
                    self.window.emg_quality.update_quality(
                        payload["resampling_quality"],
                        preview=False,
                        telemetry=payload,
                        wall_elapsed_sec=wall_elapsed,
                    )
                    self.window.emg_badge.set_value(
                        self.window.emg_quality.arrival_text,
                        self.window.emg_quality.arrival_alert_level,
                    )
            elif (
                self._state == "idle"
                and payload.get("preview_active")
                and not payload.get("session_active")
                and self._emg_preview_active
                and not self._emg_sampling_timer.isActive()
                and self._emg_preview_request in (None, status.correlation_id)
                and (self.config.emg.source_kind != "ble" or (
                    ble_status and self.window.ble_panel.connection_ready
                    and payload.get("first_packet_received") is True
                ))
                and payload.get("source_kind", self.config.emg.source_kind)
                == self.config.emg.source_kind
            ):
                quality_accepted = True
                if "resampling_quality" in payload:
                    self.window.emg_quality.update_quality(
                        payload["resampling_quality"],
                        preview=True,
                        telemetry=payload,
                    )
                    rate = payload["resampling_quality"].get("instant_rate_hz")
                    self.window.emg_badge.set_value(
                        f"预览 {self.window.emg_quality.arrival_text}"
                        if rate is not None
                        else self.window.ble_panel.summary.text(),
                        self.window.emg_quality.arrival_alert_level,
                    )
            if quality_accepted:
                self._update_waveform_wait()
                self._update_emg_diagnostics(payload)
        if event == Event.EMG_QUALITY:
            return
        if (event == Event.SESSION_STOPPED and request == Command.STOP_SESSION
                and self._session.get("require_stop_proof")
                and payload.get("session_id") != self._session.get("session_id")
                and not (self._abort and role in (Role.P2_EMG, Role.P3_VISION)
                         and payload.get("session_id") is None
                         and payload.get("session_active") is False)):
            return
        if (
            role == Role.P2_EMG and event == Event.SESSION_STOPPED
            and request == Command.STOP_SESSION
            and payload.get("session_id") == self._session.get("session_id")
        ):
            # P2 already cleared session_active, but its matched stop proof contains
            # the final flush counters rather than the resumed preview counters.
            self._update_emg_diagnostics(payload)
        if self._motion_request and status.correlation_id == self._motion_request:
            self._motion_timer.stop()
            panel = self.window.task_panel.motion_section
            if event == Event.CONFIG_UPDATED and payload.get("session_id") == self._session.get(
                "session_id"
            ):
                applied = payload.get("motion_config", {})
                if applied.get("settings") == self._motion_sent:
                    for key, value in self._motion_sent.items():
                        setattr(self.config.discrete, key, value)
                    panel.status.setText(
                        f"参数 #{applied['revision']} 已即时生效；当前未完成检测已重置。"
                    )
                else:
                    panel.status.setText("进程返回的参数不一致，请重新应用。")
            else:
                panel.status.setText(f"参数未应用：{payload.get('error', '会话已结束')}")
            self._motion_request = None
            self._motion_sent = None
            panel.apply_button.setEnabled(True)

        if event not in (Event.SCAN_PROGRESS, Event.SESSION_STOPPING) and not (
            event == Event.ERROR
            and request == Command.STOP_SESSION
            and role in (Role.P2_EMG, Role.P3_VISION)
        ):
            self._pending.pop(status.correlation_id, None)

        if event == Event.SESSION_STOPPING and request == Command.STOP_SESSION:
            if payload.get("session_id") == self._session.get("session_id"):
                backfilling = role == Role.P3_VISION and payload.get("stop_state") == "backfilling"
                self.window.live_phase_label.setText(
                    "正在重新识别已保存视频的每一帧…" if backfilling else "正在结束采集，请稍候…"
                )
            return

        if role == Role.P2_EMG and event == Event.SCAN_PROGRESS:
            if status.correlation_id == self._ble_scan_request:
                self.window.ble_panel.set_devices(payload.get("devices", []))
                self.window.ble_panel.set_scan_status(payload.get("message", "扫描中…"), payload)
            return

        if role == Role.P2_EMG and request == Command.DISCOVER_DEVICES:
            self._ble_scan_request = None
            self.window.ble_panel.set_scanning(False)
            count = payload.get("observed_count", len(payload.get("devices", [])))
            matched = payload.get("matched_count", 0)
            scan_error = payload.get("user_message") or "扫描失败。请检查蓝牙后重试。"
            message = scan_error if payload.get("error") else (
                f"扫描{'已停止' if payload.get('cancelled') else '完成'}："
                f"收到 {count} 台 BLE 设备，匹配 {matched} 台。"
            )
            if not count and not payload.get("error"):
                message += (
                    "收到广播但没有有效设备ID。"
                    if payload.get("advertisement_count")
                    else "本轮未收到设备广播。"
                )
            elif count and not matched and not payload.get("error"):
                message += "可在列表中按名称或地址选择，连接时验证服务。"
            self.window.ble_panel.set_devices(payload.get("devices", []))
            self.window.ble_panel.set_scan_status(message, payload)

        if role == Role.P3_VISION:
            if request == Command.PREPARE_CAMERA:
                self._camera_request = None
            if event == Event.CAMERA_PREPARED:
                self._camera_ready = True
                if self._state in ("idle", "stopping"):
                    self._attach_idle_preview(payload)
            elif event == Event.ERROR and (
                request == Command.PREPARE_CAMERA or payload.get("preview_enabled") is False
            ):
                self._camera_ready = False
                self._clear_preview_session()
                self.window.camera_monitor.set_camera_state(
                    "error", str(payload.get("error") or "无法打开摄像头")
                )
                self.window.camera_panel.summary.set_status("预览失败，请重试", "warning")
            if request == Command.PREPARE_CAMERA and self._camera_pending:
                self._camera_timer.start()
            self._refresh_controls()

        if role == Role.P2_EMG and "filter_epochs" in payload:
            self._filter_epochs = payload["filter_epochs"]
        if (role == Role.P2_EMG and "is_connected" in payload
                and self.config.emg.source_kind == "mock"):
            # Link status can arrive while an old session/preview refresh is still
            # draining. Those messages must not clear accepted protocol diagnostics.
            reset_quality = quality_accepted or (
                self._state == "idle" and not payload.get("session_active")
                and not self._emg_sampling_timer.isActive()
                and self._emg_preview_request in (None, status.correlation_id)
                and payload.get("source_kind", self.config.emg.source_kind)
                == self.config.emg.source_kind
            )
            self.window.ble_panel.update_status(
                payload, include_quality=False, reset_quality=reset_quality,
            )
            if (
                self._state == "idle"
                and self._emg_preview_request is None
                and "preview_active" in payload
                and payload.get("source_kind", self.config.emg.source_kind)
                == self.config.emg.source_kind
            ):
                new_preview = bool(payload["preview_active"])
                if new_preview != self._emg_preview_active:
                    self._emg_preview_active = new_preview
                    if new_preview:
                        self.window.emg_quality.set_config(self.config.emg, preview=True)
                        self.window.emg_badge.set_value(self.window.ble_panel.summary.text())
                    else:
                        self.window.emg_quality.set_config(self.config.emg, preview=False)
                        self.window.emg_badge.set_value("—")

        if role == Role.P3_VISION and "diagnostics" in payload:
            motion_fb = payload.get("motion_feedback")
            self._show_motion_feedback(motion_fb)
            self._update_camera_status(payload)
            snap = payload.get("discrete_snapshot")
            self.window.camera_monitor.set_discrete_snapshot(snap)
            self._update_live_motion_card(feedback=motion_fb, discrete_snapshot=snap)
            fps = payload["diagnostics"].get("capture_fps", 0.0)
            preview_ok = bool(payload.get("preview_enabled") and payload["is_streaming"])
            self.window.vision_badge.set_value(
                f"{fps:.1f} FPS"
                if payload.get("session_active")
                else ("预览就绪" if preview_ok else "—")
            )
            if (
                self._state == "active"
                and self._session.get("collection_mode") == "discrete"
                and payload.get("session_id") == self._session.get("session_id")
                and (snap or {}).get("session_completed")
            ):
                self.stop_session()

        if role == Role.P2_EMG:
            is_preview_req = (
                status.correlation_id is not None
                and status.correlation_id == self._emg_preview_request
            )
            if request == Command.CONFIGURE_DEVICE:
                self._finish_device_request(status.correlation_id)
                if event == Event.DEVICE_CONFIGURED and ble_status:
                    if not is_preview_req:
                        self.window.show_notice(
                            "" if payload.get("is_connected") else "腕带已断开。"
                        )
                elif event == Event.DEVICE_CONFIGURED and self.config.emg.source_kind == "mock":
                    if (
                        payload.get("source_kind", self.config.emg.source_kind)
                        == self.config.emg.source_kind
                    ):
                        preview_on = bool(payload.get("preview_active"))
                        self._emg_preview_active = preview_on
                        if preview_on:
                            self.window.emg_quality.set_config(self.config.emg, preview=True)
                            self.window.emg_badge.set_value(self.window.ble_panel.summary.text())
                        else:
                            self.window.emg_quality.set_config(self.config.emg, preview=False)
                            self.window.emg_badge.set_value("—")
                            if not payload.get("is_connected"):
                                self.window.waveform_monitor.clear()
                    if not is_preview_req:
                        self.window.show_notice(
                            "模拟设备已连接。" if payload.get("is_connected")
                            else "模拟设备已断开。"
                        )
            self._refresh_controls()

        if request == Command.DISCOVER_DEVICES and self._connect_after_scan:
            connect = self._connect_after_scan
            self._connect_after_scan = None
            if event != Event.ERROR and not self._closing:
                self._configure_device(connect)

        if request == Command.UPDATE_CONFIG and self._filter_payload is not None:
            self._filter_timer.start()

        if role == Role.P4_STORAGE and request == Command.STOP_SESSION and event in (
            Event.ERROR, Event.SESSION_STOPPED,
        ):
            if not self._abort or event == Event.ERROR:
                summary = build_session_stop_summary(
                    session=self._session,
                    emg_stop=self._stops.get(Role.P2_EMG, {}),
                    vision_stop=self._stops.get(Role.P3_VISION, {}),
                    storage_payload=payload,
                    save_failed=event == Event.ERROR or not payload.get("bundle_summary"),
                )
                if summary["local_path"] and not summary["save_failed"]:
                    self.window.refresh_session_panel_if_created(payload["bundle_summary"])
                self._present_stop_summary(summary)
            self._return_to_idle()
            return

        if event == Event.ERROR:
            message = payload.get("user_message")
            if role == Role.P4_STORAGE:
                _LOG.error("Storage error: %s", payload.get("error", message))
                message = message or "本地存储出现错误。请检查保存目录和可用空间。"
            if not message and role == Role.P2_EMG:
                if self._state != "idle":
                    message = "肌电采集出现错误。请检查设备和采集设置。"
                elif request == Command.DISCOVER_DEVICES:
                    message = "扫描失败。请检查蓝牙后重试。"
                elif self.config.emg.source_kind == "mock":
                    message = "模拟设备操作失败。请检查采样设置后重试。"
                else:
                    message = "预览启动失败。请重新连接腕带。"
            message = message or payload.get("error", "采集进程报告错误。")
            if role == Role.P2_EMG and self._state == "idle":
                self._ble_notice = message
            self.window.show_notice(message, error=True)
            details = []
            for label, value in (
                ("操作", payload.get("operation")),
                ("类型", payload.get("cause_type") or payload.get("error_type")),
                ("诊断码", (payload.get("device_response") or {}).get("err_code")),
                ("错误报告", payload.get("diagnostic_path")),
            ):
                if value is not None and value != "":
                    details.append(f"{label}：{value}")
            if role not in (Role.P2_EMG, Role.P4_STORAGE):
                details.insert(0, str(payload.get("error", message)))
            self.window.notice.setToolTip("\n".join(details))
            if role == Role.P2_EMG:
                _LOG.warning("EMG worker error: %s", payload.get("error", message))
            if fresh and role == Role.P2_EMG and not payload.get("local_validation") and (
                payload.get("preview_active") is False or payload.get("is_connected") is False
            ):
                self._emg_preview_active = False
                self._emg_preview_pending = False
                self._emg_sampling_timer.stop()
                if self._state == "idle":
                    self.window.emg_quality.set_config(self.config.emg, preview=False)
                    self.window.emg_badge.set_value("—")
                    self._refresh_controls()
            if request == Command.START_SESSION and self._state == "starting":
                self._finish_session(abort=True)
            elif (role in (Role.P2_EMG, Role.P4_STORAGE) and payload.get("session_terminal")
                  and payload.get("session_id") == self._session.get("session_id")
                  and self._state in ("starting", "active")):
                self._session_error = True
                self._finish_session(abort=self._state == "starting")
            elif self._state == "stopping":
                self._session_error = True
        elif event == Event.DEVICES_DISCOVERED and role == Role.P2_EMG:
            self.window.ble_panel.set_devices(payload.get("devices", []))
        elif (event == Event.SESSION_STARTED and request == Command.START_SESSION
                and self._state == "starting"):
            if self._closing:
                self._finish_session(abort=True)
            elif role == Role.P4_STORAGE:
                self._request_start(Role.P2_EMG)
            elif role == Role.P2_EMG:
                self.window.waveform_monitor.clear()
                self._p2_session_started = True
                if not quality_accepted:
                    self.window.emg_quality.update_quality({}, telemetry={"session_active": True})
                    self.window.emg_badge.set_value(self.window.emg_quality.arrival_text)
                self._filter_epochs = payload.get("filter_epochs", self._filter_epochs)
                if self._session_participants.includes_vision:
                    self._request_start(Role.P3_VISION)
                else:
                    # emg_only mode: no P3_VISION participant, transition directly to active.
                    self._session_clock = self._clock_fn()
                    self._state = "active"
                    self._refresh_controls()
            else:
                self._session_clock = self._clock_fn()
                self._set_preview_session(payload, status.created_mono_ns)
                self._state = "active"
                self._refresh_controls()
        elif event == Event.SESSION_STOPPED:
            if (
                role == Role.P2_EMG
                and payload.get("session_terminal")
                and payload.get("session_id") == self._session.get("session_id")
                and self._state in ("starting", "active")
            ):
                # DEC-026: P2 ended session on disconnect -> stop remaining producers & pack.
                self._update_emg_diagnostics(payload)
                self._finish_session(abort=False, pre_stopped={Role.P2_EMG: payload})
            elif request == Command.STOP_SESSION and self._state == "stopping":
                self._stops[role] = payload
                if role == Role.P3_VISION:
                    if payload.get("preview_enabled"):
                        self._attach_idle_preview(payload)
                    else:
                        self._clear_preview_session()
                self._finalize_if_ready()

    def _check_workers(self) -> None:
        dead = {
            role
            for role, worker in self.supervisor.workers.items()
            if worker.process.exitcode is not None
            and not (self._closing and role == Role.P3_VISION
                     and worker.process.exitcode == 0 and role in self._stops)
        }
        if dead <= self._failed_roles:
            return
        self._failed_roles = dead
        roles = ", ".join(sorted(role.value for role in dead))
        self.window.show_notice(f"采集进程已退出（{roles}）。请重启客户端。", error=True)
        if self._state in ("starting", "active"):
            self._finish_session(abort=self._state == "starting")
        elif self._state == "stopping":
            for role in (Role.P2_EMG, Role.P3_VISION):
                if role in dead:
                    self._stops[role] = {"session_success": False, "stop_state": "failed"}
            if Role.P4_STORAGE in dead:
                self._return_to_idle()
            elif not self._storage_finalizing:
                self._finalize_if_ready()
        self._refresh_controls()

    def poll(self) -> None:
        if self._startup is not None and self._startup.done():
            try:
                self._startup.result()
            except Exception as exc:
                _LOG.exception("Failed to start acquisition workers")
                self.window.show_notice(f"启动采集进程失败。{exc}", error=True)
            else:
                self._ready = True
                self.window.show_notice("")
                self._send_filter()
                self._discover_cameras()
                if self._prepare_camera_on_start and self.config.collection_mode != "emg_only":
                    self._prepare_camera()
                if self._prepare_emg_on_start and self.config.emg.source_kind == "mock":
                    self._start_emg_preview()
            self._startup = None
            self._refresh_controls()

        if self._ready and self._shutdown is None:
            for status in self.supervisor.drain_status_events(max_items=64, retain=False):
                self.handle_status(status)
            self._expire_ble_preview()
            self._drain_monitor_updates()
            self._check_workers()
            if self._state == "active":
                self._update_readiness_display()
                if self._session.get("collection_mode") == "discrete":
                    limit_sec = int(
                        self._session.get("max_session_duration_sec")
                        or self.config.discrete.max_session_duration_sec
                    )
                    if self._clock_fn() - self._session_clock >= limit_sec:
                        self.stop_session()

        if self._camera_scan is not None and self._camera_scan.done():
            try:
                self.window.camera_panel.set_devices(self._camera_scan.result())
            except Exception as exc:
                self.window.show_notice(f"扫描摄像头失败。{exc}", error=True)
            self._camera_scan = None
            self.window.camera_panel.device_row.refresh.setEnabled(True)

        if self._settings_write is not None and self._settings_write.done():
            try:
                self._settings_write.result()
            except OSError as exc:
                if self._motion_save_inflight:
                    if not self._motion_save_pending:
                        self._motion_defaults = dict(self._motion_defaults_saved)
                    self.window.task_panel.motion_section.status.setText(f"默认值保存失败：{exc}")
                self.window.show_notice(f"保存设置失败。{exc}", error=True)
                _LOG.warning("Failed to save settings: %s", exc)
            else:
                self._motion_defaults_saved = dict(self._settings_snapshot_motion)
                if self._motion_save_inflight:
                    self.window.task_panel.motion_section.status.setText(
                        f"默认值已保存，重启沿用。文件：{self.settings_path}"
                    )
            if self._motion_save_inflight:
                self.window.task_panel.motion_section.save_button.setEnabled(True)
                self._motion_save_inflight = False
            self._settings_write = None
            if self._closing or not self._save_timer.isActive():
                self._save()
        if self._closing:
            self._complete_close()

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.window.close_deferred = True
        self._save_timer.stop()
        self._camera_timer.stop()
        self._emg_sampling_timer.stop()
        self._emg_preview_pending = False
        self._save()
        if self._state == "active":
            self.stop_session()
        elif self._state == "stopping":
            self._cancel_visual_stop_for_close()
        self._refresh_controls()
        self._complete_close()

    def _complete_close(self) -> None:
        if (
            self._startup is not None
            or self._settings_write is not None
            or self._camera_scan is not None
            or self._state != "idle"
        ):
            return
        if self._ready and self._shutdown is None:
            self._shutdown = self._background.submit(self.supervisor.shutdown_all)
            return
        if self._shutdown is not None:
            if not self._shutdown.done():
                return
            try:
                self._shutdown.result()
            except Exception:
                _LOG.exception("Failed to stop acquisition workers")
        self._background.shutdown(wait=False)
        if not self._cloud_closed:
            self.window.shutdown_session_panel_if_created()
            self.window.cloud_upload_manager.shutdown()
            self._cloud_closed = True
        self._clear_preview_session()
        self.window.waveform_monitor.stop()
        self._poll.stop()
        self.window.closing.disconnect(self.close)
        self.window.close_deferred = False
        QTimer.singleShot(0, self.window, self.window.close)
