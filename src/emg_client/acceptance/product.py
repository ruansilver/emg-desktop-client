"""Run the normal four-process workbench and inspect finalized acceptance bundles."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from emg_client.acceptance.evidence import (
    AcceptanceFailure,
    EvidenceRun,
    inspect_bundle,
    review_run,
)
from emg_client.config.models import AppConfig, GestureLabelItem
from emg_client.contracts.ipc import ProcessRole, StatusEventType
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import detect_host_platform
from emg_client.storage.upload_eligibility import MAX_UPLOAD_DURATION_SEC


def _cpu_seconds(pid: int) -> float | None:
    """Read user + system time for this PID only (100% represents one logical core)."""
    if pid == os.getpid():
        return time.process_time()
    if detect_host_platform() == HostPlatform.LINUX:
        try:
            # comm may contain spaces and parentheses. Fields 14/15 follow field 2 (comm).
            fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
            return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        except (OSError, IndexError, ValueError):
            pass
    return None


def _cpu_percent(before: dict, after: dict, seconds: float) -> dict:
    return {
        role: round((value - before[role]) * 100 / seconds, 2)
        if value is not None and before[role] is not None and seconds > 0 else None
        for role, value in after.items()
    }


class _CaptureMetrics:
    """Observe the live session at 1 Hz without polling any worker or adding IPC."""

    def __init__(self, supervisor, monitor, zoom, phase, session_id):
        self.monitor = monitor
        self.zoom = zoom
        self.session_id = session_id
        self.phase = phase
        phase["runtime_samples"] = []
        phase["process_ids"] = {
            ProcessRole.P1_GUI.value: os.getpid(),
            **{role.value: worker.process.pid for role, worker in supervisor.workers.items()},
        }
        monitor.reset_display_age()
        if zoom is not None:
            zoom.reset_display_age()
        self.start = self.previous = time.monotonic()
        self.initial = self.last = self._read_cpu()
        self.next_sample = self.start + 1

    def _read_cpu(self):
        return {role: _cpu_seconds(pid) for role, pid in self.phase["process_ids"].items()}

    def sample(self, p2: dict, *, final: bool = False):
        now = time.monotonic()
        if now < self.next_sample and not final:
            return
        current = self._read_cpu()
        snapshot = {
            "elapsed_s": round(now - self.start, 3),
            "display_age_ms": self.monitor.display_age_snapshot(),
            "dequeue_lag_ms": _dequeue_lag(p2) if p2.get("session_id") == self.session_id else None,
        }
        if self.zoom is not None:
            snapshot["zoom_display_age_ms"] = self.zoom.display_age_snapshot()
        # Keep a partial interval for short discrete trials, but avoid a near-zero final
        # interval when the stop command coincides with a scheduled observation.
        if not final or not self.phase["runtime_samples"] or now - self.previous > 0.1:
            self.phase["runtime_samples"].append({
                **snapshot, "cpu_percent": _cpu_percent(self.last, current, now - self.previous),
            })
        if final:
            self.phase.update(snapshot, cpu_percent=_cpu_percent(
                self.initial, current, now - self.start,
            ))
        self.previous, self.last = now, current
        self.next_sample = self.start + int(now - self.start) + 1


def _dequeue_lag(p2: dict) -> dict | None:
    # The regular Mock source has no BLE callback queue. Null means unobserved, never 0 ms.
    return p2.get("ble_link_diagnostics", {}).get("dequeue_lag_ms")


def _ble_preserved(before: dict, after: dict, stop: dict, *, keep_preview: bool) -> bool:
    return (
        after["overflow"] == before["overflow"]
        and after["discarded"] == before["discarded"]
        and (stop.get("mark_drain_completed") is True if keep_preview else after["pending"] == 0)
    )


def _device_stats_clean(stop: dict) -> bool:
    end = stop.get("device_stats_end") or {}
    start = stop.get("device_stats_start")
    if start is None:
        # Only a fresh START_STREAM has a known zero baseline. The frozen terminal
        # snapshot must then cover [0, end_slot), never a preview MARK interval.
        if ("mark_start_slot" in stop or not isinstance(stop.get("end_slot"), int)
                or stop["end_slot"] != stop.get("planned_slots_s")
                or end.get("page0", {}).get("total_sched_slots") != stop["end_slot"]):
            return False
    return (
        all(all(snapshot.get(page) for page in ("page0", "page1", "page2"))
            for snapshot in ((start, end) if start is not None else (end,)))
        and all(stop.get(field) == 0 for field in (
            "delta_missed", "delta_spi_err", "delta_ring_drop", "delta_tx_drop",
            "delta_timing_anomaly",
        ))
    )


def run_product(
    evidence: EvidenceRun,
    *,
    mode: str,
    device_id: str | None,
    sample_rate: int,
    tick_unit: str = "us",
    scan_adapter: str | None = None,
    config_path: Path | None = None,
    continuous_seconds: float = 15,
    keep_open: bool = False,
    gatt_probe: dict | None = None,
    probe_before_product: bool = False,
    motion_modes: str = "configured",
    hand_side: str = "right",
    product_modes: str = "continuous_and_discrete",
    vision_resolution: str | None = None,
    waveform_profile: str = "default",
) -> None:
    # Imported only for the product suite: link diagnostics also work without a display server.
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController
    from emg_client.gui.waveform_model import WAVEFORM_LAYERS
    from emg_client.processes.supervisor import ProcessSupervisor

    if hand_side not in {"left", "right"}:
        raise ValueError("Product hand_side must be left or right")
    if probe_before_product:
        if gatt_probe is not None or keep_open:
            raise ValueError("Probe-to-product requires its own bounded product run")
        device_id = device_id or ("AA:BB:CC:DD:EE:01" if mode == "mock" else None)
        gatt_probe = {"directory": str(evidence.path), "mode": mode,
                      "device_id": device_id, "adapter": scan_adapter or "hci0",
                      "continue_to_product": True}
        evidence.report["same_connection_acceptance"] = {
            "requested": True, "status": "pending", "application_reconnect": False,
            "hci_validation": "pending_until_final_capture",
        }
    config = AppConfig.load_json(config_path) if config_path else AppConfig()
    config.collection_mode = (
        "continuous" if product_modes in ("continuous_and_discrete", "all") else product_modes
    )
    if config.collection_mode != "emg_only":
        config.emg_only_auto_resume_on_disconnect = False
    config.data_root_dir = str(evidence.path / "sessions")
    config.emg.source_kind = "mock" if mode == "mock" else "ble"
    config.emg.target_device_id = (
        None if mode == "mock" and not probe_before_product else device_id)
    config.emg.sample_rate_hz = sample_rate
    if config.emg.resampler.target_sample_rate_hz > sample_rate:
        config.emg.resampler = replace(config.emg.resampler, target_sample_rate_hz=sample_rate)
    nyquist_cap = config.emg.resampler.target_sample_rate_hz / 2.0 - 10.0
    if config.emg.bandpass_high_hz > nyquist_cap:
        config.emg.bandpass_high_hz = max(config.emg.bandpass_low_hz + 10.0, nyquist_cap)
    config.emg.tick_unit = tick_unit
    if scan_adapter is not None:
        config.emg.bluez_adapter = scan_adapter
    config.vision.shm_preview_name = "acceptance_" + evidence.path.name.replace("-", "_")
    config.discrete.labels = [
        GestureLabelItem(1, "移动手部后停稳"),
        GestureLabelItem(2, "保持静止等待超时"),
    ]
    config.discrete.max_actions_per_session = 2
    if mode == "mock":
        config.vision.source_kind = "synthetic"
        config.vision.width, config.vision.height = 64, 48
        config.vision.target_fps = 30
        config.discrete.start_pause_sec = 0.05
        config.discrete.prepare_countdown_sec = 0.05
        # At 30 FPS a 200 ms window can leave <130 ms of usable still-hand evidence
        # after frame alignment and scheduler jitter. Keep the real detector thresholds.
        config.discrete.action_window_sec = 0.4
        config.discrete.fast_transition_delay_sec = 0.05
    else:
        if not device_id:
            raise AcceptanceFailure(
                "no_target", "Product real mode requires --device-id or link suite"
            )
        config.vision.source_kind = "opencv"
        if config_path is None:
            config.vision.width, config.vision.height = 1280, 720
            config.vision.target_fps = 30
    if vision_resolution is not None:
        config.vision.width, config.vision.height = {
            "720p": (1280, 720), "1080p": (1920, 1080),
        }[vision_resolution]
        config.vision.target_fps = 30
    config.validate()
    settings = evidence.path / "product-settings.json"
    config.save_json(settings)
    evidence.report["product_config"] = config.to_dict()
    evidence.report["product_hand_side"] = hand_side
    evidence.report["motion_validation"] = (
        "not_evaluated_simulated" if mode == "mock" else "operator_review_required"
    )
    evidence.save()
    app = QApplication.instance() or QApplication([])
    window = EmgMainWindow(config)
    window.task_panel.hand_side.setCurrentIndex(
        window.task_panel.hand_side.findData(hand_side)
    )
    class ProbeSupervisor(ProcessSupervisor):
        def shutdown_all(
            self,
            timeout_sec: float | None = None,
            *,
            storage_timeout_sec: float | None = None,
            retain: bool = True,
        ):
            # A cancelled native scan/connect can take longer than the normal 15s shutdown.
            # Continuing phase1 also includes bounded subscribe/battery/cmd7 operations.
            if timeout_sec is None:
                timeout_sec = 60.0 if probe_before_product else 35.0
            if storage_timeout_sec is None:
                storage_timeout_sec = 15.0
            return super().shutdown_all(
                timeout_sec=timeout_sec,
                storage_timeout_sec=storage_timeout_sec,
                retain=retain,
            )

    supervisor_class = ProbeSupervisor if gatt_probe is not None else ProcessSupervisor
    supervisor = supervisor_class(AppConfig.from_dict(config.to_dict()))
    controller = WorkbenchController(
        window, supervisor, settings,
        prepare_camera_on_start=gatt_probe is None or probe_before_product,
        prepare_emg_on_start=gatt_probe is None,
    )
    latest: dict[tuple, dict] = {}
    errors: list[str] = []
    phase1_ready = False

    def observe(status):
        latest[(status.source_role, status.event_type)] = status.payload
        with (evidence.path / "product-status.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(asdict(status), ensure_ascii=False) + "\n")
        if status.event_type == StatusEventType.ERROR:
            errors.append(str(status.payload.get("error")))
        if (probe_before_product and phase1_ready and status.source_role == ProcessRole.P2_EMG
                and status.payload.get("is_connected") is False):
            errors.append("The retained diagnostic connection was lost; stopping this run")

    controller.status_received.connect(observe)
    window.show()
    monitor = window.waveform_monitor
    zoom = None
    if waveform_profile == "none":
        monitor.stop()
        monitor.hide()
    elif waveform_profile in ("three_layer", "zoom"):
        monitor.set_visible_layers(WAVEFORM_LAYERS)
        if waveform_profile == "zoom":
            zoom = window.open_emg_zoom_dialog().monitor
    evidence.report["waveform"] = {
        "profile": waveform_profile, "layers": list(monitor.visible_layers),
        "channels": monitor.channels, "refresh_hz": config.gui.waveform_refresh_hz,
        "zoom_open": zoom is not None,
    }
    if gatt_probe is not None:
        # Preserve normal startup/READY/P2 dispatch but disallow unrelated operator actions.
        window.setEnabled(False)
    controller.start()

    def wait(predicate, timeout=30.0, *, closing=False, metrics=None):
        deadline = time.monotonic() + timeout
        while not predicate():
            app.processEvents()
            if metrics is not None:
                metrics.sample(latest.get((ProcessRole.P2_EMG, StatusEventType.HEARTBEAT), {}))
            if not closing:
                if not window.isVisible() or controller._closing:
                    raise AcceptanceFailure("cancelled", "Workbench closed by operator")
                if errors:
                    raise AcceptanceFailure("product_error", errors[-1])
                if controller._failed_roles:
                    raise AcceptanceFailure("product_error", "A capture worker exited")
            if time.monotonic() >= deadline:
                raise AcceptanceFailure("product_timeout", "Timed out waiting for workbench state")
            time.sleep(0.01)

    try:
        task = window.task_panel
        with evidence.phase("product_startup"):
            wait(
                lambda: controller._ready
                and not controller._camera_request
                and not controller._emg_preview_request
            )
            if gatt_probe is not None:
                from emg_client.contracts.ipc import ControlCommandType

                for status in supervisor.received_events:
                    observe(status)
                    evidence.event("worker_startup_status", status.created_mono_ns,
                                   status=asdict(status))
                evidence.event("all_workers_ready")
                controller._request_device(ControlCommandType.CONFIGURE_DEVICE, {
                    "connect": True, "emg_config": asdict(config.emg),
                    "gatt_probe": gatt_probe,
                })
                wait(lambda: "gatt_probe" in latest.get((
                    ProcessRole.P2_EMG, StatusEventType.DEVICE_CONFIGURED,
                ), {}), timeout=90 if probe_before_product else 65)
                result = latest[(ProcessRole.P2_EMG, StatusEventType.DEVICE_CONFIGURED)][
                    "gatt_probe"
                ]
                evidence.report["gatt_probe"] = result
                evidence.save()
                expected = "product_phase1_ready" if probe_before_product else "gatt_hold_completed"
                if result["outcome"] != expected:
                    raise AcceptanceFailure(result["outcome"], result.get("error", "GATT failed"))
                if not probe_before_product:
                    return
                phase1_ready = True
                evidence.event("product_resuming_on_existing_connection")
                window.setEnabled(True)
            hand_name = "左手" if hand_side == "left" else "右手"
            if product_modes == "emg_only":
                print("仅采集肌电，本场无需摄像头。", flush=True)
            else:
                print(f"产品采集时请保持{hand_name}在摄像头内。", flush=True)
            if not probe_before_product and window.ble_panel.connect_button.text() == "连接":
                window.ble_panel.connect_button.click()
            wait(
                lambda: window.ble_panel.connect_button.text() == "断开"
                and not controller._device_busy,
                timeout=60,
            )

        modes = ("whole_hand", "finger_wrist") if motion_modes == "both" else (
            config.discrete.motion_mode,
        )
        sessions = []
        if product_modes in ("continuous_and_discrete", "continuous", "all"):
            sessions.append(("continuous", None))
        if product_modes in ("continuous_and_discrete", "discrete", "all"):
            sessions.extend((label, motion) for motion in modes
                            for label in ("fast_transition", "fixed_window"))
        if product_modes in ("emg_only", "all"):
            sessions.append(("emg_only", None))
        for label, motion in sessions:
            suffix = "_" + motion if motion_modes == "both" and motion else ""
            with evidence.phase("product_" + label + suffix) as phase:
                phase["motion_mode"] = motion
                collection_mode = "discrete" if motion else label
                phase["collection_mode"] = collection_mode
                previous = latest.get((ProcessRole.P4_STORAGE, StatusEventType.SESSION_STOPPED), {})
                previous_p2 = latest.get((ProcessRole.P2_EMG, StatusEventType.SESSION_STOPPED), {})
                p4_before = (
                    previous.get("queue_accounting", {})
                    .get("emg_sample_accounting", {})
                    .get("consumed", 0)
                )
                p4_standardized_before = (
                    previous.get("queue_accounting", {})
                    .get("standardized_accounting", {})
                    .get("consumed", 0)
                )
                task.mode.setCurrentIndex(task.mode.findData(collection_mode))
                if label == "emg_only" and ProcessRole.P3_VISION in supervisor.workers:
                    # In the combined run, release the previous session's camera preview too.
                    controller._clear_preview_session()
                    exit_code = supervisor.stop_worker(ProcessRole.P3_VISION)
                    evidence.report["cleanup"]["workers"] = {ProcessRole.P3_VISION.value: exit_code}
                    if exit_code != 0:
                        raise AcceptanceFailure("cleanup_failed", "Vision worker failed to stop")
                if motion:
                    task.motion_mode.setCurrentIndex(task.motion_mode.findData(motion))
                    task.motion_section.apply_button.click()
                    instruction = ("整手左右或前后平移后停稳" if motion == "whole_hand"
                                   else "弯曲手指或转动手腕后停稳")
                    task.catalog.update_label(1, name=instruction)
                    task.catalog.apply_to_config(task.config)
                    print(f"{label} / {instruction}：第1项做动作，第2项保持静止。", flush=True)
                    task.sub_mode.setCurrentIndex(task.sub_mode.findData(label))
                    task.trial_count.setValue(2)
                    task.strategy.setCurrentIndex(task.strategy.findData("sequential"))
                    task.generate_button.click()
                wait(task.start_button.isEnabled)
                task.start_button.click()
                wait(task.stop_button.isEnabled, timeout=60)
                started = latest[(ProcessRole.P2_EMG, StatusEventType.SESSION_STARTED)]
                phase["p2_start"] = started
                metrics = _CaptureMetrics(supervisor, monitor, zoom, phase, started["session_id"])
                if motion:
                    wait(lambda: controller._state != "active",
                         timeout=config.discrete.max_session_duration_sec + 5, metrics=metrics)
                else:
                    phase["requested_active_seconds"] = continuous_seconds
                    end = time.monotonic() + continuous_seconds
                    wait(lambda end=end: time.monotonic() >= end or controller._state != "active",
                         timeout=continuous_seconds + 5, metrics=metrics)
                metrics.sample(latest.get((ProcessRole.P2_EMG, StatusEventType.HEARTBEAT), {}),
                               final=True)
                if not motion:
                    phase["stopped_by_timer"] = controller._state == "active"
                    if phase["stopped_by_timer"]:
                        task.stop_button.click()
                # P4 may spend minutes finalizing a 30 min or 1 h ZIP on a slow disk.
                wait(lambda: controller._state == "idle", timeout=max(120, continuous_seconds))
                stopped = latest[(ProcessRole.P2_EMG, StatusEventType.SESSION_STOPPED)]
                stored = latest[(ProcessRole.P4_STORAGE, StatusEventType.SESSION_STOPPED)]
                phase["dequeue_lag_ms"] = _dequeue_lag(stopped)
                phase["p2_stop"] = stopped
                phase["p4_stop"] = stored
                if stored is previous or not stored.get("bundle_summary"):
                    raise AcceptanceFailure("product_error", "Storage returned no new ZIP")
                # Keep the GUI draining preview/status while streaming a long archive.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    inspection = pool.submit(
                        inspect_bundle, Path(stored["bundle_summary"]["zip_path"]),
                        expected_emg=config.emg,
                    )
                    wait(inspection.done, timeout=max(120, continuous_seconds))
                    artifact = inspection.result()
                # Both queues are process-wide. MARK responses may already have delivered
                # in-session samples before P2 emitted SESSION_STARTED.
                p2_count = (
                    stopped["sample_accounting"]["enqueued"]
                    - previous_p2.get("sample_accounting", {}).get("enqueued", 0)
                )
                p4_count = (
                    stored["queue_accounting"]["emg_sample_accounting"]["consumed"] - p4_before
                )
                standardized_count = (
                    stopped["standardized_rows"] - previous_p2.get("standardized_rows", 0)
                )
                stored_standardized = (
                    stored["queue_accounting"]["standardized_accounting"]["consumed"]
                    - p4_standardized_before
                )
                artifact["checks"]["p2_p4_csv_equal"] = (
                    p2_count == p4_count == artifact["csv_rows"]["emg_raw.csv"]
                    and standardized_count == stored_standardized == artifact["csv_rows"]["emg.csv"]
                )
                artifact["checks"]["p2_no_overflow"] = all(
                    stopped[key]["drop_overflow"] == started[key]["drop_overflow"]
                    for key in ("sample_accounting", "standardized_accounting")
                )
                artifact["checks"]["source_kind"] = (
                    artifact["quality"]["source_kind"] == config.emg.source_kind
                )
                artifact["checks"]["mode"] = artifact["manifest"]["mode"] == collection_mode
                artifact["checks"]["requested_rate"] = (
                    started["sample_rate_hz"] == artifact["manifest"]["hardware_sample_rate_hz"]
                    == sample_rate
                )
                artifact["checks"]["hand_side"] = artifact["manifest"]["hand_side"] == (
                    "unknown" if collection_mode == "emg_only" else hand_side
                )
                if config.vision.record_raw_video and collection_mode != "emg_only":
                    recording = artifact["quality"].get("video_recording") or {}
                    artifact["checks"]["video_finalized"] = bool(
                        recording.get("enabled") and recording.get("finalized")
                        and recording.get("video_path") and recording.get("frames_csv_path")
                        and Path(recording["video_path"]).is_file()
                        and Path(recording["frames_csv_path"]).is_file()
                    )
                    artifact["checks"]["video_frames_preserved"] = (
                        recording.get("written_frames", 0) > 0
                        and recording.get("written_frames") == recording.get("submitted_frames")
                        and recording.get("dropped_frames") == recording.get("write_errors") == 0
                    )
                stop = artifact["quality"]["emg_quality_metrics"].get("stop_command", {})
                if "notification_accounting" in stopped:
                    before = started["notification_accounting"]
                    after = stopped["notification_accounting"]
                    artifact["checks"]["ble_notifications_preserved"] = _ble_preserved(
                        before, after, stop, keep_preview=stopped["preview_active"],
                    )
                if mode == "real" or probe_before_product:
                    artifact["checks"].update(
                        s_u_w_equal=artifact["slot_accounting"]["s_u_w_equal"] is True,
                        device_stats_clean=_device_stats_clean(stop),
                        tail_verified=artifact["manifest"]["tail_integrity"] == "verified",
                        uninterrupted=stopped["disconnect_count"] == 0,
                    )
                if mode == "real":
                    expected_gate = "eligible"
                    if collection_mode == "emg_only":
                        expected_gate = "local_only_emg_only"
                    elif (collection_mode == "continuous"
                          and continuous_seconds == MAX_UPLOAD_DURATION_SEC
                          and artifact["manifest"]["recording_duration_sec"]
                          > MAX_UPLOAD_DURATION_SEC):
                        # The 1 h EXP-01 run can exceed the upload limit during finalization.
                        expected_gate = "local_only_duration_exceeded"
                    artifact["checks"]["upload_gate"] = (
                        artifact["manifest"]["upload_eligibility"] == expected_gate
                    )
                if motion:
                    artifact["checks"]["all_trials_recorded"] = (
                        artifact["quality"]["discrete_events_received"] == 2
                    )
                else:
                    artifact["checks"]["duration_reached"] = (
                        phase["stopped_by_timer"]
                        and artifact["manifest"]["recording_duration_sec"] >= continuous_seconds
                    )
                phase.update(
                    p2_enqueued_delta=p2_count,
                    p4_consumed_delta=p4_count,
                    p2_standardized_delta=standardized_count,
                    p4_standardized_delta=stored_standardized,
                    artifact_path=artifact["path"],
                )
                evidence.report["artifacts"].append(artifact)
                failed = [key for key, passed in artifact["checks"].items() if not passed]
                if failed:
                    detail = artifact["check_errors"].get(failed[0], "")
                    raise AcceptanceFailure(
                        "artifact_invalid", "Bundle checks failed: " + ", ".join(failed)
                        + (f" ({detail})" if detail else ""),
                    )

        if keep_open:
            print(
                "采集包已生成。可在“实验数据”中登录、上传和打开回放；关闭窗口结束并保存报告。",
                flush=True,
            )
            # Qt keeps polling acquisition and uploads while the operator uses the normal UI.
            while window.isVisible():
                app.processEvents()
                time.sleep(0.02)
    finally:
        try:
            if gatt_probe is not None:
                # P2 polls this during scan/hold and at the connect/read boundaries.
                (evidence.path / "cancel-probe").touch()
            close_started = time.monotonic()
            window.close()
            try:
                wait(
                    lambda: not window.isVisible(),
                    timeout=85 if probe_before_product else 50,
                    closing=True,
                )
            finally:
                evidence.report["cleanup"]["shutdown_elapsed_s"] = round(
                    time.monotonic() - close_started, 3,
                )
            evidence.report["cleanup"].setdefault("workers", {}).update({
                role.value: worker.process.exitcode for role, worker in supervisor.workers.items()
            })
            if probe_before_product:
                evidence.report["same_connection_acceptance"]["worker_cleanup"] = dict(
                    evidence.report["cleanup"]["workers"])
                for status in supervisor.received_events:
                    if (status.source_role == ProcessRole.P2_EMG
                            and status.event_type == StatusEventType.SHUTTING_DOWN):
                        evidence.report["same_connection_acceptance"]["p2_final"] = status.payload
            if any(code != 0 for code in evidence.report["cleanup"]["workers"].values()):
                raise AcceptanceFailure("cleanup_failed", "A worker exited with a nonzero status")
        finally:
            if any(worker.process.is_alive() for worker in supervisor.workers.values()):
                evidence.report["cleanup"]["forced_worker_shutdown"] = True
                supervisor.shutdown_all(timeout_sec=5)
            window.deleteLater()
            QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
            app.processEvents()
            existing = {artifact["path"] for artifact in evidence.report["artifacts"]}
            review = review_run(evidence.path, already_inspected=existing)
            evidence.report["artifacts"].extend(
                artifact for artifact in review["artifacts"] if artifact["path"] not in existing
            )
            evidence.report.update(
                {key: value for key, value in review.items() if key != "artifacts"}
            )
            evidence.save()
