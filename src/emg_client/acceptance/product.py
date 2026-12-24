"""Run the normal four-process workbench and inspect finalized acceptance bundles."""

from __future__ import annotations

import json
import time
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
) -> None:
    # Imported only for the product suite: link diagnostics also work without a display server.
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController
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
        config.discrete.action_window_sec = 0.2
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
        def shutdown_all(self, timeout_sec=None):
            # A cancelled native scan/connect can take longer than the normal 5s shutdown.
            # Continuing phase1 also includes bounded subscribe/battery/cmd7 operations.
            if timeout_sec is None:
                timeout_sec = 60.0 if probe_before_product else 35.0
            return super().shutdown_all(timeout_sec=timeout_sec)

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
    if gatt_probe is not None:
        # Preserve normal startup/READY/P2 dispatch but disallow unrelated operator actions.
        window.setEnabled(False)
    controller.start()

    def wait(predicate, timeout=30.0, *, closing=False):
        deadline = time.monotonic() + timeout
        while not predicate():
            app.processEvents()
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
            print(
                f"产品采集：保持{hand_name}在摄像头内。"
                "离散第 1 个动作移动后停稳，第 2 个保持静止。",
                flush=True,
            )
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
        sessions = [("continuous", None)] + [
            (label, motion) for motion in modes for label in ("fast_transition", "fixed_window")
        ]
        for label, motion in sessions:
            suffix = "_" + motion if motion_modes == "both" and motion else ""
            with evidence.phase("product_" + label + suffix) as phase:
                phase["motion_mode"] = motion
                previous = latest.get((ProcessRole.P4_STORAGE, StatusEventType.SESSION_STOPPED), {})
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
                previous_paths = set((evidence.path / "sessions").glob("*.zip"))
                task.mode.setCurrentIndex(
                    task.mode.findData("continuous" if label == "continuous" else "discrete")
                )
                if label != "continuous":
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
                task.start_button.click()
                wait(task.stop_button.isEnabled, timeout=60)
                started = latest[(ProcessRole.P2_EMG, StatusEventType.SESSION_STARTED)]
                phase["p2_start"] = started
                if label == "continuous":
                    end = time.monotonic() + continuous_seconds
                    wait(lambda end=end: time.monotonic() >= end, timeout=continuous_seconds + 5)
                    task.stop_button.click()
                wait(
                    lambda previous_paths=previous_paths: bool(
                        set((evidence.path / "sessions").glob("*.zip")) - previous_paths
                    ),
                    timeout=120,
                )
                wait(task.start_button.isEnabled)
                stopped = latest[(ProcessRole.P2_EMG, StatusEventType.SESSION_STOPPED)]
                stored = latest[(ProcessRole.P4_STORAGE, StatusEventType.SESSION_STOPPED)]
                artifact = inspect_bundle(
                    Path(stored["bundle_summary"]["zip_path"]), expected_emg=config.emg,
                )
                p2_count = (
                    stopped["sample_accounting"]["enqueued"]
                    - started["sample_accounting"]["enqueued"]
                )
                p4_count = (
                    stored["queue_accounting"]["emg_sample_accounting"]["consumed"] - p4_before
                )
                standardized_count = stopped["standardized_rows"] - started["standardized_rows"]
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
                artifact["checks"]["hand_side"] = artifact["manifest"]["hand_side"] == hand_side
                if config.vision.record_raw_video:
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
                if "notification_accounting" in stopped:
                    before = started["notification_accounting"]
                    after = stopped["notification_accounting"]
                    artifact["checks"]["ble_notifications_preserved"] = (
                        after["overflow"] == before["overflow"]
                        and after["discarded"] == before["discarded"]
                        and after["pending"] == 0
                    )
                if label != "continuous":
                    artifact["checks"]["all_trials_recorded"] = (
                        artifact["quality"]["discrete_events_received"] == 2
                    )
                phase.update(
                    p2_stop=stopped,
                    p4_stop=stored,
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
            window.close()
            wait(lambda: not window.isVisible(), timeout=70 if probe_before_product else 45,
                 closing=True)
            evidence.report["cleanup"]["workers"] = {
                role.value: worker.process.exitcode for role, worker in supervisor.workers.items()
            }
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
            review = review_run(evidence.path)
            existing = {artifact["path"] for artifact in evidence.report["artifacts"]}
            evidence.report["artifacts"].extend(
                artifact for artifact in review["artifacts"] if artifact["path"] not in existing
            )
            evidence.report.update(
                {key: value for key, value in review.items() if key != "artifacts"}
            )
            evidence.save()
