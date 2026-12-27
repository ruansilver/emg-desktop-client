"""CLI entrypoint for EMG Desktop Client."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from emg_client import __version__


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emg-desktop-client",
        description="Cross-platform native desktop EMG & high-framerate vision data collector",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to JSON configuration file",
    )
    parser.add_argument(
        "--headless-smoke",
        action="store_true",
        help="Run headless PySide6 and 4-process spawn smoke check and exit",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Print a JSON platform compatibility report and exit",
    )
    parser.add_argument(
        "--list-cameras", action="store_true",
        help="Print detected cameras as JSON without opening video streams and exit",
    )
    parser.add_argument(
        "--platform",
        choices=("linux", "windows", "macos"),
        default=None,
        help="Override the detected platform for offline compatibility checks",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    from emg_client.config.models import AppConfig
    from emg_client.logging_setup import configure_process_logging
    from emg_client.platform_adapters.registry import get_platform_bundle

    logger = configure_process_logging(process_role="P1-GUI")
    if args.list_cameras:
        import json
        from dataclasses import asdict

        devices = get_platform_bundle().camera.discover_devices()
        print(json.dumps([asdict(device) for device in devices], ensure_ascii=False, indent=2))
        return 0
    config_path = args.config

    if args.headless_smoke or args.self_check:
        try:
            config = AppConfig.load_json(args.config) if args.config else AppConfig()
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            from emg_client.config.models import LegacyConfigConflict
            from emg_client.platform_adapters.registry import detect_host_platform
            from emg_client.platform_adapters.self_check import StartupCheck, StartupCheckReport

            detail = f"{config_path}\n{exc}"
            if isinstance(exc, LegacyConfigConflict):
                detail += "\n请用图形界面打开此配置，修正并保存后再自检。"
            report = StartupCheckReport(
                platform=args.platform or detect_host_platform().value,
                checks=(StartupCheck("configuration", "error", detail),),
                camera_backend="not_checked", ble_backend="not_checked",
                accelerator_delegate="not_checked",
            )
            print(report.to_json())
            return 1
    else:
        from PySide6.QtCore import QStandardPaths
        from PySide6.QtWidgets import QApplication

        app = QApplication([sys.argv[0]])
        app.setApplicationName("emg-desktop-client")
        location = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppConfigLocation
        )
        settings_path = Path(location) / "settings.json"
        config_path = args.config or settings_path
        if args.config or config_path.exists():
            from emg_client.gui.config_repair import load_startup_config

            config = load_startup_config(config_path, default_settings=args.config is None)
            if config is None:
                return 1
        else:
            config = AppConfig()

    if getattr(sys, "frozen", False):
        from emg_client.platform_adapters.packaged_runtime import packaged_data_root

        existing_config = config_path if config_path is not None and config_path.exists() else None
        config.data_root_dir = packaged_data_root(config.data_root_dir, existing_config)

    if args.self_check:
        from emg_client.platform_adapters.self_check import run_startup_self_check

        report = run_startup_self_check(config, target=args.platform)
        print(report.to_json())
        return 0 if report.passed else 1

    bundle = get_platform_bundle()
    accel = bundle.accelerator.resolve(
        preference=config.vision.accelerator_preference,
        requested_workers=config.vision.mediapipe_workers,
    )
    logger.info(
        "Platform=%s CameraBackend=%s BleBackend=%s Delegate=%s(workers=%d)",
        bundle.platform.value,
        bundle.camera.backend_name(),
        bundle.ble.backend_name(),
        accel.selected_delegate,
        accel.recommended_cpu_workers,
    )

    if args.headless_smoke:
        from emg_client.gui.app import run_offscreen_smoke
        from emg_client.processes.supervisor import WORKER_ROLES, ProcessSupervisor

        gui_result = run_offscreen_smoke(config=config)
        supervisor = ProcessSupervisor(config=config)
        try:
            ready_pids = supervisor.start_all()
            pongs = supervisor.ping_all()
        finally:
            exit_codes = supervisor.shutdown_all()

        passed = (
            ready_pids.keys() == pongs.keys() == exit_codes.keys() == set(WORKER_ROLES)
            and all(code == 0 for code in exit_codes.values())
        )
        if getattr(sys, "frozen", False):
            from emg_client.platform_adapters.packaged_runtime import check_packaged_model

            logger.info("Packaged model inference passed: %s", check_packaged_model())
        log_result = logger.info if passed else logger.error
        log_result(
            "Headless smoke %s: gui=%s ready=%s pongs=%d exits=%s",
            "passed" if passed else "failed",
            gui_result["platform_name"],
            {k.value: v for k, v in ready_pids.items()},
            len(pongs),
            {k.value: v for k, v in exit_codes.items()},
        )
        return 0 if passed else 1

    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController
    from emg_client.processes.supervisor import ProcessSupervisor

    window = EmgMainWindow(config=config)
    supervisor = ProcessSupervisor(config=AppConfig.from_dict(config.to_dict()))
    controller = WorkbenchController(window, supervisor, config_path)
    window.show()
    controller.start()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
