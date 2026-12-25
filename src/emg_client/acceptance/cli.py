"""CLI for Mock rehearsals, operator-run real BLE acceptance, and evidence-only reviews."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from emg_client.acceptance.ble import LinkAcceptance, LinkOptions
from emg_client.acceptance.evidence import EvidenceRun, review_run, write_json
from emg_client.acceptance.host_scan import HciMonitor, host_bluetooth_snapshot, inspect_hci_trace
from emg_client.emg.contracts import BleConstants, BleDeviceConfig
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import detect_host_platform


def positive_seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0 or number > 300:
        raise argparse.ArgumentTypeError("duration must be finite and in (0, 300] seconds")
    return number


def positive_collection_seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0 or number > 3600:
        raise argparse.ArgumentTypeError("duration must be finite and in (0, 3600] seconds")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "S018 BLE acceptance. Default: Mock only. --mode real is for manual local execution."
        )
    )
    parser.add_argument("--mode", choices=("mock", "real"), default="mock")
    parser.add_argument(
        "--suite",
        choices=("all", "link", "product", "scan", "connect"),
        default="all",
        help="scan: discovery only; connect: GATT discovery/MTU only, no FAD commands or sampling",
    )
    parser.add_argument(
        "--device-id", help="Exact MAC/CoreBluetooth UUID; connect on first detection"
    )
    parser.add_argument("--device-name", default="wristband2")
    parser.add_argument("--sample-rate", type=int, default=2000)
    parser.add_argument(
        "--max-pkt-n",
        type=int,
        default=BleConstants.FAD3_DEFAULT_MAX_N,
        help=(
            f"V5 SET_CONFIG max_pkt_n ({BleConstants.FAD3_MIN_N}..{BleConstants.FAD3_ABS_MAX_N}; "
            f"default {BleConstants.FAD3_DEFAULT_MAX_N})"
        ),
    )
    parser.add_argument(
        "--notch-mode",
        choices=("none", "single", "comb"),
        default="none",
        help="P2 EMG notch filter mode (default: none)",
    )
    parser.add_argument(
        "--notch-freq",
        type=float,
        default=50.0,
        help="P2 EMG notch fundamental frequency in Hz (default: 50.0)",
    )
    parser.add_argument("--tick-unit", choices=("us",), default="us",
                        help="Pure V5 (0x05) timestamp unit (always us)")
    parser.add_argument("--mock-wire-protocol", choices=("0x05",), default="0x05",
                        help="Synthetic FAD3 protocol for --mode mock --suite link (pure V5 0x05)")
    parser.add_argument("--scan-seconds", type=positive_seconds, default=30)
    parser.add_argument("--scan-adapter", help="Linux BLE controller for all suites, e.g. hci0")
    parser.add_argument(
        "--hci-monitor",
        action="store_true",
        help="Real Linux: capture scan/connect/link or an automatically closed product run",
    )
    parser.add_argument("--duration-seconds", type=positive_collection_seconds, default=300)
    parser.add_argument("--restart-seconds", type=positive_seconds, default=10)
    parser.add_argument("--stop-seconds", type=positive_seconds, default=5)
    parser.add_argument("--recovery-seconds", type=positive_seconds, default=90,
                        help="Observation/retry window after power-off prompt; teardown is extra")
    parser.add_argument(
        "--skip-disconnect",
        action="store_true",
        help="Targeted rerun only; recovery remains explicitly untested",
    )
    parser.add_argument(
        "--product-seconds",
        type=positive_collection_seconds,
        help="Each continuous or emg_only session, (0, 3600] s. Default 15 real / 0.5 Mock",
    )
    parser.add_argument(
        "--product-modes",
        choices=("continuous_and_discrete", "continuous", "discrete", "emg_only", "all"),
        default="continuous_and_discrete",
        help="Default continuous and both discrete transitions. all also runs emg_only",
    )
    parser.add_argument(
        "--vision-resolution", choices=("720p", "1080p"),
        help="Override product camera or synthetic frame size at 30 FPS",
    )
    parser.add_argument(
        "--waveform-profile", choices=("default", "none", "three_layer", "zoom"),
        default="default", help="Product waveform load for EXP-06",
    )
    parser.add_argument("--motion-modes", choices=("configured", "both"), default="configured",
                        help="both: continuous plus four motion/transition combinations")
    parser.add_argument("--hand-side", choices=("left", "right"), default="right",
                        help="Operator-selected product hand, recorded in every session bundle")
    parser.add_argument(
        "--config", type=Path, help="Product camera/model/platform JSON configuration"
    )
    parser.add_argument(
        "--close-after-product",
        action="store_true",
        help="Close GUI after capture; default real mode keeps it open for upload",
    )
    parser.add_argument(
        "--probe-before-product", action="store_true",
        help="Bounded product run: hold/read at GATT, then collect on that same connection",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(Path(__file__).resolve().parents[3] / "logs" / "ble-acceptance"),
        help="Parent of a new unique report directory (printed before scanning)",
    )
    parser.add_argument(
        "--review-run",
        type=Path,
        help="Validate recorded ZIPs and read the upload ledger; no device I/O",
    )
    parser.add_argument("--replay-fad3", type=Path,
                        help="Read-only replay of fad3-packets.bin; no device I/O")
    parser.add_argument("--replay-epoch-start", type=int, action="append", default=[],
                        help="Zero-based packet index of a known source restart; repeatable")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.replay_fad3:
        from emg_client.acceptance.fad3_replay import replay_fad3_capture
        from emg_client.config.models import EmgConfig

        try:
            result = replay_fad3_capture(
                args.replay_fad3, EmgConfig(sample_rate_hz=args.sample_rate,
                                          tick_unit=args.tick_unit),
                epoch_start_packets=tuple(args.replay_epoch_start))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    linux_host = detect_host_platform() == HostPlatform.LINUX
    if args.review_run:
        path = args.review_run.expanduser().resolve()
        if not (path / "report.json").is_file():
            parser.error("--review-run must contain report.json")
        result = review_run(path)
        output = path / ("review-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
        write_json(output, result)
        print(f"Review saved: {output}")
        return 0 if all(all(item["checks"].values()) for item in result["artifacts"]) else 2
    if args.mode == "real" and args.suite == "product" and not args.device_id:
        parser.error("real product suite requires --device-id (from the link report)")
    if args.probe_before_product:
        if args.suite != "product" or not args.close_after_product:
            parser.error("--probe-before-product requires --suite product --close-after-product")
        if args.mode == "real" and (not linux_host or not args.hci_monitor):
            parser.error("real --probe-before-product requires Linux --hci-monitor")
    if args.scan_adapter and (
        not linux_host
        or not re.fullmatch(r"hci\d+", args.scan_adapter)
    ):
        parser.error("--scan-adapter requires Linux and an hciN name")
    if args.hci_monitor:
        if (args.mode != "real" or args.suite not in ("scan", "connect", "link", "product")
                or not linux_host):
            parser.error("--hci-monitor requires real Linux scan/connect/link/product")
        if args.suite == "product" and not args.close_after_product:
            parser.error("product --hci-monitor requires --close-after-product to bound capture")
        args.scan_adapter = args.scan_adapter or "hci0"
    if args.sample_rate not in (250, 500, 1000, 1200, 2000):
        parser.error("--sample-rate must be one of V5 supported rates: 250, 500, 1000, 1200, 2000")
    if not (BleConstants.FAD3_MIN_N <= args.max_pkt_n <= BleConstants.FAD3_ABS_MAX_N):
        parser.error(
            f"--max-pkt-n must be in {BleConstants.FAD3_MIN_N}..{BleConstants.FAD3_ABS_MAX_N}"
        )
    if not math.isfinite(args.notch_freq) or args.notch_freq < 1.0:
        parser.error("--notch-freq must be finite and >= 1.0 Hz")
    nyquist_limit = args.sample_rate / 2.0 - 5.0
    if args.notch_mode != "none" and args.notch_freq > nyquist_limit:
        parser.error(
            f"--notch-freq {args.notch_freq:g} Hz exceeds Nyquist limit {nyquist_limit:g} Hz "
            f"for sample rate {args.sample_rate} Hz"
        )
    if args.mock_wire_protocol != "0x05" and (args.mode != "mock" or args.suite != "link"):
        parser.error("--mock-wire-protocol requires --mode mock --suite link")
    options = LinkOptions(
        **{name: getattr(args, name) for name in LinkOptions.__dataclass_fields__}
    )
    effective = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    effective["link"] = asdict(options)
    evidence = EvidenceRun(args.output_root, args.mode, effective)
    print(f"报告目录: {evidence.path}", flush=True)
    print(
        "模拟运行（不代表真机验收）" if args.mode == "mock" else "用户手动真实设备测试", flush=True
    )
    if args.mode == "mock":
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    old_log_dir = os.environ.get("EMG_LOG_DIR")
    os.environ["EMG_LOG_DIR"] = str(evidence.path / "process-logs")
    outcome, exit_code = "completed", 0
    monitor = None
    initial_monitor = None
    try:
        if args.suite == "link" and args.skip_disconnect:
            evidence.report["recovery_validation"] = "skipped_by_operator"
        if args.mode == "real" and linux_host:
            evidence.report["host_bluetooth"] = host_bluetooth_snapshot()
            evidence.save()
        if args.hci_monitor:
            initial_scope = args.suite in ("scan", "connect", "product")
            capture_seconds = args.scan_seconds if initial_scope else args.recovery_seconds
            if args.suite == "link":
                capture_seconds += args.restart_seconds + 30  # baseline, recovered stream, stop
            if args.suite == "connect":
                # Include native connect + MTU query; HciMonitor adds a cleanup margin.
                capture_seconds += BleDeviceConfig().connect_timeout_ms / 1000.0 + 5
            elif args.suite == "product":
                # A full run has two timed sessions plus the discrete transitions.
                timed_sessions = 2 if args.product_modes == "all" else 1
                capture_seconds = (args.product_seconds or 15) * timed_sessions + 600
            if initial_scope or not args.skip_disconnect:
                monitor = HciMonitor(evidence.path, args.scan_adapter, capture_seconds)
                evidence.report["hci_scope"] = {
                    "scan": "scan", "connect": "initial_connection",
                    "link": "controlled_disconnect", "product": "product_collection",
                }[args.suite]
            if initial_scope:
                print("准备只读 HCI 抓包（需本终端先 sudo -v）；就绪后才启动扫描。", flush=True)
                monitor.start()
                evidence.event("hci_monitor_ready", controller=args.scan_adapter)
            elif args.suite == "link":
                directory = evidence.path / "hci-initial"
                directory.mkdir()
                # Cover starts/stops, including failures. Stop-only diagnostics keep
                # this capture through cleanup; recovery stops it before operator input.
                budget = (args.scan_seconds + args.duration_seconds + args.stop_seconds
                          + args.restart_seconds + 120)
                initial_monitor = HciMonitor(directory, args.scan_adapter, budget)
                evidence.report["hci_initial_scope"] = (
                    "scan_through_final_stop" if args.skip_disconnect
                    else "scan_through_readiness_stop"
                )
                print("准备首次采集窗口的只读 HCI 抓包；就绪后才启动扫描。", flush=True)
                initial_monitor.start()
                evidence.event("hci_initial_monitor_ready", controller=args.scan_adapter)
        device_id = args.device_id
        if args.suite == "scan":
            LinkAcceptance(options, evidence).run(scan_only=True)
            classification = evidence.report["scan"]["classification"]
            if classification == "no_advertisements":
                outcome, exit_code = "no_advertisements", 2
                print("扫描未收到任何广播；UUID 匹配尚未获得输入。", flush=True)
            elif classification == "advertisements_without_match":
                outcome, exit_code = "no_target", 2
            else:
                outcome = "scan_completed"
        elif args.suite == "connect":
            device_id = LinkAcceptance(options, evidence).run(connect_only=True)
            outcome = "gatt_connected"
        elif args.suite in ("all", "link"):
            kwargs = ({"recovery_monitor": monitor, "initial_monitor": initial_monitor}
                      if monitor is not None or initial_monitor is not None else {})
            device_id = LinkAcceptance(options, evidence, **kwargs).run()
        if args.suite in ("all", "product"):
            from emg_client.acceptance.product import run_product

            product_options = {"probe_before_product": True} if args.probe_before_product else {}
            if args.motion_modes == "both":
                product_options["motion_modes"] = "both"
            run_product(
                evidence,
                mode=args.mode,
                device_id=device_id,
                sample_rate=args.sample_rate,
                tick_unit=args.tick_unit,
                scan_adapter=args.scan_adapter,
                config_path=args.config,
                hand_side=args.hand_side,
                product_modes=args.product_modes,
                vision_resolution=args.vision_resolution,
                waveform_profile=args.waveform_profile,
                continuous_seconds=args.product_seconds or (0.5 if args.mode == "mock" else 15),
                keep_open=args.mode == "real" and not args.close_after_product,
                **product_options,
            )
    except (KeyboardInterrupt, EOFError) as exc:
        outcome, exit_code = "cancelled", 130
        evidence.error(exc)
    except Exception as exc:
        outcome, exit_code = getattr(exc, "outcome", "error"), 2
        evidence.error(exc)
        print(f"失败详情: {type(exc).__name__}: {exc}", flush=True)
    finally:
        if initial_monitor is not None:
            initial_monitor.stop()
            evidence.report["hci_initial_monitor"] = initial_monitor.result
            initial_ok = (initial_monitor.ready and initial_monitor.result.get("stopped")
                          and initial_monitor.result.get("exit_code") in (0, 130)
                          and not initial_monitor.result.get("cleanup_error"))
            evidence.report["hci_initial_analysis"] = {
                "classification": "initial_link_trace_recorded" if initial_ok else
                                  "capture_incomplete" if initial_monitor.ready else
                                  "capture_not_started_or_not_ready",
                "directory": "hci-initial",
                "scope": "raw HCI evidence; does not assert successful command delivery",
            }
            if not initial_ok and exit_code == 0:
                outcome, exit_code = "monitor_capture_failed", 2
        if monitor is not None:
            if not monitor.result.get("stopped"):
                monitor.stop()
            evidence.report["hci_monitor"] = monitor.result
            if monitor.ready and monitor.result.get("stopped"):
                evidence.report["hci_analysis"] = (
                    inspect_hci_trace(
                        monitor.path, controller=args.scan_adapter,
                        application_advertisements=evidence.report.get("scan", {}).get(
                            "advertisement_count", 0
                        ),
                    ) if args.suite == "scan" else {
                        "classification": (
                            "connection_trace_recorded" if args.suite == "connect"
                            else "product_trace_recorded" if args.suite == "product"
                            else "recovery_trace_recorded" if any(
                                p["name"] == "controlled_disconnect"
                                for p in evidence.report["phases"]
                            ) else "pre_recovery_trace_recorded"
                        ),
                        "scope": "raw HCI evidence; connection/disconnection reasons need review",
                    }
                )
                if monitor.result.get("exit_code") not in (0, 130) or monitor.result.get(
                    "cleanup_error"
                ):
                    evidence.report["hci_analysis"]["classification"] = "capture_incomplete"
                    if exit_code == 0:
                        outcome, exit_code = "monitor_capture_failed", 2
                print(
                    "控制器诊断: " + evidence.report["hci_analysis"]["classification"], flush=True
                )
            elif monitor.ready:
                evidence.report["hci_analysis"] = {"classification": "capture_not_finalized"}
            else:
                evidence.report["hci_analysis"] = {
                    "classification": "capture_not_started_or_not_ready",
                    "scope": evidence.report["hci_scope"],
                }
            if monitor.result.get("cleanup_error") and exit_code == 0:
                outcome, exit_code = "monitor_cleanup_failed", 2
        if args.probe_before_product:
            from emg_client.acceptance.gatt_probe import finalize_product_probe

            probe_outcome = finalize_product_probe(evidence, args.scan_adapter or "hci0")
            if exit_code == 0 and probe_outcome is not None:
                outcome, exit_code = probe_outcome, 2
        if old_log_dir is None:
            os.environ.pop("EMG_LOG_DIR", None)
        else:
            os.environ["EMG_LOG_DIR"] = old_log_dir
        evidence.finish(outcome)
        print(f"结果: {outcome}；报告: {evidence.path / 'report.json'}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
