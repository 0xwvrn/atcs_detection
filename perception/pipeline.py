"""
ATCS Traffic Perception Pipeline.

Main entry point: builds one ApproachStream per monitored approach, publishes their
observations as Canonical Schema v1 telemetry, and shows the optional OpenCV window.
"""

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple

import cv2
import numpy as np

try:
    from .approach_stream import (  # noqa: F401  (re-exported for callers importing from pipeline)
        INVALID_OBSERVATION,
        ApproachStream,
        PixelCorridorMapper,
        create_video_capture,
        get_model_class_name,
    )
    from .telemetry import NonBlockingTelemetryBridge, SERIAL_AVAILABLE
except ImportError:
    from approach_stream import (  # noqa: F401
        INVALID_OBSERVATION,
        ApproachStream,
        PixelCorridorMapper,
        create_video_capture,
        get_model_class_name,
    )
    from telemetry import NonBlockingTelemetryBridge, SERIAL_AVAILABLE


def parse_args():
    base_dir = Path(__file__).resolve().parents[1]
    default_weights = next(
        (p for p in (
            base_dir / "weights" / "uvh26" / "UVH-26-MV-YOLOv11-S.pt",
            base_dir / "runs" / "detect" / "model_p2_960_safe" / "weights" / "best.pt",
            base_dir / "runs" / "detect" / "atcs_high_recall_model" / "weights" / "best.pt",
        ) if p.exists()),
        "yolov8n.pt",
    )

    parser = argparse.ArgumentParser(
        description="ATCS Traffic Perception: Lane-Aware Queue & Speed Estimator with Telemetry Bridge."
    )
    parser.add_argument("--weights", type=str, default=str(default_weights), help="Path to trained YOLO checkpoint (.pt).")
    parser.add_argument("--source", type=str, default="0", help="Video file path, stream URL, or camera index.")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"], help="MOT tracker config.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold (default: 0.25).")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45).")
    parser.add_argument("--imgsz", nargs="+", type=int, default=[960], help="Inference resolution (default: 960).")
    parser.add_argument("--device", type=str, default="", help="Compute device: 'mps', 'cuda:0', 'cpu', or '' (auto).")
    parser.add_argument("--serial-port", type=str, default="/dev/cu.usbmodem5B900309611", help="Serial port of ESP32-S3 (empty string disables serial).")
    parser.add_argument("--standalone", action="store_true", help="Run perception without opening a serial connection.")
    parser.add_argument("--baudrate", type=int, default=115200, help="Serial baud rate (default: 115200).")
    parser.add_argument("--approach-leg", type=str, default="N", choices=["N", "S", "E", "W"], help="Monitored firmware approach (default: N).")
    parser.add_argument("--calib-file", type=str, default="", help="Path to 4-point homography calibration JSON.")
    parser.add_argument("--num-lanes", type=int, default=2, help="Number of approach lanes (default: 2).")
    parser.add_argument("--max-vehicle-gap-m", type=float, default=45.0, help="Max bumper clearance gap in queue (default: 45.0m for full camera corridor).")
    parser.add_argument("--stopline-threshold-m", type=float, default=45.0, help="Max distance to stopline for connected queue (default: 45.0m for full camera corridor).")
    parser.add_argument("--smooth-window", type=int, default=7, help="Median smoothing window in frames (default: 7).")
    parser.add_argument("--allow-approx-calib", action="store_true", help="Permit default geometric trapezoid for valid telemetry.")
    parser.add_argument("--telemetry-rate", type=float, default=2.0, help="Telemetry transmission rate in Hz (default: 2.0).")
    parser.add_argument("--no-show", action="store_true", help="Disable interactive OpenCV visualization window.")
    parser.add_argument("--sources", type=str, default="", help="Optional multi-approach map: N=vid1.mp4,S=vid2.mp4,E=vid3.mp4,W=vid4.mp4.")
    parser.add_argument("--loop", action="store_true", help="Loop recorded video file(s) continuously for demos.")
    parser.add_argument("--companion-approaches", action="store_true", help="Send healthy baseline telemetry for unattached approaches over shared serial bridge.")
    parser.add_argument("--companion-pcu", type=float, default=2.0, help="Baseline PCU for companion approaches (default: 2.0).")
    parser.add_argument(
        "--model-mode",
        type=str,
        default="auto",
        choices=["auto", "single_class", "multiclass"],
        help="Model class interpretation: 'auto' (from model.names), 'single_class', or 'multiclass'.",
    )
    return parser.parse_args()


def validate_args(args):
    if args.num_lanes <= 0:
        raise ValueError(f"--num-lanes must be > 0, got {args.num_lanes}")
    if args.max_vehicle_gap_m <= 0.0 or args.telemetry_rate <= 0.0:
        raise ValueError("max-vehicle-gap-m and telemetry-rate must be positive")
    if args.stopline_threshold_m < 0.0:
        raise ValueError("stopline-threshold-m must be non-negative")
    if not (0.0 <= args.conf <= 1.0 and 0.0 <= args.iou <= 1.0):
        raise ValueError("--conf and --iou must be within [0.0, 1.0]")
    if any(dim <= 0 for dim in args.imgsz):
        raise ValueError(f"--imgsz dimensions must be positive integers, got {args.imgsz}")
    if getattr(args, "smooth_window", 7) <= 0:
        raise ValueError("--smooth-window must be positive")
    if getattr(args, "companion_pcu", 2.0) < 0.0:
        raise ValueError("--companion-pcu must be non-negative")


def parse_sources_map(sources_arg: str) -> Dict[str, str]:
    """Parses comma-separated LEG=PATH pairs such as 'N=a.mp4,S=b.mp4'."""
    mapping: Dict[str, str] = {}
    for item in (sources_arg or "").split(","):
        part = item.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --sources entry '{part}'. Expected LEG=PATH (e.g. N=demo_videos/north.mp4).")
        leg, src = part.split("=", 1)
        leg_u = leg.strip().upper()
        if leg_u not in ("N", "S", "E", "W"):
            raise ValueError(f"Invalid approach leg '{leg}' in --sources. Must be one of N, S, E, W.")
        mapping[leg_u] = src.strip()
    return mapping


def _build_companion_payload(pcu_val: float) -> Dict[str, Any]:
    pcu = max(0.0, float(pcu_val))
    q_cnt = max(1, int(round(pcu))) if pcu > 0.0 else 0
    return {
        "Q_stopline": q_cnt,
        "PCU_stopline": round(pcu, 2),
        "D_tail_m": round(min(25.0, q_cnt * 4.5), 1),
        "Q_upstream": 0,
        "PCU_upstream": 0.0,
        "inflow_pcu": 0.0,
        "arrival_rate_pcu_s": 0.0,
        "metric_valid": True,
    }


def _tile_quad_grid(panels: Dict[str, np.ndarray], cell_w: int = 640, cell_h: int = 360) -> np.ndarray:
    """Tiles up to 4 approach frames into a single 1280x720 2x2 OpenCV window."""
    grid = np.zeros((cell_h * 2, cell_w * 2, 3), dtype=np.uint8)
    slots = [("N", 0, 0), ("S", 0, cell_w), ("E", cell_h, 0), ("W", cell_h, cell_w)]
    for leg, y0, x0 in slots:
        panel = panels.get(leg)
        if panel is not None:
            resized = cv2.resize(panel, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            grid[y0 : y0 + cell_h, x0 : x0 + cell_w] = resized
        else:
            cv2.rectangle(grid, (x0, y0), (x0 + cell_w, y0 + cell_h), (25, 28, 34), -1)
            cv2.putText(grid, f"APPROACH [{leg}] COMPANION / IDLE", (x0 + 40, y0 + cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (140, 150, 170), 2, cv2.LINE_AA)
    return grid


def resolve_serial_mode(args, argv=None) -> Tuple[bool, str]:
    """
    Validates serial dependency handling:
      - Fails fast with an actionable error if serial was explicitly requested without pyserial.
      - Preserves intentional standalone mode when --standalone or --serial-port "" is used,
        or when serial was not explicitly requested and pyserial is unavailable.
    Returns (use_standalone, link_label).
    """
    cli_args = sys.argv[1:] if argv is None else list(argv)
    serial_flag_passed = any(a == "--serial-port" or a.startswith("--serial-port=") for a in cli_args)
    standalone_flag = bool(getattr(args, "standalone", False))
    port = str(getattr(args, "serial_port", "") or "").strip()

    if standalone_flag or not port:
        return True, "STANDALONE"

    if serial_flag_passed and not SERIAL_AVAILABLE:
        raise RuntimeError(
            f"Serial transmission requested (--serial-port {port}), but 'pyserial' is not installed. "
            "Install it with 'pip install pyserial>=3.5' (or pass '--standalone' to run without serial)."
        )

    if not SERIAL_AVAILABLE:
        return True, "STANDALONE (pyserial missing)"

    return False, f"Port={port}"


def _announce_end(multi_approach: bool):
    print("[INFO] All multi-approach video feeds ended." if multi_approach else "[INFO] Video feed ended or completed.")


def run_perception(args):
    try:
        use_standalone, link_label = resolve_serial_mode(args)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    print(
        f"# ATCS Traffic Perception Pipeline (v4.0) | Approach={args.approach_leg} "
        f"| Lanes={args.num_lanes} | Tx={args.telemetry_rate}Hz | {link_label}"
    )

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] Ultralytics is not installed. Please activate your virtual environment: source venv/bin/activate")
        sys.exit(1)

    sources_map = parse_sources_map(getattr(args, "sources", ""))
    approach_sources = sources_map or {args.approach_leg: args.source}
    multi_approach = bool(sources_map)
    use_companion = bool(getattr(args, "companion_approaches", False))
    companion_payload = _build_companion_payload(getattr(args, "companion_pcu", 2.0))
    tx_interval = 1.0 / max(0.1, args.telemetry_rate)
    last_tx_mono = 0.0

    bridge = None
    streams: Dict[str, ApproachStream] = {}
    try:
        bridge = NonBlockingTelemetryBridge(
            args.serial_port,
            args.baudrate,
            next(iter(approach_sources)),
            allow_approx_calib=args.allow_approx_calib,
            standalone=use_standalone,
        )

        def link_status() -> Tuple[bool, str]:
            return bridge.is_connected, bridge.controller_feedback

        for leg, src in approach_sources.items():
            streams[leg] = ApproachStream(
                leg,
                src,
                args,
                YOLO(args.weights),
                link_status,
                loop=bool(getattr(args, "loop", False)),
                smooth_window=int(getattr(args, "smooth_window", 7)),
            )

        latest: Dict[str, Any] = {}
        while True:
            mono_now = time.monotonic()
            panels: Dict[str, np.ndarray] = {}
            for leg, stream in streams.items():
                obs = stream.next_observation(mono_now)
                latest[leg] = obs
                if obs is not None and obs.frame is not None:
                    panels[leg] = obs.frame

            if all(obs is None for obs in latest.values()):
                _announce_end(multi_approach)
                break

            now_mono = time.monotonic()
            if now_mono - last_tx_mono >= tx_interval:
                last_tx_mono = now_mono
                for leg, stream in streams.items():
                    obs = latest[leg]
                    fresh = obs is not None and obs.fresh
                    bridge.send_telemetry(
                        obs.payload if obs is not None else INVALID_OBSERVATION,
                        stream.calibrator.metric_valid,
                        frame_valid=fresh,
                        fresh=fresh,
                        approach_leg=leg,
                    )
                    stream.mark_published(now_mono)
                if use_companion:
                    for leg in ("N", "S", "E", "W"):
                        if leg not in streams:
                            bridge.send_telemetry(companion_payload, True, frame_valid=True, fresh=True, approach_leg=leg)

            if not args.no_show and panels:
                if multi_approach:
                    cv2.imshow("ATCS Quad-Camera Traffic Perception", _tile_quad_grid(panels))
                else:
                    cv2.imshow("ATCS Traffic Perception", next(iter(panels.values())))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except RuntimeError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        for stream in streams.values():
            stream.close()
        if bridge is not None:
            bridge.close()
        if not args.no_show:
            cv2.destroyAllWindows()


def main():
    args = parse_args()
    validate_args(args)
    run_perception(args)


if __name__ == "__main__":
    main()
