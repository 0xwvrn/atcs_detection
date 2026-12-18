"""
ATCS Perception Visualization Module.

Provides OpenCV overlay rendering for vehicle bounding boxes, approach corridors,
stopline queues, metric distance tags, and the real-time HUD banner.
"""

from typing import Any, Dict, Tuple
import cv2
import numpy as np


def _put_text(frame: np.ndarray, text: str, org: Tuple[int, int], scale: float, color: Tuple[int, int, int], thickness: int = 1):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_approach_corridor(frame: np.ndarray, calibrator: Any):
    """Draws boundary quadrilateral of approach corridor and highlighted stopline."""
    trap_pts = calibrator.src_trap.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [trap_pts], isClosed=True, color=(255, 128, 0), thickness=2)
    pt3 = tuple(map(int, calibrator.src_trap[3]))
    pt2 = tuple(map(int, calibrator.src_trap[2]))
    cv2.line(frame, pt3, pt2, (0, 0, 255), 3)
    _put_text(frame, "STOPLINE (0m)", (pt3[0] + 10, pt3[1] - 8), 0.55, (0, 0, 255), 2)


def draw_moving_vehicle(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    lane_id: int,
    tid: int,
    speed_kmh: float,
    category_label: str = "",
):
    """Draws cyan box with class and speed annotation for moving inflow vehicle."""
    x1, y1, x2, y2 = box
    cls_tag = f" [{category_label}]" if category_label else ""
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
    _put_text(frame, f"IN-L{lane_id} ID:{tid}{cls_tag} {speed_kmh:.0f}km/h", (x1, max(15, y1 - 4)), 0.44, (0, 220, 255), 1)


def draw_queued_vehicle(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    lane_id: int,
    tid: int,
    category_label: str,
    dist_m: float,
    is_stopline: bool,
    is_calibrated: bool = True,
):
    """Draws colored box for stationary vehicle (Green: Stopline queue, Cyan: Upstream queue)."""
    x1, y1, x2, y2 = box
    color = (0, 255, 128) if is_stopline else (255, 200, 0)
    prefix = "Q-L" if is_stopline else "UP-L"
    dist_tag = f" {dist_m:.1f}m" if is_calibrated else " (uncal)"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    _put_text(frame, f"{prefix}{lane_id} ID:{tid} [{category_label}]{dist_tag}", (x1, max(18, y1 - 6)), 0.48, color, 2)


def draw_heads_up_display(
    frame: np.ndarray,
    frame_w: int,
    approach_leg: str,
    smoothed_q: dict,
    lane_queues: Dict[int, Any],
    t_src: float,
    is_calibrated: bool,
    allow_approx_calib: bool,
    is_connected: bool,
    feedback: str,
):
    """Renders semi-transparent HUD banner with approach metrics, tail, link status, and ESP32 echo."""
    hud = frame.copy()
    cv2.rectangle(hud, (0, 0), (frame_w, 68), (20, 20, 20), -1)
    cv2.addWeighted(hud, 0.85, frame, 0.15, 0, frame)

    lanes_str = " | ".join(f"L{lid}:{lq.count}" for lid, lq in lane_queues.items())
    q_color = (0, 255, 128) if smoothed_q["Q_stopline"] > 0 else (200, 200, 200)
    inflow_pcu = smoothed_q.get("inflow_pcu", 0.0)
    arr_rate = smoothed_q.get("arrival_rate_pcu_s", 0.0)
    total_arr = smoothed_q.get("total_arrivals", 0)
    _put_text(
        frame,
        f"[{approach_leg}] QUEUE: {smoothed_q['Q_stopline']} ({lanes_str}) | {smoothed_q['PCU_stopline']} PCU | INFLOW: {inflow_pcu} PCU ({arr_rate:.2f}/s, Tot:{total_arr})",
        (12, 26),
        0.50,
        q_color,
        2,
    )

    tail_str = f"{smoothed_q['D_tail_m']}m" if is_calibrated else "N/A"
    echo_str = f" | ESP32: {feedback[:36]}" if (is_connected and feedback) else ""
    _put_text(frame, f"TAIL: {tail_str} | TIME: {t_src:.1f}s{echo_str}", (12, 52), 0.48, (200, 200, 200), 1)

    link_str = "HW SERIAL ONLINE" if is_connected else "STANDALONE"
    link_color = (0, 255, 0) if is_connected else (0, 165, 255)
    _put_text(frame, f"LINK: {link_str}", (frame_w - 240, 26), 0.55, link_color, 2)
