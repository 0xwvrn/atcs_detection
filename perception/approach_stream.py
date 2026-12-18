"""
ATCS Approach Stream.

One camera feed for one intersection approach: capture (live reconnect or file loop),
timestamping, detection and tracking, full-corridor queue and inflow estimation, and HUD
annotation. The pipeline loop only asks each stream for its next observation.
"""

from collections import defaultdict
from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

try:
    from .traffic_analysis import (
        CalibrationStatus,
        CameraHealthState,
        CameraStreamHealthMonitor,
        LaneAwareQueueEstimator,
        UpstreamArrivalTracker,
        VehicleTrackState,
        resolve_pcu,
    )
    from .visualization import (
        draw_approach_corridor,
        draw_heads_up_display,
        draw_moving_vehicle,
        draw_queued_vehicle,
    )
except ImportError:
    from traffic_analysis import (
        CalibrationStatus,
        CameraHealthState,
        CameraStreamHealthMonitor,
        LaneAwareQueueEstimator,
        UpstreamArrivalTracker,
        VehicleTrackState,
        resolve_pcu,
    )
    from visualization import (
        draw_approach_corridor,
        draw_heads_up_display,
        draw_moving_vehicle,
        draw_queued_vehicle,
    )

INVALID_OBSERVATION: Dict[str, Any] = {
    "Q_stopline": 0,
    "PCU_stopline": 0.0,
    "D_tail_m": 0.0,
    "Q_upstream": 0,
    "PCU_upstream": 0.0,
    "inflow_pcu": 0.0,
    "arrival_rate_pcu_s": 0.0,
    "metric_valid": False,
}

LinkStatus = Callable[[], Tuple[bool, str]]


class PixelCorridorMapper:
    """
    Direct linear pixel-space lane and stopline-distance mapper (no homography).
    Maps image contact points (u, v) to lane_id and linear longitudinal distance.
    """

    def __init__(self, frame_w: int, frame_h: int, num_lanes: int = 2, approach_length_m: float = 45.0, lane_width_m: float = 3.5):
        self.num_lanes = max(1, int(num_lanes))
        self.approach_length_m = float(approach_length_m)
        self.lane_width_m = float(lane_width_m)
        self.total_width_m = float(self.num_lanes * self.lane_width_m)
        self.metric_valid = True
        self.is_calibrated = True
        self.status = CalibrationStatus.VALID
        self._set_dimensions(frame_w, frame_h)

    def _set_dimensions(self, width: int, height: int):
        self.frame_w = max(1, int(width))
        self.frame_h = max(1, int(height))
        self.stopline_y = 0.90 * self.frame_h
        self.top_y = 0.05 * self.frame_h
        self.left_x = 0.02 * self.frame_w
        self.right_x = 0.98 * self.frame_w
        self.src_trap = np.array([
            [self.left_x, self.top_y],
            [self.right_x, self.top_y],
            [self.right_x, self.stopline_y],
            [self.left_x, self.stopline_y],
        ], dtype=np.float32)

    def check_frame_dimensions(self, width: int, height: int):
        if width > 0 and height > 0 and (width != self.frame_w or height != self.frame_h):
            self._set_dimensions(width, height)

    def contact_point_to_ground(self, u: float, v: float) -> Tuple[float, float, int]:
        if u < 0 or u > self.frame_w or v < 0 or v > self.frame_h:
            return 0.0, -1.0, -1
        norm_x = np.clip((u - self.left_x) / max(1.0, self.right_x - self.left_x), 0.0, 0.9999)
        lane_id = min(self.num_lanes - 1, int(norm_x * self.num_lanes))
        x_m = float(norm_x * self.total_width_m)
        dist_m = float(max(0.0, (self.stopline_y - v) / max(1.0, self.stopline_y - self.top_y)) * self.approach_length_m)
        return x_m, dist_m, lane_id


def create_video_capture(source: str) -> Tuple[cv2.VideoCapture, bool]:
    """Factory creating appropriate video capture; returns (cap, is_live_stream)."""
    if source.isdigit():
        return cv2.VideoCapture(int(source)), True
    if source.lower().startswith(("rtsp://", "http://", "https://")):
        return cv2.VideoCapture(source), True
    return cv2.VideoCapture(source), False


def get_model_class_name(names, cls_id: int) -> str:
    """Safely retrieves class name string regardless of whether names is dict or list/tuple."""
    if isinstance(names, dict):
        return str(names.get(cls_id, "vehicle"))
    if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return "vehicle"


def _resolve_is_multiclass(model: Any, model_mode: str) -> bool:
    if model_mode == "single_class":
        return False
    if model_mode == "multiclass":
        return True
    names_list = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    return len(names_list) > 1


@dataclass
class Observation:
    """One telemetry-ready reading. `payload` is INVALID_OBSERVATION whenever `fresh` is False."""

    payload: Dict[str, Any]
    fresh: bool
    metric_valid: bool
    frame: Optional[np.ndarray] = None


class ApproachStream:
    def __init__(
        self,
        leg: str,
        source: str,
        args: Any,
        model: Any,
        link_status: LinkStatus,
        loop: bool = False,
        smooth_window: int = 7,
    ):
        self.leg = leg
        self.source = source
        self.args = args
        self.model = model
        self.is_multiclass = _resolve_is_multiclass(model, getattr(args, "model_mode", "auto"))
        self.link_status = link_status
        self.loop = loop
        self.ended = False

        self.cap, self.is_live = create_video_capture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if (np.isfinite(fps) and 0 < fps <= 120) else 25.0
        ret, first = self.cap.read()
        if not ret:
            raise RuntimeError(f"Failed to read initial frame for approach {leg}.")
        self._pending: Optional[np.ndarray] = first

        fh, fw = first.shape[:2]
        self.calibrator = PixelCorridorMapper(fw, fh, num_lanes=args.num_lanes)
        self.estimator = LaneAwareQueueEstimator(
            max_vehicle_gap_m=args.max_vehicle_gap_m,
            stopline_threshold_m=args.stopline_threshold_m,
            history_size=smooth_window,
        )
        self.arrival_tracker = UpstreamArrivalTracker(
            window_duration_s=10.0,
            zone_min_m=2.0,
            zone_max_m=45.0,
            corridor_width_m=self.calibrator.total_width_m,
            stopline_threshold_m=2.0,
            min_forward_advance_m=0.3,
        )
        self.health = CameraStreamHealthMonitor(stale_timeout_s=2.0)
        self.active_tracks: Dict[int, VehicleTrackState] = {}
        self._frame_idx = 0
        self._last_media_t = 0.0

    def next_observation(self, mono_now: float) -> Optional[Observation]:
        """Returns the next Observation, or None once this stream has permanently ended."""
        if self.ended:
            return None
        frame = self._read_frame()
        if frame is None and not self.is_live and self.loop:
            self._restart()
            frame = self._read_frame()
        if frame is None:
            return self._on_read_failure(mono_now)
        return self._observe(frame, mono_now)

    def mark_published(self, mono_now: float):
        self.health.record_telemetry_published(mono_now)

    def close(self):
        self.cap.release()

    def _read_frame(self) -> Optional[np.ndarray]:
        if self._pending is not None:
            frame, self._pending = self._pending, None
            return frame
        ret, frame = self.cap.read()
        if not ret or frame is None or frame.size == 0:
            return None
        return frame

    def _restart(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.active_tracks.clear()
        self.arrival_tracker.reset()
        self.estimator.history.clear()
        self._last_media_t = 0.0
        self._frame_idx = 0

    def _on_read_failure(self, mono_now: float) -> Optional[Observation]:
        if not self.is_live:
            self.ended = True
            return None

        self.health.record_read_failure(mono_now)
        if self.health.should_attempt_reconnect(mono_now):
            self.health.mark_reconnect_attempt(mono_now)
            self.cap.release()
            self.cap, _ = create_video_capture(self.source)
        elif (
            self.health.state == CameraHealthState.DISCONNECTED
            and self.health.reconnect_attempts >= self.health.max_reconnect_attempts
        ):
            print(f"[ERROR] Maximum camera reconnection attempts exhausted for approach {self.leg}.")
            self.ended = True
            return None

        time.sleep(0.05)
        return Observation(INVALID_OBSERVATION, False, self.calibrator.metric_valid)

    def _source_time(self, mono_now: float) -> float:
        if self.is_live:
            return mono_now
        msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        candidate = (msec / 1000.0) if msec > 0 else (self._frame_idx / self.fps)
        t_src = candidate if candidate >= self._last_media_t else (self._last_media_t + 1.0 / self.fps)
        self._last_media_t = t_src
        return t_src

    def _observe(self, frame: np.ndarray, mono_now: float) -> Observation:
        args = self.args
        self._frame_idx += 1
        t_src = self._source_time(mono_now)

        fh, fw = frame.shape[:2]
        self.calibrator.check_frame_dimensions(fw, fh)
        self.health.record_frame_acquired(frame, mono_now)
        if self.health.consume_tracker_reset_needed():
            self.active_tracks.clear()
            self.arrival_tracker.reset()
            self.estimator.history.clear()

        vehicles_by_lane, frame_observations = self._track_vehicles(frame, t_src)

        self.health.record_frame_processed(True, mono_now)
        fresh = self.health.is_observation_fresh(mono_now)
        if fresh and self.calibrator.metric_valid:
            arrival_rate_pcu_s = self.arrival_tracker.update(t_src, frame_observations)
            inflow = self.arrival_tracker.get_inflow_summary(t_src)
        else:
            arrival_rate_pcu_s = 0.0
            inflow = {
                "active_inflow_count": 0,
                "active_inflow_pcu": 0.0,
                "total_unique_arrivals": self.arrival_tracker.total_unique_arrivals,
            }

        lane_queues = self.estimator.estimate(vehicles_by_lane, list(range(args.num_lanes)))
        tails = [lq.tail_m for lq in lane_queues.values() if lq.count > 0]
        smoothed_q = self.estimator.smooth(
            sum(lq.count for lq in lane_queues.values()),
            sum(lq.pcu for lq in lane_queues.values()),
            max(tails) if tails else 0.0,
            sum(lq.upstream_count for lq in lane_queues.values()),
            sum(lq.upstream_pcu for lq in lane_queues.values()),
            arrival_rate_pcu_s,
            metric_valid=self.calibrator.metric_valid,
            calibration_status=self.calibrator.status.value,
            moving_inflow_pcu=inflow["active_inflow_pcu"],
            inflow_count=inflow["active_inflow_count"],
            total_arrivals=inflow["total_unique_arrivals"],
        )

        if not args.no_show:
            self._annotate(frame, fw, smoothed_q, lane_queues, vehicles_by_lane, t_src)

        payload = smoothed_q if fresh else INVALID_OBSERVATION
        return Observation(payload, fresh, self.calibrator.metric_valid, frame)

    def _track_vehicles(self, frame: np.ndarray, t_src: float):
        args = self.args
        results = self.model.track(
            frame,
            persist=True,
            tracker=args.tracker,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device if args.device else None,
            verbose=False,
        )

        vehicles_by_lane = defaultdict(list)
        frame_observations = []
        boxes_out = results[0].boxes
        if boxes_out and boxes_out.id is not None:
            boxes = boxes_out.xyxy.cpu().numpy()
            track_ids = boxes_out.id.int().cpu().numpy()
            classes = boxes_out.cls.int().cpu().numpy()

            for box, track_id, cls_id in zip(boxes, track_ids, classes):
                tid = int(track_id)
                class_name = get_model_class_name(self.model.names, int(cls_id))
                pcu, cat = resolve_pcu(class_name, self.is_multiclass)
                if pcu is None or cat is None:
                    continue

                x1, y1, x2, y2 = map(int, box)
                x_m, dist_m, lane_id = self.calibrator.contact_point_to_ground((x1 + x2) / 2.0, float(y2))
                if lane_id < 0:
                    if not args.no_show:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 70, 70), 1)
                    continue

                if tid not in self.active_tracks:
                    self.active_tracks[tid] = VehicleTrackState(tid, cat, pcu)
                else:
                    self.active_tracks[tid].update_class(cat, pcu)

                track = self.active_tracks[tid]
                is_queued, speed_mps = track.update_position(t_src, x_m, dist_m)
                frame_observations.append((tid, x_m, dist_m, track.pcu, track.class_name, is_queued))

                if is_queued:
                    vehicles_by_lane[lane_id].append((dist_m, track.pcu, tid, (x1, y1, x2, y2), track.class_name))
                elif not args.no_show:
                    speed_kmh = (speed_mps * 3.6) if (speed_mps is not None and np.isfinite(speed_mps)) else 0.0
                    draw_moving_vehicle(frame, (x1, y1, x2, y2), lane_id, tid, speed_kmh, category_label=track.class_name)

        for tid in [tid for tid, t in self.active_tracks.items() if t_src - t.last_seen_time >= 2.5]:
            del self.active_tracks[tid]
        return vehicles_by_lane, frame_observations

    def _annotate(self, frame, frame_w, smoothed_q, lane_queues, vehicles_by_lane, t_src):
        draw_approach_corridor(frame, self.calibrator)
        for lid, lq in lane_queues.items():
            for dist_m, _, tid, box, cat in vehicles_by_lane.get(lid, []):
                draw_queued_vehicle(frame, box, lid, tid, cat, dist_m, tid in lq.track_ids, self.calibrator.is_calibrated)
        connected, feedback = self.link_status()
        draw_heads_up_display(
            frame,
            frame_w,
            self.leg,
            smoothed_q,
            lane_queues,
            t_src,
            self.calibrator.is_calibrated,
            self.args.allow_approx_calib,
            connected,
            feedback,
        )
