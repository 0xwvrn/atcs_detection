from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

_VISION_ROOT = Path(__file__).resolve().parents[1]
if str(_VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(_VISION_ROOT))

from perception import approach_stream
from perception.approach_stream import INVALID_OBSERVATION, ApproachStream


class _FakeCapture:
    def __init__(self, frame_count: int):
        self.frames = [np.full((540, 960, 3), i, dtype=np.uint8) for i in range(frame_count)]
        self.pos = 0
        self.released = False

    def isOpened(self):
        return not self.released

    def get(self, prop):
        return 10.0 if prop == approach_stream.cv2.CAP_PROP_FPS else 0.0

    def set(self, prop, value):
        self.pos = int(value)

    def read(self):
        if self.pos >= len(self.frames):
            return False, None
        frame = self.frames[self.pos]
        self.pos += 1
        return True, frame

    def release(self):
        self.released = True


class _FakeTensor:
    def __init__(self, arr):
        self._arr = arr

    def cpu(self):
        return self

    def int(self):
        return _FakeTensor(self._arr.astype(np.int32))

    def numpy(self):
        return self._arr


class _FakeModel:
    names = {0: "car", 1: "bus"}

    def track(self, frame, **kwargs):
        boxes = types.SimpleNamespace(
            xyxy=_FakeTensor(np.array([[400, 400, 500, 480]], dtype=np.float32)),
            id=_FakeTensor(np.array([7], dtype=np.int32)),
            cls=_FakeTensor(np.array([1], dtype=np.int32)),
        )
        return [types.SimpleNamespace(boxes=boxes)]


def _args():
    return types.SimpleNamespace(
        num_lanes=2,
        max_vehicle_gap_m=45.0,
        stopline_threshold_m=45.0,
        tracker="bytetrack.yaml",
        conf=0.25,
        iou=0.45,
        imgsz=[960],
        device="",
        no_show=True,
        allow_approx_calib=False,
        model_mode="auto",
    )


def _stream(capture: _FakeCapture, is_live: bool = False, loop: bool = False) -> ApproachStream:
    with patch.object(approach_stream, "create_video_capture", return_value=(capture, is_live)):
        return ApproachStream("N", "clip.mp4", _args(), _FakeModel(), lambda: (False, ""), loop=loop)


class TestApproachStream(unittest.TestCase):
    def test_1_file_stream_yields_valid_observations_then_ends(self):
        stream = _stream(_FakeCapture(3))
        for i in range(3):
            obs = stream.next_observation(float(i))
            self.assertIsNotNone(obs)
            self.assertTrue(obs.fresh)
            self.assertIn("Q_stopline", obs.payload)
        self.assertIsNone(stream.next_observation(4.0))
        self.assertTrue(stream.ended)
        self.assertIsNone(stream.next_observation(5.0))

    def test_2_loop_restarts_file_and_clears_tracking_state(self):
        stream = _stream(_FakeCapture(2), loop=True)
        for i in range(2):
            self.assertIsNotNone(stream.next_observation(float(i)))
        self.assertTrue(stream.active_tracks)
        obs = stream.next_observation(2.0)
        self.assertIsNotNone(obs)
        self.assertFalse(stream.ended)
        self.assertEqual(stream._frame_idx, 1)

    def test_3_live_read_failure_returns_invalid_observation_and_keeps_stream_alive(self):
        capture = _FakeCapture(1)
        stream = _stream(capture, is_live=True)
        self.assertTrue(stream.next_observation(0.0).fresh)
        with patch.object(approach_stream.time, "sleep"), \
             patch.object(approach_stream, "create_video_capture", return_value=(_FakeCapture(0), True)):
            obs = stream.next_observation(1.0)
        self.assertIsNotNone(obs)
        self.assertFalse(obs.fresh)
        self.assertIs(obs.payload, INVALID_OBSERVATION)
        self.assertIsNone(obs.frame)
        self.assertFalse(stream.ended)

    def test_4_multiclass_pcu_and_class_propagate_to_payload(self):
        stream = _stream(_FakeCapture(1))
        self.assertTrue(stream.is_multiclass)
        stream.next_observation(0.0)
        self.assertEqual(stream.active_tracks[7].class_name, "BUS/TRUCK")
        self.assertEqual(stream.active_tracks[7].pcu, 2.5)

    def test_5_close_releases_capture(self):
        capture = _FakeCapture(1)
        stream = _stream(capture)
        stream.close()
        self.assertTrue(capture.released)

    def test_6_unopenable_source_raises(self):
        capture = _FakeCapture(1)
        capture.released = True
        with patch.object(approach_stream, "create_video_capture", return_value=(capture, False)):
            with self.assertRaises(RuntimeError):
                ApproachStream("N", "missing.mp4", _args(), _FakeModel(), lambda: (False, ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
