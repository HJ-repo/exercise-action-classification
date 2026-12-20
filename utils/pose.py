"""MediaPipe 3D pose wrapper that works with both MediaPipe APIs.

- mediapipe <= 0.10.21 : mp.solutions.pose (the class starter code)
- newer mediapipe      : PoseLandmarker (Tasks API), needs a model file that is
                         downloaded once to checkpoints/pose_landmarker_heavy.task
"""
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")
MODEL_PATH = ROOT / "checkpoints" / "pose_landmarker_heavy.task"


class PoseExtractor:
    """One instance per video. process(frame_bgr, t_ms) -> (world (33,4) or None, image (33,2) or None)
    world columns: x, y (up is +), z, visibility. image columns: x, y in 0..1."""

    def __init__(self):
        self.legacy = hasattr(mp, "solutions")
        if self.legacy:
            self.model = mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            if not MODEL_PATH.exists():
                MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                print("Downloading pose model ...")
                urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.model = vision.PoseLandmarker.create_from_options(options)

    def process(self, frame_bgr, t_ms):
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if self.legacy:
            res = self.model.process(rgb)
            if not res.pose_world_landmarks:
                return None, None
            world, image = res.pose_world_landmarks.landmark, res.pose_landmarks.landmark
        else:
            res = self.model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t_ms))
            if not res.pose_world_landmarks:
                return None, None
            world, image = res.pose_world_landmarks[0], res.pose_landmarks[0]
        w = np.array([[lm.x, -lm.y, lm.z, lm.visibility] for lm in world], dtype=np.float32)  # flip y: up is +
        im = np.array([[lm.x, lm.y] for lm in image], dtype=np.float32)
        return w, im

    def close(self):
        self.model.close()


# ---------------------------------------------------------------------------
# Video orientation
# ---------------------------------------------------------------------------
ROTATIONS = {"none": None, "cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
             "180": cv2.ROTATE_180}


def rotate_frame(frame, rotation):
    code = ROTATIONS[rotation]
    return frame if code is None else cv2.rotate(frame, code)


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    try:   # let OpenCV apply the rotation flag of phone videos when the backend supports it
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    except Exception:
        pass
    return cap


def detect_rotation(path, samples=12):
    """Phone videos (.mov / .mp4) store a rotation flag that OpenCV does not always apply, so a person
    filmed upright can arrive lying on the side. This looks at a few frames, finds the direction from
    the hips to the shoulders in the image and returns how the frames must be rotated so that the head
    is up: 'none', 'cw', 'ccw' or '180'."""
    cap = open_video(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, total // samples) if total else 5
    pose = PoseExtractor()
    votes, idx = [], 0
    while len(votes) < samples:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            _, im = pose.process(frame, idx * 33.0)
            if im is not None:
                h, w = frame.shape[:2]
                shoulder = (im[11] + im[12]) / 2 * (w, h)
                hip = (im[23] + im[24]) / 2 * (w, h)
                votes.append(shoulder - hip)      # image coordinates: x to the right, y down
        idx += 1
    cap.release()
    pose.close()
    if not votes:
        return "none"
    dx, dy = np.mean(votes, axis=0)
    if abs(dy) >= abs(dx):
        return "none" if dy < 0 else "180"       # shoulders above the hips = upright
    return "ccw" if dx > 0 else "cw"             # head points right -> rotate counter-clockwise
