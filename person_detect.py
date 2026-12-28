"""
person_detect.py - find people in a frame and return their HEAD and TORSO boxes.

Two detectors are available:

  * "mediapipe" (recommended): MediaPipe Pose Landmarker gives 33 body points
    per person. Head and torso boxes are built from the nose, ears, shoulders
    and hips, so the crops follow the body even when the person bends or turns.

  * "hog" (fallback): OpenCV's built-in HOG people detector. It only gives a
    full-body rectangle, so the head is taken as the top part of the box and the
    torso as the middle part. Works without downloading any model, but is less
    accurate. Useful for quick tests.

Every detector returns a list of Person objects (see below).
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config

Box = Tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


@dataclass
class Person:
    body_box: Box            # whole person (for drawing and size checks)
    head_box: Box
    torso_box: Box
    quality: float           # 0..1, how reliable the crops are (visibility)


def _clip_box(box, w, h) -> Optional[Box]:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return (x1, y1, x2, y2)


def boxes_from_body_box(body: Box, w: int, h: int) -> Optional[Person]:
    """Head and torso as fixed proportions of a full-body box.
    Used by the HOG detector and for labelled dataset images."""
    x1, y1, x2, y2 = body
    bw, bh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    head = _clip_box((cx - 0.30 * bw, y1 - 0.02 * bh, cx + 0.30 * bw, y1 + 0.20 * bh), w, h)
    torso = _clip_box((x1 + 0.05 * bw, y1 + 0.17 * bh, x2 - 0.05 * bw, y1 + 0.55 * bh), w, h)
    body_c = _clip_box(body, w, h)
    if head is None or torso is None or body_c is None:
        return None
    return Person(body_c, head, torso, quality=0.6)


# ---------------------------------------------------------------------------
# MediaPipe detector
# ---------------------------------------------------------------------------
class MediaPipeDetector:
    # landmark indices (MediaPipe Pose)
    NOSE, L_EAR, R_EAR = 0, 7, 8
    L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24

    def __init__(self, max_people: int = 4):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        if not config.POSE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Pose model not found at {config.POSE_MODEL_PATH}.\n"
                f"Run:  python download_models.py")
        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.POSE_MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=max_people,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(opts)

    def detect(self, frame_bgr: np.ndarray) -> List[Person]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(image)
        people = []
        for lms in result.pose_landmarks:
            p = self._person_from_landmarks(lms, w, h)
            if p is not None:
                people.append(p)
        return people

    def _person_from_landmarks(self, lms, w, h) -> Optional[Person]:
        def pt(i):
            return np.array([lms[i].x * w, lms[i].y * h]), (lms[i].visibility or 0.0)

        nose, v_nose = pt(self.NOSE)
        le, v_le = pt(self.L_EAR)
        re, v_re = pt(self.R_EAR)
        ls, v_ls = pt(self.L_SH)
        rs, v_rs = pt(self.R_SH)
        lh, v_lh = pt(self.L_HIP)
        rh, v_rh = pt(self.R_HIP)

        shoulder_w = np.linalg.norm(ls - rs)
        if shoulder_w < 10:
            return None
        ear_w = np.linalg.norm(le - re)

        # ---- head box: around the nose, extended upwards for the helmet
        head_w = max(1.8 * ear_w, 0.75 * shoulder_w)
        hx = (nose[0] + (le[0] + re[0]) / 2) / 2
        head = (hx - 0.6 * head_w, nose[1] - 1.15 * head_w,
                hx + 0.6 * head_w, nose[1] + 0.35 * head_w)

        # ---- torso box: shoulders down to hips (estimate hips if not visible)
        sh_y = (ls[1] + rs[1]) / 2
        if min(v_lh, v_rh) > 0.3:
            hip_y = (lh[1] + rh[1]) / 2
        else:
            hip_y = sh_y + 1.4 * shoulder_w
        x_left, x_right = min(ls[0], rs[0]), max(ls[0], rs[0])
        torso = (x_left - 0.15 * shoulder_w, sh_y - 0.10 * shoulder_w,
                 x_right + 0.15 * shoulder_w, hip_y)

        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        body = (min(xs), min(min(ys), head[1]), max(xs), max(ys))

        head_c, torso_c, body_c = (_clip_box(head, w, h), _clip_box(torso, w, h),
                                   _clip_box(body, w, h))
        if head_c is None or torso_c is None or body_c is None:
            return None
        quality = float(np.mean([v_nose, v_le, v_re, v_ls, v_rs]))
        return Person(body_c, head_c, torso_c, quality)


# ---------------------------------------------------------------------------
# HOG fallback detector
# ---------------------------------------------------------------------------
class HogDetector:
    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame_bgr: np.ndarray) -> List[Person]:
        h, w = frame_bgr.shape[:2]
        scale = 1.0
        if w > 960:                       # speed up on large frames
            scale = 960 / w
            small = cv2.resize(frame_bgr, None, fx=scale, fy=scale)
        else:
            small = frame_bgr
        rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8),
                                                   padding=(8, 8), scale=1.05)
        people = []
        for (x, y, rw, rh), wt in zip(rects, np.ravel(weights) if len(rects) else []):
            body = (x / scale, y / scale, (x + rw) / scale, (y + rh) / scale)
            p = boxes_from_body_box(body, w, h)
            if p is not None:
                p.quality = float(min(1.0, max(0.0, wt)))
                people.append(p)
        return people


def make_detector(name: str = "mediapipe"):
    name = name.lower()
    if name == "mediapipe":
        return MediaPipeDetector()
    if name == "hog":
        return HogDetector()
    raise ValueError("detector must be 'mediapipe' or 'hog'")
