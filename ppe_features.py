"""
ppe_features.py - turn a HEAD crop and a TORSO crop into numbers (features).

All features are classical, hand-made features (no deep learning):

  color : HSV colour histograms + share of pixels in typical PPE colours
          (hard hats: yellow, white, orange, red, blue; vests: fluorescent
          yellow-green and orange) + mean colour of top/bottom halves.
  hivis : vest-specific cues - share of fluorescent pixels and a
          "reflective strip" score (bright, low-saturation horizontal bands).
  hog   : HOG (Histogram of Oriented Gradients) shape features. A helmet's
          round dome and brim have different edges than hair or a cap.

Each feature column name starts with its group, e.g. "head_color_h03",
"torso_hog_0101". train_eval.py uses these prefixes for the ablation study.
"""
from typing import Dict

import cv2
import numpy as np
from skimage.feature import hog

import config

# HSV colour ranges (OpenCV: H 0-179, S 0-255, V 0-255)
COLOR_RANGES = {
    "yellow":   [((20, 100, 120), (34, 255, 255))],
    "hivis":    [((28, 120, 150), (45, 255, 255))],          # fluorescent yellow-green
    "orange":   [((5, 120, 120), (19, 255, 255))],
    "red":      [((0, 120, 80), (4, 255, 255)), ((170, 120, 80), (179, 255, 255))],
    "blue":     [((95, 100, 60), (130, 255, 255))],
    "green":    [((46, 80, 60), (85, 255, 255))],
    "white":    [((0, 0, 190), (179, 40, 255))],
    "dark":     [((0, 0, 0), (179, 255, 60))],               # hair, dark caps
    "skin":     [((0, 30, 80), (20, 170, 255))],
}


def _resize(img, size):
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _color_fractions(hsv: np.ndarray) -> Dict[str, float]:
    total = hsv.shape[0] * hsv.shape[1]
    out = {}
    for name, ranges in COLOR_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        out[name] = float(mask.sum() / 255) / total
    return out


def _color_features(crop_bgr: np.ndarray, prefix: str) -> Dict[str, float]:
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    feats = {}
    # hue histogram only over coloured pixels (saturation > 40)
    sat_mask = (hsv[:, :, 1] > 40).astype(np.uint8)
    h_hist = cv2.calcHist([hsv], [0], sat_mask, [18], [0, 180]).ravel()
    h_hist = h_hist / (h_hist.sum() + 1e-6)
    s_hist = cv2.calcHist([hsv], [1], None, [4], [0, 256]).ravel()
    v_hist = cv2.calcHist([hsv], [2], None, [4], [0, 256]).ravel()
    s_hist /= s_hist.sum() + 1e-6
    v_hist /= v_hist.sum() + 1e-6
    for i, v in enumerate(h_hist):
        feats[f"{prefix}_color_h{i:02d}"] = float(v)
    for i, v in enumerate(s_hist):
        feats[f"{prefix}_color_s{i}"] = float(v)
    for i, v in enumerate(v_hist):
        feats[f"{prefix}_color_v{i}"] = float(v)
    for name, frac in _color_fractions(hsv).items():
        feats[f"{prefix}_color_frac_{name}"] = frac
    # mean colour of top half vs bottom half (helmet sits on top of the head)
    half = hsv.shape[0] // 2
    for part, region in (("top", hsv[:half]), ("bot", hsv[half:])):
        m = region.reshape(-1, 3).mean(axis=0) / np.array([180.0, 255.0, 255.0])
        feats[f"{prefix}_color_{part}_h"], feats[f"{prefix}_color_{part}_s"], \
            feats[f"{prefix}_color_{part}_v"] = map(float, m)
    # top-half colour fractions for the head (helmet colour should be on top)
    if prefix == "head":
        for name, frac in _color_fractions(hsv[:half]).items():
            feats[f"head_color_topfrac_{name}"] = frac
    return feats


def _hivis_features(torso_bgr: np.ndarray) -> Dict[str, float]:
    hsv = cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2HSV)
    fr = _color_fractions(hsv)
    feats = {
        "torso_hivis_fluo": fr["hivis"] + fr["yellow"] * 0.5,
        "torso_hivis_orange": fr["orange"],
    }
    # reflective strips: rows that are mostly bright and low-saturation
    bright = ((hsv[:, :, 2] > 200) & (hsv[:, :, 1] < 60)).mean(axis=1)
    feats["torso_hivis_strip_rows"] = float((bright > 0.45).mean())
    feats["torso_hivis_strip_max"] = float(bright.max())
    # vest = high colour in centre AND sides (shirt patterns differ)
    w = hsv.shape[1]
    fluo_mask = cv2.inRange(hsv, np.array((20, 110, 140), np.uint8),
                            np.array((45, 255, 255), np.uint8)) / 255.0
    orange_mask = cv2.inRange(hsv, np.array((5, 120, 120), np.uint8),
                              np.array((19, 255, 255), np.uint8)) / 255.0
    vest_mask = np.clip(fluo_mask + orange_mask, 0, 1)
    thirds = [vest_mask[:, : w // 3].mean(), vest_mask[:, w // 3: 2 * w // 3].mean(),
              vest_mask[:, 2 * w // 3:].mean()]
    feats["torso_hivis_left"], feats["torso_hivis_mid"], feats["torso_hivis_right"] = map(float, thirds)
    feats["torso_hivis_balance"] = float(min(thirds) / (max(thirds) + 1e-6))
    # edges inside the vest-coloured area (vests have seams, strips, pockets)
    edges = cv2.Canny(cv2.cvtColor(torso_bgr, cv2.COLOR_BGR2GRAY), 80, 160) / 255.0
    feats["torso_hivis_edge_density"] = float(edges.mean())
    return feats


def _hog_features(crop_bgr: np.ndarray, prefix: str) -> Dict[str, float]:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    vec = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
              block_norm="L2-Hys", feature_vector=True)
    return {f"{prefix}_hog_{i:04d}": float(v) for i, v in enumerate(vec)}


def crop(frame_bgr: np.ndarray, box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return frame_bgr[y1:y2, x1:x2]


def extract_features(frame_bgr: np.ndarray, head_box, torso_box) -> Dict[str, float]:
    """Return one dictionary of features for one person in one frame."""
    head = _resize(crop(frame_bgr, head_box), config.HEAD_SIZE)
    torso = _resize(crop(frame_bgr, torso_box), config.TORSO_SIZE)
    feats = {}
    feats.update(_color_features(head, "head"))
    feats.update(_hog_features(head, "head"))
    feats.update(_color_features(torso, "torso"))
    feats.update(_hivis_features(torso))
    feats.update(_hog_features(torso, "torso"))
    return feats


# Feature groups used by the ablation study in train_eval.py
FEATURE_SETS = {
    "helmet": {
        "color only":        ["head_color_"],
        "color + HOG":       ["head_color_", "head_hog_"],
    },
    "vest": {
        "color only":        ["torso_color_"],
        "color + hi-vis":    ["torso_color_", "torso_hivis_"],
        "color + hi-vis + HOG": ["torso_color_", "torso_hivis_", "torso_hog_"],
    },
}

# The full set used for the final models
FINAL_SET = {
    "helmet": ["head_color_", "head_hog_"],
    "vest": ["torso_color_", "torso_hivis_", "torso_hog_"],
}


def select_columns(all_columns, prefixes):
    return [c for c in all_columns if any(c.startswith(p) for p in prefixes)]
