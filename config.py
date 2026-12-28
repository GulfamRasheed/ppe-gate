"""
config.py - all settings for the PPE gate project in one place.

Change values here instead of inside the scripts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# Folders
# ----------------------------------------------------------------------------
MODELS_DIR = ROOT / "models"            # MediaPipe model + trained classifiers
FEATURES_DIR = ROOT / "features"        # CSV feature tables
RESULTS_DIR = ROOT / "results"          # metrics, confusion matrices, tables
LOGS_DIR = ROOT / "logs"                # gate decision logs (no images, no names)

POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")

# ----------------------------------------------------------------------------
# Video file naming:  P03_C05_A1_DAY.mp4
#   P03  = person (volunteer) number
#   C05  = case number (see CASES below)
#   A1   = camera angle (A1 = straight, A2 = 30 degrees)
#   DAY  = lighting (DAY, EVE, IN, OUT ...)
# ----------------------------------------------------------------------------
FILENAME_PATTERN = r"^P(\d{2})_C(\d{2})_A(\d)_([A-Z]+)\.(mp4|mov|avi|mkv)$"

# Case number -> (helmet label, vest label) for the person in the clip.
# 1 = wearing correctly, 0 = missing / not worn correctly, None = do not use for training
CASES = {
    1:  ("Helmet worn, vest worn",                 1, 1),
    2:  ("Helmet worn, no vest",                    1, 0),
    3:  ("No helmet, vest worn",                    0, 1),
    4:  ("No helmet, no vest",                      0, 0),
    5:  ("Helmet held in hand, vest worn",          0, 1),
    6:  ("Cap / shawl / turban, vest worn",         0, 1),
    7:  ("Helmet worn, yellow shirt (no vest)",     1, 0),
    8:  ("Helmet worn, vest off one shoulder",      1, 0),
    9:  ("Two people together (labels in clips.csv)", None, None),
    10: ("Walking through quickly",                 1, 1),
}

# ----------------------------------------------------------------------------
# Frame sampling
# ----------------------------------------------------------------------------
SAMPLE_FPS = 4                 # frames per second taken from each video
MIN_PERSON_HEIGHT_PX = 120     # ignore people smaller than this (too far away)
MIN_LANDMARK_VISIBILITY = 0.5  # MediaPipe visibility needed for head/shoulders

# ----------------------------------------------------------------------------
# Crop sizes used for feature extraction
# ----------------------------------------------------------------------------
HEAD_SIZE = (64, 64)           # (width, height)
TORSO_SIZE = (64, 96)

# ----------------------------------------------------------------------------
# Gate demo
# ----------------------------------------------------------------------------
VOTE_WINDOW = 8                # number of recent predictions used for the vote
VOTE_AGREEMENT = 0.75          # share of votes needed to decide
UNSURE_PROBA = 0.60            # below this probability a frame counts as "unsure"
