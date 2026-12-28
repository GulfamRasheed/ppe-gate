"""
gate_demo.py - live PPE check at the site entry gate.

Shows the camera feed with:
   GREEN  "ALLOWED - PPE complete"
   RED    "STOP - missing helmet / vest"
   YELLOW "CHECKING..." / "STEP CLOSER" / "FACE THE CAMERA"

How a decision is made
  * The closest (largest) person in view is the person at the gate.
  * Every frame the helmet and vest models give a probability.
  * Frames where the model is unsure (probability between 0.4 and 0.6) are ignored.
  * The last VOTE_WINDOW sure frames vote. A decision needs VOTE_AGREEMENT
    (default 75%) of the votes, so one bad frame cannot open or close the gate.
  * If the person is too small, or the head/shoulders are not clearly visible,
    the system asks them to step closer instead of guessing (abstention).

Privacy: no faces are recognised and no images are saved. Only the time and the
decision are written to logs/gate_log.csv.

Usage
  python gate_demo.py                      # laptop webcam (camera 0)
  python gate_demo.py --source 1           # second camera / phone via USB
  python gate_demo.py --source "http://192.168.1.5:8080/video"   # phone IP-camera app
  python gate_demo.py --source test.mp4 --out demo_result.mp4 --no-window
  Press Q to quit.
"""
import argparse
import csv
import time
from collections import deque
from datetime import datetime

import cv2
import joblib
import numpy as np

import config
from person_detect import make_detector
from ppe_features import extract_features

GREEN, RED, YELLOW, WHITE = (60, 180, 75), (40, 40, 220), (0, 200, 255), (255, 255, 255)


class Voter:
    """Keeps the last N confident predictions for one item (helmet or vest)."""

    def __init__(self):
        self.votes = deque(maxlen=config.VOTE_WINDOW)

    def add(self, proba_ok):
        if max(proba_ok, 1 - proba_ok) >= config.UNSURE_PROBA:
            self.votes.append(1 if proba_ok >= 0.5 else 0)

    def status(self):
        if len(self.votes) < max(3, config.VOTE_WINDOW // 2):
            return "checking"
        share = float(np.mean(self.votes))
        if share >= config.VOTE_AGREEMENT:
            return "ok"
        if share <= 1 - config.VOTE_AGREEMENT:
            return "missing"
        return "checking"

    def reset(self):
        self.votes.clear()


def load_model(target):
    path = config.MODELS_DIR / f"{target}_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train first: python train_eval.py ...")
    return joblib.load(path)


def proba_ok(bundle, feats):
    x = np.array([[feats.get(c, 0.0) for c in bundle["columns"]]], dtype=np.float32)
    p = bundle["model"].predict_proba(x)[0]
    classes = list(bundle["model"].classes_)
    return float(p[classes.index(1)])


def draw_banner(frame, text, color):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 64), color, -1)
    cv2.putText(frame, text, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, WHITE, 3, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index, video file or stream URL")
    ap.add_argument("--detector", default="mediapipe", choices=["mediapipe", "hog"])
    ap.add_argument("--out", default=None, help="save the annotated video here")
    ap.add_argument("--no-window", action="store_true", help="do not open a window")
    args = ap.parse_args()

    helmet_m, vest_m = load_model("helmet"), load_model("vest")
    detector = make_detector(args.detector)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None

    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.LOGS_DIR / "gate_log.csv"
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["time", "decision", "helmet_votes_ok", "vest_votes_ok"])

    helmet_v, vest_v = Voter(), Voter()
    last_seen, last_decision, n = time.time(), None, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        people = detector.detect(frame)
        people = [p for p in people if p.body_box[3] - p.body_box[1] > 40]
        text, color = "WAITING FOR WORKER", (90, 90, 90)

        if not people:
            if time.time() - last_seen > 1.5:      # gate empty -> next person starts fresh
                helmet_v.reset(), vest_v.reset()
        else:
            last_seen = time.time()
            p = max(people, key=lambda q: q.body_box[3] - q.body_box[1])
            height = p.body_box[3] - p.body_box[1]
            if height < config.MIN_PERSON_HEIGHT_PX:
                text, color = "STEP CLOSER", YELLOW
            elif args.detector == "mediapipe" and p.quality < config.MIN_LANDMARK_VISIBILITY:
                text, color = "FACE THE CAMERA", YELLOW
            else:
                feats = extract_features(frame, p.head_box, p.torso_box)
                ph, pv = proba_ok(helmet_m, feats), proba_ok(vest_m, feats)
                helmet_v.add(ph)
                vest_v.add(pv)
                hs, vs = helmet_v.status(), vest_v.status()
                missing = [name for name, s in (("helmet", hs), ("vest", vs)) if s == "missing"]
                if missing:
                    text, color = "STOP - missing " + " + ".join(missing), RED
                elif hs == "ok" and vs == "ok":
                    text, color = "ALLOWED - PPE complete", GREEN
                else:
                    text, color = "CHECKING...", YELLOW
                # draw crops
                for box, s in ((p.head_box, hs), (p.torso_box, vs)):
                    c = GREEN if s == "ok" else RED if s == "missing" else YELLOW
                    cv2.rectangle(frame, box[:2], box[2:], c, 2)
                cv2.putText(frame, f"helmet p={ph:.2f}  vest p={pv:.2f}",
                            (p.body_box[0], max(80, p.body_box[1] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
            cv2.rectangle(frame, p.body_box[:2], p.body_box[2:], (200, 200, 200), 1)

        draw_banner(frame, text, color)
        if text != last_decision and (text.startswith("ALLOWED") or text.startswith("STOP")):
            log.writerow([datetime.now().isoformat(timespec="seconds"), text,
                          list(helmet_v.votes).count(1), list(vest_v.votes).count(1)])
        last_decision = text

        if args.out:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if not args.no_window:
            cv2.imshow("PPE gate (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break

    cap.release()
    if writer:
        writer.release()
    log_f.close()
    cv2.destroyAllWindows()
    print(f"Processed {n} frames. Decisions logged to {log_path}")


if __name__ == "__main__":
    main()
