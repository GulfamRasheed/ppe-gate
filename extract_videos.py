"""
extract_videos.py - build the training table from YOUR recorded gate videos.

For every video named like  P03_C05_A1_DAY.mp4 :
  1. take SAMPLE_FPS frames per second,
  2. find the person(s) with the chosen detector,
  3. crop head + torso and compute features,
  4. write one row per person per frame, with helmet/vest labels taken from the
     case number (config.CASES) or from clips.csv for special clips.

Usage:
    python extract_videos.py --videos data/videos --out features/videos.csv
    python extract_videos.py --videos data/videos --detector hog      # no MediaPipe

clips.csv (optional) overrides labels, e.g. for case 9 (two people). People are
listed LEFT to RIGHT as they appear in the frame:
    filename,persons,helmet,vest
    P03_C09_A1_DAY.mp4,P03;P07,1;0,1;1
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

import config
from person_detect import make_detector
from ppe_features import extract_features


def load_overrides(path):
    if not path or not Path(path).exists():
        return {}
    df = pd.read_csv(path, dtype=str)
    out = {}
    for _, r in df.iterrows():
        out[r["filename"].strip()] = {
            "persons": [p.strip() for p in str(r["persons"]).split(";")],
            "helmet": [int(x) for x in str(r["helmet"]).split(";")],
            "vest": [int(x) for x in str(r["vest"]).split(";")],
        }
    return out


def labels_for_clip(fname, case, person_code, overrides):
    """Return list of (person_code, helmet, vest) expected left-to-right."""
    if fname in overrides:
        o = overrides[fname]
        return list(zip(o["persons"], o["helmet"], o["vest"]))
    _, helmet, vest = config.CASES.get(case, (None, None, None))
    if helmet is None:
        return None
    return [(person_code, helmet, vest)]


def process_video(path, detector, expected, step_s):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps / config.SAMPLE_FPS)))
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            people = [p for p in detector.detect(frame)
                      if p.body_box[3] - p.body_box[1] >= config.MIN_PERSON_HEIGHT_PX]
            if len(expected) == 1 and people:
                # single-person clip: keep the biggest (closest) person
                people = [max(people, key=lambda p: (p.body_box[3] - p.body_box[1]))]
            if len(people) == len(expected):
                people.sort(key=lambda p: p.body_box[0])          # left to right
                for k, (p, (pcode, helmet, vest)) in enumerate(zip(people, expected)):
                    feats = extract_features(frame, p.head_box, p.torso_box)
                    rows.append({"frame": idx, "time_s": round(idx / fps, 2),
                                 "person_idx": k, "person_id": pcode,
                                 "quality": round(p.quality, 3),
                                 "helmet": helmet, "vest": vest, **feats})
        idx += 1
    cap.release()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="folder with the gate videos")
    ap.add_argument("--out", default=str(config.FEATURES_DIR / "videos.csv"))
    ap.add_argument("--clips", default="clips.csv", help="optional label overrides")
    ap.add_argument("--detector", default="mediapipe", choices=["mediapipe", "hog"])
    args = ap.parse_args()

    pattern = re.compile(config.FILENAME_PATTERN, re.IGNORECASE)
    files = sorted(f for f in Path(args.videos).iterdir() if pattern.match(f.name))
    if not files:
        sys.exit("No correctly named videos found. Run check_names.py first.")
    overrides = load_overrides(args.clips)
    detector = make_detector(args.detector)

    all_rows = []
    for f in tqdm(files, desc="videos"):
        m = pattern.match(f.name)
        person, case, angle, light = f"P{m.group(1)}", int(m.group(2)), f"A{m.group(3)}", m.group(4).upper()
        expected = labels_for_clip(f.name, case, person, overrides)
        if expected is None:
            print(f"  skip {f.name}: case {case} needs labels in clips.csv")
            continue
        rows = process_video(f, detector, expected, 1 / config.SAMPLE_FPS)
        for r in rows:
            r.update({"clip": f.name, "case": case, "angle": angle, "light": light,
                      "source": "own_videos"})
        if not rows:
            print(f"  warning: no usable frames in {f.name}")
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    meta = ["source", "clip", "person_id", "person_idx", "case", "angle", "light",
            "frame", "time_s", "quality", "helmet", "vest"]
    df = df[meta + [c for c in df.columns if c not in meta]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nSaved {len(df)} rows from {df['clip'].nunique()} clips "
          f"and {df['person_id'].nunique()} people -> {args.out}")


if __name__ == "__main__":
    main()
