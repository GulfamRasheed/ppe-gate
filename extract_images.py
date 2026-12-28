"""
extract_images.py - build extra training rows from a PUBLISHED, labelled PPE
image dataset in YOLO format (for example Ultralytics Construction-PPE, or
Pictor-PPE / CHV after converting them to YOLO format).

YOLO format = images/<split>/*.jpg + labels/<split>/*.txt, one line per box:
    class_id  x_center  y_center  width  height     (all values 0..1)
and a data.yaml file with the class names.

For every annotated PERSON box we decide:
  helmet = 1 if a "helmet" box sits in the top part of the person box,
           0 if a "no_helmet" box sits there, otherwise unknown (row skipped
           for helmet training).
  vest   = 1 / 0 in the same way using "vest" / "no_vest" boxes in the torso part.
Then head and torso crops are taken from the person box and the SAME feature
function as for the videos is used.

Usage:
    python extract_images.py --dataset data/construction-ppe --out features/construction_ppe.csv
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from person_detect import boxes_from_body_box
from ppe_features import extract_features

# accepted class names in different datasets (lower-case)
PERSON = {"person", "worker", "people"}
HELMET = {"helmet", "hardhat", "hard_hat", "hard-hat", "hat"}
NO_HELMET = {"no_helmet", "no-hardhat", "no_hardhat", "head", "no-helmet"}
VEST = {"vest", "safety_vest", "safety vest", "safety-vest"}
NO_VEST = {"no_vest", "no-safety vest", "no_safety_vest", "no-vest"}


def yolo_to_xyxy(row, w, h):
    _, xc, yc, bw, bh = row
    return ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)


def center_in(box, region):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def label_person(pbox, pos_boxes, neg_boxes, y_from, y_to):
    """Look for PPE boxes inside a vertical band of the person box."""
    x1, y1, x2, y2 = pbox
    bw, bh = x2 - x1, y2 - y1
    region = (x1 - 0.1 * bw, y1 + y_from * bh, x2 + 0.1 * bw, y1 + y_to * bh)
    pos = any(center_in(b, region) for b in pos_boxes)
    neg = any(center_in(b, region) for b in neg_boxes)
    if pos and not neg:
        return 1
    if neg and not pos:
        return 0
    return np.nan            # unknown or contradictory -> not used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="folder that contains data.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None, help="dataset name stored in the table")
    ap.add_argument("--min-height", type=int, default=80,
                    help="ignore people smaller than this (pixels)")
    ap.add_argument("--limit", type=int, default=0, help="only use the first N images (testing)")
    args = ap.parse_args()

    root = Path(args.dataset)
    names = yaml.safe_load(open(root / "data.yaml"))["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    names = {int(k): str(v).lower() for k, v in names.items()}
    ids = lambda group: {k for k, v in names.items() if v in group}
    PERSON_ID, H_ID, NH_ID, V_ID, NV_ID = ids(PERSON), ids(HELMET), ids(NO_HELMET), ids(VEST), ids(NO_VEST)
    print("person:", PERSON_ID, "helmet:", H_ID, "no_helmet:", NH_ID, "vest:", V_ID, "no_vest:", NV_ID)

    images = sorted(list(root.glob("images/*/*.jpg")) + list(root.glob("images/*/*.png")))
    if args.limit:
        images = images[: args.limit]
    dataset_name = args.name or root.name

    rows = []
    for img_path in tqdm(images, desc="images"):
        split = img_path.parent.name
        lab = root / "labels" / split / (img_path.stem + ".txt")
        if not lab.exists():
            continue
        ann = np.loadtxt(lab, ndmin=2)
        if ann.size == 0:
            continue
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        boxes = {cid: [yolo_to_xyxy(r, w, h) for r in ann if int(r[0]) == cid]
                 for cid in set(int(r[0]) for r in ann)}
        get = lambda idset: [b for cid in idset for b in boxes.get(cid, [])]
        persons = get(PERSON_ID)
        for k, pb in enumerate(persons):
            if pb[3] - pb[1] < args.min_height:
                continue
            helmet = label_person(pb, get(H_ID), get(NH_ID), -0.05, 0.30)
            vest = label_person(pb, get(V_ID), get(NV_ID), 0.12, 0.70)
            if np.isnan(helmet) and np.isnan(vest):
                continue
            p = boxes_from_body_box(pb, w, h)
            if p is None:
                continue
            feats = extract_features(frame, p.head_box, p.torso_box)
            rows.append({"source": dataset_name, "clip": img_path.name,
                         "person_id": img_path.stem, "person_idx": k,
                         "split": split, "helmet": helmet, "vest": vest, **feats})

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nSaved {len(df)} person rows from {df['clip'].nunique()} images -> {args.out}")
    print("helmet labels:", df["helmet"].value_counts(dropna=False).to_dict())
    print("vest labels:  ", df["vest"].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
