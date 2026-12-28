"""
check_names.py - check the recorded videos BEFORE feature extraction.

  * lists files whose names do not follow  P03_C05_A1_DAY.mp4
  * shows a table: how many clips each person has for each case
  * warns about missing person/case combinations
  * checks that every case-9 clip (two people) has labels in clips.csv

Usage:
    python check_names.py --videos data/videos
"""
import argparse
import re
from pathlib import Path

import pandas as pd

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--clips", default="clips.csv")
    args = ap.parse_args()

    pattern = re.compile(config.FILENAME_PATTERN, re.IGNORECASE)
    good, bad = [], []
    for f in sorted(Path(args.videos).iterdir()):
        if f.is_dir() or f.name.startswith("."):
            continue
        m = pattern.match(f.name)
        if m:
            good.append({"file": f.name, "person": f"P{m.group(1)}", "case": int(m.group(2)),
                         "angle": f"A{m.group(3)}", "light": m.group(4).upper()})
        else:
            bad.append(f.name)

    print(f"{len(good)} correctly named videos, {len(bad)} wrongly named.")
    for b in bad:
        print("  BAD NAME:", b, "  (expected e.g. P03_C05_A1_DAY.mp4)")
    if not good:
        return
    df = pd.DataFrame(good)
    unknown = sorted(set(df["case"]) - set(config.CASES))
    if unknown:
        print("  Unknown case numbers:", unknown)

    print("\nClips per person and case:")
    print(pd.crosstab(df["person"], df["case"]).to_string())
    print("\nClips per angle and light:")
    print(pd.crosstab(df["angle"], df["light"]).to_string())

    missing = [(p, c) for p in sorted(df["person"].unique()) for c in config.CASES
               if c != 9 and not ((df["person"] == p) & (df["case"] == c)).any()]
    if missing:
        print(f"\n{len(missing)} person/case combinations have no clip yet, e.g.:",
              missing[:10])

    two = df[df["case"] == 9]["file"].tolist()
    if two:
        labelled = set()
        if Path(args.clips).exists():
            labelled = set(pd.read_csv(args.clips, dtype=str)["filename"].str.strip())
        need = [f for f in two if f not in labelled]
        print(f"\nCase-9 clips: {len(two)}; missing labels in {args.clips}: {len(need)}")
        for f in need:
            print("  add a row for", f)


if __name__ == "__main__":
    main()
