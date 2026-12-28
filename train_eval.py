"""
train_eval.py - train and test the helmet and vest classifiers.

What it does
  1. Loads one or more feature tables (CSV) made by extract_videos.py /
     extract_images.py.
  2. For each target (helmet, vest):
       a) compares Random Forest (baseline), SVM and XGBoost with
          GROUPED cross-validation: all rows of one person (videos) or one image
          (datasets) are always in the same fold, so the model is always tested
          on people / scenes it has never seen.  With <= 12 people this is
          leave-one-person-out.
       b) runs an ablation study (which feature groups help) with XGBoost.
       c) if the table has a 'clip' column with several frames per clip, also
          reports CLIP-LEVEL accuracy after majority voting (like the gate demo).
       d) trains the best model on all data and saves it to models/.
  3. Optionally tests the saved models on a separate table (--test), e.g. real
     site footage or a published dataset the model never saw.

Outputs (results/ folder)
  <target>_model_comparison.csv, <target>_ablation.csv,
  <target>_confusion_<model>.png, <target>_external_test.csv, report.md

Usage
  python train_eval.py --features features/videos.csv
  python train_eval.py --features features/videos.csv features/construction_ppe.csv
  python train_eval.py --features features/videos.csv --test features/site_test.csv
"""
import argparse
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, recall_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import config
from ppe_features import FEATURE_SETS, FINAL_SET, select_columns

LABEL_NAMES = {"helmet": ["No helmet", "Helmet"], "vest": ["No vest", "Vest"]}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def make_models(y, svm_max_rows):
    neg, pos = (y == 0).sum(), (y == 1).sum()
    spw = float(neg) / max(pos, 1)     # XGBoost weight for the positive class
    return {
        "RandomForest (baseline)": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=0),
        "SVM (RBF)": SVMWithCap(svm_max_rows),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.5, scale_pos_weight=spw, eval_metric="logloss",
            n_jobs=-1, random_state=0),
    }


class SVMWithCap:
    """RBF-SVM with scaling + PCA. SVM training time grows quickly with the
    number of rows, so training uses a random sample of at most max_rows rows."""

    def __init__(self, max_rows=6000):
        self.max_rows = max_rows

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if len(y) > self.max_rows:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(y), self.max_rows, replace=False)
            X, y = X[idx], y[idx]
        n_comp = int(min(60, X.shape[1], len(y) - 1))
        self.pipe = Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=n_comp, random_state=0)),
            # calibrated SVM gives probabilities (needed for voting in the gate demo)
            ("svm", CalibratedClassifierCV(
                estimator=SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced",
                              random_state=0),
                ensemble=False, cv=3)),
        ]).fit(X, y)
        self.classes_ = self.pipe.classes_
        return self

    def predict(self, X):
        return self.pipe.predict(np.asarray(X))

    def predict_proba(self, X):
        return self.pipe.predict_proba(np.asarray(X))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def scores(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    compliant = y_true == 1
    false_stop = float((y_pred[compliant] == 0).mean()) if compliant.any() else np.nan
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_F1": f1_score(y_true, y_pred, average="macro"),
        "violation_recall": recall_score(y_true, y_pred, pos_label=0),   # missing PPE caught
        "false_stop_rate": false_stop,                                   # compliant wrongly stopped
    }


def clip_vote_scores(df_part, y_pred):
    """Majority vote of frame predictions per (clip, person) - like the gate demo."""
    tmp = df_part[["clip", "person_idx", "_y"]].copy()
    tmp["pred"] = y_pred
    g = tmp.groupby(["clip", "person_idx"]).agg(y=("_y", "first"), pred=("pred", "mean"))
    if len(g) == len(tmp):        # one row per clip -> voting makes no difference
        return None
    s = scores(g["y"], (g["pred"] >= 0.5).astype(int))
    return {f"clip_{k}": v for k, v in s.items()}


def cross_validate(model_fn, X, y, groups, df_part, folds):
    n_groups = len(np.unique(groups))
    k = min(folds, n_groups)
    pred = np.zeros(len(y), dtype=int)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        m = model_fn()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    res = scores(y, pred)
    res["folds"] = k
    vote = clip_vote_scores(df_part, pred)
    if vote:
        res.update(vote)
    return res, pred


# ---------------------------------------------------------------------------
def plot_confusion(y, pred, target, model_name, out_dir):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES[target])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    disp.plot(ax=ax, cmap="Greens", colorbar=False, values_format="d")
    ax.set_title(f"{target}: {model_name}", fontsize=10)
    fig.tight_layout()
    safe = model_name.split(" ")[0].lower()
    path = out_dir / f"{target}_confusion_{safe}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fmt_table(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.values]
    return "\n".join([header, sep] + rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", required=True, help="training CSV file(s)")
    ap.add_argument("--test", default=None, help="optional external test CSV")
    ap.add_argument("--targets", nargs="+", default=["helmet", "vest"])
    ap.add_argument("--group-col", default="person_id",
                    help="rows with the same value are kept in the same fold")
    ap.add_argument("--folds", type=int, default=12)
    ap.add_argument("--svm-max-rows", type=int, default=6000)
    ap.add_argument("--no-ablation", action="store_true")
    args = ap.parse_args()

    out_dir = config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.concat([pd.read_csv(f) for f in args.features], ignore_index=True)
    if "clip" not in df.columns:
        df["clip"] = np.arange(len(df)).astype(str)
    if "person_idx" not in df.columns:
        df["person_idx"] = 0
    print(f"Loaded {len(df)} rows from {len(args.features)} file(s); "
          f"{df[args.group_col].nunique()} groups ('{args.group_col}').")

    report = ["# PPE gate - training and test report", "",
              f"Training data: {', '.join(args.features)}  ",
              f"Rows: {len(df)}, groups ({args.group_col}): {df[args.group_col].nunique()}  ",
              "Cross-validation: grouped (a person / image is never in both train and test).", ""]

    for target in args.targets:
        part = df[df[target].notna()].reset_index(drop=True).copy()
        part["_y"] = part[target].astype(int)
        y = part["_y"].values
        groups = part[args.group_col].astype(str).values
        print(f"\n=== {target.upper()} : {len(part)} rows, "
              f"{(y == 1).sum()} with / {(y == 0).sum()} without ===")
        report += [f"## {target.capitalize()}", "",
                   f"Rows: {len(part)} ({(y == 1).sum()} {LABEL_NAMES[target][1]}, "
                   f"{(y == 0).sum()} {LABEL_NAMES[target][0]})", ""]

        cols = select_columns(part.columns, FINAL_SET[target])
        X = part[cols].values.astype(np.float32)

        # ---- 1) model comparison
        rows, preds = [], {}
        for name, proto in make_models(y, args.svm_max_rows).items():
            t0 = time.time()
            fn = (lambda p=proto: p.__class__(**p.get_params())) if hasattr(proto, "get_params") \
                else (lambda p=proto: SVMWithCap(p.max_rows))
            res, pred = cross_validate(fn, X, y, groups, part, args.folds)
            res = {"model": name, **res, "seconds": round(time.time() - t0, 1)}
            rows.append(res)
            preds[name] = pred
            print(f"  {name:24s} acc={res['accuracy']:.3f}  F1={res['macro_F1']:.3f}  "
                  f"violation_recall={res['violation_recall']:.3f}  "
                  f"false_stop={res['false_stop_rate']:.3f}")
        comp = pd.DataFrame(rows)
        comp.to_csv(out_dir / f"{target}_model_comparison.csv", index=False)
        best = comp.sort_values("macro_F1", ascending=False).iloc[0]["model"]
        cm_path = plot_confusion(y, preds[best], target, best, out_dir)
        report += ["### Model comparison (grouped cross-validation)", "",
                   fmt_table(comp.drop(columns=["seconds"])), "",
                   f"Best model: **{best}**. Confusion matrix: `{cm_path.name}`", ""]

        # ---- 2) ablation with XGBoost
        if not args.no_ablation:
            abl = []
            for set_name, prefixes in FEATURE_SETS[target].items():
                c = select_columns(part.columns, prefixes)
                Xs = part[c].values.astype(np.float32)
                proto = make_models(y, args.svm_max_rows)["XGBoost"]
                res, _ = cross_validate(lambda p=proto: p.__class__(**p.get_params()),
                                        Xs, y, groups, part, args.folds)
                abl.append({"features": set_name, "n_features": len(c), **res})
                print(f"  ablation {set_name:22s} F1={res['macro_F1']:.3f}")
            abl = pd.DataFrame(abl)
            abl.to_csv(out_dir / f"{target}_ablation.csv", index=False)
            report += ["### Ablation (XGBoost): what each feature group adds", "",
                       fmt_table(abl), ""]

        # ---- 3) final model on all data
        final = make_models(y, args.svm_max_rows)[best]
        final.fit(X, y)
        joblib.dump({"model": final, "columns": cols, "model_name": best, "target": target},
                    config.MODELS_DIR / f"{target}_model.joblib")
        print(f"  saved models/{target}_model.joblib ({best})")

        # ---- 4) external test set
        if args.test:
            tdf = pd.read_csv(args.test)
            tdf = tdf[tdf[target].notna()]
            if len(tdf):
                tp = final.predict(tdf[cols].values.astype(np.float32))
                ext = {"test_file": args.test, "rows": len(tdf),
                       **scores(tdf[target].astype(int), tp)}
                pd.DataFrame([ext]).to_csv(out_dir / f"{target}_external_test.csv", index=False)
                print(f"  external test: acc={ext['accuracy']:.3f} F1={ext['macro_F1']:.3f}")
                report += ["### External test (never seen during training)", "",
                           fmt_table(pd.DataFrame([ext])), ""]

    report += ["## Metric meanings", "",
               "- **violation_recall**: share of people with missing PPE that were caught "
               "(most important; a missed violation is the costliest error).",
               "- **false_stop_rate**: share of correctly dressed people wrongly stopped.",
               "- **clip_*** metrics: after majority voting over all frames of a clip, as the "
               "gate demo does.", ""]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
