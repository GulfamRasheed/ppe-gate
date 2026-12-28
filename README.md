# Site Guardian: PPE Check at the Construction Site Gate

A camera at the site entry checks each worker for a **hard hat** and a **hi-vis vest**
before they enter. It uses **classical machine learning only** (SVM, XGBoost, Random
Forest on hand-made features). MediaPipe is used only to locate the person's head and
shoulders. **No face recognition, and no images are stored.**

```
camera frame ─► MediaPipe Pose ─► head crop + torso crop ─► colour / hi-vis / HOG features
            ─► helmet model + vest model ─► vote over ~2 s ─► ALLOWED / STOP / STEP CLOSER
```

---

## 1. Setup (once)

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python download_models.py        # downloads the MediaPipe pose model (~6 MB)
```

## 2. Try the demo straight away

`models/` already contains **starter models** trained on the public Ultralytics
Construction-PPE images (see section 7), so you can test before recording anything:

```bash
python gate_demo.py              # laptop webcam, press Q to quit
```

Put on a helmet and vest, or take them off, and watch the banner change.
(The starter models were saved with scikit-learn 1.9 and XGBoost 3.4. If they fail to
load on your version, retrain them: download the Construction-PPE zip from
https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip,
then run sections 4 and 5 with `extract_images.py` and `train_eval.py`.) These
starter models were trained on internet photos, so expect mistakes. Your own
recordings (below) will make it much better.

## 3. Record your data

**File names must look like `P03_C05_A1_DAY.mp4`:**

| Part | Meaning | Examples |
|---|---|---|
| `P03` | volunteer number | P01 ... P12 |
| `C05` | case number (table below) | C01 ... C10 |
| `A1` | camera angle | A1 = straight, A2 = 30 degrees |
| `DAY` | lighting | DAY, EVE, IN, OUT |

**Cases** (labels are set automatically from the case number; edit `config.py` to change them):

| Case | What the volunteer does | Helmet | Vest |
|---|---|---|---|
| C01 | Helmet worn, vest worn | 1 | 1 |
| C02 | Helmet worn, no vest | 1 | 0 |
| C03 | No helmet, vest worn | 0 | 1 |
| C04 | No helmet, no vest | 0 | 0 |
| C05 | Helmet held in hand, vest worn | 0 | 1 |
| C06 | Cap / shawl / turban instead of helmet, vest worn | 0 | 1 |
| C07 | Helmet worn, yellow shirt instead of vest | 1 | 0 |
| C08 | Helmet worn, vest hanging off one shoulder | 1 | 0 |
| C09 | Two people together, labels go in `clips.csv` | - | - |
| C10 | Walking through quickly, fully dressed | 1 | 1 |

**Recording checklist**
- Phone on a tripod at head height (about 1.5 m), 3 to 5 m from a taped "stop here" mark.
- 1080p, 30 fps. Each clip 5 to 10 seconds: walk in, stop at the mark for 2 to 3 seconds, walk out.
- 10 to 12 volunteers, both angles, day and evening or indoor light, normal clothes **and** shalwar kameez.
- Signed consent from every volunteer. Do not record people who have not agreed.
- For C09 clips, add a row to `clips.csv` with the people listed **left to right**:
  `P03_C09_A1_DAY.mp4,P03;P07,1;0,1;1` (P03 has helmet and vest, P07 has no helmet but has a vest).

Check the names before going further:
```bash
python check_names.py --videos data/videos
```

## 4. Build the feature table

```bash
python extract_videos.py --videos data/videos --out features/videos.csv
```
Optional extra training data from a public dataset in YOLO format:
```bash
python extract_images.py --dataset data/construction-ppe --out features/construction_ppe.csv
```

## 5. Train and test

```bash
# your videos only (leave-one-person-out when you have <= 12 people)
python train_eval.py --features features/videos.csv

# your videos + public images
python train_eval.py --features features/videos.csv features/construction_ppe.csv

# plus a separate real-site test set that is never used for training
python train_eval.py --features features/videos.csv --test features/site_test.csv
```

Results go to `results/` (`report.md`, comparison and ablation CSVs, confusion matrices).
The best model for each target is saved to `models/` and used by the demo.

**Why the split is by person:** frames from the same clip are almost identical. If
frames from one clip were in both training and testing, accuracy would look close to
100% but mean nothing. `train_eval.py` always keeps all of one person's rows together.

## 6. Run the gate

```bash
python gate_demo.py                                  # webcam
python gate_demo.py --source 1                       # phone connected by USB (e.g. DroidCam)
python gate_demo.py --source "http://PHONE_IP:8080/video"   # phone IP-camera app
python gate_demo.py --source clip.mp4 --out result.mp4 --no-window
```
Decisions (time + result only) are logged to `logs/gate_log.csv`.
Voting and thresholds are set in `config.py` (`VOTE_WINDOW`, `VOTE_AGREEMENT`, `UNSURE_PROBA`).

## 7. Example results (public images, not your data)

`example_results_construction_ppe/` shows a full run on the **Ultralytics
Construction-PPE** dataset (1,000 images, CC BY 4.0, Ultralytics team, 2026). It
contained 2,142 labelled workers in 982 images, with 5-fold cross-validation grouped
by image:

| Target | Best model | Accuracy | Macro F1 | Violations caught | Compliant wrongly stopped |
|---|---|---|---|---|---|
| Helmet | XGBoost | 0.86 | 0.83 | 76% | 10% |
| Vest | XGBoost | 0.95 | 0.93 | 90% | 4% |

Notes on these results:
- They used the dataset's person boxes with fixed proportions for the head and torso,
  not MediaPipe crops, and internet photos rather than a gate camera. Your own gate
  recordings with MediaPipe are the results that matter for the project.
- The dataset README says it combines human-collected and generated images.
- Ablation: HOG shape features improved helmet F1 from 0.81 to 0.83. For vests, colour
  alone already did most of the work (0.92 to 0.93).

## 8. Files

| File | What it does |
|---|---|
| `config.py` | all settings (folders, cases, sampling rate, voting) |
| `person_detect.py` | finds people and builds head and torso boxes (MediaPipe, or HOG fallback) |
| `ppe_features.py` | colour, hi-vis and HOG features from the crops |
| `extract_videos.py` | your gate videos into a feature table |
| `extract_images.py` | a public YOLO-format PPE dataset into a feature table |
| `train_eval.py` | model comparison, ablation, grouped cross-validation, saves models |
| `gate_demo.py` | live gate with voting, abstention and logging |
| `check_names.py` | checks video names and counts clips per person and case |
| `download_models.py` | downloads the MediaPipe pose model |
| `clips.csv` | labels for two-person clips (C09) |

## 9. Known limitations

- The HOG fallback detector (`--detector hog`) is only for quick tests. It sometimes
  mistakes objects for people. Use MediaPipe for real results.
- Only the closest person at the gate is checked at a time; workers should pass one by one.
- A helmet in an unusual colour, or a vest covered by a jacket, may be missed. Record such
  cases and add them to training.
- The system supports, and does not replace, the site safety officer.
