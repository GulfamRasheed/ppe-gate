# PPE gate - training and test report

Training data: features\videos_check.csv  
Rows: 78, groups (person_id): 3  
Cross-validation: grouped (a person / image is never in both train and test).

## Helmet

Rows: 78 (39 Helmet, 39 No helmet)

### Model comparison (grouped cross-validation)

| model | accuracy | macro_F1 | violation_recall | false_stop_rate | folds | clip_accuracy | clip_macro_F1 | clip_violation_recall | clip_false_stop_rate |
|---|---|---|---|---|---|---|---|---|---|
| RandomForest (baseline) | 0.436 | 0.338 | 0.821 | 0.949 | 3 | 0.500 | 0.333 | 1.000 | 1.000 |
| SVM (RBF) | 0.500 | 0.333 | 1.000 | 1.000 | 3 | 0.500 | 0.333 | 1.000 | 1.000 |
| XGBoost | 0.833 | 0.829 | 0.667 | 0.000 | 3 | 0.833 | 0.829 | 0.667 | 0.000 |

Best model: **XGBoost**. Confusion matrix: `helmet_confusion_xgboost.png`

### Ablation (XGBoost): what each feature group adds

| features | n_features | accuracy | macro_F1 | violation_recall | false_stop_rate | folds | clip_accuracy | clip_macro_F1 | clip_violation_recall | clip_false_stop_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| color only | 50 | 0.205 | 0.186 | 0.359 | 0.949 | 3 | 0.167 | 0.143 | 0.333 | 1.000 |
| color + HOG | 374 | 0.833 | 0.829 | 0.667 | 0.000 | 3 | 0.833 | 0.829 | 0.667 | 0.000 |

## Vest

Rows: 78 (39 Vest, 39 No vest)

### Model comparison (grouped cross-validation)

| model | accuracy | macro_F1 | violation_recall | false_stop_rate | folds | clip_accuracy | clip_macro_F1 | clip_violation_recall | clip_false_stop_rate |
|---|---|---|---|---|---|---|---|---|---|
| RandomForest (baseline) | 0.962 | 0.962 | 0.949 | 0.026 | 3 | 1.000 | 1.000 | 1.000 | 0.000 |
| SVM (RBF) | 0.500 | 0.486 | 0.667 | 0.667 | 3 | 0.500 | 0.486 | 0.667 | 0.667 |
| XGBoost | 0.333 | 0.333 | 0.333 | 0.667 | 3 | 0.333 | 0.333 | 0.333 | 0.667 |

Best model: **RandomForest (baseline)**. Confusion matrix: `vest_confusion_randomforest.png`

### Ablation (XGBoost): what each feature group adds

| features | n_features | accuracy | macro_F1 | violation_recall | false_stop_rate | folds | clip_accuracy | clip_macro_F1 | clip_violation_recall | clip_false_stop_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| color only | 41 | 0.333 | 0.333 | 0.333 | 0.667 | 3 | 0.333 | 0.333 | 0.333 | 0.667 |
| color + hi-vis | 50 | 0.333 | 0.333 | 0.333 | 0.667 | 3 | 0.333 | 0.333 | 0.333 | 0.667 |
| color + hi-vis + HOG | 590 | 0.333 | 0.333 | 0.333 | 0.667 | 3 | 0.333 | 0.333 | 0.333 | 0.667 |

## Metric meanings

- **violation_recall**: share of people with missing PPE that were caught (most important; a missed violation is the costliest error).
- **false_stop_rate**: share of correctly dressed people wrongly stopped.
- **clip_*** metrics: after majority voting over all frames of a clip, as the gate demo does.
