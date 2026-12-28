# PPE gate - training and test report

Training data: features/construction_ppe.csv  
Rows: 2142, groups (person_id): 982  
Cross-validation: grouped (a person / image is never in both train and test).

## Helmet

Rows: 2090 (1442 Helmet, 648 No helmet)

### Model comparison (grouped cross-validation)

| model | accuracy | macro_F1 | violation_recall | false_stop_rate | folds |
|---|---|---|---|---|---|
| RandomForest (baseline) | 0.815 | 0.752 | 0.502 | 0.044 | 5 |
| SVM (RBF) | 0.840 | 0.805 | 0.671 | 0.085 | 5 |
| XGBoost | 0.859 | 0.834 | 0.764 | 0.098 | 5 |

Best model: **XGBoost**. Confusion matrix: `helmet_confusion_xgboost.png`

### Ablation (XGBoost): what each feature group adds

| features | n_features | accuracy | macro_F1 | violation_recall | false_stop_rate | folds |
|---|---|---|---|---|---|---|
| color only | 50 | 0.835 | 0.807 | 0.738 | 0.121 | 5 |
| color + HOG | 374 | 0.859 | 0.834 | 0.764 | 0.098 | 5 |

## Vest

Rows: 2115 (1650 Vest, 465 No vest)

### Model comparison (grouped cross-validation)

| model | accuracy | macro_F1 | violation_recall | false_stop_rate | folds |
|---|---|---|---|---|---|
| RandomForest (baseline) | 0.947 | 0.921 | 0.852 | 0.026 | 5 |
| SVM (RBF) | 0.930 | 0.897 | 0.824 | 0.040 | 5 |
| XGBoost | 0.949 | 0.927 | 0.903 | 0.038 | 5 |

Best model: **XGBoost**. Confusion matrix: `vest_confusion_xgboost.png`

### Ablation (XGBoost): what each feature group adds

| features | n_features | accuracy | macro_F1 | violation_recall | false_stop_rate | folds |
|---|---|---|---|---|---|---|
| color only | 41 | 0.945 | 0.921 | 0.901 | 0.043 | 5 |
| color + hi-vis | 50 | 0.943 | 0.919 | 0.905 | 0.046 | 5 |
| color + hi-vis + HOG | 590 | 0.949 | 0.927 | 0.903 | 0.038 | 5 |

## Metric meanings

- **violation_recall**: share of people with missing PPE that were caught (most important; a missed violation is the costliest error).
- **false_stop_rate**: share of correctly dressed people wrongly stopped.
- **clip_*** metrics: after majority voting over all frames of a clip, as the gate demo does.
