# Predictive-Modelling-of-Health-Outcomes-and-Lifestyle-Patterns

> An end-to-end ML pipeline that predicts heart disease, diabetes, stroke, and an overall health-risk score — and then critically investigates *why* the models reach near-perfect scores, exposing feature dominance and data leakage rather than taking the metrics at face value.

## Overview

This project builds a multi-target machine learning pipeline on a smart-healthcare dataset to predict four outcomes from patient and lifestyle data:

- **Heart Disease** (classification)
- **Diabetes** (classification)
- **Stroke** (classification)
- **Health Risk Score** (regression)

But the headline result — ~98% F1 and ~0.999 ROC-AUC — is treated as a *starting point for investigation, not a conclusion*. The core of the project is diagnosing **feature dominance** and **model reliability**: showing that the impressive scores come from a single dominant feature (age) and a deterministically generated target, not from the model learning genuine medical relationships.

## Dataset

- **Source:** [Smart Healthcare and Lifestyle Prediction Dataset](https://www.kaggle.com/datasets/robiulhasanjisan/smart-healthcare-and-lifestyle-prediction-dataset) (Kaggle)
- **Size:** 5,000 records × 16 columns
- **Features:** `age`, `gender`, `bmi`, `exercise_level`, `smoking`, `alcohol`, `blood_pressure`, `cholesterol`, `glucose`, `fatigue`, `chest_pain`, `dizziness`
- **Engineered feature:** `lifestyle_risk = smoking + alcohol − exercise_level`
- **Targets:** `heart_disease`, `diabetes`, `stroke`, `health_risk_score`

## Pipeline

1. **Preprocessing** — label-encode `gender`, engineer a `lifestyle_risk` feature, standardize features with `StandardScaler`, and split 80/20 (`random_state=42`).
2. **Exploratory analysis** — correlation heatmap, exercise vs. health-risk, and smoking vs. heart-disease plots to surface relationships.
3. **Multi-output classification** — a `RandomForestClassifier` (100 trees) wrapped in `MultiOutputClassifier` predicts heart disease, diabetes, and stroke simultaneously.
4. **Regression** — a `RandomForestRegressor` predicts the continuous health-risk score.
5. **Reliability investigation** — feature-importance analysis, an **age-ablation** experiment, and **noise injection** to test whether the results are real or artifacts.

## Key Findings

This is where the project gets interesting. Rather than reporting good scores and stopping, it stress-tests them:

**1. Age dominates everything.**
Feature-importance analysis shows `age` accounts for roughly **80–90%** of the model's decisions (≈0.80 for heart disease, ≈0.89 for diabetes), while every clinical and lifestyle feature contributes only single-digit percentages. The model is leaning on age as a shortcut instead of learning complex medical patterns.

**2. Removing age collapses performance.**
When `age` is dropped, macro **F1 falls from ~0.98 to ~0.10** and recall becomes near-zero — direct proof that the model's apparent skill was almost entirely age-dependent.

**3. The regression target was deterministic (data leakage).**
The regressor initially produced an **RMSE of 0.0** — a red flag. Injecting slight Gaussian noise into the training target raised RMSE to a realistic **~0.21**, confirming the original target was a deterministic function of the inputs rather than something the model had to genuinely learn.

**Takeaway:** the dataset is heavily age-driven and partly synthetic/deterministic, so "perfect" metrics are misleading. The project demonstrates the ML hygiene needed to catch this — exactly the kind of scrutiny that matters before trusting a model in a healthcare setting.

## Results

| Task | Model | Metric | Result |
|---|---|---|---|
| Heart Disease / Diabetes / Stroke | MultiOutput Random Forest | Macro F1 | **~0.98** |
| Heart Disease / Diabetes / Stroke | MultiOutput Random Forest | Macro ROC-AUC | **~0.999** |
| Same, with `age` removed | MultiOutput Random Forest | Macro F1 | **~0.10** |
| Health Risk Score | Random Forest Regressor | RMSE (deterministic) | **0.0** |
| Health Risk Score | Random Forest Regressor | RMSE (after noise) | **~0.21** |

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Matplotlib` · `Seaborn` · `Jupyter`

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/smart-healthcare-lifestyle-prediction.git
cd smart-healthcare-lifestyle-prediction

# 2. Install dependencies
pip install numpy pandas scikit-learn matplotlib seaborn jupyter

# 3. Download the dataset from Kaggle and update the CSV path in the notebook
#    (default path points to /kaggle/input/...)

# 4. Launch the notebook
jupyter notebook smart-healthcare-lifestyle-prediction.ipynb
```

## Repository Structure

```
.
├── smart-healthcare-lifestyle-prediction.ipynb   # main analysis notebook
└── README.md
```

## What I Learned

- How to build a **multi-target** ML pipeline (multi-output classification + regression) in one workflow.
- How to **detect and quantify feature dominance** using feature importances and ablation experiments.
- How to recognize **data leakage / deterministic targets** from suspiciously perfect metrics, and use noise injection to validate.
- Why high accuracy alone is not evidence of a trustworthy model — especially in healthcare.

## Future Work

- Test additional models (Gradient Boosting, Logistic Regression) and compare reliability, not just accuracy.
- Apply SHAP for per-prediction explainability beyond global feature importance.
- Validate the approach on a real, non-synthetic clinical dataset.
