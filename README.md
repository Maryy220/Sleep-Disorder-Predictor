# Sleep Disorder Risk Predictor

Binary classification of sleep disorder risk from lifestyle and health data, comparing **Logistic Regression** and **Random Forest** side by side in an interactive **Streamlit** app.

> ⚠️ Built on a **synthetic** dataset for a university machine learning project. It is **not** a medical tool and must not be used for diagnosis or health decisions.

## Overview

| | |
|---|---|
| **Task** | Predict whether a person is flagged with a sleep disorder (binary) |
| **Data** | 10,000 rows, 20 columns, synthetic lifestyle and health data (about 25% positive class) |
| **Models** | Logistic Regression (interpretable baseline) and Random Forest (non-linear ensemble) |
| **Split** | Stratified 80/20 (8,000 train / 2,000 test), `random_state=42` |
| **Tuning** | `GridSearchCV`, 5-fold stratified CV, scored on ROC-AUC |
| **App** | Streamlit: live predictions from both models, plus a notebook-results tab |

## Method

1. **Cleaning:** dropped `person_id`, `daytime_fatigue_score` (the other outcome column, which would leak the target) and `alcohol_drinks_week`. Missing numeric values filled with the median, categorical with the mode.
2. **Feature engineering:** `bedtime_hour` converted to `bedtime_sin` and `bedtime_cos`, so 23:00 and 01:00 are close together on the 24-hour cycle.
3. **Preprocessing pipeline** (`ColumnTransformer`): `StandardScaler` on 13 numeric features, `OneHotEncoder` on `gender` and `occupation`, passthrough for `shift_work` and `smoker`. 17 input features become 29. It is fitted on the training set only and wrapped inside each model's `Pipeline`.
4. **Class imbalance:** `class_weight="balanced"` in both models (no SMOTE, to avoid synthetic rows on top of synthetic data).
5. **Models:** both models share the same split, preprocessing, class weighting and CV protocol, so differences come from the algorithm.

## Results

| Model | Best parameters | 5-fold CV ROC-AUC |
|---|---|---|
| Logistic Regression | `C=0.1`, `penalty=l1` | 0.806 |
| Random Forest | `n_estimators=300`, `max_depth=10`, `min_samples_split=10`, `min_samples_leaf=4` | 0.791 |

**Logistic Regression on the test set (threshold 0.5):** accuracy 0.733, precision 0.479, recall 0.770, F1 0.591, ROC-AUC 0.825, PR-AUC 0.651.

Confusion matrix (Logistic Regression, 2,000 test rows): TN 1081, FP 419, FN 115, TP 385. With balanced class weights the model favours recall over precision, which suits a screening setting where missing a case costs more than a false alarm.

The app's **Notebook results** tab recomputes the test metrics, ROC curves and feature importances for both models.

## The app

- 16 inputs (sliders and dropdowns) pre-filled with training-data means, plus a "high-risk profile" preset
- Side-by-side cards with each model's risk percentage and predicted class
- A bar chart comparing the two probabilities and a note when the models disagree
- A notebook-results tab: dataset summary, tuning results, test metrics, ROC curves, feature importances and saved plots
- Pastel theme with a WebGL "light bloom" header animation and Montagu Slab typography

## Project structure

```
.
├── ML_Project.ipynb          # data cleaning, training, tuning, evaluation
├── sleep_demo/
│   ├── app.py                # Streamlit app
│   ├── bloom.html            # header animation
│   ├── requirements.txt
│   ├── .streamlit/config.toml
│   ├── lr_model.pkl          # saved Logistic Regression pipeline
│   └── rf_model.pkl          # saved Random Forest pipeline
└── sleep_health_lifestyle.csv
```

Place `lr_model.pkl` and `rf_model.pkl` in `sleep_demo/` or `sleep_demo/artifacts/`. To show the live test metrics and plots, keep `sleep_health_lifestyle.csv` and the notebook's saved images (`conf_matrix.png`, `roc_curve.png`, `pr_curve.png`, ...) in the same folder or the repo root.

## Run it

```bash
git clone <your-repo-url>
cd <repo>/sleep_demo
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Use the same scikit-learn version that trained the models (`pip show scikit-learn` where you ran the notebook), or retrain by running the notebook and saving new `.pkl` files.

## Limitations

- **Synthetic data:** patterns reflect the data generator, not real patients.
- **Self-reported features:** stress and sleep quality are subjective.
- **Snapshot only:** the model has no time dimension, so it cannot capture how risk changes over time.

## Tech stack

Python, pandas, NumPy, scikit-learn, joblib, matplotlib, Streamlit.
