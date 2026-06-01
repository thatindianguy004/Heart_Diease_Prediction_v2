# Heart Disease Prediction System

A modern, user-friendly heart disease risk prediction app built with **Streamlit** and a reproducible machine learning training pipeline.

## What it does

- Loads and cleans a heart disease dataset from the **UCI processed Cleveland heart disease dataset**
- Trains and compares **8 models**:
  - Logistic Regression
  - Support Vector Machine
  - K-Nearest Neighbors
  - Decision Tree
  - Random Forest
  - Gradient Boosting
  - XGBoost / CatBoost fallback
  - Extra Trees
  - AdaBoost
- Produces evaluation metrics:
  - Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC
  - Confusion matrices
  - ROC / PR / calibration curves
  - Overlay ROC comparison
  - Metric heatmaps and bar charts
- Saves trained pipelines with `joblib`
- Generates a polished HTML report
- Provides local explanations and SHAP-based explanations where available
- Offers threshold control for decision support

> **Medical disclaimer:** This project is for educational and decision-support use only. It is **not** a medical diagnosis tool.

## Project structure

```text
Heart Disease Prediction System/
├─ app.py                 # Streamlit app
├─ backend/               # Training, API, evaluation, explainability code
├─ models/                # Saved joblib artifacts
├─ plots/                 # Saved charts
├─ reports/               # Metrics tables and HTML report
├─ data/                  # Cached dataset
├─ tests/                 # Basic API tests
├─ requirements.txt
└─ README.md
```

## Setup

Use Python 3.10+.

```bash
cd /Users/priyarmacbook/PycharmProjects/Cardiocare
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train models and generate artifacts

```bash
python -c "from backend.training import train_pipeline_models; train_pipeline_models()"
```

This creates:

- `models/best_model_bundle.joblib`
- per-model joblib artifacts in `models/`
- `reports/model_comparison_metrics.csv`
- `reports/training_summary.json`
- `reports/heart_disease_report.html`
- comparison plots in `plots/`

## Run the Streamlit app

```bash
streamlit run app.py
```

## Run the API (optional)

```bash
uvicorn backend.api:app --reload
```

## Run tests

```bash
pytest -q
```

## Notes on reliability

- Uses **stratified splits** and **Stratified K-Fold** cross-validation
- Uses pipelines to avoid leakage
- Handles class imbalance with **class weights** or **SMOTE** depending on the model
- Compares models using validation metrics and selects the best model by cross-validated ROC-AUC with tie-breakers
- Returns calibrated probability outputs and adjustable thresholds

## Downloadable artifacts

After training, you can inspect:

- `reports/model_comparison_metrics.csv`
- `reports/heart_disease_report.html`
- `plots/`
- `models/best_model_bundle.joblib`

## Dataset source

The primary source is the **UCI Machine Learning Repository processed Cleveland heart disease dataset**. A cleaned fallback source is used if needed to make loading more robust.

