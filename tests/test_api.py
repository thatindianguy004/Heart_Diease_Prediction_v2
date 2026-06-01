from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification

from backend.api import create_app
from backend.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from backend.models import make_pipeline


FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _build_dummy_bundle(tmp_path: Path) -> Path:
    X_numeric, y = make_classification(
        n_samples=120,
        n_features=len(NUMERIC_FEATURES),
        n_informative=4,
        n_redundant=0,
        random_state=42,
    )
    df = pd.DataFrame(X_numeric, columns=NUMERIC_FEATURES)
    # Make the values clinically plausible and integer-like for categorical columns.
    rng = np.random.default_rng(42)
    df["sex"] = rng.integers(0, 2, size=len(df))
    df["cp"] = rng.integers(0, 4, size=len(df))
    df["fbs"] = rng.integers(0, 2, size=len(df))
    df["restecg"] = rng.integers(0, 3, size=len(df))
    df["exang"] = rng.integers(0, 2, size=len(df))
    df["slope"] = rng.integers(0, 3, size=len(df))
    df["ca"] = rng.integers(0, 4, size=len(df))
    df["thal"] = rng.integers(0, 4, size=len(df))
    df = df[FEATURE_COLUMNS]
    df["age"] = np.clip(50 + df["age"] * 8, 18, 90)
    df["trestbps"] = np.clip(130 + df["trestbps"] * 10, 90, 220)
    df["chol"] = np.clip(240 + df["chol"] * 20, 100, 650)
    df["thalach"] = np.clip(150 + df["thalach"] * 10, 60, 220)
    df["oldpeak"] = np.clip(np.abs(df["oldpeak"]), 0, 6.5)

    pipeline = make_pipeline("logistic_regression", "class_weight")
    pipeline.fit(df, y)

    bundle = {
        "model_name": "Logistic Regression",
        "pipeline": pipeline,
        "recommended_threshold": 0.5,
        "feature_columns": FEATURE_COLUMNS,
        "background_data": df.head(20).copy(),
        "best_cv_roc_auc": 0.9,
        "plots": {
            "confusion_matrix": str(tmp_path / "confusion.png"),
            "roc_curve": str(tmp_path / "roc.png"),
            "pr_curve": str(tmp_path / "pr.png"),
            "calibration_curve": str(tmp_path / "calibration.png"),
        },
        "validation_metrics": {"accuracy": 0.8},
        "final_test_metrics": {"accuracy": 0.8},
    }
    bundle_path = tmp_path / "bundle.joblib"
    joblib.dump(bundle, bundle_path)
    return bundle_path


def test_health_endpoint(tmp_path):
    bundle_path = _build_dummy_bundle(tmp_path)
    app = create_app(str(bundle_path))
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model"] == "Logistic Regression"


def test_predict_endpoint(tmp_path):
    bundle_path = _build_dummy_bundle(tmp_path)
    app = create_app(str(bundle_path))
    client = TestClient(app)

    response = client.post(
        "/predict",
        json={
            "age": 54,
            "sex": 1,
            "cp": 2,
            "trestbps": 130,
            "chol": 240,
            "fbs": 0,
            "restecg": 1,
            "thalach": 150,
            "exang": 0,
            "oldpeak": 1.0,
            "slope": 1,
            "ca": 0,
            "thal": 2,
            "threshold": 0.5,
            "low_risk_cutoff": 0.33,
            "high_risk_cutoff": 0.66,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert 0.0 <= payload["probability"] <= 1.0
    assert payload["label"] in {"Low", "Medium", "High"}
    assert payload["selected_model"] == "Logistic Regression"
    assert isinstance(payload["top_factors"], list)

