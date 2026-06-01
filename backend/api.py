from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from backend.config import MODELS_DIR
from backend.data import prepare_input_row
from backend.explainability import local_explanation
from backend.training import load_final_bundle, train_pipeline_models


class PredictionRequest(BaseModel):
    age: float = Field(..., ge=18, le=100)
    sex: int = Field(..., ge=0, le=1)
    cp: int = Field(..., ge=0, le=4)
    trestbps: float = Field(..., ge=60, le=250)
    chol: float = Field(..., ge=50, le=700)
    fbs: int = Field(..., ge=0, le=1)
    restecg: int = Field(..., ge=0, le=2)
    thalach: float = Field(..., ge=60, le=250)
    exang: int = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0, le=10)
    slope: int = Field(..., ge=0, le=3)
    ca: int = Field(..., ge=0, le=4)
    thal: int = Field(..., ge=0, le=7)
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    low_risk_cutoff: float = Field(0.33, ge=0.0, le=1.0)
    high_risk_cutoff: float = Field(0.66, ge=0.0, le=1.0)


class FactorResponse(BaseModel):
    feature: str
    contribution: float


class PredictionResponse(BaseModel):
    probability: float
    label: Literal["Low", "Medium", "High"]
    predicted_class: int
    threshold: float
    risk_band_low: float
    risk_band_high: float
    confidence: float
    selected_model: str
    top_factors: list[FactorResponse] = []
    disclaimer: str


DISCLAIMER = (
    "Decision-support only: this prediction is not a medical diagnosis and must be reviewed by a clinician."
)


@lru_cache(maxsize=1)
def _resolve_bundle_path(bundle_path: str | None = None) -> Path:
    if bundle_path:
        return Path(bundle_path)
    env_path = os.getenv("CARDIOCARE_BUNDLE_PATH")
    if env_path:
        return Path(env_path)
    return MODELS_DIR / "best_model_bundle.joblib"


@lru_cache(maxsize=1)
def _load_bundle(bundle_path: str | None = None) -> dict[str, Any]:
    path = _resolve_bundle_path(bundle_path)
    if not path.exists():
        train_pipeline_models()
    return load_final_bundle(path)


def create_app(bundle_path: str | None = None) -> FastAPI:
    app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")
    app.state.bundle_path = bundle_path

    def get_bundle() -> dict[str, Any]:
        return _load_bundle(bundle_path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        bundle = get_bundle()
        return {
            "status": "ok",
            "model": bundle["model_name"],
            "recommended_threshold": bundle["recommended_threshold"],
        }

    @app.get("/models")
    def models() -> dict[str, Any]:
        bundle = get_bundle()
        return {
            "selected_model": bundle["model_name"],
            "recommended_threshold": bundle["recommended_threshold"],
            "feature_columns": bundle.get("feature_columns", []),
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest) -> PredictionResponse:
        bundle = get_bundle()
        pipeline = bundle["pipeline"]
        row = prepare_input_row(payload.model_dump())
        probability = float(pipeline.predict_proba(row)[0, 1])
        predicted_class = int(probability >= payload.threshold)
        if probability < payload.low_risk_cutoff:
            label = "Low"
        elif probability < payload.high_risk_cutoff:
            label = "Medium"
        else:
            label = "High"

        explanation_df = None
        try:
            explanation = local_explanation(
                pipeline,
                row,
                background_df=bundle.get("background_data"),
                top_n=5,
            )
            explanation_df = explanation.local
        except Exception:
            explanation_df = None

        top_factors: list[FactorResponse] = []
        if explanation_df is not None:
            top_factors = [
                FactorResponse(feature=str(row.display_feature), contribution=float(row.contribution))
                for row in explanation_df.itertuples(index=False)
            ]

        confidence = abs(probability - 0.5) * 2.0
        return PredictionResponse(
            probability=probability,
            label=label,
            predicted_class=predicted_class,
            threshold=payload.threshold,
            risk_band_low=payload.low_risk_cutoff,
            risk_band_high=payload.high_risk_cutoff,
            confidence=confidence,
            selected_model=bundle["model_name"],
            top_factors=top_factors,
            disclaimer=DISCLAIMER,
        )

    return app


app = create_app()

