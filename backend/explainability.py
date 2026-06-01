from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from backend.config import DISPLAY_NAMES

try:  # pragma: no cover - optional dependency
    import shap
except Exception:  # noqa: BLE001
    shap = None


@dataclass
class ExplanationResult:
    local: pd.DataFrame
    global_importance: pd.DataFrame
    shap_available: bool


def _pretty_feature_name(feature_name: str) -> str:
    base = feature_name.split("_", 1)[0]
    return DISPLAY_NAMES.get(base, base.replace("_", " ").title())


def get_transformed_feature_names(pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def _tree_like_model(model: Any) -> bool:
    return hasattr(model, "feature_importances_") or model.__class__.__name__.lower().startswith("xgb")


def global_feature_importance(pipeline, X_sample: pd.DataFrame, y_sample: pd.Series | np.ndarray | None = None) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = list(preprocessor.get_feature_names_out())
    transformed = preprocessor.transform(X_sample)

    if hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_)
        importance = np.abs(coefs).mean(axis=0)
        df = pd.DataFrame({"feature": feature_names, "importance": importance})
    elif hasattr(model, "feature_importances_"):
        df = pd.DataFrame({"feature": feature_names, "importance": np.asarray(model.feature_importances_)})
    else:
        if y_sample is None:
            raise ValueError("y_sample is required for permutation importance when model importances are unavailable")
        perm = permutation_importance(model, transformed, y_sample, n_repeats=10, random_state=42, scoring="roc_auc")
        df = pd.DataFrame({"feature": feature_names, "importance": np.abs(perm.importances_mean)})

    df["display_feature"] = df["feature"].map(_pretty_feature_name)
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def _shap_values_for_binary(explainer, transformed_row):
    shap_values = explainer.shap_values(transformed_row)
    if isinstance(shap_values, list):
        return np.asarray(shap_values[-1])[0]
    shap_array = np.asarray(shap_values)
    return shap_array[0] if shap_array.ndim == 2 else shap_array


def local_explanation(
    pipeline,
    input_df: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
    top_n: int = 5,
) -> ExplanationResult:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = list(preprocessor.get_feature_names_out())
    transformed_row = preprocessor.transform(input_df)

    shap_available = shap is not None and (hasattr(model, "feature_importances_") or hasattr(model, "coef_"))

    if shap_available and background_df is not None:
        transformed_background = preprocessor.transform(background_df)
        try:
            if hasattr(model, "feature_importances_"):
                explainer = shap.TreeExplainer(model, data=transformed_background)
            else:
                explainer = shap.Explainer(model, transformed_background)
            local_values = _shap_values_for_binary(explainer, transformed_row)
            local_df = pd.DataFrame(
                {
                    "feature": feature_names,
                    "display_feature": [_pretty_feature_name(name) for name in feature_names],
                    "contribution": local_values,
                    "abs_contribution": np.abs(local_values),
                }
            ).sort_values("abs_contribution", ascending=False)
            return ExplanationResult(
                local=local_df.head(top_n).reset_index(drop=True),
                global_importance=global_feature_importance(pipeline, background_df),
                shap_available=True,
            )
        except Exception:  # noqa: BLE001
            shap_available = False

    # Fallback explanation based on model coefficients or feature importance.
    if hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_)
        values = np.asarray(transformed_row).ravel()
        contributions = values * coefs.mean(axis=0)
    elif hasattr(model, "feature_importances_"):
        contributions = np.asarray(model.feature_importances_) * np.asarray(transformed_row).ravel()
    else:
        contributions = np.asarray(transformed_row).ravel()

    local_df = pd.DataFrame(
        {
            "feature": feature_names,
            "display_feature": [_pretty_feature_name(name) for name in feature_names],
            "contribution": contributions,
            "abs_contribution": np.abs(contributions),
        }
    ).sort_values("abs_contribution", ascending=False)

    return ExplanationResult(
        local=local_df.head(top_n).reset_index(drop=True),
        global_importance=global_feature_importance(pipeline, background_df if background_df is not None else input_df),
        shap_available=shap_available,
    )

