from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from backend.config import (
    ALL_MODEL_NAMES,
    CV_SPLITS,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    VALIDATION_SIZE,
    MODEL_SEARCH_SPACE,
    TARGET_COLUMN,
)
from backend.data import load_heart_dataset
from backend.evaluation import (
    compute_metrics,
    save_calibration_curve,
    save_confusion_matrix_figure,
    save_metric_bars,
    save_metric_table,
    save_overlay_roc_curve,
    save_precision_recall_curve,
    save_roc_curve,
)
from backend.explainability import global_feature_importance, local_explanation
from backend.models import make_pipeline
from backend.report import generate_html_report


@dataclass
class ModelResult:
    model: str
    model_type: str
    imbalance_strategy: str
    cv_roc_auc: float
    cv_roc_auc_std: float
    cv_f1: float
    cv_f1_std: float
    cv_precision: float
    cv_recall: float
    val_accuracy: float
    val_precision: float
    val_recall: float
    val_f1: float
    val_roc_auc: float
    val_pr_auc: float
    val_brier: float
    best_params: dict[str, Any]
    best_threshold: float
    best_threshold_f1: float
    artifact_path: str
    plots_dir: str
    notes: str = ""


def _slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace("/", "_").replace("-", "_")


def _relative_path(path: Path) -> str:
    return path.relative_to(Path.cwd()).as_posix() if path.is_absolute() else path.as_posix()


def _default_model_spec(name: str) -> dict[str, Any]:
    if name not in MODEL_SEARCH_SPACE:
        raise KeyError(f"Unknown model specification: {name}")
    return MODEL_SEARCH_SPACE[name]


def _find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1_scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best_index = int(np.nanargmax(f1_scores))
    return float(thresholds[best_index]), float(f1_scores[best_index])


def _predict_with_threshold(y_prob: np.ndarray, threshold: float) -> np.ndarray:
    return (y_prob >= threshold).astype(int)


def _evaluate_split(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = _predict_with_threshold(y_prob, threshold)
    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics["brier"] = brier_score_loss(y_true, y_prob)
    metrics["threshold"] = threshold
    return metrics


def _save_model_bundle(
    pipeline,
    model_name: str,
    output_dir: Path,
    metadata: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / f"{_slugify(model_name)}.joblib"
    joblib.dump(metadata | {"pipeline": pipeline}, artifact_path)
    return artifact_path


def _cv_summary_from_search(search: RandomizedSearchCV) -> dict[str, float]:
    best_index = search.best_index_
    results = search.cv_results_
    return {
        "cv_roc_auc": float(results["mean_test_roc_auc"][best_index]),
        "cv_roc_auc_std": float(results["std_test_roc_auc"][best_index]),
        "cv_f1": float(results["mean_test_f1"][best_index]),
        "cv_f1_std": float(results["std_test_f1"][best_index]),
        "cv_precision": float(results["mean_test_precision"][best_index]),
        "cv_recall": float(results["mean_test_recall"][best_index]),
    }


def _search_model(name: str, X_train: pd.DataFrame, y_train: pd.Series) -> tuple[RandomizedSearchCV, dict[str, Any]]:
    spec = _default_model_spec(name)
    pipeline = make_pipeline(spec["model_type"], spec["imbalance_strategy"])
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=spec["param_distributions"],
        n_iter=min(spec["iterations"], len(spec["param_distributions"]) * 4),
        scoring={
            "roc_auc": "roc_auc",
            "f1": "f1",
            "precision": "precision",
            "recall": "recall",
        },
        refit="roc_auc",
        cv=cv,
        verbose=0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(X_train, y_train)
    return search, spec


def train_pipeline_models(force_retrain: bool = False) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_heart_dataset()
    X = dataset.drop(columns=[TARGET_COLUMN])
    y = dataset[TARGET_COLUMN]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    adjusted_val_size = VALIDATION_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=adjusted_val_size,
        stratify=y_train_val,
        random_state=RANDOM_STATE,
    )

    results: list[ModelResult] = []
    roc_curves: list[dict[str, Any]] = []
    per_model_artifacts: dict[str, dict[str, Any]] = {}

    for model_name in ALL_MODEL_NAMES:
        search, spec = _search_model(model_name, X_train, y_train)
        best_estimator = search.best_estimator_
        val_prob = best_estimator.predict_proba(X_val)[:, 1]
        val_metrics_default = _evaluate_split(y_val.to_numpy(), val_prob, threshold=0.5)
        best_threshold, best_threshold_f1 = _find_best_threshold(y_val.to_numpy(), val_prob)

        plots_dir = PLOTS_DIR / _slugify(model_name)
        plots_dir.mkdir(parents=True, exist_ok=True)
        conf_path = save_confusion_matrix_figure(y_val.to_numpy(), _predict_with_threshold(val_prob, 0.5), plots_dir / "confusion_matrix.png", f"{model_name} confusion matrix")
        roc_path = save_roc_curve(y_val.to_numpy(), val_prob, plots_dir / "roc_curve.png", f"{model_name} ROC curve")
        pr_path = save_precision_recall_curve(y_val.to_numpy(), val_prob, plots_dir / "pr_curve.png", f"{model_name} Precision-Recall curve")
        cal_path = save_calibration_curve(y_val.to_numpy(), val_prob, plots_dir / "calibration_curve.png", f"{model_name} Calibration curve")

        fpr, tpr, _ = roc_curve(y_val.to_numpy(), val_prob)
        roc_curves.append({"model": model_name, "fpr": fpr, "tpr": tpr, "roc_auc": val_metrics_default["roc_auc"]})

        artifact_path = _save_model_bundle(
            best_estimator,
            model_name,
            MODELS_DIR,
            metadata={
                "model_name": model_name,
                "model_type": spec["model_type"],
                "imbalance_strategy": spec["imbalance_strategy"],
                "best_params": search.best_params_,
                "best_cv_roc_auc": float(search.best_score_),
                "cv_summary": _cv_summary_from_search(search),
                "recommended_threshold": best_threshold,
                "train_rows": int(len(X_train)),
                "validation_rows": int(len(X_val)),
                "test_rows": int(len(X_test)),
                "feature_columns": X.columns.tolist(),
                "background_data": X_train.sample(min(len(X_train), 80), random_state=RANDOM_STATE).copy(),
                "validation_data": X_val.copy(),
                "validation_target": y_val.copy(),
                "plots": {
                    "confusion_matrix": str(conf_path),
                    "roc_curve": str(roc_path),
                    "pr_curve": str(pr_path),
                    "calibration_curve": str(cal_path),
                },
            },
        )

        result = ModelResult(
            model=model_name,
            model_type=spec["model_type"],
            imbalance_strategy=spec["imbalance_strategy"],
            cv_roc_auc=float(search.best_score_),
            cv_roc_auc_std=_cv_summary_from_search(search)["cv_roc_auc_std"],
            cv_f1=_cv_summary_from_search(search)["cv_f1"],
            cv_f1_std=_cv_summary_from_search(search)["cv_f1_std"],
            cv_precision=_cv_summary_from_search(search)["cv_precision"],
            cv_recall=_cv_summary_from_search(search)["cv_recall"],
            val_accuracy=float(val_metrics_default["accuracy"]),
            val_precision=float(val_metrics_default["precision"]),
            val_recall=float(val_metrics_default["recall"]),
            val_f1=float(val_metrics_default["f1"]),
            val_roc_auc=float(val_metrics_default["roc_auc"]),
            val_pr_auc=float(val_metrics_default["pr_auc"]),
            val_brier=float(val_metrics_default["brier"]),
            best_params=search.best_params_,
            best_threshold=0.5,
            best_threshold_f1=best_threshold_f1,
            artifact_path=str(artifact_path),
            plots_dir=str(plots_dir),
        )
        results.append(result)

        per_model_artifacts[model_name] = {
            "artifact_path": artifact_path,
            "search": search,
            "best_estimator": best_estimator,
            "val_prob": val_prob,
            "validation_metrics": val_metrics_default,
            "best_threshold": best_threshold,
            "plots": {
                "confusion_matrix": str(conf_path),
                "roc_curve": str(roc_path),
                "pr_curve": str(pr_path),
                "calibration_curve": str(cal_path),
            },
            "train_rows": len(X_train),
            "validation_rows": len(X_val),
        }

    results_df = pd.DataFrame([asdict(item) for item in results])
    results_df = results_df.sort_values(
        by=["cv_roc_auc", "val_f1", "val_brier"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    plot_results_df = results_df.rename(
        columns={
            "val_accuracy": "accuracy",
            "val_precision": "precision",
            "val_recall": "recall",
            "val_f1": "f1",
            "val_roc_auc": "roc_auc",
            "val_pr_auc": "pr_auc",
        }
    )

    selected_model_name = results_df.iloc[0]["model"]
    selected_entry = per_model_artifacts[selected_model_name]
    selected_pipeline = clone(selected_entry["best_estimator"])
    selected_pipeline.fit(pd.concat([X_train, X_val], axis=0), pd.concat([y_train, y_val], axis=0))
    test_prob = selected_pipeline.predict_proba(X_test)[:, 1]
    selected_threshold = float(selected_entry["best_threshold"])
    test_metrics = _evaluate_split(y_test.to_numpy(), test_prob, threshold=selected_threshold)
    test_preds = _predict_with_threshold(test_prob, selected_threshold)

    selected_plots_dir = PLOTS_DIR / f"{_slugify(selected_model_name)}_final"
    selected_plots_dir.mkdir(parents=True, exist_ok=True)
    selected_conf = save_confusion_matrix_figure(y_test.to_numpy(), test_preds, selected_plots_dir / "confusion_matrix.png", f"{selected_model_name} final confusion matrix")
    selected_roc = save_roc_curve(y_test.to_numpy(), test_prob, selected_plots_dir / "roc_curve.png", f"{selected_model_name} final ROC curve")
    selected_pr = save_precision_recall_curve(y_test.to_numpy(), test_prob, selected_plots_dir / "pr_curve.png", f"{selected_model_name} final Precision-Recall curve")
    selected_cal = save_calibration_curve(y_test.to_numpy(), test_prob, selected_plots_dir / "calibration_curve.png", f"{selected_model_name} final Calibration curve")
    importance_sample = X_train_val.sample(min(120, len(X_train_val)), random_state=RANDOM_STATE)
    importance_target = y_train_val.loc[importance_sample.index]
    selected_global_importance = global_feature_importance(selected_pipeline, importance_sample, importance_target)

    try:
        explanation = local_explanation(
            selected_pipeline,
            X_test.iloc[[0]],
            background_df=X_train.sample(min(100, len(X_train)), random_state=RANDOM_STATE),
            top_n=5,
        )
    except Exception:  # noqa: BLE001
        explanation = None

    best_bundle = {
        "model_name": selected_model_name,
        "best_cv_roc_auc": float(results_df.iloc[0]["cv_roc_auc"]),
        "recommended_threshold": selected_threshold,
        "model_path": str(MODELS_DIR / "best_model_bundle.joblib"),
        "metrics_path": str(REPORTS_DIR / "selected_model_test_metrics.csv"),
        "report_path": str(REPORTS_DIR / "heart_disease_report.html"),
        "plots": {
            "confusion_matrix": str(selected_conf),
            "roc_curve": str(selected_roc),
            "pr_curve": str(selected_pr),
            "calibration_curve": str(selected_cal),
            "global_importance": str(selected_plots_dir / "global_importance.csv"),
            "local_explanation": str(selected_plots_dir / "local_explanation.csv"),
        },
        "global_importance": selected_global_importance,
        "local_explanation": None if explanation is None else explanation.local,
        "selected_pipeline": selected_pipeline,
        "background_data": X_train.sample(min(100, len(X_train)), random_state=RANDOM_STATE).copy(),
        "validation_metrics": per_model_artifacts[selected_model_name]["validation_metrics"],
        "final_test_metrics": test_metrics,
    }

    # Persist final selected bundle separately for the app/API.
    final_artifact_path = Path(best_bundle["model_path"])
    joblib.dump(
        {
            "model_name": selected_model_name,
            "pipeline": selected_pipeline,
            "recommended_threshold": selected_threshold,
            "feature_columns": X.columns.tolist(),
            "background_data": best_bundle["background_data"],
            "best_cv_roc_auc": best_bundle["best_cv_roc_auc"],
            "plots": {
                "confusion_matrix": _relative_path(selected_conf),
                "roc_curve": _relative_path(selected_roc),
                "pr_curve": _relative_path(selected_pr),
                "calibration_curve": _relative_path(selected_cal),
                "global_importance": _relative_path(selected_plots_dir / "global_importance.csv"),
                "local_explanation": _relative_path(selected_plots_dir / "local_explanation.csv"),
            },
            "validation_metrics": best_bundle["validation_metrics"],
            "final_test_metrics": test_metrics,
        },
        final_artifact_path,
    )

    if best_bundle["global_importance"] is not None:
        best_bundle["global_importance"].to_csv(Path(best_bundle["plots"]["global_importance"]), index=False)
    if best_bundle["local_explanation"] is not None:
        best_bundle["local_explanation"].to_csv(Path(best_bundle["plots"]["local_explanation"]), index=False)

    plot_paths = save_metric_bars(plot_results_df, PLOTS_DIR)
    plot_paths["overlay_roc"] = PLOTS_DIR / "overlay_roc_curves.png"
    save_overlay_roc_curve(roc_curves, plot_paths["overlay_roc"])
    save_metric_table(results_df, REPORTS_DIR / "model_comparison_metrics.csv")

    summary = {
        "dataset_rows": int(len(dataset)),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "results": results_df,
        "selected_model": selected_model_name,
        "best_bundle": best_bundle,
        "plots": plot_paths,
        "roc_curves": roc_curves,
        "final_test_metrics": pd.DataFrame([test_metrics]).assign(model=selected_model_name).to_dict(orient="records")[0],
        "comparison_path": str(REPORTS_DIR / "model_comparison_metrics.csv"),
        "final_bundle_path": str(final_artifact_path),
        "feature_columns": X.columns.tolist(),
    }

    report_path = generate_html_report(summary)
    summary["best_bundle"]["report_path"] = str(report_path)
    pd.DataFrame([test_metrics]).assign(model=selected_model_name).to_csv(REPORTS_DIR / "selected_model_test_metrics.csv", index=False)
    with open(REPORTS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_rows": summary["dataset_rows"],
                "train_rows": summary["train_rows"],
                "validation_rows": summary["validation_rows"],
                "test_rows": summary["test_rows"],
                "selected_model": selected_model_name,
                "best_cv_roc_auc": summary["best_bundle"]["best_cv_roc_auc"],
                "recommended_threshold": summary["best_bundle"]["recommended_threshold"],
                "final_test_metrics": test_metrics,
                "comparison_path": _relative_path(Path(summary["comparison_path"])),
                "final_bundle_path": _relative_path(Path(summary["final_bundle_path"])),
                "report_path": _relative_path(report_path),
            },
            f,
            indent=2,
        )

    return summary


def load_final_bundle(bundle_path: str | Path | None = None) -> dict[str, Any]:
    bundle_path = Path(bundle_path or (MODELS_DIR / "best_model_bundle.joblib"))
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}")
    return joblib.load(bundle_path)

