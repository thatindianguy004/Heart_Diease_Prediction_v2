from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "classification_report": classification_report(y_true, y_pred, zero_division=0, output_dict=True),
    }
    return metrics


def confusion_matrix_data(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = confusion_matrix(y_true, y_pred)
    normalized = confusion_matrix(y_true, y_pred, normalize="true")
    return raw, normalized


def _figure_to_path(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out_path


def save_confusion_matrix_figure(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path, title: str) -> Path:
    raw, normalized = confusion_matrix_data(y_true, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.heatmap(raw, annot=True, fmt="d", cmap="Blues", ax=axes[0])
    axes[0].set_title(f"{title} - Raw")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    sns.heatmap(normalized, annot=True, fmt=".2f", cmap="Greens", ax=axes[1], vmin=0, vmax=1)
    axes[1].set_title(f"{title} - Normalized")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    return _figure_to_path(fig, out_path)


def save_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, out_path: Path, title: str) -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_value = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC AUC = {auc_value:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    return _figure_to_path(fig, out_path)


def save_precision_recall_curve(y_true: np.ndarray, y_proba: np.ndarray, out_path: Path, title: str) -> Path:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    auc_value = average_precision_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"PR AUC = {auc_value:.3f}")
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    return _figure_to_path(fig, out_path)


def save_calibration_curve(y_true: np.ndarray, y_proba: np.ndarray, out_path: Path, title: str) -> Path:
    fraction_of_positives, mean_predicted_value = calibration_curve(y_true, y_proba, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(mean_predicted_value, fraction_of_positives, marker="o", label="Calibration curve")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set_title(title)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.legend(loc="upper left")
    return _figure_to_path(fig, out_path)


def save_metric_bars(results: pd.DataFrame, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_paths: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(results))
    width = 0.35
    ax.bar(x - width / 2, results["accuracy"], width, label="Accuracy")
    ax.bar(x + width / 2, results["f1"], width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(results["model"], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy vs F1 across models")
    ax.legend()
    fig_paths["accuracy_f1"] = _figure_to_path(fig, out_dir / "accuracy_vs_f1.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width / 2, results["roc_auc"], width, label="ROC-AUC")
    ax.bar(x + width / 2, results["pr_auc"], width, label="PR-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels(results["model"], rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("ROC-AUC vs PR-AUC across models")
    ax.legend()
    fig_paths["roc_pr"] = _figure_to_path(fig, out_dir / "roc_auc_vs_pr_auc.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    heatmap_data = results.set_index("model")[METRIC_COLUMNS]
    sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax, vmin=0, vmax=1)
    ax.set_title("Metric heatmap across models")
    fig_paths["heatmap"] = _figure_to_path(fig, out_dir / "metric_heatmap.png")

    return fig_paths


def save_overlay_roc_curve(curves: list[dict[str, Any]], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    for item in curves:
        ax.plot(item["fpr"], item["tpr"], label=f"{item['model']} (AUC={item['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("Overlay ROC curves")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8, loc="lower right")
    return _figure_to_path(fig, out_path)


def save_metric_table(results: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(out_path, index=False)
    return out_path

