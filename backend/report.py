from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import REPORTS_DIR


DISCLAIMER = (
    "This tool is for educational and decision-support purposes only. "
    "It does not provide a medical diagnosis and should not replace professional clinical judgment."
)


def _encode_image(path: Path) -> str:
    path = Path(path)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _image_html(path: Path, alt: str, width: int = 900) -> str:
    path = Path(path)
    encoded = _encode_image(path)
    if not encoded:
        return f"<p><em>Missing image: {path.name}</em></p>"
    return f'<img src="data:image/png;base64,{encoded}" alt="{alt}" style="max-width:{width}px;width:100%;border:1px solid #ddd;border-radius:12px;" />'


def generate_html_report(summary: dict[str, Any], out_path: Path | None = None) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = out_path or REPORTS_DIR / "heart_disease_report.html"

    results: pd.DataFrame = summary["results"]
    selected = summary["selected_model"]
    best_bundle = summary["best_bundle"]
    plots = summary["plots"]
    final_metrics = summary["final_test_metrics"]

    metrics_html = results.round(4).to_html(index=False, classes="table table-striped", border=0)
    final_html = pd.DataFrame([final_metrics]).round(4).to_html(index=False, classes="table table-striped", border=0)

    html = f"""
    <html>
    <head>
      <meta charset='utf-8'>
      <title>Heart Disease Prediction System Report</title>
      <style>
        body {{ font-family: Arial, sans-serif; margin: 24px; background: #f7f9fc; color: #1f2937; }}
        .card {{ background: white; padding: 20px; border-radius: 16px; margin-bottom: 20px; box-shadow: 0 8px 24px rgba(0,0,0,0.06); }}
        h1, h2, h3 {{ color: #0f172a; }}
        .badge {{ display: inline-block; padding: 6px 12px; border-radius: 999px; background: #dbeafe; color: #1d4ed8; font-weight: 700; }}
        .small {{ color: #6b7280; font-size: 0.95rem; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ padding: 8px 10px; border-bottom: 1px solid #e5e7eb; text-align: left; }}
        th {{ background: #eef2ff; }}
        .figure {{ margin-bottom: 16px; }}
        code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 6px; }}
      </style>
    </head>
    <body>
      <div class='card'>
        <h1>Heart Disease Prediction System</h1>
        <p class='small'>{DISCLAIMER}</p>
        <p><span class='badge'>Selected Model: {selected}</span></p>
        <p>Best validation ROC-AUC: <strong>{best_bundle['best_cv_roc_auc']:.3f}</strong> | Suggested threshold: <strong>{best_bundle['recommended_threshold']:.2f}</strong></p>
      </div>

      <div class='card'>
        <h2>Model Comparison</h2>
        {metrics_html}
      </div>

      <div class='card'>
        <h2>Final Holdout Test Results for Selected Model</h2>
        {final_html}
      </div>

      <div class='card'>
        <h2>Comparison Visuals</h2>
        <div class='figure'>{_image_html(plots['accuracy_f1'], 'Accuracy vs F1')}</div>
        <div class='figure'>{_image_html(plots['roc_pr'], 'ROC-AUC vs PR-AUC')}</div>
        <div class='figure'>{_image_html(plots['heatmap'], 'Metric heatmap')}</div>
        <div class='figure'>{_image_html(plots['overlay_roc'], 'Overlay ROC curves')}</div>
      </div>

      <div class='card'>
        <h2>Selected Model Diagnostics</h2>
        <div class='grid'>
          <div>{_image_html(best_bundle['plots']['confusion_matrix'], 'Confusion matrix')}</div>
          <div>{_image_html(best_bundle['plots']['roc_curve'], 'ROC curve')}</div>
          <div>{_image_html(best_bundle['plots']['pr_curve'], 'Precision recall curve')}</div>
          <div>{_image_html(best_bundle['plots']['calibration_curve'], 'Calibration curve')}</div>
        </div>
      </div>

      <div class='card'>
        <h2>Feature Explanation</h2>
        <p>Top features for the selected model are saved in the project artifacts and shown in the app. If SHAP is available, the local explanation is based on SHAP values; otherwise, model-derived importance is used.</p>
      </div>

      <div class='card'>
        <h2>Artifacts</h2>
        <ul>
          <li><code>{best_bundle['model_path']}</code></li>
          <li><code>{best_bundle['metrics_path']}</code></li>
          <li><code>{best_bundle['report_path']}</code></li>
        </ul>
      </div>
    </body>
    </html>
    """

    out_path.write_text(html, encoding="utf-8")
    return out_path

