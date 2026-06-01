from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from backend.config import MODELS_DIR, PLOTS_DIR, REPORTS_DIR, DISPLAY_NAMES
from backend.data import infer_categorical_options, load_heart_dataset, prepare_input_row
from backend.explainability import local_explanation
from backend.training import train_pipeline_models

st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DISCLAIMER = (
    "Decision-support only. This app is not a medical diagnosis tool and should not be used as a substitute "
    "for clinical evaluation or emergency care."
)


def _slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace("/", "_").replace("-", "_")


@st.cache_data(show_spinner=False)
def load_results() -> pd.DataFrame:
    path = REPORTS_DIR / "model_comparison_metrics.csv"
    if not path.exists():
        raise FileNotFoundError("Training has not been run yet.")
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_bundle() -> dict[str, Any]:
    path = MODELS_DIR / "best_model_bundle.joblib"
    if not path.exists():
        raise FileNotFoundError("Best model bundle not found.")
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_training_summary() -> dict[str, Any]:
    path = REPORTS_DIR / "training_summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_dataset_metadata() -> dict[str, list[int]]:
    df = load_heart_dataset()
    return infer_categorical_options(df)


@st.cache_data(show_spinner=False)
def get_example_dataset_head() -> pd.DataFrame:
    return load_heart_dataset().head(10)


def maybe_train() -> None:
    summary_path = REPORTS_DIR / "training_summary.json"
    bundle_path = MODELS_DIR / "best_model_bundle.joblib"
    metrics_path = REPORTS_DIR / "model_comparison_metrics.csv"
    if summary_path.exists() and bundle_path.exists() and metrics_path.exists():
        return
    with st.spinner("Training models and generating evaluation artifacts..."):
        train_pipeline_models()
        st.cache_data.clear()
        st.cache_resource.clear()


def risk_label(probability: float, low_cutoff: float, high_cutoff: float) -> str:
    if probability < low_cutoff:
        return "Low"
    if probability < high_cutoff:
        return "Medium"
    return "High"


def widget_for_feature(feature: str, options: list[int]) -> Any:
    feature_key = feature.lower()
    if feature_key == "age":
        return st.slider("Age", 18, 100, 54)
    if feature_key == "trestbps":
        return st.slider("Resting blood pressure", 80, 220, 130)
    if feature_key == "chol":
        return st.slider("Serum cholesterol", 100, 650, 240)
    if feature_key == "thalach":
        return st.slider("Maximum heart rate achieved", 60, 220, 150)
    if feature_key == "oldpeak":
        return st.slider("ST depression (oldpeak)", 0.0, 6.5, 1.0, 0.1)
    labels = {
        "sex": {0: "Female", 1: "Male"},
        "fbs": {0: "No", 1: "Yes"},
        "exang": {0: "No", 1: "Yes"},
        "cp": {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"},
        "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "Left ventricular hypertrophy"},
        "slope": {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
        "ca": {0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels", 4: "4 vessels"},
        "thal": {0: "Normal", 1: "Fixed defect", 2: "Reversible defect", 3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
    }
    formatted = labels.get(feature_key, {})
    sorted_options = sorted(int(x) for x in options)
    if len(sorted_options) == 0:
        sorted_options = [0]
    selected = st.selectbox(
        DISPLAY_NAMES.get(feature_key, feature_key.title()),
        sorted_options,
        format_func=lambda x: formatted.get(int(x), str(int(x))),
    )
    return int(selected)


st.title("❤️ Heart Disease Prediction System")
st.caption("Modern, validated, and explainable decision-support for heart disease risk assessment.")
st.info(DISCLAIMER)

maybe_train()

bundle = load_bundle()
results = load_results()
summary = load_training_summary()
options = load_dataset_metadata()

page = st.sidebar.radio("Navigate", ["Prediction", "Model Comparison", "Evaluation Report", "About"], index=0)

st.sidebar.subheader("Risk controls")
threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95, float(bundle.get("recommended_threshold", 0.5)), 0.01)
low_cutoff = st.sidebar.slider("Low/Medium risk cutoff", 0.05, 0.80, 0.33, 0.01)
high_cutoff = st.sidebar.slider("Medium/High risk cutoff", low_cutoff + 0.05, 0.95, 0.66, 0.01)

if page == "Prediction":
    col1, col2 = st.columns([1.1, 1])
    with col1:
        st.subheader("Patient input")
        with st.form("prediction_form"):
            input_values = {}
            for feature in ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]:
                input_values[feature] = widget_for_feature(feature, options.get(feature, []))
            submitted = st.form_submit_button("Predict Risk")

        if submitted:
            payload = prepare_input_row(input_values)
            probability = float(bundle["pipeline"].predict_proba(payload)[0, 1])
            predicted_class = int(probability >= threshold)
            label = risk_label(probability, low_cutoff, high_cutoff)
            confidence = abs(probability - 0.5) * 2.0
            st.success(f"Risk probability: {probability:.1%}")
            st.metric("Risk label", label)
            st.metric("Classification", "Disease likely" if predicted_class else "Disease less likely")
            st.metric("Confidence", f"{confidence:.1%}")
            st.progress(min(max(probability, 0.0), 1.0))

            try:
                explanation = local_explanation(bundle["pipeline"], payload, background_df=bundle.get("background_data"), top_n=5)
                st.subheader("Top contributing factors")
                st.dataframe(explanation.local[["display_feature", "contribution"]], use_container_width=True)
                st.caption("Positive values increase predicted risk; negative values decrease it.")
            except Exception:
                st.warning("Explanation could not be generated for this model.")

            st.subheader("Model thresholds")
            st.write(f"Decision threshold: **{threshold:.2f}** | Risk bands: **{low_cutoff:.2f}** / **{high_cutoff:.2f}**")

    with col2:
        st.subheader("Selected model summary")
        st.write(f"**Model:** {bundle['model_name']}")
        st.write(f"**Recommended threshold:** {bundle['recommended_threshold']:.2f}")
        st.write(f"**Validation ROC-AUC:** {bundle.get('best_cv_roc_auc', summary.get('best_cv_roc_auc', 'n/a'))}")
        st.write("**Selected model diagnostics**")
        for key in ["confusion_matrix", "roc_curve", "pr_curve", "calibration_curve"]:
            plot_path = Path(bundle["plots"][key])
            if plot_path.exists():
                st.image(str(plot_path), use_container_width=True)

        st.subheader("Global feature importance")
        global_imp_path = Path(bundle["plots"]["global_importance"])
        if global_imp_path.exists():
            importance_df = pd.read_csv(global_imp_path).head(10)
            st.dataframe(importance_df[["display_feature", "importance"]], use_container_width=True)
        elif isinstance(bundle.get("background_data"), pd.DataFrame):
            try:
                importance_df = local_explanation(bundle["pipeline"], bundle["background_data"].head(5), background_df=bundle["background_data"], top_n=5).global_importance.head(10)
                st.dataframe(importance_df[["display_feature", "importance"]], use_container_width=True)
            except Exception:
                st.caption("Global importance unavailable.")

elif page == "Model Comparison":
    st.subheader("Compare validation metrics across all trained models")
    st.dataframe(results.round(4), use_container_width=True)

    model_names = results["model"].tolist()
    selected_model = st.selectbox("Select a model", model_names, index=0)
    row = results[results["model"] == selected_model].iloc[0]

    metric_cols = st.columns(6)
    for col, metric in zip(metric_cols, ["val_accuracy", "val_precision", "val_recall", "val_f1", "val_roc_auc", "val_pr_auc"]):
        col.metric(metric.replace("val_", "").upper(), f"{row[metric]:.3f}")

    st.write(f"**Cross-validated ROC-AUC:** {row['cv_roc_auc']:.3f} ± {row['cv_roc_auc_std']:.3f}")
    st.write(f"**Cross-validated F1:** {row['cv_f1']:.3f} ± {row['cv_f1_std']:.3f}")
    st.write(f"**Imbalance strategy:** {row['imbalance_strategy']}")

    model_slug = _slugify(selected_model)
    model_plot_dir = PLOTS_DIR / model_slug
    for plot_name in ["confusion_matrix.png", "roc_curve.png", "pr_curve.png", "calibration_curve.png"]:
        path = model_plot_dir / plot_name
        if path.exists():
            st.image(str(path), caption=f"{selected_model} - {plot_name.replace('_', ' ').title()}", use_container_width=True)

    st.subheader("Comparison plots")
    for plot_name in ["accuracy_vs_f1.png", "roc_auc_vs_pr_auc.png", "metric_heatmap.png", "overlay_roc_curves.png"]:
        path = PLOTS_DIR / plot_name
        if path.exists():
            st.image(str(path), caption=plot_name.replace("_", " ").title(), use_container_width=True)

elif page == "Evaluation Report":
    st.subheader("Download report and artifacts")
    report_path = REPORTS_DIR / "heart_disease_report.html"
    metrics_path = REPORTS_DIR / "model_comparison_metrics.csv"
    summary_path = REPORTS_DIR / "training_summary.json"

    if report_path.exists():
        st.download_button("Download HTML report", report_path.read_bytes(), file_name=report_path.name, mime="text/html")
    if metrics_path.exists():
        st.download_button("Download comparison metrics CSV", metrics_path.read_bytes(), file_name=metrics_path.name, mime="text/csv")
    if summary_path.exists():
        st.download_button("Download training summary JSON", summary_path.read_bytes(), file_name=summary_path.name, mime="application/json")

    if report_path.exists():
        st.markdown("### Report preview")
        st.components.v1.html(report_path.read_text(encoding="utf-8"), height=900, scrolling=True)
    else:
        st.warning("Report has not been generated yet.")

elif page == "About":
    st.subheader("Project overview")
    st.write(
        "This project trains and compares a family of machine learning models using a cleaned heart disease dataset, "
        "then deploys the best validated model in a Streamlit app with threshold control, comparison charts, and local explanations."
    )
    st.write("Dataset source: UCI processed Cleveland heart disease dataset with a cleaned fallback source for robust loading.")
    st.write("Reproducibility: fixed random seed, stratified splits, cross-validated hyperparameter search, and saved artifacts.")
    st.write(DISCLAIMER)

    st.subheader("Dataset preview")
    st.dataframe(get_example_dataset_head(), use_container_width=True)


