from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = PROJECT_ROOT / "plots"

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2
CV_SPLITS = 5

DATASET_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "https://raw.githubusercontent.com/plotly/datasets/master/heart.csv",
]
DATASET_FILENAME = "heart_disease.csv"
TARGET_COLUMN = "target"

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
EXPECTED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]

DISPLAY_NAMES = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Serum cholesterol",
    "fbs": "Fasting blood sugar > 120 mg/dl",
    "restecg": "Resting ECG",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (oldpeak)",
    "slope": "Slope of peak exercise ST segment",
    "ca": "Number of major vessels",
    "thal": "Thalassemia",
}

RISK_LABELS = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
}

MODEL_SEARCH_SPACE = {
    "Logistic Regression": {
        "model_type": "logistic_regression",
        "imbalance_strategy": "class_weight",
        "iterations": 10,
        "param_distributions": {
            "model__C": [0.01, 0.1, 1.0, 3.0, 10.0],
            "model__solver": ["liblinear", "lbfgs"],
        },
    },
    "Support Vector Machine": {
        "model_type": "svc",
        "imbalance_strategy": "smote",
        "iterations": 12,
        "param_distributions": {
            "model__C": [0.1, 0.5, 1.0, 2.0, 5.0],
            "model__kernel": ["rbf", "poly"],
            "model__gamma": ["scale", "auto"],
            "model__degree": [2, 3],
        },
    },
    "K-Nearest Neighbors": {
        "model_type": "knn",
        "imbalance_strategy": "smote",
        "iterations": 12,
        "param_distributions": {
            "model__n_neighbors": [3, 5, 7, 9, 11],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
    },
    "Decision Tree": {
        "model_type": "decision_tree",
        "imbalance_strategy": "class_weight",
        "iterations": 15,
        "param_distributions": {
            "model__max_depth": [None, 3, 4, 5, 6, 8, 10],
            "model__min_samples_split": [2, 4, 6, 8, 10],
            "model__min_samples_leaf": [1, 2, 3, 4],
            "model__criterion": ["gini", "entropy", "log_loss"],
        },
    },
    "Random Forest": {
        "model_type": "random_forest",
        "imbalance_strategy": "class_weight",
        "iterations": 15,
        "param_distributions": {
            "model__n_estimators": [150, 200, 300, 400],
            "model__max_depth": [None, 4, 6, 8, 10],
            "model__min_samples_split": [2, 4, 6],
            "model__min_samples_leaf": [1, 2, 3],
            "model__max_features": ["sqrt", "log2", None],
        },
    },
    "Gradient Boosting": {
        "model_type": "gradient_boosting",
        "imbalance_strategy": "smote",
        "iterations": 12,
        "param_distributions": {
            "model__n_estimators": [50, 80, 120, 150],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.7, 0.85, 1.0],
        },
    },
    "XGBoost": {
        "model_type": "xgboost",
        "imbalance_strategy": "smote",
        "iterations": 12,
        "param_distributions": {
            "model__n_estimators": [100, 150, 200, 300],
            "model__max_depth": [2, 3, 4, 5],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
        },
    },
    "Extra Trees": {
        "model_type": "extra_trees",
        "imbalance_strategy": "class_weight",
        "iterations": 15,
        "param_distributions": {
            "model__n_estimators": [150, 200, 300, 400],
            "model__max_depth": [None, 4, 6, 8, 10],
            "model__min_samples_split": [2, 4, 6],
            "model__min_samples_leaf": [1, 2, 3],
            "model__max_features": ["sqrt", "log2", None],
        },
    },
    "AdaBoost": {
        "model_type": "adaboost",
        "imbalance_strategy": "smote",
        "iterations": 12,
        "param_distributions": {
            "model__n_estimators": [50, 75, 100, 150],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2, 0.5],
        },
    },
}

ALL_MODEL_NAMES = list(MODEL_SEARCH_SPACE.keys())

