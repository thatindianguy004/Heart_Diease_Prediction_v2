from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB

from backend.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE

try:  # pragma: no cover - optional dependency
    from xgboost import XGBClassifier
except Exception:  # noqa: BLE001
    XGBClassifier = None

try:  # pragma: no cover - optional dependency
    from catboost import CatBoostClassifier
except Exception:  # noqa: BLE001
    CatBoostClassifier = None


@dataclass
class ModelBundle:
    name: str
    pipeline: Pipeline | ImbPipeline
    imbalance_strategy: str


def make_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0,
        verbose_feature_names_out=False,
    )


def _class_weight_kwargs(name: str) -> dict[str, Any]:
    if name in {"Logistic Regression", "Support Vector Machine", "Decision Tree", "Random Forest", "Extra Trees"}:
        return {"class_weight": "balanced"}
    return {}


def make_estimator(model_type: str) -> Any:
    common = {"random_state": RANDOM_STATE}
    if model_type == "logistic_regression":
        return LogisticRegression(max_iter=2000, n_jobs=None, **_class_weight_kwargs("Logistic Regression"))
    if model_type == "svc":
        return SVC(probability=True, **_class_weight_kwargs("Support Vector Machine"))
    if model_type == "knn":
        return KNeighborsClassifier()
    if model_type == "decision_tree":
        return DecisionTreeClassifier(**common, **_class_weight_kwargs("Decision Tree"))
    if model_type == "random_forest":
        return RandomForestClassifier(n_estimators=300, **common, **_class_weight_kwargs("Random Forest"))
    if model_type == "gradient_boosting":
        return GradientBoostingClassifier(random_state=RANDOM_STATE)
    if model_type == "extra_trees":
        return ExtraTreesClassifier(n_estimators=300, **common, **_class_weight_kwargs("Extra Trees"))
    if model_type == "adaboost":
        return AdaBoostClassifier(random_state=RANDOM_STATE)
    if model_type == "naive_bayes":
        return GaussianNB()
    if model_type == "xgboost":
        if XGBClassifier is None:
            if CatBoostClassifier is None:
                raise ImportError("Neither xgboost nor catboost is installed")
            return CatBoostClassifier(
                random_state=RANDOM_STATE,
                verbose=False,
                loss_function="Logloss",
                eval_metric="AUC",
            )
        return XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model type: {model_type}")


def make_pipeline(model_type: str, imbalance_strategy: str) -> Pipeline | ImbPipeline:
    preprocessor = make_preprocessor()
    estimator = make_estimator(model_type)
    if imbalance_strategy == "smote":
        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
                ("model", estimator),
            ]
        )
    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )

