from __future__ import annotations

import io

import numpy as np
import pandas as pd
import requests

from backend.config import DATA_DIR, DATASET_FILENAME, DATASET_URLS, EXPECTED_COLUMNS, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN

UCICSV_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

PLOTLY_HEART_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]


def _read_from_url(url: str) -> pd.DataFrame:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    content = response.text.strip()
    if not content:
        raise ValueError(f"Empty response from {url}")

    buffer = io.StringIO(content)
    if "processed.cleveland.data" in url:
        df = pd.read_csv(buffer, header=None, names=UCICSV_COLUMNS, na_values="?")
    elif url.endswith("heart.csv"):
        df = pd.read_csv(buffer)
        df.columns = [str(col).strip().lower() for col in df.columns]
        if "target" not in df.columns:
            raise ValueError("Fallback dataset does not contain target column")
        missing = [col for col in UCICSV_COLUMNS[:-1] if col not in df.columns]
        if missing:
            raise ValueError(f"Fallback dataset is missing columns: {missing}")
        df = df[UCICSV_COLUMNS]
    else:
        df = pd.read_csv(buffer)
    return df


def _standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).strip().lower() for column in df.columns]

    if set(UCICSV_COLUMNS).issubset(df.columns):
        df = df[UCICSV_COLUMNS]
    elif set(PLOTLY_HEART_COLUMNS).issubset(df.columns):
        df = df[PLOTLY_HEART_COLUMNS]
    else:
        raise ValueError(f"Unexpected dataset columns: {sorted(df.columns.tolist())}")

    for column in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.drop_duplicates().reset_index(drop=True)

    # In the Cleveland dataset, target values 1-4 denote presence of disease.
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)
    df[TARGET_COLUMN] = (df[TARGET_COLUMN] > 0).astype(int)

    # Simple cleanup for missing values represented as NaN after conversion.
    for column in NUMERIC_FEATURES:
        df[column] = df[column].astype(float)
    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].round().astype("Int64")

    df = df.dropna(subset=[TARGET_COLUMN])
    return df


def load_heart_dataset(force_download: bool = False) -> pd.DataFrame:
    """Load the heart disease dataset, downloading and caching it locally if needed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / DATASET_FILENAME

    if cache_path.exists() and not force_download:
        df = pd.read_csv(cache_path)
        return _standardize_dataframe(df)

    last_error: Exception | None = None
    for url in DATASET_URLS:
        try:
            df = _read_from_url(url)
            df = _standardize_dataframe(df)
            df.to_csv(cache_path, index=False)
            return df
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    if cache_path.exists():
        return _standardize_dataframe(pd.read_csv(cache_path))

    raise RuntimeError("Unable to load the heart disease dataset from the configured sources.") from last_error


def infer_categorical_options(df: pd.DataFrame) -> dict[str, list[int]]:
    options: dict[str, list[int]] = {}
    for column in CATEGORICAL_FEATURES:
        values = sorted(int(value) for value in pd.Series(df[column].dropna().astype(int)).unique().tolist())
        options[column] = values
    return options


def prepare_input_row(values: dict[str, float | int]) -> pd.DataFrame:
    """Return a single-row DataFrame aligned to the expected feature columns."""
    row = {column: values.get(column) for column in EXPECTED_COLUMNS if column != TARGET_COLUMN}
    return pd.DataFrame([row], columns=EXPECTED_COLUMNS[:-1])

