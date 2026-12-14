"""External validation helpers for newer diabetes datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation import evaluate_classifier
from src.preprocessing import NUMERIC_FEATURES, replace_invalid_zeros
from src.validation import TARGET_COLUMN


def load_external_validation_data(path: Path) -> pd.DataFrame:
    """Load an external validation CSV with the expected diabetes schema."""
    df = pd.read_csv(path)
    required_columns = NUMERIC_FEATURES + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"External validation data is missing columns: {', '.join(missing_columns)}")
    return df[required_columns]


def evaluate_external_dataset(model: Any, external_df: pd.DataFrame) -> dict[str, float | str]:
    """Evaluate a fitted model on a held-out external diabetes dataset.

    Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI mean "not measured", as in
    the training data, so they become missing values for the model's imputer, exactly as in
    training and ``predict_patient``.
    """
    features = replace_invalid_zeros(external_df[NUMERIC_FEATURES])
    return evaluate_classifier(
        "External Validation",
        model,
        features,
        external_df[TARGET_COLUMN],
    )

