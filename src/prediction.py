"""Prediction API for patient diabetes risk scoring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing import NUMERIC_FEATURES, replace_invalid_zeros


def patient_to_frame(patient: dict[str, float | int]) -> pd.DataFrame:
    """Convert patient input into a model-ready dataframe.

    As in the training data, a 0 for Glucose, BloodPressure, SkinThickness, Insulin or BMI
    means "not measured": it becomes a missing value, which the model's imputer fills the same
    way it did in training, instead of being scored as a real zero.
    """
    missing = [feature for feature in NUMERIC_FEATURES if feature not in patient]
    if missing:
        raise ValueError(f"Missing patient features: {', '.join(missing)}")
    frame = pd.DataFrame([{feature: patient[feature] for feature in NUMERIC_FEATURES}], dtype=float)
    negative = [feature for feature in NUMERIC_FEATURES if frame.loc[0, feature] < 0]
    if negative:
        raise ValueError(f"Patient features cannot be negative: {', '.join(negative)}")
    infinite = [feature for feature in NUMERIC_FEATURES if np.isinf(frame.loc[0, feature])]
    if infinite:
        raise ValueError(f"Patient features must be finite: {', '.join(infinite)}")
    return replace_invalid_zeros(frame)


def predict_patient(
    model: Any,
    patient: dict[str, float | int],
    threshold: float = 0.5,
) -> dict[str, float | int | str]:
    """Predict diabetes outcome and probability for a single patient.

    ``threshold`` is the probability at or above which a patient is flagged as
    higher risk. Screening use cases usually pick a lower value than 0.5 to
    favour recall (see ``threshold_analysis``).
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    patient_df = patient_to_frame(patient)
    probability = float(model.predict_proba(patient_df)[:, 1][0])
    prediction = int(probability >= threshold)
    risk_label = "Higher Risk" if prediction == 1 else "Lower Risk"
    return {
        "prediction": prediction,
        "probability": probability,
        "risk_label": risk_label,
    }

