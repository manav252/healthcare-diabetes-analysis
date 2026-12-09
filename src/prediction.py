"""Prediction API for patient diabetes risk scoring."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.preprocessing import NUMERIC_FEATURES


def patient_to_frame(patient: dict[str, float | int]) -> pd.DataFrame:
    """Convert patient input into a model-ready dataframe."""
    missing = [feature for feature in NUMERIC_FEATURES if feature not in patient]
    if missing:
        raise ValueError(f"Missing patient features: {', '.join(missing)}")
    return pd.DataFrame([{feature: patient[feature] for feature in NUMERIC_FEATURES}])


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

