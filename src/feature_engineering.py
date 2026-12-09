import numpy as np
import pandas as pd

# Fasting plasma glucose (mg/dL): <100 normal, 100-125 prediabetes, >=126 diabetes range.
GLUCOSE_BINS = [0, 100, 126, np.inf]
GLUCOSE_LABELS = ["Normal", "Prediabetes Range", "High"]

# WHO adult BMI categories: <18.5, 18.5-<25, 25-<30, >=30.
BMI_BINS = [0, 18.5, 25, 30, np.inf]
BMI_LABELS = ["Underweight", "Normal", "Overweight", "Obese"]


def add_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable diabetes risk bands for analysis."""
    featured_df = df.copy()
    featured_df["glucose_risk"] = pd.cut(
        featured_df["Glucose"],
        bins=GLUCOSE_BINS,
        labels=GLUCOSE_LABELS,
        right=False,
    )
    featured_df["bmi_group"] = pd.cut(
        featured_df["BMI"],
        bins=BMI_BINS,
        labels=BMI_LABELS,
        right=False,
    )
    return featured_df
