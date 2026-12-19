import pytest

from src.data_processing import load_diabetes_data
from src.evaluation import subgroup_performance, threshold_analysis
from src.external_validation import evaluate_external_dataset, load_external_validation_data
from src.modeling import compare_models
from src.prediction import patient_to_frame, predict_patient
from src.preprocessing import NUMERIC_FEATURES, replace_invalid_zeros
from src.validation import validate_diabetes_data


def test_validation_reports_invalid_zero_counts():
    result = validate_diabetes_data(load_diabetes_data())
    assert result.row_count == 768
    assert result.duplicate_rows == 0
    assert result.invalid_zero_counts["Insulin"] > 0


def test_model_comparison_selects_best_model_without_tuning():
    df = replace_invalid_zeros(load_diabetes_data())
    result = compare_models(df, tune=False)
    assert not result.metrics.empty
    assert result.best_model_name in result.fitted_models
    assert result.metrics.iloc[0]["roc_auc"] >= result.metrics.iloc[-1]["roc_auc"]


def test_patient_prediction_returns_probability():
    df = replace_invalid_zeros(load_diabetes_data())
    result = compare_models(df, tune=False)
    patient = {
        "Pregnancies": 2,
        "Glucose": 120,
        "BloodPressure": 72,
        "SkinThickness": 23,
        "Insulin": 80,
        "BMI": 31.5,
        "DiabetesPedigreeFunction": 0.45,
        "Age": 35,
    }
    prediction = predict_patient(result.best_estimator, patient)
    assert 0 <= prediction["probability"] <= 1
    assert prediction["risk_label"] in {"Lower Risk", "Higher Risk"}


def test_patient_to_frame_requires_all_features():
    with pytest.raises(ValueError):
        patient_to_frame({feature: 1 for feature in NUMERIC_FEATURES[:-1]})


def test_patient_to_frame_rejects_negative_values():
    patient = {feature: 1 for feature in NUMERIC_FEATURES}
    patient["Age"] = -30
    with pytest.raises(ValueError, match="Age"):
        patient_to_frame(patient)


def test_patient_to_frame_rejects_infinite_values():
    patient = {feature: 1 for feature in NUMERIC_FEATURES}
    patient["BMI"] = float("inf")
    with pytest.raises(ValueError, match="BMI"):
        patient_to_frame(patient)


def test_unmeasured_zeros_are_scored_like_missing_values():
    patient = {
        "Pregnancies": 0,
        "Glucose": 150,
        "BloodPressure": 72,
        "SkinThickness": 0,
        "Insulin": 0,
        "BMI": 33.0,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 45,
    }
    frame = patient_to_frame(patient)
    assert frame[["SkinThickness", "Insulin"]].isna().all(axis=None)
    assert frame.loc[0, "Pregnancies"] == 0  # a real zero for pregnancies is kept

    df = replace_invalid_zeros(load_diabetes_data())
    model = compare_models(df, tune=False).best_estimator
    as_nan = dict(patient, SkinThickness=float("nan"), Insulin=float("nan"))
    assert predict_patient(model, patient)["probability"] == pytest.approx(
        predict_patient(model, as_nan)["probability"]
    )


def test_threshold_and_subgroup_reports_are_generated():
    df = replace_invalid_zeros(load_diabetes_data())
    result = compare_models(df, tune=False)
    thresholds = threshold_analysis(result.best_estimator, result.x_test, result.y_test)
    subgroups = subgroup_performance(result.best_estimator, result.x_test, result.y_test)

    assert {"threshold", "recall", "precision"}.issubset(thresholds.columns)
    assert {"subgroup_type", "subgroup", "recall"}.issubset(subgroups.columns)
    assert thresholds["recall"].between(0, 1).all()


def test_external_validation_requires_expected_schema(tmp_path):
    invalid_path = tmp_path / "external.csv"
    invalid_path.write_text("Glucose,Outcome\n120,1\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_external_validation_data(invalid_path)


def test_external_validation_metrics_on_matching_schema():
    df = replace_invalid_zeros(load_diabetes_data())
    result = compare_models(df, tune=False)
    external_metrics = evaluate_external_dataset(
        result.best_estimator,
        df[NUMERIC_FEATURES + ["Outcome"]].head(50),
    )

    assert external_metrics["model"] == "External Validation"
    assert 0 <= external_metrics["roc_auc"] <= 1


class _AlwaysPositive:
    def predict(self, x):
        return [1] * len(x)


def test_subgroup_performance_keeps_edge_values():
    import pandas as pd

    x = pd.DataFrame({feature: [1.0] * 4 for feature in NUMERIC_FEATURES})
    x["Age"] = [21, 30, 31, 95]
    x["BMI"] = [24.95, 25.0, 29.95, 85.0]
    y = pd.Series([1, 0, 1, 1])

    subgroups = subgroup_performance(_AlwaysPositive(), x, y)
    sizes = subgroups.groupby("subgroup_type")["records"].sum()

    assert (sizes == len(x)).all()


def test_subgroup_without_positive_cases_reports_recall_as_missing():
    import math

    import pandas as pd

    x = pd.DataFrame({feature: [1.0] * 4 for feature in NUMERIC_FEATURES})
    x["Age"] = [22, 25, 50, 60]
    x["BMI"] = [32.0] * 4
    y = pd.Series([0, 0, 1, 1])  # nobody in the 21-30 group has diabetes

    subgroups = subgroup_performance(_AlwaysPositive(), x, y).set_index("subgroup")
    assert math.isnan(subgroups.loc["21-30", "recall"])
    assert subgroups.loc["21-30", "precision"] == 0
    assert subgroups.loc["46+", "recall"] == 1


class _FixedProbability:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, x):
        import numpy as np

        return np.array([[1 - self.probability, self.probability]] * len(x))


def test_predict_patient_uses_custom_threshold():
    patient = {feature: 1 for feature in NUMERIC_FEATURES}
    model = _FixedProbability(0.35)

    assert predict_patient(model, patient)["risk_label"] == "Lower Risk"
    assert predict_patient(model, patient, threshold=0.3)["risk_label"] == "Higher Risk"


def test_predict_patient_rejects_invalid_threshold():
    patient = {feature: 1 for feature in NUMERIC_FEATURES}
    with pytest.raises(ValueError):
        predict_patient(_FixedProbability(0.5), patient, threshold=1.5)


def test_external_validation_treats_zero_measurements_as_missing():
    df = replace_invalid_zeros(load_diabetes_data())
    model = compare_models(df, tune=False).best_estimator
    raw = load_diabetes_data()[NUMERIC_FEATURES + ["Outcome"]]
    assert (raw["Insulin"] == 0).any()

    scored_raw = evaluate_external_dataset(model, raw)
    scored_missing = evaluate_external_dataset(model, df[NUMERIC_FEATURES + ["Outcome"]])
    assert scored_raw == scored_missing
