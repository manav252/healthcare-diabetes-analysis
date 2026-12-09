from src.data_processing import clean_diabetes_data, load_diabetes_data
from src.feature_engineering import add_risk_features


def test_diabetes_data_loads():
    df = load_diabetes_data()
    assert len(df) > 0
    assert "Outcome" in df.columns


def test_cleaning_replaces_invalid_values():
    df = clean_diabetes_data(load_diabetes_data())
    assert (df[["Glucose", "BloodPressure", "BMI"]] > 0).all().all()


def test_risk_features_created():
    df = add_risk_features(clean_diabetes_data(load_diabetes_data()))
    assert "glucose_risk" in df.columns
    assert "bmi_group" in df.columns


def test_risk_bands_follow_clinical_cutoffs():
    import pandas as pd

    df = pd.DataFrame(
        {
            "Glucose": [99, 100, 125, 126, 320],
            "BMI": [18.4, 18.5, 24.95, 25.0, 85.0],
        }
    )
    featured = add_risk_features(df)
    assert list(featured["glucose_risk"]) == ["Normal", "Prediabetes Range", "Prediabetes Range", "High", "High"]
    assert list(featured["bmi_group"]) == ["Underweight", "Normal", "Normal", "Overweight", "Obese"]
