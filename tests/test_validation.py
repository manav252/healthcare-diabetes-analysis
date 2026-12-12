import pandas as pd

from src.data_processing import load_diabetes_data
from src.utils import percentage
from src.validation import (
    find_outliers_iqr,
    validate_diabetes_data,
    validation_to_markdown,
    write_data_quality_report,
)
from src.visualization import outcome_summary


def test_find_outliers_iqr_counts_values_outside_fences():
    df = pd.DataFrame({"x": [10, 11, 12, 13, 14, 100], "y": [1, 2, 3, 4, 5, 6]})
    assert find_outliers_iqr(df) == {"x": 1, "y": 0}
    assert find_outliers_iqr(df, columns=["y"]) == {"y": 0}


def test_validation_flags_wrong_and_missing_columns():
    df = load_diabetes_data().drop(columns=["Age"])
    df["BMI"] = df["BMI"].astype(str)

    result = validate_diabetes_data(df)

    assert result.incorrect_types["Age"] == "missing column"
    assert "BMI" in result.incorrect_types
    assert not result.passed


def test_validation_flags_bad_outcomes_and_negative_values():
    df = load_diabetes_data()
    df.loc[0, "Outcome"] = 2
    df.loc[1, "Glucose"] = -5

    result = validate_diabetes_data(df)

    assert result.invalid_outcome_rows == 1
    assert result.negative_value_counts["Glucose"] == 1
    assert not result.passed
    text = validation_to_markdown(result)
    assert "- Rows with an Outcome other than 0 or 1: 1" in text
    assert "- Negative values: 1" in text


def test_raw_dataset_passes_structural_checks():
    assert validate_diabetes_data(load_diabetes_data()).passed


def test_data_quality_report_is_written(tmp_path):
    output = write_data_quality_report(load_diabetes_data(), tmp_path / "nested" / "report.md")

    text = output.read_text(encoding="utf-8")
    assert text.startswith("# Data Quality Report")
    assert "- Rows: 768" in text
    assert "| Insulin |" in text


def test_markdown_lists_type_problems():
    df = load_diabetes_data().drop(columns=["Outcome"])
    text = validation_to_markdown(validate_diabetes_data(df))
    assert "| Outcome | missing column |" in text


def test_percentage_formats_one_decimal():
    assert percentage(0.3489) == "34.9%"
    assert percentage(1) == "100.0%"


def test_outcome_summary_counts_classes():
    summary = outcome_summary(load_diabetes_data())
    assert dict(zip(summary["Outcome"], summary["count"])) == {0: 500, 1: 268}
