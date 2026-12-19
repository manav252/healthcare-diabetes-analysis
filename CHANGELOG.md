# Changelog

## 2026-12-19

- `predict_patient` rejects infinite feature values with a ValueError naming the feature, instead of failing inside scikit-learn with "Input contains infinity".

## 2026-12-14

- External validation now treats 0 in Glucose, BloodPressure, SkinThickness, Insulin and BMI as "not measured", as training and `predict_patient` do, so its metrics describe the model as it is actually used.

## 2026-12-12

- Subgroup precision, recall and F1 are reported as missing when a subgroup has no positive cases or predictions, instead of 0.
- Data validation now fails on Outcome values other than 0/1 and on negative measurements, and the quality report lists both.
- `predict_patient` rejects negative feature values.
- `predict_patient` now treats 0 in Glucose, BloodPressure, SkinThickness, Insulin and BMI as "not measured", the same as in training; such patients were being scored as if the value were really zero.
- The dashboard accepts 0 for skin thickness and insulin to mean "not measured".
- Replaced the deprecated `use_container_width` in the dashboard (needs `streamlit>=1.50`).

## 2026-12-09

- Fixed BMI and glucose risk bands so values on or between cutoffs (e.g. BMI 24.95) land in the right band and values above the top edge are no longer dropped.
- Fixed subgroup performance silently excluding ages above 90 and BMI values between bin edges.
- Added an optional decision threshold to `predict_patient`.
- Added tests for data validation, the data quality report and display helpers.
- CI now caches pip downloads and compiles the dashboard and scripts.

## 2026-07-02

- Organized project files into data, notebooks, src, docs, reports, screenshots, and tests.
- Removed hardcoded local data path.
- Added reusable cleaning and feature engineering helpers.
- Added CI workflow and pytest checks.
