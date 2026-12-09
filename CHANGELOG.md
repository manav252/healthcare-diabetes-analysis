# Changelog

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
