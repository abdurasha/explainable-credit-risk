# Prediction pipeline (TASK 10): Scenario A, frozen artifacts

This document describes how the `credit_risk` package scores loan applications with the
models frozen in TASK 09. It is a research prototype: **no production readiness is claimed**.

## 1. What it does

```
input (62 raw fields + reference_date)
  -> validate            (validation.py: required fields, types, frozen categories)
  -> build_features      (preprocessing.py: notebook Cell 23/24 code, transform only, 99 columns)
  -> raw PD              (XGB A: Booster, iteration_range=(0, 636) | LR A: predict_proba)
  -> Platt, exactly once (calibrator(logit(clip(p_raw, 1e-9, 1-1e-9))), float64, no prior correction)
  -> flag                (pd_calibrated >= frozen threshold from models/thresholds_v1.json)
```

Both models share one preprocessing path and the same 99-feature order.
Nothing in the package calls `fit`, `fit_transform`, retrains, recalibrates or applies prior correction.
Test 2015 is not read by the package or by its tests.

| Model id | Model | Threshold (max-F1 on calibrated Val 2014) |
|---|---|---|
| `xgb_a` (default) | XGBoost, Scenario A + Platt | 0.1573256254196167 |
| `lr_a` | Logistic Regression, Scenario A + Platt | 0.15448559820652008 |

The thresholds are validation-derived operating thresholds, **not bank-approved business
thresholds**. No risk categories, cost matrix or risk appetite are defined.

## 2. Usage

Run from the project root; nothing is installed (`PYTHONPATH=src`; pytest reads it from `pyproject.toml`).

```powershell
$env:PYTHONPATH = "src"
```

```python
from credit_risk import load_predictor

predictor = load_predictor("xgb_a")            # verifies every artifact once
result = predictor.predict_one({..., "reference_date": "2014-03-15"})
result.pd_calibrated, result.flag, result.n_missing, result.missing_fields, result.notes

scores = predictor.predict_batch("applications.csv", chunksize=50_000)   # or a DataFrame
scores[["pd_raw", "pd_calibrated", "threshold", "flag", "n_missing", "model_id"]]
scores.attrs["notes"], scores.attrs["artifacts_sha256"]
```

## 3. Input contract

* **Required columns:** the 62 raw features of `feature_config_v1.json["features_A_raw"]`
  plus `reference_date`. Extra columns are ignored and reported.
* **Nulls (decision D2):** allowed in raw features; the fitted preprocessor imputes them with
  its own train-fitted values and missing indicators. `n_missing` / `missing_fields` report them.
* **`reference_date` (decision D3):** mandatory in every row, never filled automatically.
  Accepted: `Mon-YYYY`, `YYYY-MM-DD`, `YYYY-MM` or a date object; only year and month are used.
  `credit_history_months = reference_date - earliest_cr_line`. In training `issue_d` was used as a
  training-time proxy for this date; it is not claimed to be the actual application date.
* **Numeric features (57):** number or null; text, booleans and ±inf are rejected.
* **`emp_length`:** null or one of the training labels (`< 1 year`, `1 year` … `10+ years`).
* **`earliest_cr_line`:** null or `Mon-YYYY`. A date after `reference_date` is passed through
  (negative history, as in training) and reported in `notes`.
* **Nominal features** (categories from the fitted OneHotEncoder):
  * `home_ownership` has an infrequent bucket (`NONE`, `OTHER`); unknown values and nulls
    (e.g. `ANY`) go to that bucket, exactly as Val 2014 / Test 2015 were scored, and are reported in `notes`.
  * `verification_status`, `purpose` have no such bucket: an unknown value or null would become
    an all-zero one-hot vector never seen in training, so it is **rejected**.
* Any invalid row raises `InputValidationError` listing every problem (row, column, value, reason);
  nothing is scored silently.

## 4. Artifacts

All are verified by SHA-256 before loading (`config.EXPECTED_SHA256`), plus library versions.

| File | Role |
|---|---|
| `feature_config_v1.json` | 62 raw features, 99 model columns (frozen order) |
| `preprocessor_application_v1.joblib` | `CreditPreprocessor` fitted on Train 2007–2013 |
| `xgb_application_v1.json` + `_meta.joblib` | XGB A; 636 of 686 rounds are used (best_iteration 635) |
| `lr_application_v1.joblib` | LR A |
| `calibrator_platt_{xgb,lr}_application_v1.joblib` | Platt calibrators fitted on Validation 2014 |
| `thresholds_v1.json` | frozen thresholds with model/calibrator hashes (written once, mode `x`) |

Fields deliberately **not** used: the old `threshold` in the LR bundle and `thr_maxF1` in the XGB
meta (other score scales), and `prior_correction` (superseded by Platt; both would double-correct).

The preprocessor was pickled in the notebook as `__main__.CreditPreprocessor`. `legacy.py` holds a
verbatim copy of Cell 23 and Cell 24; during loading only, it is registered under that name in
`__main__` and removed again. A different class already bound to that name (e.g. in a notebook
kernel) is never replaced: loading stops with an error.

## 5. Numerical notes

* **dtype anchor row.** `CreditPreprocessor.transform` clips with float64 bounds; pandas keeps a
  float32 column as float32 unless a value is clipped to a bound float32 cannot hold. If any column
  becomes float64 the scaler runs in float64, otherwise in float32, so results depended on the
  other rows in the batch. For a single application this moved XGB PD by up to 0.085 and flipped
  52 of 2,000 golden flags. Training, Val and Test always took the float64 path, so the package
  appends one synthetic row (`revol_bal` far above its bound) before `transform` and drops it after.
  `legacy.py` is unchanged; rows are transformed independently, so no other row is affected.
* **XGB A** is bit-identical for any batch size. **LR A** keeps the notebook's float32 computation
  (its `coef_` is float32); BLAS rounding can move its PD by ~1e-7 between batch sizes.
* Cell 78 chose thresholds on float32 calibrated scores; the canonical pipeline uses float64.
  On Val 2014 this changes one XGB boundary row (TP 12,642 vs 12,641).

## 6. Verification

```powershell
python -m pytest                 # 103 tests (~40 s)
python -m pytest -m "not slow"   # skip the full Validation 2014 acceptance
python -m pytest -m slow         # only the acceptance tests
```

* `tests/fixtures/golden_val2014.csv`: 2,000 Val 2014 rows (seed 42) with PDs computed by the
  original notebook code, independent of the package; the package matches it exactly.
* Acceptance on all 162,570 Val 2014 rows reproduces TP/FP: LR A 12,399 / 43,468; XGB A 12,641 / 43,044.

## 7. Known limitations

* Platt calibrators were fitted on all of Val 2014 and the thresholds were selected on the same
  calibrated scores, so threshold selection is not independent of calibration.
* On Test 2015 discrimination was stable but calibration under-predicted the default level by about
  1.2 pp and the operating point drifted (reports/final_test_2015.md).
* Exact library versions are required (pickles); the package refuses to run otherwise.
* No cost matrix, risk appetite or business categories; no monitoring, no API hardening.