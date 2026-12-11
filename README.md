# Explainable Credit Risk Assessment System

A research prototype that estimates the **probability of default (PD)** of a loan application and
explains each estimate. It is built on the public LendingClub accepted-loans data (2007–2018Q4) and
uses only information that is available **at application time** ("Scenario A").

* Two models behind one shared preprocessing path: **XGBoost** (primary) and **Logistic Regression** (comparison).
* Both are calibrated with **Platt scaling**, so the output is a usable probability, not just a score.
* **Local explanations** for XGBoost with exact TreeSHAP, grouped into 66 human-readable feature groups.
* A **Streamlit demo** for single applications and CSV batches.
* A **frozen inference package** (`credit_risk`) that verifies every model file by SHA-256 before use.
* A temporal, out-of-time evaluation: train 2007–2013, validation 2014, test 2015.

> **Research prototype.** Nothing here is validated for real credit decisions. The flag is a
> screening signal for manual review, not an approval or rejection rule. See [Limitations](#limitations).

## Results (out-of-time Test 2015, scored once)

283,026 loans, 36-month term, 14.9 % observed default rate. Nothing was retrained, refitted or tuned
after the test set was opened. Full report: [`reports/final_test_2015.md`](reports/final_test_2015.md).

| Metric | Logistic Regression A | XGBoost A |
|---|---:|---:|
| ROC AUC | 0.6803 | **0.6866** |
| PR AUC | 0.2558 | **0.2667** |
| Brier score (lower is better) | 0.1205 | **0.1197** |
| Log loss (lower is better) | 0.3955 | **0.3929** |
| Mean predicted PD vs observed | 13.62 % vs 14.89 % | 13.67 % vs 14.89 % |
| Operating threshold (max-F1 on Validation 2014) | 0.1545 | 0.1573 |
| Precision / recall at threshold | 0.2425 / 0.5458 | 0.2454 / 0.5593 |

A paired bootstrap (200 resamples, same rows for both models) shows XGBoost ahead on ROC AUC, PR AUC and
Brier in every resample. The gain is small, in line with a task that has modest signal at application time.
Discrimination was stable from 2014 to 2015, but calibration under-predicted the default level by about
1.2 percentage points and the operating point drifted.

## How scoring works

```
input (62 raw fields + reference_date)
  -> validate         every problem reported, nothing scored silently
  -> build_features   shared preprocessing, 99 model columns
  -> raw PD           XGBoost (636 trees) or Logistic Regression
  -> Platt, once      calibrated PD
  -> flag             PD >= frozen threshold (models/thresholds_v1.json)
```

Details, the input contract and numerical notes: [`docs/prediction_pipeline.md`](docs/prediction_pipeline.md).

## Quick start

**Requirements:** Python 3.12 or newer. Library versions are pinned **exactly**, because the models are
pickles and the package refuses to run with different versions.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the demo app

```bash
streamlit run app.py
```

Pages: **Home**, **Single Prediction** (manual entry or an example from the Validation 2014 fixture) and
**Batch Prediction** (CSV upload, up to 100,000 rows). Each prediction shows the PD from both models,
the flag, and a SHAP waterfall for XGBoost.

### Use the package from Python

The code uses a `src/` layout and is not installed. Put `src` on the path first
(`$env:PYTHONPATH = "src"` in PowerShell, `export PYTHONPATH=src` in bash), then:

```python
from credit_risk import load_predictor

predictor = load_predictor("xgb_a")        # "xgb_a" (default) or "lr_a"; verifies every artifact once
result = predictor.predict_one({..., "reference_date": "2014-03-15"})
result.pd_calibrated, result.flag, result.n_missing

scores = predictor.predict_batch("applications.csv", chunksize=50_000)   # or a DataFrame
```

Explanations for one application:

```python
from credit_risk.explain import ExplainingPredictor
from credit_risk.feature_groups import build_feature_map
from credit_risk.explain_report import build_local_report

ep = ExplainingPredictor()
report = build_local_report(ep.explain_one(record), build_feature_map(ep._prep), inputs=record, top_k=8)
print(report.to_text())
```

See [`docs/explainability.md`](docs/explainability.md) for how to read the contributions.

### Run the tests

```bash
python -m pytest                    # everything
python -m pytest -m "not slow"      # skip the full Validation 2014 acceptance run
```

The fast tests use the committed golden fixture (`tests/fixtures/golden_val2014.csv`, 2,000 Validation 2014
rows with PDs computed independently by the original notebook code). The `slow` acceptance tests need the
dataset-derived cohort file and are **skipped automatically** when it is absent. See [`docs/data.md`](docs/data.md).

## Repository layout

```
app.py                      Streamlit demo
src/credit_risk/            Frozen inference package
  config.py                   paths, model specs, expected SHA-256 hashes and library versions
  artifacts.py                loading and integrity checks of the frozen files
  validation.py               input contract and error reporting
  preprocessing.py            shared feature building (transform only)
  predictor.py                predict_one / predict_batch
  explain.py                  exact TreeSHAP for XGBoost
  feature_groups.py           99 model columns -> 66 feature groups
  explain_report.py           local reports and waterfall plot
  app_support.py              helpers for the Streamlit app
  legacy.py                   verbatim copy of the notebook classes needed to unpickle the preprocessor
models/                     Frozen model files, calibrators, thresholds, feature config
notebooks/01_eda.ipynb      Audit, EDA, cohort building, modelling, final evaluation
tests/                      pytest suite and golden fixture
reports/final_test_2015.md  One-time Test 2015 evaluation
docs/                       Pipeline and explainability documentation
audit_work/                 Scripts and tables behind the dataset audit
DATASET_AUDIT.md            Dataset audit (leakage, censoring, split recommendation)
```

## Method in brief

* **Data and target.** Only resolved loans are used. Target: Charged Off or Default = 1, Fully Paid = 0.
  Current and late loans are excluded because their outcome is not yet known.
* **Right-censoring.** Recent loans are mostly still open at the data snapshot, which biases resolved
  outcomes toward early defaults. The project uses **matured 36-month cohorts only** (issued up to 2015).
* **Leakage control.** 39 post-issuance columns are removed. LendingClub's own risk outputs (`int_rate`,
  `grade`, `sub_grade`, `installment`) are excluded from the application-time model, because they are not
  known at application.
* **Temporal split.** Train 2007–2013, validation 2014 (calibration and threshold), test 2015 (once).
* **Scenario A vs B.** A = application-time features (62 raw fields, the deployed models). B = adds
  issuance-time information; its artifacts are stored in `models/` for comparison but are not used by the package.

The reasoning and numbers behind each choice are in [`DATASET_AUDIT.md`](DATASET_AUDIT.md) and in the markdown
cells of `notebooks/01_eda.ipynb`.

## Integrity of the frozen models

Every artifact is checked against a SHA-256 hash in `config.EXPECTED_SHA256` and against the exact library
versions in `config.EXPECTED_VERSIONS` before any scoring. A mismatch stops inference with an error.
The model files are Python pickles (joblib): only load files from a source you trust.

## Limitations

* Platt calibrators were fitted on all of Validation 2014 and the thresholds were chosen on the same
  calibrated scores, so threshold selection is not independent of calibration.
* On Test 2015 the models under-predicted the default level by about 1.2 percentage points, and the
  operating point drifted.
* Application-time information carries limited signal (ROC AUC about 0.68–0.69).
* No cost matrix, risk appetite or business risk categories are defined. No monitoring or API hardening.
* Exact library versions are required.
* Explanations cover XGBoost only. They describe how the model reached its estimate, not causes of default
  and not advice for applicants.
* Trained on LendingClub loans from 2007–2015. It may not transfer to other lenders, periods or markets.

## Documentation

| Document | Content |
|---|---|
| [`docs/prediction_pipeline.md`](docs/prediction_pipeline.md) | Inference pipeline, input contract, artifacts, numerical notes, verification |
| [`docs/explainability.md`](docs/explainability.md) | SHAP method, output spaces, feature groups, how to read a report |
| [`docs/data.md`](docs/data.md) | Where to get the dataset, expected layout, how the cohort file is produced |
| [`DATASET_AUDIT.md`](DATASET_AUDIT.md) | Dataset audit and modelling recommendations |
| [`reports/final_test_2015.md`](reports/final_test_2015.md) | Final one-time test evaluation |

## License

No license has been chosen yet. Until one is added, the default copyright rules apply and others have no
explicit permission to reuse the code. The LendingClub dataset is not included and is subject to its own terms.
