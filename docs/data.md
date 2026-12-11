# Data

The dataset is **not included** in this repository (about 1.6 GB, and subject to its own terms).
Everything that needs it is optional: the demo app, the package and the fast tests run without it.

## What is needed and when

| Goal | Needs the dataset? |
|---|---|
| Run the Streamlit app, score applications, explain predictions | No |
| Run `pytest -m "not slow"` | No (uses the committed golden fixture) |
| Run `pytest -m slow` (full Validation 2014 acceptance) | Yes: `data/interim/cohort_36m_2007_2015.parquet` |
| Re-run `notebooks/01_eda.ipynb` or the scripts in `audit_work/` | Yes: the raw CSV |

If the cohort file is missing, the slow tests are skipped, not failed.

## Source

LendingClub accepted loans, 2007 to 2018Q4. The project expects the file under its commonly distributed
name, `accepted_2007_to_2018Q4.csv`, available from public mirrors such as Kaggle.

| Item | Value |
|---|---|
| Rows | 2,260,701 (33 are footer lines, not loans, leaving 2,260,668 loans) |
| Columns | 151 |
| Size on disk | about 1.56 GiB |
| Memory for a default typed load | about 3.1 GB (the notebook loads in chunks with downcast dtypes) |

Place it here:

```
data/
  raw/accepted_2007_to_2018Q4.csv
  interim/cohort_36m_2007_2015.parquet      (created by the notebook, about 64 MB)
```

The whole `data/` folder is in `.gitignore`.

## What the dataset audit found

[`DATASET_AUDIT.md`](../DATASET_AUDIT.md) holds the full investigation. The points that drive the design:

* Only about 59.5 % of loans have a final outcome. The target is Charged Off + Default = 1,
  Fully Paid = 0, and unresolved statuses are excluded.
* Recent loans are right-censored, so the model uses matured 36-month cohorts (issued up to 2015-12).
* 39 columns are post-issuance and leak the outcome. They are removed.
* 16 columns are "potentially unsafe" (set by LendingClub after review, for example `int_rate`, `grade`).
  They are excluded from the application-time model.
* 37 extended bureau fields are entirely missing before mid-2012.
* Class imbalance is moderate (about 15 % default in matured cohorts), so class weighting is enough.

Companion files in the repository root: `dataset_column_inventory.csv` (per-column dtype, missing share,
leakage class, recommendation), `loan_status_distribution.csv`, `audit_summary.json`. Supporting tables are
in `audit_work/`.

## Producing the cohort file

The cohort parquet is written by the cell titled "Pre-checks, save artifacts, verify by reloading"
(the cohort-saving cell, "Cell 27") of [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb). It contains the
36-month loans issued 2007–2015 with the raw application-time fields, `issue_d`, `loan_status` and
`source_row`. The notebook also fits and saves the preprocessors and `feature_config_v1.json`.

The final models in `models/` are already frozen and committed, so you only need to run the notebook to
reproduce the analysis, not to use the project.

## Notes for re-running the notebook

* Some cells set the project root explicitly (one uses a Windows path, `C:\Games\PythonProject\AI_project_path`).
  Change it to your checkout location before running.
* The raw CSV needs at least 3 GB of free RAM for the chunked load. The notebook checks this and stops early.
* Test 2015 must stay untouched until the final evaluation. The package and its tests never read it.
