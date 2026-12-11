"""Acceptance on the FULL Validation 2014 set (slow): the package reproduces the frozen
operating results recorded before Test 2015 was opened.

Reads only issue_d in 2014 from the interim cohort parquet (Test 2015 is never read).
Run with:  python -m pytest -m slow     (skip with:  -m "not slow")
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk import config

from conftest import MODEL_IDS

COHORT = config.PROJECT_ROOT / "data" / "interim" / "cohort_36m_2007_2015.parquet"
N_VAL = 162_570
TARGET_MAP = {"Fully Paid": 0, "Charged Off": 1, "Default": 1}
# Canonical float64-Platt results on Validation 2014 (TASK 09, reports/final_test_2015.md).
EXPECTED_TP_FP = {"lr_a": (12_399, 43_468), "xgb_a": (12_641, 43_044)}

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def val2014():
    if not COHORT.is_file():
        pytest.skip(f"cohort parquet not found: {COHORT}")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    raw_cols = pd.read_json(config.models_dir() / config.FEATURE_CONFIG_FILE, typ="series")[
        config.FEATURE_CONFIG_RAW_KEY]
    df = pd.read_parquet(COHORT, columns=["source_row", "issue_d", "loan_status", *raw_cols],
                         filters=[("issue_d", "in", [f"{m}-2014" for m in months])])
    if "source_row" in df.columns:
        df = df.set_index("source_row")
    df = df.sort_index()
    assert len(df) == N_VAL and df.index.is_unique
    assert (pd.to_datetime(df["issue_d"], format="%b-%Y").dt.year == 2014).all()
    y = df["loan_status"].astype(object).map(TARGET_MAP)
    assert y.notna().all()
    X = df.drop(columns=["loan_status"]).rename(columns={"issue_d": config.REFERENCE_DATE_FIELD})
    return X, y.to_numpy(dtype=np.int8)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_full_validation_2014_reproduces_frozen_tp_fp(predictors, val2014, model_id):
    X, y = val2014
    out = predictors[model_id].predict_batch(X, chunksize=50_000)
    assert out.index.equals(X.index)
    flag = out["flag"].to_numpy()
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    assert (tp, fp) == EXPECTED_TP_FP[model_id]
    assert np.isfinite(out["pd_calibrated"]).all()
    notes = out.attrs["notes"]
    assert [n["value"] for n in notes if n["column"] == "home_ownership"] == ["ANY"]