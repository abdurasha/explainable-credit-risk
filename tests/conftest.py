"""Shared fixtures for the TASK 10 inference tests.

Artifacts are loaded once per test session (read-only). Tests never write into
models/ or tests/fixtures/; temporary files go to pytest's tmp_path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from credit_risk import artifacts, config, legacy
from credit_risk.predictor import CreditRiskPredictor
from credit_risk.validation import InputSchema

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN_CSV = FIXTURES / "golden_val2014.csv"
MODEL_IDS = ("xgb_a", "lr_a")


@pytest.fixture(scope="session")
def feature_config() -> dict:
    return artifacts.load_feature_config()


@pytest.fixture(scope="session")
def prep_bundle(feature_config) -> artifacts.PreprocessorBundle:
    return artifacts.load_preprocessor(feature_config)


@pytest.fixture(scope="session")
def schema(prep_bundle) -> InputSchema:
    return InputSchema.from_preprocessor(prep_bundle.preprocessor, prep_bundle.raw_features)


@pytest.fixture(scope="session")
def predictors() -> dict[str, CreditRiskPredictor]:
    return {m: CreditRiskPredictor(m) for m in MODEL_IDS}


@pytest.fixture(scope="session")
def golden() -> pd.DataFrame:
    """Golden fixture (Step 3b): raw inputs + PDs computed by the original notebook code."""
    if not GOLDEN_CSV.is_file():
        pytest.fail(f"golden fixture missing: {GOLDEN_CSV}")
    return pd.read_csv(GOLDEN_CSV).set_index("source_row")


@pytest.fixture(scope="session")
def golden_input(golden) -> pd.DataFrame:
    """Golden rows as predictor input: issue_d (training-time proxy) supplied as reference_date."""
    pd_cols = [c for c in golden.columns if c.startswith("pd_")]
    return golden.drop(columns=pd_cols).rename(columns={"issue_d": config.REFERENCE_DATE_FIELD})


def as_record(row: pd.Series) -> dict:
    """One input row as a plain dict, None for missing values (how an app would send it)."""
    return {k: (None if pd.isna(v) else v) for k, v in row.items()}


@pytest.fixture
def forbid_fit(monkeypatch):
    """Any fit / fit_transform / partial_fit / xgb.train call fails the test."""
    def _forbidden(*args, **kwargs):
        raise AssertionError("fit/train called during inference")

    prep_cls = legacy.CreditPreprocessor
    monkeypatch.setattr(prep_cls, "fit", _forbidden)
    monkeypatch.setattr(LogisticRegression, "fit", _forbidden)
    monkeypatch.setattr(xgb, "train", _forbidden)
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    for cls in (OneHotEncoder, StandardScaler):
        for name in ("fit", "fit_transform", "partial_fit"):
            if hasattr(cls, name):
                monkeypatch.setattr(cls, name, _forbidden)
    return _forbidden