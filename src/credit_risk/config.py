"""Static configuration of the frozen inference pipeline.

Only constants and small helpers: no I/O and no heavy imports at import time.
Every value here describes artifacts that already exist and were frozen in
TASK 01-09. Nothing in this module is tuned or derived from Test 2015.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# ---------------------------------------------------------------- paths
PACKAGE_DIR = Path(__file__).resolve().parent      # <root>/src/credit_risk
PROJECT_ROOT = PACKAGE_DIR.parents[1]              # <root> (src layout)

MODELS_DIR_ENV = "CREDIT_RISK_MODELS_DIR"          # optional override of the models folder


def models_dir() -> Path:
    """Folder with the frozen artifacts: $CREDIT_RISK_MODELS_DIR or <root>/models."""
    override = os.environ.get(MODELS_DIR_ENV)
    return Path(override).expanduser().resolve() if override else PROJECT_ROOT / "models"


# ------------------------------------------------------------ artifacts
PREPROCESSOR_FILE = "preprocessor_application_v1.joblib"
FEATURE_CONFIG_FILE = "feature_config_v1.json"
THRESHOLDS_FILE = "thresholds_v1.json"             # created in Step 3 (exclusive mode "x")

# SHA-256 of the frozen artifacts (verified against the backup in Cell 77 and
# recorded in reports/final_test_2015.md). A mismatch means "not the frozen
# artifact" and must stop inference.
EXPECTED_SHA256: dict[str, str] = {
    "lr_application_v1.joblib": "77abd303ea2d64c9d85bb97b6aa3a8b3e4b6934ae16fd30d66312a933c2cdbac",
    "xgb_application_v1.json": "ba3d198f872d7f42c34c49114d853ae90fac58a004bfc01d09b4b63683e89743",
    "xgb_application_v1_meta.joblib": "54de475999e0e1a4f5330ca8c31e055866fb09668b7c07b91c36b9c8b5c4e133",
    "calibrator_platt_lr_application_v1.joblib": "089e35075d1f10ad6516d4fb41db43e25510ca3b0cca8112bd3454d67ec43e15",
    "calibrator_platt_xgb_application_v1.joblib": "1866e0b7ddaef24b2fa3de53ba3d5b3e724af89b6d5907f2759244dfe72e11f5",
    "preprocessor_application_v1.joblib": "69c82b3e5458c85a1c9f5dc47bf4e137e8fe510b6d14b48994724a1f8f7f3e19",
    "feature_config_v1.json": "bc36b937e55ea6489a7ebdb1c4d282c313e8fc7257b67ceb3a59d211a3b24227",
}

# Library versions the pickles were written with (feature_config / meta "versions").
EXPECTED_VERSIONS: dict[str, str] = {
    "pandas": "3.1.2",
    "numpy": "2.5.5",
    "pyarrow": "26.0.1",
    "scikit-learn": "1.9.1",
    "xgboost": "3.4.1",
    "joblib": "1.6.0",
}

# ------------------------------------------------------- feature schema
# The authoritative lists live in feature_config_v1.json
# ("features_A_raw", "columns_A"); these counts are only sanity checks.
FEATURE_CONFIG_RAW_KEY = "features_A_raw"
FEATURE_CONFIG_COLUMNS_KEY = "columns_A"
N_RAW_FEATURES = 62        # 57 numeric + emp_length, earliest_cr_line, home_ownership, verification_status, purpose
N_MODEL_FEATURES = 99      # 59 numeric + 19 missing indicators + 21 one-hot, in this exact order

# Mandatory extra input field (decision D3). credit_history_months is computed
# relative to this date. During training the issue date `issue_d` was used as a
# training-time proxy; it is not necessarily the actual application date.
# Today's date is never substituted silently.
REFERENCE_DATE_FIELD = "reference_date"

# --------------------------------------------------------------- models
ModelKind = Literal["xgboost", "sklearn_logreg"]


@dataclass(frozen=True)
class ModelSpec:
    """Files of one frozen model; behaviour lives in predictor.py (Step 5)."""

    model_id: str
    display_name: str
    kind: ModelKind
    model_file: str
    calibrator_file: str
    meta_file: str | None = None          # XGBoost only (best_iteration, feature_names)


MODEL_SPECS: dict[str, ModelSpec] = {
    "xgb_a": ModelSpec(
        model_id="xgb_a",
        display_name="XGBoost, Scenario A + Platt",
        kind="xgboost",
        model_file="xgb_application_v1.json",
        meta_file="xgb_application_v1_meta.joblib",
        calibrator_file="calibrator_platt_xgb_application_v1.joblib",
    ),
    "lr_a": ModelSpec(
        model_id="lr_a",
        display_name="Logistic Regression, Scenario A + Platt",
        kind="sklearn_logreg",
        model_file="lr_application_v1.joblib",
        calibrator_file="calibrator_platt_lr_application_v1.joblib",
    ),
}
DEFAULT_MODEL_ID = "xgb_a"

XGB_BEST_ITERATION = 635   # cross-checked against xgb meta; trees used = best_iteration + 1

# Platt input = logit(clip(p_raw, eps, 1 - eps)), float64, applied exactly once.
PLATT_LOGIT_EPS = 1e-9


def get_spec(model_id: str) -> ModelSpec:
    """Return the ModelSpec for 'xgb_a' or 'lr_a'; anything else is an error."""
    try:
        return MODEL_SPECS[model_id]
    except KeyError:
        raise ValueError(f"Unknown model_id {model_id!r}; expected one of {sorted(MODEL_SPECS)}") from None