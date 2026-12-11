"""credit_risk: frozen inference pipeline for the LendingClub credit risk project.

Scenario A (application-time features), two frozen models behind one shared
preprocessing path:
    - "xgb_a": XGBoost + Platt calibrator (primary)
    - "lr_a":  Logistic Regression + Platt calibrator (comparison)

Importing this package is cheap: no artifacts are loaded and no heavy libraries
are imported until a predictor is requested. Inference never fits, refits,
recalibrates or applies prior correction.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

# Public names provided by later steps (Step 5: predictor.py). Resolved lazily so
# that this file does not need to change when those modules are added.
_LAZY_EXPORTS = {
    "CreditRiskPredictor": "credit_risk.predictor",
    "PredictionResult": "credit_risk.predictor",
    "load_predictor": "credit_risk.predictor",
}

__all__ = ["__version__", *_LAZY_EXPORTS]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'credit_risk' has no attribute {name!r}")
    return getattr(import_module(module_name), name)