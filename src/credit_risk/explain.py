"""Local SHAP explanations for the frozen XGB A model (TASK 11.1).

Method: XGBoost's native, exact path-dependent TreeSHAP
    booster.predict(DMatrix(X), pred_contribs=True, iteration_range=(0, 636))
on the SAME 99-column matrix the predictor scores (validation -> build_features
with the dtype anchor). No background data set is needed, so no data split
(in particular Test 2015) is involved.

Output spaces
-------------
* raw margin: phi_raw (99 values) + bias_raw add up to the XGB margin, i.e. the
  log-odds of the RAW model probability. That probability is not a PD (the model
  was trained with scale_pos_weight), so raw values are not shown as PD effects.
* calibrated log-odds: Platt is affine in log-odds,
      logit(pd_calibrated) = a * logit(p_raw) + b,   logit(p_raw) = margin,
  hence  phi_cal = a * phi_raw  and  bias_cal = a * bias_raw + b  add up to
  logit(pd_calibrated). This is an exact rescaling, not an approximation.

Individual contributions are contributions to the calibrated LOG-ODDS of
default. They are NOT additive percentage-point changes in PD (the sigmoid is
non-linear), and they describe the model, not causes of default.

The PD reported with an explanation is the predictor's own pd_calibrated; it is
never reconstructed from SHAP values. Every row is checked:
  * path check: sigmoid(sum(phi_raw) + bias_raw) must equal the scored p_raw
    (|diff| < 1e-5), otherwise ExplanationError (wrong matrix or tree count);
  * mapping status:
      "exact"             |sum(phi_cal) + bias_cal - logit(pd_cal)| < 1e-5
      "clipped"           p_raw was clipped to [1e-9, 1 - 1e-9] before Platt
      "float32_precision" not clipped, but the float32 raw probability lost
                          precision (only possible for margins above ~+5.5)
    Only "exact" rows have mapping_exact = True.

Nothing here fits, refits, recalibrates or changes thresholds. Existing modules
are reused unchanged: ExplainingPredictor subclasses CreditRiskPredictor and
overrides none of its methods.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
import xgboost as xgb

from . import config
from .predictor import CreditRiskPredictor
from .preprocessing import build_features

ADDITIVITY_TOL = 1e-5          # |sum(phi_cal) + bias_cal - logit(pd_calibrated)|
PATH_CONSISTENCY_TOL = 1e-5    # |sigmoid(sum(phi_raw) + bias_raw) - p_raw|
SPACES = ("calibrated_log_odds", "raw_margin")
_REQUIRED_INTERNALS = ("_predict_frame", "_schema", "_prep", "_model", "_spec")


class ExplanationError(RuntimeError):
    """The SHAP values do not belong to the prediction they are meant to explain."""


@dataclass(frozen=True)
class ShapExplanation:
    """SHAP explanation of n applications (n = 1 for explain_one)."""

    model_id: str
    feature_names: tuple[str, ...]        # 99 model columns, frozen order
    index: pd.Index                       # input row labels
    phi_raw: np.ndarray                   # (n, 99) raw-margin TreeSHAP values
    bias_raw: np.ndarray                  # (n,) expected margin (hessian-cover weighted)
    phi_cal: np.ndarray                   # (n, 99) = a * phi_raw
    bias_cal: np.ndarray                  # (n,) = a * bias_raw + b
    calibration_slope: float              # a
    calibration_intercept: float          # b
    predictions: pd.DataFrame             # predictor output: pd_raw, pd_calibrated, threshold, flag, ...
    logit_pd_calibrated: np.ndarray       # (n,)
    additivity_residual: np.ndarray       # (n,) sum(phi_cal) + bias_cal - logit_pd_calibrated
    raw_probability_clipped: np.ndarray   # (n,) bool
    mapping_exact: np.ndarray             # (n,) bool
    mapping_status: np.ndarray            # (n,) "exact" | "clipped" | "float32_precision"
    notes: tuple[dict[str, Any], ...]     # validation notes

    def __len__(self) -> int:
        return len(self.index)

    def contributions(self, space: str = "calibrated_log_odds") -> pd.DataFrame:
        """n x (99 features + 'bias') in the chosen space; rows sum to the space's total."""
        if space == "calibrated_log_odds":
            phi, bias = self.phi_cal, self.bias_cal
        elif space == "raw_margin":
            phi, bias = self.phi_raw, self.bias_raw
        else:
            raise ValueError(f"space must be one of {SPACES}")
        out = pd.DataFrame(phi, index=self.index, columns=list(self.feature_names))
        out["bias"] = bias
        return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return np.log(p / (1 - p))


class ExplainingPredictor(CreditRiskPredictor):
    """CreditRiskPredictor (unchanged) plus local TreeSHAP explanations for XGB A."""

    def __init__(self, model_id: str = config.DEFAULT_MODEL_ID, *, check_versions: bool = True):
        if model_id != "xgb_a":
            raise ValueError("SHAP explanations are implemented for 'xgb_a' only (LR A is out of scope)")
        super().__init__(model_id, check_versions=check_versions)
        missing = [name for name in _REQUIRED_INTERNALS if not hasattr(self, name)]
        if missing:
            raise ExplanationError(f"CreditRiskPredictor internals changed; missing {missing}")
        if self._spec.kind != "xgboost" or not isinstance(self._model.model, xgb.Booster):
            raise ExplanationError("expected the frozen XGBoost Booster")
        if self._model.n_trees_used != config.XGB_BEST_ITERATION + 1:
            raise ExplanationError(f"unexpected tree count {self._model.n_trees_used}")
        cal = self._model.calibrator
        self._slope = float(cal.coef_[0, 0])
        self._intercept = float(cal.intercept_[0])

    # ----------------------------------------------------------- public API
    def explain_one(self, record: Mapping[str, Any]) -> ShapExplanation:
        """Explain one application (mapping field -> value, None for missing)."""
        if not isinstance(record, Mapping):
            raise TypeError("record must be a mapping (field name -> value)")
        return self._explain_frame(pd.DataFrame.from_records([dict(record)]))

    def explain_batch(self, data: pd.DataFrame, *, chunksize: int = 1_000,
                      max_rows: int = 10_000) -> ShapExplanation:
        """Explain a small batch (DataFrame), in chunks; refuses more than max_rows rows."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if chunksize < 1:
            raise ValueError("chunksize must be >= 1")
        if len(data) > max_rows:
            raise ValueError(f"{len(data)} rows > max_rows={max_rows}; explain smaller batches")
        parts = [self._explain_frame(data.iloc[s:s + chunksize]) for s in range(0, len(data), chunksize)]
        if not parts:
            raise ValueError("input has no rows")
        return parts[0] if len(parts) == 1 else _concat(parts)

    # ------------------------------------------------------------ internals
    def _explain_frame(self, df: pd.DataFrame) -> ShapExplanation:
        # 1) the predictor's own path: validate -> features (dtype anchor) -> raw p -> Platt once -> flag
        validated, predictions = self._predict_frame(df)
        # 2) the same matrix, from the same function and the same validated input
        fm = build_features(validated, self._schema, self._prep)
        if not fm.index.equals(predictions.index):
            raise ExplanationError("feature rows are not aligned with the predictions")
        # 3) exact TreeSHAP on the frozen 636 trees
        booster = self._model.model
        dm = xgb.DMatrix(fm.X, feature_names=booster.feature_names)
        contribs = booster.predict(dm, pred_contribs=True,
                                   iteration_range=(0, self._model.n_trees_used))
        del dm
        contribs = np.asarray(contribs, dtype=np.float64)
        if contribs.shape != (len(fm.index), len(fm.columns) + 1):
            raise ExplanationError(f"unexpected contribution shape {contribs.shape}")
        phi_raw, bias_raw = contribs[:, :-1], contribs[:, -1]

        # 4) path check: these SHAP values must reproduce the scored raw probability
        p_raw = predictions["pd_raw"].to_numpy(dtype=np.float64)
        margin = phi_raw.sum(axis=1) + bias_raw
        path_diff = np.abs(1.0 / (1.0 + np.exp(-margin)) - p_raw)
        if not (path_diff < PATH_CONSISTENCY_TOL).all():
            raise ExplanationError(f"SHAP margin does not reproduce p_raw (max diff {path_diff.max():.2e})")

        # 5) Platt in log-odds: exact affine rescaling
        a, b = self._slope, self._intercept
        phi_cal = a * phi_raw
        bias_cal = a * bias_raw + b
        logit_pd = _logit(predictions["pd_calibrated"].to_numpy(dtype=np.float64))
        residual = phi_cal.sum(axis=1) + bias_cal - logit_pd
        eps = config.PLATT_LOGIT_EPS
        clipped = (p_raw <= eps) | (p_raw >= 1 - eps)
        within = np.abs(residual) < ADDITIVITY_TOL
        status = np.where(clipped, "clipped", np.where(within, "exact", "float32_precision"))
        return ShapExplanation(
            model_id=self.model_id, feature_names=tuple(fm.columns), index=fm.index,
            phi_raw=phi_raw, bias_raw=bias_raw, phi_cal=phi_cal, bias_cal=bias_cal,
            calibration_slope=a, calibration_intercept=b, predictions=predictions,
            logit_pd_calibrated=logit_pd, additivity_residual=residual,
            raw_probability_clipped=clipped, mapping_exact=(~clipped) & within,
            mapping_status=status, notes=tuple(validated.notes),
        )


def _concat(parts: list[ShapExplanation]) -> ShapExplanation:
    first = parts[0]
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])
    index = first.index.append([p.index for p in parts[1:]])
    if not index.is_unique:
        raise ValueError("duplicate row index across chunks")
    return ShapExplanation(
        model_id=first.model_id, feature_names=first.feature_names, index=index,
        phi_raw=cat("phi_raw"), bias_raw=cat("bias_raw"), phi_cal=cat("phi_cal"), bias_cal=cat("bias_cal"),
        calibration_slope=first.calibration_slope, calibration_intercept=first.calibration_intercept,
        predictions=pd.concat([p.predictions for p in parts]),
        logit_pd_calibrated=cat("logit_pd_calibrated"), additivity_residual=cat("additivity_residual"),
        raw_probability_clipped=cat("raw_probability_clipped"), mapping_exact=cat("mapping_exact"),
        mapping_status=cat("mapping_status"), notes=tuple(n for p in parts for n in p.notes),
    )