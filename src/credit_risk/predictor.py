"""Frozen Scenario A predictor: one model per instance, one shared path for every call.

    validate -> build_features (shared 99-column matrix) -> raw PD
             -> Platt calibration, applied exactly once (float64)
             -> flag = pd_calibrated >= frozen threshold (thresholds_v1.json)

predict_one and predict_batch both go through _predict_frame, so a single
application and the same application inside a batch go through the same steps.
XGB A results are bit-identical whatever the batch size. LR A runs in float32
(its coef_ is float32, exactly as in the notebook), so BLAS rounding can move
its PD by ~1e-7 between batch sizes; this is not corrected on purpose.

Nothing here fits, refits, recalibrates or applies prior correction. The flag
is a validation-derived operating threshold (max-F1 on Validation 2014), not a
bank-approved business decision rule; no risk categories are defined here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Iterator, Mapping

import numpy as np
import pandas as pd
import xgboost as xgb

from . import artifacts, config
from .preprocessing import FeatureMatrix, build_features
from .validation import InputSchema, ValidatedInput, validate_frame, validate_records

BATCH_COLUMNS = ("pd_raw", "pd_calibrated", "threshold", "flag", "n_missing", "model_id")


@dataclass(frozen=True)
class PredictionResult:
    """Result for one application."""

    model_id: str
    display_name: str
    pd_raw: float                       # model probability before calibration
    pd_calibrated: float                # Platt-calibrated probability of default
    threshold: float                    # frozen operating threshold for this model
    flag: bool                          # pd_calibrated >= threshold
    n_missing: int                      # raw input fields that were null (imputed by the frozen preprocessor)
    missing_fields: tuple[str, ...]
    notes: tuple[dict[str, Any], ...]   # non-blocking remarks from validation
    extra_columns: tuple[str, ...]      # input fields that were ignored
    artifacts_sha256: Mapping[str, str] = field(repr=False, default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id, "display_name": self.display_name,
            "pd_raw": self.pd_raw, "pd_calibrated": self.pd_calibrated,
            "threshold": self.threshold, "flag": self.flag,
            "n_missing": self.n_missing, "missing_fields": list(self.missing_fields),
            "notes": list(self.notes), "extra_columns": list(self.extra_columns),
            "artifacts_sha256": dict(self.artifacts_sha256),
        }


class CreditRiskPredictor:
    """Loads and verifies every frozen artifact once, then scores applications."""

    def __init__(self, model_id: str = config.DEFAULT_MODEL_ID, *, check_versions: bool = True):
        spec = config.get_spec(model_id)
        if check_versions:
            artifacts.check_library_versions()
        feature_config = artifacts.load_feature_config()
        self._prep = artifacts.load_preprocessor(feature_config)
        self._schema = InputSchema.from_preprocessor(self._prep.preprocessor, self._prep.raw_features)
        self._model = artifacts.load_model(model_id, self._prep.output_columns)
        entry = artifacts.load_thresholds(model_id)
        self._threshold = float(entry["threshold"])
        self._spec = spec
        thresholds_path = config.models_dir() / config.THRESHOLDS_FILE
        self._sha256 = {
            **self._model.info["sha256"],
            config.PREPROCESSOR_FILE: config.EXPECTED_SHA256[config.PREPROCESSOR_FILE],
            config.FEATURE_CONFIG_FILE: config.EXPECTED_SHA256[config.FEATURE_CONFIG_FILE],
            config.THRESHOLDS_FILE: artifacts.sha256_file(thresholds_path),
        }

    # ----------------------------------------------------------- properties
    @property
    def model_id(self) -> str:
        return self._spec.model_id

    @property
    def display_name(self) -> str:
        return self._spec.display_name

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def required_columns(self) -> tuple[str, ...]:
        return (*self._schema.raw_features, config.REFERENCE_DATE_FIELD)

    @property
    def artifacts_sha256(self) -> dict[str, str]:
        return dict(self._sha256)

    # ------------------------------------------------------------ internals
    def _raw_proba(self, fm: FeatureMatrix) -> np.ndarray:
        if self._spec.kind == "xgboost":
            booster = self._model.model
            dm = xgb.DMatrix(fm.X, feature_names=booster.feature_names)
            p = booster.predict(dm, iteration_range=(0, self._model.n_trees_used))
        else:
            p = self._model.model.predict_proba(fm.X)[:, 1]
        return np.asarray(p, dtype=np.float64)

    def _calibrate(self, p_raw: np.ndarray) -> np.ndarray:
        """Platt, once: calibrator(logit(clip(p_raw, eps, 1 - eps))). No prior correction."""
        eps = config.PLATT_LOGIT_EPS
        p = np.clip(np.asarray(p_raw, dtype=np.float64), eps, 1 - eps)
        z = np.log(p / (1 - p))
        return np.asarray(self._model.calibrator.predict_proba(z.reshape(-1, 1))[:, 1], dtype=np.float64)

    def _predict_frame(self, df: pd.DataFrame) -> tuple[ValidatedInput, pd.DataFrame]:
        """The single scoring path used by predict_one and predict_batch."""
        validated = validate_frame(df, self._schema)
        fm = build_features(validated, self._schema, self._prep)
        p_raw = self._raw_proba(fm)
        p_cal = self._calibrate(p_raw)
        if not (np.isfinite(p_cal).all() and (p_cal >= 0).all() and (p_cal <= 1).all()):
            raise RuntimeError("calibrated PD outside [0, 1]")
        out = pd.DataFrame({
            "pd_raw": p_raw,
            "pd_calibrated": p_cal,
            "threshold": self._threshold,
            "flag": p_cal >= self._threshold,
            "n_missing": validated.n_missing,
            "model_id": self.model_id,
        }, index=fm.index)
        return validated, out

    # ----------------------------------------------------------- public API
    def predict_one(self, record: Mapping[str, Any]) -> PredictionResult:
        """Score one application given as a mapping of field name -> value (None for missing)."""
        if not isinstance(record, Mapping):
            raise TypeError("record must be a mapping (field name -> value)")
        df = pd.DataFrame.from_records([dict(record)])
        validated, out = self._predict_frame(df)
        row = out.iloc[0]
        mask = validated.missing_mask.iloc[0]
        return PredictionResult(
            model_id=self.model_id, display_name=self.display_name,
            pd_raw=float(row["pd_raw"]), pd_calibrated=float(row["pd_calibrated"]),
            threshold=self._threshold, flag=bool(row["flag"]),
            n_missing=int(row["n_missing"]), missing_fields=tuple(mask.index[mask.to_numpy()]),
            notes=tuple(validated.notes), extra_columns=validated.extra_columns,
            artifacts_sha256=dict(self._sha256),
        )

    def predict_batch(self, data: pd.DataFrame | str | Path | IO[str], *, chunksize: int = 50_000,
                      csv_kwargs: Mapping[str, Any] | None = None) -> pd.DataFrame:
        """Score many applications (DataFrame, CSV path or open CSV file), in chunks of `chunksize` rows.

        Returns one row per input row, same index, columns BATCH_COLUMNS.
        result.attrs holds model_id, threshold, artifacts_sha256, notes and extra_columns.
        Any invalid row stops the run with InputValidationError (nothing is scored silently).
        """
        if chunksize < 1:
            raise ValueError("chunksize must be >= 1")
        parts, notes, extra = [], [], set()
        for chunk in self._chunks(data, chunksize, csv_kwargs or {}):
            validated, out = self._predict_frame(chunk)
            parts.append(out)
            notes.extend(validated.notes)
            extra.update(validated.extra_columns)
        if not parts:
            raise ValueError("input has no rows")
        result = pd.concat(parts)
        if not result.index.is_unique:
            raise ValueError("duplicate row index across chunks")
        result.attrs = {"model_id": self.model_id, "threshold": self._threshold,
                        "artifacts_sha256": dict(self._sha256), "notes": notes,
                        "extra_columns": sorted(extra)}
        return result

    @staticmethod
    def _chunks(data: pd.DataFrame | str | Path | IO[str], chunksize: int,
                csv_kwargs: Mapping[str, Any]) -> Iterator[pd.DataFrame]:
        if isinstance(data, pd.DataFrame):
            for start in range(0, len(data), chunksize):
                yield data.iloc[start:start + chunksize]
        elif isinstance(data, (str, Path)) or hasattr(data, "read"):
            with pd.read_csv(data, chunksize=chunksize, **csv_kwargs) as reader:
                yield from reader
        else:
            raise TypeError("data must be a pandas DataFrame, a CSV path or an open CSV file")


def load_predictor(model_id: str = config.DEFAULT_MODEL_ID, **kwargs: Any) -> CreditRiskPredictor:
    """Convenience constructor: load_predictor('xgb_a') or load_predictor('lr_a')."""
    return CreditRiskPredictor(model_id, **kwargs)