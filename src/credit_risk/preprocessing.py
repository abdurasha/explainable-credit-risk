"""The one shared preprocessing path: validated input -> 99-column float32 matrix.

Both models (XGB A and LR A) receive exactly this matrix. The steps are the
notebook's own (legacy.py = Cell 23 / Cell 24, verbatim):

  1. restore the dtypes the notebook's cohort data had when the preprocessor
     was fitted: the 57 numeric features as float32 (parquet type "float"),
     the 5 text features as pandas "category";
  2. legacy.prepare_features(raw, reference_date, raw_features)
     (reference_date takes the place of issue_d, the training-time proxy);
  3. preprocessor.transform(...)  - transform only, never fit / fit_transform;
  4. check the 99 columns are exactly the frozen order and every value is finite.

Why there is a "dtype anchor" row (step 3)
------------------------------------------
CreditPreprocessor.transform clips with float64 bounds (lo_, hi_). pandas
keeps a float32 column as float32 when nothing in it is clipped, and turns it
into float64 when a value is replaced by a bound that float32 cannot hold.
If ANY column becomes float64, the scaler runs in float64 for the whole
matrix; otherwise it runs in float32. So the same applicant gets slightly
different scaled values depending on what else is in the batch, and XGB split
thresholds turn those differences into PD changes of several points.

Training, Validation 2014 and Test 2015 were transformed in large batches,
which always contain clipped values, i.e. always the float64 path. To make
every call (one row or many) take that same path, one synthetic row whose
anchor column is far above its clipping bound is appended before transform
and removed right after. transform works row by row (imputation, log1p,
clipping, scaling and one-hot are per value), so the extra row changes no
other row's values; it only fixes the dtype path. legacy.py is not changed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, legacy
from .artifacts import PreprocessorBundle
from .validation import InputSchema, ValidatedInput


class FeatureOrderError(RuntimeError):
    """The transformed matrix does not have the frozen 99-feature layout."""


@dataclass(frozen=True)
class FeatureMatrix:
    X: np.ndarray                 # float32, C-contiguous, shape (n_rows, 99)
    index: pd.Index               # row labels of the input, in input order
    columns: tuple[str, ...]      # frozen output column order


def to_legacy_frame(validated: ValidatedInput, schema: InputSchema) -> pd.DataFrame:
    """Give the validated raw features the dtypes prepare_features was written for."""
    raw = validated.raw
    out = {}
    for col in schema.raw_features:
        s = raw[col]
        out[col] = s.astype("float32") if col in schema.numeric else s.astype("category")
    return pd.DataFrame(out, index=raw.index)


def _anchor_column(preprocessor) -> tuple[str, np.float32]:
    """A clipped numeric column whose upper bound float32 cannot represent, and a value above it."""
    value = np.float32(np.finfo(np.float32).max)
    for col in preprocessor.numeric_:
        hi = float(preprocessor.hi_[col])
        if col in preprocessor.unclipped_ or not np.isfinite(hi) or float(np.float32(hi)) == hi:
            continue
        after_log = float(np.log1p(np.float64(value))) if col in preprocessor.log_cols_ else float(value)
        if after_log > hi:
            return col, value
    raise FeatureOrderError("no anchor column found: cannot pin the float64 transform path")


def _transform_float64_path(preprocessor, prepared: pd.DataFrame) -> pd.DataFrame:
    """preprocessor.transform on `prepared` plus one anchor row (removed again), see module docstring."""
    col, value = _anchor_column(preprocessor)
    anchor = prepared.iloc[[0]].copy()
    anchor[col] = np.asarray([value], dtype=anchor[col].dtype)
    combined = pd.concat([prepared, anchor], ignore_index=True)
    if not combined.dtypes.equals(prepared.dtypes):
        raise FeatureOrderError("anchor row changed column dtypes")
    Xt = preprocessor.transform(combined)
    Xt = Xt.iloc[:-1]
    Xt.index = prepared.index
    return Xt


def build_features(validated: ValidatedInput, schema: InputSchema,
                   bundle: PreprocessorBundle) -> FeatureMatrix:
    """Validated input -> frozen 99-column matrix (transform only)."""
    raw_features = list(bundle.raw_features)
    if raw_features != list(schema.raw_features):
        raise FeatureOrderError("schema and preprocessor disagree on the raw feature order")
    expected = list(bundle.output_columns)
    if len(expected) != config.N_MODEL_FEATURES:
        raise FeatureOrderError(f"expected {config.N_MODEL_FEATURES} output columns, got {len(expected)}")

    raw = to_legacy_frame(validated, schema)
    prepared = legacy.prepare_features(raw, validated.reference_date, raw_features)
    Xt = _transform_float64_path(bundle.preprocessor, prepared)

    if not isinstance(Xt, pd.DataFrame):
        raise FeatureOrderError(f"transform returned {type(Xt).__name__}, expected DataFrame")
    if list(Xt.columns) != expected:
        raise FeatureOrderError("transformed columns differ from the frozen 99-feature order")
    if not Xt.index.equals(validated.raw.index):
        raise FeatureOrderError("transformed rows are not aligned with the input rows")
    X = np.ascontiguousarray(Xt.to_numpy(dtype=np.float32))
    if X.shape != (len(validated.raw), config.N_MODEL_FEATURES):
        raise FeatureOrderError(f"unexpected matrix shape {X.shape}")
    if not np.isfinite(X).all():
        raise FeatureOrderError("NaN or inf after preprocessing")
    return FeatureMatrix(X=X, index=validated.raw.index, columns=tuple(expected))