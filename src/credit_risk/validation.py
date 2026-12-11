"""Input validation for the Scenario A inference pipeline (no fitting, no imputation).

What is checked, and where each rule comes from:
  - All 62 raw features (feature_config "features_A_raw") must be present as
    columns, plus the mandatory ``reference_date`` (decision D3). Extra columns
    are ignored and reported.
  - Values may be null (decision D2): nulls are passed on unchanged so that the
    fitted preprocessor applies its own imputation and missing indicators.
    The number of null raw fields is returned per row.
  - Numeric features: numeric or null; never bool, text or +/-inf.
  - ``emp_length``: null or one of the keys of legacy.EMP_MAP (Cell 23).
    Any other text would silently become "missing", so it is rejected.
  - ``earliest_cr_line``: null or 'Mon-YYYY' (the format Cell 23 parses).
  - Nominal features use the categories of the fitted OneHotEncoder:
      * a feature WITH an infrequent bucket (home_ownership): known values pass;
        unknown values and nulls are accepted because the frozen encoder maps
        them to that bucket (this is how Val 2014 / Test 2015 were scored,
        e.g. 'ANY'). Each such row is reported in ``notes``.
      * a feature WITHOUT an infrequent bucket (verification_status, purpose):
        an unknown value or a null would become an all-zero one-hot vector that
        never occurred in training, so it is rejected.
  - ``reference_date``: required and non-null in every row. Accepted:
    datetime/date objects or text 'Mon-YYYY', 'YYYY-MM-DD', 'YYYY-MM'.
    Only year and month are used (as in Cell 23). It is never filled with
    today's date. Training used ``issue_d`` as a proxy for this date.

No business thresholds, no value ranges and no new imputation rules are added.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from . import config, legacy

_MON_YYYY = re.compile(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{4}$")
_REFERENCE_DATE_FORMATS = ("%b-%Y", "%Y-%m-%d", "%Y-%m")
_MAX_PROBLEMS = 50


class InputValidationError(ValueError):
    """Input cannot be scored. ``problems`` lists (row, column, value, reason)."""

    def __init__(self, problems: list[dict[str, Any]], n_total: int | None = None):
        self.problems = problems
        self.n_total = len(problems) if n_total is None else n_total
        shown = "\n".join(
            f"  row={p['row']!r} column={p['column']!r} value={p['value']!r}: {p['reason']}"
            for p in problems[:10]
        )
        more = f"\n  ... {self.n_total - 10} more" if self.n_total > 10 else ""
        super().__init__(f"{self.n_total} input problem(s):\n{shown}{more}")


@dataclass(frozen=True)
class InputSchema:
    """What a valid input looks like, derived only from frozen artifacts."""

    raw_features: tuple[str, ...]
    numeric: tuple[str, ...]
    emp_length_values: frozenset[str]
    nominal_known: Mapping[str, frozenset[str]]
    nominal_with_infrequent: frozenset[str]

    @classmethod
    def from_preprocessor(cls, preprocessor: Any, raw_features: Iterable[str]) -> "InputSchema":
        raw = tuple(raw_features)
        ohe = preprocessor.ohe_
        nominal = tuple(preprocessor.nominal_)
        infrequent = getattr(ohe, "infrequent_categories_", [None] * len(nominal))
        known = {c: frozenset(str(v) for v in cats) for c, cats in zip(nominal, ohe.categories_)}
        with_bucket = frozenset(
            c for c, inf in zip(nominal, infrequent)
            if inf is not None and ohe.handle_unknown == "infrequent_if_exist"
        )
        special = {"emp_length", "earliest_cr_line", *nominal}
        numeric = tuple(c for c in raw if c not in special)
        if len(raw) != config.N_RAW_FEATURES or not set(nominal) <= set(raw):
            raise ValueError("schema does not match the frozen feature configuration")
        return cls(raw, numeric, frozenset(legacy.EMP_MAP), known, with_bucket)


@dataclass(frozen=True)
class ValidatedInput:
    """Validated rows, ready for the shared preprocessing path."""

    raw: pd.DataFrame                 # the 62 raw features, frozen order, nulls kept
    reference_date: pd.Series         # datetime64, one per row, never null
    missing_mask: pd.DataFrame        # True where a raw feature is null
    extra_columns: tuple[str, ...]    # ignored input columns
    notes: list[dict[str, Any]] = field(default_factory=list)  # non-blocking remarks

    @property
    def n_missing(self) -> np.ndarray:
        return self.missing_mask.sum(axis=1).to_numpy(dtype=np.int64)


# ------------------------------------------------------------------ helpers
class _Problems:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.total = 0

    def add(self, rows: pd.Index, column: str | None, values: Iterable[Any] | None, reason: str) -> None:
        values = list(values) if values is not None else [None] * len(rows)
        for r, v in zip(rows, values):
            self.total += 1
            if len(self.items) < _MAX_PROBLEMS:
                self.items.append({"row": r, "column": column, "value": v, "reason": reason})

    def raise_if_any(self) -> None:
        if self.total:
            raise InputValidationError(self.items, self.total)


def _as_object(s: pd.Series) -> pd.Series:
    """Plain object Series with np.nan for every null (works for category / string dtypes)."""
    out = s.astype(object)
    return out.where(out.notna(), np.nan)


def _numeric(s: pd.Series, col: str, problems: _Problems) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        problems.add(s.index[s.notna()], col, s[s.notna()], "boolean is not a numeric value")
        return pd.Series(np.nan, index=s.index, dtype="float64")
    if pd.api.types.is_numeric_dtype(s):
        out = s.astype("float64")
    else:
        obj = _as_object(s)
        is_bool = obj.map(lambda v: isinstance(v, (bool, np.bool_)))
        out = pd.to_numeric(obj.where(~is_bool, np.nan), errors="coerce").astype("float64")
        bad = obj.notna() & (out.isna() | is_bool)
        if bad.any():
            problems.add(s.index[bad], col, obj[bad], "not a number")
    inf = np.isinf(out.to_numpy())
    if inf.any():
        problems.add(s.index[inf], col, out[inf], "infinite value")
    return out


def _text(s: pd.Series, col: str, problems: _Problems) -> pd.Series:
    obj = _as_object(s)
    not_str = obj.notna() & ~obj.map(lambda v: isinstance(v, str))
    if not_str.any():
        problems.add(s.index[not_str], col, obj[not_str], "expected text")
    return obj


def _reference_date(s: pd.Series, problems: _Problems) -> pd.Series:
    col = config.REFERENCE_DATE_FIELD
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        problems.add(s.index, col, s, "timezone-aware dates are not supported")
        return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if pd.api.types.is_datetime64_dtype(s):
        out = s.astype("datetime64[ns]")
    else:
        obj = _as_object(s)
        out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
        is_str = obj.map(lambda v: isinstance(v, str))
        for fmt in _REFERENCE_DATE_FORMATS:
            todo = is_str & out.isna()
            if todo.any():
                out[todo] = pd.to_datetime(obj[todo], format=fmt, errors="coerce")
        is_date = obj.map(lambda v: isinstance(v, (_dt.date, np.datetime64)))
        if is_date.any():
            out[is_date] = pd.to_datetime(obj[is_date], errors="coerce")
        bad = obj.notna() & out.isna()
        if bad.any():
            problems.add(s.index[bad], col, obj[bad],
                         "unreadable date (use 'Mon-YYYY', 'YYYY-MM-DD', 'YYYY-MM' or a date object)")
    null = s.isna()
    if null.any():
        problems.add(s.index[null], col, None, "reference_date is required (it is never filled automatically)")
    return out


# ------------------------------------------------------------------ public API
def validate_frame(df: pd.DataFrame, schema: InputSchema) -> ValidatedInput:
    """Check a batch of applications. Raises InputValidationError listing every problem found."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame, got {type(df).__name__}")
    problems = _Problems()
    if len(df) == 0:
        problems.add(pd.Index([None]), None, None, "input has no rows")
    if not df.index.is_unique:
        dup = df.index[df.index.duplicated()].unique()
        problems.add(dup, None, None, "duplicate row index")
    if not df.columns.is_unique:
        dup = df.columns[df.columns.duplicated()].unique()
        problems.add(pd.Index([None] * len(dup)), None, list(dup), "duplicate column name")
    required = list(schema.raw_features) + [config.REFERENCE_DATE_FIELD]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        problems.add(pd.Index([None] * len(missing_cols)), None, missing_cols, "required column is missing")
    problems.raise_if_any()

    out: dict[str, pd.Series] = {}
    notes: list[dict[str, Any]] = []
    for col in schema.raw_features:
        s = df[col]
        if col in schema.numeric:
            out[col] = _numeric(s, col, problems)
            continue
        obj = _text(s, col, problems)
        present = obj.notna()
        if col == "emp_length":
            bad = present & ~obj.isin(schema.emp_length_values)
            if bad.any():
                problems.add(s.index[bad], col, obj[bad],
                             f"unknown value; allowed: {sorted(schema.emp_length_values)} or null")
        elif col == "earliest_cr_line":
            bad = present & ~obj.map(lambda v: isinstance(v, str) and bool(_MON_YYYY.match(v)))
            if bad.any():
                problems.add(s.index[bad], col, obj[bad], "expected 'Mon-YYYY' (e.g. 'Jan-2001') or null")
        else:
            known = schema.nominal_known[col]
            unknown = ~obj.isin(known)              # includes nulls
            if col in schema.nominal_with_infrequent:
                for r, v in zip(s.index[unknown], obj[unknown]):
                    notes.append({"row": r, "column": col, "value": None if pd.isna(v) else v,
                                  "note": "not a training category: mapped to the frozen encoder's "
                                          "infrequent bucket"})
            elif unknown.any():
                problems.add(s.index[unknown], col, obj[unknown],
                             f"unknown value or null; allowed: {sorted(known)}")
        out[col] = obj

    ref = _reference_date(df[config.REFERENCE_DATE_FIELD], problems)
    problems.raise_if_any()

    raw = pd.DataFrame(out, index=df.index)[list(schema.raw_features)]
    ecl = raw["earliest_cr_line"]
    has_ecl = ecl.notna()
    if has_ecl.any():
        ecl_dt = pd.to_datetime(ecl[has_ecl], format="%b-%Y")
        later = ecl_dt.dt.year * 12 + ecl_dt.dt.month > ref[has_ecl].dt.year * 12 + ref[has_ecl].dt.month
        for r in later.index[later]:
            notes.append({"row": r, "column": "earliest_cr_line", "value": ecl[r],
                          "note": "after reference_date: credit_history_months will be negative "
                                  "(passed through unchanged, as in training)"})
    extra = tuple(c for c in df.columns if c not in set(required))
    return ValidatedInput(raw=raw, reference_date=ref, missing_mask=raw.isna(),
                          extra_columns=extra, notes=notes)


def validate_records(records: Mapping[str, Any] | Iterable[Mapping[str, Any]],
                     schema: InputSchema) -> ValidatedInput:
    """Same checks for one application (a mapping) or a list of them."""
    if isinstance(records, Mapping):
        records = [records]
    records = list(records)
    if not all(isinstance(r, Mapping) for r in records):
        raise TypeError("records must be a mapping or an iterable of mappings")
    return validate_frame(pd.DataFrame.from_records(records), schema)