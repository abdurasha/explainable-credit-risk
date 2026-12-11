"""Verbatim copy of the inference-relevant code from notebooks/01_eda.ipynb.

Source cells (do NOT edit the logic below; it must stay identical to the notebook,
because the frozen artifact preprocessor_application_v1.joblib was pickled from it):
  - Cell 23 "Deterministic, statistics-free feature transforms":
        EMP_MAP, GRADE_MAP, SUBGRADE_MAP, NOMINAL_COLS,
        map_categorical, months_since, prepare_features
  - Cell 24 "Train-fitted preprocessor (fit on Train ONLY)":
        class CreditPreprocessor (fit is kept only so the class is identical;
        inference code must call transform only)

Excluded on purpose: notebook data checks, smoke tests, building / fitting /
transforming Train-Val-Test, prints, and every reference to notebook DataFrames.
The imports below are the ones the copied code relies on (in the notebook they
came from earlier cells: numpy, pandas, hashlib; sklearn from Cell 24 itself).
"""
import hashlib

import numpy as np
import pandas as pd

from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------- Cell 23 (verbatim)
EMP_MAP = {"< 1 year": 0, "1 year": 1, **{f"{i} years": i for i in range(2, 10)}, "10+ years": 10}
GRADE_MAP = {g: i + 1 for i, g in enumerate("ABCDEFG")}
SUBGRADE_MAP = {f"{g}{n}": i * 5 + n for i, g in enumerate("ABCDEFG") for n in range(1, 6)}
NOMINAL_COLS = ["home_ownership", "verification_status", "purpose", "initial_list_status"]

def map_categorical(s, mapping):
    """Map a categorical Series via its categories (fast). Unknown / missing -> NaN."""
    lut = np.array([mapping.get(str(c), np.nan) for c in s.cat.categories] + [np.nan], dtype="float32")
    return pd.Series(lut[s.cat.codes.to_numpy()], index=s.index)   # code -1 -> last slot (NaN)

def months_since(cat_dates, issue_dt_part):
    """Months between a 'Mon-YYYY' categorical date and the issue date."""
    parsed = pd.to_datetime(pd.Index(cat_dates.cat.categories.astype(str)), format="%b-%Y")
    ym = np.append(parsed.year * 12 + parsed.month, np.nan).astype("float64")
    start = ym[cat_dates.cat.codes.to_numpy()]
    end = (issue_dt_part.dt.year * 12 + issue_dt_part.dt.month).to_numpy()
    return pd.Series((end - start).astype("float32"), index=cat_dates.index)

def prepare_features(part, issue_dt_part, features):
    """Return a NEW frame with only `features`, deterministic transforms applied."""
    out = {}
    for c in features:
        s = part[c]
        if c == "emp_length":
            out[c] = map_categorical(s, EMP_MAP)
        elif c == "earliest_cr_line":
            out["credit_history_months"] = months_since(s, issue_dt_part)
        elif c == "dti":
            out[c] = s.where((s >= 0) & (s < 999)).astype("float32")
        elif c == "grade":
            out[c] = map_categorical(s, GRADE_MAP)
        elif c == "sub_grade":
            out[c] = map_categorical(s, SUBGRADE_MAP)
        elif c in NOMINAL_COLS:
            out[c] = s                                   # encoded later (Cell 24)
        else:
            out[c] = s.astype("float32")
    return pd.DataFrame(out, index=part.index)


# ---------------------------------------------------------------- Cell 24 (verbatim)
class CreditPreprocessor:
    """All statistics are learned in fit() on Train; transform() only applies them."""

    def __init__(self, nominal_cols, indicator_min_pct=1.0, clip_q=(0.005, 0.995),
                 log_skew=2.0, ohe_min_freq=0.001):
        self.nominal_cols = nominal_cols
        self.indicator_min_pct = indicator_min_pct
        self.clip_q = clip_q
        self.log_skew = log_skew
        self.ohe_min_freq = ohe_min_freq

    def _impute_log(self, Xn):
        Z = Xn.fillna(self.fill_).astype("float32")
        for c in self.log_cols_:
            Z[c] = np.log1p(Z[c])
        return Z

    def fit(self, X):
        self.nominal_ = [c for c in self.nominal_cols if c in X.columns]
        self.numeric_ = [c for c in X.columns if c not in self.nominal_]
        Xn = X[self.numeric_]

        # 1) Missing indicators: one per identical Train missingness pattern
        miss_pct = Xn.isna().mean() * 100
        groups = {}
        for c in miss_pct.index[miss_pct > self.indicator_min_pct]:
            key = hashlib.md5(np.packbits(Xn[c].isna().to_numpy()).tobytes()).hexdigest()
            groups.setdefault(key, []).append(c)
        self.indicator_groups_ = {
            (f"miss__{cols[0]}" if len(cols) == 1 else f"miss__block_{cols[0]}_{len(cols)}cols"): cols
            for cols in groups.values()}

        # 2) Fill values: max for "months since event" (missing = never), median otherwise
        self.fill_ = {c: float(Xn[c].max() if c.startswith("mths_since") else Xn[c].median())
                      for c in self.numeric_}
        assert not any(np.isnan(v) for v in self.fill_.values()), "All-NaN column in Train"

        # 3) log1p for non-negative, strongly right-skewed columns (decided on Train)
        mins, skews = Xn.min(), Xn.skew()
        self.log_cols_ = [c for c in self.numeric_ if mins[c] >= 0 and skews[c] > self.log_skew]

        # 4) Clipping bounds on imputed + logged Train values.
        #    Rare-event columns (p0.5 == p99.5) are NOT clipped: clipping would make them constant.
        Z = self._impute_log(Xn)
        self.lo_, self.hi_ = Z.quantile(self.clip_q[0]), Z.quantile(self.clip_q[1])
        degenerate = self.lo_ >= self.hi_
        self.unclipped_ = self.lo_.index[degenerate].tolist()
        self.lo_[degenerate], self.hi_[degenerate] = -np.inf, np.inf
        Z = Z.clip(self.lo_, self.hi_, axis=1)

        # 5) Scaler on clipped Train values
        self.scaler_ = StandardScaler().fit(Z.to_numpy())

        # 6) One-hot for nominal columns
        self.ohe_ = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=self.ohe_min_freq,
                                  sparse_output=False, dtype=np.float32)
        self.ohe_.fit(X[self.nominal_].astype(object))

        self.feature_names_ = (self.numeric_ + list(self.indicator_groups_)
                               + list(self.ohe_.get_feature_names_out(self.nominal_)))
        self.fitted_on_index_ = X.index.copy()
        return self

    def transform(self, X):
        Xn = X[self.numeric_]
        ind = np.column_stack([Xn[cols].isna().any(axis=1).to_numpy(np.float32)
                               for cols in self.indicator_groups_.values()])
        Z = self._impute_log(Xn).clip(self.lo_, self.hi_, axis=1)
        num = self.scaler_.transform(Z.to_numpy()).astype(np.float32)
        oh = self.ohe_.transform(X[self.nominal_].astype(object))
        out = np.hstack([num, ind, oh]).astype(np.float32, copy=False)
        return pd.DataFrame(out, index=X.index, columns=self.feature_names_)