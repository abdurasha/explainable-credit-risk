"""Map the 99 model columns back to the raw application fields (TASK 11.2).

Each model column belongs to exactly ONE group, so summing SHAP values inside
groups keeps additivity: group contributions + bias still add up to the same
total (calibrated log-odds or raw margin) as the 99 column contributions.

Groups (66 for the frozen preprocessor A, ordered by their first model column):
  * "numeric"       one raw numeric field: its scaled column plus, if the field
                    has its OWN missing indicator (miss__<field>), that indicator.
                    A missing value acts through both columns (imputed value and
                    indicator), so they are reported together.
  * "derived"       credit_history_months, computed from earliest_cr_line and
                    reference_date (plus miss__ indicator if one exists; none in A).
  * "categorical"   all one-hot columns of one nominal field (home_ownership,
                    verification_status, purpose), incl. "infrequent_sklearn".
  * "missing_block" one block indicator (miss__block_<first>_<k>cols), set when
                    ANY field of the block is missing. It is kept as one group
                    (decision D8) and is NOT split over its member fields; the
                    member fields' own numeric columns stay in their own groups.

The map is read from the fitted preprocessor's attributes (numeric_,
indicator_groups_, nominal_, ohe_ feature names) and checked against the frozen
99-column order. Nothing is fitted or changed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import config
from .artifacts import PreprocessorBundle

if TYPE_CHECKING:
    from .explain import ShapExplanation

GROUP_KINDS = ("numeric", "derived", "categorical", "missing_block")
# Model columns that are not raw fields: column -> raw input fields it is computed from
DERIVED_COLUMNS = {"credit_history_months": ("earliest_cr_line", config.REFERENCE_DATE_FIELD)}


class FeatureMapError(RuntimeError):
    """The preprocessor's columns cannot be mapped consistently to raw fields."""


@dataclass(frozen=True)
class FeatureGroup:
    name: str                           # group id shown in outputs
    kind: str                           # one of GROUP_KINDS
    model_columns: tuple[str, ...]      # its model columns, in model order
    raw_fields: tuple[str, ...]         # input fields the group is computed from
    missing_indicator: str | None = None  # single-field indicator merged into a numeric/derived group


@dataclass(frozen=True)
class FeatureMap:
    columns: tuple[str, ...]            # 99 model columns, frozen order
    groups: tuple[FeatureGroup, ...]    # ordered by first model column
    _col_to_group: dict[str, str] = field(repr=False, compare=False, default_factory=dict)

    def __len__(self) -> int:
        return len(self.groups)

    @property
    def group_names(self) -> tuple[str, ...]:
        return tuple(g.name for g in self.groups)

    def group(self, name: str) -> FeatureGroup:
        for g in self.groups:
            if g.name == name:
                return g
        raise KeyError(name)

    def group_of(self, column: str) -> str:
        """Group name of one model column."""
        return self._col_to_group[column]

    def groups_for_field(self, raw_field: str) -> tuple[str, ...]:
        """All groups that use a raw input field (a block member appears in two)."""
        out = tuple(g.name for g in self.groups if raw_field in g.raw_fields)
        if not out:
            raise KeyError(raw_field)
        return out

    def aggregation_matrix(self) -> np.ndarray:
        """(99, n_groups) 0/1 matrix M: group values = column values @ M."""
        pos = {c: i for i, c in enumerate(self.columns)}
        m = np.zeros((len(self.columns), len(self.groups)), dtype=np.float64)
        for j, g in enumerate(self.groups):
            m[[pos[c] for c in g.model_columns], j] = 1.0
        return m

    def aggregate(self, values: np.ndarray) -> np.ndarray:
        """Sum per-column values (n, 99) into group values (n, n_groups)."""
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.columns):
            raise ValueError(f"expected shape (n, {len(self.columns)}), got {values.shape}")
        out = np.empty((values.shape[0], len(self.groups)), dtype=np.float64)
        pos = {c: i for i, c in enumerate(self.columns)}
        for j, g in enumerate(self.groups):
            out[:, j] = values[:, [pos[c] for c in g.model_columns]].sum(axis=1)
        return out

    def to_frame(self) -> pd.DataFrame:
        """One row per model column: column, group, kind, raw_fields (for docs / review)."""
        rows = []
        for g in self.groups:
            for c in g.model_columns:
                rows.append({"column": c, "group": g.name, "kind": g.kind,
                             "raw_fields": ", ".join(g.raw_fields)})
        pos = {c: i for i, c in enumerate(self.columns)}
        return pd.DataFrame(rows).sort_values("column", key=lambda s: s.map(pos)).reset_index(drop=True)


def build_feature_map(bundle: PreprocessorBundle) -> FeatureMap:
    """Build and verify the 99 -> raw field map from the loaded (fitted) preprocessor."""
    prep = bundle.preprocessor
    columns = tuple(bundle.output_columns)
    raw = set(bundle.raw_features)
    numeric = list(prep.numeric_)
    nominal = list(prep.nominal_)
    indicators = dict(prep.indicator_groups_)
    ohe_names = [str(n) for n in prep.ohe_.get_feature_names_out(nominal)]

    if tuple(numeric + list(indicators) + ohe_names) != columns:
        raise FeatureMapError("preprocessor column blocks do not reproduce the frozen 99-column order")

    single = {cols[0]: name for name, cols in indicators.items() if len(cols) == 1}
    groups: list[FeatureGroup] = []
    for col in numeric:
        if col in DERIVED_COLUMNS:
            kind, fields = "derived", DERIVED_COLUMNS[col]
        elif col in raw:
            kind, fields = "numeric", (col,)
        else:
            raise FeatureMapError(f"numeric column {col!r} is neither a raw field nor a known derived column")
        ind = single.get(col)
        cols = (col,) if ind is None else (col, ind)
        groups.append(FeatureGroup(col, kind, cols, tuple(fields), ind))
    for name, members in indicators.items():
        if len(members) > 1:
            fields = tuple(dict.fromkeys(f for m in members for f in DERIVED_COLUMNS.get(m, (m,))))
            groups.append(FeatureGroup(name, "missing_block", (name,), fields))
    for nom in nominal:
        cols = tuple(n for n in ohe_names if n.startswith(f"{nom}_"))
        if not cols or nom not in raw:
            raise FeatureMapError(f"no one-hot columns for nominal field {nom!r}")
        groups.append(FeatureGroup(nom, "categorical", cols, (nom,)))

    # every model column in exactly one group, groups ordered by first model column
    pos = {c: i for i, c in enumerate(columns)}
    groups.sort(key=lambda g: pos[g.model_columns[0]])
    assigned = [c for g in groups for c in g.model_columns]
    if sorted(assigned, key=pos.__getitem__) != list(columns) or len(assigned) != len(set(assigned)):
        raise FeatureMapError("model columns are not covered exactly once")
    names = [g.name for g in groups]
    if len(names) != len(set(names)):
        raise FeatureMapError("duplicate group names")
    used = {f for g in groups for f in g.raw_fields}
    if raw - used:
        raise FeatureMapError(f"raw fields not used by any group: {sorted(raw - used)}")
    if used - raw - {config.REFERENCE_DATE_FIELD}:
        raise FeatureMapError(f"unknown raw fields: {sorted(used - raw - {config.REFERENCE_DATE_FIELD})}")
    col_to_group = {c: g.name for g in groups for c in g.model_columns}
    return FeatureMap(columns=columns, groups=tuple(groups), _col_to_group=col_to_group)


def group_contributions(explanation: "ShapExplanation", fmap: FeatureMap,
                        space: str = "calibrated_log_odds") -> pd.DataFrame:
    """n x (groups + 'bias') SHAP values summed per group; rows add up to the same total
    as explanation.contributions(space) (calibrated log-odds or raw margin)."""
    if tuple(explanation.feature_names) != fmap.columns:
        raise FeatureMapError("explanation columns differ from the feature map columns")
    per_col = explanation.contributions(space)
    out = pd.DataFrame(fmap.aggregate(per_col[list(fmap.columns)].to_numpy()),
                       index=per_col.index, columns=list(fmap.group_names))
    out["bias"] = per_col["bias"].to_numpy()
    return out