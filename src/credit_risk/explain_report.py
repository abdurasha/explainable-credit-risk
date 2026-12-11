"""Readable local explanation of ONE application (TASK 11.4): ranked groups, waterfall, text.

Built on top of explain.py (TreeSHAP values) and feature_groups.py (99 columns ->
66 groups of raw fields). Pure post-processing: no model call, no fitting.

Units: every contribution is in CALIBRATED LOG-ODDS of default. Contributions
plus the base value add up to logit(pd_calibrated) (checked in explain.py).
PD is shown only at the two ends (base value and final PD); intermediate steps
are NOT converted to percentage points, because the sigmoid is non-linear and
the PD change attributed to one group would depend on the order of the steps.

The base value is bias_cal = a * E[margin] + b, where E[margin] is XGBoost's
cover-weighted expected margin of the trees. It is a reference point of the
model, not the observed default rate of the portfolio.

Contributions describe how the MODEL arrived at its estimate for this input.
They are not causes of default and not advice on what to change.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .explain import ShapExplanation
from .feature_groups import FeatureMap, FeatureMapError

DEFAULT_TOP_K = 8
REPORT_COLUMNS = ("group", "kind", "contribution", "direction", "value")
WATERFALL_COLUMNS = ("step", "contribution", "start", "end")
UNIT = "calibrated log-odds of default"
DISCLAIMER = ("Contributions are in calibrated log-odds of default and add up to logit(PD); they are not "
              "percentage-point changes in PD. They describe the model's estimate, not causes of default.")


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def _is_missing(v: Any) -> bool:
    return v is None or (not isinstance(v, str) and bool(pd.isna(v)))


def _fmt(v: Any) -> str:
    if _is_missing(v):
        return "missing"
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if v.is_integer():
            return f"{int(v):,}"
        return f"{v:,.2f}" if abs(v) >= 100 else f"{v:.4g}"
    return str(v)


def _group_value(group, inputs: Mapping[str, Any] | None) -> str | None:
    """Human-readable input value(s) behind a group; None when inputs are not given."""
    if inputs is None:
        return None
    if group.kind == "missing_block":
        n_miss = sum(_is_missing(inputs.get(f)) for f in group.raw_fields)
        return f"{n_miss} of {len(group.raw_fields)} fields missing"
    if group.kind == "derived":
        return ", ".join(f"{f}={_fmt(inputs.get(f))}" for f in group.raw_fields)
    return _fmt(inputs.get(group.raw_fields[0]))


@dataclass(frozen=True)
class LocalReport:
    """Explanation of one application, ready for display."""

    row_label: Any
    model_id: str
    pd_calibrated: float
    threshold: float
    flag: bool
    base_log_odds: float          # bias_cal
    base_pd: float                # sigmoid(bias_cal), reference point only
    final_log_odds: float         # logit(pd_calibrated) of the predictor
    threshold_log_odds: float
    additivity_residual: float
    mapping_status: str
    mapping_exact: bool
    groups: pd.DataFrame          # all groups, sorted by |contribution| desc; REPORT_COLUMNS
    top_k: int

    def top(self) -> pd.DataFrame:
        """top_k groups by |contribution| plus one 'other (n groups)' row for the rest."""
        head = self.groups.iloc[: self.top_k].copy()
        rest = self.groups.iloc[self.top_k:]
        if len(rest):
            s = float(rest["contribution"].sum())
            other = pd.DataFrame([{"group": f"other ({len(rest)} groups)", "kind": "other",
                                   "contribution": s, "direction": _direction(s), "value": None}])
            head = pd.concat([head, other], ignore_index=True)
        return head.reset_index(drop=True)

    def waterfall(self) -> pd.DataFrame:
        """Steps from the base value to the final log-odds: base, top groups, other, final."""
        top = self.top()
        rows = [{"step": "base value", "contribution": self.base_log_odds,
                 "start": 0.0, "end": self.base_log_odds}]
        level = self.base_log_odds
        for name, c in zip(top["group"], top["contribution"]):
            rows.append({"step": name, "contribution": float(c), "start": level, "end": level + float(c)})
            level += float(c)
        rows.append({"step": "model output", "contribution": self.final_log_odds,
                     "start": 0.0, "end": self.final_log_odds})
        return pd.DataFrame(rows, columns=list(WATERFALL_COLUMNS))

    def to_text(self) -> str:
        verdict = "above" if self.flag else "below"
        lines = [
            f"Estimated PD {self.pd_calibrated:.1%} ({self.model_id}); review threshold {self.threshold:.1%}: "
            f"{verdict} threshold{' (flagged)' if self.flag else ''}.",
            f"Base value {self.base_log_odds:+.3f} log-odds (PD {self.base_pd:.1%}); model output "
            f"{self.final_log_odds:+.3f} log-odds.",
            f"Largest contributions ({UNIT}):",
        ]
        for r in self.top().itertuples(index=False):
            value = "" if r.value is None else f" = {r.value}"
            lines.append(f"  {r.contribution:+.3f}  {r.group}{value}")
        if not self.mapping_exact:
            lines.append(f"Note: mapping status '{self.mapping_status}'; contributions may not add up "
                         f"exactly to logit(PD) (residual {self.additivity_residual:+.1e}).")
        lines.append(DISCLAIMER)
        return "\n".join(lines)


def _direction(c: float) -> str:
    return "up" if c > 0 else ("down" if c < 0 else "none")


def build_local_report(explanation: ShapExplanation, fmap: FeatureMap, row: int = 0, *,
                       top_k: int = DEFAULT_TOP_K,
                       inputs: Mapping[str, Any] | pd.Series | None = None) -> LocalReport:
    """Report for the row at position `row` of an explanation.

    inputs: the raw application (field -> value) used for this row, to show values
    next to the groups; optional. It is not re-validated or re-scored here.
    """
    if not 0 <= row < len(explanation):
        raise IndexError(f"row {row} out of range for {len(explanation)} explained rows")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if isinstance(inputs, pd.Series):
        inputs = inputs.to_dict()
    if inputs is not None and not isinstance(inputs, Mapping):
        raise TypeError("inputs must be a mapping (field -> value) or a pandas Series")

    if tuple(explanation.feature_names) != fmap.columns:
        raise FeatureMapError("explanation columns differ from the feature map columns")
    contrib = fmap.aggregate(explanation.phi_cal[row:row + 1])[0]     # same sums as group_contributions
    base = float(explanation.bias_cal[row])
    order = np.argsort(-np.abs(contrib), kind="stable")
    groups = pd.DataFrame({
        "group": [fmap.groups[i].name for i in order],
        "kind": [fmap.groups[i].kind for i in order],
        "contribution": contrib[order],
        "direction": [_direction(c) for c in contrib[order]],
        "value": [_group_value(fmap.groups[i], inputs) for i in order],
    }, columns=list(REPORT_COLUMNS))

    pred = explanation.predictions.iloc[row]
    pd_cal = float(pred["pd_calibrated"])
    thr = float(pred["threshold"])
    return LocalReport(
        row_label=explanation.index[row], model_id=explanation.model_id,
        pd_calibrated=pd_cal, threshold=thr, flag=bool(pred["flag"]),
        base_log_odds=base, base_pd=_sigmoid(base),
        final_log_odds=float(explanation.logit_pd_calibrated[row]), threshold_log_odds=_logit(thr),
        additivity_residual=float(explanation.additivity_residual[row]),
        mapping_status=str(explanation.mapping_status[row]),
        mapping_exact=bool(explanation.mapping_exact[row]),
        groups=groups, top_k=min(top_k, len(groups)),
    )


def plot_waterfall(report: LocalReport, ax=None):
    """Horizontal waterfall in calibrated log-odds (matplotlib, imported lazily). Returns the Figure."""
    import matplotlib.pyplot as plt  # optional dependency, only needed for plotting

    wf = report.waterfall()
    steps = wf.iloc[1:-1]
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(steps) + 2))
    else:
        fig = ax.figure
    labels = list(steps["step"])[::-1]
    starts = steps["start"].to_numpy()[::-1]
    widths = steps["contribution"].to_numpy()[::-1]
    colors = ["#c0392b" if w > 0 else "#2e86c1" for w in widths]
    ax.barh(range(len(labels)), widths, left=starts, color=colors)
    ax.set_yticks(range(len(labels)), labels)
    ax.axvline(report.base_log_odds, color="grey", lw=1, ls=":", label=f"base value (PD {report.base_pd:.1%})")
    ax.axvline(report.final_log_odds, color="black", lw=1, label=f"model output (PD {report.pd_calibrated:.1%})")
    ax.axvline(report.threshold_log_odds, color="orange", lw=1, ls="--",
               label=f"threshold (PD {report.threshold:.1%})")
    edges = np.concatenate([starts, starts + widths,
                            [report.base_log_odds, report.final_log_odds, report.threshold_log_odds]])
    pad = 0.05 * max(float(edges.max() - edges.min()), 1e-3)
    ax.set_xlim(float(edges.min()) - pad, float(edges.max()) + pad)
    ax.set_xlabel(UNIT)
    ax.set_title("Contributions to the model's estimate (not causes of default)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig