"""TASK 11.4: readable local report (explain_report.py) built on explain.py + feature_groups.py."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from credit_risk.explain import ADDITIVITY_TOL, ExplainingPredictor
from credit_risk.explain_report import (DISCLAIMER, REPORT_COLUMNS, WATERFALL_COLUMNS,
                                        build_local_report)
from credit_risk.feature_groups import FeatureMapError, build_feature_map, group_contributions

from conftest import as_record

N_ROWS = 300                                          # golden rows used here (keeps the module fast)


@pytest.fixture(scope="module")
def explainer() -> ExplainingPredictor:
    return ExplainingPredictor()


@pytest.fixture(scope="module")
def fmap(prep_bundle):
    return build_feature_map(prep_bundle)


@pytest.fixture(scope="module")
def expl(explainer, golden_input):
    return explainer.explain_batch(golden_input.iloc[:N_ROWS])


def test_report_never_fits(forbid_fit, explainer, fmap, golden_input):
    one = explainer.explain_one(as_record(golden_input.iloc[0]))
    rep = build_local_report(one, fmap, inputs=as_record(golden_input.iloc[0]))
    assert rep.to_text()


def test_report_matches_explanation(expl, fmap):
    gc = group_contributions(expl, fmap)
    for r in range(0, N_ROWS, 37):
        rep = build_local_report(expl, fmap, r)
        assert tuple(rep.groups.columns) == REPORT_COLUMNS and len(rep.groups) == len(fmap)
        by_name = rep.groups.set_index("group")["contribution"]
        np.testing.assert_allclose(by_name[list(fmap.group_names)], gc.iloc[r, :-1], rtol=0, atol=1e-15)
        assert (np.diff(np.abs(rep.groups["contribution"].to_numpy())) <= 0).all()
        pred = expl.predictions.iloc[r]
        assert rep.pd_calibrated == pred["pd_calibrated"] and rep.flag == pred["flag"]
        assert rep.threshold == pred["threshold"] and rep.base_log_odds == expl.bias_cal[r]
        assert rep.final_log_odds == expl.logit_pd_calibrated[r] and rep.mapping_exact


@pytest.mark.parametrize("top_k", [1, 8, 66, 100])
def test_top_and_waterfall_add_up(expl, fmap, top_k):
    for r in range(0, N_ROWS, 50):
        rep = build_local_report(expl, fmap, r, top_k=top_k)
        top = rep.top()
        assert len(top) == min(top_k, 66) + (top_k < 66)
        assert abs(top["contribution"].sum() + rep.base_log_odds - rep.final_log_odds) < ADDITIVITY_TOL
        wf = rep.waterfall()
        assert tuple(wf.columns) == WATERFALL_COLUMNS and len(wf) == len(top) + 2
        assert wf["step"].iloc[0] == "base value" and wf["step"].iloc[-1] == "model output"
        np.testing.assert_allclose(wf["start"].iloc[2:-1], wf["end"].iloc[1:-2], rtol=0, atol=1e-12)
        assert abs(wf["end"].iloc[-2] - rep.final_log_odds) < ADDITIVITY_TOL


def test_single_and_batch_reports_agree(expl, explainer, fmap, golden_input):
    for r in (0, 123, N_ROWS - 1):
        record = as_record(golden_input.iloc[r])
        single = build_local_report(explainer.explain_one(record), fmap, inputs=record)
        batch = build_local_report(expl, fmap, r, inputs=record)
        assert single.groups.equals(batch.groups) and single.pd_calibrated == batch.pd_calibrated


def test_values_shown_next_to_groups(expl, fmap, golden_input):
    record = as_record(golden_input.iloc[0])
    rep = build_local_report(expl, fmap, 0, inputs=record)
    values = rep.groups.set_index("group")["value"]
    assert values["purpose"] == record["purpose"]
    assert values["credit_history_months"].startswith("earliest_cr_line=")
    block = fmap.group("miss__block_tot_coll_amt_17cols")
    n_miss = sum(record.get(f) is None for f in block.raw_fields)
    assert values["miss__block_tot_coll_amt_17cols"] == f"{n_miss} of 17 fields missing"
    rec2 = dict(record, emp_length=None)
    assert build_local_report(expl, fmap, 0, inputs=rec2).groups.set_index("group")["value"]["emp_length"] == "missing"
    assert build_local_report(expl, fmap, 0).groups["value"].isna().all()       # no inputs -> no values


def test_text_has_units_and_disclaimer(expl, fmap):
    text = build_local_report(expl, fmap, 0).to_text()
    assert "log-odds" in text and DISCLAIMER in text
    assert "percentage-point" in text and "not causes of default" in text


def test_inexact_mapping_is_disclosed(expl, fmap):
    flagged = dataclasses.replace(expl, mapping_exact=np.zeros(len(expl), bool),
                                  mapping_status=np.full(len(expl), "float32_precision"))
    text = build_local_report(flagged, fmap, 0).to_text()
    assert "float32_precision" in text


def test_report_rejections(expl, fmap):
    with pytest.raises(IndexError):
        build_local_report(expl, fmap, N_ROWS)
    with pytest.raises(IndexError):
        build_local_report(expl, fmap, -1)
    with pytest.raises(ValueError):
        build_local_report(expl, fmap, 0, top_k=0)
    with pytest.raises(TypeError):
        build_local_report(expl, fmap, 0, inputs=[1, 2])
    with pytest.raises(FeatureMapError):
        build_local_report(dataclasses.replace(expl, feature_names=expl.feature_names[::-1]), fmap, 0)


def test_plot_waterfall(expl, fmap):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from credit_risk.explain_report import plot_waterfall
    rep = build_local_report(expl, fmap, 0, top_k=6)
    fig = plot_waterfall(rep)
    try:
        assert len(fig.axes[0].patches) == 7                 # 6 groups + "other"
        lo, hi = fig.axes[0].get_xlim()
        assert lo <= min(rep.base_log_odds, rep.final_log_odds, rep.threshold_log_odds)
        assert hi >= max(rep.base_log_odds, rep.final_log_odds, rep.threshold_log_odds)
    finally:
        plt.close(fig)