"""TASK 11: local TreeSHAP explanations (explain.py) and the 99 -> raw field map (feature_groups.py)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from credit_risk import config
from credit_risk.explain import (ADDITIVITY_TOL, ExplainingPredictor, ExplanationError,
                                 ShapExplanation)
from credit_risk.feature_groups import (FeatureMapError, build_feature_map,
                                        group_contributions)
from credit_risk.validation import InputValidationError

from conftest import as_record

GOLDEN_TOL = 1e-7
N_TREES = config.XGB_BEST_ITERATION + 1           # 636


@pytest.fixture(scope="module")
def explainer() -> ExplainingPredictor:
    return ExplainingPredictor()


@pytest.fixture(scope="module")
def expl(explainer, golden_input) -> ShapExplanation:
    return explainer.explain_batch(golden_input, chunksize=500)


@pytest.fixture(scope="module")
def fmap(prep_bundle):
    return build_feature_map(prep_bundle)


# ------------------------------------------------------------------ explain.py
def test_explaining_never_fits(forbid_fit, golden_input):
    ep = ExplainingPredictor()
    ex = ep.explain_batch(golden_input.iloc[:50])
    ep.explain_one(as_record(golden_input.iloc[0]))
    assert len(ex) == 50


def test_columns_and_shapes(expl, prep_bundle, golden_input):
    assert list(expl.feature_names) == list(prep_bundle.output_columns)
    assert len(expl.feature_names) == config.N_MODEL_FEATURES
    assert expl.index.equals(golden_input.index)
    n = len(golden_input)
    assert expl.phi_raw.shape == expl.phi_cal.shape == (n, config.N_MODEL_FEATURES)
    assert expl.phi_raw.dtype == expl.phi_cal.dtype == np.float64
    for name in ("bias_raw", "bias_cal", "logit_pd_calibrated", "additivity_residual",
                 "raw_probability_clipped", "mapping_exact", "mapping_status"):
        assert getattr(expl, name).shape == (n,), name


def test_pd_comes_from_the_predictor(expl, explainer, golden_input, golden):
    pb = explainer.predict_batch(golden_input)
    pd.testing.assert_frame_equal(expl.predictions, pb)
    np.testing.assert_allclose(expl.predictions["pd_calibrated"], golden["pd_calibrated_xgb_a"],
                               rtol=0, atol=GOLDEN_TOL)


def test_calibrated_space_is_exact_platt_rescaling(expl, explainer):
    cal = explainer._model.calibrator
    a, b = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    assert (expl.calibration_slope, expl.calibration_intercept) == (a, b)
    np.testing.assert_array_equal(expl.phi_cal, a * expl.phi_raw)
    np.testing.assert_array_equal(expl.bias_cal, a * expl.bias_raw + b)
    assert np.ptp(expl.bias_raw) == 0                # expected margin is one constant


def test_additivity_against_predictor_pd(expl):
    total = expl.phi_cal.sum(axis=1) + expl.bias_cal
    logit_pd = np.log(expl.predictions["pd_calibrated"] / (1 - expl.predictions["pd_calibrated"])).to_numpy()
    assert np.abs(total - logit_pd).max() < ADDITIVITY_TOL
    np.testing.assert_allclose(expl.additivity_residual, total - logit_pd, rtol=0, atol=1e-12)
    assert expl.mapping_exact.all() and not expl.raw_probability_clipped.any()
    assert set(expl.mapping_status) == {"exact"}
    raw_total = expl.phi_raw.sum(axis=1) + expl.bias_raw
    np.testing.assert_allclose(1 / (1 + np.exp(-raw_total)), expl.predictions["pd_raw"], rtol=0, atol=1e-5)


def test_uses_exactly_the_frozen_636_trees(expl, explainer, golden_input):
    from credit_risk.preprocessing import build_features
    from credit_risk.validation import validate_frame
    fm = build_features(validate_frame(golden_input, explainer._schema), explainer._schema, explainer._prep)
    bst = explainer._model.model
    assert explainer._model.n_trees_used == N_TREES
    c_used = bst.predict(xgb.DMatrix(fm.X), pred_contribs=True, iteration_range=(0, N_TREES))
    c_all = bst.predict(xgb.DMatrix(fm.X), pred_contribs=True)
    np.testing.assert_array_equal(expl.phi_raw, c_used[:, :-1].astype(np.float64))
    np.testing.assert_array_equal(expl.bias_raw, c_used[:, -1].astype(np.float64))
    assert np.abs(expl.phi_raw - c_all[:, :-1]).max() > 1e-3


def test_single_equals_batch(expl, explainer, golden_input):
    for i in range(0, len(golden_input), 250):
        one = explainer.explain_one(as_record(golden_input.iloc[i]))
        assert len(one) == 1
        np.testing.assert_array_equal(one.phi_cal[0], expl.phi_cal[i])
        assert one.predictions["pd_calibrated"].iloc[0] == expl.predictions["pd_calibrated"].iloc[i]
        assert one.mapping_status[0] == "exact"


@pytest.mark.parametrize("chunksize", [1, 7, 40])
def test_chunking_does_not_change_values(expl, explainer, golden_input, chunksize):
    part = golden_input.iloc[:40]
    ex = explainer.explain_batch(part, chunksize=chunksize)
    assert ex.index.equals(part.index)
    np.testing.assert_array_equal(ex.phi_cal, expl.phi_cal[:40])
    np.testing.assert_array_equal(ex.predictions["pd_calibrated"], expl.predictions["pd_calibrated"].iloc[:40])


def test_contributions_frames(expl):
    for space, total in [("calibrated_log_odds", expl.logit_pd_calibrated),
                         ("raw_margin", expl.phi_raw.sum(axis=1) + expl.bias_raw)]:
        c = expl.contributions(space)
        assert list(c.columns) == [*expl.feature_names, "bias"] and c.index.equals(expl.index)
        assert np.abs(c.sum(axis=1).to_numpy() - total).max() < ADDITIVITY_TOL
    with pytest.raises(ValueError):
        expl.contributions("pd_points")


def test_rejections(explainer, golden_input):
    with pytest.raises(ValueError, match="xgb_a"):
        ExplainingPredictor("lr_a")
    with pytest.raises(ValueError, match="max_rows"):
        explainer.explain_batch(golden_input, max_rows=100)
    with pytest.raises(ValueError, match="chunksize"):
        explainer.explain_batch(golden_input.iloc[:5], chunksize=0)
    with pytest.raises(ValueError, match="no rows"):
        explainer.explain_batch(golden_input.iloc[:0])
    with pytest.raises(TypeError):
        explainer.explain_batch(golden_input.to_dict("records"))
    with pytest.raises(TypeError):
        explainer.explain_one([1, 2, 3])


def test_invalid_input_is_rejected_by_shared_validation(explainer, golden_input):
    rec = as_record(golden_input.iloc[0])
    rec["purpose"] = "not_a_purpose"
    with pytest.raises(InputValidationError):
        explainer.explain_one(rec)


def test_path_check_rejects_foreign_prediction(explainer, golden_input, monkeypatch):
    original = explainer._predict_frame

    def shifted(df):
        validated, out = original(df)
        out = out.copy()
        out["pd_raw"] = out["pd_raw"] + 1e-3
        return validated, out

    monkeypatch.setattr(explainer, "_predict_frame", shifted)
    with pytest.raises(ExplanationError, match="p_raw"):
        explainer.explain_batch(golden_input.iloc[:10])


def test_imprecise_mapping_is_flagged_not_raised(explainer, golden_input, monkeypatch):
    original = explainer._predict_frame

    def nudged(df):                                  # PD moved by ~1e-4 in log-odds, p_raw untouched
        validated, out = original(df)
        out = out.copy()
        p = out["pd_calibrated"].to_numpy()
        z = np.log(p / (1 - p)) + 1e-4
        out["pd_calibrated"] = 1 / (1 + np.exp(-z))
        return validated, out

    monkeypatch.setattr(explainer, "_predict_frame", nudged)
    ex = explainer.explain_batch(golden_input.iloc[:10])
    assert not ex.mapping_exact.any() and set(ex.mapping_status) == {"float32_precision"}
    assert not ex.raw_probability_clipped.any()


# ------------------------------------------------------------ feature_groups.py
def test_feature_map_structure(fmap, prep_bundle):
    assert fmap.columns == tuple(prep_bundle.output_columns) and len(fmap) == 66
    kinds = pd.Series([g.kind for g in fmap.groups]).value_counts().to_dict()
    assert kinds == {"numeric": 58, "derived": 1, "categorical": 3, "missing_block": 4}
    m = fmap.aggregation_matrix()
    assert m.shape == (99, 66) and (m.sum(axis=1) == 1).all()
    tab = fmap.to_frame()
    assert tab["column"].tolist() == list(prep_bundle.output_columns)
    assert all(fmap.group_of(c) == grp for c, grp in zip(tab["column"], tab["group"]))


def test_feature_map_raw_fields(fmap, prep_bundle):
    used = {f for g in fmap.groups for f in g.raw_fields}
    assert used == set(prep_bundle.raw_features) | {config.REFERENCE_DATE_FIELD}
    assert fmap.group("credit_history_months").raw_fields == ("earliest_cr_line", config.REFERENCE_DATE_FIELD)
    assert fmap.group("emp_length").model_columns == ("emp_length", "miss__emp_length")
    assert len(fmap.group("purpose").model_columns) == 14
    assert "home_ownership_infrequent_sklearn" in fmap.group("home_ownership").model_columns
    blocks = {n: c for n, c in prep_bundle.preprocessor.indicator_groups_.items() if len(c) > 1}
    for name, members in blocks.items():
        g = fmap.group(name)
        assert g.kind == "missing_block" and g.model_columns == (name,) and g.raw_fields == tuple(members)
        for f in members:
            assert fmap.groups_for_field(f) == (f, name)
    with pytest.raises(KeyError):
        fmap.groups_for_field("int_rate")


@pytest.mark.parametrize("space", ["calibrated_log_odds", "raw_margin"])
def test_group_contributions_keep_additivity(expl, fmap, space):
    gc = group_contributions(expl, fmap, space)
    per_col = expl.contributions(space)
    assert list(gc.columns) == [*fmap.group_names, "bias"] and gc.index.equals(expl.index)
    np.testing.assert_allclose(gc.sum(axis=1), per_col.sum(axis=1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(gc["mths_since_last_delinq"],
                               per_col["mths_since_last_delinq"] + per_col["miss__mths_since_last_delinq"],
                               rtol=0, atol=0)


def test_feature_map_rejects_mismatches(fmap, expl, prep_bundle):
    with pytest.raises(FeatureMapError):
        group_contributions(dataclasses.replace(expl, feature_names=expl.feature_names[::-1]), fmap)
    with pytest.raises(ValueError):
        fmap.aggregate(np.zeros((3, 98)))
    reordered = list(prep_bundle.output_columns)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    with pytest.raises(FeatureMapError):
        build_feature_map(dataclasses.replace(prep_bundle, output_columns=reordered))