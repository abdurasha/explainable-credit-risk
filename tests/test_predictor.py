"""End-to-end predictor: golden equivalence, Platt once, flags, single vs batch, CSV, no fitting."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from credit_risk import config, load_predictor
from credit_risk.predictor import BATCH_COLUMNS, PredictionResult
from credit_risk.validation import InputValidationError

from conftest import MODEL_IDS, as_record

GOLDEN_TOL = 1e-7                                   # approved tolerance vs golden (same machine: 0)
# XGB A must be bit-identical for any batch composition. LR A runs in float32 (coef_ is float32, as in
# the notebook), so BLAS blocking may move its PD by ~1e-7 between batch sizes.
BATCH_TOL = {"xgb_a": 0.0, "lr_a": 1e-6}


@pytest.fixture(scope="module")
def batch(predictors, golden_input):
    return {m: predictors[m].predict_batch(golden_input) for m in MODEL_IDS}


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), config.PLATT_LOGIT_EPS, 1 - config.PLATT_LOGIT_EPS)
    return np.log(p / (1 - p))


# ------------------------------------------------------------ equivalence
@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_matches_golden_fixture(batch, golden, predictors, model_id):
    out = batch[model_id]
    assert tuple(out.columns) == BATCH_COLUMNS and out.index.equals(golden.index)
    np.testing.assert_allclose(out["pd_raw"], golden[f"pd_raw_{model_id}"], rtol=0, atol=GOLDEN_TOL)
    np.testing.assert_allclose(out["pd_calibrated"], golden[f"pd_calibrated_{model_id}"], rtol=0, atol=GOLDEN_TOL)
    golden_flag = golden[f"pd_calibrated_{model_id}"].to_numpy() >= predictors[model_id].threshold
    np.testing.assert_array_equal(out["flag"].to_numpy(), golden_flag)


# ---------------------------------------------------------------- Platt
@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_platt_is_called_exactly_once_per_chunk(predictors, golden_input, monkeypatch, model_id):
    cal = predictors[model_id]._model.calibrator
    original = cal.predict_proba
    calls = []

    def counting(X):
        calls.append(len(X))
        return original(X)

    monkeypatch.setattr(cal, "predict_proba", counting)
    predictors[model_id].predict_batch(golden_input, chunksize=500)
    assert calls == [500, 500, 500, 500]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_calibrated_pd_is_platt_of_raw_logit_once_without_prior_correction(batch, predictors, model_id):
    out = batch[model_id]
    cal = predictors[model_id]._model.calibrator
    slope, intercept = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    once = 1 / (1 + np.exp(-(slope * _logit(out["pd_raw"]) + intercept)))
    twice = 1 / (1 + np.exp(-(slope * _logit(once) + intercept)))
    np.testing.assert_allclose(out["pd_calibrated"], once, rtol=0, atol=1e-12)
    assert np.abs(out["pd_calibrated"].to_numpy() - twice).max() > 1e-3


# ----------------------------------------------------------------- flags
@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_flag_rule_and_threshold(batch, predictors, model_id):
    out = batch[model_id]
    thr = predictors[model_id].threshold
    assert (out["threshold"] == thr).all()
    np.testing.assert_array_equal(out["flag"].to_numpy(), out["pd_calibrated"].to_numpy() >= thr)
    assert 0 < out["flag"].mean() < 1


# --------------------------------------------------- single vs batch, chunks
@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_predict_one_equals_batch(batch, predictors, golden_input, model_id):
    out = batch[model_id]
    tol = BATCH_TOL[model_id]
    for i in range(0, len(golden_input), 40):
        r = predictors[model_id].predict_one(as_record(golden_input.iloc[i]))
        assert isinstance(r, PredictionResult)
        assert abs(r.pd_raw - out["pd_raw"].iloc[i]) <= tol
        assert abs(r.pd_calibrated - out["pd_calibrated"].iloc[i]) <= tol
        assert r.flag == bool(out["flag"].iloc[i]) and r.n_missing == int(out["n_missing"].iloc[i])


@pytest.mark.parametrize("model_id", MODEL_IDS)
@pytest.mark.parametrize("chunksize", [1_000, 333, 7])
def test_chunk_size_does_not_change_results(batch, predictors, golden_input, model_id, chunksize):
    if chunksize == 7:
        golden_input = golden_input.head(700)
    out = predictors[model_id].predict_batch(golden_input, chunksize=chunksize)
    ref = batch[model_id].loc[out.index]
    np.testing.assert_allclose(out["pd_calibrated"], ref["pd_calibrated"], rtol=0, atol=BATCH_TOL[model_id])
    np.testing.assert_array_equal(out["flag"], ref["flag"])


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_csv_path_equals_dataframe(batch, predictors, golden_input, tmp_path, model_id):
    path = tmp_path / "applications.csv"
    golden_input.reset_index().to_csv(path, index=False, float_format="%.17g")
    out = predictors[model_id].predict_batch(path, chunksize=600, csv_kwargs={"index_col": "source_row"})
    assert out.index.equals(batch[model_id].index)
    np.testing.assert_allclose(out["pd_calibrated"], batch[model_id]["pd_calibrated"],
                               rtol=0, atol=BATCH_TOL[model_id])


# -------------------------------------------------------- result contents
def test_prediction_result_contents(predictors, golden_input):
    p = predictors["xgb_a"]
    rec = as_record(golden_input.iloc[0])
    rec["customer_name"] = "ignored"
    r = p.predict_one(rec)
    expected_missing = [c for c in p.required_columns[:-1] if rec[c] is None]
    assert list(r.missing_fields) == expected_missing and r.n_missing == len(expected_missing)
    assert r.extra_columns == ("customer_name",)
    assert r.model_id == "xgb_a" and r.threshold == 0.1573256254196167
    for f in ("xgb_application_v1.json", "xgb_application_v1_meta.joblib",
              "calibrator_platt_xgb_application_v1.joblib", config.PREPROCESSOR_FILE, config.FEATURE_CONFIG_FILE):
        assert r.artifacts_sha256[f] == config.EXPECTED_SHA256[f]
    assert config.THRESHOLDS_FILE in r.artifacts_sha256
    json.dumps(r.to_dict(), default=str)                       # serialisable for an app / API


def test_batch_attrs(batch):
    attrs = batch["xgb_a"].attrs
    assert attrs["model_id"] == "xgb_a" and attrs["threshold"] == 0.1573256254196167
    assert isinstance(attrs["notes"], list) and attrs["extra_columns"] == []


def test_load_predictor_defaults_to_xgb_a():
    assert config.DEFAULT_MODEL_ID == "xgb_a"
    assert load_predictor.__defaults__ == ("xgb_a",)


# ------------------------------------------------------------- safety
def test_no_fit_anywhere_during_inference(forbid_fit, predictors, golden_input):
    for m in MODEL_IDS:
        predictors[m].predict_batch(golden_input.head(100), chunksize=30)
        predictors[m].predict_one(as_record(golden_input.iloc[0]))


def test_invalid_row_stops_the_batch(predictors, golden_input):
    bad = golden_input.head(20).copy()
    bad[config.REFERENCE_DATE_FIELD] = bad[config.REFERENCE_DATE_FIELD].astype(object)
    bad.iloc[15, bad.columns.get_loc(config.REFERENCE_DATE_FIELD)] = None
    with pytest.raises(InputValidationError):
        predictors["xgb_a"].predict_batch(bad, chunksize=10)


def test_bad_arguments(predictors):
    with pytest.raises(TypeError):
        predictors["xgb_a"].predict_one([1, 2, 3])
    with pytest.raises(TypeError):
        predictors["xgb_a"].predict_batch(42)
    with pytest.raises(ValueError):
        predictors["xgb_a"].predict_batch(pd.DataFrame(), chunksize=0)