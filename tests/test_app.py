"""TASK 12: Streamlit app (app.py) and its helpers (credit_risk.app_support).

The app is driven with Streamlit's own AppTest runner: no server, no browser,
nothing written. App tests are skipped if streamlit is not installed.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import config
from credit_risk.app_support import (FIELDS, INDICATOR_SECTIONS, REQUIRED_FIELDS, TOP_NUMERIC,
                                     check_layout, missing_required, split_valid_rows)

APP = Path(__file__).resolve().parents[1] / "app.py"
TIMEOUT = 180
XGB_THRESHOLD = 0.1573256254196167


def _golden_pct(golden: pd.DataFrame, pos: int) -> str:
    return f"{golden['pd_calibrated_xgb_a'].iloc[pos]:.1%}"


def _upload_frame(golden: pd.DataFrame, n: int) -> pd.DataFrame:
    return golden.drop(columns=[c for c in golden if c.startswith("pd_")]).iloc[:n].reset_index()


# ------------------------------------------------------------- app_support
def test_form_layout_covers_every_numeric_field_once(schema):
    check_layout(schema)
    shown = list(TOP_NUMERIC) + [f for fs in INDICATOR_SECTIONS.values() for f in fs]
    assert len(shown) == len(schema.numeric) == 57 and set(FIELDS) == set(schema.numeric)
    assert all(FIELDS[f].label and FIELDS[f].help for f in FIELDS)


def test_required_fields():
    assert REQUIRED_FIELDS == (config.REFERENCE_DATE_FIELD, "verification_status", "purpose")
    assert missing_required({"purpose": "car"}) == [config.REFERENCE_DATE_FIELD, "verification_status"]


def test_split_valid_rows(schema, golden_input):
    df = golden_input.iloc[:300].astype({"fico_range_low": object})
    bad = df.index[[3, 50, 51, 120]]
    df.loc[bad[0], "purpose"] = "not_a_purpose"
    df.loc[bad[1], "fico_range_low"] = "abc"
    df.loc[bad[2], config.REFERENCE_DATE_FIELD] = None
    df.loc[bad[3], "verification_status"] = None
    split = split_valid_rows(df, schema)
    assert not split.file_problems and not split.truncated
    assert set(split.invalid["row"]) == set(bad) and len(split.valid) == 296
    assert split.valid.index.equals(df.index.drop(bad))


def test_split_valid_rows_many_invalid_rows(schema, golden_input):
    df = golden_input.iloc[:400].copy()
    df.loc[df.index[:130], "purpose"] = "not_a_purpose"           # more than one validation round (50 each)
    split = split_valid_rows(df, schema)
    assert len(split.invalid) == 130 and len(split.valid) == 270 and not split.truncated
    capped = split_valid_rows(df, schema, max_invalid=60)
    assert capped.truncated and len(capped.valid) == 0


def test_split_valid_rows_file_level_problem(schema, golden_input):
    split = split_valid_rows(golden_input.iloc[:20].drop(columns=["purpose"]), schema)
    assert split.file_problems and len(split.valid) == 0


# --------------------------------------------------------------------- app
st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def _app(page: str | None = None) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    assert not at.exception
    if page:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
    return at


def _predict(at: AppTest) -> AppTest:
    [b for b in at.button if b.label == "Predict"][0].click().run()
    assert not at.exception
    return at


def test_home_page():
    at = _app()
    assert at.title[0].value == "Credit Risk Assessment System"
    labels = [b.label for b in at.button]
    assert "Open Single Prediction" in labels and "Open Batch Prediction" in labels
    [b for b in at.button if b.label == "Open Batch Prediction"][0].click().run()
    assert not at.exception and at.title[0].value == "Batch Prediction"


def test_empty_form_asks_for_required_fields():
    at = _predict(_app("Single Prediction"))
    assert at.warning and "required" in at.warning[0].value
    assert not at.metric                                         # nothing scored, nothing invented


def test_single_prediction_matches_golden(golden):
    at = _app("Single Prediction")
    for pos in (0, 41):
        at.selectbox[0].select_index(pos + 1).run()              # "Val 2014 example #pos+1"
        _predict(at)
        assert not at.error
        pds = [m.value for m in at.metric]
        assert pds[0] == _golden_pct(golden, pos)                 # XGBoost card
        assert pds[1] == f"{golden['pd_calibrated_lr_a'].iloc[pos]:.1%}"   # Logistic Regression card
        assert any("SHAP" in s.value for s in at.subheader)


def test_batch_prediction_skips_invalid_rows(golden, monkeypatch):
    df = _upload_frame(golden, 200).astype({"fico_range_low": object})
    df.loc[5, "purpose"] = "not_a_purpose"
    df.loc[17, "fico_range_low"] = "abc"
    csv = df.to_csv(index=False).encode()
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: io.BytesIO(csv))       # fake upload
    at = _app("Batch Prediction")
    [s for s in at.selectbox if "reference date" in s.label][0].select("issue_d").run()
    assert not at.exception
    m = {x.label: x.value for x in at.metric}
    assert (m["Applications loaded"], m["Valid rows"], m["Invalid rows"]) == ("200", "198", "2")
    keep = golden["pd_calibrated_xgb_a"].iloc[:200].drop(golden.index[[5, 17]])
    assert m["Flagged by XGBoost"].startswith(f"{int((keep >= XGB_THRESHOLD).sum())} (")
    [b for b in at.button if b.label == "Explain"][0].click().run()
    assert not at.exception and any("SHAP" in s.value for s in at.subheader)