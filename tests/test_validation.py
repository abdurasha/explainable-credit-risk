"""Input validation: required fields, types, frozen categories, reference_date, missing counts."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from credit_risk import config
from credit_risk.validation import InputValidationError, validate_frame, validate_records

from conftest import as_record


def _reasons(exc: InputValidationError) -> str:
    return " | ".join(p["reason"] for p in exc.problems)


def _expect_error(frame, schema, reason_part):
    with pytest.raises(InputValidationError) as exc:
        validate_frame(frame, schema)
    assert reason_part in _reasons(exc.value)
    return exc.value


@pytest.fixture
def base(golden_input):
    return golden_input.head(3).copy()


# ------------------------------------------------------------------ schema
def test_schema_comes_from_frozen_artifacts(schema, feature_config):
    assert list(schema.raw_features) == feature_config[config.FEATURE_CONFIG_RAW_KEY]
    assert len(schema.numeric) == 57
    assert sorted(schema.nominal_known) == ["home_ownership", "purpose", "verification_status"]
    assert schema.nominal_with_infrequent == frozenset({"home_ownership"})
    assert "10+ years" in schema.emp_length_values and "< 1 year" in schema.emp_length_values


# --------------------------------------------------------- valid input
def test_golden_rows_pass_and_missing_counts_match(golden_input, golden, schema):
    v = validate_frame(golden_input, schema)
    assert list(v.raw.columns) == list(schema.raw_features)
    assert v.raw.index.equals(golden.index)
    expected = golden[list(schema.raw_features)].isna().sum(axis=1).to_numpy()
    np.testing.assert_array_equal(v.n_missing, expected)
    assert v.reference_date.notna().all()


def test_extra_columns_are_ignored_and_reported(base, schema):
    b = base.copy()
    b["customer_name"] = "x"
    v = validate_frame(b, schema)
    assert v.extra_columns == ("customer_name",)
    assert "customer_name" not in v.raw.columns


def test_single_record_with_none_values(golden_input, schema):
    rec = as_record(golden_input.iloc[0])
    v = validate_records(rec, schema)
    assert v.n_missing.tolist() == [int(golden_input.iloc[0][list(schema.raw_features)].isna().sum())]


@pytest.mark.parametrize("value", ["Mar-2014", "2014-03-15", "2014-03",
                                   pd.Timestamp("2014-03-31"), dt.date(2014, 3, 1), dt.datetime(2014, 3, 2, 10)])
def test_reference_date_accepted_formats(base, schema, value):
    b = base.copy()
    b[config.REFERENCE_DATE_FIELD] = [value] * len(b)
    v = validate_frame(b, schema)
    assert (v.reference_date.dt.year == 2014).all() and (v.reference_date.dt.month == 3).all()


def test_null_numeric_value_is_allowed_and_counted(base, schema):
    b = base.copy()
    b["dti"] = np.nan
    v = validate_frame(b, schema)
    assert v.missing_mask["dti"].all()


@pytest.mark.parametrize("value", ["ANY", None])
def test_home_ownership_unknown_goes_to_infrequent_bucket_with_note(base, schema, value):
    b = base.copy()
    b["home_ownership"] = b["home_ownership"].astype(object)
    b.iloc[0, b.columns.get_loc("home_ownership")] = value
    v = validate_frame(b, schema)
    notes = [n for n in v.notes if n["column"] == "home_ownership"]
    assert len(notes) == 1 and notes[0]["row"] == b.index[0] and notes[0]["value"] == value
    assert "infrequent bucket" in notes[0]["note"]


def test_earliest_cr_line_after_reference_date_is_a_note_not_an_error(base, schema):
    b = base.copy()
    b["earliest_cr_line"] = ["Jan-2020", None, "Jan-2000"]
    v = validate_frame(b, schema)
    assert [n["row"] for n in v.notes if n["column"] == "earliest_cr_line"] == [b.index[0]]


# -------------------------------------------------------- invalid input
@pytest.mark.parametrize("column", ["dti", "emp_length", "purpose", config.REFERENCE_DATE_FIELD])
def test_missing_required_column(base, schema, column):
    exc = _expect_error(base.drop(columns=[column]), schema, "required column is missing")
    assert column in [p["value"] for p in exc.problems]


def test_reference_date_is_never_filled_automatically(base, schema):
    b = base.copy()
    b[config.REFERENCE_DATE_FIELD] = [None, "Jan-2014", "Jan-2014"]
    exc = _expect_error(b, schema, "reference_date is required")
    assert exc.problems[0]["row"] == b.index[0]


@pytest.mark.parametrize("value", ["2014/01/15", "15.01.2014", "yesterday", "Jan 2014"])
def test_unreadable_reference_date(base, schema, value):
    b = base.copy()
    b[config.REFERENCE_DATE_FIELD] = [value, "Jan-2014", "Jan-2014"]
    _expect_error(b, schema, "unreadable date")


def test_timezone_aware_reference_date_is_rejected(base, schema):
    b = base.copy()
    b[config.REFERENCE_DATE_FIELD] = pd.Timestamp("2014-01-01", tz="UTC")
    _expect_error(b, schema, "timezone-aware")


@pytest.mark.parametrize("value, reason", [("abc", "not a number"), (True, "not a number"),
                                           (np.inf, "infinite value"), (-np.inf, "infinite value")])
def test_bad_numeric_values(base, schema, value, reason):
    b = base.copy()
    b["annual_inc"] = b["annual_inc"].astype(object)
    b.iloc[0, b.columns.get_loc("annual_inc")] = value
    _expect_error(b, schema, reason)


def test_boolean_numeric_column_is_rejected(base, schema):
    b = base.copy()
    b["pub_rec"] = [True, False, True]
    _expect_error(b, schema, "boolean")


@pytest.mark.parametrize("value", ["11 years", "ten years", "10 years+", ""])
def test_unknown_emp_length(base, schema, value):
    b = base.copy()
    b["emp_length"] = [value, None, "1 year"]
    _expect_error(b, schema, "unknown value")


@pytest.mark.parametrize("value", ["2001-01", "jan-2001", "January-2001", "Jan-01"])
def test_bad_earliest_cr_line_format(base, schema, value):
    b = base.copy()
    b["earliest_cr_line"] = [value, "Jan-2001", None]
    _expect_error(b, schema, "Mon-YYYY")


@pytest.mark.parametrize("column, value", [("purpose", "crypto"), ("purpose", None),
                                           ("verification_status", "verified"), ("verification_status", None)])
def test_nominal_without_bucket_rejects_unknown_and_null(base, schema, column, value):
    b = base.copy()
    b[column] = b[column].astype(object)
    b.iloc[0, b.columns.get_loc(column)] = value
    _expect_error(b, schema, "unknown value or null")


def test_text_column_with_a_number(base, schema):
    b = base.copy()
    b["purpose"] = b["purpose"].astype(object)
    b.iloc[0, b.columns.get_loc("purpose")] = 5
    _expect_error(b, schema, "expected text")


def test_duplicate_index_and_empty_input(base, schema):
    _expect_error(pd.concat([base, base.head(1)]), schema, "duplicate row index")
    _expect_error(base.iloc[0:0], schema, "no rows")


def test_all_problems_are_reported_at_once(base, schema):
    b = base.copy()
    b["emp_length"] = ["bad", "bad", "bad"]
    b[config.REFERENCE_DATE_FIELD] = [None, None, None]
    with pytest.raises(InputValidationError) as exc:
        validate_frame(b, schema)
    cols = {p["column"] for p in exc.value.problems}
    assert {"emp_length", config.REFERENCE_DATE_FIELD} <= cols and exc.value.n_total == 6


def test_non_dataframe_input_is_rejected(schema):
    with pytest.raises(TypeError):
        validate_frame([{"a": 1}], schema)
    with pytest.raises(TypeError):
        validate_records([1, 2], schema)