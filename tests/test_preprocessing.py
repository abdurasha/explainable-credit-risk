"""Shared preprocessing path: frozen 99-column order, transform only, batch-independent results."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk import legacy
from credit_risk.preprocessing import build_features, to_legacy_frame
from credit_risk.validation import validate_frame, validate_records

from conftest import as_record


@pytest.fixture(scope="module")
def batch_matrix(golden_input, schema, prep_bundle):
    return build_features(validate_frame(golden_input, schema), schema, prep_bundle)


@pytest.fixture(scope="module")
def plain_notebook_matrix(golden, schema, prep_bundle):
    """Reference: the notebook's own transform on the whole 2000-row batch (no anchor row)."""
    raw = golden[list(prep_bundle.raw_features)].copy()
    for c in raw.columns:
        raw[c] = raw[c].astype("float32") if c in schema.numeric else raw[c].astype("category")
    prepared = legacy.prepare_features(raw, pd.to_datetime(golden["issue_d"], format="%b-%Y"),
                                       list(prep_bundle.raw_features))
    return prepared, prep_bundle.preprocessor.transform(prepared).to_numpy(np.float32)


def test_matrix_layout_is_frozen(batch_matrix, feature_config, predictors, golden):
    fm = batch_matrix
    assert fm.X.shape == (len(golden), 99) and fm.X.dtype == np.float32 and fm.X.flags["C_CONTIGUOUS"]
    assert list(fm.columns) == feature_config["columns_A"]
    for p in predictors.values():
        assert list(fm.columns) == p._model.input_columns
    assert fm.index.equals(golden.index)
    assert np.isfinite(fm.X).all()


def test_legacy_frame_dtypes_match_training_data(golden_input, schema):
    raw = to_legacy_frame(validate_frame(golden_input.head(5), schema), schema)
    for c in schema.raw_features:
        expected = "float32" if c in schema.numeric else "category"
        assert str(raw[c].dtype) == expected, c


def test_batch_equals_plain_notebook_transform(batch_matrix, plain_notebook_matrix):
    np.testing.assert_array_equal(batch_matrix.X, plain_notebook_matrix[1])


def test_single_records_equal_batch_rows(batch_matrix, golden_input, schema, prep_bundle):
    for i in range(0, len(golden_input), 40):            # 50 rows spread over the fixture
        rec = as_record(golden_input.iloc[i])
        x = build_features(validate_records(rec, schema), schema, prep_bundle).X
        np.testing.assert_array_equal(x[0], batch_matrix.X[i], err_msg=f"row {i}")


@pytest.mark.parametrize("n", [1, 2, 3, 5, 17])
def test_small_batches_equal_batch_rows(batch_matrix, golden_input, schema, prep_bundle, n):
    x = build_features(validate_frame(golden_input.iloc[:n], schema), schema, prep_bundle).X
    np.testing.assert_array_equal(x, batch_matrix.X[:n])


def test_anchor_is_needed_without_it_one_row_takes_the_float32_path(plain_notebook_matrix, prep_bundle):
    """Documents the legacy dtype behaviour the anchor row neutralises (see preprocessing.py)."""
    prepared, X_batch = plain_notebook_matrix
    diffs = [np.abs(prep_bundle.preprocessor.transform(prepared.iloc[[i]]).to_numpy(np.float32) - X_batch[i]).max()
             for i in range(20)]
    assert max(diffs) > 0


def test_input_order_and_index_labels_are_kept(golden_input, schema, prep_bundle, batch_matrix):
    shuffled = golden_input.sample(frac=1.0, random_state=0)
    fm = build_features(validate_frame(shuffled, schema), schema, prep_bundle)
    assert fm.index.equals(shuffled.index)
    pos = batch_matrix.index.get_indexer(shuffled.index)
    np.testing.assert_array_equal(fm.X, batch_matrix.X[pos])


def test_no_fit_on_the_preprocessing_path(forbid_fit, golden_input, schema, prep_bundle):
    fm = build_features(validate_frame(golden_input.head(50), schema), schema, prep_bundle)
    assert fm.X.shape == (50, 99)