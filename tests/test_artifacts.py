"""Frozen artifacts: hashes, versions, structure, thresholds, pickle loading."""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from credit_risk import artifacts, config, legacy

EXPECTED_THRESHOLDS = {"xgb_a": 0.1573256254196167, "lr_a": 0.15448559820652008}


def test_library_versions_match_frozen_environment():
    installed = artifacts.check_library_versions()
    assert installed == config.EXPECTED_VERSIONS


@pytest.mark.parametrize("file_name", sorted(config.EXPECTED_SHA256))
def test_frozen_file_sha256(file_name):
    path = artifacts.verify_sha256(file_name)
    assert artifacts.sha256_file(path) == config.EXPECTED_SHA256[file_name]


def test_tampered_artifact_is_rejected(tmp_path, monkeypatch):
    name = config.FEATURE_CONFIG_FILE
    original = (config.models_dir() / name).read_bytes()
    (tmp_path / name).write_bytes(original + b" ")          # one extra byte, in a temp copy only
    monkeypatch.setenv(config.MODELS_DIR_ENV, str(tmp_path))
    with pytest.raises(artifacts.ArtifactError, match="SHA-256 mismatch"):
        artifacts.verify_sha256(name)


def test_missing_artifact_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv(config.MODELS_DIR_ENV, str(tmp_path))
    with pytest.raises(artifacts.ArtifactError, match="not found"):
        artifacts.verify_sha256(config.PREPROCESSOR_FILE)


def test_feature_config_has_62_raw_and_99_model_columns(feature_config):
    raw = feature_config[config.FEATURE_CONFIG_RAW_KEY]
    cols = feature_config[config.FEATURE_CONFIG_COLUMNS_KEY]
    assert len(raw) == len(set(raw)) == 62
    assert len(cols) == len(set(cols)) == 99


def test_preprocessor_is_the_legacy_class_and_main_is_restored(prep_bundle, feature_config):
    assert type(prep_bundle.preprocessor) is legacy.CreditPreprocessor
    assert prep_bundle.raw_features == feature_config[config.FEATURE_CONFIG_RAW_KEY]
    assert prep_bundle.output_columns == feature_config[config.FEATURE_CONFIG_COLUMNS_KEY]
    assert list(prep_bundle.preprocessor.feature_names_) == prep_bundle.output_columns
    assert not hasattr(sys.modules["__main__"], "CreditPreprocessor"), "__main__ was left modified"


def test_foreign_main_class_is_never_replaced(feature_config, monkeypatch):
    foreign = type("CreditPreprocessor", (), {})
    monkeypatch.setattr(sys.modules["__main__"], "CreditPreprocessor", foreign, raising=False)
    with pytest.raises(artifacts.ArtifactError, match="already exists"):
        artifacts.load_preprocessor(feature_config)
    assert sys.modules["__main__"].CreditPreprocessor is foreign


def test_xgb_model_uses_636_of_686_rounds(prep_bundle):
    m = artifacts.load_model("xgb_a", prep_bundle.output_columns)
    assert m.n_trees_used == config.XGB_BEST_ITERATION + 1 == 636
    assert m.info["rounds_in_file"] == 686
    assert m.model.num_features() == 99


@pytest.mark.parametrize("model_id, slope, intercept", [
    ("xgb_a", 0.9794809818267822, -1.8475223779678345),
    ("lr_a", 0.8999829292297363, -1.8955965042114258),
])
def test_platt_calibrator_is_frozen(prep_bundle, model_id, slope, intercept):
    m = artifacts.load_model(model_id, prep_bundle.output_columns)
    assert m.calibrator.n_features_in_ == 1
    assert float(m.calibrator.coef_[0, 0]) == pytest.approx(slope, rel=1e-9)
    assert float(m.calibrator.intercept_[0]) == pytest.approx(intercept, rel=1e-9)
    assert m.input_columns == prep_bundle.output_columns


@pytest.mark.parametrize("model_id", sorted(EXPECTED_THRESHOLDS))
def test_threshold_is_the_exact_frozen_value(model_id):
    entry = artifacts.load_thresholds(model_id)
    assert entry["threshold"] == EXPECTED_THRESHOLDS[model_id]
    assert repr(entry["threshold"]) == repr(EXPECTED_THRESHOLDS[model_id])
    assert entry["test_2015_used"] is False
    assert entry["rule"] == "flag = pd_calibrated >= threshold"


def test_unknown_model_id_is_rejected():
    with pytest.raises(ValueError):
        config.get_spec("rf_a")


def test_importing_the_package_is_light():
    """`import credit_risk` must not import heavy libraries or load artifacts."""
    src = Path(config.PACKAGE_DIR).parent
    code = ("import sys, credit_risk; "
            "print(sorted(m for m in ('xgboost', 'sklearn', 'pandas', 'joblib') if m in sys.modules))")
    env = {**os.environ, "PYTHONPATH": str(src)}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "[]"