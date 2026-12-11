"""Load and verify the frozen artifacts of the Scenario A inference pipeline.

Read-only: files are hashed and loaded, never written. Nothing here fits,
refits, recalibrates or applies prior correction.

Every loader verifies SHA-256 BEFORE unpickling and checks structure AFTER
loading. Any mismatch raises ArtifactError: a frozen artifact that does not
look exactly as recorded must stop inference, not be worked around.

Notes on fields that exist in the artifacts but are deliberately NOT used:
  - lr_application_v1.joblib["threshold"], xgb meta["validation_metrics"]["thr_maxF1"]:
    old thresholds from TASK 03 / TASK 06 on a different score scale.
    Thresholds come only from thresholds_v1.json (load_thresholds).
  - "prior_correction" in the LR bundle and XGB meta: superseded by Platt,
    which was fitted on the raw (uncorrected) logit. Applying both would be a
    double correction.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version as dist_version
from pathlib import Path
from typing import Any, Iterator

import joblib
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from . import config, legacy


class ArtifactError(RuntimeError):
    """A frozen artifact is missing, altered or inconsistent with the others."""


# Label each calibrator stores in its "model" field.
_CALIBRATOR_MODEL_LABEL = {"xgb_a": "XGB A", "lr_a": "LR A"}
_LEGACY_CLASS_NAME = "CreditPreprocessor"


# ------------------------------------------------------------------ basics
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_path(file_name: str) -> Path:
    path = config.models_dir() / file_name
    if not path.is_file():
        raise ArtifactError(f"Artifact not found: {path}")
    return path


def verify_sha256(file_name: str) -> Path:
    """Return the artifact path after checking its SHA-256 against config.EXPECTED_SHA256."""
    path = _artifact_path(file_name)
    expected = config.EXPECTED_SHA256.get(file_name)
    if expected is None:
        raise ArtifactError(f"No expected SHA-256 registered for {file_name}")
    actual = sha256_file(path)
    if actual != expected:
        raise ArtifactError(f"SHA-256 mismatch for {file_name}: expected {expected}, got {actual}")
    return path


def check_library_versions() -> dict[str, str]:
    """Installed versions must equal the ones the pickles were written with."""
    installed, bad = {}, []
    for dist, expected in config.EXPECTED_VERSIONS.items():
        try:
            installed[dist] = dist_version(dist)
        except PackageNotFoundError:
            installed[dist] = "not installed"
        if installed[dist] != expected:
            bad.append(f"{dist}: expected {expected}, installed {installed[dist]}")
    if bad:
        raise ArtifactError("Library versions differ from the frozen environment: " + "; ".join(bad))
    return installed


@contextlib.contextmanager
def _legacy_class_registered_in_main() -> Iterator[None]:
    """Temporarily expose legacy.CreditPreprocessor as __main__.CreditPreprocessor.

    The preprocessor was pickled in the notebook, so the pickle refers to
    __main__.CreditPreprocessor (Step 2b, variant A). The name is registered only
    for the duration of the load and the previous state of __main__ is restored.
    A DIFFERENT object already bound to that name is never replaced silently.
    """
    main = sys.modules["__main__"]
    missing = object()
    previous = getattr(main, _LEGACY_CLASS_NAME, missing)
    if previous is not missing and previous is not legacy.CreditPreprocessor:
        raise ArtifactError(
            f"__main__.{_LEGACY_CLASS_NAME} already exists and is not credit_risk.legacy.{_LEGACY_CLASS_NAME} "
            "(for example the class defined in a notebook kernel). Load artifacts from a fresh process/kernel."
        )
    setattr(main, _LEGACY_CLASS_NAME, legacy.CreditPreprocessor)
    try:
        yield
    finally:
        if previous is missing:
            if hasattr(main, _LEGACY_CLASS_NAME):
                delattr(main, _LEGACY_CLASS_NAME)
        else:
            setattr(main, _LEGACY_CLASS_NAME, previous)


# ---------------------------------------------------------- feature config
def load_feature_config() -> dict[str, Any]:
    path = verify_sha256(config.FEATURE_CONFIG_FILE)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    raw = cfg.get(config.FEATURE_CONFIG_RAW_KEY)
    cols = cfg.get(config.FEATURE_CONFIG_COLUMNS_KEY)
    if not isinstance(raw, list) or len(raw) != config.N_RAW_FEATURES or len(set(raw)) != len(raw):
        raise ArtifactError(f"{config.FEATURE_CONFIG_RAW_KEY}: expected {config.N_RAW_FEATURES} unique names")
    if not isinstance(cols, list) or len(cols) != config.N_MODEL_FEATURES or len(set(cols)) != len(cols):
        raise ArtifactError(f"{config.FEATURE_CONFIG_COLUMNS_KEY}: expected {config.N_MODEL_FEATURES} unique names")
    return cfg


# ------------------------------------------------------------ preprocessor
@dataclass(frozen=True)
class PreprocessorBundle:
    preprocessor: legacy.CreditPreprocessor
    raw_features: list[str]            # 62 raw input columns, frozen order
    output_columns: list[str]          # 99 model columns, frozen order
    info: dict[str, Any] = field(default_factory=dict)


def load_preprocessor(feature_config: dict[str, Any]) -> PreprocessorBundle:
    path = verify_sha256(config.PREPROCESSOR_FILE)
    with _legacy_class_registered_in_main():
        art = joblib.load(path)

    prep = art.get("preprocessor")
    if type(prep) is not legacy.CreditPreprocessor:
        raise ArtifactError(f"Unexpected preprocessor type: {type(prep)!r}")
    if art.get("scenario") != "A_application_time":
        raise ArtifactError(f"Unexpected preprocessor scenario: {art.get('scenario')!r}")
    raw, cols = list(art["raw_features"]), list(art["output_columns"])
    if raw != feature_config[config.FEATURE_CONFIG_RAW_KEY]:
        raise ArtifactError("Preprocessor raw_features differ from feature_config features_A_raw")
    if cols != feature_config[config.FEATURE_CONFIG_COLUMNS_KEY]:
        raise ArtifactError("Preprocessor output_columns differ from feature_config columns_A")
    if list(prep.feature_names_) != cols:
        raise ArtifactError("preprocessor.feature_names_ differ from output_columns")
    for attr in ("numeric_", "nominal_", "indicator_groups_", "fill_", "log_cols_", "lo_", "hi_", "scaler_", "ohe_"):
        if not hasattr(prep, attr):
            raise ArtifactError(f"Preprocessor is not fitted: missing attribute {attr}")
    info = {k: art.get(k) for k in ("scenario", "fitted_on", "versions", "created")}
    return PreprocessorBundle(preprocessor=prep, raw_features=raw, output_columns=cols, info=info)


# ------------------------------------------------------------------ models
@dataclass(frozen=True)
class ModelBundle:
    spec: config.ModelSpec
    model: Any                          # xgb.Booster or sklearn LogisticRegression
    calibrator: LogisticRegression      # Platt: input = logit(clip(p_raw)), shape (n, 1)
    input_columns: list[str]            # must equal the preprocessor output_columns
    n_trees_used: int | None            # XGBoost only: iteration_range=(0, n_trees_used)
    info: dict[str, Any] = field(default_factory=dict)


def _load_calibrator(spec: config.ModelSpec) -> tuple[LogisticRegression, dict[str, Any]]:
    path = verify_sha256(spec.calibrator_file)
    art = joblib.load(path)
    cal = art.get("calibrator")
    if not isinstance(cal, LogisticRegression):
        raise ArtifactError(f"{spec.calibrator_file}: calibrator is not a LogisticRegression")
    if art.get("model") != _CALIBRATOR_MODEL_LABEL[spec.model_id]:
        raise ArtifactError(f"{spec.calibrator_file}: belongs to {art.get('model')!r}, not {spec.model_id}")
    if art.get("test_2015_used") is not False:
        raise ArtifactError(f"{spec.calibrator_file}: test_2015_used is not False")
    if getattr(cal, "n_features_in_", None) != 1 or list(cal.classes_) != [0, 1]:
        raise ArtifactError(f"{spec.calibrator_file}: expected 1 input feature and classes [0, 1]")
    if not (math.isclose(float(cal.coef_[0, 0]), float(art["slope"]), rel_tol=1e-6)
            and math.isclose(float(cal.intercept_[0]), float(art["intercept"]), rel_tol=1e-6)):
        raise ArtifactError(f"{spec.calibrator_file}: calibrator coefficients differ from stored slope/intercept")
    info = {k: art.get(k) for k in ("method", "input_definition", "apply", "slope", "intercept",
                                    "fit_period", "known_limitation", "created")}
    return cal, info


def _load_xgboost(spec: config.ModelSpec, output_columns: list[str]) -> tuple[xgb.Booster, int, dict[str, Any]]:
    meta_path = verify_sha256(spec.meta_file)
    model_path = verify_sha256(spec.model_file)
    meta = joblib.load(meta_path)
    if meta.get("best_iteration") != config.XGB_BEST_ITERATION:
        raise ArtifactError(f"XGB best_iteration {meta.get('best_iteration')} != {config.XGB_BEST_ITERATION}")
    n_trees = int(meta["n_trees_used"])
    if n_trees != config.XGB_BEST_ITERATION + 1:
        raise ArtifactError(f"XGB n_trees_used {n_trees} != best_iteration + 1")
    if list(meta["feature_names"]) != output_columns or meta.get("n_features") != len(output_columns):
        raise ArtifactError("XGB meta feature_names differ from preprocessor output_columns")
    if meta.get("training_config", {}).get("test_2015_used") is not False:
        raise ArtifactError("XGB meta: training_config.test_2015_used is not False")
    booster = xgb.Booster()
    booster.load_model(str(model_path))
    if booster.num_features() != len(output_columns):
        raise ArtifactError(f"XGB booster expects {booster.num_features()} features, not {len(output_columns)}")
    if booster.feature_names and list(booster.feature_names) != output_columns:
        raise ArtifactError("XGB booster feature_names differ from output_columns")
    if booster.num_boosted_rounds() < n_trees:
        raise ArtifactError(f"XGB booster has {booster.num_boosted_rounds()} rounds < n_trees_used {n_trees}")
    info = {"run_name": meta.get("run_name"), "best_iteration": meta["best_iteration"],
            "n_trees_used": n_trees, "rounds_in_file": booster.num_boosted_rounds(),
            "versions": meta.get("versions"), "created": meta.get("created")}
    return booster, n_trees, info


def _load_logreg(spec: config.ModelSpec, output_columns: list[str]) -> tuple[LogisticRegression, dict[str, Any]]:
    path = verify_sha256(spec.model_file)
    art = joblib.load(path)
    model = art.get("model")
    if not isinstance(model, LogisticRegression):
        raise ArtifactError(f"{spec.model_file}: model is not a LogisticRegression")
    if art.get("scenario") != "A_application_time":
        raise ArtifactError(f"{spec.model_file}: unexpected scenario {art.get('scenario')!r}")
    if list(art["input_columns"]) != output_columns or model.n_features_in_ != len(output_columns):
        raise ArtifactError(f"{spec.model_file}: input_columns differ from preprocessor output_columns")
    if list(model.classes_) != [0, 1]:
        raise ArtifactError(f"{spec.model_file}: expected classes [0, 1]")
    info = {"hyperparameters": art.get("hyperparameters"), "trained_on": art.get("trained_on"),
            "versions": art.get("versions"), "created": art.get("created")}
    return model, info


def load_model(model_id: str, output_columns: list[str]) -> ModelBundle:
    spec = config.get_spec(model_id)
    calibrator, cal_info = _load_calibrator(spec)
    if spec.kind == "xgboost":
        model, n_trees, info = _load_xgboost(spec, output_columns)
    elif spec.kind == "sklearn_logreg":
        (model, info), n_trees = _load_logreg(spec, output_columns), None
    else:
        raise ArtifactError(f"Unsupported model kind {spec.kind!r}")
    info = {**info, "calibrator": cal_info,
            "sha256": {f: config.EXPECTED_SHA256[f]
                       for f in (spec.model_file, spec.meta_file, spec.calibrator_file) if f}}
    return ModelBundle(spec=spec, model=model, calibrator=calibrator,
                       input_columns=list(output_columns), n_trees_used=n_trees, info=info)


# -------------------------------------------------------------- thresholds
def load_thresholds(model_id: str) -> dict[str, Any]:
    """Frozen decision threshold for one model, from thresholds_v1.json (Step 3).

    The entry must name the exact model and calibrator files by SHA-256, so a
    threshold can never be applied to a different model or calibrator.
    """
    spec = config.get_spec(model_id)
    path = config.models_dir() / config.THRESHOLDS_FILE
    if not path.is_file():
        raise ArtifactError(f"Thresholds file not found: {path} (it is created in Step 3)")
    data = json.loads(path.read_text(encoding="utf-8"))
    entry = data.get("thresholds", {}).get(model_id)
    if entry is None:
        raise ArtifactError(f"No threshold for {model_id!r} in {path.name}")
    thr = entry.get("threshold")
    if not isinstance(thr, float) or not (0.0 < thr < 1.0):
        raise ArtifactError(f"{model_id}: threshold must be a float in (0, 1), got {thr!r}")
    if entry.get("test_2015_used") is not False:
        raise ArtifactError(f"{model_id}: test_2015_used is not False")
    if entry.get("base_model_sha256") != config.EXPECTED_SHA256[spec.model_file]:
        raise ArtifactError(f"{model_id}: base_model_sha256 does not match the frozen model")
    if entry.get("calibrator_sha256") != config.EXPECTED_SHA256[spec.calibrator_file]:
        raise ArtifactError(f"{model_id}: calibrator_sha256 does not match the frozen calibrator")
    return entry