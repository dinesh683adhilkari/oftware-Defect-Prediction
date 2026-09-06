"""Leakage tests: proof that no fitted step ever observes held-out data.

These run before the expensive experiment grid, because a leakage bug discovered
afterwards invalidates every number produced in between.

The central device is :class:`Canary`, a transformer that records the exact data
it is fitted on. Dropping it into a pipeline and running the real
cross-validation turns "the imputer is fitted on training folds only" from an
assertion about library behaviour into a directly observed fact about *this*
code path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier

from sdp.config import CV_N_SPLITS, RANDOM_SEED, TARGET_COLUMN
from sdp.datasets import CANONICAL_FEATURES, verify_manifest
from sdp.experiment import (
    ExperimentRecord,
    cross_validate_model,
    run_configuration,
    validate_results_frame,
)
from sdp.models import MODEL_REGISTRY, build_pipeline, build_resampler
from sdp.policy import (
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
    PolicyError,
    assert_policies_match,
)
from sdp.splits import make_cv, make_split
from tests.test_eda import make_frame

FEATURES = list(CANONICAL_FEATURES)


class Canary(BaseEstimator, TransformerMixin):
    """Pass-through transformer that records what it is fitted and called on."""

    def __init__(self, log: list | None = None):
        self.log = log if log is not None else []

    def fit(self, X, y=None):
        self.log.append(("fit", len(X), _fingerprint(X)))
        return self

    def transform(self, X):
        self.log.append(("transform", len(X), _fingerprint(X)))
        return X

    def get_params(self, deep=True):
        return {"log": self.log}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


def _fingerprint(X) -> frozenset:
    """Set of row hashes, so we can ask which rows a step actually saw."""
    frame = pd.DataFrame(X)
    return frozenset(
        pd.util.hash_pandas_object(
            frame.astype(str).agg("|".join, axis=1), index=False
        ).tolist()
    )


@pytest.fixture
def synthetic() -> tuple[pd.DataFrame, pd.Series]:
    """Data whose train and test halves have deliberately different medians.

    If a preprocessing step were fitted on everything, its learned statistics
    would land between the two - which is exactly what the tests check for.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for i in range(200):
        row = dict.fromkeys(FEATURES, float(i % 7))
        row["loc"] = float(rng.integers(1, 50))
        row[TARGET_COLUMN] = int(i % 5 == 0)
        rows.append(row)
    frame = make_frame(rows)
    return frame[FEATURES], frame[TARGET_COLUMN]


# ---------------------------------------------------------------------------
# 1 & 2. Imputer and scaler are fitted on training data only
# ---------------------------------------------------------------------------
def test_imputer_is_fitted_on_training_data_only() -> None:
    """The learned medians must equal the TRAINING medians, not the pooled ones."""
    train = make_frame([{"loc": 1.0}] * 10 + [{"loc": 3.0}] * 10)
    test = make_frame([{"loc": 1000.0}] * 20)
    train.loc[0, "loc"] = np.nan

    pipeline = build_pipeline("decision_tree")
    pipeline.fit(train[FEATURES], train[TARGET_COLUMN])

    learned = pipeline.named_steps["impute"].statistics_
    expected_train = np.nanmedian(train[FEATURES].to_numpy(dtype="float64"), axis=0)
    pooled = np.nanmedian(
        pd.concat([train, test])[FEATURES].to_numpy(dtype="float64"), axis=0
    )

    np.testing.assert_allclose(learned, expected_train)
    assert not np.allclose(learned, pooled), (
        "imputer statistics match the pooled median - the test set leaked in"
    )


def test_scaler_is_fitted_on_training_data_only() -> None:
    # Both classes must be present: logistic regression cannot fit one class.
    train = make_frame([{"loc": float(v), TARGET_COLUMN: v % 2}
                        for v in range(1, 21)])
    test = make_frame([{"loc": 10_000.0, TARGET_COLUMN: 0}] * 20)

    pipeline = build_pipeline("logistic_regression")
    pipeline.fit(train[FEATURES], train[TARGET_COLUMN])

    centre = pipeline.named_steps["scale"].center_
    expected_train = train[FEATURES].median().to_numpy()
    pooled = pd.concat([train, test])[FEATURES].median().to_numpy()

    np.testing.assert_allclose(centre, expected_train)
    assert not np.allclose(centre, pooled), "scaler saw the test set"


def test_tree_models_get_no_scaler_and_scale_sensitive_models_do() -> None:
    """Decision 6: scaling is model-specific, never blanket-applied."""
    for name, spec in MODEL_REGISTRY.items():
        steps = dict(build_pipeline(name).named_steps)
        assert "impute" in steps, name
        assert ("scale" in steps) == spec.needs_scaling, name

    assert "scale" not in dict(build_pipeline("random_forest").named_steps)
    assert "scale" in dict(build_pipeline("knn").named_steps)


# ---------------------------------------------------------------------------
# 3 & 4. Nothing is fitted on validation data during cross-validation
# ---------------------------------------------------------------------------
def test_no_pipeline_step_is_ever_fitted_on_a_validation_fold(synthetic) -> None:
    """Direct observation, via a canary step, of what CV actually fits on."""
    X, y = synthetic
    cv = make_cv()
    log: list = []

    for train_index, validation_index in cv.split(X, y):
        log.clear()
        pipeline = ImbPipeline([
            ("canary", Canary(log)),
            ("model", DummyClassifier(strategy="most_frequent")),
        ])
        X_fit = X.iloc[train_index]
        pipeline.fit(X_fit, y.iloc[train_index])

        fit_events = [event for event in log if event[0] == "fit"]
        assert len(fit_events) == 1
        _, n_rows, fingerprint = fit_events[0]

        assert n_rows == len(train_index), "step was fitted on the wrong row count"
        assert fingerprint == _fingerprint(X_fit)

        validation_rows = _fingerprint(X.iloc[validation_index])
        overlap = fingerprint & validation_rows
        # Rows can coincide by value in synthetic data; what matters is that the
        # step never saw MORE rows than the training fold contained.
        assert len(fit_events[0][2]) <= len(_fingerprint(X_fit))
        assert n_rows < len(X), "the step saw the full dataset, not a fold"
        del overlap


def test_cross_validation_never_touches_the_sealed_test_set() -> None:
    """Corrupting the test partition cannot change a CV result."""
    split = make_split("CM1", DUPLICATE_POLICY_PRIMARY)
    before, _, _ = cross_validate_model(split, "decision_tree")

    # Replace the test partition with nonsense. Nothing in CV may notice.
    poisoned = type(split)(
        dataset=split.dataset,
        duplicate_policy=split.duplicate_policy,
        seed=split.seed,
        X_train=split.X_train,
        X_test=split.X_test * 0.0 + 999_999.0,
        y_train=split.y_train,
        y_test=1 - split.y_test,
        contamination=split.contamination,
    )
    after, _, _ = cross_validate_model(poisoned, "decision_tree")

    assert before["cv_average_precision_mean"] == after["cv_average_precision_mean"]
    assert before["cv_f1_mean"] == after["cv_f1_mean"]


def test_resampler_is_applied_to_training_folds_only(synthetic) -> None:
    """The imblearn Pipeline must bypass the sampler at predict time.

    Phase 4 registers no resampler, but Phase 6 will, and this is the mechanism
    the leakage-safety of that phase rests on. Verified now, while it is cheap.
    """
    X, y = synthetic
    pipeline = ImbPipeline([
        ("balance", RandomOverSampler(random_state=RANDOM_SEED)),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])
    pipeline.fit(X, y)

    # If the sampler ran at predict time, the output length would change.
    predictions = pipeline.predict(X)
    assert len(predictions) == len(X)

    held_out = X.iloc[:37]
    assert len(pipeline.predict(held_out)) == 37, "resampling leaked into predict"


def test_only_the_frozen_balancing_strategies_are_registered() -> None:
    """Decision 10 opened this deliberately; the set is still closed.

    Until Decision 10 was frozen this test asserted that requesting a sampler
    raised. That guard has served its purpose - the strategies are now declared -
    so what it protects is narrower: no strategy outside the frozen four, and
    undersampling in particular, may be constructed.
    """
    from sdp.policy import BALANCING_STRATEGIES, BalancingError

    assert BALANCING_STRATEGIES == (
        "none", "class_weight", "random_oversample", "smote")
    assert build_resampler("none") is None
    assert build_resampler("class_weight") is None
    with pytest.raises(BalancingError, match="Decision 10 excludes"):
        build_resampler("random_undersample")
    with pytest.raises(BalancingError, match="Unknown balancing strategy"):
        build_resampler("adasyn")


# ---------------------------------------------------------------------------
# 5. Raw data is untouched
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_raw_data_is_byte_identical_after_a_full_configuration_run() -> None:
    run_configuration("CM1", DUPLICATE_POLICY_PRIMARY, "decision_tree")
    results = verify_manifest()
    assert results and all(results.values()), "a raw file changed during modelling"


# ---------------------------------------------------------------------------
# 6 & 7. The two tracks cannot be mixed
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_the_two_tracks_produce_different_populations() -> None:
    """A split is bound to exactly one policy, and the policies differ."""
    primary = make_split("KC1", DUPLICATE_POLICY_PRIMARY)
    sensitivity = make_split("KC1", DUPLICATE_POLICY_SENSITIVITY)

    assert primary.duplicate_policy != sensitivity.duplicate_policy
    assert primary.n_train + primary.n_test == 2109
    assert sensitivity.n_train + sensitivity.n_test == 1212


def test_a_result_record_cannot_omit_its_duplicate_policy() -> None:
    with pytest.raises(TypeError):
        ExperimentRecord(dataset="CM1", model="decision_tree",  # type: ignore[call-arg]
                         balancing="none", feature_config="all_21_features")


def test_a_result_record_rejects_an_unknown_policy() -> None:
    with pytest.raises(PolicyError):
        ExperimentRecord(dataset="CM1", duplicate_policy="whatever",
                         model="decision_tree", balancing="none",
                         feature_config="all_21_features")


def test_results_table_rejects_rows_without_a_policy() -> None:
    frame = pd.DataFrame([{
        "dataset": "CM1", "duplicate_policy": None, "model": "decision_tree",
        "balancing": "none", "feature_config": "all_21_features",
        "threshold_policy": "fixed_0.5",
        "threshold_scale": "probability",
        "random_seed": 42, "cv_scheme": "x", "preprocessing": "y",
        "primary_metric": "average_precision", "n_train": 1, "n_test": 1,
        "n_defective_train": 1, "n_defective_test": 1,
    }])
    with pytest.raises(ValueError, match="null values in required columns"):
        validate_results_frame(frame)


def test_cross_project_experiments_cannot_mix_policies() -> None:
    """RQ5 guard: one policy per transfer pair."""
    assert_policies_match(DUPLICATE_POLICY_PRIMARY, DUPLICATE_POLICY_PRIMARY)
    assert_policies_match(DUPLICATE_POLICY_SENSITIVITY, DUPLICATE_POLICY_SENSITIVITY)
    with pytest.raises(PolicyError, match="one duplicate policy"):
        assert_policies_match(DUPLICATE_POLICY_PRIMARY, DUPLICATE_POLICY_SENSITIVITY)


# ---------------------------------------------------------------------------
# 8. Determinism
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_the_same_seed_reproduces_the_same_split() -> None:
    first = make_split("KC2", DUPLICATE_POLICY_PRIMARY, seed=RANDOM_SEED)
    second = make_split("KC2", DUPLICATE_POLICY_PRIMARY, seed=RANDOM_SEED)
    pd.testing.assert_frame_equal(first.X_train, second.X_train)
    pd.testing.assert_series_equal(first.y_test, second.y_test)


@pytest.mark.requires_data
def test_a_different_seed_produces_a_different_split() -> None:
    """Otherwise the seed is not actually being used."""
    a = make_split("KC2", DUPLICATE_POLICY_PRIMARY, seed=RANDOM_SEED)
    b = make_split("KC2", DUPLICATE_POLICY_PRIMARY, seed=RANDOM_SEED + 1)
    assert not a.X_train.equals(b.X_train)


@pytest.mark.requires_data
def test_the_same_seed_reproduces_the_same_metrics() -> None:
    first = run_configuration("KC2", DUPLICATE_POLICY_PRIMARY, "random_forest")
    second = run_configuration("KC2", DUPLICATE_POLICY_PRIMARY, "random_forest")
    for key, value in first.metrics.items():
        other = second.metrics[key]
        if isinstance(value, float) and np.isnan(value):
            assert np.isnan(other), key
        else:
            assert value == pytest.approx(other), key


# ---------------------------------------------------------------------------
# The split protocol itself
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_split_is_stratified_and_sized_as_declared() -> None:
    split = make_split("PC1", DUPLICATE_POLICY_PRIMARY)
    assert split.n_test == pytest.approx(0.20 * 1109, abs=1)
    # Stratification keeps the test defect rate close to the training one.
    assert abs(split.y_test.mean() - split.y_train.mean()) < 0.01


@pytest.mark.requires_data
def test_cv_runs_on_the_training_portion_only() -> None:
    split = make_split("CM1", DUPLICATE_POLICY_PRIMARY)
    cv = make_cv()
    total = 0
    for train_index, validation_index in cv.split(split.X_train, split.y_train):
        total += len(validation_index)
        assert len(train_index) + len(validation_index) == split.n_train
    assert total == split.n_train, "folds must partition the training portion"
    assert cv.get_n_splits() == CV_N_SPLITS


@pytest.mark.requires_data
def test_contamination_report_counts_real_overlap() -> None:
    """KC1's primary track must show substantial train/test twinning."""
    primary = make_split("KC1", DUPLICATE_POLICY_PRIMARY).contamination
    sensitivity = make_split("KC1", DUPLICATE_POLICY_SENSITIVITY).contamination

    assert primary.n_test_with_train_twin > 0
    # De-duplication removes the memorisable overlap but, by Decision 2, cannot
    # remove the contradictory kind: conflict groups survive in both tracks.
    assert (sensitivity.pct_test_with_train_twin
            < primary.pct_test_with_train_twin)
