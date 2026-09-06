"""Correction 3: threshold values must never be averaged across score scales.

The defect this file exists to prevent
--------------------------------------
An early Phase 5 summary averaged ``threshold_value_mean`` across all nine
models. Eight of them are scored through ``predict_proba`` and carry thresholds
in [0, 1]; the SVM is scored through ``decision_function`` and carries a signed
margin (observed values around -1.0). The average of those is a number that
corresponds to no operating point on either scale, and it surfaced as an
"average threshold" of -0.037 on CM1 and -0.063 on PC1 - impossible for a
probability, and therefore visibly wrong only by luck.

Threshold-dependent *performance* (MCC, F1, precision, recall, positive rate) is
comparable across models and may be aggregated. Raw threshold values may not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sdp.experiment import (
    ExperimentRecord,
    assert_single_threshold_scale,
    validate_results_frame,
)
from sdp.models import (
    MODEL_ORDER,
    MODEL_REGISTRY,
    SCALE_DECISION_FUNCTION,
    SCALE_PROBABILITY,
    SCORE_SCALES,
    build_estimator,
    score_scale,
)
from sdp.policy import DUPLICATE_POLICY_PRIMARY


def _row(model: str, scale: str, threshold: float) -> dict:
    return {
        "dataset": "CM1", "duplicate_policy": DUPLICATE_POLICY_PRIMARY,
        "model": model, "balancing": "none",
        "feature_config": "all_21_features", "threshold_policy": "mcc_max",
        "threshold_scale": scale, "threshold_value_mean": threshold,
        "random_seed": 42, "cv_scheme": "x", "preprocessing": "y",
        "primary_metric": "average_precision", "n_train": 1, "n_test": 1,
        "n_defective_train": 1, "n_defective_test": 1,
    }


# ---------------------------------------------------------------------------
# The declared scales
# ---------------------------------------------------------------------------
def test_score_scale_is_declared_for_every_registered_model() -> None:
    for name in MODEL_ORDER:
        assert score_scale(name) in SCORE_SCALES, name


def test_only_the_svm_uses_a_decision_function_scale() -> None:
    decision_function_models = [m for m in MODEL_ORDER
                                if score_scale(m) == SCALE_DECISION_FUNCTION]
    assert decision_function_models == ["svm"]


def test_the_declared_scale_matches_what_the_estimator_actually_exposes() -> None:
    """The registry must not drift from the estimators' real API.

    A model gaining or losing ``predict_proba`` would silently change the meaning
    of its stored thresholds, so the declaration is checked against reality.
    """
    for name in MODEL_ORDER:
        estimator = build_estimator(name)
        has_proba = hasattr(estimator, "predict_proba")
        expected = SCALE_PROBABILITY if has_proba else SCALE_DECISION_FUNCTION
        assert MODEL_REGISTRY[name].score_scale == expected, name


def test_svm_thresholds_are_not_forced_onto_a_probability_scale() -> None:
    """Decision 8 did not authorise calibration, so none is introduced.

    Converting SVM margins to probabilities would need Platt scaling - a
    modelling change, not a reporting fix - and is out of scope for Phase 5.
    """
    estimator = build_estimator("svm")
    assert not hasattr(estimator, "predict_proba")
    assert "probability" not in MODEL_REGISTRY["svm"].params


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------
def test_guard_allows_aggregation_within_one_scale() -> None:
    frame = pd.DataFrame([
        _row("random_forest", SCALE_PROBABILITY, 0.41),
        _row("logistic_regression", SCALE_PROBABILITY, 0.19),
    ])
    assert assert_single_threshold_scale(frame) == SCALE_PROBABILITY


def test_guard_refuses_aggregation_across_scales() -> None:
    """The exact situation that produced the impossible negative average."""
    frame = pd.DataFrame([
        _row("random_forest", SCALE_PROBABILITY, 0.11),
        _row("svm", SCALE_DECISION_FUNCTION, -1.0004),
    ])
    with pytest.raises(ValueError, match="mixed score scales"):
        assert_single_threshold_scale(frame)


def test_the_defect_reproduces_without_the_guard() -> None:
    """Demonstrates that the bug was real, so the guard is not hypothetical."""
    frame = pd.DataFrame([
        _row("random_forest", SCALE_PROBABILITY, 0.1145),
        _row("logistic_regression", SCALE_PROBABILITY, 0.0693),
        _row("svm", SCALE_DECISION_FUNCTION, -1.0004),
    ])
    naive_mean = frame["threshold_value_mean"].mean()
    assert naive_mean < 0, "the mixed-scale average is negative"
    # A probability threshold can never be negative, so the number is impossible.
    probability_only = frame[frame["threshold_scale"] == SCALE_PROBABILITY]
    assert probability_only["threshold_value_mean"].mean() > 0


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
def test_threshold_scale_is_set_automatically_on_every_record() -> None:
    for name in MODEL_ORDER:
        record = ExperimentRecord(
            dataset="CM1", duplicate_policy=DUPLICATE_POLICY_PRIMARY,
            model=name, balancing="none", feature_config="all_21_features",
        )
        assert record.threshold_scale == score_scale(name), name


def test_results_table_requires_threshold_scale() -> None:
    frame = pd.DataFrame([_row("random_forest", SCALE_PROBABILITY, 0.4)])
    frame = frame.drop(columns=["threshold_scale"])
    with pytest.raises(ValueError, match="missing required columns"):
        validate_results_frame(frame)


def test_results_table_rejects_an_unknown_scale() -> None:
    frame = pd.DataFrame([_row("random_forest", "logit", 0.4)])
    with pytest.raises(ValueError, match="unknown threshold_scale"):
        validate_results_frame(frame)


# ---------------------------------------------------------------------------
# The stored results
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
class TestStoredResults:
    def _load(self) -> pd.DataFrame:
        from sdp.config import MODEL_RESULTS_CSV

        if not MODEL_RESULTS_CSV.is_file():
            pytest.skip("run scripts/05_run_thresholded_experiments.py first")
        return pd.read_csv(MODEL_RESULTS_CSV)

    def test_every_row_carries_a_valid_scale(self) -> None:
        frame = self._load()
        assert frame["threshold_scale"].notna().all()
        assert set(frame["threshold_scale"]) <= set(SCORE_SCALES)

    def test_scale_agrees_with_the_registry(self) -> None:
        frame = self._load()
        expected = frame["model"].map(score_scale)
        assert (frame["threshold_scale"] == expected).all()

    def test_no_probability_threshold_is_negative(self) -> None:
        """The direct check for the defect, on the stored data."""
        frame = self._load()
        probability = frame[
            (frame["threshold_scale"] == SCALE_PROBABILITY)
            & frame["threshold_value_mean"].notna()
        ]
        assert (probability["threshold_value_mean"] >= 0).all(), (
            "a probability-scale threshold is negative - scales have been mixed"
        )
        assert (probability["threshold_value_mean"] <= 1).all()

    def test_aggregating_thresholds_over_all_models_is_blocked(self) -> None:
        frame = self._load()
        subset = frame[(frame["dataset"] == "PC1")
                       & (frame["threshold_policy"] == "budget_top20")]
        with pytest.raises(ValueError, match="mixed score scales"):
            assert_single_threshold_scale(subset)

    def test_performance_metrics_may_still_be_aggregated_across_models(self) -> None:
        """The sanctioned alternative must work and give sensible values."""
        frame = self._load()
        subset = frame[frame["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY]
        summary = subset.groupby("threshold_policy", observed=True)[
            ["cv_mcc_mean", "cv_f1_mean", "cv_precision_mean", "cv_recall_mean",
             "realised_positive_rate_mean"]].mean()
        assert len(summary) == 5
        assert summary.notna().all().all()
        for column in summary.columns:
            assert (summary[column] >= -1).all() and (summary[column] <= 1).all()


# ---------------------------------------------------------------------------
# The fixed policy must mean the estimator's OWN default rule
# ---------------------------------------------------------------------------
def test_fixed_policy_is_scale_aware() -> None:
    """0.5 on a signed margin is not a neutral cutoff.

    Regression test for a real defect: `fixed_0.5` applied 0.5 to the SVM's
    decision-function margin, which is far stricter than `SVC.predict`
    (margin >= 0) and understated SVM recall on four datasets.
    """
    from sdp.thresholds import NEUTRAL_CUTOFF, select_threshold

    y = np.array([0, 1, 0, 1])
    scores = np.array([-1.0, 0.4, -0.6, 0.9])

    assert select_threshold(y, scores, "fixed_0.5", SCALE_PROBABILITY) == 0.5
    assert select_threshold(y, scores, "fixed_0.5", SCALE_DECISION_FUNCTION) == 0.0
    assert NEUTRAL_CUTOFF[SCALE_PROBABILITY] == 0.5
    assert NEUTRAL_CUTOFF[SCALE_DECISION_FUNCTION] == 0.0


def test_fixed_policy_reproduces_the_estimator_decision_rule() -> None:
    """For each scale, fixed_0.5 must agree with the estimator's own predict()."""
    from sklearn.svm import SVC

    from sdp.thresholds import apply_threshold, select_threshold

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = (X[:, 0] > 0).astype(int)
    model = SVC(kernel="rbf").fit(X, y)

    margins = model.decision_function(X)
    threshold = select_threshold(y, margins, "fixed_0.5", SCALE_DECISION_FUNCTION)
    np.testing.assert_array_equal(apply_threshold(margins, threshold),
                                  model.predict(X))
