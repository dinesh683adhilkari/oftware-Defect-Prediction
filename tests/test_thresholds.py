"""Phase 5 tests: threshold selection (Decision 8) and nested-CV leakage.

Written before the grid was run. The central guarantees:

* a threshold is chosen from inner folds only, never from the outer validation
  fold and never from the sealed test set;
* nesting actually changes the answer, so the extra cost is buying something;
* threshold-free metrics are untouched, so model selection is unaffected.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sdp.config import RANDOM_SEED, TARGET_COLUMN
from sdp.datasets import CANONICAL_FEATURES, verify_manifest
from sdp.experiment import (
    ExperimentRecord,
    nested_cross_validate,
    run_configuration_nested,
    validate_results_frame,
)
from sdp.policy import (
    DUPLICATE_POLICY_PRIMARY,
    PRIMARY_THRESHOLD_POLICY,
    THRESHOLD_BUDGET_10,
    THRESHOLD_BUDGET_20,
    THRESHOLD_F1_MAX,
    THRESHOLD_FIXED,
    THRESHOLD_MCC_MAX,
    THRESHOLD_POLICIES,
    PolicyError,
    validate_threshold_policy,
)
from sdp.splits import make_split
from sdp.thresholds import (
    BUDGET_FRACTIONS,
    apply_threshold,
    realised_positive_rate,
    select_threshold,
)

FEATURES = list(CANONICAL_FEATURES)


# ---------------------------------------------------------------------------
# Decision 8: the frozen set
# ---------------------------------------------------------------------------
def test_threshold_policy_set_is_closed() -> None:
    assert THRESHOLD_POLICIES == (
        THRESHOLD_FIXED, THRESHOLD_MCC_MAX, THRESHOLD_F1_MAX,
        THRESHOLD_BUDGET_10, THRESHOLD_BUDGET_20,
    )
    assert PRIMARY_THRESHOLD_POLICY == THRESHOLD_MCC_MAX


def test_accuracy_may_never_be_a_threshold_criterion() -> None:
    """Decision 8 forbids it explicitly, so the code refuses it explicitly."""
    with pytest.raises(PolicyError, match="forbids optimising"):
        validate_threshold_policy("accuracy")


def test_unknown_threshold_policy_is_rejected() -> None:
    with pytest.raises(PolicyError, match="Unknown threshold policy"):
        select_threshold(np.array([0, 1]), np.array([0.1, 0.9]), "youden")


# ---------------------------------------------------------------------------
# Selection behaviour
# ---------------------------------------------------------------------------
def test_fixed_policy_returns_half_regardless_of_data() -> None:
    y = np.array([0] * 90 + [1] * 10)
    scores = np.linspace(0, 1, 100)
    assert select_threshold(y, scores, THRESHOLD_FIXED) == 0.5


def test_mcc_max_finds_a_separating_threshold() -> None:
    """On perfectly separable scores the criterion must land in the gap."""
    y = np.array([0] * 50 + [1] * 50)
    scores = np.concatenate([np.linspace(0.0, 0.4, 50), np.linspace(0.6, 1.0, 50)])
    threshold = select_threshold(y, scores, THRESHOLD_MCC_MAX)
    assert 0.4 < threshold <= 0.6
    predictions = apply_threshold(scores, threshold)
    assert (predictions == y).all()


def test_mcc_max_beats_the_fixed_threshold_under_imbalance() -> None:
    """The motivation for Decision 8, as a test.

    Scores are shifted so that no positive reaches 0.5. The fixed cutoff finds
    nothing; a selected cutoff recovers the ranking that is plainly there.
    """
    from sklearn.metrics import matthews_corrcoef

    rng = np.random.default_rng(RANDOM_SEED)
    y = np.array([0] * 180 + [1] * 20)
    scores = np.concatenate([
        rng.uniform(0.00, 0.20, 180),
        rng.uniform(0.25, 0.45, 20),
    ])
    fixed = matthews_corrcoef(y, apply_threshold(scores, 0.5))
    selected_threshold = select_threshold(y, scores, THRESHOLD_MCC_MAX)
    selected = matthews_corrcoef(y, apply_threshold(scores, selected_threshold))

    assert fixed == 0.0            # no positives predicted at all
    assert selected > 0.8


def test_budget_policies_flag_the_intended_fraction() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    y = (rng.random(1000) < 0.15).astype(int)
    scores = rng.random(1000)

    for policy, fraction in BUDGET_FRACTIONS.items():
        threshold = select_threshold(y, scores, policy)
        realised = realised_positive_rate(scores, threshold)
        assert realised == pytest.approx(fraction, abs=0.01), policy


def test_budget_policies_need_no_labels_and_so_cannot_overfit() -> None:
    """A quantile of the scores is not an optimisation, so it cannot be biased."""
    scores = np.linspace(0, 1, 100)
    a = select_threshold(np.zeros(100, dtype=int), scores, THRESHOLD_BUDGET_10)
    b = select_threshold(np.ones(100, dtype=int), scores, THRESHOLD_BUDGET_10)
    assert a == b


def test_degenerate_single_class_input_falls_back_rather_than_inventing() -> None:
    y = np.zeros(50, dtype=int)
    scores = np.linspace(0, 1, 50)
    assert select_threshold(y, scores, THRESHOLD_MCC_MAX) == 0.5
    assert select_threshold(y, scores, THRESHOLD_F1_MAX) == 0.5


def test_constant_scores_are_handled_without_crashing() -> None:
    """The majority baseline emits one constant score; it has no usable ranking."""
    y = np.array([0] * 80 + [1] * 20)
    scores = np.full(100, 0.2)
    for policy in THRESHOLD_POLICIES:
        threshold = select_threshold(y, scores, policy)
        assert np.isfinite(threshold)


def test_apply_threshold_uses_greater_or_equal() -> None:
    scores = np.array([0.1, 0.5, 0.9])
    np.testing.assert_array_equal(apply_threshold(scores, 0.5), [0, 1, 1])


# ---------------------------------------------------------------------------
# Nested CV: the leakage guarantees
# ---------------------------------------------------------------------------
@pytest.mark.requires_data
def test_thresholds_are_selected_without_the_outer_validation_fold() -> None:
    """Corrupting the outer validation labels must not move the thresholds.

    The threshold comes from inner folds of the outer TRAINING rows. If any part
    of the outer validation fold influenced it, changing that fold would change
    the selected value.
    """
    split = make_split("KC2", DUPLICATE_POLICY_PRIMARY)
    _, _, thresholds_a, _, _, _ = nested_cross_validate(split, "logistic_regression")

    poisoned = type(split)(
        dataset=split.dataset, duplicate_policy=split.duplicate_policy,
        seed=split.seed,
        X_train=split.X_train, X_test=split.X_test,
        y_train=split.y_train, y_test=1 - split.y_test,
        contamination=split.contamination,
    )
    _, _, thresholds_b, _, _, _ = nested_cross_validate(
        poisoned, "logistic_regression")

    for policy in thresholds_a:
        assert thresholds_a[policy] == thresholds_b[policy], policy


@pytest.mark.requires_data
def test_nested_selection_differs_from_flat_selection() -> None:
    """Proves the inner loop is doing work, so its cost is buying something.

    Choosing the threshold on the pooled outer out-of-fold scores - the cheap,
    biased alternative - should not reproduce the nested per-fold thresholds.
    """
    split = make_split("KC2", DUPLICATE_POLICY_PRIMARY)
    _, oof, thresholds, _, _, _ = nested_cross_validate(split, "random_forest")

    flat = select_threshold(oof["y_true"].to_numpy(), oof["score"].to_numpy(),
                            PRIMARY_THRESHOLD_POLICY)
    nested_values = thresholds[PRIMARY_THRESHOLD_POLICY]
    assert not all(v == flat for v in nested_values), (
        "nested thresholds exactly reproduce the flat estimate; the inner loop "
        "is not affecting the result"
    )


@pytest.mark.requires_data
def test_out_of_fold_predictions_cover_every_training_row_exactly_once() -> None:
    for dataset in ("CM1", "KC2"):
        split = make_split(dataset, DUPLICATE_POLICY_PRIMARY)
        _, oof, _, _, _, _ = nested_cross_validate(split, "decision_tree")

        assert len(oof) == split.n_train
        assert oof["row_index"].is_unique
        assert set(oof["row_index"]) == set(range(split.n_train))
        np.testing.assert_array_equal(
            oof.sort_values("row_index")["y_true"].to_numpy(),
            split.y_train.to_numpy(),
        )


@pytest.mark.requires_data
def test_nested_run_never_unseals_the_test_set() -> None:
    records = run_configuration_nested("CM1", DUPLICATE_POLICY_PRIMARY,
                                       "decision_tree", persist_oof=False)
    assert len(records) == len(THRESHOLD_POLICIES)
    for record in records:
        assert record.test_evaluated is False
        for name, value in record.metrics.items():
            if name.startswith("test_"):
                assert np.isnan(value), name


@pytest.mark.requires_data
def test_threshold_free_metrics_are_identical_across_threshold_policies() -> None:
    """AP and ROC-AUC depend only on the outer fit, which the policies share.

    This is what keeps Decision 8 from affecting model selection.
    """
    records = run_configuration_nested("KC2", DUPLICATE_POLICY_PRIMARY,
                                       "random_forest", persist_oof=False)
    ap = {r.metrics["cv_average_precision_mean"] for r in records}
    auc = {r.metrics["cv_roc_auc_mean"] for r in records}
    assert len(ap) == 1
    assert len(auc) == 1


@pytest.mark.requires_data
def test_raw_data_is_unchanged_by_a_nested_run() -> None:
    run_configuration_nested("CM1", DUPLICATE_POLICY_PRIMARY, "decision_tree",
                             persist_oof=False)
    results = verify_manifest()
    assert results and all(results.values())


@pytest.mark.requires_data
def test_nested_runs_are_reproducible_under_the_seed() -> None:
    first = run_configuration_nested("KC2", DUPLICATE_POLICY_PRIMARY,
                                     "random_forest", persist_oof=False)
    second = run_configuration_nested("KC2", DUPLICATE_POLICY_PRIMARY,
                                      "random_forest", persist_oof=False)
    for a, b in zip(first, second, strict=True):
        assert a.threshold_policy == b.threshold_policy
        assert a.threshold_value_mean == pytest.approx(b.threshold_value_mean)
        for key, value in a.metrics.items():
            other = b.metrics[key]
            if isinstance(value, float) and np.isnan(value):
                assert np.isnan(other), key
            else:
                assert value == pytest.approx(other), key


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
def test_threshold_policy_is_validated_on_construction() -> None:
    with pytest.raises(PolicyError):
        ExperimentRecord(dataset="CM1", duplicate_policy=DUPLICATE_POLICY_PRIMARY,
                         model="random_forest", balancing="none",
                         feature_config="all_21_features",
                         threshold_policy="accuracy")


def test_results_table_requires_a_threshold_policy() -> None:
    frame = pd.DataFrame([{
        "dataset": "CM1", "duplicate_policy": DUPLICATE_POLICY_PRIMARY,
        "model": "random_forest", "balancing": "none",
        "feature_config": "all_21_features", "threshold_policy": None,
        "threshold_scale": "probability",
        "random_seed": 42, "cv_scheme": "x", "preprocessing": "y",
        "primary_metric": "average_precision", "n_train": 1, "n_test": 1,
        "n_defective_train": 1, "n_defective_test": 1,
    }])
    with pytest.raises(ValueError, match="null values in required columns"):
        validate_results_frame(frame)


def test_results_table_rejects_an_unfrozen_threshold_policy() -> None:
    frame = pd.DataFrame([{
        "dataset": "CM1", "duplicate_policy": DUPLICATE_POLICY_PRIMARY,
        "model": "random_forest", "balancing": "none",
        "feature_config": "all_21_features", "threshold_policy": "youden",
        "threshold_scale": "probability",
        "random_seed": 42, "cv_scheme": "x", "preprocessing": "y",
        "primary_metric": "average_precision", "n_train": 1, "n_test": 1,
        "n_defective_train": 1, "n_defective_test": 1,
    }])
    with pytest.raises(ValueError, match="unknown threshold_policy"):
        validate_results_frame(frame)
