"""Phase 5 tests: the statistical protocol (Decision 9).

The most important test in this file is
:func:`test_five_dataset_paired_tests_cannot_reach_conventional_significance`.
It encodes the arithmetic fact that shaped the whole design - with five paired
observations the smallest attainable two-sided p is 0.0625 - so the constraint
cannot be quietly forgotten by a later phase.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sdp.config import BOOTSTRAP_N_RESAMPLES, RANDOM_SEED
from sdp.policy import (
    CONFIDENCE_LEVEL,
    MIN_ATTAINABLE_P_FIVE_DATASETS,
    MULTIPLICITY_CORRECTION,
    PRACTICAL_SIGNIFICANCE_THRESHOLD,
    PRE_DECLARED_COMPARISONS,
)
from sdp.statistics import (
    ap_lift_from_oof,
    average_precision_from_oof,
    bootstrap_metric,
    cliffs_delta,
    friedman_across_datasets,
    holm_adjust,
    mean_ranks,
    min_attainable_p,
    nemenyi_critical_difference,
    paired_bootstrap_difference,
)


def make_oof(n: int, prevalence: float, separation: float,
             seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Synthetic out-of-fold frame with a controllable amount of signal."""
    rng = np.random.default_rng(seed)
    n_positive = int(n * prevalence)
    y = np.array([1] * n_positive + [0] * (n - n_positive))
    score = rng.random(n) + separation * y
    return pd.DataFrame({"row_index": np.arange(n), "outer_fold": 0,
                         "y_true": y, "score": score})


# ---------------------------------------------------------------------------
# Decision 9: the constraints
# ---------------------------------------------------------------------------
def test_five_dataset_paired_tests_cannot_reach_conventional_significance() -> None:
    """2 / 2**5 = 0.0625. No five-dataset pairwise comparison can beat 0.05."""
    assert min_attainable_p(5) == pytest.approx(0.0625)
    assert MIN_ATTAINABLE_P_FIVE_DATASETS == pytest.approx(0.0625)
    assert min_attainable_p(5) > 0.05

    # And empirically: the most extreme possible outcome still misses.
    differences = np.array([0.1, 0.2, 0.3, 0.4, 0.5])       # all the same sign
    _, p_value = stats.wilcoxon(differences, alternative="two-sided",
                                mode="exact" if hasattr(stats, "wilcoxon") else "auto")
    assert p_value >= 0.05


def test_no_practical_significance_threshold_is_frozen() -> None:
    """Decision 9: none exists in the literature available here, so none is used.

    If a future phase wants one, it must come through the amendment procedure
    with a citation - not from the observed results.
    """
    assert PRACTICAL_SIGNIFICANCE_THRESHOLD is None


def test_the_comparison_set_is_pre_declared_and_small() -> None:
    assert len(PRE_DECLARED_COMPARISONS) == 4
    assert all(a == "random_forest" for a, _ in PRE_DECLARED_COMPARISONS)
    assert MULTIPLICITY_CORRECTION == "holm"
    assert CONFIDENCE_LEVEL == 0.95


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
def test_bootstrap_interval_brackets_its_point_estimate() -> None:
    oof = make_oof(500, 0.15, separation=0.8)
    interval = bootstrap_metric(oof, average_precision_from_oof, n_resamples=200)
    assert interval.lower <= interval.estimate <= interval.upper
    assert interval.unit == "instance"
    assert interval.confidence_level == 0.95


def test_bootstrap_is_deterministic_under_the_seed() -> None:
    oof = make_oof(300, 0.2, separation=0.6)
    a = bootstrap_metric(oof, average_precision_from_oof, n_resamples=200, seed=7)
    b = bootstrap_metric(oof, average_precision_from_oof, n_resamples=200, seed=7)
    assert (a.lower, a.upper) == (b.lower, b.upper)


def test_a_stronger_signal_gives_a_higher_interval() -> None:
    weak = bootstrap_metric(make_oof(500, 0.15, 0.1), average_precision_from_oof,
                            n_resamples=200)
    strong = bootstrap_metric(make_oof(500, 0.15, 2.0), average_precision_from_oof,
                              n_resamples=200)
    assert strong.estimate > weak.estimate
    assert strong.lower > weak.lower


def test_cluster_bootstrap_is_wider_when_rows_are_duplicated() -> None:
    """The reason Decision 9 requires it.

    A dataset built from a few distinct rows repeated many times carries far
    less information than its row count suggests. The naive interval believes the
    row count; the cluster interval does not.
    """
    base = make_oof(40, 0.25, separation=1.0)
    repeated = pd.concat([base] * 10, ignore_index=True)
    repeated["row_index"] = np.arange(len(repeated))
    cluster_ids = np.tile(np.arange(40), 10)

    naive = bootstrap_metric(repeated, average_precision_from_oof,
                             n_resamples=300, seed=RANDOM_SEED)
    clustered = bootstrap_metric(repeated, average_precision_from_oof,
                                 cluster_ids=cluster_ids,
                                 n_resamples=300, seed=RANDOM_SEED)

    assert clustered.unit == "cluster"
    assert clustered.n_units == 40
    assert naive.n_units == 400
    assert (clustered.upper - clustered.lower) > (naive.upper - naive.lower)


def test_paired_bootstrap_requires_aligned_frames() -> None:
    a = make_oof(100, 0.2, 1.0)
    b = make_oof(100, 0.2, 0.2)
    b["row_index"] = b["row_index"][::-1].to_numpy()
    with pytest.raises(ValueError, match="identical row_index ordering"):
        paired_bootstrap_difference(a, b, average_precision_from_oof,
                                    n_resamples=50)


def test_paired_bootstrap_detects_a_real_difference() -> None:
    strong = make_oof(600, 0.2, separation=1.5)
    weak = strong.copy()
    rng = np.random.default_rng(1)
    weak["score"] = rng.random(len(weak))          # pure noise, same labels

    interval, p_value = paired_bootstrap_difference(
        strong, weak, average_precision_from_oof, n_resamples=300)
    assert interval.estimate > 0
    assert interval.lower > 0            # interval excludes zero
    assert p_value < 0.05


def test_paired_bootstrap_finds_no_difference_between_identical_models() -> None:
    oof = make_oof(400, 0.18, separation=1.0)
    interval, p_value = paired_bootstrap_difference(
        oof, oof.copy(), average_precision_from_oof, n_resamples=200)
    assert interval.estimate == pytest.approx(0.0)
    assert interval.lower == pytest.approx(0.0)
    assert interval.upper == pytest.approx(0.0)
    assert p_value == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# AP lift
# ---------------------------------------------------------------------------
def test_ap_lift_is_one_for_a_constant_ranker() -> None:
    oof = make_oof(400, 0.2, separation=0.0)
    oof["score"] = 0.5
    assert ap_lift_from_oof(oof) == pytest.approx(1.0, abs=1e-9)


def test_ap_lift_normalises_away_a_prevalence_change() -> None:
    """Why Phase 4's raw delta-AP was misleading, as a test."""
    low = make_oof(1000, 0.05, separation=0.0)
    high = make_oof(1000, 0.25, separation=0.0)
    low["score"] = 0.5
    high["score"] = 0.5
    assert average_precision_from_oof(low) != pytest.approx(
        average_precision_from_oof(high))
    assert ap_lift_from_oof(low) == pytest.approx(ap_lift_from_oof(high), abs=1e-9)


# ---------------------------------------------------------------------------
# Effect size and multiplicity
# ---------------------------------------------------------------------------
def test_cliffs_delta_spans_minus_one_to_one() -> None:
    assert cliffs_delta(np.array([5.0, 6, 7]), np.array([1.0, 2, 3])) == \
        pytest.approx(1.0)
    assert cliffs_delta(np.array([1.0, 2, 3]), np.array([5.0, 6, 7])) == \
        pytest.approx(-1.0)
    assert cliffs_delta(np.array([1.0, 2, 3]), np.array([1.0, 2, 3])) == \
        pytest.approx(0.0)


def test_holm_is_monotone_and_conservative() -> None:
    raw = [0.001, 0.01, 0.04, 0.20]
    adjusted = holm_adjust(raw)
    assert all(a >= r for a, r in zip(adjusted, raw, strict=True))
    ordering = np.argsort(raw)
    ordered = [adjusted[i] for i in ordering]
    assert ordered == sorted(ordered), "Holm adjustment must be monotone"
    assert adjusted[0] == pytest.approx(0.004)      # 4 * 0.001


def test_holm_caps_at_one() -> None:
    assert all(v <= 1.0 for v in holm_adjust([0.5, 0.6, 0.9, 0.95]))


# ---------------------------------------------------------------------------
# Secondary analysis, with its stated limits
# ---------------------------------------------------------------------------
def test_nemenyi_critical_difference_matches_the_planned_value() -> None:
    """k=9, N=5 gives CD around 5.37 on a 1-9 rank scale - the power statement."""
    assert nemenyi_critical_difference(9, 5) == pytest.approx(5.37, abs=0.01)
    # It shrinks with more datasets, which is the point of the caveat.
    assert nemenyi_critical_difference(9, 20) < nemenyi_critical_difference(9, 5)


def test_friedman_reports_its_own_sample_size() -> None:
    rng = np.random.default_rng(0)
    scores = pd.DataFrame(rng.random((5, 9)),
                          columns=[f"m{i}" for i in range(9)])
    result = friedman_across_datasets(scores)
    assert result["n_datasets"] == 5
    assert result["n_models"] == 9


def test_mean_ranks_puts_the_best_model_first() -> None:
    scores = pd.DataFrame({"good": [0.9, 0.8, 0.85], "bad": [0.1, 0.2, 0.15]})
    ranks = mean_ranks(scores)
    assert ranks["good"] == pytest.approx(1.0)
    assert ranks["bad"] == pytest.approx(2.0)
