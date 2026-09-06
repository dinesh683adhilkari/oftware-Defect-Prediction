"""Statistical comparison of models (Decision 9).

What this module deliberately does not do
-----------------------------------------
It does not perform a paired t-test over cross-validation folds. Folds share
training data, so the fold estimates are dependent, the variance is
underestimated and the Type I error rate is inflated. That test is the most
common error in this literature and Decision 9 forbids it.

It does not make confirmatory significance claims across the five datasets. An
exact paired signed-rank test on five paired observations has a minimum
two-sided p-value of ``2 / 2**5 = 0.0625``: **no such comparison can reach
p < 0.05, whatever the data**. That is a property of the design, not of the
models, and :func:`min_attainable_p` makes it checkable rather than a footnote.

What it does instead
--------------------
The unit of analysis is the **module**, which is the actual sampling unit. Both
models in a comparison score the same out-of-fold instances, so differences are
computed **paired**, on identical resampled index sets.

Two bootstraps are reported:

* **naive** - resamples individual modules;
* **cluster** - resamples *feature-identical groups*, treating each group as one
  unit.

The cluster variant exists because Phase 3 measured 9.70-42.53% exact-duplicate
rates and Phase 4 measured up to 53.55% train/test twinning. Duplicate rows are
not independent observations, so the naive interval is anti-conservative. The gap
between the two intervals is itself a result, and both are reported.

No practical-significance threshold
-----------------------------------
:data:`sdp.policy.PRACTICAL_SIGNIFICANCE_THRESHOLD` is ``None`` by decision. No
grounded value exists in this repository's literature, and inventing one - or
reading one off the observed results - is forbidden. Magnitudes are reported with
intervals and discussed in prose.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

from sdp.config import BOOTSTRAP_N_RESAMPLES, RANDOM_SEED
from sdp.metrics import compute_metrics
from sdp.policy import (
    CONFIDENCE_LEVEL,
    MIN_ATTAINABLE_P_FIVE_DATASETS,
)


def min_attainable_p(n_pairs: int) -> float:
    """Smallest two-sided p an exact paired signed-rank test can return.

    With every difference sharing a sign, the exact two-sided probability is
    ``2 / 2**n``. At n=5 that is 0.0625, so significance at the conventional
    0.05 level is unreachable regardless of effect size.
    """
    if n_pairs < 1:
        return float("nan")
    return min(1.0, 2.0 / (2 ** n_pairs))


# ---------------------------------------------------------------------------
# Point estimates from out-of-fold predictions
# ---------------------------------------------------------------------------
def average_precision_from_oof(oof: pd.DataFrame) -> float:
    """AP over pooled out-of-fold scores."""
    from sklearn.metrics import average_precision_score

    y = oof["y_true"].to_numpy()
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, oof["score"].to_numpy()))


def ap_lift_from_oof(oof: pd.DataFrame) -> float:
    """AP divided by its own no-skill baseline (the positive-class prevalence).

    Reported because AP has no fixed baseline: a random ranker scores the
    prevalence, which varies from 0.069 to 0.205 across these datasets. Raw AP
    differences between datasets - or between duplicate policies, which change
    the prevalence - are not comparable; lift differences are.
    """
    prevalence = float(oof["y_true"].mean())
    if not prevalence:
        return float("nan")
    return average_precision_from_oof(oof) / prevalence


# ---------------------------------------------------------------------------
# Array-level statistics
# ---------------------------------------------------------------------------
# The bootstrap draws thousands of resamples. Rebuilding a DataFrame for each one
# (``oof.iloc[index]``) dominated the runtime and stalled the first Phase 5
# analysis run, so resampling indexes plain numpy arrays instead. The
# DataFrame-level functions above remain the public interface; the dispatch table
# below maps them to array equivalents, and anything not in it falls back to the
# original (correct but slow) DataFrame path.
def _ap_arrays(y: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, score))


def _ap_lift_arrays(y: np.ndarray, score: np.ndarray) -> float:
    prevalence = float(y.mean())
    if not prevalence:
        return float("nan")
    return _ap_arrays(y, score) / prevalence


_ARRAY_STATISTIC = {
    average_precision_from_oof: _ap_arrays,
    ap_lift_from_oof: _ap_lift_arrays,
}


def _as_arrays(oof: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return (oof["y_true"].to_numpy(dtype="int8"),
            oof["score"].to_numpy(dtype="float64"))


def _evaluate(statistic, oof, y, score, index):
    """Apply a statistic to a resample, via the fast path where one exists."""
    array_statistic = _ARRAY_STATISTIC.get(statistic)
    if array_statistic is not None:
        return array_statistic(y[index], score[index])
    return statistic(oof.iloc[index])


# ---------------------------------------------------------------------------
# Bootstrap machinery
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BootstrapInterval:
    """A point estimate with a percentile bootstrap interval."""

    estimate: float
    lower: float
    upper: float
    n_resamples: int
    n_units: int
    unit: str                      # "instance" or "cluster"
    confidence_level: float = CONFIDENCE_LEVEL

    def as_dict(self) -> dict[str, float | str]:
        return asdict(self)


def _cluster_key(features: pd.DataFrame) -> np.ndarray:
    """Group identifier: rows with identical feature vectors share a cluster."""
    rounded = features.round(6).fillna(float("-inf"))
    return pd.util.hash_pandas_object(
        rounded.astype(str).agg("|".join, axis=1), index=False
    ).to_numpy()


class _ClusterIndex:
    """Flattened cluster membership, for vectorised cluster resampling.

    A cluster bootstrap draws whole feature-identical groups. Building each
    resample by concatenating thousands of small per-cluster arrays in a Python
    loop is what made the cluster bootstrap the slowest part of the analysis
    (JM1 has ~8 000 clusters and the loop ran 2 000 times per statistic). Storing
    the members once as a flat array with per-cluster offsets turns each resample
    into a pure numpy gather.
    """

    def __init__(self, cluster_ids: np.ndarray):
        order = np.argsort(cluster_ids, kind="stable")
        sorted_ids = cluster_ids[order]
        boundaries = np.flatnonzero(np.diff(sorted_ids)) + 1
        self.flat = order
        self.starts = np.concatenate([[0], boundaries])
        self.lengths = np.diff(np.concatenate([self.starts, [len(order)]]))
        self.n_clusters = len(self.starts)

    def resample(self, rng: np.random.Generator) -> np.ndarray:
        chosen = rng.integers(0, self.n_clusters, size=self.n_clusters)
        lengths = self.lengths[chosen]
        starts = self.starts[chosen]
        total = int(lengths.sum())
        if total == 0:
            return np.empty(0, dtype=np.intp)
        # Ragged gather: for each chosen cluster, emit its whole membership.
        offsets = np.repeat(np.cumsum(lengths) - lengths, lengths)
        positions = np.repeat(starts, lengths) + (np.arange(total) - offsets)
        return self.flat[positions]


def _resample_indices(
    rng: np.random.Generator,
    n_units: int,
    clusters: _ClusterIndex | None,
) -> np.ndarray:
    """One bootstrap resample, either of instances or of whole clusters."""
    if clusters is None:
        return rng.integers(0, n_units, size=n_units)
    return clusters.resample(rng)


def bootstrap_metric(
    oof: pd.DataFrame,
    statistic,
    *,
    cluster_ids: np.ndarray | None = None,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = RANDOM_SEED,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> BootstrapInterval:
    """Percentile bootstrap interval for a statistic of out-of-fold predictions.

    ``cluster_ids`` switches from resampling rows to resampling feature-identical
    groups. Percentile rather than BCa: the acceleration term needs a jackknife
    over every unit, which on JM1 means ~8700 extra evaluations per configuration
    for a correction that is small when the statistic is close to symmetric. The
    choice is stated rather than hidden, and the interval is labelled accordingly.
    """
    rng = np.random.default_rng(seed)
    clusters = _ClusterIndex(np.asarray(cluster_ids)) if cluster_ids is not None \
        else None

    n_units = len(oof) if clusters is None else clusters.n_clusters
    y, score = _as_arrays(oof)
    values = np.empty(n_resamples)
    for i in range(n_resamples):
        index = _resample_indices(rng, len(oof), clusters)
        values[i] = _evaluate(statistic, oof, y, score, index)

    alpha = 1.0 - confidence_level
    finite = values[np.isfinite(values)]
    lower, upper = (float("nan"), float("nan"))
    if finite.size:
        lower = float(np.percentile(finite, 100 * alpha / 2))
        upper = float(np.percentile(finite, 100 * (1 - alpha / 2)))

    return BootstrapInterval(
        estimate=float(statistic(oof)),
        lower=lower, upper=upper,
        n_resamples=n_resamples, n_units=int(n_units),
        unit="instance" if clusters is None else "cluster",
        confidence_level=confidence_level,
    )


def paired_bootstrap_difference(
    oof_a: pd.DataFrame,
    oof_b: pd.DataFrame,
    statistic,
    *,
    cluster_ids: np.ndarray | None = None,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = RANDOM_SEED,
    confidence_level: float = CONFIDENCE_LEVEL,
) -> tuple[BootstrapInterval, float]:
    """Paired bootstrap of ``statistic(a) - statistic(b)``.

    Both frames must describe the same modules in the same order, so that a
    resampled index set selects the same instances from each. That pairing is
    what removes between-module variation from the comparison; an unpaired
    interval on the same data would be far wider and would answer a different
    question.

    Returns the interval and a two-sided bootstrap p-value: twice the smaller
    tail mass on either side of zero. It is reported for completeness, but the
    interval is the primary evidence.
    """
    if len(oof_a) != len(oof_b):
        raise ValueError("paired bootstrap requires aligned out-of-fold frames")
    if not np.array_equal(oof_a["row_index"].to_numpy(),
                          oof_b["row_index"].to_numpy()):
        raise ValueError(
            "paired bootstrap requires identical row_index ordering; the two "
            "models must have been evaluated on the same modules"
        )

    rng = np.random.default_rng(seed)
    clusters = _ClusterIndex(np.asarray(cluster_ids)) if cluster_ids is not None \
        else None

    n_units = len(oof_a) if clusters is None else clusters.n_clusters
    y_a, score_a = _as_arrays(oof_a)
    y_b, score_b = _as_arrays(oof_b)
    differences = np.empty(n_resamples)
    for i in range(n_resamples):
        index = _resample_indices(rng, len(oof_a), clusters)
        differences[i] = (_evaluate(statistic, oof_a, y_a, score_a, index)
                          - _evaluate(statistic, oof_b, y_b, score_b, index))

    alpha = 1.0 - confidence_level
    finite = differences[np.isfinite(differences)]
    lower = upper = float("nan")
    p_value = float("nan")
    if finite.size:
        lower = float(np.percentile(finite, 100 * alpha / 2))
        upper = float(np.percentile(finite, 100 * (1 - alpha / 2)))
        below = float((finite <= 0).mean())
        above = float((finite >= 0).mean())
        p_value = float(min(1.0, 2 * min(below, above)))

    interval = BootstrapInterval(
        estimate=float(statistic(oof_a) - statistic(oof_b)),
        lower=lower, upper=upper,
        n_resamples=n_resamples, n_units=int(n_units),
        unit="instance" if clusters is None else "cluster",
        confidence_level=confidence_level,
    )
    return interval, p_value


# ---------------------------------------------------------------------------
# Effect size
# ---------------------------------------------------------------------------
def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta: P(a > b) - P(a < b).

    A non-parametric effect size on [-1, 1] that assumes nothing about the score
    distributions - appropriate here, where scores are a mix of calibrated
    probabilities and uncalibrated SVM margins.
    """
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    if a.size == 0 or b.size == 0:
        return float("nan")
    # Rank-based computation; the naive O(nm) pairwise form is infeasible on JM1.
    combined = np.concatenate([a, b])
    ranks = stats.rankdata(combined)
    rank_sum_a = float(ranks[: a.size].sum())
    u_statistic = rank_sum_a - a.size * (a.size + 1) / 2.0
    return float(2.0 * u_statistic / (a.size * b.size) - 1.0)


# ---------------------------------------------------------------------------
# Multiplicity
# ---------------------------------------------------------------------------
def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment.

    Holm rather than Bonferroni: it controls the same family-wise error rate
    while being uniformly more powerful, which matters when the family is only
    four pre-declared comparisons.
    """
    values = np.asarray(p_values, dtype="float64")
    n = values.size
    order = np.argsort(values)
    adjusted = np.empty(n)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (n - rank) * values[index]
        running = max(running, candidate)     # enforce monotonicity
        adjusted[index] = min(1.0, running)
    return [float(v) for v in adjusted]


# ---------------------------------------------------------------------------
# Secondary: across-dataset omnibus
# ---------------------------------------------------------------------------
def friedman_across_datasets(
    scores: pd.DataFrame,
) -> dict[str, float]:
    """Friedman omnibus over datasets (rows) x models (columns).

    Secondary evidence only. With N=5 datasets and k=9 models the Nemenyi
    critical difference is roughly 5.37 on a 1-9 rank scale, so the post-hoc can
    separate only the extremes. :func:`nemenyi_critical_difference` returns the
    value so the limitation is reported as a number, not an adjective.
    """
    matrix = scores.to_numpy(dtype="float64")
    if matrix.shape[0] < 2 or matrix.shape[1] < 3:
        return {"statistic": float("nan"), "p_value": float("nan"),
                "n_datasets": float(matrix.shape[0]),
                "n_models": float(matrix.shape[1])}
    statistic, p_value = stats.friedmanchisquare(*matrix.T)
    return {"statistic": float(statistic), "p_value": float(p_value),
            "n_datasets": float(matrix.shape[0]),
            "n_models": float(matrix.shape[1])}


#: Studentised-range values divided by sqrt(2), for the Nemenyi post-hoc at
#: alpha = 0.05, indexed by the number of models compared.
_NEMENYI_Q05: dict[int, float] = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
}


def nemenyi_critical_difference(n_models: int, n_datasets: int) -> float:
    """Critical difference in mean ranks for the Nemenyi post-hoc at alpha=0.05."""
    if n_models not in _NEMENYI_Q05 or n_datasets < 1:
        return float("nan")
    q = _NEMENYI_Q05[n_models]
    return float(q * np.sqrt(n_models * (n_models + 1) / (6.0 * n_datasets)))


def mean_ranks(scores: pd.DataFrame) -> pd.Series:
    """Mean rank per model across datasets; rank 1 = best (highest score)."""
    return scores.rank(axis=1, ascending=False).mean(axis=0)


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------
def threshold_metrics_from_oof(oof: pd.DataFrame, threshold: float
                               ) -> dict[str, float]:
    """Metrics at a given threshold over pooled out-of-fold predictions."""
    scores = oof["score"].to_numpy()
    return compute_metrics(oof["y_true"].to_numpy(),
                           (scores >= threshold).astype(int), scores)
