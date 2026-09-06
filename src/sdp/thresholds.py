"""Decision-threshold selection (Decision 8).

The threshold is treated as a **fitted parameter of the classifier**, not a
reporting convention, so it is fitted where every other learned parameter is
fitted: inside training folds. Nothing here ever sees an outer validation fold or
the sealed test set.

Why 0.5 is not good enough
--------------------------
Phase 4 reported every threshold-dependent metric at the estimators' default 0.5
cutoff. Against a positive class of 6.94-20.50%, that cutoff is arbitrary: the
best non-trivial recall across the whole 90-cell grid was 0.327, and the SVM
predicted no positives at all on CM1 while still ranking defective modules at
2.35x the no-skill baseline. Those numbers describe the cutoff, not the model.

Why the selection must be nested
--------------------------------
Choosing a threshold on the same out-of-fold scores that are then used to report
F1 or MCC is selection on the evaluation set, and biases those metrics upward.
The threshold is therefore chosen on an *inner* cross-validation of the outer
training fold, and applied to the outer validation fold, which no part of the
selection has seen.

Criteria
--------
``mcc_max``      primary; MCC is well-behaved under class imbalance
``f1_max``       reported alongside, being the conventional choice
``budget_top10`` flag the highest-scoring 10% of modules
``budget_top20`` flag the highest-scoring 20% of modules
``fixed_0.5``    the estimator's own default rule (0.5 on a probability,
                 0.0 on a decision-function margin) - the Phase 4 baseline

The budget criteria exist because they map onto the decision an engineering team
actually makes: how much review effort to allocate. They need no optimisation -
the threshold is simply the score quantile - and so are immune to the selection
bias that motivates nesting.

Accuracy is never a criterion; :func:`sdp.policy.validate_threshold_policy`
raises if it is requested.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef

from sdp.models import SCALE_DECISION_FUNCTION, SCALE_PROBABILITY
from sdp.policy import (
    THRESHOLD_BUDGET_10,
    THRESHOLD_BUDGET_20,
    THRESHOLD_F1_MAX,
    THRESHOLD_FIXED,
    THRESHOLD_MCC_MAX,
    validate_threshold_policy,
)

#: Ceiling on the number of distinct cut-points searched for the max-criterion
#: policies. JM1 supplies ~7000 inner scores; evaluating MCC at every one of them
#: for every fold, model and dataset is wasteful and buys no precision, because
#: the criterion is flat between adjacent scores. Candidates are taken as evenly
#: spaced quantiles of the observed scores, so the grid adapts to the score
#: distribution rather than assuming a range.
MAX_CANDIDATE_THRESHOLDS: int = 200

#: The fraction of modules flagged by each budget policy.
BUDGET_FRACTIONS: dict[str, float] = {
    THRESHOLD_BUDGET_10: 0.10,
    THRESHOLD_BUDGET_20: 0.20,
}


def _candidates(scores: np.ndarray) -> np.ndarray:
    """Distinct candidate cut-points, as quantiles of the observed scores."""
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return np.array([0.5])
    unique = np.unique(finite)
    if unique.size <= MAX_CANDIDATE_THRESHOLDS:
        candidates = unique
    else:
        quantiles = np.linspace(0.0, 1.0, MAX_CANDIDATE_THRESHOLDS)
        candidates = np.unique(np.quantile(finite, quantiles))
    # Nudge below each observed score so that a candidate equal to a score
    # classifies that module positive under the >= rule used by apply_threshold.
    return candidates


def _criterion_value(criterion: str, y_true: np.ndarray,
                     y_pred: np.ndarray) -> float:
    if criterion == THRESHOLD_MCC_MAX:
        return float(matthews_corrcoef(y_true, y_pred))
    if criterion == THRESHOLD_F1_MAX:
        return float(f1_score(y_true, y_pred, zero_division=0))
    raise ValueError(f"{criterion!r} is not a maximisable criterion")


def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Hard predictions from continuous scores, using ``score >= threshold``."""
    return (np.asarray(scores, dtype="float64") >= threshold).astype(int)


#: The neutral cutoff for each score scale - the estimator's own decision rule.
NEUTRAL_CUTOFF: dict[str, float] = {
    SCALE_PROBABILITY: 0.5,          # predict_proba >= 0.5
    SCALE_DECISION_FUNCTION: 0.0,    # decision_function >= 0, i.e. SVC.predict
}


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    policy: str,
    scale: str = SCALE_PROBABILITY,
) -> float:
    """Choose a threshold from *training-fold* scores under one policy.

    Parameters
    ----------
    y_true, scores:
        Labels and continuous scores from inner cross-validation of an outer
        training fold. Passing outer-validation or test data here would breach
        Decision 8; the callers in :mod:`sdp.experiment` do not.

    Notes
    -----
    ``fixed_0.5`` performs no selection at all - which is precisely why Phase 4's
    threshold-dependent metrics were uninterpretable. It returns the estimator's
    OWN default rule for the given ``scale``: 0.5 for a probability, 0.0 for a
    decision-function margin. Applying 0.5 to a signed margin is not a neutral
    cutoff and is not what ``SVC.predict`` does; doing so understated SVM recall
    (KC2 0.318 -> 0.224) until it was corrected.

    The budget policies return a score quantile, so the flagged fraction is
    fixed by construction rather than optimised. Note that the realised fraction
    on the outer fold will differ slightly, because the quantile is computed on
    the inner scores - that is the honest behaviour, and the realised fraction is
    reported.

    Ties are resolved toward the **lower** threshold, i.e. toward flagging more
    modules. Under this imbalance a tie between two cut-points that score equally
    on MCC is better spent on recall, and the choice is made explicit here rather
    than left to the ordering of a search.
    """
    validate_threshold_policy(policy)
    y_true = np.asarray(y_true).astype(int).ravel()
    scores = np.asarray(scores, dtype="float64").ravel()

    if policy == THRESHOLD_FIXED:
        # The estimator's own default rule, which depends on the score scale.
        # 0.5 on a signed margin is not a neutral cutoff and is not what
        # SVC.predict does; using it there understated SVM recall.
        return NEUTRAL_CUTOFF[scale]

    if policy in BUDGET_FRACTIONS:
        fraction = BUDGET_FRACTIONS[policy]
        if scores.size == 0:
            return NEUTRAL_CUTOFF[scale]
        # The (1 - fraction) quantile: everything at or above it is flagged.
        return float(np.quantile(scores, 1.0 - fraction))

    # --- maximising criteria ------------------------------------------------
    if scores.size == 0 or len(np.unique(y_true)) < 2:
        # Degenerate inner fold (e.g. the majority baseline emits one constant
        # score). No criterion is defined; fall back to the neutral cut-point
        # for this scale rather than inventing an optimum.
        return NEUTRAL_CUTOFF[scale]

    best_value = -np.inf
    best_threshold = NEUTRAL_CUTOFF[scale]
    for candidate in _candidates(scores):
        value = _criterion_value(policy, y_true, apply_threshold(scores, candidate))
        # Strict > keeps the FIRST (lowest) candidate among ties.
        if value > best_value:
            best_value = value
            best_threshold = float(candidate)
    return best_threshold


def realised_positive_rate(scores: np.ndarray, threshold: float) -> float:
    """Fraction of modules a threshold actually flags on the given scores."""
    scores = np.asarray(scores, dtype="float64")
    if scores.size == 0:
        return float("nan")
    return float((scores >= threshold).mean())
