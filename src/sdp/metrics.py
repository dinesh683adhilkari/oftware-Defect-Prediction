"""Evaluation metrics for imbalanced binary classification.

The primary metric is **average precision** (AP), the standard estimator of the
area under the precision-recall curve. It is fixed in
:data:`sdp.config.PRIMARY_METRIC` and a test fails the build if anyone sets that
to accuracy.

Why not accuracy
----------------
Measured in Phase 3: a classifier predicting "non-defective" for every module
scores 79.50%-93.06% accuracy across these five datasets while achieving zero
recall. Accuracy is reported here for completeness and comparability with the
literature, never for selection.

Why average precision rather than the trapezoidal PR-AUC
--------------------------------------------------------
Both are reported. AP is a weighted mean of precisions at each threshold and
makes no interpolation assumption; integrating the PR curve with the trapezoid
rule interpolates between operating points in a way that is optimistically
biased. Where they disagree, AP is the one used.

Reading AP correctly
--------------------
Unlike ROC-AUC, AP has **no fixed no-skill baseline**: a random classifier scores
approximately the positive-class prevalence. An AP of 0.20 is excellent on PC1
(prevalence 0.069) and poor on KC2 (prevalence 0.205). Every record therefore
carries ``ap_baseline`` and ``ap_lift`` alongside the raw value, so no number can
be read without its reference point.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)

#: Metric names produced by :func:`compute_metrics`, in report order.
#: Declared explicitly so the results schema cannot drift from what is computed.
METRIC_NAMES: tuple[str, ...] = (
    "average_precision",      # PRIMARY
    "ap_baseline",
    "ap_lift",
    "pr_auc_trapezoid",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "mcc",
    "balanced_accuracy",
    "specificity",
    "accuracy",
    "tn", "fp", "fn", "tp",
    "n_predicted_positive",
    "positive_rate",
)

#: The metric used for every selection decision in this study.
PRIMARY_METRIC_NAME: str = "average_precision"


def _safe(function, *args, **kwargs) -> float:
    """Evaluate a metric, returning NaN where it is mathematically undefined.

    ROC-AUC and average precision are undefined when a fold contains only one
    class. That should not happen under stratified splitting, but returning NaN
    rather than raising means one degenerate fold cannot destroy an otherwise
    valid run - and a NaN is visible in the results table, whereas a silently
    substituted 0.0 would not be.
    """
    try:
        return float(function(*args, **kwargs))
    except (ValueError, ZeroDivisionError):
        return float("nan")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute the full metric set for one evaluation.

    Parameters
    ----------
    y_true:
        True labels in {0, 1}, 1 = defective.
    y_pred:
        Hard predictions in {0, 1}, at the model's own decision threshold.
    y_score:
        Continuous score for the positive class - a probability where the model
        provides one, otherwise a decision function value. Only the *ranking*
        matters for AP and ROC-AUC, so an uncalibrated margin is valid input.
        When ``None``, the threshold-free metrics are NaN.

    Notes
    -----
    ``zero_division=0`` is used for precision, recall and F1. A model that
    predicts no positives has undefined precision; scoring it 0 is the
    conservative reading and is the appropriate one here, because such a model
    has found no defects and is useless regardless of how its precision is
    defined.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())

    # Specificity = true-negative rate. Reported because a defect predictor that
    # flags everything achieves perfect recall and useless specificity, and the
    # cost of a false alarm is a wasted review.
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")

    prevalence = float(y_true.mean()) if len(y_true) else float("nan")

    metrics: dict[str, float] = {
        "precision": _safe(precision_score, y_true, y_pred, zero_division=0),
        "recall": _safe(recall_score, y_true, y_pred, zero_division=0),
        "f1": _safe(f1_score, y_true, y_pred, zero_division=0),
        "mcc": _safe(matthews_corrcoef, y_true, y_pred),
        "balanced_accuracy": _safe(balanced_accuracy_score, y_true, y_pred),
        "specificity": specificity,
        "accuracy": _safe(accuracy_score, y_true, y_pred),
        "tn": float(tn), "fp": float(fp), "fn": float(fn), "tp": float(tp),
        "n_predicted_positive": float(tp + fp),
        "positive_rate": prevalence,
    }

    if y_score is None:
        metrics.update({
            "average_precision": float("nan"),
            "ap_baseline": prevalence,
            "ap_lift": float("nan"),
            "pr_auc_trapezoid": float("nan"),
            "roc_auc": float("nan"),
        })
        return metrics

    y_score = np.asarray(y_score, dtype="float64").ravel()
    average_precision = _safe(average_precision_score, y_true, y_score)

    # Trapezoidal integration of the PR curve, reported alongside AP so the
    # difference between the two estimators is visible rather than assumed away.
    try:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        pr_auc_trapezoid = float(np.trapezoid(precision[::-1], recall[::-1]))
    except (ValueError, ZeroDivisionError):
        pr_auc_trapezoid = float("nan")

    metrics.update({
        "average_precision": average_precision,
        "ap_baseline": prevalence,
        # How many times better than guessing at the prevalence rate. A lift of
        # 1.0 means the model has learned nothing useful about ranking.
        "ap_lift": (average_precision / prevalence
                    if prevalence and not np.isnan(average_precision)
                    else float("nan")),
        "pr_auc_trapezoid": pr_auc_trapezoid,
        "roc_auc": _safe(roc_auc_score, y_true, y_score),
    })
    return metrics


def aggregate_fold_metrics(
    folds: list[dict[str, float]]
) -> dict[str, float]:
    """Mean and standard deviation of each metric across cross-validation folds.

    Returns keys of the form ``cv_<metric>_mean`` and ``cv_<metric>_std``. The
    standard deviation is the population form (``ddof=0``) of the fold estimates:
    it describes the spread actually observed over these folds, and is reported
    as a dispersion measure, not as a standard error - fold estimates are not
    independent, since the training sets overlap, so treating it as one would
    understate uncertainty.
    """
    if not folds:
        raise ValueError("no fold results to aggregate")

    aggregated: dict[str, float] = {}
    for name in METRIC_NAMES:
        values = np.array([fold[name] for fold in folds], dtype="float64")
        with np.errstate(invalid="ignore"):
            aggregated[f"cv_{name}_mean"] = float(np.nanmean(values))
            aggregated[f"cv_{name}_std"] = float(np.nanstd(values))
    aggregated["cv_n_folds"] = float(len(folds))
    return aggregated


def positive_scores(estimator, X) -> np.ndarray:
    """Continuous score for the positive class, however the estimator exposes it.

    ``predict_proba`` is preferred. Where a model does not provide it,
    ``decision_function`` is used instead: average precision and ROC-AUC depend
    only on the ranking induced by the score, so an uncalibrated margin is
    perfectly valid.

    This matters for the SVM specifically. ``SVC(probability=True)`` fits an
    internal 5-fold Platt calibration, roughly quintupling training cost, and
    buys nothing for ranking metrics. The SVM is therefore configured without it
    and scored through ``decision_function``.
    """
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        # Column order follows estimator.classes_; index the class labelled 1
        # rather than assuming it is the second column.
        classes = list(getattr(estimator, "classes_", [0, 1]))
        return np.asarray(proba)[:, classes.index(1)]
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X)).ravel()
    return None
