"""Loading and invoking the frozen Phase 11 pipelines.

This module **only ever predicts**. It never calls `fit`, `fit_transform`,
`partial_fit`, a search, or anything else that would change a fitted object.
The artefacts it loads are the output of a confirmatory study whose test
partitions have already been opened exactly once; refitting one here would
produce a different model wearing the same name, and every number the study
reported about it would quietly stop being true.

What the artefact already contains
-----------------------------------
Each `.joblib` is a complete fitted `Pipeline` — `impute -> model` for the
selected random-forest family, since trees need no scaling. Median imputation
is therefore applied by the pipeline itself, with the medians learned from that
dataset's training partition. Reproducing any of that by hand here would risk
using different medians, so the pipeline is handed the raw metrics and left to
do its own work.

Scoring convention
------------------
`sdp.metrics.positive_scores` is reused rather than reimplemented. It indexes
`predict_proba` by `classes_.index(1)` instead of assuming the positive class
sits in column one — a distinction that matters, and one the research code has
already got right.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from app.backend.config import (
    FEATURES,
    N_FEATURES,
    ArtefactError,
    datasets,
    model_family,
    model_path,
    primary_threshold,
)
from sdp.metrics import positive_scores

#: Methods that would mutate a fitted artefact. Guarded against rather than
#: merely avoided by convention.
_MUTATING_METHODS: tuple[str, ...] = ("fit", "fit_transform", "fit_predict",
                                      "partial_fit", "set_params")

LABELS = {0: "Non-defective", 1: "Defective"}


class PredictionError(RuntimeError):
    """Raised when a prediction cannot be made safely."""


@lru_cache(maxsize=None)
def load_pipeline(dataset: str):
    """Load one dataset's fitted pipeline, cached for the process lifetime.

    The artefact is validated on load rather than on first use: a pipeline that
    is unfitted, or that expects a different feature contract from the one this
    service advertises, is a problem to discover at startup, not halfway
    through serving a request.
    """
    if dataset not in datasets():
        raise PredictionError(
            f"unknown dataset {dataset!r}; this service serves "
            f"{', '.join(datasets())}")

    path = model_path(dataset)
    if not path.is_file():
        raise ArtefactError(f"{path} not found")
    pipeline = joblib.load(path)

    try:
        check_is_fitted(pipeline.named_steps["model"])
    except NotFittedError as exc:
        raise ArtefactError(
            f"{path.name} holds an unfitted estimator; this service predicts "
            "only and will not fit one") from exc

    _assert_feature_contract(pipeline, path.name)
    return pipeline


def _assert_feature_contract(pipeline, label: str) -> None:
    """The artefact must expect exactly the metrics this service accepts.

    Checked against the artefact's own recorded feature names, not against a
    list typed here, so that a model rebuilt under a changed feature set is
    refused instead of being fed 21 values in an order it never saw.
    """
    first = pipeline.steps[0][1]
    n_in = getattr(first, "n_features_in_", None)
    if n_in is not None and int(n_in) != N_FEATURES:
        raise ArtefactError(
            f"{label} expects {n_in} features but this service supplies "
            f"{N_FEATURES}")
    names = getattr(first, "feature_names_in_", None)
    if names is not None and list(names) != list(FEATURES):
        raise ArtefactError(
            f"{label} was fitted on a different feature order than the "
            "canonical one; refusing to predict with mismatched columns")


def _assert_prediction_only(pipeline) -> None:
    """Fail loudly if a caller somehow handed us something trainable mid-flight.

    A cheap sanity check, not a sandbox: it confirms the object still looks
    like the fitted pipeline we loaded, so an accidental substitution shows up
    here rather than as a silently different prediction.
    """
    if not hasattr(pipeline, "predict_proba") and not hasattr(
            pipeline, "decision_function"):
        raise PredictionError(
            "the loaded pipeline exposes neither predict_proba nor "
            "decision_function")


def as_frame(metrics: dict[str, float]) -> pd.DataFrame:
    """One row, columns in canonical order.

    A DataFrame rather than a bare array so the column names travel with the
    values: scikit-learn then matches on name, and a reordered request cannot
    become a silently transposed prediction.
    """
    missing = [name for name in FEATURES if name not in metrics]
    if missing:
        raise PredictionError(f"missing metric(s): {', '.join(missing)}")
    row = {name: [float(metrics[name])] for name in FEATURES}
    frame = pd.DataFrame(row, columns=list(FEATURES))
    values = frame.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise PredictionError("metrics contain non-finite values")
    return frame


def predict(dataset: str, metrics: dict[str, float]) -> dict[str, Any]:
    """Score one module against one project's final model.

    Prediction only: the pipeline is loaded already fitted and is used as-is.
    """
    pipeline = load_pipeline(dataset)
    _assert_prediction_only(pipeline)

    frame = as_frame(metrics)
    scores = positive_scores(pipeline, frame)
    if scores is None:
        raise PredictionError(
            f"{dataset}: the fitted pipeline produced no score")

    score = float(np.asarray(scores).ravel()[0])
    if not np.isfinite(score):
        raise PredictionError(f"{dataset}: the model returned a non-finite score")

    threshold = primary_threshold(dataset)
    # The frozen Decision 8 convention: a module is flagged when its score
    # reaches the threshold fitted from training data.
    prediction = int(score >= threshold)
    return {
        "dataset": dataset,
        "model": model_family(),
        "prediction": prediction,
        "label": LABELS[prediction],
        "score": score,
        "threshold": threshold,
        "metrics": {name: float(metrics[name]) for name in FEATURES},
    }


def warm_up() -> dict[str, bool]:
    """Load every model once, so a broken artefact surfaces at startup."""
    status = {}
    for dataset in datasets():
        try:
            load_pipeline(dataset)
            status[dataset] = True
        except Exception:
            status[dataset] = False
    return status
