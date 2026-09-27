"""Phase 9: cross-project transfer (Decision 13).

The protocol
------------
For each (source project A, model, duplicate policy):

1. Run a 5-fold inner search over **A's training partition alone**, using the
   frozen Phase 7 search spaces, and select the configuration with the highest
   mean inner-fold average precision (ties to the earliest candidate).
2. Select the five frozen thresholds from that winner's **source** inner
   out-of-fold scores.
3. Refit the winner **once** on the whole of A's training partition.
4. Score each of the four target projects' **training partitions** with that one
   fitted pipeline.

The target appears for the first time at step 4, and only as an argument to
`predict`. Steps 1-3 take no target argument, so target information cannot reach
the configuration, the thresholds, the imputer medians or the scaler centres -
not by convention, but because there is nothing to pass it through.

Why preprocessing is not refitted on the target
-----------------------------------------------
A source-fitted `RobustScaler` is miscalibrated on a different project, and
Phase 3 measured how different these projects are (KC1's median `loc` is 9
against JM1's 23). That miscalibration is **part of the transfer penalty** a
practitioner would experience when deploying A's model on a new codebase.
Correcting it would answer a domain-adaptation question this study did not ask,
and Decision 13 forbids it.

Why the source model is fitted once
------------------------------------
The fitted pipeline does not depend on the target, so refitting per target would
be both wasteful and an invitation to leakage. :class:`FitCounter` exists to
prove it: it counts every `Pipeline.fit` call, so a per-target refit shows up as
an arithmetic discrepancy rather than as a silent methodological drift.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline

from sdp.config import CV_N_SPLITS, RANDOM_SEED
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import read_tuned_oof
from sdp.metrics import compute_metrics, positive_scores
from sdp.models import score_scale
from sdp.policy import (
    BALANCING_NONE,
    THRESHOLD_POLICIES,
    assert_policies_match,
    validate_transfer,
)
from sdp.splits import make_split
from sdp.statistics import _cluster_key
from sdp.thresholds import apply_threshold, realised_positive_rate, select_threshold
from sdp.tuning import _build, planned_fits, search_within_fold

FEATURES = list(CANONICAL_FEATURES)


# ---------------------------------------------------------------------------
# Fit instrumentation
# ---------------------------------------------------------------------------
class FitCounter:
    """Counts every pipeline fit inside its context.

    Phase 9's central architectural claim is that a source model is fitted once
    and then reused for all four of its targets. That claim is checkable only if
    fits are counted, so they are - by wrapping `Pipeline.fit` for the duration
    of the context and restoring it afterwards. The count covers the inner
    search and the final refit alike, so an accidental per-target refit changes
    the total and is caught.
    """

    def __init__(self) -> None:
        self.count = 0
        self._original = None

    def __enter__(self) -> FitCounter:
        counter = self
        self._original = ImbPipeline.fit

        def counting_fit(self, X, y=None, **kwargs):  # noqa: ANN001
            counter.count += 1
            return counter._original(self, X, y, **kwargs)

        ImbPipeline.fit = counting_fit
        return self

    def __exit__(self, *exc) -> None:
        ImbPipeline.fit = self._original
        self._original = None


@contextmanager
def count_fits():
    """Convenience wrapper: ``with count_fits() as counter: ...``."""
    with FitCounter() as counter:
        yield counter


def expected_fits(model: str, n_splits: int = CV_N_SPLITS) -> int:
    """Fits for one (source, model, policy) cell: the inner search plus one refit.

    Derived from the frozen search spaces rather than hard-coded, so a change to
    a search space changes this number too and the preflight notices.
    """
    return planned_fits(model)["candidates"] * n_splits + 1


# ---------------------------------------------------------------------------
# Source side
# ---------------------------------------------------------------------------
@dataclass
class SourceModel:
    """One fitted source pipeline and the provenance of how it was chosen."""

    source: str
    model: str
    duplicate_policy: str
    pipeline: Any
    selected_config: dict[str, Any]
    selected_index: int
    inner_ap_mean: float
    inner_ap_std: float
    n_candidates: int
    thresholds: dict[str, float] = field(default_factory=dict)
    scoreboard: pd.DataFrame | None = None
    n_source_train: int = 0
    fit_seconds: float = 0.0
    n_fits: int = 0


def fit_source_model(source: str, model: str, duplicate_policy: str, *,
                     seed: int = RANDOM_SEED,
                     balancing: str = BALANCING_NONE,
                     split=None) -> SourceModel:
    """Tune and fit one source model. **Takes no target argument.**

    The absence of a target parameter is the leakage guarantee: there is no
    channel through which target data could influence the search, the
    thresholds, or the fitted preprocessing.
    """
    if split is None:
        split = make_split(source, duplicate_policy, seed=seed)
    X_train, y_train = split.X_train, split.y_train
    started = time.perf_counter()

    # 1. Inner search over the SOURCE TRAINING PARTITION only.
    best, config, inner_scores, scoreboard = search_within_fold(
        X_train, y_train, model, balancing=balancing, seed=seed)

    # 2. Thresholds from the winner's SOURCE inner out-of-fold scores. Decision
    #    8 requires them to come from training-side scores; here the training
    #    side is the source, and no target score exists yet.
    scale = score_scale(model)
    thresholds = {
        policy: select_threshold(y_train.to_numpy(), inner_scores, policy,
                                 scale=scale)
        for policy in THRESHOLD_POLICIES
    }

    # 3. Refit the winner ONCE on the whole source training partition.
    pipeline = _build(model, balancing, config, seed, y_train)
    pipeline.fit(X_train, y_train)

    return SourceModel(
        source=source, model=model, duplicate_policy=duplicate_policy,
        pipeline=pipeline, selected_config=config, selected_index=best,
        inner_ap_mean=float(scoreboard.loc[best, "inner_ap_mean"]),
        inner_ap_std=float(scoreboard.loc[best, "inner_ap_std"]),
        n_candidates=len(scoreboard), thresholds=thresholds,
        scoreboard=scoreboard, n_source_train=len(X_train),
        fit_seconds=time.perf_counter() - started,
    )


def assert_source_only_preprocessing(source_model: SourceModel,
                                     source_split, target_split) -> None:
    """The fitted preprocessing must describe the SOURCE, not the target.

    Checked by value rather than by inspection: the imputer's medians must equal
    the source training medians. If preprocessing had been refitted on the
    target - the single most likely way to break Decision 13 - this fails.
    """
    imputer = source_model.pipeline.named_steps.get("impute")
    if imputer is None:
        raise RuntimeError("source pipeline has no imputation step")
    np.testing.assert_allclose(
        imputer.statistics_, source_split.X_train.median().to_numpy(),
        rtol=1e-9,
        err_msg="imputer statistics do not match the source training medians")
    target_medians = target_split.X_train.median().to_numpy()
    if np.allclose(imputer.statistics_, target_medians, rtol=1e-12):
        raise RuntimeError(
            "imputer statistics coincide exactly with the TARGET medians; the "
            "pipeline appears to have been refitted on the target"
        )


# ---------------------------------------------------------------------------
# Target side
# ---------------------------------------------------------------------------
def transfer_frame(source_model: SourceModel, target: str, *,
                   seed: int = RANDOM_SEED, target_split=None) -> pd.DataFrame:
    """Score a target's TRAINING partition with an already-fitted source model.

    No fitting occurs here. The returned frame has the out-of-fold schema so it
    can be paired directly with the within-target artefact, but `outer_fold` is
    carried over from that artefact purely for alignment: these predictions come
    from one source model and have no target-side fold structure of their own.
    """
    validate_transfer(source_model.source, target, source_model.duplicate_policy)
    if target_split is None:
        target_split = make_split(target, source_model.duplicate_policy, seed=seed)

    scores = positive_scores(source_model.pipeline, target_split.X_train)
    if scores is None:
        raise RuntimeError(f"{source_model.model} produced no scores for {target}")

    within = read_tuned_oof(target, source_model.duplicate_policy,
                            source_model.model, BALANCING_NONE)
    within = within.sort_values("row_index").reset_index(drop=True)

    return pd.DataFrame({
        "row_index": within["row_index"].to_numpy(),
        "outer_fold": within["outer_fold"].to_numpy(),
        "y_true": target_split.y_train.to_numpy(),
        "score": np.asarray(scores, dtype="float64"),
    })


def within_target_frame(target: str, duplicate_policy: str,
                        model: str) -> pd.DataFrame:
    """The within-project reference arm: Phase 7's tuned out-of-fold scores."""
    frame = read_tuned_oof(target, duplicate_policy, model, BALANCING_NONE)
    return frame.sort_values("row_index").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Safeguard 1: explicit pairing validation
# ---------------------------------------------------------------------------
def assert_transfer_pairing(transfer: pd.DataFrame, within: pd.DataFrame,
                            *, target: str, duplicate_policy: str,
                            reference_policy: str, target_split,
                            label: str = "") -> None:
    """Every condition the paired estimand depends on, asserted explicitly.

    `paired_bootstrap_difference` validates length and `row_index` ordering and
    stops there - it does **not** compare `y_true`. Two frames describing
    different label vectors on the same row indices would pass it and produce a
    number that means nothing. Phase 9 therefore validates `y_true` itself, plus
    the dataset and policy identity that no array comparison can establish.
    """
    tag = f"{label}: " if label else ""

    if duplicate_policy != reference_policy:
        raise SystemExit(
            f"{tag}transfer policy {duplicate_policy!r} does not match the "
            f"reference artefact's policy {reference_policy!r}"
        )
    assert_policies_match(duplicate_policy, reference_policy)

    if len(transfer) != len(within):
        raise SystemExit(f"{tag}{len(transfer)} transfer rows vs "
                         f"{len(within)} reference rows")

    if not np.array_equal(transfer["row_index"].to_numpy(),
                          within["row_index"].to_numpy()):
        raise SystemExit(f"{tag}row_index differs between the two frames")

    # Ordering, not merely set equality: the bootstrap indexes positionally.
    if not transfer["row_index"].is_monotonic_increasing:
        raise SystemExit(f"{tag}transfer rows are not in row_index order")

    if not np.array_equal(transfer["y_true"].to_numpy(),
                          within["y_true"].to_numpy()):
        raise SystemExit(f"{tag}y_true differs between the two frames")

    # And both must equal the target's own training labels, which is what ties
    # the comparison to the dataset it claims to be about.
    if not np.array_equal(transfer["y_true"].to_numpy(),
                          target_split.y_train.to_numpy()):
        raise SystemExit(f"{tag}y_true does not match {target}'s training labels")

    # Safeguard 3: every row must address the TARGET TRAINING partition.
    n_train = target_split.n_train
    row_index = transfer["row_index"].to_numpy()
    if row_index.min() < 0 or row_index.max() >= n_train:
        raise SystemExit(
            f"{tag}row_index outside range({n_train}); a Phase 9 frame must "
            "address the target TRAINING partition only"
        )
    if len(np.unique(row_index)) != len(row_index):
        raise SystemExit(f"{tag}duplicate row_index values")


# ---------------------------------------------------------------------------
# Safeguard 2: target cluster alignment
# ---------------------------------------------------------------------------
def target_cluster_ids(target: str, duplicate_policy: str,
                       frame: pd.DataFrame, *, seed: int = RANDOM_SEED,
                       target_split=None) -> np.ndarray:
    """Feature-identical group ids for the TARGET, gathered into frame order.

    Two things matter and both are easy to get wrong silently. The clusters must
    come from the **target**, because non-independence is a property of the data
    being resampled, not of the data the model was trained on. And the keys must
    be **gathered by `row_index`** so they line up positionally with the rows the
    bootstrap will index; a whole-frame key array of the right length but the
    wrong order would resample the wrong groups and raise nothing.
    """
    if target_split is None:
        target_split = make_split(target, duplicate_policy, seed=seed)
    keys = _cluster_key(target_split.X_train[FEATURES])
    row_index = frame["row_index"].to_numpy()
    if row_index.max() >= len(keys):
        raise SystemExit(
            f"row_index {row_index.max()} exceeds the target's {len(keys)} "
            "training rows"
        )
    clusters = keys[row_index]
    if len(clusters) != len(frame):
        raise SystemExit("cluster ids do not align with the frame length")
    return clusters


# ---------------------------------------------------------------------------
# Descriptive secondary metrics
# ---------------------------------------------------------------------------
def thresholded_transfer_metrics(transfer: pd.DataFrame,
                                 source_model: SourceModel,
                                 policy: str) -> dict[str, float]:
    """Apply a SOURCE-selected threshold to the target scores.

    The threshold comes from the source's inner folds and is never re-chosen on
    the target. These metrics are descriptive only: Decision 8 forbids using a
    thresholded metric to select or rank anything.
    """
    threshold = source_model.thresholds[policy]
    scores = transfer["score"].to_numpy()
    return compute_metrics(transfer["y_true"], apply_threshold(scores, threshold),
                           scores)


def realised_rate(transfer: pd.DataFrame, source_model: SourceModel,
                  policy: str) -> float:
    return realised_positive_rate(transfer["score"].to_numpy(),
                                  source_model.thresholds[policy])
