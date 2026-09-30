"""Phase 11: global model selection and final evaluation (Decision 15).

The order, and why it is enforced rather than documented
---------------------------------------------------------
    Decision 15 freeze
        -> global nested-CV out-of-fold evidence  (training partitions only)
        -> pooled out-of-fold AP across all five projects
        -> select ONE global model family
        -> per-dataset final hyperparameters      (training partitions only)
        -> fit the final model on each complete training partition
        -> fit the final threshold from training data
        -> ONLY NOW read the sealed test partitions, once per dataset

Every step before the last uses training data alone. The last step is reached
through :class:`SealedTestGate`, which cannot be constructed unless the
selection, the five fitted models and the five thresholds already exist. That
is a real ordering constraint: :func:`evaluate_on_sealed_test` takes a gate as
its first argument, so there is no call site that can reach test data without
having produced the prerequisites first.

It is a constraint on the code path, not a guarantee about a person. Someone
determined to peek can still load a split themselves. What the gate removes is
the accidental route.

What "one global model family" means here
------------------------------------------
One selection event, made once across all five projects. It does **not** mean
one pooled training table: the five projects have prevalences from 6.99% to
28.00% and Decisions 1 and 3 treat them as different populations, so
concatenating them would create a sixth population the study never
characterised. The selected family is therefore fitted **separately** to each
dataset's complete training partition, and the five hyperparameter
configurations may legitimately differ.

Why pooled AP rather than the mean of five APs
-----------------------------------------------
Averaging five average precisions computed at different prevalences weights a
300-row project equally with an 8,708-row one and mixes quantities measured on
incomparable baselines. Pooling puts every training observation on the same
footing and counts it exactly once — the same observation-level basis every
paired contrast in Phases 6 to 9 used.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sdp.config import RANDOM_SEED
from sdp.cross_project import SourceModel, fit_source_model
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import read_tuned_oof
from sdp.metrics import compute_metrics, positive_scores
from sdp.policy import (
    FORBIDDEN_SELECTION_EVIDENCE,
    GLOBAL_SELECTION_METRIC,
    GLOBAL_SELECTION_ORDER,
    GLOBAL_SELECTION_POOLED_ROWS,
    PHASE11_BALANCING,
    PHASE11_DATASETS,
    PHASE11_DUPLICATE_POLICY,
    PHASE11_THRESHOLD_PRIMARY,
    PHASE11_THRESHOLD_REPORTED,
    FinalSelectionError,
    SealedTestError,
    break_selection_tie,
    decision15_design_fingerprint,
    validate_selection_candidate,
)
from sdp.splits import make_split
from sdp.statistics import average_precision_from_oof
from sdp.thresholds import apply_threshold, realised_positive_rate
from sdp.tuning import config_signature

FEATURES = list(CANONICAL_FEATURES)


# ---------------------------------------------------------------------------
# Step 1: pooled out-of-fold evidence, training partitions only
# ---------------------------------------------------------------------------
def load_family_oof(model: str, *,
                    duplicate_policy: str = PHASE11_DUPLICATE_POLICY,
                    seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Every training observation's out-of-fold prediction for one family.

    Reads the nested-CV artefacts produced under the frozen Phase 7 procedure
    — outer 5-fold at seed 42, inner 5-fold at 43, frozen search spaces,
    highest mean inner AP, earliest-candidate tie-break — which is exactly the
    procedure Decision 15 prescribes for selection. Each dataset contributes a
    `dataset` column so the pooled frame remains attributable.

    Row coverage is asserted per dataset: a family whose artefact does not
    cover every training row exactly once cannot enter a pooled comparison
    with one that does.
    """
    validate_selection_candidate(model)
    frames = []
    for dataset in PHASE11_DATASETS:
        split = make_split(dataset, duplicate_policy, seed=seed)
        oof = read_tuned_oof(dataset, duplicate_policy, model,
                             PHASE11_BALANCING)
        oof = oof.sort_values("row_index").reset_index(drop=True)
        assert_complete_oof(oof, split, f"{dataset}/{model}")
        frames.append(oof.assign(dataset=dataset, model=model))
    pooled = pd.concat(frames, ignore_index=True)
    # A global row index, so the pooled frame satisfies the out-of-fold schema
    # the shared AP helper expects without colliding between datasets.
    pooled["row_index"] = np.arange(len(pooled))
    return pooled


def assert_complete_oof(oof: pd.DataFrame, split, label: str = "") -> None:
    """One out-of-fold prediction per training observation, and no more."""
    tag = f"{label}: " if label else ""
    if len(oof) != split.n_train:
        raise FinalSelectionError(
            f"{tag}{len(oof)} out-of-fold rows for {split.n_train} training "
            "observations")
    if sorted(oof["row_index"]) != list(range(split.n_train)):
        raise FinalSelectionError(
            f"{tag}out-of-fold row indices do not cover the training "
            "partition exactly once")
    if not np.array_equal(oof["y_true"].to_numpy(), split.y_train.to_numpy()):
        raise FinalSelectionError(
            f"{tag}out-of-fold labels do not match the training labels")
    if oof["row_index"].max() >= split.n_train:
        raise FinalSelectionError(f"{tag}row index outside the training partition")


def global_selection_table(*, duplicate_policy: str = PHASE11_DUPLICATE_POLICY,
                           seed: int = RANDOM_SEED) -> pd.DataFrame:
    """The Decision 15 selection evidence: one row per candidate family.

    `pooled_oof_average_precision` is the selection statistic. The five
    per-dataset AP columns are **descriptive** and are never averaged to make
    the choice — a fact the column naming and the report both state.
    """
    rows = []
    for model in GLOBAL_SELECTION_ORDER:
        pooled = load_family_oof(model, duplicate_policy=duplicate_policy,
                                 seed=seed)
        record: dict[str, Any] = {
            "model": model,
            "duplicate_policy": duplicate_policy,
            "balancing": PHASE11_BALANCING,
            "pooled_oof_average_precision": average_precision_from_oof(pooled),
            "n_pooled_observations": len(pooled),
            "pooled_prevalence": float(pooled["y_true"].mean()),
        }
        for dataset in PHASE11_DATASETS:
            subset = pooled[pooled["dataset"] == dataset]
            record[f"descriptive_oof_ap_{dataset}"] = \
                average_precision_from_oof(subset)
            record[f"n_{dataset}"] = len(subset)
        rows.append(record)

    frame = pd.DataFrame(rows)
    if frame["n_pooled_observations"].nunique() != 1:
        raise FinalSelectionError(
            "candidate families pooled different numbers of observations; "
            "the comparison would not be like for like")
    return frame


def select_global_family(table: pd.DataFrame) -> tuple[str, dict[str, Any]]:
    """Highest pooled out-of-fold AP; exact ties to the canonical order.

    Comparison uses the repository's float64 values directly. "Exact tie" means
    bitwise equality of the pooled AP, not closeness — two families that differ
    in the fifteenth decimal are ordered by that difference, because inventing a
    tolerance here would be inventing a secondary rule.
    """
    if set(table["model"]) != set(GLOBAL_SELECTION_ORDER):
        raise FinalSelectionError(
            f"selection table must hold exactly {GLOBAL_SELECTION_ORDER}")
    best = table["pooled_oof_average_precision"].max()
    tied = sorted(table.loc[table["pooled_oof_average_precision"] == best,
                            "model"])
    selected = tied[0] if len(tied) == 1 else break_selection_tie(tied)
    return selected, {
        "selected_model": selected,
        "pooled_oof_average_precision": float(best),
        "n_tied_candidates": len(tied),
        "tied_candidates": "|".join(tied),
        "tie_rule": "earliest_in_canonical_order",
        "selection_metric": GLOBAL_SELECTION_METRIC,
        "selection_unit": "global_model_family",
    }


def assert_selection_evidence_is_clean(columns) -> None:
    """The selection table must carry no forbidden evidence.

    Decision 15 lists what may not inform the choice — thresholded metrics,
    ROC-AUC, SHAP, transfer results, feature-selection results, anything from
    the test partition. Checking the schema makes the prohibition inspectable
    rather than merely asserted in prose.
    """
    allowed = {"pooled_oof_average_precision"}
    lowered = [str(c).lower() for c in columns]
    offending = sorted(
        c for c in lowered
        if c not in allowed
        and not c.startswith("descriptive_oof_ap_")
        for fragment in FORBIDDEN_SELECTION_EVIDENCE
        if fragment in c
    )
    if offending:
        raise FinalSelectionError(
            f"selection evidence must not contain {offending}; Decision 15 "
            "permits pooled out-of-fold average precision only")


# ---------------------------------------------------------------------------
# Step 2: per-dataset final model and threshold, training data only
# ---------------------------------------------------------------------------
@dataclass
class FinalModel:
    """One dataset's final fitted model, its configuration and its thresholds."""

    dataset: str
    model: str
    duplicate_policy: str
    pipeline: Any
    selected_config: dict[str, Any]
    thresholds: dict[str, float]
    n_train: int
    n_defective_train: int
    inner_ap_mean: float
    n_candidates: int
    fit_seconds: float = 0.0
    seed: int = RANDOM_SEED

    @property
    def primary_threshold(self) -> float:
        return self.thresholds[PHASE11_THRESHOLD_PRIMARY]


def fit_final_model(dataset: str, model: str, *,
                    duplicate_policy: str = PHASE11_DUPLICATE_POLICY,
                    seed: int = RANDOM_SEED, split=None) -> FinalModel:
    """Select this dataset's final configuration and fit it. Training only.

    Delegates to the tested `cross_project.fit_source_model`, which performs
    exactly the frozen steps Decision 15 prescribes: inner 5-fold CV over the
    complete training partition at random_state 43, the frozen Phase 7 search
    spaces, highest mean inner-fold AP, earliest-candidate tie-break, one refit
    on the whole training partition.

    The thresholds come with it, and they come from the right place: the
    winning configuration's **inner out-of-fold** scores over the training
    partition. Selecting a threshold from the refitted model's scores on its
    own training rows would be in-sample and optimistic; Decision 8 requires
    the nested route, and this is that route applied to the final partition.
    """
    validate_selection_candidate(model)
    if split is None:
        split = make_split(dataset, duplicate_policy, seed=seed)
    started = time.perf_counter()
    fitted: SourceModel = fit_source_model(
        dataset, model, duplicate_policy, seed=seed,
        balancing=PHASE11_BALANCING, split=split)
    return FinalModel(
        dataset=dataset, model=model, duplicate_policy=duplicate_policy,
        pipeline=fitted.pipeline, selected_config=fitted.selected_config,
        thresholds=dict(fitted.thresholds), n_train=split.n_train,
        n_defective_train=int(split.y_train.sum()),
        inner_ap_mean=fitted.inner_ap_mean, n_candidates=fitted.n_candidates,
        fit_seconds=time.perf_counter() - started, seed=seed,
    )


# ---------------------------------------------------------------------------
# Step 3: the gate, then the sealed test
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SealedTestGate:
    """Proof that selection and final fitting happened before the test is read.

    Constructed only by :func:`open_sealed_test_gate`, which checks that a
    family has been selected and that every dataset has a fitted model and a
    fitted threshold. `evaluate_on_sealed_test` requires one, so no code path
    reaches test data without those prerequisites existing first.
    """

    selected_model: str
    datasets: tuple[str, ...]
    design_sha256: str
    opened_utc: str
    selection_evidence: str = field(default="", repr=False)


def open_sealed_test_gate(selected_model: str,
                          final_models: dict[str, FinalModel],
                          *, selection_evidence: str = "") -> SealedTestGate:
    """Open the gate, or refuse and say which prerequisite is missing."""
    from sdp.logging_utils import utc_timestamp

    validate_selection_candidate(selected_model)
    missing = [d for d in PHASE11_DATASETS if d not in final_models]
    if missing:
        raise SealedTestError(
            f"cannot open the sealed test gate: no final model for {missing}. "
            "Every dataset must be fitted before any test partition is read.")
    for dataset, fitted in final_models.items():
        if fitted.model != selected_model:
            raise SealedTestError(
                f"{dataset} was fitted with {fitted.model!r} but the selected "
                f"global family is {selected_model!r}; only the selected "
                "family may reach the sealed test set")
        if PHASE11_THRESHOLD_PRIMARY not in fitted.thresholds:
            raise SealedTestError(
                f"{dataset} has no {PHASE11_THRESHOLD_PRIMARY} threshold; the "
                "final threshold must be fitted before evaluation")
        if not np.isfinite(fitted.primary_threshold):
            raise SealedTestError(f"{dataset} has a non-finite threshold")
    return SealedTestGate(
        selected_model=selected_model,
        datasets=tuple(PHASE11_DATASETS),
        design_sha256=decision15_design_fingerprint(),
        opened_utc=utc_timestamp(),
        selection_evidence=selection_evidence,
    )


def evaluate_on_sealed_test(gate: SealedTestGate, final: FinalModel, *,
                            split=None, seed: int = RANDOM_SEED) -> dict:
    """The single final evaluation for one dataset. Terminal by design.

    Takes an already-fitted model, so nothing is refitted and nothing is
    recalibrated here. The threshold arrives pre-fitted from training data.
    The result is recorded and never returned into any earlier step.

    `experiment.evaluate_on_test` is deliberately **not** used: it rebuilds the
    pipeline with library defaults, which would evaluate a configuration
    Decision 15 did not select.
    """
    if not isinstance(gate, SealedTestGate):
        raise SealedTestError(
            "the sealed test partition is reachable only through a "
            "SealedTestGate produced by open_sealed_test_gate()")
    if final.model != gate.selected_model:
        raise SealedTestError(
            f"{final.dataset} carries {final.model!r} but the gate was opened "
            f"for {gate.selected_model!r}")
    if final.dataset not in gate.datasets:
        raise SealedTestError(f"{final.dataset} is outside the gate's scope")

    if split is None:
        split = make_split(final.dataset, final.duplicate_policy, seed=seed)

    # The one and only read of this dataset's sealed partition.
    scores = positive_scores(final.pipeline, split.X_test)
    if scores is None:
        raise SealedTestError(f"{final.dataset}: the model produced no scores")

    record = {
        "dataset": final.dataset, "model": final.model,
        "duplicate_policy": final.duplicate_policy,
        "balancing": PHASE11_BALANCING,
        "selected_config": config_signature(final.selected_config),
        "n_train": final.n_train, "n_test": len(split.y_test),
        "n_defective_train": final.n_defective_train,
        "n_defective_test": int(split.y_test.sum()),
        "test_prevalence": float(split.y_test.mean()),
        "threshold_policy": PHASE11_THRESHOLD_PRIMARY,
        "threshold_value": final.primary_threshold,
        "threshold_source": "training_inner_oof",
        "test_evaluated": True,
        "evaluation_events_for_this_dataset": 1,
        "design_sha256": gate.design_sha256,
        "gate_opened_utc": gate.opened_utc,
        "random_seed": seed,
    }

    # Primary operating point, then the other frozen policies for reporting.
    primary = compute_metrics(split.y_test,
                              apply_threshold(scores, final.primary_threshold),
                              scores)
    record.update({f"test_{k}": v for k, v in primary.items()})
    for policy in PHASE11_THRESHOLD_REPORTED:
        threshold = final.thresholds[policy]
        metrics = compute_metrics(split.y_test,
                                  apply_threshold(scores, threshold), scores)
        record[f"threshold_{policy}"] = threshold
        record[f"positive_rate_{policy}"] = realised_positive_rate(scores,
                                                                   threshold)
        for name in ("mcc", "f1", "precision", "recall"):
            key = next((k for k in metrics if k == name), None)
            if key is not None:
                record[f"{policy}_test_{name}"] = metrics[key]
    return record


__all__ = [
    "FinalModel", "SealedTestGate", "assert_complete_oof",
    "assert_selection_evidence_is_clean", "evaluate_on_sealed_test",
    "fit_final_model", "global_selection_table", "load_family_oof",
    "open_sealed_test_gate", "select_global_family",
]
