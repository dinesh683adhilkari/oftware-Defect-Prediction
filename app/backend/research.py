"""Read-only endpoints that publish the frozen research results.

Why this is a separate module
-----------------------------
`main.py` owns the prediction contract. Nothing here touches it: these routes
only read `experiments/final/` and `experiments/explainability/` and hand the
numbers to the front end unchanged. Keeping them apart means the prediction
semantics the study validated cannot be disturbed by a reporting change.

What these endpoints are, and are not
-------------------------------------
They **publish** results the research already produced and sealed. They do not
recompute, re-evaluate, re-fit or re-select anything. In particular
`/api/final-results` serves the Phase 11 held-out evaluation exactly as
`final_test_results.csv` records it; the sealed partitions were opened once, by
Phase 11, and this module reads the recorded outcome rather than reopening them.

The SHAP arrays were computed in Phase 10 **on training partitions**
(`test_evaluated` is False in every artefact). That is carried through into the
response as `computed_on` so the front end cannot present them as test-set
explanations. Per-prediction SHAP for user-supplied metrics does not exist in
the research artefacts and is not synthesised here.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from app.backend import config

router = APIRouter(prefix="/api", tags=["research"])

EXPLAINABILITY_DIR = config.PROJECT_ROOT / "experiments" / "explainability"
SELECTION_CSV = config.FINAL_DIR / "global_selection_results.csv"
TEST_RESULTS_CSV = config.FINAL_DIR / "final_test_results.csv"

#: The four threshold policies Phase 11 recorded, and the column prefix each
#: one's metrics are stored under.
OPERATING_POINTS: tuple[tuple[str, str], ...] = (
    ("mcc_max", "mcc_max"),
    ("f1_max", "f1_max"),
    ("budget_top10", "budget_top10"),
    ("budget_top20", "budget_top20"),
)


def _float(value: Any) -> float | None:
    """CSV cells to JSON-safe floats; a blank or non-finite cell becomes null."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _int(value: Any) -> int | None:
    number = _float(value)
    return None if number is None else int(number)


@lru_cache(maxsize=1)
def _test_results() -> pd.DataFrame:
    if not TEST_RESULTS_CSV.is_file():
        raise config.ArtefactError(f"{TEST_RESULTS_CSV.name} not found")
    return pd.read_csv(TEST_RESULTS_CSV)


@lru_cache(maxsize=1)
def _selection() -> pd.DataFrame:
    if not SELECTION_CSV.is_file():
        raise config.ArtefactError(f"{SELECTION_CSV.name} not found")
    return pd.read_csv(SELECTION_CSV)


@router.get("/final-results")
def final_results() -> dict[str, Any]:
    """Phase 11's held-out evaluation, as recorded. Not recomputed."""
    try:
        frame = _test_results()
        manifest = config.manifest()
    except config.ArtefactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    datasets = []
    for row in frame.to_dict("records"):
        try:
            selected = json.loads(row.get("selected_config") or "{}")
        except json.JSONDecodeError:
            selected = {}

        points = []
        for policy, prefix in OPERATING_POINTS:
            threshold = _float(row.get(f"threshold_{prefix}"))
            if threshold is None:
                continue
            points.append({
                "policy": policy,
                "threshold": threshold,
                "positive_rate": _float(row.get(f"positive_rate_{prefix}")),
                "mcc": _float(row.get(f"{prefix}_test_mcc")),
                "f1": _float(row.get(f"{prefix}_test_f1")),
                "precision": _float(row.get(f"{prefix}_test_precision")),
                "recall": _float(row.get(f"{prefix}_test_recall")),
                "is_primary": policy == str(row.get("threshold_policy")),
            })

        datasets.append({
            "dataset": str(row.get("dataset")),
            "model": str(row.get("model")),
            "duplicate_policy": str(row.get("duplicate_policy")),
            "balancing": str(row.get("balancing")),
            "selected_config": selected,
            "n_train": _int(row.get("n_train")),
            "n_test": _int(row.get("n_test")),
            "n_defective_train": _int(row.get("n_defective_train")),
            "n_defective_test": _int(row.get("n_defective_test")),
            "test_prevalence": _float(row.get("test_prevalence")),
            "threshold_policy": str(row.get("threshold_policy")),
            "threshold_value": _float(row.get("threshold_value")),
            "threshold_source": str(row.get("threshold_source")),
            "metrics": {
                "average_precision": _float(row.get("test_average_precision")),
                "ap_baseline": _float(row.get("test_ap_baseline")),
                "ap_lift": _float(row.get("test_ap_lift")),
                "pr_auc_trapezoid": _float(row.get("test_pr_auc_trapezoid")),
                "roc_auc": _float(row.get("test_roc_auc")),
                "precision": _float(row.get("test_precision")),
                "recall": _float(row.get("test_recall")),
                "f1": _float(row.get("test_f1")),
                "mcc": _float(row.get("test_mcc")),
                "balanced_accuracy": _float(row.get("test_balanced_accuracy")),
                "specificity": _float(row.get("test_specificity")),
                "accuracy": _float(row.get("test_accuracy")),
            },
            "confusion": {
                "tn": _int(row.get("test_tn")),
                "fp": _int(row.get("test_fp")),
                "fn": _int(row.get("test_fn")),
                "tp": _int(row.get("test_tp")),
            },
            "operating_points": points,
        })

    return {
        "evaluation": "final_held_out_test",
        "recomputed": False,
        "model_family": config.model_family(),
        "phase": int(manifest.get("phase", 11)),
        "decision": int(manifest.get("decision", 15)),
        "seed": int(manifest.get("seed", 42)),
        "duplicate_policy": str(manifest.get("duplicate_policy", "")),
        "feature_config": str(manifest.get("feature_config", "")),
        "balancing": str(manifest.get("balancing", "")),
        "design_fingerprint": str(manifest.get("decision15_design_sha256", "")),
        "datasets": datasets,
    }


@router.get("/global-selection")
def global_selection() -> dict[str, Any]:
    """The pooled out-of-fold comparison that chose one model family."""
    try:
        frame = _selection()
        manifest = config.manifest()
    except config.ArtefactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    names = tuple(config.datasets())
    candidates = []
    for row in frame.to_dict("records"):
        per_dataset = {
            name: {
                "average_precision": _float(row.get(f"descriptive_oof_ap_{name}")),
                "n": _int(row.get(f"n_{name}")),
            }
            for name in names
            if f"descriptive_oof_ap_{name}" in row
        }
        candidates.append({
            "model": str(row.get("model")),
            "duplicate_policy": str(row.get("duplicate_policy")),
            "balancing": str(row.get("balancing")),
            "pooled_average_precision": _float(row.get("pooled_oof_average_precision")),
            "n_pooled_observations": _int(row.get("n_pooled_observations")),
            "pooled_prevalence": _float(row.get("pooled_prevalence")),
            "per_dataset": per_dataset,
            "is_selected": str(row.get("model")) == config.model_family(),
        })

    evidence = manifest.get("selection_evidence") or {}
    return {
        "selection_metric": str(manifest.get("selection_metric", "")),
        "selection_unit": str(manifest.get("selection_unit", "")),
        "selected_model_family": config.model_family(),
        "hyperparameter_selection": str(manifest.get("hyperparameter_selection", "")),
        "outer_cv": _int(manifest.get("outer_cv")),
        "inner_cv": _int(manifest.get("inner_cv")),
        "n_tied_candidates": _int(evidence.get("n_tied_candidates")),
        "tie_rule": str(evidence.get("tie_rule", "")),
        "pooled_observations": _int(manifest.get("pooled_observations")),
        "candidates": candidates,
    }


@lru_cache(maxsize=8)
def _shap_summary(dataset: str, policy: str) -> dict[str, Any]:
    """Mean |SHAP| per feature for one dataset's selected-family artefact."""
    family = config.model_family()
    path = EXPLAINABILITY_DIR / f"{dataset}__{policy}__{family}.npz"
    if not path.is_file():
        raise config.ArtefactError(
            f"no explainability artefact for {dataset} under {policy}")

    with np.load(path, allow_pickle=True) as archive:
        shap_values = np.asarray(archive["shap_values"], dtype="float64")
        names = [str(name) for name in archive["feature_names"]]
        meta = {
            "explainer": str(archive["explainer"]),
            "shap_version": str(archive["shap_version"]),
            "design_fingerprint": str(archive["design_sha256"]),
            "seed": int(archive["seed"]),
            "test_evaluated": bool(archive["test_evaluated"]),
            "n_background": int(np.asarray(archive["background_index"]).size),
        }

    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)
    order = np.argsort(mean_abs)[::-1]

    features = [
        {
            "name": names[index],
            "description": config.DESCRIPTIONS.get(names[index], ""),
            "mean_abs_shap": float(mean_abs[index]),
            "mean_shap": float(mean_signed[index]),
            "rank": rank,
        }
        for rank, index in enumerate(order, start=1)
    ]

    return {
        "dataset": dataset,
        "model": family,
        "duplicate_policy": policy,
        "n_rows_explained": int(shap_values.shape[0]),
        # Phase 10 explained training partitions; saying so here stops the UI
        # from presenting these as held-out explanations.
        "computed_on": "training_partition",
        "phase": 10,
        "features": features,
        **meta,
    }


@router.get("/explainability/{dataset}")
def explainability(dataset: str, duplicate_policy: str = "primary_all_rows"
                   ) -> dict[str, Any]:
    """Phase 10 global SHAP importance for one dataset's selected family."""
    if dataset not in config.datasets():
        raise HTTPException(
            status_code=404,
            detail=f"unknown dataset {dataset!r}; this service serves "
                   f"{', '.join(config.datasets())}")
    try:
        return _shap_summary(dataset, duplicate_policy)
    except config.ArtefactError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
