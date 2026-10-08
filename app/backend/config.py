"""Configuration for the prediction service.

Everything here is **read** from the frozen Phase 11 artefacts. Nothing is
hard-coded that the artefacts already state: the dataset list, the selected
model family, the per-dataset thresholds and the feature contract all come from
`experiments/final/`, so the service cannot drift away from the research it
serves. If a threshold were retyped here and the research were ever re-run, the
two would disagree silently and the service would be reporting a decision the
study did not make.

The research firewall
---------------------
This package reads artefacts and never writes them. It imports from `sdp` only
for definitions — the canonical feature order, the feature descriptions and the
scoring convention — and never for anything that fits, trains or evaluates.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from sdp.datasets import CANONICAL_FEATURES, FEATURE_DESCRIPTIONS

#: Repository root, located relative to this file so the service is
#: independent of the working directory it is started from.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

FINAL_DIR: Path = PROJECT_ROOT / "experiments" / "final"
MODELS_DIR: Path = FINAL_DIR / "models"
THRESHOLDS_CSV: Path = FINAL_DIR / "final_thresholds.csv"
HYPERPARAMETERS_CSV: Path = FINAL_DIR / "final_hyperparameters.csv"
MODEL_MANIFEST: Path = FINAL_DIR / "final_model_manifest.json"

#: The 21 canonical metrics, in the order the fitted pipelines expect. Imported
#: rather than copied: a second list would be a second source of truth.
FEATURES: tuple[str, ...] = tuple(CANONICAL_FEATURES)
N_FEATURES: int = len(FEATURES)

#: Metric meanings, preserved from the research package.
DESCRIPTIONS: dict[str, str] = dict(FEATURE_DESCRIPTIONS)

API_TITLE = "Software Defect Prediction Service"
API_VERSION = "0.1.0"


class ArtefactError(RuntimeError):
    """Raised when a frozen Phase 11 artefact is missing or inconsistent."""


@lru_cache(maxsize=1)
def manifest() -> dict:
    """The Phase 11 run manifest."""
    if not MODEL_MANIFEST.is_file():
        raise ArtefactError(
            f"{MODEL_MANIFEST} not found. The service serves the Phase 11 "
            "final models and cannot start without them.")
    return json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def model_family() -> str:
    """The family Decision 15 selected, read from the manifest."""
    family = manifest().get("selected_model_family")
    if not family:
        raise ArtefactError(
            "the Phase 11 manifest records no selected model family")
    return str(family)


@lru_cache(maxsize=1)
def thresholds() -> dict[str, dict[str, float | str]]:
    """Per-dataset decision thresholds, read from the frozen table.

    The primary threshold is the one Decision 15 fitted from training data
    under the MCC-maximising policy. The other operating points are carried
    through for reporting; the service decides on the primary one only.
    """
    if not THRESHOLDS_CSV.is_file():
        raise ArtefactError(f"{THRESHOLDS_CSV} not found")
    frame = pd.read_csv(THRESHOLDS_CSV)
    table: dict[str, dict[str, float | str]] = {}
    for row in frame.itertuples():
        table[row.dataset] = {
            "primary_policy": row.primary_policy,
            "primary_threshold": float(row.primary_threshold),
            "threshold_source": row.threshold_source,
            "mcc_max": float(row.threshold_mcc_max),
            "f1_max": float(row.threshold_f1_max),
            "budget_top10": float(row.threshold_budget_top10),
            "budget_top20": float(row.threshold_budget_top20),
        }
    return table


@lru_cache(maxsize=1)
def hyperparameters() -> dict[str, dict]:
    """The configuration each dataset's final model was fitted with."""
    if not HYPERPARAMETERS_CSV.is_file():
        raise ArtefactError(f"{HYPERPARAMETERS_CSV} not found")
    frame = pd.read_csv(HYPERPARAMETERS_CSV)
    return {
        row.dataset: {
            "selected_config": json.loads(row.selected_config),
            "n_train": int(row.n_train),
            "n_defective_train": int(row.n_defective_train),
            "model_artifact": row.model_artifact,
        }
        for row in frame.itertuples()
    }


@lru_cache(maxsize=1)
def datasets() -> tuple[str, ...]:
    """The projects a model exists for, in the manifest's order.

    Derived from the artefacts and cross-checked: a dataset the manifest names
    but has no threshold or no model file for would be a half-finished run, and
    serving it would produce predictions from something that is not there.
    """
    declared = tuple(manifest().get("datasets", ()))
    if not declared:
        raise ArtefactError("the Phase 11 manifest names no datasets")
    available = []
    for name in declared:
        if name not in thresholds():
            raise ArtefactError(f"{name} has no threshold in {THRESHOLDS_CSV.name}")
        if not model_path(name).is_file():
            raise ArtefactError(f"{name} has no fitted model at {model_path(name)}")
        available.append(name)
    return tuple(available)


def model_path(dataset: str) -> Path:
    """Where one dataset's final fitted pipeline lives."""
    return MODELS_DIR / f"{dataset}__{model_family()}__final.joblib"


def primary_threshold(dataset: str) -> float:
    return float(thresholds()[dataset]["primary_threshold"])
