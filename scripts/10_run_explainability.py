"""Phase 10: compute SHAP explanations for the 60 confirmatory cells (Decision 14).

5 datasets x 2 duplicate policies x 6 confirmatory models, `balancing=none`,
`all_21_features`. Each cell fits ONE deployable model on the training
partition and explains it on a class-stratified sample of min(n_train, 500)
training rows, with a 100-row class-stratified background.

The six models in a cell share one fitted split and one explained row sample,
so their attributions describe the same observations.

Writes
------
experiments/explainability/*.npz          60 raw SHAP artefacts
experiments/results/phase10_manifest.json run provenance

Never writes
------------
experiments/oof/, oof_tuned/, oof_feature_selection/, oof_cross_project/
models/            (no fitted model is persisted)
anything under data/raw/
any performance metric, any test prediction

Usage
-----
    python scripts/10_run_explainability.py --dry-run
    python scripts/10_run_explainability.py --preflight        # one cheap cell, no writes
    python scripts/10_run_explainability.py --svm-preflight    # measure SVM cost, no writes
    python scripts/10_run_explainability.py                    # the 60 cells
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from sdp.config import RANDOM_SEED, RESULTS_DIR, ensure_directories
from sdp.experiment import (
    CROSS_PROJECT_OOF_DIR,
    EXPLAINABILITY_DIR,
    FS_OOF_DIR,
    OOF_DIR,
    TUNED_OOF_DIR,
)
from sdp.explainability import (
    assert_no_performance_fields,
    explain_cell,
    fit_explainability_model,
    write_artefact,
)
from sdp.logging_utils import get_logger, utc_timestamp
from sdp.policy import (
    DUPLICATE_POLICIES,
    EXPLAIN_BACKGROUND_RULE,
    EXPLAIN_BACKGROUND_SIZE,
    EXPLAIN_SAMPLE_MAX,
    EXPLAIN_SAMPLE_RULE,
    PHASE10_BALANCING,
    PHASE10_DATASETS,
    PHASE10_FEATURE_CONFIG,
    PHASE10_MODELS,
    SHAP_EXPLAINER_MAPPING,
    explain_sample_size,
    phase10_design_fingerprint,
)
from sdp.splits import make_split

LOGGER = get_logger("sdp.phase10.run", log_file="10_run_explainability.log")

MANIFEST = RESULTS_DIR / "phase10_manifest.json"
PROTECTED = (OOF_DIR, TUNED_OOF_DIR, FS_OOF_DIR, CROSS_PROJECT_OOF_DIR)


def cell_key(dataset: str, duplicate_policy: str, model: str) -> str:
    return f"{dataset}|{duplicate_policy}|{model}"


def build_grid(datasets=None) -> list[tuple[str, str, str]]:
    """The 60 cells, grouped so a split is loaded once per dataset x policy."""
    return [(d, p, m)
            for d in (datasets or PHASE10_DATASETS)
            for p in DUPLICATE_POLICIES
            for m in PHASE10_MODELS]


def load_manifest() -> dict:
    if MANIFEST.is_file():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        stored, current = manifest.get("design_sha256"), phase10_design_fingerprint()
        if stored and stored != current:
            raise SystemExit(
                f"The Phase 10 design has changed since this run started "
                f"(manifest {stored[:12]}, current {current[:12]}). A sample "
                "rule, background size, explainer mapping or model set was "
                "edited. Resuming would mix two methodologies."
            )
        return manifest
    import shap
    import sklearn
    import platform

    return {
        "created_utc": utc_timestamp(), "decision": 14, "seed": RANDOM_SEED,
        "design_sha256": phase10_design_fingerprint(),
        "test_evaluated": False,
        "software": {"python": platform.python_version(),
                     "scikit_learn": sklearn.__version__,
                     "shap": shap.__version__},
        "sampling": {"explain_rule": EXPLAIN_SAMPLE_RULE,
                     "explain_max": EXPLAIN_SAMPLE_MAX,
                     "background_rule": EXPLAIN_BACKGROUND_RULE,
                     "background_size": EXPLAIN_BACKGROUND_SIZE},
        "explainer_mapping": dict(SHAP_EXPLAINER_MAPPING),
        "feature_config": PHASE10_FEATURE_CONFIG,
        "balancing": PHASE10_BALANCING,
        "cells": {},
    }


def save_manifest(manifest: dict) -> None:
    manifest["updated_utc"] = utc_timestamp()
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=str),
                        encoding="utf-8")


def run_cell(dataset: str, duplicate_policy: str, model: str,
             split_cache: dict, *, persist: bool = True) -> tuple[dict, pd.DataFrame]:
    """One cell: fit, explain, validate, optionally persist. No metric emitted."""
    if (dataset, duplicate_policy) not in split_cache:
        split_cache[(dataset, duplicate_policy)] = make_split(
            dataset, duplicate_policy, seed=RANDOM_SEED)
    split = split_cache[(dataset, duplicate_policy)]

    explanation = explain_cell(dataset, model, duplicate_policy,
                               seed=RANDOM_SEED, split=split)
    importance = explanation.importance()
    assert_no_performance_fields(importance.columns)

    if persist:
        write_artefact(explanation)

    record = {
        "dataset": dataset, "duplicate_policy": duplicate_policy,
        "model": model, "explainer": explanation.explainer,
        "balancing": PHASE10_BALANCING,
        "feature_config": PHASE10_FEATURE_CONFIG,
        "n_explained": explanation.n_explained,
        "n_background": explanation.n_background,
        "n_train": explanation.n_train,
        "selected_config": explanation.selected_config,
        "fit_seconds": explanation.fit_seconds,
        "shap_seconds": explanation.shap_seconds,
        "random_seed": RANDOM_SEED,
        "design_sha256": phase10_design_fingerprint(),
        "methodology_decision": 14,
        "test_evaluated": False,
    }
    return record, importance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append",
                        choices=list(PHASE10_DATASETS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true",
                        help="one cheap cell end to end; persists nothing")
    parser.add_argument("--svm-preflight", action="store_true",
                        help="measure the SVM explanation cost; persists nothing")
    args = parser.parse_args()

    ensure_directories()
    grid = build_grid(args.dataset)
    LOGGER.info("Phase 10 design fingerprint: %s",
                phase10_design_fingerprint()[:16])
    LOGGER.info("Cells: %d (%d datasets x %d policies x %d models)", len(grid),
                len(PHASE10_DATASETS), len(DUPLICATE_POLICIES),
                len(PHASE10_MODELS))

    if args.dry_run:
        for dataset, policy, model in grid:
            split = make_split(dataset, policy, seed=RANDOM_SEED)
            LOGGER.info("  %-46s explain %3d / %5d rows  -> %s",
                        cell_key(dataset, policy, model),
                        explain_sample_size(split.n_train), split.n_train,
                        SHAP_EXPLAINER_MAPPING[model])
        return 0

    if args.svm_preflight:
        return run_svm_preflight()

    if args.preflight:
        started = time.perf_counter()
        record, importance = run_cell("CM1", "primary_all_rows",
                                      "logistic_regression", {}, persist=False)
        LOGGER.info("PREFLIGHT %s | explainer=%s | explained=%d | rows=%d | "
                    "norm sum=%.6f | %.1fs",
                    cell_key("CM1", "primary_all_rows", "logistic_regression"),
                    record["explainer"], record["n_explained"],
                    len(importance), importance["normalized_importance"].sum(),
                    time.perf_counter() - started)
        if EXPLAINABILITY_DIR.exists() and any(EXPLAINABILITY_DIR.iterdir()):
            raise SystemExit("preflight must not persist artefacts")
        LOGGER.info("Preflight complete. Nothing persisted.")
        return 0

    protected_before = {d.name: sorted(p.name for p in d.glob("*.csv"))
                        for d in PROTECTED}
    manifest = load_manifest()
    done = set(manifest["cells"])
    pending = [c for c in grid if cell_key(*c) not in done]
    LOGGER.info("%d cell(s) complete, %d to run.", len(grid) - len(pending),
                len(pending))

    split_cache: dict = {}
    importances: list[pd.DataFrame] = []
    for index, (dataset, policy, model) in enumerate(pending, start=1):
        key = cell_key(dataset, policy, model)
        LOGGER.info("[%d/%d] %s", index, len(pending), key)
        started = time.perf_counter()
        record, importance = run_cell(dataset, policy, model, split_cache)
        importances.append(importance)
        elapsed = time.perf_counter() - started
        manifest["cells"][key] = {**record, "seconds": elapsed,
                                  "completed_utc": utc_timestamp()}
        LOGGER.info("  %s | %d rows | fit %.1fs | shap %.1fs | total %.1fs",
                    record["explainer"], record["n_explained"],
                    record["fit_seconds"], record["shap_seconds"], elapsed)
        save_manifest(manifest)

    protected_after = {d.name: sorted(p.name for p in d.glob("*.csv"))
                       for d in PROTECTED}
    if protected_before != protected_after:
        raise SystemExit("Phase 4-9 artefacts changed during the run.")

    artefacts = sorted(EXPLAINABILITY_DIR.glob("*.npz"))
    manifest["artefacts"] = len(artefacts)
    manifest["completed_utc"] = utc_timestamp()
    save_manifest(manifest)
    LOGGER.info("Wrote %d raw artefacts to %s", len(artefacts),
                EXPLAINABILITY_DIR)
    LOGGER.info("Phase 4-9 artefacts intact: %s",
                {k: len(v) for k, v in protected_after.items()})
    LOGGER.info("Run `python scripts/10_summarise_explanations.py` for tables "
                "and figures.")
    return 0


def run_svm_preflight() -> int:
    """Measure the real SVM explanation cost. Training data only, no writes.

    Decision 14 fixes the 500-row cap and the 100-row background, so this
    measures the frozen configuration rather than searching for a cheaper one.
    Three cases: a small training partition, a JM1-sized one, and an actual
    capped cell.
    """
    cases = [("Small", "KC2", "sensitivity_exact_dedup"),
             ("JM1-sized", "JM1", "primary_all_rows"),
             ("Actual 500-row cell", "KC1", "primary_all_rows")]
    LOGGER.info("=== SVM PREFLIGHT (frozen configuration, no writes) ===")
    rows = []
    for label, dataset, policy in cases:
        split = make_split(dataset, policy, seed=RANDOM_SEED)
        started = time.perf_counter()
        source_model = fit_explainability_model(dataset, "svm", policy,
                                                seed=RANDOM_SEED, split=split)
        fit_seconds = time.perf_counter() - started

        started = time.perf_counter()
        explanation = explain_cell(dataset, "svm", policy, seed=RANDOM_SEED,
                                   split=split, source_model=source_model)
        total_seconds = time.perf_counter() - started
        rows.append({
            "case": label, "dataset": dataset, "duplicate_policy": policy,
            "n_train": split.n_train, "rows_explained": explanation.n_explained,
            "background": explanation.n_background,
            "fit_seconds": round(fit_seconds, 1),
            "shap_seconds": round(explanation.shap_seconds, 1),
            "total_seconds": round(fit_seconds + total_seconds, 1),
            "shape": str(explanation.shap_values.shape),
            "finite": bool(np.isfinite(explanation.shap_values).all()),
        })
        LOGGER.info("%-22s %-4s %-24s n_train=%5d explained=%3d shap=%7.1fs "
                    "fit=%7.1fs shape=%s",
                    label, dataset, policy, split.n_train,
                    explanation.n_explained, explanation.shap_seconds,
                    fit_seconds, explanation.shap_values.shape)

    frame = pd.DataFrame(rows)
    LOGGER.info("\n%s", frame.to_string(index=False))
    projected = frame["shap_seconds"].sum()
    LOGGER.info("Measured SVM SHAP seconds across the three cases: %.1f", projected)
    if EXPLAINABILITY_DIR.exists() and any(EXPLAINABILITY_DIR.iterdir()):
        raise SystemExit("the preflight must not persist artefacts")
    LOGGER.info("SVM preflight complete. Nothing persisted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
