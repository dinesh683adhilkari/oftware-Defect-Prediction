"""Phase 9: run the cross-project transfer grid (Decision 13).

20 ordered source -> target pairs x 6 confirmatory models x 2 duplicate
policies = 240 transfer evaluations, from 60 fitted source models.

The unit of work is a **source cell** (source, model, policy): tune once, fit
once, then score all four targets from that one pipeline. Fits are counted at
runtime, not assumed, and the count is checked against the frozen formula
before the cell is marked complete.

Writes
------
experiments/results/phase9_results.csv         240 x 5 threshold policies
experiments/results/phase9_source_models.csv   60 source-side selections
experiments/results/phase9_manifest.json
experiments/oof_cross_project/*.csv            240 transfer score files

Never writes
------------
experiments/oof/, experiments/oof_tuned/, experiments/oof_feature_selection/
anything under data/raw/
any test-set metric

Usage
-----
    python scripts/09_run_cross_project.py --dry-run
    python scripts/09_run_cross_project.py --preflight   # one source cell, scratch only
    python scripts/09_run_cross_project.py               # the full grid
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from sdp.config import RANDOM_SEED, RESULTS_DIR, ensure_directories
from sdp.cross_project import (
    assert_source_only_preprocessing,
    assert_transfer_pairing,
    count_fits,
    expected_fits,
    fit_source_model,
    realised_rate,
    thresholded_transfer_metrics,
    transfer_frame,
    within_target_frame,
)
from sdp.experiment import (
    CROSS_PROJECT_OOF_DIR,
    FEATURE_CONFIG_ALL,
    FS_OOF_DIR,
    OOF_DIR,
    TUNED_OOF_DIR,
    ExperimentRecord,
    validate_results_frame,
    write_cross_project_oof,
)
from sdp.logging_utils import get_logger, utc_timestamp
from sdp.metrics import METRIC_NAMES
from sdp.policy import (
    CROSS_PROJECT_DATASETS,
    DUPLICATE_POLICIES,
    PHASE8_BALANCING,
    PHASE8_MODELS,
    THRESHOLD_POLICIES,
    transfer_family,
    transfer_pairs,
)
from sdp.splits import cv_scheme_description, make_split
from sdp.tuning import SEARCH_SPACES, config_signature

LOGGER = get_logger("sdp.phase9.run", log_file="09_run_cross_project.log")

RESULTS = RESULTS_DIR / "phase9_results.csv"
SOURCE_MODELS = RESULTS_DIR / "phase9_source_models.csv"
PARTIAL_RESULTS = RESULTS_DIR / "phase9_results.partial.csv"
PARTIAL_SOURCES = RESULTS_DIR / "phase9_source_models.partial.csv"
MANIFEST = RESULTS_DIR / "phase9_manifest.json"
PROTECTED = (OOF_DIR, TUNED_OOF_DIR, FS_OOF_DIR)


def cell_key(source: str, model: str, policy: str) -> str:
    return f"{source}|{model}|{policy}"


def source_cells(datasets=None) -> list[tuple[str, str, str]]:
    """The 60 source cells, in a fixed order so a resume repeats the plan."""
    return [(s, m, p)
            for s in (datasets or CROSS_PROJECT_DATASETS)
            for p in DUPLICATE_POLICIES
            for m in PHASE8_MODELS]


def design_fingerprint() -> str:
    """Hash of everything Decision 13 freezes about the Phase 9 design."""
    payload = {
        "decision": 13,
        "datasets": list(CROSS_PROJECT_DATASETS),
        "pairs": [list(p) for p in transfer_pairs()],
        "models": list(PHASE8_MODELS),
        "balancing": PHASE8_BALANCING,
        "policies": list(DUPLICATE_POLICIES),
        "feature_config": FEATURE_CONFIG_ALL,
        "search_spaces": {m: {"values": {k: list(v) for k, v in s.values.items()},
                              "mode": s.mode, "n_candidates": s.n_candidates}
                          for m, s in sorted(SEARCH_SPACES.items())},
        "seed": RANDOM_SEED,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_manifest() -> dict:
    if MANIFEST.is_file():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        stored, current = manifest.get("design_sha256"), design_fingerprint()
        if stored and stored != current:
            raise SystemExit(
                f"The Phase 9 design has changed since this grid started "
                f"(manifest {stored[:12]}, current {current[:12]}). Resuming "
                "would mix two methodologies in one results table."
            )
        return manifest
    return {"created_utc": utc_timestamp(), "seed": RANDOM_SEED, "decision": 13,
            "design_sha256": design_fingerprint(),
            "total_fits": 0, "cells": {}}


def save_manifest(manifest: dict) -> None:
    manifest["updated_utc"] = utc_timestamp()
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_source_cell(source: str, model: str, policy: str, split_cache: dict,
                    *, persist: bool = True) -> tuple[list[dict], dict, int]:
    """Tune and fit ONE source model, then score all four of its targets."""
    if (source, policy) not in split_cache:
        split_cache[(source, policy)] = make_split(source, policy, seed=RANDOM_SEED)
    source_split = split_cache[(source, policy)]

    with count_fits() as counter:
        source_model = fit_source_model(source, model, policy,
                                        seed=RANDOM_SEED,
                                        balancing=PHASE8_BALANCING,
                                        split=source_split)
        fits_after_source = counter.count

        rows: list[dict] = []
        for target in CROSS_PROJECT_DATASETS:
            if target == source:
                continue
            if (target, policy) not in split_cache:
                split_cache[(target, policy)] = make_split(target, policy,
                                                           seed=RANDOM_SEED)
            target_split = split_cache[(target, policy)]

            # Leakage guard: the fitted preprocessing must describe the source.
            assert_source_only_preprocessing(source_model, source_split,
                                             target_split)

            transfer = transfer_frame(source_model, target,
                                      target_split=target_split)
            within = within_target_frame(target, policy, model)
            assert_transfer_pairing(transfer, within, target=target,
                                    duplicate_policy=policy,
                                    reference_policy=policy,
                                    target_split=target_split,
                                    label=f"{source}->{target}/{model}/{policy}")
            if persist:
                write_cross_project_oof(transfer, source, target, policy, model,
                                        PHASE8_BALANCING)

            prevalence = float(target_split.y_train.mean())
            for threshold_policy in THRESHOLD_POLICIES:
                record = ExperimentRecord(
                    dataset=target, duplicate_policy=policy, model=model,
                    balancing=PHASE8_BALANCING,
                    feature_config=FEATURE_CONFIG_ALL,
                    threshold_policy=threshold_policy, random_seed=RANDOM_SEED,
                    cv_scheme="cross_project_transfer(source_fit, target_train_score)",
                    inner_cv_scheme=cv_scheme_description(seed=RANDOM_SEED + 1),
                    preprocessing="median_impute+robust_scale_where_needed"
                                  "(fitted on SOURCE training only)",
                    timestamp_utc=utc_timestamp(),
                    n_rows_total=target_split.n_train + target_split.n_test,
                    n_train=target_split.n_train, n_test=target_split.n_test,
                    n_defective_train=int(target_split.y_train.sum()),
                    n_defective_test=int(target_split.y_test.sum()),
                )
                record.metrics = dict(thresholded_transfer_metrics(
                    transfer, source_model, threshold_policy))
                record.threshold_value_mean = source_model.thresholds[threshold_policy]
                record.threshold_value_std = 0.0     # one source threshold, not a fold mean
                record.realised_positive_rate_mean = realised_rate(
                    transfer, source_model, threshold_policy)
                # Phase 9 never evaluates the sealed test set.
                record.metrics.update({f"test_{n}": float("nan")
                                       for n in METRIC_NAMES})

                row = record.to_row()
                row.update({
                    "source_dataset": source, "target_dataset": target,
                    "transfer_pair": f"{source}->{target}",
                    "family": transfer_family(target, policy),
                    "selected_config": config_signature(source_model.selected_config),
                    "source_inner_ap_mean": source_model.inner_ap_mean,
                    "source_inner_ap_std": source_model.inner_ap_std,
                    "n_candidates": source_model.n_candidates,
                    "n_source_train": source_model.n_source_train,
                    "n_target_train": target_split.n_train,
                    "target_prevalence": prevalence,
                    "methodology_decision": 13,
                    "design_sha256": design_fingerprint(),
                })
                rows.append(row)

    source_row = {
        "source_dataset": source, "model": model, "duplicate_policy": policy,
        "selected_config": config_signature(source_model.selected_config),
        "selected_candidate_index": source_model.selected_index,
        "n_candidates": source_model.n_candidates,
        "inner_ap_mean": source_model.inner_ap_mean,
        "inner_ap_std": source_model.inner_ap_std,
        "n_source_train": source_model.n_source_train,
        "fit_seconds": source_model.fit_seconds,
        "n_fits": fits_after_source,
        "n_fits_expected": expected_fits(model),
        "n_fits_during_scoring": counter.count - fits_after_source,
        "random_seed": RANDOM_SEED,
        **{f"threshold_{p}": source_model.thresholds[p] for p in THRESHOLD_POLICIES},
    }

    # The architectural claim, checked rather than asserted in prose.
    if fits_after_source != expected_fits(model):
        raise SystemExit(
            f"{cell_key(source, model, policy)}: {fits_after_source} fits, "
            f"expected {expected_fits(model)}. Stopping before the grid "
            "continues under an unexplained fit count."
        )
    if counter.count != fits_after_source:
        raise SystemExit(
            f"{cell_key(source, model, policy)}: "
            f"{counter.count - fits_after_source} fit(s) occurred while scoring "
            "targets. The source model must be fitted once and reused."
        )
    return rows, source_row, counter.count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=list(CROSS_PROJECT_DATASETS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true",
                        help="one cheap source cell; persists nothing")
    args = parser.parse_args()

    ensure_directories()
    cells = source_cells(args.dataset)
    if args.preflight:
        cells = [("CM1", "logistic_regression", "primary_all_rows")]

    budget = sum(expected_fits(m) for _, m, _ in cells)
    LOGGER.info("Phase 9 design fingerprint: %s", design_fingerprint()[:16])
    LOGGER.info("Source cells: %d | transfer evaluations: %d | planned fits: %d",
                len(cells), len(cells) * (len(CROSS_PROJECT_DATASETS) - 1), budget)

    if args.dry_run:
        for source, model, policy in cells:
            LOGGER.info("  %-46s %4d fits -> 4 targets",
                        cell_key(source, model, policy), expected_fits(model))
        return 0

    protected_before = {d.name: sorted(p.name for p in d.glob("*.csv"))
                        for d in PROTECTED}

    if args.preflight:
        started = time.perf_counter()
        rows, source_row, fits = run_source_cell(*cells[0], {}, persist=False)
        LOGGER.info("PREFLIGHT %s: %d fits (expected %d), %d scoring fits, "
                    "%d result rows, %.1fs",
                    cell_key(*cells[0]), fits, expected_fits(cells[0][1]),
                    source_row["n_fits_during_scoring"], len(rows),
                    time.perf_counter() - started)
        frame = pd.DataFrame(rows)
        validate_results_frame(frame)
        LOGGER.info("schema valid | test_evaluated any: %s | pairs: %s",
                    bool(frame["test_evaluated"].any()),
                    sorted(frame["transfer_pair"].unique()))
        if CROSS_PROJECT_OOF_DIR.exists() and any(CROSS_PROJECT_OOF_DIR.iterdir()):
            raise SystemExit("preflight must not persist artefacts")
        LOGGER.info("Preflight complete. Nothing persisted.")
        return 0

    manifest = load_manifest()
    done = set(manifest["cells"])
    results, sources = [], []
    for partial, sink, keys in ((PARTIAL_RESULTS, results,
                                 ("source_dataset", "model", "duplicate_policy")),
                                (PARTIAL_SOURCES, sources,
                                 ("source_dataset", "model", "duplicate_policy"))):
        if partial.is_file():
            frame = pd.read_csv(partial)
            keep = frame[[cell_key(s, m, p) in done for s, m, p
                          in zip(*(frame[k] for k in keys), strict=True)]]
            if len(keep) < len(frame):
                LOGGER.warning("Discarding %d row(s) from incomplete cells.",
                               len(frame) - len(keep))
            sink.extend(keep.to_dict("records"))

    split_cache: dict = {}
    pending = [c for c in cells if cell_key(*c) not in done]
    LOGGER.info("%d cell(s) complete, %d to run.", len(cells) - len(pending),
                len(pending))

    for index, (source, model, policy) in enumerate(pending, start=1):
        key = cell_key(source, model, policy)
        started = time.perf_counter()
        LOGGER.info("[%d/%d] %s (%d fits -> 4 targets)", index, len(pending),
                    key, expected_fits(model))
        rows, source_row, fits = run_source_cell(source, model, policy, split_cache)
        results.extend(rows)
        sources.append(source_row)
        elapsed = time.perf_counter() - started
        manifest["cells"][key] = {"completed_utc": utc_timestamp(),
                                  "seconds": elapsed, "fits": fits,
                                  "transfer_rows": len(rows)}
        manifest["total_fits"] = manifest.get("total_fits", 0) + fits
        LOGGER.info("  inner AP %.4f | %d fits | %.1fs",
                    source_row["inner_ap_mean"], fits, elapsed)
        pd.DataFrame(results).to_csv(PARTIAL_RESULTS, index=False)
        pd.DataFrame(sources).to_csv(PARTIAL_SOURCES, index=False)
        save_manifest(manifest)

    protected_after = {d.name: sorted(p.name for p in d.glob("*.csv"))
                       for d in PROTECTED}
    if protected_before != protected_after:
        raise SystemExit("Phase 4-8 artefacts changed during the run.")

    frame = pd.DataFrame(results)
    validate_results_frame(frame)
    if frame["test_evaluated"].any():
        raise SystemExit("a Phase 9 row claims a test-set evaluation")
    test_columns = [c for c in frame.columns if c.startswith("test_")
                    and c not in ("test_size", "test_evaluated")]
    if not frame[test_columns].isna().all().all():
        raise SystemExit("a Phase 9 row carries a non-NaN test metric")

    frame.to_csv(RESULTS, index=False)
    pd.DataFrame(sources).to_csv(SOURCE_MODELS, index=False)
    for partial in (PARTIAL_RESULTS, PARTIAL_SOURCES):
        partial.unlink(missing_ok=True)

    LOGGER.info("Wrote %s (%d rows) and %s (%d rows).", RESULTS.name, len(frame),
                SOURCE_MODELS.name, len(sources))
    LOGGER.info("TOTAL FITS: %d (expected %d)", manifest["total_fits"], budget)
    LOGGER.info("Phase 4-8 artefacts intact: %s",
                {k: len(v) for k, v in protected_after.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
