"""Phase 7: run the nested hyperparameter-tuning grid (Decision 11).

Seven candidates x 5 datasets x 2 duplicate policies = 70 cells, 19,850 fits.
The grid is checkpointed per cell: the manifest is the authority on what is
complete, and rows belonging to a cell the manifest does not mark complete are
discarded on resume. That rule exists because Phase 6 produced duplicated rows
when a manifest entry was lost but its partial rows survived.

Writes
------
experiments/results/phase7_results.csv              one row per cell x threshold policy
experiments/results/phase7_fold_details.csv         one row per cell x outer fold
experiments/results/phase7_candidate_scoreboard.csv one row per cell x fold x candidate
experiments/oof_tuned/*.csv                         tuned out-of-fold scores
experiments/results/phase7_manifest.json

Never writes
------------
experiments/oof/            the 340 Phase 5/6 artefacts (a different directory,
                            reached by a different function, asserted below)
anything under data/raw/
any test-set metric

Usage
-----
    python scripts/07_run_tuning_experiments.py                # the full grid
    python scripts/07_run_tuning_experiments.py --smoke        # one cheap cell
    python scripts/07_run_tuning_experiments.py --dataset CM1  # restrict
    python scripts/07_run_tuning_experiments.py --dry-run      # plan only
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
from sdp.experiment import (
    FEATURE_CONFIG_ALL,
    OOF_DIR,
    ExperimentRecord,
    validate_results_frame,
    tuned_oof_path,
    write_tuned_oof,
)
from sdp.logging_utils import get_logger, utc_timestamp
from sdp.metrics import METRIC_NAMES
from sdp.policy import (
    DUPLICATE_POLICIES,
    PHASE7_CANDIDATES,
    THRESHOLD_POLICIES,
    candidate_role,
)
from sdp.splits import cv_scheme_description, make_split
from sdp.tuning import (
    SEARCH_SPACES,
    config_signature,
    nested_tuned_cross_validate,
    planned_fits,
    thresholded_metrics,
)

LOGGER = get_logger("sdp.phase7.run", log_file="07_run_tuning_experiments.log")

DATASETS = ["CM1", "JM1", "KC1", "KC2", "PC1"]
RESULTS = RESULTS_DIR / "phase7_results.csv"
FOLD_DETAILS = RESULTS_DIR / "phase7_fold_details.csv"
SCOREBOARD = RESULTS_DIR / "phase7_candidate_scoreboard.csv"
PARTIAL_RESULTS = RESULTS_DIR / "phase7_results.partial.csv"
PARTIAL_FOLDS = RESULTS_DIR / "phase7_fold_details.partial.csv"
PARTIAL_SCORES = RESULTS_DIR / "phase7_candidate_scoreboard.partial.csv"
MANIFEST = RESULTS_DIR / "phase7_manifest.json"


def cell_key(dataset: str, policy: str, model: str, balancing: str) -> str:
    return f"{dataset}|{policy}|{model}|{balancing}"


def build_grid(datasets=None) -> list[tuple[str, str, str, str]]:
    """The 70 cells, in a fixed order so a resumed run repeats the same plan."""
    return [(d, p, c.model, c.balancing)
            for d in (datasets or DATASETS)
            for p in DUPLICATE_POLICIES
            for c in PHASE7_CANDIDATES]


def search_space_fingerprint() -> str:
    """Hash of the frozen search spaces, stored in the manifest.

    A grid resumed after someone edited a search space would silently mix two
    methodologies. The hash makes that a loud failure instead.
    """
    payload = {m: {"values": {k: list(v) for k, v in s.values.items()},
                   "mode": s.mode, "n_candidates": s.n_candidates}
               for m, s in sorted(SEARCH_SPACES.items())}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def load_manifest() -> dict:
    if MANIFEST.is_file():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        stored = manifest.get("search_space_sha256")
        current = search_space_fingerprint()
        if stored and stored != current:
            raise SystemExit(
                "The frozen search spaces have changed since this grid started "
                f"(manifest {stored[:12]}, current {current[:12]}). Resuming "
                "would mix two methodologies in one results table. Start a "
                "fresh run, or restore sdp.tuning.SEARCH_SPACES."
            )
        return manifest
    return {"created_utc": utc_timestamp(), "seed": RANDOM_SEED,
            "search_space_sha256": search_space_fingerprint(),
            "decision": 11, "cells": {}}


def save_manifest(manifest: dict) -> None:
    manifest["updated_utc"] = utc_timestamp()
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_cell(dataset: str, policy: str, model: str, balancing: str,
             split_cache: dict) -> tuple[list[dict], list[dict], pd.DataFrame]:
    """One cell: nested tuning, persisted tuned OOF, and every derived row."""
    if (dataset, policy) not in split_cache:
        split_cache[(dataset, policy)] = make_split(dataset, policy,
                                                    seed=RANDOM_SEED)
    split = split_cache[(dataset, policy)]
    role = candidate_role(model, balancing)
    started = time.perf_counter()

    fold_records, oof, scoreboard = nested_tuned_cross_validate(
        split, model, balancing=balancing, seed=RANDOM_SEED)

    # Tuned scores go to experiments/oof_tuned/. write_tuned_oof refuses any
    # path under the Phase 5/6 directory.
    write_tuned_oof(oof, dataset, policy, model, balancing)
    elapsed = time.perf_counter() - started

    common = {"dataset": dataset, "duplicate_policy": policy, "model": model,
              "balancing": balancing, "candidate_role": role,
              "random_seed": RANDOM_SEED}

    # --- one row per outer fold: what was selected, and what it scored ------
    fold_rows = [{
        **common,
        "outer_fold": r.outer_fold,
        "selected_config": config_signature(r.selected_config),
        "selected_candidate_index": r.selected_index,
        "n_candidates": r.n_candidates,
        "inner_ap_mean": r.inner_ap_mean,
        "inner_ap_std": r.inner_ap_std,
        "worst_candidate_inner_ap": r.worst_inner_ap_mean,
        # Inner minus outer is the winner's curse for this fold, reported
        # rather than hidden: the inner score is what the search saw, the
        # outer score is what the choice was actually worth.
        "inner_minus_outer_ap": r.inner_ap_mean - r.outer_ap,
        "outer_ap": r.outer_ap,
        "n_outer_train": r.n_outer_train,
        "n_outer_validate": r.n_outer_validate,
        "fit_seconds": r.fit_seconds,
        **{f"threshold_{p}": r.thresholds[p] for p in THRESHOLD_POLICIES},
        **{f"positive_rate_{p}": r.positive_rates[p] for p in THRESHOLD_POLICIES},
    } for r in fold_records]

    scoreboard = scoreboard.assign(**common)

    # --- one row per threshold policy, matching the Phase 5/6 table shape ---
    result_rows = []
    for threshold_policy in THRESHOLD_POLICIES:
        record = ExperimentRecord(
            dataset=dataset, duplicate_policy=policy, model=model,
            balancing=balancing, feature_config=FEATURE_CONFIG_ALL,
            threshold_policy=threshold_policy, random_seed=RANDOM_SEED,
            cv_scheme=cv_scheme_description(seed=RANDOM_SEED),
            inner_cv_scheme=cv_scheme_description(seed=RANDOM_SEED + 1),
            preprocessing="median_impute+robust_scale_where_needed",
            timestamp_utc=utc_timestamp(),
            n_rows_total=split.n_train + split.n_test,
            n_train=split.n_train, n_test=split.n_test,
            n_defective_train=int(split.y_train.sum()),
            n_defective_test=int(split.y_test.sum()),
            total_time_sec=elapsed,
        )
        record.metrics = dict(thresholded_metrics(oof, fold_records,
                                                  threshold_policy))
        thresholds = np.array([r.thresholds[threshold_policy]
                               for r in fold_records], dtype="float64")
        record.threshold_value_mean = float(np.nanmean(thresholds))
        record.threshold_value_std = float(np.nanstd(thresholds))
        record.realised_positive_rate_mean = float(np.nanmean(
            [r.positive_rates[threshold_policy] for r in fold_records]))
        # The sealed test set is not evaluated in Phase 7. These columns exist
        # for schema compatibility with Phases 4-6 and stay NaN.
        record.metrics.update({f"test_{name}": float("nan")
                               for name in METRIC_NAMES})
        row = record.to_row()
        row["candidate_role"] = role
        row["tuned"] = True
        row["n_candidates"] = fold_records[0].n_candidates
        row["search_mode"] = SEARCH_SPACES[model].mode
        row["search_space_sha256"] = search_space_fingerprint()
        row["cv_average_precision_fold_mean"] = float(np.nanmean(
            [r.outer_ap for r in fold_records]))
        row["distinct_configs_across_folds"] = len(
            {config_signature(r.selected_config) for r in fold_records})
        result_rows.append(row)

    return result_rows, fold_rows, scoreboard


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--smoke", action="store_true",
                        help="one cheap cell only; writes nothing permanent")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and the fit budget, then stop")
    args = parser.parse_args()

    ensure_directories()
    grid = build_grid(args.dataset)

    if args.smoke:
        grid = [("CM1", "primary_all_rows", "logistic_regression", "none")]

    total_fits = sum(planned_fits(model)["total_fits"]
                     for _, _, model, _ in grid)
    LOGGER.info("Phase 7 grid: %d cells, %d planned fits, seed %d",
                len(grid), total_fits, RANDOM_SEED)
    LOGGER.info("Search-space fingerprint: %s", search_space_fingerprint()[:16])

    if args.dry_run:
        for dataset, policy, model, balancing in grid:
            budget = planned_fits(model)
            LOGGER.info("  %-38s %-13s %4d fits",
                        cell_key(dataset, policy, model, balancing),
                        candidate_role(model, balancing), budget["total_fits"])
        return 0

    # The 340 untuned artefacts are the comparison baseline. Their count is
    # taken before and checked after, because a Phase 7 run that damaged them
    # would invalidate every paired contrast in the phase.
    untuned_before = sorted(p.name for p in OOF_DIR.glob("*.csv"))

    manifest = load_manifest()
    done = set(manifest["cells"])
    results, folds, scores = [], [], []
    for partial, sink in ((PARTIAL_RESULTS, results), (PARTIAL_FOLDS, folds),
                          (PARTIAL_SCORES, scores)):
        if partial.is_file() and not args.smoke:
            frame = pd.read_csv(partial)
            keep = frame[[cell_key(*row) in done for row in zip(
                frame["dataset"], frame["duplicate_policy"], frame["model"],
                frame["balancing"], strict=True)]]
            if len(keep) < len(frame):
                LOGGER.warning("Discarding %d row(s) from cells the manifest "
                               "does not mark complete.", len(frame) - len(keep))
            sink.extend(keep.to_dict("records"))

    split_cache: dict = {}
    pending = [c for c in grid if cell_key(*c) not in done]
    LOGGER.info("%d cell(s) already complete, %d to run.",
                len(grid) - len(pending), len(pending))

    for index, (dataset, policy, model, balancing) in enumerate(pending, start=1):
        key = cell_key(dataset, policy, model, balancing)
        started = time.perf_counter()
        LOGGER.info("[%d/%d] %s (%d fits)", index, len(pending), key,
                    planned_fits(model)["total_fits"])
        try:
            result_rows, fold_rows, scoreboard = run_cell(
                dataset, policy, model, balancing, split_cache)
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("  FAILED: %s: %s", type(exc).__name__, exc)
            raise

        results.extend(result_rows)
        folds.extend(fold_rows)
        scores.extend(scoreboard.to_dict("records"))
        elapsed = time.perf_counter() - started
        LOGGER.info("  mean outer AP %.4f | %d distinct config(s) across folds "
                    "| %.1fs", result_rows[0]["cv_average_precision_fold_mean"],
                    result_rows[0]["distinct_configs_across_folds"], elapsed)

        if args.smoke:
            # run_cell persists the tuned scores, so the smoke cell leaves an
            # artefact behind. Removing it keeps `experiments/oof_tuned/` a
            # record of the real grid only - a half-run smoke cell sitting
            # among 70 genuine ones is exactly the kind of stray file that
            # later gets mistaken for evidence.
            smoke_artefact = tuned_oof_path(dataset, policy, model, balancing)
            smoke_artefact.unlink(missing_ok=True)
            LOGGER.info("Smoke test complete. No results table, manifest or "
                        "out-of-fold artefact was kept (%s removed).",
                        smoke_artefact.name)
            break

        manifest["cells"][key] = {"completed_utc": utc_timestamp(),
                                  "seconds": elapsed,
                                  "rows": len(result_rows)}
        pd.DataFrame(results).to_csv(PARTIAL_RESULTS, index=False)
        pd.DataFrame(folds).to_csv(PARTIAL_FOLDS, index=False)
        pd.DataFrame(scores).to_csv(PARTIAL_SCORES, index=False)
        save_manifest(manifest)

    untuned_after = sorted(p.name for p in OOF_DIR.glob("*.csv"))
    if untuned_before != untuned_after:
        raise SystemExit(
            f"Phase 5/6 out-of-fold artefacts changed during the run "
            f"({len(untuned_before)} -> {len(untuned_after)} files). "
            "Decision 11 forbids this."
        )

    if args.smoke:
        return 0

    frame = pd.DataFrame(results)
    validate_results_frame(frame)
    if frame["test_evaluated"].any():
        raise SystemExit("a Phase 7 row claims a test-set evaluation")
    frame.to_csv(RESULTS, index=False)
    pd.DataFrame(folds).to_csv(FOLD_DETAILS, index=False)
    pd.DataFrame(scores).to_csv(SCOREBOARD, index=False)
    for partial in (PARTIAL_RESULTS, PARTIAL_FOLDS, PARTIAL_SCORES):
        partial.unlink(missing_ok=True)

    LOGGER.info("Wrote %s (%d rows), %s (%d rows), %s (%d rows).",
                RESULTS.name, len(frame), FOLD_DETAILS.name, len(folds),
                SCOREBOARD.name, len(scores))
    LOGGER.info("Phase 5/6 artefacts intact: %d files unchanged.",
                len(untuned_after))
    return 0


if __name__ == "__main__":
    sys.exit(main())
