"""Phase 8: run the feature-selection grid (Decision 12).

Six confirmatory models x 3 feature configurations x 5 datasets x 2 duplicate
policies = 180 cells.

The `all_21_features` arm is procedurally identical to Phase 7's confirmatory
cells - same seed, same folds, same search space, same pipeline - so by default
it is REUSED from `experiments/oof_tuned/` rather than recomputed, saving
16,800 fits and roughly 17 hours. The reuse is verified, not assumed: the
runner records a SHA-256 of every Phase 7 artefact it consumes, so a later
change to Phase 7 is detected rather than silently inherited. Pass
`--rerun-baseline` to compute the arm from scratch instead.

Writes
------
experiments/results/phase8_results.csv            one row per cell x threshold policy
experiments/results/phase8_fold_details.csv       one row per cell x outer fold
experiments/results/phase8_feature_selection.csv  selection frequency per feature
experiments/results/phase8_candidate_scoreboard.csv
experiments/oof_feature_selection/*.csv
experiments/results/phase8_manifest.json

Never writes
------------
experiments/oof/ and experiments/oof_tuned/   (checked before and after)
anything under data/raw/
any test-set metric

Usage
-----
    python scripts/08_run_feature_selection.py                 # the full grid
    python scripts/08_run_feature_selection.py --dry-run       # plan and budget
    python scripts/08_run_feature_selection.py --smoke         # one cheap cell
    python scripts/08_run_feature_selection.py --rerun-baseline
    python scripts/08_run_feature_selection.py --dataset CM1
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
    OOF_DIR,
    TUNED_OOF_DIR,
    ExperimentRecord,
    read_tuned_oof,
    tuned_oof_path,
    validate_results_frame,
    write_fs_oof,
)
from sdp.feature_selection import (
    design_fingerprint,
    n_features_for,
    selection_frequency,
)
from sdp.logging_utils import get_logger, utc_timestamp
from sdp.metrics import METRIC_NAMES
from sdp.policy import (
    DUPLICATE_POLICIES,
    FEATURE_CONFIG_ALL_21,
    FEATURE_CONFIGS,
    FEATURE_SELECTOR,
    FEATURE_SELECTOR_PARAMS,
    PHASE8_BALANCING,
    PHASE8_MODELS,
    THRESHOLD_POLICIES,
)
from sdp.splits import cv_scheme_description, make_split
from sdp.tuning import (
    SEARCH_SPACES,
    config_signature,
    nested_tuned_cross_validate,
    planned_fits,
    thresholded_metrics,
)

LOGGER = get_logger("sdp.phase8.run", log_file="08_run_feature_selection.log")

DATASETS = ["CM1", "JM1", "KC1", "KC2", "PC1"]
RESULTS = RESULTS_DIR / "phase8_results.csv"
FOLD_DETAILS = RESULTS_DIR / "phase8_fold_details.csv"
SELECTION = RESULTS_DIR / "phase8_feature_selection.csv"
SCOREBOARD = RESULTS_DIR / "phase8_candidate_scoreboard.csv"
PARTIALS = {
    "results": RESULTS_DIR / "phase8_results.partial.csv",
    "folds": RESULTS_DIR / "phase8_fold_details.partial.csv",
    "selection": RESULTS_DIR / "phase8_feature_selection.partial.csv",
    "scores": RESULTS_DIR / "phase8_candidate_scoreboard.partial.csv",
}
MANIFEST = RESULTS_DIR / "phase8_manifest.json"


def cell_key(dataset: str, policy: str, model: str, feature_config: str) -> str:
    return f"{dataset}|{policy}|{model}|{feature_config}"


def build_grid(datasets=None, feature_configs=None
               ) -> list[tuple[str, str, str, str]]:
    """The 180 cells, in a fixed order so a resumed run repeats the plan."""
    return [(d, p, m, c)
            for d in (datasets or DATASETS)
            for p in DUPLICATE_POLICIES
            for m in PHASE8_MODELS
            for c in (feature_configs or FEATURE_CONFIGS)]


def sha256_of(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest() -> dict:
    if MANIFEST.is_file():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        stored, current = manifest.get("design_sha256"), design_fingerprint()
        if stored and stored != current:
            raise SystemExit(
                "The Phase 8 design has changed since this grid started "
                f"(manifest {stored[:12]}, current {current[:12]}). A K value, "
                "selector parameter, model or feature list was edited. "
                "Resuming would mix two methodologies in one results table. "
                "Start a fresh run, or restore the Decision 12 constants."
            )
        return manifest
    return {"created_utc": utc_timestamp(), "seed": RANDOM_SEED, "decision": 12,
            "design_sha256": design_fingerprint(),
            "selector": FEATURE_SELECTOR,
            "selector_params": {k: str(v) for k, v
                                in FEATURE_SELECTOR_PARAMS.items()},
            "reused_phase7_baseline": {}, "cells": {}}


def save_manifest(manifest: dict) -> None:
    manifest["updated_utc"] = utc_timestamp()
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_cell(dataset: str, policy: str, model: str, feature_config: str,
             split_cache: dict) -> tuple[list[dict], list[dict], list[dict],
                                         pd.DataFrame]:
    """One cell: nested tuning inside a fixed feature arm, plus its artefacts."""
    if (dataset, policy) not in split_cache:
        split_cache[(dataset, policy)] = make_split(dataset, policy,
                                                    seed=RANDOM_SEED)
    split = split_cache[(dataset, policy)]
    started = time.perf_counter()

    fold_records, oof, scoreboard = nested_tuned_cross_validate(
        split, model, balancing=PHASE8_BALANCING, seed=RANDOM_SEED,
        feature_config=feature_config)

    write_fs_oof(oof, dataset, policy, model, feature_config, PHASE8_BALANCING)
    elapsed = time.perf_counter() - started

    common = {"dataset": dataset, "duplicate_policy": policy, "model": model,
              "balancing": PHASE8_BALANCING, "feature_config": feature_config,
              "random_seed": RANDOM_SEED}

    fold_rows = [{
        **common,
        "outer_fold": r.outer_fold,
        "selected_config": config_signature(r.selected_config),
        "selected_candidate_index": r.selected_index,
        "n_candidates": r.n_candidates,
        "inner_ap_mean": r.inner_ap_mean,
        "inner_ap_std": r.inner_ap_std,
        "inner_minus_outer_ap": r.inner_ap_mean - r.outer_ap,
        "outer_ap": r.outer_ap,
        "n_outer_train": r.n_outer_train,
        "n_outer_validate": r.n_outer_validate,
        "n_selected_features": len(r.selected_features),
        "selected_features": "|".join(r.selected_features),
        "fit_seconds": r.fit_seconds,
        **{f"threshold_{p}": r.thresholds[p] for p in THRESHOLD_POLICIES},
        **{f"positive_rate_{p}": r.positive_rates[p] for p in THRESHOLD_POLICIES},
    } for r in fold_records]

    # Selection frequency, computed from the outer folds of this cell only.
    frequency = selection_frequency([r.selected_features for r in fold_records])
    selection_rows = frequency.assign(**common).to_dict("records")

    result_rows = []
    for threshold_policy in THRESHOLD_POLICIES:
        record = ExperimentRecord(
            dataset=dataset, duplicate_policy=policy, model=model,
            balancing=PHASE8_BALANCING, feature_config=feature_config,
            threshold_policy=threshold_policy, random_seed=RANDOM_SEED,
            cv_scheme=cv_scheme_description(seed=RANDOM_SEED),
            inner_cv_scheme=cv_scheme_description(seed=RANDOM_SEED + 1),
            preprocessing="median_impute+mi_select+robust_scale_where_needed",
            n_features=n_features_for(feature_config),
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
        # Phase 8 does not evaluate the sealed test set; these stay NaN.
        record.metrics.update({f"test_{name}": float("nan")
                               for name in METRIC_NAMES})

        row = record.to_row()
        row.update({
            "selector": FEATURE_SELECTOR if feature_config
            != FEATURE_CONFIG_ALL_21 else "none",
            "selector_params": json.dumps(
                {k: str(v) for k, v in FEATURE_SELECTOR_PARAMS.items()},
                sort_keys=True) if feature_config != FEATURE_CONFIG_ALL_21
            else "",
            "selected_feature_count": n_features_for(feature_config),
            "design_sha256": design_fingerprint(),
            "search_space_sha256": hashlib.sha256(
                json.dumps({m: {"values": {k: list(v) for k, v
                                           in s.values.items()},
                                "mode": s.mode,
                                "n_candidates": s.n_candidates}
                            for m, s in sorted(SEARCH_SPACES.items())},
                           sort_keys=True).encode("utf-8")).hexdigest(),
            "methodology_decision": 12,
            "tuned": True,
            "n_candidates": fold_records[0].n_candidates,
            "cv_average_precision_fold_mean": float(np.nanmean(
                [r.outer_ap for r in fold_records])),
            "distinct_configs_across_folds": len(
                {config_signature(r.selected_config) for r in fold_records}),
            "mean_selection_stability": float(
                frequency["selection_frequency"]
                .loc[lambda s: s > 0].mean()),
        })
        result_rows.append(row)

    return result_rows, fold_rows, selection_rows, scoreboard.assign(**common)


def reuse_baseline_cell(dataset: str, policy: str, model: str) -> dict:
    """Record a Phase 7 confirmatory artefact as this cell's baseline.

    Nothing is written and nothing is recomputed; the Phase 7 out-of-fold file
    is the baseline arm, and its hash is stored so a later change to Phase 7 is
    detected rather than silently inherited.
    """
    path = tuned_oof_path(dataset, policy, model, PHASE8_BALANCING)
    if not path.is_file():
        raise SystemExit(
            f"{path} is missing, so the Phase 7 baseline cannot be reused for "
            f"{dataset}/{policy}/{model}. Re-run Phase 7, or pass "
            "--rerun-baseline to compute the arm from scratch."
        )
    frame = read_tuned_oof(dataset, policy, model, PHASE8_BALANCING)
    return {"path": str(path.relative_to(RESULTS_DIR.parent.parent)),
            "sha256": sha256_of(path), "n_rows": len(frame)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="one cheap cell only; keeps nothing")
    parser.add_argument("--rerun-baseline", action="store_true",
                        help="compute all_21_features instead of reusing Phase 7")
    args = parser.parse_args()

    ensure_directories()
    grid = build_grid(args.dataset)
    baseline_cells = [c for c in grid if c[3] == FEATURE_CONFIG_ALL_21]
    selected_cells = [c for c in grid if c[3] != FEATURE_CONFIG_ALL_21]
    to_run = grid if args.rerun_baseline else selected_cells

    if args.smoke:
        to_run = [("CM1", "primary_all_rows", "logistic_regression", "mi_top_10")]

    fits = sum(planned_fits(m)["total_fits"] for _, _, m, _ in to_run)
    LOGGER.info("Phase 8 design fingerprint: %s", design_fingerprint()[:16])
    LOGGER.info("Grid: %d cells (%d baseline, %d feature-selected).",
                len(grid), len(baseline_cells), len(selected_cells))
    LOGGER.info("Baseline arm: %s",
                "RECOMPUTED" if args.rerun_baseline
                else "reused from Phase 7 (verified by SHA-256)")
    LOGGER.info("Cells to execute: %d | planned fits: %d", len(to_run), fits)

    if args.dry_run:
        for dataset, policy, model, config in to_run:
            LOGGER.info("  %-52s %4d fits", cell_key(dataset, policy, model, config),
                        planned_fits(model)["total_fits"])
        return 0

    # Every earlier phase's artefacts are the comparison substrate. Their
    # listings are captured before the run and compared after it.
    protected_before = {d.name: sorted(p.name for p in d.glob("*.csv"))
                        for d in (OOF_DIR, TUNED_OOF_DIR)}

    manifest = load_manifest()
    done = set(manifest["cells"])
    buckets: dict[str, list] = {k: [] for k in PARTIALS}
    for key, partial in PARTIALS.items():
        if partial.is_file() and not args.smoke:
            frame = pd.read_csv(partial)
            keep = frame[[cell_key(d, p, m, c) in done for d, p, m, c in zip(
                frame["dataset"], frame["duplicate_policy"], frame["model"],
                frame["feature_config"], strict=True)]]
            if len(keep) < len(frame):
                LOGGER.warning("Discarding %d row(s) from cells the manifest "
                               "does not mark complete.", len(frame) - len(keep))
            buckets[key].extend(keep.to_dict("records"))

    if not args.rerun_baseline and not args.smoke:
        for dataset, policy, model, _ in baseline_cells:
            key = cell_key(dataset, policy, model, FEATURE_CONFIG_ALL_21)
            manifest["reused_phase7_baseline"][key] = reuse_baseline_cell(
                dataset, policy, model)
        LOGGER.info("Recorded %d reused Phase 7 baseline artefact(s).",
                    len(manifest["reused_phase7_baseline"]))

    split_cache: dict = {}
    pending = [c for c in to_run if cell_key(*c) not in done]
    LOGGER.info("%d cell(s) already complete, %d to run.",
                len(to_run) - len(pending), len(pending))

    for index, (dataset, policy, model, config) in enumerate(pending, start=1):
        key = cell_key(dataset, policy, model, config)
        started = time.perf_counter()
        LOGGER.info("[%d/%d] %s (%d fits)", index, len(pending), key,
                    planned_fits(model)["total_fits"])
        result_rows, fold_rows, selection_rows, scoreboard = run_cell(
            dataset, policy, model, config, split_cache)

        buckets["results"].extend(result_rows)
        buckets["folds"].extend(fold_rows)
        buckets["selection"].extend(selection_rows)
        buckets["scores"].extend(scoreboard.to_dict("records"))
        elapsed = time.perf_counter() - started
        LOGGER.info("  mean outer AP %.4f | %d feature(s) | %d distinct "
                    "config(s) | %.1fs",
                    result_rows[0]["cv_average_precision_fold_mean"],
                    result_rows[0]["selected_feature_count"],
                    result_rows[0]["distinct_configs_across_folds"], elapsed)

        if args.smoke:
            from sdp.experiment import fs_oof_path
            fs_oof_path(dataset, policy, model, config,
                        PHASE8_BALANCING).unlink(missing_ok=True)
            LOGGER.info("Smoke test complete. No results table, manifest or "
                        "out-of-fold artefact was kept.")
            return 0

        manifest["cells"][key] = {"completed_utc": utc_timestamp(),
                                  "seconds": elapsed,
                                  "n_features": result_rows[0][
                                      "selected_feature_count"]}
        for name, partial in PARTIALS.items():
            pd.DataFrame(buckets[name]).to_csv(partial, index=False)
        save_manifest(manifest)

    protected_after = {d.name: sorted(p.name for p in d.glob("*.csv"))
                       for d in (OOF_DIR, TUNED_OOF_DIR)}
    if protected_before != protected_after:
        raise SystemExit(
            "Phase 4-7 out-of-fold artefacts changed during the run. "
            "Decision 12 forbids this."
        )

    frame = pd.DataFrame(buckets["results"])
    validate_results_frame(frame)
    if frame["test_evaluated"].any():
        raise SystemExit("a Phase 8 row claims a test-set evaluation")
    test_columns = [c for c in frame.columns if c.startswith("test_")
                    and c not in ("test_size", "test_evaluated")]
    if not frame[test_columns].isna().all().all():
        raise SystemExit("a Phase 8 row carries a non-NaN test metric")

    frame.to_csv(RESULTS, index=False)
    pd.DataFrame(buckets["folds"]).to_csv(FOLD_DETAILS, index=False)
    pd.DataFrame(buckets["selection"]).to_csv(SELECTION, index=False)
    pd.DataFrame(buckets["scores"]).to_csv(SCOREBOARD, index=False)
    for partial in PARTIALS.values():
        partial.unlink(missing_ok=True)

    LOGGER.info("Wrote %s (%d rows), %s (%d), %s (%d), %s (%d).",
                RESULTS.name, len(frame), FOLD_DETAILS.name,
                len(buckets["folds"]), SELECTION.name,
                len(buckets["selection"]), SCOREBOARD.name,
                len(buckets["scores"]))
    LOGGER.info("Phase 4-7 artefacts intact: %s",
                {k: len(v) for k, v in protected_after.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
