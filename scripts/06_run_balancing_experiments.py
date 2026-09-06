"""Phase 6: class-imbalance grid with cell-level checkpointing (Decision 10).

Grid: 5 datasets x 2 duplicate policies x 9 models x 4 balancing strategies
= 360 cells (340 fitted, 20 not_applicable) x 5 threshold policies
= 1800 result rows. The sealed test set is not touched.

Execution safety
----------------
Phase 5 was destroyed twice by process exits that lost all progress. This runner
therefore checkpoints **per cell**: each completed cell's rows are appended to a
partial table and its status written to a manifest, so an interrupted run resumes
where it stopped. A completed valid cell is never recomputed and never
overwritten by a partial result. Failures are recorded explicitly rather than
skipped, so a silent gap cannot be mistaken for a clean run.

Modes
-----
    python scripts/06_run_balancing_experiments.py --preflight   # smoke + resume
    python scripts/06_run_balancing_experiments.py --status      # manifest only
    python scripts/06_run_balancing_experiments.py               # full grid
    python scripts/06_run_balancing_experiments.py --datasets KC2
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import pandas as pd

from sdp.config import RANDOM_SEED, RESULTS_DIR, ensure_directories
from sdp.datasets import PRIMARY_DATASETS, verify_manifest
from sdp.experiment import (
    FEATURE_CONFIG_ALL,
    ExperimentRecord,
    run_configuration_nested,
    write_results,
)
from sdp.logging_utils import get_logger, utc_timestamp
from sdp.models import MODEL_ORDER
from sdp.policy import (
    BALANCING_STRATEGIES,
    DUPLICATE_POLICIES,
    THRESHOLD_POLICIES,
    class_weight_applicable,
)
from sdp.seeds import set_global_seed
from sdp.splits import make_split

LOGGER = get_logger("sdp.phase6", log_file="06_run_balancing_experiments.log")

PARTIAL_RESULTS = RESULTS_DIR / "phase6_results.partial.csv"
MANIFEST = RESULTS_DIR / "phase6_manifest.json"
FINAL_RESULTS = RESULTS_DIR / "phase6_results.csv"

DATASET_NAMES: tuple[str, ...] = tuple(spec.name for spec in PRIMARY_DATASETS)

STATUS_OK = "ok"
STATUS_NOT_APPLICABLE = "not_applicable"
STATUS_FAILED = "failed"


def cell_key(dataset: str, policy: str, model: str, balancing: str) -> str:
    return f"{dataset}|{policy}|{model}|{balancing}"


def build_grid() -> list[tuple[str, str, str, str]]:
    """Every cell of the frozen Decision 10 grid, in a fixed order."""
    return [(d, p, m, b)
            for d in DATASET_NAMES
            for p in DUPLICATE_POLICIES
            for m in MODEL_ORDER
            for b in BALANCING_STRATEGIES]


def load_manifest() -> dict:
    if MANIFEST.is_file():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"created_utc": utc_timestamp(), "seed": RANDOM_SEED, "cells": {}}


def save_manifest(manifest: dict) -> None:
    manifest["updated_utc"] = utc_timestamp()
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def not_applicable_records(dataset, policy, model, balancing, split
                           ) -> list[ExperimentRecord]:
    """Rows for a cell the strategy is undefined for.

    Decision 10 requires these to be recorded explicitly. Substituting `none`
    would make the results table assert something that was never run.
    """
    from sdp.metrics import METRIC_NAMES
    from sdp.splits import cv_scheme_description

    records = []
    for threshold_policy in THRESHOLD_POLICIES:
        record = ExperimentRecord(
            dataset=dataset, duplicate_policy=policy, model=model,
            balancing=balancing, feature_config=FEATURE_CONFIG_ALL,
            threshold_policy=threshold_policy, random_seed=RANDOM_SEED,
            cv_scheme=cv_scheme_description(seed=RANDOM_SEED),
            preprocessing="not_applicable",
            timestamp_utc=utc_timestamp(),
            status=STATUS_NOT_APPLICABLE,
            error=f"{balancing} is undefined for {model}",
            **split.summary_fields(),
        )
        record.metrics = {f"cv_{n}_{s}": float("nan")
                          for n in METRIC_NAMES for s in ("mean", "std")}
        record.metrics["cv_n_folds"] = float("nan")
        record.metrics.update({f"test_{n}": float("nan") for n in METRIC_NAMES})
        records.append(record)
    return records


def run_cell(dataset, policy, model, balancing, split_cache):
    key = (dataset, policy)
    if key not in split_cache:
        split_cache[key] = make_split(dataset, policy, seed=RANDOM_SEED)
    split = split_cache[key]

    if balancing == "class_weight" and not class_weight_applicable(model):
        return not_applicable_records(dataset, policy, model, balancing, split), \
            STATUS_NOT_APPLICABLE

    records = run_configuration_nested(
        dataset, policy, model, balancing=balancing,
        feature_config=FEATURE_CONFIG_ALL, seed=RANDOM_SEED, split=split)
    status = STATUS_OK if records[0].status == "ok" else STATUS_FAILED
    return records, status


def validate_cell_rows(rows: list[dict]) -> bool:
    """A cell is only marked complete if its artefacts pass validation."""
    if len(rows) != len(THRESHOLD_POLICIES):
        return False
    if any(r.get("test_evaluated") for r in rows):
        return False
    statuses = {r.get("status") for r in rows}
    if statuses == {STATUS_NOT_APPLICABLE}:
        return True
    return all(pd.notna(r.get("cv_average_precision_mean")) for r in rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=list(DATASET_NAMES))
    parser.add_argument("--models", nargs="*", default=list(MODEL_ORDER))
    args = parser.parse_args()

    ensure_directories()
    set_global_seed(RANDOM_SEED)
    manifest = load_manifest()

    if args.status:
        cells = manifest["cells"]
        counts: dict[str, int] = {}
        for value in cells.values():
            counts[value["status"]] = counts.get(value["status"], 0) + 1
        LOGGER.info("Manifest: %d of %d cells recorded. %s",
                    len(cells), len(build_grid()), counts)
        return 0

    verification = verify_manifest()
    if not verification or not all(verification.values()):
        LOGGER.error("Raw data failed checksum verification; refusing to run.")
        return 1
    LOGGER.info("data/raw verified (%d files).", len(verification))

    if args.preflight:
        args.datasets = ["KC2"]
        args.models = ["logistic_regression"]
        LOGGER.info("PREFLIGHT: KC2 / both policies / logistic_regression / "
                    "all four balancing strategies")

    grid = [c for c in build_grid()
            if c[0] in args.datasets and c[2] in args.models]
    done = {k for k, v in manifest["cells"].items()
            if v["status"] in (STATUS_OK, STATUS_NOT_APPLICABLE)}

    rows: list[dict] = []
    if PARTIAL_RESULTS.is_file():
        stored = pd.read_csv(PARTIAL_RESULTS).to_dict("records")
        # The manifest is the authority on what is complete. Rows belonging to a
        # cell the manifest does not mark complete are dropped before the run, so
        # that recomputing such a cell replaces its rows rather than appending a
        # duplicate set. Without this, a lost manifest entry silently doubles a
        # cell's rows in the results table.
        rows = [r for r in stored
                if cell_key(r["dataset"], r["duplicate_policy"], r["model"],
                            r["balancing"]) in done]
        if len(rows) != len(stored):
            LOGGER.info("Discarded %d row(s) from cells the manifest does not "
                        "mark complete; they will be recomputed.",
                        len(stored) - len(rows))
        LOGGER.info("Resuming: %d rows already on disk.", len(rows))
    pending = [c for c in grid if cell_key(*c) not in done]
    LOGGER.info("Grid: %d cells in scope, %d already complete, %d pending.",
                len(grid), len(grid) - len(pending), len(pending))

    split_cache: dict = {}
    started = time.perf_counter()
    for index, (dataset, policy, model, balancing) in enumerate(pending, start=1):
        key = cell_key(dataset, policy, model, balancing)
        cell_started = time.perf_counter()
        try:
            records, status = run_cell(dataset, policy, model, balancing,
                                       split_cache)
            cell_rows = [r.to_row() for r in records]
        except Exception as exc:  # noqa: BLE001 - failures are recorded, not hidden
            LOGGER.error("[%d/%d] %s FAILED: %s", index, len(pending), key, exc)
            manifest["cells"][key] = {
                "status": STATUS_FAILED, "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - cell_started,
                "recorded_utc": utc_timestamp()}
            save_manifest(manifest)
            continue

        if not validate_cell_rows(cell_rows):
            LOGGER.error("[%d/%d] %s produced invalid artefacts; not marked "
                         "complete.", index, len(pending), key)
            manifest["cells"][key] = {
                "status": STATUS_FAILED, "error": "artefact validation failed",
                "seconds": time.perf_counter() - cell_started,
                "recorded_utc": utc_timestamp()}
            save_manifest(manifest)
            continue

        rows.extend(cell_rows)
        pd.DataFrame(rows).to_csv(PARTIAL_RESULTS, index=False)
        manifest["cells"][key] = {
            "status": status, "rows": len(cell_rows),
            "seconds": time.perf_counter() - cell_started,
            "recorded_utc": utc_timestamp()}
        save_manifest(manifest)

        primary = records[0]
        LOGGER.info("[%d/%d] %-4s %-24s %-22s %-18s %s AP=%s (%.1fs)",
                    index, len(pending), dataset, policy, model, balancing,
                    status,
                    f"{primary.metrics.get('cv_average_precision_mean', float('nan')):.4f}",
                    time.perf_counter() - cell_started)

    elapsed = time.perf_counter() - started
    LOGGER.info("Completed %d pending cells in %.1f s.", len(pending), elapsed)

    complete = {k for k, v in manifest["cells"].items()
                if v["status"] in (STATUS_OK, STATUS_NOT_APPLICABLE)}
    if len(complete) == len(build_grid()):
        frame = pd.DataFrame(rows)
        write_results([], path=FINAL_RESULTS) if frame.empty else \
            frame.to_csv(FINAL_RESULTS, index=False, lineterminator="\n")
        LOGGER.info("Grid COMPLETE: wrote %d rows -> %s", len(frame), FINAL_RESULTS)
    else:
        LOGGER.info("Grid incomplete (%d/%d cells); partial retained at %s",
                    len(complete), len(build_grid()), PARTIAL_RESULTS)

    after = verify_manifest()
    if not all(after.values()):
        LOGGER.error("data/raw CHANGED during the run. This must never happen.")
        return 1
    LOGGER.info("data/raw verified after the run - unchanged.")
    failures = [k for k, v in manifest["cells"].items()
                if v["status"] == STATUS_FAILED]
    if failures:
        LOGGER.error("%d cell(s) failed: %s", len(failures), failures[:5])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
