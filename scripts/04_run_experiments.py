"""Phase 4: run the cross-validation experiment grid.

Grid
----
5 datasets x 2 duplicate policies x 9 models x balancing="none" x all 21 features
= 90 configurations, each a 5-fold stratified cross-validation on the TRAINING
portion only.

The sealed test set is not touched. No model has been selected yet - tuning is
Phase 7 and selection is Phase 11 - and the protocol permits exactly one test
evaluation, for the selected model. Every row therefore carries cross-validation
metrics and NaN ``test_*`` columns with ``test_evaluated=False``.

Balancing is fixed at ``"none"``: the frozen phase plan introduces imbalance-aware
methods in Phase 6, and the original brief requires an unbalanced baseline first.

Modes
-----
    python scripts/04_run_experiments.py --smoke      # one cell, end to end
    python scripts/04_run_experiments.py --estimate   # time the grid before running it
    python scripts/04_run_experiments.py              # the full grid
    python scripts/04_run_experiments.py --datasets CM1 KC2 --models random_forest
"""

from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from sdp.config import MODEL_RESULTS_CSV, RANDOM_SEED, TABLES_DIR, ensure_directories
from sdp.datasets import PRIMARY_DATASETS, verify_manifest
from sdp.experiment import (
    FEATURE_CONFIG_ALL,
    ExperimentRecord,
    run_configuration,
    write_results,
)
from sdp.logging_utils import get_logger
from sdp.models import BALANCING_NONE, MODEL_ORDER
from sdp.policy import DUPLICATE_POLICIES
from sdp.seeds import set_global_seed
from sdp.splits import make_split

LOGGER = get_logger("sdp.experiments", log_file="04_run_experiments.log")

DATASET_NAMES: tuple[str, ...] = tuple(spec.name for spec in PRIMARY_DATASETS)

#: Cost exponents used only for the runtime ESTIMATE, never for any result.
#: SVM training is between quadratic and cubic in sample count, and k-NN
#: prediction is quadratic against the fold; the rest are near-linearithmic.
COST_EXPONENT: dict[str, float] = {
    "svm": 2.0,
    "knn": 1.8,
    "gradient_boosting": 1.2,
}
DEFAULT_COST_EXPONENT = 1.1


def build_matrix(datasets, policies, models) -> list[tuple[str, str, str]]:
    """The experiment matrix, in a fixed order so runs are comparable."""
    return [(dataset, policy, model)
            for dataset in datasets
            for policy in policies
            for model in models]


def run_cell(dataset: str, policy: str, model: str, split_cache: dict) -> ExperimentRecord:
    """Run one configuration, reusing the split across models for that cell."""
    key = (dataset, policy)
    if key not in split_cache:
        split_cache[key] = make_split(dataset, policy, seed=RANDOM_SEED)
    split = split_cache[key]

    record = run_configuration(
        dataset, policy, model,
        balancing=BALANCING_NONE,
        feature_config=FEATURE_CONFIG_ALL,
        seed=RANDOM_SEED,
        split=split,
    )
    primary = record.metrics.get("cv_average_precision_mean", float("nan"))
    baseline = record.metrics.get("cv_ap_baseline_mean", float("nan"))
    if record.status == "ok":
        LOGGER.info(
            "%-4s %-24s %-22s AP=%.4f (base %.4f, lift %.2fx)  F1=%.4f  "
            "recall=%.4f  MCC=%.4f  %.1fs",
            dataset, policy, model, primary, baseline,
            record.metrics.get("cv_ap_lift_mean", float("nan")),
            record.metrics.get("cv_f1_mean", float("nan")),
            record.metrics.get("cv_recall_mean", float("nan")),
            record.metrics.get("cv_mcc_mean", float("nan")),
            record.total_time_sec,
        )
    else:
        LOGGER.error("%-4s %-24s %-22s FAILED: %s",
                     dataset, policy, model, record.error)
    return record


def report_contamination(split_cache: dict) -> pd.DataFrame:
    """Per split: how much of the test set has a feature-identical training twin.

    Required by the protocol because Decisions 1 and 2 deliberately retain exact
    duplicates and conflicting labels. The numbers are descriptive - they are
    reported beside results, never used to alter a split.
    """
    rows = []
    for (dataset, policy), split in sorted(split_cache.items()):
        rows.append({"dataset": dataset, "duplicate_policy": policy,
                     **split.summary_fields()})
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES_DIR / "split_contamination.csv", index=False)
    return frame


def estimate_runtime(datasets, policies, models) -> None:
    """Time every model on the smallest dataset, then extrapolate to the grid.

    The extrapolation is a rough planning aid, not a measurement. Its assumptions
    (the cost exponents above) are stated so the estimate can be judged.
    """
    reference = "CM1"
    LOGGER.info("Timing every model on %s (primary track) as a reference ...", reference)
    split_cache: dict = {}
    reference_split = make_split(reference, DUPLICATE_POLICIES[0], seed=RANDOM_SEED)
    split_cache[(reference, DUPLICATE_POLICIES[0])] = reference_split
    n_reference = reference_split.n_train

    per_model: dict[str, float] = {}
    for model in models:
        started = time.perf_counter()
        run_cell(reference, DUPLICATE_POLICIES[0], model, split_cache)
        per_model[model] = time.perf_counter() - started

    # Training-portion sizes for every cell of the grid.
    sizes: dict[tuple[str, str], int] = {}
    for dataset in datasets:
        for policy in policies:
            split = split_cache.get((dataset, policy)) or make_split(
                dataset, policy, seed=RANDOM_SEED)
            split_cache[(dataset, policy)] = split
            sizes[(dataset, policy)] = split.n_train

    total = 0.0
    rows = []
    for (dataset, policy), n_train in sorted(sizes.items()):
        for model in models:
            exponent = COST_EXPONENT.get(model, DEFAULT_COST_EXPONENT)
            estimate = per_model[model] * (n_train / n_reference) ** exponent
            total += estimate
            rows.append({"dataset": dataset, "duplicate_policy": policy,
                         "model": model, "n_train": n_train,
                         "estimated_seconds": estimate})

    frame = pd.DataFrame(rows)
    LOGGER.info("\n===== REFERENCE TIMINGS on %s (n_train=%d) =====\n%s",
                reference, n_reference,
                pd.Series(per_model).round(2).to_string())
    LOGGER.info("\n===== ESTIMATED SECONDS BY MODEL (whole grid) =====\n%s",
                frame.groupby("model")["estimated_seconds"].sum()
                .sort_values(ascending=False).round(1).to_string())
    LOGGER.info("\n===== ESTIMATED SECONDS BY DATASET =====\n%s",
                frame.groupby("dataset")["estimated_seconds"].sum()
                .sort_values(ascending=False).round(1).to_string())
    LOGGER.info("ESTIMATED TOTAL: %.1f s (%.1f min) for %d configurations",
                total, total / 60, len(frame))
    LOGGER.info("Assumptions: cost ~ n_train^p with p=%s, default p=%.1f. "
                "A planning aid only.", COST_EXPONENT, DEFAULT_COST_EXPONENT)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="run a single configuration end to end")
    parser.add_argument("--estimate", action="store_true",
                        help="time the grid without running it in full")
    parser.add_argument("--datasets", nargs="*", default=list(DATASET_NAMES),
                        choices=list(DATASET_NAMES))
    parser.add_argument("--policies", nargs="*", default=list(DUPLICATE_POLICIES),
                        choices=list(DUPLICATE_POLICIES))
    parser.add_argument("--models", nargs="*", default=list(MODEL_ORDER),
                        choices=list(MODEL_ORDER))
    parser.add_argument("--out", default=str(MODEL_RESULTS_CSV))
    args = parser.parse_args()

    ensure_directories()
    set_global_seed(RANDOM_SEED)

    verification = verify_manifest()
    if not verification or not all(verification.values()):
        LOGGER.error("Raw data failed checksum verification; refusing to run.")
        return 1
    LOGGER.info("data/raw verified (%d files).", len(verification))

    if args.smoke:
        args.datasets, args.policies, args.models = ["CM1"], ["primary_all_rows"], \
            ["random_forest"]
        LOGGER.info("SMOKE TEST: CM1 / primary_all_rows / random_forest")

    if args.estimate:
        estimate_runtime(args.datasets, args.policies, args.models)
        return 0

    matrix = build_matrix(args.datasets, args.policies, args.models)
    LOGGER.info("Experiment matrix: %d configurations "
                "(%d datasets x %d policies x %d models, balancing=%s)",
                len(matrix), len(args.datasets), len(args.policies),
                len(args.models), BALANCING_NONE)

    split_cache: dict = {}
    records: list[ExperimentRecord] = []
    started = time.perf_counter()

    for index, (dataset, policy, model) in enumerate(matrix, start=1):
        LOGGER.info("[%d/%d]", index, len(matrix))
        records.append(run_cell(dataset, policy, model, split_cache))

    elapsed = time.perf_counter() - started

    path = write_results(records, path=args.out)
    contamination = report_contamination(split_cache)

    failures = [r for r in records if r.status != "ok"]
    LOGGER.info("\n===== TRAIN/TEST CONTAMINATION BY SPLIT =====\n%s",
                contamination[[
                    "dataset", "duplicate_policy", "n_train", "n_test",
                    "n_test_with_train_twin", "pct_test_with_train_twin",
                    "pct_test_twin_same_label", "pct_test_twin_conflicting_label",
                ]].round(2).to_string(index=False))

    LOGGER.info("Wrote %d result rows -> %s", len(records), path)
    LOGGER.info("Wrote split contamination -> %s",
                TABLES_DIR / "split_contamination.csv")
    LOGGER.info("Total wall time: %.1f s (%.1f min). Failures: %d",
                elapsed, elapsed / 60, len(failures))

    after = verify_manifest()
    if not all(after.values()):
        LOGGER.error("data/raw CHANGED during the run. This must never happen.")
        return 1
    LOGGER.info("data/raw verified after the run - unchanged.")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
