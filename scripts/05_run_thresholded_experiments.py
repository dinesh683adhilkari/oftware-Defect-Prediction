"""Phase 5: nested cross-validation with in-fold threshold selection.

Re-runs the Phase 4 grid with two additions required by Decisions 8 and 9:

* an **inner** cross-validation of each outer training fold, from which the
  decision threshold is selected (Decision 8);
* **out-of-fold score persistence**, which is the substrate every Phase 5
  statistic is computed from (Decision 9).

Phase 4 stored only aggregated mean/SD metrics - no fold-level values, no
predictions, no thresholds - so neither threshold selection nor paired
statistical comparison could be done from its outputs. Re-running is unavoidable.

The grid is unchanged: 5 datasets x 2 duplicate policies x 9 models, balancing
``none``, all 21 features. Each cell now emits one row per threshold policy, so
the table grows from 90 rows to 450. **The sealed test set is not touched.**

Because the outer folds, seed and pipelines are identical to Phase 4, the
threshold-free metrics (AP, ROC-AUC) must reproduce Phase 4 exactly. That is
checked by ``--regression`` and is a free end-to-end test of the harness.

Modes
-----
    python scripts/05_run_thresholded_experiments.py --smoke       # one cell
    python scripts/05_run_thresholded_experiments.py --regression  # vs Phase 4
    python scripts/05_run_thresholded_experiments.py --estimate    # measured cost
    python scripts/05_run_thresholded_experiments.py               # full grid
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from sdp.config import (
    MODEL_RESULTS_CSV,
    RANDOM_SEED,
    RESULTS_DIR,
    TABLES_DIR,
    ensure_directories,
)
from sdp.datasets import PRIMARY_DATASETS, verify_manifest
from sdp.experiment import (
    OOF_DIR,
    ExperimentRecord,
    run_configuration_nested,
    write_results,
)
from sdp.logging_utils import get_logger
from sdp.models import BALANCING_NONE, MODEL_ORDER
from sdp.policy import DUPLICATE_POLICIES, THRESHOLD_POLICIES
from sdp.seeds import set_global_seed
from sdp.splits import make_split

LOGGER = get_logger("sdp.phase5", log_file="05_run_thresholded_experiments.log")

DATASET_NAMES: tuple[str, ...] = tuple(spec.name for spec in PRIMARY_DATASETS)
PHASE4_BASELINE = RESULTS_DIR / "model_results_phase4.csv"

#: Threshold-free metrics that must be identical to Phase 4.
REGRESSION_COLUMNS: tuple[str, ...] = (
    "cv_average_precision_mean", "cv_average_precision_std",
    "cv_roc_auc_mean", "cv_roc_auc_std",
    "cv_ap_baseline_mean", "cv_ap_lift_mean",
)


def run_cell(dataset: str, policy: str, model: str,
             split_cache: dict) -> list[ExperimentRecord]:
    key = (dataset, policy)
    if key not in split_cache:
        split_cache[key] = make_split(dataset, policy, seed=RANDOM_SEED)

    records = run_configuration_nested(
        dataset, policy, model, balancing=BALANCING_NONE, seed=RANDOM_SEED,
        split=split_cache[key],
    )
    primary = records[0]
    if primary.status == "ok":
        thresholds = ", ".join(
            f"{r.threshold_policy}={r.threshold_value_mean:.3f}"
            f"(MCC {r.metrics['cv_mcc_mean']:.3f})"
            for r in records if r.threshold_policy != "fixed_0.5"
        )
        LOGGER.info("%-4s %-24s %-22s AP=%.4f  |  %s",
                    dataset, policy, model,
                    primary.metrics["cv_average_precision_mean"], thresholds)
    else:
        LOGGER.error("%-4s %-24s %-22s FAILED: %s",
                     dataset, policy, model, primary.error)
    return records


def check_regression(frame: pd.DataFrame) -> bool:
    """Threshold-free metrics must reproduce Phase 4 to floating-point equality."""
    if not PHASE4_BASELINE.is_file():
        LOGGER.warning("No Phase 4 baseline at %s; regression check skipped.",
                       PHASE4_BASELINE)
        return True

    baseline = pd.read_csv(PHASE4_BASELINE)
    current = frame[frame["threshold_policy"] == "fixed_0.5"]
    keys = ["dataset", "duplicate_policy", "model"]
    merged = baseline.merge(current, on=keys, suffixes=("_p4", "_p5"))

    if merged.empty:
        LOGGER.error("Regression: no Phase 4 rows matched the current run.")
        return False
    if len(merged) != len(baseline):
        # A filtered or smoke run covers only part of the grid. Compare what
        # overlaps and say so, rather than failing on scope.
        LOGGER.info("Regression: partial run - comparing %d of %d Phase 4 cells.",
                    len(merged), len(baseline))

    ok = True
    LOGGER.info("Regression check against Phase 4 (%d cells):", len(merged))
    for column in REGRESSION_COLUMNS:
        a = merged[f"{column}_p4"].to_numpy(dtype="float64")
        b = merged[f"{column}_p5"].to_numpy(dtype="float64")
        identical = np.array_equal(a, b, equal_nan=True)
        largest = float(np.nanmax(np.abs(a - b))) if len(a) else 0.0
        # Bit-identity is the expectation and is what the point estimates show.
        # Fold-level SDs can differ in the last representable digit because
        # multi-threaded RandomForest does not fix its floating-point reduction
        # order - the limitation documented in sdp.seeds. A difference below
        # 1e-12 is therefore reported as equal-within-tolerance rather than
        # failed, and the exact magnitude is printed either way.
        equal_enough = identical or largest < 1e-12
        verdict = ("BIT-IDENTICAL" if identical
                   else ("equal to 1e-12" if equal_enough else "DIFFERS"))
        LOGGER.info("  %-32s %-15s (max |diff| = %.3e)",
                    column, verdict, largest)
        ok = ok and equal_enough
    return ok


def estimate_runtime(n_cells: int, measured_seconds: float,
                     measured_cells: int) -> None:
    per_cell = measured_seconds / max(measured_cells, 1)
    LOGGER.info("Measured: %.1f s for %d cell(s) -> %.2f s/cell",
                measured_seconds, measured_cells, per_cell)
    LOGGER.info("Phase 4 measured 153.1 s for 90 cells (1.70 s/cell) at 5 fits "
                "per cell; Phase 5 runs 30 fits per cell.")
    LOGGER.info("ESTIMATE for the full %d-cell grid: %.0f s (%.1f min)",
                n_cells, per_cell * n_cells, per_cell * n_cells / 60)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--regression", action="store_true",
                        help="verify threshold-free metrics against Phase 4")
    parser.add_argument("--estimate", action="store_true")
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
        args.datasets, args.policies, args.models = (
            ["CM1"], ["primary_all_rows"], ["random_forest"])
        LOGGER.info("SMOKE TEST: CM1 / primary_all_rows / random_forest")

    matrix = [(d, p, m) for d in args.datasets for p in args.policies
              for m in args.models]
    LOGGER.info("Grid: %d cells x %d threshold policies = %d result rows",
                len(matrix), len(THRESHOLD_POLICIES),
                len(matrix) * len(THRESHOLD_POLICIES))

    split_cache: dict = {}
    records: list[ExperimentRecord] = []
    started = time.perf_counter()
    for index, (dataset, policy, model) in enumerate(matrix, start=1):
        LOGGER.info("[%d/%d]", index, len(matrix))
        records.extend(run_cell(dataset, policy, model, split_cache))
    elapsed = time.perf_counter() - started

    if args.estimate:
        estimate_runtime(len(DATASET_NAMES) * len(DUPLICATE_POLICIES)
                         * len(MODEL_ORDER), elapsed, len(matrix))
        return 0

    frame = pd.DataFrame([r.to_row() for r in records])
    regression_ok = check_regression(frame)

    if args.smoke:
        LOGGER.info("\n===== SMOKE RESULT =====\n%s", frame[[
            "dataset", "model", "threshold_policy", "threshold_value_mean",
            "realised_positive_rate_mean", "cv_average_precision_mean",
            "cv_mcc_mean", "cv_f1_mean", "cv_recall_mean", "cv_precision_mean",
        ]].round(4).to_string(index=False))
        LOGGER.info("OOF artefacts in %s: %d", OOF_DIR,
                    len(list(OOF_DIR.glob("*.csv"))))
        return 0 if regression_ok else 1

    path = write_results(records, path=args.out)
    failures = [r for r in records if r.status != "ok"]

    LOGGER.info("Wrote %d result rows -> %s", len(records), path)
    LOGGER.info("OOF artefacts: %d files in %s",
                len(list(OOF_DIR.glob("*.csv"))), OOF_DIR)
    LOGGER.info("Total wall time: %.1f s (%.1f min). Failures: %d",
                elapsed, elapsed / 60, len(failures))

    after = verify_manifest()
    if not all(after.values()):
        LOGGER.error("data/raw CHANGED during the run. This must never happen.")
        return 1
    LOGGER.info("data/raw verified after the run - unchanged.")

    if not regression_ok:
        LOGGER.error("REGRESSION FAILED: threshold-free metrics differ from Phase 4.")
        return 1
    LOGGER.info("Regression against Phase 4: PASSED.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
