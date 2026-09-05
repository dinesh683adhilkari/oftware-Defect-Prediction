"""Phase 3 orchestrator: runs the whole EDA pipeline end to end.

Produces the top-level overview table itself, then invokes each specialised
analysis as a separate process. Sub-processes rather than imports, for two
reasons: the analysis scripts are numbered (``03_...``) and so are not importable
as modules, and running them the same way a reader would run them proves that
each is genuinely standalone.

Outputs
-------
reports/tables/dataset_overview_eda.csv   (written here)
...plus every table and figure produced by the five sub-analyses.

Usage
-----
    python scripts/03_run_eda.py
    python scripts/03_run_eda.py --only duplicate correlation
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from sdp.config import EDA_DIR, FIGURES_DIR, TABLES_DIR, ensure_directories
from sdp.datasets import ALL_DATASETS, load_dataset, verify_manifest
from sdp.eda import dataset_overview
from sdp.logging_utils import get_logger, utc_timestamp

LOGGER = get_logger("sdp.eda", log_file="03_run_eda.log")

SCRIPTS_DIR = Path(__file__).resolve().parent

STAGES: dict[str, str] = {
    "class": "03_class_analysis.py",
    "distribution": "03_distribution_analysis.py",
    "duplicate": "03_duplicate_analysis.py",
    "correlation": "03_correlation_analysis.py",
    "quality": "03_quality_analysis.py",
}


def write_overview() -> pd.DataFrame:
    """Dataset-level summary for every dataset, primary and sensitivity alike."""
    overview = pd.DataFrame([
        dataset_overview(load_dataset(spec), spec.name) | {"role": spec.role}
        for spec in ALL_DATASETS
    ])
    columns = ["dataset", "role"] + [c for c in overview.columns
                                     if c not in ("dataset", "role")]
    overview = overview[columns]
    overview.to_csv(TABLES_DIR / "dataset_overview_eda.csv", index=False)
    return overview


def run_stage(name: str, script: str) -> tuple[str, bool, float]:
    """Run one analysis script in its own process. Failures are reported, not hidden."""
    started = time.perf_counter()
    LOGGER.info("--- running %s (%s) ---", name, script)
    result = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script)],
        capture_output=True, text=True, check=False,
    )
    elapsed = time.perf_counter() - started
    if result.returncode != 0:
        LOGGER.error("%s FAILED (exit %d)", script, result.returncode)
        LOGGER.error("stdout:\n%s", result.stdout[-4000:])
        LOGGER.error("stderr:\n%s", result.stderr[-4000:])
    else:
        LOGGER.info("%s completed in %.1fs", script, elapsed)
    return name, result.returncode == 0, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", choices=sorted(STAGES),
                        help="run only the named stages")
    args = parser.parse_args()

    ensure_directories()
    LOGGER.info("Phase 3 EDA started at %s", utc_timestamp())

    # The whole phase is conditional on the raw data being the frozen data.
    verification = verify_manifest()
    bad = [name for name, ok in verification.items() if not ok]
    if not verification or bad:
        LOGGER.error("Raw data failed checksum verification: %s",
                     bad or "no manifest found")
        return 1
    LOGGER.info("Raw data verified against MANIFEST.sha256 (%d files).",
                len(verification))

    overview = write_overview()
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        LOGGER.info("\n===== DATASET OVERVIEW (EDA) =====\n%s", overview[[
            "dataset", "role", "n_rows", "n_defective", "defect_pct",
            "imbalance_ratio", "majority_baseline_accuracy", "n_missing_cells",
            "n_infinite", "n_exact_duplicate_rows", "pct_exact_duplicate_rows",
            "n_distinct_feature_vectors", "n_conflict_groups", "n_conflict_rows",
            "n_constant_features"]].round(2).to_string(index=False))

    stages = args.only or list(STAGES)
    results = [run_stage(name, STAGES[name]) for name in stages]

    failed = [name for name, ok, _ in results if not ok]
    LOGGER.info("\n===== STAGE SUMMARY =====")
    for name, ok, elapsed in results:
        LOGGER.info("  %-13s %-7s %6.1fs", name, "OK" if ok else "FAILED", elapsed)

    tables = sorted(p.name for p in TABLES_DIR.glob("*.csv"))
    figures = sorted(p.name for p in FIGURES_DIR.glob("*.png"))
    eda_files = sorted(p.name for p in EDA_DIR.glob("*"))
    LOGGER.info("Tables in reports/tables (%d): %s", len(tables), ", ".join(tables))
    LOGGER.info("Figures in reports/figures (%d): %s", len(figures), ", ".join(figures))
    LOGGER.info("Files in reports/eda (%d): %s", len(eda_files), ", ".join(eda_files))

    if failed:
        LOGGER.error("Phase 3 INCOMPLETE - failed stages: %s", ", ".join(failed))
        return 1

    LOGGER.info("Phase 3 EDA complete. No dataset was modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
