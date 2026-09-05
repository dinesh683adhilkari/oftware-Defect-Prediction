"""Central configuration: filesystem contract, random seeds, evaluation constants.

Everything that a later phase might be tempted to hard-code lives here instead,
so that the experimental protocol is stated in exactly one place and can be
audited without reading every script.

Design decision
---------------
A plain Python module is used rather than a YAML/Hydra configuration layer.
The study has a small, fixed set of global constants; an external configuration
system would add a dependency and an indirection without adding any scientific
value. Per-experiment settings (model grids, resampling strategies) are passed
explicitly as function arguments in the experiment scripts, which keeps the
provenance of every reported number visible in the call site.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Filesystem contract
# ---------------------------------------------------------------------------
# config.py lives at <root>/src/sdp/config.py -> three parents up is <root>.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"          # immutable; never written to after ingestion
INTERIM_DATA_DIR: Path = DATA_DIR / "interim"  # scratch space between stages
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
TABLES_DIR: Path = REPORTS_DIR / "tables"
LOGS_DIR: Path = REPORTS_DIR / "logs"
EDA_DIR: Path = REPORTS_DIR / "eda"      # Phase 3 narrative reports and detail tables

EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
RESULTS_DIR: Path = EXPERIMENTS_DIR / "results"
MODELS_DIR: Path = PROJECT_ROOT / "models"

#: Canonical experiment-tracking table (one row per dataset x model x strategy).
MODEL_RESULTS_CSV: Path = RESULTS_DIR / "model_results.csv"

#: Directories the pipeline is allowed to create on demand.
#: RAW_DATA_DIR is deliberately excluded from automatic creation-on-write logic
#: elsewhere: raw data is produced once, by the ingestion step, and then frozen.
WRITABLE_DIRS: tuple[Path, ...] = (
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    LOGS_DIR,
    EDA_DIR,
    RESULTS_DIR,
    MODELS_DIR,
)


def ensure_directories() -> None:
    """Create the writable output directories if they do not already exist."""
    for directory in WRITABLE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
#: Single global seed. Every estimator, split and resampler in this project
#: receives a seed derived from (or equal to) this value. Reported results are
#: conditional on it; Phase 14 documents how to re-run under other seeds.
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Experimental protocol constants
# ---------------------------------------------------------------------------
#: Fraction of each dataset held out as a final, untouched test set.
#: The split is stratified because the defect class is the minority class in
#: every dataset used here; an unstratified split can produce test folds whose
#: positive rate differs materially from the population rate.
TEST_SIZE: float = 0.20

#: Number of folds for Stratified K-Fold cross-validation on the TRAINING set.
#: 5 is chosen over 10 because the smaller datasets (e.g. CM1, KC2) contain only
#: a few dozen defective modules; 10 folds would leave some folds with a very
#: small number of positives, inflating the variance of recall-based metrics.
CV_N_SPLITS: int = 5

#: Repeats for RepeatedStratifiedKFold where variance estimates are needed.
CV_N_REPEATS: int = 3

#: Budget for RandomizedSearchCV. Kept modest deliberately: the brief is to
#: compare algorithms under a fair, bounded tuning budget, not to squeeze the
#: last decimal out of any single model.
SEARCH_N_ITER: int = 40

#: Primary model-selection metric during cross-validation.
#: NOT accuracy. Under the class imbalance present in these datasets a majority
#: classifier can exceed 90% accuracy while never identifying a single defective
#: module. See reports/research_report.md, "Evaluation Metrics".
PRIMARY_METRIC: str = "average_precision"  # = PR-AUC

#: Bootstrap resamples used for confidence intervals on test-set metrics.
BOOTSTRAP_N_RESAMPLES: int = 2000

#: Positive class = defective module.
POSITIVE_LABEL: int = 1
NEGATIVE_LABEL: int = 0
CLASS_NAMES: dict[int, str] = {0: "non-defective", 1: "defective"}

#: Canonical target column name after preprocessing. The raw datasets use
#: several different names ("defects", "problems", "Defective", "c") and label
#: encodings; the mapping applied to each dataset is recorded in Phase 2/4
#: metadata rather than silently applied here.
TARGET_COLUMN: str = "defective"
