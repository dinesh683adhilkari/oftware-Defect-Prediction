"""Experiment runner and the result-record schema.

One row of ``experiments/results/model_results.csv`` is one
(dataset x duplicate_policy x model x balancing x feature_config) evaluation. The
row carries enough provenance to reconstruct exactly how it was produced.

``duplicate_policy`` cannot be omitted
--------------------------------------
It is a required constructor argument of :class:`ExperimentRecord` with no
default, so a record without it raises ``TypeError`` before any I/O happens; it
is validated against the frozen closed set, so a typo raises ``PolicyError``; and
:func:`append_result` re-checks the schema before writing. A result row whose
policy is unknown is worse than no row at all - the whole point of the dual track
is that every number is attributable to one population.

The test set stays sealed in Phase 4
------------------------------------
No model has been *selected* yet: tuning is Phase 7 and selection is Phase 11.
The protocol evaluates the sealed test set once, for the selected model, so Phase
4 computes cross-validation metrics only. The ``test_*`` columns exist in the
schema and are ``NaN`` with ``test_evaluated=False``. :func:`evaluate_on_test` is
implemented but must be called deliberately; nothing in the Phase 4 grid calls
it.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd

import sdp
from sdp.config import (
    CV_N_SPLITS,
    MODEL_RESULTS_CSV,
    PRIMARY_METRIC,
    RANDOM_SEED,
    RESULTS_DIR,
)
from sdp.datasets import CANONICAL_FEATURES
from sdp.metrics import (
    METRIC_NAMES,
    PRIMARY_METRIC_NAME,
    aggregate_fold_metrics,
    compute_metrics,
    positive_scores,
)
from sdp.models import (
    BALANCING_NONE,
    MODEL_REGISTRY,
    build_pipeline,
    preprocessing_description,
)
from sdp.policy import (
    METHODOLOGY_FROZEN_ON,
    validate_policy,
)
from sdp.splits import DatasetSplit, cv_scheme_description, make_cv, make_split

#: Feature configuration for Phase 4. Feature selection is Phase 8; recording the
#: value now means those rows are distinguishable from these without a schema
#: change.
FEATURE_CONFIG_ALL: str = "all_21_features"


@dataclass
class ExperimentRecord:
    """One row of the results table.

    The first five fields are positional and have no defaults, so an incomplete
    record cannot be constructed at all.
    """

    dataset: str
    duplicate_policy: str
    model: str
    balancing: str
    feature_config: str

    # --- provenance -------------------------------------------------------
    random_seed: int = RANDOM_SEED
    cv_scheme: str = ""
    preprocessing: str = ""
    n_features: int = len(CANONICAL_FEATURES)
    primary_metric: str = PRIMARY_METRIC_NAME
    timestamp_utc: str = ""
    sdp_version: str = sdp.__version__
    methodology_frozen_on: str = METHODOLOGY_FROZEN_ON

    # --- sample counts ----------------------------------------------------
    n_rows_total: int = 0
    n_train: int = 0
    n_test: int = 0
    n_defective_total: int = 0
    n_defective_train: int = 0
    n_defective_test: int = 0
    defect_rate_train: float = float("nan")
    defect_rate_test: float = float("nan")
    test_size: float = float("nan")

    # --- train/test contamination (Decisions 1 and 2 made this measurable) --
    n_test_with_train_twin: int = 0
    n_test_twin_same_label: int = 0
    n_test_twin_conflicting_label: int = 0
    pct_test_with_train_twin: float = float("nan")
    pct_test_twin_same_label: float = float("nan")
    pct_test_twin_conflicting_label: float = float("nan")

    # --- timing -----------------------------------------------------------
    fit_time_sec: float = float("nan")
    score_time_sec: float = float("nan")
    total_time_sec: float = float("nan")

    # --- outcome ----------------------------------------------------------
    status: str = "ok"
    error: str = ""
    test_evaluated: bool = False

    #: cv_<metric>_mean / cv_<metric>_std, and test_<metric> when unsealed.
    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_policy(self.duplicate_policy)
        if self.model not in MODEL_REGISTRY:
            raise KeyError(
                f"Unknown model {self.model!r}; registered: {sorted(MODEL_REGISTRY)}"
            )
        if not self.dataset:
            raise ValueError("dataset must be recorded on every result row")

    def to_row(self) -> dict[str, object]:
        """Flatten to a single CSV row."""
        row = {f.name: getattr(self, f.name) for f in fields(self)
               if f.name != "metrics"}
        row.update(self.metrics)
        return row


# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------
#: Columns that must be present and non-null on every row.
REQUIRED_COLUMNS: tuple[str, ...] = (
    "dataset", "duplicate_policy", "model", "balancing", "feature_config",
    "random_seed", "cv_scheme", "preprocessing", "primary_metric",
    "n_train", "n_test", "n_defective_train", "n_defective_test",
)


def validate_results_frame(frame: pd.DataFrame) -> None:
    """Reject a results table that is missing mandatory provenance."""
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"results table is missing required columns: {missing}")

    null_columns = [c for c in REQUIRED_COLUMNS if frame[c].isna().any()]
    if null_columns:
        raise ValueError(
            f"results table has null values in required columns: {null_columns}"
        )

    from sdp.policy import DUPLICATE_POLICIES

    unknown = sorted(set(frame["duplicate_policy"]) - set(DUPLICATE_POLICIES))
    if unknown:
        raise ValueError(
            f"results table contains unknown duplicate_policy values: {unknown}"
        )


def write_results(records: list[ExperimentRecord], path: Path = MODEL_RESULTS_CSV) -> Path:
    """Write the results table, validating the schema first."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([r.to_row() for r in records])
    validate_results_frame(frame)

    # Stable column order: identity, then provenance, then metrics.
    leading = [f.name for f in fields(ExperimentRecord) if f.name != "metrics"]
    metric_columns = [c for c in frame.columns if c not in leading]
    frame = frame[leading + sorted(metric_columns)]

    frame.to_csv(path, index=False, lineterminator="\n")
    return path


# ---------------------------------------------------------------------------
# Running one configuration
# ---------------------------------------------------------------------------
def cross_validate_model(
    split: DatasetSplit,
    model: str,
    *,
    balancing: str = BALANCING_NONE,
    seed: int = RANDOM_SEED,
    n_splits: int = CV_N_SPLITS,
) -> tuple[dict[str, float], float, float]:
    """Run stratified K-fold CV on the TRAINING portion only.

    Folds are evaluated manually rather than through ``cross_validate`` because
    the metric set needs both hard predictions and continuous scores from the
    same fitted estimator, and because a per-fold failure should be visible
    rather than swallowed.

    The pipeline is rebuilt for every fold, so no state survives from one fold to
    the next. Only ``X_train``/``y_train`` are ever touched here; the test set is
    not referenced.
    """
    cv = make_cv(seed=seed, n_splits=n_splits)
    X = split.X_train
    y = split.y_train

    fold_metrics: list[dict[str, float]] = []
    fit_seconds = 0.0
    score_seconds = 0.0

    for train_index, validation_index in cv.split(X, y):
        X_fit, y_fit = X.iloc[train_index], y.iloc[train_index]
        X_validate, y_validate = X.iloc[validation_index], y.iloc[validation_index]

        pipeline = build_pipeline(model, balancing=balancing, seed=seed)

        started = time.perf_counter()
        pipeline.fit(X_fit, y_fit)
        fit_seconds += time.perf_counter() - started

        started = time.perf_counter()
        y_pred = pipeline.predict(X_validate)
        y_score = positive_scores(pipeline, X_validate)
        score_seconds += time.perf_counter() - started

        fold_metrics.append(compute_metrics(y_validate, y_pred, y_score))

    return aggregate_fold_metrics(fold_metrics), fit_seconds, score_seconds


def evaluate_on_test(
    split: DatasetSplit,
    model: str,
    *,
    balancing: str = BALANCING_NONE,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Fit on the full training portion and score the sealed test set ONCE.

    Deliberately not called by the Phase 4 grid. The protocol permits this only
    for a model already selected on cross-validation evidence, which cannot
    happen before Phase 11. It exists now so the selection phase does not have to
    invent a new code path under time pressure.
    """
    pipeline = build_pipeline(model, balancing=balancing, seed=seed)
    pipeline.fit(split.X_train, split.y_train)
    y_pred = pipeline.predict(split.X_test)
    y_score = positive_scores(pipeline, split.X_test)
    return {f"test_{k}": v
            for k, v in compute_metrics(split.y_test, y_pred, y_score).items()}


def run_configuration(
    dataset: str,
    duplicate_policy: str,
    model: str,
    *,
    balancing: str = BALANCING_NONE,
    feature_config: str = FEATURE_CONFIG_ALL,
    seed: int = RANDOM_SEED,
    split: DatasetSplit | None = None,
) -> ExperimentRecord:
    """Evaluate one cell of the experiment grid. Never touches the test set."""
    from sdp.logging_utils import utc_timestamp

    started = time.perf_counter()
    if split is None:
        split = make_split(dataset, duplicate_policy, seed=seed)

    record = ExperimentRecord(
        dataset=dataset,
        duplicate_policy=duplicate_policy,
        model=model,
        balancing=balancing,
        feature_config=feature_config,
        random_seed=seed,
        cv_scheme=cv_scheme_description(seed=seed),
        preprocessing=preprocessing_description(model, balancing),
        timestamp_utc=utc_timestamp(),
        **split.summary_fields(),
    )

    try:
        metrics, fit_seconds, score_seconds = cross_validate_model(
            split, model, balancing=balancing, seed=seed
        )
        record.metrics = metrics
        record.fit_time_sec = fit_seconds
        record.score_time_sec = score_seconds
    except Exception as exc:  # noqa: BLE001 - a failed cell is recorded, not hidden
        record.status = "failed"
        record.error = f"{type(exc).__name__}: {exc}"
        record.metrics = {f"cv_{name}_{stat}": float("nan")
                          for name in METRIC_NAMES for stat in ("mean", "std")}
        record.metrics["cv_n_folds"] = float("nan")

    # Placeholder test columns: the schema is stable whether or not the test set
    # has been unsealed, so Phase 11 adds numbers rather than columns.
    record.metrics.update({f"test_{name}": float("nan") for name in METRIC_NAMES})
    record.total_time_sec = time.perf_counter() - started
    return record


def primary_score(record: ExperimentRecord) -> float:
    """The value every selection decision in this study is made on."""
    return record.metrics.get(f"cv_{PRIMARY_METRIC}_mean", float("nan"))
