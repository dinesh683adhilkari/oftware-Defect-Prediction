"""Experiment runner, result-record schema, and out-of-fold persistence.

One row of ``experiments/results/model_results.csv`` is one
(dataset x duplicate_policy x model x balancing x feature_config x
threshold_policy) evaluation, carrying enough provenance to reconstruct exactly
how it was produced.

``duplicate_policy`` cannot be omitted
--------------------------------------
It is a required constructor argument of :class:`ExperimentRecord` with no
default, so a record without it raises ``TypeError`` before any I/O; it is
validated against the frozen closed set; and :func:`write_results` re-checks the
schema before writing.

``threshold_policy`` carries a default, and that is deliberate
--------------------------------------------------------------
Its default is ``fixed_0.5`` - which is not "missing" but a precise description
of what Phase 4 did, before Decision 8 existed. It is validated against the
frozen set on construction and required to be non-null at write time, so it
cannot be absent from a stored result.

The test set stays sealed
-------------------------
No model has been selected: tuning is Phase 7 and selection Phase 11. Phases 4
and 5 compute cross-validation metrics only, and the ``test_*`` columns are
``NaN`` with ``test_evaluated=False``. :func:`evaluate_on_test` exists but is
called by nothing in either phase.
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
    EXPERIMENTS_DIR,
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
    class_weight_fit_params,
    preprocessing_description,
    score_scale,
)
from sdp.policy import (
    BALANCING_STRATEGIES,
    METHODOLOGY_FROZEN_ON,
    THRESHOLD_FIXED,
    THRESHOLD_POLICIES,
    validate_balancing,
    validate_policy,
    validate_threshold_policy,
)
from sdp.splits import DatasetSplit, cv_scheme_description, make_cv, make_split
from sdp.thresholds import apply_threshold, realised_positive_rate, select_threshold

#: Feature configuration for Phases 4-5. Feature selection is Phase 8.
FEATURE_CONFIG_ALL: str = "all_21_features"

#: Where out-of-fold predictions are persisted. These are the substrate for every
#: Phase 5 statistic and are reusable by Phases 6-11 without refitting.
OOF_DIR: Path = EXPERIMENTS_DIR / "oof"

#: Phase 7 writes here, and Phases 4-6 never do. A SEPARATE DIRECTORY rather
#: than another filename component is deliberate: Phase 6 lost two Phase 5
#: artefacts to a filename collision, and a suffix convention only protects
#: what someone remembered to suffix. A tuned run cannot reach the untuned
#: artefacts at all, because the function that addresses them is not the
#: function it calls. Decision 11 forbids overwriting either set.
TUNED_OOF_DIR: Path = EXPERIMENTS_DIR / "oof_tuned"

#: Phase 8 (Decision 12) writes here, and no earlier phase does. The three
#: directories are disjoint and each is reached by its own function, so a
#: feature-selection run cannot address a Phase 5/6 or Phase 7 artefact even by
#: accident.
FS_OOF_DIR: Path = EXPERIMENTS_DIR / "oof_feature_selection"

#: Phase 9 (Decision 13) writes here. Four directories, four accessor
#: functions, no overlap: a cross-project run cannot address a Phase 5/6,
#: Phase 7 or Phase 8 artefact even by accident.
CROSS_PROJECT_OOF_DIR: Path = EXPERIMENTS_DIR / "oof_cross_project"

#: Phase 10 (Decision 14) writes raw SHAP artefacts here. A fifth directory,
#: disjoint from the four out-of-fold directories above. Phase 10 stores
#: attributions, never predictions and never a fitted model.
EXPLAINABILITY_DIR: Path = EXPERIMENTS_DIR / "explainability"


@dataclass
class ExperimentRecord:
    """One row of the results table."""

    dataset: str
    duplicate_policy: str
    model: str
    balancing: str
    feature_config: str

    # --- Decision 8 -------------------------------------------------------
    threshold_policy: str = THRESHOLD_FIXED
    #: Scale the threshold values below live on: "probability" or
    #: "decision_function". Threshold numbers are ONLY comparable within a scale.
    threshold_scale: str = ""
    #: Mean and SD of the selected threshold ACROSS OUTER FOLDS, for this one
    #: model. Never aggregate these across models - see sdp.models.score_scale.
    threshold_value_mean: float = float("nan")
    threshold_value_std: float = float("nan")
    realised_positive_rate_mean: float = float("nan")
    inner_cv_scheme: str = ""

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

    # --- train/test contamination -----------------------------------------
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

    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_policy(self.duplicate_policy)
        validate_threshold_policy(self.threshold_policy)
        if self.status != "not_applicable":
            validate_balancing(self.balancing)
        if not self.threshold_scale and self.model in MODEL_REGISTRY:
            self.threshold_scale = score_scale(self.model)
        if self.model not in MODEL_REGISTRY:
            raise KeyError(
                f"Unknown model {self.model!r}; registered: {sorted(MODEL_REGISTRY)}"
            )
        if not self.dataset:
            raise ValueError("dataset must be recorded on every result row")

    def to_row(self) -> dict[str, object]:
        row = {f.name: getattr(self, f.name) for f in fields(self)
               if f.name != "metrics"}
        row.update(self.metrics)
        return row


# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS: tuple[str, ...] = (
    "dataset", "duplicate_policy", "model", "balancing", "feature_config",
    "threshold_policy", "threshold_scale", "random_seed", "cv_scheme",
    "preprocessing", "primary_metric", "n_train", "n_test",
    "n_defective_train", "n_defective_test",
)


def assert_single_threshold_scale(frame: pd.DataFrame) -> str:
    """Refuse to summarise threshold values across incompatible score scales.

    Call this before any aggregation of ``threshold_value_*``. Probability
    thresholds and SVM decision margins are different quantities; averaging them
    yields a number that corresponds to no operating point on either scale, and
    it produced impossible negative "average thresholds" in an early Phase 5
    table. Aggregate threshold-dependent PERFORMANCE (MCC, F1, precision,
    recall, positive rate) across models instead - those are comparable.
    """
    scales = sorted(set(frame["threshold_scale"].dropna()))
    if len(scales) > 1:
        raise ValueError(
            "refusing to aggregate threshold values across mixed score scales "
            f"{scales}. Threshold numbers are only comparable within one scale; "
            "aggregate threshold-dependent performance metrics instead."
        )
    return scales[0] if scales else ""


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
    unknown_threshold = sorted(set(frame["threshold_policy"]) - set(THRESHOLD_POLICIES))
    if unknown_threshold:
        raise ValueError(
            f"results table contains unknown threshold_policy values: "
            f"{unknown_threshold}"
        )

    from sdp.models import SCORE_SCALES

    unknown_balancing = sorted(
        set(frame["balancing"]) - set(BALANCING_STRATEGIES))
    if unknown_balancing:
        raise ValueError(
            f"results table contains unknown balancing values: {unknown_balancing}"
        )

    unknown_scale = sorted(set(frame["threshold_scale"]) - set(SCORE_SCALES))
    if unknown_scale:
        raise ValueError(
            f"results table contains unknown threshold_scale values: {unknown_scale}"
        )


def write_results(records: list[ExperimentRecord],
                  path: Path = MODEL_RESULTS_CSV) -> Path:
    """Write the results table, validating the schema first."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([r.to_row() for r in records])
    validate_results_frame(frame)

    leading = [f.name for f in fields(ExperimentRecord) if f.name != "metrics"]
    metric_columns = [c for c in frame.columns if c not in leading]
    frame = frame[leading + sorted(metric_columns)]
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


# ---------------------------------------------------------------------------
# Out-of-fold predictions
# ---------------------------------------------------------------------------
def oof_path(dataset: str, duplicate_policy: str, model: str,
             balancing: str = BALANCING_NONE) -> Path:
    """One file per (dataset, duplicate policy, model, balancing strategy).

    The unbalanced strategy keeps the original three-part filename, so the 90
    Phase 5 artefacts remain valid and readable without migration. Every other
    strategy adds its name.

    The balancing component is not decoration: without it a Phase 6 run
    overwrites the Phase 5 artefact for the same cell, and each balancing
    strategy overwrites the previous one. That would corrupt Phase 5's evidence
    AND make Phase 6's paired comparisons impossible, since those need the
    out-of-fold scores of both strategies side by side. Caught in preflight.
    """
    stem = f"{dataset}__{duplicate_policy}__{model}"
    if balancing != BALANCING_NONE:
        stem = f"{stem}__{balancing}"
    return OOF_DIR / f"{stem}.csv"


def write_oof(frame: pd.DataFrame, dataset: str, duplicate_policy: str,
              model: str, balancing: str = BALANCING_NONE) -> Path:
    """Persist out-of-fold scores. These come from the TRAINING portion only."""
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    path = oof_path(dataset, duplicate_policy, model, balancing)
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def read_oof(dataset: str, duplicate_policy: str, model: str,
             balancing: str = BALANCING_NONE) -> pd.DataFrame:
    path = oof_path(dataset, duplicate_policy, model, balancing)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/05_run_thresholded_experiments.py"
        )
    return pd.read_csv(path)


def tuned_oof_path(dataset: str, duplicate_policy: str, model: str,
                   balancing: str = BALANCING_NONE) -> Path:
    """Where Phase 7 persists one tuned cell's out-of-fold scores.

    Same filename convention as `oof_path`, different directory. The paired
    comparison that Phase 7 reports needs the tuned and untuned scores for the
    same cell side by side, so the untuned artefact must still be there
    afterwards - which is only guaranteed if nothing in Phase 7 can write to it.
    """
    stem = f"{dataset}__{duplicate_policy}__{model}"
    if balancing != BALANCING_NONE:
        stem = f"{stem}__{balancing}"
    return TUNED_OOF_DIR / f"{stem}.csv"


def write_tuned_oof(frame: pd.DataFrame, dataset: str, duplicate_policy: str,
                    model: str, balancing: str = BALANCING_NONE) -> Path:
    """Persist tuned out-of-fold scores, refusing to touch the untuned set."""
    path = tuned_oof_path(dataset, duplicate_policy, model, balancing)
    if OOF_DIR.resolve() in path.resolve().parents:
        raise RuntimeError(
            "refusing to write a tuned artefact into the Phase 5/6 directory"
        )
    TUNED_OOF_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def read_tuned_oof(dataset: str, duplicate_policy: str, model: str,
                   balancing: str = BALANCING_NONE) -> pd.DataFrame:
    path = tuned_oof_path(dataset, duplicate_policy, model, balancing)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/07_run_tuning_experiments.py"
        )
    return pd.read_csv(path)


def fs_oof_path(dataset: str, duplicate_policy: str, model: str,
                feature_config: str, balancing: str = BALANCING_NONE) -> Path:
    """Where Phase 8 persists one feature-selected cell's out-of-fold scores.

    A third directory, for the same reason Phase 7 got a second one: a suffix
    convention protects only what someone remembered to suffix, and this
    project has already lost artefacts to a filename collision. The feature
    configuration is part of the stem as well, because the three Phase 8 arms
    differ in nothing else.
    """
    stem = f"{dataset}__{duplicate_policy}__{model}"
    if balancing != BALANCING_NONE:
        stem = f"{stem}__{balancing}"
    return FS_OOF_DIR / f"{stem}__{feature_config}.csv"


def write_fs_oof(frame: pd.DataFrame, dataset: str, duplicate_policy: str,
                 model: str, feature_config: str,
                 balancing: str = BALANCING_NONE) -> Path:
    """Persist Phase 8 scores, refusing to touch any earlier phase's set."""
    path = fs_oof_path(dataset, duplicate_policy, model, feature_config,
                       balancing)
    resolved = path.resolve()
    for protected in (OOF_DIR, TUNED_OOF_DIR):
        if protected.resolve() in resolved.parents:
            raise RuntimeError(
                f"refusing to write a Phase 8 artefact into {protected.name}/"
            )
    FS_OOF_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def read_fs_oof(dataset: str, duplicate_policy: str, model: str,
                feature_config: str,
                balancing: str = BALANCING_NONE) -> pd.DataFrame:
    path = fs_oof_path(dataset, duplicate_policy, model, feature_config,
                       balancing)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/08_run_feature_selection.py"
        )
    return pd.read_csv(path)


def cross_project_oof_path(source: str, target: str, duplicate_policy: str,
                           model: str, balancing: str = BALANCING_NONE) -> Path:
    """Where Phase 9 persists one transfer cell's target-side scores.

    A fourth directory, for the reason the second and third exist: a suffix
    convention protects only what someone remembered to suffix. The stem names
    both projects because a transfer is identified by the ordered pair, and
    `A__to__B` reads unambiguously in a directory listing where `B__to__A` also
    appears.
    """
    stem = f"{source}__to__{target}__{duplicate_policy}__{model}"
    if balancing != BALANCING_NONE:
        stem = f"{stem}__{balancing}"
    return CROSS_PROJECT_OOF_DIR / f"{stem}.csv"


def write_cross_project_oof(frame: pd.DataFrame, source: str, target: str,
                            duplicate_policy: str, model: str,
                            balancing: str = BALANCING_NONE) -> Path:
    """Persist Phase 9 transfer scores, refusing to touch any earlier phase."""
    path = cross_project_oof_path(source, target, duplicate_policy, model,
                                  balancing)
    resolved = path.resolve()
    for protected in (OOF_DIR, TUNED_OOF_DIR, FS_OOF_DIR):
        if protected.resolve() in resolved.parents:
            raise RuntimeError(
                f"refusing to write a Phase 9 artefact into {protected.name}/"
            )
    CROSS_PROJECT_OOF_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def read_cross_project_oof(source: str, target: str, duplicate_policy: str,
                           model: str,
                           balancing: str = BALANCING_NONE) -> pd.DataFrame:
    path = cross_project_oof_path(source, target, duplicate_policy, model,
                                  balancing)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/09_run_cross_project.py"
        )
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Phase 4: flat cross-validation at a fixed threshold
# ---------------------------------------------------------------------------
def cross_validate_model(
    split: DatasetSplit,
    model: str,
    *,
    balancing: str = BALANCING_NONE,
    seed: int = RANDOM_SEED,
    n_splits: int = CV_N_SPLITS,
) -> tuple[dict[str, float], float, float]:
    """Stratified K-fold CV on the TRAINING portion only, threshold fixed at 0.5."""
    cv = make_cv(seed=seed, n_splits=n_splits)
    X, y = split.X_train, split.y_train

    fold_metrics: list[dict[str, float]] = []
    fit_seconds = score_seconds = 0.0

    for train_index, validation_index in cv.split(X, y):
        X_fit, y_fit = X.iloc[train_index], y.iloc[train_index]
        X_validate, y_validate = X.iloc[validation_index], y.iloc[validation_index]

        pipeline = build_pipeline(model, balancing=balancing, seed=seed,
                                  y_train=y_fit)
        started = time.perf_counter()
        pipeline.fit(X_fit, y_fit,
                     **class_weight_fit_params(model, balancing, y_fit))
        fit_seconds += time.perf_counter() - started

        started = time.perf_counter()
        y_pred = pipeline.predict(X_validate)
        y_score = positive_scores(pipeline, X_validate)
        score_seconds += time.perf_counter() - started

        fold_metrics.append(compute_metrics(y_validate, y_pred, y_score))

    return aggregate_fold_metrics(fold_metrics), fit_seconds, score_seconds


# ---------------------------------------------------------------------------
# Phase 5: nested cross-validation with in-fold threshold selection
# ---------------------------------------------------------------------------
def nested_cross_validate(
    split: DatasetSplit,
    model: str,
    *,
    balancing: str = BALANCING_NONE,
    seed: int = RANDOM_SEED,
    n_splits: int = CV_N_SPLITS,
    threshold_policies: tuple[str, ...] = THRESHOLD_POLICIES,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame, dict[str, list[float]],
           dict[str, list[float]], float, float]:
    """Outer CV for evaluation, inner CV for threshold selection.

    For each **outer** fold:

    1. Run an inner ``StratifiedKFold`` over the outer *training* rows, collecting
       inner out-of-fold scores. This costs ``n_splits`` extra fits per outer
       fold and is what makes the threshold selection unbiased.
    2. Choose a threshold per policy from those inner scores alone.
    3. Fit the pipeline on the whole outer training fold - identical to what
       Phase 4 did - and score the outer validation fold.
    4. Apply each threshold to the outer validation scores.

    The outer validation fold contributes nothing to the threshold, and the
    sealed test set is never referenced.

    Because step 3 reproduces the Phase 4 fit exactly (same folds, same seed,
    same pipeline), the threshold-free metrics computed here must equal Phase 4's
    to floating-point equality. That is asserted as a regression test.

    Returns
    -------
    (metrics_by_policy, oof_frame, thresholds_by_policy, positive_rates_by_policy,
     fit_seconds, score_seconds)
    """
    outer_cv = make_cv(seed=seed, n_splits=n_splits)
    X, y = split.X_train, split.y_train

    fold_metrics: dict[str, list[dict[str, float]]] = {p: [] for p in threshold_policies}
    thresholds: dict[str, list[float]] = {p: [] for p in threshold_policies}
    positive_rates: dict[str, list[float]] = {p: [] for p in threshold_policies}
    oof_rows: list[pd.DataFrame] = []
    fit_seconds = score_seconds = 0.0

    for fold_number, (train_index, validation_index) in enumerate(
            outer_cv.split(X, y)):
        X_outer, y_outer = X.iloc[train_index], y.iloc[train_index]
        X_validate = X.iloc[validation_index]
        y_validate = y.iloc[validation_index]

        # --- 1. inner CV over the outer TRAINING rows only -----------------
        inner_cv = make_cv(seed=seed + 1, n_splits=n_splits)
        inner_scores = np.full(len(X_outer), np.nan)
        for inner_train, inner_validate in inner_cv.split(X_outer, y_outer):
            # The balancing strategy is configured from THIS fold's training
            # labels only: scale_pos_weight, SMOTE's k and the balanced sample
            # weights are all derived from y_fit, never from the validation rows.
            y_fit = y_outer.iloc[inner_train]
            inner_pipeline = build_pipeline(model, balancing=balancing, seed=seed,
                                            y_train=y_fit)
            started = time.perf_counter()
            inner_pipeline.fit(X_outer.iloc[inner_train], y_fit,
                               **class_weight_fit_params(model, balancing, y_fit))
            fit_seconds += time.perf_counter() - started
            scores = positive_scores(inner_pipeline, X_outer.iloc[inner_validate])
            if scores is not None:
                inner_scores[inner_validate] = scores

        # --- 2. thresholds, from inner scores alone ------------------------
        scale = score_scale(model)
        fold_thresholds = {
            policy: select_threshold(y_outer.to_numpy(), inner_scores, policy,
                                     scale=scale)
            for policy in threshold_policies
        }

        # --- 3. the Phase 4 fit, unchanged ---------------------------------
        pipeline = build_pipeline(model, balancing=balancing, seed=seed,
                                  y_train=y_outer)
        started = time.perf_counter()
        pipeline.fit(X_outer, y_outer,
                     **class_weight_fit_params(model, balancing, y_outer))
        fit_seconds += time.perf_counter() - started

        started = time.perf_counter()
        outer_scores = positive_scores(pipeline, X_validate)
        score_seconds += time.perf_counter() - started

        oof_rows.append(pd.DataFrame({
            "row_index": validation_index,
            "outer_fold": fold_number,
            "y_true": y_validate.to_numpy(),
            "score": outer_scores if outer_scores is not None
            else np.full(len(validation_index), np.nan),
        }))

        # --- 4. apply each threshold to the outer validation fold ----------
        for policy in threshold_policies:
            threshold = fold_thresholds[policy]
            y_pred = (apply_threshold(outer_scores, threshold)
                      if outer_scores is not None else pipeline.predict(X_validate))
            fold_metrics[policy].append(
                compute_metrics(y_validate, y_pred, outer_scores))
            thresholds[policy].append(threshold)
            positive_rates[policy].append(
                realised_positive_rate(outer_scores, threshold)
                if outer_scores is not None else float("nan"))

    metrics_by_policy = {
        policy: aggregate_fold_metrics(folds)
        for policy, folds in fold_metrics.items()
    }
    oof_frame = pd.concat(oof_rows, ignore_index=True).sort_values("row_index")
    return (metrics_by_policy, oof_frame.reset_index(drop=True), thresholds,
            positive_rates, fit_seconds, score_seconds)


def evaluate_on_test(
    split: DatasetSplit,
    model: str,
    *,
    balancing: str = BALANCING_NONE,
    seed: int = RANDOM_SEED,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Fit on the full training portion and score the sealed test set ONCE.

    Deliberately not called by Phase 4 or Phase 5. The protocol permits this only
    for a model already selected on cross-validation evidence, with a threshold
    already frozen - which cannot happen before Phase 11.
    """
    pipeline = build_pipeline(model, balancing=balancing, seed=seed)
    pipeline.fit(split.X_train, split.y_train)
    y_score = positive_scores(pipeline, split.X_test)
    y_pred = (apply_threshold(y_score, threshold) if y_score is not None
              else pipeline.predict(split.X_test))
    return {f"test_{k}": v
            for k, v in compute_metrics(split.y_test, y_pred, y_score).items()}


# ---------------------------------------------------------------------------
# Driving one cell of the grid
# ---------------------------------------------------------------------------
def _blank_record(dataset, duplicate_policy, model, balancing, feature_config,
                  threshold_policy, seed, split, timestamp) -> ExperimentRecord:
    return ExperimentRecord(
        dataset=dataset,
        duplicate_policy=duplicate_policy,
        model=model,
        balancing=balancing,
        feature_config=feature_config,
        threshold_policy=threshold_policy,
        random_seed=seed,
        cv_scheme=cv_scheme_description(seed=seed),
        preprocessing=preprocessing_description(model, balancing),
        timestamp_utc=timestamp,
        **split.summary_fields(),
    )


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
    """Phase 4 behaviour: flat CV at the fixed 0.5 threshold."""
    from sdp.logging_utils import utc_timestamp

    started = time.perf_counter()
    if split is None:
        split = make_split(dataset, duplicate_policy, seed=seed)

    record = _blank_record(dataset, duplicate_policy, model, balancing,
                           feature_config, THRESHOLD_FIXED, seed, split,
                           utc_timestamp())
    record.threshold_value_mean = 0.5
    record.threshold_value_std = 0.0

    try:
        metrics, fit_seconds, score_seconds = cross_validate_model(
            split, model, balancing=balancing, seed=seed)
        record.metrics = metrics
        record.fit_time_sec = fit_seconds
        record.score_time_sec = score_seconds
    except Exception as exc:  # noqa: BLE001 - a failed cell is recorded, not hidden
        record.status = "failed"
        record.error = f"{type(exc).__name__}: {exc}"
        record.metrics = {f"cv_{name}_{stat}": float("nan")
                          for name in METRIC_NAMES for stat in ("mean", "std")}
        record.metrics["cv_n_folds"] = float("nan")

    record.metrics.update({f"test_{name}": float("nan") for name in METRIC_NAMES})
    record.total_time_sec = time.perf_counter() - started
    return record


def run_configuration_nested(
    dataset: str,
    duplicate_policy: str,
    model: str,
    *,
    balancing: str = BALANCING_NONE,
    feature_config: str = FEATURE_CONFIG_ALL,
    seed: int = RANDOM_SEED,
    split: DatasetSplit | None = None,
    threshold_policies: tuple[str, ...] = THRESHOLD_POLICIES,
    persist_oof: bool = True,
) -> list[ExperimentRecord]:
    """Phase 5: one record per threshold policy, plus persisted OOF scores.

    All records for a cell share identical threshold-free metrics (AP, ROC-AUC),
    because those depend only on the outer fit, which is common to them.
    """
    from sdp.logging_utils import utc_timestamp

    started = time.perf_counter()
    if split is None:
        split = make_split(dataset, duplicate_policy, seed=seed)
    timestamp = utc_timestamp()

    try:
        (metrics_by_policy, oof_frame, thresholds, positive_rates,
         fit_seconds, score_seconds) = nested_cross_validate(
            split, model, balancing=balancing, seed=seed,
            threshold_policies=threshold_policies)
        failure = None
    except Exception as exc:  # noqa: BLE001
        metrics_by_policy = thresholds = positive_rates = {}
        oof_frame = pd.DataFrame(columns=["row_index", "outer_fold", "y_true",
                                          "score"])
        fit_seconds = score_seconds = float("nan")
        failure = f"{type(exc).__name__}: {exc}"

    if persist_oof and failure is None:
        write_oof(oof_frame, dataset, duplicate_policy, model, balancing)

    elapsed = time.perf_counter() - started
    records: list[ExperimentRecord] = []
    for policy in threshold_policies:
        record = _blank_record(dataset, duplicate_policy, model, balancing,
                               feature_config, policy, seed, split, timestamp)
        record.inner_cv_scheme = cv_scheme_description(seed=seed + 1)
        record.fit_time_sec = fit_seconds
        record.score_time_sec = score_seconds
        record.total_time_sec = elapsed

        if failure is not None:
            record.status = "failed"
            record.error = failure
            record.metrics = {f"cv_{name}_{stat}": float("nan")
                              for name in METRIC_NAMES for stat in ("mean", "std")}
            record.metrics["cv_n_folds"] = float("nan")
        else:
            record.metrics = dict(metrics_by_policy[policy])
            values = np.array(thresholds[policy], dtype="float64")
            record.threshold_value_mean = float(np.nanmean(values))
            record.threshold_value_std = float(np.nanstd(values))
            record.realised_positive_rate_mean = float(
                np.nanmean(positive_rates[policy]))

        record.metrics.update({f"test_{name}": float("nan") for name in METRIC_NAMES})
        records.append(record)

    return records


def primary_score(record: ExperimentRecord) -> float:
    """The value every selection decision in this study is made on."""
    return record.metrics.get(f"cv_{PRIMARY_METRIC}_mean", float("nan"))
