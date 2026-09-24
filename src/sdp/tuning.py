"""Phase 7: nested hyperparameter tuning (Decision 11).

The structure, and why it is this structure
-------------------------------------------
For each of the five **outer** folds:

1. Split the outer *training* rows into five **inner** folds.
2. Fit every pre-declared candidate configuration on each inner training split
   and score the held-out inner split. This yields, per candidate, a full set of
   inner out-of-fold scores over the outer training rows.
3. Select the configuration with the highest **mean inner-fold average
   precision**. Ties are broken by candidate order, which is deterministic.
4. Select the five frozen thresholds from the *winning* configuration's inner
   out-of-fold scores - the same procedure Phase 5 applied to the default
   configuration.
5. Refit the winner on the whole outer training fold and score the outer
   validation fold **once**.

The outer validation fold is touched exactly once, in step 5. It contributes
nothing to the choice of configuration and nothing to the choice of threshold.
That is what makes the outer average precision an estimate of the **tuning
procedure**, which is the number a practitioner would actually obtain - rather
than an estimate of a configuration that was chosen by looking at the same rows.

Why hyperparameters are per fold and not global
-----------------------------------------------
Each outer fold selects its own configuration and they are never collapsed into
one. Collapsing them would mean choosing a single configuration using all the
data, then reporting outer-fold scores as if they had validated that choice -
which they did not. Decision 11 forbids it. The variation between folds is not
noise to be averaged away; it is the measured stability of the tuning procedure,
and `scripts/07_statistical_analysis.py` reports it as such.

Why the search objective is average precision
----------------------------------------------
Average precision is threshold-free. Optimising a thresholded metric would make
the configuration depend on the cutoff, which Decision 8 deliberately separates
from model choice, and would make "tune the model" and "tune the threshold" the
same operation. Thresholds are selected *after* the configuration, never jointly.

Search spaces
-------------
Bounded and pre-declared in :data:`SEARCH_SPACES`. Small spaces are enumerated
exhaustively (`grid`); larger ones are sampled without replacement from the full
product using a seeded generator (`random`), so the candidate list is a pure
function of (model, seed) and is identical on every machine and every re-run.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sdp.config import CV_N_SPLITS, RANDOM_SEED
from sdp.metrics import positive_scores
from sdp.models import build_pipeline, class_weight_fit_params, score_scale
from sdp.feature_selection import (
    FEATURE_CONFIG_ALL_21,
    insert_selector,
    selected_features,
)
from sdp.policy import BALANCING_NONE, THRESHOLD_POLICIES, validate_candidate
from sdp.splits import make_cv
from sdp.thresholds import apply_threshold, realised_positive_rate, select_threshold

#: Search mode for a space: exhaustive product, or a seeded sample of it.
MODE_GRID: str = "grid"
MODE_RANDOM: str = "random"


@dataclass(frozen=True)
class SearchSpace:
    """One estimator's bounded, pre-declared hyperparameter space.

    `values` maps a pipeline-relative parameter name to the closed list of
    values it may take. `n_candidates` is the number of configurations actually
    evaluated: the whole product under `grid`, or a seeded sample of it under
    `random`.
    """

    model: str
    values: dict[str, tuple[Any, ...]]
    mode: str
    n_candidates: int
    rationale: str

    @property
    def grid_size(self) -> int:
        size = 1
        for options in self.values.values():
            size *= len(options)
        return size


#: The frozen Phase 7 search spaces. Every value here was chosen before the
#: grid ran, from the estimator's own documentation and the shape of these
#: datasets (roughly 300-8700 training modules, 21 correlated count metrics,
#: 7-28% prevalence). They are deliberately small: a larger space would buy a
#: higher inner score and a worse outer one, because the winner's curse grows
#: with the number of candidates while the data available to resolve them does
#: not.
SEARCH_SPACES: dict[str, SearchSpace] = {
    "random_forest": SearchSpace(
        model="random_forest",
        values={
            "n_estimators": (300, 600),
            "max_depth": (None, 8, 16),
            "min_samples_leaf": (1, 2, 5),
            "max_features": ("sqrt", 0.3),
        },
        mode=MODE_RANDOM,
        n_candidates=12,
        rationale=(
            "Depth and leaf size are the levers that matter on small, noisy "
            "tabular data; n_estimators is bounded above 300 because the "
            "default already averages out most variance and more trees cost "
            "linearly for a vanishing return."
        ),
    ),
    "hist_gradient_boosting": SearchSpace(
        model="hist_gradient_boosting",
        values={
            "learning_rate": (0.03, 0.06, 0.1, 0.2),
            "max_leaf_nodes": (15, 31, 63),
            "min_samples_leaf": (10, 20, 40),
            "l2_regularization": (0.0, 1.0),
            "max_iter": (200, 400),
        },
        mode=MODE_RANDOM,
        n_candidates=12,
        rationale=(
            "Learning rate and leaf count trade off directly against each "
            "other, so both are varied; l2 and min_samples_leaf are the "
            "regularisers that matter when the minority class is small."
        ),
    ),
    "logistic_regression": SearchSpace(
        model="logistic_regression",
        values={"C": (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)},
        mode=MODE_GRID,
        n_candidates=8,
        rationale=(
            "Regularisation strength is the only hyperparameter that can "
            "matter here: the solver is fixed at lbfgs with an L2 penalty, and "
            "the 21 metrics are strongly collinear, so C spans four orders of "
            "magnitude. The space is small enough to enumerate exhaustively."
        ),
    ),
    "gradient_boosting": SearchSpace(
        model="gradient_boosting",
        values={
            "n_estimators": (100, 200, 300),
            "learning_rate": (0.05, 0.1, 0.2),
            "max_depth": (2, 3, 5),
            "subsample": (0.8, 1.0),
        },
        mode=MODE_RANDOM,
        n_candidates=10,
        rationale=(
            "Kept smaller than the histogram variant's space because this "
            "estimator is the slowest in the set and fits one tree at a time; "
            "subsample is included because stochastic boosting is the cheapest "
            "variance reduction available to it."
        ),
    ),
    "xgboost": SearchSpace(
        model="xgboost",
        values={
            "n_estimators": (300, 600),
            "learning_rate": (0.03, 0.1, 0.3),
            "max_depth": (3, 6, 9),
            "subsample": (0.8, 1.0),
            "colsample_bytree": (0.8, 1.0),
            "min_child_weight": (1, 5),
        },
        mode=MODE_RANDOM,
        n_candidates=12,
        rationale=(
            "The widest space in the set, sampled rather than enumerated: 144 "
            "combinations is far more than five folds' worth of data can "
            "distinguish, so a seeded sample covers the space without "
            "pretending to resolve it."
        ),
    ),
    "svm": SearchSpace(
        model="svm",
        values={"C": (0.1, 1.0, 10.0, 100.0), "gamma": ("scale", 0.01, 0.1)},
        mode=MODE_GRID,
        n_candidates=12,
        rationale=(
            "C and gamma are the whole of an RBF SVM's capacity. The kernel is "
            "fixed at rbf so the score stays on the decision_function scale "
            "that Phase 5 froze for this model. Enumerated exhaustively, but "
            "this is the costliest space in the grid: the SVM is O(n^2)-O(n^3) "
            "in training rows and is the runtime driver on JM1."
        ),
    ),
}


def candidate_configurations(model: str, *,
                             seed: int = RANDOM_SEED) -> tuple[dict[str, Any], ...]:
    """The frozen candidate list for one estimator.

    A pure function of (model, seed): the same call returns the same
    configurations in the same order on any machine, which is what makes a
    re-run of one fold reproduce its selection exactly.
    """
    if model not in SEARCH_SPACES:
        raise KeyError(
            f"No Phase 7 search space for {model!r}. Declared: "
            f"{sorted(SEARCH_SPACES)}"
        )
    space = SEARCH_SPACES[model]
    names = list(space.values)
    product = [dict(zip(names, combo, strict=True))
               for combo in itertools.product(*(space.values[n] for n in names))]

    if space.mode == MODE_GRID:
        if space.n_candidates != len(product):
            raise ValueError(
                f"{model}: grid mode must evaluate the whole product "
                f"({len(product)}), but n_candidates is {space.n_candidates}"
            )
        return tuple(product)

    if space.n_candidates > len(product):
        raise ValueError(
            f"{model}: asked for {space.n_candidates} candidates from a space "
            f"of {len(product)}"
        )
    # Sample WITHOUT replacement, from a generator seeded only by `seed`. Using
    # a permutation rather than repeated choice keeps the draw reproducible and
    # free of duplicates, which a naive per-parameter draw would produce.
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(len(product))[:space.n_candidates]
    return tuple(product[i] for i in sorted(chosen))


def config_signature(config: dict[str, Any]) -> str:
    """Stable string form of a configuration, for grouping and comparison."""
    return json.dumps(config, sort_keys=True, default=str)


def planned_fits(model: str) -> dict[str, int]:
    """Fit budget for one cell, so a grid's cost is known before it runs."""
    n = SEARCH_SPACES[model].n_candidates
    inner = n * CV_N_SPLITS * CV_N_SPLITS
    return {"candidates": n, "inner_fits": inner,
            "outer_refits": CV_N_SPLITS, "total_fits": inner + CV_N_SPLITS}


@dataclass
class FoldTuning:
    """What one outer fold selected, and what it scored."""

    outer_fold: int
    selected_config: dict[str, Any]
    selected_index: int
    inner_ap_mean: float
    inner_ap_std: float
    worst_inner_ap_mean: float
    n_candidates: int
    thresholds: dict[str, float] = field(default_factory=dict)
    positive_rates: dict[str, float] = field(default_factory=dict)
    outer_ap: float = float("nan")
    n_outer_train: int = 0
    n_outer_validate: int = 0
    fit_seconds: float = 0.0
    #: Phase 8 (Decision 12). At the default feature configuration this is all
    #: 21 canonical features, so Phase 7 records are unchanged in meaning.
    feature_config: str = FEATURE_CONFIG_ALL_21
    selected_features: list[str] = field(default_factory=list)


def _fit_and_score(pipeline, X_fit, y_fit, X_score, model: str, balancing: str):
    """Fit on one split and return continuous scores for another. No metrics."""
    pipeline.fit(X_fit, y_fit, **class_weight_fit_params(model, balancing, y_fit))
    return positive_scores(pipeline, X_score)


def _build(model: str, balancing: str, config: dict[str, Any], seed: int,
           y_train, feature_config: str = FEATURE_CONFIG_ALL_21) -> Any:
    """A leakage-safe pipeline with one candidate configuration applied.

    The pipeline is built by `build_pipeline`, exactly as Phases 4-6 built it,
    and only the estimator's parameters are overridden. Imputation, scaling and
    any sampler therefore remain inside the fitted pipeline and continue to see
    training rows only.

    `feature_config` is Phase 8 (Decision 12). At its default,
    `all_21_features`, no selector is inserted and the pipeline is byte-for-byte
    the Phase 7 one - which is what keeps Phase 7 reproducible from this same
    code path. Any other configuration splices a `SelectKBest` in after
    imputation, where it is fitted on the training rows of whatever split it is
    handed and nothing else.
    """
    pipeline = build_pipeline(model, balancing=balancing, seed=seed,
                              y_train=y_train)
    pipeline = insert_selector(pipeline, feature_config)
    if config:
        pipeline.set_params(**{f"model__{k}": v for k, v in config.items()})
    return pipeline


def search_within_fold(
    X_outer: pd.DataFrame,
    y_outer: pd.Series,
    model: str,
    *,
    balancing: str = BALANCING_NONE,
    seed: int = RANDOM_SEED,
    n_splits: int = CV_N_SPLITS,
    feature_config: str = FEATURE_CONFIG_ALL_21,
) -> tuple[int, dict[str, Any], np.ndarray, pd.DataFrame]:
    """Run the inner search over ONE outer training fold.

    Returns the winning candidate's index and configuration, its inner
    out-of-fold scores (aligned to `X_outer`'s rows), and the full per-candidate
    inner scoreboard.

    Nothing outside `X_outer`/`y_outer` is referenced. The caller holds the outer
    validation rows and does not pass them in, which is the structural reason
    they cannot influence the selection.
    """
    from sklearn.metrics import average_precision_score

    configs = candidate_configurations(model, seed=seed)
    folds = list(make_cv(seed=seed + 1, n_splits=n_splits).split(X_outer, y_outer))

    oof_scores = np.full((len(configs), len(X_outer)), np.nan)
    fold_ap = np.full((len(configs), len(folds)), np.nan)

    for c_index, config in enumerate(configs):
        for f_index, (inner_train, inner_validate) in enumerate(folds):
            y_fit = y_outer.iloc[inner_train]
            pipeline = _build(model, balancing, config, seed, y_fit,
                              feature_config)
            scores = _fit_and_score(pipeline, X_outer.iloc[inner_train], y_fit,
                                    X_outer.iloc[inner_validate], model, balancing)
            if scores is None:
                continue
            oof_scores[c_index, inner_validate] = scores
            y_hold = y_outer.iloc[inner_validate].to_numpy()
            if y_hold.max() != y_hold.min():
                fold_ap[c_index, f_index] = average_precision_score(y_hold, scores)

    mean_ap = np.nanmean(fold_ap, axis=1)
    # Ties go to the earliest candidate: a stated deterministic rule, rather
    # than whichever order the search happened to produce.
    best = int(np.nanargmax(mean_ap))

    scoreboard = pd.DataFrame({
        "candidate_index": range(len(configs)),
        "config": [config_signature(c) for c in configs],
        "inner_ap_mean": mean_ap,
        "inner_ap_std": np.nanstd(fold_ap, axis=1),
        "selected": [i == best for i in range(len(configs))],
    })
    return best, configs[best], oof_scores[best], scoreboard


def nested_tuned_cross_validate(
    split,
    model: str,
    *,
    balancing: str = BALANCING_NONE,
    seed: int = RANDOM_SEED,
    n_splits: int = CV_N_SPLITS,
    threshold_policies: tuple[str, ...] = THRESHOLD_POLICIES,
    feature_config: str = FEATURE_CONFIG_ALL_21,
) -> tuple[list[FoldTuning], pd.DataFrame, pd.DataFrame]:
    """The full Phase 7 protocol for one cell.

    Returns the per-fold tuning records, the out-of-fold predictions, and the
    stacked per-fold candidate scoreboards.
    """
    from sklearn.metrics import average_precision_score

    validate_candidate(model, balancing)
    outer_cv = make_cv(seed=seed, n_splits=n_splits)
    X, y = split.X_train, split.y_train
    scale = score_scale(model)

    fold_records: list[FoldTuning] = []
    oof_rows: list[pd.DataFrame] = []
    scoreboards: list[pd.DataFrame] = []

    for fold_number, (train_index, validation_index) in enumerate(
            outer_cv.split(X, y)):
        started = time.perf_counter()
        X_outer, y_outer = X.iloc[train_index], y.iloc[train_index]
        X_validate, y_validate = X.iloc[validation_index], y.iloc[validation_index]

        # --- 1-3. select a configuration, using outer TRAINING rows only ----
        best, config, inner_scores, scoreboard = search_within_fold(
            X_outer, y_outer, model, balancing=balancing, seed=seed,
            n_splits=n_splits, feature_config=feature_config)
        scoreboard.insert(0, "outer_fold", fold_number)
        scoreboards.append(scoreboard)

        # --- 4. thresholds, from the WINNER's inner scores alone ------------
        # Downstream of the configuration choice and never fed back into it,
        # so the search objective stays threshold-free.
        fold_thresholds = {
            policy: select_threshold(y_outer.to_numpy(), inner_scores, policy,
                                     scale=scale)
            for policy in threshold_policies
        }

        # --- 5. refit on the whole outer training fold, score it once -------
        pipeline = _build(model, balancing, config, seed, y_outer,
                          feature_config)
        outer_scores = _fit_and_score(pipeline, X_outer, y_outer, X_validate,
                                      model, balancing)
        # The features this fold kept, recorded from the pipeline that actually
        # produced the outer scores - never from a separate fit.
        fold_features = selected_features(pipeline)

        oof_rows.append(pd.DataFrame({
            "row_index": validation_index,
            "outer_fold": fold_number,
            "y_true": y_validate.to_numpy(),
            "score": outer_scores if outer_scores is not None
            else np.full(len(validation_index), np.nan),
        }))

        y_hold = y_validate.to_numpy()
        outer_ap = (average_precision_score(y_hold, outer_scores)
                    if outer_scores is not None and y_hold.max() != y_hold.min()
                    else float("nan"))

        record = FoldTuning(
            outer_fold=fold_number,
            selected_config=config,
            selected_index=best,
            inner_ap_mean=float(scoreboard.loc[best, "inner_ap_mean"]),
            inner_ap_std=float(scoreboard.loc[best, "inner_ap_std"]),
            # The library default is not in the candidate list, so the in-fold
            # reference recorded here is the WEAKEST candidate - a measure of
            # how much the space spans, not the tuned-vs-default comparison.
            # That comparison is made out of fold against the Phase 5/6
            # artefact, which is the only unbiased way to make it.
            worst_inner_ap_mean=float(np.nanmin(scoreboard["inner_ap_mean"])),
            n_candidates=len(scoreboard),
            outer_ap=float(outer_ap),
            n_outer_train=len(X_outer),
            n_outer_validate=len(X_validate),
            fit_seconds=time.perf_counter() - started,
            feature_config=feature_config,
            selected_features=fold_features,
        )
        for policy in threshold_policies:
            threshold = fold_thresholds[policy]
            record.thresholds[policy] = threshold
            record.positive_rates[policy] = (
                realised_positive_rate(outer_scores, threshold)
                if outer_scores is not None else float("nan"))
        fold_records.append(record)

    oof = pd.concat(oof_rows, ignore_index=True).sort_values("row_index")
    return (fold_records, oof.reset_index(drop=True),
            pd.concat(scoreboards, ignore_index=True))


def thresholded_metrics(oof: pd.DataFrame, fold_records: list[FoldTuning],
                        policy: str) -> dict[str, float]:
    """Apply each fold's own threshold to that fold's rows, then aggregate.

    Thresholds are never averaged across folds - Decision 8 forbids it, and for
    the SVM the values are signed margins whose mean describes nothing. Each
    fold's threshold is applied to its own validation rows and the resulting
    per-fold metrics are averaged instead.
    """
    from sdp.metrics import aggregate_fold_metrics, compute_metrics

    by_fold = {record.outer_fold: record for record in fold_records}
    per_fold = []
    for fold_number, group in oof.groupby("outer_fold"):
        threshold = by_fold[fold_number].thresholds[policy]
        scores = group["score"].to_numpy()
        per_fold.append(compute_metrics(group["y_true"],
                                        apply_threshold(scores, threshold), scores))
    return aggregate_fold_metrics(per_fold)
