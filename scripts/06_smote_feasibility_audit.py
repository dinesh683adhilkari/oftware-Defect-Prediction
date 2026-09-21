"""Phase 6 Amendment 2: the SMOTE feasibility audit.

What this measures
------------------
SMOTE creates synthetic minority observations by interpolating between a real
minority module and one of its k nearest minority neighbours. These 21 metrics
are counts and deterministic functions of counts, so a convex combination of two
real modules can describe a module that could not exist: 4.7 branches, or a
Halstead length that disagrees with its own operator and operand counts.

This script measures how often that happens. It does not change anything.
Decision 10 forbids repairing, rounding, clipping, discarding or regenerating
synthetic observations, and forbids using an infeasibility rate to set aside a
measured SMOTE result. The rate bounds what the SMOTE result can be claimed to
mean about real modules; it does not retract the measurement.

Why this runs as a separate script
----------------------------------
The audit was specified in Decision 10 but was never wired into
`scripts/06_run_balancing_experiments.py`, so the grid produced no audit
artefact. Re-running the grid to obtain one is unnecessary and would be worse:
the sampler is deterministic given (fold, seed, k), so replaying it reproduces
exactly the synthetic observations the grid used. No model is trained here and
no result table is touched.

What is replayed
----------------
For each (dataset, duplicate policy, model, outer fold) the script rebuilds the
pipeline prefix that precedes the sampler - median imputation, and RobustScaler
for the models that need it - fits it on that outer training fold exactly as
`nested_cross_validate` does, then calls `SMOTE(random_state=42, k_neighbors=k)`
with the same fold-local k. Synthetic rows produced in scaled space are mapped
back to metric units with `inverse_transform` before auditing, because a
statement about branch counts is meaningless in RobustScaler units.

The outer-fold sampler is the one audited because it is the fit that produced
the out-of-fold predictions all Phase 6 statistics rest on.
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline

from sdp.config import RANDOM_SEED, TABLES_DIR, ensure_directories
from sdp.datasets import CANONICAL_FEATURES
from sdp.logging_utils import get_logger
from sdp.models import (
    MODEL_ORDER,
    MODEL_REGISTRY,
    build_pipeline,
    smote_k_neighbors,
)
from sdp.policy import BALANCING_SMOTE, DUPLICATE_POLICIES
from sdp.smote_audit import (
    NOMINALLY_COUNT,
    STRICTLY_INTEGER,
    _any_group_a_rate,
    _integrality_violations,
    audit_synthetic,
    split_synthetic,
)
from sdp.splits import make_cv, make_split

LOGGER = get_logger("sdp.phase6.smote", log_file="06_smote_feasibility_audit.log")

DATASETS = ["CM1", "JM1", "KC1", "KC2", "PC1"]
FEATURES = list(CANONICAL_FEATURES)


def replay_fold(model: str, X_outer: pd.DataFrame,
                y_outer: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Re-run the fold's sampler and return (real rows, synthetic rows, k).

    The pipeline comes from `build_pipeline`, the same call the grid made, with
    the estimator dropped so the prefix ends at the sampler. Re-implementing the
    imputation and scaling here instead would risk auditing a pipeline that
    differs from the one that produced the results.

    Both frames are returned in ORIGINAL metric units. SMOTE's interpolation is
    a convex combination and RobustScaler is affine per feature, so mapping the
    synthetic rows back is exact; what scaling genuinely changes is which
    neighbours are nearest, and therefore which pairs get interpolated at all.
    """
    k = smote_k_neighbors(y_outer)
    pipeline = build_pipeline(model, balancing=BALANCING_SMOTE,
                              seed=RANDOM_SEED, y_train=y_outer)
    step_names = [name for name, _ in pipeline.steps]
    if step_names[-2:] != ["balance", "model"]:
        raise RuntimeError(f"unexpected pipeline layout for {model}: {step_names}")

    prefix = ImbPipeline(pipeline.steps[:-1])
    resampled, _ = prefix.fit_resample(X_outer, y_outer)

    # What the sampler actually saw: the prefix output before the balance step.
    transformed = X_outer
    for _, step in pipeline.steps[:-2]:
        transformed = step.transform(transformed)
    real = pd.DataFrame(np.asarray(transformed), columns=FEATURES)
    synthetic = split_synthetic(real, pd.DataFrame(np.asarray(resampled),
                                                   columns=FEATURES))

    scaler = pipeline.named_steps.get("scale")
    if scaler is not None:
        real = pd.DataFrame(scaler.inverse_transform(real), columns=FEATURES)
        synthetic = pd.DataFrame(scaler.inverse_transform(synthetic),
                                 columns=FEATURES)
    return real, synthetic, k


def main() -> int:
    ensure_directories()
    rows: list[dict] = []

    for dataset, policy in itertools.product(DATASETS, DUPLICATE_POLICIES):
        split = make_split(dataset, policy, seed=RANDOM_SEED)
        X, y = split.X_train, split.y_train
        folds = list(make_cv(seed=RANDOM_SEED).split(X, y))

        for model in MODEL_ORDER:
            needs_scaling = MODEL_REGISTRY[model].needs_scaling
            for fold_number, (train_index, _) in enumerate(folds):
                X_outer = X.iloc[train_index]
                y_outer = y.iloc[train_index]
                real, synthetic, k = replay_fold(model, X_outer, y_outer)
                record = audit_synthetic(real[FEATURES], synthetic)

                # The `real_*` fields above pool the whole training fold, but
                # every synthetic row is an interpolant of two MINORITY modules.
                # Comparing them to the pooled baseline compares different
                # populations, so the minority-only baseline is recorded beside
                # it and is the one the report reads.
                minority = real.loc[y_outer.to_numpy() == 1, FEATURES]
                rows.append({
                    "dataset": dataset, "duplicate_policy": policy,
                    "model": model, "needs_scaling": needs_scaling,
                    "outer_fold": fold_number, "k_neighbors": k,
                    "random_seed": RANDOM_SEED, **record,
                    "n_real_minority": len(minority),
                    "minority_any_group_a_rate": _any_group_a_rate(minority),
                    "minority_fractional_strict_integer":
                        _integrality_violations(minority, STRICTLY_INTEGER),
                    "minority_fractional_nominal_count":
                        _integrality_violations(minority, NOMINALLY_COUNT),
                })
        LOGGER.info("%s / %s audited (%d fold-model records so far)",
                    dataset, policy, len(rows))

    frame = pd.DataFrame(rows)
    path = TABLES_DIR / "phase6_smote_feasibility.csv"
    frame.to_csv(path, index=False)
    LOGGER.info("Wrote %s (%d rows).", path, len(frame))

    # --- headline numbers ---------------------------------------------------
    total_synth = int(frame["n_synthetic"].sum())
    total_a = int(frame["synth_any_group_a"].sum())
    LOGGER.info("\n===== SMOTE FEASIBILITY, ALL FOLDS POOLED =====")
    LOGGER.info("synthetic observations audited : %d", total_synth)
    LOGGER.info("with >=1 Group A violation     : %d (%.2f%%)",
                total_a, 100 * total_a / total_synth)
    for column in ("synth_halstead_length_identity", "synth_cyclomatic_lt_1",
                   "synth_loc_not_positive", "synth_negative_value",
                   "synth_uniq_op_exceeds_total", "synth_uniq_opnd_exceeds_total"):
        count = int(frame[column].sum())
        LOGGER.info("  %-34s %8d (%.2f%%)", column.removeprefix("synth_"),
                    count, 100 * count / total_synth)

    strict = int(frame["synth_fractional_strict_integer"].sum())
    nominal = int(frame["synth_fractional_nominal_count"].sum())
    real_total = int(frame["n_real_train"].sum())
    LOGGER.info("fractional in strictly-integer metrics : %d (%.2f%%)  "
                "[real training rows: %d, %.4f%%]",
                strict, 100 * strict / total_synth,
                int(frame["real_fractional_strict_integer"].sum()),
                100 * int(frame["real_fractional_strict_integer"].sum()) / real_total)
    LOGGER.info("fractional in nominally-count metrics  : %d (%.2f%%)  "
                "[real training rows: %d, %.4f%%]",
                nominal, 100 * nominal / total_synth,
                int(frame["real_fractional_nominal_count"].sum()),
                100 * int(frame["real_fractional_nominal_count"].sum()) / real_total)
    LOGGER.info("outside the fold's observed range      : %d (%.2f%%)",
                int(frame["synth_outside_train_range"].sum()),
                100 * int(frame["synth_outside_train_range"].sum()) / total_synth)
    LOGGER.info("below an observed minimum of 1         : %d (%.2f%%)",
                int(frame["synth_below_observed_minimum_one"].sum()),
                100 * int(frame["synth_below_observed_minimum_one"].sum()) / total_synth)

    minority_total = int(frame["n_real_minority"].sum())
    LOGGER.info("like-for-like minority baseline: Group A %.2f%%, "
                "strict-integer fractional %.4f%%, nominal-count fractional %.4f%%",
                100 * float((frame["minority_any_group_a_rate"]
                             * frame["n_real_minority"]).sum()) / minority_total,
                100 * int(frame["minority_fractional_strict_integer"].sum()) / minority_total,
                100 * int(frame["minority_fractional_nominal_count"].sum()) / minority_total)

    LOGGER.info("\n===== BY DATASET (Group A rate: synthetic vs real minority vs all real) =====\n%s",
                frame.groupby(["dataset", "duplicate_policy"])
                [["synth_any_group_a_rate", "minority_any_group_a_rate",
                  "real_any_group_a_rate"]].mean().round(4).to_string())

    LOGGER.info("\n===== BY SCALING REGIME =====\n%s",
                frame.groupby("needs_scaling")
                [["synth_any_group_a_rate", "minority_any_group_a_rate"]]
                .agg(["mean", "min", "max"]).round(4).to_string())

    LOGGER.info("\n===== BY FOLD (spread of the synthetic Group A rate) =====\n%s",
                frame.groupby(["dataset", "duplicate_policy"])
                ["synth_any_group_a_rate"].agg(["min", "max", "std"])
                .round(4).to_string())

    # Four of the six Group A rules, and both Group C and Group D, are linear or
    # convex constraints. A convex combination of two points that satisfy such a
    # constraint satisfies it too, so SMOTE CANNOT violate them - a zero there is
    # a property of interpolation, not evidence that the synthetic modules are
    # plausible. Asserting it makes the report's claim checkable rather than
    # rhetorical.
    structurally_safe = ["synth_cyclomatic_lt_1", "synth_loc_not_positive",
                         "synth_negative_value", "synth_uniq_op_exceeds_total",
                         "synth_uniq_opnd_exceeds_total",
                         "synth_outside_train_range",
                         "synth_below_observed_minimum_one"]
    nonzero = {c: int(frame[c].sum()) for c in structurally_safe
               if int(frame[c].sum()) > 0}
    LOGGER.info("convexity-protected checks that nevertheless fired: %s",
                nonzero or "none (as the geometry requires)")

    # Nine models collapse into two sampler regimes: SMOTE sees scaled features
    # for the distance-sensitive models and raw features for the rest. Verified
    # rather than asserted, because it governs how model-level variation reads.
    spread = (frame.groupby(["dataset", "duplicate_policy", "outer_fold",
                             "needs_scaling"])["synth_any_group_a"]
              .nunique())
    LOGGER.info("distinct synthetic sets within a (dataset, policy, fold, "
                "scaling regime): max %d across %d groups",
                int(spread.max()), len(spread))
    return 0


if __name__ == "__main__":
    sys.exit(main())
