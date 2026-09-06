"""SMOTE feasibility audit (Decision 10).

SMOTE interpolates between a minority point and one of its neighbours. These 21
features are counts and deterministic functions of counts, so interpolation can
produce observations that are not merely unobserved but arithmetically
impossible: a module with 4.7 branches, or one where
``n != total_Op + total_Opnd``.

That does not by itself invalidate SMOTE, and this module does **not** repair
anything. Decision 10 forbids clipping, rounding, repairing, regenerating or
discarding synthetic observations. The rate is measured and reported so the
claim drawn from SMOTE's performance can be bounded honestly.

Two design points that matter
-----------------------------
1. **Fold-local.** Every check references only the training rows of the fold that
   generated the synthetic points. No validation, out-of-fold or test observation
   is inspected.
2. **Measured against the fold's own baseline, not against zero.** Ten of the
   nominally count-valued metrics are fractional in up to 0.19% of *real* rows
   (measured across all five datasets), so a naive integrality test would flag
   the source data too. Each rate is therefore reported beside the same rate
   computed on the fold's real training rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sdp.datasets import CANONICAL_FEATURES

#: Metrics that are integer-valued in 100% of rows in all five datasets.
#: A fractional synthetic value here is unambiguously an artefact.
STRICTLY_INTEGER: tuple[str, ...] = (
    "lOCode", "lOComment", "lOBlank", "lOCodeAndComment",
)

#: Nominally count-valued, but fractional in up to 0.19% of real rows. Reported
#: with the fold's own baseline rate rather than judged against zero.
NOMINALLY_COUNT: tuple[str, ...] = (
    "loc", "v(g)", "ev(g)", "iv(g)", "n",
    "uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd", "branchCount",
)

#: Continuous by nature - Halstead derived quantities. No integrality check;
#: unusual but mathematically possible values are reported, not called errors.
CONTINUOUS: tuple[str, ...] = ("v", "l", "d", "i", "e", "b", "t")

#: Metrics whose observed minimum is 1 across all five datasets.
MINIMUM_ONE: tuple[str, ...] = ("v(g)", "ev(g)", "iv(g)", "branchCount")

TOLERANCE = 1e-9


def _integrality_violations(frame: pd.DataFrame, columns) -> int:
    if frame.empty:
        return 0
    values = frame[list(columns)].to_numpy(dtype="float64")
    fractional = np.abs(values - np.round(values)) > TOLERANCE
    return int(fractional.any(axis=1).sum())


def group_a_violations(frame: pd.DataFrame) -> dict[str, int]:
    """Frozen integrity rules - identical to those used on the real data.

    Applying one standard to real and synthetic observations is what makes the
    comparison meaningful.
    """
    if frame.empty:
        return dict.fromkeys(
            ("halstead_length_identity", "cyclomatic_lt_1", "loc_not_positive",
             "negative_value", "uniq_op_exceeds_total",
             "uniq_opnd_exceeds_total"), 0)

    X = frame[list(CANONICAL_FEATURES)]
    return {
        "halstead_length_identity": int(
            ((X["n"] - (X["total_Op"] + X["total_Opnd"])).abs() > 1e-6).sum()),
        "cyclomatic_lt_1": int((X["v(g)"] < 1 - TOLERANCE).sum()),
        "loc_not_positive": int((X["loc"] <= 0).sum()),
        "negative_value": int((X < -TOLERANCE).any(axis=1).sum()),
        "uniq_op_exceeds_total": int((X["uniq_Op"] > X["total_Op"] + TOLERANCE).sum()),
        "uniq_opnd_exceeds_total": int(
            (X["uniq_Opnd"] > X["total_Opnd"] + TOLERANCE).sum()),
    }


def audit_synthetic(
    real_train: pd.DataFrame,
    synthetic: pd.DataFrame,
) -> dict[str, float]:
    """Audit one fold's synthetic observations against its own training rows.

    Parameters
    ----------
    real_train:
        The fold's real training rows - the sole reference for ranges and for
        the baseline violation rates.
    synthetic:
        The rows SMOTE created for this fold. Never modified.
    """
    n_synth = len(synthetic)
    n_real = len(real_train)

    group_a = group_a_violations(synthetic)
    baseline_a = group_a_violations(real_train)

    any_a = 0
    if n_synth:
        X = synthetic[list(CANONICAL_FEATURES)]
        flags = (
            ((X["n"] - (X["total_Op"] + X["total_Opnd"])).abs() > 1e-6)
            | (X["v(g)"] < 1 - TOLERANCE)
            | (X["loc"] <= 0)
            | (X < -TOLERANCE).any(axis=1)
            | (X["uniq_Op"] > X["total_Op"] + TOLERANCE)
            | (X["uniq_Opnd"] > X["total_Opnd"] + TOLERANCE)
        )
        any_a = int(flags.sum())

    # --- Group C: outside the fold's observed range -------------------------
    outside_range = 0
    if n_synth and n_real:
        lower = real_train[list(CANONICAL_FEATURES)].min()
        upper = real_train[list(CANONICAL_FEATURES)].max()
        X = synthetic[list(CANONICAL_FEATURES)]
        outside = (X < lower - TOLERANCE) | (X > upper + TOLERANCE)
        outside_range = int(outside.any(axis=1).sum())

    # --- Group D: observed lower bounds -------------------------------------
    below_minimum_one = 0
    if n_synth:
        X = synthetic[list(MINIMUM_ONE)]
        below_minimum_one = int((X < 1 - TOLERANCE).any(axis=1).sum())

    record: dict[str, float] = {
        "n_real_train": n_real,
        "n_synthetic": n_synth,
        # Group A, synthetic
        **{f"synth_{k}": v for k, v in group_a.items()},
        "synth_any_group_a": any_a,
        "synth_any_group_a_rate": (any_a / n_synth) if n_synth else float("nan"),
        # Group A, the fold's real rows - the baseline the rate is judged against
        **{f"real_{k}": v for k, v in baseline_a.items()},
        "real_any_group_a_rate": _any_group_a_rate(real_train),
        # Group B, integrality
        "synth_fractional_strict_integer": _integrality_violations(
            synthetic, STRICTLY_INTEGER),
        "real_fractional_strict_integer": _integrality_violations(
            real_train, STRICTLY_INTEGER),
        "synth_fractional_nominal_count": _integrality_violations(
            synthetic, NOMINALLY_COUNT),
        "real_fractional_nominal_count": _integrality_violations(
            real_train, NOMINALLY_COUNT),
        # Group C and D
        "synth_outside_train_range": outside_range,
        "synth_below_observed_minimum_one": below_minimum_one,
    }
    return record


def _any_group_a_rate(frame: pd.DataFrame) -> float:
    if frame.empty:
        return float("nan")
    X = frame[list(CANONICAL_FEATURES)]
    flags = (
        ((X["n"] - (X["total_Op"] + X["total_Opnd"])).abs() > 1e-6)
        | (X["v(g)"] < 1 - TOLERANCE)
        | (X["loc"] <= 0)
        | (X < -TOLERANCE).any(axis=1)
        | (X["uniq_Op"] > X["total_Op"] + TOLERANCE)
        | (X["uniq_Opnd"] > X["total_Opnd"] + TOLERANCE)
    )
    return float(flags.mean())


def split_synthetic(
    X_original: pd.DataFrame,
    X_resampled: pd.DataFrame,
) -> pd.DataFrame:
    """The rows SMOTE added, given the fold's original and resampled frames.

    imblearn returns the original observations first, followed by the synthetic
    ones, so the tail beyond the original row count is what was created. The
    length is asserted rather than assumed.
    """
    if len(X_resampled) < len(X_original):
        raise ValueError("resampled frame is smaller than the original")
    return X_resampled.iloc[len(X_original):].reset_index(drop=True)
