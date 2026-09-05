"""Phase 3 exploratory analysis functions.

Scope discipline
----------------
Every function here is an **observation** or a **diagnostic**. None of them
changes a dataset, and none of them encodes a preprocessing decision.

Where a function computes what *would* happen under some policy (for example
``duplicate_analysis`` reporting the class balance after hypothetical
de-duplication), the result is returned as a hypothetical for the researcher to
weigh. Nothing is applied. The distinction matters: silently converting "KC1 has
42.5% duplicate rows" into "therefore drop them" would make a substantive
methodological choice on the researcher's behalf.

Leakage note
------------
The summaries here are computed over whole datasets. That is appropriate for
*exploratory* analysis, whose purpose is to describe the data we hold. It is not
a licence for Phase 4: any transformation that learns parameters from data -
imputation, scaling, resampling, feature selection - must be fitted inside the
training folds of the validation procedure, never on the full dataset and never
on the test set. Descriptive EDA informs which options to consider; it must not
be used to pick the option that maximises test performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sdp.config import TARGET_COLUMN
from sdp.datasets import CANONICAL_FEATURES

#: Multiplier for the Tukey fence used to *describe* extreme observations.
#: 1.5 x IQR is the conventional descriptive rule. It identifies statistically
#: extreme values; it does NOT identify errors. Software metrics are strongly
#: right-skewed by nature - a handful of very large modules is expected, not
#: anomalous - so nothing is removed on the strength of this rule.
IQR_OUTLIER_MULTIPLIER: float = 1.5

#: |rho| at or above which a feature pair is reported as near-redundant.
CORRELATION_THRESHOLD: float = 0.95

#: Variance below which a feature is flagged near-zero-variance.
NZV_VARIANCE_THRESHOLD: float = 0.01

#: Robust-scaled Euclidean distances at which near-duplicate density is probed.
NEAR_DUPLICATE_THRESHOLDS: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50)

FEATURES: list[str] = list(CANONICAL_FEATURES)


def _features(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES]


# ---------------------------------------------------------------------------
# 1. Dataset-level overview
# ---------------------------------------------------------------------------
def dataset_overview(df: pd.DataFrame, name: str) -> dict[str, object]:
    """Structural and quality summary of one dataset. Observation only."""
    X = _features(df)
    y = df[TARGET_COLUMN]
    n_rows = len(df)

    groups = X.groupby(FEATURES, dropna=False)
    label_nunique = df.groupby(FEATURES, dropna=False)[TARGET_COLUMN].nunique()

    n_pos = int(y.sum())
    n_neg = n_rows - n_pos

    return {
        "dataset": name,
        "n_rows": n_rows,
        "n_columns": int(df.shape[1]),
        "n_features": len(FEATURES),
        "target": TARGET_COLUMN,
        "n_defective": n_pos,
        "n_non_defective": n_neg,
        "defect_pct": 100.0 * n_pos / n_rows,
        "imbalance_ratio": (n_neg / n_pos) if n_pos else np.nan,
        "majority_baseline_accuracy": 100.0 * max(n_pos, n_neg) / n_rows,
        "n_missing_cells": int(X.isna().sum().sum()),
        "pct_missing_cells": 100.0 * X.isna().sum().sum() / (n_rows * len(FEATURES)),
        "n_rows_with_missing": int(X.isna().any(axis=1).sum()),
        "n_infinite": int(np.isinf(X.to_numpy(dtype="float64", na_value=np.nan)).sum()),
        "n_exact_duplicate_rows": int(df.duplicated().sum()),
        "pct_exact_duplicate_rows": 100.0 * df.duplicated().sum() / n_rows,
        "n_distinct_feature_vectors": int(groups.ngroups),
        "n_conflict_groups": int((label_nunique > 1).sum()),
        "n_conflict_rows": int(
            df.groupby(FEATURES, dropna=False)[TARGET_COLUMN].transform("nunique").gt(1).sum()
        ),
        "constant_features": ", ".join(sorted(X.columns[X.nunique(dropna=False) <= 1])),
        "n_constant_features": int((X.nunique(dropna=False) <= 1).sum()),
    }


def feature_summary(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Per-feature descriptive statistics. Values are NOT rounded here."""
    X = _features(df)
    q1 = X.quantile(0.25)
    q3 = X.quantile(0.75)
    rows = pd.DataFrame({
        "dataset": name,
        "feature": X.columns,
        "n_unique": X.nunique(dropna=False).to_numpy(),
        "n_missing": X.isna().sum().to_numpy(),
        "n_zero": (X == 0).sum().to_numpy(),
        "pct_zero": (100.0 * (X == 0).sum() / len(X)).to_numpy(),
        "min": X.min().to_numpy(),
        "q1": q1.to_numpy(),
        "median": X.median().to_numpy(),
        "mean": X.mean().to_numpy(),
        "q3": q3.to_numpy(),
        "max": X.max().to_numpy(),
        "std": X.std().to_numpy(),
        "iqr": (q3 - q1).to_numpy(),
        "skewness": X.skew().to_numpy(),
        "kurtosis": X.kurtosis().to_numpy(),
    })
    # mean/median divergence is a compact, scale-free signal of skew
    rows["mean_over_median"] = np.where(
        rows["median"] != 0, rows["mean"] / rows["median"], np.nan
    )
    return rows.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Skewness and descriptive outliers
# ---------------------------------------------------------------------------
def skewness_outliers(df: pd.DataFrame, name: str,
                      multiplier: float = IQR_OUTLIER_MULTIPLIER) -> pd.DataFrame:
    """Tukey-fence outlier counts per feature.

    "Outlier" here means "outside Q1 - k*IQR .. Q3 + k*IQR". That is a
    *descriptive* label. A large module with genuinely high complexity is an
    extreme observation and a perfectly valid one; nothing is removed.
    """
    X = _features(df)
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr

    below = (X < lower).sum()
    above = (X > upper).sum()
    total = below + above

    return pd.DataFrame({
        "dataset": name,
        "feature": X.columns,
        "skewness": X.skew().to_numpy(),
        "q1": q1.to_numpy(),
        "median": X.median().to_numpy(),
        "q3": q3.to_numpy(),
        "iqr": iqr.to_numpy(),
        "lower_fence": lower.to_numpy(),
        "upper_fence": upper.to_numpy(),
        "n_outliers_low": below.to_numpy(),
        "n_outliers_high": above.to_numpy(),
        "n_outliers": total.to_numpy(),
        "pct_outliers": (100.0 * total / len(X)).to_numpy(),
        "iqr_multiplier": multiplier,
    }).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Duplicate structure
# ---------------------------------------------------------------------------
def duplicate_analysis(df: pd.DataFrame, name: str) -> dict[str, object]:
    """Decompose the duplication structure and report hypothetical outcomes.

    Terminology, made explicit because these are easy to conflate:

    exact duplicate row
        A row identical to an earlier row in *both* features and label.
    feature-identical group
        All rows sharing one feature vector, regardless of label.
    consistent group
        A feature-identical group of size > 1 whose rows all carry one label.
    conflict group
        A feature-identical group carrying more than one label. Such rows are
        unlearnable by any deterministic classifier and cap achievable accuracy.

    The ``hyp_*`` fields are HYPOTHETICALS. Nothing is applied.
    """
    n_rows = len(df)
    y = df[TARGET_COLUMN]

    exact_dupes = int(df.duplicated().sum())
    deduped = df.drop_duplicates()

    grouped = df.groupby(FEATURES, dropna=False)[TARGET_COLUMN]
    sizes = grouped.size()
    nunique = grouped.nunique()

    multi = sizes[sizes > 1]
    consistent_groups = int(((sizes > 1) & (nunique == 1)).sum())
    conflict_groups = int((nunique > 1).sum())

    row_group_nunique = grouped.transform("nunique")
    conflict_rows = int(row_group_nunique.gt(1).sum())

    # Hypothetical B: drop exact duplicates only.
    hyp_b_rows = len(deduped)
    hyp_b_defect_pct = 100.0 * deduped[TARGET_COLUMN].mean()

    # Hypothetical C: drop exact duplicates AND every row in a conflict group.
    conflict_mask_deduped = (
        deduped.groupby(FEATURES, dropna=False)[TARGET_COLUMN].transform("nunique").gt(1)
    )
    hyp_c = deduped[~conflict_mask_deduped]
    hyp_c_rows = len(hyp_c)
    hyp_c_defect_pct = 100.0 * hyp_c[TARGET_COLUMN].mean() if hyp_c_rows else np.nan

    # Diagnostic only: which way would a majority vote fall in conflict groups?
    # Reported so the researcher can see whether a majority rule would be
    # decisive or arbitrary. NOT applied - resolving conflicts is not our call.
    conflict_group_ids = nunique[nunique > 1].index
    if conflict_groups:
        stats = df.groupby(FEATURES, dropna=False)[TARGET_COLUMN].agg(["size", "sum"])
        stats = stats.loc[conflict_group_ids]
        majority_defective = int((stats["sum"] * 2 > stats["size"]).sum())
        majority_non_defective = int((stats["sum"] * 2 < stats["size"]).sum())
        tied = int((stats["sum"] * 2 == stats["size"]).sum())
    else:
        majority_defective = majority_non_defective = tied = 0

    return {
        "dataset": name,
        "n_rows": n_rows,
        "n_defective": int(y.sum()),
        "defect_pct": 100.0 * y.mean(),
        "n_exact_duplicate_rows": exact_dupes,
        "pct_exact_duplicate_rows": 100.0 * exact_dupes / n_rows,
        "n_distinct_feature_vectors": int(len(sizes)),
        "n_feature_identical_groups_gt1": int(len(multi)),
        "n_rows_in_feature_identical_groups": int(multi.sum()),
        "pct_rows_in_feature_identical_groups": 100.0 * multi.sum() / n_rows,
        "largest_group_size": int(sizes.max()),
        "n_consistent_groups": consistent_groups,
        "n_conflict_groups": conflict_groups,
        "n_conflict_rows": conflict_rows,
        "pct_conflict_rows": 100.0 * conflict_rows / n_rows,
        "conflict_groups_majority_defective": majority_defective,
        "conflict_groups_majority_non_defective": majority_non_defective,
        "conflict_groups_tied": tied,
        # --- hypotheticals, not applied -----------------------------------
        "hyp_b_rows_drop_exact_dupes": hyp_b_rows,
        "hyp_b_rows_removed": n_rows - hyp_b_rows,
        "hyp_b_pct_removed": 100.0 * (n_rows - hyp_b_rows) / n_rows,
        "hyp_b_defect_pct": hyp_b_defect_pct,
        "hyp_c_rows_drop_dupes_and_conflicts": hyp_c_rows,
        "hyp_c_rows_removed": n_rows - hyp_c_rows,
        "hyp_c_pct_removed": 100.0 * (n_rows - hyp_c_rows) / n_rows,
        "hyp_c_defect_pct": hyp_c_defect_pct,
    }


def conflict_detail(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """One row per conflicting-label group, with its feature values and counts.

    No label is chosen and no group is resolved. This exists so the scale and
    structure of the contradiction can be inspected directly.
    """
    grouped = df.groupby(FEATURES, dropna=False)[TARGET_COLUMN]
    agg = grouped.agg(n_rows="size", n_defective="sum", n_labels="nunique")
    conflicts = agg[agg["n_labels"] > 1].copy()
    if conflicts.empty:
        return pd.DataFrame(columns=["dataset", "group_id", "n_rows", "n_defective",
                                     "n_non_defective", *FEATURES])

    conflicts["n_non_defective"] = conflicts["n_rows"] - conflicts["n_defective"]
    conflicts = conflicts.reset_index()
    conflicts.insert(0, "dataset", name)
    conflicts.insert(1, "group_id", range(1, len(conflicts) + 1))
    ordered = ["dataset", "group_id", "n_rows", "n_defective", "n_non_defective", *FEATURES]
    return (conflicts[ordered]
            .sort_values("n_rows", ascending=False)
            .reset_index(drop=True))


def robust_scaled_matrix(df: pd.DataFrame) -> tuple[np.ndarray, pd.Index, int]:
    """Robustly scale the features for distance work.

    Returns ``(Z, kept_index, n_features_used)``. Exact duplicates must be
    removed by the caller; rows with missing values are dropped here because a
    distance to NaN is undefined.

    Scaling is by median and IQR rather than mean and standard deviation: these
    distributions are strongly right-skewed, and a standard-deviation scaling
    would let a few very large modules dominate. Features whose IQR is zero fall
    back to the standard deviation; features that are constant are dropped.
    """
    X = df[FEATURES].dropna()
    median = X.median()
    iqr = X.quantile(0.75) - X.quantile(0.25)
    scale = iqr.where(iqr > 0, X.std())
    keep = scale[scale > 0].index
    Z = ((X[keep] - median[keep]) / scale[keep]).to_numpy(dtype="float64")
    return Z, X.index, int(len(keep))


def nearest_other_neighbour(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance and index of each row's nearest *other* row.

    Excluding self is not as simple as taking the second column of
    ``kneighbors``. When a row has an exact twin, the row and its twin are both
    at distance 0, and scikit-learn returns tied neighbours in index order - so
    for the higher-indexed member of the pair, column 1 is the row *itself*.
    Reading column 1 blindly therefore compares a row with its own label and
    silently reports agreement. (Observed: label disagreement came out at exactly
    50.00% for all five datasets, which is the signature of half the pairs being
    self-matched.) Here the first neighbour whose index differs from the row's
    own is selected instead.
    """
    from sklearn.neighbors import NearestNeighbors

    n_neighbors = min(3, len(Z))
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="brute",
                          metric="euclidean").fit(Z)
    distances, indices = nn.kneighbors(Z)

    own = np.arange(len(Z))[:, None]
    not_self = indices != own
    # argmax on a boolean row gives the first True, i.e. the closest non-self.
    position = np.argmax(not_self, axis=1)
    rows = np.arange(len(Z))
    return distances[rows, position], indices[rows, position]


def near_duplicate_analysis(
    df: pd.DataFrame,
    name: str,
    thresholds: tuple[float, ...] = NEAR_DUPLICATE_THRESHOLDS,
) -> dict[str, object]:
    """How much of the redundancy is near-duplication rather than exact?

    Method (documented because the numbers are meaningless without it):

    1. Exact duplicates are removed first, so this measures similarity *beyond*
       exact repetition.
    2. Rows containing missing values are excluded (a distance to a NaN is
       undefined); the count excluded is reported.
    3. Features are robustly scaled by median and IQR - see
       :func:`robust_scaled_matrix`.
    4. For each row, the distance to its nearest *other* row is computed (see
       :func:`nearest_other_neighbour`), and the proportion of rows below each
       threshold is reported, together with how often such a close pair carries
       *different* labels.

    Distances are in robust-scaled units: 0.10 means "within a tenth of an
    interquartile range, aggregated across 21 metrics" - very similar indeed.
    The computation is exact (brute force) and deterministic; no randomness is
    involved.
    """
    deduped = df.drop_duplicates()
    n_excluded_missing = int(deduped[FEATURES].isna().any(axis=1).sum())

    Z, kept_index, n_features_used = robust_scaled_matrix(deduped)
    if len(Z) < 2:
        return {"dataset": name, "n_rows_analysed": len(Z),
                "note": "fewer than two complete rows; no analysis possible"}

    labels = deduped.loc[kept_index, TARGET_COLUMN].to_numpy()
    nn_distance, nn_index = nearest_other_neighbour(Z)

    result: dict[str, object] = {
        "dataset": name,
        "n_rows_raw": len(df),
        "n_rows_after_exact_dedup": len(deduped),
        "n_rows_excluded_missing": n_excluded_missing,
        "n_rows_analysed": len(Z),
        "n_features_used": n_features_used,
        "n_features_dropped_constant": len(FEATURES) - n_features_used,
        "nn_distance_min": float(nn_distance.min()),
        "nn_distance_p05": float(np.percentile(nn_distance, 5)),
        "nn_distance_median": float(np.median(nn_distance)),
    }
    for threshold in thresholds:
        mask = nn_distance <= threshold
        count = int(mask.sum())
        result[f"n_within_{threshold:g}"] = count
        result[f"pct_within_{threshold:g}"] = 100.0 * count / len(Z)
        # Do near-duplicate pairs agree on the label? Disagreement at a very
        # small distance is the same threat as an outright conflict group.
        result[f"label_disagree_pct_within_{threshold:g}"] = (
            100.0 * float((labels[mask] != labels[nn_index[mask]]).mean())
            if count else np.nan
        )
    return result


# ---------------------------------------------------------------------------
# 4. Class balance
# ---------------------------------------------------------------------------
def class_balance(df: pd.DataFrame, name: str) -> dict[str, object]:
    """Class counts, rates, imbalance ratio and the majority-class baseline."""
    y = df[TARGET_COLUMN]
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    return {
        "dataset": name,
        "n_rows": n,
        "n_non_defective": n_neg,
        "n_defective": n_pos,
        "pct_non_defective": 100.0 * n_neg / n,
        "pct_defective": 100.0 * n_pos / n,
        "imbalance_ratio_neg_per_pos": (n_neg / n_pos) if n_pos else np.nan,
        # A classifier that always predicts the majority class achieves this
        # accuracy while detecting zero defective modules.
        "majority_baseline_accuracy_pct": 100.0 * max(n_pos, n_neg) / n,
        "majority_baseline_recall_pct": 0.0,
        "majority_baseline_f1_pct": 0.0,
    }


# ---------------------------------------------------------------------------
# 5. Correlation and redundancy
# ---------------------------------------------------------------------------
def correlation_matrix(df: pd.DataFrame, method: str = "spearman") -> pd.DataFrame:
    """Correlation matrix over the canonical features.

    Spearman is the project default. Every metric here is strongly right-skewed
    and several pairs are related monotonically but non-linearly by construction
    (Halstead effort is volume x difficulty, for instance). Pearson would
    understate those relationships and is additionally sensitive to the extreme
    values these distributions contain. Pearson is still computed alongside, in
    ``correlation_summary``, so the choice can be inspected rather than trusted.
    """
    return _features(df).corr(method=method)


def correlation_summary(df: pd.DataFrame, name: str,
                        threshold: float = CORRELATION_THRESHOLD) -> pd.DataFrame:
    """Every feature pair, with both correlation measures; flagged if |rho| >= threshold."""
    spearman = correlation_matrix(df, "spearman")
    pearson = correlation_matrix(df, "pearson")
    columns = list(spearman.columns)

    records = []
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            rho = spearman.loc[a, b]
            r = pearson.loc[a, b]
            records.append({
                "dataset": name,
                "feature_a": a,
                "feature_b": b,
                "spearman_rho": rho,
                "pearson_r": r,
                "abs_spearman": abs(rho),
                "flagged_high_correlation": bool(pd.notna(rho) and abs(rho) >= threshold),
                "threshold": threshold,
            })
    return (pd.DataFrame(records)
            .sort_values("abs_spearman", ascending=False)
            .reset_index(drop=True))


def feature_redundancy(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Per-feature redundancy diagnostics. Nothing is dropped.

    Note that high correlation among these metrics is *expected*, not a fault:
    several are deterministic functions of the same operator/operand counts. The
    table records it so feature selection in Phase 8 can be argued from evidence.
    """
    X = _features(df)
    variance = X.var()
    spearman = correlation_matrix(df, "spearman")
    # Blank the diagonal so a feature is not reported as its own best partner.
    # Done through pandas rather than np.fill_diagonal: under pandas 3.0,
    # DataFrame.to_numpy() can return a read-only view, and writing to it raises.
    spearman = spearman.mask(np.eye(len(spearman), dtype=bool))

    records = []
    for column in X.columns:
        row = spearman[column]
        partner = row.abs().idxmax() if row.notna().any() else None
        records.append({
            "dataset": name,
            "feature": column,
            "n_unique": int(X[column].nunique(dropna=False)),
            "variance": float(variance[column]),
            "is_constant": bool(X[column].nunique(dropna=False) <= 1),
            "is_near_zero_variance": bool(variance[column] < NZV_VARIANCE_THRESHOLD),
            "pct_zero": 100.0 * float((X[column] == 0).mean()),
            "max_abs_spearman_with_other": float(row.abs().max()) if partner else np.nan,
            "most_correlated_partner": partner,
            "n_partners_above_threshold": int((row.abs() >= CORRELATION_THRESHOLD).sum()),
        })
    return pd.DataFrame(records)


def duplicate_columns(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Pairs of columns holding identical values in every row."""
    X = _features(df)
    pairs: list[tuple[str, str]] = []
    seen: dict[bytes, str] = {}
    for column in X.columns:
        key = pd.util.hash_pandas_object(
            X[column].fillna(-np.inf), index=False
        ).to_numpy().tobytes()
        if key in seen:
            pairs.append((seen[key], column))
        else:
            seen[key] = column
    return pairs


# ---------------------------------------------------------------------------
# 6. Integrity investigation
# ---------------------------------------------------------------------------
def halstead_identity_analysis(df: pd.DataFrame, name: str) -> dict[str, object]:
    """Characterise violations of ``n == total_Op + total_Opnd``.

    The purpose is to distinguish a *recording convention* (small, systematic
    discrepancies consistent with rounding) from *corruption* (large, arbitrary
    discrepancies). No value is altered either way.
    """
    X = _features(df)
    expected = X["total_Op"] + X["total_Opnd"]
    discrepancy = (X["n"] - expected).dropna()
    violating = discrepancy[discrepancy.abs() > 1e-6]

    n_rows = len(df)
    fractional_n = float(((X["n"] % 1) != 0).mean() * 100.0)

    result: dict[str, object] = {
        "dataset": name,
        "n_rows": n_rows,
        "n_violations": int(len(violating)),
        "pct_violations": 100.0 * len(violating) / n_rows,
        "pct_rows_with_fractional_n": fractional_n,
    }
    if len(violating):
        magnitude = violating.abs()
        result.update({
            "discrepancy_min": float(violating.min()),
            "discrepancy_max": float(violating.max()),
            "discrepancy_median": float(violating.median()),
            "abs_discrepancy_median": float(magnitude.median()),
            "abs_discrepancy_max": float(magnitude.max()),
            "n_violations_abs_le_1": int((magnitude <= 1).sum()),
            "pct_violations_abs_le_1": 100.0 * float((magnitude <= 1).mean()),
            "n_violations_abs_gt_10": int((magnitude > 10).sum()),
            "n_positive_discrepancy": int((violating > 0).sum()),
            "n_negative_discrepancy": int((violating < 0).sum()),
            "most_common_discrepancies": ", ".join(
                f"{v:g} x{c}" for v, c in violating.round(4).value_counts().head(5).items()
            ),
        })
    else:
        result.update({k: np.nan for k in (
            "discrepancy_min", "discrepancy_max", "discrepancy_median",
            "abs_discrepancy_median", "abs_discrepancy_max",
            "n_violations_abs_le_1", "pct_violations_abs_le_1",
            "n_violations_abs_gt_10", "n_positive_discrepancy",
            "n_negative_discrepancy")})
        result["most_common_discrepancies"] = ""
    return result


def zero_loc_analysis(df: pd.DataFrame, name: str) -> dict[str, object]:
    """Profile rows recording ``loc == 0``.

    A module with no lines of code cannot exist, so these rows are internally
    inconsistent by definition. Whether they are empty placeholder records, or
    records whose ``loc`` field failed to populate while other metrics did, is
    established by looking at what the rest of the row contains. Nothing is
    deleted.
    """
    X = _features(df)
    mask = X["loc"] <= 0
    n = int(mask.sum())
    result: dict[str, object] = {
        "dataset": name,
        "n_rows": len(df),
        "n_loc_zero": n,
        "pct_loc_zero": 100.0 * n / len(df),
    }
    if not n:
        return result

    subset = X[mask]
    other = [c for c in FEATURES if c != "loc"]
    all_zero = (subset[other] == 0).all(axis=1)
    result.update({
        "n_all_metrics_zero": int(all_zero.sum()),
        "n_some_metric_nonzero": int((~all_zero).sum()),
        "defect_pct_among_loc_zero": 100.0 * float(df.loc[mask, TARGET_COLUMN].mean()),
        "defect_pct_overall": 100.0 * float(df[TARGET_COLUMN].mean()),
        "n_distinct_rows_among_loc_zero": int(df[mask].drop_duplicates().shape[0]),
        "median_lOCode_among_loc_zero": float(subset["lOCode"].median()),
        "median_v_among_loc_zero": float(subset["v"].median()),
        "median_branchCount_among_loc_zero": float(subset["branchCount"].median()),
        "max_v_among_loc_zero": float(subset["v"].max()),
    })
    return result


def missing_value_analysis(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Row-level detail for every row containing a missing value.

    Returned per row rather than per column so that the *pattern* of missingness
    is visible: five rows each missing the same five fields is a systematic
    recording failure, whereas twenty-five scattered cells would be something
    else entirely.
    """
    X = _features(df)
    rows_with_missing = X.index[X.isna().any(axis=1)]
    if len(rows_with_missing) == 0:
        return pd.DataFrame(columns=["dataset", "row_index", "n_missing",
                                     "missing_features", TARGET_COLUMN])

    records = []
    for index in rows_with_missing:
        missing = sorted(X.columns[X.loc[index].isna()])
        record = {
            "dataset": name,
            "row_index": int(index),
            "n_missing": len(missing),
            "missing_features": ", ".join(missing),
            TARGET_COLUMN: int(df.loc[index, TARGET_COLUMN]),
        }
        record.update({c: df.loc[index, c] for c in FEATURES})
        records.append(record)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 7. Raw vs cleaned (D'') comparison
# ---------------------------------------------------------------------------
def raw_vs_cleaned(raw: pd.DataFrame, cleaned: pd.DataFrame, name: str) -> dict[str, object]:
    """Quantify how the published cleaning changes the modelled population.

    This is a description of *difference*, not a judgement of quality. Removing
    duplicates and contradictions plainly improves internal consistency; it also
    changes the sample size, the class balance, and therefore what any metric
    computed on the result actually refers to. Both facts are reported.
    """
    raw_y, clean_y = raw[TARGET_COLUMN], cleaned[TARGET_COLUMN]
    raw_pos, clean_pos = int(raw_y.sum()), int(clean_y.sum())

    def ratio(pos: int, total: int) -> float:
        neg = total - pos
        return (neg / pos) if pos else np.nan

    raw_conflicts = int(
        (raw.groupby(FEATURES, dropna=False)[TARGET_COLUMN].nunique() > 1).sum()
    )
    clean_conflicts = int(
        (cleaned.groupby(FEATURES, dropna=False)[TARGET_COLUMN].nunique() > 1).sum()
    )

    return {
        "dataset": name,
        "raw_rows": len(raw),
        "clean_rows": len(cleaned),
        "rows_removed": len(raw) - len(cleaned),
        "pct_rows_removed": 100.0 * (len(raw) - len(cleaned)) / len(raw),
        "raw_defective": raw_pos,
        "clean_defective": clean_pos,
        "defective_removed": raw_pos - clean_pos,
        "raw_defect_pct": 100.0 * raw_y.mean(),
        "clean_defect_pct": 100.0 * clean_y.mean(),
        "defect_pct_change": 100.0 * (clean_y.mean() - raw_y.mean()),
        "raw_imbalance_ratio": ratio(raw_pos, len(raw)),
        "clean_imbalance_ratio": ratio(clean_pos, len(cleaned)),
        "raw_majority_accuracy": 100.0 * max(raw_pos, len(raw) - raw_pos) / len(raw),
        "clean_majority_accuracy": 100.0 * max(clean_pos, len(cleaned) - clean_pos) / len(cleaned),
        "raw_exact_duplicates": int(raw.duplicated().sum()),
        "clean_exact_duplicates": int(cleaned.duplicated().sum()),
        "raw_conflict_groups": raw_conflicts,
        "clean_conflict_groups": clean_conflicts,
        "raw_distinct_feature_vectors": int(
            raw.groupby(FEATURES, dropna=False).ngroups
        ),
        "clean_distinct_feature_vectors": int(
            cleaned.groupby(FEATURES, dropna=False).ngroups
        ),
    }


def raw_vs_cleaned_features(raw: pd.DataFrame, cleaned: pd.DataFrame,
                            name: str) -> pd.DataFrame:
    """Per-feature median/range comparison between a raw and a cleaned dataset."""
    raw_X, clean_X = _features(raw), _features(cleaned)
    records = []
    for column in FEATURES:
        raw_median = float(raw_X[column].median())
        clean_median = float(clean_X[column].median())
        records.append({
            "dataset": name,
            "feature": column,
            "raw_median": raw_median,
            "clean_median": clean_median,
            "median_pct_change": (
                100.0 * (clean_median - raw_median) / raw_median
                if raw_median else np.nan
            ),
            "raw_mean": float(raw_X[column].mean()),
            "clean_mean": float(clean_X[column].mean()),
            "raw_min": float(raw_X[column].min()),
            "clean_min": float(clean_X[column].min()),
            "raw_max": float(raw_X[column].max()),
            "clean_max": float(clean_X[column].max()),
            "raw_skewness": float(raw_X[column].skew()),
            "clean_skewness": float(clean_X[column].skew()),
        })
    return pd.DataFrame(records)
