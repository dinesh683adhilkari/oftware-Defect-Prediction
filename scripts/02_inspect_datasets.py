"""Phase 2, step 2: inspect the frozen datasets. Facts only - nothing is changed.

Produces
--------
reports/tables/dataset_overview.csv       one row per dataset
reports/tables/class_distribution.csv     raw and mapped label counts
reports/tables/missing_values.csv         per dataset x feature
reports/tables/feature_summary_<NAME>.csv per-feature descriptive statistics
reports/tables/schema_comparison.csv      which raw columns each file carries
reports/tables/integrity_checks.csv       definition-based consistency checks
reports/dataset_inspection.json           the whole inspection, machine-readable

This script does not clean, impute, deduplicate or transform anything. Those are
modelling decisions that belong in Phase 4, where they can be fitted on training
folds only. The purpose here is to establish, on the record, what the data is.

Usage
-----
    python scripts/02_inspect_datasets.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sdp.config import TABLES_DIR, TARGET_COLUMN, REPORTS_DIR, ensure_directories
from sdp.datasets import (
    ALL_DATASETS,
    CANONICAL_FEATURES,
    PRIMARY_DATASETS,
    DatasetSpec,
    load_dataset,
    load_raw_arff,
    verify_manifest,
)
from sdp.logging_utils import get_logger, utc_timestamp

LOGGER = get_logger("sdp.inspect", log_file="02_inspect_datasets.log")

#: Correlation above which a pair of predictors is flagged as near-redundant.
#: Flagged only - nothing is dropped here. Several of these metrics are
#: deterministic functions of one another by definition (e.g. Halstead effort is
#: volume x difficulty), so high correlation is expected and is information about
#: the metric suite, not necessarily a defect in the data.
CORRELATION_FLAG_THRESHOLD = 0.95

#: Variance ratio below which a feature is flagged as near-zero-variance.
NZV_FLAG_THRESHOLD = 0.01


def raw_label_counts(spec: DatasetSpec) -> dict[str, int]:
    """Count the *raw*, pre-mapping label values, preserving their original form."""
    raw = load_raw_arff(spec.path)
    target_column = spec.target_column or raw.columns[-1]
    counts = raw[target_column].astype(str).str.strip().value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def integrity_checks(df: pd.DataFrame, name: str) -> list[dict[str, object]]:
    """Consistency checks derived from the definitions of the metrics themselves.

    These are *our* checks, stated explicitly so a reader can disagree with them.
    Each one flags rows that cannot be reconciled with how the metric is defined:

    * ``n == total_Op + total_Opnd`` - Halstead program length is defined as the
      total operator count plus the total operand count.
    * ``v(g) >= 1`` - cyclomatic complexity of any connected flow graph is at
      least 1; a value of 0 is not attainable.
    * ``loc > 0`` - a module with zero lines of code cannot exist as a module.
    * no negative values - every metric here is a count, a volume or a time.
    * ``uniq_Op <= total_Op`` and ``uniq_Opnd <= total_Opnd`` - a distinct count
      cannot exceed the corresponding total count.

    Rows are counted, never removed. Whether to act on them is a Phase 4
    decision.
    """
    X = df[list(CANONICAL_FEATURES)]
    checks: list[dict[str, object]] = []

    def record(check: str, mask: pd.Series, detail: str) -> None:
        count = int(mask.sum())
        checks.append({
            "dataset": name,
            "check": check,
            "violations": count,
            "pct_of_rows": round(100.0 * count / len(df), 2),
            "definition": detail,
        })

    length_mismatch = (X["n"] - (X["total_Op"] + X["total_Opnd"])).abs() > 1e-6
    record("halstead_length_identity", length_mismatch.fillna(False),
           "n should equal total_Op + total_Opnd")

    record("cyclomatic_complexity_lt_1", (X["v(g)"] < 1).fillna(False),
           "v(g) >= 1 for any connected control-flow graph")

    record("loc_is_zero", (X["loc"] <= 0).fillna(False),
           "loc > 0 for a module that exists")

    record("negative_metric_value", (X < 0).any(axis=1).fillna(False),
           "all 21 metrics are counts, volumes or times, so cannot be negative")

    record("unique_exceeds_total_operators", (X["uniq_Op"] > X["total_Op"]).fillna(False),
           "uniq_Op <= total_Op")

    record("unique_exceeds_total_operands", (X["uniq_Opnd"] > X["total_Opnd"]).fillna(False),
           "uniq_Opnd <= total_Opnd")

    return checks


def inspect_one(spec: DatasetSpec) -> dict[str, object]:
    """Full factual inspection of a single dataset."""
    raw = load_raw_arff(spec.path)
    df = load_dataset(spec)
    X = df[list(CANONICAL_FEATURES)]
    y = df[TARGET_COLUMN]

    n_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())

    # Rows sharing an identical feature vector but carrying different labels.
    # These are unlearnable by any deterministic classifier and put an upper
    # bound on achievable accuracy, so they are quantified explicitly.
    grouped = df.groupby(list(CANONICAL_FEATURES), dropna=False)[TARGET_COLUMN]
    conflicting_groups = int((grouped.nunique() > 1).sum())
    conflicting_rows = int(grouped.transform("nunique").gt(1).sum())

    variances = X.var(numeric_only=True)
    constant = sorted(X.columns[X.nunique(dropna=False) <= 1])
    near_zero_variance = sorted(variances[variances < NZV_FLAG_THRESHOLD].index)

    # Duplicate columns: identical values in every row.
    duplicate_columns: list[list[str]] = []
    seen: dict[bytes, str] = {}
    for column in X.columns:
        key = pd.util.hash_pandas_object(X[column].fillna(-np.inf), index=False).values.tobytes()
        if key in seen:
            duplicate_columns.append([seen[key], column])
        else:
            seen[key] = column

    corr = X.corr(method="spearman", numeric_only=True)
    high_corr = [
        {"a": a, "b": b, "spearman_rho": round(float(corr.loc[a, b]), 4)}
        for i, a in enumerate(corr.columns)
        for b in corr.columns[i + 1:]
        if pd.notna(corr.loc[a, b]) and abs(corr.loc[a, b]) >= CORRELATION_FLAG_THRESHOLD
    ]

    n_positive = int(y.sum())
    n_negative = int(n_rows - n_positive)

    return {
        "name": spec.name,
        "role": spec.role,
        "source": spec.source,
        "url": spec.url,
        "lineage": spec.lineage,
        "sha256": spec.sha256,
        "notes": spec.notes,
        "citation": spec.citation,
        "raw_file": {
            "n_rows": int(len(raw)),
            "n_columns": int(raw.shape[1]),
            "columns": [str(c) for c in raw.columns],
            "target_column": spec.target_column or str(raw.columns[-1]),
            "raw_label_counts": raw_label_counts(spec),
            "label_mapping": (
                {v: 1 for v in spec.positive_values} | {v: 0 for v in spec.negative_values}
            ),
        },
        "canonical": {
            "n_rows": n_rows,
            "n_features": len(CANONICAL_FEATURES),
            "dtypes": sorted({str(t) for t in X.dtypes}),
            "n_missing_total": int(X.isna().sum().sum()),
            "rows_with_missing": int(X.isna().any(axis=1).sum()),
            "missing_by_feature": {
                c: int(v) for c, v in X.isna().sum().items() if v > 0
            },
            "n_infinite": int(np.isinf(X.to_numpy(dtype="float64", na_value=np.nan)).sum()),
            "duplicate_rows": duplicate_rows,
            "duplicate_rows_pct": round(100.0 * duplicate_rows / n_rows, 2),
            "distinct_rows": n_rows - duplicate_rows,
            "label_conflicting_groups": conflicting_groups,
            "label_conflicting_rows": conflicting_rows,
            "constant_features": constant,
            "near_zero_variance_features": near_zero_variance,
            "duplicate_column_pairs": duplicate_columns,
            "highly_correlated_pairs": high_corr,
        },
        "class_distribution": {
            "n_defective": n_positive,
            "n_non_defective": n_negative,
            "defective_rate": round(float(y.mean()), 6),
            "imbalance_ratio_neg_per_pos": (
                round(n_negative / n_positive, 2) if n_positive else None
            ),
            "majority_class_accuracy": round(float(max(n_positive, n_negative) / n_rows), 6),
        },
        "integrity_checks": integrity_checks(df, spec.name),
    }


def main() -> int:
    ensure_directories()

    LOGGER.info("Verifying raw data against MANIFEST.sha256 ...")
    verification = verify_manifest()
    if not verification:
        LOGGER.error("No manifest found. Run scripts/01_download_datasets.py first.")
        return 1
    bad = [f for f, ok in verification.items() if not ok]
    if bad:
        LOGGER.error("Checksum verification FAILED for: %s", ", ".join(bad))
        return 1
    LOGGER.info("All %d raw files verified.", len(verification))

    reports = [inspect_one(spec) for spec in ALL_DATASETS]
    by_name = {r["name"]: r for r in reports}

    # ---------------- overview table ----------------
    overview = pd.DataFrame([{
        "dataset": r["name"],
        "role": r["role"],
        "lineage": r["lineage"],
        "raw_cols": r["raw_file"]["n_columns"],
        "rows": r["canonical"]["n_rows"],
        "features": r["canonical"]["n_features"],
        "defective": r["class_distribution"]["n_defective"],
        "defective_pct": round(100 * r["class_distribution"]["defective_rate"], 2),
        "imbalance_ratio": r["class_distribution"]["imbalance_ratio_neg_per_pos"],
        "majority_acc": round(100 * r["class_distribution"]["majority_class_accuracy"], 2),
        "missing_cells": r["canonical"]["n_missing_total"],
        "infinite": r["canonical"]["n_infinite"],
        "dup_rows": r["canonical"]["duplicate_rows"],
        "dup_pct": r["canonical"]["duplicate_rows_pct"],
        "conflict_groups": r["canonical"]["label_conflicting_groups"],
        "conflict_rows": r["canonical"]["label_conflicting_rows"],
        "constant_feats": len(r["canonical"]["constant_features"]),
        "nzv_feats": len(r["canonical"]["near_zero_variance_features"]),
    } for r in reports])
    overview.to_csv(TABLES_DIR / "dataset_overview.csv", index=False)

    # ---------------- class distribution ----------------
    pd.DataFrame([{
        "dataset": r["name"],
        "role": r["role"],
        "raw_target_column": r["raw_file"]["target_column"],
        "raw_label_counts": json.dumps(r["raw_file"]["raw_label_counts"]),
        "label_mapping": json.dumps(r["raw_file"]["label_mapping"]),
        "n_non_defective_0": r["class_distribution"]["n_non_defective"],
        "n_defective_1": r["class_distribution"]["n_defective"],
        "defective_pct": round(100 * r["class_distribution"]["defective_rate"], 2),
    } for r in reports]).to_csv(TABLES_DIR / "class_distribution.csv", index=False)

    # ---------------- missing values ----------------
    missing_rows = [
        {"dataset": r["name"], "feature": feature, "n_missing": count,
         "pct": round(100 * count / r["canonical"]["n_rows"], 3)}
        for r in reports
        for feature, count in r["canonical"]["missing_by_feature"].items()
    ]
    pd.DataFrame(missing_rows or [{"dataset": "-", "feature": "-", "n_missing": 0, "pct": 0.0}]
                 ).to_csv(TABLES_DIR / "missing_values.csv", index=False)

    # ---------------- integrity checks ----------------
    pd.DataFrame([c for r in reports for c in r["integrity_checks"]]
                 ).to_csv(TABLES_DIR / "integrity_checks.csv", index=False)

    # ---------------- schema comparison (raw column names as shipped) ---------
    schema_rows = [{"dataset": r["name"], "position": i, "raw_column": c}
                   for r in reports for i, c in enumerate(r["raw_file"]["columns"])]
    pd.DataFrame(schema_rows).to_csv(TABLES_DIR / "schema_comparison.csv", index=False)

    # ---------------- per-dataset feature statistics --------------------------
    for spec in PRIMARY_DATASETS:
        df = load_dataset(spec)
        stats = df[list(CANONICAL_FEATURES)].describe(
            percentiles=[0.01, 0.25, 0.5, 0.75, 0.95, 0.99]).T
        stats["n_zero"] = (df[list(CANONICAL_FEATURES)] == 0).sum()
        stats["n_missing"] = df[list(CANONICAL_FEATURES)].isna().sum()
        stats["skew"] = df[list(CANONICAL_FEATURES)].skew()
        stats.to_csv(TABLES_DIR / f"feature_summary_{spec.name}.csv")

    # ---------------- machine-readable record --------------------------------
    (REPORTS_DIR / "dataset_inspection.json").write_text(
        json.dumps({"generated_at_utc": utc_timestamp(),
                    "correlation_flag_threshold": CORRELATION_FLAG_THRESHOLD,
                    "near_zero_variance_threshold": NZV_FLAG_THRESHOLD,
                    "datasets": by_name}, indent=2),
        encoding="utf-8")

    # ---------------- console summary ----------------------------------------
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        LOGGER.info("\n===== DATASET OVERVIEW =====\n%s", overview.to_string(index=False))

    LOGGER.info("Wrote tables -> %s", TABLES_DIR)
    LOGGER.info("Wrote inspection record -> %s", REPORTS_DIR / "dataset_inspection.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
