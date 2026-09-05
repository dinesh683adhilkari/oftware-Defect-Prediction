"""Phase 3: integrity violations, missing values, and the raw vs D'' comparison.

Three investigations that share a theme - characterising anomalies precisely
enough to decide, later, whether they warrant action:

1. **Halstead identity violations.** ``n`` should equal ``total_Op +
   total_Opnd``. The question is whether the discrepancies are small and
   systematic (a recording or rounding convention) or large and arbitrary
   (corruption). These are very different problems and only one of them is a
   reason to distrust a row.
2. **PC1's ``loc = 0`` rows.** A module with no lines cannot exist. What the
   rest of those rows contain determines whether they are empty placeholder
   records or records whose ``loc`` field alone failed to populate.
3. **Raw vs D''.** How the published cleaning changes the modelled population.

Outputs
-------
reports/tables/integrity_analysis.csv
reports/tables/missing_value_analysis.csv
reports/tables/raw_vs_d2_comparison.csv
reports/tables/raw_vs_d2_features.csv
reports/figures/integrity_violations.png
reports/figures/missing_value_pattern.png
reports/figures/raw_vs_d2_comparison.png

Nothing is corrected, imputed or deleted.

Usage
-----
    python scripts/03_quality_analysis.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sdp import plotting as viz
from sdp.config import TABLES_DIR, TARGET_COLUMN, ensure_directories
from sdp.datasets import PRIMARY_DATASETS, load_dataset
from sdp.eda import (
    FEATURES,
    halstead_identity_analysis,
    missing_value_analysis,
    raw_vs_cleaned,
    raw_vs_cleaned_features,
    zero_loc_analysis,
)
from sdp.logging_utils import get_logger

LOGGER = get_logger("sdp.eda.quality", log_file="03_quality_analysis.log")

#: Primary dataset -> its Shepperd D'' counterpart. KC2 is absent by necessity:
#: it was never part of the NASA MDP release, so no cleaned variant exists.
D2_PAIRS = {"CM1": "CM1_D2", "JM1": "JM1_D2", "KC1": "KC1_D2", "PC1": "PC1_D2"}


def figure_integrity(frames: dict[str, pd.DataFrame]) -> None:
    """Halstead discrepancies, and the profile of PC1's loc = 0 rows."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # --- left: distribution of the discrepancy where it is non-zero -------
    names, offsets = [], []
    for name, df in frames.items():
        discrepancy = (df["n"] - (df["total_Op"] + df["total_Opnd"])).dropna()
        violating = discrepancy[discrepancy.abs() > 1e-6]
        if len(violating):
            names.append(name)
            offsets.append(violating.to_numpy())

    if names:
        parts = ax_left.violinplot(offsets, showextrema=False, widths=0.85)
        for body in parts["bodies"]:
            body.set_facecolor(viz.COLOR_NON_DEFECTIVE)
            body.set_alpha(0.45)
            body.set_edgecolor(viz.INK_SECONDARY)
        for i, values in enumerate(offsets, start=1):
            ax_left.scatter(np.full(len(values), i)
                            + np.linspace(-0.14, 0.14, len(values)),
                            values, s=7, color=viz.COLOR_DEFECTIVE, alpha=0.7,
                            edgecolors="none")
            ax_left.text(i, max(values) * 1.35 + 1,
                         f"n={len(values)}", ha="center", fontsize=7.5,
                         color=viz.INK_SECONDARY)
        ax_left.set_xticks(range(1, len(names) + 1), names)
    ax_left.axhline(0, color=viz.INK_SECONDARY, linewidth=0.9)
    ax_left.set_yscale("symlog", linthresh=1)
    ax_left.set_ylabel("n  -  (total_Op + total_Opnd)")
    ax_left.set_title("Halstead length discrepancy, violating rows only", pad=10)

    # --- right: PC1 loc = 0 rows against the rest of PC1 -------------------
    pc1 = frames["PC1"]
    mask = pc1["loc"] <= 0
    shown = ["lOCode", "lOComment", "lOBlank", "v(g)", "branchCount", "n", "v"]
    positions = np.arange(len(shown))
    width = 0.38

    ax_right.bar(positions - width / 2, pc1.loc[mask, shown].median(), width,
                 color=viz.COLOR_DEFECTIVE, edgecolor=viz.SURFACE, linewidth=1.2,
                 label=f"PC1 rows with loc = 0  (n={int(mask.sum())})")
    ax_right.bar(positions + width / 2, pc1.loc[~mask, shown].median(), width,
                 color=viz.COLOR_NON_DEFECTIVE, edgecolor=viz.SURFACE, linewidth=1.2,
                 label=f"all other PC1 rows  (n={int((~mask).sum())})")

    ax_right.set_xticks(positions, shown, rotation=30, fontsize=8)
    ax_right.set_ylabel("median value")
    ax_right.set_yscale("symlog", linthresh=1)
    ax_right.set_title("Are PC1's loc = 0 rows empty records?", pad=10)
    ax_right.legend(fontsize=8, loc="upper left")

    fig.suptitle("Definition-based integrity violations", fontsize=12,
                 fontweight="bold")
    viz.annotate_source(fig, "scripts/03_quality_analysis.py  |  "
                             "no value corrected or removed")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    viz.save(fig, "integrity_violations")


def figure_missing_pattern(missing: pd.DataFrame) -> None:
    """Which cells are missing, for every row that has any."""
    if missing.empty:
        LOGGER.info("No missing values anywhere; missingness figure skipped.")
        return

    matrix = np.zeros((len(missing), len(FEATURES)), dtype=float)
    for row, features in enumerate(missing["missing_features"]):
        for feature in [f.strip() for f in features.split(",")]:
            matrix[row, FEATURES.index(feature)] = 1.0

    fig, ax = plt.subplots(figsize=(11, 0.42 * len(missing) + 2.6))
    ax.imshow(matrix, aspect="auto", cmap=viz.SEQUENTIAL_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(missing)),
                  [f"{d} row {i}  (label={t})" for d, i, t in
                   zip(missing["dataset"], missing["row_index"],
                       missing[TARGET_COLUMN], strict=True)], fontsize=7.5)
    ax.grid(visible=False)
    ax.set_title("Missing-value pattern (dark = missing)", pad=10)
    viz.annotate_source(
        fig, "scripts/03_quality_analysis.py  |  identical column set in every "
             "affected row -> systematic, not scattered")
    fig.tight_layout()
    viz.save(fig, "missing_value_pattern")


def figure_raw_vs_d2(comparison: pd.DataFrame) -> None:
    """Four paired panels showing what the cleaning changes."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
    names = comparison["dataset"].tolist()
    positions = np.arange(len(names))
    width = 0.38

    panels = [
        ("rows", "raw_rows", "clean_rows", "rows", True, ",.0f"),
        ("defect rate (%)", "raw_defect_pct", "clean_defect_pct", "percent",
         False, ".1f"),
        ("exact duplicate rows", "raw_exact_duplicates", "clean_exact_duplicates",
         "rows", False, ",.0f"),
        ("conflicting-label groups", "raw_conflict_groups", "clean_conflict_groups",
         "groups", False, ",.0f"),
    ]

    for ax, (title, raw_column, clean_column, ylabel, log, fmt) in zip(
            axes, panels, strict=True):
        raw_values = comparison[raw_column].to_numpy(dtype=float)
        clean_values = comparison[clean_column].to_numpy(dtype=float)
        ax.bar(positions - width / 2, raw_values, width, color=viz.COLOR_NON_DEFECTIVE,
               edgecolor=viz.SURFACE, linewidth=1.2, label="raw (primary)")
        ax.bar(positions + width / 2, clean_values, width, color=viz.COLOR_DEFECTIVE,
               edgecolor=viz.SURFACE, linewidth=1.2, label="Shepperd D''")
        for xs, values in ((positions - width / 2, raw_values),
                           (positions + width / 2, clean_values)):
            for x, value in zip(xs, values, strict=True):
                ax.text(x, value, format(value, fmt), ha="center", va="bottom",
                        fontsize=6.5, color=viz.INK_SECONDARY)
        if log:
            ax.set_yscale("log")
        ax.set_xticks(positions, names, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9.5)
        ax.margins(y=0.20)

    # Figure-level legend: an in-axes legend collided with JM1's bar label.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.925))
    fig.suptitle("Raw datasets vs the Shepperd D'' cleaned variants "
                 "(KC2 has no counterpart)", fontsize=12, fontweight="bold")
    viz.annotate_source(
        fig, "scripts/03_quality_analysis.py  |  a difference, not a verdict: "
             "the cleaning also changes the population being modelled")
    fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    viz.save(fig, "raw_vs_d2_comparison")


def main() -> int:
    ensure_directories()
    viz.apply_style()

    frames = {spec.name: load_dataset(spec) for spec in PRIMARY_DATASETS}

    # --- integrity ---------------------------------------------------------
    integrity = pd.DataFrame([
        {**halstead_identity_analysis(df, name),
         **{k: v for k, v in zero_loc_analysis(df, name).items()
            if k not in ("dataset", "n_rows")}}
        for name, df in frames.items()
    ])
    integrity.to_csv(TABLES_DIR / "integrity_analysis.csv", index=False)

    # --- missing values ----------------------------------------------------
    missing = pd.concat([missing_value_analysis(df, name)
                         for name, df in frames.items()], ignore_index=True)
    missing.to_csv(TABLES_DIR / "missing_value_analysis.csv", index=False)

    # --- raw vs D'' --------------------------------------------------------
    comparison, feature_comparison = [], []
    for raw_name, clean_name in D2_PAIRS.items():
        clean = load_dataset(clean_name)
        comparison.append(raw_vs_cleaned(frames[raw_name], clean, raw_name))
        feature_comparison.append(
            raw_vs_cleaned_features(frames[raw_name], clean, raw_name))
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(TABLES_DIR / "raw_vs_d2_comparison.csv", index=False)
    features_table = pd.concat(feature_comparison, ignore_index=True)
    features_table.to_csv(TABLES_DIR / "raw_vs_d2_features.csv", index=False)

    figure_integrity(frames)
    figure_missing_pattern(missing)
    figure_raw_vs_d2(comparison)

    # --- console ------------------------------------------------------------
    LOGGER.info("\n===== HALSTEAD IDENTITY VIOLATIONS =====\n%s", integrity[[
        "dataset", "n_violations", "pct_violations", "pct_rows_with_fractional_n",
        "abs_discrepancy_median", "abs_discrepancy_max", "pct_violations_abs_le_1",
        "n_positive_discrepancy", "n_negative_discrepancy"]].round(3).to_string(index=False))

    LOGGER.info("\n===== MOST COMMON DISCREPANCY VALUES =====\n%s",
                integrity[["dataset", "most_common_discrepancies"]].to_string(index=False))

    zero_loc = integrity[integrity["n_loc_zero"] > 0]
    LOGGER.info("\n===== ROWS WITH loc = 0 =====\n%s",
                zero_loc[["dataset", "n_loc_zero", "pct_loc_zero",
                          "n_all_metrics_zero", "n_some_metric_nonzero",
                          "n_distinct_rows_among_loc_zero",
                          "defect_pct_among_loc_zero", "defect_pct_overall",
                          "median_lOCode_among_loc_zero", "median_v_among_loc_zero",
                          "max_v_among_loc_zero"]].round(2).to_string(index=False)
                if len(zero_loc) else "none")

    LOGGER.info("\n===== ROWS WITH MISSING VALUES =====\n%s",
                missing[["dataset", "row_index", "n_missing", "missing_features",
                         TARGET_COLUMN, "loc", "v(g)", "n", "v"]].to_string(index=False)
                if len(missing) else "none")

    LOGGER.info("\n===== RAW vs D'' =====\n%s", comparison[[
        "dataset", "raw_rows", "clean_rows", "pct_rows_removed",
        "raw_defect_pct", "clean_defect_pct", "defect_pct_change",
        "raw_imbalance_ratio", "clean_imbalance_ratio",
        "raw_majority_accuracy", "clean_majority_accuracy"]].round(2).to_string(index=False))

    biggest = features_table.assign(shift=features_table["median_pct_change"].abs())
    LOGGER.info("\n===== LARGEST MEDIAN SHIFTS UNDER CLEANING =====\n%s",
                biggest.nlargest(10, "shift")[
                    ["dataset", "feature", "raw_median", "clean_median",
                     "median_pct_change", "raw_skewness", "clean_skewness"]]
                .round(2).to_string(index=False))

    LOGGER.info("Nothing was corrected, imputed or deleted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
