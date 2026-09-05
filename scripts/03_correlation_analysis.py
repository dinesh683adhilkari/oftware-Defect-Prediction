"""Phase 3: correlation structure and feature redundancy.

Choice of correlation measure
-----------------------------
**Spearman is the primary measure.** Every one of the 21 metrics is strongly
right-skewed (skewness 1.0-46.2, measured in the distribution analysis), and
several pairs are related monotonically but non-linearly *by construction* -
Halstead effort is volume x difficulty, and time is effort / 18. Pearson
measures linear association only, and is additionally pulled around by the
extreme values these distributions contain, so it would understate genuine
dependence. Spearman is invariant to any monotone transformation, which also
means these results stay valid whatever transformation Phase 4 chooses.

Pearson is computed alongside and written to the same table, so the choice can
be inspected rather than taken on trust.

Outputs
-------
reports/tables/correlation_summary.csv    every pair, both measures
reports/tables/feature_redundancy.csv     per-feature redundancy diagnostics
reports/figures/correlation_heatmap_<DATASET>.png
reports/figures/correlation_consistency.png

NO FEATURE IS REMOVED. High correlation among these metrics is expected rather
than faulty; feature selection is Phase 8, and must be fitted inside training
folds.

Usage
-----
    python scripts/03_correlation_analysis.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sdp import plotting as viz
from sdp.config import TABLES_DIR, ensure_directories
from sdp.datasets import PRIMARY_DATASETS, load_dataset
from sdp.eda import (
    CORRELATION_THRESHOLD,
    FEATURES,
    correlation_matrix,
    correlation_summary,
    duplicate_columns,
    feature_redundancy,
)
from sdp.logging_utils import get_logger

LOGGER = get_logger("sdp.eda.correlation", log_file="03_correlation_analysis.log")


def figure_correlation_heatmap(df: pd.DataFrame, name: str) -> None:
    """Spearman correlation matrix, diverging around zero."""
    corr = correlation_matrix(df, "spearman")
    fig, ax = plt.subplots(figsize=(9.2, 8.0))

    # Diverging map with a neutral midpoint: correlation has a meaningful zero,
    # and the scale is fixed to [-1, 1] so heatmaps are comparable across
    # datasets rather than each being auto-scaled to its own range.
    image = ax.imshow(corr.to_numpy(), cmap=viz.CORRELATION_CMAP, vmin=-1, vmax=1)

    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7.5)
    ax.grid(visible=False)

    values = corr.to_numpy()
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            value = values[i, j]
            if np.isnan(value):
                continue
            ax.text(j, i, f"{value:.2f}".replace("0.", "."), ha="center", va="center",
                    fontsize=5.2,
                    color="white" if abs(value) > 0.62 else viz.INK_PRIMARY)

    bar = fig.colorbar(image, ax=ax, fraction=0.042, pad=0.02)
    bar.set_label("Spearman rho", fontsize=8)
    bar.ax.tick_params(labelsize=7)

    ax.set_title(f"{name}: Spearman correlation among the 21 metrics", pad=10)
    viz.annotate_source(
        fig, "scripts/03_correlation_analysis.py  |  scale fixed to [-1, 1]; "
             "no feature removed")
    fig.tight_layout()
    viz.save(fig, f"correlation_heatmap_{name}")


def figure_correlation_consistency(summary: pd.DataFrame) -> None:
    """Are the same pairs redundant in every project?

    This matters for RQ5 and RQ6: a pair that is near-perfectly correlated in
    every dataset is a stable property of the metric suite, whereas one that is
    redundant in a single project is a property of that project.
    """
    flagged = summary[summary["flagged_high_correlation"]]
    if flagged.empty:
        LOGGER.warning("No pair reached |rho| >= %.2f; consistency figure skipped.",
                       CORRELATION_THRESHOLD)
        return

    counts = (flagged.groupby(["feature_a", "feature_b"])
              .agg(n_datasets=("dataset", "nunique"),
                   mean_rho=("spearman_rho", "mean"))
              .reset_index()
              .sort_values(["n_datasets", "mean_rho"], ascending=[False, False]))

    labels = [f"{a}  -  {b}" for a, b in zip(counts["feature_a"], counts["feature_b"],
                                             strict=True)]
    positions = range(len(labels))
    n_datasets = counts["n_datasets"].to_numpy()

    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.28 * len(labels) + 1.8)))
    # Colour carries the same value as the x-position here, so it is redundant
    # encoding rather than the sole channel: 5/5 pairs are the stable ones.
    colors = [viz.COLOR_DEFECTIVE if n == 5 else viz.COLOR_NON_DEFECTIVE
              for n in n_datasets]
    ax.barh(list(positions), n_datasets, color=colors,
            edgecolor=viz.SURFACE, linewidth=1.2)

    for i, (n, rho) in enumerate(zip(n_datasets, counts["mean_rho"], strict=True)):
        ax.text(n + 0.06, i, f"mean rho = {rho:.3f}", va="center", fontsize=7.5,
                color=viz.INK_SECONDARY)

    ax.set_yticks(list(positions), labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 6.6)
    ax.set_xticks(range(6))
    ax.set_xlabel("number of datasets in which |Spearman rho| >= "
                  f"{CORRELATION_THRESHOLD}")
    ax.grid(axis="y", visible=False)
    ax.set_title("Feature pairs flagged as near-redundant, and how consistently",
                 pad=10)
    viz.annotate_source(fig, "scripts/03_correlation_analysis.py  |  "
                             "orange = flagged in all five datasets")
    fig.tight_layout()
    viz.save(fig, "correlation_consistency")


def main() -> int:
    ensure_directories()
    viz.apply_style()

    frames = {spec.name: load_dataset(spec) for spec in PRIMARY_DATASETS}

    summary = pd.concat([correlation_summary(df, name) for name, df in frames.items()],
                        ignore_index=True)
    summary.to_csv(TABLES_DIR / "correlation_summary.csv", index=False)

    redundancy = pd.concat([feature_redundancy(df, name) for name, df in frames.items()],
                           ignore_index=True)
    redundancy.to_csv(TABLES_DIR / "feature_redundancy.csv", index=False)

    for name, df in frames.items():
        figure_correlation_heatmap(df, name)
    figure_correlation_consistency(summary)

    # --- console ------------------------------------------------------------
    flagged = summary[summary["flagged_high_correlation"]]
    LOGGER.info("Pairs with |Spearman rho| >= %.2f: %d of %d pair-observations "
                "(%d pairs per dataset x %d datasets)",
                CORRELATION_THRESHOLD, len(flagged), len(summary),
                len(summary) // len(frames), len(frames))

    LOGGER.info("\n===== FLAGGED PAIRS BY DATASET =====\n%s",
                flagged.groupby("dataset").size().to_string())

    stable = (flagged.groupby(["feature_a", "feature_b"])
              .agg(n_datasets=("dataset", "nunique"),
                   mean_rho=("spearman_rho", "mean"),
                   mean_pearson=("pearson_r", "mean"))
              .reset_index()
              .sort_values(["n_datasets", "mean_rho"], ascending=[False, False]))
    LOGGER.info("\n===== PAIRS FLAGGED IN ALL FIVE DATASETS =====\n%s",
                stable[stable["n_datasets"] == 5].round(4).to_string(index=False))

    LOGGER.info("\n===== SPEARMAN vs PEARSON: largest divergence =====\n%s",
                summary.assign(gap=(summary["spearman_rho"] - summary["pearson_r"]).abs())
                .nlargest(10, "gap")[["dataset", "feature_a", "feature_b",
                                      "spearman_rho", "pearson_r", "gap"]]
                .round(3).to_string(index=False))

    nzv = redundancy[redundancy["is_near_zero_variance"] | redundancy["is_constant"]]
    LOGGER.info("\n===== CONSTANT / NEAR-ZERO-VARIANCE FEATURES =====\n%s",
                nzv[["dataset", "feature", "variance", "is_constant",
                     "is_near_zero_variance", "pct_zero"]].round(4).to_string(index=False)
                if len(nzv) else "none in any primary dataset")

    for name, df in frames.items():
        pairs = duplicate_columns(df)
        LOGGER.info("Duplicate columns in %s: %s", name, pairs if pairs else "none")

    LOGGER.info("No feature was removed. Feature selection belongs to Phase 8.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
