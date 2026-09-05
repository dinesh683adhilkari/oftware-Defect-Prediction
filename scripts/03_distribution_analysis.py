"""Phase 3: feature distributions, skewness and descriptive outlier analysis.

Outputs
-------
reports/tables/feature_summary.csv
reports/tables/skewness_outliers.csv
reports/figures/feature_distributions_<DATASET>.png
reports/figures/class_conditional_<DATASET>.png
reports/figures/boxplots_by_dataset.png
reports/figures/skewness_and_outliers.png

No transformation is applied to any value. Where an axis is logarithmic that is
a property of the *axis*, chosen so a heavily right-skewed distribution is
legible; the underlying data is untouched. Nothing is log-transformed, winsorised
or trimmed - whether to transform is a Phase 4 modelling decision, and several of
the models in this study (trees, forests, boosting) are invariant to monotone
transformations anyway.

Usage
-----
    python scripts/03_distribution_analysis.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sdp import plotting as viz
from sdp.config import TABLES_DIR, TARGET_COLUMN, ensure_directories
from sdp.datasets import PRIMARY_DATASETS, load_dataset
from sdp.eda import FEATURES, IQR_OUTLIER_MULTIPLIER, feature_summary, skewness_outliers
from sdp.logging_utils import get_logger

LOGGER = get_logger("sdp.eda.distributions", log_file="03_distribution_analysis.log")

GRID_ROWS, GRID_COLS = 3, 7   # 21 features


def _grid(title: str, subtitle: str) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(GRID_ROWS, GRID_COLS, figsize=(16, 7.6))
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    fig.text(0.5, 0.955, subtitle, ha="center", fontsize=8.5, color=viz.INK_SECONDARY)
    return fig, axes.ravel()


def figure_feature_distributions(df: pd.DataFrame, name: str) -> None:
    """One histogram per metric. Single series, so the title carries identity."""
    fig, axes = _grid(
        f"{name}: distribution of the 21 module metrics",
        "counts on a log scale; no transformation applied to the data",
    )
    for ax, feature in zip(axes, FEATURES, strict=True):
        values = df[feature].dropna()
        ax.hist(values, bins=40, color=viz.COLOR_NON_DEFECTIVE,
                edgecolor=viz.SURFACE, linewidth=0.3)
        ax.set_yscale("log")
        ax.set_title(feature, fontsize=8.5)
        ax.tick_params(labelsize=6.5)
        median = float(values.median())
        ax.axvline(median, color=viz.COLOR_DEFECTIVE, linewidth=1.2, linestyle="--")
        ax.text(0.97, 0.92, f"med {median:g}", transform=ax.transAxes, ha="right",
                fontsize=6.5, color=viz.COLOR_DEFECTIVE)

    viz.annotate_source(fig, "scripts/03_distribution_analysis.py  |  "
                             "dashed line = median")
    fig.tight_layout(rect=(0, 0.01, 1, 0.945))
    viz.save(fig, f"feature_distributions_{name}")


def figure_class_conditional(df: pd.DataFrame, name: str) -> None:
    """Metric distributions split by class, as density so the classes compare.

    Raw counts would be useless here: the non-defective class outnumbers the
    defective class by 4:1 to 13:1, so a count histogram would show only the
    imbalance. Each class is normalised to its own density instead.
    """
    fig, axes = _grid(
        f"{name}: metric distributions by class",
        "each class normalised to its own density, so shapes are comparable "
        "despite the imbalance",
    )
    for ax, feature in zip(axes, FEATURES, strict=True):
        subset = df[[feature, TARGET_COLUMN]].dropna()
        values = subset[feature]
        # Shared bin edges, otherwise the two densities are not comparable.
        upper = float(values.quantile(0.99))
        lower = float(values.min())
        if upper <= lower:
            upper = lower + 1.0
        bins = np.linspace(lower, upper, 30)
        for label in (0, 1):
            ax.hist(subset.loc[subset[TARGET_COLUMN] == label, feature],
                    bins=bins, density=True, histtype="step", linewidth=1.6,
                    color=viz.CLASS_COLORS[label], label=viz.CLASS_LABELS[label])
        ax.set_title(feature, fontsize=8.5)
        ax.tick_params(labelsize=6.5)
        ax.set_yticks([])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.955))
    viz.annotate_source(fig, "scripts/03_distribution_analysis.py  |  "
                             "x-axis clipped at the 99th percentile for legibility")
    fig.tight_layout(rect=(0, 0.01, 1, 0.925))
    viz.save(fig, f"class_conditional_{name}")


def figure_boxplots(frames: dict[str, pd.DataFrame]) -> None:
    """Per-metric boxplots across all five datasets, for cross-dataset comparison."""
    fig, axes = plt.subplots(GRID_ROWS, GRID_COLS, figsize=(16, 8.4))
    axes = axes.ravel()
    names = list(frames)

    for ax, feature in zip(axes, FEATURES, strict=True):
        data = [frames[n][feature].dropna().to_numpy() for n in names]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6,
                        flierprops={"marker": ".", "markersize": 2,
                                    "markerfacecolor": viz.INK_MUTED,
                                    "markeredgecolor": "none", "alpha": 0.45},
                        medianprops={"color": viz.COLOR_DEFECTIVE, "linewidth": 1.4},
                        whiskerprops={"color": viz.INK_SECONDARY, "linewidth": 0.8},
                        capprops={"color": viz.INK_SECONDARY, "linewidth": 0.8})
        for patch in bp["boxes"]:
            patch.set_facecolor(viz.COLOR_NON_DEFECTIVE)
            patch.set_alpha(0.55)
            patch.set_edgecolor(viz.INK_SECONDARY)
            patch.set_linewidth(0.7)
        # symlog, not log: several metrics legitimately contain zeros.
        ax.set_yscale("symlog", linthresh=1)
        ax.set_title(feature, fontsize=8.5)
        ax.set_xticks(range(1, len(names) + 1), names, rotation=45, fontsize=6.5)
        ax.tick_params(axis="y", labelsize=6.5)

    fig.suptitle("Metric distributions by dataset (Tukey boxplots, symlog scale)",
                 fontsize=12, fontweight="bold", y=0.995)
    fig.text(0.5, 0.955,
             f"whiskers at {IQR_OUTLIER_MULTIPLIER} x IQR; points beyond are "
             "statistically extreme, NOT identified as errors",
             ha="center", fontsize=8.5, color=viz.INK_SECONDARY)
    viz.annotate_source(fig, "scripts/03_distribution_analysis.py  |  "
                             "no observation removed")
    fig.tight_layout(rect=(0, 0.01, 1, 0.945))
    viz.save(fig, "boxplots_by_dataset")


def _heatmap(ax, matrix: pd.DataFrame, cmap, title: str, fmt: str) -> None:
    image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(matrix.index)), matrix.index, fontsize=8)
    ax.set_title(title, fontsize=10, pad=8)
    ax.grid(visible=False)
    values = matrix.to_numpy()
    midpoint = np.nanmin(values) + 0.55 * (np.nanmax(values) - np.nanmin(values))
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, format(values[i, j], fmt), ha="center", va="center",
                    fontsize=5.6,
                    color="white" if values[i, j] > midpoint else viz.INK_PRIMARY)
    return image


def figure_skewness_and_outliers(skew_table: pd.DataFrame) -> None:
    """Two sequential heatmaps: skewness, and share of rows beyond the Tukey fence."""
    skew_matrix = skew_table.pivot(index="dataset", columns="feature",
                                   values="skewness")[FEATURES]
    outlier_matrix = skew_table.pivot(index="dataset", columns="feature",
                                      values="pct_outliers")[FEATURES]

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(13, 6.4))
    image_top = _heatmap(ax_top, skew_matrix, viz.SEQUENTIAL_CMAP,
                         "Skewness (all values positive: every metric is right-skewed)",
                         ".1f")
    fig.colorbar(image_top, ax=ax_top, pad=0.01, fraction=0.03).ax.tick_params(labelsize=7)

    image_bottom = _heatmap(ax_bottom, outlier_matrix, viz.SEQUENTIAL_CMAP,
                            f"Percent of rows outside the {IQR_OUTLIER_MULTIPLIER} x IQR "
                            "fence (descriptive only - nothing removed)", ".1f")
    fig.colorbar(image_bottom, ax=ax_bottom, pad=0.01,
                 fraction=0.03).ax.tick_params(labelsize=7)

    fig.suptitle("Skewness and extreme-value structure", fontsize=12, fontweight="bold")
    viz.annotate_source(fig, "scripts/03_distribution_analysis.py")
    fig.tight_layout(rect=(0, 0.01, 1, 0.96))
    viz.save(fig, "skewness_and_outliers")


def main() -> int:
    ensure_directories()
    viz.apply_style()

    frames = {spec.name: load_dataset(spec) for spec in PRIMARY_DATASETS}

    summary = pd.concat([feature_summary(df, name) for name, df in frames.items()],
                        ignore_index=True)
    summary.to_csv(TABLES_DIR / "feature_summary.csv", index=False)

    skew_table = pd.concat([skewness_outliers(df, name) for name, df in frames.items()],
                           ignore_index=True)
    skew_table.to_csv(TABLES_DIR / "skewness_outliers.csv", index=False)

    for name, df in frames.items():
        figure_feature_distributions(df, name)
        figure_class_conditional(df, name)
    figure_boxplots(frames)
    figure_skewness_and_outliers(skew_table)

    # --- console ------------------------------------------------------------
    LOGGER.info("\n===== SKEWNESS: 10 most right-skewed (dataset, feature) =====\n%s",
                skew_table.nlargest(10, "skewness")[
                    ["dataset", "feature", "skewness", "q1", "median", "q3", "iqr",
                     "n_outliers", "pct_outliers"]].round(3).to_string(index=False))

    LOGGER.info("\n===== SKEWNESS SUMMARY PER DATASET =====\n%s",
                skew_table.groupby("dataset")["skewness"].agg(
                    ["min", "median", "max"]).round(2).to_string())

    LOGGER.info("\n===== OUTLIER RATE PER DATASET (%% of rows beyond 1.5 x IQR) =====\n%s",
                skew_table.groupby("dataset")["pct_outliers"].agg(
                    ["min", "median", "max"]).round(2).to_string())

    zero_heavy = summary[summary["pct_zero"] >= 50][
        ["dataset", "feature", "pct_zero", "median", "mean", "max"]]
    LOGGER.info("\n===== ZERO-INFLATED FEATURES (>= 50%% zeros) =====\n%s",
                zero_heavy.round(2).to_string(index=False) if len(zero_heavy)
                else "none")

    divergence = summary[summary["mean_over_median"].notna()].nlargest(
        8, "mean_over_median")[["dataset", "feature", "mean", "median",
                                "mean_over_median", "skewness"]]
    LOGGER.info("\n===== LARGEST MEAN/MEDIAN DIVERGENCE =====\n%s",
                divergence.round(2).to_string(index=False))

    LOGGER.info("Wrote feature_summary.csv, skewness_outliers.csv and %d figures.",
                2 * len(frames) + 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
