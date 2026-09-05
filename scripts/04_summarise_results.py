"""Phase 4: summarise the cross-validation grid.

Reads ``experiments/results/model_results.csv`` and produces the comparison
tables and figures. Purely a reader - it runs no model and changes no data.

Outputs
-------
reports/tables/phase4_model_comparison.csv   dataset x model, primary metric
reports/tables/phase4_policy_effect.csv      sensitivity minus primary, per cell
reports/tables/phase4_model_ranking.csv      mean rank across datasets
reports/figures/phase4_model_comparison.png
reports/figures/phase4_policy_effect.png
reports/figures/phase4_metric_disagreement.png

Reading the numbers
-------------------
Average precision has no fixed no-skill baseline: a random ranker scores roughly
the positive-class prevalence, which varies from 0.069 (PC1) to 0.205 (KC2). Every
table and figure therefore shows AP against its dataset's baseline, or as a lift
over it. Comparing raw AP across datasets without that reference is meaningless.

Usage
-----
    python scripts/04_summarise_results.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sdp import plotting as viz
from sdp.config import MODEL_RESULTS_CSV, TABLES_DIR, ensure_directories
from sdp.experiment import validate_results_frame
from sdp.logging_utils import get_logger
from sdp.models import MODEL_ORDER
from sdp.policy import DUPLICATE_POLICY_PRIMARY, DUPLICATE_POLICY_SENSITIVITY

LOGGER = get_logger("sdp.phase4.summary", log_file="04_summarise_results.log")

PRIMARY = "cv_average_precision_mean"


def load_results() -> pd.DataFrame:
    frame = pd.read_csv(MODEL_RESULTS_CSV)
    validate_results_frame(frame)
    frame["model"] = pd.Categorical(frame["model"], categories=list(MODEL_ORDER),
                                    ordered=True)
    return frame.sort_values(["dataset", "duplicate_policy", "model"])


def figure_model_comparison(frame: pd.DataFrame) -> None:
    """One panel per dataset: AP by model, against that dataset's AP baseline."""
    primary = frame[frame["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY]
    datasets = sorted(primary["dataset"].unique())

    fig, axes = plt.subplots(1, len(datasets), figsize=(16, 4.6), sharey=True)
    for ax, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        subset = primary[primary["dataset"] == dataset].sort_values("model")
        models = subset["model"].astype(str).tolist()
        values = subset[PRIMARY].to_numpy()
        errors = subset["cv_average_precision_std"].to_numpy()
        baseline = float(subset["cv_ap_baseline_mean"].iloc[0])

        positions = np.arange(len(models))
        ax.barh(positions, values, xerr=errors, color=viz.COLOR_NON_DEFECTIVE,
                edgecolor=viz.SURFACE, linewidth=1.2,
                error_kw={"ecolor": viz.INK_MUTED, "elinewidth": 0.9, "capsize": 2})
        ax.axvline(baseline, color=viz.COLOR_DEFECTIVE, linewidth=1.6,
                   linestyle="--")
        ax.text(baseline, len(models) - 0.4, f" no-skill {baseline:.3f}",
                color=viz.COLOR_DEFECTIVE, fontsize=7, va="top")

        ax.set_yticks(positions, models, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(dataset, fontsize=10)
        ax.set_xlabel("CV average precision")
        ax.grid(axis="y", visible=False)

    fig.suptitle("Phase 4: model comparison on the primary track "
                 "(5-fold CV on the training portion; test set sealed)",
                 fontsize=12, fontweight="bold")
    viz.annotate_source(
        fig, "scripts/04_summarise_results.py  |  error bars = SD across folds; "
             "dashed line = a random ranker's expected AP for that dataset")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    viz.save(fig, "phase4_model_comparison")


def figure_policy_effect(effect: pd.DataFrame) -> None:
    """Heatmap of AP change when exact duplicates are removed."""
    matrix = effect.pivot(index="model", columns="dataset", values="delta_lift")
    matrix = matrix.reindex([m for m in MODEL_ORDER if m in matrix.index])

    limit = float(np.nanmax(np.abs(matrix.to_numpy()))) or 0.01
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    image = ax.imshow(matrix.to_numpy(), cmap=viz.CORRELATION_CMAP,
                      vmin=-limit, vmax=limit, aspect="auto")

    ax.set_xticks(range(len(matrix.columns)), matrix.columns, fontsize=8.5)
    ax.set_yticks(range(len(matrix.index)), matrix.index, fontsize=8.5)
    ax.grid(visible=False)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.to_numpy()[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:+.2f}", ha="center", va="center",
                        fontsize=7,
                        color="white" if abs(value) > 0.55 * limit
                        else viz.INK_PRIMARY)

    bar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.02)
    bar.set_label("AP lift: sensitivity - primary", fontsize=8)
    bar.ax.tick_params(labelsize=7)

    ax.set_title("Effect of removing exact duplicates on ranking skill "
                 "(AP lift normalises away the prevalence shift)",
                 fontsize=10, pad=10)
    viz.annotate_source(
        fig, "scripts/04_summarise_results.py  |  negative = de-duplication LOWERS "
             "the score, i.e. the primary-track number was duplicate-inflated")
    fig.tight_layout()
    viz.save(fig, "phase4_policy_effect")


def figure_metric_disagreement(frame: pd.DataFrame) -> None:
    """Accuracy against AP lift - the argument of the study, in one panel."""
    primary = frame[(frame["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY)]
    fig, ax = plt.subplots(figsize=(7.8, 5.2))

    for dataset, color in zip(sorted(primary["dataset"].unique()),
                              ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                               "#e87ba4"), strict=False):
        subset = primary[primary["dataset"] == dataset]
        ax.scatter(subset["cv_accuracy_mean"], subset["cv_ap_lift_mean"],
                   s=48, color=color, label=dataset, edgecolors=viz.SURFACE,
                   linewidths=1.2, zorder=3)
        for _, row in subset.iterrows():
            if row["model"] in ("majority", "random_forest"):
                ax.annotate(f"{row['model']}", (row["cv_accuracy_mean"],
                                                row["cv_ap_lift_mean"]),
                            fontsize=6.5, color=viz.INK_SECONDARY,
                            xytext=(4, 4), textcoords="offset points")

    ax.axhline(1.0, color=viz.INK_MUTED, linestyle=":", linewidth=1.2)
    ax.text(ax.get_xlim()[0], 1.03, " AP lift = 1.0: no better than guessing",
            fontsize=7.5, color=viz.INK_SECONDARY)
    ax.set_xlabel("CV accuracy")
    ax.set_ylabel("CV average-precision lift over the no-skill baseline")
    ax.set_title("Why accuracy cannot rank these models", pad=10)
    ax.legend(title="dataset", fontsize=8, title_fontsize=8)
    viz.annotate_source(
        fig, "scripts/04_summarise_results.py  |  the majority baseline sits at "
             "the far right on accuracy and at the floor on AP lift")
    fig.tight_layout()
    viz.save(fig, "phase4_metric_disagreement")


def main() -> int:
    ensure_directories()
    viz.apply_style()

    frame = load_results()
    LOGGER.info("Loaded %d result rows covering %d datasets x %d policies x %d models",
                len(frame), frame["dataset"].nunique(),
                frame["duplicate_policy"].nunique(), frame["model"].nunique())

    failures = frame[frame["status"] != "ok"]
    if len(failures):
        LOGGER.error("%d configurations FAILED:\n%s", len(failures),
                     failures[["dataset", "duplicate_policy", "model", "error"]]
                     .to_string(index=False))

    # --- model comparison, primary track ----------------------------------
    comparison = frame.pivot_table(
        index="model", columns=["duplicate_policy", "dataset"],
        values=PRIMARY, observed=True)
    comparison.to_csv(TABLES_DIR / "phase4_model_comparison.csv")

    primary = frame[frame["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY]
    sensitivity = frame[frame["duplicate_policy"] == DUPLICATE_POLICY_SENSITIVITY]

    # --- policy effect ------------------------------------------------------
    merged = primary.merge(
        sensitivity, on=["dataset", "model"], suffixes=("_primary", "_sens"))
    effect = pd.DataFrame({
        "dataset": merged["dataset"],
        "model": merged["model"].astype(str),
        "ap_primary": merged[f"{PRIMARY}_primary"],
        "ap_sensitivity": merged[f"{PRIMARY}_sens"],
        "delta_ap": merged[f"{PRIMARY}_sens"] - merged[f"{PRIMARY}_primary"],
        "ap_lift_primary": merged["cv_ap_lift_mean_primary"],
        "ap_lift_sensitivity": merged["cv_ap_lift_mean_sens"],
        # The headline measure of duplication bias. Raw delta_ap is NOT usable
        # for this: de-duplication raises the positive-class prevalence, and AP's
        # no-skill baseline IS the prevalence, so delta_ap mixes the leakage
        # effect with a baseline shift. The majority classifier proves the point
        # - it learns nothing, yet its delta_ap is positive on all five datasets
        # purely because prevalence rose. Lift divides AP by its own baseline, so
        # the majority row is exactly 0.000 everywhere and what remains is the
        # change in genuine ranking skill.
        "delta_lift": (merged["cv_ap_lift_mean_sens"]
                       - merged["cv_ap_lift_mean_primary"]),
        "f1_primary": merged["cv_f1_mean_primary"],
        "f1_sensitivity": merged["cv_f1_mean_sens"],
        "recall_primary": merged["cv_recall_mean_primary"],
        "recall_sensitivity": merged["cv_recall_mean_sens"],
        "mcc_primary": merged["cv_mcc_mean_primary"],
        "mcc_sensitivity": merged["cv_mcc_mean_sens"],
    })
    effect.to_csv(TABLES_DIR / "phase4_policy_effect.csv", index=False)

    # --- ranking across datasets (primary track) ---------------------------
    ranks = (primary.pivot_table(index="model", columns="dataset",
                                 values=PRIMARY, observed=True)
             .rank(ascending=False, axis=0))
    ranking = pd.DataFrame({
        "mean_rank": ranks.mean(axis=1),
        "best_on_n_datasets": (ranks == 1).sum(axis=1),
        "mean_ap": primary.groupby("model", observed=True)[PRIMARY].mean(),
        "mean_ap_lift": primary.groupby("model", observed=True)[
            "cv_ap_lift_mean"].mean(),
        "mean_f1": primary.groupby("model", observed=True)["cv_f1_mean"].mean(),
        "mean_recall": primary.groupby("model", observed=True)["cv_recall_mean"].mean(),
        "mean_mcc": primary.groupby("model", observed=True)["cv_mcc_mean"].mean(),
        "mean_accuracy": primary.groupby("model", observed=True)[
            "cv_accuracy_mean"].mean(),
        "mean_fit_seconds": primary.groupby("model", observed=True)[
            "fit_time_sec"].mean(),
    }).sort_values("mean_rank")
    ranking.to_csv(TABLES_DIR / "phase4_model_ranking.csv")

    figure_model_comparison(frame)
    figure_policy_effect(effect)
    figure_metric_disagreement(frame)

    # --- console ------------------------------------------------------------
    LOGGER.info("\n===== PRIMARY TRACK: CV average precision by dataset =====\n%s",
                primary.pivot_table(index="model", columns="dataset",
                                    values=PRIMARY, observed=True).round(4).to_string())

    LOGGER.info("\n===== AP no-skill baseline per dataset =====\n%s",
                primary.groupby("dataset")["cv_ap_baseline_mean"].first()
                .round(4).to_string())

    LOGGER.info("\n===== MODEL RANKING (primary track) =====\n%s",
                ranking.round(4).to_string())

    LOGGER.info(
        "\n===== DUPLICATION BIAS: change in AP LIFT when exact "
        "duplicates are removed =====\n%s",
        effect.pivot(index="model", columns="dataset", values="delta_lift")
        .reindex(list(MODEL_ORDER)).round(3).to_string())

    LOGGER.info(
        "The majority row must be exactly 0.000: it learns nothing, so any "
        "apparent change is the prevalence shift, which lift removes.")

    LOGGER.info(
        "\n===== DUPLICATION BIAS BY DATASET (baseline excluded) =====\n%s",
        effect[effect["model"] != "majority"].groupby("dataset")["delta_lift"]
        .agg(["mean", "min", "max"]).round(3).to_string())

    LOGGER.info(
        "\n===== RAW delta AP (secondary; confounded by the prevalence "
        "shift, retained for completeness) =====\n%s",
        effect.pivot(index="model", columns="dataset", values="delta_ap")
        .reindex(list(MODEL_ORDER)).round(4).to_string())

    LOGGER.info("Wrote 3 tables and 3 figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
