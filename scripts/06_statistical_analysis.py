"""Phase 6: balancing effects and the frozen statistical comparison (Decision 10).

Reads the Phase 6 results table and the persisted out-of-fold predictions. Trains
no model and changes no data.

Outputs
-------
reports/tables/phase6_strategy_effects.csv        AP / AP-lift / deltas per cell
reports/tables/phase6_statistical_comparisons.csv the 250 primary contrasts
reports/tables/phase6_model_summary.csv
reports/tables/phase6_dataset_summary.csv
reports/tables/phase6_sensitivity_summary.csv
reports/figures/phase6_*.png

Frozen design (Decision 10)
---------------------------
* Primary estimand: delta AP = AP(strategy) - AP(none), paired on the SAME
  out-of-fold observations.
* 10 families = dataset x duplicate_policy; Holm within each, m = 25 performed.
* Cluster bootstrap (feature-identical groups) is the PRIMARY interval; the
  module-level bootstrap is secondary.
* 2000 resamples, 95% intervals, seed 42.
* No BH-FDR. No practical-significance cutoff.
* The five threshold policies are operating policies, not confirmatory
  hypotheses, and do not enter the multiplicity count.

delta AP-lift is derived, not separately bootstrapped
-----------------------------------------------------
Within a (dataset, duplicate policy) the out-of-fold rows and labels are
identical across strategies, so the prevalence is identical and
delta-lift = delta-AP / prevalence exactly. The lift interval is therefore the
AP interval rescaled - it is a change of units, not independent evidence.
"""

from __future__ import annotations

import argparse
import itertools
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sdp import plotting as viz
from sdp.config import BOOTSTRAP_N_RESAMPLES, RANDOM_SEED, TABLES_DIR, ensure_directories
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import read_oof
from sdp.logging_utils import get_logger
from sdp.models import MODEL_ORDER
from sdp.policy import (
    BALANCING_NONE,
    BALANCING_STRATEGIES,
    DUPLICATE_POLICIES,
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
    PRACTICAL_SIGNIFICANCE_THRESHOLD,
    PRE_DECLARED_BALANCING_CONTRASTS,
    class_weight_applicable,
)
from sdp.splits import make_split
from sdp.statistics import (
    _cluster_key,
    average_precision_from_oof,
    holm_adjust,
    paired_bootstrap_difference,
)

LOGGER = get_logger("sdp.phase6.stats", log_file="06_statistical_analysis.log")

DATASETS = ["CM1", "JM1", "KC1", "KC2", "PC1"]
PARTIAL = TABLES_DIR / "phase6_statistical_comparisons.partial.csv"
BATCH_SIZE = 12

#: Colour per balancing strategy. Validated categorical slots 1-4 would put
#: yellow beside orange under the all-pairs rule, so the fourth series uses the
#: violet slot instead; every figure also carries a legend and axis labels, so
#: identity never rests on colour alone.
STRATEGY_COLORS = {
    "none": viz.INK_MUTED,
    "class_weight": "#2a78d6",
    "random_oversample": "#eb6834",
    "smote": "#1baf7a",
}


def cluster_ids_for(dataset: str, duplicate_policy: str,
                    oof: pd.DataFrame) -> np.ndarray:
    """Feature-identical group id per out-of-fold row, in OOF row order."""
    split = make_split(dataset, duplicate_policy, seed=RANDOM_SEED)
    keys = _cluster_key(split.X_train[list(CANONICAL_FEATURES)])
    return keys[oof["row_index"].to_numpy()]


# ---------------------------------------------------------------------------
# 1. Per-cell descriptive effects
# ---------------------------------------------------------------------------
def strategy_effects() -> pd.DataFrame:
    """AP, AP-lift and deltas versus `none` for every fitted cell."""
    rows = []
    for dataset, policy, model in itertools.product(DATASETS, DUPLICATE_POLICIES,
                                                    MODEL_ORDER):
        base = read_oof(dataset, policy, model, BALANCING_NONE)
        prevalence = float(base["y_true"].mean())
        base_ap = average_precision_from_oof(base)
        for strategy in BALANCING_STRATEGIES:
            if strategy == "class_weight" and not class_weight_applicable(model):
                rows.append({
                    "dataset": dataset, "duplicate_policy": policy,
                    "model": model, "balancing": strategy,
                    "status": "not_applicable", "prevalence": prevalence,
                    "ap": np.nan, "ap_lift": np.nan,
                    "delta_ap": np.nan, "delta_ap_lift": np.nan,
                    "relative_delta_ap": np.nan})
                continue
            oof = read_oof(dataset, policy, model, strategy)
            ap = average_precision_from_oof(oof)
            rows.append({
                "dataset": dataset, "duplicate_policy": policy,
                "model": model, "balancing": strategy, "status": "ok",
                "prevalence": prevalence,
                "ap": ap, "ap_lift": ap / prevalence if prevalence else np.nan,
                "delta_ap": ap - base_ap,
                "delta_ap_lift": (ap - base_ap) / prevalence if prevalence else np.nan,
                # Proportional change, an interpretable scale-free effect size.
                "relative_delta_ap": ((ap - base_ap) / base_ap) if base_ap else np.nan,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. The 250 primary contrasts
# ---------------------------------------------------------------------------
def _contrast(dataset: str, policy: str, model: str, strategy: str) -> dict:
    """One paired contrast: strategy vs none, cluster and module bootstraps."""
    treated = read_oof(dataset, policy, model, strategy)
    control = read_oof(dataset, policy, model, BALANCING_NONE)
    clusters = cluster_ids_for(dataset, policy, treated)
    prevalence = float(control["y_true"].mean())

    module, p_module = paired_bootstrap_difference(
        treated, control, average_precision_from_oof,
        n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)
    cluster, p_cluster = paired_bootstrap_difference(
        treated, control, average_precision_from_oof, cluster_ids=clusters,
        n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)

    ap_none = average_precision_from_oof(control)
    scale = (1.0 / prevalence) if prevalence else np.nan
    return {
        "dataset": dataset, "duplicate_policy": policy, "model": model,
        "strategy": strategy, "reference": BALANCING_NONE,
        "family": f"{dataset}|{policy}",
        "prevalence": prevalence,
        "ap_none": ap_none, "ap_strategy": average_precision_from_oof(treated),
        "delta_ap": cluster.estimate,
        "delta_ap_lift": cluster.estimate * scale,
        "relative_delta_ap": (cluster.estimate / ap_none) if ap_none else np.nan,
        # Cluster interval is PRIMARY (Decision 10).
        "cluster_lower": cluster.lower, "cluster_upper": cluster.upper,
        "cluster_lift_lower": cluster.lower * scale,
        "cluster_lift_upper": cluster.upper * scale,
        "p_cluster_raw": p_cluster,
        # Module-level interval is SECONDARY.
        "module_lower": module.lower, "module_upper": module.upper,
        "p_module_raw": p_module,
        "n_modules": module.n_units, "n_clusters": cluster.n_units,
        "n_resamples": BOOTSTRAP_N_RESAMPLES,
        "cluster_excludes_zero": bool(cluster.lower > 0 or cluster.upper < 0),
        "module_excludes_zero": bool(module.lower > 0 or module.upper < 0),
        "direction": ("favours_balancing" if cluster.estimate > 0
                      else "favours_none" if cluster.estimate < 0 else "tie"),
    }


def run_contrasts() -> pd.DataFrame:
    tasks = [(d, p, m, s)
             for d, p, m in itertools.product(DATASETS, DUPLICATE_POLICIES,
                                              MODEL_ORDER)
             for s, _ in PRE_DECLARED_BALANCING_CONTRASTS
             if not (s == "class_weight" and not class_weight_applicable(m))]

    done: list[dict] = []
    if PARTIAL.is_file():
        done = pd.read_csv(PARTIAL).to_dict("records")
        seen = {(r["dataset"], r["duplicate_policy"], r["model"], r["strategy"])
                for r in done}
        tasks = [t for t in tasks if t not in seen]
        LOGGER.info("Resuming: %d contrasts already computed.", len(done))

    LOGGER.info("Computing %d paired contrasts (%d total expected).",
                len(tasks), len(done) + len(tasks))
    for start in range(0, len(tasks), BATCH_SIZE):
        batch = tasks[start:start + BATCH_SIZE]
        done.extend(Parallel(n_jobs=-1, prefer="processes")(
            delayed(_contrast)(*task) for task in batch))
        pd.DataFrame(done).to_csv(PARTIAL, index=False)
        LOGGER.info("  %d/%d contrasts complete",
                    min(start + BATCH_SIZE, len(tasks)), len(tasks))

    frame = pd.DataFrame(done)

    # Holm WITHIN each dataset x duplicate_policy family, on the PRIMARY
    # (cluster) p-values. m is the number of contrasts actually performed in the
    # family - 25, not the nominal 27 - because a test never run cannot be
    # falsely rejected (Decision 10).
    frame["p_cluster_holm"] = (
        frame.groupby("family")["p_cluster_raw"]
        .transform(lambda s: pd.Series(holm_adjust(list(s)), index=s.index)))
    frame["p_module_holm"] = (
        frame.groupby("family")["p_module_raw"]
        .transform(lambda s: pd.Series(holm_adjust(list(s)), index=s.index)))
    frame["significant_raw"] = frame["p_cluster_raw"] < 0.05
    frame["significant_holm"] = frame["p_cluster_holm"] < 0.05
    return frame


# ---------------------------------------------------------------------------
# 3. Figures
# ---------------------------------------------------------------------------
def figure_delta_by_strategy(effects: pd.DataFrame) -> None:
    fitted = effects[(effects["status"] == "ok")
                     & (effects["balancing"] != BALANCING_NONE)]
    strategies = [s for s in BALANCING_STRATEGIES if s != BALANCING_NONE]

    # Shared y-axis: the two tracks are meant to be read against each other, and
    # independent scales would make a smaller effect look like a larger one.
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, policy, title in ((ax_l, DUPLICATE_POLICY_PRIMARY, "Primary track"),
                              (ax_r, DUPLICATE_POLICY_SENSITIVITY,
                               "Sensitivity track (exact duplicates removed)")):
        subset = fitted[fitted["duplicate_policy"] == policy]
        data = [subset.loc[subset["balancing"] == s, "delta_ap"].dropna()
                for s in strategies]
        parts = ax.boxplot(data, patch_artist=True, widths=0.55,
                           medianprops={"color": viz.INK_PRIMARY, "linewidth": 1.6},
                           flierprops={"marker": ".", "markersize": 4,
                                       "markerfacecolor": viz.INK_MUTED,
                                       "markeredgecolor": "none"})
        for patch, s in zip(parts["boxes"], strategies, strict=True):
            patch.set_facecolor(STRATEGY_COLORS[s])
            patch.set_alpha(0.55)
            patch.set_edgecolor(viz.INK_SECONDARY)
        for i, values in enumerate(data, start=1):
            ax.scatter(np.full(len(values), i) + np.linspace(-0.13, 0.13, len(values)),
                       values, s=9, color=viz.INK_SECONDARY, alpha=0.5,
                       edgecolors="none", zorder=3)
        ax.axhline(0, color=viz.COLOR_DEFECTIVE, linewidth=1.4, linestyle="--")
        ax.set_xticks(range(1, len(strategies) + 1), strategies, fontsize=8.5)
        ax.set_ylabel("delta AP vs none")
        ax.set_title(title, fontsize=10)

    fig.suptitle("Change in average precision from balancing "
                 "(each point is one dataset x model cell)",
                 fontsize=12, fontweight="bold")
    viz.annotate_source(fig, "scripts/06_statistical_analysis.py  |  "
                             "dashed line = no change; above it balancing helps")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    viz.save(fig, "phase6_delta_ap_by_strategy")


def figure_delta_by_model(effects: pd.DataFrame) -> None:
    subset = effects[(effects["status"] == "ok")
                     & (effects["balancing"] != BALANCING_NONE)
                     & (effects["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY)]
    pivot = (subset.pivot_table(index="model", columns="balancing",
                                values="delta_ap", aggfunc="mean")
             .reindex(list(MODEL_ORDER)))
    strategies = [s for s in BALANCING_STRATEGIES if s != BALANCING_NONE]

    fig, ax = plt.subplots(figsize=(11, 5))
    positions = np.arange(len(pivot))
    width = 0.26
    for offset, strategy in zip((-width, 0, width), strategies, strict=True):
        ax.bar(positions + offset, pivot[strategy].to_numpy(), width * 0.92,
               color=STRATEGY_COLORS[strategy], edgecolor=viz.SURFACE,
               linewidth=1.1, label=strategy)
    ax.axhline(0, color=viz.INK_SECONDARY, linewidth=1.0)
    ax.set_xticks(positions, pivot.index, rotation=25, fontsize=8.5, ha="right")
    ax.set_ylabel("mean delta AP vs none (across 5 datasets)")
    ax.set_title("Balancing effect by model, primary track", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3)
    viz.annotate_source(fig, "scripts/06_statistical_analysis.py  |  "
                             "class_weight is not applicable to knn or majority")
    fig.tight_layout()
    viz.save(fig, "phase6_delta_ap_by_model")


def figure_delta_by_dataset(effects: pd.DataFrame) -> None:
    subset = effects[(effects["status"] == "ok")
                     & (effects["balancing"] != BALANCING_NONE)]
    strategies = [s for s in BALANCING_STRATEGIES if s != BALANCING_NONE]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, policy, title in zip(axes,
                                 (DUPLICATE_POLICY_PRIMARY,
                                  DUPLICATE_POLICY_SENSITIVITY),
                                 ("Primary", "Sensitivity"), strict=True):
        pivot = (subset[subset["duplicate_policy"] == policy]
                 .pivot_table(index="dataset", columns="balancing",
                              values="delta_ap", aggfunc="mean")
                 .reindex(DATASETS))
        positions = np.arange(len(pivot))
        width = 0.26
        for offset, strategy in zip((-width, 0, width), strategies, strict=True):
            ax.bar(positions + offset, pivot[strategy].to_numpy(), width * 0.92,
                   color=STRATEGY_COLORS[strategy], edgecolor=viz.SURFACE,
                   linewidth=1.1, label=strategy)
        ax.axhline(0, color=viz.INK_SECONDARY, linewidth=1.0)
        ax.set_xticks(positions, pivot.index, fontsize=9)
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("mean delta AP vs none (across 9 models)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Balancing effect by dataset", fontsize=12, fontweight="bold")
    viz.annotate_source(fig, "scripts/06_statistical_analysis.py")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    viz.save(fig, "phase6_delta_ap_by_dataset")


def figure_confidence_intervals(contrasts: pd.DataFrame) -> None:
    """Forest plot of the primary contrasts, cluster interval, primary track."""
    subset = contrasts[contrasts["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY]
    strategies = [s for s in BALANCING_STRATEGIES if s != BALANCING_NONE]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharex=True)
    for ax, strategy in zip(axes, strategies, strict=True):
        frame = (subset[subset["strategy"] == strategy]
                 .sort_values(["dataset", "model"]))
        labels = [f"{r.dataset} / {r.model}" for r in frame.itertuples()]
        positions = np.arange(len(frame))
        estimate = frame["delta_ap"].to_numpy()
        lower = frame["cluster_lower"].to_numpy()
        upper = frame["cluster_upper"].to_numpy()
        colours = [viz.COLOR_DEFECTIVE if sig else viz.INK_MUTED
                   for sig in frame["significant_holm"]]
        for i, colour in enumerate(colours):
            ax.plot([lower[i], upper[i]], [positions[i]] * 2, color=colour,
                    linewidth=1.6, zorder=2)
            ax.scatter(estimate[i], positions[i], s=22, color=colour, zorder=3,
                       edgecolors=viz.SURFACE, linewidths=0.8)
        ax.axvline(0, color=viz.INK_SECONDARY, linewidth=1.1, linestyle="--")
        ax.set_yticks(positions, labels, fontsize=6)
        ax.invert_yaxis()
        ax.set_title(f"{strategy} vs none", fontsize=10)
        ax.set_xlabel("delta AP (95% cluster interval)")
        ax.grid(axis="y", visible=False)

    fig.suptitle("Primary contrasts, primary track - orange survives Holm "
                 "within its dataset x policy family",
                 fontsize=12, fontweight="bold")
    viz.annotate_source(fig, "scripts/06_statistical_analysis.py  |  "
                             "cluster bootstrap, 2000 resamples, seed 42")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    viz.save(fig, "phase6_confidence_intervals")


def figure_primary_vs_sensitivity(contrasts: pd.DataFrame) -> None:
    merged = contrasts.pivot_table(
        index=["dataset", "model", "strategy"], columns="duplicate_policy",
        values="delta_ap").dropna().reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for strategy in [s for s in BALANCING_STRATEGIES if s != BALANCING_NONE]:
        subset = merged[merged["strategy"] == strategy]
        ax.scatter(subset[DUPLICATE_POLICY_PRIMARY],
                   subset[DUPLICATE_POLICY_SENSITIVITY], s=34,
                   color=STRATEGY_COLORS[strategy], label=strategy,
                   edgecolors=viz.SURFACE, linewidths=0.9, zorder=3)
    limit = float(np.nanmax(np.abs(
        merged[[DUPLICATE_POLICY_PRIMARY, DUPLICATE_POLICY_SENSITIVITY]].to_numpy()))) * 1.1
    ax.plot([-limit, limit], [-limit, limit], color=viz.INK_MUTED,
            linestyle=":", linewidth=1.2, zorder=1)
    ax.axhline(0, color=viz.INK_SECONDARY, linewidth=0.9)
    ax.axvline(0, color=viz.INK_SECONDARY, linewidth=0.9)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("delta AP, primary track")
    ax.set_ylabel("delta AP, sensitivity track")
    ax.set_title("Does the balancing effect survive de-duplication?", pad=10)
    ax.legend(fontsize=8.5)
    viz.annotate_source(fig, "scripts/06_statistical_analysis.py  |  "
                             "dotted line = identical effect in both tracks")
    fig.tight_layout()
    viz.save(fig, "phase6_primary_vs_sensitivity")


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contrasts-only", action="store_true")
    parser.add_argument("--figures-only", action="store_true",
                        help="redraw from the saved tables without bootstrapping")
    args = parser.parse_args()

    ensure_directories()
    viz.apply_style()

    comparisons_path = TABLES_DIR / "phase6_statistical_comparisons.csv"
    if args.figures_only:
        effects = pd.read_csv(TABLES_DIR / "phase6_strategy_effects.csv")
        contrasts = pd.read_csv(comparisons_path)
    else:
        effects = strategy_effects()
        effects.to_csv(TABLES_DIR / "phase6_strategy_effects.csv", index=False)
        LOGGER.info("Strategy effects: %d rows (%d fitted).",
                    len(effects), int((effects["status"] == "ok").sum()))

        contrasts = run_contrasts()
        contrasts.to_csv(comparisons_path, index=False)
        PARTIAL.unlink(missing_ok=True)

    if args.contrasts_only:
        return 0

    fitted = effects[(effects["status"] == "ok")
                     & (effects["balancing"] != BALANCING_NONE)]

    model_summary = (fitted.groupby(["model", "balancing"], observed=True)
                     .agg(mean_delta_ap=("delta_ap", "mean"),
                          median_delta_ap=("delta_ap", "median"),
                          min_delta_ap=("delta_ap", "min"),
                          max_delta_ap=("delta_ap", "max"),
                          mean_delta_lift=("delta_ap_lift", "mean"),
                          n_cells=("delta_ap", "size"),
                          n_positive=("delta_ap", lambda s: int((s > 0).sum())))
                     .reset_index())
    model_summary.to_csv(TABLES_DIR / "phase6_model_summary.csv", index=False)

    dataset_summary = (fitted.groupby(["dataset", "duplicate_policy", "balancing"],
                                      observed=True)
                       .agg(mean_delta_ap=("delta_ap", "mean"),
                            median_delta_ap=("delta_ap", "median"),
                            mean_delta_lift=("delta_ap_lift", "mean"),
                            n_cells=("delta_ap", "size"),
                            n_positive=("delta_ap", lambda s: int((s > 0).sum())),
                            prevalence=("prevalence", "first"))
                       .reset_index())
    dataset_summary.to_csv(TABLES_DIR / "phase6_dataset_summary.csv", index=False)

    wide = fitted.pivot_table(index=["dataset", "model", "balancing"],
                              columns="duplicate_policy", values="delta_ap")
    sensitivity = wide.dropna().reset_index()
    sensitivity["delta_between_tracks"] = (
        sensitivity[DUPLICATE_POLICY_SENSITIVITY]
        - sensitivity[DUPLICATE_POLICY_PRIMARY])
    sensitivity["same_direction"] = (
        np.sign(sensitivity[DUPLICATE_POLICY_PRIMARY])
        == np.sign(sensitivity[DUPLICATE_POLICY_SENSITIVITY]))
    sensitivity.to_csv(TABLES_DIR / "phase6_sensitivity_summary.csv", index=False)

    figure_delta_by_strategy(effects)
    figure_delta_by_model(effects)
    figure_delta_by_dataset(effects)
    figure_confidence_intervals(contrasts)
    figure_primary_vs_sensitivity(contrasts)

    # --- console ------------------------------------------------------------
    LOGGER.info("\n===== A. OVERALL STRATEGY EFFECTS (delta AP vs none) =====\n%s",
                fitted.groupby("balancing", observed=True)["delta_ap"]
                .agg(["count", "mean", "median", "min", "max"]).round(4).to_string())

    LOGGER.info("\n===== G. SIGNIFICANCE =====")
    LOGGER.info("contrasts: %d | raw p<0.05: %d | Holm-adjusted p<0.05: %d",
                len(contrasts), int(contrasts["significant_raw"].sum()),
                int(contrasts["significant_holm"].sum()))
    LOGGER.info("cluster interval excludes zero: %d | module interval excludes zero: %d",
                int(contrasts["cluster_excludes_zero"].sum()),
                int(contrasts["module_excludes_zero"].sum()))

    survivors = contrasts[contrasts["significant_holm"]].sort_values("delta_ap")
    if len(survivors):
        LOGGER.info("\n===== SURVIVING HOLM =====\n%s",
                    survivors[["dataset", "duplicate_policy", "model", "strategy",
                               "delta_ap", "cluster_lower", "cluster_upper",
                               "p_cluster_holm", "direction"]].round(4)
                    .to_string(index=False))

    LOGGER.info("\n===== F. STRONGEST EFFECTS =====\n%s",
                pd.concat([contrasts.nlargest(5, "delta_ap"),
                           contrasts.nsmallest(5, "delta_ap")])[
                    ["dataset", "duplicate_policy", "model", "strategy", "delta_ap",
                     "cluster_lower", "cluster_upper", "p_cluster_holm"]]
                .round(4).to_string(index=False))

    LOGGER.info("Practical-significance threshold in force: %s",
                PRACTICAL_SIGNIFICANCE_THRESHOLD)
    return 0


if __name__ == "__main__":
    sys.exit(main())
