"""Phase 9: how much does a model lose when moved to another project? (Decision 13)

Reads the Phase 9 transfer scores and the Phase 7 within-project artefacts that
serve as the reference arm. Trains no model, refits nothing, and writes nothing
into any earlier phase's directory.

Outputs
-------
reports/tables/phase9_statistical_comparisons.csv  the 240 paired contrasts
reports/tables/phase9_transfer_summary.csv         compact, for the thesis
reports/tables/phase9_pair_summary.csv             per ordered pair
reports/tables/phase9_model_summary.csv
reports/figures/phase9_*.png

Frozen design (Decision 13)
---------------------------
* Primary estimand: delta AP = AP(A->B) - AP(within-B), paired on the SAME
  target training observations.
* Cluster bootstrap over the TARGET's feature-identical groups is the PRIMARY
  interval; the module-level bootstrap is secondary.
* 2000 resamples, 95% percentile, seed 42.
* Holm within TARGET x duplicate_policy: 10 families, m = 24.
* No BH-FDR. No practical-significance cutoff.

Why the argument order is not cosmetic
--------------------------------------
`paired_bootstrap_difference(a, b, ...)` returns `statistic(a) - statistic(b)`.
The transfer frame is therefore passed FIRST, so a transfer penalty comes out
negative. Reversing the two would silently report the penalty as a gain, and a
test pins the sign.

Why AP-lift is reported
-----------------------
Target prevalence ranges from 6.99% (PC1 primary) to 28.00% (KC2 sensitivity),
so raw AP is not comparable between targets. Within a family every contrast
shares one target and one prevalence, so delta AP is directly comparable there;
any statement spanning targets is made in lift or in sign.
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
from sdp.config import (
    BOOTSTRAP_N_RESAMPLES,
    RANDOM_SEED,
    RESULTS_DIR,
    TABLES_DIR,
    ensure_directories,
)
from sdp.cross_project import (
    assert_transfer_pairing,
    target_cluster_ids,
    within_target_frame,
)
from sdp.experiment import read_cross_project_oof
from sdp.logging_utils import get_logger
from sdp.policy import (
    CROSS_PROJECT_DATASETS,
    DUPLICATE_POLICIES,
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
    PHASE8_BALANCING,
    PHASE8_MODELS,
    PRACTICAL_SIGNIFICANCE_THRESHOLD,
    TRANSFER_COMPARISONS_PER_FAMILY,
    transfer_family,
    transfer_pairs,
)
from sdp.splits import make_split
from sdp.statistics import (
    average_precision_from_oof,
    holm_adjust,
    paired_bootstrap_difference,
)

LOGGER = get_logger("sdp.phase9.stats", log_file="09_statistical_analysis.log")

PHASE9_RESULTS = RESULTS_DIR / "phase9_results.csv"
COMPARISONS = TABLES_DIR / "phase9_statistical_comparisons.csv"
PARTIAL = TABLES_DIR / "phase9_statistical_comparisons.partial.csv"
BATCH_SIZE = 12

POLICY_COLORS = {DUPLICATE_POLICY_PRIMARY: "#2a78d6",
                 DUPLICATE_POLICY_SENSITIVITY: "#eb6834"}


def preflight() -> pd.DataFrame:
    """Everything the analysis depends on, before a single bootstrap runs."""
    if not PHASE9_RESULTS.is_file():
        raise SystemExit(f"{PHASE9_RESULTS} not found. Run Phase 9 first.")
    results = pd.read_csv(PHASE9_RESULTS)
    LOGGER.info("=== PREFLIGHT ===")

    missing = []
    for (source, target), policy, model in itertools.product(
            transfer_pairs(), DUPLICATE_POLICIES, PHASE8_MODELS):
        try:
            read_cross_project_oof(source, target, policy, model,
                                   PHASE8_BALANCING)
        except FileNotFoundError:
            missing.append(f"{source}->{target}/{policy}/{model}")
    if missing:
        raise SystemExit(f"{len(missing)} transfer file(s) missing: {missing[:5]}")
    LOGGER.info("transfer out-of-fold files present: 240")

    test_columns = [c for c in results.columns if c.startswith("test_")
                    and c not in ("test_size", "test_evaluated")]
    if results["test_evaluated"].any() or not results[test_columns].isna().all().all():
        raise SystemExit("Phase 9 results carry a test-set evaluation")
    LOGGER.info("test set unevaluated: %d test columns all NaN", len(test_columns))

    if set(results["balancing"]) != {PHASE8_BALANCING}:
        raise SystemExit("a Phase 9 row uses a balancing strategy")
    if (results["source_dataset"] == results["target_dataset"]).any():
        raise SystemExit("a self-transfer row is present")
    LOGGER.info("balancing=none throughout; no self-transfer rows")
    return results


def _contrast(source: str, target: str, policy: str, model: str) -> dict:
    """One paired contrast: transfer against the within-target reference."""
    transfer = read_cross_project_oof(source, target, policy, model,
                                      PHASE8_BALANCING)
    within = within_target_frame(target, policy, model)
    target_split = make_split(target, policy, seed=RANDOM_SEED)

    # Safeguard 1: validated explicitly, not delegated to the bootstrap.
    assert_transfer_pairing(transfer, within, target=target,
                            duplicate_policy=policy, reference_policy=policy,
                            target_split=target_split,
                            label=f"{source}->{target}/{model}/{policy}")
    # Safeguard 2: target-side clusters, gathered into frame order.
    clusters = target_cluster_ids(target, policy, transfer,
                                  target_split=target_split)

    prevalence = float(within["y_true"].mean())
    scale = (1.0 / prevalence) if prevalence else np.nan

    # Transfer FIRST: the helper returns statistic(a) - statistic(b).
    module, p_module = paired_bootstrap_difference(
        transfer, within, average_precision_from_oof,
        n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)
    cluster, p_cluster = paired_bootstrap_difference(
        transfer, within, average_precision_from_oof, cluster_ids=clusters,
        n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)

    ap_within = average_precision_from_oof(within)
    ap_transfer = average_precision_from_oof(transfer)
    return {
        "source_dataset": source, "target_dataset": target,
        "transfer_pair": f"{source}->{target}",
        "duplicate_policy": policy, "model": model,
        "balancing": PHASE8_BALANCING,
        "family": transfer_family(target, policy),
        "prevalence": prevalence,
        "ap_within": ap_within, "ap_transfer": ap_transfer,
        "ap_lift_within": ap_within / prevalence if prevalence else np.nan,
        "ap_lift_transfer": ap_transfer / prevalence if prevalence else np.nan,
        "delta_ap": cluster.estimate,
        "delta_ap_lift": cluster.estimate * scale,
        "relative_delta_ap": (cluster.estimate / ap_within
                              if ap_within else np.nan),
        "cluster_lower": cluster.lower, "cluster_upper": cluster.upper,
        "cluster_lift_lower": cluster.lower * scale,
        "cluster_lift_upper": cluster.upper * scale,
        "p_cluster_raw": p_cluster,
        "module_lower": module.lower, "module_upper": module.upper,
        "p_module_raw": p_module,
        "n_modules": module.n_units, "n_clusters": cluster.n_units,
        "n_resamples": BOOTSTRAP_N_RESAMPLES, "random_seed": RANDOM_SEED,
        "cluster_excludes_zero": bool(cluster.lower > 0 or cluster.upper < 0),
        "module_excludes_zero": bool(module.lower > 0 or module.upper < 0),
        "direction": ("favours_transfer" if cluster.estimate > 0
                      else "favours_within_project" if cluster.estimate < 0
                      else "tie"),
    }


def run_contrasts() -> pd.DataFrame:
    tasks = [(s, t, p, m)
             for (s, t) in transfer_pairs()
             for p in DUPLICATE_POLICIES
             for m in PHASE8_MODELS]

    done: list[dict] = []
    if PARTIAL.is_file():
        done = pd.read_csv(PARTIAL).to_dict("records")
        seen = {(r["source_dataset"], r["target_dataset"],
                 r["duplicate_policy"], r["model"]) for r in done}
        tasks = [t for t in tasks if t not in seen]
        LOGGER.info("Resuming: %d contrast(s) already computed.", len(done))

    LOGGER.info("Computing %d paired contrasts (%d expected in total).",
                len(tasks), len(done) + len(tasks))
    for start in range(0, len(tasks), BATCH_SIZE):
        batch = tasks[start:start + BATCH_SIZE]
        done.extend(Parallel(n_jobs=-1, prefer="processes")(
            delayed(_contrast)(*task) for task in batch))
        pd.DataFrame(done).to_csv(PARTIAL, index=False)
        LOGGER.info("  %d/%d", min(start + BATCH_SIZE, len(tasks)), len(tasks))

    frame = pd.DataFrame(done)

    # Holm within TARGET x duplicate_policy. m is 24: four source projects
    # times six confirmatory models. Frozen before the run and not relaxed.
    for column in ("cluster", "module"):
        frame[f"p_{column}_holm"] = (
            frame.groupby("family")[f"p_{column}_raw"]
            .transform(lambda s: pd.Series(holm_adjust(list(s)), index=s.index)))

    sizes = frame.groupby("family").size()
    if not (sizes == TRANSFER_COMPARISONS_PER_FAMILY).all():
        raise SystemExit(
            f"family sizes {dict(sizes)} do not match the frozen "
            f"m = {TRANSFER_COMPARISONS_PER_FAMILY}")

    frame["significant_raw"] = frame["p_cluster_raw"] < 0.05
    frame["significant_holm"] = frame["p_cluster_holm"] < 0.05
    return frame


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def transfer_summary(contrasts: pd.DataFrame) -> pd.DataFrame:
    """Per target x policy: how much is lost by not having target data."""
    return (contrasts.groupby(["target_dataset", "duplicate_policy"],
                              observed=True)
            .agg(n_contrasts=("delta_ap", "size"),
                 prevalence=("prevalence", "first"),
                 mean_ap_within=("ap_within", "mean"),
                 mean_ap_transfer=("ap_transfer", "mean"),
                 mean_delta_ap=("delta_ap", "mean"),
                 median_delta_ap=("delta_ap", "median"),
                 best_delta_ap=("delta_ap", "max"),
                 worst_delta_ap=("delta_ap", "min"),
                 mean_delta_ap_lift=("delta_ap_lift", "mean"),
                 mean_relative_delta=("relative_delta_ap", "mean"),
                 n_transfer_better=("delta_ap", lambda s: int((s > 0).sum())),
                 n_significant_holm=("significant_holm", "sum"))
            .reset_index())


def pair_summary(contrasts: pd.DataFrame) -> pd.DataFrame:
    return (contrasts.groupby(["transfer_pair", "duplicate_policy"],
                              observed=True)
            .agg(n_models=("delta_ap", "size"),
                 mean_delta_ap=("delta_ap", "mean"),
                 median_delta_ap=("delta_ap", "median"),
                 mean_ap_transfer=("ap_transfer", "mean"),
                 mean_ap_within=("ap_within", "mean"),
                 mean_delta_ap_lift=("delta_ap_lift", "mean"),
                 n_transfer_better=("delta_ap", lambda s: int((s > 0).sum())),
                 n_significant_holm=("significant_holm", "sum"))
            .reset_index()
            .sort_values("mean_delta_ap", ascending=False))


def model_summary(contrasts: pd.DataFrame) -> pd.DataFrame:
    return (contrasts.groupby("model", observed=True)
            .agg(n_contrasts=("delta_ap", "size"),
                 mean_delta_ap=("delta_ap", "mean"),
                 median_delta_ap=("delta_ap", "median"),
                 best_delta_ap=("delta_ap", "max"),
                 worst_delta_ap=("delta_ap", "min"),
                 mean_ap_transfer=("ap_transfer", "mean"),
                 mean_ap_within=("ap_within", "mean"),
                 mean_relative_delta=("relative_delta_ap", "mean"),
                 n_transfer_better=("delta_ap", lambda s: int((s > 0).sum())),
                 n_significant_holm=("significant_holm", "sum"))
            .reset_index()
            .sort_values("mean_delta_ap", ascending=False))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_transfer_vs_within(contrasts: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 6.8))
    for policy in DUPLICATE_POLICIES:
        subset = contrasts[contrasts["duplicate_policy"] == policy]
        ax.scatter(subset["ap_within"], subset["ap_transfer"], s=22,
                   color=POLICY_COLORS[policy], label=policy, alpha=0.75,
                   edgecolors=viz.SURFACE, linewidths=0.5, zorder=3)
    limit = float(max(contrasts["ap_within"].max(),
                      contrasts["ap_transfer"].max())) * 1.08
    ax.plot([0, limit], [0, limit], color=viz.INK_MUTED, linestyle=":",
            linewidth=1.3, zorder=1)
    ax.text(limit * 0.97, limit * 0.90, "below the line = transfer costs AP",
            fontsize=8, color=viz.INK_MUTED, ha="right")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("AP, within-project (Phase 7 tuned)")
    ax.set_ylabel("AP, cross-project transfer")
    ax.set_title("Transfer against within-project average precision", pad=10)
    ax.legend(fontsize=8.5, loc="upper left")
    viz.annotate_source(fig, "scripts/09_statistical_analysis.py  |  "
                             "240 contrasts; one point per source x target x "
                             "model x policy")
    fig.tight_layout()
    viz.save(fig, "phase9_transfer_vs_within")


def figure_delta_by_target(contrasts: pd.DataFrame) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, policy, title in ((left, DUPLICATE_POLICY_PRIMARY, "Primary track"),
                              (right, DUPLICATE_POLICY_SENSITIVITY,
                               "Sensitivity track")):
        subset = contrasts[contrasts["duplicate_policy"] == policy]
        data = [subset.loc[subset["target_dataset"] == t, "delta_ap"].dropna()
                for t in CROSS_PROJECT_DATASETS]
        parts = ax.boxplot(data, patch_artist=True, widths=0.55,
                           medianprops={"color": viz.INK_PRIMARY,
                                        "linewidth": 1.6},
                           flierprops={"marker": ".", "markersize": 4,
                                       "markerfacecolor": viz.INK_MUTED,
                                       "markeredgecolor": "none"})
        for patch in parts["boxes"]:
            patch.set_facecolor(POLICY_COLORS[policy])
            patch.set_alpha(0.45)
            patch.set_edgecolor(viz.INK_SECONDARY)
        for i, values in enumerate(data, start=1):
            ax.scatter(np.full(len(values), i)
                       + np.linspace(-0.16, 0.16, len(values)), values, s=9,
                       color=viz.INK_SECONDARY, alpha=0.5, edgecolors="none",
                       zorder=3)
        ax.axhline(0, color=viz.COLOR_DEFECTIVE, linewidth=1.4, linestyle="--")
        ax.set_xticks(range(1, len(CROSS_PROJECT_DATASETS) + 1),
                      CROSS_PROJECT_DATASETS, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("target project")
    left.set_ylabel("delta AP, transfer minus within-project")
    fig.suptitle("Cost of training on a different project, by target",
                 fontsize=12, fontweight="bold")
    viz.annotate_source(fig, "scripts/09_statistical_analysis.py  |  dashed "
                             "line = no loss; below it transfer is worse")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    viz.save(fig, "phase9_delta_ap_by_target")


def figure_transfer_matrix(contrasts: pd.DataFrame) -> None:
    """Source x target heatmap of the mean transfer penalty."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for ax, policy, title in zip(axes,
                                 (DUPLICATE_POLICY_PRIMARY,
                                  DUPLICATE_POLICY_SENSITIVITY),
                                 ("Primary track", "Sensitivity track"),
                                 strict=True):
        pivot = (contrasts[contrasts["duplicate_policy"] == policy]
                 .pivot_table(index="source_dataset", columns="target_dataset",
                              values="delta_ap", aggfunc="mean")
                 .reindex(index=CROSS_PROJECT_DATASETS,
                          columns=CROSS_PROJECT_DATASETS))
        values = pivot.to_numpy()
        span = float(np.nanmax(np.abs(values)))
        image = ax.imshow(values, cmap="RdBu", vmin=-span, vmax=span,
                          aspect="auto")
        ax.set_xticks(range(len(pivot.columns)), pivot.columns, fontsize=9)
        ax.set_yticks(range(len(pivot.index)), pivot.index, fontsize=9)
        ax.set_xlabel("target")
        ax.set_ylabel("source")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = values[i, j]
                if np.isfinite(value):
                    ax.text(j, i, f"{value:+.3f}", ha="center", va="center",
                            fontsize=7.5, color=viz.INK_PRIMARY)
                else:
                    ax.text(j, i, "-", ha="center", va="center", fontsize=9,
                            color=viz.INK_MUTED)
        ax.set_title(title, fontsize=10)
        fig.colorbar(image, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle("Mean delta AP by source and target (diagonal is self-transfer, "
                 "not run)", fontsize=12, fontweight="bold")
    viz.annotate_source(fig, "scripts/09_statistical_analysis.py  |  blue = "
                             "transfer loses AP, red = transfer gains")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    viz.save(fig, "phase9_transfer_matrix")


def figure_intervals(contrasts: pd.DataFrame) -> None:
    subset = (contrasts[contrasts["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY]
              .sort_values(["target_dataset", "source_dataset", "model"]))
    fig, ax = plt.subplots(figsize=(9.5, 13))
    for i, row in enumerate(subset.itertuples()):
        colour = (viz.COLOR_DEFECTIVE if row.significant_holm else viz.INK_MUTED)
        ax.plot([row.cluster_lower, row.cluster_upper], [i, i], color=colour,
                linewidth=1.4, zorder=2)
        ax.scatter(row.delta_ap, i, s=14, color=colour, zorder=3,
                   edgecolors=viz.SURFACE, linewidths=0.5)
    ax.axvline(0, color=viz.INK_SECONDARY, linewidth=1.1, linestyle="--")
    ax.set_yticks(range(len(subset)),
                  [f"{r.transfer_pair} / {r.model}" for r in subset.itertuples()],
                  fontsize=4.5)
    ax.invert_yaxis()
    ax.set_xlabel("delta AP, transfer minus within-project (95% cluster interval)")
    ax.set_title("Transfer contrasts, primary track\n"
                 "orange survives Holm within its target x policy family (m=24)",
                 fontsize=11)
    ax.grid(axis="y", visible=False)
    viz.annotate_source(fig, "scripts/09_statistical_analysis.py  |  cluster "
                             "bootstrap, 2000 resamples, seed 42")
    fig.tight_layout()
    viz.save(fig, "phase9_delta_ap_intervals")


def figure_model_effects(contrasts: pd.DataFrame) -> None:
    order = list(PHASE8_MODELS)
    fig, ax = plt.subplots(figsize=(10.5, 5))
    data = [contrasts.loc[contrasts["model"] == m, "delta_ap"].dropna()
            for m in order]
    parts = ax.boxplot(data, patch_artist=True, widths=0.55,
                       medianprops={"color": viz.INK_PRIMARY, "linewidth": 1.6},
                       flierprops={"marker": ".", "markersize": 4,
                                   "markerfacecolor": viz.INK_MUTED,
                                   "markeredgecolor": "none"})
    for patch in parts["boxes"]:
        patch.set_facecolor("#2a78d6")
        patch.set_alpha(0.45)
        patch.set_edgecolor(viz.INK_SECONDARY)
    for i, values in enumerate(data, start=1):
        ax.scatter(np.full(len(values), i)
                   + np.linspace(-0.16, 0.16, len(values)), values, s=9,
                   color=viz.INK_SECONDARY, alpha=0.5, edgecolors="none",
                   zorder=3)
    ax.axhline(0, color=viz.COLOR_DEFECTIVE, linewidth=1.4, linestyle="--")
    ax.set_xticks(range(1, len(order) + 1), order, rotation=20, ha="right",
                  fontsize=8.5)
    ax.set_ylabel("delta AP vs within-project")
    ax.set_title("Transfer penalty by model (40 contrasts each)", pad=10)
    viz.annotate_source(fig, "scripts/09_statistical_analysis.py")
    fig.tight_layout()
    viz.save(fig, "phase9_model_effects")


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    viz.apply_style()

    if args.figures_only:
        contrasts = pd.read_csv(COMPARISONS)
    else:
        preflight()
        contrasts = run_contrasts()
        contrasts.to_csv(COMPARISONS, index=False)
        PARTIAL.unlink(missing_ok=True)

    by_target = transfer_summary(contrasts)
    by_target.to_csv(TABLES_DIR / "phase9_transfer_summary.csv", index=False)
    by_pair = pair_summary(contrasts)
    by_pair.to_csv(TABLES_DIR / "phase9_pair_summary.csv", index=False)
    by_model = model_summary(contrasts)
    by_model.to_csv(TABLES_DIR / "phase9_model_summary.csv", index=False)

    figure_transfer_vs_within(contrasts)
    figure_delta_by_target(contrasts)
    figure_transfer_matrix(contrasts)
    figure_intervals(contrasts)
    figure_model_effects(contrasts)

    LOGGER.info("\n===== CONTRASTS =====")
    LOGGER.info("total: %d (%d families x %d)", len(contrasts),
                contrasts["family"].nunique(), TRANSFER_COMPARISONS_PER_FAMILY)
    LOGGER.info("mean delta AP %+.4f | median %+.4f | transfer better in %d/%d",
                contrasts["delta_ap"].mean(), contrasts["delta_ap"].median(),
                int((contrasts["delta_ap"] > 0).sum()), len(contrasts))
    LOGGER.info("raw p<.05: %d | Holm p<.05: %d (favouring transfer %d, "
                "favouring within-project %d)",
                int(contrasts["significant_raw"].sum()),
                int(contrasts["significant_holm"].sum()),
                int(((contrasts["delta_ap"] > 0)
                     & contrasts["significant_holm"]).sum()),
                int(((contrasts["delta_ap"] < 0)
                     & contrasts["significant_holm"]).sum()))
    LOGGER.info("cluster CI excludes zero %d | module CI excludes zero %d | "
                "disagreements %d",
                int(contrasts["cluster_excludes_zero"].sum()),
                int(contrasts["module_excludes_zero"].sum()),
                int((contrasts["cluster_excludes_zero"]
                     != contrasts["module_excludes_zero"]).sum()))
    LOGGER.info("\n===== BY TARGET =====\n%s",
                by_target.round(4).to_string(index=False))
    LOGGER.info("\n===== BY MODEL =====\n%s",
                by_model.round(4).to_string(index=False))
    LOGGER.info("\n===== BEST AND WORST PAIRS =====\n%s\n...\n%s",
                by_pair.head(5).round(4).to_string(index=False),
                by_pair.tail(5).round(4).to_string(index=False))
    LOGGER.info("Practical-significance threshold in force: %s",
                PRACTICAL_SIGNIFICANCE_THRESHOLD)
    LOGGER.info("Models trained: 0. Test-set evaluations: 0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
