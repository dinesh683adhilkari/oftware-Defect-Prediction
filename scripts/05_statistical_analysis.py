"""Phase 5: threshold findings and the statistical comparison (Decision 9).

Reads the Phase 5 results table and the persisted out-of-fold predictions. Runs
no model and changes no data.

Outputs
-------
reports/tables/phase5_thresholds.csv          selected thresholds per policy
reports/tables/phase5_threshold_metrics.csv   operating-point metrics
reports/tables/phase5_bootstrap_ci.csv        AP and lift, naive + cluster CIs
reports/tables/phase5_pairwise_comparisons.csv  the 4 pre-declared comparisons
reports/tables/phase5_friedman_nemenyi.csv    secondary, with its power stated
reports/figures/phase5_threshold_curves.png
reports/figures/phase5_operating_points.png
reports/figures/phase5_ap_confidence_intervals.png
reports/figures/phase5_threshold_policy_effect.png

No practical-significance cutoff is applied: none is grounded in this project's
literature, so magnitudes are reported with intervals and judged in prose
(Decision 9).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sdp import plotting as viz
from sdp.config import (
    BOOTSTRAP_N_RESAMPLES,
    MODEL_RESULTS_CSV,
    RANDOM_SEED,
    TABLES_DIR,
    ensure_directories,
)
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import (
    assert_single_threshold_scale,
    read_oof,
    validate_results_frame,
)
from sdp.logging_utils import get_logger
from sdp.models import MODEL_ORDER
from sdp.policy import (
    DUPLICATE_POLICIES,
    DUPLICATE_POLICY_PRIMARY,
    PRACTICAL_SIGNIFICANCE_THRESHOLD,
    PRE_DECLARED_COMPARISONS,
    PRIMARY_THRESHOLD_POLICY,
    THRESHOLD_FIXED,
    THRESHOLD_POLICIES,
)
from sdp.splits import make_split
from sdp.statistics import (
    _cluster_key,
    ap_lift_from_oof,
    average_precision_from_oof,
    bootstrap_metric,
    cliffs_delta,
    friedman_across_datasets,
    holm_adjust,
    mean_ranks,
    min_attainable_p,
    nemenyi_critical_difference,
    paired_bootstrap_difference,
)
from sdp.thresholds import apply_threshold

LOGGER = get_logger("sdp.phase5.stats", log_file="05_statistical_analysis.log")

PRIMARY = "cv_average_precision_mean"

#: Checkpoints. The bootstrap is long-running; each completed unit is
#: appended here and skipped on restart, so an interrupted run resumes
#: instead of starting over. Deleting these forces a full recomputation.
PARTIAL_BOOTSTRAP = TABLES_DIR / "phase5_bootstrap_ci.partial.csv"
PARTIAL_PAIRWISE = TABLES_DIR / "phase5_pairwise_comparisons.partial.csv"


def _load_partial(path, keys):
    """Existing checkpoint rows, and the set of keys already computed."""
    if not path.is_file():
        return [], set()
    frame = pd.read_csv(path)
    rows = frame.to_dict("records")
    done = {tuple(str(r[k]) for k in keys) for r in rows}
    LOGGER.info("Resuming from %s: %d rows already computed.",
                path.name, len(rows))
    return rows, done


def _save_partial(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)

LINE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")


#: Units per parallel batch. Results are checkpointed after each batch, so an
#: interruption costs at most one batch rather than the whole run.
BATCH_SIZE = 16


def _bootstrap_unit(dataset, duplicate_policy, model, metric_name):
    """One (config, metric) bootstrap: naive and cluster intervals.

    Runs in a worker process. Deterministic: the seed is the frozen RANDOM_SEED,
    so the result is independent of scheduling.
    """
    statistic = (average_precision_from_oof if metric_name == "average_precision"
                 else ap_lift_from_oof)
    oof = read_oof(dataset, duplicate_policy, model)
    clusters = cluster_ids_for(dataset, duplicate_policy, oof)
    naive = bootstrap_metric(oof, statistic,
                             n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)
    clustered = bootstrap_metric(oof, statistic, cluster_ids=clusters,
                                 n_resamples=BOOTSTRAP_N_RESAMPLES,
                                 seed=RANDOM_SEED)
    return {
        "dataset": dataset, "duplicate_policy": duplicate_policy,
        "model": model, "metric": metric_name,
        "estimate": naive.estimate,
        "instance_lower": naive.lower, "instance_upper": naive.upper,
        "instance_width": naive.upper - naive.lower,
        "cluster_lower": clustered.lower, "cluster_upper": clustered.upper,
        "cluster_width": clustered.upper - clustered.lower,
        "n_instances": naive.n_units, "n_clusters": clustered.n_units,
        "ap_baseline": float(oof["y_true"].mean()),
        "n_resamples": BOOTSTRAP_N_RESAMPLES,
        "confidence_level": naive.confidence_level,
    }


def _pairwise_unit(dataset, duplicate_policy, model_a, model_b):
    """One pre-declared comparison: paired instance and cluster bootstraps."""
    oof_a = read_oof(dataset, duplicate_policy, model_a)
    oof_b = read_oof(dataset, duplicate_policy, model_b)
    clusters = cluster_ids_for(dataset, duplicate_policy, oof_a)

    interval, p_value = paired_bootstrap_difference(
        oof_a, oof_b, average_precision_from_oof,
        n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)
    clustered, cluster_p = paired_bootstrap_difference(
        oof_a, oof_b, average_precision_from_oof, cluster_ids=clusters,
        n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)
    lift, _ = paired_bootstrap_difference(
        oof_a, oof_b, ap_lift_from_oof,
        n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)

    return {
        "dataset": dataset, "duplicate_policy": duplicate_policy,
        "model_a": model_a, "model_b": model_b,
        "delta_ap": interval.estimate,
        "instance_lower": interval.lower, "instance_upper": interval.upper,
        "cluster_lower": clustered.lower, "cluster_upper": clustered.upper,
        "delta_ap_lift": lift.estimate,
        "lift_lower": lift.lower, "lift_upper": lift.upper,
        "cliffs_delta": cliffs_delta(
            oof_a.loc[oof_a["y_true"] == 1, "score"].to_numpy(),
            oof_a.loc[oof_a["y_true"] == 0, "score"].to_numpy()),
        "p_instance": p_value, "p_cluster": cluster_p,
        "excludes_zero_instance": bool(interval.lower > 0 or interval.upper < 0),
        "excludes_zero_cluster": bool(clustered.lower > 0 or clustered.upper < 0),
    }


def _run_batched(tasks, worker, rows, path, label):
    """Run tasks in parallel batches, checkpointing after each batch."""
    for start in range(0, len(tasks), BATCH_SIZE):
        batch = tasks[start:start + BATCH_SIZE]
        results = Parallel(n_jobs=-1, prefer="processes")(
            delayed(worker)(*task) for task in batch)
        rows.extend(results)
        _save_partial(path, rows)
        LOGGER.info("%s: %d/%d units complete", label,
                    min(start + BATCH_SIZE, len(tasks)), len(tasks))
    return rows


def load_results() -> pd.DataFrame:
    frame = pd.read_csv(MODEL_RESULTS_CSV)
    validate_results_frame(frame)
    return frame


def read_oof_exists(dataset: str, duplicate_policy: str, model: str) -> bool:
    """Whether an OOF artefact exists, without reading it."""
    from sdp.experiment import oof_path

    return oof_path(dataset, duplicate_policy, model).is_file()


def cluster_ids_for(dataset: str, duplicate_policy: str,
                    oof: pd.DataFrame) -> np.ndarray:
    """Feature-identical group id per out-of-fold row, in OOF row order."""
    split = make_split(dataset, duplicate_policy, seed=RANDOM_SEED)
    keys = _cluster_key(split.X_train[list(CANONICAL_FEATURES)])
    return keys[oof["row_index"].to_numpy()]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_threshold_curves(results: pd.DataFrame) -> None:
    """MCC and F1 across the score range, per dataset, for the leading model."""
    model = "random_forest"
    datasets = sorted(results["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(16, 4.0), sharey=True)

    for ax, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        oof = read_oof(dataset, DUPLICATE_POLICY_PRIMARY, model)
        y = oof["y_true"].to_numpy()
        scores = oof["score"].to_numpy()
        grid = np.linspace(np.nanmin(scores), np.nanmax(scores), 120)

        from sklearn.metrics import f1_score, matthews_corrcoef
        mcc = [matthews_corrcoef(y, apply_threshold(scores, t)) for t in grid]
        f1 = [f1_score(y, apply_threshold(scores, t), zero_division=0) for t in grid]

        ax.plot(grid, mcc, color=viz.COLOR_NON_DEFECTIVE, label="MCC")
        ax.plot(grid, f1, color=viz.COLOR_DEFECTIVE, label="F1")
        ax.axvline(0.5, color=viz.INK_MUTED, linestyle=":", linewidth=1.2)
        ax.text(0.5, ax.get_ylim()[1], " 0.5", fontsize=7, color=viz.INK_MUTED,
                va="top")
        ax.set_title(dataset, fontsize=10)
        ax.set_xlabel("decision threshold")

    np.atleast_1d(axes)[0].set_ylabel("score")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("Operating-point curves, random forest, primary track "
                 "(pooled out-of-fold predictions)",
                 fontsize=12, fontweight="bold")
    viz.annotate_source(
        fig, "scripts/05_statistical_analysis.py  |  dotted line = the fixed 0.5 "
             "cutoff Phase 4 reported at")
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    viz.save(fig, "phase5_threshold_curves")


def figure_threshold_policy_effect(metrics: pd.DataFrame) -> None:
    """Recall and F1 under each threshold policy, primary track."""
    subset = metrics[(metrics["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY)]
    order = [p for p in THRESHOLD_POLICIES]

    fig, (ax_recall, ax_f1) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, column, title in ((ax_recall, "cv_recall_mean", "Recall"),
                              (ax_f1, "cv_f1_mean", "F1")):
        pivot = (subset.pivot_table(index="threshold_policy", columns="dataset",
                                    values=column, observed=True)
                 .reindex(order))
        positions = np.arange(len(order))
        width = 0.16
        for offset, (dataset, color) in enumerate(
                zip(pivot.columns, LINE_COLORS, strict=False)):
            ax.bar(positions + (offset - 2) * width, pivot[dataset].to_numpy(),
                   width * 0.92, color=color, edgecolor=viz.SURFACE,
                   linewidth=1.0, label=dataset)
        ax.set_xticks(positions, order, rotation=20, fontsize=8)
        ax.set_ylabel(title)
        ax.set_title(f"{title} by threshold policy", fontsize=10)
    ax_recall.legend(fontsize=7.5, ncol=2)

    fig.suptitle("What the threshold policy changes "
                 "(averaged over all nine models)", fontsize=12, fontweight="bold")
    viz.annotate_source(
        fig, "scripts/05_statistical_analysis.py  |  average precision is "
             "unchanged by threshold and is not shown")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    viz.save(fig, "phase5_threshold_policy_effect")


def figure_confidence_intervals(bootstrap: pd.DataFrame) -> None:
    """Forest plot of AP with naive and cluster intervals, primary track."""
    subset = bootstrap[(bootstrap["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY)
                       & (bootstrap["metric"] == "average_precision")]
    datasets = sorted(subset["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(16, 4.6), sharey=True)

    for ax, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        frame = (subset[subset["dataset"] == dataset]
                 .set_index("model").reindex(list(MODEL_ORDER)).reset_index())
        positions = np.arange(len(frame))
        for offset, unit, color in ((-0.16, "instance", viz.COLOR_NON_DEFECTIVE),
                                    (0.16, "cluster", viz.COLOR_DEFECTIVE)):
            lower = frame[f"{unit}_lower"].to_numpy()
            upper = frame[f"{unit}_upper"].to_numpy()
            estimate = frame["estimate"].to_numpy()
            ax.errorbar(estimate, positions + offset,
                        xerr=[estimate - lower, upper - estimate],
                        fmt="o", markersize=4, color=color, elinewidth=1.4,
                        capsize=2, label=f"{unit} bootstrap")
        baseline = float(frame["ap_baseline"].dropna().iloc[0])
        ax.axvline(baseline, color=viz.INK_MUTED, linestyle="--", linewidth=1.2)
        ax.set_yticks(positions, frame["model"], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(dataset, fontsize=10)
        ax.set_xlabel("average precision")
        ax.grid(axis="y", visible=False)

    np.atleast_1d(axes)[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Average precision with 95% bootstrap intervals, primary track",
                 fontsize=12, fontweight="bold")
    viz.annotate_source(
        fig, "scripts/05_statistical_analysis.py  |  cluster intervals resample "
             "feature-identical groups; dashed line = the no-skill baseline")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    viz.save(fig, "phase5_ap_confidence_intervals")


def figure_operating_points(results: pd.DataFrame) -> None:
    """Precision-recall curve per dataset, with each threshold policy marked.

    Shows what the policies actually buy: the curve is a property of the model's
    ranking (and so identical across policies), while the marked points are the
    operating points the policies select on it. Separating the two is the whole
    argument of Decision 8 - a threshold moves you along a fixed curve, it does
    not make the model better.
    """
    from sklearn.metrics import precision_recall_curve

    model = "random_forest"
    datasets = sorted(results["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(16, 4.2), sharey=True)

    marker_colors = dict(zip(THRESHOLD_POLICIES, LINE_COLORS, strict=False))

    for ax, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        oof = read_oof(dataset, DUPLICATE_POLICY_PRIMARY, model)
        y = oof["y_true"].to_numpy()
        scores = oof["score"].to_numpy()

        precision, recall, _ = precision_recall_curve(y, scores)
        ax.plot(recall, precision, color=viz.INK_SECONDARY, linewidth=1.6,
                label="PR curve (ranking)")
        baseline = float(y.mean())
        ax.axhline(baseline, color=viz.INK_MUTED, linestyle="--", linewidth=1.0)

        subset = results[(results["dataset"] == dataset)
                         & (results["model"] == model)
                         & (results["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY)]
        for _, row in subset.iterrows():
            policy = row["threshold_policy"]
            ax.scatter(row["cv_recall_mean"], row["cv_precision_mean"], s=54,
                       color=marker_colors.get(policy, viz.INK_MUTED),
                       edgecolors=viz.SURFACE, linewidths=1.2, zorder=4,
                       label=policy)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(dataset, fontsize=10)
        ax.set_xlabel("recall")

    np.atleast_1d(axes)[0].set_ylabel("precision")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    seen: dict = {}
    for handle, label in zip(handles, labels, strict=True):
        seen.setdefault(label, handle)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=6,
               fontsize=8, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Operating points on a fixed ranking: random forest, primary track",
                 fontsize=12, fontweight="bold")
    viz.annotate_source(
        fig, "scripts/05_statistical_analysis.py  |  curve from pooled OOF scores; "
             "markers are mean outer-fold operating points. Dashed line = no-skill "
             "precision.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    viz.save(fig, "phase5_operating_points")


def figure_critical_difference(secondary: pd.DataFrame) -> None:
    """Nemenyi critical-difference diagram, with its power stated on the figure.

    Secondary evidence only. The CD bar is drawn to scale so the reader can see
    directly that it spans most of the rank axis - which is what "underpowered at
    N=5" means in practice.
    """
    frame = (secondary[["model", "mean_rank"]].drop_duplicates()
             .sort_values("mean_rank").reset_index(drop=True))
    critical_difference = float(secondary["nemenyi_critical_difference"].iloc[0])
    n_datasets = int(secondary["n_datasets"].iloc[0])
    n_models = int(secondary["n_models"].iloc[0])

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0.5, n_models + 0.5)
    ax.set_ylim(0, len(frame) + 1.6)
    ax.invert_yaxis()

    for position, row in frame.iterrows():
        y = position + 1
        ax.plot([row["mean_rank"], row["mean_rank"]], [y - 0.3, y + 0.3],
                color=viz.COLOR_NON_DEFECTIVE, linewidth=2.2)
        ax.text(row["mean_rank"] + 0.08, y,
                f"{row['model']}  ({row['mean_rank']:.2f})",
                fontsize=8.5, va="center", color=viz.INK_PRIMARY)

    # The CD bar, drawn to scale from the best mean rank.
    best = float(frame["mean_rank"].min())
    ax.annotate("", xy=(best, 0.5), xytext=(best + critical_difference, 0.5),
                arrowprops={"arrowstyle": "<->", "color": viz.COLOR_DEFECTIVE,
                            "linewidth": 2.0})
    ax.text(best + critical_difference / 2, 0.28,
            f"critical difference = {critical_difference:.2f}",
            ha="center", fontsize=9, color=viz.COLOR_DEFECTIVE,
            fontweight="bold")

    ax.set_yticks([])
    ax.set_xlabel("mean rank across datasets (1 = best average precision)")
    ax.grid(axis="y", visible=False)
    ax.set_title(
        f"Nemenyi critical difference, k={n_models} models over N={n_datasets} "
        "datasets - SECONDARY analysis", pad=10)
    viz.annotate_source(
        fig, "scripts/05_statistical_analysis.py  |  models closer together than "
             "the bar are NOT separable by this test. At N=5 the bar spans most "
             "of the axis: the design is underpowered, and silence here is not "
             "evidence of equivalence.")
    fig.tight_layout()
    viz.save(fig, "phase5_critical_difference")


# ---------------------------------------------------------------------------
def main() -> int:
    ensure_directories()
    viz.apply_style()

    results = load_results()
    LOGGER.info("Loaded %d result rows (%d threshold policies).",
                len(results), results["threshold_policy"].nunique())

    # --- 1. thresholds ----------------------------------------------------
    # threshold_scale travels with every row: threshold VALUES are comparable
    # only within a scale (Correction 3). The SVM is scored through
    # decision_function, so its thresholds are signed margins, not probabilities,
    # and must never be averaged with the other models.
    thresholds = results[[
        "dataset", "duplicate_policy", "model", "threshold_policy",
        "threshold_scale", "threshold_value_mean", "threshold_value_std",
        "realised_positive_rate_mean", "cv_mcc_mean", "cv_f1_mean",
        "cv_recall_mean", "cv_precision_mean",
    ]].copy()
    thresholds.to_csv(TABLES_DIR / "phase5_thresholds.csv", index=False)
    results.to_csv(TABLES_DIR / "phase5_threshold_metrics.csv", index=False)

    # --- 2. bootstrap intervals -------------------------------------------
    boot_keys = ("dataset", "duplicate_policy", "model", "metric")
    rows, boot_done = _load_partial(PARTIAL_BOOTSTRAP, boot_keys)
    tasks = [
        (dataset, duplicate_policy, model, metric)
        for duplicate_policy in DUPLICATE_POLICIES
        for dataset in sorted(results["dataset"].unique())
        for model in MODEL_ORDER
        for metric in ("average_precision", "ap_lift")
        if (dataset, duplicate_policy, model, metric) not in boot_done
        and read_oof_exists(dataset, duplicate_policy, model)
    ]
    LOGGER.info("Bootstrap: %d units to compute (%d already done).",
                len(tasks), len(boot_done))
    rows = _run_batched(tasks, _bootstrap_unit, rows, PARTIAL_BOOTSTRAP,
                        "bootstrap")
    bootstrap = pd.DataFrame(rows)
    bootstrap.to_csv(TABLES_DIR / "phase5_bootstrap_ci.csv", index=False)

    # --- 3. the four pre-declared comparisons ------------------------------
    pair_keys = ("dataset", "duplicate_policy", "model_a", "model_b")
    comparisons, pair_done = _load_partial(PARTIAL_PAIRWISE, pair_keys)
    pair_tasks = [
        (dataset, duplicate_policy, model_a, model_b)
        for duplicate_policy in DUPLICATE_POLICIES
        for dataset in sorted(results["dataset"].unique())
        for model_a, model_b in PRE_DECLARED_COMPARISONS
        if (dataset, duplicate_policy, model_a, model_b) not in pair_done
        and read_oof_exists(dataset, duplicate_policy, model_a)
        and read_oof_exists(dataset, duplicate_policy, model_b)
    ]
    LOGGER.info("Pairwise: %d comparisons to compute (%d already done).",
                len(pair_tasks), len(pair_done))
    comparisons = _run_batched(pair_tasks, _pairwise_unit, comparisons,
                               PARTIAL_PAIRWISE, "pairwise")
    pairwise = pd.DataFrame(comparisons)

    # Holm is applied at the end, over the assembled table, because it needs all
    # four pre-declared comparisons for a group - which a resumed run cannot
    # guarantee mid-flight. Grouping by (dataset, duplicate_policy) keeps the
    # family exactly as Decision 9 declared it.
    if not pairwise.empty:
        pairwise["p_holm"] = (
            pairwise.groupby(["dataset", "duplicate_policy"])["p_instance"]
            .transform(lambda s: pd.Series(holm_adjust(list(s)), index=s.index))
        )
    pairwise.to_csv(TABLES_DIR / "phase5_pairwise_comparisons.csv", index=False)
    PARTIAL_BOOTSTRAP.unlink(missing_ok=True)
    PARTIAL_PAIRWISE.unlink(missing_ok=True)

    # --- 4. secondary: Friedman / Nemenyi -----------------------------------
    primary_rows = results[
        (results["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY)
        & (results["threshold_policy"] == THRESHOLD_FIXED)]
    matrix = primary_rows.pivot_table(index="dataset", columns="model",
                                      values=PRIMARY, observed=True)
    matrix = matrix[[m for m in MODEL_ORDER if m in matrix.columns]]
    friedman = friedman_across_datasets(matrix)
    critical_difference = nemenyi_critical_difference(matrix.shape[1],
                                                      matrix.shape[0])
    ranks = mean_ranks(matrix)
    secondary = pd.DataFrame({
        "model": ranks.index, "mean_rank": ranks.to_numpy(),
        "friedman_statistic": friedman["statistic"],
        "friedman_p": friedman["p_value"],
        "n_datasets": friedman["n_datasets"], "n_models": friedman["n_models"],
        "nemenyi_critical_difference": critical_difference,
        "min_attainable_p_pairwise": min_attainable_p(int(friedman["n_datasets"])),
    })
    secondary.to_csv(TABLES_DIR / "phase5_friedman_nemenyi.csv", index=False)

    # --- figures ------------------------------------------------------------
    figure_threshold_curves(results)
    figure_threshold_policy_effect(results)
    figure_confidence_intervals(bootstrap)
    figure_operating_points(results)
    figure_critical_difference(secondary)

    # --- console ------------------------------------------------------------
    primary_track = results[results["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY]

    # Cross-model summaries aggregate threshold-dependent PERFORMANCE only.
    # Averaging the threshold values themselves would mix probability and
    # decision-function scales - the defect that produced an impossible
    # negative 'average threshold'. The guard is invoked here to record, in
    # the log, that more than one scale is present and why values are not
    # aggregated.
    try:
        assert_single_threshold_scale(primary_track)
        LOGGER.warning('Only one score scale present - unexpected for 9 models.')
    except ValueError:
        LOGGER.info('Score scales present: %s. Threshold VALUES are reported '
                    'per model only; cross-model summaries aggregate '
                    'threshold-dependent performance instead.',
                    sorted(set(primary_track['threshold_scale'])))
    LOGGER.info("\n===== OPERATING POINT: mean over models, primary track =====\n%s",
                primary_track.groupby("threshold_policy", observed=True)[
                    ["cv_recall_mean", "cv_precision_mean", "cv_f1_mean",
                     "cv_mcc_mean", "realised_positive_rate_mean"]]
                .mean().reindex(list(THRESHOLD_POLICIES)).round(4).to_string())

    LOGGER.info("\n===== SELECTED THRESHOLDS, random forest, primary track =====\n%s",
                thresholds[(thresholds["model"] == "random_forest")
                           & (thresholds["duplicate_policy"]
                              == DUPLICATE_POLICY_PRIMARY)]
                [["dataset", "threshold_policy", "threshold_scale",
                  "threshold_value_mean", "threshold_value_std",
                  "realised_positive_rate_mean", "cv_mcc_mean",
                  "cv_recall_mean"]].round(4).to_string(index=False))

    ap_rows = bootstrap[(bootstrap["metric"] == "average_precision")
                        & (bootstrap["duplicate_policy"]
                           == DUPLICATE_POLICY_PRIMARY)]
    LOGGER.info(
        "\n===== THRESHOLD VALUES BY SCALE (never averaged across scales) =====\n%s",
        thresholds[thresholds['threshold_policy'] == PRIMARY_THRESHOLD_POLICY]
        .groupby(['threshold_scale', 'dataset'])['threshold_value_mean']
        .agg(['min', 'max', 'mean', 'count']).round(4).to_string())

    LOGGER.info("\n===== CI WIDTH: naive vs cluster bootstrap (AP, primary) =====\n%s",
                ap_rows.groupby("dataset")[
                    ["instance_width", "cluster_width", "n_instances",
                     "n_clusters"]].mean().round(4).to_string())

    LOGGER.info("\n===== PRE-DECLARED COMPARISONS (primary track) =====\n%s",
                pairwise[pairwise["duplicate_policy"] == DUPLICATE_POLICY_PRIMARY][
                    ["dataset", "model_b", "delta_ap", "instance_lower",
                     "instance_upper", "cluster_lower", "cluster_upper",
                     "p_holm", "excludes_zero_cluster"]].round(4).to_string(index=False))

    LOGGER.info("\n===== SECONDARY: Friedman / Nemenyi =====")
    LOGGER.info("Friedman chi2=%.3f p=%.5f over %d datasets x %d models",
                friedman["statistic"], friedman["p_value"],
                int(friedman["n_datasets"]), int(friedman["n_models"]))
    LOGGER.info("Nemenyi critical difference = %.3f on a 1-%d rank scale; "
                "mean ranks span %.1f to %.1f",
                critical_difference, matrix.shape[1], ranks.min(), ranks.max())
    LOGGER.info("Smallest attainable two-sided p for a pairwise n=%d test: %.4f "
                "- so p < 0.05 is unreachable across these datasets.",
                int(friedman["n_datasets"]),
                min_attainable_p(int(friedman["n_datasets"])))
    LOGGER.info("Practical-significance threshold in force: %s",
                PRACTICAL_SIGNIFICANCE_THRESHOLD)
    LOGGER.info("Primary threshold policy: %s", PRIMARY_THRESHOLD_POLICY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
