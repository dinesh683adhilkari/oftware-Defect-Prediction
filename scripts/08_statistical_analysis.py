"""Phase 8: did feature selection help? (Decision 12)

Reads the Phase 8 feature-selected out-of-fold predictions and the Phase 7
confirmatory artefacts that serve as the all-21-feature reference. Trains no
model, refits nothing, and writes nothing into any earlier phase's directory.

Outputs
-------
reports/tables/phase8_statistical_comparisons.csv  the 120 paired contrasts
reports/tables/phase8_contrast_summary.csv         compact, for the thesis
reports/tables/phase8_dataset_summary.csv
reports/tables/phase8_selection_stability.csv
reports/figures/phase8_*.png

Analysis tables go to `reports/tables/`, not `experiments/results/`, because
that is where Phases 5-7 put theirs: `experiments/results/` holds what a RUNNER
produced, `reports/tables/` holds what an ANALYSIS derived from it. Keeping a
second copy beside the run outputs would create two sources of truth for the
same numbers.

Frozen design (Decision 12, inheriting Decision 11's shape)
-----------------------------------------------------------
* Primary estimand: delta AP = AP(mi_top_k) - AP(all_21_features), paired on
  the SAME out-of-fold observations.
* mi_top_10 and mi_top_15 are contrasted SEPARATELY against the reference and
  are never pooled into a single "feature selection" result.
* Confirmatory family: dataset x duplicate_policy - 10 families, each holding
  6 models x 2 contrasts. Holm within family, m = 12.
* Cluster bootstrap over feature-identical groups is the PRIMARY interval; the
  module-level bootstrap is secondary.
* 2000 resamples, 95% percentile intervals, seed 42.
* No BH-FDR. No practical-significance cutoff.

Two quantities called "AP", and which one is used where
-------------------------------------------------------
`phase8_results.csv` reports `cv_average_precision_mean`: the mean of the five
per-fold average precisions. This script contrasts the **pooled** average
precision computed over all out-of-fold rows at once, which is what
`average_precision_from_oof` returns and what every paired bootstrap in this
project has used since Phase 5. They are different estimators of different
things and differ here by up to 0.133.

The pooled value is the correct one for a paired bootstrap because the
resampling unit is the observation (or the feature-identical cluster), not the
fold; resampling observations under a fold-mean statistic would mix two
levels of variation. The fold-mean is still checked against the stored table,
as proof that these out-of-fold files are the ones Phase 8 actually produced.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pathlib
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
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import fs_oof_path, read_fs_oof, read_tuned_oof, tuned_oof_path
from sdp.feature_selection import design_fingerprint
from sdp.logging_utils import get_logger
from sdp.policy import (
    DUPLICATE_POLICIES,
    DUPLICATE_POLICY_PRIMARY,
    DUPLICATE_POLICY_SENSITIVITY,
    FEATURE_COMPARISONS_PER_FAMILY,
    FEATURE_CONFIG_ALL_21,
    PHASE8_BALANCING,
    PHASE8_MODELS,
    PRACTICAL_SIGNIFICANCE_THRESHOLD,
    PRE_DECLARED_FEATURE_CONTRASTS,
)
from sdp.splits import make_split
from sdp.statistics import (
    _cluster_key,
    average_precision_from_oof,
    holm_adjust,
    paired_bootstrap_difference,
)

LOGGER = get_logger("sdp.phase8.stats", log_file="08_statistical_analysis.log")

DATASETS = ["CM1", "JM1", "KC1", "KC2", "PC1"]
PHASE8_RESULTS = RESULTS_DIR / "phase8_results.csv"
PHASE8_SELECTION = RESULTS_DIR / "phase8_feature_selection.csv"
PHASE8_MANIFEST = RESULTS_DIR / "phase8_manifest.json"
COMPARISONS = TABLES_DIR / "phase8_statistical_comparisons.csv"
PARTIAL = TABLES_DIR / "phase8_statistical_comparisons.partial.csv"
BATCH_SIZE = 10

CONFIG_COLORS = {"mi_top_15": "#2a78d6", "mi_top_10": "#eb6834"}


# ---------------------------------------------------------------------------
# Preconditions
# ---------------------------------------------------------------------------
def cluster_ids_for(dataset: str, duplicate_policy: str,
                    oof: pd.DataFrame) -> np.ndarray:
    """Feature-identical group id per out-of-fold row, in OOF row order.

    Identical to the Phase 5-7 helper: the grouping is over all 21 canonical
    features of the training partition, regardless of how many features the
    model was fitted on. The cluster is a property of the DATA - two modules
    that are indistinguishable in the metric suite are not independent
    observations - and reducing the feature set does not make them independent.
    """
    split = make_split(dataset, duplicate_policy, seed=RANDOM_SEED)
    keys = _cluster_key(split.X_train[list(CANONICAL_FEATURES)])
    return keys[oof["row_index"].to_numpy()]


def assert_paired(selected: pd.DataFrame, reference: pd.DataFrame,
                  label: str) -> None:
    """Both frames must describe the same modules, in the same order.

    A paired bootstrap on mis-aligned frames returns a number, and that number
    is meaningless. Checked on every contrast rather than assumed from the fact
    that both phases used the same seeded splitter.
    """
    if len(selected) != len(reference):
        raise SystemExit(
            f"{label}: {len(selected)} selected rows vs {len(reference)} "
            "reference rows; the contrast is not computed."
        )
    for column in ("row_index", "outer_fold", "y_true"):
        if not np.array_equal(selected[column].to_numpy(),
                              reference[column].to_numpy()):
            raise SystemExit(
                f"{label}: tuned and feature-selected out-of-fold frames "
                f"disagree on {column!r}. They do not describe the same "
                "observations, so no paired contrast is computed."
            )


def preflight() -> pd.DataFrame:
    """Every check the analysis depends on, before a single bootstrap runs."""
    if not PHASE8_RESULTS.is_file():
        raise SystemExit(f"{PHASE8_RESULTS} not found. Run Phase 8 first.")
    results = pd.read_csv(PHASE8_RESULTS)

    LOGGER.info("=== PREFLIGHT ===")

    # 1. Design fingerprint still matches the frozen Decision 12 constants.
    manifest = json.loads(PHASE8_MANIFEST.read_text(encoding="utf-8"))
    current = design_fingerprint()
    if manifest.get("design_sha256") != current:
        raise SystemExit(
            f"Phase 8 ran under design {manifest.get('design_sha256', '')[:12]} "
            f"but the constants now hash to {current[:12]}. The results and the "
            "methodology no longer describe the same experiment."
        )
    LOGGER.info("design fingerprint matches the frozen constants: %s",
                current[:16])

    # 2. The reused Phase 7 baselines are byte-identical to what Phase 8 saw.
    changed = []
    for key, record in manifest.get("reused_phase7_baseline", {}).items():
        path = pathlib.Path(str(record["path"]).replace("\\", "/"))
        if not path.is_file():
            changed.append((key, "missing"))
        elif hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            changed.append((key, "content changed"))
    if changed:
        raise SystemExit(
            f"{len(changed)} reused Phase 7 baseline artefact(s) changed since "
            f"Phase 8 ran: {changed[:3]}. The reference arm is no longer the "
            "one the experiment used."
        )
    LOGGER.info("reused Phase 7 baselines verified by SHA-256: %d/%d",
                len(manifest.get("reused_phase7_baseline", {})),
                len(manifest.get("reused_phase7_baseline", {})))

    # 3. Every out-of-fold file the analysis needs exists.
    missing = []
    for dataset, policy, model in itertools.product(DATASETS, DUPLICATE_POLICIES,
                                                    PHASE8_MODELS):
        if not tuned_oof_path(dataset, policy, model, PHASE8_BALANCING).is_file():
            missing.append(f"reference {dataset}/{policy}/{model}")
        for config, _ in PRE_DECLARED_FEATURE_CONTRASTS:
            if not fs_oof_path(dataset, policy, model, config,
                               PHASE8_BALANCING).is_file():
                missing.append(f"{config} {dataset}/{policy}/{model}")
    if missing:
        raise SystemExit(f"{len(missing)} out-of-fold file(s) missing: "
                         f"{missing[:5]}")
    LOGGER.info("out-of-fold files present: 60 reference + 120 feature-selected")

    # 4. No test-set metric anywhere in the Phase 8 results.
    test_columns = [c for c in results.columns if c.startswith("test_")
                    and c not in ("test_size", "test_evaluated")]
    if results["test_evaluated"].any() or not results[test_columns].isna().all().all():
        raise SystemExit("Phase 8 results carry a test-set evaluation")
    LOGGER.info("test set unevaluated: test_evaluated all False, %d test "
                "columns all NaN", len(test_columns))

    # 5. The stored fold-mean AP is reproducible from these out-of-fold files.
    #    This is what proves the files on disk are the ones Phase 8 produced.
    worst = 0.0
    fixed = results[results["threshold_policy"] == "fixed_0.5"]
    for row in fixed.itertuples():
        oof = read_fs_oof(row.dataset, row.duplicate_policy, row.model,
                          row.feature_config, PHASE8_BALANCING)
        fold_mean = float(np.mean([average_precision_from_oof(g)
                                   for _, g in oof.groupby("outer_fold")]))
        worst = max(worst, abs(fold_mean - row.cv_average_precision_mean))
    if worst > 1e-12:
        raise SystemExit(
            f"recomputed fold-mean AP differs from phase8_results.csv by "
            f"{worst:.3e}; the out-of-fold files are not the ones that "
            "produced the results table"
        )
    LOGGER.info("stored AP reproduced from out-of-fold files to %.3e over %d "
                "cells", worst, len(fixed))
    return results


# ---------------------------------------------------------------------------
# The 120 paired contrasts
# ---------------------------------------------------------------------------
def _contrast(dataset: str, policy: str, model: str, config: str) -> dict:
    """One paired contrast: a feature-selected arm against all 21 features."""
    selected = read_fs_oof(dataset, policy, model, config, PHASE8_BALANCING)
    reference = read_tuned_oof(dataset, policy, model, PHASE8_BALANCING)
    label = f"{dataset}/{policy}/{model}/{config}"
    assert_paired(selected, reference, label)

    clusters = cluster_ids_for(dataset, policy, selected)
    prevalence = float(reference["y_true"].mean())
    scale = (1.0 / prevalence) if prevalence else np.nan

    module, p_module = paired_bootstrap_difference(
        selected, reference, average_precision_from_oof,
        n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)
    cluster, p_cluster = paired_bootstrap_difference(
        selected, reference, average_precision_from_oof, cluster_ids=clusters,
        n_resamples=BOOTSTRAP_N_RESAMPLES, seed=RANDOM_SEED)

    ap_reference = average_precision_from_oof(reference)
    ap_selected = average_precision_from_oof(selected)
    return {
        "dataset": dataset, "duplicate_policy": policy, "model": model,
        "feature_config": config, "reference": FEATURE_CONFIG_ALL_21,
        "balancing": PHASE8_BALANCING,
        "family": f"{dataset}|{policy}",
        "n_features": 10 if config == "mi_top_10" else 15,
        "n_features_reference": len(CANONICAL_FEATURES),
        "prevalence": prevalence,
        "ap_reference": ap_reference, "ap_selected": ap_selected,
        "ap_lift_reference": ap_reference / prevalence if prevalence else np.nan,
        "ap_lift_selected": ap_selected / prevalence if prevalence else np.nan,
        "delta_ap": cluster.estimate,
        "delta_ap_lift": cluster.estimate * scale,
        "relative_delta_ap": (cluster.estimate / ap_reference
                              if ap_reference else np.nan),
        # Cluster interval is PRIMARY (Decision 11, inherited by Decision 12).
        "cluster_lower": cluster.lower, "cluster_upper": cluster.upper,
        "cluster_lift_lower": cluster.lower * scale,
        "cluster_lift_upper": cluster.upper * scale,
        "p_cluster_raw": p_cluster,
        # Module-level interval is SECONDARY.
        "module_lower": module.lower, "module_upper": module.upper,
        "p_module_raw": p_module,
        "n_modules": module.n_units, "n_clusters": cluster.n_units,
        "n_resamples": BOOTSTRAP_N_RESAMPLES, "random_seed": RANDOM_SEED,
        "cluster_excludes_zero": bool(cluster.lower > 0 or cluster.upper < 0),
        "module_excludes_zero": bool(module.lower > 0 or module.upper < 0),
        "direction": ("favours_feature_selection" if cluster.estimate > 0
                      else "favours_all_21" if cluster.estimate < 0 else "tie"),
    }


def run_contrasts() -> pd.DataFrame:
    tasks = [(d, p, m, c)
             for d, p, m in itertools.product(DATASETS, DUPLICATE_POLICIES,
                                              PHASE8_MODELS)
             for c, _ in PRE_DECLARED_FEATURE_CONTRASTS]

    done: list[dict] = []
    if PARTIAL.is_file():
        done = pd.read_csv(PARTIAL).to_dict("records")
        seen = {(r["dataset"], r["duplicate_policy"], r["model"],
                 r["feature_config"]) for r in done}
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

    # Holm WITHIN each dataset x duplicate_policy family. m is 12: six models
    # times the two pre-declared contrasts. Decision 11 used m = 6 because
    # tuning had one contrast per model; Decision 12 keeps the same family
    # SHAPE and takes m from the number of comparisons actually performed in
    # it, which is the same rule Decision 10 applied.
    for column in ("cluster", "module"):
        adjusted = (frame.groupby("family")[f"p_{column}_raw"]
                    .transform(lambda s: pd.Series(holm_adjust(list(s)),
                                                   index=s.index)))
        frame[f"p_{column}_holm"] = adjusted

    sizes = frame.groupby("family").size()
    if not (sizes == FEATURE_COMPARISONS_PER_FAMILY).all():
        raise SystemExit(
            f"family sizes {dict(sizes)} do not match Decision 12's frozen "
            f"m = {FEATURE_COMPARISONS_PER_FAMILY}"
        )

    frame["significant_raw"] = frame["p_cluster_raw"] < 0.05
    frame["significant_holm"] = frame["p_cluster_holm"] < 0.05
    return frame


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def contrast_summary(contrasts: pd.DataFrame) -> pd.DataFrame:
    """Compact per model x feature configuration view, for the thesis."""
    return (contrasts.groupby(["feature_config", "model"], observed=True)
            .agg(n_cells=("delta_ap", "size"),
                 mean_delta_ap=("delta_ap", "mean"),
                 median_delta_ap=("delta_ap", "median"),
                 min_delta_ap=("delta_ap", "min"),
                 max_delta_ap=("delta_ap", "max"),
                 mean_relative_delta_ap=("relative_delta_ap", "mean"),
                 mean_delta_ap_lift=("delta_ap_lift", "mean"),
                 mean_ap_reference=("ap_reference", "mean"),
                 mean_ap_selected=("ap_selected", "mean"),
                 n_improved=("delta_ap", lambda s: int((s > 0).sum())),
                 n_significant_raw=("significant_raw", "sum"),
                 n_significant_holm=("significant_holm", "sum"),
                 n_favours_selection=("direction",
                                      lambda s: int((s == "favours_feature_selection").sum())))
            .reset_index())


def dataset_summary(contrasts: pd.DataFrame) -> pd.DataFrame:
    return (contrasts.groupby(["dataset", "duplicate_policy", "feature_config"],
                              observed=True)
            .agg(n_cells=("delta_ap", "size"),
                 prevalence=("prevalence", "first"),
                 mean_delta_ap=("delta_ap", "mean"),
                 median_delta_ap=("delta_ap", "median"),
                 mean_delta_ap_lift=("delta_ap_lift", "mean"),
                 n_improved=("delta_ap", lambda s: int((s > 0).sum())),
                 n_significant_holm=("significant_holm", "sum"),
                 n_clusters=("n_clusters", "first"),
                 n_modules=("n_modules", "first"))
            .reset_index())


def selection_stability() -> pd.DataFrame:
    """How consistently each feature was selected, from the outer folds only.

    Read from the Phase 8 runner's own record rather than recomputed, so this
    table cannot drift from what the experiment did. Frequencies are a record
    of what a univariate filter did - not feature importance, and not a causal
    claim (Decision 12).
    """
    if not PHASE8_SELECTION.is_file():
        raise SystemExit(f"{PHASE8_SELECTION} not found.")
    selection = pd.read_csv(PHASE8_SELECTION)
    return (selection.groupby(["feature_config", "feature"], observed=True)
            .agg(mean_selection_frequency=("selection_frequency", "mean"),
                 n_cells=("selection_frequency", "size"),
                 n_cells_always=("selection_frequency",
                                 lambda s: int((s == 1.0).sum())),
                 n_cells_never=("selection_frequency",
                                lambda s: int((s == 0.0).sum())))
            .reset_index()
            .sort_values(["feature_config", "mean_selection_frequency"],
                         ascending=[True, False]))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_delta_by_config(contrasts: pd.DataFrame) -> None:
    configs = [c for c, _ in PRE_DECLARED_FEATURE_CONTRASTS]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    for ax, policy, title in ((left, DUPLICATE_POLICY_PRIMARY, "Primary track"),
                              (right, DUPLICATE_POLICY_SENSITIVITY,
                               "Sensitivity track (exact duplicates removed)")):
        subset = contrasts[contrasts["duplicate_policy"] == policy]
        data = [subset.loc[subset["feature_config"] == c, "delta_ap"].dropna()
                for c in configs]
        parts = ax.boxplot(data, patch_artist=True, widths=0.5,
                           medianprops={"color": viz.INK_PRIMARY, "linewidth": 1.6},
                           flierprops={"marker": ".", "markersize": 4,
                                       "markerfacecolor": viz.INK_MUTED,
                                       "markeredgecolor": "none"})
        for patch, config in zip(parts["boxes"], configs, strict=True):
            patch.set_facecolor(CONFIG_COLORS[config])
            patch.set_alpha(0.5)
            patch.set_edgecolor(viz.INK_SECONDARY)
        for i, values in enumerate(data, start=1):
            ax.scatter(np.full(len(values), i)
                       + np.linspace(-0.13, 0.13, len(values)), values, s=13,
                       color=viz.INK_SECONDARY, alpha=0.55, edgecolors="none",
                       zorder=3)
        ax.axhline(0, color=viz.COLOR_DEFECTIVE, linewidth=1.4, linestyle="--")
        ax.set_xticks(range(1, len(configs) + 1), configs, fontsize=9)
        ax.set_title(title, fontsize=10)
    left.set_ylabel("delta AP vs all 21 features")
    fig.suptitle("Change in average precision from mutual-information feature "
                 "selection", fontsize=12, fontweight="bold")
    viz.annotate_source(fig, "scripts/08_statistical_analysis.py  |  dashed "
                             "line = no change; above it selection helps")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    viz.save(fig, "phase8_delta_ap_by_config")


def figure_intervals(contrasts: pd.DataFrame) -> None:
    configs = [c for c, _ in PRE_DECLARED_FEATURE_CONTRASTS]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), sharex=True)
    for ax, config in zip(axes, configs, strict=True):
        frame = (contrasts[contrasts["feature_config"] == config]
                 .sort_values(["dataset", "duplicate_policy", "model"]))
        for i, row in enumerate(frame.itertuples()):
            colour = (viz.COLOR_DEFECTIVE if row.significant_holm
                      else viz.INK_MUTED)
            ax.plot([row.cluster_lower, row.cluster_upper], [i, i],
                    color=colour, linewidth=1.6, zorder=2)
            ax.scatter(row.delta_ap, i, s=20, color=colour, zorder=3,
                       edgecolors=viz.SURFACE, linewidths=0.7)
        ax.axvline(0, color=viz.INK_SECONDARY, linewidth=1.1, linestyle="--")
        ax.set_yticks(range(len(frame)),
                      [f"{r.dataset[:3]}/{r.duplicate_policy[:4]}/{r.model}"
                       for r in frame.itertuples()], fontsize=5.5)
        ax.invert_yaxis()
        ax.set_title(f"{config} vs all_21_features", fontsize=10)
        ax.set_xlabel("delta AP (95% cluster interval)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Feature-selection contrasts, paired on identical out-of-fold "
                 "observations", fontsize=12, fontweight="bold")
    viz.annotate_source(fig, "scripts/08_statistical_analysis.py  |  orange "
                             "survives Holm within its dataset x policy family "
                             "(m=12); cluster bootstrap, 2000 resamples, seed 42")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    viz.save(fig, "phase8_delta_ap_intervals")


def figure_model_effects(contrasts: pd.DataFrame) -> None:
    pivot = (contrasts.pivot_table(index="model", columns="feature_config",
                                   values="delta_ap", aggfunc="mean")
             .reindex(list(PHASE8_MODELS)))
    configs = [c for c, _ in PRE_DECLARED_FEATURE_CONTRASTS]
    fig, ax = plt.subplots(figsize=(10.5, 5))
    positions = np.arange(len(pivot))
    width = 0.36
    for offset, config in zip((-width / 2, width / 2), configs, strict=True):
        ax.bar(positions + offset, pivot[config].to_numpy(), width * 0.92,
               color=CONFIG_COLORS[config], edgecolor=viz.SURFACE,
               linewidth=1.1, label=config)
    ax.axhline(0, color=viz.INK_SECONDARY, linewidth=1.0)
    ax.set_xticks(positions, pivot.index, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("mean delta AP vs all 21 features")
    ax.set_title("Feature-selection effect by model (10 dataset x policy cells "
                 "each)", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2)
    viz.annotate_source(fig, "scripts/08_statistical_analysis.py")
    fig.tight_layout()
    viz.save(fig, "phase8_model_effects")


def figure_selection_stability(stability: pd.DataFrame) -> None:
    pivot = (stability.pivot_table(index="feature", columns="feature_config",
                                   values="mean_selection_frequency")
             .reindex(list(CANONICAL_FEATURES)))
    fig, ax = plt.subplots(figsize=(8.4, 7.4))
    image = ax.imshow(pivot.to_numpy(), cmap="YlGnBu", vmin=0.0, vmax=1.0,
                      aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, fontsize=9)
    ax.set_yticks(range(len(pivot.index)), pivot.index, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.to_numpy()[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color=viz.SURFACE if value > 0.6 else viz.INK_PRIMARY)
    ax.set_title("How often each metric was selected\n"
                 "(mean over 60 dataset x policy x model cells, 5 outer folds "
                 "each)", fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    viz.annotate_source(fig, "scripts/08_statistical_analysis.py  |  a record "
                             "of what a univariate filter did - NOT feature "
                             "importance and not a causal claim")
    fig.tight_layout()
    viz.save(fig, "phase8_selection_stability")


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

    summary = contrast_summary(contrasts)
    summary.to_csv(TABLES_DIR / "phase8_contrast_summary.csv", index=False)
    by_dataset = dataset_summary(contrasts)
    by_dataset.to_csv(TABLES_DIR / "phase8_dataset_summary.csv", index=False)
    stability = selection_stability()
    stability.to_csv(TABLES_DIR / "phase8_selection_stability.csv", index=False)

    figure_delta_by_config(contrasts)
    figure_intervals(contrasts)
    figure_model_effects(contrasts)
    figure_selection_stability(stability)

    # --- console --------------------------------------------------------
    LOGGER.info("\n===== CONTRASTS =====")
    LOGGER.info("total: %d (%d families x %d)", len(contrasts),
                contrasts["family"].nunique(), FEATURE_COMPARISONS_PER_FAMILY)
    for config, group in contrasts.groupby("feature_config"):
        LOGGER.info("%-10s n=%3d | mean dAP %+.4f | median %+.4f | improved "
                    "%2d/%d | raw p<.05 %2d | Holm p<.05 %2d",
                    config, len(group), group["delta_ap"].mean(),
                    group["delta_ap"].median(), int((group["delta_ap"] > 0).sum()),
                    len(group), int(group["significant_raw"].sum()),
                    int(group["significant_holm"].sum()))

    LOGGER.info("\n===== BY MODEL =====\n%s", summary.round(4).to_string(index=False))

    survivors = contrasts[contrasts["significant_holm"]].sort_values("delta_ap")
    LOGGER.info("\n===== SURVIVING HOLM (m=%d per family) =====",
                FEATURE_COMPARISONS_PER_FAMILY)
    if len(survivors):
        LOGGER.info("\n%s", survivors[
            ["dataset", "duplicate_policy", "model", "feature_config",
             "delta_ap", "cluster_lower", "cluster_upper", "p_cluster_holm",
             "direction"]].round(4).to_string(index=False))
        LOGGER.info("direction: %s", survivors["direction"].value_counts().to_dict())
    else:
        LOGGER.info("none")

    LOGGER.info("\n===== INTERVAL AGREEMENT =====")
    LOGGER.info("cluster CI excludes zero: %d | module CI excludes zero: %d | "
                "disagreements: %d",
                int(contrasts["cluster_excludes_zero"].sum()),
                int(contrasts["module_excludes_zero"].sum()),
                int((contrasts["cluster_excludes_zero"]
                     != contrasts["module_excludes_zero"]).sum()))
    LOGGER.info("Practical-significance threshold in force: %s",
                PRACTICAL_SIGNIFICANCE_THRESHOLD)
    LOGGER.info("Models trained: 0. Test-set evaluations: 0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
