"""Phase 10: summarise the SHAP artefacts into tables and figures (Decision 14).

Reads the 60 `.npz` artefacts written by `10_run_explainability.py`. Fits
nothing, explains nothing, and emits **no performance metric** — Phase 10 must
not become a channel through which model selection happens.

Outputs
-------
reports/tables/phase10_feature_importance.csv   1,260 rows (60 cells x 21)
reports/tables/phase10_model_summary.csv        60 rows
reports/tables/phase10_rank_agreement.csv       300 rows
reports/figures/phase10_importance_by_model.png
reports/figures/phase10_importance_heatmap.png
reports/figures/phase10_direction_consistency.png
reports/figures/phase10_beeswarm_<model>__<duplicate_policy>.png   (12)

What may and may not be compared
--------------------------------
Raw SHAP magnitudes are **not** comparable across models or datasets: the six
models sit on different output scales, the SVM's attributions are
decision-function margins rather than probability-scale contributions, and
prevalence ranges from 6.99% to 28.00%. Every cross-cell statement here is
therefore made in **normalised importance**, **within-cell rank**, **signed
direction** or **rank concordance**. No pooled ranking is produced.

Beeswarm panels use a **free x-axis per dataset** for the same reason: a shared
axis would assert a cross-dataset magnitude comparison the methodology forbids.
"""

from __future__ import annotations

import argparse
import itertools
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sdp import plotting as viz
from sdp.config import FIGURES_DIR, TABLES_DIR, ensure_directories
from sdp.datasets import CANONICAL_FEATURES
from sdp.experiment import EXPLAINABILITY_DIR
from sdp.explainability import assert_no_performance_fields, feature_importance
from sdp.logging_utils import get_logger
from sdp.policy import (
    DUPLICATE_POLICIES,
    EXPLAINABILITY_ARTEFACTS,
    EXPLAINABILITY_IMPORTANCE_ROWS,
    PHASE10_DATASETS,
    PHASE10_MODELS,
)

LOGGER = get_logger("sdp.phase10.summary", log_file="10_summarise_explanations.log")

FEATURES = list(CANONICAL_FEATURES)
IMPORTANCE = TABLES_DIR / "phase10_feature_importance.csv"
MODEL_SUMMARY = TABLES_DIR / "phase10_model_summary.csv"
RANK_AGREEMENT = TABLES_DIR / "phase10_rank_agreement.csv"


def load_cells(directory=None) -> dict[tuple[str, str, str], dict]:
    """Every persisted artefact, keyed by cell."""
    target = directory if directory is not None else EXPLAINABILITY_DIR
    cells = {}
    for path in sorted(target.glob("*.npz")):
        with np.load(path, allow_pickle=True) as data:
            payload = {key: data[key] for key in data.files}
        key = (str(payload["dataset"]), str(payload["duplicate_policy"]),
               str(payload["model"]))
        names = [str(n) for n in payload["feature_names"]]
        if names != FEATURES:
            raise SystemExit(
                f"{path.name}: feature names differ from CANONICAL_FEATURES")
        cells[key] = payload
    return cells


def build_importance(cells: dict) -> pd.DataFrame:
    frames = []
    for (dataset, policy, model), payload in cells.items():
        frames.append(feature_importance(
            payload["shap_values"], dataset=dataset, duplicate_policy=policy,
            model=model, n_explained=int(payload["shap_values"].shape[0]),
            n_background=int(len(payload["background_index"]))))
    frame = pd.concat(frames, ignore_index=True)
    assert_no_performance_fields(frame.columns)
    return frame


def build_model_summary(cells: dict, importance: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, policy, model), payload in cells.items():
        cell = importance[(importance.dataset == dataset)
                          & (importance.duplicate_policy == policy)
                          & (importance.model == model)].sort_values("rank")
        top5 = list(cell.head(5)["feature"])
        share = float(cell.head(5)["normalized_importance"].sum())
        rows.append({
            "dataset": dataset, "duplicate_policy": policy, "model": model,
            "explainer": str(payload["explainer"]),
            "n_explained": int(payload["shap_values"].shape[0]),
            "n_background": int(len(payload["background_index"])),
            "top1_feature": top5[0], "top5_features": "|".join(top5),
            # Concentration: how much of the total attribution the top five
            # features carry. A scale-free description, not a quality score.
            "top5_share_of_importance": share,
            "n_features_above_1pct": int(
                (cell["normalized_importance"] > 0.01).sum()),
            "seed": int(payload["seed"]),
            "shap_version": str(payload["shap_version"]),
            "design_sha256": str(payload["design_sha256"]),
            "test_evaluated": False,
        })
    frame = pd.DataFrame(rows)
    assert_no_performance_fields(frame.columns)
    return frame


def build_rank_agreement(importance: pd.DataFrame) -> pd.DataFrame:
    """Three clearly defined families of pairwise rank comparisons.

    No pooled ranking is produced. Each row answers one question:
    * `model_pair` - do different models rank the metrics alike on one cell?
    * `policy_pair` - does de-duplication change the ranking?
    * `dataset_pair` - do the same metrics matter across projects?
    """
    ranks = importance.set_index(
        ["dataset", "duplicate_policy", "model", "feature"])["rank"]

    def vector(dataset, policy, model):
        return np.array([ranks[(dataset, policy, model, f)] for f in FEATURES])

    rows = []

    # 15 model pairs x 10 cells = 150
    for dataset, policy in itertools.product(PHASE10_DATASETS, DUPLICATE_POLICIES):
        for a, b in itertools.combinations(PHASE10_MODELS, 2):
            rho = spearmanr(vector(dataset, policy, a),
                            vector(dataset, policy, b)).statistic
            rows.append({"comparison_type": "model_pair", "dataset_a": dataset,
                         "dataset_b": dataset, "policy_a": policy,
                         "policy_b": policy, "model_a": a, "model_b": b,
                         "spearman_rho": rho})

    # 5 datasets x 6 models = 30 policy pairs
    for dataset, model in itertools.product(PHASE10_DATASETS, PHASE10_MODELS):
        a, b = DUPLICATE_POLICIES
        rho = spearmanr(vector(dataset, a, model),
                        vector(dataset, b, model)).statistic
        rows.append({"comparison_type": "policy_pair", "dataset_a": dataset,
                     "dataset_b": dataset, "policy_a": a, "policy_b": b,
                     "model_a": model, "model_b": model, "spearman_rho": rho})

    # 10 dataset pairs x 6 models x 2 policies = 120
    for (da, db), model, policy in itertools.product(
            itertools.combinations(PHASE10_DATASETS, 2), PHASE10_MODELS,
            DUPLICATE_POLICIES):
        rho = spearmanr(vector(da, policy, model),
                        vector(db, policy, model)).statistic
        rows.append({"comparison_type": "dataset_pair", "dataset_a": da,
                     "dataset_b": db, "policy_a": policy, "policy_b": policy,
                     "model_a": model, "model_b": model, "spearman_rho": rho})

    frame = pd.DataFrame(rows)
    assert_no_performance_fields(frame.columns)
    return frame


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_importance_by_model(importance: pd.DataFrame) -> None:
    pivot = (importance.pivot_table(index="feature", columns="model",
                                    values="normalized_importance",
                                    aggfunc="mean")
             .reindex(index=FEATURES, columns=list(PHASE10_MODELS)))
    order = pivot.mean(axis=1).sort_values().index
    pivot = pivot.reindex(order)

    fig, ax = plt.subplots(figsize=(10, 8))
    positions = np.arange(len(pivot))
    height = 0.8 / len(PHASE10_MODELS)
    for offset, model in enumerate(PHASE10_MODELS):
        ax.barh(positions + offset * height, pivot[model].to_numpy(), height,
                label=model, edgecolor=viz.SURFACE, linewidth=0.4)
    ax.set_yticks(positions + 0.4 - height / 2, pivot.index, fontsize=8)
    ax.set_xlabel("normalised importance (mean over 10 dataset x policy cells)")
    ax.set_title("Feature importance by model", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3,
              fontsize=8)
    viz.annotate_source(fig, "scripts/10_summarise_explanations.py  |  "
                             "normalised within each cell; raw SHAP "
                             "magnitudes are not comparable across models")
    fig.tight_layout()
    viz.save(fig, "phase10_importance_by_model")


def figure_importance_heatmap(importance: pd.DataFrame) -> None:
    importance = importance.assign(
        cell=importance["dataset"] + "\n" + importance["duplicate_policy"].str[:4]
        + "\n" + importance["model"].str[:12])
    pivot = (importance.pivot_table(index="feature", columns="cell",
                                    values="rank")
             .reindex(FEATURES))
    fig, ax = plt.subplots(figsize=(18, 7))
    image = ax.imshow(pivot.to_numpy(), cmap="YlGnBu_r", aspect="auto",
                      vmin=1, vmax=len(FEATURES))
    ax.set_yticks(range(len(pivot.index)), pivot.index, fontsize=8)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, fontsize=4,
                  rotation=90)
    ax.set_title("Within-cell feature rank (1 = most important)", fontsize=11)
    fig.colorbar(image, ax=ax, fraction=0.012, pad=0.01, label="rank")
    viz.annotate_source(fig, "scripts/10_summarise_explanations.py  |  ranks "
                             "are within-cell and therefore comparable; raw "
                             "magnitudes are not")
    fig.tight_layout()
    viz.save(fig, "phase10_importance_heatmap")


def figure_direction_consistency(importance: pd.DataFrame) -> None:
    """How often each feature pushes predicted risk the same way."""
    signed = importance.copy()
    signed["direction"] = np.sign(signed["signed_mean_shap"])
    summary = (signed.groupby("feature")["direction"]
               .agg(positive=lambda s: int((s > 0).sum()),
                    negative=lambda s: int((s < 0).sum()),
                    n="size").reindex(FEATURES))
    summary["consistency"] = (summary[["positive", "negative"]].max(axis=1)
                              / summary["n"])
    summary = summary.sort_values("consistency")

    fig, ax = plt.subplots(figsize=(9, 8))
    positions = np.arange(len(summary))
    ax.barh(positions, summary["positive"], color=viz.COLOR_DEFECTIVE,
            label="raises predicted risk", edgecolor=viz.SURFACE, linewidth=0.5)
    ax.barh(positions, -summary["negative"], color=viz.COLOR_NON_DEFECTIVE,
            label="lowers predicted risk", edgecolor=viz.SURFACE, linewidth=0.5)
    ax.axvline(0, color=viz.INK_SECONDARY, linewidth=1.0)
    ax.set_yticks(positions, summary.index, fontsize=8)
    ax.set_xlabel("number of the 60 cells (left = lowers, right = raises)")
    ax.set_title("Direction consistency of each metric across all 60 cells",
                 pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2,
              fontsize=8.5)
    viz.annotate_source(fig, "scripts/10_summarise_explanations.py  |  sign of "
                             "the mean SHAP value; direction is comparable "
                             "across cells, magnitude is not")
    fig.tight_layout()
    viz.save(fig, "phase10_direction_consistency")


def figure_beeswarms(cells: dict) -> list[str]:
    """12 systematic beeswarms: every model x every duplicate policy.

    Decision 14 fixed this convention before any result existed, so no model
    can be singled out after the fact. Each dataset panel carries its own
    x-axis because raw SHAP magnitudes are not comparable across datasets.
    """
    import shap

    written = []
    for model, policy in itertools.product(PHASE10_MODELS, DUPLICATE_POLICIES):
        fig, axes = plt.subplots(1, len(PHASE10_DATASETS), figsize=(22, 6.5))
        drew = False
        for ax, dataset in zip(axes, PHASE10_DATASETS, strict=True):
            payload = cells.get((dataset, policy, model))
            if payload is None:
                ax.set_axis_off()
                continue
            plt.sca(ax)
            explanation = shap.Explanation(
                values=payload["shap_values"], data=payload["X_explained"],
                feature_names=FEATURES)
            shap.plots.beeswarm(explanation, max_display=12, show=False,
                                plot_size=None, color_bar=False)
            ax.set_title(dataset, fontsize=10)
            ax.set_xlabel("SHAP value", fontsize=8)
            drew = True
        if not drew:
            plt.close(fig)
            continue
        fig.suptitle(f"{model} - {policy}  (free x-axis per dataset: raw SHAP "
                     "magnitudes are not cross-dataset comparable)",
                     fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0.02, 1, 0.93))
        name = f"phase10_beeswarm_{model}__{policy}"
        viz.save(fig, name)
        written.append(name)
    return written


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    viz.apply_style()

    cells = load_cells()
    if not cells:
        raise SystemExit(
            f"no artefacts in {EXPLAINABILITY_DIR}. Run "
            "`python scripts/10_run_explainability.py` first.")
    LOGGER.info("Loaded %d cell artefact(s) (expected %d).", len(cells),
                EXPLAINABILITY_ARTEFACTS)

    if args.figures_only:
        importance = pd.read_csv(IMPORTANCE)
    else:
        importance = build_importance(cells)
        importance.to_csv(IMPORTANCE, index=False)
        build_model_summary(cells, importance).to_csv(MODEL_SUMMARY, index=False)
        if len(cells) == EXPLAINABILITY_ARTEFACTS:
            build_rank_agreement(importance).to_csv(RANK_AGREEMENT, index=False)
        else:
            LOGGER.warning("Rank agreement needs all %d cells; skipping.",
                           EXPLAINABILITY_ARTEFACTS)

    figure_importance_by_model(importance)
    figure_importance_heatmap(importance)
    figure_direction_consistency(importance)
    beeswarms = figure_beeswarms(cells)

    LOGGER.info("importance rows: %d (expected %d)", len(importance),
                EXPLAINABILITY_IMPORTANCE_ROWS)
    LOGGER.info("beeswarm figures: %d (expected 12)", len(beeswarms))
    LOGGER.info("No performance metric emitted. Test-set evaluations: 0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
