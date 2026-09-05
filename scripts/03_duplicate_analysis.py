"""Phase 3: duplicate, conflicting-label and near-duplicate investigation.

This is the most consequential part of Phase 3. Duplicate rows interact badly
with random train/test splitting: an exact duplicate can appear in the training
and the test partition simultaneously, so part of the reported test score is
measuring memorisation. Feature-identical rows carrying opposite labels are
worse still - no deterministic classifier can get both right, so they impose a
ceiling on achievable accuracy.

Outputs
-------
reports/tables/duplicate_analysis.csv        one row per dataset, incl. hypotheticals
reports/tables/conflict_analysis.csv         one row per conflicting-label group
reports/tables/near_duplicate_analysis.csv   one row per dataset
reports/eda/conflicts_<DATASET>.csv          per-dataset conflict detail
reports/figures/duplicate_structure.png
reports/figures/near_duplicate_curves.png

NOTHING IS REMOVED. The "hyp_*" columns describe what *would* happen under a
policy; choosing a policy is the researcher's decision, taken in Phase 4.

Usage
-----
    python scripts/03_duplicate_analysis.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sdp import plotting as viz
from sdp.config import EDA_DIR, TABLES_DIR, TARGET_COLUMN, ensure_directories
from sdp.datasets import PRIMARY_DATASETS, load_dataset
from sdp.eda import (
    NEAR_DUPLICATE_THRESHOLDS,
    conflict_detail,
    duplicate_analysis,
    near_duplicate_analysis,
    nearest_other_neighbour,
    robust_scaled_matrix,
)
from sdp.logging_utils import get_logger

LOGGER = get_logger("sdp.eda.duplicates", log_file="03_duplicate_analysis.log")

#: Validated categorical slots 1-3 (blue / orange / aqua).
#: A blue-orange-red stack was tried first and rejected: the validator scored
#: orange vs red at Delta-E 7.1 for normal vision, below the 15 floor.
STACK_COLORS = (viz.COLOR_NON_DEFECTIVE, viz.COLOR_DEFECTIVE, viz.COLOR_ACCENT)

LINE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")


def figure_duplicate_structure(dupes: pd.DataFrame) -> None:
    """Decompose each dataset's rows, then show the hypothetical policy outcomes."""
    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(11.5, 8.2))
    names = dupes["dataset"].tolist()
    positions = list(range(len(names)))

    # --- top: what the rows actually are ---------------------------------
    conflict = dupes["n_conflict_rows"].to_numpy()
    consistent = (dupes["n_rows_in_feature_identical_groups"].to_numpy() - conflict)
    singleton = (dupes["n_rows"].to_numpy()
                 - dupes["n_rows_in_feature_identical_groups"].to_numpy())
    total = dupes["n_rows"].to_numpy()

    pct = lambda a: 100.0 * a / total  # noqa: E731 - local shorthand

    ax_top.barh(positions, pct(singleton), color=STACK_COLORS[0],
                edgecolor=viz.SURFACE, linewidth=1.5,
                label="unique feature vector (appears once)")
    ax_top.barh(positions, pct(consistent), left=pct(singleton), color=STACK_COLORS[1],
                edgecolor=viz.SURFACE, linewidth=1.5,
                label="repeated feature vector, labels agree")
    ax_top.barh(positions, pct(conflict), left=pct(singleton) + pct(consistent),
                color=STACK_COLORS[2], edgecolor=viz.SURFACE, linewidth=1.5,
                hatch="///", label="repeated feature vector, labels CONFLICT")

    for i in positions:
        if pct(singleton)[i] > 8:
            ax_top.text(pct(singleton)[i] / 2, i, f"{singleton[i]:,}", ha="center",
                        va="center", fontsize=8, color="white", fontweight="bold")
        if pct(consistent)[i] > 8:
            ax_top.text(pct(singleton)[i] + pct(consistent)[i] / 2, i,
                        f"{consistent[i]:,}", ha="center", va="center",
                        fontsize=8, color="white", fontweight="bold")
        if conflict[i]:
            ax_top.text(101, i, f"{conflict[i]:,} conflicting", ha="left",
                        va="center", fontsize=7.5, color=viz.INK_SECONDARY)

    ax_top.set_yticks(positions, [f"{n}  (n={t:,})" for n, t in
                                  zip(names, total, strict=True)])
    ax_top.invert_yaxis()
    ax_top.set_xlim(0, 100)
    ax_top.set_xlabel("percent of rows")
    ax_top.grid(axis="y", visible=False)
    ax_top.set_title("What the rows actually are", pad=58)
    ax_top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=1)

    # --- bottom: hypothetical policies ------------------------------------
    width = 0.26
    scenarios = [
        ("A: keep all rows", dupes["n_rows"], dupes["defect_pct"], STACK_COLORS[0]),
        ("B: drop exact duplicates", dupes["hyp_b_rows_drop_exact_dupes"],
         dupes["hyp_b_defect_pct"], STACK_COLORS[1]),
        ("C: drop duplicates + conflict groups",
         dupes["hyp_c_rows_drop_dupes_and_conflicts"],
         dupes["hyp_c_defect_pct"], STACK_COLORS[2]),
    ]
    for offset, (label, rows, defect_pct, color) in zip((-width, 0, width), scenarios,
                                                        strict=True):
        xs = [p + offset for p in positions]
        ax_bottom.bar(xs, rows.to_numpy(), width=width * 0.92, color=color,
                      edgecolor=viz.SURFACE, linewidth=1.2, label=label)
        for x, r, d in zip(xs, rows.to_numpy(), defect_pct.to_numpy(), strict=True):
            ax_bottom.text(x, r * 1.06, f"{d:.1f}%", ha="center", fontsize=7,
                           color=viz.INK_SECONDARY, rotation=90)

    ax_bottom.set_yscale("log")
    ax_bottom.set_xticks(positions, names)
    ax_bottom.set_ylabel("rows retained (log scale)")
    ax_bottom.set_ylim(top=ax_bottom.get_ylim()[1] * 4)
    ax_bottom.set_title(
        "Hypothetical de-duplication policies - NOT applied "
        "(bar labels give the resulting defect rate)", pad=40)
    ax_bottom.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3)

    fig.suptitle("Duplicate and conflicting-label structure",
                 fontsize=12, fontweight="bold")
    viz.annotate_source(
        fig, "scripts/03_duplicate_analysis.py  |  investigation only - no rows removed")
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    viz.save(fig, "duplicate_structure")


def figure_near_duplicate_curves(distances: dict[str, np.ndarray]) -> None:
    """Cumulative share of rows within a given robust-scaled distance of a neighbour."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    for (name, values), color in zip(distances.items(), LINE_COLORS, strict=False):
        ordered = np.sort(values)
        share = 100.0 * np.arange(1, len(ordered) + 1) / len(ordered)
        ax.plot(ordered, share, color=color, label=name)
        # Direct end-label: three of these hues sit below 3:1 on a light surface,
        # so identity must not rest on colour alone.
        cut = np.searchsorted(ordered, 2.0)
        if 0 < cut < len(ordered):
            ax.text(2.03, share[cut - 1], name, color=color, fontsize=8,
                    va="center", fontweight="bold")

    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(0, 2.4)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Euclidean distance to nearest other row (robust-scaled units, symlog)")
    ax.set_ylabel("cumulative percent of rows")
    ax.set_title("Near-duplicate density after exact duplicates are removed", pad=10)
    for threshold in (0.1, 0.5):
        ax.axvline(threshold, color=viz.INK_MUTED, linewidth=0.8, linestyle=":")
        ax.text(threshold, 101, f"{threshold:g}", ha="center", fontsize=7,
                color=viz.INK_MUTED)
    ax.legend(loc="lower right")

    viz.annotate_source(
        fig, "scripts/03_duplicate_analysis.py  |  exact duplicates removed first; "
             "rows with missing values excluded")
    fig.tight_layout()
    viz.save(fig, "near_duplicate_curves")


def nearest_neighbour_distances(df: pd.DataFrame) -> np.ndarray:
    """Distances used by the figure, via the same helpers the table uses."""
    Z, _, _ = robust_scaled_matrix(df.drop_duplicates())
    distances, _ = nearest_other_neighbour(Z)
    return distances


def main() -> int:
    ensure_directories()
    viz.apply_style()

    frames = {spec.name: load_dataset(spec) for spec in PRIMARY_DATASETS}

    # --- duplicate decomposition + hypotheticals ---------------------------
    dupes = pd.DataFrame([duplicate_analysis(df, name) for name, df in frames.items()])
    dupes.to_csv(TABLES_DIR / "duplicate_analysis.csv", index=False)

    # --- conflicting-label groups ------------------------------------------
    details = []
    for name, df in frames.items():
        detail = conflict_detail(df, name)
        detail.to_csv(EDA_DIR / f"conflicts_{name}.csv", index=False)
        details.append(detail)
    conflicts = pd.concat(details, ignore_index=True)
    conflicts.to_csv(TABLES_DIR / "conflict_analysis.csv", index=False)

    # --- near duplicates ----------------------------------------------------
    near = pd.DataFrame([near_duplicate_analysis(df, name) for name, df in frames.items()])
    near.to_csv(TABLES_DIR / "near_duplicate_analysis.csv", index=False)

    figure_duplicate_structure(dupes)
    figure_near_duplicate_curves(
        {name: nearest_neighbour_distances(df) for name, df in frames.items()}
    )

    # --- console ------------------------------------------------------------
    LOGGER.info("\n===== DUPLICATE STRUCTURE =====\n%s", dupes[[
        "dataset", "n_rows", "n_exact_duplicate_rows", "pct_exact_duplicate_rows",
        "n_distinct_feature_vectors", "largest_group_size", "n_consistent_groups",
        "n_conflict_groups", "n_conflict_rows"]].round(2).to_string(index=False))

    LOGGER.info("\n===== HYPOTHETICAL POLICIES (not applied) =====\n%s", dupes[[
        "dataset", "n_rows", "defect_pct",
        "hyp_b_rows_drop_exact_dupes", "hyp_b_pct_removed", "hyp_b_defect_pct",
        "hyp_c_rows_drop_dupes_and_conflicts", "hyp_c_pct_removed", "hyp_c_defect_pct",
    ]].round(2).to_string(index=False))

    LOGGER.info("\n===== CONFLICT GROUP MAJORITY DIRECTION (diagnostic only) =====\n%s",
                dupes[["dataset", "n_conflict_groups",
                       "conflict_groups_majority_defective",
                       "conflict_groups_majority_non_defective",
                       "conflict_groups_tied"]].to_string(index=False))

    near_columns = ["dataset", "n_rows_after_exact_dedup", "n_rows_analysed",
                    "nn_distance_median"]
    near_columns += [f"pct_within_{t:g}" for t in NEAR_DUPLICATE_THRESHOLDS]
    LOGGER.info("\n===== NEAR-DUPLICATE DENSITY =====\n%s",
                near[near_columns].round(3).to_string(index=False))

    disagree = ["dataset"] + [f"label_disagree_pct_within_{t:g}"
                              for t in NEAR_DUPLICATE_THRESHOLDS]
    LOGGER.info("\n===== LABEL DISAGREEMENT AMONG NEAR-DUPLICATE PAIRS (%%) =====\n%s",
                near[disagree].round(2).to_string(index=False))

    largest = conflicts.nlargest(8, "n_rows")[
        ["dataset", "group_id", "n_rows", "n_defective", "n_non_defective", "loc", "v(g)"]]
    LOGGER.info("\n===== LARGEST CONFLICT GROUPS =====\n%s", largest.to_string(index=False))
    LOGGER.info("Total conflicting-label groups across all primary datasets: %d",
                len(conflicts))
    LOGGER.info("No rows were removed. Target column inspected: %s", TARGET_COLUMN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
