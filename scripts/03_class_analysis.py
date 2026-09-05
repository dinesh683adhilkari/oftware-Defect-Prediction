"""Phase 3: class imbalance analysis.

Outputs
-------
reports/tables/class_balance.csv
reports/figures/class_distribution.png

Investigation only - no data is modified and no model is trained.

Usage
-----
    python scripts/03_class_analysis.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from sdp import plotting as viz
from sdp.config import TABLES_DIR, ensure_directories
from sdp.datasets import PRIMARY_DATASETS, load_dataset
from sdp.eda import class_balance
from sdp.logging_utils import get_logger

LOGGER = get_logger("sdp.eda.class", log_file="03_class_analysis.log")


def figure_class_distribution(balance: pd.DataFrame) -> None:
    """Two panels: composition, and why accuracy is not a usable metric.

    The left panel is proportional rather than absolute: JM1 is twenty times the
    size of CM1, so an absolute-count chart would compress the four smaller
    datasets into unreadable slivers and hide the very comparison the panel is
    for. Absolute counts are printed on the bars instead, and each dataset's n
    appears in its axis label, so no magnitude information is lost.

    The right panel is the argument, not decoration: it puts the majority-class
    baseline accuracy beside the defect rate, so the reader sees directly that a
    detector which finds nothing still scores 79-93%.
    """
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 4.4))
    names = balance["dataset"].tolist()
    labels = [f"{n}  (n={int(r):,})"
              for n, r in zip(names, balance["n_rows"], strict=True)]
    positions = list(range(len(names)))

    # --- left: proportional composition ----------------------------------
    pct_neg = balance["pct_non_defective"].to_numpy()
    pct_pos = balance["pct_defective"].to_numpy()
    n_neg = balance["n_non_defective"].to_numpy()
    n_pos = balance["n_defective"].to_numpy()

    ax_left.barh(positions, pct_neg, color=viz.COLOR_NON_DEFECTIVE,
                 edgecolor=viz.SURFACE, linewidth=1.5, label="non-defective")
    ax_left.barh(positions, pct_pos, left=pct_neg, color=viz.COLOR_DEFECTIVE,
                 edgecolor=viz.SURFACE, linewidth=1.5, label="defective")

    for i in positions:
        ax_left.text(pct_neg[i] / 2, i, f"{n_neg[i]:,}", ha="center", va="center",
                     fontsize=8, color="white", fontweight="bold")
        ax_left.text(min(pct_neg[i] + pct_pos[i] / 2, 96.5), i, f"{n_pos[i]:,}",
                     ha="center", va="center", fontsize=8, color="white",
                     fontweight="bold")

    ax_left.set_yticks(positions, labels)
    ax_left.invert_yaxis()
    ax_left.set_xlabel("percent of modules")
    ax_left.set_xlim(0, 100)
    ax_left.grid(axis="y", visible=False)
    ax_left.set_title("Class composition (bar labels are absolute counts)", pad=24)
    ax_left.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2)

    # --- right: defect rate vs majority baseline --------------------------
    rate = balance["pct_defective"].to_numpy()
    baseline = balance["majority_baseline_accuracy_pct"].to_numpy()

    ax_right.bar([p - 0.2 for p in positions], rate, width=0.38,
                 color=viz.COLOR_DEFECTIVE, edgecolor=viz.SURFACE, linewidth=1.5,
                 label="defect rate (what must be found)")
    ax_right.bar([p + 0.2 for p in positions], baseline, width=0.38,
                 color=viz.INK_MUTED, edgecolor=viz.SURFACE, linewidth=1.5,
                 label="accuracy of a 'never defective' classifier")

    for i, (r, b) in enumerate(zip(rate, baseline, strict=True)):
        ax_right.text(i - 0.2, r + 1.5, f"{r:.1f}%", ha="center", fontsize=7.5,
                      color=viz.INK_SECONDARY)
        ax_right.text(i + 0.2, b + 1.5, f"{b:.1f}%", ha="center", fontsize=7.5,
                      color=viz.INK_SECONDARY)

    ax_right.set_xticks(positions, names)
    ax_right.set_ylabel("percent")
    ax_right.set_ylim(0, 104)
    ax_right.set_title("Why accuracy is not the selection metric", pad=38)
    ax_right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=1)

    fig.suptitle("Class imbalance across the five primary datasets",
                 fontsize=12, fontweight="bold")
    viz.annotate_source(fig, "scripts/03_class_analysis.py  |  data/raw (frozen, checksummed)")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    viz.save(fig, "class_distribution")


def main() -> int:
    ensure_directories()
    viz.apply_style()

    records = [class_balance(load_dataset(spec), spec.name) for spec in PRIMARY_DATASETS]
    balance = pd.DataFrame(records)
    balance.to_csv(TABLES_DIR / "class_balance.csv", index=False)

    figure_class_distribution(balance)

    display = balance[["dataset", "n_rows", "n_non_defective", "n_defective",
                       "pct_defective", "imbalance_ratio_neg_per_pos",
                       "majority_baseline_accuracy_pct"]].round(2)
    LOGGER.info("\n===== CLASS BALANCE =====\n%s", display.to_string(index=False))
    LOGGER.info("A majority-class classifier attains the accuracy in the last column "
                "while achieving 0%% recall on defective modules.")
    LOGGER.info("Wrote class_balance.csv and class_distribution.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
