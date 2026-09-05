"""Figure style and palette for publication-quality static figures.

Design decisions
----------------
* **Two-slot categorical palette** (blue / orange) for the only categorical
  encoding in this study: non-defective vs defective. The pair was checked with
  a colour-vision-deficiency validator before use - worst-pair CVD Delta-E 24.7
  (protan), normal-vision Delta-E 33.6, both classes >= 3:1 contrast against the
  chart surface. Identity is never carried by colour alone: every figure with two
  classes also carries a legend, and most carry direct labels.
* **Diverging blue-grey-red** for correlation heatmaps. Correlation has a
  meaningful zero, so it needs a diverging map with a neutral midpoint, not a
  sequential or rainbow map - a rainbow map invents visual structure that is not
  in the data.
* **Single (light) mode.** These figures are destined for a printed report, so
  one surface is committed to explicitly rather than half-supporting a dark mode.
* **Recessive grid and axes**, thin marks, no chartjunk.

The module deliberately owns no analysis logic - it only draws.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Agg: figures are written to disk from scripts, never displayed interactively.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from sdp.config import FIGURES_DIR  # noqa: E402

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8983"
GRID = "#e5e4e0"

#: Categorical slots 1 and 2. Order is fixed: class 0 then class 1.
COLOR_NON_DEFECTIVE = "#2a78d6"   # blue
COLOR_DEFECTIVE = "#eb6834"       # orange
CLASS_COLORS: dict[int, str] = {0: COLOR_NON_DEFECTIVE, 1: COLOR_DEFECTIVE}
CLASS_LABELS: dict[int, str] = {0: "non-defective", 1: "defective"}

#: Third slot, used only where a non-class series is needed (e.g. "raw" vs "D''").
COLOR_ACCENT = "#1baf7a"          # aqua

#: Status colours, used for flagging severity in diagnostic figures only.
STATUS_CRITICAL = "#d03b3b"
STATUS_WARNING = "#fab219"

#: Diverging map for correlations: blue (-1) -> neutral grey (0) -> red (+1).
CORRELATION_CMAP = LinearSegmentedColormap.from_list(
    "sdp_diverging", ["#0d366b", "#2a78d6", "#f0efec", "#e34948", "#8f1f1e"]
)

#: Sequential single-hue map for magnitudes that have a true zero.
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "sdp_sequential", ["#cde2fb", "#5598e7", "#2a78d6", "#184f95", "#0d366b"]
)


def apply_style() -> None:
    """Install the project's matplotlib rcParams. Idempotent."""
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "axes.facecolor": SURFACE,
        "axes.edgecolor": INK_SECONDARY,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK_PRIMARY,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,          # grid behind the data, always
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "font.size": 9,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
    })


def save(fig: plt.Figure, name: str, *, subdir: str | None = None) -> Path:
    """Save a figure as PNG under ``reports/figures`` and close it.

    Closing matters: these scripts produce dozens of figures, and matplotlib
    keeps every unclosed figure alive in memory.
    """
    directory = FIGURES_DIR if subdir is None else FIGURES_DIR / subdir
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def annotate_source(fig: plt.Figure, text: str) -> None:
    """Add a small provenance caption. Every figure states what produced it."""
    fig.text(0.005, 0.002, text, fontsize=6.5, color=INK_MUTED,
             ha="left", va="bottom")
