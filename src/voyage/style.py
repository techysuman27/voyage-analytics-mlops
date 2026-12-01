"""
Chart style used by every chart in the project (notebooks and scripts alike).

One fixed colour per entity everywhere, checked with a colour-blindness validator:
  * flight class is ORDERED (economic < premium < first), so it gets a light→dark blue ramp;
  * gender labels are categories, so they get three distinct hues;
  * baselines are drawn in a recessive grey, models in blue.
Thin marks, hairline grid, no dual axes.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, GREEN, VIOLET, RED = "#e87ba4", "#008300", "#6250d6", "#e34948"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
DARK_BLUE = "#104281"
CLASS_COLORS = {"economic": "#86b6ef", "premium": "#2a78d6", "firstClass": "#104281"}
CLASS_ORDER = list(CLASS_COLORS)
GENDER_COLORS = {"female": AQUA, "male": VIOLET, "none": YELLOW}
GENDER_ORDER = list(GENDER_COLORS)
SEQ_BLUE = mpl.colors.LinearSegmentedColormap.from_list(
    "seq_blue", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV_RED_BLUE = mpl.colors.LinearSegmentedColormap.from_list(
    "div_red_blue", ["#a32d2d", "#e34948", "#f7c1c1", "#f0efec", "#b7d3f6", "#3987e5", "#104281"])

RC = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "font.size": 10, "legend.frameon": False, "figure.dpi": 110, "lines.linewidth": 2,
}


def apply() -> None:
    plt.rcParams.update(RC)


def legend_patches(ax, colors: dict, **kwargs):
    """Legend with one coloured square per label, e.g. {"economic": "#86b6ef"}."""
    handles = [mpl.patches.Patch(color=c, label=label) for label, c in colors.items()]
    return ax.legend(handles=handles, **kwargs)


def save(fig, path: Path, show: bool = False) -> Path:
    """Tidy the layout and save the chart as a PNG (150 dpi)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return path


apply()
