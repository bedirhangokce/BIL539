"""Shared matplotlib style (validated categorical palette, recessive axes)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT, TEXT2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SPLIT_SHADE = {"train": "#ffffff", "val": "#f1f0ec", "test": "#e4e3df"}


def apply():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "axes.linewidth": 0.6,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    })
