"""Shared figure style."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
# fixed order: a method keeps its colour in every figure
SERIES = ["#257de0", "#f47230", "#00b894"]
BLUE, RED, MID = "#257de0", "#ec4647", "#efefef"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#338ced", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", [BLUE, MID, RED])


def use() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
            "lines.linewidth": 2,
            "legend.frameon": False,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
