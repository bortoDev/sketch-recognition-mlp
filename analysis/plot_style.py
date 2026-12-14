"""Shared chart style for the figures in this repository (Inter font if installed, white surface, fixed palette)."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in font_manager.findSystemFonts():
    if "Inter" in f: font_manager.fontManager.addfont(f)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0","#f47230","#00b894","#f2a600","#ee7fac","#008a17","#6a4ce2","#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#cccccc"
mpl.rcParams.update({
    "font.family": "Inter", "font.size": 10.5, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 150, "lines.linewidth": 2,
    "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
})
FIGURES = Path(__file__).resolve().parent.parent / "img"

def note(fig, text, y=0.01):
    fig.text(0.01, y, text, fontsize=8.5, color=INK2)
def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
