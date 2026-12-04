"""Shared figure style: colours and saving."""

import matplotlib
matplotlib.use("Agg")                     # scripts save figures, never show them
import matplotlib.pyplot as plt
import seaborn as sns

from anerbc import paths

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, GREY, MUTED, LIGHT = "#3d3d3a", "#898781", "#a3a29a", "#c3c2b7"
INPUT_COLORS = {"Distributional": BLUE, "Summary statistics": ORANGE}
CLASS_COLORS = {0: ("Healthy", BLUE), 1: ("Anemic", ORANGE)}


def style(grid="whitegrid", font_scale=1.1):
    sns.set_theme(style=grid, context="paper", font_scale=font_scale)


def save(fig, name):
    """Save as PNG and PDF in outputs/figures/."""
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(paths.FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {paths.FIGURES / name}.png/.pdf")
