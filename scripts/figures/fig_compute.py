"""
AUC vs training time per model, each point labelled with the model's size.
Colour = input type, marker = device the fold ran on.

Run:  uv run scripts/figures/fig_compute.py
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator

from anerbc import plotting
from anerbc.analysis import resources_table
from anerbc.plotting import GREY, INK, INPUT_COLORS

MARKERS = {"CPU": "o", "GPU": "^"}
NUDGE = {"RF": (-8, 0), "CNN (histogram)": (8, -13), "CNN (quantiles)": (-8, 11),
         "CNN (ECF)": (8, 8), "CNN (shuffled cells)": (8, -11)}   # label offsets in points


def main():
    d = resources_table()
    d["Input"] = np.where(d["Model"].str.contains("summary"), "Summary statistics", "Distributional")
    d["Label"] = d["Model"].str.replace(" (summary)", "", regex=False)
    trees = d["Model"].str.startswith(("RF", "XGBoost"))
    d["Size (unit)"] = [f"{n:,.0f} {'tree nodes' if t else 'weights'}" for n, t in zip(d["Size"], trees)]

    plotting.style()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for _, r in d.iterrows():
        ax.scatter(r["Train time (s)"], r["AUC"], s=80, marker=MARKERS[r["Device"]],
                   color=INPUT_COLORS[r["Input"]], edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy = NUDGE.get(r["Label"], (8, 0))
        ax.annotate(f"{r['Label']}\n{r['Size (unit)']}", (r["Train time (s)"], r["AUC"]),
                    xytext=(dx, dy), textcoords="offset points", ha="left" if dx > 0 else "right",
                    va="center", fontsize=7.5, color=INK, linespacing=1.1)

    ax.set_xscale("log")
    ticks = [0.03, 0.1, 0.3, 1, 3, 10]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlim(d["Train time (s)"].min() / 1.6, d["Train time (s)"].max() * 3.5)
    ax.set_xlabel("Training time per model (s, log scale)")
    ax.set_ylabel("AUC (mean over outer folds)")
    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=8, label=k) for k, c in INPUT_COLORS.items()]
    handles += [Line2D([], [], marker=m, ls="", color=GREY, markersize=8, label=k) for k, m in MARKERS.items()]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=8.5)
    sns.despine()
    fig.tight_layout()
    plotting.save(fig, "figure_compute")


if __name__ == "__main__":
    main()
