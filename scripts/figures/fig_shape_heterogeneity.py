"""
Shape heterogeneity: per-smear mean vs SD of circularity and extent, by class,
with marginal densities and single-statistic AUCs. Reads the clean feature tables.

Run:  uv run scripts/figures/fig_shape_heterogeneity.py
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_auc_score

from anerbc import plotting
from anerbc.analysis import load_clean_smears
from anerbc.plotting import CLASS_COLORS, INK

SHOW = {"circularity": "Circularity", "extent": "Extent"}


def main():
    cells, y, _, features = load_clean_smears()

    def auc1(v):                                   # single-statistic AUC, direction-free
        a = roc_auc_score(y, v)
        return max(a, 1 - a)

    plotting.style(grid="white", font_scale=1.0)
    fig = plt.figure(figsize=(10, 4.4))
    outer = fig.add_gridspec(1, 2, wspace=0.3)
    for k, (f, fname) in enumerate(SHOW.items()):
        v = [c[:, features.index(f)] for c in cells]
        m = np.array([x.mean() for x in v])
        s = np.array([x.std() for x in v])
        g = outer[k].subgridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], hspace=0.05, wspace=0.05)
        ax, top, right = fig.add_subplot(g[1, 0]), fig.add_subplot(g[0, 0]), fig.add_subplot(g[1, 1])
        for cls, (name, col) in CLASS_COLORS.items():
            sel = y == cls
            ax.scatter(m[sel], s[sel], s=10, color=col, alpha=0.55, edgecolor="none", label=name)
            sns.kdeplot(x=m[sel], ax=top, color=col, fill=True, alpha=0.25, linewidth=1.5)
            sns.kdeplot(y=s[sel], ax=right, color=col, fill=True, alpha=0.25, linewidth=1.5)
        ax.set_xlabel(f"Mean {fname.lower()} per smear")
        ax.set_ylabel(f"SD of {fname.lower()} per smear")
        top.set_xlim(ax.get_xlim())
        right.set_ylim(ax.get_ylim())
        for a_ in (top, right):
            a_.set_xticks([])
            a_.set_yticks([])
            a_.set_xlabel("")
            a_.set_ylabel("")
            sns.despine(ax=a_, left=True, bottom=True)
        top.set_title(f"{'AB'[k]}  {fname}", loc="left", fontsize=10, weight="bold", color=INK)
        top.text(1.0, 0.55, f"mean: AUC {auc1(m):.2f}", transform=top.transAxes, ha="right", fontsize=8.5, color=INK)
        right.text(0.5, 1.02, f"SD:\nAUC {auc1(s):.2f}", transform=right.transAxes, ha="center", va="bottom",
                   fontsize=8.5, color=INK)
        sns.despine(ax=ax)
        if k == 0:
            ax.legend(frameon=False, loc="upper left", markerscale=1.8)
    plotting.save(fig, "figure_shape_heterogeneity")


if __name__ == "__main__":
    main()
