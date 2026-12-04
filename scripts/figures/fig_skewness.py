"""
Skewness ablation: summary-statistic models with vs without per-smear skewness,
with the best CNN (ECF) as a reference line.
Reads outputs/tables/skew_ablation.csv (run scripts/analysis/tables.py first).

Run:  uv run scripts/figures/fig_skewness.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

from anerbc import paths, plotting
from anerbc.analysis import load_run
from anerbc.plotting import GREY, INK, LIGHT, MUTED

ORDER = ["XGBoost", "Logistic regression", "Random forest", "MLP"]
SHADES = ["#b7d3f2", "#1f5aa6"]
LABELS = ["Mean, SD, median", "+ skewness"]


def main():
    S = pd.read_csv(paths.TABLES / "skew_ablation.csv").set_index("model").loc[ORDER].reset_index()
    cnn = load_run(paths.MAIN / "ecf_CNN")
    best_cnn = roc_auc_score(cnn["y"], cnn["p"])          # same AUC definition (seed-averaged OOF)

    plotting.style()
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    y = np.arange(len(S))[::-1]
    for yi, (_, r) in zip(y, S.iterrows()):
        ax.plot([r["without"], r["with"]], [yi, yi], color=LIGHT, lw=2, zorder=1)
        for v, c in zip([r["without"], r["with"]], SHADES):
            ax.scatter(v, yi, s=70, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(1.03, yi, f"{r['d']:+.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
                color=INK if r["lo"] > 0 else MUTED)       # grey = 95% CI includes 0
    ax.text(1.03, y[0] + 0.75, "Δ skewness", transform=ax.get_yaxis_transform(), fontsize=8.5, weight="bold", color=INK)
    ax.text(1.03, -0.95, "grey: 95% CI includes 0", transform=ax.get_yaxis_transform(), fontsize=7.5, color=MUTED)

    ax.axvline(best_cnn, color=GREY, lw=1, ls="--", zorder=0)
    ax.text(best_cnn, y[-1] - 0.6, f"best CNN (ECF) {best_cnn:.3f}", ha="right", va="center",
            fontsize=7.5, color="#6f6e68")
    ax.set_yticks(y)
    ax.set_yticklabels(S["model"])
    ax.set_xlim(0.88, 0.95)
    ax.set_ylim(y[-1] - 0.9, y[0] + 0.5)
    ax.set_xlabel("AUC (summary statistics of 5 features, out-of-fold)")
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=8, label=l) for c, l in zip(SHADES, LABELS)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.5)
    sns.despine(left=True)
    fig.tight_layout()
    plotting.save(fig, "figure_skewness")


if __name__ == "__main__":
    main()
