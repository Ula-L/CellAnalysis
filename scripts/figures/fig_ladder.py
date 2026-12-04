"""
Ladder figure: AUC of mean -> + spread -> + tails, for all features and each feature.
Reads outputs/tables/ladder.csv (run scripts/analysis/ladder.py first).

Run:  uv run scripts/figures/fig_ladder.py
(was notebook cell 39; numbers are now read from the CSV instead of typed in)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from anerbc import paths, plotting
from anerbc.plotting import INK, LIGHT, MUTED

STEPS = [("mean", "Mean"), ("spread", "+ spread (SD)"), ("tails", "+ tails (±1 SD)")]
SHADES = ["#b7d3f2", "#5f9ee6", "#1f5aa6"]          # one hue, light -> dark = step order
ROWS = ["All five features", "Area", "Aspect ratio", "Circularity", "Solidity", "Extent"]


def main():
    L = pd.read_csv(paths.TABLES / "ladder.csv")
    L = L[L.variant == "tails_1sd"].set_index("row").loc[ROWS].reset_index()

    plotting.style()
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    y = np.arange(len(L))[::-1].astype(float)
    y[0] += 0.35                                          # small gap under the all-features row
    for yi, (_, r) in zip(y, L.iterrows()):
        vals = [r[k] for k, _ in STEPS]
        ax.plot(vals, [yi] * 3, color=LIGHT, lw=2, zorder=1)
        for v, c in zip(vals, SHADES):
            ax.scatter(v, yi, s=70, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        for x, d, lo in [(1.03, r["ds"], r["ds_lo"]), (1.19, r["dt"], r["dt_lo"])]:
            ax.text(x, yi, f"{d:+.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
                    color=INK if lo > 0 else MUTED)          # grey = 95% CI includes 0
    ax.text(1.03, y[0] + 0.75, "Δ spread", transform=ax.get_yaxis_transform(), fontsize=8.5, weight="bold", color=INK)
    ax.text(1.19, y[0] + 0.75, "Δ tails", transform=ax.get_yaxis_transform(), fontsize=8.5, weight="bold", color=INK)
    ax.text(1.03, -0.75, "grey: 95% CI includes 0", transform=ax.get_yaxis_transform(), fontsize=7.5, color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels(L["row"])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.axhline((y[0] + y[1]) / 2, color="#e1e0d9", lw=1)
    ax.set_xlim(0.48, 0.96)
    ax.set_xlabel("AUC (logistic regression, out-of-fold)")
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=8, label=l) for c, (_, l) in zip(SHADES, STEPS)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5)
    sns.despine(left=True)
    fig.tight_layout()
    plotting.save(fig, "figure_ladder")


if __name__ == "__main__":
    main()
