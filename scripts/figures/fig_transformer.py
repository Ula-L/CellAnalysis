"""
Transformer figure (main text):
    A  Stage 1 occlusion - which features the model needs
    B  Stage 2 occlusion - which part of each feature's distribution it needs
    C  Stage 2 attention - where it looks (same layout as B)
Reads outputs/runs/transformer.

Run:  uv run scripts/figures/fig_transformer.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from anerbc import paths, plotting
from anerbc.analysis import FEATURE_NAMES
from anerbc.plotting import BLUE, GREY, INK, LIGHT

STAGE2 = ["area", "aspect_ratio", "circularity"]
REGIONS = {"MEAN": "Mean", "SD": "SD", "below-1sd": "Lower tail (< −1 SD)",
           "-1sd..mean": "Lower centre", "mean..+1sd": "Upper centre", "above+1sd": "Upper tail (> +1 SD)"}


def read(folder):
    occ = pd.read_csv(paths.TRANSFORMER / folder / "occlusion_summary.csv").set_index("token")
    att = pd.read_csv(paths.TRANSFORMER / folder / "attention_matrix_all.csv").set_index("looking \\ looked_at")
    return occ, att.loc["CLS"].drop("CLS")


def main():
    occ1, _ = read("transformer_test1_hist")
    occ1 = occ1.sort_values("mean_drop")
    O, A = {}, {}
    for f in STAGE2:
        occ, att = read(f"transformer_test2_{f}_relative")
        O[FEATURE_NAMES[f]] = [occ.loc[f"{f}_{k}", "mean_drop"] for k in REGIONS]
        A[FEATURE_NAMES[f]] = [att[f"{f}_{k}"] for k in REGIONS]
    O = pd.DataFrame(O, index=REGIONS.values())
    A = pd.DataFrame(A, index=REGIONS.values())

    plotting.style(grid="white", font_scale=1.0)
    fig = plt.figure(figsize=(9, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.5, wspace=0.08)
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    ax = axes[0]
    y = np.arange(len(occ1))
    ax.errorbar(occ1["mean_drop"], y, xerr=occ1["std_drop"], fmt="none", ecolor=LIGHT, elinewidth=2)
    ax.scatter(occ1["mean_drop"], y, s=50, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([FEATURE_NAMES[t] for t in occ1.index])
    ax.set_xlabel("AUC drop when feature is masked\n(mean ± SD over folds)")
    ax.set_title("A  Which features matter", loc="left", fontsize=10, weight="bold", color=INK)
    ax.grid(axis="x", color="#e1e0d9")
    sns.despine(ax=ax, left=True)

    sns.heatmap(O, ax=axes[1], cmap="Blues", vmin=0, vmax=max(0.05, O.values.max()), annot=True, fmt="+.3f",
                annot_kws={"fontsize": 8.5}, cbar=False, linewidths=2, linecolor="white")
    axes[1].set_title("B  What the model needs\n(AUC drop when masked)", loc="left", fontsize=10,
                      weight="bold", color=INK)
    sns.heatmap(A, ax=axes[2], cmap="Greys", vmin=0.08, vmax=0.28, annot=True, fmt=".2f",
                annot_kws={"fontsize": 8.5}, cbar=False, linewidths=2, linecolor="white")
    axes[2].set_title("C  Where the model looks\n(attention weight)", loc="left", fontsize=10,
                      weight="bold", color=INK)
    for ax in axes[1:]:
        ax.tick_params(left=False, bottom=False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    axes[2].set_yticklabels([])
    plotting.save(fig, "figure_transformer")


if __name__ == "__main__":
    main()
