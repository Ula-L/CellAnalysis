"""
Transformer detail figure (supplementary): occlusion (top row) and attention from
CLS (bottom row) for Stage 1 and each Stage 2 feature, with per-fold spread.
Reads outputs/runs/transformer.

Run:  uv run scripts/figures/fig_transformer_detail.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from anerbc import paths, plotting
from anerbc.analysis import FEATURE_NAMES
from anerbc.plotting import BLUE, GREY, INK, LIGHT, MUTED

PANELS = [  # (title, folder, kind)
    ("Stage 1: features",     "transformer_test1_hist",                  "features"),
    ("Stage 2: area",         "transformer_test2_area_relative",         "regions"),
    ("Stage 2: aspect ratio", "transformer_test2_aspect_ratio_relative", "regions"),
    ("Stage 2: circularity",  "transformer_test2_circularity_relative",  "regions"),
]
REGION_NAMES = {"MEAN": "Mean", "SD": "SD", "below-1sd": "< −1 SD", "-1sd..mean": "−1 SD to mean",
                "mean..+1sd": "mean to +1 SD", "above+1sd": "> +1 SD"}


def load(folder, kind):
    occ = pd.read_csv(paths.TRANSFORMER / folder / "occlusion_summary.csv")
    att = pd.read_csv(paths.TRANSFORMER / folder / "attention_matrix_all.csv").set_index("looking \\ looked_at")
    cls = att.loc["CLS"].drop("CLS")                                   # what the prediction attends to
    occ["attention"] = occ["token"].map(cls)
    if kind == "features":
        occ["label"] = occ["token"].map(FEATURE_NAMES)
        occ = occ.sort_values("mean_drop", ascending=False)
    else:
        occ["key"] = occ["token"].str.split("_").str[-1]
        occ["label"] = occ["key"].map(REGION_NAMES)
        occ = occ.set_index("key").loc[list(REGION_NAMES)].reset_index()  # fixed region order
    return occ, 1 / (len(cls) + 1)                                      # uniform attention incl. CLS


def main():
    plotting.style(font_scale=1.0)
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5.4), sharex="row",
                             gridspec_kw={"height_ratios": [1, 1], "hspace": 0.45, "wspace": 0.85})
    for j, (title, folder, kind) in enumerate(PANELS):
        d, uniform = load(folder, kind)
        yy = np.arange(len(d))[::-1]
        ax = axes[0, j]                    # occlusion: AUC drop when the token is masked
        pos = d["mean_drop"] - d["std_drop"] > 0
        ax.errorbar(d["mean_drop"], yy, xerr=d["std_drop"], fmt="none", ecolor=LIGHT, elinewidth=2, zorder=1)
        ax.scatter(d["mean_drop"], yy, s=45, color=np.where(pos, BLUE, MUTED), edgecolor="white",
                   linewidth=1.2, zorder=3)
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set_yticks(yy)
        ax.set_yticklabels(d["label"])
        ax.set_title(title, fontsize=9.5, weight="bold", color=INK)
        ax.grid(axis="y", visible=False)
        ax = axes[1, j]                    # attention from CLS (last layer), dashed = uniform
        ax.scatter(d["attention"], yy, s=45, color=GREY, edgecolor="white", linewidth=1.2, zorder=3)
        ax.axvline(uniform, color=GREY, lw=0.8, ls="--")
        ax.text(uniform, yy[0] + 0.6, "uniform", ha="center", va="bottom", fontsize=7, color="#6f6e68")
        ax.set_yticks(yy)
        ax.set_yticklabels(d["label"])
        ax.grid(axis="y", visible=False)
    for ax in axes[0]:
        ax.set_xlabel("AUC drop when masked", fontsize=8.5)
    for ax in axes[1]:
        ax.set_xlabel("Attention from CLS", fontsize=8.5)
    fig.text(0.0, 0.73, "Occlusion", fontsize=9.5, weight="bold", color=INK, va="center")
    fig.text(0.0, 0.27, "Attention", fontsize=9.5, weight="bold", color=INK, va="center")
    sns.despine(left=True)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.93, bottom=0.1)
    plotting.save(fig, "figure_transformer_detail")


if __name__ == "__main__":
    main()
