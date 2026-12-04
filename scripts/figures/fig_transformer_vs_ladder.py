"""
Two independent methods, same question: which statistic does the model need?
Transformer token occlusion (blue) vs logistic-regression drop-one (orange),
for area, aspect ratio and circularity.
Reads outputs/runs/transformer and outputs/tables/ladder_drop_one.csv
(run scripts/analysis/ladder.py first).

Run:  uv run scripts/figures/fig_transformer_vs_ladder.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from anerbc import paths, plotting
from anerbc.plotting import BLUE, GREY, INK, ORANGE

FEATURES = {"area": "Area", "aspect_ratio": "Aspect ratio", "circularity": "Circularity"}
COMPONENTS = {"mean": ("MEAN", "Mean"), "sd": ("SD", "SD"),
              "lo": ("below-1sd", "Lower tail (< −1 SD)"), "hi": ("above+1sd", "Upper tail (> +1 SD)")}


def main():
    lr = pd.read_csv(paths.TABLES / "ladder_drop_one.csv")
    rows = []
    for f, fname in FEATURES.items():
        occ = pd.read_csv(paths.TRANSFORMER / f"transformer_test2_{f}_relative" / "occlusion_summary.csv"
                          ).set_index("token")
        for c, (tok, label) in COMPONENTS.items():
            l = lr[(lr.feature == f) & (lr.component == c)].iloc[0]
            rows.append({"Feature": fname, "Component": label,
                         "lr": l["drop"], "lr_lo": l["lo"], "lr_hi": l["hi"],
                         "tr": occ.loc[f"{f}_{tok}", "mean_drop"], "tr_sd": occ.loc[f"{f}_{tok}", "std_drop"]})
    D = pd.DataFrame(rows)

    plotting.style(font_scale=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    labels = [lab for _, lab in COMPONENTS.values()]
    y = np.arange(len(labels))[::-1]
    off = 0.14
    for ax, fname in zip(axes, FEATURES.values()):
        d = D[D.Feature == fname].set_index("Component").loc[labels]
        ax.errorbar(d["tr"], y + off, xerr=d["tr_sd"], fmt="o", color=BLUE, ecolor="#9cc3ef",
                    elinewidth=2, markersize=6.5, markeredgecolor="white")
        ax.errorbar(d["lr"], y - off, xerr=[d["lr"] - d["lr_lo"], d["lr_hi"] - d["lr"]], fmt="o", color=ORANGE,
                    ecolor="#f4b393", elinewidth=2, markersize=6.5, markeredgecolor="white")
        ax.axvline(0, color=GREY, lw=0.8)
        for b in y[:-1] - 0.5:                       # separator between statistics
            ax.axhline(b, color="#d6d5cc", lw=1)
        ax.set_ylim(y[-1] - 0.5, y[0] + 0.5)
        ax.set_title(fname, fontsize=10, weight="bold", color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("AUC drop when removed")
    sns.despine(left=True)
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, markersize=7,
                      label="Transformer: token masked (mean ± SD over folds)"),
               Line2D([], [], marker="o", ls="", color=ORANGE, markersize=7,
                      label="Logistic regression: statistic removed (95% CI)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=2, frameon=False, fontsize=8.5)
    plotting.save(fig, "figure_transformer_vs_ladder")


if __name__ == "__main__":
    main()
