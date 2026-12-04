"""
Table 4 figure: AUC per outer fold (dots) with mean ± SD, for the summary-statistic
baselines and the best CNN / MLP. Reads the runs in outputs/runs/main directly.

Run:  uv run scripts/figures/fig_model_auc.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from anerbc import plotting
from anerbc.analysis import table4_entries
from anerbc.plotting import INK, INPUT_COLORS


def main():
    entries = table4_entries()
    long = pd.concat([pd.DataFrame({"Model": e["label"], "Input": e["input"], "AUC": e["folds"]["auc"]})
                      for e in entries], ignore_index=True)
    order = long.groupby("Model")["AUC"].mean().sort_values(ascending=False).index

    plotting.style()
    fig, ax = plt.subplots(figsize=(6.5, 0.55 * len(order) + 1.2))
    sns.stripplot(data=long, y="Model", x="AUC", hue="Input", order=order, palette=INPUT_COLORS,
                  size=3.5, alpha=0.35, jitter=0.15, legend=False, ax=ax)
    sns.pointplot(data=long, y="Model", x="AUC", hue="Input", order=order, palette=INPUT_COLORS,
                  errorbar="sd", linestyle="none", markers="o", markersize=7, err_kws={"linewidth": 2},
                  capsize=0.2, dodge=False, ax=ax)
    means = long.groupby("Model")["AUC"].mean()
    for i, m in enumerate(order):
        ax.text(1.02, i, f"{means[m]:.3f}", va="center", fontsize=9, color=INK,
                transform=ax.get_yaxis_transform())
    ax.set_xlim(long["AUC"].min() - 0.01, long["AUC"].max() + 0.01)
    ax.set_xlabel("AUC (outer folds, mean ± SD)")
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    ax.legend(title="", loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    sns.despine(left=True)
    fig.tight_layout()
    plotting.save(fig, "figure_table4_auc")


if __name__ == "__main__":
    main()
