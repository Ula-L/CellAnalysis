"""
ROC curves for the main models.
    figure_roc           seed-averaged OOF ROC, full + zoom on the top-left corner
    figure_roc_per_seed  one ROC per split seed, one panel per model
Dots = mean sensitivity / specificity at the Youden threshold chosen within training folds.

Run:  uv run scripts/figures/fig_roc.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from anerbc import paths, plotting
from anerbc.analysis import load_run
from anerbc.plotting import LIGHT

MODELS = {   # label: (folder in outputs/runs/main, colour)
    "CNN (ECF)":           ("ecf_CNN",                           "#2a78d6"),
    "CNN (histogram)":     ("hist_CNN",                          "#5f9ee6"),
    "MLP (histogram)":     ("hist_MLP",                          "#898781"),
    "XGBoost (summary)":   ("baselines_mean_sd_median_skew_XGB", "#eb6834"),
    "Log. reg. (summary)": ("baselines_mean_sd_median_skew_LR",  "#3d3d3a"),
}


def roc_seed_averaged():
    plotting.style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for label, (folder, col) in MODELS.items():
        r = load_run(paths.MAIN / folder)
        fpr, tpr, _ = roc_curve(r["y"], r["p"])
        auc = roc_auc_score(r["y"], r["p"])
        sens, spec = r["folds"]["sensitivity"].mean(), r["folds"]["specificity"].mean()
        for ax in axes:
            ax.plot(fpr, tpr, color=col, lw=1.8, label=f"{label}  {auc:.3f}")
            ax.scatter(1 - spec, sens, color=col, s=40, edgecolor="white", linewidth=1.2, zorder=3)
    for ax in axes:
        ax.plot([0, 1], [0, 1], color=LIGHT, lw=0.8, ls="--")
        ax.set_xlabel("False positive rate (1 − specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
    axes[0].set_title("ROC curves", weight="bold")
    axes[1].set_xlim(0, 0.3)
    axes[1].set_ylim(0.7, 1.0)
    axes[1].set_title("Zoom: top-left corner", weight="bold")
    axes[0].legend(title="AUC (seed-averaged OOF)", loc="lower right", frameon=False, fontsize=8.5)
    fig.text(0.5, -0.02, "Dots: mean sensitivity / specificity at the Youden threshold chosen within training folds.",
             ha="center", fontsize=8.5, color="#6f6e68")
    fig.tight_layout()
    plotting.save(fig, "figure_roc")


def roc_per_seed():
    plotting.style(font_scale=1.0)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(3.2 * len(MODELS), 3.6), sharey=True)
    rows = []
    for ax, (label, (folder, col)) in zip(axes, MODELS.items()):
        for s in paths.SEEDS:
            oof = pd.read_csv(paths.MAIN / folder / f"oof_probs_seed{s}.csv")
            res = pd.read_csv(paths.MAIN / folder / f"results_seed{s}.csv")
            fpr, tpr, _ = roc_curve(oof["y"], oof["prob"])
            sens, spec = res["sensitivity"].mean(), res["specificity"].mean()
            ax.plot(fpr, tpr, color=col, lw=1, alpha=0.6)
            ax.scatter(1 - spec, sens, color=col, s=25, edgecolor="white", linewidth=0.8, zorder=3)
            rows.append({"model": label, "seed": s, "auc": roc_auc_score(oof["y"], oof["prob"]),
                         "sens": sens, "spec": spec})
        ax.set_xlim(0, 0.3)
        ax.set_ylim(0.6, 1.0)
        ax.set_title(label, weight="bold", fontsize=9.5)
        ax.set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    fig.text(0.5, -0.04, "Lines: one ROC curve per seed (pooled over that seed's 5 outer folds). "
             "Dots: that seed's mean sensitivity / specificity at the Youden threshold chosen within training folds.",
             ha="center", fontsize=8, color="#6f6e68")
    fig.tight_layout()
    plotting.save(fig, "figure_roc_per_seed")
    print(pd.DataFrame(rows).groupby("model")[["auc", "sens", "spec"]].agg(["mean", "std"]).round(3))


def main():
    roc_seed_averaged()
    roc_per_seed()


if __name__ == "__main__":
    main()
