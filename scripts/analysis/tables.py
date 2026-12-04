"""
Every results table, read from the finished runs in outputs/runs/.

Writes to outputs/tables/:
    table_1_cnn.csv, table_2_mlp.csv     representations per model (ΔAUC vs ECF)
    table_3_cnn_vs_mlp.csv               CNN − MLP per representation
    table_4.csv                          summary baselines vs best CNN / MLP
    table_4_fold_auc.csv                 per-fold AUCs behind the Table 4 figure
    table_5_resources.csv                size and compute (numeric)
    table_5_resources_clean.csv          the same, formatted for the paper
    skew_ablation.csv                    summary baselines with vs without skewness
    robustness.csv                       clean vs raw (border + merged cells kept)

Run:  uv run scripts/analysis/tables.py
(was notebook cells 17, 33, 34, 36, 38 and 50)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from anerbc import paths
from anerbc.analysis import (BASELINES, check_same_smears, fmt_ci, load_run, paired_ci,
                             resources_table, table4_entries)

METRICS = {"auc": "AUC", "bal_acc": "Bal. acc.", "sensitivity": "Sens.", "specificity": "Spec.", "mcc": "MCC"}
ALL_REPS = {"ecf": "ECF", "quant": "Quantiles", "hist": "Histogram", "shuf": "Shuffled cells (control)"}
REF = "ecf"


def mean_sd(summary, key):
    return f"{summary.loc[key, 'mean']:.3f} ± {summary.loc[key, 'std_folds']:.3f}"


def save(df, name, title):
    print(f"\n{title}\n{df.to_string(index=False)}")
    df.to_csv(paths.TABLES / name, index=False)


def tables_1_to_3():
    runs = {(t, m): load_run(paths.MAIN / f"{t}_{m}") for t in ALL_REPS for m in ("CNN", "MLP")}
    runs = {k: v for k, v in runs.items() if v is not None}
    if not runs:
        print("no representation runs found, skipping tables 1-3")
        return
    check_same_smears(runs.values())

    for number, model in [(1, "CNN"), (2, "MLP")]:
        ref = runs.get((REF, model))
        rows = []
        for t, name in ALL_REPS.items():
            r = runs.get((t, model))
            if r is None:
                continue
            row = {"Representation": name, **{lab: mean_sd(r["summary"], k) for k, lab in METRICS.items()}}
            row[f"ΔAUC vs {ALL_REPS[REF]} [95% CI]"] = (
                "—" if t == REF or ref is None else fmt_ci(*paired_ci(r["y"], ref["p"], r["p"])))
            rows.append(row)
        save(pd.DataFrame(rows), f"table_{number}_{model.lower()}.csv", f"Table {number}. {model}")

    rows = [{"Representation": name,
             "AUC CNN": f"{runs[(t, 'CNN')]['summary'].loc['auc', 'mean']:.3f}",
             "AUC MLP": f"{runs[(t, 'MLP')]['summary'].loc['auc', 'mean']:.3f}",
             "ΔAUC CNN − MLP [95% CI]": fmt_ci(*paired_ci(runs[(t, 'CNN')]["y"],
                                                         runs[(t, 'MLP')]["p"], runs[(t, 'CNN')]["p"]))}
            for t, name in ALL_REPS.items() if (t, "CNN") in runs and (t, "MLP") in runs]
    save(pd.DataFrame(rows), "table_3_cnn_vs_mlp.csv", "Table 3. CNN vs MLP")


def table_4():
    entries = table4_entries()
    ref = max((e for e in entries if e["label"].startswith("CNN")), key=lambda e: e["summary"].loc["auc", "mean"])
    rows = []
    for e in entries:
        row = {"Model": e["label"], **{lab: mean_sd(e["summary"], k) for k, lab in METRICS.items()}}
        row[f"ΔAUC vs {ref['label']} [95% CI]"] = "—" if e is ref else fmt_ci(*paired_ci(e["y"], ref["p"], e["p"]))
        rows.append(row)
    save(pd.DataFrame(rows), "table_4.csv", "Table 4. Summary-statistic baselines vs best distributional models")
    long = pd.concat([pd.DataFrame({"Model": e["label"], "Input": e["input"], "AUC": e["folds"]["auc"]})
                      for e in entries], ignore_index=True)
    long.to_csv(paths.TABLES / "table_4_fold_auc.csv", index=False)


def table_5():
    d = resources_table()
    if d.empty:
        print("no runs found, skipping table 5")
        return
    d.to_csv(paths.TABLES / "table_5_resources.csv", index=False)
    trees = d["Model"].str.startswith(("RF", "XGBoost"))
    nice = pd.DataFrame({
        "Model": d["Model"], "Device": d["Device"], "AUC": d["AUC"].map("{:.3f}".format),
        "Size (unit)": [f"{n:,.0f} {'tree nodes' if t else 'weights'}" for n, t in zip(d["Size"], trees)],
        "Train time (s)": d["Train time (s)"].map("{:.2f}".format),
        "Inference (ms/smear)": d["Inference (ms/smear)"].map("{:.3f}".format),
    })
    save(nice, "table_5_resources_clean.csv", "Table 5. Model size and compute (final model per outer fold)")


def skew_ablation():
    rows = []
    for key, name in BASELINES.items():
        without = load_run(paths.NOSKEW / f"baselines_mean_sd_median_{key}")
        with_ = load_run(paths.MAIN / f"baselines_mean_sd_median_skew_{key}")
        if without is None or with_ is None:
            continue
        check_same_smears([without, with_])
        d, lo, hi = paired_ci(without["y"], without["p"], with_["p"])
        rows.append({"model": name, "without": roc_auc_score(without["y"], without["p"]),
                     "with": roc_auc_score(with_["y"], with_["p"]), "d": d, "lo": lo, "hi": hi})
    if rows:
        save(pd.DataFrame(rows).round(4), "skew_ablation.csv", "Skewness ablation (seed-averaged OOF AUC)")


def robustness():
    pairs = {   # label: (clean run, raw run)
        "Log. reg. (summary)": (paths.NOSKEW / "baselines_mean_sd_median_LR",
                                paths.ROBUSTNESS / "raw" / "baselines_mean_sd_median_LR"),
        "XGBoost (summary)":   (paths.NOSKEW / "baselines_mean_sd_median_XGB",
                                paths.ROBUSTNESS / "raw" / "baselines_mean_sd_median_XGB"),
        "CNN (ECF)":           (paths.MAIN / "ecf_CNN", paths.ROBUSTNESS / "raw" / "ecf_CNN"),
    }
    rows = []
    for label, (clean, raw) in pairs.items():
        c, r = load_run(clean, seeds=paths.SEEDS), load_run(raw, seeds=paths.SEEDS)
        if c is None or r is None:
            continue
        check_same_smears([c, r])
        assert (c["y"] == r["y"]).all(), f"{label}: different labels"
        d, lo, hi = paired_ci(c["y"], c["p"], r["p"])
        rows.append({"model": label, "seeds": len(paths.SEEDS),
                     "AUC clean": round(roc_auc_score(c["y"], c["p"]), 3),
                     "AUC raw": round(roc_auc_score(r["y"], r["p"]), 3),
                     "ΔAUC [95% CI]": fmt_ci(d, lo, hi)})
    if rows:
        save(pd.DataFrame(rows), "robustness.csv", "Robustness: border and merged cells kept")


def main():
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    tables_1_to_3()
    table_4()
    table_5()
    skew_ablation()
    robustness()
    print(f"\nsaved -> {paths.TABLES}")


if __name__ == "__main__":
    main()
