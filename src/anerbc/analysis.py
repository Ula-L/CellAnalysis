"""
Shared helpers for the analysis and figure scripts: loading the clean smears,
per-smear statistics, loading finished model runs, the paired bootstrap, and the
logistic-regression "ladder" predictions.

These were copy-pasted into many notebook cells before; the logic is unchanged.
"""

import glob
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from anerbc import paths
from anerbc import track as tb

# order used by the ladder and every figure (not the FEATURE_SETS order)
LADDER_FEATURES = ["area", "aspect_ratio", "circularity", "solidity", "extent"]
FEATURE_NAMES = {"area": "Area", "aspect_ratio": "Aspect ratio", "circularity": "Circularity",
                 "solidity": "Solidity", "extent": "Extent"}


# ═════════════════════════════════════════════════════════════
# Data
# ═════════════════════════════════════════════════════════════
def load_clean_smears(csv_healthy=None, csv_anemic=None, drop_duplicates=True):
    """The 682 clean smears, exactly as the sweeps see them.
    Returns cells (list of (n_cells, n_features) arrays), y, ids, feature names."""
    csv_healthy = paths.CLEAN_CSV["healthy"] if csv_healthy is None else csv_healthy
    csv_anemic = paths.CLEAN_CSV["anemic"] if csv_anemic is None else csv_anemic
    tb.FEATURES = list(tb.fp.FEATURE_SETS["morphology_minimal"])
    df = tb.fp.load_data(csv_healthy, csv_anemic)
    tb.ID_COL = tb.resolve_id_col(df)
    if drop_duplicates:
        df = tb.drop_duplicate_smears(df)
    cells, y, ids = tb.prepare_smears(df, tb.FEATURES)
    return cells, y, ids, list(tb.FEATURES)


def smear_stats(cells, features, feat, k=1.0, sd_as_cv=False):
    """Per-smear mean, spread and tail fractions of one feature.
    Tails = fraction of the smear's cells beyond its own mean ± k SD.
    sd_as_cv=True gives SD / mean instead of SD (RDW analogue for area)."""
    v = [c[:, features.index(feat)] for c in cells]
    mean = np.array([x.mean() for x in v])
    sd = np.array([x.std() / x.mean() if sd_as_cv else x.std() for x in v])
    lo = np.array([np.mean(x < x.mean() - k * x.std()) for x in v])
    hi = np.array([np.mean(x > x.mean() + k * x.std()) for x in v])
    return {"mean": mean, "sd": sd, "lo": lo, "hi": hi}


def ladder_blocks(cells, features, k=1.0, area_cv=False):
    """mean / sd / lo / hi blocks, each (n_smears, 5), columns in LADDER_FEATURES order."""
    per = [smear_stats(cells, features, f, k, sd_as_cv=(area_cv and f == "area"))
           for f in LADDER_FEATURES]
    return {key: np.column_stack([p[key] for p in per]) for key in ("mean", "sd", "lo", "hi")}


# ═════════════════════════════════════════════════════════════
# Statistics
# ═════════════════════════════════════════════════════════════
def lr_oof(X, y, seeds=paths.SEEDS):
    """Logistic regression (C = 1, standardised), plain 5-fold CV per split seed,
    out-of-fold probabilities averaged over seeds. Same outer splits as the sweeps,
    no inner tuning."""
    P = []
    for s in seeds:
        cv = StratifiedKFold(5, shuffle=True, random_state=s)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        P.append(cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1])
    return np.mean(P, axis=0)


def paired_ci(y, p_a, p_b, n_boot=2000, seed=0):
    """AUC(b) - AUC(a) with a 95% paired bootstrap CI, resampling smears.
    Returns (delta, lo, hi)."""
    rng = np.random.default_rng(seed)
    deltas = []
    while len(deltas) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():          # resample needs both classes
            continue
        deltas.append(roc_auc_score(y[i], p_b[i]) - roc_auc_score(y[i], p_a[i]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return roc_auc_score(y, p_b) - roc_auc_score(y, p_a), lo, hi


def fmt_ci(d, lo, hi):
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


# ═════════════════════════════════════════════════════════════
# Finished runs
# ═════════════════════════════════════════════════════════════
def load_run(folder, seeds=None, ids=None):
    """Read one run folder (oof_probs_seed*.csv, results_seed*.csv, sweep_summary.csv).
    Returns None if there are no OOF files.
      y, p   - labels and seed-averaged out-of-fold probabilities
      ids    - smear IDs (sorted, or in the order given by `ids`)
      folds  - every outer fold of every seed (results_seed*.csv)
      summary- sweep_summary.csv indexed by metric (None if missing)"""
    folder = str(folder)
    if seeds is None:
        oof_files = sorted(glob.glob(os.path.join(folder, "oof_probs_seed*.csv")))
        res_files = sorted(glob.glob(os.path.join(folder, "results_seed*.csv")))
    else:
        oof_files = [os.path.join(folder, f"oof_probs_seed{s}.csv") for s in seeds]
        res_files = [os.path.join(folder, f"results_seed{s}.csv") for s in seeds]
    if not oof_files or not all(os.path.exists(f) for f in oof_files):
        return None
    oof = [pd.read_csv(f).assign(id=lambda d: d.id.astype(str)).set_index("id").sort_index()
           for f in oof_files]
    if ids is not None:
        oof = [d.loc[np.asarray(ids).astype(str)] for d in oof]
    for d in oof[1:]:
        assert d.index.equals(oof[0].index), f"{folder}: seeds cover different smears"
    summary_path = os.path.join(folder, "sweep_summary.csv")
    return {
        "y": oof[0]["y"].to_numpy(),
        "ids": oof[0].index,
        "p": np.mean([d["prob"].to_numpy() for d in oof], axis=0),
        "folds": pd.concat([pd.read_csv(f) for f in res_files if os.path.exists(f)], ignore_index=True),
        "summary": (pd.read_csv(summary_path).set_index("metric")
                    if os.path.exists(summary_path) else None),
    }


def check_same_smears(runs):
    """All runs must score the same smears in the same order (needed for paired CIs)."""
    runs = [r for r in runs if r is not None]
    for r in runs[1:]:
        assert r["ids"].equals(runs[0]["ids"]), "runs cover different smears"


# ═════════════════════════════════════════════════════════════
# Table 4 and Table 5 inputs (used by tables.py and two figures)
# ═════════════════════════════════════════════════════════════
REPS = {"ecf": "ECF", "quant": "Quantiles", "hist": "Histogram"}      # control excluded from "best"
BASELINES = {"LR": "Logistic regression", "RF": "Random forest", "XGB": "XGBoost", "MLP": "MLP"}
BASE_TAG = "baselines_mean_sd_median_skew"


def table4_entries():
    """4 summary-statistic baselines + best CNN + best MLP (best = highest mean fold AUC)."""
    entries = []
    for key, name in BASELINES.items():
        r = load_run(paths.MAIN / f"{BASE_TAG}_{key}")
        if r:
            entries.append({"label": f"{name} (summary)", "input": "Summary statistics", **r})
    for model in ("CNN", "MLP"):
        cands = [(t, load_run(paths.MAIN / f"{t}_{model}")) for t in REPS]
        cands = [(t, r) for t, r in cands if r]
        if cands:
            t, r = max(cands, key=lambda c: c[1]["summary"].loc["auc", "mean"])
            entries.append({"label": f"{model} ({REPS[t]})", "input": "Distributional", **r})
    check_same_smears(entries)
    return entries


RESOURCE_RUNS = {   # display name -> folder in outputs/runs/main
    "LR (summary)":         "baselines_mean_sd_median_skew_LR",
    "RF (summary)":         "baselines_mean_sd_median_skew_RF",
    "XGBoost (summary)":    "baselines_mean_sd_median_skew_XGB",
    "MLP (summary)":        "baselines_mean_sd_median_skew_MLP",
    "MLP (histogram)":      "hist_MLP",
    "CNN (histogram)":      "hist_CNN",
    "CNN (quantiles)":      "quant_CNN",
    "CNN (ECF)":            "ecf_CNN",
    "CNN (shuffled cells)": "shuf_CNN",
}


def resources_table():
    """Size and compute of the final model per outer fold, split by device (numeric)."""
    import ast
    rows = []
    for name, folder in RESOURCE_RUNS.items():
        files = sorted(glob.glob(str(paths.MAIN / folder / "results_seed*.csv")))
        if not files:
            continue
        f = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
        gpu = f.get("gpu_peak_mb", pd.Series(0, index=f.index)).fillna(0) > 0
        for dev, sub in [("GPU", f[gpu]), ("CPU", f[~gpu])]:
            if len(sub) == 0:
                continue
            if "params" in sub and (sub["params"] < 0).any():
                # sklearn pipelines report -1: count LR / MLP weights from the config
                n_in = 20                                          # 5 features x 4 statistics
                def size(cfg):
                    if "cfg_hidden_layer_sizes" not in sub:        # logistic regression
                        return n_in + 1
                    layers = [n_in, *ast.literal_eval(str(cfg)), 1]
                    return sum(a * b + b for a, b in zip(layers[:-1], layers[1:]))
                sub = sub.assign(params=[size(c) for c in
                                         sub.get("cfg_hidden_layer_sizes", [None] * len(sub))])
            rows.append({
                "Model": name, "Device": dev, "Folds": len(sub),
                "AUC": sub["auc"].mean(),
                "Size": sub["params"].mean(),
                "Train time (s)": sub["train_s"].mean(),
                "Inference (ms/smear)": sub["infer_ms_per_smear"].mean(),
                "GPU peak (MB)": sub["gpu_peak_mb"].mean() if dev == "GPU" else np.nan,
            })
    return pd.DataFrame(rows)
