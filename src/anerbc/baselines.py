"""
Summary-statistic baselines, on exactly the same splits as track.py.

Per smear and per feature: mean, SD, median, skewness (the thesis "aggregated"
features). Classifiers: logistic regression, random forest, XGBoost, MLP.

Protocol:
    - outer split: StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=split_seed)
      for split_seed in SWEEP_SEEDS  (same seeds as track_b.py)
    - hyperparameters chosen by inner CV (INNER_FOLDS, AUC) on the outer-train smears
    - threshold: Youden J on 5-fold out-of-fold predictions within the outer-train smears
    - per fold: AUC, balanced accuracy, MCC, F1, sensitivity, specificity, plus
      training time, inference time per smear, peak extra CPU memory, model size

Outputs, per model, in outdir_<STATS>_<MODEL>/:
    results_seed*.csv       one row per outer fold (metrics + resources + chosen config)
    oof_probs_seed*.csv     id, y, prob  (same format as track_b.py, for paired CIs)
    sweep_summary.csv       mean ± SD over all folds of all seeds
    environment.txt
And one comparison table over all models: outdir_<STATS>_summary.csv

Run:   python baselines.py      (or  %run baselines.py)
"""

import os
import csv
import itertools

import numpy as np
from scipy.stats import skew
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from anerbc import track as tb
from anerbc import paths

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


# ═════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════
FEATURE_SET = tb.FEATURE_SET                    # keep identical to track_b.py
STATS    = ("mean", "sd","median", "skew")  # paper default; the no-skew run sets this explicitly
MODELS      = ["LR", "RF", "XGB", "MLP"]
SWEEP_SEEDS = tb.SWEEP_SEEDS                    # same outer split seeds as track_b.py
OUTER_FOLDS = tb.OUTER_FOLDS
INNER_FOLDS = tb.INNER_FOLDS
SEED        = tb.SEED

# Optional: CSV with columns image, cell_id, border (True/False) to drop cells
# touching the image edge. Leave None once the feature pipeline excludes them.
BORDER_FLAGS = None

OUT_ROOT = paths.MAIN                         # was os.path.join(tb.BASE_DIR, "track_b_out_baseline")
GRIDS = {
    "LR":  {"C": [0.01, 0.1, 1.0, 10.0]},
    "RF":  {"n_estimators": [300], "max_depth": [None, 10],
            "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.5]},
    "XGB": {"n_estimators": [200, 400], "max_depth": [3, 5],
            "learning_rate": [0.05, 0.1], "subsample": [0.8]},
    "MLP": {"hidden_layer_sizes": [(64,), (64, 64)], "alpha": [1e-4, 1e-2]},
}


def make_model(name, cfg, seed):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **cfg))
    if name == "RF":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **cfg)
    if name == "XGB":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed:  pip install xgboost")
        return XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=-1, **cfg)
    if name == "MLP":
        return make_pipeline(StandardScaler(),
                             MLPClassifier(max_iter=2000, early_stopping=True,
                                           random_state=seed, **cfg))
    raise ValueError(f"unknown model {name!r}")


def configs(name):
    grid = GRIDS[name]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


# ═════════════════════════════════════════════════════════════
# FEATURES
# ═════════════════════════════════════════════════════════════
STAT_FUNCS = {
    "mean":   lambda v: v.mean(axis=0),
    "sd":     lambda v: v.std(axis=0),
    "median": lambda v: np.median(v, axis=0),
    "skew":   lambda v: np.nan_to_num(skew(v, axis=0, bias=False)),
}


def aggregate(cells, features):
    """(n_smears, n_features * n_stats) matrix plus column names.
    Per-smear statistics need no fitting, so there is nothing to leak across folds."""
    X = np.column_stack([np.vstack([STAT_FUNCS[s](c) for c in cells]) for s in STATS])
    names = [f"{f}_{s}" for s in STATS for f in features]
    return X, names


def load_smears():
    """Same loading, duplicate removal and smear order as track_b.py."""
    tb.FEATURES = list(tb.fp.FEATURE_SETS[FEATURE_SET])
    df = tb.fp.load_data(tb.CSV_HEALTHY, tb.CSV_ANEMIC)
    tb.ID_COL = tb.resolve_id_col(df)
    print(f"smear ID column: {tb.ID_COL!r}")
    if tb.DROP_DUPLICATES:
        df = tb.drop_duplicate_smears(df)
    if BORDER_FLAGS:
        import pandas as pd
        flags = pd.read_csv(BORDER_FLAGS)
        df = df.merge(flags[["image", "cell_id", "border"]], on=["image", "cell_id"], how="left")
        print(f"border cells removed: {(df.border == True).mean():.1%}  "
              f"(unmatched: {df.border.isna().sum()})")
        df = df[df.border == False]
    cells, y, ids = tb.prepare_smears(df, tb.FEATURES)
    return cells, y, ids


# ═════════════════════════════════════════════════════════════
# NESTED CV
# ═════════════════════════════════════════════════════════════
def inner_auc(name, cfg, X, y, seed):
    cv = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED)
    p = cross_val_predict(make_model(name, cfg, seed), X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def threshold_cv(name, cfg, X, y, seed):
    """Youden threshold from 5-fold out-of-fold predictions on the outer-train smears."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p = cross_val_predict(make_model(name, cfg, seed), X, y, cv=cv, method="predict_proba")[:, 1]
    return tb.pick_threshold(p, y)


def nested_cv(name, X, y, ids, split_seed, out_dir):
    results_csv = os.path.join(out_dir, f"results_seed{split_seed}.csv")
    if os.path.exists(results_csv):
        os.remove(results_csv)

    oof = np.full(len(y), np.nan)
    outer = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=split_seed)
    results = []
    for fold, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y), start=1):
        seed = SEED + fold
        scored = [(inner_auc(name, c, X[tr], y[tr], seed), i) for i, c in enumerate(configs(name))]
        best_cfg = configs(name)[max(scored)[1]]

        model = make_model(name, best_cfg, seed)
        res = tb.profile_sklearn(model, X[tr], y[tr], X[te])      # fits the model
        probs = model.predict_proba(X[te])[:, 1]
        thr = threshold_cv(name, best_cfg, X[tr], y[tr], seed)
        metrics = tb.score(probs, y[te], thr)
        oof[te] = probs

        row = {"fold": fold, **metrics, **res,
               **{f"cfg_{k}": str(v) for k, v in best_cfg.items()}}
        results.append(row)
        tb.append_rows_csv(results_csv, [row])
        print(f"  {name} seed {split_seed} fold {fold}: AUC {metrics['auc']:.3f}  "
              f"bal {metrics['bal_acc']:.3f}  {best_cfg}")

    np.savetxt(os.path.join(out_dir, f"oof_probs_seed{split_seed}.csv"),
               np.column_stack([ids, y, oof]), fmt="%s", delimiter=",",
               header="id,y,prob", comments="")
    return results


KEYS = ("auc", "bal_acc", "mcc", "f1", "sensitivity", "specificity",
        "params", "train_s", "infer_ms_per_smear", "cpu_peak_mb")


def summarise(name, all_results, out_dir):
    rows = []
    for key in KEYS:
        vals = np.array([r[key] for rs in all_results.values() for r in rs], dtype=float)
        seed_means = [np.nanmean([r[key] for r in rs]) for rs in all_results.values()]
        rows.append({"metric": key, "mean": np.nanmean(vals), "std_folds": np.nanstd(vals),
                     "std_seed_means": np.nanstd(seed_means)})
    with open(os.path.join(out_dir, "sweep_summary.csv"), "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {r["metric"]: (r["mean"], r["std_folds"]) for r in rows}


# ═════════════════════════════════════════════════════════════
# RUN
# ═════════════════════════════════════════════════════════════
def main():
    tb.set_seed(SEED)
    cells, y, ids = load_smears()
    X, names = aggregate(cells, tb.FEATURES)
    print(f"{X.shape[0]} smears x {X.shape[1]} summary features ({', '.join(STATS)})")

    tag = "_".join(STATS)
    table = {}
    for name in MODELS:
        out_dir = os.path.join(OUT_ROOT, f"baselines_{tag}_{name}")
        os.makedirs(out_dir, exist_ok=True)
        tb.write_environment(out_dir)
        print(f"\n=== {name}: {len(configs(name))} configs, seeds {list(SWEEP_SEEDS)} ===")
        all_results = {s: nested_cv(name, X, y, ids, s, out_dir) for s in SWEEP_SEEDS}
        table[name] = summarise(name, all_results, out_dir)

    print(f"\n=== SUMMARY ({tag}, {len(SWEEP_SEEDS)} seeds x {OUTER_FOLDS} folds) ===")
    cols = ["auc", "bal_acc", "mcc", "sensitivity", "specificity",
            "params", "train_s", "infer_ms_per_smear"]
    print(f"{'model':<6}" + "".join(f"{c:>22}" for c in cols))
    for name, s in table.items():
        print(f"{name:<6}" + "".join(f"{s[c][0]:>13.3f} ± {s[c][1]:<6.3f}" for c in cols))

    path = os.path.join(OUT_ROOT, f"baselines_{tag}_summary.csv")
    with open(path, "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["model"] + [f"{c}_{x}" for c in KEYS for x in ("mean", "std")])
        for name, s in table.items():
            w.writerow([name] + [f"{v:.6f}" for c in KEYS for v in s[c]])
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
