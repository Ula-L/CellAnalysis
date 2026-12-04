"""
Robustness re-run: the same 682 smears, but with border and merged cells kept.

1. Cuts the uncleaned feature tables (features2.csv) down to the 682 smears of the
   main runs  ->  data/Results/<run>/features2_raw682.csv
   (also features.csv -> features_old682.csv, the older feature extraction)
2. Re-runs LR + XGBoost (mean, SD, median) and the CNN on ECF for each condition
   ->  outputs/runs/robustness/<raw|old>/

Needs the main ecf_CNN run first (it defines the 682 smears).
Slow: the CNN sweep is the expensive part. tables.py then builds robustness.csv.

Run:  uv run scripts/analysis/run_robustness.py
(was notebook cells 48 and 49)
"""

import importlib

import pandas as pd

from anerbc import baselines as bl
from anerbc import paths
from anerbc import track_b as tb

CONDITIONS = {"raw": ("features2.csv", "features2_raw682.csv"),
              "old": ("features.csv", "features_old682.csv")}


def cut_to_reference():
    ref = paths.MAIN / "ecf_CNN" / "oof_probs_seed42.csv"
    ids = set(pd.read_csv(ref)["id"].astype(str))
    print(f"reference smears: {len(ids)}")
    for run in ["healthy_run", "anemic_run"]:
        for src, dst in CONDITIONS.values():
            df = pd.read_csv(paths.FEATURES_DIR / run / src)
            col = tb.resolve_id_col(df)
            keep = df[df[col].astype(str).isin(ids)]
            print(f"  {run:12s} {src:15s} {df[col].nunique()} smears -> {keep[col].nunique()}")
            keep.to_csv(paths.FEATURES_DIR / run / dst, index=False)


def main():
    cut_to_reference()
    for cond, (_, fname) in CONDITIONS.items():
        importlib.reload(tb)
        importlib.reload(bl)
        tb.CSV_HEALTHY = paths.FEATURES_DIR / "healthy_run" / fname
        tb.CSV_ANEMIC = paths.FEATURES_DIR / "anemic_run" / fname
        tb.FEATURE_SET = "morphology_minimal"
        tb.DROP_DUPLICATES = False            # smears already fixed to the 682
        out = paths.ROBUSTNESS / cond

        # summary-statistic baselines (mean, SD, median)
        bl.tb = tb
        bl.FEATURE_SET = "morphology_minimal"
        bl.MODELS = ["LR", "XGB"]
        bl.SWEEP_SEEDS = list(paths.SEEDS)
        bl.OUT_ROOT = str(out)
        bl.main()

        # CNN on ECF. N_SEARCH = 10 is what the original robustness run used
        # (the module default after reload), unlike the main sweeps (20).
        tb.MODEL, tb.TENSOR, tb.MODE = "CNN", "ecf", "sweep"
        tb.SWEEP_SEEDS = list(paths.SEEDS)
        tb.N_SEARCH = 10
        tb.OUT_ROOT = str(out)
        tb.main()


if __name__ == "__main__":
    main()
