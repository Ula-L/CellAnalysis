"""
Step 4: summary-statistic baselines (LR, RF, XGBoost, MLP) on the same splits as step 3.

    uv run scripts/pipeline/04_baselines.py              # mean, SD, median, skew  (paper Table 4)
    uv run scripts/pipeline/04_baselines.py --no-skew    # mean, SD, median        (skewness ablation)
    uv run scripts/pipeline/04_baselines.py --models LR XGB   # only some models

Output: outputs/runs/main/baselines_mean_sd_median_skew_<MODEL>/
        outputs/runs/baselines_noskew/baselines_mean_sd_median_<MODEL>/  (--no-skew)
"""

import argparse

from anerbc import baselines as bl
from anerbc import paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-skew", action="store_true")
    ap.add_argument("--models", nargs="+", default=["LR", "RF", "XGB", "MLP"],
                    choices=["LR", "RF", "XGB", "MLP"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(paths.SEEDS))
    args = ap.parse_args()

    bl.FEATURE_SET = "morphology_minimal"
    bl.MODELS = args.models
    bl.SWEEP_SEEDS = args.seeds
    if args.no_skew:
        bl.STATS = ("mean", "sd", "median")
        bl.OUT_ROOT = str(paths.NOSKEW)
    else:
        bl.STATS = ("mean", "sd", "median", "skew")
        bl.OUT_ROOT = str(paths.MAIN)
    bl.main()


if __name__ == "__main__":
    main()
