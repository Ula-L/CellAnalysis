"""
Step 3: nested cross-validation for the distributional models (CNN, MLP, transformer).

Every paper run, with the settings it actually used:
    uv run scripts/pipeline/03_sweep.py --model CNN --tensor ecf      # also hist, quant, shuf
    uv run scripts/pipeline/03_sweep.py --model MLP --tensor hist     # also ecf, quant, shuf
    uv run scripts/pipeline/03_sweep.py --model TRANSFORMER --test 1
    uv run scripts/pipeline/03_sweep.py --model TRANSFORMER --test 2 --region-feature circularity
                                                         # also area, aspect_ratio

Seeds that already have results are skipped, so a run that stops (Colab timeout, laptop
asleep) can just be started again. --seeds runs only some seeds, e.g. one per session.
After every run the summary is rebuilt over ALL finished seeds.

Output: outputs/runs/main/<tensor>_<MODEL>/ (CNN, MLP)
        outputs/runs/transformer/transformer_test*/ (transformer)

"""

import argparse
import os

import pandas as pd

from anerbc import paths
from anerbc import track as tb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["CNN", "MLP", "TRANSFORMER"])
    ap.add_argument("--tensor", default="ecf", choices=["hist", "quant", "ecf", "shuf", "cojo"],
                    help="CNN / MLP only")
    ap.add_argument("--test", type=int, default=1, choices=[1, 2], help="TRANSFORMER only")
    ap.add_argument("--region-feature", default="circularity",
                    choices=["area", "aspect_ratio", "circularity"], help="TRANSFORMER --test 2 only")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(paths.SEEDS))
    ap.add_argument("--mode", default="sweep", choices=["sweep", "baseline"],
                    help="'baseline' = quick logistic-regression check + timing, no sweep")
    args = ap.parse_args()

    tb.MODE = args.mode
    tb.MODEL = args.model
    tb.FEATURE_SET = "morphology_minimal"
    if args.model == "TRANSFORMER":
        tb.TEST = args.test
        tb.TEST1_TOKENS = "hist"
        tb.REGION_FEATURE = args.region_feature
        tb.REGION_MODE = "relative"
        tb.GRIDS["TRANSFORMER"]["n_bins"] = [32, 64] if args.test == 1 else [8, 16]
        tb.N_SEARCH = 10               # what the paper's transformer runs used
        tb.OUT_ROOT = str(paths.TRANSFORMER)
    else:
        tb.TENSOR = args.tensor
        tb.N_SEARCH = 20               # what the paper's CNN / MLP runs used
        tb.OUT_ROOT = str(paths.MAIN)

    out_dir = tb.output_dir(tb.resolve_tensor())
    done = [s for s in args.seeds if os.path.exists(os.path.join(out_dir, f"oof_probs_seed{s}.csv"))]
    todo = [s for s in args.seeds if s not in done]
    if done and args.mode == "sweep":
        print(f"already finished, skipping: seeds {done}")

    if todo or args.mode == "baseline":
        tb.SWEEP_SEEDS = todo
        tb.main()

    if args.mode == "sweep":
        finished = {s: pd.read_csv(os.path.join(out_dir, f"results_seed{s}.csv")).to_dict("records")
                    for s in paths.SEEDS
                    if os.path.exists(os.path.join(out_dir, f"oof_probs_seed{s}.csv"))}
        print(f"\n{len(finished)} of {len(paths.SEEDS)} seeds finished in {out_dir}")
        if finished:
            tb.summarise_sweep(finished, out_dir)


if __name__ == "__main__":
    main()
