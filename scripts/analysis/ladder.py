"""
The logistic-regression ladder: how much AUC each layer of per-smear statistics adds.

    means  ->  + spread (SD)  ->  + tails (fraction of cells beyond mean ± k SD)

All models: logistic regression (C = 1, standardised), plain 5-fold CV on the same
outer split seeds as the sweeps, out-of-fold probabilities averaged over seeds.
Differences: paired bootstrap over smears (2000 resamples).

Writes to outputs/tables/:
    ladder.csv                 all features + each feature (tails ±1 SD), plus
                               the ±1.5 SD and area-CV robustness variants
    ladder_tails_per_feature.csv   lower / upper / both tails, per feature
    ladder_drop_one.csv        AUC lost when one statistic is removed (area,
                               aspect ratio, circularity), for the transformer comparison
    ladder_vs_models.csv       full ladder (±1.5 SD) vs CNN (ECF) and XGBoost

Run:  uv run scripts/analysis/ladder.py
(was notebook cells 25, 26 and 43)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from anerbc import paths
from anerbc.analysis import (FEATURE_NAMES, LADDER_FEATURES, fmt_ci, ladder_blocks, load_clean_smears,
                             load_run, lr_oof, paired_ci, smear_stats)


def ladder_row(y, mean, sd, lo, hi, row, variant):
    p_m = lr_oof(mean, y)
    p_s = lr_oof(np.hstack([mean, sd]), y)
    p_t = lr_oof(np.hstack([mean, sd, lo, hi]), y)
    ds, ds_lo, ds_hi = paired_ci(y, p_m, p_s)
    dt, dt_lo, dt_hi = paired_ci(y, p_s, p_t)
    print(f"  {row:<18} mean {roc_auc_score(y, p_m):.3f}  + spread {roc_auc_score(y, p_s):.3f}  "
          f"+ tails {roc_auc_score(y, p_t):.3f}   Δspread {fmt_ci(ds, ds_lo, ds_hi)}  "
          f"Δtails {fmt_ci(dt, dt_lo, dt_hi)}")
    return {"variant": variant, "row": row,
            "mean": roc_auc_score(y, p_m), "spread": roc_auc_score(y, p_s), "tails": roc_auc_score(y, p_t),
            "ds": ds, "ds_lo": ds_lo, "ds_hi": ds_hi, "dt": dt, "dt_lo": dt_lo, "dt_hi": dt_hi}


def main():
    paths.TABLES.mkdir(parents=True, exist_ok=True)
    cells, y, ids, features = load_clean_smears()

    # ── main ladder: all features, then each feature on its own ──
    rows = []
    for variant, k, area_cv in [("tails_1sd", 1.0, False),
                                ("area_cv", 1.0, True),         # area spread as CV (RDW analogue)
                                ("tails_1.5sd", 1.5, False)]:   # robustness of the tail cut
        print(f"\n{variant}")
        B = ladder_blocks(cells, features, k=k, area_cv=area_cv)
        rows.append(ladder_row(y, B["mean"], B["sd"], B["lo"], B["hi"], "All five features", variant))
        if variant == "tails_1sd":
            for j, f in enumerate(LADDER_FEATURES):
                rows.append(ladder_row(y, *(B[s][:, [j]] for s in ("mean", "sd", "lo", "hi")),
                                       FEATURE_NAMES[f], variant))
    pd.DataFrame(rows).to_csv(paths.TABLES / "ladder.csv", index=False)

    # ── which tail matters, per feature (±1 SD) ──
    B = ladder_blocks(cells, features, k=1.0)
    rows = []
    print("\nper feature: lower / upper / both tails on top of mean + SD")
    for j, f in enumerate(LADDER_FEATURES):
        m, s, lo, hi = (B[k][:, [j]] for k in ("mean", "sd", "lo", "hi"))
        p_m, p_ms = lr_oof(m, y), lr_oof(np.hstack([m, s]), y)
        steps = {"+ SD": (p_m, p_ms),
                 "+ lower tail": (p_ms, lr_oof(np.hstack([m, s, lo]), y)),
                 "+ upper tail": (p_ms, lr_oof(np.hstack([m, s, hi]), y)),
                 "+ both tails": (p_ms, lr_oof(np.hstack([m, s, lo, hi]), y))}
        for step, (pa, pb) in steps.items():
            d, l, h = paired_ci(y, pa, pb)
            rows.append({"feature": f, "step": step, "delta": d, "lo": l, "hi": h})
            print(f"  {f:<13} {step:<14} ΔAUC {fmt_ci(d, l, h)}")
    pd.DataFrame(rows).to_csv(paths.TABLES / "ladder_tails_per_feature.csv", index=False)

    # ── drop-one: AUC lost when one statistic is removed ──
    rows = []
    print("\ndrop-one")
    for f in ["area", "aspect_ratio", "circularity"]:
        stats = smear_stats(cells, features, f, k=1.0)
        p_full = lr_oof(np.column_stack(list(stats.values())), y)
        for drop in stats:
            p_without = lr_oof(np.column_stack([v for k, v in stats.items() if k != drop]), y)
            d, lo, hi = paired_ci(y, p_without, p_full)
            rows.append({"feature": f, "component": drop, "drop": d, "lo": lo, "hi": hi})
            print(f"  {f:<13} without {drop:<4} AUC drop {fmt_ci(d, lo, hi)}")
    pd.DataFrame(rows).to_csv(paths.TABLES / "ladder_drop_one.csv", index=False)

    # ── full ladder vs the best models ──
    B15 = ladder_blocks(cells, features, k=1.5)
    p_lad = lr_oof(np.hstack([B15["mean"], B15["sd"], B15["lo"], B15["hi"]]), y)
    rows = []
    print(f"\nLR ladder (±1.5 SD, AUC {roc_auc_score(y, p_lad):.3f}) vs models")
    for name, folder in [("CNN (ECF)", "ecf_CNN"), ("XGBoost (summary)", "baselines_mean_sd_median_skew_XGB")]:
        r = load_run(paths.MAIN / folder, ids=ids)
        if r is None:
            print(f"  {name}: no run found, skipped")
            continue
        d, lo, hi = paired_ci(y, r["p"], p_lad)
        rows.append({"model": name, "auc_model": roc_auc_score(y, r["p"]),
                     "auc_ladder": roc_auc_score(y, p_lad), "delta": d, "lo": lo, "hi": hi})
        print(f"  ladder vs {name} ({roc_auc_score(y, r['p']):.3f}): ΔAUC {fmt_ci(d, lo, hi)}")
    pd.DataFrame(rows).to_csv(paths.TABLES / "ladder_vs_models.csv", index=False)
    print(f"\nsaved -> {paths.TABLES}")


if __name__ == "__main__":
    main()
