"""
Where everything lives. Every analysis and figure script imports its paths from here,
so moving a folder means changing one line.

Mapping from the old Colab/Drive folders:
    Results/                 -> data/Results/
    track_b_out_4/           -> outputs/runs/main               (representations + summary baselines with skew)
    track_b_out_5/           -> outputs/runs/baselines_noskew   (summary baselines without skew)
    track_b_out_6/           -> outputs/runs/transformer        (transformer stage 1 + 2)
    track_b_out_7/           -> outputs/runs/robustness         (raw / old features on the fixed 682 smears)

Set the environment variable ANERBC_ROOT to use a different base folder.
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("ANERBC_ROOT", Path(__file__).resolve().parents[2]))

# ── inputs ────────────────────────────────────────────────────
FEATURES_DIR = ROOT / "data" / "Results"            # contains healthy_run/ and anemic_run/
CLEAN_CSV = {
    "healthy": FEATURES_DIR / "healthy_run" / "features2_clean.csv",
    "anemic":  FEATURES_DIR / "anemic_run" / "features2_clean.csv",
}
MODELS = ROOT / "models"            # cpsam_20261030_134957 is in here

# ── model runs (written by the sweep / baseline scripts) ─────
RUNS = ROOT / "outputs" / "runs"
MAIN = RUNS / "main"
NOSKEW = RUNS / "baselines_noskew"
TRANSFORMER = RUNS / "transformer"
ROBUSTNESS = RUNS / "robustness"

# ── analysis outputs ─────────────────────────────────────────
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

SEEDS = (42, 1, 7, 13, 99)          # outer split seeds used for every model
