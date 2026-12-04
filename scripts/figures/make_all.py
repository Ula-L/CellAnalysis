"""
Rebuild every table and figure from the finished runs.

Run:  uv run scripts/figures/make_all.py
"""

import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    HERE.parent / "analysis" / "ladder.py",       # tables the ladder figures need
    HERE.parent / "analysis" / "tables.py",       # tables 1-5, skew ablation, robustness
    *sorted(HERE.glob("fig_*.py")),
]

for script in STEPS:
    print(f"\n######## {script.name} ########")
    runpy.run_path(str(script), run_name="__main__")
