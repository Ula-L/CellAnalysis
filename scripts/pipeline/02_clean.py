"""
Step 2: remove border cells, merged cells (> 2x the smear's median area) and
zoomed-in smears (mean cell area > 800 px²).

Reads  data/Results/<run>/features2.csv + npy_masks/
Writes data/Results/<run>/features2_clean.csv  (input to steps 3 and 4)
       data/Results/cleaning_report.csv

Run:  uv run scripts/pipeline/02_clean.py
(was %run cleaning.py in Colab; the settings live at the top of src/anerbc/cleaning.py)
"""

from anerbc import cleaning

if __name__ == "__main__":
    cleaning.main()
