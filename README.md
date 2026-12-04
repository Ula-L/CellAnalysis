# Population-level red-cell morphology for anaemia classification

Code for a MICCAI paper / MSc thesis that classifies whole blood smears as anaemic or healthy from the *distribution* of red-cell morphology. The pipeline segments each smear with a fine-tuned Cellpose-SAM model, measures five shape features per cell, removes segmentation artefacts, and compares distributional models (1D CNN, MLP, set transformer) with summary-statistic baselines (logistic regression, random forest, XGBoost, MLP).

## Repository layout

```text
src/anerbc/          importable code (data loading, segmentation, cleaning, models, evaluation)
scripts/pipeline/    the run steps, in order (01_segment ... 04_baselines)
scripts/analysis/    logistic-regression ladder, results tables, robustness re-run
scripts/figures/     one script per figure, plus make_all.py
```

All paths are defined in `src/anerbc/paths.py`.

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
```

This creates the environment with Python 3.12 and the exact package versions in `uv.lock`.

## Data

The AneRBC-I dataset [1] (1000 blood-smear images, 960 × 1224 px, healthy and anaemic) is not included. Download it from [kaggle](https://www.kaggle.com/datasets/jocelyndumlao/anerbc-anemia-diagnosis-using-rbc-images/data) and place it as:

```text
data/AneRBC-I/
├── Healthy_individuals/
│   ├── Original_images/
│   └── Binary_segmented/
└── Anemic_individuals/
    ├── Original_images/
    └── Binary_segmented/
```

## Segmentation model

Cellpose-SAM (`cpsam`, Cellpose 4.0.8), fine-tuned in the Cellpose GUI on 13 manually corrected AneRBC-I images (8 anaemic, 5 healthy): 100 epochs, AdamW, learning rate 1e-5, weight decay 0.1, no image preprocessing.

Download the weights (`cpsam_20261030_134957`) from [ZENODO LINK TODO] and place the file at:

```text
models/cpsam_20261030_134957
```

## Reproducing the paper

**1. Segmentation, Dice and per-cell features** (a GPU is strongly recommended):

```bash
uv run scripts/pipeline/01_segment.py
```

Interrupted runs can be restarted; images that already have a mask are skipped. To recompute Dice and features from existing masks only, add `--skip-segmentation`.

**2. Cleaning** (border cells, merged cells, zoomed-in smears):

```bash
uv run scripts/pipeline/02_clean.py
```

**3. Distributional models** (nested cross-validation, 5 split seeds):

```bash
# CNN and MLP on each representation
uv run scripts/pipeline/03_sweep.py --model CNN --tensor ecf
uv run scripts/pipeline/03_sweep.py --model CNN --tensor hist
uv run scripts/pipeline/03_sweep.py --model CNN --tensor quant
uv run scripts/pipeline/03_sweep.py --model CNN --tensor shuf
uv run scripts/pipeline/03_sweep.py --model MLP --tensor ecf
uv run scripts/pipeline/03_sweep.py --model MLP --tensor hist
uv run scripts/pipeline/03_sweep.py --model MLP --tensor quant
uv run scripts/pipeline/03_sweep.py --model MLP --tensor shuf

# Set transformer: stage 1 (features), stage 2 (regions of one feature's distribution)
uv run scripts/pipeline/03_sweep.py --model TRANSFORMER --test 1
uv run scripts/pipeline/03_sweep.py --model TRANSFORMER --test 2 --region-feature area
uv run scripts/pipeline/03_sweep.py --model TRANSFORMER --test 2 --region-feature aspect_ratio
uv run scripts/pipeline/03_sweep.py --model TRANSFORMER --test 2 --region-feature circularity
```

Sweeps are slow. Seeds that have already finished are skipped, so a stopped run can simply be started again; `--seeds 42` runs a single seed.

**4. Summary-statistic baselines:**

```bash
uv run scripts/pipeline/04_baselines.py             # mean, SD, median, skewness
uv run scripts/pipeline/04_baselines.py --no-skew   # skewness ablation
```

**5. (Optional) Robustness re-run** with border and merged cells kept. Needs the CNN-ECF sweep from step 3:

```bash
uv run scripts/analysis/run_robustness.py
```

**6. Tables and figures:**

```bash
uv run scripts/figures/make_all.py
```

This runs the logistic-regression ladder (`scripts/analysis/ladder.py`), builds every table (`scripts/analysis/tables.py`) and draws every figure. It only needs the finished runs in `outputs/runs/`, so it can be re-run at any time without retraining. The robustness table is skipped if step 5 was not run.

## Outputs

```text
data/Results/<run>/    masks, Dice scores, per-cell features (raw and cleaned)
outputs/runs/          one folder per model run (out-of-fold predictions, per-fold results, summaries)
outputs/tables/        results tables as CSV
outputs/figures/       figures as PNG and PDF
```

## Citation

Used in this File: 
[1]Shahzad, M., Shirazi, S. H., Yaqoob, M., Khan, Z., Rasheed, A., Ahmed Sheikh, I., Hayat, A., & Zhou, H. (2024). AneRBC dataset: a benchmark dataset for computer-aided anemia diagnosis using RBC images. Database : the journal of biological databases and curation, 2024, baae120. https://doi.org/10.1093/database/baae120

## License
Code: MIT? 

The AneRBC dataset is not included and is available under CC BY 4.0. 

