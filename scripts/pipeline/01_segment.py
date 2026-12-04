"""
Step 1: segmentation -> Dice -> per-cell features, for both classes.

Uses the fine-tuned Cellpose-SAM model (models/cpsam_20261030_134957) on the
AneRBC-I original images. Writes per run (healthy_run, anemic_run) into data/Results/:
    npy_masks/        exact label masks
    segmentations/    mask PNGs for viewing
    dice_scores2.csv  Dice vs the dataset's binary masks (reported, not used for filtering)
    features2.csv     one row per cell (input to step 2)

A GPU is used automatically if torch sees one (all 1000 images on CPU takes hours).
Images that already have a mask are skipped, so an interrupted run can be restarted.

Run:  uv run scripts/pipeline/01_segment.py
      uv run scripts/pipeline/01_segment.py --skip-segmentation   # Dice + features from existing masks
(was the Colab "Step 0" cells and seg_clean.py's CONFIG block)
"""

import argparse

from anerbc import paths
from anerbc import segmentation as seg

DATASET = paths.ROOT / "data" / "AneRBC-I"
RUNS = {   # run name -> folder of that class inside AneRBC-I
    "healthy_run": DATASET / "Healthy_individuals",
    "anemic_run":  DATASET / "Anemic_individuals",
}
MODEL = paths.MODELS / "cpsam_20261030_134957" #if not found, use cpsam (its the default Cellpose-SAM model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-segmentation", action="store_true", help="reuse existing masks")
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    args = ap.parse_args()

    if not args.skip_segmentation and not MODEL.exists():
        raise FileNotFoundError(f"Fine-tuned model not found: {MODEL}")

    for run in args.runs:
        folder = RUNS[run]
        seg.RUN_NAME = run
        seg.IMAGE_DIR = str(folder / "Original_images")
        seg.GROUND_TRUTH_DIR = str(folder / "Binary_segmented")
        seg.OUTPUT_ROOT = str(paths.FEATURES_DIR)
        seg.CELLPOSE_MODEL = str(MODEL)
        seg.USE_PREPROCESSING = False      # the paper model was trained on raw RGB images
        seg.SKIP_EXISTING = True

        # output paths are built from RUN_NAME when the module loads, so set them per run
        seg.RUN_DIR = str(paths.FEATURES_DIR / run)
        seg.PNG_DIR = str(paths.FEATURES_DIR / run / "segmentations")
        seg.NPY_DIR = str(paths.FEATURES_DIR / run / "npy_masks")
        seg.DICE_CSV = str(paths.FEATURES_DIR / run / "dice_scores2.csv")
        seg.FEAT_CSV = str(paths.FEATURES_DIR / run / "features2.csv")
        seg.CHECK_PNG = str(paths.FEATURES_DIR / run / "feature_check2.png")

        seg.RUN_SEGMENTATION = not args.skip_segmentation
        seg.RUN_DICE = True
        seg.USE_DICE_FILTER = False        # paper: features from every segmented image, see code for more info. 
        seg.RUN_FEATURES = True
        seg.main()


if __name__ == "__main__":
    main()
