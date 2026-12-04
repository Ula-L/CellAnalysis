"""
DICE SCORE IS OUTDATED AND NOT USED IN THE FINAL OUTPUT OF THIS PROJECT. PLEASE SET RUN_DICE = False
IN THE CONFIG BLOCK BELOW AND IGNORE THE DICE SCORE CSV OUTPUT. THE FINAL OUTPUT IS THE FEATURES CSV.


RBC pipeline: segmentation -> Dice scoring -> feature extraction.

Edit the CONFIG block below, then run:   python segmentation.py

Outputs (all under OUTPUT_ROOT / RUN_NAME):
    segmentations/segmentation_<name>.png   mask images for viewing
    npy_masks/segmentation_<name>.npy       exact label masks (used by later stages)
    image_paths.txt                         list of segmented input images
    dice_scores.csv                         one row per image vs. ground truth
    features.csv                            one row per cell
    feature_check.png                       label/boundary plot of the first image

Files are matched across folders by their name without extension, so
"001_a.jpg", "001_a.png" and "001_a.jpeg" all count as the same image.
In both CSVs the "image" column holds the mask name, e.g. "segmentation_001_a.npy".
"""

import os

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display on HPC; plots are saved, never shown
import matplotlib.pyplot as plt
from skimage import io, measure
from skimage.segmentation import find_boundaries
from pathlib import Path

# ══ CONFIG ════════════════════════════════════════════════════════════════════
from anerbc import paths
BASE_DIR         = paths.ROOT
RUN_NAME         = "healthy_run"   # any name; becomes the output folder
IMAGE_DIR        = paths.ROOT / "data" / "AneRBC-I" / "Healthy_individuals" / "Original_images"
GROUND_TRUTH_DIR = paths.ROOT / "data" / "AneRBC-I" / "Healthy_individuals" / "Binary_segmented"
OUTPUT_ROOT      = paths.FEATURES_DIR
CELLPOSE_MODEL   = str(paths.MODELS / "cpsam_20261030_134957")   # was "cpsam": stock model!

# Which stages to run (later stages reuse the saved outputs of earlier ones)
RUN_SEGMENTATION = True
RUN_DICE         = False #dice score is from older runs and not used in this projects final output. 
RUN_FEATURES     = True

# Segmentation
CELLPOSE_MODEL    = "cpsam"   # standard Cellpose 4 model
USE_PREPROCESSING = False     # grey + invert + blur + CLAHE + normalise before Cellpose
SKIP_EXISTING     = True      # don't re-segment images that already have a .npy mask

# Dice
INVERT_GROUND_TRUTH = True    # True if ground truth has cells black on white
GT_THRESHOLD        = 127     # grey value above which a ground-truth pixel counts as cell

# Features
USE_DICE_FILTER = True        # False = extract features from every segmented image
DICE_THRESHOLD  = 0.0         # keep images with Dice above this
MIN_CELL_AREA   = 50          # ignore objects smaller than this (pixels)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
# ══════════════════════════════════════════════════════════════════════════════


RUN_DIR  = os.path.join(OUTPUT_ROOT, RUN_NAME)
PNG_DIR  = os.path.join(RUN_DIR, "segmentations")
NPY_DIR  = os.path.join(RUN_DIR, "npy_masks")
DICE_CSV = os.path.join(RUN_DIR, "dice_scores2.csv")
FEAT_CSV = os.path.join(RUN_DIR, "features2.csv")
CHECK_PNG = os.path.join(RUN_DIR, "feature_check2.png")


# ── Helpers ───────────────────────────────────────────────────────────────────

def find_images(folder):
    """Return {name_without_extension: full_path} for all images in a folder."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")
    images = {}
    for f in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(f)
        if ext.lower() in IMAGE_EXTENSIONS:
            if stem in images:
                print(f"  Warning: two files named '{stem}' in {folder}, using {images[stem]}")
                continue
            images[stem] = os.path.join(folder, f)
    return images


def npy_path(stem):
    return os.path.join(NPY_DIR, mask_name(stem))


def mask_name(stem):
    """Identifier used in all CSVs, e.g. 'segmentation_001_a.npy'."""
    return f"segmentation_{stem}.npy"


def stem_from_mask_name(name):
    """'segmentation_001_a.npy' -> '001_a' (removes exact prefix/suffix only)."""
    name = str(name)
    if name.startswith("segmentation_"):
        name = name[len("segmentation_"):]
    if name.endswith(".npy"):
        name = name[:-len(".npy")]
    return name


def png_path(stem):
    return os.path.join(PNG_DIR, f"segmentation_{stem}.png")


# ── Stage 1: Segmentation ─────────────────────────────────────────────────────

def normalize_img(img):
    """Percentile stretching (1-99%) to 0-255 uint8."""
    img_float = img.astype(np.float32)
    low, high = np.percentile(img_float, (1, 99))
    if high <= low:  # solid colour image
        return np.zeros_like(img, dtype=np.uint8)
    img_norm = np.clip((img_float - low) / (high - low), 0, 1)
    return (img_norm * 255).astype(np.uint8)


def image_preprocess(img):
    """Greyscale, invert, Gaussian denoise, CLAHE, normalise."""
    if img is None or img.size == 0:
        raise ValueError("Image not loaded correctly")
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    inverted = cv2.bitwise_not(gray)
    denoised = cv2.GaussianBlur(inverted, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return normalize_img(enhanced)


def save_mask_png(masks, path):
    """Scale labels to 0-255 for viewing; every cell stays visible (min value 1)."""
    if masks.max() > 0:
        visual = (masks.astype(np.float64) / masks.max() * 255).astype(np.uint8)
        visual[(masks > 0) & (visual == 0)] = 1
    else:
        visual = masks.astype(np.uint8)
    cv2.imwrite(path, visual)


def run_segmentation():
    print("\n=== Stage 1: Segmentation ===")
    from cellpose import models, io as cp_io  # imported here so later stages run without Cellpose
    import torch

    os.makedirs(PNG_DIR, exist_ok=True)
    os.makedirs(NPY_DIR, exist_ok=True)

    images = find_images(IMAGE_DIR)
    print(f"Found {len(images)} images in {IMAGE_DIR}")

    gpu = torch.cuda.is_available()
    print(f"Initialising Cellpose model '{CELLPOSE_MODEL}' (GPU: {gpu})...", flush=True)
    model = models.CellposeModel(gpu=gpu, pretrained_model=CELLPOSE_MODEL)

    for i, (stem, path) in enumerate(images.items(), 1):
        if SKIP_EXISTING and os.path.exists(npy_path(stem)):
            print(f"[{i}/{len(images)}] {stem}: mask exists, skipping")
            continue
        print(f"[{i}/{len(images)}] {stem}: segmenting...", flush=True)
        try:
            img = cp_io.imread(path)
        except Exception as e:
            print(f"  Error loading image: {e}")
            continue
        if USE_PREPROCESSING:
            img = image_preprocess(img)

        masks, flows, styles = model.eval(img, diameter=None)
        np.save(npy_path(stem), masks)
        save_mask_png(masks, png_path(stem))
        print(f"  {masks.max()} cells, saved.")

    with open(os.path.join(RUN_DIR, "image_paths.txt"), "w") as f:
        for path in images.values():
            f.write(path + "\n")
    print("Segmentation done.")


# ── Stage 2: Dice scores ──────────────────────────────────────────────────────

def dice_coefficient(truth, pred):
    """Standard Dice on two boolean arrays."""
    total = truth.sum() + pred.sum()
    if total == 0:
        return np.nan  # both empty: undefined
    return 2.0 * np.logical_and(truth, pred).sum() / total


def run_dice():
    print("\n=== Stage 2: Dice scores ===")
    truths = find_images(GROUND_TRUTH_DIR)
    print(f"Found {len(truths)} ground-truth masks in {GROUND_TRUTH_DIR}")

    rows = []
    for stem, truth_file in truths.items():
        mask_file = npy_path(stem)
        if not os.path.exists(mask_file):
            print(f"  {stem}: no segmentation found, skipping")
            continue

        gt = cv2.imread(truth_file, cv2.IMREAD_GRAYSCALE)
        if gt is None:
            print(f"  {stem}: could not read ground truth, skipping")
            continue
        if INVERT_GROUND_TRUTH:
            gt = cv2.bitwise_not(gt)
        truth = gt > GT_THRESHOLD

        masks = np.load(mask_file)
        if masks.shape != truth.shape:
            print(f"  {stem}: size mismatch (mask {masks.shape} vs truth {truth.shape}), skipping")
            continue

        score = dice_coefficient(truth, masks > 0)
        rows.append({
            "image": mask_name(stem),
            "ground_truth_file": os.path.basename(truth_file),
            "n_cells": int(len(np.unique(masks)) - 1),
            "dice": score,
        })
        print(f"  {stem}: dice = {score:.4f}")

    df = pd.DataFrame(rows, columns=["image", "ground_truth_file", "n_cells", "dice"])
    df.to_csv(DICE_CSV, index=False)
    print(f"Saved {len(df)} scores to {DICE_CSV}")
    if len(df):
        print(df["dice"].describe())
    return df


# ── Stage 3: Features ─────────────────────────────────────────────────────────

def select_images():
    """Names of images to extract features from (Dice-filtered or all)."""
    if USE_DICE_FILTER:
        if not os.path.exists(DICE_CSV):
            raise FileNotFoundError(f"No Dice results at {DICE_CSV}; run the Dice stage first "
                                    f"or set USE_DICE_FILTER = False")
        dice_df = pd.read_csv(DICE_CSV, dtype={"image": str})
        keep = [stem_from_mask_name(n) for n in dice_df.loc[dice_df["dice"] > DICE_THRESHOLD, "image"]]
        print(f"{len(keep)} of {len(dice_df)} images have Dice > {DICE_THRESHOLD}")
        return keep
    stems = sorted(stem_from_mask_name(f) for f in os.listdir(NPY_DIR) if f.endswith(".npy"))
    print(f"Dice filter off: using all {len(stems)} segmented images")
    return stems


def as_rgb(image):
    """Make sure the image has exactly 3 channels."""
    if image.ndim == 2:
        return np.stack([image] * 3, axis=-1)
    return image[..., :3]  # drops alpha if present


def feature_extractor(mask, image_name, image):
    records = []
    for prop in measure.regionprops(mask):
        if prop.area < MIN_CELL_AREA:
            continue
        rows, cols = prop.coords[:, 0], prop.coords[:, 1]
        pixels = image[rows, cols]
        r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
        records.append({
            "image":               image_name,
            "cell_id":             prop.label,
            "area":                prop.area,
            "perimeter":           prop.perimeter,
            "convex_area":         prop.area_convex,
            "equivalent_diameter": prop.equivalent_diameter_area,
            "major_axis_length":   prop.axis_major_length,
            "minor_axis_length":   prop.axis_minor_length,
            "eccentricity":        prop.eccentricity,
            "solidity":            prop.solidity,
            "extent":              prop.extent,
            "circularity":         (4 * np.pi * prop.area) / (prop.perimeter ** 2 + 1e-6),
            "convex_perimeter":    prop.perimeter_crofton,
            "aspect_ratio":        prop.axis_major_length / (prop.axis_minor_length + 1e-6),
            "intensity_mean":      pixels.mean(),
            "intensity_std":       pixels.std(),
            "r_mean": r.mean(), "g_mean": g.mean(), "b_mean": b.mean(),
            "r_std":  r.std(),  "g_std":  g.std(),  "b_std":  b.std(),
        })
    return records


def save_feature_check(mask, image_name, df):
    """Plot labels + boundaries with cell IDs and save as PNG."""
    boundaries = find_boundaries(mask, mode="outer")
    kept_ids = set(df.loc[df["image"] == image_name, "cell_id"])
    plt.figure(figsize=(8, 8))
    plt.imshow(mask, cmap="nipy_spectral")
    plt.imshow(boundaries, cmap="Reds", alpha=0.8)
    for prop in measure.regionprops(mask):
        if prop.label in kept_ids:
            y, x = prop.centroid
            plt.text(x, y, str(prop.label), color="white", fontsize=6, ha="center", va="center")
    plt.title(f"Feature check: {image_name}")
    plt.axis("off")
    plt.savefig(CHECK_PNG, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved check plot to {CHECK_PNG}")


def run_features():
    print("\n=== Stage 3: Features ===")
    originals = find_images(IMAGE_DIR)
    selected = select_images()

    all_records = []
    check_done = False
    for stem in selected:
        mask_file = npy_path(stem)
        if not os.path.exists(mask_file):
            print(f"  {stem}: no mask found, skipping")
            continue
        if stem not in originals:
            print(f"  {stem}: no original image in {IMAGE_DIR}, skipping")
            continue

        mask = np.load(mask_file)
        image = as_rgb(io.imread(originals[stem]))
        if image.shape[:2] != mask.shape:
            print(f"  {stem}: size mismatch (image {image.shape[:2]} vs mask {mask.shape}), skipping")
            continue

        records = feature_extractor(mask, mask_name(stem), image)
        all_records.extend(records)
        print(f"  {stem}: {len(records)} cells extracted")

        if not check_done and records:
            save_feature_check(mask, mask_name(stem), pd.DataFrame(records))
            check_done = True

    df = pd.DataFrame(all_records)
    df.to_csv(FEAT_CSV, index=False)
    print(f"Saved {len(df)} cells from {df['image'].nunique() if len(df) else 0} images to {FEAT_CSV}")
    if len(df):
        print(df["area"].describe())
    return df


# ── Run ───────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    print(f"Run: {RUN_NAME}  ->  {RUN_DIR}")
    if RUN_SEGMENTATION:
        run_segmentation()
    if RUN_DICE:
        run_dice()
    if RUN_FEATURES:
        run_features()
    print("\nPipeline finished.")


if __name__ == "__main__":
    main()