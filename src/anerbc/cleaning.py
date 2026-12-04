import os
import numpy as np
import pandas as pd
from skimage.measure import regionprops
from pathlib import Path

# ── settings ────────────────────────────────────────────────
from anerbc import paths
RESULTS_DIR = paths.FEATURES_DIR
RUNS        = ["anemic_run", "healthy_run"]   # folders in Results
IN_NAME     = "features.csv"                 # table written by the segmentation pipeline
OUT_NAME    = "featuresclean.csv"
MASK_FOLDER = "npy_masks"                      # folder with segmentation_*.npy in each run

REMOVE_BORDER       = True
DOUBLET_FACTOR      = 2.0   # drop cells > 2 x the image's median area; None = keep all
MIN_AREA_PX         = None  # optional fixed per-cell limits (off: see the magnification issue)
MAX_AREA_PX         = None
MAX_SMEAR_MEAN_AREA = 800   # drop WHOLE smears above this mean cell area (zoomed-in group)


def clean_run(run):
    df = pd.read_csv(os.path.join(RESULTS_DIR, run, IN_NAME))
    mask_dir = os.path.join(RESULTS_DIR, run, MASK_FOLDER)
    kept, report = [], []

    for image, cells in df.groupby("image", sort=True):
        mask = np.load(os.path.join(mask_dir, image)).astype(np.int32)
        H, W = mask.shape
        props = {p.label: p for p in regionprops(mask)}

        # check that cell_id is the mask label (pixel count ~ area)
        matched = np.array([cid in props and abs(props[cid].area - a) <= max(2, 0.02 * a)
                            for cid, a in zip(cells.cell_id, cells.area)])

        border = np.array([cid in props and (props[cid].bbox[0] == 0 or props[cid].bbox[1] == 0 or
                                             props[cid].bbox[2] == H or props[cid].bbox[3] == W)
                           for cid in cells.cell_id])
        drop = border.copy() if REMOVE_BORDER else np.zeros(len(cells), bool)
        if MIN_AREA_PX is not None:
            drop |= cells.area.to_numpy() < MIN_AREA_PX
        if MAX_AREA_PX is not None:
            drop |= cells.area.to_numpy() > MAX_AREA_PX

        med = np.median(cells.area.to_numpy()[~drop]) if (~drop).any() else np.nan
        doublet = (cells.area.to_numpy() > DOUBLET_FACTOR * med) & ~drop \
            if DOUBLET_FACTOR is not None else np.zeros(len(cells), bool)
        drop |= doublet

        keep = cells[~drop].copy()
        keep["img_h"], keep["img_w"] = H, W
        keep["img_median_area"] = np.median(keep.area) if len(keep) else np.nan
        mean_area = keep.area.mean() if len(keep) else np.nan
        zoomed = MAX_SMEAR_MEAN_AREA is not None and mean_area > MAX_SMEAR_MEAN_AREA
        if not zoomed:
            kept.append(keep)

        report.append({"run": run, "image": image, "cells_in": len(cells),
                       "border": int(border.sum()), "doublet": int(doublet.sum()),
                       "cells_out": 0 if zoomed else len(keep), "id_match": matched.mean(),
                       "mean_area": mean_area, "excluded_zoomed": bool(zoomed),
                       "img_h": H, "img_w": W})

    if not kept:
        raise ValueError(f"{run}: every smear was excluded; check MAX_SMEAR_MEAN_AREA")
    out = pd.concat(kept, ignore_index=True)
    out.to_csv(os.path.join(RESULTS_DIR, run, OUT_NAME), index=False)
    print(f"{run}: {df.image.nunique()} -> {out.image.nunique()} images, {len(df)} -> {len(out)} cells")
    return pd.DataFrame(report)

def main(): 
    rep = pd.concat([clean_run(r) for r in RUNS], ignore_index=True)
    rep["label"] = np.where(rep.image.str.contains(r"_a[._]"), "anemic", "healthy")
    rep.to_csv(os.path.join(RESULTS_DIR, "cleaning_report.csv"), index=False)

    print(f"\ncell_id matches mask label: {rep.id_match.mean():.1%} of cells (should be close to 100%)")
    g = rep.groupby("label")
    print("\nPer class:")
    print(pd.DataFrame({
        "images": g.size(),
        "cells_in": g.cells_in.sum(),
        "border_%": (100 * g.border.sum() / g.cells_in.sum()).round(2),
        "doublet_%": (100 * g.doublet.sum() / g.cells_in.sum()).round(2),
        "zoomed_excluded": g.excluded_zoomed.sum(),
        "images_kept": g.size() - g.excluded_zoomed.sum(),
        "cells_out": g.cells_out.sum(),
    }).to_string())
    print("\nImage sizes (h x w) per class and group:")
    print(rep.groupby(["label", "excluded_zoomed", "img_h", "img_w"]).size().to_string())

if __name__ == "__main__":
    main()
