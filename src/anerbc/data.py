"""
data.py

Shared data loading, labelling, aggregation and fold-safe preprocessing for
the blood-cell morphology project. Imported by Track A and Track B; nothing
runs on import.

Labels come from the image name: "_a" = anemic, "_h" = healthy, "_l" = leukemia
(e.g. "segmentation_001_a.npy").
"""

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# CONFIG — defaults. Override by passing arguments to functions.
# ─────────────────────────────────────────────────────────────
from anerbc import paths
CSV_HEALTHY = paths.CLEAN_CSV["healthy"]
CSV_ANEMIC  = paths.CLEAN_CSV["anemic"]

DATASET_TYPE  = "anerbc1"
MIN_SUBIMAGES = 1      # AneRBC-II: keep original images with at least this many subimages


# ── Feature set definitions ───────────────────────────────────
FEATURE_SETS = {
    "morphology": [
        "area", "perimeter", "convex_area", "equivalent_diameter",
        "major_axis_length", "minor_axis_length", "eccentricity",
        "solidity", "extent", "circularity", "aspect_ratio",
    ],
    "morphology_intensity": [
        "area", "perimeter", "convex_area", "equivalent_diameter",
        "major_axis_length", "minor_axis_length", "eccentricity",
        "solidity", "extent", "circularity", "aspect_ratio",
        "intensity_mean", "intensity_std",
        "r_mean", "g_mean", "b_mean",
        "r_std", "g_std", "b_std",
    ],
    "morphology_agg": [
        "area_mean", "area_std", "area_median", "area_skew",
        "eccentricity_mean", "eccentricity_std", "eccentricity_skew",
        "solidity_mean", "solidity_std",
        "major_axis_length_mean", "major_axis_length_std",
        "minor_axis_length_mean", "minor_axis_length_std", "minor_axis_length_skew",
        "circularity_mean", "circularity_std", "circularity_skew",
        "equivalent_diameter_mean", "equivalent_diameter_std",
        "cell_id_count",
    ],
    "morphology_intensity_agg": [
        "area_mean", "area_std", "area_median",
        "eccentricity_mean", "eccentricity_std",
        "solidity_mean", "solidity_std",
        "major_axis_length_mean", "major_axis_length_std",
        "minor_axis_length_mean", "minor_axis_length_std",
        "circularity_mean", "circularity_std",
        "equivalent_diameter_mean", "equivalent_diameter_std",
        "intensity_mean_mean", "intensity_mean_std",
        "r_mean_mean", "r_mean_std",
        "g_mean_mean", "g_mean_std",
        "b_mean_mean", "b_mean_std",
        "cell_id_count",
    ],
    "morphology_agg_clusters": [
        "area_mean", "area_std", "area_median", "area_skew",
        "eccentricity_mean", "eccentricity_std", "eccentricity_skew",
        "solidity_mean", "solidity_std",
        "major_axis_length_mean", "major_axis_length_std",
        "minor_axis_length_mean", "minor_axis_length_std", "minor_axis_length_skew",
        "circularity_mean", "circularity_std", "circularity_skew",
        "equivalent_diameter_mean", "equivalent_diameter_std",
        "cell_id_count", "cluster_large_prop", "cluster_leftover_prop",
        "cluster_unround_prop",
    ],
    "morphology_minimal": ["aspect_ratio", "solidity", "extent", "circularity", "area"],
}

# Columns to aggregate — morphology only vs morphology + intensity
AGG_COLS_MORPHOLOGY = {
    "area": ["mean", "std", "median", "skew"],
    "eccentricity": ["mean", "std", "skew"],
    "solidity": ["mean", "std"],
    "major_axis_length": ["mean", "std"],
    "minor_axis_length": ["mean", "std", "skew"],
    "circularity": ["mean", "std", "skew"],
    "equivalent_diameter": ["mean", "std"],
    "cell_id": "count",
}

AGG_COLS_INTENSITY = {
    **AGG_COLS_MORPHOLOGY,
    "intensity_mean": ["mean", "std"],
    "r_mean": ["mean", "std"],
    "g_mean": ["mean", "std"],
    "b_mean": ["mean", "std"],
}


# ── Label extraction ──────────────────────────────────────────
def get_label(filename):
    if "_a." in filename or "_a_" in filename:
        return "anemic"
    elif "_h." in filename or "_h_" in filename:
        return "healthy"
    elif "_l." in filename or "_l_" in filename:
        return "leukemia"
    return "unknown"


# ── Load and prepare cell-level df ───────────────────────────
def load_data(csv_healthy=CSV_HEALTHY, csv_anemic=CSV_ANEMIC):
    """Stack the healthy and anemic feature tables and add a 'label' column."""
    for path in (csv_healthy, csv_anemic):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Feature table not found: {path}")
    df = pd.concat([pd.read_csv(csv_healthy), pd.read_csv(csv_anemic)], ignore_index=True)
    df["label"] = df["image"].apply(get_label)

    unknown = df.loc[df["label"] == "unknown", "image"].unique()
    if len(unknown):
        print(f"WARNING: {len(unknown)} images have no _a/_h/_l tag, e.g. {list(unknown[:3])}")
    print(f"Loaded {len(df)} cells — label counts:\n{df['label'].value_counts()}\n")
    return df


# ── Aggregation ───────────────────────────────────────────────
def aggregate(df, dataset_type=DATASET_TYPE, include_intensity=False,
              min_subimages=MIN_SUBIMAGES):
    """
    Aggregate cell-level df to image level.
    dataset_type: 'anerbc1' — image name IS the original image
                  'anerbc2' — extract original image ID from subimage filename,
                              e.g. segmentation_0001_01_h.npy -> 0001_h
    min_subimages: AneRBC-II only; drop original images with fewer subimages.
    """
    df = df.copy()
    if dataset_type == "anerbc2":
        tag = {"anemic": "a", "healthy": "h", "leukemia": "l"}
        df["original_image"] = [
            name.split("_")[1] + "_" + tag.get(label, "unknown")
            for name, label in zip(df["image"], df["label"])
        ]

        subimage_counts = df.groupby("original_image")["image"].nunique()
        label_map = df.groupby("original_image")["label"].first()
        print("Original images surviving per subimage minimum:")
        for threshold in [1, 2, 3, 4]:
            valid = subimage_counts[subimage_counts >= threshold].index
            surviving = label_map[label_map.index.isin(valid)].value_counts()
            print(f"  >= {threshold}: {surviving.to_dict()}")

        valid = subimage_counts[subimage_counts >= min_subimages].index
        df = df[df["original_image"].isin(valid)]
        if df["original_image"].nunique() == 0:
            raise ValueError(f"No images left after min_subimages={min_subimages}")
        print(f"AneRBC-II: {df['original_image'].nunique()} original images "
              f"with >= {min_subimages} subimages")
    elif dataset_type == "anerbc1":
        df["original_image"] = df["image"]
    else:
        raise ValueError(f"dataset_type must be 'anerbc1' or 'anerbc2', got {dataset_type!r}")

    agg_cols = AGG_COLS_INTENSITY if include_intensity else AGG_COLS_MORPHOLOGY
    agg = df.groupby("original_image").agg(agg_cols).reset_index()
    agg.columns = ["_".join(col).strip("_") for col in agg.columns.values]

    label_map = df.groupby("original_image")["label"].first()
    agg["label"] = agg["original_image"].map(label_map)

    print(f"Aggregated df: {len(agg)} images — label counts:\n{agg['label'].value_counts()}\n")
    return agg


# ── Preprocessing ─────────────────────────────────────────────
def preprocess(df, features):
    """
    Scale + remove outliers on the WHOLE dataframe. Leaks test-fold statistics
    if used before a split/CV; for CV work use preprocess_raw() +
    fit_transform_train() + apply_transform() instead.
    """
    X = df[features].values
    y = df["label"].values
    X_scaled = StandardScaler().fit_transform(X)
    mask = (np.abs(X_scaled) < 3).all(axis=1)
    print(f"Outlier removal: {len(X)} → {mask.sum()} rows kept")
    return X_scaled[mask], y[mask]


def get_pca_loadings(df, features, n_components=7):
    """PCA loadings (features x PCs) as a DataFrame, without plotting."""
    from sklearn.decomposition import PCA
    X, _ = preprocess(df, features)
    n_comp = min(n_components, len(features))
    pca = PCA(n_components=n_comp).fit(X)
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    return pd.DataFrame(loadings, index=features,
                        columns=[f"PC{i + 1}" for i in range(n_comp)])


def preprocess_raw(df, features):
    """Raw (unscaled) X, y. Scale per fold with the two functions below."""
    return df[features].values, df["label"].values


def fit_transform_train(X_train, outlier_threshold=3):
    """
    Fit StandardScaler on the training fold only, transform it, and remove
    outliers (|z| >= outlier_threshold). Returns (X_train_clean, keep_mask, scaler);
    apply the same scaler to the test fold with apply_transform().
    """
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    mask = (np.abs(X_train_scaled) < outlier_threshold).all(axis=1)
    print(f"  [train fold] Outlier removal: {len(X_train)} → {mask.sum()} rows kept")
    return X_train_scaled[mask], mask, scaler


def apply_transform(X, scaler):
    """Scale new data (e.g. a test fold) with an already-fitted scaler.
    Test rows are never dropped."""
    return scaler.transform(X)