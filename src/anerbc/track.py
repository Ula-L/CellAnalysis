"""
Track: classify a whole blood smear from the DISTRIBUTION of its cells.

Input:  the per-cell feature tables written by data.py (features.csv),
        labelled from the image name (_a = anemic, _h = healthy).
Model:  a 1D CNN, an MLP, or a small set-transformer on a per-smear tensor
        of shape (channels, n_bins).

MODEL:
    "CNN" / "MLP"   - use TENSOR to pick the representation:
        "hist"  - per-feature histograms (quantile or uniform bins)
        "shuf"  - N randomly sampled cells per smear, raw feature values
        "quant" - per-feature quantile curves
        "cojo"  - histograms + pairwise rank-difference histograms
        "ecf"   - empirical characteristic function on random projections
    "TRANSFORMER"   - TENSOR is ignored; pick TEST instead:
        TEST = 1  - one token per feature (its histogram or quantile curve).
                    Occlusion = which FEATURES the classifier needs.
        TEST = 2  - one token per region of REGION_FEATURE's distribution
                    (lower tail ... upper tail, cut at REGIONS percentiles).
                    Occlusion = which PART of that distribution matters.

Modes (MODE):
    "baseline" - fast sanity check: constant predictor, logistic regression
                 on the same tensor, and timing of a few single trainings.
                 Run this first.
    "sweep"    - nested cross-validation over several split seeds.
                 This is the number to report.

Transformer runs additionally write occlusion results: for every outer fold,
each token is masked in turn on the test smears and the AUC drop is recorded.
Tokens are randomly dropped during training (TOKEN_DROP) so that masking at
test time is something the model has seen.

Everything fitted from data (bin edges, region cuts, ECF basis, scaler,
threshold) is fitted on the training smears of each fold only.

Run:   python track.py
"""

import os
import csv
import glob
import math
import time
import platform
import threading

try:
    import psutil                      # preinstalled
except ImportError:                    # resource logging falls back to ru_maxrss
    psutil = None

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")  # no display on HPC; plots are saved
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from pathlib import Path

from anerbc import data as fp

# ═════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════
from anerbc import paths
BASE_DIR    = paths.ROOT
CSV_HEALTHY = paths.CLEAN_CSV["healthy"]     
CSV_ANEMIC  = paths.CLEAN_CSV["anemic"]
FEATURE_SET = "morphology_minimal"  # key in feauterpip.FEATURE_SETS

MODE  = "sweep"     # "baseline" or "sweep"
MODEL = "TRANSFORMER"  # "CNN", "MLP" or "TRANSFORMER"

# --- CNN / MLP only ---
TENSOR = "ecf"         # "hist", "shuf", "quant", "cojo", "ecf"

# --- TRANSFORMER only ---
TEST           =  2                       # 1 = token per feature, 2 = regions of one feature
TEST1_TOKENS   = "hist"                   # test 1 token content: "hist" or "quant"
REGION_FEATURE = "circularity"                   # test 2: which feature to split into regions
REGION_MODE    = "relative"               # test 2: "relative" or "pooled" (see below)
#   "relative": regions cut around EACH SMEAR'S OWN mean, in SD units, plus a
#               separate mean token and SD token. Region tokens then carry shape
#               only, so "tail matters more than mean" is a real comparison.
#   "pooled":   regions cut at fixed percentiles of all training cells (REGIONS).
#               A mean shift moves cells between regions, so tails and mean
#               cannot be told apart.
RELATIVE_CUTS  = (-1.0, 0.0, 1.0)         # "relative": cuts in SD units -> 4 regions
RELATIVE_CLIP  = 3.0                      # "relative": outer regions end at ±3 SD
REGIONS        = (0, 10, 25, 75, 90, 100) # "pooled": percentile cuts on pooled training cells
TOKEN_DROP     = 0.2                      # prob. of dropping each token during training

# Output folder is derived from the settings above (see output_dir()).
OUT_ROOT    = paths.MAIN                    
ID_COL         = "original_image"  # preferred smear-ID column; see resolve_id_col()
ID_CANDIDATES  = ("original_image", "image")  # tried in this order if ID_COL is missing
LABEL_COL      = "label"
POSITIVE_CLASS = "anemic"      # positive = the condition you screen for
DROP_DUPLICATES = True         # remove smears with identical cell statistics

# Tensor settings
EDGE_MODE    = "quantile"                    # "quantile" (equal-mass) or "uniform"
CLIP_PCT     = (1, 99)                       # only used by EDGE_MODE="uniform"
N_CELLS_SHUF = 512                           # cells sampled per smear for "shuf"
ECF_SCALES   = tuple(np.geomspace(0.5, 4, 4))  # (0.5, 1.0, 2.0, 4.0)

# Training (fixed, not swept; epochs handled by early stopping)
SEED         = 42
MAX_EPOCHS   = 200
PATIENCE     = 20
BATCH_SIZE   = 32
WEIGHT_DECAY = 1e-4
CNN_HIDDEN   = 32      # hidden layer of the CNN head

# Cross-validation
OUTER_FOLDS = 5
INNER_FOLDS = 3
#SWEEP_SEEDS = [42, 1, 7, 13, 99]   # one full nested CV per outer split seed
SWEEP_SEEDS = list(paths.SEEDS)              # was [42, 1]
SELECT_METRIC = "auc"              # threshold-free, drives config selection
N_SEARCH = 20                      # configs sampled from GRID

# n_bins is the length of the distribution axis for hist/quant/cojo/ecf
# (ignored by "shuf", which uses N_CELLS_SHUF). For TEST 2 it is the number
# of sub-bins inside each region, so it is kept small.
GRIDS = {
    "CNN": {
        "n_bins":       [32, 64],
        "depth":        [2, 3],
        "channel_base": [16, 32],
        "final_pool":   [4, 8],
        "kernel_size":  [3, 5],
        "dropout":      [0.3],
        "lr":           [1e-3],
    },
    "MLP": {
        "hidden_dim": [64, 128],
        "dropout":    [0.3, 0.5],
        "lr":         [1e-3],
        "n_bins":     [32, 64],
    },
    "TRANSFORMER": {
        "n_bins":  [32, 64] if TEST == 1 else [8, 16],
        "d_model": [16, 32],
        "heads":   [2],
        "layers":  [1, 2],
        "dropout": [0.3, 0.5],
        "lr":      [3e-4, 1e-3],
    },
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set in main() once the settings are resolved
FEATURES = None   # list of feature names, in column order of each cells array
OUT_DIR = None    # output folder for this run


def resolve_tensor():
    """Which tensor this run actually builds."""
    if MODEL != "TRANSFORMER":
        return TENSOR
    if TEST == 1:
        if TEST1_TOKENS not in ("hist", "quant"):
            raise ValueError(f"TEST1_TOKENS must be 'hist' or 'quant', got {TEST1_TOKENS!r}")
        return TEST1_TOKENS
    if TEST == 2:
        if REGION_MODE not in ("relative", "pooled"):
            raise ValueError(f"REGION_MODE must be 'relative' or 'pooled', got {REGION_MODE!r}")
        return "regions"
    raise ValueError(f"TEST must be 1 or 2, got {TEST!r}")


def output_dir(tensor):
    if MODEL == "TRANSFORMER":
        name = (f"transformer_test1_{tensor}" if TEST == 1
                else f"transformer_test2_{REGION_FEATURE}_{REGION_MODE}")
    else:
        name = f"{tensor}_{MODEL}"
    return os.path.join(OUT_ROOT, name)


# ═════════════════════════════════════════════════════════════
# 1. DATA
# ═════════════════════════════════════════════════════════════

def resolve_id_col(df):
    """Find the smear-ID column: ID_COL if present, else the first of
    ID_CANDIDATES, else any column whose name contains 'image'."""
    cols = list(df.columns)
    for name in (ID_COL, *ID_CANDIDATES):
        if name in cols:
            return name
    lowered = [c for c in cols if "image" in str(c).lower()]
    if len(lowered) == 1:
        return lowered[0]
    if len(lowered) > 1:
        raise KeyError(f"several image-like columns {lowered}; set ID_COL to one of them")
    raise KeyError(f"no image ID column found; columns are {cols}")


def drop_duplicate_smears(df, id_col=None):
    """Remove smears whose cell count + size statistics are identical."""
    id_col = ID_COL if id_col is None else id_col
    if id_col not in df.columns:
        raise KeyError(f"'{id_col}' not in columns: {list(df.columns)}")
    fpr = (df.groupby(id_col)
             .agg(n_cells=("area", "count"), area_mean=("area", "mean"),
                  area_std=("area", "std"), perim_mean=("perimeter", "mean"))
             .round(6).reset_index())
    dup = fpr.duplicated(subset=["n_cells", "area_mean", "area_std", "perim_mean"], keep="first")
    dup_images = fpr.loc[dup, id_col]
    print(f"Found {len(dup_images)} duplicate smears of {len(fpr)}")
    out = df[~df[id_col].isin(dup_images)].copy()
    print(f"Cells before: {len(df)}, after: {len(out)}")
    return out


def prepare_smears(df, features):
    """Per-cell rows -> one (n_cells, n_features) array per smear, plus labels."""
    missing = [c for c in [ID_COL, LABEL_COL, *features] if c not in df.columns]
    if missing:
        raise KeyError(f"columns {missing} not found; available: {list(df.columns)}")

    cells, raw, ids = [], [], []
    for sid, g in df.groupby(ID_COL, sort=True):
        labels = g[LABEL_COL].unique()
        if len(labels) != 1:
            raise ValueError(f"Smear {sid} has more than one label: {labels}")
        cells.append(g[features].to_numpy(dtype=np.float64))
        raw.append(labels[0])
        ids.append(sid)

    raw = np.asarray(raw)
    classes = sorted(np.unique(raw).tolist())
    if len(classes) != 2:
        raise ValueError(f"binary only; got classes {classes}")
    if POSITIVE_CLASS not in classes:
        raise ValueError(f"POSITIVE_CLASS={POSITIVE_CLASS!r} not in {classes}")
    y = (raw == POSITIVE_CLASS).astype(int)

    negative = next(c for c in classes if c != POSITIVE_CLASS)
    print(f"label mapping: {negative} -> 0, {POSITIVE_CLASS} -> 1 (positive)")
    print(f"smear counts: {dict(zip(*np.unique(raw, return_counts=True)))}")
    return cells, y, np.asarray(ids)


def describe_cell_counts(cells):
    n = np.array([c.shape[0] for c in cells])
    print(f"cells per smear: min {n.min()}  median {int(np.median(n))}  "
          f"max {n.max()}  std {n.std():.0f}")


def suggest_bins_fd(cells):
    """Freedman-Diaconis bin count (m = median cells per smear), for reference."""
    m = int(np.median([c.shape[0] for c in cells]))
    pooled = np.concatenate(cells, axis=0)
    counts = []
    for j in range(pooled.shape[1]):
        v = pooled[:, j]
        iqr = np.percentile(v, 75) - np.percentile(v, 25)
        span = np.percentile(v, 99) - np.percentile(v, 1)
        width = 2.0 * iqr / (m ** (1.0 / 3.0))
        if width > 0:
            counts.append(span / width)
    if counts:
        print(f"Freedman-Diaconis suggestion (m={m} cells/smear): "
              f"median {int(np.median(counts))} bins "
              f"(range {int(np.min(counts))}-{int(np.max(counts))} across features)")


# ═════════════════════════════════════════════════════════════
# 2. TENSORS  (everything fitted on training smears only)
# ═════════════════════════════════════════════════════════════

def fit_edges(cells, idx, n_bins):
    """Per-feature bin edges from the training smears' cells."""
    pooled = np.concatenate([cells[i] for i in idx], axis=0)
    edges = []
    for j in range(pooled.shape[1]):
        v = pooled[:, j]
        e = None
        if EDGE_MODE == "quantile":
            e = np.unique(np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1)))
            if len(e) != n_bins + 1:
                e = None                      # ties collapsed edges -> fall back
        if e is None:                         # equal-width, robust range
            lo, hi = np.percentile(v, CLIP_PCT)
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = float(v.min()), float(v.max())
            if hi <= lo:
                hi = lo + 1e-9
            e = np.linspace(lo, hi, n_bins + 1)
        edges.append(e)
    return edges


def hist_tensor(cells, idx, edges):
    """(n_smears, n_features, n_bins) relative-frequency histograms.
    Out-of-range values are clipped into the edge bins, not dropped."""
    n_bins = len(edges[0]) - 1
    out = np.zeros((len(idx), len(edges), n_bins), dtype=np.float32)
    for r, i in enumerate(idx):
        c = cells[i]
        for j, e in enumerate(edges):
            counts, _ = np.histogram(np.clip(c[:, j], e[0], e[-1]), bins=e)
            total = counts.sum()
            if total:
                out[r, j] = counts / total
    return out


def shuffled_tensor(cells, idx, n=N_CELLS_SHUF, seed=SEED):
    rng = np.random.default_rng(seed)
    k = cells[0].shape[1]
    out = np.zeros((len(idx), k, n), np.float32)
    for r, i in enumerate(idx):
        c = cells[i]
        sel = rng.choice(len(c), n, replace=len(c) < n)
        out[r] = c[sel].T
    return out


def quantile_tensor(cells, idx, m):
    levels = np.linspace(0, 1, m)
    k = cells[0].shape[1]
    out = np.zeros((len(idx), k, m), np.float32)
    for r, i in enumerate(idx):
        out[r] = np.quantile(cells[i], levels, axis=0).T
    return out


def pair_tensor(cells, idx, m):
    k = cells[0].shape[1]
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    out = np.zeros((len(idx), len(pairs), m), np.float32)
    for r, i in enumerate(idx):
        X = cells[i]
        U = np.column_stack([rankdata(X[:, j]) / (len(X) + 1) for j in range(k)])
        for p, (a, b) in enumerate(pairs):
            h, _ = np.histogram(np.abs(U[:, a] - U[:, b]), bins=m, range=(0, 1))
            out[r, p] = h / h.sum()
    return out


def fit_ecf_basis(cells, train_idx, m=64, seed=SEED):
    """Cell scaler + m unit projection directions, ordered along the first
    principal axis of the standardised training cells."""
    pooled = np.concatenate([cells[i] for i in train_idx], axis=0)
    mu = pooled.mean(axis=0)
    sd = pooled.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (pooled - mu) / sd

    rng = np.random.default_rng(seed)
    T = rng.normal(size=(m, pooled.shape[1]))
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    _, _, Vt = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)
    T = T[np.argsort(T @ Vt[0])]
    return {"mu": mu, "sd": sd, "T": T}


def ecf_tensor(cells, idx, basis, scales=ECF_SCALES):
    """(n_smears, 2*len(scales), m): real and imaginary parts of the ECF,
    averaged over cells (so independent of cell count and order)."""
    mu, sd, T = basis["mu"], basis["sd"], basis["T"]
    out = np.zeros((len(idx), 2 * len(scales), T.shape[0]), dtype=np.float32)
    for r, i in enumerate(idx):
        P = ((cells[i] - mu) / sd) @ T.T
        for s, scale in enumerate(scales):
            Zs = scale * P
            out[r, 2 * s]     = np.cos(Zs).mean(axis=0)
            out[r, 2 * s + 1] = np.sin(Zs).mean(axis=0)
    return out


def fit_region_edges(cells, idx, j, n_sub):
    """TEST 2: cut feature j at REGIONS percentiles of the pooled training
    cells, then split each region into n_sub equal-width sub-bins."""
    pooled = np.concatenate([cells[i][:, j] for i in idx])
    cuts = np.percentile(pooled, REGIONS)
    edges = []
    for r in range(len(cuts) - 1):
        lo, hi = float(cuts[r]), float(cuts[r + 1])
        if hi <= lo:
            hi = lo + 1e-6
        edges.append(np.linspace(lo, hi, n_sub + 1))
    return edges


def region_tensor(cells, idx, j, redges):
    """TEST 2: (n_smears, n_regions, n_sub). Each row is the histogram of the
    smear's cells inside one region, divided by the smear's TOTAL cell count,
    so a token carries both how much mass falls in the region and its shape
    there. Values outside the training range go into the outermost regions."""
    R, n_sub = len(redges), len(redges[0]) - 1
    out = np.zeros((len(idx), R, n_sub), dtype=np.float32)
    for r, i in enumerate(idx):
        v = cells[i][:, j]
        if len(v) == 0:
            continue
        for k, e in enumerate(redges):
            lo, hi = e[0], e[-1]
            if k == 0:
                sel = np.clip(v[v <= hi], lo, hi)
            elif k == R - 1:
                sel = np.clip(v[v > lo], lo, hi)
            else:
                sel = v[(v > lo) & (v <= hi)]
            h, _ = np.histogram(sel, bins=e)
            out[r, k] = h / len(v)
    return out


def relative_region_tensor(cells, idx, j, n_sub):
    """TEST 2, REGION_MODE='relative': (n_smears, 2 + n_regions, n_sub).

    Token 0 = the smear's mean of feature j (repeated across the n_sub slots).
    Token 1 = the smear's SD of feature j (repeated).
    Tokens 2.. = regions cut around the smear's OWN mean in SD units
                 (RELATIVE_CUTS, outer edges at ±RELATIVE_CLIP). Each is a
                 histogram of standardised values inside that region, divided
                 by the smear's total cell count. Mean and SD are removed from
                 these tokens by construction, so they carry shape only.
    Nothing is fitted, so nothing can leak between folds."""
    edges_z = [-RELATIVE_CLIP, *RELATIVE_CUTS, RELATIVE_CLIP]
    R = len(edges_z) - 1
    out = np.zeros((len(idx), 2 + R, n_sub), dtype=np.float32)
    for r, i in enumerate(idx):
        v = cells[i][:, j]
        if len(v) == 0:
            continue
        m, s = v.mean(), v.std()
        out[r, 0] = m
        out[r, 1] = s
        z = (v - m) / (s if s > 1e-8 else 1.0)
        z = np.clip(z, -RELATIVE_CLIP, RELATIVE_CLIP)
        for k in range(R):
            lo, hi = edges_z[k], edges_z[k + 1]
            sel = z[(z >= lo) & (z < hi)] if k < R - 1 else z[z >= lo]
            h, _ = np.histogram(sel, bins=np.linspace(lo, hi, n_sub + 1))
            out[r, 2 + k] = h / len(v)
    return out


def build_tensors(cfg, cells, train_idx, test_idx):
    """Fit the representation on train_idx, apply it to both splits."""
    n_bins = cfg["n_bins"]
    if TENSOR == "hist":
        edges = fit_edges(cells, train_idx, n_bins)
        return hist_tensor(cells, train_idx, edges), hist_tensor(cells, test_idx, edges)
    if TENSOR == "shuf":
        return shuffled_tensor(cells, train_idx), shuffled_tensor(cells, test_idx)
    if TENSOR == "quant":
        return quantile_tensor(cells, train_idx, n_bins), quantile_tensor(cells, test_idx, n_bins)
    if TENSOR == "cojo":
        edges = fit_edges(cells, train_idx, n_bins)
        X_tr = np.concatenate([hist_tensor(cells, train_idx, edges),
                               pair_tensor(cells, train_idx, n_bins)], axis=1)
        X_te = np.concatenate([hist_tensor(cells, test_idx, edges),
                               pair_tensor(cells, test_idx, n_bins)], axis=1)
        return X_tr, X_te
    if TENSOR == "ecf":
        basis = fit_ecf_basis(cells, train_idx, m=n_bins)
        return ecf_tensor(cells, train_idx, basis), ecf_tensor(cells, test_idx, basis)
    if TENSOR == "regions":
        j = FEATURES.index(REGION_FEATURE)
        if REGION_MODE == "relative":
            return (relative_region_tensor(cells, train_idx, j, n_bins),
                    relative_region_tensor(cells, test_idx, j, n_bins))
        redges = fit_region_edges(cells, train_idx, j, n_bins)
        return (region_tensor(cells, train_idx, j, redges),
                region_tensor(cells, test_idx, j, redges))
    raise ValueError(f"unknown tensor {TENSOR!r}")


def token_names():
    """One name per channel/token, in tensor order (used for occlusion output)."""
    if TENSOR == "regions" and REGION_MODE == "relative":
        e = [-RELATIVE_CLIP, *RELATIVE_CUTS, RELATIVE_CLIP]
        f = lambda x: "mean" if x == 0 else f"{x:+g}sd"
        regions = []
        for k, (a, b) in enumerate(zip(e[:-1], e[1:])):
            if k == 0:
                regions.append(f"{REGION_FEATURE}_below{f(b)}")
            elif k == len(e) - 2:
                regions.append(f"{REGION_FEATURE}_above{f(a)}")
            else:
                regions.append(f"{REGION_FEATURE}_{f(a)}..{f(b)}")
        return [f"{REGION_FEATURE}_MEAN", f"{REGION_FEATURE}_SD", *regions]
    if TENSOR == "regions":
        return [f"{REGION_FEATURE}_p{a}-{b}" for a, b in zip(REGIONS[:-1], REGIONS[1:])]
    return list(FEATURES)


# ═════════════════════════════════════════════════════════════
# 3. SCALING  (per channel AND per bin, fit on training smears only)
# ═════════════════════════════════════════════════════════════

def fit_scaler(X_train):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_scaler(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


# ═════════════════════════════════════════════════════════════
# 4. MODELS
# ═════════════════════════════════════════════════════════════

def group_norm(channels, max_groups=8):
    return nn.GroupNorm(math.gcd(channels, max_groups), channels)


def config_is_valid(cfg):
    """CNN: reject configs where AdaptiveAvgPool1d would have to upsample."""
    if MODEL == "CNN":
        length = N_CELLS_SHUF if TENSOR == "shuf" else cfg["n_bins"]
        return length >= (2 ** cfg["depth"]) * cfg["final_pool"]
    if MODEL == "TRANSFORMER":
        return cfg["d_model"] % cfg["heads"] == 0
    return True


class CellCNN1D(nn.Module):
    def __init__(self, in_channels, depth=2, channel_base=16, kernel_size=5,
                 final_pool=8, hidden_dim=CNN_HIDDEN, dropout=0.3):
        super().__init__()
        pad = kernel_size // 2
        widths = [in_channels] + [channel_base] * depth
        blocks = []
        for i in range(depth):
            blocks += [nn.Conv1d(widths[i], widths[i + 1], kernel_size, padding=pad),
                       group_norm(widths[i + 1]), nn.ReLU(), nn.AvgPool1d(2)]
        blocks.append(nn.AdaptiveAvgPool1d(final_pool))
        self.features = nn.Sequential(*blocks)

        flat_dim = channel_base * final_pool
        head = [nn.Flatten(), nn.Dropout(dropout)]
        if hidden_dim:
            head += [nn.Linear(flat_dim, hidden_dim), nn.ReLU(),
                     nn.Dropout(dropout), nn.Linear(hidden_dim, 1)]
        else:
            head += [nn.Linear(flat_dim, 1)]
        self.head = nn.Sequential(*head)

    def forward(self, x):
        return self.head(self.features(x)).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SetTransformer(nn.Module):
    """Each channel (feature for TEST 1, region for TEST 2) becomes one token:
    a shared linear embedding of its n_bins vector plus a learned token-identity
    vector. No positional encoding: tokens are a set. A CLS token is classified.

    self.mask (bool, n_tokens; True = hide) masks tokens at evaluation time for
    occlusion. During training each token is dropped with prob. token_drop."""

    def __init__(self, n_tokens, n_bins, d_model=32, heads=2, layers=1,
                 dropout=0.3, token_drop=TOKEN_DROP):
        super().__init__()
        self.embed = nn.Linear(n_bins, d_model)
        self.tok_id = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.token_drop = token_drop
        self.mask = None

    def _tokens(self, x):                                    # (B, n_tokens, n_bins)
        B, n, _ = x.shape
        t = self.embed(x) + self.tok_id
        t = torch.cat([self.cls.expand(B, -1, -1), t], dim=1)

        hide = torch.zeros(B, n, dtype=torch.bool, device=x.device)
        if self.training and self.token_drop > 0:
            hide |= torch.rand(B, n, device=x.device) < self.token_drop
        if self.mask is not None:
            hide |= self.mask.to(x.device).unsqueeze(0)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), hide], dim=1)
        return t, pad

    def forward(self, x):
        t, pad = self._tokens(x)
        z = self.encoder(t, src_key_padding_mask=pad)[:, 0]
        return self.head(self.norm(z)).squeeze(-1)

    @torch.no_grad()
    def attention(self, x):
        """Eval-mode pass that also returns each layer's attention weights,
        averaged over heads: list of (B, 1 + n_tokens, 1 + n_tokens).
        Row = the token that is looking, column = the token it looks at.
        Index 0 is CLS, so row 0 is what the prediction draws from."""
        self.eval()
        t, pad = self._tokens(x)
        weights = []
        for layer in self.encoder.layers:
            a, w = layer.self_attn(t, t, t, key_padding_mask=pad,
                                   need_weights=True, average_attn_weights=True)
            t = layer.norm1(t + layer.dropout1(a))
            ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(t))))
            t = layer.norm2(t + layer.dropout2(ff))
            weights.append(w)
        logits = self.head(self.norm(t[:, 0])).squeeze(-1)
        return logits, weights


def build_model(cfg, input_dim):
    """input_dim = channels (tokens) for CNN/TRANSFORMER, flattened length for the MLP."""
    if MODEL == "CNN":
        model = CellCNN1D(input_dim, depth=cfg["depth"], channel_base=cfg["channel_base"],
                          kernel_size=cfg["kernel_size"], final_pool=cfg["final_pool"],
                          dropout=cfg["dropout"])
    elif MODEL == "MLP":
        model = MLP(input_dim, hidden=cfg["hidden_dim"], dropout=cfg["dropout"])
    elif MODEL == "TRANSFORMER":
        model = SetTransformer(input_dim, cfg["n_bins"], d_model=cfg["d_model"],
                               heads=cfg["heads"], layers=cfg["layers"],
                               dropout=cfg["dropout"])
    else:
        raise ValueError(f"MODEL must be CNN, MLP or TRANSFORMER, got {MODEL!r}")
    return model.to(DEVICE)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ═════════════════════════════════════════════════════════════
# 5. TRAIN + EVAL
# ═════════════════════════════════════════════════════════════

def _to_device(X, y=None):
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    if y is None:
        return Xt
    return Xt, torch.as_tensor(y, dtype=torch.float32, device=DEVICE)


def train_model(cfg, input_dim, X_tr, y_tr, X_val, y_val, seed=SEED, record_history=False):
    """One model, early-stopped on validation loss."""
    torch.manual_seed(seed)
    model = build_model(cfg, input_dim)
    if MODEL == "TRANSFORMER":   # decoupled weight decay; plain Adam's L2 is too weak here
        optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    else:
        optimiser = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)

    n_pos, n_neg = float(np.sum(y_tr == 1)), float(np.sum(y_tr == 0))
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    X_tr_t, y_tr_t = _to_device(X_tr, y_tr)
    X_val_t, y_val_t = _to_device(X_val, y_val)
    n = X_tr_t.shape[0]

    best_val_loss, best_weights, stale = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": []}

    for _ in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(n, device=DEVICE)
        for start in range(0, n, BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            optimiser.zero_grad()
            loss = loss_fn(model(X_tr_t[batch]), y_tr_t[batch])
            loss.backward()
            optimiser.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val_t), y_val_t).item()
            if record_history:
                history["train_loss"].append(loss_fn(model(X_tr_t), y_tr_t).item())
                history["val_loss"].append(val_loss)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss, stale = val_loss, 0
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model, history


@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    return torch.sigmoid(model(_to_device(X))).cpu().numpy()


def pick_threshold(probs, y):
    """Youden J (= maximise balanced accuracy). Never call this on test data."""
    try:
        fpr, tpr, thr = roc_curve(y, probs)
    except ValueError:
        return 0.5
    best = float(thr[int(np.argmax(tpr - fpr))])
    return best if np.isfinite(best) else 0.5


def score(probs, y, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(y, probs)
    except ValueError:
        auc = float("nan")
    return {
        "auc": auc,
        "bal_acc": balanced_accuracy_score(y, preds),
        "mcc": matthews_corrcoef(y, preds),
        "f1": f1_score(y, preds, zero_division=0),
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "threshold": threshold,
        "pred_pos_rate": float(preds.mean()),   # ~1.0 or ~0.0 => collapsed model
    }


# ─── resource measurement ───────────────────────────────────

class ResourceMonitor:
    """Measures wall time and the PEAK EXTRA memory used inside a `with` block.

    cpu_peak_mb: highest process RSS during the block minus RSS at its start,
                 sampled every 10 ms (the data already loaded is not counted).
    gpu_peak_mb: torch.cuda.max_memory_allocated during the block (0 on CPU)."""

    def __init__(self, interval=0.01):
        self.interval = interval

    def _rss(self):
        if psutil is not None:
            return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20
        import resource                                   # Linux: ru_maxrss in KB
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    def _poll(self):
        while not self._stop.is_set():
            self._peak = max(self._peak, self._rss())
            time.sleep(self.interval)

    def __enter__(self):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._start_rss = self._peak = self._rss()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self._t0
        self._stop.set()
        self._thread.join()
        self._peak = max(self._peak, self._rss())
        self.cpu_peak_mb = self._peak - self._start_rss
        self.gpu_peak_mb = (torch.cuda.max_memory_allocated() / 2 ** 20
                            if DEVICE.type == "cuda" else 0.0)
        return False


def inference_ms_per_smear(model, X, repeats=5):
    """Mean wall time to score one smear (batch = the whole test set)."""
    predict_proba(model, X)                               # warm-up
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        predict_proba(model, X)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / (repeats * len(X))


def profile_sklearn(clf, X_tr, y_tr, X_te, repeats=5):
    """Same resource record for a scikit-learn / XGBoost baseline, so all
    models end up in one table. Use it in your aggregated-feature script:

        stats = profile_sklearn(RandomForestClassifier(...), X_tr, y_tr, X_te)

    'params' is the number of tree nodes for tree ensembles (the closest
    analogue of a parameter count) and the number of coefficients for
    linear models."""
    with ResourceMonitor() as mon:
        clf.fit(X_tr, y_tr)
    clf.predict_proba(X_te)                               # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        clf.predict_proba(X_te)
    infer = 1000 * (time.perf_counter() - t0) / (repeats * len(X_te))

    if hasattr(clf, "estimators_"):                       # RandomForest / ExtraTrees
        params = int(sum(e.tree_.node_count for e in np.ravel(clf.estimators_)))
    elif hasattr(clf, "get_booster"):                     # XGBoost
        params = int(clf.get_booster().trees_to_dataframe().shape[0])
    elif hasattr(clf, "coef_"):                           # logistic regression
        params = int(clf.coef_.size + np.size(clf.intercept_))
    elif hasattr(clf, "coefs_"):                          # sklearn MLPClassifier
        params = int(sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_))
    else:
        params = -1
    return {"train_s": mon.seconds, "infer_ms_per_smear": infer,
            "cpu_peak_mb": mon.cpu_peak_mb, "gpu_peak_mb": 0.0, "params": params}


def write_environment(out_dir):
    """Hardware/software record for the reproducibility checklist."""
    lines = [f"python      {platform.python_version()}",
             f"torch       {torch.__version__}",
             f"numpy       {np.__version__}",
             f"platform    {platform.platform()}",
             f"cpu         {platform.processor() or 'unknown'}  ({os.cpu_count()} logical cores)",
             f"torch threads {torch.get_num_threads()}",
             f"device      {DEVICE}"]
    if DEVICE.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        lines.append(f"gpu         {p.name}  ({p.total_memory / 2 ** 30:.1f} GB)")
    if psutil is not None:
        lines.append(f"ram         {psutil.virtual_memory().total / 2 ** 30:.1f} GB")
    with open(os.path.join(out_dir, "environment.txt"), "w") as h:
        h.write("\n".join(lines) + "\n")


def carve_validation(n, y):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return next(splitter.split(np.zeros(n), y))


def run_fold(cfg, cells, y, train_idx, test_idx, seed=SEED, record_history=False):
    """Representation, scaler, training and threshold, all fitted inside the fold."""
    t0 = time.perf_counter()
    X_tr, X_te = build_tensors(cfg, cells, train_idx, test_idx)
    build_s = time.perf_counter() - t0
    if MODEL == "MLP":
        X_tr = X_tr.reshape(X_tr.shape[0], -1)
        X_te = X_te.reshape(X_te.shape[0], -1)

    mean, std = fit_scaler(X_tr)
    X_tr, X_te = apply_scaler(X_tr, mean, std), apply_scaler(X_te, mean, std)

    y_tr = y[train_idx]
    fit_i, val_i = carve_validation(len(y_tr), y_tr)
    with ResourceMonitor() as mon:
        model, history = train_model(cfg, X_tr.shape[1], X_tr[fit_i], y_tr[fit_i],
                                     X_tr[val_i], y_tr[val_i],
                                     seed=seed, record_history=record_history)

    threshold = pick_threshold(predict_proba(model, X_tr[val_i]), y_tr[val_i])
    resources = {"build_s": build_s, "train_s": mon.seconds,
                 "cpu_peak_mb": mon.cpu_peak_mb, "gpu_peak_mb": mon.gpu_peak_mb}
    return {"model": model, "history": history, "X_te": X_te, "resources": resources,
            "probs": predict_proba(model, X_te), "threshold": threshold}


# ═════════════════════════════════════════════════════════════
# 6. OCCLUSION  (TRANSFORMER only)
# ═════════════════════════════════════════════════════════════

def occlusion(model, X_te, y_te, names):
    """Mask each token in turn on the test smears; record the AUC drop.
    drop > 0: the model needs that token.
    drop ~ 0: unused, OR redundant with another token (cannot tell apart)."""
    base = roc_auc_score(y_te, predict_proba(model, X_te))
    rows = []
    for k, name in enumerate(names):
        m = torch.zeros(len(names), dtype=torch.bool)
        m[k] = True
        model.mask = m
        auc = roc_auc_score(y_te, predict_proba(model, X_te))
        rows.append({"token": name, "auc_full": base, "auc_masked": auc,
                     "drop": base - auc})
    model.mask = None
    return rows


def attention_map(model, X_te, y_te):
    """Last-layer attention, averaged over heads and over test smears:
    one (1 + n_tokens) x (1 + n_tokens) matrix for all smears, one per class.
    Also checks that the manual pass reproduces the model's normal output."""
    X = _to_device(X_te)
    logits, weights = model.attention(X)
    ref = predict_proba(model, X_te)
    if not np.allclose(torch.sigmoid(logits).cpu().numpy(), ref, atol=1e-4):
        print("  WARNING: attention pass does not match the model output")
    W = weights[-1].cpu().numpy()                     # (B, 1+n, 1+n)
    return {"all": W.mean(0),
            "healthy": W[y_te == 0].mean(0),
            "anemic": W[y_te == 1].mean(0)}


def append_rows_csv(path, rows):
    if not rows:
        return
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def summarise_occlusion(out_dir=None):
    """Mean ± std AUC drop per token over every outer fold of every seed."""
    out_dir = OUT_DIR if out_dir is None else out_dir
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "occlusion_seed*.csv"))):
        with open(path) as handle:
            rows += list(csv.DictReader(handle))
    if not rows:
        return

    names = token_names()
    summary = []
    for name in names:
        d = np.array([float(r["drop"]) for r in rows if r["token"] == name])
        summary.append({"token": name, "mean_drop": d.mean(), "std_drop": d.std(),
                        "frac_positive": float((d > 0).mean()), "n_folds": len(d)})
    summary.sort(key=lambda r: r["mean_drop"], reverse=True)

    print("\n=== OCCLUSION SUMMARY (AUC drop when token is masked) ===")
    for r in summary:
        print(f"  {r['token']:<28} {r['mean_drop']:+.3f} ± {r['std_drop']:.3f}  "
              f"(positive in {r['frac_positive']:.0%} of {r['n_folds']} folds)")

    path = os.path.join(out_dir, "occlusion_summary.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    order = summary[::-1]
    plt.figure(figsize=(6, 0.4 * len(order) + 1.5))
    plt.barh([r["token"] for r in order], [r["mean_drop"] for r in order],
             xerr=[r["std_drop"] for r in order], capsize=3)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("AUC drop when token is masked")
    plt.title("Occlusion (mean ± std over folds and seeds)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "occlusion_summary.png"), dpi=120)
    plt.close()
    print(f"saved -> {path}")


def summarise_attention(out_dir=None):
    """Average the per-fold attention maps over every fold of every seed.
    Writes the full token x token matrix (all smears, healthy, anemic) and
    the CLS row, i.e. how much the prediction looks at each token."""
    out_dir = OUT_DIR if out_dir is None else out_dir
    files = sorted(glob.glob(os.path.join(out_dir, "attention_seed*.npz")))
    if not files:
        return
    maps = {k: np.concatenate([np.load(f)[k] for f in files]) for k in ("all", "healthy", "anemic")}
    labels = ["CLS"] + token_names()

    for k, M in maps.items():
        mean = M.mean(0)
        with open(os.path.join(out_dir, f"attention_matrix_{k}.csv"), "w", newline="") as h:
            w = csv.writer(h)
            w.writerow(["looking \\ looked_at", *labels])
            for name, row in zip(labels, mean):
                w.writerow([name, *[f"{v:.4f}" for v in row]])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, k in zip(axes, ("all", "healthy", "anemic")):
        mean = maps[k].mean(0)
        im = ax.imshow(mean, cmap="viridis", vmin=0)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("looked at"); ax.set_ylabel("looking")
        ax.set_title(f"attention, {k} smears")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "attention_matrix.png"), dpi=120)
    plt.close(fig)

    cls = maps["all"][:, 0, 1:]                      # folds x tokens
    order = np.argsort(cls.mean(0))
    print("\n=== ATTENTION SUMMARY (CLS -> token, last layer; hypothesis, not proof) ===")
    for i in order[::-1]:
        print(f"  {labels[i + 1]:<28} {cls[:, i].mean():.3f} ± {cls[:, i].std():.3f}")
    plt.figure(figsize=(6, 0.4 * len(order) + 1.5))
    plt.barh([labels[i + 1] for i in order], cls.mean(0)[order], xerr=cls.std(0)[order], capsize=3)
    plt.xlabel("attention from CLS (last layer)")
    plt.title("What the prediction attends to (mean ± std over folds)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "attention_cls.png"), dpi=120)
    plt.close()
    print(f"saved -> {os.path.join(out_dir, 'attention_matrix.png')}")


# ═════════════════════════════════════════════════════════════
# 7. SAVING & PLOTS
# ═════════════════════════════════════════════════════════════

def append_result_csv(path, result):
    row = {"fold": result["fold"], "params": result["params"]}
    row.update({k: v for k, v in result.items() if k not in ("fold", "params", "cfg")})
    row.update(result["cfg"])
    append_rows_csv(path, [row])


def plot_learning_curve(history, name, out_dir):
    if not history["val_loss"]:
        return
    epochs = range(1, len(history["val_loss"]) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["train_loss"], label="train loss")
    plt.plot(epochs, history["val_loss"], label="val loss")
    plt.xlabel("epoch"); plt.ylabel("BCE loss")
    plt.title(f"Learning curve — {name}")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"learning_curve_{name}.png"), dpi=120)
    plt.close()


def plot_summary(results, out_dir, split_seed):
    """AUC and balanced accuracy per fold, with the chance line at 0.5."""
    folds = [r["fold"] for r in results]
    aucs = [r["auc"] for r in results]
    bals = [r["bal_acc"] for r in results]
    x = np.arange(len(folds))
    plt.figure(figsize=(7, 4))
    plt.bar(x - 0.2, aucs, 0.4, label="AUC")
    plt.bar(x + 0.2, bals, 0.4, label="balanced accuracy")
    plt.axhline(0.5, linestyle="--", linewidth=1, color="red", label="chance")
    plt.axhline(np.nanmean(aucs), linestyle=":", linewidth=1, color="gray", label="mean AUC")
    plt.xticks(x, [f"fold {f}" for f in folds])
    plt.ylim(0, 1); plt.ylabel("score")
    plt.title(f"Nested CV — per-fold scores (split seed {split_seed})")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"summary_scores_seed{split_seed}.png"), dpi=120)
    plt.close()


# ═════════════════════════════════════════════════════════════
# 8. NESTED CROSS-VALIDATION
# ═════════════════════════════════════════════════════════════

def sample_configs(n=None, grid=None, seed=SEED):
    """Random search over valid, unique configs."""
    n = N_SEARCH if n is None else n
    grid = GRIDS[MODEL] if grid is None else grid
    rng = np.random.default_rng(seed)
    keys = list(grid)
    seen, out, tries = set(), [], 0
    while len(out) < n and tries < n * 500:
        tries += 1
        cfg = {k: grid[k][int(rng.integers(len(grid[k])))] for k in keys}
        key = tuple(cfg[k] for k in keys)
        if not config_is_valid(cfg) or key in seen:
            continue
        seen.add(key)
        out.append(cfg)
    if not out:
        raise ValueError("no valid configs — check the grid")
    return out


def pick_threshold_cv(cfg, cells, y, train_idx, seed=SEED):
    """Threshold from out-of-fold predictions on the outer-train data."""
    oof = np.zeros(len(train_idx))
    splitter = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for tr, te in splitter.split(np.zeros(len(train_idx)), y[train_idx]):
        oof[te] = run_fold(cfg, cells, y, train_idx[tr], train_idx[te], seed=seed)["probs"]
    return pick_threshold(oof, y[train_idx])


def inner_cv_score(cfg, cells, y, idx):
    """Mean SELECT_METRIC over INNER_FOLDS, on the outer-train data only."""
    splitter = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    scores = []
    for tr_rel, te_rel in splitter.split(np.zeros(len(idx)), y[idx]):
        out = run_fold(cfg, cells, y, idx[tr_rel], idx[te_rel])
        scores.append(score(out["probs"], y[idx[te_rel]], out["threshold"])[SELECT_METRIC])
    return float(np.nanmean(scores))


def nested_cv(cells, y, ids, split_seed, out_dir=None):
    out_dir = OUT_DIR if out_dir is None else out_dir
    configs = sample_configs()
    n_train = OUTER_FOLDS * (len(configs) * INNER_FOLDS + 1 + 5)
    print(f"\n=== nested CV, split seed {split_seed} ===")
    print(f"{OUTER_FOLDS} outer x {INNER_FOLDS} inner, {len(configs)} configs "
          f"(= {n_train} trainings), selecting on {SELECT_METRIC}")

    results_csv = os.path.join(out_dir, f"results_seed{split_seed}.csv")
    occ_csv = os.path.join(out_dir, f"occlusion_seed{split_seed}.csv")
    att_npz = os.path.join(out_dir, f"attention_seed{split_seed}.npz")
    for path in (results_csv, occ_csv, att_npz):
        if os.path.exists(path):
            os.remove(path)
    att = {"all": [], "healthy": [], "anemic": []}

    oof = np.full(len(y), np.nan)
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=split_seed)
    results = []
    for fold, (train_idx, test_idx) in enumerate(outer.split(np.zeros(len(y)), y), start=1):
        best_cfg, best_inner = None, -np.inf
        for cfg in configs:
            s = inner_cv_score(cfg, cells, y, train_idx)
            if s > best_inner:
                best_inner, best_cfg = s, cfg

        out = run_fold(best_cfg, cells, y, train_idx, test_idx,
                       seed=SEED + fold, record_history=True)
        thr = pick_threshold_cv(best_cfg, cells, y, train_idx, seed=SEED + fold)
        metrics = score(out["probs"], y[test_idx], thr)
        oof[test_idx] = out["probs"]

        res = dict(out["resources"])
        res["infer_ms_per_smear"] = inference_ms_per_smear(out["model"], out["X_te"])
        result = {"fold": fold, **metrics, **res, "cfg": best_cfg,
                  "params": count_params(out["model"])}
        results.append(result)
        append_result_csv(results_csv, result)
        plot_learning_curve(out["history"], f"seed{split_seed}_fold{fold}", out_dir)
        print(f"outer {fold}/{OUTER_FOLDS}  AUC={metrics['auc']:.3f}  "
              f"bal={metrics['bal_acc']:.3f}  mcc={metrics['mcc']:.3f}  "
              f"sens={metrics['sensitivity']:.3f}  spec={metrics['specificity']:.3f}  "
              f"thr={metrics['threshold']:.2f}  pos_rate={metrics['pred_pos_rate']:.2f}")
        print(f"          picked {best_cfg}")

        if MODEL == "TRANSFORMER":
            occ = occlusion(out["model"], out["X_te"], y[test_idx], token_names())
            for row in occ:
                row.update({"seed": split_seed, "fold": fold})
            append_rows_csv(occ_csv, occ)
            top = max(occ, key=lambda r: r["drop"])
            print(f"          occlusion: largest drop {top['token']} ({top['drop']:+.3f})")
            for k, M in attention_map(out["model"], out["X_te"], y[test_idx]).items():
                att[k].append(M)

    if MODEL == "TRANSFORMER":
        np.savez(att_npz, **{k: np.stack(v) for k, v in att.items()})

    plot_summary(results, out_dir, split_seed)
    np.savetxt(os.path.join(out_dir, f"oof_probs_seed{split_seed}.csv"),
               np.column_stack([ids, y, oof]), fmt="%s", delimiter=",",
               header="id,y,prob", comments="")

    print(f"\nNESTED CV RESULT (split seed {split_seed})")
    for key in ("auc", "bal_acc", "mcc", "f1", "sensitivity", "specificity"):
        vals = np.array([r[key] for r in results], dtype=float)
        print(f"  {key:<12} = {np.nanmean(vals):.3f} ± {np.nanstd(vals):.3f}")

    pos_rates = np.array([r["pred_pos_rate"] for r in results])
    if np.any(pos_rates > 0.9) or np.any(pos_rates < 0.1):
        print("  WARNING: at least one fold predicted almost entirely one class.")
        print("  Check the learning curves — that fold's model did not learn.")
    return results


def summarise_sweep(all_results, out_dir=None):
    """Mean ± std over every outer fold of every split seed."""
    out_dir = OUT_DIR if out_dir is None else out_dir
    rows = []
    print("\n=== SWEEP SUMMARY (all seeds) ===")
    for key in ("auc", "bal_acc", "mcc", "f1", "sensitivity", "specificity"):
        vals = np.array([r[key] for rs in all_results.values() for r in rs], dtype=float)
        seed_means = [np.nanmean([r[key] for r in rs]) for rs in all_results.values()]
        rows.append({"metric": key, "mean": np.nanmean(vals), "std_folds": np.nanstd(vals),
                     "std_seed_means": np.nanstd(seed_means)})
        print(f"  {key:<12} = {np.nanmean(vals):.3f} ± {np.nanstd(vals):.3f} (folds)  "
              f"± {np.nanstd(seed_means):.3f} (between seeds)")

    # resources of the final model of every outer fold
    print("  --- resources (final model per outer fold) ---")
    for key in ("params", "build_s", "train_s", "infer_ms_per_smear", "cpu_peak_mb", "gpu_peak_mb"):
        vals = np.array([r[key] for rs in all_results.values() for r in rs], dtype=float)
        seed_means = [np.nanmean([r[key] for r in rs]) for rs in all_results.values()]
        rows.append({"metric": key, "mean": np.nanmean(vals), "std_folds": np.nanstd(vals),
                     "std_seed_means": np.nanstd(seed_means)})
        print(f"  {key:<20} = {np.nanmean(vals):10.3f} ± {np.nanstd(vals):.3f}")
    path = os.path.join(out_dir, "sweep_summary.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved -> {path}")


# ═════════════════════════════════════════════════════════════
# 9. BASELINES
#    logreg good, network bad -> training/architecture problem
#    both at chance           -> the representation lost the signal
# ═════════════════════════════════════════════════════════════

def baselines(cells, y):
    """Logistic regression on the SAME tensor the network sees."""
    n_bins = GRIDS[MODEL]["n_bins"][0]
    print(f"\nbaselines ({TENSOR} tensor, n_bins={n_bins}, {OUTER_FOLDS} folds)")
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    const_bal, lr_auc, lr_bal = [], [], []
    for train_idx, test_idx in outer.split(np.zeros(len(y)), y):
        X_tr, X_te = build_tensors({"n_bins": n_bins}, cells, train_idx, test_idx)
        X_tr = X_tr.reshape(len(train_idx), -1)
        X_te = X_te.reshape(len(test_idx), -1)
        mu, sd = X_tr.mean(0), X_tr.std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        X_tr, X_te = (X_tr - mu) / sd, (X_te - mu) / sd

        const_bal.append(balanced_accuracy_score(y[test_idx], np.ones(len(test_idx), dtype=int)))
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(X_tr, y[train_idx])
        p = clf.predict_proba(X_te)[:, 1]
        lr_auc.append(roc_auc_score(y[test_idx], p))
        lr_bal.append(balanced_accuracy_score(y[test_idx], (p >= 0.5).astype(int)))

    print(f"  always-positive : bal_acc {np.mean(const_bal):.3f}  (this is the floor)")
    print(f"  logistic regr.  : AUC {np.mean(lr_auc):.3f} ± {np.std(lr_auc):.3f}  "
          f"bal_acc {np.mean(lr_bal):.3f}")
    print(f"  -> the {MODEL} has to beat the logistic regression to be worth reporting.")


def timing_check(cells, y, n_configs=3):
    """Train a few configs once on an 80/20 split to estimate sweep runtime."""
    print(f"\ntiming check ({MODEL} on {TENSOR}, single 80/20 split)")
    train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=0.2,
                                           stratify=y, random_state=SEED)
    for k, cfg in enumerate(sample_configs(n=n_configs), 1):
        t0 = time.time()
        out = run_fold(cfg, cells, y, train_idx, test_idx, record_history=True)
        dt = time.time() - t0
        plot_learning_curve(out["history"], f"timing_{k}", OUT_DIR)
        m = score(out["probs"], y[test_idx], out["threshold"])
        r = out["resources"]
        print(f"  {dt:6.1f}s  AUC={m['auc']:.3f} bal={m['bal_acc']:.3f} "
              f"params={count_params(out['model'])}  {cfg}")
        print(f"          build {r['build_s']:.1f}s  train {r['train_s']:.1f}s  "
              f"infer {inference_ms_per_smear(out['model'], out['X_te']):.3f} ms/smear  "
              f"cpu +{r['cpu_peak_mb']:.0f} MB  gpu {r['gpu_peak_mb']:.0f} MB")
        if MODEL == "TRANSFORMER":
            occ = occlusion(out["model"], out["X_te"], y[test_idx], token_names())
            print("          occlusion (single split, indicative only): "
                  + ", ".join(f"{r['token']} {r['drop']:+.3f}" for r in occ))
            cls = attention_map(out["model"], out["X_te"], y[test_idx])["all"][0, 1:]
            print("          attention from CLS (single split, indicative only): "
                  + ", ".join(f"{n} {a:.2f}" for n, a in zip(token_names(), cls)))

    configs = sample_configs()
    per_seed = OUTER_FOLDS * (len(configs) * INNER_FOLDS + 1 + 5)
    print(f"  a sweep = {per_seed} trainings per split seed x {len(SWEEP_SEEDS)} seeds")


def ecf_scale_check(cells, m=64):
    """Spread of each ECF channel for a few scale ranges (all data, exploration only)."""
    print("\nECF scale check (std per channel; near 0 = channel carries nothing)")
    basis = fit_ecf_basis(cells, np.arange(len(cells)), m=m)
    for lo, hi, n in [(0.25, 8, 5), (0.25, 4, 5), (0.5, 4, 4)]:
        X = ecf_tensor(cells, np.arange(len(cells)), basis, scales=np.geomspace(lo, hi, n))
        print(f"  {lo}-{hi}, {n} scales: {np.round(X.std(axis=(0, 2)), 4)}")


# ═════════════════════════════════════════════════════════════
# 10. RUN IT
# ═════════════════════════════════════════════════════════════

def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    global TENSOR, FEATURES, OUT_DIR, ID_COL
    set_seed(SEED)

    TENSOR = resolve_tensor()
    FEATURES = list(fp.FEATURE_SETS[FEATURE_SET])
    if TENSOR == "regions" and REGION_FEATURE not in FEATURES:
        raise ValueError(f"REGION_FEATURE={REGION_FEATURE!r} not in FEATURE_SET "
                         f"{FEATURE_SET!r}: {FEATURES}")
    OUT_DIR = output_dir(TENSOR)
    os.makedirs(OUT_DIR, exist_ok=True)
    write_environment(OUT_DIR)

    label = f"TEST={TEST}" if MODEL == "TRANSFORMER" else ""
    print(f"MODE={MODE}  MODEL={MODEL}  {label}  TENSOR={TENSOR}  device={DEVICE}  -> {OUT_DIR}")
    if TENSOR == "regions":
        print(f"regions of {REGION_FEATURE}: {token_names()}")

    df = fp.load_data(CSV_HEALTHY, CSV_ANEMIC)
    ID_COL = resolve_id_col(df)
    print(f"smear ID column: {ID_COL!r}")
    if DROP_DUPLICATES:
        df = drop_duplicate_smears(df)
    cells, y, ids = prepare_smears(df, FEATURES)
    describe_cell_counts(cells)
    suggest_bins_fd(cells)

    if MODE == "baseline":
        baselines(cells, y)
        timing_check(cells, y)
        if TENSOR == "ecf":
            ecf_scale_check(cells)
    elif MODE == "sweep":
        baselines(cells, y)
        all_results = {s: nested_cv(cells, y, ids, s) for s in SWEEP_SEEDS}
        summarise_sweep(all_results)
        if MODEL == "TRANSFORMER":
            summarise_occlusion()
            summarise_attention()
    else:
        raise ValueError(f"MODE must be 'baseline' or 'sweep', got {MODE!r}")


if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 4)
    main()
