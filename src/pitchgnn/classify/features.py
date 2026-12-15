"""Pitch features, label-free pitcher fingerprints, and the pitcher similarity graph."""
import numpy as np
import pandas as pd

from ..config import CLASS_TO_IDX
from .etl import SCALED

RAW = ["release_speed", "release_spin_rate", "pfx_x", "pfx_z", "release_pos_x", "release_pos_z", "release_extension"]
MIN_HIST = 10  # below this many prior pitches, pitcher-relative features are zeroed + flagged


def pitch_features(df: pd.DataFrame, stats: dict | None = None):
    """[N, 20] per-pitch features. ``stats`` (mean/std of raw columns) come from train."""
    raw = df[RAW].to_numpy(np.float64)
    if stats is None:
        stats = {"mean": raw.mean(0), "std": raw.std(0) + 1e-6}
    z = (raw - stats["mean"]) / stats["std"]
    axis = np.deg2rad(df["spin_axis"].to_numpy(np.float64))
    n = df["roll_n"].to_numpy(np.float64)
    ok = (n >= MIN_HIST)[:, None]
    scaled = []
    for c in SCALED:
        v = df[c].to_numpy(np.float64)
        lo, hi = df[f"roll_min_{c}"].to_numpy(np.float64), df[f"roll_max_{c}"].to_numpy(np.float64)
        mu, sd = df[f"roll_mean_{c}"].to_numpy(np.float64), df[f"roll_std_{c}"].to_numpy(np.float64)
        scaled.append(np.clip((v - lo) / (hi - lo + 1e-6), -1, 2))   # MLB's "scaled velocity"
        scaled.append(np.clip((v - mu) / (sd + 1e-6), -5, 5))
    scaled = np.nan_to_num(np.stack(scaled, 1)) * ok
    x = np.concatenate([z, np.sin(axis)[:, None], np.cos(axis)[:, None], scaled,
                        ok.astype(float), np.log1p(n)[:, None] / np.log(301)], 1)
    return x.astype(np.float32), stats


# --- pitcher fingerprints (no labels) ----------------------------------------
SPEED_BINS = np.array([-np.inf, 80, 84, 88, 92, 95, np.inf])
BREAK_BINS = np.array([-np.inf, -1.2, -0.6, -0.2, 0.2, 0.6, 1.2, np.inf])   # feet (mirrored for lefties)


def fingerprints(df: pd.DataFrame):
    """Arsenal shape per pitcher from unlabeled tracking data.

    A 6x7x7 histogram over (velocity, horizontal break, vertical break) plus
    quantiles of velocity / spin / break and mean release point.
    Returns (pitcher_ids [P], features [P, D]).
    """
    sb = np.digitize(df["release_speed"], SPEED_BINS[1:-1])
    xb = np.digitize(df["pfx_x"], BREAK_BINS[1:-1])
    zb = np.digitize(df["pfx_z"], BREAK_BINS[1:-1])
    nb = (len(SPEED_BINS) - 1, len(BREAK_BINS) - 1, len(BREAK_BINS) - 1)
    cell = np.ravel_multi_index((sb, xb, zb), nb)
    hist = pd.crosstab(df["pitcher"].to_numpy(), cell).reindex(columns=range(np.prod(nb)), fill_value=0)
    hist = hist.div(hist.sum(1), axis=0)
    g = df.groupby("pitcher")
    q = g[["release_speed", "release_spin_rate", "pfx_x", "pfx_z"]].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    rel = g[["release_pos_x", "release_pos_z", "release_extension"]].mean()
    feats = pd.concat([hist, q, rel], axis=1).loc[hist.index]
    return hist.index.to_numpy(np.int64), feats.to_numpy(np.float64)


def knn_edges(z: np.ndarray, k: int = 10) -> np.ndarray:
    """Symmetric kNN graph (cosine similarity) on fingerprints already standardized with train stats."""
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
    sim = z @ z.T
    np.fill_diagonal(sim, -np.inf)
    nbr = np.argpartition(-sim, k, axis=1)[:, :k]
    src = np.repeat(np.arange(len(z)), k)
    e = np.stack([src, nbr.ravel()])
    e = np.concatenate([e, e[::-1]], 1)
    return np.unique(e, axis=1).astype(np.int64)


def labels(df):
    return df["label"].map(CLASS_TO_IDX).to_numpy(np.int64)
