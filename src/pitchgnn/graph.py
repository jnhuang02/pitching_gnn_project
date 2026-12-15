"""Pitcher-batter matchup graph, built from the TRAIN window only.

Nodes
  pitcher: pitch-class mix overall / when ahead / when behind / with 2 strikes /
           vs same-hand / vs opposite-hand batters, handedness, volume.
  batter:  pitch-class mix faced overall / with 2 strikes, handedness, volume.
Edges (pitcher -> batter, plus reverse)
  every pair that met in the train window; attr = volume + matchup pitch mix.

Mixes are smoothed toward the league prior (ALPHA pseudo-pitches) so
low-volume players don't get degenerate one-hot mixes. Index 0 of each node
type is UNK: any player without train-window history maps there at
inference, with the league-prior features and has_history = 0.
"""
import numpy as np
import pandas as pd

from .config import CLASS_TO_IDX, NUM_CLASSES

ALPHA = 20.0
EDGE_ALPHA = 5.0


def _mix(labels_idx, group_keys, keys_index, prior, alpha):
    """Smoothed class distribution per key. Returns [len(keys_index), C]."""
    counts = (pd.crosstab(group_keys, labels_idx)
              .reindex(index=keys_index, columns=range(NUM_CLASSES), fill_value=0)
              .to_numpy(float))
    return (counts + alpha * prior) / (counts.sum(1, keepdims=True) + alpha)


def build_graph(train: pd.DataFrame):
    y = train["label"].map(CLASS_TO_IDX).to_numpy()
    prior = np.bincount(y, minlength=NUM_CLASSES) / len(y)
    pitchers = np.sort(train["pitcher"].unique())
    batters = np.sort(train["batter"].unique())
    p_ids = pd.Index(pitchers)
    b_ids = pd.Index(batters)

    ahead = train["strikes"] > train["balls"]
    behind = train["balls"] > train["strikes"]
    two_k = train["strikes"] == 2
    same = train["stand"] == train["p_throws"]
    p = train["pitcher"]

    def pmix(mask):
        return _mix(y[mask.to_numpy()], p[mask].to_numpy(), p_ids, prior, ALPHA)

    p_feats = [
        _mix(y, p.to_numpy(), p_ids, prior, ALPHA),
        pmix(ahead), pmix(behind), pmix(two_k), pmix(same), pmix(~same),
        (train.groupby("pitcher")["p_throws"].first().reindex(p_ids) == "L").to_numpy(float)[:, None],
        np.log1p(train.groupby("pitcher").size().reindex(p_ids).to_numpy(float))[:, None] / 10,
        np.ones((len(p_ids), 1)),  # has_history
    ]
    b = train["batter"]
    stand = train.groupby("batter")["stand"].agg(lambda s: (s == "L").mean()).reindex(b_ids)
    b_feats = [
        _mix(y, b.to_numpy(), b_ids, prior, ALPHA),
        _mix(y[two_k.to_numpy()], b[two_k].to_numpy(), b_ids, prior, ALPHA),
        stand.to_numpy(float)[:, None],
        np.log1p(train.groupby("batter").size().reindex(b_ids).to_numpy(float))[:, None] / 10,
        np.ones((len(b_ids), 1)),
    ]
    x_p = np.concatenate(p_feats, 1)
    x_b = np.concatenate(b_feats, 1)

    # UNK rows at index 0: league prior, average handedness/volume 0, has_history 0.
    unk_p = np.concatenate([np.tile(prior, 6), [0.27, 0.0, 0.0]])
    unk_b = np.concatenate([np.tile(prior, 2), [0.4, 0.0, 0.0]])
    x_p = np.vstack([unk_p, x_p]).astype(np.float32)
    x_b = np.vstack([unk_b, x_b]).astype(np.float32)

    # Edges: unique matchups.
    pair = train.groupby(["pitcher", "batter"])
    pairs = pair.size()
    pair_mix_counts = (pd.crosstab([train["pitcher"], train["batter"]], y)
                       .reindex(index=pairs.index, columns=range(NUM_CLASSES), fill_value=0)
                       .to_numpy(float))
    src = p_ids.get_indexer(pairs.index.get_level_values(0)) + 1
    dst = b_ids.get_indexer(pairs.index.get_level_values(1)) + 1
    p_prior = x_p[src, :NUM_CLASSES]  # matchup mix smoothed toward the pitcher's overall mix
    mix = (pair_mix_counts + EDGE_ALPHA * p_prior) / (pair_mix_counts.sum(1, keepdims=True) + EDGE_ALPHA)
    edge_attr = np.concatenate([np.log1p(pairs.to_numpy(float))[:, None] / 5, mix], 1).astype(np.float32)

    return {
        "x_pitcher": x_p, "x_batter": x_b,
        "edge_index": np.stack([src, dst]).astype(np.int64),
        "edge_attr": edge_attr,
        "pitcher_ids": pitchers.astype(np.int64),  # node i+1 <-> pitcher_ids[i]
        "batter_ids": batters.astype(np.int64),
        "prior": prior.astype(np.float32),
    }


def lookup(ids, known_ids):
    """Map raw MLBAM ids to node indices (0 = UNK)."""
    idx = pd.Index(known_ids).get_indexer(np.asarray(ids))
    return np.where(idx >= 0, idx + 1, 0).astype(np.int64)
