"""Pre-pitch featurization shared by training and serving.

Functions take ``cols``: any mapping from column name to a 1-D array-like
(a pandas DataFrame during training, a dict of length-1 arrays in the Lambda
handler). Only numpy is required, so this module ships inside the Lambda image.
Column names match the output of ``etl_spark.py``.
"""
import numpy as np

from .config import CLASS_TO_IDX, LEAGUE_PRIOR, NUM_CLASSES, OUTCOME_CLASSES, PITCH_CLASSES, SEQ_LEN

COUNTS = [(b, s) for b in range(4) for s in range(3)]
COUNT_TO_IDX = {c: i for i, c in enumerate(COUNTS)}

CONTEXT_NAMES = (
    ["balls", "strikes", "outs", "inning", "on_1b", "on_2b", "on_3b", "score_diff",
     "is_top", "same_hand", "stand_L", "p_throws_L", "pitch_number", "pitcher_pitch_count"]
    + [f"count_{b}{s}" for b, s in COUNTS]
    + [f"std_mix_{c}" for c in PITCH_CLASSES] + [f"std2k_mix_{c}" for c in PITCH_CLASSES]
    + ["std_log_n", "std2k_log_n"]
)
STD_ALPHA = 10.0  # pseudo-pitches pulling season-to-date mixes toward the league prior
CONTEXT_DIM = len(CONTEXT_NAMES)

# Sequence-token vocab: 0..C-1 pitch classes, C = thrown but unlabeled
# (e.g. pitchout), C+1 = padding (no previous pitch).
SEQ_UNKNOWN = NUM_CLASSES
SEQ_PAD = NUM_CLASSES + 1
SEQ_VOCAB = NUM_CLASSES + 2
OUTCOME_TO_IDX = {o: i for i, o in enumerate(OUTCOME_CLASSES)}
OUTCOME_PAD = len(OUTCOME_CLASSES)
OUTCOME_VOCAB = len(OUTCOME_CLASSES) + 1
SEQ_NUM_DIM = 4  # speed, plate_x, plate_z, same_ab


def _arr(cols, name, dtype=np.float64):
    return np.asarray(cols[name], dtype=dtype)


def _is_missing(a):
    a = np.asarray(a, dtype=object)
    return np.array([x is None or (isinstance(x, float) and np.isnan(x)) for x in a], dtype=bool)


def context_features(cols) -> np.ndarray:
    balls = np.clip(_arr(cols, "balls"), 0, 3)
    strikes = np.clip(_arr(cols, "strikes"), 0, 2)
    stand = np.asarray(cols["stand"]).astype(str)
    throws = np.asarray(cols["p_throws"]).astype(str)
    feats = [
        balls / 3, strikes / 2, np.clip(_arr(cols, "outs_when_up"), 0, 2) / 2,
        np.minimum(_arr(cols, "inning"), 10) / 9,
        _arr(cols, "on_1b"), _arr(cols, "on_2b"), _arr(cols, "on_3b"),
        np.clip(_arr(cols, "score_diff"), -5, 5) / 5,
        _arr(cols, "is_top"),
        (stand == throws).astype(float), (stand == "L").astype(float), (throws == "L").astype(float),
        np.minimum(_arr(cols, "pitch_number"), 10) / 10,
        np.log1p(_arr(cols, "pitcher_game_pitch_idx")) / 5,
    ]
    count_idx = (balls * 3 + strikes).astype(int)
    onehot = np.eye(len(COUNTS))[count_idx]
    # Pitcher's season-to-date mix from earlier games (overall and with 2 strikes).
    prior = np.asarray(LEAGUE_PRIOR)
    blocks, sizes = [], []
    for pre in ("std", "std2k"):
        counts = np.stack([np.nan_to_num(_arr(cols, f"{pre}_{c}")) for c in PITCH_CLASSES], 1)
        n = counts.sum(1, keepdims=True)
        blocks.append((counts + STD_ALPHA * prior) / (n + STD_ALPHA))
        sizes.append(np.log1p(n) / 8)
    return np.concatenate([np.stack(feats, 1), onehot, *blocks, *sizes], 1).astype(np.float32)


def sequence_features(cols):
    """Previous SEQ_LEN pitches by this pitcher in this game (k=1 most recent).

    Returns (labels [N,K] int64, outcomes [N,K] int64, numeric [N,K,4] f32, pad_mask [N,K] bool).
    """
    n = len(np.asarray(cols["balls"]))
    labels = np.full((n, SEQ_LEN), SEQ_PAD, np.int64)
    outcomes = np.full((n, SEQ_LEN), OUTCOME_PAD, np.int64)
    numeric = np.zeros((n, SEQ_LEN, SEQ_NUM_DIM), np.float32)
    pad = np.ones((n, SEQ_LEN), bool)
    for k in range(1, SEQ_LEN + 1):
        out_raw = np.asarray(cols[f"prev{k}_outcome"], dtype=object)
        exists = ~_is_missing(out_raw)
        lab_raw = np.asarray(cols[f"prev{k}_label"], dtype=object)
        lab = np.array([CLASS_TO_IDX.get(x, SEQ_UNKNOWN) if isinstance(x, str) else SEQ_UNKNOWN
                        for x in lab_raw], np.int64)
        out = np.array([OUTCOME_TO_IDX.get(x, OUTCOME_TO_IDX["other"]) if isinstance(x, str) else OUTCOME_PAD
                        for x in out_raw], np.int64)
        j = k - 1
        labels[exists, j] = lab[exists]
        outcomes[exists, j] = out[exists]
        pad[exists, j] = False
        num = np.stack([
            (np.nan_to_num(_arr(cols, f"prev{k}_speed"), nan=88.0) - 88.0) / 6.0,
            np.nan_to_num(_arr(cols, f"prev{k}_plate_x")),
            np.nan_to_num(_arr(cols, f"prev{k}_plate_z"), nan=2.5) - 2.5,
            np.nan_to_num(_arr(cols, f"prev{k}_same_ab")),
        ], 1)
        numeric[exists, j] = num[exists]
    return labels, outcomes, numeric, pad
