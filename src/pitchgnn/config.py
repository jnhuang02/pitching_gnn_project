"""Shared constants: label space, sequence length, data splits.

Everything here is used by both training and serving, so it must stay
free of heavy dependencies (no torch / pyspark imports).
"""

# --- Label space -----------------------------------------------------------
# Statcast pitch_type codes collapsed into 7 classes. SL/ST/SV are merged
# because "sweeper" (ST) only became its own code in 2023; keeping them
# separate would create artificial label shift between train (2021-22) and
# test (2023).
PITCH_CLASSES = ["FF", "SI", "FC", "SL", "CU", "CH", "FS"]
PITCH_TYPE_MAP = {
    "FF": "FF", "FA": "FF",
    "SI": "SI",
    "FC": "FC",
    "SL": "SL", "ST": "SL", "SV": "SL",
    "CU": "CU", "KC": "CU", "CS": "CU",
    "CH": "CH", "SC": "CH",
    "FS": "FS", "FO": "FS",
}  # anything else (PO pitchout, IN intentional ball, EP, KN, ...) is dropped
CLASS_TO_IDX = {c: i for i, c in enumerate(PITCH_CLASSES)}
# League class frequencies from the 2021 season (earliest data; used only as
# a smoothing prior so it never peeks at the evaluation years).
LEAGUE_PRIOR = [0.3566, 0.1524, 0.0722, 0.1940, 0.0960, 0.1127, 0.0161]
NUM_CLASSES = len(PITCH_CLASSES)

# Coarse families, used as a secondary metric.
PITCH_GROUPS = {"FF": "fastball", "SI": "fastball", "FC": "fastball",
                "SL": "breaking", "CU": "breaking",
                "CH": "offspeed", "FS": "offspeed"}
GROUP_NAMES = ["fastball", "breaking", "offspeed"]

# --- Outcome of a *previous* pitch (known before the next pitch) -----------
OUTCOME_CLASSES = ["ball", "called_strike", "swinging_strike", "foul", "in_play", "other"]
DESCRIPTION_MAP = {
    "ball": "ball", "blocked_ball": "ball", "pitchout": "ball", "hit_by_pitch": "ball",
    "called_strike": "called_strike",
    "swinging_strike": "swinging_strike", "swinging_strike_blocked": "swinging_strike",
    "missed_bunt": "swinging_strike",
    "foul": "foul", "foul_tip": "foul", "foul_bunt": "foul", "bunt_foul_tip": "foul",
    "hit_into_play": "in_play",
}

# --- Sequence context --------------------------------------------------------
# The model sees the pitcher's previous SEQ_LEN pitches in the same game.
SEQ_LEN = 8

# --- Splits (time-based, no shuffling across time) ---------------------------
# Each split is paired with a "history graph" built from the PREVIOUS season
# only. This keeps node features free of the labels being predicted (no
# target leakage in training) and makes train and test look alike: in both,
# rookies / call-ups appear as UNK nodes.
#   train: 2022 season        graph: 2021
#   val:   2023 Mar 30-Jun 30 graph: 2022
#   test:  2023 Jul 1-Oct 1   graph: 2022
SPLITS = {
    "train": {"start": "2022-01-01", "end": "2022-12-31", "graph_year": 2021},
    "val":   {"start": "2023-01-01", "end": "2023-06-30", "graph_year": 2022},
    "test":  {"start": "2023-07-01", "end": "2023-12-31", "graph_year": 2022},
}
SERVING_GRAPH_YEAR = 2023  # latest full season -> graph used by the deployed model
