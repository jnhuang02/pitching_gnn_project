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
#   train: 2025 season        graph: 2024
#   val:   2026 through Jun 30 graph: 2025
#   test:  2026 from Jul 1     graph: 2025
# (The original 2022 -> 2023 evaluation is archived in artifacts/eval_2023/.)
SPLITS = {
    "train": {"start": "2025-01-01", "end": "2025-12-31", "graph_year": 2024},
    "val":   {"start": "2026-01-01", "end": "2026-06-30", "graph_year": 2025},
    "test":  {"start": "2026-07-01", "end": "2026-12-31", "graph_year": 2025},
}
SERVING_GRAPH_YEAR = 2026  # latest full season -> graph used by the deployed model

# Pitch classification (Part 2) trains on every season before the val/test year.
CLASSIFY_TRAIN_YEARS = [2021, 2022, 2023, 2024, 2025]
