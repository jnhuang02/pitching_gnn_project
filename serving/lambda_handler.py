"""AWS Lambda handler (API Gateway HTTP API, payload v2) for next-pitch prediction.

Request body:
{
  "pitcher_id": 543037,            # MLBAM id; unknown ids fall back to the UNK node
  "batter_id": 660271,
  "state": {"balls": 1, "strikes": 2, "outs": 1, "inning": 6,
            "on_1b": true, "on_2b": false, "on_3b": false,
            "score_diff": -1,                 # batting team minus fielding team
            "is_top": true, "stand": "L", "p_throws": "R",
            "pitch_number": 4,                # pitch number within the at-bat
            "pitcher_game_pitch_count": 67},  # pitches already thrown in the game
  "pitcher_season_counts":    {"FF": 812, "SL": 540, ...},  # optional: pitches by class in earlier games this season
  "pitcher_season_counts_2k": {"FF": 201, "SL": 233, ...},  # optional: same, 2-strike counts only
  "recent_pitches": [                         # pitcher's previous pitches this game, most recent first
    {"pitch_type": "SL", "speed": 85.1, "plate_x": 0.3, "plate_z": 1.9,
     "description": "swinging_strike", "same_at_bat": true}
  ]
}
Response: {"prediction": "SL", "probabilities": {"FF": 0.21, ...}, "model_graph_season": 2023}

Dependencies: numpy + onnxruntime only. The model and metadata ship inside
the image (no S3 fetch on cold start).
"""
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from pitchgnn.config import DESCRIPTION_MAP, PITCH_CLASSES, PITCH_TYPE_MAP, SEQ_LEN
from pitchgnn.features import context_features, sequence_features

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
_opts = ort.SessionOptions()
_opts.intra_op_num_threads = 1  # Lambda vCPU fraction; avoids thread oversubscription
SESSION = ort.InferenceSession(str(MODEL_DIR / "pitch_model.onnx"), _opts, providers=["CPUExecutionProvider"])
META = json.loads((MODEL_DIR / "meta.json").read_text())
PITCHER_IDX = {pid: i + 1 for i, pid in enumerate(META["pitcher_ids"])}  # 0 = UNK
BATTER_IDX = {bid: i + 1 for i, bid in enumerate(META["batter_ids"])}
CLASSES = META["pitch_classes"]


class BadRequest(ValueError):
    pass


def request_to_columns(body: dict) -> dict:
    """Map the JSON request onto the ETL column schema (length-1 columns)."""
    try:
        st = body["state"]
        cols = {
            "balls": st["balls"], "strikes": st["strikes"], "outs_when_up": st["outs"],
            "inning": st["inning"], "on_1b": int(bool(st.get("on_1b"))), "on_2b": int(bool(st.get("on_2b"))),
            "on_3b": int(bool(st.get("on_3b"))), "score_diff": st.get("score_diff", 0),
            "is_top": int(bool(st.get("is_top"))), "stand": st["stand"], "p_throws": st["p_throws"],
            "pitch_number": st["pitch_number"], "pitcher_game_pitch_idx": st.get("pitcher_game_pitch_count", 0),
        }
    except KeyError as e:
        raise BadRequest(f"missing field: {e.args[0]}") from None
    for key, pre in (("pitcher_season_counts", "std"), ("pitcher_season_counts_2k", "std2k")):
        counts = body.get(key) or {}
        for c in PITCH_CLASSES:
            cols[f"{pre}_{c}"] = float(counts.get(c, 0))
    recent = body.get("recent_pitches") or []
    for k in range(1, SEQ_LEN + 1):
        p = recent[k - 1] if k <= len(recent) else None
        cols[f"prev{k}_label"] = PITCH_TYPE_MAP.get(p.get("pitch_type")) if p else None
        cols[f"prev{k}_outcome"] = DESCRIPTION_MAP.get(p.get("description"), "other") if p else None
        cols[f"prev{k}_speed"] = p.get("speed", np.nan) if p else np.nan
        cols[f"prev{k}_plate_x"] = p.get("plate_x", np.nan) if p else np.nan
        cols[f"prev{k}_plate_z"] = p.get("plate_z", np.nan) if p else np.nan
        cols[f"prev{k}_same_ab"] = int(bool(p.get("same_at_bat"))) if p else np.nan
    return {k: np.array([v], dtype=object if isinstance(v, str) or v is None else None) for k, v in cols.items()}


def predict(body: dict) -> dict:
    cols = request_to_columns(body)
    seq_label, seq_outcome, seq_num, seq_pad = sequence_features(cols)
    feeds = {
        "pitcher": np.array([PITCHER_IDX.get(int(body["pitcher_id"]), 0)], np.int64),
        "batter": np.array([BATTER_IDX.get(int(body["batter_id"]), 0)], np.int64),
        "ctx": context_features(cols),
        "seq_label": seq_label, "seq_outcome": seq_outcome, "seq_num": seq_num, "seq_pad": seq_pad,
    }
    probs = SESSION.run(None, feeds)[0][0]
    return {
        "prediction": CLASSES[int(probs.argmax())],
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
        "known_pitcher": bool(feeds["pitcher"][0]), "known_batter": bool(feeds["batter"][0]),
        "model_graph_season": META["graph_season"],
    }


def handler(event, context):
    try:
        body = event.get("body") or "{}"
        body = json.loads(body) if isinstance(body, str) else body
        result, status = predict(body), 200
    except (BadRequest, KeyError, ValueError, TypeError) as e:
        result, status = {"error": str(e)}, 400
    return {"statusCode": status, "headers": {"Content-Type": "application/json"}, "body": json.dumps(result)}
