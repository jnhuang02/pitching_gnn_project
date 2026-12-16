"""Local latency benchmark of the Lambda handler (warm, in-process).

Replays real test-split pitches as API requests through handler() and reports
P50/P95/P99. This measures model + featurization + JSON only: it EXCLUDES
API Gateway, network, and Lambda cold starts, so it is a lower bound on
end-to-end latency, not a production SLA.

Usage: python serving/bench.py [--n 2000]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "serving")]

from lambda_handler import handler  # noqa: E402
from pitchgnn.config import PITCH_CLASSES, SEQ_LEN, SERVING_GRAPH_YEAR  # noqa: E402


def row_to_request(r) -> dict:
    def val(x):
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else x
    recent = []
    for k in range(1, SEQ_LEN + 1):
        if val(r[f"prev{k}_outcome"]) is None:
            break
        recent.append({"pitch_type": val(r[f"prev{k}_label"]), "speed": val(r[f"prev{k}_speed"]),
                       "plate_x": val(r[f"prev{k}_plate_x"]), "plate_z": val(r[f"prev{k}_plate_z"]),
                       # ETL already collapsed descriptions to outcomes; outcome names that are also
                       # raw descriptions map to themselves, the rest fall back to "other".
                       "description": {"in_play": "hit_into_play"}.get(r[f"prev{k}_outcome"], r[f"prev{k}_outcome"]),
                       "same_at_bat": bool(r[f"prev{k}_same_ab"])})
    return {"pitcher_id": int(r["pitcher"]), "batter_id": int(r["batter"]),
            "state": {"balls": int(r["balls"]), "strikes": int(r["strikes"]), "outs": int(r["outs_when_up"]),
                      "inning": int(r["inning"]), "on_1b": bool(r["on_1b"]), "on_2b": bool(r["on_2b"]),
                      "on_3b": bool(r["on_3b"]), "score_diff": int(r["score_diff"]), "is_top": bool(r["is_top"]),
                      "stand": r["stand"], "p_throws": r["p_throws"], "pitch_number": int(r["pitch_number"]),
                      "pitcher_game_pitch_count": int(r["pitcher_game_pitch_idx"])},
            "pitcher_season_counts": {c: int(r[f"std_{c}"]) for c in PITCH_CLASSES},
            "pitcher_season_counts_2k": {c: int(r[f"std2k_{c}"]) for c in PITCH_CLASSES},
            "recent_pitches": recent}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    import pandas as pd
    df = pd.read_parquet(ROOT / "data" / "processed" / "pitches", filters=[("year", "=", SERVING_GRAPH_YEAR)])
    rows = df.sample(args.n, random_state=0).to_dict("records")
    events = [{"body": json.dumps(row_to_request(r))} for r in rows]
    for e in events[:50]:  # warm-up
        handler(e, None)
    lat = []
    for e in events:
        t0 = time.perf_counter()
        resp = handler(e, None)
        lat.append((time.perf_counter() - t0) * 1000)
        assert resp["statusCode"] == 200, resp
    lat = np.array(lat)
    out = {"n": args.n, "p50_ms": round(float(np.percentile(lat, 50)), 3),
           "p95_ms": round(float(np.percentile(lat, 95)), 3), "p99_ms": round(float(np.percentile(lat, 99)), 3),
           "scope": "in-process warm handler on local machine; excludes network, API Gateway and cold start"}
    print(json.dumps(out, indent=2))
    (ROOT / "artifacts" / "latency.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
