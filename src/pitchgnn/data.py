"""Load the ETL output, split by time, build prior-season graphs, featurize."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASS_TO_IDX, SPLITS
from .features import context_features, sequence_features
from .graph import build_graph, lookup

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed" / "pitches"
CACHE = ROOT / "data" / "cache"


def load_pitches(path=PROCESSED):
    df = pd.read_parquet(path)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)


def featurize(df, graph):
    seq_label, seq_outcome, seq_num, seq_pad = sequence_features(df)
    return {
        "pitcher": lookup(df["pitcher"], graph["pitcher_ids"]),
        "batter": lookup(df["batter"], graph["batter_ids"]),
        "ctx": context_features(df),
        "seq_label": seq_label, "seq_outcome": seq_outcome,
        "seq_num": seq_num, "seq_pad": seq_pad,
        "y": df["label"].map(CLASS_TO_IDX).to_numpy(np.int64),
        # kept for baselines / analysis, not model inputs
        "balls": df["balls"].to_numpy(np.int64), "strikes": df["strikes"].to_numpy(np.int64),
    }


def prepare(rebuild=False):
    """Returns (graphs {year: graph}, splits {name: arrays}); cached under data/cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    years = sorted({s["graph_year"] for s in SPLITS.values()})
    gpaths = {y: CACHE / f"graph_{y}.npz" for y in years}
    spaths = {s: CACHE / f"{s}.npz" for s in SPLITS}
    if not rebuild and all(p.exists() for p in [*gpaths.values(), *spaths.values()]):
        return ({y: dict(np.load(p)) for y, p in gpaths.items()},
                {s: dict(np.load(p)) for s, p in spaths.items()})

    df = load_pitches()
    graphs = {}
    for y in years:
        graphs[y] = build_graph(df[df["year"] == y])
        np.savez(gpaths[y], **graphs[y])
    splits = {}
    for name, spec in SPLITS.items():
        part = df[(df.game_date >= spec["start"]) & (df.game_date <= spec["end"])]
        splits[name] = featurize(part, graphs[spec["graph_year"]])
        np.savez(spaths[name], **splits[name])
        print(f"{name}: {len(part):,} pitches, graph {spec['graph_year']}, "
              f"UNK pitcher {np.mean(splits[name]['pitcher'] == 0):.1%}")
    return graphs, splits
