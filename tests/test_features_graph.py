import numpy as np
import pandas as pd
import torch

from pitchgnn.config import NUM_CLASSES, SEQ_LEN
from pitchgnn.features import CONTEXT_DIM, SEQ_PAD, context_features, sequence_features
from pitchgnn.graph import build_graph, lookup
from pitchgnn.model import PitchGNNTransformer, ServingModel


def _df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "pitcher": rng.integers(1, 6, n), "batter": rng.integers(10, 20, n),
        "label": rng.choice(["FF", "SL", "CH", "SI", "CU", "FC", "FS"], n),
        "balls": rng.integers(0, 4, n), "strikes": rng.integers(0, 3, n), "outs_when_up": rng.integers(0, 3, n),
        "inning": rng.integers(1, 10, n), "on_1b": 0, "on_2b": 1, "on_3b": 0, "score_diff": rng.integers(-3, 3, n),
        "is_top": 1, "stand": rng.choice(["L", "R"], n), "p_throws": "R", "pitch_number": 1,
        "pitcher_game_pitch_idx": rng.integers(0, 100, n)})
    for c in ["FF", "SI", "FC", "SL", "CU", "CH", "FS"]:
        d[f"std_{c}"] = rng.integers(0, 50, n)
        d[f"std2k_{c}"] = rng.integers(0, 10, n)
    for k in range(1, SEQ_LEN + 1):
        has = rng.random(n) < 0.7
        d[f"prev{k}_label"] = np.where(has, "FF", None)
        d[f"prev{k}_outcome"] = np.where(has, "ball", None)
        d[f"prev{k}_speed"] = np.where(has, 94.0, np.nan)
        d[f"prev{k}_plate_x"] = np.where(has, 0.0, np.nan)
        d[f"prev{k}_plate_z"] = np.where(has, 2.5, np.nan)
        d[f"prev{k}_same_ab"] = np.where(has, 1.0, np.nan)
    return d


def test_feature_shapes_and_padding():
    d = _df()
    ctx = context_features(d)
    assert ctx.shape == (len(d), CONTEXT_DIM) and np.isfinite(ctx).all()
    lab, out, num, pad = sequence_features(d)
    missing = d["prev1_outcome"].isna().to_numpy()
    assert (pad[:, 0] == missing).all() and (lab[missing, 0] == SEQ_PAD).all()
    assert np.isfinite(num).all()


def test_graph_unk_and_mixes():
    d = _df()
    g = build_graph(d)
    assert g["x_pitcher"].shape[0] == d["pitcher"].nunique() + 1  # + UNK row
    mixes = g["x_pitcher"][:, :NUM_CLASSES]
    assert np.allclose(mixes.sum(1), 1, atol=1e-5)
    assert g["x_pitcher"][0, -1] == 0 and (g["x_pitcher"][1:, -1] == 1).all()  # has_history flag
    assert lookup([999, 1], g["pitcher_ids"]).tolist() == [0, 1]


def test_model_and_serving_model_agree():
    d = _df()
    g = {k: torch.as_tensor(v) for k, v in build_graph(d).items()}
    lab, out, num, pad = sequence_features(d)
    b = {"pitcher": torch.as_tensor(lookup(d["pitcher"], g["pitcher_ids"].numpy())),
         "batter": torch.as_tensor(lookup(d["batter"], g["batter_ids"].numpy())),
         "ctx": torch.as_tensor(context_features(d)), "seq_label": torch.as_tensor(lab),
         "seq_outcome": torch.as_tensor(out), "seq_num": torch.as_tensor(num), "seq_pad": torch.as_tensor(pad)}
    model = PitchGNNTransformer(g["x_pitcher"].shape[1], g["x_batter"].shape[1], g["edge_attr"].shape[1], hidden=32)
    model.eval()
    with torch.no_grad():
        p1 = torch.softmax(model(g, b), -1)
        p2 = ServingModel(model, g)(*b.values())
    assert p1.shape == (len(d), NUM_CLASSES)
    assert torch.allclose(p1, p2, atol=1e-5)
