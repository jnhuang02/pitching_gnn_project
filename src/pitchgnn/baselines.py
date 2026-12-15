"""Non-GNN baselines on the same splits and the same prior-season history.

  majority          : always the league's most common class (four-seam)
  pitcher_mix       : pitcher's prior-season pitch mix
  pitcher_count_mix : pitcher's prior-season mix for the count state
                      (2 strikes / ahead / behind / even)
  hist_gbm          : gradient boosting on the flattened tabular features
                      (context + node features + last 3 pitches)

Usage: python -m pitchgnn.baselines  -> artifacts/baselines.json
"""
import json
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .config import NUM_CLASSES, SPLITS
from .data import ROOT, prepare
from .features import OUTCOME_VOCAB, SEQ_VOCAB
from .metrics import evaluate

C = NUM_CLASSES
ART = ROOT / "artifacts"


def pitcher_mix(s, g):
    return g["x_pitcher"][s["pitcher"], :C]


def pitcher_count_mix(s, g):
    xp = g["x_pitcher"][s["pitcher"]]
    overall, ahead, behind, two_k = (xp[:, i * C:(i + 1) * C] for i in range(4))
    out = overall.copy()
    a, b, k = s["strikes"] > s["balls"], s["balls"] > s["strikes"], s["strikes"] == 2
    out[a], out[b] = ahead[a], behind[b]
    out[k] = two_k[k]
    return out


def tabular(s, g, k_prev=3):
    lab = np.eye(SEQ_VOCAB)[s["seq_label"][:, :k_prev]].reshape(len(s["y"]), -1)
    out = np.eye(OUTCOME_VOCAB)[s["seq_outcome"][:, :k_prev]].reshape(len(s["y"]), -1)
    return np.concatenate([s["ctx"], g["x_pitcher"][s["pitcher"]], g["x_batter"][s["batter"]],
                           lab, out, s["seq_num"][:, :k_prev].reshape(len(s["y"]), -1)], 1)


def main(gbm_train_rows=400_000, seed=0):
    graphs, splits = prepare()
    g = {name: graphs[spec["graph_year"]] for name, spec in SPLITS.items()}
    res = {}
    seen = {n: splits[n]["pitcher"] > 0 for n in splits}
    for n in ("val", "test"):
        s = splits[n]
        prior = g[n]["prior"]
        res.setdefault("majority", {})[n] = evaluate(np.tile(np.eye(C)[prior.argmax()], (len(s["y"]), 1)), s["y"], seen[n])
        res.setdefault("pitcher_mix", {})[n] = evaluate(pitcher_mix(s, g[n]), s["y"], seen[n])
        res.setdefault("pitcher_count_mix", {})[n] = evaluate(pitcher_count_mix(s, g[n]), s["y"], seen[n])

    rng = np.random.default_rng(seed)
    tr = splits["train"]
    idx = rng.choice(len(tr["y"]), min(gbm_train_rows, len(tr["y"])), replace=False)
    Xtr = tabular(tr, g["train"])[idx]
    t0 = time.time()
    gbm = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1, max_leaf_nodes=63,
                                         early_stopping=True, validation_fraction=0.1, random_state=seed)
    gbm.fit(Xtr, tr["y"][idx])
    print(f"gbm fit {time.time() - t0:.0f}s, {gbm.n_iter_} iters")
    for n in ("val", "test"):
        res.setdefault("hist_gbm", {})[n] = evaluate(gbm.predict_proba(tabular(splits[n], g[n])), splits[n]["y"], seen[n])

    ART.mkdir(exist_ok=True)
    (ART / "baselines.json").write_text(json.dumps(res, indent=2))
    for name, r in res.items():
        print(f"{name:18s} val acc {r['val']['accuracy']:.4f}  test acc {r['test']['accuracy']:.4f}  "
              f"test logloss {r['test']['log_loss']:.4f}")


if __name__ == "__main__":
    main()
