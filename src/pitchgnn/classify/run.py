"""Train and evaluate pitch classifiers -> artifacts/classify_results.json

  league_gbm     : gradient boosting on tracking + rolling pitcher-relative
                   features, no pitcher identity (MLB's league-wide classifier)
  pitchnet       : shared net + pitcher-id embedding, random id masking (MLB's PitchNet)
  pitchnet_knn   : PitchNet, but debuting pitchers get the mean embedding of
                   their k most similar known pitchers (automated version of
                   the article's manual similar-pitcher initialization)
  pitchnet_gnn   : pitcher embedding from GraphSAGE over the similarity graph

Splits: train CLASSIFY_TRAIN_YEARS (2021-2025), val/test = SPLITS["val"/"test"]
(2026 first / second half). "Known" = pitched in a train year; "debut" = did not.

Known pitchers keep their train-window fingerprint. Debuting pitchers'
fingerprints use the evaluation window's UNLABELED tracking data
(transductive, like MLB's daily arsenal-detection job); labels are only used
for scoring. Rolling pitcher-relative features are strictly causal.

Usage: python -m pitchgnn.classify.run [--epochs 4]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

from ..config import CLASSIFY_TRAIN_YEARS, NUM_CLASSES, SPLITS
from ..data import ROOT
from ..metrics import evaluate
from .features import fingerprints, knn_edges, labels, pitch_features
from .models import PitchNet, PitchNetGNN

ART = ROOT / "artifacts"
DATA = ROOT / "data" / "processed" / "classify"
K = 10
DEBUT_N = 150


def load():
    df = pd.read_parquet(DATA)
    df["game_date"] = pd.to_datetime(df["game_date"])
    train = df[df["year"].isin(CLASSIFY_TRAIN_YEARS)].reset_index(drop=True)
    val = df[(df.game_date >= SPLITS["val"]["start"]) & (df.game_date <= SPLITS["val"]["end"])].reset_index(drop=True)
    test = df[(df.game_date >= SPLITS["test"]["start"]) & (df.game_date <= SPLITS["test"]["end"])].reset_index(drop=True)
    return train, val, test


def build_graph(split_df, train_df, vocab, fp_stats):
    """Nodes = train pitchers (train-window fingerprint, as seen in training) +
    this split's debuting pitchers (fingerprint from the split's unlabeled pitches)."""
    ids_t, fp_t = fingerprints(train_df)
    ids_s, fp_s = fingerprints(split_df)
    new = ~np.isin(ids_s, ids_t)
    ids = np.concatenate([ids_t, ids_s[new]])
    fp = np.concatenate([fp_t, fp_s[new]])
    fp = np.clip((fp - fp_stats[0]) / fp_stats[1], -10, 10).astype(np.float32)
    node_id = np.array([vocab.get(i, 0) for i in ids], np.int64)
    index = pd.Index(ids)
    return {"fp": fp, "node_id": node_id, "edge_index": knn_edges(fp, K),
            "pitch_node": index.get_indexer(split_df["pitcher"]).astype(np.int64), "ids": ids}


def arsenal_mask(df, y, min_share=0.02):
    """[N, C] bool: classes making up >= min_share of the pitcher's pitches in this window."""
    share = pd.crosstab(df["pitcher"], y, normalize="index").reindex(columns=range(NUM_CLASSES), fill_value=0)
    return share.reindex(df["pitcher"]).to_numpy() >= min_share


def score(probs, y, known, arsenal):
    pred = probs.argmax(1)
    out = evaluate(probs, y)
    out["in_arsenal"] = float(arsenal[np.arange(len(y)), pred].mean())
    for name, m in (("known", known), ("debut", ~known)):
        out[f"accuracy_{name}"] = float((pred[m] == y[m]).mean())
        out[f"in_arsenal_{name}"] = float(arsenal[np.arange(len(y)), pred][m].mean())
        out[f"n_{name}"] = int(m.sum())
    return out


def batches(n, bs, dev, shuffle=True):
    idx = torch.randperm(n, device=dev) if shuffle else torch.arange(n, device=dev)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debut-fp", action="store_true",
                    help="during training, masked nodes also get a fingerprint from only their first "
                         f"{DEBUT_N} pitches (tried; worse on validation, so off by default)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    train, val, test = load()
    x_tr, stats = pitch_features(train)
    xs = {"train": x_tr, "val": pitch_features(val, stats)[0], "test": pitch_features(test, stats)[0]}
    dfs = {"train": train, "val": val, "test": test}
    ys = {k: labels(d) for k, d in dfs.items()}
    train_ids = np.sort(train["pitcher"].unique())
    vocab = {pid: i + 1 for i, pid in enumerate(train_ids)}  # 0 = generic
    pid = {k: np.array([vocab.get(p, 0) for p in d["pitcher"]], np.int64) for k, d in dfs.items()}
    known = {k: pid[k] > 0 for k in dfs}
    arsenal = {k: arsenal_mask(dfs[k], ys[k]) for k in ("val", "test")}
    print({k: f"{len(d):,} pitches, debut share {np.mean(~known[k]):.1%}" for k, d in dfs.items()})

    _, fp_train_raw = fingerprints(train)
    fp_stats = (fp_train_raw.mean(0), np.maximum(fp_train_raw.std(0), 1e-2))
    graphs = {k: build_graph(dfs[k], train, vocab, fp_stats) for k in dfs}
    if args.debut_fp:
        # fingerprint from each train pitcher's first DEBUT_N pitches, aligned to train graph nodes
        first = train.sort_values(["game_date", "game_pk", "at_bat_number", "pitch_number"]) \
                     .groupby("pitcher", sort=False).head(DEBUT_N)
        ids_d, fp_d = fingerprints(first)
        fp_d = np.clip((fp_d - fp_stats[0]) / fp_stats[1], -10, 10).astype(np.float32)
        order = pd.Index(ids_d).get_indexer(graphs["train"]["ids"])
        assert (order >= 0).all()
        graphs["train"]["fp_debut"] = fp_d[order]
    T = lambda a: torch.as_tensor(a).to(dev)  # noqa: E731
    G = {k: {kk: T(v) for kk, v in g.items() if kk != "ids"} for k, g in graphs.items()}
    X, Y, P = ({k: T(v) for k, v in d.items()} for d in (xs, ys, pid))
    results = {}

    # ---- league GBM (no identity) ------------------------------------------
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    sub = rng.choice(len(x_tr), 500_000, replace=False)
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                         early_stopping=True, random_state=args.seed)
    gbm.fit(x_tr[sub], ys["train"][sub])
    results["league_gbm"] = {k: score(gbm.predict_proba(xs[k]), ys[k], known[k], arsenal[k]) for k in ("val", "test")}
    print(f"league_gbm {time.time() - t0:.0f}s  test acc {results['league_gbm']['test']['accuracy']:.4f}")

    def fit(model, forward):
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
        n = len(ys["train"])
        steps = args.epochs * ((n + args.batch - 1) // args.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.1)
        for ep in range(args.epochs):
            model.train()
            t0, tot = time.time(), 0.0
            for b in batches(n, args.batch, dev):
                loss = F.cross_entropy(forward(model, "train", b), Y["train"][b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(b)
            print(f"  epoch {ep} loss {tot / n:.4f} {time.time() - t0:.0f}s", flush=True)
        return model

    @torch.no_grad()
    def predict(model, forward, split):
        model.eval()
        out = [torch.softmax(forward(model, split, b), -1).cpu() for b in batches(len(ys[split]), 65536, dev, False)]
        return torch.cat(out).numpy()

    # ---- PitchNet ------------------------------------------------------------
    pn = PitchNet(len(vocab) + 1, x_tr.shape[1]).to(dev)
    pn_fwd = lambda m, s, b: m(X[s][b], P[s][b])  # noqa: E731
    print("pitchnet")
    fit(pn, pn_fwd)
    results["pitchnet"] = {k: score(predict(pn, pn_fwd, k), ys[k], known[k], arsenal[k]) for k in ("val", "test")}

    # ---- PitchNet + kNN-average init for debuting pitchers ------------------
    results["pitchnet_knn"] = {}
    for k in ("val", "test"):
        g = graphs[k]
        emb = pn.emb.weight.detach()
        node_emb = emb[T(g["node_id"])].clone()
        ei = g["edge_index"]
        for v in np.where(g["node_id"] == 0)[0]:  # debut nodes: mean of known neighbours
            nb = ei[1][(ei[0] == v)]
            nb = nb[g["node_id"][nb] > 0]
            if len(nb):
                node_emb[v] = emb[T(g["node_id"][nb])].mean(0)
        knn_fwd = lambda m, s, b, ne=node_emb, pn_idx=T(g["pitch_node"]): m(X[s][b], P[s][b], ne[pn_idx[b]])  # noqa: E731
        results["pitchnet_knn"][k] = score(predict(pn, knn_fwd, k), ys[k], known[k], arsenal[k])

    # ---- PitchNet-GNN -------------------------------------------------------
    gnn = PitchNetGNN(len(vocab) + 1, graphs["train"]["fp"].shape[1], x_tr.shape[1]).to(dev)
    PN = {k: G[k]["pitch_node"] for k in G}
    gnn_fwd = lambda m, s, b: m(X[s][b], PN[s][b], G[s])  # noqa: E731
    print("pitchnet_gnn")
    fit(gnn, gnn_fwd)
    results["pitchnet_gnn"] = {k: score(predict(gnn, gnn_fwd, k), ys[k], known[k], arsenal[k]) for k in ("val", "test")}

    ART.mkdir(exist_ok=True)
    (ART / "classify_results.json").write_text(json.dumps({"config": vars(args), "results": results}, indent=2))
    for split in ("val", "test"):
        print(f"--- {split}")
        _table(results, split)


def _table(results, split):
    hdr = f"{'model':14s} {'acc':>7s} {'known':>7s} {'debut':>7s} {'in-ars':>7s} {'ars-deb':>7s} {'logloss':>8s}"
    print(hdr)
    for name, r in results.items():
        t = r[split]
        print(f"{name:14s} {t['accuracy']:7.4f} {t['accuracy_known']:7.4f} {t['accuracy_debut']:7.4f} "
              f"{t['in_arsenal']:7.4f} {t['in_arsenal_debut']:7.4f} {t['log_loss']:8.4f}")


if __name__ == "__main__":
    main()
