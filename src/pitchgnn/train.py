"""Train the GNN-Transformer; select the epoch by validation log loss; evaluate test once.

Usage:
  python -m pitchgnn.train                 # full model  -> artifacts/gnn_transformer.{pt,json}
  python -m pitchgnn.train --no-graph      # ablation    -> artifacts/no_graph.{pt,json}
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import SPLITS
from .data import ROOT, prepare
from .metrics import evaluate
from .model import PitchGNNTransformer

ART = ROOT / "artifacts"
INPUT_KEYS = ("pitcher", "batter", "ctx", "seq_label", "seq_outcome", "seq_num", "seq_pad")


def to_tensors(d, device):
    return {k: torch.as_tensor(v).to(device) for k, v in d.items()
            if k in INPUT_KEYS or k in ("y", "x_pitcher", "x_batter", "edge_index", "edge_attr")}


@torch.no_grad()
def predict(model, g, s, bs=16384):
    model.eval()
    emb = model.node_embeddings(g)
    n = len(s["y"])
    out = [torch.softmax(model(g, {k: s[k][i:i + bs] for k in INPUT_KEYS}, emb), -1).cpu()
           for i in range(0, n, bs)]
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    name = "no_graph" if args.no_graph else "gnn_transformer"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    graphs, splits = prepare()
    G = {n: to_tensors(graphs[spec["graph_year"]], dev) for n, spec in SPLITS.items()}
    S = {n: to_tensors(s, dev) for n, s in splits.items()}
    seen = {n: splits[n]["pitcher"] > 0 for n in splits}

    g0 = G["train"]
    model = PitchGNNTransformer(g0["x_pitcher"].shape[1], g0["x_batter"].shape[1], g0["edge_attr"].shape[1],
                                hidden=args.hidden, use_graph=not args.no_graph).to(dev)
    print(f"{name}: {sum(p.numel() for p in model.parameters()):,} params on {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    tr = S["train"]
    n = len(tr["y"])
    steps = args.epochs * ((n + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            b = {k: tr[k][idx] for k in INPUT_KEYS}
            loss = F.cross_entropy(model(g0, b), tr["y"][idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        val = evaluate(predict(model, G["val"], S["val"]), splits["val"]["y"])
        history.append({"epoch": epoch, "train_loss": tot / n, **{f"val_{k}": v for k, v in val.items()}})
        print(f"epoch {epoch:2d} train {tot / n:.4f} | val loss {val['log_loss']:.4f} acc {val['accuracy']:.4f} "
              f"| {time.time() - t0:.0f}s", flush=True)
        if val["log_loss"] < best - 1e-4:
            best, bad = val["log_loss"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state)
    res = {"config": vars(args), "history": history,
           "val": evaluate(predict(model, G["val"], S["val"]), splits["val"]["y"], seen["val"]),
           "test": evaluate(predict(model, G["test"], S["test"]), splits["test"]["y"], seen["test"])}
    ART.mkdir(exist_ok=True)
    torch.save({"state_dict": best_state, "config": vars(args),
                "dims": [g0["x_pitcher"].shape[1], g0["x_batter"].shape[1], g0["edge_attr"].shape[1]]},
               ART / f"{name}.pt")
    (ART / f"{name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("val", "test")}, indent=2))


if __name__ == "__main__":
    main()
