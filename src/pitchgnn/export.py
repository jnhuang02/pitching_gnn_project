"""Export the trained model to ONNX for serving.

The serving graph is built from the latest full season (SERVING_GRAPH_YEAR),
message passing is run once, and the resulting pitcher/batter embeddings are
frozen into the ONNX file as lookup tables. Also writes the id -> node-index
maps the Lambda handler needs, and checks ONNX Runtime against PyTorch.

Usage: python -m pitchgnn.export [--checkpoint artifacts/gnn_transformer.pt]
"""
import argparse
import json

import numpy as np
import onnxruntime as ort
import torch

from .config import PITCH_CLASSES, SERVING_GRAPH_YEAR, SPLITS
from .data import ROOT, load_pitches, prepare
from .graph import build_graph
from .model import PitchGNNTransformer, ServingModel
from .train import INPUT_KEYS, to_tensors

OUT = ROOT / "serving" / "model"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "artifacts" / "gnn_transformer.pt"))
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = PitchGNNTransformer(*ckpt["dims"], hidden=ckpt["config"]["hidden"],
                                use_graph=not ckpt["config"]["no_graph"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    df = load_pitches()
    graph = build_graph(df[df["year"] == SERVING_GRAPH_YEAR])
    serving = ServingModel(model, to_tensors(graph, "cpu")).eval()

    # Sample inputs from the test split for tracing + parity check.
    _, splits = prepare()
    s = {k: torch.as_tensor(splits["test"][k][:256]) for k in INPUT_KEYS}
    inputs = tuple(s[k] for k in INPUT_KEYS)

    OUT.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT / "pitch_model.onnx"
    torch.onnx.export(
        serving, inputs, str(onnx_path), input_names=list(INPUT_KEYS), output_names=["probs"],
        dynamic_axes={k: {0: "batch"} for k in [*INPUT_KEYS, "probs"]}, opset_version=17, dynamo=False)

    meta = {
        "pitch_classes": PITCH_CLASSES,
        "graph_season": SERVING_GRAPH_YEAR,
        "trained_on": SPLITS["train"],
        "pitcher_ids": graph["pitcher_ids"].tolist(),
        "batter_ids": graph["batter_ids"].tolist(),
    }
    (OUT / "meta.json").write_text(json.dumps(meta))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {k: v.numpy() for k, v in s.items()})[0]
    with torch.no_grad():
        torch_out = serving(*inputs).numpy()
    diff = np.abs(ort_out - torch_out).max()
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB); max |onnx - torch| = {diff:.2e}")
    assert diff < 1e-4


if __name__ == "__main__":
    main()
