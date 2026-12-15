import numpy as np
from sklearn.metrics import f1_score, log_loss

from .config import GROUP_NAMES, NUM_CLASSES, PITCH_CLASSES, PITCH_GROUPS

_GROUP_IDX = np.array([GROUP_NAMES.index(PITCH_GROUPS[c]) for c in PITCH_CLASSES])


def evaluate(probs: np.ndarray, y: np.ndarray, seen_pitcher: np.ndarray | None = None) -> dict:
    probs = np.clip(probs, 1e-7, 1)
    probs = probs / probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    top2 = np.argsort(-probs, 1)[:, :2]
    gprobs = np.stack([probs[:, _GROUP_IDX == g].sum(1) for g in range(len(GROUP_NAMES))], 1)
    out = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "top2_accuracy": float((top2 == y[:, None]).any(1).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(NUM_CLASSES))),
        "log_loss": float(log_loss(y, probs, labels=range(NUM_CLASSES))),
        "group_accuracy": float((gprobs.argmax(1) == _GROUP_IDX[y]).mean()),
    }
    if seen_pitcher is not None:
        for name, m in (("seen_pitcher", seen_pitcher), ("new_pitcher", ~seen_pitcher)):
            out[f"accuracy_{name}"] = float((pred[m] == y[m]).mean()) if m.any() else None
            out[f"n_{name}"] = int(m.sum())
    return out
