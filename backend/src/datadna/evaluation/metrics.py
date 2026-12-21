"""Metrics on explicit labels, with ranking local to each scenario."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def calibration(correct, prob):
    bins = []
    for i in range(10):
        idx = np.minimum((prob * 10).astype(int), 9) == i
        if idx.any():
            bins.append([int(idx.sum()), float(prob[idx].mean()), float(correct[idx].mean())])
    return {"ece": sum(n * abs(p - y) for n, p, y in bins) / len(prob), "reliability": bins}


def classification(rows, pred, probs=None, classes=None, threshold=0):
    y = [r["y"] for r in rows]
    labels = sorted(set(y) | set(pred))
    out = {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "labels": labels,
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }
    if probs is not None:
        conf = probs.max(axis=1)
        out.update(calibration(np.array(y) == pred, conf))
        out["abstention"] = float((conf < threshold).mean())
        out["brier"] = float(
            np.square(probs - (np.array(y)[:, None] == classes)).sum(axis=1).mean()
        )
    return out


def binary(rows, scores, threshold=0.5):
    y = np.array([int(r["y"]) for r in rows])
    p = np.array(scores, dtype=float)
    pred = p >= threshold
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["group"]].append(i)
    ranks = []
    for indices in groups.values():
        order = sorted(indices, key=lambda i: (-p[i], rows[i]["ref"]))
        hits = y[order]
        n = int(hits.sum())
        ranks.append(
            [hits[:3].mean(), hits[:n].sum() / max(1, n), 1 / (1 + int(hits.argmax())) if n else 0]
        )
    top, rec, mrr = np.mean(ranks, axis=0)
    pr, rc, _ = precision_recall_curve(y, p)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "pr_auc": auc(rc, pr),
        "ap": average_precision_score(y, p),
        "precision_at_3": top,
        "false_at_3": 1 - top,
        "recall_at_truth": rec,
        "mrr": mrr,
        "brier": float(np.square(y - p).mean()),
        **calibration(y, p),
    }
