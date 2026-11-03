"""Per-combination metrics comparing a predicted response with the measured one."""
from __future__ import annotations

import numpy as np


def pearson(pred: np.ndarray, true: np.ndarray) -> float:
    """Pearson correlation across genes (nan if either vector is constant)."""
    if np.std(pred) < 1e-9 or np.std(true) < 1e-9:
        return float("nan")
    return float(np.corrcoef(pred, true)[0, 1])


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((pred - true) ** 2))


def top_gene_overlap(pred: np.ndarray, true: np.ndarray, k: int = 20) -> float:
    """Jaccard index of the k genes with the largest absolute predicted and measured change."""
    a = set(np.argsort(-np.abs(pred))[:k])
    b = set(np.argsort(-np.abs(true))[:k])
    return len(a & b) / len(a | b)


def direction_accuracy(pred: np.ndarray, true: np.ndarray, k: int = 20) -> float:
    """Fraction of the k genes with the largest measured change whose sign is predicted."""
    top = np.argsort(-np.abs(true))[:k]
    return float(np.mean(np.sign(pred[top]) == np.sign(true[top])))


def evaluate(pred: np.ndarray, true: np.ndarray, k: int = 20) -> dict[str, float]:
    return {"pearson": pearson(pred, true), "mse": mse(pred, true),
            "top_gene_overlap": top_gene_overlap(pred, true, k),
            "direction_accuracy": direction_accuracy(pred, true, k)}
