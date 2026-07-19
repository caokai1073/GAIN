"""Metrics, with the stratified reporting that the plan hinges on (§5.2).

Global Pearson-Delta hides the effect because additive cases dilute it. We therefore
report per-subset: non_additive vs additive (and overall).
"""
from __future__ import annotations
import numpy as np
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import cdist


def energy_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Energy distance between two cell populations A (n,G) and B (m,G).
        E = 2*mean||a-b|| - mean||a-a'|| - mean||b-b'||
    This is the scPerturb / PerturBench distributional metric (lower = better).
    Computed in the given feature space (here: the HVG log-expression space)."""
    if A.size == 0 or B.size == 0:
        return float("nan")
    dab = cdist(A, B).mean()
    daa = cdist(A, A).mean()
    dbb = cdist(B, B).mean()
    return float(2 * dab - daa - dbb)


def sliced_wasserstein(A: np.ndarray, B: np.ndarray, n_proj: int = 50,
                       seed: int = 0) -> float:
    """Sliced Wasserstein-1 between populations A,B: mean over random 1-D projections of
    the 1-D Wasserstein distance. Cheap multivariate distributional distance (lower=better)."""
    if A.size == 0 or B.size == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    G = A.shape[1]
    dirs = rng.normal(size=(n_proj, G))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
    pa = A @ dirs.T          # (n, n_proj)
    pb = B @ dirs.T          # (m, n_proj)
    pa.sort(axis=0); pb.sort(axis=0)
    # quantile match via common grid
    q = np.linspace(0, 1, max(len(pa), len(pb)))
    vals = []
    for j in range(n_proj):
        qa = np.quantile(pa[:, j], q)
        qb = np.quantile(pb[:, j], q)
        vals.append(np.abs(qa - qb).mean())
    return float(np.mean(vals))


def pearson_delta(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean over rows of per-perturbation Pearson(Δ̂, Δ)."""
    vals = []
    for p, t in zip(pred, true):
        if np.std(p) < 1e-9 or np.std(t) < 1e-9:
            continue
        vals.append(pearsonr(p, t)[0])
    return float(np.mean(vals)) if vals else float("nan")


def mse(pred, true) -> float:
    return float(np.mean((pred - true) ** 2))


def topk_de_overlap(pred, true, k=20) -> float:
    """Mean Jaccard of top-k |Δ| genes."""
    vals = []
    for p, t in zip(pred, true):
        sp = set(np.argsort(np.abs(p))[-k:]); st = set(np.argsort(np.abs(t))[-k:])
        vals.append(len(sp & st) / len(sp | st))
    return float(np.mean(vals))


def direction_accuracy(pred, true, k=20) -> float:
    """Sign agreement on the true top-k |Δ| genes."""
    vals = []
    for p, t in zip(pred, true):
        idx = np.argsort(np.abs(t))[-k:]
        vals.append(float(np.mean(np.sign(p[idx]) == np.sign(t[idx]))))
    return float(np.mean(vals))


def perturbation_metrics(pred: np.ndarray, true: np.ndarray, ds=None, pid=None) -> dict:
    """All per-perturbation metrics in ONE place. To add a metric, add a line here — it is
    used both by the live run AND by recompute-from-cache, so cached predictions can be
    re-scored with new metrics WITHOUT refitting any model.

    Distributional metrics (E-distance/Wasserstein) need cell populations; they are computed
    as energy/Wasserstein between (control cells + predicted Δ) and the real perturbed cells.
    """
    rec = {}
    sp, st = pred.std(), true.std()
    rec["pearson_delta"] = float(pearsonr(pred, true)[0]) if (sp > 1e-9 and st > 1e-9) else float("nan")
    rec["mse"] = float(np.mean((pred - true) ** 2))
    rec["cosine"] = float(pred @ true / (np.linalg.norm(pred) * np.linalg.norm(true) + 1e-9))
    # --- add new per-perturbation metrics below this line ---

    if ds is not None and getattr(ds, "cells", None) and ds.control_cells is not None \
            and pid in ds.cells:
        real = ds.cells[pid]
        pred_pop = ds.control_cells + pred[None, :]
        rec["edistance"] = energy_distance(pred_pop, real)
        rec["wasserstein"] = sliced_wasserstein(pred_pop, real)
    return rec


def evaluate(pred, true, subset_mask: dict | None = None) -> dict:
    """subset_mask: {name: boolean array over rows}. Always includes 'overall'."""
    def block(P, T):
        return {"pearson_delta": pearson_delta(P, T), "mse": mse(P, T),
                "topk_de_jaccard": topk_de_overlap(P, T),
                "direction_acc": direction_accuracy(P, T), "n": int(len(P))}
    out = {"overall": block(pred, true)}
    if subset_mask:
        for name, m in subset_mask.items():
            m = np.asarray(m, bool)
            if m.sum() > 0:
                out[name] = block(pred[m], true[m])
    return out
