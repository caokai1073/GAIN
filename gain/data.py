"""Pseudobulk responses from single-cell data.

The response to a perturbation is its log-normalized pseudobulk profile minus that of the
control cells. Two ways of aggregating cells are supported:

- "mean": normalize each cell to `target_sum` counts, apply log1p and average the cells.
- "sum": sum the raw counts of the cells, then normalize the summed profile to
  `target_sum` and apply log1p.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.sparse as sp


def _log_normalize(X, target_sum: float):
    libs = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    libs[libs == 0] = 1.0
    if sp.issparse(X):
        X = sp.diags(target_sum / libs) @ X.tocsr().astype(np.float32)
        X.data = np.log1p(X.data)
        return X.tocsr()
    return np.log1p(np.asarray(X, np.float32) * (target_sum / libs)[:, None]).astype(np.float32)


def _parse_label(label: str, sep: str, control_labels: set[str]) -> tuple[str, ...] | None:
    parts = [p.strip() for p in str(label).split(sep)]
    parts = [p for p in parts if p and p.lower() not in control_labels]
    return tuple(parts) if 1 <= len(parts) <= 2 else None


def pseudobulk_responses(adata, perturbation_key: str, control_labels: Sequence[str] = ("control",),
                         sep: str = "+", min_cells: int = 20, aggregate: str = "mean",
                         target_sum: float = 1e4, layer: str | None = None,
                         out_sep: str = "+"):
    """Compute pseudobulk responses for every single and two-perturbation condition.

    adata : AnnData with raw counts in `layer` (or .X).
    perturbation_key : column of adata.obs with the condition label, e.g. "KLF1",
        "KLF1+CEBPA" or "control". A label may also pair a perturbation with a control,
        e.g. "KLF1+ctrl", which is treated as the single perturbation "KLF1".
    control_labels : labels (case-insensitive) that mark control cells.
    sep : separator used in the labels; out_sep is used in the returned ids.
    min_cells : conditions with fewer cells are dropped.

    Returns (ids, responses, genes): ids like "KLF1" or "CEBPA+KLF1" (names sorted within
    a combination), responses (n, G) float32 and gene names (G,).
    """
    if aggregate not in ("mean", "sum"):
        raise ValueError("aggregate must be 'mean' or 'sum'")
    controls = {c.lower() for c in control_labels}
    X = adata.layers[layer] if layer else adata.X
    labels = adata.obs[perturbation_key].astype(str).str.strip().values

    is_ctrl = np.array([l.lower() in controls for l in labels])
    if not is_ctrl.any():
        raise ValueError(f"no control cells with labels {sorted(controls)}")
    groups: dict[tuple[str, ...], list[int]] = {}
    for i, l in enumerate(labels):
        if is_ctrl[i]:
            continue
        key = _parse_label(l, sep, controls)
        if key is not None:
            groups.setdefault(tuple(sorted(key)), []).append(i)

    if aggregate == "mean":
        Xn = _log_normalize(X, target_sum)
        profile = lambda rows: np.asarray(Xn[rows].mean(axis=0)).ravel()
    else:
        def profile(rows):
            s = np.asarray(X[rows].sum(axis=0)).ravel()[None, :]
            return _log_normalize(s, target_sum)[0]

    ctrl = profile(np.where(is_ctrl)[0])
    ids, resp = [], []
    for key in sorted(groups):
        rows = groups[key]
        if len(rows) < min_cells:
            continue
        ids.append(out_sep.join(key))
        resp.append(profile(rows) - ctrl)
    return ids, np.asarray(resp, np.float32), np.asarray(adata.var_names)
