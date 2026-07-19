"""Paired significance testing for the four-condition contrast.

In k-fold CV each perturbation is in the test set exactly once, so pooling per-perturbation
metrics across folds gives ONE value per (condition, perturbation). Comparing two conditions
is then a PAIRED problem over perturbations — the correct unit of analysis (not fold means).

We report, for condB vs condA (condB = the method, e.g. mechanism; condA = reference):
    n pairs, mean_A, mean_B, mean improvement, 95% bootstrap CI of improvement,
    paired Wilcoxon signed-rank p-value.
"improvement" is oriented so POSITIVE = condB better (handles lower-is-better metrics).
"""
from __future__ import annotations
import numpy as np
from scipy.stats import wilcoxon


def _paired(records: dict, metric: str, condA: str, condB: str,
            subset_pids=None) -> tuple[np.ndarray, np.ndarray]:
    A, B = records[condA], records[condB]
    pids = set(A) & set(B)
    if subset_pids is not None:
        pids &= set(subset_pids)
    a, b = [], []
    for p in sorted(pids):
        va, vb = A[p].get(metric), B[p].get(metric)
        if va is None or vb is None or np.isnan(va) or np.isnan(vb):
            continue
        a.append(va); b.append(vb)
    return np.array(a), np.array(b)


def paired_test(records: dict, metric: str, condA: str, condB: str,
                subset_pids=None, lower_better: bool = False,
                n_boot: int = 10000, seed: int = 0) -> dict:
    a, b = _paired(records, metric, condA, condB, subset_pids)
    n = len(a)
    if n < 3:
        return {"n": n, "mean_A": float("nan"), "mean_B": float("nan"),
                "improvement": float("nan"), "ci": (float("nan"), float("nan")),
                "p": float("nan")}
    imp = (a - b) if lower_better else (b - a)      # positive = condB better
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = imp[idx].mean(axis=1)
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    try:
        p = float(wilcoxon(a, b).pvalue)
    except ValueError:
        p = float("nan")
    return {"n": n, "mean_A": float(a.mean()), "mean_B": float(b.mean()),
            "improvement": float(imp.mean()), "ci": ci, "p": p}


def report(records: dict, subsets: dict, seed: int = 0) -> None:
    """Print the key comparisons. subsets: {name: set_of_pids | None}."""
    METRICS = [("edistance", True), ("wasserstein", True), ("pearson_delta", False)]
    COMPARISONS = [("none", "mechanism"), ("knn_profile", "mechanism"),
                   ("none", "knn_profile"),
                   ("none", "mechanism_gated"), ("mechanism", "mechanism_gated"),
                   ("none", "mechanism_transfer"), ("knn_profile", "mechanism_transfer"),
                   ("mechanism", "mechanism_transfer")]
    COMPARISONS = [(a, b) for a, b in COMPARISONS if a in records and b in records]
    for sub_name, pids in subsets.items():
        print(f"\n################  subset = {sub_name}  ################")
        for metric, lower in METRICS:
            print(f"\n  [{metric}]  ({'lower' if lower else 'higher'} better)  "
                  f"— improvement>0 means 2nd beats 1st")
            for condA, condB in COMPARISONS:
                r = paired_test(records, metric, condA, condB, pids, lower_better=lower, seed=seed)
                if r["n"] < 3:
                    print(f"    {condB:>11} vs {condA:<11}: n={r['n']} (too few)")
                    continue
                sig = "***" if r["p"] < 0.001 else "**" if r["p"] < 0.01 else \
                      "*" if r["p"] < 0.05 else "ns"
                ci = r["ci"]
                print(f"    {condB:>11} vs {condA:<11}: n={r['n']:>3}  "
                      f"{condA}={r['mean_A']:.3f} {condB}={r['mean_B']:.3f}  "
                      f"Δ={r['improvement']:+.3f}  95%CI[{ci[0]:+.3f},{ci[1]:+.3f}]  "
                      f"p={r['p']:.2g} {sig}")
