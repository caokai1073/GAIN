"""Train/test splits by how many of a test combination's single perturbations are measured.

seen2: both single-perturbation responses of a test combination are in the training set.
seen1: exactly one is in the training set.
seen0: neither is in the training set.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .estimator import split_id


def split_combinations(ids: Sequence[str], setting: str = "seen2", test_fraction: float = 0.2,
                       seed: int = 0, sep: str = "+") -> tuple[list[str], list[str]]:
    """Return (train_ids, test_ids).

    seen2 holds out a random `test_fraction` of the combinations. seen1 and seen0 hold out
    a random `test_fraction` of the single perturbations: their single responses and all
    combinations containing them leave the training set, and the test set keeps the
    combinations with exactly one (seen1) or two (seen0) held-out perturbations.
    """
    rng = np.random.default_rng(seed)
    parts = {i: split_id(i, sep) for i in ids}
    singles = sorted({p for ps in parts.values() for p in ps})
    combos = [i for i in ids if len(parts[i]) == 2]

    if setting == "seen2":
        n = max(1, int(round(test_fraction * len(combos))))
        test = set(rng.choice(combos, size=n, replace=False))
        return [i for i in ids if i not in test], [i for i in ids if i in test]

    if setting not in ("seen1", "seen0"):
        raise ValueError("setting must be 'seen2', 'seen1' or 'seen0'")
    n = max(1, int(round(test_fraction * len(singles))))
    held = set(rng.choice(singles, size=n, replace=False))
    want = 1 if setting == "seen1" else 2
    train, test = [], []
    for i in ids:
        k = sum(p in held for p in parts[i])
        if k == 0:
            train.append(i)
        elif len(parts[i]) == 2 and k == want:
            test.append(i)
    return train, test
