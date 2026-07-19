"""OOD split construction.

combo_seen2 (GEARS naming): train = ALL singles + subset of combos;
                        test  = held-out combos whose BOTH genes were seen as singles.
                        -> isolates whether retrieval helps NON-ADDITIVE genetic interactions.

S2 unseen-perturbation: train = subset of singles (+ optionally their combos);
                        test  = completely unseen single-gene perturbations.

Returns k folds; each fold is a (train_idx, test_idx) pair of integer arrays into
dataset.perts. Folds are disjoint on the held-out axis.
"""
from __future__ import annotations
import numpy as np
from .data import PerturbDataset


def _kfold_indices(n: int, k: int, rng) -> list[np.ndarray]:
    idx = np.arange(n)
    rng.shuffle(idx)
    return [f for f in np.array_split(idx, k)]


def make_splits(ds: PerturbDataset, split: str, n_folds: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    pid2i = ds.pid_index()
    single_idx = np.array([i for i, p in enumerate(ds.perts) if not p.is_combo])
    combo_idx = np.array([i for i, p in enumerate(ds.perts) if p.is_combo])

    folds = []
    if split == "combo_seen2":
        # only combos whose both singles exist as standalone perturbations are eligible
        single_genes = {ds.perts[i].genes[0] for i in single_idx}
        eligible = np.array([
            i for i in combo_idx
            if all(g in single_genes for g in ds.perts[i].genes)
        ])
        for test_combos in _kfold_indices(len(eligible), n_folds, rng):
            test_idx = eligible[test_combos]
            test_set = set(test_idx.tolist())
            # train = all singles + all combos except held-out
            train_idx = np.array(
                [i for i in range(len(ds.perts))
                 if i not in test_set and (ds.perts[i].is_combo is False or i in combo_idx)]
            )
            train_idx = np.array([i for i in train_idx if i not in test_set])
            folds.append((np.sort(train_idx), np.sort(test_idx)))

    elif split in ("combo_seen0", "combo_seen1"):
        # hold out a set of GENES H (k-fold over genes). train = perturbations containing NO
        # held-out gene (so H genes are truly novel, never in training — leak-free).
        # test combos categorised by #seen genes (genes NOT in H):
        #   combo_seen1 -> exactly 1 of the 2 genes seen (the other gene never trained on)
        #   combo_seen0 -> neither gene seen (hardest; kNN has no relevant measured profile)
        want_seen = 1 if split == "combo_seen1" else 0
        all_genes = np.array(sorted({g for p in ds.perts for g in p.genes}))
        for held in _kfold_indices(len(all_genes), n_folds, rng):
            H = set(all_genes[held].tolist())
            train_idx = np.array([i for i, p in enumerate(ds.perts)
                                  if not (set(p.genes) & H)])
            test_idx = np.array([i for i, p in enumerate(ds.perts)
                                 if p.is_combo
                                 and sum(1 for g in p.genes if g not in H) == want_seen])
            if len(test_idx) > 0 and len(train_idx) > 0:
                folds.append((np.sort(train_idx), np.sort(test_idx)))

    elif split == "S2_unseen_perturbation":
        for test_singles in _kfold_indices(len(single_idx), n_folds, rng):
            test_idx = single_idx[test_singles]
            test_genes = {ds.perts[i].genes[0] for i in test_idx}
            test_set = set(test_idx.tolist())
            # held-out gene must not appear in ANY training row (single or combo) -> no leakage
            train_idx = np.array([
                i for i in range(len(ds.perts))
                if i not in test_set and not (set(ds.perts[i].genes) & test_genes)
            ])
            folds.append((np.sort(train_idx), np.sort(test_idx)))
    else:
        raise ValueError(split)

    return folds
