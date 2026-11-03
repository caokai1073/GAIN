"""Perturbation features.

Genetic perturbations: the loading vector of the perturbed gene on the top principal
components of the log-normalized control cells, scaled to unit norm.
Drugs: Morgan fingerprints computed with RDKit.
Both depend only on control cells or chemical structure, so they exist for every
perturbation, measured or not.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD

from .data import _log_normalize


def gene_pca_features(adata, perturbation_key: str, genes: Sequence[str],
                      control_labels: Sequence[str] = ("control",), n_components: int = 128,
                      target_sum: float = 1e4, layer: str | None = None,
                      aliases: Mapping[str, str] | None = None, seed: int = 0
                      ) -> dict[str, np.ndarray]:
    """Gene loadings on the top `n_components` PCs of the control cells.

    adata : AnnData with raw counts; control cells are those whose `perturbation_key`
        label is in `control_labels`.
    genes : perturbed genes to return features for. `aliases` maps a perturbation name to
        the gene symbol in adata.var_names when the two differ.
    Genes absent from adata.var_names are skipped.
    """
    controls = {c.lower() for c in control_labels}
    mask = adata.obs[perturbation_key].astype(str).str.strip().str.lower().isin(controls).values
    X = adata.layers[layer] if layer else adata.X
    Xc = _log_normalize(X[mask], target_sum)
    Xc = np.asarray(Xc.todense() if hasattr(Xc, "todense") else Xc, np.float32)
    Xc -= Xc.mean(axis=0, keepdims=True)

    svd = TruncatedSVD(n_components=n_components, random_state=seed).fit(Xc)
    load = svd.components_.T.astype(np.float32)
    norms = np.linalg.norm(load, axis=1, keepdims=True)
    load /= np.where(norms < 1e-9, 1.0, norms)

    col = {g: i for i, g in enumerate(adata.var_names)}
    aliases = aliases or {}
    feats = {}
    for g in genes:
        c = col.get(aliases.get(g, g))
        if c is not None:
            feats[g] = load[c].copy()
    return feats


def morgan_fingerprints(smiles: Mapping[str, str], radius: int = 4,
                        n_bits: int = 1024) -> dict[str, np.ndarray]:
    """Morgan fingerprints {drug: (n_bits,) float32} from {drug: SMILES}. Needs RDKit."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = {}
    for name, smi in smiles.items():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"invalid SMILES for {name}: {smi}")
        out[name] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    return out
