"""Low-dimensional response subspace.

GAIN predicts responses in a d-dimensional subspace spanned by the top right singular
vectors of the training responses. The basis is fit on ALL training responses, that is,
the single-perturbation responses and the combination responses in the training set.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD


class ResponseBasis:
    """Orthonormal basis V (d x G) from a truncated SVD of the training responses.

    No centering is applied, so a zero response maps to zero in the subspace and back.
    The number of components is capped at n_responses - 1 and at G.
    """

    def __init__(self, n_components: int = 50, seed: int = 0):
        self.n_components = n_components
        self.seed = seed
        self.V: np.ndarray | None = None

    def fit(self, responses: np.ndarray) -> "ResponseBasis":
        n, G = responses.shape
        d = min(self.n_components, n - 1, G)
        if d < 1:
            raise ValueError(f"need at least 2 training responses to fit the basis, got {n}")
        svd = TruncatedSVD(n_components=d, random_state=self.seed)
        svd.fit(np.asarray(responses, dtype=np.float32))
        self.V = svd.components_.astype(np.float32)
        return self

    @property
    def dim(self) -> int:
        return self.V.shape[0]

    def project(self, responses: np.ndarray) -> np.ndarray:
        """Gene space (n x G) -> subspace (n x d): z = delta V^T."""
        return np.asarray(responses, dtype=np.float32) @ self.V.T

    def reconstruct(self, z: np.ndarray) -> np.ndarray:
        """Subspace (n x d) -> gene space (n x G): delta_hat = z V."""
        return np.asarray(z, dtype=np.float32) @ self.V
