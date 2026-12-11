"""GAIN estimator: fit on measured responses, predict responses to combinations.

Perturbations are identified by strings. A single perturbation is a name such as
"KLF1"; a combination joins two names with `sep`, for example "KLF1+CEBPA". The order of
the two names does not matter.

For the combination of A and B, GAIN predicts the projected response

    z_hat(A, B) = z_hat(A) + z_hat(B) + r(A, B),

where z_hat(p) is the measured projected response of p when p is in the training set and
s(h_p) otherwise, and r(A, B) is the interaction term. Predictions are mapped back to gene
space with the response basis.

Each training example is scored in the d-dimensional subspace by comparing its predicted
projected response (s(h_p) for a single p, z_hat(A, B) for a combination) with the
measured one. The default loss, used in the paper for all datasets, is

    loss = alpha * (1 - pearson(pred, target)) + (1 - alpha) * mean((pred - target)^2),

with alpha = 0.5 and the Pearson correlation taken over the d subspace dimensions.
loss="mse" gives the plain mean squared error.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from .basis import ResponseBasis
from .model import GAINNetwork


def split_id(pid: str, sep: str = "+") -> tuple[str, ...]:
    parts = tuple(p.strip() for p in pid.split(sep) if p.strip())
    if len(parts) not in (1, 2):
        raise ValueError(f"expected one or two perturbations in {pid!r}")
    return parts


def _pearson_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - Pearson correlation between two vectors."""
    pred_c = pred - pred.mean()
    target_c = target - target.mean()
    denom = (pred_c.norm() * target_c.norm()).clamp(min=1e-8)
    return 1.0 - (pred_c * target_c).sum() / denom


class GAIN:
    """Generalizable Additive Interaction Network.

    Parameters
    ----------
    n_components : dimension d of the response subspace (capped at n_train - 1).
    hidden, n_layers, dropout : width and depth of the encoder and dropout in the encoder.
    epochs, lr, weight_decay : Adam training settings.
    loss : "pearson+mse" (the paper's setting) or "mse".
    alpha : weight on the Pearson term when loss="pearson+mse".
    batch_size : training examples per gradient step. The paper uses 1.
    sep : separator between the two perturbations of a combination.
    device : "cuda", "cpu" or None (cuda if available).
    seed : random seed for the basis, initialization and example order.
    """

    def __init__(self, n_components: int = 50, hidden: int = 256, n_layers: int = 2,
                 dropout: float = 0.1, epochs: int = 200, lr: float = 1e-3,
                 weight_decay: float = 1e-4, loss: str = "pearson+mse", alpha: float = 0.5,
                 batch_size: int = 1, sep: str = "+",
                 device: str | None = None, seed: int = 0, verbose: bool = True):
        if loss not in ("pearson+mse", "mse"):
            raise ValueError(f"loss must be 'pearson+mse' or 'mse', got {loss!r}")
        self.n_components = n_components
        self.hidden = hidden
        self.n_layers = n_layers
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.loss = loss
        self.alpha = alpha
        self.batch_size = batch_size
        self.sep = sep
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.verbose = verbose

    # ------------------------------------------------------------------ fitting
    def fit(self, perturbations: Sequence[str], responses: np.ndarray,
            features: Mapping[str, np.ndarray]) -> "GAIN":
        """Fit GAIN.

        perturbations : ids of the training perturbations (singles and combinations).
        responses : (n, G) responses in gene space, row i for perturbations[i]; usually the
            log-normalized pseudobulk profile minus the control profile.
        features : feature vector for every single perturbation that appears in training
            or will appear at prediction time.
        """
        responses = np.asarray(responses, dtype=np.float32)
        if len(perturbations) != len(responses):
            raise ValueError("perturbations and responses differ in length")
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)

        self.n_genes_ = responses.shape[1]
        self.basis_ = ResponseBasis(self.n_components, self.seed).fit(responses)
        z = self.basis_.project(responses)

        self.names_ = sorted(features)
        self.name2idx_ = {n: i for i, n in enumerate(self.names_)}
        self.X_ = torch.tensor(np.stack([np.asarray(features[n], np.float32)
                                         for n in self.names_]), device=self.device)

        # measured projected single-perturbation responses, used in place of s(h_p)
        self.measured_ = {}
        examples = []
        for pid, z_i in zip(perturbations, z):
            parts = split_id(pid, self.sep)
            for p in parts:
                if p not in self.name2idx_:
                    raise KeyError(f"no features for perturbation {p!r}")
            if len(parts) == 1:
                self.measured_[parts[0]] = z_i
            examples.append((tuple(self.name2idx_[p] for p in parts), z_i))
        self._set_measured()

        self.net_ = GAINNetwork(self.X_.shape[1], self.basis_.dim, self.hidden,
                                self.n_layers, self.dropout).to(self.device)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        n_single = sum(len(e[0]) == 1 for e in examples)
        if self.verbose:
            print(f"GAIN: {n_single} single + {len(examples) - n_single} combination "
                  f"training responses, subspace d={self.basis_.dim}, device={self.device}")

        order = np.arange(len(examples))
        for ep in range(self.epochs):
            self.net_.train()
            rng.shuffle(order)
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = [examples[j] for j in order[start:start + self.batch_size]]
                loss = torch.stack([self._example_loss(idx, z_t) for idx, z_t in batch]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            if self.verbose and (ep + 1) % max(1, self.epochs // 10) == 0:
                print(f"  epoch {ep + 1}/{self.epochs}  loss {total / len(examples):.6f}")
        return self

    def _single_term(self, idx: int, h: torch.Tensor) -> torch.Tensor:
        """z_hat(p): measured projected response if p is in training, else s(h_p)."""
        if idx in self.measured_idx_:
            return self.measured_z_[idx]
        return self.net_.single(h)

    def _example_loss(self, idx: tuple[int, ...], z_target: np.ndarray) -> torch.Tensor:
        target = torch.tensor(z_target, device=self.device)
        H = self.net_.encode(self.X_[list(idx)])
        if len(idx) == 1:
            pred = self.net_.single(H[0])
        else:
            pred = (self._single_term(idx[0], H[0]) + self._single_term(idx[1], H[1])
                    + self.net_.interaction(H[0], H[1]))
        mse = torch.mean((pred - target) ** 2)
        if self.loss == "mse":
            return mse
        return self.alpha * _pearson_loss(pred, target) + (1 - self.alpha) * mse

    def _set_measured(self) -> None:
        self.measured_idx_ = {self.name2idx_[p] for p in self.measured_}
        self.measured_z_ = torch.zeros(len(self.names_), self.basis_.dim, device=self.device)
        for p, z_p in self.measured_.items():
            self.measured_z_[self.name2idx_[p]] = torch.tensor(z_p, device=self.device)

    # --------------------------------------------------------------- prediction
    @torch.no_grad()
    def predict(self, perturbations: Sequence[str], projected: bool = False) -> np.ndarray:
        """Predict responses (n, G) in gene space, or (n, d) if projected=True.

        A single perturbation in the training set returns its measured response projected
        onto the subspace; other singles are predicted by the single-perturbation head.
        """
        self.net_.eval()
        out = []
        for pid in perturbations:
            parts = split_id(pid, self.sep)
            missing = [p for p in parts if p not in self.name2idx_]
            if missing:
                raise KeyError(f"no features for {missing}; pass them to fit()")
            idx = [self.name2idx_[p] for p in parts]
            H = self.net_.encode(self.X_[idx])
            z = self._single_term(idx[0], H[0])
            if len(idx) == 2:
                z = z + self._single_term(idx[1], H[1]) + self.net_.interaction(H[0], H[1])
            out.append(z.cpu().numpy())
        z = np.stack(out).astype(np.float32)
        return z if projected else self.basis_.reconstruct(z)

    @torch.no_grad()
    def predict_interaction(self, perturbations: Sequence[str]) -> np.ndarray:
        """Interaction term r(A, B) mapped to gene space, for combinations only."""
        self.net_.eval()
        out = []
        for pid in perturbations:
            a, b = split_id(pid, self.sep)
            H = self.net_.encode(self.X_[[self.name2idx_[a], self.name2idx_[b]]])
            out.append(self.net_.interaction(H[0], H[1]).cpu().numpy())
        return self.basis_.reconstruct(np.stack(out))

    # -------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        state = {k: v for k, v in self.__dict__.items()
                 if k not in ("net_", "X_", "measured_idx_", "measured_z_")}
        state["net_state"] = {k: v.cpu() for k, v in self.net_.state_dict().items()}
        state["X"] = self.X_.cpu().numpy()
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "GAIN":
        with open(path, "rb") as f:
            state = pickle.load(f)
        net_state, X = state.pop("net_state"), state.pop("X")
        obj = cls.__new__(cls)
        obj.__dict__.update(state)
        obj.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        obj.X_ = torch.tensor(X, device=obj.device)
        obj.net_ = GAINNetwork(X.shape[1], obj.basis_.dim, obj.hidden, obj.n_layers,
                               obj.dropout).to(obj.device)
        obj.net_.load_state_dict(net_state)
        obj._set_measured()
        return obj
