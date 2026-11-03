"""GAIN network: a shared perturbation encoder, a single-perturbation head and an
interaction head.

For perturbations A and B with features x_A and x_B, the encoder gives h_A = f(x_A) and
h_B = f(x_B). The single-perturbation head predicts the projected response to one
perturbation, s(h_p), and the interaction head predicts how a combination deviates from
the sum of its two single-perturbation responses,

    r(A, B) = g([h_A + h_B || h_A * h_B]),

which is symmetric in A and B. The last layer of g is initialized to zero, so training
starts from the additive prediction.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Input projection followed by `n_layers` fully connected layers."""

    def __init__(self, in_dim: int, hidden: int = 256, n_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for layer in self.layers:
            h = self.drop(torch.relu(layer(h)))
        return h


class GAINNetwork(nn.Module):
    """Encoder f, single-perturbation head s and interaction head g.

    All outputs live in the d-dimensional response subspace (see `ResponseBasis`).
    """

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256, n_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.encoder = Encoder(in_dim, hidden, n_layers, dropout)
        self.single_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))
        self.interaction_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))
        nn.init.zeros_(self.interaction_head[-1].weight)
        nn.init.zeros_(self.interaction_head[-1].bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def single(self, h: torch.Tensor) -> torch.Tensor:
        return self.single_head(h)

    def interaction(self, h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        return self.interaction_head(torch.cat([h_a + h_b, h_a * h_b], dim=-1))
