"""GAIN: Generalizable Additive Interaction Network for perturbation prediction.

Prediction structure:
    Δ̂({g})   = s(g)
    Δ̂({a,b}) = s(a) + s(b) + r(a,b)

where s(g) is a HYBRID single-gene predictor:
    s(g) = Δ(g)_measured          if g was seen as a single in training
    s(g) = single_head( h_g )     otherwise (graph-encoded, inductive)

and r(a,b) = inter_head( h_a + h_b )  is the symmetric interaction residual.

Loss = MSE(Δ̂, Δ_pseudobulk)
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Architecture
# --------------------------------------------------------------------------- #

class GraphEncoder(nn.Module):
    """L-layer R-GCN (relational GCN).

    h^(l+1) = ReLU( W_self h^(l)  +  Σ_r W_nbr[r] (adj_r @ h^(l))  +  b )
    """

    def __init__(self, in_dim: int, hidden: int = 256, L: int = 2,
                 n_relations: int = 4, dropout: float = 0.0):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU()
        )
        self.W_self = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(L)])
        self.W_nbr  = nn.ModuleList([
            nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(n_relations)])
            for _ in range(L)
        ])
        self.bias   = nn.ParameterList([nn.Parameter(torch.zeros(hidden)) for _ in range(L)])
        self.drop   = nn.Dropout(dropout)
        self.L = L

    def forward(self, x: torch.Tensor, adj_list: list[torch.Tensor]) -> torch.Tensor:
        h = self.input_proj(x)
        for l in range(self.L):
            agg = sum(
                (self.W_nbr[l][r](adj_list[r] @ h) for r in range(len(adj_list))),
                torch.zeros_like(h)
            )
            h = torch.relu(self.W_self[l](h) + agg + self.bias[l])
            h = self.drop(h)
        return h


class VAEBottleneck(nn.Module):
    """VAE bottleneck: hidden → (μ, log_σ²) → z → hidden.

    During training (self.training=True):  z = μ + σ·ε,  ε ~ N(0,I)
    During inference (self.training=False): z = μ  (deterministic, best estimate)

    Returns (h_z, kl) where kl = KL(q(z|h) ‖ N(0,I)) for the given h.
    """

    def __init__(self, hidden: int, latent_dim: int):
        super().__init__()
        self.mu_head     = nn.Linear(hidden, latent_dim)
        self.logvar_head = nn.Linear(hidden, latent_dim)
        self.dec         = nn.Linear(latent_dim, hidden)

    def forward(self, h: torch.Tensor):
        mu     = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(-10.0, 10.0)
        if self.training:
            z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        else:
            z = mu
        h_z = self.dec(z)
        kl  = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum()
        return h_z, kl


class GAIN(nn.Module):
    """Generalizable Additive Interaction Network.

    Optional VAE bottleneck on the single_head pathway (use_vae=True):
        H[g] → single_hidden → VAEBottleneck → single_out → Δ
    KL term is accumulated in self._kl_accum during training forward passes.
    Call reset_kl() before each training step; add vae_beta * _kl_accum to loss.
    """

    def __init__(self, in_dim: int, G: int, hidden: int = 256,
                 L: int = 2, n_relations: int = 4, dropout: float = 0.0,
                 use_vae: bool = False, vae_latent_dim: int = 64,
                 inter_hidden: int | None = None, inter_dropout: float = 0.0):
        super().__init__()
        self.use_vae     = use_vae
        self._kl_accum   = None   # reset each training step
        self.encoder     = GraphEncoder(in_dim, hidden, L, n_relations, dropout)
        inter_hidden     = hidden if inter_hidden is None else inter_hidden
        self.inter_head  = nn.Sequential(
            nn.Linear(hidden * 2, inter_hidden), nn.ReLU(),
            nn.Dropout(inter_dropout),
            nn.Linear(inter_hidden, G),
        )
        nn.init.zeros_(self.inter_head[-1].weight)
        nn.init.zeros_(self.inter_head[-1].bias)

        if use_vae:
            self.single_hidden = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU())
            self.vae            = VAEBottleneck(hidden, vae_latent_dim)
            self.single_out     = nn.Linear(hidden, G)
            self.single_head    = None
        else:
            self.single_head    = nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, G)
            )
            self.single_hidden  = None
            self.vae            = None
            self.single_out     = None

    def reset_kl(self):
        """Reset accumulated KL; call once before each training forward."""
        self._kl_accum = None

    def encode(self, x: torch.Tensor, adj_list: list[torch.Tensor]) -> torch.Tensor:
        return self.encoder(x, adj_list)

    def forward_single(self, H: torch.Tensor, g_idx: int) -> torch.Tensor:
        if self.use_vae:
            h      = self.single_hidden(H[g_idx])
            h_z, kl = self.vae(h)
            if self.training:
                self._kl_accum = kl if self._kl_accum is None else self._kl_accum + kl
            return self.single_out(h_z)
        return self.single_head(H[g_idx])

    def forward_inter(self, H: torch.Tensor, a_idx: int, b_idx: int) -> torch.Tensor:
        ha, hb = H[a_idx], H[b_idx]
        return self.inter_head(torch.cat([ha + hb, ha * hb], dim=-1))

    def forward_combo(self, H: torch.Tensor, a_idx: int, b_idx: int) -> torch.Tensor:
        return (self.forward_single(H, a_idx)
                + self.forward_single(H, b_idx)
                + self.forward_inter(H, a_idx, b_idx))


# --------------------------------------------------------------------------- #
# Loss functions
# --------------------------------------------------------------------------- #

def _pearson_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    pred_c = pred - pred.mean()
    true_c = true - true.mean()
    denom  = pred_c.norm() * true_c.norm()
    return 1.0 - (pred_c * true_c).sum() / denom.clamp(min=1e-8)


def _cosine_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    denom = pred.norm() * true.norm()
    return 1.0 - (pred * true).sum() / denom.clamp(min=1e-8)


def _compute_loss(pred: torch.Tensor, true: torch.Tensor,
                   loss_type: str, alpha: float = 0.5) -> torch.Tensor:
    if loss_type == "mse":
        return torch.mean((pred - true) ** 2)
    if loss_type == "pearson":
        return _pearson_loss(pred, true)
    if loss_type == "cosine":
        return _cosine_loss(pred, true)
    if loss_type == "pearson+mse":
        # alpha * pearson + (1-alpha) * mse
        return alpha * _pearson_loss(pred, true) + (1 - alpha) * torch.mean((pred - true) ** 2)
    raise ValueError(f"未知 loss_type: {loss_type!r}，可选: mse / pearson / cosine / pearson+mse")


# --------------------------------------------------------------------------- #
# Training + inference
# --------------------------------------------------------------------------- #

def train_and_predict(ds, train_idx: list[int], test_idx: list[int],
                      node_features: dict[str, np.ndarray],
                      adj_list: list[np.ndarray],
                      device: str = "cpu",
                      epochs: int = 200,
                      lr: float = 1e-3,
                      seed: int = 0,
                      hidden: int = 256,
                      L: int = 2,
                      dropout: float = 0.0,
                      weight_decay: float = 1e-4,
                      pert_genes: list[str] | None = None,
                      loss_type: str = "mse",
                      loss_alpha: float = 0.5,
                      use_vae: bool = False,
                      vae_latent_dim: int = 64,
                      vae_beta: float = 1e-3,
                      seen_delta_idx: list[int] | None = None,
                      detach_encoder_for_inter: bool = False,
                      inter_hidden: int | None = None,
                      inter_dropout: float = 0.0,
                      inter_weight_decay: float | None = None,
                      pretrain_ds=None,
                      pretrain_node_features: dict[str, np.ndarray] | None = None,
                      pretrain_epochs: int = 50,
                      pretrain_lr: float = 1e-3,
                      ) -> dict[str, np.ndarray]:
    """Train GAIN and return {pid: predicted_Δ} for all test perturbations.

    loss_type:  "mse" | "pearson" | "cosine" | "pearson+mse"
    loss_alpha: weight on pearson when loss_type="pearson+mse"
                loss = alpha*pearson + (1-alpha)*mse

    use_vae:       add VAE bottleneck on single_head (β-VAE style regularisation)
    vae_latent_dim: latent dimension of the VAE bottleneck
    vae_beta:      KL weight; total_loss = recon_loss + vae_beta * KL

    inter_hidden:      bottleneck width of inter_head's hidden layer (defaults
                       to `hidden`, i.e. the encoder's width); set smaller to
                       shrink inter_head's capacity independent of the encoder.
    inter_dropout:     dropout applied inside inter_head only.
    inter_weight_decay: if set, inter_head's parameters use this weight_decay
                       (separate Adam param group) instead of the shared
                       `weight_decay` used by the encoder/single_head.

    pretrain_ds:            K562 PerturbDataset (same gene panel as ds); if provided,
                            single_head is pretrained on K562 singles before Norman finetune.
    pretrain_node_features: {gene: embedding} for K562 pert genes not in node_features.
    pretrain_epochs:        epochs for K562 pretrain phase (batch gradient per epoch).
    pretrain_lr:            learning rate for pretrain optimizer.

    Hybrid single-gene prediction:
      s(g) = Δ(g)_measured    if g in seen_delta_idx  (exact, no gradient)
      s(g) = single_head(h_g) otherwise               (graph-inductive)

    detach_encoder_for_inter: if True, the shared encoder only receives
      gradient from single-sample training steps; combo-sample steps detach
      H before forward_inter, so the interaction loss updates inter_head
      only and cannot perturb the encoder (or single_head, via the seen-gene
      bypass path which is already gradient-free). Default False preserves
      the original shared-gradient behaviour used by other pipelines.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    all_genes = list(pert_genes) if pert_genes is not None else sorted(
        {g for p in ds.perts for g in p.genes})
    g2n = {g: i for i, g in enumerate(all_genes)}
    N = len(all_genes)
    G = len(ds.genes)
    in_dim = len(next(iter(node_features.values())))

    # node feature tensor (Norman pert genes)
    X_np = np.zeros((N, in_dim), np.float32)
    for g, i in g2n.items():
        v = node_features.get(g)
        if v is not None:
            X_np[i] = v

    # ----- K562 pretrain: extend node set with K562-only pert genes -----
    pretrain_g_idx: list[int] = []       # per-sample gene node indices
    pretrain_delta_mat: torch.Tensor | None = None
    N_norman = N   # node count before K562 extension (= size of adj matrices)

    if pretrain_ds is not None:
        assert np.array_equal(ds.genes, pretrain_ds.genes), (
            f"pretrain_ds gene panel ({len(pretrain_ds.genes)}) must match ds ({len(ds.genes)})"
        )
        k562_only = [g for p in pretrain_ds.perts if not p.is_combo
                     for g in p.genes if g not in g2n]
        k562_only = sorted(set(k562_only))

        if k562_only:
            X_np_ext = np.zeros((N + len(k562_only), in_dim), np.float32)
            X_np_ext[:N] = X_np
            for g in k562_only:
                idx = len(g2n)
                g2n[g] = idx
                v = (pretrain_node_features or {}).get(g)
                if v is not None:
                    X_np_ext[idx] = v
            X_np = X_np_ext
            N = len(g2n)

        # Collect pretrain targets as a single matrix for batch training
        delta_rows: list[np.ndarray] = []
        for i, p in enumerate(pretrain_ds.perts):
            if not p.is_combo:
                na = g2n.get(p.genes[0])
                if na is not None:
                    pretrain_g_idx.append(na)
                    delta_rows.append(pretrain_ds.delta[i])
        if delta_rows:
            pretrain_delta_mat = torch.tensor(
                np.stack(delta_rows), dtype=torch.float32).to(device)
        print(f"  预训练: {len(pretrain_g_idx)} 条 K562 单基因（{len(k562_only)} 个新基因节点）")

    X     = torch.tensor(X_np).to(device)

    # Adj matrices: pad rows/cols for K562-only nodes (they have no edges)
    adj_t_base = [torch.tensor(a, dtype=torch.float32).to(device) for a in adj_list]
    if N > N_norman and adj_list:
        adj_t = []
        for a in adj_t_base:
            a_pad = torch.zeros(N, N, device=device)
            a_pad[:N_norman, :N_norman] = a
            adj_t.append(a_pad)
    else:
        adj_t = adj_t_base

    model = GAIN(in_dim, G, hidden=hidden, L=L,
                 n_relations=len(adj_list), dropout=dropout,
                 use_vae=use_vae, vae_latent_dim=vae_latent_dim,
                 inter_hidden=inter_hidden, inter_dropout=inter_dropout).to(device)

    try:
        from tqdm.auto import tqdm as _tqdm_cls
        _tqdm = _tqdm_cls
    except ImportError:
        _tqdm = None

    # ----- Pretrain loop: batch MSE on K562 singles -----
    if pretrain_g_idx and pretrain_delta_mat is not None:
        pretrain_opt = torch.optim.Adam(
            model.parameters(), lr=pretrain_lr, weight_decay=weight_decay)
        g_idx_t = torch.tensor(pretrain_g_idx, dtype=torch.long, device=device)
        ep_pre = (_tqdm(range(pretrain_epochs), desc="Pretrain K562", unit="ep")
                  if _tqdm else range(pretrain_epochs))
        for ep in ep_pre:
            model.train()
            H = model.encode(X, adj_t)
            if model.use_vae:
                model.reset_kl()
                h_b = model.single_hidden(H[g_idx_t])
                h_z, kl = model.vae(h_b)
                dhat = model.single_out(h_z)
                kl_term = vae_beta * kl
            else:
                dhat = model.single_head(H[g_idx_t])   # (n_k562, G)
                kl_term = 0.0
            loss = torch.mean((dhat - pretrain_delta_mat) ** 2) + kl_term
            pretrain_opt.zero_grad()
            loss.backward()
            pretrain_opt.step()
            if _tqdm and ep_pre is not None:
                ep_pre.set_postfix(loss=f"{loss.item():.6f}")

    # Fresh optimizer for Norman fine-tuning
    if inter_weight_decay is not None:
        inter_ids = {id(p) for p in model.inter_head.parameters()}
        other_params = [p for p in model.parameters() if id(p) not in inter_ids]
        opt = torch.optim.Adam([
            {"params": other_params, "weight_decay": weight_decay},
            {"params": list(model.inter_head.parameters()), "weight_decay": inter_weight_decay},
        ], lr=lr)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # seen_gene_delta: Norman-measured Δ used at inference to bypass single_head.
    _seen_src = seen_delta_idx if seen_delta_idx is not None else train_idx
    seen_gene_delta: dict[str, torch.Tensor] = {}
    for i in _seen_src:
        p = ds.perts[i]
        if not p.is_combo:
            seen_gene_delta[p.genes[0]] = torch.tensor(
                ds.delta[i], dtype=torch.float32).to(device)

    # pid -> pseudobulk Δ target
    pid2delta: dict[str, torch.Tensor] = {
        ds.perts[i].pid: torch.tensor(ds.delta[i], dtype=torch.float32).to(device)
        for i in train_idx
    }

    def _s(H: torch.Tensor, gene: str) -> torch.Tensor:
        """Hybrid s(g): measured if seen, graph-encoded if unseen."""
        if gene in seen_gene_delta:
            return seen_gene_delta[gene]
        idx = g2n.get(gene)
        if idx is None:
            return torch.zeros(G, dtype=torch.float32, device=device)
        return model.forward_single(H, idx)

    # Training data:
    # - all singles: train single_head on measured Δ (gives it a real supervision signal
    #   so it generalizes to unseen genes at inference)
    # - all combos: train inter_head; seen genes contribute via constant seen_gene_delta
    train_data: list[tuple] = []
    for i in train_idx:
        p = ds.perts[i]
        if p.pid not in pid2delta:
            continue
        if p.is_combo:
            na, nb = g2n.get(p.genes[0]), g2n.get(p.genes[1])
            if na is not None and nb is not None:
                train_data.append(("combo", p.pid, p.genes[0], p.genes[1], na, nb))
        else:
            na = g2n.get(p.genes[0])
            if na is not None:
                train_data.append(("single", p.pid, p.genes[0], None, na, None))

    n_combo  = sum(1 for t in train_data if t[0] == "combo")
    n_single = sum(1 for t in train_data if t[0] == "single")
    print(f"  训练样本: {n_combo} combo + {n_single} single  |  "
          f"推理时 {len(seen_gene_delta)} 个seen基因直接用测量值")

    if not train_data:
        return {ds.perts[i].pid: np.zeros(G, np.float32) for i in test_idx}

    try:
        from tqdm.auto import tqdm
        _tqdm = tqdm
    except ImportError:
        _tqdm = None

    order   = list(range(len(train_data)))
    ep_iter = _tqdm(range(epochs), desc="GAIN training", unit="ep") if _tqdm else range(epochs)

    for ep in ep_iter:
        rng.shuffle(order)
        ep_loss = 0.0
        for j in order:
            entry = train_data[j]
            kind, pid = entry[0], entry[1]

            if use_vae:
                model.reset_kl()

            H = model.encode(X, adj_t)

            if kind == "single":
                _, _, gene, _, na, _ = entry
                delta_hat = model.forward_single(H, na)
            else:
                _, _, gene_a, gene_b, na, nb = entry
                H_inter = H.detach() if detach_encoder_for_inter else H
                delta_hat = _s(H_inter, gene_a) + _s(H_inter, gene_b) + model.forward_inter(H_inter, na, nb)

            loss = _compute_loss(delta_hat, pid2delta[pid], loss_type, loss_alpha)
            if use_vae and model._kl_accum is not None:
                loss = loss + vae_beta * model._kl_accum

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()

        if _tqdm and ep_iter is not None:
            ep_iter.set_postfix(loss=f"{ep_loss / len(train_data):.6f}")

    # inference
    model.eval()
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        H = model.encode(X, adj_t)
        for i in test_idx:
            p = ds.perts[i]
            if p.is_combo:
                na, nb = g2n.get(p.genes[0]), g2n.get(p.genes[1])
                if na is not None and nb is not None:
                    delta_hat = _s(H, p.genes[0]) + _s(H, p.genes[1]) + model.forward_inter(H, na, nb)
                    out[p.pid] = delta_hat.cpu().numpy()
                else:
                    out[p.pid] = np.zeros(G, np.float32)
            else:
                out[p.pid] = _s(H, p.genes[0]).cpu().numpy()
    return out
