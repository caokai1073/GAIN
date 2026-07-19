"""Gene-gene graph construction for GAIN.

Up to four complementary edge types, all outcome-agnostic (no test perturbation signal):

  1. co-expression   |Pearson r| between perturbable genes in control cells
  2. GO/Reactome     Jaccard overlap of pathway annotation sets
  3. GenePT neighbors cosine similarity of LLM embeddings, top-k per gene
                     (omitted when node features already contain GenePT embeddings)
  4. NicheNet GRN    directed TF→target regulatory edges from NicheNet gr_network
                     (omitted when grn_df is None)

Each edge type is independently row-normalized.
The R-GCN encoder learns a separate W_nbr per relation, so no manual weights needed.
Self-loops are excluded here; the GCN encoder adds them via a separate W_self term.
"""
from __future__ import annotations
import numpy as np


# --------------------------------------------------------------------------- #
# Per-source adjacency builders
# --------------------------------------------------------------------------- #

def _coexpr_matrix(pert_genes: list[str], X_ctrl: np.ndarray,
                   gene2col: dict[str, int]) -> np.ndarray:
    """Absolute Pearson correlation matrix among perturbable genes in control cells.

    Vectorized: builds (N, M) z-scored expression matrix then computes (N, N) gram.
    """
    N = len(pert_genes)
    M = X_ctrl.shape[0]
    vecs = np.zeros((N, M), np.float32)
    for i, g in enumerate(pert_genes):
        col = gene2col.get(g) if g in gene2col else gene2col.get(g.upper())
        if col is not None:
            v = X_ctrl[:, col].astype(np.float32)
            s = v.std()
            if s > 1e-9:
                vecs[i] = (v - v.mean()) / s
    W = np.abs((vecs @ vecs.T) / M).astype(np.float32)
    np.fill_diagonal(W, 0.0)
    return W


def _pathway_matrix(pert_genes: list[str], store) -> np.ndarray:
    """Jaccard similarity of GO/Reactome pathway sets between gene pairs."""
    N = len(pert_genes)
    pw = [store.pathways(g) for g in pert_genes]
    W = np.zeros((N, N), np.float32)
    for i in range(N):
        for j in range(i + 1, N):
            u = len(pw[i] | pw[j])
            if u > 0:
                w = len(pw[i] & pw[j]) / u
                W[i, j] = W[j, i] = w
    return W


def _genept_matrix(pert_genes: list[str], genept: dict[str, np.ndarray],
                   top_k: int = 10) -> np.ndarray:
    """Cosine similarity of GenePT embeddings, clipped to non-negative, top-k per gene."""
    N = len(pert_genes)
    gp_dim = next((len(v) for v in genept.values()), None)
    if gp_dim is None:
        return np.zeros((N, N), np.float32)

    embs = np.zeros((N, gp_dim), np.float32)
    has_emb = np.zeros(N, bool)
    for i, g in enumerate(pert_genes):
        v = genept.get(g)
        if v is not None:
            n = np.linalg.norm(v)
            embs[i] = v / (n + 1e-9)
            has_emb[i] = True

    S = np.clip(embs @ embs.T, 0, 1).astype(np.float32)  # (N, N) cosine similarities
    np.fill_diagonal(S, 0.0)

    # sparse top-k: keep only the top_k highest-similarity neighbours per gene
    W = np.zeros((N, N), np.float32)
    for i in range(N):
        if not has_emb[i]:
            continue
        top = np.argsort(S[i])[-top_k:]
        W[i, top] = S[i, top]

    return np.maximum(W, W.T)  # symmetrize


# --------------------------------------------------------------------------- #
# Combined adjacency
# --------------------------------------------------------------------------- #

def _row_norm(W: np.ndarray) -> np.ndarray:
    """Row-normalize W so each row sums to 1 (rows with all-zero stay zero)."""
    np.fill_diagonal(W, 0.0)
    row_sum = W.sum(1, keepdims=True)
    row_sum[row_sum < 1e-9] = 1.0
    return (W / row_sum).astype(np.float32)


def _grn_matrix(pert_genes: list[str], grn_df) -> np.ndarray:
    """Directed NicheNet gene regulatory network: regulator → target.

    W[i, j] > 0 means gene j regulates gene i.
    Row i aggregates information from gene i's upstream regulators.
    """
    import pandas as pd
    gene2idx = {g: i for i, g in enumerate(pert_genes)}
    N = len(pert_genes)

    sub = grn_df[grn_df["from"].isin(gene2idx) & grn_df["to"].isin(gene2idx)]
    sub = sub[["from", "to"]].drop_duplicates()

    W = np.zeros((N, N), np.float32)
    src_idx = sub["from"].map(gene2idx).values
    tgt_idx = sub["to"].map(gene2idx).values
    mask = src_idx != tgt_idx
    W[tgt_idx[mask], src_idx[mask]] = 1.0
    np.fill_diagonal(W, 0.0)
    return W


# relation index constants for readability
REL_COEXPR  = 0
REL_PATHWAY = 1
REL_GENEPT  = 2   # only present when feat_mode="pca"
REL_GRN     = 3   # only present when grn_df is not None
RELATION_NAMES = ["coexpr", "pathway", "genept", "grn"]


def build_adjacency_list(pert_genes: list[str],
                         store,
                         X_ctrl: np.ndarray,
                         gene2col: dict[str, int],
                         genept: dict[str, np.ndarray] | None = None,
                         genept_top_k: int = 10,
                         grn_df=None) -> list[np.ndarray]:
    """Build one row-normalized (N, N) adjacency per edge type for R-GCN.

    Returns a list of 2–4 row-normalized (N, N) adjacency matrices (in order):
        [0] co-expression  — |Pearson r| in control cells          (always)
        [1] GO/Reactome    — Jaccard pathway overlap               (always)
        [2] GenePT         — cosine similarity top-k               (if genept is not None)
        [?] NicheNet GRN   — directed TF→target regulatory edges   (if grn_df is not None)

    Each matrix is independently row-normalized. The R-GCN GraphEncoder learns a
    separate W_nbr for each relation, so no manual combination weights are needed.

    Args:
        pert_genes:   ordered list of all perturbable gene symbols (nodes)
        store:        MechanismEvidenceStore (GO/Reactome)
        X_ctrl:       (n_ctrl_cells, n_full_genes) log-normalized control matrix
        gene2col:     gene symbol -> column index in X_ctrl
        genept:       gene -> LLM embedding (optional)
        genept_top_k: top-k neighbours per gene for GenePT edges
        grn_df:       DataFrame with 'from'/'to' columns from NicheNet gr_network (optional)
    """
    adjs = []
    names = []

    print("  co-expression edges ...", flush=True)
    adjs.append(_row_norm(_coexpr_matrix(pert_genes, X_ctrl, gene2col)))
    names.append("coexpr")

    print("  GO/Reactome pathway edges ...", flush=True)
    adjs.append(_row_norm(_pathway_matrix(pert_genes, store)))
    names.append("pathway")

    if genept is not None:
        print("  GenePT cosine-similarity edges ...", flush=True)
        adjs.append(_row_norm(_genept_matrix(pert_genes, genept, genept_top_k)))
        names.append("genept")

    if grn_df is not None:
        print("  NicheNet GRN regulatory edges ...", flush=True)
        adjs.append(_row_norm(_grn_matrix(pert_genes, grn_df)))
        names.append("grn")

    for name, adj in zip(names, adjs):
        n_edges = int((adj > 0).sum())
        isolated = int(((adj > 0).sum(1) == 0).sum())
        print(f"    [{name}] {n_edges} directed edges, "
              f"mean degree {n_edges / len(pert_genes):.1f}, "
              f"isolated {isolated}", flush=True)

    return adjs


def edge_stats(adj_list: list[np.ndarray],
               names: list[str] | None = None) -> dict:
    """Diagnostic summary across all relation types."""
    if names is None:
        names = RELATION_NAMES
    stats = {}
    for name, adj in zip(names, adj_list):
        degrees = (adj > 0).sum(1)
        stats[name] = {
            "n_edges": int((adj > 0).sum()),
            "mean_degree": float(degrees.mean()),
            "isolated": int((degrees == 0).sum()),
        }
    return stats
