"""Gene node feature construction for GAIN.

PCA features: fit TruncatedSVD on all control cells (full gene matrix, ~33k genes).
Each gene g gets a feature vector = its loading across the top-k PCs.
Inner product of two genes' feature vectors ≈ their Pearson co-expression.

More stable than random-cell subsampling (prior approach):
  - Uses all 11k control cells, not 200
  - Deterministic (no random seed sensitivity)
  - Well-defined dimension regardless of cell count
"""
from __future__ import annotations
import pickle
import numpy as np
import scipy.sparse as sp
from pathlib import Path


def load_control_matrix(h5ad_path: str) -> tuple[np.ndarray, dict[str, int]]:
    """Load and log-normalize control cell expression from the FULL gene matrix.

    Returns:
        X_ctrl: (n_ctrl_cells, n_genes) float32, log-normalized
        gene2col: gene symbol -> column index
    """
    import anndata as ad
    a = ad.read_h5ad(h5ad_path)
    gene2col = {g: i for i, g in enumerate(a.var_names)}

    ctrl_mask = (a.obs["perturbation"].astype(str) == "control").values

    X = a.X
    if sp.issparse(X):
        X = X.tocsr().astype(np.float32)
        X_ctrl = X[ctrl_mask]
        libs = np.asarray(X_ctrl.sum(1)).ravel()
        libs[libs == 0] = 1.0
        X_ctrl = X_ctrl.multiply(1e4 / libs[:, None])
        X_ctrl.data = np.log1p(X_ctrl.data)
        X_ctrl = X_ctrl.toarray()
    else:
        X = X.astype(np.float32)
        X_ctrl = X[ctrl_mask]
        libs = X_ctrl.sum(1, keepdims=True)
        libs[libs == 0] = 1.0
        X_ctrl = np.log1p(X_ctrl / libs * 1e4)

    return X_ctrl.astype(np.float32), gene2col


def build_pca_features(X_ctrl: np.ndarray, gene2col: dict[str, int],
                       pert_genes: list[str], n_components: int = 128,
                       seed: int = 0) -> dict[str, np.ndarray]:
    """Fit TruncatedSVD on (n_ctrl_cells, n_genes) and return per-gene loading vectors.

    components_ shape: (n_components, n_genes)
    Gene g's feature = components_[:, g_col], L2-normalized to unit norm.
    dot(feat_g, feat_h) ≈ Pearson(g, h) in control cells.

    Coverage: ~100% of all genes in the full gene matrix.
    """
    from sklearn.decomposition import TruncatedSVD

    X = X_ctrl - X_ctrl.mean(0, keepdims=True)  # center genes for PCA

    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    svd.fit(X)

    # gene_loadings[i] = gene i's projection pattern across PCs
    gene_loadings = svd.components_.T.astype(np.float32)  # (n_genes, n_components)
    norms = np.linalg.norm(gene_loadings, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    gene_loadings /= norms

    # 旧版 HGNC 符号 → 当前符号（scPerturb 扰动标签用的是实验时的旧名）
    ALIAS = {"C19orf26": "CBARP", "C3orf72": "FOXL2NB"}

    feats: dict[str, np.ndarray] = {}
    for g in pert_genes:
        lookup = ALIAS.get(g, g)
        col = gene2col.get(lookup) if lookup in gene2col else gene2col.get(lookup.upper())
        if col is not None:
            feats[g] = gene_loadings[col].copy()
    return feats


def load_genept(pkl_path: str | Path) -> dict[str, np.ndarray]:
    """Load GenePT LLM embeddings (gene -> 1536-d float32)."""
    data = pickle.loads(Path(pkl_path).read_bytes())
    return {g: np.asarray(v, np.float32) for g, v in data.items()}


def build_genept_features(genept: dict[str, np.ndarray],
                          pert_genes: list[str]) -> dict[str, np.ndarray]:
    """L2-normalize GenePT embeddings and return per-gene feature vectors.

    GenePT embeddings are 1536-d float32 (GPT-4 text embedding of gene function).
    Coverage depends on whether the gene symbol appears in GenePT's vocabulary.
    """
    feats: dict[str, np.ndarray] = {}
    for g in pert_genes:
        v = genept.get(g)
        if v is not None:
            v = np.asarray(v, np.float32)
            n = np.linalg.norm(v)
            feats[g] = v / (n + 1e-9)
    return feats


def build_node_features(h5ad_path: str, pert_genes: list[str],
                        genept_pkl: str | Path | None = None,
                        n_pca: int = 128, seed: int = 0,
                        feat_mode: str = "pca",
                        ) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int], int]:
    """Build node features and return supporting data for graph construction.

    feat_mode:
        "pca"    — TruncatedSVD loadings on control cells (128-d, default)
        "genept" — L2-normalized GenePT LLM embeddings (1536-d); requires genept_pkl
        "concat" — PCA ++ GenePT concatenated (128+1536 = 1664-d); requires genept_pkl

    X_ctrl / gene2col are always computed (needed for co-expression graph edges
    regardless of feat_mode).

    Returns:
        feats:    gene -> (feat_dim,) float32 node features
        X_ctrl:   (n_ctrl_cells, n_genes) log-normalized control matrix
        gene2col: gene -> column index in X_ctrl
        feat_dim: feature vector dimension
    """
    print("Loading control cell matrix ...", flush=True)
    X_ctrl, gene2col = load_control_matrix(h5ad_path)
    print(f"  control cells: {X_ctrl.shape[0]}, genes: {X_ctrl.shape[1]}", flush=True)

    # ---- PCA features ----
    pca_feats: dict[str, np.ndarray] = {}
    if feat_mode in ("pca", "concat"):
        print(f"Fitting PCA (n_components={n_pca}) ...", flush=True)
        pca_feats = build_pca_features(X_ctrl, gene2col, pert_genes, n_components=n_pca, seed=seed)
        print(f"  PCA feature coverage: {len(pca_feats)}/{len(pert_genes)}", flush=True)

    # ---- GenePT features ----
    gpt_feats: dict[str, np.ndarray] = {}
    if feat_mode in ("genept", "concat"):
        if genept_pkl is None:
            raise ValueError("feat_mode='genept'/'concat' requires genept_pkl")
        genept = load_genept(genept_pkl)
        gpt_feats = build_genept_features(genept, pert_genes)
        print(f"  GenePT feature coverage: {len(gpt_feats)}/{len(pert_genes)}", flush=True)

    # ---- Combine ----
    if feat_mode == "pca":
        feats = pca_feats
        feat_dim = n_pca
    elif feat_mode == "genept":
        feats = gpt_feats
        feat_dim = len(next(iter(gpt_feats.values()))) if gpt_feats else 1536
    else:  # concat
        genes_both = set(pca_feats) & set(gpt_feats)
        feats = {g: np.concatenate([pca_feats[g], gpt_feats[g]]) for g in genes_both}
        feat_dim = n_pca + (len(next(iter(gpt_feats.values()))) if gpt_feats else 1536)
        print(f"  concat coverage (both): {len(feats)}/{len(pert_genes)}", flush=True)

    print(f"节点特征模式: {feat_mode}, 维度: {feat_dim}", flush=True)
    return feats, X_ctrl, gene2col, feat_dim


def build_joint_pca_features(
    norman_h5ad: str,
    k562_h5ad: str,
    pert_genes: list[str],
    n_pca: int = 128,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int], int, list[str]]:
    """Joint PCA node features from Norman + Replogle K562 control cells.

    Both datasets are K562 cells; combining them gives a more stable estimate of
    gene co-expression structure, especially for shared genes.  K562 cells are
    restricted to the intersection of both gene panels before concatenation, so
    the PCA captures genuine shared variation rather than dataset-specific genes.

    Sign flip for K562 CRISPRi is NOT applied here — control cells have the same
    baseline regardless of perturbation direction.

    Returns:
        feats:        gene -> (n_pca,) float32 node features (shared genes only)
        X_ctrl:       (n_norman_ctrl + n_k562_ctrl, n_shared) joint control matrix
        gene2col:     gene -> column index in X_ctrl / shared panel
        feat_dim:     n_pca
        shared_genes: ordered list of shared gene symbols (subset of Norman panel)
    """
    import anndata as ad

    print("Loading Norman control cells ...", flush=True)
    X_n, g2c_n = load_control_matrix(norman_h5ad)
    norman_genes = list(g2c_n.keys())

    print("Loading K562 control cells ...", flush=True)
    a_k = ad.read_h5ad(k562_h5ad)
    k562_gene_set = set(a_k.var_names)
    ctrl_mask_k = (a_k.obs["perturbation"].astype(str) == "control").values
    X_k_full = a_k.X
    if sp.issparse(X_k_full):
        X_k_full = X_k_full.tocsr().astype(np.float32)[ctrl_mask_k]
        libs = np.asarray(X_k_full.sum(1)).ravel(); libs[libs == 0] = 1.0
        X_k_full = X_k_full.multiply(1e4 / libs[:, None])
        X_k_full.data = np.log1p(X_k_full.data)
        X_k_full = X_k_full.toarray()
    else:
        X_k_full = X_k_full.astype(np.float32)[ctrl_mask_k]
        libs = X_k_full.sum(1, keepdims=True); libs[libs == 0] = 1.0
        X_k_full = np.log1p(X_k_full / libs * 1e4)
    k562_gene_idx = {g: i for i, g in enumerate(a_k.var_names)}

    # Shared genes: Norman panel ∩ K562 panel
    shared_genes = [g for g in norman_genes if g in k562_gene_set]
    print(f"  Norman genes: {len(norman_genes)}, K562 genes: {len(k562_gene_set)}, "
          f"shared: {len(shared_genes)}", flush=True)

    n_cols = np.array([g2c_n[g] for g in shared_genes])
    k_cols = np.array([k562_gene_idx[g] for g in shared_genes])

    X_n_shared = X_n[:, n_cols]
    X_k_shared = X_k_full[:, k_cols]
    X_joint = np.vstack([X_n_shared, X_k_shared])
    print(f"  Joint control matrix: {X_joint.shape[0]} cells "
          f"({X_n_shared.shape[0]} Norman + {X_k_shared.shape[0]} K562)", flush=True)

    gene2col = {g: i for i, g in enumerate(shared_genes)}
    print(f"Fitting joint PCA (n_components={n_pca}) ...", flush=True)
    joint_feats = build_pca_features(X_joint, gene2col, pert_genes, n_components=n_pca, seed=seed)
    print(f"  Joint PCA coverage: {len(joint_feats)}/{len(pert_genes)}", flush=True)

    # Norman-only PCA fallback for pert_genes not in K562 (e.g. TF genes absent from
    # the K562 essential screen).  Both PCAs use the same n_pca, so feature vectors
    # are the same dimensionality; the model sees homogeneous 128-d embeddings.
    missing = [g for g in pert_genes if g not in joint_feats]
    if missing:
        print(f"  Falling back to Norman-only PCA for {len(missing)} genes not in K562 ...",
              flush=True)
        norman_feats = build_pca_features(X_n, g2c_n, missing, n_components=n_pca, seed=seed)
        joint_feats.update(norman_feats)
        print(f"  Total coverage after fallback: {len(joint_feats)}/{len(pert_genes)}", flush=True)

    return joint_feats, X_joint, gene2col, n_pca, shared_genes
