"""Data layer.

We work at the level of per-perturbation pseudobulk Δ-expression:
    delta[p] = mean(expr | perturbation p) - mean(expr | control)
over a fixed gene panel.

A `PerturbDataset` holds:
    genes      : (G,) gene symbols (the readout panel)
    perts      : list[Perturbation]  (one row per perturbation condition)
    delta      : (P, G) float32      measured Δ-expression  (the prediction TARGET)

For Phase 0 we provide:
    - load_norman(...)      : real loader (needs scanpy/anndata + downloaded file)
    - make_synthetic(...)   : self-contained generator so the whole pipeline + tests
                              run with NO download and NO heavy deps.

The synthetic generator deliberately builds in:
    - an ADDITIVE component  (singles add up)        -> linear baseline handles this
    - a NON-ADDITIVE component for some pairs         -> only mechanism/kNN can help
    - a mechanism graph (pathway membership) that CARRIES the non-additive signal
      but contains NO measured outcomes — exactly the regime the real experiment probes.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Perturbation:
    """One experimental condition. `genes` has 1 entry (single) or 2 (combination)."""
    pid: str
    genes: tuple[str, ...]

    @property
    def is_combo(self) -> bool:
        return len(self.genes) == 2


@dataclass
class PerturbDataset:
    genes: np.ndarray            # (G,) gene symbols (readout panel)
    perts: list[Perturbation]    # (P,)
    delta: np.ndarray            # (P, G) measured Δ-expression (target)
    # optional mechanism graph used by the mechanism retriever and synthetic generator.
    # gene_pathways: gene_symbol -> set[pathway_id]   (pure prior, NO outcomes)
    gene_pathways: dict | None = None
    # free-form metadata; synthetic generator stores {'nonadditive_pids': set[str]}
    # for stratified evaluation (real data: derive from a genetic-interaction test).
    meta: dict | None = None
    # optional CELL-LEVEL samples for distributional metrics (E-distance / Wasserstein).
    # cells[pid] -> (n_i, G) log-expression; control_cells -> (n_c, G). None at pseudobulk level.
    cells: dict | None = None
    control_cells: np.ndarray | None = None

    def __post_init__(self):
        assert self.delta.shape == (len(self.perts), len(self.genes))

    def pid_index(self) -> dict[str, int]:
        return {p.pid: i for i, p in enumerate(self.perts)}

    def singles(self) -> list[Perturbation]:
        return [p for p in self.perts if not p.is_combo]

    def combos(self) -> list[Perturbation]:
        return [p for p in self.perts if p.is_combo]


# --------------------------------------------------------------------------- #
# Synthetic generator (no downloads) — used by tests/smoke and quick iteration.
# --------------------------------------------------------------------------- #
def make_synthetic(
    n_genes: int = 200,
    n_singles: int = 40,
    n_combos: int = 120,
    n_pathways: int = 12,
    frac_nonadditive: float = 0.5,
    noise: float = 0.05,
    seed: int = 0,
) -> PerturbDataset:
    """Build a Norman-like dataset with a known additive + non-additive decomposition.

    Single-gene effect vectors are random but sparse. A combination's Δ is
        Δ(A,B) = Δ(A) + Δ(B)                       (additive part)
                 + 1[nonadditive] * interaction(A,B)   (only when A,B share a pathway)
    The interaction term is a function of the *shared pathway*, so it is fully
    recoverable from mechanism (pathway) evidence but invisible to a purely
    additive model. This is the synthetic analogue of a genetic interaction.
    """
    rng = np.random.default_rng(seed)
    genes = np.array([f"G{i:04d}" for i in range(n_genes)])

    # assign each *perturbable* gene to 1-2 pathways
    n_pert_genes = n_singles
    pert_genes = [f"G{i:04d}" for i in range(n_pert_genes)]
    gene_pathways: dict[str, set] = {}
    for g in pert_genes:
        k = int(rng.integers(1, 3))
        gene_pathways[g] = set(rng.choice(n_pathways, size=k, replace=False).tolist())

    # per-pathway "interaction signature" over readout genes (the recoverable signal)
    pathway_sig = rng.normal(0, 1, size=(n_pathways, n_genes)) * 0.6

    # sparse single-gene effects
    def sparse_vec(scale=1.0):
        v = np.zeros(n_genes)
        idx = rng.choice(n_genes, size=int(0.1 * n_genes), replace=False)
        v[idx] = rng.normal(0, scale, size=idx.size)
        return v

    single_delta = {g: sparse_vec() for g in pert_genes}

    perts: list[Perturbation] = []
    deltas: list[np.ndarray] = []
    nonadditive_pids: set[str] = set()

    for g in pert_genes:
        perts.append(Perturbation(pid=g, genes=(g,)))
        deltas.append(single_delta[g] + rng.normal(0, noise, n_genes))

    # combinations among perturbable genes
    all_pairs = [(pert_genes[i], pert_genes[j])
                 for i in range(n_pert_genes) for j in range(i + 1, n_pert_genes)]
    rng.shuffle(all_pairs)
    for (a, b) in all_pairs[:n_combos]:
        d = single_delta[a] + single_delta[b]
        shared = gene_pathways[a] & gene_pathways[b]
        nonadd = False
        if shared and rng.random() < frac_nonadditive:
            nonadd = True
            for pw in shared:
                d = d + pathway_sig[pw]   # interaction carried by shared pathway
        d = d + rng.normal(0, noise, n_genes)
        pid = f"{a}+{b}"
        perts.append(Perturbation(pid=pid, genes=(a, b)))
        deltas.append(d)
        if nonadd:
            nonadditive_pids.add(pid)

    return PerturbDataset(
        genes=genes,
        perts=perts,
        delta=np.asarray(deltas, dtype=np.float32),
        gene_pathways=gene_pathways,
        meta={"nonadditive_pids": nonadditive_pids},
    )


# --------------------------------------------------------------------------- #
# Real loader — Norman 2019. Kept thin; raises a clear message if deps/file absent.
# --------------------------------------------------------------------------- #
_CONTROL_LABELS = {"control", "ctrl", "ctrl_ctrl", "non-targeting", "nt", "unperturbed"}


def load_norman(h5ad_path: str, condition_col: str | None = None,
                min_cells: int = 20, use_log1p: bool = True,
                n_top_genes: int | None = 5000, keep_cells: int = 0,
                seed: int = 0, gene_select: str = "control_expr",
                gene_panel: list[str] | None = None) -> PerturbDataset:
    """Load Norman 2019 CRISPRa K562 (scPerturb h5ad) -> per-perturbation pseudobulk Δ.

    Robust to the scPerturb schema: the perturbation column is auto-detected among
    {'perturbation','condition','guide_identity','gene'}; control rows are recognised by
    label (control/ctrl/non-targeting...) ; single vs combo split on '+', '_' or ','.

    min_cells : drop perturbations with fewer cells (noisy pseudobulk).
    use_log1p : log1p-normalise per cell (CPM-like) before averaging if data look raw.
    """
    try:
        import anndata as ad
    except ImportError as e:
        raise ImportError("load_norman needs anndata: pip install anndata. "
                          "Use make_synthetic() for dependency-free development.") from e

    adata = ad.read_h5ad(h5ad_path)
    genes = np.asarray(adata.var_names, dtype=object)

    # pick the perturbation column
    if condition_col is None:
        for c in ("perturbation", "condition", "guide_identity", "gene", "perturbation_name"):
            if c in adata.obs.columns:
                condition_col = c
                break
    if condition_col is None:
        raise ValueError(f"no perturbation column found in obs: {list(adata.obs.columns)}")
    cond = adata.obs[condition_col].astype(str).str.strip()

    import scipy.sparse as sp
    X = adata.X
    sparse = sp.issparse(X)
    if sparse:
        X = X.tocsr().astype(np.float32)
    else:
        X = np.asarray(X, dtype=np.float32)

    # normalise per cell (CPM-like) + log1p if data look like raw counts.
    # log1p preserves sparsity (log1p(0)=0), so this stays memory-cheap.
    xmax = X.data.max() if sparse else X.max()
    if use_log1p and xmax > 50:
        libs = np.asarray(X.sum(axis=1)).ravel()
        libs[libs == 0] = 1.0
        if sparse:
            X = X.multiply(sp.csr_matrix(1.0 / libs[:, None])).tocsr() * 1e4
            X.data = np.log1p(X.data)
        else:
            X = np.log1p(X / libs[:, None] * 1e4)

    def _mean(mask):
        m = np.asarray(X[mask].mean(axis=0)).ravel()
        return m

    def is_control(label: str) -> bool:
        return (label.lower() in _CONTROL_LABELS) or (len(_split_genes(label)) == 0)

    ctrl_mask = cond.str.lower().isin(_CONTROL_LABELS).values
    if ctrl_mask.sum() == 0:
        ctrl_mask = np.array([is_control(c) for c in cond])
    if ctrl_mask.sum() == 0:
        raise ValueError("no control cells detected; pass condition_col / check labels")
    ctrl_mean = _mean(ctrl_mask)

    perts, deltas, masks = [], [], []
    for c in sorted(cond.unique()):
        if is_control(c):
            continue
        toks = tuple(g for g in _split_genes(c) if g and g.lower() not in _CONTROL_LABELS)
        if not toks or len(toks) > 2:
            continue
        m = (cond == c).values
        if m.sum() < min_cells:
            continue
        deltas.append(_mean(m) - ctrl_mean)
        perts.append(Perturbation(pid="+".join(toks), genes=toks))
        masks.append(m)

    if not perts:
        raise ValueError("no perturbations parsed; inspect adata.obs[condition_col].unique()")
    delta = np.asarray(deltas, dtype=np.float32)

    # gene panel selection
    if gene_panel is not None:
        # use a pre-specified gene list (e.g., shared genes for cross-dataset transfer)
        g2col = {g: i for i, g in enumerate(genes)}
        keep  = np.array([g2col[g] for g in gene_panel if g in g2col])
        genes_kept = np.array([gene_panel[i] for i, g in enumerate(gene_panel) if g in g2col])
        missing = [g for g in gene_panel if g not in g2col]
        if missing:
            print(f"  gene_panel: {len(missing)} genes not found in h5ad, skipped")
        genes, delta = genes_kept, delta[:, keep]
        keep = np.arange(len(genes))  # reindex for keep_cells subsetting below
    elif n_top_genes and n_top_genes < delta.shape[1]:
        # LEAKAGE-FREE: rank by mean expression in control only (Ahlmann-Eltze 2025 convention)
        if gene_select == "control_expr":
            score = ctrl_mean
        elif gene_select == "delta_var":
            score = delta.var(axis=0)             # legacy (leaky) responsiveness
        else:
            raise ValueError(gene_select)
        keep = np.sort(np.argsort(score)[-n_top_genes:])
        genes, delta = genes[keep], delta[:, keep]
    else:
        keep = np.arange(delta.shape[1])

    # optionally retain a per-perturbation cell subsample for distributional metrics
    cells = control_cells = None
    if keep_cells and keep_cells > 0:
        rng = np.random.default_rng(seed)

        def _subsample(mask):
            idx = np.where(mask)[0]
            if len(idx) > keep_cells:
                idx = rng.choice(idx, size=keep_cells, replace=False)
            sub = X[idx][:, keep]
            return np.asarray(sub.todense() if hasattr(sub, "todense") else sub, dtype=np.float32)

        control_cells = _subsample(ctrl_mask)
        cells = {p.pid: _subsample(m) for p, m in zip(perts, masks)}

    return PerturbDataset(genes=genes, perts=perts, delta=delta,
                          cells=cells, control_cells=control_cells)


def flag_nonadditive(ds: PerturbDataset, quantile: float = 0.5) -> PerturbDataset:
    """Label combinations as non-additive (genetic interaction) by how far the measured
    Δ(A+B) departs from the additive Δ(A)+Δ(B) of the measured singles.

    Used ONLY to stratify evaluation (a property of ground-truth data, never fed to the
    model). Combos whose normalised interaction magnitude exceeds the `quantile` cut are
    flagged. Mirrors Norman et al.'s genetic-interaction framing.
    """
    pid2i = ds.pid_index()
    single = {p.genes[0]: ds.delta[i] for i, p in enumerate(ds.perts) if not p.is_combo}
    scores = {}
    for i, p in enumerate(ds.perts):
        if p.is_combo and all(g in single for g in p.genes):
            add = single[p.genes[0]] + single[p.genes[1]]
            inter = ds.delta[i] - add
            scores[p.pid] = float(np.linalg.norm(inter) / (np.linalg.norm(ds.delta[i]) + 1e-9))
    if scores:
        cut = np.quantile(list(scores.values()), quantile)
        nonadd = {pid for pid, s in scores.items() if s >= cut}
    else:
        nonadd = set()
    ds.meta = dict(ds.meta or {}, nonadditive_pids=nonadd,
                   interaction_scores=scores)
    return ds


def classify_gi_type(ds: PerturbDataset, dir_q: float = 0.25, mag_q: float = 0.25,
                     sim_q: float = 0.75) -> dict:
    """Multi-class genetic-interaction typing, in the spirit of Norman et al. 2019's
    synergy/redundancy/suppression/neomorphic categories — but a SIMPLIFIED, self-built
    operationalization (not a reproduction of their exact PC-space/threshold pipeline).
    Ground-truth-only (measured Δ's only, never a model prediction), so — like
    `flag_nonadditive` — the labels are a property of the DATA, identical regardless of
    which train/test split later evaluates a given combo.

    For every combo AB with both singles measured:
        add     = Δ(A) + Δ(B)                      (additive prediction)
        mag_ratio  = ‖Δ(A+B)‖ / ‖add‖               magnitude vs. the additive sum
        dir_sim    = cos(Δ(A+B), add)               does the combo point where additive predicts?
        single_sim = cos(Δ(A), Δ(B))                do the two singles already look alike?

    Categories (first match wins; thresholds are data-driven quantiles of each score's
    distribution over all scoreable combos, so they adapt to any split/dataset):
        Neomorphic  : dir_sim in the bottom `dir_q`   — combo effect points in a direction
                      the additive sum can't explain (qualitatively new phenotype).
        Synergy     : mag_ratio in the top `mag_q`    — combo effect much LARGER than additive.
        Suppression : mag_ratio in the bottom `mag_q` — combo effect much SMALLER (masking).
        Redundant   : single_sim in the top `sim_q`   — the two singles already overlap
                      heavily, so the combo adds little beyond either alone.
        Additive    : none of the above — well predicted by simple summation.

    Returns
    -------
    dict with:
        "labels"    : {pid: category}
        "scores"    : {pid: {"mag_ratio", "dir_sim", "single_sim"}}
        "thresholds": {"dir_lo", "mag_lo", "mag_hi", "sim_hi"}
    """
    single = {p.genes[0]: ds.delta[i] for i, p in enumerate(ds.perts) if not p.is_combo}
    eps = 1e-9
    scores = {}
    for i, p in enumerate(ds.perts):
        if not p.is_combo or not all(g in single for g in p.genes):
            continue
        gA, gB = p.genes
        dA, dB, dAB = single[gA], single[gB], ds.delta[i]
        add = dA + dB
        n_add, n_ab, n_a, n_b = (np.linalg.norm(add), np.linalg.norm(dAB),
                                 np.linalg.norm(dA), np.linalg.norm(dB))
        mag_ratio  = float(n_ab / (n_add + eps))
        dir_sim    = float(np.dot(dAB, add) / (n_ab * n_add + eps)) if n_ab > eps and n_add > eps else np.nan
        single_sim = float(np.dot(dA, dB) / (n_a * n_b + eps)) if n_a > eps and n_b > eps else np.nan
        scores[p.pid] = dict(mag_ratio=mag_ratio, dir_sim=dir_sim, single_sim=single_sim)

    if not scores:
        return dict(labels={}, scores={}, thresholds={})

    dir_vals = [s["dir_sim"] for s in scores.values()]
    mag_vals = [s["mag_ratio"] for s in scores.values()]
    sim_vals = [s["single_sim"] for s in scores.values()]
    thresholds = dict(
        dir_lo=float(np.nanquantile(dir_vals, dir_q)),
        mag_lo=float(np.nanquantile(mag_vals, mag_q)),
        mag_hi=float(np.nanquantile(mag_vals, 1 - mag_q)),
        sim_hi=float(np.nanquantile(sim_vals, sim_q)),
    )

    labels = {}
    for pid, s in scores.items():
        if s["dir_sim"] <= thresholds["dir_lo"]:
            labels[pid] = "Neomorphic"
        elif s["mag_ratio"] >= thresholds["mag_hi"]:
            labels[pid] = "Synergy"
        elif s["mag_ratio"] <= thresholds["mag_lo"]:
            labels[pid] = "Suppression"
        elif s["single_sim"] >= thresholds["sim_hi"]:
            labels[pid] = "Redundant"
        else:
            labels[pid] = "Additive"

    return dict(labels=labels, scores=scores, thresholds=thresholds)


def load_k562_full(k562_h5ad: str, gene_panel: list[str], min_cells: int = 5) -> "PerturbDataset":
    """Load Replogle K562 pseudobulk Δ on an arbitrary gene panel from the raw h5ad.

    Computes per-perturbation pseudobulk mean then subtracts control mean, exactly
    as prep_k562.py does, but for any supplied gene_panel (e.g. Norman∩K562).
    Sign is flipped so CRISPRi deltas match CRISPRa convention.

    Returns a PerturbDataset with only single-gene perturbations.
    """
    import anndata as ad
    import scipy.sparse as sp

    print(f"  Loading K562 h5ad for full delta computation ...", flush=True)
    a = ad.read_h5ad(k562_h5ad)
    k562_gene_idx = {g: i for i, g in enumerate(a.var_names)}

    # Restrict to requested panel; silently skip genes absent in K562
    panel_genes = [g for g in gene_panel if g in k562_gene_idx]
    panel_cols  = np.array([k562_gene_idx[g] for g in panel_genes])
    print(f"  gene_panel={len(gene_panel)}, found in K562={len(panel_genes)}", flush=True)

    X = a.X
    if sp.issparse(X):
        X = X.tocsr().astype(np.float32)
        libs = np.asarray(X.sum(1)).ravel(); libs[libs == 0] = 1.0
        X = X.multiply(1e4 / libs[:, None]); X.data = np.log1p(X.data)
        X = X.toarray()
    else:
        X = X.astype(np.float32)
        libs = X.sum(1); libs[libs == 0] = 1.0
        X = np.log1p(X / libs[:, None] * 1e4)
    X = X[:, panel_cols]   # (cells, n_panel)

    perts_col = a.obs["perturbation"].astype(str).values
    ctrl_mask = perts_col == "control"
    ctrl_mean = X[ctrl_mask].mean(0)
    print(f"  K562 control cells: {ctrl_mask.sum()}", flush=True)

    pert_genes_all = sorted(set(perts_col) - {"control"})
    deltas, pert_kept = [], []
    for g in pert_genes_all:
        mask = perts_col == g
        if mask.sum() < min_cells:
            continue
        deltas.append(X[mask].mean(0) - ctrl_mean)
        pert_kept.append(g)

    delta_mat = np.stack(deltas, axis=0).astype(np.float32)   # (n_pert, n_panel)
    perts = [Perturbation(pid=g, genes=(g,)) for g in pert_kept]
    print(f"  K562 perturbations kept (≥{min_cells} cells): {len(pert_kept)}", flush=True)
    return PerturbDataset(genes=np.array(panel_genes), perts=perts, delta=-delta_mat)


def concat_datasets(
    ds_a: "PerturbDataset",
    ds_b: "PerturbDataset",
) -> tuple["PerturbDataset", int]:
    """Concatenate two PerturbDatasets that share the same ordered gene panel.

    Returns (merged_dataset, n_a) where n_a = len(ds_a.perts) is the split point:
        merged.perts[:n_a]  == ds_a.perts
        merged.perts[n_a:]  == ds_b.perts
    """
    assert np.array_equal(ds_a.genes, ds_b.genes), (
        f"Gene panels must match; got {len(ds_a.genes)} vs {len(ds_b.genes)} genes"
    )
    merged_perts = ds_a.perts + ds_b.perts
    merged_delta = np.vstack([ds_a.delta, ds_b.delta])
    merged = PerturbDataset(
        genes=ds_a.genes, perts=merged_perts, delta=merged_delta,
        gene_pathways=ds_a.gene_pathways, meta=ds_a.meta,
    )
    return merged, len(ds_a.perts)


def align_delta_scale(
    ds: "PerturbDataset",
    reference: "PerturbDataset",
    per_gene: bool = True,
    eps: float = 1e-6,
) -> "PerturbDataset":
    """Scale ds.delta magnitudes to match reference.delta on shared genes.

    Designed for aligning Replogle K562 (CRISPRi, sign already flipped) to
    Norman (CRISPRa) so joint training sees consistent delta magnitudes.

    per_gene=True  — per-gene std normalisation: scale[g] = std(ref[:,g]) / std(ds[:,g]).
                     Brings each gene's dynamic range into alignment independently.
    per_gene=False — single global scale: median(|ref|) / median(|ds|) on shared genes.
    """
    ref_gene_idx = {g: i for i, g in enumerate(reference.genes)}
    src_genes = list(ds.genes)

    if per_gene:
        scale = np.ones(len(src_genes), dtype=np.float32)
        for j, g in enumerate(src_genes):
            if g in ref_gene_idx:
                k = ref_gene_idx[g]
                std_ref = float(reference.delta[:, k].std())
                std_src = float(ds.delta[:, j].std())
                if std_src > eps:
                    scale[j] = std_ref / std_src
        new_delta = ds.delta * scale[np.newaxis, :]
    else:
        shared_j = [j for j, g in enumerate(src_genes) if g in ref_gene_idx]
        shared_k = [ref_gene_idx[src_genes[j]] for j in shared_j]
        med_ref = float(np.median(np.abs(reference.delta[:, shared_k])))
        med_src = float(np.median(np.abs(ds.delta[:, shared_j])))
        new_delta = ds.delta * (med_ref / (med_src + eps))

    return PerturbDataset(
        genes=ds.genes, perts=ds.perts, delta=new_delta,
        gene_pathways=ds.gene_pathways, meta=ds.meta,
        cells=ds.cells, control_cells=ds.control_cells,
    )


def _split_genes(label: str) -> list[str]:
    """Split a perturbation label into gene tokens, tolerant of +,_,/ , separators and
    scPerturb's 'GENE+ctrl' / 'GENE_ctrl' single-gene encoding."""
    import re
    parts = [p.strip() for p in re.split(r"[+_,/]", label) if p.strip()]
    return [p for p in parts if p.lower() not in _CONTROL_LABELS]
