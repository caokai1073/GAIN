"""GAIN on the Norman et al. (2019) CRISPRa screen, from the scPerturb .h5ad file.

    python examples/norman_example.py --h5ad NormanWeissman2019_filtered.h5ad --setting seen2

Downloads: the harmonized scPerturb release of Norman et al. (Zenodo record 13350497).
Labels in obs["perturbation"] look like "KLF1", "CEBPE_RUNX1T1" and "control".
"""
import argparse

import anndata as ad
import numpy as np

from gain import GAIN, gene_pca_features, pseudobulk_responses, split_combinations

# perturbation names that differ from the gene symbols in var_names
ALIASES = {"C19orf26": "CBARP", "C3orf72": "FOXL2NB"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--gene-panel", help="text file with one gene per line (default: the "
                    "5,000 genes with the highest mean expression in control cells)")
    ap.add_argument("--setting", default="seen2", choices=["seen2", "seen1", "seen0"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    adata = ad.read_h5ad(args.h5ad)
    ids, R, genes = pseudobulk_responses(adata, "perturbation", control_labels=["control"],
                                         sep="_", min_cells=20)
    # gene features use all genes of the control cells, before restricting the readout
    singles = sorted({p for i in ids for p in i.split("+")})
    feats = gene_pca_features(adata, "perturbation", singles, control_labels=["control"],
                              n_components=128, aliases=ALIASES, seed=args.seed)
    keep = [i for i in ids if all(p in feats for p in i.split("+"))]
    R = R[[ids.index(i) for i in keep]]
    ids = keep

    if args.gene_panel:
        panel = [g.strip() for g in open(args.gene_panel) if g.strip()]
    else:
        ctrl = adata[adata.obs["perturbation"] == "control"].X
        panel = list(genes[np.argsort(-np.asarray(ctrl.mean(axis=0)).ravel())[:5000]])
    col = {g: k for k, g in enumerate(genes)}
    R = R[:, [col[g] for g in panel if g in col]]
    print(f"{len(ids)} perturbations, {R.shape[1]} genes, {len(feats)} gene features")

    train, test = split_combinations(ids, args.setting, test_fraction=0.2, seed=args.seed)
    idx = {i: k for k, i in enumerate(ids)}
    model = GAIN(n_components=50, epochs=200, weight_decay=1e-4, dropout=0.1, seed=args.seed)
    model.fit(train, R[[idx[i] for i in train]], feats)

    pred = model.predict(test)
    true = R[[idx[i] for i in test]]
    train_singles = {i for i in train if "+" not in i}
    additive = np.stack([sum((R[idx[p]] for p in t.split("+") if p in train_singles),
                             np.zeros(R.shape[1], np.float32)) for t in test])
    r = lambda a, b: np.corrcoef(a, b)[0, 1] if a.std() > 0 else np.nan
    print(f"{args.setting}: {len(test)} test combinations")
    print(f"  mean Pearson  GAIN {np.nanmean([r(p, t) for p, t in zip(pred, true)]):.3f}  "
          f"additive {np.nanmean([r(a, t) for a, t in zip(additive, true)]):.3f}")
    print(f"  mean MSE      GAIN {np.mean((pred - true) ** 2):.5f}  "
          f"additive {np.mean((additive - true) ** 2):.5f}")


if __name__ == "__main__":
    main()
