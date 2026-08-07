# GAIN — Generalizable Additive Interaction Network

![GAIN overview](figure.png)

**a**, Modeling resolution vs. the scientific estimand. Single-cell-resolution methods (GEARS,
CellFlow, ChemCPA, Scouter, Geneformer) predict individual-cell states or distributions and then
average over cells to reach the population-level mean response. GAIN and the other
population-level baselines (Additive, Ridge regression) instead model that population-level
target directly — matching modeling resolution to the quantity actually being evaluated
(Pearson correlation, MSE, top-response-gene overlap, direction of change). **b**, GAIN's
architecture. Perturbations A and B are mapped through a shared two-layer encoder to latent
representations $H[A]$, $H[B]$. A single-effect head predicts each perturbation's individual
response — or uses the measured response directly when that perturbation was seen in training —
and a symmetric interaction head predicts the residual correction $r(A,B)$ from
$H[A]+H[B]$ and $H[A]\odot H[B]$:

$$\hat{\Delta}(A,B) = \delta(A) + \delta(B) + r(A,B)$$

**c**, Total training time across all evaluation folds on the Norman, D-SPIN, and ComboSciPlex
benchmarks (identical hardware per benchmark). GAIN trains substantially faster than every
deep-learning alternative evaluated — 3.5–33$\times$ less time depending on the benchmark
(numbers above bars = total minutes).

## Try it online

**[www.combo-gain.com](https://www.combo-gain.com)** — upload your own bulk/pseudobulk
perturbation data (control + single-perturbation profiles, optionally some known combinations),
pick two genes or drugs, and get GAIN's predicted combined-effect profile — no installation
required. Training and inference run locally on our server; nothing is required from you beyond
a CSV upload.

## Notebooks

| Notebook | Dataset | Node features |
|---|---|---|
| `gain_training_gene.ipynb` | Norman 2019 (CRISPRa, K562) | PCA (control-cell co-expression); optional GenePT/Geneformer |
| `gain_training_dspin.ipynb` | D-SPIN MULT-18 (4 immune cell types) | Morgan fingerprints (SMILES) |
| `gain_training_combosciplex.ipynb` | combosciplex / GSE206741 (A549) | Morgan fingerprints (SMILES) |
| `gain_training_combiseq.ipynb` | Combi-Seq / GSE174695 (K562) | Morgan fingerprints (SMILES) |

## Setup

```bash
conda create -n gain python=3.10 -y
conda activate gain
pip install -r requirements.txt
python -m ipykernel install --user --name gain --display-name "Python 3 (gain)"
```

(No conda available? `pip install -r requirements.txt` works the same in any venv.)

### GPU check

`requirements.txt` installs a default PyTorch build. If it doesn't match your CUDA driver/GPU,
reinstall the right one from https://pytorch.org/get-started/locally/. Check before training:

```python
import torch
print(torch.cuda.get_device_capability(0))
print(torch.cuda.get_arch_list())   # must contain a matching sm_XX / compute_XX
```

## Data

All four notebooks load bundled pseudobulk/delta files under `data/` — no download needed by default.

```
data/
├── gears_norman_5045_genes.txt              Norman gene panel
├── norman/
│   ├── bulk/norman_bulk_delta.npz           per-perturbation delta (236 perts x 5041 genes)
│   ├── bulk/norman_pca_node_features.npz    precomputed PCA node features (104 genes x 128d)
│   ├── bulk/norman_perts.json               pids, pert genes, non-additive labels
│   └── splits/norman_combo_seen{0,1,2}.json
├── dspin/
│   ├── profiling_pb_counts.npy              pseudobulk counts, MULT-18 batch only (536 x 21145)
│   ├── profiling_pb_meta.csv                sample / celltype / n_cells per row
│   ├── profiling_genes.txt                  gene symbols
│   └── splits/drug_mult18_{celltype}_{split}.json   (12 files: 4 celltypes x 3 splits)
├── combosciplex/
│   ├── prep/single_deltas.npz                per-drug delta (18 drugs)
│   ├── prep/combo_pb_deltas.npz              per-combo delta (25 combos)
│   ├── prep/gene_symbols.txt
│   ├── prep/drug_smiles.json                 SMILES for all 18 drugs
│   ├── prep/combo_meta.csv                   pid -> drugA/drugB
│   └── splits/combosciplex_seen{0,1,2}.json
└── combiseq/
    ├── prep/single_deltas.npz                per-drug delta (36 drugs)
    ├── prep/combo_pb_deltas.npz              per-combo delta (377 combos)
    ├── prep/gene_symbols.txt                 13,446 genes (gene_min_count=50 filter)
    ├── prep/drug_smiles.json                 SMILES for all 36 drugs
    ├── prep/combo_meta.csv                   pid -> drugA/drugB
    └── splits/combiseq_seen{0,1,2}.json
```

Note: Combi-Seq is a native condition-level screen (droplet-pooled before sequencing) — its
bundled deltas are triplicate-averaged pseudobulk directly, with no single-cell aggregation
step anywhere upstream (unlike the other three datasets, which start from single-cell counts).

Raw single-cell sources (only needed if regenerating the bundled files, or for `USE_PRETRAIN=True`
in the gene notebook):

- Norman 2019 + Replogle K562: scPerturb, Zenodo record [13350497](https://zenodo.org/records/13350497) (`NormanWeissman2019_filtered.h5ad`, `ReplogleWeissman2022_K562_essential.h5ad`) — auto-downloaded by the gene notebook when `USE_PRETRAIN=True`.
- D-SPIN MULT-18: CaltechDATA, [data.caltech.edu/records/2cjss-wgh69](https://data.caltech.edu/records/2cjss-wgh69) (`drug_profiling_raw_counts.h5ad`, 5.6GB).
- combosciplex: GEO [GSE206741](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206741) (`count_matrix.mtx.gz` + metadata) for the 6 native drugs; scPerturb Zenodo record 13350497 (`SrivatsanTrapnell2020_sciplex3.h5ad`) for the 12 borrowed drugs.
- Combi-Seq: GEO [GSE174695](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174695) (`GSE174695_large_scale_matrix.csv.gz` + metadata) — already condition-level (no single-cell counts to download).

## Running

Each notebook: set `SPLIT_TYPE`/`FOLD` (and `CELLTYPE` for D-SPIN) in the config cell, run top to
bottom. Prints GAIN vs. additive-baseline metrics and a few plots. Set `RUN_ALL_FOLDS = True` in
the last cell to loop over all 5 folds instead of one.

## Notes

- Gene notebook has no gene-gene graph — ablations showed it doesn't help (see `gain_graph` /
  `ablation_graph.py`).
- Bulk-only path (default) skips `edistance`/`wasserstein` (need real cell samples); other metrics
  unaffected.
- Kernel/CUDA errors are almost always a wrong-environment problem — check which kernel your IDE
  has selected.
