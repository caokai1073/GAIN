# GAIN — Generalizable Additive Interaction Network

GAIN predicts the transcriptional response to a combination of two perturbations, genetic or chemical, at the population level.

![GAIN overview](figure.png)

**a**, Two routes from single-cell perturbation measurements to the population-level mean response. Cell-level models (GEARS, CellFlow, ChemCPA, Scouter, Geneformer) predict individual-cell states or distributions, which are then averaged over cells. The additive model and GAIN predict the population-level mean response directly from pseudobulk profiles. **b**, Fraction of each combination response explained by the additive model (seen2 test combinations). **c**, GAIN architecture. **d**, Mean training time per run.

## How GAIN works

Most combination responses are close to the sum of the two single-perturbation responses. GAIN starts from that sum and learns only how a combination deviates from it. For perturbations *A* and *B*:

$$\hat{\Delta}(A,B) = \hat{\delta}(A) + \hat{\delta}(B) + r(A,B)$$

- $\hat{\delta}(p)$ is the measured response to *p* when *p* was measured alone. Otherwise a single-perturbation network predicts it from the features of *p*.
- $r(A,B)$ is the interaction term. A small network predicts it from the encoded features of *A* and *B*, and it does not depend on their order.

**Responses.** $\delta(p) = \bar{x}(p) - \bar{x}(\mathrm{ctrl})$ and $\Delta(A,B) = \bar{x}(A,B) - \bar{x}(\mathrm{ctrl})$, where $\bar{x}$ is the log-normalized pseudobulk profile of a condition.

**Response subspace.** A truncated SVD of **all training responses**, single perturbations and combinations, gives an orthonormal basis $V \in \mathbb{R}^{d\times G}$. Responses are projected as $z = \delta V^\top$ and predictions are mapped back as $\hat{\Delta} = \hat{z} V$ (no centering; $d$ is capped at the number of training responses minus one).

**Network.** A shared encoder $f$ maps the feature vector $x_p$ to $h_p = f(x_p)$. With a single-perturbation head $s$ and an interaction head $g$,

$$\hat{z}_{AB} = \hat{z}_A + \hat{z}_B + g\big([h_A + h_B \,\Vert\, h_A \odot h_B]\big),\qquad
\hat{z}_p = \begin{cases} z_p & \text{if } \delta(p) \text{ is in the training set}\\ s(h_p) & \text{otherwise.}\end{cases}$$

The last layer of $g$ is initialized to zero, so training starts from the additive prediction.

**Loss.** Mean squared error in the subspace: each training single perturbation contributes $\lVert s(h_p) - z_p\rVert^2/d$ and each training combination $\lVert \hat{z}_{AB} - z_{AB}\rVert^2/d$. Adam, learning rate $10^{-3}$, one example per step.

**Features.** Genetic perturbations: loadings of the perturbed gene on the top 128 principal components of the log-normalized control cells, scaled to unit norm. Drugs: Morgan fingerprints, radius 4, 1,024 bits.

## Try it online

**[www.combo-gain.com](https://www.combo-gain.com)** — upload your own pseudobulk perturbation data (control and single-perturbation profiles, optionally some measured combinations), pick two genes or drugs, and get GAIN's predicted response to the combination. No installation required.

## Installation

```bash
git clone https://github.com/caokai1073/GAIN.git
cd GAIN
pip install -e .              # or: pip install -r requirements.txt
pip install -e ".[drugs]"     # adds RDKit for drug fingerprints
```

If the default PyTorch build does not match your CUDA driver, reinstall it from <https://pytorch.org/get-started/locally/>.

## Quick start

```python
from gain import GAIN, pseudobulk_responses, gene_pca_features, split_combinations

# pseudobulk responses: log-normalized profile of each condition minus the control
ids, R, genes = pseudobulk_responses(adata, "perturbation", control_labels=["control"], sep="_")
# ids: ["CEBPE", "KLF1", "CEBPE+KLF1", ...]; R: (n_conditions, n_genes)

# gene features from control cells
singles = sorted({p for i in ids for p in i.split("+")})
features = gene_pca_features(adata, "perturbation", singles, control_labels=["control"])

# train on all measured singles and part of the combinations, predict the rest
train, test = split_combinations(ids, "seen2", test_fraction=0.2)
idx = {p: k for k, p in enumerate(ids)}
model = GAIN(n_components=50, epochs=200).fit(train, R[[idx[p] for p in train]], features)
pred = model.predict(test)                       # (n_test, n_genes)
```

For drugs, use `morgan_fingerprints({"drug": "SMILES", ...})` as features. Any perturbation with a feature vector can be predicted, including combinations of perturbations never measured alone.

## Notebooks

Each notebook trains GAIN on one fold of the paper's splits from the bundled data, compares it with the additive model and can loop over all folds (`RUN_ALL_FOLDS = True`).

| Notebook | Dataset | Features | `n_components` | `epochs` | `weight_decay` |
|---|---|---|---|---|---|
| `gain_training_gene.ipynb` | Norman et al. 2019, CRISPRa in K562 | gene PCA loadings | 50 | 200 | 1e-4 |
| `gain_training_dspin.ipynb` | D-SPIN MULT-18, PBMCs, 4 cell types | Morgan fingerprints | 15 | 500 | 1e-3 |
| `gain_training_combosciplex.ipynb` | ComboSciPlex (GSE206741), A549 | Morgan fingerprints | 17 | 500 | 1e-3 |

All use `hidden=256`, `n_layers=2`, `dropout=0.1`, `lr=1e-3` and `batch_size=1`. `examples/` contains a script that runs GAIN on Norman et al. directly from the scPerturb `.h5ad` file and one for a table of drug responses.

## Package

| | |
|---|---|
| `GAIN(...).fit(ids, responses, features)` | train on measured responses |
| `GAIN.predict(ids, projected=False)` | predicted responses in gene space (or subspace) |
| `GAIN.predict_interaction(ids)` | the interaction term $r(A,B)$ in gene space |
| `GAIN.save(path)`, `GAIN.load(path)` | save and reload a trained model |
| `pseudobulk_responses(adata, key, ...)` | responses from single-cell counts |
| `gene_pca_features(adata, key, genes, ...)` | gene features from control cells |
| `morgan_fingerprints(smiles)` | drug features |
| `split_combinations(ids, setting)` | seen2 / seen1 / seen0 train-test splits |
| `evaluate(pred, true)` | Pearson, MSE, top-20 gene overlap, direction accuracy |

In seen2 both single-perturbation responses of a test combination are in the training set, in seen1 one of them is and in seen0 neither is.

## Data

The notebooks read bundled pseudobulk files under `data/`; no download is needed.

```
data/
├── gears_norman_5045_genes.txt               Norman gene panel (GEARS)
├── norman/
│   ├── bulk/norman_bulk_delta.npz            responses (236 perturbations x 5,041 genes)
│   ├── bulk/norman_{pca,genept,geneformer_token}_node_features.npz   gene features
│   ├── bulk/norman_perts.json                perturbation ids
│   └── splits/norman_combo_seen{0,1,2}.json
├── dspin/
│   ├── profiling_pb_counts.npy               summed counts per condition and cell type (MULT-18)
│   ├── profiling_pb_meta.csv, profiling_genes.txt
│   ├── drug_smiles.json
│   └── splits/drug_mult18_{celltype}_seen{0,1,2}.json
└── combosciplex/
    ├── prep/single_deltas.npz, prep/combo_pb_deltas.npz   responses
    ├── prep/gene_symbols.txt, prep/hvg_2000.txt          genes, 2,000 highly variable genes
    ├── prep/drug_smiles.json, prep/combo_meta.csv
    └── splits/combosciplex_seen{0,1,2}.json
```

Raw sources:

- Norman et al. (2019): GEO GSE133344; harmonized scPerturb release, Zenodo record [13350497](https://zenodo.org/records/13350497) (`NormanWeissman2019_filtered.h5ad`).
- D-SPIN MULT-18 (Jiang, Chen and Thomson, 2026): CaltechDATA, [data.caltech.edu/records/2cjss-wgh69](https://data.caltech.edu/records/2cjss-wgh69).
- ComboSciPlex (Lotfollahi et al., 2023): GEO [GSE206741](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206741); single-drug profiles missing from it were taken from sci-Plex3 (Srivatsan et al., 2020; GEO GSE139944) through scPerturb.

## Citation

S. An, Q. Gong and K. Cao. Population-level learning of non-additive effects enables accurate and efficient prediction of combinatorial perturbation responses. 2026.

## License

MIT. See [LICENSE](LICENSE).
