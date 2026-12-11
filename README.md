# GAIN — Generalizable Additive Interaction Network

GAIN predicts the transcriptional response to a combination of two perturbations, genetic or chemical, at the population level.

![GAIN architecture](figure.png)

## How GAIN works

GAIN predicts the response to a combination as the sum of the two single-perturbation responses plus a learned interaction term:

$$\hat{\Delta}(A,B) = \hat{\delta}(A) + \hat{\delta}(B) + r(A,B)$$

Single-perturbation responses that were measured are used directly; the others are predicted from perturbation features (gene embeddings or drug fingerprints). The interaction network starts at zero, so an untrained GAIN equals the additive model. Training uses pseudobulk responses projected onto a low-dimensional subspace from all training responses, with a loss that adds 1 − Pearson correlation and the MSE, each weighted 0.5.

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

## Usage

### What you need

- **Responses** for the training conditions: a matrix with one row per perturbation (single, e.g. `"CEBPE"`, or combination, e.g. `"CEBPE+KLF1"`) and one column per gene, usually the log-normalized pseudobulk profile minus the control profile.
- **Features** for every single perturbation you want to predict with: a dict `{name: vector}`. Gene features can be computed from control cells; drug features from SMILES.

### 1. Prepare responses and features

From a single-cell `AnnData` with a column of perturbation labels:

```python
from gain import pseudobulk_responses, gene_pca_features, morgan_fingerprints

ids, R, genes = pseudobulk_responses(adata, "perturbation", control_labels=["control"], sep="_")
# ids: ["CEBPE", "KLF1", "CEBPE+KLF1", ...]; R: (n_conditions, n_genes)

# genetic perturbations: loadings on the top principal components of control cells
singles = sorted({p for i in ids for p in i.split("+")})
features = gene_pca_features(adata, "perturbation", singles, control_labels=["control"])

# drugs: Morgan fingerprints
features = morgan_fingerprints({"Dasatinib": "<SMILES>", "Bosutinib": "<SMILES>"})
```

If you already have pseudobulk responses, skip `pseudobulk_responses` and pass your own `ids` and `R`.

### 2. Train

```python
from gain import GAIN

model = GAIN(n_components=50, epochs=200).fit(ids, R, features)
```

Train on all measured singles and combinations. Use fewer `n_components` for small datasets (it is capped at the number of training responses minus one); the settings used in the paper are listed under [Notebooks](#notebooks).

### 3. Predict

```python
pred  = model.predict(["CEBPE+PTPN12", "KLF1+MAP2K6"])            # (n, n_genes), gene order = genes
inter = model.predict_interaction(["CEBPE+PTPN12"])                # the non-additive part r(A, B)
```

Any pair of perturbations with features can be predicted: combinations that were never measured, and combinations whose single perturbations were never measured (their single responses are then predicted from features).

### 4. Evaluate, save and reload

```python
from gain import split_combinations, evaluate

train, test = split_combinations(ids, "seen2", test_fraction=0.2)   # or "seen1", "seen0"
idx = {p: k for k, p in enumerate(ids)}
model = GAIN().fit(train, R[[idx[p] for p in train]], features)
scores = [evaluate(p, R[idx[t]]) for t, p in zip(test, model.predict(test))]

model.save("gain.pkl")
model = GAIN.load("gain.pkl")
```

`examples/` contains runnable scripts for a genetic screen (from the scPerturb `.h5ad` file of Norman et al.) and for a table of drug responses.

## Notebooks

Each notebook trains GAIN on one fold of the paper's splits from the bundled data, compares it with the additive model and can loop over all folds (`RUN_ALL_FOLDS = True`).

| Notebook | Dataset | Features | `n_components` | `epochs` | `weight_decay` |
|---|---|---|---|---|---|
| `gain_training_gene.ipynb` | Norman et al. 2019, CRISPRa in K562 | gene PCA loadings | 50 | 200 | 1e-4 |
| `gain_training_dspin.ipynb` | D-SPIN MULT-18, PBMCs, 4 cell types | Morgan fingerprints | 15 | 200 | 1e-4 |
| `gain_training_combosciplex.ipynb` | ComboSciPlex (GSE206741), A549 | Morgan fingerprints | 17 | 200 | 1e-4 |

All use `hidden=256`, `n_layers=2`, `dropout=0.1`, `lr=1e-3`, `batch_size=1` and the default loss (`loss="pearson+mse"`, `alpha=0.5`).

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
