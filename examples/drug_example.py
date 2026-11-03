"""GAIN on drug combinations from a table of responses and SMILES.

    python examples/drug_example.py --responses responses.csv --smiles smiles.csv

responses.csv : rows are perturbations ("DrugA" or "DrugA+DrugB"), columns are genes,
                values are pseudobulk responses relative to the vehicle control.
smiles.csv    : two columns, drug and smiles.
"""
import argparse

import numpy as np
import pandas as pd

from gain import GAIN, morgan_fingerprints, split_combinations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--smiles", required=True)
    ap.add_argument("--setting", default="seen2", choices=["seen2", "seen1", "seen0"])
    ap.add_argument("--n-components", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.responses, index_col=0)
    smiles = pd.read_csv(args.smiles).set_index("drug")["smiles"].to_dict()
    feats = morgan_fingerprints(smiles, radius=4, n_bits=1024)
    ids, R = list(df.index), df.values.astype(np.float32)

    train, test = split_combinations(ids, args.setting, test_fraction=0.2, seed=args.seed)
    idx = {i: k for k, i in enumerate(ids)}
    model = GAIN(n_components=args.n_components, epochs=500, weight_decay=1e-3, dropout=0.1,
                 seed=args.seed)
    model.fit(train, R[[idx[i] for i in train]], feats)
    pred = pd.DataFrame(model.predict(test), index=test, columns=df.columns)
    pred.to_csv("gain_predictions.csv")
    print(f"wrote predictions for {len(test)} combinations to gain_predictions.csv")


if __name__ == "__main__":
    main()
