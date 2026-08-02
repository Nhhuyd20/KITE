"""
Prepare MoleculeACE datasets for KPGT finetuning.

Single dataset:
    python prepare_moleculeace.py \
        --csv_path path/to/CHEMBL1871_Ki.csv \
        --dataset CHEMBL1871_Ki \
        --data_path ../datasets/

Batch (all CSVs in a folder):
    python prepare_moleculeace.py \
        --csv_dir path/to/moleculeace_csvs/ \
        --data_path ../datasets/

After running, each dataset will have:
    datasets/<dataset>/
        <dataset>.csv        <- smiles + label only
        splits/
            all.npy          <- Table S9: test = all test molecules
            cliff.npy        <- Table S10: test = cliff molecules only
"""

import sys
sys.path.append('..')

import argparse
import os
import glob
import pandas as pd
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    # Single mode
    parser.add_argument("--csv_path",   type=str, default=None,
                        help="Path to a single MoleculeACE CSV file")
    parser.add_argument("--dataset",    type=str, default=None,
                        help="Dataset name (inferred from filename if omitted)")
    # Batch mode
    parser.add_argument("--csv_dir",    type=str, default=None,
                        help="Directory containing multiple MoleculeACE CSV files")
    # Shared
    parser.add_argument("--data_path",  type=str, default="../datasets/",
                        help="Root output directory")
    parser.add_argument("--label_col",  type=str, default="y")
    parser.add_argument("--smiles_col", type=str, default="smiles")
    parser.add_argument("--split_col",  type=str, default="split")
    parser.add_argument("--cliff_col",  type=str, default="cliff_mol")
    return parser.parse_args()


def prepare_one(csv_path, dataset, data_path, smiles_col, label_col, split_col, cliff_col):
    df_raw = pd.read_csv(csv_path)

    for col in [smiles_col, label_col, split_col, cliff_col]:
        assert col in df_raw.columns, \
            f"[{dataset}] Column '{col}' not found. Available: {df_raw.columns.tolist()}"

    out_dir    = os.path.join(data_path, dataset)
    splits_dir = os.path.join(out_dir, "splits")
    os.makedirs(splits_dir, exist_ok=True)

    # Clean CSV: smiles + label only
    df_clean = df_raw[[smiles_col, label_col]].copy()
    df_clean = df_clean.rename(columns={smiles_col: "smiles", label_col: "y"})
    df_clean.to_csv(os.path.join(out_dir, f"{dataset}.csv"), index=False)

    # Split indices
    splits    = df_raw[split_col].str.lower().str.strip()
    cliffs    = df_raw[cliff_col].astype(int)
    train_idx = np.where(splits == "train")[0]
    val_idx   = np.where(splits == "val")[0]
    test_idx  = np.where(splits == "test")[0]

    if len(val_idx) == 0:
        rng = np.random.default_rng(42)
        rng.shuffle(train_idx)
        n_val     = max(1, int(len(train_idx) * 0.1))
        val_idx   = train_idx[:n_val]
        train_idx = train_idx[n_val:]

    cliff_test_idx = test_idx[cliffs.values[test_idx] == 1]

    np.save(os.path.join(splits_dir, "all.npy"),
            np.array([train_idx, val_idx, test_idx], dtype=object))
    np.save(os.path.join(splits_dir, "cliff.npy"),
            np.array([train_idx, val_idx, cliff_test_idx], dtype=object))

    return len(train_idx), len(val_idx), len(test_idx), len(cliff_test_idx)


def main():
    args = parse_args()

    if args.csv_dir:
        csv_files = sorted(glob.glob(os.path.join(args.csv_dir, "*.csv")))
        if not csv_files:
            print(f"No CSV files found in {args.csv_dir}")
            return
        print(f"Found {len(csv_files)} CSV files. Processing...\n")
        print(f"{'Dataset':<25} {'Train':>6} {'Val':>5} {'Test':>6} {'Cliff':>6}  Output")
        print("-" * 75)
        for csv_path in csv_files:
            dataset = os.path.splitext(os.path.basename(csv_path))[0]
            try:
                tr, va, te, cl = prepare_one(
                    csv_path, dataset, args.data_path,
                    args.smiles_col, args.label_col, args.split_col, args.cliff_col)
                print(f"{dataset:<25} {tr:>6} {va:>5} {te:>6} {cl:>6}  {args.data_path}/{dataset}/")
            except Exception as e:
                print(f"{dataset:<25}  ERROR: {e}")
        print()
    elif args.csv_path:
        dataset = args.dataset or os.path.splitext(os.path.basename(args.csv_path))[0]
        tr, va, te, cl = prepare_one(
            args.csv_path, dataset, args.data_path,
            args.smiles_col, args.label_col, args.split_col, args.cliff_col)
        print(f"Done: {dataset}  train={tr} val={va} test={te} cliff_test={cl}")
    else:
        print("Provide --csv_path (single) or --csv_dir (batch).")
        return

    # Print finetune commands for all processed datasets
    if args.csv_dir:
        csv_files = sorted(glob.glob(os.path.join(args.csv_dir, "*.csv")))
        datasets  = [os.path.splitext(os.path.basename(f))[0] for f in csv_files]
    else:
        datasets = [args.dataset or os.path.splitext(os.path.basename(args.csv_path))[0]]

    print("=" * 75)
    print("Next step — Preprocess all datasets (run once per dataset):")
    print("=" * 75)
    for ds in datasets:
        print(f"python preprocess_downstream_dataset.py "
              f"--data_path {args.data_path} --dataset {ds}")

    print()
    print("=" * 75)
    print("Finetune commands — Table S9 (all) and Table S10 (cliff):")
    print("=" * 75)
    for ds in datasets:
        for split in ("all", "cliff"):
            print(
                f"python finetune.py --config base "
                f"--model_path ../models/pretrained/base/base.pth "
                f"--dataset {ds} --data_path {args.data_path} "
                f"--dataset_type regression --metric rmse "
                f"--split {split} --lr 3e-5 --dropout 0 --weight_decay 0"
            )
        print()


if __name__ == "__main__":
    main()
