"""Create a UMAP-clustering split for fine-tuning.

The output is {data_path}/{dataset}/splits/{split_name}.npy, an object array
[train_idx, val_idx, test_idx] of row numbers in {dataset}.csv. Use it with
`finetune.py --split {split_name}`.

Molecules are described by Morgan fingerprints, reduced with UMAP and grouped by
Ward agglomerative clustering, following Hernandez-Hernandez and Ballester (2023).
Whole clusters are assigned to train, validation and test (80/10/10). A dataset
with one binary label is clustered separately for each class.

Example, from the repository root:
    python scripts/umap_split.py --data_path datasets64 --dataset bace \\
        --seed 0 --n_clusters 20 --out /tmp/bace-umap-example.npy

Use the archived split files to reproduce the reported results.
"""

import argparse
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


def compute_morgan(
    smiles_list: List[str], radius: int = 2, n_bits: int = 1024
) -> Tuple[list, np.ndarray, np.ndarray]:
    """Compute Morgan fingerprints.

    Returns the RDKit bit vectors, the same bits as an (N, n_bits) array, and the
    row numbers of the SMILES that could be parsed.
    """
    fps, rows, valid_idx = [], [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue  # invalid SMILES go to train later
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        fps.append(fp)
        rows.append(arr)
        valid_idx.append(i)
    if not rows:
        raise ValueError("No SMILES could be parsed. Check the SMILES column.")
    return fps, np.vstack(rows), np.array(valid_idx)


def umap_embed(X: np.ndarray, umap_kwargs: dict, seed: int) -> np.ndarray:
    """Reduce the fingerprints with UMAP."""
    import umap

    n = X.shape[0]
    return umap.UMAP(
        n_neighbors=min(umap_kwargs["n_neighbors"], max(2, n - 1)),
        min_dist=umap_kwargs["min_dist"],
        n_components=min(umap_kwargs["n_components"], max(2, n - 1)),
        metric=umap_kwargs["metric"],
        random_state=seed,
    ).fit_transform(X)


def agglomerative_cluster(coords: np.ndarray, k: int) -> np.ndarray:
    """Ward clustering. Above 10,000 rows, a kNN connectivity graph limits memory use."""
    from sklearn.cluster import AgglomerativeClustering

    n = coords.shape[0]
    k = max(2, min(k, n))
    if n <= 10000:
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    else:
        from sklearn.neighbors import kneighbors_graph

        conn = kneighbors_graph(coords, n_neighbors=min(30, n - 1), include_self=False)
        model = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=conn)
    return model.fit_predict(coords)


def select_k_silhouette(coords: np.ndarray, k_min: int, k_max: int, seed: int) -> int:
    """Choose the cluster number by silhouette score on at most 4,000 points."""
    from sklearn.metrics import silhouette_score

    rng = np.random.default_rng(seed)
    n = coords.shape[0]
    sub = np.arange(n) if n <= 4000 else rng.choice(n, size=4000, replace=False)
    best_k, best_s = k_min, -1.0
    for k in range(k_min, min(k_max, n - 1) + 1):
        labels = agglomerative_cluster(coords, k)
        if len(np.unique(labels[sub])) < 2:
            continue
        s = silhouette_score(coords[sub], labels[sub])
        if s > best_s:
            best_s, best_k = s, k
    print(f"    silhouette chose k={best_k} (score={best_s:.3f})")
    return best_k


def cluster_for_split(
    coords: np.ndarray, k_request: int, frac_train: float
) -> np.ndarray:
    """Cluster, raising k while the largest cluster exceeds the training fraction."""
    n = len(coords)
    k_cap = min(max(k_request, 2), max(2, n - 1), 60)
    k = max(2, min(k_request, k_cap))
    clusters = agglomerative_cluster(coords, k)
    while k < k_cap:
        _, counts = np.unique(clusters, return_counts=True)
        if counts.max() <= frac_train * n:
            break
        k = min(k + 5, k_cap)
        clusters = agglomerative_cluster(coords, k)
    return clusters


def pack_clusters(
    clusters: np.ndarray, frac_train: float, frac_val: float
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Assign clusters, largest first, to train, then validation, then test."""
    n = len(clusters)
    train_cut = frac_train * n
    val_cut = (frac_train + frac_val) * n
    uniq, counts = np.unique(clusters, return_counts=True)
    order = np.argsort(-counts)  # largest first

    train, val, test = [], [], []
    n_tr = n_va = 0
    for idx in order:
        members = np.where(clusters == uniq[idx])[0]
        if n_tr + len(members) > train_cut:
            if n_tr + n_va + len(members) > val_cut:
                test.append(members)
            else:
                val.append(members)
                n_va += len(members)
        else:
            train.append(members)
            n_tr += len(members)
    return train, val, test


def ensure_both_present(
    train: List[np.ndarray], val: List[np.ndarray], test: List[np.ndarray]
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Fill an empty validation or test set with the smallest spare cluster."""
    for target in (val, test):
        if len(target) == 0:
            for donor in (train, val, test):
                if donor is not target and len(donor) > 1:
                    donor.sort(key=len)
                    target.append(donor.pop(0))
                    break
    return train, val, test


def split_one_group(
    X_sub: np.ndarray,
    local_positions: np.ndarray,
    n_clusters,
    umap_kwargs: dict,
    frac_train: float,
    frac_val: float,
    seed: int,
    k_range: Tuple[int, int],
    guard: bool,
) -> Tuple[list, list, list]:
    """Embed, cluster and split one group of molecules.

    Returns lists of row-number arrays for train, validation and test.
    """
    coords = umap_embed(X_sub, umap_kwargs, seed)
    # points UMAP leaves disconnected (NaN or inf) go to train
    finite = np.isfinite(coords).all(axis=1)
    nan_glob = local_positions[~finite]
    if nan_glob.size:
        print(f"    Warning: {nan_glob.size} points disconnected in UMAP, added to train.")
    coords = coords[finite]
    local_positions = local_positions[finite]
    if isinstance(n_clusters, str) and n_clusters == "auto":
        frac_test = max(1e-9, 1.0 - frac_train - frac_val)
        k = select_k_silhouette(coords, k_range[0], k_range[1], seed)
        k = max(k, int(np.ceil(2.0 / min(frac_val, frac_test))))  # minimum k needed to fill each set
        print(f"    using k={k}")
    else:
        k = int(n_clusters)
    clusters = cluster_for_split(coords, k, frac_train)
    tr, va, te = pack_clusters(clusters, frac_train, frac_val)
    if guard:
        tr, va, te = ensure_both_present(tr, va, te)
    to_glob = lambda chunks: [local_positions[c] for c in chunks]
    tr_glob = to_glob(tr)
    if nan_glob.size:
        tr_glob.append(nan_glob)
    return tr_glob, to_glob(va), to_glob(te)


def tanimoto_train_test_report(
    fps: list, valid_idx: np.ndarray, train_idx, test_idx, sample=1000, seed=0
) -> None:
    """Print the highest Tanimoto similarity of test molecules to the training set."""
    pos = {g: l for l, g in enumerate(valid_idx)}
    tr_local = [pos[g] for g in train_idx if g in pos]
    te_local = [pos[g] for g in test_idx if g in pos]
    if not tr_local or not te_local:
        return
    rng = np.random.default_rng(seed)
    if len(te_local) > sample:
        te_local = list(rng.choice(te_local, size=sample, replace=False))
    tr_fps = [fps[i] for i in tr_local]
    maxs = np.array(
        [max(DataStructs.BulkTanimotoSimilarity(fps[i], tr_fps)) for i in te_local]
    )
    print(
        "    Max Tanimoto test->train: "
        f"mean={maxs.mean():.3f} | median={np.median(maxs):.3f} | "
        f"p95={np.percentile(maxs,95):.3f} | %>0.70={(maxs>0.70).mean()*100:.1f}%"
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Create a UMAP-clustering split (.npy) for fine-tuning."
    )
    p.add_argument(
        "--data_path", default=None, help="datasets folder, e.g. ../datasets64"
    )
    p.add_argument("--dataset", default=None, help="dataset name, e.g. bace")
    p.add_argument(
        "--csv", default=None, help="CSV file, instead of data_path and dataset"
    )
    p.add_argument("--smiles_col", default="smiles")
    p.add_argument("--split_name", default="umap-0", help="-> splits/{split_name}.npy")
    p.add_argument("--out", default=None, help="output .npy path (optional)")
    p.add_argument("--frac_train", type=float, default=0.8)
    p.add_argument("--frac_val", type=float, default=0.1)
    p.add_argument("--frac_test", type=float, default=0.1)
    p.add_argument("--mode", choices=["auto", "per_class", "global"], default="auto")
    p.add_argument(
        "--n_clusters", default="20", help="a number, or 'auto' (silhouette)"
    )
    p.add_argument("--k_min", type=int, default=2)
    p.add_argument("--k_max", type=int, default=25)
    p.add_argument("--fp_bits", type=int, default=1024)
    p.add_argument("--fp_radius", type=int, default=2)
    p.add_argument("--umap_neighbors", type=int, default=100)
    p.add_argument("--umap_min_dist", type=float, default=0.0)
    p.add_argument("--umap_components", type=int, default=2)
    p.add_argument("--umap_metric", default="jaccard")
    p.add_argument("--no_guard", action="store_true", help="do not fill empty validation or test sets")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.csv:
        csv_path, out_path = args.csv, (args.out or "umap_split.npy")
    else:
        if not (args.data_path and args.dataset):
            p.error("give --csv, or both --data_path and --dataset")
        csv_path = os.path.join(args.data_path, args.dataset, f"{args.dataset}.csv")
        out_path = args.out or os.path.join(
            args.data_path, args.dataset, "splits", f"{args.split_name}.npy"
        )

    df = pd.read_csv(csv_path)
    if args.smiles_col not in df.columns:
        raise ValueError(
            f"Column '{args.smiles_col}' not found in {csv_path}. "
            f"Columns: {list(df.columns)}"
        )
    n_total = len(df)
    print(f"Read {csv_path}: {n_total} molecules")

    print(
        f"Morgan fingerprints ({args.fp_bits} bits, radius {args.fp_radius})"
    )
    fps, X, valid_idx = compute_morgan(
        df[args.smiles_col].tolist(), radius=args.fp_radius, n_bits=args.fp_bits
    )
    if len(valid_idx) < n_total:
        print(f"    Warning: {n_total - len(valid_idx)} invalid SMILES added to train.")

    label_cols = [c for c in df.columns if c != args.smiles_col]
    mode = args.mode
    if mode == "auto":
        if len(label_cols) == 1:
            vals = pd.to_numeric(df[label_cols[0]], errors="coerce")
            uniq = set(np.unique(vals.dropna().values))
            mode = "per_class" if uniq.issubset({0.0, 1.0}) else "global"
        else:
            mode = "global"
    labels = (
        pd.to_numeric(df[label_cols[0]], errors="coerce").values
        if mode == "per_class"
        else None
    )
    print(
        f"Mode: {mode}"
        + (f" (label column '{label_cols[0]}')" if mode == "per_class" else "")
    )

    umap_kwargs = dict(
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        n_components=args.umap_components,
        metric=args.umap_metric,
    )
    guard = (not args.no_guard) and (mode == "per_class")

    print(
        f"UMAP (nn={args.umap_neighbors}, min_dist={args.umap_min_dist}, "
        f"metric={args.umap_metric}), clustering, split "
        f"{args.frac_train:.0%}/{args.frac_val:.0%}/{args.frac_test:.0%}"
    )
    train_g, val_g, test_g = [], [], []
    if mode == "global":
        tr, va, te = split_one_group(
            X,
            valid_idx,
            args.n_clusters,
            umap_kwargs,
            args.frac_train,
            args.frac_val,
            args.seed,
            (args.k_min, args.k_max),
            guard=False,
        )
        train_g, val_g, test_g = tr, va, te
    else:  # cluster each class separately to keep both classes
        labels_valid = labels[valid_idx]
        for cls in np.unique(labels_valid[~np.isnan(labels_valid)]):
            mask = labels_valid == cls
            print(f"    Class {int(cls)}: {int(mask.sum())} molecules")
            tr, va, te = split_one_group(
                X[mask],
                valid_idx[mask],
                args.n_clusters,
                umap_kwargs,
                args.frac_train,
                args.frac_val,
                args.seed,
                (args.k_min, args.k_max),
                guard,
            )
            train_g += tr
            val_g += va
            test_g += te
        nan_glob = valid_idx[np.isnan(labels_valid)]  # missing labels go to train
        if len(nan_glob):
            train_g.append(nan_glob)

    cat = lambda chunks: np.concatenate(chunks) if chunks else np.array([], dtype=int)
    train_idx, val_idx, test_idx = cat(train_g), cat(val_g), cat(test_g)
    invalid = np.setdiff1d(np.arange(n_total), valid_idx)
    if len(invalid):
        train_idx = np.concatenate([train_idx, invalid])
    train_idx, val_idx, test_idx = (
        np.sort(train_idx.astype(int)),
        np.sort(val_idx.astype(int)),
        np.sort(test_idx.astype(int)),
    )

    allidx = np.concatenate([train_idx, val_idx, test_idx])
    assert (
        len(allidx) == n_total and len(np.unique(allidx)) == n_total
    ), "missing or repeated rows across sets"
    print(
        f"Sizes: train={len(train_idx)} ({len(train_idx)/n_total:.1%}) | "
        f"val={len(val_idx)} ({len(val_idx)/n_total:.1%}) | "
        f"test={len(test_idx)} ({len(test_idx)/n_total:.1%})"
    )
    if mode == "per_class":
        for nm, ix in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            y = pd.to_numeric(df[label_cols[0]], errors="coerce").values[ix]
            y = y[~np.isnan(y)]
            if len(y):
                print(
                    f"    {nm}: positive fraction = {y.mean():.3f} ({int(y.sum())}/{len(y)})"
                )
    tanimoto_train_test_report(fps, valid_idx, train_idx, test_idx, seed=args.seed)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.save(out_path, np.array([train_idx, val_idx, test_idx], dtype=object))
    name = os.path.splitext(os.path.basename(out_path))[0]
    print(f"Saved {out_path}\nFine-tune with: --split {name}")
    chk = np.load(out_path, allow_pickle=True)  # reload to check the file
    print(
        f"Check: train={len(chk[0])}, val={len(chk[1])}, test={len(chk[2])}"
    )


if __name__ == "__main__":
    main()
