"""
================================================================================
 TẠO UMAP SPLIT CHO KPGT (MoleculeNet)  —  make_umap_split_kpgt.py
================================================================================

MỤC ĐÍCH
    Khi finetune, KPGT chỉ ĐỌC một file split có sẵn:
        {data_path}/{dataset}/splits/{split_name}.npy
    File này là object array 3 phần tử [train_idxs, val_idxs, test_idxs] (chỉ số
    dòng trong {dataset}.csv). Vì vậy `--split scaffold-0` = đọc scaffold-0.npy.
    Muốn đổi sang UMAP split, ta chỉ cần TẠO file `umap-0.npy` cùng định dạng,
    rồi finetune với `--split umap-0`. KHÔNG sửa code KPGT.

PHƯƠNG PHÁP (chạy tuần tự, xem hàm main bên dưới)
    BƯỚC 1: Đọc file CSV (cột 'smiles' + (các) cột nhãn).
    BƯỚC 2: Tính Morgan fingerprint (mặc định 1024 bit, radius 2  — theo bài [24]).
    BƯỚC 3: Chọn chế độ chia:
              - per_class : phân loại đơn nhiệm nhị phân -> cluster RIÊNG từng lớp
                            (giữ tỉ lệ lớp, ROC-AUC luôn tính được).
              - global    : đa nhiệm / hồi quy -> cluster TOÀN BỘ (task-agnostic).
    BƯỚC 4: UMAP giảm chiều (n_neighbors=100, min_dist=0.0 — theo [24])
              + Agglomerative (Ward) clustering.
    BƯỚC 5: Gán NGUYÊN cụm vào train/val/test theo tỉ lệ 80/10/10
              (logic DeepChem ScaffoldSplitter; có chốt chặn cân bằng lớp).
    BƯỚC 6: Kiểm tra hợp lệ + in báo cáo (kích thước, tỉ lệ lớp, Tanimoto).
    BƯỚC 7: Lưu file .npy đúng định dạng KPGT.

THAM SỐ MẶC ĐỊNH bám theo bài [24] "On the Best Way to Cluster NCI-60 Molecules"
(Hernández-Hernández & Ballester, 2023): Morgan 1024/r2, UMAP nn=100/min_dist=0.0,
agglomerative Ward, số cụm chọn bằng silhouette khi `--n_clusters auto`.

CÁCH CHẠY
    pip install rdkit umap-learn scikit-learn pandas numpy

    for s in 0 1 2; python umap_split.py --data_path ../benchmark1/ --dataset bace --split_name umap-$s --seed $s; end

    python finetune.py --config base --model_path ../models/pretrained/base/base.pth \
        --dataset bace --data_path ../datasets/ --dataset_type classification \
        --metric rocauc --split umap-0 --weight_decay 0 --dropout 0 --lr 3e-5
================================================================================
"""

import argparse
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


# ============================================================================ #
#  BƯỚC 2 — FINGERPRINT
# ============================================================================ #
def compute_morgan(
    smiles_list: List[str], radius: int = 2, n_bits: int = 1024
) -> Tuple[list, np.ndarray, np.ndarray]:
    """Tính Morgan fingerprint cho danh sách SMILES.

    Trả về:
        fps       : list[ExplicitBitVect] — để tính Tanimoto (RDKit)
        X         : np.ndarray (N, n_bits) uint8 — đầu vào cho UMAP
        valid_idx : np.ndarray — VỊ TRÍ dòng (trong df gốc) parse được SMILES
    """
    fps, rows, valid_idx = [], [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue  # SMILES lỗi -> bỏ qua ở đây, sẽ dồn vào train sau
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        fps.append(fp)
        rows.append(arr)
        valid_idx.append(i)
    if not rows:
        raise ValueError("Không parse được SMILES nào — kiểm tra lại cột SMILES.")
    return fps, np.vstack(rows), np.array(valid_idx)


# ============================================================================ #
#  BƯỚC 4 — UMAP GIẢM CHIỀU + AGGLOMERATIVE CLUSTERING
# ============================================================================ #
def umap_embed(X: np.ndarray, umap_kwargs: dict, seed: int) -> np.ndarray:
    """Giảm chiều fingerprint bằng UMAP (metric=jaccard hợp với FP nhị phân)."""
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
    """Agglomerative (Ward) clustering. Dataset lớn (>10k) dùng ràng buộc
    connectivity kNN để khỏi tốn O(n^2) bộ nhớ."""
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
    """Chọn số cụm theo silhouette khi quét k_min..k_max (cách bài [24] dùng).
    Lấy mẫu tối đa 4000 điểm để tính nhanh."""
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
    print(f"    silhouette chọn k={best_k} (score={best_s:.3f})")
    return best_k


def cluster_for_split(
    coords: np.ndarray, k_request: int, frac_train: float
) -> np.ndarray:
    """Cluster, nhưng TỰ TĂNG k nếu cụm lớn nhất quá to (> frac_train*n) khiến
    không chia nổi tỉ lệ — cần cho dataset có một vùng/scaffold áp đảo."""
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


# ============================================================================ #
#  BƯỚC 5 — GÁN CỤM VÀO TRAIN / VAL / TEST
# ============================================================================ #
def pack_clusters(
    clusters: np.ndarray, frac_train: float, frac_val: float
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Xếp cụm theo kích thước giảm dần, đổ vào train tới ngưỡng frac_train, rồi
    val tới frac_val, còn lại test — y hệt DeepChem ScaffoldSplitter (để so sánh
    công bằng với scaffold-0). Trả về DANH SÁCH cụm (mảng chỉ số cục bộ) mỗi tập."""
    n = len(clusters)
    train_cut = frac_train * n
    val_cut = (frac_train + frac_val) * n
    uniq, counts = np.unique(clusters, return_counts=True)
    order = np.argsort(-counts)  # cụm lớn nhất trước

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
    """Chốt chặn: nếu val/test rỗng, lấy cụm NHỎ NHẤT từ pool nào còn >1 cụm
    chuyển sang -> mỗi tập đều có mặt lớp đó (ROC-AUC luôn tính được)."""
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
    """Chạy BƯỚC 4 + 5 cho MỘT nhóm (toàn bộ dữ liệu, hoặc 1 lớp).
    Trả về (train, val, test) — danh sách mảng VỊ TRÍ TOÀN CỤC (trong df gốc)."""
    # 4a) UMAP
    coords = umap_embed(X_sub, umap_kwargs, seed)
        # Loại điểm bị UMAP ngắt kết nối (tọa độ NaN/inf) -> dồn vào train
    finite = np.isfinite(coords).all(axis=1)
    nan_glob = local_positions[~finite]
    if nan_glob.size:
        print(f"    Cảnh báo: {nan_glob.size} điểm UMAP ngắt kết nối (NaN) -> dồn vào train.")
    coords = coords[finite]
    local_positions = local_positions[finite]
    # 4b) chọn số cụm
    if isinstance(n_clusters, str) and n_clusters == "auto":
        frac_test = max(1e-9, 1.0 - frac_train - frac_val)
        k = select_k_silhouette(coords, k_range[0], k_range[1], seed)
        k = max(k, int(np.ceil(2.0 / min(frac_val, frac_test))))  # sàn để chia được
        print(f"    -> dùng k={k} cho việc chia")
    else:
        k = int(n_clusters)
    clusters = cluster_for_split(coords, k, frac_train)
    # 5) đóng gói + chốt chặn
    tr, va, te = pack_clusters(clusters, frac_train, frac_val)
    if guard:
        tr, va, te = ensure_both_present(tr, va, te)
    to_glob = lambda chunks: [local_positions[c] for c in chunks]
    tr_glob = to_glob(tr)
    if nan_glob.size:
        tr_glob.append(nan_glob)
    return tr_glob, to_glob(va), to_glob(te)


# ============================================================================ #
#  BƯỚC 6 — BÁO CÁO KHÁC BIỆT CẤU TRÚC TRAIN/TEST
# ============================================================================ #
def tanimoto_train_test_report(
    fps: list, valid_idx: np.ndarray, train_idx, test_idx, sample=1000, seed=0
) -> None:
    """Với mỗi phân tử test, in Tanimoto LỚN NHẤT tới tập train (giống Fig.2b của
    bài báo: càng thấp -> train/test càng khác biệt -> benchmark càng khó)."""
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


# ============================================================================ #
#  HÀM CHÍNH — CHẠY 7 BƯỚC TUẦN TỰ
# ============================================================================ #
def main() -> None:
    # ---- Đọc tham số dòng lệnh ----
    p = argparse.ArgumentParser(
        description="Tạo UMAP split (.npy) tương thích KPGT cho MoleculeNet "
        "(mặc định theo bài [24] + tinh chỉnh an toàn cho KPGT)."
    )
    p.add_argument(
        "--data_path", default=None, help="Thư mục datasets KPGT (vd ../datasets/)"
    )
    p.add_argument("--dataset", default=None, help="Tên dataset (vd bace, bbbp)")
    p.add_argument(
        "--csv", default=None, help="(thay cho data_path/dataset) CSV trực tiếp"
    )
    p.add_argument("--smiles_col", default="smiles")
    p.add_argument("--split_name", default="umap-0", help="-> splits/{split_name}.npy")
    p.add_argument("--out", default=None, help="(tuỳ chọn) ghi đè đường dẫn .npy")
    p.add_argument("--frac_train", type=float, default=0.8)
    p.add_argument("--frac_val", type=float, default=0.1)
    p.add_argument("--frac_test", type=float, default=0.1)
    p.add_argument("--mode", choices=["auto", "per_class", "global"], default="auto")
    p.add_argument(
        "--n_clusters", default="20", help="số nguyên, hoặc 'auto' (silhouette)"
    )
    p.add_argument("--k_min", type=int, default=2)
    p.add_argument("--k_max", type=int, default=25)
    p.add_argument("--fp_bits", type=int, default=1024)  # [24]
    p.add_argument("--fp_radius", type=int, default=2)  # [24]
    p.add_argument("--umap_neighbors", type=int, default=100)  # [24]
    p.add_argument("--umap_min_dist", type=float, default=0.0)  # [24]
    p.add_argument("--umap_components", type=int, default=2)
    p.add_argument("--umap_metric", default="jaccard")
    p.add_argument("--no_guard", action="store_true", help="Tắt chốt chặn cân bằng lớp")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    # Xác định đường dẫn CSV vào và file .npy ra
    if args.csv:
        csv_path, out_path = args.csv, (args.out or "umap_split.npy")
    else:
        if not (args.data_path and args.dataset):
            p.error("Cần --csv, hoặc cả --data_path và --dataset.")
        csv_path = os.path.join(args.data_path, args.dataset, f"{args.dataset}.csv")
        out_path = args.out or os.path.join(
            args.data_path, args.dataset, "splits", f"{args.split_name}.npy"
        )

    # ===================== BƯỚC 1: ĐỌC CSV =====================
    df = pd.read_csv(csv_path)
    if args.smiles_col not in df.columns:
        raise ValueError(
            f"Không thấy cột '{args.smiles_col}' trong {csv_path}. "
            f"Cột hiện có: {list(df.columns)}"
        )
    n_total = len(df)
    print(f"[BƯỚC 1] Đọc {csv_path}: {n_total} phân tử")

    # ===================== BƯỚC 2: MORGAN FINGERPRINT =====================
    print(
        f"[BƯỚC 2] Morgan fingerprint ({args.fp_bits} bit, radius {args.fp_radius})..."
    )
    fps, X, valid_idx = compute_morgan(
        df[args.smiles_col].tolist(), radius=args.fp_radius, n_bits=args.fp_bits
    )
    if len(valid_idx) < n_total:
        print(f"    Cảnh báo: {n_total - len(valid_idx)} SMILES lỗi -> dồn vào train.")

    # ===================== BƯỚC 3: CHỌN CHẾ ĐỘ =====================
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
        f"[BƯỚC 3] Chế độ = {mode}"
        + (f" (cột nhãn '{label_cols[0]}')" if mode == "per_class" else "")
    )

    umap_kwargs = dict(
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        n_components=args.umap_components,
        metric=args.umap_metric,
    )
    guard = (not args.no_guard) and (mode == "per_class")

    # ============== BƯỚC 4+5: UMAP -> CLUSTER -> CHIA ==============
    print(
        f"[BƯỚC 4+5] UMAP (nn={args.umap_neighbors}, min_dist={args.umap_min_dist}, "
        f"metric={args.umap_metric}) -> agglomerative -> chia "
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
    else:  # per_class: cluster RIÊNG từng lớp để giữ tỉ lệ lớp
        labels_valid = labels[valid_idx]
        for cls in np.unique(labels_valid[~np.isnan(labels_valid)]):
            mask = labels_valid == cls
            print(f"    Lớp {int(cls)}: {int(mask.sum())} phân tử")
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
        nan_glob = valid_idx[np.isnan(labels_valid)]  # nhãn NaN -> train
        if len(nan_glob):
            train_g.append(nan_glob)

    # Gộp các cụm -> mảng chỉ số; SMILES lỗi dồn vào train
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

    # ===================== BƯỚC 6: KIỂM TRA + BÁO CÁO =====================
    allidx = np.concatenate([train_idx, val_idx, test_idx])
    assert (
        len(allidx) == n_total and len(np.unique(allidx)) == n_total
    ), "Index bị thiếu/trùng giữa các tập!"
    print(
        f"[BƯỚC 6] Kích thước: train={len(train_idx)} ({len(train_idx)/n_total:.1%}) | "
        f"val={len(val_idx)} ({len(val_idx)/n_total:.1%}) | "
        f"test={len(test_idx)} ({len(test_idx)/n_total:.1%})"
    )
    if mode == "per_class":
        for nm, ix in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            y = pd.to_numeric(df[label_cols[0]], errors="coerce").values[ix]
            y = y[~np.isnan(y)]
            if len(y):
                print(
                    f"    {nm}: tỉ lệ lớp dương = {y.mean():.3f} ({int(y.sum())}/{len(y)})"
                )
    tanimoto_train_test_report(fps, valid_idx, train_idx, test_idx, seed=args.seed)

    # ===================== BƯỚC 7: LƯU FILE .npy =====================
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.save(out_path, np.array([train_idx, val_idx, test_idx], dtype=object))
    name = os.path.splitext(os.path.basename(out_path))[0]
    print(f"[BƯỚC 7] Đã lưu -> {out_path}\n           Finetune với:  --split {name}")
    chk = np.load(out_path, allow_pickle=True)  # tự kiểm tra đúng cách KPGT đọc
    print(
        f"           Tự kiểm tra: train={len(chk[0])}, val={len(chk[1])}, test={len(chk[2])}"
    )


if __name__ == "__main__":
    main()
