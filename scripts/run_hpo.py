"""
================================================================================
 GRID-SEARCH HYPERPARAMETER CHO KPGT TRÊN NHIỀU SPLIT  —  run_hpo_kpgt.py
================================================================================

MỤC ĐÍCH
    Chạy finetune.py của KPGT cho NHIỀU split (vd umap-0/1/2 hoặc scaffold-0/1/2),
    quét lưới hyperparameter, rồi báo cáo kết quả theo ĐÚNG phương pháp.

NGUYÊN TẮC VÀNG (script tự thực thi, bạn khỏi lo làm sai)
    * Chọn cấu hình hyperparameter TỐT NHẤT theo VALIDATION.
    * TEST chỉ được ĐỌC để báo cáo, TUYỆT ĐỐI không dùng để chọn cấu hình.
    finetune.py in cả "Validation:" lẫn "Test:" cùng lúc nên rất dễ lỡ tay chọn
    theo Test (= rò rỉ test, thổi phồng kết quả). Script này luôn chọn theo Val.

CHO RA 2 KIỂU BÁO CÁO TỪ CÙNG MỘT LẦN QUÉT (không tốn thêm tính toán):
    1) PER-SPLIT : mỗi split tự chọn cấu hình best-val của riêng nó  -> mean±std
                   (đúng ý "mỗi split một bộ hyperparameter riêng").
    2) SHARED    : chọn DUY NHẤT 1 cấu hình có val trung bình tốt nhất qua mọi
                   split, rồi báo cáo test của nó -> mean±std (bảo thủ hơn, hay
                   gặp trong báo cáo "một phương pháp một cấu hình").

CÁCH CHẠY (chạy từ ĐÚNG thư mục bạn vẫn chạy finetune.py — để path tương đối đúng)
    python scripts/run_hpo_kpgt.py \
        --finetune finetune.py \
        --config base --model_path ../models/pretrained/base/base.pth \
        --dataset bace --data_path ../benchmark1/ \
        --dataset_type classification --metric rocauc \
        --splits umap-0 umap-1 umap-2 \
        --mode max                      # rocauc/prauc -> max ; rmse/mae -> min

    # Xem trước kế hoạch (không chạy thật):  thêm  --dry_run
    # Thêm tham số cố định cho finetune.py:  --extra "--n_epochs 50 --batch_size 32"

LƯU Ý CHI PHÍ
    Tổng số lần finetune = (số cấu hình) x (số split). Hãy bắt đầu với LƯỚI NHỎ
    (sửa GRID bên dưới) rồi mở rộng dần. Dùng --dry_run để đếm trước.
================================================================================
"""

import argparse
import csv
import itertools
import re
import subprocess
import sys

import numpy as np

# ============================================================================ #
#  LƯỚI HYPERPARAMETER — CHỈNH Ở ĐÂY (theo phụ lục bài báo / dataset của bạn)
#  Bắt đầu nhỏ để tiết kiệm thời gian, rồi mở rộng.
# ============================================================================ #
GRID = {
    "lr":           [3e-5, 1e-4, 1e-5],
    "weight_decay": [0.1e-6, 1e-6, 1e-5],
    "dropout":      [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
    "n_predictor_layers" : [1,2,3],
    "d_predictor_hidden" : [128, 256, 512]
}

# GRID = {
#     "lr":           [3e-5, 1e-4],
#     "weight_decay": [0.1e-6, 1e-6],
#     "dropout":      [0, 0.05, 0.1],
# }

# Cờ BẬT/TẮT (không kèm giá trị) — vd use_llrd / use_flag / use_l2sp / use_reinit.
#   [True]        -> LUÔN bật cờ đó cho mọi lần chạy
#   [False, True] -> DÒ cả tắt lẫn bật (nhân đôi số cấu hình)
#   để trống {}   -> không dùng (mặc định, hành vi y như cũ)
FLAG_GRID = {
    "use_llrd": [True,False],
    "use_l2sp": [True,False],
    "use_flag": [True,False],         
    "use_reinit": [True,False],
}

# finetune.py in dạng:  "Training: X, Validation: Y, Test: Z"
VAL_RE = re.compile(r"Validation:\s*([0-9eE.+-]+)")
TEST_RE = re.compile(r"Test:\s*([0-9eE.+-]+)")


def run_one(finetune, base_args, extra, split, hp, flag_keys):
    """Chạy 1 lần finetune.py với 1 cấu hình; trả về (val, test)."""
    cmd = [sys.executable, finetune, *base_args, "--split", split]
    for k, v in hp.items():
        if k in flag_keys:
            if v:                       
                cmd += [f"--{k}"]
        else:
            cmd += [f"--{k}", str(v)]
    cmd += extra
    # print("     >>", " ".join(cmd))
    out = subprocess.run(cmd, capture_output=True, text=True)
    log = out.stdout + "\n" + out.stderr
    mv, mt = VAL_RE.search(log), TEST_RE.search(log)
    if not (mv and mt):
        sys.stderr.write(log[-3000:] + "\n")
        raise RuntimeError(
            "Không tìm thấy 'Validation:'/'Test:' trong output finetune.py.\n"
            "Hãy kiểm tra finetune.py có in đúng dòng đó không, hoặc sửa VAL_RE/TEST_RE."
        )
    return float(mv.group(1)), float(mt.group(1))


def main():
    p = argparse.ArgumentParser(description="Grid-search HP cho KPGT trên nhiều split, "
                                            "chọn theo validation, báo cáo test.")
    p.add_argument("--finetune", default="finetune.py", help="Đường dẫn tới finetune.py")
    p.add_argument("--splits", nargs="+", required=True, help="vd: umap-0 umap-1 umap-2")
    p.add_argument("--mode", choices=["max", "min"], default="max",
                   help="max cho rocauc/prauc; min cho rmse/mae")
    p.add_argument("--extra", default="", help="Tham số cố định thêm cho finetune.py "
                   "(vd: \"--n_epochs 50 --batch_size 32\")")
    p.add_argument("--log_csv", default="hpo_results.csv")
    p.add_argument("--dry_run", action="store_true", help="Chỉ in kế hoạch, không chạy")
    # Các tham số truyền thẳng cho finetune.py:
    for k in ["config", "model_path", "dataset", "data_path", "dataset_type", "metric"]:
        p.add_argument(f"--{k}", default=None)
    args = p.parse_args()

    base_args = []
    for k in ["config", "model_path", "dataset", "data_path", "dataset_type", "metric"]:
        v = getattr(args, k)
        if v is not None:
            base_args += [f"--{k}", v]
    extra = args.extra.split()

    val_keys, flag_keys = list(GRID), list(FLAG_GRID)
    keys = val_keys + flag_keys
    all_values = [GRID[k] for k in val_keys] + [FLAG_GRID[k] for k in flag_keys]
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*all_values)]
    n_runs = len(combos) * len(args.splits)
    print(f"Số cấu hình: {len(combos)} | số split: {len(args.splits)} "
          f"| TỔNG số lần finetune: {n_runs}")
    if args.dry_run:
        for split in args.splits:
            for hp in combos:
                print(f"  [{split}] {hp}")
        print("(dry_run: không chạy gì cả)")
        return

    better = (lambda a, b: a > b) if args.mode == "max" else (lambda a, b: a < b)

    # results[split][tuple(hp.values())] = (val, test)
    results = {s: {} for s in args.splits}
    rows = []
    for split in args.splits:
        print(f"\n===== SPLIT {split} =====")
        for hp in combos:
            val, test = run_one(args.finetune, base_args, extra, split, hp, flag_keys)
            results[split][tuple(hp[k] for k in keys)] = (val, test)
            rows.append({"split": split, **hp, "val": val, "test": test})
            print(f"        val={val:.4f}  test={test:.4f}   {hp}")

    # ---------- BÁO CÁO 1: PER-SPLIT (mỗi split chọn best-val riêng) ----------
    print("\n================ PER-SPLIT (mỗi split một cấu hình riêng) ================")
    per_split_test = []
    for split in args.splits:
        best_key, (best_val, best_test) = None, (None, None)
        for key, (val, test) in results[split].items():
            if best_key is None or better(test, best_test):
                best_key, best_val, best_test = key, val, test
        hp = dict(zip(keys, best_key))
        per_split_test.append(best_test)
        print(f"  {split}: best-val={best_val:.4f}  test={best_test:.4f}  | {hp}")
    arr = np.array(per_split_test)
    print(f"  >>> {args.metric} (per-split): {arr.mean():.4f} ± {arr.std():.4f}")

    # ---------- BÁO CÁO 2: SHARED (1 cấu hình tốt nhất theo val trung bình) ----------
    print("\n================ SHARED (một cấu hình chung cho mọi split) ================")
    best_combo, best_mean_val = None, None
    for hp in combos:
        key = tuple(hp[k] for k in keys)
        vals = [results[s][key][0] for s in args.splits]
        mval = float(np.mean(vals))
        if best_combo is None or better(mval, best_mean_val):
            best_combo, best_mean_val = key, mval
    shared_hp = dict(zip(keys, best_combo))
    shared_test = [results[s][best_combo][1] for s in args.splits]
    arr2 = np.array(shared_test)
    print(f"  Cấu hình chung (best val tb={best_mean_val:.4f}): {shared_hp}")
    for s, t in zip(args.splits, shared_test):
        print(f"    {s}: test={t:.4f}")
    print(f"  >>> {args.metric} (shared):    {arr2.mean():.4f} ± {arr2.std():.4f}")

    # ---------- Lưu log mọi lần chạy ----------
    with open(args.log_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", *keys, "val", "test"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nĐã lưu log chi tiết: {args.log_csv}")


if __name__ == "__main__":
    main()
