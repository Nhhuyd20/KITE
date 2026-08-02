# src/data/period_group_config.py
import json
import os

PERIOD_GROUP_JSON_PATH = "/home/labhhc5/Documents/workspace/D20/HHuy/HHuy2/KPGT_final/KGGraph/Data/feature/period_group_data.json" # <<< KIỂM TRA LẠI ĐƯỜNG DẪN
PERIOD_GROUP_DATA = {}
PG_MAP = {}
N_PG_COMBINATIONS = 0

try:
    if os.path.exists(PERIOD_GROUP_JSON_PATH):
        with open(PERIOD_GROUP_JSON_PATH, 'r', encoding='utf-8') as f:
            PERIOD_GROUP_DATA = json.load(f)
        print(f"Đã tải thành công dữ liệu chu kỳ/nhóm từ {PERIOD_GROUP_JSON_PATH}")
    else:
        print(f"LỖI: Không tìm thấy file {PERIOD_GROUP_JSON_PATH}.")
        PERIOD_GROUP_DATA = None
except Exception as e:
    print(f"LỖI khi đọc file JSON: {e}")
    PERIOD_GROUP_DATA = None

def _build_period_group_map(data_dict):
    if data_dict is None: return {}, 0
    unique_pg_pairs = set()
    for symbol, pg_list in data_dict.items():
        if isinstance(pg_list, list) and len(pg_list) == 2:
            period, group = pg_list[0], pg_list[1]
            group_processed = group if group is not None else 0
            if period is not None: unique_pg_pairs.add((period, group_processed))
    sorted_pairs = sorted(list(unique_pg_pairs))
    pg_map = {pair: i for i, pair in enumerate(sorted_pairs)}
    n_combinations = len(pg_map)
    print(f"Đã tạo bản đồ cho {n_combinations} tổ hợp chu kỳ/nhóm duy nhất.")
    return pg_map, n_combinations

if PERIOD_GROUP_DATA:
    PG_MAP, N_PG_COMBINATIONS = _build_period_group_map(PERIOD_GROUP_DATA)
else:
    print("Sử dụng giá trị mặc định do lỗi tải dữ liệu PG.")
    # Có thể định nghĩa PG_MAP và N_PG_COMBINATIONS mặc định ở đây nếu muốn
    PG_MAP = {}
    N_PG_COMBINATIONS = 0

N_ATOM_TYPES = N_PG_COMBINATIONS
print(f"N_ATOM_TYPES (số tổ hợp PG duy nhất) = {N_ATOM_TYPES}")

# Có thể thêm ID cho trường hợp không xác định nếu muốn xử lý lỗi tra cứu map
# UNKNOWN_PG_ID = N_ATOM_TYPES 
# PG_MAP[(-1, -1)] = UNKNOWN_PG_ID
# N_ATOM_TYPES += 1 # Cập nhật lại nếu thêm ID unknown