"""Load the period/group lookup used to construct KITE atom features."""

import json
import os
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
PERIOD_GROUP_JSON_PATH = os.environ.get(
    "KITE_PERIOD_GROUP_JSON",
    str(_REPO_ROOT / "KGGraph" / "Data" / "feature" / "period_group_data.json"),
)

try:
    with open(PERIOD_GROUP_JSON_PATH, encoding="utf-8") as source:
        PERIOD_GROUP_DATA = json.load(source)
except (OSError, ValueError) as error:
    raise RuntimeError(f"Cannot load KITE period/group data from {PERIOD_GROUP_JSON_PATH}") from error


def _build_period_group_map(data_dict):
    unique_pg_pairs = set()
    for pg_list in data_dict.values():
        if isinstance(pg_list, list) and len(pg_list) == 2:
            period, group = pg_list
            if period is not None:
                unique_pg_pairs.add((period, group if group is not None else 0))
    return {pair: index for index, pair in enumerate(sorted(unique_pg_pairs))}


PG_MAP = _build_period_group_map(PERIOD_GROUP_DATA)
N_PG_COMBINATIONS = len(PG_MAP)
N_ATOM_TYPES = N_PG_COMBINATIONS
