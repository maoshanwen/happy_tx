"""Offline data profiling for sparse/dense user features and item popularity.

Usage:
    python analyze_data_profile.py \
        --data_dir ./data_sample_1000 \
        --output_dir ./analysis_out

Outputs:
    - user_feature_profile.json
    - item_popularity.json

The script is intentionally conservative and only reports robust statistics:
- user int feature non-zero row ratio (row-level presence)
- user int feature unique value count (scalar/list flattened)
- user dense feature average length and non-zero value ratio
- item_id count and hot/mid/cold bucket assignment by quantile on frequency
"""

import argparse
import glob
import json
import os
from collections import Counter
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq


def _safe_to_pylist(column):
    try:
        return column.to_pylist()
    except Exception:
        return []


def build_profile(data_dir: str, hot_q: float, cold_q: float) -> Dict[str, object]:
    parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")

    user_int_nonzero_rows: Counter = Counter()
    user_int_total_rows: Counter = Counter()
    user_int_unique_values: Dict[str, set] = {}

    user_dense_total_len: Counter = Counter()
    user_dense_nonzero_values: Counter = Counter()
    user_dense_total_values: Counter = Counter()

    item_counter: Counter = Counter()

    total_rows = 0

    for fp in parquet_files:
        pf = pq.ParquetFile(fp)
        for rg_idx in range(pf.metadata.num_row_groups):
            table = pf.read_row_group(rg_idx)
            names = table.schema.names

            if "item_id" not in names:
                continue

            rows = table.num_rows
            total_rows += rows

            item_ids = table.column(names.index("item_id")).to_numpy(zero_copy_only=False)
            item_counter.update(int(x) for x in item_ids)

            for name in names:
                if name.startswith("user_int_feats_"):
                    col = table.column(names.index(name))
                    data = _safe_to_pylist(col)
                    user_int_total_rows[name] += rows
                    if name not in user_int_unique_values:
                        user_int_unique_values[name] = set()

                    for v in data:
                        if isinstance(v, list):
                            has_nonzero = False
                            for x in v:
                                xi = int(x) if x is not None else 0
                                if xi != 0:
                                    has_nonzero = True
                                    user_int_unique_values[name].add(xi)
                            if has_nonzero:
                                user_int_nonzero_rows[name] += 1
                        else:
                            xi = int(v) if v is not None else 0
                            if xi != 0:
                                user_int_nonzero_rows[name] += 1
                                user_int_unique_values[name].add(xi)

                elif name.startswith("user_dense_feats_"):
                    col = table.column(names.index(name))
                    data = _safe_to_pylist(col)
                    for v in data:
                        if isinstance(v, list):
                            user_dense_total_len[name] += len(v)
                            if len(v) > 0:
                                arr = np.asarray(v, dtype=np.float32)
                                user_dense_nonzero_values[name] += int(np.count_nonzero(arr))
                                user_dense_total_values[name] += int(arr.size)
                        else:
                            # Dense columns should be list<float>; keep fallback robust.
                            fv = float(v) if v is not None else 0.0
                            user_dense_total_len[name] += 1
                            user_dense_total_values[name] += 1
                            if fv != 0.0:
                                user_dense_nonzero_values[name] += 1

    # User int profile.
    user_int_profile = {}
    for name in sorted(user_int_total_rows.keys()):
        total = int(user_int_total_rows[name])
        nz = int(user_int_nonzero_rows[name])
        user_int_profile[name] = {
            "nonzero_row_ratio": (nz / total) if total > 0 else 0.0,
            "unique_nonzero_values": len(user_int_unique_values.get(name, set())),
            "total_rows": total,
        }

    # User dense profile.
    user_dense_profile = {}
    for name in sorted(user_dense_total_values.keys()):
        total_vals = int(user_dense_total_values[name])
        nz_vals = int(user_dense_nonzero_values[name])
        total_len = int(user_dense_total_len[name])
        user_dense_profile[name] = {
            "avg_len_per_row": (total_len / total_rows) if total_rows > 0 else 0.0,
            "nonzero_value_ratio": (nz_vals / total_vals) if total_vals > 0 else 0.0,
            "total_values": total_vals,
        }

    # Item popularity buckets.
    item_counts = np.array(list(item_counter.values()), dtype=np.int64)
    if len(item_counts) == 0:
        hot_threshold = 0
        cold_threshold = 0
    else:
        hot_threshold = int(np.quantile(item_counts, hot_q))
        cold_threshold = int(np.quantile(item_counts, cold_q))

    item_bucket = {}
    for item_id, cnt in item_counter.items():
        if cnt >= hot_threshold:
            b = "hot"
        elif cnt <= cold_threshold:
            b = "cold"
        else:
            b = "mid"
        item_bucket[str(int(item_id))] = b

    return {
        "meta": {
            "rows": int(total_rows),
            "num_items": int(len(item_counter)),
            "hot_quantile": hot_q,
            "cold_quantile": cold_q,
            "hot_threshold": int(hot_threshold),
            "cold_threshold": int(cold_threshold),
        },
        "user_int_profile": user_int_profile,
        "user_dense_profile": user_dense_profile,
        "item_count": {str(int(k)): int(v) for k, v in item_counter.items()},
        "item_bucket": item_bucket,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline data profiling")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--hot_quantile", type=float, default=0.9)
    parser.add_argument("--cold_quantile", type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    profile = build_profile(args.data_dir, args.hot_quantile, args.cold_quantile)

    user_profile_out = {
        "meta": profile["meta"],
        "user_int_profile": profile["user_int_profile"],
        "user_dense_profile": profile["user_dense_profile"],
    }
    with open(os.path.join(args.output_dir, "user_feature_profile.json"), "w") as f:
        json.dump(user_profile_out, f, indent=2)

    item_pop_out = {
        "meta": profile["meta"],
        "item_count": profile["item_count"],
        "item_bucket": profile["item_bucket"],
    }
    with open(os.path.join(args.output_dir, "item_popularity.json"), "w") as f:
        json.dump(item_pop_out, f, indent=2)

    print("Wrote:")
    print(os.path.join(args.output_dir, "user_feature_profile.json"))
    print(os.path.join(args.output_dir, "item_popularity.json"))


if __name__ == "__main__":
    main()
