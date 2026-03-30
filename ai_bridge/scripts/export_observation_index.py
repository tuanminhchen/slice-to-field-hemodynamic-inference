#!/usr/bin/env python3
"""
扫描 observation_samples/obs_sample_*.npz，生成 observation_index.csv / .json。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import utils_observation as uo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成 observation 数据集索引")
    p.add_argument(
        "--obs-dir",
        type=Path,
        default=uo.OBSERVATION_SAMPLES_DIR,
    )
    p.add_argument(
        "--csv-out",
        type=Path,
        default=uo.OBSERVATION_INDEX_CSV,
    )
    p.add_argument(
        "--json-out",
        type=Path,
        default=uo.OBSERVATION_INDEX_JSON,
    )
    return p.parse_args()


def _item(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return x.item()
        if x.size == 1:
            return x.item()
    if isinstance(x, np.generic):
        return x.item()
    return x


def row_from_obs_npz(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=True) as z:
        source_file = str(_item(z["source_sample_file"]))
        case_name = str(_item(z["case_name"]))
        target_time = float(_item(z["target_time"]))
        actual_time = float(_item(z["actual_time"]))
        n_cells = int(z["target_U"].shape[0])
        n_obs_v = int(z["obs_velocity_indices"].shape[0])
        n_obs_p = int(z["obs_pressure_indices"].shape[0])

    return {
        "obs_sample_file": path.name,
        "source_sample_file": source_file,
        "case_name": case_name,
        "target_time": target_time,
        "actual_time": actual_time,
        "n_cells": n_cells,
        "n_obs_velocity": n_obs_v,
        "n_obs_pressure": n_obs_p,
        "obs_sample_path": str(path.resolve()),
    }


def main() -> int:
    args = parse_args()
    files = sorted(args.obs_dir.glob("obs_sample_*.npz"))
    if not files:
        print(f"未找到 observation 样本：{args.obs_dir}", file=sys.stderr)
        return 1

    rows: List[Dict[str, Any]] = []
    for p in files:
        try:
            rows.append(row_from_obs_npz(p))
        except Exception as e:
            print(f"[警告] 跳过 {p}: {e}", file=sys.stderr)

    if not rows:
        return 1

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "obs_sample_file",
        "source_sample_file",
        "case_name",
        "target_time",
        "actual_time",
        "n_cells",
        "n_obs_velocity",
        "n_obs_pressure",
        "obs_sample_path",
    ]
    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})

    payload = {
        "n_samples": len(rows),
        "observation_samples_root": str(args.obs_dir.resolve()),
        "entries": rows,
    }
    args.json_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"索引：{len(rows)} 条 -> {args.csv_out} , {args.json_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
