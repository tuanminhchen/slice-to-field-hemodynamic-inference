#!/usr/bin/env python3
"""
扫描 datasets/samples/sample_*.npz，生成 dataset_index.csv / dataset_index.json。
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

import utils_bridge as ub


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="由 NPZ 样本生成数据集索引")
    p.add_argument(
        "--samples-dir",
        type=Path,
        default=ub.SAMPLES_DIR,
        help="样本目录",
    )
    p.add_argument(
        "--csv-out",
        type=Path,
        default=ub.DATASET_INDEX_CSV,
    )
    p.add_argument(
        "--json-out",
        type=Path,
        default=ub.DATASET_INDEX_JSON,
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


def row_from_npz(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=True) as z:
        case_name = str(_item(z["case_name"]))
        target_time = float(_item(z["target_time"]))
        actual_time = float(_item(z["actual_time"]))
        n_cells = int(z["U"].shape[0])
        n_points = int(z["points"].shape[0])
        n_faces = int(z["owner"].shape[0])
        patch_list = z["patch_names"]
        patches = [str(patch_list[i]) for i in range(len(patch_list))]

        meta_inner = {}
        if "meta_json" in z.files:
            try:
                meta_inner = json.loads(str(_item(z["meta_json"])))
            except json.JSONDecodeError:
                meta_inner = {"raw": str(_item(z["meta_json"]))}

    rel = path.name
    return {
        "sample_path": str(path.resolve()),
        "sample_file": rel,
        "case_name": case_name,
        "target_time": target_time,
        "actual_time": actual_time,
        "n_cells": n_cells,
        "n_points": n_points,
        "n_faces": n_faces,
        "patch_names": patches,
        "bridge_meta": meta_inner,
    }


def main() -> int:
    args = parse_args()
    samples = sorted(args.samples_dir.glob("sample_*.npz"))
    if not samples:
        print(f"未找到样本：{args.samples_dir}", file=sys.stderr)
        return 1

    rows: List[Dict[str, Any]] = []
    for p in samples:
        try:
            rows.append(row_from_npz(p))
        except Exception as e:
            print(f"[警告] 跳过 {p}: {e}", file=sys.stderr)

    if not rows:
        return 1

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_file",
        "case_name",
        "target_time",
        "actual_time",
        "n_cells",
        "n_points",
        "n_faces",
        "patch_names_json",
        "sample_path",
    ]
    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "sample_file": r["sample_file"],
                    "case_name": r["case_name"],
                    "target_time": r["target_time"],
                    "actual_time": r["actual_time"],
                    "n_cells": r["n_cells"],
                    "n_points": r["n_points"],
                    "n_faces": r["n_faces"],
                    "patch_names_json": json.dumps(
                        r["patch_names"], ensure_ascii=False
                    ),
                    "sample_path": r["sample_path"],
                }
            )

    payload = {
        "n_samples": len(rows),
        "samples_root": str(args.samples_dir.resolve()),
        "entries": rows,
    }
    args.json_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"索引：{len(rows)} 条 -> {args.csv_out} , {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
