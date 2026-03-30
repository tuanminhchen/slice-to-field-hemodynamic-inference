#!/usr/bin/env python3
"""
扫描 generated_cases/case_*/case_metadata.json，写入 metadata/case_index.csv 与 case_index.json。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import utils

CSV_COLUMNS = [
    "case_name",
    "template_source",
    "U_peak_scale",
    "period_scale",
    "nu",
    "endTime",
    "writeInterval",
    "generation_timestamp",
]


def collect_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for case_dir in utils.iter_generated_case_dirs():
        meta = utils.load_case_metadata(case_dir)
        if meta is None:
            continue
        rows.append(meta)
    rows.sort(key=lambda r: r.get("case_name", ""))
    return rows


def write_index_files() -> None:
    utils.ensure_factory_dirs()
    rows = collect_rows()
    utils.METADATA_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = utils.METADATA_DIR / "case_index.csv"
    json_path = utils.METADATA_DIR / "case_index.json"

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_COLUMNS})

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"写入 {csv_path}（{len(rows)} 行）")
    print(f"写入 {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 case 元数据总表")
    parser.parse_args()
    write_index_files()


if __name__ == "__main__":
    main()
