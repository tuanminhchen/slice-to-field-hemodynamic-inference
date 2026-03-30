#!/usr/bin/env python3
"""
依次以不同 --seed 调用 train_graph_v2.py，汇总 graph_v2_metrics_seed*.json → multiseed summary。
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
AITRAIN_ROOT = _SCRIPTS.parent
LOG_DIR = AITRAIN_ROOT / "logs"
TRAIN_V2 = _SCRIPTS / "train_graph_v2.py"


def strip_seed_from_argv(argv: list[str]) -> list[str]:
    """避免与循环注入的 --seed 冲突，去掉用户传入的 --seed。"""
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--seed" and i + 1 < len(argv):
            i += 2
            continue
        if argv[i].startswith("--seed="):
            i += 1
            continue
        out.append(argv[i])
        i += 1
    return out


def main() -> int:
    p = argparse.ArgumentParser(
        description="Multi-seed Graph V2：循环 train_graph_v2 并写汇总表"
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="依次运行的 seed（写入各自文件名与 metrics）",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印将执行的命令，不运行",
    )
    args, extra = p.parse_known_args()
    extra = strip_seed_from_argv(extra)

    rows: list[dict] = []
    for s in args.seeds:
        cmd = [sys.executable, str(TRAIN_V2), "--seed", str(s)] + extra
        print("RUN:", " ".join(cmd))
        if args.dry_run:
            continue
        r = subprocess.run(cmd, cwd=str(_SCRIPTS))
        if r.returncode != 0:
            print(f"[警告] seed={s} 退出码 {r.returncode}", file=sys.stderr)
            continue
        mp = LOG_DIR / f"graph_v2_metrics_seed{s}.json"
        if not mp.is_file():
            print(f"[警告] 未找到 {mp}", file=sys.stderr)
            continue
        rows.append(json.loads(mp.read_text(encoding="utf-8")))

    if args.dry_run:
        return 0

    if not rows:
        print("无有效 metrics，未写汇总。", file=sys.stderr)
        return 1

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    summary_csv = LOG_DIR / "graph_multiseed_summary.csv"
    summary_json = LOG_DIR / "graph_multiseed_summary.json"

    fields = [
        "seed",
        "split_seed",
        "best_epoch",
        "best_val_mse",
        "stopped_epoch",
        "early_stopped",
        "sample_mse",
        "sample_mae",
        "norm_ratio_l2",
        "mean_abs_pred",
        "mean_abs_true",
        "val_random_sample_file",
        "checkpoint",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    payload = {
        "n_runs": len(rows),
        "seeds_requested": list(args.seeds),
        "extra_args_passed": extra,
        "runs": rows,
    }
    summary_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n汇总已写入：\n  {summary_csv}\n  {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
