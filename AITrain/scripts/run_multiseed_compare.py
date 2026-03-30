#!/usr/bin/env python3
"""
MLP vs Graph V1：固定 split_seed、多 seed 训练，汇总论文用稳定性对比表。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import utils_multiseed as um

_SCRIPTS = Path(__file__).resolve().parent
AITRAIN_ROOT = _SCRIPTS.parent
LOG_DIR = AITRAIN_ROOT / "logs"
TRAIN_MLP = _SCRIPTS / "train.py"
TRAIN_GRAPH = _SCRIPTS / "train_graph.py"


def run_one(cmd: list[str], cwd: Path) -> int:
    print("RUN:", " ".join(cmd))
    r = subprocess.run(cmd, cwd=str(cwd))
    return int(r.returncode)


def main() -> int:
    p = argparse.ArgumentParser(
        description="MLP vs Graph V1 multi-seed 对比（固定 split-seed）"
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="train/val 划分（MLP 与 Graph 共用）",
    )
    p.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    p.add_argument(
        "--skip-mlp",
        action="store_true",
        help="跳过 MLP（仅跑 Graph；用于调试）",
    )
    p.add_argument(
        "--skip-graph",
        action="store_true",
        help="跳过 Graph（仅跑 MLP；用于调试）",
    )
    args, extra = p.parse_known_args()
    extra_m = um.strip_multiseed_conflicts(extra)
    extra_g = um.strip_multiseed_conflicts(extra)

    if args.skip_mlp and args.skip_graph:
        print("错误：不能同时 --skip-mlp 与 --skip-graph", file=sys.stderr)
        return 1

    failures: list[str] = []
    for s in args.seeds:
        if not args.skip_mlp:
            cmd_m = [
                sys.executable,
                str(TRAIN_MLP),
                "--tag-outputs-by-seed",
                "--split-seed",
                str(args.split_seed),
                "--seed",
                str(s),
            ] + extra_m
            if args.dry_run:
                print("RUN:", " ".join(cmd_m))
            else:
                rc = run_one(cmd_m, _SCRIPTS)
                if rc != 0:
                    failures.append(f"MLP seed={s} rc={rc}")
                    print(f"[错误] MLP seed={s} 退出码 {rc}", file=sys.stderr)
                else:
                    mp = LOG_DIR / f"mlp_metrics_seed{s}.json"
                    if not mp.is_file():
                        failures.append(f"MLP seed={s} missing {mp}")
                        print(f"[错误] 未找到 {mp}", file=sys.stderr)

        if not args.skip_graph:
            cmd_g = [
                sys.executable,
                str(TRAIN_GRAPH),
                "--tag-outputs-by-seed",
                "--split-seed",
                str(args.split_seed),
                "--seed",
                str(s),
            ] + extra_g
            if args.dry_run:
                print("RUN:", " ".join(cmd_g))
            else:
                rc = run_one(cmd_g, _SCRIPTS)
                if rc != 0:
                    failures.append(f"Graph seed={s} rc={rc}")
                    print(f"[错误] Graph seed={s} 退出码 {rc}", file=sys.stderr)
                else:
                    gp = LOG_DIR / f"graph_metrics_seed{s}.json"
                    if not gp.is_file():
                        failures.append(f"Graph seed={s} missing {gp}")
                        print(f"[错误] 未找到 {gp}", file=sys.stderr)

    if args.dry_run:
        return 0

    rows: list[dict] = []
    for s in args.seeds:
        if not args.skip_mlp:
            mp = LOG_DIR / f"mlp_metrics_seed{s}.json"
            if mp.is_file():
                raw = um.load_metrics_json(mp)
                rows.append(um.row_from_metrics("MLP", s, raw))
        if not args.skip_graph:
            gp = LOG_DIR / f"graph_metrics_seed{s}.json"
            if gp.is_file():
                raw = um.load_metrics_json(gp)
                rows.append(um.row_from_metrics("Graph", s, raw))

    if not rows:
        print("无可用指标行，退出。", file=sys.stderr)
        return 1

    stats = um.build_stats_rows(rows)
    summary_csv = LOG_DIR / "multiseed_summary.csv"
    summary_json = LOG_DIR / "multiseed_summary.json"
    stats_csv = LOG_DIR / "multiseed_stats.csv"

    um.write_summary_csv(summary_csv, rows)
    um.write_stats_csv(stats_csv, stats)

    payload = {
        "split_seed": args.split_seed,
        "seeds_requested": list(args.seeds),
        "extra_args": list(extra),
        "failures": failures,
        "runs": rows,
        "stats": stats,
    }
    summary_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n已写入：\n  {summary_csv}\n  {summary_json}\n  {stats_csv}")
    um.print_compare_summary(stats)

    if failures:
        print("\n[警告] 部分运行失败或缺文件：", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
