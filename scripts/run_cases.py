#!/usr/bin/env python3
"""
在各自算例目录内依次运行 pimpleFoam，标准输出/错误写入独立日志。
失败不中断；最后打印摘要。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import utils

LOG_BASENAME = "log.pimpleFoam.run_factory"


def run_one_case(case_dir: Path, dry_run: bool) -> Tuple[str, int | None, Path]:
    """
    返回 (case_name, returncode or None if skipped/error before spawn, log_path)
    """
    name = case_dir.name
    log_path = case_dir / LOG_BASENAME
    if dry_run:
        print(f"[dry-run] 将在 {case_dir} 运行 pimpleFoam -> {log_path}")
        return name, None, log_path

    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.run(
            ["pimpleFoam"],
            cwd=str(case_dir),
            stdout=logf,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return name, proc.returncode, log_path


def main() -> None:
    parser = argparse.ArgumentParser(description="批量运行 generated_cases 下的 pimpleFoam")
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        help="只运行指定目录名，例如 case_0001（默认：全部 case_*）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将执行的命令与日志路径，不真正运行",
    )
    args = parser.parse_args()

    case_dirs = utils.iter_generated_case_dirs()
    if args.case:
        case_dirs = [d for d in case_dirs if d.name == args.case]
        if not case_dirs:
            print(f"未找到算例: {args.case}", file=sys.stderr)
            sys.exit(1)

    if not case_dirs:
        print("generated_cases 下没有 case_*，请先生成算例。", file=sys.stderr)
        sys.exit(1)

    results: List[Tuple[str, int | None, Path]] = []
    for d in case_dirs:
        print(f"运行 {d.name} ...")
        results.append(run_one_case(d, args.dry_run))

    if args.dry_run:
        return

    ok = sum(1 for _, code, _ in results if code == 0)
    fail = [(n, c, lp) for n, c, lp in results if c != 0]
    print("\n========== 运行摘要 ==========")
    print(f"成功: {ok} / {len(results)}")
    for n, c, lp in fail:
        print(f"  失败 {n}: returncode={c}, 日志 {lp}")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
