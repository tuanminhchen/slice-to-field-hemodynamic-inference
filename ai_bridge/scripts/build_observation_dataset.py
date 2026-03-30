#!/usr/bin/env python3
"""
遍历 datasets/samples/sample_*.npz，生成 observation_samples/obs_sample_*.npz。

不修改原始 full-field 样本与 dataset_index.*
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import utils_observation as uo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="由 full-field NPZ 构造稀疏观测 + 全场监督样本"
    )
    p.add_argument(
        "--samples-dir",
        type=Path,
        default=uo.FULL_SAMPLES_DIR,
        help="full-field 样本目录",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=uo.OBSERVATION_SAMPLES_DIR,
        help="observation 输出目录",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印计划，不写文件",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="最多处理前 N 个样本（按文件名排序）",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的 obs_sample_*.npz",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    samples = sorted(args.samples_dir.glob("sample_*.npz"))
    if args.limit is not None:
        samples = samples[: max(0, args.limit)]

    if not samples:
        print(f"未找到样本：{args.samples_dir}", file=sys.stderr)
        return 1

    n_ok = 0
    for src in samples:
        idx = uo.parse_sample_stem_index(src.name)
        if idx is None:
            print(f"[跳过] 无法解析编号：{src.name}", file=sys.stderr)
            continue

        out_name = f"obs_sample_{idx:06d}.npz"
        out_path = args.out_dir / out_name

        if out_path.is_file() and not args.overwrite:
            print(f"[跳过] 已存在（加 --overwrite 可覆盖）：{out_path}")
            continue

        if args.dry_run:
            print(f"DRY {src.name} -> {out_name}")
            n_ok += 1
            continue

        try:
            full = uo.load_full_sample(src)
            bundle = uo.full_sample_to_observation_arrays(
                full, source_sample_file=src.name
            )
            uo.pack_observation_sample_npz(out_path=out_path, **bundle)
        except Exception as e:
            print(f"[失败] {src.name}: {e}", file=sys.stderr)
            continue

        print(f"OK {src.name} -> {out_name}")
        n_ok += 1

    if args.dry_run:
        print(f"DRY RUN 将处理 {n_ok} 个文件")
    else:
        print(f"完成：成功写出 {n_ok} / {len(samples)} 个 observation 样本 -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
