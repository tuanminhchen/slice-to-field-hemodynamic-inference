#!/usr/bin/env python3
"""
阶段 A+B：从 OpenFOAM case 提取网格缓存，并在指定时间点打包 .npz 样本。

只读 FACTORY_CASES_ROOT；输出写入 BRIDGE_ROOT。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# 保证可直接 ``python3 extract_ai_samples.py`` 运行
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import utils_bridge as ub


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="从 cylinder3D_factory case 提取 AI 训练用 NPZ 样本"
    )
    p.add_argument(
        "--cases-root",
        type=Path,
        default=ub.FACTORY_CASES_ROOT,
        help="generated_cases 根目录",
    )
    p.add_argument(
        "--out-samples-dir",
        type=Path,
        default=ub.SAMPLES_DIR,
        help="样本输出目录",
    )
    p.add_argument(
        "--target-times",
        type=float,
        nargs="*",
        default=list(ub.DEFAULT_TARGET_TIMES),
        help="目标采样时刻（无精确目录时取最近）",
    )
    p.add_argument(
        "--force-mesh-cache",
        action="store_true",
        help="强制重建 polyMesh 缓存",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印计划，不写文件",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cases = ub.discover_case_dirs(args.cases_root)
    if not cases:
        print(f"未找到 case_*：{args.cases_root}", file=sys.stderr)
        return 1

    manifest: list[dict] = []
    sample_idx = 0

    for case_dir in cases:
        case_name = case_dir.name
        meta_str = ub.load_case_metadata_json(case_dir)
        try:
            mesh = ub.build_or_load_mesh_bundle(
                case_dir, case_name, force_rebuild=args.force_mesh_cache
            )
        except Exception as e:
            print(f"[跳过] {case_name} 网格缓存失败: {e}", file=sys.stderr)
            continue

        n_cells = int(mesh["n_cells"])
        points = mesh["points"]
        cells = mesh["cells"]
        cell_centers = mesh["cell_centers"]
        faces = mesh["faces"]
        owner = mesh["owner"]
        neighbour_internal = mesh["neighbour_internal"]
        neighbour_full = mesh["neighbour_full"]
        patch_names = mesh["patch_names"]
        patch_start_face = mesh["patch_start_face"]
        patch_n_faces = mesh["patch_n_faces"]

        time_dirs = ub.list_numeric_time_dirs(case_dir)
        if not time_dirs:
            print(f"[跳过] {case_name} 无有效时间目录", file=sys.stderr)
            continue

        for target_t in args.target_times:
            actual_t_guess, tpath = ub.nearest_time_dir(time_dirs, target_t)
            tv = ub.parse_uniform_time_value(tpath)
            actual_time = float(tv) if tv is not None else float(actual_t_guess)

            u_path = tpath / "U"
            p_path = tpath / "p"
            try:
                U = ub.parse_vol_internal_field_vector(u_path)
                p = ub.parse_vol_internal_field_scalar(p_path)
            except Exception as e:
                print(
                    f"[跳过] {case_name} t≈{target_t} 场解析失败: {e}",
                    file=sys.stderr,
                )
                continue

            if U.shape[0] != n_cells or p.shape[0] != n_cells:
                print(
                    f"[跳过] {case_name} t≈{target_t} 单元数不匹配 "
                    f"mesh={n_cells} U={U.shape[0]} p={p.shape[0]}",
                    file=sys.stderr,
                )
                continue

            sample_idx += 1
            fname = f"sample_{sample_idx:06d}.npz"
            out_path = args.out_samples_dir / fname

            extra = {
                "time_directory_name": tpath.name,
                "source_case_path": str(case_dir.resolve()),
                "mesh_cache": str(
                    (ub.MESH_CACHE_DIR / f"{case_name}_mesh.npz").resolve()
                ),
            }

            if args.dry_run:
                print(
                    f"DRY {case_name} target={target_t} actual={actual_time} -> {out_path}"
                )
                continue

            ub.pack_sample_npz(
                out_path=out_path,
                case_name=case_name,
                target_time=float(target_t),
                actual_time=float(actual_time),
                U=U.astype(np.float64, copy=False),
                p=p.astype(np.float64, copy=False),
                cell_centers=cell_centers,
                points=points,
                cells=cells,
                patch_names=patch_names,
                case_meta_json=meta_str,
                faces=faces,
                owner=owner,
                neighbour_internal=neighbour_internal,
                neighbour_full=neighbour_full,
                patch_start_face=patch_start_face,
                patch_n_faces=patch_n_faces,
                extra_meta=extra,
            )

            manifest.append(
                {
                    "sample_file": fname,
                    "case_name": case_name,
                    "target_time": float(target_t),
                    "actual_time": float(actual_time),
                    "time_directory": tpath.name,
                    "n_cells": n_cells,
                    "n_points": int(points.shape[0]),
                    "n_faces": int(owner.shape[0]),
                }
            )

    if args.dry_run:
        print(f"DRY RUN 共计划 {sample_idx} 个样本")
        return 0

    man_path = ub.CACHE_DIR / "last_extract_manifest.json"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"完成：写入 {len(manifest)} 个样本 -> {args.out_samples_dir}")
    print(f"清单：{man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
