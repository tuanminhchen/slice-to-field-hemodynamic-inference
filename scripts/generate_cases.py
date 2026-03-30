#!/usr/bin/env python3
"""
从 template_case 批量生成子算例，并写入每例 case_metadata.json。
V1 内置小参数网格：6 个 case。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# 保证可从 scripts/ 直接运行
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import utils


# V1 固定物理与时间输出参数（可按需改此块或后续改为 CLI/配置文件）
U_PEAK_SCALES = [0.8, 1.0, 1.2]
PERIOD_SCALES = [0.8, 1.0]
NU_FIXED = 3.5e-6
END_TIME = 2.0
WRITE_INTERVAL = 0.05


def build_case_name(index: int) -> str:
    return f"case_{index:04d}"


def generate_all(
    refresh_template: bool,
    clean_generated: bool,
) -> None:
    utils.ensure_factory_dirs()
    utils.sync_template_from_source(overwrite=refresh_template)

    if clean_generated and utils.GENERATED_CASES_DIR.exists():
        for p in utils.GENERATED_CASES_DIR.iterdir():
            if p.is_dir() and p.name.startswith("case_"):
                shutil.rmtree(p)

    combos = utils.parameter_grid_product(U_PEAK_SCALES, PERIOD_SCALES)
    template = utils.TEMPLATE_CASE
    if not template.is_dir():
        raise SystemExit(f"模板不存在: {template}（请先允许 sync 或检查路径）")

    for idx, (u_scale, p_scale) in enumerate(combos, start=1):
        name = build_case_name(idx)
        case_dir = utils.GENERATED_CASES_DIR / name
        utils.copy_template_to_case(template, case_dir)

        utils.set_transport_nu(case_dir / "constant" / "transportProperties", NU_FIXED)
        utils.set_control_dict_times(case_dir / "system" / "controlDict", END_TIME, WRITE_INTERVAL)
        utils.scale_inlet_uniform_fixed_table(case_dir / "0" / "U", u_scale, p_scale)

        meta = {
            "case_name": name,
            "template_source": str(template.resolve()),
            "U_peak_scale": u_scale,
            "period_scale": p_scale,
            "nu": NU_FIXED,
            "endTime": END_TIME,
            "writeInterval": WRITE_INTERVAL,
            "generation_timestamp": utils.utc_timestamp(),
        }
        utils.write_case_metadata(case_dir, meta)
        print(f"生成 {name}: U_peak_scale={u_scale}, period_scale={p_scale}")

    # 生成总索引
    import export_case_index

    export_case_index.write_index_files()


def main() -> None:
    parser = argparse.ArgumentParser(description="批量生成 OpenFOAM 脉动算例子算例")
    parser.add_argument(
        "--refresh-template",
        action="store_true",
        help="从 SOURCE_CASE 重新同步 template_case（覆盖）",
    )
    parser.add_argument(
        "--clean-generated",
        action="store_true",
        help="生成前删除 generated_cases/case_*",
    )
    args = parser.parse_args()
    generate_all(refresh_template=args.refresh_template, clean_generated=args.clean_generated)


if __name__ == "__main__":
    main()
