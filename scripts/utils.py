"""
OpenFOAM 脉动算例数据工厂 — 共用工具（标准库 only）。

路径常量集中在下方；解析/改写遵循 OpenFOAM ASCII 字典的常见写法。
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

# ---------------------------------------------------------------------------
# 可配置根路径（工厂根目录）
# ---------------------------------------------------------------------------
FACTORY_ROOT = Path("/home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory")
SOURCE_CASE = Path("/home/minh/OpenFOAM/minh-v2412/run/cylinder3D_pulsatile")
TEMPLATE_CASE = FACTORY_ROOT / "template_case"
GENERATED_CASES_DIR = FACTORY_ROOT / "generated_cases"
SCRIPTS_DIR = FACTORY_ROOT / "scripts"
METADATA_DIR = FACTORY_ROOT / "metadata"

# 每个生成算例根目录下的元数据文件名
CASE_METADATA_FILENAME = "case_metadata.json"

# 模板同步时仅复制这些顶层目录（不含时间步目录、日志等）
TEMPLATE_TOP_LEVEL_DIRS = ("0", "constant", "system")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_factory_dirs() -> None:
    FACTORY_ROOT.mkdir(parents=True, exist_ok=True)
    GENERATED_CASES_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)


def sync_template_from_source(
    source: Path = SOURCE_CASE,
    dest: Path = TEMPLATE_CASE,
    overwrite: bool = False,
) -> None:
    """
    从基准算例同步 template_case：只复制 0/、constant/、system/，避免时间步目录与日志。
    """
    if dest.exists() and not overwrite:
        return
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in TEMPLATE_TOP_LEVEL_DIRS:
        src_sub = source / name
        if not src_sub.is_dir():
            raise FileNotFoundError(f"源算例缺少目录: {src_sub}")
        shutil.copytree(src_sub, dest / name, dirs_exist_ok=True)


def copy_template_to_case(template: Path, case_dir: Path) -> None:
    """将 template_case 完整复制到目标算例目录（覆盖已存在目标）。"""
    if case_dir.exists():
        shutil.rmtree(case_dir)
    shutil.copytree(template, case_dir, dirs_exist_ok=True)


def set_transport_nu(transport_path: Path, nu: float) -> None:
    """
    改写 constant/transportProperties 中的 nu 行。
    假设维度行保持 [0 2 -1 0 0 0 0]（与基准算例一致）。
    """
    text = transport_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^(\s*nu\s+\[0\s+2\s+-1\s+0\s+0\s+0\s+0\]\s+)([^\s;]+)(\s*;)",
        re.MULTILINE,
    )
    new_text, n = pattern.subn(
        lambda m: f"{m.group(1)}{nu:.10g}{m.group(3)}",
        text,
        count=1,
    )
    if n != 1:
        raise ValueError(f"无法在 {transport_path} 中唯一匹配并替换 nu 行")
    transport_path.write_text(new_text, encoding="utf-8")


def set_control_dict_times(control_dict_path: Path, end_time: float, write_interval: float) -> None:
    """改写 system/controlDict 中的 endTime 与 writeInterval。"""
    text = control_dict_path.read_text(encoding="utf-8")
    text, n1 = re.subn(
        r"(^endTime\s+)([^\s;]+)(\s*;)",
        lambda m: f"{m.group(1)}{end_time:.10g}{m.group(3)}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text, n2 = re.subn(
        r"(^writeInterval\s+)([^\s;]+)(\s*;)",
        lambda m: f"{m.group(1)}{write_interval:.10g}{m.group(3)}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n1 != 1 or n2 != 1:
        raise ValueError(
            f"无法在 {control_dict_path} 中唯一替换 endTime/writeInterval（endTime={n1}, writeInterval={n2}）"
        )
    control_dict_path.write_text(text, encoding="utf-8")


def _parse_table_rows(inner_lines: List[str]) -> List[Tuple[float, float, float, float]]:
    """
    解析 uniformFixedValue table 内部的行。
    假设每行形态为: (t   (ux uy uz))，与基准 0/U 一致。
    """
    row_re = re.compile(
        r"^\s*\(\s*"
        r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+"
        r"\(\s*"
        r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+"
        r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+"
        r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*"
        r"\)\s*\)\s*$"
    )
    rows: List[Tuple[float, float, float, float]] = []
    for line in inner_lines:
        stripped = line.strip()
        if not stripped:
            continue
        m = row_re.match(line)
        if not m:
            raise ValueError(f"无法解析 table 行（请检查 OpenFOAM 语法）: {line!r}")
        t, ux, uy, uz = map(float, m.groups())
        rows.append((t, ux, uy, uz))
    if not rows:
        raise ValueError("table 内未解析到任何数据行")
    return rows


def _format_table_row(t: float, ux: float, uy: float, uz: float) -> str:
    """输出与基准风格接近的一行（缩进与空格）。"""
    return f"            ({t:.6g}   ({ux:.6g} {uy:.6g} {uz:.6g}))"


def scale_inlet_uniform_fixed_table(
    u_file_path: Path,
    u_peak_scale: float,
    period_scale: float,
) -> None:
    """
    对 0/U 中 inlet 的 uniformFixedValue + table 做缩放。

    - 时间列: t_new = t_old * period_scale（整体时间轴缩放；period_scale>1 表示“更慢/周期更长”）。
    - 速度: 对 (ux,uy,uz) 整体乘以 u_peak_scale（幅值缩放，方向不变；基准算例仅 uz 非零时等价于只缩放 uz）。

    实现方式：按行定位 `uniformValue` + `table` 块，解析括号内各行并写回。
    假设：全文件仅此一处 table；table 体为若干行 (t (ux uy uz))，以单独一行 `        );` 结束。
    """
    lines = u_file_path.read_text(encoding="utf-8").splitlines(keepends=True)

    # 定位 uniformValue / table / 开括号
    start_table_idx: int | None = None
    open_paren_idx: int | None = None
    for i, line in enumerate(lines):
        if "uniformValue" in line and "table" in line:
            start_table_idx = i
            break
    if start_table_idx is None:
        raise ValueError(f"{u_file_path}: 未找到 uniformValue ... table")

    for j in range(start_table_idx + 1, len(lines)):
        if "(" in lines[j]:
            open_paren_idx = j
            break
    if open_paren_idx is None:
        raise ValueError(f"{u_file_path}: table 后未找到 '('")

    # 从开括号下一行开始到闭合 `);`
    body_lines: List[str] = []
    close_idx: int | None = None
    for k in range(open_paren_idx + 1, len(lines)):
        if re.match(r"^\s*\)\s*;\s*$", lines[k]):
            close_idx = k
            break
        body_lines.append(lines[k])
    if close_idx is None:
        raise ValueError(f"{u_file_path}: 未找到 table 闭合 ');'")

    parsed = _parse_table_rows(body_lines)
    new_body: List[str] = []
    for t, ux, uy, uz in parsed:
        t_n = t * period_scale
        ux_n = ux * u_peak_scale
        uy_n = uy * u_peak_scale
        uz_n = uz * u_peak_scale
        new_body.append(_format_table_row(t_n, ux_n, uy_n, uz_n) + "\n")

    new_lines = lines[: open_paren_idx + 1] + new_body + lines[close_idx:]
    u_file_path.write_text("".join(new_lines), encoding="utf-8")


def write_case_metadata(case_dir: Path, payload: Dict[str, Any]) -> None:
    path = case_dir / CASE_METADATA_FILENAME
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_case_metadata(case_dir: Path) -> Dict[str, Any] | None:
    path = case_dir / CASE_METADATA_FILENAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def iter_generated_case_dirs() -> List[Path]:
    if not GENERATED_CASES_DIR.is_dir():
        return []
    dirs = sorted(p for p in GENERATED_CASES_DIR.iterdir() if p.is_dir() and p.name.startswith("case_"))
    return dirs


def parameter_grid_product(
    u_peak_scales: Iterable[float],
    period_scales: Iterable[float],
) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for ups in u_peak_scales:
        for ps in period_scales:
            out.append((ups, ps))
    return out
