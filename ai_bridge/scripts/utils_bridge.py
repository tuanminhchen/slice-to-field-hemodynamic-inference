#!/usr/bin/env python3
"""
OpenFOAM → AI 桥梁：路径常量、ASCII 解析、时间匹配、网格拓扑与 NPZ 工具。

仅依赖标准库与 numpy（.npz 必需）。不修改源 case。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 路径常量（集中管理）
# 本文件位于 cylinder3D_factory/ai_bridge/scripts/，输出均在 ai_bridge/ 下。
# ---------------------------------------------------------------------------

SCRIPTS_DIR = Path(__file__).resolve().parent
BRIDGE_ROOT = SCRIPTS_DIR.parent
FACTORY_ROOT = BRIDGE_ROOT.parent
FACTORY_CASES_ROOT = FACTORY_ROOT / "generated_cases"

DATASETS_DIR = BRIDGE_ROOT / "datasets"
SAMPLES_DIR = DATASETS_DIR / "samples"
CACHE_DIR = BRIDGE_ROOT / "cache"
MESH_CACHE_DIR = CACHE_DIR / "meshes"

DATASET_INDEX_CSV = DATASETS_DIR / "dataset_index.csv"
DATASET_INDEX_JSON = DATASETS_DIR / "dataset_index.json"

DEFAULT_TARGET_TIMES = (0.2, 0.4, 0.6, 0.8, 1.0)

SKIP_DIR_NAMES = frozenset(
    {
        "constant",
        "system",
        ".git",
        "processor0",
        "processor1",
        "processor2",
        "processor3",
        "processor4",
        "processor5",
        "processor6",
        "processor7",
    }
)


def is_processor_dir(name: str) -> bool:
    return bool(re.fullmatch(r"processor\d+", name))


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def foam_header_format_ascii(path: Path) -> bool:
    txt = _read_text(path)
    m = re.search(r"format\s+(\w+)\s*;", txt)
    if not m:
        return True
    return m.group(1).lower() == "ascii"


def _find_list_open_paren(text: str) -> int:
    """在 Foam 头之后，定位 ``\\n<count>\\n(`` 中外层列表的 ``(`` 下标。"""
    m = re.search(r"\n(\d+)\s*\n\s*\(", text)
    if not m:
        raise ValueError(f"无法定位列表起始: {text[:200]!r}...")
    return m.end() - 1


def _balanced_close(text: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("括号不匹配")


def extract_paren_list_body(text: str) -> str:
    """返回最外层 ``(...)`` 内的正文（不含括号）。"""
    o = _find_list_open_paren(text)
    c = _balanced_close(text, o)
    return text[o + 1 : c]


def parse_points_file(path: Path) -> np.ndarray:
    """解析 ``vectorField`` points → (N,3) float64。"""
    if not foam_header_format_ascii(path):
        raise RuntimeError(f"非 ASCII polyMesh，请先转为 ascii 或扩展二进制解析: {path}")
    body = extract_paren_list_body(_read_text(path))
    pat = re.compile(
        r"\(\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+"
        r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+"
        r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\)"
    )
    tuples = pat.findall(body)
    if not tuples:
        raise ValueError(f"points 解析为空: {path}")
    arr = np.array(tuples, dtype=np.float64)
    return arr


def parse_faces_file(path: Path) -> List[np.ndarray]:
    """
    解析 ``faceList``：每行 ``n(i0 i1 ...)``，返回长度为 nFaces 的 list of int64 数组。
    """
    if not foam_header_format_ascii(path):
        raise RuntimeError(f"非 ASCII faces: {path}")
    body = extract_paren_list_body(_read_text(path))
    faces: List[np.ndarray] = []
    # 行可能形如 4(0 1 2 3) 或 3(...)
    line_pat = re.compile(
        r"^\s*(\d+)\s*\(\s*((?:[+-]?\d+\s*)+)\s*\)\s*$", re.MULTILINE
    )
    for m in line_pat.finditer(body):
        n = int(m.group(1))
        nums = [int(x) for x in m.group(2).split()]
        if len(nums) != n:
            raise ValueError(f"faces 点数与声明不符 n={n} len={len(nums)}")
        faces.append(np.array(nums, dtype=np.int64))
    if not faces:
        raise ValueError(f"faces 解析为空: {path}")
    return faces


def parse_label_list_file(path: Path) -> np.ndarray:
    """解析 ``labelList`` owner / neighbour 等 → int64 一维数组。"""
    if not foam_header_format_ascii(path):
        raise RuntimeError(f"非 ASCII labelList: {path}")
    body = extract_paren_list_body(_read_text(path))
    tokens = re.findall(r"[+-]?\d+", body)
    if not tokens:
        raise ValueError(f"labelList 为空: {path}")
    return np.array([int(t) for t in tokens], dtype=np.int64)


def parse_mesh_note_n_cells_owner(path: Path) -> Optional[int]:
    txt = _read_text(path)
    m = re.search(r"nCells:(\d+)", txt)
    if m:
        return int(m.group(1))
    return None


@dataclass
class PatchInfo:
    name: str
    n_faces: int
    start_face: int


def parse_boundary_file(path: Path) -> List[PatchInfo]:
    """解析 ``polyBoundaryMesh`` boundary（简化字典扫描）。"""
    txt = _read_text(path)
    if not foam_header_format_ascii(path):
        raise RuntimeError(f"非 ASCII boundary: {path}")
    # 去掉 Foam 头注释
    after = txt.split("// * * *", 1)[-1]
    # patch 名后跟 { ... nFaces startFace ... }
    patches: List[PatchInfo] = []
    # 匹配 patch 块：name \n { ... }
    block_re = re.compile(
        r"(\w+)\s*\{[^}]*?nFaces\s+(\d+)\s*;[^}]*?startFace\s+(\d+)\s*;",
        re.DOTALL,
    )
    for m in block_re.finditer(after):
        name, nf, sf = m.group(1), int(m.group(2)), int(m.group(3))
        patches.append(PatchInfo(name=name, n_faces=nf, start_face=sf))
    if not patches:
        raise ValueError(f"boundary 未解析到 patch: {path}")
    return patches


def parse_uniform_time_value(time_dir: Path) -> Optional[float]:
    """读取 ``uniform/time`` 中 ``value`` 字段（若存在）。"""
    p = time_dir / "uniform" / "time"
    if not p.is_file():
        return None
    txt = _read_text(p)
    m = re.search(
        r"value\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*;",
        txt,
    )
    if not m:
        return None
    return float(m.group(1))


def parse_vol_internal_field_vector(path: Path) -> np.ndarray:
    """volVectorField internalField → (N,3)。"""
    return _parse_vol_internal_field(path, kind="vector")


def parse_vol_internal_field_scalar(path: Path) -> np.ndarray:
    """volScalarField internalField → (N,)。"""
    return _parse_vol_internal_field(path, kind="scalar")


def _parse_vol_internal_field(path: Path, kind: str) -> np.ndarray:
    if not foam_header_format_ascii(path):
        raise RuntimeError(f"非 ASCII 场文件: {path}")
    txt = _read_text(path)
    if kind == "vector":
        m = re.search(
            r"internalField\s+nonuniform\s+List<vector>\s*\n\s*(\d+)\s*\n\s*\(",
            txt,
            re.DOTALL,
        )
    else:
        m = re.search(
            r"internalField\s+nonuniform\s+List<scalar>\s*\n\s*(\d+)\s*\n\s*\(",
            txt,
            re.DOTALL,
        )
    if not m:
        raise ValueError(f"无法识别 internalField: {path}")
    n_decl = int(m.group(1))
    start = m.end() - 1
    close = _balanced_close(txt, start)
    body = txt[start + 1 : close]
    if kind == "vector":
        pat = re.compile(
            r"\(\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+"
            r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+"
            r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\)"
        )
        tuples = pat.findall(body)
        arr = np.array(tuples, dtype=np.float64)
    else:
        pat = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
        scalars = [float(x) for x in pat.findall(body)]
        arr = np.array(scalars, dtype=np.float64)
    if arr.shape[0] != n_decl:
        raise ValueError(
            f"{path}: 声明长度 {n_decl} 与解析长度 {arr.shape[0]} 不一致"
        )
    return arr


def list_numeric_time_dirs(case_dir: Path) -> List[Tuple[float, Path]]:
    """返回 (时间值, 目录路径)，仅包含含 U 与 p 的子目录。"""
    out: List[Tuple[float, Path]] = []
    if not case_dir.is_dir():
        return out
    for name in os.listdir(case_dir):
        if name in SKIP_DIR_NAMES or is_processor_dir(name):
            continue
        p = case_dir / name
        if not p.is_dir():
            continue
        try:
            t = float(name)
        except ValueError:
            continue
        if not (p / "U").is_file() or not (p / "p").is_file():
            continue
        out.append((t, p))
    out.sort(key=lambda x: x[0])
    return out


def nearest_time_dir(
    candidates: Sequence[Tuple[float, Path]], target: float
) -> Tuple[float, Path]:
    if not candidates:
        raise ValueError("无可用时间目录（需同时存在 U 与 p）")
    best = min(candidates, key=lambda c: abs(c[0] - target))
    return best


def load_case_metadata_json(case_dir: Path) -> str:
    p = case_dir / "case_metadata.json"
    if not p.is_file():
        return "{}"
    return p.read_text(encoding="utf-8")


def discover_case_dirs(root: Path) -> List[Path]:
    cases = sorted(
        (d for d in root.glob("case_*") if d.is_dir()),
        key=lambda x: x.name,
    )
    return cases


def compute_cells_and_centers(
    points: np.ndarray,
    faces: Sequence[np.ndarray],
    owner: np.ndarray,
    neighbour: np.ndarray,
    n_cells: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_internal = int(neighbour.shape[0])
    cell_sets: List[set] = [set() for _ in range(n_cells)]
    n_faces = int(owner.shape[0])
    for fi in range(n_faces):
        pts = faces[fi]
        co = int(owner[fi])
        cell_sets[co].update(int(x) for x in pts)
        if fi < n_internal:
            cn = int(neighbour[fi])
            cell_sets[cn].update(int(x) for x in pts)
    cells_obj = np.empty(n_cells, dtype=object)
    centers = np.zeros((n_cells, 3), dtype=np.float64)
    for ci, s in enumerate(cell_sets):
        idx = np.array(sorted(s), dtype=np.int64)
        cells_obj[ci] = idx
        if idx.size:
            centers[ci] = points[idx].mean(axis=0)
    return cells_obj, centers


def faces_to_object_array(faces: List[np.ndarray]) -> np.ndarray:
    out = np.empty(len(faces), dtype=object)
    for i, f in enumerate(faces):
        out[i] = f
    return out


def neighbour_padded_full(
    neighbour: np.ndarray, n_faces: int
) -> np.ndarray:
    """
    OpenFOAM neighbour 仅含内部面；导出长度 n_faces，边界面位置为 -1。
    """
    full = np.full(n_faces, -1, dtype=np.int64)
    full[: neighbour.shape[0]] = neighbour
    return full


def save_mesh_cache(
    case_name: str,
    points: np.ndarray,
    faces_obj: np.ndarray,
    owner: np.ndarray,
    neighbour: np.ndarray,
    cells_obj: np.ndarray,
    cell_centers: np.ndarray,
    patch_names: np.ndarray,
    patch_start_face: np.ndarray,
    patch_n_faces: np.ndarray,
    n_cells: int,
    n_internal_faces: int,
    cache_path: Path,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        case_name=np.array(case_name),
        points=points,
        faces=faces_obj,
        owner=owner,
        neighbour_internal=neighbour,
        neighbour_full=neighbour_padded_full(neighbour, owner.shape[0]),
        cells=cells_obj,
        cell_centers=cell_centers,
        patch_names=patch_names,
        patch_start_face=patch_start_face,
        patch_n_faces=patch_n_faces,
        n_cells=np.int64(n_cells),
        n_internal_faces=np.int64(n_internal_faces),
        n_faces=np.int64(owner.shape[0]),
    )


def load_mesh_cache(path: Path) -> Dict[str, Any]:
    return dict(np.load(path, allow_pickle=True))


def build_or_load_mesh_bundle(
    case_dir: Path,
    case_name: str,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """阶段 A：解析 polyMesh 并写入 / 读取 cache。"""
    cache_path = MESH_CACHE_DIR / f"{case_name}_mesh.npz"
    poly = case_dir / "constant" / "polyMesh"
    pts_path = poly / "points"
    if not pts_path.is_file():
        raise FileNotFoundError(f"缺少 polyMesh/points: {pts_path}")

    src_mtime = max(p.stat().st_mtime for p in (poly / "points", poly / "faces", poly / "owner", poly / "neighbour"))
    if (
        not force_rebuild
        and cache_path.is_file()
        and cache_path.stat().st_mtime >= src_mtime
    ):
        return load_mesh_cache(cache_path)

    points = parse_points_file(poly / "points")
    faces_list = parse_faces_file(poly / "faces")
    owner = parse_label_list_file(poly / "owner")
    neighbour = parse_label_list_file(poly / "neighbour")
    n_cells_note = parse_mesh_note_n_cells_owner(poly / "owner")
    # 最高编号 cell 可能仅出现在 neighbour 侧，故需同时看 owner / neighbour
    n_from_owner = int(owner.max()) + 1
    n_from_nb = int(neighbour.max()) + 1 if neighbour.size > 0 else 0
    n_cells = max(n_from_owner, n_from_nb)
    if n_cells_note is not None and n_cells_note != n_cells:
        raise ValueError(
            f"nCells 注释 {n_cells_note} 与 owner/neighbour 推断 {n_cells} 不一致"
        )

    patches = parse_boundary_file(poly / "boundary")
    patch_names = np.array([p.name for p in patches], dtype=object)
    patch_start = np.array([p.start_face for p in patches], dtype=np.int64)
    patch_nf = np.array([p.n_faces for p in patches], dtype=np.int64)

    faces_obj = faces_to_object_array(faces_list)
    cells_obj, cell_centers = compute_cells_and_centers(
        points, faces_list, owner, neighbour, n_cells
    )

    save_mesh_cache(
        case_name=case_name,
        points=points,
        faces_obj=faces_obj,
        owner=owner,
        neighbour=neighbour,
        cells_obj=cells_obj,
        cell_centers=cell_centers,
        patch_names=patch_names,
        patch_start_face=patch_start,
        patch_n_faces=patch_nf,
        n_cells=n_cells,
        n_internal_faces=int(neighbour.shape[0]),
        cache_path=cache_path,
    )
    return load_mesh_cache(cache_path)


def pack_sample_npz(
    out_path: Path,
    case_name: str,
    target_time: float,
    actual_time: float,
    U: np.ndarray,
    p: np.ndarray,
    cell_centers: np.ndarray,
    points: np.ndarray,
    cells: np.ndarray,
    patch_names: np.ndarray,
    case_meta_json: str,
    faces: np.ndarray,
    owner: np.ndarray,
    neighbour_internal: np.ndarray,
    neighbour_full: np.ndarray,
    patch_start_face: np.ndarray,
    patch_n_faces: np.ndarray,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> None:
    """写入训练样本 .npz（含拓扑与 patch 索引）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_dict: Dict[str, Any] = {
        "openfoam_version": "v2412",
        "solver_context": "pimpleFoam incompressible transient",
        "patch_schema": "patch_start_face / patch_n_faces align with patch_names",
    }
    if extra_meta:
        meta_dict.update(extra_meta)
    payload: Dict[str, Any] = {
        "case_name": np.array(case_name),
        "target_time": np.float64(target_time),
        "actual_time": np.float64(actual_time),
        "time": np.float64(actual_time),
        "U": U,
        "p": p,
        "cell_centers": cell_centers,
        "points": points,
        "cells": cells,
        "patch_names": patch_names,
        "patch_start_face": patch_start_face,
        "patch_n_faces": patch_n_faces,
        "case_meta_json": np.array(case_meta_json),
        "faces": faces,
        "owner": owner,
        "neighbour": neighbour_internal,
        "neighbour_full": neighbour_full,
        "meta_json": np.array(json.dumps(meta_dict, ensure_ascii=False)),
    }
    np.savez_compressed(out_path, **payload)
