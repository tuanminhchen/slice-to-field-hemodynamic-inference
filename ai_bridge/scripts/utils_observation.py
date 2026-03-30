#!/usr/bin/env python3
"""
从 full-field NPZ 样本构造稀疏观测（截面速度 + 点压力），供全场重建类模型训练。

观测算子逻辑集中在此文件，便于扩展多截面 / 随机稀疏 / patch 观测等。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 路径（与 utils_bridge 一致：ai_bridge 根目录）
# ---------------------------------------------------------------------------

SCRIPTS_DIR = Path(__file__).resolve().parent
BRIDGE_ROOT = SCRIPTS_DIR.parent
DATASETS_DIR = BRIDGE_ROOT / "datasets"
FULL_SAMPLES_DIR = DATASETS_DIR / "samples"
OBSERVATION_SAMPLES_DIR = DATASETS_DIR / "observation_samples"
OBSERVATION_INDEX_CSV = DATASETS_DIR / "observation_index.csv"
OBSERVATION_INDEX_JSON = DATASETS_DIR / "observation_index.json"

OBSERVATION_VERSION = "1.0"


def _item(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return x.item()
        if x.size == 1:
            return x.item()
    if isinstance(x, np.generic):
        return x.item()
    return x


def load_full_sample(path: Path) -> Dict[str, Any]:
    """加载 extract_ai_samples 生成的 sample_*.npz（allow_pickle 用于 object 数组）。"""
    data = dict(np.load(path, allow_pickle=True))
    return data


def parse_sample_stem_index(name: str) -> Optional[int]:
    m = re.match(r"sample_(\d+)\.npz$", name, re.I)
    return int(m.group(1)) if m else None


def estimate_z_spacing_tol(cell_centers: np.ndarray) -> Tuple[float, float]:
    """
    用 cell z 坐标排序后的相邻差分估计典型 Δz，返回 (median_dz, tol)。

    tol = max(0.5 * median_dz, 1e-6 * z_span)，避免 unstructured 全唯一 z 时 tol 过小。
    """
    z = cell_centers[:, 2].astype(np.float64, copy=False)
    z_span = float(z.max() - z.min())
    if z_span <= 0:
        return 1e-12, 1e-12

    z_sorted = np.sort(z)
    dz = np.diff(z_sorted)
    pos = dz[dz > 1e-12 * max(z_span, 1.0)]
    if pos.size > 0:
        median_dz = float(np.median(pos))
    else:
        median_dz = z_span / max(int(np.cbrt(z.shape[0])) or 1, 20)

    tol = max(0.5 * median_dz, 1e-6 * z_span)
    return median_dz, tol


def mid_plane_z(z_min: float, z_max: float) -> float:
    return z_min + 0.5 * (z_max - z_min)


def velocity_section_observation(
    cell_centers: np.ndarray,
    U: np.ndarray,
    z_section: Optional[float] = None,
    tol: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    主观测：z = z_section 附近薄层内的速度（体心值）。

    返回:
        mask (n_cells,) int8 0/1
        values (n_cells, 3) 仅观测处为 U，其余 0
        indices (n_obs,) 观测 cell 全局索引（升序）
        info 字典（写入 observation_meta）
    """
    cc = cell_centers.astype(np.float64, copy=False)
    z = cc[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    median_dz, auto_tol = estimate_z_spacing_tol(cc)
    if z_section is None:
        z_section = mid_plane_z(z_min, z_max)
    if tol is None:
        tol = auto_tol

    dist = np.abs(z - z_section)
    mask = (dist <= tol).astype(np.int8)
    idx = np.flatnonzero(mask)
    values = np.zeros_like(U, dtype=np.float64)
    values[idx] = U[idx].astype(np.float64, copy=False)

    info = {
        "velocity_z_section": float(z_section),
        "velocity_tol": float(tol),
        "velocity_median_dz": float(median_dz),
        "z_min": z_min,
        "z_max": z_max,
        "n_obs_velocity": int(idx.size),
    }
    return mask, values, idx.astype(np.int64), info


def pressure_point_probes(
    cell_centers: np.ndarray,
    p: np.ndarray,
    z_fractions: Tuple[float, ...] = (0.25, 0.5, 0.75),
    tol: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    在 z 方向 25% / 50% / 75% 处各选一个压力探针：该 z 薄层内 (x,y) 最接近域心（median x,y）的 cell。

    返回:
        mask, values (n_cells,), indices (n_probes,), obs_pressure_points (n_probes, 3)
    """
    cc = cell_centers.astype(np.float64, copy=False)
    z = cc[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    span = z_max - z_min
    if span <= 0:
        span = 1.0

    median_dz, auto_tol = estimate_z_spacing_tol(cc)
    if tol is None:
        tol = max(auto_tol, 1e-6 * span)

    x_ref = float(np.median(cc[:, 0]))
    y_ref = float(np.median(cc[:, 1]))

    n_cells = cc.shape[0]
    mask = np.zeros(n_cells, dtype=np.int8)
    values = np.zeros(n_cells, dtype=np.float64)
    chosen: List[int] = []
    points: List[np.ndarray] = []
    probe_details: List[Dict[str, Any]] = []

    for frac in z_fractions:
        z_t = z_min + frac * span
        band = np.abs(z - z_t) <= tol
        if not np.any(band):
            wider = tol * 3.0
            band = np.abs(z - z_t) <= wider
        if not np.any(band):
            band = np.ones(n_cells, dtype=bool)

        cand = np.flatnonzero(band)
        xy = cc[cand, :2]
        d2 = (xy[:, 0] - x_ref) ** 2 + (xy[:, 1] - y_ref) ** 2
        local = int(cand[int(np.argmin(d2))])
        chosen.append(local)
        mask[local] = 1
        values[local] = float(p[local])
        points.append(cc[local].copy())
        probe_details.append(
            {
                "z_fraction": float(frac),
                "target_z": float(z_t),
                "cell_index": int(local),
                "pressure": float(p[local]),
            }
        )

    # 保持与 z_fractions 顺序一致（允许极少数情况下两点落在同一 cell）
    indices = np.array(chosen, dtype=np.int64)
    obs_points = np.vstack(points) if points else np.zeros((0, 3), dtype=np.float64)

    info = {
        "pressure_x_ref": x_ref,
        "pressure_y_ref": y_ref,
        "pressure_tol_z": float(tol),
        "pressure_z_fractions": list(z_fractions),
        "probes": probe_details,
        "n_obs_pressure": int(len(chosen)),
    }
    return mask, values, indices, obs_points, info


def build_observation_meta(
    velocity_info: Dict[str, Any],
    pressure_info: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    payload: Dict[str, Any] = {
        "observation_module_version": OBSERVATION_VERSION,
        "description": "mid-z velocity section + 3 pressure probes along z",
        "velocity": velocity_info,
        "pressure": pressure_info,
    }
    if extra:
        payload.update(extra)
    return json.dumps(payload, indent=2, ensure_ascii=False)


def pack_observation_sample_npz(
    out_path: Path,
    source_sample_file: str,
    case_name: str,
    target_time: float,
    actual_time: float,
    obs_velocity_mask: np.ndarray,
    obs_velocity_values: np.ndarray,
    obs_velocity_indices: np.ndarray,
    obs_pressure_mask: np.ndarray,
    obs_pressure_values: np.ndarray,
    obs_pressure_indices: np.ndarray,
    target_U: np.ndarray,
    target_p: np.ndarray,
    cell_centers: np.ndarray,
    points: np.ndarray,
    cells: np.ndarray,
    faces: np.ndarray,
    owner: np.ndarray,
    neighbour: np.ndarray,
    neighbour_full: np.ndarray,
    patch_names: np.ndarray,
    patch_start_face: np.ndarray,
    patch_n_faces: np.ndarray,
    case_meta_json: str,
    observation_meta_json: str,
    obs_pressure_points: np.ndarray,
) -> None:
    """写入自包含 observation 训练样本。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        source_sample_file=np.array(source_sample_file),
        case_name=np.array(case_name),
        target_time=np.float64(target_time),
        actual_time=np.float64(actual_time),
        obs_velocity_mask=obs_velocity_mask,
        obs_velocity_values=obs_velocity_values,
        obs_velocity_indices=obs_velocity_indices,
        obs_pressure_mask=obs_pressure_mask,
        obs_pressure_values=obs_pressure_values,
        obs_pressure_indices=obs_pressure_indices,
        obs_pressure_points=obs_pressure_points,
        target_U=target_U.astype(np.float64, copy=False),
        target_p=target_p.astype(np.float64, copy=False),
        cell_centers=cell_centers,
        points=points,
        cells=cells,
        faces=faces,
        owner=owner,
        neighbour=neighbour,
        neighbour_full=neighbour_full,
        patch_names=patch_names,
        patch_start_face=patch_start_face,
        patch_n_faces=patch_n_faces,
        case_meta_json=np.array(case_meta_json),
        observation_meta_json=np.array(observation_meta_json),
    )


def full_sample_to_observation_arrays(
    full: Dict[str, Any],
    source_sample_file: str,
    z_section: Optional[float] = None,
    section_tol: Optional[float] = None,
    probe_tol: Optional[float] = None,
) -> Dict[str, Any]:
    """
    由已加载的 full dict 生成观测与 target，供打包或测试。

    返回含 numpy 数组与 observation_meta_json 字符串等，可直接传给 pack_observation_sample_npz。
    """
    U = full["U"].astype(np.float64, copy=False)
    p = full["p"].astype(np.float64, copy=False)
    cell_centers = full["cell_centers"]

    case_name = str(_item(full["case_name"]))
    target_time = float(_item(full["target_time"]))
    actual_time = float(_item(full["actual_time"]))
    case_meta_json = str(_item(full["case_meta_json"]))

    vm, vv, vi, vinfo = velocity_section_observation(
        cell_centers, U, z_section=z_section, tol=section_tol
    )
    pm, pv, pi, ppts, pinfo = pressure_point_probes(
        cell_centers, p, tol=probe_tol
    )

    obs_meta = build_observation_meta(
        vinfo,
        pinfo,
        extra={"source_sample_file": source_sample_file},
    )

    neighbour = full["neighbour"]
    neighbour_full = full["neighbour_full"]

    return {
        "source_sample_file": source_sample_file,
        "case_name": case_name,
        "target_time": target_time,
        "actual_time": actual_time,
        "obs_velocity_mask": vm,
        "obs_velocity_values": vv,
        "obs_velocity_indices": vi,
        "obs_pressure_mask": pm,
        "obs_pressure_values": pv,
        "obs_pressure_indices": pi,
        "obs_pressure_points": ppts,
        "target_U": U,
        "target_p": p,
        "cell_centers": cell_centers,
        "points": full["points"],
        "cells": full["cells"],
        "faces": full["faces"],
        "owner": full["owner"],
        "neighbour": neighbour,
        "neighbour_full": neighbour_full,
        "patch_names": full["patch_names"],
        "patch_start_face": full["patch_start_face"],
        "patch_n_faces": full["patch_n_faces"],
        "case_meta_json": case_meta_json,
        "observation_meta_json": obs_meta,
    }
