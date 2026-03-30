#!/usr/bin/env python3
"""
V2：按 obs_sample 文件划分 train/val（无 cell 级泄漏）；输入 9 维含压力观测。
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
AITRAIN_ROOT = SCRIPTS_DIR.parent
FACTORY_ROOT = AITRAIN_ROOT.parent
DEFAULT_OBS_DIR = FACTORY_ROOT / "ai_bridge" / "datasets" / "observation_samples"

FEATURE_DIM = 9


def list_obs_sample_files(
    obs_dir: Optional[Path] = None,
    pattern: str = "obs_sample_*.npz",
) -> List[Path]:
    root = Path(obs_dir) if obs_dir is not None else DEFAULT_OBS_DIR
    files = sorted(root.glob(pattern))
    if not files:
        raise FileNotFoundError(f"未找到 {pattern}：{root.resolve()}")
    return files


def split_train_val_files(
    files: List[Path],
    train_frac: float = 0.8,
    seed: int = 42,
) -> Tuple[List[Path], List[Path]]:
    """
    以文件为单位划分；每个 sample 只属于 train 或 val。

    至少需要 2 个文件。
    """
    n = len(files)
    if n < 2:
        raise ValueError(
            "sample-level 划分至少需要 2 个 obs_sample_*.npz；"
            f"当前目录仅有 {n} 个。"
        )
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    shuffled = [files[int(i)] for i in order]

    n_train = int(n * train_frac)
    n_train = max(1, min(n_train, n - 1))

    train_paths = shuffled[:n_train]
    val_paths = shuffled[n_train:]
    return train_paths, val_paths


def build_features_from_arrays(
    cell_centers: np.ndarray,
    obs_velocity_values: np.ndarray,
    obs_velocity_mask: np.ndarray,
    obs_pressure_values: np.ndarray,
    obs_pressure_mask: np.ndarray,
) -> np.ndarray:
    """
    每 cell 9 维：
    cx, cy, cz,
    obs_vx, obs_vy, obs_vz, obs_v_mask,
    obs_p, obs_p_mask
    """
    cc = np.asarray(cell_centers, dtype=np.float64)
    ov = np.asarray(obs_velocity_values, dtype=np.float64)
    ovm = np.asarray(obs_velocity_mask, dtype=np.float64).reshape(-1, 1)
    op = np.asarray(obs_pressure_values, dtype=np.float64).reshape(-1, 1)
    opm = np.asarray(obs_pressure_mask, dtype=np.float64).reshape(-1, 1)
    n = cc.shape[0]
    for arr, name in (
        (ov, "obs_velocity_values"),
        (ovm, "obs_velocity_mask"),
        (op, "obs_pressure_values"),
        (opm, "obs_pressure_mask"),
    ):
        if arr.shape[0] != n:
            raise ValueError(f"{name} 行数 {arr.shape[0]} != n_cells {n}")
    X = np.concatenate([cc, ov, ovm, op, opm], axis=1)
    if X.shape[1] != FEATURE_DIM:
        raise ValueError(f"期望特征维 {FEATURE_DIM}，得到 {X.shape[1]}")
    return X.astype(np.float32)


def _stack_files(paths: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for f in paths:
        with np.load(f, allow_pickle=True) as z:
            Xb = build_features_from_arrays(
                z["cell_centers"],
                z["obs_velocity_values"],
                z["obs_velocity_mask"],
                z["obs_pressure_values"],
                z["obs_pressure_mask"],
            )
            Yb = np.asarray(z["target_U"], dtype=np.float32)
        if Xb.shape[0] != Yb.shape[0]:
            raise ValueError(f"{f.name}: X/Y 行数不一致")
        xs.append(Xb)
        ys.append(Yb)
    if not xs:
        return (
            np.zeros((0, FEATURE_DIM), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
        )
    return np.vstack(xs), np.vstack(ys)


def load_sample_level_train_val(
    obs_dir: Optional[Path] = None,
    train_frac: float = 0.8,
    seed: int = 42,
    pattern: str = "obs_sample_*.npz",
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    List[str],
    List[str],
    np.ndarray,
    np.ndarray,
]:
    """
    Step 1–5：列出文件 → sample 级划分 → 拼 cell 矩阵 → 仅用 train 计算 mean/std（调用方负责 standardize）。

    Returns
    -------
    X_train_raw, Y_train, X_val_raw, Y_val
    train_files, val_files  （仅文件名，便于写入 checkpoint）
    x_mean, x_std  （由 X_train_raw 列-wise 计算）
    """
    root = Path(obs_dir) if obs_dir is not None else DEFAULT_OBS_DIR
    files = sorted(root.glob(pattern))
    if not files:
        raise FileNotFoundError(f"未找到 {pattern}：{root.resolve()}")

    train_paths, val_paths = split_train_val_files(files, train_frac, seed)

    X_train_raw, Y_train = _stack_files(train_paths)
    X_val_raw, Y_val = _stack_files(val_paths)

    if X_train_raw.shape[0] == 0:
        raise ValueError("训练集 cell 数为 0")

    mean = X_train_raw.mean(axis=0, dtype=np.float64)
    std = X_train_raw.std(axis=0, dtype=np.float64)
    std = np.where(std < 1e-8, 1.0, std)
    x_mean = mean.astype(np.float32)
    x_std = std.astype(np.float32)

    train_files = [p.name for p in train_paths]
    val_files = [p.name for p in val_paths]

    return (
        X_train_raw,
        Y_train,
        X_val_raw,
        Y_val,
        train_files,
        val_files,
        x_mean,
        x_std,
    )


def load_single_obs_file(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """单个 obs 文件：原始特征 X（未标准化）、target_U、cell_centers。"""
    with np.load(path, allow_pickle=True) as z:
        X = build_features_from_arrays(
            z["cell_centers"],
            z["obs_velocity_values"],
            z["obs_velocity_mask"],
            z["obs_pressure_values"],
            z["obs_pressure_mask"],
        )
        Y = np.asarray(z["target_U"], dtype=np.float32)
        cc = np.asarray(z["cell_centers"], dtype=np.float32)
    return X, Y, cc
