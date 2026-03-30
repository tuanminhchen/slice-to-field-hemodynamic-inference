#!/usr/bin/env python3
"""
图数据：obs_sample NPZ → 节点特征 x、边 edge_index、监督 y；sample-level 划分与标准化。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

import dataset as ds

SCRIPTS_DIR = Path(__file__).resolve().parent
AITRAIN_ROOT = SCRIPTS_DIR.parent
FACTORY_ROOT = AITRAIN_ROOT.parent
DEFAULT_OBS_DIR = FACTORY_ROOT / "ai_bridge" / "datasets" / "observation_samples"


def build_edge_index_internal(
    owner: np.ndarray,
    neighbour: np.ndarray,
) -> np.ndarray:
    """
    仅内部面：第 i 条内部面连接 owner[i] 与 neighbour[i]。
    返回无向图的有向边列表 (2, E)，E = 2 * n_internal_faces。
    """
    owner = np.asarray(owner, dtype=np.int64).ravel()
    neighbour = np.asarray(neighbour, dtype=np.int64).ravel()
    n_int = int(neighbour.shape[0])
    if owner.shape[0] < n_int:
        raise ValueError(
            f"owner 长度 {owner.shape[0]} < 内部面数 {n_int}"
        )
    o = owner[:n_int]
    nb = neighbour
    src = np.concatenate([o, nb])
    dst = np.concatenate([nb, o])
    return np.stack([src, dst], axis=0)


def load_one_graph_sample(
    path: Path,
    x_mean: np.ndarray,
    x_std: np.ndarray,
) -> Dict[str, Any]:
    with np.load(path, allow_pickle=True) as z:
        x_raw = ds.build_features_from_arrays(
            z["cell_centers"],
            z["obs_velocity_values"],
            z["obs_velocity_mask"],
            z["obs_pressure_values"],
            z["obs_pressure_mask"],
        )
        y = np.asarray(z["target_U"], dtype=np.float32)
        cell_centers = np.asarray(z["cell_centers"], dtype=np.float32)
        owner = z["owner"]
        neighbour = z["neighbour"]
        case_name = str(np.asarray(z["case_name"]).item())
        target_time = float(z["target_time"])
        actual_time = float(z["actual_time"])

    x = ((x_raw.astype(np.float64) - x_mean) / x_std).astype(np.float32)
    edge_index = build_edge_index_internal(owner, neighbour)

    if x.shape[0] != y.shape[0]:
        raise ValueError(f"{path.name}: n_cells 与 target_U 不一致")

    n_cells = x.shape[0]
    if edge_index.size > 0:
        if int(edge_index.max()) >= n_cells or int(edge_index.min()) < 0:
            raise ValueError(f"{path.name}: edge_index 越界 n_cells={n_cells}")

    return {
        "x": x,
        "y": y,
        "edge_index": edge_index,
        "cell_centers": cell_centers,
        "n_edges": edge_index.shape[1],
        "n_nodes": n_cells,
        "case_name": case_name,
        "target_time": target_time,
        "actual_time": actual_time,
        "source_file": path.name,
    }


def stack_train_raw_features(train_paths: List[Path]) -> np.ndarray:
    """仅用 train 文件拼接原始 9 维特征，用于估计 mean/std。"""
    blocks: list[np.ndarray] = []
    for p in train_paths:
        with np.load(p, allow_pickle=True) as z:
            x_raw = ds.build_features_from_arrays(
                z["cell_centers"],
                z["obs_velocity_values"],
                z["obs_velocity_mask"],
                z["obs_pressure_values"],
                z["obs_pressure_mask"],
            )
        blocks.append(x_raw)
    return np.vstack(blocks).astype(np.float32)


class ObsGraphDataset(Dataset):
    """每个 index 对应一个 obs_sample 图（已标准化）。"""

    def __init__(
        self,
        file_paths: List[Path],
        x_mean: np.ndarray,
        x_std: np.ndarray,
    ) -> None:
        self.paths = list(file_paths)
        self.x_mean = np.asarray(x_mean, dtype=np.float32)
        self.x_std = np.asarray(x_std, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return load_one_graph_sample(self.paths[idx], self.x_mean, self.x_std)


def collate_graph_batch(
    batch: List[Dict[str, Any]],
) -> Dict[str, torch.Tensor]:
    """
    将多个图拼成一个大图：节点拼接，edge_index 平移。
    返回 batch 向量：每个节点所属子图 id（0..B-1）。
    """
    xs = [torch.from_numpy(b["x"]) for b in batch]
    ys = [torch.from_numpy(b["y"]) for b in batch]
    x_cat = torch.cat(xs, dim=0)
    y_cat = torch.cat(ys, dim=0)

    edge_chunks: list[torch.Tensor] = []
    batch_vec_parts: list[torch.Tensor] = []
    offset = 0
    for i, b in enumerate(batch):
        n = b["n_nodes"]
        ei = torch.from_numpy(b["edge_index"].copy()).long()
        ei = ei + offset
        edge_chunks.append(ei)
        batch_vec_parts.append(torch.full((n,), i, dtype=torch.long))
        offset += n

    edge_index = torch.cat(edge_chunks, dim=1) if edge_chunks else torch.zeros((2, 0), dtype=torch.long)
    batch_vec = torch.cat(batch_vec_parts, dim=0)

    return {
        "x": x_cat,
        "y": y_cat,
        "edge_index": edge_index,
        "batch": batch_vec,
    }


def prepare_split_and_stats(
    obs_dir: Optional[Path] = None,
    train_frac: float = 0.8,
    seed: int = 42,
) -> Tuple[
    List[Path],
    List[Path],
    np.ndarray,
    np.ndarray,
]:
    root = Path(obs_dir) if obs_dir is not None else DEFAULT_OBS_DIR
    files = ds.list_obs_sample_files(root)
    train_paths, val_paths = ds.split_train_val_files(files, train_frac, seed)
    X_train_raw = stack_train_raw_features(train_paths)
    mean = X_train_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = X_train_raw.std(axis=0, dtype=np.float64)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    return train_paths, val_paths, mean, std
