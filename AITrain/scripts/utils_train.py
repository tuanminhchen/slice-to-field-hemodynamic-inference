#!/usr/bin/env python3
"""
训练辅助：随机种子、特征标准化、简单日志。
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def fit_standardize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """按列计算均值与标准差（训练集上拟合）。"""
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def append_loss_log(
    log_path: Path,
    epoch: int,
    train_loss: float,
    val_loss: float,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not log_path.is_file()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["epoch", "train_loss", "val_loss"])
        w.writerow([epoch, f"{train_loss:.8e}", f"{val_loss:.8e}"])


def write_loss_json(
    out_path: Path,
    history: List[Dict[str, Any]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def print_banner(msg: str) -> None:
    line = "=" * min(len(msg) + 8, 72)
    print(f"\n{line}\n  {msg}\n{line}\n")
