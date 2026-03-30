#!/usr/bin/env python3
"""
图训练辅助：随机种子、标准化、日志（与 MLP 版风格一致，便于对比）。
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

# 复用 MLP 脚本的日志与种子，保证行为一致
from utils_train import (
    append_loss_log,
    print_banner,
    set_seed,
    standardize,
    write_loss_json,
)


def summarize_node_counts(paths: List[Path]) -> tuple[int, int, int, int]:
    """
    返回 (min_n, max_n, sum_n, n_files)。
    每个 path 对应一个 obs_sample，节点数 = n_cells。
    """
    ns: list[int] = []
    tot = 0
    for p in paths:
        with np.load(p, allow_pickle=True) as z:
            n = int(z["target_U"].shape[0])
        ns.append(n)
        tot += n
    if not ns:
        return 0, 0, 0, 0
    return min(ns), max(ns), tot, len(ns)
