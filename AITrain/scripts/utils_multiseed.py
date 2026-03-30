"""
Multi-seed MLP vs Graph：路径、指标读取、汇总与 mean±std 统计。
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

# 与 train.py / train_graph.py 写入的 JSON 字段对齐
SUMMARY_FIELDS = [
    "model",
    "seed",
    "best_val_mse",
    "best_epoch",
    "sample_mse",
    "sample_mae",
    "norm_ratio",
    "mean_abs_pred",
    "mean_abs_true",
]

STATS_METRICS = [
    "best_val_mse",
    "best_epoch",
    "sample_mse",
    "sample_mae",
    "norm_ratio",
    "mean_abs_pred",
    "mean_abs_true",
]


def strip_multiseed_conflicts(argv: Sequence[str]) -> list[str]:
    """去掉与调度器冲突的参数（seed / split / tag）。"""
    out: list[str] = []
    i = 0
    a = list(argv)
    while i < len(a):
        if a[i] == "--seed" and i + 1 < len(a):
            i += 2
            continue
        if a[i].startswith("--seed="):
            i += 1
            continue
        if a[i] == "--split-seed" and i + 1 < len(a):
            i += 2
            continue
        if a[i].startswith("--split-seed="):
            i += 1
            continue
        if a[i] == "--tag-outputs-by-seed":
            i += 1
            continue
        out.append(a[i])
        i += 1
    return out


def load_metrics_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def row_from_metrics(model: str, seed: int, raw: dict[str, Any]) -> dict[str, Any]:
    """单行汇总表（CSV）；norm_ratio 统一自 norm_ratio_l2。"""
    nr = raw.get("norm_ratio_l2", raw.get("norm_ratio"))
    if nr is None:
        nr = float("nan")
    return {
        "model": model,
        "seed": seed,
        "best_val_mse": float(raw.get("best_val_mse", float("nan"))),
        "best_epoch": int(raw.get("best_epoch", -1)),
        "sample_mse": float(raw.get("sample_mse", float("nan"))),
        "sample_mae": float(raw.get("sample_mae", float("nan"))),
        "norm_ratio": float(nr),
        "mean_abs_pred": float(raw.get("mean_abs_pred", float("nan"))),
        "mean_abs_true": float(raw.get("mean_abs_true", float("nan"))),
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    xs = [x for x in values if not math.isnan(x)]
    if not xs:
        return float("nan"), float("nan")
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(v)


def build_stats_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 model × metric 聚合 mean / std。"""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        m = str(r["model"])
        by_model.setdefault(m, []).append(r)

    out: list[dict[str, Any]] = []
    for model in sorted(by_model.keys()):
        sub = by_model[model]
        for metric in STATS_METRICS:
            mu, sig = _mean_std([float(s[metric]) for s in sub])
            out.append(
                {
                    "model": model,
                    "metric": metric,
                    "mean": mu,
                    "std": sig,
                }
            )
    return out


def write_summary_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SUMMARY_FIELDS})


def write_stats_csv(path: Path, stats_rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "metric", "mean", "std"])
        w.writeheader()
        for r in stats_rows:
            w.writerow(r)


def format_sci(x: float) -> str:
    if math.isnan(x):
        return "nan"
    ax = abs(x)
    if ax == 0:
        return "0"
    if ax >= 1e-2 and ax < 1e4:
        return f"{x:.4f}"
    return f"{x:.2e}"


def print_compare_summary(stats_rows: Sequence[dict[str, Any]]) -> None:
    """控制台：Graph vs MLP（mean ± std），重点指标。"""
    key_metrics = ("best_val_mse", "sample_mse", "norm_ratio", "mean_abs_pred")
    grid: dict[tuple[str, str], tuple[float, float]] = {}
    for r in stats_rows:
        grid[(r["model"], r["metric"])] = (float(r["mean"]), float(r["std"]))

    models = sorted({r["model"] for r in stats_rows})
    print("\n" + "=" * 60)
    print("Graph vs MLP (mean ± std)")
    print("=" * 60)
    for mk in key_metrics:
        print(f"\n{mk}:")
        for mod in models:
            mu, sig = grid.get((mod, mk), (float("nan"), float("nan")))
            print(f"  {mod:5s}: {format_sci(mu)} ± {format_sci(sig)}")
