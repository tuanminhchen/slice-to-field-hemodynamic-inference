#!/usr/bin/env python3
"""
Topology-aware 训练：GraphVelocityNet，sample-level 划分，日志/ckpt 与 MLP 版可对照。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import dataset as ds_mod
import graph_dataset as gd
import utils_graph as ug
from graph_model import GraphVelocityNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AITrain Graph：拓扑传播重建 U")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1, help="图 batch；默认 1 最稳，可改为 2/4 等")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--aggregation", choices=("mean", "sum"), default="mean")
    p.add_argument("--no-residual", action="store_true")
    p.add_argument("--obs-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--tag-outputs-by-seed",
        action="store_true",
        help="checkpoint/日志/npz/metrics 带 seed 后缀，便于 multi-seed；可与 --split-seed 固定划分",
    )
    p.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="train/val 划分种子；默认与 --seed 相同（保持旧行为）",
    )
    return p.parse_args()


@torch.no_grad()
def eval_epoch_mse(
    model: GraphVelocityNet,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    sse = 0.0
    n_el = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        ei = batch["edge_index"].to(device)
        bv = batch["batch"].to(device)
        pred = model(x, ei, bv)
        sse += (pred - y).pow(2).sum().item()
        n_el += y.numel()
    return sse / max(n_el, 1)


def train_epoch(
    model: GraphVelocityNet,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
) -> float:
    model.train()
    sse = 0.0
    n_el = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        ei = batch["edge_index"].to(device)
        bv = batch["batch"].to(device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(x, ei, bv)
        loss = F.mse_loss(pred, y)
        loss.backward()
        optimizer.step()
        sse += (pred - y).pow(2).sum().item()
        n_el += y.numel()
    return sse / max(n_el, 1)


def main() -> int:
    args = parse_args()
    ug.set_seed(args.seed)

    AITRAIN_ROOT = _SCRIPTS.parent
    ckpt_dir = AITRAIN_ROOT / "checkpoints"
    log_dir = AITRAIN_ROOT / "logs"
    out_dir = AITRAIN_ROOT / "outputs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    obs_dir = Path(args.obs_dir) if args.obs_dir is not None else gd.DEFAULT_OBS_DIR
    ug.print_banner(f"Graph 数据（sample-level）：{obs_dir}")

    split_seed = args.split_seed if args.split_seed is not None else args.seed
    train_paths, val_paths, mean, std = gd.prepare_split_and_stats(
        obs_dir, train_frac=args.train_frac, seed=split_seed
    )
    train_names = [p.name for p in train_paths]
    val_names = [p.name for p in val_paths]

    n_tr_s = len(train_paths)
    n_va_s = len(val_paths)
    min_tr, max_tr, sum_tr, _ = ug.summarize_node_counts(train_paths)
    min_va, max_va, sum_va, _ = ug.summarize_node_counts(val_paths)

    ex = gd.load_one_graph_sample(train_paths[0], mean, std)
    n_edge = ex["n_edges"]
    n_int_faces = n_edge // 2

    print(f"train samples = {n_tr_s}  |  val samples = {n_va_s}")
    print(f"节点数（每图）：train min={min_tr} max={max_tr}  |  val min={min_va} max={max_va}")
    print(f"total train nodes = {sum_tr}  |  total val nodes = {sum_va}")
    print(
        f"示例 train 图（{ex['source_file']}）：n_nodes={ex['n_nodes']}  "
        f"有向边数={n_edge}（≈ 2 × 内部面数 {n_int_faces}）"
    )
    if args.tag_outputs_by_seed:
        print(f"split_seed = {split_seed}  |  train seed = {args.seed}（初始化/打乱）")

    train_ds = gd.ObsGraphDataset(train_paths, mean, std)
    val_ds = gd.ObsGraphDataset(val_paths, mean, std)
    tl_kw: Dict[str, Any] = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "collate_fn": gd.collate_graph_batch,
        "num_workers": 0,
    }
    if args.tag_outputs_by_seed:
        gen = torch.Generator()
        gen.manual_seed(args.seed)
        tl_kw["generator"] = gen
    train_loader = DataLoader(train_ds, **tl_kw)
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=gd.collate_graph_batch,
        num_workers=0,
    )

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda" and not torch.cuda.is_available():
        print("错误：请求 CUDA 但不可用。", file=sys.stderr)
        return 1
    if device.type == "cuda":
        gpu_i = device.index if device.index is not None else 0
        print(f"device = {device}  ({torch.cuda.get_device_name(gpu_i)})")
    else:
        print(f"device = {device}")

    model = GraphVelocityNet(
        in_dim=ds_mod.FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_message_layers=args.num_layers,
        aggregation=args.aggregation,
        residual=not args.no_residual,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    sid = args.seed
    if args.tag_outputs_by_seed:
        best_path = ckpt_dir / f"graph_best_seed{sid}.pt"
        loss_csv = log_dir / f"graph_train_loss_seed{sid}.csv"
        loss_json = log_dir / f"graph_train_loss_history_seed{sid}.json"
        compare_npz = out_dir / f"graph_random_sample_U_compare_seed{sid}.npz"
        metrics_path = log_dir / f"graph_metrics_seed{sid}.json"
        ckpt_label = best_path.name
    else:
        best_path = ckpt_dir / "graph_best.pt"
        loss_csv = log_dir / "graph_train_loss.csv"
        loss_json = log_dir / "graph_train_loss_history.json"
        compare_npz = out_dir / "graph_random_sample_U_compare.npz"
        metrics_path = None
        ckpt_label = "graph_best.pt"
    if loss_csv.is_file():
        loss_csv.unlink()

    history: List[Dict[str, Any]] = []
    best_val = float("inf")

    ug.print_banner(f"Graph 训练 {args.epochs} epochs（batch_size={args.batch_size}）")
    for epoch in range(1, args.epochs + 1):
        tr_mse = train_epoch(model, train_loader, device, opt)
        va_mse = eval_epoch_mse(model, val_loader, device)
        print(f"epoch {epoch:3d}/{args.epochs}  train_mse={tr_mse:.6e}  val_mse={va_mse:.6e}")
        ug.append_loss_log(loss_csv, epoch, tr_mse, va_mse)
        row: Dict[str, Any] = {"epoch": epoch, "train_loss": tr_mse, "val_loss": va_mse}
        if args.tag_outputs_by_seed:
            row["seed"] = sid
        history.append(row)

        if va_mse < best_val:
            best_val = va_mse
            payload = {
                "model_state_dict": model.state_dict(),
                "x_mean": mean,
                "x_std": std,
                "train_files": train_names,
                "val_files": val_names,
                "epoch": epoch,
                "val_loss": va_mse,
                "model_config": model.config_dict(),
                "script_args": vars(args),
                "version": "graph_topology_baseline",
                "seed": args.seed,
                "split_seed": split_seed,
            }
            torch.save(payload, best_path)
            print(f"  → 保存 {ckpt_label}（val_mse={va_mse:.6e}）")

    ug.write_loss_json(loss_json, history)
    print(f"\nloss：{loss_csv} 、 {loss_json}")
    print(f"最优：{best_path}  best_val_mse={best_val:.6e}")

    # ---- 验证集随机整图推理 ----
    if not val_paths:
        return 0
    if args.tag_outputs_by_seed:
        pick = random.Random(args.seed).choice(val_paths)
    else:
        pick = random.choice(val_paths)
    sample = gd.load_one_graph_sample(pick, mean, std)
    x = torch.from_numpy(sample["x"]).to(device)
    y = torch.from_numpy(sample["y"]).to(device)
    ei = torch.from_numpy(sample["edge_index"]).long().to(device)
    bv = torch.zeros(x.shape[0], dtype=torch.long, device=device)

    try:
        ck = torch.load(best_path, map_location=device, weights_only=False)
    except TypeError:
        ck = torch.load(best_path, map_location=device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    with torch.no_grad():
        pred = model(x, ei, bv).cpu().numpy()
    yt = y.cpu().numpy()
    err = pred - yt
    mse_s = float(np.mean(err**2))
    mae_s = float(np.mean(np.abs(err)))
    nr = float(np.linalg.norm(pred) / (np.linalg.norm(yt) + 1e-12))

    print(f"\n[val] 随机整图：{pick.name}")
    print(f"  sample-level MSE = {mse_s:.6e}")
    print(f"  sample-level MAE = {mae_s:.6e}")
    print(f"  ||U_pred||_2 / ||U_true||_2 = {nr:.4f}")
    mean_abs_p = float(np.mean(np.abs(pred)))
    mean_abs_t = float(np.mean(np.abs(yt)))
    print(f"  mean(|U_pred|) = {mean_abs_p:.6e}  mean(|U_true|) = {mean_abs_t:.6e}")

    np.savez_compressed(
        compare_npz,
        source_file=np.array(pick.name),
        pred_U=pred.astype(np.float32),
        target_U=yt.astype(np.float32),
        cell_centers=sample["cell_centers"],
    )
    print(f"  已保存：{compare_npz}")

    if metrics_path is not None:
        try:
            ck2 = torch.load(best_path, map_location="cpu", weights_only=False)
        except TypeError:
            ck2 = torch.load(best_path, map_location="cpu")
        best_ep = int(ck2.get("epoch", args.epochs))

        met = {
            "model": "Graph",
            "seed": args.seed,
            "split_seed": split_seed,
            "tag_outputs_by_seed": True,
            "best_epoch": best_ep,
            "best_val_mse": best_val,
            "stopped_epoch": args.epochs,
            "early_stopped": False,
            "train_samples": n_tr_s,
            "val_samples": n_va_s,
            "checkpoint": str(best_path.resolve()),
            "val_random_sample_file": pick.name,
            "sample_mse": mse_s,
            "sample_mae": mae_s,
            "norm_ratio_l2": nr,
            "mean_abs_pred": mean_abs_p,
            "mean_abs_true": mean_abs_t,
        }
        metrics_path.write_text(
            json.dumps(met, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"指标已写入：{metrics_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
