#!/usr/bin/env python3
"""
Graph V2：Early stopping、幅值约束损失、按 seed 命名产物；划分默认固定 split-seed 便于 multi-seed 对比。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    p = argparse.ArgumentParser(description="AITrain Graph V2：稳定化训练")
    p.add_argument("--epochs", type=int, default=20, help="最大 epoch 数（可被 early stop 提前结束）")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="PyTorch/NumPy 随机种子及输出文件名；与划分无关",
    )
    p.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="train/val 样本划分种子；multi-seed 时建议固定",
    )
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--aggregation", choices=("mean", "sum"), default="mean")
    p.add_argument("--no-residual", action="store_true")
    p.add_argument("--obs-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help="val_mse 需低于 (best - min_delta) 才算有改进",
    )
    p.add_argument(
        "--lambda-amp",
        type=float,
        default=1e-2,
        help="幅值项系数：loss = MSE + lambda_amp * mean_g (||pred||_2-||y||_2)^2",
    )
    return p.parse_args()


def amplitude_loss_per_graph(
    pred: torch.Tensor, y: torch.Tensor, batch_vec: torch.Tensor
) -> torch.Tensor:
    """按 batch 向量分组，对每张图计算 Frobenius 范数差的平方，再对图取平均。"""
    sq: List[torch.Tensor] = []
    for b in torch.unique(batch_vec):
        m = batch_vec == b
        pb = pred[m].reshape(-1)
        yb = y[m].reshape(-1)
        np_ = torch.linalg.norm(pb)
        nt = torch.linalg.norm(yb)
        sq.append((np_ - nt).pow(2))
    if not sq:
        return pred.new_zeros(())
    return torch.stack(sq).mean()


def append_loss_row_v2(
    path: Path,
    epoch: int,
    train_mse: float,
    train_loss_total: float,
    train_loss_amp: float,
    val_mse: float,
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.is_file()

    fields = [
        "epoch",
        "seed",
        "train_mse",
        "train_loss_total",
        "train_loss_amp",
        "val_mse",
    ]
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        w.writerow(
            {
                "epoch": epoch,
                "seed": seed,
                "train_mse": f"{train_mse:.8e}",
                "train_loss_total": f"{train_loss_total:.8e}",
                "train_loss_amp": f"{train_loss_amp:.8e}",
                "val_mse": f"{val_mse:.8e}",
            }
        )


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


def train_epoch_v2(
    model: GraphVelocityNet,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    lambda_amp: float,
) -> Tuple[float, float, float]:
    """返回 (train 点级 MSE, 平均 total loss, 平均 amp loss)。"""
    model.train()
    sse = 0.0
    n_el = 0
    sum_total = 0.0
    sum_amp = 0.0
    n_batches = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        ei = batch["edge_index"].to(device)
        bv = batch["batch"].to(device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(x, ei, bv)
        loss_mse = F.mse_loss(pred, y)
        loss_amp = amplitude_loss_per_graph(pred, y, bv)
        loss = loss_mse + lambda_amp * loss_amp
        loss.backward()
        optimizer.step()
        sse += (pred - y).pow(2).sum().item()
        n_el += y.numel()
        sum_total += float(loss.item())
        sum_amp += float(loss_amp.item())
        n_batches += 1
    tr_mse = sse / max(n_el, 1)
    avg_total = sum_total / max(n_batches, 1)
    avg_amp = sum_amp / max(n_batches, 1)
    return tr_mse, avg_total, avg_amp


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

    sid = args.seed
    best_path = ckpt_dir / f"graph_best_seed{sid}.pt"
    loss_csv = log_dir / f"graph_train_loss_seed{sid}.csv"
    loss_json = log_dir / f"graph_train_loss_history_seed{sid}.json"
    metrics_path = log_dir / f"graph_v2_metrics_seed{sid}.json"
    compare_npz = out_dir / f"graph_random_sample_U_compare_seed{sid}.npz"

    obs_dir = Path(args.obs_dir) if args.obs_dir is not None else gd.DEFAULT_OBS_DIR
    ug.print_banner(f"Graph V2（sample-level, split_seed={args.split_seed}）：{obs_dir}")

    train_paths, val_paths, mean, std = gd.prepare_split_and_stats(
        obs_dir, train_frac=args.train_frac, seed=args.split_seed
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

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda" and not torch.cuda.is_available():
        print("错误：请求 CUDA 但不可用。", file=sys.stderr)
        return 1
    if device.type == "cuda":
        gpu_i = device.index if device.index is not None else 0
        dname = f"{device}  ({torch.cuda.get_device_name(gpu_i)})"
    else:
        dname = str(device)

    print(f"device = {dname}")
    print(f"seed = {args.seed}  |  split_seed = {args.split_seed}")
    print(f"lambda_amp = {args.lambda_amp}  |  patience = {args.patience}  |  min_delta = {args.min_delta}")

    train_ds = gd.ObsGraphDataset(train_paths, mean, std)
    val_ds = gd.ObsGraphDataset(val_paths, mean, std)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=gd.collate_graph_batch,
        num_workers=0,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=gd.collate_graph_batch,
        num_workers=0,
    )

    model = GraphVelocityNet(
        in_dim=ds_mod.FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_message_layers=args.num_layers,
        aggregation=args.aggregation,
        residual=not args.no_residual,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    if loss_csv.is_file():
        loss_csv.unlink()

    history: List[Dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = 0
    patience_cnt = 0
    early_stopped = False
    stopped_epoch = 0

    ug.print_banner(
        f"Graph V2 训练（max_epochs={args.epochs}, batch_size={args.batch_size}）"
    )

    for epoch in range(1, args.epochs + 1):
        tr_mse, tr_tot, tr_amp = train_epoch_v2(
            model, train_loader, device, opt, args.lambda_amp
        )
        va_mse = eval_epoch_mse(model, val_loader, device)

        print(
            f"epoch {epoch:3d}/{args.epochs}  train_mse={tr_mse:.6e}  "
            f"train_loss={tr_tot:.6e}  val_mse={va_mse:.6e}"
        )
        append_loss_row_v2(loss_csv, epoch, tr_mse, tr_tot, tr_amp, va_mse, sid)
        history.append(
            {
                "epoch": epoch,
                "seed": sid,
                "train_mse": tr_mse,
                "train_loss_total": tr_tot,
                "train_loss_amp": tr_amp,
                "val_mse": va_mse,
            }
        )

        improved = va_mse < (best_val - args.min_delta)
        if improved:
            best_val = va_mse
            best_epoch = epoch
            patience_cnt = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "x_mean": mean,
                    "x_std": std,
                    "train_files": train_names,
                    "val_files": val_names,
                    "epoch": epoch,
                    "val_loss": va_mse,
                    "model_config": model.config_dict(),
                    "script_args": vars(args),
                    "version": "graph_topology_v2",
                    "seed": args.seed,
                    "split_seed": args.split_seed,
                    "lambda_amp": args.lambda_amp,
                    "patience": args.patience,
                    "min_delta": args.min_delta,
                },
                best_path,
            )
            print(f"  → 保存 {best_path.name}（val_mse={va_mse:.6e}）")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                early_stopped = True
                stopped_epoch = epoch
                print(
                    f"\n[Early stopping] epoch={epoch}  best_epoch={best_epoch}  "
                    f"best_val_mse={best_val:.6e}  （连续 {args.patience} epoch 未改进 ≥ min_delta）\n"
                )
                break

    if not early_stopped:
        stopped_epoch = args.epochs

    for h in history:
        h["split_seed"] = args.split_seed
        h["lambda_amp"] = args.lambda_amp

    loss_json.write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nloss：{loss_csv} 、 {loss_json}")
    print(
        f"结束：stopped_epoch={stopped_epoch}  best_epoch={best_epoch}  "
        f"best_val_mse={best_val:.6e}  early_stopped={early_stopped}"
    )

    # ---- 验证集随机整图 ----
    metrics: Dict[str, Any] = {
        "seed": args.seed,
        "split_seed": args.split_seed,
        "lambda_amp": args.lambda_amp,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "stopped_epoch": stopped_epoch,
        "early_stopped": early_stopped,
        "train_samples": n_tr_s,
        "val_samples": n_va_s,
        "checkpoint": str(best_path.resolve()),
    }

    if not val_paths:
        metrics_path.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return 0

    pick = random.Random(args.seed).choice(val_paths)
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
    mean_abs_p = float(np.mean(np.abs(pred)))
    mean_abs_t = float(np.mean(np.abs(yt)))

    print(f"\n[val] 随机整图：{pick.name}")
    print(f"  sample-level MSE = {mse_s:.6e}")
    print(f"  sample-level MAE = {mae_s:.6e}")
    print(f"  ||U_pred||_2 / ||U_true||_2 = {nr:.4f}")
    print(f"  mean(|U_pred|) = {mean_abs_p:.6e}  mean(|U_true|) = {mean_abs_t:.6e}")

    np.savez_compressed(
        compare_npz,
        source_file=np.array(pick.name),
        pred_U=pred.astype(np.float32),
        target_U=yt.astype(np.float32),
        cell_centers=sample["cell_centers"],
    )
    print(f"  已保存：{compare_npz}")

    metrics.update(
        {
            "val_random_sample_file": pick.name,
            "sample_mse": mse_s,
            "sample_mae": mae_s,
            "norm_ratio_l2": nr,
            "mean_abs_pred": mean_abs_p,
            "mean_abs_true": mean_abs_t,
        }
    )
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"指标已写入：{metrics_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
