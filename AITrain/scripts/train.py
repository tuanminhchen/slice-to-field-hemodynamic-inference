#!/usr/bin/env python3
"""
V2：sample-level train/val + 9 维输入（速度/压力观测）；cell-level mini-batch；GPU 优先。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import dataset as ds
import utils_train as ut
from model import VelocityMLP


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AITrain V2：sample 级划分 + 速度/压力观测 → 全场 U"
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="train/val 文件划分种子；默认与 --seed 相同（保持旧行为）",
    )
    p.add_argument(
        "--tag-outputs-by-seed",
        action="store_true",
        help="checkpoint/日志/npz/metrics 带 seed 后缀，便于 multi-seed；可与 --split-seed 固定划分",
    )
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument(
        "--obs-dir",
        type=Path,
        default=None,
        help="observation_samples 目录（默认：工厂 ai_bridge/datasets/observation_samples）",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda / cpu / cuda:0；默认自动：有 CUDA 则用 GPU",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ut.set_seed(args.seed)

    AITRAIN_ROOT = _SCRIPTS.parent
    ckpt_dir = AITRAIN_ROOT / "checkpoints"
    log_dir = AITRAIN_ROOT / "logs"
    out_dir = AITRAIN_ROOT / "outputs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    obs_dir = Path(args.obs_dir) if args.obs_dir is not None else ds.DEFAULT_OBS_DIR
    ut.print_banner(f"加载数据（V2 sample-level）：{obs_dir}")

    (
        X_tr_raw,
        Y_tr,
        X_va_raw,
        Y_va,
        train_files,
        val_files,
        mean,
        std,
    ) = ds.load_sample_level_train_val(
        obs_dir,
        train_frac=args.train_frac,
        seed=args.split_seed if args.split_seed is not None else args.seed,
    )

    X_tr = ut.standardize(X_tr_raw, mean, std)
    X_va = ut.standardize(X_va_raw, mean, std)

    n_tr_s = len(train_files)
    n_va_s = len(val_files)
    n_tr_c = X_tr.shape[0]
    n_va_c = X_va.shape[0]

    print(f"train samples = {n_tr_s}  |  val samples = {n_va_s}")
    print(f"total train cells = {n_tr_c}  |  total val cells = {n_va_c}")
    print(f"特征维 = {X_tr.shape[1]}（V2: 9）  输出维 = {Y_tr.shape[1]}")

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        if not torch.cuda.is_available():
            print(
                "错误：指定了 CUDA 但 torch.cuda.is_available() 为 False。\n"
                "请安装 GPU 版 PyTorch：见 install_pytorch_cuda.sh",
                file=sys.stderr,
            )
            return 1
        gpu_idx = device.index if device.index is not None else 0
        name = torch.cuda.get_device_name(gpu_idx)
        print(f"device = {device}  ({name})")
        print(f"PyTorch 内置 CUDA 版本: {torch.version.cuda}")
    else:
        print(f"device = {device}")
        if torch.cuda.is_available():
            print(
                f"提示：本机已检测到 GPU（{torch.cuda.get_device_name(0)}），"
                "但当前使用 CPU。去掉 --device cpu 或安装 CUDA 版 PyTorch。"
            )
        else:
            print(
                "提示：未检测到 CUDA。RTX 4070 可运行：bash install_pytorch_cuda.sh"
            )

    ds_tr = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(Y_tr),
    )
    tl_kw: Dict[str, Any] = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "drop_last": False,
    }
    if args.tag_outputs_by_seed:
        gen = torch.Generator()
        gen.manual_seed(args.seed)
        tl_kw["generator"] = gen
    train_loader = DataLoader(ds_tr, **tl_kw)
    val_X = torch.from_numpy(X_va).to(device)
    val_Y = torch.from_numpy(Y_va).to(device)

    model = VelocityMLP(in_dim=ds.FEATURE_DIM).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    split_seed = args.split_seed if args.split_seed is not None else args.seed
    sid = args.seed
    best_val = float("inf")
    if args.tag_outputs_by_seed:
        best_path = ckpt_dir / f"mlp_best_seed{sid}.pt"
        loss_csv = log_dir / f"mlp_train_loss_seed{sid}.csv"
        loss_json = log_dir / f"mlp_train_loss_history_seed{sid}.json"
        metrics_path: Optional[Path] = log_dir / f"mlp_metrics_seed{sid}.json"
    else:
        best_path = ckpt_dir / "best.pt"
        loss_csv = log_dir / "train_loss.csv"
        loss_json = log_dir / "train_loss_history.json"
        metrics_path = None
    if loss_csv.is_file():
        loss_csv.unlink()

    history: list[dict] = []

    ut.print_banner(f"训练 {args.epochs} epochs（V2）")
    for epoch in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        cnt = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            run += loss.item() * xb.size(0)
            cnt += xb.size(0)
        train_loss = run / max(cnt, 1)

        model.eval()
        with torch.no_grad():
            pred_v = model(val_X)
            val_loss = loss_fn(pred_v, val_Y).item()

        print(
            f"epoch {epoch:3d}/{args.epochs}  train_mse={train_loss:.6e}  val_mse={val_loss:.6e}"
        )
        ut.append_loss_log(loss_csv, epoch, train_loss, val_loss)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "x_mean": mean,
                    "x_std": std,
                    "train_files": train_files,
                    "val_files": val_files,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "config": vars(args),
                    "version": "v2_sample_split_9feat",
                    "seed": args.seed,
                    "split_seed": split_seed,
                },
                best_path,
            )
            print(f"  → 保存最优 checkpoint（val_mse={val_loss:.6e}）")

    ut.write_loss_json(loss_json, history)
    print(f"\nloss 曲线：{loss_csv} 与 {loss_json}")
    print(f"最优模型：{best_path}  best_val_mse={best_val:.6e}")

    # ---- 从 val_files 随机选一个整例做 sample-level 评估 ----
    if not val_files:
        print("val_files 为空，跳过单样本评估", file=sys.stderr)
        return 0

    if args.tag_outputs_by_seed:
        pick_name = random.Random(args.seed).choice(val_files)
    else:
        pick_name = random.choice(val_files)
    pick_path = obs_dir / pick_name
    if not pick_path.is_file():
        print(f"找不到验证文件：{pick_path}", file=sys.stderr)
        return 1

    X_one, Y_one, cc_one = ds.load_single_obs_file(pick_path)
    X_one_n = ut.standardize(X_one, mean, std)

    try:
        ckpt_eval = torch.load(
            best_path, map_location=device, weights_only=False
        )
    except TypeError:
        ckpt_eval = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt_eval["model_state_dict"])
    model.eval()
    with torch.no_grad():
        pred_one = model(torch.from_numpy(X_one_n).to(device)).cpu().numpy()

    err = pred_one - Y_one
    mse_sample = float(np.mean(err**2))
    mae_sample = float(np.mean(np.abs(err)))
    norm_ratio = float(
        np.linalg.norm(pred_one) / (np.linalg.norm(Y_one) + 1e-12)
    )
    mean_abs_p = float(np.mean(np.abs(pred_one)))
    mean_abs_t = float(np.mean(np.abs(Y_one)))

    print(f"\n验证集随机样本（整例，未见于训练文件列表）：{pick_name}")
    print(f"  sample-level MSE = {mse_sample:.6e}")
    print(f"  sample-level MAE = {mae_sample:.6e}")
    print(f"  ||U_pred||_2 / ||U_true||_2 = {norm_ratio:.4f}")
    print(f"  mean(|U_pred|) = {mean_abs_p:.6e}  mean(|U_true|) = {mean_abs_t:.6e}")

    compare_npz = (
        out_dir / f"mlp_val_sample_U_compare_seed{sid}.npz"
        if args.tag_outputs_by_seed
        else out_dir / "val_sample_U_compare.npz"
    )
    np.savez_compressed(
        compare_npz,
        source_file=np.array(pick_name),
        pred_U=pred_one.astype(np.float32),
        target_U=Y_one.astype(np.float32),
        cell_centers=cc_one,
        per_cell_sq_error=np.sum(err**2, axis=1).astype(np.float32),
    )
    print(f"  已保存：{compare_npz}")

    if metrics_path is not None:
        try:
            ck2 = torch.load(best_path, map_location="cpu", weights_only=False)
        except TypeError:
            ck2 = torch.load(best_path, map_location="cpu")
        best_ep = int(ck2.get("epoch", args.epochs))
        met = {
            "model": "MLP",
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
            "val_random_sample_file": pick_name,
            "sample_mse": mse_sample,
            "sample_mae": mae_sample,
            "norm_ratio_l2": norm_ratio,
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
