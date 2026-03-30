# Graph V2：稳定化训练（Early Stop + 幅值损失 + Multi-seed）

在 **Graph V1**（`train_graph.py`）已验证拓扑优于 MLP 的基础上，V2 针对两类现象做工程化改进：

1. **验证集 MSE 波动大** → **Early stopping**（`patience` / `min-delta`），避免后期过拟合或无效震荡。
2. **部分样本 ‖U_pred‖₂ / ‖U_true‖₂ > 1（整体幅值偏大）** → 在点级 MSE 之外增加 **按图 Frobenius 范数差的平方** 作为轻量 **amplitude-aware** 项，鼓励整体能量与真值一致。

V2 **不修改** `graph_dataset.py` / `graph_model.py` / `train_graph.py`；入口为 **`train_graph_v2.py`**。

---

## 与 V1 的差异摘要

| 项目 | V1 (`train_graph.py`) | V2 (`train_graph_v2.py`) |
|------|------------------------|---------------------------|
| 训练损失 | 仅 `MSE(pred, U)` | `MSE + λ_amp · mean_g(\| \|pred\|_F - \|U\|_F \|²)`（按子图） |
| 验证监控 | 同左 | **仅点级 val_mse**（与 V1 口径一致，便于对比） |
| Early stop | 无 | 有（`patience`, `min-delta`） |
| 随机性 | `--seed` 同时影响划分与初始化 | **`--split-seed`** 固定划分；**`--seed`** 主要影响初始化与 DataLoader 打乱 |
| 产物命名 | `graph_best.pt` 等 | **`graph_best_seed{S}.pt`**、`graph_train_loss_seed{S}.csv` 等 |
| Multi-seed | 手动多次跑 | **`run_graph_multiseed.py`** 汇总 `graph_multiseed_summary.*` |

---

## 损失定义（训练阶段）

- **点级**：`loss_mse = mean((pred - U)²)`（与 PyTorch `mse_loss` 一致，对 batch 内所有节点×分量）。
- **幅值（按图）**：对 `collate` 后 `batch` 向量中 **每个子图** \(g\)，  
  `n_g = ‖pred_g‖_2`，`t_g = ‖U_g‖_2`（整图展平后的 L2），  
  `loss_amp = mean_g (n_g - t_g)²`。
- **总损失**：`loss = loss_mse + λ_amp · loss_amp`。

**验证集与 early stopping** 仍只计算 **点级 val_mse**，不把幅值项写入 early-stop 指标，保证与 V1 的 “val MSE” 语义对齐。

---

## 单次训练

```bash
cd /home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/AITrain/scripts
python3 train_graph_v2.py --seed 1 --lambda-amp 1e-2 --patience 5
```

常用参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--seed` | 42 | 初始化/打乱/输出文件名 |
| `--split-seed` | 42 | **train/val 样本划分**；多 seed 对比时请固定 |
| `--lambda-amp` | 1e-2 | 幅值项权重；可试 `0`, `5e-3`, `2e-2` |
| `--patience` | 5 | 连续多少个 epoch 无改进则停 |
| `--min-delta` | 0.0 | `val_mse` 需低于 `best - min_delta` 才算改进 |
| `--epochs` | 20 | 最大 epoch（可能被 early stop 提前结束） |
| 其余 | 同 V1 | `--batch-size`, `--lr`, `--obs-dir`, `--device`, 等 |

训练开始会打印：样本数、节点数、**device**、**seed / split_seed**、**lambda_amp**、**patience**。  
触发 early stop 时会打印：**当前 epoch**、**best_epoch**、**best_val_mse**。

结束后仍从 **val** 中 **按 seed 确定性** 抽一图（`Random(seed).choice`），输出 MSE / MAE / 范数比，并额外打印 **mean(|U_pred|)**、**mean(|U_true|)**。

---

## Multi-seed 批量实验

```bash
cd /home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/AITrain/scripts
python3 run_graph_multiseed.py
```

默认 seeds：`1 2 3 4 5`。会把 **`parse_known_args` 收到的其余参数** 原样传给每次的 `train_graph_v2.py`（并自动去掉用户误写的 `--seed`，以免与循环冲突）：

```bash
python3 run_graph_multiseed.py --seeds 0 1 2 -- --epochs 30 --lambda-amp 0.01 --patience 8
```

汇总输出：

- `AITrain/logs/graph_multiseed_summary.csv`
- `AITrain/logs/graph_multiseed_summary.json`

每 seed 仍会生成：

- `checkpoints/graph_best_seed{S}.pt`
- `logs/graph_train_loss_seed{S}.csv` / `.json`
- `logs/graph_v2_metrics_seed{S}.json`（便于脚本解析）
- `outputs/graph_random_sample_U_compare_seed{S}.npz`

---

## 科学目标（论文表述）

- **稳定性**：同一划分下多 seed 的 **best_val_mse / best_epoch** 分布，比单次曲线更可信。
- **幅值**：在点级 MSE 仍为主的前提下，**λ_amp** 显式压制 “整体能量漂移”，配合 **mean(|U|)** 报告可检查是否缓解 ‖pred‖₂ 偏大。
- **可比性**：val 仍用 **纯 MSE**，可与 V1、MLP V2 直接对照。

---

## 依赖

与 V1 相同：**Python 3、NumPy、PyTorch**（无 PyG）。
