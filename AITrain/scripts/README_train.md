# AITrain：稀疏观测 → 全场速度（V2）

本目录为 **`cylinder3D_factory/AITrain`** 的训练模块。**V2** 在可运行 baseline 基础上，修正验证方式并加入压力观测，使 **验证指标可解释为「新算例泛化」**，适合论文报告。

## 数据与 V2 变更摘要

- **路径**（默认）：`../ai_bridge/datasets/observation_samples/obs_sample_*.npz`
- **监督**：`target_U`（3 维）；仍不直接预测 `p`。
- **V2 输入（每 cell 9 维）**  
  `[cx, cy, cz, obs_vx, obs_vy, obs_vz, obs_v_mask, obs_p, obs_p_mask]`  
  在速度截面观测之外，加入 **稀疏压力点观测**（与 `ai_bridge` observation 模块一致）。
- **V2 划分**：**按 `obs_sample_*.npz` 文件** 做 train/val（默认 80%/20%，种子 42），同一物理样本的 cell **不会**同时出现在训练集与验证集。

训练仍使用 **cell-level mini-batch**（拼接 train 样本内所有 cell），但 **train/val 的 cell 来自互不相交的样本文件**。

## 为什么不能用 cell-level 随机划分？

若先把所有样本的 cell **混在一个池子里**再 80/20 划分，**同一 `obs_sample`（同一 case、同一时刻）** 的 cell 会同时出现在训练与验证中。模型只需「记住」该样本的几何与局部模式即可在验证 cell 上降误差，**并不能反映「未见过的新样本」上的重建能力**。这在科学上属于 **信息泄漏**，验证 MSE 会 **过于乐观**，不适合作为泛化结论写进论文。

## 为什么使用 sample-level 划分？

以 **`obs_sample_*.npz` 为单位** 划分 train/val 后，验证集上的 cell **全部来自未参与训练的样本**（未参与该次划分的整例文件）。此时的验证 MSE 才对应 **跨样本泛化** 的保守估计，与「稀疏观测 → 全场重建」的实际使用场景一致。

## 模型（V2）

- `VelocityMLP`：**9 → 64 → 64 → 64 → 3**，ReLU（`model.py`）。

## 依赖

- Python 3、**NumPy**、**PyTorch**（推荐 **CUDA** 以使用显卡，见下）。

### 显卡与安装

训练脚本在检测到 CUDA 时使用 GPU，并打印设备名（如 RTX 4070）。

```bash
cd /home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/AITrain/scripts
chmod +x install_pytorch_cuda.sh
./install_pytorch_cuda.sh
```

详见脚本内说明；CPU -only 可安装 `torch` 的 `cpu` 索引版本。

## 如何训练

```bash
cd /home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/AITrain/scripts
python3 train.py
```

可选参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--epochs` | 20 | 训练轮数 |
| `--batch-size` | 16384 | mini-batch（cell 级） |
| `--lr` | 1e-3 | Adam |
| `--seed` | 42 | **同时**控制样本划分与训练随机性 |
| `--train-frac` | 0.8 | **样本文件** 中用于训练的比例 |
| `--obs-dir` | 内置默认 | observation NPZ 目录 |
| `--device` | 自动 | `cuda` / `cpu` / `cuda:0` |

**注意**：至少需要 **2 个** `obs_sample_*.npz` 才能做 sample-level 划分。

## 输出

| 路径 | 内容 |
|------|------|
| `checkpoints/best.pt` | `model_state_dict`、`x_mean`、`x_std`、**`train_files` / `val_files`**、`version` 等 |
| `logs/train_loss.csv` | 每 epoch train/val MSE |
| `logs/train_loss_history.json` | 同上 |
| `outputs/val_sample_U_compare.npz` | **从验证集文件**中随机选一例的 `pred_U` / `target_U` / `cell_centers` |

单样本评估 **仅使用 `val_files`** 中的文件，避免用训练见过的样本演示误差。

## 局限与后续方向

- MLP 仍无显式网格邻接；要进一步提高重建质量可换 GNN / 算子学习等。
- `x_mean` / `x_std` **仅在训练集 cell 上**统计，再用于验证集标准化，避免把验证分布泄漏进归一化统计。

## 目录结构

```text
AITrain/
├── scripts/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── utils_train.py
│   ├── install_pytorch_cuda.sh
│   └── README_train.md
├── checkpoints/
├── logs/
└── outputs/
```
