# AITrain：Topology-aware Graph Baseline（GraphVelocityNet）

在 **不替换 MLP 版**（`train.py` / `model.py` / `dataset.py`）的前提下，本目录新增 **纯 PyTorch 图模型**训练入口，用于对比「是否利用网格邻接能改善稀疏观测 → 全场 `U` 重建」。

## 为什么 MLP baseline 不够？

当前 MLP 对每个 cell **独立**看 9 维特征 `(位置 + 稀疏速度/压力观测)`，**不显式使用** cell 之间的连接关系。它本质上接近 **逐点回归**：信息无法沿网格传播，未观测区域主要依赖坐标与插值式平滑，对真实 CFD 结构（涡、对流）的刻画能力有限，且 **验证指标**虽已在 V2 中改为 sample-level，**模型容量仍受「无拓扑」约束**。

## 为什么引入 Graph Model？

OpenFOAM 的 **`owner` / `neighbour`**（内部面）给出 cell–cell **邻接图**。稀疏观测（截面速度、点压力）只覆盖少数节点；要重建全场，需要把信号 **沿图传播**。`GraphVelocityNet` 通过多层 message passing（邻居聚合 + MLP + 残差）实现这一机制，与「物理上相邻 cell 流场相关」的假设一致。

## 当前实现的简化假设

1. **只用内部面构图**：`neighbour` 长度 = 内部面数；每条内部面在 `owner[i]` 与 `neighbour[i]` 之间加 **双向** 有向边。边界面不额外连边（边界信息已通过观测特征与坐标间接进入节点）。
2. **无物理方程约束**：仅 **数据驱动 MSE(`pred_U`, `target_U`)**，不含 NS 残差等。
3. **只预测速度 `U`**，与 MLP V2 一致，便于对比。
4. **不依赖 PyTorch Geometric**：卷积层用 `index_add_` 手写，仅依赖 **NumPy + PyTorch**。

## 数据与划分

- 与 MLP 相同：`ai_bridge/datasets/observation_samples/obs_sample_*.npz`。
- **Sample-level 划分**（种子、比例与 `dataset.split_train_val_files` 一致）：同一 npz **不会**同时出现在 train 与 val。
- **标准化**：仅用 **train 样本** 拼接后的节点特征估计 `x_mean` / `x_std`，val 共用。

## 模型结构（`graph_model.py`）

- **GraphVelocityNet**：`Linear(9→64)` → **K 层 `GraphConvLayer`**（默认 K=3，邻居 **mean** 聚合，**残差**）→ `Linear(64→3)`。
- **GraphConvLayer**：沿有向边把 **源节点** 特征聚合到 **目标节点**，与当前节点特征拼接后过 MLP，ReLU，可选残差。

## 如何运行

```bash
cd /home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/AITrain/scripts
python3 train_graph.py
```

常用参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--batch-size` | **1** | 每 step 拼接的图个数；默认 1 最稳、实现最简单。增大时可加速，但占显存上升。 |
| `--epochs` | 20 | |
| `--lr` | 1e-3 | Adam |
| `--hidden-dim` | 64 | |
| `--num-layers` | 3 | message passing 层数 |
| `--aggregation` | mean | `mean` 或 `sum` |
| `--no-residual` | off | 关闭残差 |
| `--seed` / `--train-frac` / `--obs-dir` / `--device` | 与 MLP 类似 | |

## 输出（与 MLP 区分文件名，便于对比）

| 文件 | 说明 |
|------|------|
| `checkpoints/graph_best.pt` | 权重、`x_mean`/`x_std`、`train_files`/`val_files`、`model_config` |
| `logs/graph_train_loss.csv` | 每 epoch train/val MSE（全体标量元素均值，与 `train_graph` 内聚合一致） |
| `logs/graph_train_loss_history.json` | 同上 |
| `outputs/graph_random_sample_U_compare.npz` | **从 val 中随机选一图** 的 `pred_U` / `target_U` / `cell_centers` |

训练开始会打印：**train/val 样本数、每图节点数 min/max、train/val 总节点数、示例图的边数**（有向边 = 2 × 内部面数）。

## 与 MLP 的对比方式

- 划分与随机种子 **一致**（同一 `dataset.split_train_val_files`）时，**val MSE 可直接比较**。
- 若仅比较趋势，请固定 `seed`、`train_frac`、训练轮数与 batch 策略。

## 依赖

与主训练相同：**Python 3、NumPy、PyTorch**（推荐 GPU，见 `README_train.md` / `install_pytorch_cuda.sh`）。
