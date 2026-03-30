# MLP vs Graph V1：Multi-seed 实验与汇总

## 为什么要 multi-seed？

深度学习训练依赖随机初始化与数据打乱。单次运行可能偶然得到偏优或偏差的验证指标。对多个独立随机种子重复实验并报告 **均值 ± 标准差**，可以把结论从「单次观察」提升为 **统计意义上的稳定性对比**，更适合论文中与 baseline 的公平比较。

## 为什么固定 `split_seed`？

`split_seed` 只控制 **哪些样本文件进入训练集 / 验证集**。若在对比 MLP 与 Graph 时使用不同的划分，性能差异可能来自数据划分而非模型。本流程对所有模型、所有训练种子使用 **同一划分**（默认 `split_seed=42`），只让 `--seed` 改变初始化与打乱顺序，从而保证 **对比公平**。

## 如何运行

在仓库中执行：

```bash
cd AITrain/scripts
python3 run_multiseed_compare.py
```

默认：`seeds = [1,2,3,4,5]`，`split_seed = 42`。会依次调用：

- `python3 train.py --tag-outputs-by-seed --split-seed 42 --seed <s> ...`
- `python3 train_graph.py --tag-outputs-by-seed --split-seed 42 --seed <s> ...`

透传额外训练参数（调度器会自动去掉冲突的 `--seed` / `--split-seed` / `--tag-outputs-by-seed`）：

```bash
python3 run_multiseed_compare.py --epochs 30 --batch-size 8192
```

仅打印命令不执行：

```bash
python3 run_multiseed_compare.py --dry-run
```

调试时可跳过一侧：

```bash
python3 run_multiseed_compare.py --skip-graph
```

## 输出文件说明

### 单次训练产生的指标 JSON

| 文件 | 说明 |
|------|------|
| `AITrain/logs/mlp_metrics_seed<S>.json` | MLP：需加 `--tag-outputs-by-seed` 时写入 |
| `AITrain/logs/graph_metrics_seed<S>.json` | Graph V1：同上 |

字段包括（与汇总脚本一致）：`best_val_mse`、`best_epoch`、`sample_mse`、`sample_mae`、`norm_ratio_l2`（汇总 CSV 中列为 `norm_ratio`）、`mean_abs_pred`、`mean_abs_true` 等。

### 汇总输出（`run_multiseed_compare.py` 生成）

| 文件 | 说明 |
|------|------|
| `AITrain/logs/multiseed_summary.csv` | 每个 model × seed 一行明细 |
| `AITrain/logs/multiseed_summary.json` | 同上 + `stats` + 失败列表等 |
| `AITrain/logs/multiseed_stats.csv` | 按 model、metric 汇总的 **mean / std** |

控制台会打印简要 **mean ± std** 对比（如 `best_val_mse`、`norm_ratio` 等）。

## 实现位置

- `run_multiseed_compare.py`：子进程调度与写汇总文件
- `utils_multiseed.py`：指标解析、统计与打印格式
