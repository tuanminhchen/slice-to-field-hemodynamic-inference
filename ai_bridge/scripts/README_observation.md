# Observation 模块（稀疏观测 → 全场监督）

本模块位于 **`cylinder3D_factory/ai_bridge/`** 内，与 `extract_ai_samples.py` 使用同一套 full-field 样本，在上层构造 **“稀疏观测输入 + 完整 CFD 监督”** 的训练对，服务于全场重建、稀疏观测反演等模型。

## 为什么放在 ai_bridge

- 输入直接依赖桥梁已导出的 **`datasets/samples/sample_*.npz`**（含 `U`、`p`、拓扑与 `cell_centers`）。
- 输出写入 **`datasets/observation_samples/`**，不触碰原始 `samples/` 与 **`dataset_index.*`**，职责清晰、可追溯。

## 当前观测定义（v1.0）

### 1. 截面速度（主观测）

- 假设主流沿 **+z**，用所有 cell 的 `z = cell_centers[:, 2]` 估计域范围 `[z_min, z_max]`。
- **截面位置**：`z_section = z_mid = z_min + 0.5 * (z_max - z_min)`。
- **容差 `tol`**：对排序后的 cell `z` 作相邻差分，取正差分的中位数 `median_dz`，再令  
  `tol = max(0.5 * median_dz, 1e-6 * (z_max - z_min))`，避免非结构网格上 z 几乎全不相同时 `tol` 过小。
- **观测 cell**：满足 `|z_i - z_section| <= tol` 的全部 cell；其速度取该样本 full-field `U` 的体心值。

### 2. 点压力（补充观测）

- 在流向（z）上取三个目标位置：**25% / 50% / 75%** 的归一化弧长：  
  `z_t = z_min + frac * (z_max - z_min)`，`frac ∈ {0.25, 0.5, 0.75}`。
- **参考中心线（x,y）**：全场上 `median(cell_centers[:,0])`、`median(cell_centers[:,1])`（对近似轴对称/通道流稳健）。
- 在每个 `z_t` 上，先在 `|z - z_t| <= tol` 的薄层内选 cell；若无则放宽至 `3*tol`；仍无则退化为全场。
- 在候选集中选 **(x,y) 欧氏距离参考点最近** 的 cell，记录其压力 `p`。

### 3. 监督目标

- `target_U`、`target_p` 与原始 full 样本一致，保证 **观测与 target 同一网格、同一时刻、同一 case**。

## 输出 `obs_sample_*.npz` 字段

| 键 | 说明 |
|----|------|
| `source_sample_file` | 对应 `sample_XXXXXX.npz` 文件名 |
| `case_name` / `target_time` / `actual_time` | 与源样本一致 |
| `obs_velocity_mask` | `(n_cells,)` int8，截面薄层为 1 |
| `obs_velocity_values` | `(n_cells, 3)`，仅观测处为 `U`，其余 0 |
| `obs_velocity_indices` | 观测 cell 索引（升序来自 `flatnonzero`） |
| `obs_pressure_mask` | `(n_cells,)` int8 |
| `obs_pressure_values` | `(n_cells,)`，仅探针处为 `p`，其余 0 |
| `obs_pressure_indices` | `(3,)` 探针 cell 索引（与 25%/50%/75% 顺序一致） |
| `obs_pressure_points` | `(3, 3)` 探针处 `cell_centers` |
| `target_U` / `target_p` | 全场监督 |
| `cell_centers` / `points` / `cells` / `faces` / `owner` / `neighbour` / `neighbour_full` / `patch_*` | 自包含几何拓扑（与源样本一致） |
| `case_meta_json` | 源 case 元数据原文 |
| `observation_meta_json` | JSON 字符串：截面 z、`tol`、探针参数与版本等 |

## 如何运行

```bash
cd /path/to/cylinder3D_factory/ai_bridge/scripts

# 生成 observation NPZ（默认不覆盖已存在文件）
python3 build_observation_dataset.py

# 预览
python3 build_observation_dataset.py --dry-run

# 只处理前 5 个 full 样本
python3 build_observation_dataset.py --limit 5

# 覆盖已有 obs 文件
python3 build_observation_dataset.py --overwrite

# 索引
python3 export_observation_index.py
```

依赖：**Python 3** + **NumPy**（与主桥梁相同）。

## 后续扩展（代码钩子）

请在 **`utils_observation.py`** 中扩展，保持 `build_observation_dataset.py` 薄封装：

| 方向 | 建议 |
|------|------|
| 多截面速度 | 将 `velocity_section_observation` 泛化为多 `z_section` 列表，拼接 mask / 或分通道存储 |
| 随机稀疏 cell | 新增 `random_cell_observation(rng, k, fields=...)` |
| patch 边界观测 | 利用 `patch_start_face` / `patch_n_faces` 映射到相邻 cell，再写 mask |
| 仅 U / 仅 p / 组合 | 在 `pack_observation_sample_npz` 增加可选键，或在训练端子集张量 |
| 可学习算子 | 将 `ObservationConfig` 序列化进 `observation_meta_json`，与数据版本对齐 |

核心原则：**观测定义写入 `observation_meta_json`**，索引 CSV/JSON 保留文件级统计，便于实验复现与论文描述。
