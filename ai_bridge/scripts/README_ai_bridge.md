# cylinder3D AI Bridge（CFD → AI 训练数据）

本模块位于 **`cylinder3D_factory/ai_bridge/`**，是 **OpenFOAM 求解结果** 与 **机器学习训练管线** 之间的桥梁：只读同项目下 `generated_cases/` 的已算 case，在 `ai_bridge/` 内生成 `.npz` 样本、网格拓扑缓存与数据集索引。

## 设计目标

- **与 case 生成/求解解耦**：不修改  
  `/home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/generated_cases/`  
  内任何文件。
- **拓扑优先**：除 `U`、`p` 外，导出 `points`、`faces`、`owner`、`neighbour`、cell–point 关联（`cells`）、patch 起止面索引，便于图网络、算子学习与全场/稀疏观测重建。
- **两阶段管线**  
  - **阶段 A**：每个 case 的 `constant/polyMesh` 解析结果写入 `cache/meshes/{case}_mesh.npz`。  
  - **阶段 B**：在选定时间目录读取 `U`/`p`，与网格缓存合并为 `datasets/samples/sample_XXXXXX.npz`。

当前实现 **不调用** `foamToVTK` / `postProcess`：网格与场均为 **ASCII** 直接解析；若将来 case 改为二进制，需先 `foamFormatConvert` 为 ascii，或扩展 `utils_bridge.py` 的二进制读取。

## 目录结构

```text
cylinder3D_factory/
├── generated_cases/             # 只读：工厂算例（本模块不写此处）
└── ai_bridge/
    ├── scripts/
    │   ├── utils_bridge.py          # 路径、解析、时间匹配、NPZ 打包
    │   ├── extract_ai_samples.py    # 遍历 case + 导出样本
    │   ├── export_dataset_index.py  # 扫描 NPZ → CSV/JSON 索引
    │   └── README_ai_bridge.md
    ├── datasets/
    │   ├── samples/                 # sample_000001.npz, ...
    │   ├── dataset_index.csv
    │   └── dataset_index.json
    └── cache/
        ├── meshes/                  # 阶段 A 网格缓存
        └── last_extract_manifest.json
```

路径默认由 `utils_bridge.py` 根据 **`__file__`** 解析：迁移整个 `cylinder3D_factory` 目录时一般**无需**改绝对路径。

## 环境要求

- Ubuntu，**OpenFOAM v2412**（本仓库 case 与之对应；本脚本不依赖 `FOAM_RUN`，但字段格式按 v2412 ASCII）。
- **Python 3** + **NumPy**（保存/读取 `.npz` 必需）。若系统未装 NumPy，推荐：

```bash
sudo apt install python3-numpy
# 或：python3 -m pip install numpy
```

```bash
python3 -c "import numpy; print(numpy.__version__)"
```

## 如何运行

在终端中（可先 `source` OpenFOAM 环境，**非必须**，因本工具不调用求解器）：

```bash
cd /path/to/cylinder3D_factory/ai_bridge/scripts

# 1) 提取样本（默认时间 0.2, 0.4, 0.6, 0.8, 1.0；无精确目录则取最近）
python3 extract_ai_samples.py

# 强制重建网格缓存（polyMesh 变更后）
python3 extract_ai_samples.py --force-mesh-cache

# 仅预览
python3 extract_ai_samples.py --dry-run

# 2) 生成数据集索引
python3 export_dataset_index.py
```

可选参数：

- `--cases-root`：工厂 `generated_cases` 路径（默认已指向你的工厂）。
- `--out-samples-dir`：样本输出目录。
- `--target-times`：自定义目标时刻列表。

## 时间采样规则

- 默认目标时刻：`0.2, 0.4, 0.6, 0.8, 1.0`。
- 若不存在同名时间文件夹，在**同时含 `U` 与 `p`** 的数值时间目录中选与目标 **绝对误差最小** 的目录。
- `target_time`：请求值；`actual_time`：优先取 `uniform/time` 字典中的 `value`，否则用目录名解析的浮点时间。

## 单个 `.npz` 样本字段说明

| 键 | 含义 |
|----|------|
| `case_name` | case 目录名 |
| `target_time` | 目标时刻 |
| `actual_time` | 实际写入时间（优先 `uniform/time`） |
| `time` | 与 `actual_time` 相同，便于单键访问 |
| `U` | 体心速度 `(n_cells, 3)` |
| `p` | 体心压力 `(n_cells,)` |
| `cell_centers` | 由 cell 顶点坐标平均得到的近似体心 `(n_cells, 3)` |
| `points` | 网格点 `(n_points, 3)` |
| `cells` | `dtype=object`，长度 `n_cells`；每个元素为该 cell 的唯一点索引 `int64` 数组（**变长**，来自面片并集） |
| `faces` | `dtype=object`，长度 `n_faces`；每个面片的点索引 |
| `owner` | 面所属 owner cell，`(n_faces,)` |
| `neighbour` | OpenFOAM 内部面 neighbour，长度 `n_internal_faces` |
| `neighbour_full` | 长度 `n_faces`，内部面前段与 `neighbour` 一致，边界面为 `-1` |
| `patch_names` | patch 名称列表（object 数组） |
| `patch_start_face` / `patch_n_faces` | 与 `patch_names` 对齐的面索引范围（全局面号） |
| `case_meta_json` | 原始 `case_metadata.json` 完整文本 |
| `meta_json` | 桥梁侧附加 JSON 字符串（版本、路径、patch 说明等） |

### 关于 `cells` 的表示

- **原因**：多面体单元顶点数不固定，`.npz` 中用 **object 数组存变长 `int64`** 是 NumPy 常用做法；`torch` 可用 `torch.nested` 或先 padding + mask。
- **替代**：若需固定形状，可在训练脚本中由 `faces` + `owner`/`neighbour` 自行构图（本数据已同时提供）。

### `cell_centers` 说明

- 未写入 OpenFOAM 的 `C` 场时，采用 **cell 顶点坐标平均** 作为几何中心近似；若后续在 case 中增加 `writeObjects` 输出 `C`，可在桥梁中增加读取 `C` 覆盖该字段。

## 与稀疏观测 / observation operator 的扩展方式

1. **Probe**：在 `extract_ai_samples.py` 阶段 B 增加读取 `postProcess -func probes` 或自写点插值，将探针值写入 `meta_json` 或新增数组 `obs_values` / `obs_cell_index`。
2. **面/边界子集**：已有 `patch_start_face` / `patch_n_faces`，可将边界面上的面心或相邻 cell 特征作为观测通道。
3. **子采样 cell**：在打包前对 `cells` 图做随机子集，记录 `obs_mask` 与全场合照关系，便于重建损失设计。

保持 **阶段 A 网格缓存不变**、只在阶段 B 增加算子，便于调试与复用。

## 故障排除

- **`非 ASCII polyMesh`**：对 case 运行 `foamFormatConvert -ascii`，再提取。
- **单元数不一致**：检查该时间步 `U`/`p` 是否为同一网格下 `nonuniform` 体场。
- **权限**：确保对 `cylinder3D_factory/ai_bridge/` 有写权限；`generated_cases/` 只读即可。

## 许可与追溯

每个样本的 `meta_json`（若解析成功）中含 `source_case_path` 与 `mesh_cache`，可与原始 OpenFOAM case 及中间缓存一一对应。
