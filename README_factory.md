# cylinder3D 脉动算例数据工厂（Data Factory V1）

## 1. 用途

本目录在已跑通的 OpenFOAM 算例 **`cylinder3D_pulsatile`** 基础上，提供**最小可用**的批量工具链，用于：

- 从固定模板复制多份子算例；
- 仅修改**入口脉动表缩放**、**运动粘度**、**结束时间与写盘间隔**（不改网格、不改求解器、不改 `fvSchemes` / `fvSolution` 主体）；
- 顺序运行 `pimpleFoam` 并保留独立运行日志；
- 为每例生成 `case_metadata.json`，并在工厂根下汇总 **`metadata/case_index.csv`** 与 **`case_index.json`**，便于后续 AI 数据集编排。

**求解器**：`pimpleFoam`（与模板一致）。

## 2. 目录结构

```text
cylinder3D_factory/
├── template_case/           # 由基准算例同步，仅含 0/、constant/、system/
├── generated_cases/         # 生成的 case_0001, case_0002, ...
├── ai_bridge/               # CFD → AI：从 generated_cases 导出 NPZ / 索引（不写回 case）
│   ├── scripts/             # extract_ai_samples.py、export_dataset_index.py 等
│   ├── datasets/            # samples/、dataset_index.*
│   └── cache/               # 网格缓存等
├── scripts/
│   ├── generate_cases.py
│   ├── run_cases.py
│   ├── utils.py
│   └── export_case_index.py
├── metadata/
│   ├── case_index.csv
│   └── case_index.json
└── README_factory.md
```

路径常量定义在 `scripts/utils.py` 顶部（`FACTORY_ROOT`、`SOURCE_CASE` 等），如需迁移工厂位置请一并修改。

## 3. 如何生成 case

1. （可选）在终端加载 OpenFOAM 环境（生成阶段不强制，但建议与运行环境一致）。
2. 执行：

```bash
cd /home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/scripts
python3 generate_cases.py --clean-generated
```

说明：

- **`--refresh-template`**：从 `SOURCE_CASE` **重新覆盖**同步 `template_case/`（仅复制 `0`、`constant`、`system`）。
- **`--clean-generated`**：删除已有的 `generated_cases/case_*` 再生成，避免旧目录混杂。

V1 内置参数网格（定义在 `generate_cases.py` 顶部）：

- `U_peak_scale` ∈ `{0.8, 1.0, 1.2}`
- `period_scale` ∈ `{0.8, 1.0}`
- `nu = 3.5e-6`
- `endTime = 2.0`
- `writeInterval = 0.05`

共 **6** 个算例：`case_0001` … `case_0006`。

生成结束后会自动调用 `export_case_index.py` 更新总表。

### 入口表修改假设（`0/U`）

- 模板中 `inlet` 使用 `uniformFixedValue` + `table`，且表内每行为 `(t   (ux uy uz))`。
- **时间**：`t_new = t_old * period_scale`。
- **速度**：`(ux, uy, uz)_new = (ux, uy, uz) * U_peak_scale`（幅值缩放；基准仅 `uz` 非零时等价于只缩放 `uz`）。

若将来表格格式变化，需同步更新 `scripts/utils.py` 中的解析逻辑。

## 4. 如何运行 case

**必须先** `source` 你的 OpenFOAM 安装（使 `pimpleFoam` 在 `PATH` 中）。

```bash
cd /home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/scripts
python3 run_cases.py
```

- 标准输出与标准错误合并写入每例目录下的 **`log.pimpleFoam.run_factory`**。
- 某一例失败不会中断后续算例；脚本结束时会打印成功/失败摘要，若有失败则进程退出码为 1。

只跑单个算例：

```bash
python3 run_cases.py --case case_0001
```

演练（不真正运行）：

```bash
python3 run_cases.py --dry-run
```

## 5. 如何查看 metadata

- **单例**：`generated_cases/case_xxxx/case_metadata.json`
- **总表**：
  - `metadata/case_index.csv`
  - `metadata/case_index.json`

在仅新增/删改算例、未整体重跑 `generate_cases.py` 时，可手动刷新总表：

```bash
cd /home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/scripts
python3 export_case_index.py
```

## 6. AI 训练数据导出（`ai_bridge/`）

算例跑完后，可在本仓库内将 `generated_cases/` 转为 `.npz` 与数据集索引（**只读** `generated_cases/`，所有写入在 `ai_bridge/`）：

```bash
cd /home/minh/OpenFOAM/minh-v2412/run/cylinder3D_factory/ai_bridge/scripts
python3 extract_ai_samples.py
python3 export_dataset_index.py
```

字段说明、时间采样与拓扑导出见 **`ai_bridge/scripts/README_ai_bridge.md`**。

## 7. 后续如何扩展参数网格

1. 在 `generate_cases.py` 中扩展列表 `U_PEAK_SCALES`、`PERIOD_SCALES`，或改为从 JSON/CSV 读取（保持标准库即可）。
2. 若需扫描 `nu`、`endTime`、`writeInterval`，在循环内传入 `utils.set_transport_nu`、`utils.set_control_dict_times` 的不同参数，并写入 `case_metadata` 字典对应字段。
3. 保持命名规范 `case_%04d`，避免与后处理脚本冲突。
4. 大规模运行时注意磁盘占用（时间目录与 `writeInterval` 强相关）。

## 8. 依赖与环境

- **Ubuntu** + **Python 3**（工厂 `scripts/` 仅标准库）。
- **`ai_bridge/`**：另需 **NumPy**（`python3-numpy` 或 `pip install numpy`），见 `ai_bridge/scripts/README_ai_bridge.md`。
- **OpenFOAM 2412**（与基准算例一致；运行阶段需要 `pimpleFoam` 可用）。
