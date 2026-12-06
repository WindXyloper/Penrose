# v2.2.2 结构整理（无算法变更，逐 bit 零回归）

> 时间：2026-12-06 · 设备：本地 CPU（`--device cpu`，`torch 2.9.1+cu130`，RTX 4060 Laptop 仅作 `cuda_available` 查询）
> 远端 A100 本轮不可用（`coder start` 报 GPU 准入 webhook：`exclusive requires an unused approval`），
> 故全部验收在本地 CPU 完成；GPU 恢复后需原样重跑一次 `--stage 6` + `--stage 1/2/4/5` 复核。

---

## 1. 整理动机（架构债清单）

| 债 | 现象 | 后果 |
| :--- | :--- | :--- |
| 上帝模块 | `penrose_v2/wavepacket_mpu.py` 2181 行塞了「推理基元 + 训练器 + 代数算子 + 持久化」四类职责 | 任何局部修改都要通读全文，极易误伤 |
| 上帝测试 | `test_remote.py` 3291 行含 6 个阶段全部实现 | 弱模型改一个阶段要读全文，diff 噪声巨大 |
| 注册表不对称 | `mpu_engine._field_registry()` 只注册 `TorusWavepacketLayer` | `ResidualBitPlaneForest` 挂底座后 `save_checkpoint()` 直接 `KeyError`，插件协议承诺与序列化能力脱钩 |
| 门禁盲区 | `V2_CORE_MODULES` 只来自 `CORE_PROTECTED_FILES` | 新增的 `bitplane_forest / affine_semilattice / concept_growth / wavepacket_*` **完全不参与**零激活 / 零计数扫描 |
| 测试未纳扫 | `probe_files` 只含 `test_remote.py` + 1 个历史探针 | 拆分后的 `tests/*.py` 可静默注入伪造状态 |

## 2. 改动清单（只动结构，零公式 / 零超参）

### 2.1 支柱 5 三分（2181 行 → 3 + 1）

| 文件 | 行数 | 职责 |
| :--- | ---: | :--- |
| `penrose_v2/wavepacket_layer.py` | 527 | 唯一基元 ψ_m：`canonicalize_unique_samples` + `TorusWavepacketLayer`（前向 / 持久化 / 格点结晶 / 闭式重解） |
| `penrose_v2/wavepacket_trainer.py` | 1283 | `DiffusionWavepacketTrainer`（σ 退火 + 残差孕育 + VarPro 精调），**保持可写**以便缺口 3 开发 |
| `penrose_v2/wavepacket_algebra.py` | 424 | 三律代数算子：`merge_wavepacket_layers` / `incremental_update` / `unlearn_wavepacket_samples` + `packet_key` |
| `penrose_v2/wavepacket_mpu.py` | 68 | **兼容门面**：仅 re-export，旧导入路径 100% 可用（含 `_packet_key` 别名） |

唯一行为修正（跨设备防御，CPU 上为 no-op）：`features()` 内 `h64 = h.to(dtype=torch.float64, device=self.device)`，
消除「查询张量在 CPU、层在 CUDA」时的设备错配隐患。

### 2.2 六阶段测试拆分（3291 行 → `tests/` 7 模块 + 134 行薄 CLI）

| 文件 | 行数 | 内容 |
| :--- | ---: | :--- |
| `tests/common.py` | 124 | `REPORT_ROOT` / `_device` / `_task_specs` / `_to_samples` / `_perturb` |
| `tests/stage1.py` … `tests/stage6.py` | 391 / 179 / 568 / 776 / 866 / 687 | 与 `--stage 1..6` 一一对应 |
| `test_remote.py` | 134 | 仅 argparse 调度 + `report.json` 落盘（`--stage/--out-dir/--device/--seed` 默认值**未改**） |

跨阶段依赖显式化：`stage6` ← `stage5` 的 `_v22_*` 装配函数与 `V22_HELDOUT_SEQUENCES`；`stage1/stage2` ← `common`。

### 2.3 后端注册表与序列化对称

- `bitplane_forest.py`：`BitPlaneLeaf` / `BitPlaneTree` / `ResidualBitPlaneForest` 全部补齐 `to_dict` / `from_dict`
  （树节点递归编码，保留 `split_masks` 实际切分位掩码），森林另加 `save` / `load`；
- `mpu_engine._field_registry()`：同时注册 `TorusWavepacketLayer` + `ResidualBitPlaneForest`（均惰性导入，无循环依赖）。

### 2.4 门禁升级（`audit_integrity_gate.py`）

- `V2_CORE_MODULES` 改为**自动发现** `penrose_v2/*.py` → 零激活 / 零计数扫描无盲区；
- `probe_files` 自动纳入 `tests/*.py` → 伪造状态拦截覆盖拆分后的全部测试模块；
- **分层封印**：稳定内核 9 → **13** 个文件（新增 `bitplane_forest` / `affine_semilattice` / `wavepacket_layer` / `wavepacket_algebra`）；
  `wavepacket_trainer.py` / `concept_growth.py` / `wavepacket_mpu.py` 保持可写但**仍受全量 AST 扫描**；
- `verify_experiment_reports()` 新增 `v2_stage6/report.json` 存在性 + `stage_pass` 布尔性 + `_meta` 指纹核对（不绑定随重构变化的旧 SHA）。

### 2.5 同步规则

- `remote_bridge.DEFAULT_SYNC_PATTERNS` 追加 `"tests/*.py"`，远端 A100 恢复后 `push` 不会漏文件。

## 3. 零回归实测（对重构前 `regression2/s*/report.json` 逐字段比对）

比对脚本：`probe_compare_reports.py`（滤除 `_meta.timestamp_utc` / `wall_seconds` / `script_sha256` / `query_ms` 计时字段）。

| 阶段 | `stage_pass` | CPU 耗时（重构后） | 非时间类字段差异 | 结论 |
| :---: | :---: | ---: | :---: | :--- |
| 1 | `true` | `1.47 s` | **0** | 逐 bit 一致 |
| 2 | `true` | `14.67 s` | 9（全为 `query_ms`） | 指标一致 |
| 4 | `true` | `7.89 s` | 1（`per_query_ms`） | 指标一致 |
| 5 | `true` | `41.94 s` | **0** | 逐 bit 一致 |
| 6 | `true` | `45.04 s` | 14（**全部为新增字段**） | 旧字段 0 变化 |

Stage 6 新增断言（全部 `true`）：
`e1.verdict.forest_checkpoint_bit_exact`（森林后端整机存盘 `Δ=0.0`）、
`e1.verdict.features_device_dtype_coercion`（`features()` 设备 / dtype 归一逐 bit 同值）。

完整原始输出见 `regression_compare.txt` 与 `report_stage6.json`。

## 4. 归档文件

| 文件 | 说明 |
| :--- | :--- |
| `probe_split_generator.py` | 本次拆分的**唯一发生器**：按 `ast` 已核实的 `lineno/end_lineno` 逐行搬运，附全部前置断言 |
| `probe_compare_reports.py` | 零回归比对器（纯 json，可复用） |
| `probe_freename_check.py` | 跨模块自由名检查器（本轮抓到 `tests/stage6.py` 丢失 `V22_HELDOUT_SEQUENCES`） |
| `regression_compare.txt` | 五阶段逐字段比对原始输出 |
| `report_stage6.json` | 重构后 Stage 6 全量报告快照 |

## 5. 遗留

- 远端 A100 因准入 webhook 阻塞，本轮所有数字均来自本地 CPU；GPU 恢复后必须以同一 commit 重跑一次五阶段复核。
- `wavepacket_trainer.py`（1283 行）仍是最大的活跃模块，缺口 3（多尺度孕育加速）开发时可按「候选打分 / VarPro 精调」二次拆分。
