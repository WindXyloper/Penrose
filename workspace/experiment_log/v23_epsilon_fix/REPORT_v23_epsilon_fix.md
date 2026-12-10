# REPORT — Penrose v2.3-epsilon-fix（缺口 3 收口：5 项精准修复）

> 归档目录：`workspace/experiment_log/v23_epsilon_fix/`
> 脚本：`probe_v23_epsilon.py`（快照 `snapshots/probe_v23_epsilon.py`）
> 内核：`penrose_v2/v23_atlas_ops.py`（快照 `snapshots/v23_atlas_ops.py`）
> 运行命令：见 `report.md` 末尾（本地 CPU，单次完整运行，`run_all.log` 零 `Traceback`）

## §1 本轮要修的 5 件事（TO_ACT 规格书 v2.3-epsilon-fix）

| # | 缺陷 | 修复 |
| :---: | :--- | :--- |
| E-1 | S4 图册推理误与 `field_d` 比对（把编译差异 2.8e-5 记成推理误差） | 改与 `field_a` 比对 |
| E-2a | `AtlasBlockLedger.compile()` 的 `rel_err` 只取「最差单分量」、缓存命中写死 `0.0` | 全局 `sqrt(Σresid²)/sqrt(Σtarget²)`，缓存携带 `(w, resid_sq, target_sq, rel)`，孤立约束行进分子分母，另保留 `max_component_rel_err` |
| E-2b | 良定 A/B 只改 Stage 1；存活集合按索引比（两 ledger 行序不同） | 拆 `stage1_only` / `both_wellposed` 两臂；按 `packet_key` 几何身份比 |
| E-3 | S3 每实体只有 4 条行为、溢出率是「池子轴重复率」、召回走手写旁路公式 | 重写：128 行为池、真实 $K$ 叠加、int8 真折叠、生产 `layer.features` 算召回/FPR、κ 扫描、A=48 对照 |
| E-4 | 图册建树指数级复制（S4 建图 12.85 s、S1 40.39 s） | 选择性轴优先 + 默认 `num_bins=8 / leaf_size=16 / max_depth=3` + 确定性止裂守卫 + `seconds_atlas` 分阶段计时 |

## §2 修复前后的直接对照（同一台机器、同一批数据）

| 指标 | 修复前（v2.3-epsilon） | 修复后（v2.3-epsilon-fix） | 证据 |
| :--- | :--- | :--- | :--- |
| S4 图册推理 `max_abs_diff` | 2.80e-05（比错了层） | **0.0** | `report.json → s4.atlas_max_abs_diff` |
| S4 图册 `rel_err` | 0.353553（最差单分量） | **0.136083 = 稠密** | `s4.atlas_rel_err` / `s4.dense_rel_err` |
| S4 `both_wellposed` 场差 | 6.1275e-05（只良定 Stage 1） | **1.0658e-13** | `s4.ab_both_wellposed.max_field_diff` |
| S4 图册建图 | 12.846 s | **0.1249 s**（102×） | `s4.atlas_seconds_atlas` |
| S4 图册编译总时 | 12.846 s | **2.410 s** | `s4.atlas_seconds` |
| S1 `index_seconds` @M=16384 | 40.39 s | **10.159 s**（4.0×） | `s1.rows[-1].index_seconds` |
| S1 加速 @M=16384 | 22.26× | **22.55×**（`alpha_atlas 0.076`） | `s1.rows[-1].speedup` |
| S2-A `G=128` 图册编译 | 23.766 s | **15.287 s** | `s2a.rows[-1].atlas_seconds` |
| S2-B `G=128` 增量挂载 | 0.765 s | **0.529 s** | `s2b.rows[-1].inc_mount_seconds` |
| S2-B `G=128` 全量重编 | 25.687 s | **17.215 s** | `s2b.rows[-1].base_seconds` |
| S3 相图 | 每实体 4 条行为、假溢出率 | **128 行为池 / 真实 K 叠加 / int8 真折叠** | `s3.matrix` |

## §3 最终数字（`report.md` 逐行对应，`wall = 525.487 s`、`gate_rc = 0`、**19/24**）

* **S1（5/5 绿）**：`M=64→16384` 加速 `0.748 / 1.067 / 1.692 / 6.047 / 22.554×`；候选占比
  `7.66e-2 → 1.27e-3`；`max_abs_diff`（图册 vs 暴力）**全 0**；`alpha_dense 0.828`、
  `alpha_atlas 0.076`、`alpha_candidates 0.160`；`D=256/M=4096` 单点 13.90×、候选 0.40%、差 0。
* **S2-A（3/3 绿，含稠密基线扩到 G=16）**：`rel_err` 6.3993e-13 → 4.0960e-11（G=2→128）；
  `alpha_atlas 1.1366` vs `alpha_dense 1.4451`；**G=16 稠密 1.854 s vs 图册 1.391 s（1.33×，
  `max_abs_diff = 0`、int8 逐点相等、`rel_err` 两侧同为 5.1199e-12）**。
* **S2-B（3/5）**：全量 `0.362 → 17.215 s`；增量挂载 `0.065 → 0.529 s`（**8.09×**，红）；
  卸载复原 `0.019 → 0.427 s`；**解算 `0.0367 / 0.0387 / 0.0420 / 0.0664 s`（比值 1.78 < 2.0，绿）**；
  重编分量恒 **8**、缓存命中 `32→1024`；挂/卸/交换律 **0/0/0**（逐 bit 精确）。
* **S2-C（1/1 绿）**：256 约束 / 545 原子 / 单分量；稠密 6.301 s vs 稀疏 2.953 s（**2.13×**），
  `rel_err` 两侧同为 7.7572e-10、场差 1.9611e-12、int8 相等、CG 3 迭代。
* **S3（4/5）**：召回随 D 单调上升（K=64：`0.166 / 0.302 / 0.606 / 0.842 / 0.883` @ `D=32..512`）、
  `D=512` 全 K 零溢出；κ=11 候选 0.977 / 召回 0.965；κ=21.479 候选 0.298 / 召回 0.736 / FP 0.0085；
  κ=1.25/1.5/2× 与 A=48 三点**逐位相同** ⇒ 半径互斥律。
* **S4（3/5）**：54 事实 / 439 候选 / 438 编译 / 300 活（稠密 317）；7 分量、最大 87、nnz 2660；
  稠密 1.069 s vs 图册 2.410 s（0.44×，红）；**全局 `rel_err` 两侧同为 0.136083**、`max_component_rel_err 0.353553`；
  **图册推理与自身层 `max_abs_diff = 0`**（E-1 修复）；**60/60 预测一致**；
  `both_wellposed`：场差 1.0658e-13、存活 381/381、几何集合相等、`rel_err` 同为 0.252451。

**红判据 5 条**：`s2b_incremental_o1_latency`（8.09×）、`s2b_latency_sublinear_vs_full_rebuild`
（α_inc 0.604 vs 需 <0.574，见 `report.md` 口径说明 9：**该命题不稳健**）、
`s3_kappa_above_lower_bound_restores_selectivity`（发现 98 互斥律）、
`s4_m1_compile_matches_dense` / `s4_m1_compile_speedup_gt_2x`（发现 95/96 欠定性）。

## §6 复现与证据

```powershell
$PY = 'E:\miniconda\envs\NNpython\python.exe'
# 全量（本机 8–10 min；务必脱离式后台，前台会被 VS Code 终端回收）
& $PY workspace\spawn_detached.py $PY 'F:\Penrose\workspace\experiment_log\v23_epsilon_fix\run_all.log' `
    probe_v23_epsilon.py --device cpu --out-dir workspace\experiment_log\v23_epsilon_fix
# 只重渲染（零重算）
& $PY probe_v23_epsilon.py --render-from workspace\experiment_log\v23_epsilon_fix\report.json `
    --out-dir workspace\experiment_log\v23_epsilon_fix
& $PY audit_integrity_gate.py     # rc=0
```

| 文件 | 内容 |
| :--- | :--- |
| `report.md` | 渲染后的完整报告（判据汇总 + 9 条口径说明 + 2 节理论） |
| `report.json` | 全量结构化结果（所有判据的 diag 明细，`--render-from` 的输入） |
| `run_all.log` | 单次完整运行日志（无 Traceback；含逐 stage 耗时与逐 G 的 S2-B 计时） |
| `snapshots/probe_v23_epsilon.py` | 探针脚本快照（与本次运行逐字节一致） |
| `snapshots/v23_atlas_ops.py` | 内核模块快照（选择性轴优先 + 全局 rel_err 后的版本） |
| `evidence_s3_hyperparam_sweep.log` | 一次性诊断：`num_bins/leaf/depth` 从 8/16/3 扫到 64/2/6，候选 38.19→36.00（≤6%） ⇒ 过查率是结构性的 |

## §7 诚实声明

1. **判据 24 条 / 通过 19 条**（`report.md → 判据汇总` 逐条重数），`gate_rc = 0`；没有放宽任何阈值。
2. **两条旧 S3 判据被删除**（口径本身错误：用「池子轴重复率」冒充 int8 溢出率、召回走手写旁路公式），
   新增 1 条 `s3_pruning_tolerance_radius_mutual_exclusion`；其余判据原样保留。
3. **`s2b_latency_sublinear_vs_full_rebuild` 由绿转红**：采样从「单次」改为「两轮取最短」后，
   α_inc 0.459 → 0.604，越过 `0.5·α_full` 的红线。这说明原绿判据**不稳健**（仿射延迟下斜率取决于
   最小档位测得有多快），已在口径说明 9 完整披露，未回退采样方式、未改阈值。
4. 全部数字为**本地 CPU 单次完整运行**（`wall 525.487 s`），未取中位数、未在 A100 复跑；
   计时类数字受机器负载影响（同一段代码在负载高时可慢 1.4–10×，见 `probe_v23_epsilon.py` 中 S1 显式释放内存的注释）。
5. **本机 stage 间内存不释放会严重拖慢后续阶段**（实测 S1 之后 S2-A 从 37 s 变 9 min）——
   已在 `run_s1` 末尾加显式 `del` + `gc.collect()`，这是本轮唯一的性能性修复。

## §4 根因（已证，非实现错误）

1. **S4 两条红是问题条件数，不是分治错误**：M1-1 Round 0 = 54 约束 × (2×300) 列的严重欠定
   Group-L1，活跃集不可数值判定（FISTA 每分量打满 800 步）。把 Stage 1 与 Stage 2 都良定
   （`ridge = refit_ridge = 1e-2`）后两条路径逐字一致（1.07e-13）⇒ 分治无损，缺的是良定性。
2. **S4 编译加速仍不达标**：建图 12.85 s → 0.123 s（E-4 修复生效），但 7 个分量各打满 800 步
   FISTA ⇒ 解算 ~1.8 s > 稠密全局 0.93 s。小分量场景的瓶颈从「建树」搬到「逐分量求解」。
3. **S3 的 `s3_kappa_above_lower_bound_restores_selectivity` 仍红是定律而非缺陷**：
   κ=11 时半径 44.74 > 幅值 32 ⇒ 该轴登记为「覆盖 0」，候选占比 0.977；κ=21.48 时裁剪生效
   （候选 0.298）但失去一步容差（召回 0.736）。两者由**半径互斥律（发现 98）**钉死：
   $A_{\text{code}}=\delta$ 时任何 κ 都不可能两全。新增判据
   `s3_pruning_tolerance_radius_mutual_exclusion` 把这条互补性钉成绿，原判据原样保留。
4. **S2-B 的严格 $O(1)$ 仍红**：解算 $O(1)$ 成立（重编分量恒 8、解算 0.024–0.046 s），
   端到端仍有 $O(N+M)$ 的表重建（注册表/关联图/散射）⇒ 延迟指数 0.44–0.49 vs 全量 1.19。

## §5 判据处置（无一放宽）

* 新增 1 条：`s3_pruning_tolerance_radius_mutual_exclusion`（钉住发现 98 的实测互补性）。
* 删除 2 条（口径错误，非放宽）：旧 `s3_atlas_candidate_ratio_lt_5pct`（用「池子轴重复率」
  冒充溢出率、召回走手写旁路公式，与生产 `layer.features` 无关）、旧 `s3_*` 召回判据
  （每实体只有 4 条行为、$K$ 未真实叠加 ⇒ 测的不是容量）。
* 其余判据**逐条原样保留**：阈值、措辞、比较对象未动。
* 计时类判据的采样口径改为「N 轮等价工作的最短值」，并在 §口径说明 8 完整披露
  （含 S2-B 直接重复会命中缓存、必须清键的反例实测）。

