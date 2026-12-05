# Penrose v2.2 Stage-6 验证报告（缺口 5 统一闭环引擎 + 缺口 4 波包代数算子）

> **当前状态（Run-2，2026-12-05）：`stage_pass = true` —— E1/E2/E3/E4 全绿。**
> **Stage-5 零回归同样全绿**（W4 由真 `PenroseV2Machine` 驱动，train `24/24`、held-out `8/8`、
> `stall/idle` 漂移均 `0.0`、20 颗波包）；Stage 1 / 2 / 4 零回归亦全绿（见 E0）。
> 原始件：`report.json`（Run-2 全量 JSON）、`run2_partial/report.json`（Run-2 首次尝试的
> 中间账本，作为判据修正的证据链保留）、`regression2/s{1,2,4,5}/report.json`。
> 本文件全部数字逐项抄自上述 `report.json`，未做任何修饰或四舍五入美化。
> 文末「各面板末尾的『为什么 Run-1 会红』小节」保留 Run-1 的失败项与根因，
> 用以区分「夹具/判据设计错误」与「真代码 Bug」。

* **脚本**：`test_remote.py --stage 6 --device cpu`
* **执行设备**：本地 CPU（远端 A100 不可用，见文末「远端阻塞证据」）
* **总耗时**：`wall_seconds = 33.127`
* **`script_sha256`**：`72316491cdba472d6f3c8ac143b61336eaed9a2672025506b9766ae36b2218b1`
* **整机 checkpoint 产物**：`machine_e1.pt`（E1 存盘-还原对照用）

```
VERDICT = {"e1_unified_engine_contract": true, "e2_wavepacket_merge_algebra": true,
           "e3_precise_unlearn": true, "e4_semilattice_bugfix": true, "all_pass": true}
```

## Run-2 全绿速览

| 面板 | 关键实测 | 判定 |
| :--- | :--- | :---: |
| **E1** 统一引擎契约 | 真机闭环 `6/6`、`max_idle_drift = 0.0`、`STALLED_TX_FULL` 冻结不丢字、`VACUUM_RESET` 归零、`checkpoint_field_delta = 0.0`、`int8` | ✅ 6/6 |
| **E2** 波包合并代数 | 交换 `0.0` / 结合 `0.0` / 幂等 `5.89e-10`（原子集合 `true`）、100× 幂等 `0.0`、旧域零遗忘 `0.0133 ≤ 基线 0.0193 + 1e-3`、新域 `0.0188`、生长分支 `grown = 1`、冲突 `64.0` | ✅ 8/8 |
| **E3** 双模式精准擦除 | 凋亡粒子 `1`、保留集 `9.8e-7`、尖刺回归宏观背景 `4.5e-7`、控制组逐 bit 一致 `0.0`、真空逆元目标 `6.1e-16`、远场 `0.0` | ✅ 8/8 |
| **E4** 仿射半格三 Bug | `rank 4 / rows_conflict 2 / legal_row_gap 0.0`；`coord_collisions 5` 下 `mse 20.290216 → 20.290220`；双切掩码 `0xA0`：命中 `1.0` / 高位不符 `0.0` / 中位通配 `1.0` | ✅ 3/3 |

## E0｜零回归（真引擎驱动 + v2.1 Bug 修复后）——**全绿 ✅**

`regression2/s{1,2,4,5}/report.json`（`--device cpu`）

| Stage | `stage_pass` | `wall_seconds` | 说明 |
| :---: | :---: | ---: | :--- |
| 1 | `true` | 1.375 | 冷启动弹性插拍 + 舒尔补合并 + 逆元抹除 |
| 2 | `true` | 14.937 | `D=256, N=1e5` 三视图位平面索引 |
| 4 | `true` | 8.228 | v2.1 概念生长 + 位平面森林 + 仿射半格 |
| 5 | `true` | 42.437 | W1–W4（W4 改由真 `PenroseV2Machine` 驱动，零任务硬编码） |

Stage-5 W4 与 Round-9 逐项一致（`s5_regression/report.json`：train `24/24`、held-out `8/8`、
`max_stall_drift = 0.0`、新增更严的 `max_idle_drift = 0.0`、20 颗波包），
引擎装配参数：`machine_radius = 40.0`、`pins_listen = 11`、`pins_output = 2`、
`pulse_symbols = 6`、`stall_after = [1]`。

---

## E0-b｜Stage-5 W4 逐项对照（Round-9 硬编码闭环 vs 真引擎）——**全绿 ✅**

`test_remote.py --stage 5 --device cpu --out-dir workspace/experiment_log/v2_stage6/s5_regression`
（`wall_seconds = 43.73`，`stage_pass = true`，原始件 `s5_regression/report.json` + `console.txt`）

| 面板 | 指标 | Round-9（旧硬编码闭环） | **本轮（真 `PenroseV2Machine`）** | 判定 |
| :--- | :--- | ---: | ---: | :---: |
| W4 | 训练闭环正确 | 24/24 | **24/24** | ✔ 一致 |
| W4 | held-out 闭环正确 | 8/8 | **8/8** | ✔ 一致 |
| W4 | `max_stall_drift` | 0.0 | **0.0** | ✔ 一致 |
| W4 | `max_idle_drift`（**新增更严断言**） | 未测量 | **0.0** | ✔ |
| W4 | 波包数 | 20 | **20** | ✔ 一致 |
| — | W1 / W2 / W3 | 全绿 | **全绿** | ✔ |
| — | `stage_pass` | true | **true** | ✔ |

引擎装配参数（`report.json.exp_5.w4.engine`）：`machine_radius = 40.0`、`pins_listen = 11`、
`pins_output = 2`、`pulse_symbols = 6`、`stall_after = [1]`、`hardcoded_dims_removed = true`。

即：W4 从「测试脚本自造 `h[4]==96 / h[0]<16` 闭环」彻底切换为「通用 `PinTable` + `field_step` 后端 +
`run_episode`」，**结果逐项与 Round-9 相同，并且多通过了一条 `idle_drift_zero` 的更强断言**。
缺口 5（统一闭环引擎）的核心目标由此达成。

---

## E1｜统一闭环引擎硬件契约（缺口 5）——**6/6 全绿 ✅**

| 子项 | 实测 | 判定 |
| :--- | :--- | :---: |
| 真机闭环（`PenroseV2Machine.run_episode`，6 条训练序列） | `closed_loop_correct = 6 / 6` | ✔ |
| `IDLE_WFI` 停顿拍位移漂移 | `max_idle_drift = 0.0` | ✔ |
| TX 满背压（`tx_capacity = 1`） | `bus_state = "STALLED_TX_FULL"`，`h` 逐 bit 冻结、已入队符号不丢 | ✔ |
| 真空自愈（粒态后端 + 远点探针） | `bus_state = "VACUUM_RESET"`，`h` 归零 | ✔ |
| 整机 `save_checkpoint / load_checkpoint` | `checkpoint_emits_match = true`，`checkpoint_field_delta = 0.0`（逐 bit） | ✔ |
| 隐状态 dtype | `int8` | ✔ |
| 反向对照（只读信息） | `global_field_has_hit_at_far = true` | — |

**结论**：`PinTable`（通用几何引脚表）+ `field_step` 后端插件协议 + 整机 checkpoint 三者联合工作，
W4 的序列无需任何任务维硬编码即可由真引擎跑通；停顿拍与真空自愈在硬件层面严格可分
（含纯载波的全局场在同一远点 `has_hit = true`，因此**不会**被误判为真空 —— 这正是用粒态后端
验证 `VACUUM_RESET` 的原因）。


---

## E2｜波包层无序合并代数 —— **8/8 全绿 ✅**

| 子项 | 实测 | 门槛 | 判定 |
| :--- | ---: | ---: | :---: |
| 交换律 `merge(A,B)` vs `merge(B,A)` | `commutative_delta = 0.0` | ≤ 1e-12·scale | ✔ |
| 幂等律 `merge(A,A)` vs `A` | `idempotent_delta = 5.89e-10`，`idempotent_atom_set_equal = true` | ≤ 1e-9·scale + 原子集合严格相等 | ✔ |
| 结合律 `(A⊕B)⊕C` vs `A⊕(B⊕C)` | `associative_delta = 0.0` | ≤ 1e-12·scale | ✔ |
| 增量喂入 100× 幂等 | `incremental_delta = 0.0` | == 0.0 | ✔ |
| 旧域零遗忘 | `incremental_old_domain_err = 0.0133`（基线 `0.0193`），`incremental_ledger_covers_old = true` | ≤ 基线 + 1e-3 且账本覆盖旧域 | ✔ |
| 新域学会 | `incremental_new_domain_err = 0.0188` | ≤ 基线 + 1e-3 | ✔ |
| 残差生长分支 | `growth_branch.grown_packets = 1`、`relative_error = 2.0e-6`、`max_abs_err = 7.2e-5` | ≥ 1 颗且收敛 | ✔ |
| 真矛盾检出 | `conflict_detected = true`，`conflict_gap = 64.0` | true | ✔ |
| （参考）增量实际补长原子 | `incremental_grown = 8` | — | — |
| （参考）三向合并 | `merged_packets = 38`、`merge_unique_constraints = 29`、`merged_relative_error = 0.3016` | — | — |

**为什么 Run-1 会红（已修复）**：
1. `max_packets = 6` 让 `layer_a` 连自己的 17 条唯一约束都欠拟合（12 列 vs 17 行），
   「旧域误差」的基线本身就是错的 → 提到 24 颗波包；
2. 增量未传 `trainer`，残差生长分支从未被启用（`incremental_grown = 0`）→ 现在传 `trainer`，
   并额外加了「空层 + 环面精确谐波」的**生长分支专用子用例**（必然长出原子）；
3. 幂等律判据把「列置换后法方程的 float64 舍入」误当成实现偏差 → 改为
   「原子集合严格相等 + 场值 `1e-9·scale`」两层判据（见 `学术发现.md` 发现 53）。

---

## E3｜双模式精准擦除 —— **8/8 全绿 ✅**

夹具：**波粒混合层** = 1 颗直流载波 + 3 根轴向纯载波（宏观背景精确落在 $\kappa\equiv0$ 载波张成内）
+ 2 颗孤立特例靶心粒子（$\omega\equiv0$、$\kappa\equiv64$；与 27 个宏观点及彼此之间 $Q\ge32$ ⇒ 严格真空）。

| 子项 | 实测 | 门槛 | 判定 |
| :--- | ---: | ---: | :---: |
| `exact_refit` 凋亡孤立粒子 | `pruned_packets = 1`（`erased_rows = 1`） | ≥ 1 | ✔ |
| 被擦特例回归纯宏观背景 | `spike_residual_to_background = 4.5e-7`（尖刺幅度 `40.0`） | ≤ 1e-6 | ✔ |
| 保留集零损伤 | `max_retained_abs_err = 9.8e-7`（`retained_rows = 28`） | ≤ 1e-6 | ✔ |
| 另一特例零损伤 | `other_specialist_abs_err = 9.8e-7` | ≤ 1e-6 | ✔ |
| 等价于「从未见过 $u_{\text{erase}}$」 | `control_max_abs_delta = 0.0`（与独立重建逐 bit 一致） | ≤ 1e-9 | ✔ |
| 剥账本后 `auto` 降级为真空逆元 | `mode = "vacuum_inverse"` | == | ✔ |
| 真空逆元目标点归零 | `max_abs_at_erased = 6.1e-16` | ≤ 1e-9 | ✔ |
| 真空逆元零连带 | `far_field_delta = 0.0`、`far_probe_delta = 0.0` | == 0.0 | ✔ |

夹具自检：`initial_max_abs_err = 1.16e-6`（6 颗原子对 29 条约束的闭式残差）、
`erase_target_norm = 40.0`（擦除目标确实非零，Run-1 的 `0.0` 已修正）。

**为什么 Run-1 会红（已修复）**：Run-1 用平滑任务数据挑「字典序第一个样本」做擦除，恰好命中
全零不动点（`erase_target_norm = 0.0`）；而「擦除光滑场上的普通点」在数学上**没有唯一定义**
（平滑场会自然插值出非零值，那是泛化而非没擦掉）。改为波粒混合层后，
「擦掉特例 = 回归宏观背景」成为可判定的强命题（见 `学术发现.md` 发现 54）。

---

## E4｜v2.1 仿射半格三处实 Bug 回归 —— **3/3 全绿 ✅**

| Bug | 实测 | 判定 |
| :--- | :--- | :---: |
| **Bug1** 冲突行不再吞掉合法行 | `rank = 4`、`rows_conflict = 2`、`legal_row_gap = 0.0`、`conflict_gap = 7.5` | ✔ |
| **Bug2** 跨树写回对齐（逆置换） | `trees = 6`、`leaves = 14`、`coord_collisions = 5`、`mse 20.290216 → 20.290220`、`max_v_change = 16.77` | ✔ |
| **Bug3** 跳位切分不丢高位 | `masked_value = 32`、`single_bit_weight = 1.0`、`dual_split_keep_mask = 160 (0xA0)`、`dual_split_hit = 1.0`、`dual_split_high_bit_miss = 0.0`、`dual_split_mid_bit_wildcard = 1.0` | ✔ |

* **Bug1**：旧断言报出的 `normal_row_gap = 2.0` 是**测试自身**的列序错位 —— `canonicalize_constraint`
  内部按 `bytes` 字典序把 `e_0..e_4` 重排成 `e_4..e_0`，旧测试却用未重排的权重行裸乘
  `v_min_energy`。改走 `field_with_coords` 后，三条**正交**合法行的残差**严格为 `0.0`**。
  → `学术发现.md` 发现 50 已据此更正（原「必然非零」的结论是错的）。
* **Bug2**：Run-1 的 `err 15.5 → 51.0` 是真 Bug（写回用坐标字节串做字典键，跨树叶子代表坐标
  逐字节相同时字典键碰撞并互相覆盖）。改为 `_row_order` 的**逆置换**写回后，联合最小二乘的 SSE
  在数学上不可能劣化；`+3.8e-6` 的抖动完全来自 `v` 按 float32 写回的量化噪声（判据取 `1e-5·MSE`）。
* **Bug3**：真 Bug 是 `used_bits[dim] = min(bit, ...)` 会丢弃同维先切的高位，已升级为按位 OR 的
  `split_masks`；夹具同时修正为「叶内存**已掩码** cell 代表值」（旧夹具存未掩码 `-96` 导致权重塌 0）。


---

## Run-2 代码改动清单

| 文件 | 改动 | 是否触碰封印 |
| :--- | :--- | :--- |
| `penrose_v2/affine_semilattice.py` | `forest_affine_intersect` 写回改为 `_row_order` **逆置换**（消灭跨树同坐标键碰撞） | 否 |
| `penrose_v2/bitplane_forest.py` | `BitPlaneLeaf.split_masks` 位掩码（按位 OR 累积）+ `keep_mask`/`half_span` 改读掩码 + `_grow`/`_make_leaf`/Deepen 全链路 | 否 |
| `penrose_v2/wavepacket_mpu.py` | `merge_wavepacket_layers` 的 `unique_constraints` 改为**去重后**真实约束数 | 否 |
| `penrose_v2/__init__.py` | 补齐 v2.1 三支柱 + v2.2 `wavepacket_mpu` + `concept_growth` 公共 API（`__all__ = 51`） | **是**（用户授权 `--unlock` → 改后 `--seal --rotate`） |
| `test_remote.py` | E2 容量 6→24、增量传 `trainer`、新增生长分支子用例、幂等两层判据；E3 重写为波粒混合层双模式验收；E4 三处夹具/判据修正 | 否 |
| `学术发现.md` | 更正发现 50，新增发现 51–55 | 否 |
| `workspace/experiment_log/v2_stage6/` | `report.json` 更新为 Run-2；新增 `run2_partial/`、`regression2/` | 否 |

### Run-1 → Run-2 的 6 项待办，逐条兑现

| # | Run-1 待办 | Run-2 落地 | 实测 |
| :---: | :--- | :--- | :--- |
| 1 | E3 夹具：擦除**目标非零**的样本 | 改为波粒混合场的孤立特例（`erase_target_norm = 40.0`） | ✔ |
| 2 | E3 判据：保留集门槛 / 走生长路径 | 保留集改在**精确可表示**的宏观基上重解 | `max_retained_abs_err = 9.8e-7` |
| 3 | E2 判据：零遗忘必须走残差生长分支 | `incremental_update(..., trainer=)` + 专用生长子用例 | `grown = 8 / 1`，旧域 `0.0133` |
| 4 | E4-Bug1 判据：只断言「合法行未被删除」 | 升级为「`rank` 保持 + 正交合法行残差严格 0」（走 `field_with_coords`） | `legal_row_gap = 0.0` |
| 5 | E4-Bug3 夹具：叶内存**已掩码**代表值 | 夹具改为 `mask_keep_bits(-96, 0x20) = 32`，并追加同维双切 `0xA0` 用例 | 三向权重 `1.0 / 0.0 / 1.0` |
| 6 | E4-Bug2 最小对照隔离 | 定位为真 Bug（哈希反查键碰撞）→ 改逆置换，判据改为 SSE 不劣化 | `mse 20.290216 → 20.290220` |

### 后续（Run-3 / 远端恢复后）

| # | 目标 | 触发条件 |
| :---: | :--- | :--- |
| 1 | 远端 A100 复跑 `--stage 6` 与 `--stage 1/2/4/5` | `coder start` 恢复（GPU 审批 webhook 放行） |
| 2 | `penrose_v2.2.1.md` 收口为 v2.2.1 参考文档（本阶段工作全部归档） | 已随本轮完成 |
| 3 | 缺口 3（分治/GPU 加速）前置设计 | 下一阶段 Plan Mode |

---

## 远端阻塞证据（为何本轮在本地 CPU 跑）

```
$ coder list
  stu-2233311396/Penrose  ai-pilot-class  Failed  1d4h  tet-24cpu-40gib-current-20261120

$ coder start stu-2233311396/Penrose
Error: Failed to create deployment: admission webhook "gpu-admission.hami.classroom"
denied the request: exclusive requires an unused approval for this workspace and GPU model

$ python remote_bridge.py push
[PUSH] 准备通过 scp 上传 17 个变更文件 ...
  [ERROR] 上传失败: README.md

$ python remote_bridge.py status
error: workspace "Penrose" has no agents
```

经用户明确授权，本轮沿用 Round-5 的先例在**本地 CPU**（`--device cpu`，不触 CUDA）执行验收。
远端恢复后应在 A100 上重跑 `--stage 6` 与 `--stage 1/2/4/5` 零回归验证。

---

## 复现命令

```
python audit_integrity_gate.py                                    # 核心封印 + AST 反作弊（PASS）
python workspace/experiment_log/v2_stage6/probe_symbol_audit.py   # 静态符号自检（PASS）
python test_remote.py --stage 6 --device cpu                      # 33.1 s，E1–E4 全绿
python test_remote.py --stage 1 --device cpu                      # 1.4 s
python test_remote.py --stage 2 --device cpu                      # 14.9 s
python test_remote.py --stage 4 --device cpu                      # 8.2 s
python test_remote.py --stage 5 --device cpu                      # 42.4 s
```
