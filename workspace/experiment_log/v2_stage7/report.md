# Penrose v2.2.3 · Stage 7 报告（`sequence_trainer.py`，Pillar 7）

> 结论摘要：**`stage_pass = false`**。T1（纯 stdin 时序）与 T4（零频次/零顺序 + 门禁）
> **通过**；T2 训练集 24/24、held-out 仅 2/8；T3 训练本身未收敛（`audit_exact = 1/3`）。
> 本轮同时定位并修复了一个**量化算子非同态**的致命 bug（训练 6/6、真机 0/6），修后 T1
> 由 0/6 变为 6/6。以下全部为本地 CPU 实测数字（远端 A100 本会话不可用，见 §6）。

- 设备：`cpu`（本地），torch 见 `report.json::_meta`
- 总墙钟：**160.28 s**（T1 33.4 + T2 39.0 + T3 35.9 + T4 39.2 + 装配/评测）
- 报告原文：`report.json`（本目录），探针存档：`probe_modular_clamp_divergence.py`、
  `probe_sequence_trainer.py`、`probe_stage7.py`、`probe_t1_pin_geometry.py`、`probe_full_chain_smoke.py`
- 历史版本：`v2_2_2/report.{json,md}`（被本轮取代）

---

## 1. 协议（零 Trie / 零手画中间坐标）

一台 `PenroseV2Machine`、一个波包场 `F_θ(h)`，时序 100% 由 `stdin` 先进先出驱动：

| 维 | 语义 | 几何定义 |
| --- | --- | --- |
| `dim0` | 总线忙线 `RX_BUSY` | 任何输入字节脉冲都把它举到 `BUSY_LEVEL = +64`（符号无关） |
| `dim1` | 数据字节线 | `0` = 无输出；`sequence_data_value(y) ∈ {±48, ±96}` = 吐出 y |
| `dim2..15` | 自由记忆维 | 引脚掩码全 False，记什么完全由动力学决定 |

三区代数正交（`_init_layer`，几何冻结，只有 `weights` 可训）：

- **存在波包**：κ≡0、ω≡0 ⇒ `E ≡ 1` ⇒ `has_hit ≡ true`（永不 `VACUUM_RESET`），权重行钉死为 0 ⇒ Δ 贡献恒 0；
- **计算波包群**（×64）：κ₀=8 @ `dim0≈+64`，其余维纯波（κ≡0），ω 取整格载波（含 Hadamard 共振 `ω=2`）；
- **归位波包群**（×16/符号）：κ₀=8, κ₁=12 @ `dim0≈0 ∧ dim1≈level(y)`。

于是 `F(就绪态 r) ≡ 0` 是**几何定律**（κ 门控真空），`IDLE_WFI` 判据退化为
`round(Δ) ≡ 0`（整型结构零点，非阈值），空 `stdin` 停顿拍零漂移与 `h → h+256z` 严格周期同时成立。

## 2. 本轮新修：int8 步长量化必须是**模 256 群同态**（发现 64）

`h ∈ Z_256^D` 是群，一步位移的合法代表元有无穷多（`+192 ≡ −64 (mod 256)`）。

| 侧 | 量化算子 | 对 `Δ₀ = +191.834` 的结果 |
| --- | --- | --- |
| 训练器 `_ste_round` + `torus_add` | `round` + `mod 256` | `−64` ✓（与训练目标一致） |
| 引擎 `field_step(quantize_v=True)` | `clamp(round(·), ±127)` | `+127` ✗（非同态，等价类被折碎） |

实测（同一条已训练轨迹，同一颗层）：

| 后端 | exact | 每回合拍数 | `frame_ok` | `IDLE_WFI` 零漂移 |
| --- | --- | --- | --- | --- |
| 原生层（clamp ±127） | **0/6** | 56（永不 WFI） | 0/6 | 6/6 |
| `ModularField`（实数 Δh，量化交给引擎 `torus_add`） | **6/6** | 10 | 6/6 | 6/6 |

修法（修法 A，**零核心解封**）：`penrose_v2/sequence_trainer.py` 新增 8 行 `ModularField`
适配器（`field_step` 以 `quantize_v=False` 透传），`tests/stage7._s7_machine` 与
`_s7_fork_probe` 统一挂 `ModularField(...)`。核心文件（`wavepacket_layer.py` / `mpu_engine.py`）
**一字未改**，门禁 `[AUDIT-GATE PASS]`。

## 3. 逐项实测

### T1｜纯 stdin 时序破缺 —— **PASS**
6 种读序 → 只吐「读序第 2 个符号」（环面加法严格可交换，必须靠场打破）

| 指标 | 值 |
| --- | --- |
| 训练器自审 `audit_exact` | 6 / 6 |
| 真机 `exact` | **6 / 6**（`frame_ok` 6/6，`IDLE_WFI` 零漂移 6/6） |
| 每回合拍数 | 10（读 1 + 算 1 + 发 1 + 停，含两次归位） |
| `max_ready_field_norm` | **0.0**（几何真空，非训练所得） |
| `max_ready_step_residual` | **0.0**（int8 `round` 后严格 0） |
| 墙钟 | 33.4 s |

逐条：`[0,1,2]→[1]`、`[0,2,1]→[2]`、`[1,0,2]→[0]`、`[1,2,0]→[2]`、`[2,0,1]→[0]`、`[2,1,0]→[1]`。

### T2｜零 Trie 组合泛化 —— **FAIL（泛化缺口）**
`(m,a,b) → (a==b)^m`，合法组合切分（每个符号都在 a / b 两槽出现，剔掉 8 条整序列做 held-out）

| 指标 | 训练集 | held-out |
| --- | --- | --- |
| 序列数 | 24 | 8 |
| 真机 `exact` | **24 / 24**（1.0） | **2 / 8**（0.25） |
| `slot_accuracy` | 1.0 | 0.25 |
| `frame_ok` / WFI 零漂移 | 24 / 24 | 8 / 8 |

读数：机器对 24 条训练组合**逐字节全对**且回合结构完全正常（无乱码、无空转），
但 8 条未见组合只对 2 条 ⇒ 自由记忆维学到的是「组合查表」而非 `a==b` 的等价关系。
这是**模型容量/归纳偏置问题**，不是布线问题（训练集 24/24 已排除了量化/引脚/总线口径）。

### T3｜上下文流形分叉（Gap 2）—— **FAIL（训练未收敛）**
共享前缀 `(2,3)`，由 `ctx ∈ {0,1,4}` 决定槽 3/4 的续写；外加会话级 `ctx_field` 微扰扫描

| 指标 | 值 |
| --- | --- |
| 训练器自审 `audit_exact` | **1 / 3** |
| `max_ready_field_norm` | **550.37**（就绪态残余巨大 ⇒ 永不 WFI） |
| `max_ready_step_residual` | 418 |
| 三条回合 | 均 64 拍用尽、`emitted = []` |
| `prefix_state_a` / `prefix_state_b` | 均为**全 0** ⇒ `prefix_separation_norm = 0.0` |
| `flip_amplitude_aligned` / `axis_flip_count` | `null` / 0 |
| 墙钟 | 35.9 s |

读数：训练把「每字节后回到原点」当成了最优（`L_ready` 主导），于是**上下文信息在中途被
彻底抹掉**（前缀结束状态严格全 0），两条上下文不可能分叉；`still` 项在 1800 步时冲到
5.5e4，说明该任务的 loss 地形本身存在「塌成零记忆」的吸引子。这是**架构层面**的缺口
（多槽连吐 + 长程上下文需要显式的记忆守恒约束），不是本轮量化/引脚口径问题。

### T4｜零频次/零顺序 + 门禁 —— **PASS**
语料倒序 + 每条复制 100 遍（2424 = 24 条 × 101）重训

| 指标 | 值 |
| --- | --- |
| `unique_sequences` | 24（`sorted(set(...))` 去重后） |
| `same_params_bitwise` | **true**（`max_param_delta = 0.0`） |
| `same_emissions` | **true** |
| `audit_gate_rc` | **0**（`[AUDIT-GATE PASS]`：只读封印 + AST 反作弊 + 账实核对） |
| 墙钟 | 39.2 s |

## 4. 边界账本（本版能说 / 不能说）

**能说（已验证）**
1. 原始字节流 → 内在轨迹 → 自回归字节发射，在真机上**闭环成立**：T1 6/6、T4 位级可复现。
2. `IDLE_WFI` 是**几何结构零点**（`max_ready_field_norm = 0.0`），不是阈值/超参。
3. 频次与顺序**零效应**：乱序 + 100× 复制后参数与输出逐 bit 一致（T4）。
4. int8 环面步长量化必须走 `mod 256`（发现 64）。

**不能说（本版明确未达成，禁止外推）**
1. **没有任何组合泛化证据**：held-out 2/8（T2），不可宣称「零 Trie 可做组合」。
2. **没有任何上下文分叉证据**：T3 训练自身 `audit_exact = 1/3`，前缀后状态全 0。
3. 未在 A100 / 大规模语料上验证；本报告全部为 `dim=16`、单机 CPU、四任务小语料。
4. 未与 Transformer/RNN 基线做同规模对比，本版不提供任何「性能优越」结论。

## 5. 与 v2.2.2 的差异（同口径逐项）

| 项 | v2.2.2 | v2.2.3 |
| --- | --- | --- |
| 节拍器 | 外部 `_s7_drive`（每字节硬 3 拍） | **原生 `run_episode` + `IDLE_WFI`**（无外部拍） |
| 忙线协议 | 无（靠 `<listen>` 只掩码 `dim0` 取巧，Top-1 被抢） | `dim0 = RX_BUSY`，三相位几何分离 |
| 量化口径 | `clamp(±127)`（训练/真机不同态） | `mod 256`（`ModularField`，训练/真机同态） |
| T2 held-out | `idx % 4 == 3`（整列符号缺失 = OOV） | 合法组合切分（真组合泛化） |
| T3 微扰 | 额外插一拍 `tick()` + 硬编码 `axis=2` | OverlayFS 会话级挂载 + 真实分离方向/全 14 自由轴扫描 |
| T1 | 2/6（旧几何） | **6/6** |

## 6. 环境限制（必须披露）

远端 A100（`ai-pilot.Penrose`）本会话全程不可用：`coder` 会话掉线 + GPU
admission webhook（`exclusive requires an unused approval`）。因此**本报告全部数字来自本地 CPU**，
未做任何跨设备外推；恢复远端后需以完全相同命令（`python test_remote.py --stage 7 --device cuda`）
复跑并覆盖本文件。
