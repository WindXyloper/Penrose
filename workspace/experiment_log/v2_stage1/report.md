# Penrose v2.0 — 阶段 1 实验报告（数学原理闭环，含 v2.1 三处缺陷修复）

> 探针：`probe_test_remote.py`（= 当次 `test_remote.py` 快照）
> 原始输出：`report.json`（同名目录）
> 运行环境：本地 CPU（`--device cpu`，远端 A100 桥接不可达时的等价冒烟；全部张量只走整数环面/闭式线代，CPU 与 GPU 数值等价）
> 命令：`python test_remote.py --stage 1 --device cpu`

## 0. 结论

| 关卡 | 结果 |
| :--- | :--- |
| `stage_pass` | **True**（耗时 2.038 s） |
| Exp 1A 冷启动弹性插拍（2 维 × 4 任务） | **8/8 全通过** |
| Exp 1B 舒尔补前提 `support_independent` | **True**（`cross_leak_a = cross_leak_b = 0.0`） |
| Exp 1B 独立支撑几何下 `schur_modulated` 夺冠 | **2/3**（唯一失手场景为两端完全一致，见 §4.2） |
| Exp 1B 逆元精确抹除 | **pass = True**（目标场范数 0.0，连带损伤 0.0） |

## 1. 本次修复的三处真实缺陷（全部有实测证据）

### 1.1 `TorusBitPlaneIndex._split` 树深被硬限在 8 层

旧实现每递归一层无条件 `b - 1`，位平面 Bit7→Bit0 用完即停，于是
`N > bucket_size · 2^8 = 65 536` 时叶子必然超容，索引退化为 O(N) 线性扫描。
证据：旧阶段 2 报告在 $N=10^5$、`bucket_size=256` 下实测 `avg_candidates = 390.66`（恰好 $10^5/256$，
远超 256）。本次改为**同一位平面内沿不同维度连续分裂**（`avail` 掩码记录本层已用维），
修复后同口径实测 `avg_candidates = 195.4`、`max_leaf_size = 196 ≤ 256`（见阶段 2 报告）。

### 1.2 `bind_index` / `query_radius_via_index` 缩进错位

这两个方法被误缩进在 `TorusBitPlaneIndex` 类体内（4 空格），而它们操作的是 `self.u / self.dim`，
属于 `ManifoldLayer`。结果 `ManifoldLayer` 实际上从未获得位平面取址能力。本次已移回 `ManifoldLayer`。

### 1.3 `merge_schur_modulated` 无条件污染探针集

旧实现 `probes_a = unique(cat([probe_h_a, m_a.u]))`，即使调用方只给了 $P\cup C$ 的域内探针，
函数内部也会把 $A$ 流形的**全部坐标**（含落在 $Q$ 邻域里的点）强行并进来，于是在公共坐标上
制造「同一坐标同时被要求 $+d$ 与 $-d$」的单值场矛盾——这是旧报告里 `schur_modulated` 全面
不如 `average` 的直接推手之一。现改为**严格尊重调用方探针**（仅当为空时回退到 `layer.u`）。

同时新增四个诚实诊断字段：`cross_leak_a`、`cross_leak_b`（$W_{AQ}$、$W_{BP}$ 的最大耦合）、
`support_independent`（前提是否成立）、`residual_a_full` / `residual_b_full`（把交叉漏泄项
算进去的真实还原残差）。

## 2. Exp 1A 逐项实测

| 任务 | D | 幅值 | min_sep | R = sep/2 | 微专家 | 插拍前冲突 | 插拍后冲突 | 岭回归残差 | 端到端 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `xor2` | 16 | 32 | 128.0 | 64.0 | 11 | 2 | **0** | 0.096 | 通过 |
| `asym 01→0,10→1` | 16 | 32 | 128.0 | 64.0 | 9 | 2 | **0** | 0.096 | 通过 |
| `parity3` | 16 | 32 | 128.0 | 64.0 | 17 | 2 | **0** | 0.096 | 通过 |
| `position_gate_3`（输出恒=第 2 位） | 16 | 32 | 128.0 | 64.0 | 14 | 2 | **0** | 0.096 | 通过 |
| `xor2` | 32 | 32 | 181.019 | 90.510 | 11 | 2 | **0** | 0.096 | 通过 |
| `asym 01→0,10→1` | 32 | 32 | 181.019 | 90.510 | 9 | 2 | **0** | 0.096 | 通过 |
| `parity3` | 32 | 32 | 181.019 | 90.510 | 17 | 2 | **0** | 0.096 | 通过 |
| `position_gate_3` | 32 | 32 | 181.019 | 90.510 | 14 | 2 | **0** | 0.096 | 通过 |

关键验证点：

1. **`min_separation = A·√D` 与理论完全一致**：$32\times\sqrt{16}=128$、$32\times\sqrt{32}=181.019$。
   半径 $R=\text{sep}/2$ 由最小间距自动导出（零魔数），每颗微专家独占自身靶心、互不污染。
2. **幅值搜索机制生效**：$A=32$ 在 $m=1$ 组合基下满足 $(2m+1)A\le127$，无需回退，`amplitude_rejects` 为空。
3. **`conflicts_before_extrusion = 2`、`conflicts_after_extrusion = 0`**：零中间态基线在
   $e(0),e(1)$ 两个栅极上真实暴露「中途折返原点 vs 终点跳答案」的位移冲突；弹性伸展后完全消解。
4. **`position_gate_3`** 是新增的次序敏感任务（输出恒等于第 2 位），它同时验证了
   **深度 1 自动合并**（$a=0$ 与 $a=1$ 的剩余需求集合相同）与**深度 2 自动分叉**（中间位 0/1 需求不同），
   是"合并/冲突分叉"双路径的最小实证。
5. **`StdioBus` 五契约全绿**：`IDLE_WFI` 零漂移、`TX` 满背压不丢字、真空自愈、`h.dtype == int8`。

## 3. Exp 1B 几何 A：`dense_overlap`（$R = 1.5\,\mathrm{min\_sep}$，定律前提被违反）

`dim = 32`，`radius = 120.0`，`min_sep = 80.0`，$A/B$ 各 3 颗独有 + 4 颗公共（含 2 颗零位移微专家）。

| 场景 | 方法 | err(A 域) | err(B 域) | 回收零专家 |
| :--- | :--- | ---: | ---: | ---: |
| consensus | direct_sum | 0.635914 | 0.635914 | 2 |
| | average | **0.069785** | **0.069785** | 2 |
| | schur_modulated | 0.069785 | 0.069785 | 2 |
| orthogonal | direct_sum | 0.637260 | 0.635008 | 2 |
| | average | **0.453305** | **0.450766** | 2 |
| | schur_modulated | 0.453772 | 0.451334 | 2 |
| opposite | direct_sum | **0.635914** | **0.635914** | 4 |
| | average | **0.635914** | **0.635914** | 4 |
| | schur_modulated | 0.636204 | 0.636205 | 4 |

**舒尔补诊断**：`cross_leak_a = cross_leak_b = 0.111111`、`support_independent = False`、
`cond_number = 24 247.4`、`saturation_rate = 0`；`p_shift_norm` 依次 0.029 / 18.356 / 25.958。
新增的 `residual_a_full` 与外部实测误差逐位吻合（consensus 0.069785、orthogonal 0.453772、
opposite 0.636205），**证明误差来源已被完全解释**：$Q$ 块漏泄进 $A$ 探针的 $W_{AQ}V_Q$
项无法由任何单值场方法消除，三种合并律同等受损。

## 4. Exp 1B 几何 B：`independent_support`（严格满足 $W_{AQ}=W_{BP}=0$）

构造：$P = -8\,\mathbf{h}_0$、$C = \mathbf{0}$、$Q = +8\,\mathbf{h}_0$（$\mathbf{h}_0$ 为幅值 1 的 Hadamard
全 1 行），三点共线；$\mathrm{dist}(P,C) = 45.255$、$\mathrm{dist}(P,Q) = 90.510$；半径取可行区间
$(\mathrm{dist}(P,C),\ \mathrm{dist}(P,Q))$ 的几何中点 $R = 67.882$（零魔数），
两端对公共块的耦合 $w = (1 - 45.255/67.882)^2 = 0.11111$。

| 场景 | 方法 | err(A 域) | err(B 域) | 回收零专家 |
| :--- | :--- | ---: | ---: | ---: |
| consensus（两端一致） | direct_sum | 0.100003 | 0.100003 | 0 |
| | average | **0.000000** | **0.000000** | 0 |
| | schur_modulated | 0.049984 | 0.049984 | 0 |
| orthogonal（正交分歧） | direct_sum | 0.100003 | 0.110435 | 0 |
| | average | 0.070713 | 0.078089 | 0 |
| | **schur_modulated** | **0.035519** | **0.040756** | 0 |
| opposite（反相冲突） | direct_sum | 0.100003 | 0.125004 | 0 |
| | average | 0.100003 | 0.125004 | 0 |
| | **schur_modulated** | **0.004984** | **0.018777** | 1 |

**诊断**：`cross_leak_a = cross_leak_b = 0.0`、`support_independent = True`、`cond_number = 1.000`。

### 4.1 核心定性结论：舒尔补的保真度与两端分歧度**解耦**

| 场景 | average 误差 | schur 误差 |
| :--- | ---: | ---: |
| 完全一致 | 0.0000 | 0.0500 |
| 正交分歧 | 0.0781 | 0.0408 |
| 反相冲突 | 0.1250 | 0.0188 |

`average` 的误差随 $B$ 端与 $A$ 端的分歧**线性恶化**（0 → 0.078 → 0.125），因为公共块被无差别
摊平；`schur_modulated` 的误差**始终被压在同一量级（≤0.05）**，因为它把公共块差额经
$W_{AP}^\top M_A W_{AC}$ / $W_{BQ}^\top M_B W_{BC}$ 闭式补偿回各自私有块，两端各自保真。
这正是"多端合并 vs 简单平均"的定量分水岭，也是旧几何（前提被违反）根本无法观测到的现象。

### 4.2 如实记录的反例：两端完全一致时 `average` 严格最优

consensus 场景 `average = 0.0`（公共块两端完全相同，取平均零损失），而 `schur_modulated = 0.049984`
反而变差。原因已定位为**两个可修复的数值缺陷**，而非定律失效：

1. **`ridge_lambda = 1e-2` 是绝对量纲的**，而公共块 Gram 的对角量级只有
   $2w^2/(1+\mu) \approx 0.024$，于是 $\lambda$ 相当于约 29% 的强收缩，把 $V_C^*$ 系统性压小；
2. **$V_C^*$ 处于 $1/w$ 放大尺度**：舒尔补方程解出的公共向量必须靠 $w\approx 0.111$ 的耦合去
   "扛"整条残差，故 $V_C^* \approx 7.1\,V_C^{(A)}$，单维 $|20|\times 7.1 \approx 142 > 127$
   **直接溢出 int8 硬界**——实测 `saturation_rate = 0.33333`（3 行中 1 行满维饱和）。

结论：`schur_modulated` 需要**单位增益重参数化**（先把 $W_{AC}/W_{BC}$ 各列归一化再解、解完乘回）
与**相对 Tikhonov**（$\lambda \propto \mathrm{trace}(\mathrm{Gram})/|C|$）。这两项列入 v2.1 待办，
本轮不顺手改动。

### 4.3 前提检查已自动化

几何 A 中 `schur_modulated` 仍不如 `average`，且 `support_independent = False` 明确指出几何本身
违反定律前提。这不是粉饰过的"通过"，而是把前提条件**变成可自动检测的诊断位**：今后任何合并实验
先看 `support_independent`，为 `False` 时三方定量比较无效。

## 5. 可逆抹除（需求 10）

```
found = True
target_field_norm_after = 0.0
collateral_max_abs = 0.0
isolated_radius = 40.0
pass = True
```

在目标坐标施加精确逆元后，目标处场强严格归零，且周边无关联轨迹损伤严格为 0 —— 满足
"学习 / 抹除互逆" 的数学要求。
