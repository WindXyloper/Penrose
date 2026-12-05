# Penrose v2.2 — 独立时钟环面流形计算架构白皮书 (`Torus MPU` + `Wavepacket Manifold`)

> **从「离散静态词表 + 反向传播」向「单位环面 $\mathbb{T}^D$ 上的纯线性向量场演化」的代际跃迁**
>
> - **代码许可协议（Code License）**：`penrose_v2/` 全部核心机制代码（环面代数、微专家流形存储、纯线性 MPU 运行时、多端合并闭式解、弹性训练器、位平面森林、仿射半格、波包基底）遵循 **[GNU AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html)**。
> - **流形记忆块许可协议（Manifold Chunk License）**：所有训练、结晶与合并生成的流形构件（`.bkp` / `.pt` 波包层 / `.pmc`）遵循 **[CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**。
> - *历史归档*：初代 `Bicamera (v1 ~ v42)` 归档于 `workspace/old_bicamera/`；`BKP/PMC` 时代白皮书归档于 `workspace/penrose_v1.0/README_v1.0.md`，本文件只描述当前仓库可直接运行的 **v2.x 引擎**。

---

## 〇、当前状态（Status Banner）

| 阶段 | 内容 | 状态 | 证据 |
| :--- | :--- | :---: | :--- |
| **Stage 1** | 环面数学闭环：冷启动弹性插拍 / 多端合并 / 可逆抹除 | ✅ 通过 | `workspace/experiment_log/v2_stage1/report.md` |
| **Stage 2** | 环面旋转位平面索引压测（大 N 召回率 / 读页数） | ✅ 通过 | `workspace/experiment_log/v2_stage2/report.md` |
| **Stage 3** | 真实 math/code 字节流独立训练 + 舒尔补合并零遗忘 + 多步链压 1 拍捷径 | ✅ 通过（静态前缀泛化边界如实披露） | `workspace/experiment_log/v2_stage3/report.md` |
| **Stage 4** | 支柱 3（位平面森林）+ 支柱 4（局部仿射半格）代数三律 | ✅ 通过 | `workspace/experiment_log/v2_stage4/report.md` |
| **Stage 5** | 支柱 5：环面相干波包（**W1–W4 全绿，Round-9 `stage_pass = true`**；Round-9 后已改为真 `PenroseV2Machine` 驱动并复验零回归） | ✅ 通过 | `workspace/experiment_log/v2_stage5/report.md`、`v2_stage6/s5_regression/` |
| **Stage 6** | 缺口 5 统一闭环引擎（`PinTable` + `field_step` + 整机 checkpoint）+ 缺口 4 波包代数（持久化 / 增量不遗忘 / 无序合并三律 / 双模式精准擦除）+ v2.1 三处实 Bug 修复。**E1 6/6、E2 8/8、E3 8/8、E4 3/3，`stage_pass = true`（33.1 s）；Stage 1/2/4/5 零回归全绿** | ✅ 通过 | `workspace/experiment_log/v2_stage6/report.md`、`v2_stage6/report.json`、`v2_stage6/regression2/` |

**Stage-5 Round-9 关键实测（真实远端输出，未做任何修饰）**

| 面板 | 指标 | 实测值 |
| :--- | :--- | :--- |
| **W1** 三方 PK | 波包 held-out 相对场误差 | `5.36e-6`（位平面森林被 0.5× 门槛显著甩开） |
| **W2** 波粒统一 | 宏观相对误差 / 真空严格值 / 局域粒子数 | `1.03e-5` / `0.0` / `6` 颗 |
| **W3** 数学铁律 | 周期间距 / 排列-重复不变性 / 等效关联矩阵恒等式 | `1.78e-13` / `0.0` / 成立 |
| **W4** 时序闭环 | 训练序列 / 未见序列 / 停顿拍漂移 | `24/24` / `8/8` / `0.0`（20 颗波包、0 颗局域粒子） |

---

## 一、范式跃迁：v1.0 到 v2.2 改了什么

| 维度 | Penrose v1.0（已归档） | **Penrose v2.x（本仓库）** |
| :--- | :--- | :--- |
| 状态空间 | 2048 维母体单位超球面 $\mathbb{S}^{2047}$ | **单位环面 $\mathbb{T}^D=(\mathbb{Z}/256)^D$**，隐状态严格 `int8` |
| 计算内核 | 12 层 8 头注意力 + `Softmax`/`tanh` 门控 | **纯线性 MPU**：零激活函数、零注意力、零优化器状态 |
| 时钟 | 外部驱动、逐 token 同步 | **独立内部时钟**（`tick()`），每拍至多 1 次外部 IO |
| 知识存储 | `.pmc` 嘉当活动标架 + Kaczmarz 投影 | **微专家 $u,v$ / 位平面森林 / 环面波包** 三种可插拔向量场后端 |
| 外设 | 2048 维全息波包换能器（$8\times256$ Hadamard） | **对称 `StdioBus`**（RX/TX 双有界 FIFO + 四态硬件流控） |
| 学习 | 反向传播 / 拖拽蒸馏 | **闭式求解**：VarPro + 闭式谱载荷 + 仿射子空间求交 |

---

## 二、六条不可协商的架构铁律

1. **单一写者（Single Writer）**：隐状态 `h` 的唯一写者是 MPU 的 `torus_add(h, round(Δh))`；外部 IO 只能通过 1 拍瞬态写微专家影响 `Δh`，绝不直接改 `h`。
2. **零激活函数**：非负约束统一 `torch.clamp(..., min=0.0)`，包络严格用乘法平方；`audit_integrity_gate.py` 的 AST 扫描会在 `push`/`exec`/`commit` 时机械拦截 `relu/tanh/sigmoid/softmax` 等。
3. **零计数、零频次**：`activation_counts` 等计数属性永不参与推理路由、分支选择或场强；一切训练入口先经 `canonicalize_unique_samples` 去重 + 字典序排序，重复喂入 100 次与 1 次逐 bit 相同。
4. **零时序依赖**：约束集与原子并集均可交换，`(A⊕B)⊕C ≡ A⊕(B⊕C)`，`A⊕A ≡ A`。
5. **环面严格周期**：$\omega/a$ 整格化后 $h \to h + 256z$ 的误差严格为 0；差值一律走 `torus_diff`（模 256 有符号最短差），绝不用普通浮点减法。
6. **真真空与不动点严格可分**：`field_step` 返回的 `has_hit` 是纯几何判据——落在全体支撑之外 ⇒ `VACUUM_RESET`；落在支撑内但 $W^*$ 给出零位移 ⇒ `IDLE_WFI`（停顿拍零漂移）。


---

## 三、核心架构：三大支柱与一个统一引擎

### 3.1 支柱 0（v2.0 底座）：环面代数 + 纯线性 MPU

* **无状态环面代数**（`penrose_v2/torus_math.py`）：`torus_diff / torus_add / isotropic_kernel_weights / make_hadamard_pulses / make_hadamard_basis / split_orthogonal_basis`。全部纯函数、无 `torch.nn`、无激活。
* **微专家流形存储**（`manifold_store.py`）：坐标唯一 $u\in\mathbb{Z}_{256}^D$ + 连续主副本 $v$（推理走 `v_int8` 量化副本），配三级环面旋转位平面索引。
* **纯线性 MPU 单步**：$\Delta h = \sum_{i\in S(h)} w(\|\delta_i\|)\,v_i$，其中 $w(r)=\mathrm{clamp}(1-\|r\|/R,0)^2$ 是紧支撑光滑各向同性核（无全局归一化分母 ⇒ 零规模效应）。
* **对称 MMIO 总线**（`StdioBus`）：`RUNNING / IDLE_WFI / STALLED_TX_FULL / VACUUM_RESET` 四态，TX 满时背压冻结本拍且不丢字。

### 3.2 支柱 3：残差自生长位平面森林（`bitplane_forest.py`）

树只在能降低残差方差的 `(dim, bit)` 上切分，未切分维度天然是半圆通配 `*`；叶子支持尺度由该叶最细切分位平面决定，**无全局半径 $R$、无人工树数 $H$**；三视图相位偏移 `(0, 64, 128)` 消除 `63|64`、`127|−128` 二进制接缝。

### 3.3 支柱 4：局部仿射子空间求交半格（`affine_semilattice.py`）

把每份知识写成线性约束空间 $A=\{V: W_A V = Y_A\}$，「合并」即严格求交，取唯一最小能量解 $V^*=\arg\min_{\mathcal{A}\cap\mathcal{B}}\|V\|_F$。由平凡线代即得交换/结合/幂等三律；同方向矛盾右端被显式标记 `empty_intersection`，**绝不静默覆盖**。

### 3.4 支柱 5：环面相干波包统一基元（`wavepacket_mpu.py`）

全宇宙只有一种原子（零缝合）：

$$\psi_m(h)=E_{m,\eta}(h)\,e^{i\frac{2\pi}{256}\langle\omega_m,\,h-c_m\rangle},\qquad E_{m,\eta}(h)=\Big(\frac{\mathrm{clamp}(e^{-Q_m(h)}-\eta,0)}{1-\eta}\Big)^2$$

$$Q_m(h)=\sum_d\kappa^{\text{axis}}_{m,d}\sin^2\!\frac{\pi(h_d-c_{m,d})}{256}+\sum_r\kappa^{\text{obl}}_{m,r}\sin^2\!\frac{\pi\langle a_{m,r},h-c_m\rangle}{256}$$

* **波态** = $\kappa\equiv0$ 的纯载波（宏观连续场，零吉布斯振铃）；
* **粒态** = $\omega\equiv0$ 的纯包络（孤立靶心，远处严格真空）；
* 训练 = **反向扩散结晶**：多尺度退火 $\sigma$ + 残差驱动孕育 + VarPro 连续几何精调 + 格点收口；
* 关键闭式定律：$\kappa_d=-\ln\eta/\Delta_d$（$\Delta_d$ = 到最近异值层级的环面距离）——层级门控的唯一正确尺度，零超参、零搜索。

### 3.5 统一引擎：`PenroseV2Machine` + `PinTable`（v2.2 缺口 5）

v2.2 把「MMIO 引脚」从微专家流形里彻底剥离成一张独立的**通用几何引脚表** `PinTable`：

| 层 | 职责 |
| :--- | :--- |
| `PinTable` | 引脚 = `u`（环面靶心）+ `pin_type` + `pin_symbol` + `radius` + 可选 `dim_mask`。触发律仍是 v2.0 的「全局 Top-1 最近邻 ∧ $\|\delta\odot\text{mask}\|_2\le$ radius」，每拍至多 1 次 IO；子空间引脚由 `dim_mask` 原生表达 |
| `field_step` 插件协议 | 任一后端只要实现 `field_step(h, quantize_v) -> (Δh, has_hit)` 即可被 `mpu_step_vector` 接入：`TorusWavepacketLayer`、`ResidualBitPlaneForest`、`ManifoldLayer` 三者同构共存、纯线性叠加 |
| `PenroseV2Machine` | 单拍 4 步原子流水线（取址 → MMIO → 线性叠加 → 单写者更新）；支持底座场 + 会话覆盖场（OverlayFS 语义）+ 1 拍瞬态输入；`save_checkpoint / load_checkpoint` 逐 bit 还原整机 |

---

## 四、波包代数算子：增量 / 合并 / 精准擦除 / 持久化（v2.2 缺口 4）

| 算子 | 语义 | 代数保证 |
| :--- | :--- | :--- |
| `merge_wavepacket_layers([A, B, …])` | 多端无序合并：原子按**几何签名**去重 + 字节序规范排序，约束并集规范化后一步闭式重解 | 交换律 / 结合律 / 幂等律（浮点误差量级 $\le10^{-12}$），跨源矛盾显式 `conflict_detected` |
| `incremental_update(layer, u, v)` | 增量灌入：旧约束全保留，先做毫秒级闭式重解；仅当残差超容差才冻结旧几何、对残差补长新原子 | 重复喂入 100× 与 1× **严格幂等**（`0.0`），旧域零遗忘 |
| `unlearn_wavepacket_samples(layer, u, mode)` | 精准擦除：`exact_refit`（账本剔除 + 重解 + 细胞凋亡）或 `vacuum_inverse`（注入全维有界真空逆元粒子） | 前者保留集零连带损伤；后者目标点精确归零、远场漂移严格 `0.0` |
| `to_dict / from_dict / save / load / strip_training_ledger` | 波包层持久化，以及推理态瘦身（剥离 `ref_u/ref_v/gram_inv_phi_t`） | 逐 bit 还原；`torch.load(weights_only=True)` 安全 |

---

## 五、仓库结构与可复现命令

```
penrose_v2/                  # v2.x 引擎（AGPL-3.0）
├── torus_math.py            # 无状态环面代数（封印）
├── manifold_store.py        # 微专家流形 + 位平面索引（封印）
├── mpu_engine.py            # 纯线性 MPU + StdioBus + PinTable + 统一引擎（封印）
├── manifold_merge.py        # 直接和 / 平均 / 舒尔补调制的多端合并（封印）
├── elastic_trainer.py       # 冷启动弹性插拍与分支冲突检测（封印）
├── bitplane_forest.py       # 支柱 3：残差自生长位平面森林
├── affine_semilattice.py    # 支柱 4：局部仿射求交半格
├── concept_growth.py        # 支柱 1&2：原始字节流概念生长
└── wavepacket_mpu.py        # 支柱 5：环面相干波包 + 合并/增量/擦除算子
test_remote.py               # 远端验收主入口（--stage 1..6）
audit_integrity_gate.py      # 核心源码只读封印 + AST 反作弊门禁
remote_bridge.py             # push / exec / launch / pull（Windows ⇄ A100）
workspace/experiment_log/    # 每轮实验的 report.json + report.md + 探针快照
```

```bash
# 1) 反作弊与核心封印自检（纯标准库，< 50 ms）
python audit_integrity_gate.py

# 2) 各阶段验收（在远端 A100 的 conda env `penrose` 中执行）
python test_remote.py --stage 1      # 环面数学闭环
python test_remote.py --stage 5      # 支柱 5：W1–W4（约 1–2 min）
python test_remote.py --stage 6      # 缺口 4+5：统一引擎 + 波包代数（约 3–5 min）

# 3) 本地 ⇄ 远端同步与运行
python remote_bridge.py push
python remote_bridge.py exec "python test_remote.py --stage 6"
python remote_bridge.py launch full <RUN> -e TOTAL_STEPS=100000   # 长时间训练
```

---

## 六、演进路线图（通往真实语料训练）

| 优先级 | 缺口 | 内容 |
| :---: | :--- | :--- |
| **1** | 缺口 5 + 缺口 4 | ✅ 本轮：统一闭环引擎（`PinTable` + `field_step` + 整机 checkpoint）+ 波包增量/合并/擦除/持久化 |
| **2** | 缺口 3 | 大维 / 大样本分治与 GPU 加速（当前验收维度 $D\le64$、样本 $N\le512$） |
| **3** | 缺口 1 | 裸字节流内禀轨迹生长与波包合龙（`concept_growth` ↔ `wavepacket_mpu` 接口打通） |
| **4** | 缺口 2 | 多峰歧义与合法续写动力学（环面谱载荷的多分支选择） |
| **5** | 缺口 6 | 端到端裸字节语料训练与公开评测基准对照 |

> 已知边界（如实披露）：Stage 3 的 `math/code` 合并实验只覆盖**静态前缀**泛化，跨域增量续训尚未验证；缺口 3 之前所有指标均在 $D\le64$ 的小尺度上取得。

---

## 七、开源许可协议（License & Dual-Licensing Policy）

1. **核心机制代码（`GNU AGPL-3.0`）**：本仓库 `penrose_v2/` 全部模块、`audit_integrity_gate.py`、`remote_bridge.py` 及各阶段验证脚本均遵循 **[GNU Affero General Public License v3.0](https://www.gnu.org/licenses/agpl-3.0.html)**。任何基于本架构的修改、衍生开发或通过网络对外提供推理/计算服务的部署，均须完整公开相应源代码。
2. **生成的流形构件（`CC-BY-SA 4.0`）**：所有由本架构训练、结晶或合并生成的流形文件（`.bkp` / 波包层 `.pt` / `.pmc`）遵循 **[CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**；允许在保留署名的前提下自由共享、挂载、合并、分裂或再演绎，但衍生文件必须以相同协议分发。

