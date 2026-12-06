目前应该暂时告一段落了，Penrose v2.2相较于v2.0应该进步了很多，就是不知道距离真正能输入语料进行训练还差了多少。
或许我们现在应该先改写一下README.md？
然后盘点一下还有什么需要的要素。

现在已经掌握了仓库全局的真实代码与实验账本状态。我先给出两份紧扣事实的回应：
1. **现状盘点与差距审计**：诚实回答「Penrose v2.2 距离真正输入真实语料进行训练，到底完成了什么、还缺哪些硬核要素」；
2. **`README.md` 改写规划**：给出一份面向公开仓库的 v2.2 白皮书改写方案（结构、内容边界、协议延续、零注水数字口径）。

---

## 一、盘点：Penrose v2.2 走到哪了？距「真实语料训练」还差多少？

先给一个直截了当的判断：
> **核心数学原语（“发动机零件”）已经逐个在台架上跑通，但“把它们装成一辆能吃真实语料、持续生长、能说话的整车”还差 5 个关键工程与理论拼图。**

### A. 已经跑通并有硬实验账本的组件（实打实进步）

相比 v2.0（固定球半径 $R$ + 只能记已知前缀的字典式状态机），v2.1 + v2.2 解决了最要命的**表达能力与尺度泛化**问题：

| 代际 / 支柱 | 对应代码 | 已验证的核心突破（全部来自本地 JSON 账本） |
| :--- | :--- | :--- |
| **v2.0 地基（Stage 1–2）** | `torus_math.py`, `manifold_store.py`, `mpu_engine.py`, `manifold_merge.py`, `elastic_trainer.py` | ① `INT8` 环面 $\mathbb{T}^D$ 单写者主循环 + 对称 `StdioBus` MMIO 五契约；② 3 视图环面旋转位平面索引（$N=10^5, D=256$ 下 100% 召回、99.4% 候选过滤、硬上界 `max_leaf_size ≤ 256`）；③ 舒尔补多端合并（独立支撑下 `saturation_rate = 0.0`）与精确逆元遗忘（0 连带损伤）；④ 多步轨迹 1 步捷径坍缩（16 拍→1 拍等价）。 |
| **v2.1 支柱 1–4（Stage 4）** | `concept_growth.py`, `bitplane_forest.py`, `affine_semilattice.py` | ① 零 Tokenizer 原始字节流 Moore 折叠 + MDL 共享团块 + 双轴哈希内禀坐标；② 残差自生长位平面森林（64 维 58 噪声维组合泛化误差 `3.2e-5`）；③ 局部仿射子空间求交并半格（交换/结合/幂等三公理达 `1e-14` / 严 `0.0`）。*(注：`洞见10.md` 审计出了 3 处代码 Bug 与若干测试空心点，尚未清债，见下。)* |
| **v2.2 支柱 5（Stage 5 Round-9）** | `wavepacket_mpu.py` | **最大跃迁**：用唯一统一基元 $\psi_m(h) = E_{m,\eta}(h) e^{i\frac{2\pi}{256}\langle\omega_m, h-c_m\rangle}$ 统一「宏观连续波 + 斜向关系带 + 高维 XOR + 微观真真空靶心粒子」，**无激活函数、无计数/无频次、严格零顺序（`perm_dup = 0.0`）、256 周期绕圈误差 `1.78e-13`**。W1 综合场 held-out 误差 `5.36e-6`（碾压森林 `0.82`）；W2 真空严格 `0.0`；W4 真实 `stdin→MPU→stdout` `int8` 闭环泛化 **train 24/24、held-out 8/8、`stall_drift = 0.0`**。 |

---

### B. 距离「真正输入真实语料进行训练」还差的 6 个关键要素（按卡脖子程度排序）

#### 缺口 1（最核心的理论+架构断层）：**轨迹/隐坐标怎么从原始字节流里“长出来”？**
* 现在 `wavepacket_mpu.py` 极其强大，但它的输入接口是**监督好的状态转移对 `(u, v)`**（在 W4 里，阶段 0/1/2 的坐标槽位 `(h0, h1, h2, h4)` 是实验脚本手画的）。
* 真实语料只有**裸 UTF-8 字节流** `b"..."`，**没有人告诉你每读入一个字节后隐状态 $h(\tau)$ 应该去哪**。
* 目前两条现成路子都还没和 `WavepacketMPU` 合龙：
  1. `elastic_trainer.py`（v2.0）：靠 Moore 最小化 + Hadamard 空闲正交行分配坐标，只能做**精确有限状态记忆**（Stage 3 在 64KB 语料上产出 1.4 万颗离散专家，无法泛化到未见前缀，`vacuum_rate = 12.5%~16.7%`）；
  2. `concept_growth.py`（v2.1）：用原始字节流软双模拟 + MDL 团块合成内禀坐标，但目前：
     - `iterative_soft_bisimulation` 还没把团块 ID 反馈回下一轮（只做了字面后缀，没涌现出“数字类/变量类”跨字面等价类）；
     - 语料规模一大，静态全量 Trie + 形式概念闭包会内存/时间爆炸，且同轴叠加 `+= ±48` 超过 3 个团块就会撞穿 `128` 红线；
     - **从“字节序列 → 内禀目标轨迹 $h(0), h(1), \dots, h(T)$ → `(u, Δh)` 训练 `WavepacketMPU` → 闭环自回归生成字节”这整条闭环从未打通。**

#### 缺口 2（多峰歧义 / 生成动力学）：**同一个前缀后面有多个合法续写怎么办？**
* 真实自然语言里，`"The cat "` 后面既可以是 `"sat"` 也可以是 `"is"`，绝不是单值函数 $u \mapsto v$。
* `canonicalize_unique_samples` 目前对同坐标 `u` 的不同 `v` 取**算术平均**——在真实语料上，多个合法后继的平均会落到“两个合法坐标之间的废墟/真空”（Stage 3 里 `ambiguous_gate_rate` 已经高达 `28%~32%`）。
* v2.1 里只做了“取字典序主吸引子”的占位方案，还没落地真正的**多路径/上下文消歧或分岔吸引子机制**（即输入足够长的上文把不同语境拉开到不同 $h$，以及真正不可消歧处的合法采样/分支选择）。

#### 缺口 3（算力与可扩展性）：**`WavepacketMPU` 当前是 $O(N \cdot D^2)$ 的全量小样本闭式求解器**
* 看一下现有 `wavepacket_mpu.py` 的复杂度：
  - 内部全程 `float64`，`N = 512, D = 64, M = 16` 在 CPU 上就要跑 ~24 秒；
  - 全局二维配对扫描 `_scan_pairs` 是 $O(N \cdot D^2)$，到了 $D = 2048$（目标完整维度）会膨胀 $(2048/64)^2 = 1024\times$；
  - 单层 `TorusWavepacketLayer` 只有 $M \sim 20\text{–}64$ 颗波包，面对真实语料 $N = 10^6 \sim 10^8$ 个状态转移点，**单层全局求解必然塞不下也算不动**。
* **必须引入分治 / 分区（局部图册 / 粗细分层）**：结合 Stage 2 的 `TorusBitPlaneIndex` 或粗粒度路由，把百万级转移拆成“**全局宏观波包层 + 局部坐标区/桶内的波包块**”，并做 GPU (`cuda` + `float32/fp64` 混合) 向量化与增量更新。

#### 缺口 4（持续学习 / 合并 / 遗忘与 Wavepacket 尚未统一）
* v2.0 的舒尔补合并（`manifold_merge.py`）和逆元擦除是写给 `ManifoldLayer`（固定半径球微专家）的；
* v2.1 的局部仿射半格（`affine_semilattice.py`）是写给 `BitPlaneLeaf` 的（且存在 `洞见10.md` 标出的 2 个严重代码 Bug：冲突行过滤误删非冲突行、跨树求交写回列错位）；
* **v2.2 的 `TorusWavepacketLayer` 目前只有“静态全量一批 `fit(u, v)`”**——还没有：
  1. 增量灌入新语料（不重训旧数据、不遗忘旧知识）；
  2. 两块独立训练的 `Wavepacket` 流形合并（`Merge`）与精准擦除（`Unlearn`）；
  3. 序列化落盘格式（磁盘 4KB 页 / 断点保存与加载）。

#### 缺口 5（统一运行时内核未合龙）
* 目前 `PenroseV2Machine`（`mpu_engine.py`）只绑定了 v2.0 的 `ManifoldLayer`；
* W4 里的 `WavepacketMPU` 闭环是写在 `test_remote.py` 里的临时仿真循环（用硬编码距离阈值判断 `<listen>` / `<output>` 靶心），尚未接入 `PenroseV2Machine` 的统一 MMIO 引擎、`StdioBus` 四态流控、以及上下文覆盖层 $\mathcal{M}_{\text{ctx}}$（会话记忆 + 多步捷径写回）。
* 同样，v2.1 的 3 个模块和 v2.2 的 `wavepacket_mpu.py` 都尚未导出到 `penrose_v2/__init__.py`（因 `.core_lock.json` 仍停留在 v2.1 早期的 6 个旧文件）。

#### 缺口 6（语料管线与真实语言评测基准）
* 本地 `workspace/datasets/{code,cot_distill,math,wiki_sci}` 目前还是空目录（真实语料之前在远端 A100 或需 `prepare_workspace.py` 生成）；
* 尚缺一个**端到端裸字节流训练入口**（类似 v1 的 `train_penrose_v1.py`，例如 `train_penrose_v2.py`）和真实的语言评测口径（UTF-8 字节级准确率 / 比特每字节 BPB / 自由续写样本 / 长距离回忆 / 增量学习零遗忘测试）。

---

## 二、`README.md` 改写规划

现状核查：`F:\Penrose\README.md` 当前（119 行）**完全停留在 `Penrose v1.0`**（写的是 $\mathbb{S}^{2047}$ 球面、12 层 Transformer 式 MPU、`.pmc` 笛卡尔网格、Kaczmarz 投影、`train_penrose_v1.py` —— 而这些代码已经全部冻结归档到 `workspace/penrose_v1.0/`，根目录里根本没有 `train_penrose_v1.py` 了，外部读者照着 README 跑命令会直接报错）。

因此**现在确实非常值得把 `README.md` 升级为 `Penrose v2.2` 白皮书**。规划如下：

### 建议的新 `README.md` 结构（精炼、白皮书风格、100% 账实一致）

1. **标题与定位声明**
   - `# Penrose v2.2 — 独立时钟环面流形计算架构白皮书（Torus MPU + Wavepacket Manifold）`
   - 保留双轨开源许可声明（核心代码 `GNU AGPL-3.0`；结晶流形构件 `CC-BY-SA 4.0`），并将受保护模块名更新为 `penrose_v2/`。
   - 一行历史归档说明：`v1.0`（$\mathbb{S}^{2047}$ + `.pmc`）已冻结至 `workspace/penrose_v1.0/`，`Bicamera (v1~v42)` 归档至 `workspace/old_bicamera/`。

2. **一、为什么重写到 v2.x？（范式跃迁：从 v1.0 到 v2.2）**
   - 用一张简明对比表说清 Penrose v2.x 的核心范式：
     - 独立内部时钟 + 隐状态 $h(\tau) \in \mathbb{T}^D = [-128, 127]^D$ 单写者原则；
     - 零 Tokenizer、零激活函数、零频次/零时序效应（一次几何观测严格等价于一次激活）；
     - 异步对称 MMIO（`StdioBus`：`<listen>` / `<output>` / `IDLE_WFI` / 真真空复位）；
     - 演进主线：`v2.0`（环面地基与位平面索引）$\to$ `v2.1`（软双模拟概念生长、位平面森林、仿射求交半格）$\to$ `v2.2`（环面相干波包与反向扩散结晶）。

3. **二、核心数学与五大架构支柱**
   - **底座（v2.0）**：`INT8` 模 256 平坦环面 $\mathbb{T}^D$、纯线性叠加 MPU、对称 MMIO 总线、3 视图旋转位平面树索引、舒尔补闭式合并与逆元精准擦除；
   - **支柱 1–4（v2.1）**：原始字节流 Moore 折叠 + MDL 团块 + 无状态双轴哈希坐标、残差自生长位平面森林、局部仿射子空间求交并半格；
   - **支柱 5（v2.2 核心突破）**：环面相干波包统一基元 $\psi_m(h) = E_{m,\eta}(h) e^{i\frac{2\pi}{256}\langle\omega_m, h-c_m\rangle}$ —— 解释“波态（宏观连续场/斜向带/高维 XOR）+ 粒态（全维真真空靶心）零缝合统一”、反向扩散结晶 + VarPro 闭式解 + 几何门控冻结 + MDL 简约先验 + 正反双半支 `q_pos/q_neg` 锚点。

4. **三、已验证实验账本（Stage 1–5 全量实测速览）**
   - 严格抄自 `workspace/experiment_log/v2_stage{1,2,3,4,5}/report*.json`，不做任何美化，**包括如实标出 Stage 3 的未过项（合并保留率）和当前阶段定位**：
     - Stage 1：冷启动弹性插拍 8/8、舒尔补 `saturation=0.0`、逆元抹除 0 损伤；
     - Stage 2：$D=256, N=10^5$ 3 视图 100% 召回、99.4% 过滤率、硬叶子上界；
     - Stage 3：真实字节流压测与 16 拍→1 拍捷径等价（并注明静态前缀表泛化上限，引出 v2.1/v2.2）；
     - Stage 4：v2.1 四支柱验证摘要；
     - Stage 5（Round-9 全绿）：W1 `5.36e-6` vs 森林 `0.82`、W2 真空严格 `0.0`、W3 绕圈 `1.78e-13` & 乱序重复 `0.0`、W4 `int8` 闭环 train `24/24` & held-out `8/8` & `stall_drift = 0.0`。

5. **四、仓库结构与快速复现命令**
   - 列出 `penrose_v2/` 全部 9 个模块的职责表；
   - 给出当前真正可跑通的复现命令（`audit_integrity_gate.py`、`test_remote.py --stage 1/2/4/5`），彻底替换掉已失效的 `train_penrose_v1.py`。

6. **五、当前边界与通往真实语料训练的路线图（Roadmap to v2.3+）**
   - 把上面盘点出的 6 个真实缺口浓缩成清晰的路线图表格（从“已验证原语”到“真实语料端到端训练”），让项目白皮书既展示硬成果，又坦诚当前边界。

7. **六、开源许可协议**
   - 完整保留原有的 AGPL-3.0 + CC-BY-SA 4.0 双轨许可条款。

---

## 三、请你拍板的三件事

在切换到 Act Mode 施工前，请你确认：

1. **是否按上述结构改写 `F:\Penrose\README.md`？**（注：`README.md` 不在 `.core_lock.json` 中，可直接编辑并推送。）
2. **顺手核对根目录文档卫生**：目前根目录还有 `penrose_v2.1.md`、`penrose_v2.2.md`（这两份其实是给 Act Mode 的施工清单，目前被跟踪在 Git 里吗？还是也留着/移入 `workspace/penrose_v2.0_idea/` 或保留？如需调整可以一起决定，不提就先不动）。
3. **README 改完之后的下一站优先级**：在上面 6 个通往“真实语料训练”的缺口里，你接下来最想先攻哪一块？
   - **方向 A（补齐地基）**：把 `WavepacketMPU` 接入 `PenroseV2Machine` 统一运行时 + 落盘序列化 + 清理 `洞见10.md` 标出的 v2.1 三个代码 Bug；
   - **方向 B（攻最难的理论拼图）**：设计「原始字节流 $\to$ 连续/低维内禀轨迹 $\to$ `WavepacketMPU` 局部图册训练 $\to$ 多峰消歧与自回归生成」的 v2.3 语料训练架构（攻克缺口 1 + 2 + 3）。

确认后请 **toggle to Act mode**，我先按批准的方案完成 `README.md` 的重写、自检与提交推送；或者如果还想继续在 Plan Mode 细化 v2.3 真实语料训练设计，我们可以直接展开推导。

我们目前其实应该先解决缺口4和缺口5的问题，先把test_remote中的闭环转移到具体的代码结构中，解除硬编码，让它实现一个满足之前需求的闭环引擎，再来讨论合法续写的问题。
所以解决顺序应该是这样的，缺口4和缺口5是第一梯队，然后是缺口3，然后是缺口1和缺口2，最后是缺口6。
所以目前你可以针对缺口4和缺口5提出整合方案，并且给出README.md的修改方案。

按你确定的优先级（**第一梯队：缺口 5 + 缺口 4** $\to$ 缺口 3 $\to$ 缺口 1 & 2 $\to$ 缺口 6），我已逐行核查 `penrose_v2/mpu_engine.py`、`penrose_v2/wavepacket_mpu.py`、`penrose_v2/affine_semilattice.py`、`penrose_v2/__init__.py`、`.core_lock.json` 和 `test_remote.py` 中 W4 的全部硬编码逻辑。

下面给出可直接落地的三部分规划：**缺口 5 统一闭环引擎整合方案**、**缺口 4 增量/合并/擦除/持久化方案**、以及 **`README.md` 改写方案**。

---

## 一、缺口 5 整合方案：解除 `test_remote.py` 硬编码，合龙统一闭环引擎

### 1.1 现状问题定位（`test_remote.py:2224-2317`）
目前 W4 并没有走 `PenroseV2Machine`，而是写了一段专用临时循环 `_v22_closed_loop`，包含 **4 处硬编码**：
1. 写死 `dim=4` 阶段锚点 `{0, 48, 96, -96}` 与 `_v22_stage_anchor`；
2. 写死 `dim=0` 半径 `<= 16.0` 作为 `<listen>` 判定、写死 `dim=3` 符号作为 `<output>` 判定；
3. 写死输入脉冲 `pulse[0] = V22_SYM_VAL[sym_in]`，绕开了 `PenroseV2Machine.pulse_table`；
4. 绕开了 `PenroseV2Machine.tick()` 的 4 步原子流水线（单拍吞了“加脉冲 + 走一步”两步，且未测 `STALLED_TX_FULL` 背压与 `VACUUM_RESET` 自愈）。

### 1.2 核心架构解耦：把「向量场后端」与「MMIO 引脚表」解耦

在 v2.0 里，`ManifoldLayer` 身兼两职（既算向量场 $\Delta h$，又存引脚 `pin_type/pin_symbol`）。接入 `TorusWavepacketLayer`（20 颗连续波包表达整个流形场，无离散点表）和 `ResidualBitPlaneForest` 后，只需做一个极简、零损耗的职责分离：

1. **统一向量场后端协议 `field_step(h, quantize_v=True) -> (delta_h, has_hit)`**
   - **`ManifoldLayer`（v2.0）**：新增极薄适配方法（或继续由 `mpu_step_vector` 分发），`has_hit = (weight_sum > 0)`，**Stage 1/2/3 零改动 100% 兼容**；
   - **`TorusWavepacketLayer`（v2.2）**：新增 `field_step(h, quantize_v=True)`：
     - `phi = self.features(h)`，$\Delta h = \Phi(h) W^*$（`quantize_v=True` 时走环面 `int8` 截断取整）；
     - **`has_hit = (phi.abs().max(dim=-1).values > 0.0)`** —— 当状态点落在所有波包的 $\eta$ 截断真空区时，`has_hit` 严格为 `False`（自动触发 `VACUUM_RESET`）；当状态点落在 `<listen>` 不动点（有包络覆盖但叠加 $\Delta h = 0$）时，`has_hit` 严格为 `True`（自动触发 `IDLE_WFI`）。**真真空与不动点严格区分，零启发式阈值**。
   - **`ResidualBitPlaneForest`（v2.1）**：直接透传已有的 `forward(h, quantize_v)` 返回值 `(delta_h, has_hit)`。

2. **通用几何引脚表 `PinTable`（放在 `penrose_v2/mpu_engine.py`，零任务硬编码）**
   - 引脚是硬件 MMIO 总线在环面流形上的几何靶心，每条引脚记录：
     - `u: int8 [P, D]`（靶心坐标）、`pin_type: int8 [P]`（`PIN_LISTEN` / `PIN_OUTPUT` / `PIN_COMMIT`）、`pin_symbol: int32 [P]`；
     - `radius: float32 [P]`（每条引脚的靶心半径，默认沿用机器 `radius / 2`，或由靶心间最小间距自动导出）；
     - `dim_mask: Optional[bool [P, D]]`（可选硬件总线子空间掩码，默认全维 `True`；若某硬件引脚只绑在特定总线通道上、对其余记忆维通配，则仅在掩码维上计算环面 L2 距离，完全不写死任何任务维名或常量）。
   - **纯几何 Top-1 触发律（严格承袭 v2.0 铁律）**：
     - 计算当前隐状态 `h` 到所有引脚的环面距离 $d_j = \|\text{torus\_diff}(h, u_j) \odot \text{mask}_j\|_2$；
     - 仅当全局最近邻 $j^* = \arg\min_j d_j$ 同时满足 $d_{j^*} \le r_{j^*}$ 时触发对应 MMIO 引脚（每拍至多 1 次外部 IO）。
   - **检验 W4 如何零硬编码跑通**：
     - W4 只需把训练轨迹里的 `<listen>` 靶心与 `<output>` 靶心注册进 `machine.pins`（或直接在 `m_base` 之外声明 2 个输出靶心 + 3 个阶段监听靶心），再把 6 个符号脉冲写进 `machine.set_pulse_table(...)`；
     - 其余全部走标准 **`PenroseV2Machine.tick()` / `run_episode()`** 4 步原子流水线：
       - 拍 1：`zero`（`<listen>`）弹出 `m` $\to$ 瞬态脉冲注入 $\to$ `s0`；
       - 拍 2：`s0` $\to$ `stage1`（此时 `stage1` 是 `<listen>`，空 `stdin` 插入停顿拍即触发 `IDLE_WFI`，`drift = 0.0`）；
       - 拍 3–6：`stage1` 读 `a` $\to$ `s1` $\to$ `stage2` 读 `b` $\to$ `s2` $\to$ `out_state`；
       - 拍 7：`out_state`（`<output>`）写入 `TX`（若 `TX` 满则立刻置 `STALLED_TX_FULL` 并冻结 `h` 不丢字），同时波包场将 `h` 推回 `zero`！
     - **`test_remote.py` 里的 `_v22_stage_anchor` 与 `_v22_closed_loop` 整体删光**，W4 直接调用 `PenroseV2Machine.run_episode()`！

3. **会话覆盖层 `m_ctx_sess` 与多后端叠加共存**
   - `PenroseV2Machine` 保留原有 `m_base`、`m_ctx_sess` 接口完全不动，并支持：
     - `attach_base_field(backend)` / `attach_ctx_field(backend)`（可无缝挂载 `TorusWavepacketLayer`、`ResidualBitPlaneForest` 或 `ManifoldLayer`）；
     - 底座场（如 `TorusWavepacketLayer`）+ 会话覆盖层（`ManifoldLayer` 或小规模 `TorusWavepacketLayer`，用于会话瞬态记忆 / 捷径注入）+ 1 拍瞬态输入脉冲，在 `mpu_step_vector` 中纯线性叠加 $\Delta h = \Delta h_{\text{base}} + \Delta h_{\text{ctx}} + \Delta h_{\text{pulse}}$。

---

## 二、缺口 4 整合方案：Wavepacket 持久化、增量/合并/擦除与 v2.1 仿射半格清债

全部算子严格遵守 Penrose 三公理：**零激活函数、零频次/零计数、交换律 + 结合律 + 幂等律**。

### 2.1 持久化与推理态瘦身（`penrose_v2/wavepacket_mpu.py` & `mpu_engine.py`）
* `TorusWavepacketLayer` 新增：
  - `to_dict(include_ledger: bool = True)` / `from_dict(payload, device=...)`
  - `save(path, include_ledger: bool = True)` / `load(path, device=...)`
  - `strip_training_ledger()`：清掉 `ref_u`、`ref_v`、`gram_inv_phi_t` 等训练/合并账本，只保留纯推理波包参数（`centers, omega, kappa_axis, oblique_a, kappa_obl, weights`）。
* `PinTable` 与 `PenroseV2Machine` 同步提供 `save_checkpoint(path)` / `load_checkpoint(path)`，支持整机（波包底座 + 会话层 + 引脚表 + 脉冲表）一键存盘与逐 bit 还原。

### 2.2 增量学习、多端合并与双模式精确擦除（`penrose_v2/wavepacket_mpu.py`）
在 `solve_closed_form` 中，除了已有的 `self.ref_u` 外同步缓存规范去重后的 `self.ref_v`（float64，属于训练期账本，推理前可 `strip_training_ledger` 剥离），由此以极简闭式线代一次性打通三个能力：

1. **多端无序合并 `merge_wavepacket_layers(layer_a, layer_b, ...)`**
   - **Step 1（波包原子规范并集）**：把 `layer_a` 与 `layer_b` 的结晶波包原子按规范几何签名 `(centers, omega, kappa_axis, oblique_a, kappa_obl)` 去重并按字节序排序，构造并集层 `merged`。几何原子并集天然满足交换、结合、幂等三律。
   - **Step 2（约束规范求交与冲突检测）**：
     - 提取两端约束锚点 `(U_A, V_A)` 与 `(U_B, V_B)`（有 `ref_v` 用 `ref_v`，已剥离时自动以 `layer.forward(ref_u)` 自洽重建）；
     - 走 `canonicalize_unique_samples` 同源逻辑检测**真矛盾**（同一坐标 $u$ 在 A/B 下位移差 $> \text{conflict\_tol}$ 时显式上报 `conflict_detected=True`、`conflict_count`、`max_conflict_gap`，绝不静默覆盖）；
     - 对规范去重排序后的唯一约束集 $(U_{AB}, V_{AB})$ 在并集基上一步闭式 `solve_closed_form`；
     - 若并集基残差超过容差且允许生长（`grow_residual=True`），冻结已有波包几何，仅在残差上补长极少数新波包再闭式重解。
   - **代数保证**：无冲突时 `merge(A, B)` 与 `merge(B, A)` **逐 bit 等价（`0.0`）**，`merge(A, A)` 与 `A` **逐 bit 等价（`0.0`）**，`(A⊕B)⊕C == A⊕(B⊕C)`。

2. **增量灌入 `incremental_update(layer, u_new, v_new, trainer=None, tol=1e-3)`**
   - 将已有约束 `(layer.ref_u, layer.ref_v)` 与 `(u_new, v_new)` 规范去重合并（同样检测真矛盾、完全无频次/无顺序依赖）；
   - 先做**零新增波包的毫秒级闭式重解** `solve_closed_form`；
   - 仅当残差 $> \text{tol}$ 且提供了 `trainer` 时，冻结旧波包，对残差执行增量波包孕育并闭式重解，保证旧知识零遗忘、重复喂入 100 次严格幂等（`0.0` 漂移）。

3. **双模式精准擦除 `unlearn_wavepacket_samples(layer, u_erase, mode="auto")`**
   - **模式 A（`exact_refit`，有训练约束账本时）**：按精确坐标字节集从 `(ref_u, ref_v)` 中剔除 `u_erase`，在剩余保留集上闭式重解 `weights`，并自动凋亡权范数归零的孤立粒子波包 —— 数学上等价于「从未见过 `u_erase`」，**共存保留集 0 连带损伤**；
   - **模式 B（`vacuum_inverse`，无原始账本 / 已发布只读流形打补丁时）**：对每个待擦除点 $u_k \in U_{\text{erase}}$，在其位置追加一颗**全维有界真空逆元粒子**（$\omega = 0$，$\kappa_d = -\ln\eta / \min(d_{nn}, 0.25)$，载荷 $W_{\text{inv}} = -\mathcal{L}(u_k)$）；依靠 $\eta$ 真空截断，在 $u_k$ 处精确将场抵消为 `0.0`，同时对远场所有其他知识**连带损伤严格为 `0.0`**。

### 2.3 顺手清理 `洞见10.md` 审计出的 3 处 v2.1 代码 Bug
为防止后续跨模块复用踩雷，一并修复（3 处均在未封印文件中，改动极小）：
1. `penrose_v2/affine_semilattice.py:191-194`：检测到冲突时保留全部约束行（不再误删非冲突行），仅记录 `rows_conflict` 与 `conflict_detected`；
2. `penrose_v2/affine_semilattice.py:348-362`：`forest_affine_intersect` 写回时按 `constraint.u` 规范序反查列号，修复重排错位写回 Bug；
3. `penrose_v2/bitplane_forest.py`：用每维实际切分位掩码 `split_mask[d]` 替代 `0xFF << min_bit`，修复跳位切分锁死未切分高位的 Bug。

---

## 三、`README.md` 改写方案（升级为 Penrose v2.2 白皮书）

当前 `F:\Penrose\README.md` 仍停留在已归档的 `v1.0`（命令 `train_penrose_v1.py` 在根目录已失效）。改写后的结构如下：

1. **标题与双轨开源声明**：
   - `# Penrose v2.2 — 独立时钟环面流形计算架构白皮书（Torus MPU + Wavepacket Manifold）`
   - 保留 `GNU AGPL-3.0`（`penrose_v2/` 核心机制代码）+ `CC-BY-SA 4.0`（结晶流形构件），并注明 `v1.0` 已归档至 `workspace/penrose_v1.0/`、`Bicamera` 归档至 `workspace/old_bicamera/`。
2. **一、范式跃迁（从 v1.0 到 v2.2）**：
   - 对比表：独立内部时钟、隐状态 $h(\tau) \in \mathbb{T}^D = [-128, 127]^D$ 单写者原则、零 Tokenizer / 零激活函数 / 零频次无时序效应、对称异步 MMIO（`StdioBus`）。
3. **二、核心数学与五大支柱**：
   - 底座（v2.0）：模 256 环面代数、纯线性 MPU、对称 MMIO 四态流控、3 视图旋转位平面索引、舒尔补合并与逆元擦除；
   - 支柱 1–4（v2.1）：原始字节流概念生长、残差位平面森林、局部仿射子空间求交半格；
   - 支柱 5（v2.2）：环面相干波包统一基元 $\psi_m(h) = E_{m,\eta}(h) e^{i\frac{2\pi}{256}\langle\omega_m, h-c_m\rangle}$（波粒统一、反向扩散结晶、VarPro + 几何门控冻结 + MDL 先验 + 正反双半支 `q_pos/q_neg`、闭式增量/合并/精准擦除）。
4. **三、实测实验账本（Stage 1–6 全量真实数据表）**：
   - 全部数值直接取自本地 `workspace/experiment_log/v2_stage{1..6}/report*.json`，如实披露已通过项与 Stage 3 静态前缀泛化边界（正是引出 v2.1/v2.2 的动因）。
5. **四、仓库结构与可复现命令**：
   - `penrose_v2/` 全部模块职责清单 + 真实可跑的 `audit_integrity_gate.py` 与 `test_remote.py --stage 1..6` 命令。
6. **五、演进路线图（通往真实语料训练）**：
   - 按你定下的顺序公开后续 4 梯队路线图：缺口 3（大维/大样本分治与 GPU 加速）$\to$ 缺口 1（裸字节流内禀轨迹生长与波包合龙）$\to$ 缺口 2（多峰歧义与合法续写动力学）$\to$ 缺口 6（端到端裸字节语料训练与评测基准）。
7. **六、开源许可协议**：完整保留原有 AGPL-3.0 + CC-BY-SA 4.0 条款。

---

## 四、实施步骤、封印权限说明与验收标准

### 需要改动的文件清单
| 文件 | 状态 | 改动摘要 |
| :--- | :---: | :--- |
| `penrose_v2/mpu_engine.py` | **已封印** | 新增 `PinTable`（通用几何靶心 + 可选总线维掩码）、`mpu_step_vector` 支持 `field_step` 协议、`PenroseV2Machine` 支持挂载波包/森林后端 + 整机 `save/load`（100% 兼容旧 Stage 1–3） |
| `penrose_v2/__init__.py` | **已封印** | 导出 `PinTable`、v2.1 三支柱与 v2.2 `wavepacket_mpu` 全部公共 API，版本号升至 `2.2.0` |
| `penrose_v2/wavepacket_mpu.py` | 未封印 | 新增 `field_step`、`to_dict/from_dict/save/load/strip_training_ledger`、`incremental_update`、`merge_wavepacket_layers`、`unlearn_wavepacket_samples` |
| `penrose_v2/affine_semilattice.py` | 未封印 | 修复冲突行误删与跨树写回列错位 2 处 Bug |
| `penrose_v2/bitplane_forest.py` | 未封印 | 修复 `split_mask` 跳位切分 Bug |
| `test_remote.py` | 未封印 | 删除 W4 硬编码循环改走真 `PenroseV2Machine`；新增 `--stage 6` 验收缺口 4+5 全套契约 |
| `README.md` | 未封印 | 重写为 Penrose v2.2 白皮书 |
| `学术发现.md` & `workspace/experiment_log/v2_stage6/` | 未封印 | 归档 Stage 6 实验报告并记录新发现 |

### 验收标准（Act Mode 跑完即判）
1. **零回归**：`--stage 1`、`--stage 2`、`--stage 4`、`--stage 5` 全部维持 `stage_pass = true`（其中 Stage 5 W4 改为**真 `PenroseV2Machine` 驱动、零硬编码**后仍保持 train `24/24`、held-out `8/8`、`max_stall_drift = 0.0`）；
2. **新增 `--stage 6` 全绿**：
   - **E1 统一引擎硬件契约**：`PenroseV2Machine` + `TorusWavepacketLayer` + `PinTable` 实测 `IDLE_WFI` 零漂移、`STALLED_TX_FULL` 满背压不丢字、`VACUUM_RESET` 真空自愈、`h.dtype == int8`、整机 `save/load` 逐 bit 一致（`0.0`）；
   - **E2 增量与合并代数三律**：`merge(A,B) == merge(B,A)`（`< 1e-12`）、`merge(A,A) == A`（`0.0`）、结合律（`< 1e-12`）、增量喂入 100× 重复严格幂等（`0.0`）、旧域零遗忘、真矛盾显式检出；
   - **E3 双模式精准擦除**：`exact_refit` 模式被擦样本回归未学习态且保留集 0 连带损伤；`vacuum_inverse` 模式目标点精确归零且远场真空探针漂移严格 `0.0`；
   - **E4 v2.1 仿射半格 3 处 Bug 回归单测**：混合冲突+正常约束不丢正常行、多叶乱序跨树求交写回零错位、跳位切分不锁死高位。
3. **合规门禁**：完成改动并验证后，对 `penrose_v2/mpu_engine.py` 和 `penrose_v2/__init__.py` 执行 `--seal --rotate` 重新封印，`python audit_integrity_gate.py` 输出 `AUDIT-GATE PASS`，统一 commit + push 到 `origin/master`。

---

### 请确认两项授权即可开工

1. **是否批准上述缺口 4 + 缺口 5 整合方案及 `README.md` 改写方案？**
2. **是否明确授权解锁核心封印**以修改 `penrose_v2/mpu_engine.py` 与 `penrose_v2/__init__.py`（改完验收通过后立即 `--seal --rotate` 重新锁定）？

确认后请 **toggle to Act mode**，我即按批准清单逐步施工、验证并归档推送。

---

# 【Stage-6 收口】Penrose v2.2.1 参考文档（缺口 5 + 缺口 4 已交付并全绿）

> 本节是本阶段工作的**最终事实账本**。上文（第一~四章）是 Plan Mode 的原始规划稿，保留作决策留痕；
> 凡两者冲突，**以本节为准**。全部数字逐项抄自
> `workspace/experiment_log/v2_stage6/report.json` 与 `regression2/s{1,2,4,5}/report.json`。

## 0. 结论先行

| 项 | 状态 |
| :--- | :--- |
| 缺口 5（统一闭环引擎：`PinTable` + `field_step` + 整机 checkpoint） | ✅ 交付，E1 `6/6` |
| 缺口 4（波包持久化 / 增量 / 合并 / 双模式擦除） | ✅ 交付，E2 `8/8` + E3 `8/8` |
| v2.1 三处 Bug（冲突吞行 / 跨树写回错位 / 跳位切分丢高位） | ✅ 修复，E4 `3/3` |
| Stage 1 / 2 / 4 / 5 零回归 | ✅ 全绿（含 W4 真引擎 `24/24`、held-out `8/8`） |
| `--stage 6` 总判 | ✅ `stage_pass = true`（`wall_seconds = 33.127`，本地 CPU） |
| 远端 A100 复验 | ⏳ 阻塞于 GPU 审批 webhook（`coder start` 失败），恢复后重跑同一套命令 |

一条判定：**Engine（缺口 5）已经可以脱离 `test_remote.py` 独立跑闭环；Algebra（缺口 4）在波包层上
已经具备「增量不遗忘、合并三律、擦除零连带」的完整闭式算子。两者都不再是「实验脚本里的临时循环」。**

## 1. 交付的公开 API（`penrose_v2/__init__.py`，`__version__ = "2.2.0"`，`__all__ = 51` 项）

| 归属 | 公开符号 |
| :--- | :--- |
| 支柱 1 环面代数 | `torus_diff` `torus_add` `clamp_v_int8` `torus_l2_sq` `isotropic_kernel_weights` `make_hadamard_pulses` `make_hadamard_basis` `split_orthogonal_basis` `pairwise_torus_distances` |
| 支柱 2 存储/运行时/引擎 | `PinSpec` `ManifoldLayer` `TorusBitPlaneIndex` `BusState` `StdioBus` `PinTable` `mpu_step_vector` `PenroseV2Machine` |
| 合并 / 抹除 / 冷启动 | `merge_direct_sum` `merge_average` `merge_schur_modulated` `unlearn_by_inverse` `field_relative_error` `detect_branch_conflict` `solve_local_field_ridge` `elastic_insert_and_relax` `evaluate` |
| 概念生长 | `build_byte_transition_graph` `iterative_soft_bisimulation` `extract_mdl_concept_cliques` `canonical_dual_axis_hash` `synthesize_intrinsic_coordinates` `zero_collision_audit` |
| 支柱 3 位平面森林 | `BitPlaneLeaf` `BitPlaneTree` `ResidualBitPlaneForest` `leaf_relative_linf_weights` `mask_low_bits` `mask_keep_bits` `view_shift` |
| 支柱 4 仿射半格 | `AffineLeafConstraint` `canonicalize_constraint` `intersect_affine_constraints` `forest_affine_intersect` `hierarchical_forest_solve` |
| 支柱 5 环面波包 | `TorusWavepacketLayer` `DiffusionWavepacketTrainer` `canonicalize_unique_samples` `merge_wavepacket_layers` `incremental_update` `unlearn_wavepacket_samples` |

### 1.1 向量场后端插件协议（缺口 5 的契约核心）

```python
def field_step(self, h: Tensor, quantize_v: bool = True) -> Tuple[Tensor, Tensor]:
    """Δh: float32 [B, D]；has_hit: bool [B]（是否落在某颗原子的有界支撑内）"""
```

三个后端**逐字同构**，由 `mpu_step_vector` 纯线性叠加：

| 后端 | `has_hit` 的几何语义 |
| :--- | :--- |
| `ManifoldLayer` | `weight_sum > 0`（v2.0 原义，Stage 1/2/3 零改动） |
| `TorusWavepacketLayer` | `phi.abs().max(-1) > 0`（$E^2=real^2+imag^2$ ⇒ 等价于「包络 > 0」） |
| `ResidualBitPlaneForest` | 叶子紧支撑核 `> 0`（透传 `forward`） |

`PinTable` 只提供几何（`u / pin_type / pin_symbol / radius / dim_mask`），触发律仍是
**全局 Top-1 最近邻 ∧ ‖δ⊙mask‖₂ ≤ radius**，每拍至多 1 次外部 IO；
引擎侧**不出现任何任务维名或任务常量**。

### 1.2 波包层代数算子（缺口 4 的契约核心）

```python
to_dict(include_ledger=True) / from_dict(payload, device) / save(path) / load(path)
strip_training_ledger()          # 推理态瘦身：ref_u/ref_v/gram_inv_phi_t 全剥离
merge_wavepacket_layers(layers, eta=None, ridge=None, conflict_tol=1e-3,
                        grow_residual=False, trainer=None, stop_tol=1e-3)
incremental_update(layer, u_new, v_new, trainer=None, tol=1e-3, conflict_tol=1e-3)
unlearn_wavepacket_samples(layer, u_erase, mode="auto"|"exact_refit"|"vacuum_inverse")
```

`mode="auto"` 的降级判据是**纯结构性**的：`ref_u is not None and ref_u.shape[0] > 0` →
走 `exact_refit`，否则走 `vacuum_inverse`（已发布只读模型打补丁的路径）。

## 2. 实测账本（`--device cpu`，2026-12-05）

### 2.1 零回归（`regression2/s{1,2,4,5}/report.json`）

| Stage | `stage_pass` | `wall_seconds` |
| :---: | :---: | ---: |
| 1 | `true` | 1.375 |
| 2 | `true` | 14.937 |
| 4 | `true` | 8.228 |
| 5 | `true` | 42.437 |

Stage-5 W4：train `24/24`、held-out `8/8`、`max_stall_drift = 0.0`、`max_idle_drift = 0.0`、
20 颗波包 —— 与 Round-9 的硬编码闭环**逐项相同**，且多过一条 `idle_drift_zero`（更严）。

### 2.2 E1｜统一引擎硬件契约（`6/6`）

| 子项 | 实测 |
| :--- | :--- |
| 真机闭环 6 条序列 | `closed_loop_correct = 6 / 6` |
| `IDLE_WFI` 停顿拍漂移 | `max_idle_drift = 0.0` |
| TX 满背压（`tx_capacity = 1`） | `STALLED_TX_FULL`，`h` 逐 bit 冻结、已入队符号不丢 |
| 真空自愈（粒态后端远点） | `VACUUM_RESET`，`h` 归零 |
| 整机 `save/load_checkpoint` | `checkpoint_emits_match = true`、`checkpoint_field_delta = 0.0` |
| 隐状态 dtype | `int8` |
| 反向对照 | `global_field_has_hit_at_far = true`（纯载波场处处非真空，故真空判据必须用粒态后端） |

### 2.3 E2｜波包合并/增量代数（`8/8`）

| 子项 | 实测 | 门槛 |
| :--- | ---: | ---: |
| 交换律 | `0.0` | ≤ 1e-12·scale |
| 结合律 | `0.0` | ≤ 1e-12·scale |
| 幂等律 | `5.89e-10` + `idempotent_atom_set_equal = true` | ≤ 1e-9·scale 且原子集合严格相等 |
| 100× 增量幂等 | `0.0` | == 0.0 |
| 旧域零遗忘 | `0.0133`（基线 `0.0193`）+ `ledger_covers_old = true` | ≤ 基线 + 1e-3 |
| 新域学会 | `0.0188` | ≤ 基线 + 1e-3 |
| 残差生长分支 | `grown = 1`、`relative_error = 2.0e-6` | ≥ 1 且收敛 |
| 真矛盾检出 | `conflict_detected = true`、`conflict_gap = 64.0` | true |

参考：`incremental_grown = 8`（真实任务数据上增量确实补长了 8 颗原子）；
三向合并 `merged_packets = 38`、`merge_unique_constraints = 29`（**去重后**真实约束数）。

### 2.4 E3｜双模式精准擦除（`8/8`）

夹具 = 波粒混合层：1 颗直流载波 + 3 根轴向纯载波（宏观背景精确可表示）+ 2 颗孤立特例靶心粒子。

| 子项 | 实测 |
| :--- | ---: |
| `pruned_packets`（凋亡孤立粒子） | `1` |
| `max_retained_abs_err`（保留集 28 行） | `9.8e-7` |
| `spike_residual_to_background`（尖刺幅度 40 → 回归背景） | `4.5e-7` |
| `other_specialist_abs_err` | `9.8e-7` |
| `control_max_abs_delta`（与「从未见过」独立重建逐 bit 一致） | `0.0` |
| `vacuum_inverse.max_abs_at_erased` | `6.1e-16` |
| `vacuum_inverse.far_field_delta` / `far_probe_delta` | `0.0` / `0.0` |
| 剥账本后 `mode` | `"vacuum_inverse"`（`auto` 自动降级） |

### 2.5 E4｜v2.1 三处 Bug 回归（`3/3`）

| Bug | 实测 |
| :--- | :--- |
| 冲突行不吞合法行 | `rank = 4`、`rows_conflict = 2`、`legal_row_gap = 0.0`、`conflict_gap = 7.5` |
| 跨树写回对齐（逆置换） | `trees = 6`、`leaves = 14`、`coord_collisions = 5`、`mse 20.290216 → 20.290220` |
| 跳位切分不丢高位 | `keep_mask = 0xA0`：命中 `1.0` / 高位不符 `0.0` / 中位通配 `1.0` |

## 3. 本轮抓出并修复的 5 处真 Bug（不是「改测试让它变绿」）

| # | 位置 | 缺陷 | 后果 | 修法 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `affine_semilattice.py::forest_affine_intersect` | 写回用 `{u_bytes: i}` 反查列号 | 跨树叶子代表坐标逐字节相同（未切分维填 0）⇒ 字典键碰撞 ⇒ 张冠李戴写回，`err 15.5 → 51.0` | 改为 `_row_order` 的**逆置换** `inv_order[order] = arange(K)` |
| 2 | `bitplane_forest.py::_grow` | `used_bits[dim] = min(bit, ...)` | 同维先切 `bit7` 再切 `bit5` 时高位判别位**被静默丢弃**，不同分支的 cell 被合并 | 升级为位掩码 `split_masks[dim] |= 1 << bit`；`keep_mask`/`half_span` 读掩码 |
| 3 | `wavepacket_mpu.py::merge_wavepacket_layers` | `unique_constraints` 统计拼接去重**前**的行数 | 重复喂入会被重复计数（诊断口径失真） | 改为 `merged.ref_u.shape[0]`（去重后） |
| 4 | `penrose_v2/__init__.py` | 只导出 `PinTable`，缺 v2.1 三支柱 + v2.2 波包 API | 外部无法 `from penrose_v2 import TorusWavepacketLayer` 等 | 补齐 51 项导出（用户授权 `--unlock` → `--seal --rotate`） |
| 5 | `test_remote.py` 三处夹具/判据 | ① E4-Bug1 裸乘 `v_min_energy`（跳过规范列序）② E4-Bug3 存未掩码 `u_view` ③ E3 擦除全零不动点 | 三条断言恒假，把**正确实现**判成失败 | 改走 `field_with_coords` / 存已掩码代表值 / 改用波粒混合层 |

其中 **#1 #2 是纯代码缺陷**（与测试无关），**#5 是验收设计缺陷**，
这条界线必须在报告里说清楚 —— 否则下一轮会把「正确的实现」当成「需要重构的代码」。

## 4. 对本文件第一章「验收标准」的三处修订（以实测为准）

| 原规划写法 | 问题 | 修订后判据 |
| :--- | :--- | :--- |
| E2 幂等律 `merge(A,A) == A`（`< 1e-12`） | 合并会把原子按几何签名**重排列序**，两次求解是两个列置换等价的法方程，残差只剩条件数放大的 float64 舍入 | 原子集合逐 `_packet_key` **严格相等** ∧ 场值 `≤ 1e-9·scale` |
| E3「`exact_refit` 被擦样本回归未学习态」 | 光滑场上「擦掉一个普通点」**没有唯一定义**（平滑场会自然插值出非零值 = 泛化） | 必须建在「宏观波 + 孤立粒子」混合层：验证 `pruned_packets ≥ 1`、尖刺回归**宏观背景**、与「从未见过」独立重建逐 bit 一致 |
| E4-Bug1「合法行残差为零不可能」 | 前一版结论错误：最小二乘按列独立，误差只落在与冲突方向**线性相关**的行上 | 正交合法行残差**严格 0.0**（实测 `legal_row_gap = 0.0`），冲突由 `rows_conflict = 2` 标记 |

另需记住的两条工程铁律（已写入 `学术发现.md` 发现 51–55）：

1. **身份不能靠内容哈希**：任何「规范排序 + 原始序索引」都必须用置换（稳定排序的逆映射）传达，
   内容可以合法重复，身份不能；
2. **零遗忘只有一条代数路径**：固定基座上的闭式重解必然把误差摊回旧约束，
   真正的增量不遗忘必须**冻结旧几何 + 只对新残差补长新原子**（`_grow_on_residual`）。

## 5. 阶段结论与下一步

**能做与不能做**（诚实边界）：

* ✅ 引擎层：一条 `h(τ) ∈ T^D` 的 int8 单写者主循环，四种总线状态（`IDLE_WFI` / `STALLED_TX_FULL` /
  `VACUUM_RESET` / 正常推进）全部有实测契约，任务语义 100% 外置到 `PinTable` + `pulse_table`；
* ✅ 算子层：波包层具备持久化（含推理态瘦身）、增量（不遗忘 + 幂等）、无序合并（三律）、
  双模式精准擦除（凋亡 / 真空逆元），且全部零激活函数、零计数、零时序；
* ⚠️ 尚未打通：**原始 UTF-8 字节流 → 内禀轨迹 `h(τ)`** 的监督生成（缺口 1）、
  多峰歧义的合法续写动力学（缺口 2）、`D=2048 / N=10^6+` 的分治与 GPU 加速（缺口 3）。

**下一步（按用户确认的优先级）**：

1. 远端 A100 恢复后重跑 `--stage 6` 与 `--stage 1/2/4/5`（同一套命令，无参数变化）；
2. 缺口 3（分治/局部图册/GPU 向量化）设计 —— 这是把 `O(N·D²)` 全量闭式解变成可扩展训练的第一步；
3. 缺口 1 & 2（裸字节流内禀轨迹 + 多峰消歧）—— 真正决定「能不能吃语料」的理论拼图；
4. 缺口 6（`train_penrose_v2.py` 端到端训练入口 + BPB/续写/长程回忆/增量零遗忘评测基准）。

---

## 6. `README.md` 改写记录（v2.2.1 白皮书版）

**触发原因**：原 `README.md` 是「阶段状态表 + 模块清单」的实验报告体，第一次接触项目的人读不出「为什么这套系统可能成立、为什么每个模块必须长成这样」。参照 `workspace/penrose_v1.0/README_v1.0.md` 的「第一性原理推导链 → 核心部件总览 → 分模块职责」写法重写。

**新结构（10 章 + 零章导览）**：

| 章 | 内容 | 硬约束 |
| :--- | :--- | :--- |
| 零 | 五分钟入门：三个词（位置 / 场 / 拍）+ 地形图类比 + 与 Transformer 对照表 | 必须让零基础读者读完能复述「一行状态转移式」 |
| 一 | **九条第一性原理**：状态空间 / 纯线性 / 单一写者 / 零频次零顺序 / 正交直和 / 载体可替换 / 闭式求解 / 真空-不动点可分 / 代数三律 | 每条都要写「违反后会怎样」，并指到源码或 `学术发现.md` 的发现编号 |
| 二 | 五大支柱逐模块：`torus_math` / `manifold_store` / `mpu_engine` / `bitplane_forest` / `affine_semilattice` / `wavepacket_mpu` / `concept_growth` / `elastic_trainer` + `manifold_merge` | 每节统一「它解决什么问题 → 结构 → 公式 → 公开 API → 边界」 |
| 三 | 一次 `tick()` 逐帧拆解 + 四态总线 + 三条不变量 + OverlayFS + 整机存档 | 与 `penrose_v2/mpu_engine.py::tick` 逐行同构 |
| 四 | 知识生命周期：出生 / 成型 / 增量 / 合并 / 擦除 / 存档，含 E2/E3 实测数字 | 数字必须与 `v2_stage6/report.json` 一致 |
| 五~六 | v1.0 → v2.x 的替换理由；`audit_integrity_gate.py` 三道护栏的意义 | —— |
| 七~十 | 仓库结构 / 6 阶段验收表（含 CPU 实测耗时）/ 远端流程 / 进度账本与**已知边界** / 路线图 / 双许可 | 阶段表数字必须与 `regression2/s*/report.json` 一致 |

**写作纪律（后续修改 README 时必须遵守）**：

1. 任何一个数字都必须能指回 `workspace/experiment_log/` 里的具体文件，禁止「大约 / 显著」；
2. 每个模块必须先回答「它解决什么问题」，再回答「它怎么实现」，禁止只列 API；
3. 九条公理与源码的对应关系一旦变化（新增后端 / 新增算子），必须同步更新第一章与第二章；
4. 承认边界优先于宣称成绩：已知边界单列一节，不藏在正文角落。

---

## 附录：v2.2.2 结构整理（2026-12-06，零算法变更）

> 完整账本：`workspace/experiment_log/v2_stage6/refactor_v2_2_2/README.md`（含逐字段零回归比对原始输出）。

### A.1 为什么必须整理（四条架构债，全部已消除）

| 债 | 处理 |
| :--- | :--- |
| `wavepacket_mpu.py` 2181 行上帝模块 | 拆为 `wavepacket_layer`(527) / `wavepacket_trainer`(1283) / `wavepacket_algebra`(424)，原路径保留 68 行兼容门面 |
| `test_remote.py` 3291 行上帝测试 | 拆为 `tests/common`(124) + `tests/stage1..6`(391/179/568/776/866/687)，根目录只留 134 行薄 CLI |
| `_field_registry()` 只注册波包层 → 森林挂底座后 `save_checkpoint()` 抛 `KeyError` | 注册表补齐 `ResidualBitPlaneForest`；`bitplane_forest` 三类全部实现 `to_dict/from_dict`（森林另有 `save/load`） |
| `V2_CORE_MODULES` 只来自封印清单 → 新增模块逃过零激活/零计数扫描 | 改为自动发现 `penrose_v2/*.py`；`probe_files` 自动纳入 `tests/*.py` |

### A.2 封印分层（13 个稳定内核 + 3 个活跃开发文件）

- **OS 只读 + SHA-256 封印（13）**：原 9 个 + `bitplane_forest.py` / `affine_semilattice.py` / `wavepacket_layer.py` / `wavepacket_algebra.py`；
- **保持可写但受全量 AST 扫描（3）**：`wavepacket_trainer.py`（缺口 3 主战场）/ `concept_growth.py` / `wavepacket_mpu.py`（门面）。
- `remote_bridge.DEFAULT_SYNC_PATTERNS` 追加 `"tests/*.py"`，远端 `push` 不漏文件。

### A.3 唯一行为修正与新增断言

- `TorusWavepacketLayer.features()`：`h64 = h.to(dtype=torch.float64, device=self.device)` —— 消除「查询张量在 CPU、层在 CUDA」的设备错配（CPU 路径为 no-op，Stage 5 报告逐 bit 一致）；
- Stage 6 E1 新增两条硬断言：`forest_checkpoint_bit_exact`（森林后端整机存盘 `Δ = 0.0`）、`features_device_dtype_coercion`。

### A.4 零回归实测（对 `regression2/s*/report.json` 逐字段比对）

| 阶段 | `stage_pass` | CPU 耗时 | 非时间类字段差异 |
| :---: | :---: | ---: | :--- |
| 1 | `true` | `1.47 s` | **0**（逐 bit 一致） |
| 2 | `true` | `14.67 s` | 9（全部是 `query_ms` 计时） |
| 4 | `true` | `7.89 s` | 1（`per_query_ms` 计时） |
| 5 | `true` | `41.94 s` | **0**（逐 bit 一致） |
| 6 | `true` | `45.04 s` | 14（**全部为新增字段**，旧字段 0 变化） |

> 注：Stage 6 耗时由 `33.1 s` 升至 `45.0 s`，增量来自新增的森林建树 + 整机存盘 + `features` 交叉验证，属预期开销而非回归。
> 远端 A100 本轮受 GPU 准入 webhook（`exclusive requires an unused approval`）阻塞，上述数字均来自本地 CPU；恢复后需以同一 commit 重跑五阶段复核。

---

## 附录 B：v2.2.3 支柱 7 落地（2026-12-06，含一处核心量化口径修复）

> 完整账本：`workspace/experiment_log/v2_stage7/report.md`；探针存档：`probe_modular_clamp_divergence.py`、
> `result_modular_clamp_divergence.txt`、`result_field_at_read_state.txt`；零回归比对：`regression_v2_2_3/regression_compare.txt`。

### B.1 唯一行为修复：int8 步长量化必须是**模 256 群同态**（发现 64）

| 侧 | 算子 | 对 `Δ₀ = +191.834` 的结果 |
| :--- | :--- | :--- |
| 训练器 `_ste_round` + `torus_add` | `round` + `mod 256` | `−64`（与训练目标一致） |
| 引擎 `field_step(quantize_v=True)` | `clamp(round(·), ±127)` | `+127`（**非同态**，等价类被折碎） |

同一条已训练轨迹、同一颗层，仅换量化口径：

| 后端 | 真机 exact | 每回合拍数 | `frame_ok` | `IDLE_WFI` 零漂移 |
| :--- | :---: | ---: | :---: | :---: |
| 原生层（clamp ±127） | 0/6 | 56（永不 WFI） | 0/6 | 6/6 |
| `ModularField`（实数 Δh，量化交给 `torus_add`） | **6/6** | 10 | 6/6 | 6/6 |

修法：`penrose_v2/sequence_trainer.py` 新增 `ModularField` 适配器（`field_step` 以
`quantize_v=False` 透传），`tests/stage7._s7_machine` 与 `_s7_fork_probe` 统一挂载。
**核心源码零改动**（`wavepacket_layer.py` / `mpu_engine.py` 未动、未解封），门禁 `[AUDIT-GATE PASS]`。

### B.2 Stage-7 实测（本地 CPU，总墙钟 160.28 s，`stage_pass = false`）

| 压测 | 结果 | 判定 |
| :--- | :--- | :---: |
| T1 纯 stdin 时序（6 种读序 → 读序第 2 符号） | 自审 6/6；真机 **6/6**、10 拍、`max_ready_field_norm = 0.0` | ✅ |
| T2 组合泛化 训练集 24 条 | 真机 **24/24**、帧完整 24/24 | ✅ |
| T2 组合泛化 held-out 8 条（合法组合切分） | **2/8（25%）** | ❌ |
| T3 上下文分叉 | 自审 **1/3**；`max_ready_field_norm = 550`、前缀末态全 0 | ❌ |
| T4 零频次/零顺序（2424 条乱序 + 100× 复制） | `max_param_delta = 0.0`、输出一致、门禁 `rc=0` | ✅ |

结论口径（禁止外推）：**端到端闭环成立**（T1 + T4），**组合泛化与上下文分叉均未达成**，
属架构级缺口（记忆维塌成 0、`κ` 宽窄两难），不是调参问题。

### B.3 零回归实测（对 v2.2.2 `regression2/s*/report.json` 逐字段比对，忽略计时/元数据）

| 阶段 | `stage_pass` | CPU 耗时 | 非计时差异 |
| :---: | :---: | ---: | :--- |
| 1 | `true` | 2.25 s | **0** |
| 2 | `true` | 20.20 s | **0** |
| 4 | `true` | 12.89 s | **0** |
| 5 | `true` | 48.53 s | **0** |
| 6 | `true` | 37.49 s | **0** |

> `ModularField` 只被 `tests/stage7.py` 使用，其余阶段的字段值与 v2.2.2 基线**逐字段完全一致**。
> 远端 A100 本轮仍不可用（`coder` 会话掉线 + GPU 准入 webhook），以上全部为本地 CPU 数字。

