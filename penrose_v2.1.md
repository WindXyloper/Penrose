先回应你那句关于哈希冲突和空间的直觉——**你的直觉是对的！**
在真实世界里，新概念（比如“狐狸”）本来就会先落在已有概念轴的组合交集里（动物轴 + 哺乳轴 + 犬科微偏），绝大多数新概念根本不需要凭空新开全新的独立根轴，只在局部差异上存微专家的差异向量 $v$。所以“单团块稀疏双轴签名（$m=2$）”相当于把概念命名空间直接撑大到 $O(D^2 \cdot 256^2) > 10^{10}$，既天然**永不需冲突重排、零时序、永不动旧轴**，又让新概念优先复用现有微专家与共享轴、只在差异区存差异值，空间绝对绰绰有余。

---

下面是一份**可直接交给 Act Mode（`deepseek-v4p1-flash-1017`）逐字按步执行的 Penrose v2.1 完整工程实施蓝图**。

> **关键保护设计（为什么零风险且不触发核心封锁）**：
> 我刚刚核对了 `audit_integrity_gate.py` 与 `remote_bridge.py`：
> 1. `remote_bridge.py` 的 `DEFAULT_SYNC_PATTERNS` 已经包含 `"penrose_v2/*.py"` 和 `"*.py"`；
> 2. `.core_lock.json` 只封锁了已有的 6 个 Stage 1–2 文件（`__init__.py`, `torus_math.py`, `manifold_store.py`, `mpu_engine.py`, `manifold_merge.py`, `elastic_trainer.py`）；
> 3. **因此本轮实施采用「零破坏、纯增量」策略**：**绝不解锁、绝不修改任何已封印的 6 个旧核心文件！** 所有 v2.1 四支柱新引擎放在 `penrose_v2/` 下 **3 个全新独立模块**中，并在 `test_remote.py` 中新增 `--stage 4`（v2.1 四支柱全链路 A100 验证，保留 `--stage 1/2/3` 100% 兼容）。待 A100 跑出硬核实测并归档后，再由你拍板是否合入 `penrose_v2/__init__.py` 并统一封印。

---

# Penrose v2.1 四支柱引擎与 A100 验证蓝图（Act Mode 执行清单）

## 0. 全局红线与约束（Act Mode 必须严守）

1. **严禁解锁 `.core_lock.json`**，严禁改动 `penrose_v2/__init__.py`、`torus_math.py`、`manifold_store.py`、`mpu_engine.py`、`manifold_merge.py`、`elastic_trainer.py`、`audit_integrity_gate.py`、`remote_bridge.py`、`.clinerules`。
2. **零激活函数 / 零频次计数 / 零魔数权重**：所有新增模块严禁调用 `relu/gelu/sigmoid/tanh/softmax` 等激活函数，严禁使用 `activation_counts/hit_counts` 或样本重复次数加权；推理期微专家仅使用 `(u, v)`（`int8` 坐标与位移）。
3. **只复不造**：环面运算统一 `from .torus_math import torus_diff, torus_add, clamp_v_int8, torus_l2_sq, make_hadamard_pulses`，不得重写环面模 256 算术。
4. **全量远端 A100 执行**：严禁在本地 Windows 上跑 `python test_remote.py`；写完后统一 `python remote_bridge.py push` $\to$ `python remote_bridge.py exec "python test_remote.py --stage 4"` $\to$ `python remote_bridge.py pull workspace/experiment_log/v2_stage4/report.json`。
5. **如实报告、禁止 Act Mode 试错循环**：跑完后只拉回报告、核对原始输出并汇报；若任何指标不达标，**立即停止汇报原始数据，严禁自行改参数重跑**。

---

## 1. 新增文件清单（共 3 个新模块 + 1 处测试入口扩展）

| 文件路径 | 职责（对应支柱） | 是否触碰封印文件 |
| :--- | :--- | :---: |
| `F:\Penrose\penrose_v2\bitplane_forest.py` | **支柱 3**：残差自生长位平面树森林（无全局半径 $R$、无固定树数 $H$、3 视图偏移、半圆拓扑通配、叶子内 $L_\infty$ 相对核） | 否（新增） |
| `F:\Penrose\penrose_v2\affine_semilattice.py` | **支柱 4**：局部仿射子空间求交并半格（正交基账本 $Q$、交换/结合/幂等三公理合并、真冲突报警、浅-深分层求交、反例清零回撤） | 否（新增） |
| `F:\Penrose\penrose_v2\concept_growth.py` | **支柱 1 & 2**：原始字节流迭代软双模拟 + MDL 共享团块抽取 + 无状态双轴哈希原生概念轴 + 私有微偏生长 + 确定性主吸引子（方案 2A） | 否（新增） |
| `F:\Penrose\test_remote.py` | 新增 `--stage 4`（含 **Exp A / B / C / D / E** 五项定量实验）并写入 `workspace/experiment_log/v2_stage4/report.json` | 否（非封印文件） |

---

## 2. 模块逐项规格说明书（函数签名、数学公式与精确实现）

---

### 模块 1：`F:\Penrose\penrose_v2\bitplane_forest.py`（支柱 3：残差自生长位平面森林）

#### 2.1.1 核心几何工具函数
1. `torus_linf_active(h: torch.Tensor, u: torch.Tensor, active_dims: Sequence[int]) -> torch.Tensor`
   - 输入：`h: int8 [B, D]`，`u: int8 [K, D]`，`active_dims` 为当前树实际切分过的去重维度列表。
   - 若 `len(active_dims) == 0`（通配根叶子）：返回全 `0` 浮点张量 `[B, K]`。
   - 否则只取 `active_dims` 切片计算 `delta = torus_diff(h[:, None, dims], u[None, :, dims])`，返回 `delta.abs().max(dim=-1).values.to(torch.float32)`，shape `[B, K]`。
   - **关键性质**：所有未切分维度严格视为**半圆通配 `*`**，对新点亮的空闲概念轴 100% 免疫。

2. `leaf_relative_linf_weights(h: torch.Tensor, u_leaf: torch.Tensor, active_dims: Sequence[int], leaf_half_span: float, eps: float = 1e-6) -> torch.Tensor`
   - **无全局半径 $R$**：叶子支持尺度由该叶子的最细切分位平面直接决定：`scale = max(float(leaf_half_span), 1.0)`（位平面 $b$ 对应半宽 $2^b$，未切分叶子按 `128.0`）。
   - 计算 $d_\infty = \text{torus\_linf\_active}(h, u_{\text{leaf}}, \text{active\_dims})$。
   - 当 $K = 1$ 且 $d_\infty \le \text{scale}$：令 $r = d_\infty / (\text{scale} + \varepsilon)$，权重 $w = \operatorname{clamp}(1 - r, 0)^2$（无激活函数，纯多项式紧支撑核，支持中心点 $r=0 \implies w=1$）。
   - 当 $K \ge 2$：对每条查询同时取叶子内的**相对近邻尺度** $\rho = \max(\text{scale},\; \min_j d_{\infty, j} + 1.0)$（防止叶子边界点全部归零），同样 $w = \operatorname{clamp}(1 - d_\infty / (\rho + \varepsilon), 0)^2$。
   - **无 Softmax、无全局归一化分母**，确保单颗权重仅取决于相对几何位置（零规模效应）。

#### 2.1.2 核心类
1. `class BitPlaneLeaf`（数据容器）：
   - `u: torch.Tensor` (`int8 [K, D]`) — 仅存纯坐标
   - `v: torch.Tensor` (`float32 [K, D]`) — 训练期连续副本（推理走 `clamp_v_int8(v)`）
   - `active_dims: Tuple[int, ...]` — 从根到本叶实际切分过的维度集合
   - `min_bit: int` — 到达本叶的最细位平面（决定 `leaf_half_span = float(1 << min_bit)`）
   - `ledger_q: Optional[torch.Tensor]` — 仅训练/合并期可选挂载的微型正交基账本 `Q [r, K]`（推理导出时可一键 `strip_training_ledgers()` 清空，回归纯 `(u, v)`）

2. `class BitPlaneTree`：
   - 属性：`dim: int`, `shift: int`（环面相位偏移，取自 `(0, 64, 128)`）, `root: dict`, `max_leaf_experts: int = 32`, `split_dims: Tuple[int, ...]`, `depth: int`。
   - 节点表示（纯 Python dict / tuple）：
     - 内部节点：`{"type": "node", "bit": b, "dim": d, "left": node0, "right": node1}`
     - 叶子节点：`{"type": "leaf", "leaf": BitPlaneLeaf}`
   - 方法：
     - `build_supervised(u: torch.Tensor, target_y: torch.Tensor, max_depth: int = 6, min_gain_ratio: float = 0.05, max_leaf_experts: int = 32) -> "BitPlaneTree"`：
       - 对每个节点，先计算当前节点内目标 `target_y` 的常量均值残差平方和 $\text{SSE}_{\text{parent}} = \sum_i \|y_i - \bar{y}\|_2^2$；
       - 遍历该节点在位平面 `b`（优先从高到低 `7..0` 找有区分度的 `(b, d)`）上的全部有效分裂，选使 $\text{SSE}_{\text{left}} + \text{SSE}_{\text{right}}$ 最小的 `(b*, d*)`；
       - **严格零魔数早停（分裂收益判据）**：仅当相对方差缩减 $(\text{SSE}_{\text{parent}} - \text{SSE}_{\text{split}}) / (\text{SSE}_{\text{parent}} + 10^{-8}) \ge \text{min\_gain\_ratio}$ 且节点深度 $< \text{max\_depth}$ 时才切分；否则落叶，叶内唯一坐标经最小能量局部求解初始化 `v`！
       - **关键效果**：如果 `target_y` 仅依赖猫/狗对应的前 2 维，其他 254 维的切分收益 $\approx 0$，树会自动在 2 层处停住——**其余 254 维天然自动成为半圆通配 `*`！**
     - `query_leaf(h_single: torch.Tensor) -> BitPlaneLeaf`：按 `_shift_uint8(h, self.shift)` 单步位运算路由到唯一叶子，$O(\text{depth})$。
     - `forward(h: torch.Tensor, quantize_v: bool = True) -> Tuple[torch.Tensor, torch.Tensor]`：
       - 对批量 `h [B, D]` 返回 `(delta_h: float32 [B, D], has_hit: bool [B])`。
       - 按叶子分组批量计算 `leaf_relative_linf_weights` 并对 `v` 做严格线性叠加 $\sum_i w_i v_i$。
     - `deepen_leaf(leaf_path, u_sub, y_sub, ...) -> bool`：原地对指定高残差叶子再下切 1 层（局部增量 Deepen，不触碰其他叶子）。
     - `strip_training_ledgers() -> None`：遍历全部叶子置 `leaf.ledger_q = None`，推理期 100% 纯 `(u, v)`。

3. `class ResidualBitPlaneForest`：
   - 属性：`dim: int`, `shifts: Tuple[int, ...] = (0, 64, 128)`, `trees: List[BitPlaneTree]`, `max_trees: int = 64`。
   - **推理方法（纯线性加法）**：
     - `forward(h: torch.Tensor, quantize_v: bool = True) -> Tuple[torch.Tensor, torch.Tensor]`：
       - $\Delta h = \sum_{t \in \text{trees}} \Delta h_t$，`has_hit = any_t(has_hit_t)`；纯线性叠加，零激活函数。
   - **残差自生长方法（无固定树数 $H$，Deepen vs Spawn 自动裁决）**：
     - `fit_residual(u: torch.Tensor, y: torch.Tensor, tol: float = 1e-2, max_rounds: int = 16, max_tree_depth: int = 4, min_gain_ratio: float = 0.05) -> Dict[str, object]`：
       - 从空森林出发，残差 $r \leftarrow y$：
       - 每轮计算全局残差范数 $\|r\|_\infty$；若 $\le \text{tol}$ 立即停止（树数 $H$ 完全由任务内在因子数自发决定！）。
       - **Deepen vs Spawn 零超参竞争**：
         - 候选 A（**Spawn 新树**）：在 3 个相位偏移 `shifts` 中各试长一棵新浅树（上限深度 `max_tree_depth`，只拟合当前残差 $r$），选使新残差平方和 $\text{SSE}_{\text{spawn}}$ 最低的偏移视图；
         - 候选 B（**Deepen 已有树**，当森林非空时）：找出当前残差贡献最大的已有树叶子，试将其原地再加深 1 层，计算加深后的 $\text{SSE}_{\text{deepen}}$；
         - 比较两者对残差的净压缩收益（同时惩罚新增叶数，MDL 准则：仅当 Spawn 切分了**新维度集合**且显著优于 Deepen 时才 Spawn，否则 Deepen 已有树！）；
         - 采纳胜出者并更新残差 $r \leftarrow y - \text{self.forward}(u, \text{quantize\_v}=False)[0]$。
       - 返回完整生长审计字典：`num_trees`, `tree_split_dims`（每棵树切分的维度集合，直接可验是否自动解耦出独立因子！）, `tree_depths`, `final_mse`, `final_max_abs_err`, `rounds`。
   - **合并与去冗余方法**：
     - `merge_forests(forest_a, forest_b) -> ResidualBitPlaneForest`：异构森林直接并集；对 `split_dims` 相同的同构树，调用支柱 4 的局部仿射求交归并其叶子，防止树数膨胀。

---

### 模块 2：`F:\Penrose\penrose_v2\affine_semilattice.py`（支柱 4：局部仿射子空间求交并半格）

#### 2.2.1 核心数据结构
`class AffineLeafConstraint`：
- `u: torch.Tensor` (`int8 [K, D]`) — 本局部簇内的去重微专家坐标（**按字典序 `u.tobytes()` 规范排序**，确保交换律下张量行序逐 bit 恒定！）
- `q_basis: torch.Tensor` (`float32 [r, K]`, $r \le K$) — **行正交化的约束设计基**（$Q Q^\top = I_r$，彻底剥离出现次数！）
- `rhs: torch.Tensor` (`float32 [r, D]`) — 对应正交化后的约束右端 $R = Q V^*$
- `v_min_energy: torch.Tensor` (`float32 [K, D]`) — 唯一最小能量解 $V^* = Q^\top R$（因为 $Q Q^\top = I_r$，最小范数解就是 $Q^\top R$！数值极稳、连求逆都不需要！）

#### 2.2.2 精确代数算子（保证三条公理在浮点精度 $< 10^{-5}$ 下严格成立）
1. `canonicalize_constraint(u: torch.Tensor, W: torch.Tensor, Y: torch.Tensor, svd_tol: float = 1e-5) -> Tuple[AffineLeafConstraint, Dict[str, float]]`：
   - **步骤 1（坐标规范排序）**：把 `u` 的行按 `bytes` 字典序升序排列（并同步重排 `W` 的列），完全消除输入样本/微专家的排列顺序差异！
   - **步骤 2（行单位化 + SVD 正交去重，彻底消除数量/重复效应！）**：
     - 丢弃全零行；对 `W` 的每一行先做 L2 归一化（`scale = ||w_i||_2`，`W_hat[i] = W[i] / scale`，`Y_hat[i] = Y[i] / scale`）——注意：`w V = y` 与 `c w V = c y` 表示同一个超平面！
     - 对去重后的约束对 `(W_hat, Y_hat)` 按 `(W_hat, Y_hat)` 行去重（合并完全重复的超平面约束，**防止重复行改变奇异值谱或最小二乘权重，确保 100% 严格幂等律 $A \oplus A = A$！**）：
       - 具体去重规则：将每行 `w_i` 规范化符号（首个绝对值 $> 10^{-6}$ 的分量取正号，同步翻 `y_i` 符号），按量化键（如四舍五入到 $10^{-5}$）聚合同方向超平面：
         - 若同方向超平面对应的 `y_i` 一致（差 $\le 10^{-4}$），直接去重为 **1 条**（重复 1000 遍与 1 遍输入给 SVD 的矩阵 100% 逐字节相同！）；
         - 若同方向超平面对应的 `y_i` 矛盾（差 $> 10^{-4}$），**立刻标记 `conflict_detected = True`** 并记录矛盾幅度 `conflict_residual`！
     - 对去重后的 `W_uniq [m, K]` 做 SVD：$W_{\text{uniq}} = U \Sigma Q$，取奇异值 $\sigma_j > \text{svd\_tol} \cdot \sigma_{\max}$ 的前 $r$ 行得到正交基 $Q \in \mathbb{R}^{r \times K}$；
     - 为消除 SVD 右奇异向量的正负号任意性（保证 `A⊕B` 与 `B⊕A` 逐元素一致），计算最小能量解 $V^* = W_{\text{uniq}}^+ Y_{\text{uniq}} = Q^\top \Sigma_r^{-1} U_r^\top Y_{\text{uniq}}$，并回算残差 $\text{res} = \|W_{\text{uniq}} V^* - Y_{\text{uniq}}\|_\infty$；
     - 规范化存储正交基：对 $Q$ 做行最简/QR 规范化（按 `u` 的字典序对 $Q^\top$ 做 Householder QR 并在主元取正号），令 `rhs = Q_canon @ V*`。
     - **证明**：此时 `(u, Q_canon, rhs, V*)` 仅取决于**仿射子空间集合 $\mathcal{A}$ 本身**，与样本输入顺序、重复次数、合并括号结合顺序 **100% 无关**！

2. `intersect_affine_constraints(c_a: AffineLeafConstraint, c_b: AffineLeafConstraint, svd_tol: float = 1e-5, conflict_tol: float = 1e-3) -> Tuple[AffineLeafConstraint, Dict[str, object]]`：
   - **并半格核心合并算子 $A \oplus B = \mathcal{A} \cap \mathcal{B}$**：
   - 取两者的坐标并集 $U_{\cup} = \text{sorted\_unique}(u_a \cup u_b)$（长度 $K_\cup$）；
   - 将 `c_a.q_basis` 零填充嵌入到 $U_\cup$ 对应列位置得 $\tilde{Q}_A \in \mathbb{R}^{r_a \times K_\cup}$，同理得 $\tilde{Q}_B \in \mathbb{R}^{r_b \times K_\cup}$；
   - 拼接 $W_{\text{stack}} = \begin{bmatrix}\tilde{Q}_A \\ \tilde{Q}_B\end{bmatrix}$、$Y_{\text{stack}} = \begin{bmatrix}R_A \\ R_B\end{bmatrix}$；
   - 调用 `canonicalize_constraint(U_cup, W_stack, Y_stack, svd_tol=svd_tol)` 得到 `(merged, diag)`；
   - **真矛盾检测（零超参报警）**：计算 `conflict_a = ||Q_A_tilde @ V* - R_A||_inf` 和 `conflict_b = ||Q_B_tilde @ V* - R_B||_inf`；若 `max(conflict_a, conflict_b) > conflict_tol`，返回 `diag["empty_intersection"] = True`（通知上层触发 Deepen / Spawn / 弹性插拍，**绝不静默覆盖**！）。

3. `hierarchical_forest_solve(forest: ResidualBitPlaneForest, u_obs: torch.Tensor, y_obs: torch.Tensor, conflict_tol: float = 1e-3) -> Dict[str, object]`：
   - **缺口 4A 预置（浅-深分层局部仿射求交，锁死 $O(k^3)$）**：
   - 将森林的树按 `depth`（升序：浅树 $\to$ 深树）分组；
   - 维护剩余残差 $r \leftarrow y_{\text{obs}}$；
   - 逐层对同一深度内的每片叶子独立提取命中该叶子的观测子集与核权重行 $W_{\text{leaf}}$，调用 `canonicalize_constraint` / `intersect_affine_constraints` 求得该叶最小能量 $v^*$，写入 `leaf.v` 与 `leaf.ledger_q`，再从残差 $r$ 中减去本层树的贡献，把纯局部残差下放给更深一层的树叶子。
   - **性质**：浅树自动吸收共性偏置，深树叶子彼此独立求解、维度始终 $\le k$（$O(k^3)$），永不发生全局万维矩阵膨胀。

---

### 模块 3：`F:\Penrose\penrose_v2\concept_growth.py`（支柱 1 & 2：软双模拟 + 无状态双轴原生概念轴生长）

#### 2.3.1 核心函数（全流程严格基于去重 0-1 集合，零频次、零顺序依赖）
1. `build_byte_transition_graph(sequences: Sequence[bytes]) -> Dict[str, object]`：
   - 将输入原始字节序列集合**先去重并按字典序规范排序**（`sorted(set(sequences))`）——这一行从根上锁死零数量效应与零时序效应！
   - 构建前缀 trie 状态转移图，并执行**自底向上精确 Moore 折叠**（签名 = 去重排序后的 `(byte, next_class_id)` 集合）：
     - 尾缀 100% 相同的节点瞬间折叠成共享类（例如 `猫会叫。` 与 `狗会叫。` 里的 `会叫。` 立刻汇成同一个节点 `q_会`）。
   - **缺口 2A 确定性多峰裁决**：统计每个精确前缀对应的去重合法后继集合；若同一精确前缀存在多个不同后继，记录 `ambiguous_prefixes` 列表；在生成目标训练对时，按**规范主吸引子（去重字典序首元素，绝不做 L2 中点平均）**落入清晰靶心，并保留全部合法出边集合供审计与会话盐分流。

2. `iterative_soft_bisimulation(graph: Dict[str, object], num_rounds: int = 2, horizon: int = 2) -> Dict[str, object]`：
   - 对折叠后的每个状态节点 $s$，提取去重双向局部签名集合 $F(s)$（前驱字节 + 深度 $\le \text{horizon}$ 的后继 `(byte, target_class_or_shared_group)` 去重集合，纯 0-1 布尔关系，绝不计数）。
   - 执行 `num_rounds` 轮迭代传播（把第 $t$ 轮发现的共享行为团块 ID 加入第 $t+1$ 轮的邻域特征集合，使 `数字 -> 赋值 -> 类型` 这种多跳共性在零 Tokenizer 下逐层涌现）。
   - 返回去重 0-1 关系表：`states: List[str]`（每个状态用其去重规范字节签名标识）、`features: List[str]`、`relation: Dict[state_canon, Set[feat_canon]]`。

3. `extract_mdl_concept_cliques(relation: Dict[str, Set[str]]) -> List[Dict[str, object]]`：
   - **纯 MDL 信息论判据（零人工阈值）**：
   - 收集所有候选行为特征团块（每个特征 $f$ 对应的支持状态集 $S(f) = \{s : f \in R(s)\}$；对相同支持集的特征合并为一个封闭双团 $(S, K)$，再检查两两状态集合交集生成的封闭概念格 Formal Concept Lattice 节点 $(S, K)$，保留所有满足 $|S| \ge 2, |K| \ge 1$ 且压缩收益 $|S|\cdot|K| - |S| - |K| > 0$，或 $|S|\ge 2, |K|\ge 2$ 的共享概念团块）。
   - 对每个团块分配**唯一规范签名** `canon_sig = "|".join(sorted(K))`（仅依赖团块自身的行为集合，与输入顺序、样本数量、其他无关概念完全无关！）。

4. `canonical_dual_axis_hash(canon_sig: str, dim: int, sem_amp: int = 48) -> Tuple[Tuple[int, int], Tuple[int, int]]`：
   - **缺口 1A 静态无位移双轴签名（永不冲突重排、永不移动旧轴）**：
   - 使用确定性 `hashlib.blake2b(canon_sig.encode("utf-8"), digest_size=16).digest()`（严禁使用 Python 内置加盐 `hash()`！）：
     - 从前 8 字节提取两根互异轴 `d1 = u1 % dim`，`d2 = (d1 + 1 + (u2 % (dim - 1))) % dim`；
     - 从后 8 字节提取两个非零对称符号/刻度 `a1, a2 ∈ {-sem_amp, +sem_amp}`（或有限离散刻度集合）。
   - 返回 `((d1, a1), (d2, a2))`。

5. `synthesize_intrinsic_coordinates(relation: Dict[str, Set[str]], dim: int, sem_amp: int = 48, diff_step: int = 4, max_active_ratio: float = 0.24) -> Dict[str, object]`：
   - 为每个状态 $s$ 在 $\mathbb{T}^D$ 中生成 `int8 [D]` 内禀坐标 $h(s)$：
     - **引力（共享团块 $\to$ 公共原生双轴）**：若 $s \in S_K$，则在 $K$ 的双轴 `(d1, a1), (d2, a2)` 上激活对应特征值（遵守 $\|h\|_0 < \lfloor D \cdot \text{max\_active\_ratio} \rfloor < D/4$ 的零碰撞定理上界；若多团块偶发撞上同一轴，采用规范顺序确定性叠加且夹紧不越半圆）；
     - **斥力（私有差集 $\to$ 局部微偏 $\pm \delta$，精准长出 `b` 和 `c`！）**：对每对共享相同团块集合但私有特征集合 $R_{\text{priv}}(s) \neq \emptyset$ 不同的状态，用其私有特征规范签名 `canon_priv = "|".join(sorted(R_priv(s)))` 经 `blake2b` 哈希选一根未占用的空闲差异轴 $d_{\text{diff}}$，施加极小步长偏移 $\pm \text{diff\_step}$（例如 $\pm 4$），确保：
       - 猫与狗在所有共享概念轴（动物/哺乳）上**坐标完全重合**；
       - 在差异轴上仅错开极小距离（$b$ 和 $c$ 成为最近邻）；
       - 所有内禀坐标满足 $\|h\|_0 < D/4$，与任意全维 Hadamard 脉冲 $e(c)$ 满足**零碰撞定理**：$\forall s_1, s_2, c_1 \neq c_2,\; h(s_1) + e(c_1) \neq h(s_2) + e(c_2)$！
   - 返回：`coords: Dict[str, torch.Tensor]`、`cliques`、`max_l0_sparsity`、`zero_collision_verified: bool`。

---

## 3. `F:\Penrose\test_remote.py` 新增 `--stage 4`（五项 A100 定量验证大考）

在 `test_remote.py` 中将 `--stage` 参数的 `choices` 从 `[1, 2, 3]` 扩展为 `[1, 2, 3, 4]`，新增 `_exp_4(device)`，依次运行以下 **5 个无水分硬核测试**并全部写入 `workspace/experiment_log/v2_stage4/report.json`：

### Exp A｜残差自生长位平面森林 vs 固定半径球（验证支柱 3）
- **子实验 A1（8 因子组合泛化擂台）**：
  - 构造 $D=64$ 的状态空间，仅其中 4 组独立维度（每组 2 维，共 8 维）分别编码 4 个独立二元/四元因子，目标位移 $y = \sum_{f=1}^4 v_f(x_f)$，其余 56 维填随机干扰（模拟无关上下文维度）；
  - 仅用 **40% 的因子组合** 训练 `ResidualBitPlaneForest` 与固定半径球基线（`ManifoldLayer` + `isotropic_kernel_weights`），在 **60% 从未见过的组合（held-out）** 上测相对场误差 `rel_err`；
  - **通过硬标尺**：森林 held-out `rel_err < 0.05`（显著碾压球基线），且森林自动长出的树仅切分了有效 8 维、对 56 维无关噪声通配免疫！
- **子实验 A2（多重继承交叉分类）**：
  - 构造 `{猫, 狗, 蝙蝠, 鸟}`（蝙蝠同时激活哺乳轴和飞行轴），验证森林自动长出“哺乳树 + 飞行树”，蝙蝠同时无串扰继承两棵树的矢量场叠加。

### Exp B｜局部仿射子空间求交并半格三大代数铁律（验证支柱 4）
- 在 `a, b, c, d`（$k=3$ 重叠窗口：`w1=(1,1,1,0)`, `w2=(0,1,1,1)`）与随机多簇上实测 5 项硬指标：
  1. **交换律（零时序）**：`max|V(A⊕B) - V(B⊕A)| < 1e-5`；
  2. **结合律（增量=并行）**：`max|V((A⊕B)⊕C) - V(A⊕(B⊕C))| < 1e-5`；
  3. **幂等律（零数量效应）**：将 `A` 重复喂 **1000 遍** 再与 `B` 合并，vs `A` 喂 **1 遍** 与 `B` 合并，`max|V(A^1000 ⊕ B) - V(A ⊕ B)| < 1e-5`；
  4. **`abc/bcd` 共性聚交集 + 个性弹差集**：
     - 共性场景（$y_1 = y_2 = y$）：实测 `v_b == v_c == 0.4 y`、`v_a == v_d == 0.2 y`（精确误差 $< 10^{-5}$）；
     - 冲突个性场景（$y_1 = +y, y_2 = -y$）：实测 `v_b == v_c == 0`、`v_a == +y, v_d == -y`（零覆盖误差 $< 10^{-5}$）；
  5. **单条新知零样本迁移 + 反例自动回撤 + 真矛盾报警**：
     - 仅加猫约束“猫是哺乳动物” $\implies$ 狗自动零样本涌现 $\frac{2}{3} y_{\text{哺乳}}$；
     - 再加猫“会爬树” + 反例狗“不会爬树” $\implies$ 共享区 `{b, c}` 自动清零（$< 10^{-5}$），猫保留 `+爬树`、狗保留 `-爬树`；
     - 同坐标强给相反目标 $\implies$ `empty_intersection == True` 准确触发零超参报警。

### Exp C｜全维 Hadamard 脉冲 + 稀疏原生概念轴零碰撞 & 增量新轴零遗忘（验证 3 行定理）
- 在 $D=64$ 和 $D=256$ 上生成 256 组满足 $\|h\|_0 < D/4$ 的内禀态 + 全部 16 条全维 Hadamard 脉冲 $e(c)$：
  1. 穷举检验所有 $(h_1, c_1) \neq (h_2, c_2)$，实测栅极坐标 `torus_add(h, e(c))` 碰撞数严格 `== 0`；
  2. 先在旧概念轴上训练 `ResidualBitPlaneForest`，再随机点亮 10 根新空闲轴（模拟第 100 天新学“猫头鹰/夜行轴”），实测所有旧概念在旧森林上的输出最大漂移严格 `== 0.0`（零遗忘铁证！）。

### Exp D｜纯原始字节流冷启动端到端大考（支柱 1+2+3+4 全链路合龙！）
- **零 Tokenizer、零属性标注**，只输入原始 UTF-8 字节流短句语料（涵盖猫/狗/蝙蝠/鸟/鱼的共性与差异句子，例如 `"cat can call." / "cat has fur." / "cat eats fish." / "dog can call." / "dog has fur." / "dog eats bone." / "bat has fur." / "bat can fly." / "bird can fly." / "bird lays eggs."` 等，外加 1 组严格同前文多峰 `"weather is good." / "weather is cold."` 验方案 2A）：
  1. **坐标自动涌现**：检验 `cat` 与 `dog` 在共享动物/哺乳轴上完全重合、仅在私有差异轴错开微小步长；`bat` 同时激活哺乳轴与飞行轴；
  2. **严格无时序 + 无数量效应（端到端！）**：将整份语料**随机打乱顺序 + 把 `"cat ..."` 全部句子重复喂 100 遍**，重新从零跑全链路，核验长出的内禀坐标 $u$ 误差 `== 0`、森林预测位移 $v$ 误差 `< 1e-5`；
  3. **零样本类比迁移 + 反例自动回撤**：只在 `cat` 上新增 1 条知识 `"cat is mammal"`（通过仿射求交写进森林），验证未见查询 `dog` 与 `bat` 自动零样本涌现正向哺乳动物位移；再加入反例 `"cat climbs tree"` / `"dog avoids tree"`，验证共享轴自动清零、猫狗各自精确分流；
  4. **真不可约多峰不塌缩（方案 2A）**：验证 `"weather is "` 不输出 `0.5*(good + cold)` 中点废墟，准确命中清晰单吸引子且记录 `ambiguous_prefixes`。

### Exp E｜微型真实风格 `math` + `code` 原始字节流涌现预览（衔接 Stage 3）
- 构造 40 条无标注微型代码与算术字节流（如 `"x = 1 + 2;"`, `"y = 3 + 4;"`, `"z = 5 * 6;"`, `"if (x > 1) return x;"`, `"if (y > 2) return y;"` 等）：
  - 跑 2 轮 `iterative_soft_bisimulation` + `synthesize_intrinsic_coordinates`；
  - 如实输出涌现出的前 10 个最大 MDL 概念团块（核验是否自动浮现“数字类 / 变量类 / 运算符类 / 控制流类”），并统计坐标稀疏度与 `ResidualBitPlaneForest` 的 held-out 组合误差与单次查询毫秒数。

---

## 4. Act Mode 逐步执行顺序（严格按序，不可跳步）

1. **创建 3 个新模块**（不触碰任何封印文件）：
   - 写 `F:\Penrose\penrose_v2\bitplane_forest.py`
   - 写 `F:\Penrose\penrose_v2\affine_semilattice.py`
   - 写 `F:\Penrose\penrose_v2\concept_growth.py`
2. **扩展 `F:\Penrose\test_remote.py`**：
   - 增加 `_exp_4(device)`（含 Exp A–E）和 `--stage 4` 入口，保证 `--stage 1/2/3` 行为零变动。
3. **运行完整性审计门禁**（本地纯 Python，不导入 torch）：
   - `python audit_integrity_gate.py`（确认核心只读封印 + AST 零激活/零计数扫描 100% PASS）。
4. **同步并上远端 A100 执行**：
   - `python remote_bridge.py push`
   - `python remote_bridge.py exec "python test_remote.py --stage 4"`
   - `python remote_bridge.py pull workspace/experiment_log/v2_stage4/report.json`
5. **读取 `workspace/experiment_log/v2_stage4/report.json` 并如实汇报**：
   - 若全部 5 项实验通过，顺带在 `workspace/experiment_log/v2_stage4/` 整理 `report.md` 归档（保持与 `report.json` 账实一致），随后汇报完整定量表格并等待你的审阅；
   - 若任意子项未通过，**立刻停止、原样展示失败指标与根因数据、绝不在 Act Mode 擅自调参重跑**，等待切回 Plan Mode 诊断！

---

这份实施蓝图已经精确到每一个文件路径、类名、函数签名、数学公式、通过标尺以及门禁安全边界（零触碰核心封印）。
如果你审阅确认没有问题，现在就可以**切到 Act 模式（toggle to Act mode）**，让 Act Mode 严格照这份蓝图动手落地并在 A100 上跑出第一批硬核实测数据！