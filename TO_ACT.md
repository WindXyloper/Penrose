# TO_ACT — Penrose v2.3-alpha 第一性原理验证实验执行规格书

> **文档角色**：本文件由架构/思路设计端（Plan Brain）输出，供执行端（Act Agent）严格按规格实现、运行、归档并回写 `HANDOFF.md`。
> **适用红线**：严格遵守 `.clinerules` 全部条款、`audit_integrity_gate.py` 全包 AST 零激活/零计数门禁，以及 `.core_lock.json` 13 个封印文件的只读锁。
> **核心铁律**：**本轮严禁修改 `.core_lock.json` 中的任何封印文件**（无需 `--unlock`）；所有数字必须来自真实运行日志，若某项未达预期，**严禁篡改断言或调魔数凑绿**，如实落盘并给出物理归因。

---

## 一、本轮任务目标（为什么做这三组实验）

Penrose v2.2.4 虽已消除 Stage-7 真机死锁（T1 6/6、T3 行为 3/3、B4 32/32），但 Stage-7 (`sequence_trainer.py`) 在架构上退化成了冻死 $\kappa$ 的 BPTT 小 RNN，导致：
- T2 零 Trie 组合泛化 `0/8`（全部输出空 `[]`、撞 56 拍死锁）；
- 无法满足知识框架的**交换律 / 结合律 / 幂等律**与**对称可逆擦除**。

本轮进入 **Penrose v2.3-alpha 原理验证**：**不靠 BPTT、不靠静态前缀 Trie、不引入外部黑盒写头/额外杂乱存储**，通过 3 组最小可证伪实验（`V1` / `V2` / `V3`）在真 `PenroseV2Machine` 与原生 `TorusWavepacketLayer` 上验证 v2.3 的三根支柱：

1. **V1（在线 $S_3$ 残差波包自动写 + 继承 $S_1$ 尺度 $\kappa$）**：验证「符号盲 `MPU` 单次写入 1 颗继承 $S_1$ 尺度 $\kappa$ 的残差波包进 $S_3$ → 推入不同组合隐状态 $h$ → 自动唤醒 $S_1$ 全网常识」，同时攻破 **“他很饥饿 × 多场景联动”** 与 **T2 零样本 OOV `a == b` 诱导头**。
2. **V2（带纯几何刚度的弹性微链归因）**：验证无 BPTT 条件下，输出字符残差如何通过**纯几何刚度 $K(h)$（零频次计数）**的弹性松弛，自动分配给上游纯隐微专家、绕开高刚度旧知识枢纽实现**零灾难性遗忘**。
3. **V3（两层半格 + 测度空间稀疏凸求解）**：验证 $\{a,b,d,e,f\}$ 与 $\{b,c,e,f,g\}$ 场景下的**外部 IO 等价三律（交换/结合/幂等）**，以及**对称擦除 $B$ 或 $A$ 时独占纯隐原子自动凋亡、共享隐原子零损伤保留**。

---

## 二、新建文件清单与严格边界

| 操作 | 文件路径 | 职责与门禁说明 |
| :---: | :--- | :--- |
| **新建** | `penrose_v2/v23_field_ops.py` | v2.3-alpha 三大核心原语模块（不修改任何既有文件；**自动纳入 `audit_integrity_gate.py` 的 AST 零激活/零计数全包扫描**） |
| **新建** | `probe_v23_alpha.py` | 独立实验驱动脚本（实现并运行 `V1` / `V2` / `V3`，输出结构化 `report.json` 与可读 `report.md`） |
| **归档** | `workspace/experiment_log/v23_alpha/` | 归档 `report.json`、`report.md`、完整运行日志、以及 `probe_v23_alpha.py` 与 `v23_field_ops.py` 快照 |
| **更新** | `HANDOFF.md` | 按规则 14 覆写 8 段交接报告，汇总本轮真实数字与证据路径 |

**明确禁止修改的文件**：
- `.core_lock.json` 中的全部 13 个封印文件（包括 `penrose_v2/__init__.py`、`mpu_engine.py`、`wavepacket_layer.py`、`wavepacket_algebra.py`、`torus_math.py` 等）；
- `penrose_v2/sequence_trainer.py`、`tests/stage1..7.py`、`test_remote.py`（保持 Stage 1–7 零变动、零回归）。

**AST 门禁编码规范（`penrose_v2/v23_field_ops.py` 必守）**：
- 严禁调用任何激活函数（`relu / gelu / sigmoid / tanh / softmax / softplus / silu` 等）；所有非负截断一律用 `torch.clamp(..., min=0.0)`，平方一律用 `x * x`；
- 严禁出现任何计数类属性名（`activation_counts / hit_counts / pkg_coactivation_counts / pkg_token_hit_counts` 等）；
- 严禁引入频次权重或样本输入顺序依赖。

---

## 三、模块一规格：`penrose_v2/v23_field_ops.py`

复用现有已核验 API（零重复造轮子）：
- `from .torus_math import make_hadamard_pulses, torus_add, torus_diff`
- `from .wavepacket_layer import PI_OVER_MOD, TWO_PI_OVER_MOD, TorusWavepacketLayer, canonicalize_unique_samples`
- `from .wavepacket_algebra import packet_key`
- `from .sequence_trainer import ModularField`

本模块包含 **3 个核心类** 与 **3 个工具函数**：

---

### 3.1 工具函数

#### 1. `append_wavepacket_preserving_weights(layer, center, omega, kappa_axis, oblique_a, kappa_obl, cos_weight, sin_weight=None, geometric_gate=False) -> int`
- **背景（必避坑）**：`TorusWavepacketLayer.append_packet(...)` 源码（`wavepacket_layer.py:221`）每次调用都会把 `layer.weights` 整个重置为全零张量！
- **功能**：
  1. 追加前先克隆保存旧权重 `old_w = layer.weights.detach().clone()`（形状 `[2*M_old, D]`），拆出 `old_cos = old_w[:M_old]` 与 `old_sin = old_w[M_old:]`；
  2. 调用 `layer.append_packet(center, omega, kappa_axis, oblique_a, kappa_obl, geometric_gate=geometric_gate)`（此时 `M_new = M_old + 1`）；
  3. 还原旧权重：`layer.weights[:M_old] = old_cos`，`layer.weights[M_new : M_new + M_old] = old_sin`；
  4. 写入新波包权重：`layer.weights[M_old] = cos_weight.to(float64)`，若提供 `sin_weight` 则 `layer.weights[2 * M_new - 1] = sin_weight.to(float64)`；
  5. 返回新波包索引 `M_old`。

#### 2. `smooth_torus_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor`
- **功能**：256 周期光滑有符号环面差（坐标单位，用于弹性链可微松弛，零激活函数）：
  $$\mathrm{smooth\_torus\_diff}(a, b) = \frac{256}{\pi} \sin\!\left(\frac{\pi}{256}(a - b)\right)$$
  （注意：当 $|a-b|$ 较小时一阶精确等于 $a-b$，且对 $a \to a + 256z$ 严格周期；仅用于内部梯度松弛，真实 `int8` 推理与残差计算一律走 `torus_diff`）。

#### 3. `solve_group_lasso_fista(phi: torch.Tensor, target: torch.Tensor, num_packets: int, l1_group: float = 1e-2, ridge: float = 1e-6, max_iter: int = 800, tol: float = 1e-7) -> Tuple[torch.Tensor, Dict[str, float]]`
- **功能**：在固定特征矩阵 $\Phi \in \mathbb{R}^{N \times 2M}$ 与目标 $V \in \mathbb{R}^{N \times D}$ 上，用确定性 **FISTA（加速近端梯度）** 求解严格凸的 **Group-L1 + Ridge（测度空间凸化主问题）**：
  $$\min_{W \in \mathbb{R}^{2M \times D}} \;\; \frac{1}{2N}\|\Phi W - V\|_F^2 + \frac{\text{ridge}}{2}\|W\|_F^2 + \lambda_{\text{group}} \sum_{m=0}^{M-1} \big\|W_{\text{pkt } m}\big\|_F$$
  其中 $W_{\text{pkt } m} = \begin{bmatrix} W_m \\ W_{M+m} \end{bmatrix} \in \mathbb{R}^{2 \times D}$ 是第 $m$ 颗波包的 cos+sin 联合载荷块。
- **实现要点**：
  - 光滑项 Lipschitz 常数 $L = \frac{1}{N}\lambda_{\max}(\Phi^\top \Phi) + \text{ridge}$（通过 `torch.linalg.eigvalsh` 确定性精确计算，步长 $\eta_{\text{step}} = 1 / \max(L, 10^{-9})$）；
  - Group Soft-Thresholding 近端算子（纯 `clamp`，零激活函数）：
    $$\text{norm}_m = \sqrt{\|W_m\|_2^2 + \|W_{M+m}\|_2^2 + 10^{-24}},\qquad \text{scale}_m = \mathrm{clamp}\!\left(1 - \frac{\eta_{\text{step}}\,\lambda_{\text{group}}}{\text{norm}_m},\; \min=0.0\right)$$
    并将 $W_m, W_{M+m}$ 同乘 $\text{scale}_m$；
  - 确定性零初始化 $W^{(0)} = 0$（保证与输入样本顺序无关，收敛到严格唯一全局最优解）；
  - 若 `max_abs_delta < tol` 提前收敛退出；返回 `(W_opt, {"iters": ..., "rel_err": ..., "objective": ..., "zero_packets": ...})`。

---

### 3.2 类 1：`SessionWavepacketWriter`（符号盲 `MPU` 在线 $S_3$ 残差波包写入器）

模拟 v2.3 中由 `MPU` 硬件盲执行的 $S_3$ 自动写定律：**零任务知识、零额外杂乱数据结构**，会话层直接是原生 `TorusWavepacketLayer`。

#### 对象 / 属性
- `dim: int`
- `num_oblique: int`（默认 `0`）
- `eta: float`（默认 `0.05`）
- `default_point_kappa: float`（默认 `12.0`：冷启动 $S_1 = 0$ 或关闭继承对照时的各向同性点尺度）
- `inherit_kappa: bool`（默认 `True`；置 `False` 即为 Level-0 0 维点写对照基线）
- `residual_tol: float`（默认 `0.5`，与 `int8` 取整死区严格对齐）
- `device: torch.device`
- `ctx_layer: TorusWavepacketLayer`（唯一存储载体：$S_3$ 会话波包层）
- `h_anchor: Optional[torch.Tensor]`（唯一硬件链接寄存器 `int8 [D]`）
- `write_log: List[Dict[str, object]]`（纯诊断审计记录，绝不参与任何前向或路由）

#### 方法规格
1. `reset() -> None`
   - 清空 `ctx_layer`（重建同参数空 `TorusWavepacketLayer`），置 `h_anchor = None`，清空 `write_log`。
2. `latch_anchor(h: torch.Tensor) -> None`
   - 锁存 `self.h_anchor = h.detach().to(torch.int8).to(self.device).reshape(self.dim).clone()`。
3. `infer_active_kappa(base_layer: Optional[TorusWavepacketLayer], u_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]`
   - **符号盲尺度继承律**：
     - 若 `not self.inherit_kappa` 或 `base_layer is None` 或 `len(base_layer) == 0`：返回各向同性点尺度 `(full((D,), default_point_kappa), zeros((num_oblique, D)), zeros((num_oblique,)))`。
     - 否则计算 `phi = base_layer.features(u_anchor)`（`[1, 2M]`），提取每颗波包的纯包络幅值：
       $$e_m = \sqrt{\phi_{0, m}^2 + \phi_{0, M+m}^2}$$
     - 过滤出**局部化且当前激活**的波包集合：`sel = (e_m > 0.0) & (base_layer.packet_kappa_total() > 0.0)`（排除全维 $\kappa \equiv 0$ 的全局存在波包，防止稀释尺度）。
     - 若 `not sel.any()`：退回默认各向同性点尺度。
     - 若 `sel.any()`：取 `e_m` 最大者 $m^*$（平局取最小下标，严格确定性），直接继承其 `(base_layer.kappa_axis[m*], oblique_a, kappa_obl)`（斜向槽数对齐 `self.num_oblique`）。
4. `commit_residual(base_layer: Optional[TorusWavepacketLayer], h_now: torch.Tensor, h_anchor: Optional[torch.Tensor] = None, override_kappa_axis: Optional[torch.Tensor] = None) -> Dict[str, object]`
   - **纯几何残差写定律**：
     1. `u = (h_anchor if h_anchor is not None else self.h_anchor)`；若为 `None` 返回 `{"written": False, "reason": "no_anchor"}`。
     2. 计算当前持久化总场在 `u` 处的预测位移：
        $$\Phi_{\text{total}}(u) = \Phi_{\text{base}}(u) + \Phi_{\text{ctx}}(u)$$
     3. 计算精确环面残差：
        $$\delta v = \mathrm{torus\_diff}(h_{\text{now}}, u).\text{to(float64)} - \Phi_{\text{total}}(u)$$
     4. **天然幂等门槛**：若 `float(delta_v.abs().max().item()) < self.residual_tol`，**不写入**，记录并返回 `{"written": False, "reason": "zero_residual", "max_residual": ...}`。
     5. 确定尺度：若外部显式传入 `override_kappa_axis`（仅供测试诊断，默认 `None`）则用之，否则调用 `self.infer_active_kappa(base_layer, u)`。
     6. **同几何签名就地残差叠加（零冗余膨胀）**：若 `ctx_layer` 中已存在 $\omega \equiv 0$ 且 `(centers[idx], kappa_axis[idx])` 与当前 `(u, kappa_axis)` 逐元素相等（误差 $< 10^{-9}$）的波包，则直接 `ctx_layer.weights[idx] += delta_v`（实现“饥饿 → 吃饱”的零膨胀残差覆写！）；否则调用 `append_wavepacket_preserving_weights(...)` 追加 1 颗纯包络（$\omega \equiv 0$）波包。
     7. 返回 `{"written": True, "mode": "merged_in_place" | "appended", "num_ctx_packets": len(self.ctx_layer), "max_residual": ..., "active_kappa_dims": int((kappa_axis > 0).sum().item())}`。
5. `as_field() -> ModularField`
   - 返回 `ModularField(self.ctx_layer)`，可直接 `machine.attach_ctx_field(writer.as_field())` 挂载到原生 `PenroseV2Machine`！

---

### 3.3 类 2：`GeometricStiffnessElasticChain`（带纯几何刚度的弹性微链归因器）

实现无 BPTT、零频次计数的纯隐状态残差分配器。

#### 对象 / 属性
- `dim: int`
- `stiffness_radius: float`（默认 `48.0`，用于测量局部唯一约束的几何支撑范围）
- `k_floor: float`（默认 `1.0`，空旷区域基础柔度对应刚度）
- `stiffness_gain: float`（默认 `200.0`，多条互异约束交汇处的几何刚度增益）
- `use_stiffness: bool`（默认 `True`；置 `False` 即为无刚度对照基线 $K \equiv 1$）
- `device: torch.device`

#### 方法规格
1. `build_unique_anchors(ref_u: torch.Tensor, ref_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]`
   - **零频次红线保障**：先无条件经 `canonicalize_unique_samples(ref_u, ref_v)` 去重排序，返回 `(u_uniq, v_uniq)`。重复样本 100× 或任意打乱顺序，输出逐 bit 相同。
2. `stiffness_at(points: torch.Tensor, u_uniq: torch.Tensor, v_uniq: torch.Tensor) -> torch.Tensor`
   - **纯几何刚度函数**（对 `points: float64 [..., D]` 可微，零激活函数、零频次计数）：
     - 若 `not self.use_stiffness` 或 `len(u_uniq) == 0`：返回全 `k_floor` 张量。
     - 计算 `points` 到每条去重锚点 `u_uniq` 的光滑环面距离 $r_i = \|\mathrm{smooth\_torus\_diff}(p, u_i)\|_2$，局域紧支撑核权重：
       $$w_i(p) = \mathrm{clamp}\!\left(1 - \frac{r_i}{R_{\text{stiff}}},\; \min=0.0\right)^2$$
     - 局域约束有效几何密度（严格基于**互异去重**锚点，不含任何重复频次）：
       $$s(p) = \sum_{i} w_i(p)^2$$
       注：为区分“孤立单条软约束”与“多条互异约束锁死的高刚度枢纽”，定义：
       $$K(p) = K_{\text{floor}} + \text{stiffness\_gain} \cdot s(p)$$
       （核实：当旧知识 P1 在枢纽 $z_2$ 周围有 $m \ge 3$ 条互异约束汇聚锁定时，$s(z_2)$ 显著高于上游自由区 $z_1$；且把 P1 复制 100 遍经 `canonicalize_unique_samples` 后 `u_uniq` 逐 bit 不变 ⇒ $K(p)$ 逐 bit 不变！）。
3. `relax_chain(field: TorusWavepacketLayer, init_chain: torch.Tensor, target_end: torch.Tensor, u_uniq: torch.Tensor, v_uniq: torch.Tensor, steps: int = 250, lr: float = 0.8, detour_probe_amp: float = 28.0) -> Dict[str, object]`
   - **输入**：
     - `field`：当前全局波包场（**严格冻结，禁止更新其任何参数！**）；
     - `init_chain`：`float64 [T+1, D]`，从 $h_0$ 到错误落点 $h_T$ 的自由演化轨迹（含中间纯隐状态 $z_1, \dots, z_{T-1}$）；
     - `target_end`：`float64 [D]`，钉死的右端目标坐标 $u_{\text{target}}(y)$；
     - `u_uniq, v_uniq`：底座已有知识的去重约束集。
   - **最小作用量能量函数**：
     固定 `z_0 = init_chain[0]`、`z_T = target_end`，仅优化中间纯隐点 `z_mid = [z_1, ..., z_{T-1}]`：
     $$E(z_{\text{mid}}) = \sum_{k=0}^{T-1} K(z_k) \cdot \big\|\,\mathrm{smooth\_torus\_diff}(z_{k+1}, z_k) - \Phi_{\text{frozen}}(z_k)\,\big\|_2^2$$
     *(说明：因为 `field` 冻结，求 `field.forward(z_k)` 只对坐标 `z_k` 反传，不产生任何对 `field.weights` 的梯度；若 $z_k$ 初始正好卡在 $K(z_k)$ 的对称峰值上，`use_stiffness=True` 时先在确定性正交自由方向集合 $\{0\} \cup \{\pm \text{detour\_probe\_amp}\cdot e_d\}_{d=0}^{D-1}$ 中试算绕行初值并取能量最小者再做 Adam/GD 精调，保证 100% 确定性、零随机种子、且绝不卡在鞍点峰值！)*
   - **输出**：
     - `relaxed_chain`：`int8 [T+1, D]`（整格化后的新轨迹）；
     - `local_pairs`：`List[Tuple[int8 [D], float64 [D]]]`，即每个纯隐节点的局部目标 `(z_k*, torus_diff(z_{k+1}*, z_k*))`；
     - `step_deltas`：每步位移改变量范数列表（用于量化验证张力是否从高刚度 $z_2$ 转移到上游较软 $z_1$）；
     - `hub_displacement`：旧枢纽 $z_{T-1}$ 的偏移距离 $\|z_{T-1}^* - z_{T-1}^{\text{init}}\|_{\mathbb{T}}$；
     - `energy_before / energy_after`。

---

### 3.4 类 3：`TwoLevelKnowledgeLedger`（两层半格挂载集 + 隐原子自动凋亡编译器）

实现“挂载来源集 $\mathcal{S}$ + 生效约束并集 $\mathrm{Active}(\mathcal{S})$ + 测度空间稀疏凸编译”。

#### 对象 / 属性
- `dim: int`
- `num_oblique: int`
- `eta: float`（默认 `0.05`）
- `l1_group: float`（默认 `0.05`）
- `ridge: float`（默认 `1e-5`）
- `apoptosis_tol: float`（默认 `1e-3`，权范数低于此值判定为严格凋亡）
- `device: torch.device`
- `chunks: Dict[str, Tuple[torch.Tensor, torch.Tensor]]`（外层挂载集 $\mathcal{S}$：`chunk_id -> (u_uniq, v_uniq)`）
- `chunk_atoms: Dict[str, TorusWavepacketLayer]`（各包各自孕育/贡献的候选几何原子池）
- `compiled_layer: Optional[TorusWavepacketLayer]`（编译产出的当前推理流形层）

#### 方法规格
1. `mount(chunk_id: str, u: torch.Tensor, v: torch.Tensor, candidate_layer: Optional[TorusWavepacketLayer] = None) -> None`
   - 对 `(u, v)` 先做 `canonicalize_unique_samples`，存入 `self.chunks[chunk_id]`（同一 `chunk_id` 重复挂载幂等）；若提供 `candidate_layer`，深拷贝其几何原子存入 `self.chunk_atoms[chunk_id]`。
2. `unmount(chunk_id: str) -> bool`
   - 从 `self.chunks`（注意：保留或可选合并全原子池以检验**无需手工删除原子即可自动凋亡**！）移除 `chunk_id`。
   - **关键验证点**：卸载 `chunk_id` 时，**故意保留其贡献的几何原子在联合候选原子池 `union_pool` 中**，仅移除 `chunk_id` 的约束，再运行 `compile(keep_all_candidate_atoms=True)` —— 借此硬验证：**独占隐原子 $g$ 不是靠手工删掉的，而是被稀疏凸主求解器自动压到权范数 `0.0`（精确凋亡）！**
3. `active_constraints() -> Tuple[torch.Tensor, torch.Tensor]`
   - 按 `sorted(self.chunks.keys())` 顺序拼接所有已挂载包的 `(u, v)`，再经 `canonicalize_unique_samples` 去重排序返回。
4. `build_canonical_atom_union(layers: Sequence[TorusWavepacketLayer]) -> Tuple[TorusWavepacketLayer, List[Tuple[bytes, ...]]]`
   - 按 `packet_key(layer, idx)` 对所有传入层的几何原子做**严格去重 + 字节序排序**，构造规范并集空层（零顺序、零频次）。
5. `compile(extra_atom_layers: Sequence[TorusWavepacketLayer] = (), prune_apoptosed: bool = False) -> Tuple[TorusWavepacketLayer, Dict[str, object]]`
   - 取 `u_act, v_act = self.active_constraints()`；
   - 收集所有候选原子（所有已登记过的 `chunk_atoms` + `extra_atom_layers`）经 `build_canonical_atom_union` 建规范原子池；
   - 在 `phi = pool.features(u_act)` 上调用 `solve_group_lasso_fista(...)` 求严格凸唯一解 `W*`；
   - 统计每颗原子的联合权范数 `pkt_norms[m] = sqrt(||W_m||² + ||W_{M+m}||²)`，记录 `alive_mask = pkt_norms > self.apoptosis_tol` 与 `apoptosed_keys`；
   - 若 `prune_apoptosed=True`，仅保留 `alive_mask` 原子重建紧凑层；否则保留完整池（已凋亡原子权重严格置 `0.0`）以便直接按 `packet_key` 审计每个隐原子（`d, e, f, g`）的存活/凋亡状态；
   - 存入 `self.compiled_layer`，返回 `(compiled_layer, diag)`。

---

## 四、模块二规格：三组可证伪验证实验（`probe_v23_alpha.py`）

命令行接口：
```bash
python probe_v23_alpha.py --device cpu --out-dir workspace/experiment_log/v23_alpha
```
（支持 `--only v1|v2|v3|all`，默认 `all`；内部全程确定性，无随机源；结束后自动调用 `audit_integrity_gate.run_all_checks()` 并把 `gate_rc` 写入 `report.json`。）

---

### 实验 V1：$S_3$ 单波包宽覆盖绑定 + 唤醒 $S_1$ 常识

#### V1-A：微缩「他很饥饿 × 多动作场景联动 + 残差覆写 + 清空复原」
- **状态空间**：$D = 16$（`int8` 环面），`eta = 0.05`，运行在原生 `PenroseV2Machine`（`ModularField`）。
- **4 个正交 4 维概念子空间**（属于合成世界底座 $S_1$ 的几何构造，`SessionWavepacketWriter` 与 `MPU` 对此 100% 无感知）：
  - 主体维 `0..3`：`他 = [+64, +64, 0, 0]`，`她 = [-64, +64, 0, 0]`；
  - 属性维 `4..7`：`饥饿 = [+64, 0, 0, 0]`，`饱 = [-64, 0, 0, 0]`，`中性 = [0, 0, 0, 0]`；
  - 动作维 `8..11`：`动作A(挥手) = [+64, 0, 0, 0]`，`动作B(看面包) = [-64, 0, 0, 0]`；
  - 后果维 `12..15`：4 个互异目标坐标 `A1(无力挥手) = [+64, 0, 0, 0]`、`B1(抓面包吃) = [0, +64, 0, 0]`、`A2(活蹦乱跳) = [-64, 0, 0, 0]`、`B2(摆手不吃) = [0, -64, 0, 0]`。
- **底座 $S_1$ 构造（6 颗原生波包，全部 $\omega \equiv 0$）**：
  - 2 颗**主体识别波包**（`他` / `她`）：`kappa_axis[0..3] = 12.0`、`kappa_axis[4..15] = 0.0`（对属性/动作/后果通配），权重为 `0`（仅标识概念几何尺度）；
  - 4 颗**通用常识波包**（主体无关：`kappa_axis[0..3] = 0.0`！）：
    - `(饥饿 + 动作A) → A1`，`(饥饿 + 动作B) → B1`，`(饱 + 动作A) → A2`，`(饱 + 动作B) → B2`，`kappa_axis[4..11] = 12.0`、`kappa_axis[12..15] = 0.0`，载荷把后果维 `12..15` 推向对应目标。
- **执行流程与 A/B 对照**：
  - **Treatment (`inherit_kappa=True`)** vs **Control (`inherit_kappa=False`，Level-0 0 维点写基线)**：
    1. 输入上文 `"他很饥饿"`：`writer.commit_residual(S_1, h_now=u(他)+u(饥饿), h_anchor=u(他))`；
    2. 输入上文 `"她很饱"`：`writer.commit_residual(S_1, h_now=u(她)+u(饱), h_anchor=u(她))`；
    3. **幂等性检查**：再输入一遍 `"他很饥饿"`，验证 `written == False`、`num_ctx_packets` 保持 `2`；
    4. **跨场景查询（4 个未在 $S_3$ 中提及任何动作的查询）**：
       对 `("他", 动作A)`, `("他", 动作B)`, `("她", 动作A)`, `("她", 动作B)`，将真机置为 `h = u(entity) + u(action)`（不含任何属性！），执行 **2 拍原生 `machine.tick()`**：
       - 第 1 拍：$S_3$ 命中主体并注入 `+u(属性)`（若 `inherit_kappa=True`）；
       - 第 2 拍：$S_1$ 常识波包命中 `(属性 + 动作)` 并产出后果维 `12..15`；
       - 核对 `h[12:16]` 是否精确等于 `A1 / B1 / A2 / B2`！
    5. **残差覆写检验（`"他吃饱了"`）**：调用 `writer.commit_residual(S_1, h_now=u(他)+u(饱), h_anchor=u(他))` → 重查 `("他", 动作A/B)` 必须全部翻转为 `A2 / B2`，且 `num_ctx_packets` 保持 `2`（就地残差叠加，零膨胀），`("她", 动作A/B)` 仍为 `A2 / B2`；
    6. **会话清空复原**：`writer.reset()` 后重查 `("他", 动作A)`，验证 `h[12:16] == [0,0,0,0]`（零残留、$S_1$ 零污染）。
- **期望结果（证伪红线）**：
  - Control (`inherit_kappa=False`)：跨场景查询 **`0/4`**（严格证实 0 维点写无法覆盖跨动作场景）；
  - Treatment (`inherit_kappa=True`)：跨场景查询 **`4/4`**、幂等跳过 **`True`**、残差覆写 **`2/2`**（且 `num_ctx_packets == 2`）、清空复原 **`True`**。

#### V1-B：T2 `(m, a, b) -> (a == b) ^ m` 零样本 OOV 诱导头（真机闭环 `run_episode`）
- **目的**：在完全不依赖 BPTT、不依赖 Trie、不记忆 `(a, b)` 对的前提下，用 `SessionWavepacketWriter` + `PenroseV2Machine` 跑通 Stage-7 T2 全部 32 条组合 **外加从未见过的全新 OOV 符号 `{6, 7}`**！
- **状态空间**：$D = 16$（`int8`），符号表 $V = 8$（`m ∈ {0, 1}`，训练/常规 `a, b ∈ {2, 3, 4, 5}`，**纯 OOV 新符号 `{6, 7}`**）。
- **硬件脉冲表**：
  - `dim 0`：忙线 `BUSY_LEVEL = +64`；
  - `dim 1`：数据线 `0`（仅输出场写，电平 `+48 / -48` 对应输出 `0 / 1`）；
  - `dim 2`：`m` 模式通道（`m=0 → -64`, `m=1 → +64`，对 `a, b` 为 `0`）；
  - `dim 3`：相位/匹配标志通道（脉冲为 `0`）；
  - `dims 4..15`：12 维 Sylvester-Hadamard 正交脉冲行（幅值 `±32`，任意两个不同符号 $a \neq b \in \{2..7\}$ 在 `dims 4..15` 上至少在 4 个维度上互反，即差 `±64`；实际用 `H_16` 的后 12 列或 `H_8` 嵌入 `dims 4..11` 确保任意两符号在 `dims 4..11` 上精确有 **4 维差 `±64`**！）。
- **底座 $S_1$（纯符号无关波包场，绝不枚举 `(a, b)` 对！）**：
  - 存在波包（`κ≡0, ω≡0`, 权重 `0`，保证不 `VACUUM_RESET`）；
  - 槽 0（`dim0=+64, dim3=0`）：清忙线 `dim0: -64`，推进相位 `dim3: +48`（保留 `dim2 = m`）；
  - 槽 1（`dim0=+64, dim3=+48`）：
    - 在进入槽 1 计算拍前，`MPU` 硬件将当前读入态 `s_1`（其 `dims 4..11 = e(a)`）自动通过 `SessionWavepacketWriter` 写入 1 颗 $S_3$ 波包：中心 `u = s_1`，继承槽 1 识别波包的尺度 **`kappa_axis[4..11] = 4.0`, `kappa_axis[0] = 8.0`, 其余维 `kappa = 0.0`（对 `dim 2` 和 `dim 3` 通配！）**，载荷将匹配标志推至 `dim 12 = +64`（匹配通道）；
    - 同时 `S_1` 的槽 1 计算波包用**符号无关纯波擦除器**（对每个 $d \in \{4..11\}$ 放 1 颗 $\omega = 2 e_d$、`sin` 通道权重 `-32` 的波包，利用恒等式 $-32\sin(\frac{2\pi}{256}\cdot 2 h_d) \equiv -h_d\;\forall h_d \in \{-32, 0, +32\}$）**一拍无损清零任意未知符号 `e(a)`**，清忙线 `dim0: -64`，推进相位 `dim3: +48`（至 `+96`）！
  - 槽 2（`dim0=+64, dim3=+96`）：
    - 读入 `b` 后状态 `s_2` 的 `dims 4..11 = e(b)`；
    - **$S_3$ 里那 1 颗波包自动检验 `b == a`**：若 `b == a`，则 $q = 0 \Rightarrow E = 1.0$，自动把 `dim 12` 举到 `+64`；若 `b != a`，4 维差 `±64` 导致 $q = 4 \times 4.0 \times 0.5 = 8.0 \Rightarrow e^{-8} = 0.00033 < 0.05 \Rightarrow E \equiv 0.0$（严格真空），`dim 12` 保持 `0`！
    - 随后 `S_1` 的 4 颗极简 **2-bit XOR 归位/发射波包**只看 `(dim 2 = m, dim 12 = match)`，把 `dim 1` 推至 `+48`（输出 `0`）或 `-48`（输出 `1`），清忙线与相位，下一拍在 `<output:y>` 发射并由归位波包回到 `(0, 0)` `IDLE_WFI`！
- **真机评测项**：
  1. Stage-7 T2 的 24 条训练序列（**期望 24/24**，零死锁、原生 `IDLE_WFI`、`max_idle_drift == 0.0`）；
  2. Stage-7 T2 的 8 条 held-out 组合序列（**期望 8/8**，对比 Stage-7 v2.2.4 的 `0/8`）；
  3. **纯 OOV 新符号测试集（8 条）**：`[(m, a, b) for m in (0, 1) for (a, b) in ((6, 6), (7, 7), (6, 7), (7, 6))]`（**期望 8/8 = 100%**）；
  4. **A/B 消融**：关闭 $S_3$ 写入（`ctx_field = None`）重跑上述 40 条，核实准确率退化回仅能盲猜（`a == b` 分支全错），证明泛化 100% 来自 $S_3$ 单波包诱导机制！

---

### 实验 V2：带纯几何刚度的弹性微链归因（微缩「我今天还没吃 → 我今天吃了米饭」）

- **目的**：验证不用 BPTT 时，`GeometricStiffnessElasticChain` 能否在共享高刚度纯隐枢纽 $z_2$ 的情况下，自动把输出端残差张力传给上游较软纯隐点 $z_1$，绕开旧枢纽实现 **P1 零遗忘 + P2 100% 纠错**，且严格满足**零频次红线**。
- **最小构造（$D = 16$，`eta = 0.05`）**：
  - 定义两个输出目标引脚坐标：`y_old = u("还")`（`dim 1 = -64`），`y_new = u("吃")`（`dim 1 = +64`）；
  - 定义一个被旧知识锁死的**高刚度公共纯隐枢纽** `z2_hub`（例如 `dim 0 = 0, dim 2 = +64, dim 3 = 0, ...`）；
  - 构造 **旧知识族 P1（3 条互异路径汇聚到 `z2_hub` 邻域并全部指向 `y_old`）**：
    - `P1_0`: `p1_0 -> z2_hub -> y_old`
    - `P1_1`: `p1_1 -> z2_hub + Δ_1 -> y_old`（`Δ_1` 为距 `z2_hub` 距离约 8 的微小互异点）
    - `P1_2`: `p1_2 -> z2_hub + Δ_2 -> y_old`（距 `z2_hub` 距离约 8 的另一互异点）
    *(注：3 条互异路径在 `z2_hub` 邻域内形成真实的高几何约束密度 $s(z_2) \approx 3$，而上游支路点 $z_1$ 处仅 1 条软约束 $s(z_1) \ll s(z_2)$！)*
  - 构造 **待纠错路径 P2（3 拍链）**：
    - 初始自由演化错走到旧枢纽：`h3 -> z1_init -> z2_hub -> y_old`（当前错误输出 `"还"`）；
    - 目标：右端改钉 `y_new`（`"吃"`），左端钉死 `h3`。
  - 先在初始约束集（P1 全部转移 + P2 错路转移）上用原生 `TorusWavepacketLayer`（每条去重约束配局部波包 + 闭式/凸求解）拟合初始底座场 $\Phi_0$，确认拟合后 $\Phi_0$ 上 **P1 全部走通到 `y_old`（3/3）**，P2 错走到 `y_old`。
- **三组对照实验**：
  1. **Control（`use_stiffness=False`，$K \equiv 1$ 无刚度）**：
     - 跑 `relax_chain`（冻结 $\Phi_0$）→ 把松弛出的 `(z_k*, v_k*)` 增量合入底座并重解 → 评测 **P1 保留率** 与 **P2 纠错率**。
  2. **Treatment（`use_stiffness=True`，纯几何刚度）**：
     - 跑 `relax_chain`（冻结 $\Phi_0$）→ 记录 `hub_displacement = ||z2* - z2_hub||_T` 与各步 `step_deltas` → 把松弛出的 `(z_k*, v_k*)` 增量合入底座并重解 → 评测 **P1 保留率** 与 **P2 纠错率**。
  3. **零频次红线审计**：
     - 将 P1 的 3 条约束**全部复制 100 遍并随机倒序**，重跑 `build_unique_anchors` + `stiffness_at` + `relax_chain` → 断言：`max_stiffness_delta == 0.0` 且 `relaxed_chain` 逐 bit 完全一致！
- **期望结果（证伪红线）**：
  - Control (`use_stiffness=False`)：`hub_displacement ≈ 0`（直接覆写 `z2_hub`），P2 纠错成功（1/1），但 **P1 严重遗忘（保留率下降 / 错走到 `y_new`）**；
  - Treatment (`use_stiffness=True`)：`hub_displacement >= 20`（自动绕开高刚度旧枢纽长出新纯隐坐标 `z2*`），**P1 保留率 3/3（100% 零遗忘）** 且 **P2 纠错 1/1（100% 成功）**；
  - 零频次审计：`max_stiffness_delta == 0.0`、`chain_bitwise_equal == True`。

---

### 实验 V3：IO 等价三律 + 共享/独占纯隐原子对称擦除（`{a,b,d,e,f}` vs `{b,c,e,f,g}`）

- **目的**：严格实证 `TwoLevelKnowledgeLedger` + `solve_group_lasso_fista` 在外部 IO 等价意义下的交换律、结合律、幂等律，以及**卸载 $B$ 或对称卸载 $A$ 时独占纯隐原子自动凋亡、共享隐原子零损伤保留**。
- **最小构造（$D = 16$，`eta = 0.05`）**：
  - 定义 **4 颗清晰可辨的纯隐几何原子**（在环面 $\mathbb{T}^{16}$ 上，全部为真实波包基元，由 `packet_key` 唯一标识）：
    - 共享原子 `e`（宏观载波）：$\omega_e = 1 \cdot e_0, \kappa \equiv 0$，载荷写入 `dim 4`（幅值 `40`）；
    - 共享原子 `f`（斜向关系波包）：$\omega_f = 2 e_1 - 2 e_2, \kappa \equiv 0$，载荷写入 `dim 5`（幅值 `36`，表达 $h_1 - h_2$ 跨维关系）；
    - A 独占原子 `d`（局域子空间波包）：中心在子空间 $a$（`dim 3 = +64`），`kappa_axis[3] = 12.0`（其余 `0`），载荷写入 `dim 6`（幅值 `48`）；
    - B 独占原子 `g`（局域子空间波包）：中心在子空间 $c$（`dim 3 = -64`），`kappa_axis[3] = 12.0`（其余 `0`），载荷写入 `dim 7`（幅值 `48`）；
    - *(另加 2 颗**干扰冗余原子** `junk_1, junk_2` 放进候选原子池，检验稀疏凸主求解是否能把无关干扰原子也压到 `0.0` 凋亡！)*
  - 构造 **3 组去重样本约束（模拟可见事实 `a, b, c`）**：
    - 共享集 `b`（24 个样本，`dim 3 = 0`，处于 `d` 和 `g` 的严格 $\eta$-真空中，目标位移由 `e + f` 生成）；
    - A 独占集 `a`（16 个样本，`dim 3 = +64`，目标位移由 `e + f + d` 生成）；
    - B 独占集 `c`（16 个样本，`dim 3 = -64`，目标位移由 `e + f + g` 生成）；
  - 于是：
    - 知识包 `A` = `a ∪ b`（隐含支撑原子 `{d, e, f}`），贡献候选原子 `{d, e, f, junk_1}`；
    - 知识包 `B` = `b ∪ c`（隐含支撑原子 `{e, f, g}`），贡献候选原子 `{e, f, g, junk_2}`；
    - 知识包 `C`（用于验证结合律）：取另一半子集拆分（把 `a ∪ b ∪ c` 拆成 3 包 `P, Q, R` 验证 `(P ⊕ Q) ⊕ R` vs `P ⊕ (Q ⊕ R)`）。
- **5 项硬验证**：
  1. **交换律**：`mount(A) → mount(B) → compile()` vs `mount(B) → mount(A) → compile()` → 验证全部探针 `int8` IO 100% 一致，浮点场差 $\le 10^{-9}$；
  2. **结合律**：`(P ⊕ Q) ⊕ R` vs `P ⊕ (Q ⊕ R)` → 验证全部探针 `int8` IO 100% 一致，浮点场差 $\le 10^{-9}$；
  3. **幂等律**：`A ⊕ A`（含把 `A` 样本复制 100× 乱序重挂）vs `A` → 验证 `max_field_diff == 0.0`（或 $\le 10^{-10}$），`int8` IO 100% 一致；
  4. **擦除 $B$（保留 $A$）**：在 `{A, B}` 联合池上 `unmount("B")`（**不手工删掉原子 `g`！**）→ `compile()`：
     - 断言：**`g`、`junk_1`、`junk_2` 的权范数 $\le 10^{-3}$（精确凋亡！）**；
     - 断言：**`d`、`e`、`f` 全部存活**；
     - 断言：在 `A` 的全量探针（`a ∪ b`）上，与独立训练的 `A` 相比，**`int8` IO 100% 逐位一致**，相对场误差 $< 10^{-3}$！
  5. **对称擦除 $A$（保留 $B$）**：在 `{A, B}` 联合池上 `unmount("A")`（**不手工删掉原子 `d`！**）→ `compile()`：
     - 断言：**`d`、`junk_1`、`junk_2` 精确凋亡**；
     - 断言：**`e`、`f`、`g` 全部存活**；
     - 断言：在 `B` 的全量探针（`b ∪ c`）上，与独立训练的 `B` 相比，**`int8` IO 100% 逐位一致**，相对场误差 $< 10^{-3}$！

---

## 五、执行步骤与交付验收清单（Act Agent 必检）

1. **先读 `HANDOFF.md`**（遵守规则 14），确认工作树干净且 13 个封印文件完整。
2. **实现 `penrose_v2/v23_field_ops.py` 与 `probe_v23_alpha.py`**（严格按 §三、§四规格，零激活函数、零计数属性、零修改封印文件）。
3. **跑门禁自检**：
   ```bash
   python audit_integrity_gate.py
   ```
   必须返回 **`rc = 0 PASS`**（确认新增的 `penrose_v2/v23_field_ops.py` 100% 通过 AST 零激活/零计数扫描，且 13 个封印文件零改动）。
4. **运行实验**：
   - 若远端 A100 可用，优先走 `remote_bridge.py push` + `remote_bridge.py exec "python probe_v23_alpha.py --device cuda --out-dir workspace/experiment_log/v23_alpha"`；
   - 若远端 A100 仍不可用（按 `HANDOFF.md` §1 现状），在本地 **纯 CPU** 运行（**严禁触碰本地 GPU CUDA**）：
     ```bash
     python probe_v23_alpha.py --device cpu --out-dir workspace/experiment_log/v23_alpha
     ```
5. **零回归检查**：
   运行已有 Stage 1/2/4/5/6 零回归（或确认未触碰任何旧模块），确保全部 `stage_pass = true`。
6. **归档与交接**：
   - 确认 `workspace/experiment_log/v23_alpha/` 包含 `report.json`、`report.md`、完整运行日志、以及 `probe_v23_alpha.py` 与 `v23_field_ops.py` 快照；
   - 按规则 14 原地更新 `HANDOFF.md`，并在回复中给出 **V1-A / V1-B / V2 / V3 每一项的原始数字、对照差距、门禁 `rc`**（若任何一项出现意外或失败，如实给出原始数值与物理诊断，绝不改判据凑绿）。
