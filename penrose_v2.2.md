下面是一份**施工图级别的 Act Mode 执行清单**。每个文件路径、类名、方法签名、数学公式、超参/调度值、反作弊红线、实验构造与验收门槛都已精确锁死，Act Mode 只需**逐字照做、严禁临场发挥**。

---

# Act Mode 精确执行清单（Stage 5：环面相干波包 + 反向扩散结晶原型）

## 0. 全局不可违背红线（执行前必读）

1. **严禁触碰任何只读封印文件**（见 `.core_lock.json`）：包括 `penrose_v2/__init__.py`、`torus_math.py`、`manifold_store.py`、`mpu_engine.py`、`manifold_merge.py`、`elastic_trainer.py`、`remote_bridge.py`、`audit_integrity_gate.py`、`.clinerules`。**严禁**执行 `--unlock`。
2. **仅允许修改/新增这 2 个本地文件**：
   - 新增：`F:\Penrose\penrose_v2\wavepacket_mpu.py`
   - 修改：`F:\Penrose\test_remote.py`（仅追加 `--stage 5` 支持与 `_exp_5`，不改动 stage 1–4 代码）
3. **无激活函数 & 无计数铁律**：`wavepacket_mpu.py` 中**严禁**调用 `relu`、`sigmoid`、`tanh`、`gelu`、`silu`、`softplus`、`softmax` 等任何激活函数，也不得引入任何计数属性。非负约束统一用 `torch.clamp(..., min=0.0)` 实现。
4. **远端执行 & 单轮汇报铁律**：**绝不在本地 Windows 运行 PyTorch / `test_remote.py`**。推送到远端 A100 执行一次后，拉回 `report.json` 原样汇报全部指标并**立刻结束回合**；如果任何断言失败或数值不理想，**绝对禁止**在 Act Mode 自行改超参重跑！

---

## 1. 新增文件：`F:\Penrose\penrose_v2\wavepacket_mpu.py`

全部数值计算内部统一使用 **`torch.float64`**（保证闭式伪逆数值稳定与 $\le 10^{-12}$ 铁律验证精度），输入 `h` 可接受 `int8` / `int32` / `float32` / `float64`。

### 1.1 规范化去重工具函数（守住无序 & 无频次铁律）

```python
def canonicalize_unique_samples(
    u: torch.Tensor,
    v: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
```
- 输入：`u [N, D]`（转为 `int8` 后作为键；支持 `int8` 环面坐标），`v [N, D]`（转为 `float64`）。
- 行为：
  1. 在 CPU 上把 `u` 每行转成 `int8` 字节串 `bytes`；
  2. 按相同字节串归组，同坐标的 `v` 取算术平均（对完全相同的重复样本，均值不变 $\implies$ 严格无频次偏差）；
  3. 按字节串**字典序升序排列**输出唯一 `(u_unique: int8 [N_u, D], v_unique: float64 [N_u, D])` 并移回原 `device`。
  - 这样无论输入样本怎么打乱顺序、怎么重复复制 100 次，输出张量逐 bit 完全一致。

### 1.2 核心数据结构：`TorusWavepacketLayer`

实现唯一统一基元（零缝合，全宇宙只有这一种原子）：
$$\psi_m(h) = E_{m,\eta}(h)\cdot \exp\!\left(i\frac{2\pi}{256}\langle \boldsymbol{\omega}_m, h - c_m\rangle\right)$$
$$Q_m(h) = \sum_{d=1}^{D} \kappa_{m,d}^{\text{axis}}\,\sin^2\!\left(\frac{\pi}{256}(h_d - c_{m,d})\right) + \sum_{r=1}^{R} \kappa_{m,r}^{\text{obl}}\,\sin^2\!\left(\frac{\pi}{256}\langle \mathbf{a}_{m,r}, h - c_m\rangle\right)$$
$$E_{m,\eta}(h) = \left(\frac{\operatorname{clamp}\big(\exp(-Q_m(h)) - \eta,\; \min=0.0\big)}{1 - \eta}\right)^2$$

**类属性与参数（全部 `float64`，存于 `self.device`）**：
- `dim: int`（$D$）
- `num_oblique: int = 2`（$R$，每个波包的斜向子空间通道数）
- `eta: float = 0.0`（当前截断阈值；训练初期 `0.0`，结晶收口后 `0.05`）
- `ridge: float = 1e-6`（闭式解正则 $\lambda$）
- 6 个核心张量（$M$ 为当前波包总数，初始化 $M=0$）：
  - `centers: [M, D]`（$c_m$）
  - `omega: [M, D]`（$\boldsymbol{\omega}_m$）
  - `kappa_axis: [M, D]`（$\kappa_m^{\text{axis}} \ge 0$）
  - `oblique_a: [M, R, D]`（$\mathbf{a}_{m,r}$）
  - `kappa_obl: [M, R]`（$\kappa_m^{\text{obl}} \ge 0$）
  - `weights: [2*M, D]`（闭式谱载荷 $W^*$）
- 缓存唯一参考坐标（用于计算等效稠密关系矩阵 $A$）：
  - `ref_u: Optional[int8 [N_u, D]]`
  - `gram_inv_phi_t: Optional[float64 [2*M, N_u]]`（即 $(\Phi(U)^T\Phi(U) + \lambda I)^{-1}\Phi(U)^T$）

**必须实现的方法**：
1. `features(self, h: torch.Tensor, eta: Optional[float] = None) -> torch.Tensor`
   - 输入：`h [B, D]`（若 1D 自动 unsqueeze），返回 `Phi [B, 2*M]`（`float64`）。
   - `M == 0` 时返回全零 `[B, 0]`。
   - 实现细节：
     - `diff = h.to(torch.float64).unsqueeze(1) - self.centers.unsqueeze(0)` $\to$ `[B, M, D]`
     - `q_axis = (self.kappa_axis.unsqueeze(0) * torch.sin((math.pi / 256.0) * diff).pow(2)).sum(dim=-1)` $\to$ `[B, M]`
     - `obl_proj = torch.einsum("bmd,mrd->bmr", diff, self.oblique_a)` $\to$ `[B, M, R]`
     - `q_obl = (self.kappa_obl.unsqueeze(0) * torch.sin((math.pi / 256.0) * obl_proj).pow(2)).sum(dim=-1)` $\to$ `[B, M]`
     - `q = q_axis + q_obl`
     - `e_raw = torch.clamp(torch.exp(-q) - eta_val, min=0.0) / (1.0 - eta_val)`
     - `env = e_raw * e_raw`（**注意**：严格用乘法/平方和 `clamp`，零激活函数！）
     - `phase = (2.0 * math.pi / 256.0) * (diff * self.omega.unsqueeze(0)).sum(dim=-1)` $\to$ `[B, M]`
     - `real = env * torch.cos(phase)`，`imag = env * torch.sin(phase)`
     - 拼接为 `[B, 2*M]`（按 `[real_0, imag_0, real_1, imag_1, ...]` 或 `torch.cat([real, imag], dim=-1)`，全文保持一致即可）。
2. `solve_closed_form(self, u: torch.Tensor, v: torch.Tensor, eta: Optional[float] = None, ridge: Optional[float] = None) -> torch.Tensor`
   - 先调用 `canonicalize_unique_samples(u, v)` 得到 `(u_u, v_u)`；
   - 计算 `Phi = self.features(u_u, eta=eta)`（`[N_u, 2*M]`）；
   - 计算归一化 Gram 矩阵：`scale = float(max(1, u_u.shape[0]))`
     `G = (Phi.T @ Phi) / scale + lam * torch.eye(2 * M, dtype=torch.float64, device=self.device)`
     `B = (Phi.T @ v_u) / scale`
     `W = torch.linalg.solve(G, B)`
   - 更新 `self.weights = W.detach()`，`self.ref_u = u_u.detach()`，并计算 `self.gram_inv_phi_t = torch.linalg.solve(G, Phi.T / scale).detach()`；
   - 返回残差 `v_u - Phi @ W`。
3. `forward(self, h: torch.Tensor, quantize_step: bool = False, eta: Optional[float] = None) -> torch.Tensor`
   - 返回 `delta_h = self.features(h, eta=eta) @ self.weights`（`[B, D]`）；
   - 若 `quantize_step=True`，返回 `torch.round(delta_h).clamp(-127.0, 127.0)`。
4. `localized_forward(self, h: torch.Tensor, kappa_thresh: float = 1e-3, eta: Optional[float] = None) -> torch.Tensor`
   - 仅累加满足 `(kappa_axis.sum(dim=-1) + kappa_obl.sum(dim=-1)) > kappa_thresh` 的局域粒子波包贡献，专门用于 W2 验证“局域粒子波包在远距真空探测点上严格等于 `0.0`”。
5. `effective_coupling(self, h_query: torch.Tensor) -> torch.Tensor`
   - 返回等效稠密关联矩阵行向量 `A = self.features(h_query) @ self.gram_inv_phi_t`（`[B, N_u]`），满足数学恒等式 `A @ v_unique == self.forward(h_query)`。
6. `snap_to_torus_lattice(self, thresh_omega: float = 0.25, thresh_a: float = 0.25, thresh_kappa: float = 1e-3) -> None`
   - 格点结晶收口：
     - `omega`: 绝对值 `< thresh_omega` 置 `0.0`，其余 `torch.round()` 到整数 $\mathbb{Z}^D$；
     - `oblique_a`: 绝对值 `< thresh_a` 置 `0.0`，其余 `torch.round()` 到整数 $\mathbb{Z}^D$；
     - `kappa_axis` / `kappa_obl`: `< thresh_kappa` 置 `0.0`；若某通道 `oblique_a[m, r]` 全 0 则对应 `kappa_obl[m, r]` 置 `0.0`。
   - 保证收口后对任意整数周期偏移 $h \to h + 256 z$（$z \in \mathbb{Z}^D$）严格 `0` 误差！

### 1.3 反向扩散重整化训练器：`DiffusionWavepacketTrainer`

**构造函数参数（写死默认值）**：
- `dim: int`
- `device: str = "cuda"`
- `max_packets: int = 24`
- `num_oblique: int = 2`
- `sigma_schedule: Sequence[float] = (40.0, 20.0, 10.0, 4.0, 0.0)`
- `eta_final: float = 0.05`
- `ridge: float = 1e-6`
- `mc_pairs: int = 4`（每步确定性对偶噪声对数，$S = 2 \times 4 = 8$ 个 $\pm\epsilon$ 样本）
- `varpro_steps: int = 40`（每次新增波包或每个尺度层的 VarPro 精调步数）
- `lr: float = 0.08`
- `l1_omega: float = 2e-3`
- `l1_a: float = 2e-3`
- `l1_kappa: float = 1e-4`
- `grid_reg: float = 5e-3`（后期周期势能 $\sin^2(\pi\omega)$ 权重）
- `stop_rel_err: float = 1e-3`（残差足够小提前停止）
- `seed: int = 0`

**核心训练流程 `fit(self, u: torch.Tensor, v: torch.Tensor) -> Tuple[TorusWavepacketLayer, Dict[str, object]]`**：

1. **规范化入口**：`u_u, v_u = canonicalize_unique_samples(u, v)`（全程只使用 `(u_u, v_u)`，彻底杜绝顺序/频次依赖）。
2. **创建波包层**：`layer = TorusWavepacketLayer(dim, num_oblique=..., eta=0.0, ridge=..., device=...)`。
   - **第 0 颗直流基础波包**（仅当 `v_u` 均值范数 $> 10^{-6}$ 时自动纳入，参数全 0：$\kappa=0, \boldsymbol{\omega}=0, c=0$，退化为常数 1）。
3. **预分配每层孕育预算**：
   - 将剩余预算 `max_packets - len(layer)` 均匀分摊到 `sigma_schedule` 各层（或按残差驱动：每层最多生长 `per_stage_cap` 颗，遇到残差不再下降或达到 `stop_rel_err` 提前进入下一更细扩散层；最后 `sigma=0.0` 层吃掉剩余预算直到收敛或满额）。
4. **单颗波包孕育算法 `_propose_best_packet(layer, u_u, v_u, residual, sigma, eta)`**（严格确定性、纯向量化，**无随机猜测**）：
   给定当前清洁残差 $R = v_u - \Phi(u_u) W^*$（若 $M=0$ 则 $R = v_u$），并行评估以下 4 类同一公式 $\psi_m$ 的候选初始化，**统一用同一把尺子评判**：将候选波包临时并入现有波包池，在当前扩散水平 `sigma` 下算一步闭式 VarPro 误差（带相同 `ridge`），选误差下降最大者！
   - **候选 A（1D 全局单轴波，波态）**：
     - 允许频率集合 `freqs = [f for f in (1, 2, 3, 4, 8) if math.exp(-0.5 * (sigma * 2 * math.pi * f / 256.0) ** 2) >= 0.05]`（若 `sigma == 0` 则全部 `(1, 2, 3, 4, 8)`；若空则 `[1]`）。
     - 对每个 `f in freqs`，向量化计算所有维度 $d \in [0, D)$ 的 `cos/sin` 与残差 $R$ 的投影能量，取 Top-4 个 `(d, f)` 组成候选波包：$\boldsymbol{\omega} = f \cdot e_d,\; \kappa = 0,\; c = 0$。
   - **候选 B（2D 跨维耦合波，同时捕获斜向波与双维 XOR，波态）**：
     - 对每个 `f in freqs`（限定 `f <= 4` 控制算力）：
       - 预计算 `cos_1d [N, D]`、`sin_1d [N, D]`；
       - 用复张量 `Z = torch.complex(cos_1d, sin_1d)`（`complex128`），在 $D \le 96$ 时直接用矩阵乘/爱因斯坦求和一次算出所有无序对 $a < b$ 的和频 `Z[:, a] * Z[:, b]` 与差频 `Z[:, a] * Z[:, b].conj()` 与残差 $R$ 的相关能量：
         `corr_sum = torch.einsum("na,nb,nk->abk", Z, Z, R.to(torch.complex128)).abs().pow(2).sum(dim=-1)`（若 $D \le 64, N \le 1024$ 可按 $k$ 输出维循环或先对 $R$ 做 SVD 取前 $\min(8, D)$ 个主左奇异向量 $U_R \in \mathbb{R}^{N \times r}$！**强烈推荐先对 $R$ 取前 8 个左奇异向量 $U_R$ 再算 `einsum("na,nb,nr->abr", ...)`**——内存从 $O(D^3)$ 降到 $O(8 D^2)$，A100 只要 0.1ms，且完全精确等价于总 Frobenius 投影能量！）；
       - 取上三角 $a < b$ 的 Top-4 个 `(a, b, sign ∈ {+1, -1}, f)` 组成候选波包：$\boldsymbol{\omega} = f e_a + (\text{sign}\cdot f) e_b,\; \kappa = 0,\; c = 0$。
   - **候选 C（斜向/子空间聚焦波包，中间态）**：
     - 对候选 B 选出的 Top-2 对 `(a, b, sign)`（差频对应关系 $h_a - h_b \equiv \text{const}$，和频对应 $h_a + h_b \equiv \text{const}$）：
       - 以残差最大点 $u_{i^*}$ 为中心 $c = u_{i^*}$；
       - 设 $\mathbf{a}_{0} = e_a + \text{sign}\cdot e_b$，$\kappa^{\text{obl}}_0 = \frac{1.0}{\sin^2(\pi \cdot \min(\max(\sigma, 8.0), 64.0) / 256.0)}$，其余 $\kappa = 0, \boldsymbol{\omega} = 0$；
       - 同时构造 1 个“斜向包络 × 载波”混合候选（在当前 $u_{i^*}$ 最强单轴维上给 $\kappa^{\text{axis}}_d$，配候选 A 最强 $\boldsymbol{\omega}$）——专门用于捕获 W4 那种“阶段局部作用域内的线性搬运”！
     - 再额外对候选 A 最强单轴维 $d^*$（或残差最大样本 $u_{i^*}$ 与次高残差样本差异最小的活跃维）构造 1 个 1D 轴聚焦候选：$\kappa^{\text{axis}}_{d^*} = \frac{1.0}{\sin^2(\pi \cdot \min(\max(\sigma, 8.0), 64.0) / 256.0)}$，$c = u_{i^*}$。
   - **候选 D（全维结晶粒子，符号/靶心态——仅在低噪结晶阶段 $\sigma \le 8.0$ 开放！）**：
     - 找到 $\|R_i\|_2^2$ 最大的索引 $i^*$（严格确定性：并列取最小索引）；
     - 计算 $u_{i^*}$ 到其他所有唯一训练点 $u_{j \neq i^*}$ 的环面正弦距离 $d_{\sin^2}(i^*, j) = \sum_{d=1}^D \sin^2(\frac{\pi}{256}(u_{i^*, d} - u_{j, d}))$，取最小正值 $d_{\text{nn}}$；
     - 设 $c = u_{i^*},\; \boldsymbol{\omega} = 0,\; \kappa^{\text{obl}} = 0$，所有维 $\kappa^{\text{axis}}_d = \frac{-2.0 \cdot \ln(\eta_{\text{final}})}{\max(0.25,\; d_{\text{nn}})}$；
     - 校验：到最近邻样本处 $Q \ge -2\ln(\eta_{\text{final}}) \implies e^{-Q} \le \eta_{\text{final}}^2 < \eta_{\text{final}}$，收口后对所有其他训练点严格零串扰！
   - **统一打分与晋级**：对上面总计约 12–16 个候选逐一做一步闭式评估，选扩散损失最低且相对当前有明显改善（$> 10^{-5}$）的候选追加到 `layer`。
5. **扩散 VarPro 可微精调 `_refine_varpro(layer, u_u, v_u, sigma, eta, steps, apply_grid_reg)`**：
   - 将 `layer` 的 `(centers, omega, kappa_axis, oblique_a, kappa_obl)` 设为 `requires_grad=True`（**注意**：对已结晶且 $\kappa$ 全维极大的靶心粒子不需破坏性扰动，或全部统一联合优化但只在 $\sigma > 0$ 时才加扩散噪声）。
   - 确定性对偶噪声采样：使用 `torch.Generator(device=device).manual_seed(seed + stage_idx * 1009 + step)` 生成 `[mc_pairs, N_u, D]` 高斯噪声 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，拼成 `u_noisy = [u_u + eps, u_u - eps]`（当 `sigma == 0.0` 时不加噪声，直接用 `u_u`）。
   - 前向算 `Phi_noisy = layer.features(u_noisy, eta=eta)`；
   - **内层一步闭式解**（全可微！）：
     `G = (Phi_noisy.T @ Phi_noisy) / N_total + ridge * I`
     `B = (Phi_noisy.T @ v_rep) / N_total`
     `W = torch.linalg.solve(G, B)`
   - 计算总损失：
     $$\mathcal{L} = \frac{1}{N_{\text{total}}}\|v_{\text{rep}} - \Phi_{\text{noisy}} W\|_F^2 + \gamma_\omega \|\boldsymbol{\omega}\|_1 + \gamma_a \|\mathbf{a}\|_1 + \gamma_\kappa \|\kappa^{\text{axis}}\|_1 + \mathbb{I}_{\text{grid}}\cdot \mu_{\text{grid}}\big(\|\sin(\pi\boldsymbol{\omega})\|_F^2 + \|\sin(\pi\mathbf{a})\|_F^2\big)$$
   - `Adam` 单步更新后，执行**投影非负**：`kappa_axis.data.clamp_(min=0.0)`、`kappa_obl.data.clamp_(min=0.0)`；
   - **最优快照保护**：记录精调过程中验证损失最低的参数快照，避免后期震荡回退。
6. **最终结晶收口（$\sigma = 0.0$ 阶段结束时）**：
   - 执行 `layer.snap_to_torus_lattice()`；
   - 将 `layer.eta = self.eta_final`（默认 `0.05`）；
   - 调用 `layer.solve_closed_form(u_u, v_u, eta=self.eta_final)` 得到最终精确闭式 $W^*$ 与 `gram_inv_phi_t`；
   - 返回 `(layer, history_dict)`（记录每个扩散层的波包数、清洁残差、噪声维稀疏度、耗时等）。

---

## 2. 修改文件：`F:\Penrose\test_remote.py`（仅追加 `--stage 5`）

1. 在文件顶部 import 区追加：
   ```python
   from penrose_v2.wavepacket_mpu import (
       DiffusionWavepacketTrainer,
       TorusWavepacketLayer,
       canonicalize_unique_samples,
   )
   ```
2. 在 `main()` 中将 `--stage` 的 `choices=[1, 2, 3, 4]` 扩展为 `choices=[1, 2, 3, 4, 5]`，并新增 `elif args.stage == 5:` 分支调用 `_exp_5(device)`，设置 `payload["stage_pass"] = bool(payload["exp_5"]["verdict"].get("all_pass", False))`（**严禁改动 `--stage` 的默认值 `default=1`**）。
3. 实现 `_exp_5(device: torch.device) -> Dict[str, object]`，严格包含 **W1–W4** 四组完整对抗实验：

### W1：全光谱硬核综合场 + 三方正面 PK（含扩散消融）
- 维度 $D=64$（`0..5` 因果维，`6..63` 噪声维），固定随机种子 `seed=2026`。
- 因果维取值网格：`grid = [-112, -80, -48, -16, 16, 48, 80, 112]`（`int8`）。
- 采样 1024 个**因果维组合 `u[:, :6]` 严格两两互异**的样本，每个样本的 58 个噪声维在 `[-128, 127]` 独立均匀随机采样；前 512 个作 `u_train`，后 512 个作 `u_test`（**100% 未见组合 held-out**）。
- 3 组固定正交输出方向 $b_1 = e_0,\; b_2 = e_1,\; b_3 = e_2 \in \mathbb{R}^{64}$：
  - 宏观波：$y_{\text{wave}}(h) = 40\cos(\frac{2\pi}{256} h_0) + 30\sin(\frac{2\pi}{256}\cdot 2 h_1)$
  - 斜向相等带：$y_{\text{obl}}(h) = 50\exp(-12\sin^2(\frac{\pi}{256}(h_2 - h_3)))$
  - 双维平衡方波 XOR：$y_{\text{xor}}(h) = 45 \cdot \operatorname{sign}(h_4) \cdot \operatorname{sign}(h_5)$（其中 `sign(x) = +1 if x >= 0 else -1`）
  - 合场：$v(h) = y_{\text{wave}} b_1 + y_{\text{obl}} b_2 + y_{\text{xor}} b_3$。
- **三方公平对比**（同一 `u_train/v_train/u_test/v_test`）：
  1. `wavepacket_diffused`：`DiffusionWavepacketTrainer(dim=64, max_packets=24, sigma_schedule=(40.0, 20.0, 10.0, 4.0, 0.0), seed=0)`
  2. `wavepacket_no_diffusion`：`DiffusionWavepacketTrainer(dim=64, max_packets=24, sigma_schedule=(0.0,), seed=0)`（纯消融对照组！）
  3. `bitplane_forest`：`ResidualBitPlaneForest(dim=64, device=str(device), max_trees=24, max_depth=4)`
- 必须记录全部原始指标：三方各自的 `train_rel_err`、`heldout_total_rel_err`、`heldout_wave_rel_err`、`heldout_oblique_rel_err`、`heldout_xor_rel_err`、`wall_seconds`，以及 `wavepacket_diffused` 与 `wavepacket_no_diffusion` 的 58 噪声维参数清零率（`noise_omega_zero_frac`, `noise_a_zero_frac`, `noise_kappa_zero_frac`）与波包数。
- **W1 过关条件**：
  - `wavepacket_diffused` 总 `heldout_total_rel_err < 0.20`；
  - `wavepacket_diffused` 总误差 `< 0.5 * bitplane_forest["heldout_total_rel_err"]`；
  - `wavepacket_diffused` 在斜向带分量和 XOR 分量上均显著低于 `bitplane_forest`；
  - 58 维噪声维清零率（`omega` 和 `oblique_a`）均 $\ge 0.95$。
  - *(注：扩散消融差值 `no_diff_err - diff_err` 必须如实写入报告，无论正负绝不掩盖。)*

### W2：波粒统一与真真空靶心（海森堡单范式，零缝合 + 实测 int8 量化口径）
- 维度 $D=32$（`0..3` 因果维，`4..31` 噪声维）。
- 训练集中包含：
  - 256 个宏观连续场样本：$v_{\text{macro}}(h) = 36\cos(\frac{2\pi}{256}h_0)\,e_0 + 36\sin(\frac{2\pi}{256}(h_1 - h_2))\,e_1$；
  - 额外 6 个孤立特例/硬件靶心点 $\{p_0,\dots,p_5\}$（与 256 个常规点保持环面距离 $\ge 48$），目标为 $v_{\text{macro}}(p_k) + 64\,e_{10+k}$。
- 测试集：
  - `u_macro_test`：256 个全新未见宏观常规点（与 6 个靶心距离均 $\ge 48$）；
  - `u_special`：6 个特例靶心点；
  - `u_vacuum_probe`：256 个远离全部 6 个靶心的随机点。
- **仅训练单个 `TorusWavepacketLayer`**（`max_packets=20, sigma_schedule=(32.0, 12.0, 4.0, 0.0), eta_final=0.05`）。
- 必须同时报告 **float64 口径** 和 **`quantize_step=True`（int8 推理口径）** 下的：
  - `macro_heldout_rel_err`、`special_rel_err`；
  - `localized_packet_count`（$\sum \kappa > 10^{-3}$ 的结晶粒子数）与 `localized_vacuum_max_abs`（`layer.localized_forward(u_vacuum_probe).abs().max()`）。
- **W2 过关条件**：
  - `macro_heldout_rel_err < 0.08`（宏观波零吉布斯振铃）；
  - `special_rel_err < 0.05`（微观结晶粒子吃住 6 个尖刺特例）；
  - `localized_packet_count >= 6` 且 `localized_vacuum_max_abs == 0.0`（**严格等于 `0.0`**，证明真真空零尾噪！）；
  - int8 量化口径 `macro_heldout_rel_err_int8 < 0.12` 且 `special_rel_err_int8 < 0.08`。

### W3：Penrose 数学铁律（环面零绕圈误差 + 严格无序/无频次 + 等效稠密关系矩阵 $A$）
- **子测 3a（环面 256 周期绕圈精确 0 误差）**：复用 W1 结晶后的 `wavepacket_diffused`，构造 128 个探测点 `h` 及随机整周期偏移 `h_wrap = h + 256 * z`（$z \in \{-2,-1,0,1,2\}^{64}$），断言 `wrap_max_abs_err < 1e-11`。
- **子测 3b（乱序 + 100× 重复严格 0 漂移）**：
  - 生成 64 个唯一样本 $(u_0, v_0)$（$D=16$）；
  - 构造扰动集 $(u_{\text{dup}}, v_{\text{dup}})$：打乱顺序，并把前 16 条样本各自随机复制 50–100 次；
  - 用完全相同超参和 `seed=7` 训练 `layer_a` 与 `layer_b`；
  - 断言在 128 个随机探测点上 `perm_dup_max_abs_diff < 1e-12`，且所有参数张量最大差 `< 1e-12`。
- **子测 3c（MPU 引用 $\equiv$ 微专家关系同构矩阵 $A$ 验证）**：
  - 在 W1 的 `wavepacket_diffused` 上验证恒等式误差 `identity_err = (A @ v_u - layer.forward(u_test)).abs().max() < 1e-11`；
  - 在 W1 训练集 $U$ 中筛选「环面欧氏距离 $> 100$、且同属斜向相等带 $h_2 \equiv h_3$」的远距同类微专家对集合 $P_{\text{far\_same}}$，与「满足 $h_2 \equiv h_3$ 但在 $h_2 \neq h_3$ 的其余非同类点」集合 $P_{\text{diff}}$，比较二者在 `A(u_i, u_j)` 上的平均关联值 `mean_A_far_same > mean_A_diff`（正相关共鸣显著高于异类），并如实汇报数值。

### W4：真 `stdin -> WavepacketMPU -> stdout` 多尺度时序闭环泛化（零作弊、固定单脉冲表）
- **任务**：3 字节输入 `[M, A, B]`，输出 1 字节 `Y = (1 if A == B else 0) ^ M`，其中 `M ∈ {0, 1}`，`A, B ∈ {2, 3, 4, 5}`。共 $2 \times 4 \times 4 = 32$ 条序列。
- **零样本切分**：
  - 训练集 24 条，held-out 测试集 8 条（严格未见序列，明确包含 2 条相等对 `(M=0, A=4, B=4)`、`(M=1, A=5, B=5)` 和 6 条不等对，覆盖 `M=0/1` 两种长尺度模式）。
- **严格硬件约束的固定脉冲表（绝不偷看当前是第几拍）**：
  - $D = 16$；符号编码值 `sym_val = {0: -96, 1: -64, 2: -32, 3: +32, 4: +64, 5: +96}`；
  - 脉冲表 `pulse(s)` 仅在第 0 维（统一 UART RX 入口通道）非零：`pulse(s)[0] = sym_val[s]`，其余 15 维全 0。
- **状态轨线定义（全部转移由单个 `TorusWavepacketLayer` 从 24 条训练轨迹的去重 `(u, v)` 中学习）**：
  - 初始 `<listen>` 态：`h = (0, 0, 0, 0, 0, 0, ...)`（阶段标 $h_4 = 0$），无输入时 `v = 0`；
  - 读入第 1 字节 `M` 后状态 `(val(M), 0, 0, 0, 0, ...)` $\to$ 转移目标：把 $h_0$ 搬到 $h_1$、清空 $h_0$、推进 $h_4 \to +48$，即到达阶段 1 `<listen>` 态 `(0, val(M), 0, 0, +48, ...)`；
  - 读入第 2 字节 `A` 后状态 `(val(A), val(M), 0, 0, +48, ...)` $\to$ 转移目标：把 $h_0$ 搬到 $h_2$、清空 $h_0$、推进 $h_4 \to +96$，即到达阶段 2 `<listen>` 态 `(0, val(M), val(A), 0, +96, ...)`；
  - 读入第 3 字节 `B` 后状态 `(val(B), val(M), val(A), 0, +96, ...)` $\to$ 决策转移目标：直接跳转到 `<output Y>` 引脚靶心坐标 `h_out_0 = (0, 0, 0, -64, -96, 0, ...)` 或 `h_out_1 = (0, 0, 0, +64, -96, 0, ...)`；
  - 在 `<output 0>` 与 `<output 1>` 靶心处，发射 `Y` 后一步归零复位回 `(0, 0, 0, 0, 0, ...)`；
  - 额外在训练集纳入各阶段的 `<listen>` 不动点样本 `(0, ..., stage)` 对应 `v = 0`（从 24 条训练轨迹自然采样，绝不泄露 8 条测试序列的决策标签！）。
- **闭环仿真器**：在 `test_remote.py` 中写一个轻量闭环执行函数，使用真实的 `StdioBus` 逐拍推进：
  - 引脚判定完全遵守 v2.0 硬件铁律：`h_0 == 0` 且处于阶段 `{0, 48, 96}` 的 `<listen>` 靶心（`torus_l2 <= 12.0`）时从 `StdioBus.pop_rx()` 取 1 字节并加上固定 `pulse(s)`；处于 `h_out_0 / h_out_1` 靶心（`torus_l2 <= 16.0`）时执行 `StdioBus.push_tx(Y)`；
  - **每拍更新严格走 `int8` 环面步长**：`step = layer.forward(h, quantize_step=True)`，`h = torus_add(h, step.to(torch.int32))`（真实整数闭环，绝不用 float 偷偷保驾护航！）；
  - 在每条测试序列的阶段 1 `<listen>` 后额外插入 **1 拍空 `stdin` 停顿拍**，实测停顿漂移 `stall_drift`。
- **同步对照**：用完全同一份 24 条训练轨迹 `(u, v)` 训一个 `ResidualBitPlaneForest`（`max_trees=32, max_depth=5`），跑同一套闭环仿真对比 held-out 正确率。
- **W4 过关条件**：
  - `wavepacket_mpu` 24 条训练序列闭环 `stdout` 准确率 `== 1.0`；
  - `wavepacket_mpu` 8 条未见 held-out 序列闭环 `stdout` 准确率 `>= 7/8`（0.875，并如实记录是否达到 8/8 = 1.0）；
  - 全部停顿拍最大漂移 `max_stall_drift == 0.0`；
  - 如实报告与 `ResidualBitPlaneForest` 的正面对比结果。

---

## 3. Act Mode 执行步骤（严格按序，共 5 条命令）

1. **本地编辑**：
   - 新建 `F:\Penrose\penrose_v2\wavepacket_mpu.py`；
   - 更新 `F:\Penrose\test_remote.py` 加入 `--stage 5` 与 `_exp_5`。
2. **本地门禁自检**（纯静态 AST，不跑 torch）：
   ```powershell
   python audit_integrity_gate.py
   ```
   必须看到 `[AUDIT-GATE PASS]` 才能继续。
3. **推送同步到远端 A100**：
   ```powershell
   python remote_bridge.py push
   ```
4. **远端 A100 单次执行 Stage 5**：
   ```powershell
   python remote_bridge.py exec "python test_remote.py --stage 5"
   ```
   *(若退出码为 1 表示某些断言未通过，严禁重跑或改代码，继续执行第 5 步把真实报告拉回来！)*
5. **拉回完整 JSON 报告并读取汇报**：
   ```powershell
   python remote_bridge.py pull workspace/experiment_log/v2_stage5/report.json
   ```
   然后用 `read_files` 读取 `F:\Penrose\workspace\experiment_log\v2_stage5\report.json`，将 W1–W4 全部原始数字（含扩散消融、int8 量化误差、与旧 `BitplaneForest` 的对比及任何未通过项）**原样、完整、零修饰**汇报给用户，**立刻结束回合**，等待用户切回 Plan Mode 做诊断与下一步决策。

---

这份清单已经把所有数学细节、边界陷阱、零作弊约束和执行动作全部钉死。你可以直接确认并 **toggle to Act mode** 开始执行。