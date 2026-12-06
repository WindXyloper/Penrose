#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2 支柱 5 —— 环面相干波包层（Wavepacket Layer）
=========================================================
唯一统一基元（零缝合，全宇宙只有这一种原子）：

    ψ_m(h) = E_{m,η}(h) · exp(i·(2π/256)·⟨ω_m, h − c_m⟩)

    Q_m(h) = Σ_d κ^{axis}_{m,d} · sin²((π/256)(h_d − c_{m,d}))
           + Σ_r κ^{obl}_{m,r} · sin²((π/256)⟨a_{m,r}, h − c_m⟩)

    E_{m,η}(h) = ( clamp(exp(−Q_m(h)) − η, min=0) / (1 − η) )²

* 波态（宏观连续场）= κ ≡ 0 的纯载波原子，天然零吉布斯振铃；
* 粒态（孤立靶心/硬件特例）= ω ≡ 0 的纯包络原子，支持尺度由 κ 自定，远处严格真空；
* 二者仍是同一公式 ψ_m，故「波粒二象」不需要任何缝合。

铁律：
  1. 零激活函数：非负约束统一 `torch.clamp(..., min=0.0)`，包络严格用乘法平方；
  2. 零计数/频次：一切训练入口先经 `canonicalize_unique_samples` 去重 + 字典序排序，
     打乱顺序、重复复制 100 次得到的参数逐 bit 完全一致；
  3. 环面严格周期：`snap_to_torus_lattice` 把 ω/a 整格化后，h → h + 256z 的误差严格为 0；
  4. 推理只用 (u, v)：`forward` 只读闭式谱载荷 `weights`，训练期账本可一键剥离。

模块边界（v2.2.2 结构整理）：
  * 本模块 —— 唯一基元的前向 / 持久化 / 样本规范化（`TorusWavepacketLayer`）；
  * `wavepacket_trainer.py` —— 反向扩散重整化结晶训练器；
  * `wavepacket_algebra.py` —— 合并 / 增量 / 擦除三律代数算子。
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

TWO_PI_OVER_MOD = 2.0 * math.pi / 256.0
PI_OVER_MOD = math.pi / 256.0
_TINY = 1e-12
# 族守卫（几何定律，零超参）：低维门控的语义是「切出一**族**（≥2 个样本）共享同一坐标的
# 样本」。目标权重 / 切片权重的有效支撑 N_eff = (Σw)²/Σw² 低于阈值即说明「残差由单个孤立点
# 主导」，那是 0 维粒态，必须交给 σ ≤ 8 的全维有界粒子；用低维无界细管去抠单点只会伪造出
# 「训练集上像粒子、远场到处泄漏」的假粒子（W2 的 6 根 3 自由度细管）。
_MIN_GATE_SUPPORT = 2.0
_MIN_SLICE_SUPPORT = 1.5


def canonicalize_unique_samples(
    u: torch.Tensor,
    v: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    规范化去重：按 int8 行字节串归组，同坐标 v 取算术平均，再按字典序升序输出。

    完全重复样本的均值恒等于自身 ⇒ 严格无频次偏差；字典序排序 ⇒ 与输入排列顺序无关。
    返回 (u_unique: int8 [N_u, D], v_unique: float64 [N_u, D])，设备同输入 `u`。
    """
    u_i8 = u.to(torch.int8)
    v64 = v.to(torch.float64)
    if u_i8.dim() == 1:
        u_i8 = u_i8.unsqueeze(0)
    if v64.dim() == 1:
        v64 = v64.unsqueeze(0)
    device = u_i8.device
    host_u = u_i8.detach().to("cpu").contiguous()
    host_v = v64.detach().to("cpu").contiguous()
    groups: Dict[bytes, Dict[bytes, torch.Tensor]] = {}
    for row in range(int(host_u.shape[0])):
        u_key = host_u[row].numpy().tobytes()
        v_row = host_v[row]
        slot = groups.setdefault(u_key, {})
        v_key = v_row.numpy().tobytes()
        prev = slot.get(v_key)
        if prev is None:
            slot[v_key] = v_row
        else:
            # 同一 u 下已有逐 bit 相同的 v：保持原值（严格幂等，绝不因重复次数改变结果）
            slot[v_key] = prev
    if not groups:
        return (
            torch.zeros((0, int(host_u.shape[1])), dtype=torch.int8, device=device),
            torch.zeros((0, int(host_v.shape[1])), dtype=torch.float64, device=device),
        )
    v_rows: List[torch.Tensor] = []
    for u_key in sorted(groups.keys()):
        slot = groups[u_key]
        # 关键修正：先对 (u,v) 完全重复对去重，再只对"互异 v"按字节序取均值。
        # 否则 100× 复制同一行会让 float64 求和顺序变化 → 均值末位 ULP 漂移 → VarPro 放大成 1e-10 参数漂移。
        v_keys = sorted(slot.keys())
        stacked = torch.stack([slot[k] for k in v_keys], dim=0)
        v_rows.append(stacked.mean(dim=0) if len(v_keys) > 1 else stacked[0])
    # 用字典 key 反查首个匹配行（保持与 key 完全一致）
    first_row: Dict[bytes, torch.Tensor] = {}
    for row in range(int(host_u.shape[0])):
        first_row.setdefault(host_u[row].numpy().tobytes(), host_u[row])
    u_rows = [first_row[u_key] for u_key in sorted(groups.keys())]
    return torch.stack(u_rows, dim=0).to(device), torch.stack(v_rows, dim=0).to(device)


class TorusWavepacketLayer:
    """
    环面相干波包层：M 颗统一基元 ψ_m 的纯线性叠加（内部 float64）。

    `weights` 为闭式谱载荷 W* ∈ R^{2M×D}：前 M 列为 cos 通道、后 M 列为 sin 通道。
    """

    def __init__(
        self,
        dim: int,
        num_oblique: int = 2,
        eta: float = 0.0,
        ridge: float = 1e-6,
        device: str = "cpu",
    ) -> None:
        self.dim = int(dim)
        self.num_oblique = int(max(0, num_oblique))
        self.eta = float(eta)
        self.ridge = float(ridge)
        self.device = torch.device(device)
        self.centers = torch.zeros((0, self.dim), dtype=torch.float64, device=self.device)
        self.omega = torch.zeros((0, self.dim), dtype=torch.float64, device=self.device)
        self.kappa_axis = torch.zeros((0, self.dim), dtype=torch.float64, device=self.device)
        self.oblique_a = torch.zeros(
            (0, self.num_oblique, self.dim), dtype=torch.float64, device=self.device
        )
        self.kappa_obl = torch.zeros(
            (0, self.num_oblique), dtype=torch.float64, device=self.device
        )
        self.weights = torch.zeros((0, self.dim), dtype=torch.float64, device=self.device)
        self.ref_u: Optional[torch.Tensor] = None
        self.ref_v: Optional[torch.Tensor] = None
        self.gram_inv_phi_t: Optional[torch.Tensor] = None
        # 结构性支撑掩码（4 个稀疏张量，全部在 append_packet 时按「孕育时的支撑集」冻结）：
        #   kappa_mask     —— 只有初始化即 κ_axis>0 的维可继续生长（纯载波 κ≡0 永不长出包络，
        #                     否则一颗全局谐波会被 Adam 压扁成过拟合的局域粒子，泛化崩塌）；
        #   omega_mask     —— 只有孕育时选中的共振维可微调频率（杜绝噪声维长出假频率）；
        #   oblique_mask   —— 只有孕育时选中的斜向子空间维可微调方向；
        #   kappa_obl_mask —— 只有孕育时已激活的斜向槽可长出/衰减 κ_obl。
        self.kappa_mask = torch.zeros((0, self.dim), dtype=torch.float64, device=self.device)
        self.omega_mask = torch.zeros((0, self.dim), dtype=torch.float64, device=self.device)
        self.oblique_mask = torch.zeros(
            (0, self.num_oblique, self.dim), dtype=torch.float64, device=self.device
        )
        self.kappa_obl_mask = torch.zeros(
            (0, self.num_oblique), dtype=torch.float64, device=self.device
        )
        # 几何门控标记（Round-8）：该行的 κ 若由 `_geometric_kappa` / `_oblique_geometric_kappa`
        # 闭式标定（即「最近异值层级必须严格进入真空」这条几何定律的唯一解），则它的
        # center / κ 是**结构常数**而非自由参数：σ>0 的高斯扩散精调必须把它们当 0 维粒子一样
        # 冻死。理由与 Round-6 冻结 Dirac 峰逐字同源——σ=16 的平滑会让 Adam 把 κ 从 9.7 一路压到
        # 0.84（Round-7 的 P4）、把中心从 96 推离到 90.44，层级门于是化成跨层串扰的泥浆，
        # 「门控∧载波」二元组再也凑不出分段常量，模型只能靠 ridge(h₀+h₂) 这类高维巧合补洞，
        # 在唯一未见的对称点 (a,b)=(2,3) 上捅出 56.96 的窟窿。
        # 软斜向带（数据回归斜率 `_oblique_kappa_estimate` / `k_focus`）不属于几何定律，不受影响。
        self.geometric_gate = torch.zeros((0,), dtype=torch.bool, device=self.device)

    # ------------------------------------------------------------------ 结构
    def __len__(self) -> int:
        return int(self.centers.shape[0])

    @property
    def num_packets(self) -> int:
        return int(self.centers.shape[0])

    def append_packet(
        self,
        center: torch.Tensor,
        omega: torch.Tensor,
        kappa_axis: torch.Tensor,
        oblique_a: torch.Tensor,
        kappa_obl: torch.Tensor,
        geometric_gate: bool = False,
    ) -> None:
        """追加一颗统一基元（波态/粒态/混合态共用同一条入口）。

        `geometric_gate=True` 表示该行的 κ 是几何闭式标定值（层级间距定律的唯一解），
        其 center / κ 在 VarPro 里冻死（见 `__init__` 里的推导）。
        """
        center = center.to(torch.float64).reshape(1, self.dim)
        omega = omega.to(torch.float64).reshape(1, self.dim)
        kappa_axis = kappa_axis.to(torch.float64).reshape(1, self.dim)
        oblique_a = oblique_a.to(torch.float64).reshape(1, self.num_oblique, self.dim)
        kappa_obl = kappa_obl.to(torch.float64).reshape(1, self.num_oblique)
        self.centers = torch.cat([self.centers, center], dim=0)
        self.omega = torch.cat([self.omega, omega], dim=0)
        self.kappa_axis = torch.cat([self.kappa_axis, kappa_axis], dim=0)
        self.oblique_a = torch.cat([self.oblique_a, oblique_a], dim=0)
        self.kappa_obl = torch.cat([self.kappa_obl, kappa_obl], dim=0)
        # 支撑集在孕育瞬间冻结：κ_axis 只在「初始即非零」的维上可生长（纯载波 κ≡0 永不变形），
        # ω / oblique_a / κ_obl 同理各按自身孕育时的非零支撑冻结，彻底杜绝噪声维污染。
        self.kappa_mask = torch.cat(
            [self.kappa_mask, (self.kappa_axis[-1:].clamp(min=0.0) > 0.0).to(torch.float64)],
            dim=0,
        )
        self.omega_mask = torch.cat(
            [self.omega_mask, (self.omega[-1:].abs() > 0.0).to(torch.float64)], dim=0
        )
        self.oblique_mask = torch.cat(
            [self.oblique_mask, (self.oblique_a[-1:].abs() > 0.0).to(torch.float64)], dim=0
        )
        self.kappa_obl_mask = torch.cat(
            [
                self.kappa_obl_mask,
                (self.kappa_obl[-1:].clamp(min=0.0) > 0.0).to(torch.float64),
            ],
            dim=0,
        )
        # 几何门控标记与参数行同步增长（只增不减，试算回滚见 `_closed_form_scores`）。
        self.geometric_gate = torch.cat(
            [
                self.geometric_gate,
                torch.tensor(
                    [bool(geometric_gate)], dtype=torch.bool, device=self.device
                ),
            ],
            dim=0,
        )
        self.weights = torch.zeros(
            (2 * self.num_packets, self.dim), dtype=torch.float64, device=self.device
        )

    def _params(self) -> List[torch.Tensor]:
        return [self.centers, self.omega, self.kappa_axis, self.oblique_a, self.kappa_obl]

    def snapshot_params(self) -> List[torch.Tensor]:
        return [p.detach().clone() for p in self._params()]

    def load_params(self, state: Sequence[torch.Tensor]) -> None:
        with torch.no_grad():
            for target, source in zip(self._params(), state):
                target.copy_(source.to(target.dtype).to(target.device))

    def packet_kappa_total(self) -> torch.Tensor:
        """每颗波包的局域强度总和 Σκ_axis + Σκ_obl，用于识别“局域粒子”。"""
        if self.num_packets == 0:
            return torch.zeros((0,), dtype=torch.float64, device=self.device)
        return self.kappa_axis.clamp(min=0.0).sum(dim=-1) + self.kappa_obl.clamp(min=0.0).sum(
            dim=-1
        )

    # ------------------------------------------------------------------ 前向
    def features(
        self,
        h: torch.Tensor,
        eta: Optional[float] = None,
        packet_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Φ(h) ∈ R^{B×2M}（float64）；`packet_mask` 为 bool [M]，仅保留被选中的波包列。"""
        h64 = h.to(dtype=torch.float64, device=self.device)
        if h64.dim() == 1:
            h64 = h64.unsqueeze(0)
        batch = int(h64.shape[0])
        if self.num_packets == 0:
            return torch.zeros((batch, 0), dtype=torch.float64, device=self.device)
        diff = h64.unsqueeze(1) - self.centers.unsqueeze(0)  # [B, M, D]
        k_axis = self.kappa_axis.clamp(min=0.0)
        q_axis = (k_axis.unsqueeze(0) * torch.sin(PI_OVER_MOD * diff).pow(2)).sum(dim=-1)
        q_obl = torch.zeros_like(q_axis)
        if self.num_oblique > 0:
            obl_proj = torch.einsum("bmd,mrd->bmr", diff, self.oblique_a)
            k_obl = self.kappa_obl.clamp(min=0.0)
            q_obl = (k_obl.unsqueeze(0) * torch.sin(PI_OVER_MOD * obl_proj).pow(2)).sum(dim=-1)
        q = q_axis + q_obl
        eta_val = float(self.eta if eta is None else eta)
        denom = max(1.0 - eta_val, _TINY)
        env_raw = torch.clamp(torch.exp(-q) - eta_val, min=0.0) / denom
        env = env_raw * env_raw  # 严格平方，零激活函数
        phase = TWO_PI_OVER_MOD * (diff * self.omega.unsqueeze(0)).sum(dim=-1)
        real = env * torch.cos(phase)
        imag = env * torch.sin(phase)
        if packet_mask is not None:
            mask = packet_mask.to(torch.float64).reshape(1, -1)
            real = real * mask
            imag = imag * mask
        return torch.cat([real, imag], dim=-1)
    def forward(
        self,
        h: torch.Tensor,
        quantize_step: bool = False,
        eta: Optional[float] = None,
    ) -> torch.Tensor:
        """Δh = Φ(h) W*，返回 float64 [B, D]；`quantize_step` 走 int8 环面步长口径。"""
        h_t = h.unsqueeze(0) if h.dim() == 1 else h
        if self.num_packets == 0:
            delta = torch.zeros(
                (int(h_t.shape[0]), self.dim), dtype=torch.float64, device=self.device
            )
        else:
            delta = self.features(h, eta=eta) @ self.weights
        if quantize_step:
            return torch.clamp(torch.round(delta), min=-127.0, max=127.0)
        return delta

    def field_step(
        self,
        h: torch.Tensor,
        quantize_v: bool = True,
        eta: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        统一向量场后端协议（v2.2）：返回 (Δh float32 [B,D], has_hit bool [B])。

        `has_hit` 是**纯几何真空判据**：real² + imag² = E²，故任一包络 E_{m,η}(h) > 0
        必然使 cos/sin 两通道中至少一个非零 ⇒ `phi.abs().max(-1) > 0` 严格等价于
        「状态点落在某颗波包的有界支撑内」。于是
          * 落在全体波包的 η 真空区  ⇒ has_hit=False ⇒ 引擎自动 VACUUM_RESET；
          * 落在 `<listen>` 不动点（有包络但 W* 给出零位移）⇒ has_hit=True 且 Δh=0
            ⇒ 引擎自动 IDLE_WFI 并以 0 漂移停拍。
        真真空与不动点从此在硬件层面严格可分：零启发式阈值、零频次、零计数。
        """
        h_t = h.unsqueeze(0) if h.dim() == 1 else h
        batch = int(h_t.shape[0])
        if self.num_packets == 0:
            return (
                torch.zeros((batch, self.dim), dtype=torch.float32, device=self.device),
                torch.zeros((batch,), dtype=torch.bool, device=self.device),
            )
        phi = self.features(h_t, eta=eta)
        has_hit = phi.abs().max(dim=-1).values > 0.0
        delta = phi @ self.weights
        if quantize_v:
            delta = torch.clamp(torch.round(delta), min=-127.0, max=127.0)
        return delta.to(torch.float32), has_hit

    # ------------------------------------------------------------------ 存盘
    def to_dict(self, include_ledger: bool = True) -> Dict[str, object]:
        """导出波包层（参数 + 结构掩码 + 可选训练账本），全部 CPU 张量。"""
        payload: Dict[str, object] = {
            "format": "penrose_wavepacket_layer/1",
            "dim": int(self.dim),
            "num_oblique": int(self.num_oblique),
            "eta": float(self.eta),
            "ridge": float(self.ridge),
            "centers": self.centers.detach().cpu(),
            "omega": self.omega.detach().cpu(),
            "kappa_axis": self.kappa_axis.detach().cpu(),
            "oblique_a": self.oblique_a.detach().cpu(),
            "kappa_obl": self.kappa_obl.detach().cpu(),
            "weights": self.weights.detach().cpu(),
            "kappa_mask": self.kappa_mask.detach().cpu(),
            "omega_mask": self.omega_mask.detach().cpu(),
            "oblique_mask": self.oblique_mask.detach().cpu(),
            "kappa_obl_mask": self.kappa_obl_mask.detach().cpu(),
            "geometric_gate": self.geometric_gate.detach().cpu(),
        }
        if include_ledger:
            payload["ref_u"] = None if self.ref_u is None else self.ref_u.detach().cpu()
            payload["ref_v"] = None if self.ref_v is None else self.ref_v.detach().cpu()
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, object], device: str = "cpu") -> "TorusWavepacketLayer":
        """从 `to_dict()` 载荷逐 bit 还原波包层。"""
        layer = cls(
            int(payload["dim"]),
            num_oblique=int(payload["num_oblique"]),
            eta=float(payload["eta"]),
            ridge=float(payload["ridge"]),
            device=str(device),
        )
        for name, dtype in (
            ("centers", torch.float64),
            ("omega", torch.float64),
            ("kappa_axis", torch.float64),
            ("oblique_a", torch.float64),
            ("kappa_obl", torch.float64),
            ("weights", torch.float64),
            ("kappa_mask", torch.float64),
            ("omega_mask", torch.float64),
            ("oblique_mask", torch.float64),
            ("kappa_obl_mask", torch.float64),
            ("geometric_gate", torch.bool),
        ):
            value = payload.get(name)
            if value is None:
                continue
            setattr(layer, name, value.to(dtype).to(layer.device))
        ref_u = payload.get("ref_u")
        ref_v = payload.get("ref_v")
        layer.ref_u = None if ref_u is None else ref_u.to(torch.int8).to(layer.device)
        layer.ref_v = None if ref_v is None else ref_v.to(torch.float64).to(layer.device)
        return layer

    def save(self, path: str, include_ledger: bool = True) -> str:
        torch.save(self.to_dict(include_ledger=include_ledger), path)
        return path

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "TorusWavepacketLayer":
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # torch < 2.0
            payload = torch.load(path, map_location="cpu")
        return cls.from_dict(payload, device=device)

    def strip_training_ledger(self) -> "TorusWavepacketLayer":
        """剥离训练/合并账本，推理期 100% 回归纯闭式谱载荷 `weights`。"""
        self.ref_u = None
        self.ref_v = None
        self.gram_inv_phi_t = None
        return self

    def _bounded_support_mask(self, kappa_thresh: float = 1e-3) -> torch.Tensor:
        """
        严格有界支撑判据：**每一维都必须 κ_axis > 阈值**，否则沿该维包络恒为 1、无限铺开。

        原判据 `Σκ > 阈值` 会把「只在一根轴上聚焦」的波包误判为局域粒子：
        它在其余 D-1 维上支撑无界，宏观幅值会泄漏到任意远处的真空探针，
        使 W2 的「真真空严格 0」断言必然失败。
        """
        if self.num_packets == 0:
            return torch.zeros((0,), dtype=torch.bool, device=self.device)
        return (self.kappa_axis.clamp(min=0.0) > float(kappa_thresh)).all(dim=-1)

    def localized_forward(
        self,
        h: torch.Tensor,
        kappa_thresh: float = 1e-3,
        eta: Optional[float] = None,
    ) -> torch.Tensor:
        """只累加**严格有界支撑**粒子波包的贡献，用于真真空零尾噪验证。"""
        mask = self._bounded_support_mask(kappa_thresh)
        h_t = h.unsqueeze(0) if h.dim() == 1 else h
        if self.num_packets == 0 or not bool(mask.any()):
            return torch.zeros(
                (int(h_t.shape[0]), self.dim), dtype=torch.float64, device=self.device
            )
        phi = self.features(h, eta=eta, packet_mask=mask)
        return phi @ self.weights

    def effective_coupling(self, h_query: torch.Tensor) -> torch.Tensor:
        """等效稠密关联矩阵行向量 A = Φ(h)(ΦᵀΦ + λI)^{-1}Φᵀ，满足 A @ v_unique ≡ forward(h)。"""
        if self.gram_inv_phi_t is None:
            raise RuntimeError("必须先调用 solve_closed_form 才能取得等效关联矩阵。")
        return self.features(h_query) @ self.gram_inv_phi_t

    # ------------------------------------------------------------------ 闭式解
    def solve_closed_form(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        eta: Optional[float] = None,
        ridge: Optional[float] = None,
    ) -> torch.Tensor:
        """归一化最小能量闭式解 W* = (ΦᵀΦ/scale + λI)^{-1} Φᵀv/scale，返回训练残差。"""
        u_u, v_u = canonicalize_unique_samples(u, v)
        u_u = u_u.to(self.device)
        v_u = v_u.to(self.device)
        lam = float(self.ridge if ridge is None else ridge)
        if self.num_packets == 0:
            self.weights = torch.zeros((0, self.dim), dtype=torch.float64, device=self.device)
            self.ref_u = u_u.detach()
            self.ref_v = v_u.detach()
            self.gram_inv_phi_t = torch.zeros(
                (0, int(u_u.shape[0])), dtype=torch.float64, device=self.device
            )
            return v_u.clone()
        phi = self.features(u_u, eta=eta)
        scale = float(max(1, int(u_u.shape[0])))
        eye = torch.eye(2 * self.num_packets, dtype=torch.float64, device=self.device)
        gram = (phi.t() @ phi) / scale + lam * eye
        rhs = (phi.t() @ v_u) / scale
        weights = torch.linalg.solve(gram, rhs)
        self.weights = weights.detach()
        self.ref_u = u_u.detach()
        self.ref_v = v_u.detach()
        self.gram_inv_phi_t = torch.linalg.solve(gram, phi.t() / scale).detach()
        return v_u - phi @ weights

    # ------------------------------------------------------------------ 结晶
    def snap_to_torus_lattice(
        self,
        thresh_omega: float = 0.25,
        thresh_a: float = 0.25,
        thresh_kappa: float = 1e-3,
    ) -> None:
        """格点结晶收口：ω/a 整格化、κ 阈值化，保证 h → h + 256z 严格零误差。"""
        if self.num_packets == 0:
            return
        with torch.no_grad():
            self.omega = torch.where(
                self.omega.abs() < float(thresh_omega),
                torch.zeros_like(self.omega),
                torch.round(self.omega),
            )
            self.oblique_a = torch.where(
                self.oblique_a.abs() < float(thresh_a),
                torch.zeros_like(self.oblique_a),
                torch.round(self.oblique_a),
            )
            self.kappa_axis = torch.where(
                self.kappa_axis.clamp(min=0.0) < float(thresh_kappa),
                torch.zeros_like(self.kappa_axis),
                self.kappa_axis.clamp(min=0.0),
            )
            self.kappa_obl = torch.where(
                self.kappa_obl.clamp(min=0.0) < float(thresh_kappa),
                torch.zeros_like(self.kappa_obl),
                self.kappa_obl.clamp(min=0.0),
            )
            dead = self.oblique_a.abs().sum(dim=-1) <= 0.0  # [M, R]
            self.kappa_obl = torch.where(dead, torch.zeros_like(self.kappa_obl), self.kappa_obl)

    def summary(self) -> Dict[str, object]:
        return {
            "dim": self.dim,
            "num_packets": self.num_packets,
            "num_oblique": self.num_oblique,
            "eta": self.eta,
            "ridge": self.ridge,
            "omega_nonzero": int((self.omega != 0).sum().item()) if self.num_packets else 0,
            # 与 localized_forward 使用**完全同一判据**（全维 κ_axis > 阈值），
            # 杜绝「宽口径数粒子、窄口径算真空」的宽进严出不一致。
            "localized_packets": int(self._bounded_support_mask(1e-3).sum().item())
            if self.num_packets
            else 0,
            "focused_packets": int((self.packet_kappa_total() > 1e-3).sum().item())
            if self.num_packets
            else 0,
            # 几何门控行数（κ 由层级间距定律闭式标定、center/κ 在 VarPro 里冻死的行）。
            "geometric_gate_packets": int(self.geometric_gate.sum().item())
            if self.num_packets
            else 0,
        }
