#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2 支柱 5 —— 环面相干波包与反向扩散结晶（Wavepacket MPU）
=====================================================================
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
        h64 = h.to(torch.float64)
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
class DiffusionWavepacketTrainer:
    """
    反向扩散重整化训练器：多尺度退火（σ 从粗到细）+ 残差驱动孕育 + VarPro 可微精调 + 格点结晶。

    * 孕育完全确定性（残差投影打分，无随机猜测、无计数、无样本重复加权）；
    * 每颗新波包都在**当前扩散水平**的一步闭式 VarPro 误差下与全体候选公平竞争；
    * σ = 0 收口时执行 `snap_to_torus_lattice`，此后 h → h + 256z 严格零误差。
    """

    def __init__(
        self,
        dim: int,
        device: str = "cuda",
        max_packets: int = 24,
        num_oblique: int = 2,
        sigma_schedule: Sequence[float] = (40.0, 20.0, 10.0, 4.0, 0.0),
        eta_final: float = 0.05,
        ridge: float = 1e-6,
        mc_pairs: int = 4,
        varpro_steps: int = 40,
        lr: float = 0.08,
        l1_omega: float = 2e-3,
        l1_a: float = 2e-3,
        l1_kappa: float = 1e-4,
        grid_reg: float = 5e-3,
        stop_rel_err: float = 1e-3,
        rel_improve: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.dim = int(dim)
        self.device = torch.device(device)
        self.max_packets = int(max_packets)
        self.num_oblique = int(num_oblique)
        self.sigma_schedule = tuple(float(s) for s in sigma_schedule) or (0.0,)
        self.eta_final = float(eta_final)
        self.ridge = float(ridge)
        self.mc_pairs = int(mc_pairs)
        self.varpro_steps = int(varpro_steps)
        self.lr = float(lr)
        self.l1_omega = float(l1_omega)
        self.l1_a = float(l1_a)
        self.l1_kappa = float(l1_kappa)
        self.grid_reg = float(grid_reg)
        self.stop_rel_err = float(stop_rel_err)
        self.rel_improve = float(rel_improve)
        self.seed = int(seed)
        # 活跃维（fit 时从去重样本几何确定，零计数/零频次）：恒定的死维不参与扩散噪声、
        # 不长出 κ，避免 W4 这类「16 维里只有 5 维有信息」的场景被 11 个空维噪声淹没。
        self._active_dims: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ 工具
    @staticmethod
    def _rel_err(target: torch.Tensor, resid: torch.Tensor) -> float:
        denom = max(float(target.norm().item()), 1e-9)
        return float(resid.norm().item() / denom)

    def _stage_cap(self, used: int, stage_idx: int) -> int:
        remaining = max(0, self.max_packets - int(used))
        stages_left = max(1, len(self.sigma_schedule) - int(stage_idx))
        return int(max(1, math.ceil(remaining / float(stages_left))))

    # ------------------------------------------------------------------ 主流程
    def fit(
        self, u: torch.Tensor, v: torch.Tensor
    ) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        """训练入口：返回 (结晶后的波包层, 审计字典)。全程只消费去重后的 (u_u, v_u)。"""
        clock = time
        started = clock.time()
        u_u, v_u = canonicalize_unique_samples(u, v)
        u_u = u_u.to(self.device)
        v_u = v_u.to(self.device)
        if int(u_u.shape[0]) > 0:
            u64_probe = u_u.to(torch.float64)
            self._active_dims = u64_probe.max(dim=0).values > u64_probe.min(dim=0).values
        else:
            self._active_dims = torch.zeros(self.dim, dtype=torch.bool, device=self.device)
        layer = TorusWavepacketLayer(
            self.dim,
            num_oblique=self.num_oblique,
            eta=0.0,
            ridge=self.ridge,
            device=str(self.device),
        )
        history: List[Dict[str, object]] = []
        if v_u.numel() and float(v_u.mean(dim=0).norm().item()) > 1e-6:
            layer.append_packet(
                center=torch.zeros(self.dim, dtype=torch.float64, device=self.device),
                omega=torch.zeros(self.dim, dtype=torch.float64, device=self.device),
                kappa_axis=torch.zeros(self.dim, dtype=torch.float64, device=self.device),
                oblique_a=torch.zeros(
                    (self.num_oblique, self.dim), dtype=torch.float64, device=self.device
                ),
                kappa_obl=torch.zeros(
                    (self.num_oblique,), dtype=torch.float64, device=self.device
                ),
            )
            layer.solve_closed_form(u_u, v_u, eta=0.0)

        for stage_idx, sigma in enumerate(self.sigma_schedule):
            stage_start = clock.time()
            # η 真空截断与几何 κ 必须**成对**：κ_d = −ln(η_final)/Δ_d 只有在前向里也用同一个 η
            # 截断，才真正保证「邻近层级严格归零、本层级严格为 1」。若前几阶段取 η=0，包络残留的
            # η 长尾会被闭式权重原样吸收 ⇒ 学到的是**平滑插值**而非**分段常量**，量化后每拍漂
            # 13~16 格（W4 的 max_stall_drift=16、0/24 的直接来源）。
            eta_ref = float(self.eta_final)
            cap = self._stage_cap(len(layer), stage_idx)
            grown = 0
            while grown < cap and len(layer) < self.max_packets:
                resid = layer.solve_closed_form(u_u, v_u, eta=eta_ref)
                if self._rel_err(v_u, resid) <= self.stop_rel_err:
                    break
                cand = self._propose_best_packet(
                    layer, u_u, v_u, float(sigma), grown, eta=eta_ref
                )
                if cand is None:
                    break
                layer.append_packet(**cand)
                grown += 1
            layer.solve_closed_form(u_u, v_u, eta=eta_ref)
            refine = (
                self._refine_varpro(layer, u_u, v_u, float(sigma), stage_idx)
                if len(layer) > 0
                else {}
            )
            resid = layer.solve_closed_form(u_u, v_u, eta=eta_ref)
            history.append(
                {
                    "stage": int(stage_idx),
                    "sigma": float(sigma),
                    "packets": int(len(layer)),
                    "grown": int(grown),
                    "clean_rel_err": self._rel_err(v_u, resid),
                    "varpro": refine,
                    "wall_seconds": round(clock.time() - stage_start, 3),
                }
            )

        layer.snap_to_torus_lattice()
        layer.eta = self.eta_final
        resid = layer.solve_closed_form(u_u, v_u, eta=self.eta_final)
        audit: Dict[str, object] = {
            "dim": self.dim,
            "unique_samples": int(u_u.shape[0]),
            "packets": int(len(layer)),
            "final_eta": self.eta_final,
            "final_clean_rel_err": self._rel_err(v_u, resid),
            "stages": history,
            "wall_seconds": round(clock.time() - started, 3),
            "hyper": {
                "max_packets": self.max_packets,
                "sigma_schedule": [float(s) for s in self.sigma_schedule],
                "mc_pairs": self.mc_pairs,
                "varpro_steps": self.varpro_steps,
                "lr": self.lr,
                "ridge": self.ridge,
                "stop_rel_err": self.stop_rel_err,
            },
            "layer": layer.summary(),
        }
        return layer, audit
    # ------------------------------------------------------------------ 扩散噪声
    def _diffused_batch(
        self, u_u: torch.Tensor, v_u: torch.Tensor, sigma: float, tag: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """确定性对偶噪声批次：一次性生成 [S·N, D] 噪声坐标与配对目标（σ=0 时退回清洁集）。

        噪声只在**活跃维**（样本间非常量）上施加：死维上施加噪声等价于把纯噪声灌进没有任何
        信号可学的维度，会让闭式解把随机波动拟合进参数。对偶采样 (+ε, −ε) 保证一阶矩严格为零。
        """
        n = int(u_u.shape[0])
        if sigma <= 0.0 or self.mc_pairs <= 0:
            return u_u, v_u
        gen = torch.Generator(device=u_u.device)
        gen.manual_seed(self.seed * 7919 + int(round(float(sigma) * 1000.0)) + int(tag))
        eps = torch.randn(
            (self.mc_pairs, n, self.dim), generator=gen, dtype=torch.float64, device=u_u.device
        ) * float(sigma)
        if self._active_dims is not None:
            eps = eps * self._active_dims.to(torch.float64).reshape(1, 1, self.dim)
        base = u_u.unsqueeze(0)
        noisy = torch.cat([base + eps, base - eps], dim=0).reshape(-1, self.dim)
        return noisy, v_u.repeat(2 * self.mc_pairs, 1)

    # ------------------------------------------------------------------ 候选孕育
    def _propose_best_packet(
        self,
        layer: TorusWavepacketLayer,
        u_u: torch.Tensor,
        v_u: torch.Tensor,
        sigma: float,
        tag: int,
        eta: float = 0.0,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """残差驱动孕育（两级尺子 + 共线性拒绝）：

        * 第一级（波态/斜向/门控，候选 A/B/C）：判据是 Sherman–Morrison 精确闭式 **LOOCV**
          （留一法泛化误差），且**必须在去重清洁集 `(u_u, v_u)` 上评估**：扩散批 `u_b` 是
          同一行拷贝 2·mc_pairs 份，杠杆被虚高 8 倍、`1−h_ii` 下界 1e-3 又会把 $Nλ<10^{-3}$
          的假增益当成真改进（W2 第一版根因）。只有能把「未见点」误差降下来的统一规律才会
          被选中——宏观连续场必须先解释完，高杠杆的孤立点记忆项在这里天然被放大淘汰；
        * 第二级（粒态，候选 D）：仅当 σ ≤ 8、且第一级已无任何候选能再降 LOOCV、而清洁残差
          仍显著高于 `stop_rel_err` 时，才回落到训练均方误差尺子，用严格有界支撑的结晶粒子
          吃掉「宏观规律解释完后残留的不可压缩特例」；
        * 两级共用 `_is_collinear_last`：新包的 cos/sin 两列若已落在旧列空间内（或整列恒零），
          直接判死——杜绝 W4 里「5/20 波包退化成重复直流列」把有效秩吃光。
        """
        resid = layer.solve_closed_form(u_u, v_u, eta=eta)
        if int(resid.numel()) == 0:
            return None
        base_mse, base_loocv = self._closed_form_scores(layer, u_u, v_u, eta=eta)
        cands, particles = self._candidates(layer, u_u, resid, sigma)

        n_ref = float(max(1, int(u_u.shape[0])))
        base_dof = self._layer_geometric_dof(layer)
        best: Optional[Dict[str, torch.Tensor]] = None
        # 简约先验（MDL / 几何 AICc 口径）：score = LOOCV · (1 + p_geo / N)。
        # 闭式回归的 LOOCV 只惩罚「线性列数」（永远是 2 列），完全看不见**非线性几何支撑**的
        # 复杂度差异：一颗 ω=(0:4, 2:3) 的二维异频交叉波、一颗 κ₃∧κ₄∧ridge(h₀+h₂) 的三维复合包，
        # 与一颗干净的 κ₄∧ω₂ 在 47 个样本上只差 0.1% 就能以「改进」之名截胡（Round-7 的
        # P18/P20/P22 就是这样进驻的），然后在唯一未见的对称点上把目标整整抄反 64。
        # 把非线性自由度按 p_geo/N 记税后：W1（N=512）几乎零阻力，W4（N=47）对三维复合包记
        # 12.8% 的税 ⇒ 「A==B 这种把误差砍掉 90% 的真规则」付得起，「抠 2% 残差的假脊线」自动出局。
        best_score = base_loocv * (1.0 + base_dof / n_ref) * (1.0 - self.rel_improve)
        for cand in cands:
            _mse, loocv = self._closed_form_scores(
                layer, u_u, v_u, extra=cand, eta=eta, check_collinear=True
            )
            score = loocv * (1.0 + (base_dof + self._geometric_dof(cand)) / n_ref)
            if score < best_score:
                best_score = score
                best = cand
        if best is not None:
            return best

        best_mse = base_mse * (1.0 - self.rel_improve)
        for cand in particles:
            mse, _loocv = self._closed_form_scores(
                layer, u_u, v_u, extra=cand, eta=eta, check_collinear=True
            )
            if mse < best_mse:
                best_mse = mse
                best = cand
        return best

    @staticmethod
    def _geometric_dof(cand: Dict[str, object]) -> int:
        """候选的非线性几何自由度 p_geo = ‖ω‖₀ + ‖κ_axis‖₀ + 2·‖a‖₀（零超参 MDL 口径）。

        每一项都是「这条候选在环面上额外点亮了几根整数轴」：一根共振维、一根聚焦层级轴、
        一条斜向带（含两维方向系数 ⇒ 记 2）。闭式回归的线性列数恒为 2，故 LOOCV 本身
        对这张账单完全失明，必须显式记账才能让小样本下的高维巧合输给低维真规律。
        """
        p = int((cand["omega"].abs() > 0.0).sum().item())  # type: ignore[union-attr]
        p += int((cand["kappa_axis"].clamp(min=0.0) > 0.0).sum().item())  # type: ignore[union-attr]
        p += 2 * int((cand["oblique_a"].abs() > 0.0).sum().item())  # type: ignore[union-attr]
        return int(p)

    @staticmethod
    def _layer_geometric_dof(layer: "TorusWavepacketLayer") -> int:
        """已入层波包累计的几何自由度（与 `_geometric_dof` 同一把尺子）。"""
        if layer.num_packets == 0:
            return 0
        p = int((layer.omega.abs() > 0.0).sum().item())
        p += int((layer.kappa_axis.clamp(min=0.0) > 0.0).sum().item())
        p += 2 * int((layer.oblique_a.abs() > 0.0).sum().item())
        return int(p)

    def _is_collinear_last(self, phi: torch.Tensor, num_packets: int) -> bool:
        """检查最后追加的 1 颗波包（cos/sin 两列）是否落在已有列空间内或整列恒零。

        用正规方程 `Φ_oldᵀΦ_old + 1e-12·I` 求投影（CPU/CUDA 双安全，绝不碰
        `torch.linalg.lstsq` 的 rank-deficient 'gels' 路径），剩余能量占比 < 1e-4 即判冗余。
        """
        m = int(num_packets)
        m0 = m - 1
        phi_new = torch.stack([phi[:, m0], phi[:, 2 * m - 1]], dim=1)  # [N, 2]
        norms2 = (phi_new ** 2).sum(dim=0)
        if float(norms2.max().item()) <= _TINY:
            return True
        if m0 <= 0:
            return False
        phi_old = torch.cat([phi[:, :m0], phi[:, m : m + m0]], dim=1)  # [N, 2*m0]
        eye_old = torch.eye(2 * m0, dtype=torch.float64, device=phi.device)
        gram_old = phi_old.t() @ phi_old + _TINY * eye_old
        coef = torch.linalg.solve(gram_old, phi_old.t() @ phi_new)
        orth_norms2 = ((phi_new - phi_old @ coef) ** 2).sum(dim=0)
        max_ratio = 0.0
        for col in range(2):
            n2 = float(norms2[col].item())
            if n2 > _TINY:
                max_ratio = max(max_ratio, float(orth_norms2[col].item()) / n2)
        return max_ratio < 1e-4

    def _closed_form_scores(
        self,
        layer: TorusWavepacketLayer,
        u_b: torch.Tensor,
        v_b: torch.Tensor,
        extra: Optional[Dict[str, torch.Tensor]] = None,
        eta: float = 0.0,
        check_collinear: bool = False,
    ) -> Tuple[float, float]:
        """临时并入一颗候选，返回 (训练 MSE, 精确 LOOCV)，随后原样弹回（纯函数式试算）。

        LOOCV 用岭回归的帽子矩阵闭式恒等式（Sherman–Morrison）：
            H = Φ(ΦᵀΦ/N + λI)⁻¹Φᵀ/N,  h_ii = φ_iᵀ(ΦᵀΦ/N + λI)⁻¹φ_i/N
            LOOCV_MSE = mean_i ( (v_i − v̂_i) / (1 − h_ii) )²
        分母下界必须是 `1e-12` 而不是 `1e-3`：`1−h_ii` 天然量级 ≈ 1 − 2M/N，只在
        近奇异（重复列 / 完全拷贝的扩散批）时才会跌到 1e-3 以下；把它截断在 1e-3
        等于主动放弃惩罚，重复列就会冒充「改进」混进波包层。
        """
        pushed = extra is not None
        if pushed:
            assert extra is not None
            layer.append_packet(**extra)
        try:
            phi = layer.features(u_b, eta=eta)
            if pushed and check_collinear and self._is_collinear_last(phi, layer.num_packets):
                return float("inf"), float("inf")
            scale = float(max(1, int(u_b.shape[0])))
            eye = torch.eye(2 * layer.num_packets, dtype=torch.float64, device=self.device)
            gram = (phi.t() @ phi) / scale + self.ridge * eye
            gram_inv = torch.linalg.inv(gram)
            weights = gram_inv @ ((phi.t() @ v_b) / scale)
            pred = phi @ weights
            resid = v_b - pred
            mse = float((resid ** 2).mean().item())
            lev = ((phi @ gram_inv) * phi).sum(dim=1) / scale
            denom = torch.clamp(1.0 - lev, min=_TINY).unsqueeze(-1)
            loocv = float(((resid / denom) ** 2).mean().item())
            return mse, loocv
        finally:
            if pushed:
                layer.centers = layer.centers[:-1]
                layer.omega = layer.omega[:-1]
                layer.kappa_axis = layer.kappa_axis[:-1]
                layer.oblique_a = layer.oblique_a[:-1]
                layer.kappa_obl = layer.kappa_obl[:-1]
                layer.kappa_mask = layer.kappa_mask[:-1]
                layer.omega_mask = layer.omega_mask[:-1]
                layer.oblique_mask = layer.oblique_mask[:-1]
                layer.kappa_obl_mask = layer.kappa_obl_mask[:-1]
                layer.geometric_gate = layer.geometric_gate[:-1]
                layer.weights = layer.weights[: 2 * layer.num_packets]
    def _oblique_kappa_estimate(
        self,
        u64: torch.Tensor,
        resid_mag: torch.Tensor,
        direction: torch.Tensor,
        center: torch.Tensor,
    ) -> float:
        """从残差自身的指数衰减斜率**闭式**估计斜向包络强度 κ_obl（零超参、零搜索）。

        斜向带模型：ρ(t) = ‖r‖² ∝ exp(−2κ · sin²(π t / 256))，t = ⟨a, h − c⟩。
        只取残差能量高于中位数的脊线点（由数据自身决定，无绝对阈值），对
        y = ln ρ 与 x = sin²(π t/256) 做能量加权最小二乘，斜率 s ⇒ κ = −s/2。
        这样斜向候选一出生就带着「与残差实际带宽一致」的 κ，VarPro 只需微调。
        """
        proj = (u64 - center.reshape(1, -1)) @ direction
        x = torch.sin(PI_OVER_MOD * proj).pow(2)
        rho = resid_mag.clamp(min=0.0)
        pos = rho > 0.0
        if not bool(pos.any()):
            return 1.0
        thr = torch.quantile(rho[pos], 0.5)
        sel = pos & (rho >= thr)
        if int(sel.sum().item()) < 3:
            return 1.0
        xs = x[sel]
        ys = torch.log(rho[sel])
        ws = rho[sel]
        wsum = float(ws.sum().item())
        if wsum <= 0.0:
            return 1.0
        xm = (ws * xs).sum() / wsum
        ym = (ws * ys).sum() / wsum
        vxx = float((ws * (xs - xm) ** 2).sum().item()) / wsum
        vxy = float((ws * (xs - xm) * (ys - ym)).sum().item()) / wsum
        if vxx <= 1e-12:
            return 1.0
        return float(min(max(-0.5 * (vxy / vxx), 1e-3), 4096.0))

    @staticmethod
    def _effective_support(w: torch.Tensor) -> float:
        """权重向量的有效支撑样本数 N_eff = (Σw)² / Σw²（参与率倒数，纯几何，零计数/零频次）。

        一族 k 个等权样本 ⇒ N_eff = k；单个孤立点 ⇒ N_eff = 1。它衡量的是「这段权重到底
        铺在多少个样本上」，与样本重复次数、出现顺序、被枚举的先后完全无关。
        """
        w_pos = w.clamp(min=0.0)
        s1 = float(w_pos.sum().item())
        s2 = float((w_pos * w_pos).sum().item())
        if s2 <= 0.0:
            return 0.0
        return (s1 * s1) / s2

    def _vacuum_env(self, q: torch.Tensor) -> torch.Tensor:
        """与 `TorusWavepacketLayer.features` **逐点同口径**的真空截断包络（已平方）。

        切片权重 `w_slice` 的语义是「这颗门在自己的层级上到底开着多大」，因此它必须就是
        前向里的那个包络 `(clamp(exp(−Q)−η,0)/(1−η))²`，而不是裸的 `exp(−Q)`：后者在
        相邻层级处留着 η 长尾（W4 的 h₄=48/0 对 h₄=96 门恰好各留 ≈0.05），`r_slice`
        于是把邻层残差当成本层残差去拟合，`_effective_support(w_slice)` 也不再等于
        「本层样本数」（层守卫用它的有效支撑判族，长尾会让 1 个孤立点冒充 2 点族）。
        """
        eta = float(self.eta_final)
        denom = max(1.0 - eta, _TINY)
        env = torch.clamp(torch.exp(-q) - eta, min=0.0) / denom
        return env * env

    def _geometric_kappa(
        self,
        u64: torch.Tensor,
        center: torch.Tensor,
        sigma: float,
        dims: Sequence[int],
    ) -> Tuple[torch.Tensor, List[int]]:
        """按数据自身的层级间距闭式给出聚焦强度 κ_d，并筛掉「本尺度下不可分辨」的维。

        对维度 d，取中心 c_d 到**最近异值层级**的环面距离
            Δ_d = min_{i: u_{i,d} ≠ c_d} sin²((π/256)(u_{i,d} − c_d))
        要让包络恰好在最近邻层级处衰减到真空阈值之下，最小聚焦强度是闭式解
            κ_d = −ln(η_final) / Δ_d
        这就是「门控/聚焦」的唯一正确尺度（零超参、零搜索）：W4 的 h_4 层级间距 48
        ⇒ κ≈9.7、符号维间距 32 ⇒ κ≈20.5，而不是原来盲目的 1/sin²(π·σ_eff/256)≈104——
        后者在邻近层级虽仍归零，但在本层级 ±1 格点内就陡变 ~20%，一旦量化的不动点漂 1 格，
        闭环立刻炸开（W4 的 max_stall_drift=1 → 0/24）。

        同时设「扩散解析地板」sin²(π·σ_eff/256)（σ_eff = clamp(σ, 8, 64)）：
          * Δ_d ≥ 地板 ⇒ 该维在本尺度下是**可分辨的离散层级** ⇒ 允许门控/聚焦；
          * Δ_d <  地板 ⇒ 该维在本尺度下是**连续变量**（W2 的 32 维均匀随机坐标 Δ_d≈1e-4），
            根本不存在可切的「层」。此时若仍强行给 κ≫1，得到的就是一根只在 1~3 维上衰减、
            其余 D−3 维无限铺开的「细管」——它在训练集上偶然很像粒子，远场却处处泄漏。
            因此这些维**一律不参与门控/聚焦**，残差只能由全维有界粒子（候选 D）吸收。
        """
        kappa = torch.zeros((self.dim,), dtype=torch.float64, device=self.device)
        eta = max(float(self.eta_final), 1e-3)
        floor = math.sin(PI_OVER_MOD * min(max(float(sigma), 8.0), 64.0)) ** 2
        accepted: List[int] = []
        for d in dims:
            d = int(d)
            col = (u64[:, d] - center[d]).abs()
            dist = torch.sin(PI_OVER_MOD * col).pow(2)
            off = dist[col > 0.0]
            if int(off.numel()) <= 0:
                continue
            delta = float(off.min().item())
            if delta < floor:
                continue
            kappa[d] = -math.log(eta) / delta
            accepted.append(d)
        return kappa, accepted

    def _oblique_geometric_kappa(
        self,
        u64: torch.Tensor,
        direction: torch.Tensor,
        center: torch.Tensor,
        sigma: float,
    ) -> Optional[float]:
        """斜向带强度的几何闭式标定：与 `_geometric_kappa` 同一个公式、同一把尺子。

        对斜向方向 a，投影 t = ⟨a, h − c⟩，其「层」就是 t 取整数常数的那些等值脊线。要让包络在
        **最近的异值脊线**处严格衰减到真空阈值之下，最小强度是闭式解

            κ_obl = −ln(η_final) / Δ_obl,    Δ_obl = min_{t≠0} sin²(π t / 256)

        与轴向门控唯一的差别只是「层」换成了「相等带」。Δ_obl 低于当前扩散解析地板时说明这些
        脊线在本尺度下不可分辨（投影是连续变量）⇒ 返回 None，禁止门控。

        这条闭式标定治的是 Round-5 的病根：`_oblique_kappa_estimate` 是用切片残差回归出的斜率，
        而 W4 的 h₄=96 切片里 m=0 / m=1 两族的 v₃ **完全反号**、残余能量互相抵消，回归出的 κ_obl
        贴地板（≈1e-3），A==B 相等带于是退化成又宽又软的斜坡，一颗真包络都没有。
        """
        eta = max(float(self.eta_final), 1e-3)
        floor = math.sin(PI_OVER_MOD * min(max(float(sigma), 8.0), 64.0)) ** 2
        proj = (u64 - center.reshape(1, -1)) @ direction
        sin2 = torch.sin(PI_OVER_MOD * proj).pow(2)
        off = sin2[sin2 > 1e-12]
        if int(off.numel()) <= 0:
            return None
        delta = float(off.min().item())
        if delta < floor:
            return None
        return -math.log(eta) / delta

    def _scan_axis(
        self,
        u64: torch.Tensor,
        resid: torch.Tensor,
        freqs: Sequence[int],
        top_k: int = 4,
        dims: Optional[Sequence[int]] = None,
    ) -> List[Tuple[float, int, int]]:
        """1D 轴向残差频谱扫描，返回按 (-score, f, d) 排序的 top_k。

        纯 DFT 投影 `‖z_fᴴ r‖²`（z_f = exp(+iθ)），不做任何归一化，因此残差量级
        直接决定排序，无需额外超参。全局残差与门控切片残差共用此尺子。

        `dims` 限定扫描哪些维（默认全体）。**门控切片内的扫描必须传入
        `_varying_dims(...)`**：恒定维的相位因子在切片内是常数，其打分与 f 无关、
        全部退化成「切片残差的直流和」，于是十几根恒定维并列霸占 top-k（见
        `add_gated_family` 的推导注释），把真正在该层内变化的载波维挤出候选池。
        """
        resid_c = resid.to(torch.complex128)
        scores: List[Tuple[float, int, int]] = []
        scan_dims = range(self.dim) if dims is None else [int(d) for d in dims]
        for f in freqs:
            ang = (TWO_PI_OVER_MOD * float(f)) * u64
            phase = torch.complex(torch.cos(ang), -torch.sin(ang))  # exp(-iθ)
            corr = phase.t() @ resid_c  # [D, D]
            energy = corr.abs().pow(2).sum(dim=1)
            for d in scan_dims:
                val = float(energy[d].item())
                if val > 0.0:
                    scores.append((val, int(f), int(d)))
        scores.sort(key=lambda item: (-item[0], item[1], item[2]))
        return scores[: int(top_k)]

    def _scan_pairs(
        self,
        u64: torch.Tensor,
        resid: torch.Tensor,
        freqs: Sequence[int],
        top_k: int = 4,
        dims: Optional[Sequence[int]] = None,
    ) -> List[Tuple[float, int, int, int, int, int]]:
        """2D 同频/有序异频残差频谱扫描（严格乘奇异值 Σ_R），返回 top_k。

        `dims` 与 `_scan_axis` **完全对称**，限定哪些维有资格参与二维配对：
          * 全局配对传「全局非常量维」（恒为常量的死维上 φ≡常数，`(h_i, 死维)` 的联合
            能量与 `h_i` 的一维能量逐点相等，于是 `ridge(h₄ + h₅)` 这类把死维焊进斜向带的
            退化解会以同样的分数混进候选池——Round-7 的 P5 正是这样白占一个波包名额）；
          * 门控切片内的配对传 `_varying_dims(...)`（切片内恒定维在切片内是常数相位，
            其配对能量与一维完全退化，会以同样分数霸榜）。
        """
        dim = self.dim
        dev = self.device
        n = int(u64.shape[0])
        rank = int(min(8, dim, n))
        if rank <= 0:
            return []
        u_svd, s_svd, _ = torch.linalg.svd(resid, full_matrices=False)
        u_r = (u_svd[:, :rank] * s_svd[:rank].unsqueeze(0)).to(torch.complex128)
        dim_ok = torch.zeros((dim,), dtype=torch.bool, device=dev)
        if dims is None:
            dim_ok.fill_(True)
        else:
            for d in dims:
                dim_ok[int(d)] = True
        tri = torch.triu(torch.ones((dim, dim), dtype=torch.bool, device=dev), diagonal=1)
        tri = tri & dim_ok.unsqueeze(0) & dim_ok.unsqueeze(1)
        if int(tri.sum().item()) <= 0:
            return []
        keep = int(min(2, max(1, int(tri.sum().item()))))
        freq_list = [int(ff) for ff in freqs if int(ff) <= 4]
        z_cache: Dict[int, torch.Tensor] = {}

        def z_of(f: int) -> torch.Tensor:
            cached = z_cache.get(f)
            if cached is None:
                ang = (TWO_PI_OVER_MOD * float(f)) * u64
                cached = torch.complex(torch.cos(ang), torch.sin(ang))
                z_cache[f] = cached
            return cached

        pair_scores: List[Tuple[float, int, int, int, int, int]] = []
        for f in freq_list:
            z_c = z_of(f)
            e_sum = torch.einsum("na,nb,nr->abr", z_c, z_c, u_r).abs().pow(2).sum(dim=-1)
            e_diff = torch.einsum("na,nb,nr->abr", z_c, z_c.conj(), u_r).abs().pow(2).sum(dim=-1)
            for sign, energy in ((1, e_sum), (-1, e_diff)):
                masked = energy.masked_fill(~tri, -1.0).reshape(-1)
                values, flats = torch.topk(masked, keep)
                for value, flat in zip(values.tolist(), flats.tolist()):
                    if float(value) <= 0.0:
                        continue
                    a_idx, b_idx = divmod(int(flat), dim)
                    pair_scores.append((float(value), a_idx, b_idx, sign, f, f))
        for f_a in freq_list:
            za = z_of(f_a)
            for f_b in freq_list:
                if f_b == f_a:
                    continue
                zb = z_of(f_b)
                e_het = torch.einsum("na,nb,nr->abr", za, zb, u_r).abs().pow(2).sum(dim=-1)
                e_het_c = torch.einsum("na,nb,nr->abr", za, zb.conj(), u_r).abs().pow(2).sum(dim=-1)
                for sign, energy in ((1, e_het), (-1, e_het_c)):
                    masked = energy.masked_fill(~tri, -1.0).reshape(-1)
                    values, flats = torch.topk(masked, keep)
                    for value, flat in zip(values.tolist(), flats.tolist()):
                        if float(value) <= 0.0:
                            continue
                        a_idx, b_idx = divmod(int(flat), dim)
                        pair_scores.append((float(value), a_idx, b_idx, sign, f_a, f_b))
        pair_scores.sort(
            key=lambda item: (-item[0], item[1], item[2], -item[3], item[4], item[5])
        )
        return pair_scores[: int(top_k)]

    def _concentrated_dims(
        self,
        u64: torch.Tensor,
        w_target: torch.Tensor,
        w_ref: torch.Tensor,
        active: torch.Tensor,
        exclude: Sequence[int] = (),
        top_k: int = 2,
    ) -> List[int]:
        """纯几何不变量：在参考切片 `w_ref` 内，找出目标权重 `w_target` 加权方差比最小的维。

        这就是「门控维」与「次级门控维」的唯一判据（零计数、零频次、零硬编码维名）：
          * 目标权重在该维上几乎恒定 ⇒ `var_t / var_r` → 0 ⇒ 它是把目标集从参考集里
            「切出来」的那根轴（W4 的 h_4 ∈ {0,48,96}、h_1 ∈ {−96,−64}）；
          * 若目标集在全维均匀铺开（W1 宏观连续场），所有维比值接近 1，排序无偏好；
          * `var_r ≤ 1e-6` 的维在参考切片内已是常量，完全没有切分能力，直接排除
            （这正是「切片内恒定维」——W4 的 h_3 在 h_4=96 切片内恒等于 −64）。
        """
        ref_sum = float(w_ref.sum().item())
        tgt_sum = float(w_target.sum().item())
        if ref_sum <= 1e-12 or tgt_sum <= 1e-12:
            return []
        excl = set(int(x) for x in exclude)
        conc: List[Tuple[float, int]] = []
        for d in range(self.dim):
            if d in excl or not bool(active[d]):
                continue
            col = u64[:, d]
            mu_r = float((w_ref * col).sum().item()) / ref_sum
            var_r = float((w_ref * (col - mu_r) ** 2).sum().item()) / ref_sum
            if var_r <= 1e-6:
                continue  # 该维在当前切片内已为常量，无切分能力
            mu_t = float((w_target * col).sum().item()) / tgt_sum
            var_t = float((w_target * (col - mu_t) ** 2).sum().item()) / tgt_sum
            conc.append((var_t / var_r, d))
        conc.sort(key=lambda it: (it[0], it[1]))
        return [d for _ratio, d in conc[: int(top_k)]]

    def _varying_dims(
        self,
        u64: torch.Tensor,
        w: torch.Tensor,
        exclude: Sequence[int] = (),
    ) -> List[int]:
        """切片 `w` 内**真正在变化**的维（加权方差 > 1e-6）——载波扫描的合法定义域。

        这是 `_concentrated_dims` 里 `var_r ≤ 1e-6 ⇒ 无切分能力` 那条几何判据的另一半用法：
        恒定维既不可能是门控轴，也不可能是载波轴。在恒定维上开 ω 得到的列与直流列逐点
        共线（`_is_collinear_last` 必然判死），却会先占满 `_scan_axis` 的 top-k 名额。
        """
        w_pos = w.clamp(min=0.0)
        total = float(w_pos.sum().item())
        if total <= 1e-12:
            return []
        excl = set(int(x) for x in exclude)
        out: List[int] = []
        for d in range(self.dim):
            if d in excl:
                continue
            col = u64[:, d]
            mu = float((w_pos * col).sum().item()) / total
            var = float((w_pos * (col - mu) ** 2).sum().item()) / total
            if var > 1e-6:
                out.append(d)
        return out

    def _candidates(
        self,
        layer: TorusWavepacketLayer,
        u_u: torch.Tensor,
        resid: torch.Tensor,
        sigma: float,
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
        """统一基元候选池：(泛化候选 A/B/C, 结晶粒子候选 D)。

        全部候选都是同一个 ψ_m，只在「哪几维开 κ / 哪几维开 ω / 斜向子空间取什么方向」上不同。
        """
        dim = self.dim
        num_obl = self.num_oblique
        dev = self.device
        n = int(u_u.shape[0])
        zero_d = torch.zeros(dim, dtype=torch.float64, device=dev)
        zero_a = torch.zeros((num_obl, dim), dtype=torch.float64, device=dev)
        zero_k = torch.zeros((num_obl,), dtype=torch.float64, device=dev)
        u64 = u_u.to(torch.float64)
        cands: List[Dict[str, torch.Tensor]] = []
        particles: List[Dict[str, torch.Tensor]] = []
        active = (
            self._active_dims
            if self._active_dims is not None
            else torch.ones(dim, dtype=torch.bool, device=dev)
        )

        def build(
            omega: torch.Tensor,
            center: Optional[torch.Tensor] = None,
            kappa_axis: Optional[torch.Tensor] = None,
            oblique_a: Optional[torch.Tensor] = None,
            kappa_obl: Optional[torch.Tensor] = None,
            geometric_gate: bool = False,
        ) -> Dict[str, torch.Tensor]:
            return {
                "center": zero_d.clone() if center is None else center.clone(),
                "omega": omega.clone(),
                "kappa_axis": zero_d.clone() if kappa_axis is None else kappa_axis.clone(),
                "oblique_a": zero_a.clone() if oblique_a is None else oblique_a.clone(),
                "kappa_obl": zero_k.clone() if kappa_obl is None else kappa_obl.clone(),
                "geometric_gate": bool(geometric_gate),
            }

        freqs = [
            f
            for f in (1, 2, 3, 4, 8)
            if sigma <= 0.0
            or math.exp(-0.5 * (float(sigma) * TWO_PI_OVER_MOD * float(f)) ** 2) >= 0.05
        ]
        if not freqs:
            freqs = [1]

        # ------------------------------------------------------------ 候选 A
        top_axis = self._scan_axis(u64, resid, freqs, top_k=4)
        for _score, f, d in top_axis:
            omega = zero_d.clone()
            omega[d] = float(f)
            cands.append(build(omega))

        # ------------------------------------------------------------ 候选 B
        # 全局二维配对同样只允许「全局非常量维」参与：死维上 φ≡常数，它与任一活跃维组成的
        # 二维波与一维波逐点退化，却因频率不同而不可共线，会以同样分数混进候选池。
        varying_global = [d for d in range(dim) if bool(active[d].item())]
        top_pairs = self._scan_pairs(u64, resid, freqs, top_k=4, dims=varying_global)
        for _score, a_idx, b_idx, sign, f_a, f_b in top_pairs:
            omega = zero_d.clone()
            omega[a_idx] = float(f_a)
            omega[b_idx] = float(sign * f_b)
            cands.append(build(omega))
        # ------------------------------------------------------------ 候选 C
        i_star = int(torch.argmax((resid ** 2).sum(dim=1)).item())
        c_star = u64[i_star].clone()
        sigma_eff = min(max(float(sigma), 8.0), 64.0)
        k_focus = 1.0 / max(math.sin(PI_OVER_MOD * sigma_eff) ** 2, 1e-6)
        resid_mag = (resid ** 2).sum(dim=1)

        # 同向正相关高亮权重：q = clamp(⟨r, r_{i*}⟩, 0)² —— 纯乘法平方，零计数零频次。
        # 三元规则 (A==B ? 1 : 0)^M 在环面对称取值下正负残差等量抵消（W4 的 h_1 = −96 / −64
        # 两族在输出维上完全反号），只看平方幅值永远发现不了 h_1；取「正相关部分」后
        # 两族之和不再归零，符号盲区被纯粹几何地打开。
        proj_star = (resid * resid[i_star].unsqueeze(0)).sum(dim=1)
        q_pos = torch.clamp(proj_star, min=0.0).pow(2)
        if float(q_pos.sum().item()) <= 1e-12:
            q_pos = resid_mag

        # 斜向相等带：h_a ± h_b = 0 是「两维取值相等/相反」这类布尔判定在环面上的连续几何原型。
        # 中心取环面原点（脊线天然关于 0 对称）+ 残差最大点 + 当前 σ 尺度，三个尺度同时给出，
        # κ_obl 由残差自身的衰减斜率闭式估计，让打分尺子自己挑。
        oblique_specs: List[Tuple[int, int, int]] = []
        if num_obl > 0:
            for _score, a_idx, b_idx, sign, _f1, _f2 in top_pairs[:2]:
                oblique_specs.append((int(a_idx), int(b_idx), int(sign)))
        for a_idx, b_idx, sign in oblique_specs:
            a_row = zero_d.clone()
            a_row[a_idx] = 1.0
            a_row[b_idx] = float(sign)
            obj_a = zero_a.clone()
            obj_a[0] = a_row
            k_obl = self._oblique_kappa_estimate(u64, resid_mag, a_row, c_star)
            for k_val, c_val in ((k_obl, c_star), (k_obl, zero_d), (k_focus, zero_d)):
                obj_k = zero_k.clone()
                obj_k[0] = float(k_val)
                cands.append(
                    build(zero_d.clone(), center=c_val, oblique_a=obj_a, kappa_obl=obj_k)
                )
        if top_axis:
            _score_ax, f_ax, d_ax = top_axis[0]
            kappa_focus_axis, ok_axis = self._geometric_kappa(
                u64, c_star, sigma, (int(d_ax),)
            )
            if ok_axis:
                omega_axis = zero_d.clone()
                omega_axis[int(d_ax)] = float(f_ax)
                cands.append(
                    build(
                        omega_axis,
                        center=c_star,
                        kappa_axis=kappa_focus_axis,
                        geometric_gate=True,
                    )
                )
                cands.append(
                    build(
                        zero_d.clone(),
                        center=c_star,
                        kappa_axis=kappa_focus_axis,
                        geometric_gate=True,
                    )
                )

        # 门控切片（单轴 + 二轴）：先用 `_concentrated_dims` 找出「把目标集从全体里切出来」
        # 的轴（目标加权方差 / 参考加权方差 最小；切片内恒定维被 var_r 判据自动排除），
        # 再在切片残差内**独立重新扫描** 1D 载波与 2D 斜向带。这正是 W4 那个
        # 「阶段维 gate × 相等带 × 模式载波」的联合波包，ψ_m 原生能同时开 κ_axis / κ_obl / ω。
        #
        # 族守卫：目标权重的有效支撑 N_eff < 2 说明残差由单个孤立点主导 ⇒ 那是 0 维粒态，
        # 必须留给 σ ≤ 8 的全维有界粒子（候选 D），绝不能用低维门控去抠单点。
        ones_n = torch.ones((n,), dtype=torch.float64, device=dev)
        gate_dims_mag = (
            self._concentrated_dims(u64, resid_mag, ones_n, active, top_k=2)
            if self._effective_support(resid_mag) >= _MIN_GATE_SUPPORT
            else []
        )
        gate_dims_pos = (
            self._concentrated_dims(u64, q_pos, ones_n, active, top_k=2)
            if self._effective_support(q_pos) >= _MIN_GATE_SUPPORT
            else []
        )
        gate_dims: List[int] = []
        for d in gate_dims_mag + gate_dims_pos:
            if d not in gate_dims:
                gate_dims.append(d)
        gate_dims = gate_dims[:3]
        slice_freqs = [f for f in freqs if f <= 4] or [1]

        def add_gated_family(
            k_gate: torch.Tensor,
            w_slice: torch.Tensor,
            used_dims: Sequence[int],
        ) -> None:
            """在门控切片 `w_slice` 内补齐载波/斜向自由度（切片残差独立扫描）。"""
            # 族守卫看的是**切片本身**的支撑（w_slice 铺在多少个样本上），而不是
            # 「w_slice × 残差幅值」：后者只要切片内有一个点残差偏大，N_eff 就会被压到 1.0
            # 附近，把整个合法族（如 W4 的 h₄=48 阶段层，含 stage1 两个不动点）挡在门外，
            # 那两个不动点于是永远修不到 0 —— 这就是 stall_drift 恒等于 13/16 的直接来源。
            if self._effective_support(w_slice) < _MIN_SLICE_SUPPORT:
                return  # 切片里连 2 个样本都没有 ⇒ 孤立点，交给候选 D 的全维有界粒子
            used_set = set(int(x) for x in used_dims)
            cands.append(
                build(zero_d.clone(), center=c_star, kappa_axis=k_gate, geometric_gate=True)
            )
            # 切片内的载波扫描必须**先剔掉切片内恒定的维**（`_varying_dims`）：恒定维的相位
            # 因子在切片内是常数，其 DFT 打分与 f 完全无关、全部退化成「切片残差的直流和」，
            # 于是十几根恒定维（W4 的 h₄=96 切片里 h₃ 与 h₅…h₁₅ 共 12 根）以同一分数并列
            # 霸占 top-k，真正在该层内变化的 h₀/h₁/h₂ 被挤出候选池。在恒定维上开 ω 得到的列
            # 与直流列逐点共线（必被 `_is_collinear_last` 判死），却先占掉名额 —— 结果就是
            # 「阶段门控 ∧ 相等带 ∧ 模式载波」三元组里的 ω 永远是废列，三元波包在结构上
            # 根本生不出来，模型只能退化成「门控直流 + 全局正弦」的插值器（W4 的 6/8 根因）。
            varying = self._varying_dims(u64, w_slice, exclude=used_set)
            if not varying:
                return
            r_slice = resid * w_slice.unsqueeze(-1)
            # 两条互补的尺子：幅值口径 `r_slice`（同相叠加的残差）+ 同向正相关口径
            # `r_slice_pos`（只保留与残差最大点 r_{i*} 同向的部分，撤掉反号族）。
            # W4 的 h₄=96 切片里 m=0 / m=1 两族的 v₁ / v₃ 完全反号，幅值扫描让它们相互抵消，
            # 只有同向投影才看得见 h₁ 这根载波；A==B 的等值脊线也是靠它才冲得上榜首。
            r_slice_pos = resid * (w_slice * torch.clamp(proj_star, min=0.0)).unsqueeze(-1)
            pool_axis = list(
                self._scan_axis(u64, r_slice, slice_freqs, top_k=3, dims=varying)
            ) + list(self._scan_axis(u64, r_slice_pos, slice_freqs, top_k=3, dims=varying))
            s_axis: List[Tuple[float, int, int]] = []
            # 第一遍：各维只留其最强频率（保证「每根待清理维至少有一个候选」的多样性）。
            seen_ax: set = set()
            for _item in pool_axis:
                key_ax = int(_item[2])
                if key_ax in seen_ax:
                    continue
                seen_ax.add(key_ax)
                s_axis.append(_item)
                if len(s_axis) >= 3:
                    break
            # 第二遍：把同维的**次强谐波**按扫描顺序再补 2 个（同维多阶不再被一刀切丢弃）。
            # Round-7 的「同维只留最强频率」虽然保护了维度多样性，却把 ω=2/3 阶谐波永久挡在门外：
            # v₂ = −h₂ 这种「线性锯齿律」在环面上用 sin(2πh/256) 拟合到 ±96 处就开始回头，
            # 必须有二阶/三阶谐波才能干净闭合。缺了它们，模型只能借道二维斜向带 ridge(h₀ ± h₂)
            # 与高维门控去凑残差 —— 那正是 Round-7 在未见对称点 (a,b)=(2,3)（h₀+h₂=0，与训练集
            # 里的 (a,b)=(3,2) 在脊线上完全重合、目标却整整反号 64）上捅出 56.96 的直接原因。
            seen_pair = set((int(it[2]), int(it[1])) for it in s_axis)
            extra_ax = 0
            for _item in pool_axis:
                key_pair = (int(_item[2]), int(_item[1]))
                if key_pair in seen_pair:
                    continue
                seen_pair.add(key_pair)
                s_axis.append(_item)
                extra_ax += 1
                if extra_ax >= 2:
                    break
            added_c = 0
            for _sc, f_c, d_c in s_axis:
                if d_c in used_set:
                    continue
                om = zero_d.clone()
                om[d_c] = float(f_c)
                cands.append(
                    build(om, center=c_star, kappa_axis=k_gate, geometric_gate=True)
                )
                added_c += 1
                if added_c >= 5:
                    break
            if num_obl <= 0:
                return
            # 切片内 2D 载波扫描：`r_slice` 走原始残差（幅值口径），`r_slice_pos` 只保留与
            # 「残差最大点 r_{i*}」**同向**的部分（纯几何内积符号，零计数零频次）。
            s_pairs: List[Tuple[float, int, int, int, int, int]] = []
            seen_sp: set = set()
            for _item in list(
                self._scan_pairs(u64, r_slice_pos, slice_freqs, top_k=2, dims=varying)
            ) + list(self._scan_pairs(u64, r_slice, slice_freqs, top_k=2, dims=varying)):
                key_sp = (int(_item[1]), int(_item[2]), int(_item[3]))
                if key_sp not in seen_sp:
                    seen_sp.add(key_sp)
                    s_pairs.append(_item)
            added_o = 0
            for _sp, a_i, b_i, sgn, _fa, _fb in s_pairs:
                if a_i in used_set or b_i in used_set or int(a_i) == int(b_i):
                    continue
                a_row = zero_d.clone()
                a_row[a_i] = 1.0
                a_row[b_i] = float(sgn)
                obj_a = zero_a.clone()
                obj_a[0] = a_row
                # 斜向相等/相反带的两个几何中心：
                #   c_star —— 经过残差最大点的斜线（拟合一般位置的斜向残差）；
                #   c_sym  —— 把 a_i / b_i 两维置 0 的对称中心，即 h_a ± h_b = 0 这条
                #             **过原点的相等带**（W4 的 A == B 布尔判定在环面上的连续原型）。
                # 只给 c_star 时，中心会被占比更大的 A ≠ B 点拽离原点，永远瞄不准相等带
                # —— 这正是 Round-4 里 24 颗波包全是死记单个 (h_0,h_2) 坐标的针、
                # 一颗 a = e_0 − e_2 相等带都没有的直接原因。
                c_sym = c_star.clone()
                c_sym[int(a_i)] = 0.0
                c_sym[int(b_i)] = 0.0
                for c_val in (c_star, c_sym):
                    k_est = self._oblique_kappa_estimate(u64, w_slice * q_pos, a_row, c_val)
                    k_geo = self._oblique_geometric_kappa(u64, a_row, c_val, sigma)
                    k_vals: List[float] = [float(k_est)]
                    if k_geo is not None and float(k_geo) != float(k_est):
                        # 几何闭式标定与数据回归斜率并列参赛：打分尺子自己挑。
                        k_vals.append(float(k_geo))
                    for k_val in k_vals:
                        obj_k = zero_k.clone()
                        obj_k[0] = float(k_val)
                        cands.append(
                            build(
                                zero_d.clone(),
                                center=c_val,
                                kappa_axis=k_gate,
                                oblique_a=obj_a,
                                kappa_obl=obj_k,
                                geometric_gate=True,
                            )
                        )
                        # 门控 × 斜向 × 切片内载波：ψ_m 原生可同时开 κ_axis/κ_obl/ω，
                        # 这是「阶段门控 ∧ 相等带 ∧ 模式翻转」三元组合的唯一打包形式。
                        # 载波维必须避开门控维（`used_set`）与斜向带自身的两维（a_i / b_i）：
                        # 在带自身的两维上开 ω 会把「相等带」变成斜纹，它在训练集里只覆盖
                        # (−32, +32) 一侧，(32, −32) 就成了无法外推的死角（W4 那两个 6/8 失败点）。
                        added_t = 0
                        for _sc2, f_o, d_o in s_axis:
                            if int(d_o) in used_set or int(d_o) in (int(a_i), int(b_i)):
                                continue
                            om = zero_d.clone()
                            om[int(d_o)] = float(f_o)
                            cands.append(
                                build(
                                    om,
                                    center=c_val,
                                    kappa_axis=k_gate,
                                    oblique_a=obj_a,
                                    kappa_obl=obj_k,
                                    geometric_gate=True,
                                )
                            )
                            added_t += 1
                            if added_t >= 2:
                                break
                added_o += 1
                if added_o >= 2:
                    break

        seen_pairs: set = set()
        for d_gate in gate_dims:
            # κ_d 由「该维到最近异值层级的距离 Δ_d」闭式给出 ⇒ 包络恰好在邻近层级衰减到
            # η_final；若最近异值间距小于当前扩散解析地板，该维在本尺度下是连续变量、
            # 根本不存在可切的「层」，直接放弃门控（W2 的 32 维均匀随机坐标全部落在此类）。
            k_gate, ok_gate = self._geometric_kappa(u64, c_star, sigma, (int(d_gate),))
            if not ok_gate:
                continue
            w_g = self._vacuum_env(
                k_gate[d_gate]
                * torch.sin(PI_OVER_MOD * (u64[:, d_gate] - c_star[d_gate])).pow(2)
            )
            add_gated_family(k_gate, w_g, (int(d_gate),))
            # 次级门控维：在「首轴已切开」的切片里再找一根最集中的轴（二轴门控）。
            # 同时纳入 `w_g·resid_mag`（幅值口径）与 `w_g·q_pos`（同向正相关口径，
            # 后者专门打开三元异或在环面对称取值下的正负抵消盲区）。
            sub_dims = self._concentrated_dims(
                u64, w_g * resid_mag, w_g, active, exclude=(int(d_gate),), top_k=1
            )
            sub_dims += self._concentrated_dims(
                u64, w_g * q_pos, w_g, active, exclude=(int(d_gate),), top_k=1
            )
            for d_sub in sub_dims:
                pair_key = (min(int(d_gate), int(d_sub)), max(int(d_gate), int(d_sub)))
                if pair_key in seen_pairs:
                    continue
                k_sub, ok_sub = self._geometric_kappa(u64, c_star, sigma, (int(d_sub),))
                if not ok_sub:
                    continue
                seen_pairs.add(pair_key)
                k_gate2 = k_gate + k_sub
                w_g2 = w_g * self._vacuum_env(
                    k_sub[d_sub]
                    * torch.sin(PI_OVER_MOD * (u64[:, d_sub] - c_star[d_sub])).pow(2)
                )
                add_gated_family(k_gate2, w_g2, (int(d_gate), int(d_sub)))

        # ------------------------------------------------ 候选 C′：反相关半支（q_neg）
        # `q_pos = clamp(+proj_star, 0)²` 只保留与残差最大点 r_{i*} **同向**的那一族。可一旦
        # 某颗全局载波（W4 的 ω_2(1)）先粗拟合掉一层，环面 sin 载波在另一层头上必然留下
        # **严格反号**的残差 —— 它被 `clamp(+, 0)` 整体归零，连同它的锚点一起被丢掉，于是
        # 「把反号层从全局载波里抠出来」的正牌基元（W4 的 κ_0(0) ∧ ω_2(1)）结构上不可能生成。
        # 实测（Round-9 诊断）：h_0 = 0 停顿层在 P13/P14/P15 连着三步拥有 −12.7% / −19.8% /
        # −25.9% 的 LOOCV 收益，却始终 OUT（不在候选池里），模型被迫改用 ω=(h_0:2, h_2:−1)
        # 二维假交叉波、κ_2(32) ∧ ω_0(3) 单层点门与 ridge(h_0+h_2) 尖刀去填坑 —— 这三样正是
        # W4 在未见对称点 (a,b)=(2,3) 上捅出 110.9 的直接来源。
        # 补法：与 q_pos **逐字对称**地取 q_neg = clamp(−proj_star, 0)²，锚点换成反相关峰
        # i_neg = argmax q_neg；集中维判据 / 几何 κ / 真空包络 / 切片内载波扫描全部复用同一套
        # 闭式算子（零新超参、零计数、零频次）。`proj_star` 由去重规范化后的 (u_u, v_u) 与
        # 确定性 argmax 给出，故 W3 的排列/重复不变性逐 bit 保持。
        q_neg = torch.clamp(-proj_star, min=0.0).pow(2)
        if _MIN_GATE_SUPPORT <= self._effective_support(q_neg):
            i_neg = int(torch.argmax(q_neg).item())
            c_neg = u64[i_neg].clone()
            neg_dims = self._concentrated_dims(u64, q_neg, ones_n, active, top_k=2)
            for d_neg in neg_dims:
                k_neg, ok_neg = self._geometric_kappa(
                    u64, c_neg, sigma, (int(d_neg),)
                )
                if not ok_neg:
                    continue
                w_neg = self._vacuum_env(
                    k_neg[d_neg]
                    * torch.sin(PI_OVER_MOD * (u64[:, d_neg] - c_neg[d_neg])).pow(2)
                )
                # 与候选 C 完全一致的族守卫：切片里连 2 个样本都没有 ⇒ 孤立点，
                # 必须留给 σ ≤ 8 的全维有界粒子，不能用低维门控去抠单点。
                if self._effective_support(w_neg) < _MIN_SLICE_SUPPORT:
                    continue
                cands.append(
                    build(
                        zero_d.clone(),
                        center=c_neg,
                        kappa_axis=k_neg,
                        geometric_gate=True,
                    )
                )
                neg_varying = self._varying_dims(u64, w_neg, exclude=(int(d_neg),))
                if not neg_varying:
                    continue
                r_neg = resid * w_neg.unsqueeze(-1)
                seen_neg: set = set()
                for _sc_neg, f_neg, d_neg_c in self._scan_axis(
                    u64, r_neg, slice_freqs, top_k=6, dims=neg_varying
                ):
                    key_neg = (int(d_neg_c), int(f_neg))
                    if key_neg in seen_neg:
                        continue
                    seen_neg.add(key_neg)
                    om_neg = zero_d.clone()
                    om_neg[int(d_neg_c)] = float(f_neg)
                    cands.append(
                        build(
                            om_neg,
                            center=c_neg,
                            kappa_axis=k_neg,
                            geometric_gate=True,
                        )
                    )
                    if len(seen_neg) >= 4:
                        break

        # ------------------------------------------------------------ 候选 D
        # 结晶粒子只在活跃维上长出 κ：死维（样本间恒定）没有任何信息可学，
        # 给它 κ 只会让扩散噪声把粒子信号自我衰减掉，并把「有界支撑」判据无谓地拉长。
        if sigma <= 8.0 and n > 1 and bool(active.any()):
            active_f = active.to(torch.float64)
            d_sin2 = (torch.sin(PI_OVER_MOD * (u64 - c_star)).pow(2) * active_f).sum(dim=1)
            d_sin2 = d_sin2.clone()
            d_sin2[i_star] = float("inf")
            d_nn = float(d_sin2.min().item())
            # 粒子半径由「当前离散孤点尺度」封顶，而**不能**由最近邻距离决定：0 维结晶粒子的
            # 支撑语义是「一个格点邻域」，$d_{nn}$ 在高维随机坐标里动辄 6~8（W2 的 D=32 期望
            # 距离即 16），用 max(0.25, d_nn) 做分母会把 δ 尖刺抹成半径 7 的绵羊，远场必然
            # 泄漏（Round-5 的 0.0414）。d_eff = min(d_nn, 0.25)：训练集越密粒子越紧，
            # 永远不比最近邻更宽，同时离中心 ≥0.25（≈42 格）处严格进入真空。
            d_eff = max(min(d_nn, 0.25), 1e-4)
            k_particle = -2.0 * math.log(max(self.eta_final, 1e-12)) / d_eff
            particles.append(
                build(
                    zero_d.clone(),
                    center=c_star,
                    kappa_axis=torch.full(
                        (dim,), float(k_particle), dtype=torch.float64, device=dev
                    )
                    * active_f,
                )
            )
        return cands, particles
    # ------------------------------------------------------------------ VarPro
    def _refine_varpro(
        self,
        layer: TorusWavepacketLayer,
        u_u: torch.Tensor,
        v_u: torch.Tensor,
        sigma: float,
        stage_idx: int,
    ) -> Dict[str, object]:
        """扩散 VarPro 连续几何精调（Round-4 四处修正）：

        1. **离散整数绕数 ω / oblique_a 全程冻结**：它们是环面格点上的整数，Adam 在
           `sin(π ω)` 上推出来的 0.51 / 0.49 这类半格值毫无意义，收口整格化时必然跳变
           （W4 的 train_rel 0.331 断崖根因之一）。现在只优化连续几何
           `(centers, kappa_axis, kappa_obl)`，整格性由孕育期保证、收口期只做 round。
        2. **无聚焦波包直接早退**：纯载波（κ≡0）的 centers 只是相位平移，完全被闭式
           cos/sin 权重吸收，跑 40 步 Adam 只换来数值抖动与 30% 的墙钟浪费。
        3. **初值即 best_state**：先把「当前参数的固定验证批 loss」记为 best，再进入
           优化循环，从结构上保证「精调绝不比不精调更差」（单调不恶化）。
        4. **删除每步硬乘零**：原实现 `kappa.mul_(kappa >= 1e-3)` 会把任何在 Adam 步中
           飘过 0 附近的参数**永久置零**，波包于是塌缩成直流列（与初始直流列完全共线），
           有效秩被吃光（W4 根因 4）。现改为「掩码内软下界 2e-3、掩码外严格 0」：
           既保住有界支撑判据（> 1e-3），又保住列空间秩。
        """
        if self.varpro_steps <= 0 or len(layer) == 0:
            return {}
        focus_row = (layer.kappa_mask > 0.0).any(dim=-1) | (
            layer.kappa_obl_mask > 0.0
        ).any(dim=-1)
        if not bool(focus_row.any()):
            return {"steps": 0, "sigma": float(sigma), "skipped": "no_focused_packets"}
        # 冻结集 = (σ>0 的全维有界粒子) ∪ (几何门控行)。
        #   * 粒子：Round-6 的结论不变——σ=8~16 的高斯平滑会把 Dirac 峰抹成绵羊；
        #   * 几何门控：κ 与 center 是「最近异值层级必须严格进入真空」这条几何定律的**唯一解**
        #     （κ_d = −ln η/Δ_d），σ>0 的扩散噪声会让 Adam 把它压到 0.84、把中心从 96 推离到
        #     90.44（Round-7 的 P4），层级门于是化成跨层串扰的泥浆，「门控∧载波」二元组再也
        #     凑不出分段常量。二者在结构上是同一类对象（闭式标定的离散核），故共用同一条冻结口径。
        #   * σ=0 阶段同样冻结几何门控：此时 47 个唯一样本对 24 颗波包（48 列）已经是**欠定**
        #     系统，放开只会让 Adam 用「压扁 κ」去抠 1e-5 级的训练残差，把泛化整盘赌掉 ——
        #     这正是 Round-7「训练 rel 2.05e-4 却 heldout 6/8」的机理。粒子在 σ=0 照旧放开。
        gate_rows = layer.geometric_gate
        if int(gate_rows.numel()) != len(layer):
            gate_rows = torch.zeros((len(layer),), dtype=torch.bool, device=self.device)
        gate_rows = gate_rows.clone()
        if float(sigma) > 0.0:
            gate_rows = gate_rows | layer._bounded_support_mask(1e-3)
        focus = focus_row.to(torch.float64).unsqueeze(-1)
        if not bool((focus_row & (~gate_rows)).any()):
            return {"steps": 0, "sigma": float(sigma), "skipped": "all_focused_frozen"}
        frozen_rows: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None
        if bool(gate_rows.any()):
            frozen_rows = (
                gate_rows.clone(),
                layer.centers[gate_rows].clone(),
                layer.kappa_axis[gate_rows].clone(),
                layer.kappa_obl[gate_rows].clone(),
            )
        clock = time
        started = clock.time()
        # 与 fit() 完全一致的真空口径：η 与几何 κ 成对使用（见 fit 内的推导注释）。
        eta_ref = float(self.eta_final)
        cont_params = [layer.centers, layer.kappa_axis, layer.kappa_obl]
        for p in cont_params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(
            [
                {"params": [layer.centers], "lr": self.lr * 4.0},
                {"params": [layer.kappa_axis, layer.kappa_obl], "lr": self.lr},
            ]
        )
        eye = torch.eye(2 * layer.num_packets, dtype=torch.float64, device=self.device)
        # 固定验证批（同一阶段内不变）：只用来做「快照好不好」的确定性判决。
        u_val, v_val = self._diffused_batch(
            u_u, v_u, float(sigma), 5551 + int(stage_idx) * 17011
        )
        val_rows = float(u_val.shape[0])
        with torch.no_grad():
            phi_0 = layer.features(u_val, eta=eta_ref)
            gram_0 = (phi_0.t() @ phi_0) / val_rows + self.ridge * eye
            weights_0 = torch.linalg.solve(gram_0, (phi_0.t() @ v_val) / val_rows)
            best_loss = float(((phi_0 @ weights_0 - v_val) ** 2).mean().item())
            best_state: Optional[List[torch.Tensor]] = layer.snapshot_params()
        for _step in range(self.varpro_steps):
            u_b, v_b = self._diffused_batch(
                u_u, v_u, float(sigma), 977 + int(stage_idx) * 131 + int(_step)
            )
            rows = float(u_b.shape[0])
            opt.zero_grad(set_to_none=True)
            phi = layer.features(u_b, eta=eta_ref)
            gram = (phi.t() @ phi) / rows + self.ridge * eye
            weights = torch.linalg.solve(gram, (phi.t() @ v_b) / rows)
            pred = phi @ weights
            loss = ((pred - v_b) ** 2).mean()
            loss.backward()
            freeze_f = gate_rows.to(torch.float64).unsqueeze(-1)
            if layer.kappa_axis.grad is not None:
                layer.kappa_axis.grad.mul_(layer.kappa_mask * (1.0 - freeze_f))
            if layer.kappa_obl.grad is not None:
                layer.kappa_obl.grad.mul_(layer.kappa_obl_mask * (1.0 - freeze_f))
            if layer.centers.grad is not None:
                layer.centers.grad.mul_(focus * (1.0 - freeze_f))
            opt.step()
            with torch.no_grad():
                if frozen_rows is not None:
                    # 真冻结：Adam 的动量项在 grad≡0 时仍会推动参数，故直接回写快照。
                    mask_f, centers_f, kappa_f, kappa_obl_f = frozen_rows
                    layer.centers[mask_f] = centers_f
                    layer.kappa_axis[mask_f] = kappa_f
                    layer.kappa_obl[mask_f] = kappa_obl_f
                # 掩码内软下界（严格 > 有界支撑判据 1e-3）、掩码外严格 0：绝不硬乘零。
                layer.kappa_axis.copy_(
                    torch.where(
                        layer.kappa_mask > 0.0,
                        layer.kappa_axis.clamp(min=2e-3),
                        torch.zeros_like(layer.kappa_axis),
                    )
                )
                layer.kappa_obl.copy_(
                    torch.where(
                        layer.kappa_obl_mask > 0.0,
                        layer.kappa_obl.clamp(min=2e-3),
                        torch.zeros_like(layer.kappa_obl),
                    )
                )
                phi_v = layer.features(u_val, eta=eta_ref)
                gram_v = (phi_v.t() @ phi_v) / val_rows + self.ridge * eye
                weights_v = torch.linalg.solve(gram_v, (phi_v.t() @ v_val) / val_rows)
                value = float(((phi_v @ weights_v - v_val) ** 2).mean().item())
            if value < best_loss - 1e-12:
                best_loss = value
                best_state = layer.snapshot_params()
        if best_state is not None:
            layer.load_params(best_state)
        for p in cont_params:
            p.requires_grad_(False)
        return {
            "steps": int(self.varpro_steps),
            "sigma": float(sigma),
            "eta": float(eta_ref),
            "best_loss": None if best_loss == float("inf") else float(best_loss),
            "wall_seconds": round(clock.time() - started, 3),
        }


# ============================================================================ #
# 支柱 5 代数算子：无序合并 / 增量灌入 / 双模式精准擦除
# 三律严格保持：交换律（约束集与原子并集均规范排序）、结合律（并集可结合）、
# 幂等律（同坐标同位移的约束与同几何签名的原子在规范化阶段彻底去重）。
# 全流程零计数、零频次、零时序依赖、零激活函数。
# ============================================================================ #
def _blank_layer_like(layer: "TorusWavepacketLayer") -> "TorusWavepacketLayer":
    return TorusWavepacketLayer(
        layer.dim,
        num_oblique=layer.num_oblique,
        eta=layer.eta,
        ridge=layer.ridge,
        device=str(layer.device),
    )


def _copy_packet(dst: "TorusWavepacketLayer", src: "TorusWavepacketLayer", idx: int) -> None:
    """把 `src` 的第 `idx` 颗原子逐 bit 复制进 `dst`（斜向槽不足时右补 0）。"""
    n_obl = dst.num_oblique
    src_obl = src.oblique_a[idx].reshape(-1, src.dim)
    src_kobl = src.kappa_obl[idx].reshape(-1)
    obl = torch.zeros((n_obl, src.dim), dtype=torch.float64, device=dst.device)
    kobl = torch.zeros((n_obl,), dtype=torch.float64, device=dst.device)
    keep = min(n_obl, int(src_obl.shape[0]))
    if keep > 0:
        obl[:keep] = src_obl[:keep].to(dst.device)
        kobl[:keep] = src_kobl[:keep].to(dst.device)
    gate = bool(src.geometric_gate[idx].item()) if int(src.geometric_gate.numel()) == len(src) else False
    dst.append_packet(
        center=src.centers[idx].to(dst.device),
        omega=src.omega[idx].to(dst.device),
        kappa_axis=src.kappa_axis[idx].to(dst.device),
        oblique_a=obl,
        kappa_obl=kobl,
        geometric_gate=gate,
    )


def _clone_layer(layer: "TorusWavepacketLayer") -> "TorusWavepacketLayer":
    """逐 bit 深拷贝一整层（原子几何 + 结构掩码 + 谱载荷 + 训练账本）。"""
    clone = _blank_layer_like(layer)
    for i in range(len(layer)):
        _copy_packet(clone, layer, i)
    clone.weights = layer.weights.detach().clone().to(clone.device)
    clone.kappa_mask = layer.kappa_mask.detach().clone().to(clone.device)
    clone.omega_mask = layer.omega_mask.detach().clone().to(clone.device)
    clone.oblique_mask = layer.oblique_mask.detach().clone().to(clone.device)
    clone.kappa_obl_mask = layer.kappa_obl_mask.detach().clone().to(clone.device)
    clone.geometric_gate = layer.geometric_gate.detach().clone().to(clone.device)
    clone.ref_u = None if layer.ref_u is None else layer.ref_u.detach().clone().to(clone.device)
    clone.ref_v = None if layer.ref_v is None else layer.ref_v.detach().clone().to(clone.device)
    return clone


def _packet_key(layer: "TorusWavepacketLayer", idx: int) -> Tuple[bytes, ...]:
    """几何签名（原子在环面上的唯一身份，零语义、零计数）。"""
    import numpy as np

    def blob(t: torch.Tensor) -> bytes:
        return np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()

    return (
        blob(layer.centers[idx]),
        blob(layer.omega[idx]),
        blob(layer.kappa_axis[idx]),
        blob(layer.oblique_a[idx]),
        blob(layer.kappa_obl[idx]),
    )


def _layer_constraint_pairs(
    layer: "TorusWavepacketLayer",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """取出一层的规范约束对 (u int8 [N,D], v float64 [N,D])。

    优先用训练账本 `ref_u/ref_v`；账本被 `strip_training_ledger()` 剥离时，退回
    「原子中心（整格化坐标）为探针、闭式载荷 `weights` 自洽重建位移」——仍然只读
    `(u, v)` 闭式谱载荷，不引入任何计数/频次信息。
    """
    if layer.ref_u is not None and int(layer.ref_u.shape[0]) > 0:
        u = layer.ref_u.to(torch.int8).to(layer.device)
        v = layer.ref_v if layer.ref_v is not None else layer.forward(u)
        return canonicalize_unique_samples(u, v.to(torch.float64).to(layer.device))
    if len(layer) == 0:
        return (
            torch.zeros((0, layer.dim), dtype=torch.int8, device=layer.device),
            torch.zeros((0, layer.dim), dtype=torch.float64, device=layer.device),
        )
    probes = torch.round(layer.centers).clamp(-128.0, 127.0).to(torch.int8).to(layer.device)
    values = layer.forward(probes)
    return canonicalize_unique_samples(probes, values.to(torch.float64))


def _detect_conflicts(
    pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]], tol: float = 1e-3
) -> Dict[str, object]:
    """跨源真矛盾检测：同一坐标在不同来源下位移差 > tol 即显式报警（绝不静默覆盖）。"""
    buckets: Dict[bytes, List[torch.Tensor]] = {}
    for u, v in pairs:
        u_i8 = u.to(torch.int8).reshape(-1, u.shape[-1]).detach().cpu()
        v64 = v.to(torch.float64).reshape(-1, v.shape[-1]).detach().cpu()
        for i in range(int(u_i8.shape[0])):
            buckets.setdefault(u_i8[i].numpy().tobytes(), []).append(v64[i])
    count = 0
    max_gap = 0.0
    for rows in buckets.values():
        if len(rows) < 2:
            continue
        block = torch.stack(rows, dim=0)
        gap = float((block.max(dim=0).values - block.min(dim=0).values).abs().max().item())
        if gap > float(tol):
            count += 1
            max_gap = max(max_gap, gap)
    return {
        "conflict_detected": bool(count > 0),
        "conflict_count": int(count),
        "max_conflict_gap": float(max_gap),
    }


def _prune_dead_packets(layer: "TorusWavepacketLayer", tol: float = 1e-12) -> int:
    """细胞凋亡：剔除 cos/sin 两通道谱载荷全为 0 的孤立原子（数学上不影响任何预测）。"""
    m = len(layer)
    if m == 0:
        return 0
    mag = torch.maximum(
        layer.weights[:m].abs().max(dim=-1).values,
        layer.weights[m:].abs().max(dim=-1).values,
    )
    alive = mag > float(tol)
    dead = m - int(alive.sum().item())
    if dead == 0:
        return 0
    pruned = _blank_layer_like(layer)
    for i in range(m):
        if bool(alive[i].item()):
            _copy_packet(pruned, layer, i)
    pruned.weights = torch.zeros(
        (2 * len(pruned), layer.dim), dtype=torch.float64, device=pruned.device
    )
    layer.centers = pruned.centers
    layer.omega = pruned.omega
    layer.kappa_axis = pruned.kappa_axis
    layer.oblique_a = pruned.oblique_a
    layer.kappa_obl = pruned.kappa_obl
    layer.kappa_mask = pruned.kappa_mask
    layer.omega_mask = pruned.omega_mask
    layer.oblique_mask = pruned.oblique_mask
    layer.kappa_obl_mask = pruned.kappa_obl_mask
    layer.geometric_gate = pruned.geometric_gate
    layer.weights = pruned.weights
    return dead


def _grow_on_residual(
    layer: "TorusWavepacketLayer",
    u_all: torch.Tensor,
    v_all: torch.Tensor,
    trainer: "DiffusionWavepacketTrainer",
    eta_val: float,
    stop_tol: float,
) -> Tuple[int, float]:
    """冻结已有几何，仅对残差补长少量新原子（复用训练器的候选孕育器，零新超参）。"""
    u_c, v_c = canonicalize_unique_samples(u_all, v_all)
    u_c = u_c.to(layer.device)
    v_c = v_c.to(layer.device)
    if int(u_c.shape[0]) > 0:
        u64 = u_c.to(torch.float64)
        trainer._active_dims = u64.max(dim=0).values > u64.min(dim=0).values
    grown = 0
    cap = max(0, int(trainer.max_packets) - len(layer))
    while grown < cap:
        resid = layer.solve_closed_form(u_c, v_c, eta=eta_val)
        rel = float(resid.norm().item() / max(float(v_c.norm().item()), 1e-9))
        if rel <= float(stop_tol):
            break
        cand = trainer._propose_best_packet(layer, u_c, v_c, 0.0, grown, eta=eta_val)
        if cand is None:
            break
        layer.append_packet(**cand)
        grown += 1
    resid = layer.solve_closed_form(u_c, v_c, eta=eta_val)
    rel = float(resid.norm().item() / max(float(v_c.norm().item()), 1e-9))
    return grown, rel


def merge_wavepacket_layers(
    layers: Sequence["TorusWavepacketLayer"],
    eta: Optional[float] = None,
    ridge: Optional[float] = None,
    conflict_tol: float = 1e-3,
    grow_residual: bool = False,
    trainer: Optional["DiffusionWavepacketTrainer"] = None,
    stop_tol: float = 1e-3,
) -> Tuple["TorusWavepacketLayer", Dict[str, object]]:
    """多端无序合并 `A ⊕ B ⊕ …`（交换律 / 结合律 / 幂等律严格成立）。

    步骤：
      1. **原子并集**：按几何签名 `_packet_key` 去重 + 字节序规范排序 —— ψ_m 原子是
         纯几何对象，集合层面天然满足交换 / 结合 / 幂等三律；
      2. **约束并集**：各层规范 `(u, v)` 拼接后再规范化去重（同坐标同位移 ⇒ 幂等）；
         跨源同坐标不同位移 ⇒ 显式 `conflict_detected`，绝不静默覆盖；
      3. **闭式重解**：在并集基上一步解 W*（毫秒级），可选在残差上补长少量新原子。
    """
    pool = [layer for layer in layers if layer is not None]
    if not pool:
        raise ValueError("merge_wavepacket_layers 至少需要一层")
    base = pool[0]
    eta_val = float(base.eta if eta is None else eta)
    ridge_val = float(base.ridge if ridge is None else ridge)
    n_obl = max(int(layer.num_oblique) for layer in pool)

    merged = TorusWavepacketLayer(
        base.dim, num_oblique=n_obl, eta=eta_val, ridge=ridge_val, device=str(base.device)
    )
    seen: Dict[Tuple[bytes, ...], Tuple["TorusWavepacketLayer", int]] = {}
    for layer in pool:
        for i in range(len(layer)):
            key = _packet_key(layer, i)
            seen.setdefault(key, (layer, i))
    for key in sorted(seen.keys()):
        layer, i = seen[key]
        _copy_packet(merged, layer, i)

    pairs: List[Tuple[torch.Tensor, torch.Tensor]] = [
        _layer_constraint_pairs(layer) for layer in pool
    ]
    diag: Dict[str, object] = _detect_conflicts(pairs, tol=conflict_tol)
    if pairs:
        u_all = torch.cat([pair[0] for pair in pairs], dim=0)
        v_all = torch.cat([pair[1] for pair in pairs], dim=0)
    else:
        u_all = torch.zeros((0, base.dim), dtype=torch.int8, device=base.device)
        v_all = torch.zeros((0, base.dim), dtype=torch.float64, device=base.device)

    resid = merged.solve_closed_form(u_all, v_all, eta=eta_val)
    rel = float(resid.norm().item() / max(float(v_all.norm().item()), 1e-9))
    grown = 0
    if grow_residual and trainer is not None and rel > float(stop_tol):
        grown, rel = _grow_on_residual(merged, u_all, v_all, trainer, eta_val, stop_tol)
    diag.update(
        {
            "layers": len(pool),
            "packets": int(len(merged)),
            "grown_packets": int(grown),
            # 去重后的真实约束数（旧实现统计的是拼接去重前的行数，重复喂入会被重复计数）
            "unique_constraints": int(0 if merged.ref_u is None else merged.ref_u.shape[0]),
            "relative_error": rel,
            "eta": eta_val,
            "ridge": ridge_val,
        }
    )
    return merged, diag


def incremental_update(
    layer: "TorusWavepacketLayer",
    u_new: torch.Tensor,
    v_new: torch.Tensor,
    trainer: Optional["DiffusionWavepacketTrainer"] = None,
    tol: float = 1e-3,
    conflict_tol: float = 1e-3,
) -> Tuple["TorusWavepacketLayer", Dict[str, object]]:
    """增量灌入 `(u_new, v_new)`：旧约束全保留（零遗忘），重复喂入严格幂等。

    1. 新旧约束规范化去重后合并（与输入顺序/重复次数无关 ⇒ 100× = 1×）；
    2. 先在现有原子上做毫秒级闭式重解；
    3. 仅当残差 > `tol` 且给了 `trainer` 时，冻结旧几何、只对残差补长新原子。
    """
    out = _clone_layer(layer)
    u_old, v_old = _layer_constraint_pairs(layer)
    u_add = u_new.to(torch.int8).reshape(-1, layer.dim).to(layer.device)
    v_add = v_new.to(torch.float64).reshape(-1, layer.dim).to(layer.device)
    diag: Dict[str, object] = _detect_conflicts(
        [(u_old, v_old), (u_add, v_add)], tol=conflict_tol
    )
    u_all = torch.cat([u_old, u_add], dim=0)
    v_all = torch.cat([v_old, v_add], dim=0)
    resid = out.solve_closed_form(u_all, v_all, eta=out.eta)
    rel = float(resid.norm().item() / max(float(v_all.norm().item()), 1e-9))
    grown = 0
    if trainer is not None and rel > float(tol):
        grown, rel = _grow_on_residual(out, u_all, v_all, trainer, out.eta, tol)
    diag.update(
        {
            "packets": int(len(out)),
            "grown_packets": int(grown),
            "unique_constraints": int(canonicalize_unique_samples(u_all, v_all)[0].shape[0]),
            "relative_error": rel,
            "eta": float(out.eta),
        }
    )
    return out, diag


def _inverse_particle_kappa(
    layer: "TorusWavepacketLayer",
    probes: Optional[torch.Tensor],
    u_k: torch.Tensor,
    eta: float,
) -> torch.Tensor:
    """真空逆元粒子的闭式强度：κ_d = −2 ln η / d_eff（d_eff 封顶 0.25，与候选 D 同一尺子）。

    d_eff 取「待擦点到最近保留探针」的 Σ_d sin²(πΔ/256)（再夹到 0.25 上限）：
    于是最近邻探针处 exp(−Q) ≤ η² < η ⇒ 包络严格落在真空截断之外（远场零连带损伤）。
    """
    d_eff = 0.25
    if probes is not None and int(probes.shape[0]) > 0:
        delta = probes.to(torch.float64) - u_k.to(torch.float64).reshape(1, -1)
        d2 = torch.sin(PI_OVER_MOD * delta).pow(2).sum(dim=-1)
        keep = d2 > 1e-12
        if bool(keep.any()):
            d_eff = max(min(float(d2[keep].min().item()), 0.25), 1e-4)
    value = -2.0 * math.log(max(float(eta), 1e-12)) / d_eff
    return torch.full((layer.dim,), float(value), dtype=torch.float64, device=layer.device)


def unlearn_wavepacket_samples(
    layer: "TorusWavepacketLayer",
    u_erase: torch.Tensor,
    mode: str = "auto",
    tol: float = 1e-12,
) -> Tuple["TorusWavepacketLayer", Dict[str, object]]:
    """精准擦除指定坐标上的知识（双模式，零激活、零计数、零频次）。

    * `exact_refit`（有训练约束账本）：把 `u_erase` 从 `(ref_u, ref_v)` 里整行剔除，
      在**保留集**上闭式重解并凋亡权范数归零的孤立原子 —— 数学上等价于「从未见过
      u_erase」，保留集 0 连带损伤；
    * `vacuum_inverse`（无原始账本 / 已发布只读流形打补丁）：在待擦点追加一颗
      **全维有界真空逆元粒子**（ω ≡ 0，载荷 = −L(u_k)），依靠 η 真空截断在 u_k 处
      精确把场抵消为 0，而对远场所有其他知识连带损伤严格为 0；
    * `auto`：有账本走前者，否则走后者。
    """
    u_set = u_erase.to(torch.int8).reshape(-1, layer.dim).to(layer.device)
    if mode == "auto":
        has_ledger = layer.ref_u is not None and int(layer.ref_u.shape[0]) > 0
        mode = "exact_refit" if has_ledger else "vacuum_inverse"
    if mode == "exact_refit":
        out = _clone_layer(layer)
        u_old, v_old = _layer_constraint_pairs(layer)
        erase_keys = {u_set[i].detach().cpu().numpy().tobytes() for i in range(int(u_set.shape[0]))}
        host = u_old.detach().cpu().numpy()
        keep = [i for i in range(int(u_old.shape[0])) if host[i].tobytes() not in erase_keys]
        removed = int(u_old.shape[0]) - len(keep)
        idx_keep = torch.as_tensor(keep, dtype=torch.int64, device=u_old.device)
        u_keep = u_old.index_select(0, idx_keep)
        v_keep = v_old.index_select(0, idx_keep)
        out.solve_closed_form(u_keep, v_keep, eta=out.eta)
        dead = _prune_dead_packets(out)
        if dead > 0:
            out.solve_closed_form(u_keep, v_keep, eta=out.eta)
        max_keep_err = 0.0
        if int(u_keep.shape[0]) > 0:
            max_keep_err = float((out.forward(u_keep) - v_keep).abs().max().item())
        return out, {
            "mode": "exact_refit",
            "erased_rows": int(removed),
            "pruned_packets": int(dead),
            "retained_rows": int(u_keep.shape[0]),
            "max_retained_abs_err": max_keep_err,
            "max_erased_abs_value": float(out.forward(u_set).abs().max().item()),
        }
    # ------------------------------------------------------------ vacuum_inverse
    out = _clone_layer(layer)
    probes, _ = _layer_constraint_pairs(layer)
    eta_val = max(float(out.eta), 1e-12)
    injected = 0
    for k in range(int(u_set.shape[0])):
        u_k = u_set[k]
        target = out.forward(u_k.unsqueeze(0))[0].detach().to(torch.float64)
        if float(target.abs().max().item()) <= 0.0:
            continue  # 该点原就在真真空区，无需逆元
        kappa = _inverse_particle_kappa(out, probes, u_k, eta_val)
        m = len(out)
        old_w = out.weights.detach().clone()
        out.append_packet(
            center=u_k.to(torch.float64),
            omega=torch.zeros(out.dim, dtype=torch.float64, device=out.device),
            kappa_axis=kappa,
            oblique_a=torch.zeros(
                (out.num_oblique, out.dim), dtype=torch.float64, device=out.device
            ),
            kappa_obl=torch.zeros(out.num_oblique, dtype=torch.float64, device=out.device),
            geometric_gate=True,
        )
        weights = torch.zeros((2 * (m + 1), out.dim), dtype=torch.float64, device=out.device)
        weights[:m] = old_w[:m]
        weights[m + 1 : 2 * m + 1] = old_w[m : 2 * m]
        weights[m] = -target
        out.weights = weights
        injected += 1
    return out, {
        "mode": "vacuum_inverse",
        "injected_packets": int(injected),
        "packets": int(len(out)),
        "max_abs_at_erased": float(out.forward(u_set).abs().max().item()),
        "tol": float(tol),
    }









