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
    ) -> None:
        """追加一颗统一基元（波态/粒态/混合态共用同一条入口）。"""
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
            cap = self._stage_cap(len(layer), stage_idx)
            grown = 0
            while grown < cap and len(layer) < self.max_packets:
                resid = layer.solve_closed_form(u_u, v_u, eta=0.0)
                if self._rel_err(v_u, resid) <= self.stop_rel_err:
                    break
                cand = self._propose_best_packet(layer, u_u, v_u, float(sigma), grown)
                if cand is None:
                    break
                layer.append_packet(**cand)
                grown += 1
            layer.solve_closed_form(u_u, v_u, eta=0.0)
            refine = (
                self._refine_varpro(layer, u_u, v_u, float(sigma), stage_idx)
                if len(layer) > 0
                else {}
            )
            resid = layer.solve_closed_form(u_u, v_u, eta=0.0)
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
    ) -> Optional[Dict[str, torch.Tensor]]:
        """残差驱动孕育（两级尺子）：

        * 第一级（波态/斜向/门控，候选 A/B/C）：判据是 Sherman–Morrison 精确闭式 **LOOCV**
          （留一法泛化误差）。只有能把「未见点」误差也降下来的统一规律才会被选中——
          宏观连续场必须先解释完，高杠杆的孤立点记忆项在这里天然被 `1/(1−h_ii)` 放大淘汰；
        * 第二级（粒态，候选 D）：仅当 σ ≤ 8、且第一级已无任何候选能再降 LOOCV、而清洁残差
          仍显著高于 `stop_rel_err` 时，才回落到训练均方误差尺子，用严格有界支撑的结晶粒子
          吃掉「宏观规律解释完后残留的不可压缩特例」。
        """
        resid = layer.solve_closed_form(u_u, v_u, eta=0.0)
        if int(resid.numel()) == 0:
            return None
        u_b, v_b = self._diffused_batch(u_u, v_u, sigma, tag)
        base_mse, base_loocv = self._closed_form_scores(layer, u_b, v_b)
        cands, particles = self._candidates(layer, u_u, resid, sigma)

        best: Optional[Dict[str, torch.Tensor]] = None
        best_loocv = base_loocv * (1.0 - self.rel_improve)
        for cand in cands:
            _mse, loocv = self._closed_form_scores(layer, u_b, v_b, extra=cand)
            if loocv < best_loocv:
                best_loocv = loocv
                best = cand
        if best is not None:
            return best

        best_mse = base_mse * (1.0 - self.rel_improve)
        for cand in particles:
            mse, _loocv = self._closed_form_scores(layer, u_b, v_b, extra=cand)
            if mse < best_mse:
                best_mse = mse
                best = cand
        return best

    def _closed_form_scores(
        self,
        layer: TorusWavepacketLayer,
        u_b: torch.Tensor,
        v_b: torch.Tensor,
        extra: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[float, float]:
        """临时并入一颗候选，返回 (训练 MSE, 留一法 LOOCV)，随后原样弹回（纯函数式试算）。

        LOOCV 用岭回归的帽子矩阵闭式恒等式（Sherman–Morrison）：
            H = Φ(ΦᵀΦ/N + λI)⁻¹Φᵀ/N,  h_ii = φ_iᵀ(ΦᵀΦ/N + λI)⁻¹φ_i/N
            LOOCV_MSE = mean_i ( (v_i − v̂_i) / (1 − h_ii) )²
        零额外前向、零随机性、零超参：分母 1−h_ii 严格等于「去掉该点后预测会变化多少」，
        因此死记单个训练点的高杠杆候选会被放大成巨大惩罚，而全局谐波/斜向带带宽极低、
        杠杆 ≈ 2M/N ≪ 1，训练误差降多少泛化误差就降多少。
        """
        pushed = extra is not None
        if pushed:
            assert extra is not None
            layer.append_packet(**extra)
        try:
            phi = layer.features(u_b, eta=0.0)
            scale = float(max(1, int(u_b.shape[0])))
            eye = torch.eye(2 * layer.num_packets, dtype=torch.float64, device=self.device)
            gram = (phi.t() @ phi) / scale + self.ridge * eye
            gram_inv = torch.linalg.inv(gram)
            weights = gram_inv @ ((phi.t() @ v_b) / scale)
            pred = phi @ weights
            resid = v_b - pred
            mse = float((resid ** 2).mean().item())
            lev = ((phi @ gram_inv) * phi).sum(dim=1) / scale
            denom = torch.clamp(1.0 - lev, min=1e-3).unsqueeze(-1)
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
        ) -> Dict[str, torch.Tensor]:
            return {
                "center": zero_d.clone() if center is None else center.clone(),
                "omega": omega.clone(),
                "kappa_axis": zero_d.clone() if kappa_axis is None else kappa_axis.clone(),
                "oblique_a": zero_a.clone() if oblique_a is None else oblique_a.clone(),
                "kappa_obl": zero_k.clone() if kappa_obl is None else kappa_obl.clone(),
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
        resid_c = resid.to(torch.complex128)
        axis_scores: List[Tuple[float, int, int]] = []
        for f in freqs:
            ang = (TWO_PI_OVER_MOD * float(f)) * u64
            phase = torch.complex(torch.cos(ang), -torch.sin(ang))  # exp(-iθ)
            corr = phase.t() @ resid_c  # [D, D]
            score = corr.abs().pow(2).sum(dim=1)  # [D]
            for d in range(dim):
                axis_scores.append((float(score[d].item()), int(f), int(d)))
        axis_scores.sort(key=lambda item: (-item[0], item[1], item[2]))
        top_axis = axis_scores[:4]
        for _score, f, d in top_axis:
            omega = zero_d.clone()
            omega[d] = float(f)
            cands.append(build(omega))

        # ------------------------------------------------------------ 候选 B
        rank = int(min(8, dim, n))
        _u_svd, _s_svd, _ = torch.linalg.svd(resid, full_matrices=False)
        # 致命修正：必须乘上奇异值 Σ_R。精确恒等式是 ‖zᴴR‖² = ‖zᴴ(U_RΣ_R)‖²；
        # 丢掉 Σ_R 会让 σ≈1e-14 的纯噪声奇异方向被归一化后放大约 1e16 倍，
        # 与真实 oblique/xor 信号同权竞争，直接淹没真正的因果频率对。
        u_r = (
            _u_svd[:, :rank] * _s_svd[:rank].unsqueeze(0)
        ).to(torch.complex128)  # [N, r]
        tri = torch.triu(torch.ones((dim, dim), dtype=torch.bool, device=dev), diagonal=1)
        keep = int(min(2, max(1, int(tri.sum().item()))))
        pair_scores: List[Tuple[float, int, int, int, int, int]] = []
        freq_list = [ff for ff in freqs if ff <= 4]
        z_cache: Dict[int, torch.Tensor] = {}

        def z_of(f: int) -> torch.Tensor:
            key = int(f)
            cached = z_cache.get(key)
            if cached is None:
                ang = (TWO_PI_OVER_MOD * float(key)) * u64
                cached = torch.complex(torch.cos(ang), torch.sin(ang))
                z_cache[key] = cached
            return cached

        # (a) 同频耦合：ω_a = f, ω_b = ±f
        for f in freq_list:
            z_c = z_of(f)
            e_sum = (
                torch.einsum("na,nb,nr->abr", z_c, z_c, u_r).abs().pow(2).sum(dim=-1)
            )
            e_diff = (
                torch.einsum("na,nb,nr->abr", z_c, z_c.conj(), u_r).abs().pow(2).sum(dim=-1)
            )
            for sign, energy in ((1, e_sum), (-1, e_diff)):
                masked = energy.masked_fill(~tri, -1.0).reshape(-1)
                values, flats = torch.topk(masked, keep)
                for value, flat in zip(values.tolist(), flats.tolist()):
                    if float(value) <= 0.0:
                        continue
                    a_idx, b_idx = divmod(int(flat), dim)
                    pair_scores.append((float(value), a_idx, b_idx, sign, int(f), int(f)))
        # (b) 异频耦合：ω_a = f1, ω_b = ±f2 —— **有序**枚举全部 f1 ≠ f2。
        # sign(h_a)·sign(h_b) 这类积型交互在 8 点网格上的精确展开同时包含
        # (1,±1), (1,±3), (3,±1), (3,±3) 四个分量；只枚举 f1 < f2 会整体丢掉 (3,±1)
        # 这一"高维在前"的分量（约占该类交互 14% 能量），使泛化误差被钉死在 ≥0.5 的地板。
        for f_a in freq_list:
            za = z_of(int(f_a))
            for f_b in freq_list:
                if int(f_b) == int(f_a):
                    continue
                zb = z_of(int(f_b))
                e_het = (
                    torch.einsum("na,nb,nr->abr", za, zb, u_r).abs().pow(2).sum(dim=-1)
                )
                e_het_c = (
                    torch.einsum("na,nb,nr->abr", za, zb.conj(), u_r).abs().pow(2).sum(dim=-1)
                )
                for sign, energy in ((1, e_het), (-1, e_het_c)):
                    masked = energy.masked_fill(~tri, -1.0).reshape(-1)
                    values, flats = torch.topk(masked, keep)
                    for value, flat in zip(values.tolist(), flats.tolist()):
                        if float(value) <= 0.0:
                            continue
                        a_idx, b_idx = divmod(int(flat), dim)
                        pair_scores.append(
                            (float(value), a_idx, b_idx, sign, int(f_a), int(f_b))
                        )
        pair_scores.sort(
            key=lambda item: (-item[0], item[1], item[2], -item[3], item[4], item[5])
        )
        top_pairs = pair_scores[:4]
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
        best_axis = top_axis[0]
        kappa_focus_axis = zero_d.clone()
        kappa_focus_axis[int(best_axis[2])] = k_focus
        omega_axis = zero_d.clone()
        omega_axis[int(best_axis[2])] = float(best_axis[1])
        cands.append(
            build(omega_axis, center=c_star, kappa_axis=kappa_focus_axis)
        )
        cands.append(build(zero_d.clone(), center=c_star, kappa_axis=kappa_focus_axis))

        # 阶段门控维：残差能量加权后**最集中**（加权方差 / 总方差 最小）的活跃维。
        # 纯几何不变量（零计数、零频次、零硬编码维度名）：
        #   * 若同一「阶段」的多条轨迹共享某个坐标取值（W4 的 h_4 ∈ {0, 48, 96}），
        #     该维在残差加权下的方差严格为 0，必然排到第一；
        #   * 若残差在全维上均匀铺开（W1 的宏观连续场），所有维接近 1，排序无偏好。
        # 由它派生出「门控 × 载波」「门控 × 斜向」「门控 × 斜向 × 载波」三类联合候选，
        # 正是 ψ_m 原生能同时开启 κ_axis / κ_obl / ω 的直接产物。
        gate_dims: List[int] = []
        w_sum = float(resid_mag.sum().item())
        if w_sum > 0.0:
            conc: List[Tuple[float, int]] = []
            for d in range(dim):
                if not bool(active[d]):
                    continue
                col = u64[:, d]
                var_all = float(col.var(unbiased=False).item())
                if var_all <= 1e-9:
                    continue
                mu = float((col * resid_mag).sum().item() / w_sum)
                var_w = float((resid_mag * (col - mu) ** 2).sum().item() / w_sum)
                conc.append((var_w / var_all, d))
            conc.sort(key=lambda it: (it[0], it[1]))
            gate_dims = [d for _c, d in conc[:2]]
        for d_gate in gate_dims:
            k_gate = zero_d.clone()
            k_gate[d_gate] = k_focus
            cands.append(build(zero_d.clone(), center=c_star, kappa_axis=k_gate))
            for _s, f, d_c in top_axis[:2]:
                if int(d_c) == int(d_gate):
                    continue
                omega = zero_d.clone()
                omega[int(d_c)] = float(f)
                cands.append(build(omega, center=c_star, kappa_axis=k_gate))
            for a_idx, b_idx, sign in oblique_specs[:1]:
                if int(d_gate) in (a_idx, b_idx):
                    continue
                a_row = zero_d.clone()
                a_row[a_idx] = 1.0
                a_row[b_idx] = float(sign)
                obj_a = zero_a.clone()
                obj_a[0] = a_row
                obj_k = zero_k.clone()
                obj_k[0] = float(self._oblique_kappa_estimate(u64, resid_mag, a_row, c_star))
                cands.append(
                    build(
                        zero_d.clone(),
                        center=c_star,
                        kappa_axis=k_gate,
                        oblique_a=obj_a,
                        kappa_obl=obj_k,
                    )
                )
                for _s2, f2, d_c2 in top_axis[:1]:
                    if int(d_c2) in (int(d_gate), a_idx, b_idx):
                        continue
                    omega2 = zero_d.clone()
                    omega2[int(d_c2)] = float(f2)
                    cands.append(
                        build(
                            omega2,
                            center=c_star,
                            kappa_axis=k_gate,
                            oblique_a=obj_a,
                            kappa_obl=obj_k,
                        )
                    )

        # ------------------------------------------------------------ 候选 D
        # 结晶粒子只在活跃维上长出 κ：死维（样本间恒定）没有任何信息可学，
        # 给它 κ 只会让扩散噪声把粒子信号自我衰减掉，并把「有界支撑」判据无谓地拉长。
        if sigma <= 8.0 and n > 1 and bool(active.any()):
            active_f = active.to(torch.float64)
            d_sin2 = (torch.sin(PI_OVER_MOD * (u64 - c_star)).pow(2) * active_f).sum(dim=1)
            d_sin2 = d_sin2.clone()
            d_sin2[i_star] = float("inf")
            d_nn = float(d_sin2.min().item())
            k_particle = -2.0 * math.log(max(self.eta_final, 1e-12)) / max(0.25, d_nn)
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
        """扩散 VarPro 可微精调：内层一步闭式解全可微，外层 Adam 更新波包几何参数。

        四处关键修正（全部来自对 Stage-5 前两轮实测的第一性原理复盘）：
        1. **每步重采样扩散噪声**（梯度用），但**快照判据用固定验证批**：
           原实现拿「当前随机噪声批次上的 loss」跨步比较，等价于挑选「恰好抽到低噪声的那一步」，
           在 σ=40/20 时噪声方差远大于真实改进量，会选出走歪的参数。
        2. **四重结构支撑掩码**：κ_axis / ω / oblique_a / κ_obl 的梯度全部乘上各自孕育时冻结的
           支撑掩码，纯载波永远不会被污染成病态局域粒子，噪声维永不长出假频率。
        3. **centers 只对聚焦波包开放**：纯全局载波的 centers 只是相位平移，完全被闭式 cos/sin
           权重吸收，让 Adam 推它只会引入数值抖动；只有真正带 κ 的聚焦波包才需要移动中心。
        4. **收口阶段直接用 eta_final**：原先 σ=0 阶段按 eta=0 精调、收口时突跳到 eta=0.05，
           等于把训练目标与验收目标错位（误差断崖）。现在最后一阶段全程用 eta_final 精调。
        """
        if self.varpro_steps <= 0 or len(layer) == 0:
            return {}
        clock = time
        started = clock.time()
        eta_ref = (
            float(self.eta_final)
            if int(stage_idx) >= len(self.sigma_schedule) - 1
            else 0.0
        )
        params = layer._params()
        for p in params:
            p.requires_grad_(True)
        focus = (
            (layer.kappa_axis.clamp(min=0.0) > 0.0).any(dim=-1)
            | (layer.kappa_obl.clamp(min=0.0) > 0.0).any(dim=-1)
        ).to(torch.float64).unsqueeze(-1)
        opt = torch.optim.Adam(
            [
                {"params": [layer.centers], "lr": self.lr * 4.0},
                {
                    "params": [
                        layer.omega,
                        layer.kappa_axis,
                        layer.oblique_a,
                        layer.kappa_obl,
                    ],
                    "lr": self.lr,
                },
            ]
        )
        eye = torch.eye(2 * layer.num_packets, dtype=torch.float64, device=self.device)
        # 固定验证批（同一阶段内不变）：只用来做「快照好不好」的确定性判决。
        u_val, v_val = self._diffused_batch(
            u_u, v_u, float(sigma), 5551 + int(stage_idx) * 17011
        )
        val_rows = float(u_val.shape[0])
        best_state: Optional[List[torch.Tensor]] = None
        best_loss = float("inf")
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
            if self.grid_reg > 0.0:
                loss = loss + self.grid_reg * (
                    torch.sin(math.pi * layer.omega).pow(2).sum()
                    + torch.sin(math.pi * layer.oblique_a).pow(2).sum()
                )
            loss.backward()
            for param, mask in (
                (layer.omega, layer.omega_mask),
                (layer.kappa_axis, layer.kappa_mask),
                (layer.oblique_a, layer.oblique_mask),
                (layer.kappa_obl, layer.kappa_obl_mask),
            ):
                if param.grad is not None:
                    param.grad.mul_(mask)
            if layer.centers.grad is not None:
                layer.centers.grad.mul_(focus)
            opt.step()
            with torch.no_grad():
                layer.kappa_axis.clamp_(min=0.0)
                layer.kappa_obl.clamp_(min=0.0)
                layer.kappa_axis.mul_((layer.kappa_axis >= 1e-3).to(torch.float64))
                layer.kappa_obl.mul_((layer.kappa_obl >= 1e-3).to(torch.float64))
                layer.omega.mul_((layer.omega.abs() >= 1e-3).to(torch.float64))
                phi_v = layer.features(u_val, eta=eta_ref)
                gram_v = (phi_v.t() @ phi_v) / val_rows + self.ridge * eye
                weights_v = torch.linalg.solve(gram_v, (phi_v.t() @ v_val) / val_rows)
                value = float(((phi_v @ weights_v - v_val) ** 2).mean().item())
            if value < best_loss - 1e-12:
                best_loss = value
                best_state = layer.snapshot_params()
        if best_state is not None:
            layer.load_params(best_state)
        for p in params:
            p.requires_grad_(False)
        return {
            "steps": int(self.varpro_steps),
            "sigma": float(sigma),
            "eta": float(eta_ref),
            "best_loss": None if best_loss == float("inf") else float(best_loss),
            "wall_seconds": round(clock.time() - started, 3),
        }









