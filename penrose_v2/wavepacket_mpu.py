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
    groups: Dict[bytes, List[int]] = {}
    for row in range(int(host_u.shape[0])):
        groups.setdefault(host_u[row].numpy().tobytes(), []).append(row)
    if not groups:
        return (
            torch.zeros((0, int(host_u.shape[1])), dtype=torch.int8, device=device),
            torch.zeros((0, int(host_v.shape[1])), dtype=torch.float64, device=device),
        )
    u_rows: List[torch.Tensor] = []
    v_rows: List[torch.Tensor] = []
    for key in sorted(groups.keys()):
        rows = torch.as_tensor(groups[key], dtype=torch.int64)
        u_rows.append(host_u.index_select(0, rows[:1])[0])
        v_rows.append(host_v.index_select(0, rows).mean(dim=0))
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

    def localized_forward(
        self,
        h: torch.Tensor,
        kappa_thresh: float = 1e-3,
        eta: Optional[float] = None,
    ) -> torch.Tensor:
        """只累加局域粒子波包（Σκ > kappa_thresh）的贡献，用于真真空零尾噪验证。"""
        mask = self.packet_kappa_total() > float(kappa_thresh)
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
            "localized_packets": int((self.packet_kappa_total() > 1e-3).sum().item())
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
        self.seed = int(seed)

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
        """确定性对偶噪声批次：一次性生成 [S·N, D] 噪声坐标与配对目标（σ=0 时退回清洁集）。"""
        n = int(u_u.shape[0])
        if sigma <= 0.0 or self.mc_pairs <= 0:
            return u_u, v_u
        gen = torch.Generator(device=u_u.device)
        gen.manual_seed(self.seed * 7919 + int(round(float(sigma) * 1000.0)) + int(tag))
        eps = torch.randn(
            (self.mc_pairs, n, self.dim), generator=gen, dtype=torch.float64, device=u_u.device
        ) * float(sigma)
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
        """残差驱动孕育：构造 4 类统一基元候选，用同一把尺子（一步闭式 VarPro 误差）选出最优。"""
        resid = layer.solve_closed_form(u_u, v_u, eta=0.0)
        if int(resid.numel()) == 0:
            return None
        u_b, v_b = self._diffused_batch(u_u, v_u, sigma, tag)
        base_err = self._closed_form_error(layer, u_b, v_b)
        candidates, top_pairs, top_axis = self._candidates(layer, u_u, resid, sigma)
        best: Optional[Dict[str, torch.Tensor]] = None
        best_err = base_err
        for cand in candidates:
            err = self._closed_form_error(layer, u_b, v_b, extra=cand)
            if err < best_err - 1e-5:
                best_err = err
                best = cand
        return best

    def _closed_form_error(
        self,
        layer: TorusWavepacketLayer,
        u_b: torch.Tensor,
        v_b: torch.Tensor,
        extra: Optional[Dict[str, torch.Tensor]] = None,
    ) -> float:
        """临时并入一颗候选，求一步闭式 VarPro 解的均方误差，随后原样弹回（纯函数式试算）。"""
        pushed = extra is not None
        if pushed:
            assert extra is not None
            layer.append_packet(**extra)
        try:
            phi = layer.features(u_b, eta=0.0)
            scale = float(max(1, int(u_b.shape[0])))
            eye = torch.eye(2 * layer.num_packets, dtype=torch.float64, device=self.device)
            gram = (phi.t() @ phi) / scale + self.ridge * eye
            weights = torch.linalg.solve(gram, (phi.t() @ v_b) / scale)
            pred = phi @ weights
            return float(((pred - v_b) ** 2).mean().item())
        finally:
            if pushed:
                layer.centers = layer.centers[:-1]
                layer.omega = layer.omega[:-1]
                layer.kappa_axis = layer.kappa_axis[:-1]
                layer.oblique_a = layer.oblique_a[:-1]
                layer.kappa_obl = layer.kappa_obl[:-1]
                layer.weights = layer.weights[: 2 * layer.num_packets]
    def _candidates(
        self,
        layer: TorusWavepacketLayer,
        u_u: torch.Tensor,
        resid: torch.Tensor,
        sigma: float,
    ) -> Tuple[
        List[Dict[str, torch.Tensor]],
        List[Tuple[float, int, int, int, int]],
        List[Tuple[float, int, int]],
    ]:
        """四类统一基元候选（A 单轴波 / B 跨维耦合波 / C 斜向聚焦 / D 全维结晶粒子）。"""
        dim = self.dim
        num_obl = self.num_oblique
        dev = self.device
        n = int(u_u.shape[0])
        zero_d = torch.zeros(dim, dtype=torch.float64, device=dev)
        zero_a = torch.zeros((num_obl, dim), dtype=torch.float64, device=dev)
        zero_k = torch.zeros((num_obl,), dtype=torch.float64, device=dev)
        u64 = u_u.to(torch.float64)
        cands: List[Dict[str, torch.Tensor]] = []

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
            cands.append(
                {
                    "center": zero_d.clone(),
                    "omega": omega,
                    "kappa_axis": zero_d.clone(),
                    "oblique_a": zero_a.clone(),
                    "kappa_obl": zero_k.clone(),
                }
            )

        # ------------------------------------------------------------ 候选 B
        rank = int(min(8, dim, n))
        u_r = torch.linalg.svd(resid, full_matrices=False).U[:, :rank].to(
            torch.complex128
        )  # [N, r]
        tri = torch.triu(torch.ones((dim, dim), dtype=torch.bool, device=dev), diagonal=1)
        keep = int(min(2, max(1, int(tri.sum().item()))))
        pair_scores: List[Tuple[float, int, int, int, int]] = []
        for f in [ff for ff in freqs if ff <= 4]:
            ang = (TWO_PI_OVER_MOD * float(f)) * u64
            z_c = torch.complex(torch.cos(ang), torch.sin(ang))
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
                    pair_scores.append((float(value), a_idx, b_idx, sign, int(f)))
        pair_scores.sort(key=lambda item: (-item[0], item[1], item[2], -item[3], item[4]))
        top_pairs = pair_scores[:4]
        for _score, a_idx, b_idx, sign, f in top_pairs:
            omega = zero_d.clone()
            omega[a_idx] = float(f)
            omega[b_idx] = float(sign * f)
            cands.append(
                {
                    "center": zero_d.clone(),
                    "omega": omega,
                    "kappa_axis": zero_d.clone(),
                    "oblique_a": zero_a.clone(),
                    "kappa_obl": zero_k.clone(),
                }
            )
        # ------------------------------------------------------------ 候选 C
        i_star = int(torch.argmax((resid ** 2).sum(dim=1)).item())
        c_star = u64[i_star].clone()
        sigma_eff = min(max(float(sigma), 8.0), 64.0)
        k_focus = 1.0 / max(math.sin(PI_OVER_MOD * sigma_eff) ** 2, 1e-6)
        if num_obl > 0:
            for _score, a_idx, b_idx, sign, _f in top_pairs[:2]:
                a_row = zero_d.clone()
                a_row[a_idx] = 1.0
                a_row[b_idx] = float(sign)
                obj_a = zero_a.clone()
                obj_a[0] = a_row
                obj_k = zero_k.clone()
                obj_k[0] = k_focus
                cands.append(
                    {
                        "center": c_star.clone(),
                        "omega": zero_d.clone(),
                        "kappa_axis": zero_d.clone(),
                        "oblique_a": obj_a,
                        "kappa_obl": obj_k,
                    }
                )
        best_axis = top_axis[0]
        kappa_focus_axis = zero_d.clone()
        kappa_focus_axis[int(best_axis[2])] = k_focus
        omega_axis = zero_d.clone()
        omega_axis[int(best_axis[2])] = float(best_axis[1])
        cands.append(
            {
                "center": c_star.clone(),
                "omega": omega_axis,
                "kappa_axis": kappa_focus_axis.clone(),
                "oblique_a": zero_a.clone(),
                "kappa_obl": zero_k.clone(),
            }
        )
        cands.append(
            {
                "center": c_star.clone(),
                "omega": zero_d.clone(),
                "kappa_axis": kappa_focus_axis.clone(),
                "oblique_a": zero_a.clone(),
                "kappa_obl": zero_k.clone(),
            }
        )

        # ------------------------------------------------------------ 候选 D
        if sigma <= 8.0 and n > 1:
            d_sin2 = torch.sin(PI_OVER_MOD * (u64 - c_star)).pow(2).sum(dim=1)
            d_sin2 = d_sin2.clone()
            d_sin2[i_star] = float("inf")
            d_nn = float(d_sin2.min().item())
            k_particle = -2.0 * math.log(max(self.eta_final, 1e-12)) / max(0.25, d_nn)
            cands.append(
                {
                    "center": c_star.clone(),
                    "omega": zero_d.clone(),
                    "kappa_axis": torch.full(
                        (dim,), float(k_particle), dtype=torch.float64, device=dev
                    ),
                    "oblique_a": zero_a.clone(),
                    "kappa_obl": zero_k.clone(),
                }
            )
        return cands, top_pairs, top_axis
    # ------------------------------------------------------------------ VarPro
    def _refine_varpro(
        self,
        layer: TorusWavepacketLayer,
        u_u: torch.Tensor,
        v_u: torch.Tensor,
        sigma: float,
        stage_idx: int,
    ) -> Dict[str, object]:
        """扩散 VarPro 可微精调：内层一步闭式解全可微，外层 Adam 更新波包几何参数。"""
        if self.varpro_steps <= 0 or len(layer) == 0:
            return {}
        clock = time
        started = clock.time()
        params = layer._params()
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=self.lr)
        u_b, v_b = self._diffused_batch(u_u, v_u, float(sigma), 977 + int(stage_idx))
        rows = float(u_b.shape[0])
        eye = torch.eye(2 * layer.num_packets, dtype=torch.float64, device=self.device)
        best_state: Optional[List[torch.Tensor]] = None
        best_loss = float("inf")
        for _step in range(self.varpro_steps):
            opt.zero_grad(set_to_none=True)
            phi = layer.features(u_b, eta=0.0)
            gram = (phi.t() @ phi) / rows + self.ridge * eye
            weights = torch.linalg.solve(gram, (phi.t() @ v_b) / rows)
            pred = phi @ weights
            loss = ((pred - v_b) ** 2).mean()
            loss = loss + self.l1_omega * layer.omega.abs().sum()
            loss = loss + self.l1_a * layer.oblique_a.abs().sum()
            loss = loss + self.l1_kappa * layer.kappa_axis.clamp(min=0.0).sum()
            if self.grid_reg > 0.0:
                loss = loss + self.grid_reg * (
                    torch.sin(math.pi * layer.omega).pow(2).sum()
                    + torch.sin(math.pi * layer.oblique_a).pow(2).sum()
                )
            loss.backward()
            opt.step()
            with torch.no_grad():
                layer.kappa_axis.clamp_(min=0.0)
                layer.kappa_obl.clamp_(min=0.0)
            value = float(loss.item())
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
            "best_loss": None if best_loss == float("inf") else float(best_loss),
            "wall_seconds": round(clock.time() - started, 3),
        }









