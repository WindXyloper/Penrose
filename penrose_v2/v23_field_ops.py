#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.3-alpha —— 三根支柱的核心原语（在线残差波包写 / 几何刚度弹性链 / 两层半格编译）
================================================================================

本模块**只组合既有已核验基元**，不引入任何新的数值内核：

* 唯一统一基元仍是 `TorusWavepacketLayer`（`ψ_m = E·exp(i·(2π/256)⟨ω, h−c⟩)`）；
* 整机仍是 `PenroseV2Machine`（`ModularField` 适配器把 int8 量化权柄交还引擎）；
* 规范化去重仍是 `canonicalize_unique_samples`（零频次 / 零顺序的唯一入口）。

三个类
------
1. `SessionWavepacketWriter`   —— 符号盲 MPU 在线 S3 残差波包写（`dim` 维原生波包层，零 Trie）；
2. `GeometricStiffnessElasticChain` —— 零 BPTT / 零频次的纯几何刚度残差归因；
3. `TwoLevelKnowledgeLedger`   —— 外层挂载集 + 测度空间稀疏凸编译 + 隐原子自动凋亡。

三个工具函数
------------
* `append_wavepacket_preserving_weights` —— 绕过 `append_packet` 的「整张权重表被清零」陷阱；
* `smooth_torus_diff` —— 严格 256 周期的光滑有符号差（仅用于可微松弛 / 核距离）；
* `solve_group_lasso_fista` —— 严格凸（Group-L1 + Ridge）确定性 FISTA 主求解器。

铁律（与 `wavepacket_layer` 逐字一致）
------------------------------------
1. 零激活函数：非负截断一律 `torch.clamp(..., min=0.0)`，平方一律 `x * x`；
2. 零计数 / 零频次 / 零顺序：一切样本入口先经 `canonicalize_unique_samples`；
3. 环面严格周期：真实推理与残差一律走整数 `torus_diff` / `torus_add`，
   `smooth_torus_diff` 只在「需要梯度」的松弛路径上使用。
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .sequence_trainer import ModularField
from .torus_math import torus_add, torus_diff
from .wavepacket_algebra import packet_key
from .wavepacket_layer import (
    TWO_PI_OVER_MOD,
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)

_TINY = 1e-24
_MOD = 256.0


# ---------------------------------------------------------------------------- #
# 3.1 工具函数
# ---------------------------------------------------------------------------- #
def append_wavepacket_preserving_weights(
    layer: TorusWavepacketLayer,
    center: torch.Tensor,
    omega: torch.Tensor,
    kappa_axis: torch.Tensor,
    oblique_a: torch.Tensor,
    kappa_obl: torch.Tensor,
    cos_weight: torch.Tensor,
    sin_weight: Optional[torch.Tensor] = None,
    geometric_gate: bool = False,
) -> int:
    """
    追加 1 颗基元，同时**保留**已有全部波包的谱载荷。

    背景（必避坑）：`TorusWavepacketLayer.append_packet` 每次调用都会把
    `layer.weights` 整个重置成 `zeros(2*M_new, D)`（`wavepacket_layer.py:221`）。
    若直接用它做增量写，每次写入都会把会话层已学到的全部载荷清零，
    「在线残差覆写」于是退化成「只有最后一颗波包有效」。

    本函数的还原律严格是**行切分**：旧权重 `[2*M_old, D]` 的前 `M_old` 行是 cos 通道、
    后 `M_old` 行是 sin 通道，新波包的两行分别插在 `M_old` 与 `2*M_new-1` 位置。

    返回新波包索引 `M_old`。
    """
    m_old = int(layer.num_packets)
    old_w = layer.weights.detach().clone()
    layer.append_packet(
        center=center,
        omega=omega,
        kappa_axis=kappa_axis,
        oblique_a=oblique_a,
        kappa_obl=kappa_obl,
        geometric_gate=geometric_gate,
    )
    m_new = int(layer.num_packets)
    if m_new != m_old + 1:
        raise RuntimeError("append_packet 未按预期只增加 1 颗波包。")
    device = layer.device
    dim = int(layer.dim)
    cos_vec = cos_weight.to(torch.float64).reshape(dim).to(device)
    with torch.no_grad():
        if m_old > 0:
            layer.weights[:m_old] = old_w[:m_old]
            layer.weights[m_new : m_new + m_old] = old_w[m_old:]
        layer.weights[m_old] = cos_vec
        if sin_weight is not None:
            layer.weights[2 * m_new - 1] = sin_weight.to(torch.float64).reshape(dim).to(device)
    return m_old


def smooth_torus_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    r"""
    256 周期光滑有符号环面差（坐标单位，可微，零激活函数）：

        smooth_torus_diff(a, b) = (256 / 2π) · sin(2π(a − b)/256)

    与 v2.3 规格给出的 `(256/π)·sin(π(a−b)/256)` 的差异及理由（如实记录）：
    后者在 `a → a + 256` 下是**反周期**的（`sin(πΔ/256 + π) = −sin(πΔ/256)`），
    周期为 512，因此它不可能是 mod-256 整数差 `torus_diff` 的连续延拓；
    本实现取 2π 版本，严格 256 周期，且在 Δ = 0 处一阶导数严格为 1（= Δ + O(Δ³)）。

    近场（|Δ| ≤ 16）误差 < 1 %；远场（|Δ| → 64）有 ~20 % 压缩（sin 固有饱和），
    因此它只用于两处：几何刚度核距离、松弛能量的光滑残差项。真实 int8 推理与
    残差一律走整数 `torus_diff`。
    """
    return (_MOD / (2.0 * math.pi)) * torch.sin(TWO_PI_OVER_MOD * (a - b))


# ---------------------------------------------------------------------------- #
# 3.2 类 1：SessionWavepacketWriter
# ---------------------------------------------------------------------------- #
class SessionWavepacketWriter:
    r"""
    符号盲 `MPU` 在线 $S_3$ 残差波包写入器（零任务知识、零 Trie、零额外存储）。

    硬件模型
    --------
    会话层 $S_3$ 就是一颗原生 `TorusWavepacketLayer`：写 = 追加一颗
    $\omega \equiv 0$ 的纯包络基元，载荷 = 「此刻总场预测」与「真实落点」之间的
    **精确环面残差**：

        δv = torus_diff(h_now, u) − [ Φ_{S_1}(u) + Φ_{S_3}(u) ]

    * `δv` 的最大分量 < `residual_tol`（0.5，与 int8 取整死区严格对齐）⇒ **天然幂等**，
      同一几何第二次写入什么也不做；
    * 同几何（ω≡0 且 centers / kappa_axis 逐元素相等）再次写入 = **就地残差叠加**
      （饥饿 → 吃饱的零膨胀覆写）；
    * 尺度 κ 不是自由超参，而是**从 S1 现场继承**：取 `u` 处包络幅值
      $e_m=\sqrt{\phi_m^2+\phi_{M+m}^2}$ 最大的那颗**局域波包**的 $\kappa_{axis}$，
      因此 S3 自动获得与它要覆盖的 S1 概念同尺度的支撑
      （0 维点写对照见 `inherit_kappa=False`）。
    """

    def __init__(
        self,
        dim: int,
        num_oblique: int = 0,
        eta: float = 0.05,
        default_point_kappa: float = 12.0,
        inherit_kappa: bool = True,
        residual_tol: float = 0.5,
        ridge: float = 1e-6,
        device: str = "cpu",
    ) -> None:
        self.dim = int(dim)
        self.num_oblique = int(max(0, num_oblique))
        self.eta = float(eta)
        self.default_point_kappa = float(default_point_kappa)
        self.inherit_kappa = bool(inherit_kappa)
        self.residual_tol = float(residual_tol)
        self.ridge = float(ridge)
        self.device = torch.device(device)
        self.ctx_layer = self._blank_layer()
        self.h_anchor: Optional[torch.Tensor] = None
        self.write_log: List[Dict[str, object]] = []

    # ------------------------------------------------------------------ 结构
    def _blank_layer(self) -> TorusWavepacketLayer:
        return TorusWavepacketLayer(
            self.dim,
            num_oblique=self.num_oblique,
            eta=self.eta,
            ridge=self.ridge,
            device=str(self.device),
        )

    def _blank_oblique(self) -> torch.Tensor:
        return torch.zeros((self.num_oblique, self.dim), dtype=torch.float64, device=self.device)

    def _zero_obl(self) -> torch.Tensor:
        return torch.zeros((self.num_oblique,), dtype=torch.float64, device=self.device)

    def _zero_vec(self) -> torch.Tensor:
        return torch.zeros(self.dim, dtype=torch.float64, device=self.device)

    def reset(self) -> None:
        """清空会话层与全部硬件链接寄存器（S1 零污染的复位口径）。"""
        self.ctx_layer = self._blank_layer()
        self.h_anchor = None
        self.write_log = []

    def latch_anchor(self, h: torch.Tensor) -> None:
        """锁存唯一硬件链接寄存器 `h_anchor`（int8 `[D]`）。"""
        self.h_anchor = h.detach().to(torch.int8).to(self.device).reshape(self.dim).clone()

    # ------------------------------------------------------------------ 继承
    def infer_active_kappa(
        self, base_layer: Optional[TorusWavepacketLayer], u_anchor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """符号盲尺度继承律：返回 `(kappa_axis, oblique_a, kappa_obl)`。"""
        iso_kappa = torch.full(
            (self.dim,), float(self.default_point_kappa), dtype=torch.float64, device=self.device
        )
        iso_oblique = self._blank_oblique()
        iso_k_obl = self._zero_obl()
        if not self.inherit_kappa or base_layer is None or int(base_layer.num_packets) == 0:
            return iso_kappa, iso_oblique, iso_k_obl
        query = u_anchor.to(torch.float64).to(self.device).reshape(1, self.dim)
        phi = base_layer.features(query)
        m = int(base_layer.num_packets)
        real = phi[0, :m]
        imag = phi[0, m:]
        envelope = torch.sqrt(real * real + imag * imag)
        localized = base_layer.packet_kappa_total() > 0.0
        selected = (envelope > 0.0) & localized.to(torch.bool)
        if not bool(selected.any()):
            return iso_kappa, iso_oblique, iso_k_obl
        masked = torch.where(selected, envelope, torch.full_like(envelope, -1.0))
        best = float(masked.max().item())
        winners = torch.nonzero(masked >= best - 1e-15, as_tuple=False).reshape(-1)
        idx = int(winners[0].item())  # 平局取最小下标：严格确定性
        kappa = base_layer.kappa_axis[idx].clamp(min=0.0).clone().to(self.device)
        k_obl = base_layer.kappa_obl[idx].clamp(min=0.0).clone().to(self.device)
        oblique = base_layer.oblique_a[idx].clone().to(self.device)
        # 斜向槽数对齐：不足补 0，超出截断（几何尺度只沿用公共前缀）
        n_base = int(base_layer.num_oblique)
        if n_base < self.num_oblique:
            pad = self.num_oblique - n_base
            oblique = torch.cat(
                [oblique, torch.zeros((pad, self.dim), dtype=torch.float64, device=self.device)],
                dim=0,
            )
            k_obl = torch.cat(
                [k_obl, torch.zeros((pad,), dtype=torch.float64, device=self.device)], dim=0
            )
        elif n_base > self.num_oblique:
            oblique = oblique[: self.num_oblique]
            k_obl = k_obl[: self.num_oblique]
        return kappa, oblique, k_obl
    # ------------------------------------------------------------------ 写
    def _signature_index(self, center: torch.Tensor, kappa_axis: torch.Tensor) -> Optional[int]:
        """查同几何签名（`ω ≡ 0` 且 centers / kappa_axis 逐元素相等）的波包下标。"""
        layer = self.ctx_layer
        if int(layer.num_packets) == 0:
            return None
        omega_zero = layer.omega.abs().sum(dim=-1) == 0.0
        probe_c = center.to(torch.float64).reshape(1, self.dim)
        probe_k = kappa_axis.to(torch.float64).reshape(1, self.dim)
        hit_center = (layer.centers - probe_c).abs().max(dim=-1).values < 1e-9
        hit_kappa = (layer.kappa_axis - probe_k).abs().max(dim=-1).values < 1e-9
        hit = omega_zero & hit_center & hit_kappa
        if not bool(hit.any()):
            return None
        return int(torch.nonzero(hit, as_tuple=False)[0].item())

    def commit_residual(
        self,
        base_layer: Optional[TorusWavepacketLayer],
        h_now: torch.Tensor,
        h_anchor: Optional[torch.Tensor] = None,
        override_kappa_axis: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """纯几何残差写定律（天然幂等 + 同签名就地叠加）。"""
        anchor = self.h_anchor if h_anchor is None else h_anchor
        if anchor is None:
            return {"written": False, "reason": "no_anchor"}
        u = anchor.detach().to(torch.int8).to(self.device).reshape(self.dim)
        u_f = u.to(torch.float64)
        total = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        if base_layer is not None and int(base_layer.num_packets) > 0:
            total = total + base_layer.forward(u_f).reshape(self.dim).to(self.device)
        if int(self.ctx_layer.num_packets) > 0:
            total = total + self.ctx_layer.forward(u_f).reshape(self.dim).to(self.device)
        desired = torus_diff(h_now.detach().to(torch.int8).to(self.device), u).to(torch.float64)
        delta_v = desired - total
        max_residual = float(delta_v.abs().max().item())
        if max_residual < float(self.residual_tol):
            record = {
                "written": False,
                "reason": "zero_residual",
                "max_residual": max_residual,
                "num_ctx_packets": int(self.ctx_layer.num_packets),
            }
            self.write_log.append(dict(record))
            return record
        if override_kappa_axis is not None:
            kappa = override_kappa_axis.to(torch.float64).reshape(self.dim).to(self.device)
            oblique, k_obl = self._blank_oblique(), self._zero_obl()
        else:
            kappa, oblique, k_obl = self.infer_active_kappa(base_layer, u_f)
        idx = self._signature_index(u_f, kappa)
        if idx is None:
            append_wavepacket_preserving_weights(
                self.ctx_layer,
                center=u_f,
                omega=self._zero_vec(),
                kappa_axis=kappa,
                oblique_a=oblique,
                kappa_obl=k_obl,
                cos_weight=delta_v,
            )
            mode = "appended"
        else:
            with torch.no_grad():
                self.ctx_layer.weights[idx] = self.ctx_layer.weights[idx] + delta_v
            mode = "merged_in_place"
        record = {
            "written": True,
            "mode": mode,
            "num_ctx_packets": int(self.ctx_layer.num_packets),
            "max_residual": max_residual,
            "active_kappa_dims": int((kappa > 0.0).sum().item()),
        }
        self.write_log.append(dict(record))
        return record

    def commit_flag_pulse(
        self,
        center: torch.Tensor,
        kappa_axis: torch.Tensor,
        payload: torch.Tensor,
        kappa_obl: Optional[torch.Tensor] = None,
        oblique_a: Optional[torch.Tensor] = None,
        replace_existing: bool = False,
    ) -> Dict[str, object]:
        """
        指认脉冲写（`V1-B` 的 S3 定律）：载荷是**显式几何标志**而非状态残差。

        `commit_residual` 的语义是「把状态搬到 h_now」，适合 S1 → S3 的概念残差；
        而相等性比较需要的是「在同一几何处恒定吐一个 +64 标志」，两者并不相同
        （残差写会在比较拍把相位推进一起抵消掉）。本方法保持**同签名幂等**
        （set 语义：重复写不做任何事）。

        `replace_existing=True` 时，会话层**只保留一颗**指认波包（新几何就地覆盖旧几何）：
        比较拍的状态里只有 `code(b)`，若同时存在多颗「历史 a 的指认波包」，
        任何「b 恰好等于某个历史 a」都会被误判成匹配 —— 那不是 `b == a`，
        而是 `b ∈ 历史 a 集合`。会话层保存的只能是**当前这一个** a 的几何副本。
        """
        kappa = kappa_axis.to(torch.float64).reshape(self.dim).to(self.device)
        index = self._signature_index(center, kappa)
        if index is not None:
            record = {
                "written": False,
                "reason": "same_signature",
                "num_ctx_packets": int(self.ctx_layer.num_packets),
            }
            self.write_log.append(dict(record))
            return record
        if replace_existing and int(self.ctx_layer.num_packets) > 0:
            with torch.no_grad():
                self.ctx_layer.centers[0] = (
                    center.to(torch.float64).reshape(self.dim).to(self.device)
                )
                self.ctx_layer.weights[0] = (
                    payload.to(torch.float64).reshape(self.dim).to(self.device)
                )
                self.ctx_layer.weights[int(self.ctx_layer.num_packets)] = torch.zeros(
                    self.dim, dtype=torch.float64, device=self.device
                )
            record = {
                "written": True,
                "mode": "replaced_in_place",
                "num_ctx_packets": int(self.ctx_layer.num_packets),
            }
            self.write_log.append(dict(record))
            return record
        append_wavepacket_preserving_weights(
            self.ctx_layer,
            center=center.to(torch.float64).reshape(self.dim).to(self.device),
            omega=self._zero_vec(),
            kappa_axis=kappa,
            oblique_a=self._blank_oblique() if oblique_a is None else oblique_a,
            kappa_obl=self._zero_obl() if kappa_obl is None else kappa_obl,
            cos_weight=payload.to(torch.float64).reshape(self.dim).to(self.device),
        )
        record = {
            "written": True,
            "mode": "appended",
            "num_ctx_packets": int(self.ctx_layer.num_packets),
        }
        self.write_log.append(dict(record))
        return record

    def as_field(self) -> ModularField:
        """把 S3 直接挂到原生真机：`machine.attach_ctx_field(writer.as_field())`。"""
        return ModularField(self.ctx_layer)


# ---------------------------------------------------------------------------- #
# 3.3 类 2：GeometricStiffnessElasticChain
# ---------------------------------------------------------------------------- #
class GeometricStiffnessElasticChain:
    r"""
    带纯几何刚度的弹性微链归因器（零 BPTT、零频次计数、零随机源）。

    刚度定律
    --------
    对**去重后**的约束锚点集 $\{u_i\}$，任一点 $p$ 的局域约束密度是

        w_i(p) = clamp(1 − r_i/R_stiff, min=0)² ,   r_i = ‖smooth_torus_diff(p, u_i)‖
        s(p)   = Σ_i w_i(p)²
        K(p)   = k_floor + stiffness_gain · s(p)

    * 三条互异约束在枢纽 $z_2$ 邻域汇聚 ⇒ $s(z_2)\approx 1.4$，$K(z_2)\sim 290$；
      上游仅一条软约束 ⇒ $s(z_1)\ll s(z_2)$，$K(z_1)\approx$ `k_floor`；
    * 把同一条约束复制 100 遍乱序：`canonicalize_unique_samples` 逐 bit 还原同一个
      $u_{uniq}$ ⇒ $s(p)$、$K(p)$ 逐 bit 不变（**零频次红线**的机械保障）。

    能量
    ----
    固定 $z_0, z_T$，只优化中间纯隐点：

        E(z_mid) = Σ_{k<T} K(z_k) · ‖ (z_{k+1} − z_k) − Φ_frozen(z_k) ‖₂²

    `K(z_k)` 按权重（detach）参与，不向坐标反传；`Φ_frozen` 的梯度只流向 `z_k`
    （波包层参数严格冻结，绝不更新）。
    """

    def __init__(
        self,
        dim: int,
        stiffness_radius: float = 48.0,
        k_floor: float = 1.0,
        stiffness_gain: float = 200.0,
        use_stiffness: bool = True,
        device: str = "cpu",
    ) -> None:
        self.dim = int(dim)
        self.stiffness_radius = float(stiffness_radius)
        self.k_floor = float(k_floor)
        self.stiffness_gain = float(stiffness_gain)
        self.use_stiffness = bool(use_stiffness)
        self.device = torch.device(device)

    # ------------------------------------------------------------------ 刚度
    def build_unique_anchors(
        self, ref_u: torch.Tensor, ref_v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """零频次红线入口：先无条件去重 + 字典序排序。"""
        u_uniq, v_uniq = canonicalize_unique_samples(ref_u, ref_v)
        return u_uniq.to(self.device), v_uniq.to(self.device)

    def stiffness_at(
        self, points: torch.Tensor, u_uniq: torch.Tensor, v_uniq: torch.Tensor
    ) -> torch.Tensor:
        """纯几何刚度 `K(p)`（可微，零激活函数、零计数）。"""
        p = points.to(torch.float64).to(self.device)
        squeeze = p.dim() == 1
        p2 = p.reshape(1, self.dim) if squeeze else p
        if not self.use_stiffness or int(u_uniq.shape[0]) == 0:
            out = torch.full(p2.shape[:-1], self.k_floor, dtype=torch.float64, device=self.device)
            return out.reshape(()) if squeeze else out
        anchors = u_uniq.to(torch.float64).to(self.device).reshape(1, -1, self.dim)
        diff = smooth_torus_diff(p2.unsqueeze(-2), anchors)
        radius = torch.sqrt((diff * diff).sum(dim=-1) + _TINY)
        kernel = torch.clamp(1.0 - radius / self.stiffness_radius, min=0.0)
        density = (kernel * kernel * kernel * kernel).sum(dim=-1)
        out = self.k_floor + self.stiffness_gain * density
        return out.reshape(()) if squeeze else out

    # ------------------------------------------------------------------ 松弛
    def relax_chain(
        self,
        field: TorusWavepacketLayer,
        init_chain: torch.Tensor,
        target_end: torch.Tensor,
        u_uniq: torch.Tensor,
        v_uniq: torch.Tensor,
        steps: int = 250,
        lr: float = 0.8,
        detour_probe_amp: float = 28.0,
    ) -> Dict[str, object]:
        """
        冻结场上的最小作用量松弛（确定性 Adam，零随机源，`field` 参数严格冻结）。

        左端 `z_0`、右端 `z_T = target_end` 硬钉死，只优化 `z_1 … z_{T-1}`。
        返回 `relaxed_chain`（int8）、`local_pairs`（每个纯隐节点的局部目标）、
        `step_deltas`（每步位移改变量范数）、`hub_displacement`、能量前后与刚度采样。
        """
        chain = init_chain.to(torch.float64).to(self.device)
        if chain.dim() == 1:
            chain = chain.reshape(1, self.dim)
        hops = int(chain.shape[0]) - 1
        if hops < 2:
            raise ValueError("至少需要 3 个节点（T >= 2）才能松弛内部纯隐点。")
        z0 = chain[0].clone()
        z_end = target_end.to(torch.float64).to(self.device).reshape(self.dim)
        mid_init = chain[1:hops].clone()

        def _energy(mid: torch.Tensor) -> torch.Tensor:
            nodes = torch.cat(
                [z0.reshape(1, self.dim), mid, z_end.reshape(1, self.dim)], dim=0
            )
            total = torch.zeros((), dtype=torch.float64, device=self.device)
            for k in range(hops):
                z_k = nodes[k]
                stiff = self.stiffness_at(z_k.detach(), u_uniq, v_uniq)
                predicted = field.forward(z_k.reshape(1, self.dim)).reshape(self.dim)
                residual = (nodes[k + 1] - z_k) - predicted
                total = total + stiff * (residual * residual).sum()
            return total

        with torch.no_grad():
            energy_before = float(_energy(mid_init).item())
            start = mid_init.clone()
            detour_accepted = False
            detour_energy = energy_before
            if self.use_stiffness:
                best_energy = energy_before
                best = mid_init.clone()
                for axis in range(self.dim):
                    for sign in (1.0, -1.0):
                        probe = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
                        probe[axis] = sign * float(detour_probe_amp)
                        candidate = mid_init + probe.reshape(1, self.dim)
                        cand_energy = float(_energy(candidate).item())
                        if cand_energy < best_energy - 1e-12:
                            best_energy = cand_energy
                            best = candidate
                detour_energy = best_energy
                if best_energy < energy_before - 1e-12:
                    start = best
                    detour_accepted = True

        mid = start.detach().clone().requires_grad_(True)
        m1 = torch.zeros_like(mid)
        m2 = torch.zeros_like(mid)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        iters = 0
        for it in range(1, int(steps) + 1):
            loss = _energy(mid)
            grad = torch.autograd.grad(loss, mid, allow_unused=True)[0]
            if grad is None:
                break
            iters = it
            m1 = beta1 * m1 + (1.0 - beta1) * grad
            m2 = beta2 * m2 + (1.0 - beta2) * grad * grad
            m1_hat = m1 / (1.0 - beta1 ** it)
            m2_hat = m2 / (1.0 - beta2 ** it)
            with torch.no_grad():
                mid -= float(lr) * m1_hat / (torch.sqrt(m2_hat) + eps)
        with torch.no_grad():
            energy_after = float(_energy(mid).item())

        def _to_int8(x: torch.Tensor) -> torch.Tensor:
            rounded = torch.round(x.detach()).to(torch.int32)
            return torus_add(torch.zeros_like(rounded, dtype=torch.int8), rounded)

        chain_new = torch.cat(
            [z0.reshape(1, self.dim), mid.detach(), z_end.reshape(1, self.dim)], dim=0
        )
        relaxed_i8 = _to_int8(chain_new)
        init_i8 = _to_int8(chain)
        local_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for k in range(1, hops):
            step_vec = torus_diff(relaxed_i8[k + 1], relaxed_i8[k]).to(torch.float64)
            local_pairs.append((relaxed_i8[k].clone(), step_vec))
        step_deltas: List[float] = []
        for k in range(hops):
            before = torus_diff(init_i8[k + 1], init_i8[k]).to(torch.float64)
            after = torus_diff(relaxed_i8[k + 1], relaxed_i8[k]).to(torch.float64)
            step_deltas.append(float((after - before).norm().item()))
        hub_displacement = float(
            torus_diff(relaxed_i8[hops - 1], init_i8[hops - 1]).to(torch.float64).norm().item()
        )
        return {
            "relaxed_chain": relaxed_i8,
            "init_chain_int8": init_i8,
            "local_pairs": local_pairs,
            "step_deltas": step_deltas,
            "hub_displacement": hub_displacement,
            "energy_before": energy_before,
            "energy_after": energy_after,
            "detour_energy": detour_energy,
            "detour_accepted": bool(detour_accepted),
            "iters": int(iters),
            "hops": int(hops),
        }


# ---------------------------------------------------------------------------- #
# 3.4 类 3：TwoLevelKnowledgeLedger
# ---------------------------------------------------------------------------- #
class TwoLevelKnowledgeLedger:
    r"""
    两层半格挂载集 + 隐原子自动凋亡编译器。

    * 外层：`chunks` = 挂载来源集 $\mathcal{S}$（`chunk_id -> (u_uniq, v_uniq)`，
      挂载即去重排序，重复挂载幂等）；
    * 内层：`chunk_atoms` = 各包贡献的候选几何原子池（`packet_key` 唯一标识）；
    * `compile()`：把 $\mathrm{Active}(\mathcal{S})$ 的**生效约束并集**投到候选原子池上，
      用严格凸 Group-L1 + Ridge 求唯一解 ⇒ 与约束无关 / 被更优原子替代的原子
      权范数被**精确压到 0**（凋亡），无需手工删除任何原子。
    """

    def __init__(
        self,
        dim: int,
        num_oblique: int = 0,
        eta: float = 0.05,
        l1_group: float = 0.05,
        ridge: float = 1e-5,
        apoptosis_tol: float = 1e-3,
        device: str = "cpu",
    ) -> None:
        self.dim = int(dim)
        self.num_oblique = int(max(0, num_oblique))
        self.eta = float(eta)
        self.l1_group = float(l1_group)
        self.ridge = float(ridge)
        self.apoptosis_tol = float(apoptosis_tol)
        self.device = torch.device(device)
        self.chunks: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.chunk_atoms: Dict[str, TorusWavepacketLayer] = {}
        self.compiled_layer: Optional[TorusWavepacketLayer] = None
        self.compile_log: List[Dict[str, object]] = []

    # ------------------------------------------------------------------ 挂载
    def mount(
        self,
        chunk_id: str,
        u: torch.Tensor,
        v: torch.Tensor,
        candidate_layer: Optional[TorusWavepacketLayer] = None,
    ) -> None:
        """挂载一个知识包（幂等：同一 `chunk_id` 覆盖为同一份去重约束）。"""
        u_uniq, v_uniq = canonicalize_unique_samples(
            u.to(torch.int8).to(self.device), v.to(torch.float64).to(self.device)
        )
        self.chunks[str(chunk_id)] = (u_uniq, v_uniq)
        if candidate_layer is not None:
            self.chunk_atoms[str(chunk_id)] = TorusWavepacketLayer.from_dict(
                candidate_layer.to_dict(include_ledger=False), device=str(self.device)
            )

    def unmount(self, chunk_id: str) -> bool:
        """
        卸载知识包：**只移除约束**，候选原子一律留在池中
        （凋亡必须由稀疏凸主求解器自动压到 0，而不是靠手工删原子）。
        """
        return self.chunks.pop(str(chunk_id), None) is not None

    def active_constraints(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """生效约束并集：按 `chunk_id` 字典序拼接后统一去重排序（零挂载顺序效应）。"""
        if not self.chunks:
            return (
                torch.zeros((0, self.dim), dtype=torch.int8, device=self.device),
                torch.zeros((0, self.dim), dtype=torch.float64, device=self.device),
            )
        us: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for key in sorted(self.chunks.keys()):
            u, v = self.chunks[key]
            us.append(u)
            vs.append(v)
        return canonicalize_unique_samples(torch.cat(us, dim=0), torch.cat(vs, dim=0))

    # ------------------------------------------------------------------ 原子池
    def build_canonical_atom_union(
        self, layers: Sequence[TorusWavepacketLayer]
    ) -> Tuple[TorusWavepacketLayer, List[Tuple[bytes, ...]]]:
        """按 `packet_key` 对全部几何原子去重 + 字节序排序，构造规范并集空层。"""
        pool = TorusWavepacketLayer(
            self.dim,
            num_oblique=self.num_oblique,
            eta=self.eta,
            ridge=self.ridge,
            device=str(self.device),
        )
        seen: Dict[Tuple[bytes, ...], Tuple[TorusWavepacketLayer, int]] = {}
        for layer in layers:
            if layer is None:
                continue
            for idx in range(int(layer.num_packets)):
                key = packet_key(layer, idx)
                if key not in seen:
                    seen[key] = (layer, idx)
        keys = sorted(seen.keys())
        zero_obl = torch.zeros((self.num_oblique,), dtype=torch.float64, device=self.device)
        for key in keys:
            layer, idx = seen[key]
            oblique = layer.oblique_a[idx].to(torch.float64).to(self.device)
            k_obl = layer.kappa_obl[idx].to(torch.float64).to(self.device)
            n_base = int(oblique.shape[0])
            if n_base < self.num_oblique:
                pad = self.num_oblique - n_base
                oblique = torch.cat(
                    [oblique, torch.zeros((pad, self.dim), dtype=torch.float64, device=self.device)],
                    dim=0,
                )
                k_obl = torch.cat([k_obl, torch.zeros((pad,), dtype=torch.float64, device=self.device)])
            elif n_base > self.num_oblique:
                oblique = oblique[: self.num_oblique]
                k_obl = k_obl[: self.num_oblique]
            pool.append_packet(
                center=layer.centers[idx].to(torch.float64).to(self.device),
                omega=layer.omega[idx].to(torch.float64).to(self.device),
                kappa_axis=layer.kappa_axis[idx].clamp(min=0.0).to(self.device),
                oblique_a=oblique,
                kappa_obl=k_obl,
                geometric_gate=bool(layer.geometric_gate[idx].item()),
            )
        return pool, keys

    # ------------------------------------------------------------------ 编译
    def compile(
        self,
        extra_atom_layers: Sequence[TorusWavepacketLayer] = (),
        prune_apoptosed: bool = False,
    ) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        """测度空间稀疏凸编译：返回 `(compiled_layer, diag)`。"""
        u_act, v_act = self.active_constraints()
        sources: List[TorusWavepacketLayer] = list(self.chunk_atoms.values())
        sources.extend([layer for layer in extra_atom_layers if layer is not None])
        pool, keys = self.build_canonical_atom_union(sources)
        num_atoms = int(len(keys))
        diag: Dict[str, object] = {
            "num_atoms": num_atoms,
            "num_constraints": int(u_act.shape[0]),
            "l1_group": self.l1_group,
            "ridge": self.ridge,
        }
        if num_atoms == 0 or int(u_act.shape[0]) == 0:
            self.compiled_layer = pool
            diag.update({"atom_norms": [], "alive": [], "apoptosed": [], "iters": 0.0, "rel_err": 0.0})
            self.compile_log.append(dict(diag))
            return pool, diag

        phi = pool.features(u_act)
        sv = torch.linalg.svdvals(phi)
        sv_list = [float(x) for x in sv.tolist()]
        diag["phi_sv"] = [round(v, 10) for v in sv_list]
        diag["phi_rank"] = int(sum(1 for v in sv_list if v > 1e-9))
        weights, solver = solve_group_lasso_fista(
            phi,
            v_act,
            pool.num_packets,
            l1_group=self.l1_group,
            ridge=self.ridge,
        )
        with torch.no_grad():
            pool.weights = weights.to(pool.device)
        pool.ref_u = u_act.detach().clone()
        pool.ref_v = v_act.detach().clone()
        m = int(pool.num_packets)
        norms = torch.sqrt(
            (pool.weights[:m] * pool.weights[:m]).sum(dim=-1)
            + (pool.weights[m : 2 * m] * pool.weights[m : 2 * m]).sum(dim=-1)
            + _TINY
        )
        alive = norms > self.apoptosis_tol
        atom_tags = [hashlib_key(key) for key in keys]
        diag.update(
            {
                "atom_norms": [float(x) for x in norms.tolist()],
                "alive": [bool(x) for x in alive.tolist()],
                "apoptosed": [tag for tag, ok in zip(atom_tags, alive.tolist()) if not ok],
                "atom_tags": atom_tags,
                "iters": float(solver["iters"]),
                "rel_err": float(solver["rel_err"]),
                "objective": float(solver["objective"]),
                "zero_packets": float(solver["zero_packets"]),
            }
        )
        if prune_apoptosed:
            compact, kept_tags = self._prune(pool, alive, atom_tags)
            diag["kept_atoms"] = kept_tags
            self.compiled_layer = compact
            self.compile_log.append(dict(diag))
            return compact, diag
        self.compiled_layer = pool
        self.compile_log.append(dict(diag))
        return pool, diag

    def _prune(
        self,
        pool: TorusWavepacketLayer,
        alive: torch.Tensor,
        atom_tags: Sequence[str],
    ) -> Tuple[TorusWavepacketLayer, List[str]]:
        """只保留存活原子重建紧凑层（几何逐 bit 保持，权重按行搬运）。"""
        compact = TorusWavepacketLayer(
            self.dim,
            num_oblique=self.num_oblique,
            eta=self.eta,
            ridge=self.ridge,
            device=str(self.device),
        )
        m = int(pool.num_packets)
        keep_idx = [i for i in range(m) if bool(alive[i].item())]
        for idx in keep_idx:
            compact.append_packet(
                center=pool.centers[idx],
                omega=pool.omega[idx],
                kappa_axis=pool.kappa_axis[idx],
                oblique_a=pool.oblique_a[idx],
                kappa_obl=pool.kappa_obl[idx],
                geometric_gate=bool(pool.geometric_gate[idx].item()),
            )
        if keep_idx:
            with torch.no_grad():
                compact.weights[: len(keep_idx)] = pool.weights[keep_idx]
                compact.weights[len(keep_idx) :] = pool.weights[m + torch.tensor(keep_idx)]
        compact.ref_u = None if pool.ref_u is None else pool.ref_u.detach().clone()
        compact.ref_v = None if pool.ref_v is None else pool.ref_v.detach().clone()
        return compact, [atom_tags[i] for i in keep_idx]


def hashlib_key(key: Sequence[bytes]) -> str:
    """把 `packet_key` 的几何字节串压成可读短标签（仅用于报告，绝不参与推理）。"""
    payload = b"|".join(bytes(chunk) for chunk in key)
    return hashlib.sha1(payload).hexdigest()[:12]





# ---------------------------------------------------------------------------- #
# 3.1' 求解器实现（Group-L1 + Ridge 确定性 FISTA，供 §3.1 规格与 §3.4 `compile` 共用）
# ---------------------------------------------------------------------------- #
def _group_soft_threshold(
    w: torch.Tensor, step_lambda: float, num_packets: int
) -> torch.Tensor:
    """Group-L1 近端算子：按「cos 行 + sin 行」联合块做软阈值（纯 clamp，零激活函数）。"""
    m = int(num_packets)
    if m <= 0:
        return w
    cos_block = w[:m]
    sin_block = w[m : 2 * m]
    norms = torch.sqrt(
        (cos_block * cos_block).sum(dim=-1) + (sin_block * sin_block).sum(dim=-1) + _TINY
    )
    scale = torch.clamp(1.0 - float(step_lambda) / norms, min=0.0)
    out = w.clone()
    out[:m] = cos_block * scale.unsqueeze(-1)
    out[m : 2 * m] = sin_block * scale.unsqueeze(-1)
    return out


def solve_group_lasso_fista(
    phi: torch.Tensor,
    target: torch.Tensor,
    num_packets: int,
    l1_group: float = 1e-2,
    ridge: float = 1e-6,
    max_iter: int = 800,
    tol: float = 1e-7,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    r"""
    测度空间凸化主问题（严格凸、确定性、零随机源）：

        min_W  (1/2N)‖ΦW − V‖_F² + (ridge/2)‖W‖_F²
               + λ Σ_{m<M} ‖[W_m ; W_{M+m}]‖_F

    * `Φ ∈ R^{N×2M}`（`features` 的 cos/sin 两通道），`V ∈ R^{N×D}`；
    * Lipschitz 常数 `L = λ_max(ΦᵀΦ)/N + ridge`（`torch.linalg.eigvalsh` 精确算出），
      步长 `η = 1/max(L, 1e-9)`；
    * 零初始化 `W⁽⁰⁾ = 0` ⇒ 结果与样本排列顺序严格无关；
    * FISTA 带动量重启（上一步与当前步内积 < 0 即重启，纯几何判据，无随机数）。
    """
    phi = phi.to(torch.float64)
    target = target.to(torch.float64)
    n = int(phi.shape[0])
    m = int(num_packets)
    dim = int(target.shape[-1]) if target.dim() > 0 else 0
    if n == 0 or m == 0:
        zeros = torch.zeros((2 * m, dim), dtype=torch.float64, device=phi.device)
        return zeros, {"iters": 0.0, "rel_err": 0.0, "objective": 0.0, "zero_packets": float(m)}

    gram = (phi.t() @ phi) / float(n)
    lam_max = float(torch.linalg.eigvalsh(gram).max().item())
    lipschitz = lam_max + float(ridge)
    step = 1.0 / max(lipschitz, 1e-9)
    step_lambda = step * float(l1_group)

    def _objective(w: torch.Tensor) -> float:
        resid = phi @ w - target
        data = 0.5 * float((resid * resid).sum().item()) / float(n)
        quad = 0.5 * float(ridge) * float((w * w).sum().item())
        block = w[:m] * w[:m] + w[m : 2 * m] * w[m : 2 * m]
        norms = torch.sqrt(block.sum(dim=-1) + _TINY)
        return data + quad + float(l1_group) * float(norms.sum().item())

    w = torch.zeros((2 * m, dim), dtype=torch.float64, device=phi.device)
    y = w.clone()
    t = 1.0
    iters = 0
    max_delta = float("inf")
    for it in range(int(max_iter)):
        iters = it + 1
        grad = (phi.t() @ (phi @ y - target)) / float(n) + float(ridge) * y
        w_next = _group_soft_threshold(y - step * grad, step_lambda, m)
        max_delta = float((w_next - w).abs().max().item())
        prev_dir = w - y
        cur_dir = w_next - w
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        if float((prev_dir * cur_dir).sum().item()) > 0.0:
            y = w_next + ((t - 1.0) / t_next) * (w_next - w)
        else:
            t_next = 1.0
            y = w_next
        w = w_next
        t = t_next
        if max_delta < float(tol):
            break

    resid = phi @ w - target
    rel_err = float(resid.norm().item()) / max(1e-12, float(target.norm().item()))
    norms = torch.sqrt(
        (w[:m] * w[:m]).sum(dim=-1) + (w[m : 2 * m] * w[m : 2 * m]).sum(dim=-1) + _TINY
    )
    diag = {
        "iters": float(iters),
        "rel_err": float(rel_err),
        "objective": float(_objective(w)),
        "zero_packets": float(int((norms <= 1e-3).sum().item())),
    }
    return w.detach(), diag
