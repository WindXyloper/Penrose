#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Penrose v2.3-epsilon —— 精确局域波包图册 + 分治稀疏编译 + $O(1)$ 版本增量
================================================================================

本模块**只新增索引与分治结构**，一个数值内核都不改：

* 统一基元仍是 `TorusWavepacketLayer` 的 $\psi_m = E_{m,\eta}\cdot e^{i(2\pi/256)\langle\omega, h-c\rangle}$；
* 稀疏凸主求解器仍是 `solve_group_lasso_fista`（Group-L1 + Ridge，确定性）；
* 挂载集 / 规范去重语义完全复用 `TwoLevelKnowledgeLedger`（`AtlasBlockLedger` 直接**继承**它）。

两个类
------
1. `TorusWavepacketAtlas` —— **精确周期包围盒多级锚轴图册**（零假阴性）：
   * 每颗波包在每根锁定维 $d$ 上有**精确裁剪半径**
     $r_{m,d} = \frac{256}{\pi}\arcsin\sqrt{\ln(1/\eta)/\kappa_{m,d}}$
     （$\ln(1/\eta)/\kappa \ge 1$ 时取 $128$，即该维永不裁剪）；
   * 由 $Q_m(h) \ge \ln(1/\eta) \iff E_m(h) = 0$ 得：$|h_d - c_{m,d}| > r_{m,d}$
     **单维即可判死** ⇒ 按「维 + 圆周分桶」建树是**精确**的（零假阴性，不是近似 LSH）；
   * 斜向项 $\sum_r\kappa^{obl}\sin^2$ 恒 $\ge 0$，一律**不参与裁剪**（保守 ⇒ 只会多算，绝不漏算）。
2. `AtlasBlockLedger` —— 稀疏关联图 → 确定性 Union-Find 连通分量 → 双路径分量求解：
   * 路径 A（$M_c \le$ `dense_cutoff`）：局部稠密 Group-L1 + Post-LASSO 无偏重解
     （归一化与全局稠密解**逐字等价**，见 `_solve_dense_component` 的 $N/N_c$ 缩放假）；
   * 路径 B（$M_c >$ `dense_cutoff`，或 `force_sparse_solver=True`）：
     纯稀疏 FISTA（`torch.sparse` + 幂迭代估 $L$）+ 纯稀疏共轭梯度（CG）无偏重解，
     **全程零 $M_c\times M_c$ 稠密矩阵、零 $O(M_c^3)$ 求逆**；
   * $O(1)$ 增量：每分量按内容指纹 `comp_key` 缓存闭式载荷，挂/卸一个模块只重编
     被触及的那 1 个分量。

铁律（与 `wavepacket_layer` / `v23_field_ops` 逐字一致）
------------------------------------------------------
1. 零激活函数（非负截断一律 `torch.clamp(min=0.0)`，平方一律 `x*x`）；
2. 零频次 / 零顺序 / 零随机：一切样本入口先经 `canonicalize_unique_samples`，
   图册锚轴序、分量编号、缓存键全部是**内容哈希**而不是插入序；
3. 环面严格周期 256：裁剪半径、分桶、覆盖判定全部按模 256 的最短距离。
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .v23_field_ops import (
    TwoLevelKnowledgeLedger,
    hashlib_key,
    solve_group_lasso_fista,
)
from .wavepacket_algebra import packet_key
from .wavepacket_layer import (
    PI_OVER_MOD,
    TWO_PI_OVER_MOD,
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)

MOD = 256.0
_TINY = 1e-24
DEFAULT_KAPPA = 9.7057  # 发现 89 的单维码幅真空律 ln(20)/sin^2(pi*48/256)


# ---------------------------------------------------------------------------- #
# 1. 环面几何工具（纯函数，零状态）
# ---------------------------------------------------------------------------- #
def torus_abs(x: float) -> float:
    r"""环面 `[0, 256)` 上 `x` 到 `0` 的最短距离 $\in [0, 128]$。"""
    y = float(x) % MOD
    return y if y <= 128.0 else MOD - y


def torus_dist(a: float, b: float) -> float:
    r"""环面最短距离 $\in [0, 128]$。"""
    y = (float(a) - float(b)) % MOD
    return y if y <= 128.0 else MOD - y


def pruning_radius(kappa: float, eta: float) -> float:
    r"""单维精确裁剪半径（规格 §2.1）。

    $Q \ge \kappa\sin^2(\pi r/256) > \ln(1/\eta) \Rightarrow$ 该维单独即可判真空。
    `+1e-6` 是纯数值防抖（只会放宽 ⇒ 仍零假阴性）。
    """
    k = float(kappa)
    if k <= 0.0:
        return 128.0
    need = math.log(1.0 / max(1e-12, float(eta))) / k
    if need >= 1.0:
        return 128.0
    return (MOD / math.pi) * math.asin(math.sqrt(need)) + 1e-6



def build_layer_from_rows(
    centers: torch.Tensor,
    kappa_axis: torch.Tensor,
    *,
    dim: int,
    eta: float = 0.05,
    num_oblique: int = 0,
    omega: Optional[torch.Tensor] = None,
    oblique_a: Optional[torch.Tensor] = None,
    kappa_obl: Optional[torch.Tensor] = None,
    geometric_gate: Optional[Sequence[bool]] = None,
    ridge: float = 1e-6,
    device: str = "cpu",
) -> TorusWavepacketLayer:
    r"""**一次性**按行装配 `TorusWavepacketLayer`（$O(M)$，零 `torch.cat` 追加）。

    `append_packet` 每次调用都会 `torch.cat` 整张参数表 ⇒ 逐颗添加是 $O(M^2D)$
    的内存搬运（$M=8192, D=256$ 约 68 GB 拷贝，本地 CPU 要数分钟）。规模化实验必须走
    本函数：它严格复现 `append_packet` 维护的全部不变量（`*_mask` / `geometric_gate` /
    权重表清零），因此与逐颗 `append_packet` 装配出的层**逐 bit 等价**。
    """
    m = int(centers.shape[0])
    dev = torch.device(device)
    layer = TorusWavepacketLayer(
        int(dim), num_oblique=int(num_oblique), eta=float(eta), ridge=float(ridge), device=str(dev)
    )
    if m == 0:
        return layer
    layer.centers = centers.detach().to(torch.float64).reshape(m, int(dim)).to(dev).clone()
    layer.omega = (
        torch.zeros((m, int(dim)), dtype=torch.float64, device=dev)
        if omega is None
        else omega.detach().to(torch.float64).reshape(m, int(dim)).to(dev).clone()
    )
    layer.kappa_axis = kappa_axis.detach().to(torch.float64).reshape(m, int(dim)).to(dev).clone()
    layer.oblique_a = (
        torch.zeros((m, int(num_oblique), int(dim)), dtype=torch.float64, device=dev)
        if oblique_a is None or int(num_oblique) == 0
        else oblique_a.detach()
        .to(torch.float64)
        .reshape(m, int(num_oblique), int(dim))
        .to(dev)
        .clone()
    )
    layer.kappa_obl = (
        torch.zeros((m, int(num_oblique)), dtype=torch.float64, device=dev)
        if kappa_obl is None or int(num_oblique) == 0
        else kappa_obl.detach().to(torch.float64).reshape(m, int(num_oblique)).to(dev).clone()
    )
    # 与 `append_packet` 完全同源的支撑冻结规则
    layer.kappa_mask = (layer.kappa_axis.clamp(min=0.0) > 0.0).to(torch.float64)
    layer.omega_mask = (layer.omega.abs() > 0.0).to(torch.float64)
    layer.oblique_mask = (layer.oblique_a.abs() > 0.0).to(torch.float64)
    layer.kappa_obl_mask = (layer.kappa_obl.clamp(min=0.0) > 0.0).to(torch.float64)
    if geometric_gate is None:
        layer.geometric_gate = torch.zeros((m,), dtype=torch.bool, device=dev)
    else:
        layer.geometric_gate = torch.tensor(
            [bool(x) for x in geometric_gate], dtype=torch.bool, device=dev
        )
    layer.weights = torch.zeros((2 * m, int(dim)), dtype=torch.float64, device=dev)
    return layer


def fast_atom_union(
    layers: Sequence[Optional[TorusWavepacketLayer]],
    *,
    dim: int,
    eta: float,
    num_oblique: int,
    ridge: float = 1e-6,
    device: str = "cpu",
) -> Tuple[TorusWavepacketLayer, List[Tuple[bytes, ...]]]:
    r"""与 `TwoLevelKnowledgeLedger.build_canonical_atom_union` **语义逐字相同**的 $O(M)$ 实现。

    去重键仍是 `packet_key`（5 段几何字节串），排序仍是键的字节序（零插入序依赖），
    唯一区别是装配方式：先收集全部行，再一次 `torch.stack`（而非 $M$ 次 `cat`）。
    """
    seen: Dict[Tuple[bytes, ...], Tuple[TorusWavepacketLayer, int]] = {}
    for layer in layers:
        if layer is None:
            continue
        for idx in range(int(layer.num_packets)):
            key = packet_key(layer, idx)
            if key not in seen:
                seen[key] = (layer, idx)
    keys = sorted(seen.keys())
    m = len(keys)
    centers = torch.zeros((m, int(dim)), dtype=torch.float64, device=device)
    kappa_axis = torch.zeros((m, int(dim)), dtype=torch.float64, device=device)
    omega = torch.zeros((m, int(dim)), dtype=torch.float64, device=device)
    oblique = torch.zeros((m, int(num_oblique), int(dim)), dtype=torch.float64, device=device)
    k_obl = torch.zeros((m, int(num_oblique)), dtype=torch.float64, device=device)
    gates: List[bool] = []
    for row, key in enumerate(keys):
        layer, idx = seen[key]
        centers[row] = layer.centers[idx].to(torch.float64).to(device)
        omega[row] = layer.omega[idx].to(torch.float64).to(device)
        kappa_axis[row] = layer.kappa_axis[idx].clamp(min=0.0).to(device)
        if int(num_oblique) > 0:
            base = layer.oblique_a[idx].to(torch.float64).to(device)
            kb = layer.kappa_obl[idx].to(torch.float64).to(device)
            n_base = int(base.shape[0])
            if n_base >= int(num_oblique):
                base = base[: int(num_oblique)]
                kb = kb[: int(num_oblique)]
            else:
                pad = int(num_oblique) - n_base
                base = torch.cat(
                    [base, torch.zeros((pad, int(dim)), dtype=torch.float64, device=device)], dim=0
                )
                kb = torch.cat([kb, torch.zeros((pad,), dtype=torch.float64, device=device)])
            oblique[row] = base
            k_obl[row] = kb
        gates.append(bool(layer.geometric_gate[idx].item()))
    pool = build_layer_from_rows(
        centers,
        kappa_axis,
        dim=int(dim),
        eta=float(eta),
        num_oblique=int(num_oblique),
        omega=omega,
        oblique_a=oblique if int(num_oblique) > 0 else None,
        kappa_obl=k_obl if int(num_oblique) > 0 else None,
        geometric_gate=gates,
        ridge=float(ridge),
        device=str(device),
    )
    return pool, keys


# ---------------------------------------------------------------------------- #
# 2. 精确局域波包图册
# ---------------------------------------------------------------------------- #
class _AtlasNode:
    r"""图册节点：叶子表 + 残余表 + 逐轴分桶子节点（确定性、零插入序依赖）。"""

    __slots__ = ("depth", "leaf_indices", "residual_indices", "by_axis", "zero_axes", "children")

    def __init__(self, depth: int) -> None:
        self.depth = int(depth)
        self.leaf_indices: List[int] = []
        self.residual_indices: List[int] = []
        self.by_axis: List[int] = []
        self.zero_axes: set = set()
        self.children: Dict[Tuple[int, int], "_AtlasNode"] = {}


class TorusWavepacketAtlas:
    r"""**精确**周期包围盒多级锚轴空间图册（零假阴性，$O(\log M + k)$ 级候选检索）。

    构造参数
    --------
    layer       : 待索引的 `TorusWavepacketLayer`（只读，绝不修改）
    num_bins    : 圆周分桶数（规格 §2.1：`16` ⇒ 桶宽 `16`，正是「`h_d == 0` 绝不命中
                  `|c| ≥ 49` 码状原子」这一几何事实的精确边界）
    leaf_size   : 叶子表上限
    max_depth   : 最大锚轴层数
    eta         : 真空阈值（默认取 `layer.eta`；`layer.eta == 0` 时退回 `0.05`）
    """

    def __init__(
        self,
        layer: TorusWavepacketLayer,
        num_bins: int = 8,
        leaf_size: int = 16,
        max_depth: int = 3,
        eta: Optional[float] = None,
        device: Optional[str] = None,
    ) -> None:
        self.layer = layer
        self.dim = int(layer.dim)
        self.num_bins = int(max(4, num_bins))
        self.bin_width = MOD / float(self.num_bins)
        self.leaf_size = int(max(1, leaf_size))
        self.max_depth = int(max(1, max_depth))
        self.device = torch.device(device or layer.device)
        eta_layer = float(layer.eta)
        self.eta = eta_layer if eta_layer > 0.0 else float(0.05 if eta is None else eta)
        self.num_packets = int(layer.num_packets)
        self.centers_cpu = (
            layer.centers.detach().to("cpu").to(torch.float64)
            if self.num_packets
            else torch.zeros((0, self.dim), dtype=torch.float64)
        )
        # radii[m][d] = 精确裁剪半径（只对 κ_{m,d} > 0 且 r < 128 的维登记）
        self.radii: List[Dict[int, float]] = []
        # anchors[m] = 规范锚轴序（最窄裁剪半径 → 最远离 0 → 较大维下标）
        self.anchors: List[List[int]] = []
        self.global_indices: List[int] = []
        self.local_indices: List[int] = []
        self._prepare()
        self.root = self._build_node(list(self.local_indices), 0)

    # ------------------------------------------------------------------ 建图
    def _prepare(self) -> None:
        if self.num_packets == 0:
            return
        kappa = self.layer.kappa_axis.detach().to("cpu").to(torch.float64).clamp(min=0.0)
        need = math.log(1.0 / max(1e-12, self.eta)) / kappa.clamp(min=1e-12)
        radius = (MOD / math.pi) * torch.asin(torch.sqrt(need.clamp(max=1.0))) + 1e-6
        radius = torch.where(need >= 1.0, torch.full_like(radius, 128.0), radius)
        mask = (kappa > 0.0) & (radius < 128.0)
        rows, cols = torch.nonzero(mask, as_tuple=True)
        rows_l = rows.tolist()
        cols_l = cols.tolist()
        radius_l = radius[rows, cols].tolist()
        for i in range(self.num_packets):
            self.radii.append({})
            self.anchors.append([])
        for r, c, rad in zip(rows_l, cols_l, radius_l):
            self.radii[int(r)][int(c)] = float(rad)
        for i in range(self.num_packets):
            row = self.radii[i]
            if not row:
                # 没有任何可裁剪维（例如 κ ≡ 0 的全局载波）⇒ 永远参与计算，绝不漏算
                self.global_indices.append(i)
                continue
            self.anchors[i] = self._anchor_order(row, self.centers_cpu[i])
            self.local_indices.append(i)

    @staticmethod
    def _anchor_order(row: Dict[int, float], center_row: torch.Tensor) -> List[int]:
        r"""**选择性轴优先**的锚轴序（构造与增量插入共用的唯一口径）。

        严格性：若某轴 $d$ 满足 $|c_d| > r_d$（该轴把 `0` 严格排除在外），那么任意 `h_d == 0`
        的查询都会在该轴的解析判据上被精确剪掉 ⇒ 无需再下钻到「覆盖 0」的低效轴上做无谓复制。
        因此只要存在这样的轴，就**只用它们**做锚轴（仍严格零假阴性）；只有当一颗波包的全部
        可裁剪轴都覆盖 `0` 时，才退回全部轴（此时任何轴都无法把 `h_d = 0` 剪掉）。
        """
        selective = [d for d in row if torus_abs(float(center_row[d])) > float(row[d])]
        axes = selective if selective else list(row.keys())
        return sorted(
            axes,
            key=lambda d: (round(float(row[d]), 4), -torus_abs(float(center_row[d])), -int(d)),
        )

    def _covered_bins(self, center: float, radius: float) -> List[int]:
        r"""与 `[c - r, c + r]`（模 256）有交集的桶下标集合（精确判定）。"""
        c_mod = float(center) % MOD
        out: List[int] = []
        for b in range(self.num_bins):
            lo = b * self.bin_width
            hi = lo + self.bin_width
            if lo <= c_mod <= hi:
                out.append(b)
                continue
            dist = min(torus_dist(c_mod, lo), torus_dist(c_mod, hi))
            if dist <= radius:
                out.append(b)
        return out

    def _bucket_rows(
        self, indices: List[int], depth: int
    ) -> Tuple[Dict[Tuple[int, int], List[int]], List[int], set, List[int]]:
        r"""把一批下标按本层锚轴分桶（构造、增量插入**共用同一口径**）。

        返回 `(buckets, by_axis, zero_axes, residual)`。`residual` 是锚轴已用尽的行（永远参与计算）。
        """
        buckets: Dict[Tuple[int, int], List[int]] = {}
        axes: Dict[int, None] = {}
        zero_axes: set = set()
        residual: List[int] = []
        for i in indices:
            anchors = self.anchors[i]
            if depth >= len(anchors):
                residual.append(i)
                continue
            d = int(anchors[depth])
            r = float(self.radii[i][d])
            c = float(self.centers_cpu[i, d])
            axes[d] = None
            if torus_abs(c) <= r:
                zero_axes.add(d)
            for b in self._covered_bins(c, r):
                buckets.setdefault((d, b), []).append(i)
        return buckets, sorted(axes.keys()), zero_axes, residual

    @staticmethod
    def _degenerate(buckets: Dict[Tuple[int, int], List[int]], n_rows: int) -> bool:
        r"""**确定性止裂守卫**：本层分桶若完全没缩小问题，或复制后仍然一边倒，就停止分裂。

        判据只依赖集合基数（`len`），因此与插入顺序无关、零随机：
        `max_child >= n`（纯复制）或 `total_rep > 4n 且 max_child > 0.75n`。
        停止分裂 ⇔ 这批下标整体留在叶子里 —— 仍然是严格超集，**零假阴性**。
        """
        if not buckets or n_rows <= 0:
            return False
        sizes = [len(v) for v in buckets.values()]
        max_child = max(sizes)
        total_rep = sum(sizes)
        return bool(
            max_child >= n_rows or (total_rep > 4 * n_rows and max_child > 0.75 * n_rows)
        )

    def _build_node(self, indices: List[int], depth: int) -> _AtlasNode:
        node = _AtlasNode(depth)
        if not indices:
            return node
        if len(indices) <= self.leaf_size or depth >= self.max_depth:
            node.leaf_indices = list(indices)
            return node
        buckets, by_axis, zero_axes, residual = self._bucket_rows(indices, depth)
        if not buckets or self._degenerate(buckets, len(indices)):
            node.leaf_indices = list(indices)
            return node
        node.by_axis = by_axis
        node.zero_axes = zero_axes
        node.residual_indices = residual
        for key in sorted(buckets.keys()):
            node.children[key] = self._build_node(buckets[key], depth + 1)
        return node



    # ------------------------------------------------------------------ 查询
    def query_candidates(self, h: torch.Tensor) -> List[int]:
        r"""返回**严格超集**的候选下标（升序；升序保证浮点累加顺序与暴力全扫一致）。"""
        if self.num_packets == 0:
            return []
        h64 = h.detach().to("cpu").to(torch.float64).reshape(self.dim)
        h_mod = torch.remainder(h64, MOD)
        nonzero = h64.abs() > 1e-9
        bins = torch.div(h_mod, self.bin_width, rounding_mode="floor").to(torch.int64)
        nz_dims = set(int(d) for d in torch.nonzero(nonzero).reshape(-1).tolist())
        out = set(self.global_indices)
        stack: List[_AtlasNode] = [self.root]
        while stack:
            node = stack.pop()
            if node.leaf_indices:
                out.update(node.leaf_indices)
            if node.residual_indices:
                out.update(node.residual_indices)
            if not node.children:
                continue
            for d in node.by_axis:
                if d in nz_dims:
                    child = node.children.get((d, int(bins[d].item())))
                elif d in node.zero_axes:
                    child = node.children.get((d, 0))
                else:
                    # h_d == 0 且本节点该轴上没有覆盖 0 的波包 ⇒ 该轴所有桶都不可能命中
                    child = None
                if child is not None:
                    stack.append(child)
        return sorted(out)

    def _features_subset(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        r"""与 `TorusWavepacketLayer.features` **逐字同式**的子集特征（$[1, 2k]$）。

        必须复刻原式而不是复用 `packet_mask`：`packet_mask` 仍会算完整 $M$ 行（$O(M)$），
        那就没有加速可言。
        """
        layer = self.layer
        h64 = h.detach().to(torch.float64).to(layer.device).reshape(1, self.dim)
        diff = h64.unsqueeze(1) - layer.centers[idx].unsqueeze(0)  # [1, k, D]
        k_axis = layer.kappa_axis[idx].clamp(min=0.0)
        q = (k_axis.unsqueeze(0) * torch.sin(PI_OVER_MOD * diff).pow(2)).sum(dim=-1)
        if int(layer.num_oblique) > 0:
            obl_proj = torch.einsum("bmd,mrd->bmr", diff, layer.oblique_a[idx])
            k_obl = layer.kappa_obl[idx].clamp(min=0.0)
            q = q + (k_obl.unsqueeze(0) * torch.sin(PI_OVER_MOD * obl_proj).pow(2)).sum(dim=-1)
        denom = max(1.0 - float(layer.eta), 1e-12)
        env_raw = torch.clamp(torch.exp(-q) - float(layer.eta), min=0.0) / denom
        env = env_raw * env_raw
        phase = TWO_PI_OVER_MOD * (diff * layer.omega[idx].unsqueeze(0)).sum(dim=-1)
        return torch.cat([env * torch.cos(phase), env * torch.sin(phase)], dim=-1)

    def _weights_subset(self, idx: torch.Tensor) -> torch.Tensor:
        m = int(self.layer.num_packets)
        return torch.cat([self.layer.weights[idx], self.layer.weights[m + idx]], dim=0)

    def forward(
        self,
        h: torch.Tensor,
        quantize_step: bool = False,
        eta: Optional[float] = None,
    ) -> torch.Tensor:
        r"""$\Delta h = \Phi_{\text{cand}}(h)W^*_{\text{cand}}$（与暴力全扫 $<10^{-12}$ 等价）。"""
        h_t = h.unsqueeze(0) if h.dim() == 1 else h
        batch = int(h_t.shape[0])
        delta = torch.zeros((batch, self.dim), dtype=torch.float64, device=self.layer.device)
        if self.num_packets:
            for row in range(batch):
                cand = self.query_candidates(h_t[row])
                if not cand:
                    continue
                idx = torch.tensor(cand, dtype=torch.long, device=self.layer.device)
                phi = self._features_subset(h_t[row], idx)
                delta[row] = (phi @ self._weights_subset(idx)).reshape(-1)
        if quantize_step:
            return torch.clamp(torch.round(delta), min=-127.0, max=127.0)
        return delta

    def rebind_layer(self, layer: TorusWavepacketLayer) -> None:
        r"""把图册指向**同一行序**的新层对象（行数只增不减；旧行几何逐 bit 不变）。"""
        if int(layer.num_packets) < int(self.num_packets):
            raise ValueError("rebind_layer 要求新层行数不少于当前行数（registry 只增不减）。")
        self.layer = layer
        self.centers_cpu = layer.centers.detach().to("cpu").to(torch.float64)

    def insert_rows(self, centers: torch.Tensor, kappa_axis: torch.Tensor) -> int:
        r"""**增量插入**新波包行（$O(k\log M)$，不重建整棵树）⇒ 支撑 $O(1)$ 版本增量。

        新行必须排在既有行之后（registry 只追加），插入只影响它自己沿锚轴的那条路径：
        走到叶子就并入叶子表；叶子超过 `leaf_size` 就在该处原地分裂一次。
        """
        n_new = int(centers.shape[0])
        if n_new <= 0:
            return 0
        start = int(self.num_packets)
        kappa = kappa_axis.detach().to("cpu").to(torch.float64).clamp(min=0.0)
        cen = centers.detach().to("cpu").to(torch.float64)
        need = math.log(1.0 / max(1e-12, self.eta)) / kappa.clamp(min=1e-12)
        radius = (MOD / math.pi) * torch.asin(torch.sqrt(need.clamp(max=1.0))) + 1e-6
        radius = torch.where(need >= 1.0, torch.full_like(radius, 128.0), radius)
        mask = (kappa > 0.0) & (radius < 128.0)
        rows, cols = torch.nonzero(mask, as_tuple=True)
        per_row: List[Dict[int, float]] = [dict() for _ in range(n_new)]
        for r, c, rad in zip(rows.tolist(), cols.tolist(), radius[rows, cols].tolist()):
            per_row[int(r)][int(c)] = float(rad)
        for r in range(n_new):
            gid = start + r
            row = per_row[r]
            self.radii.append(row)
            if not row:
                self.anchors.append([])
                self.global_indices.append(gid)
                self.num_packets = gid + 1
                continue
            anchors = self._anchor_order(row, cen[r])
            self.anchors.append(anchors)
            self.local_indices.append(gid)
            self.num_packets = gid + 1
            self._insert_row(gid, self.root)
        return n_new

    def _insert_row(self, gid: int, node: _AtlasNode) -> None:
        r"""沿该行的锚轴路径插入；叶子溢出时**就地分裂**（只重排这一小撮下标）。"""
        depth = int(node.depth)
        anchors = self.anchors[gid]
        if not node.children or depth >= len(anchors):
            if depth >= self.max_depth or depth >= len(anchors):
                node.leaf_indices.append(gid)
                return
            if not node.children and len(node.leaf_indices) < self.leaf_size:
                node.leaf_indices.append(gid)
                self._maybe_register_zero_axis(node, gid, depth)
                return
            # 触发分裂：把当前叶子 + 新行按本层锚轴重新分桶（与建树逐字同一口径）
            pending = sorted(set(node.leaf_indices) | {gid})
            buckets, by_axis, zero_axes, residual = self._bucket_rows(pending, depth)
            if not buckets or self._degenerate(buckets, len(pending)):
                # 止裂守卫：留在叶子里（严格超集，零假阴性）
                node.leaf_indices = pending
                return
            node.leaf_indices = []
            node.by_axis = by_axis
            node.zero_axes = zero_axes
            node.residual_indices = residual
            for key in sorted(buckets.keys()):
                node.children[key] = self._build_node(buckets[key], depth + 1)
            return
        d = int(anchors[depth])
        r = float(self.radii[gid][d])
        c = float(self.centers_cpu[gid, d])
        if torus_abs(c) <= r:
            node.zero_axes.add(d)
        if d not in node.by_axis:
            node.by_axis = sorted(set(node.by_axis) | {d})
        placed = False
        for b in self._covered_bins(c, r):
            child = node.children.get((d, b))
            if child is None:
                child = _AtlasNode(depth + 1)
                node.children[(d, b)] = child
            self._insert_row(gid, child)
            placed = True
        if not placed:
            node.leaf_indices.append(gid)

    def _maybe_register_zero_axis(self, node: _AtlasNode, gid: int, depth: int) -> None:
        anchors = self.anchors[gid]
        if depth < len(anchors):
            d = int(anchors[depth])
            if torus_abs(float(self.centers_cpu[gid, d])) <= float(self.radii[gid][d]):
                node.zero_axes.add(d)
            if d not in node.by_axis:
                node.by_axis = sorted(set(node.by_axis) | {d})

    def candidate_stats(self, probes: Sequence[torch.Tensor]) -> Dict[str, float]:
        r"""候选规模统计（`mean_candidates` / `candidate_ratio` / `max_candidates`）。"""
        if not probes or self.num_packets == 0:
            return {"mean_candidates": 0.0, "candidate_ratio": 0.0, "max_candidates": 0.0}
        counts = [len(self.query_candidates(p)) for p in probes]
        total = float(self.num_packets)
        return {
            "mean_candidates": float(sum(counts)) / float(len(counts)),
            "candidate_ratio": (float(sum(counts)) / float(len(counts))) / total,
            "max_candidates": float(max(counts)),
        }

    def sparse_incidence(self, U: torch.Tensor) -> Dict[str, object]:
        r"""只算活跃波包，直接组装稀疏关联表（**绝不分配** `[N, 2M]` 稠密张量）。"""
        rows: List[int] = []
        cols: List[int] = []
        cos_vals: List[float] = []
        sin_vals: List[float] = []
        per_row: List[int] = []
        n = int(U.shape[0])
        for i in range(n):
            cand = self.query_candidates(U[i])
            per_row.append(len(cand))
            if not cand:
                continue
            idx = torch.tensor(cand, dtype=torch.long, device=self.layer.device)
            phi = self._features_subset(U[i], idx).reshape(2, -1)
            k = len(cand)
            mag = torch.sqrt(phi[0] * phi[0] + phi[1] * phi[1])
            keep = torch.nonzero(mag > 0.0).reshape(-1)
            for j in keep.tolist():
                rows.append(i)
                cols.append(int(cand[j]))
                cos_vals.append(float(phi[0, j].item()))
                sin_vals.append(float(phi[1, j].item()))
        nnz = len(rows)
        return {
            "rows": rows,
            "cols": cols,
            "cos_vals": cos_vals,
            "sin_vals": sin_vals,
            "nnz": int(nnz),
            "num_constraints": int(n),
            "num_atoms": int(self.num_packets),
            "density": float(nnz) / float(max(1, n * max(1, self.num_packets))),
            "mean_candidates": float(sum(per_row)) / float(max(1, n)),
        }

    def features_subset(self, U: torch.Tensor, atom_indices: Sequence[int]) -> torch.Tensor:
        r"""$\Phi_{\text{subset}}(U)\in\mathbb R^{N\times 2k}$（只算给定原子，$O(\text{nnz}\cdot D)$）。"""
        idx_list = sorted(int(a) for a in atom_indices)
        n = int(U.shape[0])
        k = len(idx_list)
        out = torch.zeros((n, 2 * k), dtype=torch.float64, device=self.device)
        if n == 0 or k == 0:
            return out
        idx = torch.tensor(idx_list, dtype=torch.long)
        for i in range(n):
            out[i] = self._features_subset(U[i], idx)
        return out



# ---------------------------------------------------------------------------- #
# 3. 分治稀疏编译器
# ---------------------------------------------------------------------------- #
def _union_find_components(
    num_rows: int, num_atoms: int, rows: Sequence[int], cols: Sequence[int]
) -> Dict[int, Tuple[List[int], List[int]]]:
    r"""确定性 Union-Find：把（约束, 原子）二分图拆成互不相交的连通分量。

    返回 `{root: (row_indices_asc, atom_indices_asc)}`，root 取分量内最小节点号
    ⇒ 分量编号与挂载顺序、字典序、插入序完全无关。
    """
    total = int(num_rows) + int(num_atoms)
    parent = list(range(total))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, m in zip(rows, cols):
        ra = find(int(i))
        rb = find(int(num_rows) + int(m))
        if ra != rb:
            # 小根号挂在另一端（确定性，零随机）
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    comps: Dict[int, Tuple[List[int], List[int]]] = {}
    for node in range(total):
        root = find(node)
        slot = comps.get(root)
        if slot is None:
            slot = ([], [])
            comps[root] = slot
        if node < int(num_rows):
            slot[0].append(int(node))
        else:
            slot[1].append(int(node) - int(num_rows))
    return comps


class AtlasBlockLedger(TwoLevelKnowledgeLedger):
    r"""块对角连通分量 + 双路径求解 + $O(1)$ 版本增量的稀疏编译器。

    继承 `TwoLevelKnowledgeLedger` 的**全部挂载语义**（`mount` / `unmount` /
    `active_constraints` / 规范并集去重），只覆写 `compile`：

    * 用 `TorusWavepacketAtlas.sparse_incidence` 得到稀疏二分图（零稠密 `[N, 2M]`）；
    * Union-Find 拆分量；孤立无边原子权重精确 `0.0`（不进求解器）；
    * 每个分量按 `comp_key` 查缓存 ⇒ 命中即复用（$O(1)$ 增量），未命中才求解；
    * 求解走路径 A（$M_c \le$ `dense_cutoff`，局部稠密）或路径 B（纯稀疏 FISTA + CG）。
    """

    def __init__(
        self,
        *args: object,
        dense_cutoff: int = 128,
        force_sparse_solver: bool = False,
        num_bins: int = 8,
        leaf_size: int = 16,
        max_depth: int = 3,
        max_cg_iters: int = 400,
        cg_tol: float = 1e-11,
        self_contained: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.dense_cutoff = int(dense_cutoff)
        self.force_sparse_solver = bool(force_sparse_solver)
        self.num_bins = int(num_bins)
        self.leaf_size = int(leaf_size)
        self.max_depth = int(max_depth)
        self.max_cg_iters = int(max_cg_iters)
        self.cg_tol = float(cg_tol)
        # 分量口径：
        #   self_contained=False（默认）⇒ 与**全局稠密解**逐 bit 等价（正则按 N/N_c 缩放）；
        #   self_contained=True ⇒ 每个分量是**自治世界**（ρ, λ 绝对）⇒ 与其它分量无关，
        #   这是「插入模块后未触及分量的解严格不变」的唯一可能口径（见报告 §理论）。
        self.self_contained = bool(self_contained)
        # comp_key -> (闭式载荷 [2*m_c, D], resid_sq, target_sq, 该分量 rel_err)
        # 缓存里带着残差分子/分母 ⇒ 缓存命中时也能精确累加**全局**相对残差
        self._component_cache: Dict[str, Tuple[torch.Tensor, float, float, float]] = {}
        # 稳定原子注册表（只追加 ⇒ 图册可增量插入、缓存键跨轮可比）
        self._atom_registry: Dict[Tuple[bytes, ...], int] = {}
        self._atom_keys: List[Tuple[bytes, ...]] = []
        self._atom_src: List[Tuple[TorusWavepacketLayer, int]] = []
        self._atlas: Optional[TorusWavepacketAtlas] = None
        self._atlas_built_atoms = 0
        # 行字节 -> [(原子 id, cos, sin)]：与 chunk 归属/挂载顺序无关的**逐行**关联缓存
        self._row_edges: Dict[bytes, List[Tuple[int, float, float]]] = {}
        self._edges_atom_count = 0
        self._incidence_recomputed = 0
        self.last_components: List[Dict[str, object]] = []
        self.last_incidence: Dict[str, object] = {}
        # --- 持久化载体（真 $O(1)$ 版本增量的载体层）------------------------------
        # 原子注册表严格只追加 ⇒ 旧原子行的几何张量可**原地保留**，每次编译只追加新原子行
        # （$O(\Delta M\cdot D)$）、只重写被重编分量的原子行（$O(k_c\cdot D)$）。
        # `_atom_owner[a]` = 最近写入原子 a 权重的 `comp_key`（None ⇒ 权重必须精确为 0），
        # 使「缓存命中且缓冲区仍是该分量的解」时完全跳过散射；卸载后遗留的旧分量原子被精确清零。
        self._pool: Optional[TorusWavepacketLayer] = None
        self._atom_tags: List[str] = []
        self._atom_owner: List[Optional[str]] = []
        # 源层 id -> (源层对象, 已注册到的原子下标)：同一源层对象只扫描一次（$O(\Delta M)$）
        self._scanned_sources: Dict[int, Tuple[TorusWavepacketLayer, int]] = {}

    # ------------------------------------------------------------------ 分量
    def _sync_atom_registry(
        self, sources: Sequence[Optional[TorusWavepacketLayer]]
    ) -> Tuple[TorusWavepacketLayer, List[Tuple[bytes, ...]], int]:
        r"""稳定原子注册表：按 `packet_key` **只追加**（既有原子 id 永不变动）。

        这是 $O(1)$ 版本增量的前提：图册与分量缓存都以原子 id 为索引，
        一旦重排（例如 `sorted(keys)`）所有缓存都会失效。
        """
        added = 0
        for layer in sources:
            if layer is None:
                continue
            # 源层对象的原子集合是**不可变**的（`mount` 会深拷贝），因此同一对象只需扫描一次：
            # 只把「上次扫到的位置」之后的原子注册进来，避免每轮对全部 $M$ 颗原子重算 `packet_key`
            # （$M=6144$ 时那是 0.7 s 的纯重复工作）。
            entry = self._scanned_sources.get(id(layer))
            n_src = int(layer.num_packets)
            start = 0
            if entry is not None and entry[0] is layer:
                start = min(int(entry[1]), n_src)
            if start == n_src:
                continue
            for idx in range(start, n_src):
                key = packet_key(layer, idx)
                if key not in self._atom_registry:
                    self._atom_registry[key] = len(self._atom_keys)
                    self._atom_keys.append(key)
                    self._atom_src.append((layer, idx))
                    added += 1
            self._scanned_sources[id(layer)] = (layer, n_src)
        m = len(self._atom_src)
        if m == 0:
            return (
                build_layer_from_rows(
                    torch.zeros((0, self.dim), dtype=torch.float64),
                    torch.zeros((0, self.dim), dtype=torch.float64),
                    dim=self.dim,
                    eta=self.eta,
                    num_oblique=self.num_oblique,
                    device=str(self.device),
                ),
                self._atom_keys,
                added,
            )
        # ---- 增量快路径：注册表严格只追加 ⇒ 旧原子行的几何张量原地保留 --------------
        # 旧实现每轮都重建 $O(M)$ 张量 + $M$ 次 `layer.xxx[idx]`（$M=6144$ 时约 0.6 s），
        # 那是「解算已 $O(1)$ 但端到端延迟仍 $O(N+M)$」的唯一剩余来源。
        if self._pool is not None and int(self._pool.num_packets) <= m:
            lo = int(self._pool.num_packets)
            if lo == m:
                return self._pool, self._atom_keys, added  # 原子集合未变 ⇒ 直接复用
            n_c, n_k, n_o, n_ob, n_ko, n_g = self._payload_rows(lo, m)
            add = build_layer_from_rows(
                n_c,
                n_k,
                dim=self.dim,
                eta=self.eta,
                num_oblique=self.num_oblique,
                omega=n_o,
                oblique_a=n_ob if self.num_oblique > 0 else None,
                kappa_obl=n_ko if self.num_oblique > 0 else None,
                geometric_gate=n_g,
                ridge=float(self.ridge),
                device=str(self.device),
            )
            self._pool = self._append_pool(add)
            self._atom_tags.extend(hashlib_key(k) for k in self._atom_keys[lo:m])
            self._atom_owner.extend([None] * int(m - lo))
            return self._pool, self._atom_keys, added

        f_c, f_k, f_o, f_ob, f_ko, f_g = self._payload_rows(0, m)
        pool = build_layer_from_rows(
            f_c,
            f_k,
            dim=self.dim,
            eta=self.eta,
            num_oblique=self.num_oblique,
            omega=f_o,
            oblique_a=f_ob if self.num_oblique > 0 else None,
            kappa_obl=f_ko if self.num_oblique > 0 else None,
            geometric_gate=f_g,
            ridge=float(self.ridge),
            device=str(self.device),
        )
        self._atom_tags = [hashlib_key(k) for k in self._atom_keys]
        self._atom_owner = [None] * m
        self._pool = pool
        return pool, self._atom_keys, added


    def _payload_rows(
        self, lo: int, hi: int
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[bool]
    ]:
        r"""把注册表第 `[lo, hi)` 段原子装配成 `build_layer_from_rows` 的参数（$O(\Delta M\cdot D)$）。"""
        n = max(0, int(hi) - int(lo))
        centers = torch.zeros((n, self.dim), dtype=torch.float64, device=self.device)
        kappa = torch.zeros((n, self.dim), dtype=torch.float64, device=self.device)
        omega = torch.zeros((n, self.dim), dtype=torch.float64, device=self.device)
        oblique = torch.zeros(
            (n, self.num_oblique, self.dim), dtype=torch.float64, device=self.device
        )
        k_obl = torch.zeros((n, self.num_oblique), dtype=torch.float64, device=self.device)
        gates: List[bool] = []
        for off in range(n):
            layer, idx = self._atom_src[int(lo) + off]
            centers[off] = layer.centers[idx].to(torch.float64).to(self.device)
            omega[off] = layer.omega[idx].to(torch.float64).to(self.device)
            kappa[off] = layer.kappa_axis[idx].clamp(min=0.0).to(self.device)
            if self.num_oblique > 0:
                base = layer.oblique_a[idx].to(torch.float64).to(self.device)
                kb = layer.kappa_obl[idx].to(torch.float64).to(self.device)
                n_base = int(base.shape[0])
                if n_base >= self.num_oblique:
                    base, kb = base[: self.num_oblique], kb[: self.num_oblique]
                else:
                    pad = self.num_oblique - n_base
                    base = torch.cat(
                        [base, torch.zeros((pad, self.dim), dtype=torch.float64, device=self.device)],
                        dim=0,
                    )
                    kb = torch.cat([kb, torch.zeros((pad,), dtype=torch.float64, device=self.device)])
                oblique[off] = base
                k_obl[off] = kb
            gates.append(bool(layer.geometric_gate[idx].item()))
        return centers, kappa, omega, oblique, k_obl, gates

    def _append_pool(self, add: TorusWavepacketLayer) -> TorusWavepacketLayer:
        r"""把 `add` 的原子行**原地追加**到持久载体（每字段一次 `torch.cat`，$O(\Delta M\cdot D)$）。"""
        pool = self._pool
        assert pool is not None
        pool.centers = torch.cat([pool.centers, add.centers], dim=0)
        pool.omega = torch.cat([pool.omega, add.omega], dim=0)
        pool.kappa_axis = torch.cat([pool.kappa_axis, add.kappa_axis], dim=0)
        pool.kappa_mask = torch.cat([pool.kappa_mask, add.kappa_mask], dim=0)
        pool.omega_mask = torch.cat([pool.omega_mask, add.omega_mask], dim=0)
        pool.geometric_gate = torch.cat([pool.geometric_gate, add.geometric_gate], dim=0)
        if self.num_oblique > 0:
            pool.oblique_a = torch.cat([pool.oblique_a, add.oblique_a], dim=0)
            pool.kappa_obl = torch.cat([pool.kappa_obl, add.kappa_obl], dim=0)
            pool.oblique_mask = torch.cat([pool.oblique_mask, add.oblique_mask], dim=0)
            pool.kappa_obl_mask = torch.cat([pool.kappa_obl_mask, add.kappa_obl_mask], dim=0)
        m_old = int(pool.weights.shape[0]) // 2
        m_add = int(add.weights.shape[0]) // 2
        w = torch.zeros((2 * (m_old + m_add), self.dim), dtype=torch.float64, device=self.device)
        if m_old:
            # `weights` 布局是 [cos: 0..M) + [sin: M..2M)：M 变化 ⇒ sin 块必须整段搬一次
            w[:m_old] = pool.weights[:m_old]
            w[m_old + m_add : m_old + m_add + m_old] = pool.weights[m_old:]
        pool.weights = w
        return pool

    def _component_key(
        self, u_c: torch.Tensor, v_c: torch.Tensor, atom_keys: Sequence[str], tag: str = ""
    ) -> str:
        r"""分量内容指纹：约束字节 + 目标字节 + 原子几何哈希 + 求解口径标签（零顺序、零计数）。"""
        h = hashlib.blake2b(digest_size=16)
        h.update(u_c.detach().to("cpu").to(torch.int8).contiguous().numpy().tobytes())
        h.update(v_c.detach().to("cpu").to(torch.float64).contiguous().numpy().tobytes())
        h.update("|".join(atom_keys).encode("utf-8"))
        h.update(f"#{tag}".encode("utf-8"))
        return h.hexdigest()


    # ------------------------------------------------------------------ 求解器
    def _group_threshold(self, w: torch.Tensor, thr: float, m: int) -> torch.Tensor:
        """与 `v23_field_ops._group_soft_threshold` 逐字同式的 row-group 软阈值。"""
        if m <= 0:
            return w
        cos_block = w[:m]
        sin_block = w[m : 2 * m]
        norms = torch.sqrt(
            (cos_block * cos_block).sum(dim=-1)
            + (sin_block * sin_block).sum(dim=-1)
            + _TINY
        )
        scale = torch.clamp(1.0 - float(thr) / norms, min=0.0)
        out = w.clone()
        out[:m] = cos_block * scale.unsqueeze(-1)
        out[m : 2 * m] = sin_block * scale.unsqueeze(-1)
        return out

    def _alive_mask(self, w: torch.Tensor, m: int) -> torch.Tensor:
        """与稠密编译完全一致的存活判据（原生范数 > `apoptosis_tol`）。"""
        block = w[:m] * w[:m] + w[m : 2 * m] * w[m : 2 * m]
        norms = torch.sqrt(block.sum(dim=-1))
        return norms > float(self.apoptosis_tol)

    def _solve_dense_component(
        self,
        phi_c: torch.Tensor,
        v_c: torch.Tensor,
        m_c: int,
        n_total: int,
        refit_ridge: float,
        debiased_refit: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        r"""路径 A：局部稠密 Group-L1 + Post-LASSO 无偏重解（与全局稠密解逐字等价）。

        等价性来自归一化缩放：全局稠密目标在分量 $c$ 上的限制是
        $\frac{1}{2N}\|\Phi_cW_c-V_c\|^2+\frac{\rho}{2}\|W_c\|^2+\lambda\sum_m\|W_{c,m}\|$，
        而求解器内部按「行数」归一化；把 $\lambda,\rho$ 同时乘以 $N/N_c$
        即得该目标的正标量倍 ⇒ **argmin 完全一致**（Post-LASSO 重解同理）。
        """
        n_c = int(phi_c.shape[0])
        scale = 1.0 if self.self_contained else float(n_total) / float(max(1, n_c))
        w, solver = solve_group_lasso_fista(
            phi_c,
            v_c,
            int(m_c),
            l1_group=float(self.l1_group) * scale,
            ridge=float(self.ridge) * scale,
        )
        alive = self._alive_mask(w, int(m_c))
        weights = w
        rel_err = float(solver["rel_err"])
        if debiased_refit:
            keep = [i for i in range(int(m_c)) if bool(alive[i].item())]
            weights = torch.zeros_like(w)
            if keep:
                keep_t = torch.tensor(keep, dtype=torch.long, device=phi_c.device)
                cols = torch.cat([phi_c[:, keep_t], phi_c[:, int(m_c) + keep_t]], dim=-1)
                k_alive = len(keep)
                if float(refit_ridge) > 0.0:
                    gram = (cols.t() @ cols) / float(max(1, n_c))
                    eye = torch.eye(int(cols.shape[1]), dtype=torch.float64, device=phi_c.device)
                    rhs = (cols.t() @ v_c) / float(max(1, n_c))
                    w_sub = torch.linalg.solve(gram + float(refit_ridge) * scale * eye, rhs)
                else:
                    # `refit_ridge == 0`：纯最小二乘的**最小范数解**（`gelsd`，CPU 确定性）。
                    # 用于「增量 vs 全量」逐 bit 对照：ridge 项一旦为正，会随全局 N 变化
                    # （等价系统的 ridge 是 `N·ρ`），逐 bit 相等就不可能。
                    sol = torch.linalg.lstsq(
                        cols.detach().to("cpu"), v_c.detach().to("cpu"), driver="gelsd"
                    ).solution
                    w_sub = sol.to(phi_c.device)
                weights[keep_t] = w_sub[:k_alive]
                weights[int(m_c) + keep_t] = w_sub[k_alive:]
            resid = phi_c @ weights - v_c
            rel_err = float(resid.norm().item()) / max(1e-12, float(v_c.norm().item()))
            alive = self._alive_mask(weights, int(m_c))
        # 全局相对残差所需的**精确**分子/分母（缓存命中时也要能累加，见 `compile`）
        final_resid = phi_c @ weights - v_c
        resid_sq = float((final_resid * final_resid).sum().item())
        target_sq = float((v_c * v_c).sum().item())
        return weights.detach(), {
            "path": "dense",
            "num_constraints": int(n_c),
            "num_atoms": int(m_c),
            "num_alive": int(alive.sum().item()),
            "iters": float(solver["iters"]),
            "rel_err": float(rel_err),
            "resid_sq": float(resid_sq),
            "target_sq": float(target_sq),
            "fista_rel_err": float(solver["rel_err"]),
        }


    def _solve_sparse_component(
        self,
        rows_l: Sequence[int],
        cols_l: Sequence[int],
        cos_l: Sequence[float],
        sin_l: Sequence[float],
        v_c: torch.Tensor,
        m_c: int,
        n_total: int,
        refit_ridge: float,
        max_iter: int = 400,
        tol: float = 1e-9,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        r"""路径 B：**纯稀疏** Group-L1 FISTA + **纯稀疏** CG 无偏重解。

        全程只用 `torch.sparse.mm`：零 $M_c\times M_c$ 稠密 Gram、零 $O(M_c^3)$ 求逆。
        Lipschitz 常数用 20 步确定性幂迭代（初值全 $1/\sqrt{2M_c}$，零随机源）估计。
        """
        dev = self.device
        n_c = int(v_c.shape[0])
        m_c = int(m_c)
        two_m = 2 * m_c
        # 分量口径缩放：全局等价口径要求 λ,ρ 乘以 N/N_c（见 `_solve_dense_component`）
        scale = 1.0 if self.self_contained else float(n_total) / float(max(1, n_c))
        l1_s = float(self.l1_group) * scale
        ridge_s = float(self.ridge) * scale
        weights = torch.zeros((two_m, self.dim), dtype=torch.float64, device=dev)
        if not rows_l or n_c == 0:
            return weights, {
                "path": "sparse",
                "num_constraints": n_c,
                "num_atoms": m_c,
                "num_alive": 0,
                "iters": 0.0,
                "cg_iters": 0.0,
                "rel_err": 0.0,
                "nnz": 0,
            }
        rows_t = torch.tensor(list(rows_l), dtype=torch.long, device=dev)
        cols_t = torch.tensor(list(cols_l), dtype=torch.long, device=dev)
        cos_t = torch.tensor(list(cos_l), dtype=torch.float64, device=dev)
        sin_t = torch.tensor(list(sin_l), dtype=torch.float64, device=dev)
        index = torch.stack([torch.cat([rows_t, rows_t]), torch.cat([cols_t, cols_t + m_c])], dim=0)
        phi_sp = torch.sparse_coo_tensor(
            index, torch.cat([cos_t, sin_t]), (n_c, two_m), device=dev
        ).coalesce()
        phi_sp_t = phi_sp.transpose(0, 1).coalesce()
        # --- Lipschitz 估计（幂迭代，确定性） ---
        x = torch.full((two_m, 1), 1.0 / math.sqrt(float(two_m)), dtype=torch.float64, device=dev)
        lam = 0.0
        for _ in range(20):
            z = torch.sparse.mm(phi_sp_t, torch.sparse.mm(phi_sp, x))
            nz = float(z.norm().item())
            if nz <= 0.0:
                lam = 0.0
                break
            x = z / nz
            lam = float((x * z).sum().item()) / float(n_c)
        lipschitz = float(lam) + float(ridge_s)
        step = 1.0 / max(lipschitz, 1e-12)
        step_l1 = step * float(l1_s)
        # --- 稀疏 FISTA ---
        w = torch.zeros((two_m, self.dim), dtype=torch.float64, device=dev)
        y = w.clone()
        t = 1.0
        iters = 0
        max_delta = float("inf")
        for it in range(int(max_iter)):
            iters = it + 1
            resid = torch.sparse.mm(phi_sp, y) - v_c
            grad = torch.sparse.mm(phi_sp_t, resid) / float(n_c) + float(ridge_s) * y
            w_next = self._group_threshold(y - step * grad, step_l1, m_c)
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
        alive = self._alive_mask(w, m_c)
        keep = [i for i in range(m_c) if bool(alive[i].item())]
        cg_iters = 0.0
        if keep:
            weights, cg_iters = self._cg_refit(
                rows_t, cols_t, cos_t, sin_t, v_c, m_c, n_c, refit_ridge * scale, keep
            )
        else:
            weights = w
        resid = torch.sparse.mm(phi_sp, weights) - v_c
        rel_err = float(resid.norm().item()) / max(1e-12, float(v_c.norm().item()))
        alive = self._alive_mask(weights, m_c)
        return weights.detach(), {
            "path": "sparse",
            "num_constraints": n_c,
            "num_atoms": m_c,
            "num_alive": int(alive.sum().item()),
            "iters": float(iters),
            "cg_iters": float(cg_iters),
            "rel_err": float(rel_err),
            "resid_sq": float((resid * resid).sum().item()),
            "target_sq": float((v_c * v_c).sum().item()),
            "nnz": int(rows_t.shape[0]),
        }


    def _cg_refit(
        self,
        rows_t: torch.Tensor,
        cols_t: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
        v_c: torch.Tensor,
        m_c: int,
        n_c: int,
        refit_ridge: float,
        keep: Sequence[int],
    ) -> Tuple[torch.Tensor, float]:
        r"""纯稀疏共轭梯度无偏重解：只解 $\left(\frac{1}{N_c}\Phi_{\text{alive}}^\top\Phi_{\text{alive}}+\rho I\right)X=\frac{1}{N_c}\Phi_{\text{alive}}^\top V$。

        稀疏矩阵乘 + 三向量递推，**零 $M_c\times M_c$ 稠密矩阵、零 $O(M_c^3)$ 求逆**。
        返回 `(全局载荷 [2M_c, D], cg_iters)`；未选中的行严格保持 `0.0`。
        """
        dev = self.device
        m_c = int(m_c)
        two_m = 2 * m_c
        k_alive = len(keep)
        keep_t = torch.tensor(list(keep), dtype=torch.long, device=dev)
        remap = {int(c): j for j, c in enumerate(keep)}
        cols_host = cols_t.detach().to("cpu").tolist()
        sel = [i for i, c in enumerate(cols_host) if int(c) in remap]
        weights = torch.zeros((two_m, self.dim), dtype=torch.float64, device=dev)
        if not sel or k_alive == 0:
            return weights, 0.0
        sel_t = torch.tensor(sel, dtype=torch.long, device=dev)
        r_sel = rows_t[sel_t]
        c_sel = torch.tensor([remap[int(cols_host[i])] for i in sel], dtype=torch.long, device=dev)
        phi_a = torch.sparse_coo_tensor(
            torch.stack([torch.cat([r_sel, r_sel]), torch.cat([c_sel, c_sel + k_alive])], dim=0),
            torch.cat([cos_t[sel_t], sin_t[sel_t]]),
            (int(n_c), 2 * k_alive),
            device=dev,
        ).coalesce()
        phi_a_t = phi_a.transpose(0, 1).coalesce()

        def _apply(xx: torch.Tensor) -> torch.Tensor:
            return torch.sparse.mm(phi_a_t, torch.sparse.mm(phi_a, xx)) / float(
                n_c
            ) + float(refit_ridge) * xx

        rhs = torch.sparse.mm(phi_a_t, v_c) / float(n_c)
        w_sub = torch.zeros_like(rhs)
        resid = rhs.clone()
        p = resid.clone()
        rs = float((resid * resid).sum().item())
        rs0 = max(rs, 1e-300)
        iters = 0.0
        for it in range(int(self.max_cg_iters)):
            iters = float(it + 1)
            ap = _apply(p)
            denom = float((p * ap).sum().item())
            if denom <= 0.0:
                break
            alpha = rs / denom
            w_sub = w_sub + alpha * p
            resid = resid - alpha * ap
            rs_new = float((resid * resid).sum().item())
            if math.sqrt(rs_new / rs0) < float(self.cg_tol):
                break
            p = resid + (rs_new / max(rs, 1e-300)) * p
            rs = rs_new
        weights[keep_t] = w_sub[:k_alive]
        weights[m_c + keep_t] = w_sub[k_alive:]
        return weights, iters

    def _rows_touched_by_new_atoms(
        self, u_host: torch.Tensor, atlas: TorusWavepacketAtlas, start: int, end: int
    ) -> List[int]:
        r"""新原子 $[start, end)$ **可能**激活的旧行下标（精确必要条件的保守筛选，零漏算）。

        原子 $m$ 在某行 $h$ 上必然真空 ⇔ $\exists d: |h_d-c_{m,d}| > r_{m,d}$
        ⇒ 只要所有可裁剪维都落在半径内，就必须重算该行（超集，绝不漏）。
        """
        n = int(u_host.shape[0])
        if n == 0 or end <= start:
            return []
        dims: List[int] = []
        seen: set = set()
        for m in range(start, end):
            for d in atlas.radii[m]:
                if d not in seen:
                    seen.add(d)
                    dims.append(int(d))
        if not dims:
            # 该原子没有任何可裁剪维（全局载波）⇒ 处处可达
            return list(range(n))
        dims.sort()
        k = end - start
        nd = len(dims)
        rad = torch.full((k, nd), 128.0, dtype=torch.float64)
        cen = torch.zeros((k, nd), dtype=torch.float64)
        for a, m in enumerate(range(start, end)):
            row_radii = atlas.radii[m]
            for j, d in enumerate(dims):
                rad[a, j] = float(row_radii.get(d, 128.0))
                cen[a, j] = float(atlas.centers_cpu[m, d])
        rows64 = u_host[:, dims].to(torch.float64)
        block = max(1, int(2_000_000 // max(1, k * nd)))
        touched: List[int] = []
        for s in range(0, n, block):
            h = rows64[s : s + block]
            diff = torch.remainder(h.unsqueeze(1) - cen.unsqueeze(0), MOD)  # [b, k, nd]
            diff = torch.where(diff > 128.0, MOD - diff, diff)
            ok = (diff <= rad.unsqueeze(0) + 1e-9).all(dim=-1)  # [b, k]
            hit = torch.nonzero(ok.any(dim=-1)).reshape(-1).tolist()
            touched.extend(s + int(x) for x in hit)
        return touched

    def _row_incidence(
        self, u_act: torch.Tensor, atlas: TorusWavepacketAtlas
    ) -> Tuple[List[int], List[int], List[float], List[float]]:
        r"""逐**行**缓存的稀疏关联图（$O(1)$ 版本增量的关键）。

        * 一行的边只取决于「该行 × 现存原子几何」，与 chunk 归属、挂载顺序无关
          ⇒ 缓存键是行字节，天然满足挂载交换律；
        * 新增原子只会影响其精确裁剪半径覆盖到的行 ⇒ 挂一个模块只需重算
          「它自己的行 + 被它几何覆盖的旧行」，其余行直接命中缓存。
        """
        n = int(u_act.shape[0])
        u_host = u_act.detach().to("cpu")
        keys = [u_host[i].numpy().tobytes() for i in range(n)]
        num_atoms = int(atlas.layer.num_packets)
        start = min(int(self._edges_atom_count), num_atoms)
        need = [i for i in range(n) if keys[i] not in self._row_edges]
        # 新原子只可能影响**已缓存**的行；若本次所有行都要算（`need` 已覆盖全集），
        # 或缓存从未建立（`start == 0`），这层筛选纯属浪费（$O(N\\cdot M\\cdot D)$）⇒ 直接跳过。
        if 0 < start < num_atoms and len(need) < n:
            cached_rows = [i for i in range(n) if keys[i] in self._row_edges]
            touched = self._rows_touched_by_new_atoms(u_host, atlas, start, num_atoms)
            allowed = set(cached_rows)
            need = sorted(set(need) | {i for i in touched if i in allowed})
        stage = atlas.layer.device
        for i in need:
            per: List[Tuple[int, float, float]] = []
            cand = atlas.query_candidates(u_act[i])
            if cand:
                idx = torch.tensor(cand, dtype=torch.long, device=stage)
                phi = atlas._features_subset(u_act[i], idx).reshape(2, -1)
                mag = torch.sqrt(phi[0] * phi[0] + phi[1] * phi[1])
                for j in torch.nonzero(mag > 0.0).reshape(-1).tolist():
                    per.append(
                        (int(cand[j]), float(phi[0, j].item()), float(phi[1, j].item()))
                    )
            self._row_edges[keys[i]] = per
        if start < num_atoms:
            self._edges_atom_count = num_atoms
        self._incidence_recomputed = int(len(need))
        rows_all: List[int] = []
        cols_all: List[int] = []
        cos_all: List[float] = []
        sin_all: List[float] = []
        for i in range(n):
            for (atom_id, cv, sv) in self._row_edges[keys[i]]:
                rows_all.append(i)
                cols_all.append(int(atom_id))
                cos_all.append(float(cv))
                sin_all.append(float(sv))
        return rows_all, cols_all, cos_all, sin_all

    # ------------------------------------------------------------------ 编译
    def compile(
        self,
        extra_atom_layers: Sequence[TorusWavepacketLayer] = (),
        prune_apoptosed: bool = False,
        debiased_refit: bool = True,
        refit_ridge: float = 1e-12,
    ) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        r"""分治稀疏编译：返回 `(compiled_layer, diag)`。

        `diag` 记录 `num_components` / `max_component_atoms` / `cache_hits` /
        `recompiled_components` / `sparse_nnz` / `density` /
        `rel_err`（**全局**相对残差 $\\sqrt{\\sum_c\\text{resid\\_sq}_c}/\\sqrt{\\sum_c\\text{target\\_sq}_c}$，
        与 `TwoLevelKnowledgeLedger.compile()` 严格同式）/ `max_component_rel_err`（最差单分量，诊断用）/
        `seconds_registry` / `seconds_atlas` / `seconds_incidence` / `seconds_solve` /
        `seconds_scatter` / `seconds_finalize` / `wall_seconds`，以及逐分量求解路径
        （`dense` / `sparse` / `cache`）与迭代数。
        """
        t_start = time.perf_counter()
        u_act, v_act = self.active_constraints()
        sources: List[Optional[TorusWavepacketLayer]] = list(self.chunk_atoms.values())
        sources.extend([layer for layer in extra_atom_layers if layer is not None])
        pool, _keys, new_atoms = self._sync_atom_registry(sources)
        t_registry = time.perf_counter()
        num_atoms = int(pool.num_packets)
        num_cons = int(u_act.shape[0])
        diag: Dict[str, object] = {
            "num_atoms": num_atoms,
            "num_constraints": num_cons,
            "l1_group": float(self.l1_group),
            "ridge": float(self.ridge),
            "new_atoms": int(new_atoms),
        }
        if num_atoms == 0 or num_cons == 0:
            # 无约束 ⇒ 所有权重必须精确为 0（持久缓冲区里的旧解必须清掉，等价于重建载体的零初始化）
            if num_atoms > 0 and int(pool.weights.shape[0]) == 2 * num_atoms:
                with torch.no_grad():
                    pool.weights.zero_()
                self._atom_owner = [None] * num_atoms
            self.compiled_layer = pool
            _target_sq = (
                float((v_act * v_act).sum().item()) if num_cons > 0 else 0.0
            )
            diag.update(
                {
                    "num_components": 0,
                    "max_component_atoms": 0,
                    "cache_hits": 0,
                    "recompiled_components": 0,
                    "sparse_nnz": 0,
                    "density": 0.0,
                    # 有约束但没有任何原子 ⇒ 预测场恒为 0 ⇒ 相对残差精确为 1.0
                    "rel_err": float(
                        math.sqrt(_target_sq) / max(1e-12, math.sqrt(_target_sq))
                    )
                    if _target_sq > 0.0
                    else 0.0,
                    "max_component_rel_err": 0.0,
                    "resid_sq": float(_target_sq),
                    "target_sq": float(_target_sq),
                    "seconds_atlas": 0.0,
                    "atom_norms_exact": [],
                    "alive": [],
                    "apoptosed": [],
                    "wall_seconds": float(time.perf_counter() - t_start),
                }
            )
            self.compile_log.append(dict(diag))
            return pool, diag

        # 图册：首轮整建，之后只做**增量插入**（行序由 registry 保证只追加 ⇒ 旧行几何不动）
        t_atlas0 = time.perf_counter()
        if self._atlas is None:
            self._atlas = TorusWavepacketAtlas(
                pool,
                num_bins=int(self.num_bins),
                leaf_size=int(self.leaf_size),
                max_depth=int(self.max_depth),
                device=str(self.device),
            )
            self._atlas_built_atoms = num_atoms
        else:
            self._atlas.rebind_layer(pool)
            if int(new_atoms) > 0:
                start = num_atoms - int(new_atoms)
                self._atlas.insert_rows(
                    pool.centers[start:num_atoms], pool.kappa_axis[start:num_atoms]
                )
            self._atlas_built_atoms = num_atoms
        atlas = self._atlas
        t_atlas = time.perf_counter()

        # 关联图：逐行缓存（挂载一个模块只需算它的新行 + 被新原子几何覆盖的旧行）
        rows_all, cols_all, cos_all, sin_all = self._row_incidence(u_act, atlas)
        t_incidence = time.perf_counter()
        inc = {
            "nnz": len(rows_all),
            "density": float(len(rows_all))
            / float(max(1, num_cons * max(1, num_atoms))),
            "mean_candidates": float(len(rows_all)) / float(max(1, num_cons)),
            "num_constraints": num_cons,
            "num_atoms": num_atoms,
            "rows_recomputed": int(self._incidence_recomputed),
        }
        self.last_incidence = dict(inc)
        comps = _union_find_components(num_cons, num_atoms, rows_all, cols_all)
        comp_of_row: Dict[int, int] = {}
        for root, (rows_c, _atoms_c) in comps.items():
            for r in rows_c:
                comp_of_row[r] = root
        edge_by_comp: Dict[int, List[int]] = {}
        for e, r in enumerate(rows_all):
            edge_by_comp.setdefault(comp_of_row[int(r)], []).append(int(e))

        # 权重缓冲区跨轮复用：旧分量解原地保留 ⇒ 缓存命中的分量不必再散射（真 $O(1)$）
        weights = pool.weights
        if int(weights.shape[0]) != 2 * num_atoms:
            weights = torch.zeros(
                (2 * num_atoms, self.dim), dtype=torch.float64, device=self.device
            )
            pool.weights = weights
            self._atom_owner = [None] * num_atoms  # 缓冲区被重建 ⇒ owner 映射一并失效
        wrote = [False] * num_atoms
        cache_hits = 0
        recompiled = 0
        solve_seconds = 0.0
        comp_log: List[Dict[str, object]] = []
        max_rel = 0.0
        rel_sum = 0.0
        rel_n = 0
        max_comp_atoms = 0
        # 全局相对残差（与 `TwoLevelKnowledgeLedger.compile()` 严格同式）：
        # rel_err = sqrt(Σ resid_sq) / max(1e-12, sqrt(Σ target_sq))
        resid_sq_total = 0.0
        target_sq_total = 0.0
        covered_rows: set = set()

        for root in sorted(comps.keys()):
            rows_c, atoms_c = comps[root]
            if not rows_c or not atoms_c:
                # 孤立无边原子 ⇒ 权重精确 0.0；孤立无边约束 ⇒ 无原子可解：二者都不进求解器
                continue
            max_comp_atoms = max(max_comp_atoms, len(atoms_c))
            rows_t = torch.tensor(rows_c, dtype=torch.long, device=self.device)
            atoms_t = torch.tensor(atoms_c, dtype=torch.long, device=self.device)
            u_c = u_act[rows_t]
            v_c = v_act[rows_t]
            comp_key = self._component_key(
                u_c,
                v_c,
                [self._atom_tags[a] for a in atoms_c],
                tag=(
                    "self"
                    if self.self_contained
                    else f"glob:{int(num_cons)}/{int(len(rows_c))}"
                ),
            )
            cached = self._component_cache.get(comp_key)
            if cached is not None:
                cache_hits += 1
                cached_w, cached_resid, cached_target, cached_rel = cached
                # 缓冲区里若仍是该分量的解（`_atom_owner` 全等）⇒ 零散射；否则从缓存写回
                if any(self._atom_owner[a] != comp_key for a in atoms_c):
                    weights[atoms_t] = cached_w[: len(atoms_c)]
                    weights[num_atoms + atoms_t] = cached_w[len(atoms_c) :]
                    for a in atoms_c:
                        self._atom_owner[a] = comp_key
                for a in atoms_c:
                    wrote[a] = True
                for r in rows_c:
                    covered_rows.add(int(r))
                resid_sq_total += float(cached_resid)
                target_sq_total += float(cached_target)
                max_rel = max(max_rel, float(cached_rel))
                rel_sum += float(cached_rel)
                rel_n += 1
                comp_log.append(
                    {
                        "atoms": len(atoms_c),
                        "constraints": len(rows_c),
                        "path": "cache",
                        "rel_err": float(cached_rel),
                    }
                )
                continue
            use_sparse = bool(self.force_sparse_solver) or len(atoms_c) > int(self.dense_cutoff)
            t_solve_one = time.perf_counter()
            if use_sparse:
                local_of = {int(g): j for j, g in enumerate(rows_c)}
                pos_of = {int(g): j for j, g in enumerate(atoms_c)}
                edges = edge_by_comp.get(root, [])
                rows_l = [local_of[int(rows_all[e])] for e in edges]
                cols_l = [pos_of[int(cols_all[e])] for e in edges]
                w_c, sub = self._solve_sparse_component(
                    rows_l,
                    cols_l,
                    [float(cos_all[e]) for e in edges],
                    [float(sin_all[e]) for e in edges],
                    v_c,
                    len(atoms_c),
                    num_cons,
                    refit_ridge,
                )
            else:
                phi_c = atlas.features_subset(u_c, atoms_c)
                w_c, sub = self._solve_dense_component(
                    phi_c,
                    v_c,
                    len(atoms_c),
                    num_cons,
                    refit_ridge,
                    debiased_refit=debiased_refit,
                )
            recompiled += 1
            solve_seconds += time.perf_counter() - t_solve_one
            self._component_cache[comp_key] = (
                w_c.detach().clone(),
                float(sub.get("resid_sq", 0.0)),
                float(sub.get("target_sq", 0.0)),
                float(sub.get("rel_err", 0.0)),
            )
            weights[atoms_t] = w_c[: len(atoms_c)]
            weights[num_atoms + atoms_t] = w_c[len(atoms_c) :]
            for a in atoms_c:
                self._atom_owner[a] = comp_key
                wrote[a] = True
            rel_c = float(sub.get("rel_err", 0.0))
            max_rel = max(max_rel, rel_c)
            rel_sum += rel_c
            rel_n += 1
            for r in rows_c:
                covered_rows.add(int(r))
            resid_sq_total += float(sub.get("resid_sq", 0.0))
            target_sq_total += float(sub.get("target_sq", 0.0))
            entry = dict(sub)
            entry.update({"atoms": len(atoms_c), "constraints": len(rows_c)})
            comp_log.append(entry)

        # 无原子覆盖的约束行：预测场恒为 0 ⇒ `resid_sq == target_sq`（必须进全局分子与分母，
        # 否则「孤立约束」会被从相对残差里悄悄抹掉）
        orphan_rows = sorted(int(r) for r in comp_of_row.keys() if int(r) not in covered_rows)
        uncovered_rows = [r for r in range(num_cons) if r not in comp_of_row]
        for r in orphan_rows + uncovered_rows:
            vt = v_act[int(r)]
            sq = float((vt * vt).sum().item())
            resid_sq_total += sq
            target_sq_total += sq

        t_solve = time.perf_counter()
        # 卸载后遗留的「上一轮写过、本轮没有分量覆盖」的原子必须精确归零
        # （等价于重建载体的全零初始化，但只碰真正变脏的行）
        stale = [
            a
            for a in range(num_atoms)
            if self._atom_owner[a] is not None and not wrote[a]
        ]
        if stale:
            st = torch.tensor(stale, dtype=torch.long, device=self.device)
            weights[st] = 0.0
            weights[num_atoms + st] = 0.0
            for a in stale:
                self._atom_owner[a] = None
        with torch.no_grad():
            pool.weights = weights
        pool.ref_u = u_act.detach().clone()
        pool.ref_v = v_act.detach().clone()
        alive = self._alive_mask(weights, num_atoms)
        atom_tags = list(self._atom_tags)
        t_finalize = time.perf_counter()
        diag.update(
            {
                "num_components": int(
                    len([r for r in comps if comps[r][0] and comps[r][1]])
                ),
                "max_component_atoms": int(max_comp_atoms),
                "cache_hits": int(cache_hits),
                "recompiled_components": int(recompiled),
                "sparse_nnz": int(inc["nnz"]),  # type: ignore[arg-type]
                "density": float(inc["density"]),  # type: ignore[arg-type]
                "mean_candidates": float(inc["mean_candidates"]),  # type: ignore[arg-type]
                "rows_recomputed": int(inc["rows_recomputed"]),  # type: ignore[arg-type]
                "seconds_registry": float(t_registry - t_start),
                "seconds_atlas": float(t_atlas - t_atlas0),
                "seconds_incidence": float(t_incidence - t_atlas),
                "seconds_solve": float(solve_seconds),
                "seconds_scatter": float(max(0.0, (t_solve - t_incidence) - solve_seconds)),
                "seconds_finalize": float(t_finalize - t_solve),
                "rel_err": float(
                    math.sqrt(max(0.0, resid_sq_total))
                    / max(1e-12, math.sqrt(max(0.0, target_sq_total)))
                ),
                "max_component_rel_err": float(max_rel),
                "resid_sq": float(resid_sq_total),
                "target_sq": float(target_sq_total),
                "rel_err_mean": float(rel_sum / max(1, rel_n)),
                "atom_norms_exact": [
                    float(x)
                    for x in torch.sqrt(
                        (weights[:num_atoms] * weights[:num_atoms]).sum(dim=-1)
                        + (
                            weights[num_atoms : 2 * num_atoms]
                            * weights[num_atoms : 2 * num_atoms]
                        ).sum(dim=-1)
                    ).tolist()
                ],
                "alive": [bool(x) for x in alive.tolist()],
                "apoptosed": [tag for tag, ok in zip(atom_tags, alive.tolist()) if not ok],
                "atom_tags": atom_tags,
                "components": comp_log,
                "wall_seconds": float(time.perf_counter() - t_start),
            }
        )
        self.last_components = comp_log
        if prune_apoptosed:
            compact, kept_tags = self._prune(pool, alive, atom_tags)
            diag["kept_atoms"] = kept_tags
            # 凋亡剪枝会重排原子下标 ⇒ 持久化载体与 owner 映射整体失效，下一轮必须重建
            self._pool = None
            self._atom_owner = []
            self._atom_tags = []
            self.compiled_layer = compact
            self.compile_log.append(dict(diag))
            return compact, diag
        self.compiled_layer = pool
        self.compile_log.append(dict(diag))
        return pool, diag

