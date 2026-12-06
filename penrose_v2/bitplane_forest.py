#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.1 支柱 3 — 残差自生长位平面森林（T^D 上的 L∞ 超立方体路由）
=====================================================================
为什么不是「固定半径球」：球把所有 D 维都当成严格 AND，无关背景维一旦偏离
就把真邻居整颗踢出支撑（硬墙 1：组合爆炸；硬墙 2：疏密不均，全局 R 必失守）。
位平面树把「参与判别的因果维」交给**树结构本身**承载：

* 树只在能降低残差方差的 `(dim, bit)` 上切分，未切分的维度天然是半圆通配 `*`；
* 叶子支持尺度由该叶最细切分位平面决定（`2^b`），**无全局半径 R**；
* 树的数量由 Deepen vs Spawn 单刀竞争自发决定，**无人工树数 H**；
* 三个相位偏移视图 `(0, 64, 128)` 消除 `63|64` 与 `127|-128` 的二进制接缝。

铁律：叶子内 `v` 恒为**最小二乘/最小能量**意义下的 cell 常量；推理只用 `(u, v)`；
全流程零激活函数、零频次计数、零样本重复次数加权。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .torus_math import clamp_v_int8, torus_add, torus_diff

BIT_MAX = 7
DEFAULT_SHIFTS: Tuple[int, ...] = (0, 64, 128)
WILDCARD_HALF_SPAN = 128.0
_EPS = 1e-6


# ----------------------------------------------------------------------------
# 环面旋转 / 位平面视图工具（全部复用 `torus_math` 的无状态模 256 算术）
# ----------------------------------------------------------------------------
def view_shift(u: torch.Tensor, shift: int) -> torch.Tensor:
    """环面相位旋转 `(u + shift) mod 256`，返回 int8（shift 允许取 0/64/128/负值）。"""
    raw = int(shift) % 256
    delta = torch.full_like(u, raw - 256 if raw >= 128 else raw, dtype=torch.int16)
    return torus_add(u.to(torch.int8), delta)


def mask_low_bits(u: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """
    逐维把低于 `bits[d]` 的低位清零（视图空间内的 cell 规范化）。

    `bits` 为 int16 [D]，取值 0..8（8 表示整维恒为零 → 该维彻底不参与判别）。
    """
    keep = ((0xFF << bits.to(torch.int16)) & 0xFF).to(torch.int16)
    low = u.to(torch.int16) & 0xFF
    masked = (low & keep) & 0xFF
    return ((masked + 128) % 256 - 128).to(torch.int8)


def mask_keep_bits(u: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """
    逐维按**实际切分位掩码** `keep[d]` 取位（未切分的维取 0xFF ⇒ 完全通配）。

    与 `mask_low_bits` 的区别（洞见 10 的 Bug 3）：`mask_low_bits` 只能表达「bits[d] 以上的
    全部位都保留」，于是树若在某维上**跳位切分**（只切 bit 5 而没切 bit 6/7），高位就会被
    错误地当成硬性要求：查询点只要在高位上与训练代表不同，权重立刻跌到 0（变真空）。
    真实语义是「只有**确实切过的位**才是判别位，其余位一律半圆通配 *」。
    """
    low = u.to(torch.int16) & 0xFF
    masked = (low & keep.to(torch.int16)) & 0xFF
    return ((masked + 128) % 256 - 128).to(torch.int8)


def torus_linf_active(
    h: torch.Tensor, u: torch.Tensor, active_dims: Sequence[int]
) -> torch.Tensor:
    """
    只在 `active_dims` 上计算的环面 L∞ 距离，返回 float32 [B, K]。

    `active_dims` 为空（通配根叶子）时恒返回 0 —— 该叶子对所有查询无条件通配。
    """
    if len(active_dims) == 0:
        return torch.zeros(
            (int(h.shape[0]), int(u.shape[0])), dtype=torch.float32, device=h.device
        )
    dims = torch.as_tensor([int(d) for d in active_dims], dtype=torch.int64, device=h.device)
    hh = h.to(torch.int8).index_select(1, dims)
    uu = u.to(torch.int8).index_select(1, dims)
    delta = torus_diff(hh[:, None, :], uu[None, :, :])
    return delta.abs().max(dim=-1).values.to(torch.float32)


def leaf_relative_linf_weights(
    h: torch.Tensor,
    u_leaf: torch.Tensor,
    active_dims: Sequence[int],
    leaf_half_span: float,
    eps: float = _EPS,
) -> torch.Tensor:
    """
    叶子内紧支撑多项式核（无全局归一化分母、无 Softmax、零规模效应）。

    * 只有在 `active_dims` 上做 L∞ 判别，未切分维度严格通配 `*`（Exp C2 零遗忘的根）；
    * 支持尺度 = 该叶最细切分位平面半宽 `2^b`（`leaf_half_span`），越界严格归零，
      因此「无任何观测落入」的区域天然是**真真空**（绝不产生虚假吸附）；
    * 叶内坐标已被 `mask_low_bits` 规范到 cell 代表值，故 `d = 0 ⟺ 落在同一 cell`。
    """
    scale = max(float(leaf_half_span), 1.0)
    d_inf = torus_linf_active(h, u_leaf, active_dims)
    return torch.clamp(1.0 - d_inf / (scale + eps), min=0.0) ** 2


def _cell_key(u_row_masked: torch.Tensor) -> bytes:
    return u_row_masked.detach().to(torch.int8).cpu().numpy().tobytes()


def _mask_lsb_bit(mask: int) -> int:
    """位掩码 → 最低有效切分位 `b`（支持尺度即 `2^b`）；空掩码退化为 0。"""
    m = int(mask) & 0xFF
    return int((m & -m).bit_length() - 1) if m else 0


# ----------------------------------------------------------------------------
# 叶子：一个 cell 的纯 `(u, v)` 微专家集合（天然单颗，多颗仅为数值兜底）
# ----------------------------------------------------------------------------
class BitPlaneLeaf:
    """位平面 cell 叶子：视图空间规范坐标 + cell 常量位移 `v` + 训练期账本。"""

    def __init__(
        self,
        u_view: torch.Tensor,
        v: torch.Tensor,
        active_dims: Sequence[int],
        split_bits: Optional[Dict[int, int]] = None,
        shift: int = 0,
        fit_idx: Optional[torch.Tensor] = None,
        ledger_q: Optional[torch.Tensor] = None,
        split_masks: Optional[Dict[int, int]] = None,
    ) -> None:
        self.u_view = u_view.to(torch.int8)
        self.v = v.to(torch.float32)
        self.active_dims = tuple(sorted(int(d) for d in active_dims))
        # 逐维「实际切分位掩码」：`split_masks[d]` 里每一个置位的 bit 都真实切过，未置位的
        # bit 一律是半圆通配 `*`。同维多次跳位切分（先 bit7 后 bit5）必须按位 OR 累积，
        # 旧实现 `min(bit)` 会把先切的高位静默丢弃（洞见 51-b）。
        masks: Dict[int, int] = {int(d): int(m) & 0xFF for d, m in (split_masks or {}).items()}
        for dim, bit in (split_bits or {}).items():
            masks[int(dim)] = masks.get(int(dim), 0) | (1 << (int(bit) & 0xFF))
        self.split_masks: Dict[int, int] = masks
        # 兼容视图：每维最低有效切分位（支持尺度 `2^b` 与旧序列化字段的唯一依赖）
        self.split_bits: Dict[int, int] = {d: _mask_lsb_bit(m) for d, m in masks.items()}
        self.shift = int(shift)
        self.fit_idx = fit_idx
        self.ledger_q = ledger_q
        self._bits_vec: Optional[torch.Tensor] = None
        self._keep_mask: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ 几何
    @property
    def dim(self) -> int:
        return int(self.u_view.shape[1])

    @property
    def half_span(self) -> float:
        """该叶最细切分位平面半宽 `2^b`（`b` = 全部切分掩码里的最低有效位）；通配叶取 128.0。"""
        if not self.split_masks:
            return WILDCARD_HALF_SPAN
        return float(1 << min(self.split_bits.values()))

    @property
    def bits_vector(self) -> torch.Tensor:
        if self._bits_vec is None:
            vec = torch.zeros((self.dim,), dtype=torch.int16, device=self.u_view.device)
            for dim, bit in self.split_bits.items():
                vec[int(dim)] = int(bit)
            self._bits_vec = vec
        return self._bits_vec

    @property
    def keep_mask(self) -> torch.Tensor:
        """每维**实际切分过的位**掩码（未切分的维 = 0xFF，即半圆通配 `*`）。"""
        if self._keep_mask is None:
            vec = torch.full((self.dim,), 0xFF, dtype=torch.int16, device=self.u_view.device)
            for dim, mask in self.split_masks.items():
                vec[int(dim)] = int(mask) & 0xFF
            self._keep_mask = vec
        return self._keep_mask

    def masked_weights(self, h_view: torch.Tensor) -> torch.Tensor:
        """查询在视图空间先按本叶**实际切分位**规范化，再算紧支撑 L∞ 权重 [n, K]。"""
        masked = mask_keep_bits(h_view, self.keep_mask)
        return leaf_relative_linf_weights(
            masked, self.u_view, self.active_dims, self.half_span
        )

    def forward(self, h_view: torch.Tensor, quantize_v: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (delta_h [n, D], has_hit [n])；纯线性叠加，零激活函数。"""
        n = int(h_view.shape[0])
        v_src = clamp_v_int8(self.v).to(torch.float32) if quantize_v else self.v
        if n == 0 or self.u_view.shape[0] == 0:
            return (
                torch.zeros((n, self.dim), dtype=torch.float32, device=h_view.device),
                torch.zeros((n,), dtype=torch.bool, device=h_view.device),
            )
        w = self.masked_weights(h_view)
        delta = (w.unsqueeze(-1) * v_src.unsqueeze(0)).sum(dim=1)
        return delta, w.max(dim=1).values > 0

    def strip_ledger(self) -> None:
        self.ledger_q = None

    # ------------------------------------------------------------------ 存盘
    def to_dict(self, include_ledger: bool = True) -> Dict[str, object]:
        """导出叶载荷（纯 CPU 张量 + Python 容器，`torch.load(weights_only=True)` 安全）。"""
        return {
            "u_view": self.u_view.detach().to("cpu").to(torch.int8),
            "v": self.v.detach().to("cpu").to(torch.float32),
            "active_dims": [int(d) for d in self.active_dims],
            "split_masks": {int(d): int(m) for d, m in self.split_masks.items()},
            "shift": int(self.shift),
            "fit_idx": None
            if self.fit_idx is None
            else self.fit_idx.detach().to("cpu").to(torch.int64),
            "ledger_q": None
            if (not include_ledger or self.ledger_q is None)
            else self.ledger_q.detach().to("cpu"),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object], device: str = "cpu") -> "BitPlaneLeaf":
        """从 `to_dict()` 载荷逐 bit 还原叶子（含「实际切分位掩码」而非仅最低位）。"""
        dev = torch.device(device)
        fit_idx = payload.get("fit_idx")
        ledger_q = payload.get("ledger_q")
        return cls(
            payload["u_view"].to(dev).to(torch.int8),  # type: ignore[union-attr]
            payload["v"].to(dev).to(torch.float32),  # type: ignore[union-attr]
            [int(d) for d in payload["active_dims"]],  # type: ignore[union-attr]
            shift=int(payload["shift"]),  # type: ignore[arg-type]
            fit_idx=None
            if fit_idx is None
            else fit_idx.to(dev).to(torch.int64),  # type: ignore[union-attr]
            ledger_q=None if ledger_q is None else ledger_q.to(dev),  # type: ignore[union-attr]
            split_masks={
                int(d): int(m) for d, m in payload["split_masks"].items()  # type: ignore[union-attr]
            },
        )

    @property
    def u(self) -> torch.Tensor:
        """原始（未旋转）空间的 cell 代表坐标 int8 [K, D]，供跨树求交与导出。"""
        return view_shift(self.u_view, (-int(self.shift)) % 256)


# ----------------------------------------------------------------------------
# 单棵位平面树
# ----------------------------------------------------------------------------
class BitPlaneTree:
    """
    单棵残差位平面树：节点 = 纯 Python dict，叶子挂 `BitPlaneLeaf`。

    * 内部节点：`{"type": "node", "bit": b, "dim": d, "left": node0, "right": node1}`
    * 叶子节点：`{"type": "leaf", "leaf": BitPlaneLeaf}`
    * 切分判据严格零魔数：只选使子节点目标 SSE 之和最小的 `(bit, dim)`，
      且要求相对方差缩减 ≥ `min_gain_ratio`；其余维度自动成为半圆通配 `*`。
    """

    def __init__(self, dim: int, shift: int = 0, max_leaf_experts: int = 32) -> None:
        self.dim = int(dim)
        self.shift = int(shift)
        self.max_leaf_experts = int(max_leaf_experts)
        self.root: Optional[Dict[str, object]] = None
        self.fit_hv: Optional[torch.Tensor] = None
        self.fit_y: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ 构建
    def build(
        self,
        u: torch.Tensor,
        y: torch.Tensor,
        max_depth: int = 1,
        min_gain_ratio: float = 0.05,
    ) -> "BitPlaneTree":
        """用给定样本生长本树（`max_depth` 为本次允许的最大深度）。"""
        hv = view_shift(u.to(torch.int8), self.shift)
        yv = y.to(torch.float32)
        self.fit_hv, self.fit_y = hv, yv
        idx = torch.arange(int(hv.shape[0]), dtype=torch.int64, device=hv.device)
        self.root = self._grow(hv, idx, yv, {}, 0, int(max_depth), float(min_gain_ratio))
        return self

    def _best_split(
        self,
        hv: torch.Tensor,
        idx: torch.Tensor,
        y: torch.Tensor,
        min_gain_ratio: float,
    ) -> Optional[Tuple[float, int, int, float]]:
        """返回 (best_sse, bit, dim, relative_gain)；无任何有效切分时返回 None。"""
        n = int(idx.numel())
        if n < 2:
            return None
        sub = hv.index_select(0, idx)
        ys = y.index_select(0, idx).to(torch.float64)
        total_sum = ys.sum(dim=0)
        total_sq = (ys * ys).sum(dim=0)
        sse_parent = float((total_sq - total_sum * total_sum / n).sum().item())
        if sse_parent <= 1e-12:
            return None
        best: Optional[Tuple[float, int, int]] = None
        for bit in range(BIT_MAX, -1, -1):
            one = ((sub.to(torch.int16) & 0xFF) >> bit) & 1  # [n, D] ∈ {0,1}
            n1 = one.sum(dim=0).to(torch.float64)  # [D]
            n0 = float(n) - n1
            onef = one.to(torch.float64).t()  # [D, n]
            s1 = onef @ ys  # [D, dm]
            q1 = onef @ (ys * ys)
            s0 = total_sum.unsqueeze(0) - s1
            q0 = total_sq.unsqueeze(0) - q1
            valid = (n1 > 0) & (n0 > 0)
            if not bool(valid.any()):
                continue
            safe1 = n1.clamp(min=1.0).unsqueeze(1)
            safe0 = n0.clamp(min=1.0).unsqueeze(1)
            sse = ((q1 - s1 * s1 / safe1) + (q0 - s0 * s0 / safe0)).sum(dim=1)
            sse = sse.masked_fill(~valid, float("inf"))
            value, dim = torch.min(sse, dim=0)
            value_f = float(value.item())
            if not (value_f < float("inf")):
                continue
            if best is None or value_f < best[0]:
                best = (value_f, int(bit), int(dim))
        if best is None:
            return None
        gain = (sse_parent - best[0]) / (sse_parent + 1e-12)
        if gain < float(min_gain_ratio):
            return None
        return best[0], best[1], best[2], float(gain)

    def _grow(
        self,
        hv: torch.Tensor,
        idx: torch.Tensor,
        y: torch.Tensor,
        used_masks: Dict[int, int],
        depth: int,
        max_depth: int,
        min_gain_ratio: float,
    ) -> Dict[str, object]:
        if idx.numel() > 1 and depth < max_depth:
            split = self._best_split(hv, idx, y, min_gain_ratio)
            if split is not None:
                _sse, bit, dim, _gain = split
                col = hv.index_select(0, idx)[:, dim].to(torch.int16) & 0xFF
                one = ((col >> bit) & 1).to(torch.bool)
                # 同维多次切分必须按位 OR 累积：先切 bit7 再切 bit5 ⇒ 0xA0（两个位都是判别位），
                # 旧实现 `min(bit)` 只会留下 5 并把 bit7 静默丢弃（洞见 51-b）。
                child_masks = dict(used_masks)
                child_masks[int(dim)] = int(child_masks.get(int(dim), 0)) | (1 << int(bit))
                return {
                    "type": "node",
                    "bit": int(bit),
                    "dim": int(dim),
                    "left": self._grow(
                        hv, idx[~one], y, dict(child_masks), depth + 1, max_depth, min_gain_ratio
                    ),
                    "right": self._grow(
                        hv, idx[one], y, dict(child_masks), depth + 1, max_depth, min_gain_ratio
                    ),
                }
        return self._make_leaf(hv, idx, y, used_masks)

    def _make_leaf(
        self,
        hv: torch.Tensor,
        idx: torch.Tensor,
        y: torch.Tensor,
        used_masks: Dict[int, int],
    ) -> Dict[str, object]:
        """把样本集压成 cell 常量叶子：同 masked 坐标聚为一颗微专家，`v` = cell 均值。"""
        keep_vec = torch.full((self.dim,), 0xFF, dtype=torch.int16, device=hv.device)
        for dim, mask in used_masks.items():
            keep_vec[int(dim)] = int(mask) & 0xFF
        active = tuple(sorted(int(d) for d in used_masks.keys()))
        if idx.numel() == 0:
            leaf = BitPlaneLeaf(
                torch.zeros((1, self.dim), dtype=torch.int8, device=hv.device),
                torch.zeros((1, self.dim), dtype=torch.float32, device=hv.device),
                active,
                {},
                self.shift,
                torch.zeros((0,), dtype=torch.int64, device=hv.device),
                split_masks=dict(used_masks),
            )
            return {"type": "leaf", "leaf": leaf}
        sub = hv.index_select(0, idx)
        masked = mask_keep_bits(sub, keep_vec)
        dims_t = torch.as_tensor(active, dtype=torch.int64, device=hv.device)
        keys = masked.index_select(1, dims_t) if active else None
        host = (
            keys.detach().cpu().numpy()
            if keys is not None
            else torch.zeros((int(idx.numel()), 1), dtype=torch.int16).numpy()
        )
        groups: Dict[bytes, List[int]] = {}
        for row in range(int(idx.numel())):
            groups.setdefault(host[row].tobytes(), []).append(row)
        ys = y.index_select(0, idx).to(torch.float32)
        reps: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for key in sorted(groups.keys()):
            sel = torch.as_tensor(groups[key], dtype=torch.int64, device=hv.device)
            rep = torch.zeros((self.dim,), dtype=torch.int8, device=hv.device)
            if active:
                rep[dims_t] = masked.index_select(0, sel[:1])[0].index_select(0, dims_t)
            reps.append(rep)
            vs.append(ys.index_select(0, sel).mean(dim=0))
        leaf = BitPlaneLeaf(
            torch.stack(reps, dim=0),
            torch.stack(vs, dim=0),
            active,
            {},
            self.shift,
            idx,
            split_masks=dict(used_masks),
        )
        return {"type": "leaf", "leaf": leaf}

    # ------------------------------------------------------------------ 结构查询
    def leaves(self) -> List[Tuple[Tuple[int, ...], Dict[str, object]]]:
        """返回 [(路径, 叶节点)]；路径按深度优先、约定 0=左 1=右（零顺序依赖）。"""
        out: List[Tuple[Tuple[int, ...], Dict[str, object]]] = []
        if self.root is None:
            return out

        def walk(node: Dict[str, object], path: Tuple[int, ...]) -> None:
            if node["type"] == "leaf":
                out.append((path, node))
                return
            walk(node["left"], path + (0,))
            walk(node["right"], path + (1,))

        walk(self.root, ())
        return out

    @property
    def split_dims(self) -> Tuple[int, ...]:
        dims: set = set()

        def walk(node: Dict[str, object]) -> None:
            if node["type"] == "leaf":
                return
            dims.add(int(node["dim"]))
            walk(node["left"])
            walk(node["right"])

        if self.root is not None:
            walk(self.root)
        return tuple(sorted(dims))

    @property
    def depth(self) -> int:
        leaves = self.leaves()
        return max((len(path) for path, _ in leaves), default=0)

    def get_leaf(self, path: Sequence[int]) -> Optional[BitPlaneLeaf]:
        node = self.root
        for step in path:
            if node is None or node["type"] == "leaf":
                return None
            node = node[int(step) == 1 and "right" or "left"]
        if node is None or node["type"] != "leaf":
            return None
        return node["leaf"]  # type: ignore[return-value]

    def replace_leaf(self, path: Sequence[int], new_node: Dict[str, object]) -> None:
        """原地把某路径上的叶子替换为新子树（Deepen 专用）。"""
        if self.root is None:
            raise RuntimeError("空树无法替换叶子")
        if not path:
            self.root = new_node
            return
        node = self.root
        for step in list(path)[:-1]:
            node = node["right"] if int(step) == 1 else node["left"]  # type: ignore[index]
        tail = int(list(path)[-1])
        node["right" if tail == 1 else "left"] = new_node  # type: ignore[index]

    # ------------------------------------------------------------------ 推理
    def route_batch(self, h: torch.Tensor) -> List[Tuple[BitPlaneLeaf, torch.Tensor]]:
        """批量路由：返回 [(叶子, 命中该叶子的行下标)]，O(depth) 单步位运算。"""
        if self.root is None:
            return []
        hv = view_shift(h.to(torch.int8), self.shift)
        out: List[Tuple[BitPlaneLeaf, torch.Tensor]] = []
        stack: List[Tuple[Dict[str, object], torch.Tensor]] = [
            (self.root, torch.arange(int(hv.shape[0]), dtype=torch.int64, device=hv.device))
        ]
        while stack:
            node, rows = stack.pop()
            if int(rows.numel()) == 0:
                continue
            if node["type"] == "leaf":
                out.append((node["leaf"], rows))  # type: ignore[arg-type]
                continue
            dim, bit = int(node["dim"]), int(node["bit"])
            col = hv.index_select(0, rows)[:, dim].to(torch.int16) & 0xFF
            one = ((col >> bit) & 1).to(torch.bool)
            stack.append((node["right"], rows[one]))  # type: ignore[arg-type]
            stack.append((node["left"], rows[~one]))  # type: ignore[arg-type]
        out.sort(key=lambda item: int(item[1].min().item()) if item[1].numel() else -1)
        return out

    def forward(
        self, h: torch.Tensor, quantize_v: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (delta_h float32 [B, D], has_hit bool [B])，零激活函数纯线性叠加。"""
        n = int(h.shape[0])
        delta = torch.zeros((n, self.dim), dtype=torch.float32, device=h.device)
        hit = torch.zeros((n,), dtype=torch.bool, device=h.device)
        if self.root is None or n == 0:
            return delta, hit
        hv = view_shift(h.to(torch.int8), self.shift)
        for leaf, rows in self.route_batch(h):
            delta_leaf, hit_leaf = leaf.forward(hv.index_select(0, rows), quantize_v=quantize_v)
            delta.index_add_(0, rows, delta_leaf)
            hit[rows] = hit[rows] | hit_leaf
        return delta, hit

    def refit_leaves(
        self,
        h: torch.Tensor,
        target: torch.Tensor,
        quantize_v: bool = False,
    ) -> float:
        """
        在固定结构上重解叶内 cell 常量（加权最小二乘闭式解，`v = Σw·y / Σw`）。

        返回本轮最大绝对更新幅（供 backfitting 收敛判定；零激活函数、零迭代步长魔数）。
        """
        if self.root is None:
            return 0.0
        hv = view_shift(h.to(torch.int8), self.shift)
        tgt = target.to(torch.float32)
        max_delta = 0.0
        for leaf, rows in self.route_batch(h):
            if int(rows.numel()) == 0 or leaf.u_view.shape[0] == 0:
                continue
            w = leaf.masked_weights(hv.index_select(0, rows))  # [n, K]
            denom = w.sum(dim=0).clamp(min=1e-9)  # [K]
            num = w.t().to(torch.float32) @ tgt.index_select(0, rows)  # [K, D]
            new_v = num / denom.unsqueeze(-1)
            mask = denom > 0
            if bool(mask.any()):
                old = leaf.v[mask]
                leaf.v[mask] = new_v[mask]
                max_delta = max(max_delta, float((leaf.v[mask] - old).abs().max().item()))
        return max_delta

    def strip_training_ledgers(self) -> None:
        """剥离全部训练期账本，推理期 100% 回归纯 `(u, v)`。"""
        for _path, node in self.leaves():
            node["leaf"].strip_ledger()  # type: ignore[union-attr]
        self.fit_hv = None
        self.fit_y = None

    # ------------------------------------------------------------------ 存盘
    @staticmethod
    def _node_to_payload(node: Dict[str, object], include_ledger: bool) -> Dict[str, object]:
        if node["type"] == "leaf":
            return {
                "type": "leaf",
                "leaf": node["leaf"].to_dict(include_ledger),  # type: ignore[union-attr]
            }
        return {
            "type": "node",
            "bit": int(node["bit"]),  # type: ignore[arg-type]
            "dim": int(node["dim"]),  # type: ignore[arg-type]
            "left": BitPlaneTree._node_to_payload(node["left"], include_ledger),  # type: ignore[arg-type]
            "right": BitPlaneTree._node_to_payload(node["right"], include_ledger),  # type: ignore[arg-type]
        }

    @staticmethod
    def _node_from_payload(node: Dict[str, object], dev: torch.device) -> Dict[str, object]:
        if node["type"] == "leaf":
            return {
                "type": "leaf",
                "leaf": BitPlaneLeaf.from_dict(node["leaf"], device=str(dev)),  # type: ignore[arg-type]
            }
        return {
            "type": "node",
            "bit": int(node["bit"]),  # type: ignore[arg-type]
            "dim": int(node["dim"]),  # type: ignore[arg-type]
            "left": BitPlaneTree._node_from_payload(node["left"], dev),  # type: ignore[arg-type]
            "right": BitPlaneTree._node_from_payload(node["right"], dev),  # type: ignore[arg-type]
        }

    def to_dict(self, include_ledger: bool = True) -> Dict[str, object]:
        """导出整棵树（切分结构 + 叶载荷 + 可选拟合账本），全部 CPU 张量。"""
        return {
            "dim": int(self.dim),
            "shift": int(self.shift),
            "max_leaf_experts": int(self.max_leaf_experts),
            "root": None
            if self.root is None
            else BitPlaneTree._node_to_payload(self.root, include_ledger),
            "fit_hv": None
            if self.fit_hv is None
            else self.fit_hv.detach().to("cpu").to(torch.int8),
            "fit_y": None
            if self.fit_y is None
            else self.fit_y.detach().to("cpu").to(torch.float32),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object], device: str = "cpu") -> "BitPlaneTree":
        """从 `to_dict()` 载荷逐 bit 还原整棵树（递归重建切分节点）。"""
        dev = torch.device(device)
        tree = cls(
            int(payload["dim"]),
            shift=int(payload["shift"]),
            max_leaf_experts=int(payload["max_leaf_experts"]),
        )
        root = payload.get("root")
        tree.root = (
            None
            if root is None
            else BitPlaneTree._node_from_payload(root, dev)  # type: ignore[arg-type]
        )
        fit_hv = payload.get("fit_hv")
        fit_y = payload.get("fit_y")
        tree.fit_hv = (
            None if fit_hv is None else fit_hv.to(dev).to(torch.int8)  # type: ignore[union-attr]
        )
        tree.fit_y = (
            None if fit_y is None else fit_y.to(dev).to(torch.float32)  # type: ignore[union-attr]
        )
        return tree


# ----------------------------------------------------------------------------
# 残差自生长位平面森林
# ----------------------------------------------------------------------------
class ResidualBitPlaneForest:
    """
    残差自生长位平面森林：树数与切分维全部由残差竞争自发决定。

    * `fit_residual`：每轮比较「Spawn 新树」与「Deepen 已有树叶子」的**单刀全局 SSE 收益**，
      取收益更大者执行（相等时优先 Spawn，保证确定性），随后做 Gauss-Seidel 式
      backfitting 重解叶内 cell 常量（加法模型的最小二乘闭式解，无需任何学习率）；
    * `forward`：Σ_tree Δh_t 的纯线性叠加，零激活函数；
    * 推理只用 `(u, v)`，训练期账本可一键 `strip_training_ledgers()` 剥离。
    """

    # 全局微专家 id 编码：ti·2^40 + leaf_ordinal·256 + expert_row
    _GID_STRIDE = 1 << 40
    _EXPERT_STRIDE = 256

    def __init__(
        self,
        dim: int,
        shifts: Sequence[int] = DEFAULT_SHIFTS,
        max_trees: int = 64,
    ) -> None:
        self.dim = int(dim)
        self.shifts = tuple(int(s) for s in shifts)
        self.max_trees = int(max_trees)
        self.trees: List[BitPlaneTree] = []

    # ------------------------------------------------------------------ 推理
    def forward(
        self, h: torch.Tensor, quantize_v: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if h.dim() == 1:
            h = h.unsqueeze(0)
        n = int(h.shape[0])
        delta = torch.zeros((n, self.dim), dtype=torch.float32, device=h.device)
        hit = torch.zeros((n,), dtype=torch.bool, device=h.device)
        for tree in self.trees:
            d_t, h_t = tree.forward(h, quantize_v=quantize_v)
            delta = delta + d_t
            hit = hit | h_t
        return delta, hit

    def field_step(
        self, h: torch.Tensor, quantize_v: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """v2.2 向量场后端协议：与 `forward` 逐字同口径，供 `mpu_step_vector` 直接接入。

        位平面森林的 `hit` 语义本就是「叶子紧支撑核 > 0」，天然区分真真空与不动点，
        因此无需任何适配层即可作为 `PenroseV2Machine` 的可插拔底座。
        """
        return self.forward(h, quantize_v=quantize_v)

    def expert_ids(self) -> List[List[int]]:
        """每棵树的叶子按深度优先顺序编号，返回 `[(叶子路径..., id)]` 便于跨树求交。"""
        out: List[List[int]] = []
        for tree in self.trees:
            ids: List[int] = []
            for ordinal, (path, _node) in enumerate(tree.leaves()):
                ids.append(ordinal)
            out.append(ids)
        return out

    def expert_gid(self, tree_index: int, leaf_ordinal: int, expert_row: int) -> int:
        """叶子内第 `expert_row` 颗微专家的全局唯一 id（与 `route_weights` 严格同构）。

        旧实现用 `ti·2^20 + leaf_ordinal` 只用叶子序号作键，叶内 `K > 1` 时多颗专家的核权重
        被**累加到同一个 id** 上，且写回时永远只取叶内第 0 颗（洞见 10 的 Bug 2）。现在把
        专家行号编进 id，`forest_affine_intersect` 才能逐颗精确读写。
        """
        return (
            int(tree_index) * self._GID_STRIDE
            + int(leaf_ordinal) * self._EXPERT_STRIDE
            + int(expert_row)
        )

    def route_weights(self, h: torch.Tensor) -> List[Dict[int, float]]:
        """
        返回每个查询命中的「全局微专家 id → 权重」字典（id 由 `expert_gid` 编码）。

        权重恒为叶内紧支撑核值（0 或 1，因为叶内坐标已规范到 cell 代表值），
        供支柱 4 的局部仿射求交构造权重行 `W_forest(h)`。
        """
        if h.dim() == 1:
            h = h.unsqueeze(0)
        n = int(h.shape[0])
        rows: List[Dict[int, float]] = [dict() for _ in range(n)]
        for ti, tree in enumerate(self.trees):
            leaf_pos = {id(node["leaf"]): k for k, (_p, node) in enumerate(tree.leaves())}
            hv = view_shift(h.to(torch.int8), tree.shift)
            for leaf, idx in tree.route_batch(h):
                w = leaf.masked_weights(hv.index_select(0, idx))
                ordinal = leaf_pos[id(leaf)]
                host = w.detach().cpu()
                for local, row in enumerate(idx.tolist()):
                    for k in range(int(leaf.u_view.shape[0])):
                        value = float(host[local, k].item())
                        if value > 0.0:
                            gid = self.expert_gid(ti, ordinal, k)
                            rows[row][gid] = rows[row].get(gid, 0.0) + value
        return rows

    # ------------------------------------------------------------------ 生长
    def _round_candidates(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        min_gain_ratio: float,
    ) -> Tuple[
        Optional[Tuple[float, "BitPlaneTree"]],
        Optional[Tuple[float, int, Tuple[int, ...], int, int]],
        float,
    ]:
        """单刀竞争：返回 (spawn 候选, deepen 候选, 当前残差平方和)。"""
        cur = float((r * r).sum().item())
        spawn: Optional[Tuple[float, BitPlaneTree]] = None
        if len(self.trees) < self.max_trees:
            for shift in self.shifts:
                tree = BitPlaneTree(self.dim, shift)
                tree.build(u, r, max_depth=1, min_gain_ratio=min_gain_ratio)
                if tree.root is None:
                    continue
                pred, _ = tree.forward(u, quantize_v=False)
                gain = cur - float(((r - pred) ** 2).sum().item())
                if spawn is None or gain > spawn[0]:
                    spawn = (gain, tree)
        deepen: Optional[Tuple[float, int, Tuple[int, ...], int, int]] = None
        for ti, tree in enumerate(self.trees):
            hv = tree.fit_hv
            if hv is None:
                continue
            for path, node in tree.leaves():
                leaf = node["leaf"]
                idx = leaf.fit_idx
                if idx is None or int(idx.numel()) < 2:
                    continue
                split = tree._best_split(hv, idx, r, min_gain_ratio)
                if split is None:
                    continue
                sse_after, bit, dim, _gain = split
                parent_abs = float((r.index_select(0, idx) ** 2).sum().item())
                gain = parent_abs - sse_after
                if deepen is None or gain > deepen[0]:
                    deepen = (gain, ti, tuple(path), int(bit), int(dim))
        return spawn, deepen, cur

    def _backfit(
        self, u: torch.Tensor, y: torch.Tensor, sweeps: int = 12, tol: float = 1e-6
    ) -> int:
        """Gauss-Seidel backfitting：加法模型的最小二乘闭式解，确定收敛、零学习率。"""
        used = 0
        for _sweep in range(int(max(1, sweeps))):
            change = 0.0
            for ti, tree in enumerate(self.trees):
                other = torch.zeros_like(y, dtype=torch.float32)
                for tj, tree_j in enumerate(self.trees):
                    if tj == ti:
                        continue
                    other = other + tree_j.forward(u, quantize_v=False)[0]
                change = max(change, tree.refit_leaves(u, y - other))
            used += 1
            if change < float(tol):
                break
        return used

    def fit_residual(
        self,
        u: torch.Tensor,
        y: torch.Tensor,
        tol: float = 1e-2,
        max_rounds: int = 16,
        max_tree_depth: int = 4,
        min_gain_ratio: float = 0.05,
    ) -> Dict[str, object]:
        """残差自生长：树数 H 与切分维集合完全由任务内在因子数自发决定。"""
        u = u.to(torch.int8)
        y = y.to(torch.float32)
        if u.dim() == 1:
            u = u.unsqueeze(0)
        actions: List[Dict[str, object]] = []
        rounds = 0
        stop_reason = "max_rounds"
        for rnd in range(1, int(max_rounds) + 1):
            pred, _ = self.forward(u, quantize_v=False)
            r = y - pred
            if r.numel() == 0 or float(r.abs().max().item()) <= float(tol):
                stop_reason = "tolerance_reached"
                break
            spawn, deepen, _cur = self._round_candidates(u, r, float(min_gain_ratio))
            if spawn is None and deepen is None:
                stop_reason = "no_valid_candidate"
                break
            draw_spawn = spawn is not None and (deepen is None or spawn[0] >= deepen[0])
            if draw_spawn:
                if spawn is None or spawn[0] <= 0.0:
                    stop_reason = "no_positive_gain"
                    break
                tree = spawn[1]
                self.trees.append(tree)
                actions.append(
                    {
                        "round": rnd,
                        "action": "spawn",
                        "gain": float(spawn[0]),
                        "shift": int(tree.shift),
                        "split_dims": [int(d) for d in tree.split_dims],
                        "depth": int(tree.depth),
                    }
                )
            else:
                gain, ti, path, bit, dim = deepen  # type: ignore[misc]
                if gain <= 0.0:
                    stop_reason = "no_positive_gain"
                    break
                if len(path) + 1 > int(max_tree_depth):
                    stop_reason = "max_tree_depth_reached"
                    break
                tree = self.trees[ti]
                leaf = tree.get_leaf(path)
                if leaf is None or leaf.fit_idx is None:
                    stop_reason = "leaf_lookup_failed"
                    break
                new_node = tree._grow(
                    tree.fit_hv,  # type: ignore[arg-type]
                    leaf.fit_idx,
                    r,
                    dict(leaf.split_masks),
                    len(path),
                    len(path) + 1,
                    float(min_gain_ratio),
                )
                tree.replace_leaf(path, new_node)
                actions.append(
                    {
                        "round": rnd,
                        "action": "deepen",
                        "gain": float(gain),
                        "tree": int(ti),
                        "path": [int(p) for p in path],
                        "bit": int(bit),
                        "dim": int(dim),
                    }
                )
            self._backfit(u, y)
            rounds = rnd
        metrics = self.evaluate(u, y)
        return {
            "num_trees": len(self.trees),
            "rounds": rounds,
            "stop_reason": stop_reason,
            "actions": actions,
            "tree_shifts": [int(t.shift) for t in self.trees],
            "tree_split_dims": [[int(d) for d in t.split_dims] for t in self.trees],
            "tree_depths": [int(t.depth) for t in self.trees],
            "tree_cells": [len(t.leaves()) for t in self.trees],
            **metrics,
        }

    def evaluate(self, u: torch.Tensor, y: torch.Tensor) -> Dict[str, object]:
        """真实前向评测（不做任何拟合），返回 MSE / 相对误差 / 命中率等原始指标。"""
        u = u.to(torch.int8)
        y = y.to(torch.float32)
        if u.dim() == 1:
            u = u.unsqueeze(0)
        pred, hit = self.forward(u, quantize_v=False)
        err = y - pred
        return {
            "mse": float((err * err).mean().item()) if err.numel() else 0.0,
            "max_abs_err": float(err.abs().max().item()) if err.numel() else 0.0,
            "relative_error": float(err.norm().item() / max(float(y.norm().item()), 1e-9)),
            "hit_rate": float(hit.to(torch.float32).mean().item()) if hit.numel() else 0.0,
            "cells_total": int(sum(len(t.leaves()) for t in self.trees)),
        }

    # ------------------------------------------------------------------ 维护
    def merge_forests(self, other: "ResidualBitPlaneForest") -> "ResidualBitPlaneForest":
        """
        异构森林并集：切分维集合相同的同构树仅保留一棵（防止同一因子被重复建树）。

        归并只做结构去冗余；叶内 `v` 需由支柱 4 的局部仿射求交在训练集上重解。
        """
        merged = ResidualBitPlaneForest(
            self.dim,
            shifts=tuple(sorted(set(self.shifts) | set(other.shifts))),
            max_trees=max(self.max_trees, other.max_trees),
        )
        seen: Dict[Tuple[int, ...], BitPlaneTree] = {}
        for tree in list(self.trees) + list(other.trees):
            key = tuple(int(d) for d in tree.split_dims)
            if key in seen:
                continue
            seen[key] = tree
            merged.trees.append(tree)
        return merged

    def strip_training_ledgers(self) -> None:
        for tree in self.trees:
            tree.strip_training_ledgers()

    # ------------------------------------------------------------------ 存盘
    def to_dict(self, include_ledger: bool = True) -> Dict[str, object]:
        """导出整座森林（视图相位 + 树结构 + 叶载荷），可直接 `torch.save`。

        与 `PenroseV2Machine.save_checkpoint()` 的 `_field_registry` 后端协议严格对称：
        森林挂到 `base_field` / `ctx_field` 后可整机逐 bit 存盘与还原。
        """
        return {
            "dim": int(self.dim),
            "shifts": [int(s) for s in self.shifts],
            "max_trees": int(self.max_trees),
            "trees": [tree.to_dict(include_ledger=include_ledger) for tree in self.trees],
        }

    @classmethod
    def from_dict(
        cls, payload: Dict[str, object], device: str = "cpu"
    ) -> "ResidualBitPlaneForest":
        """从 `to_dict()` 载荷逐 bit 还原整座森林。"""
        forest = cls(
            int(payload["dim"]),
            shifts=tuple(int(s) for s in payload["shifts"]),  # type: ignore[union-attr]
            max_trees=int(payload["max_trees"]),
        )
        forest.trees = [
            BitPlaneTree.from_dict(item, device=device)
            for item in payload["trees"]  # type: ignore[union-attr]
        ]
        return forest

    def save(self, path: str, include_ledger: bool = True) -> str:
        torch.save(self.to_dict(include_ledger=include_ledger), path)
        return path

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "ResidualBitPlaneForest":
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # torch < 2.0 无 weights_only 形参
            payload = torch.load(path, map_location="cpu")
        return cls.from_dict(payload, device=device)

    def summary(self) -> Dict[str, object]:
        return {
            "dim": self.dim,
            "num_trees": len(self.trees),
            "shifts": [int(t.shift) for t in self.trees],
            "split_dims": [[int(d) for d in t.split_dims] for t in self.trees],
            "depths": [int(t.depth) for t in self.trees],
            "cells": [len(t.leaves()) for t in self.trees],
        }
