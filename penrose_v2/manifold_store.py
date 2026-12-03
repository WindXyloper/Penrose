#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 — 微专家流形存储与环面旋转位平面索引
==================================================
* `PinSpec`：引脚类型常量（无引脚 / 读引脚 / 输出引脚 / 写引脚预留）。
* `ManifoldLayer`：唯一坐标 u:int8 [N,D] + 连续主副本 v:float32 [N,D]（推理走
  `v_int8` 量化副本，训练在连续副本上更新以防坐标漂移）+ 引脚张量 + 只读标志。
* `TorusBitPlaneIndex`：多视图环面相位偏移位平面树，零超参中位平衡分裂。

铁律：同一流形内坐标唯一（delta = 0 视为同一颗微专家，位移直接叠加）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .torus_math import (
    clamp_v_int8,
    isotropic_kernel_weights,
    torus_diff,
    torus_l2_sq,
)


class PinSpec:
    """引脚类型常量（与 MMIO 原语一一对应）。"""

    PIN_NONE = 0
    PIN_LISTEN = 1
    PIN_OUTPUT = 2
    PIN_COMMIT = 3

    NAMES = {0: "none", 1: "listen", 2: "output", 3: "commit"}


class ManifoldLayer:
    """一颗微专家流形的稠密张量存储（阶段 1/2 规模下最简且最快）。"""

    def __init__(self, dim: int, device: str = "cpu", readonly: bool = False) -> None:
        self.dim = int(dim)
        self.device = torch.device(device)
        self.readonly = bool(readonly)
        self.u = torch.zeros((0, self.dim), dtype=torch.int8, device=self.device)
        self.v = torch.zeros((0, self.dim), dtype=torch.float32, device=self.device)
        self.pin_type = torch.zeros((0,), dtype=torch.int8, device=self.device)
        self.pin_symbol = torch.full((0,), -1, dtype=torch.int32, device=self.device)
        self._key_to_idx: Optional[Dict[bytes, int]] = None
        self.index: Optional["TorusBitPlaneIndex"] = None

    # ------------------------------------------------------------------ 基础属性
    def __len__(self) -> int:
        return int(self.u.shape[0])

    @property
    def v_int8(self) -> torch.Tensor:
        """推理专用量化副本（int8），训练永远只改连续副本 `v`。"""
        return clamp_v_int8(self.v)

    def _keys(self) -> Dict[bytes, int]:
        if self._key_to_idx is None:
            host = self.u.detach().cpu().numpy()
            self._key_to_idx = {host[i].tobytes(): i for i in range(host.shape[0])}
        return self._key_to_idx

    def _invalidate(self) -> None:
        self._key_to_idx = None

    @classmethod
    def from_tensors(
        cls,
        u: torch.Tensor,
        v: Optional[torch.Tensor] = None,
        pin_type: Optional[torch.Tensor] = None,
        pin_symbol: Optional[torch.Tensor] = None,
        device: Optional[str] = None,
    ) -> "ManifoldLayer":
        """批量装载模式：直接接管张量（阶段 2 大规模压测用，避免逐行插入）。"""
        u = u.to(torch.int8)
        layer = cls(int(u.shape[1]), device=str(device or u.device))
        count = int(u.shape[0])
        layer.u = u.to(layer.device)
        layer.v = (
            torch.zeros((count, layer.dim), dtype=torch.float32, device=layer.device)
            if v is None
            else v.to(torch.float32).to(layer.device)
        )
        layer.pin_type = (
            torch.zeros((count,), dtype=torch.int8, device=layer.device)
            if pin_type is None
            else pin_type.to(torch.int8).to(layer.device)
        )
        layer.pin_symbol = (
            torch.full((count,), -1, dtype=torch.int32, device=layer.device)
            if pin_symbol is None
            else pin_symbol.to(torch.int32).to(layer.device)
        )
        layer._invalidate()
        return layer

    def _ensure_writable(self) -> None:
        if self.readonly:
            raise RuntimeError("该流形被标记为 readonly（只读底座），严禁写入微专家！")

    # ------------------------------------------------------------------ 写入
    def add_or_merge(
        self,
        u_new: torch.Tensor,
        v_new: torch.Tensor,
        pin_type: Optional[torch.Tensor | int] = None,
        pin_symbol: Optional[torch.Tensor | int] = None,
    ) -> torch.Tensor:
        """按坐标唯一性追加或叠加微专家，返回写入后各行的索引 int64 [M]。"""
        self._ensure_writable()
        if u_new.dim() == 1:
            u_new = u_new.unsqueeze(0)
        if v_new.dim() == 1:
            v_new = v_new.unsqueeze(0)
        m = int(u_new.shape[0])
        if m == 0:
            return torch.zeros((0,), dtype=torch.int64, device=self.device)
        u_new = u_new.to(torch.int8).to(self.device)
        v_new = v_new.to(torch.float32).to(self.device)

        def _as_col(value, dtype, fill):
            if value is None:
                return torch.full((m,), fill, dtype=dtype, device=self.device)
            col = torch.as_tensor(value, dtype=dtype, device=self.device).reshape(-1)
            if col.numel() == 1 and m > 1:
                col = col.expand(m)
            if col.numel() != m:
                raise ValueError(f"引脚列长度 {col.numel()} 与新增微专家数 {m} 不一致")
            return col

        pt_new = _as_col(pin_type, torch.int8, PinSpec.PIN_NONE)
        ps_new = _as_col(pin_symbol, torch.int32, -1)

        keys = self._keys()
        host_u = u_new.detach().cpu().numpy()
        out_idx: List[int] = []
        append_u: List[torch.Tensor] = []
        append_v: List[torch.Tensor] = []
        append_pt: List[int] = []
        append_ps: List[int] = []
        for r in range(m):
            key = host_u[r].tobytes()
            if key in keys:
                idx = keys[key]
                self.v[idx] = self.v[idx] + v_new[r]
                if int(pt_new[r]) != PinSpec.PIN_NONE:
                    self.pin_type[idx] = pt_new[r]
                    self.pin_symbol[idx] = ps_new[r]
                out_idx.append(idx)
            else:
                idx = len(self) + len(append_u)
                keys[key] = idx
                append_u.append(u_new[r])
                append_v.append(v_new[r])
                append_pt.append(int(pt_new[r]))
                append_ps.append(int(ps_new[r]))
                out_idx.append(idx)
        if append_u:
            self.u = torch.cat([self.u, torch.stack(append_u, dim=0)], dim=0)
            self.v = torch.cat([self.v, torch.stack(append_v, dim=0)], dim=0)
            self.pin_type = torch.cat(
                [self.pin_type, torch.tensor(append_pt, dtype=torch.int8, device=self.device)], dim=0
            )
            self.pin_symbol = torch.cat(
                [self.pin_symbol, torch.tensor(append_ps, dtype=torch.int32, device=self.device)], dim=0
            )
        return torch.tensor(out_idx, dtype=torch.int64, device=self.device)


    # ------------------------------------------------------------------ 检索
    def query_radius(
        self,
        h: torch.Tensor,
        radius: float,
        max_k: int = 32,
        chunk_elems: int = 4_194_304,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """精确半径检索，返回 (indices [B,K], delta int16 [B,K,D], mask bool [B,K])。"""
        if h.dim() == 1:
            h = h.unsqueeze(0)
        h = h.to(torch.int8).to(self.device)
        batch = int(h.shape[0])
        count = len(self)
        k = int(min(max_k, count))
        if count == 0 or k <= 0:
            return (
                torch.zeros((batch, 0), dtype=torch.int64, device=self.device),
                torch.zeros((batch, 0, self.dim), dtype=torch.int16, device=self.device),
                torch.zeros((batch, 0), dtype=torch.bool, device=self.device),
            )
        radius_sq = float(radius) * float(radius)
        block = int(max(1, chunk_elems // max(1, self.dim)))
        best_val = torch.full((batch, k), float("inf"), dtype=torch.float32, device=self.device)
        best_idx = torch.zeros((batch, k), dtype=torch.int64, device=self.device)
        for start in range(0, count, block):
            stop = min(start + block, count)
            delta = torus_diff(h[:, None, :], self.u[None, start:stop, :])
            d2 = torus_l2_sq(delta)
            local_val, local_idx = d2.masked_fill(d2 > radius_sq, float("inf")).topk(
                k, dim=1, largest=False
            )
            merged_val = torch.cat([best_val, local_val], dim=1)
            merged_idx = torch.cat([best_idx, local_idx + start], dim=1)
            best_val, pick = merged_val.topk(k, dim=1, largest=False)
            best_idx = merged_idx.gather(1, pick)
        gathered = self.u[best_idx]
        delta_out = torus_diff(h[:, None, :], gathered).to(torch.int16)
        mask = torch.isfinite(best_val)
        return best_idx, delta_out, mask

    def field_at(
        self,
        h: torch.Tensor,
        radius: float,
        max_k: int = 32,
        quantize_v: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """该流形在 h 处产生的纯线性向量场，返回 (delta_h float [B,D], weight_sum [B])。"""
        if h.dim() == 1:
            h = h.unsqueeze(0)
        idx, delta, mask = self.query_radius(h, radius, max_k=max_k)
        if idx.numel() == 0:
            return (
                torch.zeros_like(h, dtype=torch.float32, device=self.device),
                torch.zeros(h.shape[0], dtype=torch.float32, device=self.device),
            )
        weights = isotropic_kernel_weights(delta, radius) * mask.to(torch.float32)
        v_src = self.v_int8.to(torch.float32) if quantize_v else self.v
        delta_h = (weights.unsqueeze(-1) * v_src[idx]).sum(dim=1)
        return delta_h, weights.sum(dim=1)

    def expert_at(self, u_query: torch.Tensor) -> int:
        """返回与 u_query 完全同坐标的微专家索引，不存在则返回 -1。"""
        key = u_query.detach().to(torch.int8).cpu().numpy().reshape(-1).tobytes()
        return int(self._keys().get(key, -1))

    # ------------------------------------------------------------------ 维护
    def prune_zero_experts(self, tol: float = 0.5, keep_pinned: bool = True) -> int:
        """回收零位移微专家，返回清理数量（Exp 1B 的保留/回收对照入口）。"""
        self._ensure_writable()
        count = len(self)
        if count == 0:
            return 0
        keep = self.v.abs().amax(dim=1) >= float(tol)
        if keep_pinned:
            keep = keep | (self.pin_type != PinSpec.PIN_NONE)
        removed = int((~keep).sum().item())
        if removed:
            self.u = self.u[keep]
            self.v = self.v[keep]
            self.pin_type = self.pin_type[keep]
            self.pin_symbol = self.pin_symbol[keep]
            self._invalidate()
        return removed

    def clone(self) -> "ManifoldLayer":
        """深拷贝，供多端独立训练分支。"""
        out = ManifoldLayer(self.dim, device=str(self.device), readonly=False)
        out.u = self.u.clone()
        out.v = self.v.clone()
        out.pin_type = self.pin_type.clone()
        out.pin_symbol = self.pin_symbol.clone()
        out._invalidate()
        return out

    def pin_summary(self) -> Dict[str, int]:
        return {
            "total": len(self),
            "listen": int((self.pin_type == PinSpec.PIN_LISTEN).sum().item()),
            "output": int((self.pin_type == PinSpec.PIN_OUTPUT).sum().item()),
            "commit": int((self.pin_type == PinSpec.PIN_COMMIT).sum().item()),
        }

    # ------------------------------------------------------------------ 位平面索引
    def bind_index(
        self, index: Optional["TorusBitPlaneIndex"] = None, **kwargs
    ) -> "TorusBitPlaneIndex":
        """绑定（或就地重建）环面位平面索引，供大规模召回压测与在线取址。"""
        self.index = index if index is not None else TorusBitPlaneIndex(**kwargs)
        self.index.build(self.u)
        return self.index

    def query_radius_via_index(
        self, h: torch.Tensor, radius: float, max_k: int = 32
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """单点查询：先用位平面索引取候选块，再在候选上做精确环面精排。"""
        if self.index is None or self.index.count != len(self):
            idx, delta, mask = self.query_radius(h, radius, max_k=max_k)
            return idx, delta, mask, {
                "leaf_blocks_read": 0.0,
                "candidate_count": float(len(self)),
            }
        blocks, stats = self.index.query_candidates(h, probe_bits_margin=0)
        if not blocks:
            empty = torch.zeros((1, 0), dtype=torch.int64, device=self.device)
            return (
                empty,
                torch.zeros((1, 0, self.dim), dtype=torch.int16, device=self.device),
                torch.zeros((1, 0), dtype=torch.bool, device=self.device),
                stats,
            )
        cand = torch.unique(torch.cat(blocks)).to(self.device)
        sub_u = self.u[cand]
        query = h.detach().to(torch.int8).to(self.device).reshape(1, -1)
        delta = torus_diff(query[:, None, :], sub_u[None, :, :])
        d2 = torus_l2_sq(delta)
        k = int(min(max_k, cand.numel()))
        val, loc = d2.masked_fill(d2 > float(radius) ** 2, float("inf")).topk(
            k, dim=1, largest=False
        )
        picked = cand[loc]
        stats = dict(stats)
        stats["candidate_count"] = float(cand.numel())
        return (
            picked,
            delta.gather(1, loc.unsqueeze(-1).expand(-1, -1, self.dim)),
            torch.isfinite(val),
            stats,
        )


def _shift_uint8(u: torch.Tensor, shift: int) -> torch.Tensor:
    """无符号相位偏移 (u_uint8 + shift) & 0xFF，用于消除二进制接缝。"""
    return ((u.to(torch.int16) & 0xFF) + int(shift)) & 0xFF


class TorusBitPlaneIndex:
    """
    环面旋转位平面基数树（多视图相位偏移消除 63|64、127|-128 二进制接缝）。

    * 每个视图把无符号坐标 `(u + shift) & 0xFF` 按 Bit 7 -> Bit 0 递归二分；
    * 分裂维严格零超参：在最高仍有区分度的位平面内，选 0/1 分布最接近 50/50 的维度
      （均匀锁死维度自动被忽略）；
    * 叶子规模恒 ≤ `bucket_size`（同一位平面内可沿不同维度连续分裂，可用 `max_leaf_size`
      在线核查），按连续块存储，便于统计读页数。
    """

    def __init__(
        self,
        bucket_size: int = 256,
        shifts: Sequence[int] = (0, 64, 128),
        device: str = "cpu",
    ) -> None:
        self.bucket_size = int(bucket_size)
        self.shifts = tuple(int(s) for s in shifts)
        self.device = torch.device(device)
        self.trees: List[Tuple[int, tuple]] = []
        self.count = 0
        self.max_leaf_size = 0

    def build(self, u: torch.Tensor) -> "TorusBitPlaneIndex":
        # 统一驻留在本索引设备上；位平面只需 8 位，用 uint8 存储（较 int64 省 8 倍内存）。
        u = u.to(torch.int8).to(self.device)
        self.count = int(u.shape[0])
        self.trees = []
        self.max_leaf_size = 0
        for shift in self.shifts:
            ub = _shift_uint8(u, shift).to(torch.uint8)
            ids = torch.arange(self.count, dtype=torch.int64, device=self.device)
            tree = self._split(ub, ids, 7)
            self.max_leaf_size = max(self.max_leaf_size, self._max_leaf(tree))
            self.trees.append((shift, tree))
        return self

    def _max_leaf(self, node: tuple) -> int:
        """递归统计最大叶子规模（用于验证「叶子规模 <= bucket_size」不变式）。"""
        if node[0] == "leaf":
            return int(node[1].numel())
        return max(self._max_leaf(node[3]), self._max_leaf(node[4]))

    def _split(
        self,
        ub: torch.Tensor,
        ids: torch.Tensor,
        bit: int,
        avail: Optional[torch.Tensor] = None,
    ) -> tuple:
        """
        递归二分（零超参：分裂维恒取「该位平面内 0/1 分布最接近 50/50 的未用维度」）。

        关键不变式（v2.1 修复）：**同一位平面内可沿不同维度连续分裂多次**，直到该位平面
        所有维度在该节点上都无区分度，才降到位平面 `bit − 1` 并重置可用维度集合。
        旧实现每下降一层无条件 `b − 1`，使树深被硬限在 8 层；当
        `N > bucket_size · 2^8` 时叶子必然超容（索引退化成 O(N) 线性扫描，内存收益归零）。
        """
        if ids.numel() <= self.bucket_size:
            return ("leaf", ids)
        n_dims = int(ub.shape[1])
        current = (
            torch.ones(n_dims, dtype=torch.bool, device=ub.device) if avail is None else avail
        )
        b = int(bit)
        while b >= 0:
            if bool(current.any()):
                bits = (ub[ids, :] >> b) & 1
                total = int(ids.numel())
                ones = bits.sum(dim=0)
                valid = (ones > 0) & (ones < total) & current
                if bool(valid.any()):
                    imbalance = (ones.to(torch.float32) / float(total) - 0.5).abs()
                    imbalance = imbalance.masked_fill(~valid, 2.0)
                    split_dim = int(torch.argmin(imbalance).item())
                    is_one = bits[:, split_dim].to(torch.bool)
                    rest = current.clone()
                    rest[split_dim] = False
                    return (
                        "node",
                        b,
                        split_dim,
                        self._split(ub, ids[~is_one], b, rest),
                        self._split(ub, ids[is_one], b, rest),
                    )
            b -= 1
            current = torch.ones(n_dims, dtype=torch.bool, device=ub.device)
        return ("leaf", ids)

    def query_candidates(
        self, h: torch.Tensor, probe_bits_margin: int = 0
    ) -> Tuple[List[torch.Tensor], Dict[str, float]]:
        """返回候选索引块列表与统计（`leaf_blocks_read`、`candidate_count`）。"""
        q = h.detach().to(torch.int8).to(self.device).reshape(-1)
        blocks: List[torch.Tensor] = []
        blocks_read = 0
        for shift, root in self.trees:
            ub_q = _shift_uint8(q, shift).to(torch.uint8)
            stack = [root]
            while stack:
                node = stack.pop()
                if node[0] == "leaf":
                    if node[1].numel() > 0:
                        blocks.append(node[1])
                        blocks_read += 1
                    continue
                _, b, d, left, right = node
                bit_val = int(((ub_q[d] >> b) & 1).item())
                near, far = (right, left) if bit_val == 1 else (left, right)
                stack.append(near)
                if probe_bits_margin > 0:
                    stack.append(far)
        candidates = (
            torch.cat(blocks)
            if blocks
            else torch.zeros((0,), dtype=torch.int64, device=self.device)
        )
        stats = {
            "leaf_blocks_read": float(blocks_read),
            "candidate_count": float(candidates.numel()),
            "views": float(len(self.trees)),
        }
        return blocks, stats
