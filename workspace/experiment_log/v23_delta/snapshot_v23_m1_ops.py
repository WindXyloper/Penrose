#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.3-delta（M1）—— 零手工波包自组织世界流形 / 版本化知识半格 / 路线 1 会话引擎
================================================================================

本模块**只组合已核验基元**，不引入任何新的数值内核、激活函数或计数通路：

* 统一编解码 `UnifiedWorldCodec`：`blake2b` 确定性选轴（零随机源 / 零顺序依赖）；
* 自组织世界流形 `SelfOrganizingWorldManifold`：圆集中度自动提候选波包 +
  `TwoLevelKnowledgeLedger` 的 Post-LASSO 统一编译 ↔ 冻结场退火引力/斥力松弛（E/M 闭环）；
* 版本化知识半格 `VersionedKnowledgeGraph`：外层挂载集即 Git 式提交层，
  零人工标签的残差 + 跨图连通度孤岛审计；
* 路线 1 会话引擎 `Route1SessionEngine`：无过滤 S3（全部 token 一律平等入层）+
  零手工 S1 的两拍线性叠加推理。

铁律：零激活函数（只用 `clamp` / `x*x`）、零频次计数、零随机种子、零 BPTT、
零手工任务波包、零人工类别分维、零外验停用词表。
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .torus_math import torus_add
from .v23_field_ops import (
    AnnealedGravityRelaxer,
    SessionWavepacketWriter,
    TwoLevelKnowledgeLedger,
    packet_key,
)
from .wavepacket_layer import TWO_PI_OVER_MOD, TorusWavepacketLayer

_TINY = 1e-24
_MOD = 256.0


# ---------------------------------------------------------------------------- #
# 1. 工具：严格模 256 的 int8 归约（唯一入口，零频次/零顺序）
# ---------------------------------------------------------------------------- #
def wrap_int8(values: torch.Tensor) -> torch.Tensor:
    """把任意整型/浮点落点严格折回 `[-128, 127]` 的 int8 环面坐标。"""
    raw = torch.round(values.to(torch.float64)).to(torch.int64)
    return (torch.remainder(raw + 128, 256) - 128).to(torch.int8)


def wrap_int8_level(level: float) -> int:
    """单标量口径的同一归约（供键维层级比较复用）。"""
    return int((int(round(float(level))) + 128) % 256 - 128)



# ---------------------------------------------------------------------------- #
# 2. 统一 64 维环面编解码器（纯硬件总线划分，绝无任务类别分维）
# ---------------------------------------------------------------------------- #
class UnifiedWorldCodec:
    r"""
    任务无关的统一 `64D` 环面编解码器。

    维度划分**只是总线划分**，与任何任务类别无关：

    * `dims 0..intrinsic_dim-1`（默认 48 维）：实体内禀流形自由坐标（引力可塑）；
    * `dims intrinsic_dim..dim-1`（默认 16 维）：只读查询总线（`free_mask = False`），
      保证松弛实体时绝不篡改查询脉冲坐标。

    全部映射由 `blake2b(tag, digest_size=16)` 确定性给出（零随机种子、零顺序依赖）。
    """

    def __init__(
        self,
        dim: int = 64,
        intrinsic_dim: int = 48,
        device: str = "cpu",
        axes_per_behavior: int = 2,
        behavior_amplitude: int = 32,
        axes_per_query: int = 3,
        query_amplitude: float = 64.0,
        axes_per_answer: int = 4,
        answer_amplitude: float = 48.0,
        axes_per_token: int = 4,
        token_amplitude: int = 64,
    ) -> None:
        self.dim = int(dim)
        self.intrinsic_dim = int(intrinsic_dim)
        if not (0 < self.intrinsic_dim < self.dim):
            raise ValueError("intrinsic_dim 必须严格落在 (0, dim) 内")
        self.device = torch.device(device)
        self.axes_per_behavior = int(max(1, axes_per_behavior))
        self.behavior_amplitude = int(behavior_amplitude)
        self.axes_per_query = int(max(1, axes_per_query))
        self.query_amplitude = float(query_amplitude)
        self.axes_per_answer = int(max(1, axes_per_answer))
        self.answer_amplitude = float(answer_amplitude)
        self.axes_per_token = int(max(1, axes_per_token))
        self.token_amplitude = int(token_amplitude)
        self.free_mask = torch.zeros(self.dim, dtype=torch.bool, device=self.device)
        self.free_mask[: self.intrinsic_dim] = True

    # ------------------------------------------------------------------ 哈希
    @staticmethod
    def digest(tag: str) -> bytes:
        return hashlib.blake2b(str(tag).encode("utf-8"), digest_size=16).digest()

    def axes(self, tag: str, count: int, low: int, high: int) -> List[Tuple[int, int]]:
        """确定性导出 `count` 根**互异**轴（落在 `[low, high)`）与 `±` 符号。"""
        digest = self.digest(tag)
        span = int(high - low)
        used: List[int] = []
        out: List[Tuple[int, int]] = []
        for slot in range(int(count)):
            at = (2 * slot) % 14
            raw = int.from_bytes(digest[at : at + 2], "big")
            axis = int(low) + raw % span
            while axis in used:
                axis = int(low) + (axis - int(low) + 1) % span
            used.append(axis)
            sign = 1 if ((digest[8 + (slot % 8)] >> (slot % 8)) & 1) else -1
            out.append((int(axis), int(sign)))
        return out

    # ------------------------------------------------------------------ 向量
    def behavior_vector(self, query: str, answer: str) -> torch.Tensor:
        r"""(q, y) → `int16 [dim]`：内禀区 2 根轴 `±behavior_amplitude`，查询总线恒 0。"""
        vec = torch.zeros(self.dim, dtype=torch.int16)
        for axis, sign in self.axes(
            f"B::{query}={answer}", self.axes_per_behavior, 0, self.intrinsic_dim
        ):
            vec[axis] = int(sign) * self.behavior_amplitude
        return vec

    def behavior_support(self, query: str, answer: str) -> Tuple[int, ...]:
        """行为向量在内禀区的非零轴元组（供 M 步反自泄露排除）。"""
        vec = self.behavior_vector(query, answer)
        return tuple(int(i) for i in torch.nonzero(vec != 0).reshape(-1).tolist())

    def query_pulse(self, query: str) -> torch.Tensor:
        r"""查询脉冲 `float64 [dim]`：只在查询总线上 3 根轴 `±query_amplitude`。"""
        vec = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        for axis, sign in self.axes(
            f"Q::{query}", self.axes_per_query, self.intrinsic_dim, self.dim
        ):
            vec[axis] = float(sign) * self.query_amplitude
        return vec

    def query_pulse_int(self, query: str) -> torch.Tensor:
        """查询脉冲的整数落点（供 `torus_add` 直接消费）。"""
        return self.query_pulse(query).to(torch.int32)

    def answer_vector(
        self, query: str, answer: str, intrinsic_only: bool = True
    ) -> torch.Tensor:
        r"""答案向量 `float64 [dim]`：内禀区（默认）4 根轴 `±answer_amplitude`。"""
        high = self.intrinsic_dim if intrinsic_only else self.dim
        vec = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        for axis, sign in self.axes(
            f"A::{query}={answer}", self.axes_per_answer, 0, high
        ):
            vec[axis] = float(sign) * self.answer_amplitude
        return vec

    def token_code(self, token: str) -> torch.Tensor:
        r"""令牌码 `int8 [dim]`：内禀区 4 根轴 `±token_amplitude`，查询总线恒 0。"""
        raw = torch.zeros(self.dim, dtype=torch.int32, device=self.device)
        for axis, sign in self.axes(
            f"TOK::{token}", self.axes_per_token, 0, self.intrinsic_dim
        ):
            raw[axis] = int(sign) * self.token_amplitude
        return wrap_int8(raw)

    def token_support(self, token: str) -> Tuple[int, ...]:
        code = self.token_code(token)
        return tuple(int(i) for i in torch.nonzero(code != 0).reshape(-1).tolist())

    # ------------------------------------------------------------------ 解码
    def decode_answer(
        self,
        delta: torch.Tensor,
        query: str,
        candidates: Sequence[str],
        vacuum_tol: float = 1e-6,
    ) -> Dict[str, object]:
        """L2 最近邻解码；严格真空（`‖δ‖ == 0`）绝不硬凑成最近邻答案。"""
        vec = delta.to(torch.float64).reshape(self.dim)
        norm = float(vec.norm().item())
        if norm <= float(vacuum_tol):
            return {
                "decoded": "<VACUUM>",
                "err": float("inf"),
                "norm": 0.0,
                "is_vacuum": True,
            }
        best = "<VACUUM>"
        best_err = float("inf")
        for cand in sorted({str(c) for c in candidates}):
            err = float((vec - self.answer_vector(query, cand)).norm().item())
            if err < best_err:
                best_err = err
                best = cand
        return {"decoded": best, "err": best_err, "norm": norm, "is_vacuum": False}


# ---------------------------------------------------------------------------- #
# 3. 自组织世界流形（M1-1）：零手工波包的确定性 E/M 闭环
# ---------------------------------------------------------------------------- #
class SelfOrganizingWorldManifold:
    r"""
    **唯一一张** `TorusWavepacketLayer` 上的零手工波包自组织引擎。

    一个完整轮次 = 两次纯几何动作：

    * **M 步** `compile_unified_field`：由「圆集中度」自动提出候选波包
      （共享事实 → 全共享核 + 2 维子空间切面；个体事实 → 全活跃支撑个体包），
      再用 `TwoLevelKnowledgeLedger` 的 Group-L1 + Post-LASSO 无偏重解
      **一次性**解出唯一统一世界场（多余原子精确凋亡为 `0.0`）；
    * **E 步** `relax_entities_em_step`：在**严格冻结**的统一场上，逐实体用
      4 段退火引力/斥力松弛重定位内禀坐标（零随机源、零 BPTT、顺序无关）。

    反自泄露：预测 `(q, y)` 的波包**禁止**锁定 `(q, y)` 自身哈希轴（`forbidden_dims`），
    否则训练集靠自读作弊、留出类比必崩。
    """

    DEFAULT_RELAX_SCHEDULE: Tuple[Tuple[float, float, int, float], ...] = (
        (0.06, 0.0, 120, 1.5),
        (0.18, 0.0, 100, 1.0),
        (0.45, 0.0, 100, 0.6),
        (1.0, 0.05, 80, 0.35),
    )

    def __init__(
        self,
        codec: Optional[UnifiedWorldCodec] = None,
        dim: int = 64,
        eta: float = 0.05,
        kappa_intrinsic: float = 3.0,
        kappa_query: float = 6.0,
        l1_group: float = 0.05,
        refit_ridge: float = 1e-12,
        device: str = "cpu",
        num_oblique: int = 0,
        relax_schedule: Optional[Sequence[Tuple[float, float, int, float]]] = None,
        reg_stay: float = 1e-4,
        core_r_min: float = 0.90,
        core_abs_min: float = 16.0,
        active_abs_min: float = 16.0,
        subpair_top: int = 8,
    ) -> None:
        self.codec = codec if codec is not None else UnifiedWorldCodec(dim=dim, device=device)
        self.dim = int(self.codec.dim)
        self.eta = float(eta)
        self.kappa_intrinsic = float(kappa_intrinsic)
        self.kappa_query = float(kappa_query)
        self.l1_group = float(l1_group)
        self.refit_ridge = float(refit_ridge)
        self.device = torch.device(device)
        self.num_oblique = int(max(0, num_oblique))
        self.reg_stay = float(reg_stay)
        self.core_r_min = float(core_r_min)
        self.core_abs_min = float(core_abs_min)
        self.active_abs_min = float(active_abs_min)
        self.subpair_top = int(max(2, subpair_top))
        self.relax_schedule = tuple(
            (float(k), float(e), int(s), float(l))
            for (k, e, s, l) in (relax_schedule or self.DEFAULT_RELAX_SCHEDULE)
        )
        self.relaxer = AnnealedGravityRelaxer(
            dim=self.dim,
            free_mask=self.codec.free_mask,
            schedule=self.relax_schedule,
            device=str(self.device),
        )
        self.entity_coords: Dict[str, torch.Tensor] = {}
        self.field: Optional[TorusWavepacketLayer] = None
        self.ledger: Optional[TwoLevelKnowledgeLedger] = None
        self.round_log: List[Dict[str, object]] = []

    # ------------------------------------------------------------------ 规范化
    @staticmethod
    def canonicalize_facts(
        facts: Sequence[Tuple[str, str, str]]
    ) -> List[Tuple[str, str, str]]:
        """`sorted(set(...))`：100× 复制与任意乱序一律坍缩成逐 bit 相同的规范列表。"""
        return sorted({(str(e), str(q), str(y)) for (e, q, y) in facts})

    @staticmethod
    def entities_of(facts: Sequence[Tuple[str, str, str]]) -> List[str]:
        return sorted({str(e) for (e, _q, _y) in facts})

    # ------------------------------------------------------------------ Round 0
    def initial_coords(
        self, facts: Sequence[Tuple[str, str, str]]
    ) -> Dict[str, torch.Tensor]:
        """冷启动内禀坐标：该实体全部行为向量的整数和（零任务语义）。"""
        facts = self.canonicalize_facts(facts)
        out: Dict[str, torch.Tensor] = {}
        for entity in self.entities_of(facts):
            raw = torch.zeros(self.dim, dtype=torch.int32, device=self.device)
            for (e, q, y) in facts:
                if e == entity:
                    raw = raw + self.codec.behavior_vector(q, y).to(torch.int32).to(self.device)
            out[entity] = wrap_int8(raw)
        return out

    # ------------------------------------------------------------------ 观测
    def observations(
        self,
        facts: Sequence[Tuple[str, str, str]],
        entity_coords: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """`u_i = z(e) + pulse(q)`（模 256），`v_i = answer_vector(q, y)`。"""
        centers: List[torch.Tensor] = []
        targets: List[torch.Tensor] = []
        for (e, q, y) in facts:
            zero = torch.zeros(self.dim, dtype=torch.int8, device=self.device)
            u = torus_add(
                entity_coords[e].to(torch.int8).to(self.device),
                self.codec.query_pulse_int(q).to(self.device),
            )
            centers.append(zero.to(torch.int8).to(self.device) + u)
            targets.append(self.codec.answer_vector(q, y))
        if not centers:
            return (
                torch.zeros((0, self.dim), dtype=torch.int8, device=self.device),
                torch.zeros((0, self.dim), dtype=torch.float64, device=self.device),
            )
        return torch.stack(centers, dim=0), torch.stack(targets, dim=0)

    # ------------------------------------------------------------------ 原子
    def _append_atom(
        self, layer: TorusWavepacketLayer, centers: Dict[int, float], kappas: Dict[int, float]
    ) -> None:
        center = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        kappa = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        for dim, value in centers.items():
            center[int(dim)] = float(value)
        for dim, value in kappas.items():
            kappa[int(dim)] = float(value)
        layer.append_packet(
            center=center,
            omega=torch.zeros(self.dim, dtype=torch.float64, device=self.device),
            kappa_axis=kappa,
            oblique_a=torch.zeros(
                (self.num_oblique, self.dim), dtype=torch.float64, device=self.device
            ),
            kappa_obl=torch.zeros((self.num_oblique,), dtype=torch.float64, device=self.device),
        )

    def _query_bus_lock(self, query: str) -> Tuple[Dict[int, float], Dict[int, float]]:
        """查询总线锁：`center = pulse(q)`、`κ = kappa_query`（3 轴 ±64 ⇒ 异查询 q ≥ 3.0）。"""
        pulse = self.codec.query_pulse(query)
        centers: Dict[int, float] = {}
        kappas: Dict[int, float] = {}
        for axis in torch.nonzero(pulse != 0).reshape(-1).tolist():
            centers[int(axis)] = float(pulse[int(axis)].item())
            kappas[int(axis)] = self.kappa_query
        return centers, kappas

    def _circular_stats(
        self, coords: Sequence[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """环面圆集中度 `R_d` 与圆均值 `bar_z_d`（零频次、零顺序、纯几何）。"""
        zs = torch.stack([c.to(torch.float64).to(self.device) for c in coords], dim=0)
        angles = TWO_PI_OVER_MOD * zs
        c_mean = torch.cos(angles).mean(dim=0)
        s_mean = torch.sin(angles).mean(dim=0)
        radius = torch.sqrt(c_mean * c_mean + s_mean * s_mean)
        mean = torch.atan2(s_mean, c_mean) / TWO_PI_OVER_MOD
        return radius, mean

    def build_candidate_layer(
        self,
        facts: Sequence[Tuple[str, str, str]],
        entity_coords: Dict[str, torch.Tensor],
    ) -> TorusWavepacketLayer:
        """纯圆集中度自动提候选波包（零人工分维、零手工任务波包、零自泄露）。"""
        layer = TorusWavepacketLayer(
            self.dim, num_oblique=self.num_oblique, eta=self.eta, device=str(self.device)
        )
        groups: Dict[Tuple[str, str], List[str]] = {}
        for (entity, query, answer) in facts:
            groups.setdefault((query, answer), []).append(entity)
        for key in sorted(groups.keys()):
            query, answer = key
            members = sorted(set(groups[key]))
            forbidden = set(self.codec.behavior_support(query, answer))
            bus_centers, bus_kappas = self._query_bus_lock(query)
            if len(members) >= 2:
                self._append_shared_candidates(
                    layer, members, entity_coords, forbidden, bus_centers, bus_kappas
                )
            else:
                self._append_individual_candidate(
                    layer, members[0], entity_coords, forbidden, bus_centers, bus_kappas
                )
        return layer

    def _append_shared_candidates(
        self,
        layer: TorusWavepacketLayer,
        members: Sequence[str],
        entity_coords: Dict[str, torch.Tensor],
        forbidden: set,
        bus_centers: Dict[int, float],
        bus_kappas: Dict[int, float],
    ) -> None:
        radius, mean = self._circular_stats([entity_coords[e] for e in members])
        core: List[int] = [
            d
            for d in range(self.codec.intrinsic_dim)
            if d not in forbidden
            and float(radius[d].item()) >= self.core_r_min
            and abs(float(mean[d].item())) >= self.core_abs_min
        ]
        if core:
            centers = {d: float(mean[d].item()) for d in core}
            kappas = {d: self.kappa_intrinsic for d in core}
            centers.update(bus_centers)
            kappas.update(bus_kappas)
            self._append_atom(layer, centers, kappas)
        if len(core) >= 2:
            order = sorted(core, key=lambda d: (-abs(float(mean[d].item())), d))[
                : self.subpair_top
            ]
            for i in range(len(order)):
                for j in range(i + 1, len(order)):
                    d1, d2 = order[i], order[j]
                    centers = {d1: float(mean[d1].item()), d2: float(mean[d2].item())}
                    kappas = {d1: self.kappa_intrinsic, d2: self.kappa_intrinsic}
                    centers.update(bus_centers)
                    kappas.update(bus_kappas)
                    self._append_atom(layer, centers, kappas)

    def _append_individual_candidate(
        self,
        layer: TorusWavepacketLayer,
        entity: str,
        entity_coords: Dict[str, torch.Tensor],
        forbidden: set,
        bus_centers: Dict[int, float],
        bus_kappas: Dict[int, float],
    ) -> None:
        z = entity_coords[entity].to(torch.float64).to(self.device)
        active: List[int] = [
            d
            for d in range(self.codec.intrinsic_dim)
            if d not in forbidden and abs(float(z[d].item())) >= self.active_abs_min
        ]
        centers = {d: float(z[d].item()) for d in active}
        kappas = {d: self.kappa_intrinsic for d in active}
        centers.update(bus_centers)
        kappas.update(bus_kappas)
        self._append_atom(layer, centers, kappas)

    # ------------------------------------------------------------------ M 步
    def compile_unified_field(
        self,
        facts: Sequence[Tuple[str, str, str]],
        entity_coords: Dict[str, torch.Tensor],
    ) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        """M 步：候选波包 → Group-L1 + Post-LASSO 无偏重解 ⇒ **唯一一张**统一世界场。"""
        facts = self.canonicalize_facts(facts)
        u, v = self.observations(facts, entity_coords)
        atoms = self.build_candidate_layer(facts, entity_coords)
        ledger = TwoLevelKnowledgeLedger(
            self.dim,
            num_oblique=self.num_oblique,
            eta=self.eta,
            l1_group=self.l1_group,
            ridge=1e-5,
            device=str(self.device),
        )
        ledger.mount("world", u, v, atoms)
        field, diag = ledger.compile(debiased_refit=True, refit_ridge=self.refit_ridge)
        self.ledger = ledger
        self.field = field
        alive = list(diag.get("alive", []))
        summary: Dict[str, object] = {
            "num_atoms": int(diag.get("num_atoms", 0)),
            "num_constraints": int(diag.get("num_constraints", 0)),
            "num_alive": int(sum(1 for flag in alive if flag)),
            "apoptosed": int(len(alive) - sum(1 for flag in alive if flag)),
            "rel_err": float(diag.get("rel_err", 0.0)),
            "fista_rel_err": float(diag.get("fista_rel_err", diag.get("rel_err", 0.0)) or 0.0),
            "phi_rank": int(diag.get("phi_rank", 0) or 0),
        }
        return field, summary

    # ------------------------------------------------------------------ E 步
    def relax_entities_em_step(
        self,
        facts: Sequence[Tuple[str, str, str]],
        field: TorusWavepacketLayer,
        entity_coords: Dict[str, torch.Tensor],
    ) -> Dict[str, object]:
        """E 步：在**严格冻结**的场上逐实体退火松弛（`sorted` 顺序、互不干扰）。"""
        facts = self.canonicalize_facts(facts)
        new_coords = dict(entity_coords)
        records: List[Dict[str, object]] = []
        energies_before: List[float] = []
        energies_after: List[float] = []
        for entity in self.entities_of(facts):
            rows = [(q, y) for (e, q, y) in facts if e == entity]
            pulses = torch.stack([self.codec.query_pulse(q) for (q, _y) in rows], dim=0)
            targets = torch.stack([self.codec.answer_vector(q, y) for (q, y) in rows], dim=0)
            res = self.relaxer.relax_entity(
                field,
                entity_coords[entity].to(torch.float64),
                pulses,
                targets,
                anneal=True,
                reg_stay=self.reg_stay,
            )
            new_coords[entity] = res["z_int8"].to(torch.int8).to(self.device)
            records.append(
                {
                    "entity": entity,
                    "energy_before": float(res["energy_init"]),
                    "energy_after": float(res["energy_final"]),
                    "displacement_norm": float(res["displacement_norm"]),
                }
            )
            energies_before.append(float(res["energy_init"]))
            energies_after.append(float(res["energy_final"]))
        count = max(1, len(energies_before))
        return {
            "coords": new_coords,
            "entities": records,
            "mean_energy_before": float(sum(energies_before) / count),
            "mean_energy_after": float(sum(energies_after) / count),
        }

    # ------------------------------------------------------------------ 训练
    def fit(
        self, facts: Sequence[Tuple[str, str, str]], rounds: int = 2
    ) -> TorusWavepacketLayer:
        """`Round 0 初始化 → (M, E) × rounds`；每一轮全部指标原样落盘（不藏波动）。"""
        facts = self.canonicalize_facts(facts)
        coords = self.initial_coords(facts)
        field, summary = self.compile_unified_field(facts, coords)
        self.round_log = [
            {"round": 0, "compile": summary, "recovery": self.evaluate(facts, coords, field)}
        ]
        for index in range(1, int(max(0, rounds)) + 1):
            em = self.relax_entities_em_step(facts, field, coords)
            coords = em["coords"]  # type: ignore[assignment]
            field, summary = self.compile_unified_field(facts, coords)
            self.round_log.append(
                {
                    "round": index,
                    "compile": summary,
                    "recovery": self.evaluate(facts, coords, field),
                    "em": {
                        "mean_energy_before": em["mean_energy_before"],
                        "mean_energy_after": em["mean_energy_after"],
                        "entities": em["entities"],
                    },
                }
            )
        self.entity_coords = coords
        return field

    # ------------------------------------------------------------------ 推理
    def predict(
        self,
        entity: str,
        query: str,
        entity_coords: Optional[Dict[str, torch.Tensor]] = None,
        field: Optional[TorusWavepacketLayer] = None,
        candidates: Sequence[str] = (),
    ) -> Dict[str, object]:
        """纯线性叠加推理：`δ = Φ_world(z(e) + pulse(q))`，再 L2 解码。"""
        coords = self.entity_coords if entity_coords is None else entity_coords
        layer = self.field if field is None else field
        if layer is None:
            raise RuntimeError("世界场尚未编译")
        u = torus_add(
            coords[entity].to(torch.int8).to(self.device),
            self.codec.query_pulse_int(query).to(self.device),
        )
        delta = layer.forward(u).reshape(-1)
        return self.codec.decode_answer(delta, query, candidates)

    def evaluate(
        self,
        facts: Sequence[Tuple[str, str, str]],
        entity_coords: Optional[Dict[str, torch.Tensor]] = None,
        field: Optional[TorusWavepacketLayer] = None,
    ) -> Dict[str, object]:
        """逐事实恢复率（解码候选 = 该查询在语料里的全部答案）。"""
        facts = self.canonicalize_facts(facts)
        answers: Dict[str, List[str]] = {}
        for (_e, q, y) in facts:
            answers.setdefault(q, []).append(y)
        records: List[Dict[str, object]] = []
        exact = 0
        for (e, q, y) in facts:
            rec = self.predict(e, q, entity_coords, field, answers[q])
            ok = str(rec["decoded"]) == y
            exact += int(ok)
            records.append(
                {
                    "entity": e,
                    "query": q,
                    "target": y,
                    "decoded": rec["decoded"],
                    "err": float(rec["err"]),
                    "norm": float(rec["norm"]),
                    "ok": bool(ok),
                }
            )
        return {"exact": int(exact), "total": int(len(facts)), "records": records}

    # ------------------------------------------------------------------ 冷启动
    def cold_init(
        self, entity_name: str, low_amp: float = -32.0, offpeak: float = 8.0
    ) -> torch.Tensor:
        """冷启动初值：内禀区全 `low_amp`，再由 `blake2b` 确定性破对称（零随机源）。"""
        raw = torch.full((self.dim,), float(low_amp), dtype=torch.float64, device=self.device)
        raw[self.codec.intrinsic_dim :] = 0.0
        for axis, sign in self.codec.axes(
            f"COLD::{entity_name}", 4, 0, self.codec.intrinsic_dim
        ):
            raw[int(axis)] = float(low_amp) + float(sign) * float(offpeak)
        return wrap_int8(raw)

    def relax_cold_entity(
        self,
        obs_facts: Sequence[Tuple[str, str, str]],
        entity_name: str = "狼",
        anneal: bool = True,
        offpeak: float = 8.0,
    ) -> Dict[str, object]:
        """冻结 `Φ_world` 的零重训冷启动：只松弛新实体坐标，场参数零改动。"""
        field = self.field
        if field is None:
            raise RuntimeError("世界场尚未编译")
        weights_before = field.weights.detach().clone()
        centers_before = field.centers.detach().clone()
        z_init = self.cold_init(entity_name, offpeak=offpeak)
        rows = sorted({(str(q), str(y)) for (_e, q, y) in obs_facts})
        pulses = torch.stack([self.codec.query_pulse(q) for (q, _y) in rows], dim=0)
        targets = torch.stack([self.codec.answer_vector(q, y) for (q, y) in rows], dim=0)
        res = self.relaxer.relax_entity(
            field,
            z_init.to(torch.float64),
            pulses,
            targets,
            anneal=bool(anneal),
            reg_stay=self.reg_stay,
        )
        return {
            "z_init": z_init,
            "z_int8": res["z_int8"].to(torch.int8),
            "energy_init": float(res["energy_init"]),
            "energy_final": float(res["energy_final"]),
            "displacement_norm": float(res["displacement_norm"]),
            "field_unchanged": bool(
                torch.equal(weights_before, field.weights.detach())
                and torch.equal(centers_before, field.centers.detach())
            ),
        }

    def decode_at(
        self,
        z_int8: torch.Tensor,
        query: str,
        candidates: Sequence[str],
        field: Optional[TorusWavepacketLayer] = None,
    ) -> Dict[str, object]:
        """在一颗**裸坐标**（无实体名）上做同一口径的查询解码。"""
        layer = self.field if field is None else field
        if layer is None:
            raise RuntimeError("世界场尚未编译")
        u = torus_add(
            z_int8.to(torch.int8).to(self.device),
            self.codec.query_pulse_int(query).to(self.device),
        )
        delta = layer.forward(u).reshape(-1)
        return self.codec.decode_answer(delta, query, candidates)

    def field_fingerprint(self) -> Dict[str, object]:
        """场快照指纹（权重/中心逐 bit 哈希 + 颗数），供零改动断言。"""
        field = self.field
        if field is None:
            return {"num_packets": 0, "weight_hash": "", "center_hash": ""}
        w = field.weights.detach().to(torch.float64).cpu().numpy().tobytes()
        c = field.centers.detach().to(torch.float64).cpu().numpy().tobytes()
        return {
            "num_packets": int(field.num_packets),
            "weight_hash": hashlib.blake2b(w, digest_size=16).hexdigest(),
            "center_hash": hashlib.blake2b(c, digest_size=16).hexdigest(),
        }


# ---------------------------------------------------------------------------- #
# 4. 版本化知识半格（M1-2）：Git 式模块提交 + 零标签孤岛审计 + 级联孤儿报警
# ---------------------------------------------------------------------------- #
class VersionedKnowledgeGraph:
    r"""
    以 `TwoLevelKnowledgeLedger` 为存储引擎的**版本化知识半格**。

    每个模块（$S_1, S_2, S_{\text{hoax}}, S_{\text{derived}}, S_{\text{debunk}}$）
    都是一次同构的「提交」，天然满足：

    * **幂等**：`canonicalize_unique_samples` 让 100× 复制坍缩成 1 条约束；
    * **交换/结合**：`active_constraints()` 按 `chunk_id` 字典序拼接后统一去重排序；
    * **可无损卸载**：`unmount` 只移除约束，原子由稀疏凸主求解器自动凋亡为 `0.0`。

    孤岛审计**零人工标签**：只用「残差能量 + 跨图几何连通度」两个物理量。
    """

    def __init__(self, manifold: SelfOrganizingWorldManifold) -> None:
        self.manifold = manifold
        self.codec = manifold.codec
        self.dim = manifold.dim
        self.device = manifold.device
        self.ledger = TwoLevelKnowledgeLedger(
            self.dim,
            num_oblique=manifold.num_oblique,
            eta=manifold.eta,
            l1_group=manifold.l1_group,
            ridge=1e-5,
            device=str(self.device),
        )
        self.chunks: Dict[str, Dict[str, object]] = {}
        self.entity_coords: Dict[str, torch.Tensor] = {}
        self.field: Optional[TorusWavepacketLayer] = None
        self.commit_log: List[Dict[str, object]] = []

    # ------------------------------------------------------------------ 提交
    @staticmethod
    def chunk_ids_of(name: str, chunks: Sequence[str]) -> List[str]:
        return [c for c in chunks if c == name or c.startswith(f"{name}::")]

    def commit_module(
        self,
        name: str,
        facts: Sequence[Tuple[str, str, str]],
        entity_coords: Dict[str, torch.Tensor],
        split_entities: bool = False,
    ) -> Dict[str, object]:
        """提交一个模块（可选按实体拆分子提交层）；重复提交天然幂等。"""
        facts = self.manifold.canonicalize_facts(facts)
        self.entity_coords.update(
            {str(e): z.to(torch.int8).to(self.device) for e, z in entity_coords.items()}
        )
        buckets: Dict[str, List[Tuple[str, str, str]]] = {}
        if split_entities:
            for (e, q, y) in facts:
                buckets.setdefault(f"{name}::{e}", []).append((e, q, y))
        else:
            buckets[str(name)] = list(facts)
        committed: List[str] = []
        for chunk_id in sorted(buckets.keys()):
            chunk_facts = sorted(buckets[chunk_id])
            u, v = self.manifold.observations(chunk_facts, entity_coords)
            atoms = self.manifold.build_candidate_layer(chunk_facts, entity_coords)
            self.ledger.mount(chunk_id, u, v, atoms)
            keys = [packet_key(atoms, i) for i in range(int(atoms.num_packets))]
            self.chunks[chunk_id] = {
                "module": str(name),
                "facts": chunk_facts,
                "entities": sorted({str(e) for (e, _q, _y) in chunk_facts}),
                "atom_keys": keys,
            }
            committed.append(chunk_id)
        record = {
            "module": str(name),
            "num_facts": int(len(facts)),
            "chunks": committed,
            "num_atoms": int(sum(len(self.chunks[c]["atom_keys"]) for c in committed)),
        }
        self.commit_log.append(dict(record))
        return record

    def revert_module(self, name: str) -> Dict[str, object]:
        """卸载整个模块（全部子提交层），约束移除，原子留给稀疏凸自动凋亡。"""
        targets = self.chunk_ids_of(str(name), sorted(self.chunks.keys()))
        removed = 0
        for chunk_id in targets:
            if self.ledger.unmount(chunk_id):
                removed += 1
            self.chunks.pop(chunk_id, None)
        record = {"module": str(name), "chunks_removed": int(removed)}
        self.commit_log.append(dict(record))
        return record

    def compile(self) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        field, diag = self.ledger.compile(debiased_refit=True, refit_ridge=1e-12)
        self.field = field
        return field, diag

    def field_without(self, exclude: str) -> Tuple[TorusWavepacketLayer, List[str]]:
        """临时构造「不含 `exclude` 模块」的主世界场（**不破坏原账本**）。"""
        keep = [c for c in sorted(self.chunks.keys()) if c not in self.chunk_ids_of(exclude, sorted(self.chunks.keys()))]
        temp = TwoLevelKnowledgeLedger(
            self.dim,
            num_oblique=self.manifold.num_oblique,
            eta=self.manifold.eta,
            l1_group=self.manifold.l1_group,
            ridge=1e-5,
            device=str(self.device),
        )
        for chunk_id in keep:
            u, v = self.ledger.chunks[chunk_id]
            temp.mount(chunk_id, u, v, self.ledger.chunk_atoms[chunk_id])
        field, _diag = temp.compile(debiased_refit=True, refit_ridge=1e-12)
        return field, keep

    # ------------------------------------------------------------------ 审计
    def _entity_delta(self, field: TorusWavepacketLayer, entity: str, query: str) -> torch.Tensor:
        u = torus_add(
            self.entity_coords[entity].to(torch.int8).to(self.device),
            self.codec.query_pulse_int(query).to(self.device),
        )
        return field.forward(u).reshape(-1)

    def audit_module_coherence(self, name: str) -> Dict[str, object]:
        """
        零人工标签的是非审计：把该模块的每条事实放到**不含它的主世界场**上查询。

        真知识集群：`external_support_ratio` 高、`mean_contradiction_energy` 低；
        假信息孤岛：`island_vacuum_ratio` 或 `mean_contradiction_energy` 极高。
        """
        chunk_ids = self.chunk_ids_of(str(name), sorted(self.chunks.keys()))
        if not chunk_ids:
            return {
                "module": str(name),
                "num_facts": 0,
                "external_support_ratio": 0.0,
                "island_vacuum_ratio": 1.0,
                "mean_contradiction_energy": float("inf"),
                "records": [],
            }
        field, kept = self.field_without(str(name))
        records: List[Dict[str, object]] = []
        support = 0
        vacuum = 0
        contradictions: List[float] = []
        for chunk_id in chunk_ids:
            for (entity, query, answer) in self.chunks[chunk_id]["facts"]:  # type: ignore[union-attr]
                delta = self._entity_delta(field, str(entity), str(query))
                norm = float(delta.norm().item())
                target = self.codec.answer_vector(str(query), str(answer))
                t_norm = float(target.norm().item())
                cosine = (
                    float((delta @ target).item()) / (norm * t_norm) if norm > 1e-9 else 0.0
                )
                if norm <= 1e-6:
                    vacuum += 1
                if norm > 1e-6 and cosine > 0.5:
                    support += 1
                if norm > 1e-6:
                    contradictions.append(float(((delta - target) ** 2).sum().item()))
                records.append(
                    {
                        "entity": str(entity),
                        "query": str(query),
                        "answer": str(answer),
                        "norm": norm,
                        "cosine": cosine,
                        "is_vacuum": bool(norm <= 1e-6),
                    }
                )
        total = max(1, len(records))
        return {
            "module": str(name),
            "num_facts": int(len(records)),
            "num_kept_chunks": int(len(kept)),
            "external_support_ratio": float(support) / float(total),
            "island_vacuum_ratio": float(vacuum) / float(total),
            "mean_contradiction_energy": (
                float(sum(contradictions) / len(contradictions)) if contradictions else 0.0
            ),
            "records": records,
        }

    # ------------------------------------------------------------------ 孤儿
    def probe_premises(
        self,
        premises: Sequence[Tuple[str, str, str]],
        field: Optional[TorusWavepacketLayer] = None,
    ) -> List[Dict[str, object]]:
        """对下游模块依赖的前提坐标做场强扫描（`premise_vacuum` / 残差能量）。"""
        layer = self.field if field is None else field
        if layer is None:
            raise RuntimeError("图尚未编译")
        out: List[Dict[str, object]] = []
        for (entity, query, answer) in premises:
            delta = self._entity_delta(layer, str(entity), str(query))
            norm = float(delta.norm().item())
            target = self.codec.answer_vector(str(query), str(answer))
            out.append(
                {
                    "entity": str(entity),
                    "query": str(query),
                    "norm": norm,
                    "residual_energy": float(((delta - target) ** 2).sum().item()),
                    "is_vacuum": bool(norm <= 1e-6),
                }
            )
        return out

    def detect_orphan_dependents(
        self,
        module_name: str,
        premise_probes: Sequence[Dict[str, object]],
        norms_before: Sequence[float],
        residuals_before: Optional[Sequence[float]] = None,
    ) -> Dict[str, object]:
        """辟谣后：前提坐标跌入严格真空**或残差暴涨** ⇒ 自动触发级联孤儿报警。"""
        after = [float(p["norm"]) for p in premise_probes]
        after_res = [float(p["residual_energy"]) for p in premise_probes]
        before_res = (
            [float(x) for x in residuals_before]
            if residuals_before is not None
            else [0.0 for _ in after]
        )
        vacuum_after = sum(1 for n in after if n <= 1e-6)
        collapsed = [
            idx
            for idx, (before, now) in enumerate(zip(norms_before, after))
            if float(before) > 1.0 and float(now) <= 1e-6
        ]
        blown_up = [
            idx
            for idx in range(len(after_res))
            if after_res[idx] > 100.0 * max(1e-12, before_res[idx])
        ]
        return {
            "module": str(module_name),
            "num_premises": int(len(after)),
            "premise_vacuum_count": int(vacuum_after),
            "mean_premise_norm_before": float(
                sum(float(x) for x in norms_before) / max(1, len(norms_before))
            ),
            "mean_premise_norm_after": float(sum(after) / max(1, len(after))),
            "residual_before": before_res,
            "residual_after": after_res,
            "collapsed_premises": collapsed,
            "residual_blowup_premises": blown_up,
            "orphan_alarm": bool(len(collapsed) > 0 or len(blown_up) > 0),
        }



# ---------------------------------------------------------------------------- #
# 5. 路线 1 通用会话引擎（M1-3）：无过滤 S3 + 零手工 S1 的认知合龙
# ---------------------------------------------------------------------------- #
class Route1SessionEngine:
    r"""
    **零外验过滤**的路线 1 在线会话引擎。

    红线：`"嗯" / "啊" / "{" / "}" / "很"` 与内容词**一律平等**进入 $S_3$，
    绝不出现任何停用词/噪声词白名单或黑名单。

    两拍推理（纯线性叠加，零注意力、零门控、零计数）：

    1. **拍 1（$S_3$ 关联唤醒）**：`z_recalled = S_3(h_0)`，`h_0 = e(token)`；
       `η`-真空截断保证别的 token 的包络在此处**严格 `0.0`**；
    2. **拍 2（$S_1$ 世界推理）**：`δ = S_1(z_recalled + pulse(q))`，再 L2 解码。
    """

    def __init__(
        self,
        manifold: SelfOrganizingWorldManifold,
        dim: Optional[int] = None,
        eta: float = 0.05,
        device: str = "cpu",
        window: int = 2,
        code_kappa: float = 4.0,
    ) -> None:
        self.manifold = manifold
        self.codec = manifold.codec
        self.dim = int(dim if dim is not None else manifold.dim)
        self.eta = float(eta)
        self.device = torch.device(device)
        self.window = int(max(1, window))
        self.code_kappa = float(code_kappa)
        self.s1: Optional[TorusWavepacketLayer] = manifold.field
        self.concept_coords: Dict[str, torch.Tensor] = {
            str(k): v.to(torch.int8).to(self.device)
            for k, v in manifold.entity_coords.items()
        }
        self.writer = SessionWavepacketWriter(
            dim=self.dim,
            num_oblique=0,
            eta=self.eta,
            inherit_kappa=False,
            device=str(self.device),
        )
        self.stored_tokens: List[str] = []
        self.write_log: List[Dict[str, object]] = []

    # ------------------------------------------------------------------ 写入
    def _payload_for(self, index: int, tokens: Sequence[str]) -> torch.Tensor:
        """单条任务无关的局部共现落点：本 token 若是概念则绑自身概念态，否则看窗口内邻接。"""
        token = str(tokens[index])
        if token in self.concept_coords:
            return self.concept_coords[token].to(torch.float64)
        for offset in range(1, self.window + 1):
            nxt = index + offset
            if nxt < len(tokens) and str(tokens[nxt]) in self.concept_coords:
                return self.concept_coords[str(tokens[nxt])].to(torch.float64)
        return self.codec.token_code(token).to(torch.float64)

    def ingest_stream(self, tokens: Sequence[str]) -> Dict[str, object]:
        """把整条原始流**无过滤**压入 $S_3$（含全部噪声词与结构壳）。"""
        self.writer.reset()
        self.stored_tokens = []
        self.write_log = []
        for index, token in enumerate(tokens):
            token = str(token)
            support = self.codec.token_support(token)
            kappa = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
            for dim in support:
                kappa[int(dim)] = self.code_kappa
            payload = self._payload_for(index, tokens)
            record = self.writer.commit_flag_pulse(
                center=self.codec.token_code(token).to(torch.float64),
                kappa_axis=kappa,
                payload=payload,
                code_dims=support,
                code_kappa=self.code_kappa,
            )
            self.stored_tokens.append(token)
            self.write_log.append(
                {
                    "token": token,
                    "payload_norm": float(payload.norm().item()),
                    "payload_is_concept": token in self.concept_coords,
                    "written": bool(record.get("written")),
                    "mode": record.get("mode", record.get("reason", "")),
                }
            )
        return {
            "stored_tokens": list(self.stored_tokens),
            "num_s3_packets": int(self.writer.ctx_layer.num_packets),
            "write_log": list(self.write_log),
        }

    # ------------------------------------------------------------------ 推理
    def query_entity(
        self,
        token: str,
        query_name: str,
        candidates: Sequence[str] = (),
        use_s3: bool = True,
    ) -> Dict[str, object]:
        """两拍线性叠加：$S_3$ 唤醒 → $S_1$ 世界推理 → L2 解码。"""
        if self.s1 is None:
            raise RuntimeError("底座 S1 尚未编译")
        h0 = self.codec.token_code(str(token)).to(torch.int8).to(self.device)
        recalled_norm = 0.0
        if bool(use_s3) and int(self.writer.ctx_layer.num_packets) > 0:
            recalled = self.writer.ctx_layer.forward(h0).reshape(-1)
            recalled_norm = float(recalled.norm().item())
            z_state = wrap_int8(recalled)
        else:
            z_state = h0
        h_q = torus_add(
            z_state.to(torch.int8), self.codec.query_pulse_int(query_name).to(self.device)
        )
        delta = self.s1.forward(h_q).reshape(-1)
        out = dict(self.codec.decode_answer(delta, query_name, candidates))
        out["s3_recall_norm"] = recalled_norm
        out["state_norm"] = float(z_state.to(torch.float64).norm().item())
        return out

    # ------------------------------------------------------------------ 覆写
    def overwrite_entity(
        self, entity_tok: str, new_state_tok: str, candidates: Sequence[str] = ()
    ) -> Dict[str, object]:
        """单槽选择性覆写：`erase(键维) + commit(同一键几何, 新载荷)`，另一槽逐 bit 不动。"""
        support = self.codec.token_support(str(entity_tok))
        code = self.codec.token_code(str(entity_tok)).to(torch.float64)
        levels = [float(code[int(dim)].item()) for dim in support]
        removed = self.writer.erase_by_key(support, levels)
        kappa = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        for dim in support:
            kappa[int(dim)] = self.code_kappa
        if str(new_state_tok) not in self.concept_coords:
            raise KeyError(f"{new_state_tok} 不在 S1 概念集中")
        payload = self.concept_coords[str(new_state_tok)].to(torch.float64)
        record = self.writer.commit_flag_pulse(
            center=code,
            kappa_axis=kappa,
            payload=payload,
            code_dims=support,
            code_kappa=self.code_kappa,
        )
        return {
            "entity": str(entity_tok),
            "new_state": str(new_state_tok),
            "removed": int(removed),
            "num_s3_packets": int(self.writer.ctx_layer.num_packets),
            "record": record,
        }

    def reset_session(self) -> Dict[str, object]:
        """清空 $S_3$（S1 零污染口径的复位）。"""
        self.writer.reset()
        self.stored_tokens = []
        self.write_log = []
        return {"num_s3_packets": 0}

    # ------------------------------------------------------------------ 快照
    def s3_snapshot(self) -> List[Dict[str, object]]:
        """$S_3$ 逐包几何/载荷快照（供逐 bit 未改动断言）。"""
        layer = self.writer.ctx_layer
        out: List[Dict[str, object]] = []
        for idx in range(int(layer.num_packets)):
            out.append(
                {
                    "center": [float(x) for x in layer.centers[idx].tolist()],
                    "payload": [float(x) for x in layer.weights[idx].tolist()],
                    "kappa": [float(x) for x in layer.kappa_axis[idx].tolist()],
                }
            )
        return out







        out: List[Tuple[int, int]] = []
        for slot in range(int(count)):
            at = (2 * slot) % 14
            raw = int.from_bytes(digest[at : at + 2], "big")
            axis = int(low) + raw % span
            while axis in used:
                axis = int(low) + (axis - int(low) + 1) % span
            used.append(axis)
            sign = 1 if ((digest[8 + (slot % 8)] >> (slot % 8)) & 1) else -1
            out.append((int(axis), int(sign)))
        return out
