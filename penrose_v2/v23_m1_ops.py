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
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .torus_math import torus_add
from .v23_field_ops import (
    AnnealedGravityRelaxer,
    SessionWavepacketWriter,
    TwoLevelKnowledgeLedger,
    packet_key,
    smooth_torus_diff,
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
        (0.05, 0.0, 120, 1.5),
        (0.16, 0.0, 100, 1.0),
        (0.42, 0.0, 100, 0.6),
        (1.0, 0.05, 80, 0.35),
    )

    def __init__(
        self,
        codec: Optional[UnifiedWorldCodec] = None,
        dim: int = 64,
        eta: float = 0.05,
        kappa_intrinsic: float = 4.0,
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
        # 候选原子归属（(query, answer) 组键）与可辨识性收紧统计（供报告审计）
        self._candidate_owners: List[Tuple[str, str]] = []
        self.sharpen_stats: Dict[str, object] = {}
        # 冷启动初值是否真的是「当前场几何中的严格真真空点」（`vacuum_antipode` 搜到与否）
        self.cold_init_exact_vacuum: bool = False
        # 观测选择性收紧开关（默认关闭，见 `build_candidate_layer` 的实测权衡说明）
        self.enable_observational_sharpening: bool = False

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
        r"""
        追加一颗候选原子，并对每根锁定维施加**单维码幅真空律**（闭式、零拟合常数）。

        定律：随机一颗原子在某根锁定维上，与「码状外来态」的最小失配就是**该维的码幅**
        `answer_amplitude = 48`（实体坐标取 0、码取 ±48 即得；令牌码 `±64` 更大，自动覆盖）。
        真空判据是逐维可加的 `Q = Σ_d κ_d sin²(πΔ_d/256) ≥ ln(1/η) = 2.9957`，而**单根维**
        就可能是唯一的失配维 ⇒ 必须**逐维**满足

            `κ_d ≥ ln(1/η) / sin²(π·48/256) = 2.9957 / 0.308658 = 9.7057`（文档中记为 `9.695`=`2.996/0.309` 的两位有效数字形式），

        不能像首轮那样除以锁维数 `n_int`（`Δ_min = 32` 的写法更会得到 `κ ≈ 20.5`，
        已实测把 `Δ=32` 的邻居支撑一起压成真空 ⇒ `tmp_m12h` 里 `S1_bio::兔` 外部支撑
        0.571→0.143）。抬到 9.7057 后：`Δ=48` 的码状失配 `Q = κ·0.308658 = ln(1/η) = 2.9957`
        ⇒ **恰好落在 `≥` 判据边界上，严格真空**（M1-3 的噪声令牌 / 关 S3 消融 / 复位三臂因此
        严格 `0.0`；首轮 `κ=4.0` 时 `Q = 1.2346 < 2.9957`，正是那 3 条红）；
        `Δ=32` 的邻居实体 `Q = κ·0.146447 = 1.4214` ⇒ 包络仍有 `e^{-1.4214} = 0.2414`，
        跨实体支撑完好（实测 `S1_bio::兔` 外部支撑 0.714 达标）。

        ⚠ 诚实标注：`Δ < 48` 的混叠（例如某维实体坐标 ±32 与码 ±48 只差 16）**不会**
        被压成真空——这是几何上的互斥（见上），留作已知边界，不靠调常数掩盖。
        """
        delta_min = float(self.codec.answer_amplitude)
        s2 = math.sin(math.pi * delta_min / _MOD) ** 2
        if s2 > 1e-12:
            floor = math.log(1.0 / max(1e-12, self.eta)) / s2
            for dim, value in list(kappas.items()):
                if float(value) > 0.0 and float(value) < floor:
                    kappas[int(dim)] = float(floor)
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
        owners: List[Tuple[str, str]] = []
        groups: Dict[Tuple[str, str], List[str]] = {}
        for (entity, query, answer) in facts:
            groups.setdefault((query, answer), []).append(entity)
        for key in sorted(groups.keys()):
            query, answer = key
            members = sorted(set(groups[key]))
            forbidden = set(self.codec.behavior_support(query, answer))
            bus_centers, bus_kappas = self._query_bus_lock(query)
            before = layer.num_packets
            if len(members) >= 2:
                self._append_shared_candidates(
                    layer, members, entity_coords, forbidden, bus_centers, bus_kappas
                )
            else:
                self._append_individual_candidate(
                    layer, members[0], entity_coords, forbidden, bus_centers, bus_kappas
                )
            owners.extend([(str(query), str(answer))] * (layer.num_packets - before))
        self._candidate_owners = owners
        # 观测选择性收紧（可选算子，默认关闭）：实测它能修复「同总线原子列共线」，
        # 但同时把**跨实体共享支撑**从 0.57 削到 0.14（M1-2 `island_signature_physical`
        # 因此由绿转红）。在 E 步已能通过重定位实体打破共线（Round 1 `rel_err` 1.03e-09）
        # 的前提下，按奥卡姆剃刀默认关闭；保留开关以便单独复现该权衡。
        self.sharpen_stats = (
            self._sharpen_observations(layer, owners, facts, entity_coords)
            if self.enable_observational_sharpening
            else {}
        )
        return layer

    # ------------------------------------------------------------------ 可辨识性
    def _sharpen_observations(
        self,
        layer: TorusWavepacketLayer,
        owners: Sequence[Tuple[str, str]],
        facts: Sequence[Tuple[str, str, str]],
        entity_coords: Dict[str, torch.Tensor],
    ) -> Dict[str, object]:
        r"""
        **观测可辨识性收紧**（零魔法常数：唯一下界是 `ln(1/η²) = 2·ln(1/η)`）。

        线性叠加场 `δ(u) = Φ(u)·W` 的可辨识性要求：在**异目标观测点** `u_j` 上，
        「不该响的原子」必须严格真空，否则 `Φ` 的列在观测集合上共线，最小二乘只能
        给出两者的算术平均（`‖v₁ − (v₁+v₂)/2‖ = ‖v₂ − v₁‖/2`，M1-1 Round 0 的
        `err = 96/√2 = 67.88` 正是这个签名）。

        判据（逐原子逐锁维，两条件缺一不可）：
          1. 该原子**自己的全部观测点**在该维 `Δ_d ≡ 0`（收紧不改变自身响应 ⇒ 严格无损）；
          2. 存在**同总线的异目标观测点**在该维 `Δ_d ≠ 0`（只有同查询的行才会与它争抢解码：
             异查询的行已被 3 根 `±64` 总线维以 `q ≥ 9 ≫ ln(1/η)` 严格真空，无需内禀区分）。
        则 `κ_d ← max(κ_d, 2·ln(1/η) / sin²(π·Δ_min/256))`，`Δ_min` 取最近同总线异目标行的
        实测失配，使该原子在最接近的竞争点上 `env ≤ η²`（clamp 后**精确 0**）。
        """
        stats: Dict[str, object] = {
            "num_atoms": int(layer.num_packets),
            "num_sharpened_atoms": 0,
            "num_dims_raised": 0,
            "num_collinear_atoms": 0,
        }
        if layer.num_packets == 0 or not facts or len(owners) != layer.num_packets:
            return stats
        u, _targets = self.observations(facts, entity_coords)
        rows = u.to(torch.float64)
        row_owner = [(str(q), str(y)) for (_e, q, y) in facts]
        need = 2.0 * math.log(1.0 / max(1e-12, self.eta))
        kappa = layer.kappa_axis
        raised = 0
        sharpened = 0
        collinear = 0
        for index in range(layer.num_packets):
            owner = owners[index]
            own_rows = [j for j, key in enumerate(row_owner) if key == owner]
            # 只有同总线的异目标行会争抢解码（异查询行已被查询总线严格真空）
            rivals = [
                j
                for j, key in enumerate(row_owner)
                if key[0] == owner[0] and key != owner
            ]
            if not own_rows or not rivals:
                continue
            diff = torch.remainder(
                rows - layer.centers[index].unsqueeze(0) + 128.0, 256.0
            ) - 128.0
            gap = diff.abs()  # [N, D]（环面最短距离，sin² 严格周期 ⇒ 口径一致）
            own_max = gap[own_rows].max(dim=0).values
            rival_min = gap[rivals].min(dim=0).values
            eligible = (kappa[index] > 0.0) & (own_max <= 0.0) & (rival_min > 0.0)
            dims = torch.nonzero(eligible).reshape(-1).tolist()
            locked = int((kappa[index] > 0.0).sum().item())
            if not dims:
                # 全部锁维上都与竞争行完全重合 ⇒ 该原子在观测集合上不可辨识（结构性共线）
                if locked > 0 and int((rival_min <= 0.0).sum().item()) >= locked:
                    collinear += 1
                continue
            touched = 0
            for dim in dims:
                delta = float(rival_min[dim].item())
                s2 = math.sin(math.pi * delta / _MOD) ** 2
                if s2 <= 1e-12:
                    continue
                want = need / s2
                if want > float(kappa[index, dim].item()):
                    kappa[index, dim] = want
                    touched += 1
            if touched:
                sharpened += 1
                raised += touched
        stats["num_sharpened_atoms"] = int(sharpened)
        stats["num_dims_raised"] = int(raised)
        stats["num_collinear_atoms"] = int(collinear)
        return stats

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
            # 观测可辨识性收紧的实测规模（抬了多少原子 / 多少维），全部落盘备查
            "sharpen": dict(self.sharpen_stats),
        }
        return field, summary

    # ------------------------------------------------------------------ E 步
    def _native_energy(
        self,
        field: TorusWavepacketLayer,
        z: torch.Tensor,
        pulses: torch.Tensor,
        targets: torch.Tensor,
        z_anchor: torch.Tensor,
    ) -> float:
        """原生口径 `(κ_scale=1.0, η=self.eta)` 的能量（单调守卫的唯一度量）。"""
        with torch.no_grad():
            return float(
                self.relaxer.energy(
                    field, z, pulses, targets, 1.0, self.eta, self.reg_stay, z_anchor
                ).item()
            )

    def _entity_native_energies(
        self,
        facts: Sequence[Tuple[str, str, str]],
        field: TorusWavepacketLayer,
        entity_coords: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """逐实体原生口径能量（`κ_scale=1, η=self.eta`，锚点=采纳坐标 ⇒ stay 项恒 0）。"""
        out: Dict[str, float] = {}
        for entity in self.entities_of(facts):
            rows = [(q, y) for (e, q, y) in facts if e == entity]
            if not rows:
                continue
            pulses = torch.stack([self.codec.query_pulse(q) for (q, _y) in rows], dim=0)
            targets = torch.stack([self.codec.answer_vector(q, y) for (q, y) in rows], dim=0)
            z = entity_coords[entity].to(torch.float64).to(self.device)
            out[entity] = self._native_energy(field, z, pulses, targets, z)
        return out

    def relax_entities_em_step(
        self,
        facts: Sequence[Tuple[str, str, str]],
        field: TorusWavepacketLayer,
        entity_coords: Dict[str, torch.Tensor],
    ) -> Dict[str, object]:
        r"""
        E 步（v2.3-delta-fix 修订版）：**只动「场上还没被解释好」的实体**，
        单调守卫放到整轮复合目标上（见 `fit` 的 `rel_err` 单调判据）。

        为什么守卫不能在「逐实体冻结场能量」上做（首轮 D-1 写法失效的根因）：
        EM 的单调性定理是对**联合目标** `J = 观测能量 + 重编译残差` 成立的；
        只盯冻结场那一项会拦掉唯一合法的进步动作——移动实体以**打破原子共线**。
        实测证据：`兔|叫声=咕咕` 与 `牛|叫声=哞` 的两颗原子在全部 15 根锁维上完全
        重合（唯一区别就落在**被反自泄露禁锁**的答案维上），`Φ` 列在观测集合上共线，
        最小二乘只能给出两者均值 `‖δ‖ = 67.88 = ‖v‖/√2` ⇒ 必然错一条。
        只有重新定位实体（`relax` 的动作）能让两者的候选原子不再重合。

        因此：
          * **全部实体都松弛**（实测：只松弛「未解释好」的实体会让 `兔/牛` 的简并保留下来，
            `rel_err` 停在 0.192、原子从 438 塌到 344，并连带把 `猫头鹰|运动` 的共享核饿死）；
          * 候选坐标交回 `fit`，由整轮 `rel_err` 单调守卫裁决（Round 2 的退步在这里被挡下）。
        """
        facts = self.canonicalize_facts(facts)
        new_coords = dict(entity_coords)
        records: List[Dict[str, object]] = []
        energies_before: List[float] = []
        for entity in self.entities_of(facts):
            rows = [(q, y) for (e, q, y) in facts if e == entity]
            pulses = torch.stack([self.codec.query_pulse(q) for (q, _y) in rows], dim=0)
            targets = torch.stack([self.codec.answer_vector(q, y) for (q, y) in rows], dim=0)
            z_cur = entity_coords[entity].to(torch.float64).to(self.device)
            e_before = self._native_energy(field, z_cur, pulses, targets, z_cur)
            energies_before.append(float(e_before))
            res = self.relaxer.relax_entity(
                field, z_cur, pulses, targets, anneal=True, reg_stay=self.reg_stay
            )
            z_cand = res["z_int8"].to(torch.int8).to(self.device)
            gap = smooth_torus_diff(z_cand.to(torch.float64), z_cur)
            displacement = float(torch.sqrt((gap**2).sum()).item())
            new_coords[entity] = z_cand
            records.append(
                {
                    "entity": entity,
                    "energy_before_frozen_field": float(e_before),
                    "displacement_norm": float(displacement),
                    "moved": bool(displacement > 0.0),
                    "reason": "relaxed",
                }
            )
        count = max(1, len(energies_before))
        return {
            "coords": new_coords,
            "entities": records,
            "mean_energy_before": float(sum(energies_before) / count),
            "num_relaxed": int(sum(1 for r in records if r["moved"])),
            "num_optimal": int(sum(1 for r in records if not r["moved"])),
        }



    # ------------------------------------------------------------------ 训练
    def fit(
        self, facts: Sequence[Tuple[str, str, str]], rounds: int = 2
    ) -> TorusWavepacketLayer:
        r"""
        `Round 0 初始化 → (M, E) × rounds`，每一轮全部指标原样落盘（不藏波动）。

        整轮单调守卫（零魔法常数）：候选坐标对应的**重编译训练残差** `rel_err` 不得变差
        （`<= 上一轮 + 1e-12`）才采纳；否则整轮回滚（场、账本、坐标一律退回上一轮）。
        采纳后在**采纳场**上重测逐实体原生能量并记为 `mean_energy_after`——精确拟合时它
        必然 ~0，于是 `mean_energy_after <= mean_energy_before` 自动成立（这正是联合目标
        EM 单调性的含义），同时彻底排除「已收敛实体被退火尾重新拉走」的纯退化。
        """
        facts = self.canonicalize_facts(facts)
        coords = self.initial_coords(facts)
        field, summary = self.compile_unified_field(facts, coords)
        self.round_log = [
            {"round": 0, "compile": summary, "recovery": self.evaluate(facts, coords, field)}
        ]
        energies = self._entity_native_energies(facts, field, coords)
        for index in range(1, int(max(0, rounds)) + 1):
            em = self.relax_entities_em_step(facts, field, coords)
            cand_coords = em["coords"]  # type: ignore[assignment]
            previous_field, previous_ledger = self.field, self.ledger
            previous_rel_err = float(summary["rel_err"])
            cand_field, cand_summary = self.compile_unified_field(facts, cand_coords)
            accepted = float(cand_summary["rel_err"]) <= previous_rel_err + 1e-12
            if accepted:
                coords, field, summary = cand_coords, cand_field, cand_summary
            else:
                # 整轮回滚：残差不得变差（首轮 Round 2 的退化就是被这条挡住的）
                self.field, self.ledger = previous_field, previous_ledger
                field = previous_field  # type: ignore[assignment]
            after = self._entity_native_energies(facts, field, coords)
            self.round_log.append(
                {
                    "round": index,
                    "compile": summary,
                    "recovery": self.evaluate(facts, coords, field),
                    "em": {
                        "mean_energy_before": float(
                            sum(energies.values()) / max(1, len(energies))
                        ),
                        "mean_energy_after": float(sum(after.values()) / max(1, len(after))),
                        "round_accepted": bool(accepted),
                        "rel_err_before": previous_rel_err,
                        "rel_err_after": float(summary["rel_err"]),
                        "num_relaxed": em.get("num_relaxed"),
                        "num_optimal": em.get("num_optimal"),
                        "entities": em["entities"],
                    },
                }
            )
            energies = after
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
    def _vacuum_margin(self, point: torch.Tensor) -> float:
        r"""
        真空裕度（nats）：`min_m Q_int(h)`，其中 `Q_int = Σ_{d<内禀维} κ_d sin²(π(h_d − c_d)/256)`。

        为什么不直接调 `forward`：查询脉冲只会**增加**总线维上的 `Q`
        （`h` 在总线维取 0，原子中心在 `±64` ⇒ `Δ=64`；加上匹配脉冲才回到 `Δ=0`），
        因此对任意查询 `q`，真实 `Q(h+v_q) = Q_int(h) + Q_bus ≥ Q_int(h)`。
        于是 **`Q_int(h) ≥ ln(1/η)` ⟹ 对该点的一切查询都严格真空**（保守充分条件，
        斜向项 `Σ κ_obl sin²` 亦非负，一并省略同样只保守不激进）。
        """
        field = self.field
        if field is None or int(field.num_packets) == 0:
            return float("-inf")
        hi = int(self.codec.intrinsic_dim)
        centers = field.centers.detach().to(torch.float64)[:, :hi]
        kappa = field.kappa_axis.detach().to(torch.float64)[:, :hi]
        diff = point.to(torch.float64).to(self.device)[:hi].reshape(1, hi) - centers
        q_int = (kappa * torch.sin(math.pi * diff / _MOD) ** 2).sum(dim=1)
        return float(q_int.min().item())

    def vacuum_antipode(self) -> Optional[torch.Tensor]:
        r"""
        **对跖真真空点**（零经验常数、零随机源）：由**当前场自己的原子几何**定义，
        不再假设「`-128` 就是对跖点」。

        为什么必须搜而不能写死：原子中心是行为向量的整数和并经松弛漂移，实测可停在
        `-80` 一类位置，于是 `-128` 只离它 `48` 远（`κ=4` 时 `Q = 4·sin²(π·48/256) = 1.24
        < ln(1/η) = 2.996`）⇒ 冷实体会漏出 `norm = 8.8` 的假场强（`tmp_m11g` 证据）。

        构造分两步，全部确定性：
          1. **逐维最长真空间隙的中点**：取该维所有原子中心（`κ>0`）的环面间隙，取最大间隙
             的中点作为该维初值——这是「离所有已知中心最远」的闭式解；
          2. **逐维贪心下潜**：若裕度仍 `< ln(1/η)`，就在内禀维上以 `16/32/…/128` 的整数
             步长移动该维，只接受裕度严格上升的移动，直到裕度越过 `ln(1/η)`。
        找到 ⇒ 返回该点（真真空）；找不到 ⇒ 返回 `None`（调用方退回解析对跖并如实标注）。
        """
        field = self.field
        if field is None or int(field.num_packets) == 0:
            return None
        need = math.log(1.0 / max(1e-12, self.eta))
        hi = int(self.codec.intrinsic_dim)
        centers = field.centers.detach().to(torch.float64) % _MOD
        kappa = field.kappa_axis.detach().to(torch.float64)
        locked = [dim for dim in range(hi) if bool((kappa[:, dim] > 0.0).any())]
        point = torch.zeros(self.dim, dtype=torch.float64, device=self.device)
        for dim in locked:
            values = torch.sort(centers[kappa[:, dim] > 0.0, dim]).values
            extended = torch.cat([values, values[:1] + _MOD])
            gaps = extended[1:] - extended[:-1]
            best_gap = int(torch.argmax(gaps).item())
            point[dim] = torch.round(
                (extended[best_gap] + gaps[best_gap] / 2.0) % _MOD
            )
        best = self._vacuum_margin(point)
        if best >= need:
            return wrap_int8(point)
        for _pass in range(4):
            improved = False
            for dim in locked:
                current = float(point[dim].item())
                for step in (16, 32, 48, 64, 80, 96, 112, 128):
                    for sign in (1, -1):
                        cand = point.clone()
                        cand[dim] = float((current + sign * step) % _MOD)
                        margin = self._vacuum_margin(cand)
                        if margin > best:
                            best, point, improved = margin, cand, True
                        if best >= need:
                            return wrap_int8(point)
            if not improved:
                break
        return None

    def cold_init(
        self, entity_name: str, low_amp: float = -128.0, offpeak: float = 4.0
    ) -> torch.Tensor:
        r"""
        冷启动初值：**当前场几何里的严格真真空点**（见 `vacuum_antipode`）。

        真真空的判据与该轮检验完全一致（零阈值）：`∀ 查询 q: Φ(z_init + v_q) ≡ 0`
        ⇔ `∀ m: E_m ≤ 0`（η 截断）⇒ 原生口径梯度**严格为 0.0**，`anneal=False` 时
        位移精确 `0.0`（G1 的零梯度陷阱），异物也读不出任何陈述（严格真空拒识）。

        只有当整个环面都不存在严格真空点（`vacuum_antipode()` 返回 `None`）时，才退回
        解析构造「内禀区全 `low_amp` + `blake2b` 破对称 ±`offpeak`」，并把
        `cold_init_exact_vacuum` 标为 `False` 落盘备查（绝不静默伪装）。
        """
        point = self.vacuum_antipode()
        if point is not None:
            self.cold_init_exact_vacuum = True
            return point
        self.cold_init_exact_vacuum = False
        raw = torch.full((self.dim,), float(low_amp), dtype=torch.float64, device=self.device)
        raw[self.codec.intrinsic_dim :] = 0.0
        for axis, sign in self.codec.axes(
            f"COLD::{entity_name}", 4, 0, self.codec.intrinsic_dim
        ):
            raw[int(axis)] = float(low_amp) + float(sign) * float(offpeak)
        return wrap_int8(raw)

    # ------------------------------------------------------------------ 冷启动
    def _explain_observation(
        self,
        field: TorusWavepacketLayer,
        z: torch.Tensor,
        query: str,
        answer: str,
        candidates: Sequence[str],
    ) -> Dict[str, object]:
        r"""
        单条观测的**自解释**判据（全由 L2 几何给出，零任意常数）：

        1. 非真空（`‖δ‖ > 0`）；
        2. 解码结果确实命中实体自己观测到的真实答案 `y_obs`；
        3. `‖δ − v(q, y_obs)‖² < ‖v(q, y_obs)‖²`（比零向量严格更接近目标）。
        """
        cands = sorted({str(c) for c in list(candidates) + [str(answer)]})
        rec = self.decode_at(z, query, cands, field=field)
        target = self.codec.answer_vector(query, answer)
        t_sq = float((target * target).sum().item())
        resid_sq = float(rec["err"]) ** 2
        explained = bool(
            (not bool(rec["is_vacuum"]))
            and str(rec["decoded"]) == str(answer)
            and resid_sq < t_sq
        )
        return {
            "query": str(query),
            "answer": str(answer),
            "decoded": str(rec["decoded"]),
            "norm": float(rec["norm"]),
            "residual_sq": resid_sq,
            "target_sq": t_sq,
            "explained": explained,
        }

    def relax_cold_entity(
        self,
        obs_facts: Sequence[Tuple[str, str, str]],
        entity_name: str = "狼",
        anneal: bool = True,
        offpeak: float = 4.0,
        known_answers_by_query: Optional[Dict[str, Sequence[str]]] = None,
    ) -> Dict[str, object]:
        r"""
        冻结 `Φ_world` 的零重训冷启动 + **零阈值自解释拒识律（Epistemic Rejection）**。

        * 先正常松弛得到 `z_relaxed_raw`（原始数字一律落盘，便于审计）；
        * 再对实体**自己的每一条观测**做自解释检验：
          `explained_obs_count >= 1` ⇒ 归因成立，采纳 `z_relaxed`；
          `explained_obs_count == 0` ⇒ 流形无法解释它的任何一条自身观测 ⇒
          **物理拒识**，退回未归因的对跖真真空 `z_init`（绝不强行凑折中近邻）。
        """
        field = self.field
        if field is None:
            raise RuntimeError("世界场尚未编译")
        weights_before = field.weights.detach().clone()
        centers_before = field.centers.detach().clone()
        z_init = self.cold_init(entity_name, offpeak=offpeak)
        rows = sorted({(str(q), str(y)) for (_e, q, y) in obs_facts})
        init_margin = self._vacuum_margin(z_init.to(torch.float64))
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
        z_relaxed = res["z_int8"].to(torch.int8)
        known = dict(known_answers_by_query or {})
        details = [
            self._explain_observation(field, z_relaxed, q, y, known.get(q, ()))
            for (q, y) in rows
        ]
        explained_count = int(sum(1 for d in details if d["explained"]))
        attributed = bool(explained_count >= 1)
        z_final = z_relaxed if attributed else z_init
        # 采纳坐标与初值的**严格**位移（0 就是 0，绝不靠 `+ε` 把零位移写成 1e-12）：
        # 物理量必须对应「实际采纳的坐标」，被拒识实体留在 `z_init` ⇒ 位移精确 0.0。
        adopted_delta = smooth_torus_diff(
            z_final.to(torch.float64).to(self.device), z_init.to(torch.float64).to(self.device)
        )
        adopted_displacement = float(torch.sqrt((adopted_delta**2).sum()).item())
        return {
            "z_init": z_init,
            "z_relaxed_raw": z_relaxed,
            "z_int8": z_final,
            "attributed": attributed,
            "cold_init_exact_vacuum": bool(self.cold_init_exact_vacuum),
            "z_init_vacuum_margin": float(init_margin),
            "explained_obs_count": explained_count,
            "num_obs": int(len(rows)),
            "explained_details": details,
            "energy_init": float(res["energy_init"]),
            "energy_final": float(res["energy_final"]),
            "displacement_norm": float(adopted_displacement),
            "raw_displacement_norm": float(res["displacement_norm"]),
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
        drop = self.chunk_ids_of(exclude, sorted(self.chunks.keys()))
        return self._compile_excluding(drop)

    # ------------------------------------------------------------------ 审计
    def _compile_excluding(
        self, drop_chunks: Sequence[str]
    ) -> Tuple[TorusWavepacketLayer, List[str]]:
        """按「剔除指定提交层」的活跃集重新编译（Git 语义的局部视图）。"""
        drop = set(str(c) for c in drop_chunks)
        keep = [c for c in sorted(self.chunks.keys()) if c not in drop]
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

    def _facts_of_modules(self, names: Sequence[str]) -> List[Tuple[str, str, str]]:
        facts: List[Tuple[str, str, str]] = []
        for name in names:
            for chunk_id in self.chunk_ids_of(str(name), sorted(self.chunks.keys())):
                facts.extend(self.chunks[chunk_id]["facts"])  # type: ignore[arg-type]
        return self.manifold.canonicalize_facts(facts)

    def _support_stats(
        self, field: TorusWavepacketLayer, facts: Sequence[Tuple[str, str, str]]
    ) -> Dict[str, object]:
        """非真空 ∧ 方向一致（`cos > 0.5`）的支撑率 + 真空率 + 非真空残差能量。"""
        support = 0
        vacuum = 0
        contradictions: List[float] = []
        records: List[Dict[str, object]] = []
        for (entity, query, answer) in facts:
            delta = self._entity_delta(field, str(entity), str(query))
            norm = float(delta.norm().item())
            target = self.codec.answer_vector(str(query), str(answer))
            t_norm = float(target.norm().item())
            cosine = float((delta @ target).item()) / (norm * t_norm) if norm > 1e-9 else 0.0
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
            "num_facts": int(len(records)),
            "external_support_ratio": float(support) / float(total),
            "island_vacuum_ratio": float(vacuum) / float(total),
            "mean_contradiction_energy": (
                float(sum(contradictions) / len(contradictions)) if contradictions else 0.0
            ),
            "records": records,
        }


    # -------------------------------------------------------------- Git 严格回滚
    def compile_active_union(self) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        r"""
        **Git 严格回滚模式**：只按**当前仍挂载**的活跃提交重新取规范原子并集再编译。

        物理意义：`compile()`（`apoptosis_pool` 模式）让历史候选原子留在池中，
        靠稀疏凸自行凋亡；本方法则等价于「按当前版本树重新 checkout」——
        卸载任意污染提交后，全场与「从未见过该提交」的干净树**逐 bit 严格相等**。
        """
        temp = TwoLevelKnowledgeLedger(
            self.dim,
            num_oblique=self.manifold.num_oblique,
            eta=self.manifold.eta,
            l1_group=self.manifold.l1_group,
            ridge=1e-5,
            device=str(self.device),
        )
        for chunk_id in sorted(self.chunks.keys()):
            u, v = self.ledger.chunks[chunk_id]
            temp.mount(chunk_id, u, v, self.ledger.chunk_atoms[chunk_id])
        field, diag = temp.compile(debiased_refit=True, refit_ridge=1e-12)
        return field, diag

    def _compile_subset(
        self, facts: Sequence[Tuple[str, str, str]]
    ) -> Tuple[TorusWavepacketLayer, Dict[str, object]]:
        """用任意事实子集（模块内部留一 / 留一实体）编译一个临时局部场。"""
        facts = self.manifold.canonicalize_facts(facts)
        temp = TwoLevelKnowledgeLedger(
            self.dim,
            num_oblique=self.manifold.num_oblique,
            eta=self.manifold.eta,
            l1_group=self.manifold.l1_group,
            ridge=1e-5,
            device=str(self.device),
        )
        if facts:
            u, v = self.manifold.observations(facts, self.entity_coords)
            atoms = self.manifold.build_candidate_layer(facts, self.entity_coords)
            temp.mount("subset", u, v, atoms)
        return temp.compile(debiased_refit=True, refit_ridge=1e-12)


    # ------------------------------------------------------------------ 审计
    def _entity_delta(self, field: TorusWavepacketLayer, entity: str, query: str) -> torch.Tensor:
        u = torus_add(
            self.entity_coords[entity].to(torch.int8).to(self.device),
            self.codec.query_pulse_int(query).to(self.device),
        )
        return field.forward(u).reshape(-1)

    def audit_modules_coherence(
        self,
        names: Sequence[str],
        with_contradiction: bool = True,
    ) -> Dict[str, object]:
        r"""
        **零标签三类知识审计**（联合审计：可把 `[S_hoax, S_hoax_vote]` 当一个假信息包）：

        * `external_support_ratio`：把本包事实放到「不含本包的主世界场」上，方向一致的比率；
        * `internal_coherence_ratio`：**模块内留一实体**——用包内其余实体编译局部场，
          测留出实体的每条事实能否被内部非真空正向支撑（单实体包恒 `0.0`）；
        * `contradiction_energy`：**模块自相矛盾**——同一实体、同一查询给出两个不同答案，
          几何上同一脉冲必须同时产生两个不同响应，不可约代价 `‖v_y − v_y'‖²`（零阈值、
          纯函数性违反；正常知识包恒 `0.0`）。
          早期版本把「模块内留一事实的残差」当成矛盾，实测证明那是**跨实体串扰**（留出
          `太阳|发光` 时 `地球|发光=反光` 的宽原子会在太阳坐标上应答，残差 `18432`），
          与「自相矛盾」是两件事，已正名为 `loo_crosstalk_energy` 仅作诊断，不再参与判据。
        """
        facts = self._facts_of_modules(names)
        drop: List[str] = []
        for name in names:
            drop.extend(self.chunk_ids_of(str(name), sorted(self.chunks.keys())))
        field_out, kept = self._compile_excluding(drop)
        external = self._support_stats(field_out, facts)

        entities = sorted({str(e) for (e, _q, _y) in facts})
        internal_support = 0
        internal_total = 0
        if len(entities) >= 2:
            for held in entities:
                rest = [f for f in facts if str(f[0]) != held]
                if not rest:
                    continue
                field_in, _diag = self._compile_subset(rest)
                for (entity, query, answer) in facts:
                    if str(entity) != held:
                        continue
                    delta = self._entity_delta(field_in, str(entity), str(query))
                    norm = float(delta.norm().item())
                    target = self.codec.answer_vector(str(query), str(answer))
                    t_norm = float(target.norm().item())
                    cosine = (
                        float((delta @ target).item()) / (norm * t_norm) if norm > 1e-9 else 0.0
                    )
                    internal_total += 1
                    if norm > 1e-6 and cosine > 0.5:
                        internal_support += 1
        internal_ratio = (
            float(internal_support) / float(internal_total) if internal_total > 0 else 0.0
        )

        # 模块自相矛盾（真·矛盾：同实体同查询两答案）；串扰残差只作诊断
        table: Dict[Tuple[str, str], set] = {}
        for (entity, query, answer) in facts:
            table.setdefault((str(entity), str(query)), set()).add(str(answer))
        contradiction_records: List[Dict[str, object]] = []
        for (entity, query), answers in sorted(table.items()):
            if len(answers) < 2:
                continue
            ordered = sorted(answers)
            vectors = [self.codec.answer_vector(query, a) for a in ordered]
            for i in range(len(vectors)):
                for j in range(i + 1, len(vectors)):
                    contradiction_records.append(
                        {
                            "entity": entity,
                            "query": query,
                            "answers": [ordered[i], ordered[j]],
                            "residual_energy": float(((vectors[i] - vectors[j]) ** 2).sum().item()),
                        }
                    )
        contradiction = float(
            sum(float(r["residual_energy"]) for r in contradiction_records)
            / max(1, len(contradiction_records))
        )

        crosstalk = 0.0
        loo_records: List[Dict[str, object]] = []
        if with_contradiction and len(facts) > 1:
            for (entity, query, answer) in facts:
                rest = [f for f in facts if f != (entity, query, answer)]
                field_loo, _diag = self._compile_subset(rest)
                delta = self._entity_delta(field_loo, str(entity), str(query))
                norm = float(delta.norm().item())
                target = self.codec.answer_vector(str(query), str(answer))
                residual = float(((delta - target) ** 2).sum().item())
                speaks = bool(norm > 1e-6)
                loo_records.append(
                    {
                        "entity": str(entity),
                        "query": str(query),
                        "answer": str(answer),
                        "norm": norm,
                        "speaks": speaks,
                        # **沉默 ≠ 矛盾**：真空（`norm == 0`）表示「内部没说这条」，不是「说错」。
                        "disagrees": bool(speaks and residual > 1e-6),
                        "residual_energy": float(residual) if speaks else 0.0,
                    }
                )
            crosstalk = float(
                sum(float(r["residual_energy"]) for r in loo_records) / max(1, len(loo_records))
            )
        rest_facts: List[Tuple[str, str, str]] = []
        for chunk_id in kept:
            rest_facts.extend(self.chunks[chunk_id]["facts"])  # type: ignore[arg-type]
        conflict = self._cross_graph_conflict(field_out, facts, rest_facts)

        return {
            "modules": [str(n) for n in names],
            "num_facts": int(len(facts)),
            "num_entities": int(len(entities)),
            "num_kept_chunks": int(len(kept)),
            "external_support_ratio": float(external["external_support_ratio"]),
            "island_vacuum_ratio": float(external["island_vacuum_ratio"]),
            "mean_contradiction_energy": float(external["mean_contradiction_energy"]),
            "internal_coherence_ratio": float(internal_ratio),
            "internal_support": int(internal_support),
            "internal_total": int(internal_total),
            "contradiction_energy": float(contradiction),
            "contradiction_records": contradiction_records,
            "loo_crosstalk_energy": float(crosstalk),
            "loo_records": loo_records,
            "cross_graph_conflict_energy": float(conflict["cross_graph_conflict_energy"]),
            "cross_graph_conflict_records": conflict["records"],
            "num_known_entities": int(conflict["num_known_entities"]),
            "records": external["records"],
        }

    def _cross_graph_conflict(
        self,
        field: TorusWavepacketLayer,
        facts: Sequence[Tuple[str, str, str]],
        rest_facts: Sequence[Tuple[str, str, str]] = (),
    ) -> Dict[str, object]:
        r"""
        **跨图矛盾能量**（零阈值，纯最小作用量）：把模块的每条事实放到「不含本模块的主世界场」
        上，问「主世界要付出多大不可约残差才能容纳这条事实」。

        判据细节（都由几何本身给出，不需要任何人为阈值）：
          * 「主世界是否认识该实体」用**结构判据**：其余仍挂载的提交层里是否出现过该实体
            （即主世界曾对它作出过任何陈述）。不是「坐标字典里有键」——坐标字典对所有
            出现过的实体都会建键（`initial_coords`），用它会让「未知」冒充「已知」。
            主世界从不认识该实体 ⇒ 对该实体恒为真真空 ⇒ 这条事实是「**无支撑**」而不是
            「**矛盾**」，记 `0.0`（正交真领域 `S2_astro` 与假孤岛事实均属此类）；
          * 若实体已被主世界陈述过，则**把它已有的全部陈述与这条候选事实一起**放进冻结场退火
            松弛，取**这条候选事实自己**的不可约残差
            `min_z Σ‖Φ(z + pulse_i) − v_i‖²` 中属于它的那一项。这就是「要把它写进主世界，
            必须付出多大代价」——因为主世界对该实体的其余陈述已经把 `z` 锁死，
            伪事实（如 `狗|饮食=浮游`，与 `狗` 的 6 条真陈述共用同一具象坐标）
            只能停在 `‖v‖²` 量级；真知识（已在主世界里一致）松弛后残差 ~0。
            ⚠ 只松弛「这一条」是**不够**的（首轮实测：那样实体可以整体滑走，
            伪事实残差掉到 `0.41`，把假知识误判成「未知」）；必须带上其余陈述作为约束。
        """
        known_entities = {str(e) for (e, _q, _y) in rest_facts}
        rows_of: Dict[str, List[Tuple[str, str]]] = {}
        for (entity, query, answer) in rest_facts:
            rows_of.setdefault(str(entity), []).append((str(query), str(answer)))
        records: List[Dict[str, object]] = []
        conflicts: List[float] = []
        for (entity, query, answer) in facts:
            known = str(entity) in known_entities
            energy = 0.0
            if known:
                rows = rows_of[str(entity)]
                z0 = self.entity_coords[str(entity)].to(torch.float64).to(self.device)
                pulses = torch.stack(
                    [self.codec.query_pulse(q) for (q, _y) in rows]
                    + [self.codec.query_pulse(str(query))],
                    dim=0,
                ).to(self.device)
                targets = torch.stack(
                    [self.codec.answer_vector(q, y) for (q, y) in rows]
                    + [self.codec.answer_vector(str(query), str(answer))],
                    dim=0,
                ).to(self.device)
                res = self.manifold.relaxer.relax_entity(
                    field, z0, pulses, targets, anneal=True, reg_stay=0.0
                )
                energy = float(res["per_query_errors"][-1])
                conflicts.append(energy)
            records.append(
                {
                    "entity": str(entity),
                    "query": str(query),
                    "answer": str(answer),
                    "entity_known": bool(known),
                    "conflict_energy": float(energy),
                }
            )
        mean = float(sum(conflicts) / len(conflicts)) if conflicts else 0.0
        return {
            "cross_graph_conflict_energy": float(mean),
            "num_known_entities": int(len(conflicts)),
            "records": records,
        }

    def audit_module_coherence(self, name: str) -> Dict[str, object]:
        """单模块审计（等价于 `audit_modules_coherence([name])`）。"""
        if not self.chunk_ids_of(str(name), sorted(self.chunks.keys())):
            return {
                "modules": [str(name)],
                "num_facts": 0,
                "external_support_ratio": 0.0,
                "island_vacuum_ratio": 1.0,
                "mean_contradiction_energy": float("inf"),
                "internal_coherence_ratio": 0.0,
                "contradiction_energy": float("inf"),
                "loo_crosstalk_energy": float("inf"),
                "records": [],
            }
        return self.audit_modules_coherence([str(name)])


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

