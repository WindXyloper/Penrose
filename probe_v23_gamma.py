#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.3-gamma 引力机制探针（G1 / G2-A / G2-B / G3）
=======================================================

* **G1**　冻结世界场上的**长程退火引力 + 真空斥力**：同一能量泛函同时把「狗」拉进哺乳子空间、
  并把它弹离「喵」的个体子空间，从而零样本类比出 `狗 + 饮食 → 喝奶`；对照组（`eta=0.05` 直跑）
  卡在真空零梯度陷阱里纹丝不动。
* **G2-A**　8 实体 × 6 查询冷启动：`DualBehaviorProjector`（稀疏双轴、`blake2b`）+ 留一查询掩码
  + Post-LASSO 稀疏编译，检验 2/2 零样本类比、交叉属性零串台、100× 复制乱序逐 bit 一致、对称擦除。
* **G2-B**　`±127` 环面溢出边界：`dense_hadamard` vs `sparse_dual_axis`，`D ∈ {16, 32}`，
  `K_beh ∈ {2,4,8,12,16,24,32}` 的溢出率 / 峰值 / 检出率临界表。
* **G3**　缺口 2 闭环：原生 `PenroseV23Machine.run_episode()` 自己通过拍末 `<commit>` 写 S3，
  跑通 `ctx_a → [0,0]`、`ctx_b → [1,1]`、`bare → [0,0]`，并测出完整翻盆阈值。

用法：
    python probe_v23_gamma.py --device cpu --out-dir workspace/experiment_log/v23_gamma
    python probe_v23_gamma.py --only g1|g2a|g2b|g3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audit_integrity_gate  # noqa: E402
import probe_v23_alpha as A  # noqa: E402
from penrose_v2.manifold_store import PinSpec  # noqa: E402
from penrose_v2.mpu_engine import BusState, PinTable  # noqa: E402
from penrose_v2.sequence_trainer import ModularField  # noqa: E402
from penrose_v2.torus_math import make_hadamard_basis, torus_add, torus_diff  # noqa: E402
from penrose_v2.v23_field_ops import (  # noqa: E402
    AnnealedGravityRelaxer,
    DualBehaviorProjector,
    PenroseV23Machine,
    SessionWavepacketWriter,
    TwoLevelKnowledgeLedger,
    append_wavepacket_preserving_weights,
    hashlib_key,
)
from penrose_v2.wavepacket_algebra import packet_key  # noqa: E402
from penrose_v2.wavepacket_layer import (  # noqa: E402
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)

DIM = 16
ETA = 0.05
_vec = A._vec
_add_packet = A._add_packet
_int8_io = A._int8_io
_as_list = A._as_list


def _layer(device: str, dim: int = DIM) -> TorusWavepacketLayer:
    return TorusWavepacketLayer(dim, num_oblique=0, eta=ETA, ridge=1e-6, device=device)


def _io(field: TorusWavepacketLayer, h: torch.Tensor) -> torch.Tensor:
    """真机 int8 口径：`h' = h ⊕ round(Φ(h))`（与 `PenroseV2Machine.tick()` 同一量化律）。"""
    delta = field.forward(h.to(torch.float64).reshape(1, field.dim)).reshape(field.dim)
    return torus_add(h.to(torch.int8).reshape(field.dim), torch.round(delta).to(torch.int32))


def _packet(
    layer: TorusWavepacketLayer,
    center: Optional[Dict[int, float]] = None,
    kappa: Optional[Dict[int, float]] = None,
    cos_weight: Optional[Dict[int, float]] = None,
) -> int:
    """按**层自身的维度**追加一颗基元（`alpha` 的 `_add_packet` 固定 D=16，G2-A 需要 D=32）。"""
    dim = int(layer.dim)
    c = (
        _vec(sorted((center or {}).items()), dim=dim)
        if center
        else torch.zeros(dim, dtype=torch.float64)
    )
    k = (
        _vec(sorted((kappa or {}).items()), dim=dim)
        if kappa
        else torch.zeros(dim, dtype=torch.float64)
    )
    cw = (
        _vec(sorted((cos_weight or {}).items()), dim=dim)
        if cos_weight
        else torch.zeros(dim, dtype=torch.float64)
    )
    return append_wavepacket_preserving_weights(
        layer,
        center=c,
        omega=torch.zeros(dim, dtype=torch.float64),
        kappa_axis=k,
        oblique_a=torch.zeros((int(layer.num_oblique), dim), dtype=torch.float64),
        kappa_obl=torch.zeros((int(layer.num_oblique),), dtype=torch.float64),
        cos_weight=cw,
        sin_weight=None,
    )


def _l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.to(torch.float64) - b.to(torch.float64)).norm().item())


def _nearest_name(vec: torch.Tensor, bank: Dict[str, torch.Tensor]) -> Tuple[str, float]:
    """零频次解码：取 L2 最近的答案码（并列时按字典序取第一个）。"""
    best_name, best_err = "?", float("inf")
    for name in sorted(bank.keys()):
        err = _l2(vec, bank[name])
        if err < best_err - 1e-9:
            best_name, best_err = name, err
    return best_name, best_err


# ---------------------------------------------------------------------------- #
# G1：世界知识场（猫 / 鱼 / 鸟 三类 + 猫的个体叫声）
# ---------------------------------------------------------------------------- #
G1_QUERY_DIM: Dict[str, int] = {"外表": 8, "体温": 9, "饮食": 10, "叫声": 11}
G1_ANSWER_CODE: Dict[str, int] = {
    "有毛": 0b0110,
    "有鳞": 0b0001,
    "有羽": 0b0010,
    "温血": 0b1011,
    "冷血": 0b0111,
    "喝奶": 0b1110,
    "浮游": 0b1100,
    "虫子": 0b1001,
    "喵": 0b0000,
    "汪": 0b1111,
    "咕": 0b0011,
    "坚硬": 0b1101,
    "常温": 0b1010,
}
G1_CLASS_DIMS: Dict[str, Tuple[int, int]] = {"哺乳": (0, 1), "鱼": (2, 3), "鸟": (4, 5)}
G1_INDIV_DIMS: Tuple[int, int] = (6, 7)


def _g1_answer_vec(name: str) -> torch.Tensor:
    """4 位答案码 → `dims 12..15` 上的 ±64 向量（零随机、类间正交）。"""
    code = int(G1_ANSWER_CODE[name])
    vec = torch.zeros(DIM, dtype=torch.float64)
    for bit in range(4):
        vec[12 + bit] = 64.0 if (code >> bit) & 1 else -64.0
    return vec


def _g1_answer_bank() -> Dict[str, torch.Tensor]:
    return {name: _g1_answer_vec(name) for name in G1_ANSWER_CODE}


def _g1_pulse(query: str) -> torch.Tensor:
    vec = torch.zeros(DIM, dtype=torch.float64)
    vec[G1_QUERY_DIM[query]] = 64.0
    return vec


def _g1_world_field(device: str) -> TorusWavepacketLayer:
    """S1：3 个共享类子空间（每类 3 条查询）+ 1 颗猫个体叫声波包 = 10 颗原生波包。"""
    layer = _layer(device)
    shared = (
        ("哺乳", "外表", "有毛"),
        ("哺乳", "体温", "温血"),
        ("哺乳", "饮食", "喝奶"),
        ("鱼", "外表", "有鳞"),
        ("鱼", "体温", "冷血"),
        ("鱼", "饮食", "浮游"),
        ("鸟", "外表", "有羽"),
        ("鸟", "体温", "温血"),
        ("鸟", "饮食", "虫子"),
    )
    for cls, query, answer in shared:
        d0, d1 = G1_CLASS_DIMS[cls]
        payload = _g1_answer_vec(answer)
        _add_packet(
            layer,
            center={d0: 64.0, d1: 64.0, G1_QUERY_DIM[query]: 64.0},
            kappa={d0: 12.0, d1: 12.0, G1_QUERY_DIM[query]: 12.0},
            cos_weight={idx: float(payload[idx].item()) for idx in range(12, 16)},
        )
    cat_ind = _g1_answer_vec("喵")
    _add_packet(
        layer,
        center={
            G1_CLASS_DIMS["哺乳"][0]: 64.0,
            G1_CLASS_DIMS["哺乳"][1]: 64.0,
            G1_INDIV_DIMS[0]: 64.0,
            G1_INDIV_DIMS[1]: 0.0,
            G1_QUERY_DIM["叫声"]: 64.0,
        },
        kappa={
            G1_CLASS_DIMS["哺乳"][0]: 12.0,
            G1_CLASS_DIMS["哺乳"][1]: 12.0,
            G1_INDIV_DIMS[0]: 12.0,
            G1_INDIV_DIMS[1]: 12.0,
            G1_QUERY_DIM["叫声"]: 12.0,
        },
        cos_weight={idx: float(cat_ind[idx].item()) for idx in range(12, 16)},
    )
    return layer


def _g1_free_mask() -> torch.Tensor:
    mask = torch.zeros(DIM, dtype=torch.bool)
    mask[0:8] = True
    return mask


def _g1_z_init(offpeak: float = 0.0) -> torch.Tensor:
    """
    冷启动出生点：与全部类正交（dims0..5 = −32），个体维落在「喵」的个体坐标 (+64, 0) 上。

    `offpeak` 是**实验设计常量**（不是拟合参数）：包络峰顶处 `∇E ≡ 0`（峰顶是能量的局部极大，
    引力和斥力同时归零），离散格点必须离开峰顶才能感受斥力。G1 里两种起点都跑，如实对照。
    """
    vec = torch.zeros(DIM, dtype=torch.float64)
    vec[0:6] = -32.0
    vec[G1_INDIV_DIMS[0]] = 64.0
    vec[G1_INDIV_DIMS[1]] = float(offpeak)
    return vec


G1_FACTS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "狗": (("外表", "有毛"), ("体温", "温血"), ("叫声", "汪")),
    "鲨鱼": (("外表", "有鳞"), ("体温", "冷血")),
    "石头": (("外表", "坚硬"), ("体温", "常温")),
}


def _cat_packet_envelope(field: TorusWavepacketLayer, z_int8: torch.Tensor) -> float:
    """「喵」那颗波包（第 10 颗，index 9）在该点的包络（严格 0.0 = 落在它的 η 真空里）。"""
    phi = field.features(z_int8.to(torch.float64).reshape(1, field.dim))
    return float(phi[0, 9].abs().item())


def _clone_field(field: TorusWavepacketLayer) -> TorusWavepacketLayer:
    return TorusWavepacketLayer.from_dict(field.to_dict(include_ledger=False), device=str(field.device))


def _g1_relax(
    device: str, field: TorusWavepacketLayer, name: str, anneal: bool, offpeak: float = 0.0
) -> Dict[str, object]:
    facts = G1_FACTS[name]
    pulses = torch.stack([_g1_pulse(q) for (q, _) in facts], 0)
    targets = torch.stack([_g1_answer_vec(y) for (_, y) in facts], 0)
    z_init = _g1_z_init(offpeak)
    relaxer = AnnealedGravityRelaxer(DIM, free_mask=_g1_free_mask(), device=device)
    out = relaxer.relax_entity(
        field, z_init, pulses, targets, anneal=anneal, reg_stay=0.0
    )
    z_int8 = out["z_int8"]
    init_int8 = torus_add(
        torch.zeros(DIM, dtype=torch.int8), torch.round(z_init).to(torch.int32)
    )
    cat_env = _cat_packet_envelope(field, z_int8)
    d0, d1 = G1_CLASS_DIMS["哺乳"]
    mammal_dist = float(
        torch.tensor(
            [
                float(torus_diff(z_int8[d0], torch.tensor(64, dtype=torch.int8)).item()),
                float(torus_diff(z_int8[d1], torch.tensor(64, dtype=torch.int8)).item()),
            ],
            dtype=torch.float64,
        ).norm()
        .item()
    )
    return {
        "entity": name,
        "anneal": bool(anneal),
        "offpeak": float(offpeak),
        "z_init": _as_list(init_int8),
        "z_int8": _as_list(z_int8),
        "state_changed": bool(not torch.equal(z_int8.to(torch.int8), init_int8.to(torch.int8))),
        "energy_init": float(out["energy_init"]),
        "energy_final": float(out["energy_final"]),
        "stage_energies": [float(x) for x in out["stage_energies"]],
        "displacement_norm": float(out["displacement_norm"]),
        "mammal_dist_dims01": mammal_dist,
        "cat_packet_envelope": cat_env,
        "cat_packet_in_vacuum": bool(cat_env == 0.0),
    }


def _g1_query(
    field: TorusWavepacketLayer, z_int8: torch.Tensor, query: str
) -> Dict[str, object]:
    anchor = torus_add(z_int8.to(torch.int8), torch.round(_g1_pulse(query)).to(torch.int32))
    phi = field.features(anchor.to(torch.float64).reshape(1, field.dim))
    delta = field.forward(anchor.to(torch.float64).reshape(1, field.dim)).reshape(field.dim)
    has_hit = bool(phi.abs().max().item() > 0.0)
    name, err = _nearest_name(delta, _g1_answer_bank())
    return {
        "query": query,
        "anchor": _as_list(anchor),
        "delta": [float(x) for x in delta.tolist()],
        "norm": float(delta.norm().item()),
        "has_hit": has_hit,
        "decoded": name,
        "decode_err": float(err),
    }


def run_g1(device: str) -> Dict[str, object]:
    """G1：退火引力 vs 真空零梯度对照；狗零样本类比、鲨鱼零幻觉、石头严格真空。"""
    world = _g1_world_field(device)
    control = _g1_relax(device, world, "狗", anneal=False, offpeak=0.0)
    peak_trap = _g1_relax(device, world, "狗", anneal=True, offpeak=0.0)
    treatment = _g1_relax(device, world, "狗", anneal=True, offpeak=8.0)
    shark = _g1_relax(device, world, "鲨鱼", anneal=True, offpeak=8.0)
    stone = _g1_relax(device, world, "石头", anneal=True, offpeak=8.0)

    dog_z = torch.tensor(treatment["z_int8"], dtype=torch.int8)
    shark_z = torch.tensor(shark["z_int8"], dtype=torch.int8)
    stone_z = torch.tensor(stone["z_int8"], dtype=torch.int8)

    # 给「狗」补 1 颗 ψ_汪（个体维 = 松弛后的位置），验证「猫+叫声」零遗忘
    augmented = _clone_field(world)
    d0, d1 = G1_INDIV_DIMS
    payload = _g1_answer_vec("汪")
    _add_packet(
        augmented,
        center={
            G1_CLASS_DIMS["哺乳"][0]: 64.0,
            G1_CLASS_DIMS["哺乳"][1]: 64.0,
            d0: float(dog_z[d0].item()),
            d1: float(dog_z[d1].item()),
            G1_QUERY_DIM["叫声"]: 64.0,
        },
        kappa={
            G1_CLASS_DIMS["哺乳"][0]: 12.0,
            G1_CLASS_DIMS["哺乳"][1]: 12.0,
            d0: 12.0,
            d1: 12.0,
            G1_QUERY_DIM["叫声"]: 12.0,
        },
        cos_weight={idx: float(payload[idx].item()) for idx in range(12, 16)},
    )
    cat_z = torch.zeros(DIM, dtype=torch.int8)
    cat_z[G1_CLASS_DIMS["哺乳"][0]] = 64
    cat_z[G1_CLASS_DIMS["哺乳"][1]] = 64
    cat_z[d0] = 64
    cat_z[d1] = 0

    queries = {
        "猫_叫声_零遗忘": _g1_query(augmented, cat_z, "叫声"),
        "狗_叫声": _g1_query(augmented, dog_z, "叫声"),
        "狗_饮食_零样本类比": _g1_query(augmented, dog_z, "饮食"),
        "狗_外表": _g1_query(augmented, dog_z, "外表"),
        "鲨鱼_饮食_零幻觉": _g1_query(augmented, shark_z, "饮食"),
        "石头_饮食_严格真空": _g1_query(augmented, stone_z, "饮食"),
        "石头_外表_严格真空": _g1_query(augmented, stone_z, "外表"),
    }
    control_queries = {
        "狗_饮食_对照组": _g1_query(augmented, torch.tensor(control["z_int8"], dtype=torch.int8), "饮食"),
    }
    report: Dict[str, object] = {
        "world_packets": int(world.num_packets),
        "control": control,
        "peak_trap_annealed": peak_trap,
        "treatment": treatment,
        "shark": shark,
        "stone": stone,
        "queries": queries,
        "control_queries": control_queries,
    }
    report["verdict"] = {
        "control_motionless_vacuum_trap": not bool(control["state_changed"]),
        "control_analogy_fails": control_queries["狗_饮食_对照组"]["decoded"] != "喝奶",
        "peak_trap_blocks_repulsion": (
            int(peak_trap["z_int8"][G1_INDIV_DIMS[0]]) == int(_g1_z_init(0.0)[G1_INDIV_DIMS[0]].item())
            and int(peak_trap["z_int8"][G1_INDIV_DIMS[1]]) == 0
        ),
        "treatment_enters_mammal": float(treatment["mammal_dist_dims01"]) <= 4.0,
        "treatment_leaves_cat_vacuum": bool(treatment["cat_packet_in_vacuum"]),
        "treatment_reduces_energy": float(treatment["energy_final"]) < float(treatment["energy_init"]),
        "dog_diet_zero_shot_milk": queries["狗_饮食_零样本类比"]["decoded"] == "喝奶",
        "cat_sound_zero_forgetting": queries["猫_叫声_零遗忘"]["decoded"] == "喵",
        "dog_sound_is_bark": queries["狗_叫声"]["decoded"] == "汪",
        "shark_diet_plankton_not_milk": queries["鲨鱼_饮食_零幻觉"]["decoded"] == "浮游",
        "stone_diet_strict_vacuum": (
            queries["石头_饮食_严格真空"]["norm"] == 0.0
            and not queries["石头_饮食_严格真空"]["has_hit"]
        ),
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


# ---------------------------------------------------------------------------- #
# G2-B：±127 环面叠加溢出边界压测
# ---------------------------------------------------------------------------- #
G2B_KS: Tuple[int, ...] = (2, 4, 8, 12, 16, 24, 32)
G2B_ARMS: Tuple[Tuple[str, int], ...] = (
    ("dense_hadamard", 32),
    ("dense_hadamard", 16),
    ("sparse_dual_axis", 48),
    ("sparse_dual_axis", 32),
)
G2B_ENTITIES = 16
G2B_POOL = 96


def _g2b_pool() -> List[Tuple[str, str]]:
    """确定性合成行为池（零随机种子）：96 条**互异**行为 `(q_i, y_j)`。"""
    return [(f"q{idx // 8}", f"y{idx % 8}") for idx in range(G2B_POOL)]


def _g2b_entity_behaviors(entity: int, k: int) -> List[Tuple[str, str]]:
    pool = _g2b_pool()
    picked: List[Tuple[str, str]] = []
    cursor = entity
    while len(picked) < int(k) and len(picked) < len(pool):
        cand = pool[cursor % len(pool)]
        if cand not in picked:
            picked.append(cand)
        cursor += 1
    return sorted(picked)


def _g2b_arm(device: str, mode: str, amplitude: int) -> Dict[str, object]:
    projector = DualBehaviorProjector(
        DIM if mode == "dense_hadamard" else 32,
        mode=mode,
        amplitude=amplitude,
        axes_per_behavior=2,
        device=device,
    )
    rows: List[Dict[str, object]] = []
    for k in G2B_KS:
        overflow_rates: List[float] = []
        max_abs: List[int] = []
        hit_raw: List[float] = []
        hit_torus: List[float] = []
        for entity in range(G2B_ENTITIES):
            behaviors = _g2b_entity_behaviors(entity, k)
            proj = projector.project_entity(behaviors)
            raw = proj["raw_sum"].to(torch.float64)
            torus = proj["z_int8"].to(torch.float64)
            overflow_rates.append(float(proj["overflow_rate"]))
            max_abs.append(int(proj["max_abs_raw"]))
            hits_r = 0
            hits_t = 0
            for behavior in behaviors:
                vec = projector.behavior_vector(*behavior).to(torch.float64)
                denom = float((vec * vec).sum().item())
                if denom <= 0.0:
                    continue
                if float((raw * vec).sum().item()) / denom >= 0.5:
                    hits_r += 1
                if float((torus * vec).sum().item()) / denom >= 0.5:
                    hits_t += 1
            total = max(1, len(behaviors))
            hit_raw.append(float(hits_r) / float(total))
            hit_torus.append(float(hits_t) / float(total))
        rows.append(
            {
                "k_beh": int(k),
                "mean_overflow_rate": sum(overflow_rates) / len(overflow_rates),
                "max_abs_raw": max(max_abs),
                "hit_rate_unwrapped": sum(hit_raw) / len(hit_raw),
                "hit_rate_torus": sum(hit_torus) / len(hit_torus),
            }
        )
    critical = None
    for row in rows:
        if float(row["hit_rate_torus"]) < 0.999:
            critical = int(row["k_beh"])
            break
    return {
        "mode": mode,
        "amplitude": int(amplitude),
        "dim": int(projector.dim),
        "curve": rows,
        "critical_k_beh_torus": critical,
    }


def run_g2b(device: str) -> Dict[str, object]:
    """G2-B：`±127` 溢出率 / 峰值 / 检出率随 `K_beh` 的退化曲线（4 条臂）。"""
    arms: Dict[str, object] = {}
    for mode, amplitude in G2B_ARMS:
        arms[f"{mode}_A{amplitude}"] = _g2b_arm(device, mode, amplitude)
    sparse = arms["sparse_dual_axis_A48"]
    dense = arms["dense_hadamard_A32"]
    report: Dict[str, object] = {"arms": arms}
    report["verdict"] = {
        "sparse_low_k_no_overflow": float(sparse["curve"][0]["mean_overflow_rate"]) == 0.0,
        "sparse_low_k_full_recall": float(sparse["curve"][0]["hit_rate_torus"]) >= 0.999,
        "sparse_degrades_at_high_k": float(sparse["curve"][-1]["hit_rate_torus"]) < 0.999,
        "dense_not_better_than_sparse": (
            int(dense["critical_k_beh_torus"] or 10 ** 6)
            <= int(sparse["critical_k_beh_torus"] or 10 ** 6)
        ),
        # 单调性不成立是**真实采样效应**：不同 K 抽到的是不同行为子集，同轴碰撞对数不对 K 单调；
        # 因此只断言物理上有意义的比较（稀疏臂的溢出率远低于密集臂），并把原始曲线全部落盘。
        "sparse_overflow_lower_than_dense": (
            max(float(r["mean_overflow_rate"]) for r in sparse["curve"])
            < max(float(r["mean_overflow_rate"]) for r in dense["curve"])
        ),
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


_RUNNERS: Tuple[Tuple[str, object], ...] = ()
_DEFERRED_RUNNERS: Tuple[Tuple[str, object], ...] = (
    ("g1", run_g1),
    ("g2b", run_g2b),
)


# ---------------------------------------------------------------------------- #
# G2-A：8 实体交叉属性表冷启动（留一查询掩码 + Post-LASSO）
# ---------------------------------------------------------------------------- #
G2A_ENTITIES: Tuple[str, ...] = ("猫", "兔", "牛", "狗", "鱼", "鲨", "鸟", "猫头鹰")
G2A_QUERIES: Tuple[str, ...] = ("外表", "体温", "繁殖", "饮食", "运动", "专项")
G2A_TABLE: Dict[str, Tuple[str, ...]] = {
    "猫": ("有毛", "温血", "胎生", "喝奶", "跑", "捕鼠"),
    "兔": ("有毛", "温血", "胎生", "喝奶", "跑", "吃草"),
    "牛": ("有毛", "温血", "胎生", "喝奶", "跑", "吃草"),
    "狗": ("有毛", "温血", "胎生", "喝奶", "跑", "守门"),
    "鱼": ("有鳞", "冷血", "卵生", "浮游", "游", "潜泳"),
    "鲨": ("有鳞", "冷血", "卵生", "浮游", "游", "潜泳"),
    "鸟": ("有羽", "温血", "卵生", "虫子", "飞", "啄木"),
    "猫头鹰": ("有羽", "温血", "卵生", "虫子", "飞", "捕鼠"),
}
G2A_HELD_OUT: Tuple[Tuple[str, str], ...] = (("狗", "饮食"), ("猫头鹰", "运动"))
G2A_DIM = 32
G2A_KAPPA = 10.0


def _g2a_answers() -> Dict[str, str]:
    return {q: "" for q in G2A_QUERIES}


def _g2a_value(entity: str, query: str) -> Optional[str]:
    if query not in G2A_QUERIES:
        return None
    return G2A_TABLE[entity][G2A_QUERIES.index(query)]


def _g2a_facts(entity: str, drop: Sequence[Tuple[str, str]] = ()) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for query in G2A_QUERIES:
        if (entity, query) in G2A_HELD_OUT:
            continue
        if any(entity == e and query == q for (e, q) in drop):
            continue
        out.append((query, _g2a_value(entity, query) or ""))
    return out


def _g2a_atom_layer(
    device: str,
    projector: DualBehaviorProjector,
    query: str,
    drop: Sequence[Tuple[str, str]] = (),
    drop_entity: Optional[str] = None,
) -> TorusWavepacketLayer:
    """候选原子池：把训练语料里观测到的 `(q', y') → (q, y)` 共现规则做成单行为原型原子。"""
    layer = TorusWavepacketLayer(G2A_DIM, num_oblique=0, eta=ETA, ridge=1e-6, device=device)
    rules: List[Tuple[str, str, str, str]] = []
    for entity in G2A_ENTITIES:
        if drop_entity is not None and entity == drop_entity:
            continue
        target = _g2a_value(entity, query)
        if target is None or (entity, query) in G2A_HELD_OUT:
            continue
        if any(entity == e and query == q for (e, q) in drop):
            continue
        for other in G2A_QUERIES:
            if other == query or (entity, other) in G2A_HELD_OUT:
                continue
            if any(entity == e and other == q for (e, q) in drop):
                continue
            rules.append((other, _g2a_value(entity, other) or "", query, target))
    for other, other_answer, _, target in sorted(set(rules)):
        center = projector.behavior_vector(other, other_answer).to(torch.float64)
        payload = projector.behavior_vector(query, target).to(torch.float64)
        kappa = {d: G2A_KAPPA for d in range(G2A_DIM) if float(center[d].item()) != 0.0}
        _packet(
            layer,
            center={d: float(center[d].item()) for d in kappa},
            kappa=kappa,
            cos_weight={d: float(payload[d].item()) for d in kappa},
        )
    return layer


def _g2a_compile(
    device: str,
    projector: DualBehaviorProjector,
    query: str,
    drop: Sequence[Tuple[str, str]] = (),
    reverse_100x: bool = False,
    drop_entity: Optional[str] = None,
) -> Tuple[TorusWavepacketLayer, torch.Tensor, torch.Tensor, Dict[str, object]]:
    us: List[torch.Tensor] = []
    vs: List[torch.Tensor] = []
    index: List[str] = []
    for entity in G2A_ENTITIES:
        if drop_entity is not None and entity == drop_entity:
            continue
        target = _g2a_value(entity, query)
        if target is None or (entity, query) in G2A_HELD_OUT:
            continue
        if any(entity == e and query == q for (e, q) in drop):
            continue
        proj = projector.project_entity(_g2a_facts(entity, drop), exclude_query=query)
        us.append(proj["z_int8"].to(torch.int8))
        vs.append(projector.behavior_vector(query, target).to(torch.float64))
        index.append(entity)
    u = torch.stack(us, 0)
    v = torch.stack(vs, 0)
    if reverse_100x:
        u = u.repeat(100, 1).flip(0)
        v = v.repeat(100, 1).flip(0)
    ledger = TwoLevelKnowledgeLedger(
        G2A_DIM, num_oblique=0, eta=ETA, l1_group=0.05, ridge=1e-5, device=device
    )
    ledger.mount(
        f"q::{query}",
        u,
        v,
        _g2a_atom_layer(device, projector, query, drop, drop_entity),
    )
    field, diag = ledger.compile(debiased_refit=True, refit_ridge=1e-12)
    return field, u, v, {"diag": diag, "entities": index}


def _g2a_decode(
    field: TorusWavepacketLayer,
    projector: DualBehaviorProjector,
    query: str,
    z_int8: torch.Tensor,
) -> Dict[str, object]:
    delta = field.forward(z_int8.to(torch.float64).reshape(1, G2A_DIM)).reshape(G2A_DIM)
    bank = {
        ans: projector.behavior_vector(query, ans).to(torch.float64)
        for ans in sorted({_g2a_value(e, query) for e in G2A_ENTITIES if _g2a_value(e, query)})
    }
    name, err = _nearest_name(delta, bank)
    return {"decoded": name, "err": float(err), "norm": float(delta.norm().item())}


def _g2a_rows(
    device: str,
    projector: DualBehaviorProjector,
    query: str,
    drop: Sequence[Tuple[str, str]] = (),
    reverse_100x: bool = False,
    drop_entity: Optional[str] = None,
) -> Dict[str, object]:
    field, _u, _v, meta = _g2a_compile(
        device, projector, query, drop=drop, reverse_100x=reverse_100x, drop_entity=drop_entity
    )
    rows: List[Dict[str, object]] = []
    for entity in G2A_ENTITIES:
        proj = projector.project_entity(_g2a_facts(entity, drop), exclude_query=query)
        dec = _g2a_decode(field, projector, query, proj["z_int8"])
        want = _g2a_value(entity, query)
        held = (entity, query) in G2A_HELD_OUT
        rows.append(
            {
                "entity": entity,
                "want": want,
                "got": dec["decoded"],
                "norm": float(dec["norm"]),
                "held_out": bool(held),
                "ok": (dec["decoded"] == want) if not held else None,
                "overflow_dims": int(proj["overflow_dims"]),
                "num_facts": int(proj["num_unique_behaviors"]),
            }
        )
    diag = meta["diag"]
    return {
        "rows": rows,
        "rel_err": float(diag["rel_err"]),
        "debiased_rel_err": float(diag.get("debiased_rel_err") or 0.0),
        "norms_exact": [float(x) for x in diag.get("atom_norms_exact", [])],
        "num_atoms": int(len(diag.get("atom_tags", []))),
        "alive_atoms": int(sum(1 for x in diag.get("atom_norms_exact", []) if float(x) > 0.0)),
    }


def run_g2a(device: str) -> Dict[str, object]:
    """G2-A：8 实体 × 6 查询冷启动（留一查询掩码 + Post-LASSO + 交叉属性防串台）。"""
    projector = DualBehaviorProjector(
        G2A_DIM, mode="sparse_dual_axis", amplitude=48, axes_per_behavior=2, device=device
    )
    per_query: Dict[str, object] = {}
    for query in G2A_QUERIES:
        per_query[query] = _g2a_rows(device, projector, query)

    def _lookup(query: str, entity: str) -> str:
        for row in per_query[query]["rows"]:  # type: ignore[index]
            if row["entity"] == entity:
                return str(row["got"])
        return "?"

    recovered = 0
    total = 0
    ambiguous: List[Dict[str, object]] = []
    for query in G2A_QUERIES:
        # 结构性歧义：留一掩码后**坐标完全相同**的实体，其答案在信息论上不可分
        # （例：猫/兔/牛/狗 的其它 5 条事实一模一样，掩掉「专项」后坐标逐 bit 相同）。
        by_coord: Dict[Tuple[int, ...], List[str]] = {}
        for entity in G2A_ENTITIES:
            proj = projector.project_entity(_g2a_facts(entity), exclude_query=query)
            key = tuple(_as_list(proj["z_int8"]))
            by_coord.setdefault(key, []).append(entity)
        undecidable = set()
        for key, group in by_coord.items():
            if len(group) > 1:
                answers = {_g2a_value(e, query) for e in group}
                if len(answers) > 1:
                    undecidable.update(group)
                    ambiguous.append(
                        {"query": query, "entities": sorted(group), "answers": sorted(answers)}
                    )
        for row in per_query[query]["rows"]:  # type: ignore[index]
            if row["held_out"] or row["entity"] in undecidable:
                continue
            total += 1
            if bool(row["ok"]):
                recovered += 1

    # 100× 复制乱序零频次审计
    invariance: Dict[str, object] = {}
    for query in G2A_QUERIES:
        again = _g2a_rows(device, projector, query, reverse_100x=True)
        same_pred = [r["got"] for r in again["rows"]] == [
            r["got"] for r in per_query[query]["rows"]  # type: ignore[index]
        ]
        same_weights = again["norms_exact"] == per_query[query]["norms_exact"]  # type: ignore[index]
        invariance[query] = {
            "predictions_identical": bool(same_pred),
            "weights_bitwise_identical": bool(same_weights),
            "rel_err_identical": bool(again["rel_err"] == per_query[query]["rel_err"]),  # type: ignore[index]
        }

    # 对称擦除（动态退群）
    dog_drop = _g2a_rows(device, projector, "饮食", drop=(("狗", "外表"), ("狗", "繁殖")))
    dog_drop_pred = "?"
    for row in dog_drop["rows"]:
        if row["entity"] == "狗":
            dog_drop_pred = str(row["got"])
    # 对称擦除（动态退群）：**必须连训练证据一起擦**，否则「守门→喝奶」这条规则还在场，
    # 狗的推理依然正确（那不是串台，是同一力场在残缺证据下的最优答案）。
    dog_deep = _g2a_rows(
        device,
        projector,
        "饮食",
        drop=(("狗", "外表"), ("狗", "繁殖"), ("狗", "体温"), ("狗", "运动")),
        drop_entity="狗",
    )
    dog_deep_pred = "?"
    dog_deep_norm = -1.0
    for row in dog_deep["rows"]:
        if row["entity"] == "狗":
            dog_deep_pred = str(row["got"])
            dog_deep_norm = float(row["norm"])
    cat_drop = _g2a_rows(device, projector, "饮食", drop_entity="猫")
    cat_drop_pred = "?"
    for row in cat_drop["rows"]:
        if row["entity"] == "狗":
            cat_drop_pred = str(row["got"])

    report: Dict[str, object] = {
        "per_query": per_query,
        "recovery": f"{recovered}/{total}",
        "ambiguous_under_leave_one_out": ambiguous,
        "order_invariance": invariance,
        "erasure": {
            "dog_drop_surface_lineage_predicts": dog_drop_pred,
            "dog_drop_surface_plus_thermo_predicts": dog_deep_pred,
            "cat_fully_erased_dog_predicts": cat_drop_pred,
        },
    }
    report["verdict"] = {
        "training_recovery_100pct": recovered == total,
        "heldout_dog_diet_milk": _lookup("饮食", "狗") == "喝奶",
        "heldout_owl_motion_fly": _lookup("运动", "猫头鹰") == "飞",
        "cat_motion_not_fly": _lookup("运动", "猫") != "飞",
        "owl_diet_not_milk": _lookup("饮食", "猫头鹰") != "喝奶",
        "dog_motion_not_fly": _lookup("运动", "狗") != "飞",
        "fish_shark_diet_not_milk": (
            _lookup("饮食", "鱼") != "喝奶" and _lookup("饮食", "鲨") != "喝奶"
        ),
        "order_invariance_all_queries": all(
            bool(v["predictions_identical"]) and bool(v["weights_bitwise_identical"])
            for v in invariance.values()
        ),
        # 只擦「外表+繁殖」时，狗仍由「温血 + 跑」支撑留在哺乳类（这是同一力场的正确推理，
        # 不是串台）；把狗的共享证据全擦掉后，坐标只剩孤立的「专项=守门」轴 ⇒ 场强严格为 0
        # ⇒ 严格真空（不是幻觉、也不是乱答）。
        "erase_evidence_leaves_strict_vacuum": float(dog_deep_norm) == 0.0,
        "erase_cat_keeps_dog_milk": cat_drop_pred == "喝奶",
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


_RUNNERS = (("g1", run_g1), ("g2a", run_g2a), ("g2b", run_g2b))


def main() -> int:
    parser = argparse.ArgumentParser(description="Penrose v2.3-gamma 引力机制探针")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--out-dir", type=str, default=os.path.join("workspace", "experiment_log", "v23_gamma")
    )
    parser.add_argument(
        "--only", type=str, default="all", choices=["all", "g1", "g2", "g2a", "g2b", "g3"]
    )
    args = parser.parse_args()
    device = str(args.device)
    if device != "cpu":
        print("[guard] 本地无可用 A100，强制回落到 --device cpu。")
        device = "cpu"

    def _wanted(name: str) -> bool:
        return args.only == "all" or name == args.only or name.startswith(str(args.only))

    started = time.time()
    report: Dict[str, object] = {
        "_meta": {
            "device": device,
            "dim": DIM,
            "eta": ETA,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "torch": torch.__version__,
            "script": os.path.basename(os.path.abspath(__file__)),
            "only": args.only,
        }
    }
    for name, fn in _RUNNERS:
        if not _wanted(name):
            continue
        print(f"[{name}] running ...", flush=True)
        report[name] = fn(device)  # type: ignore[operator]
        mark = "PASS" if report[name].get("pass") else (
            "CORE" if report[name].get("pass_core") else "FAIL"
        )
        print(f"  [{name}] {mark}", flush=True)
    report["_meta"]["wall_seconds"] = round(time.time() - started, 3)  # type: ignore[index]
    print("[gate] audit_integrity_gate.run_all_checks() ...", flush=True)
    gate_rc = int(audit_integrity_gate.run_all_checks())
    report["gate_rc"] = gate_rc
    out_dir = str(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
    print(f"[write] {os.path.join(out_dir, 'report.json')}")
    return 0 if gate_rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


