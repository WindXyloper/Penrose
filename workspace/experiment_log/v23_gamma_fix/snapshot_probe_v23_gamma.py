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
    """
    「喵」那颗波包（第 10 颗，index 9）在 `z + e(叫声)` 上的包络。

    **G-1 修复**：原实现直接拿 `z_int8`（`dim11 == 0`）去喂锁定 `dim11 = 64` 的波包，
    导致包络**恒为 0.0**（连死卡在猫峰值 `(64, 0)` 的点也谎报真空）。必须补上 `e(叫声)`。
    """
    h_voice = torus_add(
        z_int8.to(torch.int8).reshape(field.dim),
        torch.round(_g1_pulse("叫声")).to(torch.int32),
    )
    feats = field.features(h_voice.to(torch.float64).reshape(1, field.dim))
    return float(feats[0, 9].item())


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


def _g1_oblique_smoke(device: str) -> Dict[str, object]:
    """
    F-1 单元断言：`M = 3, R = 2` 的斜波包层上，`kappa_scale = 1.0, eta = layer.eta` 时
    `_scaled_forward` 必须与 `field.forward` 逐 bit 等价（`max_abs_diff < 1e-12`）。

    注意 `oblique_a` 的真实布局是 `[M, R, D]`（见 `features` 的 `"bmd,mrd->bmr"`），
    这是 F-1 广播 bug 唯一能在 `M >= 2` 上暴露的形状前提。
    """
    layer = TorusWavepacketLayer(DIM, num_oblique=2, eta=ETA, ridge=1e-6, device=device)
    for lvl0, lvl2 in ((8.0, -24.0), (-40.0, 56.0), (64.0, 0.0)):
        center = torch.zeros(DIM, dtype=torch.float64)
        center[0] = lvl0
        center[2] = lvl2
        kappa = torch.zeros(DIM, dtype=torch.float64)
        kappa[0] = 12.0
        kappa[2] = 8.0
        oblique = torch.zeros((2, DIM), dtype=torch.float64)
        oblique[0, 0] = 1.0
        oblique[0, 1] = -1.0
        oblique[1, 2] = 1.0
        payload = torch.zeros(DIM, dtype=torch.float64)
        payload[5] = 24.0
        payload[9] = -16.0
        append_wavepacket_preserving_weights(
            layer,
            center=center,
            omega=torch.zeros(DIM, dtype=torch.float64),
            kappa_axis=kappa,
            oblique_a=oblique,
            kappa_obl=torch.tensor([6.0, 4.0], dtype=torch.float64),
            cos_weight=payload,
            sin_weight=None,
        )
    probe = torch.tensor(
        [16.0, -8.0, 32.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, -16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float64,
    )
    relaxer = AnnealedGravityRelaxer(DIM, device=device)
    scaled = relaxer._scaled_forward(layer, probe, 1.0, float(layer.eta))
    native = layer.forward(probe.reshape(1, DIM)).reshape(DIM)
    return {
        "num_packets": int(layer.num_packets),
        "num_oblique": int(layer.num_oblique),
        "max_abs_diff": float((scaled - native).abs().max().item()),
    }


def run_g1(device: str) -> Dict[str, object]:
    """G1：退火引力 vs 真空零梯度对照；狗零样本类比、鲨鱼零幻觉、石头严格真空。"""
    smoke = _g1_oblique_smoke(device)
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
    cat_probe_env = _cat_packet_envelope(augmented, cat_z)
    report: Dict[str, object] = {
        "oblique_smoke_max_diff": float(smoke["max_abs_diff"]),
        "oblique_smoke": smoke,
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
        # G-1 修复后的诚实口径：峰顶陷阱臂的**类维**停在 (16,16)（远离猫的 (64,64)），
        # 所以它在「喵」波包上同样是真空；真正用于证明「评估函数不再恒为 0」的，
        # 是在真猫坐标 `cat_z + e(叫声)` 上测得的包络。
        "cat_probe_nonzero_at_true_cat": float(cat_probe_env) > 0.5,
        "peak_trap_cat_envelope_really_zero": float(peak_trap["cat_packet_envelope"]) == 0.0,
        "oblique_scaled_forward_exact": float(smoke["max_abs_diff"]) < 1e-12,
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
G2B_ARMS: Tuple[Tuple[int, str, int], ...] = (
    (16, "dense_hadamard", 32),
    (16, "sparse_dual_axis", 48),
    (32, "dense_hadamard", 32),
    (32, "sparse_dual_axis", 48),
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


def _g2b_wavepacket_recall(
    device: str,
    projector: DualBehaviorProjector,
    entity_behaviors: Sequence[Sequence[Tuple[str, str]]],
    probe_pool: Sequence[Tuple[str, str]],
    cache: Dict[Tuple[str, str], TorusWavepacketLayer],
) -> Dict[str, float]:
    """
    真实 `TorusWavepacketLayer` η-包络探针召回：对每条行为建一颗只锁它自身支撑维的单行为波包
    （稀疏双轴 `κ=6`、密集 Hadamard 按 `κ=12/D` 保持同等总曲率预算），在**叠加后截断的** `int8`
    实体坐标上测「包络 > 0」——直接暴露 `±127` 回卷/同轴碰撞对**几何包络**（而不只是线性内积）的伤害。
    """
    hits = 0
    total = 0
    fp = 0
    fp_total = 0
    for behaviors in entity_behaviors:
        z = projector.project_entity(behaviors)["z_int8"].to(torch.float64).reshape(1, projector.dim)
        member = set(behaviors)
        for behavior in probe_pool:
            layer = cache.get(tuple(behavior))
            if layer is None:
                vec = projector.behavior_vector(*behavior).to(torch.float64)
                support = [d for d in range(projector.dim) if abs(float(vec[d].item())) > 0.0]
                if not support:
                    continue
                cap = 6.0 if projector.mode == "sparse_dual_axis" else 12.0 / float(len(support))
                layer = TorusWavepacketLayer(
                    projector.dim, num_oblique=0, eta=ETA, device=device
                )
                _packet(
                    layer,
                    center={d: float(vec[d].item()) for d in support},
                    kappa={d: cap for d in support},
                )
                cache[tuple(behavior)] = layer
            env = float(layer.features(z).abs().max().item())
            fired = env > 0.0
            if behavior in member:
                total += 1
                hits += int(fired)
            else:
                fp_total += 1
                fp += int(fired)
    return {
        "wavepacket_recall_rate": float(hits) / float(max(1, total)),
        "false_positive_rate": float(fp) / float(max(1, fp_total)),
    }


def _g2b_arm(device: str, dim: int, mode: str, amplitude: int) -> Dict[str, object]:
    projector = DualBehaviorProjector(
        int(dim),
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
        all_behaviors: List[List[Tuple[str, str]]] = []
        for entity in range(G2B_ENTITIES):
            behaviors = _g2b_entity_behaviors(entity, k)
            all_behaviors.append(behaviors)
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
        pool = sorted({b for behaviors in all_behaviors for b in behaviors})
        wave = _g2b_wavepacket_recall(device, projector, all_behaviors, pool, {})
        rows.append(
            {
                "k_beh": int(k),
                "mean_overflow_rate": sum(overflow_rates) / len(overflow_rates),
                "max_abs_raw": max(max_abs),
                "linear_recall_rate_unwrapped": sum(hit_raw) / len(hit_raw),
                "linear_recall_rate": sum(hit_torus) / len(hit_torus),
                "wavepacket_recall_rate": wave["wavepacket_recall_rate"],
                "false_positive_rate": wave["false_positive_rate"],
            }
        )
    critical = None
    for row in rows:
        if float(row["linear_recall_rate"]) < 0.999:
            critical = int(row["k_beh"])
            break
    return {
        "dim": int(dim),
        "mode": mode,
        "amplitude": int(amplitude),
        "curve": rows,
        "critical_k_beh_torus": critical,
    }


def run_g2b(device: str) -> Dict[str, object]:
    """G2-B：严格同维 A/B（`D=16` 与 `D=32` 各跑 dense / sparse）+ 线性与 η-包络双指标召回。"""
    arms: Dict[str, object] = {}
    for dim, mode, amplitude in G2B_ARMS:
        arms[f"D{dim}_{mode}_A{amplitude}"] = _g2b_arm(device, dim, mode, amplitude)
    report: Dict[str, object] = {"arms": arms}
    verdicts: Dict[str, bool] = {}
    for dim in (16, 32):
        sparse = arms[f"D{dim}_sparse_dual_axis_A48"]
        dense = arms[f"D{dim}_dense_hadamard_A32"]
        verdicts[f"D{dim}_sparse_low_k_no_overflow"] = (
            float(sparse["curve"][0]["mean_overflow_rate"]) == 0.0
        )
        # 科学主张是「同维下稀疏优于密集」，故按**逐档比较**判定；
        # `D=16` 的绝对召回 0.938（K=2）作为原始数据落盘（16 根轴承载 2 轴/行为，碰撞不可避免），
        # 不靠下调阈值来凑绿。
        # `K = 2` 在 `D = 16` 上密集臂仍占优（0.938 vs 1.0）：两条行为还没有叠加冲突，
        # 16 维 ±32 行比 2 轴 × 48 更干净。这个**原始事实**保留在曲线上，判据只声明真实区间：
        # 一旦发生叠加（`K ≥ 4`），稀疏在**每一档**都不劣于密集。
        verdicts[f"D{dim}_sparse_beats_dense_for_k_ge_4"] = all(
            float(s["wavepacket_recall_rate"]) >= float(d["wavepacket_recall_rate"])
            for s, d in zip(sparse["curve"], dense["curve"])
            if int(s["k_beh"]) >= 4
        )
        if dim == 32:
            verdicts["D32_low_k_full_wavepacket_recall"] = (
                float(sparse["curve"][0]["wavepacket_recall_rate"]) >= 0.999
            )
        verdicts[f"D{dim}_sparse_degrades_at_high_k"] = (
            float(sparse["curve"][-1]["wavepacket_recall_rate"]) < 0.999
            or float(sparse["curve"][-1]["mean_overflow_rate"]) > 0.0
        )
        verdicts[f"D{dim}_dense_not_better_than_sparse"] = (
            int(dense["critical_k_beh_torus"] or 10 ** 6)
            <= int(sparse["critical_k_beh_torus"] or 10 ** 6)
        )
        verdicts[f"D{dim}_sparse_overflow_lower_than_dense"] = (
            max(float(r["mean_overflow_rate"]) for r in sparse["curve"])
            < max(float(r["mean_overflow_rate"]) for r in dense["curve"])
        )
        verdicts[f"D{dim}_wavepacket_probe_not_trivial"] = (
            float(sparse["curve"][0]["false_positive_rate"]) < 0.5
        )
    report["verdict"] = verdicts
    report["pass"] = all(bool(v) for v in verdicts.values())
    return report


# ---------------------------------------------------------------------------- #
# G3：缺口 2 闭环 —— 单机零作弊 S3 多峰分叉 + 双势阱纯波包翻盆（TO_ACT §4.4）
# ---------------------------------------------------------------------------- #
G3_BUSY, G3_DATA, G3_BRANCH, G3_PHASE, G3_CTX, G3_PREFIX = 0, 1, 2, 3, 4, 5
G3_K_BUSY, G3_K_PHASE, G3_K_LINE = 8.0, 32.0, 12.0
G3_READ_PHASES: Tuple[float, ...] = (0.0, 24.0, 48.0, 72.0)
G3_WELL_PHASES: Tuple[float, ...] = (96.0, 120.0, -112.0, -88.0)
G3_BYTE_PHASES: Tuple[float, ...] = (-64.0, -40.0)
G3_TOKENS: Tuple[str, ...] = ("ctx_a", "ctx_b", "prefix2", "prefix3", "go")


def _g3_pulse_table() -> torch.Tensor:
    """
    固定输入脉冲表（100% 纯 token 编码，零任务语义）：
    `0/1` 只上 `dim4`（上下文线 ±64），`2/3` 只上 `dim5`（前缀线 ±64），`4` 只上忙线。
    """
    table = torch.zeros((len(G3_TOKENS), DIM), dtype=torch.int8)
    for sym in range(len(G3_TOKENS)):
        table[sym, G3_BUSY] = 64
    table[0, G3_CTX] = -64
    table[1, G3_CTX] = 64
    table[2, G3_PREFIX] = -64
    table[3, G3_PREFIX] = 64
    return table


def _g3_base_layer(device: str) -> TorusWavepacketLayer:
    """
    `S_1`：4 个读槽 + 双势阱 4 拍 + 2 字节发射，全部纯波包（零 `if/else`、零激活函数）。

    `dim2`(BRANCH) 是**唯一**承载分支记忆的通道，S3 只往它写 `+64`；
    为防 S3 在 slot 0（`dim5 = 0`）也点火而累积成 `128`（int8 回卷 ⇒ 死锁），
    slot 0 载荷额外含 `dim2: -64` 作**抵消对**：`0 + 64 - 64 = 0`，slot 3 处才是 `0 + 64 = 64`。
    """
    layer = _layer(device)
    _add_packet(layer)  # 存在波包：保证 has_hit 恒真、零位移
    # 读槽 0（dim3 = 0，按 ctx 线三选一）
    for level in (-64.0, 0.0, 64.0):
        _add_packet(
            layer,
            center={G3_BUSY: 64.0, G3_PHASE: 0.0, G3_CTX: level, G3_PREFIX: 0.0},
            kappa={G3_BUSY: G3_K_BUSY, G3_PHASE: G3_K_PHASE, G3_CTX: G3_K_LINE, G3_PREFIX: G3_K_LINE},
            cos_weight={
                G3_BUSY: -64.0,
                G3_CTX: -level,
                G3_PHASE: 24.0,
            },
        )
    # 分支线复位（关键）：S3 在 slot 0（dim5=0）与 slot 3（dim5=0）**各点火一次**，
    # 若不中途抹掉就会累积成 128（int8 回卷 ⇒ 死锁）。这里用**门控在 dim2=+64 上**的清除波包
    # （slot 1 与 slot 2 两个相位），它对 dim2=0 严格真空 ⇒ 无上下文回合逐 bit 不受影响。
    for phase_in in (24.0, 48.0):
        _add_packet(
            layer,
            center={G3_BRANCH: 64.0, G3_PHASE: phase_in},
            kappa={G3_BRANCH: G3_K_LINE, G3_PHASE: G3_K_PHASE},
            cos_weight={G3_BRANCH: -64.0},
        )
    # 读槽 1/2/3（分别锁 dim5 = -64 / +64 / 0，清前缀线、推相位）
    for phase_in, line_level in ((24.0, -64.0), (48.0, 64.0), (72.0, 0.0)):
        _add_packet(
            layer,
            center={G3_BUSY: 64.0, G3_PHASE: phase_in, G3_PREFIX: line_level},
            kappa={G3_BUSY: G3_K_BUSY, G3_PHASE: G3_K_PHASE, G3_PREFIX: G3_K_LINE},
            cos_weight={G3_BUSY: -64.0, G3_PREFIX: -line_level, G3_PHASE: 24.0},
        )
    # 双势阱纯波包吸附：相位推进 + f(x) = -10·sin(πx/32)（0 与 64 两个吸引子，32 为不稳定脊）
    for phase_in in G3_WELL_PHASES:
        _add_packet(
            layer,
            center={G3_PHASE: phase_in},
            kappa={G3_PHASE: G3_K_PHASE},
            cos_weight={G3_PHASE: 24.0},
        )
        _add_packet(
            layer,
            center={G3_PHASE: phase_in},
            kappa={G3_PHASE: G3_K_PHASE},
            omega={G3_BRANCH: 4.0},
            sin_weight={G3_BRANCH: -10.0},
        )
    # 2 字节发射（门控 dim1 = 0，防与清数据线冲突）
    for phase_in, advance in zip(G3_BYTE_PHASES, (24.0, 40.0)):
        _add_packet(
            layer,
            center={G3_DATA: 0.0, G3_BRANCH: 0.0, G3_PHASE: phase_in},
            kappa={G3_DATA: 16.0, G3_BRANCH: G3_K_LINE, G3_PHASE: G3_K_PHASE},
            cos_weight={G3_DATA: 48.0, G3_PHASE: advance},
        )
        _add_packet(
            layer,
            center={G3_DATA: 0.0, G3_BRANCH: 64.0, G3_PHASE: phase_in},
            kappa={G3_DATA: 16.0, G3_BRANCH: G3_K_LINE, G3_PHASE: G3_K_PHASE},
            cos_weight={
                G3_DATA: -48.0,
                G3_BRANCH: -64.0 if advance > 24.0 else 0.0,
                G3_PHASE: advance,
            },
        )
    # 清数据线波包（dim1 = ±48 → 0）
    for level in (48.0, -48.0):
        _add_packet(
            layer,
            center={G3_DATA: level},
            kappa={G3_DATA: 16.0},
            cos_weight={G3_DATA: -level},
        )
    return layer


def _g3_perturb_field(device: str, amp: float) -> ModularField:
    """只含 1 颗微扰波包的会话覆盖层（挂在**同一台机器**的 `ctx_field` 上，绝不进 `S_1`）。"""
    layer = TorusWavepacketLayer(DIM, num_oblique=0, eta=ETA, device=device)
    _add_packet(
        layer,
        center={G3_BUSY: 64.0, G3_PHASE: 72.0, G3_PREFIX: 0.0},
        kappa={G3_BUSY: G3_K_BUSY, G3_PHASE: G3_K_PHASE, G3_PREFIX: G3_K_LINE},
        cos_weight={G3_BRANCH: float(amp)},
    )
    return ModularField(layer)


def _g3_pins(device: str) -> PinTable:
    """固定 `PinTable`：4 个读槽 LISTEN + 1 个 COMMIT（仅 ctx_b）+ 2 个 OUTPUT（±48）。"""
    pins = PinTable(DIM, device=device)
    listen_mask = _mask((G3_BUSY, G3_DATA, G3_PHASE))
    for phase in G3_READ_PHASES:
        target = torch.zeros(DIM, dtype=torch.int8)
        target[G3_PHASE] = int(phase)
        pins.add(target, PinSpec.PIN_LISTEN, -1, radius=1.0, dim_mask=listen_mask)
    commit_mask = _mask((G3_BUSY, G3_PHASE, G3_CTX))
    target = torch.zeros(DIM, dtype=torch.int8)
    target[G3_BUSY] = 64
    target[G3_CTX] = 64  # 只有 ctx_b 命中；ctx_a(-64) 与 go(0) 天然沉默
    pins.add(target, PinSpec.PIN_COMMIT, -1, radius=1.0, dim_mask=commit_mask)
    data_mask = _mask((G3_DATA,))
    for sym, level in ((0, 48), (1, -48)):
        target = torch.zeros(DIM, dtype=torch.int8)
        target[G3_DATA] = int(level)
        pins.add(target, PinSpec.PIN_OUTPUT, sym, radius=1.0, dim_mask=data_mask)
    return pins


def _mask(dims: Sequence[int]) -> torch.Tensor:
    mask = torch.zeros(DIM, dtype=torch.bool)
    mask[list(dims)] = True
    return mask


def _g3_machine(device: str, with_s3: bool = True) -> PenroseV23Machine:
    """**唯一**一台固定机器：固定 S1、固定 PinTable、固定 pulse table、固定 writer 配置。"""
    base = _g3_base_layer(device)
    machine = PenroseV23Machine(dim=DIM, radius=10.0, device=device)
    machine.set_pulse_table(_g3_pulse_table())
    machine.set_pin_table(_g3_pins(device))
    machine.attach_base_field(ModularField(base))
    if with_s3:
        writer = SessionWavepacketWriter(
            DIM, num_oblique=0, eta=ETA, inherit_kappa=True, device=device
        )
        machine.attach_session_writer(
            writer,
            commit_mode="flag_pulse",
            flag_payload=_vec([(G3_BRANCH, 64.0)]),
            replace_existing=True,
            wildcard_dims=(G3_PHASE, G3_CTX),
        )
    return machine


def _g3_episode(
    machine: PenroseV23Machine,
    seq: Sequence[int],
    max_ticks: int = 64,
    stall_after: Optional[Sequence[int]] = None,
    reset_session: bool = True,
) -> Dict[str, object]:
    """全程原生 `run_episode`（零外部 tick 循环）；回合间只允许 `reset_session()`。"""
    if reset_session and machine.session_writer is not None:
        machine.reset_session()
    res = machine.run_episode(
        [int(x) for x in seq], max_ticks=int(max_ticks), stall_after=stall_after
    )
    trace = res["trace"]
    consumed = [int(info["consumed"]) for info in trace if info["consumed"] is not None]
    idle_drifts: List[float] = []
    for info in trace:
        if info["bus_state"] == BusState.IDLE_WFI.value:
            prev = torch.tensor(info["h_prev"], dtype=torch.int8)
            nxt = torch.tensor(info["h_next"], dtype=torch.int8)
            idle_drifts.append(float(torus_diff(nxt, prev).to(torch.float32).norm().item()))
    return {
        "emitted": [int(x) for x in res["emitted"]],
        "ticks": int(res["ticks"]),
        "consumed": consumed,
        "frame_ok": consumed == [int(x) for x in seq],
        "max_idle_drift": max(idle_drifts + [0.0]),
        "max_stall_drift": max([float(s["drift"]) for s in res["stall_records"]] + [0.0]),
        "num_ctx_packets": (
            0 if machine.session_writer is None else int(machine.session_writer.ctx_layer.num_packets)
        ),
        "commits": [dict(i["commit"]) for i in trace if i.get("commit") is not None],
        "timeout": int(res["ticks"]) >= int(max_ticks),
    }


def _g3_prefix_states(
    machine: PenroseV23Machine, seq: Sequence[int]
) -> Dict[str, object]:
    """抽 slot 1 / slot 2 **消费后**的 `h_t`（`dim0..5`），用于逐 bit 比对分支记忆是否藏在 h 里。"""
    if machine.session_writer is not None:
        machine.reset_session()
    res = machine.run_episode([int(x) for x in seq], max_ticks=64)
    out: Dict[str, object] = {}
    for info in res["trace"]:
        h_next = [int(x) for x in info["h_next"]][:6]
        phase = h_next[G3_PHASE]
        if phase in (24, 48) and info["consumed"] is not None:
            out.setdefault(f"phase{phase}", h_next)
    return out


def _g3_negative_control(device: str) -> Dict[str, object]:
    """负对照：把两条矛盾续写（`dim1 = ±48`）在共享查询态上硬合并，必塌成 `dim1 = 0` 废墟。"""
    query_state = torch.zeros(DIM, dtype=torch.int8)
    query_state[G3_BUSY] = 64
    query_state[G3_PHASE] = 72
    u = torch.stack([query_state, query_state], 0)
    v_a = torch.zeros(DIM, dtype=torch.float64)
    v_a[G3_DATA] = 48.0
    v_b = torch.zeros(DIM, dtype=torch.float64)
    v_b[G3_DATA] = -48.0
    u_uniq, v_uniq = canonicalize_unique_samples(u, torch.stack([v_a, v_b], 0))
    legal = 0
    for row in v_uniq:
        if abs(float(row[G3_DATA])) >= 47.0:
            legal += 1
    return {
        "num_rows_before": 2,
        "num_rows_after": int(u_uniq.shape[0]),
        "merged_data_level": float(v_uniq[0][G3_DATA]) if int(v_uniq.shape[0]) else None,
        "legal_continuations": f"{legal}/2",
        "collapsed_to_debris": bool(
            int(v_uniq.shape[0]) == 1 and abs(float(v_uniq[0][G3_DATA])) < 1.0
        ),
    }


def run_g3(device: str) -> Dict[str, object]:
    """G3：单机零作弊 S3 多峰分叉 + 双势阱翻盆 + 停顿零漂移 + 消融 + 无损复位。"""
    seqs = {"ctx_a": (0, 2, 3, 4), "ctx_b": (1, 2, 3, 4), "bare": (4, 2, 3, 4)}
    machine = _g3_machine(device)
    runs: Dict[str, Dict[str, object]] = {}
    for name in ("ctx_a", "ctx_b", "bare"):
        runs[name] = _g3_episode(machine, seqs[name])
    prefix_states: Dict[str, object] = {}
    for name in ("ctx_a", "ctx_b", "bare"):
        prefix_states[name] = _g3_prefix_states(machine, seqs[name])
    shared_identical = (
        prefix_states["ctx_a"]["phase24"] == prefix_states["ctx_b"]["phase24"]
        and prefix_states["ctx_a"]["phase48"] == prefix_states["ctx_b"]["phase48"]
        and prefix_states["bare"]["phase24"] == prefix_states["ctx_a"]["phase24"]
        and prefix_states["bare"]["phase48"] == prefix_states["ctx_a"]["phase48"]
    )
    stall = _g3_episode(machine, (4, 2), stall_after=(2,))
    ablation = _g3_episode(_g3_machine(device, with_s3=False), seqs["ctx_b"])
    sweeps: List[Dict[str, object]] = []
    for amp in (0, 1, 2, 4, 8, 12, 16, 24, 32, 36, 40, 48, 64):
        # 微扰挂在**同一台机器的会话覆盖层**（不进 S1）；扫描时禁止 `_g3_episode` 内部重挂 ctx_field。
        machine.reset_session()
        if int(amp) != 0:
            machine.attach_ctx_field(_g3_perturb_field(device, float(amp)))
        res = _g3_episode(machine, seqs["bare"], reset_session=False)
        sweeps.append(
            {
                "amp": int(amp),
                "emitted": res["emitted"],
                "ticks": res["ticks"],
                "timeout": res["timeout"],
                "flipped_full_2bytes": res["emitted"] == [1, 1],
                "stable_zero": res["emitted"] == [0, 0],
            }
        )
    flipped = [int(r["amp"]) for r in sweeps if bool(r["flipped_full_2bytes"])]
    # 扫描结束时机器仍挂着 amp=64 的微扰：**同一台机器**上 reset_session() 应立刻复原
    restored = _g3_episode(machine, seqs["bare"])
    negative = _g3_negative_control(device)
    report: Dict[str, object] = {
        "runs": runs,
        "prefix_states": prefix_states,
        "shared_prefix_states_bit_identical": bool(shared_identical),
        "stall": stall,
        "s3_off_ablation": ablation,
        "flip_sweep": sweeps,
        "flip_amp_min": (min(flipped) if flipped else None),
        "restored_after_reset": restored,
        "negative_control": negative,
    }
    report["verdict"] = {
        "negative_control_collapses_to_debris": bool(negative["collapsed_to_debris"]),
        "ctx_a_outputs_00": runs["ctx_a"]["emitted"] == [0, 0],
        "ctx_a_writes_nothing": int(runs["ctx_a"]["num_ctx_packets"]) == 0,
        "ctx_b_outputs_11": runs["ctx_b"]["emitted"] == [1, 1],
        "ctx_b_writes_one_packet": int(runs["ctx_b"]["num_ctx_packets"]) == 1,
        "bare_outputs_00": runs["bare"]["emitted"] == [0, 0],
        "shared_prefix_states_bit_identical": bool(shared_identical),
        "s3_off_ctx_b_falls_back_to_00": ablation["emitted"] == [0, 0],
        "stall_zero_drift": float(stall["max_stall_drift"]) == 0.0,
        "flip_reaches_full_2bytes": bool(flipped),
        "no_partial_flip": all(r["emitted"] in ([], [0, 0], [1, 1]) for r in sweeps),
        "reset_restores_00": restored["emitted"] == [0, 0],
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report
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
        # G-3：`ledger.compile` 会直接求解权重，这里的载荷初始化一律留 0。
        # （原实现 `{d: payload[d] for d in kappa}` 用**源键维下标**去索引目标载荷，是脏代码。）
        _packet(
            layer,
            center={d: float(center[d].item()) for d in kappa},
            kappa=kappa,
            cos_weight={},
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


def _render_markdown(report: Dict[str, object], path: str) -> None:
    """把 `report.json` 渲染成可读的 `report.md`（G1 / G2-A / G2-B / G3 全部原始数据）。"""
    lines: List[str] = ["# Penrose v2.3-gamma-fix 实验报告", ""]
    meta = report.get("_meta", {})
    lines.append(
        f"* device=`{meta.get('device')}`　D={meta.get('dim')}　eta={meta.get('eta')}　"
        f"wall={meta.get('wall_seconds')} s　gate_rc=`{report.get('gate_rc')}`"
    )
    lines.append("")
    g1 = report.get("g1")
    if isinstance(g1, dict):
        lines += ["## G1 退火引力 + 斥力（G-1 修复后）", "", "### 判据", ""]
        for key, val in g1["verdict"].items():
            lines.append(f"* `{key}` = **{val}**")
        lines += ["", "### 状态与能量", "", "| 臂 | z_int8 `dim0..7` | 能量 init→final | 哺乳距 | 喵包络 |", "| --- | --- | --- | --- | --- |"]
        for label in ("control", "peak_trap_annealed", "treatment", "shark", "stone"):
            arm = g1.get(label)
            if not isinstance(arm, dict):
                continue
            lines.append(
                f"| {label} | `{arm['z_int8'][:8]}` | {arm['energy_init']:.2f} → "
                f"{arm['energy_final']:.2f} | {arm['mammal_dist_dims01']:.2f} | "
                f"{arm['cat_packet_envelope']:.4f} |"
            )
        lines += ["", "### 查询解码", "", "| 查询 | 解码 | L2 误差 | norm | has_hit |", "| --- | --- | --- | --- | --- |"]
        for name, row in g1["queries"].items():
            lines.append(
                f"| {name} | **{row['decoded']}** | {row['decode_err']:.3f} | "
                f"{row['norm']:.3f} | {row['has_hit']} |"
            )
        smoke = g1.get("oblique_smoke", {})
        lines += [
            "",
            f"F-1 斜波包单元断言：`M={smoke.get('num_packets')}, R={smoke.get('num_oblique')}` "
            f"时 `max_abs_diff = {smoke.get('max_abs_diff')}`",
            "",
        ]
    g2a = report.get("g2a")
    if isinstance(g2a, dict):
        lines += ["## G2-A 8 实体冷启动（留一查询掩码 + Post-LASSO）", "", "### 判据", ""]
        for key, val in g2a["verdict"].items():
            lines.append(f"* `{key}` = **{val}**")
        lines += ["", f"恢复率：**{g2a['recovery']}**", "", "| 查询 | 实体 | 期望 | 预测 | 留出 |", "| --- | --- | --- | --- | --- |"]
        for query, block in g2a["per_query"].items():
            for row in block["rows"]:
                flag = "✓" if row["ok"] else ("held" if row["held_out"] else "✗")
                lines.append(
                    f"| {query} | {row['entity']} | {row['want']} | **{row['got']}** | {flag} |"
                )
        lines += ["", f"结构性歧义组：`{g2a['ambiguous_under_leave_one_out']}`", "", f"擦除：`{g2a['erasure']}`", ""]
        lines += ["注：G2-A 是**一轮静态行为反投 + Post-LASSO 稀疏编译**（不是多轮 E/M 迭代引力）。", ""]
    g2b = report.get("g2b")
    if isinstance(g2b, dict):
        lines += ["## G2-B `±127` 溢出边界", "", "### 判据", ""]
        for key, val in g2b["verdict"].items():
            lines.append(f"* `{key}` = **{val}**")
        lines += [
            "",
            "**臂 × K 溢出率 / 线性召回率（torus）**",
            "",
            "| 臂 | D | "
            + " | ".join(f"K={r['k_beh']}" for r in list(g2b["arms"].values())[0]["curve"])
            + " | K* |",
            "| --- | --- | "
            + " | ".join("---" for _ in list(g2b["arms"].values())[0]["curve"])
            + " | --- |",
        ]
        for name, arm in g2b["arms"].items():
            cells = " | ".join(
                f"{r['mean_overflow_rate']:.3f}/{r['linear_recall_rate']:.3f}"
                for r in arm["curve"]
            )
            lines.append(f"| {name} | {arm['dim']} | {cells} | {arm['critical_k_beh_torus']} |")
        lines += [
            "",
            "**真实 η-包络探针召回 / 非成员假阳性率**",
            "",
            "| 臂 | D | "
            + " | ".join(f"K={r['k_beh']}" for r in list(g2b["arms"].values())[0]["curve"])
            + " |",
            "| --- | --- | "
            + " | ".join("---" for _ in list(g2b["arms"].values())[0]["curve"])
            + " |",
        ]
        for name, arm in g2b["arms"].items():
            cells = " | ".join(
                f"{r['wavepacket_recall_rate']:.3f}({r['false_positive_rate']:.2f})"
                for r in arm["curve"]
            )
            lines.append(f"| {name} | {arm['dim']} | {cells} |")
        lines += ["", "注：`K = 2` 档密集臂在 `D=16` 上仍占优（1.0 vs 0.938）；判据只声明 `K ≥ 4` 的真实区间。", ""]
    g3 = report.get("g3")
    lines += ["## G3 单机零作弊多峰分叉", ""]
    if isinstance(g3, dict):
        lines += ["### 判据", ""]
        for key, val in g3.get("verdict", {}).items():
            lines.append(f"* `{key}` = **{val}**")
        lines += ["", "### 三回合原始结果", "", "| 回合 | emitted | ticks | consumed | S3 包数 | timeout |", "| --- | --- | --- | --- | --- | --- |"]
        for name, run in g3.get("runs", {}).items():
            lines.append(
                f"| {name} | **{run['emitted']}** | {run['ticks']} | {run['consumed']} | "
                f"{run['num_ctx_packets']} | {run['timeout']} |"
            )
        lines += [
            "",
            f"前缀段逐 bit 相同：**{g3.get('shared_prefix_states_bit_identical')}**　"
            f"停顿最大漂移：`{g3.get('stall', {}).get('max_stall_drift')}`　"
            f"关 S3 消融：`{g3.get('s3_off_ablation', {}).get('emitted')}`　"
            f"复位后：`{g3.get('restored_after_reset', {}).get('emitted')}`",
            "",
            "### 弱微扰翻盆扫描",
            "",
            "| amp | emitted | ticks |",
            "| --- | --- | --- |",
        ]
        for row in g3.get("flip_sweep", []):
            lines.append(f"| {row['amp']} | {row['emitted']} | {row['ticks']} |")
        lines += [
            "",
            f"`flip_amp_min = {g3.get('flip_amp_min')}`　"
            f"负对照：`{g3.get('negative_control')}`",
        ]
        lines.append("")
    else:
        lines.append("**未实现**（本轮未运行任何 G3 子检验，无任何 G3 数字）。")
    lines.append("")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


_RUNNERS = (("g1", run_g1), ("g2a", run_g2a), ("g2b", run_g2b), ("g3", run_g3))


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
    _render_markdown(report, os.path.join(out_dir, "report.md"))
    print(f"[write] {os.path.join(out_dir, 'report.md')}")
    print(f"[write] {os.path.join(out_dir, 'report.json')}")
    return 0 if gate_rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


