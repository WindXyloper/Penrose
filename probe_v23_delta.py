#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.3-delta（M1）验证驱动
================================

三组实验（全部**零手工波包 / 零人工分维 / 零频次 / 零外验过滤**）：

* **M1-1** 统一自组织世界流形 `Φ_world`（唯一一张波包层）+ 冷启动狼/石头 + 100× 乱序审计；
* **M1-2** 版本化 `S1 ⊕ S2 ⊕ S_hoax` 半格 + 零标签孤岛审计 + 无损辟谣/级联孤儿报警；
* **M1-3** 路线 1 无过滤 `S_3` + 零手工 `S_1` 的「小明很饥饿」四幕会话。

用法：
    python probe_v23_delta.py --device cpu --out-dir workspace/experiment_log/v23_delta
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from penrose_v2.v23_field_ops import TwoLevelKnowledgeLedger
from penrose_v2.v23_m1_ops import (
    Route1SessionEngine,
    SelfOrganizingWorldManifold,
    UnifiedWorldCodec,
    VersionedKnowledgeGraph,
)
from penrose_v2.wavepacket_layer import canonicalize_unique_samples

# ---------------------------------------------------------------------------- #
# 语料（纯原始事实，零手工波包 / 零人工分维）
# ---------------------------------------------------------------------------- #
BIO_QUERIES = ("外表", "体温", "繁殖", "饮食", "运动", "专项", "叫声")
BIO_TABLE: Dict[str, Tuple[str, ...]] = {
    "猫": ("有毛", "温血", "胎生", "喝奶", "跑", "捕鼠", "喵"),
    "兔": ("有毛", "温血", "胎生", "喝奶", "跑", "吃草", "咕咕"),
    "牛": ("有毛", "温血", "胎生", "喝奶", "跑", "吃草", "哞"),
    "狗": ("有毛", "温血", "胎生", "HELD_OUT", "跑", "守门", "汪"),
    "鱼": ("有鳞", "冷血", "卵生", "浮游", "游", "群游", "无声"),
    "鲨": ("有鳞", "冷血", "卵生", "浮游", "游", "捕猎", "无声"),
    "鸟": ("有羽", "温血", "卵生", "虫子", "飞", "啄木", "啾"),
    "猫头鹰": ("有羽", "温血", "卵生", "虫子", "HELD_OUT", "捕鼠", "咕"),
}
BIO_HELD_OUT: Dict[str, str] = {"狗": "饮食", "猫头鹰": "运动"}

ASTRO_FACTS: Tuple[Tuple[str, str, str], ...] = (
    ("太阳", "类型", "恒星"),
    ("太阳", "轨道", "银河系"),
    ("太阳", "发光", "自发光"),
    ("地球", "类型", "行星"),
    ("地球", "轨道", "太阳"),
    ("地球", "发光", "反光"),
    ("月球", "类型", "卫星"),
    ("月球", "轨道", "地球"),
    ("月球", "发光", "反光"),
    ("火星", "类型", "行星"),
    ("火星", "轨道", "太阳"),
    ("火星", "发光", "反光"),
)

HOAX_ISLAND: Tuple[Tuple[str, str, str], ...] = (
    ("假沙皇卡申", "称号", "卡申一世"),
    ("假沙皇卡申", "年代", "伪1450"),
    ("假沙皇卡申", "都城", "伪银城"),
)
HOAX_VOTE: Tuple[str, str, str] = ("狗", "饮食", "浮游")
DERIVED_FACTS: Tuple[Tuple[str, str, str], ...] = (
    ("古籍X", "称号", "卡申一世"),
    ("古籍X", "年代", "伪1450"),
    ("古籍X", "献给谁", "卡申一世"),
)
DEBUNK_FACTS: Tuple[Tuple[str, str, str], ...] = (("假沙皇卡申", "史实状态", "维基虚构"),)

# M1-3 底座 S1（5 个世界/结构概念 × 4 个查询，零手工波包）
S1_TABLE: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "饥饿": (("饮食需求", "想吃面包"), ("精力状态", "不精力充沛"), ("情绪", "焦躁"), ("行动倾向", "找食物")),
    "饱足": (("饮食需求", "不想吃面包"), ("精力状态", "精力充沛"), ("情绪", "平静"), ("行动倾向", "散步")),
    "疲惫": (("饮食需求", "不想吃面包"), ("精力状态", "不精力充沛"), ("情绪", "困倦"), ("行动倾向", "想睡觉")),
    "兴奋": (("饮食需求", "不想吃面包"), ("精力状态", "精力充沛"), ("情绪", "高昂"), ("行动倾向", "想奔跑")),
    "{": (("结构闭合", "}"), ("语法类型", "JSON对象")),
}
S1_OOV = ("小明", "小红", "嗯", "啊", "很", "，", "}")
ACT1 = ["{", "嗯", "小明", "很", "饥饿", "啊", "}"]
ACT2 = ["嗯", "小明", "很", "饥饿", "，", "小红", "很", "疲惫", "啊"]


def bio_facts() -> List[Tuple[str, str, str]]:
    facts: List[Tuple[str, str, str]] = []
    for entity, values in BIO_TABLE.items():
        for query, answer in zip(BIO_QUERIES, values):
            if answer == "HELD_OUT":
                continue
            facts.append((entity, query, answer))
    return facts


def s1_facts() -> List[Tuple[str, str, str]]:
    facts: List[Tuple[str, str, str]] = []
    for concept, rows in S1_TABLE.items():
        for query, answer in rows:
            facts.append((concept, query, answer))
    return facts


def answers_by_query(facts: Sequence[Tuple[str, str, str]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for (_e, q, y) in facts:
        out.setdefault(q, []).append(y)
    return {k: sorted(set(v)) for k, v in out.items()}


def query_all(
    manifold: SelfOrganizingWorldManifold,
    entity: str,
    queries: Sequence[str],
    answers: Dict[str, List[str]],
    coords: Optional[Dict[str, torch.Tensor]] = None,
    field=None,
) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for query in queries:
        rec = manifold.predict(entity, query, coords, field, answers.get(query, ()))
        out[query] = {
            "decoded": rec["decoded"],
            "err": float(rec["err"]),
            "norm": float(rec["norm"]),
            "is_vacuum": bool(rec["is_vacuum"]),
        }
    return out


def query_z(
    manifold: SelfOrganizingWorldManifold,
    z_int8: torch.Tensor,
    queries: Sequence[str],
    answers: Dict[str, List[str]],
) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for query in queries:
        rec = manifold.decode_at(z_int8, query, answers.get(query, ()))
        out[query] = {
            "decoded": rec["decoded"],
            "err": float(rec["err"]),
            "norm": float(rec["norm"]),
            "is_vacuum": bool(rec["is_vacuum"]),
        }
    return out


def self_less_refit(
    codec: UnifiedWorldCodec,
    device: str,
    facts: Sequence[Tuple[str, str, str]],
    rounds: int = 2,
) -> SelfOrganizingWorldManifold:
    """独立重训一台流形（100× 审计与追加事实检验共用同一口径）。"""
    manifold = SelfOrganizingWorldManifold(codec=codec, device=device)
    manifold.fit(facts, rounds=rounds)
    return manifold


# ---------------------------------------------------------------------------- #
# M1-1：统一自组织世界流形
# ---------------------------------------------------------------------------- #
def run_m1_1(device: str) -> Dict[str, object]:
    facts = bio_facts()
    answers = answers_by_query(facts)
    codec = UnifiedWorldCodec(device=device)
    manifold = SelfOrganizingWorldManifold(codec=codec, device=device)
    manifold.fit(facts, rounds=2)
    rounds = [
        {
            "round": int(entry["round"]),
            "compile": entry["compile"],
            "recovery_exact": int(entry["recovery"]["exact"]),
            "recovery_total": int(entry["recovery"]["total"]),
            "em": entry.get("em"),
        }
        for entry in manifold.round_log
    ]
    last = manifold.round_log[-1]["recovery"]
    misses = [r for r in last["records"] if not r["ok"]]
    fingerprint_before = manifold.field_fingerprint()

    held_out = {
        "dog_diet": manifold.predict("狗", "饮食", candidates=answers["饮食"]),
        "owl_motion": manifold.predict("猫头鹰", "运动", candidates=answers["运动"]),
    }
    cross = {
        "cat_motion": manifold.predict("猫", "运动", candidates=answers["运动"]),
        "owl_diet": manifold.predict("猫头鹰", "饮食", candidates=answers["饮食"]),
        "fish_diet": manifold.predict("鱼", "饮食", candidates=answers["饮食"]),
        "shark_diet": manifold.predict("鲨", "饮食", candidates=answers["饮食"]),
    }

    wolf_obs = [("狼", "外表", "有毛"), ("狼", "体温", "温血"), ("狼", "叫声", "嚎")]
    wolf_queries = ("饮食", "繁殖", "叫声")
    wolf_off = manifold.relax_cold_entity(
        wolf_obs, "狼", anneal=False, known_answers_by_query=answers
    )
    wolf_on = manifold.relax_cold_entity(
        wolf_obs, "狼", anneal=True, known_answers_by_query=answers
    )
    wolf_off_q = query_z(manifold, wolf_off["z_int8"], wolf_queries, answers)
    wolf_on_q = query_z(manifold, wolf_on["z_int8"], wolf_queries, answers)
    wolf_off_raw_q = query_z(manifold, wolf_off["z_relaxed_raw"], wolf_queries, answers)
    wolf_on_raw_q = query_z(manifold, wolf_on["z_relaxed_raw"], wolf_queries, answers)
    fingerprint_after = manifold.field_fingerprint()

    stone_obs = [("石头", "外表", "坚硬"), ("石头", "体温", "常温")]
    stone = manifold.relax_cold_entity(
        stone_obs, "石头", anneal=True, known_answers_by_query=answers
    )
    stone_q = query_z(manifold, stone["z_int8"], ("饮食",), answers)
    stone_raw_q = query_z(manifold, stone["z_relaxed_raw"], ("饮食",), answers)


    # 追加 1 条狼叫声事实后重训（零遗忘检验）
    appended = self_less_refit(codec, device, list(facts) + wolf_obs)
    append_answers = answers_by_query(list(facts) + wolf_obs)
    append_checks = {
        "cat_voice": appended.predict("猫", "叫声", candidates=append_answers["叫声"]),
        "dog_voice": appended.predict("狗", "叫声", candidates=append_answers["叫声"]),
        "wolf_voice": appended.predict("狼", "叫声", candidates=append_answers["叫声"]),
    }
    append_recovery = appended.round_log[-1]["recovery"]

    # 100× 复制 + 倒序：完整管道重跑（含 E/M 轮次）
    shuffled = list(reversed(list(facts) * 100))
    replica = self_less_refit(codec, device, shuffled)
    replica_fp = replica.field_fingerprint()
    replica_last = replica.round_log[-1]["recovery"]
    mismatches: List[Dict[str, object]] = []
    for base, dup in zip(last["records"], replica_last["records"]):
        same = (
            base["entity"] == dup["entity"]
            and base["query"] == dup["query"]
            and base["decoded"] == dup["decoded"]
            and abs(float(base["err"]) - float(dup["err"])) <= 1e-12
        )
        if not same:
            mismatches.append({"base": base, "replica": dup})

    def attribution(res: Dict[str, object]) -> float:
        return float(1.0 - float(res["energy_final"]) / max(1e-12, float(res["energy_init"])))

    em_rounds = [entry for entry in manifold.round_log if entry.get("em")]
    monotone = bool(
        all(
            float(entry["em"]["mean_energy_after"])  # type: ignore[index]
            <= float(entry["em"]["mean_energy_before"]) + 1e-9  # type: ignore[index]
            for entry in em_rounds
        )
    )

    verdict = {
        "unified_single_field": bool(
            manifold.field is not None
            and manifold.ledger is not None
            and manifold.field is manifold.ledger.compiled_layer
        ),
        "em_monotone_energy_non_increasing": bool(monotone),
        "training_recovery_100pct": bool(int(last["exact"]) == int(last["total"])),
        "heldout_dog_diet_milk": bool(held_out["dog_diet"]["decoded"] == "喝奶"),
        "heldout_owl_motion_fly": bool(held_out["owl_motion"]["decoded"] == "飞"),
        "cross_property_zero_crosstalk": bool(
            cross["cat_motion"]["decoded"] != "飞"
            and cross["owl_diet"]["decoded"] != "喝奶"
            and cross["fish_diet"]["decoded"] != "喝奶"
            and cross["shark_diet"]["decoded"] != "喝奶"
        ),
        "cold_wolf_anneal_off_fails_vacuum_trap": bool(
            float(wolf_off["displacement_norm"]) == 0.0
            and not bool(wolf_off["attributed"])
            and wolf_off_q["饮食"]["decoded"] != "喝奶"
        ),
        "cold_wolf_anneal_on_attributed": bool(
            int(wolf_on["explained_obs_count"]) >= 2
            and bool(wolf_on["attributed"])
            and wolf_on_q["饮食"]["decoded"] == "喝奶"
            and wolf_on_q["繁殖"]["decoded"] == "胎生"
            and bool(wolf_on_q["叫声"]["is_vacuum"])
        ),
        "cold_wolf_not_cat_or_dog_voice": bool(wolf_on_q["叫声"]["decoded"] not in ("喵", "汪")),
        "cold_wolf_zero_shot_diet_milk": bool(wolf_on_q["饮食"]["decoded"] == "喝奶"),
        "cold_wolf_zero_shot_repro_viviparous": bool(wolf_on_q["繁殖"]["decoded"] == "胎生"),
        "append_wolf_voice_zero_forgetting": bool(
            append_checks["cat_voice"]["decoded"] == "喵"
            and append_checks["dog_voice"]["decoded"] == "汪"
            and append_checks["wolf_voice"]["decoded"] == "嚎"
        ),
        "cold_stone_rejected_strict_vacuum": bool(
            int(stone["explained_obs_count"]) == 0
            and not bool(stone["attributed"])
            and bool(stone_q["饮食"]["is_vacuum"])
            and float(stone_q["饮食"]["norm"]) == 0.0
        ),
        "order_100x_bitwise_invariant": bool(
            len(mismatches) == 0
            and replica_fp["weight_hash"] == fingerprint_before["weight_hash"]
        ),
    }

    return {
        "num_facts": int(len(facts)),
        "rounds": rounds,
        "misses": misses,
        "single_field_packets": int(fingerprint_before["num_packets"]),
        "field_fingerprint_before_cold": fingerprint_before,
        "field_fingerprint_after_cold": fingerprint_after,
        "field_frozen_during_cold": bool(
            fingerprint_before["weight_hash"] == fingerprint_after["weight_hash"]
            and fingerprint_before["center_hash"] == fingerprint_after["center_hash"]
        ),
        "held_out": held_out,
        "cross_property": cross,
        "cold_wolf_anneal_off": {
            "energy_init": float(wolf_off["energy_init"]),
            "energy_final": float(wolf_off["energy_final"]),
            "displacement_norm": float(wolf_off["displacement_norm"]),
            "cold_init_exact_vacuum": bool(wolf_off["cold_init_exact_vacuum"]),
            "z_init_vacuum_margin": float(wolf_off["z_init_vacuum_margin"]),
            "attribution_ratio": attribution(wolf_off),
            "attributed": bool(wolf_off["attributed"]),
            "explained_obs_count": int(wolf_off["explained_obs_count"]),
            "num_obs": int(wolf_off["num_obs"]),
            "explained_details": wolf_off["explained_details"],
            "queries": wolf_off_q,
            "queries_at_relaxed_raw": wolf_off_raw_q,
        },
        "cold_wolf_anneal_on": {
            "energy_init": float(wolf_on["energy_init"]),
            "energy_final": float(wolf_on["energy_final"]),
            "displacement_norm": float(wolf_on["displacement_norm"]),
            "cold_init_exact_vacuum": bool(wolf_on["cold_init_exact_vacuum"]),
            "z_init_vacuum_margin": float(wolf_on["z_init_vacuum_margin"]),
            "attribution_ratio": attribution(wolf_on),
            "attributed": bool(wolf_on["attributed"]),
            "explained_obs_count": int(wolf_on["explained_obs_count"]),
            "num_obs": int(wolf_on["num_obs"]),
            "explained_details": wolf_on["explained_details"],
            "queries": wolf_on_q,
            "queries_at_relaxed_raw": wolf_on_raw_q,
        },
        "cold_stone": {
            "energy_init": float(stone["energy_init"]),
            "energy_final": float(stone["energy_final"]),
            "displacement_norm": float(stone["displacement_norm"]),
            "cold_init_exact_vacuum": bool(stone["cold_init_exact_vacuum"]),
            "z_init_vacuum_margin": float(stone["z_init_vacuum_margin"]),
            "attribution_ratio": attribution(stone),
            "attributed": bool(stone["attributed"]),
            "explained_obs_count": int(stone["explained_obs_count"]),
            "num_obs": int(stone["num_obs"]),
            "explained_details": stone["explained_details"],
            "queries": stone_q,
            "queries_at_relaxed_raw": stone_raw_q,
        },

        "append_wolf_voice": {
            "checks": append_checks,
            "recovery_exact": int(append_recovery["exact"]),
            "recovery_total": int(append_recovery["total"]),
        },
        "order_100x": {
            "num_input_facts": int(len(shuffled)),
            "recovery_exact": int(replica_last["exact"]),
            "recovery_total": int(replica_last["total"]),
            "weight_hash_equal": bool(
                replica_fp["weight_hash"] == fingerprint_before["weight_hash"]
            ),
            "num_prediction_mismatches": int(len(mismatches)),
            "prediction_mismatches": mismatches[:5],
        },
        "verdict": verdict,
        "pass": bool(all(bool(v) for v in verdict.values())),
    }


# ---------------------------------------------------------------------------- #
# M1-2：版本化知识半格 + 假沙皇孤岛 + 无损辟谣
# ---------------------------------------------------------------------------- #
def _field_equal(a, b) -> bool:
    return bool(
        int(a.num_packets) == int(b.num_packets)
        and torch.equal(a.centers, b.centers)
        and torch.equal(a.kappa_axis, b.kappa_axis)
        and torch.equal(a.weights, b.weights)
    )


def _delta_at(manifold: SelfOrganizingWorldManifold, field, entity: str, query: str) -> torch.Tensor:
    from penrose_v2.torus_math import torus_add as _torus_add

    u = _torus_add(
        manifold.entity_coords[entity].to(torch.int8),
        manifold.codec.query_pulse_int(query),
    )
    return field.forward(u).reshape(-1)


def run_m1_2(device: str) -> Dict[str, object]:
    facts = bio_facts()
    codec = UnifiedWorldCodec(device=device)
    manifold = SelfOrganizingWorldManifold(codec=codec, device=device)
    manifold.fit(facts, rounds=2)
    extra = list(ASTRO_FACTS) + list(HOAX_ISLAND) + list(DERIVED_FACTS) + [HOAX_VOTE]
    manifold.entity_coords.update(manifold.initial_coords(extra))

    # ---- 交换律：S1 ⊕ S2 vs S2 ⊕ S1
    g_ab = VersionedKnowledgeGraph(manifold)
    g_ab.commit_module("S1_bio", facts, manifold.entity_coords, split_entities=True)
    g_ab.commit_module("S2_astro", ASTRO_FACTS, manifold.entity_coords)
    field_ab, diag_ab = g_ab.compile()
    g_ba = VersionedKnowledgeGraph(manifold)
    g_ba.commit_module("S2_astro", ASTRO_FACTS, manifold.entity_coords)
    g_ba.commit_module("S1_bio", facts, manifold.entity_coords, split_entities=True)
    field_ba, _diag_ba = g_ba.compile()
    commutative = _field_equal(field_ab, field_ba)

    # ---- 卸载 S2 后 S1 逐 bit 复原（比较映射，而非原子表：原子表按设计保留、
    #      仅由稀疏凸把失效原子的权范数压到 0.0）
    g_s1 = VersionedKnowledgeGraph(manifold)
    g_s1.commit_module("S1_bio", facts, manifold.entity_coords, split_entities=True)
    field_s1, diag_s1 = g_s1.compile()
    baseline_preds = {
        f"{e}|{q}": _delta_at(manifold, field_s1, e, q) for (e, q, _y) in facts
    }
    s2_keys = sorted(g_ab.chunks["S2_astro"]["atom_keys"]) if "S2_astro" in g_ab.chunks else []
    g_ab.revert_module("S2_astro")
    field_ab_unloaded, diag_unloaded = g_ab.compile()
    unload_mismatch = 0
    for key, base in baseline_preds.items():
        entity, query = key.split("|")
        if not torch.equal(base, _delta_at(manifold, field_ab_unloaded, entity, query)):
            unload_mismatch += 1
    from penrose_v2.v23_field_ops import hashlib_key

    s1_norm_by_tag = dict(
        zip(list(diag_unloaded.get("atom_tags", [])), list(diag_unloaded.get("atom_norms_exact", [])))
    )
    s2_norms = [float(s1_norm_by_tag.get(hashlib_key(k), float("nan"))) for k in s2_keys]
    unload_equal = bool(unload_mismatch == 0 and all(n == 0.0 for n in s2_norms))


    # ---- 100× 刷票幂等（孤岛层与刷票层分开提交：孤岛原子必须精确凋亡，
    #      刷票层与真实 狗 事实共享子空间，其复用与否单独记账）
    votes100 = [HOAX_VOTE] * 100
    g_many = VersionedKnowledgeGraph(manifold)
    g_many.commit_module("S1_bio", facts, manifold.entity_coords, split_entities=True)
    g_many.commit_module("S2_astro", ASTRO_FACTS, manifold.entity_coords)
    g_many.commit_module("S_hoax", list(HOAX_ISLAND), manifold.entity_coords)
    g_many.commit_module("S_hoax_vote", votes100, manifold.entity_coords)
    field_many, _ = g_many.compile()
    g_one = VersionedKnowledgeGraph(manifold)
    g_one.commit_module("S1_bio", facts, manifold.entity_coords, split_entities=True)
    g_one.commit_module("S2_astro", ASTRO_FACTS, manifold.entity_coords)
    g_one.commit_module("S_hoax", list(HOAX_ISLAND), manifold.entity_coords)
    g_one.commit_module("S_hoax_vote", [HOAX_VOTE], manifold.entity_coords)
    field_one, _ = g_one.compile()
    vote_idempotent = _field_equal(field_many, field_one)
    vote_constraints = int(g_one.ledger.chunks["S_hoax_vote"][0].shape[0])


    # ---- 假事实 vs 真事实的残差能量（冻结**主世界**场，松弛 z(狗)）
    #      主世界 = S1_bio ⊕ S2_astro ⊕ S_derived（**不含**正在被审计的假信息包），
    #      与 `audit_modules_coherence` 的 `_compile_excluding` 同一口径：
    #      「这条伪事实能不能被主世界吸收」必须拿整张主世界场来问，而不是某单一模块的切片。
    g_world = VersionedKnowledgeGraph(manifold)
    g_world.commit_module("S1_bio", facts, manifold.entity_coords, split_entities=True)
    g_world.commit_module("S2_astro", ASTRO_FACTS, manifold.entity_coords)
    g_world.commit_module("S_derived", DERIVED_FACTS, manifold.entity_coords)
    field_world, _ = g_world.compile()
    dog_rows = [(q, y) for (e, q, y) in facts if e == "狗"]
    pulses_true = torch.stack([codec.query_pulse(q) for (q, _y) in dog_rows], dim=0)
    targets_true = torch.stack([codec.answer_vector(q, y) for (q, y) in dog_rows], dim=0)
    relax_res = manifold.relaxer.relax_entity(
        field_world,
        manifold.entity_coords["狗"].to(torch.float64),
        torch.cat([pulses_true, codec.query_pulse(HOAX_VOTE[1]).reshape(1, -1)], dim=0),
        torch.cat([targets_true, codec.answer_vector(HOAX_VOTE[1], HOAX_VOTE[2]).reshape(1, -1)], dim=0),
        anneal=True,
        reg_stay=0.0,
    )
    per_query = [float(x) for x in relax_res["per_query_errors"]]
    true_mean = float(sum(per_query[:-1]) / max(1, len(per_query) - 1))
    hoax_energy = float(per_query[-1])

    # ---- 零标签三分类审计（外部支撑 / 模块内自洽 / 模块内留一矛盾能量）
    audit_real = g_many.audit_modules_coherence(["S1_bio::兔"], with_contradiction=False)
    audit_astro = g_many.audit_modules_coherence(["S2_astro"])
    audit_hoax_bundle = g_many.audit_modules_coherence(["S_hoax", "S_hoax_vote"])


    # ---- 派生模块（依赖假前提）：辟谣前场强
    g_many.commit_module("S_derived", DERIVED_FACTS, manifold.entity_coords)
    field_full, _ = g_many.compile()
    premises = (
        ("假沙皇卡申", "称号", "卡申一世"),
        ("假沙皇卡申", "年代", "伪1450"),
    )
    probes_before = g_many.probe_premises(premises)
    norms_before = [float(p["norm"]) for p in probes_before]
    residuals_before = [float(p["residual_energy"]) for p in probes_before]
    hoax_keys = sorted(g_many.chunks["S_hoax"]["atom_keys"])
    vote_keys = sorted(g_many.chunks["S_hoax_vote"]["atom_keys"])

    # ---- 无损辟谣：卸载假孤岛 + 刷票层 + 挂载勘误
    g_many.revert_module("S_hoax")
    g_many.revert_module("S_hoax_vote")
    g_many.commit_module("S_debunk", DEBUNK_FACTS, manifold.entity_coords)
    field_debunked, diag_debunked = g_many.compile()
    probes_after = g_many.probe_premises(premises)
    orphan = g_many.detect_orphan_dependents(
        "S_derived", probes_after, norms_before, residuals_before
    )

    from penrose_v2.v23_field_ops import hashlib_key

    key_to_norm = dict(
        zip(list(diag_debunked.get("atom_tags", [])), list(diag_debunked.get("atom_norms_exact", [])))
    )
    surviving_keys: set = set()
    for chunk_id in sorted(g_many.chunks.keys()):
        surviving_keys.update(g_many.chunks[chunk_id]["atom_keys"])
    island_norms = [float(key_to_norm.get(hashlib_key(k), float("nan"))) for k in hoax_keys]
    vote_norms = [float(key_to_norm.get(hashlib_key(k), float("nan"))) for k in vote_keys]
    removed_norms = island_norms + vote_norms
    hoax_apoptosis = bool(len(removed_norms) > 0 and all(n == 0.0 for n in removed_norms))

    # 同内容的干净基线（从未挂载过假孤岛）：无损性 = 映射逐 bit 相同 + 被卸载原子权范数精确 0.0
    g_clean = VersionedKnowledgeGraph(manifold)
    g_clean.commit_module("S1_bio", facts, manifold.entity_coords, split_entities=True)
    g_clean.commit_module("S2_astro", ASTRO_FACTS, manifold.entity_coords)
    g_clean.commit_module("S_derived", DERIVED_FACTS, manifold.entity_coords)
    g_clean.commit_module("S_debunk", DEBUNK_FACTS, manifold.entity_coords)
    field_clean, _ = g_clean.compile()
    all_probe_points = (
        list(facts)
        + list(ASTRO_FACTS)
        + list(DERIVED_FACTS)
        + list(DEBUNK_FACTS)
        + [("假沙皇卡申", "称号", "卡申一世"), ("假沙皇卡申", "年代", "伪1450")]
    )
    lossless_mismatch = 0
    lossless_max_diff = 0.0
    for (entity, query, _answer) in all_probe_points:
        base = _delta_at(manifold, field_clean, entity, query)
        now = _delta_at(manifold, field_debunked, entity, query)
        if not torch.equal(base, now):
            lossless_mismatch += 1
            lossless_max_diff = max(lossless_max_diff, float((base - now).abs().max().item()))
    lossless_exact = bool(lossless_mismatch == 0 and hoax_apoptosis)

    # ---- Git 严格回滚（活跃提交并集模式）：卸载污染后与干净基线 100% 逐 bit 相等
    field_git, diag_git = g_many.compile_active_union()
    field_clean_git, _diag_clean_git = g_clean.compile_active_union()
    git_field_equal = _field_equal(field_git, field_clean_git)
    git_mismatch = 0
    git_max_diff = 0.0
    for (entity, query, _answer) in all_probe_points:
        base = _delta_at(manifold, field_clean_git, entity, query)
        now = _delta_at(manifold, field_git, entity, query)
        if not torch.equal(base, now):
            git_mismatch += 1
            git_max_diff = max(git_max_diff, float((base - now).abs().max().item()))
    git_lossless = bool(git_field_equal and git_mismatch == 0 and git_max_diff == 0.0)


    # 辟谣后 S1⊕S2 原有查询逐 bit 一致（与干净基线对比）
    pred_mismatch = 0
    max_abs_diff = 0.0
    for key, base in baseline_preds.items():
        entity, query = key.split("|")
        now = _delta_at(manifold, field_debunked, entity, query)
        if not torch.equal(base, now):
            pred_mismatch += 1
            max_abs_diff = max(max_abs_diff, float((base - now).abs().max().item()))
    for (entity, query, _answer) in ASTRO_FACTS:
        base = _delta_at(manifold, field_ab, entity, query)
        now = _delta_at(manifold, field_debunked, entity, query)
        if not torch.equal(base, now):
            pred_mismatch += 1
            max_abs_diff = max(max_abs_diff, float((base - now).abs().max().item()))

    verdict = {
        "commutative_S1_plus_S2": bool(commutative),
        "unload_S2_restores_S1_bitwise": bool(unload_equal),
        "vote_100x_idempotent": bool(vote_idempotent),
        "vote_collapsed_to_one_constraint": bool(vote_constraints == 1),
        "hoax_residual_far_above_true": bool(hoax_energy > 10.0 * max(1e-9, true_mean)),
        "island_zero_external_support": bool(
            float(audit_hoax_bundle["external_support_ratio"]) == 0.0
            and float(audit_real["external_support_ratio"]) > 0.0
        ),
        "island_signature_physical": bool(
            float(audit_hoax_bundle["external_support_ratio"]) == 0.0
            and float(audit_hoax_bundle["island_vacuum_ratio"]) >= 0.75
            and float(audit_real["external_support_ratio"]) > 0.0
            and float(audit_real["island_vacuum_ratio"]) == 0.0
        ),
        "taxonomy_distinguishes_bio_astro_hoax": bool(
            # 主世界连通：外部有支撑
            float(audit_real["external_support_ratio"]) > 0.0
            # 正交真领域：外部 0 ∧ 模块内自洽 > 0 ∧ 模块自相矛盾（同实体同查询两答案）== 0
            #                ∧ 跨图矛盾 == 0（主世界里没有这个实体 ⇒ 不是「说错」而是「未知」）
            and float(audit_astro["external_support_ratio"]) == 0.0
            and float(audit_astro["internal_coherence_ratio"]) > 0.0
            and float(audit_astro["contradiction_energy"]) == 0.0
            and float(audit_astro["cross_graph_conflict_energy"]) == 0.0
            # 假信息包：外部 0 ∧ 内部自洽 == 0 ∧ 跨图矛盾能量 > 1000
            #   （= 把该事实并入主世界后，主世界对该实体的其余陈述已锁死坐标，故不可约残差
            #    `‖v‖²=9216` 量级；1000 取自 `TO_ACT` §1.3 规格，与几何零点 0.0 相差 10³ 倍）
            and float(audit_hoax_bundle["external_support_ratio"]) == 0.0
            and float(audit_hoax_bundle["internal_coherence_ratio"]) == 0.0
            and float(audit_hoax_bundle["cross_graph_conflict_energy"]) > 1000.0
        ),
        "debunk_island_atoms_exact_zero": bool(
            len(island_norms) > 0 and all(n == 0.0 for n in island_norms)
        ),
        "debunk_git_revert_lossless_bitwise": bool(git_lossless),
        "debunk_apoptosis_pool_within_1e-6": bool(lossless_max_diff <= 1e-6),
        "orphan_alarm_triggered": bool(orphan["orphan_alarm"]),
    }
    return {
        "modules": {
            "S1_bio": len(facts),
            "S2_astro": len(ASTRO_FACTS),
            "S_hoax": len(HOAX_ISLAND),
            "S_hoax_vote": 100,
            "S_derived": len(DERIVED_FACTS),
            "S_debunk": len(DEBUNK_FACTS),
        },
        "num_chunks_S1": len(g_s1.chunks),
        "field_stats": {
            "num_packets_full": int(field_ab.num_packets),
            "num_atoms_S1_only": int(field_s1.num_packets),
            "rel_err_full": float(diag_ab.get("rel_err", 0.0)),
            "num_atoms_debunked": int(field_debunked.num_packets),
            "rel_err_debunked": float(diag_debunked.get("rel_err", 0.0)),
        },
        "commutative": bool(commutative),
        "unload_equal": bool(unload_equal),
        "vote": {
            "num_constraints_S_hoax": int(vote_constraints),
            "idempotent": bool(vote_idempotent),
            "num_unique_facts": len(set([HOAX_VOTE])),
        },
        "hoax_energy": {
            "true_mean_residual": true_mean,
            "hoax_residual": hoax_energy,
            "ratio": float(hoax_energy / max(1e-9, true_mean)),
        },
        "audit": {
            "S1_bio::兔": {k: v for k, v in audit_real.items() if k != "records"},
            "S2_astro": {k: v for k, v in audit_astro.items() if k != "records"},
            "S_hoax+S_hoax_vote": {
                k: v for k, v in audit_hoax_bundle.items() if k != "records"
            },
        },
        "audit_records_hoax": audit_hoax_bundle.get("records", []),
        "debunk": {
            "island_atom_norms": island_norms,
            "vote_atom_norms": vote_norms,
            "num_island_atoms": int(len(island_norms)),
            "num_vote_atoms": int(len(vote_norms)),
            "hoax_atoms_all_zero": bool(hoax_apoptosis),
            "apoptosis_pool_mismatch": int(lossless_mismatch),
            "apoptosis_pool_max_diff": float(lossless_max_diff),
            "git_revert_field_equal": bool(git_field_equal),
            "git_revert_mismatch": int(git_mismatch),
            "git_revert_max_diff": float(git_max_diff),
            "debunk_shift_max_diff": float(max_abs_diff),
            "debunk_shift_mismatch": int(pred_mismatch),
            "premises_before": probes_before,
            "premises_after": probes_after,
            "orphan": orphan,
        },
        "verdict": verdict,
        "pass": bool(all(bool(v) for v in verdict.values())),
    }

# ---------------------------------------------------------------------------- #
# M1-3：路线 1 无过滤 S3 + 零手工 S1 的四幕会话
# ---------------------------------------------------------------------------- #
def run_m1_3(device: str) -> Dict[str, object]:
    facts = s1_facts()
    codec = UnifiedWorldCodec(device=device)
    # κ = 4.0 的几何推导（不是拟合旋钮）：严格真空要求 q > ln(1/η) = 2.996；
    # 单维 96 失配的 q = κ·sin²(π·96/256) = 0.854κ，κ = 3.0 只有 2.56 < 2.996 ⇒
    # 会漏出 5.8e-2 的残余场强（本地实测 0.0578）。κ = 3.51 即可严格归零，
    # 这里取 4.0（余量 0.4）保证 OOV 码 / 关 S3 消融臂全部严格 0.0；
    # 另加：`_append_atom` 的编解码粒度真空律（闭式 κ 抬升）保证「码状外来态」在锁维少的
    # 原子上也严格真空——关掉它冷石头会漏出 norm = 8.8（见 tmp_m11g 的 A/B 记录）。

    manifold = SelfOrganizingWorldManifold(
        codec=codec, kappa_intrinsic=4.0, device=device
    )
    manifold.fit(facts, rounds=2)
    s1_last = manifold.round_log[-1]["recovery"]
    oov_absent = {token: token not in manifold.entity_coords for token in S1_OOV}
    engine = Route1SessionEngine(manifold, device=device)
    concept_answers = {
        "饮食需求": ["想吃面包", "不想吃面包"],
        "精力状态": ["不精力充沛", "精力充沛"],
        "情绪": ["焦躁", "平静", "困倦", "高昂"],
        "行动倾向": ["找食物", "散步", "想睡觉", "想奔跑"],
        "结构闭合": ["}"],
        "语法类型": ["JSON对象"],
    }

    ingest1 = engine.ingest_stream(ACT1)
    act1 = {
        "stored_tokens": ingest1["stored_tokens"],
        "num_s3_packets": ingest1["num_s3_packets"],
        "write_log": ingest1["write_log"],
        "xiaoming_diet": engine.query_entity("小明", "饮食需求", concept_answers["饮食需求"]),
        "xiaoming_energy": engine.query_entity("小明", "精力状态", concept_answers["精力状态"]),
        "xiaoming_mood": engine.query_entity("小明", "情绪", concept_answers["情绪"]),
        "noise_diet": engine.query_entity("嗯", "饮食需求", concept_answers["饮食需求"]),
        "brace_closure": engine.query_entity("{", "结构闭合", concept_answers["结构闭合"]),
        "ablation_diet": engine.query_entity(
            "小明", "饮食需求", concept_answers["饮食需求"], use_s3=False
        ),
    }

    engine.reset_session()
    ingest2 = engine.ingest_stream(ACT2)
    act2 = {
        "num_s3_packets": ingest2["num_s3_packets"],
        "xiaoming_diet": engine.query_entity("小明", "饮食需求", concept_answers["饮食需求"]),
        "xiaoming_action": engine.query_entity("小明", "行动倾向", concept_answers["行动倾向"]),
        "xiaohong_diet": engine.query_entity("小红", "饮食需求", concept_answers["饮食需求"]),
        "xiaohong_action": engine.query_entity("小红", "行动倾向", concept_answers["行动倾向"]),
    }

    snapshot_before = engine.s3_snapshot()
    xiaohong_code = codec.token_code("小红").to(torch.float64).tolist()
    hong_before = [
        rec
        for rec in snapshot_before
        if all(abs(a - b) <= 1e-9 for a, b in zip(rec["center"], xiaohong_code))
    ]
    overwrite = engine.overwrite_entity("小明", "饱足")
    snapshot_after = engine.s3_snapshot()
    hong_after = [
        rec
        for rec in snapshot_after
        if all(abs(a - b) <= 1e-9 for a, b in zip(rec["center"], xiaohong_code))
    ]
    hong_untouched = bool(len(hong_before) == 1 and len(hong_after) == 1) and all(
        hong_before[0][key] == hong_after[0][key] for key in ("center", "payload", "kappa")
    )
    act3 = {
        "removed": overwrite["removed"],
        "num_s3_packets": overwrite["num_s3_packets"],
        "xiaohong_packet_before": hong_before,
        "xiaohong_packet_after": hong_after,
        "xiaoming_diet": engine.query_entity("小明", "饮食需求", concept_answers["饮食需求"]),
        "xiaoming_energy": engine.query_entity("小明", "精力状态", concept_answers["精力状态"]),
        "xiaohong_action": engine.query_entity("小红", "行动倾向", concept_answers["行动倾向"]),
    }

    engine.reset_session()
    act4 = {
        "xiaoming_diet": engine.query_entity("小明", "饮食需求", concept_answers["饮食需求"]),
        "xiaohong_action": engine.query_entity("小红", "行动倾向", concept_answers["行动倾向"]),
    }

    noise_tokens_stored = bool(
        all(token in ingest1["stored_tokens"] for token in ("嗯", "啊", "{", "}"))
        and int(ingest1["num_s3_packets"]) == len(ACT1)
    )

    def vac(rec: Dict[str, object]) -> bool:
        return bool(rec["is_vacuum"]) and float(rec["norm"]) == 0.0

    verdict = {
        "s1_zero_manual_training_100pct": bool(
            int(s1_last["exact"]) == int(s1_last["total"])
        ),
        "oov_tokens_absent_from_s1": bool(all(oov_absent.values())),
        "noise_tokens_stored_in_s3": noise_tokens_stored,
        "act1_xiaoming_diet_bread": bool(act1["xiaoming_diet"]["decoded"] == "想吃面包"),
        "act1_xiaoming_energy_low": bool(act1["xiaoming_energy"]["decoded"] == "不精力充沛"),
        "act1_xiaoming_mood_anxious": bool(act1["xiaoming_mood"]["decoded"] == "焦躁"),
        "act1_noise_query_vacuum": vac(act1["noise_diet"]),
        "act1_brace_closure": bool(act1["brace_closure"]["decoded"] == "}"),
        "act1_s3_off_ablation_vacuum": vac(act1["ablation_diet"]),
        "act2_dual_entity_no_crosstalk": bool(
            act2["xiaoming_diet"]["decoded"] == "想吃面包"
            and act2["xiaoming_action"]["decoded"] == "找食物"
            and act2["xiaohong_diet"]["decoded"] == "不想吃面包"
            and act2["xiaohong_action"]["decoded"] == "想睡觉"
        ),
        "act3_xiaohong_bitwise_untouched": bool(hong_untouched),
        "act3_overwrite_switches_state": bool(
            act3["xiaoming_diet"]["decoded"] == "不想吃面包"
            and act3["xiaoming_energy"]["decoded"] == "精力充沛"
            and act3["xiaohong_action"]["decoded"] == "想睡觉"
        ),
        "act4_reset_returns_vacuum": bool(vac(act4["xiaoming_diet"]) and vac(act4["xiaohong_action"])),
    }
    return {
        "s1": {
            "num_facts": int(len(facts)),
            "recovery_exact": int(s1_last["exact"]),
            "recovery_total": int(s1_last["total"]),
            "num_concepts": int(len(manifold.entity_coords)),
            "oov_absent": oov_absent,
        },
        "act1": act1,
        "act2": act2,
        "act3": act3,
        "act4": act4,
        "verdict": verdict,
        "pass": bool(all(bool(v) for v in verdict.values())),
    }
# ---------------------------------------------------------------------------- #
# 报告渲染与主入口
# ---------------------------------------------------------------------------- #
def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _render_markdown(report: Dict[str, object], path: str) -> None:
    meta = report.get("_meta", {})
    lines: List[str] = [
        "# Penrose v2.3-delta（M1）实验报告",
        "",
        f"* device=`{meta.get('device')}`　wall={meta.get('wall_seconds')} s　"
        f"gate_rc=`{report.get('gate_rc')}`",
        "",
    ]
    m11 = report.get("m1_1")
    if isinstance(m11, dict) and "verdict" in m11:
        lines += ["## M1-1 统一自组织世界流形", "", "### 判据", ""]
        for key, val in m11["verdict"].items():
            lines.append(f"* `{key}` = **{val}**")
        lines += [
            "",
            f"训练事实 **{m11['num_facts']}** 条；统一场原子数 "
            f"**{m11['single_field_packets']}**；冷启动期间场零改动："
            f"**{m11['field_frozen_during_cold']}**",
            "",
            "### 逐轮 E/M 诊断",
            "",
            "| round | atoms | alive | rel_err | 恢复 | E_before | E_after | 整轮采纳 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for entry in m11["rounds"]:
            comp = entry["compile"]
            em = entry.get("em") or {}
            lines.append(
                f"| {entry['round']} | {comp['num_atoms']} | {comp['num_alive']} | "
                f"{_fmt(comp['rel_err'])} | {entry['recovery_exact']}/{entry['recovery_total']} | "
                f"{_fmt(em.get('mean_energy_before', '-'))} | "
                f"{_fmt(em.get('mean_energy_after', '-'))} | "
                f"{em.get('round_accepted', '-')} |"
            )
        lines += ["", "### 留出与交叉属性", ""]
        for name, rec in list(m11["held_out"].items()) + list(m11["cross_property"].items()):
            lines.append(
                f"* `{name}` → **{rec['decoded']}**（err={_fmt(float(rec['err']))}, "
                f"norm={_fmt(float(rec['norm']))}）"
            )
        lines += [
            "",
            "### 冷启动狼 / 石头",
            "",
            "| 实体 | 臂 | E_init | E_final | 归因率 | disp | 归因 | 自解释 | 初值真真空 | 初值真空裕度(nats) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for label, key in (
            ("狼", "cold_wolf_anneal_off"),
            ("狼", "cold_wolf_anneal_on"),
            ("石头", "cold_stone"),
        ):
            block = m11[key]
            lines.append(
                f"| {label} | {key.split('_')[-1]} | {_fmt(block['energy_init'])} | "
                f"{_fmt(block['energy_final'])} | {_fmt(block['attribution_ratio'])} | "
                f"{_fmt(block['displacement_norm'])} | {block['attributed']} | "
                f"{block['explained_obs_count']}/{block['num_obs']} | "
                f"{block.get('cold_init_exact_vacuum', '?')} | "
                f"{_fmt(float(block.get('z_init_vacuum_margin', float('nan'))))} |"
            )
        lines += ["", "| 冷启动查询 | 解码 | err | norm |", "| --- | --- | --- | --- |"]
        for key in ("cold_wolf_anneal_off", "cold_wolf_anneal_on", "cold_stone"):
            for query, rec in m11[key]["queries"].items():
                lines.append(
                    f"| {key.split('_')[-1]} + {query} | **{rec['decoded']}** | "
                    f"{_fmt(float(rec['err']))} | {_fmt(float(rec['norm']))} |"
                )
        lines += [
            "",
            f"追加狼叫声后重训：恢复 **{m11['append_wolf_voice']['recovery_exact']}"
            f"/{m11['append_wolf_voice']['recovery_total']}**，"
            f"猫={m11['append_wolf_voice']['checks']['cat_voice']['decoded']}、"
            f"狗={m11['append_wolf_voice']['checks']['dog_voice']['decoded']}、"
            f"狼={m11['append_wolf_voice']['checks']['wolf_voice']['decoded']}",
            "",
            f"100× 乱序复制：恢复 **{m11['order_100x']['recovery_exact']}"
            f"/{m11['order_100x']['recovery_total']}**，权重逐 bit 相同 "
            f"**{m11['order_100x']['weight_hash_equal']}**，预测不一致数 "
            f"**{m11['order_100x']['num_prediction_mismatches']}**",
            "",
        ]

    m12 = report.get("m1_2")
    if isinstance(m12, dict) and "verdict" in m12:
        lines += ["## M1-2 版本化知识半格 + 假沙皇孤岛", "", "### 判据", ""]
        for key, val in m12["verdict"].items():
            lines.append(f"* `{key}` = **{val}**")
        lines += ["", "### 模块规模", "", "| 模块 | 事实数 |", "| --- | --- |"]
        for name, count in m12["modules"].items():
            lines.append(f"| {name} | {count} |")
        lines += [
            "",
            f"S1 子提交层数 **{m12['num_chunks_S1']}**；全场原子 "
            f"**{m12['field_stats']['num_packets_full']}**（rel_err "
            f"{_fmt(m12['field_stats']['rel_err_full'])}）；S1 单独 "
            f"**{m12['field_stats']['num_atoms_S1_only']}**；辟谣后 "
            f"**{m12['field_stats']['num_atoms_debunked']}**（rel_err "
            f"{_fmt(m12['field_stats']['rel_err_debunked'])}）",
            "",
            "### 100× 刷票与孤岛审计",
            "",
            f"* S_hoax 生效约束数 = **{m12['vote']['num_constraints_S_hoax']}**"
            "（3 孤岛 + 1 条坍缩后的刷票事实）",
            f"* 真事实残差均值 = {_fmt(m12['hoax_energy']['true_mean_residual'])}；"
            f"假事实残差 = {_fmt(m12['hoax_energy']['hoax_residual'])}（"
            f"**{_fmt(m12['hoax_energy']['ratio'])}×**）",
            "",
            "| 模块 | 事实数 | 实体数 | 外部支撑率 | 模块内自洽率 | 模块自相矛盾能量 | 跨图矛盾能量 | 留一串扰(诊断) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, audit in m12["audit"].items():
            lines.append(
                f"| {name} | {audit['num_facts']} | {audit['num_entities']} | "
                f"{_fmt(audit['external_support_ratio'])} | "
                f"{_fmt(audit['internal_coherence_ratio'])} | "
                f"{_fmt(audit['contradiction_energy'])} | "
                f"{_fmt(audit['cross_graph_conflict_energy'])} | "
                f"{_fmt(audit.get('loo_crosstalk_energy', 0.0))} |"
            )
        lines += [
            "",
            "> 口径说明：**模块自相矛盾** = 同一实体同一查询给出两个不同答案（函数性违反，"
            "不可约能量 `‖v_y − v_y'‖²`）；**跨图矛盾** = 把该包事实并入主世界后，主世界对该"
            "实体的其余陈述已锁死坐标，故这条事实不可吸收的最小残差（真知识 ~0、伪事实 "
            "`‖v‖²` 量级、主世界从未提过的实体记 0 = 「未知」而非「说错」）；"
            "**留一串扰**只是诊断（宽原子在别的实体坐标上的应答），不参与判据。",
            "",
            "### 无损辟谣与级联孤儿",
            "",
            f"* 孤岛原子范数（辟谣后，共 {m12['debunk']['num_island_atoms']} 颗）= "
            f"`{[round(n, 6) for n in m12['debunk']['island_atom_norms']]}`；"
            f"刷票原子（{m12['debunk']['num_vote_atoms']} 颗）= "
            f"`{[round(n, 6) for n in m12['debunk']['vote_atom_norms']]}`",
            f"* `apoptosis_pool` 模式（保留历史池）与干净基线：不一致 "
            f"{m12['debunk']['apoptosis_pool_mismatch']} 条，max_abs_diff = "
            f"{_fmt(m12['debunk']['apoptosis_pool_max_diff'])}",
            f"* `git_revert` 模式（活跃提交并集）：场逐 bit 相等 = "
            f"**{m12['debunk']['git_revert_field_equal']}**，不一致 "
            f"**{m12['debunk']['git_revert_mismatch']}** 条，max_abs_diff = "
            f"**{_fmt(m12['debunk']['git_revert_max_diff'])}**",
            f"* 额外挂载勘误层的位移 = {_fmt(m12['debunk']['debunk_shift_max_diff'])}"
            f"（不一致 {m12['debunk']['debunk_shift_mismatch']} 条）",
            f"* 前提场强 辟谣前 → 后："
            f"{[round(float(p['norm']), 4) for p in m12['debunk']['premises_before']]} → "
            f"{[round(float(p['norm']), 4) for p in m12['debunk']['premises_after']]}",
            f"* 孤儿报警：`orphan_alarm` = **{m12['debunk']['orphan']['orphan_alarm']}**，"
            f"真空前提数 = {m12['debunk']['orphan']['premise_vacuum_count']}",
            "",
        ]

    m13 = report.get("m1_3")
    if isinstance(m13, dict) and "verdict" in m13:
        lines += ["## M1-3 路线 1 无过滤 S3 + 零手工 S1", "", "### 判据", ""]
        for key, val in m13["verdict"].items():
            lines.append(f"* `{key}` = **{val}**")
        lines += [
            "",
            f"底座 S1：{m13['s1']['num_facts']} 条事实恢复 "
            f"**{m13['s1']['recovery_exact']}/{m13['s1']['recovery_total']}**；概念数 "
            f"{m13['s1']['num_concepts']}；OOV 缺席 "
            f"**{all(m13['s1']['oov_absent'].values())}**",
            "",
            "### 第 1 幕（无过滤入库 + 单实体）",
            "",
            f"S3 入库 token：`{m13['act1']['stored_tokens']}`（波包数 "
            f"**{m13['act1']['num_s3_packets']}**）",
            "",
            "| 查询 | 解码 | err | norm | S3 唤醒范数 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for key in (
            "xiaoming_diet",
            "xiaoming_energy",
            "xiaoming_mood",
            "noise_diet",
            "brace_closure",
            "ablation_diet",
        ):
            rec = m13["act1"][key]
            lines.append(
                f"| {key} | **{rec['decoded']}** | {_fmt(float(rec['err']))} | "
                f"{_fmt(float(rec['norm']))} | {_fmt(float(rec.get('s3_recall_norm', 0.0)))} |"
            )
        lines += ["", "### 第 2 幕（双 OOV 实体并发）", "", "| 查询 | 解码 | norm |", "| --- | --- | --- |"]
        for key in ("xiaoming_diet", "xiaoming_action", "xiaohong_diet", "xiaohong_action"):
            rec = m13["act2"][key]
            lines.append(f"| {key} | **{rec['decoded']}** | {_fmt(float(rec['norm']))} |")
        lines += [
            "",
            "### 第 3 幕（单槽覆写）",
            "",
            f"擦除颗数 = {m13['act3']['removed']}，S3 包数 = {m13['act3']['num_s3_packets']}",
            "",
            "| 查询 | 解码 | norm |",
            "| --- | --- | --- |",
        ]
        for key in ("xiaoming_diet", "xiaoming_energy", "xiaohong_action"):
            rec = m13["act3"][key]
            lines.append(f"| {key} | **{rec['decoded']}** | {_fmt(float(rec['norm']))} |")
        lines += ["", "### 第 4 幕（reset 归零）", "", "| 查询 | 解码 | norm |", "| --- | --- | --- |"]
        for key in ("xiaoming_diet", "xiaohong_action"):
            rec = m13["act4"][key]
            lines.append(f"| {key} | **{rec['decoded']}** | {_fmt(float(rec['norm']))} |")
        lines.append("")

    for name in ("m1_1", "m1_2", "m1_3"):
        block = report.get(name)
        if isinstance(block, dict) and "error" in block:
            lines += [f"## {name} 运行失败", "", "```", str(block["error"])[:2000], "```", ""]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


_RUNNERS = (("m1_1", run_m1_1), ("m1_2", run_m1_2), ("m1_3", run_m1_3))


def main() -> int:
    parser = argparse.ArgumentParser(description="Penrose v2.3-delta（M1）验证驱动")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--out-dir", type=str, default=os.path.join("workspace", "experiment_log", "v23_delta")
    )
    parser.add_argument(
        "--only", type=str, default="all", choices=("all", "m1_1", "m1_2", "m1_3")
    )
    args = parser.parse_args()

    import time

    started = time.time()
    report: Dict[str, object] = {"_meta": {"device": str(args.device), "only": str(args.only)}}
    for name, runner in _RUNNERS:
        if args.only not in ("all", name):
            continue
        print(f"[{name}] running ...", flush=True)
        try:
            report[name] = runner(str(args.device))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            report[name] = {"error": traceback.format_exc()}
        mark = "PASS" if bool(report[name].get("pass")) else "OPEN"  # type: ignore[union-attr]
        print(f"  [{name}] {mark}", flush=True)
    report["_meta"]["wall_seconds"] = round(time.time() - started, 3)  # type: ignore[index]

    print("[gate] audit_integrity_gate.run_all_checks() ...", flush=True)
    import audit_integrity_gate

    gate_rc = int(audit_integrity_gate.run_all_checks())
    report["gate_rc"] = gate_rc
    out_dir = str(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
    _render_markdown(report, os.path.join(out_dir, "report.md"))
    print(f"[write] {os.path.join(out_dir, 'report.md')}", flush=True)
    print(f"[write] {os.path.join(out_dir, 'report.json')}", flush=True)
    return 0 if gate_rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())







