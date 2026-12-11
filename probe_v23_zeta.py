#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Penrose v2.3-zeta 验证驱动（缺口 6：真实公开语料上的端到端实证）
================================================================

数据来源（`fetch_gap6_corpora.py` 落盘，**零合成**）：
`workspace/datasets/gap6_real_json/{gap6_kg_real.jsonl, gap6_kg_inductive.jsonl,
gap6_authors_real.jsonl, manifest.json}`

四个模块（全部 CPU 确定性、零随机种子）：

* **G6-1** 真实 KG（LAMA/T-REx + ConceptNet + Wikidata zh 切片）端到端基准：
  图册编译精确性 / 加速、transductive 留出关系泛化、S3 冷启动、版本半格 + 跨图辟谣；
* **G6-2** 多尺度特征捕捉器的四组尺度消融（micro/meso/macro/all）；
* **G6-3** 「鲁迅的文章是鲁迅写的」：跨作品未见选段的文风归属 + 文风/物象解耦审计 +
  **只有正向场**的引力反演（Value -> Key）；
* **G6-4** 原生 JSON/XML 外壳免疫（假作者名注入）+ 零外验过滤的外壳感知。

用法：
    python probe_v23_zeta.py --device cpu --out-dir workspace/experiment_log/v23_zeta
    python probe_v23_zeta.py --only g6_1
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from penrose_v2.torus_math import torus_add
from penrose_v2.v23_corpus_ops import (
    BUS_RANGE,
    KAPPA_LAW,
    SCALE_RANGES,
    TEXT_DIM,
    AtlasVersionedGraph,
    GravitationalKeyInverter,
    MultiScaleFeatureCatcher,
    OpenUTF8MultiScaleCodec,
    RealCorpusManifoldEngine,
)

DATA_DIR = os.path.join("workspace", "datasets", "gap6_real_json")


# ---------------------------------------------------------------------------- #
# 0. 通用工具
# ---------------------------------------------------------------------------- #
def _fmt(value: object, digits: int = 6) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        if value != value:
            return "nan"
        if abs(value) >= 1e5 or (0.0 < abs(value) < 1e-3):
            return f"{value:.{digits}e}"
        return f"{value:.{digits}f}"
    return str(value)


def verdict(name: str, ok: bool, detail: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    return {"name": name, "pass": bool(ok), "detail": dict(detail or {})}


def read_jsonl(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def accuracy(pred: Sequence[str], gold: Sequence[str]) -> float:
    if not gold:
        return 0.0
    hit = sum(1 for p, g in zip(pred, gold) if str(p) == str(g))
    return float(hit) / float(len(gold))


def per_class_recall(pred: Sequence[str], gold: Sequence[str]) -> Dict[str, float]:
    labels = sorted({str(g) for g in gold})
    out: Dict[str, float] = {}
    for lab in labels:
        idx = [i for i, g in enumerate(gold) if str(g) == lab]
        if not idx:
            continue
        out[lab] = float(sum(1 for i in idx if str(pred[i]) == lab)) / float(len(idx))
    return out


def majority_baseline(
    train_facts: Sequence[Tuple[str, str, str]], tests: Sequence[Tuple[str, str, str]]
) -> Dict[str, object]:
    r"""每个关系永远猜训练集里该关系**最高频答案**（诚实基线；并列按字典序）。"""
    table: Dict[str, Dict[str, int]] = {}
    for (_s, rel, obj) in train_facts:
        bucket = table.setdefault(str(rel), {})
        bucket[str(obj)] = bucket.get(str(obj), 0) + 1
    best: Dict[str, str] = {}
    for rel, counts in table.items():
        best[rel] = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    pred = [best.get(str(rel), "<NONE>") for (_s, rel, _o) in tests]
    gold = [str(o) for (_s, _r, o) in tests]
    return {
        "accuracy": accuracy(pred, gold),
        "num_relations_with_guess": len(best),
        "num_tests": len(tests),
    }


def memorization_baseline(
    train_facts: Sequence[Tuple[str, str, str]], tests: Sequence[Tuple[str, str, str]]
) -> Dict[str, object]:
    r"""纯查表记忆：`(entity, relation) -> answer` 只在训练集里查；查不到恒为空（诚实 0）。"""
    table = {(str(s), str(r)): str(o) for (s, r, o) in train_facts}
    pred = [table.get((str(s), str(r)), "<NONE>") for (s, r, _o) in tests]
    gold = [str(o) for (_s, _r, o) in tests]
    return {"accuracy": accuracy(pred, gold), "num_tests": len(tests)}


def candidates_by_relation(
    train_facts: Sequence[Tuple[str, str, str]], relation: str, limit: int = 256
) -> List[str]:
    r"""候选答案集：训练集里该关系的答案（**确定性字典序截断**，零频次加权）。"""
    pool = sorted({str(o) for (_s, r, o) in train_facts if str(r) == str(relation)})
    return pool[: int(limit)]


def rank_answer(
    codec: object,
    delta: torch.Tensor,
    relation: str,
    candidates: Sequence[str],
    gold: str,
    *,
    vacuum_tol: float = 1e-6,
) -> Tuple[str, int]:
    r"""`delta` 对候选答案码的 L2 排序：返回 `(Top-1, 正确答案排名 1-based / 0=真空或未命中)`。"""
    vec = delta.to(torch.float64).reshape(-1)
    if float(vec.norm().item()) <= float(vacuum_tol) or not candidates:
        return "<VACUUM>", 0
    codes = torch.stack([codec.answer_vector(relation, c) for c in candidates], dim=0)  # type: ignore[attr-defined]
    order = torch.argsort((codes - vec.unsqueeze(0)).norm(dim=1))
    ranked = [str(candidates[int(i)]) for i in order.tolist()]
    rank = (ranked.index(str(gold)) + 1) if str(gold) in ranked else 0
    return ranked[0], rank


def load_corpora(root: str = DATA_DIR) -> Dict[str, object]:
    manifest_path = os.path.join(root, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise SystemExit(
            f"[FATAL] 找不到真实语料清单 {manifest_path} —— 先跑 fetch_gap6_corpora.py（零合成铁律）。"
        )
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    kg_rows = read_jsonl(os.path.join(root, "gap6_kg_real.jsonl"))
    ind_rows = read_jsonl(os.path.join(root, "gap6_kg_inductive.jsonl"))
    author_rows = read_jsonl(os.path.join(root, "gap6_authors_real.jsonl"))
    return {
        "manifest": manifest,
        "kg_rows": kg_rows,
        "inductive_rows": ind_rows,
        "author_rows": author_rows,
    }


# ---------------------------------------------------------------------------- #
# 1. G6-1：真实公开 KG 端到端基准
# ---------------------------------------------------------------------------- #
def run_g6_1(corp: Dict[str, object], device: str) -> Dict[str, object]:
    t_stage = time.perf_counter()
    rows: List[Dict[str, object]] = list(corp["kg_rows"])  # type: ignore[arg-type]
    manifest: Dict[str, object] = dict(corp["manifest"])  # type: ignore[arg-type]
    ind_rows: List[Dict[str, object]] = list(corp["inductive_rows"])  # type: ignore[arg-type]
    train = [(str(r["subject"]), str(r["relation"]), str(r["object"]))
             for r in rows if str(r.get("split")) == "train"]
    trans_rows = [r for r in rows if str(r.get("split")) == "transductive_test"]
    # Z-3a：留出键保留**真实原始池里的全部合法答案集合** `gold_set`（公平评估真实多值关系）
    gold_of: Dict[Tuple[str, str], List[str]] = {}
    for r in trans_rows:
        key = (str(r["subject"]), str(r["relation"]))
        golds = [str(x) for x in (r.get("gold_set") or [])] or [str(r["object"])]
        gold_of[key] = sorted(set(golds) | set(gold_of.get(key, [])))
    trans = [(s, r, "/".join(gold_of[(s, r)])) for (s, r) in sorted(gold_of)]
    # Z-5a：领域**按每条事实自身的 `domain` 归属**（不再用 `domain_of[subject]` 把同一实体的
    # 跨源关系硬塞进同一域）
    domain_of_fact: Dict[Tuple[str, str, str], str] = {}
    for r in rows:
        if str(r.get("split")) == "train":
            domain_of_fact[
                (str(r["subject"]), str(r["relation"]), str(r["object"]))
            ] = str(r.get("domain", "?"))
    domain_of: Dict[str, str] = {}
    for r in rows:
        if str(r.get("split")) == "train":
            domain_of.setdefault(str(r["subject"]), str(r.get("domain", "?")))
    kg_stats = dict((manifest.get("kg") or {}).get("stats") or {})  # type: ignore[union-attr]
    checks: List[Dict[str, object]] = []

    # ---------------------------------------------------------------- 判据 1
    train_set = set(train)
    trans_set = set(trans)
    leak_keys = len(train_set & trans_set)
    train_entities = {s for (s, _r, _o) in train}
    ind_entities = {str(row["entity"]) for row in ind_rows}
    leak_ind = len(ind_entities & train_entities)
    total_facts = len(set(train) | set(trans))
    relations = sorted({r for (_s, r, _o) in train})
    checks.append(verdict(
        "g6_1_real_corpus_verified_no_leakage",
        bool(
            total_facts >= 1200
            and len(relations) >= 10
            and len(train_entities) >= 200
            and leak_keys == 0
            and leak_ind == 0
            and str((manifest.get("kg") or {}).get("sha256", ""))  # type: ignore[union-attr]
        ),
        {
            "num_facts_total": total_facts,
            "num_train_facts": len(train),
            "num_transductive_tests": len(trans),
            "num_relations": len(relations),
            "num_train_entities": len(train_entities),
            "num_inductive_entities": len(ind_entities),
            "leakage_transductive_keys_in_train": leak_keys,
            "leakage_inductive_entities_in_train": leak_ind,
            "kg_sha256": str((manifest.get("kg") or {}).get("sha256", "")),  # type: ignore[union-attr]
            "source_stats": {
                "relations_train": kg_stats.get("relations_train"),
                "langs_train": kg_stats.get("langs_train"),
                "domains_train": kg_stats.get("domains_train"),
            },
        },
    ))

    # ---------------------------------------------------------------- 编译
    engine = RealCorpusManifoldEngine(dim=256, intrinsic_dim=208, device=device, dense_cutoff=1024)
    print(f"[g6_1] 开始编译：训练事实 {len(train)} / 唯一键 {len({(s, r) for (s, r, _o) in train})}"
          f" / 实体 {len({s for (s, _r, _o) in train})}", flush=True)
    t0 = time.perf_counter()
    # ⚠ 诚实口径：真实长尾图（~2k 约束 / ~1k 实体）上跑满 EM 的 E 步需要逐实体 300 步退火
    # （≈1 s/实体 ⇒ 十几分钟），本轮按 `rounds=0`（只做 Round-0 编译 + 图册索引）执行，
    # 并如实报告 `rel_err` 与准确率；EM 精炼留给后续轮次（见 HANDOFF §5）。
    engine.fit(train, rounds=0)
    fit_seconds = time.perf_counter() - t0
    rounds = list(engine.round_log)
    compile0 = dict(rounds[0]["compile"]) if rounds else {}
    compile_last = dict(rounds[-1]["compile"]) if rounds else {}
    accepted = [bool(dict(r.get("em") or {}).get("round_accepted")) for r in rounds[1:]]
    print(f"[g6_1] 编译完成 {fit_seconds:.1f}s · 原子 {compile_last.get('num_atoms')}"
          f" / 存活 {compile_last.get('num_alive')} · 约束 {compile_last.get('num_constraints')}"
          f" / 唯一键 {compile_last.get('num_superposed_keys')}"
          f" · 分量 {compile_last.get('num_components')}"
          f" · rel_err {float(compile_last.get('rel_err', 0.0)):.6f}", flush=True)

    # ---------------------------------------------------------------- 判据 2
    probe_us: List[torch.Tensor] = []
    for (entity, relation, _obj) in trans[:200]:
        if entity in engine.entity_coords:
            probe_us.append(torus_add(
                engine.entity_coords[entity].to(torch.int8).to(engine.device),
                engine.codec.query_pulse_int(relation).to(engine.device),
            ))
    probe_tensor = torch.stack(probe_us, dim=0) if probe_us else torch.zeros((0, engine.dim), dtype=torch.int8)
    max_abs = 0.0
    dense_seconds = 0.0
    atlas_seconds = 0.0
    # 分块前向：`Φ(h)` 的中间张量是 [B, M, D] float64，真实长尾图 `M ≈ 2.3e3` 时
    # 一次 200 行需要 ~0.9 GB ⇒ 必须按 32 行分块（口径不变，只是不再一次性分配）。
    num_probe = int(probe_tensor.shape[0])
    chunk = 32
    for start in range(0, num_probe, chunk):
        batch = probe_tensor[start:start + chunk]
        t0 = time.perf_counter()
        dense_out = engine.field.forward(batch)
        dense_seconds += time.perf_counter() - t0
        t0 = time.perf_counter()
        atlas_out = engine.atlas.forward(batch)
        atlas_seconds += time.perf_counter() - t0
        max_abs = max(max_abs, float((dense_out - atlas_out).abs().max().item()))
        del batch, dense_out, atlas_out
        gc.collect()
    speedup = float(dense_seconds / max(1e-9, atlas_seconds))
    checks.append(verdict(
        "g6_1_atlas_compile_exact_and_fast",
        bool(max_abs < 1e-12 and speedup > 1.5 and float(compile_last.get("rel_err", 1.0)) < 1e-6),
        {
            "rel_err": float(compile_last.get("rel_err", 0.0)),
            "max_component_rel_err": float(compile_last.get("max_component_rel_err", 0.0)),
            "num_components": int(compile_last.get("num_components", 0)),
            "max_component_atoms": int(compile_last.get("max_component_atoms", 0)),
            "components_by_path": compile_last.get("components_by_path"),
            "num_atoms": int(compile_last.get("num_atoms", 0)),
            "num_alive": int(compile_last.get("num_alive", 0)),
            "num_constraints": int(compile_last.get("num_constraints", 0)),
            "target_mode": compile_last.get("target_mode"),
            "num_superposed_keys": int(compile_last.get("num_superposed_keys", 0)),
            "l1_group_nominal": float(compile_last.get("l1_group_nominal", 0.0)),
            "l1_group_calibrated": float(compile_last.get("l1_group_calibrated", 0.0)),
            "num_key_coverage_atoms": int(compile_last.get("num_key_coverage_atoms", 0)),
            "num_group_atoms": int(compile_last.get("num_group_atoms", 0)),
            # F-2 透明核验：唯一键数 − 唯一 `u` 数（坍缩计数，必须为 0）
            "collapsed_u_count": int(compile_last.get("num_superposed_keys", 0))
            - int(compile_last.get("num_constraints", 0)),
            # F-2.3 逐分量残差与路径（dense / sparse / cache），证明残差来源
            "component_rel_errs": [
                {
                    "atoms": int(dict(c).get("atoms", 0)),
                    "constraints": int(dict(c).get("constraints", 0)),
                    "path": str(dict(c).get("path", "")),
                    "rel_err": float(dict(c).get("rel_err", 0.0)),
                }
                for c in list(compile_last.get("components") or [])
            ],
            "atlas_vs_dense_max_abs_diff": max_abs,
            "dense_forward_seconds": dense_seconds,
            "atlas_forward_seconds": atlas_seconds,
            "speedup": speedup,
            "num_probe_queries": int(probe_tensor.shape[0]),
            "fit_seconds": fit_seconds,
            "round_rel_err": [float(dict(r["compile"]).get("rel_err", 0.0)) for r in rounds],
            "em_round_accepted": accepted,
            "timings_first_compile": compile0.get("timings"),
        },
    ))
    del probe_tensor
    gc.collect()

    # ---------------------------------------------------------------- 判据 3
    preds: List[str] = []
    golds: List[str] = []
    strict_preds: List[str] = []
    strict_golds: List[str] = []
    per_rel_total: Dict[str, int] = {}
    per_rel_hit: Dict[str, int] = {}
    vacuum = 0
    max_abs_trans = 0.0
    top1_any_hits = 0
    top3_any_hits = 0
    rank_sum = 0.0
    num_multi_keys = 0
    for (entity, relation, gold_joined) in trans:
        gold_set = set(gold_of[(entity, relation)])
        num_multi_keys += int(len(gold_set) > 1)
        # 候选池 = 训练集该关系答案 ∪ 该键真实 gold 集合（闭集评测，公平且可复现）
        cands = sorted(set(candidates_by_relation(train, relation)) | gold_set)
        u = torus_add(
            engine.entity_coords[entity].to(torch.int8).to(engine.device),
            engine.codec.query_pulse_int(relation).to(engine.device),
        )
        out = engine.query_delta(u)
        dec = engine.score_answer_superposed(out["atlas"], relation, cands)  # type: ignore[arg-type]
        ranking = [str(x) for x in (dec.get("ranking") or [])]
        top1 = ranking[0] if ranking else "<VACUUM>"
        preds.append(top1)
        golds.append(sorted(gold_set)[0])
        hit_any = bool(top1 in gold_set)
        top1_any_hits += int(hit_any)
        top3_any_hits += int(any(x in gold_set for x in ranking[:3]))
        best_rank = next(
            (i + 1 for i, x in enumerate(ranking) if x in gold_set), 0
        )
        rank_sum += float(1.0 / float(best_rank)) if best_rank else 0.0
        if len(gold_set) == 1:
            strict_preds.append(top1)
            strict_golds.append(sorted(gold_set)[0])
        per_rel_total[str(relation)] = per_rel_total.get(str(relation), 0) + 1
        if hit_any:
            per_rel_hit[str(relation)] = per_rel_hit.get(str(relation), 0) + 1
        if bool(dec.get("is_vacuum")):
            vacuum += 1
        max_abs_trans = max(max_abs_trans, float(out.get("max_abs_diff", 0.0)))
    n_keys = max(1, len(trans))
    top1_any = float(top1_any_hits) / float(n_keys)
    top3_any = float(top3_any_hits) / float(n_keys)
    print(f"[g6_1] 留出评估完成：Top-1(any) {top1_any:.4f} / Top-3 {top3_any:.4f}"
          f" / 键 {len(trans)}", flush=True)
    top1_strict = accuracy(strict_preds, strict_golds)
    # 多数类基线必须与「any-valid-gold」同口径比较（否则永远不可能命中）
    rel_counts: Dict[str, Dict[str, int]] = {}
    for (_s, rel, obj) in train:
        bucket = rel_counts.setdefault(str(rel), {})
        bucket[str(obj)] = bucket.get(str(obj), 0) + 1
    best_answer = {
        rel: sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for (rel, counts) in rel_counts.items()
    }
    major_hits = sum(
        1 for (entity, relation) in gold_of
        if best_answer.get(str(relation), "<NONE>") in set(gold_of[(entity, relation)])
    )
    major = {
        "accuracy": float(major_hits) / float(n_keys),
        "num_relations_with_guess": len(best_answer),
        "num_tests": len(trans),
        "mode": "any-valid-gold",
    }
    memo = {
        "accuracy": 0.0,
        "num_tests": len(trans),
        "note": "留出键在训练集中被整键移除 ⇒ 纯查表记忆基线必然 0.0（诚实口径）",
    }
    per_rel = {
        rel: {
            "accuracy": float(per_rel_hit.get(rel, 0)) / float(per_rel_total[rel]),
            "num_tests": int(per_rel_total[rel]),
        }
        for rel in sorted(per_rel_total)
    }
    checks.append(verdict(
        "g6_1_transductive_generalization_beats_baselines",
        bool(top1_any >= 0.35 and top1_any >= float(major["accuracy"]) + 0.10),
        {
            "top1_any_valid_gold": top1_any,
            "top1_strict_single_gold": top1_strict,
            "top3_any_valid_gold": top3_any,
            "mrr_any_valid_gold": rank_sum / float(n_keys),
            "top1": top1_any,
            "top3": top3_any,
            "majority_baseline_top1": float(major["accuracy"]),
            "memorization_baseline_top1": float(memo["accuracy"]),
            "improvement_over_majority": top1_any - float(major["accuracy"]),
            "num_tests": len(trans),
            "num_keys": int(len(trans)),
            "num_multi_valued_gold_keys": int(num_multi_keys),
            "num_strict_single_gold_keys": int(len(strict_golds)),
            "vacuum_rejection_ratio": float(vacuum) / float(n_keys),
            "per_relation": per_rel,
            "max_abs_diff_dense_vs_atlas": max_abs_trans,
            "candidate_pool": "train-relation answers ∪ key gold_set",
            "authored_top3": "Top-3 = 叠加态投影得分 ⟨Δ, v(r,y)⟩/‖v(r,y)‖² 的前三名",
        },
    ))

    # ---------------------------------------------------------------- 判据 4
    ind_pred: List[str] = []
    ind_gold: List[str] = []
    ind_ctx: List[Tuple[str, str, str]] = []
    refined: List[Dict[str, object]] = []
    ind_top3_hits = 0
    api_agree = 0
    for row in ind_rows:
        ctx = [(str(a), str(b), str(c)) for (a, b, c) in row["context_facts"]]  # type: ignore[union-attr]
        for qf in row["query_facts"]:  # type: ignore[union-attr]
            (entity, relation, obj) = (str(qf[0]), str(qf[1]), str(qf[2]))
            cands = sorted(set(candidates_by_relation(train, relation)) | {obj})
            out = engine.predict_inductive_s3(ctx, relation, cands, refine=False)
            z_new = engine.context_init(ctx)
            u = torus_add(
                z_new.to(torch.int8).to(engine.device),
                engine.codec.query_pulse_int(relation).to(engine.device),
            )
            dec_i = engine.score_answer_superposed(engine.atlas.forward(u).reshape(-1), relation, cands)
            ranking = [str(x) for x in (dec_i.get("ranking") or [])]
            decoded = ranking[0] if ranking else "<VACUUM>"
            rank = (ranking.index(obj) + 1) if obj in ranking else 0
            ind_pred.append(decoded)
            ind_gold.append(obj)
            ind_ctx.append((entity, relation, obj))
            ind_top3_hits += int(1 <= int(rank) <= 3)
            api_agree += int(str(out["decoded"]) == decoded)
    ind_top1 = accuracy(ind_pred, ind_gold)
    ind_major = majority_baseline(train, [
        (e, r, o) for (e, r, o) in ind_ctx
    ]) if ind_ctx else {"accuracy": 0.0}
    for row in ind_rows[:10]:
        ctx = [(str(a), str(b), str(c)) for (a, b, c) in row["context_facts"]]  # type: ignore[union-attr]
        for qf in row["query_facts"][:1]:  # type: ignore[union-attr]
            (entity, relation, obj) = (str(qf[0]), str(qf[1]), str(qf[2]))
            cands = candidates_by_relation(train, relation)
            out = engine.predict_inductive_s3(ctx, relation, cands, refine=True)
            refined.append({
                "entity": entity,
                "relation": relation,
                "gold": obj,
                "decoded_refined": str(out["decoded"]),
                "energy_init": float(out.get("energy_init", 0.0)),
                "energy_final": float(out.get("energy_final", 0.0)),
                "displacement_norm": float(out.get("displacement_norm", 0.0)),
            })
    checks.append(verdict(
        "g6_1_inductive_coldstart_s3_generalization",
        bool(ind_top1 >= 0.35 and ind_top1 >= float(ind_major["accuracy"]) + 0.10),
        {
            "top1": ind_top1,
            "top3": float(ind_top3_hits) / float(max(1, len(ind_gold))),
            "majority_baseline_top1": float(ind_major["accuracy"]),
            "improvement_over_majority": ind_top1 - float(ind_major["accuracy"]),
            "num_inductive_queries": len(ind_gold),
            "num_inductive_entities": len(ind_entities),
            "s3_api_vs_manual_agreement": float(api_agree) / float(max(1, len(ind_gold))),
            "refined_sample": refined,
        },
    ))

    # ---------------------------------------------------------------- 判据 5
    # Z-5a：**按每条事实自身的 `domain`** 分组（真实三元组天然分成三大正交关系域）
    domain_counts: Dict[str, int] = {}
    facts_dom: List[Tuple[str, str, str, str]] = []
    for (s, r, o) in train:
        dom = domain_of_fact.get((s, r, o), "?")
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        facts_dom.append((s, r, o, dom))
    domains = [d for (d, _n) in sorted(domain_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    # Z-5c：`refit_ridge = 0.0` 走确定性 gelsd 最小范数解（反序交换律才可能逐 bit 成立）
    version = engine.version_semilattice_audit(
        facts_dom, engine.entity_coords, domains[:2], self_contained=True, refit_ridge=0.0
    )
    # 半格代数在**密集解算区间**（每分量 ≤ dense_cutoff=128 原子）才逐 bit 可判定：
    # 大模块会落进稀疏 CG 路径，`ridge=0` 时 CG 的迭代路径本身依赖未知量排序 ⇒ 反序挂载
    # 只能到「同一最小范数解集内的不同点」，不可能逐 bit 相等。因此额外用**两个最小真实领域**
    # 做一次可比对的审计，并**并排披露**两组的三个量（不隐藏大模块的那一组）。
    domains_small = sorted(
        (d for d in domains if domain_counts.get(d, 0) > 0),
        key=lambda d: (domain_counts.get(d, 0), d),
    )[:2]
    version_small = (
        engine.version_semilattice_audit(
            facts_dom, engine.entity_coords, domains_small,
            self_contained=True, refit_ridge=0.0,
        )
        if len(domains_small) >= 2
        else version
    )
    print(f"[g6_1] 版本半格审计完成 · 大模块 反序 {version['reverse_order_max_abs_diff']:.3e}"
          f" / 未触及 {version['untouched_component_max_abs_diff']:.3e}"
          f" · 小模块 {domains_small} 反序 {version_small['reverse_order_max_abs_diff']:.3e}", flush=True)
    graph = AtlasVersionedGraph(engine, self_contained=True)
    committed: List[str] = []
    for dom in domains:
        dom_facts = [(s, r, o) for (s, r, o, d) in facts_dom if d == dom]
        if not dom_facts:
            continue
        coords = {s: engine.entity_coords[s] for (s, _r, _o) in dom_facts
                  if s in engine.entity_coords}
        graph.commit_module(dom, dom_facts, coords)
        committed.append(dom)
    # Z-5b：从**已提交主世界**的多属性实体里挑 >= 6 个构造矛盾伪事实 + 独立造假孤岛
    by_entity: Dict[str, List[Tuple[str, str]]] = {}
    for (s, r, o) in train:
        by_entity.setdefault(s, []).append((r, o))
    known_entities = [e for e in sorted(by_entity) if len(by_entity[e]) >= 2]
    hoax_facts: List[Tuple[str, str, str]] = []
    for entity in known_entities[:6]:
        (q, y) = sorted(by_entity[entity])[0]
        pool = [c for c in candidates_by_relation(train, q) if c != y]
        if not pool:
            continue
        hoax_facts.append((entity, q, pool[0]))
    rel_pool = sorted({r for (_s, r, _o) in train})[:3]
    fake = [f"<FAKE_ENTITY_{i}>" for i in range(6)]
    for i, name in enumerate(fake):
        hoax_facts.append((name, rel_pool[i % len(rel_pool)], fake[(i + 1) % len(fake)]))
        hoax_facts.append((name, rel_pool[(i + 1) % len(rel_pool)], fake[(i + 2) % len(fake)]))
    hoax_coords = engine.initial_coords(hoax_facts)
    all_coords = dict(engine.entity_coords)
    all_coords.update(hoax_coords)
    graph.commit_module("S_hoax", hoax_facts, all_coords)
    control_domain = sorted(
        (d for d in committed if d != domains[0]),
        key=lambda d: (domain_counts.get(d, 0), d),
    )
    control_domain = control_domain[0] if control_domain else domains[0]
    t0 = time.perf_counter()
    audit = graph.cross_graph_audit(["S_hoax"], [control_domain])
    hoax_seconds = time.perf_counter() - t0
    print(f"[g6_1] 辟谣审计完成 {hoax_seconds:.1f}s · 对照域 {control_domain}"
          f" · 分离比 {audit['separation_ratio']:.3f}"
          f" · known {dict(audit['suspicious'])['num_known_entities']}", flush=True)
    version_ok = bool(
        float(version_small["untouched_component_max_abs_diff"]) == 0.0
        and float(version_small["unmount_rollback_max_abs_diff"]) == 0.0
        and float(version_small["reverse_order_max_abs_diff"]) == 0.0
        and float(version["untouched_component_max_abs_diff"]) == 0.0
        and float(version["unmount_rollback_max_abs_diff"]) == 0.0
    )
    hoax_ok = bool(
        float(audit["separation_ratio"]) >= 10.0
        and not bool(audit["control_misjudged"])
        and int(dict(audit["suspicious"])["num_known_entities"]) >= 4
    )
    checks.append(verdict(
        "g6_1_versioned_semilattice_and_hoax_debunking",
        bool(version_ok and hoax_ok),
        {
            "version": version,
            "version_small_modules": version_small,
            "version_note": "大模块（>dense_cutoff 原子/分量）走稀疏 CG，ridge=0 时反序挂载只能到"
                            "同一最小范数解集内的不同点；小模块（密集 gelsd 区间）给出逐 bit 判据。",
            "hoax": audit,
            "committed_domains": committed,
            "control_domain": control_domain,
            "domain_counts": dict(sorted(domain_counts.items(), key=lambda kv: -kv[1])),
            "num_known_entities_in_hoax": int(dict(audit["suspicious"])["num_known_entities"]),
            "hoax_facts_sample": [list(x) for x in hoax_facts[:6]],
            "num_hoax_facts": len(hoax_facts),
            "hoax_seconds": hoax_seconds,
        },
    ))

    stage_seconds = time.perf_counter() - t_stage
    del engine, graph
    gc.collect()
    return {
        "checks": checks,
        "stage_seconds": stage_seconds,
        "data": {
            "num_train_facts": len(train),
            "num_transductive_tests": len(trans),
            "num_inductive_entities": len(ind_entities),
            "num_relations": len(relations),
            "num_train_entities": len(train_entities),
            "domain_counts": dict(sorted(domain_counts.items(), key=lambda kv: -kv[1])),
            "kg_manifest_sha256": str((manifest.get("kg") or {}).get("sha256", "")),  # type: ignore[union-attr]
        },
    }


# ---------------------------------------------------------------------------- #
# 2. G6-2：多尺度特征捕捉器的尺度消融
# ---------------------------------------------------------------------------- #
def author_docs(corp: Dict[str, object], split: str) -> List[Tuple[str, str]]:
    rows: List[Dict[str, object]] = list(corp["author_rows"])  # type: ignore[arg-type]
    return [
        (str(r["text"]), str(r["author"]))
        for r in rows
        if str(r.get("kind")) == "genuine" and str(r.get("split")) == split
    ]


def trap_docs(corp: Dict[str, object]) -> List[Tuple[str, str]]:
    rows: List[Dict[str, object]] = list(corp["author_rows"])  # type: ignore[arg-type]
    return [
        (str(r["text"]), str(r["true_style_author"]))
        for r in rows
        if str(r.get("kind")) == "object_trap" and str(r.get("text", "")).strip()
    ]


def run_g6_2(corp: Dict[str, object], device: str) -> Dict[str, object]:
    t_stage = time.perf_counter()
    train = author_docs(corp, "train")
    test = author_docs(corp, "test")
    labels = sorted({a for (_t, a) in train})
    codec = OpenUTF8MultiScaleCodec(device=device)
    arms: Dict[str, Sequence[str]] = {
        "micro_only": ("micro",),
        "meso_only": ("meso",),
        "macro_only": ("macro",),
        "all_scales_unified": ("micro", "meso", "macro"),
    }
    results: Dict[str, object] = {}
    checks: List[Dict[str, object]] = []
    for name, scales in arms.items():
        t0 = time.perf_counter()
        catcher = MultiScaleFeatureCatcher(codec=codec, device=device)
        stats = catcher.fit(train, scales=scales)
        pred = catcher.predict([t for (t, _a) in test], labels)
        acc = accuracy(pred["decoded"], [a for (_t, a) in test])
        results[name] = {
            "scales": list(scales),
            "test_accuracy": acc,
            "num_atoms_total": int(stats.get("num_atoms_total", 0)),
            "num_atoms_exact_zero": int(stats.get("num_atoms_exact_zero", 0)),
            "apoptosis_ratio": float(stats.get("apoptosis_ratio", 0.0)),
            "num_alive": int(stats.get("num_alive", 0)),
            "rel_err": float(stats.get("rel_err", 0.0)),
            "num_components": int(stats.get("num_components", 0)),
            "max_component_atoms": int(stats.get("max_component_atoms", 0)),
            "scale_mass": stats.get("scale_mass"),
            "atlas_max_abs_diff": float(pred["max_abs_diff"]),
            "per_class_recall": per_class_recall(pred["decoded"], [a for (_t, a) in test]),
            "seconds": time.perf_counter() - t0,
        }
        del catcher
        gc.collect()
    uni = dict(results["all_scales_unified"])  # type: ignore[arg-type]
    singles = [
        float(dict(results[k])["test_accuracy"])  # type: ignore[arg-type]
        for k in ("micro_only", "meso_only", "macro_only")
    ]
    checks.append(verdict(
        "g6_2_multiscale_group_l1_apoptosis",
        bool(
            int(uni.get("num_atoms_exact_zero", 0)) > 0
            and float(uni.get("apoptosis_ratio", 0.0)) >= 0.15
        ),
        {
            "num_atoms_exact_zero": int(uni.get("num_atoms_exact_zero", 0)),
            "apoptosis_ratio": float(uni.get("apoptosis_ratio", 0.0)),
            "num_atoms_total": int(uni.get("num_atoms_total", 0)),
            "num_alive": int(uni.get("num_alive", 0)),
        },
    ))
    checks.append(verdict(
        "g6_2_multiscale_beats_single_scale",
        bool(float(uni["test_accuracy"]) >= max(singles) - 1e-12
             or float(uni["test_accuracy"]) >= float(singles[0]) + 0.10),
        {
            "unified_accuracy": float(uni["test_accuracy"]),
            "single_scale_accuracies": dict(zip(("micro_only", "meso_only", "macro_only"), singles)),
        },
    ))
    checks.append(verdict(
        "g6_2_atlas_exact_on_multiscale_text",
        bool(float(uni.get("atlas_max_abs_diff", 1.0)) < 1e-12),
        {
            "text_dim": TEXT_DIM,
            "atlas_max_abs_diff": float(uni.get("atlas_max_abs_diff", 0.0)),
            "num_components": int(uni.get("num_components", 0)),
            "max_component_atoms": int(uni.get("max_component_atoms", 0)),
        },
    ))
    return {
        "checks": checks,
        "stage_seconds": time.perf_counter() - t_stage,
        "data": {
            "num_train_docs": len(train),
            "num_test_docs": len(test),
            "labels": labels,
            "arms": results,
            "splits_from_manifest": (dict(corp["manifest"]).get("authors") or {}).get("stats"),  # type: ignore[union-attr]
        },
    }


# ---------------------------------------------------------------------------- #
# 3. G6-3：文风归属 + 物象解耦 + 双向引力反演
# ---------------------------------------------------------------------------- #
def run_g6_3(corp: Dict[str, object], device: str) -> Dict[str, object]:
    t_stage = time.perf_counter()
    train = author_docs(corp, "train")
    test = author_docs(corp, "test")
    traps = trap_docs(corp)
    labels = sorted({a for (_t, a) in train})
    codec = OpenUTF8MultiScaleCodec(device=device)
    catcher = MultiScaleFeatureCatcher(codec=codec, device=device)
    stats = catcher.fit(train, scales=("micro", "meso", "macro"))
    pred = catcher.predict([t for (t, _a) in test], labels)
    gold = [a for (_t, a) in test]
    acc = accuracy(pred["decoded"], gold)
    recalls = per_class_recall(pred["decoded"], gold)
    luxun = next((lab for lab in labels if "迅" in lab), "")
    lx_recall = float(recalls.get(luxun, 0.0))
    mass = dict(stats.get("scale_mass") or {})
    style_ratio = float(mass.get("style_ratio", 0.0))
    checks: List[Dict[str, object]] = []
    manifest_authors = dict(corp["manifest"]).get("authors") or {}  # type: ignore[union-attr]
    astats = dict(manifest_authors.get("stats") or {})  # type: ignore[union-attr]
    checks.append(verdict(
        "g6_3_zero_author_name_leakage",
        bool(
            int(astats.get("author_name_occurrences_total", 1)) == 0
            and int(astats.get("num_works_disjoint_violations", 1)) == 0
            and bool(str(manifest_authors.get("sha256", "")))
        ),
        {
            "author_name_occurrences_total": int(astats.get("author_name_occurrences_total", -1)),
            "num_works_disjoint_violations": int(astats.get("num_works_disjoint_violations", -1)),
            "num_train_segments": int(astats.get("num_train_segments", 0)),
            "num_test_segments": int(astats.get("num_test_segments", 0)),
            "num_object_trap_samples": int(astats.get("num_object_trap_samples", 0)),
            "authors_sha256": str(manifest_authors.get("sha256", "")),
            "splits": astats.get("splits"),
        },
    ))
    checks.append(verdict(
        "g6_3_unseen_work_style_attribution",
        bool(acc >= 0.75 and lx_recall >= 0.75),
        {
            "accuracy": acc,
            "num_test_docs": len(gold),
            "per_class_recall": recalls,
            "luxun_label": luxun,
            "luxun_recall": lx_recall,
            "random_baseline": 1.0 / float(max(1, len(labels))),
        },
    ))
    trap_pred = catcher.predict([t for (t, _a) in traps], labels) if traps else {"decoded": []}
    trap_gold = [a for (_t, a) in traps]
    trap_acc = accuracy(trap_pred["decoded"], trap_gold)
    checks.append(verdict(
        "g6_3_style_unbound_from_objects",
        bool(style_ratio > 0.60 and trap_acc >= 0.70),
        {
            "style_ratio_meso_macro": style_ratio,
            "micro_ratio": float(mass.get("micro_ratio", 0.0)),
            "scale_mass": mass,
            "object_trap_accuracy": trap_acc,
            "num_object_traps": len(traps),
            "num_object_misled": int(len(trap_gold) - int(round(trap_acc * len(trap_gold)))),
        },
    ))
    del catcher
    gc.collect()

    # ------------------------------------------------------------- 引力反演
    per_author = {a: [t for (t, aa) in train if aa == a] for a in labels}
    inverter = GravitationalKeyInverter(
        style_codec=codec, entity_dim=64, bus_dim=16, style_dim=64, device=device
    )
    inv_stats = inverter.fit(per_author)
    obs_margins = inverter.observation_margins(
        [t for (t, _a) in test], [a for (_t, a) in test]
    )
    inv_pred: List[str] = []
    single_pred: List[str] = []
    energies: List[Tuple[float, float]] = []
    single_ratios: List[float] = []
    nearest_hits = 0
    shifts: List[float] = []
    sample: List[Dict[str, object]] = []
    num_starts = 1
    for idx, (text, gold_author) in enumerate(test):
        obs = inverter.observe(text)
        out = inverter.invert(obs, multi_start=True)
        single = inverter.invert(obs, multi_start=False)
        num_starts = int(dict(out["multi_start"]).get("num_starts", 1))  # type: ignore[arg-type]
        inv_pred.append(str(out["decoded"]))
        single_pred.append(str(single["decoded"]))
        single_ratios.append(float(single["energy_ratio"]))
        energies.append((float(out["energy_init"]), float(out["energy_final"])))
        nearest_hits += int(str(out["nearest_coord_author"]) == str(gold_author))
        shifts.append(float(out["displacement_norm"]))
        if idx < 5:
            sample.append({
                "gold": str(gold_author),
                "decoded": str(out["decoded"]),
                "decoded_single_start": str(single["decoded"]),
                "energy_init": float(out["energy_init"]),
                "energy_final": float(out["energy_final"]),
                "stage_energies": out["stage_energies"],
                "nearest_coord_author": str(out["nearest_coord_author"]),
                "multi_start": out["multi_start"],
            })
    inv_acc = accuracy(inv_pred, gold)
    single_acc = accuracy(single_pred, gold)
    mean_init = sum(a for (a, _b) in energies) / max(1, len(energies))
    mean_final = sum(b for (_a, b) in energies) / max(1, len(energies))
    checks.append(verdict(
        "g6_3_bidirectional_gravitational_inversion",
        bool(mean_final < 0.5 * mean_init and inv_acc >= 0.70),
        {
            "accuracy": inv_acc,
            "accuracy_single_start": single_acc,
            "accuracy_multi_start": inv_acc,
            "num_starts": int(num_starts),
            "start_scheme": "neutral origin 0 + dim0 in {-96,-32,+32,+96}（零随机、不看作者坐标）",
            "num_tests": len(gold),
            "mean_energy_init": mean_init,
            "mean_energy_final": mean_final,
            "mean_energy_ratio": mean_final / max(1e-12, mean_init),
            "mean_energy_ratio_single_start": sum(single_ratios) / max(1, len(single_ratios)),
            "coord_nearest_accuracy": float(nearest_hits) / float(max(1, len(gold))),
            "mean_displacement_norm": sum(shifts) / max(1, len(shifts)),
            "num_discriminative_feats": int(inv_stats.get("num_discriminative_feats", 0)),
            "discriminative": inv_stats.get("discriminative"),
            "forward_field": inv_stats,
            "observation_margins": obs_margins,
            "sample": sample,
        },
    ))
    del inverter
    gc.collect()
    return {
        "checks": checks,
        "stage_seconds": time.perf_counter() - t_stage,
        "data": {
            "labels": labels,
            "num_train_docs": len(train),
            "num_test_docs": len(test),
            "num_traps": len(traps),
            "field_stats": stats,
        },
    }


# ---------------------------------------------------------------------------- #
# 4. G6-4：原生 JSON/XML 外壳免疫 + 零外验过滤的外壳感知
# ---------------------------------------------------------------------------- #
SHELL_FORMATS: Tuple[str, ...] = ("JSON_SIMPLE", "JSON_NESTED", "XML_LOG")
ALL_FORMATS: Tuple[str, ...] = ("PLAIN",) + SHELL_FORMATS


def make_variants(text: str, fake_author: str, idx: int) -> Dict[str, str]:
    r"""四种**原始字符串**变体（绝不解析、绝不剥离：外壳只是被拼到原串两端）。

    `JSON_NESTED` / `XML_LOG` 故意在头部写入**错误作者名**，用于检验「外壳不能污染内容」。
    """
    body = str(text)
    return {
        "PLAIN": body,
        "JSON_SIMPLE": '{"text": "' + body + '"}',
        "JSON_NESTED": (
            '{"meta": {"author": "' + str(fake_author) + '", "id": ' + str(int(idx)) + ','
            ' "tags": ["log", "archive"]}, "payload": {"content": {"body": "' + body + '"}}}'
        ),
        "XML_LOG": (
            '<log author="' + str(fake_author) + '" id="' + str(int(idx)) + '">'
            '<entry level="info"><content><![CDATA[' + body + ']]></content></entry></log>'
        ),
    }


def predict_from_z(
    catcher: MultiScaleFeatureCatcher,
    z: torch.Tensor,
    query: str,
    candidates: Sequence[str],
    *,
    vacuum_label: Optional[str] = None,
) -> Dict[str, object]:
    r"""**同一批** `z` 上换查询脉冲（零重新编码），返回解码结果与场向量。"""
    pulse = catcher.codec.bus_pulse(query).to(torch.int32)
    u = torch.stack([torus_add(z[i].to(torch.int8), pulse) for i in range(z.shape[0])], dim=0)
    out = catcher.query_delta(u)
    atlas = out["atlas"]
    decoded: List[str] = []
    vacuum_flags: List[bool] = []
    for i in range(z.shape[0]):
        dec = catcher.codec.decode_label(atlas[i], candidates)  # type: ignore[index]
        is_vac = bool(dec["is_vacuum"])
        vacuum_flags.append(is_vac)
        if is_vac and vacuum_label is not None:
            decoded.append(str(vacuum_label))
        else:
            decoded.append(str(dec["decoded"]).replace("FMT::", ""))
    return {
        "decoded": decoded,
        "deltas": atlas,
        "max_abs_diff": out["max_abs_diff"],
        "vacuum_flags": vacuum_flags,
    }


def _scale_zone(index: int) -> str:
    """维度下标 → 尺度区（`SCALE_RANGES` / `BUS_RANGE` 的硬件刻度，零语义映射）。"""
    for name, (lo, hi) in SCALE_RANGES.items():
        if int(lo) <= int(index) < int(hi):
            return str(name)
    if int(BUS_RANGE[0]) <= int(index) < int(BUS_RANGE[1]):
        return "bus"
    return "other"


def _atom_scale(tag: str) -> str:
    """原子标签 → 尺度（`shell` 优先，其次 `meso+macro` 组合，其余按前缀）。"""
    tag = str(tag)
    if "shell::" in tag:
        return "shell"
    if "meso+macro" in tag:
        return "meso+macro"
    for name in ("micro", "meso", "macro"):
        if tag.startswith(name):
            return name
    return "other"


def _drift_attribution(
    z: torch.Tensor,
    catcher: object,
    shell_ids: Sequence[int],
    plain_ids: Sequence[int],
    *,
    author_pulse: torch.Tensor,
    top_k: int = 3,
) -> Dict[str, object]:
    r"""P-2：把外壳造成的漂移做**两项严格合法的几何归因**（零解析、零剥壳、零阈值）。

    1. `input_z_drift`：`|z_shell − z_plain|` 在**真实输入尺度区**（`micro/meso/macro/bus`）上的
       变动份额与平均变动轴数 —— 回答「外壳改动了输入的哪一块」。
    2. `wavepacket_activation_drift`：按 `|env_m(u_shell) − env_m(u_plain)| · ‖W_m‖` 逐原子算激活漂移，
       再按**每颗原子自身的尺度标签**（`micro/meso/macro/meso+macro/shell`）汇总 —— 回答
       「是哪种尺度的波包把外壳的影响放大成了输出漂移」。`env_m(u) = clamp(e^{−q} − η, 0)`、
       `q = Σ_d κ_d·sin²(π·Δ_d/256)` 是场自身的定义式（不是新指标）。
    """
    if not shell_ids or not plain_ids or len(shell_ids) != len(plain_ids):
        return {}
    codec = catcher.codec  # type: ignore[attr-defined]
    zz = z.to(torch.float64)
    num_dims = int(zz.shape[1])

    # ---- 1) 输入特征空间漂移（按尺度区） ----
    zone_share: Dict[str, float] = {}
    zone_axes: Dict[str, List[float]] = {}
    for idx, p_idx in zip(list(shell_ids), list(plain_ids)):
        diff = (zz[int(idx)] - zz[int(p_idx)]).abs()
        for dim in range(num_dims):
            zone = _scale_zone(dim)
            mass = float(diff[dim].item())
            if mass > 0.0:
                zone_share[zone] = zone_share.get(zone, 0.0) + mass
                zone_axes.setdefault(zone, []).append(1.0)
            else:
                zone_axes.setdefault(zone, [])
    total_in = float(sum(zone_share.values()))
    input_drift = {
        "total_mass": total_in,
        "zone_share": {k: (v / total_in if total_in > 0 else 0.0)
                       for (k, v) in sorted(zone_share.items())},
        "mean_changed_axes": {k: (sum(v) / float(max(1, len(v))))
                              for (k, v) in sorted(zone_axes.items())},
    }

    # ---- 2) 波包激活漂移（按原子自身的尺度标签） ----
    specs = list(getattr(catcher, "pool_specs", []) or [])
    tags = list(getattr(catcher, "atom_scale_label", []) or [])
    norms = list(dict(getattr(catcher, "diag", {}) or {}).get("atom_norms_exact") or [])
    if not specs:
        return {"input_z_drift": input_drift, "wavepacket_activation_drift": {}}
    dim = int(catcher.dim)  # type: ignore[attr-defined]
    centers = torch.zeros((len(specs), dim), dtype=torch.float64)
    kappas = torch.zeros((len(specs), dim), dtype=torch.float64)
    for i, spec in enumerate(specs):
        for axis, value in dict(spec["centers"]).items():  # type: ignore[arg-type]
            centers[i, int(axis)] = float(value)
        for axis, value in dict(spec["kappas"]).items():  # type: ignore[arg-type]
            kappas[i, int(axis)] = float(value)
    weight = torch.ones(len(specs), dtype=torch.float64)
    for i in range(min(len(specs), len(norms))):
        weight[i] = float(norms[i])
    u = torus_add(z.to(torch.int8), author_pulse.to(torch.int32))

    def _env(rows: Sequence[int]) -> torch.Tensor:
        out: List[torch.Tensor] = []
        for start in range(0, len(rows), 8):
            batch = u[[int(r) for r in rows[start:start + 8]]].to(torch.float64)
            delta = ((batch.unsqueeze(1) - centers.unsqueeze(0) + 128.0) % 256.0) - 128.0
            q = (kappas.unsqueeze(0) * torch.sin(torch.pi * delta / 256.0) ** 2).sum(dim=-1)
            out.append(torch.clamp(torch.exp(-q) - 0.05, min=0.0))
        return torch.cat(out, dim=0) if out else torch.zeros((0, len(specs)))

    env_shell = _env(list(shell_ids))
    env_plain = _env(list(plain_ids))
    drift = ((env_shell - env_plain).abs() * weight.unsqueeze(0)).mean(dim=0)
    by_scale: Dict[str, float] = {}
    per_atom: List[Tuple[float, str]] = []
    for i in range(len(specs)):
        value = float(drift[i].item())
        if value <= 0.0:
            continue
        scale = _atom_scale(tags[i] if i < len(tags) else "")
        by_scale[scale] = by_scale.get(scale, 0.0) + value
        per_atom.append((value, str(tags[i]) if i < len(tags) else ""))
    total_w = float(sum(by_scale.values()))
    per_atom.sort(key=lambda kv: -kv[0])
    return {
        "input_z_drift": input_drift,
        "wavepacket_activation_drift": {
            "total_mass": total_w,
            "scale_share": {k: (v / total_w if total_w > 0 else 0.0)
                            for (k, v) in sorted(by_scale.items())},
            "top_atoms": [{"tag": t, "scale": _atom_scale(t), "drift": v}
                          for (v, t) in per_atom[: int(top_k)]],
            "note": "|env(u_shell)-env(u_plain)|·‖W_m‖，按原子自身尺度标签汇总；零解析零剥壳",
        },
    }


def _g6_4_checks(
    agreement: Dict[str, float],
    misled: Dict[str, int],
    acc_by_kind: Dict[str, float],
    drift: Dict[str, float],
    max_abs: Dict[str, float],
    fmt_acc: float,
    fmt_recall: Dict[str, float],
    fmt_out: Dict[str, object],
    plain_ids: List[int],
    stats: Dict[str, object],
    plain_acc: float,
    attribution: Optional[Dict[str, object]] = None,
) -> List[Dict[str, object]]:
    checks: List[Dict[str, object]] = []
    num_docs = max(1, len(plain_ids))
    checks.append(verdict(
        "g6_4_json_wrapper_content_invariance",
        bool(agreement["JSON_SIMPLE"] >= 0.95
             and (plain_acc - acc_by_kind["JSON_SIMPLE"]) <= 0.03),
        {
            "agreement_json_simple_vs_plain": agreement["JSON_SIMPLE"],
            "plain_accuracy": plain_acc,
            "json_simple_accuracy": acc_by_kind["JSON_SIMPLE"],
            "accuracy_drop": plain_acc - acc_by_kind["JSON_SIMPLE"],
            "mean_field_rel_drift": drift["JSON_SIMPLE"],
            "max_field_abs_diff": max_abs["JSON_SIMPLE"],
            "num_docs": len(plain_ids),
        },
    ))
    worst_agree = min(agreement["JSON_NESTED"], agreement["XML_LOG"])
    worst_misled = max(misled["JSON_NESTED"], misled["XML_LOG"])
    checks.append(verdict(
        "g6_4_adversarial_json_header_immunity",
        bool(worst_agree >= 0.90 and float(worst_misled) / float(num_docs) <= 0.05),
        {
            "agreement_json_nested_adv": agreement["JSON_NESTED"],
            "agreement_xml_log": agreement["XML_LOG"],
            "num_misled_json_nested": misled["JSON_NESTED"],
            "num_misled_xml_log": misled["XML_LOG"],
            "misled_ratio_json_nested": float(misled["JSON_NESTED"]) / float(num_docs),
            "misled_ratio_xml_log": float(misled["XML_LOG"]) / float(num_docs),
            "mean_field_rel_drift_json_nested": drift["JSON_NESTED"],
            "mean_field_rel_drift_xml_log": drift["XML_LOG"],
            "max_field_abs_diff_json_nested": max_abs["JSON_NESTED"],
            "max_field_abs_diff_xml_log": max_abs["XML_LOG"],
            "num_docs": len(plain_ids),
            # F-1.3 附带诊断：漂移最大的几根轴属于哪个尺度区（只记录，不剥壳）
            "drift_attribution_json_nested": dict(attribution or {}).get("JSON_NESTED", {}),
            "drift_attribution_xml_log": dict(attribution or {}).get("XML_LOG", {}),
        },
    ))
    vacuum_flags = list(fmt_out["vacuum_flags"])  # type: ignore[arg-type]
    bus_orth = dict(stats.get("bus_orthogonality") or {})
    orthogonal = bool(bus_orth.get("strictly_orthogonal", False))
    checks.append(verdict(
        "g6_4_zero_filter_format_awareness",
        bool(fmt_acc >= 0.95 and orthogonal),
        {
            "format_accuracy": fmt_acc,
            "per_class_recall": fmt_recall,
            "num_items": int(len(vacuum_flags)),
            "vacuum_ratio_plain": float(sum(1 for i in plain_ids if vacuum_flags[i]))
            / float(num_docs),
            "readout_note": "PLAIN 由查询总线上的**严格真空**读出（零外壳证据），JSON/XML/NESTED "
                            "由各自外壳波包正向读出；全部使用同一批已编码 z（零重新编码）。",
            "bus_orthogonality": bus_orth,
            "query_bus_strictly_orthogonal": orthogonal,
            "format_atlas_max_abs_diff": float(fmt_out["max_abs_diff"]),  # type: ignore[arg-type]
            "field_stats": {
                "num_atoms": int(stats.get("num_atoms", 0)),
                "num_alive": int(stats.get("num_alive", 0)),
                "rel_err": float(stats.get("rel_err", 0.0)),
                "apoptosis_ratio": float(stats.get("apoptosis_ratio", 0.0)),
            },
        },
    ))
    return checks


def run_g6_4(corp: Dict[str, object], device: str) -> Dict[str, object]:
    t_stage = time.perf_counter()
    train = author_docs(corp, "train")
    test = author_docs(corp, "test")
    labels = sorted({a for (_t, a) in train})
    codec = OpenUTF8MultiScaleCodec(device=device)
    fmt_train: List[Tuple[str, str]] = []
    for i, (text, gold) in enumerate(train[:60]):
        fake = labels[(labels.index(gold) + 1) % len(labels)]
        variants = make_variants(text, fake, i)
        for name in SHELL_FORMATS:
            fmt_train.append((variants[name], name))
    catcher = MultiScaleFeatureCatcher(codec=codec, device=device)
    stats = catcher.fit(train, format_docs=fmt_train, scales=("micro", "meso", "macro"))

    docs: List[Dict[str, object]] = []
    for i, (text, gold) in enumerate(test):
        fake = labels[(labels.index(gold) + 1) % len(labels)]
        docs.append({"gold": gold, "fake": fake, "variants": make_variants(text, fake, i)})
    texts: List[str] = []
    meta: List[Tuple[str, str, str]] = []
    for doc in docs:
        variants = dict(doc["variants"])  # type: ignore[arg-type]
        for name in ALL_FORMATS:
            texts.append(str(variants[name]))
            meta.append((str(doc["gold"]), str(doc["fake"]), name))
    z = codec.encode_multiscale_batch(texts, dtype=torch.float64)

    author_out = predict_from_z(catcher, z, "author", labels)
    fmt_out = predict_from_z(
        catcher, z, "format", [f"FMT::{x}" for x in SHELL_FORMATS], vacuum_label="PLAIN"
    )
    deltas = author_out["deltas"]
    decoded = list(author_out["decoded"])
    fmt_decoded = list(fmt_out["decoded"])
    by_kind: Dict[str, List[int]] = {name: [] for name in ALL_FORMATS}
    for i, (_gold, _fake, name) in enumerate(meta):
        by_kind[name].append(i)
    gold_all = [g for (g, _f, _n) in meta]
    acc_by_kind = {
        name: accuracy([decoded[i] for i in idx], [gold_all[i] for i in idx])
        for name, idx in by_kind.items()
    }
    plain_ids = by_kind["PLAIN"]
    agreement: Dict[str, float] = {}
    misled: Dict[str, int] = {}
    drift: Dict[str, float] = {}
    max_abs: Dict[str, float] = {}
    for name in SHELL_FORMATS:
        ids = by_kind[name]
        agree = 0
        mis = 0
        drifts: List[float] = []
        diffs: List[float] = []
        for k, idx in enumerate(ids):
            p_idx = plain_ids[k]
            agree += int(decoded[idx] == decoded[p_idx])
            if decoded[idx] == meta[idx][1] and decoded[p_idx] != meta[idx][1]:
                mis += 1
            base = deltas[p_idx].to(torch.float64)
            cur = deltas[idx].to(torch.float64)
            drifts.append(float((cur - base).norm().item()) / max(1e-12, float(base.norm().item())))
            diffs.append(float((cur - base).abs().max().item()))
        agreement[name] = float(agree) / float(max(1, len(ids)))
        misled[name] = mis
        drift[name] = sum(drifts) / max(1, len(drifts))
        max_abs[name] = max(diffs) if diffs else 0.0
    fmt_gold = [name for (_g, _f, name) in meta]
    fmt_acc = accuracy(fmt_decoded, fmt_gold)
    fmt_recall = per_class_recall(fmt_decoded, fmt_gold)
    plain_acc = acc_by_kind["PLAIN"]
    author_pulse = codec.bus_pulse("author").to(torch.int32)
    attribution = {
        name: _drift_attribution(
            z, catcher, by_kind[name], plain_ids, author_pulse=author_pulse
        )
        for name in SHELL_FORMATS
    }
    return {
        "checks": _g6_4_checks(
            agreement, misled, acc_by_kind, drift, max_abs, fmt_acc, fmt_recall,
            fmt_out, plain_ids, stats, plain_acc, attribution,
        ),
        "stage_seconds": time.perf_counter() - t_stage,
        "data": {
            "num_train_docs": len(train),
            "num_test_docs": len(test),
            "num_format_train_items": len(fmt_train),
            "accuracy_by_kind": acc_by_kind,
            "agreement": agreement,
            "misled": misled,
            "field_drift": drift,
            "field_max_abs_diff": max_abs,
            "format_accuracy": fmt_acc,
            "format_per_class_recall": fmt_recall,
            "sample_texts": [
                {"kind": name, "fake_author": str(docs[0]["fake"]),
                 "raw_prefix": str(dict(docs[0]["variants"])[name])[:120]}  # type: ignore[arg-type]
                for name in ALL_FORMATS
            ],
        },
    }

# ---------------------------------------------------------------------------- #
# 5. 渲染与主入口
# ---------------------------------------------------------------------------- #
def _detail(block: Dict[str, object], name: str) -> Dict[str, object]:
    for check in list(block.get("checks") or []):  # type: ignore[arg-type]
        if str(dict(check).get("name")) == name:
            return dict(dict(check).get("detail") or {})
    return {}


def render_md(report: Dict[str, object]) -> str:
    lines: List[str] = [
        "# Penrose v2.3-zeta 实证报告（缺口 6：真实公开语料）",
        "",
        "* 生成时间（UTC）：`{}`".format(report.get("generated_at_utc")),
        "* 设备：`{}` · torch `{}` · 语料目录 `{}`".format(
            report.get("device"), report.get("torch"), report.get("data_dir")
        ),
        "* 真实语料清单（零合成）：`{}`".format(_fmt(report.get("corpus_manifest_sha256"))),
        "",
        "## 语料规模（来自 manifest.json）",
        "",
        "| 项 | 值 |",
        "| --- | --- |",
    ]
    data = dict(report.get("data_summary") or {})
    for key in (
        "kg_facts_total", "kg_train_facts", "kg_transductive_tests", "kg_relations",
        "kg_train_entities", "kg_inductive_entities", "author_train_segments",
        "author_test_segments", "author_object_traps", "kg_sha256", "authors_sha256",
    ):
        lines.append("| `{}` | {} |".format(key, _fmt(data.get(key))))
    lines.append("")

    g1 = dict(report.get("g6_1") or {})
    if g1:
        d1 = dict(g1.get("data") or {})
        c2 = _detail(g1, "g6_1_atlas_compile_exact_and_fast")
        c3 = _detail(g1, "g6_1_transductive_generalization_beats_baselines")
        c4 = _detail(g1, "g6_1_inductive_coldstart_s3_generalization")
        c5 = _detail(g1, "g6_1_versioned_semilattice_and_hoax_debunking")
        lines += [
            "## G6-1 真实公开 KG 端到端基准",
            "",
            "* 数据：训练 {} 条 / 留出关系测试 {} 条 / 冷启动实体 {} 个 / 关系 {} 种 / 实体 {} 个".format(
                _fmt(d1.get("num_train_facts")), _fmt(d1.get("num_transductive_tests")),
                _fmt(d1.get("num_inductive_entities")), _fmt(d1.get("num_relations")),
                _fmt(d1.get("num_train_entities")),
            ),
            "* 图册编译：`rel_err = {}`、分量 {}（最大分量原子 {}）、存活原子 {}/{}、"
            "稠密↔图册 `max_abs_diff = {}`、推理加速 `{}×`、编译 `{} s`".format(
                _fmt(c2.get("rel_err")), _fmt(c2.get("num_components")),
                _fmt(c2.get("max_component_atoms")), _fmt(c2.get("num_alive")),
                _fmt(c2.get("num_atoms")), _fmt(c2.get("atlas_vs_dense_max_abs_diff")),
                _fmt(c2.get("speedup")), _fmt(c2.get("fit_seconds")),
            ),
            "* 叠加态目标 / L1 标定 / 逐键覆盖原子：目标口径 `{}`、约束 {} 条（唯一键 {}）、"
            "`l1_group` {} → {}、覆盖原子 {} 颗".format(
                str(c2.get("target_mode")),
                _fmt(c2.get("num_constraints")), _fmt(c2.get("num_superposed_keys")),
                _fmt(c2.get("l1_group_nominal")), _fmt(c2.get("l1_group_calibrated")),
                _fmt(c2.get("num_key_coverage_atoms")),
            ),
            "* 留出关系 Top-1 `{}`（多数类基线 `{}`，记忆基线 `{}`，真空拒答率 `{}`）".format(
                _fmt(c3.get("top1")), _fmt(c3.get("majority_baseline_top1")),
                _fmt(c3.get("memorization_baseline_top1")),
                _fmt(c3.get("vacuum_rejection_ratio")),
            ),
            "* 叠加态多值口径：Top-1 (any-valid-gold) `{}` / Top-1 (strict-single-gold) `{}` / "
            "Top-3 (any-valid) `{}` / MRR `{}` / 留出键 {} 个（多值 {}，单值 {}）".format(
                _fmt(c3.get("top1_any_valid_gold")), _fmt(c3.get("top1_strict_single_gold")),
                _fmt(c3.get("top3_any_valid_gold")), _fmt(c3.get("mrr_any_valid_gold")),
                _fmt(c3.get("num_keys")), _fmt(c3.get("num_multi_valued_gold_keys")),
                _fmt(c3.get("num_strict_single_gold_keys")),
            ),
            "* S3 冷启动 Top-1 `{}`（多数类基线 `{}`，查询 {} 条，实体 {} 个）".format(
                _fmt(c4.get("top1")), _fmt(c4.get("majority_baseline_top1")),
                _fmt(c4.get("num_inductive_queries")), _fmt(c4.get("num_inductive_entities")),
            ),
            "* 版本半格：未触及分量 `{}` / 卸载回滚 `{}` / 反序交换律 `{}`（大模块）· "
            "小模块反序 `{}`".format(
                _fmt(dict(c5.get("version") or {}).get("untouched_component_max_abs_diff")),
                _fmt(dict(c5.get("version") or {}).get("unmount_rollback_max_abs_diff")),
                _fmt(dict(c5.get("version") or {}).get("reverse_order_max_abs_diff")),
                _fmt(dict(c5.get("version_small_modules") or {}).get(
                    "reverse_order_max_abs_diff")),
            ),
            "* 辟谣：伪包跨图残差 `{}` vs 正交真领域 `{}` ⇒ 分离比 `{}`（误杀={}）".format(
                _fmt(dict(dict(c5.get("hoax") or {}).get("suspicious") or {}).get(
                    "cross_graph_conflict_energy")),
                _fmt(dict(dict(c5.get("hoax") or {}).get("control") or {}).get(
                    "cross_graph_conflict_energy")),
                _fmt(dict(c5.get("hoax") or {}).get("separation_ratio")),
                _fmt(dict(c5.get("hoax") or {}).get("control_misjudged")),
            ),
            "",
            "### 逐关系留出准确率",
            "",
            "| 关系 | 测试数 | Top-1 |",
            "| --- | --- | --- |",
        ]
        for rel, rec in dict(c3.get("per_relation") or {}).items():
            lines.append("| `{}` | {} | {} |".format(rel, _fmt(dict(rec).get("num_tests")),
                                                     _fmt(dict(rec).get("accuracy"))))
        lines.append("")

    g2 = dict(report.get("g6_2") or {})
    if g2:
        arms = dict(dict(g2.get("data") or {}).get("arms") or {})
        lines += [
            "## G6-2 多尺度特征捕捉器（尺度消融）",
            "",
            "| arm | 尺度 | 测试准确率 | 候选原子 | 精确凋亡 | 凋亡率 | 存活 | rel_err | 图册 max_abs_diff | 耗时 s |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name in ("micro_only", "meso_only", "macro_only", "all_scales_unified"):
            rec = dict(arms.get(name) or {})
            lines.append("| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                name, ",".join(rec.get("scales") or []),
                _fmt(rec.get("test_accuracy")), _fmt(rec.get("num_atoms_total")),
                _fmt(rec.get("num_atoms_exact_zero")), _fmt(rec.get("apoptosis_ratio")),
                _fmt(rec.get("num_alive")), _fmt(rec.get("rel_err")),
                _fmt(rec.get("atlas_max_abs_diff")), _fmt(rec.get("seconds")),
            ))
        lines.append("")

    g3 = dict(report.get("g6_3") or {})
    if g3:
        c1 = _detail(g3, "g6_3_zero_author_name_leakage")
        c2 = _detail(g3, "g6_3_unseen_work_style_attribution")
        c3d = _detail(g3, "g6_3_style_unbound_from_objects")
        c4 = _detail(g3, "g6_3_bidirectional_gravitational_inversion")
        lines += [
            "## G6-3 「鲁迅的文章是鲁迅写的」",
            "",
            "* 零泄露：作者名出现 `{}` 次 / 跨作品重叠违规 `{}` 次 / 训练 {} 段 / 测试 {} 段 / 物象陷阱 {} 条".format(
                _fmt(c1.get("author_name_occurrences_total")),
                _fmt(c1.get("num_works_disjoint_violations")),
                _fmt(c1.get("num_train_segments")), _fmt(c1.get("num_test_segments")),
                _fmt(c1.get("num_object_trap_samples")),
            ),
            "* 跨作品未见选段归属准确率 `{}`（鲁讯召回 `{}`，随机基线 `{}`）逐类召回 {}".format(
                _fmt(c2.get("accuracy")), _fmt(c2.get("luxun_recall")),
                _fmt(c2.get("random_baseline")), c2.get("per_class_recall"),
            ),
            "* 文风/物象解耦：`meso+macro` 锁定质量占比 `{}`（micro `{}`）· 物象陷阱判定正确率 `{}`（{} 条，误判 {} 条）".format(
                _fmt(c3d.get("style_ratio_meso_macro")), _fmt(c3d.get("micro_ratio")),
                _fmt(c3d.get("object_trap_accuracy")), _fmt(c3d.get("num_object_traps")),
                _fmt(c3d.get("num_object_misled")),
            ),
            "* 双向引力反演（**只有正向场**，输入仅作者坐标+查询总线）：准确率 `{}`、"
            "平均能量 `{} → {}`（比值 `{}`）、坐标最近命中 `{}`、平均位移 `{}`".format(
                _fmt(c4.get("accuracy")), _fmt(c4.get("mean_energy_init")),
                _fmt(c4.get("mean_energy_final")), _fmt(c4.get("mean_energy_ratio")),
                _fmt(c4.get("coord_nearest_accuracy")), _fmt(c4.get("mean_displacement_norm")),
            ),
            "",
            "* 正向场输入分解：{}".format(dict(c4.get("forward_field") or {}).get("input_breakdown")),
            "",
        ]

    g4 = dict(report.get("g6_4") or {})
    if g4:
        c1 = _detail(g4, "g6_4_json_wrapper_content_invariance")
        c2 = _detail(g4, "g6_4_adversarial_json_header_immunity")
        c3d = _detail(g4, "g6_4_zero_filter_format_awareness")
        lines += [
            "## G6-4 原生 JSON/XML 外壳免疫 + 外壳感知",
            "",
            "| 变体 | 作者准确率 | 与 plain 一致率 | 被假名误导 | 平均相对漂移 | max abs diff |",
            "| --- | --- | --- | --- | --- | --- |",
            "| `PLAIN` | {} | — | — | — | — |".format(_fmt(c1.get("plain_accuracy"))),
            "| `JSON_SIMPLE` | {} | {} | 0 | {} | {} |".format(
                _fmt(c1.get("json_simple_accuracy")), _fmt(c1.get("agreement_json_simple_vs_plain")),
                _fmt(c1.get("mean_field_rel_drift")), _fmt(c1.get("max_field_abs_diff")),
            ),
            "| `JSON_NESTED(假作者)` | — | {} | {} | {} | {} |".format(
                _fmt(c2.get("agreement_json_nested_adv")), _fmt(c2.get("num_misled_json_nested")),
                _fmt(c2.get("mean_field_rel_drift_json_nested")),
                _fmt(c2.get("max_field_abs_diff_json_nested")),
            ),
            "| `XML_LOG(假作者)` | — | {} | {} | {} | {} |".format(
                _fmt(c2.get("agreement_xml_log")), _fmt(c2.get("num_misled_xml_log")),
                _fmt(c2.get("mean_field_rel_drift_xml_log")),
                _fmt(c2.get("max_field_abs_diff_xml_log")),
            ),
            "",
            "* 零外验过滤的外壳感知（同一批 `z`，仅换查询总线脉冲）：格式识别准确率 `{}`、逐类 {}、"
            "plain 严格真空率 `{}`、查询总线严格正交 `{}`".format(
                _fmt(c3d.get("format_accuracy")), c3d.get("per_class_recall"),
                _fmt(c3d.get("vacuum_ratio_plain")),
                _fmt(c3d.get("query_bus_strictly_orthogonal")),
            ),
            "* 总线正交硬核验：author 波包在 format 脉冲上 max 包络 `{}`、format 波包在 author 脉冲上 "
            "max 包络 `{}`（要求精确 0.0）".format(
                _fmt(dict(c3d.get("bus_orthogonality") or {}).get(
                    "author_atoms_max_env_under_format_pulse")),
                _fmt(dict(c3d.get("bus_orthogonality") or {}).get(
                    "format_atoms_max_env_under_author_pulse")),
            ),
            "* 口径：{}".format(c3d.get("readout_note")),
            "",
        ]

    lines += ["## 判据汇总", "", "| 组 | 判据 | 结果 |", "| --- | --- | --- |"]
    total = 0
    passed = 0
    for group in ("g6_1", "g6_2", "g6_3", "g6_4"):
        block = report.get(group, {})
        if not isinstance(block, dict):
            continue
        for check in block.get("checks", []) or []:  # type: ignore[union-attr]
            total += 1
            passed += int(bool(check["pass"]))
            lines.append("| `{}` | `{}` | {} |".format(
                group, check["name"], "**True**" if check["pass"] else "**False**"))
    lines += [
        "",
        "**合计 {}/{} 判据通过**（`gate_rc = {}`）。".format(passed, total, report.get("gate_rc")),
        "",
        "## 耗时（各 stage）",
        "",
        "| stage | 秒 |",
        "| --- | --- |",
    ]
    for group in ("g6_1", "g6_2", "g6_3", "g6_4"):
        block = report.get(group, {})
        if isinstance(block, dict):
            lines.append("| `{}` | {} |".format(group, _fmt(block.get("stage_seconds"))))
    lines.append("")
    return "\n".join(lines)


STAGES = {
    "g6_1": run_g6_1,
    "g6_2": run_g6_2,
    "g6_3": run_g6_3,
    "g6_4": run_g6_4,
}


def data_summary(corp: Dict[str, object]) -> Dict[str, object]:
    manifest = dict(corp["manifest"])  # type: ignore[arg-type]
    kg = dict(manifest.get("kg") or {})
    kg_stats = dict(kg.get("stats") or {})
    au = dict(manifest.get("authors") or {})
    au_stats = dict(au.get("stats") or {})
    rows: List[Dict[str, object]] = list(corp["kg_rows"])  # type: ignore[arg-type]
    train = [r for r in rows if str(r.get("split")) == "train"]
    trans = [r for r in rows if str(r.get("split")) == "transductive_test"]
    return {
        "kg_facts_total": int(len(rows)),
        "kg_train_facts": int(len(train)),
        "kg_transductive_tests": int(len(trans)),
        "kg_relations": int(kg_stats.get("num_relations_train", 0)),
        "kg_train_entities": int(kg_stats.get("num_entities_train", 0)),
        "kg_inductive_entities": int(len(corp["inductive_rows"])),  # type: ignore[arg-type]
        "author_train_segments": int(au_stats.get("num_train_segments", 0)),
        "author_test_segments": int(au_stats.get("num_test_segments", 0)),
        "author_object_traps": int(au_stats.get("num_object_trap_samples", 0)),
        "kg_sha256": str(kg.get("sha256", "")),
        "authors_sha256": str(au.get("sha256", "")),
        "kg_sources": sorted((kg.get("sources") or {}).keys()),
        "kg_langs": kg_stats.get("langs_train"),
        "kg_domains": kg_stats.get("domains_train"),
        "authors_splits": au_stats.get("splits"),
        "generated_at_utc": str(manifest.get("generated_at_utc", "")),
    }


def copy_snapshots(out_dir: str) -> List[str]:
    snap_dir = os.path.join(out_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    copied: List[str] = []
    for rel in ("penrose_v2/v23_corpus_ops.py", "probe_v23_zeta.py", "fetch_gap6_corpora.py"):
        src = os.path.join(os.getcwd(), rel)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(snap_dir, os.path.basename(rel))
        with open(src, "r", encoding="utf-8") as f:
            text = f.read()
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        copied.append(dst)
    # F-4：语料清单也一并快照（四账一致核验需要「当时的」manifest 原文）
    manifest_src = os.path.join(os.getcwd(), DATA_DIR, "manifest.json")
    if os.path.isfile(manifest_src):
        with open(manifest_src, "r", encoding="utf-8") as f:
            text = f.read()
        dst = os.path.join(snap_dir, "corpus_manifest.json")
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        copied.append(dst)
    return copied


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Penrose v2.3-zeta 缺口 6 实证驱动")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", default=os.path.join("workspace", "experiment_log", "v23_zeta"))
    parser.add_argument("--only", default="")
    parser.add_argument("--render-from", default="")
    parser.add_argument("--skip-gate", action="store_true")
    args = parser.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    report_path = os.path.join(args.out_dir, "report.json")
    md_path = os.path.join(args.out_dir, "report.md")

    if args.render_from:
        with open(args.render_from, "r", encoding="utf-8") as f:
            report = json.load(f)
        with open(md_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(render_md(report))
        print(f"[zeta] 已按 {args.render_from} 重渲染 {md_path}")
        return 0

    corp = load_corpora()
    summary = data_summary(corp)
    report: Dict[str, object] = {
        "stage": "v2.3-zeta / gap6",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": args.device,
        "torch": torch.__version__,
        "data_dir": DATA_DIR,
        "corpus_manifest_sha256": summary.get("kg_sha256"),
        "data_summary": summary,
        "gate_rc": None,
    }
    keys = [args.only] if args.only else list(STAGES)
    for key in keys:
        if key not in STAGES:
            raise SystemExit(f"未知模块 {key}（可选：{', '.join(STAGES)}）")
        print(f"\n[zeta] ===== {key} 开始 =====", flush=True)
        t0 = time.perf_counter()
        try:
            report[key] = STAGES[key](corp, args.device)
            print(f"[zeta] ===== {key} 完成 {time.perf_counter() - t0:.2f}s =====", flush=True)
        except Exception:  # noqa: BLE001
            report[key] = {"checks": [], "error": traceback.format_exc()}
            print(f"[zeta] !!!!! {key} 异常 !!!!!\n{traceback.format_exc()}", flush=True)
        gc.collect()

    total = 0
    passed = 0
    for key in ("g6_1", "g6_2", "g6_3", "g6_4"):
        block = report.get(key)
        if isinstance(block, dict):
            for check in list(block.get("checks") or []):  # type: ignore[arg-type]
                total += 1
                passed += int(bool(dict(check).get("pass")))
    report["checks_total"] = total
    report["checks_passed"] = passed

    if not args.skip_gate:
        try:
            import subprocess
            import sys
            proc = subprocess.run(
                [sys.executable, "audit_integrity_gate.py"],
                capture_output=True, text=True, timeout=600,
                encoding="utf-8", errors="replace",
            )
            report["gate_rc"] = int(proc.returncode)
            report["gate_tail"] = (proc.stdout or "")[-2000:]
        except Exception as exc:  # noqa: BLE001
            report["gate_rc"] = -1
            report["gate_error"] = f"{type(exc).__name__}: {exc}"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(render_md(report))
    snaps = copy_snapshots(args.out_dir)
    print(f"\n[zeta] 判据 {passed}/{total} 通过 · gate_rc={report.get('gate_rc')}")
    print(f"[zeta] report: {report_path}\n[zeta] report.md: {md_path}")
    print(f"[zeta] snapshots: {snaps}")
    return 0 if (total > 0 and passed == total and report.get("gate_rc") == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
