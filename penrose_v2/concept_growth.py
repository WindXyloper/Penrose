#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.1 支柱 1 & 2 — 原始字节流软双模拟 + 无状态双轴原生概念轴生长
=======================================================================
**绝不使用任何 Tokenizer、词表、频次或顺序信息**：全部计算只建立在
「去重后的原始字节前缀集合」与 0-1 布尔关系之上。

支柱 1（行为提取）：
  * `build_byte_transition_graph`：对全部字节序列先 `sorted(set(sequences))` 去重排序，
    建前缀 trie，再执行**精确 Moore 折叠**（签名 = 终止标志 + 去重排序后的 `(byte, 子类)`），
    让 100% 相同的尾缀瞬间汇成同一个类（例如「会叫。」在「猫会叫。」与「狗会叫。」里共享）；
  * 多峰前缀记录（缺口 2A）：同一前缀存在多个不同后继类时写入 `ambiguous_prefixes`，
    训练靶心取**规范主吸引子**（去重字典序首元素），绝不做 L2 中点平均（不许塌缩成废墟）；
  * `iterative_soft_bisimulation`：把「出边 / 入边 / 深度 ≤ horizon 的后继路径 / 上一轮共享
    团块 ID」这些 0-1 关系逐轮传播，使 `数字 → 赋值 → 类型` 这类多跳共性逐层涌现。

支柱 2（原生概念轴生长）：
  * `extract_mdl_concept_cliques`：纯 MDL 信息论判据（按**真实共享子链字节长度**计费，
    而不是按原子条数计费，否则 `has fur.` / `can fly.` 这类长共享后缀会被误杀）；
  * `canonical_dual_axis_hash`：`blake2b` 确定性无状态双轴签名（永不加盐、永不冲突重排、
    永不移动旧轴），把概念命名空间撑到 `O(D²·256²)`；
  * `synthesize_intrinsic_coordinates`：引力（共享团块 → 公共原生双轴）+ 斥力（私有差集 →
    极小步长 `±diff_step` 的局部微偏轴）合成 `int8` 内禀坐标，并审计
    `‖h‖₀ < D/4` 与「全维 Hadamard 脉冲零碰撞」三行定理。
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch

from .torus_math import torus_add, torus_diff


def _state_key(prefix: bytes) -> str:
    """把字节前缀转成可读且唯一的规范字符串键（不做任何分词）。"""
    return prefix.decode("utf-8", "backslashreplace")


def build_byte_transition_graph(sequences: Sequence[bytes]) -> Dict[str, object]:
    """
    去重字典序字节前缀 trie + 精确 Moore 折叠（零频次、零顺序依赖）。

    返回字段：
      * `sequences`           : 去重排序后的输入序列
      * `nodes`               : 每个**非空前缀**一个节点（`prefix`/`class`/`span`/`terminal`/`edges`）
      * `num_prefixes` / `num_classes`
      * `class_signature`     : 类 id → 规范签名（终止标志 + 去重排序 `(byte, 子类)`）
      * `ambiguous_prefixes`  : 多峰前缀及其全部合法后继（缺口 2A 审计）
      * `canonical_attractor` : 多峰前缀的规范主吸引子（字典序首后继字节）
    """
    seqs = sorted({bytes(s) for s in sequences if len(bytes(s)) > 0})
    children: List[Dict[int, int]] = [dict()]
    terminal: List[bool] = [False]
    prefix_of: List[bytes] = [b""]
    for seq in seqs:
        node = 0
        for pos in range(len(seq)):
            byte = int(seq[pos])
            nxt = children[node].get(byte)
            if nxt is None:
                nxt = len(children)
                children.append({})
                terminal.append(False)
                prefix_of.append(seq[: pos + 1])
                children[node][byte] = nxt
            node = nxt
        terminal[node] = True
    n = len(children)

    # ---- 精确 Moore 折叠（每轮用规范排序重新编号，保证类 id 与遍历顺序无关）
    cls = [0] * n
    while True:
        sigs: List[Tuple[bool, Tuple[Tuple[int, int], ...]]] = []
        for i in range(n):
            sigs.append(
                (terminal[i], tuple(sorted((byte, cls[c]) for byte, c in children[i].items())))
            )
        uniq = sorted(set(sigs))
        rank = {sig: k for k, sig in enumerate(uniq)}
        new_cls = [rank[sig] for sig in sigs]
        if new_cls == cls:
            break
        cls = new_cls

    # ---- 每类的共享子链字节跨度（MDL 计费口径）：自底向上（子节点 id 恒大于父节点）
    span_node = [0] * n
    for i in range(n - 1, -1, -1):
        if children[i]:
            span_node[i] = 1 + max(span_node[c] for c in children[i].values())
    span_cls: Dict[int, int] = {}
    for i in range(n):
        span_cls[cls[i]] = max(span_cls.get(cls[i], 0), span_node[i])

    class_signature: Dict[int, str] = {}
    for cid in sorted(set(cls)):
        members = [i for i in range(n) if cls[i] == cid]
        rep = min(members)
        sig = ("END" if terminal[rep] else "-") + "|".join(
            f"{byte:02x}->q{cls[child]}" for byte, child in sorted(children[rep].items())
        )
        class_signature[cid] = sig

    nodes: List[Dict[str, object]] = []
    ambiguous: List[Dict[str, object]] = []
    attractor: Dict[str, int] = {}
    for i in range(1, n):
        edges = [
            (int(byte), int(cls[child]), int(span_cls[cls[child]]), prefix_of[child])
            for byte, child in sorted(children[i].items())
        ]
        key = _state_key(prefix_of[i])
        nodes.append(
            {
                "prefix": prefix_of[i],
                "state": key,
                "class": int(cls[i]),
                "span": int(span_cls[cls[i]]),
                "terminal": bool(terminal[i]),
                "edges": edges,
            }
        )
        distinct = {(cid, span) for _b, cid, span, _p in edges}
        if len(distinct) > 1:
            ambiguous.append(
                {
                    "state": key,
                    "successors": sorted({int(byte) for byte, _c, _s, _p in edges}),
                    "classes": sorted({int(cid) for _b, cid, _s, _p in edges}),
                }
            )
            attractor[key] = int(min(int(byte) for byte, _c, _s, _p in edges))

    return {
        "sequences": seqs,
        "nodes": nodes,
        "num_prefixes": len(nodes),
        "num_classes": len(set(cls)),
        "class_signature": class_signature,
        "ambiguous_prefixes": ambiguous,
        "canonical_attractor": attractor,
        "max_span": int(max(span_cls.values())) if span_cls else 0,
    }


def _predecessor_bytes(graph: Dict[str, object]) -> Dict[str, Set[int]]:
    """每个状态（前缀）的去重入边字节集合（0-1 关系，绝不计次数）。"""
    pred: Dict[str, Set[int]] = {}
    for node in graph["nodes"]:  # type: ignore[index]
        prefix: bytes = node["prefix"]  # type: ignore[assignment]
        if len(prefix) == 0:
            continue
        pred.setdefault(_state_key(prefix), set()).add(int(prefix[-1]))
    return pred


def iterative_soft_bisimulation(
    graph: Dict[str, object],
    num_rounds: int = 2,
    horizon: int = 2,
) -> Dict[str, object]:
    """
    迭代软双模拟：把 0-1 双向局部签名逐轮传播（含上一轮 MDL 共享团块 ID）。

    返回 `states`（规范状态键）、`features`（规范特征键）、`relation`（状态 → 特征集合）、
    `feature_spans`（特征 → 该特征携带的真实共享子链字节长度，供 MDL 计费）。
    """
    nodes = graph["nodes"]  # type: ignore[index]
    by_state: Dict[str, Dict[str, object]] = {node["state"]: node for node in nodes}  # type: ignore[index]
    states = sorted(by_state.keys())
    pred = _predecessor_bytes(graph)
    relation: Dict[str, Set[str]] = {state: set() for state in states}
    spans: Dict[str, int] = {}

    def add(state: str, feature: str, span: int) -> None:
        relation[state].add(feature)
        spans[feature] = max(int(spans.get(feature, 0)), int(span))

    rounds_meta: List[Dict[str, object]] = []
    for round_index in range(int(max(1, num_rounds))):
        for state in states:
            node = by_state[state]
            prefix: bytes = node["prefix"]  # type: ignore[assignment]
            for byte, cid, span, _child_prefix in node["edges"]:  # type: ignore[index]
                add(state, f"e:{int(byte):02x}->q{int(cid)}", max(1, int(span)))
                add(state, f"e:{int(byte):02x}", 1)
            if node["terminal"]:  # type: ignore[index]
                add(state, "end", 0)
            for byte in sorted(pred.get(state, set())):
                add(state, f"p:{int(byte):02x}", 1)
            frontier: List[Tuple[bytes, bytes]] = [(b"", prefix)]
            for _depth in range(int(max(1, horizon)) + round_index):
                next_frontier: List[Tuple[bytes, bytes]] = []
                for path, cur_prefix in frontier:
                    cur = by_state.get(_state_key(cur_prefix))
                    if cur is None:
                        continue
                    for byte, cid, span, child_prefix in cur["edges"]:  # type: ignore[index]
                        sub = path + bytes([int(byte)])
                        add(
                            state,
                            f"t:{sub.hex()}->q{int(cid)}",
                            max(1, int(span) - len(sub) + 1),
                        )
                        next_frontier.append((sub, child_prefix))  # type: ignore[arg-type]
                frontier = next_frontier
        cliques = extract_mdl_concept_cliques(relation, spans)
        rounds_meta.append(
            {
                "round": round_index,
                "horizon": int(max(1, horizon)) + round_index,
                "features": len(spans),
                "cliques": len(cliques),
                "largest_clique": (
                    int(max(len(c["extent"]) for c in cliques)) if cliques else 0  # type: ignore[arg-type]
                ),
            }
        )

    return {
        "states": states,
        "features": sorted(spans.keys()),
        "relation": relation,
        "feature_spans": spans,
        "rounds": rounds_meta,
        "graph": graph,
    }


def extract_mdl_concept_cliques(
    relation: Dict[str, Set[str]],
    feature_spans: Optional[Dict[str, int]] = None,
) -> List[Dict[str, object]]:
    """
    纯 MDL 共享团块抽取（形式概念闭包 + 字节长度计费，零人工阈值）。

    压缩收益按**真实共享子链字节长度** `L(K) = Σ_{f∈K} span(f)` 计费：

        ΔMDL(S, K) = |S| · L(K) − (|S| + L(K)) > 0

    这样 `has fur.`（|S|=3, L=8 ⇒ +13）与 `can fly.`（|S|=2, L=8 ⇒ +6）能自动涌现，
    而孤立单字节巧合（|S|=2, L=1 ⇒ −1）自动被过滤。同时保留原子条数口径
    `|S|·|K| − |S| − |K|` 作为对照，二者差异如实写进报告。
    """
    spans = dict(feature_spans or {})
    class_span: Dict[str, int] = {}
    for feat, span in spans.items():
        marker = feat.rfind("->q")
        if marker >= 0:
            cid = feat[marker + 3 :]
            class_span[cid] = max(class_span.get(cid, 0), int(max(1, span)))

    def _intent_cost(intent: Sequence[str]) -> Tuple[int, int]:
        """L(K)：只对**互不相同的共享子链**计费（同类反冗），单字节特征按 1 计。"""
        seen: Dict[str, int] = {}
        extra = 0
        for feat in intent:
            marker = feat.rfind("->q")
            if marker >= 0:
                cid = feat[marker + 3 :]
                seen[cid] = max(seen.get(cid, 0), int(class_span.get(cid, 1)))
            else:
                extra += int(max(1, spans.get(feat, 1)))
        return int(sum(seen.values()) + extra), len(seen) + extra

    raw: Dict[str, Set[str]] = {}
    for state, feats in relation.items():
        for feat in feats:
            # 团块标签特征（上一轮反馈的 `g:`/`c:`）绝不参与新一轮团块构造，否则签名递归嵌套爆炸
            if feat.startswith("c:") or feat.startswith("g:"):
                continue
            raw.setdefault(feat, set()).add(state)
    supports: Dict[str, frozenset] = {feat: frozenset(ext) for feat, ext in raw.items()}
    if not supports:
        return []

    candidates: Set[frozenset] = set()
    for ext in supports.values():
        if len(ext) >= 2:
            candidates.add(ext)
    feats_multi = sorted(feat for feat, ext in supports.items() if len(ext) >= 2)
    for i in range(len(feats_multi)):
        for j in range(i + 1, len(feats_multi)):
            inter = supports[feats_multi[i]] & supports[feats_multi[j]]
            if len(inter) >= 2:
                candidates.add(inter)

    cliques: List[Dict[str, object]] = []
    seen: Set[str] = set()
    for extent in candidates:
        intent = {feat for feat, ext in supports.items() if extent.issubset(ext)}
        if len(extent) < 2 or len(intent) < 1:
            continue
        canon_sig = "|".join(sorted(intent))
        if canon_sig in seen:
            continue
        seen.add(canon_sig)
        intent_list = sorted(intent)
        span_total, k_units = _intent_cost(intent_list)
        s_abs, k_abs = len(extent), len(intent)
        gain_bytes = s_abs * span_total - (s_abs + span_total)
        cliques.append(
            {
                "canon_sig": canon_sig,
                "extent": sorted(extent),
                "intent": intent_list,
                "support_size": s_abs,
                "feature_count": k_abs,
                "span_total": span_total,
                "cost_units": k_units,
                "gain_bytes": int(gain_bytes),
                "gain_edges": int(s_abs * k_abs - s_abs - k_abs),
                "accepted": bool(gain_bytes > 0),
            }
        )
    cliques.sort(
        key=lambda c: (-int(c["gain_bytes"]), -int(c["support_size"]), str(c["canon_sig"]))
    )
    # 只保留**极大**团块（extent 与 intent 双向不可再扩展），否则同一概念的各级前缀
    # 会各自形成一个团块，把原生概念轴耗尽（64 维里被 86 个轴请求占满，私有微偏无处落脚）。
    maximal: List[Dict[str, object]] = []
    for clique in cliques:
        if not bool(clique["accepted"]):
            clique["maximal"] = False
            continue
        ext = set(clique["extent"])  # type: ignore[arg-type]
        ints = set(clique["intent"])  # type: ignore[arg-type]
        redundant = False
        for kept in maximal:
            if ext <= set(kept["extent"]) and ints <= set(kept["intent"]):  # type: ignore[arg-type]
                redundant = True
                break
        clique["maximal"] = not redundant
        if not redundant:
            maximal.append(clique)
    return cliques


def canonical_dual_axis_hash(
    canon_sig: str, dim: int, sem_amp: int = 48
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """
    `blake2b` 确定性无状态双轴签名（缺口 1A）：永不冲突重排、永不移动旧轴。

    返回 `((d1, a1), (d2, a2))`：两根互异轴 `d1 ≠ d2`，两个非零对称刻度 `±sem_amp`。
    """
    if int(dim) < 2:
        raise ValueError("dim 必须 ≥ 2 才能容纳双轴签名")
    digest = hashlib.blake2b(canon_sig.encode("utf-8"), digest_size=16).digest()
    u1 = int.from_bytes(digest[:8], "big")
    u2 = int.from_bytes(digest[8:16], "big")
    d1 = u1 % int(dim)
    d2 = (d1 + 1 + (u2 % (int(dim) - 1))) % int(dim)
    a1 = int(sem_amp) if (u1 >> 63) & 1 else -int(sem_amp)
    a2 = int(sem_amp) if (u2 >> 63) & 1 else -int(sem_amp)
    return (d1, a1), (d2, a2)


def synthesize_intrinsic_coordinates(
    relation: Dict[str, Set[str]],
    dim: int,
    sem_amp: int = 48,
    diff_step: int = 4,
    max_active_ratio: float = 0.24,
    feature_spans: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    """
    在 `T^D` 中为每个状态合成 `int8` 内禀坐标。

    * **引力**：共享团块 → 公共原生双轴（`canonical_dual_axis_hash` 静态点亮，永不移动旧轴）；
    * **斥力**：私有差集 → 极小步长 `±diff_step` 的局部微偏轴（使概念成为最近邻而非重合）；
    * 全程遵守 `‖h‖₀ < ⌊D·max_active_ratio⌋ < D/4` 的零碰撞定理上界。
    """
    states = sorted(relation.keys())
    index = {state: i for i, state in enumerate(states)}
    cliques = extract_mdl_concept_cliques(relation, feature_spans)
    accepted = [
        c for c in cliques if bool(c["accepted"]) and bool(c.get("maximal", True))
    ]

    coords = torch.zeros((len(states), int(dim)), dtype=torch.int32)
    axes_used: Set[int] = set()
    clique_axes: List[Dict[str, object]] = []
    assigned: List[Dict[str, object]] = []
    skipped_cliques: List[str] = []
    bound = int(int(dim) * float(max_active_ratio))
    state_axes: Dict[str, Set[int]] = {state: set() for state in states}
    for clique in accepted:
        (d1, a1), (d2, a2) = canonical_dual_axis_hash(str(clique["canon_sig"]), int(dim), int(sem_amp))
        extent = clique["extent"]
        # 零碰撞定理的稀疏上界是**逐状态**的：必须先给私有微偏留出 1 根轴
        if any(len(state_axes[s] | {d1, d2}) > bound - 1 for s in extent):  # type: ignore[union-attr]
            skipped_cliques.append(str(clique["canon_sig"]))
            continue
        for state in extent:  # type: ignore[union-attr]
            coords[index[state], d1] += a1
            coords[index[state], d2] += a2
            state_axes[state].update((d1, d2))
        axes_used.update((d1, d2))
        assigned.append(clique)
        clique_axes.append(
            {
                "canon_sig": clique["canon_sig"],
                "support_size": clique["support_size"],
                "span_total": clique["span_total"],
                "axes": [int(d1), int(d2)],
                "amps": [int(a1), int(a2)],
            }
        )

    # 只有**真正拿到轴**的概念才算共享特征；未入轴概念的私有特征仍留在斥力通道里
    clique_features: Set[str] = set()
    membership: Dict[str, Set[str]] = {state: set() for state in states}
    for clique in assigned:
        clique_features.update(clique["intent"])  # type: ignore[arg-type]
        for state in clique["extent"]:  # type: ignore[union-attr]
            membership[state].add(str(clique["canon_sig"]))

    diff_axes: Dict[str, Tuple[int, int]] = {}
    used_diff: Set[int] = set()
    group_of = {state: frozenset(membership[state]) for state in states}
    used_diff_groups: Dict[frozenset, Set[int]] = {}
    for state in states:
        private = sorted(
            feat
            for feat in relation[state] - clique_features
            if not (feat.startswith("c:") or feat.startswith("g:"))
        )
        if not private:
            continue
        canon_priv = "|".join(private)
        digest = hashlib.blake2b(("priv:" + canon_priv).encode("utf-8"), digest_size=8).digest()
        start = int.from_bytes(digest[:4], "little") % int(dim)
        sign = 1 if (digest[4] & 1) else -1
        taken = used_diff_groups.get(group_of[state], set())
        axis = None
        for probe in range(int(dim)):
            candidate = (start + probe) % int(dim)
            if candidate in state_axes[state] or candidate in taken:
                continue
            if len(state_axes[state] | {candidate}) > bound - 1:
                continue
            axis = candidate
            break
        if axis is None:
            continue
        used_diff_groups.setdefault(group_of[state], set()).add(axis)
        state_axes[state].add(axis)
        used_diff.add(axis)
        coords[index[state], axis] += sign * int(diff_step)
        diff_axes[state] = (int(axis), int(sign * int(diff_step)))

    coords = coords.clamp(-127, 127).to(torch.int8)
    l0 = (coords != 0).sum(dim=1)
    max_l0 = int(l0.max().item()) if l0.numel() else 0
    return {
        "states": states,
        "coords": coords,
        "state_index": index,
        "cliques": cliques,
        "accepted_cliques": accepted,
        "clique_axes": clique_axes,
        "skipped_cliques": skipped_cliques,
        "clique_features": sorted(clique_features),
        "membership": {state: sorted(keys) for state, keys in membership.items()},
        "diff_axes": {state: [int(a), int(v)] for state, (a, v) in diff_axes.items()},
        "max_l0_sparsity": max_l0,
        "l0_bound": bound,
        "axes_used": len(axes_used | used_diff),
        "sparsity_ok": bool(max_l0 < bound),
        "dim": int(dim),
    }


def zero_collision_audit(
    coords: torch.Tensor,
    pulses: torch.Tensor,
) -> Dict[str, object]:
    """
    穷举验证「全维 Hadamard 脉冲零碰撞」三行定理：

    若 `max_{i,j,d} |h_i[d] − h_j[d]| < 2A`（`A` = 脉冲幅度），则任意两对
    `(h_1, e(c_1)) ≠ (h_2, e(c_2))` 的栅极坐标 `torus_add(h, e(c))` 必不相同。
    本函数既检查前提条件，也穷举真实碰撞数（绝不假设定理成立）。
    """
    n = int(coords.shape[0])
    m = int(pulses.shape[0])
    amp = int(pulses.abs().max().item()) if pulses.numel() else 0
    host_all = coords.detach().to(torch.int8).cpu().numpy()
    first: Dict[bytes, int] = {}
    for i in range(n):
        first.setdefault(host_all[i].tobytes(), i)
    uniq_idx = torch.as_tensor(sorted(first.values()), dtype=torch.int64, device=coords.device)
    uniq = coords.index_select(0, uniq_idx)
    if int(uniq.shape[0]) >= 2:
        pair_delta = float(
            torus_diff(uniq[:, None, :], uniq[None, :, :]).abs().max().item()
        )
    else:
        pair_delta = 0.0
    seen: Dict[bytes, Tuple[int, int]] = {}
    collisions = 0
    for h in range(int(uniq.shape[0])):
        gate = torus_add(uniq[h].unsqueeze(0).expand(m, -1).contiguous(), pulses)
        host = gate.detach().to(torch.int8).cpu().numpy()
        for c in range(m):
            key = host[c].tobytes()
            if key in seen:
                collisions += 1
            else:
                seen[key] = (h, c)
    return {
        "states": n,
        "distinct_states": int(uniq.shape[0]),
        "identical_state_groups": int(n - int(uniq.shape[0])),
        "pairs": int(int(uniq.shape[0]) * m),
        "distinct_gates": len(seen),
        "collisions": int(collisions),
        "max_pair_delta": float(pair_delta),
        "pulse_amplitude": int(amp),
        "precondition_ok": bool(pair_delta < 2.0 * float(amp)),
        "zero_collision": bool(collisions == 0),
    }
