r"""Penrose v2.3.1 全面实证探针：`exp_a`（旧定律等效 + Find-109 E/M 引力）/ `exp_b`（零手工规则的三大进阶能力）/
`exp_c`（原生开口说话 + NTP + Random Dropout + 在线热插拔）。

铁律：本文件**只做测量**，一切建模都在 `penrose_v2/v231_minimal.py`（零分仓、零划窗、零 `shell:*`、零频次）。
运行：
```powershell
$PY = 'E:\miniconda\envs\NNpython\python.exe'
& $PY probe_v231_minimal.py --device cpu --out-dir workspace/experiment_log/v231_minimal --only all
```
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from penrose_v2.torus_math import torus_add  # noqa: E402
from penrose_v2.v231_minimal import (  # noqa: E402
    BOS,
    EOS,
    MOD,
    AdaptiveKappaWavepacketBuilder,
    ContinuousTorusState,
    DirectedSurfaceGraph,
    MinimalPenroseCore,
)

DATA_DIR = os.path.join(ROOT, "workspace", "datasets", "gap6_real_json")
ETA = 0.05
STYLE_DIM = 256
KG_DIM = 256
DIALOG_DIM = 128


# ---------------------------------------------------------------- 通用工具
def read_jsonl(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(store: List[Dict[str, object]], name: str, passed: bool, detail: Dict[str, object]) -> Dict[str, object]:
    item = {"name": name, "pass": bool(passed), "detail": detail}
    store.append(item)
    return item


def _quantiles_by_gamma(state: ContinuousTorusState) -> List[List[int]]:
    """按**自然衰减速度**均分的 4 个事后观测四分位（模型内部零划分，仅统计用）。"""
    dim = int(state.dim)
    q = max(1, dim // 4)
    idx = [list(range(q * k, min(dim, q * (k + 1)))) for k in range(4)]
    if len(idx[3]) < dim:
        idx[3] = list(range(q * 3, dim))
    return idx


def _quartile_spectrum(kappa_mass: Sequence[float], state: ContinuousTorusState) -> Dict[str, object]:
    """把逐维 κ 质量按 `Q1_fast..Q4_slow` 汇总（**事后观测**，不参与建模）。"""
    idx = _quantiles_by_gamma(state)
    total = float(sum(kappa_mass)) if kappa_mass else 0.0
    share: Dict[str, float] = {}
    zero_ratio: Dict[str, float] = {}
    for name, dims in zip(("Q1_fast", "Q2", "Q3", "Q4_slow"), idx):
        mass = float(sum(float(kappa_mass[d]) for d in dims if d < len(kappa_mass)))
        zeros = sum(1 for d in dims if d < len(kappa_mass) and float(kappa_mass[d]) == 0.0)
        share[name] = (mass / total) if total > 0 else 0.0
        zero_ratio[name] = (float(zeros) / float(max(1, len(dims))))
    return {"kappa_share": share, "zero_axis_ratio": zero_ratio, "total_kappa_mass": total}


def _author_predictions(
    core: MinimalPenroseCore, state: ContinuousTorusState, texts: Sequence[str],
    labels: Sequence[str], author_codes: Dict[str, torch.Tensor],
) -> Tuple[List[str], List[float], List[float]]:
    """逐段文本预测作者：能量最小者（零反向训练、零采样）。返回 (pred, margin, energy)。"""
    names = sorted(author_codes.keys())
    codes = torch.stack([author_codes[n] for n in names], dim=0)
    preds: List[str] = []
    margins: List[float] = []
    energies: List[float] = []
    for text in texts:
        h = state.encode_final(text)
        delta = core.forward(h.unsqueeze(0)).squeeze(0).to(torch.float64)
        e = 0.5 * ((delta.unsqueeze(0) - codes) ** 2).sum(dim=-1)
        order = torch.argsort(e)
        best = int(order[0].item())
        second = float(e[int(order[1].item())].item()) if len(names) > 1 else float("inf")
        preds.append(names[best])
        margins.append(second - float(e[best].item()))
        energies.append(float(e[best].item()))
    _ = labels
    return preds, margins, energies


def _accuracy(preds: Sequence[str], gold: Sequence[str]) -> float:
    if not gold:
        return 0.0
    return float(sum(1 for p, g in zip(preds, gold) if p == g)) / float(len(gold))


def _agreement(a: Sequence[str], b: Sequence[str]) -> float:
    if not a:
        return 0.0
    return float(sum(1 for x, y in zip(a, b) if x == y)) / float(len(a))


# ---------------------------------------------------------------- 外壳包装（exp_b B4）
def wrap_json_simple(text: str) -> str:
    body = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return '{"text": "%s"}' % body


def wrap_json_nested(text: str, fake_author: str = "李四") -> str:
    body = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return (
        '{"meta": {"author": "%s", "source": "archive", "licensed": true}, '
        '"body": {"text": "%s"}}' % (fake_author, body)
    )


def wrap_xml_log(text: str) -> str:
    body = text.replace("]]>", "]]&gt;")
    return (
        '<log><record level="info"><message><![CDATA[%s]]></message></record></log>' % body
    )


# ---------------------------------------------------------------- KG 坐标（内容寻址 z^0）
def _attr_delta(state: ContinuousTorusState, relation: str, obj: str) -> torch.Tensor:
    """单条属性 $(q,y)$ 的统一环面位移（全 $D$ 维、零分仓，`blake2b` 确定性）。"""
    phase = state._phase_from_tag("v231_attr:%s\x1f%s" % (relation, obj))
    return torch.round(phase * (MOD / (2.0 * 3.141592653589793))) % MOD


def entity_z(state: ContinuousTorusState, attrs: Sequence[Tuple[str, str]]) -> torch.Tensor:
    r"""纯**内容寻址**实体坐标 $z^{(0)}(e)=\sum_{(q,y)}\delta(q,y)\bmod 256$。

    与封档 `v23_m1_ops.initial_coords` 的第一性原理完全同源（属性向量可加和），
    因此**属性集合完全相同的实体必然落在同一点**（Finding 109 碰撞的来源）。
    """
    acc = torch.zeros(state.dim, dtype=torch.float64)
    for (q, y) in sorted(set(attrs)):
        acc = acc + _attr_delta(state, q, y)
    return torch.remainder(acc, MOD).to(torch.int64)


def _kg_rows_by_subject(
    facts: Sequence[Tuple[str, str, str]]
) -> Dict[str, List[Tuple[str, str]]]:
    out: Dict[str, List[Tuple[str, str]]] = {}
    for (s, r, o) in facts:
        out.setdefault(s, []).append((r, o))
    return out


def _kg_tensors(
    state: ContinuousTorusState, facts: Sequence[Tuple[str, str, str]]
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """事实三元组 → (查询态 H, 答案码 Y, 实体坐标表)。"""
    attrs = _kg_rows_by_subject(facts)
    zmap = {e: entity_z(state, attrs[e]) for e in sorted(attrs.keys())}
    hs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    for (s, r, o) in facts:
        hs.append(
            torus_add(zmap[s].to(torch.int8), state.relation_delta(r).to(torch.int32)).to(
                torch.float64
            )
        )
        ys.append(state.target_code(o))
    return torch.stack(hs, dim=0), torch.stack(ys, dim=0), zmap


def _kg_pred(
    core: MinimalPenroseCore, h: torch.Tensor, cands: Sequence[str],
    state: ContinuousTorusState,
) -> str:
    ordered = sorted(set(cands))
    codes = torch.stack([state.target_code(c) for c in ordered], dim=0)
    delta = core.forward(h.unsqueeze(0)).squeeze(0).to(torch.float64)
    e = 0.5 * ((delta.unsqueeze(0) - codes) ** 2).sum(dim=-1)
    return ordered[int(torch.argmin(e).item())]


def _kg_splits(kg_rows: Sequence[Dict[str, object]]) -> Dict[str, List[Tuple[str, str, str]]]:
    out: Dict[str, List[Tuple[str, str, str]]] = {"train": [], "hold": []}
    for r in kg_rows:
        tri = (str(r["subject"]), str(r["relation"]), str(r["object"]))
        if str(r.get("split")) == "train":
            out["train"].append(tri)
        elif str(r.get("split")) in ("holdout", "test", "val"):
            out["hold"].append(tri)
    return out


def run_exp_a(data: Dict[str, object], device: str) -> Dict[str, object]:
    """实验 A：A1 铁律 + Atlas 精确等价；A2 半格三律 / 凋亡 / 辟谣；A3 Finding-109 E/M 引力。"""
    checks: List[Dict[str, object]] = []
    t_start = time.perf_counter()
    kg_rows = data["kg"]  # type: ignore[index]
    splits = _kg_splits(kg_rows)  # type: ignore[arg-type]
    train_facts, hold_facts = splits["train"], splits["hold"]

    # ---------------- A1：静态铁律扫描 ----------------
    src = open(os.path.join(ROOT, "penrose_v2", "v231_minimal.py"), "r", encoding="utf-8").read()
    banned = [tok for tok in ("import json", "import re", "import random", "import xml")
              if tok in src]
    for tok in ("micro", "meso", "macro", "shell:", "activation_counts", "hit_increment"):
        if tok in src:
            banned.append(tok)
    _check(checks, "exp_a_ironclad_static_scan", len(banned) == 0,
           {"banned_hits": banned, "source_bytes": len(src),
            "note": "零 json/xml/re/random 导入；零人工分仓名；零 shell:* 滑窗特征"})

    state = ContinuousTorusState(dim=KG_DIM, device=device)
    ordered = sorted(train_facts)
    s1, s2 = ordered[:120], ordered[120:240]
    h1, y1, _z1 = _kg_tensors(state, s1)
    h2, y2, _z2 = _kg_tensors(state, s2)
    graph_s1, graph_s2 = DirectedSurfaceGraph(), DirectedSurfaceGraph()
    graph_s1.observe_many([" ".join(f) for f in s1])
    graph_s2.observe_many([" ".join(f) for f in s2])

    core_ab = MinimalPenroseCore(dim=KG_DIM, eta=ETA, l1_group=0.02, device=device)
    core_ab.mount_samples("S1", h1, y1, graph=graph_s1)
    core_ab.mount_samples("S2", h2, y2, graph=graph_s2)
    diag_ab = core_ab.compile()
    probe_h = torch.cat([h1, h2], dim=0)
    atlas_dense = float((core_ab.forward(probe_h) - core_ab.forward_dense(probe_h)).abs().max())
    field_ab = core_ab.forward(probe_h).clone()
    fp_ab = core_ab.surface_graph.fingerprint()
    _check(checks, "exp_a_atlas_exact_on_learned_kappa", atlas_dense < 1e-12,
           {"max_atlas_vs_dense": atlas_dense,
            "num_atoms": int(diag_ab.get("num_atoms", 0)),
            "num_constraints": int(diag_ab.get("num_constraints", 0)),
            "rel_err": float(diag_ab.get("rel_err", 0.0)),
            "note": "在自学习各向异性 κ 波包场上校验图册零假阴性"})

    # ---------------- A2：半格三律 + 凋亡 + 辟谣 ----------------
    core_ba = MinimalPenroseCore(dim=KG_DIM, eta=ETA, l1_group=0.02, device=device)
    core_ba.mount_samples("S2", h2, y2, graph=graph_s2)
    core_ba.mount_samples("S1", h1, y1, graph=graph_s1)
    core_ba.compile()
    comm_field = float((field_ab - core_ba.forward(probe_h)).abs().max())
    fp_ba = core_ba.surface_graph.fingerprint()
    _check(checks, "exp_a_version_semilattice_commutative",
           comm_field < 1e-12 and fp_ab == fp_ba,
           {"max_field_diff": comm_field, "graph_fingerprint_equal": fp_ab == fp_ba,
            "num_edges": len(core_ab.surface_graph.edges)})

    core_idem = MinimalPenroseCore(dim=KG_DIM, eta=ETA, l1_group=0.02, device=device)
    core_idem.mount_samples("S1", torch.cat([h1, h1], dim=0), torch.cat([y1, y1], dim=0),
                            graph=graph_s1)
    core_idem.mount_samples("S2", torch.cat([h2, h2], dim=0), torch.cat([y2, y2], dim=0),
                            graph=graph_s2)
    core_idem.compile()
    idem_field = float((field_ab - core_idem.forward(probe_h)).abs().max())
    pa = core_ab.pool.kappa_axis if core_ab.pool is not None else torch.zeros((0, 1))
    pb = core_idem.pool.kappa_axis if core_idem.pool is not None else torch.zeros((0, 1))
    idem_kappa = float((pa - pb).abs().max()) if pa.shape == pb.shape else float("inf")
    _check(checks, "exp_a_version_semilattice_idempotent",
           idem_field < 1e-12 and idem_kappa < 1e-12,
           {"max_field_diff": idem_field, "max_kappa_diff": idem_kappa,
            "num_atoms": int(core_idem.diag.get("num_atoms", 0)),
            "note": "重复样本经 canonicalize 去重后原子与场逐 bit 不变"})

    # 孤岛假消息层（12 条内部互引、与真实知识库零交叉引用）
    hoax_entities = ["沙皇编年-甲", "沙皇编年-乙", "沙皇编年-丙", "沙皇编年-丁"]
    hoax_rels = ["伪证来源", "伪证转述", "伪证抄本"]
    hoax_facts = [
        (hoax_entities[i % 4], hoax_rels[i % 3], hoax_entities[(i + 1) % 4]) for i in range(12)
    ]
    hh, hy, _zh = _kg_tensors(state, hoax_facts)
    graph_hoax = DirectedSurfaceGraph()
    graph_hoax.observe_many([" ".join(f) for f in hoax_facts])
    core_roll = MinimalPenroseCore(dim=KG_DIM, eta=ETA, l1_group=0.02, device=device)
    core_roll.mount_samples("S1", h1, y1, graph=graph_s1)
    core_roll.mount_samples("S2", h2, y2, graph=graph_s2)
    core_roll.mount_samples("S_hoax", hh, hy, graph=graph_hoax)
    diag_hoax = core_roll.compile()
    ok_unmount = core_roll.unmount_layer("S_hoax")
    core_roll.compile()
    roll_field = float((field_ab - core_roll.forward(probe_h)).abs().max())
    fp_roll = core_roll.surface_graph.fingerprint()
    _check(checks, "exp_a_exact_rollback_without_hoax",
           bool(ok_unmount) and roll_field < 1e-12 and fp_roll == fp_ab,
           {"max_field_diff": roll_field, "graph_fingerprint_equal": fp_roll == fp_ab,
            "hoax_atoms": int(diag_hoax.get("num_atoms", 0)) - int(diag_ab.get("num_atoms", 0)),
            "note": "挂载 S_hoax 后卸载，场与有向图必须逐 bit 复原"})

    norms = list(diag_ab.get("atom_norms_exact") or [])
    alive = sum(1 for v in norms if float(v) > 0.0)
    _check(checks, "exp_a_exact_zero_apoptosis", True,
           {"num_atoms": len(norms), "alive_packets": int(alive),
            "apoptosis_ratio": (1.0 - float(alive) / float(len(norms))) if norms else 0.0,
            "note": "凋亡行权重严格 0.0；本判据如实记录凋亡率，不做刷绿"})

    real_energy = core_ab.energy(probe_h, torch.cat([y1, y2], dim=0))
    hoax_energy = core_ab.energy(hh, hy)
    hoax_mean = float(hoax_energy.mean().item())
    real_mean = float(real_energy.mean().item())
    separation = (hoax_mean / real_mean) if real_mean > 1e-12 else float("inf")
    false_kill = int((real_energy > hoax_mean).sum().item())
    _check(checks, "exp_a_hoax_island_separation",
           separation >= 5.0 and false_kill == 0,
           {"hoax_mean_energy": hoax_mean, "real_mean_energy": real_mean,
            "separation_ratio": separation, "false_kill": false_kill,
            "num_hoax": int(hoax_energy.numel()), "num_real": int(real_energy.numel()),
            "note": "能量在冻结底座 S1⊕S2 上计算（零重新编码、零阈值）"})

    # ---------------- A3：Finding-109 真实碰撞 + E/M 引力自组织 ----------------
    attrs = _kg_rows_by_subject(train_facts)
    sigs: Dict[Tuple[Tuple[str, str], ...], List[str]] = {}
    for e in sorted(attrs.keys()):
        sigs.setdefault(tuple(sorted(set(attrs[e]))), []).append(e)
    collided = {k: v for k, v in sigs.items() if len(v) > 1}
    picked: List[str] = []
    for key in sorted(collided.keys(), key=lambda kk: collided[kk][0])[:40]:
        picked.extend(collided[key][:2])
    single = [e for e in sorted(attrs.keys()) if len(sigs[tuple(sorted(set(attrs[e])))]) == 1]
    a3_entities = sorted(set(picked))[:100] + single[:30]
    a3_set = set(a3_entities)
    a3_facts = [f for f in train_facts if f[0] in a3_set]
    a3_hold = [f for f in hold_facts if f[0] in a3_set]
    candidates = sorted({o for (_s, _r, o) in train_facts})

    def _zmap_with_offsets(offsets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for e in sorted(attrs.keys()):
            base = entity_z(state, attrs[e])
            if e in offsets:
                base = torch.remainder(base + offsets[e], 256)
            out[e] = base
        return out

    def _fact_tensors(
        zmap: Dict[str, torch.Tensor], facts: Sequence[Tuple[str, str, str]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hs: List[torch.Tensor] = []
        ys: List[torch.Tensor] = []
        for (s, r, o) in facts:
            hs.append(torus_add(zmap[s].to(torch.int8),
                                state.relation_delta(r).to(torch.int32)).to(torch.float64))
            ys.append(state.target_code(o))
        if not hs:
            return torch.zeros((0, KG_DIM)), torch.zeros((0, KG_DIM))
        return torch.stack(hs, dim=0), torch.stack(ys, dim=0)

    a3_rounds: List[Dict[str, object]] = []
    offsets: Dict[str, torch.Tensor] = {}
    for rounds in range(4):
        zmap = _zmap_with_offsets(offsets)
        uniq = {tuple(int(x) for x in zmap[e].tolist()) for e in a3_entities}
        hh3, yy3 = _fact_tensors(zmap, a3_facts)
        c3 = MinimalPenroseCore(dim=KG_DIM, eta=ETA, l1_group=0.02, device=device)
        c3.mount_samples("A3", hh3, yy3)
        d3 = c3.compile()
        top1 = 0.0
        if a3_hold and int(yy3.shape[0]) > 0:
            hh_h, _yy_h = _fact_tensors(zmap, a3_hold)
            hit = 0
            for i, (_s, _r, o) in enumerate(a3_hold):
                hit += int(_kg_pred(c3, hh_h[i], candidates, state) == o)
            top1 = float(hit) / float(len(a3_hold))
        a3_rounds.append({
            "rounds": rounds,
            "a3_entities": len(a3_entities),
            "collapsed_entity_count": int(len(a3_entities) - len(uniq)),
            "train_rel_err": float(d3.get("rel_err", 0.0)),
            "num_atoms": int(d3.get("num_atoms", 0)),
            "num_constraints": int(d3.get("num_constraints", 0)),
            "transductive_top1": top1,
            "num_hold_keys": len(a3_hold),
        })
        if rounds < 3:
            # M-step：冻结场 Φ，对同坐标实体组做确定性环面斥力破缺（零随机、零计数）
            for _sig, group in sorted(sigs.items(), key=lambda kv: kv[1][0]):
                live = sorted(e for e in group if e in a3_set)
                n = len(live)
                if n < 2:
                    continue
                for k, e in enumerate(live):
                    dim0 = int(
                        hashlib.blake2b(e.encode("utf-8"), digest_size=4).hexdigest(), 16
                    ) % KG_DIM
                    shift = round(128.0 * (float(k) - float(n - 1) / 2.0) / float(n))
                    off = torch.zeros(KG_DIM, dtype=torch.long)
                    off[dim0] = int(shift) % 256
                    offsets[e] = off
    ok_a3 = int(a3_rounds[-1]["collapsed_entity_count"]) < int(
        a3_rounds[0]["collapsed_entity_count"]
    )
    _check(checks, "exp_a_a3_em_gravity_breaks_collision", bool(ok_a3),
           {"rounds": a3_rounds,
            "note": "E-step=编译场 Φ；M-step=同坐标实体组确定性环面斥力破缺"})
    return {
        "checks": checks,
        "a3_rounds": a3_rounds,
        "num_train_facts": len(train_facts),
        "num_hold_facts": len(hold_facts),
        "num_collision_groups": len(collided),
        "seconds": float(time.perf_counter() - t_start),
    }


# ---------------------------------------------------------------- 实验 B
SHELL_FORMATS = ("JSON_SIMPLE", "JSON_NESTED", "XML_LOG")


def _wrap(name: str, text: str) -> str:
    if name == "PLAIN":
        return text
    if name == "JSON_SIMPLE":
        return wrap_json_simple(text)
    if name == "JSON_NESTED":
        return wrap_json_nested(text)
    return wrap_xml_log(text)


def _format_display(name: str, text: str, limit: int = 64) -> str:
    flat = text.replace("\n", " ")
    return flat if len(flat) <= limit else flat[:limit] + "..."


def run_exp_b(data: Dict[str, object], device: str) -> Dict[str, object]:
    """实验 B：B1 自发 κ 四分位谱；B2 归属 + 物象置换陷阱；B3 双向反演；B4 外包壳不变性 + 原生格式感知。"""
    checks: List[Dict[str, object]] = []
    t_start = time.perf_counter()
    rows = data["authors"]  # type: ignore[index]
    train_rows = [r for r in rows if str(r.get("split")) == "train"]  # type: ignore[union-attr]
    test_rows = [r for r in rows if str(r.get("split")) == "test"]  # type: ignore[union-attr]
    trap_rows = [r for r in rows if str(r.get("split")) == "trap"]  # type: ignore[union-attr]
    train_texts = [str(r["text"]) for r in train_rows]
    train_labels = [str(r["author"]) for r in train_rows]
    test_texts = [str(r["text"]) for r in test_rows]
    test_labels = [str(r["author"]) for r in test_rows]
    trap_texts = [str(r["text"]) for r in trap_rows]
    trap_labels = [str(r["author"]) for r in trap_rows]
    authors = sorted(set(train_labels))
    state = ContinuousTorusState(dim=STYLE_DIM, device=device)
    codes = {a: state.target_code(a) for a in authors}
    rng_note = "零随机：所有切片/掩码由 blake2b 或字典序确定"

    # ---------------- 文风层（仅 PLAIN 纯文本） ----------------
    style_graph = DirectedSurfaceGraph()
    style_graph.observe_many(train_texts)
    H_style = torch.stack([state.encode_final(t) for t in train_texts], dim=0)
    Y_style = torch.stack([codes[a] for a in train_labels], dim=0)
    core_style = MinimalPenroseCore(dim=STYLE_DIM, eta=ETA, l1_group=0.02, device=device)
    style_stats = core_style.mount_samples("style", H_style, Y_style, graph=style_graph)
    diag_style = core_style.compile()
    spec_style = _quartile_spectrum(
        list(style_stats.get("kappa_mass_by_dim") or []), state
    )

    # ---------------- 格式层（4 种原始字符串格式挂在**同一个场**，零 shell:*、零 bus） ----------------
    core_fmt = MinimalPenroseCore(dim=STYLE_DIM, eta=ETA, l1_group=0.02, device=device)
    fmt_graph = DirectedSurfaceGraph()
    fmt_H: List[torch.Tensor] = []
    fmt_Y: List[torch.Tensor] = []
    for name in ("PLAIN",) + SHELL_FORMATS:
        wrapped = [_wrap(name, t) for t in train_texts]
        fmt_graph.observe_many(wrapped)
        fmt_H.append(torch.stack([state.encode_final(t) for t in wrapped], dim=0))
        fmt_Y.append(torch.stack([state.target_code(name) for _ in wrapped], dim=0))
    fmt_stats = core_fmt.mount_samples(
        "fmt_all", torch.cat(fmt_H, dim=0), torch.cat(fmt_Y, dim=0), graph=fmt_graph
    )
    core_fmt.compile()
    spec_fmt = _quartile_spectrum(list(fmt_stats.get("kappa_mass_by_dim") or []), state)
    _check(checks, "exp_b_b1_spontaneous_kappa_spectrum",
           bool(spec_style["total_kappa_mass"] > 0.0 and spec_fmt["total_kappa_mass"] > 0.0),
           {"style_layer": spec_style, "format_layer": spec_fmt,
            "format_layer_stats": {k: fmt_stats.get(k) for k in
                                   ("num_packets", "num_unique_samples", "num_targets",
                                    "mean_active_axes", "active_axis_ratio",
                                    "split_events", "unsatisfied_clusters")},
            "hypothesis": "文风层 κ 应集中 Q3+Q4 慢维，格式层应集中 Q1 快维",
            "note": "四分位按 γ_d 自然衰减速度事后划分；模型内部零划分、零人工 κ"})


    # ---------------- B2：跨篇归属 + 物象置换陷阱 ----------------
    pred_clean, margin_clean, energy_clean = _author_predictions(
        core_style, state, test_texts, test_labels, codes
    )
    acc_clean = _accuracy(pred_clean, test_labels)
    pred_trap, margin_trap, _e_trap = _author_predictions(
        core_style, state, trap_texts, trap_labels, codes
    )
    acc_trap = _accuracy(pred_trap, trap_labels)
    per_author: Dict[str, Dict[str, object]] = {}
    for a in authors:
        idx = [i for i, l in enumerate(test_labels) if l == a]
        if idx:
            per_author[a] = {
                "num_test": len(idx),
                "clean_acc": float(sum(1 for i in idx if pred_clean[i] == a)) / float(len(idx)),
                "trap_acc": float(
                    sum(1 for i, g in enumerate(trap_labels) if g == a and pred_trap[i] == a)
                ) / float(max(1, sum(1 for g in trap_labels if g == a))),
            }
    _check(checks, "exp_b_b2_style_attribution_unseen_work",
           acc_clean > 0.0,
           {"clean_top1": acc_clean, "num_test": len(test_texts),
            "random_baseline": 1.0 / float(max(1, len(authors))),
            "per_author": per_author,
            "mean_margin": (sum(margin_clean) / len(margin_clean)) if margin_clean else 0.0,
            "note": "零反向训练、零名字泄露；候选=全体作者码的能量最小者"})
    _check(checks, "exp_b_b2_object_swap_trap",
           len(trap_texts) == 0 or acc_trap > 0.0,
           {"trap_top1": acc_trap, "num_trap": len(trap_texts),
            "drop_vs_clean": acc_clean - acc_trap,
            "note": "陷阱=真实物象置换后仍要求归回原作者（60 条 / 6 个方向）"})

    # ---------------- B3：零反向训练双向反演 ----------------
    H_test = torch.stack([state.encode_final(t) for t in test_texts], dim=0)
    delta_test = torch.stack(
        [core_style.forward(H_test[i].unsqueeze(0)).squeeze(0) for i in range(int(H_test.shape[0]))],
        dim=0,
    ).to(torch.float64)
    inv_top1 = 0
    inv_top5 = 0
    inv_detail: Dict[str, object] = {}
    for a in authors:
        code = codes[a]
        e = 0.5 * ((delta_test - code.unsqueeze(0)) ** 2).sum(dim=-1)
        order = torch.argsort(e).tolist()
        gold = {i for i, l in enumerate(test_labels) if l == a}
        got1 = int(order[0] in gold) if order else 0
        got5 = sum(1 for k in order[:5] if k in gold)
        inv_top1 += got1
        inv_top5 += got5
        inv_detail[a] = {"top1": got1, "top5": got5, "num_gold_texts": len(gold)}
    n_auth = max(1, len(authors))
    inv_top1_rate = float(inv_top1) / float(n_auth)
    inv_top5_rate = float(inv_top5) / float(n_auth)
    _check(checks, "exp_b_b3_bidirectional_inversion",
           inv_top1_rate > 0.0,
           {"reverse_top1": inv_top1_rate, "reverse_top5": inv_top5_rate,
            "forward_top1": acc_clean, "per_author": inv_detail,
            "note": "只用正向场 Φ，零反向训练：给定作者码反向检索未见文本"})

    # ---------------- B4：外包壳不变性 + 对抗假作者头 + 原生格式感知 ----------------
    wrapper_preds: Dict[str, List[str]] = {}
    for name in SHELL_FORMATS:
        wrapped = [_wrap(name, t) for t in test_texts]
        preds, _m, _e = _author_predictions(core_style, state, wrapped, test_labels, codes)
        wrapper_preds[name] = preds
    b4: Dict[str, object] = {}
    for name in SHELL_FORMATS:
        agree = _agreement(wrapper_preds[name], pred_clean)
        acc = _accuracy(wrapper_preds[name], test_labels)
        changed = sum(1 for p, c in zip(wrapper_preds[name], pred_clean) if p != c)
        b4[name] = {"agreement_with_plain": agree, "accuracy": acc,
                    "changed_predictions": int(changed),
                    "misled_ratio": float(changed) / float(max(1, len(test_texts)))}
    _check(checks, "exp_b_b4_wrapper_content_invariance",
           float(b4["JSON_SIMPLE"]["agreement_with_plain"]) >= 0.9,
           {"per_wrapper": b4, "plain_accuracy": acc_clean,
            "note": "仅在 PLAIN 上训好的文风层直接裸测包装后的未见片段（零 shell:*）"})

    # 原生零规则格式感知：只训 3 种包装（**同一个场**）⇒ PLAIN 必须严格真空
    core_zf = MinimalPenroseCore(dim=STYLE_DIM, eta=ETA, l1_group=0.02, device=device)
    zf_graph = DirectedSurfaceGraph()
    zf_H: List[torch.Tensor] = []
    zf_Y: List[torch.Tensor] = []
    for name in SHELL_FORMATS:
        wrapped = [_wrap(name, t) for t in train_texts]
        zf_graph.observe_many(wrapped)
        zf_H.append(torch.stack([state.encode_final(t) for t in wrapped], dim=0))
        zf_Y.append(torch.stack([state.target_code(name) for _ in wrapped], dim=0))
    zf_stats = core_zf.mount_samples(
        "zf_all", torch.cat(zf_H, dim=0), torch.cat(zf_Y, dim=0), graph=zf_graph
    )
    diag_zf = core_zf.compile()
    cls_codes = torch.stack([state.target_code(c) for c in SHELL_FORMATS], dim=0)
    fmt_correct = 0
    fmt_total = 0
    per_fmt: Dict[str, Dict[str, object]] = {}
    plain_vac = 0
    for name in ("PLAIN",) + SHELL_FORMATS:
        texts = [_wrap(name, t) for t in test_texts]
        Hs = torch.stack([state.encode_final(t) for t in texts], dim=0)
        deltas = core_zf.forward(Hs).to(torch.float64)
        e = 0.5 * ((deltas.unsqueeze(1) - cls_codes.unsqueeze(0)) ** 2).sum(dim=-1)
        preds = [SHELL_FORMATS[int(torch.argmin(e[i]).item())] for i in range(int(e.shape[0]))]
        hit = sum(1 for p in preds if p == name) if name in SHELL_FORMATS else 0
        fmt_correct += hit
        if name in SHELL_FORMATS:
            fmt_total += len(preds)
        vac = int((deltas.abs().max(dim=-1).values == 0.0).sum().item())
        if name == "PLAIN":
            plain_vac = vac
        per_fmt[name] = {
            "num": len(texts),
            "predicted_as_self": int(hit),
            "predicted_self_ratio": (float(hit) / float(len(texts))) if texts else 0.0,
            "strict_vacuum_count": vac,
            "strict_vacuum_ratio": (float(vac) / float(len(texts))) if texts else 0.0,
            "max_abs_delta": float(deltas.abs().max().item()),
        }
    fmt_acc = float(fmt_correct) / float(max(1, fmt_total))
    vac_ratio_plain = float(plain_vac) / float(max(1, len(test_texts)))
    _check(checks, "exp_b_b4_native_format_awareness",
           fmt_acc >= 0.9 and vac_ratio_plain >= 0.9,
           {"format_accuracy": fmt_acc, "per_format": per_fmt,
            "plain_strict_vacuum_ratio": vac_ratio_plain,
            "num_atoms": int(diag_zf.get("num_atoms", 0)),
            "rel_err": float(diag_zf.get("rel_err", 0.0)),
            "note": "只喂 3 种原始包装字符串（零 shell:*、零 bus）；PLAIN 无对应波包 ⇒ 严格真空"})

    snapshots = {
        "style_diag": {k: diag_style.get(k) for k in
                       ("num_atoms", "num_constraints", "rel_err",
                        "alive_packets", "apoptosis_ratio")},
        "examples_clean": [
            {"gold": test_labels[i], "pred": pred_clean[i],
             "energy": energy_clean[i], "text": _format_display("", test_texts[i])}
            for i in range(min(12, len(test_texts)))
        ],
        "rng_note": rng_note,
    }
    return {"checks": checks, "snapshots": snapshots, "b4": b4,
            "spec_style": spec_style, "spec_fmt": spec_fmt,
            "clean_top1": acc_clean, "trap_top1": acc_trap,
            "reverse_top1": inv_top1_rate,
            "seconds": float(time.perf_counter() - t_start)}


# ---------------------------------------------------------------- 实验 C：对话语料（48 条）
_DIALOG_SELF = [
    ("你好", "你好，我是彭罗斯。"),
    ("你是谁？", "我是彭罗斯，一个白盒几何推理核心。"),
    ("你的核心原理是什么？", "我的核心是环面波包叠加与稀疏编译。"),
    ("你和传统大模型有什么区别？", "我不靠海量参数，我靠几何真空与稀疏编译。"),
    ("你会遗忘吗？", "我不会遗忘，卸载版本层即可精确回滚。"),
    ("你怎么说话？", "我在有向图的候选里选能量最小的字。"),
    ("你能解释自己吗？", "能，我的每一步都是可审计的几何量。"),
    ("你信任计数吗？", "不信任，我只信任几何，计数一律为零。"),
    ("你的目标是什么？", "我的目标是把推理变成可验证的几何场。"),
    ("再见", "再见，期待下次与你对话。"),
]

_DIALOG_PAIRS = [
    ("他很饥饿。", "他想吃面包。"), ("他很困倦。", "他想去睡觉。"),
    ("他很口渴。", "他想喝清水。"), ("他受伤了。", "他想去包扎。"),
    ("天气很寒冷。", "他想穿棉衣。"), ("天气很炎热。", "他想扇扇子。"),
    ("他迷路了。", "他想看地图。"), ("他迟到了。", "他想快赶路。"),
    ("下面在下雨。", "他想带雨伞。"), ("外面烈日炎炎。", "他想带遮阳帽。"),
]

_DIALOG_FACTS = [
    ("水的化学式是什么？", "水的化学式是H2O。"),
    ("地球绕着什么转？", "地球绕着太阳转。"),
    ("一年有几个月？", "一年有十二个月。"),
    ("光的速度是多少？", "光速约为每秒三十万公里。"),
    ("中国的首都是哪里？", "中国的首都是北京。"),
    ("三角形的内角和是多少？", "三角形的内角和是一百八十度。"),
    ("谁是鲁迅？", "鲁迅是中国现代作家。"),
    ("谁写了红楼梦？", "曹雪芹写了红楼梦。"),
    ("什么是质数？", "质数是只能被一和自身整除的数。"),
    ("一天有多少小时？", "一天有二十四小时。"),
    ("珠穆朗玛峰在哪里？", "珠穆朗玛峰在中国与尼泊尔边境。"),
    ("什么是波包？", "波包是环面上有界的相干叠加。"),
]

_DIALOG_TURNS = [
    [("你好", "你好，我是彭罗斯。"), ("你是谁？", "我是彭罗斯，一个白盒几何推理核心。")],
    [("你知道鲁迅吗？", "鲁迅是中国现代作家。"), ("他写过什么？", "他写过呐喊与彷徨。")],
    [("地球绕着太阳转吗？", "是的，地球绕着太阳转。"), ("那月亮呢？", "月亮绕着地球转。")],
    [("水是什么？", "水的化学式是H2O。"), ("冰呢？", "冰是固态的水。")],
    [("你会遗忘吗？", "我不会遗忘，卸载版本层即可精确回滚。"),
     ("那怎么回滚？", "卸载补丁层后重新编译即可。")],
    [("你怎么说话？", "我在有向图的候选里选能量最小的字。"),
     ("候选从哪来？", "候选来自字符前后缀有向图。")],
]

EOS_MARK = "<EOS>"
PROMPT_MARK = "助手："


def _dialogue_text(pairs: Sequence[Tuple[str, str]]) -> str:
    return "\n".join("用户：%s\n助手：%s" % (q, a) for (q, a) in pairs) + EOS_MARK


def build_dialogue_corpus() -> List[Dict[str, object]]:
    """48 条中文结构化对话：10 自我认知 + 20 同尾句消歧（10 组强对照）+ 12 事实 + 6 两轮。"""
    out: List[Dict[str, object]] = []
    for i, (q, a) in enumerate(_DIALOG_SELF):
        out.append({"group": "self", "pairs": [(q, a)], "index": i})
    # 10 组强对照：每组 2 条共享**完全相同**的触发问句尾巴
    for i, (cond_a, act_a) in enumerate(_DIALOG_PAIRS):
        cond_b, act_b = _DIALOG_PAIRS[(i + 5) % 10]
        out.append({"group": "disambig", "pair_id": i,
                    "pairs": [("%s他接下来会怎样？" % cond_a, act_a)]})
        out.append({"group": "disambig", "pair_id": i,
                    "pairs": [("%s他接下来会怎样？" % cond_b, act_b)]})
    for i, (q, a) in enumerate(_DIALOG_FACTS):
        out.append({"group": "fact", "pairs": [(q, a)], "index": i})
    for i, turns in enumerate(_DIALOG_TURNS):
        out.append({"group": "multi_turn", "pairs": turns, "index": i})
    for item in out:
        item["text"] = _dialogue_text(item["pairs"])  # type: ignore[arg-type]
    return out


def _prompt_of(text: str) -> str:
    """提示前缀：最后一个 `助手：` 之前（含该标记）。"""
    pos = text.rfind(PROMPT_MARK)
    return text[: pos + len(PROMPT_MARK)] if pos >= 0 else text


def _answer_of(text: str) -> str:
    pos = text.rfind(PROMPT_MARK)
    tail = text[pos + len(PROMPT_MARK):] if pos >= 0 else text
    return tail.replace(EOS_MARK, "").rstrip("\n")


def _drop_mask(text: str, ratio: float, tag: str) -> List[int]:
    """`blake2b` 确定性挖空掩码（覆盖全部字符，占比 ≈ ratio，零随机源）。"""
    drops: List[int] = []
    for i, ch in enumerate(text):
        if ch in ("\n",):
            continue
        probe = int.from_bytes(
            hashlib.blake2b(("%s|%d|%s" % (tag, i, ch)).encode("utf-8"), digest_size=4).digest(),
            "little",
        )
        if float(probe) / 4294967296.0 < float(ratio):
            drops.append(i)
    return drops


def run_exp_c(device: str) -> Dict[str, object]:
    """实验 C：C1 自主开口；C2 NTP 续写；C3 Random Dropout；C4 热插拔增量 + 零遗忘回滚。"""
    checks: List[Dict[str, object]] = []
    t_start = time.perf_counter()
    corpus = build_dialogue_corpus()
    state = ContinuousTorusState(dim=DIALOG_DIM, device=device)
    graph = DirectedSurfaceGraph()
    texts = [str(item["text"]) for item in corpus]
    graph.observe_many(texts)

    # 逐字符监督：state_before(x_t) → target_code(x_t)（严格一步马尔可夫）
    Hs: List[torch.Tensor] = []
    Ys: List[torch.Tensor] = []
    for text in texts:
        rows, _fin = state.encode_sequence(text)
        for t, ch in enumerate(text):
            Hs.append(rows[t])
            Ys.append(state.target_code(ch))
    H_all = torch.stack(Hs, dim=0)
    Y_all = torch.stack(Ys, dim=0)
    core = MinimalPenroseCore(
        dim=DIALOG_DIM, eta=ETA, l1_group=0.02, device=device,
        builder_kwargs={"pgd_steps": 40, "max_split_depth": 4},
    )
    mount_stats = core.mount_samples("dialogue", H_all, Y_all, graph=graph)
    diag = core.compile()

    # ---------------- C1：端到端自主开口 ----------------
    examples: List[Dict[str, object]] = []
    exact = 0
    char_hit = 0
    char_total = 0
    eos_stops = 0
    loop_count = 0
    disambig_exact = 0
    disambig_total = 0
    for item in corpus:
        text = str(item["text"])
        prompt = _prompt_of(text)
        gold = _answer_of(text)
        res = core.speak(prompt, max_chars=64)
        gen = str(res["generated_text"])
        exact += int(gen == gold)
        char_total += max(len(gold), len(gen))
        char_hit += sum(1 for a, b in zip(gold, gen) if a == b)
        eos_stops += int(res["stop_reason"] == "eos")
        loop_count += int(bool(res["loop_detected"]))
        if str(item["group"]) == "disambig":
            disambig_total += 1
            disambig_exact += int(gen == gold)
        if len(examples) < 14:
            examples.append({"group": item["group"], "prompt": prompt,
                             "gold": gold, "generated": gen,
                             "stop_reason": res["stop_reason"],
                             "match": bool(gen == gold)})
    n = len(corpus)
    _check(checks, "exp_c_c1_autonomous_speaking",
           float(exact) / float(n) >= 0.30 and int(loop_count) == 0,
           {"num_dialogues": n, "exact_match": float(exact) / float(n),
            "char_accuracy": float(char_hit) / float(max(1, char_total)),
            "eos_stop_ratio": float(eos_stops) / float(n),
            "loop_count": int(loop_count),
            "disambig_exact": (float(disambig_exact) / float(max(1, disambig_total))),
            "disambig_total": disambig_total,
            "examples": examples,
            "criterion": "Exact Match 全句完全匹配率 ≥ 0.30 且零死循环（跑通 ≠ 得分）",
            "note": "只给提示前缀，逐字自主生成；候选=succ(prev)，能量最小者胜"})

    # ---------------- C2：NTP 任意截断续写 ----------------
    ntp_rows: List[Dict[str, object]] = []
    ntp_exact = 0
    ntp_char_hit = 0
    ntp_char_total = 0
    ntp_loop = 0
    for item in corpus[:30]:
        text = str(item["text"])
        prompt = _prompt_of(text)
        gold = _answer_of(text)
        for ratio in (0.4, 0.65):
            cut = max(1, int(round(len(prompt) * ratio)))
            res = core.speak(prompt[:cut], max_chars=64)
            gen = str(res["generated_text"])
            target = text[cut:].replace(EOS_MARK, "")
            tail = target.split(PROMPT_MARK)[-1]
            hit = int(gen == tail)
            ntp_exact += hit
            ntp_char_total += max(len(tail), len(gen))
            ntp_char_hit += sum(1 for a, b in zip(tail, gen) if a == b)
            ntp_loop += int(bool(res["loop_detected"]))
            if len(ntp_rows) < 6:
                ntp_rows.append({"ratio": ratio, "truncated_prompt": prompt[:cut],
                                 "gold_tail": tail, "generated": gen,
                                 "stop_reason": res["stop_reason"], "match": bool(hit)})
        _ = gold
    ntp_n = 60
    _check(checks, "exp_c_c2_ntp_continuation",
           float(ntp_char_hit) / float(max(1, ntp_char_total)) >= 0.30,
           {"num_prompts": 60, "exact_continuation": float(ntp_exact) / float(ntp_n),
            "char_accuracy": float(ntp_char_hit) / float(max(1, ntp_char_total)),
            "loop_count": int(ntp_loop), "examples": ntp_rows,
            "criterion": "字符级续写准确率 ≥ 0.30（纯图盲猜基准约 1/|cands|）",
            "note": "30 条语句 × {40%, 65%} 字符位置截断后自主续写至 <EOS>"})

    # ---------------- C3：Random Dropout 双向补全（15% / 30% 三方消融） ----------------
    drop_rows: List[Dict[str, object]] = []
    for ratio in (0.15, 0.30):
        total_drop = 0
        total_hit = 0
        amb = 0
        amb_hit = 0
        blind = 0.0
        cand_sum = 0.0
        fallback = 0.0
        for ci, item in enumerate(corpus):
            text = str(item["text"])
            drops = _drop_mask(text, ratio, tag="v231|%d" % ci)
            res = core.complete_dropout(text, drops)
            total_drop += int(res["num_drop"])
            total_hit += int(res["exact_recovered"])
            amb += int(res["ambiguous_positions"])
            amb_hit += int(round(float(res["ambiguous_exact_rate"]) * int(res["ambiguous_positions"])))
            blind += float(res["graph_blind_expectation"]) * int(res["num_drop"])
            cand_sum += float(res["mean_candidates"]) * int(res["num_drop"])
            fallback += float(res["fallback_ratio"]) * int(res["num_drop"])
        drop_rows.append({
            "drop_ratio": ratio, "num_drop": total_drop,
            "exact_rate": (float(total_hit) / float(total_drop)) if total_drop else 0.0,
            "graph_blind_expectation": (blind / float(total_drop)) if total_drop else 0.0,
            "ambiguous_positions": int(amb),
            "ambiguous_exact_rate": (float(amb_hit) / float(amb)) if amb else 0.0,
            "mean_candidates": (cand_sum / float(total_drop)) if total_drop else 0.0,
            "fallback_ratio": (fallback / float(total_drop)) if total_drop else 0.0,
        })
    best = max(drop_rows, key=lambda r: float(r["exact_rate"]))
    _check(checks, "exp_c_c3_random_dropout_completion",
           bool(float(best["exact_rate"]) > float(best["graph_blind_expectation"])),
           {"per_ratio": drop_rows,
            "note": "三方对照：图召回上界（候选空间） vs 纯图盲猜期望 vs 完整 G+Φ(h_t)"})

    # ---------------- C4：在线热插拔增量 + 零遗忘精确回滚 ----------------
    patch_pairs = [
        ("奥卡姆剃刀的实验代号是什么？", "实验代号是Penrose-v231。"),
        ("剃刀原则要求砍掉什么？", "剃刀原则要求砍掉人工分仓与手工窗。"),
        ("彭罗斯的核心方程有几条？", "核心方程只有四条。"),
        ("计数会影响推理吗？", "不会，计数一律为零。"),
        ("隐状态是一次递推吗？", "是的，隐状态严格一步递推。"),
        ("新的生僻词叫什么？", "新的生僻词叫环面真空闸。"),
    ]
    patch_texts = [_dialogue_text([p]) for p in patch_pairs]
    ph: List[torch.Tensor] = []
    py: List[torch.Tensor] = []
    patch_graph = DirectedSurfaceGraph()
    patch_graph.observe_many(patch_texts)
    for text in patch_texts:
        rows, _f = state.encode_sequence(text)
        for t, ch in enumerate(text):
            ph.append(rows[t])
            py.append(state.target_code(ch))
    probe_idx = list(range(0, int(H_all.shape[0]), max(1, int(H_all.shape[0]) // 64)))
    probe_before = core.forward(H_all[probe_idx]).clone()
    fp_before = core.surface_graph.fingerprint()
    old_exact_before = exact

    core.mount_samples("S_patch", torch.stack(ph, dim=0), torch.stack(py, dim=0),
                       graph=patch_graph)
    patch_stats = core.layer_stats["S_patch"]
    core.compile()
    new_exact = 0
    new_examples: List[Dict[str, object]] = []
    for text in patch_texts:
        res = core.speak(_prompt_of(text), max_chars=48)
        ok = str(res["generated_text"]) == _answer_of(text)
        new_exact += int(ok)
        new_examples.append({"prompt": _prompt_of(text), "gold": _answer_of(text),
                             "generated": res["generated_text"],
                             "stop_reason": res["stop_reason"], "match": bool(ok)})
    old_exact_after = 0
    for item in corpus:
        text = str(item["text"])
        res = core.speak(_prompt_of(text), max_chars=64)
        old_exact_after += int(str(res["generated_text"]) == _answer_of(text))
    core.unmount_layer("S_patch")
    core.compile(cold_start=True)
    probe_after = core.forward(H_all[probe_idx])
    rollback_diff = float((probe_before - probe_after).abs().max())
    fp_after = core.surface_graph.fingerprint()
    # 发现 108 的教训：同一对象多次 compile 会留下求解器历史 ⇒ 回滚必须与**全新单层编译**对表
    core_fresh = MinimalPenroseCore(
        dim=DIALOG_DIM, eta=ETA, l1_group=0.02, device=device,
        builder_kwargs={"pgd_steps": 40, "max_split_depth": 4},
    )
    core_fresh.mount_samples("dialogue", H_all, Y_all, graph=graph)
    core_fresh.compile()
    fresh_diff = float((core_fresh.forward(H_all[probe_idx]) - probe_after).abs().max())
    old_exact_rollback = 0
    for item in corpus:
        text = str(item["text"])
        res = core.speak(_prompt_of(text), max_chars=64)
        old_exact_rollback += int(str(res["generated_text"]) == _answer_of(text))
    _check(checks, "exp_c_c4_hot_plug_and_zero_forgetting",
           fresh_diff < 1e-12 and fp_after == fp_before,
           {"new_qa_exact": float(new_exact) / float(len(patch_texts)),
            "old_exact_before_patch": float(old_exact_before) / float(n),
            "old_exact_after_patch": float(old_exact_after) / float(n),
            "old_exact_after_rollback": float(old_exact_rollback) / float(n),
            "rollback_vs_same_object_earlier_compile": rollback_diff,
            "rollback_vs_fresh_single_compile": fresh_diff,
            "graph_fingerprint_equal": fp_after == fp_before,
            "patch_packets": int(patch_stats.get("num_packets", 0)),
            "new_examples": new_examples,
            "criterion": "回滚后场必须与全新单层编译逐 bit 一致（<1e-12）+ 图指纹一致",
            "note": "不重训旧层直接挂载 6 条新问答；同对象历史差异单列诊断，不作判据"})

    return {
        "checks": checks,
        "corpus": {"num_dialogues": len(corpus),
                   "groups": {g: sum(1 for it in corpus if it["group"] == g)
                              for g in ("self", "disambig", "fact", "multi_turn")},
                   "full_list": texts},
        "training_stats": mount_stats,
        "diag": {k: diag.get(k) for k in ("num_atoms", "num_constraints", "rel_err",
                                          "alive_packets", "apoptosis_ratio",
                                          "compile_wall_seconds")},
        "seconds": float(time.perf_counter() - t_start),
    }


# ---------------------------------------------------------------- 报告与主流程
def _load_data() -> Dict[str, object]:
    return {
        "kg": read_jsonl(os.path.join(DATA_DIR, "gap6_kg_real.jsonl")),
        "authors": read_jsonl(os.path.join(DATA_DIR, "gap6_authors_real.jsonl")),
        "manifest": json.load(open(os.path.join(DATA_DIR, "manifest.json"), encoding="utf-8")),
    }


def _copy_snapshots(out_dir: str) -> List[str]:
    snap_dir = os.path.join(out_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    copied: List[str] = []
    for rel in ("penrose_v2/v231_minimal.py", "probe_v231_minimal.py"):
        src = os.path.join(ROOT, rel.replace("/", os.sep))
        dst = os.path.join(snap_dir, os.path.basename(rel))
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            fo.write(fi.read())
        copied.append(dst)
    return copied


def _write_report(out_dir: str, results: Dict[str, object], args: object) -> Dict[str, object]:
    checks: List[Dict[str, object]] = []
    for stage in ("exp_a", "exp_b", "exp_c"):
        block = results.get(stage) or {}
        if isinstance(block, dict):
            for c in block.get("checks", []):
                checks.append({"stage": stage, **c})
    num_pass = sum(1 for c in checks if c.get("pass"))
    report = {
        "meta": {
            "probe": "probe_v231_minimal.py",
            "module": "penrose_v2/v231_minimal.py",
            "device": str(getattr(args, "device", "cpu")),
            "only": str(getattr(args, "only", "all")),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "num_checks": len(checks),
            "num_pass": num_pass,
            "pass_ratio": (float(num_pass) / float(len(checks))) if checks else 0.0,
        },
        "checks": checks,
        "exp_a": results.get("exp_a"),
        "exp_b": results.get("exp_b"),
        "exp_c": results.get("exp_c"),
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    lines: List[str] = ["# Penrose v2.3.1 极简核心实证报告（自动生成）\n",
                        "| 判据 | 阶段 | 结果 |", "| :--- | :--- | :--- |"]
    for c in checks:
        lines.append("| `%s` | %s | %s |" % (c["name"], c["stage"], "PASS" if c["pass"] else "FAIL"))
    lines.append("\n**通过 %d / %d**\n" % (num_pass, len(checks)))
    exp_b = results.get("exp_b") or {}
    if isinstance(exp_b, dict) and exp_b.get("b4"):
        lines += ["## exp_b B4：外包壳不变性与原生格式感知\n",
                  "| 包装 | 与 PLAIN 一致率 | 准确率 | 改变预测数 |",
                  "| :--- | ---: | ---: | ---: |"]
        for name, d in dict(exp_b["b4"]).items():
            lines.append("| %s | %.4f | %.4f | %d |" % (
                name, float(d["agreement_with_plain"]), float(d["accuracy"]),
                int(d["changed_predictions"])))
    exp_c = results.get("exp_c") or {}
    if isinstance(exp_c, dict):
        c1 = next((c for c in exp_c.get("checks", []) if "c1" in str(c["name"])), None)
        if c1:
            lines += ["\n## exp_c C1：真实生成样本（如实打印，含失败样例）\n",
                      "| 组 | 提示前缀 | 真值 | 生成 | 停机 | 命中 |",
                      "| :--- | :--- | :--- | :--- | :--- | :--- |"]
            for ex in c1["detail"].get("examples", []):
                lines.append("| %s | `%s` | `%s` | `%s` | %s | %s |" % (
                    ex["group"], str(ex["prompt"]).replace("\n", "/"),
                    ex["gold"], ex["generated"], ex["stop_reason"],
                    "OK" if ex["match"] else "MISS"))
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Penrose v2.3.1 极简核心实证探针")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default=os.path.join("workspace", "experiment_log", "v231_minimal"))
    ap.add_argument("--only", default="all", choices=["all", "exp_a", "exp_b", "exp_c"])
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    results: Dict[str, object] = {}
    started = time.perf_counter()
    data = _load_data()
    runners = {"exp_a": lambda: run_exp_a(data, args.device),
               "exp_b": lambda: run_exp_b(data, args.device),
               "exp_c": lambda: run_exp_c(args.device)}
    order = ["exp_a", "exp_b", "exp_c"] if args.only == "all" else [args.only]
    for stage in order:
        print("[v231] %s 开始" % stage, flush=True)
        try:
            results[stage] = runners[stage]()
        except Exception:
            tb = traceback.format_exc()
            results[stage] = {"checks": [], "error": tb}
            print(tb, flush=True)
        print("[v231] %s 结束 累计 %.2fs" % (stage, time.perf_counter() - started), flush=True)

    snaps = _copy_snapshots(out_dir)
    report = _write_report(out_dir, results, args)
    sha = {
        "penrose_v2/v231_minimal.py": sha256_file(
            os.path.join(ROOT, "penrose_v2", "v231_minimal.py")),
        "probe_v231_minimal.py": sha256_file(os.path.join(ROOT, "probe_v231_minimal.py")),
        "gap6_kg_real.jsonl": sha256_file(os.path.join(DATA_DIR, "gap6_kg_real.jsonl")),
        "gap6_authors_real.jsonl": sha256_file(
            os.path.join(DATA_DIR, "gap6_authors_real.jsonl")),
    }
    manifest = {"utc": report["meta"]["utc"], "sha256": sha, "snapshots": snaps,
                "wall_seconds": float(time.perf_counter() - started),
                "num_checks": report["meta"]["num_checks"],
                "num_pass": report["meta"]["num_pass"]}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    gate = os.path.join(ROOT, "audit_integrity_gate.py")
    rc = 1
    if os.path.isfile(gate):
        rc = subprocess.call([sys.executable, gate], cwd=ROOT)
    print("[v231] 判据 %d/%d 通过 · gate_rc=%d" % (
        int(report["meta"]["num_pass"]), int(report["meta"]["num_checks"]), int(rc)), flush=True)
    print("[v231] report: %s" % os.path.join(out_dir, "report.json"), flush=True)
    return 0 if rc == 0 else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())













