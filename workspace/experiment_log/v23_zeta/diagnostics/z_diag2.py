# -*- coding: utf-8 -*-
r"""zeta 红判据根因诊断（第 2 轮）：只测量，不改判据。

D1（G6-1 `rel_err=0.794~0.811` 与 L1 无关 ⇒ 残差不可约）：
    检查 `observations()` 生成的 `(u -> v)` 是否**自相矛盾**（同一 u 要拟合多个不同的 v）。
    这是「一原子一目标码」候选池在真实多值图上不可满足的直接证据。
D2（`scale_mass` 全 0）：直接看 `weights` 在每个尺度区上的 |W| 与 κ>0 交集。
D3（G6-3 反演 40 条测试输出逐位相同）：`style_target` / `observe` 是否退化成常向量。
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from penrose_v2.v23_corpus_ops import (
    BUS_RANGE,
    SCALE_RANGES,
    GravitationalKeyInverter,
    MultiScaleFeatureCatcher,
    OpenUTF8MultiScaleCodec,
    RealCorpusManifoldEngine,
)

ROOT = os.path.join("workspace", "datasets", "gap6_real_json")
OUT = os.path.join("workspace", "logs", "z_diag2.txt")
LINES = []


def log(msg):
    LINES.append(str(msg))
    print(msg)


def read_jsonl(name):
    rows = []
    with open(os.path.join(ROOT, name), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def d1_conflict_census():
    rows = read_jsonl("gap6_kg_real.jsonl")
    train = [(str(r["subject"]), str(r["relation"]), str(r["object"]))
             for r in rows if str(r.get("split")) == "train"]
    eng = RealCorpusManifoldEngine(dim=256, intrinsic_dim=208, device="cpu", dense_cutoff=128)
    facts = eng.canonicalize_facts(train)
    coords = eng.initial_coords(facts)
    log("D1: raw=%d canonical=%d entity_coords=%d" % (len(train), len(facts), len(coords)))
    u, v = eng.observations(facts, coords)
    buckets = {}
    for i in range(u.shape[0]):
        key = u[i].to(torch.int16).tolist()
        key = tuple(key)
        buckets.setdefault(key, set()).add(tuple(round(float(x), 6) for x in v[i].tolist()))
    multi = {k: vals for k, vals in buckets.items() if len(vals) > 1}
    log("D1: distinct u=%d  u with >1 distinct v = %d  constraints involved = %d / %d (%.4f)" % (
        len(buckets), len(multi), sum(len(x) for x in multi.values()), len(facts),
        float(sum(len(x) for x in multi.values())) / float(max(1, len(facts)))))
    # 不可约下界：同一 u 的多个 v 无法同时满足时的最小残差估计
    num_irreducible = sum(len(x) - 1 for x in multi.values())
    log("D1: irreducible conflict count (Σ(|V_u|-1)) = %d ⇒ rel_err 下界 ≈ %.4f" % (
        num_irreducible, (float(num_irreducible) / float(max(1, len(facts)))) ** 0.5))
    ent = {}
    for (s, _r, _o) in facts:
        ent[s] = ent.get(s, 0) + 1
    log("D1: entities=%d  max facts per entity=%d  entities with >1 fact=%d" % (
        len(ent), max(ent.values()), sum(1 for x in ent.values() if x > 1)))


def d2_scale_mass():
    rows = read_jsonl("gap6_authors_real.jsonl")
    train = [(str(r["text"]), str(r["author"])) for r in rows
             if str(r.get("kind")) == "genuine" and str(r.get("split")) == "train"]
    test = [(str(r["text"]), str(r["author"])) for r in rows
            if str(r.get("kind")) == "genuine" and str(r.get("split")) == "test"]
    codec = OpenUTF8MultiScaleCodec(device="cpu")
    catcher = MultiScaleFeatureCatcher(codec=codec, device="cpu")
    stats = catcher.fit(train, scales=("micro", "meso", "macro"))
    layer = catcher.field
    m = int(layer.num_packets)
    w = layer.weights
    log("D2: num_packets=%d weights=%s kappa=%s reported_scale_mass=%s" % (
        m, tuple(w.shape), tuple(layer.kappa_axis.shape), stats.get("scale_mass")))
    for name, sl in (("rows[0:m]", slice(0, m)), ("rows[m:2m]", slice(m, 2 * m)),
                     ("all", slice(0, w.shape[0]))):
        log("D2: %s |W|sum=%.4f" % (name, float(w[sl].abs().sum())))
    axis_w = w[:m].abs()
    nz = (layer.kappa_axis.clamp(min=0.0) > 0.0).to(torch.float64)
    per_dim = (axis_w * nz).sum(dim=0)
    log("D2: per_dim sum=%.6f max=%.6f nonzero=%d" % (
        float(per_dim.sum()), float(per_dim.max()), int((per_dim > 0).sum())))
    for name, (lo, hi) in SCALE_RANGES.items():
        log("D2: scale %s [%d,%d) |W|sum=%.4f locked_sum=%.6f" % (
            name, lo, hi, float(axis_w[:, lo:hi].sum()), float(per_dim[lo:hi].sum())))
    lo, hi = BUS_RANGE
    log("D2: bus [%d,%d) |W|sum=%.4f locked_sum=%.6f" % (
        lo, hi, float(axis_w[:, lo:hi].sum()), float(per_dim[lo:hi].sum())))
    # 每颗原子：κ>0 的轴落在哪些尺度
    tags = list(getattr(catcher, "atom_scale_label", []))
    for i in range(min(6, m)):
        hot = torch.nonzero(nz[i] > 0).reshape(-1).tolist()
        sc = sorted({s for a in hot for s, (l2, h2) in SCALE_RANGES.items() if l2 <= a < h2})
        log("D2: atom[%d] tag=%s axes=%d scales=%s |W|[masked]=%.6f" % (
            i, tags[i] if i < len(tags) else "?", len(hot), sc, float((axis_w[i] * nz[i]).sum())))
    inv = GravitationalKeyInverter(style_codec=codec, entity_dim=32, bus_dim=16,
                                  style_dim=32, device="cpu")
    per_author = {a: [t for (t, aa) in train if aa == a] for a in sorted({a for (_t, a) in train})}
    inv.fit(per_author)
    log("D3: obs sums=%s" % ([round(float(inv.observe(t).sum()), 2) for (t, _a) in test[:6]],))
    obs0 = inv.observe(test[0][0])
    log("D3: obs pairwise max|Δ|=%s" % (
        [round(float((inv.observe(t) - obs0).abs().max()), 2) for (t, _a) in test[1:6]],))
    for a in inv.authors:
        st = inv.style_targets[a]
        log("D3: style_target[%s] sum=%.2f support=%d" % (a, float(st.sum()), int((st != 0).sum())))
    for a in inv.authors:
        log("D3: author_coord[%s]=%s" % (a, inv.author_coords[a].tolist()[:4]))
    o = inv.invert(inv.observe(test[0][0]))
    log("D3: invert(sample0) decoded=%s energy=%.6f -> %.6f disp=%.4f" % (
        o["decoded"], float(o["energy_init"]), float(o["energy_final"]),
        float(o["displacement_norm"])))


def main():
    d1_conflict_census()
    d2_scale_mass()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("written", OUT)


if __name__ == "__main__":
    main()
