# -*- coding: utf-8 -*-
r"""zeta 红判据的**根因诊断**（不改任何判据、不放宽任何阈值）。

两个待证明的假设：

* H1（G6-1 `rel_err=0.811` 的主因）：真实长尾图上 Group-L1 分组稀疏把候选原子杀得过多
  ⇒ 改**唯一**变量 `l1_group` 后 `rel_err` 应单调下降，且 `num_alive` 上升。
* H2（G6-3 `scale_mass` 全 0 / 40 条测试 `energy_init` 完全相同）：
  要么 `scale_mass` 读错字段，要么 `style_signature` 把所有文本映射成同一个向量。

只打印测量值，不做任何判定。
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from penrose_v2.v23_corpus_ops import (
    KAPPA_LAW,
    SCALE_RANGES,
    TEXT_DIM,
    GravitationalKeyInverter,
    MultiScaleFeatureCatcher,
    OpenUTF8MultiScaleCodec,
    RealCorpusManifoldEngine,
)

ROOT = os.path.join("workspace", "datasets", "gap6_real_json")
OUT = os.path.join("workspace", "logs", "z_diag_zeta.txt")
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


def kg_train():
    rows = read_jsonl("gap6_kg_real.jsonl")
    return [(str(r["subject"]), str(r["relation"]), str(r["object"]))
            for r in rows if str(r.get("split")) == "train"]


def h1_l1_sweep(train):
    log("=== H1: l1_group 扫描（G6-1 编译，唯一变量） ===")
    for l1 in (0.05, 0.01, 0.002, 0.0):
        eng = RealCorpusManifoldEngine(dim=256, intrinsic_dim=208, device="cpu", dense_cutoff=128)
        eng.l1_group = float(l1)
        eng.atlas_ledger = None
        eng.fit(train, rounds=0)
        summ = dict(eng.round_log[0]["compile"]) if eng.round_log else {}
        log("l1_group=%.4f  rel_err=%.6f  max_comp_rel_err=%.6f  atoms=%d alive=%d "
            "constraints=%d components=%d max_comp_atoms=%d by_path=%s" % (
                l1, float(summ.get("rel_err", -1)), float(summ.get("max_component_rel_err", -1)),
                int(summ.get("num_atoms", 0)), int(summ.get("num_alive", 0)),
                int(summ.get("num_constraints", 0)), int(summ.get("num_components", 0)),
                int(summ.get("max_component_atoms", 0)), summ.get("components_by_path")))
        del eng
        import gc
        gc.collect()


def h2_text_layer():
    rows = read_jsonl("gap6_authors_real.jsonl")
    train = [(str(r["text"]), str(r["author"])) for r in rows
             if str(r.get("kind")) == "genuine" and str(r.get("split")) == "train"]
    test = [(str(r["text"]), str(r["author"])) for r in rows
            if str(r.get("kind")) == "genuine" and str(r.get("split")) == "test"]
    codec = OpenUTF8MultiScaleCodec(device="cpu")
    catcher = MultiScaleFeatureCatcher(codec=codec, device="cpu")
    stats = catcher.fit(train, scales=("micro", "meso", "macro"))
    log("=== H2: 文本场 ===")
    log("num_atoms_total=%d exact_zero=%d alive=%d rel_err=%.6f components=%d scale_mass=%s" % (
        int(stats["num_atoms_total"]), int(stats["num_atoms_exact_zero"]),
        int(stats["num_alive"]), float(stats["rel_err"]), int(stats["num_components"]),
        stats.get("scale_mass")))
    log("atom_tags=%s" % (stats.get("atom_tags"),))
    layer = catcher.field
    m = int(layer.num_packets)
    w = layer.weights[:m]
    k = layer.kappa_axis
    log("layer num_packets=%d weights.shape=%s |W|sum=%.6f kappa.shape=%s kappa.min=%.4f "
        "kappa.max=%.4f frac(kappa>0)=%.4f frac(clamp>0)=%.4f" % (
            m, tuple(layer.weights.shape), float(w.abs().sum()), tuple(k.shape),
            float(k.min()), float(k.max()), float((k > 0).to(torch.float64).mean()),
            float((k.clamp(min=0.0) > 0).to(torch.float64).mean())))
    # 尺度归属：每颗原子的 kappa 非零轴落在哪个尺度区
    by_scale = {}
    nz = (k.clamp(min=0.0) > 0.0).to(torch.float64)
    per_atom = (w.abs() * nz).sum(dim=1)
    for i, tag in enumerate(catcher.atom_scale_label):
        by_scale[tag] = by_scale.get(tag, 0.0) + float(per_atom[i])
    log("per_tag_locked_mass=%s" % (dict(sorted(by_scale.items())),))
    for i in range(min(4, m)):
        hot = torch.nonzero(nz[i] > 0).reshape(-1).tolist()
        scales = sorted({s for a in hot for s, (lo, hi) in SCALE_RANGES.items() if lo <= a < hi})
        log("  atom[%d] tag=%s |W|sum=%.4f nonzero_kappa_axes=%d scales=%s" % (
            i, catcher.atom_scale_label[i] if i < len(catcher.atom_scale_label) else "?",
            float(w[i].abs().sum()), len(hot), scales))
    # style_signature 是否退化
    sigs = [codec.style_signature_of(t, dim=32) for (t, _a) in test[:5]]
    base = sigs[0]
    log("style_signature: sums=%s" % ([round(float(s.sum()), 3) for s in sigs],))
    log("style_signature pairwise max|diff| vs[0]: %s" % (
        [round(float((s - base).abs().max()), 4) for s in sigs[1:]],))
    inv = GravitationalKeyInverter(style_codec=codec, entity_dim=32, bus_dim=16,
                                  style_dim=32, device="cpu")
    inv.fit({a: [t for (t, aa) in train if aa == a] for a in sorted({a for (_t, a) in train})})
    obs = [inv.observe(t) for (t, _a) in test[:5]]
    log("observe: sums=%s" % ([round(float(o.sum()), 3) for o in obs],))
    log("observe pairwise max|diff| vs[0]: %s" % (
        [round(float((o - obs[0]).abs().max()), 4) for o in obs[1:]],))
    for a in inv.authors:
        st = inv.style_targets[a]
        log("  style_target[%s] sum=%.3f support_axes=%d" % (
            a, float(st.sum()), int((st != 0).sum())))
    log("lambda_law=%.4f" % KAPPA_LAW)


def main():
    train = kg_train()
    log("num_train_facts=%d  TEXT_DIM=%d" % (len(train), TEXT_DIM))
    h1_l1_sweep(train)
    h2_text_layer()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("written", OUT)


if __name__ == "__main__":
    main()
