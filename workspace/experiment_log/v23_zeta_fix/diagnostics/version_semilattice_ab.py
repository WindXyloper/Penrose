#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""版本半格 A/B：`(stage1_ridge, refit_ridge)` 四臂 → 反序挂载是否逐 bit 相等（零编译）。"""
import json
import os
import sys

sys.path.insert(0, r"F:\Penrose")

from penrose_v2.v23_corpus_ops import RealCorpusManifoldEngine  # noqa: E402

DATA = os.path.join(r"F:\Penrose", "workspace", "datasets", "gap6_real_json")
rows = [json.loads(l) for l in open(os.path.join(DATA, "gap6_kg_real.jsonl"), encoding="utf-8")
        if l.strip()]
train = [(r["subject"], r["relation"], r["object"]) for r in rows if r.get("split") == "train"]
dom_of = {}
for r in rows:
    if r.get("split") == "train":
        dom_of[(r["subject"], r["relation"], r["object"])] = r.get("domain", "?")

eng = RealCorpusManifoldEngine(dim=256, intrinsic_dim=208, device="cpu", dense_cutoff=1024)
facts = eng.canonicalize_facts(train)
coords = eng.initial_coords(facts)
counts = {}
for (_s, _r, _o) in train:
    d = dom_of[(_s, _r, _o)]
    counts[d] = counts.get(d, 0) + 1
doms = sorted(counts, key=lambda d: (counts[d], d))
print("domain_counts", counts)
facts_dom = [(s, r, o, dom_of[(s, r, o)]) for (s, r, o) in train]
arms = [(1e-5, 0.0)]
for pair in (doms[:2], doms[-2:]):
    for (r1, rr) in arms:
        out = eng.version_semilattice_audit(
            facts_dom, coords, pair, self_contained=True,
            refit_ridge=rr, stage1_ridge=r1,
        )
        print(f"pair={pair} stage1={r1:g} refit={rr:g} "
              f"untouched={out['untouched_component_max_abs_diff']:.3e} "
              f"rollback={out['unmount_rollback_max_abs_diff']:.3e} "
              f"reverse={out['reverse_order_max_abs_diff']:.3e} "
              f"comps={out['num_components_after_first_mount']}/"
              f"{out['num_components_after_second_mount']} "
              f"wall={out['wall_seconds']:.1f}s", flush=True)
