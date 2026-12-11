#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""g6_1 残差来源体检：实体坐标 → 唯一 u 行的合并率（零编译、秒级）。"""
import json
import os
import sys

sys.path.insert(0, r"F:\Penrose")

import torch  # noqa: E402

from penrose_v2.torus_math import torus_add  # noqa: E402
from penrose_v2.v23_corpus_ops import RealCorpusManifoldEngine  # noqa: E402

DATA = os.path.join(r"F:\Penrose", "workspace", "datasets", "gap6_real_json")
rows = [json.loads(l) for l in open(os.path.join(DATA, "gap6_kg_real.jsonl"), encoding="utf-8") if l.strip()]
train = [(r["subject"], r["relation"], r["object"]) for r in rows if r.get("split") == "train"]
eng = RealCorpusManifoldEngine(dim=256, intrinsic_dim=208, device="cpu")
facts = eng.canonicalize_facts(train)
coords = eng.initial_coords(facts)
keys = eng.superposed_keys(facts)
print("entities", len(coords), "keys", len(keys))
norms = sorted(float(c.to(torch.float64).norm().item()) for c in coords.values())
print("coord_norm min/median/max", norms[0], norms[len(norms) // 2], norms[-1])
print("num_zero_coords", sum(1 for n in norms if n == 0.0))
uniq_u = set()
uniq_uv = set()
for (e, q) in sorted(keys):
    u = torus_add(coords[e].to(torch.int8), eng.codec.query_pulse_int(q))
    uniq_u.add(tuple(int(x) for x in u.tolist()))
    v = torch.zeros(eng.dim, dtype=torch.float64)
    for y in keys[(e, q)]:
        v = v + eng.codec.answer_vector(q, y)
    uniq_uv.add((tuple(int(x) for x in u.tolist()), tuple(int(x) for x in v.tolist())))
print("distinct u", len(uniq_u), "distinct (u,v)", len(uniq_uv))
# 同一 u 上是否出现不同目标（不可约冲突）
by_u = {}
for (e, q) in sorted(keys):
    u = torus_add(coords[e].to(torch.int8), eng.codec.query_pulse_int(q))
    v = torch.zeros(eng.dim, dtype=torch.float64)
    for y in keys[(e, q)]:
        v = v + eng.codec.answer_vector(q, y)
    by_u.setdefault(tuple(int(x) for x in u.tolist()), set()).add(tuple(int(x) for x in v.tolist()))
conflict = sum(1 for (k, s) in by_u.items() if len(s) > 1)
print("u_rows_with_multiple_targets", conflict, "extra_targets",
      sum(len(s) - 1 for s in by_u.values() if len(s) > 1))
