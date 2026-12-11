#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断：为什么 `unique_keys(1470) > num_constraints(1162)` —— 308 个键的 `u` 撞在一起。

只读真实语料，不改任何结果。输出：
1. 实体坐标 `z(e)` 的去重数量 / 零向量数量；
2. `u = z(e) + q_pulse(r)` 的去重数量与重复组的构成（同关系不同实体？同实体不同关系？）；
3. 每个重复组的 `z(e)` 是否完全相同。
"""
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, r"F:\Penrose")
import torch  # noqa: E402

from penrose_v2.torus_math import torus_add  # noqa: E402
from penrose_v2.v23_corpus_ops import RealCorpusManifoldEngine  # noqa: E402

DATA = os.path.join(r"F:\Penrose", "workspace", "datasets", "gap6_real_json")
rows = [json.loads(l) for l in open(os.path.join(DATA, "gap6_kg_real.jsonl"), encoding="utf-8")
        if l.strip()]
train = [(r["subject"], r["relation"], r["object"]) for r in rows if r.get("split") == "train"]
print(f"train facts={len(train)}")

eng = RealCorpusManifoldEngine(dim=256, intrinsic_dim=208, device="cpu", dense_cutoff=1024)
facts = eng.canonicalize_facts(train)
coords = eng.initial_coords(facts)

zs = {e: coords[e] for e in coords}
z_keys = defaultdict(list)
for (e, z) in zs.items():
    z_keys[tuple(int(x) for x in z.reshape(-1).tolist())].append(e)
zero_z = sum(1 for z in zs.values() if not bool((z != 0).any()))
print(f"entities={len(zs)} distinct_z={len(z_keys)} zero_z={zero_z}")

u_of = {}
for (e, r, _o) in train:
    key = (e, r)
    if key in u_of:
        continue
    u_of[key] = tuple(int(x) for x in torus_add(
        zs[e].to(torch.int8), eng.codec.query_pulse_int(r).to(eng.device)
    ).reshape(-1).tolist())
print(f"unique_keys={len(u_of)} distinct_u={len(set(u_of.values()))}")

groups = defaultdict(list)
for key, u in u_of.items():
    groups[u].append(key)
dups = {u: ks for (u, ks) in groups.items() if len(ks) > 1}
print(f"duplicate_groups={len(dups)} keys_in_dups={sum(len(v) for v in dups.values())}")

same_rel = 0
same_ent = 0
same_z = 0
for u, ks in list(sorted(dups.items(), key=lambda kv: -len(kv[1])))[:8]:
    rels = {r for (_e, r) in ks}
    ents = {e for (e, _r) in ks}
    zsets = {tuple(int(x) for x in zs[e].reshape(-1).tolist()) for e in ents}
    same_rel += int(len(rels) == 1)
    same_ent += int(len(ents) == 1)
    same_z += int(len(zsets) == 1)
    zeros = sum(1 for e in ents if not bool((zs[e] != 0).any()))
    print(f"  group size={len(ks)} ents={len(ents)} rels={len(rels)} distinct_z={len(zsets)} "
          f"zero_z_ents={zeros} sample={sorted(ks)[:3]}")

print(f"[summary] groups_with_single_relation={same_rel} single_entity={same_ent} "
      f"identical_z={same_z}")
rel_hist = Counter(r for ks in dups.values() for (_e, r) in ks)
print("dup_keys_by_relation_top", rel_hist.most_common(8))
