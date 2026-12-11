#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KG 池结构体检（只用本地缓存，零联网）：度分布 / 不同过滤下的可用规模。"""
import sys

sys.path.insert(0, r"F:\Penrose")

import fetch_gap6_corpora as F  # noqa: E402

trex, _ = F.fetch_lama_trex(max_relations=12, max_per_relation=110)
cn, _ = F.fetch_lama_conceptnet(max_relations=8, max_per_relation=100)
wd, _ = F.fetch_wikidata_zh()
pool = F._clean_pool(list(trex) + list(cn) + list(wd), 30)
deg = F._relation_degree(pool)
ents = len(deg)
print("facts_raw", len(trex) + len(cn) + len(wd), "pool", len(pool), "entities", ents)
for k in (1, 2, 3, 4):
    n_e = sum(1 for d in deg.values() if d >= k)
    n_f = sum(1 for rec in pool if deg[str(rec["subject"])] >= k)
    print(f"deg>={k}: entities={n_e} facts={n_f}")
rels = sorted({str(r["relation"]) for r in pool})
print("relations", len(rels))
