#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""定位 `PLAIN` 真空率 = 0.0 的元凶：在 PLAIN 的 `z + q_format` 上**逐原子**算包络。

只用真实语料与真实候选池几何（零改结果、零随机）：
1. 复刻 `run_g6_4` 的 format 训练集（60 篇训练文本 × 3 种外壳）；
2. `_build_candidate_pool(scales=("macro",), shell_only=True, query_pulse=bus_pulse("format"))`
   拿到**真实的格式波包**（centers/kappas/tag）；
3. 对测试集的 PLAIN 文本算 `u = z + q_format`，逐原子算
   `q = Σ_d κ_d·sin²(π·Δ_d/256)`、`env = max(0, e^{-q} − 0.05)`；
4. 打印 env>0 的原子（tag / q / env / 逐轴 Δ / 该轴对应的 `shell:*` 特征名）。
"""
import json
import math
import os
import sys

sys.path.insert(0, r"F:\Penrose")
import torch  # noqa: E402

from penrose_v2.torus_math import torus_add  # noqa: E402
from penrose_v2.v23_corpus_ops import (  # noqa: E402
    SCALE_RANGES,
    MultiScaleFeatureCatcher,
    OpenUTF8MultiScaleCodec,
)
from probe_v23_zeta import SHELL_FORMATS, make_variants  # noqa: E402

ETA = 0.05
LN_INV_ETA = math.log(1.0 / ETA)
_AUTH = os.path.join(r"F:\Penrose", "workspace", "datasets", "gap6_real_json",
                     "gap6_authors_real.jsonl")
_rows = [json.loads(l) for l in open(_AUTH, encoding="utf-8") if l.strip()]


def _docs(split: str):
    return [(str(r["text"]), str(r["author"])) for r in _rows
            if str(r.get("split")) == split and str(r.get("kind")) == "genuine"]


train = _docs("train")
test = _docs("test")
labels = sorted({a for (_t, a) in train})
codec = OpenUTF8MultiScaleCodec(device="cpu")
catcher = MultiScaleFeatureCatcher(codec=codec, device="cpu")

fmt_train = []
for i, (text, gold) in enumerate(train[:60]):
    fake = labels[(labels.index(gold) + 1) % len(labels)]
    variants = make_variants(text, fake, i)
    for name in SHELL_FORMATS:
        fmt_train.append((variants[name], name))

f_texts = [r for (r, _f) in fmt_train]
f_labels = [f for (_r, f) in fmt_train]
fmt_pulse = codec.bus_pulse("format").to(torch.int32)
specs = catcher._build_candidate_pool(
    f_texts, f_labels, scales=("macro",), min_docs=2,
    query_pulse=fmt_pulse, shell_only=True,
)
print(f"format_atoms={len(specs)}")
print("tags:", sorted({str(s['tag']) for s in specs}))

# 轴 → shell 特征名（真实出现过的）
lo, hi = SCALE_RANGES["macro"]
axis_name = {}
for text in f_texts:
    for feat in codec.extract_multiscale_features(text)["macro"]:
        if feat.startswith("shell:"):
            axis_name[int(codec.axis_of(f"macro::{feat}", lo, hi))] = feat

plain_texts = [str(t) for (t, _a) in test]
z = codec.encode_multiscale_batch(plain_texts, dtype=torch.float64)
u_all = torus_add(z.to(torch.int8), fmt_pulse)

MOD = 256.0
firing = {}
for row in range(u_all.shape[0]):
    u = u_all[row]
    for k, spec in enumerate(specs):
        q = 0.0
        per_axis = []
        for axis, center in spec["centers"].items():
            kappa = float(spec["kappas"][axis])
            delta = float(u[int(axis)].item()) - float(center)
            delta = (delta + 128.0) % MOD - 128.0
            contrib = kappa * math.sin(math.pi * delta / MOD) ** 2
            q += contrib
            per_axis.append((int(axis), float(delta), float(contrib), kappa))
        env = max(0.0, math.exp(-q) - ETA)
        if env > 0.0:
            key = (k, str(spec["tag"]))
            rec = firing.setdefault(key, {"count": 0, "q": q, "env": env, "axes": per_axis})
            rec["count"] += 1
            rec["q"] = min(rec["q"], q)
            rec["env"] = max(rec["env"], env)

print(f"plain_docs={len(plain_texts)} firing_atoms={len(firing)}")
for (k, tag), rec in sorted(firing.items(), key=lambda kv: -kv[1]["count"])[:6]:
    print(f"\n[atom {k}] tag={tag} fired_on={rec['count']}/{len(plain_texts)} "
          f"min_q={rec['q']:.4f} (需 > ln(1/η)={LN_INV_ETA:.4f} 才真空) env_max={rec['env']:.4f}")
    for (axis, delta, contrib, kappa) in sorted(rec["axes"], key=lambda x: -x[2])[:6]:
        print(f"    axis={axis:4d} Δ={delta:+7.1f} κ={kappa:.1f} contrib={contrib:6.3f} "
              f"feat={axis_name.get(axis, '<non-shell>')}")

# 交叉验证：PLAIN 文本里 ASCII 字符的分布（解释为何会命中 shell 轴）
ascii_docs = sum(1 for t in plain_texts if any(ord(c) < 128 and c.isalnum() for c in t))
print(f"\nplain_docs_with_ascii_alnum={ascii_docs}/{len(plain_texts)}")
print("sample_plain_prefix:", plain_texts[0][:60].replace("\n", " "))
