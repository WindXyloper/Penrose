#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zeta-fix 冒烟：只验证 Z-1（查询总线正交）与 Z-2（非饱和 / SimHash 签名），不碰真实语料。"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, r"F:\Penrose")

from penrose_v2.v23_corpus_ops import (  # noqa: E402
    GravitationalKeyInverter,
    MultiScaleFeatureCatcher,
    OpenUTF8MultiScaleCodec,
    SCALE_RANGES,
    TEXT_DIM,
)

TEXTS_A = [
    "我从来是不惮于前驱的，然而这寂静却教人有些发慌；他说，“你来了”，我便答应了。",
    "其实地上本没有路，走的人多了，也便成了路；我沉默着，看着远处的灯火，慢慢地走回去。",
    "这屋外的两株枣树，一株是枣树，还有一株也是枣树；夜很静，我于是想起那些旧事来。",
]
TEXTS_B = [
    "我轻轻地推开门，月光便泻进来；那一片白，像水似的，流过桌面，流过我的衣袖。",
    "燕子去了，有再来的时候；杨柳枯了，有再青的时候；桃花谢了，有再开的时候。",
    "但是，聪明的，你告诉我，我们的日子为什么一去不复返呢？——是有人偷了他们罢。",
]
TEXTS_C = [
    "他坐在炭火旁边，慢慢地喝着酒；窗外的风一直吹，吹得纸窗隐隐作响，他却像没有听见。",
    "从前的事，说不上好也说不上坏；只说那一年春天，他在江边站了很久，直到天色发白。",
    "街上的灯一盏一盏灭了；他于是起身，付了钱，走进那无边的黑里，脚步很轻。",
]


def main() -> int:
    codec = OpenUTF8MultiScaleCodec(device="cpu")
    print("TEXT_DIM", TEXT_DIM, "SCALE_RANGES", SCALE_RANGES)
    for name, texts in (("A", TEXTS_A), ("B", TEXTS_B), ("C", TEXTS_C)):
        act = codec.active_axes(texts[0])
        dims = {k: (len(v), v[-1] if v else -1) for k, v in act.items()}
        occ = {k: round(len(v) / float(SCALE_RANGES[k][1] - SCALE_RANGES[k][0]), 4)
               for k, v in act.items()}
        print(f"[codec] {name}: counts={ {k: v[0] for k, v in dims.items()} } occupancy={occ}")

    docs = [(t, "A") for t in TEXTS_A] + [(t, "B") for t in TEXTS_B] + [(t, "C") for t in TEXTS_C]
    catcher = MultiScaleFeatureCatcher(codec=codec, device="cpu")
    stats = catcher.fit(docs)
    orth = dict(stats.get("bus_orthogonality") or {})
    print("[catcher] atoms", stats.get("num_atoms"), "alive", stats.get("num_alive"),
          "rel_err", round(float(stats.get("rel_err", 0.0)), 6),
          "tags", list(dict(stats.get("atom_tags") or {}).items())[:6])
    print("[catcher] bus_orthogonality", orth)
    pred = catcher.predict(TEXTS_A + TEXTS_B + TEXTS_C, ["A", "B", "C"])
    gold = ["A"] * 3 + ["B"] * 3 + ["C"] * 3
    hit = sum(1 for p, g in zip(pred["decoded"], gold) if p == g)
    print("[catcher] self-attribution", f"{hit}/9", "atlas_diff", pred["max_abs_diff"])

    inverter = GravitationalKeyInverter(style_codec=codec, device="cpu")
    inv = inverter.fit({"A": TEXTS_A, "B": TEXTS_B, "C": TEXTS_C})
    sig = dict(inv.get("signature_diagnostics") or {})
    print("[gki] rel_err", round(float(inv.get("rel_err", 0.0)), 6),
          "collapse_free", sig.get("collapse_free"), "pairs", sig.get("pairs"))
    margins = inverter.observation_margins(TEXTS_A + TEXTS_B + TEXTS_C, gold)
    print("[gki] margins", {k: v for (k, v) in margins.items() if k != "samples"})
    decoded = [inverter.invert(inverter.observe(t))["decoded"] for t in TEXTS_A + TEXTS_B + TEXTS_C]
    print("[gki] inversion", decoded, "hit", sum(1 for d, g in zip(decoded, gold) if d == g), "/9")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
