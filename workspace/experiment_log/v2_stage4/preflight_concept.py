#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2.1 支柱 1+2 本地 CPU 冒烟：原始字节流 → 软双模拟 → MDL 团块 → 原生概念轴坐标。"""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from penrose_v2.concept_growth import (  # noqa: E402
    build_byte_transition_graph,
    iterative_soft_bisimulation,
    synthesize_intrinsic_coordinates,
    zero_collision_audit,
)
from penrose_v2.torus_math import make_hadamard_pulses  # noqa: E402

CORPUS = [
    b"cat can call.",
    b"cat has fur.",
    b"cat eats fish.",
    b"dog can call.",
    b"dog has fur.",
    b"dog eats bone.",
    b"bat has fur.",
    b"bat can fly.",
    b"bird can fly.",
    b"bird lays eggs.",
    b"weather is good.",
    b"weather is cold.",
]


def main() -> int:
    dim = 64
    graph = build_byte_transition_graph(CORPUS)
    soft = iterative_soft_bisimulation(graph, num_rounds=2, horizon=2)
    synth = synthesize_intrinsic_coordinates(
        soft["relation"], dim, sem_amp=48, diff_step=4, feature_spans=soft["feature_spans"]
    )
    coords = synth["coords"]
    index = synth["state_index"]

    def row(name: str):
        return coords[index[name]]

    def diff_keys(a: str, b: str):
        delta = (row(a).to(torch.int16) - row(b).to(torch.int16)).abs()
        return {int(d): int(delta[d]) for d in torch.nonzero(delta).reshape(-1).tolist()}

    shared_mammal = [
        c for c in synth["accepted_cliques"] if "cat " in c["extent"] and "dog " in c["extent"]
    ]
    fly_cliques = [c for c in synth["accepted_cliques"] if "bat " in c["extent"] and "bird " in c["extent"]]
    ambiguous_states = [a["state"] for a in graph["ambiguous_prefixes"]]

    pulses = make_hadamard_pulses(16, dim, amplitude=64)
    audit = zero_collision_audit(coords, pulses)

    out = {
        "num_prefixes": graph["num_prefixes"],
        "num_classes": graph["num_classes"],
        "num_states": len(soft["states"]),
        "num_features": len(soft["features"]),
        "num_cliques": len(synth["cliques"]),
        "num_accepted_cliques": len(synth["accepted_cliques"]),
        "top_cliques": [
            {
                "support": c["support_size"],
                "span": c["span_total"],
                "gain_bytes": c["gain_bytes"],
                "gain_edges": c["gain_edges"],
                "extent": c["extent"][:6],
                "intent": c["intent"][:4],
            }
            for c in synth["cliques"][:8]
        ],
        "mammal_clique_count": len(shared_mammal),
        "fly_clique_count": len(fly_cliques),
        "cat_vs_dog_diff_dims": diff_keys("cat ", "dog "),
        "cat_vs_bat_diff_dims": diff_keys("cat ", "bat "),
        "bat_vs_bird_shared": diff_keys("bat ", "bird "),
        "max_l0_sparsity": synth["max_l0_sparsity"],
        "l0_bound": synth["l0_bound"],
        "sparsity_ok": synth["sparsity_ok"],
        "zero_collision_audit": audit,
        "weather_ambiguous": "weather is " in ambiguous_states,
        "ambiguous_count": len(ambiguous_states),
        "attractor_weather": graph["canonical_attractor"].get("weather is "),
        "rounds": soft["rounds"],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    ok = (
        len(shared_mammal) >= 1
        and len(fly_cliques) >= 1
        and out["weather_ambiguous"]
        and synth["sparsity_ok"]
        and audit["zero_collision"]
        and max(out["cat_vs_dog_diff_dims"].values() or [0]) <= 8
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
