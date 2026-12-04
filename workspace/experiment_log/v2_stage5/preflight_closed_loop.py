#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 5 结构级冒烟：只校验任务定义/闭环仿真器/合成场形状（不训练、不出实验结论）。"""
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import test_remote as tr  # noqa: E402

u = torch.randint(-120, 121, (16, 64), dtype=torch.int32).to(torch.int8)
field = tr._v22_spec_field(u)
print("spec_field_shapes", {k: tuple(v.shape) for k, v in field.items()})
print("spec_field_finite", all(bool(torch.isfinite(v).all()) for v in field.values()))

up, vp = tr._v22_sequence_pairs(tr.V22_HELDOUT_SEQUENCES, dim=16)
print("pairs_shape", tuple(up.shape), tuple(vp.shape), "max_abs_v", float(vp.abs().max()))

table = {}
for seq in [(m, a, b) for m in (0, 1) for a in (2, 3, 4, 5) for b in (2, 3, 4, 5)]:
    uu, vv = tr._v22_sequence_pairs([seq], dim=16)
    for i in range(int(uu.shape[0])):
        table[uu[i].numpy().tobytes()] = vv[i]


def oracle_step(h):
    key = h.to(torch.int8).numpy().tobytes()
    if key in table:
        return table[key]
    return torch.zeros(16, dtype=torch.float64)


seqs = list(tr.V22_HELDOUT_SEQUENCES)
results = [tr._v22_closed_loop(oracle_step, s, dim=16) for s in seqs]
print("oracle_emitted", [r["emitted"] for r in results])
print("expected", [tr._v22_task_label(*s) for s in seqs])
print("oracle_stall_drift", [r["max_stall_drift"] for r in results])
print("oracle_final_h_nonzero", [any(r["final_h"]) for r in results])
print("torus_l2_self_zero", float(tr._v22_torus_l2(up[:4], up[:4]).diagonal().max()))
