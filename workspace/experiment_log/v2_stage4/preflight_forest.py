#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2.1 支柱 3 本地 CPU 冒烟（Exp A1 同构几何，仅验算数学是否成立）。"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from penrose_v2.bitplane_forest import ResidualBitPlaneForest  # noqa: E402

DIM = 64
LEVEL_VALUE = {0: -48, 1: -16, 2: 16, 3: 48}


def _factor_table(gen: torch.Generator, levels: int) -> torch.Tensor:
    return (
        torch.randint(-40, 41, (levels, DIM), generator=gen, dtype=torch.int32).to(torch.float32)
    )


def main() -> int:
    gen = torch.Generator().manual_seed(7)
    tabs = [_factor_table(gen, 4) for _ in range(4)]
    combos = [(a, b, c, d) for a in range(4) for b in range(4) for c in range(4) for d in range(4)]
    real_dims = (0, 1, 2, 3, 4, 5)

    def to_state(combo):
        a, b, c, d = combo
        u = torch.randint(-30, 31, (DIM,), generator=gen, dtype=torch.int32).to(torch.int8)
        u[0] = LEVEL_VALUE[a]
        u[1] = LEVEL_VALUE[b]
        u[2] = -32 if (c & 1) else 32
        u[3] = -32 if (c >> 1) else 32
        u[4] = -32 if (d & 1) else 32
        u[5] = -32 if (d >> 1) else 32
        y = tabs[0][a] + tabs[1][b] + tabs[2][c] + tabs[3][d]
        return u, y

    rows = [to_state(c) for c in combos]
    u_all = torch.stack([r[0] for r in rows], dim=0)
    y_all = torch.stack([r[1] for r in rows], dim=0)
    perm = torch.randperm(len(combos), generator=gen)
    n_train = int(0.4 * len(combos))
    tr, te = perm[:n_train], perm[n_train:]

    started = time.time()
    forest = ResidualBitPlaneForest(DIM)
    audit = forest.fit_residual(
        u_all[tr], y_all[tr], tol=1e-2, max_rounds=24, max_tree_depth=4, min_gain_ratio=0.05
    )
    pred, hit = forest.forward(u_all[te], quantize_v=False)
    err = y_all[te] - pred
    rel = float(err.norm().item() / max(float(y_all[te].norm().item()), 1e-9))
    split_dims = sorted({d for dims in audit["tree_split_dims"] for d in dims})
    out = {
        "num_trees": audit["num_trees"],
        "rounds": audit["rounds"],
        "stop_reason": audit["stop_reason"],
        "tree_depths": audit["tree_depths"],
        "tree_split_dims": audit["tree_split_dims"],
        "train_rel_error": audit["relative_error"],
        "heldout_rel_error": rel,
        "heldout_max_abs": float(err.abs().max().item()),
        "hit_rate": float(hit.to(torch.float32).mean().item()),
        "split_dims_subset_of_real": bool(set(split_dims).issubset(set(real_dims))),
        "split_dims": split_dims,
        "actions": audit["actions"],
        "wall_seconds": round(time.time() - started, 3),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if rel < 0.05 and out["split_dims_subset_of_real"] else 1


if __name__ == "__main__":
    sys.exit(main())
