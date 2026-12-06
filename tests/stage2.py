#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Penrose v2.2 Stage 2 —— 环面旋转位平面索引大规模压测（真邻居召回率 / 读页上界）。"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from penrose_v2 import (
    BusState,
    ManifoldLayer,
    PinSpec,
    PenroseV2Machine,
    PinTable,
    StdioBus,
    TorusBitPlaneIndex,
    clamp_v_int8,
    elastic_insert_and_relax,
    field_relative_error,
    make_hadamard_basis,
    make_hadamard_pulses,
    merge_average,
    merge_direct_sum,
    merge_schur_modulated,
    torus_add,
    torus_diff,
    torus_l2_sq,
    unlearn_by_inverse,
)

from penrose_v2.affine_semilattice import (
    canonicalize_constraint,
    forest_affine_intersect,
    intersect_affine_constraints,
)
from penrose_v2.bitplane_forest import BitPlaneLeaf, ResidualBitPlaneForest, mask_keep_bits
from penrose_v2.wavepacket_mpu import (
    DiffusionWavepacketTrainer,
    TorusWavepacketLayer,
    packet_key,
    canonicalize_unique_samples,
    incremental_update,
    merge_wavepacket_layers,
    unlearn_wavepacket_samples,
)
from penrose_v2.concept_growth import (
    build_byte_transition_graph,
    iterative_soft_bisimulation,
    synthesize_intrinsic_coordinates,
    zero_collision_audit,
)
from tests.common import _perturb

def _exp_2(device: torch.device) -> Dict[str, object]:
    """
    环面旋转位平面索引压测：真值 = 被扰动源坐标是否仍出现在**候选块**中（索引绝不剪枝真邻居）。

    三组分布递进加压：
      * `iid_uniform_sparse_noise`：全维均匀随机，仅 8 维 ±1 小扰动（历史友好分布，作基线）；
      * `iid_uniform_dense_noise`：全维均匀随机，**全部维度** ±8 扰动（真实半径内邻居查询）；
      * `clustered_lowdim_manifold`：微专家集中落在 16 维子流形上、其余维锁死，扰动仅发生在
        该 16 维（模拟真实轨迹流形的低维聚集 + 高维均匀锁死）。
    每例另附 `multi_view_margin1`（同层双向探测）作为 100% 召回所需读页上界，量化召回/IO 权衡。
    """
    report: Dict[str, object] = {"cases": []}
    query_count = 32

    def run_case(
        name: str,
        u: torch.Tensor,
        queries: torch.Tensor,
        source: torch.Tensor,
        radius: float,
        noise_dims: int,
        noise_span: int,
    ) -> None:
        dist = torch.sqrt(torus_l2_sq(torus_diff(queries, u[source])))
        case: Dict[str, object] = {
            "name": name,
            "dim": int(u.shape[1]),
            "experts": int(u.shape[0]),
            "queries": int(queries.shape[0]),
            "radius": float(radius),
            "noise_dims": int(noise_dims),
            "noise_span": int(noise_span),
            "max_query_to_source_distance": float(dist.max().item()),
            "source_within_radius_rate": float(
                (dist <= radius).to(torch.float32).mean().item()
            ),
            "variants": {},
        }
        for label, margin, views in (
            ("single_view_margin0", 0, (0,)),
            ("multi_view_margin0", 0, (0, 64, 128)),
            ("multi_view_margin1", 1, (0, 64, 128)),
        ):
            index = TorusBitPlaneIndex(
                bucket_size=256, shifts=views, device=str(device)
            ).build(u)
            started = time.time()
            hits = 0
            blocks: List[float] = []
            candidates: List[float] = []
            for row in range(int(queries.shape[0])):
                blocks_list, stats = index.query_candidates(
                    queries[row], probe_bits_margin=margin
                )
                target = int(source[row].item())
                found = any(bool((block == target).any()) for block in blocks_list)
                hits += 1 if found else 0
                blocks.append(stats["leaf_blocks_read"])
                candidates.append(stats["candidate_count"])
            elapsed = time.time() - started
            avg_cand = sum(candidates) / max(len(candidates), 1)
            case["variants"][label] = {
                "views": [int(v) for v in views],
                "probe_bits_margin": int(margin),
                "recall": hits / max(int(queries.shape[0]), 1),
                "avg_leaf_blocks_read": sum(blocks) / max(len(blocks), 1),
                "avg_candidates": avg_cand,
                "candidate_filter_ratio": 1.0 - avg_cand / float(u.shape[0]),
                "max_leaf_size": int(index.max_leaf_size),
                "leaf_size_invariant_ok": bool(index.max_leaf_size <= index.bucket_size),
                "query_ms": round(1000.0 * elapsed / max(int(queries.shape[0]), 1), 3),
            }
        report["cases"].append(case)

    gen = torch.Generator().manual_seed(11)
    for name, count, dim, noise_dims, noise_span in (
        ("iid_uniform_sparse_noise", 100_000, 256, 8, 1),
        ("iid_uniform_dense_noise", 100_000, 256, 256, 8),
    ):
        u = (
            torch.randint(-128, 128, (count, dim), generator=gen, dtype=torch.int32)
            .to(torch.int8)
            .to(device)
        )
        source = torch.randperm(count, generator=gen)[:query_count].to(device)
        queries = _perturb(u[source].clone(), noise_dims, noise_span, gen)
        run_case(
            name,
            u,
            queries,
            source,
            float(noise_span) * float(noise_dims) ** 0.5,
            noise_dims,
            noise_span,
        )

    count, dim, sub_dim, noise_span = 100_000, 256, 16, 8
    active = torch.arange(sub_dim, dtype=torch.int64, device=device)
    u = torch.zeros((count, dim), dtype=torch.int8, device=device)
    u[:, active] = (
        torch.randint(-128, 128, (count, sub_dim), generator=gen, dtype=torch.int32)
        .to(torch.int8)
        .to(device)
    )
    source = torch.randperm(count, generator=gen)[:query_count].to(device)
    queries = _perturb(u[source].clone(), sub_dim, noise_span, gen, dim_pool=active)
    run_case(
        "clustered_lowdim_manifold",
        u,
        queries,
        source,
        float(noise_span) * float(sub_dim) ** 0.5,
        sub_dim,
        noise_span,
    )
    return report
