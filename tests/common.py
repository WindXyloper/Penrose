#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2 六阶段验证公共辅助（tests/common.py）
=================================================
设备选择 / 任务规格 / 样本构造 / 环面扰动 / 报告根目录。

本模块只做无副作用的纯辅助，绝不注入任何合成状态或伪造指标：
所有阶段模块直接 `from tests.common import ...` 复用，保证同一份口径。
"""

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

REPORT_ROOT = os.path.join("workspace", "experiment_log")


def _device(override: Optional[str] = None) -> torch.device:
    """`auto`（默认）沿用远端 A100 的 CUDA；显式 `cpu` 用于本地安全冒烟。"""
    if override is not None and override != "auto":
        dev = torch.device(str(override))
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable on this host.")
        return dev
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _task_specs() -> List[Dict[str, object]]:
    xor2 = [[a, b, a ^ b] for a in (0, 1) for b in (0, 1)]
    asym = [[0, 1, 0], [1, 0, 1]]
    parity3 = [[a, b, c, (a + b + c) % 2] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    position3 = [[a, b, c, b] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    return [
        {"name": "xor2", "rows": xor2},
        {"name": "asym_gate_01_to_0_10_to_1", "rows": asym},
        {"name": "parity3", "rows": parity3},
        {"name": "position_gate_3", "rows": position3},
    ]


def _to_samples(rows: Sequence[Sequence[int]]) -> List[Dict[str, object]]:
    return [
        {"inputs": [int(x) for x in row[:-1]], "output": int(row[-1])} for row in rows
    ]


def _perturb(
    base: torch.Tensor,
    num_dims: int,
    span: int,
    gen: torch.Generator,
    dim_pool: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """在环面上对 `base` 随机选 `num_dims` 个维度各加 [-span, span] 整数扰动（真环绕回卷）。"""
    count = int(base.shape[0])
    pool = (
        torch.arange(int(base.shape[1]), device=base.device)
        if dim_pool is None
        else dim_pool.to(base.device)
    )
    picks = torch.randint(0, int(pool.numel()), (count, num_dims), generator=gen).to(base.device)
    dims = pool[picks]
    noise = torch.randint(
        -span, span + 1, (count, num_dims), generator=gen, dtype=torch.int32
    ).to(base.device)
    full = torch.zeros_like(base, dtype=torch.int32)
    for row in range(count):
        full[row, dims[row]] = noise[row]
    return torus_add(base, full.to(torch.int8))
