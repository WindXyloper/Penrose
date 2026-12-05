#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 —— 独立时钟流形语言模型（alpha 骨架）
=================================================
六个模块的分层：无状态环面代数 -> 微专家流形存储 -> 纯线性 MPU 运行时 ->
多端合并闭式解 -> 冷启动弹性训练器。
"""

from .torus_math import (
    clamp_v_int8,
    isotropic_kernel_weights,
    make_hadamard_basis,
    make_hadamard_pulses,
    pairwise_torus_distances,
    split_orthogonal_basis,
    torus_add,
    torus_diff,
    torus_l2_sq,
)
from .manifold_store import ManifoldLayer, PinSpec, TorusBitPlaneIndex
from .mpu_engine import BusState, PenroseV2Machine, PinTable, StdioBus, mpu_step_vector
from .manifold_merge import (
    field_relative_error,
    merge_average,
    merge_direct_sum,
    merge_schur_modulated,
    unlearn_by_inverse,
)
from .elastic_trainer import (
    detect_branch_conflict,
    elastic_insert_and_relax,
    evaluate,
    solve_local_field_ridge,
)

__version__ = "2.2.0"

__all__ = [
    "__version__",
    "torus_diff",
    "torus_add",
    "clamp_v_int8",
    "torus_l2_sq",
    "isotropic_kernel_weights",
    "make_hadamard_pulses",
    "make_hadamard_basis",
    "split_orthogonal_basis",
    "pairwise_torus_distances",
    "PinSpec",
    "ManifoldLayer",
    "TorusBitPlaneIndex",
    "BusState",
    "StdioBus",
    "PinTable",
    "mpu_step_vector",
    "PenroseV2Machine",
    "merge_direct_sum",
    "merge_average",
    "merge_schur_modulated",
    "unlearn_by_inverse",
    "field_relative_error",
    "detect_branch_conflict",
    "solve_local_field_ridge",
    "elastic_insert_and_relax",
    "evaluate",
]
