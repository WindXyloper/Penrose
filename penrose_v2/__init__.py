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
from .concept_growth import (
    build_byte_transition_graph,
    canonical_dual_axis_hash,
    extract_mdl_concept_cliques,
    iterative_soft_bisimulation,
    synthesize_intrinsic_coordinates,
    zero_collision_audit,
)
from .bitplane_forest import (
    BitPlaneLeaf,
    BitPlaneTree,
    ResidualBitPlaneForest,
    leaf_relative_linf_weights,
    mask_keep_bits,
    mask_low_bits,
    view_shift,
)
from .affine_semilattice import (
    AffineLeafConstraint,
    canonicalize_constraint,
    forest_affine_intersect,
    hierarchical_forest_solve,
    intersect_affine_constraints,
)
from .wavepacket_mpu import (
    DiffusionWavepacketTrainer,
    TorusWavepacketLayer,
    canonicalize_unique_samples,
    incremental_update,
    merge_wavepacket_layers,
    unlearn_wavepacket_samples,
)

__version__ = "2.2.0"

__all__ = [
    "__version__",
    # 支柱 1：无状态环面代数
    "torus_diff",
    "torus_add",
    "clamp_v_int8",
    "torus_l2_sq",
    "isotropic_kernel_weights",
    "make_hadamard_pulses",
    "make_hadamard_basis",
    "split_orthogonal_basis",
    "pairwise_torus_distances",
    # 支柱 2：微专家流形存储 / 纯线性 MPU 运行时 / 统一闭环引擎
    "PinSpec",
    "ManifoldLayer",
    "TorusBitPlaneIndex",
    "BusState",
    "StdioBus",
    "PinTable",
    "mpu_step_vector",
    "PenroseV2Machine",
    # 多端合并与可逆抹除 / 冷启动弹性训练
    "merge_direct_sum",
    "merge_average",
    "merge_schur_modulated",
    "unlearn_by_inverse",
    "field_relative_error",
    "detect_branch_conflict",
    "solve_local_field_ridge",
    "elastic_insert_and_relax",
    "evaluate",
    # 概念生长（零样本坐标涌现）
    "build_byte_transition_graph",
    "iterative_soft_bisimulation",
    "extract_mdl_concept_cliques",
    "canonical_dual_axis_hash",
    "synthesize_intrinsic_coordinates",
    "zero_collision_audit",
    # 支柱 3：残差自生长位平面森林
    "BitPlaneLeaf",
    "BitPlaneTree",
    "ResidualBitPlaneForest",
    "leaf_relative_linf_weights",
    "mask_low_bits",
    "mask_keep_bits",
    "view_shift",
    # 支柱 4：局部仿射子空间求交并半格
    "AffineLeafConstraint",
    "canonicalize_constraint",
    "intersect_affine_constraints",
    "forest_affine_intersect",
    "hierarchical_forest_solve",
    # 支柱 5：环面相干波包（波粒二象统一基元）
    "TorusWavepacketLayer",
    "DiffusionWavepacketTrainer",
    "canonicalize_unique_samples",
    "merge_wavepacket_layers",
    "incremental_update",
    "unlearn_wavepacket_samples",
]
