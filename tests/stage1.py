#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Penrose v2.2 Stage 1 —— 数学原理闭环（冷启动弹性插拍 + 多端合并 + 可逆抹除）。"""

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
from tests.common import _task_specs, _to_samples

def _vacuum_probe(machine: PenroseV2Machine, seed: int = 0) -> Optional[List[int]]:
    """随机搜索一个远离所有微专家的真真空坐标（真实搜索，不伪造）。"""
    gen = torch.Generator().manual_seed(seed)
    for _ in range(4096):
        candidate = (
            torch.randint(-128, 128, (machine.dim,), generator=gen, dtype=torch.int32)
            .to(torch.int8)
            .to(machine.device)
        )
        saved = machine.h
        machine.h = candidate
        near = machine.nearest_expert()
        machine.h = saved
        if near is None:
            return candidate.tolist()


def _check_stdio_contracts(
    machine: PenroseV2Machine, sample: Dict[str, object]
) -> Dict[str, object]:
    """StdioBus 契约：WFI 零漂移、TX 满背压不丢字、真空自愈。"""
    machine.reset_hidden()
    machine.bus.reset()
    idle = machine.tick()
    wfi_ok = idle["bus_state"] == BusState.IDLE_WFI.value and idle["h_next"] == idle["h_prev"]

    machine.bus.tx_capacity = 1
    machine.bus.reset()
    machine.reset_hidden()
    machine.bus.push_tx(-1)
    machine.bus.extend_rx([int(x) for x in sample["inputs"]])
    saw_stall = False
    stall_h_held = True
    emitted: List[int] = []
    for _ in range(64):
        info = machine.tick()
        if info["bus_state"] == BusState.STALLED_TX_FULL.value:
            saw_stall = True
            stall_h_held = stall_h_held and info["h_next"] == info["h_prev"]
            machine.bus.drain_tx()
            continue
        if info["emitted"] is not None:
            emitted.append(int(info["emitted"]))
        if info["bus_state"] == BusState.IDLE_WFI.value and not machine.bus.rx_pending:
            break
    backpressure_ok = saw_stall and stall_h_held and emitted == [int(sample["output"])]
    machine.bus.tx_capacity = 64

    vacuum_point = _vacuum_probe(machine)
    vacuum_ok = False
    if vacuum_point is not None:
        machine.reset_hidden()
        machine.bus.reset()
        machine.h = torch.tensor(vacuum_point, dtype=torch.int8, device=machine.device)
        info = machine.tick()
        vacuum_ok = bool(info["vacuum_reset"]) and float(machine.h.abs().sum().item()) == 0.0
    return {
        "idle_wfi_zero_drift": bool(wfi_ok),
        "tx_backpressure_no_loss": bool(backpressure_ok),
        "vacuum_self_heal": bool(vacuum_ok),
        "vacuum_point_found": vacuum_point is not None,
    }


def _exp_1a(device: torch.device) -> Dict[str, object]:
    report: Dict[str, object] = {"tasks": [], "all_pass": True}
    for dim in (16, 32):
        for spec in _task_specs():
            machine = PenroseV2Machine(
                dim=dim, radius=1.0, device=str(device), num_symbols=2
            )
            samples = _to_samples(spec["rows"])
            started = time.time()
            plan = elastic_insert_and_relax(
                machine, samples, ridge_lambda=1e-3, stall_after=[1]
            )
            stdio = _check_stdio_contracts(machine, samples[0])
            task_ok = (
                plan["verdict"]["all_pass"]
                and len(plan["conflicts_before_extrusion"]) > 0
                and len(plan["conflicts_after_extrusion"]) == 0
                and stdio["idle_wfi_zero_drift"]
                and stdio["tx_backpressure_no_loss"]
                and stdio["vacuum_self_heal"]
                and machine.h.dtype == torch.int8
            )
            report["tasks"].append(
                {
                    "task": spec["name"],
                    "dim": dim,
                    "wall_seconds": round(time.time() - started, 3),
                    "radius": plan["radius"],
                    "pulse_amplitude": plan["pulse_amplitude"],
                    "min_separation": plan["min_separation"],
                    "num_experts": plan["num_experts"],
                    "num_ticks": plan["num_ticks"],
                    "conflicts_before_extrusion": len(plan["conflicts_before_extrusion"]),
                    "conflicts_after_extrusion": len(plan["conflicts_after_extrusion"]),
                    "ridge_max_abs_residual": plan["ridge"]["max_abs_residual"],
                    "amplitude_rejects": plan["amplitude_rejects"],
                    "episodes": plan["verdict"]["results"],
                    "stdio": stdio,
                    "pins": plan["pins"],
                    "pass": bool(task_ok),
                }
            )
            report["all_pass"] = report["all_pass"] and bool(task_ok)
    return report


def _make_layer(dim: int, coords: torch.Tensor, vecs: torch.Tensor, device) -> ManifoldLayer:
    layer = ManifoldLayer(dim, device=str(device))
    layer.add_or_merge(coords, vecs.to(torch.float32))
    return layer


def _merge_method_table(
    layer_a: ManifoldLayer,
    layer_b: ManifoldLayer,
    probes_a: torch.Tensor,
    probes_b: torch.Tensor,
    radius: float,
) -> Dict[str, object]:
    """统一评测三种合并律：双端探针场相对误差 + 零向量回收消融 + 舒尔补诊断。"""
    field_a, _ = layer_a.field_at(probes_a, radius)
    field_b, _ = layer_b.field_at(probes_b, radius)
    # 沿用 `merge_schur_modulated` 的相对迹归一默认正则（ridge_lambda=1e-4）：
    # 正则强度 = 0.01% × 平均刚度，与 gram 的绝对量级解耦，杜绝跨几何尺度失配。
    schur = merge_schur_modulated(layer_a, layer_b, probes_a, probes_b, radius)
    methods: Dict[str, object] = {}
    for name, layer in (
        ("direct_sum", merge_direct_sum(layer_a, layer_b)),
        ("average", merge_average(layer_a, layer_b)),
        ("schur_modulated", schur["layer"]),
    ):
        field_m_a, _ = layer.field_at(probes_a, radius)
        field_m_b, _ = layer.field_at(probes_b, radius)
        err_a = field_relative_error(field_m_a, field_a)
        err_b = field_relative_error(field_m_b, field_b)
        erased = layer.prune_zero_experts(tol=0.5, keep_pinned=False)
        field_p_a, _ = layer.field_at(probes_a, radius)
        field_p_b, _ = layer.field_at(probes_b, radius)
        methods[name] = {
            "experts": len(layer) + erased,
            "err_vs_a": err_a,
            "err_vs_b": err_b,
            "pruned_experts": erased,
            "err_vs_a_after_prune": field_relative_error(field_p_a, field_a),
            "err_vs_b_after_prune": field_relative_error(field_p_b, field_b),
        }
    return {
        "methods": methods,
        "schur_diag": {
            key: schur[key]
            for key in (
                "common_count",
                "residual_a",
                "residual_b",
                "residual_a_full",
                "residual_b_full",
                "cross_leak_a",
                "cross_leak_b",
                "support_independent",
                "saturation_rate",
                "cond_number",
                "p_shift_norm",
                "q_shift_norm",
            )
        },
        "best_method": min(
            methods,
            key=lambda k: max(methods[k]["err_vs_a"], methods[k]["err_vs_b"]),
        ),
    }


def _exp_1b(device: torch.device) -> Dict[str, object]:
    """
    多端合并两套几何对照 + 逆元精确抹除（阶段 1 的合并律定量裁决）。

    * `dense_overlap`：R = 1.5·min_sep，A/B 支撑互相踩进对方邻域（W_AQ、W_BP ≠ 0），
      违反舒尔补「独立支撑」前提 —— 如实暴露交叉漏泄与「同点反向」单值场不可解边界；
    * `independent_support`：P、C、Q 沿同一 Hadamard 轴三点共线，R 取可行区间
      (dist(P,C), dist(P,Q)) 的几何中点，使 P/Q 互不可见、但两端都能看见 C，
      严格满足 W_AQ = W_BP = 0 —— 验证舒尔补能否真正双端保真、全面胜过 average。
    """
    dim = 32
    basis = make_hadamard_pulses(16, dim, amplitude=20, device=device).to(torch.float32)
    rows = basis[:8]
    directions = basis[8:16]
    coords = torch.round(0.5 * (rows + torch.roll(rows, -1, dims=0))).to(torch.int8)
    min_sep = pairwise_min_distance(coords)
    radius = 1.5 * min_sep
    isolated_radius = 0.5 * min_sep

    idx_a = list(range(0, 5))
    idx_b = list(range(3, 8))
    common = [3, 4]

    def build(scenario: str):
        v_a = directions[idx_a].clone()
        v_b = directions[idx_b].clone()
        if scenario == "consensus":
            for pos, expert in enumerate(idx_b):
                if expert in common:
                    v_b[pos] = directions[expert].clone()
        elif scenario == "orthogonal":
            for pos, expert in enumerate(idx_b):
                if expert in common:
                    v_b[pos] = directions[(expert + 4) % 8].clone()
        elif scenario == "opposite":
            for pos, expert in enumerate(idx_b):
                if expert in common:
                    v_b[pos] = -directions[expert].clone()
        # 注入 2 颗零位移微专家（存在于两端、参与公共坐标），供 prune 消融
        zero_coords = basis[8 + 0 : 8 + 2].clone()
        layer_a = _make_layer(
            dim,
            torch.cat([coords[idx_a], zero_coords]),
            torch.cat([v_a, torch.zeros_like(zero_coords, dtype=torch.float32)]),
            device,
        )
        layer_b = _make_layer(
            dim,
            torch.cat([coords[idx_b], zero_coords]),
            torch.cat([v_b, torch.zeros_like(zero_coords, dtype=torch.float32)]),
            device,
        )
        return layer_a, layer_b

    report: Dict[str, object] = {"dim": dim, "geometries": []}

    probes_a = torch.unique(coords[idx_a], dim=0)
    probes_b = torch.unique(coords[idx_b], dim=0)
    dense: Dict[str, object] = {
        "name": "dense_overlap",
        "radius": radius,
        "min_separation": min_sep,
        "scenarios": [],
    }
    for scenario in ("consensus", "orthogonal", "opposite"):
        layer_a, layer_b = build(scenario)
        row = _merge_method_table(layer_a, layer_b, probes_a, probes_b, radius)
        row["scenario"] = scenario
        dense["scenarios"].append(row)
    report["geometries"].append(dense)

    # ---------------- 独立支撑几何：严格满足 W_AQ = W_BP = 0 ----------------
    axis = make_hadamard_basis(dim, amplitude=1, device=device)[0]
    u_p = (-8 * axis.to(torch.int16)).to(torch.int8)
    u_c = torch.zeros(dim, dtype=torch.int8, device=device)
    u_q = (8 * axis.to(torch.int16)).to(torch.int8)
    sep_pc = float(u_p.to(torch.float32).norm().item())
    sep_pq = float((u_q.to(torch.float32) - u_p.to(torch.float32)).norm().item())
    # 半径可行区间为 (dist(P,C), dist(P,Q))；取几何中点，零魔数且两侧余量最大。
    ind_radius = 0.5 * (sep_pc + sep_pq)
    ind: Dict[str, object] = {
        "name": "independent_support",
        "radius": ind_radius,
        "separation_pc": sep_pc,
        "separation_pq": sep_pq,
        "attachment_weight": float((1.0 - sep_pc / ind_radius) ** 2),
        "scenarios": [],
    }
    ind_probe_a = u_p.reshape(1, -1)
    ind_probe_b = u_q.reshape(1, -1)
    for scenario, v_c_b in (
        ("consensus", directions[0]),
        ("orthogonal", directions[1]),
        ("opposite", -directions[0]),
    ):
        layer_a = _make_layer(
            dim,
            torch.stack([u_p, u_c]),
            torch.stack([directions[0], directions[0]]),
            device,
        )
        layer_b = _make_layer(
            dim,
            torch.stack([u_q, u_c]),
            torch.stack([directions[0], v_c_b]),
            device,
        )
        row = _merge_method_table(layer_a, layer_b, ind_probe_a, ind_probe_b, ind_radius)
        row["scenario"] = scenario
        ind["scenarios"].append(row)
    report["geometries"].append(ind)

    report["verdict"] = {
        "schur_precondition_satisfied": bool(
            ind["scenarios"][0]["schur_diag"]["support_independent"]
        ),
        "schur_best_scenarios": int(
            sum(1 for row in ind["scenarios"] if row["best_method"] == "schur_modulated")
        ),
        "scenario_count": len(ind["scenarios"]),
    }

    layer_iso = _make_layer(dim, coords, directions, device)
    target = coords[2]
    idx = layer_iso.expert_at(target)
    before, _ = layer_iso.field_at(coords, isolated_radius)
    result = unlearn_by_inverse(layer_iso, target, layer_iso.v[idx].clone())
    after, _ = layer_iso.field_at(coords, isolated_radius)
    at_target = layer_iso.field_at(target.reshape(1, -1), isolated_radius)[0]
    mask = torch.ones(coords.shape[0], dtype=torch.bool, device=device)
    mask[(coords == target).all(dim=1)] = False
    collateral = float(
        (after[mask] - before[mask]).abs().max().item() if bool(mask.any()) else 0.0
    )
    report["unlearn"] = {
        "found": result["found"],
        "target_field_norm_after": float(at_target.norm().item()),
        "collateral_max_abs": collateral,
        "isolated_radius": isolated_radius,
        "pass": result["found"]
        and float(at_target.norm().item()) < 1e-6
        and collateral < 1e-6,
    }
    return report


def pairwise_min_distance(coords: torch.Tensor) -> float:
    from penrose_v2 import pairwise_torus_distances

    dist = pairwise_torus_distances(coords)
    dist = dist + torch.eye(coords.shape[0], device=coords.device) * 1e6
    return float(dist.min().item())
