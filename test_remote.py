#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 远端 A100 三阶段验证主入口
=======================================
  python test_remote.py --stage 1   数学原理闭环（冷启动弹性插拍 + 多端合并 + 可逆抹除）
  python test_remote.py --stage 2   环面旋转位平面索引压测（大 N 召回率 / 读页数）
  python test_remote.py --stage 3   真实 math/code 字节流独立训练 + 舒尔补合并零遗忘 + 多步链压 1 拍捷径

本脚本只读取真实的模型输出并如实落盘，绝不注入任何合成状态或手工编造指标。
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
    _packet_key,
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


# ============================================================================
# 阶段 3：真实 math / code 字节流双领域独立训练 + 舒尔补合并 + 捷径压缩
# ============================================================================
# 几何口径（全部由 int8 与 Hadamard 正交性推出，无任务魔数）：
#   * 符号 = 原始 UTF-8 字节，V = D = 256，脉冲表 = `make_hadamard_pulses` 的 256 条
#     ±A 正交行（A = 4，作为「最新字节」的进位权重 4）；
#   * 监听态 U = 1·r(x) + 2·r(y)（r = 行/4 ∈ {±1}^D，权重 1/2 是二进制唯一编码，
#     且与脉冲行 4·r(c) 严格正交）——三元组 (x,y,c) 与门态 G = U + 4·r(c) 一一对应；
#   * 所有坐标都是同一组正交单位行（范数 √D = 16）的整数系数组合，故任意两个不同
#     坐标的环面距离 = 16·√(Σγ²) ≥ 16（整数格下界），半径取 R = 16/2 = 8 严格安全。
STAGE3_DIM = 256
STAGE3_PULSE_AMPLITUDE = 4
STAGE3_RADIUS = 8.0
STAGE3_CHUNK_BYTES = 8192
STAGE3_CHUNKS = 8
STAGE3_EVAL_POSITIONS = 192
STAGE3_SHORTCUT_STEPS = 8
STAGE3_PROBE_COUNT = 256
STAGE3_DOMAINS = ("math", "code")


def _stage3_files(domain: str) -> Tuple[Optional[str], Optional[str]]:
    """返回 (train 文件, val 文件)：优先文件名含 train/val 的最大者，val 缺失时返回 None。"""
    root = os.path.join("workspace", "datasets", domain)
    if not os.path.isdir(root):
        return None, None
    bins: List[str] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".bin"):
                bins.append(os.path.join(dirpath, name))
    if not bins:
        return None, None
    train = [p for p in bins if "train" in os.path.basename(p).lower()]
    val = [p for p in bins if "val" in os.path.basename(p).lower()]
    train_path = max(train or bins, key=lambda p: os.path.getsize(p))
    val_path = max(val, key=lambda p: os.path.getsize(p)) if val else None
    return train_path, val_path


STAGE3_LOCAL_CORPUS_ROOTS = {"code": ("", "penrose_v2"), "math": ("", "workspace/penrose_v2.0_idea")}
STAGE3_LOCAL_CORPUS_PATTERN = {"code": "*.py", "math": "*.md"}
STAGE3_LOCAL_CORPUS_DIR = os.path.join("workspace", "_stage3_local")


def _stage3_local_corpus(domain: str) -> Optional[Dict[str, object]]:
    """无 `workspace/datasets/<domain>/*.bin` 时的本地**真实语料**兜底。

    绝不构造合成噪声：`code` 域取仓库自身 `*.py` 源码字节，`math` 域取 `*.md` 文档字节，
    拼接为一个字节流文件后交由同一套 `_stage3_read_stream` 采样。文件清单与 SHA-256
    全部写入报告（`corpus_source="local_repo_files"`），判定该次运行的语料出处；
    真远端 `.bin` 存在时永远不会走到这里。
    """
    roots = STAGE3_LOCAL_CORPUS_ROOTS.get(domain)
    pattern = STAGE3_LOCAL_CORPUS_PATTERN.get(domain)
    if roots is None or pattern is None:
        return None
    files: List[str] = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root or ".", pattern))):
            if os.path.isfile(path):
                files.append(path.replace("\\", "/"))
    if not files:
        return None
    parts: List[bytes] = []
    for path in files:
        with open(path, "rb") as handle:
            parts.append(handle.read())
    blob = b"\n".join(parts)
    if len(blob) < 16:
        return None
    os.makedirs(STAGE3_LOCAL_CORPUS_DIR, exist_ok=True)
    out_path = os.path.join(STAGE3_LOCAL_CORPUS_DIR, f"{domain}.bytes")
    with open(out_path, "wb") as handle:
        handle.write(blob)
    return {
        "path": out_path,
        "files": files,
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def _stage3_read_stream(path: str, lo: float, hi: float) -> bytes:
    """在文件 [lo, hi) 相对区间内等距抽取 8 段真实字节（训练/评估区间严格不相交）。"""
    size = int(os.path.getsize(path))
    if size <= 0:
        return b""
    begin, end = int(size * float(lo)), int(size * float(hi))
    span = max(end - begin, 1)
    chunk = int(min(STAGE3_CHUNK_BYTES, span))
    parts: List[bytes] = []
    with open(path, "rb") as handle:
        for i in range(STAGE3_CHUNKS):
            offset = begin + int(span * (i + 0.5) / STAGE3_CHUNKS) - chunk // 2
            offset = max(0, min(offset, max(0, size - chunk)))
            handle.seek(offset)
            parts.append(handle.read(chunk))
    return b"".join(parts)


def _stage3_geometry(pulses: torch.Tensor, stream: bytes, device: torch.device) -> Dict[str, object]:
    """把字节流展开成逐拍几何需求：监听态 U、门态 G、下一监听态 U'、输入字节 c、目标字节 z。"""
    rows = pulses.to(torch.int16) // STAGE3_PULSE_AMPLITUDE  # ±1 正交行，范数 √D
    data = torch.tensor(list(stream), dtype=torch.int64, device=device)
    x, y, c, z = data[:-3], data[1:-2], data[2:-1], data[3:]
    u_listen = (rows[x] + 2 * rows[y]).to(torch.int8)
    gate = torus_add(u_listen, pulses[c])
    u_next = (rows[y] + 2 * rows[c]).to(torch.int8)
    return {"u_listen": u_listen, "gate": gate, "u_next": u_next, "c": c, "z": z}


def _stage3_build_layer(
    pulses: torch.Tensor, geo: Dict[str, object], device: torch.device
) -> Tuple[ManifoldLayer, Dict[str, object]]:
    """闭式拟合：监听态 v ≡ 0（合法驻留），门态 v = 唯一的 U' − G，引脚取多数派目标字节。"""
    u_listen, gate, u_next, z = geo["u_listen"], geo["gate"], geo["u_next"], geo["z"]
    uniq_listen = torch.unique(torch.cat([u_listen, u_next], dim=0), dim=0)
    uniq_gate, inv_gate = torch.unique(gate, dim=0, return_inverse=True)
    n_listen, n_gate = int(uniq_listen.shape[0]), int(uniq_gate.shape[0])

    delta = torus_diff(u_next, gate).to(torch.float32)
    acc = torch.zeros((n_gate, STAGE3_DIM), dtype=torch.float32, device=device)
    acc.index_add_(0, inv_gate, delta)
    cnt = torch.zeros((n_gate,), dtype=torch.float32, device=device)
    cnt.index_add_(0, inv_gate, torch.ones_like(inv_gate, dtype=torch.float32))
    v_gate = acc / cnt.unsqueeze(-1).clamp(min=1.0)

    counts = torch.zeros((n_gate, int(pulses.shape[0])), dtype=torch.float32, device=device)
    counts.index_put_((inv_gate, z), torch.ones_like(z, dtype=torch.float32), accumulate=True)
    pred = counts.argmax(dim=1).to(torch.int32)
    ambiguous = float((counts.gt(0.5).sum(dim=1) > 1).to(torch.float32).mean().item())

    layer = ManifoldLayer.from_tensors(
        torch.cat([uniq_listen, uniq_gate], dim=0),
        torch.cat(
            [
                torch.zeros((n_listen, STAGE3_DIM), dtype=torch.float32, device=device),
                clamp_v_int8(v_gate).to(torch.float32),
            ],
            dim=0,
        ),
        torch.cat(
            [
                torch.full((n_listen,), PinSpec.PIN_LISTEN, dtype=torch.int8, device=device),
                torch.full((n_gate,), PinSpec.PIN_OUTPUT, dtype=torch.int8, device=device),
            ]
        ),
        torch.cat(
            [torch.full((n_listen,), -1, dtype=torch.int32, device=device), pred]
        ),
        device=str(device),
    )
    stats = {
        "listen_experts": n_listen,
        "gate_experts": n_gate,
        "positions": int(z.shape[0]),
        "ambiguous_gate_rate": ambiguous,
        "gate_displacement_mean_abs": float(v_gate.abs().mean().item()),
    }
    # 半径 R = 8 的安全自检：真实门态坐标的核支撑必须恰好只有它自己（无串扰）。
    sample = uniq_gate[:: max(1, n_gate // 64)][:64]
    _, _, support = layer.query_radius(sample, STAGE3_RADIUS, max_k=2)
    stats["single_support_rate"] = float(
        (support.to(torch.float32).sum(dim=1) == 1).to(torch.float32).mean().item()
    )
    return layer, stats


def _stage3_machine(
    layer: ManifoldLayer, pulses: torch.Tensor, device: torch.device
) -> PenroseV2Machine:
    machine = PenroseV2Machine(
        dim=STAGE3_DIM,
        radius=STAGE3_RADIUS,
        device=str(device),
        num_symbols=int(pulses.shape[0]),
        pulse_amplitude=STAGE3_PULSE_AMPLITUDE,
    )
    machine.set_pulse_table(pulses)
    machine.m_base = layer
    machine.base = layer
    return machine


def _stage3_evaluate(
    machine: PenroseV2Machine, geo: Dict[str, object], limit: int
) -> Dict[str, object]:
    """逐位真实跑机：h ← U(x,y)，灌入 c，两拍后比对「门态吐出的预测字节」与真实 z。"""
    u_listen, u_next, c, z = geo["u_listen"], geo["u_next"], geo["c"], geo["z"]
    total = int(min(limit, int(z.shape[0])))
    hits = nav = vacuum = missing = 0
    for i in range(total):
        machine.reset_hidden()
        machine.bus.reset()
        machine.h = u_listen[i].clone()
        machine.push_input([int(c[i].item())])
        first = machine.tick()
        second = machine.tick()
        if second["emitted"] is not None and int(second["emitted"]) == int(z[i].item()):
            hits += 1
        if second["emitted"] is None:
            missing += 1
        if bool(first["vacuum_reset"]) or bool(second["vacuum_reset"]):
            vacuum += 1
        if bool((machine.h == u_next[i]).all().item()):
            nav += 1
    n = float(max(total, 1))
    return {
        "positions": total,
        "accuracy": hits / n,
        "navigation_exact_rate": nav / n,
        "vacuum_rate": vacuum / n,
        "no_emission_rate": missing / n,
    }


def _stage3_probes(layer: ManifoldLayer) -> torch.Tensor:
    """取该流形**真实门态坐标**的等距子样本作为合并探针（有非零位移，场保真可测）。"""
    gate = layer.u[layer.pin_type == PinSpec.PIN_OUTPUT]
    if gate.shape[0] == 0:
        return layer.u[:1]
    stride = max(1, int(gate.shape[0]) // STAGE3_PROBE_COUNT)
    return gate[::stride][:STAGE3_PROBE_COUNT]


def _stage3_continue(machine: PenroseV2Machine, symbols: Sequence[int]) -> Dict[str, object]:
    """从当前 h 继续灌入字节（不复位），每字节两拍，返回吐字与消耗计数。"""
    emitted: List[int] = []
    consumed = 0
    vacuum = 0
    for symbol in symbols:
        machine.push_input([int(symbol)])
        for _ in range(2):
            info = machine.tick()
            consumed += 1 if info["consumed"] is not None else 0
            vacuum += 1 if info["vacuum_reset"] else 0
            if info["emitted"] is not None:
                emitted.append(int(info["emitted"]))
            machine.bus.drain_tx()  # 及时取走 stdout，防止 64 槽 TX FIFO 写满触发背压停拍
    return {
        "emitted": emitted,
        "consumed": consumed,
        "vacuum": vacuum,
        "final_h": machine.h.clone(),
    }


def _stage3_run(
    machine: PenroseV2Machine, u_start: torch.Tensor, symbols: Sequence[int]
) -> Dict[str, object]:
    """从给定监听态冷启动跑一段字节（复位总线），返回 tick 数、吐字与终点态。"""
    machine.reset_hidden()
    machine.bus.reset()
    machine.h = u_start.clone()
    run = _stage3_continue(machine, symbols)
    run["ticks"] = 2 * len(symbols)
    return run


def _stage3_shortcut(
    machine: PenroseV2Machine,
    layer: ManifoldLayer,
    pulses: torch.Tensor,
    geo: Dict[str, object],
    device: torch.device,
) -> Dict[str, object]:
    """多步链跑通后把净位移写回 M_ctx，验证「m·2 拍 → 1 拍」的状态等价性与加速比。"""
    u_listen, c = geo["u_listen"], geo["c"]
    steps = STAGE3_SHORTCUT_STEPS
    chosen: Optional[Dict[str, object]] = None
    for start in range(min(64, int(c.shape[0]) - steps - 5)):
        symbols = [int(s) for s in c[start : start + steps].tolist()]
        if len(symbols) < steps:
            break
        run = _stage3_run(machine, u_listen[start], symbols)
        if run["consumed"] == steps and int(run["final_h"].abs().sum().item()) > 0:
            chosen = {"start": start, "symbols": symbols, "run": run}
            break
    if chosen is None:
        return {"status": "no_valid_chain"}

    start_h = u_listen[int(chosen["start"])].clone()
    end_h = chosen["run"]["final_h"]
    base_ticks = int(chosen["run"]["ticks"])
    raw = torus_diff(end_h, start_h).to(torch.int16) - pulses[chosen["symbols"][0]].to(torch.int16)
    v_short = (((raw + 128) % 256) - 128).to(torch.float32)

    fast = _stage3_machine(layer, pulses, device)
    fast.m_ctx_sess.add_or_merge(start_h.unsqueeze(0), v_short.unsqueeze(0))
    fast.reset_hidden()
    fast.bus.reset()
    fast.h = start_h.clone()
    fast.push_input([chosen["symbols"][0]])
    jump = fast.tick()
    state_exact = bool((fast.h == end_h).all().item())
    # 捷径那 1 拍按引擎语义只做「consume + 位移」（引脚触发顺序：LISTEN 分支不吐字），
    # 因此**不可能**也不应该与 base 链的吐字比对齐；这里如实记录被压缩掉的吐字序列，
    # 真正的等价性判据 = 终点状态逐分量全等 + 从该状态继续灌字节的吐字/状态完全一致。
    skipped = [int(s) for s in chosen["run"]["emitted"]]

    tail_start = int(chosen["start"]) + steps + 2
    tail = [int(s) for s in c[tail_start : tail_start + 4].tolist()]
    base_tail = _stage3_run(machine, end_h, tail) if tail else {"emitted": []}
    fast_tail = _stage3_continue(fast, tail) if tail else {"emitted": []}
    continuation_match = base_tail["emitted"] == fast_tail["emitted"]
    resume_state_match = bool((fast.h == machine.h).all().item())

    return {
        "status": "ok",
        "start_index": int(chosen["start"]),
        "steps": steps,
        "base_ticks": base_ticks,
        "shortcut_ticks": 1,
        "speedup": float(base_ticks),
        "state_exact": state_exact,
        "skipped_emissions": skipped,
        "jump_emitted_none": bool(jump["emitted"] is None),
        "continuation_match": bool(continuation_match),
        "resume_state_match": resume_state_match,
        "continuation_emitted": base_tail["emitted"],
        "shortcut_v_norm": float(v_short.norm().item()),
        "pass": bool(
            state_exact and continuation_match and resume_state_match and base_ticks > 1
        ),
    }


def _exp_3(device: torch.device) -> Dict[str, object]:
    """
    真实语料双领域：各自独立建流形 → 三法合并（direct_sum / average / schur）零遗忘对照 →
    多步链写回 M_ctx 的 1 拍捷径等价性与加速比。全部指标来自真实跑机输出，绝不合成。
    """
    report: Dict[str, object] = {
        "config": {
            "dim": STAGE3_DIM,
            "pulse_amplitude": STAGE3_PULSE_AMPLITUDE,
            "radius": STAGE3_RADIUS,
            "chunk_bytes": STAGE3_CHUNK_BYTES,
            "chunks": STAGE3_CHUNKS,
            "eval_positions": STAGE3_EVAL_POSITIONS,
            "shortcut_steps": STAGE3_SHORTCUT_STEPS,
        },
        "domains": {},
        "merge": {},
        "shortcut": {},
        "verdict": {},
    }
    pulses = make_hadamard_pulses(
        STAGE3_DIM, STAGE3_DIM, amplitude=STAGE3_PULSE_AMPLITUDE, device=device
    )
    layers: Dict[str, ManifoldLayer] = {}
    geos: Dict[str, Dict[str, object]] = {}
    evals: Dict[str, Dict[str, object]] = {}
    for domain in STAGE3_DOMAINS:
        train_path, val_path = _stage3_files(domain)
        corpus: Optional[Dict[str, object]] = None
        if train_path is None:
            corpus = _stage3_local_corpus(domain)
            if corpus is None:
                report["domains"][domain] = {
                    "status": "dataset_missing",
                    "root": os.path.join("workspace", "datasets", domain),
                }
                continue
            train_path, val_path = str(corpus["path"]), None
        train_stream = _stage3_read_stream(train_path, 0.0, 0.5)
        eval_stream = (
            _stage3_read_stream(val_path, 0.0, 1.0)
            if val_path is not None
            else _stage3_read_stream(train_path, 0.5, 1.0)
        )
        if len(train_stream) < 8 or len(eval_stream) < 8:
            report["domains"][domain] = {
                "status": "dataset_empty",
                "file": train_path,
                "train_bytes": len(train_stream),
                "eval_bytes": len(eval_stream),
            }
            continue
        started = time.time()
        geo = _stage3_geometry(pulses, train_stream, device)
        eval_geo = _stage3_geometry(pulses, eval_stream, device)
        layer, stats = _stage3_build_layer(pulses, geo, device)
        solo = _stage3_evaluate(
            _stage3_machine(layer, pulses, device), eval_geo, STAGE3_EVAL_POSITIONS
        )
        unigram = int(torch.bincount(geo["z"]).argmax().item())
        unigram_acc = float(
            (eval_geo["z"][:STAGE3_EVAL_POSITIONS] == unigram).to(torch.float32).mean().item()
        )
        row = dict(stats)
        row.update(
            {
                "status": "ok",
                "corpus_source": "dataset_bin" if corpus is None else "local_repo_files",
                "corpus_files": corpus["files"] if corpus is not None else [train_path],
                "corpus_sha256": corpus["sha256"] if corpus is not None else None,
                "train_file": train_path,
                "eval_file": val_path or train_path,
                "eval_disjoint_region": val_path is None,
                "file_bytes": int(os.path.getsize(train_path)),
                "train_bytes": len(train_stream),
                "eval_bytes": len(eval_stream),
                "distinct_train_bytes": int(torch.unique(geo["c"]).numel()),
                "unigram_symbol": unigram,
                "unigram_accuracy": unigram_acc,
                "solo": solo,
                "beats_unigram": bool(solo["accuracy"] > unigram_acc),
                "wall_seconds": round(time.time() - started, 3),
            }
        )
        report["domains"][domain] = row
        layers[domain] = layer
        geos[domain] = geo
        evals[domain] = eval_geo

    if len(layers) == 2:
        probes = {domain: _stage3_probes(layers[domain]) for domain in layers}
        schur = merge_schur_modulated(
            layers["math"], layers["code"], probes["math"], probes["code"], STAGE3_RADIUS
        )
        schur_layer = schur.pop("layer")
        table: Dict[str, object] = {
            "schur_diag": {
                key: schur[key]
                for key in (
                    "common_count",
                    "a_only",
                    "b_only",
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
            "probes": {domain: int(probes[domain].shape[0]) for domain in probes},
            "methods": {},
        }
        # 三种合并法**逐层构造、评完立即释放**（峰值只驻留一层）；指标口径与同时驻留完全一致。
        builders = {
            "direct_sum": lambda: merge_direct_sum(layers["math"], layers["code"]),
            "average": lambda: merge_average(layers["math"], layers["code"]),
            "schur_modulated": lambda: schur_layer,
        }
        for name, build in builders.items():
            layer = build()
            machine = _stage3_machine(layer, pulses, device)
            row = {"experts": len(layer), "domains": {}}
            for domain in STAGE3_DOMAINS:
                if domain not in evals:
                    continue
                ev = _stage3_evaluate(machine, evals[domain], STAGE3_EVAL_POSITIONS)
                solo_acc = float(report["domains"][domain]["solo"]["accuracy"])
                ev["retention"] = ev["accuracy"] / solo_acc if solo_acc > 0 else 0.0
                row["domains"][domain] = ev
            table["methods"][name] = row
            del machine, layer
            if name == "schur_modulated":
                schur_layer = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
        table["min_retention"] = {
            name: min(row["domains"][d]["retention"] for d in row["domains"])
            if row["domains"]
            else 0.0
            for name, row in table["methods"].items()
        }
        report["merge"] = table
        target = "code" if "code" in layers else "math"
        report["shortcut"] = _stage3_shortcut(
            _stage3_machine(layers[target], pulses, device),
            layers[target],
            pulses,
            geos[target],
            device,
        )

    domains_ok = all(
        report["domains"].get(d, {}).get("status") == "ok" for d in STAGE3_DOMAINS
    )
    min_ret = report["merge"].get("min_retention", {})
    shortcut = report["shortcut"]
    report["verdict"] = {
        "both_domains_real": bool(domains_ok),
        "solo_beats_unigram": bool(
            domains_ok and all(report["domains"][d]["beats_unigram"] for d in STAGE3_DOMAINS)
        ),
        # 防「三法全为 0 保留率」的空洞通过：必须严格为正，且不劣于两个朴素法。
        "schur_best_min_retention": bool(min_ret)
        and float(min_ret.get("schur_modulated", 0.0)) > 0.0
        and float(min_ret.get("schur_modulated", 0.0))
        >= max(
            float(min_ret.get("direct_sum", 0.0)),
            float(min_ret.get("average", 0.0)),
        ),
        "shortcut_pass": bool(shortcut.get("pass", False)),
    }
    return report






# ============================================================================
# 阶段 4：Penrose v2.1 四支柱全链路（Exp A / B / C / D / E）
# ============================================================================
# 口径（全部来自真实前向输出，零合成指标）：
#   * 支柱 3 只看 `(u, v)` 与树结构本身，无全局半径 R、无人工树数 H；
#   * 支柱 4 的合并律以 float64 最小能量解为准，三公理误差门限 1e-5；
#   * 支柱 1+2 全程只用去重原始字节，零 Tokenizer / 零频次 / 零顺序依赖。
V21_A_DIM = 64
V21_A_LEVEL_VALUE = {0: -48, 1: -16, 2: 16, 3: 48}
V21_D_CORPUS: Tuple[bytes, ...] = (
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
)


def _v21_pipeline(
    sequences: Sequence[bytes],
    dim: int,
    sem_amp: int = 48,
    diff_step: int = 4,
    rounds: int = 2,
    horizon: int = 2,
) -> Dict[str, object]:
    """原始字节流 → 前缀图 → 软双模拟 → MDL 团块 → 原生概念轴坐标（全链路）。"""
    graph = build_byte_transition_graph(sequences)
    soft = iterative_soft_bisimulation(graph, num_rounds=rounds, horizon=horizon)
    synth = synthesize_intrinsic_coordinates(
        soft["relation"],
        dim,
        sem_amp=sem_amp,
        diff_step=diff_step,
        feature_spans=soft["feature_spans"],
    )
    return {"graph": graph, "soft": soft, "synth": synth}


def _v21_axes_for(synth: Dict[str, object], members: Sequence[str]) -> List[int]:
    """返回同时包含 `members` 全部状态的团块所占用的原生概念轴（= 共享轴）。"""
    axes: List[int] = []
    for clique in synth["clique_axes"]:  # type: ignore[index]
        for accepted in synth["accepted_cliques"]:  # type: ignore[index]
            if accepted["canon_sig"] != clique["canon_sig"]:
                continue
            if all(m in accepted["extent"] for m in members):
                axes.extend(int(a) for a in clique["axes"])
    return sorted(set(axes))


def _v21_exp_a(device: torch.device) -> Dict[str, object]:
    """Exp A：残差自生长位平面森林 vs 固定半径球（A1 组合泛化 / A2 多重继承）。"""
    report: Dict[str, object] = {"a1": {}, "a2": {}}

    # ---------------- A1：4 因子（2 个单维多值 + 2 个双维二值）× 58 维纯噪声
    gen = torch.Generator().manual_seed(7)
    dim = V21_A_DIM
    tables = [
        torch.randint(-40, 41, (4, dim), generator=gen, dtype=torch.int32).to(torch.float32)
        for _ in range(4)
    ]
    real_dims = (0, 1, 2, 3, 4, 5)

    def _state(combo: Tuple[int, int, int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        a, b, c, d = combo
        u = torch.randint(-30, 31, (dim,), generator=gen, dtype=torch.int32).to(torch.int8)
        u[0] = V21_A_LEVEL_VALUE[a]
        u[1] = V21_A_LEVEL_VALUE[b]
        u[2] = -32 if (c & 1) else 32
        u[3] = -32 if (c >> 1) else 32
        u[4] = -32 if (d & 1) else 32
        u[5] = -32 if (d >> 1) else 32
        y = tables[0][a] + tables[1][b] + tables[2][c] + tables[3][d]
        return u.to(device), y.to(device)

    combos = [(a, b, c, d) for a in range(4) for b in range(4) for c in range(4) for d in range(4)]
    rows = [_state(combo) for combo in combos]
    u_all = torch.stack([r[0] for r in rows], dim=0)
    y_all = torch.stack([r[1] for r in rows], dim=0)
    perm = torch.randperm(len(combos), generator=gen)
    split_at = int(0.4 * len(combos))
    train_idx, test_idx = perm[:split_at], perm[split_at:]

    started = time.time()
    forest = ResidualBitPlaneForest(dim)
    audit = forest.fit_residual(
        u_all[train_idx], y_all[train_idx], tol=1e-2, max_rounds=24, max_tree_depth=4
    )
    pred_test, hit_test = forest.forward(u_all[test_idx], quantize_v=False)
    err_test = y_all[test_idx] - pred_test
    rel_forest = float(err_test.norm().item() / max(float(y_all[test_idx].norm().item()), 1e-9))

    # 固定半径球基线：半径取训练集平均最近邻距离（几何导出，零任务魔数）
    ball = ManifoldLayer(dim, device=str(device))
    ball.add_or_merge(u_all[train_idx], y_all[train_idx])
    train_f = u_all[train_idx].to(torch.float32)
    dist = torch.cdist(train_f, train_f)
    dist.fill_diagonal_(float("inf"))
    ball_radius = float(dist.min(dim=1).values.mean().item())
    ball_field, ball_w = ball.field_at(u_all[test_idx], ball_radius, max_k=32)
    rel_ball = float(
        (y_all[test_idx] - ball_field).norm().item()
        / max(float(y_all[test_idx].norm().item()), 1e-9)
    )
    split_dims = sorted({int(d) for dims in audit["tree_split_dims"] for d in dims})
    report["a1"] = {
        "dim": dim,
        "factors": 4,
        "combos": len(combos),
        "train_combos": int(split_at),
        "heldout_combos": len(combos) - int(split_at),
        "noise_dims": dim - len(real_dims),
        "num_trees": audit["num_trees"],
        "tree_depths": audit["tree_depths"],
        "tree_split_dims": audit["tree_split_dims"],
        "split_dims": split_dims,
        "split_dims_subset_of_causal": bool(set(split_dims).issubset(set(real_dims))),
        "train_rel_error": float(audit["relative_error"]),
        "heldout_rel_error_forest": rel_forest,
        "heldout_max_abs_forest": float(err_test.abs().max().item()),
        "heldout_rel_error_fixed_ball": rel_ball,
        "ball_radius": ball_radius,
        "ball_mean_weight": float(ball_w.mean().item()),
        "hit_rate": float(hit_test.to(torch.float32).mean().item()),
        "wall_seconds": round(time.time() - started, 3),
        "pass": bool(
            rel_forest < 0.05
            and rel_forest < rel_ball
            and set(split_dims).issubset(set(real_dims))
        ),
    }

    # ---------------- A2：概念交叉表上的多重继承（蝙蝠 = 哺乳 + 飞行，零串扰）
    # 设计：哺乳块 (dim0..1) × 飞行块 (dim2..3) 全交叉，4 个动物填满四个交叉格，
    # 目标位移 y = M·mammal + F·flight（可加），因此蝙蝠格恰好是两条概念轴之和。
    mammal_block, flight_block = (0, 1), (2, 3)
    sig_m = list(range(6, 14))
    sig_f = list(range(14, 22))
    m_vec = torch.zeros(dim, dtype=torch.float32)
    f_vec = torch.zeros(dim, dtype=torch.float32)
    m_vec[torch.as_tensor(sig_m)] = 24.0
    f_vec[torch.as_tensor(sig_f)] = 24.0
    private = torch.zeros(dim, dtype=torch.float32)
    private[22:30] = torch.arange(1, 9, dtype=torch.float32) * 2.0
    concept_table = {
        "cat ": (1, 0, 1.0),
        "bird ": (0, 1, -1.0),
        "bat ": (1, 1, 0.0),
        "fish ": (0, 0, 1.0),
    }
    u_rows: List[torch.Tensor] = []
    y_rows: List[torch.Tensor] = []
    names: List[str] = []
    for name in ("cat ", "bird ", "bat ", "fish "):
        m, f, s = concept_table[name]
        row = torch.zeros(dim, dtype=torch.int32)
        row[mammal_block[0]] = 48 if m else -48
        row[mammal_block[1]] = -48 if m else 48
        row[flight_block[0]] = 48 if f else -48
        row[flight_block[1]] = -48 if f else 48
        row[22:30] = (private[22:30] * s).to(torch.int32)
        u_rows.append(row.to(torch.int8).to(device))
        y_rows.append((m * m_vec + f * f_vec).to(device))
        names.append(name)
    u_tab = torch.stack(u_rows, dim=0)
    y_tab = torch.stack(y_rows, dim=0)
    forest2 = ResidualBitPlaneForest(dim)
    audit2 = forest2.fit_residual(u_tab, y_tab, tol=1e-2, max_rounds=8, max_tree_depth=4,
                                  min_gain_ratio=0.02)
    pred_tab, _ = forest2.forward(u_tab, quantize_v=False)
    pred_map = {name: pred_tab[k] for k, name in enumerate(names)}
    idx_m = torch.as_tensor(sig_m, dtype=torch.int64, device=device)
    idx_f = torch.as_tensor(sig_f, dtype=torch.int64, device=device)
    d_mammal = float((pred_map["bat "][idx_m] - pred_map["cat "][idx_m]).abs().max().item())
    d_flight = float((pred_map["bat "][idx_f] - pred_map["bird "][idx_f]).abs().max().item())
    bat_m = float(pred_map["bat "][idx_m].abs().max().item())
    bat_f = float(pred_map["bat "][idx_f].abs().max().item())
    report["a2"] = {
        "design": "concept_crossing_table",
        "animals": names,
        "mammal_signature_dims": sig_m,
        "flight_signature_dims": sig_f,
        "num_trees": audit2["num_trees"],
        "tree_split_dims": audit2["tree_split_dims"],
        "bat_vs_cat_on_mammal_dims": d_mammal,
        "bat_vs_bird_on_flight_dims": d_flight,
        "bat_mammal_component": bat_m,
        "bat_flight_component": bat_f,
        "additivity_identity_err": float(
            (
                pred_map["bat "]
                - (pred_map["cat "] + pred_map["bird "] - pred_map["fish "])
            )
            .abs()
            .max()
            .item()
        ),
        "fit_rel_error": float(
            (y_tab - pred_tab).norm().item() / max(float(y_tab.norm().item()), 1e-9)
        ),
        "pass": bool(
            d_mammal < 1e-6 and d_flight < 1e-6 and bat_m > 0.0 and bat_f > 0.0
        ),
    }
    return report


def _v21_exp_b(device: torch.device) -> Dict[str, object]:
    """Exp B：局部仿射求交并半格的三大代数铁律 + 共性聚集/个性分流 + 迁移回撤报警。"""
    dim = 64
    y = torch.arange(1, dim + 1, dtype=torch.float64, device=device)
    coords = (torch.eye(4, dim, dtype=torch.int8, device=device) * 16).to(torch.int8)
    w1 = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float64, device=device)
    w2 = torch.tensor([[0.0, 1.0, 1.0, 1.0]], dtype=torch.float64, device=device)
    y_row = y.reshape(1, -1)

    def v_map(constraint) -> Dict[bytes, torch.Tensor]:
        host = constraint.u.detach().cpu().numpy()
        vals = constraint.v_min_energy.detach().cpu()
        return {host[i].tobytes(): vals[i] for i in range(host.shape[0])}

    def v_of(constraint, row: torch.Tensor) -> torch.Tensor:
        return v_map(constraint)[row.detach().cpu().numpy().tobytes()]

    def field(constraint, weights: Sequence[float]) -> torch.Tensor:
        w = torch.tensor([list(weights)], dtype=torch.float64, device=device)
        return constraint.field_with_coords(coords, w)[0]

    c_a, _ = canonicalize_constraint(coords, w1, y_row)
    c_b, _ = canonicalize_constraint(coords, w2, y_row)
    consensus, _ = intersect_affine_constraints(c_a, c_b)
    got = [v_of(consensus, coords[i]) for i in range(4)]
    err_consensus = max(
        float((got[0] - 0.2 * y).abs().max()),
        float((got[1] - 0.4 * y).abs().max()),
        float((got[2] - 0.4 * y).abs().max()),
        float((got[3] - 0.2 * y).abs().max()),
    )
    c_b_neg, _ = canonicalize_constraint(coords, w2, (-y).reshape(1, -1))
    opposite, _ = intersect_affine_constraints(c_a, c_b_neg)
    shared_zero = float((v_of(opposite, coords[1]) + v_of(opposite, coords[2])).abs().max())
    cat_err = float((v_of(opposite, coords[0]) - y).abs().max())
    dog_err = float((v_of(opposite, coords[3]) + y).abs().max())

    swapped, _ = intersect_affine_constraints(c_b, c_a)
    ma, mb = v_map(consensus), v_map(swapped)
    comm = max(float((ma[k] - mb[k]).abs().max()) for k in ma if k in mb)

    coords5 = (torch.eye(5, dim, dtype=torch.int8, device=device) * 16).to(torch.int8)
    c_c, _ = canonicalize_constraint(
        coords5,
        torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0]], dtype=torch.float64, device=device),
        y_row,
    )
    left, _ = intersect_affine_constraints(consensus, c_c)
    right, _ = intersect_affine_constraints(c_a, intersect_affine_constraints(c_b, c_c)[0])
    ml, mr = v_map(left), v_map(right)
    assoc = max(float((ml[k] - mr[k]).abs().max()) for k in ml if k in mr)

    c_a_rep, diag_rep = canonicalize_constraint(coords, w1.repeat(1000, 1), y_row.repeat(1000, 1))
    idem_c, _ = intersect_affine_constraints(c_a_rep, c_b)
    mi, m1 = v_map(idem_c), v_map(consensus)
    idem = max(float((m1[k] - mi[k]).abs().max()) for k in m1 if k in mi)

    only_cat, _ = canonicalize_constraint(coords, w1, y_row)
    transfer_err = float((field(only_cat, [0.0, 1.0, 1.0, 1.0]) - (2.0 / 3.0) * y).abs().max())

    rollback, _ = intersect_affine_constraints(c_a, c_b_neg)
    rb_shared = float((v_of(rollback, coords[1]) + v_of(rollback, coords[2])).abs().max())
    rb_cat = float((field(rollback, [1.0, 1.0, 1.0, 0.0]) - y).abs().max())
    rb_dog = float((field(rollback, [0.0, 1.0, 1.0, 1.0]) + y).abs().max())

    p_pos, _ = canonicalize_constraint(
        coords, torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64, device=device), y_row
    )
    p_neg, _ = canonicalize_constraint(
        coords, torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64, device=device), (-y).reshape(1, -1)
    )
    _m, diag_conf = intersect_affine_constraints(p_pos, p_neg)

    # 跨树联合求交（真实代码路径）：一致观测必须被精确复现且与喂入顺序无关，
    # 同坐标强给相反目标必须触发 empty_intersection 真矛盾报警。
    u_win = coords[:3].clone()
    y_pair = torch.stack([y, y], dim=0)
    base_target = torch.stack([y, y, y], dim=0).to(torch.float32)

    def _fit_forest() -> ResidualBitPlaneForest:
        f = ResidualBitPlaneForest(dim)
        f.fit_residual(u_win, base_target, tol=1e-2, max_rounds=4)
        return f

    def _snapshot(f: ResidualBitPlaneForest) -> List[torch.Tensor]:
        return [node["leaf"].v.clone() for tree in f.trees for _p, node in tree.leaves()]

    forest_ok = _fit_forest()
    diag_f1 = forest_affine_intersect(forest_ok, u_win[:2], y_pair)
    pred_after, _ = forest_ok.forward(u_win, quantize_v=False)
    refit_err = float((pred_after[:2].to(torch.float64) - y_pair).abs().max().item())
    snap1 = _snapshot(forest_ok)

    forest_rev = _fit_forest()
    forest_affine_intersect(
        forest_rev,
        u_win[torch.as_tensor([1, 0], dtype=torch.int64, device=device)],
        torch.stack([y, y], dim=0),
    )
    snap2 = _snapshot(forest_rev)
    order_inv = 0.0
    for a, b in zip(snap1, snap2):
        if a.shape == b.shape and a.numel():
            order_inv = max(order_inv, float((a - b).abs().max().item()))

    forest_conf = _fit_forest()
    diag_conf2 = forest_affine_intersect(
        forest_conf,
        torch.stack([u_win[0], u_win[0]], dim=0),
        torch.stack([y, -y], dim=0),
    )

    verdict = {
        "consensus_ok": err_consensus < 1e-5,
        "opposite_ok": shared_zero < 1e-5 and cat_err < 1e-5 and dog_err < 1e-5,
        "commutative_ok": comm < 1e-5,
        "associative_ok": assoc < 1e-5,
        "idempotent_ok": idem < 1e-5,
        "transfer_ok": transfer_err < 1e-5,
        "rollback_ok": rb_shared < 1e-5 and rb_cat < 1e-5 and rb_dog < 1e-5,
        "conflict_ok": bool(diag_conf["empty_intersection"]),
        "forest_intersect_ok": bool(
            (not bool(diag_f1["empty_intersection"]))
            and refit_err < 1e-5
            and order_inv < 1e-5
            and bool(diag_conf2["empty_intersection"])
        ),
    }
    return {
        "dim": dim,
        "consensus_error": err_consensus,
        "opposite_shared_zero": shared_zero,
        "opposite_cat_err": cat_err,
        "opposite_dog_err": dog_err,
        "commutative_max_abs": comm,
        "associative_max_abs": assoc,
        "idempotent_max_abs": idem,
        "idempotent_rows_dedup": int(diag_rep["rows_dedup"]),
        "transfer_dog_field_err": transfer_err,
        "rollback_shared_zero": rb_shared,
        "rollback_cat_field_err": rb_cat,
        "rollback_dog_field_err": rb_dog,
        "conflict_empty_intersection": bool(diag_conf["empty_intersection"]),
        "conflict_gap": float(diag_conf.get("conflict_gap", 0.0)),
        "forest_affine_intersect": {
            "components": int(diag_f1["components"]),
            "empty_intersection": bool(diag_f1["empty_intersection"]),
            "max_v_change": float(diag_f1.get("max_v_change", 0.0)),
            "refit_max_abs_err": refit_err,
            "order_invariance_max_abs": order_inv,
        },
        "verdict": verdict,
    }


def _v21_exp_c(device: torch.device) -> Dict[str, object]:
    """Exp C：全维 Hadamard 脉冲零碰撞（三行定理）+ 点亮新原生轴后的零遗忘铁证。"""
    cases: List[Dict[str, object]] = []
    for dim in (64, 256):
        pipe = _v21_pipeline(V21_D_CORPUS, dim, sem_amp=48, diff_step=4)
        synth = pipe["synth"]
        coords = synth["coords"].to(device)
        pulses = make_hadamard_pulses(16, dim, amplitude=64, device=device)
        audit = zero_collision_audit(coords, pulses)

        forest = ResidualBitPlaneForest(dim)
        fit = forest.fit_residual(coords, coords.to(torch.float32), tol=1.0, max_rounds=6)
        pred_old, _ = forest.forward(coords, quantize_v=False)
        used_axes = sorted(
            int(d) for d in torch.nonzero(coords.abs().sum(dim=0) > 0).reshape(-1).tolist()
        )
        free_axes = [d for d in range(dim) if d not in set(used_axes)][:10]
        add = torch.zeros_like(coords)
        for k, axis in enumerate(free_axes):
            add[:, axis] = 48 if (k % 2 == 0) else -48
        coords_new = torus_add(coords, add)
        pred_new, _ = forest.forward(coords_new, quantize_v=False)
        drift = float((pred_new - pred_old).abs().max().item())
        cases.append(
            {
                "dim": dim,
                "states": int(coords.shape[0]),
                "max_l0": int(synth["max_l0_sparsity"]),
                "l0_bound": int(synth["l0_bound"]),
                "sparsity_ok": bool(synth["sparsity_ok"]),
                "axes_used": int(synth["axes_used"]),
                "cliques_assigned": len(synth["clique_axes"]),
                "pulse_amplitude": int(audit["pulse_amplitude"]),
                "zero_collision": audit,
                "forest_trees": int(fit["num_trees"]),
                "new_axes_lit": free_axes,
                "old_concept_max_drift": drift,
                "pass": bool(
                    audit["zero_collision"]
                    and audit["precondition_ok"]
                    and bool(synth["sparsity_ok"])
                    and drift == 0.0
                    and int(fit["num_trees"]) > 0
                ),
            }
        )
    return {
        "cases": cases,
        "pass": bool(all(case["pass"] for case in cases)),
    }


def _v21_exp_d(device: torch.device) -> Dict[str, object]:
    """Exp D：纯原始字节流冷启动端到端（坐标涌现 / 零时序零数量 / 迁移回撤 / 多峰不塌缩）。"""
    dim = 64
    pipe = _v21_pipeline(V21_D_CORPUS, dim, sem_amp=48, diff_step=4)
    synth = pipe["synth"]
    graph = pipe["graph"]
    coords = synth["coords"].to(device)
    index = synth["state_index"]

    def row(name: str) -> torch.Tensor:
        return coords[index[name]]

    def diff_keys(a: str, b: str) -> Dict[str, int]:
        delta = (row(a).to(torch.int16) - row(b).to(torch.int16)).abs()
        return {str(int(d)): int(delta[d]) for d in torch.nonzero(delta).reshape(-1).tolist()}

    mammal_axes = _v21_axes_for(synth, ("cat ", "dog "))
    flight_axes = _v21_axes_for(synth, ("bat ", "bird "))
    shared_bat_cat = _v21_axes_for(synth, ("bat ", "cat "))
    shared_bat_bird = _v21_axes_for(synth, ("bat ", "bird "))
    cat_dog_diff = diff_keys("cat ", "dog ")
    d1 = {
        "mammal_axes": mammal_axes,
        "flight_axes": flight_axes,
        "bat_cat_shared_axes": shared_bat_cat,
        "bat_bird_shared_axes": shared_bat_bird,
        "cat_vs_dog_diff": cat_dog_diff,
        "cat_vs_dog_max_step": max(cat_dog_diff.values()) if cat_dog_diff else 0,
        "max_l0": int(synth["max_l0_sparsity"]),
        "l0_bound": int(synth["l0_bound"]),
        "pass": bool(
            bool(mammal_axes)
            and bool(flight_axes)
            and len(shared_bat_cat) >= 2
            and len(shared_bat_bird) >= 2
            and (not cat_dog_diff or max(cat_dog_diff.values()) <= 8)
        ),
    }

    # ---- D2：乱序 + 100 倍重复 → 坐标与森林预测逐元素全等（零时序 + 零数量效应）
    shuffled = list(reversed(V21_D_CORPUS)) + [b"cat has fur."] * 100 + [b"dog can call."] * 37
    pipe2 = _v21_pipeline(shuffled, dim, sem_amp=48, diff_step=4)
    coords2 = pipe2["synth"]["coords"].to(device)
    states_equal = pipe["soft"]["states"] == pipe2["soft"]["states"]
    coords_equal = bool(torch.equal(coords, coords2))
    f1 = ResidualBitPlaneForest(dim)
    f1.fit_residual(coords, coords.to(torch.float32), tol=1.0, max_rounds=6)
    f2 = ResidualBitPlaneForest(dim)
    f2.fit_residual(coords2, coords2.to(torch.float32), tol=1.0, max_rounds=6)
    pred1, _ = f1.forward(coords, quantize_v=False)
    pred2, _ = f2.forward(coords, quantize_v=False)
    pred_diff = float((pred1 - pred2).abs().max().item())
    d2 = {
        "states_identical": bool(states_equal),
        "coords_identical": coords_equal,
        "coord_max_diff": float((coords.to(torch.int16) - coords2.to(torch.int16)).abs().max().item()),
        "prediction_max_diff": pred_diff,
        "trees": [int(f1.summary()["num_trees"]), int(f2.summary()["num_trees"])],
        "pass": bool(states_equal and coords_equal and pred_diff == 0.0),
    }
    return {
        "d1": d1,
        "d2": d2,
        "coords": coords,
        "index": index,
        "dim": dim,
        "graph": graph,
        "state_index": synth["state_index"],
    }


def _v21_exp_d_tail(exp_d: Dict[str, object], device: torch.device) -> Dict[str, object]:
    """Exp D 后半：真实坐标上的零样本迁移 / 反例回撤 + 多峰前缀不塌缩审计。"""
    dim = int(exp_d["dim"])
    coords: torch.Tensor = exp_d["coords"]  # type: ignore[assignment]
    index: Dict[str, int] = exp_d["index"]  # type: ignore[assignment]
    animals = ["cat ", "dog ", "bat ", "bird "]
    u_win = coords[torch.as_tensor([index[a] for a in animals], dtype=torch.int64)]
    y_vec = torch.arange(1, dim + 1, dtype=torch.float64, device=device)
    w1 = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float64, device=device)
    w2 = torch.tensor([[0.0, 1.0, 1.0, 1.0]], dtype=torch.float64, device=device)

    only_cat, _ = canonicalize_constraint(u_win, w1, y_vec.reshape(1, -1))
    dog_field = only_cat.field_with_coords(u_win, w2)[0]
    transfer_err = float((dog_field - (2.0 / 3.0) * y_vec).abs().max().item())

    c_cat, _ = canonicalize_constraint(u_win, w1, y_vec.reshape(1, -1))
    c_dog, _ = canonicalize_constraint(u_win, w2, (-y_vec).reshape(1, -1))
    rollback, diag_rb = intersect_affine_constraints(c_cat, c_dog)
    shared = float(
        (rollback.field_with_coords(u_win, torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64, device=device))[0]).abs().max().item()
    )
    cat_field = rollback.field_with_coords(u_win, w1)[0]
    dog_field2 = rollback.field_with_coords(u_win, w2)[0]
    d3 = {
        "window_states": animals,
        "transfer_dog_field_err": transfer_err,
        "transfer_shared_expected": float((2.0 / 3.0) * 2.0),
        "rollback_shared_component_abs": shared,
        "rollback_cat_field_err": float((cat_field - y_vec).abs().max().item()),
        "rollback_dog_field_err": float((dog_field2 + y_vec).abs().max().item()),
        "rollback_empty_intersection": bool(diag_rb["empty_intersection"]),
        "pass": bool(
            transfer_err < 1e-5
            and shared < 1e-5
            and float((cat_field - y_vec).abs().max().item()) < 1e-5
            and float((dog_field2 + y_vec).abs().max().item()) < 1e-5
        ),
    }

    # ---- D4：真不可约多峰不塌缩（规范主吸引子 = 去重字典序首元素，绝不做中点平均）
    graph = exp_d["graph"]
    states = exp_d["state_index"]
    prefix = "weather is "
    amb = [a for a in graph["ambiguous_prefixes"] if a["state"] == prefix]  # type: ignore[index]
    succ_bytes = sorted(int(b) for b in amb[0]["successors"]) if amb else []
    attractor = graph["canonical_attractor"].get(prefix)  # type: ignore[index]
    base = prefix.encode("utf-8")
    succ_coords = []
    for byte in succ_bytes:
        key = (base + bytes([byte])).decode("utf-8", "backslashreplace")
        if key in states:  # type: ignore[operator]
            succ_coords.append(coords[states[key]])  # type: ignore[index]
    midpoint_collapse = False
    coordinate_test_vacuous = True
    midpoint_is_real_successor = False
    if len(succ_coords) >= 2:
        uniq_succ = {tuple(coord.tolist()) for coord in succ_coords}
        if len(uniq_succ) >= 2:
            coordinate_test_vacuous = False
            mid = torch.stack(succ_coords, dim=0).to(torch.float32).mean(dim=0)
            # 只有当「中点坐标恰好等于某个真实后继」时才算塌缩废墟（该为 False）
            midpoint_is_real_successor = any(
                bool(torch.equal(coord.to(torch.float32), mid)) for coord in succ_coords
            )
    d4 = {
        "prefix": prefix,
        "is_ambiguous": bool(amb),
        "successor_bytes": succ_bytes,
        "canonical_attractor": attractor,
        "attractor_is_real_successor": bool(attractor in succ_bytes) if attractor is not None else False,
        "successor_coords_found": len(succ_coords),
        "coordinate_test_vacuous": coordinate_test_vacuous,
        "midpoint_is_real_successor": midpoint_is_real_successor,
        "ambiguous_prefix_count": len(graph["ambiguous_prefixes"]),  # type: ignore[index]
        "pass": bool(
            bool(amb)
            and attractor is not None
            and attractor in succ_bytes
            and int(attractor) == min(succ_bytes)
            and not midpoint_is_real_successor
            and len(amb[0]["successors"]) >= 2
        ),
    }
    return {"d3": d3, "d4": d4}


V21_E_CORPUS: Tuple[bytes, ...] = (
    b"x = 1 + 2;",
    b"y = 3 + 4;",
    b"z = 5 * 6;",
    b"a = 7 - 8;",
    b"b = 9 / 3;",
    b"if (x > 1) return x;",
    b"if (y > 2) return y;",
    b"if (z > 3) return z;",
    b"for (i = 0; i < 4; i++) sum += i;",
    b"while (n > 0) n -= 1;",
    b"def f(a, b) { return a + b; }",
    b"def g(a, b) { return a * b; }",
    b"print(x);",
    b"print(y);",
    b"print(z);",
    b"int x = 1;",
    b"int y = 2;",
    b"int z = 3;",
    b"x += 1;",
    b"y += 2;",
    b"z += 3;",
    b"return 0;",
    b"return 1;",
    b"return x;",
    b"return y;",
    b"if (a == b) x = 1;",
    b"if (a != b) x = 0;",
    b"arr[i] = 1;",
    b"arr[i] = 2;",
    b"arr[j] = 3;",
    b"sum = sum + 1;",
    b"sum = sum + 2;",
    b"sum = sum + 3;",
    b"x = 10;",
    b"y = 20;",
    b"z = 30;",
    b"f(x, y);",
    b"g(x, z);",
    b"h(y, z);",
    b"return a + b + 1;",
)


def _v21_exp_e(device: torch.device) -> Dict[str, object]:
    """Exp E：微型真实风格 math/code 原始字节流的 MDL 团块涌现预览（衔接 Stage 3）。"""
    dim = 64
    pipe = _v21_pipeline(V21_E_CORPUS, dim, sem_amp=48, diff_step=4)
    synth = pipe["synth"]
    coords = synth["coords"].to(device)
    states: List[str] = synth["states"]  # type: ignore[assignment]
    top = [
        {
            "support_size": int(c["support_size"]),
            "feature_count": int(c["feature_count"]),
            "span_total": int(c["span_total"]),
            "gain_bytes": int(c["gain_bytes"]),
            "gain_edges": int(c["gain_edges"]),
            "extent_sample": list(c["extent"][:6]),  # type: ignore[arg-type]
            "intent_sample": list(c["intent"][:4]),  # type: ignore[arg-type]
        }
        for c in synth["accepted_cliques"][:10]  # type: ignore[index]
    ]
    order = sorted(
        range(len(states)),
        key=lambda i: hashlib.blake2b(states[i].encode("utf-8"), digest_size=8).hexdigest(),
    )
    cut = int(0.7 * len(order))
    tr = torch.as_tensor(order[:cut], dtype=torch.int64, device=device)
    te = torch.as_tensor(order[cut:], dtype=torch.int64, device=device)
    forest = ResidualBitPlaneForest(dim)
    fit = forest.fit_residual(coords[tr], coords[tr].to(torch.float32), tol=1.0, max_rounds=6)
    pred, hit = forest.forward(coords[te], quantize_v=False)
    err = coords[te].to(torch.float32) - pred
    rel = float(err.norm().item() / max(float(coords[te].to(torch.float32).norm().item()), 1e-9))
    started = time.time()
    for _ in range(5):
        forest.forward(coords[te], quantize_v=False)
    per_query_ms = 1000.0 * (time.time() - started) / max(5 * int(te.numel()), 1)
    return {
        "corpus_lines": len(V21_E_CORPUS),
        "dim": dim,
        "states": len(states),
        "features": len(pipe["soft"]["features"]),  # type: ignore[index]
        "cliques_total": len(synth["cliques"]),  # type: ignore[index]
        "cliques_accepted": len(synth["accepted_cliques"]),  # type: ignore[index]
        "cliques_assigned": len(synth["clique_axes"]),  # type: ignore[index]
        "max_l0": int(synth["max_l0_sparsity"]),
        "l0_bound": int(synth["l0_bound"]),
        "sparsity_ok": bool(synth["sparsity_ok"]),
        "top_cliques": top,
        "forest": {
            "trees": int(fit["num_trees"]),
            "tree_split_dims": fit["tree_split_dims"],
            "train_states": int(cut),
            "heldout_states": int(te.numel()),
            "heldout_rel_error": rel,
            "hit_rate": float(hit.to(torch.float32).mean().item()),
            "per_query_ms": round(per_query_ms, 4),
        },
        "pass": bool(bool(synth["sparsity_ok"]) and len(synth["accepted_cliques"]) > 0),
    }


def _exp_4(device: torch.device) -> Dict[str, object]:
    """v2.1 四支柱五项定量验证总入口（A 森林 / B 半格 / C 零碰撞 / D 端到端 / E 预览）。"""
    started = time.time()
    exp_a = _v21_exp_a(device)
    exp_b = _v21_exp_b(device)
    exp_c = _v21_exp_c(device)
    exp_d = _v21_exp_d(device)
    exp_d.update(_v21_exp_d_tail(exp_d, device))
    exp_d.pop("coords", None)
    exp_d.pop("graph", None)
    exp_e = _v21_exp_e(device)
    verdict = {
        "a1_forest_beats_ball": bool(exp_a["a1"]["pass"]),
        "a2_multiple_inheritance": bool(exp_a["a2"]["pass"]),
        "b_all_laws": bool(all(exp_b["verdict"].values())),
        "c_zero_collision_and_forgetting": bool(exp_c["pass"]),
        "d_end_to_end": bool(
            exp_d["d1"]["pass"] and exp_d["d2"]["pass"] and exp_d["d3"]["pass"] and exp_d["d4"]["pass"]
        ),
        "e_preview": bool(exp_e["pass"]),
    }
    verdict["all_pass"] = bool(all(verdict.values()))
    return {
        "exp_a": exp_a,
        "exp_b": exp_b,
        "exp_c": exp_c,
        "exp_d": exp_d,
        "exp_e": exp_e,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }


# ----------------------------------------------------------------------------
# Stage 5（v2.2）：环面相干波包 + 反向扩散结晶 —— W1..W4
# ----------------------------------------------------------------------------
def _v22_rel(target: torch.Tensor, pred: torch.Tensor) -> float:
    """相对 Frobenius 场误差 ‖target − pred‖ / ‖target‖。"""
    err = target.to(torch.float64) - pred.to(torch.float64)
    return float(err.norm().item() / max(float(target.to(torch.float64).norm().item()), 1e-9))


def _v22_zero_frac(tensor: torch.Tensor, dims: Sequence[int]) -> float:
    """指定维度切片上严格等于 0.0 的比例（噪声维参数清零率）。"""
    if tensor.numel() == 0 or len(dims) == 0:
        return 0.0
    idx = torch.as_tensor([int(d) for d in dims], dtype=torch.int64, device=tensor.device)
    sliced = tensor.index_select(-1, idx)
    return float((sliced == 0.0).to(torch.float64).mean().item())


def _v22_spec_field(u: torch.Tensor) -> Dict[str, torch.Tensor]:
    """W1 合成的三组正交方向宏观场：wave(e0) / oblique(e1) / xor(e2)。"""
    h = u.to(torch.float64)
    wave = 40.0 * torch.cos(2.0 * math.pi * h[:, 0] / 256.0) + 30.0 * torch.sin(
        2.0 * math.pi * 2.0 * h[:, 1] / 256.0
    )
    oblique = 50.0 * torch.exp(-12.0 * torch.sin(math.pi * (h[:, 2] - h[:, 3]) / 256.0) ** 2)
    sign4 = torch.where(h[:, 4] >= 0.0, torch.ones_like(h[:, 4]), -torch.ones_like(h[:, 4]))
    sign5 = torch.where(h[:, 5] >= 0.0, torch.ones_like(h[:, 5]), -torch.ones_like(h[:, 5]))
    xor = 45.0 * sign4 * sign5
    dim = int(u.shape[1])
    v = torch.zeros((int(u.shape[0]), dim), dtype=torch.float64, device=u.device)
    v[:, 0] = wave
    v[:, 1] = oblique
    v[:, 2] = xor
    return {"v": v, "wave": wave, "oblique": oblique, "xor": xor}


def _v22_exp_w1(device: torch.device, dim: int = 64) -> Dict[str, object]:
    """W1：全光谱硬核综合场三方正面 PK（扩散波包 / 无扩散消融 / 位平面森林）。"""
    gen = torch.Generator().manual_seed(2026)
    grid = [-112, -80, -48, -16, 16, 48, 80, 112]
    n_total = 1024
    picks = torch.randperm(8 ** 6, generator=gen)[:n_total]
    digits = torch.zeros((n_total, 6), dtype=torch.int64)
    rest = picks.clone()
    for pos in range(5, -1, -1):
        digits[:, pos] = rest % 8
        rest = rest // 8
    grid_t = torch.as_tensor(grid, dtype=torch.int64)
    causal = grid_t[digits].to(torch.int8)
    noise = torch.randint(-128, 128, (n_total, dim - 6), generator=gen, dtype=torch.int32).to(
        torch.int8
    )
    u_all = torch.cat([causal, noise], dim=1).to(device)
    field = _v22_spec_field(u_all)
    v_all = field["v"].to(device)
    u_train, u_test = u_all[:512], u_all[512:]
    v_train, v_test = v_all[:512], v_all[512:]
    comp_test = {
        "wave": field["wave"][512:].to(device),
        "oblique": field["oblique"][512:].to(device),
        "xor": field["xor"][512:].to(device),
    }
    noise_dims = list(range(6, dim))

    def component_rel(name: str, pred: torch.Tensor) -> float:
        col = {"wave": 0, "oblique": 1, "xor": 2}[name]
        return float(
            (comp_test[name] - pred[:, col]).norm().item()
            / max(float(comp_test[name].norm().item()), 1e-9)
        )

    def wavepacket_row(layer: TorusWavepacketLayer, audit: Dict[str, object], wall: float) -> Dict[str, object]:
        pred = layer.forward(u_test)
        err = v_test - pred
        return {
            "train_rel_err": float(audit["final_clean_rel_err"]),
            "heldout_total_rel_err": _v22_rel(v_test, pred),
            "heldout_wave_rel_err": component_rel("wave", pred),
            "heldout_oblique_rel_err": component_rel("oblique", pred),
            "heldout_xor_rel_err": component_rel("xor", pred),
            "heldout_max_abs_err": float(err.abs().max().item()),
            "packets": int(len(layer)),
            "localized_packets": int(layer._bounded_support_mask(1e-3).sum().item()),
            "focused_packets": int((layer.packet_kappa_total() > 1e-3).sum().item()),
            "noise_omega_zero_frac": _v22_zero_frac(layer.omega, noise_dims),
            "noise_a_zero_frac": _v22_zero_frac(layer.oblique_a, noise_dims),
            "noise_kappa_zero_frac": _v22_zero_frac(layer.kappa_axis, noise_dims),
            "wall_seconds": wall,
        }

    started = time.time()
    trainer_diff = DiffusionWavepacketTrainer(
        dim=dim,
        device=str(device),
        max_packets=24,
        sigma_schedule=(40.0, 20.0, 10.0, 4.0, 0.0),
        seed=0,
    )
    layer_diff, audit_diff = trainer_diff.fit(u_train, v_train)
    diff_row = wavepacket_row(layer_diff, audit_diff, round(time.time() - started, 3))

    started = time.time()
    trainer_flat = DiffusionWavepacketTrainer(
        dim=dim,
        device=str(device),
        max_packets=24,
        sigma_schedule=(0.0,),
        seed=0,
    )
    layer_flat, audit_flat = trainer_flat.fit(u_train, v_train)
    flat_row = wavepacket_row(layer_flat, audit_flat, round(time.time() - started, 3))

    started = time.time()
    forest = ResidualBitPlaneForest(dim, max_trees=24)
    forest_audit = forest.fit_residual(
        u_train, v_train, tol=1e-2, max_rounds=24, max_tree_depth=4, min_gain_ratio=0.05
    )
    pred_forest, hit_forest = forest.forward(u_test, quantize_v=False)
    forest_row = {
        "train_rel_err": float(forest_audit["relative_error"]),
        "heldout_total_rel_err": _v22_rel(v_test, pred_forest),
        "heldout_wave_rel_err": component_rel("wave", pred_forest),
        "heldout_oblique_rel_err": component_rel("oblique", pred_forest),
        "heldout_xor_rel_err": component_rel("xor", pred_forest),
        "heldout_max_abs_err": float((v_test - pred_forest).abs().max().item()),
        "trees": int(forest_audit["num_trees"]),
        "tree_split_dims": forest_audit["tree_split_dims"],
        "tree_depths": forest_audit["tree_depths"],
        "hit_rate": float(hit_forest.to(torch.float32).mean().item()),
        "wall_seconds": round(time.time() - started, 3),
    }

    verdict = {
        "diffused_total_below_020": diff_row["heldout_total_rel_err"] < 0.20,
        "diffused_half_of_forest": diff_row["heldout_total_rel_err"]
        < 0.5 * forest_row["heldout_total_rel_err"],
        "diffused_beats_forest_oblique": diff_row["heldout_oblique_rel_err"]
        < 0.5 * forest_row["heldout_oblique_rel_err"],
        "diffused_beats_forest_xor": diff_row["heldout_xor_rel_err"]
        < 0.5 * forest_row["heldout_xor_rel_err"],
        "noise_zero_frac_ok": diff_row["noise_omega_zero_frac"] >= 0.95
        and diff_row["noise_a_zero_frac"] >= 0.95,
    }
    return {
        "dim": dim,
        "train_samples": int(u_train.shape[0]),
        "heldout_samples": int(u_test.shape[0]),
        "wavepacket_diffused": diff_row,
        "wavepacket_no_diffusion": flat_row,
        "bitplane_forest": forest_row,
        "diffusion_ablation_delta": float(
            flat_row["heldout_total_rel_err"] - diff_row["heldout_total_rel_err"]
        ),
        "verdict": verdict,
        "pass": bool(all(verdict.values())),
        "layer": layer_diff,
        "u_train": u_train,
        "v_train": v_train,
        "u_test": u_test,
        "v_test": v_test,
    }


def _v22_torus_l2(u_q: torch.Tensor, u_ref: torch.Tensor) -> torch.Tensor:
    """环面欧氏距离矩阵 [Nq, Nr]（float64，模 256 最短差）。"""
    d = (
        u_q.to(torch.int16)[:, None, :] - u_ref.to(torch.int16)[None, :, :] + 128
    ) % 256 - 128
    return torch.sqrt((d.to(torch.float64) ** 2).sum(dim=-1))


def _v22_exp_w2(device: torch.device, dim: int = 32) -> Dict[str, object]:
    """W2：波粒统一（宏观波零振铃 + 微观靶心吃住尖刺 + 局域粒子远场严格真空）。"""
    gen = torch.Generator().manual_seed(31415)
    n_causal = 4
    n_macro = 256

    def sample_points(count: int, ref: Optional[torch.Tensor] = None) -> torch.Tensor:
        chunks: List[torch.Tensor] = []
        taken = 0
        while taken < count:
            batch = torch.cat(
                [
                    torch.randint(-120, 121, (64, n_causal), generator=gen, dtype=torch.int32),
                    torch.randint(
                        -128, 128, (64, dim - n_causal), generator=gen, dtype=torch.int32
                    ),
                ],
                dim=1,
            ).to(torch.int8)
            if ref is not None:
                dmin = _v22_torus_l2(batch, ref).min(dim=1).values
                batch = batch[dmin >= 48.0]
            if int(batch.shape[0]) > 0:
                chunks.append(batch)
                taken += int(batch.shape[0])
        return torch.cat(chunks, dim=0)[:count]

    macro_base = sample_points(n_macro)
    specials: List[torch.Tensor] = []
    for _ in range(200000):
        if len(specials) >= 6:
            break
        cand = sample_points(1)
        if float(_v22_torus_l2(cand, macro_base).min().item()) < 48.0:
            continue
        if specials and float(_v22_torus_l2(cand, torch.cat(specials, 0)).min().item()) < 48.0:
            continue
        specials.append(cand)
    special = torch.cat(specials, 0)  # [6, dim]

    def macro_field(u: torch.Tensor) -> torch.Tensor:
        h = u.to(torch.float64)
        v = torch.zeros((int(u.shape[0]), dim), dtype=torch.float64)
        v[:, 0] = 36.0 * torch.cos(2.0 * math.pi * h[:, 0] / 256.0)
        v[:, 1] = 36.0 * torch.sin(2.0 * math.pi * (h[:, 1] - h[:, 2]) / 256.0)
        return v

    spike = torch.zeros_like(macro_field(special))
    for k in range(int(special.shape[0])):
        spike[k, 10 + k] = 64.0
    v_special = macro_field(special) + spike

    u_train = torch.cat([macro_base, special], dim=0).to(device)
    v_train = torch.cat([macro_field(macro_base), v_special], dim=0).to(device)

    macro_heldout = sample_points(n_macro, ref=special)
    vacuum_probe = sample_points(n_macro, ref=special)

    trainer = DiffusionWavepacketTrainer(
        dim=dim,
        device=str(device),
        max_packets=20,
        sigma_schedule=(32.0, 12.0, 4.0, 0.0),
        eta_final=0.05,
        seed=0,
    )
    started = time.time()
    layer, audit = trainer.fit(u_train, v_train)
    wall = round(time.time() - started, 3)

    u_macro_t = macro_heldout.to(device)
    u_special_t = special.to(device)
    u_vac_t = vacuum_probe.to(device)
    v_macro_t = macro_field(macro_heldout).to(device)
    pred_macro = layer.forward(u_macro_t)
    pred_special = layer.forward(u_special_t)
    q_macro = layer.forward(u_macro_t, quantize_step=True)
    q_special = layer.forward(u_special_t, quantize_step=True)
    localized = layer.localized_forward(u_vac_t)
    localized_count = int(layer._bounded_support_mask(1e-3).sum().item())
    verdict = {
        "macro_below_008": _v22_rel(v_macro_t, pred_macro) < 0.08,
        "special_below_005": _v22_rel(v_special.to(device), pred_special) < 0.05,
        "localized_at_least_6": localized_count >= 6,
        "vacuum_strictly_zero": float(localized.abs().max().item()) == 0.0,
        "macro_int8_below_012": _v22_rel(v_macro_t, q_macro) < 0.12,
        "special_int8_below_008": _v22_rel(v_special.to(device), q_special) < 0.08,
    }
    return {
        "dim": dim,
        "train_samples": int(u_train.shape[0]),
        "packets": int(len(layer)),
        "localized_packet_count": localized_count,
        "focused_packet_count": int((layer.packet_kappa_total() > 1e-3).sum().item()),
        "macro_heldout_rel_err": _v22_rel(v_macro_t, pred_macro),
        "special_rel_err": _v22_rel(v_special.to(device), pred_special),
        "macro_heldout_rel_err_int8": _v22_rel(v_macro_t, q_macro),
        "special_rel_err_int8": _v22_rel(v_special.to(device), q_special),
        "localized_vacuum_max_abs": float(localized.abs().max().item()),
        "train_rel_err": float(audit["final_clean_rel_err"]),
        "wall_seconds": wall,
        "verdict": verdict,
        "pass": bool(all(verdict.values())),
    }


def _v22_exp_w3(device: torch.device, w1: Dict[str, object]) -> Dict[str, object]:
    """W3：数学铁律（环面绕圈零误差 / 乱序复制零漂移 / 等效稠密关系矩阵 A 恒等式）。"""
    layer: TorusWavepacketLayer = w1["layer"]  # type: ignore[assignment]
    dim = int(w1["dim"])
    gen = torch.Generator().manual_seed(9)

    h = torch.randint(-120, 121, (128, dim), generator=gen, dtype=torch.int32).to(torch.int8).to(device)
    z = torch.randint(-2, 3, (128, dim), generator=gen, dtype=torch.int32).to(device)
    h_wrap = (h.to(torch.int32) + 256 * z).to(torch.float64)
    wrap_err = float((layer.forward(h) - layer.forward(h_wrap)).abs().max().item())

    small_dim = 16
    g2 = torch.Generator().manual_seed(77)
    u0 = torch.randint(-120, 121, (64, small_dim), generator=g2, dtype=torch.int32).to(torch.int8)
    v0 = torch.zeros((64, small_dim), dtype=torch.float64)
    v0[:, 0] = 32.0 * torch.cos(2.0 * math.pi * u0[:, 0].to(torch.float64) / 256.0)
    v0[:, 1] = u0[:, 1].to(torch.float64) * 0.25
    order0 = torch.randperm(64, generator=g2)
    u_base, v_base = u0[order0].to(device), v0[order0].to(device)
    counts = torch.randint(50, 101, (16,), generator=g2)
    extra_u = [u_base[i : i + 1].repeat(int(counts[i]), 1) for i in range(16)]
    extra_v = [v_base[i : i + 1].repeat(int(counts[i]), 1) for i in range(16)]
    u_dup = torch.cat([u_base] + extra_u, dim=0)
    v_dup = torch.cat([v_base] + extra_v, dim=0)
    shuffle = torch.randperm(int(u_dup.shape[0]), generator=g2)

    def fit_small(u_in: torch.Tensor, v_in: torch.Tensor) -> TorusWavepacketLayer:
        trainer = DiffusionWavepacketTrainer(
            dim=small_dim,
            device=str(device),
            max_packets=10,
            sigma_schedule=(8.0, 2.0, 0.0),
            seed=7,
        )
        fitted, _audit = trainer.fit(u_in, v_in)
        return fitted

    layer_a = fit_small(u_base, v_base)
    layer_b = fit_small(u_dup[shuffle], v_dup[shuffle])
    probe = (
        torch.randint(-120, 121, (128, small_dim), generator=g2, dtype=torch.int32)
        .to(torch.int8)
        .to(device)
    )
    perm_err = float((layer_a.forward(probe) - layer_b.forward(probe)).abs().max().item())
    shapes_ok = all(
        pa.shape == pb.shape for pa, pb in zip(layer_a._params(), layer_b._params())
    )
    param_err = (
        max(
            float((pa - pb).abs().max().item())
            for pa, pb in zip(layer_a._params(), layer_b._params())
        )
        if shapes_ok
        else float("inf")
    )

    u_u, v_u = canonicalize_unique_samples(w1["u_train"], w1["v_train"])  # type: ignore[arg-type]
    u_test: torch.Tensor = w1["u_test"]  # type: ignore[assignment]
    a_test = layer.effective_coupling(u_test)
    identity_err = float((a_test @ v_u - layer.forward(u_test)).abs().max().item())
    a_train = layer.effective_coupling(u_u)
    eq_band = u_u[:, 2] == u_u[:, 3]
    dist = _v22_torus_l2(u_u, u_u)
    nu = int(u_u.shape[0])
    eye = torch.eye(nu, dtype=torch.bool, device=u_u.device)
    far_same = (eq_band[:, None] & eq_band[None, :]) & (dist > 100.0) & (~eye)
    mixed = eq_band[:, None] & ~eq_band[None, :]
    mean_far_same = float(a_train[far_same].mean().item()) if bool(far_same.any()) else 0.0
    mean_diff = float(a_train[mixed].mean().item()) if bool(mixed.any()) else 0.0
    verdict = {
        "wrap_zero_error": wrap_err < 1e-11,
        "perm_dup_zero_drift": perm_err < 1e-12 and param_err < 1e-12,
        "effective_coupling_identity": identity_err < 1e-11,
        "far_same_more_coupled": mean_far_same > mean_diff,
    }
    return {
        "wrap_max_abs_err": wrap_err,
        "wrap_probes": 128,
        "perm_dup_max_abs_diff": perm_err,
        "perm_dup_param_max_abs_diff": param_err,
        "perm_dup_rows": int(u_dup.shape[0]),
        "identity_err": identity_err,
        "mean_A_far_same": mean_far_same,
        "mean_A_diff": mean_diff,
        "far_same_pairs": int(far_same.sum().item()),
        "mixed_pairs": int(mixed.sum().item()),
        "verdict": verdict,
        "pass": bool(all(verdict.values())),
    }


V22_SYM_VAL: Dict[int, int] = {0: -96, 1: -64, 2: -32, 3: 32, 4: 64, 5: 96}
V22_HELDOUT_SEQUENCES: Tuple[Tuple[int, int, int], ...] = (
    (0, 4, 4),
    (1, 5, 5),
    (0, 2, 3),
    (1, 2, 3),
    (0, 3, 5),
    (1, 4, 2),
    (0, 5, 2),
    (1, 3, 4),
)


def _v22_task_label(m: int, a: int, b: int) -> int:
    """Y = (1 if A == B else 0) ^ M。"""
    return int(((1 if int(a) == int(b) else 0) ^ int(m)))


def _v22_sequence_pairs(
    sequences: Sequence[Tuple[int, int, int]], dim: int = 16
) -> Tuple[torch.Tensor, torch.Tensor]:
    """把 24 条训练轨迹展开成去重前的 (u, v) 样本对（v = 环面目标位移）。"""

    def vec(items: Sequence[Tuple[int, int]]) -> torch.Tensor:
        t = torch.zeros(dim, dtype=torch.int8)
        for idx, val in items:
            t[int(idx)] = int(val)
        return t

    zero = torch.zeros(dim, dtype=torch.int8)
    u_rows: List[torch.Tensor] = []
    v_rows: List[torch.Tensor] = []
    for m, a, b in sequences:
        mv, av, bv = V22_SYM_VAL[int(m)], V22_SYM_VAL[int(a)], V22_SYM_VAL[int(b)]
        s0 = vec([(0, mv)])
        stage1 = vec([(1, mv), (4, 48)])
        s1 = vec([(0, av), (1, mv), (4, 48)])
        stage2 = vec([(1, mv), (2, av), (4, 96)])
        s2 = vec([(0, bv), (1, mv), (2, av), (4, 96)])
        y = _v22_task_label(m, a, b)
        out_state = vec([(3, -64 if y == 0 else 64), (4, -96)])
        transitions = (
            (zero, zero),  # 初始 <listen> 不动点
            (s0, stage1),
            (s1, stage2),
            (s2, out_state),
            (stage1, stage1),  # 阶段 1 <listen> 不动点（v ≡ 0，停顿拍零漂移）
            (stage2, stage2),  # 阶段 2 <listen> 不动点（v ≡ 0，停顿拍零漂移）
            (out_state, zero),  # 发射后归零复位
        )
        for u_row, t_row in transitions:
            u_rows.append(u_row)
            v_rows.append(torus_diff(t_row, u_row).to(torch.float64))
    return torch.stack(u_rows, dim=0), torch.stack(v_rows, dim=0)


V22_MACHINE_RADIUS: float = 40.0


def _v22_state(items: Sequence[Tuple[int, int]], dim: int = 16) -> torch.Tensor:
    """把 `[(dim, int8 值), ...]` 展开成 int8 环面状态向量（任务数据构造唯一入口）。"""
    t = torch.zeros(dim, dtype=torch.int8)
    for idx, val in items:
        t[int(idx)] = int(val)
    return t


def _v22_listen_states(dim: int = 16) -> List[torch.Tensor]:
    """全部 `<listen>` 不动点靶心（阶段 0 / 阶段 1(2 颗) / 阶段 2(8 颗)）。"""
    states: List[torch.Tensor] = [torch.zeros(dim, dtype=torch.int8)]
    for m in (0, 1):
        states.append(_v22_state([(1, V22_SYM_VAL[int(m)]), (4, 48)], dim))
    for m in (0, 1):
        for a in (2, 3, 4, 5):
            states.append(
                _v22_state(
                    [(1, V22_SYM_VAL[int(m)]), (2, V22_SYM_VAL[int(a)]), (4, 96)], dim
                )
            )
    return states


def _v22_output_states(dim: int = 16) -> List[torch.Tensor]:
    """全部 `<output>` 靶心（h[3] 的符号即输出位 y ∈ {0, 1}）。"""
    return [
        _v22_state([(3, -64 if y == 0 else 64), (4, -96)], dim) for y in (0, 1)
    ]


def _v22_pin_table(dim: int = 16, radius: float = 0.5 * V22_MACHINE_RADIUS) -> PinTable:
    """把任务的全部 listen / output 靶心注册成一张**通用几何引脚表**。

    引擎侧完全不含任务语义：引脚只提供坐标、类型、符号与靶心半径，触发律仍是 v2.0 的
    「全局 Top-1 最近邻 ∧ ‖δ‖₂ ≤ radius」，每拍至多 1 次外部 IO。
    """
    table = PinTable(dim)
    table.add_many(_v22_listen_states(dim), PinSpec.PIN_LISTEN, radius=radius)
    table.add_many(
        _v22_output_states(dim), PinSpec.PIN_OUTPUT, symbols=(0, 1), radius=radius
    )
    return table


def _v22_pulse_table(dim: int = 16) -> torch.Tensor:
    """6 个符号的 1 拍瞬态位移表（任务数据：符号 → dim 0 上的 ±32/64/96）。"""
    table = torch.zeros((len(V22_SYM_VAL), dim), dtype=torch.int8)
    for sym, val in V22_SYM_VAL.items():
        table[int(sym), 0] = int(val)
    return table


def _v22_machine(
    field, dim: int = 16, device: torch.device = torch.device("cpu")
) -> PenroseV2Machine:
    """装配一台真 `PenroseV2Machine`：可插拔波包底座 + 通用引脚表 + 符号脉冲表。"""
    machine = PenroseV2Machine(
        dim=dim,
        radius=V22_MACHINE_RADIUS,
        device=str(device),
        rx_capacity=8,
        tx_capacity=8,
        num_symbols=len(V22_SYM_VAL),
    )
    machine.set_pulse_table(_v22_pulse_table(dim))
    machine.set_pin_table(_v22_pin_table(dim))
    machine.attach_base_field(field)
    return machine


def _v22_run_episode(
    machine: PenroseV2Machine,
    seq: Sequence[int],
    max_ticks: int = 32,
) -> Dict[str, object]:
    """真引擎闭环单回合：整机复位 → 灌入整条符号流 → 推进到 WFI。

    停顿拍由引擎的 `stall_after=[1]` 在第 1 个符号之后插入（空 stdin 的 `<listen>`
    不动点拍），同时统计全部 `IDLE_WFI` 拍的位移漂移（应严格为 0）。
    """
    result = machine.run_episode(list(seq), max_ticks=max_ticks, stall_after=[1])
    idle_drifts: List[float] = []
    for info in result["trace"]:
        if info["bus_state"] == BusState.IDLE_WFI.value:
            idle_drifts.append(
                float(
                    torus_diff(
                        torch.tensor(info["h_next"], dtype=torch.int8),
                        torch.tensor(info["h_prev"], dtype=torch.int8),
                    )
                    .to(torch.float32)
                    .norm()
                    .item()
                )
            )
    stall_drifts = [float(rec["drift"]) for rec in result["stall_records"]]
    return {
        "emitted": [int(x) for x in result["emitted"]],
        "final_h": [int(x) for x in result["final_h"]],
        "ticks": int(result["ticks"]),
        "stall_beats": len(stall_drifts),
        "idle_beats": len(idle_drifts),
        "max_stall_drift": max(stall_drifts + [0.0]),
        "max_idle_drift": max(idle_drifts + [0.0]),
        "bus_state": str(machine.bus.state.value),
    }


class _V22StepAdapter:
    """把旧的「纯 step_fn(h) → Δh」闭包包装成 v2.2 向量场后端协议（仅供存档探针复用）。"""

    def __init__(self, step_fn) -> None:
        self._step_fn = step_fn

    def field_step(self, h: torch.Tensor, quantize_v: bool = True):
        row = h if h.dim() == 1 else h[0]
        delta = self._step_fn(row).detach().to(torch.float32).reshape(1, -1)
        return delta, torch.ones((1,), dtype=torch.bool, device=delta.device)


def _v22_closed_loop(
    step_fn,
    seq: Tuple[int, int, int],
    dim: int = 16,
    device: torch.device = torch.device("cpu"),
    max_ticks: int = 32,
    insert_stall: bool = True,
) -> Dict[str, object]:
    """兼容薄封装：把任意 `step_fn` 当可插拔后端喂给真 `PenroseV2Machine`。

    保留此入口只为让 `workspace/experiment_log/v2_stage5/` 下的历史探针仍可复现；
    W4 主路径已改为直接装配 `PenroseV2Machine` + 通用引脚表（零硬编码）。
    """
    machine = _v22_machine(_V22StepAdapter(step_fn), dim=dim, device=device)
    res = _v22_run_episode(machine, tuple(int(x) for x in seq), max_ticks=max_ticks)
    return {
        "emitted": res["emitted"],
        "final_h": res["final_h"],
        "max_stall_drift": float(res["max_stall_drift"]) if insert_stall else 0.0,
        "stall_samples": int(res["stall_beats"]),
        "ticks": int(res["ticks"]),
        "pin_trace": [],
    }


def _v22_exp_w4(
    device: torch.device, dim: int = 16, max_ticks: int = 32
) -> Dict[str, object]:
    """W4：真 stdin → WavepacketMPU → stdout 多尺度时序闭环（零样本切分 + 同步森林对照）。"""
    all_seqs = [(m, a, b) for m in (0, 1) for a in (2, 3, 4, 5) for b in (2, 3, 4, 5)]
    held = [tuple(int(v) for v in s) for s in V22_HELDOUT_SEQUENCES]
    train_seqs = [s for s in all_seqs if s not in held]
    u_pairs, v_pairs = _v22_sequence_pairs(train_seqs, dim=dim)

    started = time.time()
    trainer = DiffusionWavepacketTrainer(
        dim=dim,
        device=str(device),
        max_packets=24,
        sigma_schedule=(16.0, 8.0, 4.0, 0.0),
        eta_final=0.05,
        seed=0,
    )
    layer, audit = trainer.fit(u_pairs.to(device), v_pairs.to(device))
    wavepacket_wall = round(time.time() - started, 3)

    def packet_geometry() -> List[Dict[str, object]]:
        """只读审计（不参与任何训练/判决）：每颗波包的支撑热力学。

        用来一眼分辨模型到底长出了「门控 ∧ 相等带 × 载波」的三元统一波包，
        还是退化成了死记单个 (h₀,h₂) 坐标的针：三元组的特征是同一颗包里
        同时出现 κ_axis（层门控）+ oblique（相等带 a=e_i±e_j）+ ω（载波维）。
        """
        rows: List[Dict[str, object]] = []
        for idx in range(len(layer)):
            om = layer.omega[idx]
            ks = layer.kappa_axis[idx]
            ob = layer.oblique_a[idx]
            kb = layer.kappa_obl[idx]
            rows.append(
                {
                    "omega": [
                        [int(d), float(om[d])] for d in range(dim) if abs(float(om[d])) > 0.5
                    ],
                    "kappa_axis": [
                        [int(d), round(float(ks[d]), 3)] for d in range(dim) if float(ks[d]) > 1e-3
                    ],
                    "oblique": [
                        [
                            [int(d), float(ob[r][d])]
                            for d in range(dim)
                            if abs(float(ob[r][d])) > 0.5
                        ]
                        for r in range(int(ob.shape[0]))
                        if float(kb[r]) > 1e-3
                    ],
                    "kappa_obl": [
                        round(float(kb[r]), 3)
                        for r in range(int(kb.shape[0]))
                        if float(kb[r]) > 1e-3
                    ],
                    "center": [
                        [int(d), round(float(layer.centers[idx][d]), 2)]
                        for d in range(dim)
                        if abs(float(layer.centers[idx][d])) > 1e-6
                    ],
                    "geometric_gate": bool(layer.geometric_gate[idx])
                    if int(layer.geometric_gate.numel()) == len(layer)
                    else False,
                }
            )
        return rows

    def heldout_s2_audit() -> List[Dict[str, object]]:
        """只读审计：8 条 heldout 序列在**唯一可能没见过的状态 s2** 上的逐维预测 vs 目标。

        s2 是整条闭环轨迹里唯一会随 (m,a,b) 变化的 u（其余 zero/s0/s1/stage1/stage2 的
        同类状态都在训练集里出现过），因此 s2 处的逐维误差直接指出第一次跳轨发生在哪一维。
        """
        rows: List[Dict[str, object]] = []
        for m, a, b in held:
            s2 = torch.zeros(dim, dtype=torch.int8)
            s2[0] = V22_SYM_VAL[int(b)]
            s2[1] = V22_SYM_VAL[int(m)]
            s2[2] = V22_SYM_VAL[int(a)]
            s2[4] = 96
            y = _v22_task_label(int(m), int(a), int(b))
            tgt = torch.zeros(dim, dtype=torch.int8)
            tgt[3] = -64 if y == 0 else 64
            tgt[4] = -96
            want = torus_diff(tgt, s2).to(torch.float64)
            got = layer.forward(s2.unsqueeze(0).to(device))[0].detach().to("cpu")
            rows.append(
                {
                    "sequence": [int(m), int(a), int(b)],
                    "target": [int(x) for x in want.tolist()],
                    "pred": [round(float(x), 3) for x in got.tolist()],
                    "abs_err": [round(float(x), 3) for x in (got - want).abs().tolist()],
                }
            )
        return rows

    machine = _v22_machine(layer, dim=dim, device=device)

    started = time.time()
    forest = ResidualBitPlaneForest(dim, max_trees=32)
    forest_audit = forest.fit_residual(
        u_pairs, v_pairs, tol=1e-2, max_rounds=32, max_tree_depth=5, min_gain_ratio=0.05
    )
    forest_wall = round(time.time() - started, 3)
    forest_machine = _v22_machine(forest, dim=dim, device=torch.device("cpu"))

    def run_all(target, seqs: Sequence[Tuple[int, int, int]]):
        correct = 0
        drifts: List[float] = []
        idle_drifts: List[float] = []
        records: List[Dict[str, object]] = []
        for seq in seqs:
            res = _v22_run_episode(target, seq, max_ticks=max_ticks)
            want = _v22_task_label(*seq)
            ok = res["emitted"] == [want]
            correct += int(ok)
            drifts.append(float(res["max_stall_drift"]))
            idle_drifts.append(float(res["max_idle_drift"]))
            records.append(
                {
                    "sequence": [int(v) for v in seq],
                    "expected": int(want),
                    "emitted": res["emitted"],
                    "correct": bool(ok),
                    "final_h": res["final_h"],
                    "ticks": int(res["ticks"]),
                    "stall_beats": int(res["stall_beats"]),
                    "idle_beats": int(res["idle_beats"]),
                    "max_stall_drift": float(res["max_stall_drift"]),
                    "max_idle_drift": float(res["max_idle_drift"]),
                }
            )
        return (
            correct,
            (max(drifts) if drifts else 0.0),
            (max(idle_drifts) if idle_drifts else 0.0),
            records,
        )

    wp_train_ok, wp_train_drift, wp_train_idle, wp_train_records = run_all(machine, train_seqs)
    wp_held_ok, wp_held_drift, wp_held_idle, wp_held_records = run_all(machine, held)
    forest_train_ok, forest_train_drift, _, forest_train_records = run_all(
        forest_machine, train_seqs
    )
    forest_held_ok, forest_held_drift, _, forest_held_records = run_all(
        forest_machine, held
    )

    max_stall = max(wp_train_drift, wp_held_drift)
    max_idle = max(wp_train_idle, wp_held_idle)
    verdict = {
        "train_closed_loop_perfect": wp_train_ok == len(train_seqs),
        "heldout_at_least_7_of_8": wp_held_ok >= 7,
        "stall_drift_zero": max_stall == 0.0,
        "idle_drift_zero": max_idle == 0.0,
    }
    return {
        "dim": dim,
        "engine": {
            "route": "PenroseV2Machine.run_episode (通用引脚表 + field_step 后端协议)",
            "machine_radius": float(V22_MACHINE_RADIUS),
            "pins_listen": len(_v22_listen_states(dim)),
            "pins_output": len(_v22_output_states(dim)),
            "pulse_symbols": int(_v22_pulse_table(dim).shape[0]),
            "stall_after": [1],
            "hardcoded_dims_removed": True,
        },
        "train_sequences": len(train_seqs),
        "heldout_sequences": len(held),
        "pairs_rows": int(u_pairs.shape[0]),
        "unique_pairs": int(audit["unique_samples"]),
        "packets": int(len(layer)),
        "train_rel_err": float(audit["final_clean_rel_err"]),
        "wavepacket_wall_seconds": wavepacket_wall,
        "wavepacket_train_accuracy": float(wp_train_ok / max(len(train_seqs), 1)),
        "wavepacket_heldout_accuracy": float(wp_held_ok / max(len(held), 1)),
        "wavepacket_train_correct": int(wp_train_ok),
        "wavepacket_heldout_correct": int(wp_held_ok),
        "max_stall_drift": float(max_stall),
        "max_idle_drift": float(max_idle),
        "heldout_records": wp_held_records,
        "train_records": wp_train_records,
        "packet_geometry": packet_geometry(),
        "heldout_s2_audit": heldout_s2_audit(),
        # 退火阶段台账（只读透传）：每阶段长了多少颗、清洁残差、VarPro 的 best_loss。
        # 万一仍有残余问题，一眼就能定位是哪一阶段塞进了哪颗包（Round-8 新增）。
        "stage_history": audit["stages"],
        "layer_summary": audit["layer"],
        "bitplane_forest": {
            "trees": int(forest_audit["num_trees"]),
            "tree_split_dims": forest_audit["tree_split_dims"],
            "tree_depths": forest_audit["tree_depths"],
            "train_rel_err": float(forest_audit["relative_error"]),
            "train_accuracy": float(forest_train_ok / max(len(train_seqs), 1)),
            "heldout_accuracy": float(forest_held_ok / max(len(held), 1)),
            "heldout_correct": int(forest_held_ok),
            "max_stall_drift": float(max(forest_train_drift, forest_held_drift)),
            "heldout_records": forest_held_records,
            "wall_seconds": forest_wall,
        },
        "verdict": verdict,
        "pass": bool(all(verdict.values())),
    }


def _exp_5(device: torch.device) -> Dict[str, object]:
    """v2.2 支柱 5 总入口：W1 三方 PK / W2 波粒统一 / W3 数学铁律 / W4 时序闭环。"""
    started = time.time()
    w1 = _v22_exp_w1(device)
    w2 = _v22_exp_w2(device)
    w3 = _v22_exp_w3(device, w1)
    w4 = _v22_exp_w4(device)
    verdict = {
        "w1_wavepacket_beats_forest": bool(w1["pass"]),
        "w2_wave_particle_unification": bool(all(w2["verdict"].values())),
        "w3_algebraic_laws": bool(w3["pass"]),
        "w4_closed_loop_sequence": bool(w4["pass"]),
    }
    verdict["all_pass"] = bool(all(verdict.values()))
    for panel in (w1, w2, w3, w4):
        for key in ("layer", "u_train", "v_train", "u_test", "v_test", "comp_test"):
            panel.pop(key, None)
    return {
        "w1": w1,
        "w2": w2,
        "w3": w3,
        "w4": w4,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }


def _e6_machine_contract(
    device: torch.device, layer: TorusWavepacketLayer, dim: int = 16
) -> Dict[str, object]:
    """E1：统一引擎硬件契约（真机闭环 / TX 满背压 / 真空自愈 / 整机存盘逐 bit 一致）。"""
    out_dir = os.path.join(REPORT_ROOT, "v2_stage6")
    os.makedirs(out_dir, exist_ok=True)
    machine = _v22_machine(layer, dim=dim, device=device)
    probes_seqs = [(0, 2, 2), (1, 4, 3), (0, 4, 2), (1, 3, 3), (0, 3, 2), (1, 2, 2)]

    closed_ok = 0
    max_idle = 0.0
    for seq in probes_seqs:
        res = _v22_run_episode(machine, seq)
        closed_ok += int(res["emitted"] == [_v22_task_label(*seq)])
        max_idle = max(max_idle, float(res["max_idle_drift"]))

    # ---- TX 满背压：h 必须冻结、已入队符号不许丢
    bp = _v22_machine(layer, dim=dim, device=device)
    bp.bus = StdioBus(rx_capacity=8, tx_capacity=1)
    bp.reset_hidden()
    bp.h = _v22_output_states(dim)[0].to(device).clone()
    bp.bus.push_tx(0)
    frozen_before = bp.h.clone()
    stall_info = bp.tick()
    backpressure_ok = (
        stall_info["bus_state"] == BusState.STALLED_TX_FULL.value
        and bool(torch.equal(bp.h, frozen_before))
        and bp.bus.tx_len == 1
        and bp.bus.drain_tx() == [0]
    )

    # ---- 真空自愈：必须用「严格有界支撑」的粒态后端（纯载波 κ≡0 是全局场，按定义处处非真空）
    particle = TorusWavepacketLayer(dim, num_oblique=2, eta=0.05, device=str(device))
    particle.append_packet(
        center=torch.zeros(dim, dtype=torch.float64),
        omega=torch.zeros(dim, dtype=torch.float64),
        kappa_axis=torch.full((dim,), 30.0, dtype=torch.float64),
        oblique_a=torch.zeros((2, dim), dtype=torch.float64),
        kappa_obl=torch.zeros((2,), dtype=torch.float64),
        geometric_gate=True,
    )
    particle.solve_closed_form(
        torch.zeros((1, dim), dtype=torch.int8, device=device),
        torch.full((1, dim), 7.0, dtype=torch.float64, device=device),
        eta=0.05,
    )
    vacuum = _v22_machine(particle, dim=dim, device=device)
    far = torch.full((dim,), 127, dtype=torch.int8, device=device)
    far[4] = 31  # 远离 {0, 48, 96, −96} 阶段锚点，也远离原点粒态
    vacuum.reset_hidden()
    vacuum.h = far.clone()
    vac_info = vacuum.tick()
    vacuum_ok = bool(vac_info["vacuum_reset"]) and bool(
        torch.equal(vacuum.h, torch.zeros(dim, dtype=torch.int8, device=device))
    )
    # 反向对照（只读信息，不入判决）：含纯载波的全局场在同一远点必然 has_hit=True
    global_hit = bool(layer.field_step(far.unsqueeze(0))[1][0].item())

    # ---- 整机存盘：逐 bit 还原
    ckpt = os.path.join(out_dir, "machine_e1.pt")
    machine.save_checkpoint(ckpt)
    reloaded = PenroseV2Machine.load_checkpoint(ckpt, device=str(device))
    save_emits = [reloaded.run_episode(list(s))["emitted"] for s in probes_seqs]
    replay_emits = [machine.run_episode(list(s))["emitted"] for s in probes_seqs]
    ref = layer.ref_u if layer.ref_u is not None else layer.centers
    delta_field = 0.0
    if reloaded.base_field is not None and int(ref.shape[0]) > 0:
        before = layer.forward(ref.to(device)).detach()
        after = reloaded.base_field.forward(ref.to(device)).detach()
        delta_field = float((before - after).abs().max().item())
    dtypes = {str(machine.h.dtype).replace("torch.", "")}
    for info in machine.run_episode([0, 2, 3])["trace"]:
        dtypes.add("int8" if isinstance(info["h_next"][0], int) else "non-int")
    verdict = {
        "machine_closed_loop_perfect": closed_ok == len(probes_seqs),
        "idle_drift_zero": max_idle == 0.0,
        "tx_backpressure_freezes_state": bool(backpressure_ok),
        "vacuum_self_heal": bool(vacuum_ok),
        "checkpoint_bit_exact": bool(save_emits == replay_emits and delta_field == 0.0),
        "hidden_state_int8": dtypes == {"int8"},
    }
    return {
        "closed_loop_correct": int(closed_ok),
        "closed_loop_sequences": len(probes_seqs),
        "max_idle_drift": float(max_idle),
        "backpressure_state": stall_info["bus_state"],
        "vacuum_state": vac_info["bus_state"],
        "global_field_has_hit_at_far": bool(global_hit),
        "checkpoint_field_delta": float(delta_field),
        "checkpoint_emits_match": bool(save_emits == replay_emits),
        "verdict": verdict,
        "pass": bool(all(verdict.values())),
    }


def _e6_pair_groups(dim: int = 16):
    """把 W4 的 24 条训练轨迹按 (m, a) 切成三个互不重叠的知识簇（合并代数测试用）。"""
    all_seqs = [(m, a, b) for m in (0, 1) for a in (2, 3, 4, 5) for b in (2, 3, 4, 5)]
    g1 = [s for s in all_seqs if s[0] == 0 and s[1] in (2, 3)]
    g2 = [s for s in all_seqs if s[0] == 0 and s[1] in (4, 5)]
    g3 = [s for s in all_seqs if s[0] == 1]
    return [(_v22_sequence_pairs(g, dim)) for g in (g1, g2, g3)]


def _e6_fit(
    group, device: torch.device, dim: int = 16, max_packets: int = 24
) -> TorusWavepacketLayer:
    u_pairs, v_pairs = group
    trainer = DiffusionWavepacketTrainer(
        dim=dim,
        device=str(device),
        max_packets=int(max_packets),
        sigma_schedule=(8.0, 0.0),
        eta_final=0.05,
        seed=0,
    )
    layer, _audit = trainer.fit(u_pairs.to(device), v_pairs.to(device))
    return layer


def _e6_ledger_covers(layer: TorusWavepacketLayer, u: torch.Tensor) -> bool:
    """增量后训练账本是否逐坐标覆盖旧域的全部唯一样本（「零遗忘」的结构性证据）。"""
    if layer.ref_u is None or int(layer.ref_u.shape[0]) == 0:
        return False
    have = {
        layer.ref_u[i].detach().cpu().numpy().tobytes()
        for i in range(int(layer.ref_u.shape[0]))
    }
    need = {u[i].detach().cpu().numpy().tobytes() for i in range(int(u.shape[0]))}
    return bool(need <= have)


def _e6_merge_algebra(device: torch.device, dim: int = 16) -> Dict[str, object]:
    """E2：波包层无序合并的交换/结合/幂等三律 + 增量幂等/零遗忘 + 真矛盾报警。"""
    groups = _e6_pair_groups(dim)
    layer_a = _e6_fit(groups[0], device, dim)
    layer_b = _e6_fit(groups[1], device, dim)
    layer_c = _e6_fit(groups[2], device, dim)
    u_all, v_all = canonicalize_unique_samples(
        torch.cat([g[0] for g in groups], dim=0),
        torch.cat([g[1] for g in groups], dim=0),
    )
    probes = u_all.to(device)
    scale = max(1.0, float(v_all.abs().max().item()))

    def fwd(layer: TorusWavepacketLayer, x: torch.Tensor) -> torch.Tensor:
        return layer.forward(x).detach()

    ab, diag_ab = merge_wavepacket_layers([layer_a, layer_b])
    ba, _diag_ba = merge_wavepacket_layers([layer_b, layer_a])
    comm = float((fwd(ab, probes) - fwd(ba, probes)).abs().max().item())
    aa, _diag_aa = merge_wavepacket_layers([layer_a, layer_a])
    idem = float((fwd(aa, probes) - fwd(layer_a, probes)).abs().max().item())
    # 幂等律分两层判据：原子集合逐几何签名相等（严格），以及场值在 float64 法方程舍入内一致。
    # 合并会把原子按几何签名**重排**列序，故两次求解是两个列置换等价的法方程，残差只剩
    # 条件数放大的 float64 舍入（实测 5.9e-10 / |v|~1e2 ⇒ 相对 5e-12），不可能逐 bit 相同。
    atom_set_equal = bool(
        {_packet_key(layer_a, i) for i in range(len(layer_a))}
        == {_packet_key(aa, i) for i in range(len(aa))}
    )
    left, _dl = merge_wavepacket_layers([ab, layer_c])
    right, _dr = merge_wavepacket_layers(
        [layer_a, merge_wavepacket_layers([layer_b, layer_c])[0]]
    )
    assoc = float((fwd(left, probes) - fwd(right, probes)).abs().max().item())
    merged_rel = float(
        (fwd(left, probes) - v_all.to(device)).norm().item() / max(float(v_all.norm()), 1e-9)
    )

    # ---- 增量：旧域零遗忘（账本结构性覆盖 + 场误差不劣化）+ 100× 重复喂入严格幂等
    u_old = groups[0][0].to(device)
    v_old = groups[0][1].to(device)
    u_new = groups[1][0].to(device)
    v_new = groups[1][1].to(device)
    base_err = float((fwd(layer_a, u_old) - v_old).abs().max().item())
    grow = DiffusionWavepacketTrainer(
        dim=dim,
        device=str(device),
        max_packets=48,
        sigma_schedule=(8.0, 0.0),
        eta_final=0.05,
        seed=0,
    )
    inc1, diag_inc = incremental_update(layer_a, u_new, v_new, trainer=grow, tol=1e-3)
    old_after = float((fwd(inc1, u_old) - v_old).abs().max().item())
    new_after = float((fwd(inc1, u_new) - v_new).abs().max().item())
    ledger_ok = _e6_ledger_covers(inc1, u_old)
    cur = inc1
    for _ in range(99):
        cur, _diag = incremental_update(cur, u_new, v_new)
    inc_drift = float((fwd(cur, probes) - fwd(inc1, probes)).abs().max().item())
    _conf, diag_conf = incremental_update(layer_a, u_old, v_old + 64.0)

    # ---- 增量生长分支（残差补原子）：空层 + 环面上精确可表示的谐波 ⇒ 必然长出原子
    empty = TorusWavepacketLayer(dim, num_oblique=2, eta=0.05, device=str(device))
    ramp_u = torch.zeros((16, dim), dtype=torch.int8, device=device)
    ramp_u[:, 0] = torch.linspace(-64.0, 56.0, 16, device=device).round().to(torch.int8)
    phase = 2.0 * math.pi * ramp_u[:, 0].to(torch.float64) / 256.0
    ramp_v = torch.zeros((16, dim), dtype=torch.float64, device=device)
    ramp_v[:, 0] = 30.0 * torch.sin(phase) + 20.0 * torch.cos(phase)
    grow_only = DiffusionWavepacketTrainer(
        dim=dim,
        device=str(device),
        max_packets=8,
        sigma_schedule=(0.0,),
        eta_final=0.05,
        seed=0,
    )
    grown_layer, diag_grow = incremental_update(
        empty, ramp_u, ramp_v, trainer=grow_only, tol=1e-3
    )
    grow_err = float((fwd(grown_layer, ramp_u) - ramp_v).abs().max().item())

    verdict = {
        "commutative": comm <= 1e-12 * scale,
        "idempotent": bool(atom_set_equal and idem <= 1e-9 * scale),
        "associative": assoc <= 1e-12 * scale,
        "incremental_100x_idempotent": inc_drift == 0.0,
        "incremental_zero_forgetting": bool(ledger_ok and old_after <= base_err + 1e-3),
        "incremental_new_domain_learned": bool(new_after <= base_err + 1e-3),
        "incremental_growth_branch": bool(
            int(diag_grow["grown_packets"]) >= 1 and grow_err <= 1e-2
        ),
        "conflict_detected": bool(diag_conf["conflict_detected"]),
    }
    return {
        "layers": 3,
        "packets": [int(len(layer_a)), int(len(layer_b)), int(len(layer_c))],
        "merged_packets": int(len(left)),
        "commutative_delta": comm,
        "idempotent_delta": idem,
        "idempotent_atom_set_equal": bool(atom_set_equal),
        "associative_delta": assoc,
        "merged_relative_error": merged_rel,
        "incremental_delta": inc_drift,
        "incremental_old_domain_err": old_after,
        "incremental_old_domain_baseline": base_err,
        "incremental_new_domain_err": new_after,
        "incremental_ledger_covers_old": bool(ledger_ok),
        "incremental_grown": int(diag_inc["grown_packets"]),
        "growth_branch": {
            "grown_packets": int(diag_grow["grown_packets"]),
            "relative_error": float(diag_grow["relative_error"]),
            "max_abs_err": grow_err,
        },
        "conflict_gap": float(diag_conf["max_conflict_gap"]),
        "merge_unique_constraints": int(diag_ab["unique_constraints"]),
        "verdict": verdict,
        "pass": bool(all(verdict.values())),
    }


def _e6_mixed_fixture(device: torch.device, dim: int = 16):
    """波粒混合层夹具：宏观波（1 颗直流 + 3 根轴向纯载波）+ 2 颗孤立特例靶心。

    宏观真值严格落在 κ≡0 纯载波张成内（常量 + 3 轴 cos/sin），孤立特例只用 ω≡0 的
    全维有界粒态吸收 —— 于是「擦掉特例 = 回归宏观背景」有唯一定义，且与 η 真空截断
    的距离判据（κ·d² ≥ 32）一起保证特例粒子对宏观格点、以及两颗特例彼此严格零泄漏。
    """
    eta = 0.05
    axes = (0, 1, 2)
    coeff = {0: (0.5, 0.25), 1: (0.75, -0.5), 2: (1.0, 0.5)}
    base_level = 12.0
    zero = torch.zeros(dim, dtype=torch.float64, device=device)
    zero_obl = torch.zeros((2, dim), dtype=torch.float64, device=device)
    zero_kobl = torch.zeros((2,), dtype=torch.float64, device=device)
    particle_kappa = torch.full((dim,), 64.0, dtype=torch.float64, device=device)

    def _field(u: torch.Tensor) -> torch.Tensor:
        """宏观背景真值（常量 + 3 根轴向谐波，精确落在 κ≡0 纯载波张成内）。"""
        u64 = u.to(torch.float64)
        out = torch.full(
            (int(u64.shape[0]), dim), base_level, dtype=torch.float64, device=u64.device
        )
        for axis in axes:
            ang = 2.0 * math.pi * u64[:, axis] / 256.0
            a_cos, b_sin = coeff[axis]
            out[:, axis] = base_level + a_cos * torch.cos(ang) + b_sin * torch.sin(ang)
        return out

    def _build(specials: Sequence[torch.Tensor]) -> TorusWavepacketLayer:
        layer = TorusWavepacketLayer(dim, num_oblique=2, eta=eta, ridge=1e-9, device=str(device))
        layer.append_packet(
            center=zero.clone(),
            omega=zero.clone(),
            kappa_axis=zero.clone(),
            oblique_a=zero_obl.clone(),
            kappa_obl=zero_kobl.clone(),
        )
        for axis in axes:
            omega = zero.clone()
            omega[axis] = 1.0
            layer.append_packet(
                center=zero.clone(),
                omega=omega,
                kappa_axis=zero.clone(),
                oblique_a=zero_obl.clone(),
                kappa_obl=zero_kobl.clone(),
            )
        for center in specials:
            layer.append_packet(
                center=center.clone(),
                omega=zero.clone(),
                kappa_axis=particle_kappa.clone(),
                oblique_a=zero_obl.clone(),
                kappa_obl=zero_kobl.clone(),
            )
        return layer

    specials = [
        torch.full((dim,), -96.0, dtype=torch.float64, device=device),
        torch.full((dim,), 96.0, dtype=torch.float64, device=device),
    ]
    for center in specials:
        center[0] = 0.0
    spikes = torch.zeros((2, dim), dtype=torch.float64, device=device)
    spikes[0, 7] = 40.0
    spikes[1, 11] = -35.0
    sp_int = torch.stack([center.to(torch.int8) for center in specials], dim=0)

    grid = (-64.0, 0.0, 64.0)
    macro_rows: List[torch.Tensor] = []
    for v0 in grid:
        for v1 in grid:
            for v2 in grid:
                row = torch.zeros(dim, dtype=torch.int8, device=device)
                row[0], row[1], row[2] = int(v0), int(v1), int(v2)
                macro_rows.append(row)
    u_macro = torch.stack(macro_rows, dim=0)
    return {
        "build": _build,
        "field": _field,
        "specials": specials,
        "sp_int": sp_int,
        "u_macro": u_macro,
        "v_macro": _field(u_macro),
        "v_special": _field(sp_int) + spikes,
        "eta": eta,
        "dim": dim,
        "device": device,
    }


def _e6_unlearn(device: torch.device, dim: int = 16) -> Dict[str, object]:
    """E3：波粒混合层上的双模式精准擦除（凋亡孤立粒子 + 真空逆元零连带）。"""
    fx = _e6_mixed_fixture(device, dim)
    eta = float(fx["eta"])
    u_macro, v_macro = fx["u_macro"], fx["v_macro"]
    sp_int, v_special = fx["sp_int"], fx["v_special"]
    field = fx["field"]

    u_all = torch.cat([u_macro, sp_int], dim=0)
    v_all = torch.cat([v_macro, v_special], dim=0)
    layer = fx["build"](fx["specials"])
    layer.solve_closed_form(u_all, v_all, eta=eta)
    pre_err = float((layer.forward(u_all) - v_all).abs().max().item())

    # ---- 模式 1：exact_refit（有账本）⇒ 孤立粒子凋亡、尖刺回归纯宏观背景、其余 0 损伤
    refit, diag_refit = unlearn_wavepacket_samples(layer, sp_int[:1], mode="exact_refit")
    background_pred = float((refit.forward(sp_int[:1]) - field(sp_int[:1])).abs().max().item())
    other_special = float((refit.forward(sp_int[1:]) - v_special[1:]).abs().max().item())
    retained_err = float(diag_refit["max_retained_abs_err"])
    keep_u = torch.cat([u_macro, sp_int[1:]], dim=0)
    keep_v = torch.cat([v_macro, v_special[1:]], dim=0)
    ctrl = fx["build"](fx["specials"][1:])
    ctrl.solve_closed_form(keep_u, keep_v, eta=eta)
    query = torch.cat([u_macro, sp_int], dim=0)
    equiv = float((refit.forward(query) - ctrl.forward(query)).abs().max().item())

    # ---- 模式 2：剥离账本后 auto ⇒ vacuum_inverse（目标点精确归零、其余点严格 0 连带）
    stripped = refit.strip_training_ledger()
    inv, diag_inv = unlearn_wavepacket_samples(stripped, sp_int[1:], mode="auto")
    at_target = float(inv.forward(sp_int[1:]).abs().max().item())
    keep_probes = torch.cat([u_macro, sp_int[:1]], dim=0)
    collateral = float(
        (inv.forward(keep_probes) - stripped.forward(keep_probes)).abs().max().item()
    )
    far = torch.full((1, dim), 127, dtype=torch.int8, device=device)
    far_collateral = float((inv.forward(far) - stripped.forward(far)).abs().max().item())

    verdict = {
        "exact_refit_prunes_isolated_particle": int(diag_refit["pruned_packets"]) >= 1,
        "exact_refit_spike_returns_to_macro_background": background_pred <= 1e-6,
        "exact_refit_retained_untouched": retained_err <= 1e-6,
        "exact_refit_other_specialist_untouched": other_special <= 1e-6,
        "exact_refit_equivalent_to_never_seen": equiv <= 1e-9,
        "vacuum_inverse_auto_mode_after_strip": str(diag_inv["mode"]) == "vacuum_inverse",
        "vacuum_inverse_zero_at_target": at_target <= 1e-9,
        "vacuum_inverse_zero_collateral": bool(collateral == 0.0 and far_collateral == 0.0),
    }
    return {
        "macro_points": int(u_macro.shape[0]),
        "isolated_specials": int(sp_int.shape[0]),
        "packets_initial": int(len(layer)),
        "initial_max_abs_err": pre_err,
        "erase_coord": [int(x) for x in sp_int[0].tolist()],
        "erase_target_norm": float((v_special[0] - field(sp_int[:1])[0]).norm().item()),
        "exact_refit": {
            **diag_refit,
            "spike_residual_to_background": background_pred,
            "other_specialist_abs_err": other_special,
            "control_max_abs_delta": equiv,
        },
        "vacuum_inverse": {
            **diag_inv,
            "far_field_delta": collateral,
            "far_probe_delta": far_collateral,
        },
        "verdict": verdict,
        "pass": bool(all(verdict.values())),
    }


def _e6_semilattice_bugs(dim: int = 16) -> Dict[str, object]:
    """E4：v2.1 仿射半格三处实 Bug 的回归单测（冲突误删 / 跨树列序错位 / 跳位切分锁死高位）。"""
    # ---------------------------------------------------------------- Bug 1
    # 冲突行（e_0 上 +5 / −5）必须与 3 条**正交合法行**（e_1,e_2,e_3）并存：按规范列序反查
    # 后，正交合法行的残差严格为 0（旧测试直接用未重排的列序乘 `v_min_energy`，把 1/2/3
    # 张冠李戴成 3/2/1 ⇒ 假报 2.0）。
    n = 5
    u5 = torch.eye(n, dtype=torch.int8)
    w_rows = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    y_rows = torch.tensor(
        [[5.0, 5.0], [-5.0, -5.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
        dtype=torch.float64,
    )
    constraint, diag_c = canonicalize_constraint(u5, w_rows, y_rows)
    legal_coords = u5[1:4]
    legal_w = torch.eye(3, dtype=torch.float64)
    legal_pred = constraint.field_with_coords(legal_coords, legal_w)
    normal_gap = float((legal_pred - y_rows[2:]).abs().max().item())
    bug1_ok = int(diag_c["rows_conflict"]) == 2 and int(constraint.rank) >= 4 and normal_gap < 1e-12

    # ---------------------------------------------------------------- Bug 2
    # 跨树联合求交的最小二乘解不可能劣化 SSE（旧实现按 `u` 字节串反查列号，跨树叶子的
    # 代表坐标逐字节相同就互相覆盖 ⇒ 张冠李戴写回，err 15.5 → 51.0）。
    gen = torch.Generator().manual_seed(7)
    u_obs = torch.randint(-64, 65, (24, 8), generator=gen).to(torch.int8)
    y_obs = torch.zeros((24, 8), dtype=torch.float32)
    y_obs[:, :3] = 0.5 * u_obs[:, :3].to(torch.float32) + 12.0
    y_obs[:, 3:6] = -0.25 * u_obs[:, 3:6].to(torch.float32)
    y_obs[:, 6:] = 0.125 * u_obs[:, 6:].to(torch.float32)
    forest = ResidualBitPlaneForest(8, shifts=(0, 64, 128), max_trees=8)
    forest.fit_residual(
        u_obs, y_obs, tol=1e-3, max_rounds=8, max_tree_depth=3, min_gain_ratio=0.02
    )
    leaves_total = int(sum(len(t.leaves()) for t in forest.trees))
    coord_keys: List[bytes] = []
    for tree in forest.trees:
        for _path, node in tree.leaves():
            leaf = node["leaf"]
            for row in range(int(leaf.u.shape[0])):
                coord_keys.append(leaf.u[row].detach().cpu().numpy().tobytes())
    coord_collisions = int(len(coord_keys) - len(set(coord_keys)))
    pred_before, _hit_before = forest.forward(u_obs, quantize_v=False)
    mse_before = float(((pred_before - y_obs) ** 2).mean().item())
    diag_f = forest_affine_intersect(forest, u_obs, y_obs.to(torch.float64), assign=True)
    pred_after, _hit_after = forest.forward(u_obs, quantize_v=False)
    mse_after = float(((pred_after - y_obs) ** 2).mean().item())
    # 闭式解在 float64 求得、`v` 按 float32 写回叶子（推理口径），故重解后的 SSE 只可能在
    # 量化噪声量级上抖动（|v|~3e1、相对 1e-7 ⇒ MSE 相对抖动 ~1e-5），绝不允许真正恶化。
    mse_tol = 1e-5 * max(1.0, mse_before)
    bug2_ok = (
        leaves_total >= 2
        and coord_collisions >= 1
        and mse_after <= mse_before + mse_tol
    )

    # ---------------------------------------------------------------- Bug 3
    # 跳位切分：只切 bit5 ⇒ 高位 bit7/bit6 必须严格通配 `*`；同维再切 bit7 ⇒ 两位同时成为
    # 判别位（旧 `min(bit)` 只留 bit5，把先切的 bit7 静默丢弃）；中间未切的 bit6 仍通配。
    keep = torch.tensor([0x20], dtype=torch.int16)
    masked_value = int(mask_keep_bits(torch.tensor([[-96]], dtype=torch.int8), keep).item())
    single = BitPlaneLeaf(
        u_view=torch.tensor([[masked_value]], dtype=torch.int8),
        v=torch.zeros((1, 1), dtype=torch.float32),
        active_dims=(0,),
        split_bits={0: 5},
        shift=0,
    )
    single_w = float(single.masked_weights(torch.tensor([[-96]], dtype=torch.int8)).item())
    dual = BitPlaneLeaf(
        u_view=torch.tensor([[-96]], dtype=torch.int8),
        v=torch.zeros((1, 1), dtype=torch.float32),
        active_dims=(0,),
        split_masks={0: 0xA0},
        shift=0,
    )
    dual_keep = int(dual.keep_mask[0].item())
    dual_hit = float(dual.masked_weights(torch.tensor([[-96]], dtype=torch.int8)).item())
    dual_miss = float(dual.masked_weights(torch.tensor([[32]], dtype=torch.int8)).item())
    dual_mid = float(dual.masked_weights(torch.tensor([[-32]], dtype=torch.int8)).item())
    bug3_ok = (
        masked_value == 32
        and single_w > 0.99
        and dual_keep == 0xA0
        and dual_hit > 0.99
        and dual_miss == 0.0
        and dual_mid > 0.99
    )

    verdict = {
        "bug1_conflict_keeps_valid_rows": bool(bug1_ok),
        "bug2_cross_tree_writeback_aligned": bool(bug2_ok),
        "bug3_skip_bit_split_wildcards_high_bits": bool(bug3_ok),
    }
    return {
        "bug1": {
            "rank": int(constraint.rank),
            "rows_conflict": int(diag_c["rows_conflict"]),
            "legal_row_gap": normal_gap,
            "conflict_gap": float(diag_c["conflict_gap"]),
        },
        "bug2": {
            "trees": int(len(forest.trees)),
            "leaves": leaves_total,
            "coord_collisions": coord_collisions,
            "mse_before": mse_before,
            "mse_after": mse_after,
            "components": int(diag_f.get("components", 0)),
            "max_v_change": float(diag_f.get("max_v_change", 0.0)),
        },
        "bug3": {
            "masked_value": masked_value,
            "expected_masked_value": 32,
            "single_bit_weight": single_w,
            "dual_split_keep_mask": dual_keep,
            "dual_split_hit": dual_hit,
            "dual_split_high_bit_miss": dual_miss,
            "dual_split_mid_bit_wildcard": dual_mid,
        },
        "verdict": verdict,
        "pass": bool(all(verdict.values())),
    }


def _exp_6(device: torch.device) -> Dict[str, object]:
    """Stage 6：缺口 4（增量/合并/擦除/持久化）+ 缺口 5（统一闭环引擎）全套验收。"""
    started = time.time()
    dim = 16
    all_seqs = [(m, a, b) for m in (0, 1) for a in (2, 3, 4, 5) for b in (2, 3, 4, 5)]
    held = {tuple(int(v) for v in s) for s in V22_HELDOUT_SEQUENCES}
    train_seqs = [s for s in all_seqs if s not in held]
    u_tr, v_tr = _v22_sequence_pairs(train_seqs, dim)
    trainer = DiffusionWavepacketTrainer(
        dim=dim,
        device=str(device),
        max_packets=24,
        sigma_schedule=(16.0, 8.0, 4.0, 0.0),
        eta_final=0.05,
        seed=0,
    )
    base_layer, _audit = trainer.fit(u_tr.to(device), v_tr.to(device))

    e1 = _e6_machine_contract(device, base_layer, dim)
    e2 = _e6_merge_algebra(device, dim)
    e3 = _e6_unlearn(device, dim)
    e4 = _e6_semilattice_bugs(dim)
    verdict = {
        "e1_unified_engine_contract": bool(e1["pass"]),
        "e2_wavepacket_merge_algebra": bool(e2["pass"]),
        "e3_precise_unlearn": bool(e3["pass"]),
        "e4_semilattice_bugfix": bool(e4["pass"]),
    }
    verdict["all_pass"] = bool(all(verdict.values()))
    return {
        "e1": e1,
        "e2": e2,
        "e3": e3,
        "e4": e4,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }


def _sha256_of_self() -> str:
    import hashlib

    with open(os.path.abspath(__file__), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Penrose v2.0 三阶段远端验证入口")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = _device(args.device)
    started = time.time()
    if args.stage == 1:
        payload: Dict[str, object] = {
            "stage": 1,
            "exp_1a": _exp_1a(device),
            "exp_1b": _exp_1b(device),
        }
        payload["stage_pass"] = bool(
            payload["exp_1a"]["all_pass"]
            and payload["exp_1b"]["unlearn"]["pass"]
            and payload["exp_1b"]["verdict"]["schur_precondition_satisfied"]
        )
    elif args.stage == 2:
        payload = {"stage": 2, "exp_2": _exp_2(device)}
        baseline = [
            case
            for case in payload["exp_2"]["cases"]
            if case["name"] == "iid_uniform_sparse_noise"
        ]
        payload["stage_pass"] = bool(
            all(
                case["variants"]["multi_view_margin0"]["recall"] >= 0.95
                for case in baseline
            )
            and all(
                case["variants"]["multi_view_margin0"]["leaf_size_invariant_ok"]
                for case in payload["exp_2"]["cases"]
            )
        )
    elif args.stage == 3:
        payload = {"stage": 3, "exp_3": _exp_3(device)}
        verdict = payload["exp_3"].get("verdict", {})
        payload["stage_pass"] = bool(
            verdict.get("both_domains_real")
            and verdict.get("solo_beats_unigram")
            and verdict.get("schur_best_min_retention")
            and verdict.get("shortcut_pass")
        )
    elif args.stage == 4:
        payload = {"stage": 4, "exp_4": _exp_4(device)}
        payload["stage_pass"] = bool(payload["exp_4"]["verdict"].get("all_pass", False))
    elif args.stage == 5:
        payload = {"stage": 5, "exp_5": _exp_5(device)}
        payload["stage_pass"] = bool(payload["exp_5"]["verdict"].get("all_pass", False))
    else:
        payload = {"stage": 6, "exp_6": _exp_6(device)}
        payload["stage_pass"] = bool(payload["exp_6"]["verdict"].get("all_pass", False))

    payload["_meta"] = {
        "script": os.path.basename(__file__),
        "script_sha256": _sha256_of_self(),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "wall_seconds": round(time.time() - started, 3),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    out_dir = args.out_dir or os.path.join(REPORT_ROOT, f"v2_stage{args.stage}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "report.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print(
        json.dumps(
            {
                "stage": args.stage,
                "stage_pass": payload.get("stage_pass"),
                "device": str(device),
                "wall_seconds": payload["_meta"]["wall_seconds"],
                "report": out_path,
            },
            ensure_ascii=False,
        )
    )
    return 0 if payload.get("stage_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
