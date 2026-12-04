#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 远端 A100 三阶段验证主入口
=======================================
  python test_remote.py --stage 1   数学原理闭环（冷启动弹性插拍 + 多端合并 + 可逆抹除）
  python test_remote.py --stage 2   环面旋转位平面索引压测（大 N 召回率 / 读页数）
  python test_remote.py --stage 3   真实语料双领域独立训练 + 舒尔补合并（需远端数据集）

本脚本只读取真实的模型输出并如实落盘，绝不注入任何合成状态或手工编造指标。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import torch

from penrose_v2 import (
    BusState,
    ManifoldLayer,
    PinSpec,
    PenroseV2Machine,
    TorusBitPlaneIndex,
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


def _exp_3(device: torch.device) -> Dict[str, object]:
    """阶段 3（真实语料双领域）——alpha 骨架尚未接入数据集流水线，如实标注未实现。"""
    data_dir = os.path.join("workspace", "datasets")
    present = sorted(os.listdir(data_dir)) if os.path.isdir(data_dir) else []
    return {
        "status": "not_implemented_in_alpha",
        "datasets_present": present,
        "reason": "阶段 3 需先完成阶段 1/2 全量验证并冻结 v2.0 训练闭环，再接入真实字节流。",
    }



def _sha256_of_self() -> str:
    import hashlib

    with open(os.path.abspath(__file__), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Penrose v2.0 三阶段远端验证入口")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2, 3])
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
    else:
        payload = {"stage": 3, "exp_3": _exp_3(device)}
        payload["stage_pass"] = False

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
