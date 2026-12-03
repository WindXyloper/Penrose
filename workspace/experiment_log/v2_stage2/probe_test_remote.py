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
    evaluate,
    field_relative_error,
    make_hadamard_pulses,
    merge_average,
    merge_direct_sum,
    merge_schur_modulated,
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


def _exp_1b(device: torch.device) -> Dict[str, object]:
    """多端合并三场景对比 + 零向量回收消融 + 逆元精确抹除。"""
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

    probes_a = torch.unique(coords[idx_a], dim=0)
    probes_b = torch.unique(coords[idx_b], dim=0)
    report: Dict[str, object] = {"dim": dim, "radius": radius, "scenarios": []}
    for scenario in ("consensus", "orthogonal", "opposite"):
        layer_a, layer_b = build(scenario)
        field_a, _ = layer_a.field_at(probes_a, radius)
        field_b, _ = layer_b.field_at(probes_b, radius)
        row: Dict[str, object] = {"scenario": scenario, "methods": {}}
        merged_direct = merge_direct_sum(layer_a, layer_b)
        merged_avg = merge_average(layer_a, layer_b)
        schur = merge_schur_modulated(
            layer_a, layer_b, probes_a, probes_b, radius, ridge_lambda=1e-2
        )
        merged_schur = schur["layer"]
        for name, layer in (
            ("direct_sum", merged_direct),
            ("average", merged_avg),
            ("schur_modulated", merged_schur),
        ):
            field_m_a, _ = layer.field_at(probes_a, radius)
            field_m_b, _ = layer.field_at(probes_b, radius)
            err_a = field_relative_error(field_m_a, field_a)
            err_b = field_relative_error(field_m_b, field_b)
            erased = layer.prune_zero_experts(tol=0.5, keep_pinned=False)
            field_p_a, _ = layer.field_at(probes_a, radius)
            field_p_b, _ = layer.field_at(probes_b, radius)
            row["methods"][name] = {
                "experts": len(layer) + erased,
                "err_vs_a": err_a,
                "err_vs_b": err_b,
                "pruned_experts": erased,
                "err_vs_a_after_prune": field_relative_error(field_p_a, field_a),
                "err_vs_b_after_prune": field_relative_error(field_p_b, field_b),
            }
        row["schur_diag"] = {
            "common_count": schur["common_count"],
            "residual_a": schur["residual_a"],
            "residual_b": schur["residual_b"],
            "saturation_rate": schur["saturation_rate"],
            "cond_number": schur["cond_number"],
            "p_shift_norm": schur["p_shift_norm"],
            "q_shift_norm": schur["q_shift_norm"],
        }
        row["best_method"] = min(
            row["methods"],
            key=lambda k: max(row["methods"][k]["err_vs_a"], row["methods"][k]["err_vs_b"]),
        )
        report["scenarios"].append(row)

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
    """环面旋转位平面索引压测：真值 = 被扰动源坐标是否仍被召回。"""
    report: Dict[str, object] = {"cases": []}
    for dim, count in ((256, 100_000), (2048, 50_000)):
        gen = torch.Generator().manual_seed(11)
        u = (
            torch.randint(-128, 128, (count, dim), generator=gen, dtype=torch.int32)
            .to(torch.int8)
            .to(device)
        )
        layer = ManifoldLayer.from_tensors(u)
        query_count = 32
        pick = torch.randperm(count, generator=gen)[:query_count].to(device)
        queries = u[pick].clone()
        dims = torch.randint(0, dim, (query_count, 8), generator=gen).to(device)
        noise = (
            torch.randint(-1, 2, (query_count, 8), generator=gen, dtype=torch.int32).to(device)
        )
        for row in range(query_count):
            changed = queries[row, dims[row]].to(torch.int32) + noise[row]
            queries[row, dims[row]] = changed.to(torch.int8)
        radius = 16.0

        hits_bf = 0
        bf_count = 8
        for row in range(bf_count):
            idx_bf, _, mask = layer.query_radius(queries[row], radius, max_k=1)
            if (
                idx_bf.numel()
                and bool(mask[0, 0])
                and int(idx_bf[0, 0].item()) == int(pick[row].item())
            ):
                hits_bf += 1

        row_case: Dict[str, object] = {
            "dim": dim,
            "experts": count,
            "queries": query_count,
            "radius": radius,
            "brute_force_source_is_top1_rate": hits_bf / bf_count,
            "views": {},
        }
        for views in ((0,), (0, 64, 128)):
            index = TorusBitPlaneIndex(bucket_size=256, shifts=views, device=str(device)).build(u)
            started = time.time()
            hits = 0
            blocks: List[float] = []
            candidates: List[float] = []
            for row in range(query_count):
                blocks_list, stats = index.query_candidates(queries[row], probe_bits_margin=0)
                found = False
                for block in blocks_list:
                    if bool((block == int(pick[row].item())).any()):
                        found = True
                        break
                hits += 1 if found else 0
                blocks.append(stats["leaf_blocks_read"])
                candidates.append(stats["candidate_count"])
            elapsed = time.time() - started
            row_case["views"]["+".join(str(v) for v in views)] = {
                "recall": hits / query_count,
                "avg_leaf_blocks_read": sum(blocks) / max(len(blocks), 1),
                "avg_candidates": sum(candidates) / max(len(candidates), 1),
                "query_ms": round(1000.0 * elapsed / query_count, 3),
            }
        report["cases"].append(row_case)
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
            payload["exp_1a"]["all_pass"] and payload["exp_1b"]["unlearn"]["pass"]
        )
    elif args.stage == 2:
        payload = {"stage": 2, "exp_2": _exp_2(device)}
        payload["stage_pass"] = all(
            case["views"]["0+64+128"]["recall"] >= 0.95 for case in payload["exp_2"]["cases"]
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
