#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage-7 修法 1（v2.2.4 读拍口径 + 就绪 max 聚合 + int8 静止 hinge）验证探针
=============================================================================
只验证 `penrose_v2/sequence_trainer.py` 本轮改动，不重复跑无关子项：

    F1｜T1 回归           —— 6 种读序仍须 6/6、frames_ok=6、idle_wfi 零漂移、`wfi_exact`；
    F2｜T3 死锁点         —— 逐槽列出 `r_k` 在 `(dim0, dim1)` 的真实整数坐标，
                            定位「第一个未能回到就绪线」的槽（旧口径恒为 slot 0、`dim0 ≈ 46~58`）；
    F3｜B4 全语料对半劈裂 —— 32 条全训练后按 `m = slot0` 分组统计，
                            旧口径 `m=0` 半区 16/16 卡死 56 拍，本轮必须消失。

三项都以**真机闭环**（`run_episode` + 原生 `IDLE_WFI`）为准，`audit` 只作对账：
本轮的 `simulate_sequence` 已与 `run_episode` 同口径，二者数值应当一致（旧口径曾报 22/32 而真机 16/32）。

C 组（物理修法对照，`mode = c1 / c2 / c3`）
-------------------------------------------
    c1｜still 升温课程      —— 回退读拍/ready，保留 int8 死区 still，前 35% 连续段 0→10 线性升温；
    c2｜硬件总线复位初值    —— `step 0` 就把「忙态→就绪线」与「发射态→数据线 0」写进 ω≡0 常数波包，
                              配合**严格物理读拍**（无 `F(h)`）与恒定 `still=10`；
    c3｜复位初值 + 旧读拍    —— 与 c2 的单变量对照（只把读拍换回 v2.2.3 口径）。
每个变体都跑 T1（6 条）/ T3（3 条）/ B4 全语料（32 条）/ T2 合法组合切分（24 训练 + 8 held-out）。


用法（本地 CPU 冒烟）
---------------------
    python probe_stage7_fix1.py                        # 全量（1600+400 步）
    PENROSE_PROBE_FAST=1 python probe_stage7_fix1.py    # 60+20 步，仅验证管线连通
结果落盘：`workspace/experiment_log/v2_stage7_fix1/report.json`
"""

from __future__ import annotations

import json
import functools
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import torch

from penrose_v2.sequence_trainer import (
    BUS_DATA_DIM,
    BUS_READY_DIM,
    BUSY_LEVEL,
    STILL_DEAD_ZONE,
    SequenceWavepacketTrainer,
    _ste_round,
    build_sequence_pulse_table,
    circular_dist2,
    sequence_data_value,
    wrap_torus,
)
from tests.common import _device
from tests.stage7 import (
    S7_TRAINER_KWARGS,
    _s7_compose_split,
    _s7_episode,
    _s7_eval,
    _s7_machine,
    _s7_task_ambiguity,
    _s7_task_compose,
    _s7_task_order,
)

REPORT_DIR = os.path.join("workspace", "experiment_log", "v2_stage7_fix1")
PIN_RADIUS = 10.0


def _signed(values: Sequence[float]) -> List[int]:
    """环面坐标 `[0, 256)` → int8 有符号代表元。"""
    return [int(((int(round(float(v))) + 128) % 256) - 128) for v in values]


def _field_stats(field: torch.Tensor) -> Dict[str, float]:
    f = field.reshape(-1)
    step = torch.round(f)
    return {
        "f_norm": round(float((f * f).sum().sqrt().item()), 6),
        "step_max": float(step.abs().max().item()),
    }


def trace_sequence(
    trainer: SequenceWavepacketTrainer,
    layer: torch.nn.Module,
    inputs: Sequence[int],
    targets: Sequence[object],
    alphabet_size: int,
    read_with_field: bool = False,
) -> List[Dict[str, object]]:
    """与 `_rollout` 逐拍同口径（batch=1、int8 直通量化）的逐槽轨迹。

    `read_with_field` 必须与**被探测的训练口径**一致：True = v2.2.3 旧读拍
    （`s = h ⊕ round(F(h) + e(x_k))`），False = 严格物理读拍（`s = h ⊕ round(e(x_k))`）。
    """
    pulse = (
        build_sequence_pulse_table(int(alphabet_size), trainer.dim)
        .to(torch.int64)
        .to(trainer.device)
    )
    h = torch.zeros((1, trainer.dim), dtype=torch.float64, device=trainer.device)
    rows: List[Dict[str, object]] = []
    for k, x in enumerate(inputs):
        pulse_k = pulse[int(x)].to(torch.float64).unsqueeze(0)
        if read_with_field:
            s = wrap_torus(_ste_round(h + trainer._field(layer, h) + pulse_k))
        else:
            # 读拍：只在就绪态 + 纯硬件脉冲（不含 F(h)）
            s = wrap_torus(_ste_round(h + pulse_k))
        e = wrap_torus(_ste_round(s + trainer._field(layer, s)))
        e_next = wrap_torus(_ste_round(e + trainer._field(layer, e)))
        want = targets[k]
        emit = want is not None and int(want) >= 0  # type: ignore[arg-type]
        r = e_next if emit else e
        f_r = trainer._field(layer, r)
        s_signed, e_signed, r_signed = (
            _signed(s[0].tolist()),
            _signed(e[0].tolist()),
            _signed(r[0].tolist()),
        )
        rows.append(
            {
                "slot": int(k),
                "input": int(x),
                "emit": bool(emit),
                "want": None if want is None else int(want),  # type: ignore[arg-type]
                "s_bus": [s_signed[BUS_READY_DIM], s_signed[BUS_DATA_DIM]],
                "e_bus": [e_signed[BUS_READY_DIM], e_signed[BUS_DATA_DIM]],
                "r_bus": [r_signed[BUS_READY_DIM], r_signed[BUS_DATA_DIM]],
                "r_ready_ok": bool(
                    abs(r_signed[BUS_READY_DIM]) <= PIN_RADIUS
                    and abs(r_signed[BUS_DATA_DIM]) <= PIN_RADIUS
                ),
                "f_r": _field_stats(f_r),
            }
        )
        h = r
    return rows


def _first_deadlock_slot(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """定位第一条未能回到就绪线的槽（真机死锁点），以及其 `(dim0, dim1)` 残差。"""
    for row in rows:
        if not bool(row["r_ready_ok"]):
            return {"slot": int(row["slot"]), "r_bus": row["r_bus"], "input": row["input"]}
    return {"slot": None, "r_bus": [0, 0], "input": None}


def _trainer(
    device: torch.device,
    steps_continuous: int,
    steps_quantized: int,
    still_weight: float = -1.0,
) -> SequenceWavepacketTrainer:
    kwargs = dict(S7_TRAINER_KWARGS)
    kwargs.update(
        {
            "device": str(device),
            "steps_continuous": int(steps_continuous),
            "steps_quantized": int(steps_quantized),
            "log_every": max(1, int(steps_continuous) // 8),
            "verbose": True,
        }
    )
    if float(still_weight) >= 0.0:
        kwargs["still_weight"] = float(still_weight)
    still = os.environ.get("PENROSE_STILL_W")
    if still is not None:
        kwargs["still_weight"] = float(still)
    return SequenceWavepacketTrainer(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- #
# F1｜T1 回归
# ---------------------------------------------------------------------------- #
def run_f1(device: torch.device, sc: int, sq: int, use_old: bool = False) -> Dict[str, object]:
    task = _s7_task_order()
    mentor = _trainer(device, sc, sq, still_weight=0.0 if use_old else -1.0)
    if use_old:
        _apply_legacy_rollout(mentor)
    layer, audit = mentor.fit(
        list(task["rows"]),  # type: ignore[arg-type]
        alphabet_size=int(task["alphabet"]),  # type: ignore[arg-type]
    )
    machine = _s7_machine(layer, int(task["alphabet"]), task["out_syms"], device=device)  # type: ignore[arg-type]
    ev = _s7_eval(machine, task["rows"])  # type: ignore[arg-type]
    return {
        "task": task["name"],
        "audit_exact": audit["train_exact_sequences"],
        "audit_slot_accuracy": audit["train_slot_accuracy"],
        "max_ready_step_residual": audit["max_ready_step_residual"],
        "wfi_exact": audit["wfi_exact"],
        "loss_weights": audit["loss_weights"],
        "loss_tail": (audit["loss_history"] or [{}])[-1],
        "machine": {
            "exact": ev["exact"],
            "total": ev["total"],
            "frames_ok": ev["frames_ok"],
            "idle_wfi_zero_drift": ev["idle_wfi_zero_drift"],
            "records": ev["records"],
        },
        "wall_seconds": audit["wall_seconds"],
    }


# ---------------------------------------------------------------------------- #
# F2｜T3 死锁点定位
# ---------------------------------------------------------------------------- #
def run_f2(device: torch.device, sc: int, sq: int, use_old: bool = False) -> Dict[str, object]:
    task = _s7_task_ambiguity()
    rows = list(task["rows"])  # type: ignore[arg-type]
    mentor = _trainer(device, sc, sq, still_weight=0.0 if use_old else -1.0)
    if use_old:
        _apply_legacy_rollout(mentor)
    layer, audit = mentor.fit(rows, alphabet_size=int(task["alphabet"]))  # type: ignore[arg-type]
    machine = _s7_machine(layer, int(task["alphabet"]), task["out_syms"], device=device)  # type: ignore[arg-type]
    ev = _s7_eval(machine, rows)
    bare = [int(x) for x in task["bare"]]  # type: ignore[arg-type]
    base = _s7_episode(machine, bare, stall_after=[2])
    traces: Dict[str, object] = {}
    deadlocks: Dict[str, object] = {}
    for tag, row in (("ctx_a", rows[0]), ("ctx_b", rows[1]), ("bare", rows[2])):
        tr = trace_sequence(
            mentor, layer, row["inputs"], row["targets"], int(task["alphabet"])  # type: ignore[arg-type]
        )
        traces[tag] = tr
        deadlocks[tag] = _first_deadlock_slot(tr)
    return {
        "task": task["name"],
        "audit_exact": audit["train_exact_sequences"],
        "max_ready_step_residual": audit["max_ready_step_residual"],
        "wfi_exact": audit["wfi_exact"],
        "loss_tail": (audit["loss_history"] or [{}])[-1],
        "machine": {
            "exact": ev["exact"],
            "total": ev["total"],
            "frames_ok": ev["frames_ok"],
            "records": ev["records"],
        },
        "bare_stall": {
            "emitted": [int(x) for x in base["emitted"]],
            "legal": [int(x) for x in base["emitted"]] in ([0, 0], [1, 1]),
            "ticks": int(base["ticks"]),
            "max_stall_drift": float(base["max_stall_drift"]),
        },
        "deadlock_slot": deadlocks,
        "traces": traces,
        "wall_seconds": audit["wall_seconds"],
    }


# ---------------------------------------------------------------------------- #
# G 组：单变量隔离（T1 任务，只替换实例的 `_rollout`，源码零改动）
# ---------------------------------------------------------------------------- #
def _rollout_variant(
    trainer: SequenceWavepacketTrainer,
    layer: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    pulse: torch.Tensor,
    out_syms: torch.Tensor,
    quantize: bool,
    *,
    read_with_field: bool,
    ready_mode: str,
    still_warmup: Optional[List[float]] = None,
) -> tuple:
    """
    与源码 `_rollout` 逐行同构，但把争议变量显式参数化：

        read_with_field —— 读拍是否叠加 `F(h)`（True = v2.2.3 旧口径）；
        ready_mode      —— `legacy`（`Σ/(2·B·S)`，旧口径）/
                           `half_mean_plus_max`（`0.5·(mean + max)`，本轮口径）；
        still_warmup    —— `[峰值权重, 升温步数]`：按**被调用次数**（= 优化步数）线性
                           升温 `trainer.still_weight`，`None` 表示恒定（不走课程）。
    """
    if still_warmup is not None:
        peak, ramp = float(still_warmup[0]), float(still_warmup[1])
        idx = int(getattr(trainer, "_probe_step_counter", 0))
        trainer._probe_step_counter = idx + 1  # type: ignore[attr-defined]
        trainer.still_weight = peak * min(1.0, float(idx + 1) / max(1.0, ramp))
    step = _ste_round if quantize else (lambda t: t)
    dev = trainer.device
    num_symb = int(pulse.shape[0])
    batch = int(inputs.shape[0])
    slots = int(inputs.shape[1])
    data_levels = torch.zeros((num_symb,), dtype=torch.float64, device=dev)
    for sym in out_syms.tolist():
        data_levels[int(sym)] = float(sequence_data_value(int(sym)))
    pin_levels = data_levels[out_syms.to(torch.long)]
    h = torch.zeros((batch, trainer.dim), dtype=torch.float64, device=dev)
    zero = torch.zeros((), dtype=torch.float64, device=dev)
    acc: Dict[str, torch.Tensor] = {
        "pin": zero, "noemit": zero, "ready": zero, "ready_max": zero,
        "still": zero, "still_max": zero, "ready_step_max": zero,
    }
    n_pin = 0
    n_noemit = 0

    def still_hinge(field: torch.Tensor) -> torch.Tensor:
        excess = torch.clamp(field.abs() - STILL_DEAD_ZONE, min=0.0)
        return (excess * excess).sum(dim=-1)

    f0 = trainer._field(layer, h)
    acc["still"] = acc["still"] + still_hinge(f0).mean()
    acc["still_max"] = torch.maximum(acc["still_max"], (f0 * f0).sum(dim=-1).max())
    acc["ready_step_max"] = torch.maximum(acc["ready_step_max"], torch.round(f0).abs().max())
    for k in range(slots):
        pulse_k = pulse[inputs[:, k]].to(torch.float64)
        if read_with_field:
            f_h = trainer._field(layer, h)
            s = wrap_torus(step(h + f_h + pulse_k))
        else:
            s = wrap_torus(step(h + pulse_k))
        e = wrap_torus(step(s + trainer._field(layer, s)))
        emit = targets[:, k] >= 0
        r_emit = wrap_torus(step(e + trainer._field(layer, e)))
        r = torch.where(emit.unsqueeze(-1), r_emit, e)
        e0, e1 = e[:, BUS_READY_DIM], e[:, BUS_DATA_DIM]
        if bool(emit.any()):
            want = data_levels[targets[emit, k].clamp(min=0)]
            acc["pin"] = acc["pin"] + (
                circular_dist2(e0[emit]) + circular_dist2(e1[emit] - want)
            ).sum()
            n_pin += 2 * int(emit.sum().item())
        if bool((~emit).any()):
            idle0 = circular_dist2(e0[~emit])
            idle1 = e1[~emit]
            hinge = torch.zeros_like(idle0)
            for level in pin_levels:
                hinge = hinge + torch.clamp(
                    trainer.noemit_margin ** 2 - (idle0 + circular_dist2(idle1 - level)),
                    min=0.0,
                )
            acc["noemit"] = acc["noemit"] + hinge.sum()
            n_noemit += int((~emit).sum().item()) * int(pin_levels.numel())
        ready_gap = circular_dist2(r[:, BUS_READY_DIM]) + circular_dist2(r[:, BUS_DATA_DIM])
        acc["ready"] = acc["ready"] + ready_gap.sum()
        acc["ready_max"] = torch.maximum(acc["ready_max"], ready_gap.max())
        f_r = trainer._field(layer, r)
        acc["still"] = acc["still"] + still_hinge(f_r).mean()
        acc["still_max"] = torch.maximum(acc["still_max"], (f_r * f_r).sum(dim=-1).max())
        acc["ready_step_max"] = torch.maximum(
            acc["ready_step_max"], torch.round(f_r).abs().max()
        )
        h = r
    acc["pin"] = acc["pin"] / max(1, n_pin)
    acc["noemit"] = acc["noemit"] / max(1, n_noemit)
    if ready_mode == "legacy":
        acc["ready"] = acc["ready"] / max(1, 2 * batch * slots)
    else:
        acc["ready"] = 0.5 * (acc["ready"] / max(1, batch * slots) + acc["ready_max"])
    acc["still"] = acc["still"] / max(1, slots + 1)
    return h, acc


def _apply_legacy_rollout(mentor: SequenceWavepacketTrainer) -> None:
    """把实例的 `_rollout` 换成 v2.2.3 口径（读拍含 `F(h)`、`ready=Σ/(2·B·S)`）。"""
    mentor._rollout = functools.partial(
        _rollout_variant, mentor, read_with_field=True, ready_mode="legacy"
    )


def run_ab(device: torch.device, sc: int, sq: int) -> Dict[str, object]:
    """G 组：在 T1 任务上做单变量隔离（只替换实例的 `_rollout`，源码一字不改）。"""
    task = _s7_task_order()
    rows = list(task["rows"])  # type: ignore[arg-type]
    variants = (
        ("G0_old_all", True, "legacy", 0.0),
        ("G1_read_tick_only", False, "legacy", 0.0),
        ("G2_ready_scale_only", True, "half_mean_plus_max", 0.0),
        ("G3_still_only", True, "legacy", 10.0),
        ("G4_all_three", False, "half_mean_plus_max", 10.0),
    )
    out: Dict[str, object] = {}
    for name, read_with_field, ready_mode, still_w in variants:
        kwargs = dict(S7_TRAINER_KWARGS)
        kwargs.update(
            {
                "device": str(device),
                "steps_continuous": int(sc),
                "steps_quantized": int(sq),
                "log_every": max(1, int(sc) // 8),
                "verbose": True,
                "still_weight": float(still_w),
            }
        )
        mentor = SequenceWavepacketTrainer(**kwargs)  # type: ignore[arg-type]
        mentor._rollout = functools.partial(  # type: ignore[method-assign]
            _rollout_variant,
            mentor,
            read_with_field=bool(read_with_field),
            ready_mode=str(ready_mode),
        )
        layer, audit = mentor.fit(rows, alphabet_size=int(task["alphabet"]))  # type: ignore[arg-type]
        machine = _s7_machine(layer, int(task["alphabet"]), task["out_syms"], device=device)  # type: ignore[arg-type]
        ev = _s7_eval(machine, rows)
        out[name] = {
            "read_with_field": bool(read_with_field),
            "ready_mode": str(ready_mode),
            "still_weight": float(still_w),
            "audit_exact": audit["train_exact_sequences"],
            "audit_slot_accuracy": audit["train_slot_accuracy"],
            "max_ready_step_residual": audit["max_ready_step_residual"],
            "wfi_exact": audit["wfi_exact"],
            "loss_tail": (audit["loss_history"] or [{}])[-1],
            "machine": {
                "exact": ev["exact"],
                "total": ev["total"],
                "frames_ok": ev["frames_ok"],
                "idle_wfi_zero_drift": ev["idle_wfi_zero_drift"],
                "got": [rec["got"] for rec in ev["records"]],
                "ticks": [rec["ticks"] for rec in ev["records"]],
            },
            "wall_seconds": audit["wall_seconds"],
        }
        print(
            "  [G] {:22s} read_F={:d} ready={:20s} still={:5.1f} -> machine={}/{} got={}".format(
                name, int(bool(read_with_field)), str(ready_mode), float(still_w),
                ev["exact"], ev["total"], [rec["got"] for rec in ev["records"]],
            ),
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------- #
# F3｜B4 全语料（32 条）对半劈裂复检
# ---------------------------------------------------------------------------- #
def run_f3(device: torch.device, sc: int, sq: int, use_old: bool = False) -> Dict[str, object]:
    task = _s7_task_compose()
    rows = list(task["rows"])  # type: ignore[arg-type]
    train, held = _s7_compose_split(rows)
    mentor = _trainer(device, sc, sq, still_weight=0.0 if use_old else -1.0)
    if use_old:
        _apply_legacy_rollout(mentor)
    layer, audit = mentor.fit(rows, alphabet_size=int(task["alphabet"]))  # type: ignore[arg-type]
    machine = _s7_machine(layer, int(task["alphabet"]), task["out_syms"], device=device)  # type: ignore[arg-type]

    def group_stats(seqs: Sequence[Dict[str, object]]) -> Dict[str, object]:
        ev = _s7_eval(machine, seqs)
        return {
            "exact": ev["exact"],
            "total": ev["total"],
            "frames_ok": ev["frames_ok"],
            "ticks": sorted({int(rec["ticks"]) for rec in ev["records"]}),
            "failures": [
                {
                    "inputs": rec["inputs"],
                    "want": rec["want"],
                    "got": rec["got"],
                    "ticks": rec["ticks"],
                }
                for rec in ev["records"]
                if not rec["ok"]
            ][:8],
        }

    m0 = [r for r in rows if int(r["inputs"][0]) == 0]  # type: ignore[index]
    m1 = [r for r in rows if int(r["inputs"][0]) == 1]  # type: ignore[index]
    return {
        "task": task["name"],
        "num_rows": len(rows),
        "num_train_subset": len(train),
        "audit_exact": audit["train_exact_sequences"],
        "audit_slot_accuracy": audit["train_slot_accuracy"],
        "max_ready_step_residual": audit["max_ready_step_residual"],
        "wfi_exact": audit["wfi_exact"],
        "loss_tail": (audit["loss_history"] or [{}])[-1],
        "group_m0": group_stats(m0),
        "group_m1": group_stats(m1),
        "held_out_size": len(held),
        "wall_seconds": audit["wall_seconds"],
    }


def run_base(device: torch.device, sc: int, sq: int) -> Dict[str, object]:
    """诚实基线：**v2.2.3 训练口径**（读拍含 F(h)、ready=legacy、无 still）+ 本轮如实的 `simulate_sequence`。"""
    out: Dict[str, object] = {}
    for name, fn in (("F1_t1", run_f1), ("F2_t3", run_f2), ("F3_b4", run_f3)):
        out[name] = fn(device, sc, sq, use_old=True)
        print(f"  [base] {name} done", flush=True)
    return out

# ---------------------------------------------------------------------------- #
# C 组：物理修法对照（still 升温课程 / 硬件总线复位初值）
# ---------------------------------------------------------------------------- #
C_VARIANTS: Dict[str, Dict[str, object]] = {
    "C1_still_ramp": {
        "read_with_field": True,
        "ready_mode": "legacy",
        "still_peak": 10.0,
        "still_ramp_frac": 0.35,
        "bus_reset": False,
        "note": "回退读拍与 ready 聚合；保留 int8 死区 still，前 35% 连续段 0→10 线性升温",
    },
    "C2_bus_reset_strict": {
        "read_with_field": False,
        "ready_mode": "legacy",
        "still_peak": 10.0,
        "still_ramp_frac": 0.0,
        "bus_reset": True,
        "note": "硬件总线复位初值 + 严格物理读拍（无 F(h)）+ still=10 恒定",
    },
    "C3_bus_reset_legacy_read": {
        "read_with_field": True,
        "ready_mode": "legacy",
        "still_peak": 10.0,
        "still_ramp_frac": 0.0,
        "bus_reset": True,
        "note": "硬件总线复位初值 + v2.2.3 旧读拍（单变量对照：读拍是否仍需 F(h)）",
    },
}


MODE_TO_VARIANT: Dict[str, str] = {
    "c1": "C1_still_ramp",
    "c2": "C2_bus_reset_strict",
    "c3": "C3_bus_reset_legacy_read",
}


def _bus_reset_init(layer: torch.nn.Module, out_syms: Sequence[int]) -> Dict[str, List[float]]:
    """
    硬件总线复位初值（**零任务语义**，只读硬件常量 `BUSY_LEVEL` / `sequence_data_value`）：

      * 计算区 `ω ≡ 0` 常数波包 —— `dim0` 权重 = `-BUSY_LEVEL`（读出忙标志即归位到忙线 0）；
      * 归位区 `ω ≡ 0` 常数波包 —— `dim1` 权重 = `-level(y)`（发射态即归位到数据线 0）。

    为何这行初值是**精确**的（而不是近似）：`TorusWavepacketLayer.features` 的包络是
    `env = (max(exp(-q) - η, 0) / (1 - η))²`，在 η 真空外**严格为 0**。于是
    「就绪态 `dim0 = 0`」落在计算波包的 η 真空里（`exp(-4) = 0.018 < η`）⇒ `F ≡ 0`；
    「忙态 `dim0 = +64`」处包络恰为 1 ⇒ `Δ dim0 = -64` 精确回到就绪线；
    「发射态 `dim1 = level(y)`」处归位波包包络恰为 1 ⇒ `Δ dim1 = -level(y)` 精确归位，
    而 `dim1 = 0` 与任一电平的间距 ≥ 48 > 42.67（η 支撑半宽）⇒ 就绪态零串扰。

    这三行权重全部是**硬件总线常量**（UART 的忙线电平与数据线电平编码），不含任何符号频次、
    读写顺序或任务语义；训练中仍然完全自由（`weight_gate` 只钉死存在波包两行）。
    """
    omega_zero = layer.omega.abs().sum(dim=-1) == 0.0
    applied: Dict[str, List[float]] = {"compute_dim0": [], "emit_dim1": []}
    with torch.no_grad():
        for idx in range(int(layer.num_packets)):
            if not bool(omega_zero[idx]):
                continue
            center = layer.centers[idx]
            busy = float(center[BUS_READY_DIM])
            data = float(center[BUS_DATA_DIM])
            if abs(busy - float(BUSY_LEVEL)) < 1e-9 and abs(data) < 1e-9:
                layer.weights[idx, BUS_READY_DIM] = -float(BUSY_LEVEL)
                applied["compute_dim0"].append(float(idx))
                continue
            if abs(busy) < 1e-9 and any(
                abs(data - float(sequence_data_value(int(sym)))) < 1e-9 for sym in out_syms
            ):
                layer.weights[idx, BUS_DATA_DIM] = -data
                applied["emit_dim1"].append(float(idx))
    return applied


def _apply_bus_reset_init(mentor: SequenceWavepacketTrainer) -> List[Dict[str, object]]:
    """把硬件总线复位初值挂到实例的 `_init_layer` 之后（源码文件一字不改）。"""
    original = mentor._init_layer
    log: List[Dict[str, object]] = []

    def wrapped(out_syms: torch.Tensor):
        layer, weight_gate = original(out_syms)
        syms = [int(s) for s in out_syms.tolist()]
        applied = _bus_reset_init(layer, syms)
        log.append({"out_syms": syms, "applied": applied})
        print(
            "  [C-init] bus-reset init: compute_dim0={} emit_dim1={}".format(
                applied["compute_dim0"], applied["emit_dim1"]
            ),
            flush=True,
        )
        return layer, weight_gate

    mentor._init_layer = wrapped  # type: ignore[method-assign]
    return log

def _c_trainer(
    device: torch.device, sc: int, sq: int, cfg: Dict[str, object]
) -> SequenceWavepacketTrainer:
    """按 C 组配置装配实例（只替换 `_rollout` / `_init_layer`，源码零改动）。"""
    kwargs = dict(S7_TRAINER_KWARGS)
    kwargs.update(
        {
            "device": str(device),
            "steps_continuous": int(sc),
            "steps_quantized": int(sq),
            "log_every": max(1, int(sc) // 8),
            "verbose": True,
            "still_weight": float(cfg["still_peak"]),
        }
    )
    mentor = SequenceWavepacketTrainer(**kwargs)  # type: ignore[arg-type]
    ramp = float(cfg["still_ramp_frac"])
    warmup = None if ramp <= 0.0 else [float(cfg["still_peak"]), max(1.0, ramp * float(sc))]
    mentor._rollout = functools.partial(  # type: ignore[method-assign]
        _rollout_variant,
        mentor,
        read_with_field=bool(cfg["read_with_field"]),
        ready_mode=str(cfg["ready_mode"]),
        still_warmup=warmup,
    )
    mentor._probe_step_counter = 0  # type: ignore[attr-defined]
    if bool(cfg["bus_reset"]):
        _apply_bus_reset_init(mentor)
    return mentor


def _c_group(machine, seqs: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """按组跑真机闭环并汇总（B4 的 `m = slot0` 对半劈裂统计复用此函数）。"""
    ev = _s7_eval(machine, seqs)
    return {
        "exact": ev["exact"],
        "total": ev["total"],
        "frames_ok": ev["frames_ok"],
        "ticks": sorted({int(rec["ticks"]) for rec in ev["records"]}),
        "got": [rec["got"] for rec in ev["records"]],
        "failures": [
            {"inputs": rec["inputs"], "want": rec["want"], "got": rec["got"], "ticks": rec["ticks"]}
            for rec in ev["records"]
            if not rec["ok"]
        ][:8],
    }



def _c_summary(audit: Dict[str, object], ev: Dict[str, object]) -> Dict[str, object]:
    history = list(audit.get("loss_history") or [])  # type: ignore[arg-type]
    return {
        "audit_exact": audit["train_exact_sequences"],
        "audit_slot_accuracy": audit["train_slot_accuracy"],
        "max_ready_step_residual": audit["max_ready_step_residual"],
        "wfi_exact": audit["wfi_exact"],
        "loss_tail": (history or [{}])[-1],
        "loss_history": history,
        "machine": {
            "exact": ev["exact"],
            "total": ev["total"],
            "frames_ok": ev["frames_ok"],
            "idle_wfi_zero_drift": ev["idle_wfi_zero_drift"],
            "got": [rec["got"] for rec in ev["records"]],
            "ticks": [rec["ticks"] for rec in ev["records"]],
        },
        "wall_seconds": audit["wall_seconds"],
    }


def run_c(
    device: torch.device,
    sc: int,
    sq: int,
    variant: str,
    tasks: Sequence[str] = ("t1", "t3", "b4", "t2"),
) -> Dict[str, object]:
    """
    C 组统一验收：同一套 `1600+400` 步下跑四项任务（全部以真机闭环为准）。

        R1｜T1 读序            —— 6/6 视为无回归；
        R2｜T3 上下文分叉      —— 逐槽定位首个死锁槽（口径跟随被探测训练读拍）；
        R3｜B4 全语料 32 条    —— 按 `m = slot0` 对半劈裂分组；
        R4｜T2 合法组合切分    —— 24 条训练 + 8 条 held-out（每个符号都在 a/b 出现）。

    `tasks` 只用于**分次前台跑**（本地 CPU 单次墙钟限制），每段互相独立、可任意子集。
    """
    cfg = dict(C_VARIANTS[variant])
    ramp_frac = float(cfg["still_ramp_frac"])
    out: Dict[str, object] = {
        "variant": variant,
        "tasks": list(tasks),
        "config": {
            "read_with_field": bool(cfg["read_with_field"]),
            "ready_mode": str(cfg["ready_mode"]),
            "still_peak": float(cfg["still_peak"]),
            "still_ramp_frac": ramp_frac,
            "still_ramp_steps": 0 if ramp_frac <= 0.0 else int(round(ramp_frac * float(sc))),
            "bus_reset": bool(cfg["bus_reset"]),
            "note": str(cfg["note"]),
        },
    }

    # ---- R1｜T1 读序任务（6 条） -------------------------------------------
    if "t1" in tasks:
        task = _s7_task_order()
        mentor = _c_trainer(device, sc, sq, cfg)
        layer, audit = mentor.fit(list(task["rows"]), alphabet_size=int(task["alphabet"]))  # type: ignore[arg-type]
        machine = _s7_machine(layer, int(task["alphabet"]), task["out_syms"], device=device)  # type: ignore[arg-type]
        res_t1 = _c_summary(audit, _s7_eval(machine, task["rows"]))  # type: ignore[arg-type]
        out["R1_t1"] = res_t1
        print(
            "  [C1] T1 machine={}/{} frames={} audit={} got={}".format(
                res_t1["machine"]["exact"], res_t1["machine"]["total"],
                res_t1["machine"]["frames_ok"], res_t1["audit_exact"],
                res_t1["machine"]["got"],
            ),
            flush=True,
        )


    # ---- R2｜T3 上下文分叉（3 条） ------------------------------------------
    if "t3" in tasks:
        task = _s7_task_ambiguity()
        rows = list(task["rows"])  # type: ignore[arg-type]
        mentor = _c_trainer(device, sc, sq, cfg)
        layer, audit = mentor.fit(rows, alphabet_size=int(task["alphabet"]))  # type: ignore[arg-type]
        machine = _s7_machine(layer, int(task["alphabet"]), task["out_syms"], device=device)  # type: ignore[arg-type]
        res_t3 = _c_summary(audit, _s7_eval(machine, rows))
        deadlocks: Dict[str, object] = {}
        heads: Dict[str, object] = {}
        for tag, row in (("ctx_a", rows[0]), ("ctx_b", rows[1]), ("bare", rows[2])):
            tr = trace_sequence(
                mentor, layer, row["inputs"], row["targets"],  # type: ignore[arg-type]
                int(task["alphabet"]), read_with_field=bool(cfg["read_with_field"]),  # type: ignore[arg-type]
            )
            deadlocks[tag] = _first_deadlock_slot(tr)
            heads[tag] = tr[:4]
        res_t3["deadlock_slot"] = deadlocks
        res_t3["trace_head"] = heads
        out["R2_t3"] = res_t3
        print(
            "  [C2] T3 machine={}/{} frames={} audit={} deadlock={}".format(
                res_t3["machine"]["exact"], res_t3["machine"]["total"],
                res_t3["machine"]["frames_ok"], res_t3["audit_exact"], deadlocks,
            ),
            flush=True,
        )


    # ---- R3｜B4 全语料 32 条（对半劈裂统计） --------------------------------
    if "b4" in tasks:
        task = _s7_task_compose()
        rows = list(task["rows"])  # type: ignore[arg-type]
        mentor = _c_trainer(device, sc, sq, cfg)
        layer, audit = mentor.fit(rows, alphabet_size=int(task["alphabet"]))  # type: ignore[arg-type]
        machine = _s7_machine(layer, int(task["alphabet"]), task["out_syms"], device=device)  # type: ignore[arg-type]
        res_b4 = _c_summary(audit, _s7_eval(machine, rows))
        res_b4["group_m0"] = _c_group(machine, [r for r in rows if int(r["inputs"][0]) == 0])  # type: ignore[index]
        res_b4["group_m1"] = _c_group(machine, [r for r in rows if int(r["inputs"][0]) == 1])  # type: ignore[index]
        out["R3_b4_full"] = res_b4
        print(
            "  [C3] B4 audit={}/{} | m0={}/{} ticks={} | m1={}/{} ticks={}".format(
                res_b4["audit_exact"], len(rows),
                res_b4["group_m0"]["exact"], res_b4["group_m0"]["total"], res_b4["group_m0"]["ticks"],
                res_b4["group_m1"]["exact"], res_b4["group_m1"]["total"], res_b4["group_m1"]["ticks"],
            ),
            flush=True,
        )

    # ---- R4｜T2 合法组合切分（24 训练 / 8 held-out） ------------------------
    if "t2" in tasks:
        task = _s7_task_compose()
        rows = list(task["rows"])  # type: ignore[arg-type]
        train, held = _s7_compose_split(rows)
        mentor = _c_trainer(device, sc, sq, cfg)
        layer, audit = mentor.fit(train, alphabet_size=int(task["alphabet"]))  # type: ignore[arg-type]
        machine = _s7_machine(layer, int(task["alphabet"]), task["out_syms"], device=device)  # type: ignore[arg-type]
        res_t2 = _c_summary(audit, _s7_eval(machine, train))
        res_t2["train_n"] = len(train)
        res_t2["held_out"] = _c_group(machine, held)
        out["R4_t2_split"] = res_t2
        print(
            "  [C4] T2 train={}/{} held={}/{} audit={}/{}".format(
                res_t2["machine"]["exact"], res_t2["machine"]["total"],
                res_t2["held_out"]["exact"], res_t2["held_out"]["total"],
                res_t2["audit_exact"], len(train),
            ),
            flush=True,
        )
    return out



def main() -> int:
    fast = os.environ.get("PENROSE_PROBE_FAST", "0") == "1"
    sc, sq = (60, 20) if fast else (1600, 400)
    override = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PENROSE_DEVICE", "cpu")
    mode = (sys.argv[2] if len(sys.argv) > 2 else "all").strip().lower()
    torch.manual_seed(0)
    device = _device(override)
    print(f"[probe-fix1] device={device} steps={sc}+{sq} fast={fast} mode={mode}", flush=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    started = time.time()
    payload: Dict[str, object] = {
        "device": str(device),
        "fast_mode": bool(fast),
        "mode": mode,
        "steps": {"continuous": sc, "quantized": sq},
        "trainer_kwargs": dict(S7_TRAINER_KWARGS),
        "still_weight_env": os.environ.get("PENROSE_STILL_W"),
        "results": {},
    }
    results: Dict[str, object] = payload["results"]  # type: ignore[assignment]

    # ---- C 组：物理修法对照（c1 / c2 / c3） ---------------------------------
    variant = MODE_TO_VARIANT.get(mode, mode)
    if variant in C_VARIANTS:
        tasks = tuple(
            item.strip().lower()
            for item in os.environ.get("PENROSE_C_TASKS", "t1,t3,b4,t2").split(",")
            if item.strip()
        )
        payload["variant_config"] = dict(C_VARIANTS[variant])
        payload["c_tasks"] = list(tasks)
        results["C"] = run_c(device, sc, sq, variant, tasks)
        payload["wall_seconds"] = round(time.time() - started, 3)
        suffix = "" if tasks == ("t1", "t3", "b4", "t2") else "_" + "".join(tasks)
        path = os.path.join(REPORT_DIR, f"report_{mode}{suffix}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(
            json.dumps({"report": path, "wall_seconds": payload["wall_seconds"]}, ensure_ascii=False),
            flush=True,
        )
        return 0

    plan: List = []
    if mode == "ab":
        plan = [("G_isolation_t1", run_ab)]
    elif mode == "base":
        plan = [("H_honest_baseline", run_base)]
    else:
        plan = [
            ("F1_t1_regression", run_f1),
            ("F2_t3_deadlock", run_f2),
            ("F3_b4_full_corpus", run_f3),
        ]
    for name, fn in plan:
        t0 = time.time()
        print(f"[probe-fix1] === {name} ===", flush=True)
        results[name] = fn(device, sc, sq)
        print(f"[probe-fix1] {name} done in {time.time() - t0:.1f}s", flush=True)
    payload["wall_seconds"] = round(time.time() - started, 3)
    path = os.path.join(REPORT_DIR, f"report_{mode}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


    if mode == "ab":
        print("[probe-fix1] === G 组单变量隔离（T1）===", flush=True)
        for name, res in results["G_isolation_t1"].items():  # type: ignore[union-attr]
            lt = res["loss_tail"] or {}
            print(
                "  {:22s} read_F={:d} ready={:20s} still={:5.1f} | machine={}/{} frames={} "
                "| pin={} ready={} still={} | got={}".format(
                    name, int(res["read_with_field"]), res["ready_mode"], res["still_weight"],
                    res["machine"]["exact"], res["machine"]["total"], res["machine"]["frames_ok"],
                    round(float(lt.get("pin", -1)), 2), round(float(lt.get("ready", -1)), 2),
                    round(float(lt.get("still", -1)), 4), res["machine"]["got"],
                ),
                flush=True,
            )
        print(
            json.dumps({"report": path, "wall_seconds": payload["wall_seconds"]}, ensure_ascii=False),
            flush=True,
        )
        return 0
    if mode == "base":
        print("[probe-fix1] === H 诚实基线（v2.2.3 训练口径 + 如实自审）===", flush=True)
        h = results["H_honest_baseline"]
        print(
            "  H1 T1  machine={}/{} frames={} audit={}".format(
                h["F1_t1"]["machine"]["exact"], h["F1_t1"]["machine"]["total"],
                h["F1_t1"]["machine"]["frames_ok"], h["F1_t1"]["audit_exact"],
            ),
            flush=True,
        )
        print(
            "  H2 T3  machine={}/{} frames={} audit={} deadlock={}".format(
                h["F2_t3"]["machine"]["exact"], h["F2_t3"]["machine"]["total"],
                h["F2_t3"]["machine"]["frames_ok"], h["F2_t3"]["audit_exact"],
                h["F2_t3"]["deadlock_slot"],
            ),
            flush=True,
        )
        print(
            "  H3 B4  audit={}/{} | m0={}/{} ticks={} | m1={}/{} ticks={}".format(
                h["F3_b4"]["audit_exact"], h["F3_b4"]["num_rows"],
                h["F3_b4"]["group_m0"]["exact"], h["F3_b4"]["group_m0"]["total"],
                h["F3_b4"]["group_m0"]["ticks"],
                h["F3_b4"]["group_m1"]["exact"], h["F3_b4"]["group_m1"]["total"],
                h["F3_b4"]["group_m1"]["ticks"],
            ),
            flush=True,
        )
        print(
            json.dumps({"report": path, "wall_seconds": payload["wall_seconds"]}, ensure_ascii=False),
            flush=True,
        )
        return 0

    print("[probe-fix1] === 关键判据 ===", flush=True)
    f1 = results["F1_t1_regression"]  # type: ignore[index]
    print(
        "  F1 T1   machine={}/{} frames_ok={} idle_ok={} wfi_exact={} audit={}".format(
            f1["machine"]["exact"], f1["machine"]["total"], f1["machine"]["frames_ok"],
            f1["machine"]["idle_wfi_zero_drift"], f1["wfi_exact"], f1["audit_exact"],
        ),
        flush=True,
    )
    f2 = results["F2_t3_deadlock"]  # type: ignore[index]
    print(
        "  F2 T3   machine={}/{} frames_ok={} audit={} step_res={} deadlock={}".format(
            f2["machine"]["exact"], f2["machine"]["total"], f2["machine"]["frames_ok"],
            f2["audit_exact"], f2["max_ready_step_residual"], f2["deadlock_slot"],
        ),
        flush=True,
    )
    f3 = results["F3_b4_full_corpus"]  # type: ignore[index]
    print(
        "  F3 B4   audit={}/{} | m0={}/{} ticks={} | m1={}/{} ticks={}".format(
            f3["audit_exact"], f3["num_rows"],
            f3["group_m0"]["exact"], f3["group_m0"]["total"], f3["group_m0"]["ticks"],
            f3["group_m1"]["exact"], f3["group_m1"]["total"], f3["group_m1"]["ticks"],
        ),
        flush=True,
    )
    print(
        json.dumps({"report": path, "wall_seconds": payload["wall_seconds"]}, ensure_ascii=False),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
