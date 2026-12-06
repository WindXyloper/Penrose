#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage-7（T2 / T3）根因诊断探针 —— 只读复用，绝不修改任何核心源码
=================================================================
两次训练都在本文件里用 `SequenceWavepacketTrainer` 的**公开/既有**构件
（`_init_layer` / `_rollout` / `_field` / `simulate_corpus`）复现，
唯一的两处差异是本文件显式传入的：
    * `still_weight`  —— 官方 `fit()` 的 loss 里**没有** `L_still` 这一项（只有 pin/noemit/ready）；
    * `weight_decay`  —— 官方 `Adam` 没有权重衰减。

三组探针
--------
A 组（T3 上下文分叉）：
    A0_baseline      —— 完全复刻官方口径（still_weight = 0, weight_decay = 0）
    A1_still_only    —— 只加回 `still_weight * ‖F(r)‖²`（课程式 ramp，同 v2.2.2 口径）
    A2_still_and_wd  —— 再加 `weight_decay = 1e-3`
B 组（T2 组合泛化）：
    B0_baseline      —— 完全复刻官方口径（24 条训练 / 8 条 held-out）
    B1_wd_1e-3 … B3_wd_5e-2 —— 仅加权重衰减，看 held-out 是否回到 10 拍正常停机
    B4_full_corpus   —— 用全部 32 条训练，检验“容量上限能不能拟合”（区分容量问题 / 归纳偏置问题）

每组的判别依据（全部来自真实前向，零合成状态）
---------------------------------------------
1. `audit`：`train_exact_sequences` / `max_ready_field_norm` / `max_ready_step_residual`；
2. 逐槽轨迹：`e_k`（发射态）与 `r_k`（就绪态）在 `dim0 / dim1` 上的真实整数坐标，
   以及 `‖F(r_k)‖` 与 `round(F(r_k))` 的最大分量 —— 直接看出“卡在哪个槽、卡在哪根轴”；
3. 真机闭环：`tests.stage7._s7_eval` / `_s7_episode`（原生 `run_episode` + `IDLE_WFI`）。

用法（远端 A100）
-----------------
    python probe_stage7_diag.py A        # T3 三组（约 2 分钟）
    python probe_stage7_diag.py B        # T2 五组（约 4 分钟）
    python probe_stage7_diag.py all      # 全跑
结果落盘：`workspace/experiment_log/v2_stage7_probe/report_<group>.json`
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from penrose_v2.sequence_trainer import (
    BUS_DATA_DIM,
    BUS_READY_DIM,
    SequenceWavepacketTrainer,
    _canonicalize_sequences,
    _ste_round,
    build_sequence_pulse_table,
    sequence_data_value,
    wrap_torus,
)
from tests.common import _device
from tests.stage7 import (
    S7_TRAINER_KWARGS,
    _s7_compose_split,
    _s7_episode,
    _s7_eval,
    _s7_fork_probe,
    _s7_machine,
    _s7_task_ambiguity,
    _s7_task_compose,
    _s7_torus_direction,
    _s7_train,
)

REPORT_DIR = os.path.join("workspace", "experiment_log", "v2_stage7_probe")
PIN_RADIUS = 10.0


# ---------------------------------------------------------------------------- #
# 通用小工具
# ---------------------------------------------------------------------------- #
def _signed(values: Sequence[float]) -> List[int]:
    """环面实数坐标 → int8 有符号代表元（`[0, 256)` → `[-128, 127]`）。"""
    return [int(((int(round(float(v))) + 128) % 256) - 128) for v in values]


def _torus_gap(a: int, b: int) -> int:
    """两根整数坐标之间的环面最短有符号差（`a - b` 的模 256 代表元）。"""
    return int(((int(a) - int(b) + 128) % 256) - 128)


def _field_stats(field: torch.Tensor) -> Dict[str, float]:
    """单点场值统计：`‖F‖` / 取整后最大分量 / 逐槽最大分量的绝对位置。"""
    f = field.reshape(-1)
    step = torch.round(f)
    return {
        "f_norm": round(float((f * f).sum().sqrt().item()), 6),
        "step_max": float(step.abs().max().item()),
        "step_norm": round(float(step.norm().item()), 6),
    }


def trace_sequence(
    trainer: SequenceWavepacketTrainer,
    layer: torch.nn.Module,
    inputs: Sequence[int],
    targets: Sequence[object],
    alphabet_size: int,
) -> List[Dict[str, object]]:
    """
    单条序列的逐槽轨迹（与 `_rollout` 逐拍同口径，batch = 1，int8 直通量化）。

    逐槽记录 `s_k`（读拍后）/ `e_k`（计算拍后，引脚判定点）/ `r_k`（归位拍后）在
    `dim0 / dim1` 上的真实整数坐标，以及 `‖F(r_k)‖`（停顿拍漂移的来源）。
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
        f_h = trainer._field(layer, h)
        s = wrap_torus(_ste_round(h + f_h + pulse_k))
        f_s = trainer._field(layer, s)
        e = wrap_torus(_ste_round(s + f_s))
        f_e = trainer._field(layer, e)
        r_emit = wrap_torus(_ste_round(e + f_e))
        want = targets[k]
        emit = want is not None and int(want) >= 0  # type: ignore[arg-type]
        r = r_emit if emit else e
        f_r = trainer._field(layer, r)
        e_signed = _signed(e[0].tolist())
        r_signed = _signed(r[0].tolist())
        s_signed = _signed(s[0].tolist())
        row: Dict[str, object] = {
            "slot": int(k),
            "input": int(x),
            "emit": bool(emit),
            "want": None if want is None else int(want),  # type: ignore[arg-type]
            "s_bus": [s_signed[BUS_READY_DIM], s_signed[BUS_DATA_DIM]],
            "e_bus": [e_signed[BUS_READY_DIM], e_signed[BUS_DATA_DIM]],
            "r_bus": [r_signed[BUS_READY_DIM], r_signed[BUS_DATA_DIM]],
            "e_pin_gap": (
                None
                if not emit
                else [
                    int(e_signed[BUS_READY_DIM]),
                    _torus_gap(e_signed[BUS_DATA_DIM], sequence_data_value(int(want))),  # type: ignore[arg-type]
                ]
            ),
            "r_full": r_signed,
            "f_r": _field_stats(f_r),
        }
        if emit:
            row["f_e"] = _field_stats(f_e)
        rows.append(row)
        h = r
    return rows


def _bus_only(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """压缩轨迹（只留总线坐标与场范数），用于 held-out 批量落盘。"""
    keep = ("slot", "input", "emit", "want", "e_bus", "r_bus", "e_pin_gap", "f_r")
    return [{k: row.get(k) for k in keep} for row in rows]


def _weight_stats(layer: torch.nn.Module) -> Dict[str, float]:
    """结晶后的谱载荷规模：越大说明越靠高频相消去凑训练点（泛化风险越高）。"""
    w = layer.weights.detach()
    return {
        "absmax": float(w.abs().max().item()) if w.numel() else 0.0,
        "l2": round(float(w.norm().item()), 6),
        "nonzero_frac": round(float((w.abs() > 1e-9).to(torch.float64).mean().item()), 6),
        "num_packets": int(layer.num_packets),
    }


def _loss_tail(history: Sequence[Dict[str, float]], count: int = 3) -> List[Dict[str, float]]:
    return [dict(entry) for entry in history[-count:]]


def _audit_brief(audit: Dict[str, object]) -> Dict[str, object]:
    return {
        "train_exact_sequences": audit.get("train_exact_sequences"),
        "train_slot_accuracy": audit.get("train_slot_accuracy"),
        "max_ready_field_norm": audit.get("max_ready_field_norm"),
        "max_ready_step_residual": audit.get("max_ready_step_residual"),
        "wfi_exact": audit.get("wfi_exact"),
        "loss_tail": _loss_tail(audit.get("loss_history", [])),  # type: ignore[arg-type]
        "wall_seconds": audit.get("wall_seconds"),
    }


# ---------------------------------------------------------------------------- #
# 训练变体：与 `SequenceWavepacketTrainer.fit()` 逐行同构，只多两个可调项
# ---------------------------------------------------------------------------- #
def fit_variant(
    trainer: SequenceWavepacketTrainer,
    sequences: Sequence[Dict[str, object]],
    alphabet_size: int,
    still_weight: float = 0.0,
    weight_decay: float = 0.0,
    tag: str = "",
) -> Tuple[torch.nn.Module, Dict[str, object]]:
    """
    复刻 `fit()`，差异仅有两处（其余逐行同构，含权重钉死 / 余弦退火 / STE 切换 / 结晶）：

        loss = pin + noemit + ready_weight * ready + still_w * still      ← 多出最后一项
        Adam(..., weight_decay = weight_decay)                            ← 多出正则
    """
    started = time.time()
    canon = _canonicalize_sequences(sequences)
    if not canon:
        raise ValueError("空语料")
    dev = trainer.device
    inputs = torch.tensor([row[0] for row in canon], dtype=torch.long, device=dev)
    targets = torch.tensor([row[1] for row in canon], dtype=torch.long, device=dev)
    num_symb = int(alphabet_size)
    pulse_table = build_sequence_pulse_table(num_symb, trainer.dim)
    pulse = pulse_table.to(torch.int64).to(dev)
    out_syms = torch.unique(targets[targets >= 0].to(torch.long)).to(dev)

    layer, weight_gate = trainer._init_layer(out_syms)
    for frozen in (layer.centers, layer.omega, layer.kappa_axis, layer.oblique_a, layer.kappa_obl):
        frozen.requires_grad_(False)
    layer.weights.requires_grad_(True)
    optimizer = torch.optim.Adam(
        [layer.weights], lr=trainer.weights_lr, weight_decay=float(weight_decay)
    )

    history: List[Dict[str, float]] = []
    total = trainer.steps_continuous + trainer.steps_quantized
    for step_idx in range(total):
        quantize = step_idx >= trainer.steps_continuous
        progress = float(step_idx + 1) / float(max(1, total))
        base_lr = trainer.weights_lr * (trainer.ste_lr_scale if quantize else 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = base_lr * (0.05 + 0.95 * cosine)
        # 静止约束由松到紧（与 v2.2.2 课程同口径），否则 F ≡ 0 这个平凡解会把场按死
        ramp = min(1.0, (step_idx + 1) / max(1.0, 0.6 * total))
        still_w = float(still_weight) * ramp
        optimizer.zero_grad()
        _, acc = trainer._rollout(layer, inputs, targets, pulse, out_syms, quantize)
        loss = (
            acc["pin"]
            + acc["noemit"]
            + trainer.ready_weight * acc["ready"]
            + still_w * acc["still"]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([layer.weights], max_norm=trainer.grad_clip)
        optimizer.step()
        with torch.no_grad():
            layer.weights.mul_(weight_gate)
        if trainer.log_every and (step_idx % trainer.log_every == 0 or step_idx == total - 1):
            entry = {
                "step": float(step_idx),
                "loss": float(loss.item()),
                "pin": float(acc["pin"].item()),
                "noemit": float(acc["noemit"].item()),
                "ready": float(acc["ready"].item()),
                "still": float(acc["still"].item()),
            }
            history.append(entry)
            if trainer.verbose:
                print(
                    "[{}] step={:5d} loss={:.4f} pin={:.4f} noemit={:.4f} ready={:.4f} "
                    "still={:.6f}{}".format(
                        tag or "variant",
                        step_idx,
                        entry["loss"],
                        entry["pin"],
                        entry["noemit"],
                        entry["ready"],
                        entry["still"],
                        " [int8-STE]" if quantize else "",
                    ),
                    flush=True,
                )
    with torch.no_grad():
        layer.weights.mul_(weight_gate)
        layer.snap_to_torus_lattice()
        layer.strip_training_ledger()
        _, acc_final = trainer._rollout(layer, inputs, targets, pulse, out_syms, quantize=True)
        max_ready_field_norm = float(torch.sqrt(acc_final["still_max"]).item())
        max_ready_step_residual = float(acc_final["ready_step_max"].item())
    final = trainer.simulate_corpus(layer, canon, pulse_table, out_syms)
    audit: Dict[str, object] = {
        "num_sequences": len(canon),
        "loss_history": history,
        "train_slot_accuracy": final["slot_accuracy"],
        "train_exact_sequences": final["exact_sequences"],
        "train_emitted": final["emitted"],
        "max_ready_field_norm": round(max_ready_field_norm, 8),
        "max_ready_step_residual": round(max_ready_step_residual, 8),
        "wfi_exact": bool(max_ready_step_residual == 0.0),
        "weight_stats": _weight_stats(layer),
        "still_weight": float(still_weight),
        "weight_decay": float(weight_decay),
        "wall_seconds": round(time.time() - started, 3),
    }
    return layer, audit


# ---------------------------------------------------------------------------- #
# A 组：T3 上下文流形分叉
# ---------------------------------------------------------------------------- #
def assess_t3(
    trainer: SequenceWavepacketTrainer,
    layer: torch.nn.Module,
    audit: Dict[str, object],
    machine: object,
    task: Dict[str, object],
    probe_fork: bool = True,
) -> Dict[str, object]:
    """T3 全量评估：审计指标 + 逐槽轨迹 + 真机闭环 + 会话级微扰扫描。"""
    alphabet = int(task["alphabet"])  # type: ignore[arg-type]
    rows = list(task["rows"])  # type: ignore[arg-type]
    ev = _s7_eval(machine, rows)  # type: ignore[arg-type]
    bare = [int(x) for x in task["bare"]]  # type: ignore[arg-type]
    base = _s7_episode(machine, bare, stall_after=[2])  # type: ignore[arg-type]

    traces: Dict[str, List[Dict[str, object]]] = {}
    for tag, row in (
        ("ctx_a", rows[0]),
        ("ctx_b", rows[1]),
        ("bare", rows[2]),
    ):
        traces[tag] = trace_sequence(
            trainer, layer, row["inputs"], row["targets"], alphabet  # type: ignore[arg-type]
        )

    def _prefix(tag: str) -> List[int]:
        seq = traces[tag]
        return [int(v) for v in seq[1]["r_full"]] if len(seq) > 1 else [0] * trainer.dim

    prefix_a, prefix_b, prefix_bare = _prefix("ctx_a"), _prefix("ctx_b"), _prefix("bare")
    separation = float(
        torch.tensor(
            [float(_torus_gap(a, b)) for a, b in zip(prefix_b, prefix_a)]
        )
        .norm()
        .item()
    )
    out: Dict[str, object] = {
        "audit": _audit_brief(audit),
        "weight_stats": audit.get("weight_stats", _weight_stats(layer)),
        "machine": {
            "exact": ev["exact"],
            "total": ev["total"],
            "frames_ok": ev["frames_ok"],
            "idle_wfi_zero_drift": ev["idle_wfi_zero_drift"],
            "records": ev["records"],
        },
        "bare_stall": {
            "emitted": [int(x) for x in base["emitted"]],
            "legal": [int(x) for x in base["emitted"]] in ([0, 0], [1, 1]),
            "ticks": int(base["ticks"]),
            "max_stall_drift": float(base["max_stall_drift"]),
            "max_idle_drift": float(base["max_idle_drift"]),
        },
        "traces": {tag: traces[tag] for tag in traces},
        "prefix_state_a_bus": [int(prefix_a[BUS_READY_DIM]), int(prefix_a[BUS_DATA_DIM])],
        "prefix_state_b_bus": [int(prefix_b[BUS_READY_DIM]), int(prefix_b[BUS_DATA_DIM])],
        "prefix_separation_norm": round(separation, 4),
    }
    if probe_fork:
        center = torch.tensor(prefix_bare, dtype=torch.int8)
        direction = _s7_torus_direction(prefix_a, prefix_b)
        sweep, flip = _s7_fork_probe(
            machine,  # type: ignore[arg-type]
            bare,
            center,
            direction,
            (0, 2, 4, 8, 12, 16, 24, 32),
        )
        out["aligned_sweep"] = sweep
        out["flip_amplitude_aligned"] = flip
    out["pass_core"] = bool(
        [int(x) for x in ev["records"][0]["got"]] == [0, 0]
        and [int(x) for x in ev["records"][1]["got"]] == [1, 1]
        and bool(out["bare_stall"]["legal"])  # type: ignore[index]
    )
    return out


def probe_t3(device: torch.device) -> Dict[str, object]:
    """A 组：基线 / 仅加 still / still + weight_decay。"""
    task = _s7_task_ambiguity()
    rows = list(task["rows"])  # type: ignore[arg-type]
    alphabet = int(task["alphabet"])  # type: ignore[arg-type]
    runs: Dict[str, object] = {}

    # ---- A0 基线：完全走官方 `_s7_train`（still_weight 不存在，Adam 无正则）----
    trainer0, layer0, audit0, machine0 = _s7_train(task, device)
    runs["A0_baseline"] = assess_t3(trainer0, layer0, audit0, machine0, task)

    # ---- A1 / A2：同一初始化，只改 loss 末项与 Adam 正则 --------------------
    for name, still_w, wd in (
        ("A1_still_only", 1.0, 0.0),
        ("A2_still_and_wd", 1.0, 1e-3),
    ):
        kwargs = dict(S7_TRAINER_KWARGS)
        kwargs["device"] = str(device)
        kwargs["verbose"] = True
        trainer = SequenceWavepacketTrainer(**kwargs)  # type: ignore[arg-type]
        layer, audit = fit_variant(
            trainer, rows, alphabet, still_weight=still_w, weight_decay=wd, tag=name
        )
        machine = _s7_machine(layer, alphabet, task["out_syms"], device=device)  # type: ignore[arg-type]
        runs[name] = assess_t3(trainer, layer, audit, machine, task)
    return runs


# ---------------------------------------------------------------------------- #
# B 组：T2 组合泛化
# ---------------------------------------------------------------------------- #
def assess_t2(
    trainer: SequenceWavepacketTrainer,
    layer: torch.nn.Module,
    audit: Dict[str, object],
    machine: object,
    train: Sequence[Dict[str, object]],
    held: Sequence[Dict[str, object]],
    alphabet: int,
    trace_held: bool = True,
) -> Dict[str, object]:
    """T2 评估：训练集 / held-out 真机闭环 + held-out 逐槽总线轨迹 + 权重规模。"""
    ev_train = _s7_eval(machine, train)  # type: ignore[arg-type]
    out: Dict[str, object] = {
        "audit": _audit_brief(audit),
        "weight_stats": audit.get("weight_stats", _weight_stats(layer)),
        "train": {
            "exact": ev_train["exact"],
            "total": ev_train["total"],
            "frames_ok": ev_train["frames_ok"],
            "ticks": sorted({int(rec["ticks"]) for rec in ev_train["records"]}),
            "records": ev_train["records"],
        },
    }
    if held:
        ev_held = _s7_eval(machine, held)  # type: ignore[arg-type]
        held_traces: Dict[str, object] = {}
        if trace_held:
            for row in held:
                key = "".join(str(int(v)) for v in row["inputs"])  # type: ignore[index]
                held_traces[key] = _bus_only(
                    trace_sequence(
                        trainer,
                        layer,
                        row["inputs"],  # type: ignore[arg-type]
                        row["targets"],  # type: ignore[arg-type]
                        alphabet,
                    )
                )
        out["held_out"] = {
            "exact": ev_held["exact"],
            "total": ev_held["total"],
            "frames_ok": ev_held["frames_ok"],
            "slot_accuracy": ev_held["slot_accuracy"],
            "ticks": [int(rec["ticks"]) for rec in ev_held["records"]],
            "records": ev_held["records"],
        }
        out["held_out_traces"] = held_traces
    return out


def probe_t2(device: torch.device) -> Dict[str, object]:
    """B 组：基线 / weight_decay 扫描 / 全语料容量上限。"""
    task = _s7_task_compose()
    rows = list(task["rows"])  # type: ignore[arg-type]
    alphabet = int(task["alphabet"])  # type: ignore[arg-type]
    train, held = _s7_compose_split(rows)
    runs: Dict[str, object] = {}

    trainer0, layer0, audit0, machine0 = _s7_train(task, device, rows=train)
    runs["B0_baseline"] = assess_t2(
        trainer0, layer0, audit0, machine0, train, held, alphabet
    )

    for name, wd in (("B1_wd_1e-3", 1e-3), ("B2_wd_1e-2", 1e-2), ("B3_wd_5e-2", 5e-2)):
        kwargs = dict(S7_TRAINER_KWARGS)
        kwargs["device"] = str(device)
        kwargs["verbose"] = True
        trainer = SequenceWavepacketTrainer(**kwargs)  # type: ignore[arg-type]
        layer, audit = fit_variant(
            trainer, train, alphabet, still_weight=0.0, weight_decay=wd, tag=name
        )
        machine = _s7_machine(layer, alphabet, task["out_syms"], device=device)  # type: ignore[arg-type]
        runs[name] = assess_t2(trainer, layer, audit, machine, train, held, alphabet)
        runs[name]["weight_decay"] = wd  # type: ignore[index]

    # ---- 容量上限：用全部 32 条训练（若连 32 条都拟合不了 ⇒ 优化/容量问题，而非泛化问题）----
    trainer_f, layer_f, audit_f, machine_f = _s7_train(task, device, rows=rows)
    runs["B4_full_corpus"] = assess_t2(
        trainer_f, layer_f, audit_f, machine_f, rows, [], alphabet, trace_held=False
    )
    return runs


# ---------------------------------------------------------------------------- #
# 入口
# ---------------------------------------------------------------------------- #
def _summary(group_key: str, runs: Dict[str, object]) -> List[str]:
    """把每组的关键判据压成一列短行，方便终端直接读数。"""
    lines: List[str] = []
    for name, res in runs.items():
        mod = res.get("machine")  # type: ignore[union-attr]
        aud = res.get("audit", {})  # type: ignore[union-attr]
        if mod is not None:  # ---- T3
            lines.append(
                "  {:18s} stg_exact={} readyF={} step_res={} | machine={}/{} frames_ok={} "
                "| prefix_sep={} | flip={} | still_last={}".format(
                    name,
                    aud.get("train_exact_sequences"),
                    aud.get("max_ready_field_norm"),
                    aud.get("max_ready_step_residual"),
                    mod.get("exact"),
                    mod.get("total"),
                    mod.get("frames_ok"),
                    res.get("prefix_separation_norm"),  # type: ignore[union-attr]
                    res.get("flip_amplitude_aligned"),  # type: ignore[union-attr]
                    (aud.get("loss_tail") or [{}])[-1].get("still"),
                )
            )
        else:  # ---- T2
            tr = res.get("train", {})  # type: ignore[union-attr]
            ho = res.get("held_out")  # type: ignore[union-attr]
            ws = res.get("weight_stats", {})
            lines.append(
                "  {:18s} train={}/{} ticks={} | held={}/{} held_ticks={} | |W|max={} "
                "| readyF={} step_res={}".format(
                    name,
                    tr.get("exact"),
                    tr.get("total"),
                    tr.get("ticks"),
                    None if ho is None else ho.get("exact"),  # type: ignore[union-attr]
                    None if ho is None else ho.get("total"),  # type: ignore[union-attr]
                    None if ho is None else ho.get("ticks"),  # type: ignore[union-attr]
                    ws.get("absmax"),  # type: ignore[union-attr]
                    aud.get("max_ready_field_norm"),
                    aud.get("max_ready_step_residual"),
                )
            )
    return lines


def main() -> int:
    group = (sys.argv[1] if len(sys.argv) > 1 else "all").strip().lower()
    if group not in ("a", "b", "all"):
        print("用法: python probe_stage7_diag.py [a|b|all] [auto|cpu|cuda]")
        return 2
    # 设备：远端缺省 auto（A100）；本地必须显式 cpu，避免 8GB 笔记本 GPU 被 CUDA 上下文/看门狗碰到。
    override = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("PENROSE_DEVICE", "auto")
    torch.manual_seed(0)
    device = _device(override)
    print("[probe] device={} override={}".format(device, override), flush=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    started = time.time()
    payload: Dict[str, object] = {
        "group": group,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_device_name": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else None
        ),
        "s7_trainer_kwargs": S7_TRAINER_KWARGS,
        "results": {},
        "errors": {},
    }
    results: Dict[str, object] = payload["results"]  # type: ignore[assignment]
    errors: Dict[str, str] = payload["errors"]  # type: ignore[assignment]

    if group in ("a", "all"):
        print("[probe] === A 组：T3 上下文分叉 ===", flush=True)
        try:
            results["A_t3_context_fork"] = probe_t3(device)
        except Exception:
            errors["A_t3_context_fork"] = traceback.format_exc()
            print(errors["A_t3_context_fork"], file=sys.stderr, flush=True)
        print("[probe] A 组小计 %.1fs" % (time.time() - started), flush=True)

    if group in ("b", "all"):
        print("[probe] === B 组：T2 组合泛化 ===", flush=True)
        try:
            results["B_t2_compose"] = probe_t2(device)
        except Exception:
            errors["B_t2_compose"] = traceback.format_exc()
            print(errors["B_t2_compose"], file=sys.stderr, flush=True)

    payload["wall_seconds"] = round(time.time() - started, 3)
    path = os.path.join(REPORT_DIR, f"report_{group}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print("[probe] === 关键判据 ===", flush=True)
    for group_key, runs in results.items():
        print(f"[{group_key}]", flush=True)
        for line in _summary(group_key, runs):  # type: ignore[arg-type]
            print(line, flush=True)
    print(
        json.dumps(
            {
                "group": group,
                "device": str(device),
                "wall_seconds": payload["wall_seconds"],
                "report": path,
                "errors": list(errors),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
