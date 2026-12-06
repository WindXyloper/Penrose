#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.3 Stage 7 —— 纯 `stdin` 时序波包（Gap 1）+ 上下文流形分叉（Gap 2）
==============================================================================
四项逐层递进的**可证伪**压测，全部在真 `PenroseV2Machine`（int8 环面闭环 + 真 `StdioBus`）上跑：

  T1｜纯 stdin 时序破缺      —— 3 符号全部排列 → 只吐"读序第 2 个"（环面加法交换律必须被打破）
  T2｜零 Trie 组合泛化       —— (m,a,b) → (a==b)^m，扣 25% 整条序列做 held-out
  T3｜上下文流形分叉（Gap 2）—— 同一前缀 + 不同上下文 → 不同合法续写；裸前缀落回确定合法吸引盆；
                                极微弱 `ctx_field` 微扰能否把轨线拨进另一条合法吸引盆（测量阈值）
  T4｜零频次/零顺序 + 门禁   —— 乱序 + 100× 复制重训，参数与真机输出逐 bit 一致；AST 门禁通过

铁律：本模块只读取真实模型输出并如实落盘，绝不注入任何合成状态、绝不修正乱码。
"""

from __future__ import annotations

import itertools
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from penrose_v2 import PinSpec, PenroseV2Machine, PinTable, TorusWavepacketLayer, torus_diff
from penrose_v2.sequence_trainer import (
    SequenceWavepacketTrainer,
    build_sequence_pulse_table,
    sequence_data_value,
)
from tests.common import REPORT_ROOT

S7_DIM = 16
S7_PIN_RADIUS = 10.0
S7_TRAINER_KWARGS: Dict[str, object] = {
    "dim": S7_DIM,
    "num_packets": 40,
    "eta": 0.05,
    "seed": 0,
    "steps_continuous": 1600,
    "steps_quantized": 400,
    "pin_radius": S7_PIN_RADIUS,
    "log_every": 400,
    "verbose": True,
}


def _s7_pin_table(
    alphabet_size: int, out_syms: Sequence[int], dim: int = S7_DIM, radius: float = S7_PIN_RADIUS
) -> PinTable:
    """
    硬件 MMIO 引脚表（零任务语义，只有两根总线）：

      * `<output>`：`dim0 = 0`（就绪线）∧ `dim1 = data_level(y)`（数据线），其余维**通配**；
      * `<listen>`：`dim0 = 0` ∧ `dim1 = 0`（总线整体静默：就绪线 0 且数据线 0）。

    **`<listen>` 必须同时掩码 `dim0` 与 `dim1`**：若只掩码 `dim0`，则在发射态
    （`dim1 = level ≠ 0`）它的掩码距离 `|e₀|` 会小于输出引脚的 `√(e₀²+(e₁-level)²)`，
    Top-1 被"听"抢走 ⇒ 机器永远不吐字节（这正是 Stage-7 首轮真机 2/6、预演却 6/6 的根因）。
    让 `<listen>` 只在总线整体静默时命中，发射态就只剩 `<output>` 一个候选。

    输出引脚**先注册**：几何平局（`dim0 = 0` 且数据线正好等于某电平）时 Top-1 取索引较小者，
    于是"吐字节"严格优先于"继续听"，与 v2.2 的 `PinTable.query_top1` 口径完全一致。
    """
    table = PinTable(dim)
    for sym in sorted(int(s) for s in out_syms):
        u = torch.zeros(dim, dtype=torch.int8)
        u[0] = 0
        u[1] = sequence_data_value(sym)
        mask = torch.zeros(dim, dtype=torch.bool)
        mask[0] = True
        mask[1] = True
        table.add(u, PinSpec.PIN_OUTPUT, pin_symbol=int(sym), radius=radius, dim_mask=mask)
    u0 = torch.zeros(dim, dtype=torch.int8)
    mask0 = torch.zeros(dim, dtype=torch.bool)
    mask0[0] = True
    mask0[1] = True
    table.add(u0, PinSpec.PIN_LISTEN, radius=radius, dim_mask=mask0)
    return table


def _s7_machine(
    layer: TorusWavepacketLayer,
    alphabet_size: int,
    out_syms: Sequence[int],
    dim: int = S7_DIM,
    device: torch.device = torch.device("cpu"),
) -> PenroseV2Machine:
    machine = PenroseV2Machine(
        dim=dim,
        radius=40.0,
        device=str(device),
        rx_capacity=16,
        tx_capacity=16,
        num_symbols=max(int(alphabet_size), 1),
    )
    machine.set_pulse_table(build_sequence_pulse_table(alphabet_size, dim))
    machine.set_pin_table(_s7_pin_table(alphabet_size, out_syms, dim=dim))
    machine.attach_base_field(layer)
    return machine


def _s7_episode(
    machine: PenroseV2Machine, inputs: Sequence[int], max_ticks: Optional[int] = None
) -> Dict[str, object]:
    """真机闭环单回合：定频 UART 帧（每字节 3 拍），逐拍记录真实吐出的字节。"""
    res = _s7_drive(machine, inputs, max_ticks=max_ticks)
    return {
        "emitted": [int(x) for x in res["emitted"]],
        "consumed": [int(x) for x in res["consumed"]],
        "frame_ok": bool(res["frame_ok"]),
        "ticks": int(res["ticks"]),
        "ready_states": res["ready_states"],
        "final_h": res["final_h"],
    }


# ---------------------------------------------------------------------------- #
# 任务族（全部只用 (stdin, stdout) 序列描述，零中间坐标、零前缀表）
# ---------------------------------------------------------------------------- #
def _s7_task_order() -> Dict[str, object]:
    """T1：三符号的全部 6 种读序 → 输出"读序第 2 个符号"（纯时序，无组合）。"""
    rows: List[Dict[str, object]] = []
    for perm in itertools.permutations((0, 1, 2)):
        rows.append({"inputs": list(perm), "targets": [None, None, int(perm[1])]})
    return {"name": "order_middle_of_three", "rows": rows, "alphabet": 3, "out_syms": [0, 1, 2]}


def _s7_task_compose() -> Dict[str, object]:
    """T2：W4 同族组合任务 (m,a,b) → y=(a==b)^m；a,b ∈ {2,3,4,5}，m ∈ {0,1}。"""
    rows: List[Dict[str, object]] = []
    for m in (0, 1):
        for a in (2, 3, 4, 5):
            for b in (2, 3, 4, 5):
                label = int((1 if a == b else 0) ^ m)
                rows.append({"inputs": [m, a, b], "targets": [None, None, label]})
    return {"name": "compose_eq_xor_m", "rows": rows, "alphabet": 6, "out_syms": [0, 1]}


def _s7_task_ambiguity() -> Dict[str, object]:
    """
    T3：共享前缀 `(2,3)` 的两条合法续写由**上下文**决定。

        ctx = 0（上下文 A）→ 槽 3/4 吐出 (0, 0)
        ctx = 1（上下文 B）→ 槽 3/4 吐出 (1, 1)
        ctx = 4（中性 PAD）→ canonical 分支 (0, 0)（无上下文时的确定性落点）

    同一底座、同一前缀、无任何分支维：续写完全靠读序累积出的隐状态区分。
    """
    rows: List[Dict[str, object]] = []
    for ctx, suffix in ((0, (0, 0)), (1, (1, 1)), (4, (0, 0))):
        rows.append({"inputs": [ctx, 2, 3, 4], "targets": [None, None, int(suffix[0]), int(suffix[1])]})
    return {
        "name": "context_branching",
        "rows": rows,
        "alphabet": 5,
        "out_syms": [0, 1],
        "context_a": [0, 2, 3, 4],
        "context_b": [1, 2, 3, 4],
        "bare": [4, 2, 3, 4],
    }


# ---------------------------------------------------------------------------- #
# 训练 / 真机评测
# ---------------------------------------------------------------------------- #
def _s7_train(
    task: Dict[str, object],
    device: torch.device,
    rows: Optional[Sequence[Dict[str, object]]] = None,
    **overrides: object,
) -> Tuple[SequenceWavepacketTrainer, TorusWavepacketLayer, Dict[str, object], PenroseV2Machine]:
    """在给定序列集合上训练底座波包场，并装好真机（零手画中间坐标，零前缀表）。"""
    kwargs = dict(S7_TRAINER_KWARGS)
    kwargs.update(overrides)
    kwargs["device"] = str(device)
    trainer = SequenceWavepacketTrainer(**kwargs)
    layer, audit = trainer.fit(
        list(rows if rows is not None else task["rows"]),  # type: ignore[arg-type]
        alphabet_size=int(task["alphabet"]),  # type: ignore[arg-type]
    )
    machine = _s7_machine(
        layer,
        int(task["alphabet"]),  # type: ignore[arg-type]
        task["out_syms"],  # type: ignore[arg-type]
        device=device,
    )
    return trainer, layer, audit, machine


def _s7_eval(
    machine: PenroseV2Machine, rows: Sequence[Dict[str, object]]
) -> Dict[str, object]:
    """真机逐条闭环评测：`emitted` 必须与目标输出列表**逐字节且逐个数**完全一致。"""
    records: List[Dict[str, object]] = []
    exact = 0
    slot_hit = 0
    slot_total = 0
    frames_ok = 0
    for row in rows:
        want = [int(t) for t in row["targets"] if t is not None]  # type: ignore[index]
        res = _s7_episode(machine, row["inputs"])  # type: ignore[arg-type]
        got = list(res["emitted"])
        ok = got == want
        exact += int(ok)
        frames_ok += int(bool(res["frame_ok"]))
        slot_hit += sum(1 for k in range(min(len(got), len(want))) if got[k] == want[k])
        slot_total += len(want)
        records.append(
            {
                "inputs": list(row["inputs"]),  # type: ignore[index]
                "want": want,
                "got": got,
                "ok": bool(ok),
                "frame_ok": bool(res["frame_ok"]),
            }
        )
    return {
        "records": records,
        "exact": int(exact),
        "total": len(records),
        "exact_rate": round(exact / max(1, len(records)), 6),
        "slot_accuracy": round(slot_hit / max(1, slot_total), 6),
        "frames_ok": int(frames_ok),
    }


def _s7_ctx_field(
    center: torch.Tensor,
    amplitude: float,
    dim: int = S7_DIM,
    axis: int = 2,
    device: torch.device = torch.device("cpu"),
) -> TorusWavepacketLayer:
    """
    上下文覆盖流形（OverlayFS 语义的单颗 0 维粒态）：只在中心邻域给出 `amplitude` 的微弱位移。

    `ω ≡ 0` ⇒ 相位恒 0 ⇒ `Φ = [E², 0]`，故 `Δ = E²(h) · amplitude · e_axis`：
    完全局域、完全无激活函数、且**不含任何目标符号信息**（只有一个幅度和一个方向）。
    """
    field = TorusWavepacketLayer(dim, num_oblique=0, eta=0.05, device=str(device))
    kappa = torch.full((dim,), 30.0, dtype=torch.float64)
    field.append_packet(
        center=center.to(torch.float64),
        omega=torch.zeros(dim, dtype=torch.float64),
        kappa_axis=kappa,
        oblique_a=torch.zeros((0, dim), dtype=torch.float64),
        kappa_obl=torch.zeros((0,), dtype=torch.float64),
    )
    weights = torch.zeros((2, dim), dtype=torch.float64, device=field.device)
    weights[0, int(axis)] = float(amplitude)
    field.weights = weights
    return field


def _s7_drive(
    machine: PenroseV2Machine,
    inputs: Sequence[int],
    max_ticks: Optional[int] = None,
    inject_at: Optional[int] = None,
    ctx_field: Optional[TorusWavepacketLayer] = None,
    inject_ticks: int = 1,
) -> Dict[str, object]:
    """
    真机定频驱动（3 拍 / 字节的真实 UART 帧，零 `IDLE_WFI` 依赖）：

      拍 1（就绪线为 0 ⇒ `<listen>` 命中）→ 吞入该字节，`h ← h ⊕ round(F(h) + e(x))`
      拍 2                             → `h ← h ⊕ round(F(h))`
      拍 3                             → `<output>` 在此拍几何命中并吐出字节，然后归位

    主机严格在"就绪线归零后"写入下一字节，因此不需要任何停顿拍、也不需要就绪态严格静止。

    `inject_at = k`：消化完第 k 个字节后的就绪态挂载 `ctx_field` 微扰 `inject_ticks` 拍再摘除
    （OverlayFS 挂载 → 一步 → 卸载），用于测量歧义分叉的敏感度阈值。
    """
    machine.reset_hidden()
    machine.bus.reset()
    emitted: List[int] = []
    consumed: List[int] = []
    ready_states: List[List[int]] = []
    injected_state: Optional[List[int]] = None
    for idx, sym in enumerate(inputs, start=1):
        if not machine.bus.push_rx(int(sym)):
            break
        for _ in range(3):
            info = machine.tick()
            if info["emitted"] is not None:
                emitted.append(int(info["emitted"]))
            if info["consumed"] is not None:
                consumed.append(int(info["consumed"]))
        ready_states.append(machine.h.tolist())
        if inject_at is not None and idx == inject_at and ctx_field is not None:
            injected_state = machine.h.tolist()
            machine.attach_ctx_field(ctx_field)
            for _ in range(max(1, int(inject_ticks))):
                info = machine.tick()
                if info["emitted"] is not None:
                    emitted.append(int(info["emitted"]))
            machine.attach_ctx_field(None)
    return {
        "emitted": emitted,
        "consumed": consumed,
        "frame_ok": consumed == [int(x) for x in inputs],
        "ready_states": ready_states,
        "injected_state": injected_state,
        "ticks": len(consumed) * 3,
        "final_h": machine.h.tolist(),
        "max_ticks": int(max_ticks or (3 * len(inputs) + 8)),
    }


# ---------------------------------------------------------------------------- #
# T1｜纯 stdin 时序破缺
# ---------------------------------------------------------------------------- #
def _s7_t1(device: torch.device) -> Dict[str, object]:
    task = _s7_task_order()
    _, _, audit, machine = _s7_train(task, device)
    ev = _s7_eval(machine, task["rows"])  # type: ignore[arg-type]
    return {
        "task": task["name"],
        "description": "6 种读序 → 只吐『读序第 2 个符号』：F≡0 时环面加法严格可交换，必须靠场打破",
        "audit_exact": audit["train_exact_sequences"],
        "audit_slot_accuracy": audit["train_slot_accuracy"],
        "machine": ev,
        "wall_seconds": audit["wall_seconds"],
        "pass": bool(int(ev["exact"]) == int(ev["total"]) == 6),
    }


# ---------------------------------------------------------------------------- #
# T2｜零 Trie 组合泛化（25% 整条序列 held-out）
# ---------------------------------------------------------------------------- #
def _s7_t2(device: torch.device) -> Dict[str, object]:
    task = _s7_task_compose()
    rows: List[Dict[str, object]] = list(task["rows"])  # type: ignore[arg-type]
    held = [row for idx, row in enumerate(rows) if idx % 4 == 3]
    train = [row for idx, row in enumerate(rows) if idx % 4 != 3]
    _, layer, audit, machine = _s7_train(task, device, rows=train)
    ev_train = _s7_eval(machine, train)
    ev_held = _s7_eval(machine, held)
    return {
        "task": task["name"],
        "description": "(m,a,b) → (a==b)^m；25% 整条序列从未参与训练，仍由同一底座波包场推进",
        "num_train": len(train),
        "num_held": len(held),
        "audit_exact": audit["train_exact_sequences"],
        "train": ev_train,
        "held_out": ev_held,
        "layer": layer,
        "train_rows": train,
        "wall_seconds": audit["wall_seconds"],
        "pass": bool(int(ev_train["exact"]) == len(train) and int(ev_held["exact"]) == len(held)),
    }


# ---------------------------------------------------------------------------- #
# T3｜上下文流形分叉（Gap 2 物理验证：无分支维、无 per-suffix 特例）
# ---------------------------------------------------------------------------- #
def _s7_t3(device: torch.device) -> Dict[str, object]:
    task = _s7_task_ambiguity()
    _, _, audit, machine = _s7_train(task, device)
    ctx_a = [int(x) for x in task["context_a"]]  # type: ignore[arg-type]
    ctx_b = [int(x) for x in task["context_b"]]  # type: ignore[arg-type]
    bare = [int(x) for x in task["bare"]]  # type: ignore[arg-type]
    ev_a = _s7_episode(machine, ctx_a)
    ev_b = _s7_episode(machine, ctx_b)
    base = _s7_drive(machine, bare)
    bare_emitted = [int(x) for x in base["emitted"]]
    bare_legal = bare_emitted in ([0, 0], [1, 1])
    center = torch.tensor(base["ready_states"][1], dtype=torch.int8)
    sweep: List[Dict[str, object]] = []
    flip_amplitude: Optional[int] = None
    for amp in (0, 1, 2, 3, 4, 6, 8, 12, 16, 24):
        field = _s7_ctx_field(center, float(amp), device=torch.device("cpu"))
        res = _s7_drive(machine, bare, inject_at=2, ctx_field=field)
        got = [int(x) for x in res["emitted"]]
        sweep.append({"amplitude": int(amp), "emitted": got})
        if amp > 0 and got == [1, 1] and flip_amplitude is None:
            flip_amplitude = int(amp)
    return {
        "task": task["name"],
        "description": "共享前缀 (2,3) 由上下文决定续写；无分支维、无 per-suffix 特例",
        "audit_exact": audit["train_exact_sequences"],
        "context_a": {"inputs": ctx_a, "emitted": [int(x) for x in ev_a["emitted"]]},
        "context_b": {"inputs": ctx_b, "emitted": [int(x) for x in ev_b["emitted"]]},
        "bare_prefix": {"inputs": bare, "emitted": bare_emitted, "legal": bare_legal},
        "ctx_center_state": [int(x) for x in base["ready_states"][1]],
        "perturbation_sweep": sweep,
        "flip_amplitude": flip_amplitude,
        "pulse_amplitude": 32,
        "wall_seconds": audit["wall_seconds"],
        "pass": bool(
            [int(x) for x in ev_a["emitted"]] == [0, 0]
            and [int(x) for x in ev_b["emitted"]] == [1, 1]
            and bare_legal
            and flip_amplitude is not None
        ),
    }


# ---------------------------------------------------------------------------- #
# T4｜零频次/零顺序铁律 + 自动门禁
# ---------------------------------------------------------------------------- #
def _s7_t4(device: torch.device, reference: Dict[str, object]) -> Dict[str, object]:
    """零频次/零顺序：用**与参考层完全相同的语料集合**做倒序 + 每条复制 100 遍后重训。"""
    task = _s7_task_compose()
    rows: List[Dict[str, object]] = [dict(r) for r in reference["train_rows"]]  # type: ignore[arg-type]
    shuffled: List[Dict[str, object]] = list(reversed(rows)) + [dict(r) for r in rows] * 100
    _, layer_b, audit_b, machine_b = _s7_train(task, device, rows=shuffled)
    layer_a = reference["layer"]
    same_params = bool(
        torch.equal(layer_a.centers, layer_b.centers)
        and torch.equal(layer_a.omega, layer_b.omega)
        and torch.equal(layer_a.kappa_axis, layer_b.kappa_axis)
        and torch.equal(layer_a.weights, layer_b.weights)
    )
    max_param_delta = float(
        max(
            (layer_a.centers - layer_b.centers).abs().max().item(),
            (layer_a.omega - layer_b.omega).abs().max().item(),
            (layer_a.kappa_axis - layer_b.kappa_axis).abs().max().item(),
            (layer_a.weights - layer_b.weights).abs().max().item(),
        )
    )
    ev_b = _s7_eval(machine_b, rows)
    emitted_reference = [rec["got"] for rec in reference["train"]["records"]]  # type: ignore[index]
    emitted_shuffled = [rec["got"] for rec in ev_b["records"]]
    same_emissions = emitted_reference == emitted_shuffled
    gate_rc: object
    try:
        import audit_integrity_gate as gate

        gate_rc = int(gate.run_all_checks())
    except Exception as exc:  # pragma: no cover - 仅在门禁自身异常时触发
        gate_rc = f"error: {type(exc).__name__}: {exc}"
    return {
        "task": "zero_frequency_zero_order",
        "description": "语料倒序 + 每条复制 100 遍后重训：参数与真机输出必须逐 bit 一致",
        "corpus_size": len(shuffled),
        "unique_sequences": len(rows),
        "same_params_bitwise": same_params,
        "max_param_delta": max_param_delta,
        "same_emissions": same_emissions,
        "audit_gate_rc": gate_rc,
        "wall_seconds": audit_b["wall_seconds"],
        "pass": bool(same_params and max_param_delta == 0.0 and same_emissions and gate_rc == 0),
    }


def _exp_7(device: torch.device) -> Dict[str, object]:
    """Stage 7 总入口：T1 时序破缺 / T2 组合泛化 / T3 上下文分叉 / T4 零频次+门禁。"""
    started = time.time()
    t1 = _s7_t1(device)
    t2 = _s7_t2(device)
    t3 = _s7_t3(device)
    t4 = _s7_t4(device, t2)
    t2.pop("layer", None)  # 张量不入 report.json
    t2.pop("train_rows", None)  # 训练语料不重复落盘（T2 的 records 已足够对账）
    verdict = {
        "t1_order_sensitivity": bool(t1["pass"]),
        "t2_compositional_generalization": bool(t2["pass"]),
        "t3_context_bifurcation": bool(t3["pass"]),
        "t4_zero_frequency_zero_order_and_gate": bool(t4["pass"]),
    }
    verdict["all_pass"] = bool(all(verdict.values()))
    return {
        "T1_order_sensitivity": t1,
        "T2_compositional_generalization": t2,
        "T3_context_bifurcation": t3,
        "T4_zero_frequency_zero_order": t4,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }
