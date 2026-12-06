#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2.3 Stage 7 —— 纯 `stdin` 时序波包（Gap 1）+ 上下文流形分叉（Gap 2）
==============================================================================
四项逐层递进的**可证伪**压测，全部在真 `PenroseV2Machine`（int8 环面闭环 + 真 `StdioBus`
+ **原生** `run_episode` / `IDLE_WFI` 停机律，零外部节拍器）上跑：

  T1｜纯 stdin 时序破缺      —— 3 符号全部排列 → 只吐"读序第 2 个"（环面加法交换律必须被打破）
  T2｜零 Trie 组合泛化       —— (m,a,b) → (a==b)^m，扣 25% 整条序列做 held-out（合法组合切分）
  T3｜上下文流形分叉（Gap 2）—— 同一前缀 + 不同上下文 → 不同合法续写；裸前缀落回确定合法吸引盆；
                                 极微弱 `ctx_field` 微扰能否把轨线拨进另一条合法吸引盆（测阈值）
  T4｜零频次/零顺序 + 门禁   —— 乱序 + 100× 复制重训，参数与真机输出逐 bit 一致；AST 门禁通过

v2.2.3 相对 v2.2.2 的三处实验口径修正（都是**测量缺陷**，不是调参）：
  1. `_s7_drive` 的外部「3 拍/字节」硬节拍器已删除，改回原生 `run_episode`：机器自己在
     就绪态 `IDLE_WFI` 停机，同时顺带验收「空 stdin 停顿拍零漂移」；
  2. T2 的 held-out 由 `idx % 4 == 3`（把第 3 槽的符号 `5` **整列**剔除，等于考 OOV）改为
     Stage-5 W4 同口径的**合法组合切分**（每个符号都在 a / b 两槽出现过，只考未见组合）；
  3. T3 的微扰注入不再「额外插一拍 `tick()`」也不再硬编码 `axis=2`：改为 OverlayFS 会话级
     挂载，并沿**真实状态分离方向** `r₂(B) − r₂(A)` 与全部 14 根自由轴做方向扫描。
  4. 真机挂载改为 `ModularField(layer)`：环面步长的 int8 量化唯一由引擎 `torus_add`
     （模 256 群加法）执行。旧口径 `field_step(quantize_v=True)` 的 `clamp(±127)`
     **不是群同态**（`+191.8 ≡ −64` 被折成 `+127 ≠ −64`），会让训练侧 6/6 的真机侧
     退化为 0/6、56 拍永不 `IDLE_WFI`（证据：`experiment_log/v2_stage7/probe_modular_clamp_divergence.py`）。

铁律：本模块只读取真实模型输出并如实落盘，绝不注入任何合成状态、绝不修正乱码。
"""

from __future__ import annotations

import itertools
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from penrose_v2 import (
    BusState,
    PenroseV2Machine,
    PinSpec,
    PinTable,
    TorusWavepacketLayer,
    torus_diff,
)
from penrose_v2.sequence_trainer import (
    ModularField,
    SequenceWavepacketTrainer,
    build_sequence_pulse_table,
    sequence_data_value,
)
from tests.common import REPORT_ROOT  # noqa: F401  （与其他阶段保持同一报告根）

S7_DIM = 16
S7_PIN_RADIUS = 10.0
S7_FREE_DIMS: Tuple[int, ...] = tuple(range(2, S7_DIM))
S7_TRAINER_KWARGS: Dict[str, object] = {
    "dim": S7_DIM,
    "num_compute": 64,
    "num_emit": 16,
    "eta": 0.05,
    "steps_continuous": 1600,
    "steps_quantized": 400,
    "pin_radius": S7_PIN_RADIUS,
    "log_every": 300,
    "verbose": True,
}


def _s7_pin_table(
    alphabet_size: int, out_syms: Sequence[int], dim: int = S7_DIM, radius: float = S7_PIN_RADIUS
) -> PinTable:
    """
    硬件 MMIO 引脚表（零任务语义，只有两根总线）：

      * `<output>`：`dim0 = 0`（忙线静默）∧ `dim1 = data_level(y)`（数据线），其余维**通配**；
      * `<listen>`：`dim0 = 0` ∧ `dim1 = 0`（总线整体静默：忙线 0 且数据线 0）。

    **`<listen>` 必须同时掩码 `dim0` 与 `dim1`**：若只掩码 `dim0`，则在发射态
    （`dim1 = level ≠ 0`）它的掩码距离 `|e₀|` 会小于输出引脚的 `√(e₀²+(e₁-level)²)`，
    Top-1 被"听"抢走 ⇒ 机器永远不吐字节。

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
    # 量化口径统一：环面步长的 int8 卷绕只由引擎的 `torus_add`（模 256）执行，
    # 波包层只吐实数 Δh，与训练器 `_ste_round + torus_add` 口径逐 bit 同一。
    machine.attach_base_field(ModularField(layer))
    return machine


def _s7_episode(
    machine: PenroseV2Machine,
    inputs: Sequence[int],
    stall_after: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """
    真机**原生**闭环单回合：`run_episode` 逐字节推进到 `IDLE_WFI`。

    零外部节拍器、零手工排拍：每字节几拍完全由场自己决定（静默 3 拍 / 发射 4 拍）。
    同时统计全部 `IDLE_WFI` 拍的位移漂移（结构性真空 ⇒ 必须严格 0）与
    `stall_after` 插入的空 stdin 停顿拍漂移。
    """
    traffic = [int(x) for x in inputs]
    budget = 8 * (len(traffic) + 4)
    res = machine.run_episode(traffic, max_ticks=budget, stall_after=stall_after)
    trace = res["trace"]
    consumed = [int(info["consumed"]) for info in trace if info["consumed"] is not None]
    idle_drifts: List[float] = []
    ready_states: List[List[int]] = []
    for info in trace:
        if info["bus_state"] == BusState.IDLE_WFI.value:
            prev = torch.tensor(info["h_prev"], dtype=torch.int8)
            nxt = torch.tensor(info["h_next"], dtype=torch.int8)
            idle_drifts.append(float(torus_diff(nxt, prev).to(torch.float32).norm().item()))
            ready_states.append([int(x) for x in info["h_next"]])
    stall_drifts = [float(rec["drift"]) for rec in res["stall_records"]]
    return {
        "emitted": [int(x) for x in res["emitted"]],
        "consumed": consumed,
        "frame_ok": consumed == traffic,
        "ticks": int(res["ticks"]),
        "idle_beats": len(idle_drifts),
        "max_idle_drift": max(idle_drifts + [0.0]),
        "stall_beats": len(stall_drifts),
        "max_stall_drift": max(stall_drifts + [0.0]),
        "ready_states": ready_states,
        "final_h": [int(x) for x in res["final_h"]],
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


# 合法组合切分（Stage-5 W4 同口径）：每个符号在 a / b 两槽都出现在训练集里，
# held-out 只考「未见过的组合」。v2.2.2 的 `idx % 4 == 3` 会把第 3 槽的符号 5
# 整列剔除（24 条训练序列里 b 槽从未出现过 5），那是 OOV 检索而非组合泛化。
S7_HELDOUT_SEQUENCES: Tuple[Tuple[int, int, int], ...] = (
    (0, 4, 4),
    (1, 5, 5),
    (0, 2, 3),
    (1, 2, 3),
    (0, 3, 5),
    (1, 4, 2),
    (0, 5, 2),
    (1, 3, 4),
)


def _s7_task_compose() -> Dict[str, object]:
    """T2：W4 同族组合任务 (m,a,b) → y=(a==b)^m；a,b ∈ {2,3,4,5}，m ∈ {0,1}。"""
    rows: List[Dict[str, object]] = []
    for m in (0, 1):
        for a in (2, 3, 4, 5):
            for b in (2, 3, 4, 5):
                label = int((1 if a == b else 0) ^ m)
                rows.append({"inputs": [m, a, b], "targets": [None, None, label]})
    return {"name": "compose_eq_xor_m", "rows": rows, "alphabet": 6, "out_syms": [0, 1]}


def _s7_compose_split(
    rows: Sequence[Dict[str, object]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """合法组合切分：只在 held-out 序列表里剔除整条序列（每个符号仍在 a / b 两槽被训练）。"""
    held_keys = {tuple(int(v) for v in t) for t in S7_HELDOUT_SEQUENCES}
    train: List[Dict[str, object]] = []
    held: List[Dict[str, object]] = []
    for row in rows:
        key = tuple(int(v) for v in row["inputs"])  # type: ignore[index]
        (held if key in held_keys else train).append(row)
    return train, held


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
        rows.append(
            {"inputs": [ctx, 2, 3, 4], "targets": [None, None, int(suffix[0]), int(suffix[1])]}
        )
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
# 训练 / 真机评测 / 微扰探针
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
    idle_ok = 0
    for row in rows:
        want = [int(t) for t in row["targets"] if t is not None]  # type: ignore[index]
        res = _s7_episode(machine, row["inputs"])  # type: ignore[arg-type]
        got = list(res["emitted"])
        ok = got == want
        exact += int(ok)
        frames_ok += int(bool(res["frame_ok"]))
        idle_ok += int(float(res["max_idle_drift"]) == 0.0)
        slot_hit += sum(1 for k in range(min(len(got), len(want))) if got[k] == want[k])
        slot_total += len(want)
        records.append(
            {
                "inputs": list(row["inputs"]),  # type: ignore[index]
                "want": want,
                "got": got,
                "ok": bool(ok),
                "frame_ok": bool(res["frame_ok"]),
                "ticks": int(res["ticks"]),
                "max_idle_drift": float(res["max_idle_drift"]),
            }
        )
    return {
        "records": records,
        "exact": int(exact),
        "total": len(records),
        "exact_rate": round(exact / max(1, len(records)), 6),
        "slot_accuracy": round(slot_hit / max(1, slot_total), 6),
        "frames_ok": int(frames_ok),
        "idle_wfi_zero_drift": int(idle_ok),
    }


def _s7_ctx_field(
    center: torch.Tensor,
    amplitude: float,
    direction: torch.Tensor,
    dim: int = S7_DIM,
    device: torch.device = torch.device("cpu"),
) -> TorusWavepacketLayer:
    """
    上下文覆盖流形（OverlayFS 语义的单颗 0 维粒态）：在 `center` 邻域沿 `direction`
    给出 `amplitude` 的微弱位移。

    `ω ≡ 0` ⇒ 相位恒 0 ⇒ `Φ = [E², 0]`，故 `Δ = E²(h) · amplitude · direction`：
    完全局域、完全无激活函数、且**不含任何目标符号信息**（只有一个幅度和一个方向）。
    """
    field = TorusWavepacketLayer(dim, num_oblique=0, eta=0.05, device=str(device))
    field.append_packet(
        center=center.to(torch.float64),
        omega=torch.zeros(dim, dtype=torch.float64),
        kappa_axis=torch.full((dim,), 30.0, dtype=torch.float64),
        oblique_a=torch.zeros((0, dim), dtype=torch.float64),
        kappa_obl=torch.zeros((0,), dtype=torch.float64),
    )
    weights = torch.zeros((2, dim), dtype=torch.float64, device=field.device)
    weights[0, :] = float(amplitude) * direction.to(torch.float64)
    field.weights = weights
    return field


def _s7_torus_direction(source: Sequence[int], target: Sequence[int]) -> torch.Tensor:
    """`source → target` 的环面单位方向（欧氏归一化；零人工指定轴）。"""
    src = torch.tensor([int(x) for x in source], dtype=torch.int8)
    dst = torch.tensor([int(x) for x in target], dtype=torch.int8)
    delta = torus_diff(dst, src).to(torch.float64)
    norm = float(delta.norm().item())
    return torch.zeros_like(delta) if norm == 0.0 else delta / norm


def _s7_axis_direction(dim: int = S7_DIM, axis: int = 2, sign: float = 1.0) -> torch.Tensor:
    """单根自由轴的单位方向（方向扫描用，与任何任务语义无关）。"""
    vec = torch.zeros(dim, dtype=torch.float64)
    vec[int(axis)] = float(sign)
    return vec


def _s7_fork_probe(
    machine: PenroseV2Machine,
    inputs: Sequence[int],
    center: torch.Tensor,
    direction: torch.Tensor,
    amplitudes: Sequence[int],
) -> Tuple[List[Dict[str, object]], Optional[int]]:
    """
    会话级 OverlayFS 微扰扫描：整条回合挂载 `ctx_field`，测得**首个**能翻盆的幅度。

    不再插入任何额外拍：`ctx_field` 与 `base_field` 在真机里纯线性叠加（OverlayFS 语义），
    因此拍数、吞字节顺序与无扰动回合完全一致。
    """
    sweep: List[Dict[str, object]] = []
    flip: Optional[int] = None
    for amp in amplitudes:
        field = _s7_ctx_field(center, float(amp), direction)
        machine.attach_ctx_field(ModularField(field))
        res = _s7_episode(machine, inputs)
        machine.attach_ctx_field(None)
        got = [int(x) for x in res["emitted"]]
        sweep.append({"amplitude": int(amp), "emitted": got, "frame_ok": bool(res["frame_ok"])})
        if int(amp) > 0 and got == [1, 1] and flip is None:
            flip = int(amp)
    return sweep, flip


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
        "max_ready_field_norm": audit["max_ready_field_norm"],
        "max_ready_step_residual": audit["max_ready_step_residual"],
        "wfi_exact": audit["wfi_exact"],
        "machine": ev,
        "wall_seconds": audit["wall_seconds"],
        "pass": bool(
            int(ev["exact"]) == int(ev["total"]) == 6
            and int(ev["frames_ok"]) == 6
            and int(ev["idle_wfi_zero_drift"]) == 6
            and bool(audit["wfi_exact"])
        ),
    }


# ---------------------------------------------------------------------------- #
# T2｜零 Trie 组合泛化（25% 整条序列 held-out，合法组合切分）
# ---------------------------------------------------------------------------- #
def _s7_t2(device: torch.device) -> Dict[str, object]:
    task = _s7_task_compose()
    rows: List[Dict[str, object]] = list(task["rows"])  # type: ignore[arg-type]
    train, held = _s7_compose_split(rows)
    _, layer, audit, machine = _s7_train(task, device, rows=train)
    ev_train = _s7_eval(machine, train)
    ev_held = _s7_eval(machine, held)
    return {
        "task": task["name"],
        "description": "(m,a,b) → (a==b)^m；8 条未见组合从未参与训练（合法组合切分，非 OOV）",
        "held_out_sequences": [list(t) for t in S7_HELDOUT_SEQUENCES],
        "num_train": len(train),
        "num_held": len(held),
        "train_symbols_slot_a": sorted({int(r["inputs"][1]) for r in train}),  # type: ignore[index]
        "train_symbols_slot_b": sorted({int(r["inputs"][2]) for r in train}),  # type: ignore[index]
        "audit_exact": audit["train_exact_sequences"],
        "max_ready_field_norm": audit["max_ready_field_norm"],
        "max_ready_step_residual": audit["max_ready_step_residual"],
        "train": ev_train,
        "held_out": ev_held,
        "layer": layer,
        "train_rows": train,
        "wall_seconds": audit["wall_seconds"],
        "pass": bool(
            int(ev_train["exact"]) == len(train)
            and int(ev_train["frames_ok"]) == len(train)
            and int(ev_held["exact"]) == len(held)
            and int(ev_held["frames_ok"]) == len(held)
        ),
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
    # 裸前缀回合顺带插入空 stdin 停顿拍，验收 `<listen>` 不动点零漂移
    base = _s7_episode(machine, bare, stall_after=[2])
    bare_emitted = [int(x) for x in base["emitted"]]
    bare_legal = bare_emitted in ([0, 0], [1, 1])
    zeros = [0] * S7_DIM
    ready_a = list(ev_a["ready_states"])
    ready_b = list(ev_b["ready_states"])
    ready_base = list(base["ready_states"])
    prefix_a = [int(x) for x in ready_a[1]] if len(ready_a) > 1 else zeros
    prefix_b = [int(x) for x in ready_b[1]] if len(ready_b) > 1 else zeros
    bare_prefix = [int(x) for x in ready_base[1]] if len(ready_base) > 1 else zeros
    center = torch.tensor(bare_prefix, dtype=torch.int8)
    direction = _s7_torus_direction(prefix_a, prefix_b)
    aligned_sweep, flip_aligned = _s7_fork_probe(
        machine, bare, center, direction, (0, 1, 2, 3, 4, 6, 8, 12, 16, 24)
    )
    axis_scan: List[Dict[str, object]] = []
    axis_amplitudes = (4, 8, 16, 24, 32, 48)
    for axis in S7_FREE_DIMS:
        for sign in (1.0, -1.0):
            sweep, flip = _s7_fork_probe(
                machine,
                bare,
                center,
                _s7_axis_direction(S7_DIM, int(axis), float(sign)),
                axis_amplitudes,
            )
            axis_scan.append(
                {
                    "axis": int(axis),
                    "sign": float(sign),
                    "flip_amplitude": flip,
                    "emitted_at_max": sweep[-1]["emitted"] if sweep else [],
                }
            )
    axis_flips = [row for row in axis_scan if row["flip_amplitude"] is not None]
    return {
        "task": task["name"],
        "description": "共享前缀 (2,3) 由上下文决定续写；无分支维、无 per-suffix 特例",
        "audit_exact": audit["train_exact_sequences"],
        "max_ready_field_norm": audit["max_ready_field_norm"],
        "max_ready_step_residual": audit["max_ready_step_residual"],
        "context_a": {
            "inputs": ctx_a,
            "emitted": [int(x) for x in ev_a["emitted"]],
            "ticks": int(ev_a["ticks"]),
        },
        "context_b": {
            "inputs": ctx_b,
            "emitted": [int(x) for x in ev_b["emitted"]],
            "ticks": int(ev_b["ticks"]),
        },
        "bare_prefix": {
            "inputs": bare,
            "emitted": bare_emitted,
            "legal": bool(bare_legal),
            "max_stall_drift": float(base["max_stall_drift"]),
            "max_idle_drift": float(base["max_idle_drift"]),
        },
        "prefix_state_a": prefix_a,
        "prefix_state_b": prefix_b,
        "prefix_separation_norm": round(
            float(
                torus_diff(
                    torch.tensor(prefix_b, dtype=torch.int8),
                    torch.tensor(prefix_a, dtype=torch.int8),
                )
                .to(torch.float64)
                .norm()
                .item()
            ),
            4,
        ),
        "ctx_center_state": bare_prefix,
        "aligned_sweep": aligned_sweep,
        "flip_amplitude_aligned": flip_aligned,
        "axis_scan": axis_scan,
        "axis_flip_count": len(axis_flips),
        "axis_flip_min": min(
            (int(row["flip_amplitude"]) for row in axis_flips), default=None  # type: ignore[arg-type]
        ),
        "pulse_amplitude": 32,
        "wall_seconds": audit["wall_seconds"],
        "pass": bool(
            [int(x) for x in ev_a["emitted"]] == [0, 0]
            and [int(x) for x in ev_b["emitted"]] == [1, 1]
            and bare_legal
            and flip_aligned is not None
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





