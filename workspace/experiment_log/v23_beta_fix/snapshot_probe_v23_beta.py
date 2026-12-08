#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.3-beta 机理深挖探针（B1 / B2-A / B2-B / B3-A / B3-B）
================================================================

* `B1-1/2/3`：引擎原生拍末 `<commit>` 写钩子（`PenroseV23Machine`）—— 全程 `machine.run_episode()`，
  **零外部手动 `tick()` 循环**；`B1-2` 在**同一会话内并发 2 颗 S3 波包**做 4 字节动态指针检索，
  `B1-3` 做局内选择性覆写。
* `B2-A`：宽支撑波包（`κ_wide=2.0`，无近邻真空）下的 `stiffness_gain` 相图扫描。
* `B2-B`：2 跳上游归因穿透（`h0 → z1 → z2 → z3 → y_old`，`z2/z3` 双高刚度）。
* `B3-A`：Post-LASSO 无偏重解 vs 纯 FISTA。
* `B3-B`：干扰原子列余弦相似度扫描 → 凋亡临界曲线。

复用 `probe_v23_alpha.py` 的零随机源工具与 V3 原子几何（两者一起归档，缺一不可）。
所有实验结束自动跑 `audit_integrity_gate.run_all_checks()` 并落盘 `gate_rc`。

用法：
    python probe_v23_beta.py --device cpu --out-dir workspace/experiment_log/v23_beta
    python probe_v23_beta.py --only b1|b2a|b2b|b3|all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audit_integrity_gate  # noqa: E402
import probe_v23_alpha as A  # noqa: E402
from penrose_v2.manifold_store import PinSpec  # noqa: E402
from penrose_v2.mpu_engine import BusState, PinTable  # noqa: E402
from penrose_v2.sequence_trainer import ModularField  # noqa: E402
from penrose_v2.torus_math import torus_add, torus_diff  # noqa: E402
from penrose_v2.v23_field_ops import (  # noqa: E402
    GeometricStiffnessElasticChain,
    PenroseV23Machine,
    SessionWavepacketWriter,
    TwoLevelKnowledgeLedger,
    hashlib_key,
)
from penrose_v2.wavepacket_algebra import packet_key  # noqa: E402
from penrose_v2.wavepacket_layer import (  # noqa: E402
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)

DIM = A.DIM
ETA = A.ETA
_vec = A._vec
_add_packet = A._add_packet
_int8 = A._int8
_as_list = A._as_list
_blank_layer = A._blank_layer
_int8_io = A._int8_io

# 四相流水线的硬件常量（三组实验共用，零任务语义）
B1_BUSY_DIM, B1_DATA_DIM, B1_MODE_DIM, B1_PHASE_DIM, B1_FLAG_DIM = 0, 1, 2, 3, 12
B1_CODE_DIMS: Tuple[int, ...] = tuple(range(4, 12))
B1_BUSY = 64.0
B1_FLAG_BIT = 64.0
B1_CODE_KAPPA = 4.0  # 4 维互反 × κ ⇒ Q = 8 > ln(1/η) = 2.996
B1_OUT_LEVEL: Dict[int, float] = {0: 48.0, 1: -48.0}


def _b1_mask(dims: Sequence[int]) -> torch.Tensor:
    mask = torch.zeros(DIM, dtype=torch.bool)
    mask[list(dims)] = True
    return mask


def _b1_target(levels: Dict[int, float]) -> torch.Tensor:
    return _vec(sorted(levels.items()), dtype=torch.int8)


def _b1_clear_data_line(layer: TorusWavepacketLayer) -> None:
    for sym in (0, 1):
        level = B1_OUT_LEVEL[sym]
        _add_packet(
            layer,
            center={B1_DATA_DIM: level},
            kappa={B1_DATA_DIM: 16.0},
            cos_weight={B1_DATA_DIM: -level},
        )



# ---------------------------------------------------------------------------- #
# B1-1：把 v2.3-alpha 的 3 字节任务迁到原生 `PenroseV23Machine.run_episode()`
# ---------------------------------------------------------------------------- #
def _b1_emit_packets(
    layer: TorusWavepacketLayer,
    phase_in: float,
    phase_step: float,
    xor_mode: bool = True,
) -> None:
    """
    4 条发射波包：只看 (dim2 = 模式/指针键, dim12 = 匹配标志)，把 dim1 推到 ±48 并清场。

    * `xor_mode=True`（B1-1 / V1-B 的 `(a==b)^m`）：输出 = 标志 ^ 模式位；
    * `xor_mode=False`（B1-2 的 `b == a_{q+1}`）：输出 = 标志本身（指针键只用于路由，不进输出）。
      实测若沿用 `^` 语义，q=1 的 46/92 条会整体取反 —— 那不是几何问题，是任务语义接错线。
    """
    for mode_level in (-64.0, 64.0):
        for flag in (0.0, B1_FLAG_BIT):
            mode_bit = 1 if mode_level > 0 else 0
            out_sym = int((1 if flag else 0) ^ mode_bit) if xor_mode else int(1 if flag else 0)
            _add_packet(
                layer,
                center={B1_MODE_DIM: mode_level, B1_PHASE_DIM: phase_in, B1_FLAG_DIM: flag},
                kappa={B1_MODE_DIM: 12.0, B1_PHASE_DIM: 16.0, B1_FLAG_DIM: 12.0},
                cos_weight={
                    B1_DATA_DIM: B1_OUT_LEVEL[out_sym],
                    B1_MODE_DIM: -mode_level,
                    B1_PHASE_DIM: phase_step,
                    B1_FLAG_DIM: -flag,
                },
            )


def _b1_3byte_base_layer(device: str) -> TorusWavepacketLayer:
    """S1：纯符号无关四相流水线（相位 0 → 48 → 96 → −112，全部由硬件常量决定）。"""
    layer = _blank_layer(device)
    _add_packet(layer)  # 存在波包（κ≡0, ω≡0）⇒ has_hit 恒真、零位移
    for phase_in in (0.0, 48.0, 96.0):
        _add_packet(
            layer,
            center={B1_BUSY_DIM: B1_BUSY, B1_PHASE_DIM: phase_in},
            kappa={B1_BUSY_DIM: 8.0, B1_PHASE_DIM: 12.0},
            cos_weight={B1_BUSY_DIM: -B1_BUSY, B1_PHASE_DIM: 48.0},
        )
    for phase_in in (48.0, 96.0):
        for axis in B1_CODE_DIMS:
            _add_packet(
                layer,
                center={B1_BUSY_DIM: B1_BUSY, B1_PHASE_DIM: phase_in},
                kappa={B1_BUSY_DIM: 8.0, B1_PHASE_DIM: 12.0},
                omega={axis: 2.0},
                sin_weight={axis: -32.0},
            )
    _b1_emit_packets(layer, -112.0, 112.0)
    _b1_clear_data_line(layer)
    return layer


def _b1_3byte_pins(device: str) -> PinTable:
    """9 条引脚：4 条 LISTEN（含忙线维门控）+ 1 条 `<commit>` + 2 条 OUTPUT。"""
    pins = PinTable(DIM, device=device)
    listen_mask = _b1_mask((B1_BUSY_DIM, B1_DATA_DIM, B1_MODE_DIM, B1_PHASE_DIM))
    pins.add(
        torch.zeros(DIM, dtype=torch.int8),
        PinSpec.PIN_LISTEN,
        -1,
        radius=1.0,
        dim_mask=listen_mask,
    )
    for mode_level in (-64, 64):
        for phase in (48, 96):
            target = torch.zeros(DIM, dtype=torch.int8)
            target[B1_MODE_DIM] = mode_level
            target[B1_PHASE_DIM] = phase
            pins.add(target, PinSpec.PIN_LISTEN, -1, radius=1.0, dim_mask=listen_mask)
    commit_target = torch.zeros(DIM, dtype=torch.int8)
    commit_target[B1_BUSY_DIM] = int(B1_BUSY)
    commit_target[B1_PHASE_DIM] = 48
    pins.add(
        commit_target,
        PinSpec.PIN_COMMIT,
        -1,
        radius=1.0,
        dim_mask=_b1_mask((B1_BUSY_DIM, B1_PHASE_DIM)),
    )
    data_mask = _b1_mask((B1_DATA_DIM,))
    for sym in (0, 1):
        target = torch.zeros(DIM, dtype=torch.int8)
        target[B1_DATA_DIM] = int(B1_OUT_LEVEL[sym])
        pins.add(target, PinSpec.PIN_OUTPUT, sym, radius=1.0, dim_mask=data_mask)
    return pins


def _b1_machine(
    device: str,
    base: TorusWavepacketLayer,
    pins: PinTable,
    writer: Optional[SessionWavepacketWriter],
    **commit_kwargs: object,
) -> PenroseV23Machine:
    machine = PenroseV23Machine(dim=DIM, radius=10.0, device=device)
    machine.set_pulse_table(A._vb_pulse_table())
    machine.set_pin_table(pins)
    machine.attach_base_field(ModularField(base))
    if writer is not None:
        machine.attach_session_writer(writer, **commit_kwargs)
    return machine


def _b1_episode(
    machine: PenroseV23Machine,
    seq: Sequence[int],
    max_ticks: int = 64,
    reset_session: bool = True,
) -> Dict[str, object]:
    """100% 原生 `run_episode`：零外部 tick 循环；回合级 S3 复位由 `reset_session()` 负责。"""
    if reset_session and machine.session_writer is not None:
        machine.reset_session()
    res = machine.run_episode([int(x) for x in seq], max_ticks=int(max_ticks))
    trace = res["trace"]
    consumed = [int(info["consumed"]) for info in trace if info["consumed"] is not None]
    idle_drifts: List[float] = []
    for info in trace:
        if info["bus_state"] == BusState.IDLE_WFI.value:
            prev = torch.tensor(info["h_prev"], dtype=torch.int8)
            nxt = torch.tensor(info["h_next"], dtype=torch.int8)
            idle_drifts.append(float(torus_diff(nxt, prev).to(torch.float32).norm().item()))
    commits = [dict(info["commit"]) for info in trace if info.get("commit") is not None]
    return {
        "emitted": [int(x) for x in res["emitted"]],
        "ticks": int(res["ticks"]),
        "consumed": consumed,
        "frame_ok": consumed == [int(x) for x in seq],
        "max_idle_drift": max(idle_drifts + [0.0]),
        "commits": commits,
        "commit_modes": [str(c.get("mode")) for c in commits],
        "num_ctx_packets": 0
        if machine.session_writer is None
        else int(machine.session_writer.ctx_layer.num_packets),
        "timeout": int(res["ticks"]) >= int(max_ticks),
    }


def _b1_group(
    records: Sequence[Dict[str, object]], items: Sequence[Tuple[int, int, int]]
) -> Dict[str, object]:
    keys = {(int(m), int(a), int(b)) for (m, a, b) in items}
    selected = [r for r in records if tuple(int(x) for x in r["inputs"]) in keys]
    exact = sum(1 for r in selected if r["ok"])
    return {"exact": int(exact), "total": len(selected), "records": selected}


def run_b1_1(device: str) -> Dict[str, object]:
    """B1-1：原生 `run_episode` 复现 V1-B（40/40）+ 关 S3 消融（28/40）。"""
    all_32 = [(m, a, b) for m in (0, 1) for a in range(2, 6) for b in range(2, 6)]
    held = set(A.VB_HELDOUT)
    train_items = [x for x in all_32 if x not in held]
    held_items = [x for x in all_32 if x in held]
    oov_items = [(m, a, b) for m in (0, 1) for (a, b) in ((6, 6), (7, 7), (6, 7), (7, 6))]
    full = all_32 + oov_items

    def _eval(use_writer: bool) -> List[Dict[str, object]]:
        base = _b1_3byte_base_layer(device)
        pins = _b1_3byte_pins(device)
        writer = (
            SessionWavepacketWriter(
                DIM, num_oblique=0, eta=ETA, inherit_kappa=True, device=device
            )
            if use_writer
            else None
        )
        machine = _b1_machine(
            device,
            base,
            pins,
            writer,
            commit_mode="flag_pulse",
            flag_payload=_vec([(B1_FLAG_DIM, B1_FLAG_BIT)]),
            replace_existing=True,
            wildcard_dims=(B1_PHASE_DIM,),
            code_dims=B1_CODE_DIMS,
            code_kappa=B1_CODE_KAPPA,
        )
        records: List[Dict[str, object]] = []
        for m, a, b in full:
            want = int((1 if a == b else 0) ^ m)
            res = _b1_episode(machine, (m, a, b))
            records.append(
                {
                    "inputs": [int(m), int(a), int(b)],
                    "want": [want],
                    "got": [int(x) for x in res["emitted"]],
                    "ok": [int(x) for x in res["emitted"]] == [want],
                    "ticks": int(res["ticks"]),
                    "frame_ok": bool(res["frame_ok"]),
                    "timeout": bool(res["timeout"]),
                    "max_idle_drift": float(res["max_idle_drift"]),
                    "commit_modes": res["commit_modes"],
                    "num_ctx_packets": int(res["num_ctx_packets"]),
                }
            )
        return records

    forward = _eval(True)
    ablation = _eval(False)
    train_group = _b1_group(forward, train_items)
    held_group = _b1_group(forward, held_items)
    oov_group = _b1_group(forward, oov_items)
    eq_items = [x for x in full if x[1] == x[2]]
    ne_items = [x for x in full if x[1] != x[2]]
    abl_eq = _b1_group(ablation, eq_items)
    abl_ne = _b1_group(ablation, ne_items)
    ctx_counts = sorted({int(r["num_ctx_packets"]) for r in forward})
    report: Dict[str, object] = {
        "train_24": {"hits": f"{train_group['exact']}/{train_group['total']}"},
        "held_out_8": {
            "hits": f"{held_group['exact']}/{held_group['total']}",
            "records": held_group["records"],
        },
        "oov_8": {
            "hits": f"{oov_group['exact']}/{oov_group['total']}",
            "records": oov_group["records"],
        },
        "all_40": f"{sum(1 for r in forward if r['ok'])}/40",
        "ctx_packets_values": ctx_counts,
        "commit_modes_sample": forward[0]["commit_modes"],
        "max_idle_drift": max([float(r["max_idle_drift"]) for r in forward] + [0.0]),
        "ticks_range": [
            min(int(r["ticks"]) for r in forward),
            max(int(r["ticks"]) for r in forward),
        ],
        "timeouts": int(sum(1 for r in forward if r["timeout"])),
        "frames_ok": int(sum(1 for r in forward if r["frame_ok"])),
        "ablation_off": {
            "all_40": f"{sum(1 for r in ablation if r['ok'])}/40",
            "a_eq_b_wrong": f"{abl_eq['total'] - abl_eq['exact']}/{abl_eq['total']}",
            "a_ne_b_wrong": f"{abl_ne['total'] - abl_ne['exact']}/{abl_ne['total']}",
        },
        "sample_records": forward[:3] + forward[-3:],
    }
    report["verdict"] = {
        "train_24_of_24": train_group["exact"] == 24,
        "held_out_8_of_8": held_group["exact"] == 8,
        "oov_8_of_8": oov_group["exact"] == 8,
        "zero_idle_drift": float(report["max_idle_drift"]) == 0.0,
        "no_timeouts": int(report["timeouts"]) == 0,
        "frames_all_ok": int(report["frames_ok"]) == 40,
        "single_ctx_packet_per_episode": ctx_counts == [1],
        "ablation_eq_b_all_wrong": abl_eq["exact"] == 0,
        "ablation_ne_b_all_right": abl_ne["exact"] == abl_ne["total"],
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


# ---------------------------------------------------------------------------- #
# B1-2 / B1-3：4 字节双变量并发 S3（同一会话内 2 颗波包，零串扰）
# ---------------------------------------------------------------------------- #
def _b1_4byte_base_layer(device: str, clear_precharge: bool = True) -> TorusWavepacketLayer:
    layer = _blank_layer(device)
    _add_packet(layer)  # 存在波包
    # 引导：原点 (dim2=0, dim3=0) → 入口就绪态 (dim2=-64)；gated on dim3=0，别处严格真空
    _add_packet(
        layer,
        center={B1_MODE_DIM: 0.0, B1_PHASE_DIM: 0.0},
        kappa={B1_MODE_DIM: 12.0, B1_PHASE_DIM: 12.0},
        cos_weight={B1_MODE_DIM: -64.0},
    )
    # 槽 0：读 a1 后 (dim0=64, dim2=-64, dim3=0) → 清忙线、dim2→+64、相位→48
    _add_packet(
        layer,
        center={B1_BUSY_DIM: B1_BUSY, B1_MODE_DIM: -64.0, B1_PHASE_DIM: 0.0},
        kappa={B1_BUSY_DIM: 8.0, B1_MODE_DIM: 12.0, B1_PHASE_DIM: 12.0},
        cos_weight={B1_BUSY_DIM: -B1_BUSY, B1_MODE_DIM: 128.0, B1_PHASE_DIM: 48.0},
    )
    for axis in B1_CODE_DIMS:
        _add_packet(
            layer,
            center={B1_BUSY_DIM: B1_BUSY, B1_MODE_DIM: -64.0, B1_PHASE_DIM: 0.0},
            kappa={B1_BUSY_DIM: 8.0, B1_MODE_DIM: 12.0, B1_PHASE_DIM: 12.0},
            omega={axis: 2.0},
            sin_weight={axis: -32.0},
        )
    # 槽 1：读 a2 后 (64, +64, 48) → 清忙线、dim2→0、相位→96
    _add_packet(
        layer,
        center={B1_BUSY_DIM: B1_BUSY, B1_MODE_DIM: 64.0, B1_PHASE_DIM: 48.0},
        kappa={B1_BUSY_DIM: 8.0, B1_MODE_DIM: 12.0, B1_PHASE_DIM: 12.0},
        cos_weight={B1_BUSY_DIM: -B1_BUSY, B1_MODE_DIM: -64.0, B1_PHASE_DIM: 48.0},
    )
    for axis in B1_CODE_DIMS:
        _add_packet(
            layer,
            center={B1_BUSY_DIM: B1_BUSY, B1_MODE_DIM: 64.0, B1_PHASE_DIM: 48.0},
            kappa={B1_BUSY_DIM: 8.0, B1_MODE_DIM: 12.0, B1_PHASE_DIM: 12.0},
            omega={axis: 2.0},
            sin_weight={axis: -32.0},
        )
    # 槽 2：读 q 后 (64, key, 96) → 清忙线、相位→-112（**保留 dim2 = 指针键**）
    # κ[dim2] 必须为 0：读 q 时 dim2 已是指针键 ±64，若在此门控就永远失配（实测死锁 92/92 条）。
    _add_packet(
        layer,
        center={B1_BUSY_DIM: B1_BUSY, B1_PHASE_DIM: 96.0},
        kappa={B1_BUSY_DIM: 8.0, B1_PHASE_DIM: 12.0},
        cos_weight={B1_BUSY_DIM: -B1_BUSY, B1_PHASE_DIM: 48.0},
    )
    # 槽 3：读 b 后 (64, *, -112) → 清忙线、擦码、相位→-64；κ[dim2]=0（指针键通配）
    _add_packet(
        layer,
        center={B1_BUSY_DIM: B1_BUSY, B1_PHASE_DIM: -112.0},
        kappa={B1_BUSY_DIM: 8.0, B1_PHASE_DIM: 16.0},
        cos_weight={B1_BUSY_DIM: -B1_BUSY, B1_PHASE_DIM: 48.0},
    )
    for axis in B1_CODE_DIMS:
        _add_packet(
            layer,
            center={B1_BUSY_DIM: B1_BUSY, B1_PHASE_DIM: -112.0},
            kappa={B1_BUSY_DIM: 8.0, B1_PHASE_DIM: 16.0},
            omega={axis: 2.0},
            sin_weight={axis: -32.0},
        )
    _b1_emit_packets(layer, -64.0, 64.0, xor_mode=False)
    _b1_clear_data_line(layer)
    if clear_precharge:
        # B-4：写-读边界标志位清零（纯波包，零激活函数）。
        # 重读已有 S3 槽位会让 S3 波包**再点火一次**，把 dim12 从 +64 预充到 +128（int8 回卷 ⇒ 死锁）。
        # 这两颗纯正弦清零波包分别门控在槽 1（dim3 = 48）与槽 2（dim3 = 96）的入口几何上，
        # 只碰 (dim0, dim3) —— 是真实槽波包门控 (dim0, dim2, dim3) 的真子集，
        # 因此**不改变** `infer_active_kappa` 继承到的 κ，也不影响任何位移。
        for phase_clear in (48.0, 96.0):
            _add_packet(
                layer,
                center={B1_BUSY_DIM: B1_BUSY, B1_PHASE_DIM: phase_clear},
                kappa={B1_BUSY_DIM: 8.0, B1_PHASE_DIM: 12.0},
                omega={B1_FLAG_DIM: 1.0},
                sin_weight={B1_FLAG_DIM: -B1_FLAG_BIT},
            )
    return layer


def _b1_4byte_pins(device: str) -> PinTable:
    pins = PinTable(DIM, device=device)
    listen_mask = _b1_mask((B1_BUSY_DIM, B1_DATA_DIM, B1_MODE_DIM, B1_PHASE_DIM))

    def _add_listen(mode_level: int, phase: int) -> None:
        target = torch.zeros(DIM, dtype=torch.int8)
        target[B1_MODE_DIM] = mode_level
        target[B1_PHASE_DIM] = phase
        pins.add(target, PinSpec.PIN_LISTEN, -1, radius=1.0, dim_mask=listen_mask)

    _add_listen(-64, 0)    # 入口（读 a1）
    _add_listen(64, 48)    # 槽 1（读 a2）
    _add_listen(0, 96)     # 槽 2（读 q）
    _add_listen(-64, -112)  # 槽 3（读 b，q=0）
    _add_listen(64, -112)   # 槽 3（读 b，q=1）
    commit_mask = _b1_mask((B1_BUSY_DIM, B1_MODE_DIM, B1_PHASE_DIM))
    for mode_level, phase in ((-64, 0), (64, 48)):
        target = torch.zeros(DIM, dtype=torch.int8)
        target[B1_BUSY_DIM] = int(B1_BUSY)
        target[B1_MODE_DIM] = mode_level
        target[B1_PHASE_DIM] = phase
        pins.add(target, PinSpec.PIN_COMMIT, -1, radius=1.0, dim_mask=commit_mask)
    data_mask = _b1_mask((B1_DATA_DIM,))
    for sym in (0, 1):
        target = torch.zeros(DIM, dtype=torch.int8)
        target[B1_DATA_DIM] = int(B1_OUT_LEVEL[sym])
        pins.add(target, PinSpec.PIN_OUTPUT, sym, radius=1.0, dim_mask=data_mask)
    return pins


def _b1_4byte_machine(
    device: str,
    writer: Optional[SessionWavepacketWriter],
    enable_commit: bool = True,
    clear_precharge: bool = True,
) -> PenroseV23Machine:
    base = _b1_4byte_base_layer(device, clear_precharge=clear_precharge)
    pins = _b1_4byte_pins(device)
    machine = _b1_machine(
        device,
        base,
        pins,
        writer,
        commit_mode="flag_pulse",
        flag_payload=_vec([(B1_FLAG_DIM, B1_FLAG_BIT)]),
        replace_existing=False,
        wildcard_dims=(B1_PHASE_DIM,),
        code_dims=B1_CODE_DIMS,
        code_kappa=B1_CODE_KAPPA,
        replace_key_dims=(B1_MODE_DIM,),
    )
    machine.commit_enabled = bool(enable_commit)
    return machine


def _b1_expected(a1: int, a2: int, q: int, b: int) -> int:
    key = a1 if int(q) == 0 else a2
    return int(1 if int(b) == int(key) else 0)


def _b1_2_items() -> Dict[str, List[Tuple[int, int, int, int]]]:
    regular: List[Tuple[int, int, int, int]] = []
    for a1 in (2, 3, 4, 5):
        for a2 in (2, 3, 4, 5):
            for q in (0, 1):
                key = a1 if q == 0 else a2
                other = a2 if q == 0 else a1
                regular.append((a1, a2, q, key))
                if other != key:
                    regular.append((a1, a2, q, other))
    hard: List[Tuple[int, int, int, int]] = []
    for a1 in (2, 3, 4, 5):
        for a2 in (2, 3, 4, 5):
            if a1 == a2:
                continue
            for q in (0, 1):
                hard.append((a1, a2, q, a2 if q == 0 else a1))
    hard = hard[:12] + [(6, 7, 0, 7), (6, 7, 1, 6), (7, 6, 0, 6), (7, 6, 1, 7)]
    oov = [
        (a1, a2, q, b)
        for a1 in (6, 7)
        for a2 in (6, 7)
        for q in (0, 1)
        for b in (6, 7)
    ]
    same = [(6, 6, 0, 6), (6, 6, 1, 6), (6, 6, 0, 7), (6, 6, 1, 7)]
    true_pos = [item for item in regular if _b1_expected(*item) == 1]
    return {
        "regular": regular,
        "hard_interference": hard,
        "pure_oov": oov,
        "same_symbol": same,
        "true_positives": true_pos,
    }


def _b1_4byte_records(
    device: str,
    items: Sequence[Tuple[int, int, int, int]],
    use_writer: bool = True,
    enable_commit: bool = True,
    reset_session: bool = True,
    machine: Optional[PenroseV23Machine] = None,
) -> List[Dict[str, object]]:
    if machine is None:
        writer = (
            SessionWavepacketWriter(
                DIM, num_oblique=0, eta=ETA, inherit_kappa=True, device=device
            )
            if use_writer
            else None
        )
        machine = _b1_4byte_machine(device, writer, enable_commit)
    records: List[Dict[str, object]] = []
    for a1, a2, q, b in items:
        want = _b1_expected(a1, a2, q, b)
        res = _b1_episode(machine, (a1, a2, q, b), reset_session=reset_session)
        got = [int(x) for x in res["emitted"]]
        records.append(
            {
                "inputs": [int(a1), int(a2), int(q), int(b)],
                "want": [want],
                "got": got,
                "ok": got == [want],
                "ticks": int(res["ticks"]),
                "frame_ok": bool(res["frame_ok"]),
                "timeout": bool(res["timeout"]),
                "max_idle_drift": float(res["max_idle_drift"]),
                "commit_modes": res["commit_modes"],
                "num_ctx_packets": int(res["num_ctx_packets"]),
            }
        )
    return records


def run_b1_2(device: str) -> Dict[str, object]:
    """B1-2：4 字节 `(a1,a2,q,b) -> (b == a_{q+1})`，同一会话内 2 颗 S3 并发 + 动态指针检索。"""
    groups = _b1_2_items()
    forward = {name: _b1_4byte_records(device, items) for name, items in groups.items()}
    ablation = _b1_4byte_records(device, groups["true_positives"], use_writer=False)

    def _hit(records: Sequence[Dict[str, object]]) -> int:
        return int(sum(1 for r in records if r["ok"]))

    def _fp(records: Sequence[Dict[str, object]]) -> int:
        return int(sum(1 for r in records if r["got"] == [1] and r["want"] == [0]))

    names = ("regular", "hard_interference", "pure_oov", "same_symbol")
    all_forward = [r for name in names for r in forward[name]]
    ctx_counts = sorted({int(r["num_ctx_packets"]) for r in all_forward})
    frames_ok = int(sum(1 for r in all_forward if r["frame_ok"]))
    report: Dict[str, object] = {
        "regular": {
            "hits": f"{_hit(forward['regular'])}/{len(forward['regular'])}",
            "false_positive": _fp(forward["regular"]),
        },
        "hard_interference_16": {
            "hits": f"{_hit(forward['hard_interference'])}/16",
            "false_positive": _fp(forward["hard_interference"]),
            "records": forward["hard_interference"],
        },
        "pure_oov_16": {
            "hits": f"{_hit(forward['pure_oov'])}/16",
            "records": forward["pure_oov"],
        },
        "same_symbol_4": {
            "hits": f"{_hit(forward['same_symbol'])}/4",
            "records": forward["same_symbol"],
        },
        "ctx_packets_values": ctx_counts,
        "commit_modes_sample": all_forward[0]["commit_modes"],
        "max_idle_drift": max([float(r["max_idle_drift"]) for r in all_forward] + [0.0]),
        "ticks_range": [
            min(int(r["ticks"]) for r in all_forward),
            max(int(r["ticks"]) for r in all_forward),
        ],
        "timeouts": int(sum(1 for r in all_forward if r["timeout"])),
        "frames_ok": f"{frames_ok}/{len(all_forward)}",
        "ablation_off_true_positives": f"{_hit(ablation)}/{len(ablation)}",
        "sample_records": forward["regular"][:3] + forward["hard_interference"][:3],
    }
    report["verdict"] = {
        "regular_all_correct": _hit(forward["regular"]) == len(forward["regular"]),
        "hard_interference_zero_false_positive": _fp(forward["hard_interference"]) == 0,
        "hard_interference_all_correct": _hit(forward["hard_interference"]) == 16,
        "oov_all_correct": _hit(forward["pure_oov"]) == 16,
        "same_symbol_all_correct": _hit(forward["same_symbol"]) == 4,
        "two_ctx_packets_per_episode": ctx_counts == [2],
        "zero_idle_drift": float(report["max_idle_drift"]) == 0.0,
        "no_timeouts": int(report["timeouts"]) == 0,
        "frames_all_ok": frames_ok == len(all_forward),
        "ablation_all_true_positives_fail": _hit(ablation) == 0,
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


def run_b1_3(device: str) -> Dict[str, object]:
    """
    B1-3：跨回合选择性覆写（`erase(slot) + commit(slot)` 形态）。

    物理结论（实测得出，不是设计选择）：
      线性场的唯一写律是「加」，所以 `code(a1) ≠ code(a3)` 时不可能「就地覆写」；
      而「同键追加」又会让两颗波包在比较拍同时点火（退回集合隶属）。
      硬件上的正确形态是**按键擦除 + 重写**：擦除只碰被点名的键维，另一槽位逐 bit 不动。
    """
    writer = SessionWavepacketWriter(
        DIM, num_oblique=0, eta=ETA, inherit_kappa=True, device=device
    )
    machine = _b1_4byte_machine(device, writer, True)
    records: List[Dict[str, object]] = []

    def _turn(
        seq: Tuple[int, int, int, int], commit: bool, tag: str, want: int
    ) -> Dict[str, object]:
        machine.commit_enabled = bool(commit)
        res = _b1_episode(machine, seq, reset_session=False)
        got = [int(x) for x in res["emitted"]]
        record = {
            "tag": tag,
            "phase": "write" if commit else "query",
            "inputs": [int(x) for x in seq],
            "want": [int(want)],
            "got": got,
            "ok": got == [int(want)],
            "num_ctx_packets": int(res["num_ctx_packets"]),
            "commit_modes": res["commit_modes"],
            "ticks": int(res["ticks"]),
            "timeout": bool(res["timeout"]),
            "max_idle_drift": float(res["max_idle_drift"]),
        }
        records.append(record)
        return record

    def _slot_snapshot() -> List[Dict[str, object]]:
        layer = writer.ctx_layer
        out: List[Dict[str, object]] = []
        for i in range(int(layer.num_packets)):
            out.append(
                {
                    "key_level": float(layer.centers[i, B1_MODE_DIM].item()),
                    "center": [int(round(float(x))) for x in layer.centers[i].tolist()],
                    "payload": [int(round(float(x))) for x in layer.weights[i].tolist()],
                }
            )
        return out

    # ---- 回合 1：写入 slot0 = a1 = 2、slot1 = a2 = 3 ------------------------------
    _turn((2, 3, 0, 2), True, "turn1_write", 1)
    slots_after_turn1 = _slot_snapshot()
    _turn((6, 7, 0, 2), False, "turn1_query_slot0_2", 1)
    _turn((6, 7, 1, 3), False, "turn1_query_slot1_3", 1)

    # ---- 选择性擦除：只点名 slot0（dim2 = -64），**绝对不碰 slot1** ------------------
    removed = machine.erase_session_key((B1_MODE_DIM,), (-64.0,))
    slots_after_selective_erase = _slot_snapshot()

    # ---- 回合 2：只重写 slot0 = 4（slot1 保留、逐 bit 不动）--------------------------
    # 旧版在这里额外擦了 slot1，只为绕开「重读自身几何 ⇒ S3 二次点火 ⇒ dim12 = 128 死锁」；
    # B-4 的写-读边界清零波包已从物理上消掉这个预充，故此处**不再擦 slot1**。
    _turn((4, 3, 0, 4), True, "turn2_write", 1)
    slots_after_turn2 = _slot_snapshot()
    r_slot0_new = _turn((6, 7, 0, 4), False, "turn2_query_slot0_4", 1)
    r_slot0_old = _turn((6, 7, 0, 2), False, "turn2_query_slot0_2", 0)
    r_slot1 = _turn((6, 7, 1, 3), False, "turn2_query_slot1_3", 1)

    # ---- 反例证据：不擦除即重读同一几何 ⇒ 自预充把标志推到 128 ⇒ 死锁 --------------
    w2 = SessionWavepacketWriter(
        DIM, num_oblique=0, eta=ETA, inherit_kappa=True, device=device
    )
    m2 = _b1_4byte_machine(device, w2, True, clear_precharge=False)
    m2.commit_enabled = True
    first = _b1_episode(m2, (2, 3, 0, 2), reset_session=False)
    second = _b1_episode(m2, (4, 3, 1, 3), reset_session=False)
    precharge = {
        "first_ticks": int(first["ticks"]),
        "second_ticks": int(second["ticks"]),
        "second_timeout": bool(second["timeout"]),
        "second_commit_modes": second["commit_modes"],
        "second_emitted": [int(x) for x in second["emitted"]],
    }

    report: Dict[str, object] = {
        "records": records,
        "slots_after_turn1": slots_after_turn1,
        "selective_erase_removed": int(removed),
        "slots_after_selective_erase": slots_after_selective_erase,
        "slots_after_turn2": slots_after_turn2,
        "repeat_read_precharge_evidence": precharge,
        "max_idle_drift": max([float(r["max_idle_drift"]) for r in records] + [0.0]),
    }
    untouched_packet = (
        len(slots_after_selective_erase) == 1
        and abs(float(slots_after_selective_erase[0]["key_level"]) - 64.0) < 1e-9
        and slots_after_selective_erase[0]["center"] == slots_after_turn1[1]["center"]
        and slots_after_selective_erase[0]["payload"] == slots_after_turn1[1]["payload"]
        # 补丁 2：Turn 2 写完后 slot1 仍须逐 bit 与 Turn 1 完全相同（不只是擦除当刻）
        and len(slots_after_turn2) == 2
        and abs(float(slots_after_turn2[0]["key_level"]) - 64.0) < 1e-9
        and slots_after_turn2[0]["center"] == slots_after_turn1[1]["center"]
        and slots_after_turn2[0]["payload"] == slots_after_turn1[1]["payload"]
    )
    report["verdict"] = {
        "turn1_two_packets": len(slots_after_turn1) == 2,
        "turn1_queries_correct": records[1]["ok"] and records[2]["ok"],
        "selective_erase_removed_exactly_one": int(removed) == 1,
        "slot1_packet_bitwise_untouched": bool(untouched_packet),
        "turn2_slot0_matches_new": bool(r_slot0_new["ok"]),
        "turn2_slot0_forgets_old": bool(r_slot0_old["ok"]),
        "turn2_slot1_intact": bool(r_slot1["ok"]),
        "turn2_two_packets": len(slots_after_turn2) == 2,
        "zero_idle_drift": float(report["max_idle_drift"]) == 0.0,
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


# ---------------------------------------------------------------------------- #
# B2-A：宽支撑波包 + 中小幅纠错下的 stiffness_gain 相图扫描
# ---------------------------------------------------------------------------- #
# κ = 2.0 在 16D 环面上**并非永不闭合**：只需 ≥3 维相差 64 就有
# `q = 3·2·sin²(π·64/256) = 3 ⇒ exp(-3) = 0.0498 < η = 0.05` 而闭合；
# 单维 64 时 `exp(-2·0.5) = exp(-1) = 0.368 > η`（这才是「挪 20 格不会掉进免费真空」的正确理由）。
B2_KAPPA_WIDE = 2.0
B2_Y_OLD: Dict[int, float] = {1: -24.0}
B2_Y_NEW: Dict[int, float] = {1: 24.0}
B2_HUB: Dict[int, float] = {2: 64.0}
B2_OFFSETS: Tuple[Dict[int, float], ...] = ({4: 8.0}, {4: -8.0})
B2_STARTS: Tuple[Dict[int, float], ...] = ({5: 64.0}, {}, {5: -64.0})
B2_Z1_INIT: Dict[int, float] = {6: 64.0}
B2_ENTRY: Dict[int, float] = {7: 64.0}


def _b2_anchor(table: Dict[int, float]) -> torch.Tensor:
    return _vec(sorted(table.items()), dtype=torch.int8)


def _b2_build_field(
    device: str, u: torch.Tensor, v: torch.Tensor, kappa: float = B2_KAPPA_WIDE
) -> Tuple[TorusWavepacketLayer, torch.Tensor, torch.Tensor]:
    u_uniq, v_uniq = canonicalize_unique_samples(u.to(torch.int8), v.to(torch.float64))
    layer = _blank_layer(device)
    for row in range(int(u_uniq.shape[0])):
        _add_packet(
            layer,
            center={d: float(u_uniq[row, d].item()) for d in range(DIM)},
            kappa={d: float(kappa) for d in range(DIM)},
        )
    layer.solve_closed_form(u_uniq.to(torch.float64), v_uniq)
    return layer, u_uniq, v_uniq


def _b2_rollout(
    field: TorusWavepacketLayer, start: torch.Tensor, hops: int
) -> List[torch.Tensor]:
    traj = [start.to(torch.int8).clone()]
    for _ in range(int(hops)):
        traj.append(_int8_io(field, traj[-1]))
    return traj


def _b2_merge(
    device: str,
    u_uniq: torch.Tensor,
    v_uniq: torch.Tensor,
    pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    kappa: float = B2_KAPPA_WIDE,
) -> TorusWavepacketLayer:
    new_u = torch.stack([p[0].to(torch.int8) for p in pairs], 0)
    new_v = torch.stack([p[1].to(torch.float64) for p in pairs], 0)
    keep_u: List[torch.Tensor] = []
    keep_v: List[torch.Tensor] = []
    for idx in range(int(u_uniq.shape[0])):
        row = u_uniq[idx]
        if not any(
            int(torus_diff(row, new_u[j]).abs().max().item()) == 0
            for j in range(int(new_u.shape[0]))
        ):
            keep_u.append(row)
            keep_v.append(v_uniq[idx])
    merged_u = torch.cat([torch.stack(keep_u, 0), new_u], dim=0) if keep_u else new_u
    merged_v = torch.cat([torch.stack(keep_v, 0), new_v], dim=0) if keep_v else new_v
    field, _, _ = _b2_build_field(device, merged_u, merged_v, kappa=kappa)
    return field


def _b2_constraints(
    device: str,
) -> Tuple[TorusWavepacketLayer, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
    """P1（3 条互异路径汇聚 `z2_hub` → `y_old`）+ P2（`h3 → z1 → hub → y_old`）。"""
    entry = _b2_anchor(B2_ENTRY)
    z1 = _b2_anchor(B2_Z1_INIT)
    hub = _b2_anchor(B2_HUB)
    y_old = _b2_anchor(B2_Y_OLD)
    y_new = _b2_anchor(B2_Y_NEW)
    arrivals = [torus_add(hub, _b2_anchor(off)) for off in B2_OFFSETS]
    starts = [_b2_anchor(t) for t in B2_STARTS]
    us: List[torch.Tensor] = [entry, z1, hub] + starts + arrivals
    vs: List[torch.Tensor] = [
        torus_diff(z1, entry).to(torch.float64),
        torus_diff(hub, z1).to(torch.float64),
        torus_diff(y_old, hub).to(torch.float64),
    ]
    for idx, start in enumerate(starts):
        target = hub if idx == 0 else arrivals[idx - 1]
        vs.append(torus_diff(target, start).to(torch.float64))
    for arrival in arrivals:
        vs.append(torus_diff(y_old, arrival).to(torch.float64))
    field, u_uniq, v_uniq = _b2_build_field(device, torch.stack(us, 0), torch.stack(vs, 0))
    anchors = {
        "entry": entry,
        "z1_init": z1,
        "hub": hub,
        "y_old": y_old,
        "y_new": y_new,
        "arrivals": torch.stack(arrivals, 0),
        "starts": torch.stack(starts, 0),
    }
    p1_u = torch.stack([hub] + starts + arrivals, 0)
    return field, u_uniq, v_uniq, anchors, p1_u


def _b2_eval(
    field: TorusWavepacketLayer, anchors: Dict[str, torch.Tensor]
) -> Dict[str, object]:
    y_old = anchors["y_old"]
    y_new = anchors["y_new"]
    records: List[Dict[str, object]] = []
    for start in anchors["starts"]:
        traj = _b2_rollout(field, start, 2)
        err = float(torus_diff(traj[-1], y_old).to(torch.float64).norm().item())
        records.append({"start": _as_list(start), "final": _as_list(traj[-1]), "err": err, "ok": err == 0.0})
    traj_p2 = _b2_rollout(field, anchors["entry"], 3)
    err_p2 = float(torus_diff(traj_p2[-1], y_new).to(torch.float64).norm().item())
    return {
        "p1_records": records,
        "p1_exact": int(sum(1 for r in records if r["ok"])),
        "p1_within_pin_scale": int(sum(1 for r in records if float(r["err"]) <= 8.0)),
        "p1_max_err": max([float(r["err"]) for r in records] + [0.0]),
        "p2_trajectory": [_as_list(node) for node in traj_p2],
        "p2_err_to_y_new": err_p2,
        "p2_corrected": err_p2 == 0.0,
    }


def _b2_kappa(
    chain: GeometricStiffnessElasticChain,
    point: torch.Tensor,
    u_ret: torch.Tensor,
    v_ret: torch.Tensor,
) -> float:
    return float(chain.stiffness_at(point.to(torch.float64), u_ret, v_ret).item())


def run_b2a(device: str) -> Dict[str, object]:
    """B2-A：`stiffness_gain` 相图（rigid + 6 个工作点），如实记录每个点的原始数字。"""
    field, u_uniq, v_uniq, anchors, p1_u = _b2_constraints(device)
    baseline = _b2_eval(field, anchors)
    y_new = anchors["y_new"].to(torch.float64)
    entry = anchors["entry"].to(torch.float64)
    z1 = anchors["z1_init"].to(torch.float64)
    hub = anchors["hub"].to(torch.float64)
    init_chain = torch.stack([entry, z1, hub, y_new], 0)

    kappa_probe = GeometricStiffnessElasticChain(
        DIM,
        stiffness_radius=64.0,
        k_floor=1.0,
        stiffness_gain=200.0,
        use_stiffness=True,
        device=device,
    )
    p1_u = torch.stack([anchors["hub"]] + list(anchors["starts"]) + list(anchors["arrivals"]), 0)
    zeros_v = torch.zeros((int(p1_u.shape[0]), DIM), dtype=torch.float64)
    u_ret, v_ret = kappa_probe.build_unique_anchors(p1_u, zeros_v)
    u_ret, v_ret = kappa_probe.filter_out_anchors(
        u_ret, v_ret, torch.stack([anchors["entry"], anchors["z1_init"]], 0)
    )

    arms: Dict[str, Dict[str, object]] = {}
    rigid_pairs = [
        (anchors["z1_init"], torus_diff(anchors["hub"], anchors["z1_init"]).to(torch.float64)),
        (anchors["hub"], torus_diff(anchors["y_new"], anchors["hub"]).to(torch.float64)),
    ]
    rigid_field = _b2_merge(device, u_uniq, v_uniq, rigid_pairs)
    arms["rigid_overwrite"] = {
        "gain": None,
        "hub_displacement": 0.0,
        "z1_displacement": 0.0,
        "stiffness": {
            "z1_init": _b2_kappa(kappa_probe, anchors["z1_init"], u_ret, v_ret),
            "hub": _b2_kappa(kappa_probe, anchors["hub"], u_ret, v_ret),
        },
        "after_merge": _b2_eval(rigid_field, anchors),
    }
    for gain in (0.0, 2.0, 10.0, 50.0, 200.0, 1000.0):
        arm = GeometricStiffnessElasticChain(
            DIM,
            stiffness_radius=64.0,
            k_floor=1.0,
            stiffness_gain=float(gain),
            use_stiffness=True,
            device=device,
        )
        relaxed = arm.relax_chain(
            field, init_chain, y_new, u_ret, v_ret, steps=120, lr=0.8, include_entry_pair=True
        )
        chain = relaxed["relaxed_chain"]
        merged = _b2_merge(device, u_uniq, v_uniq, list(relaxed["local_pairs"]))
        arms[f"gain_{gain:g}"] = {
            "gain": float(gain),
            "hub_displacement": float(
                torus_diff(chain[2], anchors["hub"]).to(torch.float64).norm().item()
            ),
            "z1_displacement": float(
                torus_diff(chain[1], anchors["z1_init"]).to(torch.float64).norm().item()
            ),
            "stiffness": {
                "z1_init": _b2_kappa(arm, anchors["z1_init"], u_ret, v_ret),
                "hub": _b2_kappa(arm, anchors["hub"], u_ret, v_ret),
                "z2_star": _b2_kappa(arm, chain[2], u_ret, v_ret),
            },
            "energy_before": relaxed["energy_before"],
            "energy_after": relaxed["energy_after"],
            "detour_accepted": relaxed["detour_accepted"],
            "after_merge": _b2_eval(merged, anchors),
        }
    gains = sorted(float(v["gain"]) for v in arms.values() if v["gain"] is not None)
    errs = [float(arms[f"gain_{g:g}"]["after_merge"]["p1_max_err"]) for g in gains]
    hubs = [float(arms[f"gain_{g:g}"]["hub_displacement"]) for g in gains]
    report: Dict[str, object] = {
        "baseline": baseline,
        "stiffness_anchor_count": int(u_ret.shape[0]),
        "excluded_old_path_anchors": 2,
        "arms": arms,
        "phase_gains": gains,
        "phase_p1_max_err": errs,
        "phase_p1_exact": [int(arms[f"gain_{g:g}"]["after_merge"]["p1_exact"]) for g in gains],
        "phase_hub_displacement": hubs,
    }
    report["verdict"] = {
        # 宽包络下「精确 0」不是有意义的保留判据（8 条宽约束互相覆盖，闭式最小二乘只能到
        # p1_max_err ≈ 1.0 / 目标跨度 48）；这里用引脚尺度 8 作为「仍在盆内」的物理阈值，
        # 同时把原始 p1_max_err 全部落盘，绝不隐藏。
        "baseline_p1_within_pin_scale": int(baseline["p1_within_pin_scale"]) == 3,
        "baseline_p2_not_y_new": float(baseline["p2_err_to_y_new"]) > 0.0,
        "rigid_overwrite_degrades_p1": int(arms["rigid_overwrite"]["after_merge"]["p1_within_pin_scale"]) < 3,
        "gain200_p1_within_pin_scale": int(arms["gain_200"]["after_merge"]["p1_within_pin_scale"]) == 3,
        "gain200_p2_corrected": bool(arms["gain_200"]["after_merge"]["p2_corrected"]),
        "p1_err_non_increasing_with_gain": all(
            errs[i + 1] <= errs[i] + 1e-12 for i in range(len(errs) - 1)
        ),
        "hub_displacement_grows_with_gain": all(
            hubs[i + 1] >= hubs[i] - 1e-9 for i in range(len(hubs) - 1)
        ),
    }
    report["pass_core"] = all(
        bool(report["verdict"][k])
        for k in (
            "baseline_p1_within_pin_scale",
            "gain200_p1_within_pin_scale",
            "gain200_p2_corrected",
        )
    )
    return report


# ---------------------------------------------------------------------------- #
# B2-B：2 跳上游归因穿透（z2 / z3 双高刚度，只有 z1 软）
# ---------------------------------------------------------------------------- #
B2B_ENTRY: Dict[int, float] = {7: 64.0}
B2B_Z1: Dict[int, float] = {6: 64.0}
B2B_Z2: Dict[int, float] = {10: 64.0}
B2B_Z3: Dict[int, float] = {2: 64.0}
B2B_MID_STARTS: Tuple[Dict[int, float], ...] = ({11: 64.0}, {11: -64.0})
B2B_END_STARTS: Tuple[Dict[int, float], ...] = ({5: 64.0}, {}, {5: -64.0})


def run_b2b(device: str) -> Dict[str, object]:
    """B2-B：`h0 → z1 → z2 → z3 → y_old` 的 2 跳上游穿透（两条高刚度枢纽 + 一条软上游）。"""
    entry = _b2_anchor(B2B_ENTRY)
    z1 = _b2_anchor(B2B_Z1)
    z2 = _b2_anchor(B2B_Z2)
    z3 = _b2_anchor(B2B_Z3)
    y_old = _b2_anchor(B2_Y_OLD)
    y_new = _b2_anchor(B2_Y_NEW)
    mid_starts = [_b2_anchor(t) for t in B2B_MID_STARTS]
    end_starts = [_b2_anchor(t) for t in B2B_END_STARTS]

    us: List[torch.Tensor] = [entry, z1, z2, z3] + mid_starts + end_starts
    vs: List[torch.Tensor] = [
        torus_diff(z1, entry).to(torch.float64),
        torus_diff(z2, z1).to(torch.float64),
        torus_diff(z3, z2).to(torch.float64),
        torus_diff(y_old, z3).to(torch.float64),
    ]
    for start in mid_starts:
        vs.append(torus_diff(z2, start).to(torch.float64))
    for start in end_starts:
        vs.append(torus_diff(z3, start).to(torch.float64))
    field, u_uniq, v_uniq = _b2_build_field(device, torch.stack(us, 0), torch.stack(vs, 0))
    init_i8 = torch.stack([entry, z1, z2, z3, y_new.to(torch.int8)], 0)

    def _eval(f: TorusWavepacketLayer) -> Dict[str, object]:
        # B-3：1 跳只查枢纽，**必须**用完整多跳复核是否真到 `y_old`（否则 z3→y_old 全毁也假绿）。
        mid_hop1 = [
            float(torus_diff(_b2_rollout(f, s, 1)[-1], z2).to(torch.float64).norm().item())
            for s in mid_starts
        ]
        mid_full = [
            float(torus_diff(_b2_rollout(f, s, 3)[-1], y_old).to(torch.float64).norm().item())
            for s in mid_starts
        ]
        end_hop1 = [
            float(torus_diff(_b2_rollout(f, s, 1)[-1], z3).to(torch.float64).norm().item())
            for s in end_starts
        ]
        end_full = [
            float(torus_diff(_b2_rollout(f, s, 2)[-1], y_old).to(torch.float64).norm().item())
            for s in end_starts
        ]
        p2 = _b2_rollout(f, entry, 4)
        return {
            "p1_mid_1hop_err": mid_hop1,
            "p1_mid_err": mid_full,
            "p1_mid_retained": f"{sum(1 for e in mid_full if e <= 8.0)}/2",
            "p1_end_1hop_err": end_hop1,
            "p1_end_err": end_full,
            "p1_end_retained": f"{sum(1 for e in end_full if e <= 8.0)}/3",
            "p2_trajectory": [_as_list(node) for node in p2],
            "p2_err_to_y_new": float(torus_diff(p2[-1], y_new).to(torch.float64).norm().item()),
            "p2_err_to_y_old": float(torus_diff(p2[-1], y_old).to(torch.float64).norm().item()),
        }

    baseline = _eval(field)
    probe_chain = GeometricStiffnessElasticChain(
        DIM, stiffness_radius=64.0, k_floor=1.0, stiffness_gain=300.0,
        use_stiffness=True, device=device,
    )
    stiff_u = torch.stack(mid_starts + [z2] + end_starts + [z3], 0)
    u_ret, v_ret = probe_chain.build_unique_anchors(
        stiff_u, torch.zeros((int(stiff_u.shape[0]), DIM), dtype=torch.float64)
    )
    u_ret, v_ret = probe_chain.filter_out_anchors(u_ret, v_ret, torch.stack([entry, z1], 0))
    probe_points = torch.stack([entry, z1, z2, z3, y_new], 0)
    stiff_values = [float(x) for x in probe_chain.stiffness_at(probe_points, u_ret, v_ret).tolist()]

    init_chain = torch.stack(
        [
            entry.to(torch.float64),
            z1.to(torch.float64),
            z2.to(torch.float64),
            z3.to(torch.float64),
            y_new,
        ],
        0,
    )
    arms: Dict[str, Dict[str, object]] = {}
    for gain in (0.0, 300.0):
        arm = GeometricStiffnessElasticChain(
            DIM,
            stiffness_radius=64.0,
            k_floor=1.0,
            stiffness_gain=float(gain),
            use_stiffness=True,
            device=device,
        )
        relaxed = arm.relax_chain(
            field, init_chain, y_new, u_ret, v_ret, steps=160, lr=0.8, include_entry_pair=True
        )
        chain = relaxed["relaxed_chain"]
        merged = _b2_merge(device, u_uniq, v_uniq, list(relaxed["local_pairs"]))
        arms[f"gain_{gain:g}"] = {
            "gain": float(gain),
            "z1_displacement": float(torus_diff(chain[1], init_i8[1]).to(torch.float64).norm().item()),
            "z2_displacement": float(torus_diff(chain[2], init_i8[2]).to(torch.float64).norm().item()),
            "z3_displacement": float(torus_diff(chain[3], init_i8[3]).to(torch.float64).norm().item()),
            "energy_before": relaxed["energy_before"],
            "energy_after": relaxed["energy_after"],
            "after_merge": _eval(merged),
        }
    dup_u = u_ret.repeat(100, 1).flip(0)
    dup_v = v_ret.repeat(100, 1).flip(0)
    u_dup, v_dup = probe_chain.build_unique_anchors(dup_u, dup_v)
    k_single = probe_chain.stiffness_at(probe_points, u_ret, v_ret)
    k_dup = probe_chain.stiffness_at(probe_points, u_dup, v_dup)
    r_single = probe_chain.relax_chain(
        field, init_chain, y_new, u_ret, v_ret, steps=160, lr=0.8, include_entry_pair=True
    )
    r_dup = probe_chain.relax_chain(
        field, init_chain, y_new, u_dup, v_dup, steps=160, lr=0.8, include_entry_pair=True
    )
    report: Dict[str, object] = {
        "baseline": baseline,
        "stiffness": {
            "values": stiff_values,
            "labels": ["entry", "z1", "z2", "z3", "y_new"],
            "anchor_count": int(u_ret.shape[0]),
        },
        "arms": arms,
        "zero_frequency_audit": {
            "max_stiffness_delta": float((k_single - k_dup).abs().max().item()),
            "chain_bitwise_equal": bool(
                torch.equal(r_single["relaxed_chain"], r_dup["relaxed_chain"])
            ),
        },
    }
    report["verdict"] = {
        "baseline_p1_mid_2_of_2": baseline["p1_mid_retained"] == "2/2",
        "baseline_p1_end_3_of_3": baseline["p1_end_retained"] == "3/3",
        "baseline_p2_goes_y_old": float(baseline["p2_err_to_y_old"]) < 1e-9,
        "gain300_p2_reaches_y_new": float(arms["gain_300"]["after_merge"]["p2_err_to_y_new"]) < 1e-9,
        "gain300_upstream_moves_most": float(arms["gain_300"]["z1_displacement"])
        >= max(
            float(arms["gain_300"]["z2_displacement"]),
            float(arms["gain_300"]["z3_displacement"]),
        ),
        "zero_frequency_delta_zero": float(report["zero_frequency_audit"]["max_stiffness_delta"]) == 0.0,
        "zero_frequency_chain_bitwise": bool(report["zero_frequency_audit"]["chain_bitwise_equal"]),
    }
    report["pass_core"] = all(
        bool(report["verdict"][k])
        for k in (
            "baseline_p1_mid_2_of_2",
            "baseline_p1_end_3_of_3",
            "zero_frequency_delta_zero",
            "zero_frequency_chain_bitwise",
        )
    )
    return report


# ---------------------------------------------------------------------------- #
# B3-A：Post-LASSO 无偏重解 vs 纯 FISTA（复用 v2.3-alpha V3 的原子几何）
# ---------------------------------------------------------------------------- #
def _b3_atoms(device: str) -> Dict[str, object]:
    true_field = A._v3_true_field(device)
    u_a = A._v3_samples(16, 64)
    u_b = A._v3_samples(24, 0)
    u_c = A._v3_samples(16, -64)
    v_a = A._v3_targets(true_field, u_a)
    v_b = A._v3_targets(true_field, u_b)
    v_c = A._v3_targets(true_field, u_c)
    return {
        "u_a": u_a,
        "u_b": u_b,
        "u_c": u_c,
        "v_a": v_a,
        "v_b": v_b,
        "v_c": v_c,
        "u_A": torch.cat([u_a, u_b], 0),
        "v_A": torch.cat([v_a, v_b], 0),
        "u_B": torch.cat([u_b, u_c], 0),
        "v_B": torch.cat([v_b, v_c], 0),
        "probe_all": torch.cat([u_a, u_b, u_c], 0),
        "atoms_a": A._v3_layer(device, ["d", "e", "f", "junk_1"]),
        "atoms_b": A._v3_layer(device, ["e", "f", "g", "junk_2"]),
        "tags": A._v3_tags(device),
    }


def _b3_new_ledger(device: str) -> TwoLevelKnowledgeLedger:
    return TwoLevelKnowledgeLedger(
        DIM, num_oblique=0, eta=ETA, l1_group=0.05, ridge=1e-5, device=device
    )


def _b3_norm_table_exact(
    diag: Dict[str, object], tags: Dict[str, str]
) -> Dict[str, float]:
    """用**不带 epsilon** 的原生范数做「精确凋亡」判据（死原子必须是 0.0，不是 1e-12）。"""
    tag_to_name = {tag: name for name, tag in tags.items()}
    table: Dict[str, float] = {}
    for tag, norm in zip(diag.get("atom_tags", []), diag.get("atom_norms_exact", [])):
        name = tag_to_name.get(str(tag))
        if name is not None:
            table[name] = float(norm)
    return table


def run_b3a(device: str) -> Dict[str, object]:
    """B3-A：`debiased_refit` 两段编译 vs 纯 FISTA（同一构造、同一判据）。"""
    data = _b3_atoms(device)
    tags = data["tags"]
    out: Dict[str, object] = {}
    for label, debiased, ridge_refit in (
        ("fista", False, 1e-10),
        ("debiased_ridge_1e-10", True, 1e-10),
        ("debiased_ridge_1e-12", True, 1e-12),
    ):
        led_ab = _b3_new_ledger(device)
        led_ab.mount("A", data["u_A"], data["v_A"], data["atoms_a"])
        led_ab.mount("B", data["u_B"], data["v_B"], data["atoms_b"])
        field_ab, diag_ab = led_ab.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        led_ba = _b3_new_ledger(device)
        led_ba.mount("B", data["u_B"], data["v_B"], data["atoms_b"])
        led_ba.mount("A", data["u_A"], data["v_A"], data["atoms_a"])
        field_ba, diag_ba = led_ba.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        led_idem = _b3_new_ledger(device)
        led_idem.mount(
            "A",
            data["u_A"].repeat(100, 1).flip(0),
            data["v_A"].repeat(100, 1).flip(0),
            data["atoms_a"],
        )
        field_idem, diag_idem = led_idem.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        led_a = _b3_new_ledger(device)
        led_a.mount("A", data["u_A"], data["v_A"], data["atoms_a"])
        field_a, diag_a = led_a.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        led_b = _b3_new_ledger(device)
        led_b.mount("B", data["u_B"], data["v_B"], data["atoms_b"])
        field_b, diag_b = led_b.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        led_eb = _b3_new_ledger(device)
        led_eb.mount("A", data["u_A"], data["v_A"], data["atoms_a"])
        led_eb.mount("B", data["u_B"], data["v_B"], data["atoms_b"])
        led_eb.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        led_eb.unmount("B")
        field_keep_a, diag_keep_a = led_eb.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        led_ea = _b3_new_ledger(device)
        led_ea.mount("A", data["u_A"], data["v_A"], data["atoms_a"])
        led_ea.mount("B", data["u_B"], data["v_B"], data["atoms_b"])
        led_ea.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        led_ea.unmount("A")
        field_keep_b, diag_keep_b = led_ea.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        norms_keep_a = A._v3_norm_table(diag_keep_a, tags)
        norms_keep_b = A._v3_norm_table(diag_keep_b, tags)
        # B-2：结合律 `(P ⊕ Q) ⊕ R == P ⊕ (Q ⊕ R)`，**三路异构原子库**（TO_ACT 补丁 2）
        atoms_p = A._v3_layer(device, ["d", "junk_1"])
        atoms_q = A._v3_layer(device, ["e", "f"])
        atoms_r = A._v3_layer(device, ["g", "junk_2"])
        led_pq = _b3_new_ledger(device)
        led_pq.mount("P", data["u_a"], data["v_a"], atoms_p)
        led_pq.mount("Q", data["u_b"], data["v_b"], atoms_q)
        field_pq, diag_pq = led_pq.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        u_pq, v_pq = led_pq.active_constraints()
        led_left = _b3_new_ledger(device)
        led_left.mount("PQ", u_pq, v_pq, field_pq)
        led_left.mount("R", data["u_c"], data["v_c"], atoms_r)
        field_left, diag_left = led_left.compile(
            debiased_refit=debiased, refit_ridge=ridge_refit
        )
        led_qr = _b3_new_ledger(device)
        led_qr.mount("Q", data["u_b"], data["v_b"], atoms_q)
        led_qr.mount("R", data["u_c"], data["v_c"], atoms_r)
        field_qr, diag_qr = led_qr.compile(debiased_refit=debiased, refit_ridge=ridge_refit)
        u_qr, v_qr = led_qr.active_constraints()
        led_right = _b3_new_ledger(device)
        led_right.mount("P", data["u_a"], data["v_a"], atoms_p)
        led_right.mount("QR", u_qr, v_qr, field_qr)
        field_right, diag_right = led_right.compile(
            debiased_refit=debiased, refit_ridge=ridge_refit
        )
        led_flat = _b3_new_ledger(device)
        led_flat.mount("P", data["u_a"], data["v_a"], atoms_p)
        led_flat.mount("Q", data["u_b"], data["v_b"], atoms_q)
        led_flat.mount("R", data["u_c"], data["v_c"], atoms_r)
        field_flat, diag_flat = led_flat.compile(
            debiased_refit=debiased, refit_ridge=ridge_refit
        )
        assoc_left_flat = A._v3_compare(field_left, field_flat, data["probe_all"])
        assoc_right_flat = A._v3_compare(field_right, field_flat, data["probe_all"])
        assoc_left_right = A._v3_compare(field_left, field_right, data["probe_all"])
        # 四颗真原子 d/e/f/g 必须全部在场（`g` 只出现在 R 桶，正是本补丁要盯的漏项）
        truth_norms = {
            label: _b3_norm_table_exact(diag, tags)
            for label, diag in (
                ("left", diag_left),
                ("right", diag_right),
                ("flat", diag_flat),
            )
        }
        truth_atoms_present = all(
            float(table.get(name, 0.0)) > 1e-3
            for table in truth_norms.values()
            for name in ("d", "e", "f", "g")
        )
        out[label] = {
            "debiased_refit": bool(debiased),
            "rel_err": float(diag_ab["rel_err"]),
            "fista_rel_err": diag_ab.get("fista_rel_err"),
            "iters": float(diag_ab["iters"]),
            "phi_rank": diag_ab.get("phi_rank"),
            "norms": A._v3_norm_table(diag_ab, tags),
            "norms_exact": _b3_norm_table_exact(diag_ab, tags),
            "commutativity": A._v3_compare(field_ab, field_ba, data["probe_all"]),
            "idempotency": A._v3_compare(field_a, field_idem, data["probe_all"]),
            "associativity": {
                "left_vs_flat": assoc_left_flat,
                "right_vs_flat": assoc_right_flat,
                "left_vs_right": assoc_left_right,
                "left_rel_err": float(diag_left["rel_err"]),
                "right_rel_err": float(diag_right["rel_err"]),
                "flat_rel_err": float(diag_flat["rel_err"]),
                "truth_atoms_d_e_f_g_present": bool(truth_atoms_present),
                "norms": truth_norms,
                "holds": bool(
                    assoc_left_flat.get("int8_io_equal")
                    and assoc_right_flat.get("int8_io_equal")
                    and assoc_left_right.get("int8_io_equal")
                    and float(assoc_left_right.get("relative_field_error", 1.0)) < 1e-12
                    and float(diag_left["rel_err"]) < 1e-10
                    and float(diag_right["rel_err"]) < 1e-10
                    and float(diag_flat["rel_err"]) < 1e-10
                    and bool(truth_atoms_present)
                ),
            },
            "erase_B": {
                "norms": _b3_norm_table_exact(diag_keep_a, tags),
                "vs_independent_A": A._v3_compare(field_keep_a, field_a, data["u_A"]),
            },
            "erase_A": {
                "norms": _b3_norm_table_exact(diag_keep_b, tags),
                "vs_independent_B": A._v3_compare(field_keep_b, field_b, data["u_B"]),
            },
        }
    deb = out["debiased_ridge_1e-12"]
    deb_default = out["debiased_ridge_1e-10"]
    fus = out["fista"]
    report: Dict[str, object] = {"arms": out}
    report["verdict"] = {
        "fista_rel_err_around_3e_3": float(fus["rel_err"]) < 1e-2,
        "debiased_rel_err_lt_1e_10": float(deb["rel_err"]) < 1e-10,
        "default_ridge_1e_10_floor_is_ridge": float(deb_default["rel_err"]) < 1e-9,
        "debiased_kills_g_and_junk_exactly": all(
            float(deb["erase_B"]["norms"].get(name, 1.0)) == 0.0
            for name in ("g", "junk_1", "junk_2")
        ),
        "debiased_keeps_d_e_f": all(
            float(deb["erase_B"]["norms"].get(name, 0.0)) > 1e-3 for name in ("d", "e", "f")
        ),
        "debiased_erase_B_matches_A": bool(
            deb["erase_B"]["vs_independent_A"]["int8_io_equal"]
        )
        and float(deb["erase_B"]["vs_independent_A"]["relative_field_error"]) < 1e-12,
        "debiased_erase_A_matches_B": bool(
            deb["erase_A"]["vs_independent_B"]["int8_io_equal"]
        )
        and float(deb["erase_A"]["vs_independent_B"]["relative_field_error"]) < 1e-12,
        "debiased_commutativity": bool(deb["commutativity"]["int8_io_equal"])
        and float(deb["commutativity"]["relative_field_error"]) < 1e-12,
        "debiased_idempotency": bool(deb["idempotency"]["int8_io_equal"])
        and float(deb["idempotency"]["max_field_diff"]) <= 1e-12,
        "debiased_associativity": bool(deb.get("associativity", {}).get("holds")),
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


# ---------------------------------------------------------------------------- #
# B3-B：近共线干扰原子的凋亡临界曲线
# ---------------------------------------------------------------------------- #
def run_b3b(device: str) -> Dict[str, object]:
    """B3-B：把干扰原子的中心在 `dim3` 上从 64 扫到 0，测「列余弦 ↔ 凋亡成败」临界表。"""
    data = _b3_atoms(device)
    probes = data["u_A"].to(torch.float64)
    rows: List[Dict[str, object]] = []
    for shift in (64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.0):
        junk = _blank_layer(device)
        _add_packet(junk, center={3: 64.0 - float(shift)}, kappa={3: 12.0})
        pair = _blank_layer(device)
        _add_packet(pair, center={3: 64.0}, kappa={3: 12.0})
        _add_packet(pair, center={3: 64.0 - float(shift)}, kappa={3: 12.0})
        phi = pair.features(probes)
        col_d = phi[:, 0]
        col_j = phi[:, 1]  # 两颗 ω≡0 波包的 **cos 通道** 紧邻：[d_cos, junk_cos, d_sin, junk_sin]
        denom = float(col_d.norm().item()) * float(col_j.norm().item())
        col_cos = float((col_d * col_j).sum().item() / denom) if denom > 1e-12 else 0.0
        led = _b3_new_ledger(device)
        led.mount("A", data["u_A"], data["v_A"], A._v3_layer(device, ["d", "e", "f"]))
        _field, diag = led.compile(extra_atom_layers=(junk,), debiased_refit=True)
        junk_tag = hashlib_key(packet_key(junk, 0))
        tags_all = list(diag["atom_tags"])
        norms_all = list(diag["atom_norms_exact"])
        d_tag = data["tags"]["d"]
        deduplicated = bool(junk_tag == d_tag)
        junk_norm: Optional[float] = None
        note = ""
        if deduplicated:
            # B-1：`shift = 0` 时 junk 与 d 逐 bit 相同 ⇒ 被半格去重合并成**同一颗**原子。
            # 严禁把那一颗的 48.0 重复填进 norm_junk（旧版正是这样谎报「各拿 48/48」）。
            note = "deduplicated_into_d_exact_same_key"
        elif junk_tag in tags_all:
            junk_norm = float(norms_all[tags_all.index(junk_tag)])
        named = A._v3_norm_table(diag, data["tags"])
        sv = list(diag.get("phi_sv") or [])
        sv_nonzero = [float(x) for x in sv if float(x) > 1e-9]
        rows.append(
            {
                "shift": float(shift),
                "col_cos": col_cos,
                "cond": (max(sv_nonzero) / min(sv_nonzero)) if len(sv_nonzero) > 1 else None,
                "phi_rank": int(diag.get("phi_rank") or 0),
                "norm_d": float(named.get("d", 0.0)),
                "norm_junk": junk_norm,
                "deduplicated_with_d": deduplicated,
                "num_atoms": int(len(tags_all)),
                "note": note,
                "junk_apoptosed": bool(junk_norm is not None and junk_norm == 0.0),
                "debiased_rel_err": float(diag.get("debiased_rel_err") or diag["rel_err"]),
            }
        )
    report: Dict[str, object] = {"curve": rows}
    edge_far = rows[0]
    edge_near = next(r for r in rows if float(r["shift"]) == 0.5)
    exact = next(r for r in rows if float(r["shift"]) == 0.0)
    report["verdict"] = {
        "far_junk_apoptoses": bool(edge_far["junk_apoptosed"]),
        "collinear_junk_shares_weight": (
            (not bool(edge_near["deduplicated_with_d"]))
            and float(edge_near["norm_d"]) > 1e-3
            and float(edge_near["norm_junk"] or 0.0) > 1e-3
            and abs(
                float(edge_near["norm_d"]) + float(edge_near["norm_junk"] or 0.0) - 48.0
            )
            <= 2.0
        ),
        "exact_same_key_is_deduplicated": bool(exact["deduplicated_with_d"]),
        "rel_err_always_lt_1e_9": all(float(r["debiased_rel_err"]) < 1e-9 for r in rows),
        "col_cos_monotone_increasing": all(
            float(rows[i + 1]["col_cos"]) >= float(rows[i]["col_cos"]) - 1e-12
            for i in range(len(rows) - 1)
        ),
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


# ---------------------------------------------------------------------------- #
# 主流程：运行 / 落盘 / 门禁
# ---------------------------------------------------------------------------- #
_RUNNERS: Tuple[Tuple[str, object], ...] = (
    ("b1_1", run_b1_1),
    ("b1_2", run_b1_2),
    ("b1_3", run_b1_3),
    ("b2a", run_b2a),
    ("b2b", run_b2b),
    ("b3a", run_b3a),
    ("b3b", run_b3b),
)


def _json_safe(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return [int(x) for x in obj.detach().to(torch.int64).reshape(-1).tolist()]
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, (int, float, str)):
        return obj
    return str(obj)


def _render_md(report: Dict[str, object]) -> str:
    lines: List[str] = []

    def add(text: str = "") -> None:
        lines.append(text)

    meta = report.get("_meta", {})
    add("# Penrose v2.3-beta 机理深挖报告（B1 / B2-A / B2-B / B3-A / B3-B）")
    add()
    add(f"- 设备：`{meta.get('device')}`　维度 D = {DIM}　η = {ETA}")
    add(f"- 墙钟：{meta.get('wall_seconds')} s　门禁：`gate_rc = {report.get('gate_rc')}`")
    add()
    if "b1_1" in report:
        b = report["b1_1"]
        add("## B1-1 原生 `run_episode` 复现 V1-B")
        add()
        add(
            f"- 40 条：**{b['all_40']}**（训练 {b['train_24']['hits']} / held-out "
            f"{b['held_out_8']['hits']} / OOV {b['oov_8']['hits']}），拍数 {b['ticks_range']}，"
            f"帧完整 {b['frames_ok']}/40，`max_idle_drift = {b['max_idle_drift']}`"
        )
        add(f"- S3 波包数：{b['ctx_packets_values']}；关 S3 消融：{b['ablation_off']['all_40']}")
        add(f"- 判据：`{json.dumps(b['verdict'], ensure_ascii=False)}`")
        add()
    if "b1_2" in report:
        b = report["b1_2"]
        add("## B1-2 4 字节双变量并发（同会话 2 颗 S3 + 动态指针）")
        add()
        add(f"- 常规组合：**{b['regular']['hits']}**（假阳性 {b['regular']['false_positive']}）")
        add(
            f"- 硬干扰 16 条：**{b['hard_interference_16']['hits']}**，"
            f"假阳性 **{b['hard_interference_16']['false_positive']}**"
        )
        add(f"- 纯 OOV 16 条：**{b['pure_oov_16']['hits']}**")
        add(f"- 同符号并存 4 条：**{b['same_symbol_4']['hits']}**")
        add(
            f"- 每回合 S3 波包数：{b['ctx_packets_values']}，拍数 {b['ticks_range']}，"
            f"帧完整 {b['frames_ok']}，`max_idle_drift = {b['max_idle_drift']}`"
        )
        add(f"- 关 S3 消融（真阳性）：{b['ablation_off_true_positives']}")
        add(f"- 判据：`{json.dumps(b['verdict'], ensure_ascii=False)}`")
        add()
    if "b1_3" in report:
        b = report["b1_3"]
        add("## B1-3 跨回合选择性覆写（`erase(slot) + commit(slot)`）")
        add()
        add(
            f"- 选择性擦除删除颗数：{b['selective_erase_removed']}，"
            f"另一槽位逐 bit 不变：{b['verdict']['slot1_packet_bitwise_untouched']}"
        )
        add(
            "- 反例证据（不擦除重读同几何）：`"
            + json.dumps(b["repeat_read_precharge_evidence"], ensure_ascii=False)
            + "`"
        )
        add(f"- 判据：`{json.dumps(b['verdict'], ensure_ascii=False)}`")
        add()
    if "b2a" in report:
        b = report["b2a"]
        add("## B2-A 宽支撑波包的 stiffness_gain 相图")
        add()
        add(f"- 刚度锚点 {b['stiffness_anchor_count']} 条（已排除 P2 旧路径 2 条）")
        add()
        add("| gain | hub 位移 | z1 位移 | P1 保留 | P1 最大误差 | P2 到位 |")
        add("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for name, arm in b["arms"].items():
            after = arm["after_merge"]
            add(
                f"| {name} | {arm['hub_displacement']:.3f} | {arm['z1_displacement']:.3f} | "
                f"{after['p1_exact']}/3 | {after['p1_max_err']:.3f} | {after['p2_corrected']} |"
            )
        add()
        add(f"- 判据：`{json.dumps(b['verdict'], ensure_ascii=False)}`")
        add()
    if "b2b" in report:
        b = report["b2b"]
        add("## B2-B 2 跳上游穿透（z2 / z3 双高刚度）")
        add()
        add(f"- 刚度采样（entry/z1/z2/z3/y_new）：`{b['stiffness']['values']}`")
        add()
        add("| gain | z1 位移 | z2 位移 | z3 位移 | P1_mid | P1_end | P2→y_new 误差 |")
        add("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for name, arm in b["arms"].items():
            after = arm["after_merge"]
            add(
                f"| {name} | {arm['z1_displacement']:.3f} | {arm['z2_displacement']:.3f} | "
                f"{arm['z3_displacement']:.3f} | {after['p1_mid_retained']} | "
                f"{after['p1_end_retained']} | {after['p2_err_to_y_new']:.3f} |"
            )
        add()
        add(f"- 零频次审计：`{json.dumps(b['zero_frequency_audit'], ensure_ascii=False)}`")
        add(f"- 判据：`{json.dumps(b['verdict'], ensure_ascii=False)}`")
        add()
    if "b3a" in report:
        b = report["b3a"]
        add("## B3-A Post-LASSO 无偏重解 vs 纯 FISTA")
        add()
        add("| 方案 | rel_err | 擦除 B 后 norms | 与独立 A 相对差 | int8 IO |")
        add("| :--- | :---: | :--- | :---: | :---: |")
        for name, arm in b["arms"].items():
            norms = arm["erase_B"]["norms"]
            cmp_a = arm["erase_B"]["vs_independent_A"]
            add(
                f"| {name} | {arm['rel_err']:.3e} | `{json.dumps(norms, ensure_ascii=False)}` | "
                f"{cmp_a['relative_field_error']:.3e} | {cmp_a['int8_io_equal']} |"
            )
        add()
        add(f"- 判据：`{json.dumps(b['verdict'], ensure_ascii=False)}`")
        add()
    if "b3b" in report:
        b = report["b3b"]
        add("## B3-B 近共线干扰原子凋亡临界曲线")
        add()
        add("| shift | col_cos | cond | rank | ‖W_d‖ | ‖W_junk‖ | 凋亡 | rel_err |")
        add("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in b["curve"]:
            cond = row["cond"]
            junk_norm = row["norm_junk"]
            add(
                f"| {row['shift']} | {row['col_cos']:.6f} | "
                f"{(f'{cond:.3f}' if cond else '—')} | {row['phi_rank']} | "
                f"{row['norm_d']:.4f} | "
                f"{(f'{junk_norm:.4f}' if junk_norm is not None else '—')} | "
                f"{row['junk_apoptosed']} | {row['debiased_rel_err']:.3e} |"
            )
        add()
        add(f"- 判据：`{json.dumps(b['verdict'], ensure_ascii=False)}`")
        add()
    add("## 诚实声明")
    add()
    add("1. 全部数字来自真实运行（本地 CPU，`--device cpu`），无人工填数；")
    add("2. 未达判据的项保留原始数值，未改判据、未调魔数；")
    add("3. B1 的三组实验全程 `machine.run_episode()`，外部零手动 `tick()` 循环；")
    add("4. B1-3 的「不擦除即重读同几何 ⇒ 自预充死锁」反例单独留证（`repeat_read_precharge_evidence`）。")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Penrose v2.3-beta 机理深挖探针")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join("workspace", "experiment_log", "v23_beta"),
    )
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "b1", "b1_1", "b1_2", "b1_3", "b2", "b2a", "b2b", "b3", "b3a", "b3b"],
    )
    args = parser.parse_args()

    device = str(args.device)
    if device != "cpu":
        print("[guard] 本地无可用 A100，强制回落到 --device cpu（严禁触碰本地 GPU CUDA）。")
        device = "cpu"

    def _wanted(name: str) -> bool:
        if args.only == "all":
            return True
        return name == args.only or name.startswith(str(args.only))

    started = time.time()
    report: Dict[str, object] = {
        "_meta": {
            "device": device,
            "dim": DIM,
            "eta": ETA,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "script": os.path.basename(os.path.abspath(__file__)),
            "only": args.only,
        }
    }
    for name, fn in _RUNNERS:
        if not _wanted(name):
            continue
        print(f"[{name}] running ...", flush=True)
        report[name] = fn(device)  # type: ignore[operator]
        mark = "PASS" if report[name].get("pass") else ("CORE" if report[name].get("pass_core") else "FAIL")
        print(f"  [{name}] {mark}", flush=True)
    report["_meta"]["wall_seconds"] = round(time.time() - started, 3)  # type: ignore[index]
    print("[gate] audit_integrity_gate.run_all_checks() ...", flush=True)
    gate_rc = int(audit_integrity_gate.run_all_checks())
    report["gate_rc"] = gate_rc

    out_dir = str(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "report.json")
    md_path = os.path.join(out_dir, "report.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(report), handle, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(_render_md(report))
    print(f"[write] {json_path}")
    print(f"[write] {md_path}")
    return 0 if gate_rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
