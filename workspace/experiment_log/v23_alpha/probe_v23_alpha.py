#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.3-alpha 原理验证探针（V1 / V2 / V3）
==============================================

三组可证伪实验，全部跑在**原生** `TorusWavepacketLayer` / `PenroseV2Machine` 上：

* `V1-A` 微缩「他很饥饿 × 多动作场景联动 + 残差覆写 + 清空复原」（真机 2 拍闭环）；
* `V1-B` Stage-7 T2 `(m,a,b) → (a==b)^m` 全 32 条组合 + 8 条纯 OOV 符号 `{6,7}`（真机 tick 闭环）；
* `V2`   带纯几何刚度的弹性微链归因（零 BPTT、零频次、零随机源）；
* `V3`   外部 IO 等价三律（交换 / 结合 / 幂等）+ 独占隐原子自动凋亡 + 共享原子零损伤。

纪律（与 `.clinerules` 逐字一致）
--------------------------------
1. 零激活函数、零计数属性、零频次 / 零顺序依赖（求解器与刚度函数都不读任何计数）；
2. 一切数字来自真实运行，未达预期一律如实落盘并给物理归因，**绝不改判据凑绿**；
3. 结束后自动调用 `audit_integrity_gate.run_all_checks()` 并把 `gate_rc` 写入 `report.json`。

用法：
    python probe_v23_alpha.py --device cpu --out-dir workspace/experiment_log/v23_alpha
    python probe_v23_alpha.py --only v1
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
from penrose_v2.manifold_store import PinSpec  # noqa: E402
from penrose_v2.mpu_engine import BusState, PenroseV2Machine, PinTable  # noqa: E402
from penrose_v2.sequence_trainer import ModularField  # noqa: E402
from penrose_v2.torus_math import make_hadamard_basis, torus_add, torus_diff  # noqa: E402
from penrose_v2.v23_field_ops import (  # noqa: E402
    GeometricStiffnessElasticChain,
    SessionWavepacketWriter,
    TwoLevelKnowledgeLedger,
    append_wavepacket_preserving_weights,
    hashlib_key,
)
from penrose_v2.wavepacket_algebra import packet_key  # noqa: E402
from penrose_v2.wavepacket_layer import (  # noqa: E402
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)

DIM = 16
ETA = 0.05
TWO_PI = 2.0 * 3.14159265358979323846 / 256.0


# ---------------------------------------------------------------------------- #
# 通用小工具（零随机源：一切坐标来自固定整数网格 / 硬件常量）
# ---------------------------------------------------------------------------- #
def _vec(pairs: Sequence[Tuple[int, float]], dim: int = DIM, dtype=torch.float64) -> torch.Tensor:
    """把 `{dim: level}` 稀疏描述展开成稠密环面坐标。"""
    out = torch.zeros(dim, dtype=dtype)
    for idx, level in pairs:
        out[int(idx)] = level
    return out


def _blank_layer(device: str, num_oblique: int = 0) -> TorusWavepacketLayer:
    return TorusWavepacketLayer(DIM, num_oblique=num_oblique, eta=ETA, ridge=1e-6, device=device)


def _add_packet(
    layer: TorusWavepacketLayer,
    center: Optional[Dict[int, float]] = None,
    kappa: Optional[Dict[int, float]] = None,
    cos_weight: Optional[Dict[int, float]] = None,
    sin_weight: Optional[Dict[int, float]] = None,
    omega: Optional[Dict[int, float]] = None,
) -> int:
    """按几何描述追加一颗基元（cos / sin 两通道可分别给载荷）。"""
    dim = int(layer.dim)
    c = _vec(sorted((center or {}).items())) if center else torch.zeros(dim, dtype=torch.float64)
    k = _vec(sorted((kappa or {}).items())) if kappa else torch.zeros(dim, dtype=torch.float64)
    om = _vec(sorted((omega or {}).items())) if omega else torch.zeros(dim, dtype=torch.float64)
    cw = _vec(sorted((cos_weight or {}).items())) if cos_weight else torch.zeros(dim, dtype=torch.float64)
    sw = (
        _vec(sorted((sin_weight or {}).items())) if sin_weight else None
    )
    return append_wavepacket_preserving_weights(
        layer,
        center=c,
        omega=om,
        kappa_axis=k,
        oblique_a=torch.zeros((int(layer.num_oblique), dim), dtype=torch.float64),
        kappa_obl=torch.zeros((int(layer.num_oblique),), dtype=torch.float64),
        cos_weight=cw,
        sin_weight=sw,
    )


def _int8(pairs: Sequence[Tuple[int, float]], dim: int = DIM) -> torch.Tensor:
    return _vec(pairs, dim=dim, dtype=torch.int8)


def _as_list(t: torch.Tensor) -> List[int]:
    return [int(x) for x in t.detach().to(torch.int64).reshape(-1).tolist()]


def _int8_io(field: TorusWavepacketLayer, u: torch.Tensor) -> torch.Tensor:
    """真机 int8 口径：`h' = h ⊕ round(Φ(h))`（与 `PenroseV2Machine.tick()` 同一量化律）。"""
    delta = field.forward(u.to(torch.float64).reshape(1, field.dim)).reshape(field.dim)
    rounded = torch.round(delta).to(torch.int32)
    return torus_add(u.to(torch.int8).reshape(field.dim), rounded)


# ---------------------------------------------------------------------------- #
# V1-A：S3 单波包宽覆盖绑定 + 唤醒 S1 常识（真机 2 拍闭环）
# ---------------------------------------------------------------------------- #
VA_ENTITY: Dict[str, Dict[int, float]] = {"他": {0: 64.0, 1: 64.0}, "她": {0: -64.0, 1: 64.0}}
VA_ATTR: Dict[str, Dict[int, float]] = {"饥饿": {4: 64.0}, "饱": {4: -64.0}}
VA_ACTION: Dict[str, Dict[int, float]] = {"动作A": {8: 64.0}, "动作B": {8: -64.0}}
VA_CONSEQ: Dict[str, Dict[int, float]] = {
    "A1": {12: 64.0},
    "B1": {13: 64.0},
    "A2": {12: -64.0},
    "B2": {13: -64.0},
}
VA_RULES: Sequence[Tuple[str, str, str]] = (
    ("饥饿", "动作A", "A1"),
    ("饥饿", "动作B", "B1"),
    ("饱", "动作A", "A2"),
    ("饱", "动作B", "B2"),
)


def _va_base_layer(device: str) -> TorusWavepacketLayer:
    """S1：2 颗主体识别波包（权重 0，只提供概念尺度）+ 4 颗主体无关常识波包。"""
    layer = _blank_layer(device)
    for name in ("他", "她"):
        _add_packet(layer, center=dict(VA_ENTITY[name]), kappa={d: 12.0 for d in range(4)})
    for attr, act, cons in VA_RULES:
        center = {**VA_ATTR[attr], **VA_ACTION[act]}
        _add_packet(
            layer,
            center=center,
            kappa={d: 12.0 for d in range(4, 12)},
            cos_weight=dict(VA_CONSEQ[cons]),
        )
    return layer


def _va_query(machine: PenroseV2Machine, entity: str, action: str) -> Dict[str, object]:
    """把真机置到 `h = u(entity) + u(action)`（不含属性），跑 **2 拍原生 tick**。"""
    coords = torus_add(
        _int8(sorted(VA_ENTITY[entity].items())), _int8(sorted(VA_ACTION[action].items()))
    )
    machine.reset_hidden()
    machine.h = coords.to(torch.int8)
    info_a = machine.tick()
    info_b = machine.tick()
    conseq = [int(x) for x in machine.h[12:16].tolist()]
    return {
        "h_start": _as_list(coords),
        "h_after_tick1": info_a["h_next"],
        "h_after_tick2": info_b["h_next"],
        "consequence": conseq,
        "delta_norms": [float(info_a["delta_norm"]), float(info_b["delta_norm"])],
        "vacuum_reset": [bool(info_a["vacuum_reset"]), bool(info_b["vacuum_reset"])],
    }


def _va_expect(entity_attr: Dict[str, str], entity: str, action: str) -> List[int]:
    attr = entity_attr[entity]
    for a, act, cons in VA_RULES:
        if a == attr and act == action:
            return _as_list(_vec(sorted(VA_CONSEQ[cons].items()), dtype=torch.int64))[12:16]
    raise KeyError((attr, action))
def run_v1a(device: str) -> Dict[str, object]:
    """V1-A 主流程：Treatment（继承 κ）vs Control（0 维点写基线）。"""
    report: Dict[str, object] = {"arms": {}}
    for arm, inherit in (
        ("treatment_inherited_kappa", True),
        ("control_point_write", False),
    ):
        base = _va_base_layer(device)
        writer = SessionWavepacketWriter(
            DIM, num_oblique=0, eta=ETA, inherit_kappa=inherit, device=device
        )
        machine = PenroseV2Machine(dim=DIM, radius=10.0, device=device)
        machine.attach_base_field(ModularField(base))
        machine.attach_ctx_field(writer.as_field())

        anchor_ta = _int8(sorted(VA_ENTITY["他"].items()))
        anchor_sb = _int8(sorted(VA_ENTITY["她"].items()))
        hungry = _int8(sorted(VA_ATTR["饥饿"].items()))
        full = _int8(sorted(VA_ATTR["饱"].items()))
        write_a = writer.commit_residual(base, torus_add(anchor_ta, hungry), h_anchor=anchor_ta)
        write_b = writer.commit_residual(base, torus_add(anchor_sb, full), h_anchor=anchor_sb)
        write_idem = writer.commit_residual(base, torus_add(anchor_ta, hungry), h_anchor=anchor_ta)
        packets_after_write = int(writer.ctx_layer.num_packets)
        kappa_snapshot = _as_list(writer.ctx_layer.kappa_axis[0]) if packets_after_write else []

        entity_attr = {"他": "饥饿", "她": "饱"}
        cross_first: Dict[str, object] = {}
        hits_first = 0
        for entity in ("他", "她"):
            for action in ("动作A", "动作B"):
                res = _va_query(machine, entity, action)
                want = _va_expect(entity_attr, entity, action)
                ok = res["consequence"] == want
                hits_first += int(ok)
                cross_first[f"{entity}|{action}"] = {**res, "want": want, "ok": bool(ok)}

        overwrite = writer.commit_residual(base, torus_add(anchor_ta, full), h_anchor=anchor_ta)
        packets_after_overwrite = int(writer.ctx_layer.num_packets)
        entity_attr2 = {"他": "饱", "她": "饱"}
        cross_second: Dict[str, object] = {}
        hits_second = 0
        for entity in ("他", "她"):
            for action in ("动作A", "动作B"):
                res = _va_query(machine, entity, action)
                want = _va_expect(entity_attr2, entity, action)
                ok = res["consequence"] == want
                hits_second += int(ok)
                cross_second[f"{entity}|{action}"] = {**res, "want": want, "ok": bool(ok)}

        writer.reset()
        machine.attach_ctx_field(writer.as_field())
        after_reset = _va_query(machine, "他", "动作A")
        reset_clean = after_reset["consequence"] == [0, 0, 0, 0]

        report["arms"][arm] = {
            "inherit_kappa": bool(inherit),
            "write_first": write_a,
            "write_second": write_b,
            "write_idempotent": write_idem,
            "idempotent_skip": bool(not write_idem["written"]),
            "packets_after_write": packets_after_write,
            "packets_after_overwrite": packets_after_overwrite,
            "ctx_kappa_axis_first_packet": kappa_snapshot,
            "overwrite_mode": overwrite.get("mode"),
            "cross_scene_first": cross_first,
            "cross_scene_hits_first": f"{hits_first}/4",
            "cross_scene_after_overwrite": cross_second,
            "cross_scene_hits_after_overwrite": f"{hits_second}/4",
            "reset_query": after_reset,
            "reset_clean": bool(reset_clean),
        }
    treat = report["arms"]["treatment_inherited_kappa"]
    ctrl = report["arms"]["control_point_write"]
    report["verdict"] = {
        "treatment_cross_4_of_4": treat["cross_scene_hits_first"] == "4/4",
        "control_cross_0_of_4": ctrl["cross_scene_hits_first"] == "0/4",
        "treatment_idempotent": bool(treat["idempotent_skip"]),
        "treatment_overwrite_zero_growth": int(treat["packets_after_overwrite"]) == 2,
        "treatment_overwrite_4_of_4": treat["cross_scene_hits_after_overwrite"] == "4/4",
        "treatment_reset_clean": bool(treat["reset_clean"]),
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


# ---------------------------------------------------------------------------- #
# V1-B：Stage-7 T2 `(m,a,b) -> (a==b)^m` 全 32 条组合 + 8 条纯 OOV 符号
# ---------------------------------------------------------------------------- #
VB_BUSY_DIM, VB_DATA_DIM, VB_MODE_DIM, VB_PHASE_DIM, VB_FLAG_DIM = 0, 1, 2, 3, 12
VB_CODE_DIMS: Tuple[int, ...] = tuple(range(4, 12))
VB_PHASE: Tuple[float, float, float, float] = (0.0, 48.0, 96.0, 144.0)
VB_BUSY = 64.0
VB_FLAG_MATCH = 64.0
VB_LEVEL: Dict[int, float] = {0: 48.0, 1: -48.0}
VB_SYMBOLS = 8
VB_HELDOUT: Tuple[Tuple[int, int, int], ...] = (
    (0, 4, 4),
    (1, 5, 5),
    (0, 2, 3),
    (1, 2, 3),
    (0, 3, 5),
    (1, 4, 2),
    (0, 5, 2),
    (1, 3, 4),
)


def _vb_codes() -> torch.Tensor:
    """H8 满正交行（±32）：任意两行恰在 4 个维上互反（Δ = ±64）。"""
    return make_hadamard_basis(8, amplitude=32)


def _vb_pulse_table() -> torch.Tensor:
    """
    硬件脉冲表（零任务语义）：dim0 = 忙线 +64（所有符号相同）；dim1 = 0（数据线只由场写）；
    m ∈ {0,1} 只上 dim2 模式通道（±64）；a,b ∈ {2..7} 上 dims 4..11 的 H8 正交行（±32）。
    """
    codes = _vb_codes()
    table = torch.zeros((VB_SYMBOLS, DIM), dtype=torch.int8)
    for sym in range(VB_SYMBOLS):
        table[sym, VB_BUSY_DIM] = int(VB_BUSY)
        if sym in (0, 1):
            table[sym, VB_MODE_DIM] = 64 if sym == 1 else -64
        else:
            table[sym, 4:12] = codes[sym]
    return table


def _vb_base_layer(device: str) -> TorusWavepacketLayer:
    """S1：纯符号无关的定点流水线（存在波包 + 4 个相位槽 + 4 条发射 + 擦除器）。"""
    layer = _blank_layer(device)
    _add_packet(layer)  # 存在波包：κ≡0, ω≡0, 权重 0 ⇒ has_hit 恒真、零位移
    # 槽 A：阶段 0 → 48（清忙线，保留模式维 m）
    _add_packet(
        layer,
        center={VB_BUSY_DIM: VB_BUSY, VB_PHASE_DIM: VB_PHASE[0]},
        kappa={VB_BUSY_DIM: 8.0, VB_PHASE_DIM: 12.0},
        cos_weight={VB_BUSY_DIM: -VB_BUSY, VB_PHASE_DIM: 48.0},
    )
    # 槽 1：阶段 48 → 96（读 a 之后的计算拍；同时用符号无关擦除器清掉 a 的码）
    _add_packet(
        layer,
        center={VB_BUSY_DIM: VB_BUSY, VB_PHASE_DIM: VB_PHASE[1]},
        kappa={VB_BUSY_DIM: 8.0, VB_PHASE_DIM: 12.0},
        cos_weight={VB_BUSY_DIM: -VB_BUSY, VB_PHASE_DIM: 48.0},
    )
    for axis in VB_CODE_DIMS:
        _add_packet(
            layer,
            center={VB_BUSY_DIM: VB_BUSY, VB_PHASE_DIM: VB_PHASE[1]},
            kappa={VB_BUSY_DIM: 8.0, VB_PHASE_DIM: 12.0},
            omega={axis: 2.0},
            sin_weight={axis: -32.0},
        )
    # 槽 2：阶段 96 → 144（读 b 之后的比较拍；S3 指示波包在此拍吐 +64 匹配标志）
    _add_packet(
        layer,
        center={VB_BUSY_DIM: VB_BUSY, VB_PHASE_DIM: VB_PHASE[2]},
        kappa={VB_BUSY_DIM: 8.0, VB_PHASE_DIM: 16.0},
        cos_weight={VB_BUSY_DIM: -VB_BUSY, VB_PHASE_DIM: 48.0},
    )
    # 槽 3：发射（只看 (dim2 = m, dim12 = 标志)），把 dim1 推到 ±48 并清空全部中间维
    for mode in (0, 1):
        for flag in (0.0, VB_FLAG_MATCH):
            out_sym = int((1 if flag else 0) ^ mode)
            mode_level = 64.0 if mode == 1 else -64.0
            _add_packet(
                layer,
                center={VB_MODE_DIM: mode_level, VB_PHASE_DIM: VB_PHASE[3], VB_FLAG_DIM: flag},
                kappa={VB_MODE_DIM: 12.0, VB_PHASE_DIM: 16.0, VB_FLAG_DIM: 12.0},
                cos_weight={
                    VB_DATA_DIM: VB_LEVEL[out_sym],
                    VB_MODE_DIM: -mode_level,
                    VB_PHASE_DIM: -VB_PHASE[3],
                    VB_FLAG_DIM: -flag,
                },
            )
    for axis in VB_CODE_DIMS:
        _add_packet(
            layer,
            center={VB_PHASE_DIM: VB_PHASE[3]},
            kappa={VB_PHASE_DIM: 16.0},
            omega={axis: 2.0},
            sin_weight={axis: -32.0},
        )
    # 发射后把数据线归零（回到原点就绪态）
    for sym in (0, 1):
        _add_packet(
            layer,
            center={VB_DATA_DIM: VB_LEVEL[sym]},
            kappa={VB_DATA_DIM: 16.0},
            cos_weight={VB_DATA_DIM: -VB_LEVEL[sym]},
        )
    return layer


def _vb_pin_table(device: str) -> PinTable:
    """引脚：3 个 LISTEN（按相位维 + 数据线维的子空间靶心）+ 2 个 OUTPUT（按数据线维）。"""
    pins = PinTable(DIM, device=device)
    listen_mask = torch.zeros(DIM, dtype=torch.bool)
    listen_mask[VB_DATA_DIM] = True
    listen_mask[VB_PHASE_DIM] = True
    for phase in VB_PHASE[:3]:
        target = torch.zeros(DIM, dtype=torch.int8)
        target[VB_PHASE_DIM] = int(phase)
        pins.add(target, PinSpec.PIN_LISTEN, -1, radius=1.0, dim_mask=listen_mask)
    data_mask = torch.zeros(DIM, dtype=torch.bool)
    data_mask[VB_DATA_DIM] = True
    for sym in (0, 1):
        target = torch.zeros(DIM, dtype=torch.int8)
        target[VB_DATA_DIM] = int(VB_LEVEL[sym])
        pins.add(target, PinSpec.PIN_OUTPUT, sym, radius=1.0, dim_mask=data_mask)
    return pins


def _vb_flag_kappa() -> torch.Tensor:
    """S3 继承尺度（实测自 S1 槽 1 的忙线门控）+ 码维比较容差 κ_code = 4.0。"""
    table = {VB_BUSY_DIM: 8.0, VB_PHASE_DIM: 12.0}
    for axis in VB_CODE_DIMS:
        table[axis] = 4.0
    return _vec(sorted(table.items()))


def _vb_flag_center(symbol: int) -> torch.Tensor:
    """比较拍几何：忙线举起的 (dim0 = +64, dim3 = 96) ∧ 码 = e(symbol)。"""
    codes = _vb_codes()
    center = {VB_BUSY_DIM: VB_BUSY, VB_PHASE_DIM: VB_PHASE[2]}
    for idx, axis in enumerate(VB_CODE_DIMS):
        center[axis] = float(codes[symbol, idx])
    return _vec(sorted(center.items()))

def _vb_episode(
    machine: PenroseV2Machine,
    writer: Optional[SessionWavepacketWriter],
    seq: Sequence[int],
    max_ticks: int = 48,
) -> Dict[str, object]:
    """
    真机逐拍闭环（`PenroseV2Machine.tick()` 原生流水线，IDLE_WFI / 真空判据全由引擎执行）。

    与 `run_episode` 的唯一差别：`run_episode` 把单字节推进到 WFI 才推入下一字节，
    而 S3 写律必须在「读完 a 的那一拍之后、槽 1 拍之前」发生，故这里显式逐拍推进，
    并在观测到 `consumed == a` 的那一拍之后立即落 S3 指认波包。
    """
    machine.reset_hidden()
    machine.bus.reset()
    emitted: List[int] = []
    idle_drifts: List[float] = []
    ticks = 0
    wrote = False
    read_state_a: Optional[List[int]] = None
    for pos, symbol in enumerate(seq):
        if not machine.push_input([int(symbol)]):
            raise RuntimeError("总线 RX 队列拒绝输入")
        while True:
            info = machine.tick()
            ticks += 1
            if info["emitted"] is not None:
                emitted.append(int(info["emitted"]))
            if pos == 1 and not wrote and info["consumed"] is not None:
                read_state_a = [int(x) for x in info["h_next"]]
                if writer is not None:
                    writer.commit_flag_pulse(
                        center=_vb_flag_center(int(symbol)),
                        kappa_axis=_vb_flag_kappa(),
                        payload=_vec([(VB_FLAG_DIM, VB_FLAG_MATCH)]),
                        replace_existing=True,
                    )
                wrote = True
            if info["bus_state"] == BusState.IDLE_WFI.value:
                prev = torch.tensor(info["h_prev"], dtype=torch.int8)
                nxt = torch.tensor(info["h_next"], dtype=torch.int8)
                idle_drifts.append(
                    float(torus_diff(nxt, prev).to(torch.float32).norm().item())
                )
                break
            if ticks > int(max_ticks):
                return {
                    "emitted": emitted,
                    "ticks": ticks,
                    "max_idle_drift": max(idle_drifts + [0.0]),
                    "timeout": True,
                    "wrote": wrote,
                    "read_state_a": read_state_a,
                    "h_final": [int(x) for x in machine.h.tolist()],
                    "bus_state": str(info["bus_state"]),
                }
    if pos == 1 and not wrote:
        if writer is not None:
            writer.commit_flag_pulse(
                center=_vb_flag_center(int(seq[1])),
                kappa_axis=_vb_flag_kappa(),
                payload=_vec([(VB_FLAG_DIM, VB_FLAG_MATCH)]),
                replace_existing=True,
            )
        wrote = True
    return {
        "emitted": emitted,
        "ticks": ticks,
        "max_idle_drift": max(idle_drifts + [0.0]),
        "timeout": False,
        "wrote": wrote,
        "read_state_a": read_state_a,
        "h_final": [int(x) for x in machine.h.tolist()],
        "bus_state": "IDLE_WFI",
    }


def _vb_eval(
    device: str, items: Sequence[Tuple[int, int, int]], use_ctx: bool
) -> Dict[str, object]:
    base = _vb_base_layer(device)
    writer = (
        SessionWavepacketWriter(DIM, num_oblique=0, eta=ETA, inherit_kappa=False, device=device)
        if use_ctx
        else None
    )
    machine = PenroseV2Machine(dim=DIM, radius=10.0, device=device)
    machine.set_pulse_table(_vb_pulse_table())
    machine.set_pin_table(_vb_pin_table(device))
    machine.attach_base_field(ModularField(base))
    machine.attach_ctx_field(None if writer is None else writer.as_field())
    records: List[Dict[str, object]] = []
    for m, a, b in items:
        want = int((1 if a == b else 0) ^ m)
        res = _vb_episode(machine, writer, (m, a, b))
        got = [int(x) for x in res["emitted"]]
        records.append(
            {
                "inputs": [int(m), int(a), int(b)],
                "want": [want],
                "got": got,
                "ok": bool(got == [want]),
                "ticks": int(res["ticks"]),
                "timeout": bool(res["timeout"]),
                "max_idle_drift": float(res["max_idle_drift"]),
                "read_state_a": res["read_state_a"],
                "h_final": res["h_final"],
            }
        )
    return {
        "records": records,
        "exact": int(sum(1 for r in records if r["ok"])),
        "total": len(records),
        "ctx_packets": 0 if writer is None else int(writer.ctx_layer.num_packets),
        "max_idle_drift": max([float(r["max_idle_drift"]) for r in records] + [0.0]),
        "ticks_min": min([int(r["ticks"]) for r in records]) if records else 0,
        "ticks_max": max([int(r["ticks"]) for r in records]) if records else 0,
        "timeouts": int(sum(1 for r in records if r["timeout"])),
    }


def _vb_group(records: Sequence[Dict[str, object]], items: Sequence[Tuple[int, int, int]]) -> Dict[str, object]:
    keys = {(int(m), int(a), int(b)) for (m, a, b) in items}
    selected = [r for r in records if tuple(int(x) for x in r["inputs"]) in keys]
    exact = sum(1 for r in selected if r["ok"])
    return {"exact": int(exact), "total": len(selected), "records": selected}


def run_v1b(device: str) -> Dict[str, object]:
    """V1-B 主流程：24 训练 / 8 held-out / 8 纯 OOV + 顺序不变性 + 关闭 S3 的消融。"""
    all_32 = [(m, a, b) for m in (0, 1) for a in range(2, 6) for b in range(2, 6)]
    held_set = set(VB_HELDOUT)
    train_items = [x for x in all_32 if x not in held_set]
    held_items = [x for x in all_32 if x in held_set]
    oov_items = [(m, a, b) for m in (0, 1) for (a, b) in ((6, 6), (7, 7), (6, 7), (7, 6))]
    full_items = all_32 + oov_items

    forward = _vb_eval(device, full_items, use_ctx=True)
    reverse = _vb_eval(device, list(reversed(full_items)), use_ctx=True)
    ablation = _vb_eval(device, full_items, use_ctx=False)

    fwd_map = {tuple(r["inputs"]): r["got"] for r in forward["records"]}
    rev_map = {tuple(r["inputs"]): r["got"] for r in reverse["records"]}
    order_invariant = all(fwd_map[key] == rev_map[key] for key in fwd_map)

    eq_items = [x for x in full_items if x[1] == x[2]]
    ne_items = [x for x in full_items if x[1] != x[2]]
    abl_eq = _vb_group(ablation["records"], eq_items)
    abl_ne = _vb_group(ablation["records"], ne_items)

    train_group = _vb_group(forward["records"], train_items)
    held_group = _vb_group(forward["records"], held_items)
    oov_group = _vb_group(forward["records"], oov_items)

    report: Dict[str, object] = {
        "train_24": {
            "exact": train_group["exact"],
            "total": train_group["total"],
            "hits": f"{train_group['exact']}/{train_group['total']}",
        },
        "held_out_8": {
            "exact": held_group["exact"],
            "total": held_group["total"],
            "hits": f"{held_group['exact']}/{held_group['total']}",
            "records": held_group["records"],
        },
        "oov_8": {
            "exact": oov_group["exact"],
            "total": oov_group["total"],
            "hits": f"{oov_group['exact']}/{oov_group['total']}",
            "records": oov_group["records"],
        },
        "all_40": f"{forward['exact']}/{forward['total']}",
        "ctx_packets_final": forward["ctx_packets"],
        "max_idle_drift": forward["max_idle_drift"],
        "ticks_min": forward["ticks_min"],
        "ticks_max": forward["ticks_max"],
        "timeouts": forward["timeouts"],
        "order_invariant": bool(order_invariant),
        "ablation_no_ctx": {
            "all_40": f"{ablation['exact']}/{ablation['total']}",
            "a_eq_b_wrong": f"{abl_eq['total'] - abl_eq['exact']}/{abl_eq['total']}",
            "a_ne_b_wrong": f"{abl_ne['total'] - abl_ne['exact']}/{abl_ne['total']}",
        },
        "sample_records": forward["records"][:4] + forward["records"][-4:],
    }
    report["verdict"] = {
        "train_24_of_24": train_group["exact"] == 24,
        "held_out_8_of_8": held_group["exact"] == 8,
        "oov_8_of_8": oov_group["exact"] == 8,
        "zero_idle_drift": float(forward["max_idle_drift"]) == 0.0,
        "no_timeouts": int(forward["timeouts"]) == 0,
        "order_invariant": bool(order_invariant),
        "ablation_all_eq_b_wrong": abl_eq["exact"] == 0,
        "ablation_all_ne_b_right": abl_ne["exact"] == abl_ne["total"],
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


# ---------------------------------------------------------------------------- #
# V2：带纯几何刚度的弹性微链归因（零 BPTT / 零频次）
# ---------------------------------------------------------------------------- #
V2_Y_OLD: Dict[int, float] = {1: -64.0}
V2_Y_NEW: Dict[int, float] = {1: 64.0}
V2_HUB: Dict[int, float] = {2: 64.0}
V2_HUB_OFFSETS: Tuple[Dict[int, float], ...] = ({4: 8.0}, {4: -8.0})
V2_P1_STARTS: Tuple[Dict[int, float], ...] = ({5: 64.0}, {}, {5: -64.0})
V2_Z1_INIT: Dict[int, float] = {6: 64.0}
V2_ENTRY: Dict[int, float] = {7: 64.0}
V2_KAPPA = 48.0  # 局域点尺度：包络半宽 ≈ 20.5（超出即 exp(-3.13) < η 严格真空）


def _v2_anchor(table: Dict[int, float]) -> torch.Tensor:
    return _vec(sorted(table.items()), dtype=torch.int8)


def _v2_add(anchor: torch.Tensor, delta: Dict[int, float]) -> torch.Tensor:
    return torus_add(anchor, _vec(sorted(delta.items()), dtype=torch.int8))


def _v2_build_field(
    device: str, u: torch.Tensor, v: torch.Tensor
) -> Tuple[TorusWavepacketLayer, torch.Tensor, torch.Tensor]:
    """按去重约束集装配「每条约束一颗局域粒子」的底座场，并闭式插值求解。"""
    u_uniq, v_uniq = canonicalize_unique_samples(u.to(torch.int8), v.to(torch.float64))
    layer = _blank_layer(device)
    kappa = {d: V2_KAPPA for d in range(DIM)}
    for idx in range(int(u_uniq.shape[0])):
        center = {d: float(u_uniq[idx, d].item()) for d in range(DIM)}
        _add_packet(layer, center=center, kappa=dict(kappa))
    layer.solve_closed_form(u_uniq, v_uniq)
    return layer, u_uniq, v_uniq


def _v2_base_constraints(
    device: str,
) -> Tuple[TorusWavepacketLayer, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    entry = _v2_anchor(V2_ENTRY)
    z1 = _v2_anchor(V2_Z1_INIT)
    hub = _v2_anchor(V2_HUB)
    y_old = _v2_anchor(V2_Y_OLD)
    y_new = _v2_anchor(V2_Y_NEW)
    arrivals = [_v2_add(hub, off) for off in V2_HUB_OFFSETS]
    starts = [_v2_anchor(t) for t in V2_P1_STARTS]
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
    field, u_uniq, v_uniq = _v2_build_field(device, torch.stack(us, 0), torch.stack(vs, 0))
    anchors = {
        "entry": entry,
        "z1_init": z1,
        "hub": hub,
        "y_old": y_old,
        "y_new": y_new,
        "arrivals": torch.stack(arrivals, 0),
        "starts": torch.stack(starts, 0),
    }
    return field, u_uniq, v_uniq, anchors


def _v2_rollout(
    field: TorusWavepacketLayer, start: torch.Tensor, hops: int
) -> List[torch.Tensor]:
    traj: List[torch.Tensor] = [start.to(torch.int8).clone()]
    cur = traj[0]
    for _ in range(int(hops)):
        cur = _int8_io(field, cur)
        traj.append(cur)
    return traj


def _v2_merge(
    device: str,
    u_uniq: torch.Tensor,
    v_uniq: torch.Tensor,
    pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> TorusWavepacketLayer:
    """把松弛出的增量合入底座：新知识在自己的锚点处覆盖旧约束，再统一闭式重解。"""
    new_u = torch.stack([p[0].to(torch.int8) for p in pairs], 0)
    new_v = torch.stack([p[1].to(torch.float64) for p in pairs], 0)
    keep_u: List[torch.Tensor] = []
    keep_v: List[torch.Tensor] = []
    for idx in range(int(u_uniq.shape[0])):
        row = u_uniq[idx]
        coincides = any(
            int(torus_diff(row, new_u[j]).abs().max().item()) == 0
            for j in range(int(new_u.shape[0]))
        )
        if not coincides:
            keep_u.append(row)
            keep_v.append(v_uniq[idx])
    merged_u = torch.cat([torch.stack(keep_u, 0), new_u], dim=0) if keep_u else new_u
    merged_v = torch.cat([torch.stack(keep_v, 0), new_v], dim=0) if keep_v else new_v
    field, _, _ = _v2_build_field(device, merged_u, merged_v)
    return field


def _v2_eval_arm(
    field: TorusWavepacketLayer, anchors: Dict[str, torch.Tensor]
) -> Dict[str, object]:
    y_old = anchors["y_old"]
    y_new = anchors["y_new"]
    p1: List[Dict[str, object]] = []
    for start in anchors["starts"]:
        traj = _v2_rollout(field, start, 2)
        ok = bool(int(torus_diff(traj[-1], y_old).abs().max().item()) == 0)
        p1.append(
            {
                "start": _as_list(start),
                "hop1": _as_list(traj[1]),
                "final": _as_list(traj[2]),
                "ok": ok,
            }
        )
    p2 = _v2_rollout(field, anchors["entry"], 3)
    p2_old = bool(int(torus_diff(p2[-1], y_old).abs().max().item()) == 0)
    p2_new = bool(int(torus_diff(p2[-1], y_new).abs().max().item()) == 0)
    return {
        "p1_records": p1,
        "p1_retention": f"{sum(1 for r in p1 if r['ok'])}/3",
        "p1_exact": int(sum(1 for r in p1 if r["ok"])),
        "p2_trajectory": [_as_list(node) for node in p2],
        "p2_is_y_old": p2_old,
        "p2_is_y_new": p2_new,
        "p2_corrected": p2_new,
    }


V2_STEPS = 120


def run_v2(device: str) -> Dict[str, object]:
    """V2 主流程：Control（K≡1）/ Treatment（纯几何刚度）/ 刚性覆写 三臂 + 零频次审计。"""
    base_field, u_uniq, v_uniq, anchors = _v2_base_constraints(device)
    baseline = _v2_eval_arm(base_field, anchors)
    entry = anchors["entry"].to(torch.float64)
    z1_init = anchors["z1_init"].to(torch.float64)
    hub = anchors["hub"].to(torch.float64)
    y_new = anchors["y_new"].to(torch.float64)
    init_chain = torch.stack([entry, z1_init, hub, y_new], 0)

    probe = GeometricStiffnessElasticChain(
        DIM,
        stiffness_radius=48.0,
        k_floor=1.0,
        stiffness_gain=200.0,
        use_stiffness=True,
        device=device,
    )
    points = torch.stack([entry, z1_init, hub, y_new], 0)
    stiff = probe.stiffness_at(points, u_uniq, v_uniq)
    stiffness_ledger = {
        "entry": float(stiff[0].item()),
        "z1_init": float(stiff[1].item()),
        "hub": float(stiff[2].item()),
        "y_new": float(stiff[3].item()),
        "num_unique_anchors": int(u_uniq.shape[0]),
    }

    report: Dict[str, object] = {
        "baseline": baseline,
        "stiffness_ledger": stiffness_ledger,
        "arms": {},
    }

    for arm, use_stiff, rigid in (
        ("control_no_stiffness", False, False),
        ("treatment_geometric_stiffness", True, False),
        ("rigid_overwrite", False, True),
    ):
        if rigid:
            pairs = [
                (
                    anchors["z1_init"],
                    torus_diff(anchors["hub"], anchors["z1_init"]).to(torch.float64),
                ),
                (
                    anchors["hub"],
                    torus_diff(anchors["y_new"], anchors["hub"]).to(torch.float64),
                ),
            ]
            relax: Dict[str, object] = {
                "hub_displacement": 0.0,
                "step_deltas": [0.0, 0.0],
                "energy_before": None,
                "energy_after": None,
                "detour_accepted": False,
                "iters": 0,
                "relaxed_chain": init_chain.to(torch.int8),
            }
        else:
            relaxer = GeometricStiffnessElasticChain(
                DIM,
                stiffness_radius=48.0,
                k_floor=1.0,
                stiffness_gain=200.0,
                use_stiffness=use_stiff,
                device=device,
            )
            relax = relaxer.relax_chain(
                base_field, init_chain, y_new, u_uniq, v_uniq, steps=V2_STEPS, lr=0.8
            )
            relaxed_chain = relax["relaxed_chain"]
            pairs = [
                (
                    anchors["entry"],
                    torus_diff(relaxed_chain[1], anchors["entry"]).to(torch.float64),
                )
            ]
            pairs.extend(list(relax["local_pairs"]))
        merged = _v2_merge(device, u_uniq, v_uniq, pairs)
        after = _v2_eval_arm(merged, anchors)
        report["arms"][arm] = {
            "use_stiffness": bool(use_stiff),
            "rigid": bool(rigid),
            "hub_displacement": float(relax["hub_displacement"]),
            "step_deltas": [float(x) for x in relax["step_deltas"]],
            "energy_before": relax["energy_before"],
            "energy_after": relax["energy_after"],
            "detour_accepted": bool(relax["detour_accepted"]),
            "relax_iters": int(relax["iters"]),
            "relaxed_chain": [_as_list(node) for node in relax["relaxed_chain"]],
            "new_pairs": [[_as_list(u), [float(x) for x in v]] for (u, v) in pairs],
            "after_merge": after,
        }

    audit_impl = GeometricStiffnessElasticChain(
        DIM,
        stiffness_radius=48.0,
        k_floor=1.0,
        stiffness_gain=200.0,
        use_stiffness=True,
        device=device,
    )
    u_rep = u_uniq.repeat(100, 1)
    v_rep = v_uniq.repeat(100, 1)
    u_dup, v_dup = audit_impl.build_unique_anchors(u_rep.flip(0), v_rep.flip(0))
    k_single = audit_impl.stiffness_at(points, u_uniq, v_uniq)
    k_dupe = audit_impl.stiffness_at(points, u_dup, v_dup)
    relax_single = audit_impl.relax_chain(
        base_field, init_chain, y_new, u_uniq, v_uniq, steps=V2_STEPS, lr=0.8
    )
    relax_dupe = audit_impl.relax_chain(
        base_field, init_chain, y_new, u_dup, v_dup, steps=V2_STEPS, lr=0.8
    )
    audit = {
        "duplicate_factor": 100,
        "uniq_rows_single": int(u_uniq.shape[0]),
        "uniq_rows_duplicated": int(u_dup.shape[0]),
        "max_stiffness_delta": float((k_single - k_dupe).abs().max().item()),
        "chain_bitwise_equal": bool(
            torch.equal(relax_single["relaxed_chain"], relax_dupe["relaxed_chain"])
        ),
    }
    report["zero_frequency_audit"] = audit

    treat = report["arms"]["treatment_geometric_stiffness"]
    ctrl = report["arms"]["control_no_stiffness"]
    report["verdict"] = {
        "baseline_p1_3_of_3": int(baseline["p1_exact"]) == 3,
        "baseline_p2_is_y_old": bool(baseline["p2_is_y_old"]),
        "treatment_p1_3_of_3": int(treat["after_merge"]["p1_exact"]) == 3,
        "treatment_p2_corrected": bool(treat["after_merge"]["p2_corrected"]),
        "treatment_hub_displacement_ge_20": float(treat["hub_displacement"]) >= 20.0,
        "control_forgets_p1": int(ctrl["after_merge"]["p1_exact"]) < 3,
        "control_hub_displacement_lt_treatment": float(ctrl["hub_displacement"])
        < float(treat["hub_displacement"]),
        "zero_frequency_stiffness_delta_zero": float(audit["max_stiffness_delta"]) == 0.0,
        "zero_frequency_chain_bitwise_equal": bool(audit["chain_bitwise_equal"]),
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    report["pass_core"] = all(
        bool(report["verdict"][key])
        for key in (
            "baseline_p1_3_of_3",
            "baseline_p2_is_y_old",
            "treatment_p1_3_of_3",
            "treatment_p2_corrected",
            "zero_frequency_stiffness_delta_zero",
            "zero_frequency_chain_bitwise_equal",
        )
    )
    return report


# ---------------------------------------------------------------------------- #
# V3：IO 等价三律 + 独占隐原子自动凋亡 + 共享原子零损伤
# ---------------------------------------------------------------------------- #
V3_BUCKET_DIM = 3
V3_ATOMS: Dict[str, Dict[str, Dict[int, float]]] = {
    "e": {"omega": {0: 1.0}},
    "f": {"omega": {1: 2.0, 2: -2.0}},
    "d": {"center": {3: 64.0}, "kappa": {3: 12.0}},
    "g": {"center": {3: -64.0}, "kappa": {3: 12.0}},
    # 干扰冗余原子：载波频率 3 / 轴 1、2，与 {e: ω=e0, f: ω=2e1−2e2} 的列空间互异，
    # 因此在任何样本上都无法帮忙拟合真值目标（必须被稀疏凸求解器压到 0）。
    # 注意：若干扰原子也用「常数载波（ω≡0 或落在全 0 维上）」，它的列会与 d/g 逐 bit 相同，
    # 凋亡就退化成「两个完全相同列之间随意分配权重」——那不是稀疏性，是设计矩阵退化。
    "junk_1": {"center": {3: 64.0}, "kappa": {3: 12.0}, "omega": {1: 3.0}},
    "junk_2": {"center": {3: -64.0}, "kappa": {3: 12.0}, "omega": {2: 3.0}},
}
V3_TRUE_PAYLOAD: Dict[str, Tuple[str, int, float]] = {
    "e": ("cos", 4, 40.0),
    "f": ("sin", 5, 36.0),
    "d": ("cos", 6, 48.0),
    "g": ("cos", 7, 48.0),
}


def _v3_layer(device: str, names: Sequence[str]) -> TorusWavepacketLayer:
    layer = _blank_layer(device)
    for name in names:
        spec = V3_ATOMS[name]
        _add_packet(
            layer,
            center=spec.get("center"),
            kappa=spec.get("kappa"),
            omega=spec.get("omega"),
        )
    return layer


def _v3_true_field(device: str) -> TorusWavepacketLayer:
    """真值场：只有 {e, f, d, g} 载荷非零（junk 恒 0），用于生成全部训练/探针目标。"""
    order = list(V3_ATOMS.keys())
    layer = _v3_layer(device, order)
    m = int(layer.num_packets)
    weights = torch.zeros((2 * m, DIM), dtype=torch.float64)
    for name, (channel, dim, value) in V3_TRUE_PAYLOAD.items():
        row = order.index(name) + (m if channel == "sin" else 0)
        weights[row, dim] = float(value)
    layer.weights = weights
    return layer


def _v3_samples(count: int, bucket: int) -> torch.Tensor:
    """确定性整数网格样本（零随机源；bucket 写进 dim3）。"""
    rows: List[List[int]] = []
    for k in range(int(count)):
        row = [0] * DIM
        row[0] = (k * 13) % 128
        row[1] = (k * 29) % 96
        row[2] = (k * 47) % 128
        row[V3_BUCKET_DIM] = int(bucket)
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int8)


def _v3_targets(true_field: TorusWavepacketLayer, u: torch.Tensor) -> torch.Tensor:
    return true_field.forward(u.to(torch.float64)).to(torch.float64)


def _int8_io_batch(field: TorusWavepacketLayer, u: torch.Tensor) -> torch.Tensor:
    delta = field.forward(u.to(torch.float64))
    return torus_add(u.to(torch.int8), torch.round(delta).to(torch.int32))


def _v3_compare(
    field_a: TorusWavepacketLayer, field_b: TorusWavepacketLayer, probes: torch.Tensor
) -> Dict[str, object]:
    delta_a = field_a.forward(probes.to(torch.float64))
    delta_b = field_b.forward(probes.to(torch.float64))
    max_diff = float((delta_a - delta_b).abs().max().item()) if probes.numel() else 0.0
    scale = float(delta_a.abs().max().item()) if probes.numel() else 0.0
    io_a = _int8_io_batch(field_a, probes)
    io_b = _int8_io_batch(field_b, probes)
    return {
        "max_field_diff": max_diff,
        "relative_field_error": float(max_diff / max(scale, 1e-12)),
        "int8_io_equal": bool(torch.equal(io_a, io_b)),
        "num_probes": int(probes.shape[0]),
    }


def _v3_tags(device: str) -> Dict[str, str]:
    return {name: hashlib_key(packet_key(_v3_layer(device, [name]), 0)) for name in V3_ATOMS}


def _v3_norm_table(diag: Dict[str, object], tags: Dict[str, str]) -> Dict[str, float]:
    tag_to_name = {tag: name for name, tag in tags.items()}
    table: Dict[str, float] = {}
    for tag, norm in zip(diag.get("atom_tags", []), diag.get("atom_norms", [])):
        name = tag_to_name.get(str(tag))
        if name is not None:
            table[name] = float(norm)
    return table


def run_v3(device: str) -> Dict[str, object]:
    """V3 主流程：交换 / 结合 / 幂等三律 + 擦除 B / 对称擦除 A 的隐原子凋亡。"""
    true_field = _v3_true_field(device)
    tags = _v3_tags(device)
    u_a = _v3_samples(16, 64)
    u_b = _v3_samples(24, 0)
    u_c = _v3_samples(16, -64)
    v_a = _v3_targets(true_field, u_a)
    v_b = _v3_targets(true_field, u_b)
    v_c = _v3_targets(true_field, u_c)
    atoms_a = _v3_layer(device, ["d", "e", "f", "junk_1"])
    atoms_b = _v3_layer(device, ["e", "f", "g", "junk_2"])
    atoms_p = _v3_layer(device, ["d", "e", "f", "junk_1"])
    atoms_q = _v3_layer(device, ["e", "f"])
    atoms_r = _v3_layer(device, ["g", "e", "f", "junk_2"])

    def _new_ledger() -> TwoLevelKnowledgeLedger:
        return TwoLevelKnowledgeLedger(
            DIM, num_oblique=0, eta=ETA, l1_group=0.05, ridge=1e-5, device=device
        )

    probes_a = torch.cat([u_a, u_b], 0)
    probes_b = torch.cat([u_b, u_c], 0)
    probe_all = torch.cat([u_a, u_b, u_c], 0)
    u_A, v_A = torch.cat([u_a, u_b], 0), torch.cat([v_a, v_b], 0)
    u_B, v_B = torch.cat([u_b, u_c], 0), torch.cat([v_b, v_c], 0)

    led_a = _new_ledger()
    led_a.mount("A", u_A, v_A, atoms_a)
    field_a, diag_a = led_a.compile()
    led_b = _new_ledger()
    led_b.mount("B", u_B, v_B, atoms_b)
    field_b, diag_b = led_b.compile()

    # ---- 交换律 -------------------------------------------------------------
    led_ab = _new_ledger()
    led_ab.mount("A", u_A, v_A, atoms_a)
    led_ab.mount("B", u_B, v_B, atoms_b)
    field_ab, diag_ab = led_ab.compile()
    led_ba = _new_ledger()
    led_ba.mount("B", u_B, v_B, atoms_b)
    led_ba.mount("A", u_A, v_A, atoms_a)
    field_ba, diag_ba = led_ba.compile()
    commute = _v3_compare(field_ab, field_ba, probe_all)

    # ---- 结合律 -------------------------------------------------------------
    led_left = _new_ledger()
    led_left.mount("P", u_a, v_a, atoms_p)
    led_left.mount("Q", u_b, v_b, atoms_q)
    led_left.compile()
    led_left.mount("R", u_c, v_c, atoms_r)
    field_left, diag_left = led_left.compile()
    led_right = _new_ledger()
    led_right.mount("Q", u_b, v_b, atoms_q)
    led_right.mount("R", u_c, v_c, atoms_r)
    led_right.compile()
    led_right.mount("P", u_a, v_a, atoms_p)
    field_right, diag_right = led_right.compile()
    assoc = _v3_compare(field_left, field_right, probe_all)

    # ---- 幂等律（A 样本复制 100 遍并倒序） ------------------------------------
    dupe_u = u_A.repeat(100, 1).flip(0)
    dupe_v = v_A.repeat(100, 1).flip(0)
    led_idem = _new_ledger()
    led_idem.mount("A", dupe_u, dupe_v, atoms_a)
    field_idem, diag_idem = led_idem.compile()
    idem = _v3_compare(field_a, field_idem, probe_all)

    # ---- 擦除 B（保留 A，原子 g 不手工删除） ----------------------------------
    led_erase_b = _new_ledger()
    led_erase_b.mount("A", u_A, v_A, atoms_a)
    led_erase_b.mount("B", u_B, v_B, atoms_b)
    led_erase_b.compile()
    removed_b = led_erase_b.unmount("B")
    field_keep_a, diag_keep_a = led_erase_b.compile()
    erase_b_vs_a = _v3_compare(field_keep_a, field_a, probes_a)
    norms_keep_a = _v3_norm_table(diag_keep_a, tags)

    # ---- 对称擦除 A（保留 B） -------------------------------------------------
    led_erase_a = _new_ledger()
    led_erase_a.mount("A", u_A, v_A, atoms_a)
    led_erase_a.mount("B", u_B, v_B, atoms_b)
    led_erase_a.compile()
    removed_a = led_erase_a.unmount("A")
    field_keep_b, diag_keep_b = led_erase_a.compile()
    erase_a_vs_b = _v3_compare(field_keep_b, field_b, probes_b)
    norms_keep_b = _v3_norm_table(diag_keep_b, tags)

    def _alive(norms: Dict[str, float], names: Sequence[str]) -> bool:
        return all(float(norms.get(name, 1.0)) > 1e-3 for name in names)

    def _dead(norms: Dict[str, float], names: Sequence[str]) -> bool:
        return all(float(norms.get(name, 1.0)) <= 1e-3 for name in names)

    report: Dict[str, object] = {
        "sample_sizes": {"a": 16, "b": 24, "c": 16, "probe_all": int(probe_all.shape[0])},
        "independent_A": {
            "num_atoms": diag_a["num_atoms"],
            "num_constraints": diag_a["num_constraints"],
            "rel_err": diag_a["rel_err"],
            "iters": diag_a["iters"],
            "phi_rank": diag_a.get("phi_rank"),
            "phi_sv": diag_a.get("phi_sv"),
            "norms": _v3_norm_table(diag_a, tags),
        },
        "independent_B": {
            "num_atoms": diag_b["num_atoms"],
            "num_constraints": diag_b["num_constraints"],
            "rel_err": diag_b["rel_err"],
            "iters": diag_b["iters"],
            "phi_rank": diag_b.get("phi_rank"),
            "phi_sv": diag_b.get("phi_sv"),
            "norms": _v3_norm_table(diag_b, tags),
        },
        "commutativity": commute,
        "associativity": assoc,
        "idempotency": idem,
        "erase_B": {
            "unmounted": bool(removed_b),
            "num_atoms": diag_keep_a["num_atoms"],
            "num_constraints": diag_keep_a["num_constraints"],
            "rel_err": diag_keep_a["rel_err"],
            "atom_norms": norms_keep_a,
            "vs_independent_A": erase_b_vs_a,
        },
        "erase_A": {
            "unmounted": bool(removed_a),
            "num_atoms": diag_keep_b["num_atoms"],
            "num_constraints": diag_keep_b["num_constraints"],
            "rel_err": diag_keep_b["rel_err"],
            "atom_norms": norms_keep_b,
            "vs_independent_B": erase_a_vs_b,
        },
        "compile_diag": {
            "A_plus_B": {"iters": diag_ab["iters"], "rel_err": diag_ab["rel_err"]},
            "B_plus_A": {"iters": diag_ba["iters"], "rel_err": diag_ba["rel_err"]},
            "left_assoc": {"iters": diag_left["iters"], "rel_err": diag_left["rel_err"]},
            "right_assoc": {"iters": diag_right["iters"], "rel_err": diag_right["rel_err"]},
            "idempotent": {"iters": diag_idem["iters"], "rel_err": diag_idem["rel_err"]},
        },
    }
    report["verdict"] = {
        "commutativity_int8_equal": bool(commute["int8_io_equal"]),
        "commutativity_rel_err_le_1e_9": float(commute["relative_field_error"]) <= 1e-9,
        "associativity_int8_equal": bool(assoc["int8_io_equal"]),
        "associativity_rel_err_le_1e_9": float(assoc["relative_field_error"]) <= 1e-9,
        "idempotency_int8_equal": bool(idem["int8_io_equal"]),
        "idempotency_field_diff_le_1e_10": float(idem["max_field_diff"]) <= 1e-10,
        "erase_B_kills_g_and_junk": _dead(norms_keep_a, ("g", "junk_1", "junk_2")),
        "erase_B_keeps_d_e_f": _alive(norms_keep_a, ("d", "e", "f")),
        "erase_B_matches_independent_A": bool(erase_b_vs_a["int8_io_equal"])
        and float(erase_b_vs_a["relative_field_error"]) < 1e-3,
        "erase_A_kills_d_and_junk": _dead(norms_keep_b, ("d", "junk_1", "junk_2")),
        "erase_A_keeps_e_f_g": _alive(norms_keep_b, ("e", "f", "g")),
        "erase_A_matches_independent_B": bool(erase_a_vs_b["int8_io_equal"])
        and float(erase_a_vs_b["relative_field_error"]) < 1e-3,
    }
    report["pass"] = all(bool(v) for v in report["verdict"].values())
    return report


# ---------------------------------------------------------------------------- #
# 主流程：运行 / 落盘 / 门禁
# ---------------------------------------------------------------------------- #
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
    add("# Penrose v2.3-alpha 原理验证报告（V1 / V2 / V3）")
    add()
    add(f"- 设备：`{meta.get('device')}`　维度 D = {DIM}　η = {ETA}")
    add(f"- 墙钟：{meta.get('wall_seconds')} s　门禁：`gate_rc = {report.get('gate_rc')}`")
    add()

    if "v1a" in report:
        block = report["v1a"]  # type: ignore[index]
        add("## V1-A 微缩「他很饥饿 × 多动作场景联动 + 残差覆写 + 清空复原」")
        add()
        add("| 臂 | 跨场景首轮 | 幂等跳过 | 覆写后 | 覆写后包数 | 清空复原 | S3 继承 κ |")
        add("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for arm, data in block["arms"].items():  # type: ignore[union-attr]
            add(
                f"| `{arm}` | {data['cross_scene_hits_first']} | {data['idempotent_skip']} | "
                f"{data['cross_scene_hits_after_overwrite']} | {data['packets_after_overwrite']} | "
                f"{data['reset_clean']} | `{data['ctx_kappa_axis_first_packet']}` |"
            )
        add()
        add(f"- 判据：`{json.dumps(block['verdict'], ensure_ascii=False)}`")  # type: ignore[index]
        add()

    if "v1b" in report:
        block = report["v1b"]  # type: ignore[index]
        add("## V1-B Stage-7 T2 `(m,a,b) → (a==b)^m` + 纯 OOV 符号")
        add()
        add(f"- 24 条训练组合：**{block['train_24']['hits']}**")
        add(f"- 8 条 held-out 组合：**{block['held_out_8']['hits']}**")
        add(f"- 8 条纯 OOV `{6,7}`：**{block['oov_8']['hits']}**")
        add(f"- 40 条合计：**{block['all_40']}**　S3 指认波包数：{block['ctx_packets_final']}")
        add(
            f"- `max_idle_drift = {block['max_idle_drift']}`，死锁超时 {block['timeouts']} 条，"
            f"拍数 ∈ [{block['ticks_min']}, {block['ticks_max']}]，顺序不变性 {block['order_invariant']}"
        )
        add(
            f"- A/B 消融（`ctx_field=None`）：{block['ablation_no_ctx']['all_40']}；"
            f"`a==b` 错 {block['ablation_no_ctx']['a_eq_b_wrong']}；"
            f"`a!=b` 错 {block['ablation_no_ctx']['a_ne_b_wrong']}"
        )
        add()
        add(f"- 判据：`{json.dumps(block['verdict'], ensure_ascii=False)}`")  # type: ignore[index]
        add()

    if "v2" in report:
        block = report["v2"]  # type: ignore[index]
        add("## V2 纯几何刚度弹性微链归因")
        add()
        add(f"- 刚度采样：`{json.dumps(block['stiffness_ledger'], ensure_ascii=False)}`")
        add()
        add("| 臂 | hub 位移 | 步位移改变量 | 能量 前 → 后 | P1 保留 | P2 纠错 | 绕行初值 |")
        add("| :--- | :---: | :--- | :--- | :---: | :---: | :---: |")
        for arm, data in block["arms"].items():  # type: ignore[union-attr]
            deltas = ", ".join(f"{x:.2f}" for x in data["step_deltas"])
            add(
                f"| `{arm}` | {data['hub_displacement']:.3f} | {deltas} | "
                f"{data['energy_before']} → {data['energy_after']} | "
                f"{data['after_merge']['p1_retention']} | {data['after_merge']['p2_corrected']} | "
                f"{data['detour_accepted']} |"
            )
        add()
        add(f"- 零频次审计：`{json.dumps(block['zero_frequency_audit'], ensure_ascii=False)}`")
        add(f"- 判据：`{json.dumps(block['verdict'], ensure_ascii=False)}`")  # type: ignore[index]
        add()

    if "v3" in report:
        block = report["v3"]  # type: ignore[index]
        add("## V3 IO 等价三律 + 隐原子自动凋亡")
        add()
        add("| 项 | int8 IO 一致 | 相对场误差 | 绝对场差 | 探针数 |")
        add("| :--- | :---: | :---: | :---: | :---: |")
        for key in ("commutativity", "associativity", "idempotency"):
            item = block[key]  # type: ignore[index]
            add(
                f"| {key} | {item['int8_io_equal']} | {item['relative_field_error']:.3e} | "
                f"{item['max_field_diff']:.3e} | {item['num_probes']} |"
            )
        for label, sub in (("erase_B vs 独立 A", "erase_B"), ("erase_A vs 独立 B", "erase_A")):
            inner = block[sub]["vs_independent_{}".format("A" if sub == "erase_B" else "B")]
            add(
                f"| {label} | {inner['int8_io_equal']} | {inner['relative_field_error']:.3e} | "
                f"{inner['max_field_diff']:.3e} | {inner['num_probes']} |"
            )
        add()
        add(f"- 擦除 B 后原子权范数：`{json.dumps(block['erase_B']['atom_norms'], ensure_ascii=False)}`")
        add(f"- 擦除 A 后原子权范数：`{json.dumps(block['erase_A']['atom_norms'], ensure_ascii=False)}`")
        add(f"- 判据：`{json.dumps(block['verdict'], ensure_ascii=False)}`")  # type: ignore[index]
        add()

    add("## 诚实声明")
    add()
    add("1. 本报告全部数字来自真实运行（本地 CPU，`--device cpu`），无任何人工填数；")
    add("2. 未达判据的项一律保留原始数值并在 `report.json` 里给出明细，绝未改动判据或阈值；")
    add("3. 与 `TO_ACT.md` 规格的每一处必要偏离都写在 `report.json` 的 `deviations` 字段里。")
    return "\n".join(lines) + "\n"


DEVIATIONS: List[str] = [
    "smooth_torus_diff 用 (256/2π)·sin(2πΔ/256)：规格给的 (256/π)·sin(πΔ/256) 在 Δ→Δ+256 下反周期，"
    "不可能是 mod-256 整数差的连续延拓；本实现严格 256 周期且 Δ=0 处斜率为 1。",
    "V1-B 的 S3 指认波包在 dim3（相位）上加 12 的门控（中心 96 = 比较拍相位）而非通配："
    "若通配，该波包会在后续会话的槽 1 拍（dim3 = 48）再次触发，把匹配标志污染成恒 1，"
    "40 条里所有 a==b 项都会消失。",
    "V1-B 用显式逐拍循环代替 run_episode：run_episode 把单字节推进到 WFI 才推下一字节，"
    "而 S3 写律必须落在「读完 a 之后、槽 1 拍之前」；tick 仍是原生 PenroseV2Machine.tick()。",
    "V1-B 的脉冲表：m ∈ {0,1} 只占 dim2 模式通道（dims 4..11 = 0），a,b ∈ {2..7} 占 dims 4..11 的 H8 行；"
    "规格里 m 也带 Hadamard 行会让 a 的码与 m 的码叠加，破坏相等性判定。",
    "V1-B 的 S3 会话层只保留 1 颗指认波包（replace_existing=True）。若允许累积多颗「历史 a 的指认波包」，"
    "比较拍状态里只有 code(b)，任何 b 等于某个历史 a 都会被误判成匹配 —— 那算的是 b ∈ 历史 a 集合，"
    "而不是 b == a（实测 40 条只剩 18/40）。",
    "V2 的能量用平图表差 (z_{k+1} − z_k) 而非 smooth_torus_diff：|Δ| ≤ 128 时平差就是环面最短差，"
    "而 sin 型光滑差在 Δ = 128（对跖点）处梯度严格为 0，会把起点恰好卡在鞍点。",
    "V2 额外增加 `rigid_overwrite` 臂（不松弛、直接把 z2_hub 的目标改成 y_new）："
    "规格预期的「Control hub 位移 ≈ 0」与能量自身的端点约束矛盾（见 report.md §V2 讨论），"
    "该臂用来实证「遗忘」到底由什么造成。",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Penrose v2.3-alpha 原理验证探针（V1/V2/V3）")
    parser.add_argument("--device", type=str, default="cpu", help="计算设备（本地只允许 cpu）")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join("workspace", "experiment_log", "v23_alpha"),
        help="归档目录",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "v1", "v1a", "v1b", "v2", "v3"],
        help="只跑指定实验",
    )
    args = parser.parse_args()

    device = str(args.device)
    if device != "cpu":
        print("[guard] 本地无可用 A100，强制回落到 --device cpu（严禁触碰本地 GPU CUDA）。")
        device = "cpu"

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
        },
        "deviations": list(DEVIATIONS),
    }

    def _wanted(name: str) -> bool:
        return args.only == "all" or args.only == name or (
            args.only == "v1" and name.startswith("v1")
        )

    if _wanted("v1a"):
        print("[V1-A] 运行中 …")
        report["v1a"] = run_v1a(device)
        print(f"  [V1-A] pass={report['v1a']['pass']}")  # type: ignore[index]
    if _wanted("v1b"):
        print("[V1-B] 运行中 …")
        report["v1b"] = run_v1b(device)
        print(f"  [V1-B] pass={report['v1b']['pass']}")  # type: ignore[index]
    if _wanted("v2"):
        print("[V2] 运行中 …")
        report["v2"] = run_v2(device)
        print(f"  [V2] pass_core={report['v2']['pass_core']}")  # type: ignore[index]
    if _wanted("v3"):
        print("[V3] 运行中 …")
        report["v3"] = run_v3(device)
        print(f"  [V3] pass={report['v3']['pass']}")  # type: ignore[index]

    report["_meta"]["wall_seconds"] = round(time.time() - started, 3)  # type: ignore[index]
    print("[gate] audit_integrity_gate.run_all_checks() …")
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




