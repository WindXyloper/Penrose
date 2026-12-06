#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Penrose v2.2 Stage 6 —— 统一闭环引擎契约 + 波包合并/增量/擦除代数 + v2.1 三 Bug 回归。"""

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
from tests.common import REPORT_ROOT
from tests.stage5 import (
    V22_HELDOUT_SEQUENCES,
    _v22_machine,
    _v22_output_states,
    _v22_run_episode,
    _v22_sequence_pairs,
    _v22_task_label,
)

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

    # ---- 波包 `features` 设备 / dtype 归一：输入一律先归一到 (float64, layer.device)
    probe_h = torch.full((1, dim), 7, dtype=torch.float32, device=device)
    feat32 = layer.features(probe_h)
    feat64 = layer.features(probe_h.to(torch.float64))
    features_ok = str(feat32.device) == str(layer.device) and bool(torch.equal(feat32, feat64))
    if torch.cuda.is_available():
        # 反向对照：把查询张量放在 CPU 上喂给 CUDA 层，归一后必须逐 bit 同值（不得抛设备错配）
        features_ok = features_ok and bool(torch.equal(layer.features(probe_h.to("cpu")), feat64))

    # ---- 森林后端整机存盘：`ResidualBitPlaneForest` 挂底座后同样逐 bit 还原
    f_u, f_v = _e6_pair_groups(dim)[0]
    forest = ResidualBitPlaneForest(dim=dim, shifts=(0, 64), max_trees=4)
    forest.fit_residual(
        f_u.to(device), f_v.to(device), max_rounds=4, max_tree_depth=2
    )
    f_machine = _v22_machine(forest, dim=dim, device=device)
    f_ckpt = os.path.join(out_dir, "machine_forest.pt")
    f_machine.save_checkpoint(f_ckpt)
    f_reload = PenroseV2Machine.load_checkpoint(f_ckpt, device=str(device))
    f_probe = f_u.to(device)
    f_before = forest.forward(f_probe)[0].detach()
    f_after = f_reload.base_field.forward(f_probe)[0].detach()
    forest_delta = float((f_before - f_after).abs().max().item()) if f_before.numel() else 0.0
    forest_ok = bool(
        forest_delta == 0.0
        and forest.summary() == f_reload.base_field.summary()
        and isinstance(f_reload.base_field, ResidualBitPlaneForest)
    )

    verdict = {
        "machine_closed_loop_perfect": closed_ok == len(probes_seqs),
        "idle_drift_zero": max_idle == 0.0,
        "tx_backpressure_freezes_state": bool(backpressure_ok),
        "vacuum_self_heal": bool(vacuum_ok),
        "checkpoint_bit_exact": bool(save_emits == replay_emits and delta_field == 0.0),
        "hidden_state_int8": dtypes == {"int8"},
        "forest_checkpoint_bit_exact": forest_ok,
        "features_device_dtype_coercion": bool(features_ok),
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
        "forest_checkpoint_field_delta": forest_delta,
        "forest_summary": forest.summary(),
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
        {packet_key(layer_a, i) for i in range(len(layer_a))}
        == {packet_key(aa, i) for i in range(len(aa))}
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
