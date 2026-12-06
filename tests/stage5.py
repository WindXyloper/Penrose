#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Penrose v2.2 Stage 5 —— 环面相干波包 W1..W4（全光谱综合 / 波粒统一 / 数学铁律 / 闭环读写）。"""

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
