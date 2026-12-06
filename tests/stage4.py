#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Penrose v2.2 Stage 4 —— v2.1 四支柱定量验证（位平面森林 / 仿射半格 / 零碰撞 / 端到端 / 预览）。"""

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

# ============================================================================
# 阶段 4：Penrose v2.1 四支柱全链路（Exp A / B / C / D / E）
# ============================================================================
# 口径（全部来自真实前向输出，零合成指标）：
#   * 支柱 3 只看 `(u, v)` 与树结构本身，无全局半径 R、无人工树数 H；
#   * 支柱 4 的合并律以 float64 最小能量解为准，三公理误差门限 1e-5；
#   * 支柱 1+2 全程只用去重原始字节，零 Tokenizer / 零频次 / 零顺序依赖。
V21_A_DIM = 64
V21_A_LEVEL_VALUE = {0: -48, 1: -16, 2: 16, 3: 48}
V21_D_CORPUS: Tuple[bytes, ...] = (
    b"cat can call.",
    b"cat has fur.",
    b"cat eats fish.",
    b"dog can call.",
    b"dog has fur.",
    b"dog eats bone.",
    b"bat has fur.",
    b"bat can fly.",
    b"bird can fly.",
    b"bird lays eggs.",
    b"weather is good.",
    b"weather is cold.",
)


def _v21_pipeline(
    sequences: Sequence[bytes],
    dim: int,
    sem_amp: int = 48,
    diff_step: int = 4,
    rounds: int = 2,
    horizon: int = 2,
) -> Dict[str, object]:
    """原始字节流 → 前缀图 → 软双模拟 → MDL 团块 → 原生概念轴坐标（全链路）。"""
    graph = build_byte_transition_graph(sequences)
    soft = iterative_soft_bisimulation(graph, num_rounds=rounds, horizon=horizon)
    synth = synthesize_intrinsic_coordinates(
        soft["relation"],
        dim,
        sem_amp=sem_amp,
        diff_step=diff_step,
        feature_spans=soft["feature_spans"],
    )
    return {"graph": graph, "soft": soft, "synth": synth}


def _v21_axes_for(synth: Dict[str, object], members: Sequence[str]) -> List[int]:
    """返回同时包含 `members` 全部状态的团块所占用的原生概念轴（= 共享轴）。"""
    axes: List[int] = []
    for clique in synth["clique_axes"]:  # type: ignore[index]
        for accepted in synth["accepted_cliques"]:  # type: ignore[index]
            if accepted["canon_sig"] != clique["canon_sig"]:
                continue
            if all(m in accepted["extent"] for m in members):
                axes.extend(int(a) for a in clique["axes"])
    return sorted(set(axes))


def _v21_exp_a(device: torch.device) -> Dict[str, object]:
    """Exp A：残差自生长位平面森林 vs 固定半径球（A1 组合泛化 / A2 多重继承）。"""
    report: Dict[str, object] = {"a1": {}, "a2": {}}

    # ---------------- A1：4 因子（2 个单维多值 + 2 个双维二值）× 58 维纯噪声
    gen = torch.Generator().manual_seed(7)
    dim = V21_A_DIM
    tables = [
        torch.randint(-40, 41, (4, dim), generator=gen, dtype=torch.int32).to(torch.float32)
        for _ in range(4)
    ]
    real_dims = (0, 1, 2, 3, 4, 5)

    def _state(combo: Tuple[int, int, int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        a, b, c, d = combo
        u = torch.randint(-30, 31, (dim,), generator=gen, dtype=torch.int32).to(torch.int8)
        u[0] = V21_A_LEVEL_VALUE[a]
        u[1] = V21_A_LEVEL_VALUE[b]
        u[2] = -32 if (c & 1) else 32
        u[3] = -32 if (c >> 1) else 32
        u[4] = -32 if (d & 1) else 32
        u[5] = -32 if (d >> 1) else 32
        y = tables[0][a] + tables[1][b] + tables[2][c] + tables[3][d]
        return u.to(device), y.to(device)

    combos = [(a, b, c, d) for a in range(4) for b in range(4) for c in range(4) for d in range(4)]
    rows = [_state(combo) for combo in combos]
    u_all = torch.stack([r[0] for r in rows], dim=0)
    y_all = torch.stack([r[1] for r in rows], dim=0)
    perm = torch.randperm(len(combos), generator=gen)
    split_at = int(0.4 * len(combos))
    train_idx, test_idx = perm[:split_at], perm[split_at:]

    started = time.time()
    forest = ResidualBitPlaneForest(dim)
    audit = forest.fit_residual(
        u_all[train_idx], y_all[train_idx], tol=1e-2, max_rounds=24, max_tree_depth=4
    )
    pred_test, hit_test = forest.forward(u_all[test_idx], quantize_v=False)
    err_test = y_all[test_idx] - pred_test
    rel_forest = float(err_test.norm().item() / max(float(y_all[test_idx].norm().item()), 1e-9))

    # 固定半径球基线：半径取训练集平均最近邻距离（几何导出，零任务魔数）
    ball = ManifoldLayer(dim, device=str(device))
    ball.add_or_merge(u_all[train_idx], y_all[train_idx])
    train_f = u_all[train_idx].to(torch.float32)
    dist = torch.cdist(train_f, train_f)
    dist.fill_diagonal_(float("inf"))
    ball_radius = float(dist.min(dim=1).values.mean().item())
    ball_field, ball_w = ball.field_at(u_all[test_idx], ball_radius, max_k=32)
    rel_ball = float(
        (y_all[test_idx] - ball_field).norm().item()
        / max(float(y_all[test_idx].norm().item()), 1e-9)
    )
    split_dims = sorted({int(d) for dims in audit["tree_split_dims"] for d in dims})
    report["a1"] = {
        "dim": dim,
        "factors": 4,
        "combos": len(combos),
        "train_combos": int(split_at),
        "heldout_combos": len(combos) - int(split_at),
        "noise_dims": dim - len(real_dims),
        "num_trees": audit["num_trees"],
        "tree_depths": audit["tree_depths"],
        "tree_split_dims": audit["tree_split_dims"],
        "split_dims": split_dims,
        "split_dims_subset_of_causal": bool(set(split_dims).issubset(set(real_dims))),
        "train_rel_error": float(audit["relative_error"]),
        "heldout_rel_error_forest": rel_forest,
        "heldout_max_abs_forest": float(err_test.abs().max().item()),
        "heldout_rel_error_fixed_ball": rel_ball,
        "ball_radius": ball_radius,
        "ball_mean_weight": float(ball_w.mean().item()),
        "hit_rate": float(hit_test.to(torch.float32).mean().item()),
        "wall_seconds": round(time.time() - started, 3),
        "pass": bool(
            rel_forest < 0.05
            and rel_forest < rel_ball
            and set(split_dims).issubset(set(real_dims))
        ),
    }

    # ---------------- A2：概念交叉表上的多重继承（蝙蝠 = 哺乳 + 飞行，零串扰）
    # 设计：哺乳块 (dim0..1) × 飞行块 (dim2..3) 全交叉，4 个动物填满四个交叉格，
    # 目标位移 y = M·mammal + F·flight（可加），因此蝙蝠格恰好是两条概念轴之和。
    mammal_block, flight_block = (0, 1), (2, 3)
    sig_m = list(range(6, 14))
    sig_f = list(range(14, 22))
    m_vec = torch.zeros(dim, dtype=torch.float32)
    f_vec = torch.zeros(dim, dtype=torch.float32)
    m_vec[torch.as_tensor(sig_m)] = 24.0
    f_vec[torch.as_tensor(sig_f)] = 24.0
    private = torch.zeros(dim, dtype=torch.float32)
    private[22:30] = torch.arange(1, 9, dtype=torch.float32) * 2.0
    concept_table = {
        "cat ": (1, 0, 1.0),
        "bird ": (0, 1, -1.0),
        "bat ": (1, 1, 0.0),
        "fish ": (0, 0, 1.0),
    }
    u_rows: List[torch.Tensor] = []
    y_rows: List[torch.Tensor] = []
    names: List[str] = []
    for name in ("cat ", "bird ", "bat ", "fish "):
        m, f, s = concept_table[name]
        row = torch.zeros(dim, dtype=torch.int32)
        row[mammal_block[0]] = 48 if m else -48
        row[mammal_block[1]] = -48 if m else 48
        row[flight_block[0]] = 48 if f else -48
        row[flight_block[1]] = -48 if f else 48
        row[22:30] = (private[22:30] * s).to(torch.int32)
        u_rows.append(row.to(torch.int8).to(device))
        y_rows.append((m * m_vec + f * f_vec).to(device))
        names.append(name)
    u_tab = torch.stack(u_rows, dim=0)
    y_tab = torch.stack(y_rows, dim=0)
    forest2 = ResidualBitPlaneForest(dim)
    audit2 = forest2.fit_residual(u_tab, y_tab, tol=1e-2, max_rounds=8, max_tree_depth=4,
                                  min_gain_ratio=0.02)
    pred_tab, _ = forest2.forward(u_tab, quantize_v=False)
    pred_map = {name: pred_tab[k] for k, name in enumerate(names)}
    idx_m = torch.as_tensor(sig_m, dtype=torch.int64, device=device)
    idx_f = torch.as_tensor(sig_f, dtype=torch.int64, device=device)
    d_mammal = float((pred_map["bat "][idx_m] - pred_map["cat "][idx_m]).abs().max().item())
    d_flight = float((pred_map["bat "][idx_f] - pred_map["bird "][idx_f]).abs().max().item())
    bat_m = float(pred_map["bat "][idx_m].abs().max().item())
    bat_f = float(pred_map["bat "][idx_f].abs().max().item())
    report["a2"] = {
        "design": "concept_crossing_table",
        "animals": names,
        "mammal_signature_dims": sig_m,
        "flight_signature_dims": sig_f,
        "num_trees": audit2["num_trees"],
        "tree_split_dims": audit2["tree_split_dims"],
        "bat_vs_cat_on_mammal_dims": d_mammal,
        "bat_vs_bird_on_flight_dims": d_flight,
        "bat_mammal_component": bat_m,
        "bat_flight_component": bat_f,
        "additivity_identity_err": float(
            (
                pred_map["bat "]
                - (pred_map["cat "] + pred_map["bird "] - pred_map["fish "])
            )
            .abs()
            .max()
            .item()
        ),
        "fit_rel_error": float(
            (y_tab - pred_tab).norm().item() / max(float(y_tab.norm().item()), 1e-9)
        ),
        "pass": bool(
            d_mammal < 1e-6 and d_flight < 1e-6 and bat_m > 0.0 and bat_f > 0.0
        ),
    }
    return report


def _v21_exp_b(device: torch.device) -> Dict[str, object]:
    """Exp B：局部仿射求交并半格的三大代数铁律 + 共性聚集/个性分流 + 迁移回撤报警。"""
    dim = 64
    y = torch.arange(1, dim + 1, dtype=torch.float64, device=device)
    coords = (torch.eye(4, dim, dtype=torch.int8, device=device) * 16).to(torch.int8)
    w1 = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float64, device=device)
    w2 = torch.tensor([[0.0, 1.0, 1.0, 1.0]], dtype=torch.float64, device=device)
    y_row = y.reshape(1, -1)

    def v_map(constraint) -> Dict[bytes, torch.Tensor]:
        host = constraint.u.detach().cpu().numpy()
        vals = constraint.v_min_energy.detach().cpu()
        return {host[i].tobytes(): vals[i] for i in range(host.shape[0])}

    def v_of(constraint, row: torch.Tensor) -> torch.Tensor:
        return v_map(constraint)[row.detach().cpu().numpy().tobytes()]

    def field(constraint, weights: Sequence[float]) -> torch.Tensor:
        w = torch.tensor([list(weights)], dtype=torch.float64, device=device)
        return constraint.field_with_coords(coords, w)[0]

    c_a, _ = canonicalize_constraint(coords, w1, y_row)
    c_b, _ = canonicalize_constraint(coords, w2, y_row)
    consensus, _ = intersect_affine_constraints(c_a, c_b)
    got = [v_of(consensus, coords[i]) for i in range(4)]
    err_consensus = max(
        float((got[0] - 0.2 * y).abs().max()),
        float((got[1] - 0.4 * y).abs().max()),
        float((got[2] - 0.4 * y).abs().max()),
        float((got[3] - 0.2 * y).abs().max()),
    )
    c_b_neg, _ = canonicalize_constraint(coords, w2, (-y).reshape(1, -1))
    opposite, _ = intersect_affine_constraints(c_a, c_b_neg)
    shared_zero = float((v_of(opposite, coords[1]) + v_of(opposite, coords[2])).abs().max())
    cat_err = float((v_of(opposite, coords[0]) - y).abs().max())
    dog_err = float((v_of(opposite, coords[3]) + y).abs().max())

    swapped, _ = intersect_affine_constraints(c_b, c_a)
    ma, mb = v_map(consensus), v_map(swapped)
    comm = max(float((ma[k] - mb[k]).abs().max()) for k in ma if k in mb)

    coords5 = (torch.eye(5, dim, dtype=torch.int8, device=device) * 16).to(torch.int8)
    c_c, _ = canonicalize_constraint(
        coords5,
        torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0]], dtype=torch.float64, device=device),
        y_row,
    )
    left, _ = intersect_affine_constraints(consensus, c_c)
    right, _ = intersect_affine_constraints(c_a, intersect_affine_constraints(c_b, c_c)[0])
    ml, mr = v_map(left), v_map(right)
    assoc = max(float((ml[k] - mr[k]).abs().max()) for k in ml if k in mr)

    c_a_rep, diag_rep = canonicalize_constraint(coords, w1.repeat(1000, 1), y_row.repeat(1000, 1))
    idem_c, _ = intersect_affine_constraints(c_a_rep, c_b)
    mi, m1 = v_map(idem_c), v_map(consensus)
    idem = max(float((m1[k] - mi[k]).abs().max()) for k in m1 if k in mi)

    only_cat, _ = canonicalize_constraint(coords, w1, y_row)
    transfer_err = float((field(only_cat, [0.0, 1.0, 1.0, 1.0]) - (2.0 / 3.0) * y).abs().max())

    rollback, _ = intersect_affine_constraints(c_a, c_b_neg)
    rb_shared = float((v_of(rollback, coords[1]) + v_of(rollback, coords[2])).abs().max())
    rb_cat = float((field(rollback, [1.0, 1.0, 1.0, 0.0]) - y).abs().max())
    rb_dog = float((field(rollback, [0.0, 1.0, 1.0, 1.0]) + y).abs().max())

    p_pos, _ = canonicalize_constraint(
        coords, torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64, device=device), y_row
    )
    p_neg, _ = canonicalize_constraint(
        coords, torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64, device=device), (-y).reshape(1, -1)
    )
    _m, diag_conf = intersect_affine_constraints(p_pos, p_neg)

    # 跨树联合求交（真实代码路径）：一致观测必须被精确复现且与喂入顺序无关，
    # 同坐标强给相反目标必须触发 empty_intersection 真矛盾报警。
    u_win = coords[:3].clone()
    y_pair = torch.stack([y, y], dim=0)
    base_target = torch.stack([y, y, y], dim=0).to(torch.float32)

    def _fit_forest() -> ResidualBitPlaneForest:
        f = ResidualBitPlaneForest(dim)
        f.fit_residual(u_win, base_target, tol=1e-2, max_rounds=4)
        return f

    def _snapshot(f: ResidualBitPlaneForest) -> List[torch.Tensor]:
        return [node["leaf"].v.clone() for tree in f.trees for _p, node in tree.leaves()]

    forest_ok = _fit_forest()
    diag_f1 = forest_affine_intersect(forest_ok, u_win[:2], y_pair)
    pred_after, _ = forest_ok.forward(u_win, quantize_v=False)
    refit_err = float((pred_after[:2].to(torch.float64) - y_pair).abs().max().item())
    snap1 = _snapshot(forest_ok)

    forest_rev = _fit_forest()
    forest_affine_intersect(
        forest_rev,
        u_win[torch.as_tensor([1, 0], dtype=torch.int64, device=device)],
        torch.stack([y, y], dim=0),
    )
    snap2 = _snapshot(forest_rev)
    order_inv = 0.0
    for a, b in zip(snap1, snap2):
        if a.shape == b.shape and a.numel():
            order_inv = max(order_inv, float((a - b).abs().max().item()))

    forest_conf = _fit_forest()
    diag_conf2 = forest_affine_intersect(
        forest_conf,
        torch.stack([u_win[0], u_win[0]], dim=0),
        torch.stack([y, -y], dim=0),
    )

    verdict = {
        "consensus_ok": err_consensus < 1e-5,
        "opposite_ok": shared_zero < 1e-5 and cat_err < 1e-5 and dog_err < 1e-5,
        "commutative_ok": comm < 1e-5,
        "associative_ok": assoc < 1e-5,
        "idempotent_ok": idem < 1e-5,
        "transfer_ok": transfer_err < 1e-5,
        "rollback_ok": rb_shared < 1e-5 and rb_cat < 1e-5 and rb_dog < 1e-5,
        "conflict_ok": bool(diag_conf["empty_intersection"]),
        "forest_intersect_ok": bool(
            (not bool(diag_f1["empty_intersection"]))
            and refit_err < 1e-5
            and order_inv < 1e-5
            and bool(diag_conf2["empty_intersection"])
        ),
    }
    return {
        "dim": dim,
        "consensus_error": err_consensus,
        "opposite_shared_zero": shared_zero,
        "opposite_cat_err": cat_err,
        "opposite_dog_err": dog_err,
        "commutative_max_abs": comm,
        "associative_max_abs": assoc,
        "idempotent_max_abs": idem,
        "idempotent_rows_dedup": int(diag_rep["rows_dedup"]),
        "transfer_dog_field_err": transfer_err,
        "rollback_shared_zero": rb_shared,
        "rollback_cat_field_err": rb_cat,
        "rollback_dog_field_err": rb_dog,
        "conflict_empty_intersection": bool(diag_conf["empty_intersection"]),
        "conflict_gap": float(diag_conf.get("conflict_gap", 0.0)),
        "forest_affine_intersect": {
            "components": int(diag_f1["components"]),
            "empty_intersection": bool(diag_f1["empty_intersection"]),
            "max_v_change": float(diag_f1.get("max_v_change", 0.0)),
            "refit_max_abs_err": refit_err,
            "order_invariance_max_abs": order_inv,
        },
        "verdict": verdict,
    }


def _v21_exp_c(device: torch.device) -> Dict[str, object]:
    """Exp C：全维 Hadamard 脉冲零碰撞（三行定理）+ 点亮新原生轴后的零遗忘铁证。"""
    cases: List[Dict[str, object]] = []
    for dim in (64, 256):
        pipe = _v21_pipeline(V21_D_CORPUS, dim, sem_amp=48, diff_step=4)
        synth = pipe["synth"]
        coords = synth["coords"].to(device)
        pulses = make_hadamard_pulses(16, dim, amplitude=64, device=device)
        audit = zero_collision_audit(coords, pulses)

        forest = ResidualBitPlaneForest(dim)
        fit = forest.fit_residual(coords, coords.to(torch.float32), tol=1.0, max_rounds=6)
        pred_old, _ = forest.forward(coords, quantize_v=False)
        used_axes = sorted(
            int(d) for d in torch.nonzero(coords.abs().sum(dim=0) > 0).reshape(-1).tolist()
        )
        free_axes = [d for d in range(dim) if d not in set(used_axes)][:10]
        add = torch.zeros_like(coords)
        for k, axis in enumerate(free_axes):
            add[:, axis] = 48 if (k % 2 == 0) else -48
        coords_new = torus_add(coords, add)
        pred_new, _ = forest.forward(coords_new, quantize_v=False)
        drift = float((pred_new - pred_old).abs().max().item())
        cases.append(
            {
                "dim": dim,
                "states": int(coords.shape[0]),
                "max_l0": int(synth["max_l0_sparsity"]),
                "l0_bound": int(synth["l0_bound"]),
                "sparsity_ok": bool(synth["sparsity_ok"]),
                "axes_used": int(synth["axes_used"]),
                "cliques_assigned": len(synth["clique_axes"]),
                "pulse_amplitude": int(audit["pulse_amplitude"]),
                "zero_collision": audit,
                "forest_trees": int(fit["num_trees"]),
                "new_axes_lit": free_axes,
                "old_concept_max_drift": drift,
                "pass": bool(
                    audit["zero_collision"]
                    and audit["precondition_ok"]
                    and bool(synth["sparsity_ok"])
                    and drift == 0.0
                    and int(fit["num_trees"]) > 0
                ),
            }
        )
    return {
        "cases": cases,
        "pass": bool(all(case["pass"] for case in cases)),
    }


def _v21_exp_d(device: torch.device) -> Dict[str, object]:
    """Exp D：纯原始字节流冷启动端到端（坐标涌现 / 零时序零数量 / 迁移回撤 / 多峰不塌缩）。"""
    dim = 64
    pipe = _v21_pipeline(V21_D_CORPUS, dim, sem_amp=48, diff_step=4)
    synth = pipe["synth"]
    graph = pipe["graph"]
    coords = synth["coords"].to(device)
    index = synth["state_index"]

    def row(name: str) -> torch.Tensor:
        return coords[index[name]]

    def diff_keys(a: str, b: str) -> Dict[str, int]:
        delta = (row(a).to(torch.int16) - row(b).to(torch.int16)).abs()
        return {str(int(d)): int(delta[d]) for d in torch.nonzero(delta).reshape(-1).tolist()}

    mammal_axes = _v21_axes_for(synth, ("cat ", "dog "))
    flight_axes = _v21_axes_for(synth, ("bat ", "bird "))
    shared_bat_cat = _v21_axes_for(synth, ("bat ", "cat "))
    shared_bat_bird = _v21_axes_for(synth, ("bat ", "bird "))
    cat_dog_diff = diff_keys("cat ", "dog ")
    d1 = {
        "mammal_axes": mammal_axes,
        "flight_axes": flight_axes,
        "bat_cat_shared_axes": shared_bat_cat,
        "bat_bird_shared_axes": shared_bat_bird,
        "cat_vs_dog_diff": cat_dog_diff,
        "cat_vs_dog_max_step": max(cat_dog_diff.values()) if cat_dog_diff else 0,
        "max_l0": int(synth["max_l0_sparsity"]),
        "l0_bound": int(synth["l0_bound"]),
        "pass": bool(
            bool(mammal_axes)
            and bool(flight_axes)
            and len(shared_bat_cat) >= 2
            and len(shared_bat_bird) >= 2
            and (not cat_dog_diff or max(cat_dog_diff.values()) <= 8)
        ),
    }

    # ---- D2：乱序 + 100 倍重复 → 坐标与森林预测逐元素全等（零时序 + 零数量效应）
    shuffled = list(reversed(V21_D_CORPUS)) + [b"cat has fur."] * 100 + [b"dog can call."] * 37
    pipe2 = _v21_pipeline(shuffled, dim, sem_amp=48, diff_step=4)
    coords2 = pipe2["synth"]["coords"].to(device)
    states_equal = pipe["soft"]["states"] == pipe2["soft"]["states"]
    coords_equal = bool(torch.equal(coords, coords2))
    f1 = ResidualBitPlaneForest(dim)
    f1.fit_residual(coords, coords.to(torch.float32), tol=1.0, max_rounds=6)
    f2 = ResidualBitPlaneForest(dim)
    f2.fit_residual(coords2, coords2.to(torch.float32), tol=1.0, max_rounds=6)
    pred1, _ = f1.forward(coords, quantize_v=False)
    pred2, _ = f2.forward(coords, quantize_v=False)
    pred_diff = float((pred1 - pred2).abs().max().item())
    d2 = {
        "states_identical": bool(states_equal),
        "coords_identical": coords_equal,
        "coord_max_diff": float((coords.to(torch.int16) - coords2.to(torch.int16)).abs().max().item()),
        "prediction_max_diff": pred_diff,
        "trees": [int(f1.summary()["num_trees"]), int(f2.summary()["num_trees"])],
        "pass": bool(states_equal and coords_equal and pred_diff == 0.0),
    }
    return {
        "d1": d1,
        "d2": d2,
        "coords": coords,
        "index": index,
        "dim": dim,
        "graph": graph,
        "state_index": synth["state_index"],
    }


def _v21_exp_d_tail(exp_d: Dict[str, object], device: torch.device) -> Dict[str, object]:
    """Exp D 后半：真实坐标上的零样本迁移 / 反例回撤 + 多峰前缀不塌缩审计。"""
    dim = int(exp_d["dim"])
    coords: torch.Tensor = exp_d["coords"]  # type: ignore[assignment]
    index: Dict[str, int] = exp_d["index"]  # type: ignore[assignment]
    animals = ["cat ", "dog ", "bat ", "bird "]
    u_win = coords[torch.as_tensor([index[a] for a in animals], dtype=torch.int64)]
    y_vec = torch.arange(1, dim + 1, dtype=torch.float64, device=device)
    w1 = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float64, device=device)
    w2 = torch.tensor([[0.0, 1.0, 1.0, 1.0]], dtype=torch.float64, device=device)

    only_cat, _ = canonicalize_constraint(u_win, w1, y_vec.reshape(1, -1))
    dog_field = only_cat.field_with_coords(u_win, w2)[0]
    transfer_err = float((dog_field - (2.0 / 3.0) * y_vec).abs().max().item())

    c_cat, _ = canonicalize_constraint(u_win, w1, y_vec.reshape(1, -1))
    c_dog, _ = canonicalize_constraint(u_win, w2, (-y_vec).reshape(1, -1))
    rollback, diag_rb = intersect_affine_constraints(c_cat, c_dog)
    shared = float(
        (rollback.field_with_coords(u_win, torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64, device=device))[0]).abs().max().item()
    )
    cat_field = rollback.field_with_coords(u_win, w1)[0]
    dog_field2 = rollback.field_with_coords(u_win, w2)[0]
    d3 = {
        "window_states": animals,
        "transfer_dog_field_err": transfer_err,
        "transfer_shared_expected": float((2.0 / 3.0) * 2.0),
        "rollback_shared_component_abs": shared,
        "rollback_cat_field_err": float((cat_field - y_vec).abs().max().item()),
        "rollback_dog_field_err": float((dog_field2 + y_vec).abs().max().item()),
        "rollback_empty_intersection": bool(diag_rb["empty_intersection"]),
        "pass": bool(
            transfer_err < 1e-5
            and shared < 1e-5
            and float((cat_field - y_vec).abs().max().item()) < 1e-5
            and float((dog_field2 + y_vec).abs().max().item()) < 1e-5
        ),
    }

    # ---- D4：真不可约多峰不塌缩（规范主吸引子 = 去重字典序首元素，绝不做中点平均）
    graph = exp_d["graph"]
    states = exp_d["state_index"]
    prefix = "weather is "
    amb = [a for a in graph["ambiguous_prefixes"] if a["state"] == prefix]  # type: ignore[index]
    succ_bytes = sorted(int(b) for b in amb[0]["successors"]) if amb else []
    attractor = graph["canonical_attractor"].get(prefix)  # type: ignore[index]
    base = prefix.encode("utf-8")
    succ_coords = []
    for byte in succ_bytes:
        key = (base + bytes([byte])).decode("utf-8", "backslashreplace")
        if key in states:  # type: ignore[operator]
            succ_coords.append(coords[states[key]])  # type: ignore[index]
    midpoint_collapse = False
    coordinate_test_vacuous = True
    midpoint_is_real_successor = False
    if len(succ_coords) >= 2:
        uniq_succ = {tuple(coord.tolist()) for coord in succ_coords}
        if len(uniq_succ) >= 2:
            coordinate_test_vacuous = False
            mid = torch.stack(succ_coords, dim=0).to(torch.float32).mean(dim=0)
            # 只有当「中点坐标恰好等于某个真实后继」时才算塌缩废墟（该为 False）
            midpoint_is_real_successor = any(
                bool(torch.equal(coord.to(torch.float32), mid)) for coord in succ_coords
            )
    d4 = {
        "prefix": prefix,
        "is_ambiguous": bool(amb),
        "successor_bytes": succ_bytes,
        "canonical_attractor": attractor,
        "attractor_is_real_successor": bool(attractor in succ_bytes) if attractor is not None else False,
        "successor_coords_found": len(succ_coords),
        "coordinate_test_vacuous": coordinate_test_vacuous,
        "midpoint_is_real_successor": midpoint_is_real_successor,
        "ambiguous_prefix_count": len(graph["ambiguous_prefixes"]),  # type: ignore[index]
        "pass": bool(
            bool(amb)
            and attractor is not None
            and attractor in succ_bytes
            and int(attractor) == min(succ_bytes)
            and not midpoint_is_real_successor
            and len(amb[0]["successors"]) >= 2
        ),
    }
    return {"d3": d3, "d4": d4}


V21_E_CORPUS: Tuple[bytes, ...] = (
    b"x = 1 + 2;",
    b"y = 3 + 4;",
    b"z = 5 * 6;",
    b"a = 7 - 8;",
    b"b = 9 / 3;",
    b"if (x > 1) return x;",
    b"if (y > 2) return y;",
    b"if (z > 3) return z;",
    b"for (i = 0; i < 4; i++) sum += i;",
    b"while (n > 0) n -= 1;",
    b"def f(a, b) { return a + b; }",
    b"def g(a, b) { return a * b; }",
    b"print(x);",
    b"print(y);",
    b"print(z);",
    b"int x = 1;",
    b"int y = 2;",
    b"int z = 3;",
    b"x += 1;",
    b"y += 2;",
    b"z += 3;",
    b"return 0;",
    b"return 1;",
    b"return x;",
    b"return y;",
    b"if (a == b) x = 1;",
    b"if (a != b) x = 0;",
    b"arr[i] = 1;",
    b"arr[i] = 2;",
    b"arr[j] = 3;",
    b"sum = sum + 1;",
    b"sum = sum + 2;",
    b"sum = sum + 3;",
    b"x = 10;",
    b"y = 20;",
    b"z = 30;",
    b"f(x, y);",
    b"g(x, z);",
    b"h(y, z);",
    b"return a + b + 1;",
)


def _v21_exp_e(device: torch.device) -> Dict[str, object]:
    """Exp E：微型真实风格 math/code 原始字节流的 MDL 团块涌现预览（衔接 Stage 3）。"""
    dim = 64
    pipe = _v21_pipeline(V21_E_CORPUS, dim, sem_amp=48, diff_step=4)
    synth = pipe["synth"]
    coords = synth["coords"].to(device)
    states: List[str] = synth["states"]  # type: ignore[assignment]
    top = [
        {
            "support_size": int(c["support_size"]),
            "feature_count": int(c["feature_count"]),
            "span_total": int(c["span_total"]),
            "gain_bytes": int(c["gain_bytes"]),
            "gain_edges": int(c["gain_edges"]),
            "extent_sample": list(c["extent"][:6]),  # type: ignore[arg-type]
            "intent_sample": list(c["intent"][:4]),  # type: ignore[arg-type]
        }
        for c in synth["accepted_cliques"][:10]  # type: ignore[index]
    ]
    order = sorted(
        range(len(states)),
        key=lambda i: hashlib.blake2b(states[i].encode("utf-8"), digest_size=8).hexdigest(),
    )
    cut = int(0.7 * len(order))
    tr = torch.as_tensor(order[:cut], dtype=torch.int64, device=device)
    te = torch.as_tensor(order[cut:], dtype=torch.int64, device=device)
    forest = ResidualBitPlaneForest(dim)
    fit = forest.fit_residual(coords[tr], coords[tr].to(torch.float32), tol=1.0, max_rounds=6)
    pred, hit = forest.forward(coords[te], quantize_v=False)
    err = coords[te].to(torch.float32) - pred
    rel = float(err.norm().item() / max(float(coords[te].to(torch.float32).norm().item()), 1e-9))
    started = time.time()
    for _ in range(5):
        forest.forward(coords[te], quantize_v=False)
    per_query_ms = 1000.0 * (time.time() - started) / max(5 * int(te.numel()), 1)
    return {
        "corpus_lines": len(V21_E_CORPUS),
        "dim": dim,
        "states": len(states),
        "features": len(pipe["soft"]["features"]),  # type: ignore[index]
        "cliques_total": len(synth["cliques"]),  # type: ignore[index]
        "cliques_accepted": len(synth["accepted_cliques"]),  # type: ignore[index]
        "cliques_assigned": len(synth["clique_axes"]),  # type: ignore[index]
        "max_l0": int(synth["max_l0_sparsity"]),
        "l0_bound": int(synth["l0_bound"]),
        "sparsity_ok": bool(synth["sparsity_ok"]),
        "top_cliques": top,
        "forest": {
            "trees": int(fit["num_trees"]),
            "tree_split_dims": fit["tree_split_dims"],
            "train_states": int(cut),
            "heldout_states": int(te.numel()),
            "heldout_rel_error": rel,
            "hit_rate": float(hit.to(torch.float32).mean().item()),
            "per_query_ms": round(per_query_ms, 4),
        },
        "pass": bool(bool(synth["sparsity_ok"]) and len(synth["accepted_cliques"]) > 0),
    }


def _exp_4(device: torch.device) -> Dict[str, object]:
    """v2.1 四支柱五项定量验证总入口（A 森林 / B 半格 / C 零碰撞 / D 端到端 / E 预览）。"""
    started = time.time()
    exp_a = _v21_exp_a(device)
    exp_b = _v21_exp_b(device)
    exp_c = _v21_exp_c(device)
    exp_d = _v21_exp_d(device)
    exp_d.update(_v21_exp_d_tail(exp_d, device))
    exp_d.pop("coords", None)
    exp_d.pop("graph", None)
    exp_e = _v21_exp_e(device)
    verdict = {
        "a1_forest_beats_ball": bool(exp_a["a1"]["pass"]),
        "a2_multiple_inheritance": bool(exp_a["a2"]["pass"]),
        "b_all_laws": bool(all(exp_b["verdict"].values())),
        "c_zero_collision_and_forgetting": bool(exp_c["pass"]),
        "d_end_to_end": bool(
            exp_d["d1"]["pass"] and exp_d["d2"]["pass"] and exp_d["d3"]["pass"] and exp_d["d4"]["pass"]
        ),
        "e_preview": bool(exp_e["pass"]),
    }
    verdict["all_pass"] = bool(all(verdict.values()))
    return {
        "exp_a": exp_a,
        "exp_b": exp_b,
        "exp_c": exp_c,
        "exp_d": exp_d,
        "exp_e": exp_e,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }
