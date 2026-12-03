#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 — 多端流形合并与可逆抹除
=====================================
四个闭式算子（全部纯张量运算，无梯度、无激活函数）：

* `merge_direct_sum`：坐标并集，公共坐标位移相加（易冲突）；
* `merge_average`：公共坐标取平均（互相稀释）；
* `merge_schur_modulated`：把公共坐标块当作舒尔补消元后的唯一未知量，用两端在
  各自探针状态上的场残差做岭回归闭式求解（仅解 |C|×|C| 的 SPD 方程）；
* `unlearn_by_inverse`：在目标坐标施加精确逆元，实现零连带损伤抹除。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .manifold_store import ManifoldLayer, PinSpec
from .torus_math import clamp_v_int8, isotropic_kernel_weights, torus_diff


def _split_indices(m_a: ManifoldLayer, m_b: ManifoldLayer) -> Tuple[List[int], List[int], List[int], List[int]]:
    """按坐标把两端拆成 A 独有 / B 独有 / 公共（返回索引列表）。"""
    keys_a = m_a._keys()
    keys_b = m_b._keys()
    a_only = [idx for key, idx in keys_a.items() if key not in keys_b]
    b_only = [idx for key, idx in keys_b.items() if key not in keys_a]
    a_common = [keys_a[key] for key in keys_a if key in keys_b]
    b_common = [keys_b[key] for key in keys_a if key in keys_b]
    return a_only, b_only, a_common, b_common


def _gather(layer: ManifoldLayer, indices: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    if not indices:
        empty_u = torch.zeros((0, layer.dim), dtype=torch.int8, device=layer.device)
        empty_v = torch.zeros((0, layer.dim), dtype=torch.float32, device=layer.device)
        return empty_u, empty_v
    sel = torch.as_tensor(list(indices), dtype=torch.int64, device=layer.device)
    return layer.u[sel], layer.v[sel]


def _weights_at(
    u_subset: torch.Tensor, probes: torch.Tensor, radius: float
) -> torch.Tensor:
    """探针状态对给定坐标子集的核权重矩阵 float32 [P, |subset|]（半径外严格为 0）。"""
    if u_subset.shape[0] == 0 or probes.shape[0] == 0:
        return torch.zeros(
            (probes.shape[0], u_subset.shape[0]),
            dtype=torch.float32,
            device=probes.device,
        )
    delta = torus_diff(probes[:, None, :], u_subset[None, :, :])
    return isotropic_kernel_weights(delta, radius)


def merge_direct_sum(m_a: ManifoldLayer, m_b: ManifoldLayer) -> ManifoldLayer:
    """直接相加：坐标并集，公共坐标位移相加并限幅到 int8 唯一硬界。"""
    out = ManifoldLayer(m_a.dim, device=str(m_a.device))
    if len(m_a):
        out.add_or_merge(m_a.u, m_a.v, m_a.pin_type, m_a.pin_symbol)
    if len(m_b):
        out.add_or_merge(m_b.u, m_b.v, m_b.pin_type, m_b.pin_symbol)
    out.v = clamp_v_int8(out.v).to(torch.float32)
    return out


def merge_average(m_a: ManifoldLayer, m_b: ManifoldLayer) -> ManifoldLayer:
    """取平均：独有坐标保留原位移，公共坐标取两端算术平均。"""
    out = ManifoldLayer(m_a.dim, device=str(m_a.device))
    a_only, b_only, a_common, b_common = _split_indices(m_a, m_b)
    for layer, indices in ((m_a, a_only), (m_b, b_only)):
        u_sel, v_sel = _gather(layer, indices)
        if u_sel.shape[0]:
            out.add_or_merge(u_sel, v_sel, layer.pin_type[list(indices)], layer.pin_symbol[list(indices)])
    if a_common:
        u_c, v_a = _gather(m_a, a_common)
        _, v_b = _gather(m_b, b_common)
        out.add_or_merge(u_c, 0.5 * (v_a + v_b), m_a.pin_type[list(a_common)], m_a.pin_symbol[list(a_common)])
    out.v = clamp_v_int8(out.v).to(torch.float32)
    return out



def merge_schur_modulated(
    m_a: ManifoldLayer,
    m_b: ManifoldLayer,
    probe_h_a: torch.Tensor,
    probe_h_b: torch.Tensor,
    radius: float,
    ridge_lambda: float = 1e-2,
    p_reg: float = 1e-2,
    max_k: int = 32,
) -> Dict[str, object]:
    """
    分块舒尔补闭式调制合并（Penrose v2.0 §3.3 定律，免原始标签、免梯度）。

    设 $P$ 为 A 独有坐标块、$Q$ 为 B 独有坐标块、$C$ 为公共坐标块。把 $P/Q$ 视作可由
    各自探针场最小二乘复原的从属变量消元后，$C$ 块必须独自承担两端的场残差：

        (λI + W_ACᵀ M_A W_AC + W_BCᵀ M_B W_BC) V_C* = W_ACᵀ M_A Y_A + W_BCᵀ M_B Y_B
        M_A = (W_AP W_APᵀ + μI)⁻¹ ,  M_B = (W_BQ W_BQᵀ + μI)⁻¹

    再由消元关系把公共区的差额闭式补偿回 $P/Q$，令两端场同时保真（绝不止于「平均」）：

        V_P^{merged} = V_P^{solo} + W_APᵀ M_A W_AC (V_C^{(A)} − V_C*)
        V_Q^{merged} = V_Q^{solo} + W_BQᵀ M_B W_BC (V_C^{(B)} − V_C*)

    性质：A、B 冲突时公共区自动趋零、差异由 P/Q 承接；A、B 一致时公共区自动分担主干、
    绝不双倍过冲；正则项 λI / μI 防止近距冲突病态放大。全程只需解 |C|×|C| 的 SPD 方程。
    """
    out = ManifoldLayer(m_a.dim, device=str(m_a.device))
    a_only, b_only, a_common, b_common = _split_indices(m_a, m_b)
    u_p, v_p = _gather(m_a, a_only)
    u_q, v_q = _gather(m_b, b_only)
    u_c, v_c_a = _gather(m_a, a_common)
    _, v_c_b = _gather(m_b, b_common)

    p_rows: List[int] = []
    q_rows: List[int] = []
    if u_p.shape[0]:
        p_rows = out.add_or_merge(
            u_p, v_p, m_a.pin_type[a_only], m_a.pin_symbol[a_only]
        ).tolist()
    if u_q.shape[0]:
        q_rows = out.add_or_merge(
            u_q, v_q, m_b.pin_type[b_only], m_b.pin_symbol[b_only]
        ).tolist()

    common_count = int(u_c.shape[0])
    report: Dict[str, object] = {
        "layer": out,
        "common_count": common_count,
        "a_only": int(u_p.shape[0]),
        "b_only": int(u_q.shape[0]),
        "residual_a": 0.0,
        "residual_b": 0.0,
        "saturation_rate": 0.0,
        "cond_number": 0.0,
        "p_shift_norm": 0.0,
        "q_shift_norm": 0.0,
    }
    if common_count == 0:
        out.v = clamp_v_int8(out.v).to(torch.float32)
        return report

    v0 = 0.5 * (v_c_a + v_c_b)
    pin_type_c = m_a.pin_type[a_common].clone()
    pin_symbol_c = m_a.pin_symbol[a_common].clone()
    take_b = pin_type_c == PinSpec.PIN_NONE
    pin_type_c = torch.where(take_b, m_b.pin_type[b_common], pin_type_c)
    pin_symbol_c = torch.where(take_b, m_b.pin_symbol[b_common], pin_symbol_c)
    common_rows = out.add_or_merge(u_c, v0, pin_type_c, pin_symbol_c).tolist()

    probes_a = torch.unique(
        torch.cat([probe_h_a.to(torch.int8).reshape(-1, out.dim), m_a.u]), dim=0
    ).to(out.device)
    probes_b = torch.unique(
        torch.cat([probe_h_b.to(torch.int8).reshape(-1, out.dim), m_b.u]), dim=0
    ).to(out.device)
    field_a, _ = m_a.field_at(probes_a, radius, max_k=max_k)
    field_b, _ = m_b.field_at(probes_b, radius, max_k=max_k)

    w_ap = _weights_at(u_p, probes_a, radius)
    w_ac_a = _weights_at(u_c, probes_a, radius)
    w_bq = _weights_at(u_q, probes_b, radius)
    w_bc = _weights_at(u_c, probes_b, radius)

    def _whitened(w_priv: torch.Tensor, w_comm: torch.Tensor, field: torch.Tensor):
        """解 (W_priv W_privᵀ + μI) X = [W_comm | Y]，同时得到 M·W_comm 与 M·Y。"""
        n_probe = int(w_priv.shape[0])
        lhs = w_priv @ w_priv.transpose(0, 1) + float(p_reg) * torch.eye(
            n_probe, device=out.device
        )
        rhs = torch.cat([w_comm, field], dim=1)
        solved = torch.linalg.solve(lhs, rhs)
        return solved[:, :common_count], solved[:, common_count:]

    m_ac_a, m_y_a = _whitened(w_ap, w_ac_a, field_a)
    m_ac_b, m_y_b = _whitened(w_bq, w_bc, field_b)

    gram = (
        w_ac_a.transpose(0, 1) @ m_ac_a
        + w_bc.transpose(0, 1) @ m_ac_b
        + float(ridge_lambda) * torch.eye(common_count, device=out.device)
    )
    rhs = w_ac_a.transpose(0, 1) @ m_y_a + w_bc.transpose(0, 1) @ m_y_b
    v_c_star = torch.linalg.solve(gram, rhs)

    shift_p = w_ap.transpose(0, 1) @ (m_ac_a @ (v_c_a - v_c_star))
    shift_q = w_bq.transpose(0, 1) @ (m_ac_b @ (v_c_b - v_c_star))
    v_p_new = v_p + shift_p
    v_q_new = v_q + shift_q
    v_c_new = v_c_star

    all_new = torch.cat([v_p_new, v_q_new, v_c_new], dim=0)
    report["saturation_rate"] = float(
        (all_new.abs() > float(torch.iinfo(torch.int8).max)).to(torch.float32).mean().item()
    )
    v_p_q = clamp_v_int8(v_p_new).to(torch.float32)
    v_q_q = clamp_v_int8(v_q_new).to(torch.float32)
    v_c_q = clamp_v_int8(v_c_new).to(torch.float32)
    if p_rows:
        out.v[torch.tensor(p_rows, dtype=torch.int64, device=out.device)] = v_p_q
    if q_rows:
        out.v[torch.tensor(q_rows, dtype=torch.int64, device=out.device)] = v_q_q
    out.v[torch.tensor(common_rows, dtype=torch.int64, device=out.device)] = v_c_q

    def _rel(res: torch.Tensor, tgt: torch.Tensor) -> float:
        denom = float(tgt.norm().item())
        return float(res.norm().item() / max(denom, 1e-6))

    pred_a = w_ap @ v_p_q + w_ac_a @ v_c_q
    pred_b = w_bq @ v_q_q + w_bc @ v_c_q
    report["residual_a"] = _rel(pred_a - field_a, field_a)
    report["residual_b"] = _rel(pred_b - field_b, field_b)
    report["cond_number"] = float(torch.linalg.cond(gram).item())
    report["p_shift_norm"] = float(shift_p.norm().item())
    report["q_shift_norm"] = float(shift_q.norm().item())
    return report



def unlearn_by_inverse(
    layer: ManifoldLayer,
    target_u: torch.Tensor,
    target_delta_v: torch.Tensor,
) -> Dict[str, object]:
    """在目标坐标施加精确逆元 −Δv，返回抹除前后位移（供零连带损伤检验）。"""
    idx = layer.expert_at(target_u)
    if idx < 0:
        return {"found": False, "index": -1, "before": None, "after": None}
    before = layer.v[idx].clone()
    layer.v[idx] = clamp_v_int8(layer.v[idx] - target_delta_v.to(torch.float32))
    return {
        "found": True,
        "index": int(idx),
        "before": before.tolist(),
        "after": layer.v[idx].tolist(),
        "delta": layer.v[idx].sub(before).tolist(),
    }


def field_relative_error(merged_field: torch.Tensor, target_field: torch.Tensor) -> float:
    """合并后场与目标场的相对误差（0 表示完全保真）。"""
    denom = float(target_field.norm().item())
    return float((merged_field - target_field).norm().item() / max(denom, 1e-6))
