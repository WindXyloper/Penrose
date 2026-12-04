#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 — 多端流形合并与可逆抹除
=====================================
四个闭式算子（全部纯张量运算，无梯度、无激活函数）：

* `merge_direct_sum`：坐标并集，公共坐标位移相加（易冲突）；
* `merge_average`：公共坐标取平均（互相稀释）；
* `merge_schur_modulated`：把公共坐标块当作舒尔补消元后的唯一未知量，以「最小化相对各自
  独训态的扰动能量 + 场保真残差」为唯一目标闭式求解（右端为刚度加权平均 `G_A V_C^(A)+G_B V_C^(B)`，
  仅解 |C|×|C| 的 SPD 方程）；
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


def _as_probes(probes: Optional[torch.Tensor], layer: ManifoldLayer) -> torch.Tensor:
    """
    规整探针集：**严格尊重调用方给出的域内探针**，仅当为空时才回退到该流形自身坐标。

    旧实现无条件把 `layer.u` 拼进探针集，等于把对方独有坐标也强行当成探针，会在公共坐标上
    制造「同一坐标同时被要求 +d 与 −d」的单值场矛盾，凭空放大合并误差（假阴性来源之一）。
    """
    if probes is None:
        return layer.u
    p = probes.to(torch.int8).reshape(-1, layer.dim).to(layer.device)
    if p.shape[0] == 0:
        return layer.u
    return torch.unique(p, dim=0)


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
    ridge_lambda: float = 1e-4,
    p_reg: float = 1e-2,
    max_k: int = 32,
) -> Dict[str, object]:
    """
    分块舒尔补闭式调制合并（Penrose v2.0 §3.3 定律，免原始标签、免梯度）。

    设 $P$ 为 A 独有坐标块、$Q$ 为 B 独有坐标块、$C$ 为公共坐标块。唯一自洽的优化目标是
    **最小化相对各自独训态的扰动能量 + 场保真残差**：

        min ‖W_AP ΔV_P + W_AC (V_C − V_C^{(A)})‖_F² + μ‖ΔV_P‖_F²
          + ‖W_BQ ΔV_Q + W_BC (V_C − V_C^{(B)})‖_F² + μ‖ΔV_Q‖_F² + λ_eff‖V_C‖_F²

    对 ΔV_P、ΔV_Q 做舒尔消元后，$V_P^{solo}$、$V_Q^{solo}$ 在约束两端精确抵消，公共块满足
    刚度加权闭式方程（记 G_A = W_ACᵀ M_A W_AC，G_B = W_BCᵀ M_B W_BC）：

        (λ_eff I + G_A + G_B) V_C* = G_A V_C^{(A)} + G_B V_C^{(B)}
        M_A = (W_AP W_APᵀ + μI)⁻¹ ,  M_B = (W_BQ W_BQᵀ + μI)⁻¹
        λ_eff = max(ridge_lambda · tr(G_A + G_B) / |C|, 1e-12)

    再由消元关系把公共区的差额闭式补偿回 $P/Q$，令两端场同时保真（绝不止于「平均」）：

        V_P^{merged} = V_P^{solo} + W_APᵀ M_A W_AC (V_C^{(A)} − V_C*)
        V_Q^{merged} = V_Q^{solo} + W_BQᵀ M_B W_BC (V_C^{(B)} − V_C*)

    性质：左右同阶约去耦合权重 $w$（彻底消除 1/w 放大与 int8 饱和）；A、B 冲突时右端严格抵消、
    公共区自动趋零且差异由 P/Q 承接；A、B 一致时 V_C* ≈ V_C^{(A)}、ΔV_{P,Q} ≈ 0、绝不过冲。
    左端 G_A 在 $W_{AP}$ 列空间上特征值约为 1、正交补上约为 1/μ，故「P 无法弥补的方向」被自动
    高权重保真。λ_eff 采用**相对**迹归一正则，使得求解矩阵条件数与 w 的绝对量级解耦。
    全程只需解 |C|×|C| 的 SPD 方程。

    **适用前提（必须由调用方几何保证）**：W_AQ = W_BP = 0，即 A 的探针看不见 B 独有坐标、
    B 的探针看不见 A 独有坐标；同时公共坐标 C 必须落在两端探针半径内且有非零耦合。
    若同一坐标被两端要求互相矛盾的位移（同一 u_c 同时要 +d 与 −d），单值静态向量场在数学上
    无解，必须改由弹性插拍沿正交上下文维把它裂成两条轨迹。诊断字段 `support_independent` /
    `cross_leak_a` / `cross_leak_b` / `residual_a_full` / `residual_b_full` 用于如实标注前提是否成立。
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
        "cross_leak_a": 0.0,
        "cross_leak_b": 0.0,
        "support_independent": False,
        "residual_a_full": 0.0,
        "residual_b_full": 0.0,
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

    probes_a = _as_probes(probe_h_a, m_a)
    probes_b = _as_probes(probe_h_b, m_b)
    field_a, _ = m_a.field_at(probes_a, radius, max_k=max_k)
    field_b, _ = m_b.field_at(probes_b, radius, max_k=max_k)

    w_ap = _weights_at(u_p, probes_a, radius)
    w_ac_a = _weights_at(u_c, probes_a, radius)
    w_bq = _weights_at(u_q, probes_b, radius)
    w_bc = _weights_at(u_c, probes_b, radius)
    # 交叉漏泄项：舒尔补「双端同时保真」的前提是 W_AQ = W_BP = 0（两域支撑互不可见）。
    w_aq = _weights_at(u_q, probes_a, radius)
    w_bp = _weights_at(u_p, probes_b, radius)

    def _whitened(w_priv: torch.Tensor, w_comm: torch.Tensor) -> torch.Tensor:
        """解 (W_priv W_privᵀ + μI) X = W_comm，得到 M·W_comm（w 在左右同阶出现，自动约去）。"""
        n_probe = int(w_priv.shape[0])
        lhs = w_priv @ w_priv.transpose(0, 1) + float(p_reg) * torch.eye(
            n_probe, device=out.device
        )
        return torch.linalg.solve(lhs, w_comm)

    m_ac_a = _whitened(w_ap, w_ac_a)
    m_ac_b = _whitened(w_bq, w_bc)

    # 相对独训态最小扰动目标下 V_P^{solo}/V_Q^{solo} 精确抵消，右端严格为刚度加权公共块
    g_a = w_ac_a.transpose(0, 1) @ m_ac_a
    g_b = w_bc.transpose(0, 1) @ m_ac_b
    gram_base = g_a + g_b
    gram_scale = float(torch.trace(gram_base).item()) / float(max(common_count, 1))
    lambda_eff = max(float(ridge_lambda) * gram_scale, 1e-12)
    gram = gram_base + lambda_eff * torch.eye(common_count, device=out.device)
    rhs = g_a @ v_c_a + g_b @ v_c_b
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

    def _leak(w: torch.Tensor) -> float:
        return float(w.abs().max().item()) if w.numel() else 0.0

    report["cross_leak_a"] = _leak(w_aq)
    report["cross_leak_b"] = _leak(w_bp)
    report["support_independent"] = bool(
        report["cross_leak_a"] == 0.0 and report["cross_leak_b"] == 0.0
    )
    # 真实还原：把交叉漏泄项也算进去，如实反映「合并层在该域探针上的实际输出」。
    report["residual_a_full"] = _rel(pred_a + w_aq @ v_q_q - field_a, field_a)
    report["residual_b_full"] = _rel(pred_b + w_bp @ v_p_q - field_b, field_b)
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
