#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v1.0.11 — 正交等分面（1-Jet alpha*=beta*=1/sqrt(2)）算子级冒烟探针
=============================================================================
只验证「核心常量 + 1-Jet 非退化 + 分段 waist + 潮汐切场」四处改动的算子契约，
不跑任何生成/训练。全程真实张量运算，零伪造、零人工注入。

用法（远端 A100，仓库根目录下）:
    python workspace/experiment_log/v1_0_11_orthogonal_bisector_smoke/probe_consts.py
"""

import json
import math
import os
import sys
from typing import Any, Dict

import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from bkp_manager import (  # noqa: E402
    AMBIENT_NOISE_FLOOR,
    FUNNEL_RESONANCE_APERTURE,
    JET_NORMAL_ALPHA_STAR,
    JET_TANGENT_NORM_STAR,
    SIMPLEX_2_GEODESIC_PROJ,
)
from penrose_harness import HolographicWavepacketTransducer, PenroseHarness  # noqa: E402
from penrose_pmc import D_BKP  # noqa: E402


def check_constants() -> Dict[str, Any]:
    """1. 伪常数清算：alpha* = beta* = 1/sqrt(2) 正交标架，且与训练端/漏斗孔径同源。"""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    frame_energy = JET_NORMAL_ALPHA_STAR ** 2 + JET_TANGENT_NORM_STAR ** 2
    assert abs(JET_NORMAL_ALPHA_STAR - inv_sqrt2) < 1e-12, JET_NORMAL_ALPHA_STAR
    assert abs(JET_TANGENT_NORM_STAR - inv_sqrt2) < 1e-12, JET_TANGENT_NORM_STAR
    assert abs(SIMPLEX_2_GEODESIC_PROJ - inv_sqrt2) < 1e-12, SIMPLEX_2_GEODESIC_PROJ
    assert abs(frame_energy - 1.0) < 1e-12, frame_energy
    key_fork_aperture = (
        JET_NORMAL_ALPHA_STAR ** 2 + JET_TANGENT_NORM_STAR ** 2 * SIMPLEX_2_GEODESIC_PROJ
    )
    assert abs(key_fork_aperture - FUNNEL_RESONANCE_APERTURE) < 1e-12, (
        key_fork_aperture,
        FUNNEL_RESONANCE_APERTURE,
    )
    assert abs(FUNNEL_RESONANCE_APERTURE - 0.8535533905932737) < 1e-12
    legacy_cos_pi_6 = 0.5 * math.sqrt(3.0)
    # 旧伪常数 cos(pi/6) = sqrt(3)/2 ~= 0.86603 已被 (1 + 1/sqrt2)/2 ~= 0.85355 取代（二者仅差 1.25e-2）
    assert abs(key_fork_aperture - legacy_cos_pi_6) > 1e-3, (key_fork_aperture, legacy_cos_pi_6)
    assert key_fork_aperture < legacy_cos_pi_6
    return {
        "jet_normal_alpha_star": round(JET_NORMAL_ALPHA_STAR, 12),
        "jet_tangent_norm_star": round(JET_TANGENT_NORM_STAR, 12),
        "frame_energy_sum": round(frame_energy, 12),
        "simplex_2_geodesic_proj": round(SIMPLEX_2_GEODESIC_PROJ, 12),
        "key_fork_aperture": round(key_fork_aperture, 12),
        "funnel_resonance_aperture": round(FUNNEL_RESONANCE_APERTURE, 12),
        "equals_funnel_aperture": True,
    }


def check_jet_non_degenerate() -> Dict[str, Any]:
    """2. 「退化恒等式」回归：dq 必须严格位于切空间且与 q_c 非平行。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tx = HolographicWavepacketTransducer(max_bytes_per_packet=16, device=device)
    q_seq, _ = tx.segment_text_to_wavepackets("昆仑山脉的剑客与飞鸟", pmc_manager=None)
    q_seq = F.normalize(q_seq.float(), dim=-1)
    q_p, q_c = q_seq[3], q_seq[4]

    dq = q_p - (q_c * q_p).sum() * q_c
    dq_unit = F.normalize(dq.unsqueeze(0), dim=-1).squeeze(0)
    tang_ortho_err = abs(float((dq_unit * q_c).sum().item()))
    non_degenerate = float((dq_unit - q_c).norm().item())

    # 旧缺陷写法（操作数互换）必然退化：u - <u,v>u 恒平行于 u，单位化后 == u
    dq_legacy = q_c - (q_c * q_p).sum() * q_c
    legacy_unit = F.normalize(dq_legacy.unsqueeze(0), dim=-1).squeeze(0)
    legacy_cos = float((legacy_unit * q_c).sum().item())

    assert tang_ortho_err < 1e-5, tang_ortho_err
    assert non_degenerate > 0.5, non_degenerate
    assert legacy_cos > 1.0 - 1e-6, legacy_cos

    def _psi(qp: torch.Tensor) -> torch.Tensor:
        d = qp - (q_c * qp).sum() * q_c
        has_tan = 1.0 if float(d.norm().item()) > 1e-5 else 0.0
        du = F.normalize(d.unsqueeze(0), dim=-1).squeeze(0)
        return F.normalize(
            JET_NORMAL_ALPHA_STAR * q_c
            + has_tan * JET_TANGENT_NORM_STAR * du
            + (1.0 - has_tan) * (1.0 - JET_NORMAL_ALPHA_STAR) * q_c,
            dim=-1,
        )

    psi_a = _psi(q_seq[1])
    psi_b = _psi(q_seq[5])
    psi_history_sep = float((psi_a * psi_b).sum().item())
    assert psi_history_sep < 0.999, psi_history_sep
    return {
        "tangent_orthogonality_err": round(tang_ortho_err, 9),
        "dq_distance_from_qc": round(non_degenerate, 6),
        "legacy_formula_cosine_with_qc": round(legacy_cos, 9),
        "same_base_history_psi_cosine": round(psi_history_sep, 6),
    }


def check_waist_arc_segmentation() -> Dict[str, Any]:
    """3. 分段 waist 累加：单句严格等价旧行为，句末标点开启新弧段，掩码超长也不崩。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    harness = PenroseHarness(device=device)
    q_seq, chunks = harness.transducer.segment_text_to_wavepackets("甲乙丙。丁戊己庚", pmc_manager=None)
    q_seq = F.normalize(q_seq.float(), dim=-1)
    n_step = int(q_seq.size(0))

    waist_plain = harness.compute_trajectory_waist_states(q_seq, None)
    ref_cum = F.normalize(torch.cumsum(q_seq, dim=0), dim=-1)
    single_diff = float((waist_plain - ref_cum).abs().max().item())
    assert single_diff < 1e-6, single_diff

    mask = harness.compute_sentence_arc_reset_mask(chunks, n_step)
    assert mask is not None
    mask_pad = torch.cat([mask.reshape(-1)[:n_step], torch.zeros(2, dtype=torch.bool)])
    waist_seg = harness.compute_trajectory_waist_states(q_seq, mask_pad)
    seg_heads = torch.nonzero(mask.reshape(-1)[:n_step], as_tuple=False).squeeze(-1).tolist()
    assert len(seg_heads) >= 1
    seg_head_diff = max(float((waist_seg[i] - q_seq[i]).abs().max().item()) for i in seg_heads)
    assert seg_head_diff < 1e-6, (seg_heads, seg_head_diff)

    assert harness.compute_sentence_arc_reset_mask(["甲乙丙"], 3) is None
    return {
        "n_step": n_step,
        "chunks": list(chunks),
        "single_sentence_max_abs_diff_vs_plain_cumsum": round(single_diff, 9),
        "arc_reset_positions": seg_heads,
        "segmented_head_equals_self_err": round(seg_head_diff, 9),
        "single_sentence_mask_is_none": True,
        "mask_longer_than_n_step_ok": True,
    }


def check_tidal_tangent() -> Dict[str, Any]:
    """4. 潮汐切场：空会话返回 None；非空 COW_PRIVATE 会话必须返回正交单位切向量。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    harness = PenroseHarness(device=device)
    q_c = F.normalize(harness.transducer.encode_string_to_wavepacket("昆").float().view(1, D_BKP), dim=-1)
    tidal_empty = harness._context_tidal_tangent(q_c)
    assert tidal_empty is None, tidal_empty

    # (b) 非空会话：真实挂载 Context.pmc，并用与 generate_text 完全同源的闭式 Kaczmarz 算子压印真实文本
    sid = "SmokeCtx.pmc"
    harness.mount_context_pmc(session_id=sid, grid_k=64)
    q_seq, _ = harness.transducer.segment_text_to_wavepackets(
        "青鸾栖息在昆仑山巅的松枝上。", pmc_manager=harness.pmc_manager
    )
    q_seq = F.normalize(q_seq.float(), dim=-1)
    n_step = int(q_seq.size(0))
    assert n_step >= 3, n_step
    q_curr = q_seq[:-1].unsqueeze(0)
    q_tgt = q_seq[1:].unsqueeze(0)
    q_waist = harness.compute_trajectory_waist_states(q_seq, None)
    if n_step > 2:
        q_prev = torch.cat([q_curr[:, :1, :], q_waist[:-2].unsqueeze(0)], dim=1)
    else:
        q_prev = q_curr[:, :1, :]
    stats = harness.pmc_manager.geodesic_kaczmarz_snap_update(
        q_curr=q_curr,
        q_prev=q_prev,
        q_target=q_tgt,
        snap_rate=1.0,
        enable_auto_mitosis=True,
    )
    assert int(stats.get("updated_pages", 0)) > 0, stats

    ctx_pkg = harness.pmc_manager.packages[harness.pmc_manager._mod_key(sid)]
    n_act = int((ctx_pkg.scales[:, 1] > 1e-6).sum().item())
    assert n_act > 0, n_act

    tidal = harness._context_tidal_tangent(q_c)
    assert tidal is not None
    assert tuple(tidal.shape) == (1, D_BKP), tuple(tidal.shape)
    norm_err = abs(float(tidal.norm().item()) - 1.0)
    ortho_err = abs(float((tidal * q_c).sum().item()))
    assert norm_err < 1e-5, norm_err
    assert ortho_err < 1e-5, ortho_err

    harness.unmount_context_pmc(session_id=sid, commit_to_base=False)
    assert harness._context_tidal_tangent(q_c) is None
    return {
        "tidal_tangent_on_empty_context_is_none": True,
        "context_active_experts": n_act,
        "kaczmarz_updated_pages": int(stats.get("updated_pages", 0)),
        "tidal_shape": list(tidal.shape),
        "tidal_unit_norm_err": round(norm_err, 9),
        "tidal_orthogonality_err": round(ortho_err, 9),
        "ambient_noise_floor": round(AMBIENT_NOISE_FLOOR, 9),
        "unmounted_drops_tidal": True,
    }


if __name__ == "__main__":
    out: Dict[str, Any] = {"device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu"))}
    gate = "PASS"
    steps = [
        ("consts", check_constants),
        ("jet", check_jet_non_degenerate),
        ("waist", check_waist_arc_segmentation),
        ("tidal", check_tidal_tangent),
    ]
    for tag, fn in steps:
        try:
            out[tag] = fn()
            print(f"[PASS] {tag}: {json.dumps(out[tag], ensure_ascii=False)}")
        except Exception as e:
            gate = "FAIL"
            out[tag] = {"error_type": type(e).__name__, "detail": str(e)}
            print(f"[FAIL] {tag}: {type(e).__name__}: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out["gate"] = "ALL_OPERATOR_PARTS_PASS" if gate == "PASS" else "OPERATOR_VIOLATION"
    print("[GATE] " + out["gate"])
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[REPORT] " + out_path)
    sys.exit(0 if gate == "PASS" else 1)
