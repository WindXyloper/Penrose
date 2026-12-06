#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2 支柱 5 —— 波包代数生命周期算子（Wavepacket Algebra）
=================================================================
无序合并 `merge_wavepacket_layers` / 增量灌入 `incremental_update` /
双模式精准擦除 `unlearn_wavepacket_samples`。

三律严格保持：交换律（约束集与原子并集均规范排序）、结合律（并集可结合）、
幂等律（同坐标同位移的约束与同几何签名的原子在规范化阶段彻底去重）。
全流程零计数、零频次、零时序依赖、零激活函数。

模块边界（v2.2.2 结构整理）：纯代数算子，只依赖 `wavepacket_layer` 的基元。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .wavepacket_layer import (
    PI_OVER_MOD,
    TorusWavepacketLayer,
    canonicalize_unique_samples,
)

# ============================================================================ #
# 支柱 5 代数算子：无序合并 / 增量灌入 / 双模式精准擦除
# 三律严格保持：交换律（约束集与原子并集均规范排序）、结合律（并集可结合）、
# 幂等律（同坐标同位移的约束与同几何签名的原子在规范化阶段彻底去重）。
# 全流程零计数、零频次、零时序依赖、零激活函数。
# ============================================================================ #
def _blank_layer_like(layer: "TorusWavepacketLayer") -> "TorusWavepacketLayer":
    return TorusWavepacketLayer(
        layer.dim,
        num_oblique=layer.num_oblique,
        eta=layer.eta,
        ridge=layer.ridge,
        device=str(layer.device),
    )


def _copy_packet(dst: "TorusWavepacketLayer", src: "TorusWavepacketLayer", idx: int) -> None:
    """把 `src` 的第 `idx` 颗原子逐 bit 复制进 `dst`（斜向槽不足时右补 0）。"""
    n_obl = dst.num_oblique
    src_obl = src.oblique_a[idx].reshape(-1, src.dim)
    src_kobl = src.kappa_obl[idx].reshape(-1)
    obl = torch.zeros((n_obl, src.dim), dtype=torch.float64, device=dst.device)
    kobl = torch.zeros((n_obl,), dtype=torch.float64, device=dst.device)
    keep = min(n_obl, int(src_obl.shape[0]))
    if keep > 0:
        obl[:keep] = src_obl[:keep].to(dst.device)
        kobl[:keep] = src_kobl[:keep].to(dst.device)
    gate = bool(src.geometric_gate[idx].item()) if int(src.geometric_gate.numel()) == len(src) else False
    dst.append_packet(
        center=src.centers[idx].to(dst.device),
        omega=src.omega[idx].to(dst.device),
        kappa_axis=src.kappa_axis[idx].to(dst.device),
        oblique_a=obl,
        kappa_obl=kobl,
        geometric_gate=gate,
    )


def _clone_layer(layer: "TorusWavepacketLayer") -> "TorusWavepacketLayer":
    """逐 bit 深拷贝一整层（原子几何 + 结构掩码 + 谱载荷 + 训练账本）。"""
    clone = _blank_layer_like(layer)
    for i in range(len(layer)):
        _copy_packet(clone, layer, i)
    clone.weights = layer.weights.detach().clone().to(clone.device)
    clone.kappa_mask = layer.kappa_mask.detach().clone().to(clone.device)
    clone.omega_mask = layer.omega_mask.detach().clone().to(clone.device)
    clone.oblique_mask = layer.oblique_mask.detach().clone().to(clone.device)
    clone.kappa_obl_mask = layer.kappa_obl_mask.detach().clone().to(clone.device)
    clone.geometric_gate = layer.geometric_gate.detach().clone().to(clone.device)
    clone.ref_u = None if layer.ref_u is None else layer.ref_u.detach().clone().to(clone.device)
    clone.ref_v = None if layer.ref_v is None else layer.ref_v.detach().clone().to(clone.device)
    return clone


def packet_key(layer: "TorusWavepacketLayer", idx: int) -> Tuple[bytes, ...]:
    """几何签名（原子在环面上的唯一身份，零语义、零计数）。"""
    def blob(t: torch.Tensor) -> bytes:
        return t.detach().to("cpu").contiguous().numpy().tobytes()

    return (
        blob(layer.centers[idx]),
        blob(layer.omega[idx]),
        blob(layer.kappa_axis[idx]),
        blob(layer.oblique_a[idx]),
        blob(layer.kappa_obl[idx]),
    )


def _layer_constraint_pairs(
    layer: "TorusWavepacketLayer",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """取出一层的规范约束对 (u int8 [N,D], v float64 [N,D])。

    优先用训练账本 `ref_u/ref_v`；账本被 `strip_training_ledger()` 剥离时，退回
    「原子中心（整格化坐标）为探针、闭式载荷 `weights` 自洽重建位移」——仍然只读
    `(u, v)` 闭式谱载荷，不引入任何计数/频次信息。
    """
    if layer.ref_u is not None and int(layer.ref_u.shape[0]) > 0:
        u = layer.ref_u.to(torch.int8).to(layer.device)
        v = layer.ref_v if layer.ref_v is not None else layer.forward(u)
        return canonicalize_unique_samples(u, v.to(torch.float64).to(layer.device))
    if len(layer) == 0:
        return (
            torch.zeros((0, layer.dim), dtype=torch.int8, device=layer.device),
            torch.zeros((0, layer.dim), dtype=torch.float64, device=layer.device),
        )
    probes = torch.round(layer.centers).clamp(-128.0, 127.0).to(torch.int8).to(layer.device)
    values = layer.forward(probes)
    return canonicalize_unique_samples(probes, values.to(torch.float64))


def _detect_conflicts(
    pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]], tol: float = 1e-3
) -> Dict[str, object]:
    """跨源真矛盾检测：同一坐标在不同来源下位移差 > tol 即显式报警（绝不静默覆盖）。"""
    buckets: Dict[bytes, List[torch.Tensor]] = {}
    for u, v in pairs:
        u_i8 = u.to(torch.int8).reshape(-1, u.shape[-1]).detach().cpu()
        v64 = v.to(torch.float64).reshape(-1, v.shape[-1]).detach().cpu()
        for i in range(int(u_i8.shape[0])):
            buckets.setdefault(u_i8[i].numpy().tobytes(), []).append(v64[i])
    count = 0
    max_gap = 0.0
    for rows in buckets.values():
        if len(rows) < 2:
            continue
        block = torch.stack(rows, dim=0)
        gap = float((block.max(dim=0).values - block.min(dim=0).values).abs().max().item())
        if gap > float(tol):
            count += 1
            max_gap = max(max_gap, gap)
    return {
        "conflict_detected": bool(count > 0),
        "conflict_count": int(count),
        "max_conflict_gap": float(max_gap),
    }


def _prune_dead_packets(layer: "TorusWavepacketLayer", tol: float = 1e-12) -> int:
    """细胞凋亡：剔除 cos/sin 两通道谱载荷全为 0 的孤立原子（数学上不影响任何预测）。"""
    m = len(layer)
    if m == 0:
        return 0
    mag = torch.maximum(
        layer.weights[:m].abs().max(dim=-1).values,
        layer.weights[m:].abs().max(dim=-1).values,
    )
    alive = mag > float(tol)
    dead = m - int(alive.sum().item())
    if dead == 0:
        return 0
    pruned = _blank_layer_like(layer)
    for i in range(m):
        if bool(alive[i].item()):
            _copy_packet(pruned, layer, i)
    pruned.weights = torch.zeros(
        (2 * len(pruned), layer.dim), dtype=torch.float64, device=pruned.device
    )
    layer.centers = pruned.centers
    layer.omega = pruned.omega
    layer.kappa_axis = pruned.kappa_axis
    layer.oblique_a = pruned.oblique_a
    layer.kappa_obl = pruned.kappa_obl
    layer.kappa_mask = pruned.kappa_mask
    layer.omega_mask = pruned.omega_mask
    layer.oblique_mask = pruned.oblique_mask
    layer.kappa_obl_mask = pruned.kappa_obl_mask
    layer.geometric_gate = pruned.geometric_gate
    layer.weights = pruned.weights
    return dead


def _grow_on_residual(
    layer: "TorusWavepacketLayer",
    u_all: torch.Tensor,
    v_all: torch.Tensor,
    trainer: "DiffusionWavepacketTrainer",
    eta_val: float,
    stop_tol: float,
) -> Tuple[int, float]:
    """冻结已有几何，仅对残差补长少量新原子（复用训练器的候选孕育器，零新超参）。"""
    u_c, v_c = canonicalize_unique_samples(u_all, v_all)
    u_c = u_c.to(layer.device)
    v_c = v_c.to(layer.device)
    if int(u_c.shape[0]) > 0:
        u64 = u_c.to(torch.float64)
        trainer._active_dims = u64.max(dim=0).values > u64.min(dim=0).values
    grown = 0
    cap = max(0, int(trainer.max_packets) - len(layer))
    while grown < cap:
        resid = layer.solve_closed_form(u_c, v_c, eta=eta_val)
        rel = float(resid.norm().item() / max(float(v_c.norm().item()), 1e-9))
        if rel <= float(stop_tol):
            break
        cand = trainer._propose_best_packet(layer, u_c, v_c, 0.0, grown, eta=eta_val)
        if cand is None:
            break
        layer.append_packet(**cand)
        grown += 1
    resid = layer.solve_closed_form(u_c, v_c, eta=eta_val)
    rel = float(resid.norm().item() / max(float(v_c.norm().item()), 1e-9))
    return grown, rel


def merge_wavepacket_layers(
    layers: Sequence["TorusWavepacketLayer"],
    eta: Optional[float] = None,
    ridge: Optional[float] = None,
    conflict_tol: float = 1e-3,
    grow_residual: bool = False,
    trainer: Optional["DiffusionWavepacketTrainer"] = None,
    stop_tol: float = 1e-3,
) -> Tuple["TorusWavepacketLayer", Dict[str, object]]:
    """多端无序合并 `A ⊕ B ⊕ …`（交换律 / 结合律 / 幂等律严格成立）。

    步骤：
      1. **原子并集**：按几何签名 `packet_key` 去重 + 字节序规范排序 —— ψ_m 原子是
         纯几何对象，集合层面天然满足交换 / 结合 / 幂等三律；
      2. **约束并集**：各层规范 `(u, v)` 拼接后再规范化去重（同坐标同位移 ⇒ 幂等）；
         跨源同坐标不同位移 ⇒ 显式 `conflict_detected`，绝不静默覆盖；
      3. **闭式重解**：在并集基上一步解 W*（毫秒级），可选在残差上补长少量新原子。
    """
    pool = [layer for layer in layers if layer is not None]
    if not pool:
        raise ValueError("merge_wavepacket_layers 至少需要一层")
    base = pool[0]
    eta_val = float(base.eta if eta is None else eta)
    ridge_val = float(base.ridge if ridge is None else ridge)
    n_obl = max(int(layer.num_oblique) for layer in pool)

    merged = TorusWavepacketLayer(
        base.dim, num_oblique=n_obl, eta=eta_val, ridge=ridge_val, device=str(base.device)
    )
    seen: Dict[Tuple[bytes, ...], Tuple["TorusWavepacketLayer", int]] = {}
    for layer in pool:
        for i in range(len(layer)):
            key = packet_key(layer, i)
            seen.setdefault(key, (layer, i))
    for key in sorted(seen.keys()):
        layer, i = seen[key]
        _copy_packet(merged, layer, i)

    pairs: List[Tuple[torch.Tensor, torch.Tensor]] = [
        _layer_constraint_pairs(layer) for layer in pool
    ]
    diag: Dict[str, object] = _detect_conflicts(pairs, tol=conflict_tol)
    if pairs:
        u_all = torch.cat([pair[0] for pair in pairs], dim=0)
        v_all = torch.cat([pair[1] for pair in pairs], dim=0)
    else:
        u_all = torch.zeros((0, base.dim), dtype=torch.int8, device=base.device)
        v_all = torch.zeros((0, base.dim), dtype=torch.float64, device=base.device)

    resid = merged.solve_closed_form(u_all, v_all, eta=eta_val)
    rel = float(resid.norm().item() / max(float(v_all.norm().item()), 1e-9))
    grown = 0
    if grow_residual and trainer is not None and rel > float(stop_tol):
        grown, rel = _grow_on_residual(merged, u_all, v_all, trainer, eta_val, stop_tol)
    diag.update(
        {
            "layers": len(pool),
            "packets": int(len(merged)),
            "grown_packets": int(grown),
            # 去重后的真实约束数（旧实现统计的是拼接去重前的行数，重复喂入会被重复计数）
            "unique_constraints": int(0 if merged.ref_u is None else merged.ref_u.shape[0]),
            "relative_error": rel,
            "eta": eta_val,
            "ridge": ridge_val,
        }
    )
    return merged, diag


def incremental_update(
    layer: "TorusWavepacketLayer",
    u_new: torch.Tensor,
    v_new: torch.Tensor,
    trainer: Optional["DiffusionWavepacketTrainer"] = None,
    tol: float = 1e-3,
    conflict_tol: float = 1e-3,
) -> Tuple["TorusWavepacketLayer", Dict[str, object]]:
    """增量灌入 `(u_new, v_new)`：旧约束全保留（零遗忘），重复喂入严格幂等。

    1. 新旧约束规范化去重后合并（与输入顺序/重复次数无关 ⇒ 100× = 1×）；
    2. 先在现有原子上做毫秒级闭式重解；
    3. 仅当残差 > `tol` 且给了 `trainer` 时，冻结旧几何、只对残差补长新原子。
    """
    out = _clone_layer(layer)
    u_old, v_old = _layer_constraint_pairs(layer)
    u_add = u_new.to(torch.int8).reshape(-1, layer.dim).to(layer.device)
    v_add = v_new.to(torch.float64).reshape(-1, layer.dim).to(layer.device)
    diag: Dict[str, object] = _detect_conflicts(
        [(u_old, v_old), (u_add, v_add)], tol=conflict_tol
    )
    u_all = torch.cat([u_old, u_add], dim=0)
    v_all = torch.cat([v_old, v_add], dim=0)
    resid = out.solve_closed_form(u_all, v_all, eta=out.eta)
    rel = float(resid.norm().item() / max(float(v_all.norm().item()), 1e-9))
    grown = 0
    if trainer is not None and rel > float(tol):
        grown, rel = _grow_on_residual(out, u_all, v_all, trainer, out.eta, tol)
    diag.update(
        {
            "packets": int(len(out)),
            "grown_packets": int(grown),
            "unique_constraints": int(canonicalize_unique_samples(u_all, v_all)[0].shape[0]),
            "relative_error": rel,
            "eta": float(out.eta),
        }
    )
    return out, diag


def _inverse_particle_kappa(
    layer: "TorusWavepacketLayer",
    probes: Optional[torch.Tensor],
    u_k: torch.Tensor,
    eta: float,
) -> torch.Tensor:
    """真空逆元粒子的闭式强度：κ_d = −2 ln η / d_eff（d_eff 封顶 0.25，与候选 D 同一尺子）。

    d_eff 取「待擦点到最近保留探针」的 Σ_d sin²(πΔ/256)（再夹到 0.25 上限）：
    于是最近邻探针处 exp(−Q) ≤ η² < η ⇒ 包络严格落在真空截断之外（远场零连带损伤）。
    """
    d_eff = 0.25
    if probes is not None and int(probes.shape[0]) > 0:
        delta = probes.to(torch.float64) - u_k.to(torch.float64).reshape(1, -1)
        d2 = torch.sin(PI_OVER_MOD * delta).pow(2).sum(dim=-1)
        keep = d2 > 1e-12
        if bool(keep.any()):
            d_eff = max(min(float(d2[keep].min().item()), 0.25), 1e-4)
    value = -2.0 * math.log(max(float(eta), 1e-12)) / d_eff
    return torch.full((layer.dim,), float(value), dtype=torch.float64, device=layer.device)


def unlearn_wavepacket_samples(
    layer: "TorusWavepacketLayer",
    u_erase: torch.Tensor,
    mode: str = "auto",
    tol: float = 1e-12,
) -> Tuple["TorusWavepacketLayer", Dict[str, object]]:
    """精准擦除指定坐标上的知识（双模式，零激活、零计数、零频次）。

    * `exact_refit`（有训练约束账本）：把 `u_erase` 从 `(ref_u, ref_v)` 里整行剔除，
      在**保留集**上闭式重解并凋亡权范数归零的孤立原子 —— 数学上等价于「从未见过
      u_erase」，保留集 0 连带损伤；
    * `vacuum_inverse`（无原始账本 / 已发布只读流形打补丁）：在待擦点追加一颗
      **全维有界真空逆元粒子**（ω ≡ 0，载荷 = −L(u_k)），依靠 η 真空截断在 u_k 处
      精确把场抵消为 0，而对远场所有其他知识连带损伤严格为 0；
    * `auto`：有账本走前者，否则走后者。
    """
    u_set = u_erase.to(torch.int8).reshape(-1, layer.dim).to(layer.device)
    if mode == "auto":
        has_ledger = layer.ref_u is not None and int(layer.ref_u.shape[0]) > 0
        mode = "exact_refit" if has_ledger else "vacuum_inverse"
    if mode == "exact_refit":
        out = _clone_layer(layer)
        u_old, v_old = _layer_constraint_pairs(layer)
        erase_keys = {u_set[i].detach().cpu().numpy().tobytes() for i in range(int(u_set.shape[0]))}
        host = u_old.detach().cpu().numpy()
        keep = [i for i in range(int(u_old.shape[0])) if host[i].tobytes() not in erase_keys]
        removed = int(u_old.shape[0]) - len(keep)
        idx_keep = torch.as_tensor(keep, dtype=torch.int64, device=u_old.device)
        u_keep = u_old.index_select(0, idx_keep)
        v_keep = v_old.index_select(0, idx_keep)
        out.solve_closed_form(u_keep, v_keep, eta=out.eta)
        dead = _prune_dead_packets(out)
        if dead > 0:
            out.solve_closed_form(u_keep, v_keep, eta=out.eta)
        max_keep_err = 0.0
        if int(u_keep.shape[0]) > 0:
            max_keep_err = float((out.forward(u_keep) - v_keep).abs().max().item())
        return out, {
            "mode": "exact_refit",
            "erased_rows": int(removed),
            "pruned_packets": int(dead),
            "retained_rows": int(u_keep.shape[0]),
            "max_retained_abs_err": max_keep_err,
            "max_erased_abs_value": float(out.forward(u_set).abs().max().item()),
        }
    # ------------------------------------------------------------ vacuum_inverse
    out = _clone_layer(layer)
    probes, _ = _layer_constraint_pairs(layer)
    eta_val = max(float(out.eta), 1e-12)
    injected = 0
    for k in range(int(u_set.shape[0])):
        u_k = u_set[k]
        target = out.forward(u_k.unsqueeze(0))[0].detach().to(torch.float64)
        if float(target.abs().max().item()) <= 0.0:
            continue  # 该点原就在真真空区，无需逆元
        kappa = _inverse_particle_kappa(out, probes, u_k, eta_val)
        m = len(out)
        old_w = out.weights.detach().clone()
        out.append_packet(
            center=u_k.to(torch.float64),
            omega=torch.zeros(out.dim, dtype=torch.float64, device=out.device),
            kappa_axis=kappa,
            oblique_a=torch.zeros(
                (out.num_oblique, out.dim), dtype=torch.float64, device=out.device
            ),
            kappa_obl=torch.zeros(out.num_oblique, dtype=torch.float64, device=out.device),
            geometric_gate=True,
        )
        weights = torch.zeros((2 * (m + 1), out.dim), dtype=torch.float64, device=out.device)
        weights[:m] = old_w[:m]
        weights[m + 1 : 2 * m + 1] = old_w[m : 2 * m]
        weights[m] = -target
        out.weights = weights
        injected += 1
    return out, {
        "mode": "vacuum_inverse",
        "injected_packets": int(injected),
        "packets": int(len(out)),
        "max_abs_at_erased": float(out.forward(u_set).abs().max().item()),
        "tol": float(tol),
    }
