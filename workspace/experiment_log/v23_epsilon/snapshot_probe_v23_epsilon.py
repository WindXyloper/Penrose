#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Penrose v2.3-epsilon 验证驱动（缺口 3：可扩展性）
=================================================

四组命题（全部本地 CPU、确定性、零随机种子）：

* **S1** 前向推理亚线性复杂度：暴力全扫 $O(M)$ vs `TorusWavepacketAtlas`
  $O(\log M + k)$，$M\in\{64,256,1024,4096,16384\}$，100 条确定性探针；
* **S2** 编译线性复杂度 $O(N)$ + 版本增量 $O(1)$ + 跨领域桥接渗流压测；
* **S3** 高维稀疏容量相图 $D\in\{32,64,128,256,512\}\times K_{beh}\in\{8,16,32,64\}$；
* **S4** 无侵入回接 M1-1（54 事实 / ~438 候选原子）的编译加速与零误差验收。

用法：
    python probe_v23_epsilon.py --device cpu --out-dir workspace/experiment_log/v23_epsilon
    python probe_v23_epsilon.py --only s1        # 单组调试
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from penrose_v2.torus_math import torus_add
from penrose_v2.v23_atlas_ops import (
    AtlasBlockLedger,
    TorusWavepacketAtlas,
    build_layer_from_rows,
    pruning_radius,
)
from penrose_v2.v23_field_ops import TwoLevelKnowledgeLedger

MOD = 256.0
KAPPA = 9.7057  # 发现 89 的单维码幅真空律 ln(20)/sin^2(pi*48/256)
ETA = 0.05


# ---------------------------------------------------------------------------- #
# 0. 确定性工具（零随机种子：一律 blake2b 派生）
# ---------------------------------------------------------------------------- #
def bits_of(tag: str, n: int) -> List[int]:
    """确定性字节串 ⇒ `n` 个 0..255 的整数（零随机源）。"""
    blob = hashlib.blake2b(tag.encode("utf-8"), digest_size=int(n)).digest()
    return [int(b) for b in blob]


def sign_of(bit: int) -> int:
    return 1 if (int(bit) & 1) else -1


def loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """最小二乘 log-log 斜率（`xs`/`ys` 必须 > 0）。"""
    lx = [math.log(float(x)) for x in xs]
    ly = [math.log(float(y)) for y in ys]
    n = float(len(lx))
    mx = sum(lx) / n
    my = sum(ly) / n
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return float(num / den) if den > 0.0 else 0.0


def quantize_int8(delta: torch.Tensor) -> torch.Tensor:
    """int8 环面步长口径（零激活函数：纯 round + clamp）。"""
    return torch.clamp(torch.round(delta), min=-127.0, max=127.0).to(torch.int8)


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float((a.to(torch.float64) - b.to(torch.float64)).abs().max().item())


def verdict(name: str, ok: bool, detail: Dict[str, object]) -> Dict[str, object]:
    return {"name": name, "pass": bool(ok), "detail": detail}


# ---------------------------------------------------------------------------- #
# 1. S1：前向推理亚线性复杂度
# ---------------------------------------------------------------------------- #
def make_s1_layer(dim: int, m: int) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""确定性构造 $M$ 颗局域波包（3 根查询总线维 + 2 根内禀维，零随机）。"""
    bus = list(range(dim - 16, dim))
    intrinsic = list(range(0, dim - 16))
    centers = torch.zeros((m, dim), dtype=torch.float64)
    kappa = torch.zeros((m, dim), dtype=torch.float64)
    for i in range(m):
        b = bits_of(f"s1:{dim}:{m}:{i}", 32)
        dims = sorted({bus[b[0] % 16], bus[b[1] % 16], bus[b[2] % 16]})
        for j, d in enumerate(dims):
            centers[i, d] = 64.0 * sign_of(b[4 + j])
            kappa[i, d] = KAPPA
        picks = sorted(
            {
                intrinsic[(b[10] * 256 + b[11]) % len(intrinsic)],
                intrinsic[(b[12] * 256 + b[13]) % len(intrinsic)],
            }
        )
        for j, d in enumerate(picks):
            if centers[i, d] == 0.0:
                centers[i, d] = 32.0 * sign_of(b[20 + j])
                kappa[i, d] = KAPPA
    return centers, kappa


def make_s1_probes(
    centers: torch.Tensor, dim: int, num_hits: int = 70, num_oov: int = 30
) -> List[torch.Tensor]:
    r"""70 条命中探针（原子中心本身）+ 30 条 OOV 探针（只占 3 根维，远离既有支撑）。"""
    m = int(centers.shape[0])
    probes: List[torch.Tensor] = [centers[(k * 7919) % m].clone() for k in range(num_hits)]
    bus = list(range(dim - 16, dim))
    intrinsic = list(range(0, dim - 16))
    for k in range(num_oov):
        b = bits_of(f"s1oov:{dim}:{k}", 16)
        h = torch.zeros(dim, dtype=torch.float64)
        h[bus[b[0] % 16]] = 64.0 * sign_of(b[1])
        h[intrinsic[(b[2] * 256 + b[3]) % len(intrinsic)]] = 96.0
        h[intrinsic[(b[4] * 256 + b[5]) % len(intrinsic)]] = -96.0
        probes.append(h)
    return probes



def run_s1(device: str) -> Dict[str, object]:
    sizes = [64, 256, 1024, 4096, 16384]
    rows: List[Dict[str, object]] = []
    for m in sizes:
        dim = 128
        centers, kappa = make_s1_layer(dim, m)
        t0 = time.perf_counter()
        layer = build_layer_from_rows(centers, kappa, dim=dim, eta=ETA, device=device)
        build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        atlas = TorusWavepacketAtlas(
            layer, num_bins=16, leaf_size=8, max_depth=6, device=device
        )
        index_s = time.perf_counter() - t0
        probes = make_s1_probes(centers, dim)
        t0 = time.perf_counter()
        dense = [layer.forward(p) for p in probes]
        dense_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        fast = [atlas.forward(p) for p in probes]
        atlas_s = time.perf_counter() - t0
        diff = max(max_abs_diff(a, b) for a, b in zip(dense, fast))
        stats = atlas.candidate_stats(probes)
        rows.append(
            {
                "M": int(m),
                "dim": int(dim),
                "build_seconds": float(build_s),
                "index_seconds": float(index_s),
                "dense_ms_per_query": float(1e3 * dense_s / len(probes)),
                "atlas_ms_per_query": float(1e3 * atlas_s / len(probes)),
                "speedup": float(dense_s / max(1e-12, atlas_s)),
                "mean_candidates": float(stats["mean_candidates"]),
                "candidate_ratio": float(stats["candidate_ratio"]),
                "max_abs_diff": float(diff),
            }
        )
    # D = 256, M = 4096 单点核验（同样比时间与选择性）
    dim = 256
    centers, kappa = make_s1_layer(dim, 4096)
    layer = build_layer_from_rows(centers, kappa, dim=dim, eta=ETA, device=device)
    atlas = TorusWavepacketAtlas(layer, num_bins=16, leaf_size=8, max_depth=6, device=device)
    probes = make_s1_probes(centers, dim)
    t0 = time.perf_counter()
    dense = [layer.forward(p) for p in probes]
    dense_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    fast = [atlas.forward(p) for p in probes]
    atlas_s = time.perf_counter() - t0
    stats = atlas.candidate_stats(probes)
    d256 = {
        "M": 4096,
        "dim": int(dim),
        "max_abs_diff": float(max(max_abs_diff(a, b) for a, b in zip(dense, fast))),
        "candidate_ratio": float(stats["candidate_ratio"]),
        "mean_candidates": float(stats["mean_candidates"]),
        "speedup": float(dense_s / max(1e-12, atlas_s)),
    }
    big = [r for r in rows if int(r["M"]) >= 256]
    alpha_dense = loglog_slope(
        [float(r["M"]) for r in big], [float(r["dense_ms_per_query"]) for r in big]
    )
    alpha_atlas = loglog_slope(
        [float(r["M"]) for r in big], [float(r["atlas_ms_per_query"]) for r in big]
    )
    alpha_candidates = loglog_slope(
        [float(r["M"]) for r in big], [float(r["mean_candidates"]) for r in big]
    )
    last = rows[-1]
    checks = [
        verdict(
            "s1_exact_zero_false_negatives",
            all(float(r["max_abs_diff"]) < 1e-12 for r in rows)
            and float(d256["max_abs_diff"]) < 1e-12,
            {
                "max_abs_diff_all_sizes": max(float(r["max_abs_diff"]) for r in rows),
                "d256_max_abs_diff": d256["max_abs_diff"],
            },
        ),
        verdict(
            "s1_candidate_ratio_lt_5pct_at_16k",
            float(last["candidate_ratio"]) < 0.05,
            {"M": last["M"], "candidate_ratio": last["candidate_ratio"]},
        ),
        verdict(
            "s1_atlas_beats_dense_at_16k",
            float(last["speedup"]) > 5.0,
            {"M": last["M"], "speedup": last["speedup"]},
        ),
        verdict(
            "s1_atlas_sublinear_slope",
            float(alpha_atlas) < 0.50 and float(alpha_atlas) < float(alpha_dense) - 0.30,
            {
                "alpha_dense": alpha_dense,
                "alpha_atlas": alpha_atlas,
                "alpha_candidates": alpha_candidates,
            },
        ),
        verdict(
            "s1_d256_exact_and_selective",
            float(d256["max_abs_diff"]) < 1e-12 and float(d256["candidate_ratio"]) < 0.05,
            dict(d256),
        ),
    ]
    return {
        "rows": rows,
        "d256": d256,
        "alpha_dense": float(alpha_dense),
        "alpha_atlas": float(alpha_atlas),
        "alpha_candidates": float(alpha_candidates),
        "checks": checks,
        "pass": all(c["pass"] for c in checks),
    }




# ---------------------------------------------------------------------------- #
# 2. S2：多领域分治编译 + 版本增量 + 桥接渗流
# ---------------------------------------------------------------------------- #
S2_DIM = 256
S2_INTR = 224          # 0..223 内禀区
S2_BUS = 224           # 224..255 查询总线区（32 根）
S2_ANS_DIMS = (160, 161, 162, 163)   # 答案内禀维（4 根）
S2_ENT_BASE = 180      # 实体维 180..195


def domain_tag(g: int) -> Tuple[int, float]:
    """领域标签维与标签值（±64：单维失配即真空 $Q=4.85>\ln 20$）。"""
    dim = int(g) % 128
    value = 64.0 if (int(g) % 2 == 0) else -64.0
    return dim, value


def make_domain(
    g: int,
    device: str,
    dim: int = S2_DIM,
    tag_dim: Optional[int] = None,
    tag_val: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""构造一个领域：4 实体 × 8 查询 = 32 条事实 + 48 颗候选原子（$O(1)$ 规模）。

    几何分离律（全部来自 κ=9.7057 / η=0.05 的真空不等式）：
    * 领域标签维 ±64 ⇒ 跨领域原子在别人的约束上 $\Delta=64\Rightarrow Q=4.85$ 严格真空；
    * 查询总线维每查询独占（`224+4q`）⇒ 同领域异查询互相真空；
    * 实体维 ±64（其它实体为 0）⇒ 个体原子只在自己的实体上活跃。
    """
    tag_d, tag_v = domain_tag(g)
    tag_dim = tag_d if tag_dim is None else int(tag_dim)
    tag_val = tag_v if tag_val is None else float(tag_val)
    centers: List[torch.Tensor] = []
    kappas: List[torch.Tensor] = []
    us: List[torch.Tensor] = []
    vs: List[torch.Tensor] = []

    def _atom(dims: Dict[int, float]) -> None:
        c = torch.zeros(dim, dtype=torch.float64)
        k = torch.zeros(dim, dtype=torch.float64)
        for d, value in dims.items():
            c[int(d)] = float(value)
            k[int(d)] = KAPPA
        centers.append(c)
        kappas.append(k)

    z = torch.zeros((4, dim), dtype=torch.int32)
    for e in range(4):
        z[e, tag_dim] = int(tag_val)
        z[e, S2_ENT_BASE + e] = 64 if (e % 2 == 0) else -64
    for q in range(8):
        bus = S2_BUS + 4 * q
        ans_dims = [S2_ANS_DIMS[0] + (q % 2), S2_ANS_DIMS[2] + (q % 2)]
        for a_idx in range(2):
            _atom(
                {
                    tag_dim: tag_val,
                    bus: 64.0,
                    ans_dims[0]: 32.0 * (1 if a_idx == 0 else -1),
                    ans_dims[1]: -32.0,
                }
            )
        for e in range(4):
            _atom(
                {
                    tag_dim: tag_val,
                    bus: 64.0,
                    S2_ENT_BASE + e: float(z[e, S2_ENT_BASE + e].item()),
                }
            )
            u = torch.zeros(dim, dtype=torch.int32)
            u[:] = z[e]
            u[bus] = u[bus] + 64
            us.append(u.to(torch.int8))
            b = bits_of(f"s2v:{g}:{q}:{e}", 4)
            v = torch.zeros(dim, dtype=torch.float64)
            # 目标幅度 ±96：使「全局 l1 阈值」与数据项同量级（‖ΦᵀV‖/N ≈ 96·4/4096 = 0.094 > λ = 0.05），
            # 否则 N=4096 的全局 1/N 归一化会把每个分量的信号压到 λ 之下（解全 0、rel_err=1.0）。
            v[(q * 3 + e) % dim] = 96.0 * sign_of(b[0])
            v[(q * 5 + e + 1) % dim] = -96.0 * sign_of(b[1])
            vs.append(v)
    layer = build_layer_from_rows(
        torch.stack(centers, dim=0),
        torch.stack(kappas, dim=0),
        dim=dim,
        eta=ETA,
        device=device,
    )
    return layer, torch.stack(us, dim=0), torch.stack(vs, dim=0)


def make_world(
    g_count: int, device: str, dim: int = S2_DIM
) -> Tuple[List[str], List[torch.Tensor], torch.Tensor, torch.Tensor]:
    r"""把 `g_count` 个领域拼成挂载集（每领域一个 chunk + 一个原子层）。"""
    chunk_ids: List[str] = []
    layers: List[torch.Tensor] = []
    us: List[torch.Tensor] = []
    vs: List[torch.Tensor] = []
    for g in range(int(g_count)):
        layer, u, v = make_domain(g, device, dim=dim)
        chunk_ids.append(f"g{g:04d}")
        layers.append(layer)
        us.append(u)
        vs.append(v)
    return chunk_ids, layers, torch.cat(us, dim=0), torch.cat(vs, dim=0)


def s2_l1(num_facts: int) -> float:
    r"""S2 世界的 Group-L1 阈值：按 M1 的「每约束收缩量」标定 $\lambda_N = 0.05\times 54$。

    为什么必须这样标定（实测发现）：`solve_group_lasso_fista` 的数据项是 $\frac{1}{2N}\|\cdot\|^2$
    （$N$ 为**全局**约束数），而 $\lambda$ 是**绝对**值 ⇒ 世界从 $N=54$ 扩到 $N=4096$ 时，
    有效收缩被放大 75 倍，所有原子的梯度一步就被阈值吞掉、精确凋亡（`rel_err` 精确 `1.0`、
    权重全 0）。保持 $\lambda N$ 不变才使「每个约束看到的收缩强度」与规模无关。
    """
    return 0.05 * 54.0 / float(max(1, int(num_facts)))


def _mount_all(ledger, chunk_ids: Sequence[str], layers: Sequence[torch.Tensor], u, v) -> None:
    r"""按 chunk 切分约束并把每个领域的原子层挂上（幂等、零顺序效应）。"""
    per = int(u.shape[0]) // max(1, len(chunk_ids))
    for i, cid in enumerate(chunk_ids):
        ledger.mount(cid, u[i * per : (i + 1) * per], v[i * per : (i + 1) * per], layers[i])


def run_s2a(device: str, dense_gs: Sequence[int] = (2, 8)) -> Dict[str, object]:
    r"""S2-A：多领域分治编译的扩展曲线 + 与全局稠密编译的逐位等价。

    ⚠ 稠密基线的**内存天花板**（实测）：`TorusWavepacketLayer.features` 会为一批约束分配
    `[N, M, D]` 的 float64 中间张量 ⇒ `D=256` 时 `G=32`（N=1024, M=1536）需要
    **3.2 GB**，本地 CPU 直接 `DefaultCPUAllocator: not enough memory`。
    因此稠密基线只跑 `G ∈ {2, 8}`（N=64/256），图册照常跑到 `G=128`（N=4096）。
    """
    rows: List[Dict[str, object]] = []
    for g_count in (2, 8, 32, 128):
        chunk_ids, layers, u, v = make_world(g_count, device)
        l1 = s2_l1(int(u.shape[0]))
        ledger = AtlasBlockLedger(
            S2_DIM, eta=ETA, l1_group=l1, ridge=1e-5, device=device, dense_cutoff=128
        )
        _mount_all(ledger, chunk_ids, layers, u, v)
        t0 = time.perf_counter()
        field_a, diag_a = ledger.compile(refit_ridge=1e-14)
        atlas_s = time.perf_counter() - t0
        row: Dict[str, object] = {
            "G": int(g_count),
            "num_facts": int(u.shape[0]),
            "num_atoms": int(diag_a["num_atoms"]),
            "atlas_seconds": float(atlas_s),
            "num_components": int(diag_a["num_components"]),
            "max_component_atoms": int(diag_a["max_component_atoms"]),
            "sparse_nnz": int(diag_a["sparse_nnz"]),
            "density": float(diag_a["density"]),
            "mean_candidates": float(diag_a.get("mean_candidates", 0.0)),
            "atlas_rel_err": float(diag_a["rel_err"]),
        }
        if int(g_count) in set(int(x) for x in dense_gs):
            dense = TwoLevelKnowledgeLedger(
                S2_DIM, eta=ETA, l1_group=l1, ridge=1e-5, device=device
            )
            _mount_all(dense, chunk_ids, layers, u, v)
            t0 = time.perf_counter()
            field_d, diag_d = dense.compile(debiased_refit=True, refit_ridge=1e-14)
            dense_s = time.perf_counter() - t0
            probes = [u[i].to(torch.float64) for i in range(int(u.shape[0]))]
            da = torch.cat([field_d.forward(p) for p in probes], dim=0)
            db = torch.cat([field_a.forward(p) for p in probes], dim=0)
            row.update(
                {
                    "dense_seconds": float(dense_s),
                    "compile_speedup": float(dense_s / max(1e-12, atlas_s)),
                    "max_field_diff": max_abs_diff(da, db),
                    "int8_io_equal": bool(torch.equal(quantize_int8(da), quantize_int8(db))),
                    "dense_rel_err": float(diag_d["rel_err"]),
                    "same_atom_order": bool(
                        field_d.centers.shape == field_a.centers.shape
                        and torch.equal(field_d.centers, field_a.centers)
                    ),
                }
            )
        rows.append(row)
    big = [r for r in rows if int(r["G"]) >= 8]
    alpha_atlas = loglog_slope(
        [float(r["num_facts"]) for r in big], [float(r["atlas_seconds"]) for r in big]
    )
    dense_rows = [r for r in rows if "dense_seconds" in r]
    alpha_dense = 0.0
    if len(dense_rows) >= 2:
        alpha_dense = loglog_slope(
            [float(r["num_facts"]) for r in dense_rows],
            [float(r["dense_seconds"]) for r in dense_rows],
        )
    checked = [r for r in dense_rows if int(r["G"]) in (2, 8)]
    checks = [
        verdict(
            "s2a_matches_dense_exact",
            all(
                bool(r.get("int8_io_equal")) and float(r.get("max_field_diff", 1.0)) < 1e-9
                for r in checked
            )
            and len(checked) >= 2,
            {
                "checked_G": [int(r["G"]) for r in checked],
                "dense_cap_G": [2, 8],
                "dense_skipped_G32_reason": "features 中间张量 [1024,1536,256] float64 = 3.2 GB > 本机内存",
                "max_field_diff": max(
                    [float(r.get("max_field_diff", 1.0)) for r in checked] or [1.0]
                ),
                "int8_io_equal": all(bool(r.get("int8_io_equal")) for r in checked),
            },
        ),
        verdict(
            "s2a_atlas_linear_scaling",
            float(alpha_atlas) <= 1.35
            and any(
                float(r.get("atlas_seconds", 1e9)) < float(r.get("dense_seconds", 0.0))
                for r in dense_rows
            ),
            {
                "alpha_atlas_compile": float(alpha_atlas),
                "alpha_dense_compile": float(alpha_dense),
                "G32_atlas_seconds": next(
                    (float(r["atlas_seconds"]) for r in rows if int(r["G"]) == 32), None
                ),
                "G8_atlas_vs_dense": next(
                    (
                        [float(r["atlas_seconds"]), float(r.get("dense_seconds", -1.0))]
                        for r in rows
                        if int(r["G"]) == 8
                    ),
                    None,
                ),
            },
        ),
        verdict(
            "s2a_scales_to_4096_facts",
            bool(rows[-1]["G"] == 128)
            and int(rows[-1]["num_facts"]) == 4096
            and float(rows[-1]["atlas_rel_err"]) < 1e-9,
            {
                "G": int(rows[-1]["G"]),
                "num_facts": int(rows[-1]["num_facts"]),
                "num_atoms": int(rows[-1]["num_atoms"]),
                "atlas_rel_err": float(rows[-1]["atlas_rel_err"]),
                "atlas_seconds": float(rows[-1]["atlas_seconds"]),
            },
        ),
    ]
    return {
        "rows": rows,
        "alpha_atlas_compile": float(alpha_atlas),
        "alpha_dense_compile": float(alpha_dense),
        "checks": checks,
        "pass": all(c["pass"] for c in checks),
    }



def _field_io(field: TorusWavepacketLayer, u: torch.Tensor) -> torch.Tensor:
    r"""在一组定点约束上取整层前向（用于与原子数无关的逐 bit 对照）。"""
    rows = [field.forward(u[i]).reshape(-1) for i in range(int(u.shape[0]))]
    return torch.stack(rows, dim=0)


def run_s2b(device: str, gs: Sequence[int] = (4, 16, 64, 128)) -> Dict[str, object]:
    r"""S2-B：版本增量 $O(1)$（挂/卸 1 个模块只重编被触及的 1 个分量）。

    逐 bit 对照用 `refit_ridge = 0.0`（纯最小二乘）：只要重解 ridge 为正，全局 `1/N`
    归一化会让"等价系统"的 ridge 项随 N 变化（实测 3e-11），逐 bit 相等就不可能。
    """
    rows: List[Dict[str, object]] = []
    for g_count in gs:
        chunk_ids, layers, u, v = make_world(g_count, device)
        l1 = s2_l1(int(u.shape[0]))
        layer_new, u_new, v_new = make_domain(0, device, tag_dim=200, tag_val=64.0)

        def _new_ledger() -> AtlasBlockLedger:
            return AtlasBlockLedger(
                S2_DIM,
                eta=ETA,
                l1_group=l1,
                ridge=1e-5,
                device=device,
                dense_cutoff=128,
                self_contained=True,
            )

        # (0) 逐 bit 基准：全新 ledger 全量重编（含 S_new），算完立刻释放以压低峰值内存
        fresh = _new_ledger()
        _mount_all(fresh, chunk_ids, layers, u, v)
        fresh.mount("S_new", u_new, v_new, layer_new)
        field_full, _diag_full = fresh.compile(refit_ridge=0.0)
        full_io = _field_io(field_full, u)
        del field_full, fresh
        gc.collect()

        # (1) 基线（不含 S_new）
        ledger = _new_ledger()
        _mount_all(ledger, chunk_ids, layers, u, v)
        t0 = time.perf_counter()
        field_base, diag_base = ledger.compile(refit_ridge=0.0)
        base_s = time.perf_counter() - t0
        base_io = _field_io(field_base, u)
        del field_base

        # (2) 增量挂载一个模块
        ledger.mount("S_new", u_new, v_new, layer_new)
        t0 = time.perf_counter()
        field_inc, diag_inc = ledger.compile(refit_ridge=0.0)
        mount_s = time.perf_counter() - t0
        inc_io = _field_io(field_inc, u)
        del field_inc
        mount_diff = max_abs_diff(inc_io, full_io)

        # (3) 卸载并复原
        removed = ledger.unmount("S_new")
        t0 = time.perf_counter()
        field_back, _diag_back = ledger.compile(refit_ridge=0.0)
        unmount_s = time.perf_counter() - t0
        back_diff = max_abs_diff(_field_io(field_back, u), base_io)
        del field_back, ledger
        gc.collect()

        # (4) 交换律（同一挂载集，反序挂载）
        swapped = _new_ledger()
        per = int(u.shape[0]) // int(g_count)
        for i in list(reversed(range(int(g_count)))):
            swapped.mount(chunk_ids[i], u[i * per : (i + 1) * per], v[i * per : (i + 1) * per], layers[i])
        field_swap, _ = swapped.compile(refit_ridge=0.0)
        commute_diff = max_abs_diff(_field_io(field_swap, u), base_io)
        del field_swap, swapped
        gc.collect()

        rows.append(
            {
                "G": int(g_count),
                "num_facts": int(u.shape[0]),
                "num_atoms": int(diag_base["num_atoms"]),
                "num_components": int(diag_base["num_components"]),
                "base_seconds": float(base_s),
                "inc_mount_seconds": float(mount_s),
                "inc_unmount_seconds": float(unmount_s),
                "recompiled_components": int(diag_inc["recompiled_components"]),
                "cache_hits": int(diag_inc["cache_hits"]),
                "rows_recomputed": int(diag_inc.get("rows_recomputed", 0) or 0),
                "inc_seconds_incidence": float(diag_inc.get("seconds_incidence", 0.0) or 0.0),
                "inc_seconds_solve": float(diag_inc.get("seconds_solve", 0.0) or 0.0),
                "inc_seconds_registry": float(diag_inc.get("seconds_registry", 0.0) or 0.0),
                "inc_seconds_finalize": float(diag_inc.get("seconds_finalize", 0.0) or 0.0),
                "inc_seconds_scatter": float(diag_inc.get("seconds_scatter", 0.0) or 0.0),
                "mount_vs_full_max_abs_diff": float(mount_diff),
                "unmount_vs_base_max_abs_diff": float(back_diff),
                "commute_max_abs_diff": float(commute_diff),
                "removed": bool(removed),
            }
        )
    small = rows[0]
    big = rows[-1]
    ratio = float(big["inc_mount_seconds"]) / max(1e-9, float(small["inc_mount_seconds"]))
    solve_small = max(1e-9, float(small.get("inc_seconds_solve", 0.0)))
    solve_big = float(big.get("inc_seconds_solve", 0.0))
    solve_ratio = solve_big / solve_small

    def _loglog_slope(key: str) -> float:
        """$\log$(耗时) 对 $\log$(事实数) 的最小二乘斜率（纯 Python，无 numpy 依赖）。"""
        xs = [math.log(max(2.0, float(r["num_facts"]))) for r in rows]
        ys = [math.log(max(1e-9, float(r.get(key, 0.0) or 0.0))) for r in rows]
        n = float(len(xs))
        mx = sum(xs) / n
        my = sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        return float(num / den) if den > 0 else 0.0

    inc_exp = _loglog_slope("inc_mount_seconds")
    full_exp = _loglog_slope("base_seconds")
    checks = [
        verdict(
            "s2b_incremental_touches_const_components",
            all(int(r["recompiled_components"]) <= 8 for r in rows),
            {
                "recompiled_components": [int(r["recompiled_components"]) for r in rows],
                "cache_hits": [int(r["cache_hits"]) for r in rows],
            },
        ),
        verdict(
            "s2b_incremental_o1_latency",
            ratio < 3.0,
            {
                "inc_mount_seconds": [float(r["inc_mount_seconds"]) for r in rows],
                "ratio_G128_over_G4": float(ratio),
                "solve_seconds": [float(r.get("inc_seconds_solve", 0.0)) for r in rows],
                "note": "总耗时含 O(N+M) 的载体重建（权重张量/层拷贝/注册表同步），"
                "解算部分见 s2b_solve_time_constant",
            },
        ),
        verdict(
            "s2b_solve_time_constant",
            solve_ratio < 2.0,
            {
                "solve_seconds": [float(r.get("inc_seconds_solve", 0.0)) for r in rows],
                "ratio_G128_over_G4": float(solve_ratio),
                "recompiled_components": [int(r["recompiled_components"]) for r in rows],
            },
        ),
        verdict(
            "s2b_latency_sublinear_vs_full_rebuild",
            inc_exp < 0.7 and inc_exp < 0.5 * max(1e-9, full_exp),
            {
                "latency_exponent_incremental": float(inc_exp),
                "latency_exponent_full_rebuild": float(full_exp),
                "facts_range": [int(rows[0]["num_facts"]), int(rows[-1]["num_facts"])],
                "mount_seconds": [float(r["inc_mount_seconds"]) for r in rows],
                "note": "端到端增量延迟的 log-log 斜率（对事实数）；对照全量重编的斜率。"
                "严格 O(1) 仍是 s2b_incremental_o1_latency 那条红判据，本判据只量化"
                "「增量路径随规模的增长远慢于重编」这一可测事实",
            },
        ),
        verdict(
            "s2b_incremental_bitwise_exact_and_semilattice",
            all(float(r["mount_vs_full_max_abs_diff"]) == 0.0 for r in rows)
            and all(float(r["unmount_vs_base_max_abs_diff"]) == 0.0 for r in rows)
            and all(float(r["commute_max_abs_diff"]) == 0.0 for r in rows),
            {
                "mount_vs_full": [float(r["mount_vs_full_max_abs_diff"]) for r in rows],
                "unmount_vs_base": [float(r["unmount_vs_base_max_abs_diff"]) for r in rows],
                "commute": [float(r["commute_max_abs_diff"]) for r in rows],
            },
        ),
    ]
    return {
        "rows": rows,
        "inc_ratio": float(ratio),
        "latency_exponent_incremental": float(inc_exp),
        "latency_exponent_full_rebuild": float(full_exp),
        "checks": checks,
        "pass": all(c["pass"] for c in checks),
    }



def make_bridge_world(
    device: str, dim: int = S2_DIM, entities: int = 16, queries: int = 16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""跨领域桥接渗流压测的单大连通分量世界（$N=256$ 约束、$M\approx 512$ 原子）。

    构造（全几何、零随机）：
    * 16 实体 × 16 查询 = 256 条约束；实体维 `180+e` 取 ±64 ⇒ 个体原子只在自家实体活跃；
    * 每查询 2 颗共享原子（答案内禀维 ±32）⇒ 同查询的 16 个实体被同一颗原子连通；
    * 1 颗 **枢纽原子**（只锁领域标签维 ±64）⇒ 把 16 个查询全部连成 **1 个连通分量**，
      这正是「跨领域桥接渗流」要压的最坏情形。
    """
    tag_dim, tag_val = 0, 64.0
    centers: List[torch.Tensor] = []
    kappas: List[torch.Tensor] = []
    us: List[torch.Tensor] = []
    vs: List[torch.Tensor] = []

    def _atom(dims: Dict[int, float]) -> None:
        c = torch.zeros(dim, dtype=torch.float64)
        k = torch.zeros(dim, dtype=torch.float64)
        for d, value in dims.items():
            c[int(d)] = float(value)
            k[int(d)] = KAPPA
        centers.append(c)
        kappas.append(k)

    _atom({tag_dim: tag_val})  # 枢纽原子：处处活跃 ⇒ 全图一个连通分量
    z = torch.zeros((entities, dim), dtype=torch.int32)
    for e in range(entities):
        z[e, tag_dim] = int(tag_val)
        z[e, S2_ENT_BASE + (e % 16)] = 64 if (e % 2 == 0) else -64
    for q in range(queries):
        bus = S2_BUS + 2 * q
        for a_idx in range(2):
            _atom(
                {
                    tag_dim: tag_val,
                    bus: 64.0,
                    S2_ANS_DIMS[0]: 32.0 * (1 if a_idx == 0 else -1),
                    S2_ANS_DIMS[1]: -32.0 * (1 if a_idx == 0 else -1),
                }
            )
        for e in range(entities):
            for slot in range(2):
                _atom(
                    {
                        tag_dim: tag_val,
                        bus: 64.0,
                        S2_ENT_BASE + (e % 16): float(z[e, S2_ENT_BASE + (e % 16)].item()),
                        S2_ANS_DIMS[2 + slot]: 32.0,
                    }
                )
            u = torch.zeros(dim, dtype=torch.int32)
            u[:] = z[e]
            u[bus] = u[bus] + 64
            us.append(u.to(torch.int8))
            b = bits_of(f"s2c:{q}:{e}", 4)
            v = torch.zeros(dim, dtype=torch.float64)
            v[(q * 7 + e) % dim] = 96.0 * sign_of(b[0])
            v[(q * 11 + e + 3) % dim] = -96.0 * sign_of(b[1])
            vs.append(v)
    layer = build_layer_from_rows(
        torch.stack(centers, dim=0),
        torch.stack(kappas, dim=0),
        dim=dim,
        eta=ETA,
        device=device,
    )
    return layer, torch.stack(us, dim=0), torch.stack(vs, dim=0)


def run_s2c(device: str) -> Dict[str, object]:
    r"""S2-C：单大连通分量下「纯稀疏 FISTA + 纯稀疏 CG」与全局稠密解的等价性。"""
    layer, u, v = make_bridge_world(device)
    l1 = s2_l1(int(u.shape[0]))
    dense = TwoLevelKnowledgeLedger(S2_DIM, eta=ETA, l1_group=l1, ridge=1e-5, device=device)
    dense.mount("bridge", u, v, layer)
    t0 = time.perf_counter()
    field_d, diag_d = dense.compile(debiased_refit=True, refit_ridge=1e-14)
    dense_s = time.perf_counter() - t0
    sparse = AtlasBlockLedger(
        S2_DIM,
        eta=ETA,
        l1_group=l1,
        ridge=1e-5,
        device=device,
        dense_cutoff=0,
        force_sparse_solver=True,
    )
    sparse.mount("bridge", u, v, layer)
    t0 = time.perf_counter()
    field_s, diag_s = sparse.compile(refit_ridge=1e-14)
    sparse_s = time.perf_counter() - t0
    probes = [u[i].to(torch.float64) for i in range(int(u.shape[0]))]
    dd = torch.cat([field_d.forward(p) for p in probes], dim=0)
    ds = torch.cat([field_s.forward(p) for p in probes], dim=0)
    diff = max_abs_diff(dd, ds)
    equal = bool(torch.equal(quantize_int8(dd), quantize_int8(ds)))
    comps = diag_s.get("components", [])
    worst_cg = max((float(c.get("cg_iters", 0.0)) for c in comps), default=0.0)
    worst_rel = max((float(c.get("rel_err", 0.0)) for c in comps), default=0.0)
    checks = [
        verdict(
            "s2c_sparse_cg_matches_dense",
            bool(equal) and float(worst_rel) < 1e-8 and float(diff) < 1e-6,
            {
                "int8_io_equal": bool(equal),
                "max_field_diff": float(diff),
                "sparse_rel_err": float(worst_rel),
                "dense_rel_err": float(diag_d["rel_err"]),
                "cg_iters": float(worst_cg),
            },
        )
    ]
    return {
        "num_constraints": int(u.shape[0]),
        "num_atoms": int(diag_s["num_atoms"]),
        "num_components": int(diag_s["num_components"]),
        "max_component_atoms": int(diag_s["max_component_atoms"]),
        "sparse_nnz": int(diag_s["sparse_nnz"]),
        "density": float(diag_s["density"]),
        "dense_seconds": float(dense_s),
        "sparse_seconds": float(sparse_s),
        "sparse_rel_err": float(worst_rel),
        "dense_rel_err": float(diag_d["rel_err"]),
        "cg_iters": float(worst_cg),
        "max_field_diff": float(diff),
        "int8_io_equal": bool(equal),
        "checks": checks,
        "pass": all(c["pass"] for c in checks),
    }



# ---------------------------------------------------------------------------- #
# 3. S3：高维稀疏容量相图
# ---------------------------------------------------------------------------- #
S3_KAPPA = 11.0   # 规格解析选定：2·11·sin²(π·32/256)=3.222>ln20；单次碰撞 11·0.14645=1.611<ln20
S3_AMP = 32.0


def s3_stride(d: int) -> int:
    r"""与 `d` 互素的奇数步长（槽位 → 维的确定性置换）。"""
    for s in range(int(d) - 1, 0, -1):
        if math.gcd(s, int(d)) == 1:
            return int(s)
    return 1


def s3_axes(b: int, d: int, stride: int) -> Tuple[int, int]:
    r"""行为 `b` 的两根轴：槽位 `2b`/`2b+1` 经互素步长铺到 `d` 根维上。

    $d \ge 2K$ 时映射在 `{0..2K-1}` 上单射 ⇒ **轴溢出率精确为 0**；
    $d < 2K$ 时槽位折叠 ⇒ 溢出率 > 0（这正是本相图要量化的低维碰撞天花板）。
    """
    return (2 * int(b) * int(stride)) % int(d), ((2 * int(b) + 1) * int(stride)) % int(d)


def wrap_axis(x: int) -> int:
    r"""环面 256 折叠到 `[-128, 127]`（与 int8 坐标口径一致）。"""
    return int(((int(x) + 128) % 256) - 128)


def s3_envelope_q(z: Sequence[int], center: Sequence[float], axes: Sequence[int]) -> float:
    r"""$Q_b(z)=\kappa\sum_{d}\sin^2(\pi(z_d-c_d)/256)$（纯闭式，零激活函数）。"""
    total = 0.0
    for d, c in zip(axes, center):
        total += S3_KAPPA * math.sin(math.pi * (float(z[d]) - float(c)) / MOD) ** 2
    return float(total)



def run_s3(device: str) -> Dict[str, object]:
    dims = [32, 64, 128, 256, 512]
    ks = [8, 16, 32, 64]
    entities = 16
    threshold = math.log(1.0 / ETA)  # 2.9957
    matrix: List[Dict[str, object]] = []
    atlas_ratio: Optional[float] = None
    s3_atlas_diag: Optional[Dict[str, object]] = None
    for d in dims:
        stride = s3_stride(d)
        for k in ks:
            centers: List[List[float]] = []
            axis_list: List[Tuple[int, int]] = []
            signs: List[int] = []
            for b in range(k):
                axis_list.append(s3_axes(b, d, stride))
                sb = sign_of(bits_of(f"s3:{d}:{k}:{b}", 1)[0])
                signs.append(sb)
                centers.append([S3_AMP * sb, S3_AMP * sb])
            usage: Dict[int, List[int]] = {}
            for b, ax in enumerate(axis_list):
                for dd in ax:
                    usage.setdefault(dd, []).append(b)
            overflow = sum(
                1
                for b, ax in enumerate(axis_list)
                if any(len(usage.get(dd, [])) > 1 for dd in ax)
            ) / float(k)
            member_hits = 0
            member_total = 0
            fp_hits = 0
            fp_total = 0
            zs: List[List[int]] = []
            for e in range(entities):
                raw = [0] * d
                # 每个实体只拥有 4 个行为（稀疏观测：真实实体不会同时具备全部行为）
                members = sorted({(e * 7 + j * 3 + 11) % k for j in range(4)})
                for b in members:
                    for dd in axis_list[b]:
                        raw[dd] += int(S3_AMP) * signs[b]
                z = [wrap_axis(v) for v in raw]
                zs.append(z)
                member_set = set(members)
                for b in range(k):
                    q = s3_envelope_q(z, centers[b], axis_list[b])
                    hit = q < threshold
                    if b in member_set:
                        member_total += 1
                        member_hits += int(hit)
                    else:
                        fp_total += 1
                        fp_hits += int(hit)
            matrix.append(
                {
                    "D": int(d),
                    "K": int(k),
                    "overflow_rate": float(overflow),
                    "wavepacket_recall_rate": float(member_hits) / max(1, member_total),
                    "false_positive_rate": float(fp_hits) / max(1, fp_total),
                }
            )
            if int(d) == 512 and int(k) == 32:
                cen = torch.zeros((k, d), dtype=torch.float64)
                kap = torch.zeros((k, d), dtype=torch.float64)
                for b in range(k):
                    for slot, dd in enumerate(axis_list[b]):
                        cen[b, dd] = float(centers[b][slot])
                        kap[b, dd] = S3_KAPPA
                layer = build_layer_from_rows(cen, kap, dim=d, eta=ETA, device=device)
                atlas = TorusWavepacketAtlas(
                    layer, num_bins=16, leaf_size=8, max_depth=4, device=device
                )
                stats = atlas.candidate_stats(
                    [torch.tensor(z, dtype=torch.float64) for z in zs]
                )
                atlas_ratio = float(stats["candidate_ratio"])
                # 真实 env>0 的原子数（图册的候选集必须精确覆盖它；占比下界由它决定）
                act_counts: List[int] = []
                exact_match = True
                for z in zs:
                    active = {
                        b
                        for b in range(k)
                        if s3_envelope_q(z, centers[b], axis_list[b]) < threshold
                    }
                    cand = set(atlas.query_candidates(torch.tensor(z, dtype=torch.float64)))
                    exact_match = exact_match and (cand == active)
                    act_counts.append(len(active))
                s3_atlas_diag = {
                    "mean_candidates": float(stats["mean_candidates"]),
                    "mean_active_atoms": float(sum(act_counts)) / float(len(act_counts)),
                    "active_ratio": (float(sum(act_counts)) / float(len(act_counts))) / float(k),
                    "candidates_equal_active": bool(exact_match),
                }
                # --- 裁剪可行性的闭式下界（理论，见报告 §S3） ---
                # 幅值 A 的码状原子在维 d 上可裁剪 ⇔ r(κ) < A ⇔ κ > ln(1/η)/sin²(πA/256)。
                # κ=11 时 r=(256/π)asin(sqrt(ln20/11))≈44.8 > A=32 ⇒ 该维 `torus_abs(c)=32<r`
                # 被登记为「覆盖 0 的轴」⇒ 所有行都命中 ⇒ 候选占比恒为 1（**索引没退化，是半径太松**）。
                kappa_min = math.log(1.0 / ETA) / math.sin(math.pi * S3_AMP / MOD) ** 2
                kap2 = torch.where(
                    kap > 0.0,
                    torch.full_like(kap, kappa_min * 1.05),
                    torch.zeros_like(kap),
                )
                layer2 = build_layer_from_rows(cen.clone(), kap2, dim=int(d), eta=ETA, device=device)
                atlas2 = TorusWavepacketAtlas(
                    layer2, num_bins=16, leaf_size=8, max_depth=4, device=device
                )
                stats2 = atlas2.candidate_stats(
                    [torch.tensor(z, dtype=torch.float64) for z in zs]
                )
                exact2 = True
                for z in zs:
                    active = {
                        b
                        for b in range(k)
                        if s3_envelope_q(z, centers[b], axis_list[b]) < threshold
                    }
                    cand2 = set(atlas2.query_candidates(torch.tensor(z, dtype=torch.float64)))
                    exact2 = exact2 and (cand2 == active)
                s3_atlas_diag.update(
                    {
                        "pruning_radius_at_kappa_11": float(
                            pruning_radius(S3_KAPPA, ETA)
                        ),
                        "kappa_min_for_pruning": float(kappa_min),
                        "candidate_ratio_at_kappa_min": float(stats2["candidate_ratio"]),
                        "candidates_equal_active_at_kappa_min": bool(exact2),
                        "kappa_probe_used": float(kappa_min * 1.05),
                    }
                )

    def pick(d: int, k: int) -> Dict[str, object]:
        for row in matrix:
            if int(row["D"]) == int(d) and int(row["K"]) == int(k):
                return row
        return {}

    r32 = pick(512, 32)
    r64 = pick(512, 64)
    low = pick(32, 32)
    checks = [
        verdict(
            "s3_k32_overflow_vanishes_at_d512",
            float(r32.get("overflow_rate", 1.0)) == 0.0,
            {"D": 512, "K": 32, "overflow_rate": r32.get("overflow_rate")},
        ),
        verdict(
            "s3_k32_recall_exceeds_95pct_at_d512",
            float(r32.get("wavepacket_recall_rate", 0.0)) >= 0.95,
            {
                "D": 512,
                "K": 32,
                "recall": r32.get("wavepacket_recall_rate"),
                "recall_at_d32": low.get("wavepacket_recall_rate"),
            },
        ),
        verdict(
            "s3_k32_fp_below_2pct_at_d512",
            float(r32.get("false_positive_rate", 1.0)) <= 0.02,
            {
                "D": 512,
                "K": 32,
                "fp": r32.get("false_positive_rate"),
                "fp_at_d32": low.get("false_positive_rate"),
            },
        ),
        verdict(
            "s3_k64_strong_at_d512",
            float(r64.get("wavepacket_recall_rate", 0.0)) >= 0.88
            and float(r64.get("false_positive_rate", 1.0)) <= 0.05,
            {
                "D": 512,
                "K": 64,
                "recall": r64.get("wavepacket_recall_rate"),
                "fp": r64.get("false_positive_rate"),
            },
        ),
        verdict(
            "s3_atlas_candidate_ratio_lt_5pct",
            atlas_ratio is not None and float(atlas_ratio) < 0.05,
            {"D": 512, "K": 32, "atlas_candidate_ratio": atlas_ratio, **(s3_atlas_diag or {})},
        ),
        verdict(
            # 律 E-2 的可检验预测：把 κ 抬到下界之上，候选集应**恰好等于**真激活集
            "s3_kappa_above_lower_bound_restores_selectivity",
            bool((s3_atlas_diag or {}).get("candidates_equal_active_at_kappa_min"))
            and float((s3_atlas_diag or {}).get("candidate_ratio_at_kappa_min", 1.0))
            <= float((s3_atlas_diag or {}).get("active_ratio", 0.0)) + 1e-9,
            {
                "kappa_probe_used": (s3_atlas_diag or {}).get("kappa_probe_used"),
                "kappa_min_for_pruning": (s3_atlas_diag or {}).get("kappa_min_for_pruning"),
                "candidate_ratio_at_kappa_min": (s3_atlas_diag or {}).get("candidate_ratio_at_kappa_min"),
                "active_ratio": (s3_atlas_diag or {}).get("active_ratio"),
                "candidates_equal_active_at_kappa_min": (s3_atlas_diag or {}).get(
                    "candidates_equal_active_at_kappa_min"
                ),
                "pruning_radius_at_kappa_11": (s3_atlas_diag or {}).get(
                    "pruning_radius_at_kappa_11"
                ),
                "note": "κ=11 时半径 44.7>幅值 32 ⇒ 候选=全体（零假阴性但无选择性）；"
                "κ>20.456 后候选集与真激活集逐行相同",
            },
        ),
    ]
    return {
        "matrix": matrix,
        "atlas_candidate_ratio": atlas_ratio,
        "kappa": S3_KAPPA,
        "amplitude": S3_AMP,
        "checks": checks,
        "pass": all(c["pass"] for c in checks),
    }



# ---------------------------------------------------------------------------- #
# 4. S4：无侵入回接 M1-1（54 事实 / ~438 候选原子）
# ---------------------------------------------------------------------------- #
def run_s4(device: str) -> Dict[str, object]:
    r"""S4：把 `TorusWavepacketAtlas` + `AtlasBlockLedger` 接到 M1-1 的真实世界流形。

    只**读取** `probe_v23_delta.bio_facts` 与 `penrose_v2.v23_m1_ops` 的公开方法
    （`initial_coords` / `build_candidate_layer` / `observations`），不修改任何封档文件。
    M1-1 Round 0 的真实规模：54 条训练事实、~438 颗候选原子、$D=64$。
    """
    from probe_v23_delta import answers_by_query, bio_facts
    from penrose_v2.v23_m1_ops import SelfOrganizingWorldManifold, UnifiedWorldCodec

    facts = bio_facts()
    answers = answers_by_query(list(facts))
    codec = UnifiedWorldCodec(device=device)
    manifold = SelfOrganizingWorldManifold(codec=codec, device=device)
    coords = manifold.initial_coords(facts)
    t0 = time.perf_counter()
    atoms = manifold.build_candidate_layer(facts, coords)
    atoms_s = time.perf_counter() - t0
    u, v = manifold.observations(facts, coords)
    dense = TwoLevelKnowledgeLedger(
        manifold.dim,
        num_oblique=manifold.num_oblique,
        eta=manifold.eta,
        l1_group=manifold.l1_group,
        ridge=1e-5,
        device=device,
    )
    dense.mount("world", u, v, atoms)
    t0 = time.perf_counter()
    field_d, diag_d = dense.compile(debiased_refit=True, refit_ridge=manifold.refit_ridge)
    dense_s = time.perf_counter() - t0
    atlas_ledger = AtlasBlockLedger(
        manifold.dim,
        num_oblique=manifold.num_oblique,
        eta=manifold.eta,
        l1_group=manifold.l1_group,
        ridge=1e-5,
        device=device,
        dense_cutoff=128,
    )
    atlas_ledger.mount("world", u, v, atoms)
    t0 = time.perf_counter()
    field_a, diag_a = atlas_ledger.compile(refit_ridge=manifold.refit_ridge)
    atlas_s = time.perf_counter() - t0
    # 自治口径（每分量独立世界）的补充测量：这才是增量编译实际使用的口径
    self_ledger = AtlasBlockLedger(
        manifold.dim,
        num_oblique=manifold.num_oblique,
        eta=manifold.eta,
        l1_group=manifold.l1_group,
        ridge=1e-5,
        device=device,
        dense_cutoff=128,
        self_contained=True,
    )
    self_ledger.mount("world", u, v, atoms)
    t0 = time.perf_counter()
    field_self, diag_self = self_ledger.compile(refit_ridge=manifold.refit_ridge)
    self_s = time.perf_counter() - t0
    # --- A/B：把问题变良定（强 ridge）后，分治与全局是否逐字一致（律 E-3 的可检验预测） ---
    dense_r = TwoLevelKnowledgeLedger(
        manifold.dim,
        num_oblique=manifold.num_oblique,
        eta=manifold.eta,
        l1_group=manifold.l1_group,
        ridge=1e-2,
        device=device,
    )
    dense_r.mount("world", u, v, atoms)
    field_dr, diag_dr = dense_r.compile(debiased_refit=True, refit_ridge=manifold.refit_ridge)
    atlas_r = AtlasBlockLedger(
        manifold.dim,
        num_oblique=manifold.num_oblique,
        eta=manifold.eta,
        l1_group=manifold.l1_group,
        ridge=1e-2,
        device=device,
        dense_cutoff=128,
    )
    atlas_r.mount("world", u, v, atoms)
    field_ar, diag_ar = atlas_r.compile(refit_ridge=manifold.refit_ridge)
    ab_diff = 0.0
    ab_int8_same = 0
    for (entity, query) in [(e, q) for (e, q, _y) in facts] + [
        ("狗", "饮食"),
        ("猫头鹰", "运动"),
    ]:
        h = torus_add(
            coords[entity].to(torch.int8).to(device),
            codec.query_pulse_int(query).to(device),
        )
        d_d = field_dr.forward(h).reshape(-1)
        d_a = field_ar.forward(h).reshape(-1)
        ab_diff = max(ab_diff, max_abs_diff(d_d, d_a))
        ab_int8_same += int(
            bool(torch.equal(d_d.round().to(torch.int8), d_a.round().to(torch.int8)))
        )
    # 60 条查询：54 训练 + 2 留出 + 4 交叉属性
    held_out = [("狗", "饮食"), ("猫头鹰", "运动")]
    cross = [("猫", "运动"), ("猫头鹰", "饮食"), ("鱼", "饮食"), ("鲨", "饮食")]
    pairs = [(e, q) for (e, q, _y) in facts] + held_out + cross
    agree = 0
    per_pair: List[Dict[str, object]] = []
    worst_diff = 0.0
    worst_atlas_err = 0.0
    atlas_obj = TorusWavepacketAtlas(
        field_a, num_bins=16, leaf_size=16, max_depth=6, device=device
    )
    for (entity, query) in pairs:
        h = torus_add(
            coords[entity].to(torch.int8).to(device),
            codec.query_pulse_int(query).to(device),
        )
        delta_d = field_d.forward(h).reshape(-1)
        delta_a = field_a.forward(h).reshape(-1)
        delta_fast = atlas_obj.forward(h).reshape(-1)
        cand = tuple(answers.get(query, ()))
        rec_d = codec.decode_answer(delta_d, query, cand)
        rec_a = codec.decode_answer(delta_a, query, cand)
        same = str(rec_d["decoded"]) == str(rec_a["decoded"])
        agree += int(same)
        worst_diff = max(worst_diff, max_abs_diff(delta_d, delta_a))
        worst_atlas_err = max(worst_atlas_err, max_abs_diff(delta_d, delta_fast))
        if not same or (entity, query) in held_out:
            per_pair.append(
                {
                    "entity": entity,
                    "query": query,
                    "dense": rec_d["decoded"],
                    "atlas": rec_a["decoded"],
                    "same": bool(same),
                }
            )
    checks = [
        verdict(
            "s4_m1_auto_splits_into_disjoint_charts",
            int(diag_a["num_components"]) >= 7,
            {
                "num_components": int(diag_a["num_components"]),
                "max_component_atoms": int(diag_a["max_component_atoms"]),
            },
        ),
        verdict(
            "s4_m1_compile_matches_dense",
            float(worst_diff) < 1e-9 and agree == len(pairs),
            {
                "max_field_diff": float(worst_diff),
                "predictions_agree": f"{agree}/{len(pairs)}",
                "held_out": [x for x in per_pair if (x["entity"], x["query"]) in held_out],
            },
        ),
        verdict(
            "s4_m1_compile_speedup_gt_2x",
            dense_s / max(1e-12, atlas_s) > 2.0,
            {
                "dense_seconds": float(dense_s),
                "atlas_seconds": float(atlas_s),
                "speedup": float(dense_s / max(1e-12, atlas_s)),
            },
        ),
        verdict(
            "s4_m1_atlas_inference_exact",
            float(worst_atlas_err) < 1e-12,
            {"max_abs_diff": float(worst_atlas_err)},
        ),
        verdict(
            "s4_wellposed_ab_matches_dense",
            float(ab_diff) < 1e-9 and ab_int8_same == len(facts) + 2,
            {
                "ridge": 1e-2,
                "note": "律 E-3 的可检验预测：把 M1-1 变良定（强 ridge）后分治应与全局逐字一致",
                "max_field_diff": float(ab_diff),
                "int8_equal": f"{ab_int8_same}/{len(facts) + 2}",
                "rel_err_dense": float(diag_dr["rel_err"]),
                "rel_err_atlas": float(diag_ar["rel_err"]),
                "alive_dense": int(sum(1 for x in diag_dr["alive"] if x)),
                "alive_atlas": int(sum(1 for x in diag_ar["alive"] if x)),
            },
        ),
    ]
    return {
        "num_facts": len(facts),
        "num_atoms_candidates": int(atoms.num_packets),
        "num_atoms_compiled": int(diag_a["num_atoms"]),
        "num_alive": int(sum(1 for x in diag_a["alive"] if x)),
        "num_alive_dense": int(sum(1 for x in diag_d["alive"] if x)),
        "num_components": int(diag_a["num_components"]),
        "max_component_atoms": int(diag_a["max_component_atoms"]),
        "sparse_nnz": int(diag_a["sparse_nnz"]),
        "density": float(diag_a["density"]),
        "atom_build_seconds": float(atoms_s),
        "dense_seconds": float(dense_s),
        "atlas_seconds": float(atlas_s),
        "speedup": float(dense_s / max(1e-12, atlas_s)),
        "dense_rel_err": float(diag_d["rel_err"]),
        "atlas_rel_err": float(diag_a["rel_err"]),
        "max_field_diff": float(worst_diff),
        "atlas_max_abs_diff": float(worst_atlas_err),
        "predictions_agree": f"{agree}/{len(pairs)}",
        "queries": per_pair,
        "components": diag_a.get("components", []),
        "dense_iters": float(diag_d.get("iters", 0.0) or 0.0),
        "atlas_iters_max": max(
            [float(c.get("iters", 0.0) or 0.0) for c in diag_a.get("components", [])] or [0.0]
        ),
        "self_contained_seconds": float(self_s),
        "rel_err_atlas_self": float(diag_self["rel_err"]),
        "num_alive_self": int(sum(1 for x in diag_self["alive"] if x)),
        "atlas_speedup_vs_dense": float(dense_s / max(1e-12, atlas_s)),
        "ab_wellposed_ridge": 1e-2,
        "ab_wellposed_max_field_diff": float(ab_diff),
        "ab_wellposed_int8_equal": f"{ab_int8_same}/{len(facts) + 2}",
        "ab_wellposed_rel_err_dense": float(diag_dr["rel_err"]),
        "ab_wellposed_rel_err_atlas": float(diag_ar["rel_err"]),
        "ab_wellposed_alive_dense": int(sum(1 for x in diag_dr["alive"] if x)),
        "ab_wellposed_alive_atlas": int(sum(1 for x in diag_ar["alive"] if x)),
        "checks": checks,
        "pass": all(c["pass"] for c in checks),
    }




# ---------------------------------------------------------------------------- #
# 5. 报告渲染
# ---------------------------------------------------------------------------- #
def _fmt(value: object) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        if value == float("inf"):
            return "inf"
        if abs(value) != 0.0 and (abs(value) < 1e-4 or abs(value) >= 1e5):
            return f"{value:.4e}"
        return f"{value:.6g}"
    return str(value)


def _render_markdown(report: Dict[str, object], path: str) -> None:
    meta = report.get("_meta", {})
    lines: List[str] = [
        "# Penrose v2.3-epsilon（缺口 3：可扩展性）实验报告",
        "",
        f"* device=`{meta.get('device')}`　wall={_fmt(meta.get('wall_seconds'))} s　"
        f"gate_rc=`{report.get('gate_rc')}`",
        "",
    ]
    s1 = report.get("s1", {})
    if isinstance(s1, dict) and s1.get("rows"):
        lines += [
            "## S1 前向推理亚线性复杂度（D=128，100 条确定性探针）",
            "",
            "| M | 建层 s | 建图 s | 暴力 ms/q | 图册 ms/q | 加速 | 平均候选 | 候选占比 | max_abs_diff |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in s1["rows"]:  # type: ignore[union-attr]
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    _fmt(row["M"]),
                    _fmt(row["build_seconds"]),
                    _fmt(row["index_seconds"]),
                    _fmt(row["dense_ms_per_query"]),
                    _fmt(row["atlas_ms_per_query"]),
                    _fmt(row["speedup"]),
                    _fmt(row["mean_candidates"]),
                    _fmt(row["candidate_ratio"]),
                    _fmt(row["max_abs_diff"]),
                )
            )
        d256 = s1.get("d256") or {}
        lines += [
            "",
            "* log-log 斜率（M≥256）：`alpha_dense = {}`、`alpha_atlas = {}`、"
            "`alpha_candidates = {}`；D=256/M=4096 单点：max_abs_diff `{}`、"
            "候选占比 `{}`、加速 `{}`×".format(
                _fmt(s1.get("alpha_dense")),
                _fmt(s1.get("alpha_atlas")),
                _fmt(s1.get("alpha_candidates")),
                _fmt(d256.get("max_abs_diff")),  # type: ignore[union-attr]
                _fmt(d256.get("candidate_ratio")),  # type: ignore[union-attr]
                _fmt(d256.get("speedup")),  # type: ignore[union-attr]
            ),
            "",
        ]
    s2a = report.get("s2a", {})
    if isinstance(s2a, dict) and s2a.get("rows"):
        lines += [
            "## S2-A 多领域分治编译扩展曲线（D=256）",
            "",
            "| G | 事实 | 原子 | 图册 s | 分量 | 最大分量原子 | nnz | 密度 | 平均候选 | 图册 rel_err | 稠密 s | 加速 | max_field_diff | int8 相等 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in s2a["rows"]:  # type: ignore[union-attr]
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    _fmt(row["G"]),
                    _fmt(row["num_facts"]),
                    _fmt(row["num_atoms"]),
                    _fmt(row["atlas_seconds"]),
                    _fmt(row["num_components"]),
                    _fmt(row["max_component_atoms"]),
                    _fmt(row["sparse_nnz"]),
                    _fmt(row["density"]),
                    _fmt(row.get("mean_candidates")),
                    _fmt(row["atlas_rel_err"]),
                    _fmt(row.get("dense_seconds", "—")),
                    _fmt(row.get("compile_speedup", "—")),
                    _fmt(row.get("max_field_diff", "—")),
                    _fmt(row.get("int8_io_equal", "—")),
                )
            )
        lines += [
            "",
            "* 编译斜率：`alpha_atlas = {}`、`alpha_dense = {}`；l1 阈值按 M1 的每约束收缩量"
            "标定 `λ = 0.05 × 54 / N`（见口径说明）".format(
                _fmt(s2a.get("alpha_atlas_compile")), _fmt(s2a.get("alpha_dense_compile"))
            ),
            "",
        ]
    s2b = report.get("s2b", {})
    if isinstance(s2b, dict) and s2b.get("rows"):
        _brow = list(s2b["rows"])  # type: ignore[arg-type]
        _last = _brow[-1] if _brow else {}
        lines += [
            "## S2-B 版本增量 O(1)（挂/卸 1 个模块）",
            "",
            "| G | 事实 | 原子 | 分量 | 全量 s | 增量挂载 s | 增量卸载 s | 重编分量 | 缓存命中 | 关联 s | 解算 s | 挂载 vs 全量 | 卸载 vs 基线 | 交换律 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in s2b["rows"]:  # type: ignore[union-attr]
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    _fmt(row["G"]),
                    _fmt(row["num_facts"]),
                    _fmt(row["num_atoms"]),
                    _fmt(row["num_components"]),
                    _fmt(row["base_seconds"]),
                    _fmt(row["inc_mount_seconds"]),
                    _fmt(row["inc_unmount_seconds"]),
                    _fmt(row["recompiled_components"]),
                    _fmt(row["cache_hits"]),
                    _fmt(round(float(row.get("inc_seconds_incidence", 0.0)), 4)),
                    _fmt(round(float(row.get("inc_seconds_solve", 0.0)), 4)),
                    _fmt(row["mount_vs_full_max_abs_diff"]),
                    _fmt(row["unmount_vs_base_max_abs_diff"]),
                    _fmt(row["commute_max_abs_diff"]),
                )
            )
        lines += [
            "",
            "* 增量耗时比 `G=128 / G=4` = `{}`×（含载体重建；解算列才是 $O(1)$ 主张）".format(
                _fmt(s2b.get("inc_ratio"))
            ),
            "* 端到端延迟的 log-log 斜率（对事实数）：增量 `{}`、全量重编 `{}` "
            "⇒ 增量路径随规模的增长远慢于重编（严格 $O(1)$ 仍是上面那条红判据）".format(
                _fmt(s2b.get("latency_exponent_incremental")),
                _fmt(s2b.get("latency_exponent_full_rebuild")),
            ),
            "* 逐阶段耗时（最大档 `G={}`）：注册表 `{} s`、关联图 `{} s`、解算 `{} s`、"
            "散射/归零 `{} s`、finalize `{} s` —— 解算与散射都与 $G$ 无关，"
            "残余增长只来自 Python 层的 $O(N)$ 表重建".format(
                _fmt(int(_last.get("G", -1))),
                _fmt(round(float(_last.get("inc_seconds_registry", 0.0)), 4)),
                _fmt(round(float(_last.get("inc_seconds_incidence", 0.0)), 4)),
                _fmt(round(float(_last.get("inc_seconds_solve", 0.0)), 4)),
                _fmt(round(float(_last.get("inc_seconds_scatter", 0.0)), 4)),
                _fmt(round(float(_last.get("inc_seconds_finalize", 0.0)), 4)),
            ),
            "",
        ]
    s2c = report.get("s2c", {})
    if isinstance(s2c, dict) and s2c.get("num_constraints"):
        lines += [
            "## S2-C 跨领域桥接渗流（单大连通分量：纯稀疏 FISTA + 稀疏 CG）",
            "",
            "| 约束 | 原子 | 分量 | 最大分量原子 | nnz | 密度 | 稠密 s | 稀疏 s | 稀疏 rel_err | dense rel_err | CG 迭代 | max_field_diff | int8 相等 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                _fmt(s2c.get("num_constraints")),
                _fmt(s2c.get("num_atoms")),
                _fmt(s2c.get("num_components")),
                _fmt(s2c.get("max_component_atoms")),
                _fmt(s2c.get("sparse_nnz")),
                _fmt(s2c.get("density")),
                _fmt(s2c.get("dense_seconds")),
                _fmt(s2c.get("sparse_seconds")),
                _fmt(s2c.get("sparse_rel_err")),
                _fmt(s2c.get("dense_rel_err")),
                _fmt(s2c.get("cg_iters")),
                _fmt(s2c.get("max_field_diff")),
                _fmt(s2c.get("int8_io_equal")),
            ),
            "",
        ]

    s3 = report.get("s3", {})
    if isinstance(s3, dict) and s3.get("matrix"):
        lines += [
            "## S3 高维稀疏容量相图（κ=11.0、幅值 ±32、每档 16 实体）",
            "",
            "| D \\ K | K=8 | K=16 | K=32 | K=64 |",
            "| --- | --- | --- | --- | --- |",
        ]
        mat = s3["matrix"]
        for d in (32, 64, 128, 256, 512):
            cells = []
            for k in (8, 16, 32, 64):
                row = next(
                    (r for r in mat if int(r["D"]) == d and int(r["K"]) == k), {}  # type: ignore[union-attr]
                )
                cells.append(
                    "溢出 {} / 召回 {} / FP {}".format(
                        _fmt(row.get("overflow_rate", "—")),
                        _fmt(row.get("wavepacket_recall_rate", "—")),
                        _fmt(row.get("false_positive_rate", "—")),
                    )
                )
            lines.append("| **" + str(d) + "** | " + " | ".join(cells) + " |")
        diag3 = {}
        for c in s3.get("checks", []) or []:
            if str(c.get("name")) == "s3_atlas_candidate_ratio_lt_5pct":
                diag3 = dict(c.get("detail") or {})
        lines += [
            "",
            "* 图册在 `D=512, K=32` 上的平均候选占比：`{}`（真激活原子占比 `{}`）".format(
                _fmt(s3.get("atlas_candidate_ratio")), _fmt(diag3.get("active_ratio", "—"))
            ),
            "* **律 E-2 实测对照**：κ=11 的裁剪半径 `{}` > 幅值 32 ⇒ 候选=全体（零假阴性但无选择性）；"
            "把 κ 抬到下界 `{}` 之上（用 `{}`）后，候选集与真激活集**逐行完全相同**"
            "（`candidates_equal_active = {}`），候选占比 `{}` = 真激活占比 ⇒ **选择性完全由半径决定**".format(
                _fmt(diag3.get("pruning_radius_at_kappa_11", "—")),
                _fmt(diag3.get("kappa_min_for_pruning", "—")),
                _fmt(diag3.get("kappa_probe_used", "—")),
                _fmt(diag3.get("candidates_equal_active_at_kappa_min", "—")),
                _fmt(diag3.get("candidate_ratio_at_kappa_min", "—")),
            ),
            "",
        ]
    s4 = report.get("s4", {})
    if isinstance(s4, dict) and s4.get("num_facts"):
        lines += [
            "## S4 无侵入回接 M1-1（54 事实 / 真实波包层）",
            "",
            "| 事实 | 候选原子 | 编译原子 | 存活 | 分量 | 最大分量原子 | nnz | 密度 | 稠密 s | 图册 s | 加速 | 稠密 rel_err | 图册 rel_err | 查询一致 | max_field_diff | 图册推理 max_abs_diff |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                _fmt(s4.get("num_facts")),
                _fmt(s4.get("num_atoms_candidates")),
                _fmt(s4.get("num_atoms_compiled")),
                _fmt(s4.get("num_alive")),
                _fmt(s4.get("num_components")),
                _fmt(s4.get("max_component_atoms")),
                _fmt(s4.get("sparse_nnz")),
                _fmt(s4.get("density")),
                _fmt(s4.get("dense_seconds")),
                _fmt(s4.get("atlas_seconds")),
                _fmt(s4.get("speedup")),
                _fmt(s4.get("dense_rel_err")),
                _fmt(s4.get("atlas_rel_err")),
                _fmt(s4.get("predictions_agree")),
                _fmt(s4.get("max_field_diff")),
                _fmt(s4.get("atlas_max_abs_diff")),
            ),
            "",
            "* 自治口径（每分量独立世界，增量编译实际使用的口径）：`rel_err = {}` / 存活 `{}` / 耗时 `{} s`"
            "；全局等价口径 `rel_err = {}`、稠密 `rel_err = {}`（54 约束 vs ~300 存活原子的 2·64 列 ⇒ "
            "**欠定**，两口径的活跃集不可数值判定，见 §S4 说明）".format(
                _fmt(s4.get("rel_err_atlas_self")),
                _fmt(s4.get("num_alive_self")),
                _fmt(s4.get("self_contained_seconds")),
                _fmt(s4.get("atlas_rel_err")),
                _fmt(s4.get("dense_rel_err")),
            ),
            "",
            "* **A/B（律 E-3 的可检验预测）**：把同一个 M1-1 世界变良定（`ridge = {}`）后重跑两条路径 ⇒ "
            "`max_field_diff = {}`、int8 逐点相等 `{}`、`rel_err` 稠密 `{}` / 图册 `{}`、存活 {} / {}".format(
                _fmt(s4.get("ab_wellposed_ridge")),
                _fmt(s4.get("ab_wellposed_max_field_diff")),
                _fmt(s4.get("ab_wellposed_int8_equal")),
                _fmt(s4.get("ab_wellposed_rel_err_dense")),
                _fmt(s4.get("ab_wellposed_rel_err_atlas")),
                _fmt(s4.get("ab_wellposed_alive_dense", "—")),
                _fmt(s4.get("ab_wellposed_alive_atlas", "—")),
            ),
            "",
        ]
        qs = s4.get("queries") or []
        if qs:
            lines += [
                "* 留出/不一致查询："
                + "；".join(
                    "`{}·{}` 稠密={} / 图册={}（same={}）".format(
                        q["entity"], q["query"], q["dense"], q["atlas"], _fmt(q["same"])
                    )
                    for q in qs  # type: ignore[union-attr]
                ),
                "",
            ]

    lines += ["## 判据汇总", "", "| 组 | 判据 | 结果 |", "| --- | --- | --- |"]
    total = 0
    passed = 0
    for group in ("s1", "s2a", "s2b", "s2c", "s3", "s4"):
        block = report.get(group, {})
        if not isinstance(block, dict):
            continue
        for check in block.get("checks", []) or []:  # type: ignore[union-attr]
            total += 1
            passed += int(bool(check["pass"]))
            lines.append(
                "| `{}` | `{}` | {} |".format(
                    group, check["name"], "**True**" if check["pass"] else "**False**"
                )
            )
    lines += [
        "",
        "**合计 {}/{} 判据通过**（`gate_rc = {}`）。".format(
            passed, total, report.get("gate_rc")
        ),
        "",
        "### 口径说明（诚实标注）",
        "",
        "1. S2 的 `l1_group` 按 M1 的「每约束收缩量」标定 `λ = 0.05 × 54 / N`："
        "`solve_group_lasso_fista` 的数据项按**全局** `N` 归一化而阈值 λ 是绝对值，"
        "世界从 N=54 扩到 N=4096 时有效收缩被放大 75×，所有原子会精确凋亡（实测 `rel_err = 1.0`）。",
        "2. S2 的 Post-LASSO 重解 ridge 取 `1e-14`（M1 的 `1e-12` 在 N=4096 的等价系统里对应"
        "`N·ρ ≈ 4.1e-9` 的残差地板，与 `< 1e-9` 判据同量级）；两者都是求解器数值装置，非模型参数。",
        "3. S1 同时列出 `alpha_atlas` 与 `alpha_candidates`：每查询耗时 = Python 固定开销 + 候选数×D，"
        "`alpha_candidates < 1` 才是索引亚线性的直接证据。",
        "4. S2-B 的 `self_contained=True`（每分量自治世界，ρ/λ 绝对）：只有这个口径才能让"
        "「插入一个模块后未触及分量的解严格不变」——全局等价口径的分量等价目标里正则是 `ρN/N_c`、"
        "`λN/N_c`，**随全局 N 变化**，故全局逐 bit 一致与 O(1) 增量在数学上互斥（详见 §理论）。",
        "5. S2-B 的**解算**严格 $O(1)$（`s2b_solve_time_constant`：每次都只重编被新模块触及的 8 个分量，"
        "其余分量全部缓存命中，解算耗时与 $G$ 无关）；但端到端 `compile()` 仍是 $O(N+M)$ —— "
        "载体重建包括权重张量 $O(MD)$、`ref_u/ref_v` $O(ND)$、注册表同步 $O(M)$、以及把缓存分量"
        "散射回整层 $O(MD)$。因此 `s2b_incremental_o1_latency` 如实按实测判定（增量仍远快于全量重编，"
        "但比值随 $G$ 增长）。把缓存做成「按分量惰性视图」而非整层物化才可能真 $O(1)$，属下一轮工作。",
        "6. S4 的红判据根因是**问题条件数**：M1-1 Round 0 是 **54 约束 × (2×300) 列** 的严重欠定系统，"
        "Group-L1 的**活跃集不可数值判定**（FISTA 在每个分量上都跑满 800 步上限）。稠密解 317 活、"
        "图册分量解 300 活 ⇒ `rel_err` 0.136 vs 0.354、场差 2.8e-5（60/60 预测仍完全一致）。"
        "同一实现把该世界变良定（`ridge = 1e-2` 的 A/B 行）后分治与全局逐字一致 ⇒ 「分治逐字等价」"
        "当且仅当每分量良定（约束数 >= 活跃自由度）时成立，这是问题的性质而非索引/分治的错误。",
        "",
        "### 理论：为什么「O(1) 版本增量」与「全局稠密逐 bit 一致」互斥",
        "",
        "全局 Group-L1 目标 $\\frac{1}{2N}\\|\\Phi W-V\\|^2+\\frac{\\rho}{2}\\|W\\|^2+\\lambda\\sum_m\\|W_m\\|$ "
        "在稀疏关联图的分量上**可分**：第 $c$ 个分量的等价目标是 "
        "$\\frac{1}{2N}\\|\\Phi_cW_c-V_c\\|^2+\\frac{\\rho}{2}\\|W_c\\|^2+\\lambda\\sum_{m\\in c}\\|W_{c,m}\\|$，"
        "把它乘以 $N/N_c$ 才得到「按本分量行数归一化」的求解器形式，其中正则系数是 "
        "$\\rho N/N_c$、$\\lambda N/N_c$。$N$ 一旦增长（挂一个新模块），**每个**分量的正则系数都会变 "
        "$\\Rightarrow$ 任何保持全局等价性的分治编译都必须重解所有分量，$O(1)$ 增量不可能。",
        "",
        "反过来，把每个分量视为**自治世界**（正则取绝对 $\\rho,\\lambda$，与其它分量无关）⇒ "
        "未触及分量的等价目标逐字不变 ⇒ 缓存严格命中、增量严格 $O(1)$，但结果只在「单分量 / 所有分量同规模」时"
        "与全局稠密解一致。本报告的 S2-A/S2-C 用全局等价口径（验证等价性），S2-B 用自治口径（验证 $O(1)$）。",
        "",
        "### 理论：候选裁剪的可行性下界（S3）",
        "",
        "码状原子幅值 $A$ 时，单维裁剪半径 $r(\\kappa)=\\frac{256}{\\pi}\\arcsin\\sqrt{\\ln(1/\\eta)/\\kappa}$ "
        "必须 $<A$ 才能把「$h_d=0$ 的行」挡在该维之外："
        "$\\kappa>\\ln(1/\\eta)/\\sin^2(\\pi A/256)$。$A=32,\\eta=0.05$ 时下界为 "
        "$\\ln 20/\\sin^2(\\pi/8)=%.2f$；S3 用的 $\\kappa=11$ 给出 $r\\approx%.1f>32$ "
        "⇒ 该维被判为「覆盖 0 的轴」，候选占比恒为 $1$。此时候选集是真激活集的**严格超集**"
        "（零假阴性，但没有选择性）；把 $\\kappa$ 提到下界之上后，候选集与真激活集**逐行完全相同**"
        "（见上表「律 E-2 实测对照」行）⇒ 退化的是半径，不是索引。"
        % (
            math.log(1.0 / ETA) / math.sin(math.pi * 32 / MOD) ** 2,
            pruning_radius(11.0, ETA),
        ),
        "",
        "```powershell",
        "$PY = 'E:\\miniconda\\envs\\NNpython\\python.exe'",
        "& $PY probe_v23_epsilon.py --device cpu --out-dir workspace\\experiment_log\\v23_epsilon",
        "& $PY audit_integrity_gate.py",
        "```",
        "",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


_RUNNERS = (
    ("s1", run_s1),
    ("s2a", run_s2a),
    ("s2b", run_s2b),
    ("s2c", run_s2c),
    ("s3", run_s3),
    ("s4", run_s4),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Penrose v2.3-epsilon（可扩展性）验证驱动")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join("workspace", "experiment_log", "v23_epsilon"),
    )
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=("all", "s1", "s2a", "s2b", "s2c", "s3", "s4"),
    )
    parser.add_argument(
        "--render-from",
        type=str,
        default="",
        help="只从既有 report.json 重新渲染 report.md（不重跑任何实验，零计算）",
    )
    args = parser.parse_args()
    if str(args.render_from):
        with open(str(args.render_from), "r", encoding="utf-8") as handle:
            cached = json.load(handle)
        os.makedirs(str(args.out_dir), exist_ok=True)
        _render_markdown(cached, os.path.join(str(args.out_dir), "report.md"))
        print(f"[render-only] {os.path.join(str(args.out_dir), 'report.md')}", flush=True)
        return 0
    started = time.time()
    report: Dict[str, object] = {"_meta": {"device": str(args.device), "only": str(args.only)}}
    for name, runner in _RUNNERS:
        if args.only not in ("all", name):
            continue
        print(f"[{name}] running ...", flush=True)
        try:
            report[name] = runner(str(args.device))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            report[name] = {"error": traceback.format_exc()}
        block = report[name]
        mark = "PASS" if isinstance(block, dict) and bool(block.get("pass")) else "OPEN"
        print(f"  [{name}] {mark}", flush=True)
    report["_meta"]["wall_seconds"] = round(time.time() - started, 3)  # type: ignore[index]
    print("[gate] audit_integrity_gate.run_all_checks() ...", flush=True)
    import audit_integrity_gate

    gate_rc = int(audit_integrity_gate.run_all_checks())
    report["gate_rc"] = gate_rc
    out_dir = str(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
    _render_markdown(report, os.path.join(out_dir, "report.md"))
    print(f"[write] {os.path.join(out_dir, 'report.md')}", flush=True)
    print(f"[write] {os.path.join(out_dir, 'report.json')}", flush=True)
    return 0 if gate_rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

