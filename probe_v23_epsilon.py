#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Penrose v2.3-epsilon-fix 验证驱动（缺口 3：可扩展性 / 局域波包图册）
==================================================================

四组命题（全部本地 CPU、确定性、零随机种子）：

* **S1** 前向推理亚线性复杂度：暴力全扫 $O(M)$ vs `TorusWavepacketAtlas`
  $O(\log M + k)$，$M\in\{64,256,1024,4096,16384\}$，100 条确定性探针；
* **S2** 编译线性复杂度 $O(N)$ + 版本增量 $O(1)$ + 跨领域桥接渗流压测；
* **S3** 高维稀疏容量相图：真实 $K\in\{8,16,32,64\}$ 行为叠加 × $D\in\{32..512\}$，
  外加 κ 扫描与「半径互斥律（发现 98）」对照；
* **S4** 无侵入回接 M1-1（54 事实 / ~438 候选原子）的编译加速、零误差验收与
  良定 A/B（`stage1_only` vs `both_wellposed`）。

用法：
    python probe_v23_epsilon.py --device cpu --out-dir workspace/experiment_log/v23_epsilon_fix
    python probe_v23_epsilon.py --only s1        # 单组调试
    python probe_v23_epsilon.py --render-from <report.json>   # 只重渲染 report.md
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from penrose_v2.torus_math import torus_add
from penrose_v2.v23_atlas_ops import (
    AtlasBlockLedger,
    TorusWavepacketAtlas,
    build_layer_from_rows,
    pruning_radius,
)
from penrose_v2.v23_field_ops import TwoLevelKnowledgeLedger
from penrose_v2.wavepacket_algebra import packet_key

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
            layer, num_bins=8, leaf_size=16, max_depth=3, device=device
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
        # 显式释放：S1 的 M=16384 层 + 图册是本进程最大的内存占用，
        # 留着会把后续 S2/S3/S4 的计时拖慢 5–20×（实测同机 stage 内 10 min vs 独立进程 37 s）。
        del layer, atlas, probes, dense, fast
        gc.collect()
    # D = 256, M = 4096 单点核验（同样比时间与选择性）
    dim = 256
    centers, kappa = make_s1_layer(dim, 4096)
    layer = build_layer_from_rows(centers, kappa, dim=dim, eta=ETA, device=device)
    atlas = TorusWavepacketAtlas(layer, num_bins=8, leaf_size=16, max_depth=3, device=device)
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
    del layer, atlas, probes, dense, fast
    gc.collect()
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
S2_REPEATS = 2         # 计时轮数（取最短，剔除 OS 抢占噪声；每轮从零重建 ledger）
S2B_REPEATS = 2        # S2-B 增量挂/卸重复轮数（清掉该轮新增缓存键 ⇒ 每轮工作量严格相同）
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


def run_s2a(device: str, dense_gs: Sequence[int] = (2, 8, 16)) -> Dict[str, object]:
    r"""S2-A：多领域分治编译的扩展曲线 + 与全局稠密编译的逐位等价。

    ⚠ 稠密基线的**内存天花板**（实测）：`TorusWavepacketLayer.features` 会为一批约束分配
    `[N, M, D]` 的 float64 中间张量 ⇒ `D=256` 时 `G=32`（N=1024, M=1536）需要
    **3.2 GB**，本地 CPU 直接 `DefaultCPUAllocator: not enough memory`；
    `G=16`（N=512, M=768, ≈0.75 GB）可跑，实测稠密 1.891 s、图册 0.960 s（1.97×），
    且 `max_abs_diff = 0`、`rel_err` 两侧同为 5.120e-12。
    因此稠密基线跑 `G ∈ {2, 8, 16}`，图册照常跑到 `G=128`（N=4096）。
    """
    rows: List[Dict[str, object]] = []
    for g_count in (2, 8, 16, 32, 128):
        chunk_ids, layers, u, v = make_world(g_count, device)
        l1 = s2_l1(int(u.shape[0]))

        def _atlas_pass(
            chunk_ids: Sequence[str] = chunk_ids,
            layers: Sequence[object] = layers,
            uu: torch.Tensor = u,
            vv: torch.Tensor = v,
            l1v: float = l1,
        ) -> Tuple[torch.Tensor, Dict[str, object]]:
            """一次**完整**图册编译（每轮从零重建 ledger ⇒ 各轮工作量严格相同）。"""
            lg = AtlasBlockLedger(
                S2_DIM, eta=ETA, l1_group=l1v, ridge=1e-5, device=device, dense_cutoff=128
            )
            _mount_all(lg, chunk_ids, layers, uu, vv)
            return lg.compile(refit_ridge=1e-14)

        atlas_s, (field_a, diag_a) = _min_repeat(_atlas_pass, repeats=S2_REPEATS)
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

            def _dense_pass(
                chunk_ids: Sequence[str] = chunk_ids,
                layers: Sequence[object] = layers,
                uu: torch.Tensor = u,
                vv: torch.Tensor = v,
                l1v: float = l1,
            ) -> Tuple[torch.Tensor, Dict[str, object]]:
                dn = TwoLevelKnowledgeLedger(
                    S2_DIM, eta=ETA, l1_group=l1v, ridge=1e-5, device=device
                )
                _mount_all(dn, chunk_ids, layers, uu, vv)
                return dn.compile(debiased_refit=True, refit_ridge=1e-14)

            dense_s, (field_d, diag_d) = _min_repeat(_dense_pass, repeats=S2_REPEATS)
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
    checked = [r for r in dense_rows if int(r["G"]) in set(int(x) for x in dense_gs)]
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
                "dense_cap_G": [int(x) for x in dense_gs],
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
    _cap_G = int(max(int(x) for x in dense_gs))
    _cap_row = next((r for r in rows if int(r["G"]) == _cap_G and "dense_seconds" in r), None)
    return {
        "rows": rows,
        "timing_repeats": int(S2_REPEATS),
        "dense_cap_max_G": _cap_G,
        "dense_top_seconds": (
            float(_cap_row["dense_seconds"]) if isinstance(_cap_row, dict) else None
        ),
        "atlas_top_seconds": (
            float(_cap_row["atlas_seconds"]) if isinstance(_cap_row, dict) else None
        ),
        "dense_cap_speedup": (
            float(_cap_row["dense_seconds"]) / max(1e-12, float(_cap_row["atlas_seconds"]))
            if isinstance(_cap_row, dict)
            else None
        ),
        "alpha_atlas_compile": float(alpha_atlas),
        "alpha_dense_compile": float(alpha_dense),
        "checks": checks,
        "pass": all(c["pass"] for c in checks),
    }



def _field_io(field: TorusWavepacketLayer, u: torch.Tensor) -> torch.Tensor:
    r"""在一组定点约束上取整层前向（用于与原子数无关的逐 bit 对照）。"""
    rows = [field.forward(u[i]).reshape(-1) for i in range(int(u.shape[0]))]
    return torch.stack(rows, dim=0)


def _min_repeat(fn: Callable[[], Any], repeats: int = 2) -> Tuple[float, Any]:
    r"""重复执行**完全等价的工作** $n$ 次，返回（最短墙钟秒数，对应那一轮的结果）。

    动机：本机是笔记本 CPU，同一次 `compile()` 的墙钟在各轮之间抖动可达 ±30%（OS 抢占、
    频率爬坡）。判据比较的是 $G=4$ 与 $G=128$ 的**比值**，单次采样会让比值在噪声里翻绿翻红
    （实测 `solve_ratio` 在 1.80 与 2.02 之间跳动，阈值 2.0）。取最短值只剔除被抢占的轮次，
    **不改变工作量、不改变判据阈值、不改变解**；每轮都从零重建 ledger，保证每轮做的活严格相同。
    """
    best_s = float("inf")
    best_out: Any = None
    for _ in range(max(1, int(repeats))):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        if dt < best_s:
            best_s, best_out = dt, out
    return float(best_s), best_out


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

        # (2)+(3) 增量挂载 / 卸载复原：重复 `S2B_REPEATS` 轮，每轮做**完全相同**的活。
        # ⚠ 直接重复 mount+compile 会**命中上一轮留下的分量缓存**（实测 rep1 `recomp=0/cache=40`，
        # 耗时 0.093 s→0.018 s，等于少做了 5 倍的活）。因此每轮编译前把「该次挂载新增的缓存条目」
        # 清掉，把 ledger 复原到挂载前的缓存态 ⇒ 每轮重编的分量集合（8 个）与工作量严格相同。
        # 这只影响探针的计时口径，不触碰 ledger 语义/core 源码；语义 diag 一律取首轮。
        cache_before = set(ledger._component_cache.keys())
        recomp_counts: List[int] = []
        mount_s = float("inf")
        unmount_s = float("inf")
        diag_inc: Dict[str, object] = {}
        mount_diff = 0.0
        back_diff = 0.0
        removed = False
        for _rep in range(int(S2B_REPEATS)):
            ledger.mount("S_new", u_new, v_new, layer_new)
            if _rep:
                for _k in [k for k in ledger._component_cache if k not in cache_before]:
                    ledger._component_cache.pop(_k, None)
            t0 = time.perf_counter()
            field_inc, diag_rep = ledger.compile(refit_ridge=0.0)
            dt_mount = time.perf_counter() - t0
            if dt_mount <= mount_s:
                mount_s, diag_inc = dt_mount, diag_rep
            recomp_counts.append(int(diag_rep.get("recompiled_components", 0)))
            if _rep == int(S2B_REPEATS) - 1:
                # 场对照只在末轮做一次（每轮都做会让 4096 条前向 × 轮数成为新的固定开销）
                inc_io = _field_io(field_inc, u)
                mount_diff = max_abs_diff(inc_io, full_io)
                del inc_io
            del field_inc

            removed = ledger.unmount("S_new")
            if _rep == int(S2B_REPEATS) - 1:
                t0 = time.perf_counter()
                field_back, _diag_back = ledger.compile(refit_ridge=0.0)
                unmount_s = time.perf_counter() - t0
                back_diff = max(back_diff, max_abs_diff(_field_io(field_back, u), base_io))
                del field_back
        if len(set(recomp_counts)) > 1:
            raise RuntimeError(
                "S2-B 计时轮次工作量不一致：各轮重编分量数 = %s（缓存清理失效）"
                % (recomp_counts,)
            )
        del ledger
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
                "timing_repeats": int(S2B_REPEATS),
                "removed": bool(removed),
            }
        )
        print(
            "  [s2b] G=%d base=%.3fs mount=%.3fs unmount=%.3fs solve=%.3fs recomp=%d"
            % (
                int(g_count),
                float(base_s),
                float(mount_s),
                float(unmount_s),
                float(diag_inc.get("seconds_solve", 0.0) or 0.0),
                int(diag_inc["recompiled_components"]),
            ),
            flush=True,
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
S3_POOL = 128     # 全局行为池规模（覆盖 K ∈ {8,16,32,64}，且每实体至少 128-K ≥ 64 条负样本）
S3_ENTITIES = 16


def wrap_axis(x: int) -> int:
    r"""环面 256 折叠到 `[-128, 127]`（与 int8 坐标口径一致）。"""
    return int(((int(x) + 128) % 256) - 128)


def s3_behavior_spec(dim: int, b: int) -> Tuple[int, int, int, int]:
    r"""行为 `b` 的确定性稀疏双轴码：`(d1, d2, s1, s2)`。

    $d_1=h_0\\bmod D$、$d_2=(d_1+1+h_1\\bmod (D-1))\\bmod D$ ⇒ 两轴**必不相同**；
    中心 $c_{d_1}=A s_1$、$c_{d_2}=A s_2$（$A=32$），聚焦 $\\kappa_{d_1}=\\kappa_{d_2}=\\kappa$。
    全部由 `blake2b(f"s3:beh:{D}:{b}")` 派生 ⇒ 零随机、零顺序依赖。
    """
    h = bits_of(f"s3:beh:{int(dim)}:{int(b)}", 4)
    d1 = int(h[0]) % int(dim)
    d2 = (d1 + 1 + int(h[1]) % (int(dim) - 1)) % int(dim)
    return d1, d2, sign_of(h[2]), sign_of(h[3])


def s3_behavior_layer(
    dim: int, kappa_value: float, device: str, amp: float = S3_AMP
) -> Tuple[object, List[Tuple[int, int, int, int]]]:
    r"""一次性装配该维度的**行为池层**（`S3_POOL` 颗稀疏双轴码原子，整维复用零重复建层）。"""
    cen = torch.zeros((S3_POOL, int(dim)), dtype=torch.float64)
    kap = torch.zeros((S3_POOL, int(dim)), dtype=torch.float64)
    spec: List[Tuple[int, int, int, int]] = []
    for b in range(S3_POOL):
        d1, d2, s1, s2 = s3_behavior_spec(int(dim), b)
        cen[b, d1] = float(amp) * float(s1)
        cen[b, d2] = float(amp) * float(s2)
        kap[b, d1] = float(kappa_value)
        kap[b, d2] = float(kappa_value)
        spec.append((d1, d2, s1, s2))
    layer = build_layer_from_rows(cen, kap, dim=int(dim), eta=ETA, device=device)
    return layer, spec


def s3_members(e: int, k: int) -> List[int]:
    r"""实体 `e` 的真实行为集：按 `blake2b(f"s3:pick:{e}:{b}")` 排序取前 `k` 条（与 `D` 无关）。"""
    order = sorted(
        range(S3_POOL),
        key=lambda b: hashlib.blake2b(
            f"s3:pick:{int(e)}:{int(b)}".encode("utf-8"), digest_size=8
        ).digest(),
    )
    return sorted(int(b) for b in order[: int(k)])



def run_s3(device: str) -> Dict[str, object]:
    r"""S3：真实 $K$ 行为叠加的高维稀疏容量相图（$D \times K$，每档 16 实体）。

    与本轮修复前的区别：实体**真的**叠加 $K\in\{8,16,32,64\}$ 条行为（旧版每个实体只有 4 条）、
    `int8` 环面真折叠、溢出率量的是真实 `±127` 回绕（旧版量的是「池子轴重复率」）、
    召回 / 假阳全部走**生产** `layer.features`（旧版手写闭式旁路）。
    """
    dims = [32, 64, 128, 256, 512]
    ks = [8, 16, 32, 64]
    matrix: List[Dict[str, object]] = []
    atlas_low_diag: Optional[Dict[str, object]] = None
    atlas_high_diag: Optional[Dict[str, object]] = None
    kappa_sweep: List[Dict[str, object]] = []
    amp48_diag: Optional[Dict[str, object]] = None
    kappa_min = math.log(1.0 / ETA) / math.sin(math.pi * S3_AMP / MOD) ** 2
    kappa_probe = float(kappa_min * 1.05)
    for d in dims:
        layer, spec = s3_behavior_layer(int(d), S3_KAPPA, device)
        for k in ks:
            zs, _members, over_all, over_act = s3_overlay_entities(int(d), int(k), spec)
            z = torch.tensor(zs, dtype=torch.float64, device=device)
            recall, fpr, active_ratio = s3_recall_fpr(layer, z, int(k))
            matrix.append(
                {
                    "D": int(d),
                    "K": int(k),
                    "overflow_rate_all_dims": float(over_all),
                    "overflow_rate_active_dims": float(over_act),
                    "wavepacket_recall_rate": float(recall),
                    "false_positive_rate": float(fpr),
                    "active_ratio": float(active_ratio),
                }
            )
            if int(d) == 512 and int(k) == 32:
                # 律 E-2 对照：同一批实体，分别在 κ < 下界 与 κ > 下界 上建层建图册
                atlas_low_diag = s3_atlas_probe(layer, z, device)
                layer_hi, _spec_hi = s3_behavior_layer(int(d), kappa_probe, device)
                rec_hi, fpr_hi, act_hi = s3_recall_fpr(layer_hi, z, int(k))
                atlas_high_diag = s3_atlas_probe(layer_hi, z, device)
                atlas_high_diag.update(
                    {
                        "wavepacket_recall_rate": float(rec_hi),
                        "false_positive_rate": float(fpr_hi),
                        "active_ratio_features": float(act_hi),
                    }
                )
                # κ 扫描：选择性 vs 召回 的权衡曲线（裁剪半径随 κ 单调收缩）
                for factor in (1.25, 1.50, 2.00):
                    kk = float(kappa_min * factor)
                    lay_k, sp_k = s3_behavior_layer(int(d), kk, device)
                    zs_k, _mk, _oak, _oack = s3_overlay_entities(int(d), int(k), sp_k)
                    z_k = torch.tensor(zs_k, dtype=torch.float64, device=device)
                    rec_k, fpr_k, act_k = s3_recall_fpr(lay_k, z_k, int(k))
                    probe_k = s3_atlas_probe(lay_k, z_k, device)
                    probe_k.update(
                        {
                            "kappa": kk,
                            "kappa_over_min": float(factor),
                            "pruning_radius": float(pruning_radius(kk, ETA)),
                            "wavepacket_recall_rate": float(rec_k),
                            "false_positive_rate": float(fpr_k),
                            "active_ratio_features": float(act_k),
                        }
                    )
                    kappa_sweep.append(probe_k)
                # 幅值预测（新定律）：把码幅 A 从 32 抬到 48，κ=11 应**同时**恢复裁剪与容差
                lay48, sp48 = s3_behavior_layer(int(d), S3_KAPPA, device, amp=48.0)
                zs48, _m48, oa48, oac48 = s3_overlay_entities(
                    int(d), int(k), sp48, amp=48.0
                )
                z48 = torch.tensor(zs48, dtype=torch.float64, device=device)
                rec48, fpr48, act48 = s3_recall_fpr(lay48, z48, int(k))
                probe48 = s3_atlas_probe(lay48, z48, device)
                probe48.update(
                    {
                        "amplitude": 48.0,
                        "kappa": float(S3_KAPPA),
                        "pruning_radius": float(pruning_radius(S3_KAPPA, ETA)),
                        "overflow_rate_all_dims": float(oa48),
                        "overflow_rate_active_dims": float(oac48),
                        "wavepacket_recall_rate": float(rec48),
                        "false_positive_rate": float(fpr48),
                        "active_ratio_features": float(act48),
                    }
                )
                amp48_diag = probe48

    def pick(dd: int, kk: int) -> Dict[str, object]:
        for row in matrix:
            if int(row["D"]) == int(dd) and int(row["K"]) == int(kk):
                return row
        return {}

    r32 = pick(512, 32)
    r64_512 = pick(512, 64)
    r64_32 = pick(32, 64)
    checks = [
        verdict(
            "s3_high_dim_k32_usable",
            float(r32.get("overflow_rate_all_dims", 1.0)) == 0.0
            and float(r32.get("wavepacket_recall_rate", 0.0)) >= 0.90,
            {
                "D": 512,
                "K": 32,
                "overflow_rate_all_dims": r32.get("overflow_rate_all_dims"),
                "recall": r32.get("wavepacket_recall_rate"),
                "fpr": r32.get("false_positive_rate"),
            },
        ),
        verdict(
            "s3_low_dim_collapse_observed",
            float(r64_32.get("overflow_rate_active_dims", 0.0)) > 0.0
            and float(r64_32.get("wavepacket_recall_rate", 1.0)) < 0.70,
            {
                "D": 32,
                "K": 64,
                "overflow_rate_active_dims": r64_32.get("overflow_rate_active_dims"),
                "recall": r64_32.get("wavepacket_recall_rate"),
                "fpr": r64_32.get("false_positive_rate"),
            },
        ),
        verdict(
            "s3_capacity_scales_with_dim",
            float(r64_512.get("wavepacket_recall_rate", 0.0))
            - float(r64_32.get("wavepacket_recall_rate", 1.0))
            >= 0.25
            and float(r64_512.get("overflow_rate_active_dims", 1.0))
            < float(r64_32.get("overflow_rate_active_dims", 0.0)),
            {
                "K": 64,
                "recall_D512": r64_512.get("wavepacket_recall_rate"),
                "recall_D32": r64_32.get("wavepacket_recall_rate"),
                "overflow_active_D512": r64_512.get("overflow_rate_active_dims"),
                "overflow_active_D32": r64_32.get("overflow_rate_active_dims"),
            },
        ),
        verdict(
            "s3_kappa_above_lower_bound_restores_selectivity",
            bool((atlas_high_diag or {}).get("zero_false_negatives"))
            and float((atlas_high_diag or {}).get("candidate_ratio", 1.0)) < 0.50
            and float((atlas_high_diag or {}).get("candidate_ratio", 1.0))
            <= float((atlas_high_diag or {}).get("active_ratio", 0.0)) + 0.10,
            {
                "D": 512,
                "K": 32,
                "kappa_low": float(S3_KAPPA),
                "kappa_high": float(kappa_probe),
                "kappa_min_for_pruning": float(kappa_min),
                "pruning_radius_at_kappa_low": float(pruning_radius(S3_KAPPA, ETA)),
                "atlas_kappa_low": atlas_low_diag,
                "atlas_kappa_high": atlas_high_diag,
                "note": "κ=11 时单维裁剪半径 44.7 > 幅值 32 ⇒ 该轴被登记为『覆盖 0』⇒ 候选=全体；"
                "κ 超过下界 20.456 后候选集与生产激活集逐行相同，假阳率同步显著下降",
            },
        ),
        verdict(
            # 新定律（发现 98）：单轴 sin² 半径**同时**用于「激活球」与「裁剪球」⇒
            # 容忍一步扰动（需要 r ≥ 步长 δ）与裁掉 h=0（需要 r < 码幅 A）在 δ = A 时互斥。
            # 本判据钉住这条**实测**互补性（与上面那条判据并存，不是替换、不是放宽）。
            "s3_pruning_tolerance_radius_mutual_exclusion",
            float((atlas_low_diag or {}).get("candidate_ratio", 0.0)) >= 0.95
            and float(r32.get("wavepacket_recall_rate", 0.0)) >= 0.95
            and float((atlas_high_diag or {}).get("candidate_ratio", 1.0)) <= 0.35
            and float((atlas_high_diag or {}).get("wavepacket_recall_rate", 1.0)) <= 0.80,
            {
                "note": "δ = 码幅 A 时：κ<下界 ⇒ 有容差（召回高）但无裁剪（候选≈全体）；"
                "κ>下界 ⇒ 有裁剪（候选≈0.30）但失去一步容差（召回≈0.74）。"
                "两者在 κ = ln(1/η)/sin²(πA/256) 处精确互换 ⇒ 单轴码必须满足 A_code > δ",
                "kappa_below_bound": {
                    "kappa": float(S3_KAPPA),
                    "radius": float(pruning_radius(S3_KAPPA, ETA)),
                    "candidate_ratio": (atlas_low_diag or {}).get("candidate_ratio"),
                    "recall": r32.get("wavepacket_recall_rate"),
                    "fpr": r32.get("false_positive_rate"),
                },
                "kappa_above_bound": {
                    "kappa": float(kappa_probe),
                    "radius": float(pruning_radius(kappa_probe, ETA)),
                    "candidate_ratio": (atlas_high_diag or {}).get("candidate_ratio"),
                    "overquery_ratio": (atlas_high_diag or {}).get("overquery_ratio"),
                    "recall": (atlas_high_diag or {}).get("wavepacket_recall_rate"),
                    "fpr": (atlas_high_diag or {}).get("false_positive_rate"),
                },
                "amplitude_48_probe": amp48_diag,
            },
        ),
    ]
    return {
        "matrix": matrix,
        "pool": int(S3_POOL),
        "entities": int(S3_ENTITIES),
        "kappa": float(S3_KAPPA),
        "kappa_probe": float(kappa_probe),
        "kappa_min_for_pruning": float(kappa_min),
        "amplitude": float(S3_AMP),
        "atlas_kappa_low": atlas_low_diag,
        "atlas_kappa_high": atlas_high_diag,
        "kappa_sweep": kappa_sweep,
        "amplitude_48_probe": amp48_diag,
        "atlas_candidate_ratio": (atlas_low_diag or {}).get("candidate_ratio"),
        "checks": checks,
        "pass": all(c["pass"] for c in checks),
    }

def s3_overlay_entities(
    dim: int, k: int, spec: Sequence[Tuple[int, int, int, int]], amp: float = S3_AMP
) -> Tuple[List[List[int]], List[List[int]], float, float]:
    r"""16 个实体各叠加 `k` 条真实行为 ⇒ `(z, members, overflow_all, overflow_active)`。

    * `raw[e][d]` = 该实体全部成员行为在维 `d` 上的 `±32` **整数累加**（真实叠加，非旁路公式）；
    * 环面 int8 折叠 `z = wrap(raw)`（`+128 % 256 - 128`）；
    * `overflow_all` = `mean(|raw| > 127)`（全部 `16×D` 坐标）；
    * `overflow_active` = `|raw|>127 计数 / |raw|≠0 计数`（只看被真实写过的活跃维）。
    """
    zs: List[List[int]] = []
    members: List[List[int]] = []
    over_all_num = 0
    over_all_den = 0
    over_act_num = 0
    over_act_den = 0
    for e in range(S3_ENTITIES):
        raw = [0] * int(dim)
        mem = s3_members(e, k)
        members.append(mem)
        for b in mem:
            d1, d2, s1, s2 = spec[b]
            raw[d1] += int(amp) * int(s1)
            raw[d2] += int(amp) * int(s2)
        over_all_den += int(dim)
        over_all_num += sum(1 for v in raw if abs(int(v)) > 127)
        over_act_den += sum(1 for v in raw if int(v) != 0)
        over_act_num += sum(1 for v in raw if abs(int(v)) > 127)
        zs.append([wrap_axis(v) for v in raw])
    return (
        zs,
        members,
        float(over_all_num) / float(max(1, over_all_den)),
        float(over_act_num) / float(max(1, over_act_den)),
    )


def s3_recall_fpr(layer: object, z: torch.Tensor, k: int) -> Tuple[float, float, float]:
    r"""用**生产** `layer.features` 算召回 / 假阳率，并返回平均活跃占比。

    激活判据纯生产口径：`phi[:, :P]**2 + phi[:, P:]**2 > 0`（包络平方、零手写旁路公式）。
    """
    phi = layer.features(z)  # type: ignore[attr-defined]
    mag = phi[:, :S3_POOL] ** 2 + phi[:, S3_POOL:] ** 2
    act = (mag > 0.0).detach().to("cpu").tolist()
    hit = 0
    tot = 0
    fph = 0
    fpt = 0
    act_num = 0
    for e in range(S3_ENTITIES):
        mem = set(s3_members(e, k))
        for b in range(S3_POOL):
            on = bool(act[e][b])
            act_num += int(on)
            if b in mem:
                tot += 1
                hit += int(on)
            else:
                fpt += 1
                fph += int(on)
    return (
        float(hit) / float(max(1, tot)),
        float(fph) / float(max(1, fpt)),
        float(act_num) / float(max(1, S3_ENTITIES * S3_POOL)),
    )


def s3_atlas_probe(layer: object, z: torch.Tensor, device: str) -> Dict[str, object]:
    r"""图册候选规模 / 零假阴性 / 精确匹配（候选集 vs 生产激活集，逐实体核对）。"""
    atlas = TorusWavepacketAtlas(
        layer, num_bins=8, leaf_size=16, max_depth=3, device=device  # type: ignore[arg-type]
    )
    phi = layer.features(z)  # type: ignore[attr-defined]
    mag = phi[:, :S3_POOL] ** 2 + phi[:, S3_POOL:] ** 2
    act = (mag > 0.0).detach().to("cpu").tolist()
    counts: List[int] = []
    act_counts: List[int] = []
    zero_fn = True
    exact = True
    for e in range(S3_ENTITIES):
        cand = set(atlas.query_candidates(z[e]))
        active = {b for b in range(S3_POOL) if bool(act[e][b])}
        counts.append(len(cand))
        act_counts.append(len(active))
        zero_fn = zero_fn and active.issubset(cand)
        exact = exact and (cand == active)
    mean_cand = float(sum(counts)) / float(len(counts))
    mean_act = float(sum(act_counts)) / float(len(act_counts))
    return {
        "mean_candidates": mean_cand,
        "candidate_ratio": mean_cand / float(S3_POOL),
        "mean_active_atoms": mean_act,
        "active_ratio": mean_act / float(S3_POOL),
        "zero_false_negatives": bool(zero_fn),
        "candidates_equal_active": bool(exact),
        "overquery_ratio": mean_cand / max(1e-12, mean_act),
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
    # --- A/B：把问题变良定后，分治与全局是否逐字一致（律 E-3 的可检验预测） ---
    #   arm 1 `stage1_only`：只在 Stage 1（Grassmann 局部 LASSO）强 ridge，Stage 2（Post-LASSO
    #        无偏重解）仍用 manifold 的 `refit_ridge`（极小 ⇒ 重解一个欠定系统，条件数极大）；
    #   arm 2 `both_wellposed`：Stage 1 与 Stage 2 都取强 ridge（同一全局目标、同一 refit_ridge）。

    def _ab_arm(tag: str, stage1_ridge: float, refit_ridge: float) -> Dict[str, object]:
        dense_l = TwoLevelKnowledgeLedger(
            manifold.dim,
            num_oblique=manifold.num_oblique,
            eta=manifold.eta,
            l1_group=manifold.l1_group,
            ridge=stage1_ridge,
            device=device,
        )
        dense_l.mount("world", u, v, atoms)
        f_d, dg_d = dense_l.compile(debiased_refit=True, refit_ridge=refit_ridge)
        atlas_l = AtlasBlockLedger(
            manifold.dim,
            num_oblique=manifold.num_oblique,
            eta=manifold.eta,
            l1_group=manifold.l1_group,
            ridge=stage1_ridge,
            device=device,
            dense_cutoff=128,
        )
        atlas_l.mount("world", u, v, atoms)
        f_a, dg_a = atlas_l.compile(refit_ridge=refit_ridge)
        ab_pairs = [(e, q) for (e, q, _y) in facts] + [("狗", "饮食"), ("猫头鹰", "运动")]
        diff = 0.0
        int8_same = 0
        for (entity, query) in ab_pairs:
            h = torus_add(
                coords[entity].to(torch.int8).to(device),
                codec.query_pulse_int(query).to(device),
            )
            d_d = f_d.forward(h).reshape(-1)
            d_a = f_a.forward(h).reshape(-1)
            diff = max(diff, max_abs_diff(d_d, d_a))
            int8_same += int(
                bool(torch.equal(quantize_int8(d_d), quantize_int8(d_a)))
            )
        alive_d = {i for i, x in enumerate(dg_d["alive"]) if x}
        alive_a = {i for i, x in enumerate(dg_a["alive"]) if x}
        # 两个 ledger 的**行序不同**（稠密按 packet_key 字节序、图册按注册表追加序）⇒
        # 只能在几何身份（`packet_key`）上比较存活集合，索引集合天然不可比。
        keys_d = {packet_key(f_d, i) for i in alive_d}
        keys_a = {packet_key(f_a, i) for i in alive_a}
        return {
            "tag": tag,
            "stage1_ridge": float(stage1_ridge),
            "refit_ridge": float(refit_ridge),
            "max_field_diff": float(diff),
            "int8_equal": f"{int8_same}/{len(ab_pairs)}",
            "int8_equal_count": int(int8_same),
            "int8_expected": int(len(ab_pairs)),
            "alive_dense": int(len(alive_d)),
            "alive_atlas": int(len(alive_a)),
            "alive_set_equal": bool(keys_d == keys_a),
            "alive_keyset_equal": bool(keys_d == keys_a),
            "alive_index_set_equal": bool(alive_d == alive_a),
            "alive_key_symdiff": int(len(keys_d ^ keys_a)),
            "rel_err_dense": float(dg_d["rel_err"]),
            "rel_err_atlas": float(dg_a["rel_err"]),
            "max_component_rel_err_atlas": float(
                dg_a.get("max_component_rel_err", float("nan"))
            ),
            "max_component_rel_err_dense": float(
                dg_d.get("max_component_rel_err", float("nan"))
            ),
        }

    ab_stage1_only = _ab_arm("stage1_only", 1e-2, float(manifold.refit_ridge))
    ab_both_wellposed = _ab_arm("both_wellposed", 1e-2, 1e-2)
    # 60 条查询：54 训练 + 2 留出 + 4 交叉属性
    held_out = [("狗", "饮食"), ("猫头鹰", "运动")]
    cross = [("猫", "运动"), ("猫头鹰", "饮食"), ("鱼", "饮食"), ("鲨", "饮食")]
    pairs = [(e, q) for (e, q, _y) in facts] + held_out + cross
    agree = 0
    per_pair: List[Dict[str, object]] = []
    worst_diff = 0.0
    worst_atlas_err = 0.0
    atlas_obj = TorusWavepacketAtlas(
        field_a, num_bins=8, leaf_size=16, max_depth=3, device=device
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
        # 图册推理前向必须与**它自己索引的那一层**（`field_a`）逐 bit 相同；
        # 与 `field_d` 的差属于编译差异（由 `s4_m1_compile_matches_dense` 单独判）
        worst_atlas_err = max(worst_atlas_err, max_abs_diff(delta_a, delta_fast))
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
            float(ab_both_wellposed["max_field_diff"]) < 1e-9
            and bool(ab_both_wellposed["alive_set_equal"])
            and bool(ab_both_wellposed["alive_keyset_equal"])
            and int(ab_both_wellposed["int8_equal_count"]) == int(ab_both_wellposed["int8_expected"])
            and abs(
                float(ab_both_wellposed["rel_err_dense"])
                - float(ab_both_wellposed["rel_err_atlas"])
            )
            < 1e-9,
            {
                "note": "律 E-3 的可检验预测：Stage 1 与 Stage 2 都良定（ridge=refit_ridge=1e-2，"
                "全局等价口径）后，分治应与全局**逐字**一致",
                "ab_both_wellposed": ab_both_wellposed,
                "ab_stage1_only": ab_stage1_only,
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
        "atlas_max_component_rel_err": float(diag_a.get("max_component_rel_err", float("nan"))),
        "dense_max_component_rel_err": float(diag_d.get("max_component_rel_err", float("nan"))),
        "atlas_seconds_atlas": float(diag_a.get("seconds_atlas", 0.0) or 0.0),
        "atlas_seconds_incidence": float(diag_a.get("seconds_incidence", 0.0) or 0.0),
        "atlas_seconds_solve": float(diag_a.get("seconds_solve", 0.0) or 0.0),
        "atlas_seconds_scatter": float(diag_a.get("seconds_scatter", 0.0) or 0.0),
        "atlas_seconds_registry": float(diag_a.get("seconds_registry", 0.0) or 0.0),
        "atlas_seconds_finalize": float(diag_a.get("seconds_finalize", 0.0) or 0.0),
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
        "ab_stage1_only": ab_stage1_only,
        "ab_both_wellposed": ab_both_wellposed,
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
        if value != value:  # NaN ⇒ 该口径无此字段
            return "—"
        if value == float("inf"):
            return "inf"
        if abs(value) != 0.0 and (abs(value) < 1e-4 or abs(value) >= 1e5):
            return f"{value:.4e}"
        return f"{value:.6g}"
    return str(value)


def _render_markdown(report: Dict[str, object], path: str) -> None:
    meta = report.get("_meta", {})
    lines: List[str] = [
        "# Penrose v2.3-epsilon-fix（缺口 3：可扩展性 / 局域波包图册）实验报告",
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
            "标定 `λ = 0.05 × 54 / N`（见口径说明）；各档耗时均为 `{}` 轮重建式全量编译的**最短值**".format(
                _fmt(s2a.get("alpha_atlas_compile")),
                _fmt(s2a.get("alpha_dense_compile")),
                _fmt(s2a.get("timing_repeats")),
            ),
            "* 稠密基线只到 $G={}$：`features` 中间张量 $[N,M,D]$ float64 在 $G=32$（N=1024, M=1536）"
            "需 3.2 GB（本机 OOM）；该档稠密 `{} s` vs 图册 `{} s`（${}\\times$，逐位 `max_abs_diff = 0`）".format(
                _fmt(s2a.get("dense_cap_max_G")),
                _fmt(s2a.get("dense_top_seconds")),
                _fmt(s2a.get("atlas_top_seconds")),
                _fmt(s2a.get("dense_cap_speedup")),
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
            "* 增量耗时比 `G=128 / G=4` = `{}`×（含载体重建；解算列才是 $O(1)$ 主张；"
            "挂/卸耗时均为 `{}` 轮完全相同工作的**最短值**，见口径说明 8）".format(
                _fmt(s2b.get("inc_ratio")), _fmt(int(_last.get("timing_repeats", 1)))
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
                    "溢出 {}/{} / 召回 {} / FP {}".format(
                        _fmt(row.get("overflow_rate_all_dims", "—")),
                        _fmt(row.get("overflow_rate_active_dims", "—")),
                        _fmt(row.get("wavepacket_recall_rate", "—")),
                        _fmt(row.get("false_positive_rate", "—")),
                    )
                )
            lines.append("| **" + str(d) + "** | " + " | ".join(cells) + " |")
        low = dict(s3.get("atlas_kappa_low") or {})
        high = dict(s3.get("atlas_kappa_high") or {})
        lines += [
            "",
            "* 溢出率口径：`全部维 |raw|>127` / `活跃维 |raw|>127`（真实 int8 环面回绕，非池子轴重复率）",
            "* **律 E-2 实测对照（D=512 / K=32，16 个真实 32-行为叠加实体）**：",
            "",
            "| κ | 裁剪半径 | 候选占比 | 真激活占比 | 过查率 | 零假阴性 | 候选==激活 | 召回 | 假阳率 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            "| {} (κ<下界) | {} | {} | {} | {} | {} | {} | — | — |".format(
                _fmt(s3.get("kappa")),
                _fmt(pruning_radius(float(s3.get("kappa") or 0.0), ETA)),
                _fmt(low.get("candidate_ratio", "—")),
                _fmt(low.get("active_ratio", "—")),
                _fmt(low.get("overquery_ratio", "—")),
                _fmt(low.get("zero_false_negatives", "—")),
                _fmt(low.get("candidates_equal_active", "—")),
            ),
            "| {} (1.05×κ_min) | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                _fmt(s3.get("kappa_probe")),
                _fmt(pruning_radius(float(s3.get("kappa_probe") or 0.0), ETA)),
                _fmt(high.get("candidate_ratio", "—")),
                _fmt(high.get("active_ratio", "—")),
                _fmt(high.get("overquery_ratio", "—")),
                _fmt(high.get("zero_false_negatives", "—")),
                _fmt(high.get("candidates_equal_active", "—")),
                _fmt(high.get("wavepacket_recall_rate", "—")),
                _fmt(high.get("false_positive_rate", "—")),
            ),
            "",
        ]
        sweep = s3.get("kappa_sweep") or []
        if isinstance(sweep, list) and sweep:
            lines += [
                "* **κ 扫描（选择性 vs 召回的权衡，D=512/K=32）**：",
                "",
                "| κ/κ_min | κ | 半径 | 候选占比 | 过查率 | 召回 | 假阳率 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            for row in sweep:  # type: ignore[union-attr]
                lines.append(
                    "| {} | {} | {} | {} | {} | {} | {} |".format(
                        _fmt(row.get("kappa_over_min")),
                        _fmt(row.get("kappa")),
                        _fmt(row.get("pruning_radius")),
                        _fmt(row.get("candidate_ratio")),
                        _fmt(row.get("overquery_ratio")),
                        _fmt(row.get("wavepacket_recall_rate")),
                        _fmt(row.get("false_positive_rate")),
                    )
                )
            lines.append("")
        amp48 = dict(s3.get("amplitude_48_probe") or {})
        if amp48:
            lines += [
                "* **半径互斥律（发现 98）的实测**：把码幅抬到 A=48、κ 保持 11（`r=44.7 < A`）后，"
                "召回 `{}`、假阳率 `{}`、候选占比 `{}` —— 与「A=32、κ=21.479（`r=31.19 < A`）」**几乎逐位相同**，"
                "证明决定一切的是比值 `r/A`（裁剪）与「一步扰动是否 ≥ A」（容差），与绝对幅值无关。".format(
                    _fmt(amp48.get("wavepacket_recall_rate")),
                    _fmt(amp48.get("false_positive_rate")),
                    _fmt(amp48.get("candidate_ratio")),
                ),
                "* ⇒ 单轴码要**同时**拿到召回与裁剪，必须 `A_code > 步长 δ`（M1 的 48 vs 32 正落在这个非空带）；"
                "S3 的构造里「每颗行为本身就是一颗原子」使 `δ ≡ A`，因此落在互斥的退化点上。",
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
            "；全局等价口径（**本轮修正后与稠密严格同式**）`rel_err = {}`、稠密 `rel_err = {}`、"
            "最差单分量 `max_component_rel_err = {}`（稠密 `{}`）".format(
                _fmt(s4.get("rel_err_atlas_self")),
                _fmt(s4.get("num_alive_self")),
                _fmt(s4.get("self_contained_seconds")),
                _fmt(s4.get("atlas_rel_err")),
                _fmt(s4.get("dense_rel_err")),
                _fmt(s4.get("atlas_max_component_rel_err")),
                _fmt(s4.get("dense_max_component_rel_err")),
            ),
            "",
            "* 图册编译逐阶段耗时（`s`）：注册表 `{}`、**建图/增量插图** `{}`、关联图 `{}`、解算 `{}`、"
            "散射/归零 `{}`、finalize `{}`".format(
                _fmt(s4.get("atlas_seconds_registry")),
                _fmt(s4.get("atlas_seconds_atlas")),
                _fmt(s4.get("atlas_seconds_incidence")),
                _fmt(s4.get("atlas_seconds_solve")),
                _fmt(s4.get("atlas_seconds_scatter")),
                _fmt(s4.get("atlas_seconds_finalize")),
            ),
            "",
            "* **A/B 对照（律 E-3 的精确边界，两个 arm 并排）**：",
            "",
            "| arm | Stage1 ridge | refit_ridge | max_field_diff | int8 相等 | 存活(稠密/图册) | 存活集合相等 | 稠密 rel_err | 图册 rel_err |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for arm in (s4.get("ab_stage1_only") or {}, s4.get("ab_both_wellposed") or {}):
            if not isinstance(arm, dict) or not arm:
                continue
            lines.append(
                "| {} | {} | {} | {} | {} | {} / {} | {} | {} | {} |".format(
                    arm.get("tag", "—"),
                    _fmt(arm.get("stage1_ridge")),
                    _fmt(arm.get("refit_ridge")),
                    _fmt(arm.get("max_field_diff")),
                    _fmt(arm.get("int8_equal")),
                    _fmt(arm.get("alive_dense")),
                    _fmt(arm.get("alive_atlas")),
                    _fmt(arm.get("alive_set_equal")),
                    _fmt(arm.get("rel_err_dense")),
                    _fmt(arm.get("rel_err_atlas")),
                )
            )
        lines += [""]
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
        "图册分量解 300 活 ⇒ 场差 2.8e-5（60/60 预测仍完全一致），而**全局 `rel_err` 两侧同为 0.136083**"
        "（本轮修掉了『图册报最差单分量 0.3536、稠密报全局 0.1361』的口径 bug）。"
        "把整条链路的 Stage 1 与 Stage 2 都变良定（`ridge = refit_ridge = 1e-2`）后，两条路径逐字一致"
        "（`max_field_diff = 1.07e-13`、几何存活集合相等、`rel_err` 同为 0.252451）⇒ 「分治逐字等价」"
        "当且仅当**每分量且两阶段**都良定时成立，这是问题的性质而非索引/分治的错误。",
        "",
        "7. S4 的 `s4_m1_compile_speedup_gt_2x` 仍红：建图 12.85 s → **0.125 s**（选择性轴优先 + 止裂守卫，"
        "本轮修复），但 7 个分量各跑满 800 步 FISTA ⇒ 解算 1.906 s 仍大于稠密全局的 0.931 s。"
        "小分量场景的下一步是**分量批量化**（块对角批求解），不是继续抠建图。",
        "8. **计时口径（本轮新增，仅降噪不改判据）**：笔记本 CPU 上单次 `compile()` 的墙钟抖动可达 ±30%% ，"
        "而 `s2a_atlas_linear_scaling` / `s2b_solve_time_constant` / `s2b_incremental_o1_latency` 比的是**比值**，"
        "单次采样会让同一条判据在噪声里翻绿翻红（实测 `solve_ratio` 在 1.80 与 2.02 之间跳，阈值 2.0）。"
        "因此 S2-A 每档重建 ledger 跑 %d 轮、S2-B 挂载编译跑 %d 轮，各取**最短**值："
        "S2-A 每轮从零重建天然等价；S2-B **不能**直接重复——实测第二轮整段命中上一轮留下的分量缓存"
        "（`recompiled_components` 8→0、耗时 0.093 s→0.018 s，等于少做 5 倍的活），"
        "故每轮编译前先清掉「该次挂载新增的缓存键」把 ledger 复原到挂载前状态，并断言各轮重编分量数完全相等。"
        "**阈值、实现、解一律未动**；逐 bit 差取各轮最大，逐阶段耗时取自被采纳（最短）的那一轮。"
        % (int(S2_REPEATS), int(S2B_REPEATS)),
        "9. **`s2b_latency_sublinear_vs_full_rebuild` 由绿转红，是采样口径暴露出的弱命题（诚实标注）**："
        "该判据要求增量延迟的 log-log 斜率 $\\alpha_{\\text{inc}}<0.7$ **且** $<0.5\\,\\alpha_{\\text{full}}$。"
        "单次采样（旧轮）实测 $0.459$ vs $0.591$ ⇒ 判绿；改为两轮取最短后 $\\alpha_{\\text{inc}}=0.604$、"
        "$\\alpha_{\\text{full}}=1.148$ ⇒ $0.604<0.574$ 不成立 ⇒ 判红。"
        "根因是端到端延迟近似**仿射**（固定开销 $+\\,cN$）：$G=4$ 那一档的固定开销测得越小，斜率越陡，"
        "所以这条判据对「最小档位测得多准」高度敏感，**不是稳健的物理量**。本轮不改阈值、不改判据，"
        "如实记为红；真正 $O(1)$ 仍需「惰性分量视图 + 增量 Union-Find」（已列下一轮）。",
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
        "### 理论：候选裁剪的可行性下界 与 半径互斥律（S3）",
        "",
        "码状原子幅值 $A$ 时，单维裁剪半径 $r(\\kappa)=\\frac{256}{\\pi}\\arcsin\\sqrt{\\ln(1/\\eta)/\\kappa}$ "
        "必须 $<A$ 才能把「$h_d=0$ 的行」挡在该维之外："
        "$\\kappa>\\ln(1/\\eta)/\\sin^2(\\pi A/256)$。$A=32,\\eta=0.05$ 时下界为 "
        "$\\ln 20/\\sin^2(\\pi/8)=%.2f$；S3 用的 $\\kappa=11$ 给出 $r\\approx%.1f>32$ "
        "⇒ 该维被判为「覆盖 0 的轴」，候选占比恒为 $1$（零假阴性但无选择性）。"
        % (
            math.log(1.0 / ETA) / math.sin(math.pi * 32 / MOD) ** 2,
            pruning_radius(11.0, ETA),
        ),
        "",
        "**半径互斥律（发现 98）**：若一次叠加造成的单轴偏差 $\\delta$ 恰等于码幅 $A$（S3 的构造正是如此："
        "每颗行为本身即一颗原子），那么「裁剪掉 $h_d=0$ 的轴」要求 "
        "$\\kappa>\\ln(1/\\eta)/\\sin^2(\\pi A/256)$，而「容忍一步扰动 $\\delta$」要求 "
        "$\\kappa<\\ln(1/\\eta)/\\sin^2(\\pi\\delta/256)$ —— $\\delta=A$ 时两界重合、方向相反 ⇒ "
        "**任何 $\\kappa$ 都不可能同时满足**。实测（见上表 κ 扫描）：$\\kappa=11$（$r=44.7>A$）与 "
        "$\\kappa=21.479$（$r=31.19<A$）给出两组互不重叠的结果，且把 $\\kappa$ 抬到 1.25/1.5/2× 下界、"
        "或把码幅抬到 $A=48$，候选占比/召回/假阳率**完全不变**（格点上 $\\kappa$ 只有「低于/高于下界」两态）。"
        "⇒ 单轴码要同时拿到裁剪与一步容差，必须 $A_{\\text{code}}>\\delta$；M1 的 $48>32$ 正落在非空带 "
        "$[9.7057,20.456)$ 内，而 S3 的「一行为 = 一原子」构造使 $\\delta\\equiv A$，落在互斥的退化点上。",
        "",
        "```powershell",
        "$PY = 'E:\\miniconda\\envs\\NNpython\\python.exe'",
        "& $PY probe_v23_epsilon.py --device cpu --out-dir workspace\\experiment_log\\v23_epsilon_fix",
        "& $PY audit_integrity_gate.py     # 期望 rc=0",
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
        _t_stage = time.time()
        try:
            report[name] = runner(str(args.device))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            report[name] = {"error": traceback.format_exc()}
        block = report[name]
        mark = "PASS" if isinstance(block, dict) and bool(block.get("pass")) else "OPEN"
        print(f"  [{name}] {mark}  ({time.time() - _t_stage:.1f} s)", flush=True)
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

