#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Penrose v2.2 Stage 3 —— 真实 math/code 字节流独立训练 + 舒尔补合并零遗忘 + 多步链压 1 拍捷径。"""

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
# 阶段 3：真实 math / code 字节流双领域独立训练 + 舒尔补合并 + 捷径压缩
# ============================================================================
# 几何口径（全部由 int8 与 Hadamard 正交性推出，无任务魔数）：
#   * 符号 = 原始 UTF-8 字节，V = D = 256，脉冲表 = `make_hadamard_pulses` 的 256 条
#     ±A 正交行（A = 4，作为「最新字节」的进位权重 4）；
#   * 监听态 U = 1·r(x) + 2·r(y)（r = 行/4 ∈ {±1}^D，权重 1/2 是二进制唯一编码，
#     且与脉冲行 4·r(c) 严格正交）——三元组 (x,y,c) 与门态 G = U + 4·r(c) 一一对应；
#   * 所有坐标都是同一组正交单位行（范数 √D = 16）的整数系数组合，故任意两个不同
#     坐标的环面距离 = 16·√(Σγ²) ≥ 16（整数格下界），半径取 R = 16/2 = 8 严格安全。
STAGE3_DIM = 256
STAGE3_PULSE_AMPLITUDE = 4
STAGE3_RADIUS = 8.0
STAGE3_CHUNK_BYTES = 8192
STAGE3_CHUNKS = 8
STAGE3_EVAL_POSITIONS = 192
STAGE3_SHORTCUT_STEPS = 8
STAGE3_PROBE_COUNT = 256
STAGE3_DOMAINS = ("math", "code")


def _stage3_files(domain: str) -> Tuple[Optional[str], Optional[str]]:
    """返回 (train 文件, val 文件)：优先文件名含 train/val 的最大者，val 缺失时返回 None。"""
    root = os.path.join("workspace", "datasets", domain)
    if not os.path.isdir(root):
        return None, None
    bins: List[str] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".bin"):
                bins.append(os.path.join(dirpath, name))
    if not bins:
        return None, None
    train = [p for p in bins if "train" in os.path.basename(p).lower()]
    val = [p for p in bins if "val" in os.path.basename(p).lower()]
    train_path = max(train or bins, key=lambda p: os.path.getsize(p))
    val_path = max(val, key=lambda p: os.path.getsize(p)) if val else None
    return train_path, val_path


STAGE3_LOCAL_CORPUS_ROOTS = {"code": ("", "penrose_v2"), "math": ("", "workspace/penrose_v2.0_idea")}
STAGE3_LOCAL_CORPUS_PATTERN = {"code": "*.py", "math": "*.md"}
STAGE3_LOCAL_CORPUS_DIR = os.path.join("workspace", "_stage3_local")


def _stage3_local_corpus(domain: str) -> Optional[Dict[str, object]]:
    """无 `workspace/datasets/<domain>/*.bin` 时的本地**真实语料**兜底。

    绝不构造合成噪声：`code` 域取仓库自身 `*.py` 源码字节，`math` 域取 `*.md` 文档字节，
    拼接为一个字节流文件后交由同一套 `_stage3_read_stream` 采样。文件清单与 SHA-256
    全部写入报告（`corpus_source="local_repo_files"`），判定该次运行的语料出处；
    真远端 `.bin` 存在时永远不会走到这里。
    """
    roots = STAGE3_LOCAL_CORPUS_ROOTS.get(domain)
    pattern = STAGE3_LOCAL_CORPUS_PATTERN.get(domain)
    if roots is None or pattern is None:
        return None
    files: List[str] = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root or ".", pattern))):
            if os.path.isfile(path):
                files.append(path.replace("\\", "/"))
    if not files:
        return None
    parts: List[bytes] = []
    for path in files:
        with open(path, "rb") as handle:
            parts.append(handle.read())
    blob = b"\n".join(parts)
    if len(blob) < 16:
        return None
    os.makedirs(STAGE3_LOCAL_CORPUS_DIR, exist_ok=True)
    out_path = os.path.join(STAGE3_LOCAL_CORPUS_DIR, f"{domain}.bytes")
    with open(out_path, "wb") as handle:
        handle.write(blob)
    return {
        "path": out_path,
        "files": files,
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def _stage3_read_stream(path: str, lo: float, hi: float) -> bytes:
    """在文件 [lo, hi) 相对区间内等距抽取 8 段真实字节（训练/评估区间严格不相交）。"""
    size = int(os.path.getsize(path))
    if size <= 0:
        return b""
    begin, end = int(size * float(lo)), int(size * float(hi))
    span = max(end - begin, 1)
    chunk = int(min(STAGE3_CHUNK_BYTES, span))
    parts: List[bytes] = []
    with open(path, "rb") as handle:
        for i in range(STAGE3_CHUNKS):
            offset = begin + int(span * (i + 0.5) / STAGE3_CHUNKS) - chunk // 2
            offset = max(0, min(offset, max(0, size - chunk)))
            handle.seek(offset)
            parts.append(handle.read(chunk))
    return b"".join(parts)


def _stage3_geometry(pulses: torch.Tensor, stream: bytes, device: torch.device) -> Dict[str, object]:
    """把字节流展开成逐拍几何需求：监听态 U、门态 G、下一监听态 U'、输入字节 c、目标字节 z。"""
    rows = pulses.to(torch.int16) // STAGE3_PULSE_AMPLITUDE  # ±1 正交行，范数 √D
    data = torch.tensor(list(stream), dtype=torch.int64, device=device)
    x, y, c, z = data[:-3], data[1:-2], data[2:-1], data[3:]
    u_listen = (rows[x] + 2 * rows[y]).to(torch.int8)
    gate = torus_add(u_listen, pulses[c])
    u_next = (rows[y] + 2 * rows[c]).to(torch.int8)
    return {"u_listen": u_listen, "gate": gate, "u_next": u_next, "c": c, "z": z}


def _stage3_build_layer(
    pulses: torch.Tensor, geo: Dict[str, object], device: torch.device
) -> Tuple[ManifoldLayer, Dict[str, object]]:
    """闭式拟合：监听态 v ≡ 0（合法驻留），门态 v = 唯一的 U' − G，引脚取多数派目标字节。"""
    u_listen, gate, u_next, z = geo["u_listen"], geo["gate"], geo["u_next"], geo["z"]
    uniq_listen = torch.unique(torch.cat([u_listen, u_next], dim=0), dim=0)
    uniq_gate, inv_gate = torch.unique(gate, dim=0, return_inverse=True)
    n_listen, n_gate = int(uniq_listen.shape[0]), int(uniq_gate.shape[0])

    delta = torus_diff(u_next, gate).to(torch.float32)
    acc = torch.zeros((n_gate, STAGE3_DIM), dtype=torch.float32, device=device)
    acc.index_add_(0, inv_gate, delta)
    cnt = torch.zeros((n_gate,), dtype=torch.float32, device=device)
    cnt.index_add_(0, inv_gate, torch.ones_like(inv_gate, dtype=torch.float32))
    v_gate = acc / cnt.unsqueeze(-1).clamp(min=1.0)

    counts = torch.zeros((n_gate, int(pulses.shape[0])), dtype=torch.float32, device=device)
    counts.index_put_((inv_gate, z), torch.ones_like(z, dtype=torch.float32), accumulate=True)
    pred = counts.argmax(dim=1).to(torch.int32)
    ambiguous = float((counts.gt(0.5).sum(dim=1) > 1).to(torch.float32).mean().item())

    layer = ManifoldLayer.from_tensors(
        torch.cat([uniq_listen, uniq_gate], dim=0),
        torch.cat(
            [
                torch.zeros((n_listen, STAGE3_DIM), dtype=torch.float32, device=device),
                clamp_v_int8(v_gate).to(torch.float32),
            ],
            dim=0,
        ),
        torch.cat(
            [
                torch.full((n_listen,), PinSpec.PIN_LISTEN, dtype=torch.int8, device=device),
                torch.full((n_gate,), PinSpec.PIN_OUTPUT, dtype=torch.int8, device=device),
            ]
        ),
        torch.cat(
            [torch.full((n_listen,), -1, dtype=torch.int32, device=device), pred]
        ),
        device=str(device),
    )
    stats = {
        "listen_experts": n_listen,
        "gate_experts": n_gate,
        "positions": int(z.shape[0]),
        "ambiguous_gate_rate": ambiguous,
        "gate_displacement_mean_abs": float(v_gate.abs().mean().item()),
    }
    # 半径 R = 8 的安全自检：真实门态坐标的核支撑必须恰好只有它自己（无串扰）。
    sample = uniq_gate[:: max(1, n_gate // 64)][:64]
    _, _, support = layer.query_radius(sample, STAGE3_RADIUS, max_k=2)
    stats["single_support_rate"] = float(
        (support.to(torch.float32).sum(dim=1) == 1).to(torch.float32).mean().item()
    )
    return layer, stats


def _stage3_machine(
    layer: ManifoldLayer, pulses: torch.Tensor, device: torch.device
) -> PenroseV2Machine:
    machine = PenroseV2Machine(
        dim=STAGE3_DIM,
        radius=STAGE3_RADIUS,
        device=str(device),
        num_symbols=int(pulses.shape[0]),
        pulse_amplitude=STAGE3_PULSE_AMPLITUDE,
    )
    machine.set_pulse_table(pulses)
    machine.m_base = layer
    machine.base = layer
    return machine


def _stage3_evaluate(
    machine: PenroseV2Machine, geo: Dict[str, object], limit: int
) -> Dict[str, object]:
    """逐位真实跑机：h ← U(x,y)，灌入 c，两拍后比对「门态吐出的预测字节」与真实 z。"""
    u_listen, u_next, c, z = geo["u_listen"], geo["u_next"], geo["c"], geo["z"]
    total = int(min(limit, int(z.shape[0])))
    hits = nav = vacuum = missing = 0
    for i in range(total):
        machine.reset_hidden()
        machine.bus.reset()
        machine.h = u_listen[i].clone()
        machine.push_input([int(c[i].item())])
        first = machine.tick()
        second = machine.tick()
        if second["emitted"] is not None and int(second["emitted"]) == int(z[i].item()):
            hits += 1
        if second["emitted"] is None:
            missing += 1
        if bool(first["vacuum_reset"]) or bool(second["vacuum_reset"]):
            vacuum += 1
        if bool((machine.h == u_next[i]).all().item()):
            nav += 1
    n = float(max(total, 1))
    return {
        "positions": total,
        "accuracy": hits / n,
        "navigation_exact_rate": nav / n,
        "vacuum_rate": vacuum / n,
        "no_emission_rate": missing / n,
    }


def _stage3_probes(layer: ManifoldLayer) -> torch.Tensor:
    """取该流形**真实门态坐标**的等距子样本作为合并探针（有非零位移，场保真可测）。"""
    gate = layer.u[layer.pin_type == PinSpec.PIN_OUTPUT]
    if gate.shape[0] == 0:
        return layer.u[:1]
    stride = max(1, int(gate.shape[0]) // STAGE3_PROBE_COUNT)
    return gate[::stride][:STAGE3_PROBE_COUNT]


def _stage3_continue(machine: PenroseV2Machine, symbols: Sequence[int]) -> Dict[str, object]:
    """从当前 h 继续灌入字节（不复位），每字节两拍，返回吐字与消耗计数。"""
    emitted: List[int] = []
    consumed = 0
    vacuum = 0
    for symbol in symbols:
        machine.push_input([int(symbol)])
        for _ in range(2):
            info = machine.tick()
            consumed += 1 if info["consumed"] is not None else 0
            vacuum += 1 if info["vacuum_reset"] else 0
            if info["emitted"] is not None:
                emitted.append(int(info["emitted"]))
            machine.bus.drain_tx()  # 及时取走 stdout，防止 64 槽 TX FIFO 写满触发背压停拍
    return {
        "emitted": emitted,
        "consumed": consumed,
        "vacuum": vacuum,
        "final_h": machine.h.clone(),
    }


def _stage3_run(
    machine: PenroseV2Machine, u_start: torch.Tensor, symbols: Sequence[int]
) -> Dict[str, object]:
    """从给定监听态冷启动跑一段字节（复位总线），返回 tick 数、吐字与终点态。"""
    machine.reset_hidden()
    machine.bus.reset()
    machine.h = u_start.clone()
    run = _stage3_continue(machine, symbols)
    run["ticks"] = 2 * len(symbols)
    return run


def _stage3_shortcut(
    machine: PenroseV2Machine,
    layer: ManifoldLayer,
    pulses: torch.Tensor,
    geo: Dict[str, object],
    device: torch.device,
) -> Dict[str, object]:
    """多步链跑通后把净位移写回 M_ctx，验证「m·2 拍 → 1 拍」的状态等价性与加速比。"""
    u_listen, c = geo["u_listen"], geo["c"]
    steps = STAGE3_SHORTCUT_STEPS
    chosen: Optional[Dict[str, object]] = None
    for start in range(min(64, int(c.shape[0]) - steps - 5)):
        symbols = [int(s) for s in c[start : start + steps].tolist()]
        if len(symbols) < steps:
            break
        run = _stage3_run(machine, u_listen[start], symbols)
        if run["consumed"] == steps and int(run["final_h"].abs().sum().item()) > 0:
            chosen = {"start": start, "symbols": symbols, "run": run}
            break
    if chosen is None:
        return {"status": "no_valid_chain"}

    start_h = u_listen[int(chosen["start"])].clone()
    end_h = chosen["run"]["final_h"]
    base_ticks = int(chosen["run"]["ticks"])
    raw = torus_diff(end_h, start_h).to(torch.int16) - pulses[chosen["symbols"][0]].to(torch.int16)
    v_short = (((raw + 128) % 256) - 128).to(torch.float32)

    fast = _stage3_machine(layer, pulses, device)
    fast.m_ctx_sess.add_or_merge(start_h.unsqueeze(0), v_short.unsqueeze(0))
    fast.reset_hidden()
    fast.bus.reset()
    fast.h = start_h.clone()
    fast.push_input([chosen["symbols"][0]])
    jump = fast.tick()
    state_exact = bool((fast.h == end_h).all().item())
    # 捷径那 1 拍按引擎语义只做「consume + 位移」（引脚触发顺序：LISTEN 分支不吐字），
    # 因此**不可能**也不应该与 base 链的吐字比对齐；这里如实记录被压缩掉的吐字序列，
    # 真正的等价性判据 = 终点状态逐分量全等 + 从该状态继续灌字节的吐字/状态完全一致。
    skipped = [int(s) for s in chosen["run"]["emitted"]]

    tail_start = int(chosen["start"]) + steps + 2
    tail = [int(s) for s in c[tail_start : tail_start + 4].tolist()]
    base_tail = _stage3_run(machine, end_h, tail) if tail else {"emitted": []}
    fast_tail = _stage3_continue(fast, tail) if tail else {"emitted": []}
    continuation_match = base_tail["emitted"] == fast_tail["emitted"]
    resume_state_match = bool((fast.h == machine.h).all().item())

    return {
        "status": "ok",
        "start_index": int(chosen["start"]),
        "steps": steps,
        "base_ticks": base_ticks,
        "shortcut_ticks": 1,
        "speedup": float(base_ticks),
        "state_exact": state_exact,
        "skipped_emissions": skipped,
        "jump_emitted_none": bool(jump["emitted"] is None),
        "continuation_match": bool(continuation_match),
        "resume_state_match": resume_state_match,
        "continuation_emitted": base_tail["emitted"],
        "shortcut_v_norm": float(v_short.norm().item()),
        "pass": bool(
            state_exact and continuation_match and resume_state_match and base_ticks > 1
        ),
    }


def _exp_3(device: torch.device) -> Dict[str, object]:
    """
    真实语料双领域：各自独立建流形 → 三法合并（direct_sum / average / schur）零遗忘对照 →
    多步链写回 M_ctx 的 1 拍捷径等价性与加速比。全部指标来自真实跑机输出，绝不合成。
    """
    report: Dict[str, object] = {
        "config": {
            "dim": STAGE3_DIM,
            "pulse_amplitude": STAGE3_PULSE_AMPLITUDE,
            "radius": STAGE3_RADIUS,
            "chunk_bytes": STAGE3_CHUNK_BYTES,
            "chunks": STAGE3_CHUNKS,
            "eval_positions": STAGE3_EVAL_POSITIONS,
            "shortcut_steps": STAGE3_SHORTCUT_STEPS,
        },
        "domains": {},
        "merge": {},
        "shortcut": {},
        "verdict": {},
    }
    pulses = make_hadamard_pulses(
        STAGE3_DIM, STAGE3_DIM, amplitude=STAGE3_PULSE_AMPLITUDE, device=device
    )
    layers: Dict[str, ManifoldLayer] = {}
    geos: Dict[str, Dict[str, object]] = {}
    evals: Dict[str, Dict[str, object]] = {}
    for domain in STAGE3_DOMAINS:
        train_path, val_path = _stage3_files(domain)
        corpus: Optional[Dict[str, object]] = None
        if train_path is None:
            corpus = _stage3_local_corpus(domain)
            if corpus is None:
                report["domains"][domain] = {
                    "status": "dataset_missing",
                    "root": os.path.join("workspace", "datasets", domain),
                }
                continue
            train_path, val_path = str(corpus["path"]), None
        train_stream = _stage3_read_stream(train_path, 0.0, 0.5)
        eval_stream = (
            _stage3_read_stream(val_path, 0.0, 1.0)
            if val_path is not None
            else _stage3_read_stream(train_path, 0.5, 1.0)
        )
        if len(train_stream) < 8 or len(eval_stream) < 8:
            report["domains"][domain] = {
                "status": "dataset_empty",
                "file": train_path,
                "train_bytes": len(train_stream),
                "eval_bytes": len(eval_stream),
            }
            continue
        started = time.time()
        geo = _stage3_geometry(pulses, train_stream, device)
        eval_geo = _stage3_geometry(pulses, eval_stream, device)
        layer, stats = _stage3_build_layer(pulses, geo, device)
        solo = _stage3_evaluate(
            _stage3_machine(layer, pulses, device), eval_geo, STAGE3_EVAL_POSITIONS
        )
        unigram = int(torch.bincount(geo["z"]).argmax().item())
        unigram_acc = float(
            (eval_geo["z"][:STAGE3_EVAL_POSITIONS] == unigram).to(torch.float32).mean().item()
        )
        row = dict(stats)
        row.update(
            {
                "status": "ok",
                "corpus_source": "dataset_bin" if corpus is None else "local_repo_files",
                "corpus_files": corpus["files"] if corpus is not None else [train_path],
                "corpus_sha256": corpus["sha256"] if corpus is not None else None,
                "train_file": train_path,
                "eval_file": val_path or train_path,
                "eval_disjoint_region": val_path is None,
                "file_bytes": int(os.path.getsize(train_path)),
                "train_bytes": len(train_stream),
                "eval_bytes": len(eval_stream),
                "distinct_train_bytes": int(torch.unique(geo["c"]).numel()),
                "unigram_symbol": unigram,
                "unigram_accuracy": unigram_acc,
                "solo": solo,
                "beats_unigram": bool(solo["accuracy"] > unigram_acc),
                "wall_seconds": round(time.time() - started, 3),
            }
        )
        report["domains"][domain] = row
        layers[domain] = layer
        geos[domain] = geo
        evals[domain] = eval_geo

    if len(layers) == 2:
        probes = {domain: _stage3_probes(layers[domain]) for domain in layers}
        schur = merge_schur_modulated(
            layers["math"], layers["code"], probes["math"], probes["code"], STAGE3_RADIUS
        )
        schur_layer = schur.pop("layer")
        table: Dict[str, object] = {
            "schur_diag": {
                key: schur[key]
                for key in (
                    "common_count",
                    "a_only",
                    "b_only",
                    "residual_a",
                    "residual_b",
                    "residual_a_full",
                    "residual_b_full",
                    "cross_leak_a",
                    "cross_leak_b",
                    "support_independent",
                    "saturation_rate",
                    "cond_number",
                    "p_shift_norm",
                    "q_shift_norm",
                )
            },
            "probes": {domain: int(probes[domain].shape[0]) for domain in probes},
            "methods": {},
        }
        # 三种合并法**逐层构造、评完立即释放**（峰值只驻留一层）；指标口径与同时驻留完全一致。
        builders = {
            "direct_sum": lambda: merge_direct_sum(layers["math"], layers["code"]),
            "average": lambda: merge_average(layers["math"], layers["code"]),
            "schur_modulated": lambda: schur_layer,
        }
        for name, build in builders.items():
            layer = build()
            machine = _stage3_machine(layer, pulses, device)
            row = {"experts": len(layer), "domains": {}}
            for domain in STAGE3_DOMAINS:
                if domain not in evals:
                    continue
                ev = _stage3_evaluate(machine, evals[domain], STAGE3_EVAL_POSITIONS)
                solo_acc = float(report["domains"][domain]["solo"]["accuracy"])
                ev["retention"] = ev["accuracy"] / solo_acc if solo_acc > 0 else 0.0
                row["domains"][domain] = ev
            table["methods"][name] = row
            del machine, layer
            if name == "schur_modulated":
                schur_layer = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
        table["min_retention"] = {
            name: min(row["domains"][d]["retention"] for d in row["domains"])
            if row["domains"]
            else 0.0
            for name, row in table["methods"].items()
        }
        report["merge"] = table
        target = "code" if "code" in layers else "math"
        report["shortcut"] = _stage3_shortcut(
            _stage3_machine(layers[target], pulses, device),
            layers[target],
            pulses,
            geos[target],
            device,
        )

    domains_ok = all(
        report["domains"].get(d, {}).get("status") == "ok" for d in STAGE3_DOMAINS
    )
    min_ret = report["merge"].get("min_retention", {})
    shortcut = report["shortcut"]
    report["verdict"] = {
        "both_domains_real": bool(domains_ok),
        "solo_beats_unigram": bool(
            domains_ok and all(report["domains"][d]["beats_unigram"] for d in STAGE3_DOMAINS)
        ),
        # 防「三法全为 0 保留率」的空洞通过：必须严格为正，且不劣于两个朴素法。
        "schur_best_min_retention": bool(min_ret)
        and float(min_ret.get("schur_modulated", 0.0)) > 0.0
        and float(min_ret.get("schur_modulated", 0.0))
        >= max(
            float(min_ret.get("direct_sum", 0.0)),
            float(min_ret.get("average", 0.0)),
        ),
        "shortcut_pass": bool(shortcut.get("pass", False)),
    }
    return report
