#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.0 — 冷启动弹性插拍训练器
===================================
零人工中间坐标：唯一预置是原点处 1 颗 `<listen>` 基态微专家。所有中间坐标都落在
**与全部输入脉冲严格正交的空闲正交子空间** $\mathcal{S}_\perp$ 上（由 Hadamard 正交基
中未被脉冲领用的那些行张成），因此跨路径的栅极坐标在数学上不可能碰撞：

    栅极 G = U + e(c)  ⟹  投影到 S_perp 得 U、投影到脉冲子空间得 e(c)
    ⟹  G₁ = G₂  ⟺  U₁ = U₂ 且 c₁ = c₂        （正交直和分解的唯一性）

状态坐标按「剩余需求集合」做结构哈希合并（Moore 机最小化）自动生长：需求完全一致的
分支合并成同一颗微专家，需求冲突的分支自动分叉到不同空闲正交坐标 —— 这就是「冲突
驱动弹性插拍」的最小实现，不需要任何人工前缀编码，也不引入位置加权魔数。

三个算子：
  * `detect_branch_conflict`：同一坐标在同一脉冲下要求互相冲突的位移 → 单跳自由度不足；
  * `solve_local_field_ridge`：对轨迹所经微专家做 L2 正则闭式求解（免梯度）；
  * `elastic_insert_and_relax`：检测冲突 → 弹性伸展出零冲突状态图 → 岭回归松弛 → 端到端验证。
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .manifold_store import ManifoldLayer, PinSpec
from .mpu_engine import PenroseV2Machine
from .torus_math import (
    V_MAX,
    clamp_v_int8,
    isotropic_kernel_weights,
    make_hadamard_pulses,
    split_orthogonal_basis,
    torus_add,
    torus_diff,
)

_EPS = 1e-6



def _key(coord: torch.Tensor) -> bytes:
    return coord.detach().to(torch.int8).cpu().numpy().tobytes()


def _free_state_pool(
    free_rows: torch.Tensor, amplitude: int, device: torch.device, needed: int = 1
) -> torch.Tensor:
    """
    把空闲正交行组合成候选状态坐标池 int8 [M, D]，第 0 颗恒为原点（空组合）。

    * 只按需生成 `needed` 颗（组合数在低幅值 + 高维下会爆炸到 10^8 级，必须惰性枚举）；
    * 组合基数 m 完全由 int8 唯一硬界推出（零魔数）：最坏单拍折叠位移 (2m+1)·A 必须
      ≤ 127，故 m = floor((127/A − 1) / 2)，再由 while 兜底回退；
    * 任意两个不同坐标的环面距离恒 ≥ ‖e(c)‖ = A·√D（Hadamard 行两两正交且每个元素
      幅值均为 A），因此 R = A·√D / 2 天然使得每颗微专家独占自身靶心、互不污染。
    """
    dim = int(free_rows.shape[1])
    amp = int(max(1, amplitude))
    need = max(1, int(needed))
    max_set = max(1, int((float(V_MAX) / float(amp) - 1.0) / 2.0))
    while max_set > 1 and (2 * max_set + 1) * amp > V_MAX:
        max_set -= 1
    rows = int(free_rows.shape[0])
    pool: List[torch.Tensor] = [torch.zeros(dim, dtype=torch.int8, device=device)]
    if need <= 1:
        return torch.stack(pool)
    for size in range(1, min(max_set, rows) + 1):
        for combo in combinations(range(rows), size):
            acc = torch.zeros(dim, dtype=torch.int32, device=device)
            for j in combo:
                acc = acc + free_rows[j].to(torch.int32)
            pool.append(acc.to(torch.int8))
            if len(pool) >= need:
                return torch.stack(pool)
    return torch.stack(pool)


def _canonical_state_tree(
    samples: Sequence[Dict[str, object]],
) -> Tuple[tuple, Dict[tuple, Dict[int, tuple]]]:
    """
    自底向上按「剩余需求集合」做结构哈希（Moore 机最小化），返回 (根节点, 子节点表)。

    * 叶 `("out", y)`：该坐标必须吐出符号 y → 绑定 `PIN_OUTPUT`；
    * 内部 `("node", ((symbol, child), ...))`：该坐标还需继续吃入 → 绑定 `PIN_LISTEN`；
    * 结构相等 ⟹ 同一 tuple key ⟹ 复用同一颗微专家（后续需求一致，合并零风险）；
      结构不等 ⟹ 自动分叉到不同空闲正交坐标（需求冲突，正是弹性插拍要拆开的分支）。
    """
    children_of: Dict[tuple, Dict[int, tuple]] = {}

    def build(entries: Sequence[Tuple[Tuple[int, ...], int]]) -> tuple:
        pending = [(rest, out) for rest, out in entries if len(rest) > 0]
        if not pending:
            outs = sorted({int(out) for _, out in entries})
            if len(outs) != 1:
                raise _PlanError(
                    f"同一状态被要求吐出多个不同符号 {outs}（任务本身自相矛盾）"
                )
            return ("out", outs[0])
        groups: Dict[int, List[Tuple[Tuple[int, ...], int]]] = {}
        for rest, out in pending:
            groups.setdefault(int(rest[0]), []).append((rest[1:], out))
        key = ("node", tuple(sorted((sym, build(items)) for sym, items in groups.items())))
        children_of.setdefault(key, {sym: child for sym, child in key[1]})
        return key

    root = build(
        [(tuple(int(x) for x in s["inputs"]), int(s["output"])) for s in samples]
    )
    return root, children_of


def _allocate_coordinates(
    root: tuple, children_of: Dict[tuple, Dict[int, tuple]], pool: torch.Tensor
) -> Tuple[Dict[tuple, torch.Tensor], List[tuple]]:
    """按广度优先把状态图铺到空闲正交坐标池上，根恒取池首（原点），零人工编号。"""
    coords: Dict[tuple, torch.Tensor] = {}
    order: List[tuple] = []
    queue: List[tuple] = [root]
    while queue:
        key = queue.pop(0)
        if key in coords:
            continue
        if len(order) >= int(pool.shape[0]):
            raise _PlanError(
                f"空闲正交坐标池仅 {int(pool.shape[0])} 颗，承载不下该任务所需的 "
                f"{len(children_of) + 1} 个轨迹状态（可提高维度或降低脉冲幅值以扩容）"
            )
        coords[key] = pool[len(order)]
        order.append(key)
        if key[0] == "node":
            queue.extend(child for _, child in key[1])
    return coords, order


def _trajectory_from_automaton(
    samples: Sequence[Dict[str, object]],
    root: tuple,
    children_of: Dict[tuple, Dict[int, tuple]],
    coords: Dict[tuple, torch.Tensor],
    pulse_table: torch.Tensor,
) -> Tuple[List[Dict[str, object]], Dict[bytes, Tuple[int, int]]]:
    """
    把状态图展开成去重后的逐拍需求表与引脚角色表（同一需求只保留一拍）。

    每个字符消耗两拍：`U → U + e(c)`（瞬态脉冲拍）与 `G → 下一状态`（折叠拍）；
    终态叶再补一拍折返原点，保证吐完即离开靶心、不口吃。
    """
    dim = int(pulse_table.shape[1])
    zero = torch.zeros(dim, dtype=torch.int8, device=pulse_table.device)
    ticks: Dict[bytes, Dict[str, object]] = {}
    roles: Dict[bytes, Tuple[int, int]] = {}
    for sample in samples:
        key = root
        for symbol in [int(x) for x in sample["inputs"]]:
            h = coords[key]
            gate = torus_add(h, pulse_table[symbol])
            pulse_tick = {
                "h": h,
                "next": gate,
                "consumed": symbol,
                "pulse": pulse_table[symbol],
            }
            ticks.setdefault(_key(h) + bytes([1]) + bytes([symbol]), pulse_tick)
            roles.setdefault(_key(h), (PinSpec.PIN_LISTEN, -1))
            child = children_of[key][symbol]
            fold_tick = {"h": gate, "next": coords[child], "consumed": None}
            ticks.setdefault(_key(gate) + bytes([0]), fold_tick)
            key = child
        if key[0] != "out":
            raise _PlanError("样本输入长度不一致，无法共用同一张状态图")
        leaf = coords[key]
        roles.setdefault(_key(leaf), (PinSpec.PIN_OUTPUT, int(key[1])))
        ticks.setdefault(_key(leaf) + bytes([2]), {"h": leaf, "next": zero, "consumed": None})
    return list(ticks.values()), roles



def detect_branch_conflict(
    ticks: Sequence[Dict[str, object]], rel_tol: float = 1e-3
) -> List[Dict[str, object]]:
    """
    检测单跳自由度不足：同一坐标在同一下一拍需求下出现互相冲突的**基础位移**需求。

    `基础位移` = 目标位移 − 本拍输入脉冲（脉冲由瞬态微专家承担，不占底座自由度）。
    冲突口径为相对残差 ‖d₁−d₂‖ > rel_tol · max(‖d₁‖, ‖d₂‖, 1)，不引入绝对值魔数。
    """
    groups: Dict[bytes, List[Tuple[torch.Tensor, Optional[int]]]] = {}
    for tick in ticks:
        h = tick["h"]
        delta = torus_diff(tick["next"], h).to(torch.float32)
        consumed = tick["consumed"]
        if consumed is not None:
            pulse = tick.get("pulse")
            if pulse is None:
                continue
            delta = delta - pulse.to(torch.float32)
        groups.setdefault(_key(h), []).append((delta, consumed))
    conflicts: List[Dict[str, object]] = []
    for key, entries in groups.items():
        if len(entries) < 2:
            continue
        worst = 0.0
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                d1, d2 = entries[i][0], entries[j][0]
                scale = max(float(d1.norm().item()), float(d2.norm().item()), 1.0)
                rel = float((d1 - d2).norm().item() / scale)
                worst = max(worst, rel)
        if worst > rel_tol:
            coord = torch.tensor(list(key), dtype=torch.uint8).to(torch.int8).tolist()
            conflicts.append(
                {
                    "coordinate": coord,
                    "distinct_requirements": len(entries),
                    "worst_relative_residual": worst,
                }
            )
    return conflicts


class _PlanError(RuntimeError):
    """轨迹规划不可行（坐标碰撞 / 角色冲突 / 位移超出 int8 硬界）。"""


def _build_plan(
    samples: Sequence[Dict[str, object]],
    dim: int,
    num_symbols: int,
    amplitude: int,
    device: torch.device,
) -> Dict[str, object]:
    """
    按给定脉冲幅度展开全部样本轨迹，校验唯一性并给出零魔数半径 R = min_sep/2。

    坐标来源严格只有两处，绝无位置加权前缀和之类的人工编码：
      ① 输入脉冲行 `e(c)`（Hadamard 行 1..V，静态、与位置无关）；
      ② 空闲正交行张成的状态坐标池（与全部脉冲严格正交）。
    """
    for sample in samples:
        if not [int(x) for x in sample["inputs"]]:
            raise _PlanError("样本输入为空")
    try:
        _, free_rows = split_orthogonal_basis(
            dim, num_symbols, amplitude=amplitude, device=device
        )
    except ValueError as exc:
        raise _PlanError(f"维度 {dim} 无法构造 Hadamard 正交基: {exc}") from exc
    pulse_table = make_hadamard_pulses(num_symbols, dim, amplitude=amplitude, device=device)
    root, children_of = _canonical_state_tree(samples)
    needed = len(children_of) + len({int(s["output"]) for s in samples}) + 1
    pool = _free_state_pool(free_rows, amplitude, device, needed)
    coord_of_state, _ = _allocate_coordinates(root, children_of, pool)
    ticks, role_map = _trajectory_from_automaton(
        samples, root, children_of, coord_of_state, pulse_table
    )
    for tick in ticks:
        delta = torus_diff(tick["next"], tick["h"]).to(torch.float32)
        if tick["consumed"] is not None:
            delta = delta - tick["pulse"].to(torch.float32)
        if float(delta.abs().max().item()) > float(V_MAX):
            raise _PlanError(f"脉冲幅度 {amplitude} 使单拍基础位移超出 int8 硬界")
    coord_map: Dict[bytes, torch.Tensor] = {}
    for tick in ticks:
        for slot in ("h", "next"):
            coord_map.setdefault(_key(tick[slot]), tick[slot])
    for key in role_map:
        if key not in coord_map:
            raise _PlanError("引脚坐标未出现在任何轨迹拍上")
    conflicts = detect_branch_conflict(ticks)
    if conflicts:
        raise _PlanError(f"插拍后仍存在 {len(conflicts)} 处分支冲突")
    coords = torch.stack(list(coord_map.values()))
    sep = _min_pairwise_distance(coords)
    if sep <= 0.0:
        raise _PlanError("不同轨迹坐标在环面上发生碰撞")
    return {
        "pulse_table": pulse_table,
        "ticks": ticks,
        "role_map": role_map,
        "coords": coords,
        "min_separation": sep,
        "radius": 0.5 * sep,
        "amplitude": int(amplitude),
        "num_states": len(coord_of_state),
    }



def _min_pairwise_distance(coords: torch.Tensor) -> float:
    if coords.shape[0] < 2:
        return float("inf")
    delta = torus_diff(coords[:, None, :], coords[None, :, :]).to(torch.float32)
    dist = delta.pow(2).sum(dim=-1).sqrt()
    dist = dist + torch.eye(coords.shape[0], device=coords.device) * 1e6
    return float(dist.min().item())


def solve_local_field_ridge(
    machine: PenroseV2Machine,
    ticks: Sequence[Dict[str, object]],
    radius: Optional[float] = None,
    ridge_lambda: float = 1e-3,
    max_k: Optional[int] = None,
) -> Dict[str, float]:
    """
    对轨迹所经微专家做一次闭式岭回归，免梯度定出全部连续位移 v。

    线性系统：A[t, i] = w_i(h_t)，A·V = Y，Y[t] = 目标位移 − 本拍输入脉冲。
    闭式解 (AᵀA + λI) V = AᵀY 逐维共享同一 Gram 矩阵，故一次 `torch.linalg.solve`
    即可同时解出 D 个维度。
    """
    layer = machine.m_base
    radius = machine.radius if radius is None else float(radius)
    max_k = machine.max_k if max_k is None else int(max_k)
    dim = layer.dim
    hs = torch.stack([tick["h"] for tick in ticks]).to(torch.int8).to(layer.device)
    nxt = torch.stack([tick["next"] for tick in ticks]).to(torch.int8).to(layer.device)
    rows = int(hs.shape[0])
    cols = len(layer)
    idx, delta, mask = layer.query_radius(hs, radius, max_k=max_k)
    weights = isotropic_kernel_weights(delta, radius) * mask.to(torch.float32)
    design = torch.zeros((rows, cols), dtype=torch.float32, device=layer.device)
    design.scatter_add_(1, idx, weights)
    target = torus_diff(nxt, hs).to(torch.float32)
    for row, tick in enumerate(ticks):
        if tick["consumed"] is not None:
            target[row] = target[row] - tick["pulse"].to(torch.float32)
    gram = design.transpose(0, 1) @ design + float(ridge_lambda) * torch.eye(
        cols, device=layer.device
    )
    solved = torch.linalg.solve(gram, design.transpose(0, 1) @ target)
    resid = float((design @ solved - target).abs().max().item())
    layer.v = clamp_v_int8(solved).to(torch.float32)
    return {
        "rows": float(rows),
        "experts": float(cols),
        "max_abs_residual": resid,
        "ridge_lambda": float(ridge_lambda),
        "radius": float(radius),
    }




def _naive_answer_coords(
    num_symbols: int, dim: int, amplitude: int, device: torch.device
) -> torch.Tensor:
    """基线答案锚点：直接取空闲正交行（与全部输入脉冲严格正交、彼此互不相同）。"""
    try:
        _, free_rows = split_orthogonal_basis(
            dim, num_symbols, amplitude=amplitude, device=device
        )
    except ValueError:
        return make_hadamard_pulses(
            num_symbols, dim, amplitude=amplitude, device=device
        )
    if int(free_rows.shape[0]) < int(num_symbols):
        return make_hadamard_pulses(
            num_symbols, dim, amplitude=amplitude, device=device
        )
    return free_rows[: int(num_symbols)]


def _naive_ticks(
    samples: Sequence[Dict[str, object]],
    pulse_table: torch.Tensor,
    answer_coords: torch.Tensor,
) -> List[Dict[str, object]]:
    """
    零中间态基线（单跳自由度不足的实证样本）：脉冲把原点推到 e(c)，下一拍立刻折返原点；
    读完最后一个字符后从 e(c_K) 直跳答案锚点。

    这条基线故意不设任何中间状态，用于让 `detect_branch_conflict` 真实暴露冲突：同一个
    栅极 `e(c)` 既被要求折返原点（序列中途）又被要求跳到答案（序列终点），两种位移需求
    互相冲突 —— 这正是弹性插拍必须拆开的分支。
    """
    dim = int(pulse_table.shape[1])
    zero = torch.zeros(dim, dtype=torch.int8, device=pulse_table.device)
    ticks: List[Dict[str, object]] = []
    for sample in samples:
        inputs = [int(x) for x in sample["inputs"]]
        for position, symbol in enumerate(inputs):
            gate = torus_add(zero, pulse_table[symbol])
            ticks.append(
                {"h": zero, "next": gate, "consumed": symbol, "pulse": pulse_table[symbol]}
            )
            terminal = int(sample["output"]) if position + 1 == len(inputs) else None
            target = zero if terminal is None else answer_coords[terminal]
            ticks.append({"h": gate, "next": target, "consumed": None})
    return ticks



def evaluate(
    machine: PenroseV2Machine,
    samples: Sequence[Dict[str, object]],
    max_ticks: int = 64,
    stall_after: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """端到端量化推理验证：逐样本跑完整回合，比对 stdout 与目标符号。"""
    results: List[Dict[str, object]] = []
    for sample in samples:
        episode = machine.run_episode(
            [int(x) for x in sample["inputs"]],
            max_ticks=max_ticks,
            stall_after=stall_after,
        )
        target = int(sample["output"])
        results.append(
            {
                "inputs": [int(x) for x in sample["inputs"]],
                "target": target,
                "emitted": episode["emitted"],
                "ok": episode["emitted"] == [target],
                "ticks": episode["ticks"],
                "final_h": episode["final_h"],
                "stall_records": episode["stall_records"],
            }
        )
    passed = sum(1 for r in results if r["ok"])
    return {
        "accuracy": passed / max(len(results), 1),
        "all_pass": passed == len(results),
        "passed": passed,
        "total": len(results),
        "results": results,
    }


def elastic_insert_and_relax(
    machine: PenroseV2Machine,
    samples: Sequence[Dict[str, object]],
    ridge_lambda: float = 1e-3,
    amplitudes: Sequence[int] = (32, 28, 24, 20, 16, 12, 8, 6, 4),
    max_ticks: int = 64,
    stall_after: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """
    冷启动弹性松弛主入口：冲突检测 -> 弹性伸展出零冲突状态图 -> 岭回归定 v -> 端到端验证。

    输出报告包含：插拍前后冲突数、脉冲幅值选择、最小坐标间距、半径（= 间距/2，
    零魔数）、微专家数与引脚统计、岭回归残差、逐样本量化推理结果。
    """
    dim = machine.dim
    device = machine.device
    symbols = {int(x) for sample in samples for x in sample["inputs"]}
    symbols |= {int(sample["output"]) for sample in samples}
    num_symbols = max(symbols) + 1

    probe_amplitude = int(amplitudes[0])
    probe_table = make_hadamard_pulses(
        num_symbols, dim, amplitude=probe_amplitude, device=device
    )
    naive_conflicts = detect_branch_conflict(
        _naive_ticks(
            samples,
            probe_table,
            _naive_answer_coords(num_symbols, dim, probe_amplitude, device),
        )
    )

    best: Optional[Dict[str, object]] = None
    rejects: List[Dict[str, object]] = []
    for amplitude in amplitudes:
        try:
            plan = _build_plan(samples, dim, num_symbols, int(amplitude), device)
        except _PlanError as exc:
            rejects.append({"amplitude": int(amplitude), "reason": str(exc)})
            continue
        if best is None or float(plan["min_separation"]) > float(best["min_separation"]):
            best = plan
    if best is None:
        raise _PlanError(f"全部脉冲幅值候选均不可行: {rejects}")

    coords = best["coords"]
    count = int(coords.shape[0])
    pin_type = torch.full((count,), PinSpec.PIN_NONE, dtype=torch.int8, device=device)
    pin_symbol = torch.full((count,), -1, dtype=torch.int32, device=device)
    row_of = {_key(coords[i]): i for i in range(count)}
    for key, (ptype, psym) in best["role_map"].items():
        row = row_of[key]
        pin_type[row] = int(ptype)
        pin_symbol[row] = int(psym)

    layer = ManifoldLayer(dim, device=str(device))
    layer.add_or_merge(
        coords, torch.zeros_like(coords, dtype=torch.float32), pin_type, pin_symbol
    )
    machine.m_base = layer
    machine.base = layer
    machine.set_pulse_table(best["pulse_table"])
    machine.radius = float(best["radius"])

    fit = solve_local_field_ridge(machine, best["ticks"], ridge_lambda=ridge_lambda)
    verdict = evaluate(machine, samples, max_ticks=max_ticks, stall_after=stall_after)
    return {
        "radius": machine.radius,
        "pulse_amplitude": int(best["amplitude"]),
        "min_separation": float(best["min_separation"]),
        "num_experts": len(layer),
        "num_ticks": len(best["ticks"]),
        "conflicts_before_extrusion": naive_conflicts,
        "conflicts_after_extrusion": detect_branch_conflict(best["ticks"]),
        "ridge": fit,
        "verdict": verdict,
        "amplitude_rejects": rejects,
        "pins": layer.pin_summary(),
    }
