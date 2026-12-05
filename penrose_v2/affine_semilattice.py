#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.1 支柱 4 — 局部仿射子空间求交并半格
=============================================
把每份训练知识写成线性约束空间

    A = { V ∈ R^{K×D} : W_A V = Y_A }

「合并」即严格**求交** `A ⊕ B = A ∩ B`，并取唯一的最小能量解

    V* = argmin_{V ∈ A ∩ B} ||V||_F

由平凡线代即得三条代数铁律（无需任何超参、无需任何时序/数量权重）：

* **交换律（零时序）**：约束集与行的排列顺序无关；
* **结合律（增量 = 并行）**：`(A⊕B)⊕C` 与 `A⊕(B⊕C)` 都是同一组约束的拼接；
* **幂等律（零数量效应）**：`A⊕A = A`（同方向同右端的重复超平面在规范化阶段被彻底去重，
  因此重复喂养 1000 遍与 1 遍得到**逐字节相同**的设计矩阵）。

工程实现要点（全部零激活函数、零频次计数）：
  * 入参 `u` 的行按 `bytes` 字典序规范排序 → 输入样本顺序/排列差异被彻底消除；
  * 每行先做 L2 归一化（`w·V = y` 与 `c·w·V = c·y` 描述同一超平面）→ 重复次数与行尺度无关；
  * 同方向但右端矛盾的超平面**保留双行**并标记 `conflict_detected`，由最小二乘残差
    暴露真矛盾（`empty_intersection`），绝不静默覆盖；
  * 正交基账本 `Q` 只挂在训练/合并期，推理时可一键剥离回归纯 `(u, v)` 微专家。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_EPS = 1e-12


def _row_order(u: torch.Tensor) -> torch.Tensor:
    """按 `bytes` 字典序返回行排列（规范排序，消除一切输入顺序差异）。"""
    host = u.detach().to(torch.int8).cpu().numpy()
    order = sorted(range(int(host.shape[0])), key=lambda i: host[i].tobytes())
    return torch.as_tensor(order, dtype=torch.int64, device=u.device)


def _sorted_unique_rows(u: torch.Tensor) -> Tuple[torch.Tensor, List[bytes]]:
    """返回按 `bytes` 字典序去重排序后的坐标张量与对应 key 列表。"""
    host = u.detach().to(torch.int8).cpu().numpy()
    keys: Dict[bytes, int] = {}
    rows: List[np.ndarray] = []
    for i in range(int(host.shape[0])):
        key = host[i].tobytes()
        if key in keys:
            continue
        keys[key] = len(rows)
        rows.append(host[i])
    order = sorted(range(len(rows)), key=lambda i: rows[i].tobytes())
    if rows:
        out = np.stack([rows[i] for i in order], axis=0).astype(np.int8)
    else:
        out = np.zeros((0, int(u.shape[1])), dtype=np.int8)
    canon = [out[i].tobytes() for i in range(out.shape[0])]
    return torch.as_tensor(out, dtype=torch.int8, device=u.device), canon


class AffineLeafConstraint:
    """
    局部仿射约束的规范形（只依赖仿射子空间本身，与输入顺序/重复次数/括号顺序无关）。

    * `u`            : int8 [K, D]，规范排序后的微专家坐标
    * `q_basis`      : float64 [r, K]，行正交 (`Q Q^T = I_r`)
    * `rhs`          : float64 [r, D]，`R = Q V*`
    * `v_min_energy` : float64 [K, D]，唯一最小能量解 `V* = Q^T R`
    """

    def __init__(
        self,
        u: torch.Tensor,
        q_basis: torch.Tensor,
        rhs: torch.Tensor,
        v_min_energy: torch.Tensor,
    ) -> None:
        self.u = u.to(torch.int8)
        self.q_basis = q_basis.to(torch.float64)
        self.rhs = rhs.to(torch.float64)
        self.v_min_energy = v_min_energy.to(torch.float64)

    @property
    def num_experts(self) -> int:
        return int(self.u.shape[0])

    @property
    def rank(self) -> int:
        return int(self.q_basis.shape[0])

    def field(self, weights: torch.Tensor) -> torch.Tensor:
        """在给定权重行 `weights [n, K]` 下的线性场 `W V*`（推理口径，纯 `(u, v)`）。

        注意：`weights` 的列序必须与本对象 `u` 的行序（规范字典序）一致；若手中权重
        按外部坐标顺序排列，请改用 `field_with_coords`。
        """
        return weights.to(torch.float64) @ self.v_min_energy

    def field_with_coords(self, coords: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """按外部 `coords` 的行序对齐 `weights` 后计算线性场（与内部规范排序解耦）。"""
        host = coords.detach().to(torch.int8).cpu().numpy()
        own = self.u.detach().to(torch.int8).cpu().numpy()
        pos = {own[i].tobytes(): i for i in range(int(own.shape[0]))}
        cols = [pos[host[i].tobytes()] for i in range(int(host.shape[0]))]
        aligned = torch.zeros(
            (int(weights.shape[0]), self.num_experts), dtype=torch.float64, device=weights.device
        )
        aligned[:, torch.as_tensor(cols, dtype=torch.int64, device=weights.device)] = weights
        return aligned @ self.v_min_energy


def canonicalize_constraint(
    u: torch.Tensor,
    W: torch.Tensor,
    Y: torch.Tensor,
    svd_tol: float = 1e-5,
    conflict_tol: float = 1e-4,
) -> Tuple[AffineLeafConstraint, Dict[str, object]]:
    """把任意 `(u, W, Y)` 规范化为唯一的 `AffineLeafConstraint` 并返回诊断。"""
    diag: Dict[str, object] = {
        "rows_in": int(W.shape[0]),
        "rows_dropped_zero": 0,
        "rows_dedup": 0,
        "rows_conflict": 0,
        "rank": 0,
        "conflict_detected": False,
        "conflict_gap": 0.0,
        "max_abs_residual": 0.0,
    }
    order = _row_order(u)
    u_sorted = u.index_select(0, order).to(torch.int8)
    Wm = W.index_select(1, order).to(torch.float64)
    Ym = Y.to(torch.float64)
    K = int(Wm.shape[1])
    D = int(Ym.shape[1])
    device = u.device

    def _empty() -> AffineLeafConstraint:
        return AffineLeafConstraint(
            u_sorted,
            torch.zeros((0, K), dtype=torch.float64, device=device),
            torch.zeros((0, D), dtype=torch.float64, device=device),
            torch.zeros((K, D), dtype=torch.float64, device=device),
        )

    norm = Wm.norm(dim=1)
    keep = norm > _EPS
    diag["rows_dropped_zero"] = int((~keep).sum().item())
    Wm = Wm[keep] / norm[keep].unsqueeze(1)
    Ym = Ym[keep] / norm[keep].unsqueeze(1)
    if int(Wm.shape[0]) == 0:
        return _empty(), diag

    # 规范符号：每行首个绝对值 > 1e-6 的分量取正（同步翻转右端）
    for i in range(int(Wm.shape[0])):
        nz = torch.nonzero(Wm[i].abs() > 1e-6)
        if int(nz.numel()) > 0 and float(Wm[i, int(nz[0])].item()) < 0.0:
            Wm[i] = -Wm[i]
            Ym[i] = -Ym[i]

    # 完全重复的 (w, y) 行去重 → 幂等律（1000 遍 == 1 遍）
    key_host = np.round((torch.cat([Wm, Ym], dim=1) / 1e-6).cpu().numpy()).astype(np.int64)
    buckets: Dict[bytes, List[int]] = {}
    for i in range(int(Wm.shape[0])):
        buckets.setdefault(key_host[i].tobytes(), []).append(i)
    keep_rows = sorted(rows[0] for rows in buckets.values())
    diag["rows_dedup"] = int(int(Wm.shape[0]) - len(keep_rows))
    Wm = Wm[keep_rows]
    Ym = Ym[keep_rows]

    # 同方向但右端矛盾：保留双行，让最小二乘残差暴露真矛盾（绝不静默覆盖）
    dir_keys = np.round((Wm / 1e-6).cpu().numpy()).astype(np.int64)
    dir_buckets: Dict[bytes, List[int]] = {}
    for i in range(int(Wm.shape[0])):
        dir_buckets.setdefault(dir_keys[i].tobytes(), []).append(i)
    conflict_set: set = set()
    for rows in dir_buckets.values():
        if len(rows) < 2:
            continue
        block = Ym[rows]
        gap = float((block.max(dim=0).values - block.min(dim=0).values).abs().max().item())
        if gap > float(conflict_tol):
            diag["conflict_detected"] = True
            diag["conflict_gap"] = max(float(diag["conflict_gap"]), gap)
            conflict_set.update(int(r) for r in rows)
    if conflict_set:
        # 冲突行**绝不丢弃**：同一方向上右端矛盾意味着该方向本身不可同时满足，最小二乘会把
        # 矛盾原样暴露成残差（供上层触发 Deepen / Spawn），而其余方向的合法约束一条不少。
        # 旧实现 `Wm = Wm[sorted(conflict_set)]` 会把冲突行之外的全部合法约束整片蒸发。
        diag["rows_conflict"] = len(conflict_set)

    U, S, Vh = torch.linalg.svd(Wm, full_matrices=False)
    smax = float(S[0].item()) if int(S.numel()) else 0.0
    rank = int((S > float(svd_tol) * max(smax, _EPS)).sum().item())
    diag["rank"] = rank
    if rank == 0:
        return _empty(), diag

    Ur, Sr, Vhr = U[:, :rank], S[:rank], Vh[:rank]
    coef = (Ur.t() @ Ym) / Sr.unsqueeze(1)  # [r, D]
    v_star = Vhr.t() @ coef  # [K, D] 最小范数最小二乘解（唯一）
    diag["max_abs_residual"] = float((Wm @ v_star - Ym).abs().max().item())

    # 正交基规范形：对 Vhr^T 做 Householder QR 并令 R 对角取正（逐元素确定性）
    q_cols, r_up = torch.linalg.qr(Vhr.t())
    sgn = torch.sign(torch.diagonal(r_up))
    sgn[sgn == 0.0] = 1.0
    q_cols = q_cols * sgn.unsqueeze(0)
    q_basis = q_cols.t().contiguous()  # [r, K]
    rhs = q_basis @ v_star  # [r, D]
    v_min = q_basis.t() @ rhs  # [K, D]（Q Q^T = I_r ⇒ 最小能量解无需任何求逆）
    return AffineLeafConstraint(u_sorted, q_basis, rhs, v_min), diag


def intersect_affine_constraints(
    c_a: AffineLeafConstraint,
    c_b: AffineLeafConstraint,
    svd_tol: float = 1e-5,
    conflict_tol: float = 1e-3,
) -> Tuple[AffineLeafConstraint, Dict[str, object]]:
    """
    并半格核心合并算子 `A ⊕ B = A ∩ B`（取最小能量解）。

    真矛盾检测零超参：把 `A`、`B` 的约束行同时喂给 B 的最小二乘解，若任一侧
    残差超过 `conflict_tol`，说明两侧约束不可同时满足 → `empty_intersection = True`
    （通知上层触发 Deepen / Spawn / 弹性插拍，绝不静默覆盖）。
    """
    u_union, canon = _sorted_unique_rows(torch.cat([c_a.u, c_b.u], dim=0))
    pos = {key: i for i, key in enumerate(canon)}
    k_union = int(u_union.shape[0])
    device = u_union.device

    def _embed(constraint: AffineLeafConstraint) -> torch.Tensor:
        out = torch.zeros(
            (constraint.rank, k_union), dtype=torch.float64, device=device
        )
        if constraint.rank == 0:
            return out
        host = constraint.u.detach().to(torch.int8).cpu().numpy()
        cols = [pos[host[i].tobytes()] for i in range(int(host.shape[0]))]
        out[:, torch.as_tensor(cols, dtype=torch.int64, device=device)] = constraint.q_basis
        return out

    qa = _embed(c_a)
    qb = _embed(c_b)
    w_stack = torch.cat([qa, qb], dim=0)
    y_stack = torch.cat([c_a.rhs, c_b.rhs], dim=0)
    merged, diag = canonicalize_constraint(
        u_union, w_stack, y_stack, svd_tol=svd_tol, conflict_tol=conflict_tol
    )
    v = merged.v_min_energy
    res_a = float((qa @ v - c_a.rhs).abs().max().item()) if c_a.rank else 0.0
    res_b = float((qb @ v - c_b.rhs).abs().max().item()) if c_b.rank else 0.0
    diag["conflict_a"] = res_a
    diag["conflict_b"] = res_b
    diag["empty_intersection"] = bool(
        diag["conflict_detected"] or max(res_a, res_b) > float(conflict_tol)
    )
    return merged, diag


def _component_rows(
    row_dicts: Sequence[Dict[int, float]],
) -> List[List[int]]:
    """按「共享微专家」把观测行分成局部连通分量（每分量 O(k³) 独立求解）。"""
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for row in row_dicts:
        gids = sorted(row.keys())
        for gid in gids:
            find(gid)
        for gid in gids[1:]:
            union(gids[0], gid)
    groups: Dict[int, List[int]] = {}
    for idx, row in enumerate(row_dicts):
        root = find(sorted(row.keys())[0]) if row else -1
        groups.setdefault(root, []).append(idx)
    return [sorted(rows) for _root, rows in sorted(groups.items())]


def forest_affine_intersect(
    forest,
    u_obs: torch.Tensor,
    y_obs: torch.Tensor,
    conflict_tol: float = 1e-3,
    assign: bool = True,
) -> Dict[str, object]:
    """
    跨树联合求交：把每个观测在森林全部树中命中的微专家拼成一行约束 `W_forest(h) V = y`，
    再按「共享微专家」的局部连通分量独立求解最小能量解（每分量 O(k³)，永不全局膨胀）。

    代数上，浅树的共享微专家与深树的私有微专家同构于 `a, b, c, d` 窗口，因此
    单条新知 ⇒ 未见状态零样本涌现；反例 ⇒ 共享区精确清零且各自分流。
    """
    if u_obs.dim() == 1:
        u_obs = u_obs.unsqueeze(0)
    if y_obs.dim() == 1:
        y_obs = y_obs.unsqueeze(0)
    degenerate = {"per_component": [], "empty_intersection": False, "components": 0}

    # 全局微专家 id → (叶子下标, 叶内专家行号)；gid 编码与 `forest.route_weights` 严格一致
    leaves: List[object] = []
    gid_to_col: Dict[int, Tuple[int, int]] = {}
    for ti, tree in enumerate(forest.trees):
        for ordinal, (_path, node) in enumerate(tree.leaves()):
            leaf = node["leaf"]
            leaf_idx = len(leaves)
            leaves.append(leaf)
            for row in range(int(leaf.u_view.shape[0])):
                gid_to_col[forest.expert_gid(ti, ordinal, row)] = (leaf_idx, row)

    row_dicts = forest.route_weights(u_obs)
    if not row_dicts or all(len(r) == 0 for r in row_dicts):
        return degenerate

    comps = _component_rows(row_dicts)
    old_v = [leaf.v.clone() for leaf in leaves]  # type: ignore[attr-defined]
    report: Dict[str, object] = {"per_component": [], "empty_intersection": False, "components": len(comps)}
    for comp in comps:
        gids = sorted({gid for idx in comp for gid in row_dicts[idx].keys()})
        col_of = {gid: k for k, gid in enumerate(gids)}
        w = torch.zeros((len(comp), len(gids)), dtype=torch.float64, device=u_obs.device)
        for local, idx in enumerate(comp):
            for gid, value in row_dicts[idx].items():
                w[local, col_of[gid]] = float(value)
        y = y_obs.index_select(0, torch.as_tensor(comp, dtype=torch.int64, device=u_obs.device))
        coords = torch.zeros((len(gids), int(u_obs.shape[1])), dtype=torch.int8, device=u_obs.device)
        for gid, k in col_of.items():
            leaf_idx, row = gid_to_col[gid]
            base = leaves[leaf_idx].u  # type: ignore[attr-defined]
            coords[k] = base[row]
        constraint, diag = canonicalize_constraint(coords, w, y.to(torch.float64), conflict_tol=conflict_tol)
        diag["gids"] = [int(g) for g in gids]
        diag["rows"] = len(comp)
        diag["empty_intersection"] = bool(
            diag["conflict_detected"]
            or float(diag["max_abs_residual"]) > float(conflict_tol)
        )
        report["per_component"].append(diag)
        if bool(diag["empty_intersection"]):
            report["empty_intersection"] = True
        if not assign:
            continue
        # `canonicalize_constraint` 内部按坐标字节序 `_row_order` **重排**了列序，因此原第 k 列
        # 在 `constraint.v_min_energy` 里的行号严格是逆置换 `inv_order[k]`。
        # 绝不能用 `u` 字节串字典反查：跨树森林里不同树的叶子代表坐标极易逐字节相同
        # （未被该树切分的维一律填 0），字典键会互相覆盖 ⇒ 张冠李戴写回、MSE 反而炸大
        # （Stage-6 E4 的 err 15.5 → 51.0 根因，洞见 51-a）。
        order = _row_order(coords)
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(
            int(order.numel()), dtype=torch.int64, device=order.device
        )
        for gid, k in col_of.items():
            leaf_idx, row = gid_to_col[gid]
            j = int(inv_order[k].item())
            leaves[leaf_idx].v[row] = constraint.v_min_energy[j].to(torch.float32)  # type: ignore[attr-defined]
    if assign:
        total_change = 0.0
        for leaf, before in zip(leaves, old_v):
            after = leaf.v  # type: ignore[attr-defined]
            if before.shape == after.shape and before.numel():
                total_change = max(total_change, float((after - before).abs().max().item()))
        report["max_v_change"] = total_change
    report["expert_ids"] = len(leaves)
    return report


def hierarchical_forest_solve(
    forest,
    u_obs: torch.Tensor,
    y_obs: torch.Tensor,
    conflict_tol: float = 1e-3,
) -> Dict[str, object]:
    """
    浅-深分层求交（缺口 4A 预置）：浅树先吸收共性偏置，纯局部残差下放给更深层树。

    与 `forest_affine_intersect` 的区别：本方法逐层贪心固定，锁死单叶 `O(k³)` 规模，
    适用于超大森林的批量重算；小规模下二者数值一致（Exp D3 以联合求交为主路径）。
    """
    from .bitplane_forest import ResidualBitPlaneForest

    order = sorted(range(len(forest.trees)), key=lambda i: forest.trees[i].depth)
    residual = y_obs.to(torch.float64)
    layers: List[Dict[str, object]] = []
    for ti in order:
        tree = forest.trees[ti]
        sub = ResidualBitPlaneForest(forest.dim, shifts=forest.shifts)
        sub.trees = [tree]
        diag = forest_affine_intersect(sub, u_obs, residual, conflict_tol=conflict_tol)
        field, _ = tree.forward(u_obs, quantize_v=False)
        residual = residual - field.to(torch.float64)
        layers.append(
            {
                "tree": int(ti),
                "depth": int(tree.depth),
                "split_dims": [int(d) for d in tree.split_dims],
                "max_abs_residual": float(residual.abs().max().item()),
                "empty_intersection": bool(diag.get("empty_intersection", False)),
            }
        )
    return {
        "layers": layers,
        "final_max_abs_residual": float(residual.abs().max().item()),
        "empty_intersection": any(layer["empty_intersection"] for layer in layers),
    }
