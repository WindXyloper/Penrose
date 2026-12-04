#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2.1 支柱 4 本地 CPU 冒烟：并半格三公理 + abc/bcd 交集差集 + 迁移/回撤/矛盾报警。"""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from penrose_v2.affine_semilattice import (  # noqa: E402
    canonicalize_constraint,
    intersect_affine_constraints,
)

D = 8


def _coords(n: int, dim: int = D) -> torch.Tensor:
    return (torch.eye(n, dim, dtype=torch.int8) * 16).to(torch.int8)


def v_map(constraint) -> dict:
    host = constraint.u.detach().cpu().numpy()
    vals = constraint.v_min_energy.detach().cpu().numpy()
    return {host[i].tobytes(): torch.from_numpy(vals[i].copy()) for i in range(host.shape[0])}


def v_of(constraint, coord_row: torch.Tensor) -> torch.Tensor:
    key = coord_row.detach().to(torch.int8).cpu().numpy().tobytes()
    return v_map(constraint)[key]


def field(constraint, weights: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    w = weights.reshape(1, -1).to(torch.float64)
    return constraint.field_with_coords(coords, w)[0]


def main() -> int:
    torch.manual_seed(0)
    u = _coords(4)
    y = torch.arange(1, D + 1, dtype=torch.float64)
    out: dict = {}

    w1 = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float64)
    w2 = torch.tensor([[0.0, 1.0, 1.0, 1.0]], dtype=torch.float64)

    c_a, _ = canonicalize_constraint(u, w1, y.reshape(1, -1))
    c_b, _ = canonicalize_constraint(u, w2, y.reshape(1, -1))

    # 1) abc / bcd 共性聚交集：0.4y / 0.2y
    cons, _ = intersect_affine_constraints(c_a, c_b)
    got = [v_of(cons, u[i]) for i in range(4)]
    err_cons = max(
        float((got[0] - 0.2 * y).abs().max()),
        float((got[1] - 0.4 * y).abs().max()),
        float((got[2] - 0.4 * y).abs().max()),
        float((got[3] - 0.2 * y).abs().max()),
    )
    out["consensus_err"] = err_cons

    # 2) 冲突个性：+y / -y
    c_b2, _ = canonicalize_constraint(u, w2, (-y).reshape(1, -1))
    opp, _ = intersect_affine_constraints(c_a, c_b2)
    shared = float((v_of(opp, u[1]) + v_of(opp, u[2])).abs().max())
    ea = float((v_of(opp, u[0]) - y).abs().max())
    ed = float((v_of(opp, u[3]) + y).abs().max())
    out["opposite_shared_zero"] = shared
    out["opposite_cat_err"] = ea
    out["opposite_dog_err"] = ed

    # 3) 交换律
    swapped, _ = intersect_affine_constraints(c_b, c_a)
    ma, mb = v_map(cons), v_map(swapped)
    out["commutative_max_abs"] = max(float((ma[k] - mb[k]).abs().max()) for k in ma if k in mb)

    # 4) 结合律（第三份约束落在新增专家 e 上）
    u5 = _coords(5)
    c_c, _ = canonicalize_constraint(u5, torch.tensor([[0.0, 0, 0, 1.0, 1.0]]), y.reshape(1, -1))
    left, _ = intersect_affine_constraints(cons, c_c)
    temp = intersect_affine_constraints(c_b, c_c)[0]
    right, _ = intersect_affine_constraints(c_a, temp)
    ml, mr = v_map(left), v_map(right)
    out["associative_max_abs"] = max(float((ml[k] - mr[k]).abs().max()) for k in ml if k in mr)

    # 5) 幂等律（A 喂 1000 遍）
    w_rep = w1.repeat(1000, 1)
    y_rep = y.reshape(1, -1).repeat(1000, 1)
    c_a_rep, diag_rep = canonicalize_constraint(u, w_rep, y_rep)
    idem, _ = intersect_affine_constraints(c_a_rep, c_b)
    mi, m1 = v_map(idem), v_map(cons)
    out["idempotent_max_abs"] = max(float((m1[k] - mi[k]).abs().max()) for k in m1 if k in mi)
    out["idempotent_rows_dedup"] = int(diag_rep["rows_dedup"])

    # 6) 单条新知零样本迁移：只给 cat 哺乳 → dog 场 = 2/3 y
    only_cat, _ = canonicalize_constraint(u, w1, y.reshape(1, -1))
    dog_field = field(only_cat, torch.tensor([0.0, 1.0, 1.0, 1.0]), u)
    out["transfer_dog_field_err"] = float((dog_field - (2.0 / 3.0) * y).abs().max())

    # 7) 反例自动回撤：cat +y / dog -y → 共享清零、各自分流
    cat_f, _ = canonicalize_constraint(u, w1, y.reshape(1, -1))
    dog_neg, _ = canonicalize_constraint(u, w2, (-y).reshape(1, -1))
    roll, _ = intersect_affine_constraints(cat_f, dog_neg)
    out["rollback_shared_zero"] = float((v_of(roll, u[1]) + v_of(roll, u[2])).abs().max())
    out["rollback_cat_field_err"] = float(
        (field(roll, torch.tensor([1.0, 1.0, 1.0, 0.0]), u) - y).abs().max()
    )
    out["rollback_dog_field_err"] = float(
        (field(roll, torch.tensor([0.0, 1.0, 1.0, 1.0]), u) + y).abs().max()
    )

    # 8) 真矛盾报警：同坐标强给相反目标
    p_pos, _ = canonicalize_constraint(u, torch.tensor([[1.0, 0, 0, 0]]), y.reshape(1, -1))
    p_neg, _ = canonicalize_constraint(u, torch.tensor([[1.0, 0, 0, 0]]), (-y).reshape(1, -1))
    _merge, diag_conf = intersect_affine_constraints(p_pos, p_neg)
    out["conflict_empty_intersection"] = bool(diag_conf["empty_intersection"])
    out["conflict_gap"] = float(diag_conf.get("conflict_gap", 0.0))

    verdict = {
        "consensus_ok": err_cons < 1e-5,
        "opposite_ok": shared < 1e-5 and ea < 1e-5 and ed < 1e-5,
        "commutative_ok": out["commutative_max_abs"] < 1e-5,
        "associative_ok": out["associative_max_abs"] < 1e-5,
        "idempotent_ok": out["idempotent_max_abs"] < 1e-5,
        "transfer_ok": out["transfer_dog_field_err"] < 1e-5,
        "rollback_ok": out["rollback_shared_zero"] < 1e-5
        and out["rollback_cat_field_err"] < 1e-5
        and out["rollback_dog_field_err"] < 1e-5,
        "conflict_ok": out["conflict_empty_intersection"],
    }
    out["verdict"] = verdict
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if all(verdict.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
