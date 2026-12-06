#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v2.2.1 远端 A100 六阶段验证主入口（薄 CLI）
=================================================
  python test_remote.py --stage 1   数学原理闭环（冷启动弹性插拍 + 多端合并 + 可逆抹除）
  python test_remote.py --stage 2   环面旋转位平面索引压测（大 N 召回率 / 读页数）
  python test_remote.py --stage 3   真实 math/code 字节流独立训练 + 舒尔补合并零遗忘
  python test_remote.py --stage 4   v2.1 四支柱定量验证（森林 / 半格 / 零碰撞 / 端到端）
  python test_remote.py --stage 5   v2.2 波包 W1..W4（全光谱 / 波粒统一 / 数学铁律 / 闭环）
  python test_remote.py --stage 6   v2.2.1 统一闭环引擎 + 波包代数三律 + v2.1 三 Bug 回归
  python test_remote.py --stage 7   v2.2.3 纯 stdin 时序波包（Gap 1）+ 上下文流形分叉（Gap 2）

实现按阶段拆分在 `tests/stage1..7.py`；本入口只负责参数解析、调度与 report.json 落盘。
本脚本只读取真实的模型输出并如实落盘，绝不注入任何合成状态或手工编造指标。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

import torch

from tests.common import REPORT_ROOT, _device
from tests.stage1 import _exp_1a, _exp_1b
from tests.stage2 import _exp_2
from tests.stage3 import _exp_3
from tests.stage4 import _exp_4
from tests.stage5 import _exp_5
from tests.stage6 import _exp_6
from tests.stage7 import _exp_7


def _sha256_of_self() -> str:
    import hashlib

    with open(os.path.abspath(__file__), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Penrose v2.0 三阶段远端验证入口")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2, 3, 4, 5, 6, 7])
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = _device(args.device)
    started = time.time()
    if args.stage == 1:
        payload: Dict[str, object] = {
            "stage": 1,
            "exp_1a": _exp_1a(device),
            "exp_1b": _exp_1b(device),
        }
        payload["stage_pass"] = bool(
            payload["exp_1a"]["all_pass"]
            and payload["exp_1b"]["unlearn"]["pass"]
            and payload["exp_1b"]["verdict"]["schur_precondition_satisfied"]
        )
    elif args.stage == 2:
        payload = {"stage": 2, "exp_2": _exp_2(device)}
        baseline = [
            case
            for case in payload["exp_2"]["cases"]
            if case["name"] == "iid_uniform_sparse_noise"
        ]
        payload["stage_pass"] = bool(
            all(
                case["variants"]["multi_view_margin0"]["recall"] >= 0.95
                for case in baseline
            )
            and all(
                case["variants"]["multi_view_margin0"]["leaf_size_invariant_ok"]
                for case in payload["exp_2"]["cases"]
            )
        )
    elif args.stage == 3:
        payload = {"stage": 3, "exp_3": _exp_3(device)}
        verdict = payload["exp_3"].get("verdict", {})
        payload["stage_pass"] = bool(
            verdict.get("both_domains_real")
            and verdict.get("solo_beats_unigram")
            and verdict.get("schur_best_min_retention")
            and verdict.get("shortcut_pass")
        )
    elif args.stage == 4:
        payload = {"stage": 4, "exp_4": _exp_4(device)}
        payload["stage_pass"] = bool(payload["exp_4"]["verdict"].get("all_pass", False))
    elif args.stage == 5:
        payload = {"stage": 5, "exp_5": _exp_5(device)}
        payload["stage_pass"] = bool(payload["exp_5"]["verdict"].get("all_pass", False))
    elif args.stage == 6:
        payload = {"stage": 6, "exp_6": _exp_6(device)}
        payload["stage_pass"] = bool(payload["exp_6"]["verdict"].get("all_pass", False))
    else:
        payload = {"stage": 7, "exp_7": _exp_7(device)}
        payload["stage_pass"] = bool(payload["exp_7"]["verdict"].get("all_pass", False))

    payload["_meta"] = {
        "script": os.path.basename(__file__),
        "script_sha256": _sha256_of_self(),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "wall_seconds": round(time.time() - started, 3),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    out_dir = args.out_dir or os.path.join(REPORT_ROOT, f"v2_stage{args.stage}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "report.json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print(
        json.dumps(
            {
                "stage": args.stage,
                "stage_pass": payload.get("stage_pass"),
                "device": str(device),
                "wall_seconds": payload["_meta"]["wall_seconds"],
                "report": out_path,
            },
            ensure_ascii=False,
        )
    )
    return 0 if payload.get("stage_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
