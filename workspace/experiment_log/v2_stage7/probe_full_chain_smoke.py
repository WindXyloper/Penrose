#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage-7 全链路冒烟（临时）：T1–T4 全走一遍 + report JSON 序列化校验（极小步数）。"""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tests import stage7 as S

S.S7_TRAINER_KWARGS.update(
    {
        "num_packets": 8,
        "steps_continuous": 30,
        "steps_quantized": 5,
        "log_every": 0,
        "verbose": False,
    }
)


def main() -> int:
    payload = S._exp_7(torch.device("cpu"))
    payload["_meta"] = {"device": "cpu", "smoke": True}
    with open(os.path.join(ROOT, "workspace", "_tmp", "s7_full_smoke.json"), "w", encoding="utf-8") as h:
        json.dump(payload, h, ensure_ascii=False, indent=2)
    print("[smoke] verdict:", payload["verdict"])
    print("[smoke] T1 machine exact:", payload["T1_order_sensitivity"]["machine"]["exact"])
    print("[smoke] T1 frames_ok:", payload["T1_order_sensitivity"]["machine"]["frames_ok"])
    print("[smoke] T2 held exact:", payload["T2_compositional_generalization"]["held_out"]["exact"])
    print("[smoke] T3 sweep:", payload["T3_context_bifurcation"]["perturbation_sweep"])
    print("[smoke] T4:", {k: v for k, v in payload["T4_zero_frequency_zero_order"].items() if k != "description"})
    print("[smoke] JSON-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
