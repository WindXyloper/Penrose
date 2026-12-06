#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage-7 T1 定点复核（临时）：引脚几何修正后，真机必须与 int8 预演逐条一致（6/6）。"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tests import stage7 as S


def main() -> int:
    t1 = S._s7_t1(torch.device("cpu"))
    print("[T1] audit_exact:", t1["audit_exact"], " machine exact:", t1["machine"]["exact"])
    print("[T1] frames_ok:", t1["machine"]["frames_ok"])
    for rec in t1["machine"]["records"]:
        print("   ", rec)
    print("[T1] pass:", t1["pass"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
