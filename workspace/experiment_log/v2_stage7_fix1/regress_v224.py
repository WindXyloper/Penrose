#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2.2.4 零回归驱动：顺序跑 Stage 1/2/4/5/6（CPU），报告落到 regression_v2_2_4/。

与 `regress_v223.py` 完全相同，只把输出目录改成 v2.2.4 自己的归档夹，
**不覆盖** v2.2.3 的零回归基线证据（`v2_stage7/regression_v2_2_3/`）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = r"F:\Penrose"
OUT = os.path.join(ROOT, "workspace", "experiment_log", "v2_stage7_fix1", "regression_v2_2_4")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for stage in (1, 2, 4, 5, 6):
        target = os.path.join(OUT, f"stage{stage}")
        os.makedirs(target, exist_ok=True)
        log = os.path.join(OUT, f"stage{stage}.log")
        with open(log, "w", encoding="utf-8") as handle:
            proc = subprocess.run(
                [sys.executable, "-u", "test_remote.py", "--stage", str(stage),
                 "--device", "cpu", "--out-dir", target],
                cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
            )
        report = os.path.join(target, "report.json")
        record = {"returncode": int(proc.returncode), "report": report}
        if os.path.exists(report):
            with open(report, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            record["stage_pass"] = payload.get("stage_pass")
            record["wall_seconds"] = payload.get("_meta", {}).get("wall_seconds")
        summary[str(stage)] = record
        print(f"stage {stage} -> {record}", flush=True)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
