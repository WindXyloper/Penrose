#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C 组六个作业的后台顺序驱动（本地 CPU）。

为什么单独一个驱动脚本：本地前台长命令会被后续终端命令终止，
因此这里用 `Start-Process` 起独立进程，六个作业顺序跑完并各自落盘。
"""

from __future__ import annotations

import os
import subprocess
import sys

ROOT = r"F:\Penrose"
LOGS = os.path.join(ROOT, "workspace", "logs")
PY = sys.executable

JOBS = [
    ("c2", "t1,t3"),
    ("c2", "b4,t2"),
    ("c1", "t1,t3"),
    ("c1", "b4,t2"),
    ("c3", "t1,t3"),
    ("c3", "b4,t2"),
]


def main() -> int:
    env = dict(os.environ)
    env["PENROSE_PROBE_FAST"] = "0"
    stale = os.path.join(ROOT, "workspace", "experiment_log", "v2_stage7_fix1", "report_c2.json")
    if os.path.exists(stale):
        os.remove(stale)  # fast 模式残留，避免与全量结果混淆
    for mode, tasks in JOBS:
        env["PENROSE_C_TASKS"] = tasks
        log = os.path.join(LOGS, "_{}_{}.log".format(mode, tasks.replace(",", "")))
        with open(log, "w", encoding="utf-8", errors="replace") as handle:
            handle.write("### JOB {} {}\n".format(mode, tasks))
            handle.flush()
            rc = subprocess.call(
                [PY, "-u", os.path.join(ROOT, "probe_stage7_fix1.py"), "cpu", mode],
                cwd=ROOT,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            handle.write("### RC={}\n".format(rc))
            handle.flush()
        print("job {} {} -> rc={}".format(mode, tasks, rc), flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
