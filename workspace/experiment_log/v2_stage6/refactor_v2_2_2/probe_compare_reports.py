#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""零回归比对：旧归档 report.json vs 重构后新跑 report.json（纯 json，不 import torch）。"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IGNORE_SUFFIX = (
    "_meta.timestamp_utc",
    "_meta.wall_seconds",
    "_meta.script_sha256",
    "wall_seconds",
)


def flatten(node, prefix=""):
    out = {}
    if isinstance(node, dict):
        for key, val in node.items():
            out.update(flatten(val, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(node, list):
        for idx, val in enumerate(node):
            out.update(flatten(val, f"{prefix}[{idx}]"))
    else:
        out[prefix] = node
    return out


def main() -> int:
    total_diff = 0
    for stage in (1, 2, 4, 5, 6):
        candidates = [
            os.path.join(ROOT, "workspace", "experiment_log", "v2_stage6", "regression2", f"s{stage}", "report.json"),
            os.path.join(ROOT, "workspace", "_tmp", "old_reports", f"v2_stage{stage}.json"),
            os.path.join(ROOT, "workspace", "experiment_log", f"v2_stage{stage}", "report.json"),
        ]
        old_path = next((p for p in candidates if os.path.isfile(p)), candidates[-1])
        new_path = os.path.join(ROOT, "workspace", "_tmp", f"run{stage}", "report.json")
        if not (os.path.isfile(old_path) and os.path.isfile(new_path)):
            print(f"[SKIP] stage {stage}: old/new report 缺失")
            continue
        with open(old_path, "r", encoding="utf-8") as handle:
            old = flatten(json.load(handle))
        with open(new_path, "r", encoding="utf-8") as handle:
            new = flatten(json.load(handle))
        diffs = []
        for key in sorted(set(old) | set(new)):
            if any(key.endswith(suffix) for suffix in IGNORE_SUFFIX):
                continue
            if old.get(key, "<missing>") != new.get(key, "<missing>"):
                diffs.append((key, old.get(key, "<missing>"), new.get(key, "<missing>")))
        print(f"[STAGE {stage}] old={os.path.relpath(old_path, ROOT)}  diff_keys={len(diffs)}")
        for key, before, after in diffs:
            print(f"    {key}: {before!r} -> {after!r}")
        total_diff += len(diffs)
    print(f"[TOTAL] 非时间类字段差异数 = {total_diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
