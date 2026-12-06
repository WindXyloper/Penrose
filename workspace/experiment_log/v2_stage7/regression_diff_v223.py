#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2.2.3 零回归比对：v2.2.2 基线 vs v2.2.3 现测，逐字段递归 diff（忽略计时/元数据）。"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

BASE = r"F:\Penrose\workspace\experiment_log\v2_stage6\regression2"
NEW = r"F:\Penrose\workspace\experiment_log\v2_stage7\regression_v2_2_3"
IGNORE_SUFFIX = ("_ms", "_seconds", "_rate_hint")
IGNORE_EXACT = {
    "_meta", "wall_seconds", "timestamp_utc", "script_sha256", "device",
    "torch_version", "cuda_device_name", "query_ms", "per_query_ms",
}


def _walk(obj, prefix: str, out: Dict[str, object]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in IGNORE_EXACT or str(key).endswith(IGNORE_SUFFIX):
                continue
            _walk(value, f"{prefix}.{key}" if prefix else str(key), out)
    elif isinstance(obj, list):
        out[f"{prefix}[len]"] = len(obj)
        for idx, value in enumerate(obj):
            _walk(value, f"{prefix}[{idx}]", out)
    else:
        out[prefix] = obj


def _flatten(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    flat: Dict[str, object] = {}
    _walk(payload, "", flat)
    return flat


def main() -> int:
    lines: List[str] = []
    total_changed = 0
    for stage, base_name in ((1, "s1"), (2, "s2"), (4, "s4"), (5, "s5"), (6, "s6")):
        base_path = os.path.join(BASE, base_name, "report.json")
        if not os.path.exists(base_path):
            base_path = os.path.join(r"F:\Penrose\workspace\experiment_log\v2_stage6", "report.json")
        new_path = os.path.join(NEW, f"stage{stage}", "report.json")
        if not (os.path.exists(base_path) and os.path.exists(new_path)):
            lines.append(f"stage {stage}: 缺报告（base={os.path.basename(base_path)}）")
            continue
        base, new = _flatten(base_path), _flatten(new_path)
        keys = sorted(set(base) | set(new))
        changed: List[Tuple[str, object, object]] = []
        for key in keys:
            b, n = base.get(key, "<absent>"), new.get(key, "<absent>")
            if b != n:
                changed.append((key, b, n))
        total_changed += len(changed)
        lines.append(f"stage {stage}: 差异 {len(changed)} 项（基线 {os.path.relpath(base_path, BASE)}）")
        for key, b, n in changed[:40]:
            lines.append(f"    {key}: {b} -> {n}")
        if len(changed) > 40:
            lines.append(f"    ... 其余 {len(changed) - 40} 项略")
    lines.append(f"\n合计非计时差异：{total_changed} 项")
    text = "\n".join(lines)
    print(text)
    out_path = os.path.join(NEW, "regression_compare.txt")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
