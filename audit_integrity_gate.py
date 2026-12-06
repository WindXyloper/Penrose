#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Penrose v1.0 — 零信任核心源码只读封印与反作弊自动化审计门禁 (`audit_integrity_gate.py`)
========================================================================================
1. 100% 纯 Python 标准库实现（严禁 import torch），执行耗时 < 50ms，零显存/内存开销。
2. 核心源码四重物理只读锁（Core Read-Only Seal）：校验 `.core_lock.json` SHA-256 与 OS 只读属性。
3. AST 静态语法树反作弊扫描：拦截手动篡改微专家状态与魔法加分旁路。
4. 实验报告账实一致性强校验：强制 `report.json`、探针 SHA-256 与 `report.md` 100% 绑定。
"""

import argparse
import ast
import hashlib
import json
import os
import stat
import sys
import time
from typing import Any, Dict, List, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCK_FILE_PATH = os.path.join(ROOT_DIR, ".core_lock.json")
AUDIT_LOG_PATH = os.path.join(ROOT_DIR, "workspace", "core_modification_audit.log")

CORE_PROTECTED_FILES: List[str] = [
    "penrose_v2/__init__.py",
    "penrose_v2/torus_math.py",
    "penrose_v2/manifold_store.py",
    "penrose_v2/mpu_engine.py",
    "penrose_v2/manifold_merge.py",
    "penrose_v2/elastic_trainer.py",
    # v2.1 / v2.2 稳定内核（v2.2.2 结构整理后加锁：推理层 / 代数层 / 森林 / 半格）
    "penrose_v2/bitplane_forest.py",
    "penrose_v2/affine_semilattice.py",
    "penrose_v2/wavepacket_layer.py",
    "penrose_v2/wavepacket_algebra.py",
    "remote_bridge.py",
    "audit_integrity_gate.py",
    ".clinerules",
]


def _discover_v2_modules() -> List[str]:
    """自动发现全部 `penrose_v2/*.py`，消灭「新增模块不被扫描」的反作弊盲区。"""
    v2_dir = os.path.join(ROOT_DIR, "penrose_v2")
    if not os.path.isdir(v2_dir):
        return []
    return sorted(
        f"penrose_v2/{name}" for name in os.listdir(v2_dir) if name.endswith(".py")
    )


# Penrose v2 核心计算模块：封印只锁「稳定内核」（CORE_PROTECTED_FILES），
# AST 反作弊扫描则覆盖「全部 v2 源码」（含仍处于活跃开发的 wavepacket_trainer /
# concept_growth / wavepacket_mpu 门面），二者分工互不干扰。
V2_CORE_MODULES: List[str] = _discover_v2_modules()

# 七条铁律：MPU 对 v 严格线性，全图严禁任何逐点非线性激活函数
FORBIDDEN_ACTIVATION_CALLS = {
    "relu",
    "relu6",
    "leaky_relu",
    "gelu",
    "sigmoid",
    "tanh",
    "silu",
    "swish",
    "hardswish",
    "elu",
    "selu",
    "softplus",
    "softmax",
    "log_softmax",
    "mish",
}

# 零数量效应：任何计数类属性都不允许进入 v2.0 核心计算通路
FORBIDDEN_COUNT_ATTRS = {
    "activation_counts",
    "pkg_coactivation_counts",
    "pkg_token_hit_counts",
    "hit_counts",
}

FORBIDDEN_TEST_MUTATION_ATTRS = {
    "activation_counts",
    "u_codebook",
    "v_codebook",
    "stream_next_ptr",
    "pkg_coactivation_counts",
    "pkg_token_hit_counts",
}

# 「可清零、不可伪造」：这两个低命中蓄水池仅允许被赋 None（清空历史），
# 赋任何张量/表达式（等价于注入伪造的 Auto-Spawn 证据）仍被 verify_ast_anti_cheat 一律拦截。
CLEARABLE_TEST_MUTATION_ATTRS = {
    "_low_hit_q1_reservoir",
    "_low_hit_q2_reservoir",
}

FORBIDDEN_CORE_BYPASS_NAMES = {
    "ctx_bonus",
    "ptr_bonus",
    "_cjk_bigram_counts",
}


def compute_file_sha256(fpath: str) -> str:
    h = hashlib.sha256()
    with open(fpath, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_file_os_readonly(fpath: str) -> bool:
    return not bool(os.stat(fpath).st_mode & stat.S_IWRITE)


def set_file_os_readonly(fpath: str, readonly: bool) -> None:
    st_mode = os.stat(fpath).st_mode
    os.chmod(fpath, (st_mode & ~stat.S_IWRITE) if readonly else (st_mode | stat.S_IWRITE))


def seal_core_files(reason: str) -> None:
    if os.path.exists(LOCK_FILE_PATH):
        set_file_os_readonly(LOCK_FILE_PATH, False)
    entries: Dict[str, Dict[str, Any]] = {}
    for rel_path in CORE_PROTECTED_FILES:
        abs_path = os.path.join(ROOT_DIR, rel_path)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"核心保护文件缺失: {abs_path}")
        set_file_os_readonly(abs_path, True)
        entries[rel_path] = {
            "sha256": compute_file_sha256(abs_path),
            "size_bytes": os.path.getsize(abs_path),
            "os_readonly": is_file_os_readonly(abs_path),
        }
    payload = {
        "sealed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seal_reason": reason,
        "protected_files": entries,
    }
    with open(LOCK_FILE_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    set_file_os_readonly(LOCK_FILE_PATH, True)
    os.makedirs(os.path.dirname(AUDIT_LOG_PATH), exist_ok=True)
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as lf:
        lf.write(f"[{payload['sealed_at_utc']}] SEALED ({len(entries)} files) | reason={reason}\n")
    print(f"[CORE-SEAL] 已成功将 {len(entries)} 个核心源码设为 OS 只读并写入 SHA-256 封印: {LOCK_FILE_PATH}")


def unlock_core_files(reason: str) -> None:
    if os.path.exists(LOCK_FILE_PATH):
        set_file_os_readonly(LOCK_FILE_PATH, False)
    for rel_path in CORE_PROTECTED_FILES:
        abs_path = os.path.join(ROOT_DIR, rel_path)
        if os.path.isfile(abs_path):
            set_file_os_readonly(abs_path, False)
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(os.path.dirname(AUDIT_LOG_PATH), exist_ok=True)
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as lf:
        lf.write(f"[{ts}] UNLOCKED | reason={reason}\n")
    print(f"[CORE-UNLOCK] 已按用户授权解锁核心源码写权限 (原因: {reason})。")


def verify_core_lock() -> List[str]:
    errors: List[str] = []
    if not os.path.isfile(LOCK_FILE_PATH):
        errors.append(f"[CORE_LOCK_MISSING] 缺失核心源码封印文件: {LOCK_FILE_PATH}")
        return errors
    with open(LOCK_FILE_PATH, "r", encoding="utf-8") as f:
        lock_data = json.load(f)
    protected = lock_data.get("protected_files", {})
    for rel_path in CORE_PROTECTED_FILES:
        abs_path = os.path.join(ROOT_DIR, rel_path)
        if not os.path.isfile(abs_path):
            errors.append(f"[CORE_FILE_MISSING] 核心源码被删除: {rel_path}")
            continue
        if rel_path not in protected:
            errors.append(f"[CORE_UNREGISTERED] 核心源码未纳入 `.core_lock.json`: {rel_path}")
            continue
        expected_sha = protected[rel_path]["sha256"]
        actual_sha = compute_file_sha256(abs_path)
        if actual_sha != expected_sha:
            errors.append(
                f"[CORE_LOCK_VIOLATION] 核心源码 `{rel_path}` 未经用户许可被擅自修改！\n"
                f"  锁定 SHA-256: {expected_sha}\n"
                f"  当前 SHA-256: {actual_sha}"
            )
        if not is_file_os_readonly(abs_path):
            errors.append(f"[CORE_READONLY_STRIPPED] 核心源码 `{rel_path}` 的操作系统只读属性被私自解除！")
    return errors


def _extract_mutated_attr(target: ast.AST) -> str:
    if isinstance(target, ast.Attribute):
        return target.attr
    if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute):
        return target.value.attr
    return ""


def verify_ast_anti_cheat() -> List[str]:
    errors: List[str] = []
    for rel_path in V2_CORE_MODULES:
        abs_path = os.path.join(ROOT_DIR, rel_path)
        if not os.path.isfile(abs_path):
            continue
        with open(abs_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_CORE_BYPASS_NAMES:
                errors.append(f"[AST_CORE_BYPASS] `{rel_path}:{getattr(node, 'lineno', '?')}` 发现违禁旁路/魔数变量 `{node.id}`")
            if isinstance(node, ast.Call):
                fname = ""
                if isinstance(node.func, ast.Attribute):
                    fname = node.func.attr
                elif isinstance(node.func, ast.Name):
                    fname = node.func.id
                if fname.lower() in FORBIDDEN_ACTIVATION_CALLS:
                    errors.append(
                        f"[AST_ACTIVATION] `{rel_path}:{getattr(node, 'lineno', '?')}` "
                        f"严禁在纯线性 MPU / 环面代数中引入非线性激活函数 `{fname}`（非线性只能来自局部 k 邻域选集与多拍演化）！"
                    )

    probe_files = [
        "test_remote.py",
        "workspace/experiment_log/generative_manifold_closure_audit/probe_generative_closure.py",
    ]
    tests_dir = os.path.join(ROOT_DIR, "tests")
    if os.path.isdir(tests_dir):
        for name in sorted(os.listdir(tests_dir)):
            if name.endswith(".py"):
                probe_files.append(f"tests/{name}")
    for rel_path in probe_files:
        abs_path = os.path.join(ROOT_DIR, rel_path)
        if not os.path.isfile(abs_path):
            continue
        with open(abs_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for tgt in targets:
                    attr_name = _extract_mutated_attr(tgt)
                    if attr_name in FORBIDDEN_TEST_MUTATION_ATTRS:
                        errors.append(
                            f"[AST_TEST_FABRICATION] `{rel_path}:{getattr(node, 'lineno', '?')}` "
                            f"严禁在测试脚本中手动篡改内部流形状态 `{attr_name}`！"
                        )
                    elif attr_name in CLEARABLE_TEST_MUTATION_ATTRS:
                        is_clear = (
                            isinstance(node, ast.Assign)
                            and isinstance(node.value, ast.Constant)
                            and node.value.value is None
                        )
                        if not is_clear:
                            errors.append(
                                f"[AST_TEST_FABRICATION] `{rel_path}:{getattr(node, 'lineno', '?')}` "
                                f"`{attr_name}` 只允许被赋 None（清空历史），严禁注入任何张量/表达式伪造蓄水池证据！"
                            )
    return errors



def verify_no_hyperparam_bias() -> List[str]:
    """
    公理级硬性拦截（零超参 / 零数量效应，用户铁律）：
    1. 任何核心文件严禁把 `hit_increment` 关键字参数写成非 1.0 的魔法数字（一次几何观测严格 = 1 次激活）；
    2. v2.0 全部核心计算模块禁止读取任何计数类属性（`activation_counts` 等），
       数量效应绝不允许参与推理路由、分支选择、概念归属或场强加权。
    """
    errors: List[str] = []
    for rel_path in CORE_PROTECTED_FILES:
        if not rel_path.endswith(".py"):
            continue
        abs_path = os.path.join(ROOT_DIR, rel_path)
        if not os.path.isfile(abs_path):
            continue
        with open(abs_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg != "hit_increment":
                        continue
                    val = kw.value
                    is_exactly_one = (
                        isinstance(val, ast.Constant)
                        and isinstance(val.value, (int, float))
                        and not isinstance(val.value, bool)
                        and float(val.value) == 1.0
                    )
                    if not is_exactly_one:
                        errors.append(
                            f"[AST_COUNT_HYPERPARAM] `{rel_path}:{getattr(node, 'lineno', '?')}` "
                            f"`hit_increment` 只允许严格等于 1.0（一次观测 = 1 次激活），禁止任何魔法计数加权！"
                        )
        if rel_path not in V2_CORE_MODULES:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_COUNT_ATTRS:
                errors.append(
                    f"[AST_COUNT_BIAS] `{rel_path}:{getattr(node, 'lineno', '?')}` "
                    f"禁止读取计数属性 `{node.attr}`（Penrose 不允许任何数量/频率效应影响推理路由与场强）！"
                )
    return errors



def verify_experiment_reports() -> List[str]:
    errors: List[str] = []
    exp9_dir = os.path.join(ROOT_DIR, "workspace", "experiment_log", "generative_manifold_closure_audit")
    json_path = os.path.join(exp9_dir, "report.json")
    md_path = os.path.join(exp9_dir, "report.md")
    probe_path = os.path.join(exp9_dir, "probe_generative_closure.py")

    if os.path.isfile(json_path) and os.path.isfile(md_path) and os.path.isfile(probe_path):
        with open(json_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        with open(md_path, "r", encoding="utf-8") as f:
            md_text = f.read()

        meta = rep.get("_meta", {})
        expected_probe_sha = compute_file_sha256(probe_path)
        if meta.get("script_sha256") != expected_probe_sha:
            errors.append(
                f"[REPORT_SHA_MISMATCH] `generative_manifold_closure_audit/report.json` 的脚本签名 "
                f"({meta.get('script_sha256')}) 与当前 `probe_generative_closure.py` ({expected_probe_sha}) 不一致！"
            )

        t2 = rep.get("track2_zero_special_token_dialogue", {})
        t3 = rep.get("track3_context_pmc_overlayfs_50_turns", {})
        must_contain_strings: List[Tuple[str, str]] = [
            ("track2.q1_response", str(t2.get("q1_response", ""))),
            ("track2.q2_response", str(t2.get("q2_response", ""))),
            ("track2.fork_bird_response", str(t2.get("fork_bird_response", ""))),
            ("track2.fork_sword_response", str(t2.get("fork_sword_response", ""))),
            ("track3.recall_after_50_distractors", str(t3.get("recall_after_50_distractors", ""))),
        ]
        for key_label, val_str in must_contain_strings:
            if not val_str or val_str not in md_text:
                errors.append(
                    f"[REPORT_MD_DESYNC] `generative_manifold_closure_audit/report.md` 未包含 `report.json` "
                    f"的真实输出字段 `{key_label}` = {val_str!r}（账实不符）！"
                )

    # 阶段验收账本：`v2_stage6/report.json` 必须存在且字段合法（不绑定会随重构变化的旧 SHA）
    stage_dir = os.path.join(ROOT_DIR, "workspace", "experiment_log", "v2_stage6")
    if os.path.isdir(stage_dir):
        stage_json = os.path.join(stage_dir, "report.json")
        if not os.path.isfile(stage_json):
            errors.append(
                "[REPORT_MISSING] `v2_stage6/report.json` 缺失：阶段验收账本必须随实验归档一并提交。"
            )
        else:
            with open(stage_json, "r", encoding="utf-8") as f:
                stage_rep = json.load(f)
            if not isinstance(stage_rep.get("stage_pass"), bool):
                errors.append(
                    "[REPORT_FIELD] `v2_stage6/report.json` 的 `stage_pass` 必须是布尔量（账实一致）。"
                )
            if not isinstance(stage_rep.get("_meta"), dict):
                errors.append(
                    "[REPORT_FIELD] `v2_stage6/report.json` 必须带 `_meta` 运行指纹（脚本/设备/耗时）。"
                )
    return errors


def run_all_checks(verify_lock: bool = True, include_reports: bool = True) -> int:
    all_errors: List[str] = []
    if verify_lock:
        all_errors.extend(verify_core_lock())
    all_errors.extend(verify_ast_anti_cheat())
    all_errors.extend(verify_no_hyperparam_bias())
    if include_reports:
        all_errors.extend(verify_experiment_reports())

    if all_errors:
        print("\n" + "=" * 76, file=sys.stderr)
        print("[AUDIT-GATE BLOCKED] 自动化反作弊与核心只读门禁拦截到以下违规：", file=sys.stderr)
        for idx, err in enumerate(all_errors, 1):
            print(f"  {idx}. {err}", file=sys.stderr)
        print("=" * 76 + "\n", file=sys.stderr)
        return 1

    print("[AUDIT-GATE PASS] 核心源码只读封印 (SHA-256 + OS ReadOnly)、AST 反作弊扫描与报告账实核对 100% 通过。")
    return 0


def _audit_reseal(reason: str) -> None:
    """已存在封印时的重新签名审计：逐文件列出与上次封印相比发生变更的核心源码，写入 append-only 审计日志。"""
    try:
        with open(LOCK_FILE_PATH, "r", encoding="utf-8") as f:
            old = json.load(f)
        old_entries = old.get("protected_files", {})
    except Exception:
        old_entries = {}
    changed: List[str] = []
    for rel_path in CORE_PROTECTED_FILES:
        abs_path = os.path.join(ROOT_DIR, rel_path)
        if not os.path.isfile(abs_path):
            continue
        prev_sha = str(old_entries.get(rel_path, {}).get("sha256", ""))
        cur_sha = compute_file_sha256(abs_path)
        if prev_sha and prev_sha != cur_sha:
            changed.append(f"{rel_path}:{prev_sha[:12]}->{cur_sha[:12]}")
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(os.path.dirname(AUDIT_LOG_PATH), exist_ok=True)
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as lf:
        lf.write(f"[{ts}] RESEAL reason={reason} | changed={changed if changed else 'none'}\n")
    if changed:
        print("[CORE-RESEAL] 检测到以下核心源码自上次封印后被修改（已写入 append-only 审计日志）：", file=sys.stderr)
        for c in changed:
            print(f"  - {c}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="Penrose v1.0 核心源码只读封印与反作弊自动化门禁")
    parser.add_argument("--seal", action="store_true", help="将所有核心源码设为 OS 只读并更新 .core_lock.json")
    parser.add_argument("--unlock", action="store_true", help="按用户许可临时解锁核心源码写权限")
    parser.add_argument("--reason", type=str, default="Initial Core Read-Only Seal", help="封印或解锁原因")
    parser.add_argument("--no-lock-check", action="store_true", help="仅运行 AST 与报告校验")
    parser.add_argument("--rotate", action="store_true", help="封印已存在时重新签名 (必须显式声明，变更会写入 append-only 审计日志)")
    args = parser.parse_args()

    if args.seal and os.path.isfile(LOCK_FILE_PATH) and not args.rotate:
        print(
            "[CORE-SEAL REFUSED] 核心封印已存在时禁止静默重新签名（否则被改动的核心源码会被自动重新签名放行）。\n"
            "  如确需变更核心源码，必须由用户本人授权后执行:\n"
            "    python audit_integrity_gate.py --unlock --reason \"<用户授权原因>\"\n"
            "    (修改完成后) python audit_integrity_gate.py --seal --rotate --reason \"<变更原因>\"",
            file=sys.stderr,
        )
        return 2
    if args.seal:
        if os.path.isfile(LOCK_FILE_PATH):
            _audit_reseal(args.reason)
        seal_core_files(args.reason)
        return run_all_checks(verify_lock=True, include_reports=False)
    if args.unlock:
        unlock_core_files(args.reason)
        return 0
    return run_all_checks(verify_lock=not args.no_lock_check)


if __name__ == "__main__":
    sys.exit(main())

