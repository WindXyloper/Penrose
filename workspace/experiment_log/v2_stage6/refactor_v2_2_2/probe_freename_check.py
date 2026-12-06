#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""临时静态作用域检查（纯 ast）：找出拆分后仍未解析的全局名（不 import torch）。"""
from __future__ import annotations

import ast
import builtins
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__"}


def bound_names(nodes) -> set:
    out = set()
    for node in nodes:
        for sub in ast.walk(node):
            if isinstance(sub, ast.arg):
                out.add(sub.arg)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                out.add(sub.id)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(sub.name)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                out.add(sub.name)
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                for alias in sub.names:
                    out.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(sub, ast.Global):
                out.update(sub.names)
    return out


def module_globals(tree: ast.Module) -> set:
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for tgt in targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Name):
                        names.add(sub.id)
    return names


def check(path: str) -> int:
    with open(path, "r", encoding="utf-8") as handle:
        src = handle.read()
    tree = ast.parse(src, filename=path)
    gnames = module_globals(tree)
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        local = bound_names(node.body) | {a.arg for a in node.args.args}
        local |= {a.arg for a in node.args.kwonlyargs}
        local |= {a.arg for a in (node.args.vararg, node.args.kwarg) if a is not None}
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                name = sub.id
                if name in local or name in gnames or name in BUILTINS:
                    continue
                problems.append((sub.lineno, name))
    uniq = sorted(set(problems))
    label = os.path.relpath(path, ROOT)
    if uniq:
        print(f"[UNRESOLVED] {label}")
        for lineno, name in uniq:
            print(f"    line {lineno}: {name}")
        return 1
    print(f"[OK] {label}")
    return 0


if __name__ == "__main__":
    rc = 0
    for rel in sys.argv[1:]:
        rc |= check(os.path.join(ROOT, rel))
    sys.exit(rc)
