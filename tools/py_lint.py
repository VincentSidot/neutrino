#!/usr/bin/env python3
"""Python quality check for `tools/*.py` (`#108`).

Runs `ruff check` automatically when `ruff` is installed on PATH; otherwise
falls back to a zero-dependency stdlib AST + syntax hygiene checker so the
check works everywhere with zero external dependencies.

Usage:
    python3 tools/py_lint.py [PATH...]
"""

from __future__ import annotations

import ast
import glob
import os
import shutil
import subprocess
import sys
from typing import List


def collect_py_files(paths: List[str]) -> List[str]:
    if not paths:
        paths = ["tools"]
    files: List[str] = []
    for p in paths:
        if os.path.isfile(p) and p.endswith(".py"):
            files.append(p)
        elif os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = [d for d in dirs if d not in ("__pycache__", "build", ".git")]
                for name in sorted(names):
                    if name.endswith(".py"):
                        files.append(os.path.join(root, name))
        else:
            files.extend(sorted(glob.glob(p)))
    return sorted(set(files))


def check_ast(path: str) -> List[str]:
    issues: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    try:
        tree = ast.parse(src, filename=path)
    except SyntaxError as exc:
        return [f"{path}:{exc.lineno}: SyntaxError: {exc.msg}"]

    for node in ast.walk(tree):
        # 1. Bare `except:` swallows KeyboardInterrupt / SystemExit.
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(f"{path}:{node.lineno}: bare `except:` (use `except Exception:`)")
        # 2. Mutable default arguments (`def f(x=[])` / `def f(x={})`).
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    issues.append(f"{path}:{default.lineno}: mutable default argument in `{node.name}`")
        # 3. Duplicate literal keys in dict literals.
        if isinstance(node, ast.Dict):
            seen = set()
            for k in node.keys:
                if isinstance(k, ast.Constant):
                    key_repr = (type(k.value), k.value)
                    if key_repr in seen:
                        issues.append(f"{path}:{k.lineno}: duplicate dict key {k.value!r}")
                    seen.add(key_repr)
    return issues


def main() -> int:
    files = collect_py_files(sys.argv[1:])
    if not files:
        print("py_lint: no Python files found")
        return 0

    ruff = shutil.which("ruff")
    if ruff:
        proc = subprocess.run([ruff, "check", *files], check=False)
        return proc.returncode

    all_issues: List[str] = []
    for path in files:
        all_issues.extend(check_ast(path))

    if all_issues:
        for issue in all_issues:
            print(issue, file=sys.stderr)
        print(f"py_lint: {len(all_issues)} issue(s) across {len(files)} file(s)", file=sys.stderr)
        return 1

    print(f"py_lint: OK ({len(files)} Python file(s) checked via stdlib AST; install `ruff` for extended lint)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
