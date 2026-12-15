#!/usr/bin/env python3
"""Tiered QA orchestrator for neutrino (`#108`).

Usage:
    python3 tools/qa.py [--fast | --full]
                        [--no-matrix]
                        [--no-gpu]
                        [--allow-doc-drift]
                        [--strict-size]

Checks (`--fast`, default — suitable for `pre-push` and `zig build qa`):
1. `zig build lint` (0 errors and 0 warnings)
2. `tools/ticket.py check`
3. `tools/doc_drift.py --strict` (advisory if `--allow-doc-drift`)
4. `tools/py_lint.py` (Python hygiene on `tools/*.py`, uses `ruff` if installed)
5. Structural file-size budget on host `src/` (`<= 1500` L per AGENTS.md, ratcheted)
6. `zig build test` (CPU unit + fuzz corpus + OOM + zero-alloc tests)
7. Lightweight comptime profile matrix (unless `--no-matrix`):
   - `voice-1m` (`-Dfast-host=true -Dcubin=false`)
   - `solo-32k` (`-Dfast-host=true -Dcubin=false`)
   - `-Dtarget-model=inkling2_mini` unit tests

Additional checks (`--full`, `zig build qa-full`):
8. `tools/sass_budget.py --model toy` (0 spills, 0 stack, register budget)
9. `tools/gpu_sanitizer.py --target levels --tools memcheck,synccheck` (unless `--no-gpu`)
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Tuple

WARN_RE = re.compile(r"^warning |^x [0-9]+ warning", re.MULTILINE)

# Per AGENTS.md: split host files past ~1 500 L (never split hand-tuned SASS kernels
# without `ptx_same.py`, so `kernels.zig` and `src/blocks/` are exempted).
HOST_LINE_LIMIT = 1500
HOST_RATCHETS: Dict[str, int] = {
    "src/tokenizer/root.zig": 2000,
    "src/serve/vram_arbiter.zig": 1600,
    "src/audio/tts/voxtream3.zig": 2600,
}


def run_step(label: str, cmd: List[str], fail_on_warn: bool = False) -> bool:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - t0
    combined = (proc.stdout or "") + (proc.stderr or "")
    has_warn = bool(WARN_RE.search(combined)) if fail_on_warn else False
    ok = proc.returncode == 0 and not has_warn
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label:<38} {elapsed:5.1f}s")
    if not ok:
        tail = "\n".join(combined.strip().splitlines()[-35:])
        if tail:
            print(tail, file=sys.stderr)
    return ok


def check_host_file_sizes(strict: bool) -> bool:
    t0 = time.monotonic()
    violations: List[Tuple[str, int, int]] = []
    watched: List[Tuple[str, int]] = []

    for root, dirs, files in os.walk("src"):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fname in sorted(files):
            if not fname.endswith(".zig"):
                continue
            rel = os.path.join(root, fname).replace(os.sep, "/")
            # Hand-tuned NVPTX kernel files are exempted from host split limits.
            if fname == "kernels.zig" or rel.startswith("src/blocks/") or rel.startswith("src/kernels/"):
                continue
            with open(rel, "r", encoding="utf-8", errors="replace") as fh:
                lines = sum(1 for _ in fh)
            limit = HOST_LINE_LIMIT if strict else HOST_RATCHETS.get(rel, HOST_LINE_LIMIT)
            if lines > limit:
                violations.append((rel, lines, limit))
            elif lines > 1200:
                watched.append((rel, lines))

    elapsed = time.monotonic() - t0
    ok = len(violations) == 0
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {'host file-size budget (<=1500L)':<38} {elapsed:5.1f}s  ({len(watched)} in 1200-1500L watch zone)")
    for rel, lines, limit in violations:
        print(f"  FAIL: {rel}: {lines} lines > {limit} line ceiling", file=sys.stderr)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Tiered QA suite for neutrino.")
    parser.add_argument("--fast", action="store_true", help="Run fast pre-push QA checks (default).")
    parser.add_argument("--full", action="store_true", help="Run full QA including SASS budget and GPU sanitizer.")
    parser.add_argument("--no-matrix", action="store_true", help="Skip lightweight comptime profile compile matrix.")
    parser.add_argument("--no-gpu", action="store_true", help="Skip GPU compute-sanitizer even in --full mode.")
    parser.add_argument("--allow-doc-drift", action="store_true", help="Run doc_drift.py in advisory mode instead of --strict.")
    parser.add_argument("--strict-size", action="store_true", help="Enforce <=1500L with no ratchets.")
    args = parser.parse_args()

    ok = True
    ok &= run_step("zig build lint (0 warnings)", ["zig", "build", "lint"], fail_on_warn=True)
    ok &= run_step("tools/ticket.py check", ["python3", "tools/ticket.py", "check"])
    doc_cmd = ["python3", "tools/doc_drift.py"] + ([] if args.allow_doc_drift else ["--strict"])
    ok &= run_step("tools/doc_drift.py", doc_cmd)
    ok &= run_step("tools/py_lint.py", ["python3", "tools/py_lint.py"])
    ok &= check_host_file_sizes(args.strict_size)
    ok &= run_step("zig build test (CPU + fuzz + OOM)", ["zig", "build", "test"])

    if not args.no_matrix:
        ok &= run_step(
            "matrix: voice-1m (fast-host)",
            ["zig", "build", "build-serve", "-Dprofile=voice-1m", "-Dfast-host=true", "-Dcubin=false"],
        )
        ok &= run_step(
            "matrix: solo-32k (fast-host)",
            ["zig", "build", "build-serve", "-Dprofile=solo-32k", "-Dfast-host=true", "-Dcubin=false"],
        )
        ok &= run_step(
            "matrix: inkling2_mini unit tests",
            ["zig", "build", "test", "-Dtarget-model=inkling2_mini", "-Dcubin=false"],
        )

    if args.full:
        ok &= run_step("tools/sass_budget.py --model toy", ["python3", "tools/sass_budget.py", "--model", "toy"])
        if not args.no_gpu:
            ok &= run_step(
                "tools/gpu_sanitizer.py (levels)",
                ["python3", "tools/gpu_sanitizer.py", "--target", "levels", "--tools", "memcheck,synccheck"],
            )

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
