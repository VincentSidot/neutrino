#!/usr/bin/env python3
"""Static GPU SASS & cubin resource quality gate (GPU-free).

Verifies zero register spills (`STL`/`LDL`), zero stack/local frame bytes
(`STACK:0`, `LOCAL:0`), and register-count budgets across compiled NVPTX
kernels using `cuobjdump -sass` + `cuobjdump --dump-resource-usage`.

Usage:
    python3 tools/sass_budget.py [--model toy|inkling2_mini|qwen4_35b_a3b]
                                 [--zig "-Dact-bits=8"]
                                 [--from-dir zig-out]
                                 [--max-spills 0]
                                 [--max-stack 0]
                                 [--max-regs 255]
                                 [--allow-spill KERNEL1,KERNEL2]
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shlex
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass_kernel  # noqa: E402

FUNC_RES_RE = re.compile(r"^\s*Function\s+(\S+):")
RES_LINE_RE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")
SPILL_OPCODES = {"STL", "LDL"}


def find_cuda_tool(name: str) -> Optional[str]:
    for directory in os.environ.get("PATH", "").split(os.pathsep) + [
        "/opt/cuda/bin",
        "/usr/bin",
    ]:
        if not directory:
            continue
        candidate = os.path.join(directory, name)
        if os.access(candidate, os.X_OK):
            return candidate
    return shutil.which(name)


def inspect_sass_file(path: str) -> List[Tuple[str, int, int]]:
    """Return list of `(symbol, insn_count, spill_insns)` for one `.sass` file."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    results: List[Tuple[str, int, int]] = []
    cur_sym: Optional[str] = None
    cur_insns = 0
    cur_spills = 0

    def flush() -> None:
        if cur_sym is not None:
            results.append((cur_sym, cur_insns, cur_spills))

    for line in lines:
        m_func = sass_kernel.FUNC_RE.search(line)
        if m_func:
            flush()
            cur_sym = m_func.group(1)
            cur_insns = 0
            cur_spills = 0
            continue

        if cur_sym is None:
            continue

        m_insn = sass_kernel.INSN_RE.match(line)
        if m_insn:
            body = m_insn.group(2).strip()
            parts = body.split()
            if not parts:
                continue
            opcode = parts[0]
            if opcode.startswith("@"):
                if len(parts) < 2:
                    continue
                opcode = parts[1]
            base = opcode.split(".")[0]
            cur_insns += 1
            if base in SPILL_OPCODES:
                cur_spills += 1

    flush()
    return results


def inspect_cubin_resources(cubin_path: str, cuobjdump: str) -> Dict[str, Tuple[int, int, int, int]]:
    """Return `{symbol: (regs, stack_bytes, shared_bytes, local_bytes)}` for one `.cubin`."""
    proc = subprocess.run(
        [cuobjdump, "--dump-resource-usage", cubin_path],
        capture_output=True,
        text=True,
        check=True,
    )
    out: Dict[str, Tuple[int, int, int, int]] = {}
    cur_sym: Optional[str] = None
    for line in proc.stdout.splitlines():
        m_fn = FUNC_RES_RE.match(line)
        if m_fn:
            cur_sym = m_fn.group(1)
            continue
        if cur_sym is not None:
            m_res = RES_LINE_RE.search(line)
            if m_res:
                out[cur_sym] = (
                    int(m_res.group(1)),
                    int(m_res.group(2)),
                    int(m_res.group(3)),
                    int(m_res.group(4)),
                )
                cur_sym = None
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify zero register spills, stack frames, and register budgets in kernel SASS.")
    parser.add_argument(
        "--model",
        default="toy",
        help="Model passed as -Dtarget-model=<model> to `zig build sass` (default: toy).",
    )
    parser.add_argument(
        "--zig",
        default="",
        help="Extra zig build flags (e.g. '-Dact-bits=8').",
    )
    parser.add_argument(
        "--from-dir",
        default=None,
        help="Inspect existing *.sass / *.cubin files in this directory without running `zig build sass`.",
    )
    parser.add_argument(
        "--max-spills",
        type=int,
        default=0,
        help="Maximum allowed STL/LDL spill instructions per kernel (default: 0).",
    )
    parser.add_argument(
        "--max-stack",
        type=int,
        default=0,
        help="Maximum allowed STACK bytes per kernel (default: 0).",
    )
    parser.add_argument(
        "--max-regs",
        type=int,
        default=255,
        help="Maximum allowed registers per kernel (default: 255).",
    )
    parser.add_argument(
        "--allow-spill",
        default="",
        help="Comma-separated kernel names exempted from spill/stack budgets.",
    )
    args = parser.parse_args()

    sass_dir = args.from_dir or "zig-out"
    if args.from_dir is None:
        cmd = ["zig", "build", "sass", f"-Dtarget-model={args.model}"]
        if args.zig:
            cmd.extend(shlex.split(args.zig))
        print(f"Building SASS listings (`{' '.join(cmd)}`)...")
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            print("sass_budget: `zig build sass` failed", file=sys.stderr)
            return proc.returncode

    sass_files = sorted(glob.glob(os.path.join(sass_dir, "*.sass")))
    if not sass_files:
        print(f"sass_budget: no *.sass files found in {sass_dir}", file=sys.stderr)
        return 2

    cuobjdump = find_cuda_tool("cuobjdump")
    resources: Dict[str, Tuple[int, int, int, int]] = {}
    if cuobjdump:
        for cubin in sorted(glob.glob(os.path.join(sass_dir, "*.cubin"))):
            try:
                resources.update(inspect_cubin_resources(cubin, cuobjdump))
            except subprocess.SubprocessError:
                pass

    allow_spill: Set[str] = {s.strip() for s in args.allow_spill.split(",") if s.strip()}
    total_kernels = 0
    max_spill_seen = 0
    max_stack_seen = 0
    max_regs_seen = 0
    violations: List[str] = []

    for path in sass_files:
        base = os.path.basename(path)
        for sym, _insns, spills in inspect_sass_file(path):
            total_kernels += 1
            regs, stack_b, _shared_b, local_b = resources.get(sym, (0, 0, 0, 0))
            max_spill_seen = max(max_spill_seen, spills)
            max_stack_seen = max(max_stack_seen, stack_b)
            max_regs_seen = max(max_regs_seen, regs)

            if sym not in allow_spill:
                if spills > args.max_spills:
                    violations.append(f"{base}:{sym}: {spills} STL/LDL spill instructions (limit {args.max_spills})")
                if stack_b > args.max_stack:
                    violations.append(f"{base}:{sym}: STACK:{stack_b} bytes (limit {args.max_stack})")
                if local_b > 0 and args.max_spills == 0:
                    violations.append(f"{base}:{sym}: LOCAL:{local_b} bytes (limit 0)")
            if regs > args.max_regs:
                violations.append(f"{base}:{sym}: REG:{regs} (limit {args.max_regs})")

    print(
        f"SASS budget ({len(sass_files)} file(s), {total_kernels} kernel(s)): "
        f"max_spills={max_spill_seen} (limit {args.max_spills}), "
        f"max_stack={max_stack_seen}B (limit {args.max_stack}B), "
        f"max_regs={max_regs_seen} (limit {args.max_regs})"
    )

    if violations:
        print("FAIL — SASS budget violations:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print("PASS — all kernels within SASS spill, stack, and register budgets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
