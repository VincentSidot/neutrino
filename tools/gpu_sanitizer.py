#!/usr/bin/env python3
"""Run NVIDIA compute-sanitizer against lightweight neutrino GPU test binaries.

Usage:
    python3 tools/gpu_sanitizer.py [--target levels|barrier|all]
                                   [--tools memcheck,synccheck]
                                   [--all-tools]
                                   [--binary PATH]
                                   [--max-vram-mib 18000]
                                   [--timeout 90]

Safety guardrails (RTX 3090 driving desktop Hyprland):
- Checks `nvidia-smi` before running and aborts if current VRAM usage is at or
  above `--max-vram-mib` (default 18 000 MiB, leaving safe margin below 22 GiB
  for sanitizer shadow memory).
- Targets small, zero-weight binaries (`gpu-levels` toy model and/or
  `gpu-barrier` grid-barrier stress harness) built via `zig build build-gpu-qa`.
- Enforces `--destroy-on-device-error kernel` and a strict per-tool timeout so
  a hung kernel can never stall the card.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from typing import List, Optional, Tuple


ERROR_SUMMARY_RE = re.compile(r"ERROR SUMMARY:\s*(\d+)\s+error")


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


def query_gpu() -> Tuple[str, int, int, str, str]:
    smi = find_cuda_tool("nvidia-smi")
    if not smi:
        raise RuntimeError("nvidia-smi not found on PATH")
    res = subprocess.run(
        [
            smi,
            "--query-gpu=name,memory.used,memory.total,temperature.gpu,clocks.sm",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    return parts[0], int(parts[1]), int(parts[2]), parts[3], parts[4]


def run_sanitizer(
    sanitizer: str,
    tool: str,
    binary: str,
    timeout_s: int,
) -> Tuple[bool, int, float, str]:
    cmd = [
        sanitizer,
        "--tool",
        tool,
        "--error-exitcode",
        "1",
        "--destroy-on-device-error",
        "kernel",
    ]
    if tool == "memcheck":
        cmd.extend(["--leak-check", "full"])
    cmd.append(binary)

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, -1, time.monotonic() - t0, f"TIMEOUT after {timeout_s}s"

    elapsed = time.monotonic() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = ERROR_SUMMARY_RE.search(combined)
    err_count = int(m.group(1)) if m else (0 if proc.returncode == 0 else -1)
    ok = proc.returncode == 0 and err_count == 0
    return ok, err_count, elapsed, combined


def main() -> int:
    parser = argparse.ArgumentParser(description="GPU compute-sanitizer runner with VRAM & timeout guards.")
    parser.add_argument(
        "--target",
        choices=("levels", "barrier", "all"),
        default="levels",
        help="Lightweight GPU harness to run (default: levels).",
    )
    parser.add_argument(
        "--tools",
        default="memcheck,synccheck",
        help="Comma-separated compute-sanitizer tools (default: memcheck,synccheck).",
    )
    parser.add_argument(
        "--all-tools",
        action="store_true",
        help="Run all four tools: memcheck,racecheck,initcheck,synccheck.",
    )
    parser.add_argument(
        "--binary",
        default=None,
        help="Explicit GPU test binary path (skips `zig build build-gpu-qa`).",
    )
    parser.add_argument(
        "--max-vram-mib",
        type=int,
        default=18000,
        help="Abort if current GPU VRAM usage >= this threshold (default: 18000 MiB).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=90,
        help="Per-tool timeout in seconds (default: 90).",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip `zig build build-gpu-qa` and reuse existing binaries in zig-out/bin/.",
    )
    args = parser.parse_args()

    sanitizer = find_cuda_tool("compute-sanitizer")
    if not sanitizer:
        print("gpu_sanitizer: compute-sanitizer not found in PATH or /opt/cuda/bin", file=sys.stderr)
        return 2

    try:
        gpu_name, used_mib, total_mib, temp_c, sm_mhz = query_gpu()
    except (RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        print(f"gpu_sanitizer: failed to query GPU via nvidia-smi: {exc}", file=sys.stderr)
        return 2

    print(
        f"GPU: {gpu_name} | VRAM: {used_mib}/{total_mib} MiB | "
        f"Temp: {temp_c} C | SM: {sm_mhz} MHz"
    )
    if used_mib >= args.max_vram_mib:
        print(
            f"gpu_sanitizer: ABORT — VRAM {used_mib} MiB >= guard {args.max_vram_mib} MiB "
            "(unload models or free VRAM before running compute-sanitizer)",
            file=sys.stderr,
        )
        return 1

    binaries: List[str] = []
    if args.binary:
        binaries.append(args.binary)
    else:
        if not args.skip_build:
            print("Building lightweight GPU QA binaries (`zig build build-gpu-qa`)...")
            build = subprocess.run(["zig", "build", "build-gpu-qa"], check=False)
            if build.returncode != 0:
                print("gpu_sanitizer: `zig build build-gpu-qa` failed", file=sys.stderr)
                return build.returncode
        if args.target in ("levels", "all"):
            binaries.append("zig-out/bin/gpu-levels")
        if args.target in ("barrier", "all"):
            binaries.append("zig-out/bin/gpu-barrier")

    for binary in binaries:
        if not os.access(binary, os.X_OK):
            print(f"gpu_sanitizer: binary not executable: {binary}", file=sys.stderr)
            return 2

    tools = (
        ["memcheck", "racecheck", "initcheck", "synccheck"]
        if args.all_tools
        else [t.strip() for t in args.tools.split(",") if t.strip()]
    )

    all_ok = True
    for binary in binaries:
        for tool in tools:
            ok, errs, elapsed, output = run_sanitizer(sanitizer, tool, binary, args.timeout)
            status = "PASS" if ok else "FAIL"
            err_str = f"{errs} errors" if errs >= 0 else "error/timeout"
            print(f"  [{status}] {os.path.basename(binary):<12} {tool:<10} {elapsed:5.1f}s  ({err_str})")
            if not ok:
                all_ok = False
                tail = "\n".join(output.strip().splitlines()[-25:])
                print(tail, file=sys.stderr)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
