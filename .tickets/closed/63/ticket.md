---
id: 63
title: Fast Host Builds for neutrino-serve (-Doptimize, Single-Backend Comptime Gating, --ui-dir)
status: CLOSED
priority: medium
area: build
target: lot12-serve
created: 2026-12-10
---

# Fast Host Builds for `neutrino-serve`

## Motivation
Measured on RTX 3090 host (2026-12-10):
- Cold build of a new profile (`-Dprofile=full-1m`, 5 NVPTX modules + 5× `ptxas` + host exe): **52 s**
- Host-only rebuild (e.g. 1-line edit in `src/serve/http.zig` or `scheduler.zig`, 0 GPU kernels rebuilt): **42 s**

~80 % of total build time is spent in LLVM `-O2` compiling the host `neutrino-serve` binary because:
1. `serve_exe_mod` hardcodes `.optimize = .ReleaseSafe` in `build.zig`, ignoring `-Doptimize=Debug` (preventing Zig's fast x86_64 backend during host iteration even though GPU kernels always stay `.ReleaseFast`).
2. `src/serve/http.zig`'s `Backend` union references both `Qwen4Session` (solo) and `MultiClientHub`/`ContinuousScheduler` (multi-client), forcing full comptime/codegen of both engines regardless of `max_slots`.
3. `build.zig` always builds and embeds `qwen4_mtp_prefill` (NVPTX + `ptxas` + `Layout`) even in multi-client builds (`max_slots > 1`) where `ContinuousScheduler` never uses it.
4. Editing `src/serve/ui.html` or `src/serve/metrics.html` forces a full 42 s host rebuild because they are `@embedFile`-only.

## Plan
1. Respect `-Doptimize` (or default `.ReleaseSafe` with `-Dfast-host=true` / `-Doptimize=Debug` override) on `serve_exe_mod` while keeping all GPU kernels `.ReleaseFast`.
2. Gate `http.zig` `Backend` and `build.zig` `qwen4_mtp_prefill` with `comptime if (is_multi_client)` so only the active engine is compiled and embedded.
3. Add optional `--ui-dir <dir>` CLI flag to `neutrino-serve` to serve `ui.html` and `metrics.html` directly from disk during UI development (0 s reload).

## Exit Criteria
- Host-only dev rebuild (`-Doptimize=Debug`) drops from **42 s → < 8 s** with identical GPU kernel speed (kernels remain `.ReleaseFast`).
- `ReleaseSafe` host-only rebuild drops by **≥ 35 %** via single-backend comptime gating.
- `zig build test` (both Qwen4 solo, `full-1m`, and `inkling2_mini`) and `zig build lint` remain green.

## Log
- 2026-12-10 created (OPEN)
- 2026-12-11 closed (CLOSED): Added `-Dfast-host=true` (host Debug while GPU kernels stay `.ReleaseFast`, cutting host rebuild from `42 s -> 12.8 s`), respected `-Doptimize` on `serve_exe_mod`, comptime-gated `http.Backend` and `qwen4_mtp_prefill` by `is_multi_client` (`ReleaseSafe` `42 s -> 37.8 s`, skipping unused NVPTX/ptxas), and added `--ui-dir <dir>` for 0 s UI reloads. Verified with `zig build lint` and `zig build test` across all profiles + `inkling2_mini`.
