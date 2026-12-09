#!/usr/bin/env python3
"""QSA block access-pattern analyzer & offline 2-tier KV cache simulator (#6).

Reads binary traces emitted by `zig build trace-qsa` (`zig-out/bench/qsa_trace_*.bin`)
and computes:
  1. Step-to-step churn (t-1 -> t) and mean block persistence per QSA layer.
  2. Working-set size over 10 / 50 / 100 / 200 / N consecutive decode steps.
  3. 10x10 inter-layer overlap matrix across backbone QSA layers (blk.3..39),
     plus blk.39 <-> blk.40 (MTP) and blk.40(t) -> blk.3..39(t+1) predictive overlap.
  4. Multi-row MTP union size |union_{t=1..K} Omega_t| for K = 2, 3, 4.
  5. Offline 2-tier KV cache simulation (LRU, LFU, LRU+Sink, Belady OPT) at
     fractional context budgets (12.5%, 25%, 50% — modeling 256 MiB / 512 MiB /
     1 GiB at 128k-256k ctx) and absolute VRAM budgets for both q8_0
     (4,352 B/block/layer) and 4-bit SealKV (2,176 B/block/layer), estimating
     PCIe 4.0 x16 (25 GB/s) transfer cost in ms/token.

Usage:
  python3 tools/qsa_sim.py zig-out/bench/qsa_trace_24k.bin
  python3 tools/qsa_sim.py --self-test
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
import heapq
import math
import struct
import sys
from typing import Dict, List, Sequence, Set, Tuple

MAGIC = 0x51534154  # "QSAT"
HEADER_FMT = "<8I"
HEADER_BYTES = struct.calcsize(HEADER_FMT)

# Qwen4-35B-A3B QSA geometry (n_kv_head=2, head_dim=256, K+V, compress_ratio=4):
# - q8_0:  272 B/head * 2 heads * 2 (K+V) = 1,088 B/tok/layer -> 4,352 B/block/layer
# - 4-bit: ~136 B/head * 2 heads * 2 (K+V) =   544 B/tok/layer -> 2,176 B/block/layer
BYTES_PER_BLOCK_Q8 = 4352
BYTES_PER_BLOCK_Q4 = 2176
PCIE4_X16_GBPS = 25.0  # practical pinned HtoD DMA bandwidth (GB/s)

LAYER_NAMES = [f"blk.{3 + 4 * i}" for i in range(10)] + ["blk.40(MTP)"]


def load_trace(path: str) -> Tuple[dict, List[List[Tuple[int, ...]]]]:
    """Loads a binary QSA trace into `[step][layer] -> tuple[block_id, ...]`."""
    with open(path, "rb") as f:
        hdr_raw = f.read(HEADER_BYTES)
        if len(hdr_raw) != HEADER_BYTES:
            raise ValueError(f"truncated header in {path}")
        magic, version, n_steps, n_layers, top_blocks, kpool, prompt_len, _ = struct.unpack(
            HEADER_FMT, hdr_raw
        )
        if magic != MAGIC or version != 1:
            raise ValueError(f"bad trace magic/version: {magic:#x} v{version}")
        total_u32 = n_steps * n_layers * top_blocks
        body = f.read()
        if len(body) != total_u32 * 4:
            raise ValueError(f"expected {total_u32 * 4} bytes, got {len(body)}")
        flat = struct.unpack(f"<{total_u32}I", body)

    trace: List[List[Tuple[int, ...]]] = []
    idx = 0
    for _ in range(n_steps):
        step_layers: List[Tuple[int, ...]] = []
        for _ in range(n_layers):
            step_layers.append(flat[idx : idx + top_blocks])
            idx += top_blocks
        trace.append(step_layers)

    meta = {
        "n_steps": n_steps,
        "n_layers": n_layers,
        "top_blocks": top_blocks,
        "kpool": kpool,
        "prompt_len": prompt_len,
        "n_pools": prompt_len // kpool,
    }
    return meta, trace


def analyze_churn_and_persistence(
    sets: List[List[Set[int]]], n_layers: int, top_blocks: int
) -> List[dict]:
    """Computes step-to-step churn (fraction of new blocks) and mean run persistence."""
    n_steps = len(sets)
    out = []
    for lyr in range(n_layers):
        churns = []
        for t in range(1, n_steps):
            prev_s = sets[t - 1][lyr]
            cur_s = sets[t][lyr]
            new_cnt = len(cur_s - prev_s)
            churns.append(new_cnt / max(1, len(cur_s)))
        mean_churn = sum(churns) / max(1, len(churns))

        # Mean persistence = average consecutive steps a block stays selected.
        runs: List[int] = []
        active: Dict[int, int] = {}
        for t in range(n_steps):
            cur_s = sets[t][lyr]
            ended = [b for b in active if b not in cur_s]
            for b in ended:
                runs.append(active.pop(b))
            for b in cur_s:
                active[b] = active.get(b, 0) + 1
        runs.extend(active.values())
        mean_persist = sum(runs) / max(1, len(runs))

        # Sink/recency concentration: how many blocks are in the first 16 pools (sink)
        # or last 64 pools (recent tail).
        out.append(
            {
                "layer": LAYER_NAMES[lyr] if lyr < len(LAYER_NAMES) else f"L{lyr}",
                "churn": mean_churn,
                "persistence": mean_persist,
                "new_blocks_per_step": mean_churn * top_blocks,
            }
        )
    return out


def analyze_working_set(
    sets: List[List[Set[int]]], n_backbone: int, windows: Sequence[int]
) -> Dict[int, Tuple[float, int]]:
    """Returns `{window: (mean_unique_blocks_per_layer, total_unique_across_backbone)}`."""
    n_steps = len(sets)
    res: Dict[int, Tuple[float, int]] = {}
    for w in windows:
        eff_w = min(w, n_steps)
        per_layer_counts = []
        for lyr in range(n_backbone):
            u: Set[int] = set()
            for t in range(eff_w):
                u.update(sets[t][lyr])
            per_layer_counts.append(len(u))
        res[eff_w] = (sum(per_layer_counts) / n_backbone, sum(per_layer_counts))
    return res


def analyze_inter_layer_overlap(
    sets: List[List[Set[int]]], n_layers: int
) -> List[List[float]]:
    """Computes `n_layers x n_layers` mean overlap `|A & B| / |A|` at the same step."""
    n_steps = len(sets)
    mat = [[0.0] * n_layers for _ in range(n_layers)]
    for i in range(n_layers):
        for j in range(n_layers):
            if i == j:
                mat[i][j] = 1.0
                continue
            tot = 0.0
            for t in range(n_steps):
                a = sets[t][i]
                b = sets[t][j]
                tot += len(a & b) / max(1, len(a))
            mat[i][j] = tot / n_steps
    return mat


def analyze_mtp_union(
    sets: List[List[Set[int]]], n_backbone: int, ks: Sequence[int] = (2, 3, 4)
) -> Dict[int, Tuple[float, float]]:
    """Computes mean `|union_{t..t+K-1} Omega_t|` per layer and amortization vs `K*512`."""
    n_steps = len(sets)
    out: Dict[int, Tuple[float, float]] = {}
    for k in ks:
        if n_steps < k:
            continue
        unions = []
        for lyr in range(n_backbone):
            for t in range(0, n_steps - k + 1, k):
                u: Set[int] = set()
                for off in range(k):
                    u.update(sets[t + off][lyr])
                unions.append(len(u))
        mean_u = sum(unions) / max(1, len(unions))
        base = len(sets[0][0]) * k
        out[k] = (mean_u, mean_u / max(1, base))
    return out


def sim_lru(layer_steps: List[Set[int]], capacity: int) -> Tuple[int, int]:
    """Simulates a per-layer LRU block cache. Returns `(hits, misses)` after warmup."""
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    misses = 0
    # Warmup on step 0 without counting misses (prefill leaves recent/initial blocks hot).
    for b in layer_steps[0]:
        if len(cache) < capacity:
            cache[b] = None
    for s in layer_steps[1:]:
        for b in s:
            if b in cache:
                cache.move_to_end(b)
                hits += 1
            else:
                misses += 1
                if capacity > 0:
                    if len(cache) >= capacity:
                        cache.popitem(last=False)
                    cache[b] = None
    return hits, misses


def sim_lfu(layer_steps: List[Set[int]], capacity: int) -> Tuple[int, int]:
    """Simulates a per-layer LFU (recency tie-break) block cache."""
    freq: Dict[int, int] = {}
    last_used: Dict[int, int] = {}
    in_cache: Set[int] = set()
    heap: List[Tuple[int, int, int]] = []  # (freq, last_used, block)
    hits = 0
    misses = 0
    tick = 0

    def touch(b: int) -> None:
        nonlocal tick
        tick += 1
        f = freq.get(b, 0) + 1
        freq[b] = f
        last_used[b] = tick
        heapq.heappush(heap, (f, tick, b))

    for b in layer_steps[0]:
        if len(in_cache) < capacity:
            in_cache.add(b)
            touch(b)
    for s in layer_steps[1:]:
        for b in s:
            if b in in_cache:
                hits += 1
                touch(b)
            else:
                misses += 1
                if capacity > 0:
                    while len(in_cache) >= capacity:
                        f_old, t_old, cand = heapq.heappop(heap)
                        if cand in in_cache and freq.get(cand) == f_old and last_used.get(cand) == t_old:
                            in_cache.remove(cand)
                            break
                    in_cache.add(b)
                    touch(b)
    return hits, misses


def sim_lru_sink(layer_steps: List[Set[int]], capacity: int, sink_blocks: int = 16) -> Tuple[int, int]:
    """LRU cache that permanently pins the first `sink_blocks` attention-sink pools."""
    pinned = set(range(min(sink_blocks, capacity)))
    dyn_cap = max(0, capacity - len(pinned))
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    misses = 0
    for b in layer_steps[0]:
        if b not in pinned and len(cache) < dyn_cap:
            cache[b] = None
    for s in layer_steps[1:]:
        for b in s:
            if b in pinned:
                hits += 1
            elif b in cache:
                cache.move_to_end(b)
                hits += 1
            else:
                misses += 1
                if dyn_cap > 0:
                    if len(cache) >= dyn_cap:
                        cache.popitem(last=False)
                    cache[b] = None
    return hits, misses


def sim_belady_opt(layer_steps: List[Set[int]], capacity: int) -> Tuple[int, int]:
    """Offline Belady OPT (evict block whose next use is farthest in the future)."""
    n_steps = len(layer_steps)
    next_use: Dict[int, List[int]] = defaultdict(list)
    for t in range(n_steps - 1, 0, -1):
        for b in layer_steps[t]:
            next_use[b].append(t)

    in_cache: Set[int] = set()
    heap: List[Tuple[int, int]] = []  # (-next_step, block)
    hits = 0
    misses = 0
    inf = n_steps + 10

    def push_next(b: int, cur_t: int) -> None:
        uses = next_use.get(b)
        while uses and uses[-1] <= cur_t:
            uses.pop()
        nxt = uses[-1] if uses else inf
        heapq.heappush(heap, (-nxt, b))

    for b in layer_steps[0]:
        if len(in_cache) < capacity:
            in_cache.add(b)
            push_next(b, 0)

    for t in range(1, n_steps):
        s = layer_steps[t]
        for b in s:
            if b in in_cache:
                hits += 1
                push_next(b, t)
            else:
                misses += 1
                if capacity > 0:
                    while len(in_cache) >= capacity:
                        neg_nxt, cand = heapq.heappop(heap)
                        if cand not in in_cache:
                            continue
                        uses = next_use.get(cand)
                        while uses and uses[-1] <= t:
                            uses.pop()
                        true_nxt = uses[-1] if uses else inf
                        if -neg_nxt == true_nxt:
                            in_cache.remove(cand)
                            break
                        heapq.heappush(heap, (-true_nxt, cand))
                    in_cache.add(b)
                    push_next(b, t)
    return hits, misses


def evaluate_policy(
    sets: List[List[Set[int]]],
    n_backbone: int,
    cap_per_layer: int,
    sim_fn,
    bytes_per_block: int,
) -> Tuple[float, float, float]:
    """Returns `(hit_rate, misses_per_token_all_layers, pcie_ms_per_token)`."""
    tot_hits = 0
    tot_misses = 0
    n_eval_steps = max(1, len(sets) - 1)
    for lyr in range(n_backbone):
        layer_steps = [sets[t][lyr] for t in range(len(sets))]
        h, m = sim_fn(layer_steps, cap_per_layer)
        tot_hits += h
        tot_misses += m
    hit_rate = tot_hits / max(1, tot_hits + tot_misses)
    misses_per_tok = tot_misses / n_eval_steps
    pcie_ms = (misses_per_tok * bytes_per_block) / (PCIE4_X16_GBPS * 1e6)
    return hit_rate, misses_per_tok, pcie_ms


def run_report(path: str) -> None:
    meta, trace = load_trace(path)
    n_steps = meta["n_steps"]
    n_layers = meta["n_layers"]
    n_backbone = min(10, n_layers)
    top_blocks = meta["top_blocks"]
    prompt_len = meta["prompt_len"]
    n_pools = meta["n_pools"]

    sets = [[set(trace[t][l]) for l in range(n_layers)] for t in range(n_steps)]

    print(f"=== QSA Access-Pattern Report ({path}) ===")
    print(
        f"prompt={prompt_len} tok ({n_pools} 4-tok pools), decode={n_steps} steps, "
        f"layers={n_layers} ({n_backbone} backbone QSA + {n_layers - n_backbone} MTP), "
        f"top_blocks={top_blocks}/step/layer"
    )
    print()

    # 1. Churn & persistence
    churn_stats = analyze_churn_and_persistence(sets, n_layers, top_blocks)
    bb_churn = sum(x["churn"] for x in churn_stats[:n_backbone]) / n_backbone
    bb_persist = sum(x["persistence"] for x in churn_stats[:n_backbone]) / n_backbone
    print("1. Step-to-Step Churn (t-1 -> t) & Mean Block Persistence")
    print(f"   {'Layer':<12} {'Churn %':>8} {'New blk/step':>13} {'Mean Persist (steps)':>21}")
    for row in churn_stats:
        print(
            f"   {row['layer']:<12} {row['churn']*100:7.2f}% {row['new_blocks_per_step']:13.1f} {row['persistence']:21.2f}"
        )
    print(
        f"   {'BACKBONE AVG':<12} {bb_churn*100:7.2f}% {bb_churn*top_blocks:13.1f} {bb_persist:21.2f}"
    )
    print("   (Reference: Intel token-level DSA arXiv:2603.13430 reported ~55% churn, 1.82 steps)")
    print()

    # 2. Working-set size
    ws = analyze_working_set(sets, n_backbone, (10, 50, 100, 200, n_steps))
    print("2. Working-Set Size (Unique 4-tok blocks accessed over consecutive decode steps)")
    print(
        f"   {'Window':>8} {'Mean blk/layer':>15} {'% of ctx':>9} {'Total 10L (q8_0)':>18} {'Total 10L (4-bit)':>18}"
    )
    for w, (mean_blk, tot_blk) in ws.items():
        pct = mean_blk / max(1, n_pools) * 100.0
        mib_q8 = tot_blk * BYTES_PER_BLOCK_Q8 / (1024 * 1024)
        mib_q4 = tot_blk * BYTES_PER_BLOCK_Q4 / (1024 * 1024)
        print(f"   {w:5d} st {mean_blk:15.1f} {pct:8.1f}% {mib_q8:14.1f} MiB {mib_q4:14.1f} MiB")
    print()

    # 3. Inter-layer overlap
    ov = analyze_inter_layer_overlap(sets, n_layers)
    off_diag = [ov[i][j] for i in range(n_backbone) for j in range(n_backbone) if i != j]
    adj_diag = [ov[i][i + 1] for i in range(n_backbone - 1)]
    print("3. Inter-Layer Overlap Matrix (10x10 Backbone QSA, % shared blocks at same step)")
    hdr = "   " + " " * 9 + "".join(f"{LAYER_NAMES[j]:>7}" for j in range(n_backbone))
    print(hdr)
    for i in range(n_backbone):
        row_s = "".join(f"{ov[i][j]*100:6.1f}%" for j in range(n_backbone))
        print(f"   {LAYER_NAMES[i]:<9}{row_s}")
    print(
        f"   Backbone off-diagonal mean: {sum(off_diag)/len(off_diag)*100:.1f}% | "
        f"adjacent layers mean: {sum(adj_diag)/len(adj_diag)*100:.1f}%"
    )
    if n_layers > n_backbone:
        mtp_idx = n_backbone
        print(
            f"   MTP blk.40 <-> blk.39 same-step overlap: {ov[mtp_idx][n_backbone - 1]*100:.1f}% | "
            f"MTP <-> all backbone mean: {sum(ov[mtp_idx][j] for j in range(n_backbone))/n_backbone*100:.1f}%"
        )
        # Predictive overlap: blk.40(t) vs blk.3..39(t+1)
        pred_ov = []
        for t in range(n_steps - 1):
            m_set = sets[t][mtp_idx]
            for j in range(n_backbone):
                pred_ov.append(len(m_set & sets[t + 1][j]) / max(1, len(sets[t + 1][j])))
        print(f"   Predictive blk.40(t) -> backbone(t+1) mean overlap: {sum(pred_ov)/len(pred_ov)*100:.1f}%")
    print()

    # 4. Multi-row MTP union size
    unions = analyze_mtp_union(sets, n_backbone, (2, 3, 4))
    print("4. Multi-Row MTP Union Size |union_{t=1..K} Omega_t| (per QSA layer)")
    print(f"   {'K rows':>6} {'Mean union blk':>15} {'vs K*512':>10} {'Unique blk / tok':>17}")
    for k, (mean_u, ratio) in unions.items():
        print(f"   K={k:<4} {mean_u:15.1f} {ratio*100:9.1f}% {mean_u/k:17.1f}")
    print()

    # 5. Offline 2-tier KV cache simulator
    print("5. Offline 2-Tier KV Cache Simulator (10 backbone QSA layers, PCIe 4.0 x16 = 25 GB/s)")
    print("   a) Fractional context budgets (models 256 MiB / 512 MiB / 1 GiB VRAM at 128k-256k ctx):")
    print(
        f"   {'Cap (% ctx)':<13} {'Blk/lyr':>8} {'Policy':<10} {'Hit %':>8} {'Miss/tok':>10} "
        f"{'PCIe q8_0':>11} {'PCIe 4-bit':>11}"
    )
    for frac in (0.125, 0.25, 0.375, 0.50):
        cap = max(top_blocks, int(round(n_pools * frac)))
        for name, fn in (
            ("LRU", sim_lru),
            ("LFU", sim_lfu),
            ("LRU+Sink16", sim_lru_sink),
            ("Belady OPT", sim_belady_opt),
        ):
            hr, mpt, ms_q8 = evaluate_policy(sets, n_backbone, cap, fn, BYTES_PER_BLOCK_Q8)
            ms_q4 = (mpt * BYTES_PER_BLOCK_Q4) / (PCIE4_X16_GBPS * 1e6)
            print(
                f"   {frac*100:5.1f}% ctx    {cap:8d} {name:<10} {hr*100:7.2f}% {mpt:10.1f} "
                f"{ms_q8:8.3f} ms {ms_q4:8.3f} ms"
            )
    print()

    print("   b) Absolute VRAM budgets at current trace length (q8_0 = 4.25 KiB/blk/lyr, 4-bit = 2.125 KiB/blk/lyr):")
    print(
        f"   {'VRAM':<9} {'Fmt':<6} {'Blk/lyr':>8} {'LRU Hit%':>9} {'LRU Miss/t':>11} {'PCIe ms/t':>10} "
        f"{'OPT Hit%':>9} {'OPT ms/t':>10}"
    )
    for mib in (32, 64, 128, 256, 512, 1024):
        for fmt_name, bpb in (("q8_0", BYTES_PER_BLOCK_Q8), ("4-bit", BYTES_PER_BLOCK_Q4)):
            cap = (mib * 1024 * 1024) // (n_backbone * bpb)
            lru_hr, lru_m, lru_ms = evaluate_policy(sets, n_backbone, cap, sim_lru, bpb)
            opt_hr, _, opt_ms = evaluate_policy(sets, n_backbone, cap, sim_belady_opt, bpb)
            print(
                f"   {mib:4d} MiB  {fmt_name:<6} {cap:8d} {lru_hr*100:8.2f}% {lru_m:11.1f} "
                f"{lru_ms:7.3f} ms {opt_hr*100:8.2f}% {opt_ms:7.3f} ms"
            )


def self_test() -> None:
    """Runs deterministic sanity tests on all metrics and cache policies."""
    # Synthetic trace: 10 steps, 2 layers, 4 blocks/step.
    # Step t selects {0, 1, t+2, t+3} -> 50% churn (2 new out of 4), 2 permanent hot blocks.
    sets = [
        [{0, 1, t + 2, t + 3}, {0, 1, t + 2, t + 3}]
        for t in range(10)
    ]
    ch = analyze_churn_and_persistence(sets, 2, 4)
    assert math.isclose(ch[0]["churn"], 0.25, abs_tol=1e-6), f"got {ch[0]['churn']}"
    # LRU with cap=4: step 0 loads {0,1,2,3}; each step t>=1 has {0,1,t+2} hit (3) and {t+3} miss (1) -> 75% hit.
    h, m = sim_lru([s[0] for s in sets], 4)
    assert h == 27 and m == 9, f"LRU expected 27/9, got {h}/{m}"
    h_opt, m_opt = sim_belady_opt([s[0] for s in sets], 4)
    assert h_opt >= h and m_opt <= m, f"OPT ({h_opt}/{m_opt}) must beat or equal LRU ({h}/{m})"
    h_lfu, m_lfu = sim_lfu([s[0] for s in sets], 4)
    assert h_lfu + m_lfu == 36
    h_sink, m_sink = sim_lru_sink([s[0] for s in sets], 4, sink_blocks=2)
    assert h_sink == 27 and m_sink == 9
    print("qsa_sim.py self-test OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze QSA block trace & simulate 2-tier KV cache (#6)")
    ap.add_argument("trace", nargs="?", help="Path to binary trace from `zig build trace-qsa`")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.trace:
        ap.error("provide a trace file path or --self-test")
    run_report(args.trace)


if __name__ == "__main__":
    main()
