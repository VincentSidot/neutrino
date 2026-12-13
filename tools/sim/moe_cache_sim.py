#!/usr/bin/env python3
"""Offline simulator for Qwen4-35B-A3B elastic MoE expert caching (#22).

Reads a binary trace `[n_tokens][40][8]u32` captured by `test-qwen4-moe-trace`
and evaluates:
1. Per-layer routing skew (Zipf concentration across the 40 layers).
2. Hit rates, miss counts, and PCIe promotion traffic for:
   - Static Oracle (per-layer and global non-uniform),
   - Per-layer LRU,
   - Per-layer Decay-LFU (admission-gated: only promote if score > victim),
   - Global-Pool Decay-LFU (automatic non-uniform VRAM allocation across layers!).
3. Projected RTX 3090 decode speed (tok/s) using our measured PCIe Gen3 x16
   zero-copy bandwidth (134 us / cold expert, 5.8 ms base decode step).
"""

import argparse
from collections import Counter, OrderedDict
import heapq
import struct
import sys


N_LAYERS = 40
N_EXPERTS = 256
TOP_K = 8
EXPERT_MIB = 1664.0 / 1024.0  # 1.625 MiB per (layer, expert)
BASE_DECODE_MS = 5.80         # RTX 3090 B=1 100% resident Qwen4-35B-A3B
MISS_US_ZEROCOPY = 134.0      # Measured LDG.E.128 zero-copy PCIe Gen3 x16


def load_trace(path: str):
    raw = open(path, "rb").read()
    total_u32 = len(raw) // 4
    per_tok = N_LAYERS * TOP_K
    n_tok = total_u32 // per_tok
    vals = struct.unpack(f"<{n_tok * per_tok}I", raw[: n_tok * per_tok * 4])
    trace = []
    idx = 0
    for _ in range(n_tok):
        layers = []
        for _ in range(N_LAYERS):
            layers.append(vals[idx : idx + TOP_K])
            idx += TOP_K
        trace.append(layers)
    return trace


def analyze_skew(trace):
    n_tok = len(trace)
    layer_counts = [Counter() for _ in range(N_LAYERS)]
    for tok in trace:
        for l, exps in enumerate(tok):
            layer_counts[l].update(exps)

    print(f"Loaded {n_tok} tokens x {N_LAYERS} layers x top-{TOP_K} ({n_tok * N_LAYERS * TOP_K:,} activations)")
    print("\n=== 1. Static Oracle Concentration (upper bound with fixed VRAM set) ===")
    for frac in (0.75, 0.50, 0.375, 0.25):
        k_uni = int(N_EXPERTS * frac)
        freed_gib = (1.0 - frac) * (N_LAYERS * N_EXPERTS * EXPERT_MIB) / 1024.0
        # Uniform per-layer oracle
        uni_hits = sum(sum(c for _, c in cnt.most_common(k_uni)) for cnt in layer_counts)
        uni_rate = uni_hits / (n_tok * N_LAYERS * TOP_K)
        # Global non-uniform oracle (top `40 * k_uni` (layer, expert) pairs overall)
        all_pairs = []
        for l, cnt in enumerate(layer_counts):
            for e, c in cnt.items():
                all_pairs.append((c, l, e))
        all_pairs.sort(reverse=True)
        glob_hits = sum(c for c, _, _ in all_pairs[: N_LAYERS * k_uni])
        glob_rate = glob_hits / (n_tok * N_LAYERS * TOP_K)
        print(
            f"  VRAM {int(frac*100):3d}% ({k_uni:3d}/256, free {freed_gib:5.2f} GiB): "
            f"uniform oracle = {uni_rate*100:5.2f}% | global non-uniform oracle = {glob_rate*100:5.2f}% (+{(glob_rate-uni_rate)*100:.2f}%)"
        )

    # Layer-group skew breakdown at 50% (128/256)
    print("\n  Per-layer top-128 coverage (50% VRAM):")
    for g_name, lo, hi in [("layers  0.. 9", 0, 10), ("layers 10..19", 10, 20), ("layers 20..29", 20, 30), ("layers 30..39", 30, 40)]:
        rates = [sum(c for _, c in layer_counts[l].most_common(128)) / (n_tok * TOP_K) for l in range(lo, hi)]
        print(f"    {g_name}: mean={sum(rates)/len(rates)*100:5.2f}%  min={min(rates)*100:5.2f}%  max={max(rates)*100:5.2f}%")


def sim_per_layer_lru(trace, cap_per_layer: int, warmup: int):
    caches = [OrderedDict() for _ in range(N_LAYERS)]
    hits = misses = promotes = 0
    for t, tok in enumerate(trace):
        for l, exps in enumerate(tok):
            c = caches[l]
            for e in exps:
                if e in c:
                    c.move_to_end(e)
                    if t >= warmup:
                        hits += 1
                else:
                    if t >= warmup:
                        misses += 1
                        promotes += 1
                    if len(c) >= cap_per_layer:
                        c.popitem(last=False)
                    c[e] = True
    return hits, misses, promotes


def sim_per_layer_decay_lfu(trace, cap_per_layer: int, warmup: int, decay: float = 0.995, gate: float = 1.0):
    """Per-layer exponential-decay LFU with admission gating (only promotes if
    cold expert's decayed score >= gate * min resident score)."""
    scores = [[0.0] * N_EXPERTS for _ in range(N_LAYERS)]
    resident = [set() for _ in range(N_LAYERS)]
    hits = misses = promotes = 0
    for t, tok in enumerate(trace):
        for l, exps in enumerate(tok):
            sc = scores[l]
            res = resident[l]
            # Decay all scores once per token
            for i in range(N_EXPERTS):
                sc[i] *= decay
            for e in exps:
                sc[e] += 1.0
                if e in res:
                    if t >= warmup:
                        hits += 1
                else:
                    if t >= warmup:
                        misses += 1
                    if len(res) < cap_per_layer:
                        res.add(e)
                        if t >= warmup:
                            promotes += 1
                    else:
                        victim = min(res, key=lambda x: sc[x])
                        if sc[e] >= gate * sc[victim]:
                            res.remove(victim)
                            res.add(e)
                            if t >= warmup:
                                promotes += 1
    return hits, misses, promotes


def sim_global_decay_lfu(trace, total_cap: int, warmup: int, decay: float = 0.995, gate: float = 1.05):
    """Single global VRAM slab pool shared across all 40 layers with decay-LFU
    and admission gating. Automatically allocates more VRAM slots to flatter
    layers and fewer to skewed layers."""
    scores = [0.0] * (N_LAYERS * N_EXPERTS)
    resident = set()
    hits = misses = promotes = 0
    # Maintain a lazy min-heap of (score, key) for fast victim lookup.
    heap = []
    for t, tok in enumerate(trace):
        # Decay all scores periodically (every token)
        for i in range(len(scores)):
            scores[i] *= decay
        for l, exps in enumerate(tok):
            base = l * N_EXPERTS
            for e in exps:
                k = base + e
                scores[k] += 1.0
                if k in resident:
                    if t >= warmup:
                        hits += 1
                else:
                    if t >= warmup:
                        misses += 1
                    if len(resident) < total_cap:
                        resident.add(k)
                        heapq.heappush(heap, (scores[k], k))
                        if t >= warmup:
                            promotes += 1
                    else:
                        # Refresh stale heap tops
                        while heap:
                            vs, vk = heap[0]
                            if vk not in resident:
                                heapq.heappop(heap)
                                continue
                            cur_s = scores[vk]
                            if abs(cur_s - vs) > 1e-6:
                                heapq.heapreplace(heap, (cur_s, vk))
                                continue
                            break
                        vs, vk = heap[0]
                        if scores[k] >= gate * vs:
                            heapq.heappop(heap)
                            resident.remove(vk)
                            resident.add(k)
                            heapq.heappush(heap, (scores[k], k))
                            if t >= warmup:
                                promotes += 1
    return hits, misses, promotes


def sim_wtinylfu(trace, cap_per_layer: int, warmup: int, window_frac: float = 0.20, decay: float = 0.992):
    """Per-layer W-TinyLFU: a small recency window (LRU) absorbs bursts/domain shifts
    and feeds candidates into a main Decay-LFU protected segment via admission gating."""
    w_cap = max(1, int(cap_per_layer * window_frac))
    m_cap = max(1, cap_per_layer - w_cap)
    win = [OrderedDict() for _ in range(N_LAYERS)]
    main = [set() for _ in range(N_LAYERS)]
    scores = [[0.0] * N_EXPERTS for _ in range(N_LAYERS)]
    hits = misses = promotes = 0

    for t, tok in enumerate(trace):
        for l, exps in enumerate(tok):
            sc = scores[l]
            w = win[l]
            m = main[l]
            for i in range(N_EXPERTS):
                sc[i] *= decay
            for e in exps:
                sc[e] += 1.0
                if e in m:
                    if t >= warmup:
                        hits += 1
                elif e in w:
                    w.move_to_end(e)
                    if t >= warmup:
                        hits += 1
                else:
                    if t >= warmup:
                        misses += 1
                    # Admit into window first (only promotes to VRAM if window has room
                    # or evicted window candidate beats main's coldest expert).
                    if len(w) < w_cap:
                        w[e] = True
                        if t >= warmup:
                            promotes += 1
                    else:
                        cand, _ = w.popitem(last=False)
                        if len(m) < m_cap:
                            m.add(cand)
                            w[e] = True
                            if t >= warmup:
                                promotes += 1
                        else:
                            victim = min(m, key=lambda x: sc[x])
                            if sc[cand] > sc[victim]:
                                m.remove(victim)
                                m.add(cand)
                            # `e` enters window (1 promotion for `e`)
                            w[e] = True
                            if t >= warmup:
                                promotes += 1
    return hits, misses, promotes


def sim_auto_bandit(trace, cap_per_layer: int, warmup: int, window_toks: int = 64, prom_weight: float = 0.20):
    """Adaptive 'auto' policy: runs lightweight shadow trackers for LRU and Decay-LFU
    and dynamically switches the active eviction/admission rule every `window_toks`
    based on measured `(misses + prom_weight * promotes)` with hysteresis."""
    # Active cache state (supports both LRU recency order and Decay-LFU scores simultaneously!)
    active_res = [OrderedDict() for _ in range(N_LAYERS)]
    active_sc = [[0.0] * N_EXPERTS for _ in range(N_LAYERS)]

    # Shadow trackers (tiny bitsets/orders on CPU)
    sh_lru = [OrderedDict() for _ in range(N_LAYERS)]
    sh_lfu_res = [set() for _ in range(N_LAYERS)]
    sh_lfu_sc = [[0.0] * N_EXPERTS for _ in range(N_LAYERS)]

    mode = "decay_lfu"  # start conservative on PCIe
    win_lru_cost = 0.0
    win_lfu_cost = 0.0
    switches = 0
    hits = misses = promotes = 0

    for t, tok in enumerate(trace):
        for l, exps in enumerate(tok):
            # Update shadow LRU
            sl = sh_lru[l]
            for e in exps:
                if e in sl:
                    sl.move_to_end(e)
                else:
                    win_lru_cost += 1.0 + prom_weight
                    if len(sl) >= cap_per_layer:
                        sl.popitem(last=False)
                    sl[e] = True

            # Update shadow Decay-LFU
            s_sc = sh_lfu_sc[l]
            s_res = sh_lfu_res[l]
            for i in range(N_EXPERTS):
                s_sc[i] *= 0.995
            for e in exps:
                s_sc[e] += 1.0
                if e not in s_res:
                    win_lfu_cost += 1.0
                    if len(s_res) < cap_per_layer:
                        s_res.add(e)
                        win_lfu_cost += prom_weight
                    else:
                        v = min(s_res, key=lambda x: s_sc[x])
                        if s_sc[e] >= 1.05 * s_sc[v]:
                            s_res.remove(v)
                            s_res.add(e)
                            win_lfu_cost += prom_weight

            # Execute active cache using selected `mode`
            a_sc = active_sc[l]
            a_res = active_res[l]
            for i in range(N_EXPERTS):
                a_sc[i] *= 0.995
            for e in exps:
                a_sc[e] += 1.0
                if e in a_res:
                    a_res.move_to_end(e)
                    if t >= warmup:
                        hits += 1
                else:
                    if t >= warmup:
                        misses += 1
                    if len(a_res) < cap_per_layer:
                        a_res[e] = True
                        if t >= warmup:
                            promotes += 1
                    elif mode == "lru":
                        a_res.popitem(last=False)
                        a_res[e] = True
                        if t >= warmup:
                            promotes += 1
                    else:  # decay_lfu
                        v = min(a_res.keys(), key=lambda x: a_sc[x])
                        if a_sc[e] >= 1.05 * a_sc[v]:
                            del a_res[v]
                            a_res[e] = True
                            if t >= warmup:
                                promotes += 1

        if (t + 1) % window_toks == 0:
            new_mode = "lru" if win_lru_cost < 0.97 * win_lfu_cost else ("decay_lfu" if win_lfu_cost < 0.97 * win_lru_cost else mode)
            if new_mode != mode:
                mode = new_mode
                if t >= warmup:
                    switches += 1
            win_lru_cost = 0.0
            win_lfu_cost = 0.0

    return hits, misses, promotes, mode, switches


def fmt_row(name, hits, misses, promotes, n_eval_toks):
    total = hits + misses
    hr = hits / total
    misses_per_tok = misses / n_eval_toks
    proms_per_tok = promotes / n_eval_toks
    # Zero-copy read latency (no overlap) + conservative 30% overlap estimate
    step_ms_no_ov = BASE_DECODE_MS + misses_per_tok * (MISS_US_ZEROCOPY / 1000.0)
    tps_no_ov = 1000.0 / step_ms_no_ov
    return (
        f"  {name:26s} | hit={hr*100:5.2f}% | miss/tok={misses_per_tok:5.1f} | "
        f"prom/tok={proms_per_tok:5.1f} | ~{step_ms_no_ov:5.1f} ms ({tps_no_ov:5.1f} tok/s B=1)"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", default="zig-out/bench/qwen4_moe_trace_2048.bin", nargs="?")
    ap.add_argument("--warmup", type=int, default=256)
    args = ap.parse_args()

    trace = load_trace(args.trace)
    analyze_skew(trace)

    n_eval = len(trace) - args.warmup
    print(f"\n=== 2. Online Cache Simulation (warmup={args.warmup}, eval={n_eval} tokens, PCIe Gen3 x16 134 us/miss) ===")
    for frac in (0.75, 0.50, 0.375, 0.25):
        cap = int(N_EXPERTS * frac)
        freed_gib = (1.0 - frac) * (N_LAYERS * N_EXPERTS * EXPERT_MIB) / 1024.0
        print(f"\n--- Resident {int(frac*100)}% ({cap}/256 experts/layer, {freed_gib:.2f} GiB VRAM freed) ---")
        h, m, p = sim_per_layer_lru(trace, cap, args.warmup)
        print(fmt_row("Per-layer LRU", h, m, p, n_eval))
        h, m, p = sim_per_layer_decay_lfu(trace, cap, args.warmup, decay=0.995, gate=1.05)
        print(fmt_row("Per-layer Decay-LFU (1.05)", h, m, p, n_eval))
        h, m, p = sim_wtinylfu(trace, cap, args.warmup)
        print(fmt_row("Per-layer W-TinyLFU", h, m, p, n_eval))
        h, m, p = sim_global_decay_lfu(trace, N_LAYERS * cap, args.warmup, decay=0.995, gate=1.05)
        print(fmt_row("Global-Pool Decay-LFU", h, m, p, n_eval))
        h, m, p, end_m, sw = sim_auto_bandit(trace, cap, args.warmup)
        print(fmt_row(f"AUTO bandit ({end_m}, sw={sw})", h, m, p, n_eval))


if __name__ == "__main__":
    sys.exit(main())
