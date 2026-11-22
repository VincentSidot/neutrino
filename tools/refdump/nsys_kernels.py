#!/usr/bin/env python3
"""Where llama.cpp's GPU time goes in a decode: analyse an nsys trace exported to SQLite.

    nsys profile -t cuda --cuda-graph-trace=node -o T tools/refdump/build/refdump \\
        --backend cuda --mode decode --taps none ...
    nsys export --type sqlite -o T.sqlite T.nsys-rep
    python3 tools/refdump/nsys_kernels.py T.sqlite [--last 32] [--top 30]

Tokens are delimited by the device-to-host copy of the logits (the largest
D2H memcpy, once per decode call). The first tokens (warm-up, CUDA-graph
capture) are dropped: statistics cover the last --last tokens.

Sections: (a) per-token wall time, launches, copies, kernel time and the time
no device work is running; (b) top kernels; (c) the MoE expert block of each
layer visit, from the fused top-k kernel to the weighted expert sum, with the
two expert matmuls (gate_up, then down) separated; (d) the expert matmul time
against a bandwidth floor. With a whole-graph trace (--cuda-graph-trace=graph)
only section (a) is meaningful: kernels inside graphs are not recorded.

Standard library only.
"""

import argparse
import re
import sqlite3
import sys
from collections import defaultdict

# ggml_type values (ggml/include/ggml.h, llama.cpp 690b87d88)
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 39: "MXFP4", 40: "NVFP4", 43: "F8_E4M3",
}

COPY_KINDS = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}


def short_name(demangled):
    """Drop the parameter list and casts: `mul_mat_vec_q<NVFP4,1,1,1,0>`."""
    s = demangled
    if s.startswith("void "):
        s = s[5:]
    depth = 0
    for i, ch in enumerate(s):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0 and i > 0:
            s = s[:i]
            break
    s = re.sub(r"\(ggml_type\)(\d+)", lambda m: GGML_TYPES.get(int(m.group(1)), "type" + m.group(1)), s)
    s = re.sub(r"\((?:int|bool|unsigned int|long|ggml_op|ggml_glu_op|ggml_unary_op)\)", "", s)
    s = re.sub(r"\(ggml_[a-z_]+\)", "", s)
    s = s.replace(", ", ",")
    if len(s) > 70:
        s = s[:67] + "..."
    return s


def merge_len(intervals):
    """Total length of the union of [start, end) intervals."""
    total = 0
    cur_s = cur_e = None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def has_table(c, name):
    return c.execute("select count(*) from sqlite_master where type='table' and name=?", (name,)).fetchone()[0] > 0


def token_bounds(c, boundary_bytes):
    """End times of the per-token logits D2H copy."""
    if boundary_bytes is None:
        row = c.execute(
            "select bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=2 group by bytes order by bytes desc limit 1"
        ).fetchone()
        if row is None:
            sys.exit("no device-to-host copy in the trace: cannot find token boundaries")
        boundary_bytes = row[0]
    ends = [r[0] for r in c.execute(
        "select end from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=2 and bytes=? order by start", (boundary_bytes,))]
    return boundary_bytes, ends


def load_kernels(c, t0, t1):
    q = """select k.start, k.end, s.value, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                  k.registersPerThread, k.staticSharedMemory + k.dynamicSharedMemory, k.graphId
           from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.demangledName
           where k.start >= ? and k.end <= ? order by k.start"""
    out = []
    names = {}
    for r in c.execute(q, (t0, t1)):
        n = names.get(r[2])
        if n is None:
            n = names[r[2]] = short_name(r[2])
        out.append({"start": r[0], "end": r[1], "name": n, "grid": (r[3], r[4], r[5]),
                    "block": (r[6], r[7], r[8]), "regs": r[9], "smem": r[10], "graph": r[11]})
    return out


def robust(what, intervals, ends, first, n):
    """Sum over the token of the median duration of the op at each position.

    Every steady-state token runs the same sequence of graphs and kernels, so
    the op at position j of each token is the same op. The median over tokens
    drops the occasional op stretched by another GPU client (the desktop
    compositor shares the card) or by a clock change; mean - median is the
    time lost to them.
    """
    per_tok = [[] for _ in range(n)]
    ti = 0
    for s, e in sorted(intervals):
        while ti < n and s >= ends[first + ti]:
            ti += 1
        if ti < n:
            per_tok[ti].append(e - s)
    lens = {len(x) for x in per_tok}
    if len(lens) != 1:
        print(f"{what} sequence differs between tokens ({sorted(lens)}): no position-wise median")
        return
    m = len(per_tok[0])
    med = sum(sorted(per_tok[t][j] for t in range(n))[n // 2] for j in range(m))
    mean = sum(map(sum, per_tok)) / n
    print(f"{what} time, median  {med / 1e3:9.1f} us  (position-wise median over tokens; mean - median = "
          f"{(mean - med) / 1e3:.1f} us lost to stretched {what}s)")


def section_a(c, ends, first, n):
    t0, t1 = ends[first - 1], ends[first + n - 1]
    wall = (t1 - t0) / n
    kern = list(c.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL where start >= ? and end <= ?", (t0, t1)))
    mcpy = list(c.execute(
        "select start, end, copyKind, bytes, graphNodeId is not null from CUPTI_ACTIVITY_KIND_MEMCPY "
        "where start >= ? and end <= ?", (t0, t1)))
    mset = list(c.execute(
        "select start, end, graphNodeId is not null from CUPTI_ACTIVITY_KIND_MEMSET where start >= ? and end <= ?",
        (t0, t1)))
    graphs = []
    if has_table(c, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
        graphs = list(c.execute(
            "select start, end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE where start >= ? and end <= ?", (t0, t1)))
    ksum = sum(e - s for s, e in kern)
    busy = merge_len([(s, e) for s, e in kern] + [(r[0], r[1]) for r in mcpy] + [(r[0], r[1]) for r in mset]
                     + graphs)
    print(f"== (a) per token, mean over tokens {first}..{first + n - 1} ({n} tokens) ==")
    walls = [(ends[i] - ends[i - 1]) / 1e3 for i in range(first, first + n)]
    walls_sorted = sorted(walls)
    print(f"wall time            {wall / 1e3:9.1f} us  (median {walls_sorted[n // 2]:.1f}, "
          f"min {walls_sorted[0]:.1f}, max {walls_sorted[-1]:.1f})  -> {1e9 / wall:.2f} tok/s")
    if graphs:
        print(f"CUDA graph launches  {len(graphs) / n:9.1f}       (GPU time in graphs {sum(e - s for s, e in graphs) / n / 1e3:.1f} us)")
    print(f"kernel launches      {len(kern) / n:9.1f}       (recorded individually)")
    by_kind = defaultdict(int)
    for r in mcpy:
        by_kind[(COPY_KINDS.get(r[2], str(r[2])), "in graph" if r[4] else "stream")] += 1
    kinds = ", ".join(f"{k[0]} {k[1]} {v / n:.1f}" for k, v in sorted(by_kind.items()))
    print(f"memcpy               {len(mcpy) / n:9.1f}       ({kinds})")
    print(f"memset               {len(mset) / n:9.1f}       (in graph {sum(r[2] for r in mset) / n:.1f})")
    print(f"sum of kernel times  {ksum / n / 1e3:9.1f} us  ({100 * ksum / (t1 - t0):.1f} % of wall)")
    print(f"device busy (union)  {busy / n / 1e3:9.1f} us  ({100 * busy / (t1 - t0):.1f} % of wall)")
    print(f"device idle          {(t1 - t0 - busy) / n / 1e3:9.1f} us  ({100 * (t1 - t0 - busy) / (t1 - t0):.1f} % of wall)")
    if kern:
        tiny = [e - s for s, e in kern if e - s < 2000]
        print(f"kernels under 2 us   {len(tiny) / n:9.1f}       ({sum(tiny) / n / 1e3:.1f} us of kernel time)")
        robust("kernel", [(s, e) for s, e in kern], ends, first, n)
    if graphs:
        robust("graph", graphs, ends, first, n)
    # gaps between consecutive device operations, bucketed
    ops = sorted([(s, e) for s, e in kern] + [(r[0], r[1]) for r in mcpy] + [(r[0], r[1]) for r in mset] + graphs)
    buckets = [(1000, "< 1 us"), (10000, "1-10 us"), (100000, "10-100 us"), (float("inf"), ">= 100 us")]
    gsum = defaultdict(int)
    gcnt = defaultdict(int)
    reach = t0
    for s, e in ops:
        if s > reach:
            g = s - reach
            for lim, lab in buckets:
                if g < lim:
                    gsum[lab] += g
                    gcnt[lab] += 1
                    break
        reach = max(reach, e)
    if t1 > reach:
        gsum[">= 100 us" if t1 - reach >= 100000 else "10-100 us"] += t1 - reach
    print("idle gaps by size    " + ", ".join(
        f"{lab}: {gcnt[lab] / n:.1f} x, {gsum[lab] / n / 1e3:.1f} us" for _, lab in buckets))
    if has_table(c, "CUPTI_ACTIVITY_KIND_RUNTIME"):
        rows = c.execute(
            "select s.value, count(*), sum(r.end - r.start) from CUPTI_ACTIVITY_KIND_RUNTIME r "
            "join StringIds s on s.id = r.nameId where r.start >= ? and r.end <= ? group by 1 order by 2 desc",
            (t0, t1)).fetchall()
        print("host API calls       " + ", ".join(
            f"{re.sub(r'_v[0-9]+$', '', name)} {cnt / n:.1f} ({tot / n / 1e3:.0f} us)" for name, cnt, tot in rows[:6]))
    print()
    return t0, t1


def section_b(kern, n, top):
    ktot = sum(k["end"] - k["start"] for k in kern)
    agg = defaultdict(lambda: [0, 0, []])
    for k in kern:
        a = agg[k["name"]]
        a[0] += 1
        a[1] += k["end"] - k["start"]
        a[2].append(k["end"] - k["start"])
    print(f"== (b) top kernels by time per token (kernel time {ktot / n / 1e3:.1f} us/token) ==")
    print(f"{'kernel':<70} {'launch/tok':>10} {'mean us':>8} {'med us':>7} {'us/tok':>8} {'share':>6}")
    rows = sorted(agg.items(), key=lambda kv: -kv[1][1])
    for name, (cnt, tot, ds) in rows[:top]:
        med = sorted(ds)[len(ds) // 2]
        print(f"{name:<70} {cnt / n:10.1f} {tot / cnt / 1e3:8.2f} {med / 1e3:7.2f} {tot / n / 1e3:8.1f} "
              f"{100 * tot / ktot:5.1f}%")
    rest = rows[top:]
    if rest:
        cnt = sum(v[0] for _, v in rest)
        tot = sum(v[1] for _, v in rest)
        print(f"{f'({len(rest)} others)':<70} {cnt / n:10.1f} {tot / max(cnt, 1) / 1e3:8.2f} {'':7} {tot / n / 1e3:8.1f} "
              f"{100 * tot / ktot:5.1f}%")
    print()


def is_expert_matmul(k, n_used):
    return k["grid"][1] == n_used and (k["name"].startswith("mul_mat_vec_q") or k["name"].startswith("mul_mat_q")
                                       or k["name"].startswith("mul_mat_vec_f"))


def section_c(kern, n, n_used, bytes_visit, bw):
    """MoE blocks: from each top-k kernel to the next weighted expert sum."""
    visits = []
    i = 0
    while i < len(kern):
        k = kern[i]
        if not k["name"].startswith("topk_moe"):
            i += 1
            continue
        router = kern[i - 1] if i > 0 else None
        j = i
        while j < len(kern) and not kern[j]["name"].startswith("moe_weighted_reduction"):
            j += 1
        if j == len(kern):
            break
        body = kern[i:j + 1]
        mms = [x for x in body if is_expert_matmul(x, n_used)]
        visits.append({"router": router, "body": body, "mms": mms})
        i = j + 1
    print(f"== (c) MoE expert block per layer visit ({len(visits) / n:.1f} visits per token) ==")
    if not visits:
        print("no topk_moe kernel found (whole-graph trace? use --cuda-graph-trace=node)\n")
        return []

    def mtype(v):
        m = re.match(r"mul_mat_vec_q<([A-Z0-9_]+)", v["mms"][0]["name"]) if v["mms"] else None
        return m.group(1) if m else "?"

    groups = defaultdict(list)
    for v in visits:
        groups[mtype(v)].append(v)
    for t, vs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        nv = len(vs)
        print(f"-- expert weights {t}: {nv / n:.1f} visits per token --")
        roles = defaultdict(lambda: [0, 0, set(), []])
        for v in vs:
            for r, m in zip(("gate_up", "down"), v["mms"]):
                a = roles[(r, m["name"])]
                a[0] += 1
                a[1] += m["end"] - m["start"]
                a[2].add((m["grid"], m["block"], m["regs"], m["smem"]))
                a[3].append(m["end"] - m["start"])
        print(f"{'role':<8} {'kernel':<36} {'per visit':>9} {'mean us':>8} {'med us':>7} {'max us':>7}  "
              "grid / block / regs / smem bytes")
        for (r, name), (cnt, tot, cfg, ds) in sorted(roles.items()):
            cfgs = "; ".join(f"{g} {b} r{rg} s{sm}" for g, b, rg, sm in sorted(cfg))
            ds.sort()
            print(f"{r:<8} {name:<36} {cnt / nv:9.2f} {tot / cnt / 1e3:8.2f} {ds[len(ds) // 2] / 1e3:7.2f} "
                  f"{ds[-1] / 1e3:7.2f}  {cfgs}")
        pattern = "".join("F" if v["mms"][1]["name"].endswith(",1,1,0>") else "u" for v in vs[:len(vs) // n])
        print(f"down kernel by visit in one token (F: fused template, u: plain): {pattern}")
        mm = sum(m["end"] - m["start"] for v in vs for m in v["mms"])
        mm_med = [sorted(m["end"] - m["start"] for v in vs for m in v["mms"][k:k + 1])[nv // 2] for k in (0, 1)]
        body = sum(k["end"] - k["start"] for v in vs for k in v["body"])
        span = sum(v["body"][-1]["end"] - v["body"][0]["start"] for v in vs)
        nb = sum(len(v["body"]) for v in vs)
        rtime = sum(v["router"]["end"] - v["router"]["start"] for v in vs if v["router"])
        print(f"expert matmuls (gate_up + down): {mm / nv / 1e3:.2f} us per visit (medians {mm_med[0] / 1e3:.2f} + "
              f"{mm_med[1] / 1e3:.2f}), {mm / n / 1e3:.1f} us per token, {2 * nv / n:.0f} launches per token")
        print(f"whole block topk..weighted sum:  {nb / nv:.1f} launches, {body / nv / 1e3:.2f} us of kernels, "
              f"{span / nv / 1e3:.2f} us span per visit; {body / n / 1e3:.1f} us of kernels per token")
        if vs[0]["router"]:
            print(f"kernel before topk (router):     {vs[0]['router']['name']} {vs[0]['router']['grid']}, "
                  f"{rtime / nv / 1e3:.2f} us per visit")
        small = defaultdict(lambda: [0, 0])
        for v in vs:
            for k in v["body"]:
                if any(k is m for m in v["mms"]):
                    continue
                a = small[(k["name"], k["grid"])]
                a[0] += 1
                a[1] += k["end"] - k["start"]
        print("other kernels in the block, in order of first appearance (per visit):")
        order = []
        for k in vs[0]["body"]:
            key = (k["name"], k["grid"])
            if key in small and key not in order:
                order.append(key)
        for key in order + [x for x in small if x not in order]:
            cnt, tot = small[key]
            print(f"    {key[0]:<56} grid {str(key[1]):<12} {cnt / nv:5.2f} x {tot / cnt / 1e3:6.2f} us")
        if bytes_visit and t == "NVFP4":
            floor = bytes_visit / bw * 1e6
            print(f"(d) floor {bytes_visit / 1e6:.1f} MB / {bw / 1e9:.0f} GB/s = {floor:.1f} us per visit: "
                  f"matmuls {mm / nv / 1e3 / floor:.2f}x the floor (mean), {sum(mm_med) / 1e3 / floor:.2f}x (medians), "
                  f"whole block {span / nv / 1e3 / floor:.2f}x (span)")
        print()
    return visits


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sqlite", help="nsys export --type sqlite output")
    ap.add_argument("--last", type=int, default=32, help="number of final tokens analysed (default 32)")
    ap.add_argument("--top", type=int, default=30, help="rows of the top-kernel table")
    ap.add_argument("--boundary-bytes", type=int, default=None,
                    help="size of the per-token D2H logits copy (default: largest D2H copy)")
    ap.add_argument("--n-used", type=int, default=8, help="experts used per token (grid Y of the expert matmuls)")
    ap.add_argument("--visit-bytes", type=float, default=35.8e6,
                    help="gate_up + down weight bytes of the used experts per NVFP4 visit")
    ap.add_argument("--bandwidth", type=float, default=936e9, help="DRAM bandwidth, bytes/s")
    ap.add_argument("--sms", type=int, default=82, help="SM count (RTX 3090: 82)")
    a = ap.parse_args()

    c = sqlite3.connect(f"file:{a.sqlite}?mode=ro", uri=True)
    bb, ends = token_bounds(c, a.boundary_bytes)
    if len(ends) < a.last + 1:
        sys.exit(f"only {len(ends)} tokens in the trace, need more than --last {a.last}")
    first = len(ends) - a.last
    print(f"trace {a.sqlite}: {len(ends)} tokens (boundary: D2H copy of {bb} bytes)\n")
    t0, t1 = section_a(c, ends, first, a.last)
    kern = load_kernels(c, t0, t1)
    if not kern:
        print("no individual kernels recorded in the window (whole-graph trace): sections b-e skipped")
        return
    section_b(kern, a.last, a.top)
    section_c(kern, a.last, a.n_used, a.visit_bytes, a.bandwidth)
    section_e(kern, a.last, a.sms)


def section_e(kern, n, sms):
    """Launch sizes: how much of the kernel time goes to grids that cannot fill the GPU."""
    buckets = [(1, "1 CTA"), (sms - 1, f"2-{sms - 1} CTAs"), (10 * sms - 1, f"{sms}-{10 * sms - 1} CTAs"),
               (float("inf"), f">= {10 * sms} CTAs")]
    agg = defaultdict(list)
    for k in kern:
        ctas = k["grid"][0] * k["grid"][1] * k["grid"][2]
        for lim, lab in buckets:
            if ctas <= lim:
                agg[lab].append(k["end"] - k["start"])
                break
    ktot = sum(k["end"] - k["start"] for k in kern)
    print(f"== (e) kernels by grid size ({sms} SMs) ==")
    print(f"{'grid':<16} {'launch/tok':>10} {'us/tok':>8} {'share':>6} {'med us':>7}")
    for _, lab in buckets:
        ds = sorted(agg[lab])
        if ds:
            print(f"{lab:<16} {len(ds) / n:10.1f} {sum(ds) / n / 1e3:8.1f} {100 * sum(ds) / ktot:5.1f}% "
                  f"{ds[len(ds) // 2] / 1e3:7.2f}")
    print()


if __name__ == "__main__":
    main()
