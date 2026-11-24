#!/usr/bin/env python3
"""Where a token's time is against the bytes it has to read (Inkling 2 Mini).

    budget.py OPS_TABLE [--context 1100] [--profile FILE] [--bandwidth 936]

`OPS_TABLE` is the per-operation table of a trace (`bench.py trace`, i.e.
`nsys_ops.py`). For every post of a token (the expert products, the
projections of attention, ...) and every operation in it: the kernel time
per token, the bytes it reads from device memory, the time those bytes take
at the card's bandwidth (the floor) and what the kernels spend above it.

The bytes are those of the device layout, not of the file: a tensor the
loader requantises to 8-bit rows is larger on the card than in the GGUF
(Q6_K: 2880 bytes for a row of 2304 against 1890). Counting file bytes
understates what such a layer reads; it has been done by hand, and wrongly,
more than once (design notes sections 25 and 28).

What is specific to the model is in the tables below: which layers are
visited three times, which tensors each operation reads, how many experts a
token routes to. The KV cache is state, not weights: its size is worked out
from the context and marked as an estimate.
"""
import argparse
import re

# ---- the model ---------------------------------------------------------------
LAYERS = 24
LOOPED = range(6, 18)  # visited three times; controlled on the second and third
N_EXPERT, TOP_K = 128, 8
VOCAB = 200058
N_KV_HEAD, HEAD_DIM, WINDOW = 8, 128, 1024
WINDOW_VISITS, GLOBAL_VISITS = 40, 8  # layers 5, 11, 17, 23 are global; 11 and 17 are looped
KV_BYTES_PER_ELEMENT = 2

# What each operation reads: tensor base names (`blk.N.<name>.weight`).
READS = {
    "attn_dense": ["attn_q", "attn_k", "attn_v", "attn_rel", "attn_gate"],
    "attn_q_raw": ["attn_q"],
    "attn_k_raw": ["attn_k"],
    "attn_v_raw": ["attn_v"],
    "attn_r_raw": ["attn_rel"],
    "attn_gate_logit": ["attn_gate"],
    "attn_proj": ["attn_output"],
    "ffn_moe_gate_up_scaled": ["ffn_gate_up_exps"],
    "ffn_moe_down_scaled": ["ffn_down_exps"],
    "loop_in_ctrl_gates": ["loop_q_ctrl_down", "loop_k_ctrl_down", "loop_v_ctrl_down"],
    "loop_in_ctrl": ["loop_q_ctrl_gain", "loop_q_ctrl_forget", "loop_k_ctrl_gain", "loop_k_ctrl_forget", "loop_v_ctrl_gain", "loop_v_ctrl_forget"],
}
POSTS = [
    ("experts", ["ffn_moe_gate_up_scaled", "ffn_moe_down_scaled"]),
    ("projections of attention", ["attn_dense", "attn_q_raw", "attn_k_raw", "attn_v_raw", "attn_r_raw", "attn_gate_logit", "attn_proj"]),
    ("scores and values", ["attn_scores", "attn_value_parts"]),
    ("head", ["head_logits"]),
]
LEVELS = "levels"


def row_bytes(fmt, elems):
    """Bytes of one row of `elems` elements on the device (`quant.DeviceLayout.rowBytes`), or None when the file's bytes are kept."""
    if fmt in ("q8_0", "q5_0", "iq4_nl"):
        return elems + elems // 32 * 2
    if fmt == "q6_k":
        return elems + elems // 16 * 4
    if fmt == "iq4_xs":
        return elems + elems // 32 * 4
    if fmt in ("q4_k", "q5_k"):
        return elems + elems // 32 * 8
    return None


def read_profile(path):
    """{(layer or None, base name): bytes one visit reads of it}."""
    text = open(path).read()
    out = {}
    for name, fmt, shape, size in re.findall(r'\.name = "([^"]+)", \.format = \.(\w+), \.shape = \.\{([^}]*)\}, \.offset = \d+, \.bytes = (\d+)', text):
        dims = [int(x) for x in shape.replace(" ", "").split(",") if x]
        layer = None
        found = re.match(r"blk\.(\d+)\.(.+)", name)
        if found:
            layer, name = int(found.group(1)), found.group(2)
        base = name.removesuffix(".weight")
        rows = dims[1] if len(dims) >= 2 else 1
        per_row = row_bytes(fmt, dims[0])
        if base == "output":
            rows = VOCAB
        total = int(size) // (dims[2] if len(dims) == 3 else 1) if per_row is None else rows * per_row
        if per_row is None and base == "output":
            total = int(size) * VOCAB // dims[1]
        if len(dims) == 3:
            # A stack of experts: a visit reads the ones it routes to.
            total *= TOP_K
        out[(layer, base)] = total
    return out


def visits(layer, base):
    if layer is None:
        return 1
    if base.startswith("loop_"):
        return 2 if layer in LOOPED else 0
    return 3 if layer in LOOPED else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table")
    parser.add_argument("--context", type=int, default=1100, help="context length of the traced tokens, for the KV cache")
    parser.add_argument("--profile", default="src/models/profiles/inkling2_mini_ud_iq4_xs.zon")
    parser.add_argument("--bandwidth", type=float, default=936, help="GB/s")
    args = parser.parse_args()

    tensors = read_profile(args.profile)
    per_token = {}
    for (layer, base), size in tensors.items():
        per_token[base] = per_token.get(base, 0) + size * visits(layer, base)

    times = {}
    launches = {}
    for line in open(args.table).read().splitlines()[2:]:
        fields = line.split()
        if len(fields) >= 7:
            times[fields[0]] = float(fields[1]) * float(fields[2])  # us per token
            launches[fields[0]] = float(fields[1])

    claimed = set()
    bytes_of = {}
    for operation, bases in READS.items():
        if operation in times:
            bytes_of[operation] = sum(per_token.get(base, 0) for base in bases)
            claimed.update(bases)
    if "head_logits" in times:
        bytes_of["head_logits"] = per_token.get("output", 0)
        claimed.add("output")
    claimed.add("token_embd")  # one row per token
    # The KV cache: every visit reads the keys for the scores and the values for the sum.
    cells = WINDOW_VISITS * min(args.context, WINDOW) + GLOBAL_VISITS * args.context
    kv = N_KV_HEAD * HEAD_DIM * cells * KV_BYTES_PER_ELEMENT
    estimates = {"attn_scores": kv, "attn_value_parts": kv}
    for operation, size in estimates.items():
        if operation in times:
            bytes_of[operation] = size
    rest = sum(size for base, size in per_token.items() if base not in claimed)

    def floor_us(size):
        return size / (args.bandwidth * 1e9) * 1e6

    def line(name, us, size, count, note=""):
        floor = floor_us(size)
        share = f"{100 * floor / us:5.0f} %" if us else "      "
        return f"{name:<28} {count:>6.0f} {us / 1000:>8.2f} {size / 1e6:>9.1f} {floor / 1000:>8.2f} {share} {(us - floor) / 1000:>8.2f}  {note}"

    print(f"{'':<28} {'launch':>6} {'ms':>8} {'MB read':>9} {'floor ms':>8} {'of bw':>7} {'above':>8}")
    total_us = total_bytes = 0.0
    in_posts = set()
    for post, operations in POSTS:
        present = [op for op in operations if op in times]
        if not present:
            continue
        us = sum(times[op] for op in present)
        size = sum(bytes_of.get(op, 0) for op in present)
        note = "(KV cache: estimate)" if any(op in estimates for op in present) else ""
        print(line(post, us, size, sum(launches[op] for op in present), note))
        if len(present) > 1:
            for op in present:
                print(line("  " + op, times[op], bytes_of.get(op, 0), launches[op]))
        in_posts.update(present)
        total_us += us
        total_bytes += size
    others = [op for op in times if op not in in_posts]
    us = sum(times[op] for op in others)
    # The levels read what their own operations are known to read, and every tensor nothing else claims.
    size = rest + sum(bytes_of[op] for op in others if op in bytes_of)
    print(line(LEVELS, us, size, sum(launches[op] for op in others), "(every other tensor)"))
    for op in sorted((op for op in others if op in bytes_of), key=lambda op: -times[op]):
        print(line("  " + op, times[op], bytes_of[op], launches[op]))
    total_us += us
    total_bytes += size
    print(line("token", total_us, total_bytes, sum(launches.values())))
    floor = floor_us(total_bytes)
    print(f"\n{1e6 / total_us:.1f} tok/s of kernel time, {1e6 / floor:.1f} at the floor: {100 * floor / total_us:.0f} % of the ceiling")


if __name__ == "__main__":
    main()
