#!/usr/bin/env python3
"""Perplexity of neutrino and of the reference on the same tokens.

    nll_compare.py harness.log reference/nll.bin

`harness.log` is the output of the whole-model harness built with
`-Dref-model-nll=true`: one `nll <position> <value>` line per position, the
negative log-likelihood the engine gives the token that comes next.
`nll.bin` is what `refdump --mode decode --nll` writes: the same quantity
from llama.cpp, F32, one per position.

Prints both perplexities over the positions they share, and how far apart
the two engines are position by position.
"""
import math
import struct
import sys


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ours = {}
    for line in open(sys.argv[1]):
        fields = line.split()
        if len(fields) == 3 and fields[0] == "nll":
            ours[int(fields[1])] = float(fields[2])
    raw = open(sys.argv[2], "rb").read()
    theirs = struct.unpack(f"<{len(raw) // 4}f", raw)
    shared = [p for p in sorted(ours) if p < len(theirs)]
    if not shared:
        sys.exit("no position in common")

    def report(name, values):
        mean = sum(values) / len(values)
        print(f"{name:10s} perplexity {math.exp(mean):9.4f}   mean NLL {mean:.6f}")
        return mean

    print(f"{len(shared)} positions")
    mean_ours = report("neutrino", [ours[p] for p in shared])
    mean_theirs = report("reference", [theirs[p] for p in shared])
    diffs = [ours[p] - theirs[p] for p in shared]
    worst = max(shared, key=lambda p: abs(ours[p] - theirs[p]))
    print(f"difference of the mean NLL: {mean_ours - mean_theirs:+.6f} ({100 * (math.exp(mean_ours - mean_theirs) - 1):+.3f} % of perplexity)")
    print(f"per position: mean |difference| {sum(abs(d) for d in diffs) / len(diffs):.6f}, "
          f"largest {ours[worst] - theirs[worst]:+.6f} at position {worst} "
          f"(neutrino {ours[worst]:.4f}, reference {theirs[worst]:.4f})")
    # Where the next token is clear to both, the engines should agree closely;
    # where it is a coin toss, small logit differences move the NLL more.
    for lo, hi in ((0, 0.1), (0.1, 1), (1, 3), (3, 1e9)):
        bucket = [p for p in shared if lo <= theirs[p] < hi]
        if bucket:
            mean_abs = sum(abs(ours[p] - theirs[p]) for p in bucket) / len(bucket)
            label = f"reference NLL in [{lo}, {hi if hi < 1e9 else 'inf'})"
            print(f"  {label:32s} {len(bucket):5d} positions, mean |difference| {mean_abs:.6f}")


if __name__ == "__main__":
    main()
