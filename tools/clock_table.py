#!/usr/bin/env python3
"""Where the kernels spend their time, from the clock table of a `-Dclock=true` build.

    clock_table.py run.log MHz [--trace ops.txt] [--tokens 32]
    clock_table.py --compare before.txt after.txt

The first form reads the `clock` lines the whole-model harness prints after
its decode (`engine.printClock`, laid out as `runtime.abi.clock` says) and
prints, per operation, all its code variants together:

- a sequence: what thread 0 of CTA 0 spends in each stage, and from the end
  of its work there to the start of the next stage (the wait for the other
  threads and the grid barrier);
- a kernel of one phase: the time from entry to the end of its work for
  thread 0 of CTA 0, then the mean and the largest over lane 0 of every CTA.

Cycles become microseconds at the SM clock given in MHz (what `nvidia-smi`
reports during the run). `--trace` adds the kernel durations of an nsys
trace (the output of nsys_ops.py) next to them; `--tokens` is the number of
steps the table covers.

The second form puts two such outputs side by side and lists what moved by
0.15 us or more.
"""
import argparse
import re
from collections import OrderedDict

SLOTS = 32


def read_trace(path):
    seen = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 4 and f[0] != "operation":
            try:
                seen[f[0]] = float(f[2])
            except ValueError:
                pass
    return seen


def table(log, mhz, trace, tokens):
    ops = OrderedDict()
    for line in open(log):
        if not line.startswith("clock "):
            continue
        head, rest = line.split("[", 1)
        stages, words = rest.split("]", 1)
        phase = head.split()[2]
        row = [int(x) for x in words.split()]
        stages = tuple(s for s in stages.split(",") if s)
        acc = ops.setdefault((phase, stages), [0] * SLOTS)
        for i, value in enumerate(row):
            # Word 3 of a kernel of one phase is a maximum, the rest are sums.
            acc[i] = max(acc[i], value) if (not stages and i == 3) else acc[i] + value

    def us(cycles):
        return cycles / mhz

    singles = []
    inside_total = 0.0
    for (phase, stages), row in ops.items():
        if not stages:
            singles.append((phase, row))
            continue
        launches = row[0]
        per_token = launches / tokens
        entry = us(row[SLOTS - 1]) / launches
        inside = entry
        lines = []
        for s, name in enumerate(stages):
            own = us(row[1 + 2 * s]) / launches
            wait = us(row[2 + 2 * s]) / launches if s + 1 < len(stages) else 0.0
            inside += own + wait
            lines.append((name, own, wait))
        seen = f", {trace[phase]:.2f} us in the trace" if phase in trace else ""
        print(f"{phase}: {per_token:.0f} per token, {inside:.2f} us from entry to the end of thread 0's last stage{seen}, {inside * per_token:.0f} us per token")
        print(f"    {'(entry, first barrier)':24s} {entry:6.2f}")
        for name, own, wait in lines:
            print(f"    {name:24s} {own:6.2f}  then waits {wait:5.2f}")
        inside_total += inside * per_token
    print(f"sequences: {inside_total:.0f} us per token inside\n")

    print(f"{'kernel of one phase':28s} {'per tok':>7s} {'CTA 0':>7s} {'mean':>7s} {'max':>7s} {'CTAs':>6s} {'trace':>7s}")
    for phase, row in singles:
        launches = row[0]
        if launches == 0:
            continue
        seen = f"{trace[phase]:7.2f}" if phase in trace else ""
        print(f"{phase:28s} {launches / tokens:7.1f} {us(row[1]) / launches:7.2f} {us(row[2]) / max(row[4], 1):7.2f} {us(row[3]):7.2f} {row[4] / launches:6.1f} {seen}")


def load(path):
    sequences, singles, current, in_singles = OrderedDict(), OrderedDict(), None, False
    for line in open(path):
        m = re.match(r"(\S+): (\d+) per token, ([\d.]+) us", line)
        if m:
            current = m.group(1)
            sequences[current] = {"per": int(m.group(2)), "inside": float(m.group(3)), "stages": []}
        elif line.startswith("kernel of one phase"):
            in_singles = True
        elif in_singles and line.strip():
            f = line.split()
            singles[f[0]] = [float(v) for v in f[1:5]]
        elif line.startswith("    ") and current and "(entry" not in line:
            f = line.split()
            sequences[current]["stages"].append((f[0], float(f[1])))
    return sequences, singles


def compare(before, after):
    a, single_a = load(before)
    b, single_b = load(after)
    total = 0.0
    for name in a:
        if name not in b:
            continue
        delta = (b[name]["inside"] - a[name]["inside"]) * a[name]["per"]
        total += delta
        print(f"{name:24s} {a[name]['per']:3d}/tok  inside {a[name]['inside']:6.2f} -> {b[name]['inside']:6.2f}  ({delta:+5.0f} us/token)")
        for (stage, x), (_, y) in zip(a[name]["stages"], b[name]["stages"]):
            if abs(x - y) >= 0.15:
                print(f"      {stage:22s} {x:5.2f} -> {y:5.2f}")
    print(f"sequences: {total:+.0f} us/token")
    print("kernels of one phase (mean and max over the CTAs of what lane 0 measures):")
    for name in single_a:
        if name not in single_b:
            continue
        x, y = single_a[name], single_b[name]
        if abs(x[2] - y[2]) >= 0.1:
            print(f"  {name:26s} mean {x[2]:5.2f} -> {y[2]:5.2f}   max {x[3]:7.2f} -> {y[3]:7.2f}  ({x[0]:.0f}/tok)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="two outputs of this script")
    parser.add_argument("log", nargs="?", help="output of a -Dclock=true run of the harness")
    parser.add_argument("mhz", nargs="?", type=float, help="SM clock during the run")
    parser.add_argument("--trace", help="output of nsys_ops.py, for the kernel durations of a trace")
    parser.add_argument("--tokens", type=int, default=32, help="steps the table covers")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.log and args.mhz:
        table(args.log, args.mhz, read_trace(args.trace) if args.trace else {}, args.tokens)
    else:
        parser.error("give a log and the SM clock, or --compare with two tables")


if __name__ == "__main__":
    main()
