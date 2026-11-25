#!/usr/bin/env python3
"""Medians of the kernel durations of chosen operations in an nsys trace.

    trace_medians.py TRACE.sqlite KERNELS.txt REGEX [FROM TO]

For each operation whose name matches REGEX: the number of launches, the
low decile, the median, the mean and the high decile of their durations in
microseconds, over the kernels between the fractions FROM and TO of the
trace (default: the last quarter). TRACE.sqlite and KERNELS.txt are what
`bench.py trace TAG BIN` and `bench.py build TAG` leave in `zig-out/bench/`
(`TAG.sqlite`, `kernels_TAG.txt`).

Why: when something else works on the card (a desktop), some launches are
stretched several times over and the mean of a kernel says more about the
desktop than about the kernel. The median and the low decile stay what
they are at rest, within a percent (2026-11-26: `attn_dense` 29.2 us in a
trace whose mean was 37.2, 29.0 at rest). A run that holds several kinds of
steps (single steps, then passes of several rows) is cut with FROM and TO;
the head's duration over the trace says where each kind is.

Standard library only. Run from the repository root.
"""
import re, sqlite3, sys
db, listing, pattern = sys.argv[1], sys.argv[2], re.compile(sys.argv[3])
lo, hi = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0.75, 1.0)
ops = {}
for line in open(listing):
    f = line.split()
    if len(f) >= 3 and f[1].isdigit():
        ops[f[0]] = f[2]
con = sqlite3.connect(db)
names = dict(con.execute("select id, value from StringIds"))
rows = con.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
rows = rows[int(len(rows) * lo):int(len(rows) * hi)]
by = {}
for start, end, name in rows:
    op = ops.get(names.get(name, ""), None)
    if op and pattern.search(op):
        by.setdefault(op, []).append((end - start) / 1e3)
for op, d in sorted(by.items()):
    d.sort()
    print(f"{op:28s} n {len(d):6d}  p10 {d[len(d)//10]:7.2f}  median {d[len(d)//2]:7.2f}  mean {sum(d)/len(d):7.2f}  p90 {d[9*len(d)//10]:7.2f}")
