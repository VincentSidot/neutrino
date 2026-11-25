#!/usr/bin/env python3
"""Per-operation GPU time of neutrino's decode from an nsys trace (SQLite export).

    nsys_ops.py trace.sqlite kernels.txt [--last 32] [--top 40]

kernels.txt is the output of `neutrino kernels` (symbol, variant, operation).
Tokens are delimited by the device-to-host copy of the logits. For each
operation: launches per token, mean kernel duration, mean gap to the next
kernel's start, and their sum per token.
"""
import argparse, sqlite3, sys
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("kernels")
ap.add_argument("--last", type=int, default=32); ap.add_argument("--top", type=int, default=40)
ap.add_argument("--rows", type=int, default=1, help="steps of this many token rows (a run of the harness with -Dref-model-rows): a 'token' of the table is then one such step")
args = ap.parse_args()

ops = {}
for line in open(args.kernels):
    f = line.split()
    if len(f) >= 3 and f[1].isdigit():
        ops[f[0]] = f[2]

db = sqlite3.connect(args.db)
names = dict(db.execute("select id, value from StringIds"))
big = db.execute("select bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=2 group by bytes order by count(*) desc, bytes desc limit 1").fetchone()[0]
# A step ends on the copy of its logits: one row's are the most frequent
# copy of a run, a step of several rows copies as many at once.
copies = db.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=2 and bytes=? order by start", (big * args.rows,)).fetchall()
last = copies[-args.last - 1:]
t0, t1 = last[0][1], last[-1][0]
rows = db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and start<? order by start", (t0, last[-1][1])).fetchall()
tokens = len(last) - 1
dur = defaultdict(float); gap = defaultdict(float); cnt = defaultdict(int)
total_dur = total_gap = 0.0
bounds = [c[0] for c in last[1:]]
bi = 0
for i, (s, e, n) in enumerate(rows):
    name = ops.get(names[n], names[n])
    d = (e - s) / 1e3
    while bi < len(bounds) and s > bounds[bi]: bi += 1
    nxt = rows[i + 1][0] if i + 1 < len(rows) else e
    # the gap after the last kernel of a token belongs to the logits copy
    g = max(0.0, (nxt - e) / 1e3) if (bi >= len(bounds) or nxt < bounds[bi]) else 0.0
    dur[name] += d; gap[name] += g; cnt[name] += 1
    total_dur += d; total_gap += g
wall = (last[-1][1] - last[0][1]) / 1e3 / tokens
print(f"{tokens} tokens: {wall/1e3:.2f} ms per token wall; kernels {len(rows)/tokens:.0f} per token, "
      f"running {total_dur/tokens/1e3:.2f} ms, gaps between kernels {total_gap/tokens/1e3:.2f} ms")
print(f"{'operation':<30} {'per tok':>7} {'us run':>7} {'us gap':>7} {'us/token':>9} {'share':>6} {'cumul':>6}")
acc = 0.0
tot = (total_dur + total_gap) / tokens
for name in sorted(dur, key=lambda k: -(dur[k] + gap[k]))[: args.top]:
    per = (dur[name] + gap[name]) / tokens
    acc += per
    print(f"{name:<30} {cnt[name]/tokens:>7.1f} {dur[name]/cnt[name]:>7.2f} {gap[name]/cnt[name]:>7.2f} {per:>9.0f} {100*per/tot:>5.1f}% {100*acc/tot:>5.1f}%")
