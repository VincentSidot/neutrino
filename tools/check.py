#!/usr/bin/env python3
"""The correctness checks in one command, and a check of the checks.

    check.py [--full] [--record]
    check.py mutate [NAME...]

Without a command: lint, the unit tests, then on the card the grid barrier's
stress test and the fused plan on p1 with the context edges (same bits as
level 0 there) and on 1100 positions of long1. Each run prints a fingerprint of its logits and of its
state; they are compared with `tests/fingerprints.json`. `--full` adds the
CPU twin on p1 (level 0 and the fused plan on the host, the GPU against the
twin; about five minutes) and the 2048 positions of long1. `--record`
writes what was printed to the file instead of comparing: for a change that
is meant to move the bits.

`mutate` breaks the code on purpose, one place at a time, and wants the
checks to fail: a check that passes on broken code checks nothing. Each
mutation names the check that should catch it. The working tree must be
clean; every file is put back whatever happens.

GPU runs go through `bench.py`'s guard (timeout, VRAM limit). Run from the
repository root.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

REFERENCE = "tests/fingerprints.json"
DIR = "zig-out/bench"
HARNESS = ["zig", "build", "test-inkling"]
FUSED = ["-Dref-model-twin=false", "-Dref-model-fused=true"]
BARRIER = ["zig", "build", "test-barrier"]
# What the barrier's stress test prints when the exchanges are right, when
# its own check of itself passed, and when words read were not those written.
BARRIER_CLEAN = "thousand barriers"
BARRIER_SEES = "reported once, with its round and its thread"
BARRIER_WRONG = "were not the ones written"

# What a run must print to count, case by case: a field a baseline happens
# not to hold must not become optional.
REQUIRED = {
    "p1": {"outputs": 1, "state": 1, "kl_mean": 1, "edges": 3},
    "long1@1100": {"outputs": 1, "state": 1},
    "long1@2048": {"outputs": 1, "state": 1},
}


def lacking(key, got):
    """Fields of case `key` that `got` lacks, or holds in the wrong number."""
    out = []
    for field, count in REQUIRED[key].items():
        value = got.get(field)
        if value is None or (isinstance(value, list) and len(value) != count):
            out.append(field)
    return out


# name: (file, text to find, text to put, what it breaks, the check that must fail)
MUTATIONS = {
    "operand-sub-block": (
        "src/blocks/inkling/layer.zig",
        "if (sub < width / quant.act.sub_elems) ffnOperand(",
        "if (sub + 1 < width / quant.act.sub_elems) ffnOperand(",
        "the last sub-block of the experts' operand is not made (fused plan only)",
        "twin",
    ),
    "projection-row": (
        "src/blocks/prim.zig",
        "if (local < dense.rows) b.reg(dense.out, item / padded)[local] = total;",
        "if (local + 1 < dense.rows) b.reg(dense.out, item / padded)[local] = total;",
        "the last row of each attention projection is not stored (fused plan only)",
        "twin",
    ),
    "warp-sum": (
        "src/kernels/exec.zig",
        "    inline while (step < width) : (step *= 2) {",
        "    inline while (step * 2 < width) : (step *= 2) {",
        "a warp's sum leaves out its last butterfly step (device only, both plans)",
        "p1",
    ),
    "barrier-fence": (
        "src/kernels/exec.zig",
        "            if (options.fence) fence();",
        "            if (options.fence and false) fence();",
        "a grid barrier does not fence the writes made before it (every sequence, the megakernel)",
        "barrier",
    ),
    "row-pairing": (
        "src/quant/float.zig",
        "inline for (0..4) |lane| acc = @mulAdd(f32, weights[four][lane], values[four][lane], acc);",
        "inline for (0..4) |lane| acc = @mulAdd(f32, weights[four][lane], values[four][3 - lane], acc);",
        "a float row product pairs the wrong elements (host and device, both plans)",
        "p1",
    ),
}


def run(name, command, guard=False, timeout=3000):
    """Runs one step; returns (passed, log path, seconds)."""
    os.makedirs(DIR, exist_ok=True)
    log = os.path.join(DIR, f"check_{name}.log")
    start = time.time()
    if guard:
        code, summary = bench.guarded(log, command, timeout, 3072)
        note = bench.conditions(summary) + (f"; {summary['killed']}" if summary["killed"] else "")
    else:
        with open(log, "w") as out:
            code = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT).returncode
        note = ""
    return code == 0, log, time.time() - start, note


def printed(log):
    """What a harness run printed that the reference file holds."""
    found = {}
    text = open(log, errors="replace").read()
    match = re.search(r"fingerprint: outputs ([0-9a-f]{16}), state ([0-9a-f]{16})", text)
    if match:
        found["outputs"], found["state"] = match.group(1), match.group(2)
    match = re.search(r"logits over [1-9]\d* positions: KL mean ([0-9.e+-]+)", text)
    if match:
        found["kl_mean"] = match.group(1)
    edges = re.findall(r"edge positions \d+ to \d+: fused plan same bits as level 0 \(([0-9a-f]{16})\)", text)
    if edges:
        found["edges"] = edges
    return found


def report(name, passed, seconds, detail=""):
    print(f"{'PASS' if passed else 'FAIL'}  {name:<34} {seconds:5.0f} s  {detail}")
    return passed


def harness_step(name, key, options, reference, record, wanted_lines=(), command=None):
    passed, log, seconds, note = run(name, command or HARNESS + options, guard=True)
    got = printed(log)
    text = open(log, errors="replace").read()
    detail = note
    missing = [line for line in wanted_lines if line not in text]
    if missing:
        passed = False
        detail = f"did not print: {missing[0]}"
    if key:
        want = reference.get(key, {})
        # A run that did not print all its case requires proved nothing,
        # recorded or not; neither did a baseline that lacks some of it.
        absent = lacking(key, got)
        if absent:
            passed = False
            detail = f"did not print: {', '.join(absent)}"
        elif record:
            if passed:
                reference[key] = got
        elif lacking(key, want):
            passed = False
            detail = f"{REFERENCE} has no complete record for {key}: {', '.join(lacking(key, want))}"
        else:
            wrong = [field for field in REQUIRED[key] if got.get(field) != want[field]]
            if wrong:
                passed = False
                detail = "; ".join(f"{field} {got.get(field)} (recorded {want[field]})" for field in wrong)
    if not passed and not detail.startswith(("did not", "outputs", "state", "kl", "edges")):
        detail = (detail + "; " if detail else "") + f"see {log}"
    return report(name, passed, seconds, detail)


def checks(full, record):
    reference = json.load(open(REFERENCE))
    ok = True
    passed, log, seconds, _ = run("lint", ["zig", "build", "lint"])
    ok &= report("lint", passed, seconds, "" if passed else f"see {log}")
    passed, log, seconds, _ = run("unit", ["zig", "build", "test", "-Dtarget-model=inkling2_mini"])
    ok &= report("unit tests", passed, seconds, "" if passed else f"see {log}")
    ok &= harness_step("grid barrier, stress test", None, None, reference, False, (BARRIER_CLEAN, BARRIER_SEES), command=BARRIER)
    ok &= harness_step("p1 fused, context edges", "p1", FUSED + ["-Dref-model-edges=true"], reference, record)
    ok &= harness_step("long1 fused, 1100 positions", "long1@1100", FUSED + ["-Dref-model-prompt=long1", "-Dref-model-positions=1100"], reference, record)
    if full:
        ok &= harness_step("long1 fused, 2048 positions", "long1@2048", FUSED + ["-Dref-model-prompt=long1", "-Dref-model-positions=2048"], reference, record)
        ok &= harness_step("p1, CPU twin", None, [], reference, False, (
            "CPU twin, fused plan against level 0: the output and the state identical",
            "GPU ops against the CPU twin: every register and the state identical",
        ))
    if record and ok:
        # Written whole, and only when every run asked for passed: a failed
        # or skipped run must not leave an empty baseline that passes later.
        with open(REFERENCE + ".new", "w") as out:
            json.dump(reference, out, indent=2)
            out.write("\n")
        os.replace(REFERENCE + ".new", REFERENCE)
        print(f"recorded in {REFERENCE}")
    elif record:
        print(f"nothing recorded: {REFERENCE} is unchanged")
    print("all checks pass" if ok else "SOME CHECKS FAIL")
    return ok


def mutate(names):
    if subprocess.run(["git", "diff", "--quiet"]).returncode != 0:
        sys.exit("the working tree has changes: commit or stash them first (mutations edit and restore files)")
    reference = json.load(open(REFERENCE))
    caught_all = True
    for name in names or list(MUTATIONS):
        if name not in MUTATIONS:
            sys.exit(f"no mutation called {name}; there are: {', '.join(MUTATIONS)}")
        path, old, new, what, check = MUTATIONS[name]
        text = open(path).read()
        if text.count(old) != 1:
            print(f"SKIP  {name}: its text is no longer (once) in {path}: the mutation needs rewriting")
            caught_all = False
            continue
        try:
            with open(path, "w") as out:
                out.write(text.replace(old, new))
            # Caught means the check ran and reported the defect: a build
            # that does not compile or a run the guard killed proves nothing.
            if check == "twin":
                # Two positions of p1 on the host only: the fused plan against level 0.
                passed, log, seconds, _ = run(f"mutation_{name}", HARNESS + ["-Dref-model-gpu=false", "-Dref-model-positions=2"], guard=True)
                caught = not passed and "CPU twin, fused plan against level 0: first difference" in open(log, errors="replace").read()
            elif check == "barrier":
                passed, log, seconds, note = run(f"mutation_{name}", BARRIER, guard=True)
                caught = not passed and BARRIER_WRONG in open(log, errors="replace").read()
            else:
                # The harness fails its own KL assertion on such a defect: a
                # non-zero exit is expected. What counts is that it ran to its
                # fingerprint and its KL, was not killed, and printed other values.
                passed, log, seconds, note = run(f"mutation_{name}", HARNESS + FUSED, guard=True)
                got = printed(log)
                want = reference["p1"]
                fields = ("outputs", "state", "kl_mean")
                ran = all(field in got for field in fields) and "WATCHDOG" not in note and "TIMEOUT" not in note
                caught = ran and any(got[field] != want[field] for field in fields)
            if not caught:
                print(f"      {name}: the run did not report the defect; see {log}")
        finally:
            subprocess.run(["git", "checkout", "--", path], check=True)
        caught_all &= caught
        print(f"{'CAUGHT' if caught else 'MISSED'}  {name:<20} {seconds:5.0f} s  {what}")
    print("every mutation was caught" if caught_all else "A MUTATION WENT THROUGH: the checks have a hole")
    return caught_all


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=["mutate"])
    parser.add_argument("names", nargs="*", help="mutations to try (default: all)")
    parser.add_argument("--full", action="store_true", help="also the CPU twin and the 2048 positions of long1")
    parser.add_argument("--record", action="store_true", help="write the fingerprints printed instead of comparing them")
    args = parser.parse_args()
    ok = mutate(args.names) if args.command == "mutate" else checks(args.full, args.record)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
