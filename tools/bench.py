#!/usr/bin/env python3
"""Measurements on the card, the way AGENTS.md asks for them.

    bench.py guard  [--timeout S] LOG -- COMMAND...
    bench.py build  TAG [ZIG OPTIONS...]
    bench.py ab     BINARY_A BINARY_B [--rounds 3]
    bench.py trace  TAG BINARY
    bench.py compare OPS_TABLE...
    bench.py llama  TAG TOKENS [--env VAR=VALUE]

Everything that touches the card runs under a guard: a timeout, the GPU
sampled every second (memory, temperature, SM clock, utilisation) next to
the log, and the process killed if the card's memory passes the limit
(22 GiB, AGENTS.md "Machine safety"). A run is refused when the card already
holds more than `--idle-limit` MiB: something else has a model loaded.

`build` builds the whole-model harness once (it runs once too, which is the
first measurement), copies the test binary to `DIR/bin_TAG` and writes the
kernel listing next to it: binaries built once and run in turn are how two
versions are compared (one build against another differs by up to 2 % per
kernel whatever the code, design notes section 24).

`ab` runs two binaries in turn, A B B A A B ..., and prints every run with
the conditions it had, then the difference against the spread of each
binary's own runs. A difference smaller than that spread is not one.

`trace` runs a binary under nsys and writes the per-operation table of the
last 32 tokens (`nsys_ops.py`) to `DIR/TAG_ops.txt`; for a binary built with
`-Dclock=true` it also writes the stage times (`clock_table.py`) and checks
the clock against the trace of that same run. `compare` sets such tables
side by side. `llama` times llama.cpp's decode of the same tokens
with refdump.

Files go to `--dir` (default `zig-out/bench`, which git ignores and a reboot
keeps). Standard library only. Run from the repository root.
"""
import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time

LIMIT_MIB = 22 * 1024
REST_MIB, REST_BUSY = 1200, 5
QUERY = ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,clocks.current.sm,utilization.gpu", "--format=csv,noheader,nounits"]
HARNESS = ["zig", "build", "test-inkling", "--verbose"]
MODEL = os.path.expanduser("~/.local/share/llamacpp-models/inkling-2-mini-UD-IQ4_XS.gguf")
PROFILE = "src/models/profiles/inkling2_mini_ud_iq4_xs.zon"


def sample(timeout=10):
    res = subprocess.run(QUERY, capture_output=True, text=True, timeout=timeout, check=True)
    lines = res.stdout.strip().splitlines()
    if not lines:
        raise RuntimeError("nvidia-smi returned no output")
    used, temp, clock, util = (float(x) for x in lines[0].split(","))
    return used, temp, clock, util


def kill_group(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def guarded(log, command, timeout, idle_limit, env=None):
    """Runs `command`, output to `log`, samples to `log + '.gpu'`. Returns (exit code, summary)."""
    before = [sample() for _ in range(3)]
    idle = max(s[0] for s in before)
    busy = max(s[3] for s in before)
    if idle > idle_limit:
        sys.exit(f"the card already holds {idle:.0f} MiB (limit {idle_limit} before a run): unload what is there first")
    samples = []
    with open(log, "w") as out, open(log + ".gpu", "w") as gpu:
        process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        start = time.time()
        killed = None
        try:
            while process.poll() is None:
                try:
                    now = sample()
                except Exception as exc:
                    killed = f"WATCHDOG: nvidia-smi failed ({exc})"
                    kill_group(process)
                    out.write(killed + "\n")
                    break
                samples.append(now)
                gpu.write(", ".join(f"{v:g}" for v in now) + "\n")
                gpu.flush()
                if now[0] > LIMIT_MIB:
                    killed = f"WATCHDOG: {now[0]:.0f} MiB on the card"
                elif time.time() - start > timeout:
                    killed = f"TIMEOUT: {timeout} s"
                if killed:
                    kill_group(process)
                    out.write(killed + "\n")
                    break
                time.sleep(1)
        finally:
            if process.poll() is None:
                kill_group(process)
        code = process.wait()
    # "Loaded": the samples where the run held the card.
    loaded = [s for s in samples if s[0] > idle + 4096]
    summary = {
        "exit": code,
        "killed": killed,
        "peak": max((s[0] for s in samples), default=idle),
        "temp": sum(s[1] for s in loaded) / len(loaded) if loaded else None,
        "clock": sum(s[2] for s in loaded) / len(loaded) if loaded else None,
        # The clock while the last tokens ran: what a table of the last 32 goes with.
        "clock_end": sum(s[2] for s in loaded[-3:]) / len(loaded[-3:]) if loaded else None,
        "seconds": len(loaded),
        # A desktop at work on the card: 13 % on a decode when measured
        # (design notes section 24). At rest it holds about 1 GiB and 0 %.
        "not_at_rest": f"{idle:.0f} MiB held and {busy:.0f} % busy before the run" if idle > REST_MIB or busy > REST_BUSY else None,
    }
    return code, summary


def conditions(summary):
    rest = f"; CARD NOT AT REST ({summary['not_at_rest']}): not comparable with a run at rest" if summary["not_at_rest"] else ""
    if summary["temp"] is None:
        return f"peak {summary['peak']:.0f} MiB, never loaded{rest}"
    return f"peak {summary['peak']:.0f} MiB, {summary['temp']:.1f} C, SM {summary['clock']:.0f} MHz, {summary['seconds']} s loaded{rest}"


def grep(log, pattern):
    return [line.rstrip("\n") for line in open(log, errors="replace") if re.search(pattern, line)]


def decode_ms(log):
    for line in grep(log, r"decode of the prompt"):
        found = re.search(r"([\d.]+) ms per token", line)
        if found:
            return float(found.group(1))
    return None


def fingerprint(log):
    lines = grep(log, r"fingerprint:")
    return lines[0].split("fingerprint:")[1].strip() if lines else "no fingerprint"


def check(code, summary, log):
    if summary["killed"] or code != 0:
        tail = open(log, errors="replace").read().splitlines()[-8:]
        sys.exit(f"{log}: exit {code} {summary['killed'] or ''}\n" + "\n".join(tail))


def cmd_guard(args):
    code, summary = guarded(args.log, args.command, args.timeout, args.idle_limit)
    print(f"exit {code}; {conditions(summary)}" + (f"; {summary['killed']}" if summary["killed"] else ""))
    sys.exit(code)


def cmd_build(args):
    os.makedirs(args.dir, exist_ok=True)
    log = os.path.join(args.dir, f"build_{args.tag}.log")
    code, summary = guarded(log, HARNESS + args.options, args.timeout, args.idle_limit)
    check(code, summary, log)
    paths = re.findall(r"\S*\.zig-cache/o/[0-9a-f]+/ref-model", open(log, errors="replace").read())
    if not paths:
        sys.exit(f"{log}: no test binary in the build log")
    binary = os.path.join(args.dir, f"bin_{args.tag}")
    shutil.copy2(paths[-1], binary)
    listing = os.path.join(args.dir, f"kernels_{args.tag}.txt")
    with open(listing, "w") as out:
        # With the binary's own build options: some of them shape the plan (-Dpack).
        subprocess.run(["zig", "build", "run", "-Dtarget-model=inkling2_mini"] + args.options + ["--", "kernels"], stdout=out, stderr=subprocess.DEVNULL, check=True)
    print(f"{binary}  (kernels: {listing})")
    for line in grep(log, r"decode of the prompt|fingerprint:|fused plan:|logits over|edge positions|perplexity over|CPU twin|GPU ops against"):
        print(line)
    print(f"  {conditions(summary)}")


def cmd_ab(args):
    os.makedirs(args.dir, exist_ok=True)
    names = ["A", "B"]
    binaries = {"A": args.a, "B": args.b}
    # A B B A A B ...: each binary as often first as second, on a warming card.
    order = []
    for index in range(args.rounds):
        order += ["A", "B"] if index % 2 == 0 else ["B", "A"]
    runs = {"A": [], "B": []}
    prints = {"A": set(), "B": set()}
    for index, name in enumerate(order):
        log = os.path.join(args.dir, f"ab_{index + 1}_{name}.log")
        code, summary = guarded(log, [binaries[name]], args.timeout, args.idle_limit)
        check(code, summary, log)
        ms = decode_ms(log)
        if ms is None:
            sys.exit(f"{log}: no decode time")
        runs[name].append(ms)
        prints[name].add(fingerprint(log))
        print(f"{index + 1} {name}: {ms:.2f} ms per token; {conditions(summary)}")
    for name in names:
        values = runs[name]
        print(f"{name} {binaries[name]}: mean {sum(values) / len(values):.3f} ms, from {min(values):.2f} to {max(values):.2f}; {', '.join(sorted(prints[name]))}")
    mean = {name: sum(runs[name]) / len(runs[name]) for name in names}
    spread = max(max(runs[name]) - min(runs[name]) for name in names)
    delta = mean["B"] - mean["A"]
    # Each round ran A and B back to back under the same conditions: their
    # differences round by round say more than the two means.
    paired = [b - a for a, b in zip(runs["A"], runs["B"])]
    same_sign = all(d < 0 for d in paired) or all(d > 0 for d in paired)
    if same_sign and abs(delta) > spread:
        verdict = "a difference"
    elif same_sign:
        verdict = "the same sign in every round, but smaller than one binary's own spread: likely, not shown"
    else:
        verdict = "not a difference"
    print(f"B - A: {delta:+.3f} ms per token ({100 * delta / mean['A']:+.2f} %); round by round {', '.join(f'{d:+.2f}' for d in paired)}; "
          f"largest spread of one binary {spread:.2f} ms: {verdict}")
    if len(prints["A"]) != 1 or len(prints["B"]) != 1:
        sys.exit("a binary printed more than one fingerprint over its runs: it does not compute the same thing each time")
    if "no fingerprint" in prints["A"] | prints["B"]:
        sys.exit("a binary printed no fingerprint: nothing says what it computed")
    if prints["A"] != prints["B"]:
        print("THE TWO BINARIES DO NOT PRINT THE SAME FINGERPRINT: they do not compute the same thing, the times compare different work")


def cmd_trace(args):
    os.makedirs(args.dir, exist_ok=True)
    listing = args.kernels or os.path.join(args.dir, "kernels_" + os.path.basename(args.binary).removeprefix("bin_") + ".txt")
    if not os.path.exists(listing):
        sys.exit(f"no kernel listing at {listing}: give --kernels")
    base = os.path.join(args.dir, args.tag)
    for suffix in (".nsys-rep", ".sqlite"):
        if os.path.exists(base + suffix):
            os.remove(base + suffix)
    log = base + "_trace.log"
    nsys = ["nsys", "profile", "-t", "cuda", "--cuda-graph-trace=node", "--sample=none", "--cpuctxsw=none", "-o", base, args.binary]
    code, summary = guarded(log, nsys, args.timeout, args.idle_limit)
    check(code, summary, log)
    subprocess.run(["nsys", "export", "--type", "sqlite", "-o", base + ".sqlite", base + ".nsys-rep"], capture_output=True, check=True)
    table = base + "_ops.txt"
    with open(table, "w") as out:
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "nsys_ops.py"), base + ".sqlite", listing, "--last", "32", "--top", "200"], stdout=out, check=True)
    os.remove(base + ".nsys-rep")
    print(f"{table}  ({conditions(summary)}; traced: {decode_ms(log)} ms per token)")
    print(open(table).readline().rstrip())
    # A binary built with -Dclock=true printed its clock table in the same
    # run: the stage times, and the clock set against the trace.
    if grep(log, r"^clock ") and summary["clock"]:
        clock_tool = os.path.join(os.path.dirname(__file__), "clock_table.py")
        stages = base + "_clock.txt"
        with open(stages, "w") as out:
            subprocess.run([sys.executable, clock_tool, log, f"{summary['clock_end']:.0f}", "--trace", table], stdout=out, check=True)
        print(f"{stages}  (stage times at {summary['clock_end']:.0f} MHz, the SM clock at the end of the run)")
        agreed = subprocess.run([sys.executable, clock_tool, log, f"{summary['clock_end']:.0f}", "--trace", table, "--check"]).returncode == 0
        if not agreed:
            sys.exit("the clock and the trace disagree: neither table is to be trusted until that is understood")


def read_table(path):
    lines = open(path).read().splitlines()
    rows = {}
    for line in lines[2:]:
        fields = line.split()
        if len(fields) >= 7:
            rows[fields[0]] = (float(fields[1]), float(fields[2]), float(fields[4]))  # per token, us per run, us per token
    return os.path.basename(path).replace("_ops.txt", ""), lines[0], rows


def cmd_compare(args):
    tables = [read_table(path) for path in args.tables]
    for name, head, _ in tables:
        print(f"{name}: {head}")
    names = []
    for _, _, rows in tables:
        names += [name for name in rows if name not in names]
    names.sort(key=lambda name: -max(rows.get(name, (0, 0, 0))[2] for _, _, rows in tables))
    print(f"{'operation':<30} {'per tok':>7} " + " ".join(f"{name:>9}" for name, _, _ in tables) + "   spread")
    for name in names:
        values = [rows.get(name, (0, 0, 0))[1] for _, _, rows in tables]
        per_token = max(rows.get(name, (0, 0, 0))[0] for _, _, rows in tables)
        low, high = min(values), max(values)
        spread = f"{100 * (high - low) / low:>5.1f}%" if low else "     -"
        print(f"{name:<30} {per_token:>7.1f} " + " ".join(f"{value:>9.2f}" for value in values) + f"   {spread}")
    totals = [sum(row[2] for row in rows.values()) for _, _, rows in tables]
    print(f"{'kernel time, us per token':<38} " + " ".join(f"{total:>9.0f}" for total in totals))


def cmd_llama(args):
    os.makedirs(args.dir, exist_ok=True)
    offset = int(re.search(r"\.data_offset = (\d+)", open(PROFILE).read()).group(1))
    digest = subprocess.run(f"head -c {offset} '{MODEL}' | sha256sum", shell=True, capture_output=True, text=True).stdout.split()[0]
    out = os.path.join(args.dir, f"llama_{args.tag}")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    env = dict(os.environ)
    for pair in args.env:
        name, value = pair.split("=", 1)
        env[name] = value
    command = ["tools/refdump/build/refdump", "--model", MODEL, "--tokens", args.tokens, "--out", out, "--backend", "cuda", "--mode", "decode",
               "--taps", "none", "--n-ctx", "4096", "--logits-last", "1", "--header-sha256", digest, "--threads", "16"]
    log = os.path.join(args.dir, f"llama_{args.tag}.log")
    code, summary = guarded(log, command, args.timeout, args.idle_limit, env)
    check(code, summary, log)
    shutil.rmtree(out, ignore_errors=True)
    for line in grep(log, r"refdump: \d+ tokens"):
        print(line)
    print(f"  {conditions(summary)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="zig-out/bench", help="where binaries, logs and tables go")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds before a run is killed")
    parser.add_argument("--idle-limit", type=int, default=3072, help="MiB the card may hold before a run starts")
    commands = parser.add_subparsers(dest="command_name", required=True)

    guard = commands.add_parser("guard", help="run a command under the guard")
    guard.add_argument("log")
    guard.add_argument("command", nargs=argparse.REMAINDER)
    guard.set_defaults(run=cmd_guard)

    build = commands.add_parser("build", help="build and run the whole-model harness once, keep its binary")
    build.add_argument("tag")
    build.add_argument("options", nargs=argparse.REMAINDER, help="zig build options, e.g. -Dref-model-twin=false -Dref-model-fused=true")
    build.set_defaults(run=cmd_build)

    ab = commands.add_parser("ab", help="run two binaries in turn and compare their decode times")
    ab.add_argument("a")
    ab.add_argument("b")
    ab.add_argument("--rounds", type=int, default=3)
    ab.set_defaults(run=cmd_ab)

    trace = commands.add_parser("trace", help="per-operation table of a binary under nsys")
    trace.add_argument("tag")
    trace.add_argument("binary")
    trace.add_argument("--kernels", help="kernel listing (default: the one `build` wrote for this binary)")
    trace.set_defaults(run=cmd_trace)

    compare = commands.add_parser("compare", help="per-operation tables side by side")
    compare.add_argument("tables", nargs="+")
    compare.set_defaults(run=cmd_compare)

    llama = commands.add_parser("llama", help="time llama.cpp's decode of a token file")
    llama.add_argument("tag")
    llama.add_argument("tokens")
    llama.add_argument("--env", action="append", default=[], help="VAR=VALUE for the run, e.g. GGML_CUDA_DISABLE_FUSION=1")
    llama.set_defaults(run=cmd_llama)

    args = parser.parse_args()
    if args.command_name == "guard":
        if args.command and args.command[0] == "--":
            args.command = args.command[1:]
        if not args.command:
            parser.error("guard needs a command after --")
    args.run(args)


if __name__ == "__main__":
    main()
