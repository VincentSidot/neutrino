#!/usr/bin/env python3
"""How often Inkling 2 Mini's DSpark drafter guesses right, measured with llama.cpp.

    spec_accept.py [--depths 1,2,3,5,7] [--tokens 300] [--prompts prose,code,json]
                   [--effort none] [--seed 42] [--ctx 4096] [--warmup 32]
                   [--timeout 600] [--no-end-baseline] [--dry-run]
    spec_accept.py --cpu-smoke

For each draft depth N (`--spec-draft-n-max N`), plus a baseline without the
drafter at the start and another at the end (the two bracket the clock drift
of the card), it starts llama.cpp's server once, waits for the model to load,
sends one chat request per prompt of `tools/spec_accept/` (temperature 0,
fixed seed, a fixed number of tokens), then stops the server. One table
comes out: drafted and accepted tokens, the acceptance rate, tokens per pass
of the target, the acceptance rate at each position of a draft, decode tok/s
and tok/s against the mean of the two baselines, and whether the greedy text
is the baseline's (the batched verification may flip near-ties, so a
difference there is not a bug by itself).

Why the server and not a one-shot binary: it applies the model's chat
template (`--jinja`), which the drafter was trained on, and it prints the
acceptance per request (`draft acceptance = ...`, then at verbosity 4
`acc per pos = (...)`). Its speculative parameters cannot be changed per
request in this version (the fields are compiled out in server-schema.cpp),
so each depth is one server launch. `--spec-draft-n-max` is clamped to 7:
the drafter's block is 8 (`dflash.block_size`) and its first slot is the
last accepted token.

The thinking effort goes to the chat template (`--reasoning-effort`). The
template's default is 0.9, which spends 300 tokens on thinking whatever the
prompt; `none` (effort 0) is the default here so the three prompts produce
the kind of text they name. Even at 0 the model may think a little.

Every server run on the card goes through `bench.py`'s guard (VRAM watchdog,
timeout, clock and temperature sampled); a run is refused when the card
already holds more than 3 GiB. `--cpu-smoke` runs one short case (prose,
depth 3, 12 tokens) on the CPU only (`CUDA_VISIBLE_DEVICES=""`, `-ngl 0`),
without the guard, to prove the flags and the parser; it reads the 17 GB
model from the page cache or the disk and takes a few minutes.

Raw logs go to `zig-out/bench/spec_accept/<date>-<time>[-cpu-smoke]/`: per
configuration the guard's log (`CONFIG.log`, its GPU samples in `.gpu`), the
server's own log (`CONFIG.server.log`), and per request the response
(`CONFIG.PROMPT.json`) and the slice of the server log it printed
(`CONFIG.PROMPT.log`); the table in `table.txt`. Standard library only. Run
from the repository root.
"""
import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = os.path.join(ROOT, "tools", "spec_accept")
DIR = os.path.join("zig-out", "bench", "spec_accept")
LLAMA = os.path.expanduser("~/dev/thirdparty/cpp/llama.cpp-dspark")
SERVER = os.path.join(LLAMA, "build", "bin", "llama-server")
MODEL = bench.MODEL
DRAFTER = os.path.expanduser("~/.local/share/neutrino/drafter/dspark-Inkling-2-Mini-Q8_0.gguf")
# Refuse a run when the card already holds more than this (MiB), as check.py does.
IDLE_LIMIT = 3072

# What the server prints when a request ends (tools/server/server-context.cpp,
# print_timings, and common/speculative.cpp, common_speculative_print_stats).
EVAL = re.compile(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) tokens \(\s*([\d.]+) ms per token,\s*([\d.]+) tokens per second\)")
ACCEPT = re.compile(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)")
PER_POS = re.compile(r"acc per pos = \(([^)]*)\)")
STATS = re.compile(r"statistics\s+\S+:")


def config_name(depth, end=False):
    return ("base_end" if end else "base") if depth == 0 else f"n{depth}"


def server_command(args, depth, port, cpu):
    """The llama-server command line of one configuration (depth 0: no drafter)."""
    ngl = "0" if cpu else "99"
    command = [
        args.server, "-m", args.model,
        "--host", "127.0.0.1", "--port", str(port),
        "-c", str(args.ctx), "-np", "1", "-ngl", ngl, "-fit", "off", "-fa", "on",
        "--jinja", "--reasoning-effort", args.effort,
        "--temp", "0", "--seed", str(args.seed),
        "--cache-ram", "0", "--no-webui", "-lv", "4",
    ]
    if depth > 0:
        command += ["-md", args.drafter, "--spec-type", "draft-dspark",
                    "--spec-draft-n-max", str(depth), "-ngld", ngl]
    return command


def request_body(args, text, tokens):
    return {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": tokens,
        "temperature": 0,
        "seed": args.seed,
        "cache_prompt": False,
        "stream": False,
    }


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------- the driver
# Runs inside the guard: starts the server (same process group, so the guard's
# kill reaches it), sends the requests, saves what each one printed, stops it.

def http(port, path, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def wait_ready(port, server, limit):
    start = time.time()
    while time.time() - start < limit:
        if server.poll() is not None:
            return f"server exited with code {server.returncode} while loading"
        try:
            status, _ = http(port, "/health", timeout=5)
            if status == 200:
                return None
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(1)
    return f"server not ready after {limit} s"


def wait_lines(log, offset, drafting, limit=30):
    """The server log written since `offset`, once the end-of-request lines are in."""
    start = time.time()
    while True:
        with open(log, errors="replace") as f:
            f.seek(offset)
            text = f.read()
        done = EVAL.search(text) and (not drafting or STATS.search(text))
        if done or time.time() - start > limit:
            return text
        time.sleep(0.2)


def drive(plan_path):
    plan = json.load(open(plan_path))
    port = plan["port"]
    env = dict(os.environ, **plan.get("env", {}))
    print("server:", " ".join(plan["command"]), flush=True)
    with open(plan["server_log"], "w") as log:
        server = subprocess.Popen(plan["command"], stdout=log, stderr=subprocess.STDOUT, env=env)
    failed = False
    try:
        problem = wait_ready(port, server, plan["ready_timeout"])
        if problem:
            print("FAILED:", problem, flush=True)
            return 1
        print("server ready", flush=True)
        for req in plan["requests"]:
            offset = os.path.getsize(plan["server_log"])
            t0 = time.time()
            try:
                _, raw = http(port, "/v1/chat/completions", req["body"], timeout=plan["request_timeout"])
            except (urllib.error.URLError, ConnectionError, OSError) as e:
                print(f"FAILED: request {req['name']}: {e}", flush=True)
                failed = True
                continue
            open(req["out_json"], "wb").write(raw)
            text = wait_lines(plan["server_log"], offset, plan["drafting"])
            open(req["out_log"], "w").write(text)
            print(f"request {req['name']}: {time.time() - t0:.1f} s", flush=True)
    finally:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    return 1 if failed else 0


# ---------------------------------------------------------------- parsing

def parse(out_json, out_log):
    """One request's numbers, from the server's log slice (the response's timings as a fallback)."""
    row = {"gen": None, "drafted": None, "accepted": None, "rate": None, "per_pass": None,
           "per_pos": None, "tok_s": None, "text": None, "raw": []}
    if os.path.exists(out_log):
        text = open(out_log, errors="replace").read()
        for line in text.splitlines():
            if EVAL.search(line) or ACCEPT.search(line) or PER_POS.search(line) or STATS.search(line):
                row["raw"].append(line.strip())
        if m := EVAL.search(text):
            row["gen"], row["tok_s"] = int(m.group(2)), float(m.group(4))
        if m := ACCEPT.search(text):
            row["accepted"], row["drafted"] = int(m.group(2)), int(m.group(3))
            row["rate"], row["per_pass"] = float(m.group(1)), float(m.group(4))
        if m := PER_POS.search(text):
            row["per_pos"] = [float(x) for x in m.group(1).split(",") if x.strip()]
    if os.path.exists(out_json):
        try:
            resp = json.load(open(out_json))
        except json.JSONDecodeError:
            resp = {}
        t = resp.get("timings", {})
        if row["gen"] is None and "predicted_n" in t:
            row["gen"], row["tok_s"] = t["predicted_n"], t.get("predicted_per_second")
        if row["drafted"] is None and "draft_n" in t:
            row["drafted"], row["accepted"] = t["draft_n"], t.get("draft_n_accepted")
            row["rate"] = row["accepted"] / row["drafted"] if row["drafted"] else None
        msg = (resp.get("choices") or [{}])[0].get("message", {})
        row["text"] = (msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or "")
    return row


def fmt(v, spec):
    return "-" if v is None else format(v, spec)


def table(rows):
    """rows: (prompt, config, depth, row). Returns the printed table."""
    base = {}
    for prompt, config, depth, row in rows:
        if depth == 0 and row["tok_s"]:
            base.setdefault(prompt, []).append(row)
    head = ["prompt", "depth", "gen", "drafted", "accepted", "acc %", "tok/pass", "tok/s", "vs base", "=base", "acc rate per position"]
    lines = [head]
    for prompt, config, depth, row in rows:
        b = base.get(prompt, [])
        rel = row["tok_s"] / (sum(x["tok_s"] for x in b) / len(b)) if b and row["tok_s"] else None
        same = None
        if b and row["text"] is not None and b[0]["text"] is not None:
            same = "yes" if row["text"] == b[0]["text"] else "no"
        per_pass = row["per_pass"] if depth > 0 else (1.0 if row["gen"] else None)
        label = str(depth) if depth else "none(end)" if config == "base_end" else "none"
        lines.append([
            prompt, label,
            fmt(row["gen"], "d"), fmt(row["drafted"], "d"), fmt(row["accepted"], "d"),
            fmt(None if row["rate"] is None else 100 * row["rate"], ".1f"),
            fmt(per_pass, ".2f"), fmt(row["tok_s"], ".1f"), fmt(rel, ".3f"),
            same or "-", " ".join(f"{p:.2f}" for p in row["per_pos"]) if row["per_pos"] else "-",
        ])
    widths = [max(len(r[i]) for r in lines) for i in range(len(head))]
    out = []
    for i, r in enumerate(lines):
        out.append("  ".join(c.ljust(w) if j in (0, 1, 9, 10) else c.rjust(w) for j, (c, w) in enumerate(zip(r, widths))).rstrip())
        if i == 0:
            out.append("  ".join("-" * w for w in widths))
    return "\n".join(out)


def commit():
    try:
        return subprocess.run(["git", "-C", LLAMA, "rev-parse", "--short=12", "HEAD"],
                              capture_output=True, text=True).stdout.strip() or "?"
    except OSError:
        return "?"


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--depths", default="1,2,3,5,7")
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--prompts", default="prose,code,json")
    p.add_argument("--effort", default="none", help="reasoning_effort for the chat template, or 'default'")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--warmup", type=int, default=32, help="tokens of an unrecorded first request per server")
    p.add_argument("--timeout", type=int, default=600, help="seconds per server run (load and all its requests)")
    p.add_argument("--no-end-baseline", action="store_true")
    p.add_argument("--server", default=SERVER)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--drafter", default=DRAFTER)
    p.add_argument("--dir", default=DIR)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument("--drive", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.drive:
        sys.exit(drive(args.drive))

    cpu = args.cpu_smoke
    if cpu:
        prompts, depths, args.tokens, args.warmup, end_base = ["prose"], [3], 12, 0, False
        timeout = 1800
    else:
        prompts = args.prompts.split(",")
        depths = [0] + [int(d) for d in args.depths.split(",")]
        end_base = not args.no_end_baseline
        timeout = args.timeout
    configs = [(d, False) for d in depths] + ([(0, True)] if end_base else [])
    texts = {name: open(os.path.join(PROMPTS, name + ".txt")).read().strip() for name in prompts}

    for path in (args.server, args.model) + ((args.drafter,) if any(d for d, _ in configs) else ()):
        if not os.path.exists(path) and not args.dry_run:
            sys.exit(f"missing: {path}")

    stamp = time.strftime("%Y%m%d-%H%M%S") + ("-cpu-smoke" if cpu else "")
    run_dir = os.path.join(args.dir, stamp)
    header = (f"llama.cpp {commit()} ({args.server}), model {os.path.basename(args.model)}, "
              f"drafter {os.path.basename(args.drafter)}, {args.tokens} tokens, temp 0, seed {args.seed}, "
              f"effort {args.effort}, ctx {args.ctx}, {'CPU only' if cpu else 'GPU, -ngl 99'}")

    if args.dry_run:
        print(header)
        for depth, end in configs:
            name = config_name(depth, end)
            print(f"\n[{name}] " + " ".join(server_command(args, depth, "PORT", cpu)))
            if args.warmup:
                print(f"  warmup: POST /v1/chat/completions max_tokens={args.warmup} prompt={prompts[0]}")
            for prompt in prompts:
                body = dict(request_body(args, f"<tools/spec_accept/{prompt}.txt>", args.tokens))
                print(f"  {prompt}: POST /v1/chat/completions {json.dumps(body)}")
        return

    os.makedirs(run_dir, exist_ok=True)
    print(header)
    print(f"logs: {run_dir}")
    rows, conditions, failed = [], [], False
    for depth, end in configs:
        name = config_name(depth, end)
        port = free_port()
        requests = []
        if args.warmup:
            requests.append({"name": "warmup", "body": request_body(args, texts[prompts[0]], args.warmup),
                             "out_json": os.path.join(run_dir, f"{name}.warmup.json"),
                             "out_log": os.path.join(run_dir, f"{name}.warmup.log")})
        for prompt in prompts:
            requests.append({"name": prompt, "body": request_body(args, texts[prompt], args.tokens),
                             "out_json": os.path.join(run_dir, f"{name}.{prompt}.json"),
                             "out_log": os.path.join(run_dir, f"{name}.{prompt}.log")})
        plan = {
            "port": port, "command": server_command(args, depth, port, cpu),
            "env": {"CUDA_VISIBLE_DEVICES": ""} if cpu else {},
            "server_log": os.path.join(run_dir, f"{name}.server.log"),
            "requests": requests, "drafting": depth > 0,
            "ready_timeout": timeout, "request_timeout": timeout,
        }
        plan_path = os.path.join(run_dir, f"{name}.plan.json")
        json.dump(plan, open(plan_path, "w"), indent=1)
        log = os.path.join(run_dir, f"{name}.log")
        driver = [sys.executable, os.path.abspath(__file__), "--drive", plan_path]
        print(f"[{name}] running ...", flush=True)
        if cpu:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            with open(log, "w") as out:
                proc = subprocess.Popen(driver, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                try:
                    code = proc.wait(timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    code = proc.wait()
                    out.write(f"TIMEOUT: {timeout} s\n")
            conditions.append(f"{name}: CPU only, exit {code}")
        else:
            code, summary = bench.guarded(log, driver, timeout, IDLE_LIMIT)
            conditions.append(f"{name}: exit {code}, {bench.conditions(summary)}"
                              + (f", {summary['killed']}" if summary["killed"] else ""))
        print(f"[{name}] {conditions[-1]}", flush=True)
        if code != 0:
            failed = True
            print(f"[{name}] FAILED; see {log} and {plan['server_log']}")
        for prompt in prompts:
            rows.append((prompt, name, depth,
                         parse(os.path.join(run_dir, f"{name}.{prompt}.json"), os.path.join(run_dir, f"{name}.{prompt}.log"))))

    rows.sort(key=lambda r: (prompts.index(r[0]), r[2], r[1] == "base_end"))
    out = [header, "", table(rows), "", "conditions:"] + ["  " + c for c in conditions]
    if cpu:
        out += ["", "statistics lines parsed:"] + ["  " + line for _, _, _, row in rows for line in row["raw"]]
    text = "\n".join(out)
    print("\n" + text)
    open(os.path.join(run_dir, "table.txt"), "w").write(text + "\n")
    json.dump([{"prompt": pr, "config": c, "depth": d, **{k: v for k, v in r.items() if k != "text"}}
               for pr, c, d, r in rows], open(os.path.join(run_dir, "results.json"), "w"), indent=1)
    ok = all(r["gen"] is not None and (d == 0 or r["drafted"] is not None) for _, _, d, r in rows)
    sys.exit(1 if failed or not ok else 0)


if __name__ == "__main__":
    main()
