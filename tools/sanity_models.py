#!/usr/bin/env python3
"""Pre-install known-answer sanity check across real loaded models (#207).

Launches `./zig-out/bin/neutrino-serve --daemon` on a temporary port with an
isolated L3 directory and asks 3 unambiguous factual/arithmetic questions per
model, asserting every model returns the real expected answers (catching silent
gibberish regressions that speed/bit-exact-vs-self checks miss).

Usage:
    python3 tools/sanity_models.py [--binary ./zig-out/bin/neutrino-serve]
                                   [--models m1,m2,...]
                                   [--port 13797]
                                   [--with-cancel-check]
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

DEFAULT_MODELS = [
    "nemochonk-nano-95b-a7b-g8i8",
    "nemochonk-nano-95b-a7b-g8i8-heretic",
    "qwen4-35b-a3b",
    "muse-glimmer-1.5-30b",
]

QUESTIONS = [
    ("What is the capital of France? Reply with ONLY the city name.", ["paris"]),
    ("What is 17 * 23? Reply with ONLY the number.", ["391"]),
    ("What is the chemical symbol for gold? Reply with ONLY the symbol.", ["au"]),
]


def nvidia_sample() -> tuple[int, int, int]:
    """Return `(used_mib, sm_clock_mhz, temp_c)` from nvidia-smi."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [int(round(float(x.strip()))) for x in out.split(",")]
    return parts[0], parts[1], parts[2]


def req_json(
    base_url: str,
    method: str,
    path: str,
    body: dict | None = None,
    headers: dict | None = None,
    timeout: int = 240,
) -> tuple[int, dict]:
    """Send an HTTP JSON request and return `(status_code, parsed_json)`."""
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Content-Type": "application/json"} if body is not None else {}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read())


def wait_ready(base_url: str, timeout: float = 30.0) -> None:
    """Poll `/health` until the temporary daemon responds with 200."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            st, _ = req_json(base_url, "GET", "/health", timeout=5)
            if st == 200:
                return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("temporary neutrino-serve daemon did not become ready")


def ask_question(base_url: str, model: str, prompt: str, max_tokens: int = 128) -> tuple[str, dict]:
    """Run one chat completion and return `(content_text, metrics_record)`."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "thinking_budget_tokens": 64,
        "stream": False,
        "no_disk_cache": True,
        "cache_policy": "ephemeral",
    }
    st, resp = req_json(base_url, "POST", "/v1/chat/completions", payload)
    if st != 200:
        raise RuntimeError(f"{model} chat failed: HTTP {st}: {resp}")
    msg = resp["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    _, met = req_json(base_url, "GET", "/v1/metrics")
    return text, met["recent"][-1]


def check_model(base_url: str, model: str) -> bool:
    """Load `model` and verify all 3 known-answer questions."""
    print(f"\n=== Sanity check: {model} ===")
    t0 = time.monotonic()
    st, _ = req_json(base_url, "POST", "/v1/models/load", {"model": model})
    if st != 200:
        print(f"  FAIL load {model}: HTTP {st}")
        return False
    load_s = time.monotonic() - t0
    passed = 0
    for q, needles in QUESTIONS:
        ans, met = ask_question(base_url, model, q)
        low = ans.lower()
        ok = any(n in low for n in needles)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{status}] {q[:34]:34s} -> {ans!r:20s} (dec={met['decode_tps']:.1f} tok/s)")
    u, clk, temp = nvidia_sample()
    print(f"  Result {model}: {passed}/{len(QUESTIONS)} right | load={load_s:.2f}s | GPU {u} MiB, {clk} MHz, {temp} C")
    return passed == len(QUESTIONS)


def run_cancel_followup_check(base_url: str, model: str) -> bool:
    """Verify real-answer quality on a ~2,700-token prompt right after a cancelled reading (#204, #207)."""
    print(f"\n=== Post-cancel known-answer check: {model} ===")
    st, _ = req_json(base_url, "POST", "/v1/models/load", {"model": model})
    if st != 200:
        return False

    rng = random.Random(207)
    filler = " ".join(rng.choice(["orchard", "lantern", "compass", "quartz", "harbor", "velvet"]) for _ in range(1500))
    long_prompt = f"Background notes: {filler}\n\nSecret code: 7429. Reply with ONLY the secret code."

    req_id = "sanity-cancel-207"
    done = threading.Event()

    def bg_read() -> None:
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": long_prompt}],
                "max_tokens": 8,
                "temperature": 0.0,
                "reasoning_effort": "off",
                "stream": True,
                "no_disk_cache": True,
                "cache_policy": "ephemeral",
            }
            data = json.dumps(payload).encode()
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json", "X-Request-Id": req_id},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                r.read()
        except Exception:
            pass
        finally:
            done.set()

    th = threading.Thread(target=bg_read, daemon=True)
    th.start()
    time.sleep(0.25)
    req_json(base_url, "POST", "/v1/cancel", {"request_id": req_id})

    ans, met = ask_question(base_url, model, long_prompt)
    th.join(timeout=15)
    ok = "7429" in ans
    print(f"  [{'PASS' if ok else 'FAIL'}] post-cancel 2.7k recall -> {ans!r} (prompt={met['prompt_tokens']}, prefill={met['prompt_tps']:.1f} tok/s)")
    return ok


def build_temp_daemon_config(models_dir: str, l3_dir: str, port: int) -> str:
    """Return a minimal ZON daemon config for LLM sanity checks."""
    return (
        ".{\n"
        '    .host = "127.0.0.1",\n'
        f"    .port = {port},\n"
        '    .log_level = "info",\n'
        f'    .models_dir = "{models_dir}",\n'
        "    .default_model = null,\n"
        "    .autoload_on_request = true,\n"
        "    .idle_unload_s = 300,\n"
        "    .auto_vram = true,\n"
        '    .vram_policy = "auto",\n'
        "    .ram_min_free_mib = 12288,\n"
        f'    .kv_disk_dir = "{l3_dir}",\n'
        "    .kv_disk_max_gib = 8,\n"
        "}\n"
    )


def main() -> int:
    """Run real-model known-answer sanity checks before installing neutrino-serve."""
    parser = argparse.ArgumentParser(description="Pre-install known-answer sanity check across real LLM presets (#207).")
    parser.add_argument("--binary", default="./zig-out/bin/neutrino-serve", help="Path to neutrino-serve binary.")
    parser.add_argument("--models-dir", default=os.path.expanduser("~/.config/neutrino/models.d"), help="Daemon models.d directory.")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated model IDs to test.")
    parser.add_argument("--port", type=int, default=13797, help="Temporary loopback port.")
    parser.add_argument("--max-vram-mib", type=int, default=4000, help="Abort if GPU already uses >= this VRAM.")
    parser.add_argument("--with-cancel-check", action="store_true", help="Also verify 2.7k recall right after a cancelled reading.")
    args = parser.parse_args()

    u0, clk0, temp0 = nvidia_sample()
    print(f"GPU before sanity check: {u0} MiB, {clk0} MHz, {temp0} C")
    if u0 >= args.max_vram_mib:
        print(f"ABORT: GPU busy ({u0} MiB >= {args.max_vram_mib} MiB); unload active models first.", file=sys.stderr)
        return 2

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    base_url = f"http://127.0.0.1:{args.port}"
    tmp_dir = tempfile.mkdtemp(prefix="neutrino_sanity_207_")
    cfg_path = os.path.join(tmp_dir, "daemon.zon")
    log_path = os.path.join(tmp_dir, "daemon.log")
    try:
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(build_temp_daemon_config(args.models_dir, tmp_dir, args.port))
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen([args.binary, "--daemon", cfg_path], stdout=log_f, stderr=log_f)
            try:
                wait_ready(base_url)
                all_ok = True
                for model in models:
                    if not check_model(base_url, model):
                        all_ok = False
                if args.with_cancel_check and "nemochonk-nano-95b-a7b-g8i8-heretic" in models:
                    if not run_cancel_followup_check(base_url, "nemochonk-nano-95b-a7b-g8i8-heretic"):
                        all_ok = False
                u1, clk1, temp1 = nvidia_sample()
                print(f"\nGPU after sanity check: {u1} MiB, {clk1} MHz, {temp1} C")
                if not all_ok:
                    print("SANITY CHECK FAILED!", file=sys.stderr)
                    return 1
                print("ALL MODEL SANITY CHECKS PASSED!")
                return 0
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
