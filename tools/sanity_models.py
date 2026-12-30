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
import base64
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib

DEFAULT_MODELS = [
    "nemochonk-nano-95b-a7b-g8i8",
    "nemochonk-nano-95b-a7b-g8i8-heretic",
    "qwen4-35b-a3b",
    "muse-glimmer-1.5-30b",
]

VISION_MODELS = {
    "nemochonk-nano-95b-a7b-g8i8",
    "nemochonk-nano-95b-a7b-g8i8-heretic",
    "qwen4-35b-a3b",
}

QUESTIONS = [
    ("What is the capital of France? Reply with ONLY the city name.", ["paris"]),
    ("What is 17 * 23? Reply with ONLY the number.", ["391"]),
    ("What is the chemical symbol for gold? Reply with ONLY the symbol.", ["au"]),
]


def make_red_circle_png_b64(width: int = 512, height: int = 512) -> str:
    """Generate a solid red circle on white background as a base64 PNG (`#208`)."""
    cx, cy = width // 2, height // 2
    r2 = (min(width, height) // 3) ** 2
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        dy2 = (y - cy) * (y - cy)
        for x in range(width):
            dx = x - cx
            if dx * dx + dy2 <= r2:
                rows.extend(b"\xe6\x1e\x1e")
            else:
                rows.extend(b"\xff\xff\xff")

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 1)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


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
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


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


def ask_vision_question_raw(base_url: str, model: str, png_b64: str) -> tuple[int, dict]:
    """Send one multimodal picture chat completion and return `(http_status, parsed_json)` (`#208`)."""
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    {
                        "type": "text",
                        "text": "What color and shape is centered in this image? Reply in 2-5 words.",
                    },
                ],
            }
        ],
        "max_tokens": 128,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "thinking_budget_tokens": 64,
        "stream": False,
        "no_disk_cache": True,
        "cache_policy": "ephemeral",
    }
    return req_json(base_url, "POST", "/v1/chat/completions", payload)


def ask_vision_question(base_url: str, model: str, png_b64: str) -> tuple[str, dict]:
    """Run one multimodal picture question while the card is full (`#208`)."""
    st, resp = ask_vision_question_raw(base_url, model, png_b64)
    if st != 200:
        raise RuntimeError(f"{model} vision chat failed: HTTP {st}: {resp}")
    msg = resp["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    _, met = req_json(base_url, "GET", "/v1/metrics")
    return text, met["recent"][-1]


def check_model(base_url: str, model: str, png_b64: str, png_tall_b64: str) -> bool:
    """Load `model` and verify all 3 known-answer questions plus full-card vision checks (`#207`, `#208`)."""
    print(f"\n=== Sanity check: {model} ===")
    t0 = time.monotonic()
    st, _ = req_json(base_url, "POST", "/v1/models/load", {"model": model})
    if st != 200:
        print(f"  FAIL load {model}: HTTP {st}")
        return False
    load_s = time.monotonic() - t0
    _, caps = req_json(base_url, "GET", "/v1/capabilities")
    has_vision = model in VISION_MODELS and bool(caps.get("llm", {}).get("vision", False))
    passed = 0
    total = len(QUESTIONS)
    for q, needles in QUESTIONS:
        ans, met = ask_question(base_url, model, q)
        low = ans.lower()
        ok = any(n in low for n in needles)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{status}] {q[:34]:34s} -> {ans!r:20s} (dec={met['decode_tps']:.1f} tok/s)")
    if has_vision:
        is_elastic = bool(caps.get("llm", {}).get("elastic_vram", False))
        # On elastic models (Qwen4), grow MoE up to the live auto-limit (~400 MiB free)
        # so the picture check exercises full-card VRAM borrowing (#208).
        if is_elastic:
            _ = req_json(base_url, "POST", "/v1/vram/budget", {"moe_vram_mib": 16120, "sync_hydrate": True})
        total += 1
        u_pre, _, _ = nvidia_sample()
        ans, met = ask_vision_question(base_url, model, png_b64)
        low = ans.lower()
        ok = "red" in low and ("circle" in low or "dot" in low or "disc" in low or "disk" in low)
        if ok:
            passed += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] Vision 512x512 red circle ({u_pre} MiB) -> {ans!r:20s} (dec={met['decode_tps']:.1f} tok/s)")
        if is_elastic:
            # Also verify tall 864x1152 at full card AND real HTTP 507 vram_too_small when MoE is locked (#208).
            _ = req_json(base_url, "POST", "/v1/vram/budget", {"moe_vram_mib": 16120, "sync_hydrate": True})
            total += 1
            u_tall, _, _ = nvidia_sample()
            ans2, met2 = ask_vision_question(base_url, model, png_tall_b64)
            low2 = ans2.lower()
            ok2 = "red" in low2 and ("circle" in low2 or "dot" in low2 or "disc" in low2 or "disk" in low2)
            if ok2:
                passed += 1
            print(f"  [{'PASS' if ok2 else 'FAIL'}] Vision 864x1152 red circle ({u_tall} MiB) -> {ans2!r:20s} (dec={met2['decode_tps']:.1f} tok/s)")

            if model == "qwen4-35b-a3b":
                total += 1
                _ = req_json(base_url, "POST", "/v1/vram/budget", {"moe_vram_mib": 16120, "sync_hydrate": True})
                _ = req_json(base_url, "POST", "/v1/vram/policy", {"moe_min_mib": 16640, "ceiling_mib": 22000})
                st507, err507 = ask_vision_question_raw(base_url, model, make_red_circle_png_b64(1024, 1024))
                _ = req_json(base_url, "POST", "/v1/vram/policy", {"moe_min_mib": 0, "ceiling_mib": 23098})
                err_obj = err507.get("error", {}) if isinstance(err507, dict) else {}
                ok507 = (
                    st507 == 507
                    and err_obj.get("code") == "vram_too_small"
                    and isinstance(err_obj.get("need_mib"), int)
                    and err_obj["need_mib"] > 0
                    and isinstance(err_obj.get("available_mib"), int)
                )
                if ok507:
                    passed += 1
                print(f"  [{'PASS' if ok507 else 'FAIL'}] Vision locked-VRAM refusal -> HTTP {st507} {err_obj}")
    u, clk, temp = nvidia_sample()
    print(f"  Result {model}: {passed}/{total} right | load={load_s:.2f}s | GPU {u} MiB, {clk} MHz, {temp} C")
    return passed == total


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
                png_b64 = make_red_circle_png_b64(512, 512)
                png_tall_b64 = make_red_circle_png_b64(864, 1152)
                all_ok = True
                for model in models:
                    if not check_model(base_url, model, png_b64, png_tall_b64):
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
