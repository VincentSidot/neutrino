#!/usr/bin/env python3
"""End-to-end concurrent SSE load benchmark & cancellation check for neutrino-serve (#27).

Fires 1, 2, 4, and 8 concurrent streaming `/v1/chat/completions` requests against
a running `neutrino-serve` instance, polls `/health` mid-flight to verify live
multi-client telemetry, verifies immediate slot cleanup on abrupt client
disconnect, and prints a summary table of TTFT, per-client tok/s, aggregate
tok/s, and VRAM.
"""

import argparse
import concurrent.futures
import json
import socket
import statistics
import sys
import time
import urllib.request


PROMPTS = [
    "Explain how a persistent CUDA megakernel reduces kernel launch overhead in 4 concise bullet points.",
    "Write a short Zig function that computes FNV-1a 64-bit hash over a byte slice, with a brief explanation.",
    "Summarize the difference between Gated DeltaNet linear attention and sparse full attention in 4 sentences.",
    "List 5 practical tips for avoiding GDDR6X bandwidth bottlenecks on an RTX 3090.",
    "Explain Copy-on-Write radix trees for KV cache sharing across concurrent LLM clients.",
    "Compare greedy decoding, top-p nucleus sampling, and speculative rejection sampling concisely.",
    "Explain how HTTP/1.1 Server-Sent Events (SSE) stream JSON deltas to a browser client.",
    "Give a concise 4-step checklist for verifying numerical correctness of a quantized GPU GEMV kernel.",
]


def fetch_health(base_url: str) -> dict:
    with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_one(base_url: str, prompt: str, max_tokens: int, temperature: float, seed: int) -> dict:
    payload = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": "You are a concise technical assistant. Answer directly."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "reasoning_effort": "off",
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    ttft_s = None
    chunks = 0
    text_parts = []
    timings = None
    usage = None

    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if "timings" in obj:
                timings = obj["timings"]
            if "usage" in obj:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    chunks += 1
                    text_parts.append(piece)

    total_s = time.perf_counter() - t0
    comp_toks = (usage or {}).get("completion_tokens", chunks)
    decode_s = max(total_s - (ttft_s or 0.0), 1e-6)
    return {
        "ttft_ms": (ttft_s or total_s) * 1000.0,
        "total_s": total_s,
        "tokens": comp_toks,
        "tps": comp_toks / decode_s if comp_toks > 0 else 0.0,
        "timings": timings or {},
        "text_len": sum(len(p) for p in text_parts),
    }


def test_abrupt_cancel(base_url: str, host: str, port: int) -> float:
    """Opens a raw TCP SSE request, reads a few deltas, abruptly closes the socket,
    and measures how fast `/health` reports `active_slots == 0`."""
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Count from 1 to 500 slowly, one number per line."}],
        "max_tokens": 512,
        "stream": True,
        "reasoning_effort": "off",
    }).encode("utf-8")
    req_bytes = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + body

    sock = socket.create_connection((host, port), timeout=10)
    sock.sendall(req_bytes)
    # Wait until at least 2 SSE data frames arrive, then drop the TCP connection abruptly.
    received = b""
    while received.count(b"data: ") < 3:
        chunk = sock.recv(4096)
        if not chunk:
            break
        received += chunk
    t_close = time.perf_counter()
    sock.close()

    # Poll /health until active_slots returns to 0.
    deadline = t_close + 5.0
    while time.perf_counter() < deadline:
        h = fetch_health(base_url)
        if h.get("active_slots", 0) == 0:
            return (time.perf_counter() - t_close) * 1000.0
        time.sleep(0.015)
    raise RuntimeError("active_slots did not return to 0 after abrupt client disconnect!")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    base_url = f"http://{args.host}:{args.port}"
    h0 = fetch_health(base_url)
    print(
        f"Connected to {base_url}: model={h0.get('model')} max_ctx={h0.get('max_ctx')} "
        f"max_slots={h0.get('max_slots')} vram={h0.get('vram_used_mib')}/{h0.get('vram_total_mib')} MiB"
    )

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    print(f"\n{'B':>3} | {'TTFT med':>9} | {'client tok/s':>12} | {'agg tok/s':>10} | {'peak slots':>10} | {'health tps':>10} | {'KV tok':>8}")
    print("-" * 80)

    for b in batches:
        peak_slots = 0
        peak_health_tps = 0.0
        peak_kv = 0
        stop_poll = False

        def poll_loop():
            nonlocal peak_slots, peak_health_tps, peak_kv
            while not stop_poll:
                try:
                    h = fetch_health(base_url)
                    peak_slots = max(peak_slots, h.get("active_slots", 0))
                    peak_health_tps = max(peak_health_tps, h.get("aggregate_decode_tps", 0.0))
                    peak_kv = max(peak_kv, h.get("kv_used_tokens", 0))
                except Exception:
                    pass
                time.sleep(0.05)

        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=b + 1) as ex:
            poller = ex.submit(poll_loop)
            futs = [
                ex.submit(stream_one, base_url, PROMPTS[i % len(PROMPTS)], args.max_tokens, args.temperature, 100 + i)
                for i in range(b)
            ]
            results = [f.result() for f in futs]
            stop_poll = True
            poller.result()
        wall_s = time.perf_counter() - t_start

        total_tokens = sum(r["tokens"] for r in results)
        med_ttft = statistics.median(r["ttft_ms"] for r in results)
        mean_client_tps = statistics.mean(r["tps"] for r in results)
        agg_tps = total_tokens / wall_s
        for r in results:
            assert r["tokens"] > 0 and r["text_len"] > 0, f"empty response in batch B={b}: {r}"

        print(
            f"{b:>3} | {med_ttft:>7.1f}ms | {mean_client_tps:>10.1f}/s | {agg_tps:>8.1f}/s | "
            f"{peak_slots:>7}/{h0.get('max_slots', 1):<2} | {peak_health_tps:>8.1f}/s | {peak_kv:>8}"
        )

    # Verify abrupt client disconnect frees its VRAM slot immediately.
    cancel_ms = test_abrupt_cancel(base_url, args.host, args.port)
    h_end = fetch_health(base_url)
    print(
        f"\nAbrupt disconnect cleanup: active_slots=0 in {cancel_ms:.1f} ms "
        f"(shared_prefix_pages={h_end.get('shared_prefix_pages')}, "
        f"vram={h_end.get('vram_used_mib')}/{h_end.get('vram_total_mib')} MiB)"
    )
    assert h_end.get("active_slots", -1) == 0, f"slot leak: {h_end}"
    return 0


if __name__ == "__main__":
    sys.exit(main())
