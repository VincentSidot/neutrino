#!/usr/bin/env bash
# Produce neutrino's llama.cpp reference set (roadmap step 2).
#
#   tools/refdump/run.sh [reference [prompt]]
#
# With no argument every job of the table in README.md runs, one at a time.
# A reference (cuda_unfused, cuda, cuda_batch, cpu) and optionally a prompt
# restrict the run. Each job runs under `timeout` and a watchdog that kills it
# if the GPU reports more than LIMIT_MIB of VRAM in use (machine safety: the
# card also drives the desktop).
#
# Environment: MODEL, OUT, LIMIT_MIB (22528), TIMEOUT (seconds per job, 1800),
# THREADS (16), ROUTER (http://127.0.0.1:8080), PROMPTS (ref/prompts).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
MODEL="${MODEL:-$HOME/.local/share/llamacpp-models/inkling-2-mini-UD-IQ4_XS.gguf}"
OUT="${OUT:-$HOME/.local/share/neutrino/ref/inkling2_mini_ud_iq4_xs}"
LIMIT_MIB="${LIMIT_MIB:-22528}"
TIMEOUT="${TIMEOUT:-1800}"
THREADS="${THREADS:-16}"
ROUTER="${ROUTER:-http://127.0.0.1:8080}"
REFDUMP="$here/build/refdump"
PROMPTS="${PROMPTS:-$repo/ref/prompts}"
PROFILE="$repo/src/models/profiles/inkling2_mini_ud_iq4_xs.zon"
N_CTX=4096
# Expected peak of one CUDA job (estimate): ~14.7 GiB of weights, ~0.4 GiB of
# KV and conv state at n_ctx 4096, compute buffers and the CUDA context.
EXPECTED_MIB=16500

only_ref="${1:-}"
only_prompt="${2:-}"

[ -x "$REFDUMP" ] || { echo "run.sh: build first: $here/build.sh" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "run.sh: no model at $MODEL" >&2; exit 1; }

# SHA-256 of the GGUF header, bytes [0, data_offset): the digest the profile
# records. The data offset is taken from the profile and the digest checked.
data_offset="$(sed -n 's/^ *\.data_offset = \([0-9]*\),.*/\1/p' "$PROFILE")"
want_sha="$(sed -n 's/^ *\.header_sha256 = "\([0-9a-f]*\)",.*/\1/p' "$PROFILE")"
header_sha="$(head -c "$data_offset" "$MODEL" | sha256sum | cut -d' ' -f1)"
if [ "$header_sha" != "$want_sha" ]; then
    echo "run.sh: header digest $header_sha differs from the profile ($want_sha)" >&2
    exit 1
fi

logs="$OUT/logs"
mkdir -p "$logs"

gpu_state() {
    nvidia-smi --query-gpu=memory.used,clocks.sm,temperature.gpu --format=csv,noheader,nounits | tr -d ' '
}

# Unload any model the llama.cpp router holds; never touch the service itself.
unload_router() {
    local ids
    ids="$(curl -s -m 3 "$ROUTER/models" 2>/dev/null | python3 -I -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for m in d.get("data", []):
    if m.get("status", {}).get("value") not in ("unloaded", None):
        print(m["id"])
' || true)"
    local id
    while IFS= read -r id; do
        [ -n "$id" ] || continue
        echo "run.sh: unloading router model $id"
        curl -s -m 30 -X POST "$ROUTER/models/unload" -d "{\"model\":\"$id\"}" >/dev/null || true
    done <<< "$ids"
}

# Kill the job if VRAM passes the limit; record a trace (used MiB, SM MHz, °C).
watchdog() {
    local pid="$1" trace="$2" used clk temp
    while kill -0 "$pid" 2>/dev/null; do
        IFS=, read -r used clk temp < <(gpu_state)
        echo "$(date +%s.%N) $used $clk $temp" >> "$trace"
        if [ "${used:-0}" -gt "$LIMIT_MIB" ]; then
            echo "run.sh: WATCHDOG: VRAM $used MiB > $LIMIT_MIB MiB, killing the job" >&2
            pkill -9 -P "$pid" 2>/dev/null || true
            kill -9 "$pid" 2>/dev/null || true
            return
        fi
        sleep 0.25
    done
}

# job REF PROMPT BACKEND MODE TAPS LOGITS_LAST SLOTS [VAR=VALUE ...]
# SLOTS is a comma-separated slot list for --slots, or "-" for every slot.
job() {
    local ref="$1" prompt="$2" backend="$3" mode="$4" taps="$5" last="$6" slots="$7"
    shift 7
    [ -z "$only_ref" ] || [ "$only_ref" = "$ref" ] || return 0
    [ -z "$only_prompt" ] || [ "$only_prompt" = "$prompt" ] || return 0

    local dir="$OUT/$ref/$prompt" log="$logs/${ref}_${prompt}.log" trace="$logs/${ref}_${prompt}.vram"
    rm -rf "$dir"
    mkdir -p "$dir"
    : > "$trace"

    local -a envs=("$@")
    if [ "$backend" = cuda ]; then
        unload_router
        local used clk temp
        IFS=, read -r used clk temp < <(gpu_state)
        echo "run.sh: before $ref/$prompt: VRAM $used MiB, SM $clk MHz, $temp C; expected peak ~$((used + EXPECTED_MIB)) MiB"
        if [ $((used + EXPECTED_MIB)) -gt "$LIMIT_MIB" ]; then
            echo "run.sh: not enough VRAM headroom ($used MiB in use), stopping" >&2
            exit 1
        fi
    else
        # the CPU reference must not see the GPU at all
        envs+=("CUDA_VISIBLE_DEVICES=")
    fi

    local -a extra=()
    [ "$slots" = - ] || extra=(--slots "$slots")

    local t0 t1 rc=0
    t0="$(date +%s.%N)"
    env "${envs[@]}" timeout --kill-after=10 "$TIMEOUT" "$REFDUMP" \
        --model "$MODEL" --tokens "$PROMPTS/$prompt.tokens" --out "$dir" \
        --backend "$backend" --mode "$mode" --taps "$taps" --n-ctx "$N_CTX" \
        --logits-last "$last" --header-sha256 "$header_sha" --threads "$THREADS" "${extra[@]}" \
        > "$log" 2>&1 &
    local pid=$!
    watchdog "$pid" "$trace" &
    local wpid=$!
    wait "$pid" || rc=$?
    wait "$wpid" 2>/dev/null || true
    t1="$(date +%s.%N)"

    local peak
    peak="$(sort -k2 -n "$trace" | tail -1 | awk '{printf "%s MiB (SM %s MHz, %s C)", $2, $3, $4}')"
    printf 'run.sh: %-12s %-6s %-6s %-6s %-6s %s rc=%d wall %.1f s, VRAM peak %s\n' \
        "$ref" "$prompt" "$backend" "$mode" "$taps" "slots=$slots" "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN { print b - a }')" "$peak"
    grep '^refdump:' "$log" | tail -2 || true
    if [ "$rc" -ne 0 ]; then
        echo "run.sh: job failed, see $log" >&2
        tail -20 "$log" >&2
        exit 1
    fi
}

all=999999

# Named taps cost ~23 MiB per token (measured on p1, CUDA, decode): p1 and p2
# in full would be ~380 MB. p1 is dumped in full; p2 keeps the slots below:
# the first layer, every global-attention slot, the first slot of each loop
# pass and the first slot after the loop. P2_SLOTS=- dumps every slot.
P2_SLOTS="${P2_SLOTS:-0,5,6,11,17,18,23,24,29,35,36,41,47}"

# cuda_unfused: every CUDA fusion off, observed decode
job cuda_unfused p1 cuda decode named "$all" - GGML_CUDA_DISABLE_FUSION=1
job cuda_unfused p2 cuda decode named "$all" "$P2_SLOTS" GGML_CUDA_DISABLE_FUSION=1
for p in p3 p4; do job cuda_unfused "$p" cuda decode layers "$all" - GGML_CUDA_DISABLE_FUSION=1; done
job cuda_unfused long1 cuda batch none 32 - GGML_CUDA_DISABLE_FUSION=1

# cuda: plain runs, what llama.cpp does by default
for p in p1 p2 p3 p4; do job cuda "$p" cuda decode none "$all" -; done
job cuda long1 cuda batch none 32 -

# cuda_batch: the whole prompt in one ubatch
for p in p1 p2 p3 p4; do job cuda_batch "$p" cuda batch none "$all" -; done

# cpu: no GPU device
for p in p1 p2; do job cpu "$p" cpu decode layers "$all" -; done
for p in p3 p4; do job cpu "$p" cpu decode none "$all" -; done

du -sh "$OUT"/*/ 2>/dev/null || true
du -sh "$OUT"
