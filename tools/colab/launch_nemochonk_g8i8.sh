#!/usr/bin/env bash
# Headless Google Colab launcher for NemoChonk-Nano-95B-A7B -> native `g8i8` (2.0625 bpw) quantization.
#
# Built directly on TinyLLM's battle-tested `google-colab-cli` + `rclone` pattern:
#   - Zero browser, zero `.ipynb`, zero git credentials on VM.
#   - Uploads compact bundle (`quant_nemochonk_g8i8.py`, `nemochonk-cal` glibc 2.35 PTX binary, 16 disjoint cal texts)
#     plus transient `rclone.conf` (deleted on VM in `finally:`).
#   - Strict Compute-Unit budget watchdog: hard stop before `MAX_CU` (default 50 CU; soft trigger at 45 CU).
#   - Always stops the Colab VM in `trap EXIT INT TERM` and prints start/end/delta CU + active assignments.
#
# Usage:
#   tools/colab/launch_nemochonk_g8i8.sh [--run-id v1] [--gpu H100] [--layers all] [--max-cu 50] [--batch 16]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

RUN_ID="v1"
GPU="H100"
HIGH_MEM=0
LAYERS="all"
MAX_CU="50"
SOFT_CU="45"
BATCH="16"
REMOTE_BASE="gdrive:neutrino/nemochonk/g8i8"

while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) RUN_ID="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --high-mem) HIGH_MEM=1; shift ;;
    --layers) LAYERS="$2"; shift 2 ;;
    --max-cu) MAX_CU="$2"; shift 2 ;;
    --soft-cu) SOFT_CU="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

COLAB_BIN="${COLAB_BIN:-/home/vsidot/.local/bin/colab}"
RCLONE_CONF="${RCLONE_CONFIG:-$HOME/.config/rclone/rclone.conf}"
CAL_SEQS_DIR="$REPO_ROOT/zig-out/bench/qwen4_cal_seqs"
CAL_BIN="$REPO_ROOT/zig-out/bin/nemochonk-cal"

[ -x "$COLAB_BIN" ] || { echo "colab CLI not found at $COLAB_BIN" >&2; exit 1; }
[ -f "$RCLONE_CONF" ] || { echo "rclone.conf not found at $RCLONE_CONF" >&2; exit 1; }
[ -d "$CAL_SEQS_DIR" ] || { echo "Calibration seqs dir missing: $CAL_SEQS_DIR" >&2; exit 1; }

# Top-level trap state (never local under set -u).
_CLEANUP_TAR=""
_CLEANUP_PY=""
_CLEANUP_SESS=""
_CLEANUP_CREATED=0
_WATCHDOG_PID=""
_EXEC_PID=""
_CU_START=""

say() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }

cu_balance() {
  "$COLAB_BIN" usage 2>/dev/null | awk '/Current balance:/ {print $3}' || true
}

_cleanup_session() {
  local rc=$?
  if [ -n "${_WATCHDOG_PID:-}" ]; then
    kill "$_WATCHDOG_PID" 2>/dev/null || true
  fi
  [ -n "${_CLEANUP_TAR:-}" ] && rm -f "$_CLEANUP_TAR"
  [ -n "${_CLEANUP_PY:-}" ] && rm -f "$_CLEANUP_PY"
  if [ "${_CLEANUP_CREATED:-0}" -eq 1 ] && [ -n "${_CLEANUP_SESS:-}" ]; then
    say "Stopping Colab session '$_CLEANUP_SESS'"
    "$COLAB_BIN" stop -s "$_CLEANUP_SESS" || true
  fi
  local end_cu delta active
  end_cu="$(cu_balance)"
  if [ -n "${_CU_START:-}" ] && [ -n "$end_cu" ]; then
    delta=$(awk -v s="$_CU_START" -v e="$end_cu" 'BEGIN { printf "%.2f", s - e }')
    say "Colab CU summary: start=${_CU_START} -> end=${end_cu} (used ~${delta} CU / budget ${MAX_CU} CU)"
  fi
  active=$("$COLAB_BIN" usage 2>/dev/null | awk '/Active assignments:/ {print $3}' || true)
  if [ -n "$active" ] && [ "$active" != "0" ]; then
    echo "WARNING: ${active} Colab session(s) still active!" >&2
    "$COLAB_BIN" sessions >&2 || true
  fi
  exit "$rc"
}
trap _cleanup_session EXIT INT TERM

_CU_START="$(cu_balance)"
[ -n "$_CU_START" ] || { echo "Failed to read Colab CU balance" >&2; exit 1; }
say "Starting NemoChonk-95B G8I8 Colab run (id=${RUN_ID}, gpu=${GPU}, layers=${LAYERS}, batch=${BATCH}, budget<=${MAX_CU} CU, balance=${_CU_START} CU)"

# Pack compact upload bundle
_CLEANUP_TAR="/tmp/neutrino-nc-colab-$$.tar.gz"
STAGING="/tmp/neutrino-nc-stage-$$"
rm -rf "$STAGING"
mkdir -p "$STAGING/cal_seqs"
cp "$REPO_ROOT/tools/colab/quant_nemochonk_g8i8.py" "$STAGING/"
cp "$CAL_SEQS_DIR"/seq_*.txt "$STAGING/cal_seqs/"
if [ -x "$CAL_BIN" ]; then
  cp "$CAL_BIN" "$STAGING/nemochonk-cal"
fi
tar -C "$STAGING" -czf "$_CLEANUP_TAR" .
rm -rf "$STAGING"
say "Packed upload bundle: $(du -sh "$_CLEANUP_TAR" | cut -f1)"

SHA="$(git rev-parse --short HEAD 2>/dev/null || echo dev)"
_CLEANUP_SESS="nc-g8i8-${RUN_ID}-${SHA}-$$"

NEW_ARGS=(-s "$_CLEANUP_SESS" --gpu "$GPU")
if [ "$HIGH_MEM" -eq 1 ]; then
  NEW_ARGS+=(--high-mem)
fi
say "Provisioning Colab ${GPU} session '${_CLEANUP_SESS}' (${NEW_ARGS[*]})"
"$COLAB_BIN" new "${NEW_ARGS[@]}"
_CLEANUP_CREATED=1

say "Uploading bundle + transient rclone.conf"
"$COLAB_BIN" upload -s "$_CLEANUP_SESS" "$_CLEANUP_TAR" /tmp/nc_bundle.tar.gz
"$COLAB_BIN" upload -s "$_CLEANUP_SESS" "$RCLONE_CONF" /tmp/nc-rclone.conf

# Start local CU budget watchdog (polls every 120s; kills exec & triggers trap stop if used >= SOFT_CU)
(
  while true; do
    sleep 120
    cur="$(cu_balance)"
    [ -n "$cur" ] || continue
    used=$(awk -v s="$_CU_START" -v c="$cur" 'BEGIN { printf "%.2f", s - c }')
    over=$(awk -v u="$used" -v lim="$SOFT_CU" 'BEGIN { print (u >= lim) ? 1 : 0 }')
    echo "  [CU watchdog $(date '+%H:%M:%S')] used=${used} CU (soft=${SOFT_CU}, hard=${MAX_CU}, rem=${cur})" >&2
    if [ "$over" -eq 1 ]; then
      echo "  [CU WATCHDOG TRIGGERED] used=${used} >= ${SOFT_CU} CU! Stopping Colab session immediately." >&2
      "$COLAB_BIN" stop -s "$_CLEANUP_SESS" || true
      kill -TERM $$ 2>/dev/null || true
      exit 0
    fi
  done
) &
_WATCHDOG_PID=$!

REMOTE_RUN="${REMOTE_BASE}/${RUN_ID}"

_CLEANUP_PY="/tmp/neutrino-nc-remote-$$.py"
cat <<'PYEOF' > "$_CLEANUP_PY"
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["RCLONE_CONFIG"] = "/tmp/nc-rclone.conf"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

REMOTE_RUN = os.environ["NC_REMOTE_RUN"]
LAYERS = os.environ["NC_LAYERS"]
BATCH = os.environ["NC_BATCH"]

def run_live(cmd: str, check: bool = True) -> int:
    sys.stdout.write(f"\n>>> {cmd}\n")
    sys.stdout.flush()
    p = subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")
    return rc

try:
    run_live("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && df -h /content")
    gpu_mib_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    gpu_mib = int(gpu_mib_out.strip())
    hot_mib = max(14000, min(60000, gpu_mib - 14000))
    sys.stdout.write(f"Detected GPU VRAM={gpu_mib} MiB -> nemochonk-cal hot_budget_mib={hot_mib}\n")
    sys.stdout.flush()

    run_live("mkdir -p /content/work /content/input /content/cal_out /content/out/layers && tar -xzf /tmp/nc_bundle.tar.gz -C /content/work && chmod +x /content/work/nemochonk-cal 2>/dev/null || true")
    run_live("command -v rclone >/dev/null 2>&1 || (curl -sSf https://rclone.org/install.sh | bash >/dev/null)")
    run_live("python3 -m pip install -q --upgrade safetensors huggingface_hub hf_transfer")

    # 1) Self-test bit-exactness before downloading 59 GiB
    run_live("python3 /content/work/quant_nemochonk_g8i8.py --self-test")

    # 2) Download NemoChonk-Nano-95B-A7B-Preview directly from HF to /content/input
    run_live("""python3 - <<'DL'
import time
from huggingface_hub import snapshot_download
t0 = time.perf_counter()
p = snapshot_download(
    repo_id="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    local_dir="/content/input",
    allow_patterns=["params.json", "tekken.json", "consolidated.safetensors.index.json", "consolidated-*.safetensors"],
)
print(f"Downloaded NemoChonk-95B to {p} in {time.perf_counter()-t0:.1f}s", flush=True)
DL""")

    # 3) Pull or capture 4,096-token real multilingual calibration (auto-cached on Drive!)
    rc_cal = run_live(f"rclone lsf '{REMOTE_RUN}/cal_4k/nemochonk_cal_x.f16' | grep -q nemochonk_cal_x.f16", check=False)
    if rc_cal == 0:
        run_live(f"rclone copy --transfers 4 --drive-chunk-size 64M '{REMOTE_RUN}/cal_4k' /content/cal_out")
    elif os.path.exists("/content/work/nemochonk-cal"):
        rc_run = run_live(f"/content/work/nemochonk-cal /content/input /content/work/cal_seqs /content/cal_out {hot_mib} 16 256", check=False)
        if rc_run == 0 and os.path.exists("/content/cal_out/nemochonk_cal_x.f16"):
            run_live(f"rclone copy --transfers 4 --drive-chunk-size 64M /content/cal_out '{REMOTE_RUN}/cal_4k'")
        else:
            sys.stdout.write("WARN: nemochonk-cal exited non-zero; falling back to FEED+down_proj calibration.\n")
            sys.stdout.flush()

    # 4) Smoke gate on Layer 5 first (verifies quality + Drive upload before remaining 27 layers!)
    if LAYERS == "all":
        run_live(
            "python3 /content/work/quant_nemochonk_g8i8.py "
            "--model-dir /content/input --cal-dir /content/cal_out --out-dir /content/out/layers "
            f"--drive-remote '{REMOTE_RUN}/layers' --layers 5 --batch-experts {BATCH}"
        )
        done5 = Path("/content/out/layers/blk.05.done.json")
        if done5.exists():
            meta = json.loads(done5.read_text(encoding="utf-8"))
            sys.stdout.write(f"SMOKE L5 META: {meta}\n")
            sys.stdout.flush()
            assert meta["cos_w1"] >= 0.88 and meta["cos_w2"] >= 0.88, f"Smoke L5 quality too low: {meta}"
        run_live(f"rclone lsf '{REMOTE_RUN}/layers/blk.05.done.json' | grep -q blk.05.done.json")
        sys.stdout.write("=== SMOKE GATE L5 PASSED -> CONTINUING ALL 28 LAYERS ON SAME H100 ===\n")
        sys.stdout.flush()

    # 5) Run all requested layers (skips L5 and any already-completed layers on Drive!)
    run_live(
        "python3 /content/work/quant_nemochonk_g8i8.py "
        "--model-dir /content/input --cal-dir /content/cal_out --out-dir /content/out/layers "
        f"--drive-remote '{REMOTE_RUN}/layers' --layers {LAYERS} --batch-experts {BATCH}"
    )
    run_live(f"rclone lsf '{REMOTE_RUN}/layers' | grep -E '\\.done\\.json$' | wc -l")
finally:
    if os.path.exists("/tmp/nc-rclone.conf"):
        os.remove("/tmp/nc-rclone.conf")
PYEOF

say "Executing remote NemoChonk-95B quantization pipeline (live streaming)"
"$COLAB_BIN" exec -s "$_CLEANUP_SESS" --timeout 0 \
  --env "NC_REMOTE_RUN=${REMOTE_RUN}" \
  --env "NC_LAYERS=${LAYERS}" \
  --env "NC_BATCH=${BATCH}" \
  -f "$_CLEANUP_PY"
