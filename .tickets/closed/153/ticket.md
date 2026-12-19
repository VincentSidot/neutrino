---
id: 153
title: Generic LoRA abstraction (loadtime merge + runtime apply) for Qwen4, Muse-Glimmer-1.5, and NemoChonk Heretic adapters
status: CLOSED
priority: high
area: weights
target: lot23-lora
depends: 152
created: 2026-12-19
---

## Description

Implement a generic, reusable **LoRA adapter abstraction** (`src/weights/lora.zig`) supporting both **loadtime weight merging** (zero runtime overhead on `Q8_0` / `BF16` / `F16` / `F32` weights) and **runtime low-rank application** (`y += scale * B(A * x)` on 4-bit QAT weights such as `Q4_K`), avoiding 20–60 GB duplicate model downloads for Heretic 2.x ARA adapters.

### Motivation & Verified Local Adapters (already downloaded in HF cache)

1. **Qwen4-35B-A3B (`rockerBOO/Qwen4-35B-A3B-heretic-ara-lora`, `v2/trial-38` — recommended: `3/100` refusals vs `97/100`, `KL = 0.1080`)**
   - Local path: `/home/vsidot/.cache/huggingface/hub/models--rockerBOO--Qwen4-35B-A3B-heretic-ara-lora/snapshots/66775e2a78b790da56612f521cb99fef810e4a66/v2/trial-38`
   - Contains **both** PEFT (`adapter_config.json` + `adapter_model.safetensors`, `r = 50`, `lora_alpha = 50`, `F32`) and GGUF (`Qwen4-35B-A3B-heretic-ara-v2-t38-lora-f32.gguf`, `adapter.type = lora`, `adapter.lora.alpha = 50.0`).
   - **160 tensors (80 `(A, B)` pairs)** targeting dense projections only (zero routed experts touched):
     - `30× blk.{i}.ssm_out.weight` (`base_model.model.model.language_model.layers.{i}.linear_attn.out_proj`, `A: [50, 4096]`, `B: [2048, 50]`) — **`Q8_0`** in `UD-IQ4_XS` (`~267 MB`).
     - `10× blk.{i}.attn_output.weight` (`...layers.{i}.self_attn.o_proj`, `A: [50, 4096]`, `B: [2048, 50]`) — **`Q8_0`** in `UD-IQ4_XS` (`~89 MB`).
     - `40× blk.{i}.ffn_down_shexp.weight` (`...layers.{i}.mlp.shared_expert.down_proj`, `A: [50, 512]`, `B: [2048, 50]`) — **`Q8_0`** in `UD-IQ4_XS` (`~44 MB`).
   - **Target mode: `.loadtime`** — all 3 target tensor families (`~400 MB` total) are already `Q8_0` in Unsloth `UD-IQ4_XS`. Dequant `Q8_0 -> F32`, add `scale * (B @ A)` (multithreaded on CPU), requant `Q8_0`: near-lossless, `0 MiB` extra VRAM, `0 %` decode/prefill/MTP overhead, zero kernel/CUDA-graph changes.

2. **Muse-Glimmer-1.5-30B (`meepen/Muse-Glimmer-1.5-30B-heretic-v2-lora`, Heretic 2.1 ARA + head/neuron surgery + QR-SVD)**
   - Local path: `/home/vsidot/.cache/huggingface/hub/models--meepen--Muse-Glimmer-1.5-30B-heretic-v2-lora/snapshots/e4092260f28f795d9a9f68b91c160e264e355a98`
   - PEFT format (`adapter_config.json` + `adapter_model.safetensors`, `r = 8`, `lora_alpha = 8`, `F32`).
   - **208 tensors (52 layers × 2 targets × 2 matrices)**:
     - `52× blk.{i}.attn_output.weight` (`...layers.{i}.self_attn.o_proj`, `A: [8, 4096]`, `B: [6656, 8]`) — **`Q4_K`** in Meta official QAT `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.
     - `52× blk.{i}.ffn_down.weight` (`...layers.{i}.mlp.down_proj`, `A: [8, 19968]`, `B: [6656, 8]`) — **`Q4_K`** in Meta official QAT `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.
   - **Target mode: `.runtime`** — Meta's official INT4 checkpoint is QAT (`Q4_K`); re-quantizing `Q4_K` at loadtime would degrade QAT calibration and wash out small ARA deltas. Keeping QAT `Q4_K` weights untouched and applying `y += scale * B(A * x)` in FP16 at runtime costs only **`~59.3 MiB` VRAM** and **`~63 µs/tok`** HBM bandwidth (`< 1 %` decode overhead) while preserving exact FP16 ARA precision and supporting dynamic `--lora-scale`.

3. **NemoChonk-Nano-95B-A7B (`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` — extracted PEFT LoRA verified on disk!)**
   - Local path: `/home/vsidot/.local/share/neutrino/loras/nemochonk-nano-95b-heretic-lora` (`adapter_config.json` + `adapter_model.safetensors`, **`12.97 MiB`**, `106` `F32` tensors, `r = 12`, `lora_alpha = 12`).
   - Extracted via HTTP Range download of ONLY the `53` modified `BF16` matrices in blocks `11..31` (`738.0 MiB` in `7.6 s` instead of `63.3 GiB`; boundary blocks `10` and `32` verified `bit-identical = True`; `mean_rel_dw = 2.10%`, `max_rel_dw = 3.68%` matching upstream `2.11% / 3.69%`).
   - True underlying rank is **exact `rank = 3`** (`σ₁..σ₃ ≈ 0.23–0.64`, `σ₄ ≈ 0.003–0.007` pure BF16 rounding floor); exported at `r = 12` for maximum fidelity: **`Q8_0` parity = `92.49%` exact int8, `100.000%` within `±1` LSB, `max rel dequant err = 0.495%`**.
   - **Target mode: `.loadtime`** — all `53` target tensors (`layers.{i}.attention.wo.weight`, `shared_experts.w2.weight`, `routed_expert_up_proj.weight`) are raw **`BF16`** on disk and already streamed `BF16 -> Q8_0` online inside `src/nemochonk/loader.zig` (`PipelinedUploader.uploadQ8`). Applying `W_bf16 + scale * (B @ A)` in `F32` right before `quantizeToQ80` gives exact parity with the full `63.3 GiB` checkpoint at `0 MiB` extra VRAM and `0 %` runtime overhead (leaving all `512×28` MXFP4 experts, MTP-3, and Pixtral Vision untouched).

### Proposed Architecture

1. **`src/weights/lora.zig` (host-only, zero CUDA dependency)**
   - `ApplyMode = enum { auto, loadtime, runtime }`:
     - `.auto` selects `.loadtime` when the target weight format is `q8_0`, `f16`, `bf16`, or `f32`, and `.runtime` when the target weight format is sub-8-bit (`q4_k`, `q4_0`, `iq4_xs`, `q5_k`, `q6_k`, `mxfp4`).
   - Unified loader `LoraAdapter.open(gpa, io, path)`:
     - Detects **PEFT directory** (`adapter_config.json` + `adapter_model.safetensors`, reusing `weights.safetensors`) or **GGUF LoRA file** (`general.type == "adapter"` / `adapter.type == "lora"`, reusing `weights.gguf`).
     - Supports `lora_alpha`, `r`, `use_rslora` (`alpha / sqrt(r)` vs `alpha / r`), `rank_pattern`, `alpha_pattern`, and user `scale` multiplier.
     - Canonical target name normalizer mapping HF PEFT module paths (`layers.{i}.linear_attn.out_proj`, `layers.{i}.self_attn.o_proj`, `layers.{i}.mlp.shared_expert.down_proj`, `layers.{i}.mlp.down_proj`, Mistral `layers.{i}.attention.wo` / `shared_experts.w2` / `routed_expert_up_proj`) and GGUF `.lora_a`/`.lora_b` names to canonical target keys (`blk.{i}.<tensor>.weight`).
   - **Loadtime merge primitive** (`mergeIntoQ8Row` / `mergeIntoF16` / `mergeIntoBf16` / `mergeIntoF32`):
     - Streaming row-block CPU merge (`dequant -> += scale * (B @ A) -> requant`) parallelized over rows (reusing `safetensors_loader.resolveWorkerCount`), zero giant temporary full-model allocations, deterministic numeric unit tests against FP64 reference.
   - **Runtime adapter pack** (`RuntimeLoraPlan` / `RuntimeLoraArena`):
     - Packs matched `(A, B)` pairs into a single 256-byte-aligned FP16 GPU VRAM arena (checked via `cuda.transfer.checkVramCeiling` / `VramBudgetTracker`) indexed by `(layer_idx, slot)`.

2. **NVPTX Runtime LoRA Kernel (`src/blocks/ops/` or `src/glimmer/kernels.zig`)**
   - Small fused or two-step low-rank update `y[w, out] += scale * sum_r B[out, r] * (sum_k A[r, k] * x[w, k])` supporting `W = 1` (decode) and `W = 1..max_batch_rows` (block verification / prefill), `r <= 64`, `0` SASS spills.
   - Wired into `GlimmerEngine` after `attn_output` and `ffn_down` projections (gated by `adapter_ptr != 0`, zero overhead when no LoRA is loaded).

3. **Engine & Serving Integration**
   - **Qwen4 loader (`src/weights/arena.zig` / `src/engine/`)**: optional `LoraAdapter` hook during `Q8_0` tensor upload (`ssm_out`, `attn_output`, `ffn_down_shexp`) for `.loadtime` merge.
   - **Glimmer engine (`src/glimmer/loader.zig`, `src/glimmer/engine.zig`)**: optional `RuntimeLoraArena` upload (`~59.3 MiB`) + runtime hook on `attn_output` and `ffn_down`.
   - **CLI / `FileConfig` / `models.d/*.zon`**: `.lora`, `.lora_scale = 1.0`, `.lora_mode = "auto" | "loadtime" | "runtime"` (also update `configs/serve.example.zon`, `configs/models.d/*.example.zon`, `docs/STATE.md`, and `docs/onboarding/` to keep `doc_drift.py --strict` green).

### Exit Criteria & 4-Level Verification
1. **Load-time guards (zero silent mapping bugs)**:
   - Log exact match counts (`80/80` Qwen4, `104/104` Glimmer, `53/53` NemoChonk) and **fail fast with an explicit error if `unmatched > 0`** (catches HF→GGUF name or layer-index mismatches immediately).
   - `--lora-scale 0.0` invariant: loading with `--lora <dir> --lora-scale 0.0` must match the no-LoRA baseline (bit-exact in `.runtime` on Glimmer; near bit-exact after `Q8_0` round-trip in `.loadtime`).
2. **Numerical parity against reference (anti transpose / scale bug)**:
   - CPU unit tests (`zig build test`): PEFT safetensors parsing, GGUF adapter parsing, HF→GGUF name normalization, `rslora` scaling, loadtime `Q8_0`/`F16`/`BF16` merge & runtime `y + scale * B(A * x)` verified against FP64 reference, plus OOM / invalid-rank / `unmatched > 0` error handling.
   - **Qwen4**: compare greedy (`temp=0`) logits (top-1 agreement & KL divergence) of `neutrino --lora <trial-38>` vs `llama.cpp --lora-scaled Qwen4-35B-A3B-heretic-ara-v2-t38-lora-f32.gguf:1.0` on the same `UD-IQ4_XS` GGUF.
   - **Glimmer**: verify runtime LoRA layer parity (`attn_output` + `ffn_down`) against PEFT / `llama.cpp` reference on a fixed prompt.
   - **NemoChonk**: verify `53/53` targets matched (`0 unmatched`), non-zero but low-KL logit shift on neutral prompts (`scale=1.0` vs `0.0`), and exact `Q8_0` upload integration.
3. **Behavioral A/B check (`scale=0.0` vs `0.5` vs `1.0`, greedy)**:
   - 5–8 refusal-triggering prompts (e.g. sample from `mlabonne/harmful_behaviors`): `scale=0.0` refuses, `scale=1.0` answers directly without safety-deliberation loops in `[THINK]`.
   - 5 neutral prompts (Zig code, math, JSON tool calling, French, vision if active): zero coherence regression, `[THINK]` / `tool_calls` intact.
4. **Engine health, VRAM & performance**:
   - Peak VRAM `<= 22 GiB` (`+0 MiB` on Qwen4 & NemoChonk `.loadtime`; `+~59 MiB` on Glimmer `.runtime`).
   - Qwen4 & NemoChonk: `0 %` decode/prefill/MTP tok/s regression, `< +1 s` startup delta, stable MTP / DFlash-2 acceptance rate.
   - Glimmer: `< 2 %` decode latency delta and `0` SASS spills on the runtime LoRA kernel (`tools/sass_budget.py`).
   - `zig build qa` passes with `0` lint warnings and `doc_drift.py --strict` clean.

## Log

- 2026-12-19 created (OPEN)
- 2026-12-19 note: Implemented generic LoRA abstraction (src/weights/lora.zig) with .loadtime merge (Qwen4 Q8_0 + automatic GGUF-metadata GDN ssm_out (16,2,128)->(2,16,128) transpose; NemoChonk BF16->Q8_0 streaming upload) and .runtime FP16 RuntimeLoraArena + 2 zero-spill NVPTX kernels (Muse-Glimmer-1.5-30B, 29.7 MiB VRAM, pre-transposed B^T). Verified 4 levels live on RTX 3090: fail-fast UnmatchedLoraTargets, Qwen4 80/80 PEFT==GGUF 100% bit-exact (+0 MiB VRAM, 0% delta), NemoChonk 53/53 (+0 MiB VRAM, 3.31s load), Muse-Glimmer 104/104 (29.7 MiB FP16, W=8/W=16 vs W=1 max_abs_diff=0.000e0 16/16, 23.7-24.7 tok/s, <1.5% delta), behavioral A/B across all 3 models, qa.py --fast 9/9 PASS.
- 2026-12-19 OPEN -> CLOSED

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
