---
id: 186
title: Runtime DiT LoRA and LoKr support for Ideogram 4.6 and Qwen-Image-2.1
status: CLOSED
priority: medium
area: image_gen
target: ideogram46,qwen_image21
created: 2026-12-29
---

## Description

Add ephemeral runtime DiT adapter support for **Ideogram 4.6** (`lora_A/B` standard LoRA + LyCORIS **LoKr**) and extend **Qwen-Image-2.1**'s existing runtime LoRA support to also handle **LoKr** adapters via a shared engine.

Text Encoder LoRAs (e.g. `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`, intended for Magic Prompt LLM rewriting) are explicitly **out of scope**.

## Context & Findings

- **Ideogram 4.6 DiT** (`src/image_gen/ideogram46.zig`, 34 layers) uses `int8_convrot` (`groupsize = 256`) on all 6 block projections (`adaln_modulation`, `attention.qkv`, `attention.o`, `feed_forward.w1/w3/w2`) with input dimensions `512`, `4608`, `12288` (all exact multiples of `256`).
  - Standard low-rank LoRA (`lora_A`/`lora_B` / `lora_down`/`lora_up`) reuses `ditLoraDownI8Bf16` + `ditLoraUpAddBf16` (`src/image_gen/kernels.zig`) and CPU ConvRot `H_256` (`rotateAndPackABf16`) directly with zero new CUDA kernels.
- **LoKr in the wild** (e.g. `/home/vsidot/probe/ComfyUI/models/loras/ideogram46/Realism_Engine_Ideogram_4_6_V1.safetensors`, `1.12 GiB`, `ai-toolkit 0.14.1`):
  - Full-matrix LoKr uses `lokr_w1 [p1, q1]` (e.g. `[4, 4]`) and `lokr_w2 [M/p1, K/q1]` (`alpha = 1e10` BF16 -> `scale = strength`); factorized LoKr uses `lokr_w1_a/b` and/or `lokr_w2_a/b`.
  - For Ideogram 4.6, `K/4` (`128` for `adaln_mod`, `1152` for `qkv/o/w1/w3`) is not a multiple of `256`, so ConvRot `H_256` cannot be absorbed into `w2`, and materializing `kron(w1, w2)` is infeasible (`16x` larger = `18 GiB`).
  - Instead, apply the Kronecker delta factorized on unrotated `f32` activations:
    1. `T[N * q1, p2] = reshape(x, [N * q1, q2]) @ w2^T` using existing `launchBf16Gemm` (all `p2, q2` are multiples of `16` on both Ideogram 4.6 and Qwen-Image-2.1; for factorized `w2_a/w2_b`, run two small BF16 GEMMs).
    2. `out[n, i, j] += scale * gate? * sum_k w1[i, k] * T[n, k, j]` via one shared `ditLokrContractAdd` kernel supporting `epilogue = 0` (direct add) and `epilogue = 1` (prefix/target gated add for Qwen-Image-2.1 `to_out`/`mlp_out`).
  - Unrotated `f32` activations can be captured into already-free scratch buffers (`off_q`/`off_ff1` on Ideogram 4.6; `sc.attn_out`/`sc.q_dev`/`sc.gate_up_dev` on Qwen-Image-2.1) at `0 MiB` extra VRAM.
- **Host file-size budget (`<= 1500 L`)**: `pipeline.zig` (`1488 L`), `qwen_image21.zig` (`1491 L`), and `ideogram46.zig` (`1367 L`) are near the ceiling — keep shared LoRA/LoKr logic in dedicated modules (`src/image_gen/lora*.zig`) and extract small helpers to `pipeline_helpers.zig` as needed.

## Wanted

1. **Shared LoRA + LoKr engine** (`src/image_gen/lora.zig` + helper module):
   - Parse standard LoRA (`lora_A/B`, `lora_down/up`, `alpha`) and LoKr (full-matrix `lokr_w1/w2` and factorized `lokr_w1_a/b`, `lokr_w2_a/b`, `alpha`) for both `Qwen-Image-2.1` (`transformer_blocks.{0..31}.*`) and `Ideogram-4.6` (`layers.{0..33}.*`).
   - Support up to `max_loras = 4` canonically sorted adapters (including mixing LoRA + LoKr in one request) with `0 MiB` VRAM at rest.
2. **GPU execution**:
   - Add `ditLokrContractAdd` (epilogue `0` and `1`) and optional unrotated `f32` save paths in `dit_rms_scale_convrot` / `dit_mod_ln_convrot` / `dit_swiglu_convrot` / `llm_swiglu_sep_convrot` (active only when a LoKr is loaded; zero overhead when none is active).
   - Wire `loadSessionWithLoras`, `sampleBatchWithLoras`, and `estimateSessionVramBytes` (weights + LoRA/LoKr scratch) in both `Ideogram46Dit` and `QwenImage21Dit`.
3. **Pipeline, VRAM preflight & HTTP/Catalog**:
   - Set `.supports_lora = true` on `Ideogram46Pipeline` and include LoRA/LoKr weight + scratch bytes in `vram_plan` preflight and `VramArbiter` leases.
   - Generalize `LoraCatalog` (`src/serve/lora_catalog.zig`) and `src/serve/image_http.zig` from `compatible_qwen21: bool` to per-family model compatibility so `GET /v1/images/loras?model=ideogram-4.6` and `lora_wrong_model` validation work cleanly for both models.

## Done when

- Unit tests cover Ideogram 4.6 + Qwen-Image-2.1 key parsing (LoRA + LoKr full & factorized), Kronecker CPU reference math (`cos > 0.999` vs dense `kron(w1, w2)`), and catalog model-family filtering.
- GPU parity checks pass for:
  - `strength = 0.0` bit-exact with no-adapter baseline on both models.
  - Multi-adapter commutativity (`A+B == B+A`).
  - `Realism_Engine_Ideogram_4_6_V1.safetensors` on Ideogram 4.6 matching ComfyUI reference (`cos > 0.99` on single-step / latent parity) with `0 MiB` VRAM leak after request completion.
- `zig build qa` (lint 0 warnings, `<= 1500 L` file budget, unit tests) passes cleanly.

## Log

- 2026-12-29 created (OPEN)
- 2026-12-29 note: Implemented #186 end-to-end: (1) Added 0-spill GPU kernels ditDequantInvConvrot256 (STL=0, LDL=0, STG.E.128=2) and ditLokrContractAdd (STL=0, LDL=0, epilogue 0 ungated + epilogue 1 prefix/target gated) in src/image_gen/kernels.zig + launch helpers in src/image_gen/root.zig; (2) Created shared multi-architecture LoRA + LyCORIS LoKr (full-matrix lokr_w1/w2 and factorized lokr_w1_a/b, lokr_w2_a/b) parser/packer in src/image_gen/lora_lokr.zig + generalized src/image_gen/lora.zig for both Qwen-Image-2.1 (32L) and Ideogram 4.6 (34L); (3) Wired runtime LoRA + LoKr into Ideogram46Dit (all 6 projs: adaln_mod, qkv, o, w1, w3, w2), QwenImage21Dit (all 6 projs with gated epilogue=1 on to_out/mlp_out), Ideogram46Pipeline (.supports_lora=true + full VRAM preflight/VramArbiter accounting), LoraCatalog (per-family Qwen-Image-2.1 / Ideogram-4.6 filtering), and image_http.zig. GPU verified on RTX 3090 (1935 MHz, 70 C): ditDequantInvConvrot256 roundtrip cos=0.999974; launchDitLokrDelta gated epilogue=1 full cos=1.000000, factorized cos=1.000000; Ideogram 4.6 + Realism_Engine_Ideogram_4_6_V1.safetensors (1.12 GiB full-matrix LoKr, 204 projs) strength=0.0 bit-exact, 1-step parity vs ComfyUI golden cos=0.999282 (vs base 0.982723), 1024x1024 12-step E2E DiT+LoKr=20347.4 ms with 0.00 MiB VRAM leak.
- 2026-12-29 OPEN -> CLOSED

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
