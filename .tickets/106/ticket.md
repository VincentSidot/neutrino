---
id: 106
title: Research: next-gen expressive FR/EN TTS evaluation (Qwen3-TTS 1.7B-CustomVoice + LoRA vs Fish Audio S2-Pro vs VoXtream3)
status: OPEN
priority: low
area: audio
target: research-2026
created: 2026-12-15
---

## Description

Evaluate whether a BPE Speech-LLM TTS (no `espeak-ng`) justifies a second TTS backend in `neutrino` vs hardening our existing VoXtream3 + Mimi engine (`#104` FR/EN diction + `#105` multi-style `.vxp`), specifically for **French + English tech code-switching**, **vocal expressivity / paralinguistics**, and **real-time RTX 3090 co-residency** alongside Qwen4-35B-A3B.

### Candidates

1. **`Qwen3-TTS-12Hz-1.7B-CustomVoice` (+ light speaker LoRA)** — Apache 2.0
   - **Architecture**: Dual-AR (Qwen3 backbone, GQA/RoPE/SwiGLU — reuses `neutrino` primitives) + causal 12 Hz discrete audio tokenizer (no DiT).
   - **Footprint & latency**: `~1.1–1.8 GiB` (Q4/Q8), `~60–90 ms` PCIe swap, true word-level Dual-Track input streaming (`~97 ms` TTFA).
   - **Critical gotcha (Base vs CustomVoice)**:
     - `Qwen3-TTS-Base` supports 3 s zero-shot voice cloning, **but lacks native `Instruct` emotion control** (falls back to multi-clip prompting like VoXtream3 `#105`).
     - `Qwen3-TTS-1.7B-CustomVoice` preserves native natural-language `Instruct` emotion/style control. To add a single custom voice without losing `Instruct`, train a **light LoRA** (10–20 min clean 24 kHz audio with varied intonation, ~30 min on RTX 3090) and **merge into weights** before quantization (`0` inference overhead).
     - Community LoRA stability settings to test: low LR (`2e-6`, not `2e-5`), merge scale `~0.30–0.35` (avoids overriding `Instruct` layers), strict 24 kHz resampling, and verify `sft_12hz.py` label-shift / `text_projection` patches.
2. **`Fish Audio S2-Pro`** (`4.4B`: `4B` Slow AR + `0.4B` Fast AR) — Fish Community License (non-Apache)
   - **Strength**: Single checkpoint combining **zero-shot voice cloning** (10–30 s ref audio + `prompt_text`, KV-cached) AND **open-ended inline paralinguistic tags** (`[laugh]`, `[sigh]`, `[whisper]`, `[whisper in small voice]`, `[excited]`, `[fast pace]`) mid-sentence across 80+ languages including FR + franglais.
   - **Trade-offs**: `~3–4 GiB` VRAM (Q4/Q8), `~130–200 ms` PCIe swap under `VramArbiter` (`#88`), tighter GPU margin if Qwen4 sub-agents run concurrently, and clause-level input chunking (`+150–300 ms` perceived TTFA vs VoXtream3 word-in).
3. **Baseline: `VoXtream3 + Mimi` + `#104` + `#105`**
   - **What VoXtream3 keeps that BPE Speech-LLMs lose**:
     - Explicit monotonic phoneme pointer (`shift ∈ {0,1,2}`, hard EOS) -> virtually zero word skipping, stuttering, or end-of-turn hallucinations.
     - Surgical IPA pronunciation overrides (`#104`) for rare acronyms/project names (`neutrino`, `tau`, `QSA`, `SealKV`, `VBAR`) instead of spelling hacks.
     - Exact continuous numeric `speaking_rate` (`2.0..6.0`) without timbre distortion.
     - Tiny footprint (`~775 MiB`, `~30 ms` PCIe reload) and already validated/CUDA-graphed in `neutrino`.

### Evaluation Protocol (Python-first in `~/void`, before any `neutrino` port)
0. **Pre-requisite / ruled-out candidates**:
   - Polish VoXtream3 baseline first (`#109`).
   - `Zyphra/ZONOS3-Mini` was already evaluated previously and ruled out (weaker than `Qwen3-TTS` on FR quality).
   - Zero-shot voice cloning is **not mandatory**: a lightweight single-speaker LoRA merged at 0 inference overhead is acceptable and preferred for timbre stability + full `Instruct` expressivity.
1. **Stage 1 (Python stack, zero LoRA)**: validate `Qwen3-TTS-12Hz-1.7B-CustomVoice` (and optionally `0.6B`) on the 10-sentence FR+EN technical & conversational suite to prove `Instruct` emotional control, FR/franglais diction, and streaming TTFA.
2. **Stage 2 (Python stack, light single-speaker LoRA)**: train a light LoRA (10–20 min clean 24 kHz audio, `lr=2e-6`, merge scale `~0.30–0.35`) and verify timbre lock + intact `Instruct` control.
3. **10-sentence FR+EN technical & conversational test suite**:
   - Dense franglais (`commit`, `kernel CUDA`, `KV-cache`, `benchmark`, `streaming`, `neutrino`, `tau`, `22 GiB`, `185.6 tok/s`).
   - Emotional turns (`calm`, `warm`, `excited`, `serious`, plus inline `[laugh]` / `[sigh]` / `[whisper]` on Fish S2-Pro and equivalent `Instruct` prompts on Qwen3-TTS).
2. **Measure & compare by ear + numbers**:
   - Prononciation FR/EN & absence d’artefacts/sauts de mots.
   - Expressivité et stabilité du timbre sur 5+ tours consécutifs.
   - TTFA (first audio chunk), RTF sur RTX 3090, pic VRAM, et faisabilité de portage pur Zig NVPTX (complexité du décodeur codec audio).
3. **Decision gate**:
   - Keep VoXtream3 + `#104`/`#105` as default if the quality gap doesn't justify VRAM/latency/porting cost, OR greenlight a dedicated Zig backend ticket for the winner (`Qwen3-TTS 1.7B` or `Fish S2-Pro`).

### Related tickets
- `#104` (VoXtream3 FR/EN diction & IPA lexicon)
- `#105` (VoXtream3 multi-style `.vxp` LRU prefix KV cache)
- `#88` (`VramArbiter` v2 — ephemeral swap budget if a larger TTS backend is added)

## Log

- 2026-12-15 created (OPEN)

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
