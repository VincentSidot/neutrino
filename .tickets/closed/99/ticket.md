---
id: 99
title: Research [arXiv:2605.07315] LaTER: training-free latent-then-explicit test-time reasoning in Qwen4
status: CLOSED
priority: low
area: runtime
target: research-2026
depends: 67
created: 2026-12-15
---

## Description

**Paper:** *LaTER: Efficient Test-Time Reasoning via Latent Exploration and Explicit Verification* — Xuan Li et al. (May 2026)  
**arXiv:** https://arxiv.org/abs/2605.07315

### Idea
Explicit `<think>...</think>` Chain-of-Thought wastes hundreds/thousands of tokens discretizing every intermediate step. **LaTER** (training-free, validated on Qwen3-14B) performs bounded continuous **latent exploration** (feeding projected/soft hidden states directly back as input embeddings, gated by entropy and stop-token probes) before switching to explicit CoT tokens for final verification — cutting total generated tokens by **16%–32%** at equal or higher reasoning accuracy.

### Fit for `neutrino`
- Uniquely easy to prototype in `neutrino`: continuous input-embedding injection already exists in our engine from `--mmproj` (`#67`), and host/device entropy probes are trivial inside `scheduler.zig` / `session.zig`.
- Impossible to prototype cleanly in `llama.cpp` or standard vLLM without deep engine surgery.

### Experiment & Exit Criteria
- Prototype opt-in latent-step loop (`N_latent` continuous feedback steps gated on logit entropy) on Qwen4-35B-A3B.
- Measure total tokens, wall-clock latency, and answer accuracy on a math/coding reasoning eval set vs standard explicit `thinking=high`.

## Implementation & Results (2026-12-16 — **GO**, RTX 3090)

### Implementation (`0` kernel edits, `0` PTX diff, `0` overhead at rest)
- Added `src/serve/later.zig`: lazy `TokenEmbdReader` (opens `token_embd.weight` via `pread` only when `latent_steps > 0`; `0` RAM / `0` FDs at rest; supports `q5_k`/`q4_k`/`q8_0`/`f16`/`f32`), single-pass `extractTopK` (top-K probs, Shannon entropy `H`, stop-token probe `max(P(</think>), P(eos))`), and `synthesizeSoftStep` (probability-weighted top-K soft embedding `e_t = sum p_i * E[v_i]` + matching top-4 convex soft PLE `ple_t = sum w_i * PLE[v_i]`).
- Wired opt-in request fields (`latent_steps`, `latent_top_k=16`, `latent_temp=1.0`, `latent_min_entropy=0.0`, `latent_stop_prob=0.5`) and response `usage.latent_steps` across `src/serve/{common,openai,chat_http,scheduler_types,scheduler_init,scheduler}.zig`, reusing existing `flag_ext_embd` + `ext_embd_sentinel` inside `phases_graph` (`solo_mtp_eligible` bypassed cleanly during latent steps and on the transition step).

### Correctness & Empirical Findings (Qwen4-35B-A3B `IQ4_XS` + native MTP, greedy `T=0`, VRAM `21,904 MiB`)
1. **Bit-exact `k=1` sanity check** (`latent_steps=32, k=1` vs `baseline` across 8 Olympiad problems): **8/8 exact answers, 8/8 `diff = +0` total tokens** (`lat + exp == baseline_tot` on every problem), confirming zero scale/dequant/PLE mismatch vs GPU `token_embd`.
2. **Entropy early-exit trap (`v1` easy 24-problem sweep)**: setting `min_entropy = 0.05` aborted latent rollout after `1.5` steps on normal deterministic subword continuations (`"Let"` -> `"'s"`), yielding `24/24` parity with no compression. Setting `min_entropy = 0.0` (stopping on `</think>`/`eos` at `stop_prob = 0.5` or step cap) unlocks real multi-step continuous exploration.
3. **Hard Olympiad sweep (`v2`, `N=16` Python-verified problems, `SM=1875–1920 MHz`, `73–74 °C`)**:
   - `baseline (latent=0)`: `14/16` (`87.5%`), `exp=948.7`, `think=536.9`, `wall=3848 ms`
   - `LaTER-16 (k=16, T=1.0)`: `15/16` (`93.8%`), `tot=824.4` (`-13.1%`), `exp=808.4` (`-14.8%`), `wall=3301 ms` (`-14.2%`)
   - `LaTER-64 (k=16, T=1.0)`: `15/16` (`93.8%`), `tot=778.0` (`-18.0%`), `exp=714.5` (`-24.7%`), `wall=3323 ms` (`-13.6%`)
   - `LaTER-32 (k=8, T=0.6)`: **`16/16` (`100.0%`)**, `tot=848.1` (`-10.6%`), `exp=816.1` (`-14.0%`), `wall=3513 ms` (`-8.7%`)
   - `LaTER-128 (k=16, T=1.0)`: **`16/16` (`100.0%`)**, `tot=766.5` (`-19.2%`), `exp=643.0` (`-32.2%`), `wall=3472 ms` (`-9.8%`)
4. **Interleaved thermal-balanced A/B (`N=24` Olympiad problems: 16 seen + 8 unseen, rotated per problem, `SM=1875 MHz`, `74 °C`)**:
   - `baseline (latent=0)`: `22/24` (`91.7%`, unseen `8/8`), `tot=898.9`, `think=516.0`, `wall=3724 ms`
   - **`LaTER-16 (k=16, T=1.0)`**: **`23/24` (`95.8%`, unseen `8/8`)**, `tot=734.2` (**`-18.3%`**), `exp=718.2` (**`-20.1%`**), `think=348.5` (**`-32.5%`**), **`wall=2965 ms` (`-20.4%`, `1.26×` E2E even WITH native MTP!)**
   - **`LaTER-32-sharp (k=8, T=0.6)`**: **`24/24` (`100.0%`, unseen `8/8`)**, `tot=757.3` (**`-15.8%`**), `exp=725.3` (**`-19.3%`**), `think=348.4`, **`wall=3148 ms` (`-15.5%`, `1.18×`)**
   - `LaTER-64 (k=16, T=1.0)`: `22/24` (`91.7%`, unseen `7/8`), `tot=745.6` (`-17.1%`), `exp=682.5` (`-24.1%`), `wall=3200 ms` (`-14.1%`)

### Recommended Settings
- Fast & accurate default: `latent_steps: 16` (`top_k=16, temp=1.0, min_entropy=0.0, stop_prob=0.5`) — `-20.4%` wall-clock latency (`1.26×`) and `+4.1 pp` accuracy.
- Max accuracy: `latent_steps: 32, latent_top_k: 8, latent_temp: 0.6` — `24/24` (`+8.3 pp`) and `-15.5%` wall-clock latency.

## Log

- 2026-12-15 created (OPEN)
- 2026-12-16 OPEN -> CLOSED: GO: opt-in training-free LaTER (src/serve/later.zig, 0 PTX diff); 3090 24-problem Olympiad A/B: LaTER-16 23/24 (+4.1pp) -20.4% wall-clock (1.26x w/ MTP), LaTER-32-sharp 24/24 (100%) -15.5% wall-clock

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
