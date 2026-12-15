---
id: 92
title: Specialize hot-path runtime data structures (sampler SIMD+min-heap, BPE u64 pair table, RadixPageCache SoA/intrusive/leaves, ElasticMoE lazy decay+bitsets, hub SPSC byte ring)
status: CLOSED
priority: medium
area: perf
target: lot16-runtime-ds
created: 2026-12-15
---

## Description

Specialize 5 hot-path CPU data structures in `neutrino` identified during the 2026-12-15 architecture & data-structure audit to eliminate quadratic scans, cache-unfriendly AoS layouts, and per-token host overhead (complements allocator work in `#77`).

### Targets & Expected Gains

1. **Stochastic Sampler Top-K (`src/serve/sampler.zig:175-207`)** — *highest immediate win*
   - **Current**: when `top_k == 0` (`top_p` only, OpenAI default → `k_limit = 1024`), every insertion into top-1024 (~5,600 insertions over `248,320` logits) performs an `O(K)` linear scan over all 1,024 entries (~5.7M comparisons/token on the GPU scheduler thread).
   - **Specialization**: replace the unordered shortlist with an in-place stack **binary min-heap** (`siftDown` = ~10 comparisons vs 1,024, **~100× fewer ops**) + **`@Vector(8, f32)` SIMD threshold skip** (`@reduce(.Or, v > @splat(min_val))` rejects ~98% of blocks in 2 instructions).
   - **Target**: `< 30 us/tok` at `top_k = 0, top_p = 0.95` (vs ~1–3 ms), bit-exact identical sampled tokens for any fixed seed.

2. **BPE Tokenizer Merge Table (`src/tokenizer/root.zig:168-170, 1132-1150`)**
   - **Current**: `lookupPairRank()` concatenates `lhs ++ " " ++ rhs` into `key_buf` and hashes strings in `merge_ranks: StringHashMapUnmanaged(u32)` on every candidate pair, followed by a second `bpe_to_id.get(sym)` lookup per emitted token.
   - **Specialization**: pre-compile merge rules at load time into an integer hash table `AutoHashMapUnmanaged(u64, MergeVal)` keyed by `(@as(u64, left_id) << 32) | right_id -> { rank: u32, merged_id: u32 }` + direct `[256]u32` byte-to-id table.
   - **Target**: `3–5×` faster tokenization on 76k–150k token prompts, zero string concatenation during BPE merge, bit-exact token IDs vs `test-qwen4-tokenizer`.

3. **Radix KV Page Cache (`src/serve/page_cache.zig:227-520`)**
   - **Current**:
     - `evictNamespace()` (`L478-499`) is **`O(N²)`** (re-scans `nodes.items[1..]` from index 1 for every evicted leaf).
     - `evictOneLeaf()` (`L458-473`) scans all `<= 16,384` nodes instead of only leaf nodes.
     - `Node` is a `~340 B` AoS struct mixing cold `tokens: [64]u32` (`256 B`) with hot metadata (`24 B`), plus a heap-allocated `children: ArrayList(u32)` per node even though `> 95%` of nodes have `<= 1` child.
   - **Specialization**:
     - **SoA hot/cold split**: move `tokens: [][64]u32` into a parallel array (`NodeMeta` drops from `~340 B` → `~48 B`, 7× higher L1/L2 density).
     - **Intrusive children (`first_child / next_sibling: u32`)** (0 per-node heap allocations) + optional `(parent_idx, block_hash) -> child_idx` hash index for `O(1)` `matchPrefix` under high fork fan-out.
     - **Compact leaf index (`leaves: ArrayList(u32)`)**: `evictOneLeaf` becomes `O(L)` over leaves only, and `evictNamespace` becomes **`O(K)`** via bottom-up parent propagation.

4. **Elastic MoE Cache Tracker (`src/serve/elastic_moe.zig:134-260`)**
   - **Current**: `decayLayer()` multiplies `40 × 256 = 10,240` floats every token; victim selection linearly scans all 256 experts across 3 arrays.
   - **Specialization**: **lazy exponential scaling** (`add_weight *= 1/decay`, renormalize layer only every ~1,000 tokens → `O(1)` per-token decay) + per-layer `[4]u64` bitsets (`resident_mask`, `window_mask`, `32 B/layer`) iterated via `@ctz`.

5. **Multi-Client Token Delta Channel (`src/serve/hub.zig:73-119`)**
   - **Current**: `ArrayList(DeltaItem)` with heap-duped `[]u8` per token across GPU and HTTP threads.
   - **Specialization**: fixed-capacity contiguous **SPSC byte ring** (`8–16 KiB` inline/pre-allocated per `Channel`, `[kind: u8, len: u16, bytes...]`, heap fallback only for oversized deltas) with single-copy batch drain into the SSE writer.

### Exit Criteria
- Micro-benchmark numbers (before/after) logged for each of the 5 items (`sampler` @ 248k logits, `tokenizer` @ 100k-tok prompt, `page_cache` @ 16k nodes / namespace evict, `elastic_moe` tracker, `hub` channel throughput).
- **100% bit-exact parity** on `zig build test`, `test-qwen4-tokenizer`, and `tools/check.py --model qwen4` (including fixed-seed stochastic sampling tests and multi-client/prefix-cache/elastic suites).
- Zero leaks verified under `std.testing.allocator`.

## Log

- 2026-12-15 created (OPEN)
- 2026-12-15 note: Starting #92: specializing all 5 hot-path data structures (sampler, tokenizer, page_cache, elastic_moe, hub)
- 2026-12-15 IN_PROGRESS -> CLOSED: All 5 hot-path DS specializations implemented, benchmarked (ReleaseFast), and bit-exact verified (0 PTX diff, lint 0 warnings, tools/check.py --model qwen4 + test-qwen4-scheduler Phases 1-5 100% bit-exact, 0 leaks): (1) sampler.zig SIMD @Vector(8,f32)+8B branchless min-heap: top_k=0/top_p=0.95 5199.96->469.37 us/tok (11.1x, -4.73 ms/tok), top_k=40 174.19->28.49 us/tok (6.1x), exact checksums; (2) tokenizer/root.zig u64 merge table+[256]u32+stack fast paths+EncodeScratch: 157.5k tok encode 34.69->10.54 ms (3.29x, 14.94 M tok/s), bit-exact FNV & test-qwen4-tokenizer; (3) page_cache.zig 56B NodeMeta SoA+intrusive children+child_index+leaves: @16k nodes evictNamespace(2000) 52.05->0.09 ms (578x, O(N^2)->O(L+K)), evictOneLeaf x1000 29.98->0.40 ms (75x), 0 per-node heap allocs; (4) elastic_moe.zig O(1) lazy exponential decay+[4]u64 @ctz bitsets: 26.23->7.64 us/tok (3.44x), 100% identical victims; (5) hub.zig Channel 16 KiB inline framed byte buffer: 200k tokens 2.96->0.33 ms (9.0x), 0 heap allocs/token.
- 2026-12-15 post-close live RTX 3090 A/B (`solo-32k` + MTP `blk.40`, `Swift-Qwen4-35B-A3B-IQ4_XS`, 128 tok, warm `ple=mmap`, `21598 MiB`, `seed=42`, `ecb00bf` -> `364ad3d`): greedy control `283.5 -> 284.2 tok/s` (`1.00x`, 1905–1920 MHz, 50–53 °C, bit-exact); stochastic `top_k=40, temp=1.0, top_p=0.95` `271.0 -> 285.4 tok/s` (`+14.4 tok/s`, `+5.3%`, 1920–1935 MHz, bit-exact, matches greedy speed); stochastic `top_k=0, temp=1.0, top_p=0.95` `159.9 -> 263.5 tok/s` (`+103.6 tok/s`, `1.65x`, both at 1950 MHz / 50–51 °C, bit-exact).

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
