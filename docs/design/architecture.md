# Architecture (roadmap step 1) — design proposal

Status: **proposal, nothing implemented.** To be discussed before any code is
written. Zig snippets are illustrative; names are not final.

How claims are marked:

- **[ref]** read in a reference code base on 2026-11-22 (llama.cpp `690b87d88`,
  Strata engine sources) by a reader agent; file:line pointers are in the
  session notes, not repeated here. Re-check before relying on a detail.
- **[probe]** verified by a compile-only scratch experiment (Zig 0.17.1,
  `ptxas`/`cuobjdump` 13.4, no GPU run).
- **[est]** estimated by hand from the GGUF tensor table. Not measured.

## 1. What the references say, and what it forces

Facts that shaped the design. Details of the model are in
`docs/models/inkling-2-mini.md`; only what constrains the architecture is here.

1. **A layer visit is not "residual + attention + FFN".** [ref] One Inkling
   visit reads a *stack* of earlier depth states (attn-res mix over
   `blocks + [cur]`), may start a new residual stream (`layer % 6 == 0`), and on
   loop passes 2 and 3 mixes in *messages* computed from the previous pass
   (`ctrl_down/gain/forget` on the Q, K, V and FFN inputs). Each pass restarts
   from the prelude output. So a model description needs named step-scoped
   buffers and pass-dependent structure, not just a chain of layers.
2. **Weights are per physical layer, state is per visit.** [ref] 24 weight sets,
   48 state slots (KV + conv history), 8 of them global. The reference numbers
   slots `il = layer` on pass 1 and `24 + (pass-1)*12 + (layer-6)` after.
3. **The default GGUF holds ten tensor formats, and no MXFP8.** [ref] Experts are
   NVFP4 only for layers 0-19 (with a separate per-expert `.scale` tensor);
   layers 20-23 are Q5_K / Q4_K / IQ4_XS (gate_up) and Q5_0 / IQ4_NL (down).
   Dense weights are mostly Q8_0 with Q6_K and Q5_K scattered irregularly across
   layers; `output` is Q6_K; small tensors are F32 or BF16. This differs from
   the model doc (see §9).
4. **The best existing engine stops at ~980 kernels per token.** [ref] Strata
   hand-fuses into ~16-26 kernels per visit, replays them as one CUDA graph, and
   keeps step metadata (position, token) in device buffers so one graph serves
   every position. It has no grid barrier, no persistent kernel, and resolves
   weight pointers by string on the host at capture time. Its "doorbell" is a
   mapped-memory handshake for CPU-offloaded experts, not a scheduler.
5. **Zig can generate the three fusion levels from one comptime description.**
   [probe] Generic kernels exported from a `comptime` loop with `@export`, an
   `inline for` over an op list, and a table-driven loop with
   `switch (variant) { inline … }` all compile to valid PTX and assemble. Also
   confirmed: `@Vector(4, u32)` load → `LDG.E.128`; `addrspace(.shared)` →
   `STS/LDS`; inline `bar.sync`; `@atomicRmw` → `ATOMG`; `f16` widen →
   `cvt.f32.f16`; `a * b + c` stays `FMUL` + `FADD`. One warning: a `.seq_cst`
   `@atomicLoad` emits `MEMBAR.SC.SYS` per load, too heavy for a barrier spin
   loop; barriers will need inline PTX or weaker orderings.

Budget, computed from the description bound to the default GGUF
(`zig build run -- budget`, f16 KV, one row; added 2026-11-22, replaces the
hand estimate of the first draft):

| Context | Read per token | of which KV | Ceiling at 936 GB/s |
|---|---|---|---|
| 1 | 3.77 GB | 0.00 GB | 248 tok/s |
| 1024 | 3.97 GB | 0.20 GB | 236 tok/s |
| 21 000 | 4.62 GB | 0.86 GB | 202 tok/s |
| 84 000 | 6.69 GB | 2.92 GB | 140 tok/s |

Weights are 3.76 GB of it: NVFP4 experts 42 %, Q8_0 34 %, Q6_K 12 % (mostly
the output head), F32 8 % (loop controllers, router), the five tail formats
4 %. This is above the "~3 GB, ~300 tok/s" the project started from. It counts
weight and KV reads only (no activations, no KV writes), so the true ceiling is
slightly lower still. At 236 tok/s a layer visit has ~88 µs.

## 2. Vocabulary

| Term | Meaning |
|---|---|
| **op** | Smallest computation whose output the reference can dump (a *tap*). Unit of validation. |
| **block** | Comptime-parametrised group of ops with declared weights, state and registers (e.g. `inkling.Layer`, `Embed`, `Head`). Unit of meaning; what a model description is made of. |
| **visit** | One block instance in the flattened schedule: a block variant + a weight binding (physical layer) + a state slot + a pass index. Inkling: 48 layer visits, plus embed, head and 3 pass boundaries. |
| **variant** | A block with one concrete comptime `Config`. Distinct configs give distinct generated code; equal configs share it. |
| **register** | Named activation buffer that lives for one token step (`cur`, the depth stack, the message bank). |
| **state** | Buffer that persists across tokens, one per visit (KV, conv history). |
| **phase** | Work done by all GPU threads between two synchronisation points. Unit of fusion. |
| **plan** | Mapping of phases to kernel launches. The only thing that changes between fusion levels. |

## 3. Modules

```
src/
  root.zig            library surface
  main.zig            CLI: run | validate | bench | dump-plan | serve
  cuda/               Driver API bindings: extern decls, CUresult → error sets. No policy.
  gpu/                runtime policy on top of cuda/
    device.zig          context lifetime, VRAM guard (refuses to exceed the limit)
    arena.zig           device arenas: weights, state, registers. No per-token allocation.
    module.zig          embedded PTX/cubin → CUmodule, kernel lookup by comptime name
    launch.zig          typed launches (arg struct checked against the kernel's ABI struct)
    graph.zig           CUDA graph capture / replay of a plan
    telemetry.zig       NVML: SM clock, temperature, VRAM, attached to every measurement
    watchdog.zig        VRAM limit + wall-clock timeout, raises the kernel abort word
  quant/              Format enum + block geometry               (shared host/device)
  weights/
    gguf.zig            header parser, digest, check of a file against a profile
    upload.zig          host → device, optional lossless repack
  model/              description format, pure comptime, no GPU code (shared host/device)
    desc.zig            Desc, program nodes, Block, tensor/state slots, registers
    schedule.zig        program → visits, state slots, reference slot numbering
    profile.zig         quantisation profile schema (§4.3)
    resolve.zig         description × profile → bound model; every mismatch is a build error
    budget.zig          VRAM and bytes-per-token of a bound model (the ceiling)
  models/             one file per model: inkling2_mini.zig, later qwen….zig
    profiles/           generated quantisation profiles (.zon), one per GGUF file (§4.3)
  blocks/             block kinds: declarations, then op list (spec) + fused phases  (shared)
    inkling/            Embed, Layer, PassBoundary, Head
    dense/ (later)
  runtime/            contract between host and kernels of a bound model  (shared host/device)
    abi.zig             extern structs in device memory: Ctx, Step, Visit
    layout.zig          Layout(bound, limits): visit table shape, register and state
                        placement, kernel list, launch plan per level; Binding
    exec.zig            Thread (which thread, among how many) and its work items
    cpu.zig             CPU twin: the same phases on host memory laid out like the device's
  kernels/            device code only
    root.zig            compilation root: exports every entry point of the executable models
    exec.zig            Thread from the grid position; grid barrier (Gate)
    mega.zig            megakernel generator
    probes.zig          kernels that only exist to be measured
    prim/ (step 3)      gemv per format, dot, reductions, top-k, online softmax
  engine/             host side of a decode: device buffers, one token step per mode
  bench/              machine measurements (launch, barrier, JIT); later decode benchmarks
tests/                GPU integration tests (`zig build test-gpu`)
  ref/                naive scalar CPU implementations of ops and format decoders
  validate/           dump reader, tensor compare, KL / top-1 / perplexity
  text/               tokenizer, chat template
  sample/             CPU sampler (reference); the device sampler is a block
  server/             HTTP, OpenAI-compatible API
tools/                reference dump driver (llama-eval-callback), nsys kernel counter
```

Dependency rules:

- `cuda ← gpu ← engine ← {main, server, bench, validate}`. `model` depends on
  nothing. `blocks` depends on `model`, `quant`, `kernels/prim`, `kernels/abi`.
  `build.zig` declares one Zig module per directory with its allowed imports,
  so a forbidden dependency does not compile.
- **Model-specific code lives only in `models/` and in model-family blocks**
  (`blocks/inkling/`). `engine`, `kernels/exec`, `kernels/mega`, `gpu` never
  name a model. A grep for "inkling" outside those two places must be empty.
- Code shared between host and device (`quant`, `model`, `blocks`, `models`,
  `kernels/abi`, `kernels/prim`) uses no allocator, no `std.fs`, no OS.
- Who writes what (from CLAUDE.md): `blocks`, `kernels`, `model`, `engine/plan`,
  the device layouts in `quant` are main-thread work. `cuda`, `gguf`,
  `telemetry`, `text`, `sample` (CPU), `server`, `tools`, the dump reader and
  bench plumbing are delegable, each with a pass/fail check from `validate`.

## 4. Model description format

A model is one comptime value: dimensions, registers, and a *program* whose
leaves are block instances. Blocks carry everything else.

### 4.1 Blocks

A block kind is a Zig type-function. Its interface is checked at comptime by
`model/desc.zig`:

```zig
pub fn Layer(comptime cfg: Config) type {
    return struct {
        pub const weights = .{   // bound per physical layer
            .attn_q = Tensor{ .name = "blk.{l}.attn_q.weight",
                              .shape = .{ 2304, 3072 }, .accept = &.{ .q8_0, .q6_k, .q5_k } },
            .gate_up = Tensor{ .name = "blk.{l}.ffn_gate_up_exps.weight",
                               .shape = .{ 2304, 2304, 128 }, .accept = cfg.experts,
                               .companions = &.{ .{ .per_expert_scale = "blk.{l}.ffn_gate_up_exps.scale" } } },
            // …
        };
        pub const state = .{     // bound per visit
            .kv   = if (cfg.attn == .global) State.kvFull(8, 128) else State.kvRing(8, 128, cfg.attn.window),
            .conv = State.shift(3, 6656),
        };
        pub const reads  = .{ .cur, .depth, .bank, .bank_out };   // registers
        pub const writes = .{ .cur, .depth };
        pub const ops    = &.{ … };   // level 0: the spec, one tap each (§5.3)
        pub const phases = &.{ … };   // level 1/2: hand-fused (§5.3), optional at first
    };
}
```

Three points matter more than the syntax:

- **Tensor slots name their companions.** A NVFP4 expert tensor without its
  per-expert `.scale` is a load error, on every visit. This is the llama.cpp
  #32704 failure made structurally impossible: the scale is part of the slot,
  and visits share weights by referencing the physical layer's slot rather than
  by copying pointers.
- **Blocks nest.** `inkling.Layer` is built from `resmix`, `loopctrl`,
  `attention`, `shortconv`, `moe`; a dense layer will reuse `attention`,
  `norm` and the GEMV primitives with a different composition.
- **Structure is comptime, sizes that depend on the request are not.** Context
  length and row count are runtime, bounded by comptime maxima used for
  worst-case allocation.

### 4.2 Program: sequences, ranges, loops

```zig
// src/models/inkling2_mini.zig
fn layer(comptime l: u8, comptime pass: u8) inkling.Layer.Config {
    return .{
        .attn = if (l % 6 == 5) .{ .global = .{ .rel_extent = 1024 } } else .{ .window = 1024 },
        .starts_stream = l % 6 == 0,     // push inpSA on the depth stack, no attention residual
        .res_mix = l != 0,
        .control = pass > 0,             // loop controllers only on passes 2 and 3
        .experts = if (l < 20) &.{.nvfp4} else &.{ .q5_k, .q4_k, .iq4_xs, .q5_0, .iq4_nl },
    };
}

pub const desc: model.Desc = .{
    .name = "inkling-2-mini",
    .gguf_arch = "inkling2_loop",
    .dims = .{ .d_model = 2304, .vocab = 201024, .vocab_out = 200058 },
    .registers = &.{
        .vec("cur", 2304), .stack("depth", 5, 2304),
        .vec("prelude", 2304), .stack("prelude_depth", 2, 2304),
        .stack("bank", 2, 2304), .vec("bank_out", 2304),
    },
    .program = &.{
        .block(Embed, .{ .norm = true }),
        .layers(.{ .from = 0, .to = 6, .block = inkling.Layer, .config = layer }),
        .loop(.{
            .times = 3,
            .before = &.{ .save(.{ "cur", "depth" }, .{ "prelude", "prelude_depth" }) },
            .each = &.{
                .block(inkling.PassBoundary, .{}),   // bank ← previous pass, restore from prelude
                .layers(.{ .from = 6, .to = 18, .block = inkling.Layer, .config = layer }),
            },
        }),
        .layers(.{ .from = 18, .to = 24, .block = inkling.Layer, .config = layer }),
        .block(inkling.Head, .{ .softcap = 30.0, .res_mix = true }),
    },
    .ref_slot = refSlot,   // (layer, pass) → llama.cpp slot index, for dump matching
};
```

Node kinds: `block` (one instance), `layers` (a range of physical layers, config
from a comptime function of `(layer, pass)`), `loop` (repeat a body; **weights
are bound by layer so they are shared, state is bound by visit so it is not**),
`save` (register copy). A loop that carries a different relation between passes
(feeding pass *n* into pass *n+1* directly) is the same node with a different
boundary block. Per-pass weights, if a future model has them, are a name
pattern with `{pass}`.

`model/schedule.zig` flattens the program at comptime into `visits[]`. For
Inkling: 53 entries (48 layer visits, embed, head, 3 pass boundaries); layer
variants = distinct `Config` values, about a dozen
(global × starts_stream × res_mix × control × expert set), deduplicated for free
by Zig's memoisation of generic instantiations. Things computed and asserted at
comptime: visit count, state slot count and kind (48, 8 global), register
read-before-write, every tensor name pattern well-formed, VRAM for
`(max_ctx, max_rows)`.

### 4.3 Quantisation formats

Three separate notions, kept apart:

1. **File format**: the GGUF type of a tensor. Discovered at load.
2. **Accepted set**: what a tensor slot's kernels can consume. Comptime.
3. **Device layout**: the bytes a kernel actually reads. Either the file layout
   verbatim (what Strata does [ref]) or a lossless repack (alignment to 16 B
   for `LDG.E.128`, row interleaving, scales moved next to their codes).

Rule (decided 2026-11-22, §8 decision 2): **everything is comptime, including
the format of each tensor.** The project maximises speed and accepts losing
run-time generality. The model description stays independent of any file: a
slot declares its *accepted set*. A **quantisation profile** pins one format
per tensor:

- `zig build profile -- <file.gguf>` reads the GGUF header and writes
  `src/models/profiles/<model>-<quant>.zon` (tensor name → format, shape, byte
  size, plus a digest of the header). The file is checked into the repo, so the
  build and `zig build test` never need the weights.
- The build selects a profile (`-Dprofile=…`). At comptime the engine checks it
  against the description (every slot present, format in its accepted set,
  companions present) and derives from it: the decoders to instantiate, the
  variant of every visit, arena offsets, VRAM, and bytes per token (the
  ceiling).
- At load, the header of the file is compared with the profile's digest. Any
  mismatch is a hard error before a byte reaches the GPU. Running another
  quantisation means generating its profile and rebuilding.

A second model (dense, Q4_K/Q8_0) reuses the same GEMV skeleton with other
decoders and its own profile. Lossy conversion is never implicit: `upload.zig`
only does bit-exact repacks unless a conversion is explicitly requested, and
then KL is reported.

Activations and reductions accumulate as the reference does where it is known
(F32 for router and head, per-expert scale applied after the expert matmul
[ref]); precision of the NVFP4 inner dot is a kernel decision validated by KL.

### 4.4 State

State kinds, declared by blocks and sized by `model/budget.zig` for the worst
case (Machine safety: no buffer grows after start):

| Kind | Use | Inkling | Size [est, f16 KV] |
|---|---|---|---|
| `kvRing(heads, dim, window)` | sliding-window attention | 40 visits, 1024 + row slack | ~173 MB total |
| `kvFull(heads, dim)` | global attention | 8 visits | 32 KiB per context token (2.7 GB at 84k) |
| `shift(lags, channels)` | short-conv history | 48 × 3 × 6656 F32 | 3.8 MB |
| `recurrent(shape)` | SSM / RNN state of a hybrid model | — | — |

Two forward-looking requirements, cheap to honour now and expensive later:

- **Writes go through a target.** For speculative verification a visit must
  write KV and conv inputs to *staging* and commit after acceptance (Strata's
  tree mode [ref]). State accessors therefore take a `{committed, staged}`
  target from day one, even if only `committed` is implemented.
- **Step metadata is device data.** Position, ring heads, token ids, row count
  live in a `StepState` struct on the device (as Strata does [ref]), so graphs
  and the megakernel never embed a position.

### 4.5 Does it stretch to a dense or hybrid model?

Dense (Qwen-like): `program = embed, layers(0..N, dense.Layer), head`; one
variant; `kvFull` state; RoPE is an op inside its attention config; no
registers beyond `cur`. Hybrid: layer config function returns a different block
kind per layer (`recurrent` state for the non-attention ones). Nothing in
`model/`, `engine/` or `kernels/exec` changes; the work is the missing blocks
and decoders. What the format does **not** try to express: data-dependent
control flow between blocks (early exit, dynamic loop counts). If a model needs
it, it becomes a runtime field in `StepState` read by the plan, not a new node.

## 5. From unfused to megakernel without touching the description

### 5.1 Two invariants across all levels

- **One device-side visit table.** `abi.Visit` (extern struct) holds, per visit:
  variant id, device addresses of its tensors, addresses of its state, pass
  index, per-visit constants (formats are comptime, part of the variant). Its *shape* comes from the comptime
  schedule; the loader fills in addresses. At every level kernels receive a
  pointer into this table, never a list of raw pointers. In levels 0-1 the host
  walks it; in level 2 the kernel walks it.
- **One `StepState`.** Position, rows, ring heads, sampled token, abort word.

Consequence: a CUDA graph of the plan is static (captured once per row-count
bucket), and moving the walk from host to device changes no data structure.

### 5.2 Phases and `Exec`

Kernel bodies are written as *phases*: `fn (comptime X: type, x: X, v: *const
abi.Visit, s: *abi.StepState) void`, run by every worker. A phase never reads
`@workGroupId` directly; it asks `x` for its worker index, the worker count, the
CTA barrier, and scratch. Three implementations of `X`:

| Exec | Workers | Phase boundary | Used by |
|---|---|---|---|
| `Launch` | CTAs of this launch, grid sized per phase | kernel return | levels 0, 1 |
| `Mega` | fixed persistent grid | grid-wide barrier in the kernel | level 2 |
| `Cpu` | emulated serially on the host | nothing | `zig build test` without a GPU |

Rule proposed for all phases: **the order of every floating-point reduction is
a function of the data layout, never of the worker count.** Then level 1 and
level 2 are bit-identical and a megakernel bug shows as a binary diff, not as a
KL drift (the same discipline gives Strata bitwise parity between decode and
tree verify [ref]). Cost: some reductions cannot use the most convenient
partition. To be confirmed on the first real kernel.

### 5.3 The levels

| Level | Phase boundary is… | A visit costs | Purpose |
|---|---|---|---|
| **0 — ops** | every op | one launch per op, every intermediate in global memory | Spec and validation. Simple, slow, every tap observable. |
| **0g** | same, in a CUDA graph | same launches, replayed | Roadmap step 5 baseline. |
| **1 — fused blocks** | only where a grid-wide dependency exists | a handful of launches (sketch: ~8 for an Inkling layer) | Hand fusion: register/shared-memory intermediates, no round trips. |
| **2 — megakernel** | an in-kernel grid barrier | 0 launches; 1 per token | The generator concatenates level-1 phases inside a loop over the visit table. |
| **2p — persistent** | same | 0 launches per token | Level 2 + doorbell: the kernel stays resident for a generation. |

What is shared and what is rewritten, stated honestly:

- **0 → 1 is, in the baseline design, hand work per block kind.** The op list is the specification; the
  phase list is a second implementation of the same block, written by hand and
  sharing only the primitives (`prim/`: format decoders, dots, norms, clips,
  online softmax). Whether part of this can be automated is open (§8,
  decision 4): a comptime *phase packer* can merge consecutive ops into one
  phase up to the next grid-wide dependency and attach element-wise ops to the
  head or tail of a heavy kernel, which covers the many small ops around each
  visit. It will not invent layout tricks; heavy kernels (expert GEMV,
  attention) stay hand-written and are opaque phases to the packer.
- **1 → 2 is mechanical.** `kernels/mega.zig` emits, at comptime,
  `while (visit < n) switch (visits[visit].variant) { inline else => |v|
  inline for (Variant(v).phases) |p| { p(Mega, x, …); x.gridBarrier(); } }`.
  [probe] for the shape of this construct. The phase code is the same; only
  `Exec` differs.
- **2 → 2p changes the host loop only**: sampling and next-token embedding are
  already blocks in the program, so the kernel can chain steps; the host reads
  the token stream.

The plan is selected **at run time** (`--level 0|0g|1|2|2p`) from kernels that
all live in one binary: paired, alternating A/B runs in one process are the
methodology, so levels must not be build variants.

Sketch of level-1 phases for an Inkling layer (to be redone when the kernels are
written; it only sizes the problem): (1) res-mix + control + input norms,
(2) dense projections Q/K/V/R/gate/sink, (3) K/V conv + clips + KV write + rel
table, (4) attention split over KV heads, (5) merge + gate + `wo` + post-conv +
residual + FFN res-mix + control + norm, (6) router + top-8, (7) expert
gate/up + SITU, (8) expert down + sum + post-conv + residual. Eight phases × 48
visits ≈ 400 launches per token at level 1 against ~980 for Strata and ~7400
for llama.cpp, and ~400 grid barriers per token at level 2: at ~87 µs per
visit [est], a barrier must cost about a microsecond or the phases must be
restructured so that most boundaries are CTA-local. **This is the first number
to measure** (§10).

A known cost of level 2: one grid and one CTA shape for every phase, where
level 1 picks the best shape per kernel. Whether the lost fit outweighs the
saved launches is exactly what step 6 measures.

### 5.4 Validation chain

```
llama.cpp dumps ──(every tap, tolerance per format)── level 0
level 0 ──(block outputs + state writes, tight tolerance)── level 1
level 1 ──(bit-exact, if the reduction rule holds)── level 2 / 2p
every level ──(KL, top-1, perplexity)── llama.cpp logits
```

Fused kernels have no taps. A comptime `taps` flag makes phases store chosen
intermediates to a debug buffer (Strata captures a separate graph for this
[ref]); it is off in benchmarks.

### 5.5 Persistent kernel and the desktop

The GPU drives Hyprland, so the persistent kernel is bounded on every side:

- It lives for one generation, never while idle (a spinning grid keeps the card
  hot and the clock throttled, which also corrupts measurements).
- Every spin loop (grid barrier, doorbell wait) reads the abort word in
  `StepState` and a cycle budget, and exits the kernel on either. Strata's
  simple doorbell spins forever; its multi-node variant traps on timeout [ref].
- The host watchdog (VRAM limit, wall clock) sets the abort word first and
  destroys the context only if the kernel does not return.
- The doorbell itself (device-mapped pinned memory, sequence numbers, system
  fence) is designed when level 2 works; nothing earlier depends on it.

### 5.6 Rows

Every register is `[rows, d]` and every phase takes `rows` from `StepState`,
with a comptime `max_rows`. Decode is `rows = 1`. Verification of *k*
speculative tokens is the same phases with `rows = k` plus staged state writes.
Prefill is FLOP-bound and will want tensor-core GEMM phases: a third
implementation of the same blocks, selected by the plan. Not designed here;
the block interface leaves room for it (`phases` becomes a small set keyed by
regime).

## 6. Validation and bench harness

- **Reference dumps** (step 2): a tool drives `llama-eval-callback` on fixed
  prompts and writes a directory per prompt: `manifest.json` (tap name, visit,
  shape, dtype) + raw little-endian blobs. Each op declares the reference
  tensor name it corresponds to; the model file supplies `(layer, pass) → slot`.
- **`validate/`** compares by tap: max abs error, relative RMS, cosine; and end
  to end: KL, top-1 agreement, perplexity. Thresholds are per format and
  recorded with the result.
- **CPU twin.** Because phases are written against `Exec`, the arithmetic and
  indexing of a kernel can run on the host under `Cpu` and be compared with the
  naive `ref/` implementation in `zig build test`, with no GPU. It does not
  replace GPU tests (no races, no barriers, and it is the same code, so not an
  independent reference); it makes the pre-commit hook meaningful for kernels.
- **`bench/`** records for every number: commit, level, context length, rows,
  SM clock and temperature before/after (NVML), and reports tok/s as a fraction
  of the ceiling from `model/budget`. A/B mode alternates the two
  configurations in pairs. Kernel counts come from `nsys` through `tools/`.

## 7. build.zig

[probe] The following works on 0.17.1 and was checked end to end (compile,
embed, assemble):

```zig
const gpu = b.resolveTargetQuery(.{ .cpu_arch = .nvptx64, .os_tag = .cuda,
    .cpu_model = .{ .explicit = &std.Target.nvptx.cpu.sm_86 } });
const kernels = b.addObject(.{ .name = "kernels", .root_module = b.createModule(.{
    .root_source_file = b.path("src/kernels/root.zig"),
    .target = gpu, .optimize = .ReleaseFast, .imports = shared_imports }) });
const ptx = kernels.getEmittedAsm();                       // LazyPath to the PTX
exe_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx });  // @embedFile
```

- **One kernel compilation unit**, rooted at `src/kernels/root.zig`, importing
  the shared modules and the selected models (`-Dmodels=inkling2_mini`). It
  contains all levels. The host modules import the same shared sources for the
  host target; `abi.zig` extern structs are the contract between the two.
- **The build uses the Zig that runs it**, so the kernel target cannot pick up
  another version. Outside the build this matters: the zvm launcher resolves
  the version from `.zvm` in the working directory, and from a directory
  without it `zig` was 0.16.0 here, which fails with "NVPTX aliasee must be a
  non-kernel function". Scripts must run from the repo root.
- Kernels are always `ReleaseFast`; the host follows `-Doptimize`.

Steps:

| Step | Needs GPU | Content |
|---|---|---|
| `zig build` | no | host exe with embedded kernels |
| `zig build test` | no | host unit tests, `ref/`, CPU-twin kernel tests, schedule/budget asserts. Pre-commit safe. |
| `zig build profile -- <gguf>` | no | generate a quantisation profile from a GGUF header (§4.3) |
| `zig build ptx` | no | install the PTX for reading |
| `zig build sass` | no (needs `ptxas`, `cuobjdump`) | cubin + SASS listing; fails on `STL`/`LDL` in kernels marked hot |
| `zig build test-gpu` | yes | per-kernel tests on device. Prints expected peak VRAM, checks NVML, runs under watchdog + timeout. |
| `zig build validate -- <dumps>` | yes | tap-by-tap and end-to-end checks against reference dumps |
| `zig build bench -- …` | yes | kernel and decode benchmarks with recorded conditions |
| `lint`, `fmt` | no | as today, covering `src/kernels` too |

PTX vs cubin: by default the binary embeds PTX and the driver JIT-compiles it
at start (pure-Zig build, no toolkit). `-Dcubin=true` runs `ptxas` at build time
and embeds the cubin, so that **the SASS that was read is the SASS that runs**
(the driver's JIT and the toolkit's `ptxas` are different builds). See §8.

## 8. Open choices

| # | Choice | Options and trade-offs | Proposal |
|---|---|---|---|
| 1 | **Weight source for Inkling** | (a) the IQ4_XS GGUF as is: reference reads the same bytes, but ten formats to decode, five of them only for layers 20-23. (b) Build a GGUF from the original checkpoint with every non-NVFP4 tensor in one simple format (Q8_0): four formats, llama.cpp still an exact reference on the same file, file ~1.7 GB larger [est]. (c) Original NVFP4 + MXFP8 + BF16: native and lossless, but llama.cpp has no MXFP8 [ref], so no tensor-level reference. | (a) for steps 3-4 (only NVFP4 + Q8_0 + Q6_K needed for layers 0-19), decide between (a) and (b) before step 5. |
| 2 | **Format binding** | Runtime tag among a comptime accepted set (§4.3): one description per model, more decoder code per kernel. Or formats pinned at comptime per quantisation profile: smallest code, one profile per file. | Runtime tag; optional pin later to prune megakernel code. |
| 3 | **Device layout** | File layout verbatim: zero load-time risk, what Strata does. Or lossless repack for aligned 128-bit loads and co-located scales: more bandwidth-friendly, one more place for a silent layout bug. | Verbatim first; repack only with a measured gain, with a bit-exact round-trip test. |
| 4 | **How fusion is produced** | Hand-written phase lists per block (§5.3) vs an automatic fuser over op lists. | Hand-written. |
| 5 | **Megakernel shape** | Table-driven loop with comptime variants: small code, runtime indirection per visit. Or fully unrolled, one specialised copy per visit (53 copies instead of ~9 variants, so ~5× the code): addresses, formats and pass index folded, no table load or switch per visit, longer JIT, more SASS to read. Inner loops are equally specialised in both. Direct gain expected small against ~87 µs per visit [est]. | Table-driven. |
| 6 | **Grid barrier** | Atomic counter, per-CTA flags, or restructure phases to be CTA-local. Cost unknown on this card. | Measure before designing phases (§10, E1). |
| 7 | **Bit-exact reductions across levels** (§5.2) | Binary level-1/level-2 comparison vs freedom to partition reductions by worker. | Adopt; revisit if a kernel loses measurable bandwidth to it. |
| 8 | **PTX JIT vs offline cubin** | JIT: no toolkit in the build, start-up compile time, SASS not the one inspected. Cubin: reproducible, adds `ptxas` as an optional build tool. | PTX by default, cubin mandatory for benchmark runs. |
| 9 | **CPU twin** | Kernel arithmetic testable without GPU vs the discipline of never touching builtins directly and emulating warp shuffles. | Adopt for primitives and level-0 ops; optional for fused phases. |
| 10 | **Rows from day one** | `[rows, d]` everywhere now vs decode-only kernels rewritten for speculation later. | Rows now, staged writes declared but unimplemented. |
| 11 | **KV precision** | F16 (Strata default, half the global-KV traffic) vs what the reference run uses (not determined [ref]). | Match the reference flag for validation; make it a state config. |
| 12 | **Persistent kernel lifetime** | Per token (1 launch), per generation (doorbell), always-on. | Per token, then per generation; never always-on on this desktop. |
| 13 | **Models per binary** | One binary with every model's kernels vs `-Dmodels=` selection. | Selection at build time; the engine code is the same either way. |

### Decisions (2026-11-22)

Answers from the project owner. Where they differ from the sections above, this
table wins; a blank answer means the proposal stands until challenged.

| # | Decision | Consequence |
|---|---|---|
| 1 | **(a)**: the IQ4_XS GGUF as is. | All ten formats are in scope; the tail formats are only needed at step 5. |
| 2 | **Formats pinned at comptime through a quantisation profile** (§4.3). Maximise speed, accept losing run-time generality. | No run-time format dispatch anywhere. One build per quantisation file; the loader hard-fails on a file that does not match the profile. |
| 3 | **Constraints on the layout are acceptable.** | The device layout may differ from the file layout as soon as a kernel needs it (alignment for `LDG.E.128`, co-located scales). Still lossless, with a bit-exact round-trip test. |
| 4 | **Open.** Automatic fusion is preferred if it can match hand-written performance; otherwise hybrid, with manual specialisation where needed. | Ops carry the metadata an automatic packer needs from the start (parallel shape, reads, writes). A block's hand-written `phases` are an optional override of the phases derived from its `ops`. Both are measured on the same block before choosing. |
| 5 | **Whichever is fastest; lean hard on comptime.** | The megakernel generator supports both shapes (table-driven, fully specialised per visit) behind a comptime switch, and step 6 measures them. |
| 6 | **Measure** (E1). | — |
| 7-10 | Proposals stand. | — |
| 11 | **Match the reference**; other KV precisions later (see Targets below). | KV type is a state config; the reference run's `-ctk`/`-ctv` setting is recorded with the dumps. |
| 12-13 | Proposals stand. | — |

### Targets (2026-11-22)

- **Measured contexts: 1k, 21k and 84k**, with KV in the reference's format.
  Every result is reported as a fraction of the ceiling for its context (§1).
- **Longer contexts and KV quantisation are a later work package**, not part of
  the current roadmap steps. What is known, so that the code leaves room for it:
  the model declares a 1 048 576-token context; with f16 KV the card holds
  ~180k tokens; 256k needs the 8 global KV slots in 8 bits (20.7 GiB on the
  card, ceiling 111 tok/s) or fewer (`zig build run -- budget`).
- **Seam to keep open**: K and V are never touched as raw `f16` by attention
  code. A state slot names its element format, and reads and writes go through
  a codec selected at comptime from it (quantise on write, decode in the
  attention inner loop). Window and global slots may use different formats:
  only the 8 global ones matter for size and traffic. Nothing else is built
  for this now.
- **Trading precision for speed comes last** (2026-11-23): once the engine is
  as fast as it gets at the reference's precision, look at what a tolerated
  loss buys (coarser weight or activation formats, lossy KV, approximate
  attention at long context, fewer expert rows). Until then every change is
  held to the reference's own spread (§12). Seam: the precision of each
  tensor and operand is already a comptime choice of the profile, and the
  validation harness reports the KL a change costs, so such a mode is a
  second profile with its own threshold, not another engine.

Decisions 2 and 5 interact: with formats pinned per tensor, layer variants
multiply (formats change almost per physical layer in this file), so the
table-driven and per-visit megakernel shapes end up closer in code size than
the "~9 variants" count of §4.2 suggests: bound to the IQ4_XS file, the 53
visits fall into 21 code variants (computed, `zig build run -- budget`), so
per-visit specialisation is ~2.5× the code, not ~5×. The general rule taken from these two
answers: when comptime specialisation and run-time generality conflict,
specialise.

## 9. Findings to reconcile with existing docs

- `docs/models/inkling-2-mini.md` described the GGUF as "experts NVFP4 as
  shipped, 126 other tensors Q8_0". The header shows otherwise (fact 3, §1);
  the model doc was corrected on 2026-11-22.
- The "~3 GB per token, ~300 tok/s" ceiling there was too optimistic:
  `model/budget` computes 3.97 GB and 236 tok/s at context 1024 (§1). The
  model doc carries the computed table since 2026-11-22.
- Possible upstream issue [ref]: llama.cpp's Inkling graph calls the dense
  matmul without the per-tensor scale argument, so a dense `.scale` tensor
  would be loaded and ignored. This file has none; irrelevant today.

## 10. Proposed exit criterion for step 1, and first measurements

Step 1 is done when, with no real kernel written:

1. `zig build test` flattens the Inkling description and asserts 48 layer
   visits, 48 state slots of which 8 global, the reference slot numbering, and prints VRAM
   and bytes-per-token from `model/budget`.
2. `zig build profile` generates the profile of the IQ4_XS GGUF; the comptime
   check of the description against it passes (names, shapes, formats in the
   accepted sets, companions present), and `bind` accepts the real file and
   rejects one with an altered header, without loading weights to the GPU.
3. A toy model (two trivial blocks, a loop, a ring state) runs on the GPU at
   levels 0, 0g, 1 and 2 with identical output, proving the plan/`Exec`
   machinery before it carries real numerics. Expected VRAM: a few MiB.

Measurements worth taking during step 1 because they decide phase design
(each a few MiB of VRAM, with clock and temperature recorded):

- **E1** grid-barrier latency against CTA count (82 to 328), for the candidate
  implementations.
- **E2** cost of an empty kernel in a stream and in a CUDA graph on this
  machine: converts "kernels per token" into milliseconds.
- **E3** driver JIT time against PTX size, to bound megakernel code growth.

## 11. Step 1 results (2026-11-22)

All three exit criteria of §10 are met.

1. `zig build test`: the Inkling description flattens to 48 layer visits and 48
   state slots (8 global) with llama.cpp's slot numbering; `zig build run --
   budget` prints VRAM and bytes per token (§1).
2. `zig build profile` generates the profile of the IQ4_XS GGUF; the comptime
   binding consumes all 744 tensors; `--check` accepts the real file and
   rejects an altered one.
3. `zig build test-gpu`: the toy model (five layers, the middle two looped
   twice, a ring of past outputs per visit) gives the **same bits** over 12
   tokens as one kernel per op (47 launches per token), as fused phases (19),
   as CUDA graphs of either, as one megakernel (1 launch, 19 grid barriers on
   an 82 × 128 grid), and on the CPU twin with any thread count. A megakernel
   whose barrier cannot complete gives up after ~0.9 s instead of hanging.

How the code differs from the sections above:

- A **phase is a value** (`model.desc.Phase`: name, threads per CTA, item
  count, and a generic body `run(x, b)`), not a type. A block lists `ops` and
  optionally `phases`. `x` is a `runtime.exec.Thread` (index, count) on the
  device and on the host alike; there is no separate `Exec` per level.
- Phases have **no intra-phase synchronisation**. That is what makes the CPU
  twin a plain loop, and bit-exactness across grids a property of the code.
- Pointers a kernel gets from the visit table carry `addrspace(.global)`.
  Without it Zig emits generic loads (`LD`, not `LDG`); with it the SASS has
  `LDG.E` throughout. This matters for step 3.
- The grid barrier is a counter in `Step` that is never reset: each megakernel
  launch is told the count it starts from. Each thread fences its writes
  (`membar.gl`), the CTA synchronises, its first thread adds one atomically and
  spins on a volatile load until the whole grid has arrived.

Machine measurements (`neutrino measure`, host built ReleaseFast, RTX 3090,
driver 620.70.06, SM clock 1965 MHz and 59 °C read right after the run,
`CUDA_CACHE_DISABLE=1`, two runs within 10 %):

| | Result |
|---|---|
| **E1** grid barrier, 82 CTAs | 0.64-0.72 µs with the fence, 0.46-0.47 µs without, for 32 to 256 threads per CTA |
| **E1** 164 CTAs / 328 CTAs | 0.76-0.90 µs / 1.2-1.4 µs with the fence |
| **E2** empty kernel, launched on a stream | 1.25 µs each (1.07 µs of it is host time in the launch call) |
| **E2** empty kernel, node of a CUDA graph | 0.58 µs (1 × 32 grid), 0.66 µs (82 × 128 grid) |
| **E3** JIT of the 74 kB PTX (26 kernels) | 161 ms, against 7 ms for a 1.1 kB PTX: ~2 ms per kB |
| CUDA context | 259 MiB of VRAM |

What they say:

- **A grid barrier and a graph node boundary cost the same**, about 0.6 µs.
  With ~400 phase boundaries per token (§5.3 sketch) either is ~0.25 ms out of
  a 4.2 ms token at the ceiling: 6 %, not a blocker, and not a reason by itself
  to prefer the megakernel over a graph of fused phases. What the megakernel
  can still win is what an empty kernel does not show (start-up and tail of
  real kernels, data kept in registers across a boundary, boundaries that only
  need a CTA barrier). Step 6 measures that.
- **Launch gaps do not explain the reference engines' distance from the
  ceiling.** 7400 graph nodes × 0.6 µs is ~4.4 ms of llama.cpp's ~19 ms per
  token; ~980 × 0.6 µs is ~0.6 ms of Strata's ~15 ms. Most of the loss is
  inside the kernels. This is an inference from empty kernels, to be checked
  with `nsys` on the real engines, but it moves the expected gain of fusion
  from "fewer launches" to "kernels long enough to saturate the bandwidth and
  fewer trips through memory".
- One CTA per SM is the cheapest barrier; more CTAs per SM cost more.
- The megakernel's PTX will take seconds to JIT without the driver cache.

Open after step 1:

- Is the fence before the barrier needed for other CTAs to see a phase's
  writes? It costs ~0.2 µs per barrier. The toy passes with it; it has not been
  run without, and a pass would not prove safety. Needs the CUDA memory-model
  documentation.
- The barrier's give-up limit counts spins (~210 ns each), not time.
- `neutrino measure` does not read the SM clock itself: NVML bindings are
  still to write (`gpu/telemetry`).
- The toy runs one token row; `rows` is plumbed through but only tested at 1.

## 12. Step 2 results: the reference harness (2026-11-22)

What exists:

- `tools/refdump/` (C++, built by its own script against llama.cpp `690b87d88`,
  outside `build.zig`): runs a fixed token list and writes a manifest, the raw
  tensors of the chosen taps and the logits. Its plain run gives logits
  **bit-identical** to llama.cpp's own `llama-results`, and two runs give
  identical files.
- `ref/prompts/`: four 8-token prompts (English, code, French, chat special
  tokens) and one of 2048 tokens, stored as token ids.
- The reference set, 425 MB, in `~/.local/share/neutrino/ref/inkling2_mini_ud_iq4_xs/`:
  `cuda_unfused` (decode, kernel fusion off: the only configuration whose
  intermediates can be observed without changing them; named taps for p1 and
  for 13 slots of p2, layer outputs for p3 and p4), `cuda` (plain decode),
  `cuda_batch` (whole prompt in one batch), `cpu`. Settings pinned in all:
  context 4096, flash attention on, KV F16.
- `src/validate/` and `neutrino compare <reference> <other>`: per-tap error
  (relative RMS, max, cosine) and KL / top-1 on logits.

**The reference disagrees with itself.** llama.cpp quantises activations to
8 bits inside its quantised matmuls, differently on each path, so its
configurations are different approximations of the same model. Distances from
`cuda_unfused`, measured with `neutrino compare`:

| Prompt | to `cuda` (KL mean / max) | to `cuda_batch` | to `cpu` | top-1 |
|---|---|---|---|---|
| p1 English | 4.1e-4 / 2.5e-3 | 4.9e-4 / 2.1e-3 | 6.8e-4 / 2.1e-3 | 8/8 |
| p2 code | 5.4e-5 / 1.3e-4 | 1.3e-4 / 3.1e-4 | 2.2e-4 / 5.5e-4 | 8/8 |
| p3 French | 2.8e-4 / 5.5e-4 | 4.2e-4 / 2.1e-3 | 6.0e-4 / 2.4e-3 | 8/8 |
| p4 chat tokens | 3.6e-3 / 1.1e-2 | 5.7e-3 / 2.3e-2 | 7.2e-3 / 3.0e-2 | 8/8 |
| long1, last 32 of 2048 | 4.9e-3 / 6.4e-2 | — | — | 32/32 |

Layer outputs (`l_out`), `cuda_unfused` against `cpu`: relative RMS 2.5 % on
average and up to 22 % on one slot (p1), cosine never below 0.977. Individual
logits differ by up to 3.2.

What this means for validation:

- **Against llama.cpp, "matches" means "within the reference's own spread"**:
  same top-1, KL of the order of 1e-3 on plain prompts and 1e-2 on the chat
  and long prompts, layer outputs within a few percent. That catches a wrong
  scale, a wrong layout or a lost per-expert scale (errors of tens of percent
  or more), not a subtle one.
- **Tight checks need an exact reference, and that is our CPU twin.** Tier 1:
  the CPU twin of each block, in float arithmetic, against the llama.cpp dumps,
  within the spread above. Tier 2: every kernel and every fusion level against
  the CPU twin, bit for bit where the reduction rule allows. The engine is
  expected to sit closer to the exact model than any llama.cpp configuration,
  since it does not quantise activations.
- Thresholds are per prompt class; p4 and long contexts are 10× noisier.

Things learned about the reference graph (for step 4): names carry the cache
slot, not the layer; there is no tensor named `embd` (the tool labels the
embedding lookup); `attn_out` is absent on the 8 stream-starting slots, where
the tensor is renamed `ffn_inp`; the per-expert scale shows as
`ffn_moe_gate_up_scaled` / `ffn_moe_down_scaled` on NVFP4 layers; with flash
attention the relative bias is folded into an F16 mask (`kq_mask_rel_pos`).
Res-mix, loop control, convolutions and the attention gate are unnamed: the
tool can dump every node of chosen slots (`--taps all --slots …`) when a
mismatch needs to be localised.

Observed while dumping (8 tokens, first call included, not a benchmark):
llama.cpp decodes at ~29 tok/s in plain mode and ~13 tok/s when every named
tap is observed; the CUDA runs peaked at 17.8 GiB on the card.

## 13. Step 3, first results: the expert products (2026-11-22)

The first hot kernel is the pair of products of the mixture of experts: for the
8 selected experts, `gate_up` (2304 rows of 2304) then `down` (2304 rows of
1152), 35.8 MB of NVFP4 per layer visit, 38 µs at 936 GB/s.

What was added to make it testable:

- `quant/nvfp4.zig`: reference decoder, **bit-identical to ggml's** on real rows
  and on every scale byte and code (`src/quant/testdata/`, fixtures for all nine
  formats of the file, produced by `tools/refdump/dequant` and cross-checked
  with gguf-py). The canonical row dot product is defined there.
- A **weights arena** that holds only the tensors a model consumes, in order of
  first use; `models/expert_probe.zig` runs the two products of one layer on
  the real weights (573 MB) with inputs taken from the reference dumps.
- Phases became per-item bodies. Two additions: a CTA's **scratch memory**,
  filled before the items run (shared memory on the device), and **items
  computed by a group of lanes** (a warp per row), whose partial results are
  added in a fixed butterfly order, with shuffles on the device and the same
  additions on the host.
- `zig build test-ref` (needs the model, the dumps and the GPU).

Correctness, at three positions of prompt p1:

- CPU twin against llama.cpp's taps: relative RMS 0.5 % on `gate_up`, 0.9 % on
  `down`: inside the reference's own noise (§12), which confirms the layout,
  the nibble order, the scale decode, the per-expert scale and the row order.
- Every execution gives the bits of the unfused CPU twin: fused CPU twin,
  GPU ops, GPU phases, megakernel.

Speed of the pair, device time over 200 runs, SM clock 1950-1965 MHz, 57-66 °C,
weights at commit `6d6c5f9` plus the working tree:

| Version | gate_up + down | Fraction of 936 GB/s |
|---|---|---|
| One thread per row, operands in global memory | 207-242 µs | 16-19 % |
| + input vector and decode table in scratch memory | 197 µs | 19 % |
| + a warp per row (current `phases`) | 130-133 µs | 29 % |
| Megakernel, 82 × 1024 threads | 145 µs | 26 % |
| **llama.cpp** (`nsys`, medians, plain decode) | **56-63 µs** | 57-64 % |
| Bandwidth floor | 38 µs | 100 % |

What the measurements say:

- **One thread per row is latency-bound.** Each warp then waits for cache lines
  one small group at a time (a row is 10 lines, crossed at different moments
  by the 32 rows of a warp). A warp per row requests the lines of a row
  together.
- **The current kernel is bound by its arithmetic, not by memory**: making all
  eight picks the same expert (4.5 MB, cached) does not change its time. It
  executes about 4 instructions per weight, 0.7 of them shared-memory loads.
  CTA size and the persistent grid change little once an SM has ~512 threads.
- **Exact float arithmetic cannot reach the bandwidth on this card.** At the
  rate the SMs sustain here (~0.5 warp instruction per cycle per SM, for us
  and for llama.cpp), the floor needs ~1.4 instructions per weight. llama.cpp
  gets near it by quantising the activations to 8 bits and using the 4-way
  integer dot product (`IDP4A`), decoding eight codes at a time in registers
  with `PRMT` (`vecdotq.cuh`, `get_int_from_table_16`): ~2 instructions per
  weight, at the price of the ~1 % noise measured in §12.

Decision (2026-11-22): **C, 16-bit integer operands**, with B as the fallback
had C stayed far from llama.cpp. It did not.

| | Activations | Error against exact | Speed of the pair |
|---|---|---|---|
| A | F32 | float rounding | 130-133 µs |
| B | 8-bit integers, as llama.cpp | ~1 % (§12) | llama.cpp: 56-63 µs |
| **C** | 16-bit integers as two signed 8-bit limbs | **1.5e-5 to 2.9e-5 measured** | **68 µs** |

How C works (`quant/nvfp4.zig`, `blocks/inkling/moe.zig`):

- A small phase quantises the vector operand once, per 16-element sub-block,
  against that sub-block's largest magnitude: `q = hi * 256 + lo`, both limbs
  signed bytes. "Add a half towards the sign, then truncate": plain IEEE
  operations, identical on host and device.
- Eight codes are decoded at a time in registers with three byte permutes
  (`PRMT`), the trick of llama.cpp's `get_int_from_table_16`: no table in
  memory.
- Per sub-block, two 4-way integer dot products per group of four weights
  (`IDP4A`, one per limb), an exact 32-bit sum, one conversion to float (exact:
  the sum is below 2^24), one multiply by the product of the two scales, one
  fused multiply-add into the lane's partial sum. Lanes take contiguous shares
  of a row; the 32 partial sums are added in butterfly order.
- Integer sums are exact and order-free, so only the per-lane accumulation and
  the butterfly are "ordered" operations.

Measured on the real weights (layer 0, prompt p1, positions 0, 3, 7; device time
over 200 runs; SM clock 1935-1950 MHz, 61-62 °C):

| | gate_up | down | both, with the two quantise phases |
|---|---|---|---|
| neutrino, fused phases | 40.6 µs (63 % of 936 GB/s) | 25-27 µs (46-50 %) | 71.5 µs |
| neutrino, same with one cached expert | 30.5 µs | 20.3 µs | 56.4 µs |
| neutrino, megakernel 82 × 1024 | | | 88-90 µs |
| llama.cpp | 34.2 µs (75 %) | 22.0-28.8 µs | 59-66 µs with its two `quantize_q8_1` |
| bandwidth floor | 25.5 µs | 12.7 µs | 38 µs |

- Every execution (CPU twin ops and phases, GPU ops, phases, megakernel) gives
  the same bits.
- Against llama.cpp's taps the CPU twin stays at 0.5 % / 0.9 % (the reference's
  noise); against the exact product computed in f64 it is at 2e-5.
- **Status against the reference kernel: 10-20 % slower, about 300 times more
  accurate.** Roadmap step 3's criterion (validated, and benchmarked against
  the reference engine's equivalent kernel) is met; parity or better is left to
  the tuning below and to fusion (step 6).

Known slack, in the order I would try it:

1. The loop spends ~14 of its ~70 instructions per sub-block re-materialising
   constants for the inline-PTX permutes, and more on index arithmetic.
2. Codes are loaded as 32-bit words (blocks are 36 bytes, 4-byte aligned). A
   lossless repack with the codes of a row contiguous would allow 128-bit loads.
3. The two quantise phases cost 2.5 µs each for almost no work: launch cost.
   They belong in the phase before them (the norm, the SITU activation).
4. The megakernel needs ~1000 threads per SM to keep up, and pays one staging
   per round.

Reference profile, for the record (llama.cpp `690b87d88`, plain decode, context
~100, tokens 96-127, `nsys`):

- 18.1 ms per token (55 tok/s); 7238 kernel launches in 24 CUDA graphs; the
  device is idle 2.6 % of the time.
- 5826 of those launches last under 2 µs and add up to 8.0 ms, 46 % of the
  kernel time: small element-wise kernels whose duration is mostly fixed cost.
  This refines §11: the time is in the kernels, and nearly half of it is in
  kernels too small to do useful work for their cost. Fusing them is worth
  about as much as everything else.
- Expert products: 2.6-3.0 ms per token (15 %). The whole MoE block is 19
  launches and ~92 µs per visit, 2.4× the bandwidth floor of its products.

## 14. Step 4 results: one full block, unfused (2026-11-22)

The embedding and layer 0 of Inkling 2 Mini run from token ids alone, as 56
unfused operations per token (3 for the embedding, 52 for the layer, 1 to
advance the position), on the real weights, with their own KV cache and
convolution state carried from token to token.

`zig build test-layer`, prompt p1, all 8 positions, CPU twin against
llama.cpp's `cuda_unfused` dump:

| Reference tensor | worst relative RMS | min cosine |
|---|---|---|
| `embd` | 0 (exact) | 1 |
| `norm` (embedding), `norm` (attention input) | 1.2e-7, 1.6e-7 | 1 |
| `Qcur`, `Kcur`, `Vcur`, `Rcur` | 8.5e-3, 7.7e-3, 5.5e-3, 2.5e-3 | 0.99996 |
| `kqv_out` (attention output) | 4.7e-3 | 0.99999 |
| `ffn_inp`, `norm` (FFN input) | 7.2e-3, 6.2e-3 | 0.99998 |
| `ffn_moe_logits`, `_probs`, `_probs_biased` | 2.0e-3 to 4.2e-3 | 0.99999 |
| `ffn_moe_topk` | same 8 experts at every position; 6 of 64 in another order | |
| `ffn_moe_weights_scaled` | 2.4e-3 | 1.00000 |
| `ffn_moe_gate_up_scaled`, `_situ`, `_down_scaled`, `_weighted` | 1.0e-2 to 1.5e-2 | 0.99988 |
| `ffn_moe_out`, `ffn_out` | 1.3e-2, 1.0e-2 | 0.99992 |
| `l_out` (layer output) | **8.8e-3** | **0.99996** |

All inside the reference's own spread (§12: 2.5 % on layer outputs between its
configurations). Tensors with one row per selected expert are compared expert
by expert: two experts of nearly equal probability come out in either order
depending on noise.

The GPU, running the same 56 operations as 56 kernels, leaves **every register
and all the state bit-identical to the CPU twin** at the 8 positions.

What was added:

- `mathx`: `exp`, `sigmoid`, `tanh` written with IEEE-exact operations only
  (Cephes polynomials, under 2 and 4 ulps), so that host and device agree.
- `quant/act`: the 16-bit operand quantisation, shared by formats, with an
  element order per weight format; `quant/q8_0` with a lossless device layout
  (weights of a row, then its scales: the file's 34-byte blocks cannot be read
  as aligned words) applied when the weights arena is filled; `quant/float`
  for F32 and BF16 rows. Every row dot product is 32 contiguous lane shares
  added in butterfly order.
- `blocks/inkling/layer.zig`: depth mix, weighted RMS norm, the five dense
  projections on one quantised input, short convolutions with a position-indexed
  ring, the per-head clips, the KV ring (F16, behind two accessors: the codec
  seam), the relative-bias table, attention with the sink as a zero-score key,
  the output gate, the router and top-k, SITU, the expert products of §13, the
  weighted sum, the residual. A phase names the register that holds its
  result; the harness compares it with the reference tensor of the same name.

Things the reference does that this code deliberately does not: it rounds the
attention bias and mask to F16, quantises activations to 8 bits in every
quantised product, and its CUDA norm uses an approximate reciprocal square
root.

Not covered yet (roadmap step 5): global-attention layers (separate Q/K/V
norms, input-dependent convolution taps, position scaling), loop passes 2 and 3
(controllers, messages, pass boundary), the head, and the decoders for Q6_K,
Q5_K, Q4_K, Q5_0, IQ4_NL and IQ4_XS. The depth mix and the residual add of
non-first layers are written but only layer 0's path has been checked against
the reference. The depth of the stack is a comptime property of a visit, which
takes the structural layer variants from 7 to 18 and the code variants of the
whole model from 21 to 32.

## 15. Step 5, first half: the whole model, unfused and validated (2026-11-22)

The whole of Inkling 2 Mini runs from token ids: 54 visits (embedding, 48 layer
visits, 3 pass boundaries, head, position advance), **3565 unfused operations
per token**, 1839 kernels over 33 code variants.

`zig build test-inkling` (prompt p1, 8 positions, context 4096, F16 KV):

| | Result |
|---|---|
| Logits against llama.cpp `cuda_unfused` | KL mean **4.3e-4**, max 1.9e-3; same top-1 at 8 of 8 positions |
| llama.cpp against itself on this prompt (§12) | KL mean 4.1e-4 to 6.8e-4, max 2.5e-3 |
| Layer outputs, all 48 slots | mean relative RMS 0.5 % to 4.6 % by slot, cosine above 0.977 |
| Experts selected | 43 of 3072 differ from the reference's; 310 in another order |
| GPU against the CPU twin | every register and all the state bit-identical at the 8 positions |
| Peak VRAM on the card | 19.4 GiB (16.9 GiB of weights) |

When a near-tie makes the two sides pick a different last expert, that visit's
expert sum differs a lot (up to 50 %) while the layer output and the logits
stay within noise: the model is not sensitive to it, the per-expert tensors
are.

What was added for it:

- **Interim device layouts for six formats.** Q5_0 and IQ4_NL become Q8_0-layout
  rows; Q6_K, IQ4_XS, Q4_K and Q5_K become rows of 8-bit weights with F32
  scales (and minima for the affine K-quants). The converters reproduce ggml's
  values bit for bit on the fixtures; one row-product kernel (`quant/rows`)
  serves the four layouts. Cost until native kernels exist: 16.90 GiB of
  weights instead of 14.64, 4.34 GB read per token instead of 3.97, so a ceiling
  of **216 tok/s at context 1024** instead of 236 (187 at 21k, 133 at 84k).
- **The remaining layer shapes** in `blocks/inkling/layer.zig`: global attention
  (three input norms, input-dependent convolution taps, position scaling with a
  deterministic `log`, a KV cache of the whole context), the loop controllers
  and messages of passes 2 and 3, the pass boundary, the head.
- **One PTX module per model** in the build, and a harness
  (`tests/ref_layer.zig`) that walks the model visit by visit on the CPU twin,
  compares every named reference tensor, then the logits, then the GPU.

Speed of this plan, for the record (context ~20-40, SM clock 1950 MHz, 61 °C):
**162 ms per token (6.2 tok/s) launched one by one, 158 ms as one CUDA graph.**
llama.cpp is at 18 ms. These operations are the definition, written to be
checked: one thread walks a whole matrix row, attention is three passes
through registers. The second half of step 5 is to give the hot operations
efficient kernels of their own, as the expert products already have (§13),
without fusing them.

Known costs to deal with:

- The driver takes **141 s to JIT the model's 13 MB of PTX** the first time
  (then its cache serves it instantly). Embedding a cubin assembled at build
  time (§8, choice 8) removes that; fewer variants shrink it (the comptime
  stack depth alone adds 11).
- The CPU twin takes ~10 s per token on the whole model.

## 16. Step 5, validation on every prompt, and where the time goes (2026-11-22)

### Logits against llama.cpp, all prompts

`zig build test-inkling -Dref-model-prompt=…`, against `cuda_unfused`. The
8-token prompts run the CPU twin and the GPU; the 2048-token prompt runs the
GPU alone (`-Dref-model-twin=false -Dref-model-positions=2048`, 6 minutes at
this speed) and is compared on its last 32 positions.

| Prompt | KL mean / max | top-1 | llama.cpp against itself (§12), KL mean / max |
|---|---|---|---|
| p1 English | 4.3e-4 / 1.9e-3 | 8/8 | 4.1e-4 to 6.8e-4 / 2.5e-3 |
| p2 code | 6.7e-5 / 1.3e-4 | 8/8 | 5.4e-5 to 2.2e-4 / 5.5e-4 |
| p3 French | 3.4e-4 / 1.3e-3 | 8/8 | 2.8e-4 to 6.0e-4 / 2.4e-3 |
| p4 chat tokens | 5.4e-3 / 2.0e-2 | 8/8 | 3.6e-3 to 7.2e-3 / 3.0e-2 |
| long1, last 32 of 2048 | 6.1e-3 / 8.8e-2 | 32/32 | 4.9e-3 / 6.4e-2 |

On p1 to p4 every register and all the state are bit-identical between the GPU
and the CPU twin. The worst position of long1 (2018) is also the worst one
between llama.cpp's own configurations. The harness accepts a mean KL of 2e-3
on plain prompts and 2e-2 on p4 and long prompts, about three times the
reference's own spread. Peak on the card: 19.8 GiB with 1.7 GiB of desktop.

Perplexity is not measured yet: it needs a text longer than the references we
have, at 170 ms per token. It comes with the faster kernels.

### A bug that the two-tier validation could not see

The first run of long1 gave a KL of 7.2 and the same top-1 at 4 positions of
32, while every 8-token prompt was within noise. Found in three steps:

1. A reference with the logits of every position of the first 1100 tokens
   (scratch, 880 MB, deleted): KL within noise up to position 1022, then about
   5 from **position 1023 on**. A cliff, not a drift.
2. llama.cpp in decode mode on the same tokens agrees with its batch mode
   across that position (KL 2.0e-3 over positions 1010 to 1099, same top-1 at
   87 of 90): the reference was not at fault.
3. The first layer alone, with its named tensors dumped at the 1100 positions:
   `Qcur`, `Kcur`, `Vcur`, `Rcur` right everywhere, `kqv_out` exactly zero from
   position 1023, **GPU and CPU twin still bit-identical**.

The cause: `@min(pos, span - 1) + 1`, the number of keys a query sees. In Zig,
`@min` with a comptime bound returns the narrowest integer type that holds the
bound, here `u10` for 1023. Adding 1 overflows it at position 1023; without
safety checks the result was 0, so the softmax and the weighted sum ran over no
key at all. The same expression in the same optimisation mode gave the same
wrong value in the kernels and in the twin. `@min(age, extent) * n_head` had
the same flaw (a `u11` multiplied by 8) and happened to give the right value.

What changed:

- The three expressions convert to `u32` explicitly (`visibleAt` in
  `blocks/inkling/layer.zig`).
- **The harness builds the CPU twin in ReleaseSafe.** The twin is the
  definition the kernels are compared with, and kernels have no checks: an
  overflow must stop the twin. The old code now panics with "integer overflow".
  Cost: none measurable (21 tokens of the whole model, weights load included,
  in 4 minutes).
- `-Dref-model-edges` runs a few tokens, twin and GPU, around the positions
  where position arithmetic changes regime: 1021 to 1026 (the window fills,
  global layers pass the reach of the relative bias, the ring of 1025 cells
  wraps), 2048 to 2051 (second wrap), 4093 to 4095 (end of the context). From
  an empty state: it checks that the twin gets through with its checks on and
  that the GPU leaves the same bits, not the values. Passes at the 13
  positions.

What it says about the validation chain (§5.4): "GPU equals twin" proves the
kernels compute the definition, not that the definition is right; and the
check against llama.cpp only covered 8 positions. Every regime of the model
needs a reference prompt that reaches it. Still not covered: a context beyond
the window on real text with the twin (the edge runs start from an empty
state), and anything past position 2048 against llama.cpp.

Seen on the way: llama.cpp with fusion off decodes these 1100 tokens at
49.6 tok/s (20.2 ms per token, `refdump` decode mode, logits copied to the host
at the last 90 positions only).

### Where the 170 ms go

`-Dref-model-profile` times every launch of the plan at a given position: each
is queued 16 times back to back, so its time includes the gap to the next
launch. Context 1024, SM clock 1950 MHz, 60 °C, working tree on `a46854f`.
The sum is **160 ms**, for a step measured at 170 ms as a whole (191 ms at
context 2048, where global attention is longer).

| Operation | per token | µs each | ms per token |
|---|---|---|---|
| `head_logits` (200 058 rows of 2304) | 1 | 12 506 | 12.5 |
| depth-mix weights (`attn_`, `ffn_`, `loop_msg_`, `head_`) | 120 | 129 to 318 | 24.2 |
| loop controller gates (rows of 4608, F32) | 96 | 232 | 22.2 |
| `ffn_moe_logits` (router) | 48 | 194 | 9.3 |
| `attn_softmax` | 48 | 173 | 8.3 |
| expert products, level-0 versions | 96 | 165 and 91 | 12.2 |
| dense products of attention (q, k, v, rel, gate, output, sink) | 336 | 56 to 98 | 25.1 |
| RMS scales (one thread, 2304 elements) | 370 | 43 to 50 | 17.1 |
| `attn_scores`, `kqv_out` | 96 | 75 and 55 | 6.2 |
| everything else | 2354 | 2 to 30, a few above | 22.9 |

Reading:

- **Everything expensive is one thread walking a row.** A dot product of 2304
  elements by a single thread costs 45 to 200 µs whatever the format; the
  operations above are that, once per row or once per kernel. Bandwidth is not
  the limit anywhere: the dense matrices of a visit are a few MB.
- **A simple kernel costs 2 to 8 µs.** The element-wise operations (2304
  independent items) are there already, and they are most of "everything
  else"; the rest of that line is the same serial pattern on shorter rows
  (controller gains, clip factors, dynamic taps, top-k). About 2000 simple
  launches make some 10 ms (estimated from the table): the floor of an
  unfused plan with this many operations, and what step 6 removes.
- The canonical dot product (§13: 32 lanes, butterfly sum) was defined so that
  a warp can share a row and leave the same bits as the single thread. So most
  of this table can be made fast **without changing a single result**: dense
  and float products, RMS scales and clip factors, controller gates, mix scores as
  warp-per-row phases (`width = 32`, `part`, `store`), the staged expert
  products that already exist, and the same for the head.
- Three operations are serial by definition and need a new definition, hence
  a new validation against llama.cpp: the softmax sum over the keys, the
  weighted sum of values (`kqv_out`), and the top-k of the router.

Rough target after that, estimated, not measured: 3565 launches at 3 to 6 µs,
plus 3.4 ms of expert products and 1 to 2 ms of head, so 16 to 22 ms per token
for an unfused plan, against 18 to 20 ms for llama.cpp. The exit criterion of
step 5 is within reach but not by a wide margin; if it falls short, the gap is
the launch floor, which is step 6's subject.

## 17. Step 5, second half: efficient unfused kernels (2026-11-23)

Three batches on top of `5c8187a`. SM clock 1920 to 1965 MHz, 60 to 71 °C
throughout.

**Batch 1, bit-identical.** Every operation that was one thread walking a row
became one warp per row (`byWarp` in `blocks/inkling/layer.zig`: `width = 32`,
`part`, `store`): dense and float products, RMS scales, clip factors, mix
scores, controller gates, the head; the layer uses the staged expert products
(§13); short rows computed by one thread use `quant.float.dotRowFixed`, which
keeps the 32 partial sums in registers (the attention scores spent 1700 of
2500 instructions on local memory); the router's top-k ranks each expert in
parallel. Rows are spread one warp per CTA until there are two CTAs per SM:
64 rows in 4 CTAs were limited by the 4 SMs running them (44 µs, then 9).
The harness prints a fingerprint (hash of the outputs and of the state): it
is unchanged on p1, on the first layer and on the 2048 tokens of long1, so
none of this changed a bit. The ReleaseSafe twin caught a second latent bug
on the way (`alignForward` on a CTA size that is not a power of two, host
side only).

**Batch 2, a new definition of the attention sums.** The softmax denominator
and the weighted sum of values were serial over the keys (170 and 55 µs per
layer at 1024 keys). They are now defined for threads that share them: keys
in chunks of 1024 ages, a chunk shared by the 32 lanes of a warp (32
consecutive ages each, newest first), lanes added in butterfly order, chunks
one after the other; the maximum is taken by blocks of 32; the values are
weighted by unnormalised terms and divided once. Revalidated against
`cuda_unfused` (KL mean / max, top-1): p1 4.3e-4 / 1.9e-3 8/8, p2 6.7e-5 /
1.3e-4 8/8, p3 3.4e-4 / 1.3e-3 8/8, p4 5.4e-3 / 2.0e-2 8/8, long1 7.3e-3 /
9.7e-2 32/32; GPU and twin bit-identical on p1 and at the context edges.

**Batch 3, the two attention kernels read adjacent memory; bit-identical.**
After batch 2 a warp of `kqv_out` was the 32 lanes of the definition, each on
its own share of ages: every load of the warp touched 32 cells of the KV
cache. Likewise `attn_scores`, one thread per key. Same numbers, other
threads:

- `attn_scores` is a warp per (head, key): its lanes read the 128 elements of
  the key side by side (`quant.float.rowPartFixed`, the canonical row product).
- The values take two kernels. `attn_value_parts`: one thread per (chunk, KV
  head, lane of the definition, column); the threads of a warp read 32
  neighbouring columns of the same cell, a thread reads its value once for the
  three heads that share the KV head, and writes its three parts to a register
  (`kqv_part`, 32 parts per output element). `kqv_out`: one thread per output
  element adds its 32 parts in butterfly order (`quant.group.sumUnrolled`),
  then the chunks, and normalises.

Fingerprints unchanged on the first layer, p1 and long1, so the KL figures of
batch 2 stand; GPU and twin bit-identical on p1 and at the context edges.
Per layer visit at context 1024: `kqv_out` 46.9 µs to 5.5 + 3.7 µs,
`attn_scores` 34.8 to 15.3 µs.

| One token step, CUDA graph | §16 | batch 1 | batch 2 | batch 3 |
|---|---|---|---|---|
| context ~40 | 170 ms | 19.1 ms | 19.2 ms | 19.2 ms (52 tok/s) |
| context ~2080 | 180 ms | 49.1 ms | 23.4 ms | 19.3 ms (18.8 to 20.5, three runs) |
| context 1024, sum of the profile | 160 ms | 32.8 ms | 24.9 ms | 21.9 ms |

3837 launches per token now. The step no longer depends on the context up to
2048 tokens.

**Against llama.cpp**, decode of a prompt, logits brought back to the host at
every token on both sides, two rounds with the order reversed, SM clock 1920
to 1950 MHz and 62 to 71 °C during every decode (tok/s; llama.cpp `690b87d88`):

| | long1, 2048 tokens | its first 256 tokens |
|---|---|---|
| neutrino, unfused, CUDA graph | 50.3, 50.9 (51.9 in a third run) | 50.5, 51.8 (52.1) |
| llama.cpp, fusion off | 50.1, 50.1 | 50.7, 50.9 |
| llama.cpp, default | 51.9, 52.4 | 54.0, 54.3 |

Before batch 3 the 2048-token decode was at 43.9 tok/s. Unfused against
unfused, neutrino is level with llama.cpp at both contexts (within the 3 %
spread of its own runs). Against llama.cpp's default, which fuses some
operations, it is 2 % behind on 2048 tokens and 5 % behind on 256.

**Step 5 is closed on these numbers (decision of 2026-11-23).** The criterion
says "unfused ... at least as fast as the reference engine": like for like it
is met; against the default build 2 to 5 % are missing, and what separates
the two is fusion, which is step 6. Perplexity has not been measured (KL and
top-1 only); it stays open.

What the profile at context 1024 leaves (21.9 ms): about 8.3 ms in the
kernels that read the weights (experts 3.3, attention products 3.8, head
1.2), at roughly half of the bandwidth (estimate, from the 57 % of the expert
products); `attn_scores` 0.7 and the values 0.4;
and about 12.5 ms in some 3700 small launches at 2 to 9 µs each: the launch
floor, more than half of the step, and the subject of step 6.

Left open in the attention kernels: `attn_scores` reads each key three times
(once per head of its KV head) and launches a warp per (head, key) whatever
the context, 98304 warps on a global layer. A warp phase that returns several
sums per item would read the key once; not done, it is 0.7 ms of 19.

## 18. Step 6, first experiment: packing the small operations (2026-11-23)

Question: of the 19 ms of an unfused token step, about 12 are spent in some
3700 small launches (§17). Is that the price of launching, which fusion in
the cheapest sense (fewer kernels, same code) would remove?

**What was built.** A phase can be a *sequence* (`desc.Phase.stages`): other
phases run in order inside one kernel, on a fixed grid, with a grid barrier
where their kernel boundaries were. `desc.pack` turns every run of
consecutive operations that do not ask for a grid of their own
(`Phase.own_grid`: the dense products, the attention scores and values, the
expert products) into one sequence. The bodies are the operations' own, so
the bits cannot change. The blocks of Inkling declare
`phases = desc.pack(ops)`; the engine launches a sequence on
`SequenceGrid` (one CTA per SM by default). The barrier is the megakernel's
`Gate` on a counter of its own (`Step.seq_arrivals`), whose starting value
lives on the device (`Step.seq_base`) because a captured graph cannot pass a
different argument to each launch.

**Result: the same bits, 4.7 times fewer kernels, the same time.**

| Whole model, p1 then long1 | unfused | packed |
|---|---|---|
| launches per token | 3837 | 824 (3837 stages) |
| fingerprint p1 | `7802cfd6b9543ffb` / `03e6c65c073441ab` | same |
| fingerprint long1 | `526e78171869f2b1` / `39d9a21ed27c7150` | same |
| one step in a CUDA graph, context ~40 to ~80 | 19.2 to 19.3 ms | 18.8 to 19.8 ms (sequences of 82 x 32) |
| decode of long1, logits to the host | 19.3 to 19.9 ms | 20.0 ms |

SM clock 1940 to 1950 MHz, 61 to 66 °C. Other grids for the sequences
(ms per token, context ~80): 82 x 64 18.6 to 19.5; 82 x 128 19.2; 82 x 256
22.4; 82 x 512 27.3; 41 x 64 19.7; 16 x 256 22.8; 8 x 512 29.6; 4 x 512 33.6;
2 x 1024 48.7; 1 x 512 69.5; 1 x 1024 73.7.

Profile of the packed plan at context 1024 (sum 18.7 ms), the sequences by
what a stage costs in them:

| Sequence (first operation..stages) | per token | µs each | µs per stage |
|---|---|---|---|
| `loop_msg_scale..37` (messages, three controllers, norms) | 24 | 116.5 | 3.1 |
| `attn_out..21` (controlled layers: to the router) | 24 | 54.1 | 2.6 |
| `attn_out..15` (plain layers) | 24 | 33.4 | 2.2 |
| `attn_sink..15` (convolutions, clips, KV store, bias table) | 40 | 27.3 | 1.8 |
| `attn_mix_scale..8` | 19 | 19.6 | 2.5 |
| `attn_block_max..4` (softmax) | 40 | 13.6 | 3.4 |
| `ffn_moe_situ..2` | 48 | 10.0 | 5.0 |
| `ffn_moe_weighted..4` | 48 | 9.1 | 2.3 |
| `kqv_out..3` | 48 | 6.1 | 2.0 |

**What it says.**

- A small operation costs 2 to 3 µs whether it is a kernel of its own or a
  stage behind a grid barrier. The launch was never the cost (an empty graph
  node is 0.6 µs, §11): the cost is inside. The likely parts, not measured
  one by one: each stage reads from L2 what other SMs wrote in the previous
  one, a row sum is 72 dependent steps on loads that 32 lanes make at 32
  different addresses, and the barrier itself is 0.7 µs (§11).
- These bodies need many SMs. On one CTA the step takes 74 ms: a warp that
  shares a row makes uncoalesced loads, and one SM serves few of them at a
  time (already seen in §17: 64 rows on 4 SMs, 44 µs).
- So "kernels per token" is not the metric that moves the time here. What
  has to drop is the number of synchronisation levels on the critical path
  of a visit (about 18 reductions deep on a plain layer, each a round trip
  through global memory today) and the latency of each.
- A layer visit at context 1024 is now about 183 µs of kernels that read the
  weights (96 µs of traffic at full bandwidth) plus 119 µs of small
  operations on a plain layer, 256 µs on a controlled one. The small
  operations are half of the step; the controllers alone 2.8 ms per token.

**Kept.** Sequences, `pack`, `-Dref-model-fused` (decode with the packed
plan), the profile of either plan and the sweep of the sequence grid: they
cost nothing unfused, and a hand-fused stage will need the same vehicle. The
host side of a sequence (`runOnHost`) is not exercised by any test yet.

**Next.** Hand fusion of the small operations, one chain at a time, bits
checked against the operations by the fingerprint: operands kept in shared
memory by one CTA (the `prepare` hook) so that sums read contiguous local
memory, element-wise operations recomputed in place of being stored and
read back, reductions only where the model has them. First candidate: the
loop controllers (2.8 ms per token in 37 stages). The megakernel in the sense
of one launch per token is not what this experiment argues for.

## 19. Step 6: what a small kernel costs, wide loads, the loop controllers by levels (2026-11-23)

Working tree on `c247442`. SM clock 1940 to 1950 MHz, 61 to 66 °C (case fans
on from this section on).

### Three wrong guesses, and the instrument that was missing

§18 left an interpretation unmeasured: why a small operation costs 2 to 3 µs.
Three explanations were tried on the per-operation profile of the harness,
each as a change of `quant.float.rowPart`, and none moved it:

| Guess | Change | Controller gate (64 rows of 4608) |
|---|---|---|
| a thread waits for one load per element | loads issued 8 at a time | 8.7 → 8.6 µs |
| a lane waits for each cache line of its share in turn | every line touched ahead | 8.7 → 9.4 to 10.1 µs |
| a warp load on 32 different lines costs 32 lines | lanes interleaved (another definition, other bits) | 8.7 → 6.7 to 7.1 µs |

The profile could not have settled it: it launches each kernel 16 times in a
row outside a graph, so it adds about 1 µs of host time per launch, reads
weights that the previous repetition left in L2, and moves by ±1 µs from one
run to the next.

The instrument is `nsys profile -t cuda --cuda-graph-trace=node` on the
harness decoding 1100 tokens, and `tools/nsys_ops.py`, which gives per
operation the duration of the kernel and the gap to the next one over the
last 32 tokens (operation names from `neutrino kernels`). Tracing costs
about 5 ms per token of wall time; the kernel durations add up to the
untraced step.

What the trace of the unfused plan says (context ~1100, 20.3 ms of kernels
per token):

- **The gaps are nothing**: 0.07 µs between two kernels of the graph, 0.5 ms
  per token in all.
- **A kernel that does almost nothing runs for 1.4 to 1.9 µs.** 41 of the
  operations are there.
- Kernels that read megabytes 10.0 ms; the three products of the controllers
  (gate, gain, forget) 2.7 ms; the other row sums 3.8 ms; the small
  operations 4.3 ms.
- A sum over 2304 elements took 3.1 to 4.5 µs, a gate 12 to 13 µs, a gain or
  a forget 7 to 8 µs.

### Wide loads

A model that fits those numbers: a kernel costs its floor, plus about 20 ns
for each load a thread makes one after the other (a lane of a 2304-element
sum made 72 or 144 of them, a gate lane 288). The remedy is in AGENTS.md
since the first day and had not been applied to the float rows: 128-bit
loads. `quant.float.rowPartWide` and `dotRowFixedWide` load four F32 at a
time (`ld.v4` needs 16-byte alignment: rows of tensors and register entries
have it) and add them in the same order: same bits, checked by a unit test
and by the fingerprints.

| Per kernel, nsys, context ~1100 | before | wide loads |
|---|---|---|
| RMS scale of 2304 elements | 3.1 to 3.4 µs | 2.1 to 2.4 µs |
| scales of a mix (up to 6 rows) | 4.4 to 4.5 µs | 2.9 to 3.2 µs |
| scores of a mix | 6.4 to 7.8 µs | 3.9 µs |
| controller gate | 11.9 to 13.2 µs | 8.2 to 10.1 µs |
| controller gain or forget | 7.0 to 7.8 µs | 4.8 to 5.3 µs |

Decode of 1100 tokens of long1, unfused: 20.44 → 18.72 ms per token (kernel
time in the trace 20.32 → 18.61 ms). A gate is still 8 to 10 µs: its 64 rows
come from DRAM, 4.5 cache lines per lane one after the other. That part of
the model (about 1 µs per miss a warp waits for) is inferred from this one
kernel, not isolated.

### The inputs of attention on a controlled layer, by levels

On the 24 visits of passes 2 and 3, the messages, the attention mix, the
three controllers, the three norms and the three operands are 37 operations
in a row: 164 µs per visit in the first trace, 123 µs with wide loads. Most
do not wait for one another. `controlled_inputs` in
`blocks/inkling/layer.zig` computes them in eight levels, each a phase:

1. RMS scales of the two banked states and of the mix states;
2. scores of the normalised states against the message and mix queries;
3. the four messages and the mixed inputs (each thread works the softmax of
   two to six scores out again);
4. per controller, the scales of its input and of its message;
5. the three low-rank gates (192 rows), the concatenated operand scaled on
   the way;
6. gain, forget and the blend, per element;
7. the three norm scales;
8. weighted norm and 16-bit operand, a sub-block of 16 per thread.

The messages and the mix go side by side, so do the three controllers
(each has its own entry of the controller registers now, the messages their
own mix registers), and an element-wise result is recomputed by whoever
needs it instead of being stored by one kernel and read back by the next.
Every value comes out of the same operations in the same order as at level
0: fingerprints identical on p1, on 1100 and on 2048 tokens of long1, in the
unfused plan (new registers) and in the fused one.

| | level 0, wide loads | fused |
|---|---|---|
| inputs of attention, controlled layer | 37 kernels, 123 µs | 4 launches (8 levels), 40 µs |
| launches per token | 3837 | 896 |
| one step in a CUDA graph, context ~1150 | 18.6 to 19.8 ms | 17.0 to 17.1 ms |
| decode of long1, 2048 tokens, logits to the host | 18.7 ms (1100 tokens) | 17.8 ms, 56.1 tok/s |

GPU and CPU twin bit-identical on p1 and at the context edges with the wide
loads and the new registers (the twin runs level 0; the host side of the
fused levels and of sequences is still not exercised by any test).

**Pair against llama.cpp**, decode of the 2048 tokens of long1, two rounds
with the order reversed, SM clock 1937 to 1950 MHz, 66 to 67 °C (tok/s):

| | round 1 | round 2 |
|---|---|---|
| neutrino, fused plan | 55.8 | 54.9 |
| llama.cpp, default | 47.7 | 47.8 |
| llama.cpp, fusion off | 46.3 | 46.3 |

Read with care: llama.cpp is 8 % below its own figures of §17 (51.9 to
52.4, and 50.1 unfused) and neutrino is not below its own (56.1 alone, an
hour earlier). The desktop was busier during this pair (2.8 GiB of VRAM
held by other applications instead of 1.4, the card at 37 % when idle), and
it seems to cost llama.cpp more. Against llama.cpp's best figures neutrino
is 5 to 8 % ahead; in this pair, 16 %. With that load the whole model peaks
at 21.2 GiB of VRAM, under the 22 GiB limit by less than 1 GiB.

Where the fused step stands (nsys, context ~1100, 17.9 ms of kernels in 896
launches per token): expert products 4.0 ms, head 1.3, dense attention
products 3.9, scores and values 1.4; then the sequences that are still
level 0 operations behind barriers: `attn_out..21` and `attn_out..15` (from
the attention output to the router, with the FFN controller) 2.3 ms,
`attn_sink..15/18` (convolutions, clips, KV store, bias table) 1.9 ms, the
softmax 0.7, the plain attention mix 0.5.

### Next

In order of what the trace shows: the same treatment for the chain from the
attention output to the router (2.3 ms) and for the one from the
projections to the scores (1.9 ms); the gate with its row brought into
shared memory by the whole CTA; wide loads in the kernels that read the
quantised weights, which are 10 ms and were not looked at with this model.

## 20. Build times (2026-11-23)

A change to a kernel had come to cost 8 to 10 minutes before its first number,
and a commit about 5. Measured step by step (`zig build --summary all`, a
weights path that does not exist so that nothing runs; 16 cores):

| | before | after |
|---|---|---|
| Kernels of the whole model, Zig to PTX | 49 s, one module on one core | 16 to 20 s, 8 modules side by side |
| PTX to machine code | 33 to 35 s of driver JIT at the first load | `ptxas` 4 to 6 s per module, side by side; nothing at load |
| Harness of the whole model, GPU alone | 60 s | 31 s |
| Same with `-Dref-model-profile` | 508 s | 33 s |
| Same with the CPU twin | 261 s | 229 s |
| `zig build test`, kernels in cache | about 4.5 min | 28 to 36 s |
| From a kernel edit to the first token of a GPU run | about 145 s | about 55 s |

Where the time was, and what changed:

- **Semantic analysis is not the cost**: 9 to 10 s for the kernels or for
  the harness, comptime evaluation of the model included. The rest is LLVM
  on one core.
- **The host unrolled the plan.** `inline for` over the 3837 launches of a
  token step made one specialised call per launch, in the engine and again
  in the profile (which also compared operation names at comptime). The
  host now walks tables in loops: `Layout.kernel_info` holds what a launch
  needs as run-time data, the plan was already a constant slice.
- **One module for 2475 kernels.** The set of a model can be cut in parts
  (`kernel_options.part`, kernel `index % parts`): the build compiles and
  assembles them side by side, and the engine loads several images.
- **Cubins.** A harness embeds the modules assembled by `ptxas` when the
  toolkit is installed (`-Dcubin`, choice 8 of §8), PTX otherwise. Same
  fingerprints either way, and the same speed in a pair alternated twice:
  17.32 and 17.39 ms per token against 17.18 and 17.33 (decode of 1100
  tokens, fused plan, 64 to 67 °C, 1938 to 1948 MHz).
- **The unit tests no longer build the harness of the whole model with its
  twin**: they build it on the first layer (23 s), and still compile and
  assemble every kernel of the whole model. What a commit no longer checks
  is that the branches of the harness that only exist for the whole model
  with the twin compile; `zig build test-inkling` does.

Not done: the twin of the whole model is still 229 s to build (one host
function per kernel, optimised with safety checks), needed only for a
validation against the twin; and the harness is rebuilt whenever a kernel
source changes, because it imports the model description (31 s).

## 21. Step 6: the rest of the layer by levels, and what the weight kernels execute (2026-11-23)

Working tree on `759a613`. SM clock 1932 to 1945 MHz, 65 to 67 °C.

### Levels everywhere in the layer

The treatment of §19 applied to the two chains the trace pointed at, on
every layer:

- **From the five projections to the scores** (15 operations, 18 on a global
  layer) in three levels: the sums that only need the projections side by
  side (sink, squares of Q and R scaled on the way, the taps of global
  layers); K and V, whose lanes run the short convolution of their own four
  elements, state write included, before squaring them; then one
  element-wise kernel for Q, the two cache cells and the bias table, the
  relative query worked out on the way.
- **From the attention output to the experts' input** (15 operations, 21
  with the fourth controller) in 8 or 11 levels: convolution and residual in
  one pass, the mix with its states normalised on the way, the controller as
  in §19, norm and operand per sub-block, the router's probabilities stored
  with its logits.
- Smaller ones: the weights of the keys computed by the lanes that add them,
  the gate applied by the thread that adds the values, the tail of the layer
  (weighted expert rows, convolution, residual) by one thread per element.

Same bits: fingerprints identical on p1, on 1100 and on 2048 tokens of
long1; the fused plan against level 0, both on the GPU, at the context edges
(`-Dref-model-edges` without the twin: positions 1021 to 1026, 2048 to 2051,
4093 to 4095, which no prompt reaches); GPU and CPU twin bit-identical at
level 0 after the refactors.

| Per layer visit, nsys, context ~1100 | §19 | now |
|---|---|---|
| projections to scores | 36.4 µs (47.3 global) | 10.4 + 5.3 µs |
| attention output to experts' input, plain layer | 34.4 µs | 29.8 µs |
| same, controlled layer | 62.4 µs | 35.5 µs |
| values, gate, operand | 7.6 µs | 5.3 µs |
| tail of the layer | 8.0 µs | 5.7 µs |
| softmax | 13.5 µs | 13.4 µs |

| | §19 | now |
|---|---|---|
| kernel time per token in the trace | 17.9 ms | 15.0 ms |
| launches per token | 896 | 992 |
| decode of 1100 tokens of long1 | 17.3 ms per token | 15.3 to 15.5 ms (65 tok/s) |
| decode of 2048 tokens of long1 | 17.8 ms (56.1 tok/s) | 15.8 ms (63.2 tok/s) |

Two things the trace corrected on the way:

- **A fusion can cost more than it saves.** One thread doing SITU and the
  operand for a sub-block of 16 hidden elements ran sixteen times two tanh
  and a sigmoid in a row: 11.1 µs, against 2.7 and 2.3 µs for the two
  kernels it replaced. What a thread does one thing after the other is the
  cost, loads or arithmetic alike. Undone.
- **A stage with more items than the sequence grid has threads pays a round
  per multiple.** The element-wise kernel of attention (30 000 items) has a
  grid of its own for that reason.

The plain layer gained little on the second chain (34.4 to 29.8 µs for 15
operations become 8 levels): its levels are 3.7 µs each, the router among
them (128 rows of 2304 on 82 warps). Not looked at further.

### The kernels that read the weights

They are 8.6 ms of the 15.0, at 37 to 52 % of the bandwidth (22 % for the
smallest, `attn_r_raw`). Read in the SASS
with `tools/sass_kernel.py` (instruction mix and loops of a function; the
counts were prepared by a subagent and its reading checked on two kernels):

- **No load of a weight or of the operand is wider than 32 bits** in any of
  them, and none spills (`LDL`/`STL`: zero).
- **Dense products** (Q8_0 rows, and the head): 14 load instructions per
  16 weights, 33 to 39 instructions in all. Four are weight words, one the
  F16 scale (shared by two sub-blocks, loaded for each), and **nine are the
  16-bit operand, read from global memory**, each lane at its own place:
  32 cache lines for one load instruction of a warp. A lane makes 56 or 70
  loads for its share of a row. 37 to 43 % of the bandwidth.
- **Expert products** (NVFP4): the operand is in shared memory
  (`LDS.128`), 4 global loads per 16 weights, one of them a table lookup
  whose address depends on the scale word just loaded; the loop is not
  unrolled, 77 instructions per 16 weights, about 20 of which rebuild the
  same constants, and the scale word is loaded again for each of the four
  sub-blocks that share it. 48 to 51 %.

Reading (to be tested, not measured): the dense kernels are held by the
number of cache lines their loads touch, mostly for the operand, since
they execute few instructions per cycle (about 0.15 warp instructions per
SM cycle on `attn_q_raw`, from the counts and its duration); the expert
kernels, which already stage the operand, are closer to an instruction
budget (about 0.76).

### Next

1. Dense products: the operand in shared memory, as the experts have it
   (`prepare`), and the 16 weights of a sub-block in one 128-bit load. Same
   bits. They are 5.0 ms per token with the head.
2. Expert products: what does not change in the loop out of it, wider loads
   of the codes, the scale word once per four sub-blocks. 3.6 ms.

## 22. Step 6: the weight kernels issue their loads together (2026-11-23)

Working tree on `9256a64`. SM clock 1935 to 1947 MHz, 65 to 67 °C.

§21 read the dense products as held by the cache lines of their operand.
Tested in two steps, each traced with nsys on the decode of 1100 tokens:

| Per kernel, µs | §21 | operand in shared memory | + weight loads issued together |
|---|---|---|---|
| `attn_q_raw` | 18.6 | 18.4 | 14.4 |
| `attn_gate_logit` | 19.3 | 21.2 | 14.2 |
| `attn_proj` | 20.5 | 20.2 | 17.3 |
| `attn_k_raw` / `attn_v_raw` / `attn_r_raw` | 7.5 / 6.9 / 5.0 | 8.8 / 8.2 / 8.3 | 8.0 / 8.8 / 7.0 |
| `head_logits` | 1202 | 1053 | 727 |

- **The operand was not what held them.** Copied once per CTA to shared
  memory (`moe.stageOperand`, as the experts have it), it left the three
  large products where they were, gave the head 12 %, and cost the small
  ones 1 to 3 µs for the copy and its barrier. The reading of §21 was wrong
  for the large layer products.
- **The order of the loads was.** `quant.rows.rowPart` now loads the 16
  weights of every sub-block of a lane's share first, one 128-bit load each
  where rows start on 16-byte boundaries, and their scales, then computes.
  Interleaved with the sums they were seven waits per four sub-blocks, on a
  row that comes from DRAM. In the SASS `attn_q_raw` goes from 400 to 296
  instructions, and a lane from 56 or 70 global loads to 10 (5 `LDG.E.128`,
  5 `LDG.E.U16`), the operand in 10 `LDS.128` and 5 `LDS`. The head reads
  576 MB in 727 µs: 85 % of the bandwidth. `attn_q_raw` is at 56 %.
- Kept from the first step: the copy of the operand for matrices of at
  least 2000 rows (`dense_stage_min_rows`); the small ones read it from
  global memory as before.
- The same order of loads in `quant.nvfp4.rowPart` (the words of the share,
  then the scales they point at, then the sums) gives the expert products
  little: `gate_up` 46.3 to 43.0 µs, `down` unchanged. They are not held by
  the same thing.

Same bits throughout: fingerprints identical on p1 and on 1100 and 2048
tokens of long1; fused plan and level 0 identical at the context edges, with
the same hashes as before the change; GPU and CPU twin bit-identical at
level 0 on p1 and at the edges. A safety-checked unit test caught two
integer overflows of the kind noted in AGENTS.md (`sub % 4`, and `@min` with
a comptime bound, each multiplied afterwards) before any kernel ran.

| | §21 | now |
|---|---|---|
| kernel time per token in the trace | 15.0 ms | 13.8 ms |
| decode of 1100 tokens of long1 | 15.3 to 15.5 ms per token | 13.7 to 14.0 ms (71 to 73 tok/s) |
| decode of 2048 tokens of long1 | 15.8 ms (63.2 tok/s) | 14.75 ms (67.8 tok/s) |

Two traces of the same code differ by about 1.5 µs on a kernel of 15
(`attn_scores`, untouched, read 18.1 then 15.9 µs): only the large effects
above are established; the small products and the expert figures are within
that noise.

Where the 13.8 ms are now: expert products 3.4, dense products of attention
3.3, the head 0.75, scores and values 1.2; the levels of the layer about 5.

## 23. Step 6: the levels one by one, and what an expert kernel waits for (2026-11-24)

Working tree on `345e81e`. Measurements and counts only; nothing was changed
in the kernels. SM clock 1952 MHz, 60 °C.

### Every level as a kernel of its own

`-Dpack=false` makes `desc.pack` leave the fused plan unpacked: each level is
launched alone and an nsys trace times them one by one (the option reaches
the model description in both compilations, which must build the same
plan). 1893 launches per token; the decode of 1100 tokens runs at 14.2 ms
per token like this, against 13.7 packed.

| | ms per token | launches |
|---|---|---|
| kernels that read the weights | 7.6 | 385 |
| scores and values of attention | 1.4 | 96 |
| everything else | 5.7 | 1412, 4.0 µs each |

A kernel that does almost nothing runs for 1.34 to 1.47 µs (`loop_prelude`,
`result_norm`, `attn_mix`). At that floor the 1412 small launches would be
2.0 ms; 3.7 ms are above it, 2.7 of them in fourteen levels:

| Level | per token | µs each | above the floor, µs per token |
|---|---|---|---|
| `attn_weigh` (weights of the keys and their sum) | 48 | 8.3 | 333 |
| `attn_scales` (sink, squares of Q and R) | 48 | 7.1 | 283 |
| `loop_in_ctrl_gates` (three gates) | 24 | 12.9 | 278 |
| `loop_in_ctrl` (three blends) | 24 | 11.7 | 246 |
| `ffn_router` | 48 | 5.7 | 211 |
| `ffn_x` (norm and operand per sub-block) | 48 | 5.5 | 206 |
| `attn_outputs` | 48 | 5.0 | 187 |
| `ffn_in_scores` | 48 | 4.9 | 170 |
| `ffn_ctrl_gates` | 24 | 7.8 | 154 |
| `attn_block_max` | 48 | 4.2 | 142 |
| `attn_kv_scales` | 48 | 4.3 | 141 |
| `ffn_tail` | 48 | 4.1 | 136 |
| `ffn_ctrl_blend` | 24 | 6.0 | 111 |
| `loop_in_x` | 24 | 5.0 | 109 |

Alone, a level has its own grid; in a sequence it shares the 82 x 32 grid,
so these are relative weights, not the cost of each stage of the packed
plan.

### The expert products

Counts prepared by a subagent on `345e81e` (variant 4, NVFP4), its reading
of `ffn_moe_down_scaled` checked in the SASS (`inkling_2_mini_v4_o56`).

| | gate_up | down |
|---|---|---|
| rows = warps per launch | 18 432 | 18 432 |
| CTAs (512 threads, 40 registers) | 1152 | 1152 |
| CTAs resident at once (3 per SM: threads and registers both at the limit) | 246 | 246 |
| waves of CTAs per launch | 4.68 | 4.68 |
| weights read | 23.9 MB | 11.9 MB |
| time at 936 GB/s | 25.5 µs | 12.8 µs |
| measured (§22) | 43.0 µs | 28 µs |
| instructions of a lane's row share | 391 | 240 |
| instructions per 16 weights | 72 | 73 |
| warp instructions per launch | 9.8 M | 6.6 M |

What a CTA does between its start and its end, in dependent trips to global
memory:

- **Entry**: the step pointer, then the row count; the visit table.
- **Copy of the operand**: each thread stores a word before loading the
  next, so 2 or 3 trips one after the other (1 or 2 for `down`). The
  integer sums are copied too and never read by an NVFP4 row.
- A CTA barrier.
- **The row share**: the base of the register arena (loaded three times per
  thread in all), then the expert index `moe_topk` and the tensor pointer,
  then the words of the weights, then the scale table. The first sub-block
  of each lane is loaded last, inside a branch the compiler could not
  remove (`first < end`), after the others and their table lookups: one
  more dependent trip. Five in all.
- **The store**, on one thread per row: the arena base again, `moe_topk`
  again (33 loads of the same word per row), the per-expert scale, then
  the multiplication and the store.
- A second CTA barrier, at which every thread of the CTA waits for those
  stores, and which protects scratch memory that no further round will
  overwrite: these kernels run one round.

Other counts: the decode of 16 weights is 39 to 40 instructions, 13 or 14
of which re-create three constants that the PTX defines once (ptxas
materialises them before each use); every lane now issues the loads of the
largest share, 20 for `gate_up` and 12 for `down`, whatever its own; no
spill.

Reading (not measured): at one instruction per cycle and per scheduler the
instructions alone are 15 µs (`gate_up`) and 10 µs (`down`) of the 43 and
28. The rest is each wave of CTAs waiting through twelve to fourteen dependent
trips and two barriers, 4.68 times over, the weights being one trip among
them. That is why loading the weights together gave so little here.

### For the next session

Experts, same bits, in the order of what the counts point at:

1. The expert index, the per-expert scale and the tensor pointers put in
   scratch memory by `prepare`, so that neither the row share nor the store
   goes to global memory before the weights.
2. The first sub-block loaded with the others (no branch around turn 0).
3. The operand copied with its loads issued before its stores, without the
   sums for NVFP4.
4. No barrier after the last round of a phase (`runOnDevice`, every staged
   phase).

Every kernel: the three addresses a kernel reads from `Ctx` (step, visit
table, register arena) passed as launch arguments, which a captured graph
keeps: one dependent trip less at the entry of each of the 992 launches.

Levels: the fourteen above. Not looked at yet beyond their time.

Estimates, to be checked by a trace: the expert list could bring `gate_up`
from 43 to about 34 µs and `down` from 28 to about 20 (0.8 ms per token);
the launch arguments 0.2 ms.

### Two of them tried the same night

Items 2 and 4 of the expert list, on top of `8e6f153`: the first sub-block
of a lane is no longer behind a test (`quant.nvfp4.rowPart` and
`quant.rows.rowPart`), and `runOnDevice` no longer ends a phase on a barrier
after its last round. Same bits: fingerprints identical on p1 and on 1100
and 2048 tokens of long1, fused plan and level 0 identical at the edges,
GPU and CPU twin bit-identical at level 0.

**No effect that a trace can show.** `gate_up` read 48.8 µs after against
43.0 before, `down` 27.2 against 28.5; over the traces of this night
`gate_up` has read anywhere from 39.8 to 48.8 µs on code that did not touch
it. The desktop kept the card 17 to 47 % busy while these ran. The decode
went from 13.68 to 13.43 ms per token on 1100 tokens and from 14.75 to
14.04 ms on 2048 (71.2 tok/s), but the second run was also 7 °C cooler and
15 MHz faster (59 °C, 1958 MHz): not attributed.

What this says about the method: one trace per variant resolves an effect
of 20 % on a kernel, not of 5 %. For the rest of the expert list the two
variants have to be compared in the same process, or on a card that the
desktop leaves alone.

## 24. Step 6: the same measurements on a card at rest (2026-11-24)

The desktop left alone for a morning: 0.85 to 1.1 GiB held by the
compositor, nothing else on the card. Every run under the watchdog, SM clock
1923 to 1970 MHz, 57 to 69 °C (each line below gives its own). Binaries
built once and run again and again, so that two runs differ by nothing but
the moment.

### What the desktop was costing

| long1, fused plan | evening of the 23rd | at rest |
|---|---|---|
| decode of 1100 tokens, ms per token | 13.43 to 13.68 | 11.84 to 11.88 |
| decode of 2048 tokens, ms per token | 14.04 to 14.75 | 12.16 to 12.17 |

Same commit (`d36e1cf`), same fingerprints. 13 % of last night's time was
the desktop. It showed again during the morning: for the first ten minutes
something kept the card 11 to 21 % busy between runs and held 0.1 GiB more,
and the decode of 1100 tokens ran at 12.3 to 12.5 ms per token; it stopped
and the same binaries ran at 11.8.

### What a measurement resolves now

- **A plain decode of 1100 tokens repeats within 0.04 ms per token**
  (0.3 %) at the same temperature. The first run after a pause is cooler
  (57 to 59 °C against 66 to 67, 1954 to 1963 MHz against 1931 to 1937) and
  0.05 to 0.08 ms faster: compare runs that follow other runs.
- **Two nsys traces of the same binary agree within 0.3 % kernel by
  kernel** (`attn_scores` 14.51 and 14.50 µs, `head_logits` 655.79 and
  655.88, `gate_up` 40.37 and 40.43). Last night the same kernel moved by 1.5
  to 4 µs from one trace to the next. A trace adds 0.9 ms per token to the
  decode and none of it to the kernels.

### Against llama.cpp

Two rounds, the order reversed in the second, logits read at every token,
`d36e1cf`. Peak VRAM 18.9 GiB (neutrino) and 17.1 GiB (llama.cpp).

| long1 | neutrino | llama.cpp | llama.cpp, fusion off |
|---|---|---|---|
| 2048 tokens, tok/s | 82.3 and 82.2 | 58.61 and 58.66 | 55.04 and 55.03 |
| 256 tokens, tok/s | 85.8 and 86.2 | 59.16 and 59.11 | 55.51 and 55.55 |

1.40 times llama.cpp at 2048 tokens and 1.45 at 256; 38 % of the bandwidth
ceiling (216 tok/s at context 1024). 1935 to 1948 MHz, 63 to 69 °C.

### The two fixes of section 23, separated

`2a64fe8` put together three changes. Each was taken out alone in a
worktree, and the six binaries were run three times in rotated order; then
two traces of the ones that matter.

| Decode of 1100 tokens, 66 to 67 °C | ms per token |
|---|---|
| `8e6f153` (before the three) | 11.78, 11.79, 11.78 |
| `d36e1cf` (the three) | 11.86, 11.88, 11.88 |
| without the first sub-block of `quant.nvfp4.rowPart` | 11.74, 11.75, 11.75 |
| without the first sub-block of `quant.rows.rowPart` | 11.90, 11.90, 11.90 |
| without either | 11.78, 11.77, 11.78 |
| with the barrier after the last round | 11.89, 11.88, 11.88 |

| µs per launch, two traces each | `8e6f153` | `d36e1cf` | NVFP4 as before |
|---|---|---|---|
| `ffn_moe_gate_up_scaled` | 36.28, 36.28 | 40.37, 40.43 | 36.29, 36.27 |
| `ffn_moe_down_scaled` | 22.99, 22.96 | 22.85, 22.81 | 23.10, 23.09 |
| `attn_k_raw` | 7.52, 7.53 | 7.19, 7.18 | 7.17, 7.19 |
| `attn_v_raw` | 7.31, 7.30 | 7.00, 6.97 | 6.98, 6.98 |
| `attn_r_raw` | 4.79, 4.78 | 4.45, 4.43 | 4.45, 4.45 |
| `attn_q_raw` | 13.59, 13.59 | 13.76, 13.76 | 13.75, 13.76 |
| `attn_gate_logit` | 13.25, 13.25 | 13.41, 13.40 | 13.46, 13.42 |
| kernels, ms per token | 12.03, 12.03 | 12.19, 12.18 | 12.01, 12.02 |

- **The first sub-block of an NVFP4 row loaded without a test costs
  `gate_up` 4.1 µs (11 %)** and gives `down` 0.25: 0.12 ms per token lost.
  Last night's trace read 48.8 µs after against 43.0 before and I called it
  noise; it was the change. The register count did not move (40 on both
  sides). In the SASS of `d36e1cf` the loads of the first sub-block come
  first, alone, followed by the decode of its weights, and another turn's
  loads have sunk behind a branch: fewer instructions (496 against 544) and
  the loads less together than before.
- The same change in `quant.rows.rowPart` gives 0.33 µs to each of the three
  small dense products and takes 0.15 from each of the three large ones:
  0.03 ms per token gained.
- The barrier after the last round: nothing that 0.02 ms can show.

A fourth variant made every turn that a lane is sure to have unconditional
(`turn < sub_blocks / row_lanes`): `gate_up` 39.97 µs, `down` 22.51, decode
11.83 to 11.87 ms. So on `gate_up` the order that the test produced by
accident, first sub-block last, is the fast one, and nothing here explains
why.

Kept: the test back on every turn of `quant.nvfp4.rowPart`, the other two
changes as they are. 11.74 to 11.75 ms per token on 1100 tokens; one run of
2048 tokens at 11.97 ms (83.6 tok/s, 62 °C, 1934 MHz) against 12.16. Same
bits: fingerprints identical on p1 and on 1100 and 2048 tokens of long1,
fused plan and level 0 identical at the three context edges, KL against
llama.cpp unchanged (4.302e-4 on p1, 7.285e-3 on long1). The CPU twin was
not run again: both row shares are code it has already been compared with.

### Where the time is, at rest

Trace of the state kept, 32 tokens near context 1100, 12.0 ms of kernels per
token, 0.04 ms of gaps:

| | ms per token |
|---|---|
| expert products (`gate_up` 36.3 µs, `down` 23.1) | 2.85 |
| dense products of attention | 2.91 |
| scores and values of attention | 1.07 |
| head | 0.66 |
| the other 511 launches (the levels) | 4.54 |

Against the weights they read, `gate_up` is at 70 % of the bandwidth
(23.9 MB in 36.3 µs) and `down` at 55 %; the head at 94 % (576 MB in
656 µs).

### What changes in the method

- Compare variants as binaries built beforehand and run in rotation; a
  change of 0.3 % shows on three rounds.
- A change that the SASS says is right can cost 11 %: the count of
  instructions and of dependent trips of section 23 did not predict the sign
  of this one. The expert list of section 23 is to be taken one item at a
  time, each with its trace.
- Numbers taken with the desktop in use are good to 5 to 15 %, whatever the
  care.

## 25. Step 6: what an expert kernel is made of, measured (2026-11-24)

Same morning, card at rest, on top of `9ced3eb`. Decode of 1100 tokens of
long1; µs per launch are means over the 48 launches of a token, from traces
of 32 tokens; 1928 to 1948 MHz, 65 to 66 °C while traced.

### The expert index and the addresses in scratch memory: nothing

Item 1 of the list of section 23: the first lane of a CTA wrote the address
of its expert's rows, the address of its results and the per-expert scale
after the operand, and neither the row share nor the store went to the
registers or to the visit table any more. Same bits. `gate_up` 36.30 to
36.14 µs, `down` 23.10 to 23.69. Not kept. Section 23 expected 8 to 9 µs per
kernel from the list this item heads: those loads are the same few words for
every thread of an SM and come back from its cache; counting them as trips
to memory was wrong.

### Taking the kernel apart

Variants that compute something else on purpose, built in a worktree and
traced, never committed. They time what remains.

| µs per launch | `gate_up` | `down` |
|---|---|---|
| the kernel | 36.30 | 23.10 |
| the operand's copy stores zeros and loads nothing | 36.07 | 20.36 |
| a row share loads its words and decodes nothing | 33.72 | 18.50 |
| both | 32.73 | 17.78 |
| a row share returns 0 and loads nothing | 6.64 | 4.45 |
| that, and the copy loads nothing | 5.24 | 4.49 |

- **The weights arrive at 93 to 96 % of the bandwidth.** From the last line
  to "both", the loads of the rows add 27.5 µs for 23.9 MB (`gate_up`) and
  13.3 µs for 11.9 MB (`down`).
- **The rest adds to it instead of hiding behind it**: 5.2 and 4.5 µs for
  1152 CTAs that start, stage, meet at a barrier, sum and store with nothing
  to read; about 3 µs of decode; and the loads of the operand's copy, 2.7 µs
  in `down` and 0.2 in `gate_up`.
- The kernel after `gate_up` and the one after `down` are 0.5 and 0.8 µs
  faster when the products read no weights (`ffn_moe_situ` 2.31 to 1.80,
  `ffn_tail` 3.76 to 2.93): what the stream of weights pushes out of the
  cache, the next kernel fetches again.

So the count of instructions was not the lead either: all the decode is 3 µs
of 36.

### The operand copied in 16-byte pieces

`moe.stageOperand` copied word by word, each lane storing a word before it
loaded the next, up to five trips in a row. The words, the scales and the
sums are contiguous in the scratch memory: they are now one list of 16-byte
pieces, one `LDG.E.128` and one `STS.128` each, and a CTA has more lanes
(512) than the operand has pieces (360 at most), so a lane makes one trip.
Same bits.

| µs per launch, two traces each | before | after |
|---|---|---|
| `ffn_moe_down_scaled` | 23.10, 23.06 | 21.16, 21.10 |
| `ffn_moe_gate_up_scaled` | 36.30, 36.33 | 36.05, 36.03 |
| `attn_q_raw` | 14.00, 13.75 | 12.99, 13.04 |
| `attn_gate_logit` | 13.42, 13.40 | 12.63, 12.63 |
| `attn_proj` | 14.38, 14.36 | 14.17, 14.11 |
| `head_logits` | 655.87, 655.91 | 711.22, 708.35 |

### The head wants 1024 threads per SM, the experts 1536

The head lost 53 µs because its kernel went from 44 registers to 40: three
CTAs of 512 threads fit in an SM where two did.

| `head_logits` | µs |
|---|---|
| before: 2 CTAs of 512 threads per SM, copy word by word | 655.9 |
| 3 CTAs of 512 threads, copy in pieces | 708.4, 711.2 |
| 2 CTAs, held there by 36 KB of scratch memory, copy in pieces | 671.7 |
| the same reservation with the copy word by word | 683.5 |
| 1 CTA of 1024 threads, copy in pieces | 656.3, 656.1 |

The reservation costs 28 µs by itself (it is taken from the SM's cache), and
at equal occupancy the copy in pieces gives the head 12. A dense product of
100 000 rows or more now takes CTAs of 32 warps (`dense_one_cta_min_rows`).
The same CTAs on the expert products: `gate_up` 40.13 µs and `down` 25.78,
4 µs worse each. A kernel at 94 % of the bandwidth loses with more threads
reading; the expert kernels, where the fixed part weighs, gain.

### Result

| long1, fused plan, ms per token | `9ced3eb` | with both changes |
|---|---|---|
| 1100 tokens, three rotated rounds, 65 to 66 °C | 11.68, 11.74, 11.74 | 11.51, 11.53, 11.53 |
| 2048 tokens, one run | 11.97 | 11.78 (84.9 tok/s) |
| 256 tokens, one run | 11.60 to 11.66 (at `d36e1cf`) | 11.25 (88.9 tok/s) |

1.45 times llama.cpp at 2048 tokens (58.6 tok/s) and 1.50 at 256 (59.1),
on the llama.cpp figures of section 24. Fingerprints identical on p1 and on
1100 and 2048 tokens of long1, fused plan and level 0 identical at the three
context edges, KL against llama.cpp unchanged.

One caution on the instrument: `down`, whose code did not change between
them, read 21.10 and 21.16 µs in one binary and 21.36 and 21.65 in the next.
Two traces of one binary agree within 0.3 %; two builds within 2 %.

### What is left in the expert products

2.75 ms per token, of which 1.96 are the weights at the rate they arrive.
The fixed part (5.2 and 4.5 µs per launch, 0.47 ms per token) is the next
thing to look at: it is paid in full before a CTA asks for its first weight.
Two ways, neither tried: a row share that issues the loads of its weights
before the operand is staged, so that the copy and the barrier run while
they travel; fewer and longer-lived CTAs, each warp taking several rows of
its expert in turn. The decode (0.3 ms per token) comes after.

### The posts, with the bytes they read

Trace of `278912f`, 32 tokens near context 1100, 992 launches and 11.78 ms
of kernels per token (two traces: 11.777 and 11.783), 40 to 47 °C, 1962 to
1981 MHz. Bytes are those of the device layouts, summed over the 48 visits
from the profile of the weights file; the floor is those bytes at 936 GB/s.

| Post | ms per token | read per token | floor, ms | share of the bandwidth |
|---|---|---|---|---|
| expert products | 2.74 | 1874 MB | 2.00 | 73 % |
| `gate_up` (48 x 36.0 µs) | 1.73 | 1258 MB | 1.34 | 78 % |
| `down` (48 x 21.1 µs) | 1.01 | 616 MB | 0.66 | 65 % |
| dense products of attention | 2.80 | 1385 MB | 1.48 | 53 % |
| `attn_proj` (14.1 µs) | 0.68 | 361 MB | 0.39 | 57 % |
| `attn_q_raw` (12.9 µs) | 0.62 | 370 MB | 0.40 | 64 % |
| `attn_gate_logit` (12.6 µs) | 0.61 | 365 MB | 0.39 | 64 % |
| `attn_k_raw` (7.2 µs) | 0.35 | 122 MB | 0.13 | 38 % |
| `attn_v_raw` (7.0 µs) | 0.34 | 120 MB | 0.13 | 38 % |
| `attn_r_raw` (4.4 µs) | 0.22 | 47 MB | 0.05 | 23 % |
| scores and values of attention | 1.06 | 204 MB of KV | 0.22 | 20 % |
| head | 0.66 | 576 MB | 0.62 | 94 % |
| the other 511 launches | 4.52 | about 300 MB (F32, BF16) | 0.32 | 7 % |
| all | 11.78 | 4.34 GB | 4.64 | 39 % |

**Correction to the shares given above.** Sections 24 and 25 divided the mean
time of an expert launch by the bytes of an NVFP4 layer (23.9 and 11.9 MB).
The layers whose experts the file requantises read more, and the mean over
the 48 visits is 26.2 and 12.8 MB: `gate_up` is at 78 % of the bandwidth and
`down` at 65 %, not 70 and 55. For the same reason the loads that the
ablations isolate (27.5 and 13.3 µs) are at the floor of those bytes (28.0
and 13.7 µs), not at 93 to 96 % of it: part of the fixed 5.2 and 4.5 µs
already overlaps the weights, and what the expert products can still give
back is 0.74 ms per token at most.

## 26. Step 6: what the levels wait for (2026-11-24)

Card at rest, `278912f`, decode of 1100 tokens of long1, traces of 32 tokens;
39 to 52 °C, 1965 to 1982 MHz.

### Every level alone

`-Dpack=false`, two traces that agree within 2 %. 1412 launches of levels,
4.91 ms per token, of which 1.88 are the floor of a kernel (1.33 µs) and
2.95 are above it. In sequences the same levels take 4.52 ms in 511
launches: packing gives back 0.39 of the 1.88, so a stage of a sequence
costs about as much as a launch (1.1 µs, deduced from those two totals, not
measured directly).

| Level | per token | µs each | above the floor, µs per token |
|---|---|---|---|
| `attn_weigh` | 48 | 7.4 | 292 |
| `attn_scales` | 48 | 5.7 | 210 |
| `ffn_router` | 48 | 5.6 | 204 |
| `loop_in_ctrl_gates` | 24 | 9.8 | 203 |
| `ffn_x` | 48 | 4.7 | 163 |
| `attn_outputs` | 48 | 4.7 | 160 |
| `ffn_in_scores` | 48 | 4.5 | 153 |
| `loop_in_ctrl` | 24 | 7.6 | 151 |
| `ffn_ctrl_gates` | 24 | 7.5 | 148 |
| `ffn_tail` | 48 | 3.7 | 114 |
| `ffn_ctrl_blend` | 24 | 5.6 | 102 |
| `attn_block_max` | 48 | 3.4 | 101 |
| `attn_kv_scales` | 48 | 3.3 | 96 |
| `loop_in_scores` | 24 | 4.9 | 84 |
| `loop_in_x` | 24 | 4.3 | 72 |

### Five of them taken apart

Variants that compute something else on purpose, in a worktree, never
committed. "No tensor": the weights a body reads are replaced by a register
it reads already. "Body off": a row share returns 0, an element-wise body
stores a zero. µs per launch, each level alone:

| Level | whole | no tensor | body off |
|---|---|---|---|
| `ffn_in_scores` | 4.52 | 2.67 | 1.22 |
| `ffn_ctrl_gates` | 7.51 | 3.82 | 1.19 |
| `ffn_ctrl_blend` | 5.60 | 2.12 | 1.20 |
| `ffn_router` | 5.57 | 2.82 | 1.80 |
| `ffn_x` | 4.72 | 4.14 | 3.47 |
| `loop_in_ctrl_gates` | 9.78 | 4.53 | 1.22 |
| `loop_in_ctrl` | 7.63 | 2.14 | 1.23 |

- **A lane walks its share in a loop that loads, computes, then loads
  again**: `quant.float.sharePartScaled` takes two 16-byte loads and four
  fused multiply-adds per turn, and the next turn's loads wait for them. A
  gate is 36 turns, a score 18: 6.3 and 3.3 µs, about 180 ns per turn when
  one of the two loads is a weight and 75 when both are registers. The
  loads of a share issued before the first product would be one trip.
- `ffn_x` is something else: 3.5 µs remain when it only stores zeros. It
  makes 26 32-bit stores per thread (16 values, 8 words, a scale, a sum);
  its quantisation costs nothing (4.70 µs without it).
- The router's store (sigmoid, bias, three stores) is 0.6 µs.

### The same stages inside their sequence

One stage silenced at a time in the packed plan, µs per launch of the
sequence (`ffn_residual..8` on the 24 visits of the first pass,
`ffn_residual..11` on the 24 controlled ones):

| | 8 stages | 11 stages |
|---|---|---|
| whole | 25.65 | 31.15 |
| router off | 19.59 | 28.44 |
| mix scores off | 23.24 | 30.22 |
| fourth controller off (gates and blend) | | 29.87 |

The router costs 6.1 µs in the first-pass sequence, more than alone: its
128 rows are 4096 lanes for a grid of 2624, two rounds. And every stage
costs two to three times less on a controlled visit: the fourth controller
1.3 µs there against 10.7 alone. Not explained.

Upper bounds, from the bodies switched off: `loop_in_ctrl_gates` and
`loop_in_ctrl`, kernels of their own in the packed plan too, 0.36 ms per
token; the router 0.21; the mix scores 0.08; the fourth controller 0.03.

## 27. Step 6: the levels timed from inside (2026-11-24)

Section 26 took the levels apart by removing things from them. Two of its
conclusions were wrong, and what it could not explain has a simple cause.
Card at rest, long1, 1100 positions, the last 32 tokens, as before. Nothing
of this section is in the code: scratch worktree, removed.

### The bytes first

What section 26 forgot to count:

| kernel | µs | reads | floor at 936 GB/s |
|---|---|---|---|
| `loop_in_ctrl_gates` | 9.85 | 3.54 MB (three `down`) | 3.78 |
| `loop_in_ctrl` | 7.70 | 3.54 MB (three `gain`, three `forget`) | 3.78 |
| `ffn_ctrl_gates`, `ffn_ctrl_blend`, `ffn_router` | | 1.18 MB each | 1.26 |
| `ffn_in_scores` | | 9 KB | 0 |

Of the 0.36 ms per token section 26 gave as the upper bound for the two
controller kernels, 0.18 is the floor.

### A clock in every kernel

`%clock64` is a cycle counter per SM (`mov.u64 %r, %clock64;`): only
differences taken by one thread mean anything. The instrument: in a
sequence kernel, thread 0 of CTA 0 stamps the start and the end of its own
work in every stage, keeps the stamps in shared memory and adds the
differences to a table in device memory once the last stage is done; in a
kernel of one phase, lane 0 of every CTA adds its time from entry to the
end of its work (sum, maximum and count, with atomics, after the work).
One row of 32 words per kernel behind the `Step`, counted from position
1068 on, printed by the harness after the decode. Cycles become time at
the SM clock `nvidia-smi` reports.

It costs 0.2 ms per token (11.63 against 11.43 ms, first run after a build
both) and it agrees with nsys: a sequence is 1.5 to 1.8 µs longer in the
trace than from its entry to the end of thread 0's last stage, a kernel of
one phase 0.1 to 0.5 µs longer than its slowest lane 0. A kernel with
nothing to do (`advance`) is 0.31 µs inside and 1.19 in the trace: 0.9 µs
of a launch are outside the kernel.

The two sequences that lead to the experts, µs of thread 0 in each stage
(36 °C, 1984 MHz):

| stage | `ffn_residual..8` (56 registers) | `ffn_residual..11` (100 registers) |
|---|---|---|
| `ffn_residual` | 1.21 | 1.19 |
| `ffn_in_scales` | 1.76 | 1.23 |
| `ffn_in_scores` | 3.05 | 1.58 |
| `ffn_in` | 1.06 | 1.05 |
| `ffn_ctrl_scales` | | 0.96 |
| `ffn_ctrl_gates` | | 3.98 |
| `ffn_ctrl_blend` | | 3.88 |
| `ffn_norm_scale` | 1.13 | 0.97 |
| `ffn_x` | 2.65 | 2.62 |
| `ffn_router` | 7.17 | 3.90 |
| `ffn_moe_topk` | 1.86 | 1.83 |
| waits at the barriers | 3.89 (7) | 5.84 (10) |
| whole, in the trace | 25.65 | 31.15 |

The 266 sequence launches of a token hold 3.13 ms: 2.56 in the stages,
0.49 in the waits at their 901 barriers (0.55 µs each; 0.41 behind a stage
where a single warp works, which is the barrier alone), 0.09 before the
first stage. The stages that weigh most per token: `attn_weigh` 315 µs,
`ffn_router` 266, `attn_scales` 247, `ffn_x` 126, `attn_kv_scales` 116,
`ffn_in_scores` 111, `ffn_ctrl_gates` 96, `ffn_ctrl_blend` 93,
`loop_in_scores` 92, `ffn_moe_topk` 89, `loop_in_mix` 78.

### Why a controlled visit is cheaper: registers

The same source, the same stage, half the time. The sequence of a
controlled visit holds the blend of the fourth controller, which needs 100
registers; the other one has 56, `loop_in_ctrl_gates` alone 48. `ptxas`
gives a kernel the registers of its most demanding part and then issues
the loads of every loop as early as that budget allows. Static load waves
(`tools/sass_kernel.py`; a wave ends where an instruction needs a value
still on its way):

| loop | few registers | 100 registers |
|---|---|---|
| router, 36 wide loads | 13 waves (2+6+5+4+4+…) | 7 (2+18+18+1+1+1+2) |
| mix scores, 36 | 11 (2+5+5+3+4+…) | 5 (2+18+15+4+1) |
| a sum of squares, 18 | 5 (1+6+6+6+1) | 3 (1+18+1) |
| controller gates, 72 | 20 of 4 (alone, 48 registers) | 7 (2+16+13+14+15+15+1) |

So the time of these stages is the number of trips to memory a lane makes
one after the other, which is what section 26 said, and the number of
trips is decided by the assembler from the registers the kernel happens to
have.

It also explains the fourth controller's 1.3 µs. Its two stages cost 7.9 µs
in the sequence. Silencing them takes the 100 registers away: the other
stages are assembled the slow way again and give back most of what was
removed. **An ablation of one stage of a fused kernel changes the code of
the others.** Time the stages from inside instead.

### The order of the loads in the source is not kept

Tried first: the loads of a whole share (72 elements, 36 wide loads)
written before the first product in `rowPartWide` and `sharePartScaled`.
The PTX has them in a row; `ptxas` moves each one back next to its first
use. `loop_in_ctrl_gates` stays at 42 registers and 20 waves, the router
goes from 13 waves to 11 (7.17 to 5.39 µs), the gates do not move.

What does not change that, tried on the PTX of one kernel without the
card: `--register-usage-level` 0, 5 and 10 (the same code), volatile loads
(`LDG.E.128.STRONG.SYS`, still 20 waves), a global store after the loads,
a `bar.sync` after the loads. What does: a memory fence after the loads,
`membar.cta` (one `MEMBAR` instruction): 152 registers, waves of
2+33+32+8+1.

### With the fence

`rowPartWide` and `sharePartScaled` with the loads of 72 elements issued
first and `membar.cta` behind them, µs of thread 0 (41 °C, 1970 MHz):

| stage | before | fenced |
|---|---|---|
| `ffn_router`, first pass | 7.17 | 4.09 |
| `ffn_router`, controlled | 3.90 | 3.84 |
| `ffn_in_scores`, first pass | 3.05 | 1.51 |
| `ffn_in_scales`, first pass | 1.76 | 1.24 |
| `loop_in_scores` | 3.84 | 1.57 |
| `loop_in_scales` | 1.86 | 1.02 |
| `attn_mix_scores` | 2.39 | 1.56 |
| `attn_mix_scale` | 1.54 | 1.02 |
| `ffn_ctrl_gates` | 3.98 | 3.35 |
| `ffn_ctrl_blend` (not touched; its kernel has 166 registers now) | 3.88 | 2.96 |
| `loop_in_ctrl_gates`, slowest lane 0 (mean) | 9.38 (7.87) | 6.73 (4.97) |

The sequences lose 0.28 ms per token, `loop_in_ctrl_gates` 0.06; the
decode goes from 11.63 to 11.27 ms per token (both instrumented, both the
first run after a build), fingerprints `0409638ee2bde459` /
`416b2c87630fb571` unchanged: the operations and their order are the same.
The kernels have 92 to 166 registers, which costs nothing where a grid is
one CTA of 32 threads per SM; a CTA of more than 13 warps could not be
launched with them.

### What it leaves

The stages this does not touch have loops of their own: `attn_weigh` (319 µs per token),
`attn_scales` (247), `ffn_x` (126, its stores), `attn_kv_scales` (117),
`ffn_moe_topk` (89), `loop_in_mix` (79), and `loop_in_ctrl`, whose two
products of 64 elements already load in waves of eight. The barriers
between stages are 0.49 ms per token whatever the stages do.

### Applied

The fence is in `quant.float` (`load_wave`, `loadsIssued`), for
`rowPartWide` and `sharePartScaled`. Without the instrument, binaries built
once and run in turn (old, new, new, old, old, new; 45 to 65 °C, 1931 to
1978 MHz): 11.43, 11.48 and 11.51 ms per token before, 11.05, 11.09 and
11.19 after, 3 % less. In a trace the kernels of a token go from 11.74 to
11.41 ms: `ffn_residual..8` 25.65 to 19.74 µs, `ffn_residual..11` 31.11 to
29.26, `loop_in_scales..4` 13.43 to 9.97, `loop_in_ctrl_gates` 9.85 to
7.64, `attn_mix_scale..8` 14.80 to 13.19; the others within 1 %, except
`attn_gate_logit`, 12.59 and 13.05, which this does not touch. Same
fingerprints on long1 and p1, same bits as level 0 at the three context
edges, KL on p1 unchanged (4.302e-4). A sequence grid of one CTA of 512
threads can no longer be launched: 166 registers per thread.

The clock is a build option, `-Dclock=true` (`runtime.abi.clock`,
`engine.resetClock` and `printClock`, `tools/clock_table.py`); the harness
of the whole model clears the table 32 steps before the end of its decode
and prints it after. Without the option the PTX of the eight kernel
modules is the same text as before, to the number of an anonymous symbol.

## 28. Step 6: where the distance to the ceiling is, and two ways to shorten it (2026-11-24)

After section 27 a token is 11.45 ms of kernels for a floor of 4.64 (bytes
read at 936 GB/s): 41 %.

| post | ms | floor | above |
|---|---|---|---|
| levels, 511 launches | 4.16 | 0.32 | 3.84 |
| the five projections of attention and its output projection | 2.83 | 1.48 | 1.35 |
| experts | 2.74 | 2.00 | 0.74 |
| scores and values | 1.07 | 0.22 | 0.85 |
| head | 0.66 | 0.62 | 0.04 |

The clock says what the levels are made of: 1167 stages in 266 sequences
and 245 kernels of one phase; 901 barriers at 0.55 µs, 0.49 ms; 0.9 µs of
every launch outside the kernel, 0.9 ms for the 992 of a token; and a
stage that computes almost nothing is 0.5 to 1 µs of its thread's time.

### Fewer stages: small

Tried on the simplest case: the sum of squares of a norm computed by the
warps that then make the 16-bit operand, instead of a stage of its own
before them (a phase of width 32 gets an `after`, run by every lane with
the sum; `ffn_norm_scale` with `ffn_x`, `loop_in_norm_scales` with
`loop_in_x`). Same bits. With the clock:

| | before | merged |
|---|---|---|
| `ffn_norm_scale`, wait, `ffn_x` | 0.99 + 0.41 + 2.62 | 3.29 |
| the sequence of a first-pass visit | 18.61 | 17.73 |
| the sequence of a controlled visit | 27.79 | 27.36 |
| `loop_in_norm_scales..2`, then `loop_in_x` alone | 3.96 | 3.59 (slowest lane 0) |

The times of the two halves add up: what a stage costs is the trips to
memory its threads make one after the other, and merging keeps them. It
saves the barrier and little else: 0.4 to 0.9 µs per merged pair, 0.05 ms
per token for these 72, perhaps 0.25 ms if every such pair of the plan
were merged. Kept, after the kernel of the five projections below: binaries
run in turn, 10.42, 10.50 and 10.51 ms per token before, 10.36, 10.41 and
10.48 after (47 to 65 °C, 1921 to 1964 MHz); same fingerprints, same bits
as level 0 at the context edges.

### One kernel for the five projections of attention: 0.63 ms

Q, K, V, the relative projection and the gate read the same operand (or
its controlled variants) and nothing of each other, in five kernels of
0.9 to 7.4 MB. Alone, each pays its launch, its ramp and its tail:

| | µs | MB per visit | of the bandwidth |
|---|---|---|---|
| `attn_q_raw` | 12.92 | 7.25 | 60 % |
| `attn_gate_logit` | 13.05 | 7.41 | 61 % |
| `attn_k_raw` | 7.23 | 2.46 | 36 % |
| `attn_v_raw` | 6.98 | 2.51 | 38 % |
| `attn_r_raw` | 4.44 | 0.90 | 22 % |
| the five | 44.62 | 20.53 | 49 % |
| `attn_dense`, one kernel | 28.99 | 20.53 | 76 % |

`gemvSet`: the rows of the five products one after the other in one grid
of CTAs of 16 warps, each product padded to whole CTAs so that a CTA
stages one operand; the same parts and sums as `gemv`, hence the same
bits. 800 launches per token instead of 992.

Binaries run in turn (old, new, new, old, old, new; 46 to 65 °C, 1929 to
1970 MHz): 11.08, 11.15 and 11.17 ms per token before, 10.43, 10.48 and
10.54 after, 5.7 % less, 95 tok/s. Kernels of a token in a trace: 11.45 to
10.83 ms; the other kernels are 0 to 4 % slower in that trace than in the
one before, not explained. Same fingerprints on long1 and p1, same bits as
level 0 at the three context edges, KL on p1 unchanged (4.302e-4).

## 29. Step 6: weights asked for ahead, during the levels (2026-11-24)

While the levels run, about 4 ms of a token, the card reads almost no
weights. Tried: a stage at the head of the sequence before `attn_proj`
(7.5 MB, 14 µs) whose threads ask for the first 4 MB of its tensor, to
have them in the 6 MB of L2 when the kernel starts. With the clock, long1,
1100 positions, one run per variant (49 to 54 °C, 1937 to 1962 MHz):

| asked with | stage | its sequence | `attn_proj`, slowest lane 0 (mean) | ms per token |
|---|---|---|---|---|
| nothing | | 3.38 | 13.92 (9.00) | 10.69 |
| a volatile load every 32 bytes | 16.98 | 21.75 | 9.51 (5.50) | 11.32 |
| `prefetch.global.L2` every 32 bytes | 3.32 | 8.40 | 9.52 (5.61) | 10.72 |
| every 64 bytes | 1.74 | 6.58 | 10.67 (6.33) | 10.69 |
| every 128 bytes | 1.00 | 5.80 | 11.62 (7.05) | 10.69 |

- The data stay in L2 and the kernel behind is shorter by what was
  fetched: 4.4 µs for 4 MB, which is 4 MB at 936 GB/s.
- A thread waits for a volatile load: 50 of them in a row are 17 µs.
- `prefetch.global.L2` is a real instruction (`CCTL.E.PF2`) and a thread
  does not wait for it, but 2624 threads issue about 36 of them per ns: 4 MB
  in lines of 64 bytes are 1.7 µs of every thread. One every 128 bytes
  brings half the gain: a prefetch fetches 64 bytes or less.
- The stage after the prefetches is 0.7 to 1.1 µs slower while the lines
  arrive.

In every variant the sequence grows by what the kernel loses: nothing
gained. Removed (the patch is in the scratchpad). It could pay only if
threads with nothing else to do issued the prefetches without a stage of
their own, and then 2 µs per kernel at best.

## 30. Step 6: a product that starts while its operand is being made (2026-11-24)

The question behind the megakernel: can the weights of the next product
travel while the levels before it compute? One pair, the sequence
`attn_gated..2` (two stages, 4.44 µs in a trace) and `attn_proj` (7.5 MB,
14.21 µs), 18.65 µs together, in one experimental kernel on the grid of
the product: 154 CTAs of 15 warps, all resident (52 registers). The row
product is cut in two (`quant.rows.rowLoad`, `rowUse`); a warp's loads are
pinned by a fence and wait in its registers. Not in the code: a stash
(`git stash list`), measured with the clock and a timeline of its own.

| variant | prelude passed | product stored | in a trace | state |
|---|---|---|---|---|
| the first warp of each CTA runs the two stages, the 14 others load at once | 11.57 µs | 15.5 | 18.61 | same |
| same, no memory fence at the stage barriers | | | 18.12 | same |
| the CTAs of 5 SMs run the stages and load nothing | 12.35 | 15.8 | | differs, run to run |
| same, the loads a warp every 0.5 µs | 10.45 | 14.1 | | differs |
| first warps again, the loads a warp every 0.5 µs | 3.94 | 13.06 | | same |
| same, and all the loads left as soon as the prelude is done | 3.94 | 12.50 | 15.42 | same |

- Loads issued all at once fill a queue that is the whole card's: the two
  stages, 4 µs alone, take 11.6 µs behind them, and as long on SMs that
  load nothing (if a grid of two CTAs per SM puts CTA `c` on SM `c % 82`,
  which was assumed, not checked). The fence of the barriers is not it.
- Issued a warp at a time, at about the rate the memory delivers, they let
  the stages through at their usual speed.
- What is left after the prelude is the rest of the weights, the copy of
  the operand and the sums: 8.6 µs, of which about 3 are the copy and the
  sums of 30 warps per SM.
- The two variants with CTAs that only run the stages compute something
  else from one run to the next; not found. Their times are not to be
  trusted.

Result of the last variant, binaries run in turn (old, new, new, old, old,
new; 54 to 66 °C, 1914 to 1952 MHz): 10.38, 10.47 and 10.48 ms per token
before, 10.30, 10.34 and 10.36 after; the pair goes from 18.65 to 15.42 µs
in a trace, 0.15 ms per token. Same state fingerprint.

So the overlap exists and has to be throttled, and it is worth 3 µs on a
pair, not the 8 µs of the weights: a megakernel built for it would get
perhaps 0.4 to 0.5 ms per token from the three products that have levels
in front of them and know their rows in advance (`attn_dense`, `attn_proj`,
`ffn_moe_down`; `ffn_moe_gate_up` learns its experts in the last stage
before it).

Found on the way: on long1 the harness hashes the logits only where the
reference dump has some, which is nowhere, so its `outputs` fingerprint is
the hash of nothing. The state fingerprint is the one that says something
there; p1 and the context edges hash real logits.

## 31. Step 6: two correctness debts paid (2026-11-24)

### The fused plan on the CPU twin

The twin only ran the plan of level 0; the hand-fused phases are host code
too. The harness now runs a second twin on the fused plan at every
position and wants the output and the state of the first. p1, 8 positions,
whole model: identical, the GPU still identical to the twin, 4 min 40 for
the run. Tried on two deliberate breakages of the fused plan (a sub-block
of the expert operand not made, the last row of each attention projection
not stored): it fails at position 0 both times.

### Perplexity

Never measured since step 5. Same definition on both sides, computed in
double precision from the logits of every position: the mean over the
prompt of `-log softmax(logits)[next token]`, and its exponential. long1,
2048 tokens, 2047 positions (`-Dref-model-nll=true`; `refdump --nll`;
`tools/nll_compare.py`):

| | perplexity | mean NLL |
|---|---|---|
| neutrino, fused plan | 4.3287 | 1.465262 |
| llama.cpp, CUDA, default | 4.3302 | 1.465608 |
| llama.cpp, CUDA, fusion off | 4.3290 | 1.465329 |

neutrino is 0.035 % under llama.cpp's default; llama.cpp's two
configurations are 0.028 % apart. Position by position the mean absolute
difference of the NLL is 0.0422 between neutrino and the default, 0.0420
between the two configurations of llama.cpp (largest 0.80 and 0.93): the
engine is as far from the reference as the reference is from itself.
Where the next token is nearly certain for the reference (NLL under 0.1,
670 positions) the mean difference is 0.0017; it grows with the
uncertainty, 0.12 where the NLL is over 3.

Fingerprint of long1 over 2048 positions since the logits of every
position are hashed: outputs `877e9f83b3466b2b`, state `39d9a21ed27c7150`
(the state as before).

## 32. What other engines do for this model that this one does not (2026-11-24)

Strata's decode and speculation paths for this model
(`~/dev/thirdparty/Strata/engine/src/inkling2/cuda/`), read by two reader
agents with the budget of section 28 as their questions. Their reports are
not checked line by line here; Strata's own timings are for an RTX 5090.
On this card Strata decodes at 65 tok/s (no drafter) with about 987 kernels
per token, this engine at 96 with 800: these are ideas, not proofs.

Against the levels (3.8 ms above their floor here):

- **A chain of small steps in one block.** Its mix of the depth states with
  its RMS norm is one kernel of one CTA of 256 threads (`attn_res_mix`,
  grid 1 x 256), intermediates in shared memory, one CTA barrier. Here the
  same chain is a sequence of eight stages on 82 CTAs with a grid barrier
  and a trip through global memory between two stages (13 µs). Not tried
  here in that form: the sequence grid of one CTA of 512 threads (20.6 ms
  per token against 11.9) ran the stages as they are, grid barriers and
  megabyte reads included.
- **Folding.** The norm of each state goes into its mixing weight, the sink
  starts the running softmax, the gate's sigmoid is applied where the
  splits are merged. Mostly done here already (values recomputed instead of
  stored).

Against attention over the cache (scores, maximum, weights, value sum: six
launches or stages here, about 1.8 ms per token):

- **Each key read once for the three query heads of its KV head**, a CTA
  per KV head; here a key is read three times (left open in section 17).
- **One pass**: scores, a running softmax and the value sum in one kernel
  over eight splits of the keys, then a merge. It does not give the bits of
  a maximum taken first: the definition at level 0 would have to change.

Against the expert products:

- Gate and up rows interleaved, so the activation between them is computed
  in registers by the kernel of the product; here it is a kernel of its own
  followed by the quantisation of its output (4.2 µs per visit).
- NVFP4 magnitudes decoded by a shift of a constant held in a register
  (`(0xC8643210 >> (mag * 4)) & 0xF`) instead of a table.
- Its activations in half precision in shared memory: a loss of precision
  this engine does not take.

Against the head: for greedy decoding only, an 8-bit copy of the output
matrix with a bound on each row's error; one pass over the copy, then the
exact rows of the few candidates the bound cannot exclude. 460 MB more on
the card, no logits for a sampler.

For step 7: a block of drafted tokens (the model's own block drafter, up to
7 behind the current token) is verified by the kernels of decode run on
several rows, each row reading its ancestors of the same batch; nothing is
written to the cache during verification (staging buffers, then two
kernels that commit the accepted path); staged values are rounded like the
cache so that verification is bit-identical to decode; acceptance is exact
match at temperature 0 only. Its prefill (512 rows, cuBLAS, tensor cores
for the experts) is not bit-identical to decode and does not try to be. No
measured cost of verification in its sources; its own model puts 8 rows at
about 5 times one.

### Basalt and llamAmpere

Two more engines with open sources, read the same way (Basalt on a branch
for the RTX 5080, llamAmpere at its tag v0.7.4; shallow clones, not kept).
What their authors report: llamAmpere 166 tok/s at 3K of context on an RTX
3090 with the drafter (and, in a table of its own, 124 for a third engine
without a drafter, whose sources were not found); Basalt 190 to 450 tok/s
with the drafter on an RTX 5080, 264 without on an RTX 5090.

What the three engines have in common and this one lacks:

- **A key read once** for the three query heads of its KV head, and
  attention in two or three kernels (prepare, attend, combine). Both newer
  engines feed tensor cores from the F16 cache for several rows at once.
- **The mix of the earlier states with its norm in one kernel** ("1 kernel
  per mix instead of 7" in llamAmpere).
- **Gate and up, the activation between them and the quantised operand of
  the down product in one kernel.**

What one of them has:

- Basalt starts every kernel before the one in front has finished and lets
  it read its weights meanwhile (programmatic dependent launch, sm_90 and
  later: not on this card). It is section 30 done by the hardware.
- llamAmpere streams the expert weights through a ring of asynchronous
  copies to shared memory (`cp.async`, which Ampere has): the loads of the
  next tile travel while the current one is multiplied. It also reads an
  expert once per visit for all the rows that route to it.
- Basalt runs the router of the next visit on this visit's input and pulls
  the weights of its guesses into L2 (24 MB; this card's L2 is 6 MB).
- For long contexts: a 4-bit cache for the far keys of the global layers
  with an F16 copy of the near ones (llamAmpere, lossy), an 8-bit cache
  read on tensor cores beyond 32K keys (Basalt, KLD +0.0001).

For step 7, beyond Strata's scheme:

- Basalt accepts drafts under sampling and stays exact: each position draws
  from a generator keyed on the seed and the position, and a draft is kept
  when the model's own draw is that token (the reader's inference from the
  code). llamAmpere's default rule keeps a draft the model finds at least as
  likely as its replacement: not exact (its author measures 0.009 KL per
  token), and its temperature-1 figures use it.
- Basalt needs no rollback: cache and convolution rings are written at the
  position modulo their size, and a rejected row is overwritten by the next
  window. It picks the window from the drafter's confidence and the
  measured cost of each window size.
- llamAmpere verifies 5 rows by default on this card and found a fixed depth
  of 4 fastest.

Where their plain decode stands is not established: llamAmpere's sources
give 104 to 112 tok/s on an RTX 3090 Ti without saying whether the drafter
was on; on its other models most of its speed over stock llama.cpp is the
drafter (112 against 50 tok/s on a dense 27B model).

## 33. Step 6: a key read once for its three query heads (2026-11-24)

The three techniques every other engine has (section 32), taken in turn.

**The mix and its norm in one kernel: not done.** It is one launch here
already; what separates its stages is a barrier, and section 28 measured
what removing one gives: the times of the two halves add up, 0.4 to 0.9 µs
are saved. Doing all of it in one block or one warp would be worse: a mix
combines 2 to 5 states, whose sums run side by side today, one warp per
state, and would run one after the other. What remains is the scale and
the score of a state in the same warp: one barrier per chain, about 0.1 ms
per token (estimate from those measurements). Left.

**The scores.** `attn_scores` ran a warp per (query head, key): 24 heads
x 1024 keys, 24576 warps, each key read three times, once per query head
of its KV head. A phase of width 32 can now compute up to four sums per
item (`desc.Phase.sums`, `parts`, `stores`; on the host the same lanes in
the same butterfly order): a warp per (KV head, key) reads the key once
and makes the three products, each the one `scorePart` makes, lane by
lane. Then the four elements of a lane loaded whole, the key's in one load
and each query's in one (`quant.float.laneQuad`, `dotQuad`).

| `attn_scores`, µs per launch, 48 per token | | loads per thread |
|---|---|---|
| a warp per head and key | 15.7 to 16.1 | |
| a warp per KV head and key | 12.2 | 31 |
| and four elements per load | 9.9 | 19 |

Traces of the last 32 tokens of long1 at 1100 positions, taken with a
desktop at work on the card (17 to 55 % busy before the runs, 52 to 58 °C,
1938 to 1976 MHz), each against a trace of the previous state taken the
same way: to be measured again at rest. Runs in turn of the first variant
gave -0.11 ms per token for a spread of 0.17 between runs of one binary:
the same sign in every round, not shown. About 0.28 ms per token if the
kernel times hold.

Same fingerprints on p1, on long1 at 1100 and 2048 positions, same bits as
level 0 at the context edges, the fused plan on the CPU twin identical to
level 0, the GPU identical to the twin (`tools/check.py --full`).

What is left in that kernel: 9.9 µs for 2.1 MB of keys, more than four
times their floor; ten of its nineteen loads are addresses read through
the visit table. And the stage behind it, the weights of the window, walks
32 scores one after the other in each lane (6.6 µs).

**The weights of the window and the values.** Behind the scores, two
stages walked their keys one at a time, a load and its use in each turn of
a loop the compiler cannot unroll (its bounds are the lane's ages):
`attn_weigh` (a lane's 32 scores, an exponential and a store each) and
`attn_value_parts` (a thread's 32 values, three weights and three
multiply-adds each). Both now request their inputs together behind a fence
and then compute in the order of the ages: the 32 scores in eight loads,
the values and weights 16 keys at a time (16 loads of a value, 12 of four
weights, about 70 registers). A key that is not visible yet has no cell:
the newest one is loaded in its place and not used.

| µs per launch | before | after |
|---|---|---|
| `attn_block_max..3` (40 per token; holds `attn_weigh`) | 11.91 | 9.14 |
| `attn_value_parts` (48 per token) | 7.96 | 5.35 |

Same conditions as above (a desktop at work on the card, two traces taken
one after the other): about 0.24 ms per token, to be measured at rest.
`attn_value_parts` goes from 40 to 96 registers and from 12 CTAs per SM to
5; its 256 CTAs still fit at once. Same fingerprints.

### The second review, and a hypothesis from it

`docs/reviews/2026-11-24-gpt-6-codex-1.md`. Two things beyond the fixes:

- The variant of section 30 whose results changed from run to run has a
  bug of its own that explains it: the CTAs that only waited never
  initialised the flag `gave_up` in their shared memory, which holds
  whatever the kernel before them left there, and returned without
  computing their rows when it was not zero (and could read the base of
  the arrival count after the others had advanced it). Not a hole in the
  barrier. To be confirmed by running that variant with the flag cleared.
- A protocol for the barrier in documented terms: the CTA's first thread
  counts its arrival with `atom.acq_rel.gpu.global.add`, polls with
  `ld.acquire.gpu.global`, the CTA meets on `bar.sync` before its ordinary
  loads, and no thread runs `membar.gl`. `ptxas` takes these at
  `.version 7.1` for sm_86 (the reviewer's check, offline).

Today's fence is `MEMBAR.SC.GPU`, `ERRBAR`, `CCTL.IVALL` on every thread
at every barrier: the last one empties the SM's first-level cache. Every
stage then starts cold, the addresses it reads through the visit table
included, each a trip to L2 before the trip for the data. That may be why
a stage that computes almost nothing costs 0.5 to 1 µs of its thread's
time (section 27). Not measured. The test: a sequence build with the clock
and without the fence, stage times read; then the reviewer's protocol, if
it does not empty the cache.

**Tested the same day: refuted.** A clock build of the sequences without
the fence, run right after one with it (a desktop at work on the card,
51 to 55 °C, 1942 to 1959 MHz):

- The stages do not get shorter. `ffn_residual..7` without the fence:
  1.24, 1.25, 1.23, 1.17, 3.32, 4.54, 1.71 µs for its seven stages, which
  is what the same stages take with the fence on a card at rest (1.19,
  1.23, 1.51, 1.02, 3.29, 4.09, 1.75). A few stages that read almost
  nothing lose 0.2 to 0.3 µs (`norm` 0.96 to 0.68). What a stage costs is
  not the emptied cache.
- The wait behind a stage is 0.15 to 0.2 µs shorter (0.49 to 0.32 behind a
  stage of one warp): that is what the fence costs, about 0.12 ms per
  token over 830 barriers.
- **The results are wrong without it**: outputs `339bf2f6eba7c379`, state
  `9849b5c1116ec1a9` on long1 at 1100 positions, against `a858ca8021fb5884`
  / `416b2c87630fb571`. The fence is what makes a stage see what the one
  before wrote; stale reads are not a theoretical risk.

So a barrier in release/acquire terms has 0.12 ms per token to gain at
most, and must be shown to give the right bits.

**The variant of section 30 that changed from run to run: confirmed.**
Rebuilt from its patch with one line added, the CTAs that only wait
clearing `gave_up` before they poll: state `416b2c87630fb571` on long1 at
1100 positions in four runs out of four, where it had given a different
one each time. The barrier was not at fault; a CTA that reads the flag
must have cleared it, since shared memory keeps what the kernel before
left there.

## 34. Step 6: the card at rest, and what a trace does not say (2026-11-25)

The measurements section 33 left for a card at rest. Long1, 1100 positions
unless said, 60 to 69 °C, SM clock 1896 to 1942 MHz, runs in turn
(`tools/bench.py ab`), commit `bc6562b` against `af6a062` (the state before
the three attention changes).

**The three attention changes.** 10.44 to 10.50 ms per token before, 10.16
to 10.20 after: -0.285 ms in a series of two rounds and -0.304 in one of
three, every round the same sign, spread of one binary 0.05. Over the last 32 tokens,
where the window is full: 10.72 to 10.28 ms, -0.44. Same fingerprints.

**Against llama.cpp**, the same tokens, runs in turn: 2048 tokens, 96.2 to
96.6 tok/s against 58.4 (1.65); 256 tokens, 99.2 to 100.1 against 59.1 to
59.2 (1.68).

**The budget** (`tools/budget.py`, trace of the last 32 tokens): 10.10 ms
of kernels for a floor of 4.64, 46 % of the ceiling; scores and values
0.62 ms, 35 % of the bandwidth. The table is in `docs/STATE.md`.

**Occupancy of the dense products: nothing.** CTAs of 14 warps for
`attn_dense` and `attn_proj`, three per SM instead of two: +0.010 ms per
token, rounds +0.04, -0.01, 0.00, for a spread of 0.05. `attn_dense` 0.5 µs
shorter per launch and `attn_proj` 0.5 µs shorter in a trace, lost
elsewhere. Lead closed; the patch is `zig-out/bench/occupancy_14_warps.patch`.

**The clock against the trace**: twelve sequences on one line within
0.20 µs, 1.16 µs outside the kernel per launch, a rate 2.1 % under
`nvidia-smi`'s (-1.9 and -2.4 % in the two runs before): systematic and not
explained. The check's tolerance on the rate goes from 2 to 3 %.

### A wrong lead, kept for what it teaches

The traces said the kernels of a token went from 10.72 to 10.10 ms, 0.62
less; the decode's wall time moved by 0.29. In the traces the host took
0.6 ms per token in `cuGraphLaunch` (median 591 to 604 µs at rest, 1000 µs
with a desktop at work), during which the card waits. Hypothesis: 6 % of a
token is the host queuing the step, to be removed by picking the next token
on the device. The cheapest measurement that could refute it: two
timestamps around the call in the harness, without the tracer.

Refuted. **Queuing a step takes 6 µs.** The 0.6 ms is `nsys` recording a
graph of 800 nodes. Of a token's 10.16 ms after the first step, 10.08 are
the wait for the step and the copy of the logits, and 0.07 the harness's
own hash of the 200058 logits.

The 0.62 against 0.29 has two causes, both measured with the same
timestamps on both commits:

- A trace covers the last 32 tokens, where the window is full; the decode
  figure is a mean over a context that grows from nothing, and what these
  changes shorten is proportional to the keys in the window. Wall time of
  the last 32 tokens: -0.44 ms, against -0.30 on the mean.
- The two traces were taken a day apart. Kernels nobody touched are 1 %
  shorter in the second one (experts 2.75 to 2.73, projections 2.07 to
  2.05, head 0.67 to 0.66): about 0.1 ms of the 0.62 is the day, not the
  code. The rest of the distance to 0.44 is not attributed.

What stays: the harness prints the mean after the first step, the last 32
tokens and the host's share at every run; a trace's kernel times compare
with another trace taken right after it, never with one of another day;
and the wall time per token of a traced run is the tracer's, not the
engine's.

## 35. Step 7: the grid barrier under stress (2026-11-25)

Before more rows cross it. `kernels/probes.zig`, `BarrierExchange`: in
every round each thread reads, with ordinary loads, the four words a
thread of another CTA wrote before the last barrier, compares them with
what that thread must have written (a hash of the launch's epoch, the
round, the thread and the slot), writes its own with ordinary stores and
passes the barrier. Two buffers alternate, as a stage reads one register
and writes another, so a load served from an old copy finds the words of
two rounds before. `tests/gpu_barrier.zig`, `zig build test-barrier`.

- **None wrong**: 1275 million words across 754 thousand barriers in
  0.7 s, both ways of counting arrivals (a launch argument, as the
  megakernel; a base left on the device by the kernel before, as the
  sequences, four kernels queued back to back), grids of 82 x 32, 82 x 128,
  164 x 32, 328 x 64, 82 x 1024, 41 x 256 and 2 x 32, the thread read fixed
  or changing every round, CTAs that wait up to 31 or 1023 turns before
  they write, and an arrival count that wraps around 2^32 inside a launch.
  Five runs on a card at rest, ten with the whole model decoding in
  another process (the test twice as long, the model at 72.8 tok/s and on
  its recorded fingerprints).
- **The test sees a wrong word**: one written on purpose among 20 million
  is reported once, with its round and its thread.
- **The test sees what the fence prevents**: the same kernel without
  `membar.gl` reads stale words 99.99 % of the time when a thread reads the
  same addresses all along (from round 2 on: the first time an address is
  read again), 99.2 % when the thread read changes every round (from round
  162 on: two turns of the 81 CTAs it can read). That is the SM's first-level
  cache serving the copy it loaded two rounds before, and what gave wrong
  logits on the whole model in section 33.

A pass is coverage, not a proof. Not covered: CTAs that only observe a
barrier (none in the code; the experiment of section 30 had some), and the
compiler, to which the barrier's inline assembly declares no memory
clobber. The probe is also where the reviews' release/acquire protocol can
be tried, for its bits and for its cost.

## 36. Step 7: a pass of four rows, exact, and what it costs (2026-11-25)

Lot A in its smallest form (`docs/design/step7.md`): the model built for
four rows per step (`-Dmax-rows=4`), a step of four rows against four steps
of one, logits and state compared, both timed. `-Dref-model-rows=4` makes
the harness replay its prompt that way behind the decode.

**What assumed one row**, found on the way:

- The rings. A window layer's ring is the window plus a cell per row
  (`desc.ringCells`; the budget already counted it, the block did not). A
  convolution's ring is its lags plus a cell per row (`desc.shiftCells`):
  the rows of a step run side by side, one reads the positions before the
  step while the others store theirs. With one row both keep today's
  sizes, and the state its recorded bits.
- The short convolutions read their past from the ring. The input of a
  row of the same step is not there yet: it is read from that row's
  register (`convPast`).
- The fused tail of a layer added the experts' rows and convolved the sum
  in one stage: a row read the sum of the row before while that row was
  writing it. With several rows per step it is two stages (`ffn_sum`,
  `ffn_tail`). The unfused plan has them apart and was right at once.

The last one did not show when the pass was run launch by launch with the
host waiting behind each (every register row identical to the single
steps'), and showed in different places from one run to the next when
queued: a race, not a wrong formula. Before finding it, the suspicion that a
kernel could read an old copy of what the kernel before wrote was tested
and refuted: `launchExchange`, 2000 launches back to back, each reading
what a thread of another CTA wrote in the launch before, no fence, a
billion words on five grids, none stale (`zig build test-barrier`).

**Exact**: on long1, 275 passes of 4 rows, the logits of the 1100 positions
are the bits of the single steps and the state behind the last pass is
identical, three runs out of three; the same on p1 for the unfused plan.
The build for four rows, run one row at a time, gives the recorded logits
(`a858ca8021fb5884`); its state has another layout.

**What it costs** (card at rest, 42 to 59 °C, 1899 to 1927 MHz, three
runs): 27.9 to 28.0 ms for a pass of four rows, 2.75 single tokens of the
same binary (10.13 to 10.18 ms). Peak 18831 MiB. One trace, the last 8
passes against the last 32 single steps (`tools/nsys_ops.py --rows 4`):

| post | one row, ms | four rows, ms | times |
|---|---|---|---|
| experts (two products) | 2.76 | 9.66 | 3.5 |
| projections of attention | 2.10 | 6.71 | 3.2 |
| head | 0.66 | 2.66 | 4.0 |
| scores and values | 0.61 | 1.84 | 3.0 |
| levels | 4.11 | 7.14 | 1.7 |
| step | 10.24 | 28.0 | 2.7 |

The products read their weights once per row: four rows, four times the
bytes, and they are what the bandwidth bounds. The small stages, which
wait more than they read, take 1.7 times one row for four. Two thirds of
the pass (19.0 ms) is weights read once per row.

**What it means.** With drafts accepted with probability `a` each, a pass
of one sure row and three drafts yields `1 + a + a^2 + a^3` tokens; at
2.75 single tokens a pass, speculation only pays above `a = 0.76`, the
drafter's own cost not counted. Other engines report 0.5 on prose and
0.68 in conversation: as the kernels are, speculation would be slower
than plain decode there. Lot B comes first, and wider than planned: every
product that reads weights (the projections and the head, not only the
experts) should read them once for all the rows of the pass. Estimate, to
be refuted by doing it on one kernel first: projections and head at about
one row's cost, experts at 2.3 (the distinct experts of four consecutive
tokens, `docs/design/step7.md`), the rest as measured: about 18.7 ms,
1.8 single tokens, break-even near `a = 0.52`.

The build for four rows costs a single step 0.13 ms (10.24 against 10.11
of kernels in two traces taken one after the other): the tail in two
stages is 1.26 us more per visit.

## 37. Step 7: a product that reads its weights once for all the rows (2026-11-25)

The estimate of section 36 tried on one kernel, the five attention
projections (`gemvSet`, 48 launches, a fifth of a pass). With several rows
per step a warp is no longer a weight row for one token but a weight row
for all the tokens of the step: it loads its share of the row once
(`quant.rows.rowLoad`), meets each token's operand, staged one behind the
other in the CTA's scratch memory (`rowUse`, the parts and the butterfly
sums a warp per token makes, hence the same bits), and stores one sum per
token (`desc.Phase.sums`). `rowPart` was rewritten as the two halves one
after the other, and the default build's PTX said to be byte for byte what
it was: it was not, and `rowPart` is back as it was (section 41).

Same fingerprints in single steps, and the passes of 2, 3 and 4 rows are
the bits of the single steps on long1 (logits of every position, state).

| `attn_dense`, us per launch | one row | a pass of four rows |
|---|---|---|
| a warp per weight row and token | 29.0 | 103.5 |
| a warp per weight row | 30.2 | 47.2 |

Two traces of the build for four rows, before and after (last 8 passes,
last 32 single steps). Four tokens for 1.6 times one, not for 1.0: the
weights are read once, but each token still has its integer products, its
sums and its staged operand (four trips to memory in a row for each lane
that stages). The pass, binaries run in turn (before, after, after, before;
46 to 65 °C, 1864 to 1924 MHz): 27.96 and 28.18 ms before, 25.17 and
25.30 after, -2.84 ms.

**The grid of the sequences.** Its 82 x 32 threads take four rounds for a
stage of one thread per element and four rows. With CTAs of 64 threads the
pass is 24.28 ms, of 128 threads 23.98, and a single step 10.17 and 10.43
against 10.14 to 10.27 with 32 (one run each): about a millisecond, and
the single step pays for the widest. The small stages' 1.7 times is not
mostly rounds.

**The cost of a pass by its rows**, as the build is now (CTAs of 64
threads for the sequences, one run each, 55 to 56 °C, 1893 to 1925 MHz):

| rows | ms | single tokens |
|---|---|---|
| 1 | 10.15 | 1.00 |
| 2 | 14.59 | 1.44 |
| 3 | 19.58 | 1.93 |
| 4 | 24.28 | 2.39 |

A row more is 4.7 to 5.0 ms, about half a single token. With each draft
accepted with probability `a`, a pass of one sure row and `d` drafts
yields `1 + a + .. + a^d` tokens:

| `a` | best depth | tokens per single-token time |
|---|---|---|
| 0.50 | 1 draft | 1.04 |
| 0.68 | 1 draft | 1.17 |
| 0.975 | 3 drafts | 1.61 |

before the drafter's own time. As it stands speculation gains nothing on
prose, a sixth in conversation, and most on structured output; a short
draft is the best one except there.

**Estimate for the rest**, from the 1.6 measured here: `attn_proj` 36 to
23 us, the head 2.66 to 1.05 ms, the experts read once per distinct
expert (18.6 of the 32 a pass of four routes to) 201 to about 144 us per
visit: a pass of four near 19.5 ms, 1.9 single tokens. The experts are the
uncertain part and the largest (9.7 ms of the pass): rows of one pass do
not route to the same experts, so a warp cannot simply serve all the rows.

## 38. Step 7: the transaction, with stand-in drafts (2026-11-25)

Lot D of the brief before the drafter exists. A pass is one sure row and
`rows - 1` drafts; the rows up to the first wrong draft are kept, the next
pass starts behind them (`Engine.setPosition`) and writes over what the
others left. Nothing is undone: the rings have a cell per row more
(section 36), so a row that is not kept has overwritten nothing a later
pass reads, and what it wrote is rewritten before it is read.

The harness's stand-in (`-Dref-model-drafts=true`): each draft is the
prompt's next token with a given probability and another valid token
otherwise, from a seeded generator; a draft is right when it is the
prompt's token (the harness feeds the prompt, it does not sample).

**Exact.** On long1, 1100 positions, 2 and 4 rows a pass, drafts right
100, 68, 50 and 0 % of the time: every kept row's logits are the bits of
its single step (up to 1100 passes, the window's ring wrapped, kept counts
of every size in every order). The state is not compared: what the rows
not kept wrote stays where nothing reads it.

**Speed**, against the single steps of the same run. A desktop was at
work on the card (19 to 32 % busy before the runs, single steps at 11.6
and 12.3 ms instead of 10.15): the ratios are of one run each and are to
be taken again at rest.

| drafts right | 2 rows a pass | 4 rows a pass |
|---|---|---|
| 100 % | 1.37 | 1.76 |
| 68 % | 1.14 | 1.10 |
| 50 % | 1.01 | 0.79 |
| 0 % | 0.67 | 0.44 |

Tokens kept per second over single steps. They are what the table of
section 37 predicts from the cost of a pass (1.39, 1.17 and 1.04 for two
rows): the host's part of the transaction (the drafts up, the logits of
every row down, the position set) does not show. The drafter's own time is
not in them.

## 39. Step 7: how often the model's drafter is right, measured with llama.cpp (2026-11-25)

Before writing the drafter here: llama.cpp runs it since 2026-11-24.
`tools/spec_accept.py` (prepared by an agent, read before it was run)
starts the server of a second checkout (`~/dev/thirdparty/cpp/llama.cpp-dspark`,
commit `244640b7f26e`; the reference's checkout is not touched) once per
draft depth, with the drafter in its merged GGUF form
(`dspark-Inkling-2-Mini-Q8_0.gguf`, 504 MB, in
`~/.local/share/neutrino/drafter/`), and asks for three texts at
temperature 0: prose, code, a JSON document. One run per case, 1200 tokens
asked, a desktop at work on the card (1.3 GiB held, 4 to 38 % busy), peak
18.6 GiB.

The model thinks before it answers even at the lowest effort: of the 1200
tokens, the prose case is a quarter thinking, the code case two thirds,
the JSON case nearly all. The kinds are less apart than their names.

| text | drafts accepted at position 1, 2, 3, 4, 5 | tokens per pass at depth 1, 2, 3, 5 | llama.cpp's best gain |
|---|---|---|---|
| prose | 0.57, 0.27, 0.11, 0.06, 0.01 | 1.57, 1.85, 1.95, 2.12 | 1.13 at depth 2 |
| code | 0.87, 0.70, 0.56, 0.48, 0.43 | 1.90, 2.62, 3.11, 4.01 | 1.58 at depth 5 |
| JSON | 0.75, 0.50, 0.45, 0.29, 0.24 | 1.80, 2.24, 2.75, 3.17 | 1.39 at depth 3 |

A first run of 300 tokens (all thinking) gave 0.57, 0.80 and 0.67 at
position 1. Beyond three drafts llama.cpp loses on prose; depth 7 is its
slowest everywhere but on code. Its text with drafts is not its text
without (its batched verification is not exact).

**Against this engine's passes** (section 37: 1.44, 1.93 and 2.39 single
tokens for 2, 3 and 4 rows), tokens per pass over the cost of the pass,
the drafter's own time not counted:

| text | depth 1 | depth 2 | depth 3 |
|---|---|---|---|
| prose | 1.09 | 0.96 | 0.82 |
| code | 1.32 | 1.36 | 1.30 |
| JSON | 1.25 | 1.16 | 1.15 |

And with a row more at 0.3 single token instead of 0.47 (the estimate of
section 37 with every product reading its weights once): prose 1.21 at
depth 1, code 1.64 at depth 2 or 3, JSON 1.45 at depth 3.

llama.cpp's own passes, from its speeds: about 1.55 single tokens of its
own for one draft, 1.7 for two, 2.0 for three, 2.5 for five. A row more
costs it 3.5 to 5 ms where it costs 4.7 to 5.0 here, though its single
token takes 17.7 ms and this engine's 10.2: it shares more of a pass
between its rows than this engine does yet. What the drafter itself costs
it is in the first of those figures and not separated.

So: the drafter is right on the first token more than half of the time on
anything and falls fast behind it except on code; short drafts; and what
decides the gain here is the price of a row more, before the drafter is
written.

## 40. Step 7: the output projection and the head read their weights once too (2026-11-25)

`gemv` (the output projection of attention, the head, and the five
projections of the unfused plan) takes the model's rows per step like
`gemvSet` (section 37): with several, a warp is a weight row for all the
tokens of the step. The default build's kernels are not touched by it
(checked afterwards, section 41). Passes of 2, 3 and 4 rows are the bits
of the single steps on long1.

A desktop was at work on the card for all of this (1.3 to 1.5 GiB held, 4
to 61 % busy, single steps at 11.4 to 11.8 ms instead of 10.15): times
compare inside a run or between runs in turn, not with the sections
before.

| us per launch, same trace | one row | a pass of four rows |
|---|---|---|
| `head_logits` | 748 | 852 |
| `attn_proj` | 16.2 | 32.6 |

The head serves four tokens for 1.14 times one (it was 4.0 times): 576 MB
of weights against a few integer products more. The output projection,
7.5 MB, for 2.0 times (it was 2.5): there the tokens' own work weighs as
much as the read.

The pass of four rows, binaries run in turn (before, after, after,
before): 27.52 and 28.06 ms before, 25.12 and 25.40 after, -2.5 ms; 2.41
to 2.20 single tokens of the same runs. One run each of 2 and 3 rows: 1.40
and 1.77 single tokens (1.44 and 1.93 before).

What a row more costs now, from the traces (at rest figures of section 36
where the kernel has not changed): the experts about 2.3 ms of 4.2, the
small stages 1.0, the scores and values 0.4, the attention projections
0.5, the head 0.03. The experts are more than half of it.

**The experts, before writing them.** Two tokens share an expert's read
only if both route to it: 18.6 distinct experts for the 32 a pass of four
routes to, 12.4 for the 16 of a pass of two (`docs/design/step7.md`). A
kernel that reads each distinct expert once needs the list of distinct
experts of the step and, for each, the tokens that use it and at which
pick (a small stage behind the routing), a warp per (distinct expert, row)
that meets the operand of each of those tokens, and the two halves of the
NVFP4 row product apart as `rowLoad` and `rowUse` are. Estimate from what
the projections showed (a token more on a row already read costs a fifth
of the product): the experts of a pass of four from 3.5 to about 2.6 times
one row, -2.4 ms on the pass, 10 %; of a pass of two, -0.7 ms, 5 %. To be
refuted on one of the two products first.

## 41. Step 7: the experts read once per distinct expert, tried and set aside; a claim corrected (2026-11-25)

**The trial** (section 40's plan, on `gate_up`, the larger of the two
products). A stage behind the selection of the experts marks, for each
(row, pick) of the step, whether it is the first row to route to its
expert, and at which pick every other row routes to it (`moe_share`). The
warps of a first row load the expert's weights once and meet the operand
of every row that routes to it; those of the other rows return at once.
Correct: single steps on their recorded logits, passes of 2 and 4 rows and
passes with wrong drafts the bits of the single steps.

No gain. Two traces taken one after the other, a desktop at work on the
card, last 8 passes of four rows and last 32 single steps:

| us per launch | before | with the shared read |
|---|---|---|
| `ffn_moe_gate_up_scaled`, a pass of four rows | 157.2 | 154.2 |
| the same, one row | 40.6 | 56.4 |
| the two sequences that hold the new stage, a pass of four rows | 43.6 and 27.7 | 58.6 and 31.8 |

The kernel reads 18.6 experts' rows where it read 32 and is no faster; a
single step is 39 % slower in it; and the stage that prepares the sharing
costs the pass 0.46 ms. The pass as a whole: 24.4 and 25.9 ms before, 25.0
and 24.6 after, runs in turn.

**Why**: registers. `tools/kernels.py occupancy` on a build for four rows
(`zig build sass -Dmax-rows=4` first: the tool reads `zig-out/*.cubin`,
which `zig build` alone does not write):

| kernel | registers, one sum per warp | several sums per warp | CTAs an SM holds |
|---|---|---|---|
| `ffn_moe_gate_up_scaled` | 40 to 48 | 54 to 64 | 2 to 3, then 2 |
| `attn_dense` | 40 to 48 | 67 to 79 | 2 to 3, then 1 |
| `attn_proj` | 48 | 55 to 70 | 2, then 1 to 2 |
| `head_logits` | 40 | 48 | 1 |

A third fewer threads in flight for `gate_up`, whose threads wait on a
chain of loads (the expert's index, the weights, the scale table): what
the shared read saves the fewer threads lose. Written sub-block by
sub-block with the operands inside, so that a sub-block's decoded weights
live one turn only, it takes the same 54 to 64; built for two rows per
step, 48 to 62. The attention projections lost more CTAs than it did and
still gained (sections 37 and 40): their threads wait on the weights
alone, and four operands per read is the best case there.

So the estimate of section 40 (10 % of a pass of four) is refuted as
built. What would be needed is a kernel of several sums per warp that
keeps its registers under 43, by reading its machine code; not done. The
code is `zig-out/bench/experts_shared_reads.patch` (against `49adabd`),
not in the tree. The same register question is open for the two
projections, which may have more to give with more CTAs resident.

**A claim corrected.** Sections 37 and 40 and the commits `8e18cc1` and
`49adabd` said the default build's PTX was byte for byte unchanged. The
check behind it compared the hashes of `zig-out/*.ptx` before and after
`zig build`, which does not rewrite those files: it compared a file with
itself. Done properly (`tools/ptx_same.py COMMIT`, which builds the PTX of
the working tree and of a commit and compares them with the compiler's
own names set aside):

- `8e18cc1` did change the default kernels: `rows.rowPart` written as
  `rowUse(rowLoad(..))` computes the same and comes out with its
  instructions in another order (about 340 lines per module). Its bits
  were checked at the time (`tools/check.py`), its speed was not.
  `rowPart` is back to its text of before, `rowLoad` and `rowUse` beside
  it for the kernels of several rows: the default kernels are those of
  `2e231b7` again.
- `49adabd` (`gemv`) did not touch them.

The tool was seen to fail on a real change (against `2316dbc^`) and to
pass on the restored tree.

## 42. Step 7: registers, read from the machine code; and medians (2026-11-26)

The background work the expert trial asked for (section 41): where a
kernel needs its registers, and whether fewer CTAs per SM is what made the
shared product slow.

**Two instruments.**

- `tools/kernels.py pressure SYMBOL`: on the annotated listing, how many
  register values are needed at once along the kernel (a liveness pass over
  its instructions and jumps), where the peak is, which source lines made
  the values alive there, and the source lines under the highest need.
  `ptxas` allocates more than that: 42 registers for a need of 36 in the
  one-sum `attn_dense`, 67 for 52 in the four-sum one, 56 for 49 in the
  shared `gate_up`.
- `tools/trace_medians.py`: the median and the low decile of a kernel's
  durations in a trace. With a desktop at work on the card the mean of a
  kernel is the desktop's: `gate_up` 48.1 us by its mean, 32.4 by its
  median, in the same trace. Two traces of one binary taken in turn with
  another give the same medians to 0.01 us, and they are the at-rest
  figures. **The table of section 41 was made of means and is wrong**; by
  the medians of the same two traces:

| us per launch | before | with the shared read |
|---|---|---|
| `ffn_moe_gate_up_scaled`, a pass of four rows | 117.1 | 138.3 |
| the same, one row | 33.9 | 43.1 |

The shared product was not "no gain": it was 18 % slower on a pass of
four while reading 58 % of the rows, and 27 % slower on one row.
`tools/kernels.py occupancy` and `lines` now assemble the kernels
themselves, with the build options given (`--zig=-Dmax-rows=4`): they read
whatever `.cubin` was lying in `zig-out/` before.

**Does `gate_up` need its three CTAs per SM?** The unchanged kernel with
its shared memory padded to 40 kB, so that an SM holds two: 35.6 us
against 32.4 (medians, one trace each, the others' kernels equal in both).
Ten percent, as section 25 found. It is part of the 27 %, not all of it.

**A loop that held registers for nothing.** `runOnDevice` hands the items
out in rounds, for a grid that has fewer threads than items. A phase alone
in its kernel is launched on a grid of its size and makes one round, but
the loop was there, and its counters alive across the whole body (7 of the
49 values of the shared `gate_up` at its peak). `DeviceOps.one_round`
says so and the loop is gone from those kernels.

| registers | before | one round |
|---|---|---|
| `attn_dense`, one row | 40 to 48, 16 kernels of 27 at two CTAs per SM | 40, all at three |
| `attn_proj`, one row | 48 | 46 (45 would give three CTAs) |
| `attn_dense`, four rows | 67 to 79, one CTA per SM | 64 to 71, two for 26 of 27 |
| `attn_proj`, four rows | 55 to 70 | 61 to 63 |

Same fingerprints. Medians, traces taken in turn:

| us per launch | before | one round |
|---|---|---|
| one row per step: `attn_dense` | 28.70 | 29.12 |
| `attn_scores` | 6.72 | 6.46 |
| `attn_value_parts` | 4.70 | 4.58 |
| `gate_up` | 33.57 | 32.45 and 33.82 |
| a pass of four rows: `attn_dense` | 46.15 | 38.75 |
| head | 835.7 | 820.8 |

Nothing either way for a single step (a third CTA of `attn_dense` per SM
buys nothing, as the trial of 14 warps had said), and the four-sum
`attn_dense` is 16 % shorter with its second CTA: 0.43 ms on a pass of four
rows. Four tokens now cost it 1.35 times one.

**Why the shared `gate_up` is slow, as far as this goes** (hypotheses, in
the order they will be tested):

1. Its chain of loads is one longer. A warp loads its entry of the sharing
   table, branches on it, and only then loads the expert's index and from
   it the weights; the CTA's staging does the same before it copies an
   operand. A thread waits for each in turn. To test: the expert's index
   in the table's entry, read in one wave; the operands staged without
   asking.
2. Two CTAs per SM instead of three: 10 % by the padding trial.
3. Four operands staged one after the other by each staging lane, a trip
   to memory each: the same holds for the two projections.

Not understood: the two traces of the one-round build give `gate_up` at
32.45 and 33.82 and `attn_proj` at 13.63 and 14.02, where the build before
gives the same figures twice.

## 43. Step 7: the two hypotheses of section 42, tested (2026-11-26)

Medians of traces taken one after the other, a desktop at work on the
card (`tools/trace_medians.py`); build for four rows, CTAs of 64 threads
for the sequences.

**Operands staged in one wave: confirmed.** The machine code of the
four-sum `attn_dense` staged its four operands in four blocks one behind
the other, each a 128-bit load from the registers and its store to the
scratch memory: four trips for a staging lane. `moe.stageOperands` loads a
lane's piece of every operand, a fence behind the loads, then stores them.
The default build's kernels are not touched (`tools/ptx_same.py`); passes
of four rows are still the bits of the single steps.

| us per launch | one row before | after | a pass of four rows before | after |
|---|---|---|---|---|
| `attn_dense` | 28.80 | 29.15 | 38.56 | 36.67 |
| `attn_proj` | 14.98 | 15.23 | 27.36 | 26.40 |
| `head_logits` | 658.6 | 659.1 | 819.9 | 750.2 |

0.21 ms less on a pass of four; a single step of this build 0.03 ms more
(it copies the operands of rows it does not have). The head serves four
tokens for 1.14 times one.

**The sharing table and the expert in one read: a small part.** The shared
`gate_up` rewritten (`zig-out/bench/experts_shared_reads_v2.patch`): an
entry of the table holds the four picks and the expert on one cache line,
read as two 128-bit loads issued together; every row's operand staged in
one wave without asking the table first; the row product sub-block by
sub-block. 48 to 64 registers, two CTAs per SM. Exact.

| `ffn_moe_gate_up_scaled`, us per launch | one row | a pass of four rows |
|---|---|---|
| one warp per (row, pick, weight row) | 33.3 | 116.5 |
| shared, first version (section 41) | 43.1 | 138.3 |
| shared, rewritten | 40.9 | 131.5 |

Two microseconds on one row, seven on four: the longer chain of loads was
there and was not the main thing. Still slower than not sharing.

**What is left, not tested.**

- Two CTAs per SM instead of three is worth 10 % on the unshared kernel
  (section 42): 33.3 becomes 36.6, not 40.9.
- In a pass, 42 % of the CTAs belong to a (row, pick) whose expert another
  row reads. They stage four operands, pass their barrier, read the table
  and leave: a trip to memory and a barrier each, in a slot of an SM that
  holds two CTAs. Asking the table before staging would spare them that
  and cost the others a trip.
- Underneath both: a CTA of a staged product does its trips to memory one
  after the other. It stages its operand (a trip), passes its barrier,
  and only then asks for the expert's index (a trip), the weights (a
  trip), the scale table (a trip). None of the last three needs the
  operand. If each thread asked for its weights before the barrier, the
  staging would travel at the same time as the weights instead of in front
  of them, in every staged product, the single step's included (they are
  at 59 to 79 % of the bandwidth). The runner has no place for it today:
  `prepare`, the barrier, then `part`.

## 44. A product that asks for its weights before it stages its operand: 2 % (2026-11-26)

The last lead of section 43, tried on `attn_dense` in the default build
(one row per step). `desc.Phase.early`, a namespace with `load` and `use`
that stands for `part` cut in two: each member loads its share of the
weight row (`rows.rowLoad`), then the CTA stages its operand with a fence
behind its load, passes its barrier, and the member computes
(`rows.rowUse`). The machine code has the order asked for: the weights'
five 128-bit loads and their scales, the staging load, `MEMBAR.SC.CTA`,
the store to the scratch memory, `BAR.SYNC`, the sums. Same fingerprints.
46 to 48 registers instead of 40, two CTAs per SM instead of three.

| `attn_dense`, us per launch | low decile | median |
|---|---|---|
| weights asked for behind the barrier (two traces) | 28.16, 28.10 | 28.90, 28.90 |
| before the staging (two traces) | 27.39, 27.36 | 28.39, 28.32 |

Half a microsecond, 26 us per token. The staging trip is not what the
kernel waits for: with three CTAs per SM at different points of their
work, the weights of one travel while another stages. Not kept; the code
is `zig-out/bench/early_loads.patch` (against `62e864e`).

So for the products of a single step, what was looked at in sections 42
to 44 is closed: more CTAs per SM (nothing for `attn_dense`, 10 % for
`gate_up`, which has them), the loop over rounds (nothing), the order of
the trips to memory (2 %). They run at 59 to 79 % of the bandwidth and the
rest is their start and their end.

**A kernel's median depends on the run.** In the four traces above the
kernels nobody touched take one of two values, and the same in both
binaries: `ffn_moe_gate_up_scaled` 32.5 to 32.7 us in the first and the
fourth trace, 33.6 in the second and the third; `attn_proj` 13.5 to 13.6
and 14.1; `ffn_moe_down_scaled` the other way, 20.5 and 20.2. A process
keeps its value for its whole life. Not explained (where the driver puts
the buffers of a process is a guess). It is what section 42 could not
explain, and it means a difference of 3 % on one kernel between two
traces says nothing: two traces of each binary at least, and `attn_dense`,
which does not do it, was the right kernel to try this on.

## 45. Why step 6 stopped at 46 % of the ceiling: an analysis, nothing run (2026-11-28)

Step 6 went from 38 % of the bandwidth ceiling (section 24) to 46 %
(section 34) and was closed there. This section is a reading of sections 23
to 34 and of the tables already in `zig-out/bench/`, written during the
review of 2026-11-28 (`docs/reviews/2026-11-28-claude-0.md`). No run on the
card, no new measurement; what is estimated says so.

**In one sentence.** The ceiling counts bytes to read; more than half of a
token is time during which almost no weight is read, and no bandwidth
shortens that time.

### The 10.10 ms of a token, by kind

The budget of `docs/STATE.md` (at rest, 2026-11-25, last 32 tokens of long1
at 1100 positions), its lines put together by what the time is made of:

| kind of time | ms | share |
|---|---|---|
| weights read, at the rate the memory delivers them | 4.64 | 46 % |
| what surrounds the 193 large reads (CTAs starting, the operand staged, the sums, the stores): experts 0.73, projections 0.57, head 0.04 | 1.34 | 13 % |
| scores and values over the cache, above their floor | 0.40 | 4 % |
| the levels, above their floor | 3.72 | 37 % |

The first line is not slow: where weights flow they come at the floor of
their bytes (section 25, the correction at its end; the head at 94 %). The
engine is not at 46 % of the bandwidth while it reads; it reads for 4.6 ms
and does something else for 5.5.

### Three causes

**1. The model is a long chain of small computations.** A token goes through
1629 steps that each wait for the one before: 800 launches, and 829 grid
barriers inside the 242 sequences, which hold 1071 stages (the harness
prints 1629 as "stages in sequences"; it is `barriers_per_step`, the 558
kernels of one phase included). 193 of the 800 launches read weights in
quantity (four products per layer visit and the head). The others work on a
vector of 2304 values, 9 KB: what they take is set by how long a trip to
memory is (0.1 to 0.2 µs, several in a row), not by how many bytes a second
the card moves.

**2. Handing a result to the next step costs about 1.5 µs whatever the step
computes.** A step is spread over the 82 SMs, writes its result to global
memory, and the whole card meets at a barrier or at a kernel boundary before
the next one reads it. From the clock table of 2026-11-24
(`zig-out/bench/clk_fenceA.txt`: taken with a desktop at work on the card,
51 to 55 °C, 1942 to 1959 MHz, before the attention changes of section 33;
good for the orders of magnitude, not to the tenth):

| stages of the sequences, by thread 0's time | per token | ms |
|---|---|---|
| up to 1.1 µs | 345 | 0.33 |
| 1.1 to 2 µs | 342 | 0.52 |
| 2 to 4 µs | 192 | 0.54 |
| above 4 µs | 192 | 0.92 |
| all | 1071 | 2.32 |
| waits at their 829 barriers (0.65 µs each) | | 0.54 |
| before the first stage | | 0.08 |

A stage that computes almost nothing (a sum of squares of one vector, a
norm applied, an operand quantised) is 1 µs of its thread's time and 0.65 of
waiting behind it. Counting 1 µs and its wait for each of the 1071 stages,
1.2 µs outside the kernel for each of the 242 sequences (1.16, section 34), and
the 1.33 µs of an empty kernel (section 26) for each of the 269 levels
launched alone: about 2.3 ms of a token are the price of handing over,
which no stage's content changes. Estimate. What is left of the levels,
about 1.7 ms with their 0.32 of floor, is work: the trips to memory one
after the other inside the heavy stages (`ffn_router` 267 µs per token,
`attn_scales` 246, `attn_weigh` 205 then, `ffn_x` 186, the controllers).

**3. The reads cannot overlap the rest.** The ceiling assumes weights flow
all the time. During the levels the card reads almost none (section 29),
and little can be fetched ahead: L2 is 6 MB and a product reads 7 to 26;
the experts to read are only known at the last stage before `gate_up`; and
when it was tried, throttled so as not to choke the stages, it gave 3 µs on
a pair (section 30).

### Why fusion did not move it

Every tool of step 6 keeps the same shape: a computation spread over the
whole card, its result handed over through global memory. So each removes
the price of a launch and leaves the price of handing over.

- Packing the small operations in sequences: 0.39 ms; a stage of a sequence
  costs about what a launch costs (1.1 against 1.33 µs, section 26).
- Merging two stages: the barrier between them, 0.4 to 0.9 µs; their times
  add up (section 28).
- The megakernel: 800 kernel boundaries (0.9 to 1.16 µs outside the kernel
  each) become 800 grid barriers (0.55 to 0.65 µs each), 0.2 to 0.4 ms; with
  the overlap of section 30, 0.4 to 0.5 ms more. 0.6 to 0.9 ms at best,
  about 50 % of the ceiling, and on one grid shape for products and levels
  that want different ones. Estimate from those sections' figures.

What did move the figure was something else each time: five projections in
one kernel (5.7 %, fewer ramps and tails), the loads of a share issued
together behind a fence (3 %), a key read once for its three query heads
and the window's weights and values requested together (0.30 to 0.44 ms).

### What it means

- **216 tok/s is not a figure an engine can reach for this model on this
  card.** It is the right denominator for the products and the wrong one for
  37 % of a token. A ceiling that counted the chain (1629 steps at the few
  tenths of a microsecond a step inside one CTA would cost) and what
  surrounds 193 large reads would be somewhere between 150 and 180 tok/s.
  A guess, not derived: it says the distance left is smaller than 46 %
  suggests, not where it ends.
- **The largest post has not been tried in the one form that changes the
  price of handing over**: a chain of small stages in one CTA, its
  intermediates in shared memory, a CTA barrier between two stages, global
  memory at the two ends only. Strata does it for the mix (one CTA of 256
  threads, section 32). Section 33 set it aside by argument (the sums of
  the states would run one after the other), and the sequence grid of one
  CTA of 512 threads (20.6 ms per token) was not that test: it ran the
  stages as they are, grid barriers and megabyte reads included. It keeps
  the bits if each sum keeps its lanes and its butterfly, and the
  element-wise stages do not care which thread runs them.
- **The cheapest measurement that could refute it**: one chain rewritten
  that way, the attention mix (`attn_mix_scale..8`: eight stages, 12.2 µs
  inside and about 14 in a trace, 19 a token and 4 of its longer form),
  same fingerprints, timed with the clock. Not under about 5 µs: the lead
  is closed. Under it: the stages under 2 µs are 687 of the 1071 and, with
  their waits, about 1.3 ms of a token; about 1 ms would be within reach
  (estimate), the heavy stages and the products staying as they are.

Not decided: step 6 is closed (section 34, `docs/design/step7.md`), and
what a row more costs in a pass is, by section 36, 1.7 times one row for
the levels of four: the same hand-overs. A chain in one CTA would have to
be thought for several rows from the start.
