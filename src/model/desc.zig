//! Comptime description of a model: registers and a program of block instances.
//!
//! A description is independent of any weights file: tensor slots declare the
//! formats their kernels accept, and a quantisation profile (`profile.zig`)
//! pins one format per tensor later (`resolve.zig`).
//!
//! Everything here is comptime-only data. See `docs/design/architecture.md` §4.

const std = @import("std");
const quant = @import("quant");

/// How much of a tensor one token row reads during a decode step. Feeds the
/// bandwidth ceiling (`budget.zig`); it does not affect execution.
pub const Traffic = union(enum) {
    /// Every element is read.
    all,
    /// Only this many slices along the outermost dimension are read: top-k
    /// experts of an expert tensor, one row of an embedding table.
    outer: u64,
    /// Not read during decode.
    none,
};

/// A tensor that must accompany another one for some formats.
///
/// Exists because of llama.cpp PR #32704: NVFP4 expert tensors carry a second,
/// per-expert scale in a separate tensor, and losing it on some visits gives
/// plausible garbage with no error. Declaring it here makes its absence a
/// build error.
pub const Companion = struct {
    /// Field name used by kernels, e.g. `gate_up_scale`.
    field: []const u8,
    /// File name pattern, same placeholders as `TensorSlot.name`.
    name: []const u8,
    shape: []const u64,
    format: quant.Format,
    /// Formats of the main tensor that require this companion. For any other
    /// format the companion must be absent from the file.
    required_for: []const quant.Format,
};

/// A weight tensor a block needs. Bound to a physical layer, so visits of the
/// same layer share it.
pub const TensorSlot = struct {
    /// Field name used by kernels, e.g. `attn_q`.
    field: []const u8,
    /// File name pattern. `{l}` is replaced by the physical layer index.
    name: []const u8,
    /// Shape in file order (ggml order: innermost dimension first).
    shape: []const u64,
    /// Formats the block's kernels can consume.
    accept: []const quant.Format,
    companions: []const Companion = &.{},
    traffic: Traffic = .all,
};

/// Token rows a step can process, as the build was asked (`-Dmax-rows`). A
/// build option because it sizes the registers and the rings of the state,
/// which the host and the kernels must lay out alike. A model takes it, or
/// not, in its limits.
pub const max_rows: u32 = @import("plan_options").max_rows;

/// Concurrent active sequence slots (`-Dmax-slots`, default 1). Values `> 1`
/// enable paged KV/indexer tables and multi-slot recurrent/conv state.
pub const max_slots: u32 = @max(@as(u32, 1), @import("plan_options").max_slots);

/// Token batch size for the companion batched prefill engine (`-Dprefill-rows`, default 32).
pub const prefill_rows: u32 = @import("plan_options").prefill_rows;

/// Optional context length override in tokens (`-Dmax-ctx`, `0` = model default).
pub const max_ctx_override: u32 = @import("plan_options").max_ctx;

/// KV cache storage format (`-Dkv-q4-1=true` selects SealKV 4-bit `.q4_1`,
/// `-Dkv-q8-0=true` selects `.q8_0`, default `.f16`).
pub const kv_format: quant.Format = if (@import("plan_options").kv_q4_1)
    .q4_1
else if (@import("plan_options").kv_q8_0)
    .q8_0
else
    .f16;

/// Place `.kv_full` state slots in zero-copy pinned host RAM (`-Dkv-host=true`).
pub const kv_host: bool = @import("plan_options").kv_host;

/// Enable elastic MoE expert VRAM slabs + zero-copy pinned host mirror (`-Delastic-vram=true`, `#22`).
pub const elastic_vram: bool = @import("plan_options").elastic_vram;

/// Per-QSA-layer VRAM hot LRU cache size in 4-token blocks (`-Dkv-hot-blocks=N`).
pub const kv_hot_blocks: u32 = @import("plan_options").kv_hot_blocks;

/// Optional vocabulary prefix size for the MTP draft LM head (`-Dmtp-draft-vocab`).
/// Zero selects the model's full vocabulary.
pub const mtp_draft_vocab: u32 = @import("plan_options").mtp_draft_vocab;

/// Whether the MTP draft LM head requantizes `output.weight` to full-vocab SoA
/// Q4_K (`-Dmtp-head-q4k`).
pub const mtp_head_q4k: bool = @import("plan_options").mtp_head_q4k;

/// Whether Qwen4-35B-A3B routed MoE experts (`blk.0..39.ffn_{gate,up,down}_exps`)
/// use the 2.0625 bpw Ampere-native `Gauss8D-i8-63` (`g8i8`) format (`-Dmoe-g8i8=true`).
pub const moe_g8i8: bool = @import("plan_options").moe_g8i8;

/// Cells of a `kv_ring` when a step writes up to `rows` positions: the
/// window, plus a cell per row. The rows of a step are written before any is
/// read back, and none may land on a position a row of the step still sees;
/// with `rows` more cells that also holds for the step after, wherever it
/// starts among those rows (rows computed on a guess and not kept are
/// overwritten, not undone).
pub fn ringCells(window: u32, rows: u32) u32 {
    return window + rows;
}

/// Cells of a `shift` when a step writes up to `rows` positions. The rows
/// of a step run side by side: while one reads the `lags` positions before
/// the step, the others store theirs, so all of them need a cell of their
/// own. A single row reads its lags before it stores over the oldest, and
/// needs no more than them.
pub fn shiftCells(lags: u32, rows: u32) u32 {
    return if (rows == 1) lags else lags + rows;
}

/// Kind and geometry of a buffer that persists across tokens.
pub const StateKind = union(enum) {
    /// Sliding-window K and V: a ring of `ringCells` positions.
    kv_ring: struct { heads: u32, head_dim: u32, window: u32 },
    /// Global-attention K and V: one entry per context position.
    kv_full: struct { heads: u32, head_dim: u32 },
    /// Last `lags` inputs of a short convolution, F32: a ring of
    /// `shiftCells` positions per channel.
    shift: struct { lags: u32, channels: u32 },
    /// Opaque F32 state of a recurrent block.
    recurrent: struct {
        elems: u64,
        /// F32 elements owned per active sequence slot (`0` = global/shared, not
        /// checkpointed or cloned per sequence; `> 0` = per-slot slice at
        /// `base + slot * per_slot_elems * 4`).
        per_slot_elems: u64 = 0,
        /// True when solo multi-row MTP uses slots `0..ssm_slots-1` as a rollback ring.
        uses_solo_ring: bool = false,
    },
};

/// A persistent buffer a block needs. Bound to a visit: two visits of the same
/// physical layer do not share it.
pub const StateSlot = struct {
    field: []const u8,
    kind: StateKind,
};

/// Named activation buffer that lives for one token step.
pub const Register = struct {
    name: []const u8,
    /// Elements per entry, per token row.
    width: u32,
    /// Number of entries; more than one makes it a stack of vectors.
    depth: u32 = 1,
    /// Written by the host before the step (token ids, test inputs): blocks
    /// may read it without any block having written it.
    input: bool = false,
    /// Optional aliasing group (`> 0`). Group `0` is persistent across phases;
    /// distinct non-zero groups overlay the same arena offset (disjoint lifetimes),
    /// while registers in the same group are laid out sequentially.
    alias_group: u8 = 0,
    /// Optional cap on allocated token rows (`0` = full `limits.max_rows`; `> 0`
    /// caps allocation to `@min(limits.max_rows, max_rows_cap)` for tiled or
    /// layer-wide scratch buffers like `qsa_idx_scores` and `qsa_kv_stage`, `#65`).
    max_rows_cap: u32 = 0,
};

/// One step of a block: the work every thread does between two
/// synchronisation points. An op is a phase whose output the reference can
/// dump; a fused phase does the work of several ops.
///
/// A phase is a set of independent items. `run` computes one item; whoever
/// runs the phase (a kernel of its own, the megakernel, the CPU twin) decides
/// which thread computes which item. The result of an item must not depend on
/// that choice: this is what makes every execution give the same bits.
pub const Phase = struct {
    /// For an op, the name of the reference tensor it produces.
    name: []const u8,
    /// Threads per CTA when the phase is launched as a kernel of its own.
    /// Items are handed out in order, so a CTA always works on `lanes`
    /// consecutive items starting at a multiple of its size.
    lanes: u32,
    /// Work items for `rows` token rows.
    items: fn (rows: u32) u32,
    /// Computes item `item`, alone. `x` says which thread this is and gives
    /// the CTA's scratch memory; `b` gives the visit's tensors, state,
    /// registers. Null for a phase whose items are computed by groups of
    /// threads (`width`, `part`, `store`).
    run: ?fn (x: anytype, b: anytype, item: u32) void = null,
    /// Threads that compute one item together: 1, or a power of two up to a
    /// warp (32). A group is `width` consecutive lanes of a CTA.
    width: u32 = 1,
    /// For `width > 1`: what member `member` of the group contributes to item
    /// `item`. The item's value is the sum of the parts in butterfly order
    /// (`quant.group.sum`), which is how a warp adds with shuffles.
    part: ?fn (x: anytype, b: anytype, item: u32, member: u32) f32 = null,
    /// For `width > 1`: stores item `item` given the sum of its parts. Called
    /// by the first member of the group only.
    store: ?fn (x: anytype, b: anytype, item: u32, total: f32) void = null,
    /// For `width > 1`: run by every member of the group once the sum of
    /// item `item` is known. The lanes that computed a sum go on with it at
    /// once, where a phase of its own would wait for it behind a barrier. It
    /// takes the sum as its argument and must not read what `store` writes:
    /// on the device nothing orders the first lane's store before the other
    /// lanes' loads (the host twin happens to run `store` first).
    after: ?fn (x: anytype, b: anytype, item: u32, member: u32, total: f32) void = null,
    /// Optional second reduction after the first (`afterPart` consumes the
    /// first reduction's `total` and produces a per-lane contribution whose
    /// group sum is delivered to `afterStore` on member 0).
    afterPart: ?fn (x: anytype, b: anytype, item: u32, member: u32, total: f32) f32 = null,
    /// Stores the result of `afterPart`'s group reduction. Called by member 0 only.
    afterStore: ?fn (x: anytype, b: anytype, item: u32, total: f32) void = null,
    /// Where the phase's result is once the step is done, for validation
    /// against the reference tensor called `name`. Null for phases that
    /// produce something the reference does not expose.
    output: ?Output = null,
    /// Bytes of scratch memory shared by the threads of a CTA (shared memory
    /// on the device). Only `prepare` may write it.
    scratch_bytes: u32 = 0,
    /// Fills the scratch memory for the items the CTA is about to run, the
    /// first of which is `first` (a CTA runs `lanes / width` consecutive
    /// items). Run by every thread of the CTA, each doing
    /// its share (`x.lane` of `x.lanes`); a CTA barrier follows. What it
    /// stores must be a pure copy or a table: never something that depends on
    /// how the work is shared out.
    prepare: ?fn (x: anytype, b: anytype, first: u32) void = null,
    /// Optional second stage of CTA scratch preparation, separated from `prepare`
    /// by a CTA barrier (e.g. parallel element-wise transform into scratch,
    /// followed by sub-block quantisation from scratch).
    prepareAfter: ?fn (x: anytype, b: anytype, first: u32) void = null,
    /// Optional CTA-wide post-phase callback, separated from the phase body by
    /// a CTA barrier (e.g. quantising a 16-element output sub-block from SMEM).
    ctaAfter: ?fn (x: anytype, b: anytype, first: u32) void = null,
    /// For `width > 1`: the group computes this many sums per item instead
    /// of one, up to four, each in the butterfly order of a single one.
    /// `parts` and `stores` then stand for `part` and `store`. For items
    /// whose sums read the same operand: it is loaded once.
    sums: u32 = 1,
    /// What member `member` contributes to each of the `sums` sums of item
    /// `item`; the components beyond `sums` are ignored.
    parts: ?fn (x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) = null,
    /// Stores item `item` given its sums. Called by the first member only.
    stores: ?fn (x: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void = null,
    /// For `sums > 4` (or arbitrary `sums`): writes `sums` per-lane contributions
    /// into `out[0..sums]`, each reduced independently in canonical butterfly order.
    batchParts: ?fn (x: anytype, b: anytype, item: u32, member: u32, out: [*]f32) void = null,
    /// Stores item `item` given `totals[0..sums]` from `batchParts`. Member 0 only.
    batchStores: ?fn (x: anytype, b: anytype, item: u32, totals: [*]const f32) void = null,
    /// The phase wants a grid of its own shape (a product limited by memory
    /// or by the number of SMs it is spread over): `pack` leaves it alone.
    own_grid: bool = false,
    /// A sequence: these phases, in order, in one kernel on a fixed grid,
    /// with a grid barrier where their kernel boundaries were. The bodies
    /// are untouched, so the bits are too. `items`, `run`, `part`, `store`
    /// of the sequence itself are unused.
    stages: []const Phase = &.{},
    /// Aliasing group (`> 0`) of scratch registers this phase is allowed to
    /// access (`0` = persistent registers only). Enforced at comptime by
    /// `runtime.Binding` so overlapping `alias_group`s cannot clobber each
    /// other silently (`#49`).
    alias_group: u8 = 0,
};

/// Tags every phase in `phases` (recursing into `stages`) with `group` so
/// `runtime.Binding` verifies disjoint `alias_group` lifetimes at comptime (`#49`).
pub fn inAliasGroup(comptime group: u8, comptime phases: []const Phase) []const Phase {
    comptime {
        var out: [phases.len]Phase = undefined;
        for (phases, &out) |phase, *dst| {
            var copy = phase;
            copy.alias_group = group;
            if (copy.stages.len != 0) {
                copy.stages = inAliasGroup(group, copy.stages);
            }
            dst.* = copy;
        }
        const frozen = out;
        return &frozen;
    }
}

fn noItems(_: u32) u32 {
    return 0;
}

/// The sequence of `stages` (see `Phase.stages`).
pub fn sequence(comptime stages: []const Phase) Phase {
    for (stages) |stage| {
        if (stage.stages.len != 0 or stage.prepare != null or stage.scratch_bytes != 0) @compileError("stage '" ++ stage.name ++ "' cannot be part of a sequence");
    }
    return .{
        .name = std.fmt.comptimePrint("{s}..{d}", .{ stages[0].name, stages.len }),
        .lanes = 32,
        .items = noItems,
        .stages = stages,
    };
}

/// Whether `pack` may put a phase in a sequence.
fn packable(comptime phase: Phase) bool {
    return !phase.own_grid and phase.prepare == null and phase.scratch_bytes == 0 and phase.stages.len == 0;
}

/// Fusion without rewriting: every run of consecutive phases that do not ask
/// for a grid of their own becomes one sequence. A small phase launched alone
/// costs 2 to 9 us whatever it computes (architecture.md section 17).
pub fn pack(comptime phases: []const Phase) []const Phase {
    // `-Dpack=false`: every phase a kernel of its own, for a trace.
    if (!@import("plan_options").pack) return phases;
    @setEvalBranchQuota(100_000);
    var out: []const Phase = &.{};
    var first: usize = 0;
    while (first < phases.len) {
        var end = first;
        while (end < phases.len and packable(phases[end])) end += 1;
        if (end - first >= 2) {
            out = out ++ [_]Phase{sequence(phases[first..end])};
            first = end;
        } else {
            out = out ++ [_]Phase{phases[first]};
            first += 1;
        }
    }
    const done = out;
    return done;
}

/// A register, or one entry of a register that holds several vectors.
pub const Output = struct {
    register: []const u8,
    entry: u32 = 0,
};

/// One block variant, type-erased so that a program can hold different kinds.
pub const Block = struct {
    /// The instantiated block type. Its identity is the identity of the
    /// variant (Zig memoises generic instantiations), and it is where ops and
    /// phases will live.
    Impl: type,
    /// Human-readable kind, e.g. `inkling.Layer`.
    kind: []const u8,
    tensors: []const TensorSlot,
    state: []const StateSlot,
    /// Registers read before being written by this block.
    reads: []const []const u8,
    /// Registers written by this block.
    writes: []const []const u8,
    /// Fusion level 0: the specification, one phase per op.
    ops: []const Phase,
    /// Hand-fused implementation of the same block, if it has one.
    phases: ?[]const Phase,

    /// Erases a block type. `Impl` must declare `kind`; everything else
    /// defaults to empty.
    pub fn of(comptime Impl: type) Block {
        return .{
            .Impl = Impl,
            .kind = Impl.kind,
            .tensors = if (@hasDecl(Impl, "tensors")) Impl.tensors else &.{},
            .state = if (@hasDecl(Impl, "state")) Impl.state else &.{},
            .reads = if (@hasDecl(Impl, "reads")) Impl.reads else &.{},
            .writes = if (@hasDecl(Impl, "writes")) Impl.writes else &.{},
            .ops = if (@hasDecl(Impl, "ops")) Impl.ops else &.{},
            .phases = if (@hasDecl(Impl, "phases")) Impl.phases else null,
        };
    }
};

/// A range of physical layers, each instantiating a block chosen by `make`.
pub const Layers = struct {
    /// First physical layer.
    from: u32,
    /// One past the last physical layer.
    end: u32,
    /// Block of physical layer `layer` on loop pass `pass` (0 outside loops).
    make: fn (layer: u32, pass: u32) Block,
};

/// Repeats `each` `times` times. Weights are bound by layer, so they are
/// shared between passes; state is bound by visit, so it is not.
pub const Loop = struct {
    times: u32,
    each: []const Node,
};

/// Program node.
pub const Node = union(enum) {
    /// One block instance, not tied to a physical layer.
    block: Block,
    /// One block instance whose variant depends on the loop pass.
    per_pass: fn (pass: u32) Block,
    layers: Layers,
    loop: Loop,
};

/// A model.
pub const Desc = struct {
    name: []const u8,
    /// `general.architecture` expected in the weights file.
    arch: []const u8,
    registers: []const Register,
    program: []const Node,
    /// Slot index the numerical reference gives to `(layer, pass)`, used to
    /// match its dumps. Null when the reference numbers visits in order.
    refSlot: ?fn (layer: u32, pass: u32) u32 = null,

    /// Looks a register up by name.
    pub fn register(comptime self: Desc, comptime name: []const u8) ?Register {
        for (self.registers) |reg| {
            if (std.mem.eql(u8, reg.name, name)) return reg;
        }
        return null;
    }
};

/// Replaces `{l}` in a tensor name pattern. A pattern with `{l}` needs a layer.
pub fn expandName(comptime pattern: []const u8, comptime layer: ?u32) []const u8 {
    const pos = std.mem.find(u8, pattern, "{l}") orelse return pattern;
    const idx = layer orelse @compileError("tensor name '" ++ pattern ++ "' needs a layer, but its block is not in a layer range");
    return pattern[0..pos] ++ std.fmt.comptimePrint("{d}", .{idx}) ++ pattern[pos + 3 ..];
}

test "expandName" {
    try std.testing.expectEqualStrings("blk.17.attn_q.weight", comptime expandName("blk.{l}.attn_q.weight", 17));
    try std.testing.expectEqualStrings("output.weight", comptime expandName("output.weight", null));
}
