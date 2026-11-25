//! The operations of one Inkling 2 layer visit, unfused: fusion level 0, the
//! definition every faster version must reproduce.
//!
//! Each operation is a phase named after the tensor llama.cpp gives the same
//! result (`Qcur`, `kqv_out`, `ffn_moe_logits`, ...), so that it can be checked
//! against the reference dumps one by one; operations the reference does not
//! name have descriptive names of their own. Every intermediate lives in a
//! register: nothing is fused, nothing is kept in a kernel's registers.
//!
//! Semantics read in llama.cpp 690b87d88: `src/models/inkling2.cpp`
//! (`build_layer`, `mix`, `clip`, `convolve`), `src/llama-graph.cpp`
//! (`build_norm`, `build_attn`, `build_moe_ffn`) and the CPU operators of ggml.
//! Where the reference rounds (activations to 8 bits in its quantised
//! products, the attention bias to F16) this code does not: it is the exact
//! model up to the 16-bit operands of `quant.act`.
//!
//! Covers every layer shape of the model: sliding-window and global
//! attention, with or without the loop controllers of passes 2 and 3; plus
//! the embedding, the pass boundary and the head.

const std = @import("std");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const family = @import("root.zig");
const moe = @import("moe.zig");

/// A phase that runs `body(b, token, index)` for `count` indices per token row.
fn each(comptime name: []const u8, comptime count: u32, comptime output: ?desc.Output, comptime body: anytype) desc.Phase {
    const impl = struct {
        fn items(rows: u32) u32 {
            return rows * count;
        }
        fn run(_: anytype, b: anytype, item: u32) void {
            body(b, item / count, item % count);
        }
    };
    return .{ .name = name, .lanes = if (count < 64) 32 else 128, .items = impl.items, .run = impl.run, .output = output };
}

/// A phase of `count` values per token row, each computed by the 32 lanes of
/// a warp together: `part(b, token, index, member)` is what one lane
/// contributes, `store(b, token, index, total)` receives their sum. The parts
/// are added in the same butterfly order on the host and on the device, so
/// the value is the one a single thread would compute with `dotRow`: this is
/// what makes a row product fast without making it another number. One
/// thread walking a row of 2304 elements takes 45 to 200 us (measured,
/// architecture.md section 16).
fn byWarp(comptime name: []const u8, comptime count: u32, comptime output: ?desc.Output, comptime part: anytype, comptime store: anytype) desc.Phase {
    const impl = struct {
        fn items(rows: u32) u32 {
            return rows * count;
        }
        fn partOf(_: anytype, b: anytype, item: u32, member: u32) f32 {
            return part(b, item / count, item % count, member);
        }
        fn storeOf(_: anytype, b: anytype, item: u32, total: f32) void {
            store(b, item / count, item % count, total);
        }
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * warpsPerCta(count),
        .width = quant.float.row_lanes,
        .items = impl.items,
        .part = impl.partOf,
        .store = impl.storeOf,
        .output = output,
    };
}

/// `byWarp` for `sums` values per index that read the same operand:
/// `parts(b, token, index, member)` is what one lane contributes to each,
/// `stores(b, token, index, totals)` receives the sums.
fn byWarpSums(comptime name: []const u8, comptime count: u32, comptime sums: u32, comptime parts: anytype, comptime stores: anytype) desc.Phase {
    const impl = struct {
        fn items(rows: u32) u32 {
            return rows * count;
        }
        fn partsOf(_: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
            return parts(b, item / count, item % count, member);
        }
        fn storesOf(_: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
            stores(b, item / count, item % count, totals);
        }
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * warpsPerCta(count),
        .width = quant.float.row_lanes,
        .items = impl.items,
        .sums = sums,
        .parts = impl.partsOf,
        .stores = impl.storesOf,
    };
}

/// `byWarp` whose lanes go on with the sum they have just computed:
/// `after(b, token, index, member, total)` is run by every lane of the warp.
/// For a sum that the next element-wise phase needs: computed by the warps
/// that use it, it costs them one more wave of loads, and a phase and its
/// barrier are gone.
fn byWarpThen(comptime name: []const u8, comptime count: u32, comptime output: ?desc.Output, comptime part: anytype, comptime store: anytype, comptime after: anytype) desc.Phase {
    const impl = struct {
        fn afterOf(_: anytype, b: anytype, item: u32, member: u32, total: f32) void {
            after(b, item / count, item % count, member, total);
        }
    };
    var phase = byWarp(name, count, output, part, store);
    phase.after = impl.afterOf;
    return phase;
}

/// `phase`, asking for a grid of its own: `desc.pack` does not put it in a
/// sequence. For the kernels that read megabytes or want every SM.
fn alone(comptime phase: desc.Phase) desc.Phase {
    var out = phase;
    out.own_grid = true;
    return out;
}

/// What lane `member` contributes to the sum of squares of `len` elements.
inline fn squaresPart(vector: anytype, comptime len: u32, member: u32) f32 {
    return floatRowPart(vector, vector, len, member);
}

/// What lane `member` contributes to the product of two F32 rows of `len`
/// elements that start on 16-byte boundaries (rows of a tensor, entries of a
/// register): with wide loads when the length allows.
inline fn floatRowPart(row: anytype, x: anytype, comptime len: u32, member: u32) f32 {
    return if (comptime quant.float.wideFits(len)) quant.float.rowPartWide(row, x, len, member) else quant.float.rowPart(f32, row, x, len, member);
}

/// The register a phase leaves its result in, for validation.
fn tap(comptime register: []const u8) desc.Output {
    return .{ .register = register };
}

/// Same, for one entry of a register with several.
fn tapOf(comptime register: []const u8, comptime entry: u32) desc.Output {
    return .{ .register = register, .entry = entry };
}

/// The address space of a pointer type: on the device it must be carried
/// along so that loads are `LDG` and not generic.
fn spaceOf(comptime Pointer: type) std.lang.AddressSpace {
    return @typeInfo(Pointer).pointer.attrs.@"addrspace" orelse .generic;
}

/// `ptr` as a pointer to elements of `T`, same address space.
inline fn view(comptime T: type, ptr: anytype) [*]addrspace(spaceOf(@TypeOf(ptr))) const T {
    return @ptrCast(@alignCast(ptr));
}

/// `1 / sqrt(mean(v^2) + eps)` from the sum of the squares of `len` elements
/// (summed in the canonical lane order).
inline fn rmsScale(squares: f32, comptime len: u32, comptime eps: f32) f32 {
    return 1.0 / @sqrt(squares / @as(f32, @floatFromInt(len)) + eps);
}

/// Factor that brings a vector down to an L2 norm of at most `threshold`,
/// from the sum of its squares (the reference's `clip`: norm + 1e-6, factor
/// clamped to [0, 1]).
inline fn clipFactor(squares: f32, comptime threshold: f32) f32 {
    const norm = @sqrt(squares) + 1e-6;
    return @min(@max(threshold / norm, 0.0), 1.0);
}

/// A 16-bit operand in three registers: 8 words, a scale and an integer sum
/// per 16-element sub-block. The registers may hold several operands, one per
/// entry.
const Operand = struct {
    words: []const u8,
    scales: []const u8,
    sums: []const u8,
};

/// Entry `entry` of a register as elements of `T`.
inline fn entryAs(comptime T: type, b: anytype, comptime name: []const u8, token: u32, entry: u32) [*]addrspace(spaceOf(@TypeOf(b.reg(name, token)))) T {
    return @ptrCast(b.regEntry(name, token, entry));
}

/// Phase that quantises entry `source_entry` of register `source` (`elems`
/// elements) to 16 bits in natural order, into entry `entry` of `operand`.
fn quantise(comptime name: []const u8, comptime source: []const u8, comptime source_entry: u32, comptime elems: u32, comptime operand: Operand, comptime entry: u32) desc.Phase {
    const subs = elems / quant.act.sub_elems;
    const impl = struct {
        fn body(b: anytype, token: u32, idx: u32) void {
            quant.act.quantizeSub(
                quant.rows.act_order,
                b.regEntry(source, token, source_entry) + idx * quant.act.sub_elems,
                entryAs(u32, b, operand.words, token, entry) + idx * quant.act.words,
                &b.regEntry(operand.scales, token, entry)[idx],
                &entryAs(i32, b, operand.sums, token, entry)[idx],
            );
        }
    };
    return each(name, subs, null, impl.body);
}

/// Warps per CTA of a phase of `count` rows, one warp each: one until there
/// are two CTAs per SM, then up to 16. 64 rows of 4608 in 4 CTAs took 44 us,
/// the 4 SMs that ran them being the limit (2026-11-22).
fn warpsPerCta(comptime count: u32) u32 {
    return std.math.clamp((count + 163) / 164, 1, 16);
}

/// Rows from which a dense product copies its operand to the scratch memory
/// of each CTA. Below, the copy and its barrier cost more than they save.
const dense_stage_min_rows = 2000;

/// Rows from which a dense product takes CTAs of 32 warps, so that an SM
/// holds one: the output head (200 058 rows, 576 MB) runs 656 us with 1024
/// threads of an SM reading its rows and 708 us with 1536, which is what
/// three CTAs of 16 warps come to once the kernel fits in 40 registers. The
/// expert products are the other way round (36.0 and 21.4 us with 1536
/// threads, 40.1 and 25.8 with 1024). Card at rest, architecture.md
/// section 25.
const dense_one_cta_min_rows = 100_000;

/// A dense quantised matrix times a 16-bit operand: one warp per output row.
/// On a large matrix the operand is copied once per CTA to its scratch
/// memory (`moe.stageOperand`). A CTA holds rows of one token only: the row
/// count is padded to whole CTAs with rows that compute nothing.
fn gemv(comptime name: []const u8, comptime field: []const u8, comptime rows: u32, comptime elems: u32, comptime operand: Operand, comptime entry: u32, comptime out: []const u8, comptime max_rows: u32) desc.Phase {
    const subs = elems / quant.act.sub_elems;
    const per_cta = if (rows >= dense_one_cta_min_rows) 32 else warpsPerCta(rows);
    const padded = (rows + per_cta - 1) / per_cta * per_cta;
    const staged = rows >= dense_stage_min_rows;
    const impl = struct {
        fn items(token_rows: u32) u32 {
            return token_rows * padded;
        }
        fn prepare(x: anytype, b: anytype, first: u32) void {
            const token = first / padded;
            moe.stageOperand(x, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry), subs);
        }
        fn part(x: anytype, b: anytype, item: u32, member: u32) f32 {
            const row = item % padded;
            if (row >= rows) return 0;
            const layout = comptime @TypeOf(b).format(field).deviceLayout();
            if (layout == .verbatim) @compileError("no dense kernel for " ++ @tagName(@TypeOf(b).format(field)) ++ " (" ++ field ++ ")");
            const bytes = b.tensor(field) + @as(u64, row) * comptime layout.rowBytes(elems);
            if (!staged) {
                const token = item / padded;
                return quant.rows.rowPart(layout, bytes, elems, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry), member);
            }
            return quant.rows.rowPart(layout, bytes, elems, x.staged(u32, 0), x.staged(f32, subs * quant.act.words * 4), x.staged(i32, subs * (quant.act.words + 1) * 4), member);
        }
        fn store(_: anytype, b: anytype, item: u32, total: f32) void {
            const row = item % padded;
            if (row < rows) b.reg(out, item / padded)[row] = total;
        }
    };
    // With several token rows per step: a warp is a weight row for all of
    // them, as in `gemvSet`.
    const staged_bytes = moe.stagedBytes(subs);
    const shared = struct {
        fn items(_: u32) u32 {
            return padded;
        }
        fn prepare(x: anytype, b: anytype, _: u32) void {
            var words: [max_rows]@TypeOf(entryAs(u32, b, operand.words, 0, entry)) = undefined;
            var scales: [max_rows]@TypeOf(b.regEntry(operand.scales, 0, entry)) = undefined;
            var sums: [max_rows]@TypeOf(entryAs(i32, b, operand.sums, 0, entry)) = undefined;
            inline for (0..max_rows) |token| {
                words[token] = entryAs(u32, b, operand.words, token, entry);
                scales[token] = b.regEntry(operand.scales, token, entry);
                sums[token] = entryAs(i32, b, operand.sums, token, entry);
            }
            moe.stageOperands(x, max_rows, staged_bytes, words, scales, sums, subs);
        }
        fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
            var sums: @Vector(4, f32) = @splat(0);
            if (item >= rows) return sums;
            const layout = comptime @TypeOf(b).format(field).deviceLayout();
            if (layout == .verbatim) @compileError("no dense kernel for " ++ @tagName(@TypeOf(b).format(field)) ++ " (" ++ field ++ ")");
            const bytes = b.tensor(field) + @as(u64, item) * comptime layout.rowBytes(elems);
            const share = quant.rows.rowLoad(layout, bytes, elems, member);
            const live = b.step().rows;
            inline for (0..max_rows) |token| {
                if (token < live) sums[token] = if (staged)
                    quant.rows.rowUse(layout, bytes, elems, share, x.staged(u32, token * staged_bytes), x.staged(f32, token * staged_bytes + subs * quant.act.words * 4), x.staged(i32, token * staged_bytes + subs * (quant.act.words + 1) * 4), member)
                else
                    quant.rows.rowUse(layout, bytes, elems, share, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry), member);
            }
            return sums;
        }
        fn stores(_: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
            if (item >= rows) return;
            const live = b.step().rows;
            inline for (0..max_rows) |token| {
                if (token < live) b.reg(out, token)[item] = totals[token];
            }
        }
    };
    if (max_rows > 4) @compileError("gemv makes up to four sums per warp: more token rows per step need more rounds");
    if (max_rows > 1) return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .width = quant.float.row_lanes,
        .items = shared.items,
        .sums = max_rows,
        .parts = shared.parts,
        .stores = shared.stores,
        .scratch_bytes = if (staged) max_rows * staged_bytes else 0,
        .prepare = if (staged) shared.prepare else null,
        .own_grid = true,
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .width = quant.float.row_lanes,
        .items = impl.items,
        .part = impl.part,
        .store = impl.store,
        .scratch_bytes = if (staged) staged_bytes else 0,
        .prepare = if (staged) impl.prepare else null,
        .own_grid = true,
    };
}

/// One product of a `gemvSet`: the rows of tensor `field` times entry `entry`
/// of the set's operand, into register `out`.
const Dense = struct {
    field: []const u8,
    rows: u32,
    entry: u32,
    out: []const u8,
};

/// Warps per CTA of a `gemvSet`: what the largest products of a layer take
/// alone (`warpsPerCta`).
const set_warps = 16;

/// Several dense quantised matrices times 16-bit operands of `elems`
/// elements, in one kernel: their rows one product after the other, each
/// product padded to whole CTAs so that a CTA stages one operand. The same
/// parts and sums as one `gemv` per product, hence the same bits; what goes
/// is a launch, a ramp and a tail per product, which is most of a product of
/// a few megabytes.
///
/// `max_rows` is the token rows a step can have. With one, a warp is a row of
/// a product for the step's token. With several, a warp is a row of a
/// product for all the token rows of the step: it loads the weights once and
/// meets each token's operand, staged one behind the other, with the parts
/// and the sums a warp per token would make. The weights are what the
/// product reads; read once per token, four tokens cost 3.6 times one
/// (architecture.md section 36).
fn gemvSet(comptime name: []const u8, comptime set: []const Dense, comptime elems: u32, comptime operand: Operand, comptime max_rows: u32) desc.Phase {
    const subs = elems / quant.act.sub_elems;
    // First padded row of each product, then the total.
    const starts: [set.len + 1]u32 = blk: {
        var out: [set.len + 1]u32 = undefined;
        var next: u32 = 0;
        for (set, 0..) |dense, which| {
            out[which] = next;
            next += (dense.rows + set_warps - 1) / set_warps * set_warps;
        }
        out[set.len] = next;
        break :blk out;
    };
    const padded = starts[set.len];
    const impl = struct {
        fn items(token_rows: u32) u32 {
            return token_rows * padded;
        }
        fn prepare(x: anytype, b: anytype, first: u32) void {
            const token = first / padded;
            const row = first % padded;
            var entry: u32 = 0;
            inline for (set, 0..) |dense, which| {
                if (row >= starts[which] and row < starts[which + 1]) entry = dense.entry;
            }
            moe.stageOperand(x, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry), subs);
        }
        fn part(x: anytype, b: anytype, item: u32, member: u32) f32 {
            const row = item % padded;
            inline for (set, 0..) |dense, which| {
                if (row >= starts[which] and row < starts[which + 1]) {
                    const local = row - starts[which];
                    if (local >= dense.rows) return 0;
                    const layout = comptime @TypeOf(b).format(dense.field).deviceLayout();
                    if (layout == .verbatim) @compileError("no dense kernel for " ++ @tagName(@TypeOf(b).format(dense.field)) ++ " (" ++ dense.field ++ ")");
                    const bytes = b.tensor(dense.field) + @as(u64, local) * comptime layout.rowBytes(elems);
                    return quant.rows.rowPart(layout, bytes, elems, x.staged(u32, 0), x.staged(f32, subs * quant.act.words * 4), x.staged(i32, subs * (quant.act.words + 1) * 4), member);
                }
            }
            return 0;
        }
        fn store(_: anytype, b: anytype, item: u32, total: f32) void {
            const row = item % padded;
            inline for (set, 0..) |dense, which| {
                if (row >= starts[which] and row < starts[which + 1]) {
                    const local = row - starts[which];
                    if (local < dense.rows) b.reg(dense.out, item / padded)[local] = total;
                }
            }
        }
    };
    const staged = moe.stagedBytes(subs);
    const shared = struct {
        fn items(_: u32) u32 {
            return padded;
        }
        fn prepare(x: anytype, b: anytype, first: u32) void {
            var entry: u32 = 0;
            inline for (set, 0..) |dense, which| {
                if (first >= starts[which] and first < starts[which + 1]) entry = dense.entry;
            }
            var words: [max_rows]@TypeOf(entryAs(u32, b, operand.words, 0, entry)) = undefined;
            var scales: [max_rows]@TypeOf(b.regEntry(operand.scales, 0, entry)) = undefined;
            var sums: [max_rows]@TypeOf(entryAs(i32, b, operand.sums, 0, entry)) = undefined;
            inline for (0..max_rows) |token| {
                words[token] = entryAs(u32, b, operand.words, token, entry);
                scales[token] = b.regEntry(operand.scales, token, entry);
                sums[token] = entryAs(i32, b, operand.sums, token, entry);
            }
            moe.stageOperands(x, max_rows, staged, words, scales, sums, subs);
        }
        fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
            var out: @Vector(4, f32) = @splat(0);
            inline for (set, 0..) |dense, which| {
                if (item >= starts[which] and item < starts[which + 1]) {
                    const local = item - starts[which];
                    if (local >= dense.rows) return out;
                    const layout = comptime @TypeOf(b).format(dense.field).deviceLayout();
                    if (layout == .verbatim) @compileError("no dense kernel for " ++ @tagName(@TypeOf(b).format(dense.field)) ++ " (" ++ dense.field ++ ")");
                    const bytes = b.tensor(dense.field) + @as(u64, local) * comptime layout.rowBytes(elems);
                    const share = quant.rows.rowLoad(layout, bytes, elems, member);
                    const live = b.step().rows;
                    inline for (0..max_rows) |token| {
                        if (token < live) out[token] = quant.rows.rowUse(layout, bytes, elems, share, x.staged(u32, token * staged), x.staged(f32, token * staged + subs * quant.act.words * 4), x.staged(i32, token * staged + subs * (quant.act.words + 1) * 4), member);
                    }
                }
            }
            return out;
        }
        fn stores(_: anytype, b: anytype, item: u32, totals: @Vector(4, f32)) void {
            inline for (set, 0..) |dense, which| {
                if (item >= starts[which] and item < starts[which + 1]) {
                    const local = item - starts[which];
                    const live = b.step().rows;
                    if (local < dense.rows) {
                        inline for (0..max_rows) |token| {
                            if (token < live) b.reg(dense.out, token)[local] = totals[token];
                        }
                    }
                }
            }
        }
    };
    if (max_rows > 4) @compileError("gemvSet makes up to four sums per warp: more token rows per step need more rounds");
    if (max_rows > 1) return .{
        .name = name,
        .lanes = quant.float.row_lanes * set_warps,
        .width = quant.float.row_lanes,
        .items = shared.items,
        .sums = max_rows,
        .parts = shared.parts,
        .stores = shared.stores,
        .scratch_bytes = max_rows * staged,
        .prepare = shared.prepare,
        .own_grid = true,
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * set_warps,
        .width = quant.float.row_lanes,
        .items = impl.items,
        .part = impl.part,
        .store = impl.store,
        .scratch_bytes = staged,
        .prepare = impl.prepare,
        .own_grid = true,
    };
}

/// The rows of an F32 or BF16 matrix times an unquantised vector (entry
/// `source_entry` of register `source`).
fn floatGemv(comptime name: []const u8, comptime field: []const u8, comptime rows: u32, comptime elems: u32, comptime source: []const u8, comptime source_entry: u32, comptime out: []const u8, comptime output: ?desc.Output) desc.Phase {
    const impl = struct {
        fn part(b: anytype, token: u32, idx: u32, member: u32) f32 {
            const x = b.regEntry(source, token, source_entry);
            return switch (comptime @TypeOf(b).format(field)) {
                .f32 => floatRowPart(b.tensor(field) + idx * elems, x, elems, member),
                .bf16 => quant.float.rowPart(u16, view(u16, b.tensor(field)) + idx * elems, x, elems, member),
                else => |format| @compileError("floatGemv on " ++ @tagName(format)),
            };
        }
        fn store(b: anytype, token: u32, idx: u32, total: f32) void {
            b.reg(out, token)[idx] = total;
        }
    };
    return byWarp(name, rows, output, impl.part, impl.store);
}

/// Ages whose scores one thread reduces to their maximum.
const max_block = 32;

/// Keys one warp sums, for a query that sees up to `span` keys: a whole
/// window, and no more than 1024 of a longer context.
fn keyChunk(comptime span: u32) u32 {
    return @min(span, 1024);
}

/// Chunks of keys of a query that sees up to `span` keys.
fn keyChunks(comptime span: u32) u32 {
    return (span + keyChunk(span) - 1) / keyChunk(span);
}

/// Blocks of `max_block` ages of a query that sees up to `span` keys.
fn keyBlocks(comptime span: u32) u32 {
    return (span + max_block - 1) / max_block;
}

/// The operations of an Inkling layer visit with configuration `cfg`.
pub fn Ops(comptime cfg: family.LayerConfig) type {
    const dims = cfg.dims;
    return struct {
        const width = dims.d_model;
        const head_dim = dims.head_dim;
        const q_width = dims.n_head * head_dim;
        const kv_width = dims.n_kv_head * head_dim;
        const rel_width = dims.n_head * dims.rel_dim;
        const heads_per_kv = dims.n_head / dims.n_kv_head;
        const global = cfg.attn == .global;
        /// Distances the relative bias is defined for; beyond it a key only
        /// gets minus the sink.
        const extent = switch (cfg.attn) {
            .window => |window| window,
            .global => |full| full.rel_extent,
        };
        /// Keys a query can see at most.
        const span = switch (cfg.attn) {
            .window => |window| window,
            .global => |full| full.max_ctx,
        };
        const lags = dims.conv_taps - 1;
        /// Cells of a channel's ring of past inputs.
        const conv_cells = desc.shiftCells(lags, cfg.max_rows);
        /// Distinct attention inputs. A plain window layer feeds Q, K and V
        /// from one vector; global layers and controlled ones from three.
        const inputs = if (global or cfg.control) 3 else 1;
        /// Which input K and V read.
        const k_input = if (inputs == 3) 1 else 0;
        const v_input = if (inputs == 3) 2 else 0;
        /// Queries of the attention depth mix: one on window layers (shared
        /// by Q, K and V), three on global ones.
        const mixes = if (global) 3 else 1;
        /// Entries of the stack the FFN mixes, after a stream start pushed one.
        const ffn_depth = cfg.depth_before + @intFromBool(cfg.starts_stream);

        const inv_sqrt_width: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        /// The reference divides by sqrt(taps + 1), or sqrt(2 taps + 1) when
        /// the convolution also has input-dependent taps.
        const conv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dims.conv_taps + 1)));
        const dyn_conv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(2 * dims.conv_taps + 1)));

        /// Channel offsets of the four short convolutions in the conv state,
        /// in the reference's order.
        const conv_k = 0;
        const conv_v = kv_width;
        const conv_attn = 2 * kv_width;
        const conv_ffn = 2 * kv_width + width;

        const experts = moe.Experts(dims);

        /// The operations, in order.
        pub const list: []const desc.Phase =
            (if (cfg.control) messages else no_phases) ++
            attn_inputs ++
            attn_quantised ++
            attention ++
            attention_tail ++
            after_attention;

        /// Level 1. The small operations go in sequences (`desc.pack`); on a
        /// controlled layer the inputs of attention are computed by levels
        /// (`controlled_inputs`) instead of one operation after the other.
        pub const fused: []const desc.Phase = desc.pack((if (cfg.control) controlled_inputs else attn_inputs ++ attn_quantised) ++
            attention_fused ++
            to_experts ++
            [_]desc.Phase{
                experts.gate_up_warp,
                // A grid of its own for the activation, and its operand apart:
                // one thread doing both for a sub-block of 16 runs sixteen
                // times two tanh and a sigmoid in a row (11 us, against 2.3
                // and 2.4 us for the two kernels; nsys, 2026-11-23).
                alone(each("ffn_moe_situ", dims.top_k * dims.d_ff, null, situ)),
                experts.quantise_hidden,
                experts.down_warp,
            } ++
            // With several rows per step, a row's convolution reads the
            // experts' sum of the rows before it: a stage of its own makes
            // those sums, and the barrier behind it shows them to every row.
            (if (cfg.max_rows > 1)
                [_]desc.Phase{ each("ffn_sum", width, null, expertsSum), each("ffn_tail", width, null, layerEnd) }
            else
                [_]desc.Phase{each("ffn_tail", width, null, layerTail)}));

        const after_attention: []const desc.Phase =
            mix("ffn", ffn_depth, "ffn_inp", 0, "ffn_res_query", 1, "ffn_in") ++
            (if (cfg.control) control("ffn", "ffn", 3, "ffn_in", 0, "ffn_ctl", 0) else no_phases) ++
            norm("ffn", if (cfg.control) "ffn_ctl" else "ffn_in", 0, "ffn_normed", 0, "ffn_norm", "moe_x", 0) ++
            feed_forward;

        const no_phases: []const desc.Phase = &.{};

        /// The inputs of attention: the depth mix (when the layer has one),
        /// the loop controllers (on later passes), then one weighted norm per
        /// distinct input.
        const attn_inputs: []const desc.Phase = blk: {
            var phases: []const desc.Phase = &.{};
            if (cfg.res_mix) phases = phases ++ mix("attn", cfg.depth_before, "cur", 0, "attn_res_query", mixes, "attn_in");
            for (0..inputs) |which| {
                const mixed: []const u8 = if (cfg.res_mix) "attn_in" else "cur";
                const mixed_entry = if (cfg.res_mix and mixes == 3) which else 0;
                if (cfg.control) phases = phases ++ control("attn_" ++ target_names[which], target_names[which], which, mixed, mixed_entry, "attn_ctl", which);
                const source: []const u8 = if (cfg.control) "attn_ctl" else mixed;
                const source_entry = if (cfg.control) which else mixed_entry;
                const weight: []const u8 = if (global) "attn_" ++ target_names[which] ++ "_inp_norm" else "attn_norm";
                phases = phases ++ norm("attn_" ++ target_names[which], source, source_entry, "attn_normed", which, weight, "attn_x", which);
            }
            break :blk phases;
        };

        /// The four controlled inputs, in the reference's order.
        const target_names = [_][]const u8{ "q", "k", "v", "ffn" };

        // ---- depth mix -----------------------------------------------------

        /// The registers a mix works in. The messages of a controlled layer
        /// and its attention mix do not depend on each other: each has its
        /// own, so that they can be computed side by side.
        const MixRegs = struct { scale: []const u8, states: []const u8, score: []const u8, weights: []const u8 };
        const mix_regs: MixRegs = .{ .scale = "mix_scale", .states = "mix_states", .score = "mix_score", .weights = "mix_w" };
        const msg_regs: MixRegs = .{ .scale = "msg_scale", .states = "msg_states", .score = "msg_score", .weights = "msg_w" };

        /// The weights of a mix: softmax of the scores of its `states` states.
        inline fn mixSoftmax(comptime states: u32, logits: anytype) [states]f32 {
            var most: f32 = -std.math.inf(f32);
            inline for (0..states) |idx| most = @max(most, logits[idx]);
            var terms: [states]f32 = undefined;
            var sum: f32 = 0;
            inline for (0..states) |idx| {
                terms[idx] = mathx.exp(logits[idx] - most);
                sum += terms[idx];
            }
            inline for (&terms) |*term| term.* = term.* / sum;
            return terms;
        }

        /// Mixes the first `depth` entries of the stack and entry
        /// `last_entry` of register `last` with each of the `queries` learned
        /// queries of tensor `query`, into the entries of register `out`.
        /// Each state is RMS-normalised (no weight); the weights are a
        /// softmax of the states' scores against a query.
        fn mix(comptime prefix: []const u8, comptime depth: u32, comptime last: []const u8, comptime last_entry: u32, comptime query: []const u8, comptime queries: u32, comptime out: []const u8) []const desc.Phase {
            const states = depth + 1;
            const impl = struct {
                inline fn state(b: anytype, token: u32, idx: u32) @TypeOf(b.reg(last, token)) {
                    return if (idx < depth) b.regEntry("depth", token, idx) else b.regEntry(last, token, last_entry);
                }
                fn squares(b: anytype, token: u32, idx: u32, member: u32) f32 {
                    return squaresPart(state(b, token, idx), width, member);
                }
                fn scale(b: anytype, token: u32, idx: u32, total: f32) void {
                    b.reg("mix_scale", token)[idx] = rmsScale(total, width, 1e-6);
                }
                fn normalise(b: anytype, token: u32, item: u32) void {
                    const idx = item / width;
                    b.regEntry("mix_states", token, idx)[item % width] = state(b, token, idx)[item % width] * b.reg("mix_scale", token)[idx];
                }
                fn combine(b: anytype, token: u32, item: u32) void {
                    const which = item / width;
                    var acc: f32 = 0;
                    inline for (0..states) |idx| acc = @mulAdd(f32, b.reg("mix_w", token)[which * states + idx], b.regEntry("mix_states", token, idx)[item % width], acc);
                    b.regEntry(out, token, which)[item % width] = acc;
                }
            };
            const states_phases: []const desc.Phase = &.{
                byWarp(prefix ++ "_mix_scale", states, null, impl.squares, impl.scale),
                each(prefix ++ "_mix_states", states * width, null, impl.normalise),
            };
            const combine_phase: []const desc.Phase = &.{
                each(prefix ++ "_mix", queries * width, null, impl.combine),
            };
            return states_phases ++ mixWeights(prefix ++ "_mix", states, query, queries, mix_regs) ++ combine_phase;
        }

        /// The weights of a mix: the score of each of the first `states`
        /// entries of `mix_states` against each of the `queries` learned
        /// queries of tensor `query`, scaled by 1 / sqrt(width), then a
        /// softmax over the states of each query.
        fn mixWeights(comptime prefix: []const u8, comptime states: u32, comptime query: []const u8, comptime queries: u32, comptime regs: MixRegs) []const desc.Phase {
            const impl = struct {
                fn part(b: anytype, token: u32, item: u32, member: u32) f32 {
                    return floatRowPart(b.regEntry(regs.states, token, item % states), b.tensor(query) + (item / states) * width, width, member);
                }
                fn store(b: anytype, token: u32, item: u32, total: f32) void {
                    b.reg(regs.score, token)[item] = total * inv_sqrt_width;
                }
                fn weights(b: anytype, token: u32, which: u32) void {
                    const terms = mixSoftmax(states, b.reg(regs.score, token) + which * states);
                    inline for (0..states) |idx| b.reg(regs.weights, token)[which * states + idx] = terms[idx];
                }
            };
            return &.{
                byWarp(prefix ++ "_scores", queries * states, null, impl.part, impl.store),
                each(prefix ++ "_weights", queries, null, impl.weights),
            };
        }

        // ---- loop messages and controllers ---------------------------------

        /// The four messages of a later pass: mixes of the previous pass's
        /// mid-core state and of its output (register `bank`), one per
        /// controlled input, with this layer's message queries.
        const messages: []const desc.Phase = blk: {
            const states_phases: []const desc.Phase = &.{
                byWarp("loop_msg_scale", 2, null, msgSquares, msgScale),
                each("loop_msg_states", 2 * width, null, msgStates),
            };
            const combine_phase: []const desc.Phase = &.{
                each("loop_msg", 4 * width, null, msgCombine),
            };
            break :blk states_phases ++ mixWeights("loop_msg", 2, "loop_msg_query", 4, msg_regs) ++ combine_phase;
        };

        fn msgSquares(b: anytype, token: u32, idx: u32, member: u32) f32 {
            return squaresPart(b.regEntry("bank", token, idx), width, member);
        }

        fn msgScale(b: anytype, token: u32, idx: u32, total: f32) void {
            b.reg("msg_scale", token)[idx] = rmsScale(total, width, 1e-6);
        }

        fn msgStates(b: anytype, token: u32, item: u32) void {
            const idx = item / width;
            b.regEntry("msg_states", token, idx)[item % width] = b.regEntry("bank", token, idx)[item % width] * b.reg("msg_scale", token)[idx];
        }

        fn msgCombine(b: anytype, token: u32, item: u32) void {
            const which = item / width;
            var acc: f32 = 0;
            inline for (0..2) |idx| acc = @mulAdd(f32, b.reg("msg_w", token)[which * 2 + idx], b.regEntry("msg_states", token, idx)[item % width], acc);
            b.regEntry("msg", token, which)[item % width] = acc;
        }

        /// One loop controller: blends message `which` into an input.
        /// `out = input - forget * input + gain * message`, where gain and
        /// forget are tanh of two projections of a low-rank gate computed from
        /// the RMS-normalised input and message.
        fn control(comptime prefix: []const u8, comptime target: []const u8, comptime which: u32, comptime source: []const u8, comptime source_entry: u32, comptime out: []const u8, comptime out_entry: u32) []const desc.Phase {
            const tensor = "loop_" ++ target ++ "_ctrl_";
            const impl = struct {
                inline fn half(b: anytype, token: u32, idx: u32) @TypeOf(b.reg(source, token)) {
                    return if (idx == 0) b.regEntry(source, token, source_entry) else b.regEntry("msg", token, which);
                }
                fn squares(b: anytype, token: u32, idx: u32, member: u32) f32 {
                    return squaresPart(half(b, token, idx), width, member);
                }
                fn scales(b: anytype, token: u32, idx: u32, total: f32) void {
                    b.regEntry("ctrl_scale", token, which)[idx] = rmsScale(total, width, 1e-6);
                }
                fn concat(b: anytype, token: u32, item: u32) void {
                    b.regEntry("ctrl_cat", token, which)[item] = half(b, token, item / width)[item % width] * b.regEntry("ctrl_scale", token, which)[item / width];
                }
                fn gatePart(b: anytype, token: u32, idx: u32, member: u32) f32 {
                    return floatRowPart(b.tensor(tensor ++ "down") + idx * 2 * width, b.regEntry("ctrl_cat", token, which), 2 * width, member);
                }
                fn gate(b: anytype, token: u32, idx: u32, total: f32) void {
                    b.regEntry("ctrl_gate", token, which)[idx] = total;
                }
                fn gain(b: anytype, token: u32, idx: u32) void {
                    b.regEntry("ctrl_gain", token, which)[idx] = mathx.tanh(quant.float.dotRowFixedWide(b.tensor(tensor ++ "gain") + idx * dims.ctrl_rank, b.regEntry("ctrl_gate", token, which), dims.ctrl_rank));
                }
                fn forget(b: anytype, token: u32, idx: u32) void {
                    b.regEntry("ctrl_forget", token, which)[idx] = mathx.tanh(quant.float.dotRowFixedWide(b.tensor(tensor ++ "forget") + idx * dims.ctrl_rank, b.regEntry("ctrl_gate", token, which), dims.ctrl_rank));
                }
                fn apply(b: anytype, token: u32, idx: u32) void {
                    const input = b.regEntry(source, token, source_entry)[idx];
                    const kept = input - b.regEntry("ctrl_forget", token, which)[idx] * input;
                    b.regEntry(out, token, out_entry)[idx] = kept + b.regEntry("ctrl_gain", token, which)[idx] * b.regEntry("msg", token, which)[idx];
                }
            };
            return &.{
                byWarp(prefix ++ "_ctrl_scales", 2, null, impl.squares, impl.scales),
                each(prefix ++ "_ctrl_concat", 2 * width, null, impl.concat),
                byWarp(prefix ++ "_ctrl_gate", dims.ctrl_rank, null, impl.gatePart, impl.gate),
                each(prefix ++ "_ctrl_gain", width, null, impl.gain),
                each(prefix ++ "_ctrl_forget", width, null, impl.forget),
                each(prefix ++ "_ctrl", width, null, impl.apply),
            };
        }

        // ---- fused: the inputs of attention on a controlled layer ----------
        //
        // The messages, the attention mix, the three controllers, the three
        // norms and the three quantised operands are 37 operations in a row
        // at level 0. Most of them do not wait for one another: here they are
        // eight levels, each a phase. The messages and the mix go side by
        // side, so do the three controllers, and an element-wise operation
        // is recomputed by whoever needs it instead of being stored by one
        // kernel and read back by the next. Every value comes out of the
        // same operations in the same order as at level 0, so the bits are
        // the same; a kernel costs about 1.8 us before it computes anything
        // (nsys, 2026-11-23), which is what the levels save.

        /// Controllers of the attention inputs: Q, K and V.
        const ctl_count = 3;
        /// States of the attention mix, none on a layer without one.
        const in_states = if (cfg.res_mix) cfg.depth_before + 1 else 0;
        const row_share = width / quant.float.row_lanes;
        /// Warps whose lanes are the sub-blocks of a 16-bit operand.
        const x_warps = (width / quant.act.sub_elems + quant.float.row_lanes - 1) / quant.float.row_lanes;
        const gate_share = 2 * width / quant.float.row_lanes;

        /// State `idx` of the attention mix: the stack, then the stream.
        inline fn inState(b: anytype, token: u32, idx: u32) @TypeOf(b.reg("cur", token)) {
            return if (idx < cfg.depth_before) b.regEntry("depth", token, idx) else b.reg("cur", token);
        }

        /// What controller `ctl` blends its message into: an attention input
        /// for the first three, the input of the FFN for the fourth.
        inline fn ctlSource(b: anytype, token: u32, ctl: u32) @TypeOf(b.reg("cur", token)) {
            if (ctl == ctl_count) return b.reg("ffn_in", token);
            return if (cfg.res_mix) b.regEntry("attn_in", token, if (mixes == 3) ctl else 0) else b.reg("cur", token);
        }

        /// Level 1: the RMS scales of the two banked states and of the mix states.
        fn inScalesPart(b: anytype, token: u32, row: u32, member: u32) f32 {
            return squaresPart(if (row < 2) b.regEntry("bank", token, row) else inState(b, token, row - 2), width, member);
        }

        fn inScalesStore(b: anytype, token: u32, row: u32, total: f32) void {
            const scale = rmsScale(total, width, 1e-6);
            if (row < 2) b.reg("msg_scale", token)[row] = scale else b.reg("mix_scale", token)[row - 2] = scale;
        }

        /// Level 2: the scores of the normalised states against the message
        /// queries (items 0 to 7) and the mix queries.
        fn inScoresPart(b: anytype, token: u32, item: u32, member: u32) f32 {
            const first = member * row_share;
            if (item < 8) {
                const state = item % 2;
                return quant.float.sharePartScaled(b.regEntry("bank", token, state) + first, b.reg("msg_scale", token)[state], b.tensor("loop_msg_query") + (item / 2) * width + first, row_share);
            }
            if (!cfg.res_mix) unreachable;
            const state = (item - 8) % in_states;
            return quant.float.sharePartScaled(inState(b, token, state) + first, b.reg("mix_scale", token)[state], b.tensor("attn_res_query") + ((item - 8) / in_states) * width + first, row_share);
        }

        fn inScoresStore(b: anytype, token: u32, item: u32, total: f32) void {
            if (item < 8) b.reg("msg_score", token)[item] = total * inv_sqrt_width else b.reg("mix_score", token)[item - 8] = total * inv_sqrt_width;
        }

        /// Level 3: the four messages, then the mixed inputs. Each thread
        /// works the weights out again: a softmax over two to six scores.
        fn inCombine(b: anytype, token: u32, item: u32) void {
            const idx = item % width;
            if (item < 4 * width) {
                const which = item / width;
                const weights = mixSoftmax(2, b.reg("msg_score", token) + which * 2);
                var acc: f32 = 0;
                inline for (0..2) |state| acc = @mulAdd(f32, weights[state], b.regEntry("bank", token, state)[idx] * b.reg("msg_scale", token)[state], acc);
                b.regEntry("msg", token, which)[idx] = acc;
            } else if (cfg.res_mix) {
                const which = item / width - 4;
                const weights = mixSoftmax(in_states, b.reg("mix_score", token) + which * in_states);
                var acc: f32 = 0;
                inline for (0..in_states) |state| acc = @mulAdd(f32, weights[state], inState(b, token, state)[idx] * b.reg("mix_scale", token)[state], acc);
                b.regEntry("attn_in", token, which)[idx] = acc;
            }
        }

        /// Level 4: per controller, the RMS scales of its input and of its message.
        fn inCtlScalesPart(b: anytype, token: u32, row: u32, member: u32) f32 {
            return squaresPart(if (row % 2 == 0) ctlSource(b, token, row / 2) else b.regEntry("msg", token, row / 2), width, member);
        }

        fn inCtlScalesStore(b: anytype, token: u32, row: u32, total: f32) void {
            b.regEntry("ctrl_scale", token, row / 2)[row % 2] = rmsScale(total, width, 1e-6);
        }

        /// Level 5: the low-rank gates. A lane's share of the concatenated
        /// operand lies in one half (16 lanes each): the input or the message.
        fn inGatesPart(b: anytype, token: u32, row: u32, member: u32) f32 {
            comptime std.debug.assert(width % gate_share == 0);
            const ctl = row / dims.ctrl_rank;
            const first = member * gate_share;
            const half = first / width;
            const operand = (if (half == 0) ctlSource(b, token, ctl) else b.regEntry("msg", token, ctl)) + (first - half * width);
            const down = switch (ctl) {
                inline 0...ctl_count => |which| b.tensor("loop_" ++ target_names[which] ++ "_ctrl_down"),
                else => unreachable,
            };
            return quant.float.sharePartScaled(operand, b.regEntry("ctrl_scale", token, ctl)[half], down + (row % dims.ctrl_rank) * 2 * width + first, gate_share);
        }

        fn inGatesStore(b: anytype, token: u32, row: u32, total: f32) void {
            b.regEntry("ctrl_gate", token, row / dims.ctrl_rank)[row % dims.ctrl_rank] = total;
        }

        /// Level 6: gain, forget and the blend, per element.
        fn inBlend(b: anytype, token: u32, item: u32) void {
            const ctl = item / width;
            const idx = item % width;
            const gate = b.regEntry("ctrl_gate", token, ctl);
            switch (ctl) {
                inline 0...ctl_count => |which| {
                    const tensor = "loop_" ++ target_names[which] ++ "_ctrl_";
                    const gain = mathx.tanh(quant.float.dotRowFixedWide(b.tensor(tensor ++ "gain") + idx * dims.ctrl_rank, gate, dims.ctrl_rank));
                    const forget = mathx.tanh(quant.float.dotRowFixedWide(b.tensor(tensor ++ "forget") + idx * dims.ctrl_rank, gate, dims.ctrl_rank));
                    const input = ctlSource(b, token, ctl)[idx];
                    const kept = input - forget * input;
                    const out = if (which == ctl_count) b.reg("ffn_ctl", token) else b.regEntry("attn_ctl", token, which);
                    out[idx] = kept + gain * b.regEntry("msg", token, ctl)[idx];
                },
                else => unreachable,
            }
        }

        /// Level 7: the scale of each controlled input's norm.
        fn inNormPart(b: anytype, token: u32, ctl: u32, member: u32) f32 {
            return squaresPart(b.regEntry("attn_ctl", token, ctl), width, member);
        }

        fn inNormStore(b: anytype, token: u32, ctl: u32, total: f32) void {
            b.reg("norm_scale", token)[ctl] = rmsScale(total, width, dims.norm_eps);
        }

        /// Levels 7 and 8 in one: every warp with sub-blocks to make works out
        /// the scale of their controller's norm itself.
        fn inXPart(b: anytype, token: u32, item: u32, member: u32) f32 {
            return inNormPart(b, token, item / x_warps, member);
        }

        fn inXStore(b: anytype, token: u32, item: u32, total: f32) void {
            if (item % x_warps == 0) inNormStore(b, token, item / x_warps, total);
        }

        fn inXAfter(b: anytype, token: u32, item: u32, member: u32, total: f32) void {
            const subs = width / quant.act.sub_elems;
            const sub = (item % x_warps) * quant.float.row_lanes + member;
            if (sub < subs) inOperand(b, token, (item / x_warps) * subs + sub, rmsScale(total, width, dims.norm_eps));
        }

        /// Level 8: the weighted norm and the 16-bit operand, one sub-block
        /// of 16 elements per thread. The unweighted norm, which only the
        /// reference dumps name, is not stored.
        fn inOperand(b: anytype, token: u32, item: u32, scale: f32) void {
            const sub_elems = quant.act.sub_elems;
            const subs = width / sub_elems;
            const ctl = item / subs;
            const sub = item % subs;
            const source = b.regEntry("attn_ctl", token, ctl) + sub * sub_elems;
            const out = b.regEntry("attn_x", token, ctl) + sub * sub_elems;
            switch (ctl) {
                inline 0...ctl_count - 1 => |which| {
                    const weight = b.tensor(if (global) "attn_" ++ target_names[which] ++ "_inp_norm" else "attn_norm") + sub * sub_elems;
                    inline for (0..sub_elems) |idx| out[idx] = (source[idx] * scale) * weight[idx];
                },
                else => unreachable,
            }
            quant.act.quantizeSub(
                quant.rows.act_order,
                out,
                entryAs(u32, b, attn_operand.words, token, ctl) + sub * quant.act.words,
                &b.regEntry(attn_operand.scales, token, ctl)[sub],
                &entryAs(i32, b, attn_operand.sums, token, ctl)[sub],
            );
        }

        const controlled_inputs: []const desc.Phase = &.{
            byWarp("loop_in_scales", 2 + in_states, null, inScalesPart, inScalesStore),
            byWarp("loop_in_scores", 8 + (if (cfg.res_mix) mixes * in_states else 0), null, inScoresPart, inScoresStore),
            each("loop_in_mix", (4 + (if (cfg.res_mix) mixes else 0)) * width, null, inCombine),
            byWarp("loop_in_ctrl_scales", 2 * ctl_count, null, inCtlScalesPart, inCtlScalesStore),
            alone(byWarp("loop_in_ctrl_gates", ctl_count * dims.ctrl_rank, null, inGatesPart, inGatesStore)),
            alone(each("loop_in_ctrl", ctl_count * width, null, inBlend)),
            byWarpThen("loop_in_x", ctl_count * x_warps, null, inXPart, inXStore, inXAfter),
        };

        // ---- fused: attention ----------------------------------------------
        //
        // Between the five dense projections and the scores, level 0 has 15
        // operations (18 on a global layer); here three levels. The sums
        // that need nothing but the projections go side by side (the sink,
        // the squares of Q and R scaled on the way, the taps of global
        // layers); then K and V, whose lanes run the short convolution of
        // their own elements before squaring them; then everything
        // element-wise at once: Q, the K and V cells of the cache, the bias
        // table with the relative query worked out on the way. After the
        // scores, the weights of the keys are computed by the lanes that add
        // them, and the gate is applied by the thread that adds the values.

        const head_share = head_dim / quant.float.row_lanes;

        fn attnScalesPart(b: anytype, token: u32, row: u32, member: u32) f32 {
            const heads = dims.n_head;
            if (row < heads) return sink_op.part.?({}, b, token * heads + row, member);
            if (row < 2 * heads) {
                const first = (row - heads) * head_dim + member * head_share;
                return quant.float.shareSquaresOfProduct(b.reg("q_raw", token) + first, b.tensor("attn_q_clip") + first, head_share);
            }
            if (row < 3 * heads) {
                const base = (row - 2 * heads) * dims.rel_dim;
                var acc: f32 = 0;
                var idx = member * dims.rel_dim / quant.float.row_lanes;
                const end = (member + 1) * dims.rel_dim / quant.float.row_lanes;
                while (idx < end) : (idx += 1) {
                    const value = b.reg("r_raw", token)[base + idx] * b.tensor("attn_rel_clip")[base + idx];
                    acc = @mulAdd(f32, value, value, acc);
                }
                return acc;
            }
            if (global) {
                const dyn = row - 3 * heads;
                return if (dyn < dyn_rows) k_dyn_op.part.?({}, b, token * dyn_rows + dyn, member) else v_dyn_op.part.?({}, b, token * dyn_rows + dyn - dyn_rows, member);
            } else unreachable;
        }

        fn attnScalesStore(b: anytype, token: u32, row: u32, total: f32) void {
            const heads = dims.n_head;
            if (row < heads) {
                b.reg("sink", token)[row] = total;
            } else if (row < 2 * heads) {
                b.reg("q_factor", token)[row - heads] = clipFactor(total, dims.qk_clip);
            } else if (row < 3 * heads) {
                b.reg("r_factor", token)[row - 2 * heads] = clipFactor(total, dims.relative_clip);
            } else if (global) {
                const dyn = row - 3 * heads;
                if (dyn < dyn_rows) b.reg("k_dyn", token)[dyn] = total else b.reg("v_dyn", token)[dyn - dyn_rows] = total;
            }
        }

        /// K heads then V heads: each lane convolves its four elements, which
        /// writes them and the convolution state, and adds their squares.
        fn kvScalesPart(b: anytype, token: u32, row: u32, member: u32) f32 {
            const is_value = row >= dims.n_kv_head;
            const first = (if (is_value) row - dims.n_kv_head else row) * head_dim + member * head_share;
            var acc: f32 = 0;
            inline for (0..head_share) |offset| {
                const idx = first + @as(u32, offset);
                const value = if (is_value)
                    convChannel("attn_v_conv", conv_v, "v_raw", "v_conv", if (global) "v_dyn" else null, b, token, idx)
                else
                    convChannel("attn_k_conv", conv_k, "k_raw", "k_conv", if (global) "k_dyn" else null, b, token, idx);
                acc = @mulAdd(f32, value, value, acc);
            }
            return acc;
        }

        fn kvScalesStore(b: anytype, token: u32, row: u32, total: f32) void {
            if (row < dims.n_kv_head) {
                b.reg("k_factor", token)[row] = clipFactor(total, dims.qk_clip);
            } else {
                b.reg("v_scale", token)[row - dims.n_kv_head] = rmsScale(total, head_dim, dims.norm_eps);
            }
        }

        /// Q, the K and V of the cache cell, the bias table.
        fn attnOutputs(b: anytype, token: u32, item: u32) void {
            const pos = b.step().pos + token;
            if (item < q_width) {
                var value = (b.reg("q_raw", token)[item] * b.tensor("attn_q_clip")[item]) * b.reg("q_factor", token)[item / head_dim];
                if (global) value *= tauOf(b, token);
                b.reg("Qcur", token)[item] = value;
            } else if (item < q_width + kv_width) {
                const idx = item - q_width;
                keys(b, pos)[idx] = @floatCast(b.reg("k_conv", token)[idx] * b.reg("k_factor", token)[idx / head_dim]);
            } else if (item < q_width + 2 * kv_width) {
                const idx = item - q_width - kv_width;
                values(b, pos)[idx] = @floatCast(b.reg("v_conv", token)[idx] * b.reg("v_scale", token)[idx / head_dim]);
            } else {
                const entry = item - q_width - 2 * kv_width;
                const distance = entry / dims.n_head;
                const head = entry % dims.n_head;
                var acc: f32 = 0;
                if (distance < extent) {
                    const bias = b.tensor("attn_rel_bias") + distance * dims.rel_dim;
                    const raw = b.reg("r_raw", token) + head * dims.rel_dim;
                    const clip = b.tensor("attn_rel_clip") + head * dims.rel_dim;
                    const factor = b.reg("r_factor", token)[head];
                    inline for (0..dims.rel_dim) |idx| {
                        var query = (raw[idx] * clip[idx]) * factor;
                        if (global) query *= tauOf(b, token);
                        acc = @mulAdd(f32, bias[idx], query, acc);
                    }
                }
                b.reg("rel_table", token)[entry] = acc - b.reg("sink", token)[head];
            }
        }

        /// What a lane adds to the sum of the weights of one chunk of a head,
        /// working each weight out and leaving it for the values.
        fn weighPart(b: anytype, token: u32, item: u32, member: u32) f32 {
            const head = item / key_chunks;
            const ages = laneAges(item % key_chunks, member, visibleAt(b.step().pos + token));
            const scores = b.reg("attn_score", token) + head * span;
            const row = b.reg("attn_w", token) + head * span;
            const most = b.reg("attn_stat", token)[2 * head];
            var acc: f32 = 0;
            if (comptime key_share % 4 != 0) {
                var age = ages.first;
                while (age < ages.end) : (age += 1) {
                    const term = mathx.exp(scores[age] - most);
                    row[age] = term;
                    acc += term;
                }
                return acc;
            }
            // The lane's scores all requested before the first exponential.
            // Walked one by one, each of the 32 was a trip to memory the
            // lane waited for: 6.6 us for this phase (architecture.md
            // section 33). Those past the visible keys are loaded too, the
            // row has them, and not used.
            var held: [key_share / 4]@Vector(4, f32) = undefined;
            inline for (&held, 0..) |*four, index| four.* = quant.float.laneQuad(f32, scores + ages.first, index);
            quant.float.loadsIssued();
            inline for (0..key_share) |offset| {
                const age = ages.first + offset;
                if (age < ages.end) {
                    const term = mathx.exp(held[offset / 4][offset % 4] - most);
                    row[age] = term;
                    acc += term;
                }
            }
            return acc;
        }

        fn valuesGated(b: anytype, token: u32, idx: u32) void {
            b.reg("attn_gated", token)[idx] = valueAt(b, token, idx) * mathx.sigmoid(b.reg("gate_logit", token)[idx]);
        }

        const attention_fused: []const desc.Phase = blk: {
            var phases: []const desc.Phase = &.{
                gemvSet("attn_dense", &.{
                    .{ .field = "attn_q", .rows = q_width, .entry = 0, .out = "q_raw" },
                    .{ .field = "attn_k", .rows = kv_width, .entry = k_input, .out = "k_raw" },
                    .{ .field = "attn_v", .rows = kv_width, .entry = v_input, .out = "v_raw" },
                    .{ .field = "attn_rel", .rows = rel_width, .entry = 0, .out = "r_raw" },
                    .{ .field = "attn_gate", .rows = q_width, .entry = 0, .out = "gate_logit" },
                }, width, attn_operand, cfg.max_rows),
                byWarp("attn_scales", 3 * dims.n_head + (if (global) 2 * dyn_rows else 0), null, attnScalesPart, attnScalesStore),
                byWarp("attn_kv_scales", 2 * dims.n_kv_head, null, kvScalesPart, kvScalesStore),
                // Thirty thousand items of up to 48 loads: a grid of its own
                // rather than eleven rounds of the sequence grid.
                alone(each("attn_outputs", q_width + 2 * kv_width + (extent + 1) * dims.n_head, null, attnOutputs)),
                // One query head per KV head has nothing to share: the definition's warps.
                if (heads_per_kv == 1)
                    alone(byWarp("attn_scores", dims.n_head * span, null, scorePart, scoreStore))
                else
                    alone(byWarpSums("attn_scores", dims.n_kv_head * span, heads_per_kv, scoreParts, scoreStores)),
                each("attn_block_max", dims.n_head * key_blocks, null, blockMax),
                each("attn_max", dims.n_head, null, scoreMax),
            };
            phases = phases ++ if (key_chunks == 1) [_]desc.Phase{
                byWarp("attn_weigh", dims.n_head, null, weighPart, termsStore),
            } else [_]desc.Phase{
                byWarp("attn_weigh", dims.n_head * key_chunks, null, weighPart, termsStore),
                each("attn_sum", dims.n_head, null, termsTotal),
            };
            phases = phases ++ [_]desc.Phase{
                alone(each("attn_value_parts", key_chunks * dims.n_kv_head * quant.float.row_lanes * head_dim, null, valueParts)),
                each("attn_gated", q_width, null, valuesGated),
                quantise("attn_gated_quantised", "attn_gated", 0, q_width, gated_operand, 0),
                gemv("attn_proj", "attn_output", width, q_width, gated_operand, 0, "attn_proj", cfg.max_rows),
            };
            break :blk phases;
        };

        // ---- fused: from the attention output to the end of the layer ------
        //
        // Same treatment as `controlled_inputs`, on every layer: the short
        // convolution and the residual in one pass, the FFN mix with its
        // states normalised on the way, the fourth controller where there is
        // one, the norm and the 16-bit operand per sub-block, the router's
        // probabilities stored with its logits; then, after the expert
        // products, the whole tail of the layer done by one thread per element.

        /// States of the FFN mix.
        const ffn_states = ffn_depth + 1;

        inline fn ffnState(b: anytype, token: u32, idx: u32) @TypeOf(b.reg("cur", token)) {
            return if (idx < ffn_depth) b.regEntry("depth", token, idx) else b.reg("ffn_inp", token);
        }

        /// The short convolution after attention, then the input of the FFN.
        fn outResidual(b: anytype, token: u32, idx: u32) void {
            _ = convChannel("attn_post_conv", conv_attn, "attn_proj", "attn_out", null, b, token, idx);
            ffnInput(b, token, idx);
        }

        fn ffnScalesPart(b: anytype, token: u32, state: u32, member: u32) f32 {
            return squaresPart(ffnState(b, token, state), width, member);
        }

        fn ffnScalesStore(b: anytype, token: u32, state: u32, total: f32) void {
            b.reg("mix_scale", token)[state] = rmsScale(total, width, 1e-6);
        }

        fn ffnScoresPart(b: anytype, token: u32, state: u32, member: u32) f32 {
            const first = member * row_share;
            return quant.float.sharePartScaled(ffnState(b, token, state) + first, b.reg("mix_scale", token)[state], b.tensor("ffn_res_query") + first, row_share);
        }

        fn ffnScoresStore(b: anytype, token: u32, state: u32, total: f32) void {
            b.reg("mix_score", token)[state] = total * inv_sqrt_width;
        }

        fn ffnCombine(b: anytype, token: u32, idx: u32) void {
            const weights = mixSoftmax(ffn_states, b.reg("mix_score", token));
            var acc: f32 = 0;
            inline for (0..ffn_states) |state| acc = @mulAdd(f32, weights[state], ffnState(b, token, state)[idx] * b.reg("mix_scale", token)[state], acc);
            b.reg("ffn_in", token)[idx] = acc;
        }

        // The fourth controller: rows and items of `ctl_count` in the
        // functions of the first three.
        fn ffnCtlScalesPart(b: anytype, token: u32, row: u32, member: u32) f32 {
            return inCtlScalesPart(b, token, 2 * ctl_count + row, member);
        }

        fn ffnCtlScalesStore(b: anytype, token: u32, row: u32, total: f32) void {
            inCtlScalesStore(b, token, 2 * ctl_count + row, total);
        }

        fn ffnGatePart(b: anytype, token: u32, row: u32, member: u32) f32 {
            return inGatesPart(b, token, ctl_count * dims.ctrl_rank + row, member);
        }

        fn ffnGateStore(b: anytype, token: u32, row: u32, total: f32) void {
            inGatesStore(b, token, ctl_count * dims.ctrl_rank + row, total);
        }

        fn ffnBlend(b: anytype, token: u32, idx: u32) void {
            inBlend(b, token, ctl_count * width + idx);
        }

        /// What the FFN norm takes.
        inline fn ffnNormSource(b: anytype, token: u32) @TypeOf(b.reg("cur", token)) {
            return b.reg(if (cfg.control) "ffn_ctl" else "ffn_in", token);
        }

        fn ffnNormPart(b: anytype, token: u32, _: u32, member: u32) f32 {
            return squaresPart(ffnNormSource(b, token), width, member);
        }

        fn ffnNormStore(b: anytype, token: u32, _: u32, total: f32) void {
            b.reg("norm_scale", token)[0] = rmsScale(total, width, dims.norm_eps);
        }

        /// The input of the experts and its 16-bit operand, a sub-block of 16
        /// elements per thread.
        fn ffnOperand(b: anytype, token: u32, sub: u32, scale: f32) void {
            const sub_elems = quant.act.sub_elems;
            const source = ffnNormSource(b, token) + sub * sub_elems;
            const weight = b.tensor("ffn_norm") + sub * sub_elems;
            const out = b.reg("moe_x", token) + sub * sub_elems;
            inline for (0..sub_elems) |idx| out[idx] = (source[idx] * scale) * weight[idx];
            experts.quantise_x.run.?({}, b, token * (width / sub_elems) + sub);
        }

        /// The scale of the FFN norm and the operand in one phase: every
        /// warp with sub-blocks to make works the scale out itself.
        fn ffnXPart(b: anytype, token: u32, _: u32, member: u32) f32 {
            return ffnNormPart(b, token, 0, member);
        }

        fn ffnXStore(b: anytype, token: u32, warp: u32, total: f32) void {
            if (warp == 0) ffnNormStore(b, token, 0, total);
        }

        fn ffnXAfter(b: anytype, token: u32, warp: u32, member: u32, total: f32) void {
            const sub = warp * quant.float.row_lanes + member;
            if (sub < width / quant.act.sub_elems) ffnOperand(b, token, sub, rmsScale(total, width, dims.norm_eps));
        }

        fn routerPart(b: anytype, token: u32, expert: u32, member: u32) f32 {
            return floatRowPart(b.tensor("ffn_gate_inp") + expert * width, b.reg("moe_x", token), width, member);
        }

        /// The logit of an expert, its probability and the biased one that
        /// ranks it.
        fn routerStore(b: anytype, token: u32, expert: u32, total: f32) void {
            b.reg("moe_logits", token)[expert] = total;
            const prob = mathx.sigmoid(total);
            b.reg("moe_probs", token)[expert] = prob;
            b.reg("moe_biased", token)[expert] = prob + b.tensor("exp_probs_b")[expert];
        }

        /// One element of the layer's output: the experts' rows weighted
        /// and added in routing order, the short convolution, the residual.
        /// The routing weights are worked out again by each thread.
        fn layerTail(b: anytype, token: u32, idx: u32) void {
            expertsSum(b, token, idx);
            layerEnd(b, token, idx);
        }

        /// The first half of `layerTail`: the experts' rows weighted and added.
        fn expertsSum(b: anytype, token: u32, idx: u32) void {
            const weights = routing(b, token);
            const rows = b.reg("moe_down", token);
            var acc = rows[idx] * weights[0];
            inline for (1..dims.top_k) |pick| acc += rows[pick * width + idx] * weights[pick];
            b.reg("moe_out", token)[idx] = acc;
        }

        /// The second half of `layerTail`: the short convolution, the residual.
        fn layerEnd(b: anytype, token: u32, idx: u32) void {
            _ = convChannel("ffn_post_conv", conv_ffn, "moe_out", "ffn_out", null, b, token, idx);
            layerOut(b, token, idx);
        }

        const to_experts: []const desc.Phase = blk: {
            var phases: []const desc.Phase = &.{
                each("ffn_residual", width, null, outResidual),
                byWarp("ffn_in_scales", ffn_states, null, ffnScalesPart, ffnScalesStore),
                byWarp("ffn_in_scores", ffn_states, null, ffnScoresPart, ffnScoresStore),
                each("ffn_in", width, null, ffnCombine),
            };
            if (cfg.control) phases = phases ++ [_]desc.Phase{
                byWarp("ffn_ctrl_scales", 2, null, ffnCtlScalesPart, ffnCtlScalesStore),
                byWarp("ffn_ctrl_gates", dims.ctrl_rank, null, ffnGatePart, ffnGateStore),
                each("ffn_ctrl_blend", width, null, ffnBlend),
            };
            phases = phases ++ [_]desc.Phase{
                byWarpThen("ffn_x", x_warps, null, ffnXPart, ffnXStore, ffnXAfter),
                byWarp("ffn_router", dims.n_expert, null, routerPart, routerStore),
                each("ffn_moe_topk", dims.n_expert, null, topK),
            };
            break :blk phases;
        };

        // ---- weighted RMS norm ---------------------------------------------

        /// `normed = source / rms(source)`, then `out = normed * weight`. The
        /// reference names the first one `norm`.
        fn norm(comptime prefix: []const u8, comptime source: []const u8, comptime source_entry: u32, comptime normed: []const u8, comptime normed_entry: u32, comptime weight: []const u8, comptime out: []const u8, comptime out_entry: u32) []const desc.Phase {
            const impl = struct {
                fn squares(b: anytype, token: u32, _: u32, member: u32) f32 {
                    return squaresPart(b.regEntry(source, token, source_entry), width, member);
                }
                fn scale(b: anytype, token: u32, _: u32, total: f32) void {
                    b.reg("norm_scale", token)[out_entry] = rmsScale(total, width, dims.norm_eps);
                }
                fn apply(b: anytype, token: u32, idx: u32) void {
                    const value = b.regEntry(source, token, source_entry)[idx] * b.reg("norm_scale", token)[out_entry];
                    b.regEntry(normed, token, normed_entry)[idx] = value;
                    b.regEntry(out, token, out_entry)[idx] = value * b.tensor(weight)[idx];
                }
            };
            return &.{
                byWarp(prefix ++ "_norm_scale", 1, null, impl.squares, impl.scale),
                each("norm", width, tapOf(normed, normed_entry), impl.apply),
            };
        }

        // ---- short convolution ---------------------------------------------

        /// Causal convolution over the last `conv_taps` values of each channel,
        /// plus the value itself, scaled. The past `lags` raw inputs of every
        /// channel live in the conv state as a ring indexed by position.
        /// `dynamic`, on global layers, is a register of input-dependent taps
        /// per KV head, added on top (lag 0 is the current value).
        fn conv(comptime name: []const u8, comptime weight: []const u8, comptime channels: u32, comptime offset: u32, comptime source: []const u8, comptime out: []const u8, comptime output: ?desc.Output, comptime dynamic: ?[]const u8) desc.Phase {
            const impl = struct {
                fn body(b: anytype, token: u32, idx: u32) void {
                    _ = convChannel(weight, offset, source, out, dynamic, b, token, idx);
                }
            };
            return each(name, channels, output, impl.body);
        }

        /// The input of channel `idx` of a short convolution `back` positions
        /// before `pos`, the position of row `token`. That of a row of this
        /// step is in its register: the rows of a step run side by side, and
        /// the ring only holds a row's input once that row has stored it.
        inline fn convPast(comptime source: []const u8, b: anytype, ring: anytype, token: u32, pos: u32, idx: u32, comptime back: u32) f32 {
            if (cfg.max_rows > 1 and back <= token) return b.reg(source, token - back)[idx];
            return ring[(pos + conv_cells - back) % conv_cells];
        }

        /// One channel of a short convolution (see `conv`).
        inline fn convChannel(comptime weight: []const u8, comptime offset: u32, comptime source: []const u8, comptime out: []const u8, comptime dynamic: ?[]const u8, b: anytype, token: u32, idx: u32) f32 {
            const pos = b.step().pos + token;
            const ring = b.state("conv") + (offset + idx) * conv_cells;
            const taps = b.tensor(weight) + idx * dims.conv_taps;
            const fresh = b.reg(source, token)[idx];
            // Oldest input first, as the reference does.
            var sum: f32 = 0;
            inline for (0..lags) |lag| sum = @mulAdd(f32, convPast(source, b, ring, token, pos, idx, lags - lag), taps[lag], sum);
            sum = @mulAdd(f32, fresh, taps[lags], sum);
            if (dynamic) |register| {
                const head_taps = b.reg(register, token) + (idx / head_dim) * dims.conv_taps;
                sum = sum + head_taps[0] * fresh;
                inline for (1..dims.conv_taps) |lag| sum = sum + head_taps[lag] * convPast(source, b, ring, token, pos, idx, lag);
            }
            ring[pos % conv_cells] = fresh;
            const value = (fresh + sum) * (if (dynamic != null) dyn_conv_scale else conv_scale);
            b.reg(out, token)[idx] = value;
            return value;
        }

        // ---- attention -----------------------------------------------------

        const attn_operand: Operand = .{ .words = "attn_xq", .scales = "attn_xs", .sums = "attn_xn" };
        const gated_operand: Operand = .{ .words = "attn_gq", .scales = "attn_gs", .sums = "attn_gn" };

        /// The inputs of attention as 16-bit operands.
        const attn_quantised: []const desc.Phase = blk: {
            var phases: []const desc.Phase = &.{};
            for (0..inputs) |which| phases = phases ++ [_]desc.Phase{quantise("attn_x_quantised", "attn_x", which, width, attn_operand, which)};
            break :blk phases;
        };

        const sink_op = floatGemv("attn_sink", "attn_sink_proj", dims.n_head, width, "attn_x", 0, "sink", null);
        /// Input-dependent taps of the K and V convolutions (global layers).
        const dyn_rows = dims.conv_taps * dims.n_kv_head;
        const k_dyn_op = floatGemv("attn_k_dyn", "attn_k_conv_proj", dyn_rows, width, "attn_x", k_input, "k_dyn", null);
        const v_dyn_op = floatGemv("attn_v_dyn", "attn_v_conv_proj", dyn_rows, width, "attn_x", v_input, "v_dyn", null);

        const attention: []const desc.Phase = blk: {
            if (span % max_block != 0 or key_chunk % quant.float.row_lanes != 0) @compileError("a window or a context must be a multiple of 32 keys");
            var phases: []const desc.Phase = &.{};
            phases = phases ++ [_]desc.Phase{
                gemv("attn_q_raw", "attn_q", q_width, width, attn_operand, 0, "q_raw", cfg.max_rows),
                gemv("attn_k_raw", "attn_k", kv_width, width, attn_operand, k_input, "k_raw", cfg.max_rows),
                gemv("attn_v_raw", "attn_v", kv_width, width, attn_operand, v_input, "v_raw", cfg.max_rows),
                gemv("attn_r_raw", "attn_rel", rel_width, width, attn_operand, 0, "r_raw", cfg.max_rows),
                gemv("attn_gate_logit", "attn_gate", q_width, width, attn_operand, 0, "gate_logit", cfg.max_rows),
                sink_op,
            };
            if (global) phases = phases ++ [_]desc.Phase{
                k_dyn_op,
                v_dyn_op,
                each("attn_tau", 1, null, tau),
            };
            phases = phases ++ [_]desc.Phase{
                conv("attn_k_conv", "attn_k_conv", kv_width, conv_k, "k_raw", "k_conv", null, if (global) "k_dyn" else null),
                conv("attn_v_conv", "attn_v_conv", kv_width, conv_v, "v_raw", "v_conv", null, if (global) "v_dyn" else null),
                each("attn_q_scaled", q_width, null, qScaled),
                byWarp("attn_q_factor", dims.n_head, null, qSquares, qFactor),
                each("Qcur", q_width, tap("Qcur"), qClipped),
                byWarp("attn_k_factor", dims.n_kv_head, null, kSquares, kFactor),
                each("Kcur", kv_width, tap("Kcur"), kClipped),
                byWarp("attn_v_scale", dims.n_kv_head, null, vSquares, vScale),
                each("Vcur", kv_width, tap("Vcur"), vNormed),
                each("attn_r_scaled", rel_width, null, rScaled),
                byWarp("attn_r_factor", dims.n_head, null, rSquares, rFactor),
                each("Rcur", rel_width, tap("Rcur"), rClipped),
                each("attn_kv_store", kv_width, null, kvStore),
                each("attn_rel_table", (extent + 1) * dims.n_head, null, relTable),
                alone(byWarp("attn_scores", dims.n_head * span, null, scorePart, scoreStore)),
                each("attn_block_max", dims.n_head * key_blocks, null, blockMax),
                each("attn_max", dims.n_head, null, scoreMax),
                each("attn_terms", dims.n_head * span, null, keyTerms),
            };
            // One chunk of keys: its sum is the denominator as it comes out.
            phases = phases ++ if (key_chunks == 1) [_]desc.Phase{
                byWarp("attn_sum", dims.n_head, null, termsPart, termsStore),
            } else [_]desc.Phase{
                byWarp("attn_chunk_sums", dims.n_head * key_chunks, null, termsPart, termsStore),
                each("attn_sum", dims.n_head, null, termsTotal),
            };
            phases = phases ++ [_]desc.Phase{
                alone(each("attn_value_parts", key_chunks * dims.n_kv_head * quant.float.row_lanes * head_dim, null, valueParts)),
                each("kqv_out", q_width, tap("kqv_out"), valuesOut),
            };
            phases = phases ++ [_]desc.Phase{
                each("attn_gated", q_width, null, gated),
                quantise("attn_gated_quantised", "attn_gated", 0, q_width, gated_operand, 0),
                gemv("attn_proj", "attn_output", width, q_width, gated_operand, 0, "attn_proj", cfg.max_rows),
            };
            break :blk phases;
        };

        /// From the output projection to the input of the FFN.
        const attention_tail: []const desc.Phase = &.{
            conv("attn_out", "attn_post_conv", width, conv_attn, "attn_proj", "attn_out", if (cfg.starts_stream) null else tap("attn_out"), null),
            each("ffn_inp", width, tap("ffn_inp"), ffnInput),
        };

        /// Log-scaled position of global layers: 1 + alpha log(max(1, (pos + 1) / floor)).
        /// It multiplies Q and R after their clips, and is exactly 1 below `floor`.
        fn tau(b: anytype, token: u32, _: u32) void {
            b.reg("tau", token)[0] = tauOf(b, token);
        }

        inline fn tauOf(b: anytype, token: u32) f32 {
            const ratio = @as(f32, @floatFromInt(b.step().pos + token + 1)) * (1.0 / dims.log_scale_floor);
            return if (ratio > 1.0) @mulAdd(f32, mathx.log(ratio), dims.log_scale_alpha, 1.0) else 1.0;
        }

        fn qScaled(b: anytype, token: u32, idx: u32) void {
            b.reg("q_scaled", token)[idx] = b.reg("q_raw", token)[idx] * b.tensor("attn_q_clip")[idx];
        }

        fn qSquares(b: anytype, token: u32, head: u32, member: u32) f32 {
            return squaresPart(b.reg("q_scaled", token) + head * head_dim, head_dim, member);
        }

        fn qFactor(b: anytype, token: u32, head: u32, total: f32) void {
            b.reg("q_factor", token)[head] = clipFactor(total, dims.qk_clip);
        }

        fn qClipped(b: anytype, token: u32, idx: u32) void {
            var value = b.reg("q_scaled", token)[idx] * b.reg("q_factor", token)[idx / head_dim];
            if (global) value *= b.reg("tau", token)[0];
            b.reg("Qcur", token)[idx] = value;
        }

        fn kSquares(b: anytype, token: u32, head: u32, member: u32) f32 {
            return squaresPart(b.reg("k_conv", token) + head * head_dim, head_dim, member);
        }

        fn kFactor(b: anytype, token: u32, head: u32, total: f32) void {
            b.reg("k_factor", token)[head] = clipFactor(total, dims.qk_clip);
        }

        fn kClipped(b: anytype, token: u32, idx: u32) void {
            b.reg("Kcur", token)[idx] = b.reg("k_conv", token)[idx] * b.reg("k_factor", token)[idx / head_dim];
        }

        fn vSquares(b: anytype, token: u32, head: u32, member: u32) f32 {
            return squaresPart(b.reg("v_conv", token) + head * head_dim, head_dim, member);
        }

        fn vScale(b: anytype, token: u32, head: u32, total: f32) void {
            b.reg("v_scale", token)[head] = rmsScale(total, head_dim, dims.norm_eps);
        }

        fn vNormed(b: anytype, token: u32, idx: u32) void {
            b.reg("Vcur", token)[idx] = b.reg("v_conv", token)[idx] * b.reg("v_scale", token)[idx / head_dim];
        }

        fn rScaled(b: anytype, token: u32, idx: u32) void {
            b.reg("r_scaled", token)[idx] = b.reg("r_raw", token)[idx] * b.tensor("attn_rel_clip")[idx];
        }

        fn rSquares(b: anytype, token: u32, head: u32, member: u32) f32 {
            return squaresPart(b.reg("r_scaled", token) + head * dims.rel_dim, dims.rel_dim, member);
        }

        fn rFactor(b: anytype, token: u32, head: u32, total: f32) void {
            b.reg("r_factor", token)[head] = clipFactor(total, dims.relative_clip);
        }

        fn rClipped(b: anytype, token: u32, idx: u32) void {
            var value = b.reg("r_scaled", token)[idx] * b.reg("r_factor", token)[idx / dims.rel_dim];
            if (global) value *= b.reg("tau", token)[0];
            b.reg("Rcur", token)[idx] = value;
        }

        /// The KV cache: one cell per position, K then V, `kv_width` elements
        /// each. A window layer keeps a ring of the window plus a cell per
        /// token row of a step (`desc.ringCells`); a global layer keeps
        /// every position. Elements are F16, the reference's
        /// default. Attention reaches the cache only through these two
        /// accessors, so another element format changes only them and the
        /// store.
        const KvElem = f16;
        const kv_cells = desc.ringCells(span, cfg.max_rows);

        /// Keys the query at `pos` sees: itself and up to `span - 1` before.
        /// `@min` with a comptime bound returns the narrowest type that
        /// holds the bound (`u10` for 1023): adding to it overflowed, and
        /// without safety checks the window came out empty from position
        /// `span - 1` on. Hence the explicit `u32` here and in `scores`.
        inline fn visibleAt(pos: u32) u32 {
            return @as(u32, @min(pos, span - 1)) + 1;
        }

        inline fn cellOf(pos: u32) u32 {
            return if (global) pos else pos % kv_cells;
        }

        inline fn keys(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return b.stateAs(KvElem, "kv") + @as(u64, cellOf(pos)) * 2 * kv_width;
        }

        inline fn values(b: anytype, pos: u32) @TypeOf(b.stateAs(KvElem, "kv")) {
            return b.stateAs(KvElem, "kv") + (@as(u64, cellOf(pos)) * 2 + 1) * kv_width;
        }

        /// The current token's K and V go to the cache first and are read
        /// back from it, rounded, like every other cell.
        fn kvStore(b: anytype, token: u32, idx: u32) void {
            const pos = b.step().pos + token;
            keys(b, pos)[idx] = @floatCast(b.reg("Kcur", token)[idx]);
            values(b, pos)[idx] = @floatCast(b.reg("Vcur", token)[idx]);
        }

        /// Bias of each head for each distance: the relative query projected
        /// on the bias table, minus the head's sink logit. Distance `extent`
        /// stands for every distance beyond the table (the reference's padded
        /// zero row): minus the sink only.
        fn relTable(b: anytype, token: u32, item: u32) void {
            const distance = item / dims.n_head;
            const head = item % dims.n_head;
            var acc: f32 = 0;
            if (distance < extent) {
                const bias = b.tensor("attn_rel_bias") + distance * dims.rel_dim;
                const query = b.reg("Rcur", token) + head * dims.rel_dim;
                inline for (0..dims.rel_dim) |idx| acc = @mulAdd(f32, bias[idx], query[idx], acc);
            }
            b.reg("rel_table", token)[item] = acc - b.reg("sink", token)[head];
        }

        /// What a lane adds to the product of the key at distance `age` and
        /// the query of head `head`. Visible keys are the positions
        /// `pos - age` for `age` up to `min(pos, span - 1)`. A warp per key:
        /// its lanes read the key's elements side by side. With a thread per
        /// key, the 32 lanes of a warp each walked another cell of the cache
        /// (35 us per layer visit at context 1024, 2026-11-23).
        fn scorePart(b: anytype, token: u32, item: u32, member: u32) f32 {
            const head = item / span;
            const age = item % span;
            const pos = b.step().pos + token;
            if (age > pos) return 0;
            const key = keys(b, pos - age) + (head / heads_per_kv) * head_dim;
            return quant.float.rowPartFixed(KvElem, key, b.reg("Qcur", token) + head * head_dim, head_dim, member);
        }

        /// The same for the query heads of one KV head at once: a warp per
        /// (KV head, key), which reads the key once. Each head's product is
        /// the one `scorePart` gives, lane by lane.
        fn scoreParts(b: anytype, token: u32, item: u32, member: u32) @Vector(4, f32) {
            comptime std.debug.assert(heads_per_kv <= 4);
            const kv_head = item / span;
            const age = item % span;
            const pos = b.step().pos + token;
            var out: @Vector(4, f32) = @splat(0);
            if (age > pos) return out;
            // Four elements per lane: the key's in one load, each query's in one.
            comptime std.debug.assert(head_dim == 4 * quant.float.row_lanes);
            const key = quant.float.laneQuad(KvElem, keys(b, pos - age) + kv_head * head_dim, member);
            inline for (0..heads_per_kv) |which| {
                const query = quant.float.laneQuad(f32, b.reg("Qcur", token) + (kv_head * heads_per_kv + which) * head_dim, member);
                out[which] = quant.float.dotQuad(KvElem, key, query);
            }
            return out;
        }

        fn scoreStores(b: anytype, token: u32, item: u32, dots: @Vector(4, f32)) void {
            const kv_head = item / span;
            const age = item % span;
            if (age > b.step().pos + token) return;
            inline for (0..heads_per_kv) |which| {
                const head = kv_head * heads_per_kv + which;
                b.reg("attn_score", token)[head * span + age] = @mulAdd(f32, dots[which], attn_scale, b.reg("rel_table", token)[@as(u32, @min(age, extent)) * dims.n_head + head]);
            }
        }

        /// The score: the product scaled, plus the bias of the distance.
        fn scoreStore(b: anytype, token: u32, item: u32, dot: f32) void {
            const head = item / span;
            const age = item % span;
            if (age > b.step().pos + token) return;
            b.reg("attn_score", token)[item] = @mulAdd(f32, dot, attn_scale, b.reg("rel_table", token)[@as(u32, @min(age, extent)) * dims.n_head + head]);
        }

        // The sums over the keys of a head (the softmax denominator, the
        // weighted sum of values) are defined for threads that share them, as
        // the row products are. The keys are cut in chunks of `key_chunk`
        // ages; a chunk is shared by 32 lanes, lane `m` taking the
        // `key_share` consecutive ages from `m * key_share` and adding their
        // terms from the newest; the lanes are added in butterfly order and
        // the chunks one after the other from the newest. A window is one
        // chunk. Summed by a single thread, the 1024 keys of a window took
        // 170 us for the denominators and 55 us for the values (2026-11-22).
        // The lanes are those of a warp for the denominators; for the values
        // each lane is a kernel item of its own (`valueParts`).

        /// Ages one warp sums.
        const key_chunk = keyChunk(span);
        const key_share = key_chunk / quant.float.row_lanes;
        const key_chunks = keyChunks(span);
        const key_blocks = keyBlocks(span);

        /// Keys whose values and weights a thread of `valueParts` requests
        /// together: 16 values and 12 loads of four weights, about 70
        /// registers.
        const value_wave = 16;

        /// The ages lane `member` of chunk `chunk` is in charge of, cut to the
        /// `visible` keys.
        inline fn laneAges(chunk: u32, member: u32, visible: u32) struct { first: u32, end: u32 } {
            const first = chunk * key_chunk + member * key_share;
            return .{ .first = first, .end = @min(first + key_share, visible) };
        }

        /// The largest score of each block of 32 ages of a head: the first
        /// half of a maximum over the keys, which no order changes.
        fn blockMax(b: anytype, token: u32, item: u32) void {
            const head = item / key_blocks;
            const block = item % key_blocks;
            const visible = visibleAt(b.step().pos + token);
            const row = b.reg("attn_score", token) + head * span + block * max_block;
            var most: f32 = -std.math.inf(f32);
            inline for (0..max_block) |offset| {
                // Loaded even when it is not a key yet, so that the loads do
                // not wait for one another; scores of a head never reach past
                // its `span` because blocks divide it.
                const score = row[offset];
                if (block * max_block + offset < visible) most = @max(most, score);
            }
            b.reg("attn_bmax", token)[item] = most;
        }

        /// Per head: the largest score, counting the sink (a key with score 0
        /// and no value).
        fn scoreMax(b: anytype, token: u32, head: u32) void {
            const visible = visibleAt(b.step().pos + token);
            const maxima = b.reg("attn_bmax", token) + head * key_blocks;
            var most: f32 = 0;
            var block: u32 = 0;
            while (block * max_block < visible) : (block += 1) most = @max(most, maxima[block]);
            b.reg("attn_stat", token)[2 * head] = most;
        }

        /// The unnormalised weight of each visible key.
        fn keyTerms(b: anytype, token: u32, item: u32) void {
            const head = item / span;
            const age = item % span;
            if (age > b.step().pos + token) return;
            b.reg("attn_w", token)[item] = mathx.exp(b.reg("attn_score", token)[item] - b.reg("attn_stat", token)[2 * head]);
        }

        /// What a lane adds to the sum of the weights of one chunk of a head.
        fn termsPart(b: anytype, token: u32, item: u32, member: u32) f32 {
            const head = item / key_chunks;
            const ages = laneAges(item % key_chunks, member, visibleAt(b.step().pos + token));
            const row = b.reg("attn_w", token) + head * span;
            var acc: f32 = 0;
            var age = ages.first;
            while (age < ages.end) : (age += 1) acc += row[age];
            return acc;
        }

        /// With one chunk its sum completes the denominator: the sink's term
        /// comes last. With several, the chunk sums wait for `termsTotal`.
        fn termsStore(b: anytype, token: u32, item: u32, total: f32) void {
            if (key_chunks == 1) {
                const stat = b.reg("attn_stat", token) + 2 * item;
                stat[1] = 1.0 / (total + mathx.exp(-stat[0]));
            } else {
                b.reg("attn_sum", token)[item] = total;
            }
        }

        /// The inverse of a head's denominator from its chunk sums. A chunk
        /// without a visible key has a sum of zero, which changes nothing.
        fn termsTotal(b: anytype, token: u32, head: u32) void {
            const sums = b.reg("attn_sum", token) + head * key_chunks;
            var sum: f32 = sums[0];
            inline for (1..key_chunks) |chunk| sum += sums[chunk];
            const stat = b.reg("attn_stat", token) + 2 * head;
            stat[1] = 1.0 / (sum + mathx.exp(-stat[0]));
        }

        /// What lane `member` of a chunk adds to the output elements that
        /// read column `dim` of one KV head: the values of its keys times
        /// their unnormalised weights, for each head of the group, added from
        /// the newest. The item is (chunk, KV head, lane, column), so the
        /// threads of a warp read 32 neighbouring columns of the same cell;
        /// the lanes of the definition are apart in separate items, and their
        /// parts wait in a register for `valuesOut`. When a warp was the 32
        /// lanes, each of its loads touched 32 cells (47 us per layer visit
        /// at context 1024, 2026-11-23).
        fn valueParts(b: anytype, token: u32, item: u32) void {
            const lanes = quant.float.row_lanes;
            const dim = item % head_dim;
            const member = item / head_dim % lanes;
            const kv_head = item / (head_dim * lanes) % dims.n_kv_head;
            const chunk = item / (head_dim * lanes * dims.n_kv_head);
            const pos = b.step().pos + token;
            const visible = visibleAt(pos);
            // `valuesOut` does not read a chunk without a visible key.
            if (chunk * key_chunk >= visible) return;
            const ages = laneAges(chunk, member, visible);
            const first_head = kv_head * heads_per_kv;
            const column = kv_head * head_dim + dim;
            const weights = b.reg("attn_w", token) + first_head * span;
            var acc: [heads_per_kv]f32 = @splat(0);
            if (comptime key_share % value_wave != 0) {
                var age = ages.first;
                while (age < ages.end) : (age += 1) {
                    const value: f32 = values(b, pos - age)[column];
                    inline for (&acc, 0..) |*sum, sub| sum.* = @mulAdd(f32, weights[sub * span + age], value, sum.*);
                }
            } else {
                // `value_wave` keys at a time: their values and their weights
                // requested together, then the products in the order of the
                // ages. One by one, each key was a trip to memory. A key not
                // visible yet has no cell: the newest stands in for its load.
                comptime var start: u32 = 0;
                inline while (start < key_share) : (start += value_wave) {
                    var cells: [value_wave]KvElem = undefined;
                    var held: [heads_per_kv][value_wave / 4]@Vector(4, f32) = undefined;
                    inline for (&cells, 0..) |*cell, offset| {
                        const age = ages.first + start + @as(u32, offset);
                        cell.* = values(b, pos - @as(u32, @min(age, visible - 1)))[column];
                    }
                    inline for (&held, 0..) |*head_weights, sub| {
                        inline for (head_weights, 0..) |*four, index| four.* = quant.float.laneQuad(f32, weights + @as(u32, sub) * span + ages.first + start, index);
                    }
                    quant.float.loadsIssued();
                    inline for (0..value_wave) |offset| {
                        const age = ages.first + start + @as(u32, offset);
                        if (age < ages.end) {
                            const value: f32 = cells[offset];
                            inline for (&acc, 0..) |*sum, sub| sum.* = @mulAdd(f32, held[sub][offset / 4][offset % 4], value, sum.*);
                        }
                    }
                }
            }
            const out = b.reg("kqv_part", token) + ((chunk * dims.n_head + first_head) * lanes + member) * head_dim + dim;
            inline for (acc, 0..) |sum, sub| out[sub * lanes * head_dim] = sum;
        }

        /// One output element: the parts of each chunk added in butterfly
        /// order, the chunks one after the other from the newest, then
        /// normalised. A chunk without a visible key would add zero, which
        /// changes nothing (no part is ever -0: they start from +0).
        fn valuesOut(b: anytype, token: u32, idx: u32) void {
            b.reg("kqv_out", token)[idx] = valueAt(b, token, idx);
        }

        inline fn valueAt(b: anytype, token: u32, idx: u32) f32 {
            const lanes = quant.float.row_lanes;
            const head = idx / head_dim;
            const visible = visibleAt(b.step().pos + token);
            var sum: f32 = undefined;
            inline for (0..key_chunks) |chunk| {
                if (chunk == 0 or chunk * key_chunk < visible) {
                    const column = b.reg("kqv_part", token) + (chunk * dims.n_head + head) * lanes * head_dim + idx % head_dim;
                    var parts: [lanes]f32 = undefined;
                    inline for (&parts, 0..) |*part, member| part.* = column[member * head_dim];
                    const total = quant.group.sumUnrolled(lanes, parts);
                    sum = if (chunk == 0) total else sum + total;
                }
            }
            return sum * b.reg("attn_stat", token)[2 * head + 1];
        }

        fn gated(b: anytype, token: u32, idx: u32) void {
            b.reg("attn_gated", token)[idx] = b.reg("kqv_out", token)[idx] * mathx.sigmoid(b.reg("gate_logit", token)[idx]);
        }

        /// A layer that starts a stream pushes its input on the stack and
        /// continues from its attention output alone; any other adds the two.
        fn ffnInput(b: anytype, token: u32, idx: u32) void {
            const input = b.reg("cur", token)[idx];
            const attn = b.reg("attn_out", token)[idx];
            if (cfg.starts_stream) {
                b.regEntry("depth", token, cfg.depth_before)[idx] = input;
                b.reg("ffn_inp", token)[idx] = attn;
            } else {
                b.reg("ffn_inp", token)[idx] = input + attn;
            }
        }

        // ---- mixture of experts --------------------------------------------

        const feed_forward: []const desc.Phase = &.{
            floatGemv("ffn_moe_logits", "ffn_gate_inp", dims.n_expert, width, "moe_x", 0, "moe_logits", tap("moe_logits")),
            each("ffn_moe_probs", dims.n_expert, tap("moe_probs"), probs),
            each("ffn_moe_probs_biased", dims.n_expert, tap("moe_biased"), biased),
            each("ffn_moe_topk", dims.n_expert, tap("moe_topk"), topK),
            each("ffn_moe_weights_scaled", 1, tap("moe_wscaled"), routeWeights),
            experts.quantise_x,
            experts.gate_up_warp,
            each("ffn_moe_situ", dims.top_k * dims.d_ff, tap("moe_hidden"), situ),
            experts.quantise_hidden,
            experts.down_warp,
            each("ffn_moe_weighted", dims.top_k * width, tap("moe_weighted"), weighted),
            each("ffn_moe_out", width, tap("moe_out"), expertSum),
            conv("ffn_out", "ffn_post_conv", width, conv_ffn, "moe_out", "ffn_out", tap("ffn_out"), null),
            each("l_out", width, tap("cur"), layerOut),
        };

        fn probs(b: anytype, token: u32, idx: u32) void {
            b.reg("moe_probs", token)[idx] = mathx.sigmoid(b.reg("moe_logits", token)[idx]);
        }

        fn biased(b: anytype, token: u32, idx: u32) void {
            b.reg("moe_biased", token)[idx] = b.reg("moe_probs", token)[idx] + b.tensor("exp_probs_b")[idx];
        }

        /// The `top_k` largest biased probabilities, largest first; among
        /// equals, the lowest expert index (what llama.cpp's CUDA top-k does).
        /// One item per expert: it counts the experts that come before it in
        /// that order, and that count is its place among the selected ones.
        /// A single thread selecting them one by one took 36 us.
        fn topK(b: anytype, token: u32, expert: u32) void {
            const candidates = b.reg("moe_biased", token);
            const mine = candidates[expert];
            var rank: u32 = 0;
            inline for (0..dims.n_expert) |other| {
                const value = candidates[other];
                rank += @intFromBool(value > mine or (value == mine and other < expert));
            }
            if (rank < dims.top_k) b.regInts("moe_topk", token)[rank] = expert;
        }

        /// Routing weights: the unbiased probabilities of the selected
        /// experts, normalised to sum to one, times the model's scale.
        fn routeWeights(b: anytype, token: u32, _: u32) void {
            const weights = routing(b, token);
            inline for (0..dims.top_k) |pick| b.reg("moe_wscaled", token)[pick] = weights[pick];
        }

        inline fn routing(b: anytype, token: u32) [dims.top_k]f32 {
            var picked: [dims.top_k]f32 = undefined;
            var sum: f32 = 0;
            inline for (0..dims.top_k) |pick| {
                picked[pick] = b.reg("moe_probs", token)[b.regInts("moe_topk", token)[pick]];
                sum += picked[pick];
            }
            // The reference adds 1e-20 here; it vanishes in F32 unless the sum is 0.
            sum += 1e-20;
            inline for (&picked) |*weight| weight.* = weight.* / sum * dims.expert_weights_scale;
            return picked;
        }

        /// SITU: `beta tanh(g / beta) sigmoid(g)` on the gate half, times
        /// `lb tanh(u / lb)` on the up half. The reference multiplies by the
        /// reciprocals.
        fn situ(b: anytype, token: u32, item: u32) void {
            const pick = item / dims.d_ff;
            const row = b.reg("moe_gate_up", token) + pick * 2 * dims.d_ff;
            const gate = row[item % dims.d_ff];
            const upper = row[dims.d_ff + item % dims.d_ff];
            const act = mathx.tanh(gate * (1.0 / dims.situ_beta)) * dims.situ_beta * mathx.sigmoid(gate);
            const lin = mathx.tanh(upper * (1.0 / dims.situ_linear_beta)) * dims.situ_linear_beta;
            b.reg("moe_hidden", token)[item] = act * lin;
        }

        fn weighted(b: anytype, token: u32, item: u32) void {
            b.reg("moe_weighted", token)[item] = b.reg("moe_down", token)[item] * b.reg("moe_wscaled", token)[item / width];
        }

        /// Sum over the selected experts, in routing order, left to right.
        fn expertSum(b: anytype, token: u32, idx: u32) void {
            const terms = b.reg("moe_weighted", token);
            var acc = terms[idx];
            inline for (1..dims.top_k) |pick| acc += terms[pick * width + idx];
            b.reg("moe_out", token)[idx] = acc;
        }

        fn layerOut(b: anytype, token: u32, idx: u32) void {
            b.reg("cur", token)[idx] = b.reg("ffn_inp", token)[idx] + b.reg("ffn_out", token)[idx];
        }
    };
}

/// The registers a model made of Inkling layers needs. `extent` is the reach
/// of the relative bias, `span` the largest number of keys a query sees (the
/// window, or the context of global layers), `depth` the height of the stack.
pub fn registers(comptime dims: family.Dims, comptime extent: u32, comptime span: u32, comptime depth: u32) []const desc.Register {
    const width = dims.d_model;
    const q_width = dims.n_head * dims.head_dim;
    const kv_width = dims.n_kv_head * dims.head_dim;
    const rel_width = dims.n_head * dims.rel_dim;
    const sub = quant.act.sub_elems;
    const words = quant.act.words;
    return &.{
        .{ .name = "tokens", .width = 1, .input = true },
        .{ .name = "embd", .width = width },
        .{ .name = "embd_normed", .width = width },
        .{ .name = "cur", .width = width },
        .{ .name = "depth", .width = width, .depth = depth },
        // Loop: the stream entering the core, the previous pass's two states,
        // the four messages of a visit, a controller's scratch.
        .{ .name = "prelude", .width = width },
        .{ .name = "bank", .width = width, .depth = 2 },
        .{ .name = "msg", .width = width, .depth = 4 },
        .{ .name = "msg_scale", .width = 2 },
        .{ .name = "msg_states", .width = width, .depth = 2 },
        .{ .name = "msg_score", .width = 8 },
        .{ .name = "msg_w", .width = 8 },
        // One entry per controller: the three of attention are independent.
        .{ .name = "ctrl_scale", .width = 2, .depth = 4 },
        .{ .name = "ctrl_cat", .width = 2 * width, .depth = 4 },
        .{ .name = "ctrl_gate", .width = dims.ctrl_rank, .depth = 4 },
        .{ .name = "ctrl_gain", .width = width, .depth = 4 },
        .{ .name = "ctrl_forget", .width = width, .depth = 4 },
        // One per attention input.
        .{ .name = "norm_scale", .width = 4 },
        .{ .name = "mix_scale", .width = depth + 1 },
        .{ .name = "mix_states", .width = width, .depth = depth + 1 },
        // Up to three queries on `depth + 1` states, or four on two.
        .{ .name = "mix_score", .width = @max(3 * (depth + 1), 8) },
        .{ .name = "mix_w", .width = @max(3 * (depth + 1), 8) },
        // Attention inputs: one per distinct input of Q, K and V.
        .{ .name = "attn_in", .width = width, .depth = 3 },
        .{ .name = "attn_ctl", .width = width, .depth = 3 },
        .{ .name = "attn_normed", .width = width, .depth = 3 },
        .{ .name = "attn_x", .width = width, .depth = 3 },
        .{ .name = "attn_xq", .width = width / sub * words, .depth = 3 },
        .{ .name = "attn_xs", .width = width / sub, .depth = 3 },
        .{ .name = "attn_xn", .width = width / sub, .depth = 3 },
        .{ .name = "q_raw", .width = q_width },
        .{ .name = "k_raw", .width = kv_width },
        .{ .name = "v_raw", .width = kv_width },
        .{ .name = "r_raw", .width = rel_width },
        .{ .name = "gate_logit", .width = q_width },
        .{ .name = "sink", .width = dims.n_head },
        .{ .name = "k_dyn", .width = dims.conv_taps * dims.n_kv_head },
        .{ .name = "v_dyn", .width = dims.conv_taps * dims.n_kv_head },
        .{ .name = "tau", .width = 1 },
        .{ .name = "k_conv", .width = kv_width },
        .{ .name = "v_conv", .width = kv_width },
        .{ .name = "q_scaled", .width = q_width },
        .{ .name = "q_factor", .width = dims.n_head },
        .{ .name = "k_factor", .width = dims.n_kv_head },
        .{ .name = "v_scale", .width = dims.n_kv_head },
        .{ .name = "r_scaled", .width = rel_width },
        .{ .name = "r_factor", .width = dims.n_head },
        .{ .name = "Qcur", .width = q_width },
        .{ .name = "Kcur", .width = kv_width },
        .{ .name = "Vcur", .width = kv_width },
        .{ .name = "Rcur", .width = rel_width },
        .{ .name = "rel_table", .width = (extent + 1) * dims.n_head },
        .{ .name = "attn_score", .width = dims.n_head * span },
        .{ .name = "attn_bmax", .width = dims.n_head * keyBlocks(span) },
        .{ .name = "attn_stat", .width = 2 * dims.n_head },
        .{ .name = "attn_sum", .width = dims.n_head * keyChunks(span) },
        .{ .name = "kqv_part", .width = keyChunks(span) * quant.float.row_lanes * q_width },
        .{ .name = "attn_w", .width = dims.n_head * span },
        .{ .name = "kqv_out", .width = q_width },
        .{ .name = "attn_gated", .width = q_width },
        .{ .name = "attn_gq", .width = q_width / sub * words },
        .{ .name = "attn_gs", .width = q_width / sub },
        .{ .name = "attn_gn", .width = q_width / sub },
        .{ .name = "attn_proj", .width = width },
        .{ .name = "attn_out", .width = width },
        .{ .name = "ffn_inp", .width = width },
        .{ .name = "ffn_in", .width = width },
        .{ .name = "ffn_ctl", .width = width },
        .{ .name = "ffn_normed", .width = width },
        .{ .name = "moe_x", .width = width },
        .{ .name = "moe_xq", .width = width / sub * words },
        .{ .name = "moe_xs", .width = width / sub },
        .{ .name = "moe_xn", .width = width / sub },
        .{ .name = "moe_logits", .width = dims.n_expert },
        .{ .name = "moe_probs", .width = dims.n_expert },
        .{ .name = "moe_biased", .width = dims.n_expert },
        .{ .name = "moe_topk", .width = dims.top_k },
        .{ .name = "moe_wscaled", .width = dims.top_k },
        .{ .name = "moe_gate_up", .width = dims.top_k * 2 * dims.d_ff },
        .{ .name = "moe_hidden", .width = dims.top_k * dims.d_ff },
        .{ .name = "moe_hq", .width = dims.top_k * dims.d_ff / sub * words },
        .{ .name = "moe_hs", .width = dims.top_k * dims.d_ff / sub },
        .{ .name = "moe_hn", .width = dims.top_k * dims.d_ff / sub },
        .{ .name = "moe_down", .width = dims.top_k * width },
        .{ .name = "moe_weighted", .width = dims.top_k * width },
        .{ .name = "moe_out", .width = width },
        .{ .name = "ffn_out", .width = width },
        // Head.
        .{ .name = "head_in", .width = width },
        .{ .name = "head_normed", .width = width },
        .{ .name = "head_x", .width = width },
        .{ .name = "head_xq", .width = width / sub * words },
        .{ .name = "head_xs", .width = width / sub },
        .{ .name = "head_xn", .width = width / sub },
        .{ .name = "result_norm", .width = width },
        .{ .name = "logits_raw", .width = dims.vocab },
        .{ .name = "logits", .width = dims.vocab },
    };
}

/// The operations of the embedding block: the token's row of the embedding
/// table, then a weighted RMS norm into `cur`.
pub fn EmbedOps(comptime dims: family.Dims) type {
    return struct {
        const width = dims.d_model;

        /// The operations, in order.
        pub const list: []const desc.Phase = &.{
            each("embd", width, tap("embd"), lookup),
            byWarp("embd_norm_scale", 1, null, squares, scale),
            each("norm", width, tap("embd_normed"), apply),
        };

        /// Row `token id` of the table, decoded as ggml does: weight times
        /// the block's scale.
        fn lookup(b: anytype, token: u32, idx: u32) void {
            switch (comptime @TypeOf(b).format("table").deviceLayout()) {
                .q8_0_rows => {
                    const row_bytes = comptime quant.DeviceLayout.q8_0_rows.rowBytes(width);
                    const row = b.tensor("table") + @as(u64, b.regInts("tokens", token)[0]) * row_bytes;
                    const weight: f32 = @floatFromInt(view(i8, row)[idx]);
                    b.reg("embd", token)[idx] = weight * @as(f32, view(f16, row + width)[idx / 32]);
                },
                else => |layout| @compileError("no embedding lookup for layout " ++ @tagName(layout) ++ " yet"),
            }
        }

        fn squares(b: anytype, token: u32, _: u32, member: u32) f32 {
            return squaresPart(b.reg("embd", token), width, member);
        }

        fn scale(b: anytype, token: u32, _: u32, total: f32) void {
            b.reg("norm_scale", token)[0] = rmsScale(total, width, dims.norm_eps);
        }

        fn apply(b: anytype, token: u32, idx: u32) void {
            const value = b.reg("embd", token)[idx] * b.reg("norm_scale", token)[0];
            b.reg("embd_normed", token)[idx] = value;
            b.reg("cur", token)[idx] = value * b.tensor("norm")[idx];
        }
    };
}

/// The operations at the start of a loop pass. The first pass saves the
/// stream entering the core. A later pass banks what the previous one left
/// (its mid-core state, entry `bank_entry` of the stack, and its output) and
/// restarts from the saved stream; the stack is rebuilt by the layers.
pub fn BoundaryOps(comptime dims: family.Dims, comptime bank_entry: u32, comptime pass: u32) type {
    return struct {
        /// The operations, in order.
        pub const list: []const desc.Phase = &.{
            each(if (pass == 0) "loop_prelude" else "loop_bank", dims.d_model, null, body),
        };

        fn body(b: anytype, token: u32, idx: u32) void {
            if (pass == 0) {
                b.reg("prelude", token)[idx] = b.reg("cur", token)[idx];
            } else {
                b.regEntry("bank", token, 0)[idx] = b.regEntry("depth", token, bank_entry)[idx];
                b.regEntry("bank", token, 1)[idx] = b.reg("cur", token)[idx];
                b.reg("cur", token)[idx] = b.reg("prelude", token)[idx];
            }
        }
    };
}

/// The operations of the head: depth mix over the whole stack, weighted RMS
/// norm, output projection on the real vocabulary, soft cap.
pub fn HeadOps(comptime dims: family.Dims, comptime depth: u32, comptime max_rows: u32) type {
    // The mix and the norm are those of a layer; only their dimensions matter.
    const shared = Ops(.{ .dims = dims, .attn = .{ .window = 1 }, .starts_stream = false, .res_mix = true, .control = false, .depth_before = depth });
    return struct {
        const operand: Operand = .{ .words = "head_xq", .scales = "head_xs", .sums = "head_xn" };

        /// The operations, in order.
        pub const list: []const desc.Phase =
            shared.mix("head", depth, "cur", 0, "res_query", 1, "head_in") ++
            shared.norm("head", "head_in", 0, "head_normed", 0, "norm", "head_x", 0) ++
            &[_]desc.Phase{
                each("result_norm", dims.d_model, tap("result_norm"), resultNorm),
                quantise("head_x_quantised", "head_x", 0, dims.d_model, operand, 0),
                gemv("head_logits", "table", dims.vocab, dims.d_model, operand, 0, "logits_raw", max_rows),
                each("result_output", dims.vocab, tap("logits"), softCap),
            };

        /// The reference names the weighted norm `result_norm`.
        fn resultNorm(b: anytype, token: u32, idx: u32) void {
            b.reg("result_norm", token)[idx] = b.reg("head_x", token)[idx];
        }

        /// `cap tanh(logit / cap)`; the reference multiplies by the reciprocal.
        fn softCap(b: anytype, token: u32, idx: u32) void {
            b.reg("logits", token)[idx] = mathx.tanh(b.reg("logits_raw", token)[idx] * (1.0 / dims.logit_softcap)) * dims.logit_softcap;
        }
    };
}
