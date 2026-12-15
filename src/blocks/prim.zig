//! Model-independent phase builders and kernel primitives shared across block
//! families: phase wrappers (`each`, `byWarp`, ...), operand quantisation and
//! shared-memory staging, and dense matrix-vector products (`gemv`, `gemvSet`,
//! `floatGemv`).
//!
//! Shared by host and device code: no allocator, no OS.

const std = @import("std");
const quant = @import("quant");
const model = @import("model");
const desc = model.desc;

/// A phase that runs `body(b, token, index)` for `count` indices per token row.
pub fn each(comptime name: []const u8, comptime count: u32, comptime output: ?desc.Output, comptime body: anytype) desc.Phase {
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
pub fn byWarp(comptime name: []const u8, comptime count: u32, comptime output: ?desc.Output, comptime part: anytype, comptime store: anytype) desc.Phase {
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
pub fn byWarpSums(comptime name: []const u8, comptime count: u32, comptime sums: u32, comptime parts: anytype, comptime stores: anytype) desc.Phase {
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
pub fn byWarpThen(comptime name: []const u8, comptime count: u32, comptime output: ?desc.Output, comptime part: anytype, comptime store: anytype, comptime after: anytype) desc.Phase {
    const impl = struct {
        fn afterOf(_: anytype, b: anytype, item: u32, member: u32, total: f32) void {
            after(b, item / count, item % count, member, total);
        }
    };
    var phase = byWarp(name, count, output, part, store);
    phase.after = impl.afterOf;
    return phase;
}

/// `byWarp` followed by a second warp reduction consuming the first sum
/// (`after_part` → `after_store`) in the same kernel without a global barrier.
pub fn byWarpThenReduce(
    comptime name: []const u8,
    comptime count: u32,
    comptime output: ?desc.Output,
    comptime part: anytype,
    comptime store: anytype,
    comptime after_part: anytype,
    comptime after_store: anytype,
) desc.Phase {
    const impl = struct {
        fn afterPartOf(_: anytype, b: anytype, item: u32, member: u32, total: f32) f32 {
            return after_part(b, item / count, item % count, member, total);
        }
        fn afterStoreOf(_: anytype, b: anytype, item: u32, total: f32) void {
            after_store(b, item / count, item % count, total);
        }
    };
    var phase = byWarp(name, count, output, part, store);
    phase.afterPart = impl.afterPartOf;
    phase.afterStore = impl.afterStoreOf;
    return phase;
}

/// `phase`, asking for a grid of its own: `desc.pack` does not put it in a
/// sequence. For the kernels that read megabytes or want every SM.
pub fn alone(comptime phase: desc.Phase) desc.Phase {
    var out = phase;
    out.own_grid = true;
    return out;
}

/// What lane `member` contributes to the sum of squares of `len` elements.
pub inline fn squaresPart(vector: anytype, comptime len: u32, member: u32) f32 {
    return floatRowPart(vector, vector, len, member);
}

/// What lane `member` contributes to the product of two F32 rows of `len`
/// elements that start on 16-byte boundaries (rows of a tensor, entries of a
/// register): with wide loads when the length allows.
pub inline fn floatRowPart(row: anytype, x: anytype, comptime len: u32, member: u32) f32 {
    return if (comptime quant.float.wideFits(len)) quant.float.rowPartWide(row, x, len, member) else quant.float.rowPart(f32, row, x, len, member);
}

/// The register a phase leaves its result in, for validation.
pub fn tap(comptime register: []const u8) desc.Output {
    return .{ .register = register };
}

/// Same, for one entry of a register with several.
pub fn tapOf(comptime register: []const u8, comptime entry: u32) desc.Output {
    return .{ .register = register, .entry = entry };
}

/// The address space of a pointer type: on the device it must be carried
/// along so that loads are `LDG` and not generic.
pub fn spaceOf(comptime Pointer: type) std.lang.AddressSpace {
    return @typeInfo(Pointer).pointer.attrs.@"addrspace" orelse .generic;
}

/// `ptr` as a pointer to elements of `T`, same address space.
pub inline fn view(comptime T: type, ptr: anytype) [*]addrspace(spaceOf(@TypeOf(ptr))) const T {
    return @ptrCast(@alignCast(ptr));
}

/// `1 / sqrt(mean(v^2) + eps)` from the sum of the squares of `len` elements
/// (summed in the canonical lane order).
pub inline fn rmsScale(squares: f32, comptime len: u32, comptime eps: f32) f32 {
    return 1.0 / @sqrt(squares / @as(f32, @floatFromInt(len)) + eps);
}

/// Factor that brings a vector down to an L2 norm of at most `threshold`,
/// from the sum of its squares (the reference's `clip`: norm + 1e-6, factor
/// clamped to [0, 1]).
pub inline fn clipFactor(squares: f32, comptime threshold: f32) f32 {
    const norm = @sqrt(squares) + 1e-6;
    return @min(@max(threshold / norm, 0.0), 1.0);
}

/// A 16-bit operand in three registers: 8 words, a scale and an integer sum
/// per 16-element sub-block. The registers may hold several operands, one per
/// entry.
pub const Operand = struct {
    words: []const u8,
    scales: []const u8,
    sums: []const u8,
};

/// Entry `entry` of a register as elements of `T`.
pub inline fn entryAs(comptime T: type, b: anytype, comptime name: []const u8, token: u32, entry: u32) [*]addrspace(spaceOf(@TypeOf(b.reg(name, token)))) T {
    return @ptrCast(b.regEntry(name, token, entry));
}

/// Bytes of scratch memory a staged operand of `subs` sub-blocks takes: its
/// words, then its scales, then its sums.
pub fn stagedBytes(comptime subs: u32) u32 {
    return subs * (quant.act.words + 2) * 4;
}

/// Each lane of a CTA copies its share of a quantised operand to the CTA's
/// scratch memory: `subs` sub-blocks of words, then their scales, then their
/// sums. The rows of the CTA then read it there. Read from global memory,
/// the operand is the same few kilobytes for every row, each lane at its own
/// place: 32 cache lines for one load of a warp, and 9 of the 14 loads a
/// thread makes per 16 weights of a dense row (SASS, architecture.md
/// section 21).
///
/// The three parts are contiguous in the scratch memory and are copied as
/// one list of 16-byte pieces, one load and one store each. A CTA of the
/// staged products has more lanes than the operand has pieces, so a lane
/// makes one trip to global memory at most; word by word, a lane stored each
/// word before it loaded the next, up to five trips one after the other.
pub inline fn stageOperand(x: anytype, words: anytype, scales: anytype, sums: anytype, comptime subs: u32) void {
    stageOperandAt(x, 0, words, scales, sums, subs);
}

/// Quantises `subs` sub-blocks of `src` F32 directly into the CTA's scratch
/// memory (in the same layout as `stageOperand`), eliminating a separate
/// `quantise` phase and its HBM round-trip.
pub inline fn stageQuantised(x: anytype, src: anytype, comptime subs: u32) void {
    var sub = x.lane;
    while (sub < subs) : (sub += x.lanes) {
        quant.act.quantizeSub(
            quant.rows.act_order,
            src + sub * quant.act.sub_elems,
            x.staged(u32, 0) + sub * quant.act.words,
            &x.staged(f32, subs * quant.act.words * 4)[sub],
            &x.staged(i32, subs * (quant.act.words + 1) * 4)[sub],
        );
    }
}

/// `stageOperand` from byte `at` of the scratch memory: a CTA that works for
/// several token rows stages their operands one behind the other.
pub inline fn stageOperandAt(x: anytype, comptime at: usize, words: anytype, scales: anytype, sums: anytype, comptime subs: u32) void {
    const act_words = quant.act.words;
    // Registers start on a multiple of 256 bytes and their entries are whole
    // pieces when the sub-blocks come by four.
    comptime std.debug.assert(subs % 4 == 0 and act_words % 4 == 0);
    const space = comptime @typeInfo(@TypeOf(words)).pointer.attrs.@"addrspace" orelse .generic;
    const Piece = @Vector(4, u32);
    const word_pieces = subs * act_words / 4;
    const scale_pieces = subs / 4;
    const staged = x.staged(Piece, at);
    var index = x.lane;
    while (index < word_pieces + 2 * scale_pieces) : (index += x.lanes) {
        const address = if (index < word_pieces)
            @intFromPtr(words) + @as(usize, index) * @sizeOf(Piece)
        else if (index < word_pieces + scale_pieces)
            @intFromPtr(scales) + @as(usize, index - word_pieces) * @sizeOf(Piece)
        else
            @intFromPtr(sums) + @as(usize, index - word_pieces - scale_pieces) * @sizeOf(Piece);
        const piece: *align(16) addrspace(space) const Piece = @ptrFromInt(address);
        staged[index] = piece.*;
    }
}

/// `stageOperand` for the `count` operands of a step of several token rows,
/// one behind the other in the scratch memory (`bytes` apart): a lane loads
/// its piece of every operand before it stores any. One after the other,
/// each operand was a trip to memory of its own for the lane, the load of
/// the next one issued when the store of the one before had its value (SASS
/// of the four-sum `attn_dense`, architecture.md section 43). The operands
/// of rows the step does not have are copied too: they are in the
/// registers, the rows' products do not read them, and a test in front of
/// each load would put the trips back one behind the other.
pub inline fn stageOperands(x: anytype, comptime count: u32, comptime bytes: usize, words: anytype, scales: anytype, sums: anytype, comptime subs: u32) void {
    const act_words = quant.act.words;
    comptime std.debug.assert(subs % 4 == 0 and act_words % 4 == 0);
    const space = comptime @typeInfo(@TypeOf(words[0])).pointer.attrs.@"addrspace" orelse .generic;
    const Piece = @Vector(4, u32);
    const word_pieces = subs * act_words / 4;
    const scale_pieces = subs / 4;
    var index = x.lane;
    while (index < word_pieces + 2 * scale_pieces) : (index += x.lanes) {
        var pieces: [count]Piece = undefined;
        inline for (0..count) |which| {
            const address = if (index < word_pieces)
                @intFromPtr(words[which]) + @as(usize, index) * @sizeOf(Piece)
            else if (index < word_pieces + scale_pieces)
                @intFromPtr(scales[which]) + @as(usize, index - word_pieces) * @sizeOf(Piece)
            else
                @intFromPtr(sums[which]) + @as(usize, index - word_pieces - scale_pieces) * @sizeOf(Piece);
            const piece: *align(16) addrspace(space) const Piece = @ptrFromInt(address);
            pieces[which] = piece.*;
        }
        quant.float.loadsIssued();
        inline for (0..count) |which| x.staged(Piece, which * bytes)[index] = pieces[which];
    }
}

/// Phase that quantises entry `source_entry` of register `source` (`elems`
/// elements) to 16 bits in natural order, into entry `entry` of `operand`.
pub fn quantise(comptime name: []const u8, comptime source: []const u8, comptime source_entry: u32, comptime elems: u32, comptime operand: Operand, comptime entry: u32) desc.Phase {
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
pub fn warpsPerCta(comptime count: u32) u32 {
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
/// memory (`stageOperand`). A CTA holds rows of one token only: the row
/// count is padded to whole CTAs with rows that compute nothing.
pub fn gemv(comptime name: []const u8, comptime field: []const u8, comptime rows: u32, comptime elems: u32, comptime operand: Operand, comptime entry: u32, comptime out: []const u8, comptime max_rows: u32) desc.Phase {
    const subs = elems / quant.act.sub_elems;
    const per_cta: u32 = if (max_rows > 4) @as(u32, @min(warpsPerCta(rows), @as(u32, 8))) else if (rows >= dense_one_cta_min_rows) 32 else warpsPerCta(rows);
    const padded = (rows + per_cta - 1) / per_cta * per_cta;
    const staged = rows >= dense_stage_min_rows;
    const impl = struct {
        fn items(token_rows: u32) u32 {
            return token_rows * padded;
        }
        fn prepare(x: anytype, b: anytype, first: u32) void {
            const token = first / padded;
            stageOperand(x, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry), subs);
        }
        fn part(x: anytype, b: anytype, item: u32, member: u32) f32 {
            const row = item % padded;
            if (row >= rows) return 0;
            const fmt = comptime @TypeOf(b).format(field);
            const bytes = b.tensor(field) + @as(u64, row) * comptime fmt.deviceBytes(elems, 1);
            if (!staged) {
                const token = item / padded;
                return quant.rows.formatRowPart(fmt, bytes, elems, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry), member);
            }
            return quant.rows.formatRowPart(fmt, bytes, elems, x.staged(u32, 0), x.staged(f32, subs * quant.act.words * 4), x.staged(i32, subs * (quant.act.words + 1) * 4), member);
        }
        fn store(_: anytype, b: anytype, item: u32, total: f32) void {
            const row = item % padded;
            if (row < rows) b.reg(out, item / padded)[row] = total;
        }
    };
    // With several token rows per step: a warp is a weight row for all of
    // them, as in `gemvSet`.
    const staged_bytes = stagedBytes(subs);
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
            stageOperands(x, max_rows, staged_bytes, words, scales, sums, subs);
        }
        fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
            var sums: @Vector(4, f32) = @splat(0);
            if (item >= rows) return sums;
            const fmt = comptime @TypeOf(b).format(field);
            const bytes = b.tensor(field) + @as(u64, item) * comptime fmt.deviceBytes(elems, 1);
            const share = quant.rows.formatRowLoad(fmt, bytes, elems, member);
            const live = b.step().rows;
            inline for (0..max_rows) |token| {
                if (token < live) sums[token] = if (staged)
                    quant.rows.formatRowUse(fmt, bytes, elems, share, x.staged(u32, token * staged_bytes), x.staged(f32, token * staged_bytes + subs * quant.act.words * 4), x.staged(i32, token * staged_bytes + subs * (quant.act.words + 1) * 4), member)
                else
                    quant.rows.formatRowUse(fmt, bytes, elems, share, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry), member);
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
        fn batchParts(x: anytype, b: anytype, item: u32, member: u32, out_vals: [*]f32) void {
            inline for (0..max_rows) |token| out_vals[token] = 0;
            if (item >= rows) return;
            const fmt = comptime @TypeOf(b).format(field);
            const bytes = b.tensor(field) + @as(u64, item) * comptime fmt.deviceBytes(elems, 1);
            const share = quant.rows.formatRowLoad(fmt, bytes, elems, member);
            const live = b.step().rows;
            inline for (0..max_rows) |token| {
                if (token < live) out_vals[token] = if (staged)
                    quant.rows.formatRowUse(fmt, bytes, elems, share, x.staged(u32, token * staged_bytes), x.staged(f32, token * staged_bytes + subs * quant.act.words * 4), x.staged(i32, token * staged_bytes + subs * (quant.act.words + 1) * 4), member)
                else
                    quant.rows.formatRowUse(fmt, bytes, elems, share, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry), member);
            }
        }
        fn batchStores(_: anytype, b: anytype, item: u32, totals: [*]const f32) void {
            if (item >= rows) return;
            const live = b.step().rows;
            inline for (0..max_rows) |token| {
                if (token < live) b.reg(out, token)[item] = totals[token];
            }
        }
    };
    if (max_rows > 8) @compileError("gemv supports up to 8 token rows per step");
    if (max_rows > 4) return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .width = quant.float.row_lanes,
        .items = shared.items,
        .sums = max_rows,
        .batchParts = shared.batchParts,
        .batchStores = shared.batchStores,
        .scratch_bytes = if (staged) max_rows * staged_bytes else 0,
        .prepare = if (staged) shared.prepare else null,
        .own_grid = true,
    };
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
pub const Dense = struct {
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
pub fn gemvSet(comptime name: []const u8, comptime set: []const Dense, comptime elems: u32, comptime operand: Operand, comptime max_rows: u32) desc.Phase {
    const subs = elems / quant.act.sub_elems;
    const warps_eff: u32 = if (max_rows > 4) 8 else set_warps;
    // First padded row of each product, then the total.
    const starts: [set.len + 1]u32 = blk: {
        var out: [set.len + 1]u32 = undefined;
        var next: u32 = 0;
        for (set, 0..) |dense, which| {
            out[which] = next;
            next += (dense.rows + warps_eff - 1) / warps_eff * warps_eff;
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
            stageOperand(x, entryAs(u32, b, operand.words, token, entry), b.regEntry(operand.scales, token, entry), entryAs(i32, b, operand.sums, token, entry), subs);
        }
        fn part(x: anytype, b: anytype, item: u32, member: u32) f32 {
            const row = item % padded;
            inline for (set, 0..) |dense, which| {
                if (row >= starts[which] and row < starts[which + 1]) {
                    const local = row - starts[which];
                    if (local >= dense.rows) return 0;
                    const fmt = comptime @TypeOf(b).format(dense.field);
                    const bytes = b.tensor(dense.field) + @as(u64, local) * comptime fmt.deviceBytes(elems, 1);
                    return quant.rows.formatRowPart(fmt, bytes, elems, x.staged(u32, 0), x.staged(f32, subs * quant.act.words * 4), x.staged(i32, subs * (quant.act.words + 1) * 4), member);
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
    const staged = stagedBytes(subs);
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
            stageOperands(x, max_rows, staged, words, scales, sums, subs);
        }
        fn parts(x: anytype, b: anytype, item: u32, member: u32) @Vector(4, f32) {
            var out: @Vector(4, f32) = @splat(0);
            inline for (set, 0..) |dense, which| {
                if (item >= starts[which] and item < starts[which + 1]) {
                    const local = item - starts[which];
                    if (local >= dense.rows) return out;
                    const fmt = comptime @TypeOf(b).format(dense.field);
                    const bytes = b.tensor(dense.field) + @as(u64, local) * comptime fmt.deviceBytes(elems, 1);
                    const share = quant.rows.formatRowLoad(fmt, bytes, elems, member);
                    const live = b.step().rows;
                    inline for (0..max_rows) |token| {
                        if (token < live) out[token] = quant.rows.formatRowUse(fmt, bytes, elems, share, x.staged(u32, token * staged), x.staged(f32, token * staged + subs * quant.act.words * 4), x.staged(i32, token * staged + subs * (quant.act.words + 1) * 4), member);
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
        fn batchParts(x: anytype, b: anytype, item: u32, member: u32, out_vals: [*]f32) void {
            inline for (0..max_rows) |token| out_vals[token] = 0;
            inline for (set, 0..) |dense, which| {
                if (item >= starts[which] and item < starts[which + 1]) {
                    const local = item - starts[which];
                    if (local >= dense.rows) return;
                    const fmt = comptime @TypeOf(b).format(dense.field);
                    const bytes = b.tensor(dense.field) + @as(u64, local) * comptime fmt.deviceBytes(elems, 1);
                    const share = quant.rows.formatRowLoad(fmt, bytes, elems, member);
                    const live = b.step().rows;
                    inline for (0..max_rows) |token| {
                        if (token < live) out_vals[token] = quant.rows.formatRowUse(fmt, bytes, elems, share, x.staged(u32, token * staged), x.staged(f32, token * staged + subs * quant.act.words * 4), x.staged(i32, token * staged + subs * (quant.act.words + 1) * 4), member);
                    }
                }
            }
        }
        fn batchStores(_: anytype, b: anytype, item: u32, totals: [*]const f32) void {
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
    if (max_rows > 8) @compileError("gemvSet supports up to 8 token rows per step");
    if (max_rows > 4) return .{
        .name = name,
        .lanes = quant.float.row_lanes * warps_eff,
        .width = quant.float.row_lanes,
        .items = shared.items,
        .sums = max_rows,
        .batchParts = shared.batchParts,
        .batchStores = shared.batchStores,
        .scratch_bytes = max_rows * staged,
        .prepare = shared.prepare,
        .own_grid = true,
    };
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
pub fn floatGemv(comptime name: []const u8, comptime field: []const u8, comptime rows: u32, comptime elems: u32, comptime source: []const u8, comptime source_entry: u32, comptime out: []const u8, comptime output: ?desc.Output) desc.Phase {
    const impl = struct {
        fn part(b: anytype, token: u32, idx: u32, member: u32) f32 {
            const x = b.regEntry(source, token, source_entry);
            const row_off: u64 = @as(u64, idx) * elems;
            return switch (comptime @TypeOf(b).format(field)) {
                .f32 => floatRowPart(b.tensor(field) + row_off, x, elems, member),
                .bf16 => if (comptime quant.float.wideFits(elems))
                    quant.float.rowPartWideBf16(view(u16, b.tensor(field)) + row_off, x, elems, member)
                else
                    quant.float.rowPart(u16, view(u16, b.tensor(field)) + row_off, x, elems, member),
                else => |format| @compileError("floatGemv on " ++ @tagName(format)),
            };
        }
        fn store(b: anytype, token: u32, idx: u32, total: f32) void {
            b.reg(out, token)[idx] = total;
        }
    };
    return byWarp(name, rows, output, impl.part, impl.store);
}

/// Multi-row `floatGemv` (`max_rows` in 1..8): when `max_rows > 1`, loads each
/// BF16/F32 weight row once across all live token rows (zero SMEM, bit-exact
/// with `floatGemv`).
pub fn floatGemvShared(comptime name: []const u8, comptime field: []const u8, comptime rows: u32, comptime elems: u32, comptime source: []const u8, comptime source_entry: u32, comptime out: []const u8, comptime output: ?desc.Output, comptime max_rows: u32) desc.Phase {
    if (max_rows <= 1) return floatGemv(name, field, rows, elems, source, source_entry, out, output);
    comptime std.debug.assert(max_rows <= 8);
    const per_cta = warpsPerCta(rows);
    const shared = struct {
        fn items(_: u32) u32 {
            return rows;
        }
        fn parts(_: anytype, b: anytype, idx: u32, member: u32) @Vector(4, f32) {
            var xs: [max_rows]@TypeOf(b.regEntry(source, 0, source_entry)) = undefined;
            inline for (0..max_rows) |token| xs[token] = b.regEntry(source, token, source_entry);
            const live = b.step().rows;
            const res = switch (comptime @TypeOf(b).format(field)) {
                .f32 => quant.float.rowPartsWideWave(max_rows, 16, b.tensor(field) + @as(u64, idx) * elems, xs, live, elems, member),
                .bf16 => quant.float.rowPartsWideBf16(max_rows, view(u16, b.tensor(field)) + @as(u64, idx) * elems, xs, live, elems, member),
                else => |format| @compileError("floatGemvShared on " ++ @tagName(format)),
            };
            var vec: @Vector(4, f32) = @splat(0);
            inline for (0..max_rows) |token| vec[token] = res[token];
            return vec;
        }
        fn stores(_: anytype, b: anytype, idx: u32, totals: @Vector(4, f32)) void {
            const live = b.step().rows;
            inline for (0..max_rows) |token| {
                if (token < live) b.reg(out, token)[idx] = totals[token];
            }
        }
        fn batchParts(_: anytype, b: anytype, idx: u32, member: u32, out_vals: [*]f32) void {
            var xs: [max_rows]@TypeOf(b.regEntry(source, 0, source_entry)) = undefined;
            inline for (0..max_rows) |token| xs[token] = b.regEntry(source, token, source_entry);
            const live = b.step().rows;
            const res = switch (comptime @TypeOf(b).format(field)) {
                .f32 => quant.float.rowPartsWideWave(max_rows, 16, b.tensor(field) + @as(u64, idx) * elems, xs, live, elems, member),
                .bf16 => quant.float.rowPartsWideBf16(max_rows, view(u16, b.tensor(field)) + @as(u64, idx) * elems, xs, live, elems, member),
                else => |format| @compileError("floatGemvShared on " ++ @tagName(format)),
            };
            inline for (0..max_rows) |token| out_vals[token] = res[token];
        }
        fn batchStores(_: anytype, b: anytype, idx: u32, totals: [*]const f32) void {
            const live = b.step().rows;
            inline for (0..max_rows) |token| {
                if (token < live) b.reg(out, token)[idx] = totals[token];
            }
        }
    };
    if (max_rows > 4) return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .width = quant.float.row_lanes,
        .items = shared.items,
        .sums = max_rows,
        .batchParts = shared.batchParts,
        .batchStores = shared.batchStores,
        .output = output,
        .own_grid = true,
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .width = quant.float.row_lanes,
        .items = shared.items,
        .sums = max_rows,
        .parts = shared.parts,
        .stores = shared.stores,
        .output = output,
        .own_grid = true,
    };
}
