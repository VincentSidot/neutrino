//! IQ4_NL and IQ4_XS: 4-bit indices into a fixed non-linear codebook.
//!
//! Both formats store, per element, a nibble that indexes `codebook`
//! (ggml `kvalues_iq4nl`, `ggml/src/ggml-common.h`, llama.cpp 690b87d88).
//! Within a run of 32 elements, byte `j` of the 16 index bytes holds element
//! `j` in its low nibble and element `j + 16` in its high nibble.
//!
//! IQ4_NL (ggml `block_iq4_nl`, 18 bytes, 32 elements):
//!
//!   bytes 0 .. 2    d, F16 scale
//!   bytes 2 .. 18   indices
//!
//! value = `d * codebook[index]` in float (`dequantize_row_iq4_nl`,
//! `ggml/src/ggml-quants.c`). On the device: the `q8_0_rows` layout, the
//! codebook entries as i8 weights and `d` as the F16 scale, without loss.
//!
//! IQ4_XS (ggml `block_iq4_xs`, 136 bytes, 256 elements in 8 runs of 32):
//!
//!   bytes 0 .. 2      d, F16 super-block scale
//!   bytes 2 .. 4      scales_h, little-endian u16: bits `2 r .. 2 r + 1` are
//!                     the high 2 bits of run `r`'s scale
//!   bytes 4 .. 8      scales_l: byte `r / 2`, nibble `r % 2` (low first), is
//!                     the low 4 bits of run `r`'s scale
//!   bytes 8 .. 136    indices, 16 bytes per run
//!
//! The 6-bit scale `ls` gives the run scale `dl = d * (ls - 32)`, a float
//! product rounded once, and value = `dl * codebook[index]`
//! (`dequantize_row_iq4_xs`). On the device: the `i8s32_rows` layout, the
//! codebook entries as i8 weights and `dl`, exactly as ggml computes it, as
//! the F32 scale of the run.
//!
//! Shared by host and device code.

const std = @import("std");
const builtin = @import("builtin");
const act = @import("act.zig");
const float = @import("float.zig");
const group = @import("group.zig");

const on_device = builtin.cpu.arch == .nvptx64;

/// Lanes that share one row in the canonical IQ4_XS dot product.
pub const row_lanes = 32;
/// Order in which the operand of an IQ4_XS product is quantised.
pub const act_order: act.Order = .natural;

fn spaceOf(comptime Pointer: type) std.lang.AddressSpace {
    return @typeInfo(Pointer).pointer.attrs.@"addrspace" orelse .generic;
}

inline fn permute(a: u32, b: u32, sel: u32) u32 {
    return asm volatile ("prmt.b32 %[out], %[a], %[b], %[sel];"
        : [out] "=r" (-> u32),
        : [a] "r" (a),
          [b] "r" (b),
          [sel] "r" (sel),
    );
}

/// Decodes four 4-bit indices stored in the low nibbles of the four bytes of
/// `nibbles` (each byte in 0..15) into four signed `codebook` bytes.
/// On sm_86: three `prmt.b32` table lookups in registers, zero memory traffic.
pub inline fn decode4(nibbles: u32) u32 {
    if (on_device) {
        // Pack the four byte-aligned nibbles into the low 16 bits for `prmt`.
        const paired = (nibbles & 0x000f000f) | ((nibbles & 0x0f000f00) >> 4);
        const codes = (paired & 0x00ff) | ((paired >> 8) & 0xff00);
        const idx = codes & 0x7777;
        // `codebook` bytes 0..3, 4..7, 8..11, 12..15 in little-endian u32 words.
        const c0_3: u32 = comptime std.mem.readInt(u32, @ptrCast(codebook[0..4]), .little);
        const c4_7: u32 = comptime std.mem.readInt(u32, @ptrCast(codebook[4..8]), .little);
        const c8_11: u32 = comptime std.mem.readInt(u32, @ptrCast(codebook[8..12]), .little);
        const c12_15: u32 = comptime std.mem.readInt(u32, @ptrCast(codebook[12..16]), .little);
        const low_half = permute(c0_3, c4_7, idx);
        const high_half = permute(c8_11, c12_15, idx);
        return permute(low_half, high_half, 0x3210 | ((codes & 0x8888) >> 1));
    }
    var out: u32 = 0;
    inline for (0..4) |idx| {
        const code = (nibbles >> (8 * idx)) & 0x0f;
        const value: u8 = @bitCast(codebook[code]);
        out |= @as(u32, value) << (8 * idx);
    }
    return out;
}

/// Loads 16 bytes (one 32-element run of nibbles) from a repacked SoA IQ4_XS
/// row: one `LDG.E.128` when row stride is 16-byte aligned (even block count,
/// e.g. `elems = 512, 1024, 2048`), two `LDG.E.64` otherwise (e.g. `2304`).
inline fn loadRunXs(row: anytype, comptime elems: u32, global_run: usize) [4]u32 {
    const space = comptime spaceOf(@TypeOf(row));
    const blocks: usize = comptime elems / xs_block_elems;
    const ptr = row + global_run * 16;
    if (comptime (blocks * xs_block_bytes) % 16 == 0) {
        const Wide16 = *align(16) addrspace(space) const @Vector(4, u32);
        const v = @as(Wide16, @ptrCast(@alignCast(ptr))).*;
        return .{ v[0], v[1], v[2], v[3] };
    }
    const Wide8 = *align(8) addrspace(space) const @Vector(2, u32);
    const lo = @as(Wide8, @ptrCast(@alignCast(ptr))).*;
    const hi = @as(Wide8, @ptrCast(@alignCast(ptr + 8))).*;
    return .{ lo[0], lo[1], hi[0], hi[1] };
}

/// Loads one 8-byte block header from a repacked SoA IQ4_XS row (`[128*B .. 136*B)`).
inline fn loadHeaderXs(row: anytype, comptime elems: u32, block: usize) @Vector(2, u32) {
    const space = comptime spaceOf(@TypeOf(row));
    const Wide8 = *align(8) addrspace(space) const @Vector(2, u32);
    const blocks: usize = comptime elems / xs_block_elems;
    return @as(Wide8, @ptrCast(@alignCast(row + 128 * blocks + block * 8))).*;
}

/// Loads one 16-element sub-block (4 words of 4 nibbles) and its 8-byte block
/// header from a repacked SoA IQ4_XS row (`136 * B` bytes = `0` overhead vs GGUF):
/// - `[0 .. 128*B)`: `qs` (16 bytes per 32-elem run, 16-byte aligned for even `B`)
/// - `[128*B .. 136*B)`: `headers` (8 bytes per 256-elem block, 8-byte aligned)
const SubXs = struct {
    header: @Vector(2, u32),
    qs: [4]u32,
};

inline fn loadSubXs(row: anytype, comptime elems: u32, sub: u32) SubXs {
    const block: usize = sub / 16;
    const global_run: usize = sub / 2;
    return .{
        .header = loadHeaderXs(row, elems, block),
        .qs = loadRunXs(row, elems, global_run),
    };
}

inline fn unpackSubXs(raw: SubXs, sub: u32) struct { weights: [4]u32, scale: f32 } {
    const run: u5 = @intCast((sub % 16) / 2);
    const high_nibble = (sub & 1) != 0;
    const shift: u5 = if (high_nibble) 4 else 0;
    var weights: [4]u32 = undefined;
    inline for (0..4) |grp| weights[grp] = decode4((raw.qs[grp] >> shift) & 0x0f0f0f0f);

    const hdr0 = raw.header[0];
    const hdr1 = raw.header[1];
    const delta: f32 = @as(f16, @bitCast(@as(u16, @truncate(hdr0))));
    const scales_h: u16 = @truncate(hdr0 >> 16);
    const low: u32 = (hdr1 >> (4 * run)) & 0x0f;
    const high: u32 = (scales_h >> @intCast(2 * @as(u32, run))) & 3;
    const scale_code: i32 = @intCast(low | (high << 4));
    return .{ .weights = weights, .scale = delta * @as(f32, @floatFromInt(scale_code - 32)) };
}

/// A lane's loaded share of a repacked SoA IQ4_XS row, reusable across token rows.
pub fn RowShareXs(comptime elems: u32) type {
    const most = (elems / act.sub_elems + row_lanes - 1) / row_lanes;
    return struct { weights: [most][4]u32, scales: [most]f32 };
}

/// Loads lane `member`'s share of a repacked SoA IQ4_XS row (all memory requests
/// issued together before unpacking).
pub inline fn rowLoadXs(row: anytype, comptime elems: u32, member: u32) RowShareXs(elems) {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var raw: [most]SubXs = undefined;
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        raw[turn] = loadSubXs(row, elems, sub);
    }
    var share: RowShareXs(elems) = undefined;
    inline for (0..most) |turn| {
        const sub: u32 = @min(first + turn, sub_blocks - 1);
        const decoded = unpackSubXs(raw[turn], sub);
        share.weights[turn] = decoded.weights;
        share.scales[turn] = decoded.scale;
    }
    return share;
}

/// Computes lane `member`'s contribution from an already-loaded IQ4_XS share.
pub inline fn rowUseXs(comptime elems: u32, share: RowShareXs(elems), acts: anytype, act_scales: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    const first = member * sub_blocks / row_lanes;
    const end = (member + 1) * sub_blocks / row_lanes;
    const most = comptime (sub_blocks + row_lanes - 1) / row_lanes;
    var acc: f32 = 0;
    inline for (0..most) |turn| {
        const sub = first + turn;
        if ((comptime sub_blocks >= row_lanes and turn == 0) or sub < end) {
            acc = @mulAdd(f32, @floatFromInt(act.subSum(share.weights[turn], acts + sub * act.words)), share.scales[turn] * act_scales[sub], acc);
        }
    }
    return acc;
}

/// What lane `member` contributes to the dot product of one repacked SoA IQ4_XS
/// row with a quantised operand in `.natural` order.
/// Bit-identical to `rows.rowPart(.i8s32_rows, ...)` at 4.25 bpw instead of 9.
pub inline fn rowPartXs(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype, member: u32) f32 {
    const sub_blocks = elems / act.sub_elems;
    // Fast path for `elems == 2048` (`runs_per_lane == 2`, both runs in the same
    // 256-elem block): issue header + both `LDG.E.128` index runs upfront.
    if (comptime sub_blocks == 2 * row_lanes * 2) {
        const first_run = member * 2;
        const block: usize = first_run / 8;
        const run0: u5 = @intCast(first_run % 8);
        const hdr = loadHeaderXs(row, elems, block);
        const qs0 = loadRunXs(row, elems, first_run);
        const qs1 = loadRunXs(row, elems, first_run + 1);
        float.loadsIssued();

        const hdr0 = hdr[0];
        const hdr1 = hdr[1];
        const delta: f32 = @as(f16, @bitCast(@as(u16, @truncate(hdr0))));
        const scales_h: u16 = @truncate(hdr0 >> 16);

        var acc: f32 = 0;
        const qss = [2][4]u32{ qs0, qs1 };
        inline for (0..2) |step| {
            const run_words = qss[step];
            const run: u5 = run0 + @as(u5, @intCast(step));
            const low_s: u32 = (hdr1 >> (4 * run)) & 0x0f;
            const high_s: u32 = (scales_h >> @intCast(2 * @as(u32, run))) & 3;
            const scale = delta * @as(f32, @floatFromInt(@as(i32, @intCast(low_s | (high_s << 4))) - 32));
            const sub_lo = (first_run + @as(u32, @intCast(step))) * 2;
            var w_lo: [4]u32 = undefined;
            inline for (0..4) |grp| w_lo[grp] = decode4(run_words[grp] & 0x0f0f0f0f);
            acc = @mulAdd(f32, @floatFromInt(act.subSum(w_lo, acts + sub_lo * act.words)), scale * act_scales[sub_lo], acc);
            const sub_hi = sub_lo + 1;
            var w_hi: [4]u32 = undefined;
            inline for (0..4) |grp| w_hi[grp] = decode4((run_words[grp] >> 4) & 0x0f0f0f0f);
            acc = @mulAdd(f32, @floatFromInt(act.subSum(w_hi, acts + sub_hi * act.words)), scale * act_scales[sub_hi], acc);
        }
        return acc;
    }
    if (comptime sub_blocks % (2 * row_lanes) == 0) {
        const runs_per_lane = comptime sub_blocks / (2 * row_lanes);
        const first_run = member * runs_per_lane;
        var acc: f32 = 0;
        var cached_block: usize = std.math.maxInt(usize);
        var hdr0: u32 = 0;
        var hdr1: u32 = 0;
        var delta: f32 = 0;
        var scales_h: u16 = 0;
        inline for (0..runs_per_lane) |step| {
            const global_run = first_run + step;
            const block: usize = global_run / 8;
            const run: u5 = @intCast(global_run % 8);
            if (step == 0 or block != cached_block) {
                const hdr = loadHeaderXs(row, elems, block);
                hdr0 = hdr[0];
                hdr1 = hdr[1];
                delta = @as(f16, @bitCast(@as(u16, @truncate(hdr0))));
                scales_h = @truncate(hdr0 >> 16);
                cached_block = block;
            }
            const words = loadRunXs(row, elems, global_run);
            const low_s: u32 = (hdr1 >> (4 * run)) & 0x0f;
            const high_s: u32 = (scales_h >> @intCast(2 * @as(u32, run))) & 3;
            const scale = delta * @as(f32, @floatFromInt(@as(i32, @intCast(low_s | (high_s << 4))) - 32));

            const sub_lo = global_run * 2;
            var w_lo: [4]u32 = undefined;
            inline for (0..4) |grp| w_lo[grp] = decode4(words[grp] & 0x0f0f0f0f);
            acc = @mulAdd(f32, @floatFromInt(act.subSum(w_lo, acts + sub_lo * act.words)), scale * act_scales[sub_lo], acc);

            const sub_hi = sub_lo + 1;
            var w_hi: [4]u32 = undefined;
            inline for (0..4) |grp| w_hi[grp] = decode4((words[grp] >> 4) & 0x0f0f0f0f);
            acc = @mulAdd(f32, @floatFromInt(act.subSum(w_hi, acts + sub_hi * act.words)), scale * act_scales[sub_hi], acc);
        }
        return acc;
    }
    const share = rowLoadXs(row, elems, member);
    return rowUseXs(elems, share, acts, act_scales, member);
}

/// Multi-row `rowPartXs`: loads each repacked SoA IQ4_XS header and index run
/// once and applies the decoded codebook weights to every active token in
/// `row_mask` (`max_rows` in 1..4). Bit-identical to `rowPartXs`.
pub inline fn rowPartsXs(comptime max_rows: u32, row: anytype, comptime elems: u32, row_mask: u32, acts_ptrs: anytype, scales_ptrs: anytype, member: u32) @Vector(4, f32) {
    comptime std.debug.assert(max_rows >= 1 and max_rows <= 4);
    const sub_blocks = elems / act.sub_elems;
    var acc: @Vector(4, f32) = @splat(0);
    if (comptime sub_blocks == 2 * row_lanes * 2) {
        const first_run = member * 2;
        const block: usize = first_run / 8;
        const run0: u5 = @intCast(first_run % 8);
        const hdr = loadHeaderXs(row, elems, block);
        const qs0 = loadRunXs(row, elems, first_run);
        const qs1 = loadRunXs(row, elems, first_run + 1);
        float.loadsIssued();

        const hdr0 = hdr[0];
        const hdr1 = hdr[1];
        const delta: f32 = @as(f16, @bitCast(@as(u16, @truncate(hdr0))));
        const scales_h: u16 = @truncate(hdr0 >> 16);

        const qss = [2][4]u32{ qs0, qs1 };
        inline for (0..2) |step| {
            const run_words = qss[step];
            const run: u5 = run0 + @as(u5, @intCast(step));
            const low_s: u32 = (hdr1 >> (4 * run)) & 0x0f;
            const high_s: u32 = (scales_h >> @intCast(2 * @as(u32, run))) & 3;
            const scale = delta * @as(f32, @floatFromInt(@as(i32, @intCast(low_s | (high_s << 4))) - 32));
            const sub_lo = (first_run + @as(u32, @intCast(step))) * 2;
            var w_lo: [4]u32 = undefined;
            inline for (0..4) |grp| w_lo[grp] = decode4(run_words[grp] & 0x0f0f0f0f);
            inline for (0..max_rows) |token| {
                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                    acc[token] = @mulAdd(f32, @floatFromInt(act.subSum(w_lo, acts_ptrs[token] + sub_lo * act.words)), scale * scales_ptrs[token][sub_lo], acc[token]);
                }
            }
            const sub_hi = sub_lo + 1;
            var w_hi: [4]u32 = undefined;
            inline for (0..4) |grp| w_hi[grp] = decode4((run_words[grp] >> 4) & 0x0f0f0f0f);
            inline for (0..max_rows) |token| {
                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                    acc[token] = @mulAdd(f32, @floatFromInt(act.subSum(w_hi, acts_ptrs[token] + sub_hi * act.words)), scale * scales_ptrs[token][sub_hi], acc[token]);
                }
            }
        }
        return acc;
    }
    const share = rowLoadXs(row, elems, member);
    inline for (0..max_rows) |token| {
        if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
            acc[token] = rowUseXs(elems, share, acts_ptrs[token], scales_ptrs[token], member);
        }
    }
    return acc;
}

/// Dual-row pipelined `rowPartsXs` for fused MoE `gate + up` (`elems == 2048`):
/// issues both rows' headers and `LDG.E.128` index runs together (hiding DRAM
/// latency across `gate` and `up` in two balanced waves to stay under the
/// register occupancy ceiling). Bit-identical to calling `rowPartsXs` twice.
pub inline fn rowPartsXsPair(
    comptime max_rows: u32,
    gate_row: anytype,
    up_row: anytype,
    comptime elems: u32,
    row_mask: u32,
    acts_ptrs: anytype,
    scales_ptrs: anytype,
    member: u32,
) struct { gate: @Vector(4, f32), up: @Vector(4, f32) } {
    comptime std.debug.assert(max_rows >= 1 and max_rows <= 4);
    const sub_blocks = elems / act.sub_elems;
    if (comptime sub_blocks == 2 * row_lanes * 2) {
        const first_run = member * 2;
        const block: usize = first_run / 8;
        const run0: u5 = @intCast(first_run % 8);

        // Issue all 6 coalesced loads upfront (2x LDG.64 headers + 4x LDG.128 qs)
        // so both `gate` and `up` DRAM latency overlap into one memory round-trip.
        const g_hdr = loadHeaderXs(gate_row, elems, block);
        const u_hdr = loadHeaderXs(up_row, elems, block);
        const g_qs0 = loadRunXs(gate_row, elems, first_run);
        const u_qs0 = loadRunXs(up_row, elems, first_run);
        const g_qs1 = loadRunXs(gate_row, elems, first_run + 1);
        const u_qs1 = loadRunXs(up_row, elems, first_run + 1);
        float.loadsIssued();

        const g_delta: f32 = @as(f16, @bitCast(@as(u16, @truncate(g_hdr[0]))));
        const g_sh: u16 = @truncate(g_hdr[0] >> 16);
        const g_h1 = g_hdr[1];
        const u_delta: f32 = @as(f16, @bitCast(@as(u16, @truncate(u_hdr[0]))));
        const u_sh: u16 = @truncate(u_hdr[0] >> 16);
        const u_h1 = u_hdr[1];

        var g_acc: @Vector(4, f32) = @splat(0);
        var u_acc: @Vector(4, f32) = @splat(0);
        const g_qss = [2][4]u32{ g_qs0, g_qs1 };
        const u_qss = [2][4]u32{ u_qs0, u_qs1 };

        inline for (0..2) |step| {
            const run: u5 = run0 + @as(u5, @intCast(step));
            const g_low_s: u32 = (g_h1 >> (4 * run)) & 0x0f;
            const g_high_s: u32 = (g_sh >> @intCast(2 * @as(u32, run))) & 3;
            const g_scale = g_delta * @as(f32, @floatFromInt(@as(i32, @intCast(g_low_s | (g_high_s << 4))) - 32));
            const u_low_s: u32 = (u_h1 >> (4 * run)) & 0x0f;
            const u_high_s: u32 = (u_sh >> @intCast(2 * @as(u32, run))) & 3;
            const u_scale = u_delta * @as(f32, @floatFromInt(@as(i32, @intCast(u_low_s | (u_high_s << 4))) - 32));

            const sub_lo = (first_run + @as(u32, @intCast(step))) * 2;
            const sub_hi = sub_lo + 1;

            var gw_lo: [4]u32 = undefined;
            inline for (0..4) |grp| gw_lo[grp] = decode4(g_qss[step][grp] & 0x0f0f0f0f);
            inline for (0..max_rows) |token| {
                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                    g_acc[token] = @mulAdd(f32, @floatFromInt(act.subSum(gw_lo, acts_ptrs[token] + sub_lo * act.words)), g_scale * scales_ptrs[token][sub_lo], g_acc[token]);
                }
            }
            var gw_hi: [4]u32 = undefined;
            inline for (0..4) |grp| gw_hi[grp] = decode4((g_qss[step][grp] >> 4) & 0x0f0f0f0f);
            inline for (0..max_rows) |token| {
                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                    g_acc[token] = @mulAdd(f32, @floatFromInt(act.subSum(gw_hi, acts_ptrs[token] + sub_hi * act.words)), g_scale * scales_ptrs[token][sub_hi], g_acc[token]);
                }
            }

            var uw_lo: [4]u32 = undefined;
            inline for (0..4) |grp| uw_lo[grp] = decode4(u_qss[step][grp] & 0x0f0f0f0f);
            inline for (0..max_rows) |token| {
                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                    u_acc[token] = @mulAdd(f32, @floatFromInt(act.subSum(uw_lo, acts_ptrs[token] + sub_lo * act.words)), u_scale * scales_ptrs[token][sub_lo], u_acc[token]);
                }
            }
            var uw_hi: [4]u32 = undefined;
            inline for (0..4) |grp| uw_hi[grp] = decode4((u_qss[step][grp] >> 4) & 0x0f0f0f0f);
            inline for (0..max_rows) |token| {
                if ((row_mask & (@as(u32, 1) << @intCast(token))) != 0) {
                    u_acc[token] = @mulAdd(f32, @floatFromInt(act.subSum(uw_hi, acts_ptrs[token] + sub_hi * act.words)), u_scale * scales_ptrs[token][sub_hi], u_acc[token]);
                }
            }
        }
        return .{ .gate = g_acc, .up = u_acc };
    }
    return .{
        .gate = rowPartsXs(max_rows, gate_row, elems, row_mask, acts_ptrs, scales_ptrs, member),
        .up = rowPartsXs(max_rows, up_row, elems, row_mask, acts_ptrs, scales_ptrs, member),
    };
}

/// Canonical dot product of one verbatim IQ4_XS row with a 16-bit operand.
pub inline fn dotRowXs(row: anytype, comptime elems: u32, acts: anytype, act_scales: anytype) f32 {
    var parts: [row_lanes]f32 = undefined;
    for (&parts, 0..) |*part, member| part.* = rowPartXs(row, elems, acts, act_scales, @intCast(member));
    return group.sum(row_lanes, &parts);
}

/// ggml `kvalues_iq4nl`. Entries span -127 .. 113, so they fit in i8.
pub const codebook = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

/// Elements per IQ4_NL block.
pub const nl_block_elems = 32;
/// Bytes per IQ4_NL block in the file.
pub const nl_block_bytes = 18;
/// Elements per IQ4_XS block.
pub const xs_block_elems = 256;
/// Bytes per IQ4_XS block in the file.
pub const xs_block_bytes = 136;
/// Elements one IQ4_XS run scale covers.
pub const xs_run_elems = 32;

/// Codebook entries of a run of 32 elements from its 16 index bytes.
fn decodeRun(indices: *const [16]u8, weights: *[32]i8) void {
    for (indices, 0..) |pair, pos| {
        weights[pos] = codebook[pair & 0x0f];
        weights[pos + 16] = codebook[pair >> 4];
    }
}

/// 6-bit scale of run `run` (0 .. 7) of an IQ4_XS block, as ggml assembles
/// it: `((scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((scales_h >> 2*ib) & 3) << 4)`.
fn xsRunScale(bytes: *const [xs_block_bytes]u8, run: usize) i32 {
    const scales_h = std.mem.readInt(u16, bytes[2..4], .little);
    const low = (bytes[4 + run / 2] >> @intCast(4 * (run % 2))) & 0x0f;
    const high = (scales_h >> @intCast(2 * run)) & 3;
    return @as(i32, low) | @as(i32, high) << 4;
}

/// Scale of run `run` of an IQ4_XS block: ggml's `dl = d * (ls - 32)`, the
/// integer converted to float and the product rounded once.
fn xsRunFactor(bytes: *const [xs_block_bytes]u8, run: usize) f32 {
    const delta: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little)));
    return delta * @as(f32, @floatFromInt(xsRunScale(bytes, run) - 32));
}

/// Decodes whole IQ4_NL blocks in file layout to floats, exactly as ggml
/// does (`dequantize_row_iq4_nl`: `d * kvalues_iq4nl[index]`).
pub fn dequantizeNl(src: []const u8, out: []f32) void {
    std.debug.assert(src.len % nl_block_bytes == 0);
    std.debug.assert(out.len == src.len / nl_block_bytes * nl_block_elems);
    for (0..src.len / nl_block_bytes) |block| {
        const bytes = src[block * nl_block_bytes ..][0..nl_block_bytes];
        const delta: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little)));
        var weights: [nl_block_elems]i8 = undefined;
        decodeRun(bytes[2..18], &weights);
        for (weights, out[block * nl_block_elems ..][0..nl_block_elems]) |weight, *value| {
            value.* = delta * @as(f32, @floatFromInt(weight));
        }
    }
}

/// Converts one IQ4_NL row from the file layout to the `q8_0_rows` device
/// layout: codebook entries as i8, then one F16 scale (the file's bits) per
/// block.
pub fn unpackRowNl(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % nl_block_bytes == 0);
    const blocks = file_row.len / nl_block_bytes;
    const elems = blocks * nl_block_elems;
    std.debug.assert(device_row.len == elems + blocks * 2);
    for (0..blocks) |block| {
        const bytes = file_row[block * nl_block_bytes ..][0..nl_block_bytes];
        decodeRun(bytes[2..18], @ptrCast(device_row[block * nl_block_elems ..][0..nl_block_elems]));
        @memcpy(device_row[elems + 2 * block ..][0..2], bytes[0..2]);
    }
}

/// Decodes whole IQ4_XS blocks in file layout to floats, exactly as ggml
/// does (`dequantize_row_iq4_xs`: `dl * kvalues_iq4nl[index]`).
pub fn dequantizeXs(src: []const u8, out: []f32) void {
    std.debug.assert(src.len % xs_block_bytes == 0);
    std.debug.assert(out.len == src.len / xs_block_bytes * xs_block_elems);
    for (0..src.len / xs_block_bytes) |block| {
        const bytes = src[block * xs_block_bytes ..][0..xs_block_bytes];
        for (0..xs_block_elems / xs_run_elems) |run| {
            const factor = xsRunFactor(bytes, run);
            var weights: [xs_run_elems]i8 = undefined;
            decodeRun(bytes[8 + 16 * run ..][0..16], &weights);
            const dst = out[block * xs_block_elems + run * xs_run_elems ..][0..xs_run_elems];
            for (weights, dst) |weight, *value| value.* = factor * @as(f32, @floatFromInt(weight));
        }
    }
}

/// Repacks one IQ4_XS row from verbatim GGUF layout into coalesced SoA device
/// layout (`0` extra bytes, 100 % lossless):
/// - `[0 .. 128 * blocks)`: contiguous `qs` (16 bytes per 32-elem run, 16-byte
///   aligned for even block counts so warps issue coalesced `LDG.E.128`)
/// - `[128 * blocks .. 136 * blocks)`: contiguous 8-byte block headers
pub fn repackRowXs(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % xs_block_bytes == 0 and device_row.len == file_row.len);
    const blocks = file_row.len / xs_block_bytes;
    const hdr_base = 128 * blocks;
    for (0..blocks) |block| {
        const src = file_row[block * xs_block_bytes ..][0..xs_block_bytes];
        @memcpy(device_row[block * 128 ..][0..128], src[8..136]);
        @memcpy(device_row[hdr_base + block * 8 ..][0..8], src[0..8]);
    }
}

/// Converts one IQ4_XS row from the file layout to the `i8s32_rows` device
/// layout: codebook entries as i8, then one F32 scale per run of 32, ggml's
/// `dl` bit for bit.
pub fn unpackRowXs(file_row: []const u8, device_row: []u8) void {
    std.debug.assert(file_row.len % xs_block_bytes == 0);
    const blocks = file_row.len / xs_block_bytes;
    const elems = blocks * xs_block_elems;
    std.debug.assert(device_row.len == elems + elems / xs_run_elems * 4);
    const runs_per_block = xs_block_elems / xs_run_elems;
    for (0..blocks) |block| {
        const bytes = file_row[block * xs_block_bytes ..][0..xs_block_bytes];
        for (0..runs_per_block) |run| {
            const index = block * runs_per_block + run;
            decodeRun(bytes[8 + 16 * run ..][0..16], @ptrCast(device_row[index * xs_run_elems ..][0..xs_run_elems]));
            std.mem.writeInt(u32, device_row[elems + 4 * index ..][0..4], @bitCast(xsRunFactor(bytes, run)), .little);
        }
    }
}

test "IQ4_NL dequantize matches ggml on real rows" {
    const raw = @embedFile("testdata/iq4_nl.raw");
    const expected = @embedFile("testdata/iq4_nl.f32");
    const decoded = try std.testing.allocator.alloc(f32, raw.len / nl_block_bytes * nl_block_elems);
    defer std.testing.allocator.free(decoded);
    dequantizeNl(raw, decoded);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(decoded));
}

test "IQ4_XS dequantize matches ggml on real rows" {
    const raw = @embedFile("testdata/iq4_xs.raw");
    const expected = @embedFile("testdata/iq4_xs.f32");
    const decoded = try std.testing.allocator.alloc(f32, raw.len / xs_block_bytes * xs_block_elems);
    defer std.testing.allocator.free(decoded);
    dequantizeXs(raw, decoded);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(decoded));
}

test "IQ4_XS native dotRowXs matches unpacked i8s32_rows bit for bit" {
    const rows = @import("rows.zig");
    const raw = @embedFile("testdata/iq4_xs.raw");
    const elems = 2048;
    const row_bytes = elems / xs_block_elems * xs_block_bytes;
    const row_count = raw.len / row_bytes;
    try std.testing.expect(row_count >= 1);

    var prng: std.Random.DefaultPrng = .init(0x14_04_05);
    const random = prng.random();
    var x: [elems]f32 = undefined;
    for (&x) |*v| v.* = random.floatNorm(f32) * 0.5;
    const subs = elems / act.sub_elems;
    var acts: [subs * act.words]u32 = undefined;
    var act_scales: [subs]f32 = undefined;
    var act_sums: [subs]i32 = undefined;
    for (0..subs) |s| act.quantizeSub(.natural, x[s * act.sub_elems ..], acts[s * act.words ..], &act_scales[s], &act_sums[s]);

    var unpacked: [elems + elems / xs_run_elems * 4]u8 align(16) = undefined;
    var repacked: [row_bytes]u8 align(16) = undefined;
    for (0..@min(row_count, 8)) |r| {
        const raw_slice = raw[r * row_bytes ..][0..row_bytes];
        repackRowXs(raw_slice, &repacked);
        unpackRowXs(raw_slice, &unpacked);
        const unpacked_ptr: [*]const u8 = &unpacked;
        const rep_ptr: [*]const u8 = &repacked;
        const acts_ptr: [*]const u32 = &acts;
        const want = rows.dotRow(.i8s32_rows, unpacked_ptr, elems, acts_ptr, &act_scales, &act_sums);
        const got = dotRowXs(rep_ptr, elems, acts_ptr, &act_scales);
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }
}

test "IQ4_XS multi-row rowPartsXs and rowPartsXsPair match single-row rowPartXs bit for bit" {
    @setEvalBranchQuota(10_000);
    const raw = @embedFile("testdata/iq4_xs.raw");
    const elems = 2048;
    const row_bytes = elems / xs_block_elems * xs_block_bytes;
    var rep0: [row_bytes]u8 align(16) = undefined;
    var rep1: [row_bytes]u8 align(16) = undefined;
    repackRowXs(raw[0..row_bytes], &rep0);
    repackRowXs(raw[row_bytes .. 2 * row_bytes], &rep1);
    const rep0_ptr: [*]const u8 = &rep0;
    const rep1_ptr: [*]const u8 = &rep1;

    var prng: std.Random.DefaultPrng = .init(0x55_aa_12);
    const random = prng.random();
    const subs = elems / act.sub_elems;
    var acts: [3][subs * act.words]u32 = undefined;
    var scales: [3][subs]f32 = undefined;
    var sums: [3][subs]i32 = undefined;
    for (0..3) |tok| {
        var x: [elems]f32 = undefined;
        for (&x) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (0..subs) |s| act.quantizeSub(.natural, x[s * act.sub_elems ..], acts[tok][s * act.words ..], &scales[tok][s], &sums[tok][s]);
    }
    const acts_ptrs = [3][*]const u32{ &acts[0], &acts[1], &acts[2] };
    const scales_ptrs = [3][*]const f32{ &scales[0], &scales[1], &scales[2] };
    for ([_]u32{ 0b001, 0b010, 0b101, 0b111 }) |mask| {
        for (0..row_lanes) |member| {
            const got_arr: [4]f32 = rowPartsXs(3, rep0_ptr, elems, mask, acts_ptrs, scales_ptrs, @intCast(member));
            const pair = rowPartsXsPair(3, rep0_ptr, rep1_ptr, elems, mask, acts_ptrs, scales_ptrs, @intCast(member));
            const pair_g: [4]f32 = pair.gate;
            const pair_u: [4]f32 = pair.up;
            for (0..3) |tok| {
                const want0: f32 = if ((mask & (@as(u32, 1) << @intCast(tok))) != 0)
                    rowPartXs(rep0_ptr, elems, acts_ptrs[tok], scales_ptrs[tok], @intCast(member))
                else
                    0;
                const want1: f32 = if ((mask & (@as(u32, 1) << @intCast(tok))) != 0)
                    rowPartXs(rep1_ptr, elems, acts_ptrs[tok], scales_ptrs[tok], @intCast(member))
                else
                    0;
                try std.testing.expectEqual(@as(u32, @bitCast(want0)), @as(u32, @bitCast(got_arr[tok])));
                try std.testing.expectEqual(@as(u32, @bitCast(want0)), @as(u32, @bitCast(pair_g[tok])));
                try std.testing.expectEqual(@as(u32, @bitCast(want1)), @as(u32, @bitCast(pair_u[tok])));
            }
        }
    }
}
