//! Qwen4 batched prefill Tensor-Core intrinsics (`IMMA.16832`, `HMMA.16816`,
//! `TF32`), weight/activation SMEM staging, GEMM builders, `hcMixPrefill`,
//! and shared `PrefillCtx`.

const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant");
const mathx = @import("mathx");
const model = @import("model");
const desc = model.desc;
const prim = @import("../prim.zig");
const ops = @import("../ops/root.zig");
const family = @import("root.zig");
const sealkv = @import("sealkv.zig");

const Operand = prim.Operand;

/// Number of KV splits per QSA attention head during batched prefill.
pub const qsa_prefill_splits: u32 = if (desc.prefill_rows >= 512) 2 else 4;
/// Token rows scored per IMMA.16832 tile in QSA indexer prefill.
pub const idx_score_tile_rows: u32 = 64;
/// Max deduplicated 4-token SealKV pools staged per QSA layer in VRAM during
/// sparse `kv_host=true` prefill (`16,384` pools = `65,536` tokens = `40 MiB`, `#65`).
pub const kv_stage_max_pools_cap: u32 = 16384;

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn prefillExpertRow(
    comptime elastic: bool,
    b: anytype,
    comptime field: []const u8,
    expert: u32,
    row: u32,
    comptime exp_rows: u32,
    comptime row_bytes: u64,
) @TypeOf(b.tensor(field)) {
    return ops.moe.expertRow(b, field, expert, row, exp_rows, row_bytes, elastic);
}

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn view(comptime T: type, ptr: anytype) [*]addrspace(@typeInfo(@TypeOf(ptr)).pointer.attrs.@"addrspace" orelse .generic) const T {
    return @ptrCast(@alignCast(ptr));
}

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn rmsScale(sum_sq: f32, comptime len: u32, comptime eps: f32) f32 {
    return 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(len)) + eps);
}

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn fastExp2(val: f32) f32 {
    if (comptime builtin.cpu.arch == .nvptx64) {
        return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
            : [out] "=f" (-> f32),
            : [in] "f" (val),
        );
    }
    return @exp2(val);
}

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn quantI8(val: f32, inv_scale: f32) i8 {
    const clamped = std.math.clamp(@round(val * inv_scale), -127.0, 127.0);
    return @intFromFloat(clamped);
}

/// Single-instruction sm_86 Tensor Core INT8 matrix multiply-accumulate:
/// computes `8 x 8` signed 32-bit dot products over `K = 16` (`sub_elems = 16`)
/// (`IMMA.8816.S8.S8`). Lane `(group_id * 4 + tid)` provides `A[group_id, tid*4..+3]`
/// and `B[tid*4..+3, group_id]`, and receives `D[group_id, tid*2]` and
/// `D[group_id, tid*2 + 1]`.
pub inline fn imma8816(a: u32, b: u32) struct { d0: i32, d1: i32 } {
    var d0: i32 = undefined;
    var d1: i32 = undefined;
    const zero: i32 = 0;
    asm volatile ("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%[d0], %[d1]}, {%[a]}, {%[b]}, {%[c0], %[c1]};"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
        : [a] "r" (a),
          [b] "r" (b),
          [c0] "r" (zero),
          [c1] "r" (zero),
    );
    return .{ .d0 = d0, .d1 = d1 };
}

/// Single-instruction sm_86 Tensor Core INT8 matrix multiply-accumulate:
/// computes `16 x 8` signed 32-bit dot products over `K = 16` (`IMMA.16816.S8.S8`,
/// 2x M-density vs `m8n8k16`, sharing `B` across rows `group_id` and `group_id + 8`
/// to halve SMEM `LDS` traffic).
pub inline fn imma16816(a0: u32, a1: u32, b: u32) struct { d0: i32, d1: i32, d2: i32, d3: i32 } {
    var d0: i32 = undefined;
    var d1: i32 = undefined;
    var d2: i32 = undefined;
    var d3: i32 = undefined;
    const zero: i32 = 0;
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1]}, {%[b]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
          [d2] "=r" (d2),
          [d3] "=r" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [b] "r" (b),
          [c0] "r" (zero),
          [c1] "r" (zero),
          [c2] "r" (zero),
          [c3] "r" (zero),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Single-instruction `sm_86` Tensor Core INT8 matrix multiply-accumulate:
/// computes `16 x 8` signed 32-bit dot products over `K = 32` (`4096` MACs/op,
/// **4x Tensor Core throughput** vs `m8n8k16`, matching `Q8_0`/`Q5_K`/`Q4_K`/`IQ4_XS`
/// 32-element weight quantization blocks!).
pub inline fn imma16832(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) struct { d0: i32, d1: i32, d2: i32, d3: i32 } {
    var d0: i32 = undefined;
    var d1: i32 = undefined;
    var d2: i32 = undefined;
    var d3: i32 = undefined;
    const zero: i32 = 0;
    asm volatile ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
          [d2] "=r" (d2),
          [d3] "=r" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "r" (zero),
          [c1] "r" (zero),
          [c2] "r" (zero),
          [c3] "r" (zero),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Running-accumulator variant of `imma16832` (`d += a * b` in `s32` over `K = 32`).
pub inline fn imma16832Acc(
    c0: *i32,
    c1: *i32,
    c2: *i32,
    c3: *i32,
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
) void {
    var d0: i32 = undefined;
    var d1: i32 = undefined;
    var d2: i32 = undefined;
    var d3: i32 = undefined;
    asm volatile ("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=r" (d0),
          [d1] "=r" (d1),
          [d2] "=r" (d2),
          [d3] "=r" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "r" (c0.*),
          [c1] "r" (c1.*),
          [c2] "r" (c2.*),
          [c3] "r" (c3.*),
    );
    c0.* = d0;
    c1.* = d1;
    c2.* = d2;
    c3.* = d3;
}

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn shflBflyF32(val: f32, mask: u32) f32 {
    const bits: u32 = @bitCast(val);
    const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [mask] "r" (mask),
    );
    return @bitCast(other);
}

/// Quantises 32 contiguous `f32` activations into 8 `u32` (`32 x i8`) with a single
/// shared `Q8_1`-style scale and sum, storing `(scale, scale)` and `(sum, 0)` into
/// the existing 16-elem register slots so `m16n8k32` and `m8n8k16` kernels coexist.
pub inline fn quantizeSub32(
    src: anytype,
    dst_q: anytype,
    dst_s: anytype,
    dst_n: anytype,
) void {
    var max_abs: f32 = 0.0;
    inline for (0..32) |i| max_abs = @max(max_abs, @abs(src[i]));
    const scale: f32 = max_abs * (1.0 / 127.0);
    const inv_scale: f32 = if (max_abs > 0.0) 127.0 / max_abs else 0.0;
    var sum: i32 = 0;
    inline for (0..8) |w| {
        const q0 = quantI8(src[w * 4 + 0], inv_scale);
        const q1 = quantI8(src[w * 4 + 1], inv_scale);
        const q2 = quantI8(src[w * 4 + 2], inv_scale);
        const q3 = quantI8(src[w * 4 + 3], inv_scale);
        dst_q[w] = pack4I8(q0, q1, q2, q3);
        sum += @as(i32, q0) + @as(i32, q1) + @as(i32, q2) + @as(i32, q3);
    }
    dst_s[0] = scale;
    dst_s[1] = scale;
    dst_n[0] = sum;
    dst_n[1] = 0;
}

/// Converts an IEEE `f32` to `tf32` (round-to-nearest-away) in a `u32` register for `mma.sync.m16n8k8.tf32`.
pub inline fn cvtTf32(val: f32) u32 {
    return asm volatile ("cvt.rna.tf32.f32 %[out], %[in];"
        : [out] "=r" (-> u32),
        : [in] "f" (val),
    );
}

/// Packs two `f32` values into an `f16x2` (`u32`, `lo` in bits `0..15`, `hi` in bits `16..31`)
/// using hardware `cvt.rn.f16x2.f32` on `sm_86`.
pub inline fn packF16x2(lo: f32, hi: f32) u32 {
    return asm volatile ("cvt.rn.f16x2.f32 %[out], %[hi], %[lo];"
        : [out] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}

/// Single-instruction `sm_86` Tensor Core FP16 matrix multiply-accumulate (`16 x 8 x 16` -> `f32`).
pub inline fn mmaF16M16N8K16(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32, c0: f32, c1: f32, c2: f32, c3: f32) struct { d0: f32, d1: f32, d2: f32, d3: f32 } {
    var d0: f32 = undefined;
    var d1: f32 = undefined;
    var d2: f32 = undefined;
    var d3: f32 = undefined;
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (c0),
          [c1] "f" (c1),
          [c2] "f" (c2),
          [c3] "f" (c3),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Packs two `f32` values into a `bf16x2` (`u32`, `lo` in bits `0..15`, `hi` in bits `16..31`)
/// using hardware `cvt.rn.bf16x2.f32` on `sm_86`.
pub inline fn packBf16x2(lo: f32, hi: f32) u32 {
    return asm volatile ("cvt.rn.bf16x2.f32 %[out], %[hi], %[lo];"
        : [out] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}

/// Single-instruction `sm_86` Tensor Core TF32 matrix multiply-accumulate (`16 x 8 x 8` -> `f32`).
pub inline fn mmaTf32M16N8K8(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32, c0: f32, c1: f32, c2: f32, c3: f32) struct { d0: f32, d1: f32, d2: f32, d3: f32 } {
    var d0: f32 = undefined;
    var d1: f32 = undefined;
    var d2: f32 = undefined;
    var d3: f32 = undefined;
    asm volatile ("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (c0),
          [c1] "f" (c1),
          [c2] "f" (c2),
          [c3] "f" (c3),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Single-instruction `sm_86` Tensor Core BF16 matrix multiply-accumulate (`16 x 8 x 16` -> `f32`).
pub inline fn mmaBf16M16N8K16(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32, c0: f32, c1: f32, c2: f32, c3: f32) struct { d0: f32, d1: f32, d2: f32, d3: f32 } {
    var d0: f32 = undefined;
    var d1: f32 = undefined;
    var d2: f32 = undefined;
    var d3: f32 = undefined;
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%[d0], %[d1], %[d2], %[d3]}, {%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, {%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (c0),
          [c1] "f" (c1),
          [c2] "f" (c2),
          [c3] "f" (c3),
    );
    return .{ .d0 = d0, .d1 = d1, .d2 = d2, .d3 = d3 };
}

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn shflIdx(val: u32, src_lane: u32) u32 {
    return asm volatile ("shfl.sync.idx.b32 %[out], %[in], %[src], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (val),
          [src] "r" (src_lane),
    );
}

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn dp4a(a: u32, b: u32, c: i32) i32 {
    return asm volatile ("dp4a.s32.s32 %[out], %[a], %[b], %[c];"
        : [out] "=r" (-> i32),
        : [a] "r" (a),
          [b] "r" (b),
          [c] "r" (c),
    );
}

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn pack4I8(v0: i8, v1: i8, v2: i8, v3: i8) u32 {
    return @bitCast([4]i8{ v0, v1, v2, v3 });
}

/// Batched prefill Tensor-Core / GEMM helper.
pub inline fn loadU32Align2(ptr: anytype) u32 {
    const space = comptime @typeInfo(@TypeOf(ptr)).pointer.attrs.@"addrspace" orelse .generic;
    const addr = @intFromPtr(ptr);
    const words: [*]align(4) addrspace(space) const u32 = @ptrFromInt(addr & ~@as(usize, 3));
    const shift: u32 = @intCast((addr & 2) * 8);
    return asm volatile ("shf.r.wrap.b32 %[out], %[lo], %[hi], %[s];"
        : [out] "=r" (-> u32),
        : [lo] "r" (words[0]),
          [hi] "r" (words[1]),
          [s] "r" (shift),
    );
}

/// Cooperatively stages one 256-element super-block (`16` sub-blocks starting
/// at `k_sub0`) for `tile_len` (`1..tile_t`) tokens into bank-conflict-free
/// IMMA SMEM layout:
/// - `smem_q`: `[sub: 0..15][tok: 0..tile_t-1][word: 0..3]` (`u32`, `16 * tile_t * 16` B)
/// - `smem_s`: `[sub: 0..15][tok: 0..tile_t-1]` (`f32`, `16 * tile_t * 4` B)
/// - `smem_n` (if `need_sums`): `[sub: 0..15][tok: 0..tile_t-1]` (`i32`, `16 * tile_t * 4` B)
pub inline fn stageImmaSuperblock(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    comptime need_sums: bool,
    tile_start: u32,
    tile_len: u32,
    k_sub0: u32,
) void {
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q_v4 = x.staged(@Vector(4, u32), 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const total = tile_len * 16;
    var idx = x.lane;
    while (idx < total) : (idx += x.lanes) {
        const t = idx >> 4;
        const sub = idx & 15;
        const tok = tile_start + t;
        const src_q = b.regInts(op.words, tok) + (k_sub0 + sub) * 4;
        const q_space = comptime @typeInfo(@TypeOf(src_q)).pointer.attrs.@"addrspace" orelse .generic;
        const dst_slot = sub * tile_t + t;
        smem_q_v4[dst_slot] = @as(*align(16) addrspace(q_space) const @Vector(4, u32), @ptrCast(@alignCast(src_q))).*;
        smem_s[dst_slot] = b.reg(op.scales, tok)[k_sub0 + sub];
        if (comptime need_sums) smem_n[dst_slot] = b.regAs(i32, op.sums, tok)[k_sub0 + sub];
    }
}

/// Cooperatively stages one indirect 256-element super-block (`16` sub-blocks
/// starting at `k_sub0`) for `tile_len` (`1..tile_t`) `(tok, pick)` items from
/// `items_ptr[base_idx ..]` into bank-conflict-free IMMA SMEM layout.
pub inline fn stageIndirectImmaSuperblock(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    comptime need_sums: bool,
    items_ptr: anytype,
    base_idx: u32,
    tile_len: u32,
    comptime per_pick_subs: u32,
    k_sub0: u32,
) void {
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q_v4 = x.staged(@Vector(4, u32), 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const total = tile_len * 16;
    var idx = x.lane;
    while (idx < total) : (idx += x.lanes) {
        const t = idx >> 4;
        const sub = idx & 15;
        const pk = items_ptr[base_idx + t];
        const tok = pk >> 3;
        const pick_off: u32 = if (comptime per_pick_subs == 0) 0 else (pk & 7) * per_pick_subs;
        const sub_idx = pick_off + k_sub0 + sub;
        const src_q = b.regInts(op.words, tok) + sub_idx * 4;
        const q_space = comptime @typeInfo(@TypeOf(src_q)).pointer.attrs.@"addrspace" orelse .generic;
        const dst_slot = sub * tile_t + t;
        smem_q_v4[dst_slot] = @as(*align(16) addrspace(q_space) const @Vector(4, u32), @ptrCast(@alignCast(src_q))).*;
        smem_s[dst_slot] = b.reg(op.scales, tok)[sub_idx];
        if (comptime need_sums) smem_n[dst_slot] = b.regAs(i32, op.sums, tok)[sub_idx];
    }
}

/// Runs `n_tiles` (`tile_t / 8`) `IMMA.8816.S8.S8` ops for one 16-element
/// sub-block `sub` (`0..15`) of the currently staged super-block, accumulating
/// into `accs[0 .. 2 * n_tiles]`.
pub inline fn immaAccumSub(
    x: anytype,
    comptime tile_t: u32,
    comptime need_sums: bool,
    sub: u32,
    group_id: u32,
    tid: u32,
    w_a: u32,
    w_scale: f32,
    w_min: f32,
    accs: *[tile_t / 4]f32,
) void {
    const n_tiles = comptime tile_t / 8;
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q = x.staged(u32, 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const q_sub_base = sub * tile_t * 4;
    const s_sub_base = sub * tile_t;
    inline for (0..n_tiles) |nt| {
        const b0 = smem_q[q_sub_base + (nt * 8 + group_id) * 4 + tid];
        const res = imma8816(w_a, b0);
        const s0 = smem_s[s_sub_base + nt * 8 + tid * 2];
        const s1 = smem_s[s_sub_base + nt * 8 + tid * 2 + 1];
        accs[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d0), w_scale * s0, accs[2 * nt + 0]);
        accs[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d1), w_scale * s1, accs[2 * nt + 1]);
        if (comptime need_sums) {
            const n0 = smem_n[s_sub_base + nt * 8 + tid * 2];
            const n1 = smem_n[s_sub_base + nt * 8 + tid * 2 + 1];
            accs[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min * s0), accs[2 * nt + 0]);
            accs[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min * s1), accs[2 * nt + 1]);
        }
    }
}

/// Runs `n_tiles` (`tile_t / 8`) `IMMA.16816.S8.S8` ops for one 16-element
/// sub-block `sub` (`0..15`), computing rows `group_id` (`accs_lo`) and
/// `group_id + 8` (`accs_hi`) with a single shared `B` / scale / sum SMEM load.
pub inline fn imma16AccumSub(
    x: anytype,
    comptime tile_t: u32,
    comptime need_sums: bool,
    sub: u32,
    group_id: u32,
    tid: u32,
    w_a0: u32,
    w_a1: u32,
    w_scale0: f32,
    w_scale1: f32,
    w_min0: f32,
    w_min1: f32,
    accs_lo: *[tile_t / 4]f32,
    accs_hi: *[tile_t / 4]f32,
) void {
    const n_tiles = comptime tile_t / 8;
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q = x.staged(u32, 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const q_sub_base = sub * tile_t * 4;
    const s_sub_base = sub * tile_t;
    inline for (0..n_tiles) |nt| {
        const b0 = smem_q[q_sub_base + (nt * 8 + group_id) * 4 + tid];
        const res = imma16816(w_a0, w_a1, b0);
        const s0 = smem_s[s_sub_base + nt * 8 + tid * 2];
        const s1 = smem_s[s_sub_base + nt * 8 + tid * 2 + 1];
        accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d0), w_scale0 * s0, accs_lo[2 * nt + 0]);
        accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d1), w_scale0 * s1, accs_lo[2 * nt + 1]);
        accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d2), w_scale1 * s0, accs_hi[2 * nt + 0]);
        accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d3), w_scale1 * s1, accs_hi[2 * nt + 1]);
        if (comptime need_sums) {
            const n0 = smem_n[s_sub_base + nt * 8 + tid * 2];
            const n1 = smem_n[s_sub_base + nt * 8 + tid * 2 + 1];
            accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min0 * s0), accs_lo[2 * nt + 0]);
            accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min0 * s1), accs_lo[2 * nt + 1]);
            accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min1 * s0), accs_hi[2 * nt + 0]);
            accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min1 * s1), accs_hi[2 * nt + 1]);
        }
    }
}

/// Runs `n_tiles` (`tile_t / 8`) `IMMA.16832.S8.S8` ops for one 32-element
/// block `sub32` (`0..7`, covering `sub_lo = 2*sub32` and `sub_hi = 2*sub32+1`),
/// computing 16 output rows x `tile_t` tokens with **4x Tensor Core throughput**
/// and **2x fewer FP32 scale/sum instructions** vs `imma8816`.
pub inline fn imma1632AccumSub32(
    x: anytype,
    comptime tile_t: u32,
    comptime need_sums: bool,
    tile_len: u32,
    sub32: u32,
    group_id: u32,
    tid: u32,
    w_a0: u32,
    w_a1: u32,
    w_a2: u32,
    w_a3: u32,
    w_scale0: f32,
    w_scale1: f32,
    w_min0: f32,
    w_min1: f32,
    accs_lo: *[tile_t / 4]f32,
    accs_hi: *[tile_t / 4]f32,
) void {
    const n_tiles = comptime tile_t / 8;
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 16 * tile_t * 4;
    const smem_q = x.staged(u32, 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const sub_lo = sub32 * 2;
    const q_lo_base = sub_lo * tile_t * 4;
    const q_hi_base = (sub_lo + 1) * tile_t * 4;
    const s_lo_base = sub_lo * tile_t;
    inline for (0..n_tiles) |nt| {
        if (nt == 0 or tile_len > nt * 8) {
            const tok_off = (nt * 8 + group_id) * 4 + tid;
            const b0 = smem_q[q_lo_base + tok_off];
            const b1 = smem_q[q_hi_base + tok_off];
            const res = imma16832(w_a0, w_a1, w_a2, w_a3, b0, b1);
            const s0 = smem_s[s_lo_base + nt * 8 + tid * 2];
            const s1 = smem_s[s_lo_base + nt * 8 + tid * 2 + 1];
            accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d0), w_scale0 * s0, accs_lo[2 * nt + 0]);
            accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d1), w_scale0 * s1, accs_lo[2 * nt + 1]);
            accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d2), w_scale1 * s0, accs_hi[2 * nt + 0]);
            accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d3), w_scale1 * s1, accs_hi[2 * nt + 1]);
            if (comptime need_sums) {
                const n0 = smem_n[s_lo_base + nt * 8 + tid * 2];
                const n1 = smem_n[s_lo_base + nt * 8 + tid * 2 + 1];
                accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min0 * s0), accs_lo[2 * nt + 0]);
                accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min0 * s1), accs_lo[2 * nt + 1]);
                accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min1 * s0), accs_hi[2 * nt + 0]);
                accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min1 * s1), accs_hi[2 * nt + 1]);
            }
        }
    }
}

/// Compact `Q8_32` super-block staging: stages all 16 `q8` sub-blocks (`16 * tile_t * 16` B)
/// plus only the 8 `Q8_32` scales (`8 * tile_t * 4` B) and optional 8 sums (`8 * tile_t * 4` B),
/// saving 4 KiB at `tile_t = 64` so `Q5_K` `prefillGemm` fits in `24 KiB` SMEM (2 CTAs/SM).
pub inline fn stageImmaSuperblock32(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    comptime need_sums: bool,
    tile_start: u32,
    tile_len: u32,
    k_sub0: u32,
) void {
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 8 * tile_t * 4;
    const smem_q_v4 = x.staged(@Vector(4, u32), 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const total = tile_len * 16;
    var idx = x.lane;
    while (idx < total) : (idx += x.lanes) {
        const t = idx >> 4;
        const sub = idx & 15;
        const tok = tile_start + t;
        const src_q = b.regInts(op.words, tok) + (k_sub0 + sub) * 4;
        const q_space = comptime @typeInfo(@TypeOf(src_q)).pointer.attrs.@"addrspace" orelse .generic;
        smem_q_v4[sub * tile_t + t] = @as(*align(16) addrspace(q_space) const @Vector(4, u32), @ptrCast(@alignCast(src_q))).*;
        if ((sub & 1) == 0) {
            const dst32 = (sub >> 1) * tile_t + t;
            smem_s[dst32] = b.reg(op.scales, tok)[k_sub0 + sub];
            if (comptime need_sums) smem_n[dst32] = b.regAs(i32, op.sums, tok)[k_sub0 + sub];
        }
    }
}

/// Companion to `stageImmaSuperblock32`: accumulates one `Q8_32` sub-block (`sub32 = 0..7`)
/// using `IMMA.16832` with compact 8-entry `smem_s` / `smem_n`.
pub inline fn imma1632AccumSub32Compact(
    x: anytype,
    comptime tile_t: u32,
    comptime need_sums: bool,
    tile_len: u32,
    sub32: u32,
    group_id: u32,
    tid: u32,
    w_a0: u32,
    w_a1: u32,
    w_a2: u32,
    w_a3: u32,
    w_scale0: f32,
    w_scale1: f32,
    w_min0: f32,
    w_min1: f32,
    accs_lo: *[tile_t / 4]f32,
    accs_hi: *[tile_t / 4]f32,
) void {
    const n_tiles = comptime tile_t / 8;
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 8 * tile_t * 4;
    const smem_q = x.staged(u32, 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const sub_lo = sub32 * 2;
    const q_lo_base = sub_lo * tile_t * 4;
    const q_hi_base = (sub_lo + 1) * tile_t * 4;
    const s32_base = sub32 * tile_t;
    inline for (0..n_tiles) |nt| {
        if (nt == 0 or tile_len > nt * 8) {
            const tok_off = (nt * 8 + group_id) * 4 + tid;
            const b0 = smem_q[q_lo_base + tok_off];
            const b1 = smem_q[q_hi_base + tok_off];
            const res = imma16832(w_a0, w_a1, w_a2, w_a3, b0, b1);
            const s0 = smem_s[s32_base + nt * 8 + tid * 2];
            const s1 = smem_s[s32_base + nt * 8 + tid * 2 + 1];
            accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d0), w_scale0 * s0, accs_lo[2 * nt + 0]);
            accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d1), w_scale0 * s1, accs_lo[2 * nt + 1]);
            accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(res.d2), w_scale1 * s0, accs_hi[2 * nt + 0]);
            accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(res.d3), w_scale1 * s1, accs_hi[2 * nt + 1]);
            if (comptime need_sums) {
                const n0 = smem_n[s32_base + nt * 8 + tid * 2];
                const n1 = smem_n[s32_base + nt * 8 + tid * 2 + 1];
                accs_lo[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min0 * s0), accs_lo[2 * nt + 0]);
                accs_lo[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min0 * s1), accs_lo[2 * nt + 1]);
                accs_hi[2 * nt + 0] = @mulAdd(f32, @floatFromInt(n0), -(w_min1 * s0), accs_hi[2 * nt + 0]);
                accs_hi[2 * nt + 1] = @mulAdd(f32, @floatFromInt(n1), -(w_min1 * s1), accs_hi[2 * nt + 1]);
            }
        }
    }
}

/// Compact indirect `Q8_32` super-block staging: `16*tile_t*16 + 8*tile_t*8`
/// (`320 * tile_t` B, identical to non-compact `need_sums = false`), enabling
/// `Q5_K` (`need_sums = true`) MoE prefill (`blk.40` MTP) with 0 extra SMEM.
pub inline fn stageIndirectImmaSuperblock32(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    comptime need_sums: bool,
    items_ptr: anytype,
    base_idx: u32,
    tile_len: u32,
    comptime per_pick_subs: u32,
    k_sub0: u32,
) void {
    const q_bytes: usize = 16 * tile_t * 16;
    const s_bytes: usize = 8 * tile_t * 4;
    const smem_q_v4 = x.staged(@Vector(4, u32), 0);
    const smem_s = x.staged(f32, q_bytes);
    const smem_n = if (comptime need_sums) x.staged(i32, q_bytes + s_bytes) else undefined;
    const total = tile_len * 16;
    var idx = x.lane;
    while (idx < total) : (idx += x.lanes) {
        const t = idx >> 4;
        const sub = idx & 15;
        const pk = items_ptr[base_idx + t];
        const tok = pk >> 3;
        const pick_off: u32 = if (comptime per_pick_subs == 0) 0 else (pk & 7) * per_pick_subs;
        const sub_idx = pick_off + k_sub0 + sub;
        const src_q = b.regInts(op.words, tok) + sub_idx * 4;
        const q_space = comptime @typeInfo(@TypeOf(src_q)).pointer.attrs.@"addrspace" orelse .generic;
        smem_q_v4[sub * tile_t + t] = @as(*align(16) addrspace(q_space) const @Vector(4, u32), @ptrCast(@alignCast(src_q))).*;
        if ((sub & 1) == 0) {
            const dst32 = (sub >> 1) * tile_t + t;
            smem_s[dst32] = b.reg(op.scales, tok)[sub_idx];
            if (comptime need_sums) smem_n[dst32] = b.regAs(i32, op.sums, tok)[sub_idx];
        }
    }
}

/// Accumulates one 256-element `Q5_K` weight super-block (`176` B/row) against
/// activations staged via `stageImmaSuperblock32` / `stageIndirectImmaSuperblock32`.
pub inline fn imma1632AccumQ5KBlockCompact(
    x: anytype,
    comptime tile_t: u32,
    tile_len: u32,
    base0: anytype,
    base1: anytype,
    group_id: u32,
    tid: u32,
    accs_lo: *[tile_t / 4]f32,
    accs_hi: *[tile_t / 4]f32,
) void {
    const w_space = comptime @typeInfo(@TypeOf(base0)).pointer.attrs.@"addrspace" orelse .generic;
    const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
    const U32Const = *align(4) addrspace(w_space) const u32;
    const header0 = @as(Wide16, @ptrCast(@alignCast(base0))).*;
    const qh0_lo = @as(U32Const, @ptrCast(@alignCast(base0 + 16 + tid * 4))).*;
    const qh0_hi = @as(U32Const, @ptrCast(@alignCast(base0 + 32 + tid * 4))).*;
    const header1 = @as(Wide16, @ptrCast(@alignCast(base1))).*;
    const qh1_lo = @as(U32Const, @ptrCast(@alignCast(base1 + 16 + tid * 4))).*;
    const qh1_hi = @as(U32Const, @ptrCast(@alignCast(base1 + 32 + tid * 4))).*;
    var pair: u32 = 0;
    while (pair < 4) : (pair += 1) {
        const off_lo = 48 + @as(usize, pair) * 32 + tid * 4;
        const nibs0_lo = @as(U32Const, @ptrCast(@alignCast(base0 + off_lo))).*;
        const nibs1_lo = @as(U32Const, @ptrCast(@alignCast(base1 + off_lo))).*;
        const nibs0_hi = @as(U32Const, @ptrCast(@alignCast(base0 + off_lo + 16))).*;
        const nibs1_hi = @as(U32Const, @ptrCast(@alignCast(base1 + off_lo + 16))).*;
        inline for (0..2) |hi| {
            const is_hi = (hi != 0);
            const sub32: u32 = pair * 2 + @as(u32, @intCast(hi));
            const f0 = quant.k_quants.decodeHeaderK4(header0, @intCast(sub32));
            const f1 = quant.k_quants.decodeHeaderK4(header1, @intCast(sub32));
            const qh_shift: u5 = @intCast(sub32);
            const low0_lo = if (is_hi) (nibs0_lo >> 4) & 0x0f0f0f0f else nibs0_lo & 0x0f0f0f0f;
            const low1_lo = if (is_hi) (nibs1_lo >> 4) & 0x0f0f0f0f else nibs1_lo & 0x0f0f0f0f;
            const low0_hi = if (is_hi) (nibs0_hi >> 4) & 0x0f0f0f0f else nibs0_hi & 0x0f0f0f0f;
            const low1_hi = if (is_hi) (nibs1_hi >> 4) & 0x0f0f0f0f else nibs1_hi & 0x0f0f0f0f;
            const high0_lo = ((qh0_lo >> qh_shift) & 0x01010101) << 4;
            const high1_lo = ((qh1_lo >> qh_shift) & 0x01010101) << 4;
            const high0_hi = ((qh0_hi >> qh_shift) & 0x01010101) << 4;
            const high1_hi = ((qh1_hi >> qh_shift) & 0x01010101) << 4;
            imma1632AccumSub32Compact(x, tile_t, true, tile_len, sub32, group_id, tid, low0_lo | high0_lo, low1_lo | high1_lo, low0_hi | high0_hi, low1_hi | high1_hi, f0.scale, f1.scale, f0.min, f1.min, accs_lo, accs_hi);
        }
    }
}

/// Cooperatively copies `tile_len` (`1..tile_t`) quantised operands (each
/// `subs` sub-blocks) from `op` starting at `(tile_start, sub_off)` into SMEM
/// using 128-bit `LDG.E.128` / `STS.128` transfers (`byte_stride =
/// prim.stagedBytes(subs)` per token).
pub inline fn stageOperandTile(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    comptime tile_t: u32,
    tile_start: u32,
    tile_len: u32,
    sub_off: u32,
    comptime subs: u32,
) void {
    _ = tile_t;
    const act_words = quant.act.words;
    comptime std.debug.assert(subs % 4 == 0 and act_words % 4 == 0);
    const Piece = @Vector(4, u32);
    const word_pieces = subs * act_words / 4;
    const scale_pieces = subs / 4;
    const total_pieces = word_pieces + 2 * scale_pieces;
    const w_space = comptime @typeInfo(@TypeOf(b.regInts(op.words, 0))).pointer.attrs.@"addrspace" orelse .generic;
    const PConst = *align(16) addrspace(w_space) const Piece;

    var t: u32 = 0;
    while (t < tile_len) : (t += 1) {
        const tok = tile_start + t;
        const staged = x.staged(Piece, 0) + t * total_pieces;
        var idx = x.lane;
        while (idx < total_pieces) : (idx += x.lanes) {
            const addr = if (idx < word_pieces)
                @intFromPtr(b.regInts(op.words, tok) + sub_off * act_words) + @as(usize, idx) * @sizeOf(Piece)
            else if (idx < word_pieces + scale_pieces)
                @intFromPtr(b.reg(op.scales, tok) + sub_off) + @as(usize, idx - word_pieces) * @sizeOf(Piece)
            else
                @intFromPtr(b.regAs(i32, op.sums, tok) + sub_off) + @as(usize, idx - word_pieces - scale_pieces) * @sizeOf(Piece);
            staged[idx] = @as(PConst, @ptrFromInt(addr)).*;
        }
    }
}

/// Low-register indirect 128-bit operand staging for expert-grouped MoE
/// (`packed = (tok << 3) | pick`). Avoids holding `[tile_t]Piece` in registers
/// so MoE CTAs stay below 48–64 regs for maximum SM occupancy.
pub inline fn stageIndirectOperandTile(
    x: anytype,
    b: anytype,
    comptime op: Operand,
    items_ptr: anytype,
    base_idx: u32,
    tile_len: u32,
    comptime per_pick_subs: u32,
    comptime subs: u32,
) void {
    const act_words = quant.act.words;
    comptime std.debug.assert(subs % 4 == 0 and act_words % 4 == 0);
    const Piece = @Vector(4, u32);
    const word_pieces = subs * act_words / 4;
    const scale_pieces = subs / 4;
    const total_pieces = word_pieces + 2 * scale_pieces;
    const w_space = comptime @typeInfo(@TypeOf(b.regInts(op.words, 0))).pointer.attrs.@"addrspace" orelse .generic;
    const PConst = *align(16) addrspace(w_space) const Piece;

    var t: u32 = 0;
    while (t < tile_len) : (t += 1) {
        const pk = items_ptr[base_idx + t];
        const tok = pk >> 3;
        const sub_off: u32 = if (comptime per_pick_subs == 0) 0 else (pk & 7) * per_pick_subs;
        const staged = x.staged(Piece, 0) + t * total_pieces;
        var idx = x.lane;
        while (idx < total_pieces) : (idx += x.lanes) {
            const addr = if (idx < word_pieces)
                @intFromPtr(b.regInts(op.words, tok) + sub_off * act_words) + @as(usize, idx) * @sizeOf(Piece)
            else if (idx < word_pieces + scale_pieces)
                @intFromPtr(b.reg(op.scales, tok) + sub_off) + @as(usize, idx - word_pieces) * @sizeOf(Piece)
            else
                @intFromPtr(b.regAs(i32, op.sums, tok) + sub_off) + @as(usize, idx - word_pieces - scale_pieces) * @sizeOf(Piece);
            staged[idx] = @as(PConst, @ptrFromInt(addr)).*;
        }
    }
}

/// Tensor-Core `IMMA` dense quantised GEMM (`quant.act.bits == 8`, `Q8_0` & `Q5_K`):
/// - Uses `IMMA.8816` (`tile_t = 64`, 1 single weight pass per 64 tokens, `REG <= 56`)
///   for wide matrices (`out_rows >= 4096`) and `IMMA.16816` (`tile_t = 16`, 2x M-density)
///   for narrower matrices, with 100%-coalesced `LDG.E.128` SMEM streaming and hoisted
///   `header`/`qh` for `Q5_K`.
/// Falls back to scalar `formatRowLoad`/`formatRowUse` when `act.bits == 16`.
pub fn prefillGemm(
    comptime name: []const u8,
    comptime field: []const u8,
    comptime out_rows: u32,
    comptime elems: u32,
    comptime op: Operand,
    comptime out_reg: []const u8,
) desc.Phase {
    if (comptime quant.act.bits == 8 and elems % 256 == 0 and out_rows >= 64 and out_rows % 16 == 0) {
        const grid_tokens = true;
        const tile_t: u32 = comptime if (out_rows <= 64) 8 else if (out_rows <= 2048) 16 else if (desc.prefill_rows >= 256) 64 else 32;
        const n_tiles: u32 = tile_t / 8;
        const rows_per_warp: u32 = 16;
        const n_warps: u32 = out_rows / rows_per_warp;
        const per_cta: u32 = comptime if (n_warps >= 256 and n_warps % 4 == 0)
            4
        else if (n_warps >= 64 and n_warps % 2 == 0)
            2
        else
            1;
        const n_blocks: u32 = elems / 256;
        // Compact Q8_32 staging: 16*tile_t*16 (q8) + 8*tile_t*4 (scales) + 8*tile_t*4 (sums)
        // = 20 KiB at tile_t=64 + 4 KiB half-superblock Q5_K qs SMEM = 24 KiB EXACT (2 CTAs/SM!).
        const act_smem_bytes: u32 = 16 * tile_t * 16 + 8 * tile_t * 8;
        const weight_smem_bytes: u32 = per_cta * rows_per_warp * 64;
        const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
        const impl = struct {
            fn items(rows: u32) u32 {
                if (comptime grid_tokens) {
                    const tok_tiles = (rows + tile_t - 1) / tile_t;
                    return tok_tiles * n_warps * quant.float.row_lanes;
                }
                return n_warps * quant.float.row_lanes;
            }
            fn run(x: anytype, b: anytype, item_lane: u32) void {
                if (comptime builtin.cpu.arch != .nvptx64) return;
                const live = b.step().rows;
                const tok_tiles = (live + tile_t - 1) / tile_t;
                const cta_id = item_lane / (per_cta * quant.float.row_lanes);
                const warp_local = x.lane / quant.float.row_lanes;
                const member = item_lane % quant.float.row_lanes;
                // L2-friendly CTA ordering: consecutive CTAs share the SAME weight rows
                // across different token tiles -> 1x HBM read + (tok_tiles-1)x L2 cache hits!
                const row_cta: u32 = if (comptime grid_tokens) cta_id / tok_tiles else cta_id;
                const tok_tile: u32 = if (comptime grid_tokens) cta_id % tok_tiles else 0;
                const row_warp: u32 = row_cta * per_cta + warp_local;
                const group_id = member >> 2;
                const tid = member & 3;
                const r_sub4 = member >> 2; // 0..7 (8 rows loaded in parallel)
                const r_run4 = member & 3; // 0..3 (4 x 16 B = 64 B coalesced per row)
                const warp_row0 = row_warp * rows_per_warp;
                const row0 = warp_row0 + group_id;
                const row1 = row0 + 8;
                const fmt = comptime @TypeOf(b).format(field);
                const need_sums = comptime (fmt == .q5_k);
                const row_stride = comptime fmt.deviceBytes(elems, 1);
                const tensor_base = b.tensor(field);
                const warp_base = tensor_base + @as(u64, warp_row0) * row_stride;
                const row0_ptr = tensor_base + @as(u64, row0) * row_stride;
                const row1_ptr = tensor_base + @as(u64, row1) * row_stride;
                const w_space = comptime @typeInfo(@TypeOf(row0_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                const U32Const = *align(4) addrspace(w_space) const u32;

                const qs_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * (rows_per_warp * 4);
                const qs_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * (rows_per_warp * 16);

                var tile_start: u32 = if (comptime grid_tokens) tok_tile * tile_t else 0;
                const tile_end: u32 = if (comptime grid_tokens) @min(live, tile_start + tile_t) else live;
                while (tile_start < tile_end) : (tile_start += tile_t) {
                    const tile_len: u32 = @min(tile_t, tile_end - tile_start);
                    var accs_lo: [2 * n_tiles]f32 = @splat(0);
                    var accs_hi: [2 * n_tiles]f32 = @splat(0);

                    var blk: u32 = 0;
                    while (blk < n_blocks) : (blk += 1) {
                        stageImmaSuperblock32(x, b, op, tile_t, need_sums, tile_start, tile_len, blk * 16);
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                        if (comptime fmt == .q8_0) {
                            const w_blk0 = row0_ptr + @as(u64, blk) * 256;
                            const w_blk1 = row1_ptr + @as(u64, blk) * 256;
                            const scales0_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row0_ptr + elems));
                            const scales1_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row1_ptr + elems));
                            var sub32: u32 = 0;
                            while (sub32 < 8) : (sub32 += 1) {
                                const ws0: f32 = scales0_f16[blk * 8 + sub32];
                                const ws1: f32 = scales1_f16[blk * 8 + sub32];
                                const off_lo = @as(usize, sub32) * 32 + tid * 4;
                                const w_a0 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo))).*;
                                const w_a1 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo))).*;
                                const w_a2 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo + 16))).*;
                                const w_a3 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo + 16))).*;
                                imma1632AccumSub32Compact(x, tile_t, false, tile_len, sub32, group_id, tid, w_a0, w_a1, w_a2, w_a3, ws0, ws1, 0, 0, &accs_lo, &accs_hi);
                            }
                        } else if (comptime fmt == .q5_k) {
                            const base0 = row0_ptr + @as(u64, blk) * 176;
                            const header0 = @as(Wide16, @ptrCast(@alignCast(base0))).*;
                            const qh0_lo = @as(U32Const, @ptrCast(@alignCast(base0 + 16 + tid * 4))).*;
                            const qh0_hi = @as(U32Const, @ptrCast(@alignCast(base0 + 32 + tid * 4))).*;
                            const base1 = row1_ptr + @as(u64, blk) * 176;
                            const header1 = @as(Wide16, @ptrCast(@alignCast(base1))).*;
                            const qh1_lo = @as(U32Const, @ptrCast(@alignCast(base1 + 16 + tid * 4))).*;
                            const qh1_hi = @as(U32Const, @ptrCast(@alignCast(base1 + 32 + tid * 4))).*;
                            var half64: u32 = 0;
                            while (half64 < 2) : (half64 += 1) {
                                const qs_off = @as(u64, blk) * 176 + 48 + @as(u64, half64) * 64 + @as(u64, r_run4) * 16;
                                inline for (0..2) |g| {
                                    const lr: u32 = r_sub4 + @as(u32, @intCast(g)) * 8;
                                    const qw = @as(Wide16, @ptrCast(@alignCast(warp_base + @as(u64, lr) * row_stride + qs_off))).*;
                                    qs_smem_v4[lr * 4 + (r_run4 ^ (lr & 3))] = qw;
                                }
                                asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });
                                var loc_pair: u32 = 0;
                                while (loc_pair < 2) : (loc_pair += 1) {
                                    const swiz_lo: u32 = (loc_pair * 2) ^ (group_id & 3);
                                    const swiz_hi: u32 = (loc_pair * 2 + 1) ^ (group_id & 3);
                                    const nibs0_lo = qs_smem_u32[(group_id * 4 + swiz_lo) * 4 + tid];
                                    const nibs1_lo = qs_smem_u32[((group_id + 8) * 4 + swiz_lo) * 4 + tid];
                                    const nibs0_hi = qs_smem_u32[(group_id * 4 + swiz_hi) * 4 + tid];
                                    const nibs1_hi = qs_smem_u32[((group_id + 8) * 4 + swiz_hi) * 4 + tid];
                                    inline for (0..2) |hi| {
                                        const is_hi = (hi != 0);
                                        const sub32: u32 = half64 * 4 + loc_pair * 2 + @as(u32, @intCast(hi));
                                        const f0 = quant.k_quants.decodeHeaderK4(header0, @intCast(sub32));
                                        const f1 = quant.k_quants.decodeHeaderK4(header1, @intCast(sub32));
                                        const qh_shift: u5 = @intCast(sub32);
                                        const low0_lo = if (is_hi) (nibs0_lo >> 4) & 0x0f0f0f0f else nibs0_lo & 0x0f0f0f0f;
                                        const low1_lo = if (is_hi) (nibs1_lo >> 4) & 0x0f0f0f0f else nibs1_lo & 0x0f0f0f0f;
                                        const low0_hi = if (is_hi) (nibs0_hi >> 4) & 0x0f0f0f0f else nibs0_hi & 0x0f0f0f0f;
                                        const low1_hi = if (is_hi) (nibs1_hi >> 4) & 0x0f0f0f0f else nibs1_hi & 0x0f0f0f0f;
                                        const high0_lo = ((qh0_lo >> qh_shift) & 0x01010101) << 4;
                                        const high1_lo = ((qh1_lo >> qh_shift) & 0x01010101) << 4;
                                        const high0_hi = ((qh0_hi >> qh_shift) & 0x01010101) << 4;
                                        const high1_hi = ((qh1_hi >> qh_shift) & 0x01010101) << 4;
                                        imma1632AccumSub32Compact(x, tile_t, true, tile_len, sub32, group_id, tid, low0_lo | high0_lo, low1_lo | high1_lo, low0_hi | high0_hi, low1_hi | high1_hi, f0.scale, f1.scale, f0.min, f1.min, &accs_lo, &accs_hi);
                                    }
                                }
                                if (half64 == 0) asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });
                            }
                        } else @compileError("prefillGemm IMMA unsupported format " ++ @tagName(fmt));

                        if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    }

                    inline for (0..n_tiles) |nt| {
                        const t0: u32 = @intCast(nt * 8 + tid * 2);
                        const t1: u32 = t0 + 1;
                        if (t0 < tile_len) {
                            b.reg(out_reg, tile_start + t0)[row0] = accs_lo[2 * nt + 0];
                            b.reg(out_reg, tile_start + t0)[row1] = accs_hi[2 * nt + 0];
                        }
                        if (t1 < tile_len) {
                            b.reg(out_reg, tile_start + t1)[row0] = accs_lo[2 * nt + 1];
                            b.reg(out_reg, tile_start + t1)[row1] = accs_hi[2 * nt + 1];
                        }
                    }
                    if (comptime !grid_tokens) {
                        if (tile_start + tile_t < tile_end) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    }
                }
            }
        };
        return .{
            .name = name,
            .lanes = quant.float.row_lanes * per_cta,
            .items = impl.items,
            .run = impl.run,
            .scratch_bytes = scratch_bytes,
            .own_grid = true,
        };
    }

    // Fallback for `act.bits == 16`.
    const tile_t: u32 = 4;
    const per_cta: u32 = comptime if (out_rows >= 4096 and out_rows % 16 == 0) 16 else if (out_rows >= 1024 and out_rows % 8 == 0) 8 else if (out_rows >= 256 and out_rows % 4 == 0) 4 else 1;
    const subs = elems / quant.act.sub_elems;
    const one_bytes = prim.stagedBytes(subs);
    const one_words = one_bytes / 4;
    const word_count = subs * quant.act.words;
    comptime std.debug.assert(out_rows % per_cta == 0 and elems <= 2048);
    const impl = struct {
        fn items(_: u32) u32 {
            return out_rows * quant.float.row_lanes;
        }
        fn run(x: anytype, b: anytype, item_lane: u32) void {
            if (comptime builtin.cpu.arch != .nvptx64) return;
            const row = item_lane / quant.float.row_lanes;
            const member = item_lane % quant.float.row_lanes;
            const live = b.step().rows;
            const fmt = comptime @TypeOf(b).format(field);
            const row_ptr = b.tensor(field) + @as(u64, row) * comptime fmt.deviceBytes(elems, 1);
            const share = quant.rows.formatRowLoad(fmt, row_ptr, elems, member);
            const smem_u32 = x.staged(u32, 0);
            const smem_f32 = x.staged(f32, 0);
            const smem_i32 = x.staged(i32, 0);
            var tile_start: u32 = 0;
            while (tile_start < live) : (tile_start += tile_t) {
                const tile_len: u32 = @min(tile_t, live - tile_start);
                stageOperandTile(x, b, op, tile_t, tile_start, tile_len, 0, subs);
                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                var t: u32 = 0;
                while (t < tile_len) : (t += 1) {
                    const base_w = t * one_words;
                    const dot = quant.rows.formatRowUse(fmt, row_ptr, elems, share, smem_u32 + base_w, smem_f32 + base_w + word_count, smem_i32 + base_w + word_count + subs, member);
                    const total = quant.group.warpSum(quant.float.row_lanes, dot);
                    if (member == 0) b.reg(out_reg, tile_start + t)[row] = total;
                }
                if (tile_start + tile_t < live) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
            }
        }
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .items = impl.items,
        .run = impl.run,
        .scratch_bytes = tile_t * one_bytes,
        .own_grid = true,
    };
}

/// Tensor-Core `IMMA.8816.S8.S8` Split-K Q8_0 GEMM (`elems = 4096` with
/// `splits = 2`, or `elems = 8192` with `splits = 4`) for `q8_0_rows` matrices
/// (`hc_*_down_inject`, `ssm_out`, `attn_output`): streams 256-elem blocks
/// across `tile_t = 32` tokens in `10 KiB` bank-conflict-free SMEM (~34 regs,
/// zero spills, zero `warpSum` shuffles).
pub fn prefillSplitKQ8Gemm(
    comptime name: []const u8,
    comptime field: []const u8,
    comptime out_rows: u32,
    comptime total_elems: u32,
    comptime splits: u32,
    comptime op: Operand,
    comptime out_reg: []const u8,
) desc.Phase {
    const slice_elems = total_elems / splits;
    const slice_subs = slice_elems / quant.act.sub_elems;
    comptime std.debug.assert(total_elems % splits == 0 and slice_elems == 2048);

    if (comptime quant.act.bits == 8) {
        const use_m16k32 = true;
        const grid_tokens = true;
        const tile_t: u32 = comptime if (desc.prefill_rows >= 512) 64 else if (desc.prefill_rows >= 256) 32 else 16;
        const n_tiles: u32 = tile_t / 8;
        const rows_per_warp: u32 = if (use_m16k32) 16 else 8;
        const raw_warps: u32 = (out_rows + rows_per_warp - 1) / rows_per_warp;
        const per_cta: u32 = 4;
        const warps_per_split: u32 = ((raw_warps + per_cta - 1) / per_cta) * per_cta;
        const split_warps: u32 = splits * warps_per_split;
        const n_blocks: u32 = slice_elems / 256; // 8
        const act_smem_bytes: u32 = 16 * tile_t * (16 + 4);
        const coalesced_q8 = comptime (out_rows >= 1024 and out_rows % (per_cta * rows_per_warp) == 0);
        const weight_smem_bytes: u32 = if (coalesced_q8) per_cta * rows_per_warp * 64 else 0;
        const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
        const impl = struct {
            fn items(rows: u32) u32 {
                if (comptime grid_tokens) {
                    const tok_tiles = (rows + tile_t - 1) / tile_t;
                    return tok_tiles * split_warps * quant.float.row_lanes;
                }
                return split_warps * quant.float.row_lanes;
            }
            fn run(x: anytype, b: anytype, item_lane: u32) void {
                if (comptime builtin.cpu.arch != .nvptx64) return;
                const live = b.step().rows;
                const tok_tiles = (live + tile_t - 1) / tile_t;
                const cta_id = item_lane / (per_cta * quant.float.row_lanes);
                const member = item_lane % quant.float.row_lanes;
                const warp_local = x.lane / quant.float.row_lanes;
                // L2-friendly CTA ordering: consecutive CTAs share the SAME (split, weight rows).
                const split_row_cta: u32 = cta_id / tok_tiles;
                const tok_tile: u32 = cta_id % tok_tiles;
                const rem_warp: u32 = split_row_cta * per_cta + warp_local;
                const split = rem_warp / warps_per_split;
                const row_warp = rem_warp % warps_per_split;
                const group_id = member >> 2;
                const tid = member & 3;
                const warp_row0 = row_warp * rows_per_warp;
                const raw_row = warp_row0 + group_id;
                const row = @min(raw_row, out_rows - 1);
                const row1 = if (comptime use_m16k32) @min(raw_row + 8, out_rows - 1) else row;

                const fmt = comptime @TypeOf(b).format(field);
                comptime std.debug.assert(fmt == .q8_0 or fmt == .q5_k);
                const row_stride = comptime fmt.deviceBytes(total_elems, 1);
                const row_ptr = b.tensor(field) + @as(u64, row) * row_stride;
                const row1_ptr = if (comptime use_m16k32) b.tensor(field) + @as(u64, row1) * row_stride else row_ptr;
                const slice_bytes = comptime fmt.deviceBytes(slice_elems, 1);
                const w_exp = b.tensor(field) + @as(u64, warp_row0) * row_stride + @as(u64, split) * slice_elems;
                const w_ptr = row_ptr + @as(u64, split) * (if (comptime fmt == .q8_0) slice_elems else slice_bytes);
                const s_ptr = row_ptr + total_elems + @as(u64, split) * (slice_elems / 32) * 2;
                const s1_ptr = row1_ptr + total_elems + @as(u64, split) * (slice_elems / 32) * 2;
                const w_space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);
                const U32Const = *align(4) addrspace(w_space) const u32;
                const scales_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(s_ptr));
                const scales1_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(s1_ptr));

                var tile_start: u32 = if (comptime grid_tokens) tok_tile * tile_t else 0;
                const tile_end: u32 = if (comptime grid_tokens) @min(live, tile_start + tile_t) else live;
                while (tile_start < tile_end) : (tile_start += tile_t) {
                    const tile_len: u32 = @min(tile_t, tile_end - tile_start);
                    var accs: [2 * n_tiles]f32 = @splat(0);
                    var accs_hi: if (use_m16k32) [2 * n_tiles]f32 else void = if (comptime use_m16k32) @splat(0) else @as(void, {});

                    var blk: u32 = 0;
                    while (blk < n_blocks) : (blk += 1) {
                        if (comptime fmt == .q5_k) {
                            stageImmaSuperblock32(x, b, op, tile_t, true, tile_start, tile_len, split * slice_subs + blk * 16);
                            asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                            const b0 = w_ptr + @as(u64, blk) * 176;
                            const b1 = row1_ptr + @as(u64, split) * slice_bytes + @as(u64, blk) * 176;
                            imma1632AccumQ5KBlockCompact(x, tile_t, tile_len, b0, b1, group_id, tid, &accs, &accs_hi);
                        } else {
                            stageImmaSuperblock(x, b, op, tile_t, false, tile_start, tile_len, split * slice_subs + blk * 16);
                            asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                            if (comptime coalesced_q8 and (row_stride % 16 == 0)) {
                                const w_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * (rows_per_warp * 4);
                                const w_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * (rows_per_warp * 16);
                                const r_sub4 = member >> 2; // 0..7 (8 rows loaded in parallel)
                                const r_run4 = member & 3; // 0..3 (4 x 16 B = 64 B coalesced per row)
                                var chunk64: u32 = 0;
                                while (chunk64 < 4) : (chunk64 += 1) {
                                    const blk_off = @as(u64, blk) * 256 + @as(u64, chunk64) * 64 + @as(u64, r_run4) * 16;
                                    const n_groups: usize = if (comptime use_m16k32) 2 else 1;
                                    inline for (0..n_groups) |g| {
                                        const lr: u32 = r_sub4 + @as(u32, @intCast(g)) * 8;
                                        const qw = @as(Wide16, @ptrCast(@alignCast(w_exp + @as(u64, lr) * row_stride + blk_off))).*;
                                        w_smem_v4[lr * 4 + (r_run4 ^ (lr & 3))] = qw;
                                    }
                                    asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });
                                    var s32: u32 = 0;
                                    while (s32 < 2) : (s32 += 1) {
                                        const sub32: u32 = chunk64 * 2 + s32;
                                        const w_scale: f32 = scales_f16[blk * 8 + sub32];
                                        if (comptime use_m16k32) {
                                            const w_scale1: f32 = scales1_f16[blk * 8 + sub32];
                                            const sub_lo_h: u32 = s32 * 2;
                                            const sub_hi_h: u32 = sub_lo_h + 1;
                                            const swiz_lo = sub_lo_h ^ (group_id & 3);
                                            const swiz_hi = sub_hi_h ^ (group_id & 3);
                                            const w_a0 = w_smem_u32[(group_id * 4 + swiz_lo) * 4 + tid];
                                            const w_a1 = w_smem_u32[((group_id + 8) * 4 + swiz_lo) * 4 + tid];
                                            const w_a2 = w_smem_u32[(group_id * 4 + swiz_hi) * 4 + tid];
                                            const w_a3 = w_smem_u32[((group_id + 8) * 4 + swiz_hi) * 4 + tid];
                                            imma1632AccumSub32(x, tile_t, false, tile_len, sub32, group_id, tid, w_a0, w_a1, w_a2, w_a3, w_scale, w_scale1, 0, 0, &accs, &accs_hi);
                                        } else {
                                            inline for (0..2) |half| {
                                                const sub_in_h: u32 = s32 * 2 + @as(u32, @intCast(half));
                                                const sub: u32 = chunk64 * 4 + sub_in_h;
                                                const swiz = sub_in_h ^ (group_id & 3);
                                                const w_a = w_smem_u32[(group_id * 4 + swiz) * 4 + tid];
                                                immaAccumSub(x, tile_t, false, sub, group_id, tid, w_a, w_scale, 0, &accs);
                                            }
                                        }
                                    }
                                    if (chunk64 < 3) asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });
                                }
                            } else {
                                const w_blk0 = w_ptr + @as(u64, blk) * 256;
                                const w_blk1 = row1_ptr + @as(u64, split) * slice_elems + @as(u64, blk) * 256;
                                var sub32: u32 = 0;
                                while (sub32 < 8) : (sub32 += 1) {
                                    const w_scale0: f32 = scales_f16[blk * 8 + sub32];
                                    const w_scale1: f32 = scales1_f16[blk * 8 + sub32];
                                    const off_lo = @as(usize, sub32) * 32 + tid * 4;
                                    const w_a0 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo))).*;
                                    const w_a1 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo))).*;
                                    const w_a2 = @as(U32Const, @ptrCast(@alignCast(w_blk0 + off_lo + 16))).*;
                                    const w_a3 = @as(U32Const, @ptrCast(@alignCast(w_blk1 + off_lo + 16))).*;
                                    imma1632AccumSub32(x, tile_t, false, tile_len, sub32, group_id, tid, w_a0, w_a1, w_a2, w_a3, w_scale0, w_scale1, 0, 0, &accs, &accs_hi);
                                }
                            }
                        }
                        if (blk + 1 < n_blocks) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    }

                    if (raw_row < out_rows) {
                        inline for (0..n_tiles) |nt| {
                            const t0: u32 = @intCast(nt * 8 + tid * 2);
                            const t1: u32 = t0 + 1;
                            if (t0 < tile_len) {
                                b.reg(out_reg, tile_start + t0)[split * out_rows + raw_row] = accs[2 * nt + 0];
                                if (comptime use_m16k32) {
                                    if (raw_row + 8 < out_rows) b.reg(out_reg, tile_start + t0)[split * out_rows + raw_row + 8] = accs_hi[2 * nt + 0];
                                }
                            }
                            if (t1 < tile_len) {
                                b.reg(out_reg, tile_start + t1)[split * out_rows + raw_row] = accs[2 * nt + 1];
                                if (comptime use_m16k32) {
                                    if (raw_row + 8 < out_rows) b.reg(out_reg, tile_start + t1)[split * out_rows + raw_row + 8] = accs_hi[2 * nt + 1];
                                }
                            }
                        }
                    }
                    if (comptime !grid_tokens) {
                        if (tile_start + tile_t < tile_end) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    }
                }
            }
        };
        return .{
            .name = name,
            .lanes = quant.float.row_lanes * per_cta,
            .items = impl.items,
            .run = impl.run,
            .scratch_bytes = scratch_bytes,
            .own_grid = true,
        };
    }

    // Fallback for `act.bits == 16`.
    const tile_t: u32 = 4;
    const per_cta: u32 = comptime if (out_rows >= 2048 and out_rows % 16 == 0) 16 else if (out_rows % 4 == 0) 4 else 1;
    const one_bytes = prim.stagedBytes(slice_subs);
    const one_words = one_bytes / 4;
    const word_count = slice_subs * quant.act.words;
    const most = slice_subs / quant.rows.row_lanes;
    const impl = struct {
        fn items(_: u32) u32 {
            return splits * out_rows * quant.float.row_lanes;
        }
        fn run(x: anytype, b: anytype, item_lane: u32) void {
            if (comptime builtin.cpu.arch != .nvptx64) return;
            const warp_global = item_lane / quant.float.row_lanes;
            const member = item_lane % quant.float.row_lanes;
            const split = warp_global / out_rows;
            const row = warp_global % out_rows;
            const live = b.step().rows;
            const fmt = comptime @TypeOf(b).format(field);
            comptime std.debug.assert(fmt == .q8_0);
            const row_ptr = b.tensor(field) + @as(u64, row) * comptime fmt.deviceBytes(total_elems, 1);
            const w_ptr = row_ptr + @as(u64, split) * slice_elems;
            const s_ptr = row_ptr + total_elems + @as(u64, split) * (slice_elems / 32) * 2;
            const w_space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
            const Wide = *align(16) addrspace(w_space) const @Vector(4, u32);
            const scales_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(s_ptr));
            const first_sub = member * slice_subs / quant.rows.row_lanes;
            var weights: [most][4]u32 = undefined;
            var weight_scales: [most]f32 = undefined;
            inline for (0..most) |turn| {
                const sub = first_sub + turn;
                weights[turn] = @as(Wide, @ptrCast(@alignCast(w_ptr + @as(usize, sub) * quant.act.sub_elems))).*;
                weight_scales[turn] = scales_f16[sub / 2];
            }
            const smem_u32 = x.staged(u32, 0);
            const smem_f32 = x.staged(f32, 0);
            var tile_start: u32 = 0;
            while (tile_start < live) : (tile_start += tile_t) {
                const tile_len: u32 = @min(tile_t, live - tile_start);
                stageOperandTile(x, b, op, tile_t, tile_start, tile_len, split * slice_subs, slice_subs);
                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                var t: u32 = 0;
                while (t < tile_len) : (t += 1) {
                    const base_w = t * one_words;
                    const sq = smem_u32 + base_w;
                    const ss = smem_f32 + base_w + word_count;
                    var acc: f32 = 0;
                    inline for (0..most) |turn| {
                        const sub = first_sub + turn;
                        acc = @mulAdd(f32, @floatFromInt(quant.act.subSum(weights[turn], sq + sub * quant.act.words)), weight_scales[turn] * ss[sub], acc);
                    }
                    const total = quant.group.warpSum(quant.float.row_lanes, acc);
                    if (member == 0) b.reg(out_reg, tile_start + t)[split * out_rows + row] = total;
                }
                if (tile_start + tile_t < live) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
            }
        }
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .items = impl.items,
        .run = impl.run,
        .scratch_bytes = tile_t * one_bytes,
        .own_grid = true,
    };
}

/// Zero-spill, bank-conflict-free F32/BF16 GEMM (`elems` multiple of 128):
/// parallelises token tiles (`tile_t = 16`) across the grid so small-row
/// matrices (`indexer_k_raw`, `ffn_moe_logits`, `indexer_q_raw`) saturate all
/// 82 SMs while hitting L2; stages `16 x 128` floats in `8 KiB` SMEM via
/// `LDG.E.128` and reads strided-by-32 for zero SMEM bank conflicts (`STACK: 0`).
/// Tensor-Core `BF16` (`m16n8k16`) & `TF32` (`m16n8k8`) dense float GEMM for
/// `ple_key`, `ple_value`, `ffn_moe_logits`, `indexer_k_proj`, and `indexer_q_proj` (`#34`).
/// Each warp computes `16` output rows x `tile_t = 32` tokens directly into `f32`
/// accumulators with zero `warpSum` shuffles.
pub fn prefillFloatGemm(
    comptime name: []const u8,
    comptime field: []const u8,
    comptime out_rows: u32,
    comptime elems: u32,
    comptime src_reg: []const u8,
    comptime src_entry: u32,
    comptime out_reg: []const u8,
) desc.Phase {
    const tile_t: u32 = comptime if (desc.prefill_rows >= 256 and out_rows >= 256) 32 else if (out_rows <= 512) 16 else 32;
    const n_tiles: u32 = tile_t / 8;
    const n_warps: u32 = out_rows / 16;
    const grid_tokens = true;
    const per_cta: u32 = comptime if (n_warps >= 32 and n_warps % 4 == 0)
        4
    else if (n_warps >= 8 and n_warps % 2 == 0)
        2
    else
        1;
    // Stage `k_chunk` activations (`32 * 64 * 4 B = 8 KiB`) + coalesced `LDG.E.128`
    // weights (`per_cta * 16 rows * 256 B = per_cta * 4 KiB`) in SMEM.
    const k_words: u32 = 64; // u32 words per token in SMEM
    const act_smem_bytes: u32 = tile_t * k_words * @sizeOf(u32); // 8192 B
    const weight_smem_bytes: u32 = per_cta * 16 * k_words * @sizeOf(u32); // per_cta * 4096 B
    const scratch_bytes: u32 = act_smem_bytes + weight_smem_bytes;
    comptime std.debug.assert(out_rows % 16 == 0 and elems % 128 == 0);

    const impl = struct {
        fn items(rows: u32) u32 {
            if (comptime grid_tokens) {
                const tok_tiles = (rows + tile_t - 1) / tile_t;
                return tok_tiles * n_warps * quant.float.row_lanes;
            }
            return n_warps * quant.float.row_lanes;
        }
        fn run(x: anytype, b: anytype, item_lane: u32) void {
            if (comptime builtin.cpu.arch != .nvptx64) return;
            const live = b.step().rows;
            const tok_tiles = (live + tile_t - 1) / tile_t;
            const cta_id = item_lane / (per_cta * quant.float.row_lanes);
            const warp_local = x.lane / quant.float.row_lanes;
            const member = item_lane % quant.float.row_lanes;
            const row_cta: u32 = if (comptime grid_tokens) cta_id / tok_tiles else cta_id;
            const tok_tile: u32 = if (comptime grid_tokens) cta_id % tok_tiles else 0;
            const row_warp: u32 = row_cta * per_cta + warp_local;
            const group_id = member >> 2; // 0..7
            const tid = member & 3; // 0..3
            const r_sub = member >> 4; // 0..1 (2 rows at a time, 16 lanes = 256 B coalesced)
            const r_col = member & 15; // 0..15 vec4s
            const warp_row0 = row_warp * 16;
            const row0 = warp_row0 + group_id;
            const row1 = row0 + 8;
            const fmt = comptime @TypeOf(b).format(field);
            const smem_u32 = x.staged(u32, 0);
            const smem_v4 = x.staged(@Vector(4, u32), 0);
            const w_smem_v4 = x.staged(@Vector(4, u32), act_smem_bytes) + warp_local * (16 * 16);
            const w_smem_u32 = x.staged(u32, act_smem_bytes) + warp_local * (16 * 64);

            var tile_start: u32 = if (comptime grid_tokens) tok_tile * tile_t else 0;
            const tile_end: u32 = if (comptime grid_tokens) @min(live, tile_start + tile_t) else live;
            while (tile_start < tile_end) : (tile_start += tile_t) {
                const tile_len: u32 = @min(tile_t, tile_end - tile_start);
                var accs_lo: [2 * n_tiles]f32 = @splat(0);
                var accs_hi: [2 * n_tiles]f32 = @splat(0);

                if (comptime fmt == .bf16) {
                    // K-chunk = 128 bf16 = 64 u32 (`bf16x2`) per token -> 8 `m16n8k16` steps per chunk.
                    const k_chunk: u32 = 128;
                    const w_u32 = view(u32, b.tensor(field));
                    const w_sp = comptime @typeInfo(@TypeOf(w_u32)).pointer.attrs.@"addrspace" orelse .generic;
                    const Wide16 = *align(16) addrspace(w_sp) const @Vector(4, u32);
                    const warp_w = w_u32 + @as(u64, warp_row0) * (elems / 2);
                    var k_base: u32 = 0;
                    while (k_base < elems) : (k_base += k_chunk) {
                        // Cooperatively stage `tile_len x 128` f32 activations -> packed `bf16x2` (`64` u32/tok) in SMEM.
                        const total_v4 = tile_len * 32; // 32 vec4 f32 = 128 floats per token
                        var idx = x.lane;
                        while (idx < total_v4) : (idx += x.lanes) {
                            const t = idx >> 5;
                            const q = idx & 31; // 0..31 -> 4 floats -> 2 u32 bf16x2
                            const src_ptr = b.regEntry(src_reg, tile_start + t, src_entry) + k_base + q * 4;
                            const s_sp = comptime @typeInfo(@TypeOf(src_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            const v4 = @as(*align(16) addrspace(s_sp) const @Vector(4, f32), @ptrCast(@alignCast(src_ptr))).*;
                            smem_u32[t * 64 + q * 2 + 0] = packBf16x2(v4[0], v4[1]);
                            smem_u32[t * 64 + q * 2 + 1] = packBf16x2(v4[2], v4[3]);
                        }
                        // Coalesced `LDG.E.128` weight staging: 16 rows x 256 B into SMEM.
                        const kw_base = k_base / 2;
                        inline for (0..8) |g| {
                            const lr: u32 = r_sub + @as(u32, @intCast(g)) * 2;
                            const w_ptr = warp_w + @as(u64, lr) * (elems / 2) + kw_base + r_col * 4;
                            w_smem_v4[lr * 16 + r_col] = @as(Wide16, @ptrCast(@alignCast(w_ptr))).*;
                        }
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                        inline for (0..8) |ks| {
                            const s_off = @as(u32, @intCast(ks)) * 8 + tid;
                            const a0 = w_smem_u32[group_id * 64 + s_off];
                            const a1 = w_smem_u32[(group_id + 8) * 64 + s_off];
                            const a2 = w_smem_u32[group_id * 64 + s_off + 4];
                            const a3 = w_smem_u32[(group_id + 8) * 64 + s_off + 4];
                            inline for (0..n_tiles) |nt| {
                                const tok_g = @as(u32, @intCast(nt)) * 8 + group_id;
                                const b0 = smem_u32[tok_g * 64 + s_off];
                                const b1 = smem_u32[tok_g * 64 + s_off + 4];
                                const res = mmaBf16M16N8K16(a0, a1, a2, a3, b0, b1, accs_lo[2 * nt + 0], accs_lo[2 * nt + 1], accs_hi[2 * nt + 0], accs_hi[2 * nt + 1]);
                                accs_lo[2 * nt + 0] = res.d0;
                                accs_lo[2 * nt + 1] = res.d1;
                                accs_hi[2 * nt + 0] = res.d2;
                                accs_hi[2 * nt + 1] = res.d3;
                            }
                        }
                        if (k_base + k_chunk < elems) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    }
                } else if (comptime fmt == .f32) {
                    // K-chunk = 64 f32 -> 8 `m16n8k8` TF32 steps per chunk, 100%-coalesced `LDG.E.128` weights.
                    const k_chunk: u32 = 64;
                    const warp_w = b.tensor(field) + @as(u64, warp_row0) * elems;
                    const w_sp = comptime @typeInfo(@TypeOf(warp_w)).pointer.attrs.@"addrspace" orelse .generic;
                    const Wide16F = *align(16) addrspace(w_sp) const @Vector(4, f32);
                    var k_base: u32 = 0;
                    while (k_base < elems) : (k_base += k_chunk) {
                        const total_v4 = tile_len * 16; // 16 vec4 f32 = 64 floats per token
                        var idx = x.lane;
                        while (idx < total_v4) : (idx += x.lanes) {
                            const t = idx >> 4;
                            const q = idx & 15;
                            const src_ptr = b.regEntry(src_reg, tile_start + t, src_entry) + k_base + q * 4;
                            const s_sp = comptime @typeInfo(@TypeOf(src_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                            const v4 = @as(*align(16) addrspace(s_sp) const @Vector(4, f32), @ptrCast(@alignCast(src_ptr))).*;
                            smem_v4[idx] = .{ cvtTf32(v4[0]), cvtTf32(v4[1]), cvtTf32(v4[2]), cvtTf32(v4[3]) };
                        }
                        inline for (0..8) |g| {
                            const lr: u32 = r_sub + @as(u32, @intCast(g)) * 2;
                            const w_ptr = warp_w + @as(u64, lr) * elems + k_base + r_col * 4;
                            const wf = @as(Wide16F, @ptrCast(@alignCast(w_ptr))).*;
                            w_smem_v4[lr * 16 + r_col] = .{ cvtTf32(wf[0]), cvtTf32(wf[1]), cvtTf32(wf[2]), cvtTf32(wf[3]) };
                        }
                        asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                        inline for (0..8) |ks| {
                            const s_off = @as(u32, @intCast(ks)) * 8 + tid;
                            const a0 = w_smem_u32[group_id * 64 + s_off];
                            const a1 = w_smem_u32[(group_id + 8) * 64 + s_off];
                            const a2 = w_smem_u32[group_id * 64 + s_off + 4];
                            const a3 = w_smem_u32[(group_id + 8) * 64 + s_off + 4];
                            inline for (0..n_tiles) |nt| {
                                const tok_g = @as(u32, @intCast(nt)) * 8 + group_id;
                                const b0 = smem_u32[tok_g * 64 + s_off];
                                const b1 = smem_u32[tok_g * 64 + s_off + 4];
                                const res = mmaTf32M16N8K8(a0, a1, a2, a3, b0, b1, accs_lo[2 * nt + 0], accs_lo[2 * nt + 1], accs_hi[2 * nt + 0], accs_hi[2 * nt + 1]);
                                accs_lo[2 * nt + 0] = res.d0;
                                accs_lo[2 * nt + 1] = res.d1;
                                accs_hi[2 * nt + 0] = res.d2;
                                accs_hi[2 * nt + 1] = res.d3;
                            }
                        }
                        if (k_base + k_chunk < elems) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    }
                } else @compileError("prefillFloatGemm unsupported format " ++ @tagName(fmt));

                inline for (0..n_tiles) |nt| {
                    const t0: u32 = @intCast(nt * 8 + tid * 2);
                    const t1: u32 = t0 + 1;
                    if (t0 < tile_len) {
                        b.reg(out_reg, tile_start + t0)[row0] = accs_lo[2 * nt + 0];
                        b.reg(out_reg, tile_start + t0)[row1] = accs_hi[2 * nt + 0];
                    }
                    if (t1 < tile_len) {
                        b.reg(out_reg, tile_start + t1)[row0] = accs_lo[2 * nt + 1];
                        b.reg(out_reg, tile_start + t1)[row1] = accs_hi[2 * nt + 1];
                    }
                }
                if (comptime !grid_tokens) {
                    if (tile_start + tile_t < tile_end) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                }
            }
        }
    };
    return .{
        .name = name,
        .lanes = quant.float.row_lanes * per_cta,
        .items = impl.items,
        .run = impl.run,
        .scratch_bytes = scratch_bytes,
        .own_grid = true,
    };
}

/// Hyper-Connection pre-mix for batched prefill (`live = 1..64`).
pub fn hcMixPrefill(
    comptime dims: family.Dims,
    comptime slot_entry: u32,
    comptime norm_field: []const u8,
    comptime down_field: []const u8,
    comptime up_field: []const u8,
    comptime with_combine_split: bool,
    comptime out_entry: u32,
) []const desc.Phase {
    const width = dims.d_model;
    const hc_mult = dims.hc_mult;
    const hc_dim = dims.hcDim();
    const low_rank = dims.hc_low_rank;
    const down_rows = low_rank + hc_mult;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(hc_mult));
    const sub_elems = quant.act.sub_elems;
    const lo_subs = low_rank / sub_elems;
    const xn_op: Operand = .{ .words = "hc_xnq", .scales = "hc_xns", .sums = "hc_xnn" };
    const lo_op: Operand = .{ .words = "hc_loq", .scales = "hc_los", .sums = "hc_lon" };

    // Phase 1: optional `hcCombine` + per-stream RMSNorm + `hc_xn` quantize.
    const norm_quant_phase: desc.Phase = blk: {
        const subs_per_stream = width / sub_elems;
        const total_subs = hc_mult * subs_per_stream;
        const sq_off = width * 4;
        const scale_off = sq_off + 32 * 4;
        const nq_impl = struct {
            fn items(rows: u32) u32 {
                return rows * total_subs;
            }
            fn prepare(x: anytype, b: anytype, first: u32) void {
                const stream_global = first / subs_per_stream;
                const token = stream_global / hc_mult;
                const stream = stream_global % hc_mult;
                const sub = x.lane;
                const base_col = sub * sub_elems;
                const res_ptr = b.reg("res_hc", token) + stream * width + base_col;
                const res_space = comptime @typeInfo(@TypeOf(res_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const ResWide = *align(16) addrspace(res_space) @Vector(4, f32);
                const smem_dst = x.staged(@Vector(4, f32), 0) + sub * 4;
                if (comptime with_combine_split) {
                    const p0_ptr = b.reg("block_out_part", token) + base_col;
                    const p1_ptr = b.reg("block_out_part", token) + width + base_col;
                    const p_space = comptime @typeInfo(@TypeOf(p0_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                    const PWide = *align(16) addrspace(p_space) const @Vector(4, f32);
                    const inject_w: @Vector(4, f32) = @splat(2.0 * mathx.fastSigmoid(b.regEntry("hc_inject", token, 0)[stream]));
                    inline for (0..4) |four| {
                        const off = four * 4;
                        const r_slot: ResWide = @ptrCast(@alignCast(res_ptr + off));
                        const b0 = @as(PWide, @ptrCast(@alignCast(p0_ptr + off))).*;
                        const b1 = @as(PWide, @ptrCast(@alignCast(p1_ptr + off))).*;
                        const updated = r_slot.* + (b0 + b1) * inject_w;
                        r_slot.* = updated;
                        smem_dst[four] = updated;
                    }
                } else {
                    const RConst = *align(16) addrspace(res_space) const @Vector(4, f32);
                    inline for (0..4) |four| {
                        smem_dst[four] = @as(RConst, @ptrCast(@alignCast(res_ptr + four * 4))).*;
                    }
                }
            }
            fn prepareAfter(x: anytype, _: anytype, _: u32) void {
                if (x.lane < 32) {
                    // Match `squaresPart` strided 32-lane reduction order bit-for-bit.
                    const smem_v = x.staged(@Vector(4, f32), 0);
                    var acc: f32 = 0;
                    inline for (0..16) |turn| {
                        const vec = smem_v[@as(u32, @intCast(turn)) * 32 + x.lane];
                        inline for (0..4) |k| acc = @mulAdd(f32, vec[k], vec[k], acc);
                    }
                    if (comptime builtin.cpu.arch == .nvptx64) {
                        const total = quant.group.warpSum(32, acc);
                        if (x.lane == 0) x.staged(f32, scale_off)[0] = rmsScale(total, width, dims.norm_eps);
                    }
                }
            }
            fn run(x: anytype, b: anytype, item: u32) void {
                const token = item / total_subs;
                const sub_global = item % total_subs;
                const stream = sub_global / subs_per_stream;
                const sub = sub_global % subs_per_stream;
                const scale: @Vector(4, f32) = @splat(x.staged(f32, scale_off)[0]);
                const smem_v = x.staged(@Vector(4, f32), 0) + sub * 4;
                const base_idx = stream * width + sub * sub_elems;
                const w_ptr = b.tensor(norm_field) + base_idx;
                const dst_ptr = b.regEntry("hc_xn", token, slot_entry) + base_idx;
                const w_space = comptime @typeInfo(@TypeOf(w_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const dst_space = comptime @typeInfo(@TypeOf(dst_ptr)).pointer.attrs.@"addrspace" orelse .generic;
                const WWide = *align(16) addrspace(w_space) const @Vector(4, f32);
                const DWide = *align(16) addrspace(dst_space) @Vector(4, f32);
                if (comptime quant.act.bits == 8) {
                    inline for (0..4) |four| {
                        const off = four * 4;
                        const w_val = @as(WWide, @ptrCast(@alignCast(w_ptr + off))).*;
                        const val = (smem_v[four] * scale) * w_val;
                        @as(DWide, @ptrCast(@alignCast(dst_ptr + off))).* = val;
                        smem_v[four] = val;
                    }
                    if (comptime builtin.cpu.arch == .nvptx64) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                    if (sub < subs_per_stream / 2) {
                        const sub_out = stream * subs_per_stream + sub * 2;
                        quantizeSub32(
                            x.staged(f32, 0) + sub * 32,
                            b.regInts(xn_op.words, token) + sub_out * quant.act.words,
                            b.reg(xn_op.scales, token) + sub_out,
                            b.regAs(i32, xn_op.sums, token) + sub_out,
                        );
                    }
                } else {
                    var buf: [sub_elems]f32 = undefined;
                    inline for (0..4) |four| {
                        const off = four * 4;
                        const w_val = @as(WWide, @ptrCast(@alignCast(w_ptr + off))).*;
                        const val = (smem_v[four] * scale) * w_val;
                        @as(DWide, @ptrCast(@alignCast(dst_ptr + off))).* = val;
                        inline for (0..4) |k| buf[off + k] = val[k];
                    }
                    quant.act.quantizeSub(
                        quant.rows.act_order,
                        &buf,
                        b.regInts(xn_op.words, token) + sub_global * quant.act.words,
                        &b.reg(xn_op.scales, token)[sub_global],
                        &b.regAs(i32, xn_op.sums, token)[sub_global],
                    );
                }
            }
        };
        break :blk .{
            .name = "hc_norm_quant",
            .lanes = subs_per_stream,
            .items = nq_impl.items,
            .run = nq_impl.run,
            .scratch_bytes = scale_off + 16,
            .prepare = nq_impl.prepare,
            .prepareAfter = nq_impl.prepareAfter,
            .own_grid = true,
        };
    };

    // Phase 2: split-K4 `hc_down_inject` (`8192 -> 260`), weights loaded ONCE.
    const hc_down_phase = prefillSplitKQ8Gemm("hc_down_inject", down_field, down_rows, hc_dim, 4, xn_op, "hc_lo_inject_part");

    // Phase 3: sum 4 splits -> `hc_inject` + SiLU + quantize `hc_lo`.
    const hc_down_sum_phase: desc.Phase = blk: {
        const sum_impl = struct {
            fn items(rows: u32) u32 {
                return rows * low_rank;
            }
            fn run(x: anytype, b: anytype, item: u32) void {
                const token = item / low_rank;
                const idx = item % low_rank;
                const parts = b.reg("hc_lo_inject_part", token);
                const sum = (parts[idx] + parts[down_rows + idx]) + (parts[2 * down_rows + idx] + parts[3 * down_rows + idx]);
                const scaled = sum * inv_hc;
                x.staged(f32, 0)[idx] = scaled * mathx.fastSigmoid(scaled);
                if (idx < hc_mult) {
                    const inj_idx = low_rank + idx;
                    const inj_sum = (parts[inj_idx] + parts[down_rows + inj_idx]) + (parts[2 * down_rows + inj_idx] + parts[3 * down_rows + inj_idx]);
                    b.regEntry("hc_inject", token, slot_entry)[idx] = inj_sum * inv_hc;
                }
            }
            fn ctaAfter(x: anytype, b: anytype, first: u32) void {
                if (comptime quant.act.bits == 8) {
                    if (x.lane < lo_subs / 2) {
                        const token = first / low_rank;
                        const sub = x.lane * 2;
                        quantizeSub32(
                            x.staged(f32, 0) + x.lane * 32,
                            b.regInts(lo_op.words, token) + sub * quant.act.words,
                            b.reg(lo_op.scales, token) + sub,
                            b.regAs(i32, lo_op.sums, token) + sub,
                        );
                    }
                } else if (x.lane < lo_subs) {
                    const token = first / low_rank;
                    quant.act.quantizeSub(
                        quant.rows.act_order,
                        x.staged(f32, 0) + x.lane * sub_elems,
                        b.regInts(lo_op.words, token) + x.lane * quant.act.words,
                        &b.reg(lo_op.scales, token)[x.lane],
                        &b.regAs(i32, lo_op.sums, token)[x.lane],
                    );
                }
            }
        };
        break :blk .{
            .name = "hc_lo_sum_quant",
            .lanes = low_rank,
            .items = sum_impl.items,
            .run = sum_impl.run,
            .ctaAfter = sum_impl.ctaAfter,
            .scratch_bytes = low_rank * 4,
            .own_grid = true,
        };
    };

    // Phase 4: Tensor-Core `IMMA.16832` (`Q5_K`/`Q8_0`) / `IMMA.16816` (`Q6_K`)
    // `hc_gate_mix` + fused `quantizeSub32` of `cur` (`quant.act.bits == 8`):
    // L2-persistent CTA swizzle, `4` warps x `16` cols = `64` cols = 2 `Q8_32` blocks.
    if (comptime quant.act.bits == 8 and low_rank == 256 and width % 64 == 0) {
        const per_cta: u32 = 4; // 4 warps x 16 cols = 64 cols = 2 quantizeSub32 blocks
        const tile_t: u32 = comptime if (desc.prefill_rows >= 512) 32 else 16;
        const n_tiles: u32 = tile_t / 8;
        const col_warps: u32 = width / 16; // 128
        const scratch_bytes: u32 = 16 * tile_t * (16 + 4 + 4); // 12 KiB at tile_t=32 (4 CTAs/SM, REG:95, reused for 8 KiB `cur`)
        comptime std.debug.assert(scratch_bytes >= tile_t * 64 * 4);
        const gm_impl = struct {
            fn items(rows: u32) u32 {
                const tok_tiles = (rows + tile_t - 1) / tile_t;
                return tok_tiles * col_warps * quant.float.row_lanes;
            }
            fn run(x: anytype, b: anytype, item_lane: u32) void {
                if (comptime builtin.cpu.arch != .nvptx64) return;
                const live = b.step().rows;
                const tok_tiles = (live + tile_t - 1) / tile_t;
                const cta_id = item_lane / (per_cta * quant.float.row_lanes);
                const warp_local = x.lane / quant.float.row_lanes;
                const member = item_lane % quant.float.row_lanes;
                const col_cta = cta_id / tok_tiles;
                const tok_tile = cta_id % tok_tiles;
                const tile_start = tok_tile * tile_t;
                if (tile_start >= live) return;
                const tile_len: u32 = @min(tile_t, live - tile_start);

                const group_id = member >> 2;
                const tid = member & 3;
                const local_col0 = warp_local * 16 + group_id;
                const local_col1 = local_col0 + 8;
                const col0 = col_cta * 64 + local_col0;
                const col1 = col0 + 8;
                const sub_col_base = col_cta * 4;

                const fmt = comptime @TypeOf(b).format(up_field);
                const need_sums = comptime (fmt == .q5_k);
                const row_stride = comptime fmt.deviceBytes(low_rank, 1);
                const up_base = b.tensor(up_field);
                const w_space = comptime @typeInfo(@TypeOf(up_base)).pointer.attrs.@"addrspace" orelse .generic;
                const U32Const = *align(4) addrspace(w_space) const u32;
                const Wide16 = *align(16) addrspace(w_space) const @Vector(4, u32);

                stageImmaSuperblock(x, b, lo_op, tile_t, need_sums, tile_start, tile_len, 0);
                asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                var mixed_lo: [2 * n_tiles]f32 = @splat(0);
                var mixed_hi: [2 * n_tiles]f32 = @splat(0);
                var s: u32 = 0;
                while (s < hc_mult) : (s += 1) {
                    const row0_ptr = up_base + @as(u64, s * width + col0) * row_stride;
                    const row1_ptr = up_base + @as(u64, s * width + col1) * row_stride;
                    var accs_lo: [2 * n_tiles]f32 = @splat(0);
                    var accs_hi: [2 * n_tiles]f32 = @splat(0);
                    if (comptime fmt == .q6_k) {
                        const delta0: f32 = @as(*align(2) addrspace(w_space) const f16, @ptrCast(@alignCast(row0_ptr + 208))).*;
                        const delta1: f32 = @as(*align(2) addrspace(w_space) const f16, @ptrCast(@alignCast(row1_ptr + 208))).*;
                        var sub: u32 = 0;
                        while (sub < 16) : (sub += 1) {
                            const ql0 = loadU32Align2(row0_ptr + @as(usize, sub) * 8 + (tid & 1) * 4);
                            const qh0 = loadU32Align2(row0_ptr + 128 + @as(usize, sub) * 4);
                            const ql1 = loadU32Align2(row1_ptr + @as(usize, sub) * 8 + (tid & 1) * 4);
                            const qh1 = loadU32Align2(row1_ptr + 128 + @as(usize, sub) * 4);
                            const c0: u32 = switch (tid) {
                                0 => (ql0 & 0x0f0f0f0f) | ((qh0 & 0x03030303) << 4),
                                1 => (ql0 & 0x0f0f0f0f) | ((qh0 & 0x0c0c0c0c) << 2),
                                2 => ((ql0 >> 4) & 0x0f0f0f0f) | (qh0 & 0x30303030),
                                3 => ((ql0 >> 4) & 0x0f0f0f0f) | ((qh0 >> 2) & 0x30303030),
                                else => unreachable,
                            };
                            const c1: u32 = switch (tid) {
                                0 => (ql1 & 0x0f0f0f0f) | ((qh1 & 0x03030303) << 4),
                                1 => (ql1 & 0x0f0f0f0f) | ((qh1 & 0x0c0c0c0c) << 2),
                                2 => ((ql1 >> 4) & 0x0f0f0f0f) | (qh1 & 0x30303030),
                                3 => ((ql1 >> 4) & 0x0f0f0f0f) | ((qh1 >> 2) & 0x30303030),
                                else => unreachable,
                            };
                            const w_a0 = ((c0 | 0x80808080) - 0x20202020) ^ 0x80808080;
                            const w_a1 = ((c1 | 0x80808080) - 0x20202020) ^ 0x80808080;
                            const sc0: i8 = @bitCast(row0_ptr[192 + sub]);
                            const sc1: i8 = @bitCast(row1_ptr[192 + sub]);
                            const w_s0 = delta0 * @as(f32, @floatFromInt(sc0));
                            const w_s1 = delta1 * @as(f32, @floatFromInt(sc1));
                            imma16AccumSub(x, tile_t, false, sub, group_id, tid, w_a0, w_a1, w_s0, w_s1, 0, 0, &accs_lo, &accs_hi);
                        }
                    } else if (comptime fmt == .q5_k) {
                        const header0 = @as(Wide16, @ptrCast(@alignCast(row0_ptr))).*;
                        const qh0_lo = @as(U32Const, @ptrCast(@alignCast(row0_ptr + 16 + tid * 4))).*;
                        const qh0_hi = @as(U32Const, @ptrCast(@alignCast(row0_ptr + 32 + tid * 4))).*;
                        const header1 = @as(Wide16, @ptrCast(@alignCast(row1_ptr))).*;
                        const qh1_lo = @as(U32Const, @ptrCast(@alignCast(row1_ptr + 16 + tid * 4))).*;
                        const qh1_hi = @as(U32Const, @ptrCast(@alignCast(row1_ptr + 32 + tid * 4))).*;
                        inline for (0..8) |sub32| {
                            const f0 = quant.k_quants.decodeHeaderK4(header0, @intCast(sub32));
                            const f1 = quant.k_quants.decodeHeaderK4(header1, @intCast(sub32));
                            const pair: usize = sub32 >> 1;
                            const is_hi = (sub32 & 1) != 0;
                            const qh_shift: u5 = @intCast(sub32);
                            const off_lo = 48 + pair * 32 + tid * 4;
                            const nibs0_lo = @as(U32Const, @ptrCast(@alignCast(row0_ptr + off_lo))).*;
                            const nibs1_lo = @as(U32Const, @ptrCast(@alignCast(row1_ptr + off_lo))).*;
                            const nibs0_hi = @as(U32Const, @ptrCast(@alignCast(row0_ptr + off_lo + 16))).*;
                            const nibs1_hi = @as(U32Const, @ptrCast(@alignCast(row1_ptr + off_lo + 16))).*;
                            const low0_lo = if (is_hi) (nibs0_lo >> 4) & 0x0f0f0f0f else nibs0_lo & 0x0f0f0f0f;
                            const low1_lo = if (is_hi) (nibs1_lo >> 4) & 0x0f0f0f0f else nibs1_lo & 0x0f0f0f0f;
                            const low0_hi = if (is_hi) (nibs0_hi >> 4) & 0x0f0f0f0f else nibs0_hi & 0x0f0f0f0f;
                            const low1_hi = if (is_hi) (nibs1_hi >> 4) & 0x0f0f0f0f else nibs1_hi & 0x0f0f0f0f;
                            const high0_lo = ((qh0_lo >> qh_shift) & 0x01010101) << 4;
                            const high1_lo = ((qh1_lo >> qh_shift) & 0x01010101) << 4;
                            const high0_hi = ((qh0_hi >> qh_shift) & 0x01010101) << 4;
                            const high1_hi = ((qh1_hi >> qh_shift) & 0x01010101) << 4;
                            imma1632AccumSub32(x, tile_t, true, tile_len, @intCast(sub32), group_id, tid, low0_lo | high0_lo, low1_lo | high1_lo, low0_hi | high0_hi, low1_hi | high1_hi, f0.scale, f1.scale, f0.min, f1.min, &accs_lo, &accs_hi);
                        }
                    } else if (comptime fmt == .q8_0) {
                        const scales0_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row0_ptr + low_rank));
                        const scales1_f16: [*]align(2) addrspace(w_space) const f16 = @ptrCast(@alignCast(row1_ptr + low_rank));
                        inline for (0..8) |sub32| {
                            const ws0: f32 = scales0_f16[sub32];
                            const ws1: f32 = scales1_f16[sub32];
                            const off_lo = @as(usize, sub32) * 32 + tid * 4;
                            const w_a0 = @as(U32Const, @ptrCast(@alignCast(row0_ptr + off_lo))).*;
                            const w_a1 = @as(U32Const, @ptrCast(@alignCast(row1_ptr + off_lo))).*;
                            const w_a2 = @as(U32Const, @ptrCast(@alignCast(row0_ptr + off_lo + 16))).*;
                            const w_a3 = @as(U32Const, @ptrCast(@alignCast(row1_ptr + off_lo + 16))).*;
                            imma1632AccumSub32(x, tile_t, false, tile_len, @intCast(sub32), group_id, tid, w_a0, w_a1, w_a2, w_a3, ws0, ws1, 0, 0, &accs_lo, &accs_hi);
                        }
                    } else @compileError("hcMixPrefill expects Q5_K, Q6_K or Q8_0 up_field");

                    inline for (0..n_tiles) |nt| {
                        const t0: u32 = @intCast(nt * 8 + tid * 2);
                        const t1: u32 = t0 + 1;
                        if (t0 < tile_len) {
                            const xn0 = b.regEntry("hc_xn", tile_start + t0, slot_entry);
                            mixed_lo[2 * nt + 0] = @mulAdd(f32, xn0[s * width + col0], mathx.fastSigmoid(accs_lo[2 * nt + 0]), mixed_lo[2 * nt + 0]);
                            mixed_hi[2 * nt + 0] = @mulAdd(f32, xn0[s * width + col1], mathx.fastSigmoid(accs_hi[2 * nt + 0]), mixed_hi[2 * nt + 0]);
                        }
                        if (t1 < tile_len) {
                            const xn1 = b.regEntry("hc_xn", tile_start + t1, slot_entry);
                            mixed_lo[2 * nt + 1] = @mulAdd(f32, xn1[s * width + col0], mathx.fastSigmoid(accs_lo[2 * nt + 1]), mixed_lo[2 * nt + 1]);
                            mixed_hi[2 * nt + 1] = @mulAdd(f32, xn1[s * width + col1], mathx.fastSigmoid(accs_hi[2 * nt + 1]), mixed_hi[2 * nt + 1]);
                        }
                    }
                }
                asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                // Stage `cur_smem[tile_t][64]` for coalesced `STG.E.128` to `cur` + fused parallel `quantizeSub32`.
                const cur_smem = x.staged(f32, 0);
                inline for (0..n_tiles) |nt| {
                    const t0: u32 = @intCast(nt * 8 + tid * 2);
                    const t1: u32 = t0 + 1;
                    if (t0 < tile_len) {
                        cur_smem[t0 * 64 + local_col0] = mixed_lo[2 * nt + 0] * inv_hc;
                        cur_smem[t0 * 64 + local_col1] = mixed_hi[2 * nt + 0] * inv_hc;
                    }
                    if (t1 < tile_len) {
                        cur_smem[t1 * 64 + local_col0] = mixed_lo[2 * nt + 1] * inv_hc;
                        cur_smem[t1 * 64 + local_col1] = mixed_hi[2 * nt + 1] * inv_hc;
                    }
                }
                asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                const cur_smem_v4 = x.staged(@Vector(4, f32), 0);
                const total_v4 = tile_len * 16;
                var v_idx = x.lane;
                while (v_idx < total_v4) : (v_idx += per_cta * quant.float.row_lanes) {
                    const tok_off = v_idx >> 4;
                    const col_off = (v_idx & 15) * 4;
                    const dst = b.regEntry("cur", tile_start + tok_off, out_entry) + col_cta * 64 + col_off;
                    const d_space = comptime @typeInfo(@TypeOf(dst)).pointer.attrs.@"addrspace" orelse .generic;
                    @as(*align(16) addrspace(d_space) @Vector(4, f32), @ptrCast(@alignCast(dst))).* = cur_smem_v4[v_idx];
                }
                if (x.lane < tile_len * 2) {
                    const tok_off = x.lane >> 1;
                    const blk32 = x.lane & 1;
                    const tok = tile_start + tok_off;
                    const sub_col = sub_col_base + blk32 * 2;
                    quantizeSub32(
                        cur_smem + tok_off * 64 + blk32 * 32,
                        b.regInts("cur_q", tok) + sub_col * quant.act.words,
                        b.reg("cur_s", tok) + sub_col,
                        b.regAs(i32, "cur_n", tok) + sub_col,
                    );
                }
            }
        };
        const gate_mix_phase: desc.Phase = .{
            .name = "hc_gate_mix",
            .lanes = quant.float.row_lanes * per_cta,
            .items = gm_impl.items,
            .run = gm_impl.run,
            .scratch_bytes = scratch_bytes,
            .own_grid = true,
        };
        return &.{ norm_quant_phase, hc_down_phase, hc_down_sum_phase, gate_mix_phase };
    }

    // Fallback for `act.bits == 16`.
    const gate_mix_phase: desc.Phase = blk: {
        const col_width: u32 = 16;
        const per_cta: u32 = 16;
        const tile_t: u32 = 8;
        const one_bytes = prim.stagedBytes(lo_subs);
        const one_words = one_bytes / 4;
        const word_count = lo_subs * quant.act.words;
        comptime std.debug.assert(lo_subs == col_width and width % per_cta == 0);
        const gm_impl = struct {
            fn items(_: u32) u32 {
                return width * col_width;
            }
            fn run(x: anytype, b: anytype, item_lane: u32) void {
                if (comptime builtin.cpu.arch != .nvptx64) return;
                const col = item_lane / col_width;
                const member = item_lane % col_width;
                const live = b.step().rows;
                const fmt = comptime @TypeOf(b).format(up_field);
                const row_stride = comptime fmt.deviceBytes(low_rank, 1);
                const up_base = b.tensor(up_field);

                var w_weights: [hc_mult][4]u32 = undefined;
                var w_scales: [hc_mult]f32 = undefined;
                var w_mins: [hc_mult]f32 = @splat(0);
                if (comptime fmt == .q6_k) {
                    var raws: [hc_mult]quant.q6_k.SubQ6 = undefined;
                    inline for (0..hc_mult) |s| {
                        raws[s] = quant.q6_k.loadSubQ6(up_base + @as(u64, s * width + col) * row_stride, low_rank, member);
                    }
                    inline for (0..hc_mult) |s| {
                        const dec = quant.q6_k.unpackSubQ6(raws[s], member);
                        w_weights[s] = dec.weights;
                        w_scales[s] = dec.scale;
                    }
                } else if (comptime fmt == .q5_k) {
                    var raws: [hc_mult]quant.k_quants.SubQ5 = undefined;
                    inline for (0..hc_mult) |s| {
                        raws[s] = quant.k_quants.loadSubQ5(up_base + @as(u64, s * width + col) * row_stride, member);
                    }
                    inline for (0..hc_mult) |s| {
                        const dec = quant.k_quants.unpackSubQ5(raws[s], member);
                        w_weights[s] = dec.weights;
                        w_scales[s] = dec.scale;
                        w_mins[s] = dec.min;
                    }
                } else if (comptime fmt == .q8_0) {
                    const space = comptime @typeInfo(@TypeOf(up_base)).pointer.attrs.@"addrspace" orelse .generic;
                    const Wide = *align(16) addrspace(space) const @Vector(4, u32);
                    inline for (0..hc_mult) |s| {
                        const row_ptr = up_base + @as(u64, s * width + col) * row_stride;
                        w_weights[s] = @as(Wide, @ptrCast(@alignCast(row_ptr + @as(usize, member) * sub_elems))).*;
                        w_scales[s] = @as([*]align(2) addrspace(space) const f16, @ptrCast(@alignCast(row_ptr + low_rank)))[member / 2];
                    }
                } else @compileError("hcMixPrefill expects Q5_K, Q6_K or Q8_0 up_field");

                const smem_u32 = x.staged(u32, 0);
                const smem_f32 = x.staged(f32, 0);
                const smem_i32 = x.staged(i32, 0);

                var tile_start: u32 = 0;
                while (tile_start < live) : (tile_start += tile_t) {
                    const tile_len: u32 = @min(tile_t, live - tile_start);
                    stageOperandTile(x, b, lo_op, tile_t, tile_start, tile_len, 0, lo_subs);
                    asm volatile ("bar.sync 0;" ::: .{ .memory = true });

                    var t: u32 = 0;
                    while (t < tile_len) : (t += 1) {
                        const tok = tile_start + t;
                        const base_w = t * one_words;
                        const sq = smem_u32 + base_w + member * quant.act.words;
                        const act_s = smem_f32[base_w + word_count + member];
                        const act_n: f32 = if (comptime fmt == .q5_k) @floatFromInt(smem_i32[base_w + word_count + lo_subs + member]) else 0;
                        const normed = b.regEntry("hc_xn", tok, slot_entry);
                        var mixed: f32 = 0;
                        inline for (0..hc_mult) |s| {
                            var dot = @as(f32, @floatFromInt(quant.act.subSum(w_weights[s], sq))) * (w_scales[s] * act_s);
                            if (comptime fmt == .q5_k) dot = @mulAdd(f32, act_n, -(w_mins[s] * act_s), dot);
                            const g_val = quant.group.warpSum(col_width, dot);
                            if (member == 0) mixed += normed[s * width + col] * mathx.fastSigmoid(g_val);
                        }
                        if (member == 0) b.regEntry("cur", tok, out_entry)[col] = mixed * inv_hc;
                    }
                    if (tile_start + tile_t < live) asm volatile ("bar.sync 0;" ::: .{ .memory = true });
                }
            }
        };
        break :blk .{
            .name = "hc_gate_mix",
            .lanes = col_width * per_cta,
            .items = gm_impl.items,
            .run = gm_impl.run,
            .scratch_bytes = tile_t * one_bytes,
            .own_grid = true,
        };
    };

    // Phase 5: quantize `cur[tok][out_entry]` -> `cur_q/s/n[tok]`.
    const cur_quant_phase = prim.quantise("hc_cur_quant", "cur", out_entry, width, .{ .words = "cur_q", .scales = "cur_s", .sums = "cur_n" }, 0);

    return &.{ norm_quant_phase, hc_down_phase, hc_down_sum_phase, gate_mix_phase, cur_quant_phase };
}

/// Comptime-parameterized shared constants and paged KV helpers for Qwen4 prefill sub-modules.
pub fn PrefillCtx(comptime cfg: family.LayerConfig) type {
    return struct {
        /// Comptime Qwen4 prefill layer constant.
        pub const dims = cfg.dims;
        /// Comptime Qwen4 prefill layer constant.
        pub const width = dims.d_model;
        /// Comptime Qwen4 prefill layer constant.
        pub const hc_dim = dims.hcDim();
        /// Comptime Qwen4 prefill layer constant.
        pub const state_rows = cfg.stateRows();
        /// Comptime Qwen4 prefill layer constant.
        pub const ple_lags = (dims.ple_conv_kernel - 1) * dims.ple_ngram_size;
        /// Comptime Qwen4 prefill layer constant.
        pub const ple_cells = desc.shiftCells(ple_lags, state_rows);
        /// Comptime Qwen4 prefill layer constant.
        pub const inv_sqrt_width: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
        /// Comptime Qwen4 prefill layer constant.
        pub const conv_ch = dims.ssmConvChannels();
        /// Comptime Qwen4 prefill layer constant.
        pub const conv_lags = dims.ssm_conv_kernel - 1;
        /// Comptime Qwen4 prefill layer constant.
        pub const conv_cells = desc.shiftCells(conv_lags, state_rows);
        /// Comptime Qwen4 prefill layer constant.
        pub const ssm_slots: u32 = state_rows;
        /// Comptime Qwen4 prefill layer constant.
        pub const ssm_elems: u64 = @as(u64, dims.ssm_dt_rank) * dims.ssm_state_size * dims.ssm_state_size;
        /// Comptime Qwen4 prefill layer constant.
        pub const qkvz_rows = conv_ch + dims.ssm_d_inner;
        /// Comptime Qwen4 prefill layer constant.
        pub const head_dim = dims.ssm_state_size;
        /// Comptime Qwen4 prefill layer constant.
        pub const n_k_heads = dims.ssm_n_group;
        /// Comptime Qwen4 prefill layer constant.
        pub const n_v_heads = dims.ssm_dt_rank;
        /// Comptime Qwen4 prefill layer constant.
        pub const qk_width = n_k_heads * head_dim;
        /// Comptime Qwen4 prefill layer constant.
        pub const gdn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_head_dim = dims.head_dim;
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_n_head = dims.n_head;
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_n_kv = dims.n_kv_head;
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_gqa = qsa_n_head / qsa_n_kv;
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_q_width = qsa_n_head * qsa_head_dim;
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_q_full_rows = qsa_q_width * 2;
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_kv_width = qsa_n_kv * qsa_head_dim;
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(qsa_head_dim)));
        /// Comptime Qwen4 prefill layer constant.
        pub const rope_dims = dims.rope_dims;
        /// Comptime Qwen4 prefill layer constant.
        pub const rope_half = rope_dims / 2;
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_heads = dims.indexer_heads;
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_dim = dims.indexer_dim;
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_dim)));
        /// Comptime Qwen4 prefill layer constant.
        pub const kpool = dims.compress_ratio;
        /// Comptime Qwen4 prefill layer constant.
        pub const max_pools = cfg.max_ctx / kpool;
        /// Comptime Qwen4 prefill layer constant.
        pub const max_top_pools = dims.indexer_top_k / kpool;
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_flash_splits = qsa_prefill_splits;
        /// Comptime Qwen4 prefill layer constant.
        pub const KvElem = f16;
        /// Comptime Qwen4 prefill layer constant.
        pub const kv_q8: bool = (cfg.kv_format == .q8_0);
        /// Comptime Qwen4 prefill layer constant.
        pub const kv_q4: bool = (cfg.kv_format == .q4_1);
        /// Comptime Qwen4 prefill layer constant.
        pub const kv_host_stage: bool = cfg.kv_host and kv_q4;
        /// Comptime Qwen4 prefill layer constant.
        pub const kv_stage_max_pools: u32 = @min(kv_stage_max_pools_cap, max_pools);
        /// Comptime Qwen4 prefill layer constant.
        pub const kv_stage_pos_bytes: u32 = qsa_n_kv * 2 * sealkv.head_bytes;
        /// Comptime Qwen4 prefill layer constant.
        pub const kv_stage_pool_bytes: u32 = kpool * kv_stage_pos_bytes;
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_i8: bool = kv_q8 or kv_q4;
        /// Comptime Qwen4 prefill layer constant.
        pub const paged: bool = (cfg.max_slots > 1);
        /// Comptime Qwen4 prefill layer constant.
        pub const page_size: u32 = cfg.page_size;
        /// Comptime Qwen4 prefill layer constant.
        pub const page_shift: u5 = std.math.log2_int(u32, page_size);
        /// Comptime Qwen4 prefill layer constant.
        pub const pools_per_page: u32 = page_size / kpool;
        /// Comptime Qwen4 prefill layer constant.
        pub const pool_page_shift: u5 = std.math.log2_int(u32, pools_per_page);
        /// Comptime Qwen4 prefill layer constant.
        pub const max_pages: u32 = (cfg.max_ctx + page_size - 1) / page_size;
        /// Comptime Qwen4 prefill layer constant.
        pub const ple_slot_stride: u64 = @as(u64, hc_dim) * ple_cells;
        /// Comptime Qwen4 prefill layer constant.
        pub const conv_slot_stride: u64 = @as(u64, conv_ch) * conv_cells;
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_raw_ring: u32 = family.idxRawRing(kpool, state_rows);
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_raw_mask: u32 = idx_raw_ring - 1;
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_raw_slot_stride: u64 = @as(u64, idx_raw_ring) * idx_dim;
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_pool_offset_f32: u64 = @as(u64, cfg.max_slots) * idx_raw_slot_stride;
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_pool_q_offset_bytes: u64 = idx_pool_offset_f32 * @sizeOf(f32);
        /// Comptime Qwen4 prefill layer constant.
        pub const idx_pool_s_offset_f32: u64 = idx_pool_offset_f32 + @as(u64, max_pools) * (idx_dim / 4);
        /// Comptime Qwen4 prefill layer constant.
        pub const q8_sub_elems: u32 = 32;
        /// Comptime Qwen4 prefill layer constant.
        pub const q8_subs_per_head: u32 = qsa_head_dim / q8_sub_elems;

        /// Comptime Qwen4 prefill layer constant.
        pub const inv_freqs: [rope_half]f32 = blk: {
            @setEvalBranchQuota(100_000);
            var table: [rope_half]f32 = undefined;
            for (0..rope_half) |i| {
                const exp_val = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rope_dims));
                table[i] = @floatCast(std.math.pow(f64, @as(f64, dims.rope_freq_base), exp_val));
            }
            break :blk table;
        };

        /// Comptime Qwen4 prefill layer constant.
        pub const cur_op: Operand = .{ .words = "cur_q", .scales = "cur_s", .sums = "cur_n" };
        /// Comptime Qwen4 prefill layer constant.
        pub const gdn_op: Operand = .{ .words = "gdn_final_q", .scales = "gdn_final_s", .sums = "gdn_final_n" };
        /// Comptime Qwen4 prefill layer constant.
        pub const qsa_op: Operand = .{ .words = "qsa_gated_q", .scales = "qsa_gated_s", .sums = "qsa_gated_n" };

        /// Target sequence slot for single-slot batched prefill (`0` when unpaged).
        pub inline fn targetSlot(b: anytype) u32 {
            if (comptime !paged) return 0;
            return b.regInts("row_slot", 0)[0];
        }

        /// Paged KV helper instantiation for prefill.
        pub const kv_ops = ops.attn.PagedKv(.{
            .n_kv_head = qsa_n_kv,
            .head_dim = qsa_head_dim,
            .paged = paged,
            .max_pages = max_pages,
            .page_shift = page_shift,
            .pool_page_shift = pool_page_shift,
            .sink_tokens = sealkv.sink_tokens,
        });

        /// Logical-to-physical token position lookup.
        pub inline fn physPos(b: anytype, slot: u32, pos: u32) u32 {
            return kv_ops.physPos(b, slot, pos);
        }

        /// Logical-to-physical k-pool index lookup.
        pub inline fn physPool(b: anytype, slot: u32, pool_idx: u32) u32 {
            return kv_ops.physPool(b, slot, pool_idx);
        }
    };
}
