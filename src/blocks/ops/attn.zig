//! Reusable Paged & Contiguous KV-Cache addressing, `Q8_0` / `SealKV Q4_1`
//! helpers, and online-softmax FlashDecoding state for GQA attention (`#31`).

const std = @import("std");
const mathx = @import("mathx");
const quant = @import("quant");

/// Compile-time geometry for a paged or contiguous KV-cache buffer.
pub const PagedKvConfig = struct {
    n_kv_head: u32,
    head_dim: u32,
    paged: bool,
    max_pages: u32 = 0,
    page_shift: u5 = 6,
    pool_page_shift: u5 = 3,
    sink_tokens: u32 = 16,
    q8_sub_elems: u32 = 32,
};

/// Generates comptime-specialized zero-overhead KV-cache address helpers
/// (`physPos`, `physPool`, `keys`, `values`, `keyHeadQ8`, `keyHeadQ4`, `sinkKeys`,
/// `storeQ8SubBlock`, `loadQ8Elem`) shared across decode and prefill blocks.
pub fn PagedKv(comptime cfg: PagedKvConfig) type {
    const kv_width: u64 = @as(u64, cfg.n_kv_head) * cfg.head_dim;
    const page_mask: u32 = (@as(u32, 1) << cfg.page_shift) - 1;
    const pool_page_mask: u32 = (@as(u32, 1) << cfg.pool_page_shift) - 1;
    const q8_head_bytes: u64 = quant.Format.q8_0.bytesFor(cfg.head_dim);
    const q8_pos_bytes: u64 = 2 * @as(u64, cfg.n_kv_head) * q8_head_bytes;
    const q4_head_bytes: u64 = quant.Format.q4_1.bytesFor(cfg.head_dim);
    const q4_pos_bytes: u64 = 2 * @as(u64, cfg.n_kv_head) * q4_head_bytes;
    const sink_slot_stride: u64 = @as(u64, cfg.sink_tokens) * 2 * kv_width;

    return struct {
        /// Translates logical token position `pos` in sequence `slot` to physical KV index.
        pub inline fn physPos(b: anytype, slot: u32, pos: u32) u32 {
            if (comptime !cfg.paged) return pos;
            const pt = b.pageTable();
            const phys_page = pt[@as(u64, slot) * cfg.max_pages + (pos >> cfg.page_shift)];
            return (phys_page << cfg.page_shift) | (pos & page_mask);
        }

        /// Translates logical pool index `pool_idx` in sequence `slot` to physical pool index.
        pub inline fn physPool(b: anytype, slot: u32, pool_idx: u32) u32 {
            if (comptime !cfg.paged) return pool_idx;
            const pt = b.pageTable();
            const phys_page = pt[@as(u64, slot) * cfg.max_pages + (pool_idx >> cfg.pool_page_shift)];
            return (phys_page << cfg.pool_page_shift) | (pool_idx & pool_page_mask);
        }

        /// Pointer to dense (`f16` / `f32`) K vector at physical position `pos`.
        pub inline fn keys(comptime Elem: type, b: anytype, pos: u32) @TypeOf(b.stateAs(Elem, "kv")) {
            return b.stateAs(Elem, "kv") + @as(u64, pos) * 2 * kv_width;
        }

        /// Pointer to dense (`f16` / `f32`) V vector at physical position `pos`.
        pub inline fn values(comptime Elem: type, b: anytype, pos: u32) @TypeOf(b.stateAs(Elem, "kv")) {
            return b.stateAs(Elem, "kv") + (@as(u64, pos) * 2 + 1) * kv_width;
        }

        /// Byte pointer to one `Q8_0` K head at physical position `pos`.
        pub inline fn keyHeadQ8(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return b.stateAs(u8, "kv") + @as(u64, pos) * q8_pos_bytes + @as(u64, kv_head) * q8_head_bytes;
        }

        /// Byte pointer to one `Q8_0` V head at physical position `pos`.
        pub inline fn valHeadQ8(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return b.stateAs(u8, "kv") + @as(u64, pos) * q8_pos_bytes + @as(u64, cfg.n_kv_head + kv_head) * q8_head_bytes;
        }

        /// Byte pointer to one `SealKV q4_1` K head at physical position `pos`.
        pub inline fn keyHeadQ4(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return b.stateAs(u8, "kv") + @as(u64, pos) * q4_pos_bytes + @as(u64, kv_head) * q4_head_bytes;
        }

        /// Byte pointer to one `SealKV q4_1` V head at physical position `pos`.
        pub inline fn valHeadQ4(b: anytype, pos: u32, kv_head: u32) @TypeOf(b.stateAs(u8, "kv")) {
            return b.stateAs(u8, "kv") + @as(u64, pos) * q4_pos_bytes + @as(u64, cfg.n_kv_head + kv_head) * q4_head_bytes;
        }

        /// Rotated F16 sink buffer pointer for K (`pos < cfg.sink_tokens`, VRAM-resident).
        pub inline fn sinkKeys(comptime Elem: type, b: anytype, slot: u32, pos: u32) @TypeOf(b.stateAs(Elem, "kv_sink")) {
            const base = if (comptime cfg.paged) @as(u64, slot) * sink_slot_stride else 0;
            return b.stateAs(Elem, "kv_sink") + base + @as(u64, pos) * 2 * kv_width;
        }

        /// Rotated F16 sink buffer pointer for V (`pos < cfg.sink_tokens`, VRAM-resident).
        pub inline fn sinkValues(comptime Elem: type, b: anytype, slot: u32, pos: u32) @TypeOf(b.stateAs(Elem, "kv_sink")) {
            const base = if (comptime cfg.paged) @as(u64, slot) * sink_slot_stride else 0;
            return b.stateAs(Elem, "kv_sink") + base + (@as(u64, pos) * 2 + 1) * kv_width;
        }

        /// Mutable pointer to per-subblock F16 scales following the quantized `i8` head payload.
        pub inline fn q8HeadScalesPtr(head_ptr: anytype) [*]align(16) addrspace(@typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic) f16 {
            return @ptrCast(@alignCast(head_ptr + cfg.head_dim));
        }

        /// Const pointer to per-subblock F16 scales following the quantized `i8` head payload.
        pub inline fn q8HeadScalesConst(head_ptr: anytype) [*]align(16) addrspace(@typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic) const f16 {
            return @ptrCast(@alignCast(head_ptr + cfg.head_dim));
        }

        /// Quantizes one scaled float value to symmetric signed 8-bit integer (`[-127, 127]`).
        pub inline fn quantI8(val: f32, inv_scale: f32) i8 {
            const clamped = std.math.clamp(@round(val * inv_scale), -127.0, 127.0);
            return @intFromFloat(clamped);
        }

        /// Quantizes and stores one `q8_0` sub-block of `src` into `head_ptr`.
        pub inline fn storeQ8SubBlock(src: anytype, head_ptr: anytype, sub: u32) void {
            const base = sub * cfg.q8_sub_elems;
            var max_abs: f32 = 0.0;
            for (0..cfg.q8_sub_elems) |off| max_abs = @max(max_abs, @abs(src[base + off]));
            const scale: f32 = max_abs * (1.0 / 127.0);
            const inv_scale: f32 = if (max_abs > 0.0) 127.0 / max_abs else 0.0;
            const qs_ptr: [*]addrspace(@typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic) i8 = @ptrCast(head_ptr);
            for (0..cfg.q8_sub_elems) |off| {
                qs_ptr[base + off] = quantI8(src[base + off], inv_scale);
            }
            q8HeadScalesPtr(head_ptr)[sub] = @floatCast(scale);
        }

        /// Dequantizes element `dim` from a `q8_0` KV head buffer.
        pub inline fn loadQ8Elem(head_ptr: anytype, dim: u32) f32 {
            const qs_ptr: [*]addrspace(@typeInfo(@TypeOf(head_ptr)).pointer.attrs.@"addrspace" orelse .generic) const i8 = @ptrCast(head_ptr);
            const scale: f32 = q8HeadScalesConst(head_ptr)[dim / cfg.q8_sub_elems];
            return @as(f32, @floatFromInt(qs_ptr[dim])) * scale;
        }
    };
}

/// Online-softmax running state (`m`, `l`) for FlashDecoding / FlashAttention.
pub const OnlineSoftmax = struct {
    max_score: f32 = -std.math.inf(f32),
    sum_exp: f32 = 0.0,

    /// Updates `(max_score, sum_exp)` with a new logit `score` and returns
    /// `(old_scale, new_weight)` so callers can rescale their accumulator `acc = acc * old_scale + new_weight * v`.
    pub inline fn update(self: *OnlineSoftmax, score: f32) struct { old_scale: f32, weight: f32 } {
        const new_max = @max(self.max_score, score);
        const old_scale = if (self.sum_exp == 0.0) 0.0 else mathx.exp(self.max_score - new_max);
        const weight = mathx.exp(score - new_max);
        self.max_score = new_max;
        self.sum_exp = self.sum_exp * old_scale + weight;
        return .{ .old_scale = old_scale, .weight = weight };
    }
};

test "OnlineSoftmax matches exact two-pass softmax" {
    const scores = [_]f32{ -1.5, 2.3, 0.4, 4.1, -0.2 };
    const values = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };

    var st: OnlineSoftmax = .{};
    var acc: f32 = 0.0;
    for (scores, values) |sc, v| {
        const u = st.update(sc);
        acc = acc * u.old_scale + u.weight * v;
    }
    const online_out = acc / st.sum_exp;

    var max_s: f32 = -std.math.inf(f32);
    for (scores) |sc| max_s = @max(max_s, sc);
    var denom: f32 = 0.0;
    var num: f32 = 0.0;
    for (scores, values) |sc, v| {
        const w = @exp(sc - max_s);
        denom += w;
        num += w * v;
    }
    try std.testing.expectApproxEqAbs(num / denom, online_out, 1e-5);
}
