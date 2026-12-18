//! Reusable Mixture-of-Experts (MoE) GPU primitives (`#31`):
//! - Elastic VRAM expert pointer indirection (`expertRow`) + routing telemetry (`logMoePick`).
//! - Generic Top-K softmax routing helper for CPU twins and new MoE families.

const std = @import("std");
const mathx = @import("mathx");

/// Resolves the device pointer to row `row` of expert `expert` in MoE tensor `field`.
/// When `elastic_vram == true`, dereferences the `[n_experts]u64` device pointer table
/// stored in `b.tensor(field)` (allowing per-expert VRAM / Zero-Copy PCIe residency);
/// otherwise computes the flat contiguous offset `(expert * exp_rows + row) * row_bytes`.
pub inline fn expertRow(
    b: anytype,
    comptime field: []const u8,
    expert: u32,
    row: u32,
    comptime exp_rows: u32,
    comptime row_bytes: u64,
    comptime elastic_vram: bool,
) @TypeOf(b.tensor(field)) {
    const base = b.tensor(field);
    if (comptime elastic_vram) {
        const space = comptime @typeInfo(@TypeOf(base)).pointer.attrs.@"addrspace" orelse .generic;
        const table: [*]addrspace(space) const u64 = @ptrCast(@alignCast(base));
        const exp_base: @TypeOf(base) = @ptrFromInt(table[expert]);
        return exp_base + @as(u64, row) * row_bytes;
    }
    return base + (@as(u64, expert) * exp_rows + row) * row_bytes;
}

/// Records the selected expert index `expert` into `b.moeLog()` when `elastic_vram == true`
/// so the host `ElasticExpertPool` can drive adaptive `W-TinyLFU` / `Decay-LFU` caching.
pub inline fn logMoePick(
    b: anytype,
    token: u32,
    pick: u32,
    expert: u32,
    comptime n_layers: u32,
    comptime max_rows: u32,
    comptime top_k: u32,
    comptime elastic_vram: bool,
) void {
    if (comptime elastic_vram) {
        const lyr = b.layer();
        if (lyr < n_layers) {
            b.moeLog()[(@as(u64, lyr) * max_rows + token) * top_k + pick] = expert;
        }
    }
}

/// Selects the `top_k` highest-scoring experts from `logits` and writes their
/// normalized softmax weights into `out_ids` / `out_weights`.
pub fn selectTopKSoftmax(
    logits: []const f32,
    comptime top_k: usize,
    out_ids: *[top_k]u32,
    out_weights: *[top_k]f32,
    comptime renormalize: bool,
) void {
    var max_v: f32 = -std.math.inf(f32);
    for (logits) |v| max_v = @max(max_v, v);
    var sum_all: f32 = 0.0;
    for (logits) |v| sum_all += mathx.exp(v - max_v);

    var best_vals: [top_k]f32 = @splat(-std.math.inf(f32));
    out_ids.* = @splat(0);
    for (logits, 0..) |v, idx| {
        if (v <= best_vals[top_k - 1]) continue;
        var pos: usize = top_k - 1;
        while (pos > 0 and v > best_vals[pos - 1]) : (pos -= 1) {
            best_vals[pos] = best_vals[pos - 1];
            out_ids[pos] = out_ids[pos - 1];
        }
        best_vals[pos] = v;
        out_ids[pos] = @intCast(idx);
    }

    var sum_top: f32 = 0.0;
    for (0..top_k) |i| {
        out_weights[i] = mathx.exp(best_vals[i] - max_v) / sum_all;
        sum_top += out_weights[i];
    }
    if (comptime renormalize) {
        const inv = if (sum_top > 0.0) 1.0 / sum_top else 0.0;
        for (0..top_k) |i| out_weights[i] *= inv;
    }
}

/// Shared pinned-mailbox and `moe_probs` control-block layout for Hybrid GPU+CPU
/// Cold-Expert MoE execution (`#117`). Shared by NVPTX kernels and the host AVX2
/// worker pool so byte offsets cannot drift.
pub const hybrid_mailbox = struct {
    /// Magic word written to `moe_probs[ctrl_word_offset]` when hybrid CPU-MoE is active.
    pub const ctrl_magic: u32 = 0xc0de_0001;
    /// Starting `u32` word index in `moe_probs` row 0 (words `0..7` belong to CASE `#94`).
    pub const ctrl_word_offset: usize = 8;
    /// Number of `u32` words in the hybrid control block (`moe_probs[8..15]`).
    pub const ctrl_words: usize = 8;
    /// VRAM sync word `[16]`: `wait_seq` (`0` = no cold experts this layer, skip join).
    pub const sync_wait_seq_word: usize = 16;
    /// VRAM sync word `[17]`: `vram_done` (`0 -> 1` written by sole PCIe poller CTA).
    pub const sync_vram_done_word: usize = 17;
    /// VRAM sync word `[18]`: `vram_poller` (`0 -> 1` atomic claim for sole PCIe poller).
    pub const sync_vram_poller_word: usize = 18;
    /// VRAM sync word `[19]`: `seq_counter` (monotonic `u32` incremented per cold layer).
    pub const sync_seq_counter_word: usize = 19;
    /// VRAM sync word `[20]`: `cold_mask` bitmask of active cold tokens for the current layer.
    pub const sync_cold_mask_word: usize = 20;

    /// Control flag bit 0: set when `quant.act.bits == 16` (clear for `act_bits == 8`).
    pub const flag_act_bits_16: u32 = 1;

    /// Maximum decode rows supported by the pinned mailbox (`cfg.max_rows <= 8`).
    pub const max_rows: usize = 8;
    /// Maximum routed experts per token supported by the mailbox.
    pub const max_top_k: usize = 8;
    /// Maximum model width (`d_model`) supported by the mailbox (`2048` for Qwen4).
    pub const max_d_model: usize = 2048;
    /// Maximum `cur_q` u32 words per row (`2048 / 16 * 8 = 1024` for 16-bit acts).
    pub const cur_q_stride_u32: usize = 1024;
    /// Maximum `cur_s` / `cur_n` entries per row (`2048 / 16 = 128`).
    pub const cur_sub_stride_u32: usize = 128;

    /// Cache-line 0 word 0 (byte `0`): GPU -> CPU request sequence (`st.release.sys`).
    pub const req_seq_u32: usize = 0;
    /// Cache-line 0 word 1 (byte `4`): layer index (`0..n_layers-1`).
    pub const layer_u32: usize = 1;
    /// Cache-line 0 word 2 (byte `8`): active live decode rows (`1..max_rows`).
    pub const live_rows_u32: usize = 2;
    /// Cache-line 0 word 3 (byte `12`): bitmask of rows with `>= 1` cold expert.
    pub const cold_mask_u32: usize = 3;

    /// Cache-line 1 word 0 (byte `64`): CPU -> GPU completion sequence (`@atomicStore(.release)`).
    pub const done_seq_u32: usize = 16;

    /// Bytes `128..383`: `[max_rows][max_top_k]u32` cold expert IDs (`0xffff_ffff` = not cold).
    pub const cold_ids_u32: usize = 32;
    /// Bytes `384..639`: `[max_rows][max_top_k]f32` router weights for cold picks.
    pub const cold_weights_u32: usize = 96;
    /// Bytes `640..33407`: `[max_rows][1024]u32` quantized `cur_q` operand per row.
    pub const cur_q_u32: usize = 160;
    /// Bytes `33408..37503`: `[max_rows][128]f32` activation sub-block scales `cur_s`.
    pub const cur_s_u32: usize = 8352;
    /// Bytes `37504..41599`: `[max_rows][128]i32` activation sub-block sums `cur_n`.
    pub const cur_n_u32: usize = 9376;
    /// Bytes `41600..107135`: `[max_rows][2048]f32` CPU cold-expert weighted sum output.
    pub const out_u32: usize = 10400;

    /// Total pinned host allocation size (`128 KiB`, page-aligned).
    pub const total_bytes: usize = 128 * 1024;

    /// Sentinel value marking a non-cold or skipped slot in `cold_ids`.
    pub const invalid_expert: u32 = 0xffff_ffff;

    /// Encodes the 8-word control block for `moe_probs[8..15]`.
    pub fn encodeControl(
        enabled: bool,
        act_bits_16: bool,
        mailbox_dev: u64,
        host_base: u64,
        host_end: u64,
    ) [ctrl_words]u32 {
        if (!enabled or mailbox_dev == 0) return @splat(0);
        return .{
            ctrl_magic,
            if (act_bits_16) flag_act_bits_16 else 0,
            @truncate(mailbox_dev),
            @truncate(mailbox_dev >> 32),
            @truncate(host_base),
            @truncate(host_base >> 32),
            @truncate(host_end),
            @truncate(host_end >> 32),
        };
    }
};

test "selectTopKSoftmax picks top-k in descending order and renormalizes" {
    const logits = [_]f32{ 0.1, 2.5, -1.0, 4.0, 1.2, 3.0 };
    var ids: [2]u32 = undefined;
    var w: [2]f32 = undefined;
    selectTopKSoftmax(&logits, 2, &ids, &w, true);
    try std.testing.expectEqual(@as(u32, 3), ids[0]);
    try std.testing.expectEqual(@as(u32, 5), ids[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), w[0] + w[1], 1e-6);
    try std.testing.expect(w[0] > w[1]);
}
