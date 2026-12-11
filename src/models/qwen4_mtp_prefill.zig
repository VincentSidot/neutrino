//! Companion batched-prefill model for Qwen4-35B-A3B native MTP (`blk.40`).
//!
//! Shares 100 % of `blk.40.*` weights and 1-layer QSA KV/indexer state with
//! `qwen4_mtp` and `token_embd.weight` with `qwen4_35b_a3b` via
//! `Engine.initSharedDual` (0 bytes of weights or KV duplicated), allocating
//! only compact aliased scratch registers (~78 MiB at `r=256`). Cuts MTP KV
//! catch-up during prefill from `~340–390 ms` (`max_rows=4`) to `~15–20 ms`.

const std = @import("std");
const model = @import("model");
const runtime = @import("runtime");
const blocks = @import("blocks");
const qwen4 = blocks.qwen4;
const main_model = @import("qwen4_35b_a3b.zig");
const mtp_model = @import("qwen4_mtp.zig");

/// Dimensions shared with the backbone.
pub const dims = main_model.dims;

/// Capped at 256 rows so scratch registers stay ~78 MiB while still saturating
/// the RTX 3090 on the single `blk.40` QSA layer.
pub const limits: model.budget.Limits = .{
    .max_ctx = main_model.limits.max_ctx,
    .max_rows = @min(@as(u32, 256), @max(@as(u32, 1), model.desc.prefill_rows)),
    .kv_format = main_model.limits.kv_format,
    .kv_host = main_model.limits.kv_host,
    .kv_hot_blocks = main_model.limits.kv_hot_blocks,
    .max_slots = 1,
};

fn mtpPrep(_: u32, _: u32) model.desc.Block {
    return .of(qwen4.MtpPrep(dims));
}

fn mtpLayer(_: u32, _: u32) model.desc.Block {
    return .of(qwen4.Layer(.{
        .dims = dims,
        .kind = .qsa,
        .has_ple = false,
        .max_ctx = limits.max_ctx,
        .max_rows = limits.max_rows,
        .state_rows = main_model.limits.max_rows,
        .is_prefill = true,
        .kv_format = limits.kv_format,
        .kv_host = limits.kv_host,
    }));
}

/// Batched MTP catch-up model description (MtpPrep + blk.40 QSA prefill + Advance; no Head).
pub const desc: model.Desc = .{
    .name = "qwen4-mtp-prefill",
    .arch = "qwen4exp",
    .registers = qwen4.prefill.mtpRegisters(dims, limits.max_ctx, limits.kv_host and limits.kv_format == .q4_1),
    .program = &.{
        .{ .layers = .{ .from = mtp_model.mtp_layer, .end = mtp_model.mtp_layer + 1, .make = mtpPrep } },
        .{ .layers = .{ .from = mtp_model.mtp_layer, .end = mtp_model.mtp_layer + 1, .make = mtpLayer } },
        .{ .block = .of(blocks.common.advance) },
    },
};

/// Bound to `qwen4_mtp.profile` with `token_embd.weight` marked shared (resolved
/// against `main_model.layout`) and `blk.40.*` own tensors resolved at runtime
/// against `mtp_model.layout` via `fillSharedDual`.
pub const bound = model.resolve.resolve(desc, mtp_model.profile, .{
    .allow_unused = true,
    .shared = &.{"token_embd.weight"},
});

/// Layout and plans shared by the host and the kernels.
pub const layout = runtime.Layout(bound, limits);

test "qwen4_mtp_prefill registers stay compact (<= 96 MiB base + tiled qsa_idx_scores + optional stage)" {
    const score_rows: u64 = @min(limits.max_rows, qwen4.prefill.idx_score_tile_rows);
    const idx_scores_bytes: u64 = score_rows * (limits.max_ctx / dims.compress_ratio) * @sizeOf(f32);
    const stage_bytes: u64 = if (limits.kv_host and limits.kv_format == .q4_1) 48 * (1 << 20) else 0;
    try std.testing.expect(layout.registers_bytes <= 96 * (1 << 20) + idx_scores_bytes + stage_bytes);
}
