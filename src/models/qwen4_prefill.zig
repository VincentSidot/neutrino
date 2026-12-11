//! Companion batched-prefill model (`rows = 32..64`) for Qwen4-35B-A3B.
//!
//! Shares 100 % of `weights` and 100 % of persistent `state` (`kv`, `idx_k`,
//! `ssm_state`, `ssm_conv`, `ple_conv`) with `qwen4_35b_a3b` via
//! `Engine.initSharedAll`, allocating only its compact scratch registers
//! (~24 MiB at 32 rows, ~48 MiB at 64 rows) and omitting `Head` (`output.weight`)
//! so every prompt chunk skips LM-head projection until the final decode token.

const std = @import("std");
const model = @import("model");
const runtime = @import("runtime");
const blocks = @import("blocks");
const qwen4 = blocks.qwen4;
const main_model = @import("qwen4_35b_a3b.zig");

/// Dimensions shared with the backbone.
pub const dims = main_model.dims;

/// Worst case the prefill scratch registers are sized for (`-Dprefill-rows`,
/// default 32). Context length and KV format match the backbone.
pub const limits: model.budget.Limits = .{
    .max_ctx = main_model.limits.max_ctx,
    .max_rows = @max(@as(u32, 1), model.desc.prefill_rows),
    .kv_format = main_model.limits.kv_format,
    .kv_host = main_model.limits.kv_host,
    .kv_hot_blocks = main_model.limits.kv_hot_blocks,
    .max_slots = main_model.limits.max_slots,
    .page_size = main_model.limits.page_size,
};

fn layer(idx: u32, _: u32) model.desc.Block {
    return .of(qwen4.Layer(.{
        .dims = dims,
        .kind = if (idx % main_model.full_attention_interval == main_model.full_attention_interval - 1) .qsa else .delta_net,
        .has_ple = idx == main_model.ple_layer,
        .max_ctx = limits.max_ctx,
        .max_rows = limits.max_rows,
        .state_rows = main_model.limits.max_rows,
        .is_prefill = true,
        .kv_format = limits.kv_format,
        .max_slots = limits.max_slots,
        .page_size = limits.page_size,
        .elastic_vram = model.desc.elastic_vram,
        .kv_host = limits.kv_host,
    }));
}

/// The batched-prefill model description (Embed + 40 layers + Advance; no Head).
pub const desc: model.Desc = .{
    .name = "qwen4-prefill",
    .arch = "qwen4exp",
    .registers = qwen4.prefill.registers(dims, limits.max_ctx, limits.max_slots, limits.kv_host and limits.kv_format == .q4_1),
    .program = &.{
        .{ .block = .of(qwen4.Embed(dims)) },
        .{ .layers = .{ .from = 0, .end = main_model.n_layer, .make = layer } },
        .{ .block = .of(blocks.common.advance) },
    },
};

/// Bound to the backbone's Shard 1 profile (unused `output.*` and `blk.40.*`
/// tensors allowed; all active tensors are resolved at runtime against
/// `qwen4_35b_a3b`'s device weights arena via `fillSharedAll`).
pub const bound = model.resolve.resolve(desc, main_model.profile, .{
    .allow_unused = true,
    .elastic_experts = model.desc.elastic_vram,
});

/// Layout and plans shared by the host and the prefill kernels.
pub const layout = runtime.Layout(bound, limits);

test "qwen4_prefill registers stay compact (<= 64 MiB at 32 rows)" {
    const chunks: u64 = @max(@as(u64, 1), @as(u64, (limits.max_rows + 31) / 32));
    try std.testing.expect(layout.registers_bytes <= @as(u64, 64) * (1 << 20) * chunks);
}
