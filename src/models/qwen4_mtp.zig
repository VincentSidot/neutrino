//! Qwen4-35B-A3B native Multi-Token Prediction (MTP, `blk.40`) draft block.
//!
//! Shares `token_embd.weight` (350 MB) and `output.weight` (417 MB) directly
//! from the backbone's device weights buffer via `resolve.Options.shared`, so
//! loading `blk.40` adds only its 30 private tensors (~590 MB) and 1-layer
//! QSA KV + indexer cache (~10.5 MiB).
//!
//! `Advance` is placed immediately after `blk.40` and before `MtpHead`, so
//! catching up the MTP KV cache on accepted/prefill tokens can run the prefix
//! `[0 .. catchup_launches]` without paying for `output.weight` logits.

const std = @import("std");
const model = @import("model");
const runtime = @import("runtime");
const blocks = @import("blocks");
const qwen4 = blocks.qwen4;
const main_model = @import("qwen4_35b_a3b.zig");

/// Dimensions shared with the backbone.
pub const dims = main_model.dims;

/// Worst case the MTP buffers are sized for (matches backbone, always solo `max_slots = 1`).
pub const limits: model.budget.Limits = .{
    .max_ctx = main_model.limits.max_ctx,
    .max_rows = main_model.limits.max_rows,
    .kv_format = main_model.limits.kv_format,
    .kv_host = main_model.limits.kv_host,
    .kv_hot_blocks = main_model.limits.kv_hot_blocks,
    .max_slots = 1,
};

/// Physical layer index of the MTP block in the GGUF.
pub const mtp_layer: u32 = main_model.n_layer;

/// Active vocabulary prefix size of the MTP draft LM head (`dims.vocab` unless
/// narrowed by `-Dmtp-draft-vocab=N`).
pub const draft_vocab: u32 = if (model.desc.mtp_draft_vocab > 0) @min(model.desc.mtp_draft_vocab, dims.vocab) else dims.vocab;

/// Whether the MTP draft head requantizes `output.weight` from `Q6_K` to
/// SoA `Q4_K` over `draft_vocab` rows (`-Dmtp-head-q4k=true`: +273 MiB full
/// vocab, or +107 MiB when combined with `-Dmtp-draft-vocab=98304`).
pub const head_q4k: bool = model.desc.mtp_head_q4k;

const q4k_output_shape = [_]u64{ dims.d_model, draft_vocab };

/// Quantisation profile used to resolve `qwen4_mtp`: identical to the backbone
/// profile unless `head_q4k` rebinds `output.weight` to `.q4_k` (keeping only
/// the 32 MTP-referenced tensors so comptime/LLVM IR stays minimal).
pub const profile: model.profile.Profile = if (!head_q4k) main_model.profile else blk: {
    @setEvalBranchQuota(100_000);
    var count: usize = 0;
    for (main_model.profile.tensors) |t| {
        if (std.mem.startsWith(u8, t.name, "blk.40.") or std.mem.eql(u8, t.name, "token_embd.weight") or std.mem.eql(u8, t.name, "output.weight")) {
            count += 1;
        }
    }
    var tensors: [count]model.profile.Tensor = undefined;
    var out_i: usize = 0;
    for (main_model.profile.tensors) |t| {
        if (std.mem.startsWith(u8, t.name, "blk.40.") or std.mem.eql(u8, t.name, "token_embd.weight")) {
            tensors[out_i] = t;
            out_i += 1;
        } else if (std.mem.eql(u8, t.name, "output.weight")) {
            var copy = t;
            copy.format = .q4_k;
            copy.shape = &q4k_output_shape;
            copy.bytes = copy.format.bytesFor(copy.elems());
            tensors[out_i] = copy;
            out_i += 1;
        }
    }
    const frozen = tensors;
    break :blk .{
        .arch = main_model.profile.arch,
        .file = main_model.profile.file,
        .header_sha256 = main_model.profile.header_sha256,
        .data_offset = main_model.profile.data_offset,
        .tensors = &frozen,
    };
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
        .kv_format = limits.kv_format,
        .kv_hot_blocks = limits.kv_hot_blocks,
    }));
}

fn mtpHead(_: u32, _: u32) model.desc.Block {
    // MtpHead only runs on 1 draft token at a time (multi-row catch-up skips
    // MtpHead via `catchup_launches`), so keep `max_rows = 1` for single-row
    // `output.weight` speed.
    return .of(qwen4.MtpHead(dims, 1, draft_vocab, head_q4k));
}

/// The MTP draft model description.
pub const desc: model.Desc = .{
    .name = "qwen4-mtp",
    .arch = "qwen4exp",
    .registers = qwen4.layer.mtpRegisters(dims, limits.max_ctx),
    .program = &.{
        .{ .layers = .{ .from = mtp_layer, .end = mtp_layer + 1, .make = mtpPrep } },
        .{ .layers = .{ .from = mtp_layer, .end = mtp_layer + 1, .make = mtpLayer } },
        .{ .block = .of(blocks.common.advance) },
        .{ .layers = .{ .from = mtp_layer, .end = mtp_layer + 1, .make = mtpHead } },
    },
};

/// Bound to Shard 1: `blk.40.*` (30 tensors, ~590 MB) live in this model's own
/// weights arena; `token_embd.weight` (and `output.weight` unless `head_q4k`)
/// are resolved at comptime against `qwen4_35b_a3b.layout`.
pub const bound = model.resolve.resolve(desc, profile, .{
    .allow_unused = true,
    .shared = if (head_q4k) &.{"token_embd.weight"} else &.{ "token_embd.weight", "output.weight" },
});

/// Layout and plans shared by the host and the kernels.
pub const layout = runtime.Layout(bound, limits);

/// Number of fused-plan launches before `MtpHead` (visit 3): running this
/// prefix updates MTP's KV/indexer cache and advances `Step.pos` without
/// running `output.weight` logits.
pub const catchup_launches: usize = blk: {
    @setEvalBranchQuota(1_000_000);
    var count: usize = 0;
    for (layout.launches(.phases)) |launch| {
        if (launch.visit < 3) count += 1;
    }
    break :blk count;
};

test "qwen4_mtp schedule: 30 own tensors (~590 MB), 2 shared tensors" {
    try std.testing.expectEqual(@as(usize, 4), layout.visit_count);
    const expected_own: usize = if (head_q4k) 31 else 30;
    try std.testing.expectEqual(expected_own, bound.placements.len);
    const max_own_bytes: u64 = if (head_q4k) 920 * (1 << 20) else 620 * (1 << 20);
    try std.testing.expect(layout.weights_bytes < max_own_bytes);
    try std.testing.expect(catchup_launches > 0 and catchup_launches < layout.launches(.phases).len);
    // Comptime-check that fillShared resolves shared tensors against the backbone.
    var table: [layout.visit_count]layout.Visit = undefined;
    layout.fillShared(main_model.layout, &table, 0x1000, 0x1_0000_0000, 0x2_0000_0000);
    try std.testing.expect(table[0].tensors[0] >= 0x1_0000_0000);
    if (!head_q4k) {
        try std.testing.expect(table[3].tensors[3] >= 0x1_0000_0000);
    } else {
        try std.testing.expect(table[3].tensors[3] >= 0x1000 and table[3].tensors[3] < 0x1_0000_0000);
    }
}
