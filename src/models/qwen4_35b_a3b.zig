//! Qwen4-35B-A3B (Alibaba Qwen, arch `qwen4exp`): 40 backbone layers in a 3:1
//! hybrid pattern of Gated DeltaNet and Qwen Sparse Attention (QSA), 4-stream
//! Hyper-Connections (`mHC`), Per-Layer N-Gram Embedding (PLE / Engram) on
//! layer 1, and 256+1 Sparse MoE (top-8).
//!
//! Bound to Shard 1 of Unsloth `UD-IQ4_XS` (911 tensors; `blk.40.*` MTP
//! tensors ignored until speculative decoding; Shard 2 `per_layer_token_embd`
//! lives on host via `weights.ple`).

const std = @import("std");
const quant = @import("quant");
const model = @import("model");
const runtime = @import("runtime");
const blocks = @import("blocks");
const qwen4 = blocks.qwen4;

/// Dimensions from the `qwen4exp.*` metadata of the downloaded GGUF.
pub const dims: qwen4.Dims = .{
    .d_model = 2048,
    .hc_mult = 4,
    .hc_low_rank = 256,
    .n_head = 16,
    .n_kv_head = 2,
    .head_dim = 256,
    .rope_dims = 64,
    .rope_freq_base = 10_000_000.0,
    .indexer_heads = 4,
    .indexer_dim = 128,
    .indexer_top_k = 2048,
    .compress_ratio = 4,
    .ssm_conv_kernel = 4,
    .ssm_state_size = 128,
    .ssm_n_group = 16,
    .ssm_dt_rank = 32,
    .ssm_d_inner = 4096,
    .n_expert = 256,
    .top_k = 8,
    .d_ff = 512,
    .d_ff_shared = 512,
    .ple_dim = 2048,
    .ple_conv_kernel = 4,
    .ple_ngram_size = 3,
    .vocab = 248320,
    .norm_eps = 1e-6,
};

/// Worst case the buffers are sized for (`-Dmax-ctx` overrides the 4096 default;
/// `-Dkv-q8-0=true` switches QSA KV to `q8_0` and pooled indexer keys to `int8`).
pub const limits: model.budget.Limits = .{
    .max_ctx = if (model.desc.max_ctx_override > 0) model.desc.max_ctx_override else 4096,
    .max_rows = model.desc.max_rows,
    .kv_format = model.desc.kv_format,
    .kv_host = model.desc.kv_host,
    .kv_hot_blocks = model.desc.kv_hot_blocks,
    .max_slots = model.desc.max_slots,
};

/// Logit KL ceiling against `llama.cpp` CUDA (`llama.cpp` CPU vs CUDA itself
/// spreads to 9.91e-3 on `p1`; neutrino achieves 6.88e-3 with 8/8 top-1).
pub const kl_limit: f64 = 1.5e-2;

/// Backbone decoder layers (`blk.0..39`; `blk.40` is the MTP draft layer).
pub const n_layer = 40;
/// Full-attention (QSA) interval: every 4th layer (`3, 7, ..., 39`).
pub const full_attention_interval = 4;
/// Physical layer where the PLE / Engram prior is injected.
pub const ple_layer = 1;

fn layer(idx: u32, _: u32) model.desc.Block {
    return .of(qwen4.Layer(.{
        .dims = dims,
        .kind = if (idx % full_attention_interval == full_attention_interval - 1) .qsa else .delta_net,
        .has_ple = idx == ple_layer,
        .max_ctx = limits.max_ctx,
        .max_rows = limits.max_rows,
        .kv_format = limits.kv_format,
        .kv_hot_blocks = limits.kv_hot_blocks,
        .max_slots = limits.max_slots,
        .page_size = limits.page_size,
        .elastic_vram = model.desc.elastic_vram,
    }));
}

/// The model description.
pub const desc: model.Desc = .{
    .name = "qwen4-35b-a3b",
    .arch = "qwen4exp",
    .registers = qwen4.layer.registers(dims, limits.max_ctx, limits.max_slots),
    .program = &.{
        .{ .block = .of(qwen4.Embed(dims)) },
        .{ .layers = .{ .from = 0, .end = n_layer, .make = layer } },
        .{ .block = .of(qwen4.Head(dims, limits.max_rows)) },
        .{ .block = .of(blocks.common.advance) },
    },
};

const base_profile: model.Profile = @import("profiles/qwen4_35b_a3b_ud_iq4_xs.zon");

fn isBackboneMoeExpert(name: []const u8) bool {
    if (!std.mem.startsWith(u8, name, "blk.")) return false;
    if (std.mem.startsWith(u8, name, "blk.40.")) return false;
    return std.mem.endsWith(u8, name, ".ffn_gate_exps.weight") or
        std.mem.endsWith(u8, name, ".ffn_up_exps.weight") or
        std.mem.endsWith(u8, name, ".ffn_down_exps.weight");
}

fn makeG8i8Profile(comptime base: model.Profile) model.Profile {
    @setEvalBranchQuota(200_000);
    comptime {
        var tensors: [base.tensors.len]model.profile.Tensor = undefined;
        for (base.tensors, 0..) |t, i| {
            if (isBackboneMoeExpert(t.name)) {
                tensors[i] = .{
                    .name = t.name,
                    .format = .g8i8,
                    .shape = t.shape,
                    .offset = t.offset,
                    .bytes = quant.Format.g8i8.bytesFor(t.elems()),
                };
            } else {
                tensors[i] = t;
            }
        }
        const final_tensors = tensors;
        return .{
            .arch = base.arch,
            .file = "Qwen4-35B-A3B-G8I8-00001-of-00002.gguf",
            .header_sha256 = base.header_sha256,
            .data_offset = base.data_offset,
            .tensors = &final_tensors,
        };
    }
}

/// Whether routed MoE experts (`blk.0..39`) use native 2.0625 bpw `g8i8`.
pub const moe_g8i8: bool = model.desc.moe_g8i8;

/// Contents of Shard 1 (`UD-IQ4_XS` default, or `G8I8` 2.0625 bpw MoE experts
/// when `-Dmoe-g8i8=true`).
pub const profile: model.Profile = if (model.desc.moe_g8i8) makeG8i8Profile(base_profile) else base_profile;

/// The 30 embedded MTP (`blk.40.*`) tensors deferred until step 7.
const mtp_tensors: []const []const u8 = &.{
    "blk.40.attn_k.weight",
    "blk.40.attn_k_norm.weight",
    "blk.40.attn_output.weight",
    "blk.40.attn_q.weight",
    "blk.40.attn_q_norm.weight",
    "blk.40.attn_v.weight",
    "blk.40.ffn_down_exps.weight",
    "blk.40.ffn_down_shexp.weight",
    "blk.40.ffn_gate_exps.weight",
    "blk.40.ffn_gate_inp.weight",
    "blk.40.ffn_gate_inp_shexp.weight",
    "blk.40.ffn_gate_shexp.weight",
    "blk.40.ffn_up_exps.weight",
    "blk.40.ffn_up_shexp.weight",
    "blk.40.hc_attn_down_inject.weight",
    "blk.40.hc_attn_norm.weight",
    "blk.40.hc_attn_up.weight",
    "blk.40.hc_ffn_down_inject.weight",
    "blk.40.hc_ffn_norm.weight",
    "blk.40.hc_ffn_up.weight",
    "blk.40.indexer.k_norm.weight",
    "blk.40.indexer.k_proj.weight",
    "blk.40.indexer.q_norm.weight",
    "blk.40.indexer.q_proj.weight",
    "blk.40.nextn.eh_proj.weight",
    "blk.40.nextn.enorm.weight",
    "blk.40.nextn.hc_head_down.weight",
    "blk.40.nextn.hc_head_norm.weight",
    "blk.40.nextn.hc_head_up.weight",
    "blk.40.nextn.hnorm.weight",
};

/// The model bound to Shard 1: every non-MTP tensor (881 of 911) must match
/// name, shape and accepted format at comptime.
pub const bound = model.resolve.resolve(desc, profile, .{
    .ignore = mtp_tensors,
    .elastic_experts = model.desc.elastic_vram,
});

/// Layout and plans shared by the host and the kernels.
pub const layout = runtime.Layout(bound, limits);

/// Context-edge check positions for the reference harness.
pub const edge_runs = [_]@import("root.zig").EdgeRun{
    .{ .first = limits.max_ctx - 3, .count = 3 },
};

const visits = model.schedule.flatten(desc);

test "qwen4 schedule: 40 layers, 6 variants, all 881 backbone tensors bound" {
    // embed + 40 layers + head + advance.
    try std.testing.expectEqual(@as(usize, 43), visits.len);
    try std.testing.expectEqual(@as(u32, 40), comptime model.schedule.layerVisitCount(visits));
    try std.testing.expectEqual(@as(u32, 40), comptime model.schedule.stateSlotCount(visits));
    // Uniform formats across blk.0..39 -> only 6 code variants total.
    try std.testing.expectEqual(@as(u32, 6), bound.variant_count);
    try std.testing.expectEqual(@as(usize, 881), bound.placements.len + bound.elastic_placements.len);
    if (comptime model.desc.elastic_vram) {
        try std.testing.expectEqual(@as(usize, 120), bound.elastic_placements.len);
    } else {
        try std.testing.expectEqual(@as(usize, 0), bound.elastic_placements.len);
    }
    // Backbone VRAM at 4k context fits comfortably under the 20.3 GiB usable 3090 budget.
    const need = comptime model.budget.vram(bound, .{ .max_ctx = 4096, .max_rows = 1 });
    try std.testing.expect(need.total() < 20 * (1 << 30));
}
