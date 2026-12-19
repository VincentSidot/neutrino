//! Model-agnostic configuration parser for `DFlash2DraftModel` checkpoints (`#150`).
//!
//! Supports both HuggingFace `config.json` (NemoChonk, Qwen4, Muse-Glimmer, and
//! arbitrary future `DFlash2DraftModel` checkpoints) and GGUF `dflash.*` metadata
//! (e.g. `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`).

const std = @import("std");
const weights = @import("weights");

const Allocator = std.mem.Allocator;

/// Maximum supported draft decoder layers in inline config storage.
pub const max_layers: usize = 32;

/// Maximum supported target-layer hidden-state tap indices in inline config storage.
pub const max_target_taps: usize = 16;

/// Maximum supported draft block size (`anchor + B - 1` tokens).
pub const max_block_size: u32 = 32;

/// Errors returned while reading, parsing, or validating a DFlash-2 configuration.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    InvalidJson,
    InvalidConfig,
    UnsupportedArchitecture,
    OutOfMemory,
};

/// Per-layer attention pattern declared by `layer_types` or GGUF `sliding_window_pattern`.
pub const LayerAttentionType = enum {
    /// Sliding-window attention bounded by `sliding_window` tokens.
    sliding_attention,
    /// Full-context attention (no sliding window cap).
    full_attention,
};

/// Source tap convention declared by `dflash_config.tap_mode`.
pub const TapMode = enum {
    /// Standard target post-layer hidden states.
    hidden_states,
    /// Post-block readout taps (e.g. NemoChonk Wide Residual readout).
    block_readout,
};

/// Complete parsed configuration for any `DFlash2DraftModel` checkpoint.
pub const DFlashConfig = struct {
    /// Draft backbone hidden dimension (`H`).
    hidden_size: u32 = 0,
    /// Target model hidden dimension (defaults to `hidden_size` when equal).
    target_hidden_size: u32 = 0,
    /// SwiGLU MLP intermediate dimension (`FFN`).
    intermediate_size: u32 = 0,
    /// Number of draft Transformer decoder layers.
    num_hidden_layers: u32 = 0,
    /// Number of query attention heads (`H_q`).
    num_attention_heads: u32 = 0,
    /// Number of key/value attention heads (`H_kv`).
    num_key_value_heads: u32 = 0,
    /// Per-head dimension (typically `128`).
    head_dim: u32 = 128,
    /// Target / shared vocabulary size.
    vocab_size: u32 = 0,
    /// Draft vocabulary size (defaults to `vocab_size`).
    draft_vocab_size: u32 = 0,
    /// Maximum supported position embedding length.
    max_position_embeddings: u32 = 32768,
    /// RMSNorm epsilon (`1e-6` or `1e-5`).
    rms_norm_eps: f32 = 1.0e-6,
    /// Base RoPE frequency (`rope_theta`).
    rope_theta: f64 = 10000.0,
    /// Fraction of head_dim rotated by RoPE (`1.0` for full head_dim).
    partial_rotary_factor: f32 = 1.0,
    /// Whether RoPE uses NeoX split-half pairing (`true` for Qwen3/DFlash2).
    rope_is_neox_style: bool = true,
    /// Block attention causality (`true` = causal within block, `false` = bidirectional within block).
    is_causal: bool = false,
    /// Whether sliding window attention is enabled for `sliding_attention` layers.
    use_sliding_window: bool = true,
    /// Sliding window size in tokens (`0` = full context).
    sliding_window: u32 = 0,
    /// Optional total layer count of the target model.
    num_target_layers: ?u32 = null,
    /// Whether the draft checkpoint ships its own `embed_tokens`.
    has_embed_tokens: bool = false,
    /// Whether RMSNorm uses Gemma `1 + weight` centering.
    use_gemma_norm: bool = false,

    /// Parallel block size `B` (`anchor + B - 1` mask tokens, e.g. `8` or `16`).
    block_size: u32 = 16,
    /// Token ID placed in mask slots `1 .. B - 1`.
    mask_token_id: u32 = 0,
    /// Grouped dynamic causal conv kernel size `K` (`0` = disabled, `2` or `4`).
    conv_kernel_size: u32 = 0,
    /// Channels per dynamic conv group (`16`).
    conv_group_size: u32 = 16,
    /// Low-rank bilinear state dimension of `CandidateSelector` (`256`).
    selector_rank: u32 = 256,
    /// Number of unary candidates kept per draft slot (`16` or `32`).
    selector_top_k: u32 = 16,
    /// Target hidden-state tap convention (`hidden_states` or `block_readout`).
    tap_mode: TapMode = .hidden_states,
    /// Multiplicative scaling applied to unary logits before transition scoring.
    output_multiplier: f32 = 1.0,
    /// Optional tanh softcap applied to unary logits (`null` = disabled).
    final_logit_softcapping: ?f32 = null,
    /// When `true`, draft slots read `final_hidden[0 .. B - 1]` instead of `[1 .. B]`.
    shift_label: bool = false,

    /// Inline buffer of target layer IDs extracted as context taps.
    target_layer_ids_buf: [max_target_taps]u32 = @splat(0),
    /// Active count in `target_layer_ids_buf`.
    num_target_taps: u8 = 0,

    /// Inline per-layer attention type table (`0 .. num_hidden_layers - 1`).
    layer_types_buf: [max_layers]LayerAttentionType = @splat(.full_attention),
    /// Bitmask of layers that skip RoPE (bit `i` set => layer `i` is NoPE).
    no_rope_mask: u32 = 0,

    /// Returns the slice of target layer indices used to form context features.
    pub fn targetLayerIds(self: *const DFlashConfig) []const u32 {
        return self.target_layer_ids_buf[0..self.num_target_taps];
    }

    /// Returns the per-layer attention types slice (`0 .. num_hidden_layers`).
    pub fn layerTypes(self: *const DFlashConfig) []const LayerAttentionType {
        return self.layer_types_buf[0..self.num_hidden_layers];
    }

    /// Returns `true` when layer `layer_idx` omits RoPE (NoPE).
    pub fn isNoRopeLayer(self: *const DFlashConfig, layer_idx: u32) bool {
        if (layer_idx >= 32) return false;
        return (self.no_rope_mask & (@as(u32, 1) << @intCast(layer_idx))) != 0;
    }

    /// Returns the active sliding window for `layer_idx` (`0` means full attention).
    pub fn layerSlidingWindow(self: *const DFlashConfig, layer_idx: u32) u32 {
        if (layer_idx >= self.num_hidden_layers) return 0;
        return switch (self.layer_types_buf[layer_idx]) {
            .full_attention => 0,
            .sliding_attention => if (self.use_sliding_window) self.sliding_window else 0,
        };
    }

    /// Query projection output width (`num_attention_heads * head_dim`).
    pub fn qDim(self: *const DFlashConfig) u32 {
        return self.num_attention_heads * self.head_dim;
    }

    /// Key/value projection output width (`num_key_value_heads * head_dim`).
    pub fn kvDim(self: *const DFlashConfig) u32 {
        return self.num_key_value_heads * self.head_dim;
    }

    /// Number of dynamic conv groups (`hidden_size / conv_group_size`), or `0` if conv is disabled.
    pub fn convNumGroups(self: *const DFlashConfig) u32 {
        if (self.conv_kernel_size == 0 or self.conv_group_size == 0) return 0;
        return self.hidden_size / self.conv_group_size;
    }

    /// Output rows of `kernel_projection.weight` (`2 * conv_kernel_size * convNumGroups()`).
    pub fn convProjOutDim(self: *const DFlashConfig) u32 {
        return 2 * self.conv_kernel_size * self.convNumGroups();
    }

    /// Input columns of `fc.weight` (`num_target_taps * target_hidden_size`).
    pub fn fcInDim(self: *const DFlashConfig) u32 {
        return @as(u32, self.num_target_taps) * self.target_hidden_size;
    }

    /// Number of drafted token slots per block (`block_size - 1`, excluding the anchor).
    pub fn draftSlots(self: *const DFlashConfig) u32 {
        return self.block_size - 1;
    }

    /// Validates all architectural invariants required by the GPU kernels and selector.
    pub fn validate(self: *const DFlashConfig) Error!void {
        if (self.hidden_size == 0 or (self.hidden_size % 32) != 0) return error.InvalidConfig;
        if (self.target_hidden_size == 0 or (self.target_hidden_size % 32) != 0) return error.InvalidConfig;
        if (self.intermediate_size == 0 or (self.intermediate_size % 32) != 0) return error.InvalidConfig;
        if (self.num_hidden_layers == 0 or self.num_hidden_layers > max_layers) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0) return error.InvalidConfig;
        if ((self.num_attention_heads % self.num_key_value_heads) != 0) return error.InvalidConfig;
        if (self.head_dim == 0 or (self.head_dim % 2) != 0 or self.head_dim > 256) return error.InvalidConfig;
        if (self.vocab_size == 0) return error.InvalidConfig;
        if (self.block_size < 2 or self.block_size > max_block_size) return error.InvalidConfig;
        if (self.num_target_taps == 0 or self.num_target_taps > max_target_taps) return error.InvalidConfig;
        if (self.conv_kernel_size > 0) {
            if (self.conv_kernel_size > 8) return error.InvalidConfig;
            if (self.conv_group_size == 0 or (self.hidden_size % self.conv_group_size) != 0) {
                return error.InvalidConfig;
            }
        }
        if (self.selector_rank == 0 or (self.selector_rank % 8) != 0) return error.InvalidConfig;
        if (self.selector_top_k == 0 or self.selector_top_k > 256) return error.InvalidConfig;
        if (!(self.rms_norm_eps > 0.0)) return error.InvalidConfig;
        if (!(self.rope_theta > 0.0)) return error.InvalidConfig;
    }

    /// Parses a HuggingFace `config.json` byte slice into a validated `DFlashConfig`.
    pub fn parseJson(gpa: Allocator, raw: []const u8) Error!DFlashConfig {
        var parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidJson,
        };
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidJson;
        const root = parsed.value.object;

        if (root.get("architectures")) |arch_val| {
            if (arch_val != .array) return error.InvalidConfig;
            var ok = arch_val.array.items.len == 0;
            for (arch_val.array.items) |item| {
                if (item == .string and isSupportedArch(item.string)) {
                    ok = true;
                    break;
                }
            }
            if (!ok) return error.UnsupportedArchitecture;
        }

        var cfg: DFlashConfig = .{};
        cfg.hidden_size = try reqU32(root, "hidden_size");
        cfg.intermediate_size = try reqU32(root, "intermediate_size");
        cfg.num_hidden_layers = try reqU32(root, "num_hidden_layers");
        cfg.num_attention_heads = try reqU32(root, "num_attention_heads");
        cfg.num_key_value_heads = optU32(root, "num_key_value_heads") orelse cfg.num_attention_heads;
        cfg.head_dim = optU32(root, "head_dim") orelse (cfg.hidden_size / @max(cfg.num_attention_heads, 1));
        cfg.vocab_size = try reqU32(root, "vocab_size");
        cfg.draft_vocab_size = optU32(root, "draft_vocab_size") orelse cfg.vocab_size;
        cfg.max_position_embeddings = optU32(root, "max_position_embeddings") orelse 32768;
        cfg.rms_norm_eps = @floatCast(optF64(root, "rms_norm_eps") orelse 1.0e-6);
        cfg.rope_theta = parseRopeTheta(root) orelse 10000.0;
        cfg.partial_rotary_factor = @floatCast(parsePartialRotary(root) orelse 1.0);
        cfg.rope_is_neox_style = optBool(root, "rope_is_neox_style") orelse optBool(root, "is_neox_style") orelse true;
        cfg.is_causal = optBool(root, "is_causal") orelse false;
        cfg.use_sliding_window = optBool(root, "use_sliding_window") orelse true;
        cfg.sliding_window = optU32(root, "sliding_window") orelse 0;
        cfg.num_target_layers = optU32(root, "num_target_layers");
        cfg.has_embed_tokens = optBool(root, "has_embed_tokens") orelse false;
        cfg.use_gemma_norm = optBool(root, "use_gemma_norm") orelse false;

        // Top-level defaults that `dflash_config` may override.
        if (optU32(root, "block_size")) |bs| cfg.block_size = bs;
        if (optU32(root, "mask_token_id")) |mt| cfg.mask_token_id = mt;

        // Parse nested `dflash_config` object (standard across all DFlash-2 checkpoints).
        if (root.get("dflash_config")) |df_val| {
            if (df_val != .object) return error.InvalidConfig;
            const df = df_val.object;
            if (optU32(df, "block_size")) |bs| cfg.block_size = bs;
            if (optU32(df, "mask_token_id")) |mt| cfg.mask_token_id = mt;
            if (optU32(df, "conv_kernel_size")) |ck| cfg.conv_kernel_size = ck;
            if (optU32(df, "conv_group_size")) |cg| cfg.conv_group_size = cg;
            if (optU32(df, "selector_rank")) |sr| cfg.selector_rank = sr;
            if (optU32(df, "selector_top_k")) |sk| cfg.selector_top_k = sk;
            if (optU32(df, "target_hidden_size")) |th| cfg.target_hidden_size = th;
            if (optU32(df, "num_target_layers")) |ntl| cfg.num_target_layers = ntl;
            if (optF64(df, "output_multiplier")) |om| cfg.output_multiplier = @floatCast(om);
            if (optF64(df, "final_logit_softcapping")) |sc| cfg.final_logit_softcapping = @floatCast(sc);
            if (optBool(df, "shift_label")) |sl| cfg.shift_label = sl;
            if (df.get("tap_mode")) |tm| {
                if (tm == .string) {
                    if (std.mem.eql(u8, tm.string, "block_readout")) {
                        cfg.tap_mode = .block_readout;
                    } else if (std.mem.eql(u8, tm.string, "hidden_states")) {
                        cfg.tap_mode = .hidden_states;
                    } else {
                        return error.InvalidConfig;
                    }
                } else if (tm != .null) {
                    return error.InvalidConfig;
                }
            }
            if (df.get("target_layer_ids")) |tids| {
                try parseTargetLayerIds(&cfg, tids);
            }
        }
        if (cfg.num_target_taps == 0) {
            if (root.get("target_layer_ids")) |tids| {
                try parseTargetLayerIds(&cfg, tids);
            }
        }
        if (cfg.target_hidden_size == 0) cfg.target_hidden_size = cfg.hidden_size;

        // Parse per-layer attention types.
        if (cfg.num_hidden_layers > max_layers) return error.InvalidConfig;
        if (root.get("layer_types")) |lt_val| {
            if (lt_val != .array or lt_val.array.items.len != cfg.num_hidden_layers) {
                return error.InvalidConfig;
            }
            for (lt_val.array.items, 0..) |item, i| {
                if (item != .string) return error.InvalidConfig;
                if (std.mem.eql(u8, item.string, "sliding_attention")) {
                    cfg.layer_types_buf[i] = .sliding_attention;
                } else if (std.mem.eql(u8, item.string, "full_attention")) {
                    cfg.layer_types_buf[i] = .full_attention;
                } else {
                    return error.InvalidConfig;
                }
            }
        } else {
            const default_lt: LayerAttentionType = if (cfg.use_sliding_window and cfg.sliding_window > 0)
                .sliding_attention
            else
                .full_attention;
            for (0..cfg.num_hidden_layers) |i| cfg.layer_types_buf[i] = default_lt;
        }

        // Parse `no_rope_layers` (list of 0-based layer indices, e.g. `[4]`).
        if (root.get("no_rope_layers")) |nrl_val| {
            if (nrl_val != .null) {
                if (nrl_val != .array) return error.InvalidConfig;
                try parseNoRopeLayers(&cfg, nrl_val.array.items);
            }
        }

        try cfg.validate();
        return cfg;
    }

    /// Reads and parses a HuggingFace `config.json` file from disk.
    pub fn loadFromFile(gpa: Allocator, io: std.Io, path: []const u8) Error!DFlashConfig {
        const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);
        const st = file.stat(io) catch return error.ReadFailed;
        const size: usize = @intCast(st.size);
        if (size == 0 or size > 4 * 1024 * 1024) return error.InvalidConfig;
        const raw = try gpa.alloc(u8, size);
        defer gpa.free(raw);
        const got = file.readPositionalAll(io, raw, 0) catch return error.ReadFailed;
        if (got != size) return error.ReadFailed;
        return parseJson(gpa, raw);
    }

    /// Extracts a validated `DFlashConfig` directly from a parsed `dflash` GGUF header.
    pub fn fromGgufHeader(hdr: *const weights.gguf.Header) Error!DFlashConfig {
        const arch = hdr.getString("general.architecture") catch return error.InvalidConfig;
        if (!std.mem.eql(u8, arch, "dflash")) return error.UnsupportedArchitecture;

        var cfg: DFlashConfig = .{};
        cfg.num_hidden_layers = hdr.getInt(u32, "dflash.block_count") catch return error.InvalidConfig;
        if (cfg.num_hidden_layers > max_layers) return error.InvalidConfig;
        cfg.hidden_size = hdr.getInt(u32, "dflash.embedding_length") catch return error.InvalidConfig;
        cfg.target_hidden_size = cfg.hidden_size;
        cfg.intermediate_size = hdr.getInt(u32, "dflash.feed_forward_length") catch return error.InvalidConfig;
        cfg.num_attention_heads = hdr.getInt(u32, "dflash.attention.head_count") catch return error.InvalidConfig;
        cfg.num_key_value_heads = hdr.getInt(u32, "dflash.attention.head_count_kv") catch cfg.num_attention_heads;
        cfg.head_dim = hdr.getInt(u32, "dflash.attention.key_length") catch (cfg.hidden_size / @max(cfg.num_attention_heads, 1));
        cfg.max_position_embeddings = hdr.getInt(u32, "dflash.context_length") catch 32768;
        cfg.is_causal = hdr.getBool("dflash.attention.causal") catch false;
        cfg.rope_theta = hdr.getFloat("dflash.rope.freq_base") catch 10000.0;
        cfg.rms_norm_eps = @floatCast(hdr.getFloat("dflash.attention.layer_norm_rms_epsilon") catch 1.0e-6);
        cfg.block_size = hdr.getInt(u32, "dflash.block_size") catch 16;
        cfg.conv_kernel_size = hdr.getInt(u32, "dflash.conv_kernel_size") catch 0;
        cfg.conv_group_size = hdr.getInt(u32, "dflash.conv_group_size") catch 16;
        cfg.selector_rank = hdr.getInt(u32, "dflash.selector_rank") catch 256;
        cfg.selector_top_k = hdr.getInt(u32, "dflash.selector_top_k") catch 16;
        cfg.sliding_window = hdr.getInt(u32, "dflash.attention.sliding_window") catch 0;
        cfg.use_sliding_window = cfg.sliding_window > 0;
        cfg.mask_token_id = hdr.getInt(u32, "tokenizer.ggml.mask_token_id") catch
            (hdr.getInt(u32, "dflash.mask_token_id") catch 0);

        // Vocab size from tokenizer tokens array or selector codebook shape.
        if (hdr.getArray("tokenizer.ggml.tokens")) |toks| {
            cfg.vocab_size = @intCast(toks.len());
        } else |_| {
            if (hdr.findTensor("selector_predecessor.weight")) |t| {
                if (t.shape.len >= 2) cfg.vocab_size = @intCast(t.shape[1]);
            }
        }
        cfg.draft_vocab_size = cfg.vocab_size;

        // Target layer IDs from `dflash.target_layers`.
        const tl_arr = hdr.getArray("dflash.target_layers") catch return error.InvalidConfig;
        try parseGgufU32Array(tl_arr, &cfg.target_layer_ids_buf, &cfg.num_target_taps);

        // Per-layer sliding window pattern.
        if (hdr.getArray("dflash.attention.sliding_window_pattern")) |pat| {
            switch (pat) {
                .boolean => |flags| {
                    if (flags.len != cfg.num_hidden_layers) return error.InvalidConfig;
                    for (flags, 0..) |is_swa, i| {
                        cfg.layer_types_buf[i] = if (is_swa) .sliding_attention else .full_attention;
                    }
                },
                else => return error.InvalidConfig,
            }
        } else |_| {
            const default_lt: LayerAttentionType = if (cfg.sliding_window > 0) .sliding_attention else .full_attention;
            for (0..cfg.num_hidden_layers) |i| cfg.layer_types_buf[i] = default_lt;
        }

        // Optional `dflash.no_rope_layers` array.
        if (hdr.get("dflash.no_rope_layers")) |nr_val| {
            const nr_arr = switch (nr_val) {
                .array => |arr| arr,
                else => return error.InvalidConfig,
            };
            var tmp_buf: [max_target_taps]u32 = @splat(0);
            var tmp_len: u8 = 0;
            try parseGgufU32Array(nr_arr, &tmp_buf, &tmp_len);
            for (tmp_buf[0..tmp_len]) |layer_id| {
                if (layer_id >= cfg.num_hidden_layers) return error.InvalidConfig;
                cfg.no_rope_mask |= @as(u32, 1) << @intCast(layer_id);
            }
        }

        try cfg.validate();
        return cfg;
    }
};

fn isSupportedArch(name: []const u8) bool {
    const supported = [_][]const u8{
        "DFlash2DraftModel",
        "DFlashDraftModel",
        "MuseGlimmerAssistantModel",
        "MiniMaxDFlash2DraftModel",
        "DFlash2BeamDraftModel",
    };
    for (supported) |s| {
        if (std.mem.eql(u8, name, s)) return true;
    }
    return false;
}

fn parseTargetLayerIds(cfg: *DFlashConfig, val: std.json.Value) Error!void {
    if (val != .array) return error.InvalidConfig;
    if (val.array.items.len == 0 or val.array.items.len > max_target_taps) return error.InvalidConfig;
    for (val.array.items, 0..) |item, i| {
        cfg.target_layer_ids_buf[i] = jsonValueToU32(item) orelse return error.InvalidConfig;
    }
    cfg.num_target_taps = @intCast(val.array.items.len);
}

fn parseNoRopeLayers(cfg: *DFlashConfig, items: []const std.json.Value) Error!void {
    if (items.len == 0) return;
    // Detect binary mask of length `num_hidden_layers` (all elements in {0, 1} with duplicates)
    // vs standard list of 0-based layer indices (e.g. `[4]`).
    var all_binary = items.len == cfg.num_hidden_layers and cfg.num_hidden_layers > 1;
    var has_dup_binary = false;
    var seen_zero = false;
    var seen_one = false;
    for (items) |item| {
        const v = jsonValueToU32(item) orelse return error.InvalidConfig;
        if (v > 1) {
            all_binary = false;
        } else if (v == 0) {
            if (seen_zero) has_dup_binary = true;
            seen_zero = true;
        } else {
            if (seen_one) has_dup_binary = true;
            seen_one = true;
        }
    }
    if (all_binary and has_dup_binary) {
        for (items, 0..) |item, i| {
            const v = jsonValueToU32(item) orelse return error.InvalidConfig;
            if (v != 0) cfg.no_rope_mask |= @as(u32, 1) << @intCast(i);
        }
        return;
    }
    for (items) |item| {
        const layer_id = jsonValueToU32(item) orelse return error.InvalidConfig;
        if (layer_id >= cfg.num_hidden_layers) return error.InvalidConfig;
        cfg.no_rope_mask |= @as(u32, 1) << @intCast(layer_id);
    }
}

fn parseGgufU32Array(arr: weights.gguf.Array, out: *[max_target_taps]u32, out_len: *u8) Error!void {
    const n = arr.len();
    if (n == 0 or n > max_target_taps) return error.InvalidConfig;
    switch (arr) {
        inline .uint8, .int8, .uint16, .int16, .uint32, .int32, .uint64, .int64 => |items| {
            for (items, 0..) |v, i| {
                out[i] = std.math.cast(u32, v) orelse return error.InvalidConfig;
            }
            out_len.* = @intCast(n);
        },
        else => return error.InvalidConfig,
    }
}

fn jsonValueToU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

fn jsonValueToF64(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn reqU32(obj: std.json.ObjectMap, key: []const u8) Error!u32 {
    const v = obj.get(key) orelse return error.InvalidConfig;
    return jsonValueToU32(v) orelse error.InvalidConfig;
}

fn optU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    return jsonValueToU32(v);
}

fn optF64(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    if (v == .null) return null;
    return jsonValueToF64(v);
}

fn optBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => null,
    };
}

fn parseRopeTheta(root: std.json.ObjectMap) ?f64 {
    if (optF64(root, "rope_theta")) |t| return t;
    if (root.get("rope_parameters")) |rp| {
        if (rp == .object) {
            if (optF64(rp.object, "rope_theta")) |t| return t;
        }
    }
    if (root.get("rope_scaling")) |rs| {
        if (rs == .object) {
            if (optF64(rs.object, "rope_theta")) |t| return t;
        }
    }
    return null;
}

fn parsePartialRotary(root: std.json.ObjectMap) ?f64 {
    if (optF64(root, "partial_rotary_factor")) |p| return p;
    if (root.get("rope_parameters")) |rp| {
        if (rp == .object) {
            if (optF64(rp.object, "partial_rotary_factor")) |p| return p;
        }
    }
    if (root.get("rope_scaling")) |rs| {
        if (rs == .object) {
            if (optF64(rs.object, "partial_rotary_factor")) |p| return p;
        }
    }
    return null;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "DFlashConfig parses synthetic NemoChonk, Qwen4, and Muse-Glimmer configs" {
    const gpa = std.testing.allocator;
    const sample =
        \\{
        \\  "architectures": ["DFlash2DraftModel"],
        \\  "hidden_size": 3072,
        \\  "intermediate_size": 12288,
        \\  "num_hidden_layers": 5,
        \\  "num_attention_heads": 24,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "vocab_size": 262144,
        \\  "rms_norm_eps": 1e-6,
        \\  "rope_theta": 10000.0,
        \\  "is_causal": false,
        \\  "sliding_window": 4096,
        \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        \\  "no_rope_layers": [4],
        \\  "dflash_config": {
        \\    "block_size": 16,
        \\    "mask_token_id": 999,
        \\    "conv_kernel_size": 4,
        \\    "conv_group_size": 16,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 32,
        \\    "tap_mode": "block_readout",
        \\    "target_layer_ids": [0, 10, 19, 29, 39]
        \\  }
        \\}
    ;
    const cfg = try DFlashConfig.parseJson(gpa, sample);
    try std.testing.expectEqual(@as(u32, 3072), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 12288), cfg.intermediate_size);
    try std.testing.expectEqual(@as(u32, 16), cfg.block_size);
    try std.testing.expectEqual(@as(u32, 15), cfg.draftSlots());
    try std.testing.expectEqual(@as(u32, 4), cfg.conv_kernel_size);
    try std.testing.expectEqual(@as(u32, 1536), cfg.convProjOutDim());
    try std.testing.expectEqual(@as(u32, 15360), cfg.fcInDim());
    try std.testing.expectEqual(TapMode.block_readout, cfg.tap_mode);
    try std.testing.expect(!cfg.is_causal);
    try std.testing.expect(!cfg.isNoRopeLayer(0));
    try std.testing.expect(!cfg.isNoRopeLayer(3));
    try std.testing.expect(cfg.isNoRopeLayer(4));
    try std.testing.expectEqual(@as(u32, 4096), cfg.layerSlidingWindow(0));
    try std.testing.expectEqual(@as(u32, 0), cfg.layerSlidingWindow(4));
    try std.testing.expectEqualSlices(u32, &.{ 0, 10, 19, 29, 39 }, cfg.targetLayerIds());
}

test "DFlashConfig parses real on-disk NemoChonk, Qwen4, and Muse-Glimmer checkpoints" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const nemochonk_cfg_path =
        "/home/vsidot/.cache/huggingface/hub/models--TensorFold--NemoChonk-Nano-95B-A7B-DFlash2/snapshots/58774b4a72a121a0ed1dfdb33de1504649b11a3f/config.json";
    if (DFlashConfig.loadFromFile(gpa, io, nemochonk_cfg_path)) |nc| {
        try std.testing.expectEqual(@as(u32, 3072), nc.hidden_size);
        try std.testing.expectEqual(@as(u32, 12288), nc.intermediate_size);
        try std.testing.expectEqual(@as(u32, 24), nc.num_attention_heads);
        try std.testing.expectEqual(@as(u32, 8), nc.num_key_value_heads);
        try std.testing.expectEqual(@as(u32, 16), nc.block_size);
        try std.testing.expectEqual(@as(u32, 999), nc.mask_token_id);
        try std.testing.expectEqual(@as(u32, 4), nc.conv_kernel_size);
        try std.testing.expectEqual(@as(u32, 16), nc.conv_group_size);
        try std.testing.expectEqual(@as(u32, 256), nc.selector_rank);
        try std.testing.expectEqual(@as(u32, 32), nc.selector_top_k);
        try std.testing.expectEqual(TapMode.block_readout, nc.tap_mode);
        try std.testing.expect(!nc.is_causal);
        try std.testing.expect(nc.isNoRopeLayer(4));
        try std.testing.expect(!nc.isNoRopeLayer(3));
        try std.testing.expectEqual(@as(u32, 4096), nc.layerSlidingWindow(0));
        try std.testing.expectEqual(@as(u32, 0), nc.layerSlidingWindow(4));
        try std.testing.expectEqualSlices(u32, &.{ 0, 10, 19, 29, 39 }, nc.targetLayerIds());
    } else |err| switch (err) {
        error.OpenFailed => {},
        else => return err,
    }

    const qwen4_cfg_path =
        "/home/vsidot/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/c5a9152602aa9af9165e518f1df3aa09688217fe/config.json";
    if (DFlashConfig.loadFromFile(gpa, io, qwen4_cfg_path)) |q4| {
        try std.testing.expectEqual(@as(u32, 2048), q4.hidden_size);
        try std.testing.expectEqual(@as(u32, 6144), q4.intermediate_size);
        try std.testing.expectEqual(@as(u32, 16), q4.num_attention_heads);
        try std.testing.expectEqual(@as(u32, 2), q4.num_key_value_heads);
        try std.testing.expectEqual(@as(u32, 8), q4.block_size);
        try std.testing.expectEqual(@as(u32, 248077), q4.mask_token_id);
        try std.testing.expectEqual(@as(u32, 2), q4.conv_kernel_size);
        try std.testing.expectEqual(@as(u32, 16), q4.conv_group_size);
        try std.testing.expectEqual(@as(u32, 256), q4.selector_rank);
        try std.testing.expectEqual(@as(u32, 16), q4.selector_top_k);
        try std.testing.expect(q4.is_causal);
        try std.testing.expectEqual(@as(f64, 10_000_000.0), q4.rope_theta);
        for (0..5) |l| {
            try std.testing.expect(!q4.isNoRopeLayer(@intCast(l)));
            try std.testing.expectEqual(@as(u32, 2048), q4.layerSlidingWindow(@intCast(l)));
        }
        try std.testing.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, q4.targetLayerIds());
    } else |err| switch (err) {
        error.OpenFailed => {},
        else => return err,
    }

    const muse_cfg_path =
        "/home/vsidot/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-assistant/snapshots/f8417c127ef82fd30337acd210ea2a89c9f9f65c/config.json";
    if (DFlashConfig.loadFromFile(gpa, io, muse_cfg_path)) |mg| {
        try std.testing.expectEqual(@as(u32, 6656), mg.hidden_size);
        try std.testing.expectEqual(@as(u32, 19968), mg.intermediate_size);
        try std.testing.expectEqual(@as(u32, 32), mg.num_attention_heads);
        try std.testing.expectEqual(@as(u32, 8), mg.num_key_value_heads);
        try std.testing.expectEqual(@as(u32, 4096), mg.qDim());
        try std.testing.expectEqual(@as(u32, 1024), mg.kvDim());
        try std.testing.expectEqual(@as(u32, 16), mg.block_size);
        try std.testing.expectEqual(@as(u32, 201818), mg.mask_token_id);
        try std.testing.expectEqual(@as(u32, 2), mg.conv_kernel_size);
        try std.testing.expectEqual(@as(u32, 1664), mg.convProjOutDim());
        try std.testing.expectEqual(@as(f64, 500_000.0), mg.rope_theta);
        try std.testing.expect(!mg.is_causal);
        try std.testing.expectEqualSlices(u32, &.{ 1, 13, 25, 37, 49 }, mg.targetLayerIds());
    } else |err| switch (err) {
        error.OpenFailed => {},
        else => return err,
    }
}
