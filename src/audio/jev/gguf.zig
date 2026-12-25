//! Self-contained GGUF v3 loader for `Qwen-Audio-3.1-Jev-Tiny` (`#87`),
//! backed by canonical `weights.gguf` (`#166`).
//!
//! Reads the pinned `qwen-audio-3.1-jev-tiny-q8_0.gguf` (`1.26 GB`, `390` tensors)
//! with **0 MiB VRAM at rest**:
//! - Extracts the 4 embedded HuggingFace files (`mel_filters.npz`, `vocab.json`,
//!   `merges.txt`, `tokenizer_config.json`) directly from `audiocpp.embedded_files.*`
//!   using `weights.gguf.Header.findByteArrayRange` (0 RAM held at rest).
//! - Keeps `language_model.embed_tokens.weight` (`508 MiB` F16) on disk for direct
//!   positional CPU row lookups (`0 MiB` VRAM).
//! - Builds a contiguous 256-byte-aligned GPU arena layout (`~687 MiB`) for the
//!   5L audio encoder, audio adaptor, 24L `Qwen3.5-0.8B` hybrid DeltaNet+GQA backbone,
//!   and the 3 Jev decision heads (`choice`, `noul`, `score`).

const std = @import("std");
const weights = @import("weights");

const Allocator = std.mem.Allocator;

/// Number of `Qwen3` blocks in `JevTinyAudioEncoder`.
pub const audio_num_layers: u32 = 5;
/// Number of hybrid DeltaNet+GQA blocks in `Qwen3.5-0.8B`.
pub const text_num_layers: u32 = 24;
/// Text backbone hidden dimension.
pub const text_hidden_size: u32 = 1024;
/// Text vocabulary size.
pub const text_vocab_size: u32 = 248320;

/// Errors returned by `JevGguf`.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    InvalidGguf,
    MissingTensor,
    MissingEmbeddedFile,
    TokenOutOfRange,
    OutOfMemory,
};

/// Single contiguous file->device upload record.
pub const UploadOp = struct {
    file_off: u64,
    dev_off: u64,
    n_bytes: u64,
};

/// Device offsets for one `JevTinyAudioEncoder` `Qwen3` layer (`D=1536, 16Q/8KV × 128, FFN=4608`).
pub const AudioLayerOffsets = struct {
    in_norm: u64, // BF16 [1536]
    q_proj: u64, // Q8_0 [2048, 1536]
    k_proj: u64, // Q8_0 [1024, 1536]
    v_proj: u64, // Q8_0 [1024, 1536]
    o_proj: u64, // Q8_0 [1536, 2048]
    q_norm: u64, // BF16 [128]
    k_norm: u64, // BF16 [128]
    post_norm: u64, // BF16 [1536]
    gate_proj: u64, // Q8_0 [4608, 1536]
    up_proj: u64, // Q8_0 [4608, 1536]
    down_proj: u64, // Q8_0 [1536, 4608]
};

/// Device offsets for one `Qwen3.5-0.8B` Gated DeltaNet layer (`li % 4 != 3`, `16H × 128`).
pub const DeltaLayerOffsets = struct {
    in_norm: u64, // BF16 [1024] (zero-centered 1+w)
    in_proj_qkv: u64, // Q8_0 [6144, 1024]
    in_proj_z: u64, // Q8_0 [2048, 1024]
    in_proj_a: u64, // Q8_0 [16, 1024]
    in_proj_b: u64, // Q8_0 [16, 1024]
    conv1d_w: u64, // BF16 [6144, 4]
    a_log: u64, // BF16 [16]
    dt_bias: u64, // BF16 [16]
    norm_w: u64, // BF16 [128] (direct w!)
    out_proj: u64, // Q8_0 [1024, 2048]
    post_norm: u64, // BF16 [1024] (zero-centered 1+w)
    gate_proj: u64, // Q8_0 [3584, 1024]
    up_proj: u64, // Q8_0 [3584, 1024]
    down_proj: u64, // Q8_0 [1024, 3584]
};

/// Device offsets for one `Qwen3.5-0.8B` Full GQA layer (`li % 4 == 3`, `8Q/2KV × 256`, gated Q).
pub const FullAttnLayerOffsets = struct {
    in_norm: u64, // BF16 [1024] (zero-centered 1+w)
    q_proj: u64, // Q8_0 [4096, 1024] (interleaved per-head [256 Q, 256 gate] × 8)
    k_proj: u64, // Q8_0 [512, 1024]
    v_proj: u64, // Q8_0 [512, 1024]
    o_proj: u64, // Q8_0 [1024, 2048]
    q_norm: u64, // BF16 [256] (zero-centered 1+w)
    k_norm: u64, // BF16 [256] (zero-centered 1+w)
    post_norm: u64, // BF16 [1024] (zero-centered 1+w)
    gate_proj: u64, // Q8_0 [3584, 1024]
    up_proj: u64, // Q8_0 [3584, 1024]
    down_proj: u64, // Q8_0 [1024, 3584]
};

/// Hybrid layer offset union for the 24-layer `Qwen3.5-0.8B` backbone.
pub const TextLayerOffsets = union(enum) {
    delta: DeltaLayerOffsets,
    full: FullAttnLayerOffsets,
};

/// Contiguous GPU arena layout (`~687 MiB`) for all non-embedding `Jev-Tiny` weights.
pub const WeightsLayout = struct {
    conv1_w: u64, // BF16 [1280, 128, 3]
    conv1_b: u64, // BF16 [1280]
    conv2_w: u64, // BF16 [1536, 1280, 3]
    conv2_b: u64, // BF16 [1536]
    audio_layers: [audio_num_layers]AudioLayerOffsets,
    audio_norm: u64, // BF16 [1536]
    adaptor_l1_w: u64, // Q8_0 [2048, 6144]
    adaptor_l1_b: u64, // BF16 [2048]
    adaptor_l2_w: u64, // Q8_0 [1024, 2048]
    adaptor_l2_b: u64, // BF16 [1024]
    text_layers: [text_num_layers]TextLayerOffsets,
    text_norm: u64, // BF16 [1024] (zero-centered 1+w)
    head_choice_w: u64, // Q8_0 [64, 1024]
    head_choice_b: u64, // BF16 [64]
    head_noul_w: u64, // Q8_0 [1, 1024]
    head_noul_b: u64, // BF16 [1]
    head_score_w: u64, // Q8_0 [10, 1024]
    head_score_b: u64, // BF16 [10]
    ops: []UploadOp,
    total_bytes: u64,
};

const EmbeddedEntry = struct {
    name: []u8,
    file_off: u64,
    n_bytes: u64,
};

/// Parsed `Qwen-Audio-3.1-Jev-Tiny` GGUF archive (`0 MiB` VRAM, `< 1 MiB` host metadata).
pub const JevGguf = struct {
    path: []u8,
    embed_file_off: u64,
    layout: WeightsLayout,
    embedded: []EmbeddedEntry,

    /// Parse the GGUF v3 header via canonical `weights.gguf`, locate embedded HF files,
    /// and construct the contiguous 256-byte-aligned GPU upload layout.
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) Error!JevGguf {
        var diag: weights.gguf.Diagnostic = .{};
        var header = weights.gguf.parseFile(gpa, io, .cwd(), path, &diag) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.FileNotFound, error.AccessDenied => error.OpenFailed,
            error.ReadFailed => error.ReadFailed,
            else => error.InvalidGguf,
        };
        defer header.deinit();

        const embed_t = header.findTensor("language_model.embed_tokens.weight") orelse return error.MissingTensor;
        const layout = try buildWeightsLayout(gpa, &header);
        errdefer gpa.free(layout.ops);

        var embedded: std.ArrayList(EmbeddedEntry) = .empty;
        errdefer {
            for (embedded.items) |e| gpa.free(e.name);
            embedded.deinit(gpa);
        }

        if (header.findByteArrayRange("audiocpp.embedded_files.data")) |data_rng| {
            const names_arr = header.getArray("audiocpp.embedded_files.names") catch null;
            const offs_arr = header.getArray("audiocpp.embedded_files.offsets") catch null;
            if (names_arr != null and offs_arr != null) {
                const names = switch (names_arr.?) {
                    .string => |s| s,
                    else => return error.InvalidGguf,
                };
                if (offs_arr.?.len() == names.len + 1) {
                    for (names, 0..) |nm, i| {
                        const start = try readOffsetElem(offs_arr.?, i);
                        const end = try readOffsetElem(offs_arr.?, i + 1);
                        if (end < start or end > data_rng.len) return error.InvalidGguf;
                        try embedded.append(gpa, .{
                            .name = try gpa.dupe(u8, nm),
                            .file_off = data_rng.offset + start,
                            .n_bytes = end - start,
                        });
                    }
                }
            }
        }

        const path_owned = try gpa.dupe(u8, path);
        errdefer gpa.free(path_owned);

        return .{
            .path = path_owned,
            .embed_file_off = header.data_offset + embed_t.offset,
            .layout = layout,
            .embedded = try embedded.toOwnedSlice(gpa),
        };
    }

    /// Free metadata buffers.
    pub fn deinit(self: *JevGguf, gpa: Allocator) void {
        gpa.free(self.path);
        gpa.free(self.layout.ops);
        for (self.embedded) |e| gpa.free(e.name);
        gpa.free(self.embedded);
        self.* = undefined;
    }

    /// Read one embedded HuggingFace resource file (e.g. `"vocab.json"`, `"mel_filters.npz"`) from the GGUF.
    pub fn readEmbeddedAlloc(self: *const JevGguf, gpa: Allocator, io: std.Io, name: []const u8) Error![]u8 {
        for (self.embedded) |e| {
            if (std.mem.eql(u8, e.name, name)) {
                const file = std.Io.Dir.cwd().openFile(io, self.path, .{}) catch return error.OpenFailed;
                defer file.close(io);
                const buf = try gpa.alloc(u8, @intCast(e.n_bytes));
                errdefer gpa.free(buf);
                const n = file.readPositionalAll(io, buf, e.file_off) catch return error.ReadFailed;
                if (n != buf.len) return error.ReadFailed;
                return buf;
            }
        }
        return error.MissingEmbeddedFile;
    }

    /// Lookup `token_ids` directly from the on-disk F16 `embed_tokens` table (`0 MiB` VRAM!).
    /// Tokens with `id == audio_placeholder_id` are zero-filled (overwritten by GPU audio embeddings).
    pub fn lookupEmbeddingsCpu(
        self: *const JevGguf,
        gpa: Allocator,
        io: std.Io,
        token_ids: []const u32,
        audio_start: usize,
        audio_count: usize,
    ) Error![]f32 {
        const out = try gpa.alloc(f32, token_ids.len * text_hidden_size);
        errdefer gpa.free(out);
        @memset(out, 0.0);

        const file = std.Io.Dir.cwd().openFile(io, self.path, .{}) catch return error.OpenFailed;
        defer file.close(io);

        var row_f16: [text_hidden_size * 2]u8 = undefined;
        for (token_ids, 0..) |tid, i| {
            if (i >= audio_start and i < audio_start + audio_count) continue;
            if (tid >= text_vocab_size) return error.TokenOutOfRange;
            const row_off = self.embed_file_off + @as(u64, tid) * text_hidden_size * 2;
            const n = file.readPositionalAll(io, &row_f16, row_off) catch return error.ReadFailed;
            if (n != row_f16.len) return error.ReadFailed;
            const dst = out[i * text_hidden_size ..][0..text_hidden_size];
            for (0..text_hidden_size) |c| {
                const h: f16 = @bitCast(std.mem.readInt(u16, row_f16[c * 2 ..][0..2], .little));
                dst[c] = @floatCast(h);
            }
        }
        return out;
    }
};

fn readOffsetElem(arr: weights.gguf.Array, idx: usize) Error!u64 {
    return switch (arr) {
        .uint32 => |s| s[idx],
        .int32 => |s| std.math.cast(u64, s[idx]) orelse error.InvalidGguf,
        .uint64 => |s| s[idx],
        .int64 => |s| std.math.cast(u64, s[idx]) orelse error.InvalidGguf,
        else => error.InvalidGguf,
    };
}

fn buildWeightsLayout(gpa: Allocator, header: *const weights.gguf.Header) Error!WeightsLayout {
    var ops: std.ArrayList(UploadOp) = .empty;
    errdefer ops.deinit(gpa);
    var cur: u64 = 0;

    const add = struct {
        fn f(g: Allocator, h: *const weights.gguf.Header, list: *std.ArrayList(UploadOp), off: *u64, name: []const u8) Error!u64 {
            const t = h.findTensor(name) orelse return error.MissingTensor;
            const d_off = std.mem.alignForward(u64, off.*, 256);
            try list.append(g, .{ .file_off = h.data_offset + t.offset, .dev_off = d_off, .n_bytes = t.bytes });
            off.* = d_off + t.bytes;
            return d_off;
        }
    }.f;

    const conv1_w = try add(gpa, header, &ops, &cur, "audio_encoder.conv1.conv.weight");
    const conv1_b = try add(gpa, header, &ops, &cur, "audio_encoder.conv1.conv.bias");
    const conv2_w = try add(gpa, header, &ops, &cur, "audio_encoder.conv2.conv.weight");
    const conv2_b = try add(gpa, header, &ops, &cur, "audio_encoder.conv2.conv.bias");

    var audio_layers: [audio_num_layers]AudioLayerOffsets = undefined;
    for (0..audio_num_layers) |li| {
        var b: [128]u8 = undefined;
        audio_layers[li] = .{
            .in_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.input_layernorm.weight", .{li}) catch return error.InvalidGguf),
            .q_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.q_proj.weight", .{li}) catch return error.InvalidGguf),
            .k_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.k_proj.weight", .{li}) catch return error.InvalidGguf),
            .v_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.v_proj.weight", .{li}) catch return error.InvalidGguf),
            .o_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.o_proj.weight", .{li}) catch return error.InvalidGguf),
            .q_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.InvalidGguf),
            .k_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.InvalidGguf),
            .post_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.InvalidGguf),
            .gate_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.InvalidGguf),
            .up_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.mlp.up_proj.weight", .{li}) catch return error.InvalidGguf),
            .down_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.mlp.down_proj.weight", .{li}) catch return error.InvalidGguf),
        };
    }

    const audio_norm = try add(gpa, header, &ops, &cur, "audio_encoder.norm.weight");
    const adaptor_l1_w = try add(gpa, header, &ops, &cur, "audio_adaptor.linear1.weight");
    const adaptor_l1_b = try add(gpa, header, &ops, &cur, "audio_adaptor.linear1.bias");
    const adaptor_l2_w = try add(gpa, header, &ops, &cur, "audio_adaptor.linear2.weight");
    const adaptor_l2_b = try add(gpa, header, &ops, &cur, "audio_adaptor.linear2.bias");

    var text_layers: [text_num_layers]TextLayerOffsets = undefined;
    for (0..text_num_layers) |li| {
        var b: [128]u8 = undefined;
        if ((li % 4) == 3) {
            text_layers[li] = .{ .full = .{
                .in_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.input_layernorm.weight", .{li}) catch return error.InvalidGguf),
                .q_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.q_proj.weight", .{li}) catch return error.InvalidGguf),
                .k_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.k_proj.weight", .{li}) catch return error.InvalidGguf),
                .v_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.v_proj.weight", .{li}) catch return error.InvalidGguf),
                .o_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.o_proj.weight", .{li}) catch return error.InvalidGguf),
                .q_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.InvalidGguf),
                .k_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.InvalidGguf),
                .post_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.InvalidGguf),
                .gate_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.InvalidGguf),
                .up_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.up_proj.weight", .{li}) catch return error.InvalidGguf),
                .down_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.down_proj.weight", .{li}) catch return error.InvalidGguf),
            } };
        } else {
            text_layers[li] = .{ .delta = .{
                .in_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.input_layernorm.weight", .{li}) catch return error.InvalidGguf),
                .in_proj_qkv = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{li}) catch return error.InvalidGguf),
                .in_proj_z = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.in_proj_z.weight", .{li}) catch return error.InvalidGguf),
                .in_proj_a = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.in_proj_a.weight", .{li}) catch return error.InvalidGguf),
                .in_proj_b = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.in_proj_b.weight", .{li}) catch return error.InvalidGguf),
                .conv1d_w = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.conv1d.weight", .{li}) catch return error.InvalidGguf),
                .a_log = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.A_log", .{li}) catch return error.InvalidGguf),
                .dt_bias = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.dt_bias", .{li}) catch return error.InvalidGguf),
                .norm_w = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.norm.weight", .{li}) catch return error.InvalidGguf),
                .out_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.out_proj.weight", .{li}) catch return error.InvalidGguf),
                .post_norm = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.InvalidGguf),
                .gate_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.InvalidGguf),
                .up_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.up_proj.weight", .{li}) catch return error.InvalidGguf),
                .down_proj = try add(gpa, header, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.down_proj.weight", .{li}) catch return error.InvalidGguf),
            } };
        }
    }

    const text_norm = try add(gpa, header, &ops, &cur, "language_model.norm.weight");
    const head_choice_w = try add(gpa, header, &ops, &cur, "jev_decision_head.choice.weight");
    const head_choice_b = try add(gpa, header, &ops, &cur, "jev_decision_head.choice.bias");
    const head_noul_w = try add(gpa, header, &ops, &cur, "jev_decision_head.noul.weight");
    const head_noul_b = try add(gpa, header, &ops, &cur, "jev_decision_head.noul.bias");
    const head_score_w = try add(gpa, header, &ops, &cur, "jev_decision_head.score.weight");
    const head_score_b = try add(gpa, header, &ops, &cur, "jev_decision_head.score.bias");

    return .{
        .conv1_w = conv1_w,
        .conv1_b = conv1_b,
        .conv2_w = conv2_w,
        .conv2_b = conv2_b,
        .audio_layers = audio_layers,
        .audio_norm = audio_norm,
        .adaptor_l1_w = adaptor_l1_w,
        .adaptor_l1_b = adaptor_l1_b,
        .adaptor_l2_w = adaptor_l2_w,
        .adaptor_l2_b = adaptor_l2_b,
        .text_layers = text_layers,
        .text_norm = text_norm,
        .head_choice_w = head_choice_w,
        .head_choice_b = head_choice_b,
        .head_noul_w = head_noul_w,
        .head_noul_b = head_noul_b,
        .head_score_w = head_score_w,
        .head_score_b = head_score_b,
        .ops = try ops.toOwnedSlice(gpa),
        .total_bytes = std.mem.alignForward(u64, cur, 256),
    };
}
