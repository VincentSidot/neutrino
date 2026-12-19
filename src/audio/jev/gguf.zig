//! Self-contained GGUF v3 loader for `Qwen-Audio-3.1-Jev-Tiny` (`#87`).
//!
//! Reads the pinned `qwen-audio-3.1-jev-tiny-q8_0.gguf` (`1.26 GB`, `390` tensors)
//! with **0 MiB VRAM at rest**:
//! - Extracts the 4 embedded HuggingFace files (`mel_filters.npz`, `vocab.json`,
//!   `merges.txt`, `tokenizer_config.json`) directly from `audiocpp.embedded_files.*`
//!   so no external directory or Python files are required.
//! - Keeps `language_model.embed_tokens.weight` (`508 MiB` F16) on disk for direct
//!   positional CPU row lookups (`0 MiB` VRAM).
//! - Builds a contiguous 256-byte-aligned GPU arena layout (`~687 MiB`) for the
//!   5L audio encoder, audio adaptor, 24L `Qwen3.5-0.8B` hybrid DeltaNet+GQA backbone,
//!   and the 3 Jev decision heads (`choice`, `noul`, `score`).

const std = @import("std");
const audio_root = @import("../root.zig");
const Allocator = std.mem.Allocator;
const alignUp = audio_root.alignUp;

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

const TensorEntry = struct {
    ttype: u32,
    n_bytes: u64,
    file_off: u64,
};

/// Parsed `Qwen-Audio-3.1-Jev-Tiny` GGUF archive (`0 MiB` VRAM, `< 1 MiB` host metadata).
pub const JevGguf = struct {
    path: []u8,
    embed_file_off: u64,
    layout: WeightsLayout,
    embedded: []EmbeddedEntry,

    /// Parse the GGUF v3 header, locate embedded HF files, and construct the GPU upload layout.
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) Error!JevGguf {
        const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return error.OpenFailed;
        defer file.close(io);

        var r = FileReader{ .file = file, .io = io, .pos = 0 };
        var magic: [4]u8 = undefined;
        try r.readExact(&magic);
        if (!std.mem.eql(u8, &magic, "GGUF")) return error.InvalidGguf;
        const ver = try r.readU32();
        if (ver < 2 or ver > 3) return error.InvalidGguf;
        const n_tensors = try r.readU64();
        const n_kv = try r.readU64();

        var emb_names: std.ArrayList([]u8) = .empty;
        defer {
            for (emb_names.items) |s| gpa.free(s);
            emb_names.deinit(gpa);
        }
        var emb_offs: std.ArrayList(u64) = .empty;
        defer emb_offs.deinit(gpa);
        var emb_data_file_off: ?u64 = null;

        for (0..n_kv) |_| {
            const key = try r.readStringAlloc(gpa);
            defer gpa.free(key);
            const vtype = try r.readU32();

            if (std.mem.eql(u8, key, "audiocpp.embedded_files.names") and vtype == 9) {
                const et = try r.readU32();
                const cnt = try r.readU64();
                if (et != 8) return error.InvalidGguf;
                for (0..@intCast(cnt)) |_| {
                    try emb_names.append(gpa, try r.readStringAlloc(gpa));
                }
            } else if (std.mem.eql(u8, key, "audiocpp.embedded_files.offsets") and vtype == 9) {
                const et = try r.readU32();
                const cnt = try r.readU64();
                for (0..@intCast(cnt)) |_| {
                    const v: u64 = switch (et) {
                        4 => try r.readU32(),
                        5 => @intCast(try r.readI32()),
                        10 => try r.readU64(),
                        11 => @intCast(try r.readI64()),
                        else => return error.InvalidGguf,
                    };
                    try emb_offs.append(gpa, v);
                }
            } else if (std.mem.eql(u8, key, "audiocpp.embedded_files.data") and vtype == 9) {
                const et = try r.readU32();
                const cnt = try r.readU64();
                if (et != 0) return error.InvalidGguf;
                emb_data_file_off = r.pos;
                r.pos += cnt;
            } else {
                try r.skipValue(vtype);
            }
        }

        // Parse all tensor headers.
        var map = std.StringHashMap(TensorEntry).init(gpa);
        defer {
            var it = map.keyIterator();
            while (it.next()) |kp| gpa.free(kp.*);
            map.deinit();
        }
        var raw_names: std.ArrayList([]u8) = .empty;
        defer raw_names.deinit(gpa);

        const RawRec = struct { name: []u8, ttype: u32, n_bytes: u64, rel_off: u64 };
        var recs: std.ArrayList(RawRec) = .empty;
        defer recs.deinit(gpa);

        for (0..@intCast(n_tensors)) |_| {
            const tname = try r.readStringAlloc(gpa);
            errdefer gpa.free(tname);
            const ndim = try r.readU32();
            var numel: u64 = 1;
            for (0..ndim) |_| numel *= try r.readU64();
            const ttype = try r.readU32();
            const rel_off = try r.readU64();
            const n_bytes = tensorByteSize(ttype, numel) orelse return error.InvalidGguf;
            try recs.append(gpa, .{ .name = tname, .ttype = ttype, .n_bytes = n_bytes, .rel_off = rel_off });
        }

        const data_base = alignUp(r.pos, 32);
        for (recs.items) |rec| {
            try map.put(rec.name, .{
                .ttype = rec.ttype,
                .n_bytes = rec.n_bytes,
                .file_off = data_base + rec.rel_off,
            });
        }

        const embed_entry = map.get("language_model.embed_tokens.weight") orelse return error.MissingTensor;
        const layout = try buildWeightsLayout(gpa, &map);
        errdefer gpa.free(layout.ops);

        var embedded: std.ArrayList(EmbeddedEntry) = .empty;
        errdefer {
            for (embedded.items) |e| gpa.free(e.name);
            embedded.deinit(gpa);
        }
        if (emb_data_file_off) |base| {
            if (emb_offs.items.len == emb_names.items.len + 1) {
                for (emb_names.items, 0..) |nm, i| {
                    const start = emb_offs.items[i];
                    const end = emb_offs.items[i + 1];
                    try embedded.append(gpa, .{
                        .name = try gpa.dupe(u8, nm),
                        .file_off = base + start,
                        .n_bytes = end - start,
                    });
                }
            }
        }

        return .{
            .path = try gpa.dupe(u8, path),
            .embed_file_off = embed_entry.file_off,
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

fn buildWeightsLayout(gpa: Allocator, map: *const std.StringHashMap(TensorEntry)) Error!WeightsLayout {
    var ops: std.ArrayList(UploadOp) = .empty;
    errdefer ops.deinit(gpa);
    var cur: u64 = 0;

    const add = struct {
        fn f(g: Allocator, m: *const std.StringHashMap(TensorEntry), list: *std.ArrayList(UploadOp), off: *u64, name: []const u8) Error!u64 {
            const e = m.get(name) orelse return error.MissingTensor;
            const d_off = alignUp(off.*, 256);
            try list.append(g, .{ .file_off = e.file_off, .dev_off = d_off, .n_bytes = e.n_bytes });
            off.* = d_off + e.n_bytes;
            return d_off;
        }
    }.f;

    const conv1_w = try add(gpa, map, &ops, &cur, "audio_encoder.conv1.conv.weight");
    const conv1_b = try add(gpa, map, &ops, &cur, "audio_encoder.conv1.conv.bias");
    const conv2_w = try add(gpa, map, &ops, &cur, "audio_encoder.conv2.conv.weight");
    const conv2_b = try add(gpa, map, &ops, &cur, "audio_encoder.conv2.conv.bias");

    var audio_layers: [audio_num_layers]AudioLayerOffsets = undefined;
    for (0..audio_num_layers) |li| {
        var b: [128]u8 = undefined;
        audio_layers[li] = .{
            .in_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.input_layernorm.weight", .{li}) catch return error.InvalidGguf),
            .q_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.q_proj.weight", .{li}) catch return error.InvalidGguf),
            .k_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.k_proj.weight", .{li}) catch return error.InvalidGguf),
            .v_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.v_proj.weight", .{li}) catch return error.InvalidGguf),
            .o_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.o_proj.weight", .{li}) catch return error.InvalidGguf),
            .q_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.InvalidGguf),
            .k_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.InvalidGguf),
            .post_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.InvalidGguf),
            .gate_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.InvalidGguf),
            .up_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.mlp.up_proj.weight", .{li}) catch return error.InvalidGguf),
            .down_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "audio_encoder.layers.{d}.mlp.down_proj.weight", .{li}) catch return error.InvalidGguf),
        };
    }

    const audio_norm = try add(gpa, map, &ops, &cur, "audio_encoder.norm.weight");
    const adaptor_l1_w = try add(gpa, map, &ops, &cur, "audio_adaptor.linear1.weight");
    const adaptor_l1_b = try add(gpa, map, &ops, &cur, "audio_adaptor.linear1.bias");
    const adaptor_l2_w = try add(gpa, map, &ops, &cur, "audio_adaptor.linear2.weight");
    const adaptor_l2_b = try add(gpa, map, &ops, &cur, "audio_adaptor.linear2.bias");

    var text_layers: [text_num_layers]TextLayerOffsets = undefined;
    for (0..text_num_layers) |li| {
        var b: [128]u8 = undefined;
        if ((li % 4) == 3) {
            text_layers[li] = .{ .full = .{
                .in_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.input_layernorm.weight", .{li}) catch return error.InvalidGguf),
                .q_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.q_proj.weight", .{li}) catch return error.InvalidGguf),
                .k_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.k_proj.weight", .{li}) catch return error.InvalidGguf),
                .v_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.v_proj.weight", .{li}) catch return error.InvalidGguf),
                .o_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.o_proj.weight", .{li}) catch return error.InvalidGguf),
                .q_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.InvalidGguf),
                .k_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.InvalidGguf),
                .post_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.InvalidGguf),
                .gate_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.InvalidGguf),
                .up_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.up_proj.weight", .{li}) catch return error.InvalidGguf),
                .down_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.down_proj.weight", .{li}) catch return error.InvalidGguf),
            } };
        } else {
            text_layers[li] = .{ .delta = .{
                .in_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.input_layernorm.weight", .{li}) catch return error.InvalidGguf),
                .in_proj_qkv = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{li}) catch return error.InvalidGguf),
                .in_proj_z = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.in_proj_z.weight", .{li}) catch return error.InvalidGguf),
                .in_proj_a = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.in_proj_a.weight", .{li}) catch return error.InvalidGguf),
                .in_proj_b = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.in_proj_b.weight", .{li}) catch return error.InvalidGguf),
                .conv1d_w = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.conv1d.weight", .{li}) catch return error.InvalidGguf),
                .a_log = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.A_log", .{li}) catch return error.InvalidGguf),
                .dt_bias = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.dt_bias", .{li}) catch return error.InvalidGguf),
                .norm_w = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.norm.weight", .{li}) catch return error.InvalidGguf),
                .out_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.linear_attn.out_proj.weight", .{li}) catch return error.InvalidGguf),
                .post_norm = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.InvalidGguf),
                .gate_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.gate_proj.weight", .{li}) catch return error.InvalidGguf),
                .up_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.up_proj.weight", .{li}) catch return error.InvalidGguf),
                .down_proj = try add(gpa, map, &ops, &cur, std.mem.print(&b, "language_model.layers.{d}.mlp.down_proj.weight", .{li}) catch return error.InvalidGguf),
            } };
        }
    }

    const text_norm = try add(gpa, map, &ops, &cur, "language_model.norm.weight");
    const head_choice_w = try add(gpa, map, &ops, &cur, "jev_decision_head.choice.weight");
    const head_choice_b = try add(gpa, map, &ops, &cur, "jev_decision_head.choice.bias");
    const head_noul_w = try add(gpa, map, &ops, &cur, "jev_decision_head.noul.weight");
    const head_noul_b = try add(gpa, map, &ops, &cur, "jev_decision_head.noul.bias");
    const head_score_w = try add(gpa, map, &ops, &cur, "jev_decision_head.score.weight");
    const head_score_b = try add(gpa, map, &ops, &cur, "jev_decision_head.score.bias");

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
        .total_bytes = alignUp(cur, 256),
    };
}

fn tensorByteSize(ttype: u32, numel: u64) ?u64 {
    return switch (ttype) {
        0 => numel * 4, // F32
        1, 30 => numel * 2, // F16, BF16
        8 => (numel / 32) * 34, // Q8_0 (2-byte f16 scale + 32 i8)
        else => null,
    };
}

const FileReader = struct {
    file: std.Io.File,
    io: std.Io,
    pos: u64,

    fn readExact(self: *FileReader, buf: []u8) Error!void {
        const n = self.file.readPositionalAll(self.io, buf, self.pos) catch return error.ReadFailed;
        if (n != buf.len) return error.ReadFailed;
        self.pos += buf.len;
    }

    fn readU32(self: *FileReader) Error!u32 {
        var b: [4]u8 = undefined;
        try self.readExact(&b);
        return std.mem.readInt(u32, &b, .little);
    }

    fn readI32(self: *FileReader) Error!i32 {
        var b: [4]u8 = undefined;
        try self.readExact(&b);
        return std.mem.readInt(i32, &b, .little);
    }

    fn readU64(self: *FileReader) Error!u64 {
        var b: [8]u8 = undefined;
        try self.readExact(&b);
        return std.mem.readInt(u64, &b, .little);
    }

    fn readI64(self: *FileReader) Error!i64 {
        var b: [8]u8 = undefined;
        try self.readExact(&b);
        return std.mem.readInt(i64, &b, .little);
    }

    fn readStringAlloc(self: *FileReader, gpa: Allocator) Error![]u8 {
        const len = try self.readU64();
        const buf = try gpa.alloc(u8, @intCast(len));
        errdefer gpa.free(buf);
        try self.readExact(buf);
        return buf;
    }

    fn skipValue(self: *FileReader, vtype: u32) Error!void {
        switch (vtype) {
            0, 1, 7 => self.pos += 1,
            2, 3 => self.pos += 2,
            4, 5, 6 => self.pos += 4,
            10, 11, 12 => self.pos += 8,
            8 => {
                const len = try self.readU64();
                self.pos += len;
            },
            9 => {
                const et = try self.readU32();
                const cnt = try self.readU64();
                switch (et) {
                    0, 1, 7 => self.pos += cnt,
                    2, 3 => self.pos += cnt * 2,
                    4, 5, 6 => self.pos += cnt * 4,
                    10, 11, 12 => self.pos += cnt * 8,
                    else => {
                        for (0..@intCast(cnt)) |_| try self.skipValue(et);
                    },
                }
            },
            else => return error.InvalidGguf,
        }
    }
};
