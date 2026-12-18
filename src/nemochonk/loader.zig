//! Sharded Safetensors `mmap` + online `BF16 -> Q8_0` GPU loader for NemoChonk-Nano-95B-A7B (`#116`).
//!
//! Memory architecture on RTX 3090 (24 GiB VRAM, <= 22 GiB peak) + 62 GiB DDR4:
//!   - All 4 safetensors shards (`63.3 GB`) are `mmap`'d read-only (`MAP.SHARED`, 0 pinned RAM):
//!     - `tok_embeddings.weight` (`1.54 GiB` BF16): read 1 row (`6 KiB`) per token on CPU (`0 MiB` VRAM).
//!     - `14,336` routed MXFP4 experts (`44.6 GiB` U8): directly addressable by CPU AVX2 pointers
//!       (`ExpertMmapPtrs`) AND streamed on demand into the GPU hot-expert slab cache!
//!   - All `1,051` dense BF16 backbone projections + `output.weight` (`7.81 GiB` BF16) are
//!     quantized online to `q8_0_rows` (`~4.15 GiB` VRAM) in one contiguous GPU buffer!
//!   - Small norms, wide-residual logits, conv1d weights, GDP decay params, and router biases
//!     live in one contiguous FP32 GPU buffer (`~16 MiB` VRAM).

const std = @import("std");
const log = std.log.scoped(.nemochonk_loader);
const cuda = @import("cuda");
const quant = @import("quant");
const weights = @import("weights");
const dsa = @import("dsa_indexer.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;

/// Total logical ML5 decoder blocks parsed from `hybrid_layer_pattern`.
pub const num_blocks: usize = 40;
/// Number of Gated DeltaProduct (GDP) linear-attention blocks.
pub const num_gdp_blocks: usize = 32;
/// Number of NoPE Sparse MQA blocks.
pub const num_mqa_blocks: usize = 8;
/// Number of Shortcut Latent MoE blocks in the backbone (`28`).
pub const num_moe_blocks: usize = 28;
/// Total MoE expert banks (`28` backbone + `1` native MTP-3 layer = `29`).
pub const num_total_moe_slots: usize = num_moe_blocks + 1;
/// MoE slot index assigned to `mtp_layers.0.experts.*`.
pub const mtp_moe_slot: u8 = num_moe_blocks;
/// Routed MXFP4 experts per MoE block.
pub const num_experts: usize = 512;
/// Model hidden dimension (`dim`).
pub const dim: usize = 3072;
/// Tekken v15 vocabulary size.
pub const vocab_size: usize = 262_144;
/// Byte size of one complete MXFP4 expert slab (`w1 + w1_scale + w2 + w2_scale`).
pub const slab_total_bytes: usize = 3_342_336;

/// Errors returned while loading a NemoChonk checkpoint.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    MmapFailed,
    InvalidJson,
    InvalidArchitecture,
    TensorNotFound,
    VramLimitExceeded,
    OutOfMemory,
} || cuda.Error || weights.safetensors.Error;

/// Attention mixer type for one decoder block.
pub const MixerKind = enum { gdp, mqa };
/// Feed-forward block type attached to a decoder block.
pub const FfnKind = enum { none, dense, moe };

/// Static description of one of the 40 logical ML5 decoder blocks.
pub const BlockSpec = struct {
    block_idx: u8,
    mixer_sublayer: u8,
    mixer: MixerKind,
    mixer_slot: u8, // 0..31 for GDP, 0..7 for MQA
    ffn: FfnKind,
    ffn_sublayer: u8,
    moe_slot: u8, // 0..27 when ffn == .moe
};

/// Direct `mmap` pointers for one MXFP4 routed expert (zero copy, zero pinned RAM).
pub const ExpertMmapPtrs = struct {
    w1_q: [*]const u8,
    w1_s: [*]const u8,
    w2_q: [*]const u8,
    w2_s: [*]const u8,
};

/// Device pointers for one GDP mixer.
pub const GdpWeights = struct {
    wq: DevicePtr = 0, // Q8 [3072, 3072]
    wk: DevicePtr = 0, // Q8 [9216, 3072]
    wv: DevicePtr = 0, // Q8 [4608, 3072]
    wo_gate: DevicePtr = 0, // Q8 [1536, 3072]
    w_decay: DevicePtr = 0, // Q8 [24, 3072]
    w_beta: DevicePtr = 0, // Q8 [72, 3072]
    wo: DevicePtr = 0, // Q8 [3072, 1536]
    conv_w: DevicePtr = 0, // F32 [16896 * 4] concatenated [q_conv, k_conv, v_conv]
    a_log: DevicePtr = 0, // F32 [24]
    dt_bias: DevicePtr = 0, // F32 [24]
    o_norm: DevicePtr = 0, // F32 [1536]
};

/// Device pointers for one NoPE Sparse MQA mixer.
pub const MqaWeights = struct {
    wq: DevicePtr = 0, // Q8 [4096, 3072]
    wk: DevicePtr = 0, // Q8 [256, 3072]
    wv: DevicePtr = 0, // Q8 [256, 3072]
    wo: DevicePtr = 0, // Q8 [3072, 4096]
    indexer: dsa.IndexerWeights = .{},
};

/// Device pointers for one Dense FFN (`-`).
pub const DenseFfnWeights = struct {
    read_logit: DevicePtr = 0, // F32 [3]
    write_logit: DevicePtr = 0, // F32 [3]
    ret_logit: DevicePtr = 0, // F32 [3]
    norm: DevicePtr = 0, // F32 [3072]
    w1: DevicePtr = 0, // Q8 [12288, 3072]
    w2: DevicePtr = 0, // Q8 [3072, 12288]
};

/// Device pointers for one Shortcut Latent MoE FFN (`E`).
pub const MoeFfnWeights = struct {
    shortcut_read_logit: DevicePtr = 0, // F32 [3]
    shortcut_norm: DevicePtr = 0, // F32 [3072]
    ffn_read_logit: DevicePtr = 0, // F32 [3]
    ffn_write_logit: DevicePtr = 0, // F32 [3]
    ffn_ret_logit: DevicePtr = 0, // F32 [3]
    ffn_norm: DevicePtr = 0, // F32 [3072]
    gate: DevicePtr = 0, // Q8 [512, 3072]
    router_biases: DevicePtr = 0, // F32 [512]
    down_proj: DevicePtr = 0, // Q8 [768, 3072]
    latent_norm: DevicePtr = 0, // F32 [768]
    up_proj: DevicePtr = 0, // Q8 [3072, 768]
    shared_w1: DevicePtr = 0, // Q8 [4096, 3072]
    shared_w2: DevicePtr = 0, // Q8 [3072, 4096]
};

/// Device pointers for the native 1-layer MTP-3 drafter (`mtp_*`).
pub const MtpWeights = struct {
    norm_e: DevicePtr = 0, // F32 [3072]
    norm_h: DevicePtr = 0, // F32 [3072]
    linear: DevicePtr = 0, // Q8 [3072, 6144]
    attn_norm: DevicePtr = 0, // F32 [3072]
    wq: DevicePtr = 0, // Q8 [4096, 3072]
    wk: DevicePtr = 0, // Q8 [256, 3072]
    wv: DevicePtr = 0, // Q8 [256, 3072]
    wo: DevicePtr = 0, // Q8 [3072, 4096]
    ffn_norm: DevicePtr = 0, // F32 [3072]
    shortcut_norm: DevicePtr = 0, // F32 [3072]
    gate: DevicePtr = 0, // Q8 [512, 3072]
    router_biases: DevicePtr = 0, // F32 [512]
    down_proj: DevicePtr = 0, // Q8 [768, 3072]
    latent_norm: DevicePtr = 0, // F32 [768]
    up_proj: DevicePtr = 0, // Q8 [3072, 768]
    shared_w1: DevicePtr = 0, // Q8 [4096, 3072]
    shared_w2: DevicePtr = 0, // Q8 [3072, 4096]
    final_norm: DevicePtr = 0, // F32 [3072]
    indexer: dsa.IndexerWeights = .{},
};

/// Device pointers for one complete decoder block.
pub const BlockWeights = struct {
    spec: BlockSpec,
    attn_read_logit: DevicePtr = 0,
    attn_write_logit: DevicePtr = 0,
    attn_ret_logit: DevicePtr = 0,
    attn_norm: DevicePtr = 0,
    gdp: GdpWeights = .{},
    mqa: MqaWeights = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe_ffn: MoeFfnWeights = .{},
};

const MappedShard = struct {
    name: []u8,
    sf: SafetensorsFile,
    mapped: []align(std.heap.page_size_min) const u8,
};

/// Parses Mistral's `hybrid_layer_pattern` into the 40 logical decoder blocks.
pub fn parseHybridPattern(pattern: []const u8) Error![num_blocks]BlockSpec {
    var out: [num_blocks]BlockSpec = undefined;
    var bi: usize = 0;
    var gdp_i: u8 = 0;
    var mqa_i: u8 = 0;
    var moe_i: u8 = 0;
    var i: usize = 0;
    while (i < pattern.len) {
        if (bi >= num_blocks) return error.InvalidArchitecture;
        const ch = pattern[i];
        const mixer: MixerKind = switch (ch) {
            'M' => .gdp,
            '*' => .mqa,
            else => return error.InvalidArchitecture,
        };
        const m_slot = if (mixer == .gdp) blk: {
            const s = gdp_i;
            gdp_i += 1;
            break :blk s;
        } else blk: {
            const s = mqa_i;
            mqa_i += 1;
            break :blk s;
        };

        var ffn: FfnKind = .none;
        var ffn_sub: u8 = @intCast(i);
        var e_slot: u8 = 0;
        if (i + 1 < pattern.len and (pattern[i + 1] == '-' or pattern[i + 1] == 'E')) {
            if (pattern[i + 1] == '-') {
                ffn = .dense;
                ffn_sub = @intCast(i + 1);
            } else {
                ffn = .moe;
                // Shortcut MoE tensors live under the mixer sublayer index!
                ffn_sub = @intCast(i);
                e_slot = moe_i;
                moe_i += 1;
            }
            i += 2;
        } else {
            i += 1;
        }
        out[bi] = .{
            .block_idx = @intCast(bi),
            .mixer_sublayer = @intCast(if (ffn == .dense) ffn_sub - 1 else ffn_sub),
            .mixer = mixer,
            .mixer_slot = m_slot,
            .ffn = ffn,
            .ffn_sublayer = ffn_sub,
            .moe_slot = e_slot,
        };
        bi += 1;
    }
    if (bi != num_blocks or gdp_i != num_gdp_blocks or mqa_i != num_mqa_blocks or moe_i != num_moe_blocks) {
        return error.InvalidArchitecture;
    }
    return out;
}

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) Error![]const u8 {
    return std.mem.print(buf, fmt, args) catch return error.InvalidArchitecture;
}

fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

fn q8Bytes(rows: usize, cols: usize) usize {
    return align256(rows * (cols + (cols / 32) * 2));
}

fn q4Bytes(rows: usize, cols: usize) usize {
    return align256(rows * (cols / 2 + (cols / 32) * 2));
}

fn f32Bytes(n: usize) usize {
    return align256(n * 4);
}

fn getSlice(shs: []const MappedShard, map: *const std.StringHashMapUnmanaged(u16), name: []const u8) Error![]const u8 {
    const sid = map.get(name) orelse return error.TensorNotFound;
    const sh = &shs[sid];
    const info = try sh.sf.get(name);
    const start: usize = @intCast(sh.sf.data_offset + info.offset);
    const len: usize = @intCast(info.byte_len);
    return sh.mapped[start..][0..len];
}

/// Holds `mmap`'d safetensors shards, GPU dense weights, and CPU/GPU expert tables.
pub const Checkpoint = struct {
    gpa: Allocator,
    shards: []MappedShard,
    tensor_to_shard: std.StringHashMapUnmanaged(u16),
    name_arena: std.heap.ArenaAllocator,

    /// Raw BF16 `tok_embeddings.weight [262144, 3072]` in CPU `mmap` (`0 MiB` VRAM).
    tok_embeddings_bf16: []const u8,
    /// Direct `mmap` pointers for all `(28 + 1) * 512 = 14,848` routed MXFP4 experts
    /// (slots `0..27` = backbone MoE, slot `28` = `mtp_layers.0`).
    experts: *[num_total_moe_slots][num_experts]ExpertMmapPtrs,

    /// Single contiguous GPU allocation holding all `Q8_0` dense weights + `output.weight` + MTP dense.
    gpu_q8_buf: DevicePtr,
    gpu_q8_bytes: usize,
    /// Single contiguous GPU allocation holding all small FP32 norms/logits/conv/biases.
    gpu_f32_buf: DevicePtr,
    gpu_f32_bytes: usize,

    blocks: [num_blocks]BlockWeights,
    mtp: MtpWeights,
    wide_readout_logit: DevicePtr,
    final_norm: DevicePtr,
    lm_head: DevicePtr,
    /// Compact `Q4_0` copy (`432 MiB`) of `output.weight` for 2x faster lossless MTP drafting.
    lm_head_q4: DevicePtr,

    /// Opens the 4-shard checkpoint directory, `mmap`s shards, and uploads dense weights to GPU.
    pub fn load(gpa: Allocator, io: std.Io, model_dir: []const u8, vram_ceiling_bytes: u64) Error!Checkpoint {
        const pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        const specs = try parseHybridPattern(pattern);

        // 1. Parse consolidated.safetensors.index.json
        const idx_path = try gpa.print("{s}/consolidated.safetensors.index.json", .{model_dir});
        defer gpa.free(idx_path);
        const idx_file = std.Io.Dir.cwd().openFile(io, idx_path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer idx_file.close(io);
        const idx_stat = idx_file.stat(io) catch return error.ReadFailed;
        const idx_raw = try gpa.alloc(u8, @intCast(idx_stat.size));
        defer gpa.free(idx_raw);
        if ((idx_file.readPositionalAll(io, idx_raw, 0) catch return error.ReadFailed) != idx_raw.len) return error.ReadFailed;

        var parsed = std.json.parseFromSlice(std.json.Value, gpa, idx_raw, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const wm_v = parsed.value.object.get("weight_map") orelse return error.InvalidJson;
        if (wm_v != .object) return error.InvalidJson;

        var name_arena = std.heap.ArenaAllocator.init(gpa);
        errdefer name_arena.deinit();
        const aa = name_arena.allocator();

        // Collect unique shard filenames
        var shard_names: std.ArrayList([]const u8) = .empty;
        defer shard_names.deinit(gpa);
        var shard_lookup: std.StringHashMapUnmanaged(u16) = .empty;
        defer shard_lookup.deinit(gpa);

        var tensor_to_shard: std.StringHashMapUnmanaged(u16) = .empty;
        errdefer tensor_to_shard.deinit(gpa);
        try tensor_to_shard.ensureTotalCapacity(gpa, @intCast(wm_v.object.count()));

        var it = wm_v.object.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.* != .string) continue;
            const fn_str = entry.value_ptr.*.string;
            const sid = shard_lookup.get(fn_str) orelse blk: {
                const new_id: u16 = @intCast(shard_names.items.len);
                const fn_dup = try aa.dupe(u8, fn_str);
                try shard_names.append(gpa, fn_dup);
                try shard_lookup.put(gpa, fn_dup, new_id);
                break :blk new_id;
            };
            const k_dup = try aa.dupe(u8, entry.key_ptr.*);
            tensor_to_shard.putAssumeCapacity(k_dup, sid);
        }

        // 2. Open + mmap every shard
        const shards = try gpa.alloc(MappedShard, shard_names.items.len);
        var opened_count: usize = 0;
        errdefer {
            for (shards[0..opened_count]) |*sh| {
                std.posix.munmap(sh.mapped);
                sh.sf.deinit();
                gpa.free(sh.name);
            }
            gpa.free(shards);
        }

        for (shard_names.items, 0..) |fn_str, si| {
            const full_path = try gpa.print("{s}/{s}", .{ model_dir, fn_str });
            defer gpa.free(full_path);
            var sf = try SafetensorsFile.open(gpa, io, full_path);
            errdefer sf.deinit();

            const shard_file = std.Io.Dir.cwd().openFile(io, full_path, .{ .mode = .read_only }) catch return error.OpenFailed;
            defer shard_file.close(io);
            const mapped = std.posix.mmap(
                null,
                @intCast(sf.file_size),
                .{ .READ = true },
                .{ .TYPE = .SHARED },
                shard_file.handle,
                0,
            ) catch return error.MmapFailed;

            shards[si] = .{
                .name = try gpa.dupe(u8, fn_str),
                .sf = sf,
                .mapped = mapped,
            };
            opened_count += 1;
        }

        const tok_emb = try getSlice(shards, &tensor_to_shard, "tok_embeddings.weight");

        // 3. Index all (28 backbone + 1 MTP) * 512 routed MXFP4 expert pointers directly in mmap!
        const experts = try gpa.create([num_total_moe_slots][num_experts]ExpertMmapPtrs);
        errdefer gpa.destroy(experts);

        var name_buf: [160]u8 = undefined;
        for (specs) |sp| {
            if (sp.ffn != .moe) continue;
            for (0..num_experts) |e| {
                const w1q = try getSlice(shards, &tensor_to_shard, try fmtName(&name_buf, "layers.{d}.experts.{d}.w1.weight", .{ sp.ffn_sublayer, e }));
                const w1s = try getSlice(shards, &tensor_to_shard, try fmtName(&name_buf, "layers.{d}.experts.{d}.w1.weight_scale", .{ sp.ffn_sublayer, e }));
                const w2q = try getSlice(shards, &tensor_to_shard, try fmtName(&name_buf, "layers.{d}.experts.{d}.w2.weight", .{ sp.ffn_sublayer, e }));
                const w2s = try getSlice(shards, &tensor_to_shard, try fmtName(&name_buf, "layers.{d}.experts.{d}.w2.weight_scale", .{ sp.ffn_sublayer, e }));
                experts[sp.moe_slot][e] = .{
                    .w1_q = w1q.ptr,
                    .w1_s = w1s.ptr,
                    .w2_q = w2q.ptr,
                    .w2_s = w2s.ptr,
                };
            }
        }
        for (0..num_experts) |e| {
            const w1q = try getSlice(shards, &tensor_to_shard, try fmtName(&name_buf, "mtp_layers.0.experts.{d}.w1.weight", .{e}));
            const w1s = try getSlice(shards, &tensor_to_shard, try fmtName(&name_buf, "mtp_layers.0.experts.{d}.w1.weight_scale", .{e}));
            const w2q = try getSlice(shards, &tensor_to_shard, try fmtName(&name_buf, "mtp_layers.0.experts.{d}.w2.weight", .{e}));
            const w2s = try getSlice(shards, &tensor_to_shard, try fmtName(&name_buf, "mtp_layers.0.experts.{d}.w2.weight_scale", .{e}));
            experts[mtp_moe_slot][e] = .{
                .w1_q = w1q.ptr,
                .w1_s = w1s.ptr,
                .w2_q = w2q.ptr,
                .w2_s = w2s.ptr,
            };
        }

        // 4. Plan exact Q8_0 and F32 GPU buffer sizes (256-byte aligned sub-allocations)
        var q8_off: usize = 0;
        var f32_off: usize = 0;

        // Reserve space for every block + head
        var blocks: [num_blocks]BlockWeights = undefined;
        for (specs, 0..) |sp, bi| {
            var bw = BlockWeights{ .spec = sp };
            bw.attn_read_logit = f32_off;
            f32_off += f32Bytes(3);
            bw.attn_write_logit = f32_off;
            f32_off += f32Bytes(3);
            bw.attn_ret_logit = f32_off;
            f32_off += f32Bytes(3);
            bw.attn_norm = f32_off;
            f32_off += f32Bytes(dim);

            if (sp.mixer == .gdp) {
                bw.gdp.wq = q8_off;
                q8_off += q8Bytes(3072, 3072);
                bw.gdp.wk = q8_off;
                q8_off += q8Bytes(9216, 3072);
                bw.gdp.wv = q8_off;
                q8_off += q8Bytes(4608, 3072);
                bw.gdp.wo_gate = q8_off;
                q8_off += q8Bytes(1536, 3072);
                bw.gdp.w_decay = q8_off;
                q8_off += q8Bytes(24, 3072);
                bw.gdp.w_beta = q8_off;
                q8_off += q8Bytes(72, 3072);
                bw.gdp.wo = q8_off;
                q8_off += q8Bytes(3072, 1536);

                bw.gdp.conv_w = f32_off;
                f32_off += f32Bytes(16896 * 4);
                bw.gdp.a_log = f32_off;
                f32_off += f32Bytes(24);
                bw.gdp.dt_bias = f32_off;
                f32_off += f32Bytes(24);
                bw.gdp.o_norm = f32_off;
                f32_off += f32Bytes(1536);
            } else {
                bw.mqa.wq = q8_off;
                q8_off += q8Bytes(4096, 3072);
                bw.mqa.wk = q8_off;
                q8_off += q8Bytes(256, 3072);
                bw.mqa.wv = q8_off;
                q8_off += q8Bytes(256, 3072);
                bw.mqa.wo = q8_off;
                q8_off += q8Bytes(3072, 4096);
                // DSA Lightning Indexer (~2.0 MiB Q8 + 25 KiB F32 per MQA layer)
                bw.mqa.indexer.q_ln_w = f32_off;
                f32_off += f32Bytes(dim);
                bw.mqa.indexer.q_ln_b = f32_off;
                f32_off += f32Bytes(dim);
                bw.mqa.indexer.k_ln_w = f32_off;
                f32_off += f32Bytes(dsa.head_dim);
                bw.mqa.indexer.k_ln_b = f32_off;
                f32_off += f32Bytes(dsa.head_dim);
                bw.mqa.indexer.wq_b = q8_off;
                q8_off += q8Bytes(dsa.n_heads * dsa.head_dim, dim);
                bw.mqa.indexer.wk_wproj = q8_off;
                q8_off += q8Bytes(dsa.head_dim + dsa.n_heads, dim);
            }

            if (sp.ffn == .dense) {
                bw.dense_ffn.read_logit = f32_off;
                f32_off += f32Bytes(3);
                bw.dense_ffn.write_logit = f32_off;
                f32_off += f32Bytes(3);
                bw.dense_ffn.ret_logit = f32_off;
                f32_off += f32Bytes(3);
                bw.dense_ffn.norm = f32_off;
                f32_off += f32Bytes(dim);
                bw.dense_ffn.w1 = q8_off;
                q8_off += q8Bytes(12288, 3072);
                bw.dense_ffn.w2 = q8_off;
                q8_off += q8Bytes(3072, 12288);
            } else if (sp.ffn == .moe) {
                bw.moe_ffn.shortcut_read_logit = f32_off;
                f32_off += f32Bytes(3);
                bw.moe_ffn.shortcut_norm = f32_off;
                f32_off += f32Bytes(dim);
                bw.moe_ffn.ffn_read_logit = f32_off;
                f32_off += f32Bytes(3);
                bw.moe_ffn.ffn_write_logit = f32_off;
                f32_off += f32Bytes(3);
                bw.moe_ffn.ffn_ret_logit = f32_off;
                f32_off += f32Bytes(3);
                bw.moe_ffn.ffn_norm = f32_off;
                f32_off += f32Bytes(dim);
                bw.moe_ffn.router_biases = f32_off;
                f32_off += f32Bytes(512);
                bw.moe_ffn.latent_norm = f32_off;
                f32_off += f32Bytes(768);

                bw.moe_ffn.gate = q8_off;
                q8_off += q8Bytes(512, 3072);
                bw.moe_ffn.down_proj = q8_off;
                q8_off += q8Bytes(768, 3072);
                bw.moe_ffn.up_proj = q8_off;
                q8_off += q8Bytes(3072, 768);
                bw.moe_ffn.shared_w1 = q8_off;
                q8_off += q8Bytes(4096, 3072);
                bw.moe_ffn.shared_w2 = q8_off;
                q8_off += q8Bytes(3072, 4096);
            }
            blocks[bi] = bw;
        }

        const wide_readout_off = f32_off;
        f32_off += f32Bytes(3);
        const final_norm_off = f32_off;
        f32_off += f32Bytes(dim);
        const lm_head_off = q8_off;
        q8_off += q8Bytes(vocab_size, dim);
        const lm_head_q4_off = q8_off;
        q8_off += q4Bytes(vocab_size, dim);

        // Native MTP-3 single layer (~85 MiB Q8_0 + ~0.1 MiB F32)
        var mtp = MtpWeights{};
        mtp.norm_e = f32_off;
        f32_off += f32Bytes(dim);
        mtp.norm_h = f32_off;
        f32_off += f32Bytes(dim);
        mtp.attn_norm = f32_off;
        f32_off += f32Bytes(dim);
        mtp.ffn_norm = f32_off;
        f32_off += f32Bytes(dim);
        mtp.shortcut_norm = f32_off;
        f32_off += f32Bytes(dim);
        mtp.router_biases = f32_off;
        f32_off += f32Bytes(512);
        mtp.latent_norm = f32_off;
        f32_off += f32Bytes(768);
        mtp.final_norm = f32_off;
        f32_off += f32Bytes(dim);

        mtp.linear = q8_off;
        q8_off += q8Bytes(dim, dim * 2);
        mtp.wq = q8_off;
        q8_off += q8Bytes(4096, dim);
        mtp.wk = q8_off;
        q8_off += q8Bytes(256, dim);
        mtp.wv = q8_off;
        q8_off += q8Bytes(256, dim);
        mtp.wo = q8_off;
        q8_off += q8Bytes(dim, 4096);
        mtp.gate = q8_off;
        q8_off += q8Bytes(512, dim);
        mtp.down_proj = q8_off;
        q8_off += q8Bytes(768, dim);
        mtp.up_proj = q8_off;
        q8_off += q8Bytes(dim, 768);
        mtp.shared_w1 = q8_off;
        q8_off += q8Bytes(4096, dim);
        mtp.shared_w2 = q8_off;
        q8_off += q8Bytes(dim, 4096);
        // Native MTP-3 DSA Lightning Indexer
        mtp.indexer.q_ln_w = f32_off;
        f32_off += f32Bytes(dim);
        mtp.indexer.q_ln_b = f32_off;
        f32_off += f32Bytes(dim);
        mtp.indexer.k_ln_w = f32_off;
        f32_off += f32Bytes(dsa.head_dim);
        mtp.indexer.k_ln_b = f32_off;
        f32_off += f32Bytes(dsa.head_dim);
        mtp.indexer.wq_b = q8_off;
        q8_off += q8Bytes(dsa.n_heads * dsa.head_dim, dim);
        mtp.indexer.wk_wproj = q8_off;
        q8_off += q8Bytes(dsa.head_dim + dsa.n_heads, dim);

        // 5. VRAM safety check BEFORE allocation!
        const mem_info = try cuda.memInfo();
        const used_now = mem_info.total - mem_info.free;
        if (used_now + q8_off + f32_off > vram_ceiling_bytes) return error.VramLimitExceeded;

        const gpu_q8_buf = try cuda.memory.alloc(q8_off);
        errdefer cuda.memory.free(gpu_q8_buf) catch |err| log.warn("nemochonk gpu_q8 free failed: {t}", .{err});
        const gpu_f32_buf = try cuda.memory.alloc(f32_off);
        errdefer cuda.memory.free(gpu_f32_buf) catch |err| log.warn("nemochonk gpu_f32 free failed: {t}", .{err});

        // Convert offsets -> absolute DevicePtrs
        for (&blocks) |*bw| {
            bw.attn_read_logit += gpu_f32_buf;
            bw.attn_write_logit += gpu_f32_buf;
            bw.attn_ret_logit += gpu_f32_buf;
            bw.attn_norm += gpu_f32_buf;
            if (bw.spec.mixer == .gdp) {
                bw.gdp.wq += gpu_q8_buf;
                bw.gdp.wk += gpu_q8_buf;
                bw.gdp.wv += gpu_q8_buf;
                bw.gdp.wo_gate += gpu_q8_buf;
                bw.gdp.w_decay += gpu_q8_buf;
                bw.gdp.w_beta += gpu_q8_buf;
                bw.gdp.wo += gpu_q8_buf;
                bw.gdp.conv_w += gpu_f32_buf;
                bw.gdp.a_log += gpu_f32_buf;
                bw.gdp.dt_bias += gpu_f32_buf;
                bw.gdp.o_norm += gpu_f32_buf;
            } else {
                bw.mqa.wq += gpu_q8_buf;
                bw.mqa.wk += gpu_q8_buf;
                bw.mqa.wv += gpu_q8_buf;
                bw.mqa.wo += gpu_q8_buf;
                bw.mqa.indexer.q_ln_w += gpu_f32_buf;
                bw.mqa.indexer.q_ln_b += gpu_f32_buf;
                bw.mqa.indexer.k_ln_w += gpu_f32_buf;
                bw.mqa.indexer.k_ln_b += gpu_f32_buf;
                bw.mqa.indexer.wq_b += gpu_q8_buf;
                bw.mqa.indexer.wk_wproj += gpu_q8_buf;
            }
            if (bw.spec.ffn == .dense) {
                bw.dense_ffn.read_logit += gpu_f32_buf;
                bw.dense_ffn.write_logit += gpu_f32_buf;
                bw.dense_ffn.ret_logit += gpu_f32_buf;
                bw.dense_ffn.norm += gpu_f32_buf;
                bw.dense_ffn.w1 += gpu_q8_buf;
                bw.dense_ffn.w2 += gpu_q8_buf;
            } else if (bw.spec.ffn == .moe) {
                bw.moe_ffn.shortcut_read_logit += gpu_f32_buf;
                bw.moe_ffn.shortcut_norm += gpu_f32_buf;
                bw.moe_ffn.ffn_read_logit += gpu_f32_buf;
                bw.moe_ffn.ffn_write_logit += gpu_f32_buf;
                bw.moe_ffn.ffn_ret_logit += gpu_f32_buf;
                bw.moe_ffn.ffn_norm += gpu_f32_buf;
                bw.moe_ffn.router_biases += gpu_f32_buf;
                bw.moe_ffn.latent_norm += gpu_f32_buf;
                bw.moe_ffn.gate += gpu_q8_buf;
                bw.moe_ffn.down_proj += gpu_q8_buf;
                bw.moe_ffn.up_proj += gpu_q8_buf;
                bw.moe_ffn.shared_w1 += gpu_q8_buf;
                bw.moe_ffn.shared_w2 += gpu_q8_buf;
            }
        }
        const wide_readout_logit = gpu_f32_buf + wide_readout_off;
        const final_norm = gpu_f32_buf + final_norm_off;
        const lm_head = gpu_q8_buf + lm_head_off;
        const lm_head_q4 = gpu_q8_buf + lm_head_q4_off;

        mtp.norm_e += gpu_f32_buf;
        mtp.norm_h += gpu_f32_buf;
        mtp.attn_norm += gpu_f32_buf;
        mtp.ffn_norm += gpu_f32_buf;
        mtp.shortcut_norm += gpu_f32_buf;
        mtp.router_biases += gpu_f32_buf;
        mtp.latent_norm += gpu_f32_buf;
        mtp.final_norm += gpu_f32_buf;
        mtp.linear += gpu_q8_buf;
        mtp.wq += gpu_q8_buf;
        mtp.wk += gpu_q8_buf;
        mtp.wv += gpu_q8_buf;
        mtp.wo += gpu_q8_buf;
        mtp.gate += gpu_q8_buf;
        mtp.down_proj += gpu_q8_buf;
        mtp.up_proj += gpu_q8_buf;
        mtp.shared_w1 += gpu_q8_buf;
        mtp.shared_w2 += gpu_q8_buf;
        mtp.indexer.q_ln_w += gpu_f32_buf;
        mtp.indexer.q_ln_b += gpu_f32_buf;
        mtp.indexer.k_ln_w += gpu_f32_buf;
        mtp.indexer.k_ln_b += gpu_f32_buf;
        mtp.indexer.wq_b += gpu_q8_buf;
        mtp.indexer.wk_wproj += gpu_q8_buf;

        // 6. Stream BF16 -> Q8_0 and BF16/F32 -> F32 uploads using a single reusable staging buffer!
        const staging = try gpa.alloc(u8, 64 * 1024 * 1024);
        defer gpa.free(staging);

        const Uploader = struct {
            shs: []const MappedShard,
            map: *const std.StringHashMapUnmanaged(u16),
            stg: []u8,

            fn uploadF32(self: *@This(), dst: DevicePtr, name: []const u8) Error!void {
                const sid = self.map.get(name) orelse return error.TensorNotFound;
                const sh = &self.shs[sid];
                const info = try sh.sf.get(name);
                const start: usize = @intCast(sh.sf.data_offset + info.offset);
                const raw = sh.mapped[start..][0..@intCast(info.byte_len)];
                const n: usize = @intCast(info.numel());
                const dst_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, self.stg[0 .. n * 4]));
                switch (info.dtype) {
                    .f32 => @memcpy(std.mem.sliceAsBytes(dst_f32), raw),
                    .bf16 => {
                        for (0..n) |k| {
                            const hi: u32 = std.mem.readInt(u16, raw[k * 2 ..][0..2], .little);
                            dst_f32[k] = @bitCast(hi << 16);
                        }
                    },
                    else => return error.UnsupportedDType,
                }
                try cuda.memory.copyHtoD(dst, std.mem.sliceAsBytes(dst_f32));
            }

            fn uploadQ8(self: *@This(), dst: DevicePtr, name: []const u8, rows: usize, cols: usize) Error!void {
                const raw = try getSlice(self.shs, self.map, name);
                const row_q8_bytes = cols + (cols / 32) * 2;
                const row_bf16_bytes = cols * 2;
                const chunk_rows = @max(@as(usize, 1), self.stg.len / row_q8_bytes);
                var r: usize = 0;
                while (r < rows) {
                    const take = @min(chunk_rows, rows - r);
                    for (0..take) |i| {
                        const row_idx = r + i;
                        quant.mxfp4.quantizeBf16RowToQ8Device(
                            raw[row_idx * row_bf16_bytes ..][0..row_bf16_bytes],
                            self.stg[i * row_q8_bytes ..][0..row_q8_bytes],
                        );
                    }
                    try cuda.memory.copyHtoD(dst + r * row_q8_bytes, self.stg[0 .. take * row_q8_bytes]);
                    r += take;
                }
            }

            /// Quantizes BF16 `[rows, cols]` into compact symmetric `Q4_0` (`cols/2 + (cols/32)*2`
            /// bytes/row, split-8 lo/hi nibbles shifted `+8` in `1..15` + F16 block scales).
            fn uploadQ4(self: *@This(), dst: DevicePtr, name: []const u8, rows: usize, cols: usize) Error!void {
                const raw = try getSlice(self.shs, self.map, name);
                const n_blocks = cols / 32;
                const row_q_bytes = cols / 2;
                const row_q4_bytes = row_q_bytes + n_blocks * 2;
                const row_bf16_bytes = cols * 2;
                const chunk_rows = @max(@as(usize, 1), self.stg.len / row_q4_bytes);
                var r: usize = 0;
                while (r < rows) {
                    const take = @min(chunk_rows, rows - r);
                    for (0..take) |i| {
                        const src_row = raw[(r + i) * row_bf16_bytes ..][0..row_bf16_bytes];
                        const dst_row = self.stg[i * row_q4_bytes ..][0..row_q4_bytes];
                        const dst_q = dst_row[0..row_q_bytes];
                        const dst_s = dst_row[row_q_bytes..][0 .. n_blocks * 2];
                        for (0..n_blocks) |b| {
                            var vals: [32]f32 = undefined;
                            var amax: f32 = 0.0;
                            inline for (0..32) |j| {
                                const elem = b * 32 + j;
                                const hi: u32 = std.mem.readInt(u16, src_row[elem * 2 ..][0..2], .little);
                                const v: f32 = @bitCast(hi << 16);
                                vals[j] = v;
                                const av = @abs(v);
                                if (av > amax) amax = av;
                            }
                            const sc: f32 = amax * (1.0 / 7.0);
                            const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
                            const sc_f16: u16 = @bitCast(@as(f16, @floatCast(sc)));
                            std.mem.writeInt(u16, dst_s[b * 2 ..][0..2], sc_f16, .little);
                            inline for (0..4) |k| {
                                const base = k * 8;
                                inline for (0..4) |j| {
                                    const q_lo: i32 = @intFromFloat(std.math.clamp(@round(vals[base + j] * inv), -7.0, 7.0));
                                    const q_hi: i32 = @intFromFloat(std.math.clamp(@round(vals[base + 4 + j] * inv), -7.0, 7.0));
                                    const u_lo: u8 = @intCast(q_lo + 8);
                                    const u_hi: u8 = @intCast(q_hi + 8);
                                    dst_q[b * 16 + k * 4 + j] = u_lo | (u_hi << 4);
                                }
                            }
                        }
                    }
                    try cuda.memory.copyHtoD(dst + r * row_q4_bytes, self.stg[0 .. take * row_q4_bytes]);
                    r += take;
                }
            }
        };

        var up = Uploader{ .shs = shards, .map = &tensor_to_shard, .stg = staging };

        for (blocks) |bw| {
            const ms = bw.spec.mixer_sublayer;
            try up.uploadF32(bw.attn_read_logit, try fmtName(&name_buf, "layers.{d}.attention_connection.reader.read_logit", .{ms}));
            try up.uploadF32(bw.attn_write_logit, try fmtName(&name_buf, "layers.{d}.attention_connection.writer.write_logit", .{ms}));
            try up.uploadF32(bw.attn_ret_logit, try fmtName(&name_buf, "layers.{d}.attention_connection.writer.discount.retention_logit", .{ms}));
            try up.uploadF32(bw.attn_norm, try fmtName(&name_buf, "layers.{d}.attention_norm.weight", .{ms}));

            if (bw.spec.mixer == .gdp) {
                try up.uploadQ8(bw.gdp.wq, try fmtName(&name_buf, "layers.{d}.attention.wq.weight", .{ms}), 3072, 3072);
                try up.uploadQ8(bw.gdp.wk, try fmtName(&name_buf, "layers.{d}.attention.wk.weight", .{ms}), 9216, 3072);
                try up.uploadQ8(bw.gdp.wv, try fmtName(&name_buf, "layers.{d}.attention.wv.weight", .{ms}), 4608, 3072);
                try up.uploadQ8(bw.gdp.wo_gate, try fmtName(&name_buf, "layers.{d}.attention.wo_gate.weight", .{ms}), 1536, 3072);
                try up.uploadQ8(bw.gdp.w_decay, try fmtName(&name_buf, "layers.{d}.attention.w_decay.weight", .{ms}), 24, 3072);
                try up.uploadQ8(bw.gdp.w_beta, try fmtName(&name_buf, "layers.{d}.attention.w_beta.weight", .{ms}), 72, 3072);
                try up.uploadQ8(bw.gdp.wo, try fmtName(&name_buf, "layers.{d}.attention.wo.weight", .{ms}), 3072, 1536);

                // Concatenate q_conv1d [3072,4], k_conv1d [9216,4], v_conv1d [4608,4]
                try up.uploadF32(bw.gdp.conv_w, try fmtName(&name_buf, "layers.{d}.attention.q_conv1d.weight", .{ms}));
                try up.uploadF32(bw.gdp.conv_w + 3072 * 4 * 4, try fmtName(&name_buf, "layers.{d}.attention.k_conv1d.weight", .{ms}));
                try up.uploadF32(bw.gdp.conv_w + (3072 + 9216) * 4 * 4, try fmtName(&name_buf, "layers.{d}.attention.v_conv1d.weight", .{ms}));
                try up.uploadF32(bw.gdp.a_log, try fmtName(&name_buf, "layers.{d}.attention.decay.A_log", .{ms}));
                try up.uploadF32(bw.gdp.dt_bias, try fmtName(&name_buf, "layers.{d}.attention.decay.dt_bias", .{ms}));
                try up.uploadF32(bw.gdp.o_norm, try fmtName(&name_buf, "layers.{d}.attention.o_norm.weight", .{ms}));
            } else {
                try up.uploadQ8(bw.mqa.wq, try fmtName(&name_buf, "layers.{d}.attention.wq.weight", .{ms}), 4096, 3072);
                try up.uploadQ8(bw.mqa.wk, try fmtName(&name_buf, "layers.{d}.attention.wk.weight", .{ms}), 256, 3072);
                try up.uploadQ8(bw.mqa.wv, try fmtName(&name_buf, "layers.{d}.attention.wv.weight", .{ms}), 256, 3072);
                try up.uploadQ8(bw.mqa.wo, try fmtName(&name_buf, "layers.{d}.attention.wo.weight", .{ms}), 3072, 4096);
                // DSA Lightning Indexer weights
                try up.uploadF32(bw.mqa.indexer.q_ln_w, try fmtName(&name_buf, "layers.{d}.attention.indexer.q_input_norm.weight", .{ms}));
                try up.uploadF32(bw.mqa.indexer.q_ln_b, try fmtName(&name_buf, "layers.{d}.attention.indexer.q_input_norm.bias", .{ms}));
                try up.uploadF32(bw.mqa.indexer.k_ln_w, try fmtName(&name_buf, "layers.{d}.attention.indexer.k_norm.weight", .{ms}));
                try up.uploadF32(bw.mqa.indexer.k_ln_b, try fmtName(&name_buf, "layers.{d}.attention.indexer.k_norm.bias", .{ms}));
                try up.uploadQ8(bw.mqa.indexer.wq_b, try fmtName(&name_buf, "layers.{d}.attention.indexer.wq_b.weight", .{ms}), dsa.n_heads * dsa.head_dim, dim);
                const idx_k_q8_bytes = @as(usize, dsa.head_dim) * (dim + (dim / 32) * 2);
                try up.uploadQ8(bw.mqa.indexer.wk_wproj, try fmtName(&name_buf, "layers.{d}.attention.indexer.wk.weight", .{ms}), dsa.head_dim, dim);
                try up.uploadQ8(bw.mqa.indexer.wk_wproj + idx_k_q8_bytes, try fmtName(&name_buf, "layers.{d}.attention.indexer.weights_proj.weight", .{ms}), dsa.n_heads, dim);
            }

            const fs = bw.spec.ffn_sublayer;
            if (bw.spec.ffn == .dense) {
                try up.uploadF32(bw.dense_ffn.read_logit, try fmtName(&name_buf, "layers.{d}.ffn_connection.reader.read_logit", .{fs}));
                try up.uploadF32(bw.dense_ffn.write_logit, try fmtName(&name_buf, "layers.{d}.ffn_connection.writer.write_logit", .{fs}));
                try up.uploadF32(bw.dense_ffn.ret_logit, try fmtName(&name_buf, "layers.{d}.ffn_connection.writer.discount.retention_logit", .{fs}));
                try up.uploadF32(bw.dense_ffn.norm, try fmtName(&name_buf, "layers.{d}.ffn_norm.weight", .{fs}));
                try up.uploadQ8(bw.dense_ffn.w1, try fmtName(&name_buf, "layers.{d}.ffn.ffn.w1.weight", .{fs}), 12288, 3072);
                try up.uploadQ8(bw.dense_ffn.w2, try fmtName(&name_buf, "layers.{d}.ffn.ffn.w2.weight", .{fs}), 3072, 12288);
            } else if (bw.spec.ffn == .moe) {
                try up.uploadF32(bw.moe_ffn.shortcut_read_logit, try fmtName(&name_buf, "layers.{d}.shortcut_moe_reader.read_logit", .{fs}));
                try up.uploadF32(bw.moe_ffn.shortcut_norm, try fmtName(&name_buf, "layers.{d}.shortcut_moe_pre_norm.weight", .{fs}));
                try up.uploadF32(bw.moe_ffn.ffn_read_logit, try fmtName(&name_buf, "layers.{d}.ffn_connection.reader.read_logit", .{fs}));
                try up.uploadF32(bw.moe_ffn.ffn_write_logit, try fmtName(&name_buf, "layers.{d}.ffn_connection.writer.write_logit", .{fs}));
                try up.uploadF32(bw.moe_ffn.ffn_ret_logit, try fmtName(&name_buf, "layers.{d}.ffn_connection.writer.discount.retention_logit", .{fs}));
                try up.uploadF32(bw.moe_ffn.ffn_norm, try fmtName(&name_buf, "layers.{d}.ffn_norm.weight", .{fs}));
                try up.uploadF32(bw.moe_ffn.router_biases, try fmtName(&name_buf, "layers.{d}.router_biases", .{fs}));
                try up.uploadF32(bw.moe_ffn.latent_norm, try fmtName(&name_buf, "layers.{d}.routed_expert_norm.weight", .{fs}));

                try up.uploadQ8(bw.moe_ffn.gate, try fmtName(&name_buf, "layers.{d}.gate.weight", .{fs}), 512, 3072);
                try up.uploadQ8(bw.moe_ffn.down_proj, try fmtName(&name_buf, "layers.{d}.routed_expert_down_proj.weight", .{fs}), 768, 3072);
                try up.uploadQ8(bw.moe_ffn.up_proj, try fmtName(&name_buf, "layers.{d}.routed_expert_up_proj.weight", .{fs}), 3072, 768);
                try up.uploadQ8(bw.moe_ffn.shared_w1, try fmtName(&name_buf, "layers.{d}.shared_experts.w1.weight", .{fs}), 4096, 3072);
                try up.uploadQ8(bw.moe_ffn.shared_w2, try fmtName(&name_buf, "layers.{d}.shared_experts.w2.weight", .{fs}), 3072, 4096);
            }
        }

        try up.uploadF32(wide_readout_logit, "wide_residual_readout.read_logit");
        try up.uploadF32(final_norm, "norm.weight");
        try up.uploadQ8(lm_head, "output.weight", vocab_size, dim);
        try up.uploadQ4(lm_head_q4, "output.weight", vocab_size, dim);

        // Upload MTP-3 dense weights
        try up.uploadF32(mtp.norm_e, "mtp_norm_e.weight");
        try up.uploadF32(mtp.norm_h, "mtp_norm_h.weight");
        try up.uploadF32(mtp.attn_norm, "mtp_layers.0.attention_norm.weight");
        try up.uploadF32(mtp.ffn_norm, "mtp_layers.0.ffn_norm.weight");
        try up.uploadF32(mtp.shortcut_norm, "mtp_layers.0.shortcut_moe_pre_norm.weight");
        try up.uploadF32(mtp.router_biases, "mtp_layers.0.router_biases");
        try up.uploadF32(mtp.latent_norm, "mtp_layers.0.routed_expert_norm.weight");
        try up.uploadF32(mtp.final_norm, "mtp_norm.weight");

        try up.uploadQ8(mtp.linear, "mtp_linear.weight", dim, dim * 2);
        try up.uploadQ8(mtp.wq, "mtp_layers.0.attention.wq.weight", 4096, dim);
        try up.uploadQ8(mtp.wk, "mtp_layers.0.attention.wk.weight", 256, dim);
        try up.uploadQ8(mtp.wv, "mtp_layers.0.attention.wv.weight", 256, dim);
        try up.uploadQ8(mtp.wo, "mtp_layers.0.attention.wo.weight", dim, 4096);
        try up.uploadQ8(mtp.gate, "mtp_layers.0.gate.weight", 512, dim);
        try up.uploadQ8(mtp.down_proj, "mtp_layers.0.routed_expert_down_proj.weight", 768, dim);
        try up.uploadQ8(mtp.up_proj, "mtp_layers.0.routed_expert_up_proj.weight", dim, 768);
        try up.uploadQ8(mtp.shared_w1, "mtp_layers.0.shared_experts.w1.weight", 4096, dim);
        try up.uploadQ8(mtp.shared_w2, "mtp_layers.0.shared_experts.w2.weight", dim, 4096);
        // Upload MTP-3 DSA Lightning Indexer weights
        try up.uploadF32(mtp.indexer.q_ln_w, "mtp_layers.0.attention.indexer.q_input_norm.weight");
        try up.uploadF32(mtp.indexer.q_ln_b, "mtp_layers.0.attention.indexer.q_input_norm.bias");
        try up.uploadF32(mtp.indexer.k_ln_w, "mtp_layers.0.attention.indexer.k_norm.weight");
        try up.uploadF32(mtp.indexer.k_ln_b, "mtp_layers.0.attention.indexer.k_norm.bias");
        try up.uploadQ8(mtp.indexer.wq_b, "mtp_layers.0.attention.indexer.wq_b.weight", dsa.n_heads * dsa.head_dim, dim);
        const mtp_idx_k_q8_bytes = @as(usize, dsa.head_dim) * (dim + (dim / 32) * 2);
        try up.uploadQ8(mtp.indexer.wk_wproj, "mtp_layers.0.attention.indexer.wk.weight", dsa.head_dim, dim);
        try up.uploadQ8(mtp.indexer.wk_wproj + mtp_idx_k_q8_bytes, "mtp_layers.0.attention.indexer.weights_proj.weight", dsa.n_heads, dim);

        return .{
            .gpa = gpa,
            .shards = shards,
            .tensor_to_shard = tensor_to_shard,
            .name_arena = name_arena,
            .tok_embeddings_bf16 = tok_emb,
            .experts = experts,
            .gpu_q8_buf = gpu_q8_buf,
            .gpu_q8_bytes = q8_off,
            .gpu_f32_buf = gpu_f32_buf,
            .gpu_f32_bytes = f32_off,
            .blocks = blocks,
            .mtp = mtp,
            .wide_readout_logit = wide_readout_logit,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .lm_head_q4 = lm_head_q4,
        };
    }

    /// Releases GPU buffers, unmaps safetensors shards, and frees host metadata.
    pub fn deinit(self: *Checkpoint) void {
        cuda.memory.free(self.gpu_q8_buf) catch |err| log.warn("nemochonk gpu_q8 free failed: {t}", .{err});
        cuda.memory.free(self.gpu_f32_buf) catch |err| log.warn("nemochonk gpu_f32 free failed: {t}", .{err});
        self.gpa.destroy(self.experts);
        for (self.shards) |*sh| {
            std.posix.munmap(sh.mapped);
            sh.sf.deinit();
            self.gpa.free(sh.name);
        }
        self.gpa.free(self.shards);
        self.tensor_to_shard.deinit(self.gpa);
        self.name_arena.deinit();
        self.* = undefined;
    }

    /// Reads token `tid`'s BF16 embedding row (`3072` elems) from CPU `mmap` into FP32 `dst`.
    pub fn lookupEmbedF32(self: *const Checkpoint, tid: u32, dst: *[dim]f32) void {
        const off = @as(usize, tid) * dim * 2;
        const row = self.tok_embeddings_bf16[off..][0 .. dim * 2];
        for (0..dim) |i| {
            const hi: u32 = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
            dst[i] = @bitCast(hi << 16);
        }
    }
};

test "parseHybridPattern decodes exact 40 ML5 blocks" {
    const pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    const specs = try parseHybridPattern(pattern);
    try std.testing.expectEqual(MixerKind.gdp, specs[0].mixer);
    try std.testing.expectEqual(FfnKind.dense, specs[0].ffn);
    try std.testing.expectEqual(@as(u8, 0), specs[0].mixer_sublayer);
    try std.testing.expectEqual(@as(u8, 1), specs[0].ffn_sublayer);

    try std.testing.expectEqual(MixerKind.gdp, specs[2].mixer);
    try std.testing.expectEqual(FfnKind.none, specs[2].ffn);
    try std.testing.expectEqual(@as(u8, 4), specs[2].mixer_sublayer);

    try std.testing.expectEqual(MixerKind.mqa, specs[3].mixer);
    try std.testing.expectEqual(FfnKind.moe, specs[3].ffn);
    try std.testing.expectEqual(@as(u8, 5), specs[3].mixer_sublayer);
    try std.testing.expectEqual(@as(u8, 5), specs[3].ffn_sublayer);
    try std.testing.expectEqual(@as(u8, 0), specs[3].moe_slot);
}
