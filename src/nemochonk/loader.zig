//! Sharded Safetensors `mmap` + multi-threaded streaming `BF16 -> Q8_0 / Q4_0`
//! GPU loader for NemoChonk-Nano-95B-A7B (`#116`, `#127`).
//!
//! Memory architecture on RTX 3090 (24 GiB VRAM, <= 22 GiB peak) + 62 GiB DDR4:
//!   - All 4 safetensors shards (`63.3 GB`) are `mmap`'d read-only via the shared
//!     `weights.safetensors_loader.SafetensorsLoader` (`MAP.SHARED`, 0 pinned RAM):
//!     - `tok_embeddings.weight` (`1.54 GiB` BF16): read 1 row (`6 KiB`) per token on CPU (`0 MiB` VRAM).
//!     - `14,848` routed MXFP4 experts (`46.2 GiB` U8): directly addressable by CPU AVX2 pointers
//!       (`ExpertMmapPtrs`) AND streamed on demand into the GPU hot-expert slab cache.
//!   - Dense BF16 backbone projections + `output.weight` (`7.81 GiB` BF16) are
//!     quantized online in parallel (`QuantPool`, up to 8 SIMD workers) into double-buffered
//!     pinned staging (`2 x 16 MiB`) overlapped with async PCIe HtoD DMA into one contiguous
//!     GPU buffer (`~4.58 GiB` VRAM for `Q8_0` trunk + `Q8_0`/`Q4_0` LM head + MTP).
//!   - Small norms, wide-residual logits, conv1d weights, GDP decay params, and router biases
//!     live in one contiguous FP32 GPU buffer (`~16 MiB` VRAM).

const std = @import("std");
const builtin = @import("builtin");
const log = std.log.scoped(.nemochonk_loader);
const cuda = @import("cuda");
const weights = @import("weights");
const dsa = @import("dsa_indexer.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const sf_loader = weights.safetensors_loader;
const SafetensorsLoader = sf_loader.SafetensorsLoader;
const QuantPool = sf_loader.QuantPool;
const VramBudgetTracker = sf_loader.VramBudgetTracker;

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
/// Byte size of one `g8i8` expert `w1` (`4096 * 3 * 66` = `811,008 B`).
pub const g8i8_w1_bytes: usize = 4096 * 3 * 66;
/// Byte size of one `g8i8` expert `w2` (`768 * 16 * 66` = `811,008 B`).
pub const g8i8_w2_bytes: usize = 768 * 16 * 66;
/// Byte size of one complete `g8i8` expert slab (`w1 + w2` = `1,622,016 B`, `2.06x` smaller than MXFP4).
pub const g8i8_slab_bytes: usize = g8i8_w1_bytes + g8i8_w2_bytes;
/// Matrix-level SoA `w1` packed code offset (`0`, 64B-aligned rows).
pub const g8i8_w1_codes_off: usize = 0;
/// Matrix-level SoA `w1` F16 scale offset (`786,432`).
pub const g8i8_w1_scales_off: usize = 4096 * 3 * 64; // 786,432
/// Matrix-level SoA `w2` packed code offset (`811,008`, 1KiB-aligned rows).
pub const g8i8_w2_codes_off: usize = g8i8_w1_bytes; // 811,008
/// Matrix-level SoA `w2` F16 scale offset (`1,597,440`).
pub const g8i8_w2_scales_off: usize = g8i8_w1_bytes + 768 * 16 * 64; // 1,597,440
const g8i8_header_bytes: usize = 64;
const g8i8_expected_lut_prefix: [8]u8 = .{ 0xec, 0x7e, 0x58, 0x84, 0x43, 0x4d, 0x53, 0x27 };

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
} || cuda.Error || weights.safetensors.Error || sf_loader.Error || weights.lora.Error;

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

/// Direct `mmap` pointers for one `g8i8` routed expert (`blk.<LL>.g8i8.bin`, on-disk AoS `66 B`/block).
pub const G8i8ExpertMmapPtrs = struct {
    w1: [*]const u8, // [4096 * 3 * 66]
    w2: [*]const u8, // [768 * 16 * 66]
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

fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

fn q8Bytes(rows: usize, cols: usize) usize {
    return align256(rows * sf_loader.q8RowBytes(cols));
}

fn q4Bytes(rows: usize, cols: usize) usize {
    return align256(rows * sf_loader.q4RowBytes(cols));
}

fn f32Bytes(n: usize) usize {
    return align256(n * 4);
}

/// Double-buffered pinned staging (`2 x 16 MiB`) + persistent multi-threaded
/// `QuantPool` overlapping CPU `BF16 -> Q8_0/Q4_0/F32` quantization with async
/// PCIe HtoD DMA on a dedicated non-blocking CUDA stream.
const PipelinedUploader = struct {
    const slot_bytes: usize = 16 * 1024 * 1024;
    const flush_threshold: usize = 8 * 1024 * 1024;

    const PendingCopy = struct {
        buf_off: usize,
        dst: DevicePtr,
        len: usize,
    };

    loader: *const SafetensorsLoader,
    pool: *QuantPool,
    bufs: [2]cuda.memory.HostBuffer,
    copy_stream: cuda.Stream,
    evs: [2]cuda.Event,
    in_flight: [2]bool = .{ false, false },
    slot: usize = 0,
    used: usize = 0,
    pending: [256]PendingCopy = undefined,
    n_pending: usize = 0,
    lora_tracker: ?*weights.lora.MatchTracker = null,
    lora_scale: f32 = 1.0,
    lora_mode: weights.lora.ApplyMode = .auto,
    lora_a_scratch: []f32 = &.{},
    lora_row_scratch: []f32 = &.{},
    on_bytes: ?cuda.transfer.ByteProgressHook = null,
    done_bytes: u64 = 0,
    total_bytes: u64 = 0,

    fn init(gpa: Allocator, io: std.Io, loader: *const SafetensorsLoader) Error!PipelinedUploader {
        const pool = try QuantPool.init(gpa, io, 0);
        errdefer pool.deinit();

        const buf0 = try cuda.memory.allocHost(slot_bytes);
        errdefer cuda.memory.freeHost(buf0) catch |err| log.warn("nemochonk stage0 freeHost failed: {t}", .{err});
        const buf1 = try cuda.memory.allocHost(slot_bytes);
        errdefer cuda.memory.freeHost(buf1) catch |err| log.warn("nemochonk stage1 freeHost failed: {t}", .{err});

        const copy_stream = try cuda.Stream.create(.{ .non_blocking = true });
        errdefer copy_stream.destroy() catch |err| log.warn("nemochonk upload stream destroy failed: {t}", .{err});

        const ev0 = try cuda.Event.create(.{ .disable_timing = true });
        errdefer ev0.destroy() catch |err| log.warn("nemochonk upload ev0 destroy failed: {t}", .{err});
        const ev1 = try cuda.Event.create(.{ .disable_timing = true });
        errdefer ev1.destroy() catch |err| log.warn("nemochonk upload ev1 destroy failed: {t}", .{err});

        return .{
            .loader = loader,
            .pool = pool,
            .bufs = .{ buf0, buf1 },
            .copy_stream = copy_stream,
            .evs = .{ ev0, ev1 },
        };
    }

    fn deinit(self: *PipelinedUploader) void {
        self.copy_stream.synchronize() catch |err| log.warn("nemochonk upload stream sync failed: {t}", .{err});
        self.evs[1].destroy() catch |err| log.warn("nemochonk upload ev1 destroy failed: {t}", .{err});
        self.evs[0].destroy() catch |err| log.warn("nemochonk upload ev0 destroy failed: {t}", .{err});
        self.copy_stream.destroy() catch |err| log.warn("nemochonk upload stream destroy failed: {t}", .{err});
        cuda.memory.freeHost(self.bufs[1]) catch |err| log.warn("nemochonk stage1 freeHost failed: {t}", .{err});
        cuda.memory.freeHost(self.bufs[0]) catch |err| log.warn("nemochonk stage0 freeHost failed: {t}", .{err});
        self.pool.deinit();
    }

    fn finish(self: *PipelinedUploader) Error!void {
        try self.flushSlot();
        try self.copy_stream.synchronize();
        self.in_flight = .{ false, false };
    }

    fn ensureSlotReady(self: *PipelinedUploader) Error!void {
        if (self.in_flight[self.slot]) {
            try self.evs[self.slot].synchronize();
            self.in_flight[self.slot] = false;
        }
    }

    fn flushSlot(self: *PipelinedUploader) Error!void {
        if (self.n_pending == 0) return;
        for (self.pending[0..self.n_pending]) |p| {
            try cuda.memory.copyHtoDAsync(p.dst, self.bufs[self.slot][p.buf_off .. p.buf_off + p.len], self.copy_stream);
            self.done_bytes += p.len;
        }
        if (self.on_bytes) |cb| cb.report(@min(self.done_bytes, self.total_bytes), self.total_bytes);
        try self.evs[self.slot].record(self.copy_stream);
        self.in_flight[self.slot] = true;
        self.slot ^= 1;
        self.used = 0;
        self.n_pending = 0;
    }

    fn queueCopy(self: *PipelinedUploader, buf_off: usize, dst: DevicePtr, len: usize) void {
        if (len == 0) return;
        if (self.n_pending > 0) {
            const prev = &self.pending[self.n_pending - 1];
            if (prev.dst + prev.len == dst and prev.buf_off + prev.len == buf_off) {
                prev.len += len;
                return;
            }
        }
        self.pending[self.n_pending] = .{ .buf_off = buf_off, .dst = dst, .len = len };
        self.n_pending += 1;
    }

    fn uploadF32(self: *PipelinedUploader, dst: DevicePtr, name: []const u8) Error!void {
        const ts = try self.loader.getTensor(name);
        const n: usize = @intCast(ts.info.numel());
        const elem_bytes: usize = switch (ts.info.dtype) {
            .f32 => 4,
            .bf16, .f16 => 2,
            .i8, .u8, .i16, .i32, .i64 => return error.UnsupportedDType,
        };
        var done: usize = 0;
        while (done < n) {
            if (self.n_pending == self.pending.len or align16(self.used) + 16 > slot_bytes) {
                try self.flushSlot();
            }
            try self.ensureSlotReady();
            const off = align16(self.used);
            const take = @min(n - done, (slot_bytes - off) / 4);
            const out_bytes = take * 4;
            const dst_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, self.bufs[self.slot][off .. off + out_bytes]));
            try sf_loader.convertBytesToF32(
                ts.info.dtype,
                ts.bytes[done * elem_bytes ..][0 .. take * elem_bytes],
                dst_f32,
            );
            self.queueCopy(off, dst + done * 4, out_bytes);
            self.used = off + out_bytes;
            done += take;
            if (self.used >= flush_threshold or done < n) try self.flushSlot();
        }
    }

    fn uploadQ8(self: *PipelinedUploader, dst: DevicePtr, name: []const u8, rows: usize, cols: usize) Error!void {
        const ts = try self.loader.getTensor(name);
        const row_dst = sf_loader.q8RowBytes(cols);
        const row_src = cols * 2;
        if (ts.bytes.len != rows * row_src) return error.OutOfBounds;
        const lora_pair = if (self.lora_tracker) |tr| tr.take(name) else null;
        if (lora_pair != null and self.lora_mode.resolve(.bf16) != .loadtime) {
            return error.UnsupportedMergeFormat;
        }

        var r: usize = 0;
        while (r < rows) {
            const aligned = align16(self.used);
            const need_flush = self.n_pending == self.pending.len or
                aligned + row_dst > slot_bytes or
                (self.used >= flush_threshold / 2 and (rows - r) * row_dst > slot_bytes - aligned);
            if (need_flush) try self.flushSlot();

            try self.ensureSlotReady();
            const off = align16(self.used);
            const take = @min(rows - r, (slot_bytes - off) / row_dst);
            const n_bytes = take * row_dst;
            const src_chunk = ts.bytes[r * row_src ..][0 .. take * row_src];
            const dst_chunk = self.bufs[self.slot][off..][0..n_bytes];
            if (lora_pair) |pair| {
                const is_bf16 = switch (ts.info.dtype) {
                    .bf16 => true,
                    .f16 => false,
                    .f32, .i8, .u8, .i16, .i32, .i64 => return error.UnsupportedDType,
                };
                try weights.lora.mergeFloat16ToSplitQ8Rows(
                    pair,
                    self.lora_scale,
                    is_bf16,
                    src_chunk,
                    dst_chunk,
                    r,
                    take,
                    cols,
                    self.lora_a_scratch,
                    self.lora_row_scratch,
                );
            } else {
                switch (ts.info.dtype) {
                    .bf16 => self.pool.quantizeBf16ToQ80(src_chunk, dst_chunk, take, cols),
                    .f16 => self.pool.quantizeF16ToQ80(src_chunk, dst_chunk, take, cols),
                    .f32, .i8, .u8, .i16, .i32, .i64 => return error.UnsupportedDType,
                }
            }
            self.queueCopy(off, dst + r * row_dst, n_bytes);
            self.used = off + n_bytes;
            r += take;
            if (self.used >= flush_threshold or r < rows) try self.flushSlot();
        }
    }

    /// Streams `output.weight` once from `mmap`, quantizing each row chunk into
    /// both `Q8_0` (`dst_q8`) and compact symmetric `Q4_0` (`dst_q4`) in parallel.
    fn uploadQ8AndQ4(
        self: *PipelinedUploader,
        dst_q8: DevicePtr,
        dst_q4: DevicePtr,
        name: []const u8,
        rows: usize,
        cols: usize,
    ) Error!void {
        const ts = try self.loader.getTensor(name);
        if (ts.info.dtype != .bf16) return error.UnsupportedDType;
        const row_q8 = sf_loader.q8RowBytes(cols);
        const row_q4 = sf_loader.q4RowBytes(cols);
        const row_src = cols * 2;
        if (ts.bytes.len != rows * row_src) return error.OutOfBounds;

        const cap_rows = @max(@as(usize, 1), (slot_bytes - 16) / (row_q8 + row_q4));
        var r: usize = 0;
        while (r < rows) {
            if (self.used > 0) try self.flushSlot();
            try self.ensureSlotReady();
            const take = @min(rows - r, cap_rows);
            const q8_len = take * row_q8;
            const q4_off = align16(q8_len);
            const q4_len = take * row_q4;
            const src_chunk = ts.bytes[r * row_src ..][0 .. take * row_src];
            self.pool.quantizeBf16ToQ80AndQ40(
                src_chunk,
                self.bufs[self.slot][0..q8_len],
                self.bufs[self.slot][q4_off..][0..q4_len],
                take,
                cols,
            );
            self.queueCopy(0, dst_q8 + r * row_q8, q8_len);
            self.queueCopy(q4_off, dst_q4 + r * row_q4, q4_len);
            self.used = q4_off + q4_len;
            r += take;
            try self.flushSlot();
        }
    }
};

/// Options controlling which optional sub-modules are loaded into VRAM.
pub const LoadOptions = struct {
    /// Load native `mtp_layers.0` + compact `Q4_0` draft LM head (`432 MiB` + `~85 MiB`).
    /// Set to `false` when attaching an external DFlash-2 drafter (`#151`) to reclaim VRAM.
    load_mtp: bool = true,
    /// Optional load-time LoRA adapter path (PEFT dir or GGUF LoRA, `#153`).
    lora_path: ?[]const u8 = null,
    /// User LoRA scale multiplier (`0.0` = identity/no-op, `1.0` = nominal, `#153`).
    lora_scale: f32 = 1.0,
    /// LoRA application mode (`auto`, `loadtime`, or `runtime`, `#153`).
    lora_mode: weights.lora.ApplyMode = .auto,
    /// Optional directory holding quantized `blk.<LL>.g8i8.bin` (+ `blk.mtp.g8i8.bin`) layers (`2.0625 bpw`).
    g8i8_dir: ?[]const u8 = null,
    /// Optional byte-level weight-loading progress hook (`#188`).
    load_progress: ?cuda.transfer.ByteProgressHook = null,
};

fn mmapG8i8Layer(io: std.Io, full_path: []const u8, expected_layer_id: u32) Error![]align(std.heap.page_size_min) const u8 {
    const expected_size: usize = g8i8_header_bytes + num_experts * g8i8_slab_bytes;
    const f = std.Io.Dir.cwd().openFile(io, full_path, .{ .mode = .read_only }) catch return error.OpenFailed;
    defer f.close(io);
    const stat = f.stat(io) catch return error.ReadFailed;
    if (stat.size != expected_size) return error.InvalidArchitecture;
    const mapped = weights.mmap.mapFileReadOnly(io, full_path, expected_size, .shared) catch |err| return switch (err) {
        error.OpenFailed => error.OpenFailed,
        else => error.MmapFailed,
    };
    errdefer std.posix.munmap(mapped);

    if (!std.mem.eql(u8, mapped[0..8], "NCG8I801")) return error.InvalidArchitecture;
    const layer_id = std.mem.readInt(u32, mapped[8..12], .little);
    const n_exp = std.mem.readInt(u32, mapped[12..16], .little);
    const lat = std.mem.readInt(u32, mapped[16..20], .little);
    const hid = std.mem.readInt(u32, mapped[20..24], .little);
    const w1_b = std.mem.readInt(u64, mapped[24..32], .little);
    const w2_b = std.mem.readInt(u64, mapped[32..40], .little);
    if (layer_id != expected_layer_id or n_exp != num_experts or lat != 768 or hid != 4096 or
        w1_b != num_experts * g8i8_w1_bytes or w2_b != num_experts * g8i8_w2_bytes or
        !std.mem.eql(u8, mapped[40..48], &g8i8_expected_lut_prefix))
    {
        return error.InvalidArchitecture;
    }
    return mapped;
}

fn madviseWillNeed(ptr: [*]const u8, len: usize) void {
    if (comptime builtin.os.tag != .linux) return;
    if (len == 0) return;
    const page: usize = std.heap.page_size_min;
    const raw: usize = @intFromPtr(ptr);
    const aligned_raw: usize = raw & ~(page - 1);
    const delta: usize = raw - aligned_raw;
    const aligned_ptr: [*]u8 = @ptrFromInt(aligned_raw);
    _ = std.os.linux.madvise(aligned_ptr, len + delta, std.os.linux.MADV.WILLNEED);
}

fn issueAsyncReadahead(
    io: std.Io,
    tok_emb: []const u8,
    sf: *const SafetensorsLoader,
    g8i8_mmaps: *const [num_total_moe_slots]?[]align(std.heap.page_size_min) const u8,
    is_g8i8: bool,
) void {
    if (comptime builtin.os.tag != .linux) return;
    const mem = weights.mmap.readProcMeminfo(io);
    const avail_mib = mem.availableMib();
    // Reserve >= 8 GiB untouched and never exceed half of MemAvailable so async
    // NVMe readahead overlaps with dense upload without ever risking OOM or swap.
    if (avail_mib <= 8192) return;
    var budget: usize = @intCast(@min(avail_mib / 2, avail_mib - 8192) * 1024 * 1024);

    if (tok_emb.len > 0 and budget >= tok_emb.len) {
        madviseWillNeed(tok_emb.ptr, tok_emb.len);
        budget -= tok_emb.len;
    }
    if (budget == 0) return;

    if (is_g8i8) {
        var n_mapped: usize = 0;
        for (g8i8_mmaps) |maybe_mm| {
            if (maybe_mm != null) n_mapped += 1;
        }
        if (n_mapped == 0) return;
        const per_slot = budget / n_mapped;
        if (per_slot == 0) return;
        for (g8i8_mmaps) |maybe_mm| {
            const mm = maybe_mm orelse continue;
            madviseWillNeed(mm.ptr, @min(mm.len, per_slot));
        }
    } else {
        if (sf.shards.len == 0) return;
        const per_shard = budget / sf.shards.len;
        if (per_shard == 0) return;
        for (sf.shards) |sh| {
            madviseWillNeed(sh.mapped.ptr, @min(sh.mapped.len, per_shard));
        }
    }
}

/// Holds `mmap`'d safetensors shards, GPU dense weights, and CPU/GPU expert tables.
pub const Checkpoint = struct {
    gpa: Allocator,
    sf: SafetensorsLoader,

    /// Raw BF16 `tok_embeddings.weight [262144, 3072]` in CPU `mmap` (`0 MiB` VRAM).
    tok_embeddings_bf16: []const u8,
    /// Direct `mmap` pointers for all `(28 + 1) * 512 = 14,848` routed MXFP4 experts
    /// (slots `0..27` = backbone MoE, slot `28` = `mtp_layers.0` when `has_mtp` is true).
    experts: *[num_total_moe_slots][num_experts]ExpertMmapPtrs,
    /// Optional `mmap`'d `blk.<LL>.g8i8.bin` files when `g8i8_dir` is configured (`0 MiB` VRAM).
    g8i8_mmaps: [num_total_moe_slots]?[]align(std.heap.page_size_min) const u8 = @splat(null),
    /// Direct `mmap` pointers for `g8i8` experts when `is_g8i8 == true`.
    g8i8_experts: ?*[num_total_moe_slots][num_experts]G8i8ExpertMmapPtrs = null,
    /// True when routed MoE experts are loaded in native `g8i8` (`2.0625 bpw`) format.
    is_g8i8: bool = false,

    /// Single contiguous GPU allocation holding all `Q8_0` dense weights + `output.weight` (+ optional MTP dense).
    gpu_q8_buf: DevicePtr,
    gpu_q8_bytes: usize,
    /// Single contiguous GPU allocation holding all small FP32 norms/logits/conv/biases.
    gpu_f32_buf: DevicePtr,
    gpu_f32_bytes: usize,

    blocks: [num_blocks]BlockWeights,
    mtp: MtpWeights,
    /// True when `mtp_layers.0` and `lm_head_q4` were loaded into VRAM.
    has_mtp: bool,
    wide_readout_logit: DevicePtr,
    final_norm: DevicePtr,
    lm_head: DevicePtr,
    /// Compact `Q4_0` copy (`432 MiB`) of `output.weight` for 2x faster lossless MTP drafting (`0` when `!has_mtp`).
    lm_head_q4: DevicePtr,

    /// Opens the sharded checkpoint directory, `mmap`s shards, and streams dense weights to GPU.
    pub fn load(gpa: Allocator, io: std.Io, model_dir: []const u8, vram_ceiling_bytes: u64) Error!Checkpoint {
        return loadWithOptions(gpa, io, model_dir, vram_ceiling_bytes, .{});
    }

    /// Opens the sharded checkpoint directory with configurable optional module loading (`load_mtp`).
    pub fn loadWithOptions(
        gpa: Allocator,
        io: std.Io,
        model_dir: []const u8,
        vram_ceiling_bytes: u64,
        opts: LoadOptions,
    ) Error!Checkpoint {
        const pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        const specs = try parseHybridPattern(pattern);

        // 1. Open and read-only mmap all checkpoint shards (zero pinned RAM for cold tensors)
        var sf = try SafetensorsLoader.open(gpa, io, model_dir);
        errdefer sf.deinit();

        const tok_emb = try sf.getTensorBytes("tok_embeddings.weight");

        // 2. Index routed MXFP4 expert pointers directly in mmap (28 backbone + optional MTP slot)
        const experts = try gpa.create([num_total_moe_slots][num_experts]ExpertMmapPtrs);
        errdefer gpa.destroy(experts);

        var name_buf: [160]u8 = undefined;
        for (specs) |sp| {
            if (sp.ffn != .moe) continue;
            for (0..num_experts) |e| {
                const w1q = try sf.getTensorBytes(try fmtName(&name_buf, "layers.{d}.experts.{d}.w1.weight", .{ sp.ffn_sublayer, e }));
                const w1s = try sf.getTensorBytes(try fmtName(&name_buf, "layers.{d}.experts.{d}.w1.weight_scale", .{ sp.ffn_sublayer, e }));
                const w2q = try sf.getTensorBytes(try fmtName(&name_buf, "layers.{d}.experts.{d}.w2.weight", .{ sp.ffn_sublayer, e }));
                const w2s = try sf.getTensorBytes(try fmtName(&name_buf, "layers.{d}.experts.{d}.w2.weight_scale", .{ sp.ffn_sublayer, e }));
                experts[sp.moe_slot][e] = .{ .w1_q = w1q.ptr, .w1_s = w1s.ptr, .w2_q = w2q.ptr, .w2_s = w2s.ptr };
            }
        }
        if (opts.load_mtp) {
            for (0..num_experts) |e| {
                const w1q = try sf.getTensorBytes(try fmtName(&name_buf, "mtp_layers.0.experts.{d}.w1.weight", .{e}));
                const w1s = try sf.getTensorBytes(try fmtName(&name_buf, "mtp_layers.0.experts.{d}.w1.weight_scale", .{e}));
                const w2q = try sf.getTensorBytes(try fmtName(&name_buf, "mtp_layers.0.experts.{d}.w2.weight", .{e}));
                const w2s = try sf.getTensorBytes(try fmtName(&name_buf, "mtp_layers.0.experts.{d}.w2.weight_scale", .{e}));
                experts[mtp_moe_slot][e] = .{ .w1_q = w1q.ptr, .w1_s = w1s.ptr, .w2_q = w2q.ptr, .w2_s = w2s.ptr };
            }
        }

        // 2b. Optional `g8i8` (`2.0625 bpw`) MoE layer overlay (`blk.<LL>.g8i8.bin` + `blk.mtp.g8i8.bin`).
        var g8i8_mmaps: [num_total_moe_slots]?[]align(std.heap.page_size_min) const u8 = @splat(null);
        errdefer {
            for (g8i8_mmaps) |maybe_mm| {
                if (maybe_mm) |mm| std.posix.munmap(mm);
            }
        }
        var g8i8_experts: ?*[num_total_moe_slots][num_experts]G8i8ExpertMmapPtrs = null;
        errdefer if (g8i8_experts) |ge| gpa.destroy(ge);
        if (opts.g8i8_dir) |gdir| {
            const ge = try gpa.create([num_total_moe_slots][num_experts]G8i8ExpertMmapPtrs);
            g8i8_experts = ge;
            for (specs) |sp| {
                if (sp.ffn != .moe) continue;
                const path = try std.Io.Dir.path.join(gpa, &.{ gdir, try fmtName(&name_buf, "blk.{d:0>2}.g8i8.bin", .{sp.ffn_sublayer}) });
                defer gpa.free(path);
                const mm = try mmapG8i8Layer(io, path, sp.ffn_sublayer);
                g8i8_mmaps[sp.moe_slot] = mm;
                const w1_base = mm.ptr + g8i8_header_bytes;
                const w2_base = w1_base + num_experts * g8i8_w1_bytes;
                for (0..num_experts) |e| {
                    ge[sp.moe_slot][e] = .{
                        .w1 = w1_base + e * g8i8_w1_bytes,
                        .w2 = w2_base + e * g8i8_w2_bytes,
                    };
                }
            }
            if (opts.load_mtp) {
                const mtp_path = try std.Io.Dir.path.join(gpa, &.{ gdir, "blk.mtp.g8i8.bin" });
                defer gpa.free(mtp_path);
                const mm = try mmapG8i8Layer(io, mtp_path, 0xFFFF_FFFF);
                g8i8_mmaps[mtp_moe_slot] = mm;
                const w1_base = mm.ptr + g8i8_header_bytes;
                const w2_base = w1_base + num_experts * g8i8_w1_bytes;
                for (0..num_experts) |e| {
                    ge[mtp_moe_slot][e] = .{
                        .w1 = w1_base + e * g8i8_w1_bytes,
                        .w2 = w2_base + e * g8i8_w2_bytes,
                    };
                }
            }
            log.info("Loaded NemoChonk g8i8 overlay from {s} ({d} slots, 1.55 MiB/expert)", .{
                gdir,
                @as(usize, if (opts.load_mtp) num_total_moe_slots else num_moe_blocks),
            });
        }

        // 2c. Kick off non-blocking kernel async NVMe readahead on `tok_embeddings` +
        //     bounded expert weight window right before dense upload + LoRA merge so
        //     Request #1 avoids cold major page-fault stalls (`#198`).
        issueAsyncReadahead(io, tok_emb, &sf, &g8i8_mmaps, g8i8_experts != null);

        // 3. Plan exact Q8_0 and F32 GPU buffer sizes (256-byte aligned sub-allocations)
        var q8_off: usize = 0;
        var f32_off: usize = 0;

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
                const row_b = sf_loader.q8RowBytes(3072);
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
                // Zero-gap contiguity required by `gemvQ8FusedGdpKernel` (`#137`).
                std.debug.assert(bw.gdp.wk == bw.gdp.wq + 3072 * row_b);
                std.debug.assert(bw.gdp.wv == bw.gdp.wk + 9216 * row_b);
                std.debug.assert(bw.gdp.wo_gate == bw.gdp.wv + 4608 * row_b);
                std.debug.assert(bw.gdp.w_decay == bw.gdp.wo_gate + 1536 * row_b);
                std.debug.assert(bw.gdp.w_beta == bw.gdp.w_decay + 24 * row_b);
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
                const row_b = sf_loader.q8RowBytes(3072);
                bw.mqa.wq = q8_off;
                q8_off += q8Bytes(4096, 3072);
                bw.mqa.wk = q8_off;
                q8_off += q8Bytes(256, 3072);
                bw.mqa.wv = q8_off;
                q8_off += q8Bytes(256, 3072);
                // Zero-gap contiguity required by `gemvQ8FusedMqaKernel` (`#137`).
                std.debug.assert(bw.mqa.wk == bw.mqa.wq + 4096 * row_b);
                std.debug.assert(bw.mqa.wv == bw.mqa.wk + 256 * row_b);
                bw.mqa.wo = q8_off;
                q8_off += q8Bytes(3072, 4096);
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
                // Zero-gap contiguity required by `gemvQ8FusedMoeProKernel` (`#137`).
                std.debug.assert(bw.moe_ffn.down_proj == bw.moe_ffn.gate + 512 * sf_loader.q8RowBytes(3072));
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
        if (opts.load_mtp) {
            q8_off += q4Bytes(vocab_size, dim);
        }

        // Optional native MTP-3 single layer (~85 MiB Q8_0 + ~0.1 MiB F32; skipped when DFlash-2 attached)
        var mtp = MtpWeights{};
        if (opts.load_mtp) {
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
            std.debug.assert(mtp.wk == mtp.wq + 4096 * sf_loader.q8RowBytes(dim));
            std.debug.assert(mtp.wv == mtp.wk + 256 * sf_loader.q8RowBytes(dim));
            mtp.wo = q8_off;
            q8_off += q8Bytes(dim, 4096);
            mtp.gate = q8_off;
            q8_off += q8Bytes(512, dim);
            mtp.down_proj = q8_off;
            q8_off += q8Bytes(768, dim);
            std.debug.assert(mtp.down_proj == mtp.gate + 512 * sf_loader.q8RowBytes(dim));
            mtp.up_proj = q8_off;
            q8_off += q8Bytes(dim, 768);
            mtp.shared_w1 = q8_off;
            q8_off += q8Bytes(4096, dim);
            mtp.shared_w2 = q8_off;
            q8_off += q8Bytes(dim, 4096);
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
        }

        // 4. Pre-allocation VRAM safety check via shared VramBudgetTracker
        const used_now = try cuda.transfer.usedVramBytes();
        var vram_budget = VramBudgetTracker.init(vram_ceiling_bytes, used_now);
        try vram_budget.reserve(q8_off);
        try vram_budget.reserve(f32_off);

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
        const lm_head_q4: DevicePtr = if (opts.load_mtp) gpu_q8_buf + lm_head_q4_off else 0;

        if (opts.load_mtp) {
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
        }

        // 5. Parallel streaming BF16 -> Q8_0/Q4_0/F32 + double-buffered async HtoD upload
        var lora_adapter: ?weights.lora.LoraAdapter = null;
        defer if (lora_adapter) |*la| la.deinit();
        var lora_tracker: ?weights.lora.MatchTracker = null;
        defer if (lora_tracker) |*lt| lt.deinit();
        var lora_a_scratch: []f32 = &.{};
        defer if (lora_a_scratch.len > 0) gpa.free(lora_a_scratch);
        var lora_row_scratch: []f32 = &.{};
        defer if (lora_row_scratch.len > 0) gpa.free(lora_row_scratch);
        const lora_t0 = std.Io.Clock.awake.now(io);
        if (opts.lora_path) |lp| {
            lora_adapter = try weights.lora.LoraAdapter.open(gpa, io, lp);
            lora_tracker = try weights.lora.MatchTracker.init(gpa, &lora_adapter.?);
            var max_ae: usize = 1;
            var max_in: usize = 1;
            for (lora_adapter.?.pairs) |p| {
                const ae: usize = @as(usize, p.rank) * @as(usize, p.in_dim);
                if (ae > max_ae) max_ae = ae;
                if (p.in_dim > max_in) max_in = p.in_dim;
            }
            lora_a_scratch = try gpa.alloc(f32, max_ae);
            lora_row_scratch = try gpa.alloc(f32, max_in);
        }

        var up = try PipelinedUploader.init(gpa, io, &sf);
        defer up.deinit();
        up.on_bytes = opts.load_progress;
        up.total_bytes = q8_off + f32_off;
        if (up.on_bytes) |cb| cb.report(0, up.total_bytes);
        if (lora_tracker != null) {
            up.lora_tracker = &lora_tracker.?;
            up.lora_scale = opts.lora_scale;
            up.lora_mode = opts.lora_mode;
            up.lora_a_scratch = lora_a_scratch;
            up.lora_row_scratch = lora_row_scratch;
        }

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
                try up.uploadF32(bw.mqa.indexer.q_ln_w, try fmtName(&name_buf, "layers.{d}.attention.indexer.q_input_norm.weight", .{ms}));
                try up.uploadF32(bw.mqa.indexer.q_ln_b, try fmtName(&name_buf, "layers.{d}.attention.indexer.q_input_norm.bias", .{ms}));
                try up.uploadF32(bw.mqa.indexer.k_ln_w, try fmtName(&name_buf, "layers.{d}.attention.indexer.k_norm.weight", .{ms}));
                try up.uploadF32(bw.mqa.indexer.k_ln_b, try fmtName(&name_buf, "layers.{d}.attention.indexer.k_norm.bias", .{ms}));
                try up.uploadQ8(bw.mqa.indexer.wq_b, try fmtName(&name_buf, "layers.{d}.attention.indexer.wq_b.weight", .{ms}), dsa.n_heads * dsa.head_dim, dim);
                const idx_k_q8_bytes = @as(usize, dsa.head_dim) * sf_loader.q8RowBytes(dim);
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
        if (opts.load_mtp) {
            try up.uploadQ8AndQ4(lm_head, lm_head_q4, "output.weight", vocab_size, dim);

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
            try up.uploadF32(mtp.indexer.q_ln_w, "mtp_layers.0.attention.indexer.q_input_norm.weight");
            try up.uploadF32(mtp.indexer.q_ln_b, "mtp_layers.0.attention.indexer.q_input_norm.bias");
            try up.uploadF32(mtp.indexer.k_ln_w, "mtp_layers.0.attention.indexer.k_norm.weight");
            try up.uploadF32(mtp.indexer.k_ln_b, "mtp_layers.0.attention.indexer.k_norm.bias");
            try up.uploadQ8(mtp.indexer.wq_b, "mtp_layers.0.attention.indexer.wq_b.weight", dsa.n_heads * dsa.head_dim, dim);
            const mtp_idx_k_q8_bytes = @as(usize, dsa.head_dim) * sf_loader.q8RowBytes(dim);
            try up.uploadQ8(mtp.indexer.wk_wproj, "mtp_layers.0.attention.indexer.wk.weight", dsa.head_dim, dim);
            try up.uploadQ8(mtp.indexer.wk_wproj + mtp_idx_k_q8_bytes, "mtp_layers.0.attention.indexer.weights_proj.weight", dsa.n_heads, dim);
        } else {
            try up.uploadQ8(lm_head, "output.weight", vocab_size, dim);
        }

        try up.finish();
        if (lora_tracker) |*lt| {
            try lt.verifyAllMatched("nemochonk");
            const dt_ms = @as(f64, @floatFromInt(lora_t0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;
            log.info("LoRA (nemochonk): loadtime-merged {d}/{d} tensors in {d:.1} ms (scale={d:.3}, 0 MiB extra VRAM)", .{
                lora_adapter.?.pairs.len,
                lora_adapter.?.pairs.len,
                dt_ms,
                opts.lora_scale,
            });
        }

        return .{
            .gpa = gpa,
            .sf = sf,
            .tok_embeddings_bf16 = tok_emb,
            .experts = experts,
            .g8i8_mmaps = g8i8_mmaps,
            .g8i8_experts = g8i8_experts,
            .is_g8i8 = g8i8_experts != null,
            .gpu_q8_buf = gpu_q8_buf,
            .gpu_q8_bytes = q8_off,
            .gpu_f32_buf = gpu_f32_buf,
            .gpu_f32_bytes = f32_off,
            .blocks = blocks,
            .mtp = mtp,
            .has_mtp = opts.load_mtp,
            .wide_readout_logit = wide_readout_logit,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .lm_head_q4 = lm_head_q4,
        };
    }

    /// Packed byte size of one expert slab for this checkpoint (`g8i8` or `MXFP4`).
    pub fn expertSlabBytes(self: *const Checkpoint) usize {
        return if (self.is_g8i8) g8i8_slab_bytes else slab_total_bytes;
    }

    /// Releases GPU buffers, unmaps safetensors shards, and frees host metadata.
    pub fn deinit(self: *Checkpoint) void {
        cuda.memory.free(self.gpu_q8_buf) catch |err| log.warn("nemochonk gpu_q8 free failed: {t}", .{err});
        cuda.memory.free(self.gpu_f32_buf) catch |err| log.warn("nemochonk gpu_f32 free failed: {t}", .{err});
        for (self.g8i8_mmaps) |maybe_mm| {
            if (maybe_mm) |mm| std.posix.munmap(mm);
        }
        if (self.g8i8_experts) |ge| self.gpa.destroy(ge);
        self.gpa.destroy(self.experts);
        self.sf.deinit();
        self.* = undefined;
    }

    /// Reads token `tid`'s BF16 embedding row (`3072` elems) from CPU `mmap` into FP32 `dst`.
    pub fn lookupEmbedF32(self: *const Checkpoint, tid: u32, dst: *[dim]f32) void {
        const off = @as(usize, tid) * dim * 2;
        const row = self.tok_embeddings_bf16[off..][0 .. dim * 2];
        sf_loader.bf16BytesToF32(row, dst);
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
