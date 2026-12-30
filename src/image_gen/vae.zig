//! Ephemeral pure-Zig GPU `Qwen-Image-2.1` VAE (`WanVAE`, `temporal_kernel=1`,
//! native 4-channel RGBA, `16x` spatial downscale/upscale, `#83` Lot 2).
//!
//! Holds **0 MiB VRAM at rest**: `open()` only parses the Safetensors header.
//! Decoder (`~440 MiB` packed BF16) and encoder (`~190 MiB` packed BF16) are
//! lazily packed into separate pinned host mirrors on first use, streamed onto
//! temporary GPU VRAM under `vram_ceiling_bytes`, executed via `HMMA.16816`
//! implicit-GEMM convolutions, and immediately freed before returning.

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const weights = @import("weights");
const root = @import("root.zig");
const vae_tile = @import("vae_tile.zig");
const events = @import("events.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;
const TensorInfo = weights.safetensors.TensorInfo;
const KernelFns = root.KernelFns;
const alignUp = root.alignUp;
const WeightPart = vae_tile.WeightPart;

/// Maximum per-buffer activation budget (`360 MiB`) keeping total streamed+banded VAE VRAM `<= 1.65 GiB` even at 2K (`#179`).
/// Default per-activation-buffer cap for Qwen-Image-2.1 horizontal banding (`360 MiB`, `#179`).
pub const max_band_buf_bytes: u64 = 360 * 1024 * 1024;

/// Hard card-wide VRAM ceiling (`22 GiB`) matching `AGENTS.md`.
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;

/// Per-channel latent mean (`[64]`) for `Qwen-Image-2.1` (`comfy/latent_formats.py`).
pub const latents_mean: [64]f32 = .{
    0.5126,  0.7721,  -0.0631, 1.3506,  -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873,  -1.7177, -0.6510, 0.2732,  0.7562,  -0.6163, -1.0277, 3.8363,
    2.0210,  0.0472,  0.9320,  2.0087,  2.4954,  -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826,  3.7046,  -1.3035, 2.7286,  -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555,  0.0746,  -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809,  -0.4433, 0.3764,  0.5729,
    -2.0595, 1.0960,  -1.3260, -2.0211, -5.0179, 0.5275,  4.0162,  1.8505,
    0.3026,  1.9373,  1.4937,  0.2632,  0.5547,  -1.7121, -0.1562, 0.0304,
};

/// Per-channel latent std (`[64]`) for `Qwen-Image-2.1` (`comfy/latent_formats.py`).
pub const latents_std: [64]f32 = .{
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
};

/// Errors returned by `QwenImage21Vae`.
pub const Error = error{
    InvalidVaeShape,
    VramLimitExceeded,
    Cancelled,
    OutOfMemory,
} || cuda.Error || weights.safetensors.Error;

const ConvOffsets = root.ConvOffsets;

const ResBlockOffsets = struct {
    norm1_g: u64,
    conv1: ConvOffsets,
    norm2_g: u64,
    conv2: ConvOffsets,
    shortcut: ?ConvOffsets,
};

const MidAttnOffsets = struct {
    norm_g: u64,
    to_qkv: ConvOffsets,
    proj: ConvOffsets,
};

const UpStageOffsets = struct {
    in_dim: u32,
    out_dim: u32,
    factor_t: u32,
    res: [3]ResBlockOffsets,
    resample: ?ConvOffsets,
};

const DownStageOffsets = struct {
    in_dim: u32,
    out_dim: u32,
    factor_t: u32,
    factor_s: u32,
    res: [2]ResBlockOffsets,
    resample: ?ConvOffsets,
};

const PackOp = union(enum) {
    /// Convert BF16/F16/F32 1D vector (norm gamma or bias) -> F32 at `dst_off`.
    vec_f32: struct {
        info: TensorInfo,
        dst_off: u64,
        n_elems: u32,
    },
    /// Repack Conv2d/Conv3d(kt=1) weight `[c_out, c_in, k_h, k_w]` -> `[c_out, k_h*k_w, alignUp(c_in,16)]` BF16.
    conv_bf16: struct {
        info: TensorInfo,
        dst_off: u64,
        c_out: u32,
        c_in: u32,
        n_taps: u32,
    },
};

const DecoderLayout = struct {
    conv2: ConvOffsets,
    conv1: ConvOffsets,
    mid_res0: ResBlockOffsets,
    mid_attn: MidAttnOffsets,
    mid_res2: ResBlockOffsets,
    stages: [5]UpStageOffsets,
    head_norm_g: u64,
    head_conv: ConvOffsets,
    /// Stage weight byte ranges in `pinned_dec`: `0 = mid`, `1..5 = stages[0..4]`, `6 = head` (`#179`).
    parts: [7]WeightPart,
    max_part_bytes: u64,
    total_bytes: u64,
    ops: []PackOp,
};

const EncoderLayout = struct {
    conv1: ConvOffsets,
    stages: [5]DownStageOffsets,
    mid_res0: ResBlockOffsets,
    mid_attn: MidAttnOffsets,
    mid_res2: ResBlockOffsets,
    head_norm_g: u64,
    head_conv: ConvOffsets,
    post_conv1_mu: ConvOffsets,
    /// Stage weight byte ranges in `pinned_enc`: `0 = conv1+stage0`, `1..4 = stages[1..4]`, `5 = mid+head+post` (`#179`).
    parts: [6]WeightPart,
    max_part_bytes: u64,
    total_bytes: u64,
    ops: []PackOp,
};

/// Ephemeral GPU `Qwen-Image-2.1` VAE (`0 MiB` VRAM at rest).
pub const QwenImage21Vae = struct {
    sf: SafetensorsFile,
    dec: DecoderLayout,
    enc: EncoderLayout,
    z_dim: u32,
    img_channels: u32,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,
    /// Per-activation-buffer cap for horizontal banding (`360 MiB` default -> `<= 1.65 GiB` peak VRAM at 2K, `#179`).
    band_buf_cap_bytes: u64 = max_band_buf_bytes,

    pinned_dec: ?cuda.memory.HostBuffer = null,
    pinned_enc: ?cuda.memory.HostBuffer = null,

    /// Parse `vae_path` Safetensors header and build decoder/encoder packing plans (`0 MiB` VRAM).
    pub fn open(gpa: Allocator, io: std.Io, vae_path: []const u8) Error!QwenImage21Vae {
        var sf = try SafetensorsFile.open(gpa, io, vae_path);
        errdefer sf.deinit();

        const z_info = try sf.get("conv2.weight");
        const head_info = try sf.get("decoder.head.2.weight");
        const z_dim: u32 = @intCast(z_info.shape[0]);
        const img_channels: u32 = @intCast(head_info.shape[0]);
        if (z_dim != 64 or img_channels != 4) return error.InvalidVaeShape;

        const dec = try buildDecoderLayout(gpa, &sf, z_dim, img_channels);
        errdefer gpa.free(dec.ops);

        const enc = try buildEncoderLayout(gpa, &sf, z_dim, img_channels);
        errdefer gpa.free(enc.ops);

        return .{
            .sf = sf,
            .dec = dec,
            .enc = enc,
            .z_dim = z_dim,
            .img_channels = img_channels,
        };
    }

    /// Free CPU plans and any lazily allocated pinned host mirrors.
    pub fn deinit(self: *QwenImage21Vae, gpa: Allocator) void {
        if (self.pinned_dec) |h| cuda.memory.freeHost(h) catch |err| log.warn("vae freeHost dec failed: {t}", .{err});
        if (self.pinned_enc) |h| cuda.memory.freeHost(h) catch |err| log.warn("vae freeHost enc failed: {t}", .{err});
        gpa.free(self.dec.ops);
        gpa.free(self.enc.ops);
        self.sf.deinit();
        self.* = undefined;
    }

    /// Decode latent `z_nhwc` (`[h_lat, w_lat, 64]` f32, already unnormalized) into
    /// RGBA `[h_lat * 16, w_lat * 16, 4]` f32 (`[-1, 1]`). Frees 100% of VRAM before returning.
    pub fn decode(
        self: *QwenImage21Vae,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        z_nhwc: []const f32,
        h_lat: u32,
        w_lat: u32,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        const batch = [_][]const f32{z_nhwc};
        const outs = try self.decodeBatch(gpa, io, fns, &batch, h_lat, w_lat, stream);
        defer gpa.free(outs);
        return outs[0];
    }

    /// Estimates peak GPU VRAM bytes required by streamed+banded `decodeBatch` for `(h_lat, w_lat)` (`#177`, `#179`).
    /// Stays bounded at `<= 1.65 GiB` even at `2048x2048` and `2752x1536`!
    pub fn estimateDecodeVramBytes(self: *const QwenImage21Vae, h_lat: u32, w_lat: u32) u64 {
        const mem = self.computeDecodeArenaSizes(h_lat, w_lat);
        return mem.total_vram;
    }

    /// Estimates peak GPU VRAM bytes required by streamed+banded `encode` for `(h_img, w_img)` (`#178`, `#179`).
    pub fn estimateEncodeVramBytes(self: *const QwenImage21Vae, h_img: u32, w_img: u32) u64 {
        const mem = self.computeEncodeArenaSizes(h_img / 16, w_img / 16);
        return mem.total_vram;
    }

    fn computeDecodeArenaSizes(self: *const QwenImage21Vae, h_lat: u32, w_lat: u32) struct {
        core_lat: u32,
        w_slot_bytes: u64,
        buf_bytes: u64,
        stage_save_bytes: u64,
        total_vram: u64,
    } {
        const core_lat = vae_tile.chooseQwenDecodeBandCoreLat(h_lat, w_lat, self.band_buf_cap_bytes);
        const h_img: u64 = @as(u64, h_lat) * 16;
        const w_img: u64 = @as(u64, w_lat) * 16;
        const max_h_16x: u64 = @min(h_img, @as(u64, core_lat) * 16 + 16);
        const max_h_8x: u64 = @min(@as(u64, h_lat) * 8, @as(u64, core_lat) * 8 + 26);
        const max_h_4x: u64 = @min(@as(u64, h_lat) * 4, @as(u64, core_lat) * 4 + 26);
        const max_h_2x: u64 = @min(@as(u64, h_lat) * 2, @as(u64, core_lat) * 2 + 28);

        var peak_elems: u64 = max_h_16x * w_img * 288;
        peak_elems = @max(peak_elems, max_h_8x * (@as(u64, w_lat) * 8) * 576);
        peak_elems = @max(peak_elems, max_h_4x * (@as(u64, w_lat) * 4) * 1152);
        peak_elems = @max(peak_elems, max_h_2x * (@as(u64, w_lat) * 2) * 1152);
        peak_elems = @max(peak_elems, @as(u64, h_lat) * w_lat * 3456); // middle.1 QKV (3 * 1152)

        const buf_bytes = alignUp(peak_elems * @sizeOf(f32), 256);
        const stage_save_elems: u64 = @max(
            max_h_8x * (@as(u64, w_lat) * 8) * 576,
            @max(max_h_4x * (@as(u64, w_lat) * 4) * 1152, @as(u64, h_lat) * w_lat * 1152),
        );
        const stage_save_bytes = alignUp(stage_save_elems * @sizeOf(f32), 256);
        const w_slot_bytes = alignUp(self.dec.max_part_bytes, 256);
        const total_vram = 2 * w_slot_bytes + 3 * buf_bytes + stage_save_bytes;
        return .{
            .core_lat = core_lat,
            .w_slot_bytes = w_slot_bytes,
            .buf_bytes = buf_bytes,
            .stage_save_bytes = stage_save_bytes,
            .total_vram = total_vram,
        };
    }

    fn computeEncodeArenaSizes(self: *const QwenImage21Vae, h_lat: u32, w_lat: u32) struct {
        core_lat: u32,
        w_slot_bytes: u64,
        buf_bytes: u64,
        total_vram: u64,
    } {
        const core_lat = vae_tile.chooseQwenEncodeBandCoreLat(h_lat, w_lat, max_band_buf_bytes);
        const h_img: u64 = @as(u64, h_lat) * 16;
        const w_img: u64 = @as(u64, w_lat) * 16;
        const max_h_16x: u64 = @min(h_img, @as(u64, core_lat) * 16 + 2 * vae_tile.qwen_encode_init_px_halo);
        var peak_elems: u64 = max_h_16x * w_img * 96;
        peak_elems = @max(peak_elems, @as(u64, h_lat) * w_lat * 2304); // middle.1 QKV (3 * 768)
        const buf_bytes = alignUp(peak_elems * @sizeOf(f32), 256);
        const w_slot_bytes = alignUp(self.enc.max_part_bytes, 256);
        const total_vram = 2 * w_slot_bytes + 4 * buf_bytes;
        return .{
            .core_lat = core_lat,
            .w_slot_bytes = w_slot_bytes,
            .buf_bytes = buf_bytes,
            .total_vram = total_vram,
        };
    }

    /// Optional per-image callback invoked as soon as image `idx` finishes decoding (`#179`).
    pub const DecodedImageSink = struct {
        ctx: *anyopaque,
        onImageFn: *const fn (ctx: *anyopaque, idx: usize, rgba: []const f32) anyerror!void,
    };

    /// Decode a batch of latents (`[h_lat, w_lat, 64]` f32 each) using **exact progressive-halo
    /// horizontal bands + double-buffered stage-by-stage weight streaming** (`<= 1.65 GiB` peak VRAM
    /// even at `2048x2048` / `2752x1536`, `0 MiB` at rest, `#112`, `#179`).
    pub fn decodeBatch(
        self: *QwenImage21Vae,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        latents: []const []const f32,
        h_lat: u32,
        w_lat: u32,
        stream: ?cuda.Stream,
    ) Error![][]f32 {
        return self.decodeBatchWithSink(gpa, io, fns, latents, h_lat, w_lat, stream, null);
    }

    /// Number of horizontal bands used when encoding an `h_img x w_img` image (`#209`).
    pub fn countEncodeBands(h_img: u32, w_img: u32) u32 {
        const h_lat: u32 = @max(@as(u32, 1), h_img / 16);
        const w_lat: u32 = @max(@as(u32, 1), w_img / 16);
        const core_lat = vae_tile.chooseQwenEncodeBandCoreLat(h_lat, w_lat, max_band_buf_bytes);
        return (h_lat + core_lat - 1) / core_lat;
    }

    /// Like `decodeBatch`, optionally notifying `sink` immediately after each image decodes (`#179`).
    pub fn decodeBatchWithSink(
        self: *QwenImage21Vae,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        latents: []const []const f32,
        h_lat: u32,
        w_lat: u32,
        stream: ?cuda.Stream,
        sink: ?DecodedImageSink,
    ) Error![][]f32 {
        return self.decodeBatchWithProgress(gpa, io, fns, latents, h_lat, w_lat, stream, sink, null, null);
    }

    /// Like `decodeBatchWithSink`, reporting per-image `decode/vae` tiles/blocks and checking `cancel_flag` (`#209`).
    pub fn decodeBatchWithProgress(
        self: *QwenImage21Vae,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        latents: []const []const f32,
        h_lat: u32,
        w_lat: u32,
        stream: ?cuda.Stream,
        sink: ?DecodedImageSink,
        observer: ?events.StepObserver,
        cancel_flag: ?*const std.atomic.Value(bool),
    ) Error![][]f32 {
        if (latents.len == 0) return error.InvalidVaeShape;
        const expected = @as(usize, h_lat) * w_lat * self.z_dim;
        for (latents) |z_nhwc| {
            if (z_nhwc.len != expected) return error.InvalidVaeShape;
        }
        try events.checkCancel(cancel_flag);

        const h_img: u32 = h_lat * 16;
        const w_img: u32 = w_lat * 16;
        const mem = self.computeDecodeArenaSizes(h_lat, w_lat);
        const bands = try vae_tile.buildQwenDecodeBands(gpa, h_lat, mem.core_lat);
        defer gpa.free(bands);

        const dec_unit: events.Unit = if (bands.len > 1) .tiles else .blocks;
        const dec_total: u32 = if (bands.len > 1) @intCast(bands.len) else 7;
        const n_imgs: u32 = @intCast(latents.len);
        if (observer) |obs| {
            obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .done = 0, .total = dec_total, .unit = dec_unit, .image = 0, .images = n_imgs });
        }

        try self.ensurePackReady(gpa, io, &self.pinned_dec, self.dec.ops, self.dec.total_bytes);
        const host_blob = self.pinned_dec.?;

        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, mem.total_vram);

        const arena_dev = try cuda.memory.alloc(mem.total_vram);
        defer cuda.memory.free(arena_dev) catch |err| log.warn("vae decode arena free failed: {t}", .{err});

        const w_slot0 = arena_dev;
        const w_slot1 = w_slot0 + mem.w_slot_bytes;
        const buf_a_base = w_slot1 + mem.w_slot_bytes;
        const buf_b_base = buf_a_base + mem.buf_bytes;
        const buf_c = buf_b_base + mem.buf_bytes;
        const buf_stage = buf_c + mem.buf_bytes;

        var streamer = try vae_tile.StageWeightStreamer.init(w_slot0, w_slot1, stream);
        defer streamer.deinit();
        const cs: ?cuda.Stream = streamer.comp_stream;

        const mid_host: []f32 = if (bands.len > 1)
            try gpa.alloc(f32, @as(usize, h_lat) * w_lat * 1152)
        else
            &.{};
        defer if (mid_host.len > 0) gpa.free(mid_host);

        const outs = try gpa.alloc([]f32, latents.len);
        var completed: usize = 0;
        errdefer {
            for (outs[0..completed]) |o| gpa.free(o);
            gpa.free(outs);
        }

        for (latents, 0..) |z_nhwc, idx| {
            try events.checkCancel(cancel_flag);
            const img_u32: u32 = @intCast(idx);
            if (observer) |obs| {
                if (idx > 0) {
                    obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .done = 0, .total = dec_total, .unit = dec_unit, .image = img_u32, .images = n_imgs });
                }
            }
            var blk_fences = try events.EventFenceTracker(7).init(
                if (bands.len == 1) 7 else 0,
                if (bands.len == 1) observer else null,
                cancel_flag,
                .decode,
                .vae,
                .blocks,
                0,
                7,
                img_u32,
                n_imgs,
            );
            defer blk_fences.deinit();

            // 1. Run `mid` (`conv2 + conv1 + middle.0/1/2`) ONCE whole at `1x` latent resolution.
            const mid_slot = try streamer.prefetch(host_blob, self.dec.parts[0]);
            const st0_prefetch_early = if (bands.len == 1) try streamer.prefetch(host_blob, self.dec.parts[1]) else 0;
            const w_mid = try streamer.acquire(mid_slot);

            try cuda.memory.copyHtoDAsync(buf_a_base, std.mem.sliceAsBytes(z_nhwc), cs);
            try launchConv(fns, w_mid, self.dec.conv2, buf_a_base, 0, buf_b_base, h_lat, w_lat, h_lat, w_lat, 1, false, cs);
            try launchConv(fns, w_mid, self.dec.conv1, buf_b_base, 0, buf_a_base, h_lat, w_lat, h_lat, w_lat, 1, false, cs);
            try launchResBlock(fns, w_mid, self.dec.mid_res0, buf_a_base, buf_b_base, buf_c, h_lat, w_lat, cs);
            try launchMidAttn(fns, w_mid, self.dec.mid_attn, buf_a_base, buf_b_base, buf_c, h_lat, w_lat, cs);
            try launchResBlock(fns, w_mid, self.dec.mid_res2, buf_a_base, buf_b_base, buf_c, h_lat, w_lat, cs);
            try blk_fences.recordAndPoll(0, cs);
            try streamer.release(mid_slot);

            if (bands.len > 1) {
                try streamer.comp_stream.synchronize();
                try events.checkCancel(cancel_flag);
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(mid_host), buf_a_base);
            }

            const out = try gpa.alloc(f32, @as(usize, h_img) * w_img * self.img_channels);
            errdefer gpa.free(out);

            // 2. Decode exact progressive-halo horizontal bands through Stages 0..4 + Head,
            //    double-buffering stage weights on `copy_stream` (`0` blending, exact vs monolithic!).
            for (bands, 0..) |b, bi| {
                try events.checkCancel(cancel_flag);
                var a_dev = buf_a_base;
                var b_dev = buf_b_base;
                var cur_h: u32 = b.inHeight();
                var cur_w: u32 = w_lat;
                var top_h: u32 = b.top_halo;
                var bot_h: u32 = b.bot_halo;
                var top_b: bool = b.top_is_border;
                var bot_b: bool = b.bot_is_border;

                if (bands.len > 1) {
                    const row_elems: usize = @as(usize, w_lat) * 1152;
                    const src_slice = mid_host[@as(usize, b.in_y0) * row_elems .. @as(usize, b.in_y1) * row_elems];
                    try cuda.memory.copyHtoDAsync(a_dev, std.mem.sliceAsBytes(src_slice), cs);
                }

                var cur_slot: usize = if (bands.len == 1 and bi == 0)
                    st0_prefetch_early
                else
                    try streamer.prefetch(host_blob, self.dec.parts[1]);

                for (self.dec.stages, 0..) |st, si| {
                    // Overlap upload of next stage (or head when `si == 4`) with this stage's compute.
                    const next_slot = try streamer.prefetch(host_blob, self.dec.parts[si + 2]);
                    const w_st = try streamer.acquire(cur_slot);

                    if (st.resample) |rc| {
                        const save_bytes = @as(usize, cur_h) * cur_w * st.in_dim * @sizeOf(f32);
                        try cuda.memory.copyDtoDAsync(buf_stage, a_dev, save_bytes, cs);
                        for (st.res) |rb| {
                            try launchResBlock(fns, w_st, rb, a_dev, b_dev, buf_c, cur_h, cur_w, cs);
                        }
                        const crop = vae_tile.computeQwenDecodeStageCrop(cur_h, top_h, bot_h, top_b, bot_b, si);
                        const a_off_bytes = @as(u64, crop.drop_top_pre_up) * cur_w * st.out_dim * @sizeOf(f32);
                        const st_off_bytes = @as(u64, crop.drop_top_pre_up) * cur_w * st.in_dim * @sizeOf(f32);
                        const up_h = crop.valid_h_pre_up * 2;
                        const next_w = cur_w * 2;

                        try launchUpsample2x(fns, a_dev + a_off_bytes, b_dev, crop.valid_h_pre_up, cur_w, st.out_dim, cs);
                        try launchConv(fns, w_st, rc, b_dev, 0, a_dev, up_h, next_w, up_h, next_w, 1, false, cs);
                        try launchDupUpAdd(fns, buf_stage + st_off_bytes, a_dev, crop.valid_h_pre_up, cur_w, st.in_dim, st.out_dim, st.factor_t, cs);

                        if (crop.drop_top_post_up > 0 or crop.drop_bot_post_up > 0) {
                            const post_off = @as(u64, crop.drop_top_post_up) * next_w * st.out_dim * @sizeOf(f32);
                            const keep_bytes = @as(usize, crop.next_h) * next_w * st.out_dim * @sizeOf(f32);
                            try cuda.memory.copyDtoDAsync(b_dev, a_dev + post_off, keep_bytes, cs);
                            std.mem.swap(DevicePtr, &a_dev, &b_dev);
                        }
                        cur_h = crop.next_h;
                        cur_w = next_w;
                        top_h = crop.next_top_halo;
                        bot_h = crop.next_bot_halo;
                        top_b = crop.next_top_border;
                        bot_b = crop.next_bot_border;
                    } else {
                        for (st.res) |rb| {
                            try launchResBlock(fns, w_st, rb, a_dev, b_dev, buf_c, cur_h, cur_w, cs);
                        }
                        const s4 = vae_tile.computeQwenDecodeStage4Drop(top_h, bot_h, top_b, bot_b);
                        if (s4.drop_top > 0 or s4.drop_bot > 0) {
                            const valid_h = cur_h - s4.drop_top - s4.drop_bot;
                            const off = @as(u64, s4.drop_top) * cur_w * st.out_dim * @sizeOf(f32);
                            const keep_bytes = @as(usize, valid_h) * cur_w * st.out_dim * @sizeOf(f32);
                            try cuda.memory.copyDtoDAsync(b_dev, a_dev + off, keep_bytes, cs);
                            std.mem.swap(DevicePtr, &a_dev, &b_dev);
                            cur_h = valid_h;
                            top_h = s4.head_top_halo;
                            bot_h = s4.head_bot_halo;
                        }
                    }

                    try blk_fences.recordAndPoll(1 + si, cs);
                    try streamer.release(cur_slot);
                    cur_slot = next_slot;
                }

                // Head (`part 6`): RMSNorm + SiLU -> Conv3x3(144 -> 4)
                const w_head = try streamer.acquire(cur_slot);
                try launchRmsNormSilu(fns, w_head + self.dec.head_norm_g, a_dev, b_dev, cur_h * cur_w, 144, true, cs);
                try launchConv(fns, w_head, self.dec.head_conv, b_dev, 0, a_dev, cur_h, cur_w, cur_h, cur_w, 1, false, cs);
                try blk_fences.recordAndPoll(6, cs);
                try streamer.release(cur_slot);
                if (bands.len == 1) {
                    try blk_fences.waitAndReport(io, cs);
                } else {
                    try streamer.comp_stream.synchronize();
                }

                const out_row_elems: usize = @as(usize, w_img) * self.img_channels;
                const core_rows: usize = b.outY1() - b.outY0();
                const dev_off: u64 = @as(u64, top_h) * out_row_elems * @sizeOf(f32);
                const dst_slice = out[@as(usize, b.outY0()) * out_row_elems .. @as(usize, b.outY1()) * out_row_elems];
                std.debug.assert(dst_slice.len == core_rows * out_row_elems);
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst_slice), a_dev + dev_off);
                if (bands.len > 1) {
                    if (observer) |obs| {
                        obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .done = @intCast(bi + 1), .total = dec_total, .unit = .tiles, .image = img_u32, .images = n_imgs });
                    }
                }
            }

            outs[idx] = out;
            completed = idx + 1;
            if (sink) |s| {
                s.onImageFn(s.ctx, idx, out) catch |err| {
                    if (err == error.Cancelled) return error.Cancelled;
                    log.warn("vae decoded image sink[{d}] failed: {t}", .{ idx, err });
                };
            }
        }
        return outs;
    }

    /// Encode RGBA image `img_nhwc` (`[h_img, w_img, 4]` f32 in `[-1, 1]`, `h_img, w_img`
    /// multiples of 16) into latent `mu` (`[h_img / 16, w_img / 16, 64]` f32) using exact
    /// horizontal bands + double-buffered stage weight streaming (`<= 1.65 GiB` VRAM even at 2K, `#179`).
    pub fn encode(
        self: *QwenImage21Vae,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        img_nhwc: []const f32,
        h_img: u32,
        w_img: u32,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        return self.encodeWithProgress(gpa, io, fns, img_nhwc, h_img, w_img, stream, .{});
    }

    /// Like `encode`, reporting `encode/vae` tiles/blocks into `prog` and checking `prog.cancel_flag` (`#209`).
    pub fn encodeWithProgress(
        self: *QwenImage21Vae,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        img_nhwc: []const f32,
        h_img: u32,
        w_img: u32,
        stream: ?cuda.Stream,
        prog: events.VaeProgressRange,
    ) Error![]f32 {
        if (h_img % 16 != 0 or w_img % 16 != 0) return error.InvalidVaeShape;
        const expected = @as(usize, h_img) * w_img * self.img_channels;
        if (img_nhwc.len != expected) return error.InvalidVaeShape;
        try events.checkCancel(prog.cancel_flag);

        const h_lat: u32 = h_img / 16;
        const w_lat: u32 = w_img / 16;
        const mem = self.computeEncodeArenaSizes(h_lat, w_lat);
        const bands = try vae_tile.buildQwenEncodeBands(gpa, h_lat, mem.core_lat);
        defer gpa.free(bands);

        try self.ensurePackReady(gpa, io, &self.pinned_enc, self.enc.ops, self.enc.total_bytes);
        const host_blob = self.pinned_enc.?;

        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, mem.total_vram);

        const arena_dev = try cuda.memory.alloc(mem.total_vram);
        defer cuda.memory.free(arena_dev) catch |err| log.warn("vae encode arena free failed: {t}", .{err});

        const w_slot0 = arena_dev;
        const w_slot1 = w_slot0 + mem.w_slot_bytes;
        const buf_a = w_slot1 + mem.w_slot_bytes;
        const buf_b = buf_a + mem.buf_bytes;
        const buf_c = buf_b + mem.buf_bytes;
        const buf_stage = buf_c + mem.buf_bytes;

        var streamer = try vae_tile.StageWeightStreamer.init(w_slot0, w_slot1, stream);
        defer streamer.deinit();
        const cs: ?cuda.Stream = streamer.comp_stream;

        const enc_mid_in: []f32 = if (bands.len > 1)
            try gpa.alloc(f32, @as(usize, h_lat) * w_lat * 768)
        else
            &.{};
        defer if (enc_mid_in.len > 0) gpa.free(enc_mid_in);

        const track_blocks = (bands.len == 1 and prog.unit == .blocks);
        var enc_fences = try events.EventFenceTracker(6).init(
            if (track_blocks) 6 else 0,
            if (track_blocks) prog.observer else null,
            prog.cancel_flag,
            prog.stage,
            .vae,
            .blocks,
            prog.offset,
            prog.total,
            prog.image,
            prog.images,
        );
        defer enc_fences.deinit();

        // 1. Run `conv1 + Stages 0..4` band-by-band (`16x -> 1x`) with exact 144-px halo.
        for (bands, 0..) |b, bi| {
            try events.checkCancel(prog.cancel_flag);
            const in_h = b.inPxHeight();
            const px_row_elems: usize = @as(usize, w_img) * self.img_channels;
            const src_px = img_nhwc[@as(usize, b.in_px_y0) * px_row_elems .. @as(usize, b.in_px_y1) * px_row_elems];
            try cuda.memory.copyHtoDAsync(buf_b, std.mem.sliceAsBytes(src_px), cs);

            var cur_slot = try streamer.prefetch(host_blob, self.enc.parts[0]);
            var cur_h: u32 = in_h;
            var cur_w: u32 = w_img;

            for (self.enc.stages, 0..) |st, si| {
                const next_slot = if (si + 1 < self.enc.stages.len)
                    try streamer.prefetch(host_blob, self.enc.parts[si + 1])
                else if (bands.len == 1)
                    try streamer.prefetch(host_blob, self.enc.parts[5])
                else
                    0;
                const w_st = try streamer.acquire(cur_slot);

                if (si == 0) {
                    try launchConv(fns, w_st, self.enc.conv1, buf_b, 0, buf_a, cur_h, cur_w, cur_h, cur_w, 1, false, cs);
                }
                const save_bytes = @as(usize, cur_h) * cur_w * st.in_dim * @sizeOf(f32);
                try cuda.memory.copyDtoDAsync(buf_stage, buf_a, save_bytes, cs);
                for (st.res) |rb| {
                    try launchResBlock(fns, w_st, rb, buf_a, buf_b, buf_c, cur_h, cur_w, cs);
                }
                const next_h = cur_h / st.factor_s;
                const next_w = cur_w / st.factor_s;
                if (st.resample) |rc| {
                    try launchConv(fns, w_st, rc, buf_a, 0, buf_b, cur_h, cur_w, next_h, next_w, 2, false, cs);
                    const out_bytes = @as(usize, next_h) * next_w * st.out_dim * @sizeOf(f32);
                    try cuda.memory.copyDtoDAsync(buf_a, buf_b, out_bytes, cs);
                }
                try launchAvgDownAdd(fns, buf_stage, buf_a, cur_h, cur_w, st.in_dim, st.out_dim, st.factor_t, st.factor_s, cs);
                cur_h = next_h;
                cur_w = next_w;

                try enc_fences.recordAndPoll(si, cs);
                try streamer.release(cur_slot);
                cur_slot = next_slot;
            }

            if (bands.len > 1) {
                try streamer.comp_stream.synchronize();
                const top_lat: u32 = b.top_px_halo / 16;
                const lat_row_elems: usize = @as(usize, w_lat) * 768;
                const dev_off: u64 = @as(u64, top_lat) * lat_row_elems * @sizeOf(f32);
                const dst_lat = enc_mid_in[@as(usize, b.core_lat_y0) * lat_row_elems .. @as(usize, b.core_lat_y1) * lat_row_elems];
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst_lat), buf_a + dev_off);
                // Hold final tile report until mid+head finishes below so `done == total` means encode is done.
                if (bi + 1 < bands.len) prog.report(@intCast(bi + 1));
            } else {
                // Single band: `cur_slot` already prefetched `parts[5]` (mid+head+post) and `buf_a` holds full `[h_lat, w_lat, 768]`.
                const w_mid = try streamer.acquire(cur_slot);
                try launchResBlock(fns, w_mid, self.enc.mid_res0, buf_a, buf_b, buf_c, h_lat, w_lat, cs);
                try launchMidAttn(fns, w_mid, self.enc.mid_attn, buf_a, buf_b, buf_c, h_lat, w_lat, cs);
                try launchResBlock(fns, w_mid, self.enc.mid_res2, buf_a, buf_b, buf_c, h_lat, w_lat, cs);
                try launchRmsNormSilu(fns, w_mid + self.enc.head_norm_g, buf_a, buf_b, h_lat * w_lat, 768, true, cs);
                try launchConv(fns, w_mid, self.enc.head_conv, buf_b, 0, buf_a, h_lat, w_lat, h_lat, w_lat, 1, false, cs);
                try launchConv(fns, w_mid, self.enc.post_conv1_mu, buf_a, 0, buf_b, h_lat, w_lat, h_lat, w_lat, 1, false, cs);
                try enc_fences.recordAndPoll(5, cs);
                try streamer.release(cur_slot);
                if (track_blocks) {
                    try enc_fences.waitAndReport(io, cs);
                } else {
                    try streamer.comp_stream.synchronize();
                    try events.checkCancel(prog.cancel_flag);
                    prog.report(1);
                }

                const out = try gpa.alloc(f32, @as(usize, h_lat) * w_lat * self.z_dim);
                errdefer gpa.free(out);
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), buf_b);
                return out;
            }
        }

        // 2. Multi-band path: run `mid + head + post_conv1_mu` ONCE whole at `1x` latent resolution.
        try events.checkCancel(prog.cancel_flag);
        const mid_slot = try streamer.prefetch(host_blob, self.enc.parts[5]);
        const w_mid = try streamer.acquire(mid_slot);
        try cuda.memory.copyHtoDAsync(buf_a, std.mem.sliceAsBytes(enc_mid_in), cs);
        try launchResBlock(fns, w_mid, self.enc.mid_res0, buf_a, buf_b, buf_c, h_lat, w_lat, cs);
        try launchMidAttn(fns, w_mid, self.enc.mid_attn, buf_a, buf_b, buf_c, h_lat, w_lat, cs);
        try launchResBlock(fns, w_mid, self.enc.mid_res2, buf_a, buf_b, buf_c, h_lat, w_lat, cs);
        try launchRmsNormSilu(fns, w_mid + self.enc.head_norm_g, buf_a, buf_b, h_lat * w_lat, 768, true, cs);
        try launchConv(fns, w_mid, self.enc.head_conv, buf_b, 0, buf_a, h_lat, w_lat, h_lat, w_lat, 1, false, cs);
        try launchConv(fns, w_mid, self.enc.post_conv1_mu, buf_a, 0, buf_b, h_lat, w_lat, h_lat, w_lat, 1, false, cs);
        try streamer.release(mid_slot);
        try streamer.comp_stream.synchronize();
        try events.checkCancel(prog.cancel_flag);
        prog.report(@intCast(bands.len));

        const out = try gpa.alloc(f32, @as(usize, h_lat) * w_lat * self.z_dim);
        errdefer gpa.free(out);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), buf_b);
        return out;
    }

    fn ensurePackReady(
        self: *const QwenImage21Vae,
        gpa: Allocator,
        io: std.Io,
        cache_slot: *?cuda.memory.HostBuffer,
        ops: []const PackOp,
        total_bytes: u64,
    ) Error!void {
        if (cache_slot.* == null) {
            const buf = try cuda.memory.hostAlloc(@intCast(total_bytes), .{});
            errdefer cuda.memory.freeHost(buf) catch |err| log.warn("vae freeHost on err failed: {t}", .{err});
            try populatePackBuffer(&self.sf, gpa, io, ops, buf);
            cache_slot.* = buf;
        }
    }
};

// ============================================================================
// GPU launch helpers
// ============================================================================

fn launchRmsNormSilu(
    fns: *const KernelFns,
    gamma_dev: DevicePtr,
    x_dev: DevicePtr,
    out_dev: DevicePtr,
    n_pix: u32,
    c_dim: u32,
    do_silu: bool,
    stream: ?cuda.Stream,
) cuda.Error!void {
    try cuda.launch(fns.vae_rms_norm_silu, .{
        .grid = .{ .x = n_pix },
        .block = .{ .x = 128 },
        .stream = stream,
    }, .{ x_dev, gamma_dev, out_dev, c_dim, @as(u32, if (do_silu) 1 else 0) });
}

fn launchConv(
    fns: *const KernelFns,
    w_dev: DevicePtr,
    conv: ConvOffsets,
    x_dev: DevicePtr,
    res_dev: DevicePtr,
    out_dev: DevicePtr,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    stride: u32,
    add_res: bool,
    stream: ?cuda.Stream,
) cuda.Error!void {
    try fns.launchVaeConv2d(
        x_dev,
        w_dev + conv.w,
        w_dev + conv.b,
        res_dev,
        out_dev,
        h_in,
        w_in,
        conv.c_in,
        h_out,
        w_out,
        conv.c_out,
        conv.k_size,
        stride,
        @as(u32, if (add_res) 1 else 0),
        stream,
    );
}

/// Runs a `WanVAE` `ResidualBlock` in-place on `buf_x` (using `buf_t1`, `buf_t2` as scratch).
fn launchResBlock(
    fns: *const KernelFns,
    w_dev: DevicePtr,
    rb: ResBlockOffsets,
    buf_x: DevicePtr,
    buf_t1: DevicePtr,
    buf_t2: DevicePtr,
    h: u32,
    w: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const n_pix = h * w;
    // norm1 + SiLU(buf_x) -> buf_t1 -> conv1 -> buf_t2
    try launchRmsNormSilu(fns, w_dev + rb.norm1_g, buf_x, buf_t1, n_pix, rb.conv1.c_in, true, stream);
    try launchConv(fns, w_dev, rb.conv1, buf_t1, 0, buf_t2, h, w, h, w, 1, false, stream);
    // norm2 + SiLU(buf_t2) -> buf_t1
    try launchRmsNormSilu(fns, w_dev + rb.norm2_g, buf_t2, buf_t1, n_pix, rb.conv2.c_in, true, stream);

    if (rb.shortcut) |sc| {
        // shortcut(buf_x) -> buf_t2, then conv2(buf_t1) + buf_t2 -> buf_x!
        try launchConv(fns, w_dev, sc, buf_x, 0, buf_t2, h, w, h, w, 1, false, stream);
        try launchConv(fns, w_dev, rb.conv2, buf_t1, buf_t2, buf_x, h, w, h, w, 1, true, stream);
    } else {
        // conv2(buf_t1) + buf_x -> buf_t2, copy back -> buf_x
        try launchConv(fns, w_dev, rb.conv2, buf_t1, buf_x, buf_t2, h, w, h, w, 1, true, stream);
        const bytes = @as(usize, n_pix) * rb.conv2.c_out * @sizeOf(f32);
        try cuda.memory.copyDtoDAsync(buf_x, buf_t2, bytes, stream);
    }
}

/// Runs `WanVAE` middle `AttentionBlock` in-place on `buf_x` (`D = 1152` or `768`).
fn launchMidAttn(
    fns: *const KernelFns,
    w_dev: DevicePtr,
    attn: MidAttnOffsets,
    buf_x: DevicePtr,
    buf_t1: DevicePtr,
    buf_t2: DevicePtr,
    h: u32,
    w: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const n_pix = h * w;
    const d = attn.to_qkv.c_in;
    // RMSNorm (no SiLU) -> buf_t1 -> to_qkv -> buf_t2 -> 1-head attn -> buf_t1 -> proj + buf_x -> buf_t2 -> copy buf_x
    try launchRmsNormSilu(fns, w_dev + attn.norm_g, buf_x, buf_t1, n_pix, d, false, stream);
    try launchConv(fns, w_dev, attn.to_qkv, buf_t1, 0, buf_t2, h, w, h, w, 1, false, stream);
    try fns.launchVaeMidAttn(buf_t2, buf_t1, n_pix, d, stream);
    try launchConv(fns, w_dev, attn.proj, buf_t1, buf_x, buf_t2, h, w, h, w, 1, true, stream);
    const bytes = @as(usize, n_pix) * d * @sizeOf(f32);
    try cuda.memory.copyDtoDAsync(buf_x, buf_t2, bytes, stream);
}

fn launchUpsample2x(fns: *const KernelFns, x: DevicePtr, out: DevicePtr, h: u32, w: u32, c: u32, stream: ?cuda.Stream) cuda.Error!void {
    const total: u32 = (h * 2) * (w * 2) * c;
    try cuda.launch(fns.vae_upsample_2x, .{
        .grid = .{ .x = (total + 255) / 256 },
        .block = .{ .x = 256 },
        .stream = stream,
    }, .{ x, out, h, w, c });
}

fn launchDupUpAdd(fns: *const KernelFns, x: DevicePtr, out: DevicePtr, h: u32, w: u32, c_in: u32, c_out: u32, factor_t: u32, stream: ?cuda.Stream) cuda.Error!void {
    const total: u32 = (h * 2) * (w * 2) * c_out;
    try cuda.launch(fns.vae_dup_up_add, .{
        .grid = .{ .x = (total + 255) / 256 },
        .block = .{ .x = 256 },
        .stream = stream,
    }, .{ x, out, h, w, c_in, c_out, factor_t });
}

fn launchAvgDownAdd(fns: *const KernelFns, x: DevicePtr, out: DevicePtr, h: u32, w: u32, c_in: u32, c_out: u32, factor_t: u32, factor_s: u32, stream: ?cuda.Stream) cuda.Error!void {
    const total: u32 = (h / factor_s) * (w / factor_s) * c_out;
    try cuda.launch(fns.vae_avg_down_add, .{
        .grid = .{ .x = (total + 255) / 256 },
        .block = .{ .x = 256 },
        .stream = stream,
    }, .{ x, out, h, w, c_in, c_out, factor_t, factor_s });
}

// ============================================================================
// Packing plan builders & CPU Safetensors -> pinned buffer repacker
// ============================================================================

const PackBuilder = struct {
    sf: *const SafetensorsFile,
    gpa: Allocator,
    ops: std.ArrayList(PackOp) = .empty,
    cur: u64 = 0,
    part_base: u64 = 0,

    fn deinit(self: *PackBuilder) void {
        self.ops.deinit(self.gpa);
    }

    fn beginPart(self: *PackBuilder) void {
        self.cur = alignUp(self.cur, 256);
        self.part_base = self.cur;
    }

    fn endPart(self: *PackBuilder) WeightPart {
        self.cur = alignUp(self.cur, 256);
        return .{ .host_off = self.part_base, .len = self.cur - self.part_base };
    }

    fn addVecF32(self: *PackBuilder, name: []const u8, n_elems: u32) Error!u64 {
        const info = try self.sf.get(name);
        if (info.numel() < n_elems) return error.InvalidVaeShape;
        const dst = alignUp(self.cur, 256);
        self.cur = alignUp(dst + @as(u64, n_elems) * @sizeOf(f32), 256);
        try self.ops.append(self.gpa, .{ .vec_f32 = .{ .info = info, .dst_off = dst, .n_elems = n_elems } });
        return dst - self.part_base;
    }

    fn addConv(self: *PackBuilder, w_name: []const u8, b_name: []const u8, c_in: u32, c_out: u32, k_size: u32) Error!ConvOffsets {
        const w_info = try self.sf.get(w_name);
        const n_taps: u32 = k_size * k_size;
        if (w_info.numel() < @as(u64, c_out) * c_in * n_taps) return error.InvalidVaeShape;

        const c_in_pad: u64 = alignUp(c_in, 16);
        const w_bytes: u64 = @as(u64, c_out) * n_taps * c_in_pad * @sizeOf(u16);
        const w_dst = alignUp(self.cur, 256);
        self.cur = alignUp(w_dst + w_bytes, 256);
        try self.ops.append(self.gpa, .{ .conv_bf16 = .{
            .info = w_info,
            .dst_off = w_dst,
            .c_out = c_out,
            .c_in = c_in,
            .n_taps = n_taps,
        } });
        const b_rel = try self.addVecF32(b_name, c_out);
        return .{ .w = w_dst - self.part_base, .b = b_rel, .c_in = c_in, .c_out = c_out, .k_size = k_size };
    }

    fn addResBlock(self: *PackBuilder, prefix: []const u8, c_in: u32, c_out: u32) Error!ResBlockOffsets {
        var b0: [96]u8 = undefined;
        var b1: [96]u8 = undefined;
        const n1_name = std.mem.print(&b0, "{s}.residual.0.gamma", .{prefix}) catch return error.InvalidVaeShape;
        const norm1_g = try self.addVecF32(n1_name, c_in);
        const c1w = std.mem.print(&b0, "{s}.residual.2.weight", .{prefix}) catch return error.InvalidVaeShape;
        const c1b = std.mem.print(&b1, "{s}.residual.2.bias", .{prefix}) catch return error.InvalidVaeShape;
        const conv1 = try self.addConv(c1w, c1b, c_in, c_out, 3);
        const n2_name = std.mem.print(&b0, "{s}.residual.3.gamma", .{prefix}) catch return error.InvalidVaeShape;
        const norm2_g = try self.addVecF32(n2_name, c_out);
        const c2w = std.mem.print(&b0, "{s}.residual.6.weight", .{prefix}) catch return error.InvalidVaeShape;
        const c2b = std.mem.print(&b1, "{s}.residual.6.bias", .{prefix}) catch return error.InvalidVaeShape;
        const conv2 = try self.addConv(c2w, c2b, c_out, c_out, 3);
        const shortcut: ?ConvOffsets = if (c_in != c_out) blk: {
            const sw = std.mem.print(&b0, "{s}.shortcut.weight", .{prefix}) catch return error.InvalidVaeShape;
            const sb = std.mem.print(&b1, "{s}.shortcut.bias", .{prefix}) catch return error.InvalidVaeShape;
            break :blk try self.addConv(sw, sb, c_in, c_out, 1);
        } else null;
        return .{ .norm1_g = norm1_g, .conv1 = conv1, .norm2_g = norm2_g, .conv2 = conv2, .shortcut = shortcut };
    }

    fn addMidAttn(self: *PackBuilder, prefix: []const u8, dim: u32) Error!MidAttnOffsets {
        var b0: [96]u8 = undefined;
        var b1: [96]u8 = undefined;
        const ng = std.mem.print(&b0, "{s}.norm.gamma", .{prefix}) catch return error.InvalidVaeShape;
        const norm_g = try self.addVecF32(ng, dim);
        const qw = std.mem.print(&b0, "{s}.to_qkv.weight", .{prefix}) catch return error.InvalidVaeShape;
        const qb = std.mem.print(&b1, "{s}.to_qkv.bias", .{prefix}) catch return error.InvalidVaeShape;
        const to_qkv = try self.addConv(qw, qb, dim, dim * 3, 1);
        const pw = std.mem.print(&b0, "{s}.proj.weight", .{prefix}) catch return error.InvalidVaeShape;
        const pb = std.mem.print(&b1, "{s}.proj.bias", .{prefix}) catch return error.InvalidVaeShape;
        const proj = try self.addConv(pw, pb, dim, dim, 1);
        return .{ .norm_g = norm_g, .to_qkv = to_qkv, .proj = proj };
    }
};

fn buildDecoderLayout(gpa: Allocator, sf: *const SafetensorsFile, z_dim: u32, img_channels: u32) Error!DecoderLayout {
    var b: PackBuilder = .{ .sf = sf, .gpa = gpa };
    errdefer b.deinit();

    var parts: [7]WeightPart = undefined;
    b.beginPart();
    const conv2 = try b.addConv("conv2.weight", "conv2.bias", z_dim, z_dim, 1);
    const conv1 = try b.addConv("decoder.conv1.weight", "decoder.conv1.bias", z_dim, 1152, 3);
    const mid_res0 = try b.addResBlock("decoder.middle.0", 1152, 1152);
    const mid_attn = try b.addMidAttn("decoder.middle.1", 1152);
    const mid_res2 = try b.addResBlock("decoder.middle.2", 1152, 1152);
    parts[0] = b.endPart();

    const stage_specs = [_]struct { in_d: u32, out_d: u32, ft: u32, up: bool }{
        .{ .in_d = 1152, .out_d = 1152, .ft = 2, .up = true },
        .{ .in_d = 1152, .out_d = 1152, .ft = 2, .up = true },
        .{ .in_d = 1152, .out_d = 576, .ft = 2, .up = true },
        .{ .in_d = 576, .out_d = 288, .ft = 1, .up = true },
        .{ .in_d = 288, .out_d = 144, .ft = 1, .up = false },
    };
    var stages: [5]UpStageOffsets = undefined;
    var pbuf0: [96]u8 = undefined;
    var pbuf1: [96]u8 = undefined;
    for (stage_specs, 0..) |sp, si| {
        b.beginPart();
        var res: [3]ResBlockOffsets = undefined;
        var cur_c = sp.in_d;
        for (0..3) |ri| {
            const pfx = std.mem.print(&pbuf0, "decoder.upsamples.{d}.upsamples.{d}", .{ si, ri }) catch return error.InvalidVaeShape;
            res[ri] = try b.addResBlock(pfx, cur_c, sp.out_d);
            cur_c = sp.out_d;
        }
        const resample: ?ConvOffsets = if (sp.up) blk: {
            const rw = std.mem.print(&pbuf0, "decoder.upsamples.{d}.upsamples.3.resample.1.weight", .{si}) catch return error.InvalidVaeShape;
            const rb = std.mem.print(&pbuf1, "decoder.upsamples.{d}.upsamples.3.resample.1.bias", .{si}) catch return error.InvalidVaeShape;
            break :blk try b.addConv(rw, rb, sp.out_d, sp.out_d, 3);
        } else null;
        stages[si] = .{ .in_dim = sp.in_d, .out_dim = sp.out_d, .factor_t = sp.ft, .res = res, .resample = resample };
        parts[si + 1] = b.endPart();
    }

    b.beginPart();
    const head_norm_g = try b.addVecF32("decoder.head.0.gamma", 144);
    const head_conv = try b.addConv("decoder.head.2.weight", "decoder.head.2.bias", 144, img_channels, 3);
    parts[6] = b.endPart();

    var max_part: u64 = 0;
    for (parts) |p| max_part = @max(max_part, p.len);

    return .{
        .conv2 = conv2,
        .conv1 = conv1,
        .mid_res0 = mid_res0,
        .mid_attn = mid_attn,
        .mid_res2 = mid_res2,
        .stages = stages,
        .head_norm_g = head_norm_g,
        .head_conv = head_conv,
        .parts = parts,
        .max_part_bytes = max_part,
        .total_bytes = b.cur,
        .ops = try b.ops.toOwnedSlice(gpa),
    };
}

fn buildEncoderLayout(gpa: Allocator, sf: *const SafetensorsFile, z_dim: u32, img_channels: u32) Error!EncoderLayout {
    var b: PackBuilder = .{ .sf = sf, .gpa = gpa };
    errdefer b.deinit();

    var parts: [6]WeightPart = undefined;
    b.beginPart();
    const conv1 = try b.addConv("encoder.conv1.weight", "encoder.conv1.bias", img_channels, 96, 3);

    const stage_specs = [_]struct { in_d: u32, out_d: u32, ft: u32, fs: u32 }{
        .{ .in_d = 96, .out_d = 96, .ft = 1, .fs = 2 },
        .{ .in_d = 96, .out_d = 192, .ft = 2, .fs = 2 },
        .{ .in_d = 192, .out_d = 384, .ft = 2, .fs = 2 },
        .{ .in_d = 384, .out_d = 768, .ft = 2, .fs = 2 },
        .{ .in_d = 768, .out_d = 768, .ft = 1, .fs = 1 },
    };
    var stages: [5]DownStageOffsets = undefined;
    var pbuf0: [96]u8 = undefined;
    var pbuf1: [96]u8 = undefined;
    for (stage_specs, 0..) |sp, si| {
        if (si > 0) b.beginPart();
        var res: [2]ResBlockOffsets = undefined;
        var cur_c = sp.in_d;
        for (0..2) |ri| {
            const pfx = std.mem.print(&pbuf0, "encoder.downsamples.{d}.downsamples.{d}", .{ si, ri }) catch return error.InvalidVaeShape;
            res[ri] = try b.addResBlock(pfx, cur_c, sp.out_d);
            cur_c = sp.out_d;
        }
        const resample: ?ConvOffsets = if (sp.fs == 2) blk: {
            const rw = std.mem.print(&pbuf0, "encoder.downsamples.{d}.downsamples.2.resample.1.weight", .{si}) catch return error.InvalidVaeShape;
            const rb = std.mem.print(&pbuf1, "encoder.downsamples.{d}.downsamples.2.resample.1.bias", .{si}) catch return error.InvalidVaeShape;
            break :blk try b.addConv(rw, rb, sp.out_d, sp.out_d, 3);
        } else null;
        stages[si] = .{ .in_dim = sp.in_d, .out_dim = sp.out_d, .factor_t = sp.ft, .factor_s = sp.fs, .res = res, .resample = resample };
        parts[si] = b.endPart();
    }

    b.beginPart();
    const mid_res0 = try b.addResBlock("encoder.middle.0", 768, 768);
    const mid_attn = try b.addMidAttn("encoder.middle.1", 768);
    const mid_res2 = try b.addResBlock("encoder.middle.2", 768, 768);
    const head_norm_g = try b.addVecF32("encoder.head.0.gamma", 768);
    const head_conv = try b.addConv("encoder.head.2.weight", "encoder.head.2.bias", 768, z_dim * 2, 3);
    // Only pack first `z_dim` (64) output rows of `conv1` (the posterior mean `mu`).
    const post_conv1_mu = try b.addConv("conv1.weight", "conv1.bias", z_dim * 2, z_dim, 1);
    parts[5] = b.endPart();

    var max_part: u64 = 0;
    for (parts) |p| max_part = @max(max_part, p.len);

    return .{
        .conv1 = conv1,
        .stages = stages,
        .mid_res0 = mid_res0,
        .mid_attn = mid_attn,
        .mid_res2 = mid_res2,
        .head_norm_g = head_norm_g,
        .head_conv = head_conv,
        .post_conv1_mu = post_conv1_mu,
        .parts = parts,
        .max_part_bytes = max_part,
        .total_bytes = b.cur,
        .ops = try b.ops.toOwnedSlice(gpa),
    };
}

fn populatePackBuffer(
    sf: *const SafetensorsFile,
    gpa: Allocator,
    io: std.Io,
    ops: []const PackOp,
    dst: []u8,
) Error!void {
    const file = std.Io.Dir.cwd().openFile(io, sf.path, .{ .mode = .read_only }) catch return error.OpenFailed;
    defer file.close(io);

    var max_src: u64 = 0;
    for (ops) |op| {
        const b = switch (op) {
            .vec_f32 => |v| v.info.byte_len,
            .conv_bf16 => |c| c.info.byte_len,
        };
        if (b > max_src) max_src = b;
    }
    const stage = try gpa.alloc(u8, @intCast(max_src));
    defer gpa.free(stage);

    for (ops) |op| {
        switch (op) {
            .vec_f32 => |v| {
                const raw = stage[0..@intCast(v.info.byte_len)];
                try sf.readTensorInto(io, file, v.info, raw);
                const d0: usize = @intCast(v.dst_off);
                const out: []f32 = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(dst[d0 .. d0 + @as(usize, v.n_elems) * 4])));
                try convertPrefixToF32(v.info.dtype, raw, out);
            },
            .conv_bf16 => |c| {
                const raw = stage[0..@intCast(c.info.byte_len)];
                try sf.readTensorInto(io, file, c.info, raw);
                const c_in_pad: usize = @intCast(alignUp(c.c_in, 16));
                const d0: usize = @intCast(c.dst_off);
                const out_len: usize = @as(usize, c.c_out) * c.n_taps * c_in_pad;
                const out_u16: []u16 = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(dst[d0 .. d0 + out_len * 2])));
                root.packConvWeightsBf16(raw, c.info.dtype, c.c_out, c.c_in, c.n_taps, out_u16, false);
            },
        }
    }
}

fn convertPrefixToF32(dtype: weights.safetensors.DType, raw: []const u8, out: []f32) error{InvalidVaeShape}!void {
    // Prefix-slice `raw` to `out.len`: encoder `conv1.bias` stores `[2 * z_dim]`
    // (`mu` + `logvar`), while `buildEncoderLayout` packs only the first `z_dim` (`mu`).
    const need_bytes = out.len * dtype.elemBytes();
    if (raw.len < need_bytes) return error.InvalidVaeShape;
    weights.safetensors_loader.convertBytesToF32(dtype, raw[0..need_bytes], out) catch return error.InvalidVaeShape;
}

test "convertPrefixToF32 unpacks mu prefix from 2*z_dim encoder conv1.bias" {
    const testing = std.testing;
    // Simulate BF16 `conv1.bias` with 128 elems (64 `mu` + 64 `logvar`), packing only first 64.
    var raw: [128 * 2]u8 = undefined;
    for (0..128) |i| {
        const val: f32 = @floatFromInt(i);
        const bf16: u16 = @truncate(@as(u32, @bitCast(val)) >> 16);
        std.mem.writeInt(u16, raw[i * 2 ..][0..2], bf16, .little);
    }
    var out: [64]f32 = undefined;
    try convertPrefixToF32(.bf16, &raw, &out);
    for (0..64) |i| {
        try testing.expectApproxEqAbs(@as(f32, @floatFromInt(i)), out[i], 1e-2);
    }
    try testing.expectError(error.InvalidVaeShape, convertPrefixToF32(.bf16, raw[0..64], &out));
}
