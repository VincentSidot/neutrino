//! Ephemeral pure-Zig GPU `Flux.2` / `Ideogram 4.6` 32-channel `AutoencoderKL` VAE (`#83` Lot 5b, `#179`).
//!
//! Holds **0 MiB VRAM at rest**: `open()` parses the Safetensors header and reads
//! only the 1 KiB `bn.running_mean` / `bn.running_var` buffers. Decoder (`~100 MiB`
//! packed BF16) and encoder (`~68 MiB` packed BF16) are lazily packed into pinned
//! host mirrors on first use, streamed stage-by-stage over an async double-buffered
//! copy stream (`<= 96 MiB` resident weights), executed across bounded overlapping
//! 2D tiles with smooth cosine feather blending (`<= 1.35 GiB` peak VRAM at any
//! resolution from `256x256` to `2752x1536`+), and immediately freed before returning.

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
const KernelFns = root.KernelFns;
const WeightPart = vae_tile.WeightPart;
const StageWeightStreamer = vae_tile.StageWeightStreamer;
const alignUp = root.alignUp;

/// Hard card-wide VRAM ceiling (`22 GiB`) matching `AGENTS.md`.
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;
/// Batch-norm epsilon matching `comfy/ldm/models/autoencoder.py` (`self.bn_eps = 1e-4`).
pub const bn_eps: f32 = 1e-4;
/// Maximum 2D tile dimension in `16 px` latent cells (`40 * 16 = 640 px`, peak `400 MiB` per scratch buffer).
pub const max_tile_lat: u32 = 40;
/// Spatial overlap between adjacent 2D tiles in `16 px` latent cells (`8 * 16 = 128 px` cosine feather).
pub const tile_overlap_lat: u32 = 8;
/// Conservative upper bound on a single packed decoder stage part before lazy pack (`~44 MiB` actual).
const dec_max_part_cap_bytes: u64 = 56 * 1024 * 1024;
/// Conservative upper bound on a single packed encoder stage part before lazy pack (`~32 MiB` actual).
const enc_max_part_cap_bytes: u64 = 40 * 1024 * 1024;
/// Per-image sink callback invoked as each image finishes VAE decoding (`#179`).
pub const DecodedImageSink = struct {
    ctx: *anyopaque,
    onImageFn: *const fn (ctx: *anyopaque, idx: usize, rgb_01: []const f32) anyerror!void,
};

/// Errors returned by `Flux2Vae`.
pub const Error = error{
    InvalidVaeShape,
    VramLimitExceeded,
    Cancelled,
    OutOfMemory,
} || cuda.Error || weights.safetensors.Error;

const gn_batch_slots: usize = 32;
const gn_stats_arena_bytes: u64 = gn_batch_slots * 256;

const GnGlobalStats = struct {
    sum: [gn_batch_slots][32]f64 = @splat(@splat(0.0)),
    sq: [gn_batch_slots][32]f64 = @splat(@splat(0.0)),
    n_elems: [gn_batch_slots]f64 = @splat(0.0),
    count: usize = 0,

    fn addTile(self: *GnGlobalStats, raw: *const [gn_batch_slots][64]f32, n_pix: *const [gn_batch_slots]u32, c_tot: *const [gn_batch_slots]u32, n_used: usize) void {
        self.count = @max(self.count, n_used);
        for (0..n_used) |k| {
            const g_elems: f64 = @floatFromInt(@as(u64, n_pix[k]) * (c_tot[k] >> 5));
            self.n_elems[k] += g_elems;
            for (0..32) |g| {
                self.sum[k][g] += raw[k][g * 2 + 0];
                self.sq[k][g] += raw[k][g * 2 + 1];
            }
        }
    }

    /// Pre-scales global `(sum, sq)` for a Pass-2 tile of base dimensions `(th0, tw0)` starting at `up[0].upsample` (or `mid` if `!whole_mid`).
    fn fillForTile(self: *const GnGlobalStats, th0: u32, tw0: u32, whole_mid: bool, out: *[gn_batch_slots][64]f32) void {
        var idx: usize = 0;
        if (!whole_mid) {
            // mid_res0 (2) + mid_attn (1) + mid_res1 (2) + up[0] (6) = 11 layers at (th0, tw0, 512)
            fillScaleSlots(self, &idx, 11, th0 * tw0, 512, out);
        }
        // up[1] (6 layers at 2*th0 x 2*tw0, 512 ch)
        fillScaleSlots(self, &idx, 6, (th0 * 2) * (tw0 * 2), 512, out);
        // up[2] (1st GN is 512 ch, remaining 5 GNs are 256 ch at 4*th0 x 4*tw0)
        fillScaleSlots(self, &idx, 1, (th0 * 4) * (tw0 * 4), 512, out);
        fillScaleSlots(self, &idx, 5, (th0 * 4) * (tw0 * 4), 256, out);
        // up[3] (1st GN is 256 ch, remaining 5 GNs are 128 ch at 8*th0 x 8*tw0)
        fillScaleSlots(self, &idx, 1, (th0 * 8) * (tw0 * 8), 256, out);
        fillScaleSlots(self, &idx, 5, (th0 * 8) * (tw0 * 8), 128, out);
        // norm_out (1 layer at 8*th0 x 8*tw0, 128 ch)
        fillScaleSlots(self, &idx, 1, (th0 * 8) * (tw0 * 8), 128, out);
    }

    fn fillScaleSlots(self: *const GnGlobalStats, idx: *usize, n_slots: usize, n_pix: u32, c_tot: u32, out: *[gn_batch_slots][64]f32) void {
        const tile_g_elems: f64 = @floatFromInt(@as(u64, n_pix) * (c_tot >> 5));
        for (0..n_slots) |_| {
            const k = idx.*;
            idx.* += 1;
            const ratio: f64 = if (self.n_elems[k] > 0.0) tile_g_elems / self.n_elems[k] else 1.0;
            for (0..32) |g| {
                out[k][g * 2 + 0] = @floatCast(self.sum[k][g] * ratio);
                out[k][g * 2 + 1] = @floatCast(self.sq[k][g] * ratio);
            }
        }
    }
};

const GnTape = struct {
    mode: enum { normal, collect, apply } = .normal,
    base_dev: DevicePtr,
    cursor: usize = 0,
    n_pix: [gn_batch_slots]u32 = @splat(0),
    c_tot: [gn_batch_slots]u32 = @splat(0),

    fn nextSlot(self: *GnTape, n_pix: u32, c_tot: u32) DevicePtr {
        if (self.mode == .normal) return self.base_dev;
        const k = self.cursor;
        self.cursor += 1;
        self.n_pix[k] = n_pix;
        self.c_tot[k] = c_tot;
        return self.base_dev + @as(u64, k) * 256;
    }
};

const ConvOffsets = root.ConvOffsets;

const GnOffsets = struct {
    w: u64,
    b: u64,
};

const ResBlockOffsets = struct {
    norm1: GnOffsets,
    conv1: ConvOffsets,
    norm2: GnOffsets,
    conv2: ConvOffsets,
    shortcut: ?ConvOffsets,
};

const MidAttnOffsets = struct {
    norm: GnOffsets,
    qkv: ConvOffsets,
    out: ConvOffsets,
};

const UpBlockOffsets = struct {
    c_in: u32,
    c_out: u32,
    res: [3]ResBlockOffsets,
    upsample: ?ConvOffsets,
};

const DownBlockOffsets = struct {
    c_in: u32,
    c_out: u32,
    res: [2]ResBlockOffsets,
    downsample: ?ConvOffsets,
};

const DecoderLayout = struct {
    /// 6 contiguous streamed weight parts: `0=mid`, `1..4=up[0..3]`, `5=head`.
    parts: [6]WeightPart,
    max_part_bytes: u64,
    post_quant_conv: ConvOffsets,
    conv_in: ConvOffsets,
    mid_res0: ResBlockOffsets,
    mid_attn: MidAttnOffsets,
    mid_res1: ResBlockOffsets,
    up: [4]UpBlockOffsets,
    norm_out: GnOffsets,
    conv_out: ConvOffsets,
    total_bytes: u64,
};

const EncoderLayout = struct {
    /// 6 contiguous streamed weight parts: `0=conv_in+down[0]`, `1..3=down[1..3]`, `4=mid`, `5=head`.
    parts: [6]WeightPart,
    max_part_bytes: u64,
    conv_in: ConvOffsets,
    down: [4]DownBlockOffsets,
    mid_res0: ResBlockOffsets,
    mid_attn: MidAttnOffsets,
    mid_res1: ResBlockOffsets,
    norm_out: GnOffsets,
    conv_out: ConvOffsets,
    quant_conv: ConvOffsets,
    total_bytes: u64,
};

/// Ephemeral `Flux.2` / `Ideogram 4.6` 32-channel VAE (`16x` effective scale via `2x2` patchify + BN).
pub const Flux2Vae = struct {
    sf: SafetensorsFile,
    bn_mean: [128]f32,
    bn_std: [128]f32,
    dec_host: ?[]align(4096) u8 = null,
    dec_layout: ?DecoderLayout = null,
    enc_host: ?[]align(4096) u8 = null,
    enc_layout: ?EncoderLayout = null,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,
    /// Max 2D tile dimension in latent cells (`40` = `640 px` default -> `<= 1.35 GiB` peak VRAM, `#179`).
    tile_lat_limit: u32 = max_tile_lat,

    /// Parse Safetensors header and read `bn.running_mean` / `bn.running_var` (`0 MiB` VRAM).
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) Error!Flux2Vae {
        var sf = try SafetensorsFile.open(gpa, io, path);
        errdefer sf.deinit();

        const mean_vec = try sf.readTensorF32(gpa, io, "bn.running_mean");
        defer gpa.free(mean_vec);
        const var_vec = try sf.readTensorF32(gpa, io, "bn.running_var");
        defer gpa.free(var_vec);
        if (mean_vec.len != 128 or var_vec.len != 128) return error.InvalidVaeShape;

        var bn_mean: [128]f32 = undefined;
        var bn_std: [128]f32 = undefined;
        for (0..128) |i| {
            bn_mean[i] = mean_vec[i];
            bn_std[i] = @sqrt(@max(var_vec[i], 0.0) + bn_eps);
        }

        return .{
            .sf = sf,
            .bn_mean = bn_mean,
            .bn_std = bn_std,
        };
    }

    /// Release Safetensors header and any lazily packed pinned host mirrors.
    pub fn deinit(self: *Flux2Vae) void {
        if (self.dec_host) |buf| {
            cuda.memory.freeHost(buf) catch |err| log.warn("flux2_vae dec_host free failed: {t}", .{err});
        }
        if (self.enc_host) |buf| {
            cuda.memory.freeHost(buf) catch |err| log.warn("flux2_vae enc_host free failed: {t}", .{err});
        }
        self.sf.deinit();
        self.* = undefined;
    }

    /// Estimate total ephemeral VRAM required to decode a `(h_lat * 16) x (w_lat * 16)` image
    /// via stage-streamed, 2D overlapping tiled decoding (`<= 1.35 GiB` at any resolution, `#179`).
    pub fn estimateDecodeVramBytes(self: *const Flux2Vae, h_lat: u32, w_lat: u32) u64 {
        const limit: u32 = @max(@as(u32, 4), self.tile_lat_limit);
        const tile_h_lat: u32 = @min(h_lat, limit);
        const tile_w_lat: u32 = @min(w_lat, limit);
        const tile_h_img: u64 = @as(u64, tile_h_lat) * 16;
        const tile_w_img: u64 = @as(u64, tile_w_lat) * 16;
        const tile_elems: u64 = @max(tile_h_img * tile_w_img * 256, @as(u64, tile_h_lat) * 2 * (@as(u64, tile_w_lat) * 2) * 1536);
        const full_mid_elems: u64 = @as(u64, h_lat) * 2 * (@as(u64, w_lat) * 2) * 1536;
        const max_buf_elems: u64 = @as(u64, limit * 16) * (limit * 16) * 256;
        // Run mid_block whole when its QKV scratch fits inside the bounded tile buffer (`<= 400 MiB`, covers up to 2752x1536).
        const buf_elems: u64 = if (full_mid_elems <= max_buf_elems) @max(tile_elems, full_mid_elems) else tile_elems;
        const buf_bytes: u64 = alignUp(buf_elems * @sizeOf(f32), 256);
        const slot_bytes: u64 = alignUp(if (self.dec_layout) |l| l.max_part_bytes else dec_max_part_cap_bytes, 256);
        return 2 * slot_bytes + 3 * buf_bytes + gn_stats_arena_bytes;
    }

    /// Estimate total ephemeral VRAM required to encode a `h_img x w_img` image
    /// via stage-streamed, 2D overlapping tiled encoding (`<= 0.70 GiB` at any resolution, `#179`).
    pub fn estimateEncodeVramBytes(self: *const Flux2Vae, h_img: u32, w_img: u32) u64 {
        const tile_h_lat: u32 = @min(h_img / 16, @as(u32, max_tile_lat));
        const tile_w_lat: u32 = @min(w_img / 16, @as(u32, max_tile_lat));
        const tile_h_img: u64 = @as(u64, tile_h_lat) * 16;
        const tile_w_img: u64 = @as(u64, tile_w_lat) * 16;
        const buf_elems: u64 = @max(tile_h_img * tile_w_img * 128, @as(u64, tile_h_lat) * 2 * (@as(u64, tile_w_lat) * 2) * 1536);
        const buf_bytes: u64 = alignUp(buf_elems * @sizeOf(f32), 256);
        const slot_bytes: u64 = alignUp(if (self.enc_layout) |l| l.max_part_bytes else enc_max_part_cap_bytes, 256);
        return 2 * slot_bytes + 3 * buf_bytes + 256;
    }

    /// Ephemerally decode Flux.2 BN-normalized latent `z_nchw` (`[128, h_lat, w_lat]`, row-major)
    /// into RGB f32 `[h_lat*16, w_lat*16, 3]` clamped to `[0, 1]`. Leaves **0 MiB** GPU VRAM allocated.
    pub fn decode(
        self: *Flux2Vae,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        z_nchw: []const f32,
        h_lat: u32,
        w_lat: u32,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        const batch = [_][]const f32{z_nchw};
        const outs = try self.decodeBatch(gpa, io, fns, &batch, h_lat, w_lat, stream);
        defer gpa.free(outs);
        return outs[0];
    }

    /// Ephemerally decode a batch of Flux.2 BN-normalized latents (`[128, h_lat, w_lat]` each)
    /// with stage-streamed weights and bounded overlapping 2D tiles (`<= 1.35 GiB` VRAM, `#179`).
    pub fn decodeBatch(
        self: *Flux2Vae,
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

    /// Number of 2D tiles used when encoding an `h_img x w_img` image (`#209`).
    pub fn countEncodeTiles(h_img: u32, w_img: u32) u32 {
        const h_lat: u32 = @max(@as(u32, 1), h_img / 16);
        const w_lat: u32 = @max(@as(u32, 1), w_img / 16);
        const stride: u32 = max_tile_lat - tile_overlap_lat;
        const ny: u32 = if (h_lat <= max_tile_lat) 1 else 1 + (h_lat - max_tile_lat + stride - 1) / stride;
        const nx: u32 = if (w_lat <= max_tile_lat) 1 else 1 + (w_lat - max_tile_lat + stride - 1) / stride;
        return ny * nx;
    }

    /// Same as `decodeBatch`, optionally invoking `sink` as each image finishes decoding (`#179`).
    pub fn decodeBatchWithSink(
        self: *Flux2Vae,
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
        self: *Flux2Vae,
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
        if (latents.len == 0 or h_lat == 0 or w_lat == 0) return error.InvalidVaeShape;
        const n_lat_pix: usize = @as(usize, h_lat) * w_lat;
        for (latents) |z_nchw| {
            if (z_nchw.len != n_lat_pix * 128) return error.InvalidVaeShape;
        }
        try events.checkCancel(cancel_flag);

        const limit = @max(@as(u32, 4), self.tile_lat_limit);
        const tiles = try vae_tile.buildTiles2D(gpa, h_lat, w_lat, limit, tile_overlap_lat);
        defer gpa.free(tiles);
        const stats_tiles = if (tiles.len > 1)
            try vae_tile.buildTiles2D(gpa, h_lat, w_lat, limit, 0)
        else
            &[_]vae_tile.Tile2D{};
        defer if (stats_tiles.len > 0) gpa.free(stats_tiles);

        const dec_unit: events.Unit = if (tiles.len > 1) .tiles else .blocks;
        const dec_total: u32 = if (tiles.len > 1) @intCast(stats_tiles.len + tiles.len) else 6;
        const n_imgs: u32 = @intCast(latents.len);
        if (observer) |obs| {
            obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .done = 0, .total = dec_total, .unit = dec_unit, .image = 0, .images = n_imgs });
        }

        try self.ensureDecoderPacked(gpa, io);
        const layout = self.dec_layout.?;
        const host_blob = self.dec_host.?;

        const h0: u32 = h_lat * 2;
        const w0: u32 = w_lat * 2;
        const h_img: u32 = h_lat * 16;
        const w_img: u32 = w_lat * 16;
        const n_img_pix: usize = @as(usize, h_img) * w_img;

        var max_th_lat: u32 = 0;
        var max_tw_lat: u32 = 0;
        for (tiles) |t| {
            max_th_lat = @max(max_th_lat, t.lh());
            max_tw_lat = @max(max_tw_lat, t.lw());
        }
        const tile_elems: u64 = @max(
            @as(u64, max_th_lat * 16) * (max_tw_lat * 16) * 256,
            @as(u64, max_th_lat * 2) * (max_tw_lat * 2) * 1536,
        );
        const full_mid_elems: u64 = @as(u64, h0) * w0 * 1536;
        const max_buf_elems: u64 = @as(u64, limit * 16) * (limit * 16) * 256;
        const whole_mid = tiles.len == 1 or full_mid_elems <= max_buf_elems;
        const buf_elems: u64 = if (whole_mid) @max(tile_elems, full_mid_elems) else tile_elems;
        const buf_bytes: u64 = alignUp(buf_elems * @sizeOf(f32), 256);
        const slot_bytes: u64 = alignUp(layout.max_part_bytes, 256);
        const stats_bytes: u64 = gn_stats_arena_bytes;
        const total_vram: u64 = 2 * slot_bytes + 3 * buf_bytes + stats_bytes;
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, total_vram);

        const arena = try cuda.memory.alloc(total_vram);
        defer cuda.memory.free(arena) catch |err| log.warn("flux2_vae dec arena free failed: {t}", .{err});

        const w_slot0 = arena;
        const w_slot1 = w_slot0 + slot_bytes;
        const a_base = w_slot1 + slot_bytes;
        const b_base = a_base + buf_bytes;
        const c_dev = b_base + buf_bytes;
        const gn_stats = c_dev + buf_bytes;

        var streamer = try StageWeightStreamer.init(w_slot0, w_slot1, stream);
        defer streamer.deinit();
        const cs = streamer.comp_stream;

        const z_unpatched = try gpa.alloc(f32, @as(usize, h0) * w0 * 32);
        defer gpa.free(z_unpatched);
        const mid_host: []f32 = if (whole_mid and tiles.len > 1)
            try gpa.alloc(f32, @as(usize, h0) * w0 * 512)
        else
            &.{};
        defer if (mid_host.len > 0) gpa.free(mid_host);

        const tile_in_ch: usize = if (whole_mid and tiles.len > 1) 512 else 32;
        const tile_in_host: []f32 = if (tiles.len > 1)
            try gpa.alloc(f32, @as(usize, max_th_lat * 2) * (max_tw_lat * 2) * tile_in_ch)
        else
            &.{};
        defer if (tile_in_host.len > 0) gpa.free(tile_in_host);
        const tile_rgb_host: []f32 = if (tiles.len > 1)
            try gpa.alloc(f32, @as(usize, max_th_lat * 16) * (max_tw_lat * 16) * 3)
        else
            &.{};
        defer if (tile_rgb_host.len > 0) gpa.free(tile_rgb_host);
        const wsum: []f32 = if (tiles.len > 1) try gpa.alloc(f32, n_img_pix) else &.{};
        defer if (wsum.len > 0) gpa.free(wsum);

        const outs = try gpa.alloc([]f32, latents.len);
        var completed: usize = 0;
        errdefer {
            for (outs[0..completed]) |o| gpa.free(o);
            gpa.free(outs);
        }

        const feather_px: u32 = tile_overlap_lat * 16;

        for (latents, 0..) |z_nchw, idx| {
            try events.checkCancel(cancel_flag);
            const img_u32: u32 = @intCast(idx);
            if (observer) |obs| {
                if (idx > 0) {
                    obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .done = 0, .total = dec_total, .unit = dec_unit, .image = img_u32, .images = n_imgs });
                }
            }
            // 1. CPU un-BN + 2x2 unpatchify: `[128, h_lat, w_lat]` -> `[h_lat*2, w_lat*2, 32]` NHWC.
            for (0..32) |c| {
                for (0..2) |pi| {
                    for (0..2) |pj| {
                        const ch128 = (c * 2 + pi) * 2 + pj;
                        const s = self.bn_std[ch128];
                        const m = self.bn_mean[ch128];
                        const src_plane = z_nchw[ch128 * n_lat_pix ..][0..n_lat_pix];
                        for (0..h_lat) |i| {
                            const oy = i * 2 + pi;
                            for (0..w_lat) |j| {
                                const ox = j * 2 + pj;
                                const dst_off = (oy * w0 + ox) * 32 + c;
                                z_unpatched[dst_off] = src_plane[i * w_lat + j] * s + m;
                            }
                        }
                    }
                }
            }

            const rgb_out = try gpa.alloc(f32, n_img_pix * 3);
            errdefer gpa.free(rgb_out);

            if (tiles.len == 1) {
                var blk_fences = try events.EventFenceTracker(6).init(6, observer, cancel_flag, .decode, .vae, .blocks, 0, 6, img_u32, n_imgs);
                defer blk_fences.deinit();
                var a_dev = a_base;
                var b_dev = b_base;
                var gn_tape: GnTape = .{ .base_dev = gn_stats };
                try cuda.memory.copyHtoDAsync(a_dev, std.mem.sliceAsBytes(z_unpatched), cs);
                var cur_h: u32 = h0;
                var cur_w: u32 = w0;

                var slot = try streamer.prefetch(host_blob, layout.parts[0]);
                var next_slot = try streamer.prefetch(host_blob, layout.parts[1]);
                try runDecMid(&streamer, slot, fns, &a_dev, &b_dev, c_dev, &gn_tape, layout, cur_h, cur_w, cs);
                try blk_fences.recordAndPoll(0, cs);
                slot = next_slot;
                // up[0] resblocks (part 1)
                next_slot = try streamer.prefetch(host_blob, layout.parts[2]);
                try runDecUpResOnly(&streamer, slot, fns, &a_dev, &b_dev, c_dev, &gn_tape, layout.up[0], cur_h, cur_w, cs);
                try blk_fences.recordAndPoll(1, cs);
                slot = next_slot;
                // up[0].upsample + up[1] (part 2), up[2] (part 3), up[3] (part 4)
                for (1..4) |s_idx| {
                    next_slot = try streamer.prefetch(host_blob, layout.parts[s_idx + 2]);
                    try runDecUp(&streamer, slot, fns, &a_dev, &b_dev, c_dev, &gn_tape, if (s_idx == 1) layout.up[0].upsample else null, layout.up[s_idx], &cur_h, &cur_w, cs);
                    try blk_fences.recordAndPoll(1 + s_idx, cs);
                    slot = next_slot;
                }
                try runDecHead(&streamer, slot, fns, &a_dev, &b_dev, &gn_tape, layout, cur_h, cur_w, true, cs);
                try blk_fences.recordAndPoll(5, cs);
                try blk_fences.waitAndReport(io, cs);
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(rgb_out), a_dev);
            } else {
                @memset(rgb_out, 0.0);
                @memset(wsum, 0.0);

                if (whole_mid) {
                    // Run global `mid_block` + `up[0]` ResBlocks ONCE whole at `[h0, w0]` (`<= 128 MiB` at 2K)!
                    var a_dev = a_base;
                    var b_dev = b_base;
                    var gn_normal: GnTape = .{ .base_dev = gn_stats };
                    try cuda.memory.copyHtoDAsync(a_dev, std.mem.sliceAsBytes(z_unpatched), cs);
                    const slot0 = try streamer.prefetch(host_blob, layout.parts[0]);
                    const slot1 = try streamer.prefetch(host_blob, layout.parts[1]);
                    try runDecMid(&streamer, slot0, fns, &a_dev, &b_dev, c_dev, &gn_normal, layout, h0, w0, cs);
                    try runDecUpResOnly(&streamer, slot1, fns, &a_dev, &b_dev, c_dev, &gn_normal, layout.up[0], h0, w0, cs);
                    try cs.synchronize();
                    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(mid_host), a_dev);
                }

                // Pass 1 (non-overlapping tiles, 1.0x pixels): collect exact global GroupNorm32 stats (`#179`).
                var global_gn: GnGlobalStats = .{};
                var raw_gn_host: [gn_batch_slots][64]f32 = undefined;
                for (stats_tiles, 0..) |tile, si| {
                    try events.checkCancel(cancel_flag);
                    const th0: u32 = tile.lh() * 2;
                    const tw0: u32 = tile.lw() * 2;
                    try uploadTileInput(tile, w0, tile_in_ch, if (whole_mid) mid_host else z_unpatched, tile_in_host, a_base, cs);

                    var a_dev = a_base;
                    var b_dev = b_base;
                    var cur_h: u32 = th0;
                    var cur_w: u32 = tw0;
                    var tape: GnTape = .{ .mode = .collect, .base_dev = gn_stats };

                    try runTiledDecoderStages(&streamer, host_blob, layout, fns, &a_dev, &b_dev, c_dev, &tape, whole_mid, &cur_h, &cur_w, false, cs);
                    try cs.synchronize();
                    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(raw_gn_host[0..tape.cursor]), gn_stats);
                    global_gn.addTile(&raw_gn_host, &tape.n_pix, &tape.c_tot, tape.cursor);
                    if (observer) |obs| {
                        obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .done = @intCast(si + 1), .total = dec_total, .unit = .tiles, .image = img_u32, .images = n_imgs });
                    }
                }

                // Pass 2 (overlapping cosine-feathered tiles): apply global GroupNorm32 stats (zero stats kernel!).
                for (tiles, 0..) |tile, ti| {
                    try events.checkCancel(cancel_flag);
                    const th0: u32 = tile.lh() * 2;
                    const tw0: u32 = tile.lw() * 2;
                    global_gn.fillForTile(th0, tw0, whole_mid, &raw_gn_host);
                    try cuda.memory.copyHtoDAsync(gn_stats, std.mem.sliceAsBytes(raw_gn_host[0..global_gn.count]), cs);
                    try uploadTileInput(tile, w0, tile_in_ch, if (whole_mid) mid_host else z_unpatched, tile_in_host, a_base, cs);

                    var a_dev = a_base;
                    var b_dev = b_base;
                    var cur_h: u32 = th0;
                    var cur_w: u32 = tw0;
                    var tape: GnTape = .{ .mode = .apply, .base_dev = gn_stats };

                    try runTiledDecoderStages(&streamer, host_blob, layout, fns, &a_dev, &b_dev, c_dev, &tape, whole_mid, &cur_h, &cur_w, true, cs);
                    try cs.synchronize();

                    const n_tile_rgb: usize = @as(usize, cur_h) * cur_w * 3;
                    const tile_rgb = tile_rgb_host[0..n_tile_rgb];
                    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(tile_rgb), a_dev);
                    vae_tile.accumulateTileNhwc(rgb_out, wsum, w_img, tile_rgb, tile, 16, feather_px, 3);
                    if (observer) |obs| {
                        obs.emitStageProgress(.{ .stage = .decode, .part = .vae, .done = @intCast(stats_tiles.len + ti + 1), .total = dec_total, .unit = .tiles, .image = img_u32, .images = n_imgs });
                    }
                }
                vae_tile.normalizeAccumNhwc(rgb_out, wsum, 3);
            }

            for (rgb_out) |*v| {
                v.* = std.math.clamp((v.* + 1.0) * 0.5, 0.0, 1.0);
            }
            outs[idx] = rgb_out;
            completed = idx + 1;
            if (sink) |cb| {
                cb.onImageFn(cb.ctx, idx, rgb_out) catch |err| {
                    if (err == error.Cancelled) return error.Cancelled;
                    log.warn("flux2_vae decoded image sink[{d}] failed: {t}", .{ idx, err });
                };
            }
        }
        return outs;
    }

    /// Ephemerally encode RGB f32 `[h_img, w_img, 3]` in `[0, 1]` into Flux.2 BN-normalized
    /// latent `z_nchw` (`[128, h_img/16, w_img/16]`) using stage-streamed weights and bounded
    /// overlapping 2D tiles (`<= 0.70 GiB` VRAM, `#179`). Leaves **0 MiB** GPU VRAM allocated.
    pub fn encode(
        self: *Flux2Vae,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        rgb_01: []const f32,
        h_img: u32,
        w_img: u32,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        return self.encodeWithProgress(gpa, io, fns, rgb_01, h_img, w_img, stream, .{});
    }

    /// Like `encode`, reporting `encode/vae` tiles/blocks into `prog` and checking `prog.cancel_flag` (`#209`).
    pub fn encodeWithProgress(
        self: *Flux2Vae,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        rgb_01: []const f32,
        h_img: u32,
        w_img: u32,
        stream: ?cuda.Stream,
        prog: events.VaeProgressRange,
    ) Error![]f32 {
        if (h_img == 0 or w_img == 0 or (h_img % 16) != 0 or (w_img % 16) != 0) return error.InvalidVaeShape;
        const n_pix: usize = @as(usize, h_img) * w_img;
        if (rgb_01.len != n_pix * 3) return error.InvalidVaeShape;
        try events.checkCancel(prog.cancel_flag);

        try self.ensureEncoderPacked(gpa, io);
        const layout = self.enc_layout.?;
        const host_blob = self.enc_host.?;

        const h_lat: u32 = h_img / 16;
        const w_lat: u32 = w_img / 16;
        const tiles = try vae_tile.buildTiles2D(gpa, h_lat, w_lat, max_tile_lat, tile_overlap_lat);
        defer gpa.free(tiles);

        var max_th_lat: u32 = 0;
        var max_tw_lat: u32 = 0;
        for (tiles) |t| {
            max_th_lat = @max(max_th_lat, t.lh());
            max_tw_lat = @max(max_tw_lat, t.lw());
        }
        const buf_elems: u64 = @max(
            @as(u64, max_th_lat * 16) * (max_tw_lat * 16) * 128,
            @as(u64, max_th_lat * 2) * (max_tw_lat * 2) * 1536,
        );
        const buf_bytes: u64 = alignUp(buf_elems * @sizeOf(f32), 256);
        const slot_bytes: u64 = alignUp(layout.max_part_bytes, 256);
        const stats_bytes: u64 = 256;
        const total_vram: u64 = 2 * slot_bytes + 3 * buf_bytes + stats_bytes;
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, total_vram);

        const arena = try cuda.memory.alloc(total_vram);
        defer cuda.memory.free(arena) catch |err| log.warn("flux2_vae enc arena free failed: {t}", .{err});

        const w_slot0 = arena;
        const w_slot1 = w_slot0 + slot_bytes;
        const a_base = w_slot1 + slot_bytes;
        const b_base = a_base + buf_bytes;
        const c_dev = b_base + buf_bytes;
        const gn_stats = c_dev + buf_bytes;

        var streamer = try StageWeightStreamer.init(w_slot0, w_slot1, stream);
        defer streamer.deinit();
        const cs = streamer.comp_stream;

        const tile_rgb_m11 = try gpa.alloc(f32, @as(usize, max_th_lat * 16) * (max_tw_lat * 16) * 3);
        defer gpa.free(tile_rgb_m11);
        const tile_moments = try gpa.alloc(f32, @as(usize, max_th_lat * 2) * (max_tw_lat * 2) * 64);
        defer gpa.free(tile_moments);
        const tile_z: []f32 = if (tiles.len > 1)
            try gpa.alloc(f32, @as(usize, max_th_lat) * max_tw_lat * 128)
        else
            &.{};
        defer if (tile_z.len > 0) gpa.free(tile_z);
        const wsum: []f32 = if (tiles.len > 1) try gpa.alloc(f32, @as(usize, h_lat) * w_lat) else &.{};
        defer if (wsum.len > 0) gpa.free(wsum);

        const n_lat_pix: usize = @as(usize, h_lat) * w_lat;
        const z_out = try gpa.alloc(f32, n_lat_pix * 128);
        errdefer gpa.free(z_out);
        if (tiles.len > 1) {
            @memset(z_out, 0.0);
            @memset(wsum, 0.0);
        }

        const track_blocks = (tiles.len == 1 and prog.unit == .blocks);
        for (tiles, 0..) |tile, ti| {
            try events.checkCancel(prog.cancel_flag);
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
            const th_px: u32 = tile.lh() * 16;
            const tw_px: u32 = tile.lw() * 16;
            const py0: usize = @as(usize, tile.ly0) * 16;
            const px0: usize = @as(usize, tile.lx0) * 16;
            const row_floats: usize = @as(usize, tw_px) * 3;
            for (0..th_px) |ry| {
                const src = rgb_01[((py0 + ry) * w_img + px0) * 3 ..][0..row_floats];
                const dst = tile_rgb_m11[ry * row_floats ..][0..row_floats];
                for (src, dst) |v, *d| d.* = v * 2.0 - 1.0;
            }
            const in_slice = tile_rgb_m11[0 .. @as(usize, th_px) * row_floats];

            var a_dev = a_base;
            var b_dev = b_base;
            try cuda.memory.copyHtoDAsync(b_dev, std.mem.sliceAsBytes(in_slice), cs);
            var cur_h: u32 = th_px;
            var cur_w: u32 = tw_px;

            var slot = try streamer.prefetch(host_blob, layout.parts[0]);
            var next_slot = try streamer.prefetch(host_blob, layout.parts[1]);
            {
                const w_dev = try streamer.acquire(slot);
                try launchConv(fns, b_dev, w_dev, layout.conv_in, 0, a_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, cs);
                try runDownBlock(fns, &a_dev, &b_dev, c_dev, gn_stats, w_dev, layout.down[0], &cur_h, &cur_w, cs);
                try enc_fences.recordAndPoll(0, cs);
                try streamer.release(slot);
            }
            slot = next_slot;
            for (1..4) |s_idx| {
                next_slot = try streamer.prefetch(host_blob, layout.parts[s_idx + 1]);
                const w_dev = try streamer.acquire(slot);
                try runDownBlock(fns, &a_dev, &b_dev, c_dev, gn_stats, w_dev, layout.down[s_idx], &cur_h, &cur_w, cs);
                try enc_fences.recordAndPoll(s_idx, cs);
                try streamer.release(slot);
                slot = next_slot;
            }
            next_slot = try streamer.prefetch(host_blob, layout.parts[5]);
            {
                const w_dev = try streamer.acquire(slot);
                try runResBlock(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, layout.mid_res0, cur_h, cur_w, cs);
                std.mem.swap(DevicePtr, &a_dev, &b_dev);
                try runMidAttn(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, layout.mid_attn, cur_h, cur_w, cs);
                try runResBlock(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, layout.mid_res1, cur_h, cur_w, cs);
                std.mem.swap(DevicePtr, &a_dev, &b_dev);
                try enc_fences.recordAndPoll(4, cs);
                try streamer.release(slot);
            }
            slot = next_slot;
            {
                const w_dev = try streamer.acquire(slot);
                try launchGn32(fns, a_dev, gn_stats, w_dev, layout.norm_out, b_dev, cur_h * cur_w, 512, 1, cs);
                try launchConv(fns, b_dev, w_dev, layout.conv_out, 0, a_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, cs);
                try launchConv(fns, a_dev, w_dev, layout.quant_conv, 0, b_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, cs);
                try enc_fences.recordAndPoll(5, cs);
                try streamer.release(slot);
            }
            if (track_blocks) {
                try enc_fences.waitAndReport(io, cs);
            } else {
                try cs.synchronize();
                try events.checkCancel(prog.cancel_flag);
                prog.report(@intCast(ti + 1));
            }

            const n_mom: usize = @as(usize, cur_h) * cur_w * 64;
            const moments = tile_moments[0..n_mom];
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(moments), b_dev);

            const tlh = tile.lh();
            const tlw = tile.lw();
            const n_tile_lat: usize = @as(usize, tlh) * tlw;
            const dst_z = if (tiles.len == 1) z_out else tile_z[0 .. n_tile_lat * 128];
            for (0..32) |c| {
                for (0..2) |pi| {
                    for (0..2) |pj| {
                        const ch128 = (c * 2 + pi) * 2 + pj;
                        const inv_s = 1.0 / self.bn_std[ch128];
                        const m = self.bn_mean[ch128];
                        const dst_plane = dst_z[ch128 * n_tile_lat ..][0..n_tile_lat];
                        for (0..tlh) |i| {
                            const sy = i * 2 + pi;
                            for (0..tlw) |j| {
                                const sx = j * 2 + pj;
                                const val = moments[(sy * cur_w + sx) * 64 + c];
                                dst_plane[i * tlw + j] = (val - m) * inv_s;
                            }
                        }
                    }
                }
            }
            if (tiles.len > 1) {
                vae_tile.accumulateTileNchw(z_out, wsum, w_lat, h_lat, dst_z, tile, tile_overlap_lat, 128);
            }
        }
        if (tiles.len > 1) vae_tile.normalizeAccumNchw(z_out, wsum, 128);
        return z_out;
    }

    fn ensureDecoderPacked(self: *Flux2Vae, gpa: Allocator, io: std.Io) Error!void {
        if (self.dec_host != null) return;

        var pb = PackBuilder.init(gpa);
        defer pb.deinit();
        var parts: [6]WeightPart = undefined;
        var max_part: u64 = 0;

        try pb.beginPart();
        const post_quant_conv = try pb.packConv(&self.sf, io, "post_quant_conv");
        const conv_in = try pb.packConv(&self.sf, io, "decoder.conv_in");
        const mid_res0 = try pb.packResBlock(&self.sf, io, "decoder.mid_block.resnets.0");
        const mid_attn = try pb.packMidAttn(&self.sf, io, "decoder.mid_block.attentions.0");
        const mid_res1 = try pb.packResBlock(&self.sf, io, "decoder.mid_block.resnets.1");
        parts[0] = try pb.endPart();
        max_part = @max(max_part, parts[0].len);

        const up_in = [4]u32{ 512, 512, 512, 256 };
        const up_out = [4]u32{ 512, 512, 256, 128 };
        var up: [4]UpBlockOffsets = undefined;
        // Pack `up[0].res` alone in part[1] and `up[0].upsample` at the start of part[2]
        // so `mid + up[0].res` run ONCE whole and tiled stages stream only `parts[2..5]`!
        for (0..4) |s| {
            try pb.beginPart();
            if (s == 1) {
                up[0].upsample = try pb.packConv(&self.sf, io, "decoder.up_blocks.0.upsamplers.0.conv");
            }
            var res: [3]ResBlockOffsets = undefined;
            for (0..3) |r| {
                var pbuf: [96]u8 = undefined;
                const pfx = std.mem.print(&pbuf, "decoder.up_blocks.{d}.resnets.{d}", .{ s, r }) catch return error.InvalidVaeShape;
                res[r] = try pb.packResBlock(&self.sf, io, pfx);
            }
            var upsample: ?ConvOffsets = null;
            if (s == 1 or s == 2) {
                var ubuf: [96]u8 = undefined;
                const upfx = std.mem.print(&ubuf, "decoder.up_blocks.{d}.upsamplers.0.conv", .{s}) catch return error.InvalidVaeShape;
                upsample = try pb.packConv(&self.sf, io, upfx);
            }
            up[s] = .{ .c_in = up_in[s], .c_out = up_out[s], .res = res, .upsample = upsample };
            parts[1 + s] = try pb.endPart();
            max_part = @max(max_part, parts[1 + s].len);
        }

        try pb.beginPart();
        const norm_out = try pb.packGn(&self.sf, io, "decoder.conv_norm_out");
        const conv_out = try pb.packConv(&self.sf, io, "decoder.conv_out");
        parts[5] = try pb.endPart();
        max_part = @max(max_part, parts[5].len);

        const total_bytes = pb.buf.items.len;
        const host = try cuda.memory.allocHost(total_bytes);
        @memcpy(host, pb.buf.items);
        self.dec_host = host;
        self.dec_layout = .{
            .parts = parts,
            .max_part_bytes = max_part,
            .post_quant_conv = post_quant_conv,
            .conv_in = conv_in,
            .mid_res0 = mid_res0,
            .mid_attn = mid_attn,
            .mid_res1 = mid_res1,
            .up = up,
            .norm_out = norm_out,
            .conv_out = conv_out,
            .total_bytes = total_bytes,
        };
    }

    fn ensureEncoderPacked(self: *Flux2Vae, gpa: Allocator, io: std.Io) Error!void {
        if (self.enc_host != null) return;

        var pb = PackBuilder.init(gpa);
        defer pb.deinit();
        var parts: [6]WeightPart = undefined;
        var max_part: u64 = 0;

        const dn_in = [4]u32{ 128, 128, 256, 512 };
        const dn_out = [4]u32{ 128, 256, 512, 512 };
        var down: [4]DownBlockOffsets = undefined;
        var conv_in: ConvOffsets = undefined;
        for (0..4) |s| {
            try pb.beginPart();
            if (s == 0) conv_in = try pb.packConv(&self.sf, io, "encoder.conv_in");
            var res: [2]ResBlockOffsets = undefined;
            for (0..2) |r| {
                var pbuf: [96]u8 = undefined;
                const pfx = std.mem.print(&pbuf, "encoder.down_blocks.{d}.resnets.{d}", .{ s, r }) catch return error.InvalidVaeShape;
                res[r] = try pb.packResBlock(&self.sf, io, pfx);
            }
            var downsample: ?ConvOffsets = null;
            if (s < 3) {
                var dbuf: [96]u8 = undefined;
                const dpfx = std.mem.print(&dbuf, "encoder.down_blocks.{d}.downsamplers.0.conv", .{s}) catch return error.InvalidVaeShape;
                downsample = try pb.packConv(&self.sf, io, dpfx);
            }
            down[s] = .{ .c_in = dn_in[s], .c_out = dn_out[s], .res = res, .downsample = downsample };
            parts[s] = try pb.endPart();
            max_part = @max(max_part, parts[s].len);
        }

        try pb.beginPart();
        const mid_res0 = try pb.packResBlock(&self.sf, io, "encoder.mid_block.resnets.0");
        const mid_attn = try pb.packMidAttn(&self.sf, io, "encoder.mid_block.attentions.0");
        const mid_res1 = try pb.packResBlock(&self.sf, io, "encoder.mid_block.resnets.1");
        parts[4] = try pb.endPart();
        max_part = @max(max_part, parts[4].len);

        try pb.beginPart();
        const norm_out = try pb.packGn(&self.sf, io, "encoder.conv_norm_out");
        const conv_out = try pb.packConv(&self.sf, io, "encoder.conv_out");
        const quant_conv = try pb.packConv(&self.sf, io, "quant_conv");
        parts[5] = try pb.endPart();
        max_part = @max(max_part, parts[5].len);

        const total_bytes = pb.buf.items.len;
        const host = try cuda.memory.allocHost(total_bytes);
        @memcpy(host, pb.buf.items);
        self.enc_host = host;
        self.enc_layout = .{
            .parts = parts,
            .max_part_bytes = max_part,
            .conv_in = conv_in,
            .down = down,
            .mid_res0 = mid_res0,
            .mid_attn = mid_attn,
            .mid_res1 = mid_res1,
            .norm_out = norm_out,
            .conv_out = conv_out,
            .quant_conv = quant_conv,
            .total_bytes = total_bytes,
        };
    }
};

fn uploadTileInput(
    tile: vae_tile.Tile2D,
    w0: u32,
    tile_in_ch: usize,
    src_grid: []const f32,
    tile_in_host: []f32,
    a_base: DevicePtr,
    cs: cuda.Stream,
) cuda.Error!void {
    const th0: u32 = tile.lh() * 2;
    const tw0: u32 = tile.lw() * 2;
    const src_y0: usize = @as(usize, tile.ly0) * 2;
    const src_x0: usize = @as(usize, tile.lx0) * 2;
    const row_floats: usize = @as(usize, tw0) * tile_in_ch;
    for (0..th0) |ry| {
        const src_off = ((src_y0 + ry) * w0 + src_x0) * tile_in_ch;
        @memcpy(tile_in_host[ry * row_floats ..][0..row_floats], src_grid[src_off .. src_off + row_floats]);
    }
    try cuda.memory.copyHtoDAsync(a_base, std.mem.sliceAsBytes(tile_in_host[0 .. @as(usize, th0) * row_floats]), cs);
}

fn runTiledDecoderStages(
    streamer: *StageWeightStreamer,
    host_blob: []const u8,
    layout: DecoderLayout,
    fns: *const KernelFns,
    a_dev: *DevicePtr,
    b_dev: *DevicePtr,
    c_dev: DevicePtr,
    tape: *GnTape,
    whole_mid: bool,
    cur_h: *u32,
    cur_w: *u32,
    run_conv_out: bool,
    cs: cuda.Stream,
) cuda.Error!void {
    var slot: usize = undefined;
    if (!whole_mid) {
        slot = try streamer.prefetch(host_blob, layout.parts[0]);
        var next_slot = try streamer.prefetch(host_blob, layout.parts[1]);
        try runDecMid(streamer, slot, fns, a_dev, b_dev, c_dev, tape, layout, cur_h.*, cur_w.*, cs);
        slot = next_slot;
        next_slot = try streamer.prefetch(host_blob, layout.parts[2]);
        try runDecUpResOnly(streamer, slot, fns, a_dev, b_dev, c_dev, tape, layout.up[0], cur_h.*, cur_w.*, cs);
        slot = next_slot;
    } else {
        slot = try streamer.prefetch(host_blob, layout.parts[2]);
    }
    for (1..4) |s_idx| {
        const next_slot = try streamer.prefetch(host_blob, layout.parts[s_idx + 2]);
        try runDecUp(streamer, slot, fns, a_dev, b_dev, c_dev, tape, if (s_idx == 1) layout.up[0].upsample else null, layout.up[s_idx], cur_h, cur_w, cs);
        slot = next_slot;
    }
    try runDecHead(streamer, slot, fns, a_dev, b_dev, tape, layout, cur_h.*, cur_w.*, run_conv_out, cs);
}

fn runDecMid(
    streamer: *StageWeightStreamer,
    slot: usize,
    fns: *const KernelFns,
    a_dev: *DevicePtr,
    b_dev: *DevicePtr,
    c_dev: DevicePtr,
    tape: *GnTape,
    layout: DecoderLayout,
    cur_h: u32,
    cur_w: u32,
    cs: cuda.Stream,
) cuda.Error!void {
    const w_dev = try streamer.acquire(slot);
    try launchConv(fns, a_dev.*, w_dev, layout.post_quant_conv, 0, b_dev.*, cur_h, cur_w, cur_h, cur_w, 1, 0, cs);
    try launchConv(fns, b_dev.*, w_dev, layout.conv_in, 0, a_dev.*, cur_h, cur_w, cur_h, cur_w, 1, 0, cs);
    try runResBlockTape(fns, a_dev.*, b_dev.*, c_dev, tape, w_dev, layout.mid_res0, cur_h, cur_w, cs);
    std.mem.swap(DevicePtr, a_dev, b_dev);
    try runMidAttnTape(fns, a_dev.*, b_dev.*, c_dev, tape, w_dev, layout.mid_attn, cur_h, cur_w, cs);
    try runResBlockTape(fns, a_dev.*, b_dev.*, c_dev, tape, w_dev, layout.mid_res1, cur_h, cur_w, cs);
    std.mem.swap(DevicePtr, a_dev, b_dev);
    try streamer.release(slot);
}

fn runDecUpResOnly(
    streamer: *StageWeightStreamer,
    slot: usize,
    fns: *const KernelFns,
    a_dev: *DevicePtr,
    b_dev: *DevicePtr,
    c_dev: DevicePtr,
    tape: *GnTape,
    ub: UpBlockOffsets,
    cur_h: u32,
    cur_w: u32,
    cs: cuda.Stream,
) cuda.Error!void {
    const w_dev = try streamer.acquire(slot);
    for (ub.res) |rb| {
        try runResBlockTape(fns, a_dev.*, b_dev.*, c_dev, tape, w_dev, rb, cur_h, cur_w, cs);
        std.mem.swap(DevicePtr, a_dev, b_dev);
    }
    try streamer.release(slot);
}

fn runDecUp(
    streamer: *StageWeightStreamer,
    slot: usize,
    fns: *const KernelFns,
    a_dev: *DevicePtr,
    b_dev: *DevicePtr,
    c_dev: DevicePtr,
    tape: *GnTape,
    pre_upsample: ?ConvOffsets,
    ub: UpBlockOffsets,
    cur_h: *u32,
    cur_w: *u32,
    cs: cuda.Stream,
) cuda.Error!void {
    const w_dev = try streamer.acquire(slot);
    if (pre_upsample) |up_conv| {
        try cuda.launch(fns.vae_upsample_2x, .{
            .grid = .{ .x = (cur_h.* * 2 * cur_w.* * 2 * ub.c_in + 255) / 256 },
            .block = .{ .x = 256 },
            .stream = cs,
        }, .{ a_dev.*, b_dev.*, cur_h.*, cur_w.*, ub.c_in });
        cur_h.* *= 2;
        cur_w.* *= 2;
        try launchConv(fns, b_dev.*, w_dev, up_conv, 0, a_dev.*, cur_h.*, cur_w.*, cur_h.*, cur_w.*, 1, 0, cs);
    }
    for (ub.res) |rb| {
        try runResBlockTape(fns, a_dev.*, b_dev.*, c_dev, tape, w_dev, rb, cur_h.*, cur_w.*, cs);
        std.mem.swap(DevicePtr, a_dev, b_dev);
    }
    if (ub.upsample) |up_conv| {
        try cuda.launch(fns.vae_upsample_2x, .{
            .grid = .{ .x = (cur_h.* * 2 * cur_w.* * 2 * ub.c_out + 255) / 256 },
            .block = .{ .x = 256 },
            .stream = cs,
        }, .{ a_dev.*, b_dev.*, cur_h.*, cur_w.*, ub.c_out });
        cur_h.* *= 2;
        cur_w.* *= 2;
        try launchConv(fns, b_dev.*, w_dev, up_conv, 0, a_dev.*, cur_h.*, cur_w.*, cur_h.*, cur_w.*, 1, 0, cs);
    }
    try streamer.release(slot);
}

fn runDecHead(
    streamer: *StageWeightStreamer,
    slot: usize,
    fns: *const KernelFns,
    a_dev: *DevicePtr,
    b_dev: *DevicePtr,
    tape: *GnTape,
    layout: DecoderLayout,
    cur_h: u32,
    cur_w: u32,
    run_conv_out: bool,
    cs: cuda.Stream,
) cuda.Error!void {
    const w_dev = try streamer.acquire(slot);
    try launchGn32Tape(fns, a_dev.*, tape, w_dev, layout.norm_out, b_dev.*, cur_h * cur_w, 128, 1, cs);
    if (run_conv_out) {
        try launchConv(fns, b_dev.*, w_dev, layout.conv_out, 0, a_dev.*, cur_h, cur_w, cur_h, cur_w, 1, 0, cs);
    }
    try streamer.release(slot);
}

fn runDownBlock(
    fns: *const KernelFns,
    a_dev: *DevicePtr,
    b_dev: *DevicePtr,
    c_dev: DevicePtr,
    gn_stats: DevicePtr,
    w_dev: DevicePtr,
    db: DownBlockOffsets,
    cur_h: *u32,
    cur_w: *u32,
    cs: cuda.Stream,
) cuda.Error!void {
    for (db.res) |rb| {
        try runResBlock(fns, a_dev.*, b_dev.*, c_dev, gn_stats, w_dev, rb, cur_h.*, cur_w.*, cs);
        std.mem.swap(DevicePtr, a_dev, b_dev);
    }
    if (db.downsample) |ds_conv| {
        const next_h = cur_h.* / 2;
        const next_w = cur_w.* / 2;
        try launchConv(fns, a_dev.*, w_dev, ds_conv, 0, b_dev.*, cur_h.*, cur_w.*, next_h, next_w, 2, 0, cs);
        std.mem.swap(DevicePtr, a_dev, b_dev);
        cur_h.* = next_h;
        cur_w.* = next_w;
    }
}

// ============================================================================
// GPU Dispatch Helpers
// ============================================================================

fn launchGn32Tape(
    fns: *const KernelFns,
    x: DevicePtr,
    tape: *GnTape,
    w_dev: DevicePtr,
    gn: GnOffsets,
    out: DevicePtr,
    n_pix: u32,
    c_total: u32,
    apply_silu: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const stats_dev = tape.nextSlot(n_pix, c_total);
    if (tape.mode == .apply) {
        const total_v4: u32 = n_pix * (c_total >> 2);
        try cuda.launch(fns.vae_gn32_silu, .{
            .grid = .{ .x = (total_v4 + 255) / 256 },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ x, stats_dev, w_dev + gn.w, w_dev + gn.b, out, n_pix, c_total, apply_silu });
        return;
    }
    try fns.launchVaeGroupNorm32(x, stats_dev, w_dev + gn.w, w_dev + gn.b, out, n_pix, c_total, apply_silu, stream);
}

fn runResBlockTape(
    fns: *const KernelFns,
    x_dev: DevicePtr,
    out_dev: DevicePtr,
    tmp_dev: DevicePtr,
    tape: *GnTape,
    w_dev: DevicePtr,
    rb: ResBlockOffsets,
    h: u32,
    w: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const n_pix = h * w;
    try launchGn32Tape(fns, x_dev, tape, w_dev, rb.norm1, tmp_dev, n_pix, rb.conv1.c_in, 1, stream);
    try launchConv(fns, tmp_dev, w_dev, rb.conv1, 0, out_dev, h, w, h, w, 1, 0, stream);
    try launchGn32Tape(fns, out_dev, tape, w_dev, rb.norm2, tmp_dev, n_pix, rb.conv2.c_in, 1, stream);
    if (rb.shortcut) |sc| {
        try launchConv(fns, x_dev, w_dev, sc, 0, out_dev, h, w, h, w, 1, 0, stream);
        try launchConv(fns, tmp_dev, w_dev, rb.conv2, out_dev, out_dev, h, w, h, w, 1, 1, stream);
    } else {
        try launchConv(fns, tmp_dev, w_dev, rb.conv2, x_dev, out_dev, h, w, h, w, 1, 1, stream);
    }
}

fn runMidAttnTape(
    fns: *const KernelFns,
    x_dev: DevicePtr,
    tmp1_dev: DevicePtr,
    tmp2_dev: DevicePtr,
    tape: *GnTape,
    w_dev: DevicePtr,
    attn: MidAttnOffsets,
    h: u32,
    w: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const n_pix = h * w;
    const d_dim = attn.out.c_out;
    try launchGn32Tape(fns, x_dev, tape, w_dev, attn.norm, tmp1_dev, n_pix, d_dim, 0, stream);
    try launchConv(fns, tmp1_dev, w_dev, attn.qkv, 0, tmp2_dev, h, w, h, w, 1, 0, stream);
    try fns.launchVaeMidAttn(tmp2_dev, tmp1_dev, n_pix, d_dim, stream);
    try launchConv(fns, tmp1_dev, w_dev, attn.out, x_dev, x_dev, h, w, h, w, 1, 1, stream);
}

fn launchGn32(
    fns: *const KernelFns,
    x: DevicePtr,
    stats_dev: DevicePtr,
    w_dev: DevicePtr,
    gn: GnOffsets,
    out: DevicePtr,
    n_pix: u32,
    c_total: u32,
    apply_silu: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    try fns.launchVaeGroupNorm32(x, stats_dev, w_dev + gn.w, w_dev + gn.b, out, n_pix, c_total, apply_silu, stream);
}

fn launchConv(
    fns: *const KernelFns,
    x: DevicePtr,
    w_dev: DevicePtr,
    conv: ConvOffsets,
    res_dev: DevicePtr,
    out: DevicePtr,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    stride: u32,
    add_res: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    try fns.launchVaeConv2d(
        x,
        w_dev + conv.w,
        w_dev + conv.b,
        res_dev,
        out,
        h_in,
        w_in,
        conv.c_in,
        h_out,
        w_out,
        conv.c_out,
        conv.k_size,
        stride,
        add_res,
        stream,
    );
}

fn runResBlock(
    fns: *const KernelFns,
    x_dev: DevicePtr,
    out_dev: DevicePtr,
    tmp_dev: DevicePtr,
    stats_dev: DevicePtr,
    w_dev: DevicePtr,
    rb: ResBlockOffsets,
    h: u32,
    w: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const n_pix = h * w;
    // norm1 + SiLU -> tmp, conv1 -> out, norm2 + SiLU -> tmp
    try launchGn32(fns, x_dev, stats_dev, w_dev, rb.norm1, tmp_dev, n_pix, rb.conv1.c_in, 1, stream);
    try launchConv(fns, tmp_dev, w_dev, rb.conv1, 0, out_dev, h, w, h, w, 1, 0, stream);
    try launchGn32(fns, out_dev, stats_dev, w_dev, rb.norm2, tmp_dev, n_pix, rb.conv2.c_in, 1, stream);
    if (rb.shortcut) |sc| {
        // Compute shortcut(x) into out_dev, then conv2(tmp) + out_dev -> out_dev (safe: out_dev read per pixel!)
        try launchConv(fns, x_dev, w_dev, sc, 0, out_dev, h, w, h, w, 1, 0, stream);
        try launchConv(fns, tmp_dev, w_dev, rb.conv2, out_dev, out_dev, h, w, h, w, 1, 1, stream);
    } else {
        try launchConv(fns, tmp_dev, w_dev, rb.conv2, x_dev, out_dev, h, w, h, w, 1, 1, stream);
    }
}

fn runMidAttn(
    fns: *const KernelFns,
    x_dev: DevicePtr,
    tmp1_dev: DevicePtr,
    tmp2_dev: DevicePtr,
    stats_dev: DevicePtr,
    w_dev: DevicePtr,
    attn: MidAttnOffsets,
    h: u32,
    w: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const n_pix = h * w;
    const d_dim = attn.out.c_out;
    // group_norm (no SiLU!) -> tmp1, fused 1x1 QKV -> tmp2, 1-head attn -> tmp1, out_proj + x_dev -> x_dev
    try launchGn32(fns, x_dev, stats_dev, w_dev, attn.norm, tmp1_dev, n_pix, d_dim, 0, stream);
    try launchConv(fns, tmp1_dev, w_dev, attn.qkv, 0, tmp2_dev, h, w, h, w, 1, 0, stream);
    try fns.launchVaeMidAttn(tmp2_dev, tmp1_dev, n_pix, d_dim, stream);
    try launchConv(fns, tmp1_dev, w_dev, attn.out, x_dev, x_dev, h, w, h, w, 1, 1, stream);
}

// ============================================================================
// Weight Packing Helpers
// ============================================================================

const PackBuilder = struct {
    gpa: Allocator,
    buf: std.ArrayList(u8) = .empty,
    part_base: u64 = 0,

    fn init(gpa: Allocator) PackBuilder {
        return .{ .gpa = gpa };
    }

    fn deinit(self: *PackBuilder) void {
        self.buf.deinit(self.gpa);
    }

    fn beginPart(self: *PackBuilder) Error!void {
        const cur = self.buf.items.len;
        const pad = (256 - (cur % 256)) % 256;
        if (pad > 0) try self.buf.appendNTimes(self.gpa, 0, pad);
        self.part_base = self.buf.items.len;
    }

    fn endPart(self: *PackBuilder) Error!WeightPart {
        const cur = self.buf.items.len;
        const pad = (256 - (cur % 256)) % 256;
        if (pad > 0) try self.buf.appendNTimes(self.gpa, 0, pad);
        return .{
            .host_off = self.part_base,
            .len = @as(u64, self.buf.items.len) - self.part_base,
        };
    }

    fn appendAligned(self: *PackBuilder, data: []const u8, align_bytes: usize) Error!u64 {
        const cur = self.buf.items.len;
        const pad = (align_bytes - (cur % align_bytes)) % align_bytes;
        if (pad > 0) try self.buf.appendNTimes(self.gpa, 0, pad);
        const off: u64 = @as(u64, self.buf.items.len) - self.part_base;
        try self.buf.appendSlice(self.gpa, data);
        return off;
    }

    fn packF32Vec(self: *PackBuilder, sf: *const SafetensorsFile, io: std.Io, name: []const u8) Error!u64 {
        const vec = try sf.readTensorF32(self.gpa, io, name);
        defer self.gpa.free(vec);
        return try self.appendAligned(std.mem.sliceAsBytes(vec), 256);
    }

    fn packGn(self: *PackBuilder, sf: *const SafetensorsFile, io: std.Io, prefix: []const u8) Error!GnOffsets {
        var wbuf: [128]u8 = undefined;
        var bbuf: [128]u8 = undefined;
        const wn = std.mem.print(&wbuf, "{s}.weight", .{prefix}) catch return error.InvalidVaeShape;
        const bn = std.mem.print(&bbuf, "{s}.bias", .{prefix}) catch return error.InvalidVaeShape;
        return .{
            .w = try self.packF32Vec(sf, io, wn),
            .b = try self.packF32Vec(sf, io, bn),
        };
    }

    fn packConv(self: *PackBuilder, sf: *const SafetensorsFile, io: std.Io, prefix: []const u8) Error!ConvOffsets {
        var wbuf: [128]u8 = undefined;
        var bbuf: [128]u8 = undefined;
        const wn = std.mem.print(&wbuf, "{s}.weight", .{prefix}) catch return error.InvalidVaeShape;
        const bn = std.mem.print(&bbuf, "{s}.bias", .{prefix}) catch return error.InvalidVaeShape;

        const wti = try sf.get(wn);
        if (wti.ndim != 4 and wti.ndim != 2) return error.InvalidVaeShape;
        const c_out: u32 = @intCast(wti.shape[0]);
        const c_in: u32 = @intCast(wti.shape[1]);
        const k_size: u32 = if (wti.ndim == 4) @intCast(wti.shape[2]) else 1;
        const n_taps: usize = @as(usize, k_size) * k_size;

        const raw = try sf.readTensorBytes(self.gpa, io, wn);
        defer self.gpa.free(raw);

        const c_in_pad: usize = @intCast(alignUp(c_in, 16));
        const packed_bf16 = try self.gpa.alloc(u16, @as(usize, c_out) * n_taps * c_in_pad);
        defer self.gpa.free(packed_bf16);
        root.packConvWeightsBf16(raw, wti.dtype, c_out, c_in, n_taps, packed_bf16, true);
        const w_off = try self.appendAligned(std.mem.sliceAsBytes(packed_bf16), 256);
        const b_off = try self.packF32Vec(sf, io, bn);
        return .{ .w = w_off, .b = b_off, .c_in = c_in, .c_out = c_out, .k_size = k_size };
    }

    fn packResBlock(self: *PackBuilder, sf: *const SafetensorsFile, io: std.Io, prefix: []const u8) Error!ResBlockOffsets {
        var b1: [128]u8 = undefined;
        var b2: [128]u8 = undefined;
        var b3: [128]u8 = undefined;
        var b4: [128]u8 = undefined;
        var b5: [128]u8 = undefined;
        var sc_chk: [128]u8 = undefined;
        const n1 = std.mem.print(&b1, "{s}.norm1", .{prefix}) catch return error.InvalidVaeShape;
        const c1 = std.mem.print(&b2, "{s}.conv1", .{prefix}) catch return error.InvalidVaeShape;
        const n2 = std.mem.print(&b3, "{s}.norm2", .{prefix}) catch return error.InvalidVaeShape;
        const c2 = std.mem.print(&b4, "{s}.conv2", .{prefix}) catch return error.InvalidVaeShape;
        const sc = std.mem.print(&b5, "{s}.conv_shortcut", .{prefix}) catch return error.InvalidVaeShape;
        const sc_w = std.mem.print(&sc_chk, "{s}.conv_shortcut.weight", .{prefix}) catch return error.InvalidVaeShape;

        return .{
            .norm1 = try self.packGn(sf, io, n1),
            .conv1 = try self.packConv(sf, io, c1),
            .norm2 = try self.packGn(sf, io, n2),
            .conv2 = try self.packConv(sf, io, c2),
            .shortcut = if (sf.tensors.contains(sc_w)) try self.packConv(sf, io, sc) else null,
        };
    }

    fn packMidAttn(self: *PackBuilder, sf: *const SafetensorsFile, io: std.Io, prefix: []const u8) Error!MidAttnOffsets {
        var bn: [128]u8 = undefined;
        var bq: [128]u8 = undefined;
        var bk: [128]u8 = undefined;
        var bv: [128]u8 = undefined;
        var bo: [128]u8 = undefined;
        const norm_p = std.mem.print(&bn, "{s}.group_norm", .{prefix}) catch return error.InvalidVaeShape;
        const q_p = std.mem.print(&bq, "{s}.to_q", .{prefix}) catch return error.InvalidVaeShape;
        const k_p = std.mem.print(&bk, "{s}.to_k", .{prefix}) catch return error.InvalidVaeShape;
        const v_p = std.mem.print(&bv, "{s}.to_v", .{prefix}) catch return error.InvalidVaeShape;
        const o_p = std.mem.print(&bo, "{s}.to_out.0", .{prefix}) catch return error.InvalidVaeShape;

        const norm = try self.packGn(sf, io, norm_p);

        // Fuse to_q, to_k, to_v (`[512, 512]` each) into a single `[1536, 512]` 1x1 conv for `vaeMidAttn1Head`!
        const prefixes = [3][]const u8{ q_p, k_p, v_p };
        const d_dim: u32 = 512;
        const c_in_pad: usize = (d_dim + 15) & ~@as(usize, 15);
        const w_packed = try self.gpa.alloc(u16, @as(usize, d_dim) * 3 * c_in_pad);
        defer self.gpa.free(w_packed);
        @memset(w_packed, 0);
        const b_packed = try self.gpa.alloc(f32, @as(usize, d_dim) * 3);
        defer self.gpa.free(b_packed);

        for (prefixes, 0..) |p, pi| {
            var wb: [128]u8 = undefined;
            var bb: [128]u8 = undefined;
            const wn = std.mem.print(&wb, "{s}.weight", .{p}) catch return error.InvalidVaeShape;
            const bname = std.mem.print(&bb, "{s}.bias", .{p}) catch return error.InvalidVaeShape;
            const wti = try sf.get(wn);
            const wraw = try sf.readTensorBytes(self.gpa, io, wn);
            defer self.gpa.free(wraw);
            const bvec = try sf.readTensorF32(self.gpa, io, bname);
            defer self.gpa.free(bvec);

            for (0..d_dim) |co| {
                b_packed[pi * d_dim + co] = bvec[co];
                for (0..d_dim) |ci| {
                    w_packed[(pi * d_dim + co) * c_in_pad + ci] = root.readScalarBf16(wraw, wti.dtype, co * d_dim + ci, true);
                }
            }
        }
        const qkv_w = try self.appendAligned(std.mem.sliceAsBytes(w_packed), 256);
        const qkv_b = try self.appendAligned(std.mem.sliceAsBytes(b_packed), 256);

        return .{
            .norm = norm,
            .qkv = .{ .w = qkv_w, .b = qkv_b, .c_in = d_dim, .c_out = d_dim * 3, .k_size = 1 },
            .out = try self.packConv(sf, io, o_p),
        };
    }
};
