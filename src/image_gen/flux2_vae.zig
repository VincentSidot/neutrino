//! Ephemeral pure-Zig GPU `Flux.2` / `Ideogram 4.6` 32-channel `AutoencoderKL` VAE (`#83` Lot 5b).
//!
//! Holds **0 MiB VRAM at rest**: `open()` parses the Safetensors header and reads
//! only the 1 KiB `bn.running_mean` / `bn.running_var` buffers. Decoder (`~100 MiB`
//! packed BF16) and encoder (`~68 MiB` packed BF16) are lazily packed into pinned
//! host mirrors on first use, streamed onto temporary GPU VRAM under
//! `vram_ceiling_bytes`, executed via `HMMA.16816` implicit-GEMM convolutions +
//! `vaeGroupNorm32Silu`, and immediately freed before returning.

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const weights = @import("weights");
const root = @import("root.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;
const KernelFns = root.KernelFns;

/// Hard card-wide VRAM ceiling (`22 GiB`) matching `AGENTS.md`.
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;
/// Batch-norm epsilon matching `comfy/ldm/models/autoencoder.py` (`self.bn_eps = 1e-4`).
pub const bn_eps: f32 = 1e-4;

/// Errors returned by `Flux2Vae`.
pub const Error = error{
    InvalidVaeShape,
    VramLimitExceeded,
    OutOfMemory,
} || cuda.Error || weights.safetensors.Error;

const ConvOffsets = struct {
    w: u64,
    b: u64,
    c_in: u32,
    c_out: u32,
    k_size: u32,
};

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
    /// in ONE VRAM allocation & ONE decoder weight upload (`#112`). Leaves **0 MiB** VRAM on return.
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
        if (latents.len == 0) return error.InvalidVaeShape;
        const n_lat_pix: usize = @as(usize, h_lat) * w_lat;
        for (latents) |z_nchw| {
            if (z_nchw.len != n_lat_pix * 128) return error.InvalidVaeShape;
        }

        try self.ensureDecoderPacked(gpa, io);
        const layout = self.dec_layout.?;
        const host_blob = self.dec_host.?;

        const h0: u32 = h_lat * 2;
        const w0: u32 = w_lat * 2;
        const z_unpatched = try gpa.alloc(f32, @as(usize, h0) * w0 * 32);
        defer gpa.free(z_unpatched);

        // Allocate ephemeral weight + activation arena ONCE under card VRAM ceiling.
        const h_img: u32 = h_lat * 16;
        const w_img: u32 = w_lat * 16;
        // Peak buffer: up_blocks.3 input `[h_img, w_img, 256]` (1.0 GiB at 1024x1024).
        const buf_elems: u64 = @max(@as(u64, h_img) * w_img * 256, @as(u64, h0) * w0 * 1536);
        const buf_bytes: u64 = alignUp(buf_elems * @sizeOf(f32), 256);
        const w_bytes: u64 = alignUp(layout.total_bytes, 256);
        const stats_bytes: u64 = 256;
        const total_vram: u64 = w_bytes + 3 * buf_bytes + stats_bytes;
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, total_vram);

        const arena = try cuda.memory.alloc(total_vram);
        defer cuda.memory.free(arena) catch |err| log.warn("flux2_vae dec arena free failed: {t}", .{err});

        const w_dev = arena;
        const a_base = arena + w_bytes;
        const b_base = a_base + buf_bytes;
        const c_dev = b_base + buf_bytes;
        const gn_stats = c_dev + buf_bytes;

        try cuda.memory.copyHtoD(w_dev, host_blob);

        const outs = try gpa.alloc([]f32, latents.len);
        var completed: usize = 0;
        errdefer {
            for (outs[0..completed]) |o| gpa.free(o);
            gpa.free(outs);
        }

        for (latents, 0..) |z_nchw, idx| {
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

            var a_dev = a_base;
            var b_dev = b_base;
            try cuda.memory.copyHtoD(a_dev, std.mem.sliceAsBytes(z_unpatched));

            var cur_h: u32 = h0;
            var cur_w: u32 = w0;

            // 2. post_quant_conv (1x1: 32 -> 32) + conv_in (3x3: 32 -> 512)
            try launchConv(fns, a_dev, w_dev, layout.post_quant_conv, 0, b_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, stream);
            try launchConv(fns, b_dev, w_dev, layout.conv_in, 0, a_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, stream);

            // 3. mid_block: res0 -> attn -> res1
            try runResBlock(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, layout.mid_res0, cur_h, cur_w, stream);
            std.mem.swap(DevicePtr, &a_dev, &b_dev);
            try runMidAttn(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, layout.mid_attn, cur_h, cur_w, stream);
            try runResBlock(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, layout.mid_res1, cur_h, cur_w, stream);
            std.mem.swap(DevicePtr, &a_dev, &b_dev);

            // 4. 4 up_blocks (512 -> 512 -> 256 -> 128)
            for (layout.up) |ub| {
                for (ub.res) |rb| {
                    try runResBlock(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, rb, cur_h, cur_w, stream);
                    std.mem.swap(DevicePtr, &a_dev, &b_dev);
                }
                if (ub.upsample) |up_conv| {
                    try cuda.launch(fns.vae_upsample_2x, .{
                        .grid = .{ .x = (cur_h * 2 * cur_w * 2 * ub.c_out + 255) / 256 },
                        .block = .{ .x = 256 },
                        .stream = stream,
                    }, .{ a_dev, b_dev, cur_h, cur_w, ub.c_out });
                    cur_h *= 2;
                    cur_w *= 2;
                    try launchConv(fns, b_dev, w_dev, up_conv, 0, a_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, stream);
                }
            }

            // 5. conv_norm_out (GN32+SiLU, 128) -> conv_out (3x3: 128 -> 3)
            try launchGn32(fns, a_dev, gn_stats, w_dev, layout.norm_out, b_dev, cur_h * cur_w, 128, 1, stream);
            try launchConv(fns, b_dev, w_dev, layout.conv_out, 0, a_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, stream);

            if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();

            const rgb_out = try gpa.alloc(f32, @as(usize, h_img) * w_img * 3);
            errdefer gpa.free(rgb_out);
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(rgb_out), a_dev);
            for (rgb_out) |*v| {
                v.* = std.math.clamp((v.* + 1.0) * 0.5, 0.0, 1.0);
            }
            outs[idx] = rgb_out;
            completed = idx + 1;
        }
        return outs;
    }

    /// Ephemerally encode RGB f32 `[h_img, w_img, 3]` in `[0, 1]` into Flux.2 BN-normalized
    /// latent `z_nchw` (`[128, h_img/16, w_img/16]`). Leaves **0 MiB** GPU VRAM allocated.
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
        if (h_img == 0 or w_img == 0 or (h_img % 16) != 0 or (w_img % 16) != 0) return error.InvalidVaeShape;
        const n_pix: usize = @as(usize, h_img) * w_img;
        if (rgb_01.len != n_pix * 3) return error.InvalidVaeShape;

        try self.ensureEncoderPacked(gpa, io);
        const layout = self.enc_layout.?;
        const host_blob = self.enc_host.?;

        const rgb_m11 = try gpa.alloc(f32, n_pix * 3);
        defer gpa.free(rgb_m11);
        for (rgb_01, 0..) |v, i| rgb_m11[i] = v * 2.0 - 1.0;

        // Peak buffer: down_blocks.0 `[h_img, w_img, 128]` (512 MiB at 1024x1024).
        const h_mid: u32 = h_img / 8;
        const w_mid: u32 = w_img / 8;
        const buf_elems: u64 = @max(@as(u64, h_img) * w_img * 128, @as(u64, h_mid) * w_mid * 1536);
        const buf_bytes: u64 = alignUp(buf_elems * @sizeOf(f32), 256);
        const w_bytes: u64 = alignUp(layout.total_bytes, 256);
        const stats_bytes: u64 = 256;
        const total_vram: u64 = w_bytes + 3 * buf_bytes + stats_bytes;
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, total_vram);

        const arena = try cuda.memory.alloc(total_vram);
        defer cuda.memory.free(arena) catch |err| log.warn("flux2_vae enc arena free failed: {t}", .{err});

        const w_dev = arena;
        var a_dev = arena + w_bytes;
        var b_dev = a_dev + buf_bytes;
        const c_dev = b_dev + buf_bytes;
        const gn_stats = c_dev + buf_bytes;

        try cuda.memory.copyHtoD(w_dev, host_blob);
        try cuda.memory.copyHtoD(b_dev, std.mem.sliceAsBytes(rgb_m11));

        var cur_h: u32 = h_img;
        var cur_w: u32 = w_img;

        // 1. conv_in (3x3: 3 -> 128)
        try launchConv(fns, b_dev, w_dev, layout.conv_in, 0, a_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, stream);

        // 2. 4 down_blocks (128 -> 256 -> 512 -> 512)
        for (layout.down) |db| {
            for (db.res) |rb| {
                try runResBlock(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, rb, cur_h, cur_w, stream);
                std.mem.swap(DevicePtr, &a_dev, &b_dev);
            }
            if (db.downsample) |ds_conv| {
                const next_h = cur_h / 2;
                const next_w = cur_w / 2;
                try launchConv(fns, a_dev, w_dev, ds_conv, 0, b_dev, cur_h, cur_w, next_h, next_w, 2, 0, stream);
                std.mem.swap(DevicePtr, &a_dev, &b_dev);
                cur_h = next_h;
                cur_w = next_w;
            }
        }

        // 3. mid_block: res0 -> attn -> res1
        try runResBlock(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, layout.mid_res0, cur_h, cur_w, stream);
        std.mem.swap(DevicePtr, &a_dev, &b_dev);
        try runMidAttn(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, layout.mid_attn, cur_h, cur_w, stream);
        try runResBlock(fns, a_dev, b_dev, c_dev, gn_stats, w_dev, layout.mid_res1, cur_h, cur_w, stream);
        std.mem.swap(DevicePtr, &a_dev, &b_dev);

        // 4. conv_norm_out (GN32+SiLU, 512) -> conv_out (3x3: 512 -> 64) -> quant_conv (1x1: 64 -> 64)
        try launchGn32(fns, a_dev, gn_stats, w_dev, layout.norm_out, b_dev, cur_h * cur_w, 512, 1, stream);
        try launchConv(fns, b_dev, w_dev, layout.conv_out, 0, a_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, stream);
        try launchConv(fns, a_dev, w_dev, layout.quant_conv, 0, b_dev, cur_h, cur_w, cur_h, cur_w, 1, 0, stream);

        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();

        const moments = try gpa.alloc(f32, @as(usize, cur_h) * cur_w * 64);
        defer gpa.free(moments);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(moments), b_dev);

        // 5. Take mean (first 32 channels), 2x2 patchify -> `[128, h_lat, w_lat]`, apply BN.
        const h_lat: u32 = h_img / 16;
        const w_lat: u32 = w_img / 16;
        const n_lat_pix: usize = @as(usize, h_lat) * w_lat;
        const z_out = try gpa.alloc(f32, n_lat_pix * 128);
        errdefer gpa.free(z_out);

        for (0..32) |c| {
            for (0..2) |pi| {
                for (0..2) |pj| {
                    const ch128 = (c * 2 + pi) * 2 + pj;
                    const inv_s = 1.0 / self.bn_std[ch128];
                    const m = self.bn_mean[ch128];
                    const dst_plane = z_out[ch128 * n_lat_pix ..][0..n_lat_pix];
                    for (0..h_lat) |i| {
                        const sy = i * 2 + pi;
                        for (0..w_lat) |j| {
                            const sx = j * 2 + pj;
                            const val = moments[(sy * cur_w + sx) * 64 + c];
                            dst_plane[i * w_lat + j] = (val - m) * inv_s;
                        }
                    }
                }
            }
        }
        return z_out;
    }

    fn ensureDecoderPacked(self: *Flux2Vae, gpa: Allocator, io: std.Io) Error!void {
        if (self.dec_host != null) return;

        var pb = PackBuilder.init(gpa);
        defer pb.deinit();

        const post_quant_conv = try pb.packConv(&self.sf, io, "post_quant_conv");
        const conv_in = try pb.packConv(&self.sf, io, "decoder.conv_in");
        const mid_res0 = try pb.packResBlock(&self.sf, io, "decoder.mid_block.resnets.0");
        const mid_attn = try pb.packMidAttn(&self.sf, io, "decoder.mid_block.attentions.0");
        const mid_res1 = try pb.packResBlock(&self.sf, io, "decoder.mid_block.resnets.1");

        const up_in = [4]u32{ 512, 512, 512, 256 };
        const up_out = [4]u32{ 512, 512, 256, 128 };
        var up: [4]UpBlockOffsets = undefined;
        for (0..4) |s| {
            var res: [3]ResBlockOffsets = undefined;
            for (0..3) |r| {
                var pbuf: [96]u8 = undefined;
                const pfx = std.mem.print(&pbuf, "decoder.up_blocks.{d}.resnets.{d}", .{ s, r }) catch return error.InvalidVaeShape;
                res[r] = try pb.packResBlock(&self.sf, io, pfx);
            }
            var upsample: ?ConvOffsets = null;
            if (s < 3) {
                var ubuf: [96]u8 = undefined;
                const upfx = std.mem.print(&ubuf, "decoder.up_blocks.{d}.upsamplers.0.conv", .{s}) catch return error.InvalidVaeShape;
                upsample = try pb.packConv(&self.sf, io, upfx);
            }
            up[s] = .{ .c_in = up_in[s], .c_out = up_out[s], .res = res, .upsample = upsample };
        }

        const norm_out = try pb.packGn(&self.sf, io, "decoder.conv_norm_out");
        const conv_out = try pb.packConv(&self.sf, io, "decoder.conv_out");

        const total_bytes = pb.buf.items.len;
        const host = try cuda.memory.allocHost(total_bytes);
        @memcpy(host, pb.buf.items);
        self.dec_host = host;
        self.dec_layout = .{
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

        const conv_in = try pb.packConv(&self.sf, io, "encoder.conv_in");

        const dn_in = [4]u32{ 128, 128, 256, 512 };
        const dn_out = [4]u32{ 128, 256, 512, 512 };
        var down: [4]DownBlockOffsets = undefined;
        for (0..4) |s| {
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
        }

        const mid_res0 = try pb.packResBlock(&self.sf, io, "encoder.mid_block.resnets.0");
        const mid_attn = try pb.packMidAttn(&self.sf, io, "encoder.mid_block.attentions.0");
        const mid_res1 = try pb.packResBlock(&self.sf, io, "encoder.mid_block.resnets.1");
        const norm_out = try pb.packGn(&self.sf, io, "encoder.conv_norm_out");
        const conv_out = try pb.packConv(&self.sf, io, "encoder.conv_out");
        const quant_conv = try pb.packConv(&self.sf, io, "quant_conv");

        const total_bytes = pb.buf.items.len;
        const host = try cuda.memory.allocHost(total_bytes);
        @memcpy(host, pb.buf.items);
        self.enc_host = host;
        self.enc_layout = .{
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

// ============================================================================
// GPU Dispatch Helpers
// ============================================================================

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

    fn init(gpa: Allocator) PackBuilder {
        return .{ .gpa = gpa };
    }

    fn deinit(self: *PackBuilder) void {
        self.buf.deinit(self.gpa);
    }

    fn appendAligned(self: *PackBuilder, data: []const u8, align_bytes: usize) Error!u64 {
        const cur = self.buf.items.len;
        const pad = (align_bytes - (cur % align_bytes)) % align_bytes;
        if (pad > 0) try self.buf.appendNTimes(self.gpa, 0, pad);
        const off: u64 = self.buf.items.len;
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

        const c_in_pad: usize = (c_in + 15) & ~@as(usize, 15);
        const packed_bf16 = try self.gpa.alloc(u16, @as(usize, c_out) * n_taps * c_in_pad);
        defer self.gpa.free(packed_bf16);
        @memset(packed_bf16, 0);

        for (0..c_out) |co| {
            for (0..c_in) |ci| {
                for (0..n_taps) |tap| {
                    const src_idx = (co * c_in + ci) * n_taps + tap;
                    const dst_idx = (co * n_taps + tap) * c_in_pad + ci;
                    packed_bf16[dst_idx] = readScalarBf16(wti.dtype, raw, src_idx);
                }
            }
        }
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
                    w_packed[(pi * d_dim + co) * c_in_pad + ci] = readScalarBf16(wti.dtype, wraw, co * d_dim + ci);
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

fn readScalarBf16(dtype: weights.safetensors.DType, raw: []const u8, idx: usize) u16 {
    return switch (dtype) {
        .bf16 => std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little),
        .f32 => f32ToBf16(@bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little))),
        .f16 => f32ToBf16(@floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little))))),
        .i8, .u8, .i16, .i32, .i64 => 0,
    };
}

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% (0x7fff + lsb)) >> 16);
}

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}
