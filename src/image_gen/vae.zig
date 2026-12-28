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

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;
const TensorInfo = weights.safetensors.TensorInfo;
const KernelFns = root.KernelFns;
const alignUp = root.alignUp;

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

    /// Estimates peak GPU VRAM bytes required by `decodeBatch` for `(h_lat, w_lat)` (`#177`).
    pub fn estimateDecodeVramBytes(self: *const QwenImage21Vae, h_lat: u32, w_lat: u32) u64 {
        const h_img: u32 = h_lat * 16;
        const w_img: u32 = w_lat * 16;
        const peak_elems: u64 = @max(
            @as(u64, h_img) * w_img * 288,
            @as(u64, h_lat) * w_lat * 3456,
        );
        const buf_bytes: u64 = alignUp(peak_elems * @sizeOf(f32), 256);
        const stage_save_elems: u64 = @as(u64, h_lat * 8) * (w_lat * 8) * 576;
        const stage_save_bytes: u64 = alignUp(@max(stage_save_elems, @as(u64, h_lat * 4) * (w_lat * 4) * 1152) * @sizeOf(f32), 256);
        const w_bytes = alignUp(self.dec.total_bytes, 256);
        return w_bytes + buf_bytes * 3 + stage_save_bytes;
    }

    /// Decode a batch of latents (`[h_lat, w_lat, 64]` f32 each) in ONE VRAM allocation & ONE
    /// decoder weight upload (`#112`). Frees 100% of VRAM before returning.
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
        if (latents.len == 0) return error.InvalidVaeShape;
        const expected = @as(usize, h_lat) * w_lat * self.z_dim;
        for (latents) |z_nhwc| {
            if (z_nhwc.len != expected) return error.InvalidVaeShape;
        }

        const h_img: u32 = h_lat * 16;
        const w_img: u32 = w_lat * 16;

        // Scratch layout: 3 activation buffers sized for peak intermediate + stage shortcut.
        // Peak at Stage 3 upsample / Stage 4 ResBlock 0 input (16x, 288 ch): H_img * W_img * 288 floats.
        const peak_elems: u64 = @max(
            @as(u64, h_img) * w_img * 288,
            @as(u64, h_lat) * w_lat * 3456, // middle.1 QKV (3 * 1152)
        );
        const buf_bytes: u64 = alignUp(peak_elems * @sizeOf(f32), 256);
        const stage_save_elems: u64 = @as(u64, h_lat * 8) * (w_lat * 8) * 576; // largest input to UpStage (Stage 3: 8x, 576 ch)
        const stage_save_bytes: u64 = alignUp(@max(stage_save_elems, @as(u64, h_lat * 4) * (w_lat * 4) * 1152) * @sizeOf(f32), 256);

        const w_bytes = alignUp(self.dec.total_bytes, 256);
        const scratch_bytes = buf_bytes * 3 + stage_save_bytes;
        const total_vram = w_bytes + scratch_bytes;

        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, total_vram);

        const arena_dev = try cuda.memory.alloc(total_vram);
        defer cuda.memory.free(arena_dev) catch |err| log.warn("vae decode arena free failed: {t}", .{err});

        const w_dev = arena_dev;
        const buf_a = arena_dev + w_bytes;
        const buf_b = buf_a + buf_bytes;
        const buf_c = buf_b + buf_bytes;
        const buf_stage = buf_c + buf_bytes;

        try self.uploadPack(gpa, io, &self.pinned_dec, self.dec.ops, self.dec.total_bytes, w_dev);

        const outs = try gpa.alloc([]f32, latents.len);
        var completed: usize = 0;
        errdefer {
            for (outs[0..completed]) |o| gpa.free(o);
            gpa.free(outs);
        }

        for (latents, 0..) |z_nhwc, idx| {
            // Upload latent -> buf_a, conv2 -> buf_b, conv1 -> buf_a
            try cuda.memory.copyHtoD(buf_a, std.mem.sliceAsBytes(z_nhwc));
            try launchConv(fns, w_dev, self.dec.conv2, buf_a, 0, buf_b, h_lat, w_lat, h_lat, w_lat, 1, false, stream);
            try launchConv(fns, w_dev, self.dec.conv1, buf_b, 0, buf_a, h_lat, w_lat, h_lat, w_lat, 1, false, stream);

            // Middle: ResBlock0 -> AttentionBlock -> ResBlock2 (all in buf_a)
            try launchResBlock(fns, w_dev, self.dec.mid_res0, buf_a, buf_b, buf_c, h_lat, w_lat, stream);
            try launchMidAttn(fns, w_dev, self.dec.mid_attn, buf_a, buf_b, buf_c, h_lat, w_lat, stream);
            try launchResBlock(fns, w_dev, self.dec.mid_res2, buf_a, buf_b, buf_c, h_lat, w_lat, stream);

            // 5 Upsample stages (4x spatial 2x upsample = 16x total)
            var cur_h: u32 = h_lat;
            var cur_w: u32 = w_lat;
            for (self.dec.stages) |st| {
                const has_up = st.resample != null;
                if (has_up) {
                    const save_bytes = @as(usize, cur_h) * cur_w * st.in_dim * @sizeOf(f32);
                    try cuda.memory.copyDtoDAsync(buf_stage, buf_a, save_bytes, stream);
                }
                for (st.res) |rb| {
                    try launchResBlock(fns, w_dev, rb, buf_a, buf_b, buf_c, cur_h, cur_w, stream);
                }
                if (st.resample) |rc| {
                    const next_h = cur_h * 2;
                    const next_w = cur_w * 2;
                    try launchUpsample2x(fns, buf_a, buf_b, cur_h, cur_w, st.out_dim, stream);
                    try launchConv(fns, w_dev, rc, buf_b, 0, buf_a, next_h, next_w, next_h, next_w, 1, false, stream);
                    try launchDupUpAdd(fns, buf_stage, buf_a, cur_h, cur_w, st.in_dim, st.out_dim, st.factor_t, stream);
                    cur_h = next_h;
                    cur_w = next_w;
                }
            }

            // Head: RMSNorm + SiLU -> Conv3x3(144 -> 4)
            try launchRmsNormSilu(fns, w_dev + self.dec.head_norm_g, buf_a, buf_b, cur_h * cur_w, 144, true, stream);
            try launchConv(fns, w_dev, self.dec.head_conv, buf_b, 0, buf_a, cur_h, cur_w, cur_h, cur_w, 1, false, stream);

            if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
            const out = try gpa.alloc(f32, @as(usize, h_img) * w_img * self.img_channels);
            errdefer gpa.free(out);
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), buf_a);
            outs[idx] = out;
            completed = idx + 1;
        }
        return outs;
    }

    /// Encode RGBA image `img_nhwc` (`[h_img, w_img, 4]` f32 in `[-1, 1]`, `h_img, w_img`
    /// multiples of 16) into latent `mu` (`[h_img / 16, w_img / 16, 64]` f32). Frees 100% of VRAM before returning.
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
        if (h_img % 16 != 0 or w_img % 16 != 0) return error.InvalidVaeShape;
        const expected = @as(usize, h_img) * w_img * self.img_channels;
        if (img_nhwc.len != expected) return error.InvalidVaeShape;

        const h_lat: u32 = h_img / 16;
        const w_lat: u32 = w_img / 16;

        // Peak at Stage 0 (1x, 96 ch) = H_img * W_img * 96 floats.
        const peak_elems: u64 = @max(
            @as(u64, h_img) * w_img * 96,
            @as(u64, h_lat) * w_lat * 2304, // middle.1 QKV (3 * 768)
        );
        const buf_bytes: u64 = alignUp(peak_elems * @sizeOf(f32), 256);

        const w_bytes = alignUp(self.enc.total_bytes, 256);
        const total_vram = w_bytes + buf_bytes * 4;

        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, total_vram);

        const arena_dev = try cuda.memory.alloc(total_vram);
        defer cuda.memory.free(arena_dev) catch |err| log.warn("vae encode arena free failed: {t}", .{err});

        const w_dev = arena_dev;
        const buf_a = arena_dev + w_bytes;
        const buf_b = buf_a + buf_bytes;
        const buf_c = buf_b + buf_bytes;
        const buf_stage = buf_c + buf_bytes;

        try self.uploadPack(gpa, io, &self.pinned_enc, self.enc.ops, self.enc.total_bytes, w_dev);

        // Upload RGBA -> buf_b, conv1(4 -> 96) -> buf_a
        try cuda.memory.copyHtoD(buf_b, std.mem.sliceAsBytes(img_nhwc));
        try launchConv(fns, w_dev, self.enc.conv1, buf_b, 0, buf_a, h_img, w_img, h_img, w_img, 1, false, stream);

        // 5 Downsample stages (4x spatial 2x downsample = 16x total)
        var cur_h: u32 = h_img;
        var cur_w: u32 = w_img;
        for (self.enc.stages) |st| {
            const save_bytes = @as(usize, cur_h) * cur_w * st.in_dim * @sizeOf(f32);
            try cuda.memory.copyDtoDAsync(buf_stage, buf_a, save_bytes, stream);
            for (st.res) |rb| {
                try launchResBlock(fns, w_dev, rb, buf_a, buf_b, buf_c, cur_h, cur_w, stream);
            }
            const next_h = cur_h / st.factor_s;
            const next_w = cur_w / st.factor_s;
            if (st.resample) |rc| {
                try launchConv(fns, w_dev, rc, buf_a, 0, buf_b, cur_h, cur_w, next_h, next_w, 2, false, stream);
                const out_bytes = @as(usize, next_h) * next_w * st.out_dim * @sizeOf(f32);
                try cuda.memory.copyDtoDAsync(buf_a, buf_b, out_bytes, stream);
            }
            try launchAvgDownAdd(fns, buf_stage, buf_a, cur_h, cur_w, st.in_dim, st.out_dim, st.factor_t, st.factor_s, stream);
            cur_h = next_h;
            cur_w = next_w;
        }

        // Middle: ResBlock0 -> AttentionBlock -> ResBlock2
        try launchResBlock(fns, w_dev, self.enc.mid_res0, buf_a, buf_b, buf_c, cur_h, cur_w, stream);
        try launchMidAttn(fns, w_dev, self.enc.mid_attn, buf_a, buf_b, buf_c, cur_h, cur_w, stream);
        try launchResBlock(fns, w_dev, self.enc.mid_res2, buf_a, buf_b, buf_c, cur_h, cur_w, stream);

        // Head: RMSNorm + SiLU -> Conv3x3(768 -> 128) -> conv1_mu(128 -> 64)
        try launchRmsNormSilu(fns, w_dev + self.enc.head_norm_g, buf_a, buf_b, cur_h * cur_w, 768, true, stream);
        try launchConv(fns, w_dev, self.enc.head_conv, buf_b, 0, buf_a, cur_h, cur_w, cur_h, cur_w, 1, false, stream);
        try launchConv(fns, w_dev, self.enc.post_conv1_mu, buf_a, 0, buf_b, cur_h, cur_w, cur_h, cur_w, 1, false, stream);

        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        const out = try gpa.alloc(f32, @as(usize, h_lat) * w_lat * self.z_dim);
        errdefer gpa.free(out);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), buf_b);
        return out;
    }

    fn uploadPack(
        self: *const QwenImage21Vae,
        gpa: Allocator,
        io: std.Io,
        cache_slot: *?cuda.memory.HostBuffer,
        ops: []const PackOp,
        total_bytes: u64,
        dst_dev: DevicePtr,
    ) Error!void {
        if (cache_slot.* == null) {
            const buf = try cuda.memory.hostAlloc(@intCast(total_bytes), .{});
            errdefer cuda.memory.freeHost(buf) catch |err| log.warn("vae freeHost on err failed: {t}", .{err});
            try populatePackBuffer(&self.sf, gpa, io, ops, buf);
            cache_slot.* = buf;
        }
        try cuda.memory.copyHtoD(dst_dev, cache_slot.*.?);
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

    fn deinit(self: *PackBuilder) void {
        self.ops.deinit(self.gpa);
    }

    fn addVecF32(self: *PackBuilder, name: []const u8, n_elems: u32) Error!u64 {
        const info = try self.sf.get(name);
        if (info.numel() < n_elems) return error.InvalidVaeShape;
        const dst = alignUp(self.cur, 256);
        self.cur = alignUp(dst + @as(u64, n_elems) * @sizeOf(f32), 256);
        try self.ops.append(self.gpa, .{ .vec_f32 = .{ .info = info, .dst_off = dst, .n_elems = n_elems } });
        return dst;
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
        const b_dst = try self.addVecF32(b_name, c_out);
        return .{ .w = w_dst, .b = b_dst, .c_in = c_in, .c_out = c_out, .k_size = k_size };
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

    const conv2 = try b.addConv("conv2.weight", "conv2.bias", z_dim, z_dim, 1);
    const conv1 = try b.addConv("decoder.conv1.weight", "decoder.conv1.bias", z_dim, 1152, 3);
    const mid_res0 = try b.addResBlock("decoder.middle.0", 1152, 1152);
    const mid_attn = try b.addMidAttn("decoder.middle.1", 1152);
    const mid_res2 = try b.addResBlock("decoder.middle.2", 1152, 1152);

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
    }

    const head_norm_g = try b.addVecF32("decoder.head.0.gamma", 144);
    const head_conv = try b.addConv("decoder.head.2.weight", "decoder.head.2.bias", 144, img_channels, 3);

    return .{
        .conv2 = conv2,
        .conv1 = conv1,
        .mid_res0 = mid_res0,
        .mid_attn = mid_attn,
        .mid_res2 = mid_res2,
        .stages = stages,
        .head_norm_g = head_norm_g,
        .head_conv = head_conv,
        .total_bytes = b.cur,
        .ops = try b.ops.toOwnedSlice(gpa),
    };
}

fn buildEncoderLayout(gpa: Allocator, sf: *const SafetensorsFile, z_dim: u32, img_channels: u32) Error!EncoderLayout {
    var b: PackBuilder = .{ .sf = sf, .gpa = gpa };
    errdefer b.deinit();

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
    }

    const mid_res0 = try b.addResBlock("encoder.middle.0", 768, 768);
    const mid_attn = try b.addMidAttn("encoder.middle.1", 768);
    const mid_res2 = try b.addResBlock("encoder.middle.2", 768, 768);
    const head_norm_g = try b.addVecF32("encoder.head.0.gamma", 768);
    const head_conv = try b.addConv("encoder.head.2.weight", "encoder.head.2.bias", 768, z_dim * 2, 3);
    // Only pack first `z_dim` (64) output rows of `conv1` (the posterior mean `mu`).
    const post_conv1_mu = try b.addConv("conv1.weight", "conv1.bias", z_dim * 2, z_dim, 1);

    return .{
        .conv1 = conv1,
        .stages = stages,
        .mid_res0 = mid_res0,
        .mid_attn = mid_attn,
        .mid_res2 = mid_res2,
        .head_norm_g = head_norm_g,
        .head_conv = head_conv,
        .post_conv1_mu = post_conv1_mu,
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
