//! High-level GA102 live continuous vision stream (`#82`):
//! NVDEC hardware bitstream decode -> OFA hardware optical flow motion gating ->
//! fused GPU bilinear resize/ROI crop/Qwen3-VL normalize -> ephemeral `VisionEncoder`.
//!
//! Holds **0 MiB VRAM at rest**: `LiveVisionStream.init()` allocates zero GPU
//! resources, `activateGpu()` lazily initializes NVDEC/OFA under `vram_ceiling_bytes`
//! and `cuda.transfer.ResourceHook`, and `evictFromGpu()` / `deinit()` tears down
//! 100% of device surfaces.

const std = @import("std");
const log = std.log.scoped(.vision_stream);
const cuda = @import("cuda");
const image = @import("image.zig");
const encoder = @import("encoder.zig");
const ofa = @import("ofa.zig");
const nvdec = @import("nvdec.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const ResourceHook = cuda.transfer.ResourceHook;

/// YUV -> RGB color matrix selector matching `src/vision/kernels.zig`.
pub const ColorMatrix = encoder.ColorMatrix;

/// Errors returned by `LiveVisionStream` and CPU resize/normalize reference helpers.
pub const Error = error{
    InvalidDimensions,
    InvalidBufferSize,
    InvalidRoi,
    NvdecNotConfigured,
} || encoder.Error || ofa.Error || nvdec.Error;

// ============================================================================
// Exact CPU Twins for `visionNv12ResizeNormalizeQwen3Vl` & `visionRgbResizeNormalizeQwen3Vl`
// ============================================================================

inline fn bilerp4Cpu(v00: f32, v01: f32, v10: f32, v11: f32, wx: f32, wy: f32) f32 {
    const top = @mulAdd(f32, v01 - v00, wx, v00);
    const bot = @mulAdd(f32, v11 - v10, wx, v10);
    return @mulAdd(f32, bot - top, wy, top);
}

/// Exact CPU twin of `yuvToRgb255` in `src/vision/kernels.zig`.
/// Converts `(y, u, v)` into clamped `[0.0, 255.0]` RGB triples.
pub fn yuvToRgb255Cpu(y_val: f32, u_val: f32, v_val: f32, color_matrix: ColorMatrix) [3]f32 {
    const d = u_val - 128.0;
    const e = v_val - 128.0;
    var r: f32 = undefined;
    var g: f32 = undefined;
    var b: f32 = undefined;
    switch (color_matrix) {
        .bt709_limited => {
            const c = (y_val - 16.0) * 1.16438356;
            r = @mulAdd(f32, 1.79274107, e, c);
            g = @mulAdd(f32, -0.53290933, e, @mulAdd(f32, -0.21324861, d, c));
            b = @mulAdd(f32, 2.11240179, d, c);
        },
        .bt601_limited => {
            const c = (y_val - 16.0) * 1.16438356;
            r = @mulAdd(f32, 1.59602678, e, c);
            g = @mulAdd(f32, -0.81296765, e, @mulAdd(f32, -0.39176229, d, c));
            b = @mulAdd(f32, 2.01723214, d, c);
        },
        .bt709_full => {
            r = @mulAdd(f32, 1.5748, e, y_val);
            g = @mulAdd(f32, -0.46812427, e, @mulAdd(f32, -0.18732427, d, y_val));
            b = @mulAdd(f32, 1.8556, d, y_val);
        },
        .bt601_full => {
            r = @mulAdd(f32, 1.402, e, y_val);
            g = @mulAdd(f32, -0.71413629, e, @mulAdd(f32, -0.34413629, d, y_val));
            b = @mulAdd(f32, 1.772, d, y_val);
        },
    }
    return .{
        std.math.clamp(r, 0.0, 255.0),
        std.math.clamp(g, 0.0, 255.0),
        std.math.clamp(b, 0.0, 255.0),
    };
}

/// Exact CPU twin of `visionNv12ResizeNormalizeQwen3Vl` in `src/vision/kernels.zig`.
/// Writes planar `[3, out_h, out_w]` F32 pixels into caller-provided `dst_chw`
/// (zero heap allocations).
pub fn nv12ResizeNormalizeCpu(
    y_plane: []const u8,
    uv_plane: []const u8,
    src_w: u32,
    src_h: u32,
    y_pitch: u32,
    uv_pitch: u32,
    roi: ?ofa.RoiBox,
    out_w: u32,
    out_h: u32,
    opts: image.PreprocessOpts,
    color_matrix: ColorMatrix,
    dst_chw: []f32,
) Error!void {
    if (src_w < 2 or src_h < 2 or out_w == 0 or out_h == 0) return error.InvalidDimensions;
    if (y_pitch < src_w or uv_pitch < src_w) return error.InvalidDimensions;

    const cw: u32 = @max(@as(u32, 1), src_w >> 1);
    const ch: u32 = @max(@as(u32, 1), src_h >> 1);
    if (y_plane.len < @as(usize, y_pitch) * src_h) return error.InvalidBufferSize;
    if (uv_plane.len < @as(usize, uv_pitch) * ch) return error.InvalidBufferSize;

    const plane: usize = @as(usize, out_w) * out_h;
    if (dst_chw.len < plane * 3) return error.InvalidBufferSize;

    const rx: u32 = if (roi) |r| r.x else 0;
    const ry: u32 = if (roi) |r| r.y else 0;
    const rw: u32 = if (roi) |r| r.width else src_w;
    const rh: u32 = if (roi) |r| r.height else src_h;
    if (rw == 0 or rh == 0 or rx + rw > src_w or ry + rh > src_h) return error.InvalidRoi;

    const max_rx: f32 = @floatFromInt(rw - 1);
    const max_ry: f32 = @floatFromInt(rh - 1);
    const max_sx: f32 = @floatFromInt(src_w - 1);
    const max_sy: f32 = @floatFromInt(src_h - 1);
    const max_cx: f32 = @floatFromInt(cw - 1);
    const max_cy: f32 = @floatFromInt(ch - 1);

    const inv255: f32 = 1.0 / 255.0;
    const inv_std = [3]f32{ 1.0 / opts.std_dev[0], 1.0 / opts.std_dev[1], 1.0 / opts.std_dev[2] };

    for (0..out_h) |oy_u| {
        const oy: u32 = @intCast(oy_u);
        const fy_rel: f32 = (@as(f32, @floatFromInt(oy)) + 0.5) * (@as(f32, @floatFromInt(rh)) / @as(f32, @floatFromInt(out_h))) - 0.5;
        const sy: f32 = @as(f32, @floatFromInt(ry)) + std.math.clamp(fy_rel, 0.0, max_ry);
        const csy = std.math.clamp(sy, 0.0, max_sy);
        const y0: u32 = @intFromFloat(@floor(csy));
        const y1: u32 = @min(y0 + 1, src_h - 1);
        const wy: f32 = csy - @as(f32, @floatFromInt(y0));
        const y_row0: usize = @as(usize, y0) * y_pitch;
        const y_row1: usize = @as(usize, y1) * y_pitch;

        const cy = std.math.clamp(csy * 0.5 - 0.25, 0.0, max_cy);
        const cy0: u32 = @intFromFloat(@floor(cy));
        const cy1: u32 = @min(cy0 + 1, ch - 1);
        const cwy: f32 = cy - @as(f32, @floatFromInt(cy0));
        const uv_row0: usize = @as(usize, cy0) * uv_pitch;
        const uv_row1: usize = @as(usize, cy1) * uv_pitch;

        for (0..out_w) |ox_u| {
            const ox: u32 = @intCast(ox_u);
            const fx_rel: f32 = (@as(f32, @floatFromInt(ox)) + 0.5) * (@as(f32, @floatFromInt(rw)) / @as(f32, @floatFromInt(out_w))) - 0.5;
            const sx: f32 = @as(f32, @floatFromInt(rx)) + std.math.clamp(fx_rel, 0.0, max_rx);
            const csx = std.math.clamp(sx, 0.0, max_sx);
            const x0: u32 = @intFromFloat(@floor(csx));
            const x1: u32 = @min(x0 + 1, src_w - 1);
            const wx: f32 = csx - @as(f32, @floatFromInt(x0));

            const y_val = bilerp4Cpu(
                @floatFromInt(y_plane[y_row0 + x0]),
                @floatFromInt(y_plane[y_row0 + x1]),
                @floatFromInt(y_plane[y_row1 + x0]),
                @floatFromInt(y_plane[y_row1 + x1]),
                wx,
                wy,
            );

            const cx = std.math.clamp(csx * 0.5 - 0.25, 0.0, max_cx);
            const cx0: u32 = @intFromFloat(@floor(cx));
            const cx1: u32 = @min(cx0 + 1, cw - 1);
            const cwx: f32 = cx - @as(f32, @floatFromInt(cx0));

            const u_val = bilerp4Cpu(
                @floatFromInt(uv_plane[uv_row0 + cx0 * 2]),
                @floatFromInt(uv_plane[uv_row0 + cx1 * 2]),
                @floatFromInt(uv_plane[uv_row1 + cx0 * 2]),
                @floatFromInt(uv_plane[uv_row1 + cx1 * 2]),
                cwx,
                cwy,
            );
            const v_val = bilerp4Cpu(
                @floatFromInt(uv_plane[uv_row0 + cx0 * 2 + 1]),
                @floatFromInt(uv_plane[uv_row0 + cx1 * 2 + 1]),
                @floatFromInt(uv_plane[uv_row1 + cx0 * 2 + 1]),
                @floatFromInt(uv_plane[uv_row1 + cx1 * 2 + 1]),
                cwx,
                cwy,
            );

            const rgb = yuvToRgb255Cpu(y_val, u_val, v_val, color_matrix);
            const idx: usize = oy_u * out_w + ox_u;
            dst_chw[idx] = (@mulAdd(f32, rgb[0], inv255, -opts.mean[0])) * inv_std[0];
            dst_chw[plane + idx] = (@mulAdd(f32, rgb[1], inv255, -opts.mean[1])) * inv_std[1];
            dst_chw[2 * plane + idx] = (@mulAdd(f32, rgb[2], inv255, -opts.mean[2])) * inv_std[2];
        }
    }
}

/// Exact CPU twin of `visionRgbResizeNormalizeQwen3Vl` in `src/vision/kernels.zig`.
/// Writes planar `[3, out_h, out_w]` F32 pixels into caller-provided `dst_chw`
/// (zero heap allocations).
pub fn rgbResizeNormalizeCpu(
    rgb: []const u8,
    src_w: u32,
    src_h: u32,
    src_pitch: u32,
    roi: ?ofa.RoiBox,
    out_w: u32,
    out_h: u32,
    opts: image.PreprocessOpts,
    dst_chw: []f32,
) Error!void {
    if (src_w == 0 or src_h == 0 or out_w == 0 or out_h == 0) return error.InvalidDimensions;
    if (src_pitch < src_w * 3) return error.InvalidDimensions;
    if (rgb.len < @as(usize, src_pitch) * src_h) return error.InvalidBufferSize;

    const plane: usize = @as(usize, out_w) * out_h;
    if (dst_chw.len < plane * 3) return error.InvalidBufferSize;

    const rx: u32 = if (roi) |r| r.x else 0;
    const ry: u32 = if (roi) |r| r.y else 0;
    const rw: u32 = if (roi) |r| r.width else src_w;
    const rh: u32 = if (roi) |r| r.height else src_h;
    if (rw == 0 or rh == 0 or rx + rw > src_w or ry + rh > src_h) return error.InvalidRoi;

    const max_rx: f32 = @floatFromInt(rw - 1);
    const max_ry: f32 = @floatFromInt(rh - 1);
    const max_sx: f32 = @floatFromInt(src_w - 1);
    const max_sy: f32 = @floatFromInt(src_h - 1);

    const inv255: f32 = 1.0 / 255.0;
    const inv_std = [3]f32{ 1.0 / opts.std_dev[0], 1.0 / opts.std_dev[1], 1.0 / opts.std_dev[2] };

    for (0..out_h) |oy_u| {
        const oy: u32 = @intCast(oy_u);
        const fy_rel: f32 = (@as(f32, @floatFromInt(oy)) + 0.5) * (@as(f32, @floatFromInt(rh)) / @as(f32, @floatFromInt(out_h))) - 0.5;
        const sy: f32 = @as(f32, @floatFromInt(ry)) + std.math.clamp(fy_rel, 0.0, max_ry);
        const csy = std.math.clamp(sy, 0.0, max_sy);
        const y0: u32 = @intFromFloat(@floor(csy));
        const y1: u32 = @min(y0 + 1, src_h - 1);
        const wy: f32 = csy - @as(f32, @floatFromInt(y0));
        const row0: usize = @as(usize, y0) * src_pitch;
        const row1: usize = @as(usize, y1) * src_pitch;

        for (0..out_w) |ox_u| {
            const ox: u32 = @intCast(ox_u);
            const fx_rel: f32 = (@as(f32, @floatFromInt(ox)) + 0.5) * (@as(f32, @floatFromInt(rw)) / @as(f32, @floatFromInt(out_w))) - 0.5;
            const sx: f32 = @as(f32, @floatFromInt(rx)) + std.math.clamp(fx_rel, 0.0, max_rx);
            const csx = std.math.clamp(sx, 0.0, max_sx);
            const x0: u32 = @intFromFloat(@floor(csx));
            const x1: u32 = @min(x0 + 1, src_w - 1);
            const wx: f32 = csx - @as(f32, @floatFromInt(x0));

            const p00: usize = row0 + @as(usize, x0) * 3;
            const p01: usize = row0 + @as(usize, x1) * 3;
            const p10: usize = row1 + @as(usize, x0) * 3;
            const p11: usize = row1 + @as(usize, x1) * 3;

            const r = bilerp4Cpu(@floatFromInt(rgb[p00]), @floatFromInt(rgb[p01]), @floatFromInt(rgb[p10]), @floatFromInt(rgb[p11]), wx, wy);
            const g = bilerp4Cpu(@floatFromInt(rgb[p00 + 1]), @floatFromInt(rgb[p01 + 1]), @floatFromInt(rgb[p10 + 1]), @floatFromInt(rgb[p11 + 1]), wx, wy);
            const b = bilerp4Cpu(@floatFromInt(rgb[p00 + 2]), @floatFromInt(rgb[p01 + 2]), @floatFromInt(rgb[p10 + 2]), @floatFromInt(rgb[p11 + 2]), wx, wy);

            const idx: usize = oy_u * out_w + ox_u;
            dst_chw[idx] = (@mulAdd(f32, r, inv255, -opts.mean[0])) * inv_std[0];
            dst_chw[plane + idx] = (@mulAdd(f32, g, inv255, -opts.mean[1])) * inv_std[1];
            dst_chw[2 * plane + idx] = (@mulAdd(f32, b, inv255, -opts.mean[2])) * inv_std[2];
        }
    }
}

// ============================================================================
// High-Level Live Continuous Vision Pipeline (`LiveVisionStream`)
// ============================================================================

/// Configuration for `LiveVisionStream`.
pub const LiveStreamConfig = struct {
    /// Expected input frame width in pixels.
    width: u32,
    /// Expected input frame height in pixels.
    height: u32,
    /// Optional NVDEC bitstream codec (set to `.h264`/`.hevc`/`.jpeg` for compressed streams,
    /// or `null` when feeding already-resident device NV12/RGB frames).
    codec: ?nvdec.VideoCodec = null,
    /// Enable GA102 hardware Optical Flow Accelerator motion gating when available.
    enable_hw_ofa: bool = true,
    /// OFA output block size (default `4x4` pixels per vector).
    ofa_grid_size: ofa.OutputGridSize = .size_4,
    /// OFA speed/quality preset (default `.fast`).
    ofa_perf_level: ofa.PerfLevel = .fast,
    /// Motion gate thresholds, hysteresis, ROI alignment, and idle heartbeat.
    gate: ofa.MotionGateConfig = .{
        .frame_width = 0,
        .frame_height = 0,
    },
    /// Card-wide VRAM ceiling (`22 GiB` default).
    vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes,
};

/// Cumulative runtime telemetry for a `LiveVisionStream`.
pub const StreamStats = struct {
    frames_total: u64 = 0,
    frames_skipped: u64 = 0,
    frames_roi: u64 = 0,
    frames_full: u64 = 0,
    tokens_emitted: u64 = 0,
};

/// Result emitted for one live frame processed through `LiveVisionStream`.
pub const StreamFrameResult = struct {
    frame_index: u64,
    analysis: ofa.MotionAnalysis,
    /// Non-null when `analysis.action != .skip`; caller owns and must call `deinit(gpa)`.
    encoded: ?encoder.EncodedImage,
    /// True if hardware OFA evaluated this frame's motion vectors.
    used_hw_ofa: bool,

    /// Releases any owned visual embeddings.
    pub fn deinit(self: *StreamFrameResult, gpa: Allocator) void {
        if (self.encoded) |*img| img.deinit(gpa);
        self.* = undefined;
    }
};

/// Continuous live vision pipeline orchestrating NVDEC + OFA + `MotionGate` +
/// fused GPU resize/normalize into `VisionEncoder`.
///
/// Guarantees **0 MiB VRAM at rest** prior to `activateGpu()` and after
/// `evictFromGpu()` / `deinit()`.
pub const LiveVisionStream = struct {
    cfg: LiveStreamConfig,
    gate: ofa.MotionGate,
    stats: StreamStats = .{},

    nvdec_session: ?nvdec.NvdecSession = null,
    ofa_session: ?ofa.OfaSession = null,
    ofa_slot: u1 = 0,
    ofa_has_ref: bool = false,

    /// Constructs a live vision stream with **0 MiB VRAM** allocated at rest.
    pub fn init(cfg: LiveStreamConfig) Error!LiveVisionStream {
        if (cfg.width == 0 or cfg.height == 0) return error.InvalidDimensions;
        var gate_cfg = cfg.gate;
        if (gate_cfg.frame_width == 0) gate_cfg.frame_width = cfg.width;
        if (gate_cfg.frame_height == 0) gate_cfg.frame_height = cfg.height;
        gate_cfg.grid_size = cfg.ofa_grid_size.pixels();
        return .{
            .cfg = cfg,
            .gate = ofa.MotionGate.init(gate_cfg),
        };
    }

    /// True if any hardware NVDEC or OFA session is currently holding GPU surfaces.
    pub fn isGpuActive(self: *const LiveVisionStream) bool {
        return self.nvdec_session != null or self.ofa_session != null;
    }

    /// Lazily initializes GA102 NVDEC (if `cfg.codec != null`) and OFA (if
    /// `cfg.enable_hw_ofa` and hardware library is available). Safe to call
    /// multiple times; degrades gracefully if OFA library is unavailable.
    pub fn activateGpu(
        self: *LiveVisionStream,
        gpa: Allocator,
        cuda_ctx: cuda.Context,
        borrow: ?ResourceHook,
    ) Error!void {
        if (self.cfg.codec) |codec| {
            if (self.nvdec_session == null) {
                self.nvdec_session = try nvdec.NvdecSession.init(gpa, cuda_ctx, .{
                    .codec = codec,
                    .vram_ceiling_bytes = self.cfg.vram_ceiling_bytes,
                }, borrow);
            }
        }
        errdefer if (self.nvdec_session) |*dec| {
            dec.deinit(gpa);
            self.nvdec_session = null;
        };

        if (self.cfg.enable_hw_ofa and self.ofa_session == null) {
            if (ofa.OfaSession.init(gpa, cuda_ctx, .{
                .width = self.cfg.width,
                .height = self.cfg.height,
                .grid_size = self.cfg.ofa_grid_size,
                .perf_level = self.cfg.ofa_perf_level,
                .input_format = .nv12,
                .vram_ceiling_bytes = self.cfg.vram_ceiling_bytes,
            }, borrow)) |sess| {
                self.ofa_session = sess;
                self.ofa_slot = 0;
                self.ofa_has_ref = false;
            } else |err| {
                log.warn("OFA hardware init unavailable ({t}); falling back to un-gated full-frame encode", .{err});
            }
        }
    }

    /// Immediately tears down NVDEC and OFA GPU sessions, returning VRAM usage to
    /// **0 MiB at rest** while preserving stream configuration and statistics.
    pub fn evictFromGpu(self: *LiveVisionStream, gpa: Allocator) void {
        if (self.ofa_session) |*sess| {
            sess.deinit(gpa);
            self.ofa_session = null;
        }
        if (self.nvdec_session) |*dec| {
            dec.deinit(gpa);
            self.nvdec_session = null;
        }
        self.ofa_slot = 0;
        self.ofa_has_ref = false;
        self.gate.reset();
    }

    /// Releases all GPU and host resources (`0 MiB` VRAM).
    pub fn deinit(self: *LiveVisionStream, gpa: Allocator) void {
        self.evictFromGpu(gpa);
        self.* = undefined;
    }

    /// Processes a GPU-resident NV12 frame through OFA motion gating and
    /// conditional fused GPU resize/normalize + ephemeral `VisionEncoder`.
    pub fn processDeviceNv12Frame(
        self: *LiveVisionStream,
        gpa: Allocator,
        io: std.Io,
        enc: *encoder.VisionEncoder,
        y_dev: DevicePtr,
        uv_dev: DevicePtr,
        y_pitch: u32,
        uv_pitch: u32,
        color_matrix: ColorMatrix,
        stream: ?cuda.Stream,
        borrow: ?ResourceHook,
    ) Error!StreamFrameResult {
        var used_hw_ofa = false;
        var analysis: ofa.MotionAnalysis = undefined;

        if (self.ofa_session) |*sess| {
            const curr_slot = self.ofa_slot;
            const prev_slot: u1 = curr_slot ^ 1;
            try sess.copyDeviceNv12ToSlot(curr_slot, y_dev, uv_dev, y_pitch, uv_pitch, stream);
            if (self.ofa_has_ref) {
                const flow = try sess.executeAndReadFlow(prev_slot, curr_slot, false, stream);
                analysis = self.gate.evaluate(flow, sess.grid_w, sess.grid_h);
                used_hw_ofa = true;
            } else {
                analysis = self.gate.evaluate(&.{}, 0, 0);
                self.ofa_has_ref = true;
            }
            self.ofa_slot = prev_slot;
        } else {
            // No hardware OFA active: encode full frame cleanly.
            analysis = .{
                .mean_motion_px = 0.0,
                .max_motion_px = 0.0,
                .active_cell_ratio = 1.0,
                .active_cells = 0,
                .total_cells = 0,
                .roi = null,
                .action = .encode_full,
                .reason = .first_frame,
            };
        }

        const frame_idx = self.stats.frames_total;
        self.stats.frames_total += 1;

        var encoded: ?encoder.EncodedImage = null;
        switch (analysis.action) {
            .skip => {
                self.stats.frames_skipped += 1;
            },
            .encode_roi => {
                const img = try enc.encodeDeviceNv12(
                    gpa,
                    io,
                    y_dev,
                    uv_dev,
                    self.cfg.width,
                    self.cfg.height,
                    y_pitch,
                    uv_pitch,
                    analysis.roi,
                    color_matrix,
                    stream,
                    borrow,
                );
                self.stats.frames_roi += 1;
                self.stats.tokens_emitted += img.nTokens();
                encoded = img;
            },
            .encode_full => {
                const img = try enc.encodeDeviceNv12(
                    gpa,
                    io,
                    y_dev,
                    uv_dev,
                    self.cfg.width,
                    self.cfg.height,
                    y_pitch,
                    uv_pitch,
                    null,
                    color_matrix,
                    stream,
                    borrow,
                );
                self.stats.frames_full += 1;
                self.stats.tokens_emitted += img.nTokens();
                encoded = img;
            },
        }

        return .{
            .frame_index = frame_idx,
            .analysis = analysis,
            .encoded = encoded,
            .used_hw_ofa = used_hw_ofa,
        };
    }

    /// Processes a GPU-resident RGB8 frame using an optional external flow grid
    /// (from OFA or synthetic testing) and conditional fused GPU resize/normalize
    /// + ephemeral `VisionEncoder`.
    pub fn processDeviceRgbFrame(
        self: *LiveVisionStream,
        gpa: Allocator,
        io: std.Io,
        enc: *encoder.VisionEncoder,
        rgb_dev: DevicePtr,
        rgb_pitch: u32,
        flow_override: ?struct { vectors: []const ofa.FlowVector, grid_w: u32, grid_h: u32 },
        stream: ?cuda.Stream,
        borrow: ?ResourceHook,
    ) Error!StreamFrameResult {
        const analysis = if (flow_override) |fo|
            self.gate.evaluate(fo.vectors, fo.grid_w, fo.grid_h)
        else
            ofa.MotionAnalysis{
                .mean_motion_px = 0.0,
                .max_motion_px = 0.0,
                .active_cell_ratio = 1.0,
                .active_cells = 0,
                .total_cells = 0,
                .roi = null,
                .action = .encode_full,
                .reason = .first_frame,
            };

        const frame_idx = self.stats.frames_total;
        self.stats.frames_total += 1;

        var encoded: ?encoder.EncodedImage = null;
        switch (analysis.action) {
            .skip => {
                self.stats.frames_skipped += 1;
            },
            .encode_roi => {
                const img = try enc.encodeDeviceRgb(
                    gpa,
                    io,
                    rgb_dev,
                    self.cfg.width,
                    self.cfg.height,
                    rgb_pitch,
                    analysis.roi,
                    stream,
                    borrow,
                );
                self.stats.frames_roi += 1;
                self.stats.tokens_emitted += img.nTokens();
                encoded = img;
            },
            .encode_full => {
                const img = try enc.encodeDeviceRgb(
                    gpa,
                    io,
                    rgb_dev,
                    self.cfg.width,
                    self.cfg.height,
                    rgb_pitch,
                    null,
                    stream,
                    borrow,
                );
                self.stats.frames_full += 1;
                self.stats.tokens_emitted += img.nTokens();
                encoded = img;
            },
        }

        return .{
            .frame_index = frame_idx,
            .analysis = analysis,
            .encoded = encoded,
            .used_hw_ofa = false,
        };
    }

    /// Feeds one encoded bitstream packet (H.264/HEVC/MJPEG) into NVDEC. If a
    /// decoded frame becomes available, maps its NV12 VRAM surface with zero CPU
    /// copy, runs OFA motion gating + conditional `VisionEncoder`, and unmaps the
    /// surface immediately before returning.
    pub fn feedBitstreamPacket(
        self: *LiveVisionStream,
        gpa: Allocator,
        io: std.Io,
        enc: *encoder.VisionEncoder,
        payload: []const u8,
        timestamp: i64,
        end_of_picture: bool,
        stream: ?cuda.Stream,
        borrow: ?ResourceHook,
    ) Error!?StreamFrameResult {
        const dec = if (self.nvdec_session) |*d| d else return error.NvdecNotConfigured;
        const ready = try dec.feedPacket(payload, timestamp, end_of_picture);
        if (ready == 0) return null;

        var mapped = (try dec.mapNextFrame(stream)) orelse return null;
        defer mapped.unmap();

        const matrix: ColorMatrix = if (mapped.bt709)
            (if (mapped.full_range) .bt709_full else .bt709_limited)
        else
            (if (mapped.full_range) .bt601_full else .bt601_limited);

        return try self.processDeviceNv12Frame(
            gpa,
            io,
            enc,
            mapped.y_dev,
            mapped.uv_dev,
            mapped.pitch,
            mapped.pitch,
            matrix,
            stream,
            borrow,
        );
    }
};

// ============================================================================
// CPU Unit Tests (zero GPU calls)
// ============================================================================

test "BT.709 and BT.601 YUV->RGB conversion exact bounds [0, 255] -> [-1, 1]" {
    const testing = std.testing;
    // Limited range BT.709: Y=16, U=128, V=128 -> pure black [0, 0, 0]
    const blk_lim = yuvToRgb255Cpu(16.0, 128.0, 128.0, .bt709_limited);
    for (blk_lim) |c| try testing.expectApproxEqAbs(@as(f32, 0.0), c, 1e-4);

    // Limited range BT.709: Y=235, U=128, V=128 -> pure white [255, 255, 255]
    const wht_lim = yuvToRgb255Cpu(235.0, 128.0, 128.0, .bt709_limited);
    for (wht_lim) |c| try testing.expectApproxEqAbs(@as(f32, 255.0), c, 1e-3);

    // Full range BT.709: Y=0 -> 0, Y=255 -> 255
    const blk_full = yuvToRgb255Cpu(0.0, 128.0, 128.0, .bt709_full);
    const wht_full = yuvToRgb255Cpu(255.0, 128.0, 128.0, .bt709_full);
    for (blk_full) |c| try testing.expectApproxEqAbs(@as(f32, 0.0), c, 1e-4);
    for (wht_full) |c| try testing.expectApproxEqAbs(@as(f32, 255.0), c, 1e-4);

    // Extreme out-of-gamut chroma values must clamp strictly to [0, 255].
    const matrices = [_]ColorMatrix{ .bt709_limited, .bt601_limited, .bt709_full, .bt601_full };
    for (matrices) |m| {
        for ([_]f32{ 0.0, 16.0, 128.0, 235.0, 255.0 }) |y| {
            for ([_]f32{ 0.0, 128.0, 255.0 }) |u| {
                for ([_]f32{ 0.0, 128.0, 255.0 }) |v| {
                    const rgb = yuvToRgb255Cpu(y, u, v, m);
                    for (rgb) |c| {
                        try testing.expect(c >= 0.0 and c <= 255.0);
                    }
                }
            }
        }
    }
}

test "nv12ResizeNormalizeCpu produces exact [-1, 1] range and accurate ROI crops" {
    const testing = std.testing;
    const gpa = testing.allocator;

    const src_w: u32 = 64;
    const src_h: u32 = 64;
    const y_plane = try gpa.alloc(u8, src_w * src_h);
    defer gpa.free(y_plane);
    const uv_plane = try gpa.alloc(u8, src_w * (src_h / 2));
    defer gpa.free(uv_plane);

    // Left half black (Y=16), right half white (Y=235), neutral chroma (U=128, V=128).
    @memset(uv_plane, 128);
    for (0..src_h) |y| {
        for (0..src_w) |x| {
            y_plane[y * src_w + x] = if (x < 32) 16 else 235;
        }
    }

    const opts: image.PreprocessOpts = .{}; // mean = 0.5, std = 0.5
    const out_w: u32 = 32;
    const out_h: u32 = 32;
    const chw = try gpa.alloc(f32, 3 * out_w * out_h);
    defer gpa.free(chw);

    // Full-frame downscale: every pixel must lie strictly in [-1, 1].
    try nv12ResizeNormalizeCpu(y_plane, uv_plane, src_w, src_h, src_w, src_w, null, out_w, out_h, opts, .bt709_limited, chw);
    for (chw) |v| try testing.expect(v >= -1.0001 and v <= 1.0001);
    // Far-left column must be -1.0, far-right column must be +1.0 across all 3 channels.
    const plane: usize = out_w * out_h;
    for (0..3) |c| {
        try testing.expectApproxEqAbs(@as(f32, -1.0), chw[c * plane + 0], 1e-3);
        try testing.expectApproxEqAbs(@as(f32, 1.0), chw[c * plane + (out_w - 1)], 1e-3);
    }

    // ROI crop strictly inside the white right half [x=36..64, y=0..64] -> all +1.0!
    const roi: ofa.RoiBox = .{ .x = 36, .y = 0, .width = 28, .height = 64 };
    try nv12ResizeNormalizeCpu(y_plane, uv_plane, src_w, src_h, src_w, src_w, roi, out_w, out_h, opts, .bt709_limited, chw);
    for (chw) |v| try testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-3);
}

test "rgbResizeNormalizeCpu matches preprocessQwen3Vl on 1:1 identity and respects ROI crop" {
    const testing = std.testing;
    const gpa = testing.allocator;

    const w: u32 = 64;
    const h: u32 = 64;
    const pixels = try gpa.alloc(u8, w * h * 3);
    defer gpa.free(pixels);
    for (0..h) |y| {
        for (0..w) |x| {
            const off = (y * w + x) * 3;
            pixels[off + 0] = @intCast((x * 4) & 255);
            pixels[off + 1] = @intCast((y * 4) & 255);
            pixels[off + 2] = if (x >= 32 and y >= 32) 255 else 0;
        }
    }

    const opts: image.PreprocessOpts = .{ .min_pixels = 32 * 32, .max_pixels = 64 * 64 };
    var ref_pre = try image.preprocessQwen3Vl(gpa, .{ .width = w, .height = h, .pixels = pixels }, opts);
    defer ref_pre.deinit(gpa);
    try testing.expectEqual(w, ref_pre.width);
    try testing.expectEqual(h, ref_pre.height);

    const got = try gpa.alloc(f32, 3 * w * h);
    defer gpa.free(got);
    try rgbResizeNormalizeCpu(pixels, w, h, w * 3, null, w, h, opts, got);

    var max_diff: f32 = 0.0;
    for (ref_pre.chw, got) |a, b| {
        const d = @abs(a - b);
        if (d > max_diff) max_diff = d;
    }
    try testing.expect(max_diff < 1e-5);

    // ROI crop inside bottom-right quadrant (x=[36..64], y=[36..64]) -> blue channel == +1.0!
    const roi: ofa.RoiBox = .{ .x = 36, .y = 36, .width = 28, .height = 28 };
    const roi_chw = try gpa.alloc(f32, 3 * 32 * 32);
    defer gpa.free(roi_chw);
    try rgbResizeNormalizeCpu(pixels, w, h, w * 3, roi, 32, 32, opts, roi_chw);
    const blue_plane = roi_chw[2 * 32 * 32 .. 3 * 32 * 32];
    for (blue_plane) |b_val| {
        try testing.expectApproxEqAbs(@as(f32, 1.0), b_val, 1e-5);
    }
}

test "LiveVisionStream starts with 0 MiB GPU state and evicts cleanly" {
    const testing = std.testing;
    var st = try LiveVisionStream.init(.{
        .width = 1280,
        .height = 720,
        .codec = .h264,
    });
    defer st.deinit(testing.allocator);

    try testing.expect(!st.isGpuActive());
    try testing.expectEqual(@as(u32, 1280), st.gate.cfg.frame_width);
    try testing.expectEqual(@as(u32, 720), st.gate.cfg.frame_height);
    // Idempotent eviction at rest must be a no-op.
    st.evictFromGpu(testing.allocator);
    try testing.expect(!st.isGpuActive());
}
