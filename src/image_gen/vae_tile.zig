//! Shared VAE spatial banding, 2D overlapping tiling, and feather-blending helpers (`#179`).
//!
//! - **Qwen-Image-2.1 VAE (`WanVAE`)**: uses per-pixel `RMSNorm` (no spatial cross-talk),
//!   so horizontal bands past the middle block are **mathematically exact** (zero blending)
//!   using progressive receptive-field halo cropping at every `3x3` conv / `2x` upsample.
//! - **Flux.2 VAE (`AutoencoderKL`)**: uses spatial `GroupNorm32`, so large images are
//!   decoded/encoded in bounded `2D` tiles with overlap and smooth linear/cosine feather
//!   blending, keeping peak VRAM `<= 1.5 GiB` at any resolution (`1K..4K`).

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const Allocator = std.mem.Allocator;

/// Contiguous byte range of one VAE stage/part inside a pinned host weight pack (`#179`).
pub const WeightPart = struct {
    host_off: u64 = 0,
    len: u64 = 0,
};

/// Reusable 2-slot double-buffered async HtoD stage weight streamer (`#179`).
/// Overlaps PCIe upload of stage `i+1` on `copy_stream` with GPU compute of stage `i`
/// on `comp_stream`, keeping resident VAE weight VRAM bounded to `2 * max_part_bytes`.
pub const StageWeightStreamer = struct {
    slots: [2]cuda.DevicePtr,
    copy_stream: cuda.Stream,
    owned_comp_stream: ?cuda.Stream = null,
    comp_stream: cuda.Stream,
    copy_done: [2]cuda.Event,
    slot_free: [2]cuda.Event,
    slot_has_work: [2]bool = .{ false, false },
    next_slot: usize = 0,

    /// Initializes the 2-slot double-buffered streamer using pre-allocated device buffers `slot0` and `slot1`.
    pub fn init(slot0: cuda.DevicePtr, slot1: cuda.DevicePtr, caller_stream: ?cuda.Stream) cuda.Error!StageWeightStreamer {
        var copy_s = try cuda.Stream.create(.{ .non_blocking = true });
        errdefer copy_s.destroy() catch |err| log.warn("vae copy_stream destroy failed: {t}", .{err});
        var owned_comp: ?cuda.Stream = null;
        const comp_s = caller_stream orelse blk: {
            const s = try cuda.Stream.create(.{ .non_blocking = true });
            owned_comp = s;
            break :blk s;
        };
        errdefer if (owned_comp) |*s| s.destroy() catch |err| log.warn("vae comp_stream destroy failed: {t}", .{err});

        var cd0 = try cuda.Event.create(.{ .disable_timing = true });
        errdefer cd0.destroy() catch |err| log.warn("vae event destroy failed: {t}", .{err});
        var cd1 = try cuda.Event.create(.{ .disable_timing = true });
        errdefer cd1.destroy() catch |err| log.warn("vae event destroy failed: {t}", .{err});
        var sf0 = try cuda.Event.create(.{ .disable_timing = true });
        errdefer sf0.destroy() catch |err| log.warn("vae event destroy failed: {t}", .{err});
        var sf1 = try cuda.Event.create(.{ .disable_timing = true });
        errdefer sf1.destroy() catch |err| log.warn("vae event destroy failed: {t}", .{err});

        return .{
            .slots = .{ slot0, slot1 },
            .copy_stream = copy_s,
            .owned_comp_stream = owned_comp,
            .comp_stream = comp_s,
            .copy_done = .{ cd0, cd1 },
            .slot_free = .{ sf0, sf1 },
        };
    }

    /// Synchronizes streams and destroys owned CUDA streams/events.
    pub fn deinit(self: *StageWeightStreamer) void {
        self.copy_stream.synchronize() catch |err| log.warn("vae copy_stream sync failed: {t}", .{err});
        if (self.owned_comp_stream) |s| s.synchronize() catch |err| log.warn("vae comp_stream sync failed: {t}", .{err});
        for (&self.copy_done) |*e| e.destroy() catch |err| log.warn("vae event destroy failed: {t}", .{err});
        for (&self.slot_free) |*e| e.destroy() catch |err| log.warn("vae event destroy failed: {t}", .{err});
        self.copy_stream.destroy() catch |err| log.warn("vae copy_stream destroy failed: {t}", .{err});
        if (self.owned_comp_stream) |*s| s.destroy() catch |err| log.warn("vae comp_stream destroy failed: {t}", .{err});
        self.* = undefined;
    }

    /// Enqueues an async HtoD copy of `part` into the next free device weight slot and returns its slot index.
    pub fn prefetch(self: *StageWeightStreamer, host_blob: []const u8, part: WeightPart) cuda.Error!usize {
        const slot = self.next_slot;
        self.next_slot ^= 1;
        if (self.slot_has_work[slot]) {
            try self.copy_stream.waitEvent(self.slot_free[slot]);
        }
        const start: usize = @intCast(part.host_off);
        const len: usize = @intCast(part.len);
        if (len > 0) {
            try cuda.memory.copyHtoDAsync(self.slots[slot], host_blob[start .. start + len], self.copy_stream);
        }
        try self.copy_done[slot].record(self.copy_stream);
        return slot;
    }

    /// Makes `comp_stream` wait for `slot`'s upload to finish and returns its device base pointer.
    pub fn acquire(self: *StageWeightStreamer, slot: usize) cuda.Error!cuda.DevicePtr {
        try self.comp_stream.waitEvent(self.copy_done[slot]);
        return self.slots[slot];
    }

    /// Marks `slot` as finished on `comp_stream` so `copy_stream` may safely reuse it.
    pub fn release(self: *StageWeightStreamer, slot: usize) cuda.Error!void {
        try self.slot_free[slot].record(self.comp_stream);
        self.slot_has_work[slot] = true;
    }
};

/// Accumulates one encoded NCHW latent tile (`[ch, lh, lw]`) into `[ch, h_lat, w_lat]` with smooth 2D feathering (`#179`).
pub fn accumulateTileNchw(
    accum: []f32,
    wsum: []f32,
    w_lat: u32,
    h_lat: u32,
    tile_nchw: []const f32,
    tile: Tile2D,
    feather_lat: u32,
    channels: usize,
) void {
    const tw = tile.lw();
    const th = tile.lh();
    const tile_plane: usize = @as(usize, tw) * th;
    const dst_plane: usize = @as(usize, w_lat) * h_lat;
    for (0..th) |dy| {
        const wy = axisFeatherWeight(@intCast(dy), th, feather_lat, tile.touch_top, tile.touch_bottom);
        const dst_y = tile.ly0 + dy;
        for (0..tw) |dx| {
            const wx = axisFeatherWeight(@intCast(dx), tw, feather_lat, tile.touch_left, tile.touch_right);
            const w = wx * wy;
            const dst_pix = dst_y * w_lat + (tile.lx0 + dx);
            const src_pix = dy * tw + dx;
            for (0..channels) |c| {
                accum[c * dst_plane + dst_pix] += tile_nchw[c * tile_plane + src_pix] * w;
            }
            wsum[dst_pix] += w;
        }
    }
}

/// Normalizes an NCHW accumulator `[ch, h_lat, w_lat]` in-place by `wsum` (`#179`).
pub fn normalizeAccumNchw(accum: []f32, wsum: []const f32, channels: usize) void {
    const plane = wsum.len;
    for (wsum, 0..) |ws, p| {
        const inv: f32 = if (ws > 0.0) 1.0 / ws else 1.0;
        for (0..channels) |c| accum[c * plane + p] *= inv;
    }
}

/// Exact halo rows required at the input of each Qwen-Image-2.1 decoder stage (`stages[0..4]`)
/// and right before each `upsample_2x` so every interior output pixel is mathematically exact (`#179`).
pub const qwen_decode_halo = struct {
    /// Required latent-space halo rows at Stage 0 input (after `mid_res2`).
    pub const init_lat_halo: u32 = 13;
    /// Maximum halo rows needed right BEFORE `upsample_2x` in Stages `0..3` (after 3 ResBlocks).
    pub const before_up_halo = [4]u32{ 7, 7, 6, 4 };
    /// Halo rows needed at Stage 4 input (`16x`, 3 ResBlocks + `head_conv` 3x3).
    pub const stage4_in_halo: u32 = 7;
    /// Halo rows needed at `head_conv` (`3x3`) input (`16x`).
    pub const head_in_halo: u32 = 1;
};

/// One horizontal band of a Qwen-Image-2.1 latent tensor (`[core_y0, core_y1)` in `1x` latent rows).
pub const Band = struct {
    /// Core latent rows `[core_y0, core_y1)` to produce (exclusive).
    core_y0: u32,
    core_y1: u32,
    /// Input latent rows `[in_y0, in_y1)` including exact top/bottom receptive-field halo.
    in_y0: u32,
    in_y1: u32,
    /// Active top halo rows at `1x` (`0` when `core_y0 == 0` -> preserves true image top border).
    top_halo: u32,
    /// Active bottom halo rows at `1x` (`0` when `core_y1 == h_lat` -> preserves true bottom border).
    bot_halo: u32,
    /// True when `in_y0 == 0` (top edge of this band IS the true top image border -> zero padding exact).
    top_is_border: bool,
    /// True when `in_y1 == h_lat` (bottom edge of this band IS the true bottom image border -> zero padding exact).
    bot_is_border: bool,

    /// Total input height at `1x` latent resolution.
    pub fn inHeight(self: Band) u32 {
        return self.in_y1 - self.in_y0;
    }

    /// Output image pixel row range `[out_y0, out_y1)` (`16x` latent scale).
    pub fn outY0(self: Band) u32 {
        return self.core_y0 * 16;
    }

    /// Exclusive output image pixel end row (`16x` latent scale).
    pub fn outY1(self: Band) u32 {
        return self.core_y1 * 16;
    }
};

/// Per-stage progressive row-crop geometry for one Qwen-Image-2.1 decoder band (`#179`).
pub const BandStageCrop = struct {
    /// Rows to drop from top/bottom AFTER the stage's 3 ResBlocks and BEFORE `upsample_2x`.
    drop_top_pre_up: u32,
    drop_bot_pre_up: u32,
    /// Height entering `upsample_2x` (`1x` for stage 0, ..., `8x` for stage 3).
    valid_h_pre_up: u32,
    /// Rows to drop from top/bottom AFTER `resample 3x3` conv (at `2x` upsampled resolution).
    drop_top_post_up: u32,
    drop_bot_post_up: u32,
    /// Resulting height entering the next stage.
    next_h: u32,
    next_top_halo: u32,
    next_bot_halo: u32,
    next_top_border: bool,
    next_bot_border: bool,
};

/// Computes the exact progressive crop for Qwen-Image-2.1 decoder stage `stage_idx` (`0..3`).
pub fn computeQwenDecodeStageCrop(
    cur_h: u32,
    top_halo: u32,
    bot_halo: u32,
    top_is_border: bool,
    bot_is_border: bool,
    stage_idx: usize,
) BandStageCrop {
    const need_pre = qwen_decode_halo.before_up_halo[stage_idx];
    // True image border edges suffer 0 boundary corruption; interior cut edges lose 6 rows across 3 ResBlocks.
    const usable_top: u32 = if (top_is_border) top_halo else top_halo - 6;
    const usable_bot: u32 = if (bot_is_border) bot_halo else bot_halo - 6;
    const keep_top: u32 = @min(usable_top, need_pre);
    const keep_bot: u32 = @min(usable_bot, need_pre);
    const drop_top_pre = top_halo - keep_top;
    const drop_bot_pre = bot_halo - keep_bot;
    const valid_h = cur_h - drop_top_pre - drop_bot_pre;

    const up_top_border = top_is_border and drop_top_pre == 0;
    const up_bot_border = bot_is_border and drop_bot_pre == 0;
    const up_h = valid_h * 2;
    const up_top = keep_top * 2;
    const up_bot = keep_bot * 2;

    // `resample` 3x3 conv consumes 1 halo row on non-border edges (0 on true image border).
    const drop_top_post: u32 = if (!up_top_border and up_top > 0) 1 else 0;
    const drop_bot_post: u32 = if (!up_bot_border and up_bot > 0) 1 else 0;
    const next_top = up_top - drop_top_post;
    const next_bot = up_bot - drop_bot_post;
    return .{
        .drop_top_pre_up = drop_top_pre,
        .drop_bot_pre_up = drop_bot_pre,
        .valid_h_pre_up = valid_h,
        .drop_top_post_up = drop_top_post,
        .drop_bot_post_up = drop_bot_post,
        .next_h = up_h - drop_top_post - drop_bot_post,
        .next_top_halo = next_top,
        .next_bot_halo = next_bot,
        .next_top_border = up_top_border,
        .next_bot_border = up_bot_border,
    };
}

/// Computes the exact post-Stage-4 row drop entering `head_conv` (`3x3`, needs `1` halo row on cut edges).
pub fn computeQwenDecodeStage4Drop(
    top_halo: u32,
    bot_halo: u32,
    top_is_border: bool,
    bot_is_border: bool,
) struct { drop_top: u32, drop_bot: u32, head_top_halo: u32, head_bot_halo: u32 } {
    const usable_top: u32 = if (top_is_border) top_halo else top_halo - 6;
    const usable_bot: u32 = if (bot_is_border) bot_halo else bot_halo - 6;
    const keep_top: u32 = @min(usable_top, qwen_decode_halo.head_in_halo);
    const keep_bot: u32 = @min(usable_bot, qwen_decode_halo.head_in_halo);
    return .{
        .drop_top = top_halo - keep_top,
        .drop_bot = bot_halo - keep_bot,
        .head_top_halo = keep_top,
        .head_bot_halo = keep_bot,
    };
}

/// Computes the optimal `core_lat` band height so peak Stage 3 `16x` activation buffer
/// (`(core_lat * 16 + 16) * w_img * 288 * 4 B`) fits cleanly inside `max_buf_bytes`.
pub fn chooseQwenDecodeBandCoreLat(h_lat: u32, w_lat: u32, max_buf_bytes: u64) u32 {
    const w_img: u64 = @as(u64, w_lat) * 16;
    const row_bytes: u64 = w_img * 288 * @sizeOf(f32);
    if (row_bytes == 0) return h_lat;
    const max_rows_16x: u64 = max_buf_bytes / row_bytes;
    // Stage 3 upsample peak has at most `core_lat * 16 + 16` rows (top_halo=8, bot_halo=8).
    if (max_rows_16x <= 32) return @min(h_lat, 1);
    const max_core_lat: u32 = @intCast((max_rows_16x - 16) / 16);
    return @min(h_lat, @max(@as(u32, 1), max_core_lat));
}

/// Builds the ordered list of horizontal bands covering `[0, h_lat)` with exact `QwenDecodeHalo`.
pub fn buildQwenDecodeBands(gpa: Allocator, h_lat: u32, core_lat: u32) error{OutOfMemory}![]Band {
    const step = @max(@as(u32, 1), core_lat);
    const n_bands: usize = (h_lat + step - 1) / step;
    const out = try gpa.alloc(Band, n_bands);
    var y: u32 = 0;
    for (0..n_bands) |i| {
        const y1 = @min(h_lat, y + step);
        const in_y0 = y -| qwen_decode_halo.init_lat_halo;
        const in_y1 = @min(h_lat, y1 + qwen_decode_halo.init_lat_halo);
        out[i] = .{
            .core_y0 = y,
            .core_y1 = y1,
            .in_y0 = in_y0,
            .in_y1 = in_y1,
            .top_halo = y - in_y0,
            .bot_halo = in_y1 - y1,
            .top_is_border = in_y0 == 0,
            .bot_is_border = in_y1 == h_lat,
        };
        y = y1;
    }
    return out;
}

/// Exact pixel-space halo required for Qwen-Image-2.1 encoder Stages `0..4` (`16x -> 1x`).
/// Each DownStage has 2 ResBlocks (`4` `3x3` convs) + stride-2 `3x3` conv (plus `conv1` 3x3 at input):
/// `stage4: 4`, `stage3: 13`, `stage2: 31`, `stage1: 67`, `stage0: 139`, `conv1: 140` -> rounded up to `144` (`9` latent rows).
pub const qwen_encode_init_px_halo: u32 = 144;

/// One horizontal band of a Qwen-Image-2.1 input image (`[core_lat_y0, core_lat_y1)` in `1x` latent rows).
pub const EncodeBand = struct {
    core_lat_y0: u32,
    core_lat_y1: u32,
    in_px_y0: u32,
    in_px_y1: u32,
    /// Top/bottom halo in `16x` pixels (always multiples of 16 so every stride-2 downsample stays exact!).
    top_px_halo: u32,
    bot_px_halo: u32,

    /// Total input pixel height for this band.
    pub fn inPxHeight(self: EncodeBand) u32 {
        return self.in_px_y1 - self.in_px_y0;
    }
};

/// Computes the optimal `core_lat` band height for Qwen-Image-2.1 encode so peak Stage 0
/// (`(core_lat * 16 + 2 * 144) * w_img * 96 * 4 B`) fits cleanly inside `max_buf_bytes`.
pub fn chooseQwenEncodeBandCoreLat(h_lat: u32, w_lat: u32, max_buf_bytes: u64) u32 {
    const w_img: u64 = @as(u64, w_lat) * 16;
    const row_bytes: u64 = w_img * 96 * @sizeOf(f32);
    if (row_bytes == 0) return h_lat;
    const max_rows: u64 = max_buf_bytes / row_bytes;
    const halo_both: u64 = 2 * qwen_encode_init_px_halo;
    if (max_rows <= halo_both + 16) return @min(h_lat, 1);
    const max_core_lat: u32 = @intCast((max_rows - halo_both) / 16);
    return @min(h_lat, @max(@as(u32, 1), max_core_lat));
}

/// Builds horizontal bands covering `[0, h_lat)` for exact Qwen-Image-2.1 VAE encoding (`#179`).
pub fn buildQwenEncodeBands(gpa: Allocator, h_lat: u32, core_lat: u32) error{OutOfMemory}![]EncodeBand {
    const step = @max(@as(u32, 1), core_lat);
    const h_img = h_lat * 16;
    const n_bands: usize = (h_lat + step - 1) / step;
    const out = try gpa.alloc(EncodeBand, n_bands);
    var y: u32 = 0;
    for (0..n_bands) |i| {
        const y1 = @min(h_lat, y + step);
        const core_px0 = y * 16;
        const core_px1 = y1 * 16;
        const in_px0 = core_px0 -| qwen_encode_init_px_halo;
        const in_px1 = @min(h_img, core_px1 + qwen_encode_init_px_halo);
        out[i] = .{
            .core_lat_y0 = y,
            .core_lat_y1 = y1,
            .in_px_y0 = in_px0,
            .in_px_y1 = in_px1,
            .top_px_halo = core_px0 - in_px0,
            .bot_px_halo = in_px1 - core_px1,
        };
        y = y1;
    }
    return out;
}

/// One 2D overlapping tile in latent-cell (`16 px`) coordinates for `Flux2Vae` (`#179`).
pub const Tile2D = struct {
    /// Latent coordinates `[lx0, lx1) x [ly0, ly1)`.
    lx0: u32,
    ly0: u32,
    lx1: u32,
    ly1: u32,
    /// True when this tile touches the corresponding outer image border (weight stays `1.0` on that edge).
    touch_left: bool,
    touch_right: bool,
    touch_top: bool,
    touch_bottom: bool,

    /// Tile width in latent cells.
    pub fn lw(self: Tile2D) u32 {
        return self.lx1 - self.lx0;
    }

    /// Tile height in latent cells.
    pub fn lh(self: Tile2D) u32 {
        return self.ly1 - self.ly0;
    }
};

/// Builds a 2D overlapping tile grid covering `[0, w_lat) x [0, h_lat)` in latent cells (`16 px` each).
/// When the whole image fits within `max_tile_lat`, emits a single tile covering the full image (`0` overlap).
pub fn buildTiles2D(
    gpa: Allocator,
    h_lat: u32,
    w_lat: u32,
    max_tile_lat: u32,
    overlap_lat: u32,
) error{OutOfMemory}![]Tile2D {
    const max_t = @max(@as(u32, 4), max_tile_lat);
    const ov = @min(overlap_lat, max_t / 2);
    const stride = @max(@as(u32, 1), max_t - ov);

    var ys: std.ArrayList([2]u32) = .empty;
    defer ys.deinit(gpa);
    if (h_lat <= max_t) {
        try ys.append(gpa, .{ 0, h_lat });
    } else {
        var y: u32 = 0;
        while (true) {
            const y1 = @min(h_lat, y + max_t);
            const y0 = if (y1 == h_lat) h_lat -| max_t else y;
            try ys.append(gpa, .{ y0, y1 });
            if (y1 == h_lat) break;
            y += stride;
        }
    }

    var xs: std.ArrayList([2]u32) = .empty;
    defer xs.deinit(gpa);
    if (w_lat <= max_t) {
        try xs.append(gpa, .{ 0, w_lat });
    } else {
        var x: u32 = 0;
        while (true) {
            const x1 = @min(w_lat, x + max_t);
            const x0 = if (x1 == w_lat) w_lat -| max_t else x;
            try xs.append(gpa, .{ x0, x1 });
            if (x1 == w_lat) break;
            x += stride;
        }
    }

    const out = try gpa.alloc(Tile2D, ys.items.len * xs.items.len);
    var idx: usize = 0;
    for (ys.items) |yr| {
        for (xs.items) |xr| {
            out[idx] = .{
                .lx0 = xr[0],
                .ly0 = yr[0],
                .lx1 = xr[1],
                .ly1 = yr[1],
                .touch_left = xr[0] == 0,
                .touch_right = xr[1] == w_lat,
                .touch_top = yr[0] == 0,
                .touch_bottom = yr[1] == h_lat,
            };
            idx += 1;
        }
    }
    return out;
}

/// Computes the 1D smooth ramp weight in `(0, 1]` along an axis of length `len` with `feather` overlap.
/// Clamps to `1.0` on true image borders (`touch_start` / `touch_end`) so edge pixels keep full weight.
pub fn axisFeatherWeight(pos: u32, len: u32, feather: u32, touch_start: bool, touch_end: bool) f32 {
    if (feather == 0 or len == 0) return 1.0;
    var w: f32 = 1.0;
    if (!touch_start and pos < feather) {
        const t = (@as(f32, @floatFromInt(pos)) + 0.5) / @as(f32, @floatFromInt(feather));
        w = @min(w, 0.5 - 0.5 * @cos(std.math.pi * t));
    }
    const dist_end = len - 1 - pos;
    if (!touch_end and dist_end < feather) {
        const t = (@as(f32, @floatFromInt(dist_end)) + 0.5) / @as(f32, @floatFromInt(feather));
        w = @min(w, 0.5 - 0.5 * @cos(std.math.pi * t));
    }
    return @max(w, 1e-4);
}

/// Accumulates one decoded NHWC tile (`[th, tw, ch]`) into full-image accumulator `accum` + `wsum`
/// using smooth 2D cosine feather weights across internal overlaps (`#179`).
pub fn accumulateTileNhwc(
    accum: []f32,
    wsum: []f32,
    img_w: u32,
    tile_rgb: []const f32,
    tile: Tile2D,
    scale: u32,
    feather_px: u32,
    channels: usize,
) void {
    const tx0: usize = @as(usize, tile.lx0) * scale;
    const ty0: usize = @as(usize, tile.ly0) * scale;
    const tw: u32 = tile.lw() * scale;
    const th: u32 = tile.lh() * scale;
    for (0..th) |dy| {
        const wy = axisFeatherWeight(@intCast(dy), th, feather_px, tile.touch_top, tile.touch_bottom);
        const dst_y = ty0 + dy;
        for (0..tw) |dx| {
            const wx = axisFeatherWeight(@intCast(dx), tw, feather_px, tile.touch_left, tile.touch_right);
            const w = wx * wy;
            const dst_pix = dst_y * img_w + (tx0 + dx);
            const src_off = (dy * tw + dx) * channels;
            const dst_off = dst_pix * channels;
            for (0..channels) |c| {
                accum[dst_off + c] += tile_rgb[src_off + c] * w;
            }
            wsum[dst_pix] += w;
        }
    }
}

/// Normalizes `accum` in-place by `wsum` after all tiles have been accumulated (`#179`).
pub fn normalizeAccumNhwc(accum: []f32, wsum: []const f32, channels: usize) void {
    for (wsum, 0..) |ws, p| {
        const inv: f32 = if (ws > 0.0) 1.0 / ws else 1.0;
        const off = p * channels;
        for (0..channels) |c| accum[off + c] *= inv;
    }
}

// ============================================================================
// Unit Tests (#179)
// ============================================================================

test "Qwen-Image-2.1 decode bands and progressive stage cropping preserve exact geometry across 1K and 2K (#179)" {
    const gpa = std.testing.allocator;

    for ([_][2]u32{ .{ 64, 64 }, .{ 128, 128 }, .{ 96, 172 } }) |dims| {
        const h_lat = dims[0];
        const w_lat = dims[1];
        const core = chooseQwenDecodeBandCoreLat(h_lat, w_lat, 450 * 1024 * 1024);
        try std.testing.expect(core >= 4 and core <= h_lat);

        const bands = try buildQwenDecodeBands(gpa, h_lat, core);
        defer gpa.free(bands);
        try std.testing.expectEqual(@as(u32, 0), bands[0].core_y0);
        try std.testing.expectEqual(@as(u32, 0), bands[0].top_halo);
        try std.testing.expectEqual(h_lat, bands[bands.len - 1].core_y1);
        try std.testing.expectEqual(@as(u32, 0), bands[bands.len - 1].bot_halo);

        var covered: u32 = 0;
        for (bands) |b| {
            try std.testing.expectEqual(covered, b.core_y0);
            covered = b.core_y1;

            var cur_h = b.inHeight();
            var top_h = b.top_halo;
            var bot_h = b.bot_halo;
            var top_b = b.top_is_border;
            var bot_b = b.bot_is_border;
            for (0..4) |si| {
                const c = computeQwenDecodeStageCrop(cur_h, top_h, bot_h, top_b, bot_b, si);
                cur_h = c.next_h;
                top_h = c.next_top_halo;
                bot_h = c.next_bot_halo;
                top_b = c.next_top_border;
                bot_b = c.next_bot_border;
            }
            // Entering Stage 4 (`16x`): exact core height + exact halo on non-border edges.
            const core_16x = (b.core_y1 - b.core_y0) * 16;
            const s4 = computeQwenDecodeStage4Drop(top_h, bot_h, top_b, bot_b);
            const head_h = cur_h - s4.drop_top - s4.drop_bot;
            try std.testing.expectEqual(core_16x + s4.head_top_halo + s4.head_bot_halo, head_h);
            try std.testing.expect(s4.head_top_halo <= qwen_decode_halo.head_in_halo);
            try std.testing.expect(s4.head_bot_halo <= qwen_decode_halo.head_in_halo);
        }
        try std.testing.expectEqual(h_lat, covered);
    }
}

test "Flux.2 2D tile grid and cosine feather accumulator reconstruct constant and gradient fields exactly (#179)" {
    const gpa = std.testing.allocator;

    // Small image -> 1 tile (no tiling overhead).
    const t_small = try buildTiles2D(gpa, 16, 16, 40, 8);
    defer gpa.free(t_small);
    try std.testing.expectEqual(@as(usize, 1), t_small.len);
    try std.testing.expect(t_small[0].touch_left and t_small[0].touch_right and t_small[0].touch_top and t_small[0].touch_bottom);

    // 2K (`128x128` latents) with `40`-cell (`640 px`) max tile & `8`-cell (`128 px`) overlap:
    const h_lat: u32 = 128;
    const w_lat: u32 = 128;
    const tiles = try buildTiles2D(gpa, h_lat, w_lat, 40, 8);
    defer gpa.free(tiles);
    try std.testing.expect(tiles.len >= 16);

    // Test exact partition-of-unity reconstruction at `scale = 2` (fast CPU check on 256x256).
    const scale: u32 = 2;
    const img_w = w_lat * scale;
    const img_h = h_lat * scale;
    const accum = try gpa.alloc(f32, @as(usize, img_h) * img_w * 3);
    defer gpa.free(accum);
    @memset(accum, 0.0);
    const wsum = try gpa.alloc(f32, @as(usize, img_h) * img_w);
    defer gpa.free(wsum);
    @memset(wsum, 0.0);

    for (tiles) |tile| {
        const tw = tile.lw() * scale;
        const th = tile.lh() * scale;
        const buf = try gpa.alloc(f32, @as(usize, th) * tw * 3);
        defer gpa.free(buf);
        for (0..th) |dy| {
            const gy = tile.ly0 * scale + dy;
            for (0..tw) |dx| {
                const gx = tile.lx0 * scale + dx;
                const off = (dy * tw + dx) * 3;
                buf[off + 0] = @as(f32, @floatFromInt(gx)) / 255.0;
                buf[off + 1] = @as(f32, @floatFromInt(gy)) / 255.0;
                buf[off + 2] = 0.75;
            }
        }
        accumulateTileNhwc(accum, wsum, img_w, buf, tile, scale, 8 * scale, 3);
    }
    normalizeAccumNhwc(accum, wsum, 3);

    for (0..img_h) |y| {
        for (0..img_w) |x| {
            const p = y * img_w + x;
            try std.testing.expect(wsum[p] > 0.0);
            try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(x)) / 255.0, accum[p * 3 + 0], 1e-5);
            try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(y)) / 255.0, accum[p * 3 + 1], 1e-5);
            try std.testing.expectApproxEqAbs(@as(f32, 0.75), accum[p * 3 + 2], 1e-5);
        }
    }
}
