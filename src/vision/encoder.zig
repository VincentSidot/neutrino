//! Ephemeral GPU vision encoder for Qwen3-VL / Qwen4 (`mmproj-BF16.gguf`).
//!
//! Holds **0 bytes of VRAM at rest**: `open()` only parses the GGUF header
//! (~120 KiB) and loads the compiled NVPTX kernel module. On `encodeBatch()`,
//! it temporarily borrows VRAM (optionally shrinking `ElasticExpertPool` via
//! `VramGuard` so total card VRAM stays strictly `<= 22 GiB`), streams the
//! ~861 MiB BF16 weights into one contiguous temporary device buffer, runs the
//! 27-layer ViT + 2x2 spatial merger + MLP projector, copies the small
//! `[nx * ny, 2048]` F32 embeddings to host, and frees 100% of the vision VRAM
//! before returning.

const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights");
const image = @import("image.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const gguf = weights.gguf;

/// Hard card-wide VRAM ceiling (22 GiB) matching `AGENTS.md` machine safety.
pub const default_vram_ceiling_bytes: u64 = 22 * 1024 * 1024 * 1024;

/// Callback allowing the host server (e.g. `ElasticExpertPool`) to temporarily
/// yield `need_bytes` of VRAM while the vision tower runs, then restore it.
pub const VramBorrowHook = struct {
    ctx: *anyopaque,
    acquire: *const fn (ctx: *anyopaque, need_bytes: u64) u64,
    release: *const fn (ctx: *anyopaque, handle: u64) void,
};

/// Encoded visual embeddings for one image, ready to inject into backbone prefill.
pub const EncodedImage = struct {
    /// Merged visual token grid width (`width / 32`).
    nx: u32,
    /// Merged visual token grid height (`height / 32`).
    ny: u32,
    /// Projection width (`2048` for Qwen4-35B-A3B).
    d_proj: u32,
    /// Row-major F32 embeddings `[nx * ny, d_proj]`.
    embd: []f32,

    /// Number of visual tokens (`nx * ny`).
    pub fn nTokens(self: EncodedImage) u32 {
        return self.nx * self.ny;
    }

    /// M-RoPE position advance (`max(nx, ny)` for Qwen3-VL / Qwen4).
    pub fn nRopePos(self: EncodedImage) u32 {
        return @max(self.nx, self.ny);
    }

    /// M-RoPE delta contributed by this image (`nx * ny - max(nx, ny)`).
    pub fn ropeDelta(self: EncodedImage) u32 {
        return self.nTokens() - self.nRopePos();
    }

    /// Release owned embeddings.
    pub fn deinit(self: *EncodedImage, gpa: Allocator) void {
        gpa.free(self.embd);
        self.* = undefined;
    }
};

/// Errors returned by `VisionEncoder`.
pub const Error = error{
    OutOfMemory,
    UnsupportedMmproj,
    MissingTensor,
    InvalidTensorShape,
    VramLimitExceeded,
    ReadFailed,
} || cuda.Error || gguf.ParseFileError || image.Error;

const LayerOffsets = struct {
    ln1_w: u64,
    ln1_b: u64,
    qkv_w: u64,
    qkv_b: u64,
    o_w: u64,
    o_b: u64,
    ln2_w: u64,
    ln2_b: u64,
    ffn_up_w: u64,
    ffn_up_b: u64,
    ffn_down_w: u64,
    ffn_down_b: u64,
};

const TensorOffsets = struct {
    patch_w0: u64,
    patch_w1: u64,
    patch_b: u64,
    pos_embd: u64,
    post_ln_w: u64,
    post_ln_b: u64,
    mm0_w: u64,
    mm0_b: u64,
    mm2_w: u64,
    mm2_b: u64,
    layers: []LayerOffsets,
};

/// Compiled vision kernel module + parsed `mmproj` metadata.
pub const VisionEncoder = struct {
    path: []u8,
    data_offset: u64,
    weights_bytes: u64,

    // Architecture hyperparameters from GGUF metadata.
    n_layer: u32,
    d_embd: u32,
    d_ff: u32,
    n_head: u32,
    d_head: u32,
    d_proj: u32,
    patch_size: u32,
    merge_size: u32,
    pos_grid: u32,
    eps: f32,
    preproc_opts: image.PreprocessOpts,

    offsets: TensorOffsets,

    // CUDA module & kernel functions (zero weight VRAM held).
    module: cuda.Module,
    fn_patch_embed: cuda.Function,
    fn_layernorm: cuda.Function,
    fn_gemm_bf16: cuda.Function,
    fn_rope_2d: cuda.Function,
    fn_flash_attn: cuda.Function,

    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,
    /// Optional lazily-populated pinned host mirror of `mmproj` weights (0 MiB VRAM at rest,
    /// 0 MiB host RAM until the first vision request; streams at full PCIe DMA bandwidth).
    pinned_weights: ?cuda.memory.HostBuffer = null,

    /// Parse `mmproj_path` header and load the compiled vision GPU kernels.
    /// Allocates **0 bytes** of weight VRAM until `encodeBatch` is called.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        mmproj_path: []const u8,
        kernel_image: [:0]const u8,
    ) Error!VisionEncoder {
        var diag: gguf.Diagnostic = .{};
        var header = try gguf.parseFile(gpa, io, std.Io.Dir.cwd(), mmproj_path, &diag);
        defer header.deinit();

        // Validate projector type (`qwen3vl_merger`).
        const proj_type = header.getString("clip.projector_type") catch return error.UnsupportedMmproj;
        if (!std.mem.eql(u8, proj_type, "qwen3vl_merger")) return error.UnsupportedMmproj;

        const n_layer = header.getInt(u32, "clip.vision.block_count") catch return error.UnsupportedMmproj;
        const d_embd = header.getInt(u32, "clip.vision.embedding_length") catch return error.UnsupportedMmproj;
        const d_ff = header.getInt(u32, "clip.vision.feed_forward_length") catch return error.UnsupportedMmproj;
        const n_head = header.getInt(u32, "clip.vision.attention.head_count") catch return error.UnsupportedMmproj;
        const d_proj = header.getInt(u32, "clip.vision.projection_dim") catch return error.UnsupportedMmproj;
        const patch_size = header.getInt(u32, "clip.vision.patch_size") catch 16;
        const merge_size = header.getInt(u32, "clip.vision.spatial_merge_size") catch 2;
        const eps: f32 = @floatCast(header.getFloat("clip.vision.attention.layer_norm_epsilon") catch 1e-6);

        if (n_head == 0 or d_embd % n_head != 0) return error.UnsupportedMmproj;
        const d_head = d_embd / n_head;
        if (d_head != 72 or patch_size != 16 or merge_size != 2) return error.UnsupportedMmproj;

        // Read optional image mean/std.
        var preproc_opts: image.PreprocessOpts = .{
            .patch_size = patch_size,
            .merge_size = merge_size,
        };
        if (header.metadata.get("clip.vision.image_mean")) |val| {
            if (val == .array and val.array == .float32 and val.array.float32.len == 3) {
                preproc_opts.mean = val.array.float32[0..3].*;
            }
        }
        if (header.metadata.get("clip.vision.image_std")) |val| {
            if (val == .array and val.array == .float32 and val.array.float32.len == 3) {
                preproc_opts.std_dev = val.array.float32[0..3].*;
            }
        }

        // Index tensors by name.
        var by_name: std.StringHashMapUnmanaged(usize) = .empty;
        defer by_name.deinit(gpa);
        try by_name.ensureTotalCapacity(gpa, @intCast(header.tensors.len));
        for (header.tensors, 0..) |t, i| {
            by_name.putAssumeCapacity(t.name, i);
        }

        const lookup_off = struct {
            fn get(h: *const gguf.Header, map: *const std.StringHashMapUnmanaged(usize), name: []const u8) Error!u64 {
                const idx = map.get(name) orelse return error.MissingTensor;
                return h.tensors[idx].offset;
            }
        }.get;

        const pos_idx = by_name.get("v.position_embd.weight") orelse return error.MissingTensor;
        const pos_n = header.tensors[pos_idx].shape[1];
        const pos_grid: u32 = @intFromFloat(@sqrt(@as(f64, @floatFromInt(pos_n))));
        if (@as(u64, pos_grid) * pos_grid != pos_n) return error.InvalidTensorShape;

        const layers = try gpa.alloc(LayerOffsets, n_layer);
        errdefer gpa.free(layers);

        var name_buf: [64]u8 = undefined;
        for (0..n_layer) |il| {
            layers[il] = .{
                .ln1_w = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.ln1.weight", .{il}) catch unreachable),
                .ln1_b = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.ln1.bias", .{il}) catch unreachable),
                .qkv_w = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.attn_qkv.weight", .{il}) catch unreachable),
                .qkv_b = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.attn_qkv.bias", .{il}) catch unreachable),
                .o_w = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.attn_out.weight", .{il}) catch unreachable),
                .o_b = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.attn_out.bias", .{il}) catch unreachable),
                .ln2_w = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.ln2.weight", .{il}) catch unreachable),
                .ln2_b = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.ln2.bias", .{il}) catch unreachable),
                .ffn_up_w = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.ffn_up.weight", .{il}) catch unreachable),
                .ffn_up_b = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.ffn_up.bias", .{il}) catch unreachable),
                .ffn_down_w = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.ffn_down.weight", .{il}) catch unreachable),
                .ffn_down_b = try lookup_off(&header, &by_name, std.fmt.bufPrint(&name_buf, "v.blk.{d}.ffn_down.bias", .{il}) catch unreachable),
            };
        }

        const offsets: TensorOffsets = .{
            .patch_w0 = try lookup_off(&header, &by_name, "v.patch_embd.weight"),
            .patch_w1 = try lookup_off(&header, &by_name, "v.patch_embd.weight.1"),
            .patch_b = try lookup_off(&header, &by_name, "v.patch_embd.bias"),
            .pos_embd = header.tensors[pos_idx].offset,
            .post_ln_w = try lookup_off(&header, &by_name, "v.post_ln.weight"),
            .post_ln_b = try lookup_off(&header, &by_name, "v.post_ln.bias"),
            .mm0_w = try lookup_off(&header, &by_name, "mm.0.weight"),
            .mm0_b = try lookup_off(&header, &by_name, "mm.0.bias"),
            .mm2_w = try lookup_off(&header, &by_name, "mm.2.weight"),
            .mm2_b = try lookup_off(&header, &by_name, "mm.2.bias"),
            .layers = layers,
        };

        const weights_bytes = header.file_size - header.data_offset;
        const path_copy = try gpa.dupe(u8, mmproj_path);
        errdefer gpa.free(path_copy);

        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernel_image, &jit);
        errdefer module.unload() catch {};

        return .{
            .path = path_copy,
            .data_offset = header.data_offset,
            .weights_bytes = weights_bytes,
            .n_layer = n_layer,
            .d_embd = d_embd,
            .d_ff = d_ff,
            .n_head = n_head,
            .d_head = d_head,
            .d_proj = d_proj,
            .patch_size = patch_size,
            .merge_size = merge_size,
            .pos_grid = pos_grid,
            .eps = eps,
            .preproc_opts = preproc_opts,
            .offsets = offsets,
            .module = module,
            .fn_patch_embed = try module.function("visionPatchEmbed"),
            .fn_layernorm = try module.function("visionLayerNorm"),
            .fn_gemm_bf16 = try module.function("visionGemmBf16"),
            .fn_rope_2d = try module.function("visionRope2d"),
            .fn_flash_attn = try module.function("visionFlashAttn"),
        };
    }

    /// Release CPU metadata, pinned host mirror (if populated), and unload the CUDA kernel module.
    pub fn deinit(self: *VisionEncoder, gpa: Allocator) void {
        if (self.pinned_weights) |buf| cuda.memory.freeHost(buf) catch {};
        self.module.unload() catch {};
        gpa.free(self.offsets.layers);
        gpa.free(self.path);
        self.* = undefined;
    }

    fn alignUp(v: u64, a: u64) u64 {
        return (v + a - 1) & ~(a - 1);
    }

    const ScratchLayout = struct {
        off_chw: u64,
        off_x: u64,
        off_x_norm: u64,
        off_work_a: u64,
        off_work_b: u64,
        total_bytes: u64,
    };

    fn scratchLayout(self: *const VisionEncoder, max_n_patches: u32) ScratchLayout {
        const n_p: u64 = max_n_patches;
        const n_img: u64 = n_p / 4;
        const d: u64 = self.d_embd;
        const d_ff: u64 = self.d_ff;
        const d_merge: u64 = d * 4;
        const d_proj: u64 = self.d_proj;

        var cur: u64 = 0;
        const off_chw = cur;
        cur = alignUp(cur + n_p * 768 * @sizeOf(f32), 256);
        const off_x = cur;
        cur = alignUp(cur + n_p * d * @sizeOf(f32), 256);
        const off_x_norm = cur;
        cur = alignUp(cur + n_p * d * @sizeOf(f32), 256);
        const off_work_a = cur;
        const work_a_elems = @max(@max(n_p * 3 * d, n_p * d_ff), n_img * d_merge);
        cur = alignUp(cur + work_a_elems * @sizeOf(f32), 256);
        const off_work_b = cur;
        const work_b_elems = @max(n_p * d, n_img * d_proj);
        cur = alignUp(cur + work_b_elems * @sizeOf(f32), 256);

        return .{
            .off_chw = off_chw,
            .off_x = off_x,
            .off_x_norm = off_x_norm,
            .off_work_a = off_work_a,
            .off_work_b = off_work_b,
            .total_bytes = cur,
        };
    }

    /// Encode one or more raw RGB images ephemerally: loads mmproj weights
    /// once into temporary VRAM (respecting `vram_ceiling_bytes`, optionally
    /// borrowing VRAM via `borrow`), encodes every image, copies embeddings to
    /// host, and immediately frees all vision VRAM.
    pub fn encodeBatch(
        self: *VisionEncoder,
        gpa: Allocator,
        io: std.Io,
        raw_images: []const image.RgbImage,
        stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
    ) Error![]EncodedImage {
        if (raw_images.len == 0) return &.{};

        // 1. CPU preprocess every image first so we know exact max scratch VRAM.
        const preprocs = try gpa.alloc(image.PreprocessedImage, raw_images.len);
        var pre_done: usize = 0;
        defer {
            for (preprocs[0..pre_done]) |*p| p.deinit(gpa);
            gpa.free(preprocs);
        }
        var max_patches: u32 = 0;
        for (raw_images, 0..) |rgb, i| {
            preprocs[i] = try image.preprocessQwen3Vl(gpa, rgb, self.preproc_opts);
            pre_done = i + 1;
            const n_p = preprocs[i].nTokens() * 4;
            if (n_p > max_patches) max_patches = n_p;
        }

        const scratch = self.scratchLayout(max_patches);
        const total_vram_need: u64 = alignUp(self.weights_bytes, 256) + scratch.total_bytes;

        // 2. Enforce strict <= 22 GiB total card VRAM ceiling (borrowing elastic slabs if needed).
        var borrow_handle: ?u64 = null;
        defer if (borrow) |hook| {
            if (borrow_handle) |h| hook.release(hook.ctx, h);
        };

        const safety_margin: u64 = 128 * 1024 * 1024;
        const mi0 = try cuda.memInfo();
        const used0: u64 = mi0.total - mi0.free;
        if (used0 + total_vram_need + safety_margin > self.vram_ceiling_bytes) {
            if (borrow) |hook| {
                const deficit = (used0 + total_vram_need + safety_margin) - self.vram_ceiling_bytes;
                borrow_handle = hook.acquire(hook.ctx, deficit);
            }
            const mi1 = try cuda.memInfo();
            const used1: u64 = mi1.total - mi1.free;
            if (used1 + total_vram_need > self.vram_ceiling_bytes) {
                return error.VramLimitExceeded;
            }
        }

        // 3. Allocate ephemeral device arena (weights + scratch), guaranteed freed on exit.
        const arena_dev = try cuda.memory.alloc(total_vram_need);
        defer cuda.memory.free(arena_dev) catch {};

        const weights_dev: DevicePtr = arena_dev;
        const scratch_dev: DevicePtr = arena_dev + alignUp(self.weights_bytes, 256);

        // 4. Stream BF16/F32 mmproj tensor data into `weights_dev` in 32 MiB chunks.
        try self.uploadWeights(gpa, io, weights_dev);

        // 5. Encode each image and copy `[nx*ny, d_proj]` F32 embeddings to host.
        const results = try gpa.alloc(EncodedImage, raw_images.len);
        var res_done: usize = 0;
        errdefer {
            for (results[0..res_done]) |*r| r.deinit(gpa);
            gpa.free(results);
        }

        for (preprocs, 0..) |pre, i| {
            const embd = try self.runOne(gpa, weights_dev, scratch_dev, scratch, pre, stream);
            results[i] = .{
                .nx = pre.nx,
                .ny = pre.ny,
                .d_proj = self.d_proj,
                .embd = embd,
            };
            res_done = i + 1;
        }

        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        return results;
    }

    fn uploadWeights(self: *VisionEncoder, gpa: Allocator, io: std.Io, dst_dev: DevicePtr) Error!void {
        // Lazily cache `mmproj` weights in pinned host RAM on first vision call so
        // subsequent requests transfer via a single full-bandwidth PCIe DMA (~70 ms)
        // with zero disk I/O and 0 MiB VRAM at rest.
        if (self.pinned_weights == null) {
            if (cuda.memory.hostAlloc(@intCast(self.weights_bytes), .{})) |buf| {
                const file = std.Io.Dir.openFileAbsolute(io, self.path, .{}) catch {
                    cuda.memory.freeHost(buf) catch {};
                    return error.ReadFailed;
                };
                defer file.close(io);
                const slice: []u8 = buf;
                var done: usize = 0;
                const chunk_cap: usize = 32 * 1024 * 1024;
                while (done < slice.len) {
                    const want = @min(chunk_cap, slice.len - done);
                    _ = file.readPositionalAll(io, slice[done .. done + want], self.data_offset + @as(u64, done)) catch {
                        cuda.memory.freeHost(buf) catch {};
                        return error.ReadFailed;
                    };
                    done += want;
                }
                self.pinned_weights = buf;
            } else |_| {
                // Fall back to streaming pageable upload if pinned RAM is unavailable.
            }
        }
        if (self.pinned_weights) |buf| {
            try cuda.memory.copyHtoD(dst_dev, buf);
            return;
        }

        const file = std.Io.Dir.openFileAbsolute(io, self.path, .{}) catch return error.ReadFailed;
        defer file.close(io);

        const chunk_cap: usize = 32 * 1024 * 1024;
        const stage = try gpa.alloc(u8, @min(chunk_cap, self.weights_bytes));
        defer gpa.free(stage);

        var done: u64 = 0;
        while (done < self.weights_bytes) {
            const want: usize = @intCast(@min(@as(u64, stage.len), self.weights_bytes - done));
            _ = file.readPositionalAll(io, stage[0..want], self.data_offset + done) catch return error.ReadFailed;
            try cuda.memory.copyHtoD(dst_dev + done, stage[0..want]);
            done += want;
        }
    }

    fn runOne(
        self: *const VisionEncoder,
        gpa: Allocator,
        w_dev: DevicePtr,
        s_dev: DevicePtr,
        scratch: ScratchLayout,
        pre: image.PreprocessedImage,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        const n_img: u32 = pre.nTokens();
        const n_patches: u32 = n_img * 4;
        const d: u32 = self.d_embd;
        const d_ff: u32 = self.d_ff;
        const d_merge: u32 = d * 4;
        const d_proj: u32 = self.d_proj;

        const d_chw = s_dev + scratch.off_chw;
        const d_x = s_dev + scratch.off_x;
        const d_x_norm = s_dev + scratch.off_x_norm;
        const d_work_a = s_dev + scratch.off_work_a;
        const d_work_b = s_dev + scratch.off_work_b;

        try cuda.memory.copyHtoD(d_chw, std.mem.sliceAsBytes(pre.chw));

        // 1. Patch Conv3D (w0 + w1) + bias + bilinear pos_embd + 2x2 spatial-merge order.
        try cuda.launch(self.fn_patch_embed, .{
            .grid = .{ .x = n_patches },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{
            d_chw,
            w_dev + self.offsets.patch_w0,
            w_dev + self.offsets.patch_w1,
            w_dev + self.offsets.patch_b,
            w_dev + self.offsets.pos_embd,
            d_x,
            pre.nx,
            pre.ny,
            d,
            self.pos_grid,
        });

        const kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.d_head)));

        // 2. 27 ViT transformer blocks.
        for (self.offsets.layers) |lyr| {
            // LN1 -> d_x_norm
            try cuda.launch(self.fn_layernorm, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{
                d_x,
                w_dev + lyr.ln1_w,
                w_dev + lyr.ln1_b,
                d_x_norm,
                d,
                self.eps,
            });

            // QKV GEMM: [n_patches, 1152] @ [3456, 1152]^T + qkv_b -> d_work_a
            try self.launchGemm(d_x_norm, w_dev + lyr.qkv_w, w_dev + lyr.qkv_b, 0, d_work_a, n_patches, 3 * d, d, 0, stream);

            // 2D Vision RoPE in-place on Q and K in d_work_a.
            try cuda.launch(self.fn_rope_2d, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{
                d_work_a,
                pre.nx,
                self.n_head,
            });

            // Bidirectional FlashAttention -> d_work_b [n_patches, 1152]
            try cuda.launch(self.fn_flash_attn, .{
                .grid = .{ .x = (n_patches + 7) / 8, .y = self.n_head },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{
                d_work_a,
                d_work_b,
                n_patches,
                self.n_head,
                kq_scale,
            });

            // Attention output proj + residual add: d_x = d_work_b @ o_w^T + o_b + d_x
            try self.launchGemm(d_work_b, w_dev + lyr.o_w, w_dev + lyr.o_b, d_x, d_x, n_patches, d, d, 2, stream);

            // LN2 -> d_x_norm
            try cuda.launch(self.fn_layernorm, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{
                d_x,
                w_dev + lyr.ln2_w,
                w_dev + lyr.ln2_b,
                d_x_norm,
                d,
                self.eps,
            });

            // FFN up + GELU(tanh) -> d_work_a [n_patches, 4304]
            try self.launchGemm(d_x_norm, w_dev + lyr.ffn_up_w, w_dev + lyr.ffn_up_b, 0, d_work_a, n_patches, d_ff, d, 1, stream);

            // FFN down + residual add: d_x = d_work_a @ ffn_down_w^T + ffn_down_b + d_x
            try self.launchGemm(d_work_a, w_dev + lyr.ffn_down_w, w_dev + lyr.ffn_down_b, d_x, d_x, n_patches, d, d_ff, 2, stream);
        }

        // 3. Post-LayerNorm (`v.post_ln`) on `[n_patches, 1152]` -> `d_x_norm`.
        // Since patches are already in 2x2 spatial-merge order, reinterpreting
        // `d_x_norm` as `[n_img, 4 * 1152 = 4608]` performs the 2x2 merge for free!
        try cuda.launch(self.fn_layernorm, .{
            .grid = .{ .x = n_patches },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{
            d_x,
            w_dev + self.offsets.post_ln_w,
            w_dev + self.offsets.post_ln_b,
            d_x_norm,
            d,
            self.eps,
        });

        // 4. Multimodal MLP projector: `mm.0` (4608 -> 4608) + GELU -> `mm.2` (4608 -> 2048).
        try self.launchGemm(d_x_norm, w_dev + self.offsets.mm0_w, w_dev + self.offsets.mm0_b, 0, d_work_a, n_img, d_merge, d_merge, 1, stream);
        try self.launchGemm(d_work_a, w_dev + self.offsets.mm2_w, w_dev + self.offsets.mm2_b, 0, d_work_b, n_img, d_proj, d_merge, 0, stream);

        // 5. Copy `[n_img, d_proj]` F32 embeddings back to host.
        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        const out = try gpa.alloc(f32, @as(usize, n_img) * d_proj);
        errdefer gpa.free(out);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), d_work_b);
        return out;
    }

    fn launchGemm(
        self: *const VisionEncoder,
        x: DevicePtr,
        w: DevicePtr,
        bias: DevicePtr,
        residual: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        m_cols: u32,
        k_dim: u32,
        epilogue: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        try cuda.launch(self.fn_gemm_bf16, .{
            .grid = .{ .x = (m_cols + 63) / 64, .y = (n_rows + 63) / 64 },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{
            x,
            w,
            bias,
            residual,
            out,
            n_rows,
            m_cols,
            k_dim,
            epilogue,
        });
    }
};
