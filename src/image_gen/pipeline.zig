//! High-level ephemeral image generation & multi-ref editing pipeline (`#83` Lot 5).
//!
//! Provides a model-agnostic `ImageGenBackend` interface (currently implemented
//! by `QwenImage21Pipeline`, designed to also host `Ideogram46Pipeline`) with:
//! - **0 MiB VRAM at rest**: every stage (VAE encode, Qwen3-VL 8B text encoder,
//!   DiT denoising, VAE decode) loads, runs, and frees 100% of VRAM sequentially.
//! - **Arbitration hooks (`VramHooks`)**: lets `src/serve/vram_arbiter.zig`
//!   borrow/restore `ElasticExpertPool` slabs without introducing any dependency
//!   from `src/image_gen` onto `src/serve`.
//! - **Native BPE tokenization + pure-Zig PNG encoding + `vision.image` decoding**.

const std = @import("std");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const weights = @import("weights");
const root = @import("root.zig");
const png = @import("png.zig");
const vae_mod = @import("vae.zig");
const flux2_vae_mod = @import("flux2_vae.zig");
const dit_mod = @import("qwen_image21.zig");
const lora_mod = @import("lora.zig");
const ideogram_mod = @import("ideogram46.zig");
const te_mod = @import("qwen3vl.zig");
const taylorseer_mod = @import("taylorseer.zig");
const dicache_mod = @import("dicache.zig");
const events = @import("events.zig");
const region_mod = @import("region.zig");
const schedule_mod = @import("schedule.zig");
const vram_plan = @import("vram_plan.zig");
const helpers = @import("pipeline_helpers.zig");
const rgbToF3201Resize = helpers.rgbToF3201Resize;
const rgbToF3201Crop = helpers.rgbToF3201Crop;
const rgbToRgbaF32Resize = helpers.rgbToRgbaF32Resize;
const rgbToRgbaF32Crop = helpers.rgbToRgbaF32Crop;
const fillGaussian = helpers.fillGaussian;

/// Re-exported edit region descriptor (`[y0, x0, y1, x1]` on `0..1000`, `#172`).
pub const Region = region_mod.Region;
/// Re-exported VRAM shortage diagnostics for HTTP `507 vram_too_small` (`#178`).
pub const VramShortage = vram_plan.VramShortage;
/// Re-exported decoded image event for per-image SSE flushing (`#179`).
pub const ImageEvent = events.ImageEvent;

/// Re-exported coarse execution stage (`waiting`, `encode`, `denoise`, `decode`, `#170`).
pub const Stage = events.Stage;
/// Re-exported per-step latent event (`#170`).
pub const StepEvent = events.StepEvent;
/// Re-exported host step/stage observer (`#170`).
pub const StepObserver = events.StepObserver;

const Allocator = std.mem.Allocator;
const log = std.log.scoped(.image_gen);

/// Host-RAM single-entry prompt conditioning cache (`<= 16 MiB`, `#86`).
///
/// Keyed by exact tokenized prompt IDs (guarded by a Wyhash fast path), so
/// seed re-rolls or resolution/step tweaks on the same prompt skip the
/// ephemeral 6.75 GiB `Qwen3-VL 8B` text encoder completely (`0.0 ms` TE).
pub const PromptCondCache = struct {
    /// Hard host-RAM cap (`16 MiB`, covers both Qwen-Image-2.1 and 13-tap Ideogram 4.6 prompts).
    pub const max_cached_bytes: usize = 16 * 1024 * 1024;

    /// Borrowed view returned on cache hit (valid until the next `storeOwned`/`deinit`).
    pub const Hit = struct {
        hidden: []const f32,
        n_tokens: u32,
        dim: u32,
    };

    hash: u64 = 0,
    tokens: []u32 = &.{},
    hidden: []f32 = &.{},
    n_tokens: u32 = 0,
    dim: u32 = 0,

    /// Free owned token key and cached conditioning tensor.
    pub fn deinit(self: *PromptCondCache, gpa: Allocator) void {
        if (self.tokens.len > 0) gpa.free(self.tokens);
        if (self.hidden.len > 0) gpa.free(self.hidden);
        self.* = .{};
    }

    /// Look up cached conditioning by exact token-ID match.
    pub fn lookup(self: *const PromptCondCache, ids: []const u32) ?Hit {
        if (ids.len == 0 or self.tokens.len != ids.len or self.hidden.len == 0) return null;
        if (self.hash != hashIds(ids)) return null;
        if (!std.mem.eql(u32, self.tokens, ids)) return null;
        return .{ .hidden = self.hidden, .n_tokens = self.n_tokens, .dim = self.dim };
    }

    /// Take ownership of `hidden` (`gpa`-allocated) if it fits under `max_cached_bytes`.
    /// Returns `true` when ownership was transferred into the cache (caller must NOT free `hidden`);
    /// returns `false` when over cap (caller retains ownership and must free `hidden`).
    pub fn storeOwned(
        self: *PromptCondCache,
        gpa: Allocator,
        ids: []const u32,
        hidden: []f32,
        n_tokens: u32,
        dim: u32,
    ) error{OutOfMemory}!bool {
        if (ids.len == 0 or hidden.len == 0) return false;
        if (hidden.len * @sizeOf(f32) > max_cached_bytes) return false;
        const tok_copy = try gpa.dupe(u32, ids);
        self.deinit(gpa);
        self.hash = hashIds(ids);
        self.tokens = tok_copy;
        self.hidden = hidden;
        self.n_tokens = n_tokens;
        self.dim = dim;
        return true;
    }

    fn hashIds(ids: []const u32) u64 {
        return std.hash.Wyhash.hash(0x517cc1b727220a95, std.mem.sliceAsBytes(ids));
    }
};

/// Unified host-level VRAM arbitration hook (`cuda.transfer.ResourceHook`).
pub const VramHooks = cuda.transfer.ResourceHook;

/// Maximum number of seeds accepted in a single macro-batched request (`#112`).
pub const max_batch_seeds: usize = 8;

/// Request parameters for text-to-image generation or multi-reference image editing.
pub const GenerateRequest = struct {
    prompt: []const u8,
    width: u32 = 1024,
    height: u32 = 1024,
    /// Optional denoising steps (`null` uses model default: `8` Turbo / `40` Base / `12` Ideogram 4.6).
    steps: ?u32 = null,
    /// Optional legacy shift override (`null` selects the checkpoint's official schedule, `#177`).
    shift: ?f32 = null,
    /// Optional explicit sigma schedule (`2..100` strictly decreasing values <= 1.0, `#177`).
    sigmas: ?[]const f32 = null,
    seed: ?u64 = null,
    /// Optional multi-seed macro-batch (`1..8` seeds, `#112`). When non-empty, `generateBatch`
    /// runs all seeds in a single `VramArbiter` DiT + VAE residency window.
    seeds: []const u64 = &.{},
    /// Flow-matching `img2img` denoise strength in `[0.05, 1.0]` (`1.0` = full T2I/edit from pure noise, `#112`).
    denoise: f32 = 1.0,
    /// Emit 4-channel RGBA PNG (`true`) or standard 3-channel RGB PNG (`false`).
    rgba: bool = false,
    /// Optional encoded reference images (PNG/JPEG/BMP/PPM bytes) for editing.
    ref_images: []const []const u8 = &.{},
    /// Optional target reference-image resolution (`0` = smart auto-cap preserving aspect ratio,
    /// `128..2048` = explicit target area rounded to multiple of 32).
    ref_resolution: u32 = 0,
    /// Optional single ephemeral BF16 DiT LoRA path (`Qwen-Image-2.1`, legacy shorthand for `loras`).
    lora_path: ?[]const u8 = null,
    /// Strength multiplier applied to `lora_path` (`[-4.0, 4.0]`, `0.0` = identity bypass).
    lora_strength: f32 = 1.0,
    /// Optional multi-LoRA list (`0..4` adapters, `#176`); overrides `lora_path` when non-empty.
    loras: []const lora_mod.Spec = &.{},
    /// Optional TaylorSeer DiT output forecasting (`#95`; `.disabled` by default -> bit-exact).
    taylorseer: taylorseer_mod.Config = .disabled,
    /// Optional DiCache online shallow-probe adaptive caching (`#96`; `.disabled` by default -> bit-exact).
    dicache: dicache_mod.Config = .disabled,
    /// Optional per-step & stage host observer (`null` = bit-exact zero-cost path, `#170`).
    observer: ?StepObserver = null,
    /// Optional cooperative cancel flag checked between stages and Euler steps (`#170`).
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    /// Optional edit region `[y0, x0, y1, x1]` on `0..1000` (`#172`; requires `ref_images.len > 0` and matching output size).
    region: ?Region = null,
    /// Optional out-param populated when pre-flight rejects the request with `error.VramTooSmall` (`#178`).
    vram_shortage: ?*VramShortage = null,
};

/// Result returned by `ImageGenBackend.generate`.
pub const GenerateResult = struct {
    png_bytes: []u8,
    width: u32,
    height: u32,
    seed: u64,
    te_ms: f64,
    dit_ms: f64,
    vae_ms: f64,

    /// Free owned PNG bytes.
    pub fn deinit(self: *GenerateResult, gpa: Allocator) void {
        gpa.free(self.png_bytes);
        self.* = undefined;
    }
};

/// Single generated image entry inside `GenerateBatchResult` (`#112`).
pub const BatchItem = struct {
    png_bytes: []u8,
    seed: u64,
};

/// Result returned by `ImageGenBackend.generateBatch` (`#112`).
pub const GenerateBatchResult = struct {
    items: []BatchItem,
    width: u32,
    height: u32,
    te_ms: f64,
    dit_ms: f64,
    vae_ms: f64,

    /// Free all owned PNG byte slices and the `items` array.
    pub fn deinit(self: *GenerateBatchResult, gpa: Allocator) void {
        for (self.items) |it| gpa.free(it.png_bytes);
        gpa.free(self.items);
        self.* = undefined;
    }
};

/// Errors returned by `ImageGenBackend`.
pub const Error = error{
    InvalidDimensions,
    InvalidPrompt,
    InvalidRegion,
    RegionSizeMismatch,
    VramLimitExceeded,
    VramTooSmall,
    Cancelled,
    OutOfMemory,
} || dit_mod.Error || ideogram_mod.Error || te_mod.Error || vae_mod.Error || flux2_vae_mod.Error || tokenizer.Error || vision.image.Error;

/// Prompt encoding convention expected by an image generation model (`#111`).
pub const PromptFormat = enum {
    natural_text,
    json_bbox,

    /// Wire string advertised in `GET /v1/capabilities`.
    pub fn asStr(self: PromptFormat) []const u8 {
        return switch (self) {
            .natural_text => "natural_text",
            .json_bbox => "json_bbox",
        };
    }
};

/// Capability metadata advertised per image backend in `GET /v1/capabilities` (`#111`, `#177`).
pub const BackendMeta = struct {
    family: []const u8 = "Qwen-Image-2.1",
    prompt_format: PromptFormat = .natural_text,
    supports_rgba: bool = false,
    supports_denoise: bool = false,
    supports_lora: bool = false,
    default_steps: u32 = schedule_mod.qwen21_turbo_default_steps,
    sizes: schedule_mod.ModelSizeSpec = schedule_mod.qwen21_sizes,
};

/// Model-agnostic ephemeral image generation handle (used by `src/serve/image_http.zig`).
pub const ImageGenBackend = struct {
    ctx: *anyopaque,
    model_name: []const u8,
    meta: BackendMeta = .{},
    generateFn: *const fn (ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult,
    generateBatchFn: ?*const fn (ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult = null,
    /// Optional live `max_pixels_now` probe accounting for current VRAM ceiling & other programs (`#178`).
    maxPixelsNowFn: ?*const fn (ctx: *anyopaque) u64 = null,

    /// Returns the largest pixel count that currently fits in available VRAM (capped at `meta.sizes.max_pixels`, `#178`).
    pub fn maxPixelsNow(self: ImageGenBackend) u64 {
        if (self.maxPixelsNowFn) |f| return @min(self.meta.sizes.max_pixels, f(self.ctx));
        return self.meta.sizes.max_pixels;
    }

    /// Run one ephemeral generation or multi-ref edit and return PNG bytes.
    pub fn generate(self: ImageGenBackend, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
        return self.generateFn(self.ctx, gpa, io, req);
    }

    /// Run a single-window multi-seed macro-batch (`1..8` seeds, `#112`).
    /// Falls back to sequential `generateFn` calls when `generateBatchFn == null`.
    pub fn generateBatch(self: ImageGenBackend, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult {
        if (self.generateBatchFn) |batch_fn| {
            return batch_fn(self.ctx, gpa, io, req);
        }
        var single_seed = [1]u64{req.seed orelse 0};
        const seeds: []const u64 = if (req.seeds.len > 0) req.seeds else &single_seed;
        if (seeds.len > max_batch_seeds) return error.InvalidDimensions;

        const items = try gpa.alloc(BatchItem, seeds.len);
        var completed: usize = 0;
        errdefer {
            for (items[0..completed]) |it| gpa.free(it.png_bytes);
            gpa.free(items);
        }

        var te_ms: f64 = 0.0;
        var dit_ms: f64 = 0.0;
        var vae_ms: f64 = 0.0;
        var width: u32 = req.width;
        var height: u32 = req.height;
        for (seeds, 0..) |s, idx| {
            var sub = req;
            sub.seed = if (req.seeds.len > 0 or req.seed != null) s else null;
            sub.seeds = &.{};
            const one = try self.generateFn(self.ctx, gpa, io, sub);
            items[idx] = .{ .png_bytes = one.png_bytes, .seed = one.seed };
            completed = idx + 1;
            width = one.width;
            height = one.height;
            te_ms += one.te_ms;
            dit_ms += one.dit_ms;
            vae_ms += one.vae_ms;
        }
        return .{
            .items = items,
            .width = width,
            .height = height,
            .te_ms = te_ms,
            .dit_ms = dit_ms,
            .vae_ms = vae_ms,
        };
    }
};

/// File paths and runtime limits for `QwenImage21Pipeline`.
pub const QwenImage21Config = struct {
    dit_path: []const u8,
    te_path: []const u8,
    vae_path: []const u8,
    tokenizer_dir: []const u8,
    model_name: []const u8 = "qwen-image-2.1-turbo",
    vram_ceiling_bytes: u64 = dit_mod.default_vram_ceiling_bytes,
    vram_hooks: ?VramHooks = null,
};

const system_prefix = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n";
const assistant_suffix = "<|im_end|>\n<|im_start|>assistant\n";

const SharedHostResources = struct {
    fns: root.KernelFns,
    tok: tokenizer.Tokenizer,
    te: te_mod.Qwen3VlEncoder,
    cuda_ctx: ?cuda.Context,

    fn open(gpa: Allocator, io: std.Io, kernel_image: [:0]const u8, cfg: QwenImage21Config) Error!SharedHostResources {
        const cuda_ctx = cuda.Context.current() catch null;
        var fns = try root.KernelFns.load(kernel_image);
        errdefer fns.unload();

        var tok = try tokenizer.Tokenizer.fromHfDir(gpa, io, cfg.tokenizer_dir);
        errdefer tok.deinit();

        var te = try te_mod.Qwen3VlEncoder.open(gpa, io, cfg.te_path);
        errdefer te.deinit(gpa);
        te.vram_ceiling_bytes = cfg.vram_ceiling_bytes;

        return .{ .fns = fns, .tok = tok, .te = te, .cuda_ctx = cuda_ctx };
    }

    fn deinit(self: *SharedHostResources, gpa: Allocator) void {
        self.te.deinit(gpa);
        self.tok.deinit();
        self.fns.unload();
    }
};

fn validateBatchRequest(req: GenerateRequest, default_steps: u32, sizes: schedule_mod.ModelSizeSpec) Error!u32 {
    if (req.prompt.len == 0) return error.InvalidPrompt;
    schedule_mod.validateSize(sizes, req.width, req.height) catch return error.InvalidDimensions;
    if (req.sigmas) |cs| {
        schedule_mod.validateCustomSigmas(cs) catch return error.InvalidDimensions;
    }
    const steps = req.steps orelse default_steps;
    if (steps == 0 or steps > 100) return error.InvalidDimensions;
    if (!std.math.isFinite(req.denoise) or req.denoise < 0.05 or req.denoise > 1.0) return error.InvalidDimensions;
    if (req.ref_resolution != 0 and (req.ref_resolution < 128 or req.ref_resolution > 2048)) return error.InvalidDimensions;
    if (!std.math.isFinite(req.lora_strength) or req.lora_strength < -4.0 or req.lora_strength > 4.0) return error.InvalidDimensions;
    if (req.loras.len > lora_mod.max_loras) return error.InvalidDimensions;
    for (req.loras) |ls| {
        if (!std.math.isFinite(ls.strength) or ls.strength < -4.0 or ls.strength > 4.0) return error.InvalidDimensions;
    }
    if (req.seeds.len > max_batch_seeds) return error.InvalidDimensions;
    if (req.region) |reg| {
        try reg.validate();
        if (req.ref_images.len == 0) return error.InvalidRegion;
    }
    return steps;
}

/// Target dimensions and resize flag computed for one reference image.
pub const RefDims = struct {
    w: u32,
    h: u32,
    needs_resize: bool,
};

/// Computes reference image dimensions preserving aspect ratio (matching ComfyUI
/// `TextEncodeQwenImage21`: `w = round(sqrt(res^2 * ratio) / 32) * 32`).
///
/// - When `ref_resolution > 0`: targets `ref_resolution x ref_resolution` area explicitly.
/// - When `ref_resolution == 0`: applies a smart VRAM-safe auto-cap (`1024` for 1–2 refs,
///   `768` for 3–4 refs, `512` for 5+ refs) only downscaling images whose area exceeds the cap.
pub fn computeRefDimensions(src_w: u32, src_h: u32, n_refs: usize, ref_resolution: u32) RefDims {
    const safe_w: u32 = @max(src_w, 16);
    const safe_h: u32 = @max(src_h, 16);

    const target_res: ?u32 = blk: {
        if (ref_resolution > 0) break :blk ref_resolution;
        const auto_cap: u32 = if (n_refs >= 5) 512 else if (n_refs >= 3) 768 else 1024;
        const src_area: u64 = @as(u64, safe_w) * safe_h;
        const cap_area: u64 = @as(u64, auto_cap) * auto_cap;
        if (src_area > cap_area) break :blk auto_cap;
        break :blk null;
    };

    if (target_res) |res| {
        const ratio: f64 = @as(f64, @floatFromInt(safe_w)) / @as(f64, @floatFromInt(safe_h));
        const res_f: f64 = @floatFromInt(res);
        const raw_w = @sqrt(res_f * res_f * ratio);
        const raw_h = @sqrt(res_f * res_f / ratio);
        const w_round: u32 = @intFromFloat(@round(raw_w / 32.0));
        const h_round: u32 = @intFromFloat(@round(raw_h / 32.0));
        const w: u32 = std.math.clamp(@max(w_round, 1) * 32, 32, 2048);
        const h: u32 = std.math.clamp(@max(h_round, 1) * 32, 32, 2048);
        return .{ .w = w, .h = h, .needs_resize = (w != src_w or h != src_h) };
    }

    const w: u32 = @max((safe_w / 16) * 16, 16);
    const h: u32 = @max((safe_h / 16) * 16, 16);
    return .{ .w = w, .h = h, .needs_resize = false };
}

fn generateSingleFromBatch(self: anytype, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
    var single = req;
    single.seeds = &.{};
    const batch = try self.generateBatch(gpa, io, single);
    defer gpa.free(batch.items);
    return .{
        .png_bytes = batch.items[0].png_bytes,
        .width = batch.width,
        .height = batch.height,
        .seed = batch.items[0].seed,
        .te_ms = batch.te_ms,
        .dit_ms = batch.dit_ms,
        .vae_ms = batch.vae_ms,
    };
}

fn acquireVramHook(vram_hooks: ?VramHooks, need_bytes: u64) Error!void {
    if (vram_hooks) |h| {
        if (!h.acquire(need_bytes)) return error.VramLimitExceeded;
    }
}

fn releaseVramHook(vram_hooks: ?VramHooks) void {
    if (vram_hooks) |h| h.release(false);
}

/// Ephemeral `Qwen-Image-2.1` T2I + multi-ref Edit pipeline (`0 MiB` VRAM at rest).
pub const QwenImage21Pipeline = struct {
    fns: root.KernelFns,
    tok: tokenizer.Tokenizer,
    te: te_mod.Qwen3VlEncoder,
    dit: dit_mod.QwenImage21Dit,
    vae: vae_mod.QwenImage21Vae,
    model_name: []const u8,
    is_turbo: bool = true,
    cuda_ctx: ?cuda.Context = null,
    vram_hooks: ?VramHooks = null,
    te_cache: PromptCondCache = .{},
    mu: std.Io.Mutex = .init,

    /// Load kernel module, HF BPE tokenizer, and parse all 3 Safetensors headers (`0 MiB` weight VRAM).
    pub fn open(gpa: Allocator, io: std.Io, kernel_image: [:0]const u8, cfg: QwenImage21Config) Error!QwenImage21Pipeline {
        var shared = try SharedHostResources.open(gpa, io, kernel_image, cfg);
        errdefer shared.deinit(gpa);

        var dit = try dit_mod.QwenImage21Dit.open(gpa, io, cfg.dit_path);
        errdefer dit.deinit(gpa);
        dit.vram_ceiling_bytes = cfg.vram_ceiling_bytes;

        var vae = try vae_mod.QwenImage21Vae.open(gpa, io, cfg.vae_path);
        errdefer vae.deinit(gpa);
        vae.vram_ceiling_bytes = cfg.vram_ceiling_bytes;

        return .{
            .fns = shared.fns,
            .tok = shared.tok,
            .te = shared.te,
            .dit = dit,
            .vae = vae,
            .model_name = cfg.model_name,
            .is_turbo = schedule_mod.isTurboName(cfg.model_name) or schedule_mod.isTurboName(cfg.dit_path),
            .cuda_ctx = shared.cuda_ctx,
            .vram_hooks = cfg.vram_hooks,
        };
    }

    /// Release all CPU resources and the CUDA kernel module.
    pub fn deinit(self: *QwenImage21Pipeline, gpa: Allocator) void {
        self.te_cache.deinit(gpa);
        self.vae.deinit(gpa);
        self.dit.deinit(gpa);
        self.te.deinit(gpa);
        self.tok.deinit();
        self.fns.unload();
        self.* = undefined;
    }

    /// Return a type-erased `ImageGenBackend` handle for HTTP dispatch.
    pub fn backend(self: *QwenImage21Pipeline) ImageGenBackend {
        return .{
            .ctx = self,
            .model_name = self.model_name,
            .meta = .{
                .family = "Qwen-Image-2.1",
                .prompt_format = .natural_text,
                .supports_rgba = true,
                .supports_denoise = true,
                .supports_lora = true,
                .default_steps = if (self.is_turbo) schedule_mod.qwen21_turbo_default_steps else schedule_mod.qwen21_base_default_steps,
                .sizes = schedule_mod.qwen21_sizes,
            },
            .generateFn = generateErased,
            .generateBatchFn = generateBatchErased,
            .maxPixelsNowFn = maxPixelsNowErased,
        };
    }

    /// Returns the largest pixel count that currently fits in available VRAM (`#178`).
    pub fn maxPixelsNow(self: *const QwenImage21Pipeline) u64 {
        return vram_plan.maxPixelsNowQwen21(&self.dit, &self.vae, self.vram_hooks, self.dit.vram_ceiling_bytes, false);
    }

    fn maxPixelsNowErased(ctx: *anyopaque) u64 {
        const self: *const QwenImage21Pipeline = @ptrCast(@alignCast(ctx));
        return self.maxPixelsNow();
    }

    fn generateErased(ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
        const self: *QwenImage21Pipeline = @ptrCast(@alignCast(ctx));
        return self.generate(gpa, io, req);
    }

    fn generateBatchErased(ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult {
        const self: *QwenImage21Pipeline = @ptrCast(@alignCast(ctx));
        return self.generateBatch(gpa, io, req);
    }

    /// Execute one serialized ephemeral T2I or multi-ref Edit request (`0 MiB` VRAM on return).
    pub fn generate(self: *QwenImage21Pipeline, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
        return generateSingleFromBatch(self, gpa, io, req);
    }

    /// Execute a serialized multi-seed macro-batch (`1..8` seeds) in ONE Ref-VAE window, ONE TE pass,
    /// ONE DiT `VramArbiter` residency window, and ONE VAE-decode residency window (`#112`, `0 MiB` VRAM on return).
    pub fn generateBatch(self: *QwenImage21Pipeline, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult {
        const def_steps: u32 = if (self.is_turbo) schedule_mod.qwen21_turbo_default_steps else schedule_mod.qwen21_base_default_steps;
        const steps = try validateBatchRequest(req, def_steps, schedule_mod.qwen21_sizes);
        try events.checkCancel(req.cancel_flag);

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        try events.checkCancel(req.cancel_flag);
        // Bind the main CUDA context on HTTP worker threads before any arbiter/GPU calls.
        if (self.cuda_ctx) |c| try c.setCurrent();

        const h_lat: u32 = req.height / 16;
        const w_lat: u32 = req.width / 16;
        var single_seed = [1]u64{req.seed orelse @as(u64, @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(io, .awake).nanoseconds))))};
        const seeds: []const u64 = if (req.seeds.len > 0) req.seeds else &single_seed;
        const batch_k = seeds.len;

        // Pre-flight check BEFORE any GPU work (`#178`): tokenize prompt + LoRA estimate + exact stage VRAM.
        var tok_res = try tokenizeQwenImage21Prompt(gpa, &self.tok, req.prompt, req.ref_images.len);
        defer tok_res.deinit(gpa);
        var single_lora = [1]lora_mod.Spec{.{ .path = req.lora_path orelse "", .strength = req.lora_strength }};
        const lora_specs: []const lora_mod.Spec = if (req.loras.len > 0) req.loras else if (req.lora_path != null) &single_lora else &.{};
        const lora_est = try lora_mod.estimateVramMany(gpa, io, lora_specs);
        const te_hit_preflight = self.te_cache.lookup(tok_res.ids);
        const est_enc_preflight: u64 = if (req.ref_images.len > 0)
            self.vae.estimateEncodeVramBytes(@max(req.height, 1024), @max(req.width, 1024)) + vram_plan.stage_margin_bytes
        else
            0;
        const est_dec_vram: u64 = self.vae.estimateDecodeVramBytes(h_lat, w_lat) + vram_plan.stage_margin_bytes;
        const est_dit_preflight: u64 = self.dit.estimateSessionVramBytes(
            h_lat,
            w_lat,
            @intCast(@max(tok_res.ids.len, 1)),
            &.{},
            true,
            lora_est.weight_bytes,
            lora_est.max_rank_pad,
        ) + vram_plan.stage_margin_bytes;
        try vram_plan.checkPreflight(
            vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes),
            .{
                .encode_bytes = est_enc_preflight,
                .te_bytes = if (te_hit_preflight != null) 0 else vram_plan.te_lease_bytes,
                .dit_bytes = est_dit_preflight,
                .decode_bytes = est_dec_vram,
            },
            self.maxPixelsNow(),
            req.vram_shortage,
        );

        // 1. Optional reference images: decode via `vision.image` & encode ONCE via ephemeral VAE.
        var ref_bufs: std.ArrayList([]f32) = .empty;
        defer {
            for (ref_bufs.items) |b| gpa.free(b);
            ref_bufs.deinit(gpa);
        }
        var ref_latents: std.ArrayList(dit_mod.RefLatent) = .empty;
        defer ref_latents.deinit(gpa);
        var owned_base_latent: ?[]f32 = null;
        defer if (owned_base_latent) |b| gpa.free(b);
        var base_latent: ?[]const f32 = null;
        var region_src_rgb: ?[]u8 = null;
        defer if (region_src_rgb) |b| gpa.free(b);

        var vae_ms: f64 = 0.0;
        if (req.ref_images.len > 0) {
            const t_enc0 = std.Io.Timestamp.now(io, .awake);
            try acquireVramObserved(self.vram_hooks, est_enc_preflight, req);
            defer self.releaseVram();
            if (req.observer) |obs| obs.emitStage(.encode);
            for (req.ref_images, 0..) |img_bytes, ri| {
                try events.checkCancel(req.cancel_flag);
                var rgb = try vision.image.decode(gpa, img_bytes);
                defer rgb.deinit(gpa);
                if (ri == 0 and req.region != null) {
                    if (rgb.width != req.width or rgb.height != req.height) return error.RegionSizeMismatch;
                    region_src_rgb = try gpa.dupe(u8, rgb.pixels);
                }
                const rdims = if (ri == 0 and req.region != null)
                    RefDims{ .w = req.width, .h = req.height, .needs_resize = false }
                else
                    computeRefDimensions(rgb.width, rgb.height, req.ref_images.len, req.ref_resolution);
                if (rdims.needs_resize) {
                    log.debug("auto-resized ref[{d}] {d}x{d} -> {d}x{d} (n_refs={d}, ref_res={d})", .{
                        ri,
                        rgb.width,
                        rgb.height,
                        rdims.w,
                        rdims.h,
                        req.ref_images.len,
                        req.ref_resolution,
                    });
                }
                const rh: u32 = rdims.h;
                const rw: u32 = rdims.w;
                const rgba_in = if (rdims.needs_resize)
                    try rgbToRgbaF32Resize(gpa, rgb, rw, rh)
                else
                    try rgbToRgbaF32Crop(gpa, rgb, rw, rh);
                defer gpa.free(rgba_in);

                const z = try self.vae.encode(gpa, io, &self.fns, rgba_in, rh, rw, null);
                errdefer gpa.free(z);
                normalizeQwenLatentInPlace(z, rh / 16, rw / 16);
                try ref_bufs.append(gpa, z);
                try ref_latents.append(gpa, .{ .data = z, .h_lat = rh / 16, .w_lat = rw / 16 });

                // For low-denoise img2img (`denoise < 1.0`) or region-limited edits (`#172`), `ref_images[0]` is the base image.
                if (ri == 0 and (req.denoise < 1.0 or req.region != null)) {
                    if (rh / 16 == h_lat and rw / 16 == w_lat) {
                        base_latent = z;
                    } else {
                        const resized = try rgbToRgbaF32Resize(gpa, rgb, req.width, req.height);
                        defer gpa.free(resized);
                        const z_base = try self.vae.encode(gpa, io, &self.fns, resized, req.height, req.width, null);
                        errdefer gpa.free(z_base);
                        normalizeQwenLatentInPlace(z_base, h_lat, w_lat);
                        owned_base_latent = z_base;
                        base_latent = z_base;
                    }
                }
            }
            const t_enc1 = std.Io.Timestamp.now(io, .awake);
            vae_ms += @as(f64, @floatFromInt(t_enc0.durationTo(t_enc1).nanoseconds)) / 1e6;
        }

        // 3. Ephemeral Qwen3-VL 8B text encoder (6.75 GiB -> 0 MiB), skipped on prompt cache hit (`#86`).
        try events.checkCancel(req.cancel_flag);
        var uncached_cond: ?te_mod.ConditionResult = null;
        defer if (uncached_cond) |*c| c.deinit(gpa);

        var cond_hidden: []const f32 = &.{};
        var cond_n_tokens: u32 = 0;
        var te_ms: f64 = 0.0;
        if (self.te_cache.lookup(tok_res.ids)) |hit| {
            if (req.ref_images.len == 0) {
                if (req.observer) |obs| obs.emitStage(.encode);
            }
            cond_hidden = hit.hidden;
            cond_n_tokens = hit.n_tokens;
            log.info("TE prompt cache hit ({d} tok, 0.0 ms)", .{hit.n_tokens});
        } else {
            const t_te0 = std.Io.Timestamp.now(io, .awake);
            const cond = blk: {
                try acquireVramObserved(self.vram_hooks, 7600 * 1024 * 1024, req);
                defer self.releaseVram();
                if (req.observer) |obs| obs.emitStage(.encode);
                break :blk try self.te.encodeTokens(gpa, io, &self.fns, tok_res.ids, .{ .crop_system_turn = true }, null);
            };
            const t_te1 = std.Io.Timestamp.now(io, .awake);
            te_ms = @as(f64, @floatFromInt(t_te0.durationTo(t_te1).nanoseconds)) / 1e6;
            const cached = self.te_cache.storeOwned(gpa, tok_res.ids, cond.hidden, cond.n_tokens, cond.hidden_dim) catch false;
            if (cached) {
                const hit = self.te_cache.lookup(tok_res.ids).?;
                cond_hidden = hit.hidden;
                cond_n_tokens = hit.n_tokens;
            } else {
                cond_hidden = cond.hidden;
                cond_n_tokens = cond.n_tokens;
                uncached_cond = cond;
            }
        }

        // 4. Ephemeral Qwen-Image-2.1 32L DiT denoising (~8-10 GiB -> 0 MiB) in ONE residency window.
        const n_lat: usize = @as(usize, h_lat) * w_lat * 64;
        const noises_owned = try gpa.alloc([]f32, batch_k);
        var noises_init: usize = 0;
        defer {
            for (noises_owned[0..noises_init]) |n| gpa.free(n);
            gpa.free(noises_owned);
        }
        var noise_views: [max_batch_seeds][]const f32 = undefined;
        for (seeds, 0..) |s, k| {
            const buf = try gpa.alloc(f32, n_lat);
            fillGaussian(buf, s);
            noises_owned[k] = buf;
            noise_views[k] = buf;
            noises_init = k + 1;
        }

        const t_dit0 = std.Io.Timestamp.now(io, .awake);
        const lats_norm = blk: {
            const est_dit_vram: u64 = self.dit.estimateSessionVramBytes(
                h_lat,
                w_lat,
                cond_n_tokens,
                ref_latents.items,
                true,
                lora_est.weight_bytes,
                lora_est.max_rank_pad,
            ) + vram_plan.stage_margin_bytes;
            try vram_plan.checkPreflight(
                vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes),
                .{ .dit_bytes = est_dit_vram, .decode_bytes = est_dec_vram },
                self.maxPixelsNow(),
                req.vram_shortage,
            );
            try acquireVramObserved(self.vram_hooks, est_dit_vram, req);
            defer self.releaseVram();
            if (req.observer) |obs| obs.emitStage(.denoise);
            var sess = try self.dit.loadSessionWithLoras(gpa, io, &self.fns, lora_specs);
            defer sess.deinit();
            try events.checkCancel(req.cancel_flag);
            break :blk try sess.sampleBatch(
                gpa,
                noise_views[0..batch_k],
                base_latent,
                h_lat,
                w_lat,
                cond_hidden,
                cond_n_tokens,
                ref_latents.items,
                tok_res.image_slots,
                .{
                    .steps = steps,
                    .shift = req.shift orelse 0.69,
                    .use_prefix_cache = true,
                    .denoise = req.denoise,
                    .taylorseer = req.taylorseer,
                    .dicache = req.dicache,
                    .observer = req.observer,
                    .cancel_flag = req.cancel_flag,
                    .region = if (req.region) |reg| reg.toLatentBox(req.width, req.height) else null,
                    .schedule_mode = if (req.shift != null) .legacy_shift else if (self.is_turbo) .turbo else .base,
                    .custom_sigmas = req.sigmas,
                },
                null,
            );
        };
        defer {
            for (lats_norm) |lat| gpa.free(lat);
            gpa.free(lats_norm);
        }
        const t_dit1 = std.Io.Timestamp.now(io, .awake);
        const dit_ms = @as(f64, @floatFromInt(t_dit0.durationTo(t_dit1).nanoseconds)) / 1e6;

        // Unnormalize all K latents: z * latents_std + latents_mean
        var lat_views: [max_batch_seeds][]const f32 = undefined;
        for (lats_norm, 0..) |lat_norm, k| {
            for (0..@as(usize, h_lat) * w_lat) |pix| {
                const base = pix * 64;
                for (0..64) |c| {
                    lat_norm[base + c] = lat_norm[base + c] * vae_mod.latents_std[c] + vae_mod.latents_mean[c];
                }
            }
            lat_views[k] = lat_norm;
        }

        // 5. Ephemeral streamed & banded Qwen-Image-2.1 VAE decode (`<= 1.9 GiB -> 0 MiB`, `#179`, `#178`).
        //    Latents remain in host RAM; transient VRAM refusals wait and retry without re-denoising!
        try events.checkCancel(req.cancel_flag);
        const items = try gpa.alloc(BatchItem, batch_k);
        var encoded_count: usize = 0;
        errdefer {
            for (items[0..encoded_count]) |it| gpa.free(it.png_bytes);
            gpa.free(items);
        }
        const SinkCtx = struct {
            gpa: Allocator,
            req: GenerateRequest,
            seeds: []const u64,
            region_src: ?[]const u8,
            items: []BatchItem,
            encoded: *usize,
            err: ?Error = null,
            fn onImg(raw: *anyopaque, idx: usize, rgba: []const f32) anyerror!void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                if (c.err != null) return;
                events.checkCancel(c.req.cancel_flag) catch |e| {
                    c.err = e;
                    return e;
                };
                const fmt: png.Format = if (c.req.rgba) .rgba else .rgb;
                const png_bytes = (if (c.req.region) |reg| blk_reg: {
                    const comp = try region_mod.compositeRgbaF32ToU8(c.gpa, rgba, c.region_src.?, c.req.width, c.req.height, reg, fmt);
                    defer c.gpa.free(comp);
                    break :blk_reg try png.encodeFromU8(c.gpa, comp, c.req.width, c.req.height, fmt);
                } else try png.encodeFromRgbaF32(c.gpa, rgba, c.req.width, c.req.height, fmt));
                c.items[idx] = .{ .png_bytes = png_bytes, .seed = c.seeds[idx] };
                c.encoded.* = idx + 1;
                if (c.req.observer) |obs| {
                    obs.emitImage(.{ .image = @intCast(idx), .seed = c.seeds[idx], .width = c.req.width, .height = c.req.height, .png_bytes = png_bytes });
                }
            }
        };
        var sink_ctx: SinkCtx = .{
            .gpa = gpa,
            .req = req,
            .seeds = seeds,
            .region_src = region_src_rgb,
            .items = items,
            .encoded = &encoded_count,
        };
        const t_dec0 = std.Io.Timestamp.now(io, .awake);
        const rgbas = blk: {
            try vram_plan.acquireDecodeWithRetry(
                io,
                self.vram_hooks,
                est_dec_vram,
                req.observer,
                req.cancel_flag,
                vram_plan.default_decode_retry_attempts,
                vram_plan.default_decode_retry_sleep_ms,
            );
            defer self.releaseVram();
            if (req.observer) |obs| obs.emitStage(.decode);
            break :blk try self.vae.decodeBatchWithSink(gpa, io, &self.fns, lat_views[0..batch_k], h_lat, w_lat, null, .{
                .ctx = &sink_ctx,
                .onImageFn = SinkCtx.onImg,
            });
        };
        defer {
            for (rgbas) |r| gpa.free(r);
            gpa.free(rgbas);
        }
        const t_dec1 = std.Io.Timestamp.now(io, .awake);
        vae_ms += @as(f64, @floatFromInt(t_dec0.durationTo(t_dec1).nanoseconds)) / 1e6;
        if (sink_ctx.err) |e| return e;
        if (encoded_count < batch_k) return error.OutOfMemory;
        return .{
            .items = items,
            .width = req.width,
            .height = req.height,
            .te_ms = te_ms,
            .dit_ms = dit_ms,
            .vae_ms = vae_ms,
        };
    }

    fn releaseVram(self: *const QwenImage21Pipeline) void {
        releaseVramHook(self.vram_hooks);
    }
};

/// Ephemeral `Ideogram 4.6` + `Flux.2 VAE` T2I + multi-ref Edit pipeline (`0 MiB` VRAM at rest).
pub const Ideogram46Pipeline = struct {
    fns: root.KernelFns,
    tok: tokenizer.Tokenizer,
    te: te_mod.Qwen3VlEncoder,
    dit: ideogram_mod.Ideogram46Dit,
    vae: flux2_vae_mod.Flux2Vae,
    model_name: []const u8,
    is_turbo: bool = true,
    cuda_ctx: ?cuda.Context = null,
    vram_hooks: ?VramHooks = null,
    te_cache: PromptCondCache = .{},
    mu: std.Io.Mutex = .init,

    /// Load kernel module, HF BPE tokenizer, and parse all 3 Safetensors headers (`0 MiB` weight VRAM).
    pub fn open(gpa: Allocator, io: std.Io, kernel_image: [:0]const u8, cfg: QwenImage21Config) Error!Ideogram46Pipeline {
        var shared = try SharedHostResources.open(gpa, io, kernel_image, cfg);
        errdefer shared.deinit(gpa);

        var dit = try ideogram_mod.Ideogram46Dit.open(gpa, io, cfg.dit_path);
        errdefer dit.deinit(gpa);
        dit.vram_ceiling_bytes = cfg.vram_ceiling_bytes;

        var vae = try flux2_vae_mod.Flux2Vae.open(gpa, io, cfg.vae_path);
        errdefer vae.deinit();
        vae.vram_ceiling_bytes = cfg.vram_ceiling_bytes;

        return .{
            .fns = shared.fns,
            .tok = shared.tok,
            .te = shared.te,
            .dit = dit,
            .vae = vae,
            .model_name = cfg.model_name,
            .is_turbo = schedule_mod.isTurboName(cfg.model_name) or schedule_mod.isTurboName(cfg.dit_path),
            .cuda_ctx = shared.cuda_ctx,
            .vram_hooks = cfg.vram_hooks,
        };
    }

    /// Release all host resources (`0 MiB` GPU VRAM was resident).
    pub fn deinit(self: *Ideogram46Pipeline, gpa: Allocator) void {
        self.te_cache.deinit(gpa);
        self.vae.deinit();
        self.dit.deinit(gpa);
        self.te.deinit(gpa);
        self.tok.deinit();
        self.fns.unload();
        self.* = undefined;
    }

    /// Return a model-agnostic `ImageGenBackend` view over this pipeline.
    pub fn backend(self: *Ideogram46Pipeline) ImageGenBackend {
        return .{
            .ctx = self,
            .model_name = self.model_name,
            .meta = .{
                .family = "Ideogram-4.6",
                .prompt_format = .json_bbox,
                .supports_rgba = false,
                .supports_denoise = true,
                .default_steps = 12,
                .sizes = schedule_mod.ideogram46_sizes,
            },
            .generateFn = generateErased,
            .generateBatchFn = generateBatchErased,
            .maxPixelsNowFn = maxPixelsNowErased,
        };
    }

    /// Returns the largest pixel count that currently fits in available VRAM (`#178`).
    pub fn maxPixelsNow(self: *const Ideogram46Pipeline) u64 {
        return vram_plan.maxPixelsNowIdeogram46(&self.dit, &self.vae, self.vram_hooks, self.dit.vram_ceiling_bytes, false);
    }

    fn maxPixelsNowErased(ctx: *anyopaque) u64 {
        const self: *const Ideogram46Pipeline = @ptrCast(@alignCast(ctx));
        return self.maxPixelsNow();
    }

    fn generateErased(ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
        const self: *Ideogram46Pipeline = @ptrCast(@alignCast(ctx));
        return self.generate(gpa, io, req);
    }

    fn generateBatchErased(ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult {
        const self: *Ideogram46Pipeline = @ptrCast(@alignCast(ctx));
        return self.generateBatch(gpa, io, req);
    }

    /// Run one ephemeral `Ideogram 4.6` generation or multi-ref edit (`0 MiB` VRAM on return).
    pub fn generate(self: *Ideogram46Pipeline, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
        return generateSingleFromBatch(self, gpa, io, req);
    }

    /// Execute a serialized multi-seed `Ideogram 4.6` macro-batch (`1..8` seeds) in ONE Ref-VAE window,
    /// ONE TE pass, ONE DiT `VramArbiter` residency window, and ONE Flux.2 VAE-decode residency window (`#112`).
    pub fn generateBatch(self: *Ideogram46Pipeline, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult {
        const steps = try validateBatchRequest(req, 12, schedule_mod.ideogram46_sizes);
        try events.checkCancel(req.cancel_flag);

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        try events.checkCancel(req.cancel_flag);
        if (self.cuda_ctx) |c| try c.setCurrent();

        const h_lat: u32 = req.height / 16;
        const w_lat: u32 = req.width / 16;
        var single_seed = [1]u64{req.seed orelse @as(u64, @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(io, .awake).nanoseconds))))};
        const seeds: []const u64 = if (req.seeds.len > 0) req.seeds else &single_seed;
        const batch_k = seeds.len;

        // Pre-flight check BEFORE any GPU work (`#178`): tokenize prompt + exact stage VRAM.
        const ids = try tokenizeIdeogram4Prompt(gpa, &self.tok, req.prompt);
        defer gpa.free(ids);
        const te_hit_preflight = self.te_cache.lookup(ids);
        const est_enc_vram: u64 = if (req.ref_images.len > 0)
            self.vae.estimateEncodeVramBytes(@max(req.height, 1024), @max(req.width, 1024)) + vram_plan.stage_margin_bytes
        else
            0;
        const est_dec_vram: u64 = self.vae.estimateDecodeVramBytes(h_lat, w_lat) + vram_plan.stage_margin_bytes;
        const est_dit_preflight: u64 = self.dit.estimateSessionVramBytes(
            h_lat,
            w_lat,
            @intCast(@max(ids.len, 1)),
            &.{},
        ) + vram_plan.stage_margin_bytes;
        try vram_plan.checkPreflight(
            vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes),
            .{
                .encode_bytes = est_enc_vram,
                .te_bytes = if (te_hit_preflight != null) 0 else vram_plan.te_lease_bytes,
                .dit_bytes = est_dit_preflight,
                .decode_bytes = est_dec_vram,
            },
            self.maxPixelsNow(),
            req.vram_shortage,
        );

        // 1. Optional reference images: decode via `vision.image` & encode ONCE via ephemeral Flux.2 VAE.
        var ref_bufs: std.ArrayList([]f32) = .empty;
        defer {
            for (ref_bufs.items) |b| gpa.free(b);
            ref_bufs.deinit(gpa);
        }
        var ref_latents: std.ArrayList(ideogram_mod.RefLatent) = .empty;
        defer ref_latents.deinit(gpa);
        var owned_base_latent: ?[]f32 = null;
        defer if (owned_base_latent) |b| gpa.free(b);
        var base_latent: ?[]const f32 = null;
        var region_src_rgb: ?[]u8 = null;
        defer if (region_src_rgb) |b| gpa.free(b);

        var vae_ms: f64 = 0.0;
        if (req.ref_images.len > 0) {
            const t_enc0 = std.Io.Timestamp.now(io, .awake);
            try acquireVramObserved(self.vram_hooks, est_enc_vram, req);
            defer self.releaseVram();
            if (req.observer) |obs| obs.emitStage(.encode);
            for (req.ref_images, 0..) |img_bytes, ri| {
                try events.checkCancel(req.cancel_flag);
                var rgb = try vision.image.decode(gpa, img_bytes);
                defer rgb.deinit(gpa);
                if (ri == 0 and req.region != null) {
                    if (rgb.width != req.width or rgb.height != req.height) return error.RegionSizeMismatch;
                    region_src_rgb = try gpa.dupe(u8, rgb.pixels);
                }
                const rdims = if (ri == 0 and req.region != null)
                    RefDims{ .w = req.width, .h = req.height, .needs_resize = false }
                else
                    computeRefDimensions(rgb.width, rgb.height, req.ref_images.len, req.ref_resolution);
                const rh: u32 = rdims.h;
                const rw: u32 = rdims.w;
                const rgb_01 = if (rdims.needs_resize)
                    try rgbToF3201Resize(gpa, rgb, rw, rh)
                else
                    try rgbToF3201Crop(gpa, rgb, rw, rh);
                defer gpa.free(rgb_01);

                const z = try self.vae.encode(gpa, io, &self.fns, rgb_01, rh, rw, null);
                errdefer gpa.free(z);
                ideogram_mod.processLatentIn(z, rh / 16, rw / 16);
                try ref_bufs.append(gpa, z);
                try ref_latents.append(gpa, .{ .data = z, .h_lat = rh / 16, .w_lat = rw / 16 });

                // For low-denoise img2img (`denoise < 1.0`) or region-limited edits (`#172`), `ref_images[0]` is the base image.
                if (ri == 0 and (req.denoise < 1.0 or req.region != null)) {
                    if (rh / 16 == h_lat and rw / 16 == w_lat) {
                        base_latent = z;
                    } else {
                        const resized = try rgbToF3201Resize(gpa, rgb, req.width, req.height);
                        defer gpa.free(resized);
                        const z_base = try self.vae.encode(gpa, io, &self.fns, resized, req.height, req.width, null);
                        errdefer gpa.free(z_base);
                        ideogram_mod.processLatentIn(z_base, h_lat, w_lat);
                        owned_base_latent = z_base;
                        base_latent = z_base;
                    }
                }
            }
            const t_enc1 = std.Io.Timestamp.now(io, .awake);
            vae_ms += @as(f64, @floatFromInt(t_enc0.durationTo(t_enc1).nanoseconds)) / 1e6;
        }

        // 3. Ephemeral Qwen3-VL 8B 13-layer tap encoder (`[seq, 53248]`, `~7.4 GiB -> 0 MiB`),
        //    skipped completely on prompt cache hit (`0.0 ms`, `#86`).
        try events.checkCancel(req.cancel_flag);
        var uncached_cond: ?te_mod.ConditionResult = null;
        defer if (uncached_cond) |*c| c.deinit(gpa);

        var cond_hidden: []const f32 = &.{};
        var cond_n_tokens: u32 = 0;
        var te_ms: f64 = 0.0;
        if (self.te_cache.lookup(ids)) |hit| {
            if (req.ref_images.len == 0) {
                if (req.observer) |obs| obs.emitStage(.encode);
            }
            cond_hidden = hit.hidden;
            cond_n_tokens = hit.n_tokens;
            log.info("TE prompt cache hit ({d} tok, 0.0 ms)", .{hit.n_tokens});
        } else {
            const t_te0 = std.Io.Timestamp.now(io, .awake);
            const cond = blk: {
                try acquireVramObserved(self.vram_hooks, 7600 * 1024 * 1024, req);
                defer self.releaseVram();
                if (req.observer) |obs| obs.emitStage(.encode);
                break :blk try self.te.encodeTokens(gpa, io, &self.fns, ids, .{
                    .crop_system_turn = false,
                    .tap_layers = &te_mod.ideogram4_tap_layers,
                }, null);
            };
            const t_te1 = std.Io.Timestamp.now(io, .awake);
            te_ms = @as(f64, @floatFromInt(t_te0.durationTo(t_te1).nanoseconds)) / 1e6;
            const cached = self.te_cache.storeOwned(gpa, ids, cond.hidden, cond.n_tokens, cond.hidden_dim) catch false;
            if (cached) {
                const hit = self.te_cache.lookup(ids).?;
                cond_hidden = hit.hidden;
                cond_n_tokens = hit.n_tokens;
            } else {
                cond_hidden = cond.hidden;
                cond_n_tokens = cond.n_tokens;
                uncached_cond = cond;
            }
        }

        // 4. Ephemeral Ideogram 4.6 34L DiT denoising (`~9.5 GiB -> 0 MiB`) in ONE residency window.
        const n_lat: usize = @as(usize, h_lat) * w_lat * ideogram_mod.in_channels;
        const noises_owned = try gpa.alloc([]f32, batch_k);
        var noises_init: usize = 0;
        defer {
            for (noises_owned[0..noises_init]) |n| gpa.free(n);
            gpa.free(noises_owned);
        }
        var noise_views: [max_batch_seeds][]const f32 = undefined;
        for (seeds, 0..) |s, k| {
            const buf = try gpa.alloc(f32, n_lat);
            fillGaussian(buf, s);
            noises_owned[k] = buf;
            noise_views[k] = buf;
            noises_init = k + 1;
        }

        const t_dit0 = std.Io.Timestamp.now(io, .awake);
        const lats = blk: {
            const est_vram: u64 = self.dit.estimateSessionVramBytes(h_lat, w_lat, cond_n_tokens, ref_latents.items) + vram_plan.stage_margin_bytes;
            try vram_plan.checkPreflight(
                vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes),
                .{ .dit_bytes = est_vram, .decode_bytes = est_dec_vram },
                self.maxPixelsNow(),
                req.vram_shortage,
            );
            try acquireVramObserved(self.vram_hooks, est_vram, req);
            defer self.releaseVram();
            if (req.observer) |obs| obs.emitStage(.denoise);
            break :blk try self.dit.sampleBatch(
                gpa,
                io,
                &self.fns,
                noise_views[0..batch_k],
                base_latent,
                h_lat,
                w_lat,
                cond_hidden,
                cond_n_tokens,
                ref_latents.items,
                .{
                    .steps = steps,
                    .denoise = req.denoise,
                    .taylorseer = req.taylorseer,
                    .dicache = req.dicache,
                    .observer = req.observer,
                    .cancel_flag = req.cancel_flag,
                    .region = if (req.region) |reg| reg.toLatentBox(req.width, req.height) else null,
                },
                null,
            );
        };
        defer {
            for (lats) |lat| gpa.free(lat);
            gpa.free(lats);
        }
        const t_dit1 = std.Io.Timestamp.now(io, .awake);
        const dit_ms = @as(f64, @floatFromInt(t_dit0.durationTo(t_dit1).nanoseconds)) / 1e6;

        var lat_views: [max_batch_seeds][]const f32 = undefined;
        for (lats, 0..) |lat, k| {
            ideogram_mod.processLatentOut(lat, h_lat, w_lat);
            lat_views[k] = lat;
        }

        // 5. Ephemeral streamed & tiled Flux.2 VAE decode (`<= 1.6 GiB -> 0 MiB`, `#179`, `#178`).
        //    Latents remain in host RAM; transient VRAM refusals wait and retry without re-denoising!
        try events.checkCancel(req.cancel_flag);
        const items = try gpa.alloc(BatchItem, batch_k);
        var encoded_count: usize = 0;
        errdefer {
            for (items[0..encoded_count]) |it| gpa.free(it.png_bytes);
            gpa.free(items);
        }
        const SinkCtx = struct {
            gpa: Allocator,
            req: GenerateRequest,
            seeds: []const u64,
            region_src: ?[]const u8,
            items: []BatchItem,
            encoded: *usize,
            err: ?Error = null,
            fn onImg(raw: *anyopaque, idx: usize, rgb_out: []const f32) anyerror!void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                if (c.err != null) return;
                events.checkCancel(c.req.cancel_flag) catch |e| {
                    c.err = e;
                    return e;
                };
                const png_bytes = (if (c.req.region) |reg| blk_reg: {
                    const comp = try region_mod.compositeRgb01F32ToU8(c.gpa, rgb_out, c.region_src.?, c.req.width, c.req.height, reg);
                    defer c.gpa.free(comp);
                    break :blk_reg try png.encodeFromU8(c.gpa, comp, c.req.width, c.req.height, .rgb);
                } else try png.encodeFromRgb01F32(c.gpa, rgb_out, c.req.width, c.req.height));
                c.items[idx] = .{ .png_bytes = png_bytes, .seed = c.seeds[idx] };
                c.encoded.* = idx + 1;
                if (c.req.observer) |obs| {
                    obs.emitImage(.{ .image = @intCast(idx), .seed = c.seeds[idx], .width = c.req.width, .height = c.req.height, .png_bytes = png_bytes });
                }
            }
        };
        var sink_ctx: SinkCtx = .{
            .gpa = gpa,
            .req = req,
            .seeds = seeds,
            .region_src = region_src_rgb,
            .items = items,
            .encoded = &encoded_count,
        };
        const t_dec0 = std.Io.Timestamp.now(io, .awake);
        const rgbs = blk: {
            try vram_plan.acquireDecodeWithRetry(
                io,
                self.vram_hooks,
                est_dec_vram,
                req.observer,
                req.cancel_flag,
                vram_plan.default_decode_retry_attempts,
                vram_plan.default_decode_retry_sleep_ms,
            );
            defer self.releaseVram();
            if (req.observer) |obs| obs.emitStage(.decode);
            break :blk try self.vae.decodeBatchWithSink(gpa, io, &self.fns, lat_views[0..batch_k], h_lat, w_lat, null, .{
                .ctx = &sink_ctx,
                .onImageFn = SinkCtx.onImg,
            });
        };
        defer {
            for (rgbs) |r| gpa.free(r);
            gpa.free(rgbs);
        }
        const t_dec1 = std.Io.Timestamp.now(io, .awake);
        vae_ms += @as(f64, @floatFromInt(t_dec0.durationTo(t_dec1).nanoseconds)) / 1e6;
        if (sink_ctx.err) |e| return e;
        if (encoded_count < batch_k) return error.OutOfMemory;
        return .{
            .items = items,
            .width = req.width,
            .height = req.height,
            .te_ms = te_ms,
            .dit_ms = dit_ms,
            .vae_ms = vae_ms,
        };
    }

    fn releaseVram(self: *const Ideogram46Pipeline) void {
        releaseVramHook(self.vram_hooks);
    }
};

fn acquireVramObserved(hooks: ?VramHooks, need_bytes: u64, req: GenerateRequest) Error!void {
    try events.checkCancel(req.cancel_flag);
    if (hooks != null) {
        if (req.observer) |obs| obs.emitStage(.waiting);
    }
    try acquireVramHook(hooks, need_bytes);
    if (events.isCancelled(req.cancel_flag)) {
        releaseVramHook(hooks);
        return error.Cancelled;
    }
}

/// Auto-detecting ephemeral image generation pipeline (`Qwen-Image-2.1` or `Ideogram 4.6`).
pub const AutoPipeline = union(enum) {
    qwen_image21: QwenImage21Pipeline,
    ideogram46: Ideogram46Pipeline,

    /// Peek `cfg.dit_path` Safetensors header and open the matching ephemeral pipeline (`0 MiB` VRAM).
    pub fn open(gpa: Allocator, io: std.Io, kernel_image: [:0]const u8, cfg: QwenImage21Config) Error!AutoPipeline {
        const is_ideogram = blk: {
            var sf = try weights.safetensors.SafetensorsFile.open(gpa, io, cfg.dit_path);
            defer sf.deinit();
            break :blk sf.tensors.contains("layers.0.attention.qkv.weight");
        };
        if (is_ideogram) {
            var c = cfg;
            if (std.mem.eql(u8, c.model_name, "qwen-image-2.1-turbo")) c.model_name = "ideogram-4.6";
            return .{ .ideogram46 = try Ideogram46Pipeline.open(gpa, io, kernel_image, c) };
        }
        return .{ .qwen_image21 = try QwenImage21Pipeline.open(gpa, io, kernel_image, cfg) };
    }

    /// Release all host resources.
    pub fn deinit(self: *AutoPipeline, gpa: Allocator) void {
        switch (self.*) {
            .qwen_image21 => |*p| p.deinit(gpa),
            .ideogram46 => |*p| p.deinit(gpa),
        }
        self.* = undefined;
    }

    /// Return a model-agnostic `ImageGenBackend` handle.
    pub fn backend(self: *AutoPipeline) ImageGenBackend {
        return switch (self.*) {
            .qwen_image21 => |*p| p.backend(),
            .ideogram46 => |*p| p.backend(),
        };
    }

    /// Human-readable model family name.
    pub fn familyName(self: *const AutoPipeline) []const u8 {
        return switch (self.*) {
            .qwen_image21 => "Qwen-Image-2.1",
            .ideogram46 => "Ideogram-4.6",
        };
    }
};

fn tokenizeIdeogram4Prompt(gpa: Allocator, tok: *const tokenizer.Tokenizer, prompt: []const u8) tokenizer.Error![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpa);
    const pfx = try tok.encode(gpa, "<|im_start|>user\n", true);
    defer gpa.free(pfx);
    try ids.appendSlice(gpa, pfx);
    const body = try tok.encode(gpa, prompt, false);
    defer gpa.free(body);
    try ids.appendSlice(gpa, body);
    const sfx = try tok.encode(gpa, assistant_suffix, true);
    defer gpa.free(sfx);
    try ids.appendSlice(gpa, sfx);
    return try ids.toOwnedSlice(gpa);
}

/// Tokenized `Qwen-Image-2.1` prompt IDs and post-crop reference-image splice indices.
pub const PromptTokens = struct {
    ids: []u32,
    image_slots: []u32,

    /// Free owned token IDs and image splice slot indices.
    pub fn deinit(self: *PromptTokens, gpa: Allocator) void {
        gpa.free(self.ids);
        gpa.free(self.image_slots);
        self.* = undefined;
    }
};

/// Format and tokenize a `Qwen-Image-2.1` prompt (T2I or multi-ref edit) using `tok`.
/// User prompt bytes are encoded with `allow_special = false` (anti-injection), while
/// template headers use `allow_special = true`.
///
/// When `n_refs > 0`, scans `prompt` for inline `<image1>`, `<image2>`, ..., `<imageN>` tags:
/// - Any tag present in `prompt` splits tokenization at the exact byte boundary right after its
///   first occurrence, recording `image_slots[K - 1]` right after `<imageK>` without duplicating it.
/// - Any tag absent from `prompt` is prepended before `prompt` in ascending order (preserving
///   100% backwards compatibility for callers that omit `<imageN>` tags).
pub fn tokenizeQwenImage21Prompt(
    gpa: Allocator,
    tok: *const tokenizer.Tokenizer,
    prompt: []const u8,
    n_refs: usize,
) tokenizer.Error!PromptTokens {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpa);

    const sys_ids = try tok.encode(gpa, system_prefix, true);
    defer gpa.free(sys_ids);
    try ids.appendSlice(gpa, sys_ids);

    // Find the 2nd `<|im_start|>` offset so `image_slots` are relative to the post-crop sequence!
    var drop: usize = 0;
    var seen: u32 = 0;
    for (sys_ids, 0..) |tid, i| {
        if (tid == te_mod.im_start_token_id) {
            seen += 1;
            if (seen == 2) {
                drop = i;
                break;
            }
        }
    }

    const slots = try gpa.alloc(u32, n_refs);
    errdefer gpa.free(slots);

    if (n_refs > 0) {
        const InlineHit = struct {
            ref_idx: usize,
            end_byte: usize,

            fn lessThan(_: void, a: @This(), b: @This()) bool {
                return if (a.end_byte != b.end_byte) a.end_byte < b.end_byte else a.ref_idx < b.ref_idx;
            }
        };

        var hits: std.ArrayList(InlineHit) = .empty;
        defer hits.deinit(gpa);
        var missing: std.ArrayList(usize) = .empty;
        defer missing.deinit(gpa);

        var tag_buf: [32]u8 = undefined;
        for (0..n_refs) |ri| {
            const needle = std.mem.print(&tag_buf, "<image{d}>", .{ri + 1}) catch return error.OutOfMemory;
            if (std.mem.find(u8, prompt, needle)) |pos| {
                try hits.append(gpa, .{ .ref_idx = ri, .end_byte = pos + needle.len });
            } else {
                try missing.append(gpa, ri);
            }
        }

        // Prepend any missing `<imageK>` tags before `prompt`.
        for (missing.items, 0..) |ri, mi| {
            const tag = std.mem.print(&tag_buf, "{s}<image{d}>", .{ if (mi > 0) " " else "", ri + 1 }) catch return error.OutOfMemory;
            const tag_ids = try tok.encode(gpa, tag, false);
            defer gpa.free(tag_ids);
            try ids.appendSlice(gpa, tag_ids);
            slots[ri] = @intCast(ids.items.len - drop);
        }

        if (hits.items.len > 0) {
            std.mem.sort(InlineHit, hits.items, {}, InlineHit.lessThan);
            var cursor: usize = 0;
            for (hits.items) |hit| {
                const chunk = prompt[cursor..hit.end_byte];
                if (chunk.len > 0) {
                    const chunk_ids = try tok.encode(gpa, chunk, false);
                    defer gpa.free(chunk_ids);
                    try ids.appendSlice(gpa, chunk_ids);
                }
                slots[hit.ref_idx] = @intCast(ids.items.len - drop);
                cursor = hit.end_byte;
            }
            if (cursor < prompt.len) {
                const tail_ids = try tok.encode(gpa, prompt[cursor..], false);
                defer gpa.free(tail_ids);
                try ids.appendSlice(gpa, tail_ids);
            }
        } else {
            const body_ids = try tok.encode(gpa, prompt, false);
            defer gpa.free(body_ids);
            try ids.appendSlice(gpa, body_ids);
        }
    } else {
        const body_ids = try tok.encode(gpa, prompt, false);
        defer gpa.free(body_ids);
        try ids.appendSlice(gpa, body_ids);
    }

    const suf_ids = try tok.encode(gpa, assistant_suffix, true);
    defer gpa.free(suf_ids);
    try ids.appendSlice(gpa, suf_ids);

    return .{
        .ids = try ids.toOwnedSlice(gpa),
        .image_slots = slots,
    };
}

fn normalizeQwenLatentInPlace(z: []f32, h_lat: u32, w_lat: u32) void {
    const n_pix: usize = @as(usize, h_lat) * w_lat;
    for (0..n_pix) |p| {
        const base = p * 64;
        for (0..64) |c| {
            z[base + c] = (z[base + c] - vae_mod.latents_mean[c]) / vae_mod.latents_std[c];
        }
    }
}
