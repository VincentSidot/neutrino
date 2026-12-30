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
pub const PromptCondCache = helpers.PromptCondCache;
/// Target dimensions and resize flag computed for one reference image.
pub const RefDims = helpers.RefDims;
/// Computes reference image dimensions preserving aspect ratio.
pub const computeRefDimensions = helpers.computeRefDimensions;
/// Returns `true` when source and result share the same aspect ratio within rounding to 16 (`#189`).
pub const sameAspectWithin16 = helpers.sameAspectWithin16;
/// Computes reference image dimensions for edits (`#189`: first whole-picture source matches result size).
pub const computeEditRefDimensions = helpers.computeEditRefDimensions;
/// Tokenized `Qwen-Image-2.1` prompt IDs and post-crop reference-image splice indices.
pub const PromptTokens = helpers.PromptTokens;
/// Format and tokenize a `Qwen-Image-2.1` prompt (T2I or multi-ref edit) using `tok`.
pub const tokenizeQwenImage21Prompt = helpers.tokenizeQwenImage21Prompt;
const tokenizeIdeogram4Prompt = helpers.tokenizeIdeogram4Prompt;
const normalizeQwenLatentInPlace = helpers.normalizeQwenLatentInPlace;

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
    /// Optional classifier-free guidance (`null` uses model default; `1.0` = single pass; `> 1.0` = two passes, `#187`).
    guidance: ?f32 = null,
    /// Optional negative prompt used for the second CFG pass when `guidance > 1.0` (`""` by default, `#187`).
    negative_prompt: []const u8 = "",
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
    /// When a region edit uses a native-resolution crop (`#182`), optionally include a downscaled
    /// whole-scene global reference (`~512 px`). Default `false` after RTX 3090 A/B validation
    /// (sharper framing, no clipped edges, `-743 MiB` VRAM, `-533 ms` DiT).
    region_global_ref: bool = false,
    /// Optional out-param populated on `VramTooSmall`, `VramLimitExceeded`, or stage `OutOfMemory` (`#178`, `#183`).
    vram_shortage: ?*VramShortage = null,
};

/// Result returned by `ImageGenBackend.generate`.
pub const GenerateResult = struct {
    png_bytes: []u8,
    width: u32,
    height: u32,
    seed: u64,
    /// Actual denoising steps executed (`#187`).
    steps: u32 = 0,
    /// Actual guidance scale applied (`#187`).
    guidance: f32 = 1.0,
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
    /// Actual denoising steps executed (`#187`).
    steps: u32 = 0,
    /// Actual guidance scale applied (`#187`).
    guidance: f32 = 1.0,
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
    InvalidSteps,
    InvalidGuidance,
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

/// Capability metadata advertised per image backend in `GET /v1/capabilities` (`#111`, `#177`, `#187`).
pub const BackendMeta = struct {
    family: []const u8 = "Qwen-Image-2.1",
    prompt_format: PromptFormat = .natural_text,
    supports_rgba: bool = false,
    supports_denoise: bool = false,
    supports_lora: bool = false,
    default_steps: u32 = schedule_mod.qwen21_turbo_default_steps,
    steps: schedule_mod.StepsLimits = schedule_mod.qwen21_turbo_steps_limits,
    guidance: schedule_mod.GuidanceLimits = schedule_mod.qwen21_turbo_guidance_limits,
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
    /// Optional live `max_pixels_now_edit` probe for full-frame reference edits (`#182`).
    maxPixelsNowEditFn: ?*const fn (ctx: *anyopaque) u64 = null,

    /// Returns the largest pixel count that currently fits in available VRAM for T2I (capped at `meta.sizes.max_pixels`, `#178`).
    pub fn maxPixelsNow(self: ImageGenBackend) u64 {
        if (self.maxPixelsNowFn) |f| return @min(self.meta.sizes.max_pixels, f(self.ctx));
        return self.meta.sizes.max_pixels;
    }

    /// Returns the largest pixel count that currently fits in available VRAM for full-frame edits (`#182`).
    pub fn maxPixelsNowEdit(self: ImageGenBackend) u64 {
        if (self.maxPixelsNowEditFn) |f| return @min(self.meta.sizes.max_pixels, f(self.ctx));
        return self.maxPixelsNow();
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
        var used_steps: u32 = req.steps orelse self.meta.steps.default;
        var used_guidance: f32 = req.guidance orelse self.meta.guidance.default;
        for (seeds, 0..) |s, idx| {
            var sub = req;
            sub.seed = if (req.seeds.len > 0 or req.seed != null) s else null;
            sub.seeds = &.{};
            const one = try self.generateFn(self.ctx, gpa, io, sub);
            items[idx] = .{ .png_bytes = one.png_bytes, .seed = one.seed };
            completed = idx + 1;
            width = one.width;
            height = one.height;
            if (one.steps > 0) used_steps = one.steps;
            used_guidance = one.guidance;
            te_ms += one.te_ms;
            dit_ms += one.dit_ms;
            vae_ms += one.vae_ms;
        }
        return .{
            .items = items,
            .width = width,
            .height = height,
            .steps = used_steps,
            .guidance = used_guidance,
            .te_ms = te_ms,
            .dit_ms = dit_ms,
            .vae_ms = vae_ms,
        };
    }
};

/// File paths and runtime limits for `QwenImage21Pipeline` / `Ideogram46Pipeline`.
pub const QwenImage21Config = struct {
    dit_path: []const u8,
    te_path: []const u8,
    vae_path: []const u8,
    tokenizer_dir: []const u8,
    model_name: []const u8 = "qwen-image-2.1-turbo",
    steps_limits: ?schedule_mod.StepsLimits = null,
    guidance_limits: ?schedule_mod.GuidanceLimits = null,
    vram_ceiling_bytes: u64 = dit_mod.default_vram_ceiling_bytes,
    vram_hooks: ?VramHooks = null,
    /// Optional pre-loaded shared `KernelFns` borrowed from caller to avoid duplicate `cuModule` loads (`#190`).
    shared_fns: ?root.KernelFns = null,
};

const SharedHostResources = struct {
    fns: root.KernelFns,
    owns_fns: bool,
    tok: tokenizer.Tokenizer,
    te: te_mod.Qwen3VlEncoder,
    cuda_ctx: ?cuda.Context,
    fn open(gpa: Allocator, io: std.Io, kernel_image: [:0]const u8, cfg: QwenImage21Config) Error!SharedHostResources {
        const cuda_ctx = cuda.Context.current() catch null;
        const owns_fns = cfg.shared_fns == null;
        var fns = cfg.shared_fns orelse try root.KernelFns.load(kernel_image);
        errdefer if (owns_fns) fns.unload();
        var tok = try tokenizer.Tokenizer.fromHfDir(gpa, io, cfg.tokenizer_dir);
        errdefer tok.deinit();
        var te = try te_mod.Qwen3VlEncoder.open(gpa, io, cfg.te_path);
        errdefer te.deinit(gpa);
        te.vram_ceiling_bytes = cfg.vram_ceiling_bytes;
        return .{ .fns = fns, .owns_fns = owns_fns, .tok = tok, .te = te, .cuda_ctx = cuda_ctx };
    }
    fn deinit(self: *SharedHostResources, gpa: Allocator) void {
        self.te.deinit(gpa);
        self.tok.deinit();
        if (self.owns_fns) self.fns.unload();
    }
};

const ValidatedParams = struct { steps: u32, guidance: f32 };

fn validateBatchRequest(
    req: GenerateRequest,
    steps_lim: schedule_mod.StepsLimits,
    guidance_lim: schedule_mod.GuidanceLimits,
    sizes: schedule_mod.ModelSizeSpec,
) Error!ValidatedParams {
    if (req.prompt.len == 0) return error.InvalidPrompt;
    schedule_mod.validateSize(sizes, req.width, req.height) catch return error.InvalidDimensions;
    if (req.sigmas) |cs| schedule_mod.validateCustomSigmas(cs) catch return error.InvalidDimensions;
    const steps = req.steps orelse steps_lim.default;
    if (!steps_lim.contains(steps)) return error.InvalidSteps;
    const guidance = req.guidance orelse guidance_lim.default;
    if (!guidance_lim.contains(guidance)) return error.InvalidGuidance;
    if (!std.math.isFinite(req.denoise) or req.denoise < 0.05 or req.denoise > 1.0) return error.InvalidDimensions;
    if (req.ref_resolution != 0 and (req.ref_resolution < 128 or req.ref_resolution > 2048)) return error.InvalidDimensions;
    if (!std.math.isFinite(req.lora_strength) or req.lora_strength < -4.0 or req.lora_strength > 4.0) return error.InvalidDimensions;
    if (req.loras.len > lora_mod.max_loras) return error.InvalidDimensions;
    for (req.loras) |ls| if (!std.math.isFinite(ls.strength) or ls.strength < -4.0 or ls.strength > 4.0) return error.InvalidDimensions;
    if (req.seeds.len > max_batch_seeds) return error.InvalidDimensions;
    if (req.region) |reg| {
        try reg.validate();
        if (req.ref_images.len == 0) return error.InvalidRegion;
    }
    return .{ .steps = steps, .guidance = guidance };
}

fn generateSingleFromBatch(self: anytype, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
    var single = req;
    single.seeds = &.{};
    const batch = try self.generateBatch(gpa, io, single);
    defer gpa.free(batch.items);
    return .{ .png_bytes = batch.items[0].png_bytes, .width = batch.width, .height = batch.height, .seed = batch.items[0].seed, .steps = batch.steps, .guidance = batch.guidance, .te_ms = batch.te_ms, .dit_ms = batch.dit_ms, .vae_ms = batch.vae_ms };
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
    owns_fns: bool = true,
    tok: tokenizer.Tokenizer,
    te: te_mod.Qwen3VlEncoder,
    dit: dit_mod.QwenImage21Dit,
    vae: vae_mod.QwenImage21Vae,
    model_name: []const u8,
    is_turbo: bool = true,
    steps_limits: schedule_mod.StepsLimits = schedule_mod.qwen21_turbo_steps_limits,
    guidance_limits: schedule_mod.GuidanceLimits = schedule_mod.qwen21_turbo_guidance_limits,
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

        const is_turbo = schedule_mod.isTurboName(cfg.dit_path) or (!std.mem.eql(u8, cfg.model_name, "qwen-image-2.1-turbo") and schedule_mod.isTurboName(cfg.model_name));
        const eff_name = if (!is_turbo and std.mem.eql(u8, cfg.model_name, "qwen-image-2.1-turbo")) "qwen-image-2.1" else cfg.model_name;
        const def_steps = if (is_turbo) schedule_mod.qwen21_turbo_steps_limits else schedule_mod.qwen21_base_steps_limits;
        const def_guid = if (is_turbo) schedule_mod.qwen21_turbo_guidance_limits else schedule_mod.qwen21_base_guidance_limits;

        return .{
            .fns = shared.fns,
            .owns_fns = shared.owns_fns,
            .tok = shared.tok,
            .te = shared.te,
            .dit = dit,
            .vae = vae,
            .model_name = eff_name,
            .is_turbo = is_turbo,
            .steps_limits = cfg.steps_limits orelse def_steps,
            .guidance_limits = cfg.guidance_limits orelse def_guid,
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
        if (self.owns_fns) self.fns.unload();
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
                .default_steps = self.steps_limits.default,
                .steps = self.steps_limits,
                .guidance = self.guidance_limits,
                .sizes = schedule_mod.qwen21_sizes,
            },
            .generateFn = generateErased,
            .generateBatchFn = generateBatchErased,
            .maxPixelsNowFn = maxPixelsNowErased,
            .maxPixelsNowEditFn = maxPixelsNowEditErased,
        };
    }

    /// Returns the largest pixel count that currently fits in available VRAM for T2I (`#178`).
    pub fn maxPixelsNow(self: *const QwenImage21Pipeline) u64 {
        return vram_plan.maxPixelsNowQwen21(&self.dit, &self.vae, self.vram_hooks, self.dit.vram_ceiling_bytes, false);
    }

    /// Returns the largest pixel count that currently fits in available VRAM for full-frame edits (`#182`).
    pub fn maxPixelsNowEdit(self: *const QwenImage21Pipeline) u64 {
        return vram_plan.maxPixelsNowEditQwen21(&self.dit, &self.vae, self.vram_hooks, self.dit.vram_ceiling_bytes, false);
    }

    fn maxPixelsNowErased(ctx: *anyopaque) u64 {
        return (@as(*const QwenImage21Pipeline, @ptrCast(@alignCast(ctx)))).maxPixelsNow();
    }
    fn maxPixelsNowEditErased(ctx: *anyopaque) u64 {
        return (@as(*const QwenImage21Pipeline, @ptrCast(@alignCast(ctx)))).maxPixelsNowEdit();
    }
    fn generateErased(ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
        return (@as(*QwenImage21Pipeline, @ptrCast(@alignCast(ctx)))).generate(gpa, io, req);
    }
    fn generateBatchErased(ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult {
        return (@as(*QwenImage21Pipeline, @ptrCast(@alignCast(ctx)))).generateBatch(gpa, io, req);
    }

    /// Execute one serialized ephemeral T2I or multi-ref Edit request (`0 MiB` VRAM on return).
    pub fn generate(self: *QwenImage21Pipeline, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
        return generateSingleFromBatch(self, gpa, io, req);
    }

    /// Execute a serialized multi-seed macro-batch (`1..8` seeds) in ONE Ref-VAE window, ONE TE pass,
    /// ONE DiT `VramArbiter` residency window, and ONE VAE-decode residency window (`#112`, `0 MiB` VRAM on return).
    pub fn generateBatch(self: *QwenImage21Pipeline, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult {
        const vp = try validateBatchRequest(req, self.steps_limits, self.guidance_limits, schedule_mod.qwen21_sizes);
        const steps = vp.steps;
        const guidance = vp.guidance;
        const use_cfg = guidance > 1.0;
        try events.checkCancel(req.cancel_flag);

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        try events.checkCancel(req.cancel_flag);
        // Bind the main CUDA context on HTTP worker threads before any arbiter/GPU calls.
        if (self.cuda_ctx) |c| try c.setCurrent();

        const crop_plan = helpers.initCropPlan(req.region, req.width, req.height);
        const work_w: u32 = crop_plan.cropW();
        const work_h: u32 = crop_plan.cropH();
        const h_lat: u32 = work_h / 16;
        const w_lat: u32 = work_w / 16;
        const use_global_ref = crop_plan.cropped and req.region_global_ref;
        var single_seed = [1]u64{req.seed orelse @as(u64, @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(io, .awake).nanoseconds))))};
        const seeds: []const u64 = if (req.seeds.len > 0) req.seeds else &single_seed;
        const batch_k = seeds.len;

        // Pre-flight check BEFORE any GPU work (`#178`, `#182`, `#183`): tokenize prompt + LoRAs + exact predicted refs.
        const n_eff_refs = req.ref_images.len + @as(usize, if (use_global_ref) 1 else 0);
        var tok_res = try tokenizeQwenImage21Prompt(gpa, &self.tok, req.prompt, n_eff_refs);
        defer tok_res.deinit(gpa);
        var uncond_tok_opt: ?PromptTokens = if (use_cfg)
            try tokenizeQwenImage21Prompt(gpa, &self.tok, req.negative_prompt, n_eff_refs)
        else
            null;
        defer if (uncond_tok_opt) |*ut| ut.deinit(gpa);
        var single_lora = [1]lora_mod.Spec{.{ .path = req.lora_path orelse "", .strength = req.lora_strength }};
        const lora_specs: []const lora_mod.Spec = if (req.loras.len > 0) req.loras else if (req.lora_path != null) &single_lora else &.{};
        const lora_est = try lora_mod.estimateVramMany(gpa, io, lora_specs);
        const te_hit_preflight = self.te_cache.lookup(tok_res.ids) != null and (uncond_tok_opt == null or self.te_cache.lookup(uncond_tok_opt.?.ids) != null);
        const src_dims = try vram_plan.SourceDimsList.peek(req.ref_images, req.width, req.height, req.region);
        var req_plan: vram_plan.Qwen21RequestPlan = .{
            .dit = &self.dit,
            .vae = &self.vae,
            .src_dims = &src_dims,
            .ref_resolution = req.ref_resolution,
            .region = req.region,
            .region_global_ref = req.region_global_ref,
            .n_txt = @intCast(@max(tok_res.ids.len, if (uncond_tok_opt) |ut| ut.ids.len else 1)),
            .use_cfg = use_cfg,
            .lora_est = lora_est,
            .te_cached = te_hit_preflight,
        };
        const preflight_budget = req_plan.budgetForSize(req.width, req.height);
        const est_enc_preflight = preflight_budget.encode_bytes;
        const est_dec_vram = preflight_budget.decode_bytes;
        try vram_plan.checkPreflightWithFitSearch(
            schedule_mod.qwen21_sizes,
            req.width,
            req.height,
            vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes),
            preflight_budget,
            self.maxPixelsNow(),
            self.maxPixelsNowEdit(),
            &req_plan,
            vram_plan.Qwen21RequestPlan.peakForSize,
            req.vram_shortage,
        );

        // Hold MoE regrowth across ALL stages of this picture (`#183`: LLM may only shrink until decode finishes!).
        if (self.vram_hooks) |h| h.setGrowHold(true);
        defer if (self.vram_hooks) |h| h.setGrowHold(false);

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
        var region_thumb_rgb: ?[]u8 = null;
        defer if (region_thumb_rgb) |b| gpa.free(b);

        var vae_ms: f64 = 0.0;
        if (req.ref_images.len > 0) {
            const t_enc0 = std.Io.Timestamp.now(io, .awake);
            var vae_plan = helpers.EncodeVaeWorkPlan.fromRefs(src_dims.items[0..src_dims.len], req.ref_images.len, work_w, work_h, req.ref_resolution, req.denoise, req.region != null, crop_plan.cropped, use_global_ref, vae_mod.QwenImage21Vae.countEncodeBands, req.observer, req.cancel_flag);
            var enc_attempt: u32 = 0;
            while (true) : (enc_attempt += 1) {
                const enc_need = est_enc_preflight + @as(u64, enc_attempt) * vram_plan.stage_retry_extra_bytes;
                acquireVramObserved(self.vram_hooks, enc_need, req) catch |err| {
                    if (enc_attempt == 0 and err == error.VramLimitExceeded) {
                        try vram_plan.waitBeforeStageRetry(io, req.cancel_flag);
                        continue;
                    }
                    vram_plan.recordStageFailure(req.vram_shortage, .encode, enc_need, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                    return err;
                };
                defer self.releaseVram();
                vae_plan.emitStart();
                for (ref_bufs.items) |b| gpa.free(b);
                ref_bufs.clearRetainingCapacity();
                ref_latents.clearRetainingCapacity();
                if (owned_base_latent) |b| {
                    gpa.free(b);
                    owned_base_latent = null;
                }
                base_latent = null;
                if (region_src_rgb) |b| {
                    gpa.free(b);
                    region_src_rgb = null;
                }
                if (region_thumb_rgb) |b| {
                    gpa.free(b);
                    region_thumb_rgb = null;
                }

                const enc_res: Error!void = blk_enc: {
                    for (req.ref_images, 0..) |img_bytes, ri| {
                        try events.checkCancel(req.cancel_flag);
                        var rgb = try vision.image.decode(gpa, img_bytes);
                        defer rgb.deinit(gpa);
                        if (ri == 0 and req.region != null) {
                            if (rgb.width != req.width or rgb.height != req.height) break :blk_enc error.RegionSizeMismatch;
                            region_src_rgb = try gpa.dupe(u8, rgb.pixels);
                            if (crop_plan.cropped) {
                                if (req.observer != null) {
                                    region_thumb_rgb = try region_mod.buildPreviewThumbRgb(gpa, rgb.pixels, req.width, req.height);
                                }
                                const crop_u8 = try region_mod.extractCropRgb(gpa, rgb.pixels, req.width, crop_plan.crop);
                                defer gpa.free(crop_u8);
                                const crop_img: vision.image.RgbImage = .{ .width = work_w, .height = work_h, .pixels = crop_u8 };
                                const rgba_crop = try rgbToRgbaF32Crop(gpa, crop_img, work_w, work_h);
                                defer gpa.free(rgba_crop);
                                const z_crop = try self.vae.encodeWithProgress(gpa, io, &self.fns, rgba_crop, work_h, work_w, null, vae_plan.nextRange(vae_mod.QwenImage21Vae.countEncodeBands(work_h, work_w)));
                                errdefer gpa.free(z_crop);
                                normalizeQwenLatentInPlace(z_crop, h_lat, w_lat);
                                try ref_bufs.append(gpa, z_crop);
                                try ref_latents.append(gpa, .{ .data = z_crop, .h_lat = h_lat, .w_lat = w_lat });
                                base_latent = z_crop;
                                if (use_global_ref) {
                                    const gd = computeRefDimensions(rgb.width, rgb.height, 5, 512);
                                    const rgba_g = try rgbToRgbaF32Resize(gpa, rgb, gd.w, gd.h);
                                    defer gpa.free(rgba_g);
                                    const z_g = try self.vae.encodeWithProgress(gpa, io, &self.fns, rgba_g, gd.h, gd.w, null, vae_plan.nextRange(vae_mod.QwenImage21Vae.countEncodeBands(gd.h, gd.w)));
                                    errdefer gpa.free(z_g);
                                    normalizeQwenLatentInPlace(z_g, gd.h / 16, gd.w / 16);
                                    try ref_bufs.append(gpa, z_g);
                                    try ref_latents.append(gpa, .{ .data = z_g, .h_lat = gd.h / 16, .w_lat = gd.w / 16 });
                                }
                                continue;
                            }
                        }
                        const rdims = if (ri == 0 and req.region != null)
                            RefDims{ .w = work_w, .h = work_h, .needs_resize = false }
                        else
                            computeEditRefDimensions(ri, rgb.width, rgb.height, work_w, work_h, req.ref_images.len, req.ref_resolution, req.region == null);
                        const rh: u32 = rdims.h;
                        const rw: u32 = rdims.w;
                        const rgba_in = if (rdims.needs_resize)
                            try rgbToRgbaF32Resize(gpa, rgb, rw, rh)
                        else
                            try rgbToRgbaF32Crop(gpa, rgb, rw, rh);
                        defer gpa.free(rgba_in);

                        const z = try self.vae.encodeWithProgress(gpa, io, &self.fns, rgba_in, rh, rw, null, vae_plan.nextRange(vae_mod.QwenImage21Vae.countEncodeBands(rh, rw)));
                        errdefer gpa.free(z);
                        normalizeQwenLatentInPlace(z, rh / 16, rw / 16);
                        try ref_bufs.append(gpa, z);
                        try ref_latents.append(gpa, .{ .data = z, .h_lat = rh / 16, .w_lat = rw / 16 });

                        if (ri == 0 and (req.denoise < 1.0 or req.region != null)) {
                            if (rh / 16 == h_lat and rw / 16 == w_lat) {
                                base_latent = z;
                            } else {
                                const resized = try rgbToRgbaF32Resize(gpa, rgb, work_w, work_h);
                                defer gpa.free(resized);
                                const z_base = try self.vae.encodeWithProgress(gpa, io, &self.fns, resized, work_h, work_w, null, vae_plan.nextRange(vae_mod.QwenImage21Vae.countEncodeBands(work_h, work_w)));
                                errdefer gpa.free(z_base);
                                normalizeQwenLatentInPlace(z_base, h_lat, w_lat);
                                owned_base_latent = z_base;
                                base_latent = z_base;
                            }
                        }
                    }
                };
                enc_res catch |err| {
                    if (enc_attempt == 0 and (err == error.OutOfMemory or err == error.VramLimitExceeded)) {
                        try vram_plan.waitBeforeStageRetry(io, req.cancel_flag);
                        continue;
                    }
                    if (err == error.OutOfMemory or err == error.VramLimitExceeded) {
                        vram_plan.recordStageFailure(req.vram_shortage, .encode, enc_need, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                    }
                    return err;
                };
                break;
            }
            const t_enc1 = std.Io.Timestamp.now(io, .awake);
            vae_ms += @as(f64, @floatFromInt(t_enc0.durationTo(t_enc1).nanoseconds)) / 1e6;
        }

        // 3. Ephemeral Qwen3-VL 8B text encoder (6.75 GiB -> 0 MiB), skipped on 2-slot prompt cache hit (`#86`, `#187`).
        try events.checkCancel(req.cancel_flag);
        var uncached_cond: ?te_mod.ConditionResult = null;
        defer if (uncached_cond) |*c| c.deinit(gpa);
        var uncached_uncond: ?te_mod.ConditionResult = null;
        defer if (uncached_uncond) |*c| c.deinit(gpa);
        var te_ms: f64 = 0.0;
        const cond_hit = self.te_cache.lookup(tok_res.ids) != null;
        const uncond_hit = uncond_tok_opt == null or self.te_cache.lookup(uncond_tok_opt.?.ids) != null;
        const te_total_layers: u32 = (if (!cond_hit) te_mod.num_layers else 0) + (if (uncond_tok_opt != null and !uncond_hit) te_mod.num_layers else 0);
        const cond_enc = try self.encodePromptCached(gpa, io, tok_res.ids, req, cond_hit and uncond_hit, 0, if (te_total_layers > 0) te_total_layers else te_mod.num_layers, &uncached_cond, &te_ms);
        const cond_hidden = cond_enc.hidden;
        const cond_n_tokens = cond_enc.n_tokens;
        var uncond_hidden: ?[]const f32 = null;
        var uncond_n_tokens: u32 = 0;
        if (uncond_tok_opt) |ut| {
            try events.checkCancel(req.cancel_flag);
            const u_enc = try self.encodePromptCached(gpa, io, ut.ids, req, false, if (!cond_hit) te_mod.num_layers else 0, if (te_total_layers > 0) te_total_layers else te_mod.num_layers, &uncached_uncond, &te_ms);
            uncond_hidden = u_enc.hidden;
            uncond_n_tokens = u_enc.n_tokens;
        }

        // 4. Ephemeral Qwen-Image-2.1 32L DiT denoising (~8-10 GiB -> 0 MiB) in ONE residency window.
        var noises = try helpers.NoiseBatch.init(gpa, seeds, @as(usize, h_lat) * w_lat * 64);
        defer noises.deinit(gpa);
        var crop_obs_wrap: helpers.CropPreviewObserver = undefined;
        const dit_observer = helpers.CropPreviewObserver.wrapOptional(&crop_obs_wrap, req.observer, crop_plan, req.width, req.height, region_thumb_rgb);

        var actual_steps: u32 = steps;
        const t_dit0 = std.Io.Timestamp.now(io, .awake);
        const lats_norm = blk: {
            const est_dit_vram: u64 = self.dit.estimateSessionVramBytesWithAdapters(
                h_lat,
                w_lat,
                @max(cond_n_tokens, uncond_n_tokens),
                ref_latents.items,
                !use_cfg,
                lora_est,
            ) + vram_plan.stage_margin_bytes;
            req_plan.n_txt = @max(cond_n_tokens, uncond_n_tokens);
            req_plan.te_cached = self.te_cache.lookup(tok_res.ids) != null and (uncond_tok_opt == null or self.te_cache.lookup(uncond_tok_opt.?.ids) != null);
            try vram_plan.checkPreflightWithFitSearch(
                schedule_mod.qwen21_sizes,
                req.width,
                req.height,
                vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes),
                .{ .dit_bytes = est_dit_vram, .decode_bytes = est_dec_vram },
                self.maxPixelsNow(),
                self.maxPixelsNowEdit(),
                &req_plan,
                vram_plan.Qwen21RequestPlan.peakForSize,
                req.vram_shortage,
            );
            var dit_attempt: u32 = 0;
            while (true) : (dit_attempt += 1) {
                const dit_need = est_dit_vram + @as(u64, dit_attempt) * vram_plan.stage_retry_extra_bytes;
                acquireVramObserved(self.vram_hooks, dit_need, req) catch |err| {
                    if (dit_attempt == 0 and err == error.VramLimitExceeded) {
                        try vram_plan.waitBeforeStageRetry(io, req.cancel_flag);
                        continue;
                    }
                    vram_plan.recordStageFailure(req.vram_shortage, .denoise, dit_need, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                    return err;
                };
                defer self.releaseVram();
                var sess = self.dit.loadSessionWithLorasAndProgress(gpa, io, &self.fns, lora_specs, req.observer, req.cancel_flag) catch |err| {
                    if (dit_attempt == 0 and (err == error.OutOfMemory or err == error.VramLimitExceeded)) {
                        try vram_plan.waitBeforeStageRetry(io, req.cancel_flag);
                        continue;
                    }
                    if (err == error.OutOfMemory or err == error.VramLimitExceeded) {
                        vram_plan.recordStageFailure(req.vram_shortage, .denoise, dit_need, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                    }
                    return err;
                };
                defer sess.deinit();
                try events.checkCancel(req.cancel_flag);
                const sampled = sess.sampleBatch(
                    gpa,
                    noises.slice(),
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
                        .guidance_scale = guidance,
                        .use_prefix_cache = !use_cfg,
                        .denoise = req.denoise,
                        .taylorseer = req.taylorseer,
                        .dicache = req.dicache,
                        .observer = dit_observer,
                        .cancel_flag = req.cancel_flag,
                        .region = if (req.region != null) crop_plan.local_lbox else null,
                        .schedule_mode = if (req.shift != null) .legacy_shift else if (self.is_turbo) .turbo else .base,
                        .custom_sigmas = req.sigmas,
                        .uncond_context = uncond_hidden,
                        .uncond_n_txt = uncond_n_tokens,
                        .uncond_image_slots = if (uncond_tok_opt) |ut| ut.image_slots else &.{},
                        .out_active_steps = &actual_steps,
                    },
                    null,
                ) catch |err| {
                    if (dit_attempt == 0 and (err == error.OutOfMemory or err == error.VramLimitExceeded)) {
                        try vram_plan.waitBeforeStageRetry(io, req.cancel_flag);
                        continue;
                    }
                    if (err == error.OutOfMemory or err == error.VramLimitExceeded) {
                        vram_plan.recordStageFailure(req.vram_shortage, .denoise, dit_need, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                    }
                    return err;
                };
                break :blk sampled;
            }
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

        // 5. Ephemeral streamed & banded Qwen-Image-2.1 VAE decode (`<= 1.9 GiB -> 0 MiB`, `#179`, `#178`, `#182`).
        try events.checkCancel(req.cancel_flag);
        const items = try gpa.alloc(BatchItem, batch_k);
        var encoded_count: usize = 0;
        errdefer {
            for (items[0..encoded_count]) |it| gpa.free(it.png_bytes);
            gpa.free(items);
        }
        const Sink = helpers.DecodePngSink(BatchItem, Error, true);
        var sink_ctx: Sink = .{
            .gpa = gpa,
            .width = req.width,
            .height = req.height,
            .rgba_out = req.rgba,
            .region = req.region,
            .crop = crop_plan.crop,
            .region_src = region_src_rgb,
            .seeds = seeds,
            .observer = req.observer,
            .cancel_flag = req.cancel_flag,
            .items = items,
            .encoded = &encoded_count,
        };
        const t_dec0 = std.Io.Timestamp.now(io, .awake);
        const rgbas = blk: {
            vram_plan.acquireDecodeWithRetry(
                io,
                self.vram_hooks,
                est_dec_vram,
                req.observer,
                req.cancel_flag,
                vram_plan.default_decode_retry_attempts,
                vram_plan.default_decode_retry_sleep_ms,
            ) catch |err| {
                if (err == error.VramLimitExceeded) {
                    vram_plan.recordStageFailure(req.vram_shortage, .decode, est_dec_vram, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                }
                return err;
            };
            defer self.releaseVram();
            break :blk try self.vae.decodeBatchWithProgress(gpa, io, &self.fns, lat_views[0..batch_k], h_lat, w_lat, null, .{
                .ctx = &sink_ctx,
                .onImageFn = Sink.onImg,
            }, req.observer, req.cancel_flag);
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
            .steps = actual_steps,
            .guidance = guidance,
            .te_ms = te_ms,
            .dit_ms = dit_ms,
            .vae_ms = vae_ms,
        };
    }

    fn encodePromptCached(
        self: *QwenImage21Pipeline,
        gpa: Allocator,
        io: std.Io,
        ids: []const u32,
        req: GenerateRequest,
        emit_cached: bool,
        layer_offset: u32,
        layer_total: u32,
        uncached_out: *?te_mod.ConditionResult,
        te_ms: *f64,
    ) Error!struct { hidden: []const f32, n_tokens: u32 } {
        if (self.te_cache.lookupTouch(ids)) |hit| {
            if (emit_cached) {
                if (req.observer) |obs| obs.emitStageProgress(.{ .stage = .encode, .part = .text, .done = te_mod.num_layers, .total = te_mod.num_layers, .unit = .layers, .cached = true });
            }
            log.info("TE prompt cache hit ({d} tok, 0.0 ms)", .{hit.n_tokens});
            return .{ .hidden = hit.hidden, .n_tokens = hit.n_tokens };
        }
        const t0 = std.Io.Timestamp.now(io, .awake);
        const cond = blk: {
            var te_attempt: u32 = 0;
            while (true) : (te_attempt += 1) {
                const te_need = vram_plan.te_lease_bytes + @as(u64, te_attempt) * vram_plan.stage_retry_extra_bytes;
                acquireVramObserved(self.vram_hooks, te_need, req) catch |err| {
                    if (te_attempt == 0 and err == error.VramLimitExceeded) {
                        try vram_plan.waitBeforeStageRetry(io, req.cancel_flag);
                        continue;
                    }
                    vram_plan.recordStageFailure(req.vram_shortage, .encode, te_need, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                    return err;
                };
                defer self.releaseVram();
                const res = self.te.encodeTokens(gpa, io, &self.fns, ids, .{
                    .crop_system_turn = true,
                    .observer = req.observer,
                    .cancel_flag = req.cancel_flag,
                    .layer_offset = layer_offset,
                    .layer_total = layer_total,
                }, null) catch |err| {
                    if (te_attempt == 0 and (err == error.OutOfMemory or err == error.VramLimitExceeded)) {
                        try vram_plan.waitBeforeStageRetry(io, req.cancel_flag);
                        continue;
                    }
                    if (err == error.OutOfMemory or err == error.VramLimitExceeded) {
                        vram_plan.recordStageFailure(req.vram_shortage, .encode, te_need, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                    }
                    return err;
                };
                break :blk res;
            }
        };
        const t1 = std.Io.Timestamp.now(io, .awake);
        te_ms.* += @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
        if (self.te_cache.storeOwned(gpa, ids, cond.hidden, cond.n_tokens, cond.hidden_dim) catch false) {
            const hit = self.te_cache.lookup(ids).?;
            return .{ .hidden = hit.hidden, .n_tokens = hit.n_tokens };
        }
        uncached_out.* = cond;
        return .{ .hidden = cond.hidden, .n_tokens = cond.n_tokens };
    }

    fn releaseVram(self: *const QwenImage21Pipeline) void {
        releaseVramHook(self.vram_hooks);
    }
};

/// Ephemeral `Ideogram 4.6` + `Flux.2 VAE` T2I + multi-ref Edit pipeline (`0 MiB` VRAM at rest).
pub const Ideogram46Pipeline = struct {
    fns: root.KernelFns,
    owns_fns: bool = true,
    tok: tokenizer.Tokenizer,
    te: te_mod.Qwen3VlEncoder,
    dit: ideogram_mod.Ideogram46Dit,
    vae: flux2_vae_mod.Flux2Vae,
    model_name: []const u8,
    is_turbo: bool = true,
    steps_limits: schedule_mod.StepsLimits = schedule_mod.ideogram46_steps_limits,
    guidance_limits: schedule_mod.GuidanceLimits = schedule_mod.ideogram46_guidance_limits,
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
            .owns_fns = shared.owns_fns,
            .tok = shared.tok,
            .te = shared.te,
            .dit = dit,
            .vae = vae,
            .model_name = cfg.model_name,
            .is_turbo = schedule_mod.isTurboName(cfg.model_name) or schedule_mod.isTurboName(cfg.dit_path),
            .steps_limits = cfg.steps_limits orelse schedule_mod.ideogram46_steps_limits,
            .guidance_limits = cfg.guidance_limits orelse schedule_mod.ideogram46_guidance_limits,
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
        if (self.owns_fns) self.fns.unload();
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
                .supports_lora = true,
                .default_steps = self.steps_limits.default,
                .steps = self.steps_limits,
                .guidance = self.guidance_limits,
                .sizes = schedule_mod.ideogram46_sizes,
            },
            .generateFn = generateErased,
            .generateBatchFn = generateBatchErased,
            .maxPixelsNowFn = maxPixelsNowErased,
            .maxPixelsNowEditFn = maxPixelsNowEditErased,
        };
    }

    /// Returns the largest pixel count that currently fits in available VRAM for T2I (`#178`).
    pub fn maxPixelsNow(self: *const Ideogram46Pipeline) u64 {
        return vram_plan.maxPixelsNowIdeogram46(&self.dit, &self.vae, self.vram_hooks, self.dit.vram_ceiling_bytes, false);
    }

    /// Returns the largest pixel count that currently fits in available VRAM for full-frame edits (`#182`).
    pub fn maxPixelsNowEdit(self: *const Ideogram46Pipeline) u64 {
        return vram_plan.maxPixelsNowEditIdeogram46(&self.dit, &self.vae, self.vram_hooks, self.dit.vram_ceiling_bytes, false);
    }

    fn maxPixelsNowErased(ctx: *anyopaque) u64 {
        return (@as(*const Ideogram46Pipeline, @ptrCast(@alignCast(ctx)))).maxPixelsNow();
    }
    fn maxPixelsNowEditErased(ctx: *anyopaque) u64 {
        return (@as(*const Ideogram46Pipeline, @ptrCast(@alignCast(ctx)))).maxPixelsNowEdit();
    }
    fn generateErased(ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
        return (@as(*Ideogram46Pipeline, @ptrCast(@alignCast(ctx)))).generate(gpa, io, req);
    }
    fn generateBatchErased(ctx: *anyopaque, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult {
        return (@as(*Ideogram46Pipeline, @ptrCast(@alignCast(ctx)))).generateBatch(gpa, io, req);
    }

    /// Run one ephemeral `Ideogram 4.6` generation or multi-ref edit (`0 MiB` VRAM on return).
    pub fn generate(self: *Ideogram46Pipeline, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateResult {
        return generateSingleFromBatch(self, gpa, io, req);
    }

    /// Execute a serialized multi-seed `Ideogram 4.6` macro-batch (`1..8` seeds) in ONE Ref-VAE window,
    /// ONE TE pass, ONE DiT `VramArbiter` residency window, and ONE Flux.2 VAE-decode residency window (`#112`).
    pub fn generateBatch(self: *Ideogram46Pipeline, gpa: Allocator, io: std.Io, req: GenerateRequest) Error!GenerateBatchResult {
        const vp = try validateBatchRequest(req, self.steps_limits, self.guidance_limits, schedule_mod.ideogram46_sizes);
        const steps = vp.steps;
        const guidance = vp.guidance;
        try events.checkCancel(req.cancel_flag);

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        try events.checkCancel(req.cancel_flag);
        if (self.cuda_ctx) |c| try c.setCurrent();

        const crop_plan = helpers.initCropPlan(req.region, req.width, req.height);
        const work_w: u32 = crop_plan.cropW();
        const work_h: u32 = crop_plan.cropH();
        const h_lat: u32 = work_h / 16;
        const w_lat: u32 = work_w / 16;
        const use_global_ref = crop_plan.cropped and req.region_global_ref;
        var single_seed = [1]u64{req.seed orelse @as(u64, @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(io, .awake).nanoseconds))))};
        const seeds: []const u64 = if (req.seeds.len > 0) req.seeds else &single_seed;
        const batch_k = seeds.len;

        // Pre-flight check BEFORE any GPU work (`#178`, `#182`, `#183`, `#186`): tokenize prompt + LoRAs/LoKrs + exact predicted refs.
        const ids = try tokenizeIdeogram4Prompt(gpa, &self.tok, req.prompt);
        defer gpa.free(ids);
        var single_lora = [1]lora_mod.Spec{.{ .path = req.lora_path orelse "", .strength = req.lora_strength }};
        const lora_specs: []const lora_mod.Spec = if (req.loras.len > 0) req.loras else if (req.lora_path != null) &single_lora else &.{};
        const lora_est = try lora_mod.estimateVramManyFor(gpa, io, .ideogram46, lora_specs);
        const te_hit_preflight = self.te_cache.lookup(ids) != null;
        const src_dims = try vram_plan.SourceDimsList.peek(req.ref_images, req.width, req.height, req.region);
        var req_plan: vram_plan.Ideogram46RequestPlan = .{
            .dit = &self.dit,
            .vae = &self.vae,
            .src_dims = &src_dims,
            .ref_resolution = req.ref_resolution,
            .region = req.region,
            .region_global_ref = req.region_global_ref,
            .n_txt = @intCast(@max(ids.len, 1)),
            .lora_est = lora_est,
            .te_cached = te_hit_preflight,
        };
        const preflight_budget = req_plan.budgetForSize(req.width, req.height);
        const est_enc_vram = preflight_budget.encode_bytes;
        const est_dec_vram = preflight_budget.decode_bytes;
        try vram_plan.checkPreflightWithFitSearch(
            schedule_mod.ideogram46_sizes,
            req.width,
            req.height,
            vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes),
            preflight_budget,
            self.maxPixelsNow(),
            self.maxPixelsNowEdit(),
            &req_plan,
            vram_plan.Ideogram46RequestPlan.peakForSize,
            req.vram_shortage,
        );

        // Hold MoE regrowth across ALL stages of this picture (`#183`).
        if (self.vram_hooks) |h| h.setGrowHold(true);
        defer if (self.vram_hooks) |h| h.setGrowHold(false);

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
        var region_thumb_rgb: ?[]u8 = null;
        defer if (region_thumb_rgb) |b| gpa.free(b);

        var vae_ms: f64 = 0.0;
        if (req.ref_images.len > 0) {
            const t_enc0 = std.Io.Timestamp.now(io, .awake);
            var vae_plan = helpers.EncodeVaeWorkPlan.fromRefs(src_dims.items[0..src_dims.len], req.ref_images.len, work_w, work_h, req.ref_resolution, req.denoise, req.region != null, crop_plan.cropped, use_global_ref, flux2_vae_mod.Flux2Vae.countEncodeTiles, req.observer, req.cancel_flag);
            try acquireVramObserved(self.vram_hooks, est_enc_vram, req);
            defer self.releaseVram();
            vae_plan.emitStart();
            for (req.ref_images, 0..) |img_bytes, ri| {
                try events.checkCancel(req.cancel_flag);
                var rgb = try vision.image.decode(gpa, img_bytes);
                defer rgb.deinit(gpa);
                if (ri == 0 and req.region != null) {
                    if (rgb.width != req.width or rgb.height != req.height) return error.RegionSizeMismatch;
                    region_src_rgb = try gpa.dupe(u8, rgb.pixels);
                    if (crop_plan.cropped) {
                        if (req.observer != null) {
                            region_thumb_rgb = try region_mod.buildPreviewThumbRgb(gpa, rgb.pixels, req.width, req.height);
                        }
                        const crop_u8 = try region_mod.extractCropRgb(gpa, rgb.pixels, req.width, crop_plan.crop);
                        defer gpa.free(crop_u8);
                        const crop_img: vision.image.RgbImage = .{ .width = work_w, .height = work_h, .pixels = crop_u8 };
                        const rgb_crop = try rgbToF3201Crop(gpa, crop_img, work_w, work_h);
                        defer gpa.free(rgb_crop);
                        const z_crop = try self.vae.encodeWithProgress(gpa, io, &self.fns, rgb_crop, work_h, work_w, null, vae_plan.nextRange(flux2_vae_mod.Flux2Vae.countEncodeTiles(work_h, work_w)));
                        errdefer gpa.free(z_crop);
                        ideogram_mod.processLatentIn(z_crop, h_lat, w_lat);
                        try ref_bufs.append(gpa, z_crop);
                        try ref_latents.append(gpa, .{ .data = z_crop, .h_lat = h_lat, .w_lat = w_lat });
                        base_latent = z_crop;
                        if (use_global_ref) {
                            const gd = computeRefDimensions(rgb.width, rgb.height, 5, 512);
                            const rgb_g = try rgbToF3201Resize(gpa, rgb, gd.w, gd.h);
                            defer gpa.free(rgb_g);
                            const z_g = try self.vae.encodeWithProgress(gpa, io, &self.fns, rgb_g, gd.h, gd.w, null, vae_plan.nextRange(flux2_vae_mod.Flux2Vae.countEncodeTiles(gd.h, gd.w)));
                            errdefer gpa.free(z_g);
                            ideogram_mod.processLatentIn(z_g, gd.h / 16, gd.w / 16);
                            try ref_bufs.append(gpa, z_g);
                            try ref_latents.append(gpa, .{ .data = z_g, .h_lat = gd.h / 16, .w_lat = gd.w / 16 });
                        }
                        continue;
                    }
                }
                const rdims = if (ri == 0 and req.region != null)
                    RefDims{ .w = work_w, .h = work_h, .needs_resize = false }
                else
                    computeEditRefDimensions(ri, rgb.width, rgb.height, work_w, work_h, req.ref_images.len, req.ref_resolution, req.region == null);
                const rh: u32 = rdims.h;
                const rw: u32 = rdims.w;
                const rgb_01 = if (rdims.needs_resize)
                    try rgbToF3201Resize(gpa, rgb, rw, rh)
                else
                    try rgbToF3201Crop(gpa, rgb, rw, rh);
                defer gpa.free(rgb_01);

                const z = try self.vae.encodeWithProgress(gpa, io, &self.fns, rgb_01, rh, rw, null, vae_plan.nextRange(flux2_vae_mod.Flux2Vae.countEncodeTiles(rh, rw)));
                errdefer gpa.free(z);
                ideogram_mod.processLatentIn(z, rh / 16, rw / 16);
                try ref_bufs.append(gpa, z);
                try ref_latents.append(gpa, .{ .data = z, .h_lat = rh / 16, .w_lat = rw / 16 });

                if (ri == 0 and (req.denoise < 1.0 or req.region != null)) {
                    if (rh / 16 == h_lat and rw / 16 == w_lat) {
                        base_latent = z;
                    } else {
                        const resized = try rgbToF3201Resize(gpa, rgb, work_w, work_h);
                        defer gpa.free(resized);
                        const z_base = try self.vae.encodeWithProgress(gpa, io, &self.fns, resized, work_h, work_w, null, vae_plan.nextRange(flux2_vae_mod.Flux2Vae.countEncodeTiles(work_h, work_w)));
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
            if (req.observer) |obs| obs.emitStageProgress(.{ .stage = .encode, .part = .text, .done = te_mod.num_layers, .total = te_mod.num_layers, .unit = .layers, .cached = true });
            cond_hidden = hit.hidden;
            cond_n_tokens = hit.n_tokens;
            log.info("TE prompt cache hit ({d} tok, 0.0 ms)", .{hit.n_tokens});
        } else {
            const t_te0 = std.Io.Timestamp.now(io, .awake);
            const cond = blk: {
                try acquireVramObserved(self.vram_hooks, 7600 * 1024 * 1024, req);
                defer self.releaseVram();
                break :blk try self.te.encodeTokens(gpa, io, &self.fns, ids, .{
                    .crop_system_turn = false,
                    .tap_layers = &te_mod.ideogram4_tap_layers,
                    .observer = req.observer,
                    .cancel_flag = req.cancel_flag,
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
        var noises = try helpers.NoiseBatch.init(gpa, seeds, @as(usize, h_lat) * w_lat * ideogram_mod.in_channels);
        defer noises.deinit(gpa);
        var crop_obs_wrap: helpers.CropPreviewObserver = undefined;
        const dit_observer = helpers.CropPreviewObserver.wrapOptional(&crop_obs_wrap, req.observer, crop_plan, req.width, req.height, region_thumb_rgb);

        var actual_steps: u32 = steps;
        const t_dit0 = std.Io.Timestamp.now(io, .awake);
        const lats = blk: {
            const est_vram: u64 = self.dit.estimateSessionVramBytesWithAdapters(h_lat, w_lat, cond_n_tokens, ref_latents.items, lora_est) + vram_plan.stage_margin_bytes;
            req_plan.n_txt = cond_n_tokens;
            req_plan.te_cached = self.te_cache.lookup(ids) != null;
            try vram_plan.checkPreflightWithFitSearch(
                schedule_mod.ideogram46_sizes,
                req.width,
                req.height,
                vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes),
                .{ .dit_bytes = est_vram, .decode_bytes = est_dec_vram },
                self.maxPixelsNow(),
                self.maxPixelsNowEdit(),
                &req_plan,
                vram_plan.Ideogram46RequestPlan.peakForSize,
                req.vram_shortage,
            );
            var dit_attempt: u32 = 0;
            while (true) : (dit_attempt += 1) {
                const dit_need = est_vram + @as(u64, dit_attempt) * vram_plan.stage_retry_extra_bytes;
                acquireVramObserved(self.vram_hooks, dit_need, req) catch |err| {
                    if (dit_attempt == 0 and err == error.VramLimitExceeded) {
                        try vram_plan.waitBeforeStageRetry(io, req.cancel_flag);
                        continue;
                    }
                    vram_plan.recordStageFailure(req.vram_shortage, .denoise, dit_need, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                    return err;
                };
                defer self.releaseVram();
                const sampled = self.dit.sampleBatch(
                    gpa,
                    io,
                    &self.fns,
                    noises.slice(),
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
                        .observer = dit_observer,
                        .cancel_flag = req.cancel_flag,
                        .region = if (req.region != null) crop_plan.local_lbox else null,
                        .out_active_steps = &actual_steps,
                        .loras = lora_specs,
                    },
                    null,
                ) catch |err| {
                    if (dit_attempt == 0 and (err == error.OutOfMemory or err == error.VramLimitExceeded)) {
                        try vram_plan.waitBeforeStageRetry(io, req.cancel_flag);
                        continue;
                    }
                    if (err == error.OutOfMemory or err == error.VramLimitExceeded) {
                        vram_plan.recordStageFailure(req.vram_shortage, .denoise, dit_need, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                    }
                    return err;
                };
                break :blk sampled;
            }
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

        // 5. Ephemeral streamed & tiled Flux.2 VAE decode (`<= 1.6 GiB -> 0 MiB`, `#179`, `#178`, `#182`).
        try events.checkCancel(req.cancel_flag);
        const items = try gpa.alloc(BatchItem, batch_k);
        var encoded_count: usize = 0;
        errdefer {
            for (items[0..encoded_count]) |it| gpa.free(it.png_bytes);
            gpa.free(items);
        }
        const Sink = helpers.DecodePngSink(BatchItem, Error, false);
        var sink_ctx: Sink = .{
            .gpa = gpa,
            .width = req.width,
            .height = req.height,
            .rgba_out = false,
            .region = req.region,
            .crop = crop_plan.crop,
            .region_src = region_src_rgb,
            .seeds = seeds,
            .observer = req.observer,
            .cancel_flag = req.cancel_flag,
            .items = items,
            .encoded = &encoded_count,
        };
        const t_dec0 = std.Io.Timestamp.now(io, .awake);
        const rgbs = blk: {
            vram_plan.acquireDecodeWithRetry(
                io,
                self.vram_hooks,
                est_dec_vram,
                req.observer,
                req.cancel_flag,
                vram_plan.default_decode_retry_attempts,
                vram_plan.default_decode_retry_sleep_ms,
            ) catch |err| {
                if (err == error.VramLimitExceeded) {
                    vram_plan.recordStageFailure(req.vram_shortage, .decode, est_dec_vram, vram_plan.queryAvailableVramBytes(self.vram_hooks, self.dit.vram_ceiling_bytes), self.maxPixelsNow(), self.maxPixelsNowEdit());
                }
                return err;
            };
            defer self.releaseVram();
            break :blk try self.vae.decodeBatchWithProgress(gpa, io, &self.fns, lat_views[0..batch_k], h_lat, w_lat, null, .{
                .ctx = &sink_ctx,
                .onImageFn = Sink.onImg,
            }, req.observer, req.cancel_flag);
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
            .steps = actual_steps,
            .guidance = guidance,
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
