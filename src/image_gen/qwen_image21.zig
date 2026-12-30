//! Ephemeral pure-Zig GPU `Qwen-Image-2.1` 32-layer Single-Stream DiT (`#83` Lot 3).
//!
//! Supports both `qwen_image_2.1_turbo_int8_convrot.safetensors` and
//! `qwen_image_2.1_int8_convrot.safetensors` (T2I and multi-reference image edit):
//! - **0 MiB VRAM and 0 MiB pinned host RAM at rest**: `open()` only reads the
//!   Safetensors header. `loadSession()` streams the 6.76 GiB `int8_convrot`
//!   weights straight from disk/OS page cache through a temporary 64 MiB pinned
//!   staging buffer into an ephemeral VRAM slab under `vram_ceiling_bytes` (22 GiB),
//!   and `session.deinit()` frees 100% of VRAM.
//! - **Prefix KV Cache**: text + reference image latents are modulated at `t = 0`
//!   and never attend to the target image, so their K/V across all 32 blocks are
//!   computed ONCE and cached in BF16; every denoising step runs only the target
//!   image tokens (`H_lat * W_lat`).

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const weights = @import("weights");
const root = @import("root.zig");
const lora_mod = @import("lora.zig");
const taylorseer = @import("taylorseer.zig");
const dicache = @import("dicache.zig");
const events = @import("events.zig");
const region_mod = @import("region.zig");
const schedule_mod = @import("schedule.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;
const KernelFns = root.KernelFns;
const LinearI8Offsets = root.LinearI8Offsets;
const alignUp = root.alignUp;
const bf16Round = root.bf16Round;

/// Hard card-wide VRAM ceiling (`22 GiB`) matching `AGENTS.md`.
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;

/// Transformer block count of `Qwen-Image-2.1`.
pub const num_layers: u32 = 32;
/// Attention head count of `Qwen-Image-2.1`.
pub const num_heads: u32 = 32;
/// Per-head dimension of `Qwen-Image-2.1`.
pub const head_dim: u32 = 128;
/// Hidden dimension of `Qwen-Image-2.1` (`num_heads * head_dim = 4096`).
pub const inner_dim: u32 = num_heads * head_dim;
/// SwiGLU MLP intermediate dimension (`inner_dim * 3 = 12288`).
pub const mlp_hidden: u32 = inner_dim * 3;
/// VAE latent channel count (`64`).
pub const latent_channels: u32 = 64;

/// Errors returned by `QwenImage21Dit`.
pub const Error = error{
    InvalidDitShape,
    VramLimitExceeded,
    Cancelled,
    OutOfMemory,
} || cuda.Error || weights.safetensors.Error || lora_mod.Error;

/// Reference image latent spliced into the prompt stream for multi-image editing.
pub const RefLatent = struct {
    /// Latent tensor in `NHWC` layout `[h_lat, w_lat, 64]` (normalized).
    data: []const f32,
    h_lat: u32,
    w_lat: u32,
};

/// Sampling parameters for FlowMatch Euler denoising.
pub const SampleConfig = struct {
    steps: u32 = 6,
    shift: f32 = 0.69,
    guidance_scale: f32 = 1.0,
    use_prefix_cache: bool = true,
    /// Flow-matching img2img denoise strength in `[0.05, 1.0]` (`1.0` = full T2I/edit from pure noise, `#112`).
    denoise: f32 = 1.0,
    /// Optional TaylorSeer DiT output forecasting (`#95`; `.disabled` by default -> bit-exact).
    taylorseer: taylorseer.Config = .disabled,
    /// Optional DiCache online shallow-probe adaptive caching (`#96`; `.disabled` by default -> bit-exact).
    /// Takes precedence over `taylorseer` when both are enabled.
    dicache: dicache.Config = .disabled,
    /// Optional per-step host observer (`null` = zero-cost bit-exact path, `#170`).
    observer: ?events.StepObserver = null,
    /// Optional cooperative cancellation flag checked between steps (`#170`).
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    /// Optional latent-space edit region (`#172`): cells outside are re-blended with `base_latent` each step.
    region: ?region_mod.LatentBox = null,
    /// Schedule curve selection (`#177`): `.legacy_shift` default preserves direct harness parity; pipeline sets `.turbo`/`.base`.
    schedule_mode: schedule_mod.Qwen21ScheduleMode = .legacy_shift,
    /// Optional explicit custom sigma list (`2..100` strictly decreasing values <= 1.0, `#177`).
    custom_sigmas: ?[]const f32 = null,
    /// Optional unconditional text conditioning (`[uncond_n_txt, 4096]`) for two-pass CFG when `guidance_scale > 1.0` (`#187`).
    uncond_context: ?[]const f32 = null,
    /// Token count for `uncond_context` (`#187`).
    uncond_n_txt: u32 = 0,
    /// Reference-image splice slots for `uncond_context` (`#187`).
    uncond_image_slots: []const u32 = &.{},
    /// Optional out-param receiving the actual number of Euler steps executed (`#187`).
    out_active_steps: ?*u32 = null,
};

const BlockOffsets = struct {
    norm_q: u64,
    norm_k: u64,
    to_q: LinearI8Offsets,
    to_k: LinearI8Offsets,
    to_v: LinearI8Offsets,
    to_out: LinearI8Offsets,
    gate_up: LinearI8Offsets,
    mlp_out: LinearI8Offsets,
};

const WeightLayout = struct {
    img_in: u64,
    txt_norm: u64,
    txt_in_layer: u64,
    txt_out_layer: u64,
    time_l1: u64,
    time_l2: u64,
    modulation: u64,
    norm_out_linear: u64,
    proj_out: u64,
    blocks: [num_layers]BlockOffsets,
    total_bytes: u64,
    ops: []cuda.transfer.FileSpan,
};

const Segment = struct {
    start: u32,
    end: u32,
    is_causal: bool,
};

const SequencePlan = struct {
    prefix_len: u32,
    img_len: u32,
    total_len: u32,
    segments: []Segment,
    rope_cs: []f32, // [total_len * 128] (64 pairs x {cos, sin})
    ref_order: []usize,

    fn deinit(self: *SequencePlan, gpa: Allocator) void {
        gpa.free(self.segments);
        gpa.free(self.rope_cs);
        gpa.free(self.ref_order);
        self.* = undefined;
    }
};

/// Ephemeral GPU `Qwen-Image-2.1` DiT descriptor (`0 MiB` VRAM & `0 MiB` pinned RAM at rest).
pub const QwenImage21Dit = struct {
    sf: SafetensorsFile,
    layout: WeightLayout,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,

    /// Parse Safetensors header and build GPU upload plan (`0 MiB` VRAM).
    pub fn open(gpa: Allocator, io: std.Io, dit_path: []const u8) Error!QwenImage21Dit {
        var sf = try SafetensorsFile.open(gpa, io, dit_path);
        errdefer sf.deinit();

        const layout = try buildWeightLayout(gpa, &sf);
        errdefer gpa.free(layout.ops);

        return .{ .sf = sf, .layout = layout };
    }

    /// Free CPU metadata.
    pub fn deinit(self: *QwenImage21Dit, gpa: Allocator) void {
        gpa.free(self.layout.ops);
        self.sf.deinit();
        self.* = undefined;
    }

    /// Estimate exact peak VRAM bytes required for a DiT session + `WorkScratch`
    /// given target latent dims, prompt tokens, ref latents, prefix-cache mode, and optional LoRA.
    pub fn estimateSessionVramBytes(
        self: *const QwenImage21Dit,
        h_lat: u32,
        w_lat: u32,
        n_txt: u32,
        ref_latents: []const RefLatent,
        use_prefix_cache: bool,
        extra_lora_bytes: u64,
        max_lora_rank_pad: u32,
    ) u64 {
        return self.estimateSessionVramBytesWithAdapters(h_lat, w_lat, n_txt, ref_latents, use_prefix_cache, .{
            .weight_bytes = extra_lora_bytes,
            .max_rank_pad = max_lora_rank_pad,
        });
    }

    /// Estimate exact peak VRAM bytes including LoRA + LoKr weights and scratch (`#186`).
    pub fn estimateSessionVramBytesWithAdapters(
        self: *const QwenImage21Dit,
        h_lat: u32,
        w_lat: u32,
        n_txt: u32,
        ref_latents: []const RefLatent,
        use_prefix_cache: bool,
        adapter_est: lora_mod.VramEstimate,
    ) u64 {
        const img_len: u32 = h_lat * w_lat;
        var prefix_len: u32 = n_txt;
        for (ref_latents) |ref| prefix_len += ref.h_lat * ref.w_lat;
        const total_len: u32 = prefix_len + img_len;
        const use_cache = use_prefix_cache and prefix_len > 0;
        const n_scratch: u32 = if (use_cache) @max(prefix_len, img_len) else total_len;
        const scratch_layout = WorkScratch.computeLayout(
            n_scratch,
            total_len,
            if (use_cache) prefix_len else 0,
            adapter_est,
        );
        return alignUp(self.layout.total_bytes, 256) + alignUp(adapter_est.weight_bytes, 256) + scratch_layout.total_bytes;
    }

    /// Ephemerally stream the 6.76 GiB weights to VRAM and return an RAII GPU session.
    pub fn loadSession(self: *const QwenImage21Dit, io: std.Io, fns: *const KernelFns) Error!Session {
        return self.loadSessionWithProgress(io, fns, null, null);
    }

    /// Like `loadSession`, reporting GPU-completed weight upload bytes and checking `cancel_flag` (`#209`).
    pub fn loadSessionWithProgress(self: *const QwenImage21Dit, io: std.Io, fns: *const KernelFns, on_bytes: ?cuda.transfer.ByteProgressHook, cancel_flag: ?*const std.atomic.Value(bool)) Error!Session {
        const w_bytes = alignUp(self.layout.total_bytes, 256);
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, w_bytes);
        const w_dev = try cuda.memory.alloc(w_bytes);
        errdefer cuda.memory.free(w_dev) catch |err| log.warn("dit w_dev free on err failed: {t}", .{err});
        cuda.transfer.uploadFileSpansWithProgressCancel(io, self.sf.path, self.layout.ops, w_dev, cuda.transfer.default_stage_bytes, on_bytes, cancel_flag) catch |err| return switch (err) {
            error.Cancelled => error.Cancelled,
            error.OpenFailed, error.ReadFailed => error.ReadFailed,
            else => |e| e,
        };
        return .{ .dit = self, .fns = fns, .w_dev = w_dev };
    }

    /// Ephemerally stream the base weights plus an optional single LoRA into VRAM (`#153`).
    pub fn loadSessionWithLora(self: *const QwenImage21Dit, gpa: Allocator, io: std.Io, fns: *const KernelFns, lora_spec: ?lora_mod.Spec) Error!Session {
        return self.loadSessionWithLoras(gpa, io, fns, if (lora_spec) |s| &.{s} else &.{});
    }

    /// Ephemerally stream base weights plus up to `lora.max_loras` canonically sorted LoRAs (`#176`).
    pub fn loadSessionWithLoras(self: *const QwenImage21Dit, gpa: Allocator, io: std.Io, fns: *const KernelFns, lora_specs: []const lora_mod.Spec) Error!Session {
        return self.loadSessionWithLorasAndProgress(gpa, io, fns, lora_specs, null, null);
    }

    /// Like `loadSessionWithLoras`, reporting `denoise/weights` progress and checking `cancel_flag` (`#209`).
    pub fn loadSessionWithLorasAndProgress(self: *const QwenImage21Dit, gpa: Allocator, io: std.Io, fns: *const KernelFns, lora_specs: []const lora_mod.Spec, observer: ?events.StepObserver, cancel_flag: ?*const std.atomic.Value(bool)) Error!Session {
        var wprog = events.ByteWeightsProgress.init(observer, self.layout.total_bytes);
        wprog.emitStart();
        var sess = try self.loadSessionWithProgress(io, fns, wprog.asHook(), cancel_flag);
        errdefer sess.deinit();
        var sorted_buf: [lora_mod.max_loras]lora_mod.Spec = undefined;
        const active = try lora_mod.canonicalizeSpecs(lora_specs, &sorted_buf);
        for (active) |spec| {
            try events.checkCancel(cancel_flag);
            sess.loras[sess.loras_len] = try lora_mod.DeviceLora.load(gpa, io, spec.path, spec.strength, self.vram_ceiling_bytes);
            sess.loras_len += 1;
        }
        wprog.emitDone();
        return sess;
    }

    /// Active VRAM-resident inference session for `QwenImage21Dit`.
    pub const Session = struct {
        dit: *const QwenImage21Dit,
        fns: *const KernelFns,
        w_dev: DevicePtr,
        loras: [lora_mod.max_loras]lora_mod.DeviceLora = undefined,
        loras_len: usize = 0,

        /// Free 100% of GPU weight and ephemeral LoRA VRAM.
        pub fn deinit(self: *Session) void {
            for (self.loras[0..self.loras_len]) |*l| l.deinit();
            cuda.memory.free(self.w_dev) catch |err| log.warn("dit w_dev free failed: {t}", .{err});
            self.* = undefined;
        }

        fn adapterEst(self: *const Session) lora_mod.VramEstimate {
            return lora_mod.estimateLoadedScratch(self.loras[0..self.loras_len]);
        }

        fn hasLokrOn(self: *const Session, layer_idx: usize, proj: lora_mod.Proj) bool {
            for (self.loras[0..self.loras_len]) |*dl| {
                if (dl.hasLokrOn(layer_idx, @backingInt(proj))) return true;
            }
            return false;
        }

        /// Execute a single denoising forward pass (`v_pred[h_lat, w_lat, 64]`).
        /// Supports T2I (`ref_latents = &.{}`, `image_slots = &.{}`), multi-ref Edit,
        /// and optional `use_prefix_cache` (for parity testing cached vs uncached).
        pub fn forwardOneStep(
            self: *const Session,
            gpa: Allocator,
            x_nhwc: []const f32,
            h_lat: u32,
            w_lat: u32,
            timestep: f32,
            context: []const f32,
            n_txt: u32,
            ref_latents: []const RefLatent,
            image_slots: []const u32,
            use_prefix_cache: bool,
            stream: ?cuda.Stream,
        ) Error![]f32 {
            const img_len = h_lat * w_lat;
            if (x_nhwc.len != @as(usize, img_len) * latent_channels) return error.InvalidDitShape;
            if (context.len != @as(usize, n_txt) * inner_dim) return error.InvalidDitShape;

            var plan = try buildSequencePlan(gpa, h_lat, w_lat, n_txt, ref_latents, image_slots);
            defer plan.deinit(gpa);

            const n_scratch = if (use_prefix_cache and plan.prefix_len > 0)
                @max(plan.prefix_len, plan.img_len)
            else
                plan.total_len;

            var scratch = try WorkScratch.alloc(
                self.dit.vram_ceiling_bytes,
                n_scratch,
                plan.total_len,
                if (use_prefix_cache) plan.prefix_len else 0,
                self.adapterEst(),
            );
            defer scratch.deinit();

            // 1. Upload RoPE table and project text + refs into prefix tokens.
            try cuda.memory.copyHtoD(scratch.rope_cs, std.mem.sliceAsBytes(plan.rope_cs));
            try self.computeModulation(&scratch, timestep, stream);

            // Project text + refs + target into `scratch.x_dev` (or split prefix/target when caching).
            if (use_prefix_cache and plan.prefix_len > 0) {
                // Prefix pass (t = 0): populate 32-layer BF16 prefix KV cache.
                try self.assembleTokens(&scratch, null, h_lat, w_lat, context, n_txt, ref_latents, image_slots, plan.ref_order, true, stream);
                const prefix_segs = plan.segments[0 .. plan.segments.len - 1];
                for (0..num_layers) |li| {
                    try self.runBlockPrefix(&scratch, li, plan.prefix_len, prefix_segs, stream);
                }
                // Target-only pass attending to [cached prefix_k/v; target_k/v].
                try self.assembleTargetTokens(&scratch, x_nhwc, img_len, stream);
                const target_rope = scratch.rope_cs + @as(u64, plan.prefix_len) * 128 * @sizeOf(f32);
                for (0..num_layers) |li| {
                    try self.runBlockCachedTarget(&scratch, li, plan.prefix_len, plan.img_len, target_rope, stream);
                }
                return try self.finishHead(gpa, &scratch, scratch.x_dev, img_len, stream);
            } else {
                try self.assembleTokens(&scratch, x_nhwc, h_lat, w_lat, context, n_txt, ref_latents, image_slots, plan.ref_order, false, stream);
                for (0..num_layers) |li| {
                    try self.runBlockUncached(&scratch, li, plan.prefix_len, plan.total_len, plan.segments, stream);
                }
                const target_x = scratch.x_dev + @as(u64, plan.prefix_len) * inner_dim * @sizeOf(f32);
                return try self.finishHead(gpa, &scratch, target_x, img_len, stream);
            }
        }

        /// Diagnostic: run `n_layers` (e.g. `1` for block 0) uncached and return full hidden states `[total_len, 4096]`.
        pub fn debugForwardLayers(
            self: *const Session,
            gpa: Allocator,
            x_nhwc: []const f32,
            h_lat: u32,
            w_lat: u32,
            timestep: f32,
            context: []const f32,
            n_txt: u32,
            n_layers: u32,
            out_mod_t: ?[]f32,
            out_mod_0: ?[]f32,
            out_init_x: ?[]f32,
            stream: ?cuda.Stream,
        ) Error![]f32 {
            var plan = try buildSequencePlan(gpa, h_lat, w_lat, n_txt, &.{}, &.{});
            defer plan.deinit(gpa);
            var scratch = try WorkScratch.alloc(self.dit.vram_ceiling_bytes, plan.total_len, plan.total_len, 0, self.adapterEst());
            defer scratch.deinit();
            try cuda.memory.copyHtoD(scratch.rope_cs, std.mem.sliceAsBytes(plan.rope_cs));
            try self.computeModulation(&scratch, timestep, stream);
            if (out_mod_t) |mt| try cuda.memory.copyDtoH(std.mem.sliceAsBytes(mt), scratch.mod_t);
            if (out_mod_0) |m0| try cuda.memory.copyDtoH(std.mem.sliceAsBytes(m0), scratch.mod_0);
            try self.assembleTokens(&scratch, x_nhwc, h_lat, w_lat, context, n_txt, &.{}, &.{}, plan.ref_order, false, stream);
            try cuda.Context.synchronize();
            if (out_init_x) |ix| try cuda.memory.copyDtoH(std.mem.sliceAsBytes(ix), scratch.x_dev);
            for (0..n_layers) |li| {
                try self.runBlockUncached(&scratch, li, plan.prefix_len, plan.total_len, plan.segments, stream);
            }
            try cuda.Context.synchronize();
            const out = try gpa.alloc(f32, @as(usize, plan.total_len) * inner_dim);
            errdefer gpa.free(out);
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), scratch.x_dev);
            return out;
        }

        /// Full FlowMatch Euler denoising loop (`steps` steps, optional Prefix KV Cache & CFG).
        /// Starts from `init_noise_nhwc` (`[h_lat, w_lat, 64]`) and returns denoised latent `[h_lat, w_lat, 64]`.
        pub fn sample(
            self: *const Session,
            gpa: Allocator,
            init_noise_nhwc: []const f32,
            h_lat: u32,
            w_lat: u32,
            context: []const f32,
            n_txt: u32,
            ref_latents: []const RefLatent,
            image_slots: []const u32,
            cfg: SampleConfig,
            stream: ?cuda.Stream,
        ) Error![]f32 {
            const noises = [_][]const f32{init_noise_nhwc};
            const batch = try self.sampleBatch(gpa, &noises, null, h_lat, w_lat, context, n_txt, ref_latents, image_slots, cfg, stream);
            defer gpa.free(batch);
            return batch[0];
        }

        /// Multi-seed FlowMatch Euler denoising (`#112`): computes RoPE, `WorkScratch`, and the 32-layer
        /// BF16 Prefix KV Cache ONCE and denoises all `init_noises` back-to-back in a single VRAM session.
        /// When `base_latent != null` and `cfg.denoise < 1.0`, starts from
        /// `x_t = sigma_start * noise + (1 - sigma_start) * base_latent` on the truncated sigma schedule.
        pub fn sampleBatch(
            self: *const Session,
            gpa: Allocator,
            init_noises: []const []const f32,
            base_latent: ?[]const f32,
            h_lat: u32,
            w_lat: u32,
            context: []const f32,
            n_txt: u32,
            ref_latents: []const RefLatent,
            image_slots: []const u32,
            cfg: SampleConfig,
            stream: ?cuda.Stream,
        ) Error![][]f32 {
            if (init_noises.len == 0) return error.InvalidDitShape;
            const img_len = h_lat * w_lat;
            const n_lat = @as(usize, img_len) * latent_channels;
            for (init_noises) |noise| {
                if (noise.len != n_lat) return error.InvalidDitShape;
            }
            if (base_latent) |z_base| {
                if (z_base.len != n_lat) return error.InvalidDitShape;
            }
            if (context.len != @as(usize, n_txt) * inner_dim) return error.InvalidDitShape;
            const use_cfg = cfg.guidance_scale > 1.0 and cfg.uncond_context != null;
            if (use_cfg) {
                if (cfg.uncond_context.?.len != @as(usize, cfg.uncond_n_txt) * inner_dim) return error.InvalidDitShape;
            }

            var plan = try buildSequencePlan(gpa, h_lat, w_lat, n_txt, ref_latents, image_slots);
            defer plan.deinit(gpa);
            var uncond_plan_opt: ?SequencePlan = if (use_cfg)
                try buildSequencePlan(gpa, h_lat, w_lat, cfg.uncond_n_txt, ref_latents, cfg.uncond_image_slots)
            else
                null;
            defer if (uncond_plan_opt) |*up| up.deinit(gpa);

            const use_cache = !use_cfg and cfg.use_prefix_cache and plan.prefix_len > 0;
            const max_total_len = if (uncond_plan_opt) |up| @max(plan.total_len, up.total_len) else plan.total_len;
            const n_scratch = if (use_cache) @max(plan.prefix_len, plan.img_len) else max_total_len;

            var scratch = try WorkScratch.alloc(
                self.dit.vram_ceiling_bytes,
                n_scratch,
                max_total_len,
                if (use_cache) plan.prefix_len else 0,
                self.adapterEst(),
            );
            defer scratch.deinit();

            if (!use_cfg) {
                try cuda.memory.copyHtoD(scratch.rope_cs, std.mem.sliceAsBytes(plan.rope_cs));
            }

            // Pre-compute prefix KV cache ONCE across all 32 blocks (t = 0 modulation) for all seeds.
            if (use_cache) {
                try self.computeModulation(&scratch, 1.0, stream);
                try self.assembleTokens(&scratch, null, h_lat, w_lat, context, n_txt, ref_latents, image_slots, plan.ref_order, true, stream);
                const prefix_segs = plan.segments[0 .. plan.segments.len - 1];
                for (0..num_layers) |li| {
                    try self.runBlockPrefix(&scratch, li, plan.prefix_len, prefix_segs, stream);
                }
            }

            const full_sigmas = if (cfg.custom_sigmas) |cs|
                schedule_mod.materializeCustomSigmas(gpa, cs) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.InvalidSigmas => return error.InvalidDitShape,
                }
            else switch (cfg.schedule_mode) {
                .turbo => try schedule_mod.computeQwen21TurboSigmas(gpa, cfg.steps),
                .base => try schedule_mod.computeQwen21BaseSigmas(gpa, cfg.steps, h_lat, w_lat),
                .legacy_shift => try schedule_mod.computeFlowMatchSigmas(gpa, cfg.steps, cfg.shift),
            };
            defer gpa.free(full_sigmas);
            const use_img2img = base_latent != null and cfg.denoise < 1.0;
            const denoise_owned: ?[]f32 = if (use_img2img and (cfg.schedule_mode != .legacy_shift or cfg.custom_sigmas != null))
                try schedule_mod.buildDenoiseSigmas(gpa, full_sigmas, cfg.denoise)
            else
                null;
            defer if (denoise_owned) |d| gpa.free(d);
            const sigmas: []const f32 = if (denoise_owned) |d|
                d
            else if (use_img2img)
                truncateSigmasForDenoise(full_sigmas, cfg.denoise)
            else
                full_sigmas;
            const active_steps: u32 = @intCast(sigmas.len - 1);
            if (cfg.out_active_steps) |out_s| out_s.* = active_steps;

            const results = try gpa.alloc([]f32, init_noises.len);
            var completed: usize = 0;
            errdefer {
                for (results[0..completed]) |r| gpa.free(r);
                gpa.free(results);
            }

            // Disable TaylorSeer/DiCache on region-limited edits (#172), short schedules (<10 steps, #187), and 2-pass CFG (#187).
            const eff_dicache = if (cfg.region != null or use_cfg) dicache.Config.disabled else cfg.dicache.effectiveForSteps(active_steps);
            const ts_cfg = if (eff_dicache.enabled or cfg.region != null or use_cfg) taylorseer.Config.disabled else cfg.taylorseer.effectiveForSteps(active_steps);
            const v_forecast: []f32 = if ((ts_cfg.enabled and ts_cfg.stride > 1) or eff_dicache.enabled)
                try gpa.alloc(f32, n_lat)
            else
                &.{};
            defer if (v_forecast.len > 0) gpa.free(v_forecast);

            const target_rope = scratch.rope_cs + @as(u64, plan.prefix_len) * 128 * @sizeOf(f32);

            for (init_noises, 0..) |init_noise_nhwc, seed_idx| {
                try events.checkCancel(cfg.cancel_flag);
                const x = try gpa.alloc(f32, n_lat);
                errdefer gpa.free(x);
                if (use_img2img) {
                    blendFlowMatchLatent(x, init_noise_nhwc, base_latent.?, sigmas[0]);
                } else {
                    @memcpy(x, init_noise_nhwc);
                }

                var fc = try taylorseer.Forecaster.init(gpa, n_lat, ts_cfg);
                defer fc.deinit(gpa);
                var dc = try dicache.Controller.init(gpa, n_lat, eff_dicache);
                defer dc.deinit(gpa);
                const probe_idx: u32 = dc.cfg.probeLayerIndex(num_layers);

                for (0..active_steps) |step| {
                    try events.checkCancel(cfg.cancel_flag);
                    const step_u32: u32 = @intCast(step);
                    const sigma = sigmas[step];
                    const sigma_next = sigmas[step + 1];
                    const dt = sigma_next - sigma;
                    const u = fc.coordFor(step_u32, sigma);

                    if (fc.shouldComputeFull(step_u32, active_steps)) {
                        try self.computeModulation(&scratch, sigma, stream);
                        var skipped_deep = false;
                        const v_pred_opt: ?[]f32 = if (use_cache) blk: {
                            try self.assembleTargetTokens(&scratch, x, img_len, stream);
                            for (0..num_layers) |li| {
                                try self.runBlockCachedTarget(&scratch, li, plan.prefix_len, plan.img_len, target_rope, stream);
                                if (dc.isActive() and li == probe_idx and (dc.shouldRunProbeOnly(step_u32, active_steps) or step_u32 + 1 < active_steps)) {
                                    const n_probe = try dicache.copyProbeSketchFromDevice(scratch.x_dev, img_len, inner_dim, dc.probeBuffer(), stream);
                                    if (dc.evaluateProbe(step_u32, active_steps, dc.probeBuffer()[0..n_probe])) {
                                        skipped_deep = true;
                                        break;
                                    }
                                }
                            }
                            if (skipped_deep) break :blk null;
                            break :blk try self.finishHead(gpa, &scratch, scratch.x_dev, img_len, stream);
                        } else blk: {
                            if (use_cfg) try cuda.memory.copyHtoD(scratch.rope_cs, std.mem.sliceAsBytes(plan.rope_cs));
                            try self.assembleTokens(&scratch, x, h_lat, w_lat, context, n_txt, ref_latents, image_slots, plan.ref_order, false, stream);
                            const target_x = scratch.x_dev + @as(u64, plan.prefix_len) * inner_dim * @sizeOf(f32);
                            for (0..num_layers) |li| {
                                if (use_cfg) try events.checkCancel(cfg.cancel_flag);
                                try self.runBlockUncached(&scratch, li, plan.prefix_len, plan.total_len, plan.segments, stream);
                                if (dc.isActive() and li == probe_idx and (dc.shouldRunProbeOnly(step_u32, active_steps) or step_u32 + 1 < active_steps)) {
                                    const n_probe = try dicache.copyProbeSketchFromDevice(target_x, img_len, inner_dim, dc.probeBuffer(), stream);
                                    if (dc.evaluateProbe(step_u32, active_steps, dc.probeBuffer()[0..n_probe])) {
                                        skipped_deep = true;
                                        break;
                                    }
                                }
                            }
                            if (skipped_deep) break :blk null;
                            const v_cond = try self.finishHead(gpa, &scratch, target_x, img_len, stream);
                            if (!use_cfg) break :blk v_cond;
                            errdefer gpa.free(v_cond);
                            // Second pass (unconditional / negative_prompt) with cooperative cancel checks (#187).
                            try events.checkCancel(cfg.cancel_flag);
                            const uplan = uncond_plan_opt.?;
                            try cuda.memory.copyHtoD(scratch.rope_cs, std.mem.sliceAsBytes(uplan.rope_cs));
                            try self.assembleTokens(&scratch, x, h_lat, w_lat, cfg.uncond_context.?, cfg.uncond_n_txt, ref_latents, cfg.uncond_image_slots, uplan.ref_order, false, stream);
                            const utarget_x = scratch.x_dev + @as(u64, uplan.prefix_len) * inner_dim * @sizeOf(f32);
                            for (0..num_layers) |li| {
                                try events.checkCancel(cfg.cancel_flag);
                                try self.runBlockUncached(&scratch, li, uplan.prefix_len, uplan.total_len, uplan.segments, stream);
                            }
                            try events.checkCancel(cfg.cancel_flag);
                            const v_uncond = try self.finishHead(gpa, &scratch, utarget_x, img_len, stream);
                            defer gpa.free(v_uncond);
                            for (v_cond, v_uncond) |*vc, vu| vc.* = vu + cfg.guidance_scale * (vc.* - vu);
                            break :blk v_cond;
                        };

                        if (v_pred_opt) |v_pred| {
                            defer gpa.free(v_pred);
                            dc.recordFullOutput(v_pred);
                            fc.recordFull(u, v_pred);
                            for (x, v_pred) |*xv, vp| {
                                xv.* += dt * vp;
                            }
                            if (cfg.region) |lbox| {
                                if (base_latent) |bl| {
                                    region_mod.blendOutsideRegion(x, bl, init_noise_nhwc, sigma_next, h_lat, w_lat, latent_channels, .nhwc, lbox);
                                }
                            }
                            if (cfg.observer) |obs| {
                                obs.emitStep(.{
                                    .image = @intCast(seed_idx),
                                    .images = @intCast(init_noises.len),
                                    .step = step_u32 + 1,
                                    .steps = active_steps,
                                    .sigma_next = sigma_next,
                                    .x = x,
                                    .v = v_pred,
                                    .h_lat = h_lat,
                                    .w_lat = w_lat,
                                    .cached = false,
                                });
                            }
                        } else {
                            dc.emitCachedOutput(v_forecast);
                            for (x, v_forecast) |*xv, vp| {
                                xv.* += dt * vp;
                            }
                            if (cfg.observer) |obs| {
                                obs.emitStep(.{
                                    .image = @intCast(seed_idx),
                                    .images = @intCast(init_noises.len),
                                    .step = step_u32 + 1,
                                    .steps = active_steps,
                                    .sigma_next = sigma_next,
                                    .x = x,
                                    .v = v_forecast,
                                    .h_lat = h_lat,
                                    .w_lat = w_lat,
                                    .cached = true,
                                });
                            }
                        }
                    } else {
                        fc.forecast(u, v_forecast);
                        for (x, v_forecast) |*xv, vp| {
                            xv.* += dt * vp;
                        }
                        if (cfg.observer) |obs| {
                            obs.emitStep(.{
                                .image = @intCast(seed_idx),
                                .images = @intCast(init_noises.len),
                                .step = step_u32 + 1,
                                .steps = active_steps,
                                .sigma_next = sigma_next,
                                .x = x,
                                .v = v_forecast,
                                .h_lat = h_lat,
                                .w_lat = w_lat,
                                .cached = true,
                            });
                        }
                    }
                    try events.checkCancel(cfg.cancel_flag);
                }
                if (dc.isActive()) {
                    log.info("QwenImage21 DiCache: {d}/{d} full steps ({d} skipped, last_rel_l1={d:.4})", .{
                        dc.full_steps,
                        active_steps,
                        dc.skipped_steps,
                        dc.last_rel_l1,
                    });
                }
                results[seed_idx] = x;
                completed = seed_idx + 1;
            }
            return results;
        }

        // ---- Internal GPU stage runners ------------------------------------

        fn computeModulation(self: *const Session, sc: *const WorkScratch, timestep: f32, stream: ?cuda.Stream) Error!void {
            // Round t through BF16 (t*1000 -> bf16 -> /1000 -> bf16) matching ComfyUI line 445.
            const t_r = bf16Round(bf16Round(timestep * 1000.0) / 1000.0);
            var sinu: [2 * 256]f32 = undefined;
            fillSinusoid(&sinu[0..256].*, t_r);
            fillSinusoid(&sinu[256..512].*, 0.0);

            try cuda.memory.copyHtoD(sc.small_a, std.mem.sliceAsBytes(&sinu));
            // linear_1 + SiLU -> small_b [2, 4096]
            try launchBf16Gemm(self.fns, sc.small_a, self.w_dev + self.dit.layout.time_l1, sc.small_b, 2, inner_dim, 256, 1, stream);
            // linear_2 + SiLU -> small_a [2, 4096] (`silu(temb)` used by both `modulation.1` and `norm_out.linear`)
            try launchBf16Gemm(self.fns, sc.small_b, self.w_dev + self.dit.layout.time_l2, sc.small_a, 2, inner_dim, inner_dim, 1, stream);
            // modulation.1 -> sc.mod_t / sc.mod_0 ([2, 16384] contiguous)
            try launchBf16Gemm(self.fns, sc.small_a, self.w_dev + self.dit.layout.modulation, sc.mod_t, 2, 4 * inner_dim, inner_dim, 0, stream);
            // norm_out.linear on row 0 (`t`) -> sc.out_scale [4096]
            try launchBf16Gemm(self.fns, sc.small_a, self.w_dev + self.dit.layout.norm_out_linear, sc.out_scale, 1, inner_dim, inner_dim, 0, stream);

            // Apply `tanh` to `gate1` and `gate2` on CPU (only 16384 floats = 64 KiB, < 20 us).
            if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
            var mod_host: [2 * 4 * inner_dim]f32 = undefined;
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&mod_host), sc.mod_t);
            for (0..2) |row| {
                const base = row * 4 * inner_dim;
                for (0..inner_dim) |c| {
                    mod_host[base + inner_dim + c] = std.math.tanh(mod_host[base + inner_dim + c]);
                    mod_host[base + 3 * inner_dim + c] = std.math.tanh(mod_host[base + 3 * inner_dim + c]);
                }
            }
            try cuda.memory.copyHtoD(sc.mod_t, std.mem.sliceAsBytes(&mod_host));
        }

        fn assembleTargetTokens(self: *const Session, sc: *const WorkScratch, x_nhwc: []const f32, img_len: u32, stream: ?cuda.Stream) Error!void {
            try cuda.memory.copyHtoD(sc.q_dev, std.mem.sliceAsBytes(x_nhwc));
            try launchBf16Gemm(self.fns, sc.q_dev, self.w_dev + self.dit.layout.img_in, sc.x_dev, img_len, inner_dim, latent_channels, 0, stream);
        }

        fn assembleTokens(
            self: *const Session,
            sc: *const WorkScratch,
            x_nhwc: ?[]const f32,
            h_lat: u32,
            w_lat: u32,
            context: []const f32,
            n_txt: u32,
            ref_latents: []const RefLatent,
            image_slots: []const u32,
            ref_order: []const usize,
            prefix_only: bool,
            stream: ?cuda.Stream,
        ) Error!void {
            // 1. Project full `context` into `sc.attn_out` (`[n_txt, 4096]`): ZeroCenteredRMSNorm -> in_layer+GELU -> out_layer.
            if (n_txt > 0) {
                try cuda.memory.copyHtoD(sc.q_dev, std.mem.sliceAsBytes(context));
                try cuda.launch(self.fns.dit_zc_rms_norm, .{
                    .grid = .{ .x = n_txt },
                    .block = .{ .x = 256 },
                    .stream = stream,
                }, .{ sc.q_dev, self.w_dev + self.dit.layout.txt_norm, sc.kv_k, inner_dim });
                try launchBf16Gemm(self.fns, sc.kv_k, self.w_dev + self.dit.layout.txt_in_layer, sc.q_dev, n_txt, inner_dim, inner_dim, 2, stream);
                try launchBf16Gemm(self.fns, sc.q_dev, self.w_dev + self.dit.layout.txt_out_layer, sc.attn_out, n_txt, inner_dim, inner_dim, 0, stream);
            }

            // 2. Splice text slices, reference latents (ordered by slot), and (if !prefix_only) target latent into `sc.x_dev`.
            const row_bytes: u64 = inner_dim * @sizeOf(f32);
            var cur_tok: u32 = 0;
            var prev_slot: u32 = 0;
            for (ref_order) |ri| {
                const ref = ref_latents[ri];
                const slot = if (ri < image_slots.len) @min(image_slots[ri], n_txt) else n_txt;
                if (slot > prev_slot) {
                    const n = slot - prev_slot;
                    try cuda.memory.copyDtoDAsync(
                        sc.x_dev + @as(u64, cur_tok) * row_bytes,
                        sc.attn_out + @as(u64, prev_slot) * row_bytes,
                        @as(usize, n) * row_bytes,
                        stream,
                    );
                    cur_tok += n;
                    prev_slot = slot;
                }
                const ref_len = ref.h_lat * ref.w_lat;
                if (ref.data.len != @as(usize, ref_len) * latent_channels) return error.InvalidDitShape;
                try cuda.memory.copyHtoD(sc.q_dev, std.mem.sliceAsBytes(ref.data));
                try launchBf16Gemm(
                    self.fns,
                    sc.q_dev,
                    self.w_dev + self.dit.layout.img_in,
                    sc.x_dev + @as(u64, cur_tok) * row_bytes,
                    ref_len,
                    inner_dim,
                    latent_channels,
                    0,
                    stream,
                );
                cur_tok += ref_len;
            }
            if (n_txt > prev_slot) {
                const n = n_txt - prev_slot;
                try cuda.memory.copyDtoDAsync(
                    sc.x_dev + @as(u64, cur_tok) * row_bytes,
                    sc.attn_out + @as(u64, prev_slot) * row_bytes,
                    @as(usize, n) * row_bytes,
                    stream,
                );
                cur_tok += n;
            }
            if (!prefix_only) {
                const target = x_nhwc orelse return error.InvalidDitShape;
                const img_len = h_lat * w_lat;
                try cuda.memory.copyHtoD(sc.q_dev, std.mem.sliceAsBytes(target));
                try launchBf16Gemm(
                    self.fns,
                    sc.q_dev,
                    self.w_dev + self.dit.layout.img_in,
                    sc.x_dev + @as(u64, cur_tok) * row_bytes,
                    img_len,
                    inner_dim,
                    latent_channels,
                    0,
                    stream,
                );
            }
        }

        fn runBlockPrefix(self: *const Session, sc: *const WorkScratch, layer_idx: usize, prefix_len: u32, prefix_segs: []const Segment, stream: ?cuda.Stream) Error!void {
            const blk = self.dit.layout.blocks[layer_idx];
            const m0 = sc.mod0Ptrs();
            // Modulated norm + ConvRot + Q/K/V (all rows use t = 0 -> prefix_len = prefix_len).
            try self.launchBlockQkv(sc, layer_idx, blk, m0.s1, m0.s1, prefix_len, prefix_len, sc.kv_k, sc.kv_v, sc.rope_cs, stream);

            // Save K and V into this layer's BF16 prefix cache.
            const layer_elems: u32 = prefix_len * inner_dim;
            const layer_bytes: u64 = @as(u64, layer_elems) * @sizeOf(u16);
            const ck_dev = sc.prefix_k_bf16 + @as(u64, layer_idx) * layer_bytes;
            const cv_dev = sc.prefix_v_bf16 + @as(u64, layer_idx) * layer_bytes;
            try launchCastBf16(self.fns, sc.kv_k, ck_dev, layer_elems, true, stream);
            try launchCastBf16(self.fns, sc.kv_v, cv_dev, layer_elems, true, stream);

            // Block-causal attention over prefix segments.
            try self.launchSegmentAttn(sc, prefix_segs, stream);
            // Attention output projection + MLP with t = 0 modulation.
            try self.launchBlockPostAttn(sc, layer_idx, blk, m0.g1, m0.g1, m0.s2, m0.s2, m0.g2, m0.g2, prefix_len, prefix_len, stream);
        }

        fn runBlockCachedTarget(self: *const Session, sc: *const WorkScratch, layer_idx: usize, prefix_len: u32, img_len: u32, target_rope: DevicePtr, stream: ?cuda.Stream) Error!void {
            const blk = self.dit.layout.blocks[layer_idx];
            const mt = sc.modTPtrs();
            const row_bytes: u64 = inner_dim * @sizeOf(f32);
            const k_tgt = sc.kv_k + @as(u64, prefix_len) * row_bytes;
            const v_tgt = sc.kv_v + @as(u64, prefix_len) * row_bytes;

            // Compute target Q -> sc.q_dev, target K -> sc.kv_k[prefix_len..], target V -> sc.kv_v[prefix_len..].
            try self.launchBlockQkv(sc, layer_idx, blk, mt.s1, mt.s1, 0, img_len, k_tgt, v_tgt, target_rope, stream);

            // Restore cached BF16 prefix K/V into sc.kv_k[0..prefix_len], sc.kv_v[0..prefix_len].
            const layer_elems: u32 = prefix_len * inner_dim;
            const layer_bytes: u64 = @as(u64, layer_elems) * @sizeOf(u16);
            const ck_dev = sc.prefix_k_bf16 + @as(u64, layer_idx) * layer_bytes;
            const cv_dev = sc.prefix_v_bf16 + @as(u64, layer_idx) * layer_bytes;
            try launchCastBf16(self.fns, sc.kv_k, ck_dev, layer_elems, false, stream);
            try launchCastBf16(self.fns, sc.kv_v, cv_dev, layer_elems, false, stream);

            // Full non-causal FlashAttention: Q[img_len] attends to K,V[prefix_len + img_len].
            const total_kv = prefix_len + img_len;
            const attn_sc = KernelFns.AttnScratch.init(img_len, total_kv, num_heads);
            try self.fns.launchFlashAttnInt8(
                sc.q_dev,
                sc.kv_k,
                sc.kv_v,
                sc.attn_scratch,
                attn_sc,
                sc.attn_out,
                img_len,
                total_kv,
                num_heads,
                1.0 / @sqrt(@as(f32, head_dim)),
                false,
                0,
                stream,
            );

            try self.launchBlockPostAttn(sc, layer_idx, blk, mt.g1, mt.g1, mt.s2, mt.s2, mt.g2, mt.g2, 0, img_len, stream);
        }

        fn runBlockUncached(self: *const Session, sc: *const WorkScratch, layer_idx: usize, prefix_len: u32, total_len: u32, segs: []const Segment, stream: ?cuda.Stream) Error!void {
            const blk = self.dit.layout.blocks[layer_idx];
            const m0 = sc.mod0Ptrs();
            const mt = sc.modTPtrs();
            try self.launchBlockQkv(sc, layer_idx, blk, m0.s1, mt.s1, prefix_len, total_len, sc.kv_k, sc.kv_v, sc.rope_cs, stream);
            try self.launchSegmentAttn(sc, segs, stream);
            try self.launchBlockPostAttn(sc, layer_idx, blk, m0.g1, mt.g1, m0.s2, mt.s2, m0.g2, mt.g2, prefix_len, total_len, stream);
        }

        fn applyLora(
            self: *const Session,
            sc: *const WorkScratch,
            layer_idx: usize,
            proj: lora_mod.Proj,
            xq: DevicePtr,
            xs: DevicePtr,
            x_f32: DevicePtr,
            g_p: DevicePtr,
            g_t: DevicePtr,
            out: DevicePtr,
            n_rows: u32,
            m_cols: u32,
            k_dim: u32,
            prefix_len: u32,
            epilogue: u32,
            stream: ?cuda.Stream,
        ) cuda.Error!void {
            for (self.loras[0..self.loras_len]) |*dl| {
                try dl.applyProj(
                    self.fns,
                    layer_idx,
                    @backingInt(proj),
                    xq,
                    xs,
                    x_f32,
                    sc.lora_h_dev,
                    sc.lokr_t_dev,
                    g_p,
                    g_t,
                    out,
                    n_rows,
                    m_cols,
                    k_dim,
                    prefix_len,
                    epilogue,
                    stream,
                );
            }
        }

        fn launchBlockQkv(
            self: *const Session,
            sc: *const WorkScratch,
            layer_idx: usize,
            blk: BlockOffsets,
            s1_p: DevicePtr,
            s1_t: DevicePtr,
            prefix_len: u32,
            n_rows: u32,
            k_dst: DevicePtr,
            v_dst: DevicePtr,
            rope_ptr: DevicePtr,
            stream: ?cuda.Stream,
        ) Error!void {
            try cuda.launch(self.fns.dit_mod_ln_convrot, .{
                .grid = .{ .x = n_rows },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ sc.x_dev, s1_p, s1_t, sc.xq_dev, sc.xs_dev, inner_dim, prefix_len });

            const need_qkv_lokr = self.hasLokrOn(layer_idx, .to_q) or self.hasLokrOn(layer_idx, .to_k) or self.hasLokrOn(layer_idx, .to_v);
            if (need_qkv_lokr) {
                try self.fns.launchDequantInvConvrot256(sc.xq_dev, sc.xs_dev, sc.attn_out, n_rows, inner_dim, stream);
            }

            try self.launchGemmI8(sc.xq_dev, sc.xs_dev, blk.to_q, 0, 0, 0, sc.q_dev, n_rows, inner_dim, inner_dim, 0, 0, stream);
            try self.applyLora(sc, layer_idx, .to_q, sc.xq_dev, sc.xs_dev, sc.attn_out, 0, 0, sc.q_dev, n_rows, inner_dim, inner_dim, 0, 0, stream);
            try self.launchGemmI8(sc.xq_dev, sc.xs_dev, blk.to_k, 0, 0, 0, k_dst, n_rows, inner_dim, inner_dim, 0, 0, stream);
            try self.applyLora(sc, layer_idx, .to_k, sc.xq_dev, sc.xs_dev, sc.attn_out, 0, 0, k_dst, n_rows, inner_dim, inner_dim, 0, 0, stream);
            try self.launchGemmI8(sc.xq_dev, sc.xs_dev, blk.to_v, 0, 0, 0, v_dst, n_rows, inner_dim, inner_dim, 0, 0, stream);
            try self.applyLora(sc, layer_idx, .to_v, sc.xq_dev, sc.xs_dev, sc.attn_out, 0, 0, v_dst, n_rows, inner_dim, inner_dim, 0, 0, stream);

            try cuda.launch(self.fns.dit_rms_rope_3d, .{
                .grid = .{ .x = n_rows, .y = num_heads },
                .block = .{ .x = 64 },
                .stream = stream,
            }, .{ sc.q_dev, k_dst, self.w_dev + blk.norm_q, self.w_dev + blk.norm_k, rope_ptr, num_heads });
        }

        fn launchSegmentAttn(self: *const Session, sc: *const WorkScratch, segs: []const Segment, stream: ?cuda.Stream) Error!void {
            const row_bytes: u64 = inner_dim * @sizeOf(f32);
            const attn_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
            for (segs) |seg| {
                const s_q = seg.end - seg.start;
                const s_kv = seg.end;
                const attn_sc = KernelFns.AttnScratch.init(s_q, s_kv, num_heads);
                try self.fns.launchFlashAttnInt8(
                    sc.q_dev + @as(u64, seg.start) * row_bytes,
                    sc.kv_k,
                    sc.kv_v,
                    sc.attn_scratch,
                    attn_sc,
                    sc.attn_out + @as(u64, seg.start) * row_bytes,
                    s_q,
                    s_kv,
                    num_heads,
                    attn_scale,
                    seg.is_causal,
                    seg.start,
                    stream,
                );
            }
        }

        fn launchBlockPostAttn(
            self: *const Session,
            sc: *const WorkScratch,
            layer_idx: usize,
            blk: BlockOffsets,
            g1_p: DevicePtr,
            g1_t: DevicePtr,
            s2_p: DevicePtr,
            s2_t: DevicePtr,
            g2_p: DevicePtr,
            g2_t: DevicePtr,
            prefix_len: u32,
            n_rows: u32,
            stream: ?cuda.Stream,
        ) Error!void {
            // to_out + gated residual into sc.x_dev (in-place!); leaves rotated attn_out in (sc.xq_dev, sc.xs_dev).
            try self.fns.launchConvrotLinear(
                sc.attn_out,
                sc.xq_dev,
                sc.xs_dev,
                self.w_dev + blk.to_out.w_q,
                self.w_dev + blk.to_out.w_s,
                sc.x_dev,
                g1_p,
                g1_t,
                sc.x_dev,
                n_rows,
                inner_dim,
                inner_dim,
                prefix_len,
                1,
                stream,
            );
            try self.applyLora(sc, layer_idx, .to_out, sc.xq_dev, sc.xs_dev, sc.attn_out, g1_p, g1_t, sc.x_dev, n_rows, inner_dim, inner_dim, prefix_len, 1, stream);

            // Modulated norm2 + ConvRot -> gate_up GEMM -> fused SwiGLU+ConvRot -> mlp.out + gated residual!
            try cuda.launch(self.fns.dit_mod_ln_convrot, .{
                .grid = .{ .x = n_rows },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ sc.x_dev, s2_p, s2_t, sc.xq_dev, sc.xs_dev, inner_dim, prefix_len });

            if (self.hasLokrOn(layer_idx, .gate_up)) {
                try self.fns.launchDequantInvConvrot256(sc.xq_dev, sc.xs_dev, sc.q_dev, n_rows, inner_dim, stream);
            }
            try self.launchGemmI8(sc.xq_dev, sc.xs_dev, blk.gate_up, 0, 0, 0, sc.gate_up_dev, n_rows, 2 * mlp_hidden, inner_dim, 0, 0, stream);
            try self.applyLora(sc, layer_idx, .gate_up, sc.xq_dev, sc.xs_dev, sc.q_dev, 0, 0, sc.gate_up_dev, n_rows, 2 * mlp_hidden, inner_dim, 0, 0, stream);

            try cuda.launch(self.fns.dit_swiglu_convrot, .{
                .grid = .{ .x = n_rows },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ sc.gate_up_dev, sc.xq_dev, sc.xs_dev, mlp_hidden });

            if (self.hasLokrOn(layer_idx, .mlp_out)) {
                try self.fns.launchDequantInvConvrot256(sc.xq_dev, sc.xs_dev, sc.gate_up_dev, n_rows, mlp_hidden, stream);
            }
            try self.launchGemmI8(sc.xq_dev, sc.xs_dev, blk.mlp_out, sc.x_dev, g2_p, g2_t, sc.x_dev, n_rows, inner_dim, mlp_hidden, prefix_len, 1, stream);
            try self.applyLora(sc, layer_idx, .mlp_out, sc.xq_dev, sc.xs_dev, sc.gate_up_dev, g2_p, g2_t, sc.x_dev, n_rows, inner_dim, mlp_hidden, prefix_len, 1, stream);
        }

        fn launchGemmI8(
            self: *const Session,
            xq: DevicePtr,
            xs: DevicePtr,
            lin: LinearI8Offsets,
            residual: DevicePtr,
            g_p: DevicePtr,
            g_t: DevicePtr,
            out: DevicePtr,
            n_rows: u32,
            m_cols: u32,
            k_dim: u32,
            prefix_len: u32,
            epilogue: u32,
            stream: ?cuda.Stream,
        ) cuda.Error!void {
            try self.fns.launchConvrotGemmInt8(
                xq,
                xs,
                self.w_dev + lin.w_q,
                self.w_dev + lin.w_s,
                residual,
                g_p,
                g_t,
                out,
                n_rows,
                m_cols,
                k_dim,
                prefix_len,
                epilogue,
                stream,
            );
        }

        fn finishHead(self: *const Session, gpa: Allocator, sc: *const WorkScratch, target_x: DevicePtr, img_len: u32, stream: ?cuda.Stream) Error![]f32 {
            try cuda.launch(self.fns.dit_last_ln, .{
                .grid = .{ .x = img_len },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ target_x, sc.out_scale, sc.attn_out, inner_dim });

            try launchBf16Gemm(self.fns, sc.attn_out, self.w_dev + self.dit.layout.proj_out, sc.q_dev, img_len, latent_channels, inner_dim, 0, stream);

            if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
            const out = try gpa.alloc(f32, @as(usize, img_len) * latent_channels);
            errdefer gpa.free(out);
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), sc.q_dev);
            return out;
        }
    };
};

// ============================================================================
// GPU Scratch Arena & Launch Helpers
// ============================================================================

const ModPtrs = struct {
    s1: DevicePtr,
    g1: DevicePtr,
    s2: DevicePtr,
    g2: DevicePtr,
};

const WorkScratch = struct {
    arena: DevicePtr,
    x_dev: DevicePtr,
    q_dev: DevicePtr,
    kv_k: DevicePtr,
    kv_v: DevicePtr,
    attn_out: DevicePtr,
    gate_up_dev: DevicePtr,
    xq_dev: DevicePtr,
    xs_dev: DevicePtr,
    attn_scratch: DevicePtr,
    rope_cs: DevicePtr,
    mod_t: DevicePtr,
    mod_0: DevicePtr,
    out_scale: DevicePtr,
    small_a: DevicePtr,
    small_b: DevicePtr,
    prefix_k_bf16: DevicePtr,
    prefix_v_bf16: DevicePtr,
    lora_h_dev: DevicePtr,
    lokr_t_dev: DevicePtr,

    const Layout = struct {
        o_x: u64,
        o_q: u64,
        o_kk: u64,
        o_kv: u64,
        o_ao: u64,
        o_gu: u64,
        o_xq: u64,
        o_xs: u64,
        o_as: u64,
        o_rp: u64,
        o_mt: u64,
        o_m0: u64,
        o_os: u64,
        o_sa: u64,
        o_sb: u64,
        o_pk: u64,
        o_pv: u64,
        o_lh: u64,
        o_lt: u64,
        total_bytes: u64,
    };

    fn computeLayout(n_work: u32, total_len: u32, cache_prefix_len: u32, adapter_est: lora_mod.VramEstimate) Layout {
        const nw: u64 = n_work;
        const nt: u64 = total_len;
        const ncp: u64 = cache_prefix_len;
        const attn_sc = KernelFns.AttnScratch.init(n_work, total_len, num_heads);

        var cur: u64 = 0;
        const o_x = bump(&cur, nw * inner_dim * @sizeOf(f32));
        const o_q = bump(&cur, nw * inner_dim * @sizeOf(f32));
        const o_kk = bump(&cur, nt * inner_dim * @sizeOf(f32));
        const o_kv = bump(&cur, nt * inner_dim * @sizeOf(f32));
        const o_ao = bump(&cur, nw * inner_dim * @sizeOf(f32));
        const o_gu = bump(&cur, nw * (2 * mlp_hidden) * @sizeOf(f32));
        const o_xq = bump(&cur, nw * mlp_hidden);
        const o_xs = bump(&cur, nw * @sizeOf(f32));
        const o_as = bump(&cur, attn_sc.total_bytes);
        const o_rp = bump(&cur, nt * 128 * @sizeOf(f32));
        // Keep mod_t and mod_0 contiguous (2 * 4 * inner_dim) so one GEMM computes both!
        const o_mt = bump(&cur, 2 * 4 * inner_dim * @sizeOf(f32));
        const o_m0 = o_mt + 4 * inner_dim * @sizeOf(f32);
        const o_os = bump(&cur, inner_dim * @sizeOf(f32));
        const o_sa = bump(&cur, 2 * inner_dim * @sizeOf(f32));
        const o_sb = bump(&cur, 2 * inner_dim * @sizeOf(f32));
        const pkv_bytes = @as(u64, num_layers) * ncp * inner_dim * @sizeOf(u16);
        const o_pk = bump(&cur, pkv_bytes);
        const o_pv = bump(&cur, pkv_bytes);
        const o_lh = bump(&cur, adapter_est.hScratchBytes(n_work));
        const o_lt = bump(&cur, adapter_est.tScratchBytes(n_work));
        return .{
            .o_x = o_x,
            .o_q = o_q,
            .o_kk = o_kk,
            .o_kv = o_kv,
            .o_ao = o_ao,
            .o_gu = o_gu,
            .o_xq = o_xq,
            .o_xs = o_xs,
            .o_as = o_as,
            .o_rp = o_rp,
            .o_mt = o_mt,
            .o_m0 = o_m0,
            .o_os = o_os,
            .o_sa = o_sa,
            .o_sb = o_sb,
            .o_pk = o_pk,
            .o_pv = o_pv,
            .o_lh = o_lh,
            .o_lt = o_lt,
            .total_bytes = cur,
        };
    }

    fn alloc(vram_ceiling: u64, n_work: u32, total_len: u32, cache_prefix_len: u32, adapter_est: lora_mod.VramEstimate) Error!WorkScratch {
        const lay = computeLayout(n_work, total_len, cache_prefix_len, adapter_est);
        try cuda.transfer.checkVramCeiling(vram_ceiling, lay.total_bytes);
        const arena = try cuda.memory.alloc(lay.total_bytes);
        return .{
            .arena = arena,
            .x_dev = arena + lay.o_x,
            .q_dev = arena + lay.o_q,
            .kv_k = arena + lay.o_kk,
            .kv_v = arena + lay.o_kv,
            .attn_out = arena + lay.o_ao,
            .gate_up_dev = arena + lay.o_gu,
            .xq_dev = arena + lay.o_xq,
            .xs_dev = arena + lay.o_xs,
            .attn_scratch = arena + lay.o_as,
            .rope_cs = arena + lay.o_rp,
            .mod_t = arena + lay.o_mt,
            .mod_0 = arena + lay.o_m0,
            .out_scale = arena + lay.o_os,
            .small_a = arena + lay.o_sa,
            .small_b = arena + lay.o_sb,
            .prefix_k_bf16 = arena + lay.o_pk,
            .prefix_v_bf16 = arena + lay.o_pv,
            .lora_h_dev = arena + lay.o_lh,
            .lokr_t_dev = arena + lay.o_lt,
        };
    }

    fn deinit(self: *WorkScratch) void {
        cuda.memory.free(self.arena) catch |err| log.warn("dit scratch free failed: {t}", .{err});
        self.* = undefined;
    }

    fn modTPtrs(self: *const WorkScratch) ModPtrs {
        const stride: u64 = inner_dim * @sizeOf(f32);
        return .{ .s1 = self.mod_t, .g1 = self.mod_t + stride, .s2 = self.mod_t + 2 * stride, .g2 = self.mod_t + 3 * stride };
    }

    fn mod0Ptrs(self: *const WorkScratch) ModPtrs {
        const stride: u64 = inner_dim * @sizeOf(f32);
        return .{ .s1 = self.mod_0, .g1 = self.mod_0 + stride, .s2 = self.mod_0 + 2 * stride, .g2 = self.mod_0 + 3 * stride };
    }

    fn bump(cur: *u64, bytes: u64) u64 {
        const off = cur.*;
        cur.* = alignUp(off + @max(bytes, 256), 256);
        return off;
    }
};

fn launchBf16Gemm(fns: *const KernelFns, x: DevicePtr, w: DevicePtr, out: DevicePtr, n: u32, m: u32, k: u32, act: u32, stream: ?cuda.Stream) cuda.Error!void {
    try fns.launchBf16Gemm(x, w, out, n, m, k, act, stream);
}

fn launchCastBf16(fns: *const KernelFns, f32_ptr: DevicePtr, bf16_ptr: DevicePtr, n_elems: u32, to_bf16: bool, stream: ?cuda.Stream) cuda.Error!void {
    try cuda.launch(fns.dit_cast_bf16, .{
        .grid = .{ .x = (n_elems + 255) / 256 },
        .block = .{ .x = 256 },
        .stream = stream,
    }, .{ f32_ptr, bf16_ptr, n_elems, @as(u32, if (to_bf16) 1 else 0) });
}

// ============================================================================
// Sequence / 3D RoPE / Timestep / FlowMatch Helpers
// ============================================================================

/// Compute ComfyUI-compatible `ModelSamplingFlux` FlowMatch sigma schedule (`#177`).
pub const computeFlowMatchSigmas = schedule_mod.computeFlowMatchSigmas;

/// Truncate a descending sigma schedule (`len = steps + 1`, ending in `0.0`) for low-denoise
/// `img2img` refinement (`denoise` in `[0.05, 1.0]`, `#112`).
/// Returns the tail slice `sigmas[steps - n_run ..]` with `n_run = clamp(round(steps * denoise), 1, steps)`.
pub fn truncateSigmasForDenoise(sigmas: []const f32, denoise: f32) []const f32 {
    if (sigmas.len <= 2 or denoise >= 1.0) return sigmas;
    const total_steps: usize = sigmas.len - 1;
    const clamped = std.math.clamp(denoise, 0.05, 1.0);
    const raw_run: usize = @intFromFloat(@round(@as(f64, @floatFromInt(total_steps)) * @as(f64, clamped)));
    const n_run: usize = std.math.clamp(raw_run, 1, total_steps);
    return sigmas[total_steps - n_run ..];
}

/// Flow-matching forward noising for `img2img`: `x_t = sigma_start * noise + (1 - sigma_start) * z_base` (`#112`).
pub fn blendFlowMatchLatent(x_out: []f32, noise: []const f32, z_base: []const f32, sigma_start: f32) void {
    std.debug.assert(x_out.len == noise.len and x_out.len == z_base.len);
    const one_minus_s: f32 = 1.0 - sigma_start;
    for (x_out, noise, z_base) |*dst, n, z| {
        dst.* = sigma_start * n + one_minus_s * z;
    }
}

fn buildSequencePlan(
    gpa: Allocator,
    h_tgt: u32,
    w_tgt: u32,
    n_txt: u32,
    ref_latents: []const RefLatent,
    image_slots: []const u32,
) error{OutOfMemory}!SequencePlan {
    var segs: std.ArrayList(Segment) = .empty;
    errdefer segs.deinit(gpa);
    var ids_list: std.ArrayList([3]f64) = .empty;
    defer ids_list.deinit(gpa);

    // Order reference splices by `(slot, ref_idx)` so out-of-order inline tags
    // (e.g. `<image2>` appearing before `<image1>`) splice cleanly in text order.
    const ref_order = try gpa.alloc(usize, ref_latents.len);
    errdefer gpa.free(ref_order);
    for (ref_order, 0..) |*dst, ri| dst.* = ri;
    const SortCtx = struct {
        slots: []const u32,
        n_txt: u32,
        fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            const sa = if (a < ctx.slots.len) @min(ctx.slots[a], ctx.n_txt) else ctx.n_txt;
            const sb = if (b < ctx.slots.len) @min(ctx.slots[b], ctx.n_txt) else ctx.n_txt;
            return if (sa != sb) sa < sb else a < b;
        }
    };
    std.mem.sort(usize, ref_order, SortCtx{ .slots = image_slots, .n_txt = n_txt }, SortCtx.lessThan);

    var pos: u32 = 0;
    var length: u32 = 0;
    var prev_slot: u32 = 0;

    for (ref_order) |ri| {
        const ref = ref_latents[ri];
        const slot = if (ri < image_slots.len) @min(image_slots[ri], n_txt) else n_txt;
        if (slot > prev_slot) {
            const n = slot - prev_slot;
            for (0..n) |i| {
                const p: f64 = @floatFromInt(pos + @as(u32, @intCast(i)));
                try ids_list.append(gpa, .{ p, p, p });
            }
            try segs.append(gpa, .{ .start = length, .end = length + n, .is_causal = true });
            pos += n;
            length += n;
            prev_slot = slot;
        }
        try appendImageIds(gpa, &ids_list, pos, ref.h_lat, ref.w_lat, h_tgt, w_tgt);
        const rlen = ref.h_lat * ref.w_lat;
        try segs.append(gpa, .{ .start = length, .end = length + rlen, .is_causal = false });
        pos += @max(ref.h_lat, ref.w_lat);
        length += rlen;
    }

    if (n_txt > prev_slot) {
        const n = n_txt - prev_slot;
        for (0..n) |i| {
            const p: f64 = @floatFromInt(pos + @as(u32, @intCast(i)));
            try ids_list.append(gpa, .{ p, p, p });
        }
        try segs.append(gpa, .{ .start = length, .end = length + n, .is_causal = true });
        pos += n;
        length += n;
    }

    const prefix_len = length;
    const img_len = h_tgt * w_tgt;
    try appendImageIds(gpa, &ids_list, pos, h_tgt, w_tgt, h_tgt, w_tgt);
    try segs.append(gpa, .{ .start = length, .end = length + img_len, .is_causal = false });
    length += img_len;

    // Precompute 3D RoPE cos/sin table (`axes = (16, 56, 56)`, `theta = 10000`).
    const rope_cs = try gpa.alloc(f32, @as(usize, length) * 128);
    errdefer gpa.free(rope_cs);

    const axes_dims = [3]u32{ 16, 56, 56 };
    const log_theta: f64 = @log(@as(f64, 10000.0));
    var omegas: [64]f64 = undefined;
    var pair_axis: [64]u8 = undefined;
    var p_idx: usize = 0;
    for (axes_dims, 0..) |adim, ax| {
        const half = adim / 2;
        for (0..half) |j| {
            const exp_val = -log_theta * (@as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(adim)));
            omegas[p_idx] = @exp(exp_val);
            pair_axis[p_idx] = @intCast(ax);
            p_idx += 1;
        }
    }

    for (ids_list.items, 0..) |id3, tok| {
        const base = tok * 128;
        for (0..64) |p| {
            const ang = id3[pair_axis[p]] * omegas[p];
            rope_cs[base + p * 2 + 0] = @floatCast(@cos(ang));
            rope_cs[base + p * 2 + 1] = @floatCast(@sin(ang));
        }
    }

    return .{
        .prefix_len = prefix_len,
        .img_len = img_len,
        .total_len = length,
        .segments = try segs.toOwnedSlice(gpa),
        .rope_cs = rope_cs,
        .ref_order = ref_order,
    };
}

fn appendImageIds(gpa: Allocator, list: *std.ArrayList([3]f64), pos: u32, h: u32, w: u32, h_tgt: u32, w_tgt: u32) error{OutOfMemory}!void {
    const p_f: f64 = @floatFromInt(pos);
    const h_center: f64 = @floatFromInt(h - h / 2);
    const w_center: f64 = @floatFromInt(w - w / 2);
    const h_par: f64 = 0.5 * (@as(f64, @floatFromInt(h % 2)) - @as(f64, @floatFromInt(h_tgt % 2)));
    const w_par: f64 = 0.5 * (@as(f64, @floatFromInt(w % 2)) - @as(f64, @floatFromInt(w_tgt % 2)));
    for (0..h) |r| {
        const id1 = @as(f64, @floatFromInt(r)) - h_center + h_par;
        for (0..w) |c| {
            const id2 = @as(f64, @floatFromInt(c)) - w_center + w_par;
            try list.append(gpa, .{ p_f, id1, id2 });
        }
    }
}

fn fillSinusoid(out: *[256]f32, t: f32) void {
    const t_scaled: f64 = @as(f64, t) * 1000.0;
    const log_max: f64 = @log(@as(f64, 10000.0));
    for (0..128) |i| {
        const freq = @exp(-log_max * @as(f64, @floatFromInt(i)) / 128.0);
        const arg = t_scaled * freq;
        out[i] = bf16Round(@floatCast(@cos(arg)));
        out[128 + i] = bf16Round(@floatCast(@sin(arg)));
    }
}

// ============================================================================
// Weight Layout & Direct Safetensors -> VRAM Uploader (0 MiB pinned RAM at rest)
// ============================================================================

fn mapSpanErr(err: root.SpanLayoutError) Error {
    return switch (err) {
        error.ShapeMismatch, error.NameTooLong => error.InvalidDitShape,
        else => |e| e,
    };
}

fn buildWeightLayout(gpa: Allocator, sf: *const SafetensorsFile) Error!WeightLayout {
    var b: root.SpanLayoutBuilder = .{ .sf = sf, .gpa = gpa };
    errdefer b.deinit();

    const img_in = b.addRaw("img_in.weight", .bf16, inner_dim * latent_channels * 2) catch |err| return mapSpanErr(err);
    const txt_norm = b.addRaw("txt_in.text_norm.weight", .bf16, inner_dim * 2) catch |err| return mapSpanErr(err);
    const txt_in_layer = b.addRaw("txt_in.in_layer.weight", .bf16, inner_dim * inner_dim * 2) catch |err| return mapSpanErr(err);
    const txt_out_layer = b.addRaw("txt_in.out_layer.weight", .bf16, inner_dim * inner_dim * 2) catch |err| return mapSpanErr(err);
    const time_l1 = b.addRaw("time_text_embed.timestep_embedder.linear_1.weight", .bf16, inner_dim * 256 * 2) catch |err| return mapSpanErr(err);
    const time_l2 = b.addRaw("time_text_embed.timestep_embedder.linear_2.weight", .bf16, inner_dim * inner_dim * 2) catch |err| return mapSpanErr(err);
    const modulation = b.addRaw("modulation.1.weight", .bf16, 4 * inner_dim * inner_dim * 2) catch |err| return mapSpanErr(err);
    const norm_out_linear = b.addRaw("norm_out.linear.weight", .bf16, inner_dim * inner_dim * 2) catch |err| return mapSpanErr(err);
    const proj_out = b.addRaw("proj_out.weight", .bf16, latent_channels * inner_dim * 2) catch |err| return mapSpanErr(err);

    var blocks: [num_layers]BlockOffsets = undefined;
    var pbuf: [128]u8 = undefined;
    for (0..num_layers) |li| {
        const nq_n = std.mem.print(&pbuf, "transformer_blocks.{d}.attn.norm_q.weight", .{li}) catch return error.InvalidDitShape;
        const norm_q = b.addRaw(nq_n, .bf16, head_dim * 2) catch |err| return mapSpanErr(err);
        const nk_n = std.mem.print(&pbuf, "transformer_blocks.{d}.attn.norm_k.weight", .{li}) catch return error.InvalidDitShape;
        const norm_k = b.addRaw(nk_n, .bf16, head_dim * 2) catch |err| return mapSpanErr(err);

        const to_q = b.addLinearI8Checked(std.mem.print(&pbuf, "transformer_blocks.{d}.attn.to_q", .{li}) catch return error.InvalidDitShape, inner_dim, inner_dim) catch |err| return mapSpanErr(err);
        const to_k = b.addLinearI8Checked(std.mem.print(&pbuf, "transformer_blocks.{d}.attn.to_k", .{li}) catch return error.InvalidDitShape, inner_dim, inner_dim) catch |err| return mapSpanErr(err);
        const to_v = b.addLinearI8Checked(std.mem.print(&pbuf, "transformer_blocks.{d}.attn.to_v", .{li}) catch return error.InvalidDitShape, inner_dim, inner_dim) catch |err| return mapSpanErr(err);
        const to_out = b.addLinearI8Checked(std.mem.print(&pbuf, "transformer_blocks.{d}.attn.to_out.0", .{li}) catch return error.InvalidDitShape, inner_dim, inner_dim) catch |err| return mapSpanErr(err);
        const gate_up = b.addLinearI8Checked(std.mem.print(&pbuf, "transformer_blocks.{d}.img_mlp.gate_up", .{li}) catch return error.InvalidDitShape, 2 * mlp_hidden, inner_dim) catch |err| return mapSpanErr(err);
        const mlp_out = b.addLinearI8Checked(std.mem.print(&pbuf, "transformer_blocks.{d}.img_mlp.out", .{li}) catch return error.InvalidDitShape, inner_dim, mlp_hidden) catch |err| return mapSpanErr(err);

        blocks[li] = .{
            .norm_q = norm_q,
            .norm_k = norm_k,
            .to_q = to_q,
            .to_k = to_k,
            .to_v = to_v,
            .to_out = to_out,
            .gate_up = gate_up,
            .mlp_out = mlp_out,
        };
    }

    return .{
        .img_in = img_in,
        .txt_norm = txt_norm,
        .txt_in_layer = txt_in_layer,
        .txt_out_layer = txt_out_layer,
        .time_l1 = time_l1,
        .time_l2 = time_l2,
        .modulation = modulation,
        .norm_out_linear = norm_out_linear,
        .proj_out = proj_out,
        .blocks = blocks,
        .total_bytes = b.cur,
        .ops = try b.toOwnedSlice(),
    };
}
