//! Serving adapter wrapping `NemoChonkEngine` for `neutrino-serve` (`#121` Scope #4).
//!
//! Provides:
//! - Exact single-session multi-turn KV + GDP + MTP prefix cache reuse
//! - Streaming lossless `MTP-1..3` speculative decode (0-copy GPU argmax when greedy,
//!   exact position-keyed rejection sampling when `temperature > 0`)
//! - Live VRAM breakdown (`dense_mib`, `kv_dsa_mib`, `hot_slabs_mib`, `cold_mmap_mib`, `hot_hit_pct`)
//! - Dynamic hot-expert slab shrink/grow for `VramArbiter` compatibility (`<= 22 GiB` peak)

const std = @import("std");
const log = std.log.scoped(.nemochonk_serve);
const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const mtp_mod = @import("mtp.zig");
const prefill_mod = @import("prefill.zig");
const dsa_mod = @import("dsa_indexer.zig");
const expert_cache_mod = @import("expert_cache.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const NemoChonkEngine = engine_mod.NemoChonkEngine;

const dim = engine_mod.dim;
const vocab_size = engine_mod.vocab_size;
const max_batch = engine_mod.max_batch;
const num_experts = engine_mod.num_experts;
const num_moe_blocks = engine_mod.num_moe_blocks;
const num_total_moe_slots = engine_mod.num_total_moe_slots;
const slab_total_bytes = engine_mod.slab_total_bytes;
const gdp_conv_bytes: usize = engine_mod.num_gdp_blocks * 16896 * 3 * 4;
const gdp_ssm_bytes: usize = engine_mod.num_gdp_blocks * 24 * 64 * 128 * 4;

/// Errors returned by `ServeAdapter`.
pub const Error = error{
    EmptyPrompt,
    ContextExceeded,
    CallbackFailed,
} || engine_mod.Error;

/// Live VRAM and host-mmap breakdown for NemoChonk-Nano-95B-A7B.
pub const VramBreakdown = struct {
    dense_mib: u64 = 0,
    kv_dsa_mib: u64 = 0,
    hot_slabs_mib: u64 = 0,
    cold_mmap_mib: u64 = 0,
    hot_hit_pct: f64 = 0.0,
    hot_slabs: u32 = 0,
    total_experts: u32 = num_moe_blocks * num_experts,
};

/// Flow-control signal returned by `TokenSink.onTokenFn`.
pub const TokenAction = enum {
    cont,
    stop,
};

/// Callback invoked immediately for every accepted/generated token ID.
pub const TokenSink = struct {
    ctx: *anyopaque,
    onTokenFn: *const fn (ctx: *anyopaque, tid: u32) Error!TokenAction,

    /// Delivers one accepted token ID to the caller.
    pub fn onToken(self: TokenSink, tid: u32) Error!TokenAction {
        return self.onTokenFn(self.ctx, tid);
    }
};

/// Pluggable host-side token sampler invoked when `temperature > 0`.
pub const SampleHook = struct {
    ctx: *anyopaque,
    sampleFn: *const fn (ctx: *anyopaque, logits: []const f32, pos: usize) u32,

    /// Draws one token ID from `logits` at sequence position `pos`.
    pub fn sample(self: SampleHook, logits: []const f32, pos: usize) u32 {
        return self.sampleFn(self.ctx, logits, pos);
    }
};

/// Parameters for one `ServeAdapter.generate` call.
pub const GenerateRequest = struct {
    max_tokens: u32 = 4096,
    eos_id: u32 = 2,
    is_greedy: bool = true,
    sampler: ?SampleHook = null,
    /// Optional projected Pixtral visual embeddings `[N_img][3072]` F32 (`#128`).
    vision_embeds: ?[]const [dim]f32 = null,
    /// Placeholder token ID replaced by `vision_embeds` (`10` = `[IMG]` in Tekken v15).
    image_token_id: u32 = 10,
    /// Optional cooperative cancellation flag polled between prefill chunks & decode steps (`POST /v1/cancel`).
    cancel_flag: ?*const std.atomic.Value(bool) = null,
};

/// Telemetry returned by `ServeAdapter.generate`.
pub const GenerateResult = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    ttft_ms: f64 = 0.0,
    prompt_per_second: f64 = 0.0,
    decode_ms: f64 = 0.0,
    tok_per_sec: f64 = 0.0,
    mtp_drafted: u32 = 0,
    mtp_accepted: u32 = 0,
    hit_length: bool = false,
};

/// Stateful serving adapter over `NemoChonkEngine` with prefix KV reuse,
/// streaming MTP-1..3 (greedy + lossless speculative sampling), and dynamic
/// `VramArbiter` hot-slab shrink/grow.
pub const ServeAdapter = struct {
    gpa: Allocator,
    io: std.Io,
    eng: NemoChonkEngine,
    mtp_depth: u32,
    prefill_chunk: u32,
    max_hot_slabs: u32,
    cached_tokens: std.ArrayList(u32) = .empty,
    last_target_h: [dim]f32 = @splat(0.0),
    has_last_target_h: bool = false,
    /// Host-RAM GDP checkpoint (`30.2 MiB`, `0 MiB` VRAM) saved right after prefilling
    /// each prompt so multi-turn follow-ups always hit the exact prompt prefix even when
    /// clients strip `reasoning_content` or re-tokenize assistant output.
    prompt_ckpt_tokens: std.ArrayList(u32) = .empty,
    prompt_ckpt_conv: ?[]u8 = null,
    prompt_ckpt_ssm: ?[]u8 = null,
    prompt_ckpt_target_h: [dim]f32 = @splat(0.0),
    has_prompt_ckpt: bool = false,
    /// Content hashes of visual embeddings baked into `cached_tokens` / `prompt_ckpt_tokens`
    /// so distinct images with identical `[IMG]` token counts never falsely collide in prefix cache.
    cached_vision_hash: u64 = 0,
    ckpt_vision_hash: u64 = 0,
    /// Lazily allocated `[max_batch * vocab_size]f32` staging buffer for `temp > 0` sampling.
    host_logits: ?[]f32 = null,
    /// Cumulative MTP-verify + single-step hot/cold counters (includes `stepBatch`!).
    cum_hot: u64 = 0,
    cum_cold: u64 = 0,

    /// Loads `NemoChonkEngine` and prepares serving state.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        model_dir: []const u8,
        cfg: engine_mod.Config,
        mtp_depth: u32,
        prefill_chunk: u32,
    ) engine_mod.Error!ServeAdapter {
        var eng = try NemoChonkEngine.init(gpa, io, model_dir, cfg);
        errdefer eng.deinit();

        const eff_chunk: u32 = if (prefill_chunk == 0)
            prefill_mod.default_chunk_size
        else
            @min(prefill_chunk, prefill_mod.max_supported_chunk);

        return .{
            .gpa = gpa,
            .io = io,
            .eng = eng,
            .mtp_depth = @min(mtp_depth, 3),
            .prefill_chunk = eff_chunk,
            .max_hot_slabs = eng.num_slabs,
        };
    }

    /// Releases all GPU buffers, host staging buffers, and mmap'd shards.
    pub fn deinit(self: *ServeAdapter) void {
        if (self.host_logits) |hl| {
            self.gpa.free(hl);
            self.host_logits = null;
        }
        if (self.prompt_ckpt_conv) |b| {
            self.gpa.free(b);
            self.prompt_ckpt_conv = null;
        }
        if (self.prompt_ckpt_ssm) |b| {
            self.gpa.free(b);
            self.prompt_ckpt_ssm = null;
        }
        self.prompt_ckpt_tokens.deinit(self.gpa);
        self.cached_tokens.deinit(self.gpa);
        self.eng.deinit();
        self.* = undefined;
    }

    /// Returns the number of tokens currently resident in the live KV/GDP prefix cache.
    pub fn cachedTokenCount(self: *const ServeAdapter) usize {
        return self.cached_tokens.items.len;
    }

    /// Returns current hot-expert slab VRAM footprint in MiB.
    pub fn currentHotSlabsMib(self: *const ServeAdapter) u64 {
        return (@as(u64, self.eng.num_slabs) * slab_total_bytes) >> 20;
    }

    /// Returns maximum hot-expert slab VRAM footprint configured at startup in MiB.
    pub fn maxHotSlabsMib(self: *const ServeAdapter) u64 {
        return (@as(u64, self.max_hot_slabs) * slab_total_bytes) >> 20;
    }

    /// Returns cumulative hot-expert cache hit ratio in `[0.0, 1.0]`.
    pub fn hotHitRate(self: *const ServeAdapter) f64 {
        const hot = self.cum_hot + self.eng.total_hot;
        const cold = self.cum_cold + self.eng.total_cold;
        const tot = hot + cold;
        if (tot == 0) return if (self.eng.num_slabs > 0) 1.0 else 0.0;
        return @as(f64, @floatFromInt(hot)) / @as(f64, @floatFromInt(tot));
    }

    /// Returns the exact live VRAM + cold-mmap breakdown for telemetry endpoints.
    pub fn vramBreakdown(self: *const ServeAdapter) VramBreakdown {
        const dense_bytes: u64 = @intCast(self.eng.ckpt.gpu_q8_bytes + self.eng.ckpt.gpu_f32_bytes);
        const kv_bytes: u64 = @intCast(dsa_mod.totalKvCacheBytesForMode(self.eng.cfg.max_ctx, self.eng.kv_mode));
        const dsa_bytes: u64 = @intCast(dsa_mod.totalStateBytes(self.eng.cfg.max_ctx));
        const gdp_bytes: u64 = @intCast(
            (engine_mod.num_gdp_blocks * 16896 * 3 * 4 + engine_mod.num_gdp_blocks * 24 * 64 * 128 * 4) * (1 + max_batch),
        );
        const hot_bytes: u64 = @as(u64, self.eng.cache.policy.total_slabs) * slab_total_bytes;
        const total_expert_bytes: u64 = @as(u64, num_total_moe_slots) * @as(u64, num_experts) * slab_total_bytes;
        const embed_bytes: u64 = @intCast(self.eng.ckpt.tok_embeddings_bf16.len);
        const cold_bytes: u64 = (total_expert_bytes -| hot_bytes) + embed_bytes;

        return .{
            .dense_mib = dense_bytes >> 20,
            .kv_dsa_mib = (kv_bytes + dsa_bytes + gdp_bytes) >> 20,
            .hot_slabs_mib = hot_bytes >> 20,
            .cold_mmap_mib = cold_bytes >> 20,
            .hot_hit_pct = self.hotHitRate() * 100.0,
            .hot_slabs = self.eng.num_slabs,
            .total_experts = num_moe_blocks * num_experts,
        };
    }

    /// Dynamically shrinks or regrows the GPU hot-expert slab pool to `target_mib`
    /// for `VramArbiter` compatibility when auxiliary engines (STT/TTS/ImageGen/Jev)
    /// request VRAM headroom. Safe to call between tokens/requests under `engine_mu`.
    pub fn resizeHotSlabs(self: *ServeAdapter, target_mib: u64) cuda.Error!void {
        const target_bytes = target_mib << 20;
        const want_slabs_raw: u64 = target_bytes / slab_total_bytes;
        const target_slabs: u32 = @intCast(@min(want_slabs_raw, @as(u64, self.max_hot_slabs)));
        if (target_slabs == self.eng.num_slabs) return;

        try self.eng.stream.synchronize();
        try self.eng.cache.copy_stream.synchronize();

        // Release lazy prefill workspace when shrinking so aux engines reclaim maximum VRAM.
        if (target_slabs < self.eng.num_slabs) {
            if (self.eng.prefill_ws) |ws| {
                ws.deinit(self.eng.gpa);
                self.eng.prefill_ws = null;
            }
        }

        const want_mib: u32 = @intCast((@as(u64, target_slabs) * slab_total_bytes) >> 20);
        self.eng.cache.deinit();
        self.eng.slab_pool = 0;
        self.eng.num_slabs = 0;

        self.eng.cache = expert_cache_mod.ExpertCache.init(
            self.eng.gpa,
            want_mib,
            self.eng.cfg.vram_ceiling_bytes,
            self.eng.cfg.mtp_pin_slabs,
        ) catch |err| switch (err) {
            error.OutOfMemory => return cuda.Error.OutOfMemory,
            else => |e| return e,
        };
        self.eng.slab_pool = self.eng.cache.slab_pool;
        self.eng.num_slabs = self.eng.cache.policy.num_cache_slabs;
        log.info("VramArbiter resized NemoChonk hot slabs to {d} slabs ({d} MiB)", .{
            self.eng.num_slabs,
            (@as(u64, self.eng.num_slabs) * slab_total_bytes) >> 20,
        });
    }

    fn ensureHostLogits(self: *ServeAdapter) Error![]f32 {
        if (self.host_logits) |hl| return hl;
        const hl = try self.gpa.alloc(f32, max_batch * vocab_size);
        self.host_logits = hl;
        return hl;
    }

    fn saveTargetH(self: *ServeAdapter, slot_idx: usize) cuda.Error!void {
        const src: DevicePtr = self.eng.d_target_h + slot_idx * dim * 4;
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&self.last_target_h), src);
        self.has_last_target_h = true;
    }

    fn savePromptCheckpoint(self: *ServeAdapter, prompt_ids: []const u32) Error!void {
        if (self.prompt_ckpt_conv == null) {
            self.prompt_ckpt_conv = try self.gpa.alloc(u8, gdp_conv_bytes);
        }
        if (self.prompt_ckpt_ssm == null) {
            self.prompt_ckpt_ssm = try self.gpa.alloc(u8, gdp_ssm_bytes);
        }
        try cuda.memory.copyDtoH(self.prompt_ckpt_conv.?, self.eng.gdp_conv_state);
        try cuda.memory.copyDtoH(self.prompt_ckpt_ssm.?, self.eng.gdp_ssm_state);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&self.prompt_ckpt_target_h), self.eng.d_target_h);
        self.prompt_ckpt_tokens.clearRetainingCapacity();
        try self.prompt_ckpt_tokens.appendSlice(self.gpa, prompt_ids);
        self.ckpt_vision_hash = self.cached_vision_hash;
        self.has_prompt_ckpt = true;
    }

    fn restorePromptCheckpoint(self: *ServeAdapter) Error!void {
        try cuda.memory.copyHtoD(self.eng.gdp_conv_state, self.prompt_ckpt_conv.?);
        try cuda.memory.copyHtoD(self.eng.gdp_ssm_state, self.prompt_ckpt_ssm.?);
        self.last_target_h = self.prompt_ckpt_target_h;
        self.has_last_target_h = true;
        self.cached_vision_hash = self.ckpt_vision_hash;
        self.cached_tokens.clearRetainingCapacity();
        try self.cached_tokens.appendSlice(self.gpa, self.prompt_ckpt_tokens.items);
    }

    fn hashVisionEmbeds(vis_opt: ?[]const [dim]f32) u64 {
        const vis = vis_opt orelse return 0;
        if (vis.len == 0) return 0;
        const h = std.hash.Wyhash.hash(0x5049_5854_5241_4c31, std.mem.sliceAsBytes(vis));
        return if (h == 0) 1 else h;
    }

    fn firstDiffPos(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        for (0..n) |i| {
            if (a[i] != b[i]) return i;
        }
        return n;
    }

    /// Runs exact prefix-cached prefill + streaming decode (`MTP-1..3` or `W=1`),
    /// emitting each accepted token immediately to `sink`.
    pub fn generate(
        self: *ServeAdapter,
        prompt_ids: []const u32,
        req: GenerateRequest,
        sink: TokenSink,
    ) Error!GenerateResult {
        if (prompt_ids.len == 0) return error.EmptyPrompt;
        if (prompt_ids.len >= self.eng.cfg.max_ctx) return error.ContextExceeded;

        // If any CUDA or client-stream error aborts mid-turn, invalidate prefix cache so
        // the next request cleanly resets GDP/KV state.
        errdefer {
            self.cached_tokens.clearRetainingCapacity();
            self.cached_vision_hash = 0;
            self.ckpt_vision_hash = 0;
            self.has_last_target_h = false;
            self.has_prompt_ckpt = false;
        }

        const t_start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const use_mtp = self.mtp_depth > 0;
        const use_sampler = !req.is_greedy and req.sampler != null;
        const req_vis_hash = hashVisionEmbeds(req.vision_embeds);
        const vis_override: ?prefill_mod.VisionOverride = if (req.vision_embeds) |ve|
            (if (ve.len > 0) .{ .embeds = ve, .image_token_id = req.image_token_id } else null)
        else
            null;

        // Enable frequency-sorted thrash-free promotion during prefill.
        self.eng.cfg.enable_promotion = self.eng.num_slabs > 0;
        self.eng.cfg.max_promote_per_token = 280;

        // 1. Exact Prefix KV Cache check:
        //    (a) Prefer live tail `cached_tokens` (0 ms restore) when `prompt_ids` extends it.
        //    (b) Otherwise check host GDP prompt checkpoint (`prompt_ckpt_tokens`, ~2.5 ms HtoD).
        //    For multimodal prompts, also require matching visual embedding content hashes AND
        //    no new `[IMG]` tokens inside the delta suffix so distinct images never alias.
        const live_len = self.cached_tokens.items.len;
        const live_hit = live_len > 0 and
            req_vis_hash == self.cached_vision_hash and
            prompt_ids.len > live_len and
            std.mem.eql(u32, prompt_ids[0..live_len], self.cached_tokens.items) and
            (req_vis_hash == 0 or std.mem.findScalar(u32, prompt_ids[live_len..], req.image_token_id) == null);

        const ckpt_len = self.prompt_ckpt_tokens.items.len;
        const ckpt_hit = !live_hit and self.has_prompt_ckpt and
            req_vis_hash == self.ckpt_vision_hash and
            ckpt_len > 0 and
            prompt_ids.len > ckpt_len and
            std.mem.eql(u32, prompt_ids[0..ckpt_len], self.prompt_ckpt_tokens.items) and
            (req_vis_hash == 0 or std.mem.findScalar(u32, prompt_ids[ckpt_len..], req.image_token_id) == null);

        var cached_len: usize = 0;
        var pstats = prefill_mod.PrefillStats{};
        if (live_hit or ckpt_hit) {
            if (ckpt_hit) {
                try self.restorePromptCheckpoint();
                cached_len = ckpt_len;
            } else {
                cached_len = live_len;
            }
            const suffix = prompt_ids[cached_len..];
            // Bridge MTP KV at position `cached_len - 1` using saved `last_target_h` + `suffix[0]`.
            if (use_mtp and self.has_last_target_h) {
                @memcpy(self.eng.host_xfer[0 .. dim * 4], std.mem.sliceAsBytes(&self.last_target_h));
                try cuda.memory.copyHtoDAsync(self.eng.d_target_h, self.eng.host_xfer[0 .. dim * 4], self.eng.stream);
                _ = try mtp_mod.mtpStepBatch(&self.eng, &.{suffix[0]}, self.eng.d_target_h, @intCast(cached_len - 1), false);
            }
            pstats = try prefill_mod.prefillBatched(&self.eng, suffix, @intCast(cached_len), .{
                .chunk_size = self.prefill_chunk,
                .populate_mtp = use_mtp,
                .compute_last_logits = true,
                .cancel_flag = req.cancel_flag,
            });
            if (pstats.cancelled) {
                self.cached_tokens.clearRetainingCapacity();
                self.has_last_target_h = false;
                return .{ .prompt_tokens = @intCast(prompt_ids.len), .cached_tokens = @intCast(cached_len) };
            }
            try self.cached_tokens.appendSlice(self.gpa, suffix);
        } else {
            if (live_len > 0 or (self.has_prompt_ckpt and ckpt_len > 0)) {
                const live_diff = firstDiffPos(prompt_ids, self.cached_tokens.items);
                const ckpt_diff = if (self.has_prompt_ckpt) firstDiffPos(prompt_ids, self.prompt_ckpt_tokens.items) else 0;
                const got_live: i64 = if (live_diff < prompt_ids.len) @intCast(prompt_ids[live_diff]) else -1;
                const exp_live: i64 = if (live_diff < live_len) @intCast(self.cached_tokens.items[live_diff]) else -1;
                const got_ckpt: i64 = if (self.has_prompt_ckpt and ckpt_diff < prompt_ids.len) @intCast(prompt_ids[ckpt_diff]) else -1;
                const exp_ckpt: i64 = if (self.has_prompt_ckpt and ckpt_diff < ckpt_len) @intCast(self.prompt_ckpt_tokens.items[ckpt_diff]) else -1;
                log.debug(
                    "prefix cache miss: prompt={d} live={d} ckpt={d} vis_match={} | live_diff@{d} (got={d} vs live={d}) | ckpt_diff@{d} (got={d} vs ckpt={d})",
                    .{
                        prompt_ids.len,
                        live_len,
                        if (self.has_prompt_ckpt) ckpt_len else 0,
                        req_vis_hash == self.cached_vision_hash,
                        live_diff,
                        got_live,
                        exp_live,
                        ckpt_diff,
                        got_ckpt,
                        exp_ckpt,
                    },
                );
            }
            try self.eng.resetState();
            self.cached_tokens.clearRetainingCapacity();
            self.cached_vision_hash = req_vis_hash;
            self.ckpt_vision_hash = 0;
            self.has_last_target_h = false;
            self.has_prompt_ckpt = false;
            pstats = try prefill_mod.prefillBatched(&self.eng, prompt_ids, 0, .{
                .chunk_size = self.prefill_chunk,
                .populate_mtp = use_mtp,
                .compute_last_logits = true,
                .vision = vis_override,
                .cancel_flag = req.cancel_flag,
            });
            if (pstats.cancelled) {
                self.cached_tokens.clearRetainingCapacity();
                self.has_last_target_h = false;
                return .{ .prompt_tokens = @intCast(prompt_ids.len), .cached_tokens = 0 };
            }
            try self.cached_tokens.appendSlice(self.gpa, prompt_ids);
        }
        self.cum_hot += pstats.hot_experts;
        self.cum_cold += pstats.cold_experts;

        // Snapshot GDP + target_h at the end of this prompt (30.2 MiB host RAM, 0 MiB VRAM)
        // so the next turn in this conversation hits 100% of `prompt_ids`.
        try self.savePromptCheckpoint(prompt_ids);

        // Determine first generated token (`pred[P - 1]`).
        const first_tok: u32 = if (!use_sampler)
            pstats.next_token
        else blk: {
            const hl = try self.ensureHostLogits();
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(hl[0..vocab_size]), self.eng.d_logits);
            break :blk req.sampler.?.sample(hl[0..vocab_size], prompt_ids.len - 1);
        };

        const t_first = std.Io.Clock.awake.now(self.io).nanoseconds;
        const prefill_ns = @max(@as(i96, 1), t_first - t_start);
        const new_prompt_tokens: u32 = @intCast(prompt_ids.len - cached_len);

        var res: GenerateResult = .{
            .prompt_tokens = @intCast(prompt_ids.len),
            .cached_tokens = @intCast(cached_len),
            .ttft_ms = @as(f64, @floatFromInt(prefill_ns)) / 1e6,
            .prompt_per_second = @as(f64, @floatFromInt(new_prompt_tokens)) * 1e9 / @as(f64, @floatFromInt(prefill_ns)),
        };

        if (req.max_tokens == 0) {
            try self.saveTargetH(0);
            return res;
        }

        // Emit first generated token immediately!
        if (first_tok == req.eos_id) {
            try self.saveTargetH(0);
            return res;
        }
        res.completion_tokens = 1;
        const act0 = try sink.onToken(first_tok);
        if (act0 == .stop or res.completion_tokens >= req.max_tokens) {
            try self.saveTargetH(0);
            res.hit_length = (act0 != .stop and res.completion_tokens >= req.max_tokens);
            return res;
        }

        // 2. Decode loop (`W = 1` when `mtp_depth == 0`, or streaming `MTP-1..3`).
        // Avoid synchronous PCIe thrashing once the 13.5 GiB hot-slab pool is full:
        // only promote during decode while free slabs remain, capped at 16/step.
        self.eng.cfg.max_promote_per_token = 16;
        self.eng.cfg.enable_promotion = (self.eng.num_slabs > 0);
        const t_dec0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        var cur_pos: u32 = @intCast(prompt_ids.len - 1);

        if (!use_mtp) {
            var cur_tok = first_tok;
            while (res.completion_tokens < req.max_tokens and cur_pos + 1 < self.eng.cfg.max_ctx) {
                if (req.cancel_flag) |flag| {
                    if (flag.load(.acquire)) break;
                }
                self.eng.cfg.enable_promotion = (self.eng.num_slabs > 0);
                cur_pos += 1;
                const vres = try mtp_mod.stepBatch(&self.eng, &.{cur_tok}, cur_pos);
                self.cum_hot += vres.hot_experts;
                self.cum_cold += vres.cold_experts;
                try self.cached_tokens.append(self.gpa, cur_tok);

                const next_tok: u32 = if (!use_sampler)
                    vres.preds[0]
                else blk: {
                    const hl = try self.ensureHostLogits();
                    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(hl[0..vocab_size]), self.eng.d_logits);
                    break :blk req.sampler.?.sample(hl[0..vocab_size], cur_pos);
                };

                if (next_tok == req.eos_id) break;
                res.completion_tokens += 1;
                const act = try sink.onToken(next_tok);
                if (act == .stop) break;
                cur_tok = next_tok;
            }
            try self.saveTargetH(0);
            res.hit_length = (res.completion_tokens >= req.max_tokens) or (cur_pos + 1 >= self.eng.cfg.max_ctx);
        } else {
            var base_tok = first_tok;
            // Bootstrap Draft 1 at MTP pos = `cur_pos` using `(base_tok, d_target_h[0])`.
            var d1 = try mtp_mod.mtpStepBatch(&self.eng, &.{base_tok}, self.eng.d_target_h, cur_pos, true);
            var mtp_h1_ptr: DevicePtr = self.eng.d_mtp_h_out;
            var hit_eos_or_stop = false;

            while (res.completion_tokens < req.max_tokens and cur_pos + 1 < self.eng.cfg.max_ctx) {
                if (req.cancel_flag) |flag| {
                    if (flag.load(.acquire)) {
                        hit_eos_or_stop = true;
                        break;
                    }
                }
                self.eng.cfg.enable_promotion = (self.eng.num_slabs > 0);
                const rem = req.max_tokens - res.completion_tokens;
                const ctx_rem = self.eng.cfg.max_ctx - (cur_pos + 1);
                const k_draft: usize = @intCast(@min(self.mtp_depth, @min(rem -| 1, ctx_rem -| 1)));

                var drafts: [3]u32 = .{ d1, 0, 0 };
                if (k_draft >= 2) {
                    drafts[1] = try mtp_mod.mtpStepBatch(&self.eng, &.{drafts[0]}, mtp_h1_ptr, cur_pos + 1, true);
                    if (k_draft >= 3) {
                        drafts[2] = try mtp_mod.mtpStepBatch(&self.eng, &.{drafts[1]}, self.eng.d_mtp_h_out, cur_pos + 2, true);
                    }
                }

                var verify_toks: [max_batch]u32 = undefined;
                verify_toks[0] = base_tok;
                for (0..k_draft) |i| verify_toks[1 + i] = drafts[i];
                const w = 1 + k_draft;

                const vres = try mtp_mod.stepBatch(&self.eng, verify_toks[0..w], cur_pos + 1);
                self.cum_hot += vres.hot_experts;
                self.cum_cold += vres.cold_experts;
                res.mtp_drafted += @intCast(k_draft);

                // Compute verified predictions (greedy GPU argmax or exact position-keyed rejection sampling).
                // Early-exit on the first rejected draft so discarded verify slots skip CPU logit scanning (`#134`).
                var preds: [max_batch]u32 = vres.preds;
                var acc: usize = 0;
                if (use_sampler) {
                    const hl = try self.ensureHostLogits();
                    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(hl[0 .. w * vocab_size]), self.eng.d_logits);
                    for (0..w) |slot| {
                        preds[slot] = req.sampler.?.sample(
                            hl[slot * vocab_size .. (slot + 1) * vocab_size],
                            @as(usize, cur_pos) + 1 + slot,
                        );
                        if (slot < k_draft and preds[slot] == drafts[slot]) {
                            acc = slot + 1;
                        } else {
                            break;
                        }
                    }
                } else {
                    while (acc < k_draft and preds[acc] == drafts[acc]) : (acc += 1) {}
                }
                res.mtp_accepted += @intCast(acc);

                // Emit accepted drafts one by one, checking EOS / stop / max_tokens after each.
                var keep_acc: usize = acc;
                var stopped_during_drafts = false;
                for (0..acc) |i| {
                    if (drafts[i] == req.eos_id) {
                        keep_acc = i;
                        stopped_during_drafts = true;
                        hit_eos_or_stop = true;
                        break;
                    }
                    res.completion_tokens += 1;
                    const act = try sink.onToken(drafts[i]);
                    if (act == .stop or res.completion_tokens >= req.max_tokens) {
                        keep_acc = i;
                        stopped_during_drafts = true;
                        hit_eos_or_stop = (act == .stop);
                        break;
                    }
                }

                // Rollback GDP state to exact `keep_acc` snapshot if needed.
                if (keep_acc < k_draft) {
                    try mtp_mod.rollbackGdp(&self.eng, @intCast(keep_acc));
                }
                // Record the exact tokens fed into the target model up through `keep_acc`.
                try self.cached_tokens.appendSlice(self.gpa, verify_toks[0 .. keep_acc + 1]);

                if (stopped_during_drafts) {
                    if (keep_acc > 0) {
                        _ = try mtp_mod.mtpStepBatch(&self.eng, verify_toks[1 .. keep_acc + 1], self.eng.d_target_h, cur_pos + 1, false);
                    }
                    try self.saveTargetH(keep_acc);
                    break;
                }

                // Emit the bonus target token `preds[acc]`.
                const bonus = preds[acc];
                var stop_after_bonus = false;
                if (bonus == req.eos_id) {
                    stop_after_bonus = true;
                    hit_eos_or_stop = true;
                } else {
                    res.completion_tokens += 1;
                    const act = try sink.onToken(bonus);
                    if (act == .stop) {
                        stop_after_bonus = true;
                        hit_eos_or_stop = true;
                    } else if (res.completion_tokens >= req.max_tokens or cur_pos + 1 + @as(u32, @intCast(acc)) + 1 >= self.eng.cfg.max_ctx) {
                        stop_after_bonus = true;
                    }
                }

                if (stop_after_bonus) {
                    if (acc > 0) {
                        _ = try mtp_mod.mtpStepBatch(&self.eng, verify_toks[1 .. acc + 1], self.eng.d_target_h, cur_pos + 1, false);
                    }
                    try self.saveTargetH(acc);
                    break;
                }

                // Fused MTP KV catch-up + next Draft 1 in one batched 1-layer pass!
                var catchup_toks: [max_batch]u32 = undefined;
                for (0..acc) |i| catchup_toks[i] = drafts[i];
                catchup_toks[acc] = bonus;
                d1 = try mtp_mod.mtpStepBatch(&self.eng, catchup_toks[0 .. acc + 1], self.eng.d_target_h, cur_pos + 1, true);
                mtp_h1_ptr = self.eng.d_mtp_h_out + acc * dim * 4;
                cur_pos += @intCast(acc + 1);
                base_tok = bonus;
            }
            res.hit_length = !hit_eos_or_stop and (res.completion_tokens >= req.max_tokens or cur_pos + 1 >= self.eng.cfg.max_ctx);
        }

        const t_dec1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const dec_ns = @max(@as(i96, 1), t_dec1 - t_dec0);
        res.decode_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
        const dec_toks = res.completion_tokens -| 1;
        res.tok_per_sec = if (dec_toks > 0)
            @as(f64, @floatFromInt(dec_toks)) * 1e9 / @as(f64, @floatFromInt(dec_ns))
        else
            0.0;
        return res;
    }
};

test "VramBreakdown default values are well-formed" {
    const vb: VramBreakdown = .{};
    try std.testing.expectEqual(@as(u32, num_moe_blocks * num_experts), vb.total_experts);
    try std.testing.expectEqual(@as(u64, 0), vb.dense_mib);
}

test "firstDiffPos finds exact first diverging token index" {
    const a = [_]u32{ 1, 24, 500, 999, 25 };
    const b = [_]u32{ 1, 24, 500, 777, 25 };
    try std.testing.expectEqual(@as(usize, 3), ServeAdapter.firstDiffPos(&a, &b));
    try std.testing.expectEqual(@as(usize, 3), ServeAdapter.firstDiffPos(a[0..3], &a));
}
