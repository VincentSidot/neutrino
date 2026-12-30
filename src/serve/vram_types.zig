//! Shared telemetry, hook, and residency types for `VramArbiter v2` (`#88`, `#174`).

const std = @import("std");
const cuda = @import("cuda");
const predictor_mod = @import("vram_predictor.zig");

/// Atomic GPU/Pinned-RAM resource identifier.
pub const ResourceId = predictor_mod.ResourceId;

/// Legacy v1 auxiliary engine category (mapped 1:1 onto `ResourceId`).
pub const AuxKind = enum(u8) {
    vision = 0,
    stt = 1,
    tts = 2,
    image_gen = 3,
    audio_decide = 4,

    /// Number of legacy auxiliary slots.
    pub const count: usize = 5;

    /// Stable lowercase JSON/telemetry name.
    pub fn asStr(self: AuxKind) []const u8 {
        return switch (self) {
            .vision => "vision",
            .stt => "stt",
            .tts => "tts",
            .image_gen => "image_gen",
            .audio_decide => "audio_decide",
        };
    }

    /// Maps a legacy `AuxKind` onto its canonical atomic `ResourceId`.
    pub fn toResourceId(self: AuxKind) ResourceId {
        return switch (self) {
            .vision => .vision_vit,
            .stt => .audio_stt,
            .tts => .audio_tts,
            .image_gen => .image_dit,
            .audio_decide => .audio_jev,
        };
    }
};

/// Residency tier of a resource managed by `VramArbiter v2`.
pub const Residency = enum(u8) {
    /// On disk only (`0 MiB` pinned RAM, `0 MiB` VRAM).
    cold,
    /// Staged in page-locked host RAM (`0 MiB` VRAM).
    pinned_host,
    /// Soft-evicted in VRAM: zero DMA cost to reuse if uncontested, immediately
    /// evicted on GDSF priority when another resource or `llm.moe` needs space.
    reclaimable,
    /// Active or within warm TTL in GPU VRAM.
    gpu_resident,

    /// Stable lowercase JSON/telemetry name.
    pub fn asStr(self: Residency) []const u8 {
        return switch (self) {
            .cold => "cold",
            .pinned_host => "pinned_host",
            .reclaimable => "reclaimable",
            .gpu_resident => "gpu_resident",
        };
    }
};

/// Explicit per-resource residency policy (`POST /v1/vram/policy`).
pub const ResourceMode = enum(u8) {
    /// Managed automatically by GDSF eviction, TTL, and Markov/workflow prefetch.
    auto,
    /// Strictly protected from automatic eviction (counts against ceiling).
    pinned,
    /// Immediately freed on lease release (`0 MiB` at rest).
    ephemeral,
    /// Disabled: `acquire` returns `granted = false` and existing residency is evicted.
    off,

    /// Parses `"auto"`, `"pinned"`, `"ephemeral"`, or `"off"`.
    pub fn parse(raw: []const u8) ?ResourceMode {
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        if (std.mem.eql(u8, raw, "pinned")) return .pinned;
        if (std.mem.eql(u8, raw, "ephemeral")) return .ephemeral;
        if (std.mem.eql(u8, raw, "off")) return .off;
        return null;
    }

    /// Canonical lowercase JSON string.
    pub fn asStr(self: ResourceMode) []const u8 {
        return @tagName(self);
    }
};

/// Callback invoked when `VramArbiter` evicts a `.gpu_resident` / `.reclaimable`
/// resource's GPU buffers back to `.pinned_host` / `.cold`.
pub const EvictFn = *const fn (ctx: *anyopaque) void;

/// Optional callback invoked when `VramArbiter` drops pinned host RAM (`max_pinned_mib`).
pub const EvictPinnedFn = *const fn (ctx: *anyopaque) void;

/// Optional callback invoked to preload a resource onto GPU synchronously.
pub const PreloadFn = *const fn (ctx: *anyopaque) bool;

/// Optional non-reentrant callback invoked on `DmaWorker`'s `copy_stream` (`#88` Lot 3.4).
pub const PreloadAsyncFn = *const fn (ctx: *anyopaque, stream: ?cuda.Stream) bool;

/// Card-wide VRAM sample returned by `MemInfoHook`.
pub const CardMemSample = struct {
    used_mib: u64,
    total_mib: u64,
};

/// Injectable card VRAM probe (`cuda.memInfo()` in production, deterministic mock in tests).
pub const MemInfoHook = struct {
    ctx: *anyopaque,
    queryFn: *const fn (ctx: *anyopaque) ?CardMemSample,
};

/// System host RAM sample returned by `RamInfoHook` (`#174`).
pub const RamInfoSample = struct {
    used_mib: u64 = 0,
    total_mib: u64 = 0,
};

/// Optional injectable host RAM probe (defaults to `/proc/meminfo` via `weights.mmap`).
pub const RamInfoHook = struct {
    ctx: *anyopaque,
    queryFn: *const fn (ctx: *anyopaque) RamInfoSample,
};

/// Live GPU + host-RAM footprint of the active chat LLM (both MoE and dense models, `#174`).
pub const LlmFootprint = struct {
    /// Non-elastic LLM GPU weights/runtime (dense layers, embeddings, lm_head, or full dense model).
    dense_vram_mib: u64 = 0,
    /// Host RAM copy of dense weights (e.g. host-mmap `token_embd` or PLE shard).
    dense_host_mib: u64 = 0,
    /// Host RAM mirror/cold mmap of MoE experts (`moe_host_mib` / `cold_mmap_mib`).
    moe_host_mib: u64 = 0,
    /// GPU VRAM used by LLM KV cache (`kv_vram_mib` / `kv_dsa_mib`).
    kv_vram_mib: u64 = 0,
    /// Host RAM used by 2-tier KV cache (`kv_host_mib`).
    kv_host_mib: u64 = 0,
};

/// Optional live probe reporting dense + host-RAM copies of the active LLM (`#174`).
pub const LlmFootprintHook = struct {
    ctx: *anyopaque,
    queryFn: *const fn (ctx: *anyopaque) LlmFootprint,
};

/// Bridge to `ElasticExpertPool` (`llm.moe`) for sovereign shrink/grow control.
pub const ElasticHook = struct {
    ctx: *anyopaque,
    /// Returns current resident MoE VRAM budget in MiB.
    currentMoeMib: *const fn (ctx: *anyopaque) u64,
    /// Adjusts resident MoE VRAM budget to `target_mib`.
    setMoeMib: *const fn (ctx: *anyopaque, target_mib: u64, sync: bool) void,
    /// Single elastic slab granularity in bytes.
    slab_bytes: u64,
    /// Maximum possible resident MoE VRAM in MiB (`0` = unknown / do not auto-grow past current).
    max_moe_mib: u64 = 16_640,
    /// Minimum VRAM headroom (MiB) below `vram_ceiling_mib` enforced by the backend's own slab allocator (`#210`).
    /// Prevents `VramArbiter` from repeatedly trying to grow past the backend's internal cap.
    min_headroom_mib: u64 = 0,
    /// Optional live cache hit-rate probe (`[0.0, 1.0]`) for cheap-knee & PCIe congestion checks.
    hitRateFn: ?*const fn (ctx: *anyopaque) f64 = null,
};

/// Optional bridge to elastic `llm.kv_hot` VRAM hot-pool sizing.
pub const KvElasticHook = struct {
    ctx: *anyopaque,
    currentKvMib: *const fn (ctx: *anyopaque) u64,
    setKvMib: *const fn (ctx: *anyopaque, target_mib: u64) void,
};

/// Registration parameters for a managed resource slot.
pub const RegisterConfig = struct {
    /// Initial residency tier.
    initial_state: Residency = .pinned_host,
    /// Policy mode (`auto`, `pinned`, `ephemeral`, `off`).
    mode: ResourceMode = .auto,
    /// Bytes held in page-locked host RAM (`0` if `.cold`).
    pinned_bytes: u64 = 0,
    /// Expected GPU VRAM footprint when resident (used for preload headroom planning).
    typical_vram_bytes: u64 = 0,
    /// Idle timeout in ms before transitioning `.gpu_resident -> .reclaimable` (`0` = ephemeral).
    idle_ttl_ms: u64 = 0,
    /// Estimated PCIe/NVMe reload cost in ms (drives GDSF eviction priority and prefetch lead window).
    reload_cost_ms: f32 = 40.0,
    /// Optional layer-streaming fallback VRAM footprint in bytes (e.g. `120 MiB` for `audio.jev`).
    streaming_fallback_bytes: u64 = 0,
    /// Callback releasing GPU VRAM buffers.
    evict_ctx: ?*anyopaque = null,
    evictFn: ?EvictFn = null,
    /// Optional callback releasing pinned host RAM buffers.
    evictPinnedFn: ?EvictPinnedFn = null,
    /// Optional callback preloading GPU VRAM buffers ahead of use.
    preloadFn: ?PreloadFn = null,
    /// Optional non-reentrant async preload hook executed on `DmaWorker.copy_stream`.
    preloadAsyncFn: ?PreloadAsyncFn = null,
};

/// Active VRAM lease token returned by `acquire` / `acquireResource`.
pub const Lease = struct {
    res: ResourceId = .vision_vit,
    kind: AuxKind = .vision,
    requested_bytes: u64 = 0,
    granted: bool = true,
    /// True when the full footprint could not fit and the caller should run in
    /// low-VRAM layer-streaming fallback mode (e.g. `audio.jev` `< 120 MiB`).
    streaming_fallback: bool = false,
};

/// Read-only telemetry for one resource slot.
pub const SlotTelemetry = struct {
    id: ResourceId = .vision_vit,
    registered: bool = false,
    state: Residency = .cold,
    mode: ResourceMode = .auto,
    pinned_bytes: u64 = 0,
    vram_bytes: u64 = 0,
    idle_ttl_ms: u64 = 0,
    last_used_ms_ago: ?u64 = null,
    expires_in_ms: ?u64 = null,
    active_leases: u32 = 0,
    total_reloads: u64 = 0,
    total_evictions: u64 = 0,
    gdsf_score: f32 = 0.0,
};

/// Legacy 5-slot telemetry snapshot for `/health` & `/v1/metrics` backward compatibility.
pub const Snapshot = struct {
    vision: SlotTelemetry = .{},
    stt: SlotTelemetry = .{},
    tts: SlotTelemetry = .{},
    image_gen: SlotTelemetry = .{},
    audio_decide: SlotTelemetry = .{},
    total_aux_vram_mib: u64 = 0,
    total_aux_pinned_mib: u64 = 0,
    prefetch_hits: u64 = 0,
    prefetch_wasted: u64 = 0,
};

/// Full `GET /v1/vram/status` telemetry snapshot covering all atomic resources (`#88`, `#174`).
pub const StatusSnapshot = struct {
    card_used_mib: u64 = 0,
    card_total_mib: u64 = 0,
    other_vram_mib: u64 = 0,
    ram_used_mib: u64 = 0,
    ram_total_mib: u64 = 0,
    vram_ceiling_mib: u64 = cuda.transfer.fallback_vram_ceiling_mib,
    hard_ceiling_mib: u64 = cuda.transfer.fallback_vram_max_mib,
    auto_vram_enabled: bool = false,
    active_model_buf: [128]u8 = @splat(0),
    active_model_len: u8 = 0,
    loading_model_buf: [128]u8 = @splat(0),
    loading_model_len: u8 = 0,
    moe_vram_mib: u64 = 0,
    moe_max_mib: u64 = 0,
    moe_min_mib: u64 = 0,
    moe_hit_rate: f64 = 1.0,
    kv_hot_mib: u64 = 0,
    kv_hot_min_mib: u64 = 0,
    total_aux_vram_mib: u64 = 0,
    total_pinned_mib: u64 = 0,
    max_pinned_mib: u64 = 0,
    prefetch_hits: u64 = 0,
    prefetch_wasted: u64 = 0,
    workflow_rules: usize = 0,
    resources: [ResourceId.count]SlotTelemetry = undefined,

    /// Returns the active LLM model identifier, or `null` when unloaded.
    pub fn activeModel(self: *const StatusSnapshot) ?[]const u8 {
        if (self.active_model_len == 0) return null;
        return self.active_model_buf[0..self.active_model_len];
    }

    /// Returns the LLM model currently loading, or `null` when idle.
    pub fn loadingModel(self: *const StatusSnapshot) ?[]const u8 {
        if (self.loading_model_len == 0) return null;
        return self.loading_model_buf[0..self.loading_model_len];
    }
};

/// Result of one `tickAutoVram` periodic governance cycle.
pub const AutoVramTickResult = struct {
    card_used_mib: u64 = 0,
    card_total_mib: u64 = 0,
    evicted_aux: u32 = 0,
    shrunk_moe: bool = false,
    grew_moe: bool = false,
    new_moe_mib: u64 = 0,
};

/// Live policy bounds snapshot read atomically from `VramArbiter` (`#191`).
pub const PolicyBounds = struct {
    ceiling_mib: u64 = cuda.transfer.fallback_vram_ceiling_mib,
    hard_ceiling_mib: u64 = cuda.transfer.fallback_vram_max_mib,
    auto_vram: bool = false,
    moe_min_mib: u64 = 0,
    kv_hot_min_mib: u64 = 0,
    max_pinned_mib: u64 = 0,
};

/// Structured diagnostics recorded when a model load is refused under a lowered VRAM limit (`#191`).
pub const VramLoadRefusal = struct {
    model_id_buf: [128]u8 = @splat(0),
    model_id_len: u8 = 0,
    model_need_mib: u64 = 0,
    other_vram_mib: u64 = 0,
    total_need_mib: u64 = 0,
    ceiling_mib: u64 = 0,

    /// Builds a `VramLoadRefusal` copying `model_id` into the fixed buffer.
    pub fn init(model_id: []const u8, model_need_mib: u64, other_vram_mib: u64, ceiling_mib: u64) VramLoadRefusal {
        var out: VramLoadRefusal = .{
            .model_need_mib = model_need_mib,
            .other_vram_mib = other_vram_mib,
            .total_need_mib = model_need_mib + other_vram_mib,
            .ceiling_mib = ceiling_mib,
        };
        const n = @min(model_id.len, out.model_id_buf.len);
        @memcpy(out.model_id_buf[0..n], model_id[0..n]);
        out.model_id_len = @intCast(n);
        return out;
    }

    /// Formats an actionable refusal sentence naming both the VRAM limit and what the model needs (`#191`).
    pub fn formatMessage(self: *const VramLoadRefusal, buf: *[320]u8) []const u8 {
        const id = self.model_id_buf[0..self.model_id_len];
        if (self.other_vram_mib > 0) {
            return std.mem.print(
                buf,
                "model '{s}' cannot fit under the current VRAM limit of {d} MiB (needs {d} MiB; {d} MiB total with {d} MiB already in use)",
                .{ id, self.ceiling_mib, self.model_need_mib, self.total_need_mib, self.other_vram_mib },
            ) catch "model cannot fit under the current VRAM limit";
        }
        return std.mem.print(
            buf,
            "model '{s}' cannot fit under the current VRAM limit of {d} MiB (needs {d} MiB)",
            .{ id, self.ceiling_mib, self.model_need_mib },
        ) catch "model cannot fit under the current VRAM limit";
    }
};

/// Structured VRAM shortage recorded when an ephemeral request stage (e.g. vision encode) fails with `VramLimitExceeded` (`#208`).
pub const VramShortage = struct {
    need_mib: u64 = 0,
    available_mib: u64 = 0,
    ceiling_mib: u64 = 0,

    /// Packs `(need_mib, available_mib)` into a non-zero `u64` for lock-free atomic storage (`0` means no shortage).
    pub fn pack(need_mib: u64, available_mib: u64) u64 {
        const hi: u64 = @max(@as(u64, 1), @min(need_mib, std.math.maxInt(u32)));
        const lo: u64 = @min(available_mib, std.math.maxInt(u32));
        return (hi << 32) | lo;
    }

    /// Unpacks a previously stored `u64` into a `VramShortage` (`null` when `raw == 0`).
    pub fn unpack(raw: u64, ceiling_mib: u64) ?VramShortage {
        if (raw == 0) return null;
        return .{
            .need_mib = raw >> 32,
            .available_mib = raw & 0xffff_ffff,
            .ceiling_mib = ceiling_mib,
        };
    }

    /// Formats a clear refusal sentence naming what was needed and what was free (`#208`).
    pub fn formatMessage(self: *const VramShortage, buf: *[320]u8) []const u8 {
        if (self.ceiling_mib > 0) {
            return std.mem.print(
                buf,
                "not enough GPU VRAM for this request (need {d} MiB, {d} MiB available under {d} MiB limit)",
                .{ self.need_mib, self.available_mib, self.ceiling_mib },
            ) catch "not enough GPU VRAM for this request";
        }
        return std.mem.print(
            buf,
            "not enough GPU VRAM for this request (need {d} MiB, {d} MiB available)",
            .{ self.need_mib, self.available_mib },
        ) catch "not enough GPU VRAM for this request";
    }
};

/// Internal per-resource slot state owned by `VramArbiter` (`#88`, `#190`, `#191`).
pub const ResourceSlot = struct {
    registered: bool = false,
    state: Residency = .cold,
    mode: ResourceMode = .auto,
    /// True when the user explicitly overrode `mode` via `/v1/vram/policy` (`#191`).
    mode_override: bool = false,
    pinned_bytes: u64 = 0,
    typical_vram_bytes: u64 = 0,
    vram_bytes: u64 = 0,
    idle_ttl_ms: u64 = 0,
    reload_cost_ms: f32 = 40.0,
    streaming_fallback_bytes: u64 = 0,
    last_used_ms: i64 = 0,
    active_leases: u32 = 0,
    total_reloads: u64 = 0,
    total_evictions: u64 = 0,
    ewma_freq: f32 = 0.25,
    evict_ctx: ?*anyopaque = null,
    evictFn: ?EvictFn = null,
    evictPinnedFn: ?EvictPinnedFn = null,
    preloadFn: ?PreloadFn = null,
    preloadAsyncFn: ?PreloadAsyncFn = null,
    in_flight_preload: bool = false,
    preload_gen: u64 = 0,

    /// GDSF value density for GPU VRAM eviction scoring.
    pub fn gdsfScore(self: ResourceSlot) f32 {
        const vram_mib: f32 = @max(1.0, @as(f32, @floatFromInt(self.vram_bytes >> 20)));
        return (self.ewma_freq * @max(1.0, self.reload_cost_ms)) / vram_mib;
    }

    /// GDSF value density for pinned host RAM eviction scoring.
    pub fn pinnedGdsfScore(self: ResourceSlot) f32 {
        const pin_mib: f32 = @max(1.0, @as(f32, @floatFromInt(self.pinned_bytes >> 20)));
        return (self.ewma_freq * @max(1.0, self.reload_cost_ms)) / pin_mib;
    }
};

/// Result of applying a named workload preset (`"auto"`, `"voice"`, `"code"`, `"image"`) to resource slots.
pub const PresetApplyKind = enum { unknown, auto, voice, code, image };

/// Updates resource slot modes and `mode_override` flags for a named workload preset (`#88`, `#191`).
pub fn applySlotPreset(slots: *[ResourceId.count]ResourceSlot, preset: []const u8) PresetApplyKind {
    if (std.mem.eql(u8, preset, "auto")) {
        for (slots) |*s| {
            s.mode = .auto;
            s.mode_override = false;
        }
        return .auto;
    }
    if (std.mem.eql(u8, preset, "voice")) {
        for (slots) |*s| {
            s.mode = .auto;
            s.mode_override = true;
        }
        slots[@backingInt(ResourceId.audio_stt)].mode = .pinned;
        slots[@backingInt(ResourceId.audio_tts)].mode = .pinned;
        slots[@backingInt(ResourceId.audio_jev)].mode = .pinned;
        slots[@backingInt(ResourceId.image_te)].mode = .ephemeral;
        slots[@backingInt(ResourceId.image_dit)].mode = .ephemeral;
        slots[@backingInt(ResourceId.image_vae)].mode = .ephemeral;
        return .voice;
    }
    if (std.mem.eql(u8, preset, "code")) {
        for (slots) |*s| {
            s.mode = .ephemeral;
            s.mode_override = true;
        }
        slots[@backingInt(ResourceId.llm_moe)].mode = .pinned;
        slots[@backingInt(ResourceId.llm_kv_hot)].mode = .pinned;
        return .code;
    }
    if (std.mem.eql(u8, preset, "image")) {
        for (slots) |*s| {
            s.mode = .auto;
            s.mode_override = true;
        }
        slots[@backingInt(ResourceId.image_te)].mode = .ephemeral;
        slots[@backingInt(ResourceId.image_dit)].mode = .ephemeral;
        slots[@backingInt(ResourceId.image_vae)].mode = .ephemeral;
        return .image;
    }
    return .unknown;
}

/// Copies an optional label into a fixed 128-byte buffer and records its byte length.
pub fn copyFixedLabel(dst: *[128]u8, dst_len: *u8, src: ?[]const u8) void {
    const s = src orelse {
        dst_len.* = 0;
        return;
    };
    const n = @min(s.len, dst.len);
    @memcpy(dst[0..n], s[0..n]);
    dst_len.* = @intCast(n);
}
