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
    vram_ceiling_mib: u64 = 22_000,
    hard_ceiling_mib: u64 = 22 * 1024,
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
