//! Host-only unit tests for `ModelManagerBackend` lifecycle, `#190` VRAM arbiter cleanup/refresh,
//! and `#191` runtime VRAM policy persistence & lowered-limit refusal across all 3 architectures.

const std = @import("std");
const l3_cache = @import("l3_cache");
const daemon_config = @import("daemon_config.zig");
const model_manager = @import("model_manager.zig");
const llm_backend = @import("llm_backend.zig");
const control_http = @import("control_http.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const vram_events = @import("vram_events.zig");
const backend_drivers = @import("backend_drivers.zig");
const hub_mod = @import("hub.zig");
const metrics = @import("metrics.zig");
const common = @import("common.zig");
const progress = @import("progress.zig");

const Allocator = std.mem.Allocator;
const ModelManagerBackend = model_manager.ModelManagerBackend;

fn makeTestDaemon(gpa: Allocator, autoload: bool, default_model: ?[]const u8) !daemon_config.LoadedDaemonConfig {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const models = try a.alloc(daemon_config.ModelPreset, 3);
    models[0] = .{
        .id = "nemochonk-nano-95b-a7b",
        .description = "Mistral Large 5 Nano 95B-A7B",
        .arch = .{ .nemochonk = .{ .dir = "/tmp/nonexistent-nc", .ctx = 262_144 } },
    };
    models[1] = .{
        .id = "qwen4-35b-a3b",
        .description = "Qwen4 35B-A3B",
        .arch = .{ .qwen4 = .{ .model = "/tmp/nonexistent-qwen4.gguf" } },
    };
    models[2] = .{
        .id = "muse-glimmer-1.5-30b",
        .description = "Muse-Glimmer 1.5 30B",
        .arch = .{ .glimmer = .{ .model = "/tmp/nonexistent-glimmer.gguf" } },
    };
    return .{
        .daemon = .{
            .autoload_on_request = autoload,
            .default_model = default_model,
            .idle_unload_s = 900,
            .vram_ceiling = 22_000,
            .vram_max = 22_528,
            .auto_vram = true,
        },
        .models = models,
        .daemon_path = "/tmp/daemon.zon",
        .models_dir = "/tmp/models.d",
        .arena = arena,
    };
}

test "ModelManagerBackend starts unloaded and renders router-compatible /v1/models without autoload" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ld = try makeTestDaemon(gpa, true, null);
    defer ld.deinit();

    const mgr = try ModelManagerBackend.init(gpa, io, &ld, .{}, .{ .enable_cuda = false });
    defer mgr.deinit();

    const backend = mgr.asLlmBackend();
    try std.testing.expect(backend.hasModelManager());
    try std.testing.expectEqualStrings("none", backend.modelName());
    try std.testing.expectEqual(@as(u32, 0), backend.maxContext());

    const json = (try backend.listModelsJson(gpa)).?;
    defer gpa.free(json);
    try std.testing.expect(std.mem.find(u8, json, "\"id\":\"nemochonk-nano-95b-a7b\"") != null);
    try std.testing.expect(std.mem.find(u8, json, "\"id\":\"qwen4-35b-a3b\"") != null);
    try std.testing.expect(std.mem.find(u8, json, "\"source\":\"preset\"") != null);
    try std.testing.expect(std.mem.find(u8, json, "\"status\":{\"value\":\"unloaded\"}") != null);
    try std.testing.expect(mgr.activeModelId() == null);

    const snap = backend.telemetry();
    try std.testing.expectEqual(@as(u32, 0), snap.max_ctx);
    try std.testing.expect(backend.vramStatus() != null);
}

test "ModelManagerBackend enforces autoload_on_request, unknown model, and idle_unload_s math" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var ld_no_auto = try makeTestDaemon(gpa, false, "nemochonk-nano-95b-a7b");
    defer ld_no_auto.deinit();
    const mgr1 = try ModelManagerBackend.init(gpa, io, &ld_no_auto, .{}, .{ .enable_cuda = false });
    defer mgr1.deinit();
    try std.testing.expectError(error.NoModelLoaded, mgr1.asLlmBackend().ensureModelLoaded("nemochonk-nano-95b-a7b"));
    try std.testing.expectError(error.UnknownModel, mgr1.asLlmBackend().ensureModelLoaded("does-not-exist"));
    try mgr1.asLlmBackend().unloadModel(null, false);
    try std.testing.expectError(error.UnknownModel, mgr1.asLlmBackend().unloadModel("bogus", false));

    var ld_auto_no_def = try makeTestDaemon(gpa, true, null);
    defer ld_auto_no_def.deinit();
    const mgr2 = try ModelManagerBackend.init(gpa, io, &ld_auto_no_def, .{}, .{ .enable_cuda = false });
    defer mgr2.deinit();
    try std.testing.expectError(error.NoModelLoaded, mgr2.asLlmBackend().ensureModelLoaded(null));

    try std.testing.expect(!ModelManagerBackend.shouldIdleUnload(false, 0, 1_000, 2_000_000, 900));
    try std.testing.expect(!ModelManagerBackend.shouldIdleUnload(true, 1, 1_000, 2_000_000, 900));
    try std.testing.expect(!ModelManagerBackend.shouldIdleUnload(true, 0, 1_000, 900_999, 900));
    try std.testing.expect(ModelManagerBackend.shouldIdleUnload(true, 0, 1_000, 901_000, 900));
    try std.testing.expect(!ModelManagerBackend.shouldIdleUnload(true, 0, 1_000, 2_000_000, 0));
}

test "ModelManagerBackend latches sticky CUDA poison and blocks wedged loads (#168)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ld = try makeTestDaemon(gpa, true, "nemochonk-nano-95b-a7b");
    defer ld.deinit();

    const mgr = try ModelManagerBackend.init(gpa, io, &ld, .{}, .{
        .enable_cuda = false,
        .exit_on_cuda_poison = false,
    });
    defer mgr.deinit();

    try std.testing.expect(!mgr.isCudaPoisoned());
    try std.testing.expect(!mgr.observeCudaError("test", error.OutOfMemory));
    try std.testing.expect(!mgr.isCudaPoisoned());

    try std.testing.expect(mgr.observeCudaError("test", error.IllegalAddress));
    try std.testing.expect(mgr.isCudaPoisoned());
    try std.testing.expectError(error.CudaContextPoisoned, mgr.loadModel("nemochonk-nano-95b-a7b"));
    try std.testing.expectError(error.CudaContextPoisoned, mgr.asLlmBackend().ensureModelLoaded("nemochonk-nano-95b-a7b"));
}

test "ModelManagerBackend KeyRing survives unloaded state and advertises kv_encryption/no_disk_cache (#160)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ld = try makeTestDaemon(gpa, true, null);
    defer ld.deinit();

    const mgr = try ModelManagerBackend.init(gpa, io, &ld, .{}, .{ .enable_cuda = false, .exit_on_cuda_poison = false });
    defer mgr.deinit();

    const backend = mgr.asLlmBackend();
    const caps = backend.capabilities();
    try std.testing.expect(caps.cache_control);
    try std.testing.expect(caps.no_disk_cache);
    try std.testing.expect(caps.kv_encryption);

    const key: [l3_cache.crypto.key_bytes]u8 = @splat(0x77);
    const set_res = try mgr.kvKeyRing().setKey("vault:1122334455667788", &key);
    try std.testing.expectEqual(@as(u32, 1), set_res.keys_loaded);

    const stats_res = backend.runControl(.get_cache_stats).?;
    try std.testing.expectEqual(@as(u32, 1), stats_res.cache_stats.disk.keys_loaded);

    const cap_json = try control_http.formatCapabilitiesJson(gpa, "none", 0, false, backend.telemetry(), .{ .kv_key_ring = mgr.kvKeyRing() });
    defer gpa.free(cap_json);
    try std.testing.expect(std.mem.find(u8, cap_json, "\"no_disk_cache\":true") != null);
    try std.testing.expect(std.mem.find(u8, cap_json, "\"kv_encryption\":true") != null);
}

const PolicyMockBackend = struct {
    name: []const u8,
    arb: *vram_arbiter.VramArbiter,
    io: std.Io,
    fail_next_load: bool = false,
    register_vision: bool = true,

    const vtable: llm_backend.LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillDeltaImpl,
        .arbiter = arbiterImpl,
        .vramStatus = vramStatusImpl,
        .applyVramPolicy = applyVramPolicyImpl,
    };

    fn asBackend(self: *PolicyMockBackend) llm_backend.LlmBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }
    fn cast(ptr: *anyopaque) *PolicyMockBackend {
        return @ptrCast(@alignCast(ptr));
    }
    fn modelInfoImpl(ptr: *anyopaque) llm_backend.ModelInfo {
        return .{ .model_name = cast(ptr).name, .max_ctx = 32_768 };
    }
    fn capabilitiesImpl(_: *anyopaque) llm_backend.Capabilities {
        return .{ .vram_arbiter = true, .elastic_vram = true };
    }
    fn telemetryImpl(ptr: *anyopaque) hub_mod.TelemetrySnapshot {
        const self = cast(ptr);
        const b = self.arb.livePolicyBounds();
        return .{
            .max_ctx = 32_768,
            .prefill_rows = 256,
            .vram_used_mib = 12_000,
            .vram_total_mib = 24_576,
            .elastic_enabled = true,
            .auto_vram = b.auto_vram,
            .vram_ceiling_mib = b.ceiling_mib,
            .aux = self.arb.snapshot(),
        };
    }
    fn chatFormatImpl(_: *anyopaque, _: Allocator, _: llm_backend.ChatFormatRequest) llm_backend.EncodeError![]u32 {
        return error.TokenizeFailed;
    }
    fn encodeTextImpl(_: *anyopaque, _: Allocator, _: []const u8, _: bool) llm_backend.EncodeError![]u32 {
        return error.TokenizeFailed;
    }
    fn prefillDeltaImpl(_: *anyopaque, _: llm_backend.GenerateRequest, _: ?llm_backend.StreamSink) common.Error!common.GenerateStats {
        return .{};
    }
    fn arbiterImpl(ptr: *anyopaque) ?*vram_arbiter.VramArbiter {
        return cast(ptr).arb;
    }
    fn vramStatusImpl(ptr: *anyopaque) ?vram_arbiter.StatusSnapshot {
        return cast(ptr).arb.statusSnapshot();
    }
    fn applyVramPolicyImpl(ptr: *anyopaque, upd: llm_backend.VramPolicyUpdate) ?vram_arbiter.StatusSnapshot {
        const self = cast(ptr);
        return llm_backend.applyPolicyToArbiter(self.arb, self.io, upd);
    }
};

fn assertAllFourRoutesCeiling(
    gpa: Allocator,
    io: std.Io,
    backend: llm_backend.LlmBackend,
    expected_ceiling: u64,
) !void {
    const t = backend.telemetry();
    try std.testing.expectEqual(expected_ceiling, t.vram_ceiling_mib);

    // 1. /v1/vram/status
    const vst = backend.vramStatus().?;
    try std.testing.expectEqual(expected_ceiling, vst.vram_ceiling_mib);
    const vst_json = try vram_events.renderVramStatusJson(gpa, vst);
    defer gpa.free(vst_json);
    var needle_buf: [64]u8 = undefined;
    const ceil_needle = try std.mem.print(&needle_buf, "\"vram_ceiling_mib\":{d}", .{expected_ceiling});
    try std.testing.expect(std.mem.find(u8, vst_json, ceil_needle) != null);

    // 2. /v1/metrics
    var ms = metrics.MetricsStore.init(io);
    const m_json = try ms.renderJson(gpa, llm_backend.serverSnapshotFromTelemetry(backend.modelName(), t));
    defer gpa.free(m_json);
    try std.testing.expect(std.mem.find(u8, m_json, ceil_needle) != null);

    // 3. /v1/capabilities
    const cap_json = try control_http.formatCapabilitiesJson(gpa, backend.modelName(), backend.maxContext(), false, t, .{});
    defer gpa.free(cap_json);
    try std.testing.expect(std.mem.find(u8, cap_json, ceil_needle) != null);

    // 4. /health (uses backend.telemetry().vram_ceiling_mib directly; verified via TelemetrySnapshot above + health handler format)
    try std.testing.expectEqual(expected_ceiling, backend.arbiter().?.livePolicyBounds().ceiling_mib);
}

test "VRAM policy ceiling, bounds, and resource modes survive load, unload, swap, and failed load across all 3 presets (#190, #191)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var ld = try makeTestDaemon(gpa, true, null);
    defer ld.deinit();

    const mgr = try ModelManagerBackend.init(gpa, io, &ld, .{}, .{ .enable_cuda = false, .exit_on_cuda_poison = false });
    defer mgr.deinit();

    const FakeCard = struct {
        used_mib: u64 = 2_063,
        total_mib: u64 = 24_122,
        fn query(raw: *anyopaque) ?vram_arbiter.CardMemSample {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return .{ .used_mib = self.used_mib, .total_mib = self.total_mib };
        }
    };
    var card: FakeCard = .{};
    mgr.activeArbiter().setMemInfoHook(.{ .ctx = &card, .queryFn = FakeCard.query });

    var mock: PolicyMockBackend = .{ .name = "none", .arb = mgr.activeArbiter(), .io = io };
    const LoaderCtx = struct {
        mock: *PolicyMockBackend,
        card: *FakeCard,
        fail: bool = false,
        fn load(raw: *anyopaque, preset: *const daemon_config.ModelPreset, _: progress.ByteProgressHook) llm_backend.ModelOpError!llm_backend.LlmBackend {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.fail) return error.LoadFailed;
            self.mock.name = preset.id;
            self.card.used_mib = 17_500;
            if (self.mock.register_vision) {
                self.mock.arb.register(.vision, .{
                    .initial_state = .pinned_host,
                    .pinned_bytes = 454 << 20,
                    .idle_ttl_ms = 0,
                });
            }
            return self.mock.asBackend();
        }
    };
    var lctx: LoaderCtx = .{ .mock = &mock, .card = &card };
    mgr.testLoadFn = LoaderCtx.load;
    mgr.test_load_ctx = &lctx;

    const backend = mgr.asLlmBackend();

    // Lower runtime ceiling to 18000, set bounds + explicit resource mode while unloaded.
    const modes = [_]hub_mod.ModeUpdate{
        .{ .res = .audio_tts, .mode = .pinned },
        .{ .res = .vision_vit, .mode = .ephemeral },
    };
    _ = backend.applyVramPolicy(.{
        .ceiling_mib = 18_000,
        .auto_vram = false,
        .moe_min_mib = 2_048,
        .kv_hot_min_mib = 1_024,
        .max_pinned_mib = 8_192,
        .modes = &modes,
    });

    // Unloaded: all 4 routes report 18000 and maxAvailableBytes sees live card_used_mib (2063), not full 18000 (#190, #191).
    try assertAllFourRoutesCeiling(gpa, io, backend, 18_000);
    const avail_unloaded_mib = mgr.activeArbiter().maxAvailableBytes(.image_dit) >> 20;
    try std.testing.expectEqual(@as(u64, 18_000 - 2_063), avail_unloaded_mib);

    // Load & swap across all 3 backend presets (qwen4 -> nemochonk -> glimmer).
    for ([_][]const u8{ "qwen4-35b-a3b", "nemochonk-nano-95b-a7b", "muse-glimmer-1.5-30b" }) |id| {
        try backend.loadModel(id);
        try assertAllFourRoutesCeiling(gpa, io, backend, 18_000);
        const st = backend.vramStatus().?;
        try std.testing.expect(!st.auto_vram_enabled);
        try std.testing.expectEqual(@as(u64, 2_048), st.moe_min_mib);
        try std.testing.expectEqual(@as(u64, 1_024), st.kv_hot_min_mib);
        try std.testing.expectEqual(@as(u64, 8_192), st.max_pinned_mib);
        try std.testing.expectEqual(vram_arbiter.ResourceMode.pinned, st.resources[@backingInt(vram_arbiter.ResourceId.audio_tts)].mode);
        try std.testing.expectEqual(vram_arbiter.ResourceMode.ephemeral, st.resources[@backingInt(vram_arbiter.ResourceId.vision_vit)].mode);
        try std.testing.expect(st.resources[@backingInt(vram_arbiter.ResourceId.vision_vit)].registered);
    }

    // Unload: live card VRAM drops back to 2063, vision.vit is unregistered & cold with 0 pinned MiB (#190),
    // and ceiling 18000 + modes still hold (#191)!
    card.used_mib = 2_063;
    try backend.unloadModel(null, false);
    try assertAllFourRoutesCeiling(gpa, io, backend, 18_000);
    const st_unloaded = backend.vramStatus().?;
    try std.testing.expectEqual(@as(u64, 2_063), st_unloaded.card_used_mib);
    try std.testing.expectEqual(@as(u64, 2_063), st_unloaded.other_vram_mib);
    const vis = st_unloaded.resources[@backingInt(vram_arbiter.ResourceId.vision_vit)];
    try std.testing.expect(!vis.registered);
    try std.testing.expectEqual(vram_arbiter.Residency.cold, vis.state);
    try std.testing.expectEqual(@as(u64, 0), vis.vram_bytes);
    try std.testing.expectEqual(@as(u64, 0), vis.pinned_bytes);
    try std.testing.expectEqual(@as(u64, 0), st_unloaded.total_pinned_mib);
    try std.testing.expectEqual(vram_arbiter.ResourceMode.ephemeral, vis.mode);

    // Failed load must also preserve the live ceiling and all bounds.
    lctx.fail = true;
    try std.testing.expectError(error.LoadFailed, backend.loadModel("qwen4-35b-a3b"));
    try assertAllFourRoutesCeiling(gpa, io, backend, 18_000);
    lctx.fail = false;

    // Lowered-limit refusal: load qwen4 first, then try to swap to a model needing 16900 MiB under 12000 MiB limit.
    // Must refuse with VramLimitExceeded naming limit + need, and leave qwen4 loaded untouched (#191)!
    try backend.loadModel("qwen4-35b-a3b");
    _ = backend.applyVramPolicy(.{ .ceiling_mib = 12_000 });
    card.used_mib = 2_000;
    mgr.test_preset_min_vram_mib = 16_900;
    try std.testing.expectError(error.VramLimitExceeded, backend.loadModel("muse-glimmer-1.5-30b"));
    try std.testing.expectEqualStrings("qwen4-35b-a3b", mgr.activeModelId().?);
    const ref = backend.lastVramLoadRefusal() orelse return error.TestUnexpectedResult;
    var msg_buf: [320]u8 = undefined;
    const msg = ref.formatMessage(&msg_buf);
    try std.testing.expect(std.mem.find(u8, msg, "12000 MiB") != null);
    try std.testing.expect(std.mem.find(u8, msg, "16900 MiB") != null);
    try assertAllFourRoutesCeiling(gpa, io, backend, 12_000);
}

test "standalone SingleSlotBase without daemon keeps --vram-ceiling and restores MemInfoHook on detach (#190, #191)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Standalone (ext_arbiter == null) uses configured vram_ceiling_mib (e.g. --vram-ceiling 19500).
    const name1 = try gpa.dupe(u8, "standalone-model");
    var standalone = backend_drivers.SingleSlotBase.init(
        gpa,
        io,
        .{ .handle = undefined },
        false,
        name1,
        19_500,
        22_528,
        true,
        null,
    );
    defer standalone.deinitResources("test");
    try std.testing.expectEqual(@as(u64, 19_500), standalone.liveCeilingMib());
    try std.testing.expect(standalone.liveAutoVram());

    // 2. Attached to daemon arbiter: preserves daemon ceiling, restores daemon MemInfoHook, and unregisters .vision on detach!
    var daemon_arb = vram_arbiter.VramArbiter.init(io, 22_000);
    daemon_arb.configureAutoVram(true, 17_200, 22_528, 512, 2_000);
    const DaemonCard = struct {
        calls: u32 = 0,
        fn query(raw: *anyopaque) ?vram_arbiter.CardMemSample {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            return .{ .used_mib = 2_100, .total_mib = 24_122 };
        }
    };
    var dcard: DaemonCard = .{};
    daemon_arb.setMemInfoHook(.{ .ctx = &dcard, .queryFn = DaemonCard.query });

    const name2 = try gpa.dupe(u8, "attached-model");
    var attached = backend_drivers.SingleSlotBase.init(
        gpa,
        io,
        .{ .handle = undefined },
        false,
        name2,
        22_000,
        22_528,
        true,
        &daemon_arb,
    );
    defer attached.deinitResources("test");
    attached.registerEphemeralVision(256 << 20);
    attached.attachMemInfoHook();
    try std.testing.expectEqual(@as(u64, 17_200), attached.liveCeilingMib());
    try std.testing.expect(daemon_arb.statusSnapshot().resources[@backingInt(vram_arbiter.ResourceId.vision_vit)].registered);

    // Detach restores daemon's MemInfoHook and unregisters .vision!
    attached.detachArbiterHooks(false);
    const st = daemon_arb.statusSnapshot();
    try std.testing.expect(!st.resources[@backingInt(vram_arbiter.ResourceId.vision_vit)].registered);
    try std.testing.expectEqual(@as(u64, 2_100), st.card_used_mib);
    try std.testing.expect(dcard.calls >= 1);
}
