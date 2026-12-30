//! Deterministic CPU-only unit tests for `VramArbiter v2` (`#88`).

const std = @import("std");
const cuda = @import("cuda");
const vision = @import("vision");
const vram_arbiter = @import("vram_arbiter.zig");

const VramArbiter = vram_arbiter.VramArbiter;
const ResourceId = vram_arbiter.ResourceId;
const Residency = vram_arbiter.Residency;
const CardMemSample = vram_arbiter.CardMemSample;

const MockCard = struct {
    total_mib: u64 = 24_576,
    external_mib: u64 = 1_500,
    moe_mib: u64 = 16_640,
    max_moe_mib: u64 = 16_640,
    moe_hit_rate: f64 = 0.995,
    kv_mib: u64 = 2_000,
    aux_vram_mib: [ResourceId.count]u64 = @splat(0),
    last_sync: bool = false,

    fn usedMib(self: *const MockCard) u64 {
        var sum = self.external_mib + self.moe_mib + self.kv_mib;
        for (self.aux_vram_mib) |v| sum += v;
        return sum;
    }

    fn queryMem(raw: *anyopaque) ?CardMemSample {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        return .{ .used_mib = m.usedMib(), .total_mib = m.total_mib };
    }

    fn currentMoe(raw: *anyopaque) u64 {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        return m.moe_mib;
    }

    fn setMoe(raw: *anyopaque, target_mib: u64, sync: bool) void {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        m.moe_mib = @min(m.max_moe_mib, target_mib);
        m.last_sync = sync;
    }

    fn hitRate(raw: *anyopaque) f64 {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        return m.moe_hit_rate;
    }

    fn currentKv(raw: *anyopaque) u64 {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        return m.kv_mib;
    }

    fn setKv(raw: *anyopaque, target_mib: u64) void {
        const m: *MockCard = @ptrCast(@alignCast(raw));
        m.kv_mib = target_mib;
    }
};

test "VramArbiter v2 zero split-brain: external desktop VRAM spike blocks over-ceiling MoE restore" {
    var card: MockCard = .{ .external_mib = 2_000, .moe_mib = 16_640, .kv_mib = 2_000 };
    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.setMemInfoHook(.{ .ctx = &card, .queryFn = MockCard.queryMem });
    arb.setElasticHook(.{
        .ctx = &card,
        .currentMoeMib = MockCard.currentMoe,
        .setMoeMib = MockCard.setMoe,
        .hitRateFn = MockCard.hitRate,
        .slab_bytes = 104 << 20,
        .max_moe_mib = 16_640,
    });
    arb.setKvElasticHook(.{
        .ctx = &card,
        .currentKvMib = MockCard.currentKv,
        .setKvMib = MockCard.setKv,
    });
    arb.kv_hot_min_mib = 1_000;
    arb.register(.vision, .{ .initial_state = .pinned_host, .pinned_bytes = 454 << 20, .idle_ttl_ms = 0 });

    const l = arb.acquire(.vision, 2_000 << 20, 1_000);
    try std.testing.expect(l.granted);
    card.aux_vram_mib[@backingInt(ResourceId.vision_vit)] = 2_000;
    try std.testing.expect(card.usedMib() <= 22_000);

    card.external_mib += 3_000;

    card.aux_vram_mib[@backingInt(ResourceId.vision_vit)] = 0;
    arb.release(l, false, 1_500);
    try std.testing.expect(card.usedMib() <= 22_000);
}

test "VramArbiter v2 eviction cascade: MoE knee -> GDSF discrete -> MoE floor -> streaming fallback" {
    const AuxMock = struct {
        card: *MockCard,
        rid: ResourceId,
        evicts: u32 = 0,
        fn onEvict(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.card.aux_vram_mib[@backingInt(self.rid)] = 0;
            self.evicts += 1;
        }
    };

    var card: MockCard = .{ .external_mib = 4_000, .moe_mib = 16_640, .kv_mib = 1_000 };
    var stt_m: AuxMock = .{ .card = &card, .rid = .audio_stt };
    var tts_m: AuxMock = .{ .card = &card, .rid = .audio_tts };

    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.moe_min_mib = 10_000;
    arb.setMemInfoHook(.{ .ctx = &card, .queryFn = MockCard.queryMem });
    arb.setElasticHook(.{
        .ctx = &card,
        .currentMoeMib = MockCard.currentMoe,
        .setMoeMib = MockCard.setMoe,
        .hitRateFn = MockCard.hitRate,
        .slab_bytes = 104 << 20,
        .max_moe_mib = 16_640,
    });
    arb.setKvElasticHook(.{
        .ctx = &card,
        .currentKvMib = MockCard.currentKv,
        .setKvMib = MockCard.setKv,
    });
    arb.kv_hot_min_mib = 1_000;
    arb.registerResource(.audio_stt, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 500 << 20,
        .idle_ttl_ms = 60_000,
        .reload_cost_ms = 20.0,
        .evict_ctx = &stt_m,
        .evictFn = AuxMock.onEvict,
    });
    arb.registerResource(.audio_tts, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 800 << 20,
        .idle_ttl_ms = 60_000,
        .reload_cost_ms = 300.0,
        .evict_ctx = &tts_m,
        .evictFn = AuxMock.onEvict,
    });
    arb.registerResource(.audio_jev, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 680 << 20,
        .streaming_fallback_bytes = 120 << 20,
    });

    const ls = arb.acquireResource(.audio_stt, 1_000 << 20, 1_000);
    try std.testing.expect(ls.granted);
    card.aux_vram_mib[@backingInt(ResourceId.audio_stt)] = 1_000;
    arb.release(ls, true, 1_100);

    const lt = arb.acquireResource(.audio_tts, 1_000 << 20, 1_200);
    try std.testing.expect(lt.granted);
    card.aux_vram_mib[@backingInt(ResourceId.audio_tts)] = 1_000;
    arb.release(lt, true, 1_300);

    card.moe_hit_rate = 0.90;
    const li = arb.acquireResource(.image_dit, 4_500 << 20, 2_000);
    try std.testing.expect(li.granted);
    try std.testing.expectEqual(@as(u32, 1), stt_m.evicts);
    card.aux_vram_mib[@backingInt(ResourceId.image_dit)] = 4_500;
    try std.testing.expect(card.usedMib() <= 22_000);
    try std.testing.expect(card.moe_mib >= arb.moe_min_mib);

    arb.setResourceMode(.audio_tts, .pinned);
    card.moe_mib = arb.moe_min_mib;
    card.external_mib = 22_000 - card.moe_mib - card.kv_mib - 4_500 - 300;
    card.aux_vram_mib[@backingInt(ResourceId.audio_tts)] = 0;
    const lj = arb.acquireResource(.audio_jev, 800 << 20, 2_500);
    try std.testing.expect(lj.granted);
    try std.testing.expect(lj.streaming_fallback);
    try std.testing.expectEqual(@as(u64, 120 << 20), lj.requested_bytes);
}

test "VramArbiter v2 global pinned RAM budget evicts lowest-GDSF resource with hysteresis" {
    const PinMock = struct {
        pin_evicts: u32 = 0,
        fn onEvictPinned(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.pin_evicts += 1;
        }
    };
    var m1: PinMock = .{};
    var m2: PinMock = .{};

    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.setBounds(null, null, null, 2_000, null);
    arb.pinned_hysteresis_mib = 500;

    arb.registerResource(.audio_stt, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 1_200 << 20,
        .reload_cost_ms = 10.0,
        .evict_ctx = &m1,
        .evictPinnedFn = PinMock.onEvictPinned,
    });
    arb.registerResource(.audio_tts, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 1_200 << 20,
        .reload_cost_ms = 200.0,
        .evict_ctx = &m2,
        .evictPinnedFn = PinMock.onEvictPinned,
    });

    try std.testing.expectEqual(@as(u32, 1), m1.pin_evicts);
    try std.testing.expectEqual(@as(u32, 0), m2.pin_evicts);
    const st = arb.statusSnapshot();
    try std.testing.expectEqual(Residency.cold, st.resources[@backingInt(ResourceId.audio_stt)].state);
    try std.testing.expectEqual(Residency.pinned_host, st.resources[@backingInt(ResourceId.audio_tts)].state);
    try std.testing.expectEqual(@as(u64, 1_200), st.total_pinned_mib);
}

test "VramArbiter v2 voice preset preloads audio.tts on audio.stt done and credits prefetch hit" {
    const PreloadMock = struct {
        preloads: u32 = 0,
        fn onPreload(raw: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.preloads += 1;
            return true;
        }
    };
    var tts_p: PreloadMock = .{};
    var arb = VramArbiter.init(std.testing.io, 22_000);
    try std.testing.expect(arb.applyPreset("voice"));
    arb.registerResource(.audio_tts, .{
        .initial_state = .pinned_host,
        .mode = .pinned,
        .pinned_bytes = 750 << 20,
        .typical_vram_bytes = 750 << 20,
        .evict_ctx = &tts_p,
        .preloadFn = PreloadMock.onPreload,
    });

    arb.onStageEvent(.audio_stt, .done, 1.0, 1_000);
    try std.testing.expectEqual(@as(u32, 1), tts_p.preloads);
    try std.testing.expectEqual(Residency.reclaimable, arb.statusSnapshot().resources[@backingInt(ResourceId.audio_tts)].state);

    const lt = arb.acquireResource(.audio_tts, 750 << 20, 1_050);
    try std.testing.expect(lt.granted);
    const st = arb.statusSnapshot();
    try std.testing.expectEqual(@as(u64, 1), st.prefetch_hits);
    try std.testing.expectEqual(@as(u64, 1), st.resources[@backingInt(ResourceId.audio_tts)].total_reloads);
}

test "VramArbiter v2 sovereign tickAutoVram shrinks on spike and regrows after cooldown" {
    var card: MockCard = .{ .external_mib = 2_000, .moe_mib = 16_640, .kv_mib = 2_000 };
    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.setMemInfoHook(.{ .ctx = &card, .queryFn = MockCard.queryMem });
    arb.setElasticHook(.{
        .ctx = &card,
        .currentMoeMib = MockCard.currentMoe,
        .setMoeMib = MockCard.setMoe,
        .hitRateFn = MockCard.hitRate,
        .slab_bytes = 104 << 20,
        .max_moe_mib = 16_640,
    });
    arb.setKvElasticHook(.{
        .ctx = &card,
        .currentKvMib = MockCard.currentKv,
        .setKvMib = MockCard.setKv,
    });
    arb.kv_hot_min_mib = 1_000;
    arb.configureAutoVram(true, 22_000, 22_528, 520, 2_000);

    card.external_mib = 5_000;
    const t1 = arb.tickAutoVram(1_000);
    try std.testing.expect(t1.shrunk_moe);
    try std.testing.expect(card.usedMib() <= 22_000);

    card.external_mib = 2_000;
    const t2 = arb.tickAutoVram(2_000);
    try std.testing.expect(!t2.grew_moe);

    const t3 = arb.tickAutoVram(4_100);
    try std.testing.expect(t3.grew_moe);
    try std.testing.expect(t3.new_moe_mib > t1.new_moe_mib);
    try std.testing.expect(card.usedMib() <= 22_000);
}

test "VramArbiter #174: detach clears stale elastic/dense slots and accounts for card_used_mib across 3 states" {
    const MockEnv = struct {
        card: MockCard = .{ .external_mib = 1_667, .moe_mib = 0, .kv_mib = 0 },
        dense_vram_mib: u64 = 0,
        dense_host_mib: u64 = 0,
        moe_host_mib: u64 = 0,
        kv_vram_mib: u64 = 0,
        kv_host_mib: u64 = 0,
        ram_used_mib: u64 = 18_400,
        ram_total_mib: u64 = 65_536,

        fn queryMem(raw: *anyopaque) ?CardMemSample {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const sum = self.card.usedMib() + self.dense_vram_mib + self.kv_vram_mib;
            return .{ .used_mib = sum, .total_mib = self.card.total_mib };
        }
        fn queryRam(raw: *anyopaque) vram_arbiter.RamInfoSample {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return .{ .used_mib = self.ram_used_mib, .total_mib = self.ram_total_mib };
        }
        fn queryFootprint(raw: *anyopaque) vram_arbiter.LlmFootprint {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return .{
                .dense_vram_mib = self.dense_vram_mib,
                .dense_host_mib = self.dense_host_mib,
                .moe_host_mib = self.moe_host_mib,
                .kv_vram_mib = self.kv_vram_mib,
                .kv_host_mib = self.kv_host_mib,
            };
        }
        fn sumAccounted(st: vram_arbiter.StatusSnapshot) u64 {
            var s: u64 = 0;
            for (st.resources) |r| s += r.vram_bytes >> 20;
            return s;
        }
    };

    var env: MockEnv = .{};
    var arb = VramArbiter.init(std.testing.io, 22_000);
    arb.setMemInfoHook(.{ .ctx = &env, .queryFn = MockEnv.queryMem });
    arb.setRamInfoHook(.{ .ctx = &env, .queryFn = MockEnv.queryRam });

    // State 1: Empty (no model loaded).
    const st_empty = arb.statusSnapshotAt(1_000);
    try std.testing.expectEqual(@as(u64, 1_667), st_empty.card_used_mib);
    try std.testing.expectEqual(@as(u64, 1_667), st_empty.other_vram_mib);
    try std.testing.expectEqual(@as(u64, 18_400), st_empty.ram_used_mib);
    try std.testing.expectEqual(@as(u64, 65_536), st_empty.ram_total_mib);
    try std.testing.expect(st_empty.activeModel() == null);
    try std.testing.expect(st_empty.loadingModel() == null);
    try std.testing.expectEqual(st_empty.card_used_mib, MockEnv.sumAccounted(st_empty) + st_empty.other_vram_mib);

    // State 2: Chat MoE + dense + host copies loaded.
    env.card.moe_mib = 12_000;
    env.dense_vram_mib = 3_200;
    env.kv_vram_mib = 1_100;
    env.moe_host_mib = 16_640;
    env.kv_host_mib = 4_096;
    arb.setModelState("qwen4-35b-a3b", null);
    arb.setElasticHook(.{
        .ctx = &env.card,
        .currentMoeMib = MockCard.currentMoe,
        .setMoeMib = MockCard.setMoe,
        .slab_bytes = 104 << 20,
        .max_moe_mib = 16_640,
    });
    arb.setLlmFootprintHook(.{ .ctx = &env, .queryFn = MockEnv.queryFootprint });

    const st_chat = arb.statusSnapshotAt(2_000);
    try std.testing.expectEqualStrings("qwen4-35b-a3b", st_chat.activeModel().?);
    try std.testing.expectEqual(@as(u64, 12_000 << 20), st_chat.resources[@backingInt(ResourceId.llm_moe)].vram_bytes);
    try std.testing.expectEqual(@as(u64, 16_640 << 20), st_chat.resources[@backingInt(ResourceId.llm_moe)].pinned_bytes);
    try std.testing.expectEqual(@as(u64, 3_200 << 20), st_chat.resources[@backingInt(ResourceId.llm_dense)].vram_bytes);
    try std.testing.expectEqual(@as(u64, 1_100 << 20), st_chat.resources[@backingInt(ResourceId.llm_kv_hot)].vram_bytes);
    try std.testing.expectEqual(@as(u64, 4_096 << 20), st_chat.resources[@backingInt(ResourceId.llm_kv_hot)].pinned_bytes);
    try std.testing.expectEqual(@as(u64, 1_667), st_chat.other_vram_mib);
    try std.testing.expectEqual(st_chat.card_used_mib, MockEnv.sumAccounted(st_chat) + st_chat.other_vram_mib);

    // State 3: Image DiT active during chat.
    arb.registerResource(.image_dit, .{ .initial_state = .cold, .idle_ttl_ms = 0 });
    const l_img = arb.acquireResource(.image_dit, 4_000 << 20, 3_000);
    try std.testing.expect(l_img.granted);
    env.card.aux_vram_mib[@backingInt(ResourceId.image_dit)] = 4_000;
    const st_img = arb.statusSnapshotAt(3_100);
    try std.testing.expectEqual(st_img.card_used_mib, MockEnv.sumAccounted(st_img) + st_img.other_vram_mib);
    try std.testing.expectEqual(@as(u64, 1_667), st_img.other_vram_mib);
    env.card.aux_vram_mib[@backingInt(ResourceId.image_dit)] = 0;
    arb.release(l_img, false, 3_500);

    // Detach / unload: NO stale llm.moe, llm.kv_hot, or llm.dense VRAM remains!
    env.card.moe_mib = 0;
    env.dense_vram_mib = 0;
    env.kv_vram_mib = 0;
    arb.setElasticHook(null);
    arb.setKvElasticHook(null);
    arb.setLlmFootprintHook(null);
    arb.setModelState(null, null);

    const st_unloaded = arb.statusSnapshotAt(4_000);
    for ([_]ResourceId{ .llm_moe, .llm_kv_hot, .llm_dense }) |rid| {
        const slot = st_unloaded.resources[@backingInt(rid)];
        try std.testing.expect(!slot.registered);
        try std.testing.expectEqual(Residency.cold, slot.state);
        try std.testing.expectEqual(@as(u64, 0), slot.vram_bytes);
        try std.testing.expectEqual(@as(u64, 0), slot.pinned_bytes);
    }
    try std.testing.expectEqual(@as(u64, 1_667), st_unloaded.other_vram_mib);
    try std.testing.expectEqual(st_unloaded.card_used_mib, MockEnv.sumAccounted(st_unloaded) + st_unloaded.other_vram_mib);
}

test "VramArbiter #174: transition event causes, TTL countdown, and ring overflow" {
    const preload_mock = struct {
        fn onPreload(_: *anyopaque) bool {
            return true;
        }
    };
    var dummy_ctx: u8 = 0;
    var arb = VramArbiter.init(std.testing.io, 22_000);

    arb.registerResource(.audio_tts, .{
        .initial_state = .pinned_host,
        .pinned_bytes = 500 << 20,
        .typical_vram_bytes = 500 << 20,
        .idle_ttl_ms = 60_000,
        .evict_ctx = &dummy_ctx,
        .preloadFn = preload_mock.onPreload,
    });

    // 1. Preload -> cause = .preload
    try std.testing.expect(arb.preloadResource(.audio_tts, 1_000));
    // 2. Acquire -> cause = .request
    const l = arb.acquireResource(.audio_tts, 500 << 20, 2_000);
    try std.testing.expect(l.granted);
    // While active lease is held, expires_in_ms must be null.
    const st_active = arb.statusSnapshotAt(5_000);
    try std.testing.expectEqual(@as(?u64, 3_000), st_active.resources[@backingInt(ResourceId.audio_tts)].last_used_ms_ago);
    try std.testing.expect(st_active.resources[@backingInt(ResourceId.audio_tts)].expires_in_ms == null);

    // 3. Release with stay_resident=true -> TTL countdown starts (60_000 ms from t=10_000).
    arb.release(l, true, 10_000);
    const st_ttl = arb.statusSnapshotAt(30_000);
    try std.testing.expectEqual(@as(?u64, 20_000), st_ttl.resources[@backingInt(ResourceId.audio_tts)].last_used_ms_ago);
    try std.testing.expectEqual(@as(?u64, 40_000), st_ttl.resources[@backingInt(ResourceId.audio_tts)].expires_in_ms);

    // 4. Expire TTL -> cause = .idle_ttl
    try std.testing.expectEqual(@as(u32, 1), arb.tickEvictions(75_000));

    // 5. Swap detach -> cause = .swap; normal unload -> cause = .unload
    var card: MockCard = .{ .moe_mib = 8_000 };
    arb.setSwapInProgress(true);
    arb.setElasticHook(.{
        .ctx = &card,
        .currentMoeMib = MockCard.currentMoe,
        .setMoeMib = MockCard.setMoe,
        .slab_bytes = 104 << 20,
    });
    arb.setElasticHook(null);
    arb.setSwapInProgress(false);
    arb.setElasticHook(.{
        .ctx = &card,
        .currentMoeMib = MockCard.currentMoe,
        .setMoeMib = MockCard.setMoe,
        .slab_bytes = 104 << 20,
    });
    arb.setElasticHook(null);

    var evs: [64]vram_arbiter.VramEvent = undefined;
    const r = arb.readEventsAfter(0, &evs);
    try std.testing.expectEqual(@as(usize, 7), r.count);
    try std.testing.expectEqual(vram_arbiter.EventCause.preload, evs[0].cause);
    try std.testing.expectEqual(vram_arbiter.EventCause.request, evs[1].cause);
    try std.testing.expectEqual(vram_arbiter.EventCause.idle_ttl, evs[2].cause);
    try std.testing.expectEqual(vram_arbiter.EventCause.swap, evs[3].cause);
    try std.testing.expectEqual(vram_arbiter.EventCause.swap, evs[4].cause);
    try std.testing.expectEqual(vram_arbiter.EventCause.request, evs[5].cause);
    try std.testing.expectEqual(vram_arbiter.EventCause.unload, evs[6].cause);
}

test "VramArbiter setGrowHold inhibits MoE regrowth between stages while still allowing shrink (#183)" {
    const io = std.testing.io;
    var arb = VramArbiter.init(io, 22_000);
    arb.configureAutoVram(true, 22_000, 22_000, 520, 100);

    const HoldMockCard = struct {
        moe_mib: u64 = 12_000,
        other_mib: u64 = 4_000,
        grow_count: u32 = 0,
        shrink_count: u32 = 0,
        fn curMoe(raw: *anyopaque) u64 {
            return (@as(*@This(), @ptrCast(@alignCast(raw)))).moe_mib;
        }
        fn setMoe(raw: *anyopaque, target: u64, _: bool) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (target > self.moe_mib) self.grow_count += 1;
            if (target < self.moe_mib) self.shrink_count += 1;
            self.moe_mib = target;
        }
        fn queryCard(raw: *anyopaque) ?vram_arbiter.CardMemSample {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return .{ .used_mib = self.moe_mib + self.other_mib, .total_mib = 24_576 };
        }
    };
    var card: HoldMockCard = .{};
    arb.setMemInfoHook(.{ .ctx = &card, .queryFn = HoldMockCard.queryCard });
    arb.setElasticHook(.{
        .ctx = &card,
        .max_moe_mib = 16_000,
        .slab_bytes = 104 << 20,
        .currentMoeMib = HoldMockCard.curMoe,
        .setMoeMib = HoldMockCard.setMoe,
    });
    arb.register(.image_gen, .{ .initial_state = .cold, .mode = .ephemeral });

    const hook = arb.asResourceHook(.image_gen);
    // Hold MoE regrowth across an image generation job:
    hook.setGrowHold(true);
    // Stage 1: acquire & release -> MoE must NOT regrow!
    try std.testing.expect(hook.acquire(8_000 << 20));
    hook.release(false);
    const moe_after_s1 = card.moe_mib;
    try std.testing.expectEqual(@as(u32, 0), card.grow_count);

    // Periodic auto-vram ticks while hold is active: low card usage MUST NOT grow MoE!
    const t1 = arb.tickAutoVram(1_000);
    const t2 = arb.tickAutoVram(5_000);
    try std.testing.expect(!t1.grew_moe and !t2.grew_moe);
    try std.testing.expectEqual(moe_after_s1, card.moe_mib);
    try std.testing.expectEqual(@as(u32, 0), card.grow_count);

    // Pressure spike over ceiling while hold is active: MoE STILL shrinks safely!
    card.other_mib = 18_000;
    const t3 = arb.tickAutoVram(6_000);
    try std.testing.expect(t3.shrunk_moe);
    try std.testing.expect(card.moe_mib < moe_after_s1);

    // Releasing hold when card is quiet allows MoE to regrow cleanly ONCE!
    card.other_mib = 4_000;
    hook.setGrowHold(false);
    try std.testing.expect(card.grow_count >= 1);
    try std.testing.expect(card.moe_mib > moe_after_s1);
}

test "unregister(.vision) clears pinned_host, emits unload EventRing transition, and preserves mode override (#190, #191)" {
    const io = std.testing.io;
    var arb = VramArbiter.init(io, 22_000);
    arb.setResourceMode(.vision_vit, .off);
    arb.register(.vision, .{
        .initial_state = .pinned_host,
        .mode = .ephemeral,
        .pinned_bytes = 454 << 20,
        .idle_ttl_ms = 0,
    });

    const before = arb.statusSnapshot();
    const vis_before = before.resources[@backingInt(ResourceId.vision_vit)];
    try std.testing.expect(vis_before.registered);
    try std.testing.expectEqual(Residency.pinned_host, vis_before.state);
    try std.testing.expectEqual(vram_arbiter.ResourceMode.off, vis_before.mode);
    try std.testing.expectEqual(@as(u64, 454), before.total_pinned_mib);

    arb.unregister(.vision);
    const after = arb.statusSnapshot();
    const vis_after = after.resources[@backingInt(ResourceId.vision_vit)];
    try std.testing.expect(!vis_after.registered);
    try std.testing.expectEqual(Residency.cold, vis_after.state);
    try std.testing.expectEqual(@as(u64, 0), vis_after.pinned_bytes);
    try std.testing.expectEqual(@as(u64, 0), after.total_pinned_mib);
    try std.testing.expectEqual(vram_arbiter.ResourceMode.off, vis_after.mode);

    var evs: [8]vram_arbiter.VramEvent = undefined;
    const rd = arb.readEventsAfter(0, &evs);
    try std.testing.expect(rd.count >= 1);
    const last = evs[rd.count - 1];
    try std.testing.expectEqual(ResourceId.vision_vit, last.resource);
    try std.testing.expectEqual(Residency.pinned_host, last.from);
    try std.testing.expectEqual(Residency.cold, last.to);
    try std.testing.expectEqual(vram_arbiter.EventCause.unload, last.cause);
}

test "all four vision callers borrow total need + margin and obtain enough room at 0, 100, 400, 1000 MiB free (#208)" {
    const io = std.testing.io;
    const ceiling_mib: u64 = 23_098;
    const ceiling_bytes: u64 = ceiling_mib << 20;

    const probe_adapter = struct {
        fn usedBytes(raw: ?*anyopaque) cuda.Error!u64 {
            const card: *MockCard = @ptrCast(@alignCast(raw.?));
            return card.usedMib() << 20;
        }
        fn checkCeiling(raw: ?*anyopaque, ceil_b: u64, need_b: u64) cuda.transfer.CeilingError!void {
            const card: *MockCard = @ptrCast(@alignCast(raw.?));
            if ((card.usedMib() << 20) + need_b > ceil_b) return error.VramLimitExceeded;
        }
    };

    const Caller = struct {
        name: []const u8,
        need_mib: u64,
        margin_mib: u64,
        acquireFn: *const fn (u64, u64, ?cuda.transfer.ResourceHook, cuda.transfer.CardVramProbe) cuda.transfer.CeilingError!bool,
    };

    const callers = [_]Caller{
        .{ .name = "encoder", .need_mib = 900, .margin_mib = vision.VisionEncoder.vram_safety_margin_bytes >> 20, .acquireFn = vision.VisionEncoder.acquireVramRoomWithProbe },
        .{ .name = "pixtral", .need_mib = 280, .margin_mib = vision.PixtralEncoder.vram_safety_margin_bytes >> 20, .acquireFn = vision.PixtralEncoder.acquireVramRoomWithProbe },
        .{ .name = "nvdec", .need_mib = 420, .margin_mib = vision.NvdecSession.vram_safety_margin_bytes >> 20, .acquireFn = vision.NvdecSession.acquireVramRoomWithProbe },
        .{ .name = "ofa", .need_mib = 350, .margin_mib = vision.OfaSession.vram_safety_margin_bytes >> 20, .acquireFn = vision.OfaSession.acquireVramRoomWithProbe },
    };

    for (callers) |caller| {
        for ([_]u64{ 0, 100, 400, 1_000 }) |free_mib| {
            const used_before = ceiling_mib - free_mib;
            const moe_start: u64 = 16_120;
            const kv_start: u64 = 2_000;
            var card: MockCard = .{
                .total_mib = 24_576,
                .external_mib = used_before - moe_start - kv_start,
                .moe_mib = moe_start,
                .max_moe_mib = moe_start,
                .kv_mib = kv_start,
            };
            try std.testing.expectEqual(used_before, card.usedMib());

            var arb = VramArbiter.init(io, ceiling_mib);
            arb.setMemInfoHook(.{ .ctx = &card, .queryFn = MockCard.queryMem });
            arb.setElasticHook(.{
                .ctx = &card,
                .currentMoeMib = MockCard.currentMoe,
                .setMoeMib = MockCard.setMoe,
                .hitRateFn = MockCard.hitRate,
                .slab_bytes = 104 << 20,
                .max_moe_mib = moe_start,
            });
            arb.register(.vision, .{ .initial_state = .pinned_host, .mode = .ephemeral, .pinned_bytes = 454 << 20 });

            const hook = arb.asResourceHook(.vision);
            const probe: cuda.transfer.CardVramProbe = .{
                .ctx = &card,
                .usedBytesFn = probe_adapter.usedBytes,
                .checkCeilingFn = probe_adapter.checkCeiling,
            };

            const borrowed = try caller.acquireFn(ceiling_bytes, caller.need_mib << 20, hook, probe);
            defer if (borrowed) hook.release(false);

            // Obtained room MUST be sufficient to allocate `need_mib` under `ceiling_mib` every time.
            try std.testing.expect(card.usedMib() + caller.need_mib <= ceiling_mib);
            if (free_mib < caller.need_mib + caller.margin_mib) {
                try std.testing.expect(borrowed);
            }
        }
    }

    // Refusal path: when MoE cannot shrink below floor, returns VramLimitExceeded and records exact shortage.
    {
        const free_mib: u64 = 400;
        const used_before = ceiling_mib - free_mib;
        var card: MockCard = .{
            .total_mib = 24_576,
            .external_mib = used_before - 16_120 - 2_000,
            .moe_mib = 16_120,
            .max_moe_mib = 16_120,
            .kv_mib = 2_000,
        };
        var arb = VramArbiter.init(io, ceiling_mib);
        arb.moe_min_mib = 16_120;
        arb.setMemInfoHook(.{ .ctx = &card, .queryFn = MockCard.queryMem });
        arb.setElasticHook(.{
            .ctx = &card,
            .currentMoeMib = MockCard.currentMoe,
            .setMoeMib = MockCard.setMoe,
            .hitRateFn = MockCard.hitRate,
            .slab_bytes = 104 << 20,
            .max_moe_mib = 16_120,
        });
        arb.register(.vision, .{ .initial_state = .pinned_host, .mode = .ephemeral });

        const hook = arb.asResourceHook(.vision);
        const probe: cuda.transfer.CardVramProbe = .{
            .ctx = &card,
            .usedBytesFn = probe_adapter.usedBytes,
            .checkCeilingFn = probe_adapter.checkCeiling,
        };
        try std.testing.expectError(
            error.VramLimitExceeded,
            vision.VisionEncoder.acquireVramRoomWithProbe(ceiling_bytes, 900 << 20, hook, probe),
        );
        const sh = arb.lastShortage() orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(u64, 900 + (vision.VisionEncoder.vram_safety_margin_bytes >> 20)), sh.need_mib);
        try std.testing.expectEqual(free_mib, sh.available_mib);
    }
}

test "VramArbiter respects backend min_headroom_mib and avoids 2s NemoChonk slab-resize thrashing (#210)" {
    const CappedCard = struct {
        total_mib: u64 = 24_576,
        ceiling_mib: u64 = 23_098,
        backend_headroom_mib: u64 = 1_536, // NemoChonk: 896 extra + 640 internal
        base_mib: u64 = 7_308, // desktop + dense + KV
        moe_mib: u64 = 14_254,
        max_moe_mib: u64 = 15_088,
        set_calls: u32 = 0,

        fn usedMib(self: *const @This()) u64 {
            return self.base_mib + self.moe_mib;
        }

        fn queryMem(raw: *anyopaque) ?CardMemSample {
            const c: *@This() = @ptrCast(@alignCast(raw));
            return .{ .used_mib = c.usedMib(), .total_mib = c.total_mib };
        }

        fn currentMoe(raw: *anyopaque) u64 {
            const c: *@This() = @ptrCast(@alignCast(raw));
            return c.moe_mib;
        }

        fn setMoe(raw: *anyopaque, target_mib: u64, _: bool) void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            c.set_calls += 1;
            const max_allowed_moe = (c.ceiling_mib -| c.backend_headroom_mib) -| c.base_mib;
            c.moe_mib = @min(@min(c.max_moe_mib, max_allowed_moe), target_mib);
        }

        fn hitRate(_: *anyopaque) f64 {
            return 0.92;
        }
    };

    var card: CappedCard = .{};
    // Exact live #210 steady state: card_used = 21,562 MiB == ceiling (23,098) - 1,536 MiB.
    try std.testing.expectEqual(@as(u64, 21_562), card.usedMib());

    var arb = VramArbiter.init(std.testing.io, card.ceiling_mib);
    arb.configureAutoVram(true, card.ceiling_mib, 23_610, 520, 2_000);
    arb.setMemInfoHook(.{ .ctx = &card, .queryFn = CappedCard.queryMem });
    arb.setElasticHook(.{
        .ctx = &card,
        .currentMoeMib = CappedCard.currentMoe,
        .setMoeMib = CappedCard.setMoe,
        .hitRateFn = CappedCard.hitRate,
        .slab_bytes = 256 << 20,
        .max_moe_mib = card.max_moe_mib,
        .min_headroom_mib = card.backend_headroom_mib,
    });

    // 10 consecutive ticks spaced 3 s apart: MUST NOT thrash or call setMoeMib at all!
    var t_ms: i64 = 10_000;
    for (0..10) |_| {
        const res = arb.tickAutoVram(t_ms);
        try std.testing.expect(!res.grew_moe);
        try std.testing.expect(!res.shrunk_moe);
        t_ms += 3_000;
    }
    try std.testing.expectEqual(@as(u32, 0), card.set_calls);

    // After a real shrink (e.g. auxiliary engine released VRAM), first tick arms
    // `low_water_since_ms` and the next tick past `vram_grow_cooldown_ms` regrows
    // smoothly up to grow_target (21,562 MiB), then stabilizes with 0 further resizes!
    card.moe_mib = 11_000; // card_used = 18,308 < low_water (21,562 - 1,024 = 20,538)
    const arm = arb.tickAutoVram(t_ms);
    try std.testing.expect(!arm.grew_moe);
    t_ms += 3_000;
    const regrow = arb.tickAutoVram(t_ms);
    try std.testing.expect(regrow.grew_moe);
    try std.testing.expect(card.moe_mib > 11_000);
    try std.testing.expectEqual(card.moe_mib, regrow.new_moe_mib);
    try std.testing.expect(card.usedMib() <= card.ceiling_mib - card.backend_headroom_mib);

    // Keep ticking until fully regrown to the cap, then verify steady-state 0 thrashing!
    for (0..10) |_| {
        t_ms += 3_000;
        _ = arb.tickAutoVram(t_ms);
    }
    const calls_after_regrow = card.set_calls;
    for (0..5) |_| {
        t_ms += 3_000;
        const idle = arb.tickAutoVram(t_ms);
        try std.testing.expect(!idle.grew_moe);
        try std.testing.expect(!idle.shrunk_moe);
    }
    try std.testing.expectEqual(calls_after_regrow, card.set_calls);
}
