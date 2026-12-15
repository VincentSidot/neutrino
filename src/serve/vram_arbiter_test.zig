//! Deterministic CPU-only unit tests for `VramArbiter v2` (`#88`).

const std = @import("std");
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
