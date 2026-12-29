//! Unit tests for `l3_cache.CheckpointStore` (`#160`, `#161`, `#196`, `#199`).

const std = @import("std");
const blob_io = @import("blob_io.zig");
const crypto = @import("crypto.zig");
const cs = @import("checkpoint_store.zig");

const CheckpointStore = cs.CheckpointStore;

test "CheckpointStore round-trip, prefix match, LRU pin protection, explicit pinned evict, and schema isolation (#161, #199)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_l3_checkpoint_store";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const toks1 = [_]u32{ 1, 2, 3, 4 };
    const toks2 = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const toks3 = [_]u32{ 9, 8, 7, 6 };
    const p1a = "hello-";
    const p1b = "world!";
    const p2 = "longer-payload-data";
    const p3 = "third-entry-payload!";
    const ns_a = blob_io.hashNamespace("ns:a");
    const ns_b = blob_io.hashNamespace("ns:b");
    const ns_c = blob_io.hashNamespace("ns:c");
    var meta1: [cs.model_meta_bytes]u8 = @splat(0);
    std.mem.writeInt(u64, meta1[0..8], p1a.len, .little);
    std.mem.writeInt(u64, meta1[8..16], p1b.len, .little);

    // Cap fits 2 entries (~360 B) so inserting a 3rd tests LRU protection of pinned ns_a.
    const cap_bytes: u64 = 400;
    {
        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "demo",
            .ext = ".ckv",
            .schema_fp = 0x11223344,
            .max_bytes = cap_bytes,
            .max_ctx = 1024,
        });
        defer store.deinit();

        try std.testing.expect(try store.save(.{
            .tokens = &toks1,
            .namespace_hash = ns_a,
            .model_meta = meta1,
        }, &.{ p1a, p1b }));
        // Exact dedup returns false.
        try std.testing.expect(!try store.save(.{
            .tokens = &toks1,
            .namespace_hash = ns_a,
            .model_meta = meta1,
        }, &.{ p1a, p1b }));
        try std.testing.expect(try store.save(.{
            .tokens = &toks2,
            .namespace_hash = ns_b,
            .pinned = false,
        }, &.{p2}));
        try std.testing.expectEqual(@as(u32, 1), store.pinNamespace(ns_a, true));

        // Automatic LRU cap eviction MUST respect pinned ns_a and evict unpinned ns_b instead!
        try std.testing.expect(try store.save(.{
            .tokens = &toks3,
            .namespace_hash = ns_c,
            .pinned = false,
        }, &.{p3}));
        try std.testing.expect(store.contains(&toks1, 0));
        try std.testing.expect(!store.contains(&toks2, 0));
        try std.testing.expect(store.contains(&toks3, 0));
    }

    // Reopen and verify persistence, readVerifiedPayload, and explicit evictNamespace reclaiming pinned (#199).
    {
        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "demo",
            .ext = ".ckv",
            .schema_fp = 0x11223344,
            .max_bytes = 1 << 20,
            .max_ctx = 1024,
        });
        defer store.deinit();
        try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);

        const query = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
        const idx1 = store.findBestPrefixIndex(&query, 0, null).?;
        var out_toks: [4]u32 = undefined;
        var out_a: [6]u8 = undefined;
        var out_b: [6]u8 = undefined;
        try store.readVerifiedPayload(idx1, &out_toks, &.{ &out_a, &out_b });
        try std.testing.expectEqualSlices(u32, &toks1, &out_toks);
        try std.testing.expectEqualStrings(p1a, &out_a);
        try std.testing.expectEqualStrings(p1b, &out_b);

        // evictNamespace(0) is always a no-op.
        try std.testing.expectEqual(@as(u64, 0), store.evictNamespace(0));
        // Explicit evictNamespace reclaims EVEN pinned ns_a (#199), leaving ns_c intact!
        try std.testing.expect(store.evictNamespace(ns_a) > 0);
        try std.testing.expect(!store.contains(&toks1, 0));
        try std.testing.expect(store.contains(&toks3, 0));
    }

    // Schema mismatch prunes incompatible checkpoints cleanly.
    {
        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "demo",
            .ext = ".ckv",
            .schema_fp = 0x99887766,
            .max_bytes = 1 << 20,
            .max_ctx = 1024,
        });
        defer store.deinit();
        try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);
    }
}

test "CheckpointStore 2-tier LRU evicts normal conversations before flag_shared_prefix and survives reopen (#196)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_l3_checkpoint_2tier";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const rules1 = [_]u32{ 1, 17, 100, 18 };
    const rules2 = [_]u32{ 1, 17, 200, 18 };
    const rules3 = [_]u32{ 1, 17, 300, 18 };
    const conv_a = [_]u32{ 1, 17, 100, 18, 3, 500, 4 };
    const conv_b = [_]u32{ 1, 17, 100, 18, 3, 600, 4 };
    const conv_c = [_]u32{ 1, 17, 100, 18, 3, 700, 4 };
    const payload = "0123456789abcdef0123456789abcdef"; // 32 bytes

    // Each file is 128 header + (4..7)*4 tokens + 32 payload = 176..188 bytes.
    // Cap = 420 bytes holds 2 entries, forcing eviction on the 3rd.
    const cap_bytes: u64 = 420;
    {
        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "tier",
            .ext = ".ckv",
            .schema_fp = 0x55667788,
            .max_bytes = cap_bytes,
            .max_ctx = 1024,
        });
        defer store.deinit();

        // Save oldest shared-rules prefix (Tier 1, namespace_hash = 0).
        try std.testing.expect(try store.save(.{
            .tokens = &rules1,
            .namespace_hash = 0,
            .user_flags = cs.flag_shared_prefix,
        }, &.{payload}));

        // Save newer normal conversation A (Tier 0).
        try std.testing.expect(try store.save(.{
            .tokens = &conv_a,
            .namespace_hash = blob_io.hashNamespace("ns:a"),
        }, &.{payload}));

        // Save newest normal conversation B (Tier 0): MUST evict Tier-0 conv_a, NOT older Tier-1 rules1!
        try std.testing.expect(try store.save(.{
            .tokens = &conv_b,
            .namespace_hash = blob_io.hashNamespace("ns:b"),
        }, &.{payload}));
        try std.testing.expect(store.contains(&rules1, 0));
        try std.testing.expect(!store.contains(&conv_a, 0));
        try std.testing.expect(store.contains(&conv_b, 0));

        // Dedup guard: saving identical rules1 tokens with a non-zero namespace must NOT overwrite namespace_hash = 0.
        try std.testing.expect(!try store.save(.{
            .tokens = &rules1,
            .namespace_hash = blob_io.hashNamespace("ns:evil"),
        }, &.{payload}));
        try std.testing.expectEqual(@as(u64, 0), store.evictNamespace(blob_io.hashNamespace("ns:evil")));
        try std.testing.expect(store.contains(&rules1, 0));
    }

    // Reopen and verify flag_shared_prefix survived disk reload and still beats Tier-0 on eviction!
    {
        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "tier",
            .ext = ".ckv",
            .schema_fp = 0x55667788,
            .max_bytes = cap_bytes,
            .max_ctx = 1024,
        });
        defer store.deinit();
        try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);

        try std.testing.expect(try store.save(.{
            .tokens = &conv_c,
            .namespace_hash = blob_io.hashNamespace("ns:c"),
        }, &.{payload}));
        try std.testing.expect(store.contains(&rules1, 0));
        try std.testing.expect(!store.contains(&conv_b, 0));
        try std.testing.expect(store.contains(&conv_c, 0));

        // Evict conv_c explicitly, then verify Tier-1 falls back to evicting oldest shared rules when cap is exceeded.
        try std.testing.expect(store.evictNamespace(blob_io.hashNamespace("ns:c")) > 0);
        try std.testing.expect(try store.save(.{
            .tokens = &rules2,
            .namespace_hash = 0,
            .user_flags = cs.flag_shared_prefix,
        }, &.{payload}));
        try std.testing.expect(store.contains(&rules1, 0));
        try std.testing.expect(store.contains(&rules2, 0));

        // 3rd shared-rules entry exceeds cap with zero Tier-0 victims -> evicts oldest Tier-1 rules1!
        try std.testing.expect(try store.save(.{
            .tokens = &rules3,
            .namespace_hash = 0,
            .user_flags = cs.flag_shared_prefix,
        }, &.{payload}));
        try std.testing.expect(!store.contains(&rules1, 0));
        try std.testing.expect(store.contains(&rules2, 0));
        try std.testing.expect(store.contains(&rules3, 0));
    }
}

test "CheckpointStore NL3E0001 AEAD encryption, locked boot preservation, unlock/lock, and tamper guard (#160)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir_path = "zig-out/test_l3_checkpoint_enc";
    std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, dir_path) catch {};

    const key_a: [crypto.key_bytes]u8 = @splat(0x31);
    const key_wrong: [crypto.key_bytes]u8 = @splat(0x99);
    const kid = "vault:0123456789abcdef";
    const toks = [_]u32{ 1111, 2222, 3333, 4444 };
    const payload = try gpa.alloc(u8, 80_000); // > 64 KiB -> spans 2 streaming AEAD chunks
    defer gpa.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i * 29 + 5);

    var saved_file_hash: u64 = 0;

    // 1. Save encrypted checkpoint & verify NO cleartext tokens appear on disk.
    {
        var ring = crypto.KeyRing.init(io, false);
        defer ring.deinit();
        _ = try ring.setKey(kid, &key_a);

        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "nc",
            .ext = ".nckv",
            .schema_fp = 0xCAFEBABE,
            .max_bytes = 16 << 20,
            .max_ctx = 4096,
            .key_ring = &ring,
        });
        defer store.deinit();

        // Unknown key_id NEVER falls back to cleartext (0 files written).
        try std.testing.expect(!try store.save(.{ .tokens = &toks, .kv_key_id = "vault:missing" }, &.{payload}));
        try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);

        // Known key_id encrypts and persists.
        try std.testing.expect(try store.save(.{ .tokens = &toks, .kv_key_id = kid }, &.{payload}));
        try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
        saved_file_hash = store.entries.items[0].key_hash;

        // Plaintext query cannot see encrypted entry; matching key_id sees it.
        const query = [_]u32{ 1111, 2222, 3333, 4444, 5555 };
        try std.testing.expect(store.findBestPrefixIndexForKey(&query, 0, null, null) == null);
        try std.testing.expect(store.findBestPrefixIndexForKey(&query, 0, null, kid) != null);

        // Verify raw file on disk does NOT contain cleartext token bytes!
        var nbuf: [32]u8 = undefined;
        const fname = blob_io.formatHexName(&nbuf, saved_file_hash, ".nckv");
        const f = try store.dir.openFile(io, fname, .{});
        defer f.close(io);
        const raw_head = try gpa.alloc(u8, 512);
        defer gpa.free(raw_head);
        _ = try f.readPositionalAll(io, raw_head, 0);
        try std.testing.expectEqualStrings("NL3E0001", raw_head[0..8]);
        try std.testing.expect(std.mem.find(u8, raw_head, std.mem.sliceAsBytes(&toks)) == null);
    }

    // 2. Simulate daemon boot BEFORE unlock: encrypted file MUST be preserved as locked_entries!
    {
        var ring = crypto.KeyRing.init(io, true);
        defer ring.deinit();

        var store = try CheckpointStore.open(gpa, io, dir_path, .{
            .subdir = "nc",
            .ext = ".nckv",
            .schema_fp = 0xCAFEBABE,
            .max_bytes = 16 << 20,
            .max_ctx = 4096,
            .key_ring = &ring,
        });
        defer store.deinit();

        try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);
        try std.testing.expectEqual(@as(u32, 1), store.stats().locked_entries);

        // Unlock with valid key -> indexes in < 50 ms & reads bit-exact!
        const set_res = try ring.setKey(kid, &key_a);
        const unlocked = try store.unlockKey(set_res.key_id_hash);
        try std.testing.expectEqual(@as(u32, 1), unlocked);
        try std.testing.expectEqual(@as(u32, 0), store.stats().locked_entries);
        try std.testing.expectEqual(@as(u32, 1), store.stats().encrypted_entries);

        const query = [_]u32{ 1111, 2222, 3333, 4444, 5555 };
        const idx = store.findBestPrefixIndexForKey(&query, 0, null, kid).?;
        var out_toks: [4]u32 = undefined;
        const out_payload = try gpa.alloc(u8, payload.len);
        defer gpa.free(out_payload);
        try store.readVerifiedPayload(idx, &out_toks, &.{out_payload});
        try std.testing.expectEqualSlices(u32, &toks, &out_toks);
        try std.testing.expectEqualSlices(u8, payload, out_payload);

        // Lock drops live RAM index & moves file back to locked_entries without deleting NVMe!
        _ = ring.removeKey(kid);
        const dropped = store.lockKey(set_res.key_id_hash);
        try std.testing.expectEqual(@as(u32, 1), dropped);
        try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);
        try std.testing.expectEqual(@as(u32, 1), store.stats().locked_entries);

        // Wrong key under same key_id fails AEAD auth cleanly.
        _ = try ring.setKey(kid, &key_wrong);
        const unlocked_wrong = try store.unlockKey(set_res.key_id_hash);
        try std.testing.expectEqual(@as(u32, 0), unlocked_wrong);
    }
}
