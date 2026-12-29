//! Shared L3 NVMe KV disk-cache engine (`#161`) used across Qwen4, NemoChonk,
//! and Muse-Glimmer.
//!
//! - `blob_io.zig`: unified `Stats`, atomic scatter-gather `.tmp` + POSIX `rename`
//!   writes, positional reads, `Wyhash` streaming, hex naming, namespace hashing,
//!   and in-place flag patching (single seam for `#160` streaming AEAD encryption).
//! - `checkpoint_store.zig`: generic zero-copy scatter-gather session checkpoint
//!   store (`NL3C0001`) shared by NemoChonk and Muse-Glimmer.

/// Shared atomic scatter-gather file I/O, hashing, and telemetry primitives.
pub const blob_io = @import("blob_io.zig");
/// Streaming `Aegis256` AEAD encryption, keyed Merkle hashing, and daemon `KeyRing` (`#160`).
pub const crypto = @import("crypto.zig");
/// Generic session-checkpoint L3 NVMe cold store (`NL3C0001` / `NL3E0001`).
pub const checkpoint_store = @import("checkpoint_store.zig");
/// Prefix-local multimodal vision hashing and boundary matching (`#193`).
pub const vision_prefix = @import("vision_prefix.zig");

/// Errors returned by L3 NVMe disk cache operations.
pub const Error = blob_io.Error;
/// Unified live telemetry snapshot for `/v1/cache/stats` & `/health`.
pub const Stats = blob_io.Stats;
/// Generic session-checkpoint cold store.
pub const CheckpointStore = checkpoint_store.CheckpointStore;
/// Thread-safe daemon-scoped L3 key ring (`#160`).
pub const KeyRing = crypto.KeyRing;
/// Prefix-local vision matcher across live/RAM/disk prefix stores (`#193`).
pub const VisionPrefixQuery = vision_prefix.VisionPrefixQuery;
/// Cumulative vision hash checkpoint at a complete image boundary (`#193`).
pub const ImageBoundary = vision_prefix.ImageBoundary;

/// Hashes a user-provided namespace string into a non-zero `u64` (`0` = default).
pub const hashNamespace = blob_io.hashNamespace;
/// Formats a 64-bit hash key as `<16-lowercase-hex><ext>` into `buf`.
pub const formatHexName = blob_io.formatHexName;
/// Returns current real wall-clock timestamp in milliseconds.
pub const nowWallMs = blob_io.nowWallMs;

/// Returns the length of the longest common prefix of two token-ID slices (`#167`).
pub fn longestCommonPrefix(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return i;
}

test {
    _ = blob_io;
    _ = crypto;
    _ = checkpoint_store;
    _ = @import("checkpoint_store_test.zig");
    _ = vision_prefix;
    try @import("std").testing.expectEqual(@as(usize, 3), longestCommonPrefix(&.{ 1, 2, 3, 4 }, &.{ 1, 2, 3, 9 }));
    try @import("std").testing.expectEqual(@as(usize, 0), longestCommonPrefix(&.{1}, &.{}));
}
