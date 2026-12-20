//! CUDA Graph cache for Muse-Glimmer-1.5-30B `W=1` decode and `W=2..16` DFlash-2 verify (`#157`).
//!
//! Captures the entire 52-layer transformer + LM head + softcap + argmax launch sequence into
//! a single `CUgraphExec` per `(n_tok, full_splits, taps_out, full_kv_ptr, lora_scale_bits)` key,
//! eliminating ~500 CPU->GPU launch gaps per step while keeping dynamic `pos_ids` and host
//! embeddings outside the graph as tiny async HtoD transfers.

const std = @import("std");
const log = std.log.scoped(.glimmer);
const cuda = @import("cuda");

const DevicePtr = cuda.DevicePtr;

/// Cache lookup key uniquely identifying one captured Glimmer decode/verify graph topology.
pub const GraphKey = struct {
    n_tok: u32,
    full_splits: u32,
    taps_out: DevicePtr,
    full_kv_ptr: DevicePtr,
    lora_scale_bits: u32,

    /// Exact structural equality for cache slot matching.
    pub fn eql(a: GraphKey, b: GraphKey) bool {
        return a.n_tok == b.n_tok and
            a.full_splits == b.full_splits and
            a.taps_out == b.taps_out and
            a.full_kv_ptr == b.full_kv_ptr and
            a.lora_scale_bits == b.lora_scale_bits;
    }
};

const Entry = struct {
    valid: bool = false,
    key: GraphKey = .{
        .n_tok = 0,
        .full_splits = 0,
        .taps_out = 0,
        .full_kv_ptr = 0,
        .lora_scale_bits = 0,
    },
    exec: cuda.GraphExec = undefined,
    last_use: u64 = 0,
};

/// Fixed-capacity LRU cache of instantiated CUDA graphs (`0` heap allocations).
pub const GraphCache = struct {
    /// Maximum number of cached CUDA graph topologies.
    pub const capacity: usize = 8;

    entries: [capacity]Entry = @splat(.{}),
    clock: u64 = 0,

    /// Looks up an instantiated `GraphExec` matching `key` and refreshes its LRU timestamp.
    pub fn find(self: *GraphCache, key: GraphKey) ?cuda.GraphExec {
        for (&self.entries) |*e| {
            if (e.valid and e.key.eql(key)) {
                self.clock += 1;
                e.last_use = self.clock;
                return e.exec;
            }
        }
        return null;
    }

    /// Inserts a newly instantiated `GraphExec` for `key`, evicting the least-recently-used slot if full.
    pub fn put(self: *GraphCache, key: GraphKey, exec: cuda.GraphExec) void {
        self.clock += 1;
        var victim: usize = 0;
        var oldest: u64 = ~@as(u64, 0);
        for (&self.entries, 0..) |*e, idx| {
            if (!e.valid) {
                e.* = .{ .valid = true, .key = key, .exec = exec, .last_use = self.clock };
                return;
            }
            if (e.key.eql(key)) {
                e.exec.destroy() catch |err| log.warn("graph exec destroy: {t}", .{err});
                e.exec = exec;
                e.last_use = self.clock;
                return;
            }
            if (e.last_use < oldest) {
                oldest = e.last_use;
                victim = idx;
            }
        }
        self.entries[victim].exec.destroy() catch |err| log.warn("graph exec evict destroy: {t}", .{err});
        self.entries[victim] = .{ .valid = true, .key = key, .exec = exec, .last_use = self.clock };
    }

    /// Destroys all instantiated `GraphExec` handles (called on engine `deinit` and KV pool reallocation).
    pub fn clear(self: *GraphCache) void {
        for (&self.entries) |*e| {
            if (e.valid) {
                e.exec.destroy() catch |err| log.warn("graph exec clear destroy: {t}", .{err});
                e.valid = false;
            }
        }
        self.clock = 0;
    }
};
