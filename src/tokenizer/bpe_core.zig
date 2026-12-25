//! Shared byte-level BPE merge engine (`encodeChunk` + reusable `EncodeScratch`)
//! used by both `tokenizer.Tokenizer` (Qwen / generic GGUF BPE) and
//! `glimmer.GlimmerTokenizer` (`o200k` / Llama-4 chunking, `#163`).

const std = @import("std");
const utf8 = @import("utf8.zig");
const Allocator = std.mem.Allocator;

/// GPT-2 byte-to-unicode table: maps byte `0..255` to its UTF-8 encoded codepoint.
pub const ByteEncoder = struct {
    /// UTF-8 bytes for each raw byte `0..255` (1 or 2 bytes long).
    utf8: [256][2]u8,
    len: [256]u8,
    /// Reverse table: for codepoints `0..512`, the original raw byte (or `null`).
    decode: [512]?u8,
};

/// Precomputed GPT-2 byte-level BPE unicode mapping table.
pub const byte_table: ByteEncoder = blk: {
    @setEvalBranchQuota(20_000);
    var table: ByteEncoder = .{
        .utf8 = @splat(.{ 0, 0 }),
        .len = @splat(0),
        .decode = @splat(null),
    };
    var extra: u21 = 256;
    for (0..256) |b| {
        const printable = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
        const cp: u21 = if (printable) @intCast(b) else blk2: {
            const v = extra;
            extra += 1;
            break :blk2 v;
        };
        table.decode[cp] = @intCast(b);
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &buf) catch @compileError("invalid byte-level BPE codepoint");
        table.utf8[b][0] = buf[0];
        if (n > 1) table.utf8[b][1] = buf[1];
        table.len[b] = @intCast(n);
    }
    break :blk table;
};

/// Decodes a GPT-2 byte-level BPE token piece into raw bytes.
pub fn decodeGpt2Bytes(a: Allocator, encoded: []const u8) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var view = std.unicode.Utf8View.initUnchecked(encoded);
    var iter = view.iterator();
    while (iter.nextCodepointSlice()) |cp_slice| {
        const cp = utf8.decodeCodepoint(cp_slice) orelse {
            try out.appendSlice(a, cp_slice);
            continue;
        };
        if (cp < byte_table.decode.len) {
            if (byte_table.decode[cp]) |raw_b| {
                try out.append(a, raw_b);
                continue;
            }
        }
        try out.appendSlice(a, cp_slice);
    }
    return out.toOwnedSlice(a);
}

/// Sentinel token ID indicating an unmapped single byte.
pub const invalid_tok_id: u32 = std.math.maxInt(u32);

/// Compiled BPE merge rule entry (`(left_id, right_id) -> (rank, merged_id)`).
pub const MergeVal = struct {
    rank: u32,
    merged_id: u32,
};

/// Packs two token IDs into a single 64-bit hash key.
pub inline fn pairKey(left_id: u32, right_id: u32) u64 {
    return (@as(u64, left_id) << 32) | @as(u64, right_id);
}

const BpeNode = struct {
    tok_id: u32,
    prev: u32,
    next: u32,
    ver: u32,
    alive: bool,
};

const BpeCand = struct {
    rank: u32,
    merged_id: u32,
    left: u32,
    right: u32,
    left_ver: u32,
    right_ver: u32,
};

fn bpeCandOrder(_: void, a: BpeCand, b: BpeCand) std.math.Order {
    if (a.rank != b.rank) return std.math.order(a.rank, b.rank);
    return std.math.order(a.left, b.left);
}

/// Reusable scratch buffers for `O(n log n)` BPE encoding of long chunks (`#77`, `#92`, `#163`).
pub const EncodeScratch = struct {
    nodes_heap: std.ArrayList(BpeNode) = .empty,
    pq: std.PriorityQueue(BpeCand, void, bpeCandOrder) = .empty,

    /// Releases reusable heap buffers.
    pub fn deinit(self: *EncodeScratch, gpa: Allocator) void {
        self.nodes_heap.deinit(gpa);
        self.pq.deinit(gpa);
    }
};

/// Errors returned by `encodeChunk`.
pub const EncodeError = error{
    OutOfMemory,
    UnknownToken,
};

/// Runs byte-level BPE merges over a pre-tokenized byte `chunk`, appending resulting
/// token IDs to `out` (1-byte, 2-byte, stack `<= 24`-byte fast paths + `O(n log n)` PQ).
pub fn encodeChunk(
    byte_token_id: *const [256]u32,
    merge_table: *const std.AutoHashMapUnmanaged(u64, MergeVal),
    gpa: Allocator,
    chunk: []const u8,
    scratch: *EncodeScratch,
    out: *std.ArrayList(u32),
) EncodeError!void {
    if (chunk.len == 0) return;

    // Fast path 1: single-byte chunks — 0 hash lookups.
    if (chunk.len == 1) {
        const id = byte_token_id[chunk[0]];
        if (id == invalid_tok_id) return error.UnknownToken;
        try out.append(gpa, id);
        return;
    }

    // Fast path 2: 2-byte chunks — 1 u64 lookup, zero linked list / PQ overhead.
    if (chunk.len == 2) {
        const a_id = byte_token_id[chunk[0]];
        const b_id = byte_token_id[chunk[1]];
        if (a_id == invalid_tok_id or b_id == invalid_tok_id) return error.UnknownToken;
        if (merge_table.get(pairKey(a_id, b_id))) |mv| {
            try out.append(gpa, mv.merged_id);
        } else {
            try out.ensureUnusedCapacity(gpa, 2);
            out.appendAssumeCapacity(a_id);
            out.appendAssumeCapacity(b_id);
        }
        return;
    }

    // Fast path 3: short chunks (`<= 24 bytes`, >99% of words) — stack-only, zero heap allocs.
    if (chunk.len <= 24) {
        var ids: [24]u32 = undefined;
        var n: usize = chunk.len;
        for (chunk, 0..) |b, i| {
            const id = byte_token_id[b];
            if (id == invalid_tok_id) return error.UnknownToken;
            ids[i] = id;
        }
        while (n > 1) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_merged: u32 = 0;
            var best_pos: usize = n;
            var i: usize = 0;
            while (i + 1 < n) : (i += 1) {
                if (merge_table.get(pairKey(ids[i], ids[i + 1]))) |mv| {
                    if (mv.rank < best_rank) {
                        best_rank = mv.rank;
                        best_merged = mv.merged_id;
                        best_pos = i;
                    }
                }
            }
            if (best_pos == n) break;
            ids[best_pos] = best_merged;
            var j: usize = best_pos + 1;
            while (j + 1 < n) : (j += 1) ids[j] = ids[j + 1];
            n -= 1;
        }
        try out.appendSlice(gpa, ids[0..n]);
        return;
    }

    // General O(n log n) BPE merge for long chunks (> 24 bytes) using reusable `EncodeScratch`.
    const none: u32 = std.math.maxInt(u32);
    var stack_nodes: [64]BpeNode = undefined;
    const nodes: []BpeNode = if (chunk.len <= stack_nodes.len)
        stack_nodes[0..chunk.len]
    else blk: {
        scratch.nodes_heap.clearRetainingCapacity();
        try scratch.nodes_heap.resize(gpa, chunk.len);
        break :blk scratch.nodes_heap.items;
    };

    for (chunk, 0..) |b, i| {
        const id = byte_token_id[b];
        if (id == invalid_tok_id) return error.UnknownToken;
        nodes[i] = .{
            .tok_id = id,
            .prev = if (i == 0) none else @intCast(i - 1),
            .next = if (i + 1 == chunk.len) none else @intCast(i + 1),
            .ver = 0,
            .alive = true,
        };
    }

    scratch.pq.clearRetainingCapacity();
    for (0..chunk.len - 1) |i| {
        const left: u32 = @intCast(i);
        const right: u32 = @intCast(i + 1);
        if (merge_table.get(pairKey(nodes[left].tok_id, nodes[right].tok_id))) |mv| {
            try scratch.pq.push(gpa, .{
                .rank = mv.rank,
                .merged_id = mv.merged_id,
                .left = left,
                .right = right,
                .left_ver = 0,
                .right_ver = 0,
            });
        }
    }

    while (scratch.pq.pop()) |cand| {
        const left_node = &nodes[cand.left];
        const right_node = &nodes[cand.right];
        if (!left_node.alive or !right_node.alive) continue;
        if (left_node.next != cand.right) continue;
        if (left_node.ver != cand.left_ver or right_node.ver != cand.right_ver) continue;

        left_node.tok_id = cand.merged_id;
        left_node.ver += 1;
        right_node.alive = false;
        const after = right_node.next;
        left_node.next = after;
        if (after != none) nodes[after].prev = cand.left;

        if (left_node.prev != none) {
            const prev = left_node.prev;
            if (merge_table.get(pairKey(nodes[prev].tok_id, left_node.tok_id))) |mv| {
                try scratch.pq.push(gpa, .{
                    .rank = mv.rank,
                    .merged_id = mv.merged_id,
                    .left = prev,
                    .right = cand.left,
                    .left_ver = nodes[prev].ver,
                    .right_ver = left_node.ver,
                });
            }
        }
        if (after != none) {
            if (merge_table.get(pairKey(left_node.tok_id, nodes[after].tok_id))) |mv| {
                try scratch.pq.push(gpa, .{
                    .rank = mv.rank,
                    .merged_id = mv.merged_id,
                    .left = cand.left,
                    .right = after,
                    .left_ver = left_node.ver,
                    .right_ver = nodes[after].ver,
                });
            }
        }
    }

    var cur: u32 = 0;
    while (cur != none) : (cur = nodes[cur].next) {
        try out.append(gpa, nodes[cur].tok_id);
    }
}
