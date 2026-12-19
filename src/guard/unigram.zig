//! Pure-Zig SentencePiece Unigram tokenizer loading HuggingFace `tokenizer.json`
//! for DeBERTa-v3 / mDeBERTa prompt-injection classifiers (`#142`).
//!
//! Supports:
//! - Standard SentencePiece Metaspace (`▁` = U+2581) normalization (strip, space
//!   collapse, prefix `▁`).
//! - Exact Viterbi dynamic programming over `(piece, log_prob)` vocabulary.
//! - `<0x00>..<0xFF>` byte fallback tokens + `[CLS]` / `[SEP]` framing and
//!   `max_length` truncation (`512`).

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Errors returned while loading or running `UnigramTokenizer`.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    InvalidJson,
    UnsupportedTokenizer,
    OutOfMemory,
};

const metaspace = "\xe2\x96\x81"; // U+2581 '▁'

fn parseHexByte(hex: []const u8) ?u8 {
    if (hex.len != 2) return null;
    const hi = std.fmt.charToDigit(hex[0], 16) catch return null;
    const lo = std.fmt.charToDigit(hex[1], 16) catch return null;
    return (hi << 4) | lo;
}

const PieceEntry = struct {
    id: u32,
    score: f32,
};

/// Pure-Zig SentencePiece Unigram tokenizer parsed from HF `tokenizer.json`.
pub const UnigramTokenizer = struct {
    arena: std.heap.ArenaAllocator,
    pieces: std.StringHashMapUnmanaged(PieceEntry) = .empty,
    byte_tokens: [256]?u32 = @splat(null),
    max_piece_bytes: usize = 0,
    cls_id: u32 = 1,
    sep_id: u32 = 2,
    pad_id: u32 = 0,
    unk_id: u32 = 3,
    vocab_size: u32 = 0,

    /// Loads `tokenizer.json` from `dir_path`.
    pub fn fromHfDir(gpa: Allocator, io: std.Io, dir_path: []const u8) Error!UnigramTokenizer {
        const path = try gpa.print("{s}/tokenizer.json", .{dir_path});
        defer gpa.free(path);

        const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);
        const st = file.stat(io) catch return error.ReadFailed;
        const size: usize = @intCast(st.size);
        const bytes = try gpa.alloc(u8, size);
        defer gpa.free(bytes);
        const n = file.readPositionalAll(io, bytes, 0) catch return error.ReadFailed;
        if (n != size) return error.ReadFailed;

        return fromJsonSlice(gpa, bytes);
    }

    /// Parses an in-memory HuggingFace `tokenizer.json` Unigram specification.
    pub fn fromJsonSlice(gpa: Allocator, json_bytes: []const u8) Error!UnigramTokenizer {
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        const root_obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidJson,
        };

        const model_obj = switch (root_obj.get("model") orelse return error.InvalidJson) {
            .object => |o| o,
            else => return error.InvalidJson,
        };
        if (model_obj.get("type")) |tv| {
            if (tv == .string and !std.mem.eql(u8, tv.string, "Unigram")) {
                return error.UnsupportedTokenizer;
            }
        }

        const vocab_arr = switch (model_obj.get("vocab") orelse return error.InvalidJson) {
            .array => |arr| arr.items,
            else => return error.InvalidJson,
        };

        var self: UnigramTokenizer = .{
            .arena = std.heap.ArenaAllocator.init(gpa),
            .vocab_size = @intCast(vocab_arr.len),
        };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        if (model_obj.get("unk_id")) |uv| {
            if (uv == .integer and uv.integer >= 0) self.unk_id = @intCast(uv.integer);
        }

        try self.pieces.ensureTotalCapacity(a, @intCast(vocab_arr.len));

        for (vocab_arr, 0..) |item, idx| {
            const pair = switch (item) {
                .array => |p| p.items,
                else => return error.InvalidJson,
            };
            if (pair.len < 2 or pair[0] != .string) return error.InvalidJson;
            const piece_str = pair[0].string;
            const score: f32 = switch (pair[1]) {
                .float => |f| @floatCast(f),
                .integer => |i| @floatFromInt(i),
                else => 0.0,
            };
            const id: u32 = @intCast(idx);

            // Detect `<0xXX>` byte fallback tokens.
            if (piece_str.len == 6 and std.mem.startsWith(u8, piece_str, "<0x") and piece_str[5] == '>') {
                if (parseHexByte(piece_str[3..5])) |b| {
                    self.byte_tokens[b] = id;
                    continue;
                }
            }

            if (std.mem.eql(u8, piece_str, "[CLS]") or std.mem.eql(u8, piece_str, "<s>")) {
                self.cls_id = id;
                continue;
            }
            if (std.mem.eql(u8, piece_str, "[SEP]") or std.mem.eql(u8, piece_str, "</s>")) {
                self.sep_id = id;
                continue;
            }
            if (std.mem.eql(u8, piece_str, "[PAD]") or std.mem.eql(u8, piece_str, "<pad>")) {
                self.pad_id = id;
                continue;
            }
            if (std.mem.eql(u8, piece_str, "[UNK]") or std.mem.eql(u8, piece_str, "<unk>")) {
                self.unk_id = id;
                continue;
            }
            if (piece_str.len == 0) continue;

            const dup = try a.dupe(u8, piece_str);
            if (dup.len > self.max_piece_bytes) self.max_piece_bytes = dup.len;
            const gop = try self.pieces.getOrPut(a, dup);
            if (!gop.found_existing or score > gop.value_ptr.score) {
                gop.value_ptr.* = .{ .id = id, .score = score };
            }
        }

        // Parse added_tokens for exact special token IDs (`[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`).
        if (root_obj.get("added_tokens")) |at| {
            if (at == .array) {
                for (at.array.items) |it| {
                    if (it != .object) continue;
                    const id_v = it.object.get("id") orelse continue;
                    const content_v = it.object.get("content") orelse continue;
                    if (id_v != .integer or content_v != .string or id_v.integer < 0) continue;
                    const id: u32 = @intCast(id_v.integer);
                    const c = content_v.string;
                    if (std.mem.eql(u8, c, "[CLS]") or std.mem.eql(u8, c, "<s>")) self.cls_id = id;
                    if (std.mem.eql(u8, c, "[SEP]") or std.mem.eql(u8, c, "</s>")) self.sep_id = id;
                    if (std.mem.eql(u8, c, "[PAD]") or std.mem.eql(u8, c, "<pad>")) self.pad_id = id;
                    if (std.mem.eql(u8, c, "[UNK]") or std.mem.eql(u8, c, "<unk>")) self.unk_id = id;
                }
            }
        }

        return self;
    }

    /// Frees all vocabulary tables.
    pub fn deinit(self: *UnigramTokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Encodes `text` into `[CLS, ...viterbi_tokens..., SEP]` truncated to `max_length` tokens.
    pub fn encode(
        self: *const UnigramTokenizer,
        gpa: Allocator,
        text: []const u8,
        max_length: usize,
    ) Allocator.Error![]u32 {
        if (max_length < 2) {
            const empty = try gpa.alloc(u32, 0);
            return empty;
        }

        // 1. Normalize: trim whitespace, collapse ASCII whitespace runs to single metaspace `▁`,
        //    and prepend `▁` (SentencePiece Metaspace `add_prefix_space = true`).
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(gpa);
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len > 0) {
            try norm.ensureTotalCapacity(gpa, trimmed.len + 64);
            try norm.appendSlice(gpa, metaspace);
            var in_ws = false;
            for (trimmed) |ch| {
                if (ch == ' ' or ch == '\t' or ch == '\r' or ch == '\n') {
                    if (!in_ws) {
                        try norm.appendSlice(gpa, metaspace);
                        in_ws = true;
                    }
                } else {
                    try norm.append(gpa, ch);
                    in_ws = false;
                }
            }
        }

        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(gpa);
        try ids.append(gpa, self.cls_id);

        if (norm.items.len > 0) {
            try self.viterbiEncode(gpa, norm.items, &ids, max_length - 2);
        }

        try ids.append(gpa, self.sep_id);
        return ids.toOwnedSlice(gpa);
    }

    fn viterbiEncode(
        self: *const UnigramTokenizer,
        gpa: Allocator,
        s: []const u8,
        out: *std.ArrayList(u32),
        max_body_tokens: usize,
    ) Allocator.Error!void {
        const n = s.len;
        const best_score = try gpa.alloc(f64, n + 1);
        defer gpa.free(best_score);
        const prev_pos = try gpa.alloc(usize, n + 1);
        defer gpa.free(prev_pos);
        const best_id = try gpa.alloc(u32, n + 1);
        defer gpa.free(best_id);

        const neg_inf: f64 = -1.0e30;
        @memset(best_score, neg_inf);
        @memset(prev_pos, 0);
        @memset(best_id, self.unk_id);
        best_score[0] = 0.0;

        const max_len = @min(self.max_piece_bytes, 64);
        const unk_penalty: f64 = -25.0;

        for (0..n) |i| {
            if (best_score[i] <= neg_inf * 0.5) continue;
            const base_sc = best_score[i];
            var matched_any = false;

            const limit = @min(n, i + max_len);
            var j = i + 1;
            while (j <= limit) : (j += 1) {
                // Only check UTF-8 character boundaries for multi-byte safety.
                if (j < n and (s[j] & 0xC0) == 0x80) continue;
                if (self.pieces.get(s[i..j])) |entry| {
                    matched_any = true;
                    const cand = base_sc + @as(f64, entry.score);
                    if (cand > best_score[j]) {
                        best_score[j] = cand;
                        prev_pos[j] = i;
                        best_id[j] = entry.id;
                    }
                }
            }

            if (!matched_any) {
                // Byte fallback for one UTF-8 codepoint (or single byte).
                const step = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
                const end = @min(n, i + step);
                if (self.byte_tokens[s[i]]) |bid| {
                    const cand = base_sc + unk_penalty;
                    if (cand > best_score[i + 1]) {
                        best_score[i + 1] = cand;
                        prev_pos[i + 1] = i;
                        best_id[i + 1] = bid;
                    }
                } else {
                    const cand = base_sc + unk_penalty;
                    if (cand > best_score[end]) {
                        best_score[end] = cand;
                        prev_pos[end] = i;
                        best_id[end] = self.unk_id;
                    }
                }
            }
        }

        // Backtrack from n -> 0.
        var rev: std.ArrayList(u32) = .empty;
        defer rev.deinit(gpa);
        var cur = n;
        while (cur > 0) {
            try rev.append(gpa, best_id[cur]);
            const p = prev_pos[cur];
            if (p >= cur) break;
            cur = p;
        }

        const keep = @min(rev.items.len, max_body_tokens);
        var k: usize = 0;
        while (k < keep) : (k += 1) {
            try out.append(gpa, rev.items[rev.items.len - 1 - k]);
        }
    }
};

test "UnigramTokenizer Viterbi prefers higher-probability longer pieces" {
    const gpa = std.testing.allocator;
    const sample_json =
        \\{
        \\  "model": {
        \\    "type": "Unigram",
        \\    "unk_id": 3,
        \\    "vocab": [
        \\      ["[PAD]", 0.0],
        \\      ["[CLS]", 0.0],
        \\      ["[SEP]", 0.0],
        \\      ["[UNK]", 0.0],
        \\      ["▁hello", -1.5],
        \\      ["▁", -3.0],
        \\      ["h", -4.0],
        \\      ["ello", -4.0],
        \\      ["▁world", -1.2]
        \\    ]
        \\  }
        \\}
    ;
    var tok = try UnigramTokenizer.fromJsonSlice(gpa, sample_json);
    defer tok.deinit();

    const ids = try tok.encode(gpa, "  hello   world ", 16);
    defer gpa.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 4, 8, 2 }, ids);
}
