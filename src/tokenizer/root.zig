//! Pure-Zig GGUF byte-level BPE tokenizer and Qwen4 chat-template formatter.
//!
//! Loads `tokenizer.ggml.{tokens, merges, token_type, eos_token_id, ...}`
//! directly from an already-parsed `weights.gguf.Header`. Supports:
//! - Exact Qwen2/Qwen4 regex pre-tokenization (single-digit `\p{N}`, English
//!   contractions, Unicode letters, punctuation runs, whitespace lookahead).
//! - Standard GPT-2 byte-to-unicode BPE merge encoding (`encode`).
//! - O(1) token decoding (`decode`) plus UTF-8 boundary-safe streaming decode.
//! - Faithful Qwen4 chat template (`encodeChat`) with anti-injection
//!   (`allow_special = false` on message bodies) and configurable
//!   `reasoning_effort` (`off`, `low`, `high`, `xhigh`).

const std = @import("std");
const weights = @import("weights");

const Allocator = std.mem.Allocator;

/// Errors returned while loading or using the tokenizer.
pub const Error = error{
    OutOfMemory,
    MissingMetadata,
    InvalidMetadata,
    UnknownToken,
};

/// Reasoning effort mode recognized by the Qwen4 chat template.
pub const ReasoningEffort = enum {
    off,
    low,
    high,
    xhigh,

    /// Lowercase string inserted into Qwen4's system preamble.
    pub fn asStr(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .off => "off",
            .low => "low",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    /// Parses an OpenAI / Qwen4 `reasoning_effort` string.
    pub fn parse(s: []const u8) ?ReasoningEffort {
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) return .off;
        if (std.mem.eql(u8, s, "low")) return .low;
        if (std.mem.eql(u8, s, "medium") or std.mem.eql(u8, s, "high")) return .high;
        if (std.mem.eql(u8, s, "xhigh")) return .xhigh;
        return null;
    }
};

/// One message in an OpenAI chat completion request.
pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
    reasoning_content: []const u8 = "",
};

/// Options for `Tokenizer.encodeChat`.
pub const ChatOptions = struct {
    reasoning_effort: ReasoningEffort = .off,
    add_generation_prompt: bool = true,
};

const SpecialToken = struct {
    text: []const u8,
    id: u32,
};

/// GPT-2 byte-to-unicode table: maps byte `0..255` to its UTF-8 encoded codepoint.
const ByteEncoder = struct {
    /// UTF-8 bytes for each raw byte `0..255` (1 or 2 bytes long).
    utf8: [256][2]u8,
    len: [256]u8,
    /// Reverse table: for codepoints `0..512`, the original raw byte (or `null`).
    decode: [512]?u8,
};

const byte_table: ByteEncoder = blk: {
    @setEvalBranchQuota(20_000);
    var table: ByteEncoder = .{
        .utf8 = @splat(.{ 0, 0 }),
        .len = @splat(0),
        .decode = @splat(null),
    };
    var codepoints: [256]u21 = undefined;
    var extra: u21 = 256;
    for (0..256) |b| {
        const printable = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
        const cp: u21 = if (printable) @intCast(b) else blk2: {
            const v = extra;
            extra += 1;
            break :blk2 v;
        };
        codepoints[b] = cp;
        table.decode[cp] = @intCast(b);
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
        table.utf8[b][0] = buf[0];
        if (n > 1) table.utf8[b][1] = buf[1];
        table.len[b] = @intCast(n);
    }
    break :blk table;
};

/// Loaded GGUF BPE tokenizer.
pub const Tokenizer = struct {
    /// Arena owning all decoded token strings, merge key strings, and slices.
    arena: std.heap.ArenaAllocator,
    /// Raw decoded bytes per token ID (`0..vocab.len`).
    vocab: [][]const u8,
    /// Maps GPT-2 byte-encoded token string -> token ID.
    bpe_to_id: std.StringHashMapUnmanaged(u32),
    /// Maps `"left right"` merge rule string -> merge rank (lower merges first).
    merge_ranks: std.StringHashMapUnmanaged(u32),
    /// Control / special tokens sorted by descending text length.
    specials: []SpecialToken,
    eos_id: u32,
    pad_id: u32,
    bos_id: ?u32,
    add_bos: bool,
    im_start_id: ?u32,
    im_end_id: ?u32,
    think_start_id: ?u32,
    think_end_id: ?u32,
    endoftext_id: ?u32,

    /// Loads tokenizer tables from a parsed GGUF header. Does not keep a
    /// reference to `header` after returning.
    pub fn fromGguf(gpa: Allocator, header: *const weights.gguf.Header) Error!Tokenizer {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const tok_val = header.get("tokenizer.ggml.tokens") orelse return error.MissingMetadata;
        const tokens = switch (tok_val) {
            .array => |arr| switch (arr) {
                .string => |s| s,
                else => return error.InvalidMetadata,
            },
            else => return error.InvalidMetadata,
        };

        const types: ?[]const i32 = if (header.get("tokenizer.ggml.token_type")) |tv| switch (tv) {
            .array => |arr| switch (arr) {
                .int32 => |i| i,
                else => null,
            },
            else => null,
        } else null;

        const merges: []const []const u8 = if (header.get("tokenizer.ggml.merges")) |mv| switch (mv) {
            .array => |arr| switch (arr) {
                .string => |s| s,
                else => return error.InvalidMetadata,
            },
            else => return error.InvalidMetadata,
        } else &.{};

        const vocab = try a.alloc([]const u8, tokens.len);
        var bpe_to_id: std.StringHashMapUnmanaged(u32) = .{};
        try bpe_to_id.ensureTotalCapacity(a, @intCast(tokens.len));

        var specials_list: std.ArrayListUnmanaged(SpecialToken) = .empty;
        var im_start_id: ?u32 = null;
        var im_end_id: ?u32 = null;
        var think_start_id: ?u32 = null;
        var think_end_id: ?u32 = null;
        var endoftext_id: ?u32 = null;

        for (tokens, 0..) |raw, idx| {
            const id: u32 = @intCast(idx);
            const ttype: i32 = if (types) |ts| (if (idx < ts.len) ts[idx] else 1) else 1;
            const is_control = (ttype == 3 or ttype == 4);

            const owned_bpe = try a.dupe(u8, raw);
            bpe_to_id.putAssumeCapacity(owned_bpe, id);

            if (is_control) {
                vocab[idx] = owned_bpe;
                try specials_list.append(a, .{ .text = owned_bpe, .id = id });
                if (std.mem.eql(u8, owned_bpe, "<|im_start|>")) im_start_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|im_end|>")) im_end_id = id;
                if (std.mem.eql(u8, owned_bpe, "<think>")) think_start_id = id;
                if (std.mem.eql(u8, owned_bpe, "</think>")) think_end_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|endoftext|>")) endoftext_id = id;
            } else {
                vocab[idx] = try decodeGpt2Bytes(a, raw);
            }
        }

        // Longest special token first for greedy match.
        std.mem.sort(SpecialToken, specials_list.items, {}, struct {
            fn lessThan(_: void, lhs: SpecialToken, rhs: SpecialToken) bool {
                return lhs.text.len > rhs.text.len;
            }
        }.lessThan);

        var merge_ranks: std.StringHashMapUnmanaged(u32) = .{};
        try merge_ranks.ensureTotalCapacity(a, @intCast(merges.len));
        for (merges, 0..) |rule, rank| {
            const owned = try a.dupe(u8, rule);
            merge_ranks.putAssumeCapacity(owned, @intCast(rank));
        }

        const eos_id = lookupU32(header, "tokenizer.ggml.eos_token_id") orelse (im_end_id orelse 0);
        const pad_id = lookupU32(header, "tokenizer.ggml.padding_token_id") orelse (endoftext_id orelse eos_id);
        const bos_id = lookupU32(header, "tokenizer.ggml.bos_token_id");
        const add_bos = if (header.get("tokenizer.ggml.add_bos_token")) |v| switch (v) {
            .boolean => |b| b,
            else => false,
        } else false;

        return .{
            .arena = arena,
            .vocab = vocab,
            .bpe_to_id = bpe_to_id,
            .merge_ranks = merge_ranks,
            .specials = specials_list.items,
            .eos_id = eos_id,
            .pad_id = pad_id,
            .bos_id = bos_id,
            .add_bos = add_bos,
            .im_start_id = im_start_id,
            .im_end_id = im_end_id,
            .think_start_id = think_start_id,
            .think_end_id = think_end_id,
            .endoftext_id = endoftext_id,
        };
    }

    /// Releases all tokenizer memory.
    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
    }

    /// Number of tokens in the vocabulary.
    pub fn vocabSize(self: *const Tokenizer) usize {
        return self.vocab.len;
    }

    /// Returns whether `id` is an end-of-turn / end-of-sequence stop token.
    pub fn isStopToken(self: *const Tokenizer, id: u32) bool {
        if (id == self.eos_id) return true;
        if (self.im_end_id) |end_id| {
            if (id == end_id) return true;
        }
        if (self.endoftext_id) |eot| {
            if (id == eot) return true;
        }
        return false;
    }

    /// Returns the raw byte representation of token `id` (empty slice if out of range).
    pub fn tokenBytes(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.vocab.len) return "";
        return self.vocab[id];
    }

    /// Decodes a slice of token IDs into a newly allocated UTF-8 byte buffer.
    pub fn decode(self: *const Tokenizer, gpa: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(gpa);
        for (ids) |id| {
            try out.appendSlice(gpa, self.tokenBytes(id));
        }
        return out.toOwnedSlice(gpa);
    }

    /// Encodes `text` into token IDs, appending them to `out`.
    /// When `allow_special` is true, control tokens (e.g. `<|im_start|>`) are
    /// matched greedily before BPE splitting.
    pub fn encodeInto(self: *const Tokenizer, gpa: Allocator, text: []const u8, allow_special: bool, out: *std.ArrayListUnmanaged(u32)) Error!void {
        if (text.len == 0) return;
        if (!allow_special or self.specials.len == 0) {
            try self.encodePlain(gpa, text, out);
            return;
        }
        var cursor: usize = 0;
        var plain_start: usize = 0;
        while (cursor < text.len) {
            if (text[cursor] == '<' or text[cursor] == '[') {
                if (self.matchSpecial(text[cursor..])) |spec| {
                    if (cursor > plain_start) {
                        try self.encodePlain(gpa, text[plain_start..cursor], out);
                    }
                    try out.append(gpa, spec.id);
                    cursor += spec.text.len;
                    plain_start = cursor;
                    continue;
                }
            }
            cursor += 1;
        }
        if (plain_start < text.len) {
            try self.encodePlain(gpa, text[plain_start..], out);
        }
    }

    /// Encodes `text` into a newly allocated slice of token IDs.
    pub fn encode(self: *const Tokenizer, gpa: Allocator, text: []const u8, allow_special: bool) Error![]u32 {
        var out: std.ArrayListUnmanaged(u32) = .empty;
        errdefer out.deinit(gpa);
        try self.encodeInto(gpa, text, allow_special, &out);
        return out.toOwnedSlice(gpa);
    }

    /// Formats `messages` using the Qwen4 chat template (anti-injection:
    /// control tokens are emitted by exact ID while message text is encoded
    /// with `allow_special = false`) and returns the resulting token IDs.
    pub fn encodeChat(self: *const Tokenizer, gpa: Allocator, messages: []const ChatMessage, opts: ChatOptions) Error![]u32 {
        const im_start = self.im_start_id orelse return error.UnknownToken;
        const im_end = self.im_end_id orelse return error.UnknownToken;
        const think_start = self.think_start_id orelse return error.UnknownToken;
        const think_end = self.think_end_id orelse return error.UnknownToken;

        var out: std.ArrayListUnmanaged(u32) = .empty;
        errdefer out.deinit(gpa);

        // Qwen4 mandatory reasoning-effort system header.
        try out.append(gpa, im_start);
        var preamble_buf: [64]u8 = undefined;
        const preamble = std.fmt.bufPrint(&preamble_buf, "system\nReasoning effort is set to {s}.", .{opts.reasoning_effort.asStr()}) catch unreachable;
        try self.encodePlain(gpa, preamble, &out);
        try out.append(gpa, im_end);
        try self.encodePlain(gpa, "\n", &out);

        for (messages) |msg| {
            const role = if (std.mem.eql(u8, msg.role, "developer")) "system" else msg.role;
            if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "user")) {
                try out.append(gpa, im_start);
                try self.encodePlain(gpa, role, &out);
                try self.encodePlain(gpa, "\n", &out);
                try self.encodePlain(gpa, msg.content, &out);
                try out.append(gpa, im_end);
                try self.encodePlain(gpa, "\n", &out);
            } else if (std.mem.eql(u8, role, "assistant")) {
                try out.append(gpa, im_start);
                try self.encodePlain(gpa, "assistant\n", &out);
                try out.append(gpa, think_start);
                const trimmed_r = std.mem.trim(u8, msg.reasoning_content, " \t\r\n");
                if (trimmed_r.len > 0) try self.encodePlain(gpa, trimmed_r, &out);
                try out.append(gpa, think_end);
                const trimmed_c = std.mem.trim(u8, msg.content, " \t\r\n");
                if (trimmed_c.len > 0) try self.encodePlain(gpa, trimmed_c, &out);
                try out.append(gpa, im_end);
                try self.encodePlain(gpa, "\n", &out);
            } else if (std.mem.eql(u8, role, "tool")) {
                try out.append(gpa, im_start);
                try self.encodePlain(gpa, "tool\n", &out);
                try self.encodePlain(gpa, msg.content, &out);
                try self.encodePlain(gpa, "\n", &out);
                try out.append(gpa, im_end);
                try self.encodePlain(gpa, "\n", &out);
            }
        }

        if (opts.add_generation_prompt) {
            try out.append(gpa, im_start);
            try self.encodePlain(gpa, "assistant\n", &out);
            try out.append(gpa, think_start);
            if (opts.reasoning_effort == .off) {
                try out.append(gpa, think_end);
            }
        }

        return out.toOwnedSlice(gpa);
    }

    fn matchSpecial(self: *const Tokenizer, slice: []const u8) ?SpecialToken {
        for (self.specials) |spec| {
            if (spec.text.len <= slice.len and std.mem.startsWith(u8, slice, spec.text)) {
                return spec;
            }
        }
        return null;
    }

    fn encodePlain(self: *const Tokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayListUnmanaged(u32)) Error!void {
        var pos: usize = 0;
        while (pos < text.len) {
            const chunk = nextQwenChunk(text[pos..]);
            try self.encodeChunk(gpa, chunk, out);
            pos += chunk.len;
        }
    }

    fn encodeChunk(self: *const Tokenizer, gpa: Allocator, chunk: []const u8, out: *std.ArrayListUnmanaged(u32)) Error!void {
        if (chunk.len == 0) return;

        // Convert raw bytes to GPT-2 byte-unicode string in a scratch buffer.
        var encoded_bytes: std.ArrayListUnmanaged(u8) = .empty;
        defer encoded_bytes.deinit(gpa);
        try encoded_bytes.ensureTotalCapacity(gpa, chunk.len * 2);

        const Span = struct { start: u32, len: u32 };
        var spans: std.ArrayListUnmanaged(Span) = .empty;
        defer spans.deinit(gpa);
        try spans.ensureTotalCapacity(gpa, chunk.len);

        for (chunk) |b| {
            const start: u32 = @intCast(encoded_bytes.items.len);
            const n = byte_table.len[b];
            encoded_bytes.appendSliceAssumeCapacity(byte_table.utf8[b][0..n]);
            spans.appendAssumeCapacity(.{ .start = start, .len = n });
        }

        const buf = encoded_bytes.items;
        var key_buf: std.ArrayListUnmanaged(u8) = .empty;
        defer key_buf.deinit(gpa);

        while (spans.items.len > 1) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: ?usize = null;

            for (0..spans.items.len - 1) |i| {
                const lhs = buf[spans.items[i].start..][0..spans.items[i].len];
                const rhs = buf[spans.items[i + 1].start..][0..spans.items[i + 1].len];
                key_buf.clearRetainingCapacity();
                try key_buf.ensureTotalCapacity(gpa, lhs.len + 1 + rhs.len);
                key_buf.appendSliceAssumeCapacity(lhs);
                key_buf.appendAssumeCapacity(' ');
                key_buf.appendSliceAssumeCapacity(rhs);
                if (self.merge_ranks.get(key_buf.items)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }

            const idx = best_idx orelse break;
            const target_l = buf[spans.items[idx].start..][0..spans.items[idx].len];
            const target_r = buf[spans.items[idx + 1].start..][0..spans.items[idx + 1].len];

            // Merge all leftmost-first occurrences of `(target_l, target_r)`.
            var write_i: usize = 0;
            var read_i: usize = 0;
            while (read_i < spans.items.len) {
                if (read_i + 1 < spans.items.len) {
                    const cur_l = buf[spans.items[read_i].start..][0..spans.items[read_i].len];
                    const cur_r = buf[spans.items[read_i + 1].start..][0..spans.items[read_i + 1].len];
                    if (std.mem.eql(u8, cur_l, target_l) and std.mem.eql(u8, cur_r, target_r)) {
                        spans.items[write_i] = .{
                            .start = spans.items[read_i].start,
                            .len = spans.items[read_i].len + spans.items[read_i + 1].len,
                        };
                        write_i += 1;
                        read_i += 2;
                        continue;
                    }
                }
                spans.items[write_i] = spans.items[read_i];
                write_i += 1;
                read_i += 1;
            }
            spans.items.len = write_i;
        }

        for (spans.items) |span| {
            const sym = buf[span.start..][0..span.len];
            const id = self.bpe_to_id.get(sym) orelse return error.UnknownToken;
            try out.append(gpa, id);
        }
    }
};

/// UTF-8 safe streaming decoder that buffers incomplete multi-byte sequences
/// across consecutive tokens (so SSE deltas are always valid UTF-8).
pub const StreamDecoder = struct {
    pending: [8]u8 = @splat(0),
    pending_len: usize = 0,

    /// Appends `raw` token bytes and writes any complete valid UTF-8 prefix
    /// into `out`, buffering at most 3 trailing incomplete bytes.
    pub fn push(self: *StreamDecoder, raw: []const u8, gpa: Allocator, out: *std.ArrayListUnmanaged(u8)) Allocator.Error!void {
        if (raw.len == 0) return;
        const start = out.items.len;
        if (self.pending_len > 0) {
            try out.appendSlice(gpa, self.pending[0..self.pending_len]);
            self.pending_len = 0;
        }
        try out.appendSlice(gpa, raw);

        // Check trailing 1..3 bytes for an incomplete UTF-8 lead sequence.
        const added = out.items[start..];
        const tail_keep = trailingIncompleteUtf8(added);
        if (tail_keep > 0) {
            @memcpy(self.pending[0..tail_keep], added[added.len - tail_keep ..]);
            self.pending_len = tail_keep;
            out.items.len -= tail_keep;
        }
    }

    /// Flushes any remaining buffered bytes at end-of-stream.
    pub fn flush(self: *StreamDecoder, gpa: Allocator, out: *std.ArrayListUnmanaged(u8)) Allocator.Error!void {
        if (self.pending_len > 0) {
            try out.appendSlice(gpa, self.pending[0..self.pending_len]);
            self.pending_len = 0;
        }
    }
};

fn trailingIncompleteUtf8(bytes: []const u8) usize {
    if (bytes.len == 0) return 0;
    const max_back = @min(bytes.len, 3);
    var back: usize = 1;
    while (back <= max_back) : (back += 1) {
        const b = bytes[bytes.len - back];
        if ((b & 0x80) == 0) return 0; // ASCII terminates cleanly
        if ((b & 0xc0) != 0x80) {
            // Found lead byte at `bytes.len - back`.
            const expected: usize = if ((b & 0xe0) == 0xc0)
                2
            else if ((b & 0xf0) == 0xe0)
                3
            else if ((b & 0xf8) == 0xf0)
                4
            else
                return 0;
            return if (back < expected) back else 0;
        }
    }
    return 0;
}

fn lookupU32(header: *const weights.gguf.Header, key: []const u8) ?u32 {
    const val = header.get(key) orelse return null;
    return switch (val) {
        .uint32 => |v| v,
        .int32 => |v| if (v >= 0) @intCast(v) else null,
        .uint64 => |v| if (v <= std.math.maxInt(u32)) @intCast(v) else null,
        else => null,
    };
}

fn decodeGpt2Bytes(a: Allocator, encoded: []const u8) Allocator.Error![]const u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    var view = std.unicode.Utf8View.initUnchecked(encoded);
    var iter = view.iterator();
    while (iter.nextCodepointSlice()) |cp_slice| {
        const cp = std.unicode.utf8Decode(cp_slice) catch {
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

// ---- Qwen2 / Qwen4 regex pre-tokenizer ------------------------------------
// Implements:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   |[^\r\n\p{L}\p{N}]?\p{L}+
//   |\p{N}
//   | ?[^\s\p{L}\p{N}]+[\r\n]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+

const Cp = struct { cp: u21, len: usize };

fn nextCp(s: []const u8, pos: usize) Cp {
    const len = std.unicode.utf8ByteSequenceLength(s[pos]) catch return .{ .cp = s[pos], .len = 1 };
    if (pos + len > s.len) return .{ .cp = s[pos], .len = 1 };
    const cp = std.unicode.utf8Decode(s[pos .. pos + len]) catch return .{ .cp = s[pos], .len = 1 };
    return .{ .cp = cp, .len = len };
}

fn isLetter(cp: u21) bool {
    if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z')) return true;
    if (cp < 0x80) return false;
    // Latin-1 Supplement letters (é, à, ç, ü, etc., excluding × 0xD7 and ÷ 0xF7).
    if ((cp >= 0x00C0 and cp <= 0x00D6) or (cp >= 0x00D8 and cp <= 0x00F6) or (cp >= 0x00F8 and cp <= 0x024F)) return true;
    // Greek, Cyrillic, Armenian, Hebrew, Arabic.
    if ((cp >= 0x0370 and cp <= 0x052F) or (cp >= 0x0590 and cp <= 0x06FF)) return true;
    // Devanagari, Thai, Hangul Jamo, Latin Extended Additional.
    if ((cp >= 0x0900 and cp <= 0x0E7F) or (cp >= 0x1100 and cp <= 0x11FF) or (cp >= 0x1E00 and cp <= 0x1FFF)) return true;
    // Hiragana, Katakana, Bopomofo, CJK Unified Ideographs, Hangul Syllables.
    if ((cp >= 0x3041 and cp <= 0x30FF) or (cp >= 0x3400 and cp <= 0x4DBF) or (cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= 0xAC00 and cp <= 0xD7A3)) return true;
    if (cp >= 0x20000 and cp <= 0x2CEAF) return true;
    return false;
}

fn isNumber(cp: u21) bool {
    if (cp >= '0' and cp <= '9') return true;
    // Common superscript/subscript/fullwidth digits.
    if (cp >= 0xFF10 and cp <= 0xFF19) return true;
    return false;
}

fn isSpace(cp: u21) bool {
    return switch (cp) {
        ' ', '\t', '\n', '\r', 0x0B, 0x0C, 0x00A0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn matchContraction(s: []const u8) usize {
    if (s.len < 2 or s[0] != '\'') return 0;
    const c1 = std.ascii.toLower(s[1]);
    if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return 2;
    if (s.len >= 3) {
        const c2 = std.ascii.toLower(s[2]);
        if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) return 3;
    }
    return 0;
}

/// Returns the next pre-tokenizer chunk from `s` (`s.len > 0`).
pub fn nextQwenChunk(s: []const u8) []const u8 {
    // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    const contr = matchContraction(s);
    if (contr > 0) return s[0..contr];

    const c0 = nextCp(s, 0);

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if (isLetter(c0.cp)) {
        var pos = c0.len;
        while (pos < s.len) {
            const next = nextCp(s, pos);
            if (!isLetter(next.cp)) break;
            pos += next.len;
        }
        return s[0..pos];
    }
    if (!isNewline(c0.cp) and !isNumber(c0.cp) and c0.len < s.len) {
        const c1 = nextCp(s, c0.len);
        if (isLetter(c1.cp)) {
            var pos = c0.len + c1.len;
            while (pos < s.len) {
                const next = nextCp(s, pos);
                if (!isLetter(next.cp)) break;
                pos += next.len;
            }
            return s[0..pos];
        }
    }

    // 3. \p{N} (single digit)
    if (isNumber(c0.cp)) return s[0..c0.len];

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    {
        var start_sym: usize = 0;
        if (c0.cp == ' ' and c0.len < s.len) {
            const after = nextCp(s, c0.len);
            if (!isSpace(after.cp) and !isLetter(after.cp) and !isNumber(after.cp)) {
                start_sym = c0.len;
            }
        }
        const first_sym = nextCp(s, start_sym);
        if (!isSpace(first_sym.cp) and !isLetter(first_sym.cp) and !isNumber(first_sym.cp)) {
            var pos = start_sym + first_sym.len;
            while (pos < s.len) {
                const next = nextCp(s, pos);
                if (isSpace(next.cp) or isLetter(next.cp) or isNumber(next.cp)) break;
                pos += next.len;
            }
            while (pos < s.len) {
                const next = nextCp(s, pos);
                if (!isNewline(next.cp)) break;
                pos += next.len;
            }
            return s[0..pos];
        }
    }

    // 5. \s*[\r\n]+  (if whitespace run contains a newline, consume up through last contiguous newline)
    if (isSpace(c0.cp)) {
        var pos: usize = 0;
        var last_nl_end: usize = 0;
        while (pos < s.len) {
            const next = nextCp(s, pos);
            if (!isSpace(next.cp)) break;
            pos += next.len;
            if (isNewline(next.cp)) last_nl_end = pos;
        }
        if (last_nl_end > 0) return s[0..last_nl_end];

        // 6. \s+(?!\S): if followed by non-space and run has > 1 whitespace char, leave last whitespace for next chunk.
        if (pos < s.len) {
            // Find start of last whitespace char before `pos`.
            var prev: usize = 0;
            var cur: usize = 0;
            while (cur < pos) {
                prev = cur;
                cur += nextCp(s, cur).len;
            }
            if (prev > 0) return s[0..prev];
        }
        // 7. \s+
        return s[0..pos];
    }

    return s[0..c0.len];
}

test "qwen4 pre-tokenizer splits digits, contractions, french accents, and spaces" {
    const sample = "It's 2026:   café\n\n  foo";
    var chunks: [16][]const u8 = undefined;
    var count: usize = 0;
    var pos: usize = 0;
    while (pos < sample.len) {
        const ch = nextQwenChunk(sample[pos..]);
        chunks[count] = ch;
        count += 1;
        pos += ch.len;
    }
    const expected = [_][]const u8{
        "It",   "'s", " ",    "2", "0", "2", "6", ":", "  ",
        " café",
        "\n\n", " ",  " foo",
    };
    try std.testing.expectEqual(expected.len, count);
    for (expected, 0..) |exp, i| {
        try std.testing.expectEqualStrings(exp, chunks[i]);
    }
}

test "StreamDecoder buffers incomplete multi-byte UTF-8 across token boundaries" {
    const gpa = std.testing.allocator;
    var dec: StreamDecoder = .{};
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(gpa);

    // "é" is 0xC3 0xA9, split across two tokens.
    try dec.push(&.{ 'c', 'a', 'f', 0xC3 }, gpa, &out);
    try std.testing.expectEqualStrings("caf", out.items);
    try dec.push(&.{ 0xA9, '!' }, gpa, &out);
    try std.testing.expectEqualStrings("café!", out.items);
}
