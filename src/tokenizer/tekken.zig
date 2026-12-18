//! Pure-Zig Tekken v15 JSON tokenizer (`tekken.json`, Mistral Large 5 / NemoChonk).
//!
//! Layout of `tekken.json`:
//!   - `config.default_num_special_tokens`: `1000` (IDs `0..999` are special/control tokens).
//!   - `special_tokens`: `[{ "rank": id, "token_str": "<s>", "is_control": true }, ...]`.
//!   - `vocab`: `[{ "rank": r, "token_bytes": "<base64>", "token_str": "..." }, ...]`,
//!     where final token ID = `num_special + rank` (`1000..262143`).
//!
//! Zero external dependencies; explicit allocators everywhere; O(N) byte-pair
//! merging per pre-tokenized chunk using a `StringHashMapUnmanaged` rank table.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Errors returned while loading or using a Tekken tokenizer.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    InvalidJson,
    InvalidBase64,
    InvalidVocab,
    OutOfMemory,
};

/// Loaded Tekken v15 tokenizer (`special_tokens` + base64 byte BPE `vocab`).
pub const TekkenTokenizer = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    num_special: u32,
    vocab_size: u32,
    bos_id: u32,
    eos_id: u32,
    inst_open_id: u32,
    inst_close_id: u32,
    sys_open_id: u32,
    sys_close_id: u32,
    /// `token_bytes[id]` holds the raw UTF-8/byte payload for `id < vocab_size`.
    id_to_bytes: [][]const u8,
    /// `is_special[id]` is true for `id < num_special`.
    is_special: []bool,
    /// Maps raw byte slice -> BPE rank (`0..vocab.len-1`). Token ID = `num_special + rank`.
    bytes_to_rank: std.StringHashMapUnmanaged(u32),
    /// Maps special token string -> token ID (`0..num_special-1`).
    special_to_id: std.StringHashMapUnmanaged(u32),
    /// Single-byte token rank lookup (`byte -> rank`), avoiding hashmap probes for 1-byte pieces.
    single_byte_rank: [256]u32,

    /// Loads `tekken.json` from disk.
    pub fn loadFile(gpa: Allocator, io: std.Io, path: []const u8) Error!TekkenTokenizer {
        const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);
        const stat = file.stat(io) catch return error.ReadFailed;
        const buf = try gpa.alloc(u8, @intCast(stat.size));
        defer gpa.free(buf);
        const n = file.readPositionalAll(io, buf, 0) catch return error.ReadFailed;
        if (n != buf.len) return error.ReadFailed;
        return parseSlice(gpa, buf);
    }

    /// Parses `tekken.json` from an in-memory JSON slice.
    pub fn parseSlice(gpa: Allocator, json_bytes: []const u8) Error!TekkenTokenizer {
        var parsed = std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const root = parsed.value.object;

        const cfg_v = root.get("config") orelse return error.InvalidJson;
        if (cfg_v != .object) return error.InvalidJson;
        const num_special_v = cfg_v.object.get("default_num_special_tokens") orelse return error.InvalidJson;
        const vocab_size_v = cfg_v.object.get("default_vocab_size") orelse return error.InvalidJson;
        if (num_special_v != .integer or vocab_size_v != .integer) return error.InvalidJson;
        const num_special: u32 = @intCast(num_special_v.integer);
        const vocab_size: u32 = @intCast(vocab_size_v.integer);
        if (vocab_size <= num_special) return error.InvalidVocab;

        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const id_to_bytes = try aa.alloc([]const u8, vocab_size);
        @memset(id_to_bytes, "");
        const is_special = try aa.alloc(bool, vocab_size);
        @memset(is_special, false);

        var special_to_id: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer special_to_id.deinit(gpa);
        if (root.get("special_tokens")) |sp_arr| {
            if (sp_arr != .array) return error.InvalidJson;
            try special_to_id.ensureTotalCapacity(gpa, @intCast(sp_arr.array.items.len));
            for (sp_arr.array.items) |item| {
                if (item != .object) continue;
                const rk = item.object.get("rank") orelse continue;
                const ts = item.object.get("token_str") orelse continue;
                if (rk != .integer or ts != .string) continue;
                const tid: u32 = @intCast(rk.integer);
                if (tid >= vocab_size) continue;
                const dup = try aa.dupe(u8, ts.string);
                id_to_bytes[tid] = dup;
                is_special[tid] = true;
                special_to_id.putAssumeCapacity(dup, tid);
            }
        }

        const vocab_v = root.get("vocab") orelse return error.InvalidJson;
        if (vocab_v != .array) return error.InvalidJson;
        const items = vocab_v.array.items;

        var bytes_to_rank: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer bytes_to_rank.deinit(gpa);
        try bytes_to_rank.ensureTotalCapacity(gpa, @intCast(items.len));

        var single_byte_rank: [256]u32 = @splat(std.math.maxInt(u32));
        const decoder = std.base64.standard.Decoder;

        for (items) |item| {
            if (item != .object) return error.InvalidJson;
            const rk_v = item.object.get("rank") orelse return error.InvalidJson;
            const b64_v = item.object.get("token_bytes") orelse return error.InvalidJson;
            if (rk_v != .integer or b64_v != .string) return error.InvalidJson;
            const rank: u32 = @intCast(rk_v.integer);
            const tid = num_special + rank;
            if (tid >= vocab_size) continue;

            const dec_len = decoder.calcSizeForSlice(b64_v.string) catch return error.InvalidBase64;
            const raw = try aa.alloc(u8, dec_len);
            decoder.decode(raw, b64_v.string) catch return error.InvalidBase64;

            id_to_bytes[tid] = raw;
            bytes_to_rank.putAssumeCapacity(raw, rank);
            if (raw.len == 1 and single_byte_rank[raw[0]] == std.math.maxInt(u32)) {
                single_byte_rank[raw[0]] = rank;
            }
        }

        return .{
            .gpa = gpa,
            .arena = arena,
            .num_special = num_special,
            .vocab_size = vocab_size,
            .bos_id = special_to_id.get("<s>") orelse 1,
            .eos_id = special_to_id.get("</s>") orelse 2,
            .inst_open_id = special_to_id.get("[INST]") orelse 3,
            .inst_close_id = special_to_id.get("[/INST]") orelse 4,
            .sys_open_id = special_to_id.get("[SYSTEM_PROMPT]") orelse 17,
            .sys_close_id = special_to_id.get("[/SYSTEM_PROMPT]") orelse 18,
            .id_to_bytes = id_to_bytes,
            .is_special = is_special,
            .bytes_to_rank = bytes_to_rank,
            .special_to_id = special_to_id,
            .single_byte_rank = single_byte_rank,
        };
    }

    /// Releases all tokenizer memory.
    pub fn deinit(self: *TekkenTokenizer) void {
        self.bytes_to_rank.deinit(self.gpa);
        self.special_to_id.deinit(self.gpa);
        self.arena.deinit();
        self.* = undefined;
    }

    /// Encodes `text` into Tekken token IDs (optionally prepending BOS `<s>`).
    pub fn encode(self: *const TekkenTokenizer, gpa: Allocator, text: []const u8, add_bos: bool) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        if (add_bos) try out.append(gpa, self.bos_id);

        // Split into Tekken-compatible word/number/punct/whitespace chunks and BPE-merge each.
        var pos: usize = 0;
        while (pos < text.len) {
            const end = nextChunkEnd(text, pos);
            try self.encodeChunk(gpa, text[pos..end], &out);
            pos = end;
        }
        return out.toOwnedSlice(gpa);
    }

    /// Encodes a single-turn user instruction in Mistral v15 chat format:
    /// `<s>[INST] <prompt> [/INST]` (no extra space around control tokens).
    pub fn encodeChat(self: *const TekkenTokenizer, gpa: Allocator, prompt: []const u8) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        try out.append(gpa, self.bos_id);
        try out.append(gpa, self.inst_open_id);
        var pos: usize = 0;
        while (pos < prompt.len) {
            const end = nextChunkEnd(prompt, pos);
            try self.encodeChunk(gpa, prompt[pos..end], &out);
            pos = end;
        }
        try out.append(gpa, self.inst_close_id);
        return out.toOwnedSlice(gpa);
    }

    /// Decodes a sequence of token IDs into a newly allocated UTF-8 byte slice.
    pub fn decode(self: *const TekkenTokenizer, gpa: Allocator, ids: []const u32, skip_special: bool) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (ids) |tid| {
            if (tid >= self.vocab_size) continue;
            if (skip_special and self.is_special[tid]) continue;
            try out.appendSlice(gpa, self.id_to_bytes[tid]);
        }
        return out.toOwnedSlice(gpa);
    }

    /// Returns the raw byte slice for one token ID (`""` if out of range).
    pub fn piece(self: *const TekkenTokenizer, tid: u32) []const u8 {
        if (tid >= self.vocab_size) return "";
        return self.id_to_bytes[tid];
    }

    fn encodeChunk(self: *const TekkenTokenizer, gpa: Allocator, chunk: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
        if (chunk.len == 0) return;
        if (self.bytes_to_rank.get(chunk)) |rank| {
            try out.append(gpa, self.num_special + rank);
            return;
        }

        // Standard Tiktoken byte-level BPE merge loop on slice spans within `chunk`.
        const Span = struct { start: usize, end: usize };
        var spans: std.ArrayList(Span) = .empty;
        defer spans.deinit(gpa);
        try spans.ensureTotalCapacity(gpa, chunk.len);
        for (0..chunk.len) |i| spans.appendAssumeCapacity(.{ .start = i, .end = i + 1 });

        while (spans.items.len > 1) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: ?usize = null;
            for (0..spans.items.len - 1) |i| {
                const merged = chunk[spans.items[i].start..spans.items[i + 1].end];
                if (self.bytes_to_rank.get(merged)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            const idx = best_idx orelse break;
            spans.items[idx].end = spans.items[idx + 1].end;
            _ = spans.orderedRemove(idx + 1);
        }

        for (spans.items) |sp| {
            const sub = chunk[sp.start..sp.end];
            if (sub.len == 1) {
                const r = self.single_byte_rank[sub[0]];
                if (r != std.math.maxInt(u32)) {
                    try out.append(gpa, self.num_special + r);
                }
            } else if (self.bytes_to_rank.get(sub)) |rank| {
                try out.append(gpa, self.num_special + rank);
            }
        }
    }
};

fn isAsciiAlpha(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c >= 0x80;
}

fn isAsciiDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

/// Fast ASCII+UTF-8 pre-tokenizer approximating Tekken's regex pattern.
fn nextChunkEnd(s: []const u8, start: usize) usize {
    const n = s.len;
    const c0 = s[start];
    // Optional leading space + word
    if (c0 == ' ' and start + 1 < n and isAsciiAlpha(s[start + 1])) {
        var i = start + 2;
        while (i < n and isAsciiAlpha(s[i])) : (i += 1) {}
        return i;
    }
    if (isAsciiAlpha(c0)) {
        var i = start + 1;
        while (i < n and isAsciiAlpha(s[i])) : (i += 1) {}
        return i;
    }
    // 1..3 digits
    if (isAsciiDigit(c0)) {
        var i = start + 1;
        while (i < n and i - start < 3 and isAsciiDigit(s[i])) : (i += 1) {}
        return i;
    }
    // Newlines
    if (c0 == '\r' or c0 == '\n') {
        var i = start + 1;
        while (i < n and (s[i] == '\r' or s[i] == '\n')) : (i += 1) {}
        return i;
    }
    // Whitespace run (keep trailing space attached to next word)
    if (isSpace(c0)) {
        var i = start + 1;
        while (i < n and (s[i] == ' ' or s[i] == '\t')) : (i += 1) {}
        if (i - start > 1 and i < n and s[i - 1] == ' ' and isAsciiAlpha(s[i])) {
            return i - 1;
        }
        return i;
    }
    // Punctuation run (optional leading space already handled if space+punct)
    var i = start + 1;
    while (i < n and !isAsciiAlpha(s[i]) and !isAsciiDigit(s[i]) and !isSpace(s[i])) : (i += 1) {}
    return i;
}

test "TekkenTokenizer parses minimal JSON and round-trips BPE" {
    const gpa = std.testing.allocator;
    const sample =
        \\{
        \\  "config": { "default_num_special_tokens": 10, "default_vocab_size": 20 },
        \\  "special_tokens": [
        \\    { "rank": 1, "token_str": "<s>", "is_control": true },
        \\    { "rank": 2, "token_str": "</s>", "is_control": true },
        \\    { "rank": 3, "token_str": "[INST]", "is_control": true },
        \\    { "rank": 4, "token_str": "[/INST]", "is_control": true }
        \\  ],
        \\  "vocab": [
        \\    { "rank": 0, "token_bytes": "aA==" },
        \\    { "rank": 1, "token_bytes": "aQ==" },
        \\    { "rank": 2, "token_bytes": "IA==" },
        \\    { "rank": 3, "token_bytes": "aGk=" }
        \\  ]
        \\}
    ;
    var tok = try TekkenTokenizer.parseSlice(gpa, sample);
    defer tok.deinit();

    const ids = try tok.encode(gpa, "hi hi", true);
    defer gpa.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 13, 12, 13 }, ids);

    const dec = try tok.decode(gpa, ids, true);
    defer gpa.free(dec);
    try std.testing.expectEqualStrings("hi hi", dec);
}
