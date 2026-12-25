//! Byte-level BPE tokenizer and exact `o200k` / Llama-4 pre-tokenizer chunker
//! for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! Loads `tokenizer.ggml.{tokens, merges, token_type, ...}` directly from
//! `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`202,048` tokens, `439,802` merges,
//! `2,048` control tokens) via `tokenizer.Tokenizer.fromGguf`, paired with
//! Muse-Glimmer's exact `tokenizer.json` regex pre-tokenizer (`\p{N}{1,3}`,
//! trailing English contractions, CamelCase splits, trailing `/` punctuation).

const std = @import("std");
const tokenizer = @import("tokenizer");
const weights = @import("weights");
const cfg_mod = @import("config.zig");
const loader_mod = @import("loader.zig");

const Allocator = std.mem.Allocator;

/// Canonical Muse-Glimmer-1.5 special token IDs (`200,000..202,047`).
pub const SpecialIds = struct {
    bos: u32 = cfg_mod.default_bos_token_id,
    eos: u32 = cfg_mod.default_eos_token_id,
    eom: u32 = 200_007,
    eot: u32 = cfg_mod.default_eot_token_id,
    pad: u32 = cfg_mod.default_pad_token_id,
    start: u32 = 200_022,
    message: u32 = 200_023,
    image: u32 = 200_090,
    video: u32 = 200_091,
    patch: u32 = 200_092,
    mask: u32 = 201_818,
};

/// Errors returned by `GlimmerTokenizer`.
pub const Error = error{
    OutOfMemory,
    UnknownToken,
} || tokenizer.Error || weights.gguf.ParseFileError;

/// Byte-level BPE tokenizer for Muse-Glimmer-1.5-30B wrapping `tokenizer.Tokenizer`.
pub const GlimmerTokenizer = struct {
    base: tokenizer.Tokenizer,
    special: SpecialIds,
    is_special_table: []bool,

    /// Loads `GlimmerTokenizer` directly from a Muse-Glimmer GGUF file path.
    pub fn loadFromGgufPath(gpa: Allocator, io: std.Io, gguf_path: []const u8) Error!GlimmerTokenizer {
        var diag: weights.gguf.Diagnostic = .{};
        var header = try loader_mod.parseGgufPath(gpa, io, gguf_path, &diag);
        defer header.deinit();
        return fromGgufHeader(gpa, &header);
    }

    /// Loads `GlimmerTokenizer` from an already-parsed GGUF header.
    pub fn fromGgufHeader(gpa: Allocator, header: *const weights.gguf.Header) Error!GlimmerTokenizer {
        var base = try tokenizer.Tokenizer.fromGguf(gpa, header);
        errdefer base.deinit();

        var special: SpecialIds = .{};
        if (base.bos_id) |id| special.bos = id;
        special.eos = base.eos_id;
        special.pad = base.pad_id;
        if (base.bpe_to_id.get("<|begin_of_text|>")) |id| special.bos = id;
        if (base.bpe_to_id.get("<|end_of_text|>")) |id| special.eos = id;
        if (base.bpe_to_id.get("<|eom|>")) |id| special.eom = id;
        if (base.bpe_to_id.get("<|eot|>")) |id| special.eot = id;
        if (base.bpe_to_id.get("<|finetune_right_pad|>")) |id| special.pad = id;
        if (base.bpe_to_id.get("<|start|>")) |id| special.start = id;
        if (base.bpe_to_id.get("<|message|>")) |id| special.message = id;
        if (base.bpe_to_id.get("<|image|>")) |id| special.image = id;
        if (base.bpe_to_id.get("<|video|>")) |id| special.video = id;
        if (base.bpe_to_id.get("<|patch|>")) |id| special.patch = id;
        special.eot = header.getInt(u32, "tokenizer.ggml.eot_token_id") catch special.eot;
        special.mask = header.getInt(u32, "tokenizer.ggml.mask_token_id") catch special.mask;

        const is_special_table = try gpa.alloc(bool, base.vocab.len);
        @memset(is_special_table, false);
        for (base.specials) |sp| {
            if (sp.id < is_special_table.len) is_special_table[sp.id] = true;
        }

        return .{
            .base = base,
            .special = special,
            .is_special_table = is_special_table,
        };
    }

    /// Releases all tokenizer memory.
    pub fn deinit(self: *GlimmerTokenizer, gpa: Allocator) void {
        gpa.free(self.is_special_table);
        self.base.deinit();
        self.* = undefined;
    }

    /// Number of tokens in the loaded vocabulary (`202,048` for Muse-Glimmer-1.5).
    pub fn vocabSize(self: *const GlimmerTokenizer) usize {
        return self.base.vocabSize();
    }

    /// Returns `true` when `id` is a control/special token (`200,000..202,047`).
    pub fn isSpecial(self: *const GlimmerTokenizer, id: u32) bool {
        return id < self.is_special_table.len and self.is_special_table[id];
    }

    /// Returns `true` when `id` ends an assistant turn (`<|eot|>` or `<|end_of_text|>`).
    pub fn isStopToken(self: *const GlimmerTokenizer, id: u32) bool {
        return id == self.special.eot or id == self.special.eos;
    }

    /// Returns the raw byte piece for `id` (or `""` if out of range).
    pub fn tokenBytes(self: *const GlimmerTokenizer, id: u32) []const u8 {
        return self.base.tokenBytes(id);
    }

    /// Returns `true` if `raw_bytes` is mathematically guaranteed to exceed `max_ctx` tokens.
    pub fn exceedsMaxContextBytes(self: *const GlimmerTokenizer, raw_bytes: usize, max_ctx: u32) bool {
        return self.base.exceedsMaxContextBytes(raw_bytes, max_ctx);
    }

    /// Decodes a slice of token IDs into an allocated UTF-8 byte buffer.
    pub fn decode(self: *const GlimmerTokenizer, gpa: Allocator, ids: []const u32) Allocator.Error![]u8 {
        return self.base.decode(gpa, ids);
    }

    /// Decodes non-special token IDs only into an allocated UTF-8 byte buffer.
    pub fn decodeText(self: *const GlimmerTokenizer, gpa: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (ids) |id| {
            if (self.isSpecial(id)) continue;
            try out.appendSlice(gpa, self.tokenBytes(id));
        }
        return out.toOwnedSlice(gpa);
    }

    /// Encodes `text` using Muse-Glimmer's exact `o200k` / Llama-4 pre-tokenizer and GGUF BPE table.
    pub fn encodeInto(
        self: *const GlimmerTokenizer,
        gpa: Allocator,
        text: []const u8,
        allow_special: bool,
        out: *std.ArrayList(u32),
    ) Error!void {
        if (text.len == 0) return;
        if (!allow_special or self.base.specials.len == 0) {
            try self.encodePlain(gpa, text, out);
            return;
        }
        var cursor: usize = 0;
        var plain_start: usize = 0;
        while (cursor < text.len) {
            if (text[cursor] == '<') {
                if (self.matchSpecial(text[cursor..])) |sp_id| {
                    const sp_len = self.base.vocab[sp_id].len;
                    if (cursor > plain_start) {
                        try self.encodePlain(gpa, text[plain_start..cursor], out);
                    }
                    try out.append(gpa, sp_id);
                    cursor += sp_len;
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

    /// Encodes `text` into a newly allocated token ID slice.
    pub fn encode(self: *const GlimmerTokenizer, gpa: Allocator, text: []const u8, allow_special: bool) Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        try self.encodeInto(gpa, text, allow_special, &out);
        return out.toOwnedSlice(gpa);
    }

    /// Encodes `text` with optional leading `<|begin_of_text|>` (`add_bos`).
    pub fn encodeText(self: *const GlimmerTokenizer, gpa: Allocator, text: []const u8, add_special: bool) Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        if (add_special and self.base.add_bos) {
            try out.append(gpa, self.special.bos);
        }
        try self.encodeInto(gpa, text, add_special, &out);
        return out.toOwnedSlice(gpa);
    }

    /// Encodes the ATEM channel-switch sequence `<|eom|><|start|>assistant to=user<|message|>`
    /// used when `thinking_budget_tokens` terminates private `to=self` reasoning mid-turn.
    pub fn encodeForceUserChannel(self: *const GlimmerTokenizer, gpa: Allocator) Error![]u32 {
        return self.encode(gpa, "<|eom|><|start|>assistant to=user<|message|>", true);
    }

    fn matchSpecial(self: *const GlimmerTokenizer, slice: []const u8) ?u32 {
        for (self.base.specials) |sp| {
            if (sp.text.len <= slice.len and std.mem.startsWith(u8, slice, sp.text)) {
                return sp.id;
            }
        }
        return null;
    }

    fn encodePlain(self: *const GlimmerTokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayList(u32)) Error!void {
        var scratch: tokenizer.EncodeScratch = .{};
        defer scratch.deinit(gpa);
        var pos: usize = 0;
        while (pos < text.len) {
            const chunk = nextGlimmerChunk(text[pos..]);
            try self.base.encodeChunk(gpa, chunk, &scratch, out);
            pos += chunk.len;
        }
    }
};

// ============================================================================
// Exact Muse-Glimmer (`o200k` / Llama-4) Pre-Tokenizer Chunker
// ============================================================================

const nextCp = tokenizer.utf8.nextCp;
const isNumber = tokenizer.utf8.isNumber;
const isSpace = tokenizer.utf8.isSpace;
const isNewline = tokenizer.utf8.isNewline;
const matchContraction = tokenizer.utf8.matchContraction;

fn isUpperOrTitle(cp: u21) bool {
    if (cp >= 'A' and cp <= 'Z') return true;
    if (cp >= 0x00C0 and cp <= 0x00D6) return true;
    if (cp >= 0x00D8 and cp <= 0x00DE) return true;
    if (cp >= 0x0391 and cp <= 0x03A9) return true;
    if (cp >= 0x0410 and cp <= 0x042F) return true;
    return false;
}

fn isLower(cp: u21) bool {
    if (cp >= 'a' and cp <= 'z') return true;
    if (cp >= 0x00DF and cp <= 0x00F6) return true;
    if (cp >= 0x00F8 and cp <= 0x00FF) return true;
    if (cp >= 0x03B1 and cp <= 0x03C9) return true;
    if (cp >= 0x0430 and cp <= 0x044F) return true;
    return false;
}

fn isOtherLetterOrMark(cp: u21) bool {
    if (cp < 0x80) return false;
    if (isUpperOrTitle(cp) or isLower(cp)) return false;
    if (cp >= 0x0100 and cp <= 0x024F) return true;
    if (cp >= 0x0300 and cp <= 0x036F) return true;
    if ((cp >= 0x0370 and cp <= 0x052F) or (cp >= 0x0590 and cp <= 0x06FF)) return true;
    if ((cp >= 0x0900 and cp <= 0x0E7F) or (cp >= 0x1100 and cp <= 0x11FF) or (cp >= 0x1E00 and cp <= 0x1FFF)) return true;
    if ((cp >= 0x3041 and cp <= 0x30FF) or (cp >= 0x3400 and cp <= 0x4DBF) or (cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= 0xAC00 and cp <= 0xD7A3)) return true;
    if (cp >= 0x20000 and cp <= 0x2CEAF) return true;
    return false;
}

fn isLetter(cp: u21) bool {
    return isUpperOrTitle(cp) or isLower(cp) or isOtherLetterOrMark(cp);
}

fn isUpperClass(cp: u21) bool {
    return isUpperOrTitle(cp) or isOtherLetterOrMark(cp);
}

fn isLowerClass(cp: u21) bool {
    return isLower(cp) or isOtherLetterOrMark(cp);
}

fn matchWordBranch(s: []const u8, start: usize, require_lower: bool) usize {
    var pos = start;
    var upper_cnt: usize = 0;
    while (pos < s.len) {
        const c = nextCp(s, pos);
        if (!isUpperClass(c.cp) or isLower(c.cp)) break;
        pos += c.len;
        upper_cnt += 1;
    }
    var lower_cnt: usize = 0;
    while (pos < s.len) {
        const c = nextCp(s, pos);
        if (!isLowerClass(c.cp)) break;
        pos += c.len;
        lower_cnt += 1;
    }
    if (require_lower) {
        if (lower_cnt == 0) return 0;
    } else if (upper_cnt == 0) {
        return 0;
    }
    pos += matchContraction(s[pos..]);
    return pos;
}

/// Returns the next Muse-Glimmer (`o200k` / Llama-4) pre-tokenizer chunk from `s` (`s.len > 0`).
pub fn nextGlimmerChunk(s: []const u8) []const u8 {
    const c0 = nextCp(s, 0);

    const has_prefix = !isNewline(c0.cp) and !isLetter(c0.cp) and !isNumber(c0.cp);
    const word_start: usize = if (has_prefix) c0.len else 0;
    if (word_start < s.len) {
        const cw = nextCp(s, word_start);
        if (isLetter(cw.cp)) {
            const end1 = matchWordBranch(s, word_start, true);
            if (end1 > word_start) return s[0..end1];
            const end2 = matchWordBranch(s, word_start, false);
            if (end2 > word_start) return s[0..end2];
        }
    }

    if (isNumber(c0.cp)) {
        var pos = c0.len;
        var digits: u32 = 1;
        while (pos < s.len and digits < 3) {
            const c = nextCp(s, pos);
            if (!isNumber(c.cp)) break;
            pos += c.len;
            digits += 1;
        }
        return s[0..pos];
    }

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
                if (!isNewline(next.cp) and next.cp != '/') break;
                pos += next.len;
            }
            return s[0..pos];
        }
    }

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

        if (pos < s.len) {
            var prev: usize = 0;
            var cur: usize = 0;
            while (cur < pos) {
                prev = cur;
                cur += nextCp(s, cur).len;
            }
            if (prev > 0) return s[0..prev];
        }
        return s[0..pos];
    }

    return s[0..c0.len];
}

// ============================================================================
// Unit Tests
// ============================================================================

test "nextGlimmerChunk matches o200k / Llama-4 digits, contractions, CamelCase, and punctuation" {
    const sample = "It's 2026: getElementById(123456) </atem:invoke>\n\n";
    var chunks: [32][]const u8 = undefined;
    var count: usize = 0;
    var pos: usize = 0;
    while (pos < sample.len) {
        const ch = nextGlimmerChunk(sample[pos..]);
        chunks[count] = ch;
        count += 1;
        pos += ch.len;
    }
    const expected = [_][]const u8{
        "It's",  " ", "202", "6",   ":", " get", "Element", "By",
        "Id",    "(", "123", "456", ")", " </",  "atem",    ":invoke",
        ">\n\n",
    };
    try std.testing.expectEqual(expected.len, count);
    for (expected, 0..) |exp, i| {
        try std.testing.expectEqualStrings(exp, chunks[i]);
    }
}
