//! Shared UTF-8 streaming decoder, Unicode codepoint classification, and Qwen
//! pre-tokenizer chunking shared across `tokenizer/root.zig`, `tokenizer/tekken.zig`,
//! and `glimmer/bpe.zig` (`#163`).

const std = @import("std");
const Allocator = std.mem.Allocator;

/// UTF-8 replacement character (U+FFFD) emitted for ill-formed byte sequences (`#53`).
pub const utf8_replacement = "\xef\xbf\xbd";

/// UTF-8 safe streaming decoder that buffers incomplete valid multi-byte
/// sequences across consecutive tokens and replaces any ill-formed byte
/// sequence (or truncated tail on `flush`) with U+FFFD so SSE deltas and JSON
/// strings are always valid UTF-8 (`#53`, `#163`).
pub const StreamDecoder = struct {
    pending: [4]u8 = @splat(0),
    pending_len: u8 = 0,
    expected_len: u8 = 0,

    /// Appends `raw` token bytes and writes strictly valid UTF-8 into `out`,
    /// buffering at most 3 trailing bytes of a valid incomplete sequence.
    pub fn push(self: *StreamDecoder, raw: []const u8, gpa: Allocator, out: *std.ArrayList(u8)) Allocator.Error!void {
        if (raw.len == 0) return;
        var i: usize = 0;
        while (i < raw.len) {
            if (self.pending_len == 0) {
                const ascii_start = i;
                while (i < raw.len and raw[i] < 0x80) : (i += 1) {}
                if (i > ascii_start) {
                    try out.appendSlice(gpa, raw[ascii_start..i]);
                    if (i >= raw.len) break;
                }
                const b = raw[i];
                i += 1;
                if (utf8ExpectedLen(b)) |exp| {
                    self.pending[0] = b;
                    self.pending_len = 1;
                    self.expected_len = exp;
                } else {
                    try out.appendSlice(gpa, utf8_replacement);
                }
            } else {
                const b = raw[i];
                if (isValidUtf8Continuation(self.pending[0], self.pending_len, b)) {
                    i += 1;
                    self.pending[self.pending_len] = b;
                    self.pending_len += 1;
                    if (self.pending_len == self.expected_len) {
                        try out.appendSlice(gpa, self.pending[0..self.pending_len]);
                        self.pending_len = 0;
                        self.expected_len = 0;
                    }
                } else {
                    // Maximal subpart of an ill-formed sequence: emit U+FFFD and
                    // re-evaluate `b` from the idle state (do not advance `i`).
                    try out.appendSlice(gpa, utf8_replacement);
                    self.pending_len = 0;
                    self.expected_len = 0;
                }
            }
        }
    }

    /// Flushes any incomplete multi-byte prefix at end-of-stream or control
    /// boundaries (`<think>` / `</think>`) as U+FFFD (`#53`).
    pub fn flush(self: *StreamDecoder, gpa: Allocator, out: *std.ArrayList(u8)) Allocator.Error!void {
        if (self.pending_len > 0) {
            try out.appendSlice(gpa, utf8_replacement);
            self.pending_len = 0;
            self.expected_len = 0;
        }
    }
};

fn utf8ExpectedLen(lead: u8) ?u8 {
    return switch (lead) {
        0xC2...0xDF => 2,
        0xE0...0xEF => 3,
        0xF0...0xF4 => 4,
        else => null,
    };
}

fn isValidUtf8Continuation(lead: u8, pos: u8, b: u8) bool {
    if (pos == 1) {
        return switch (lead) {
            0xE0 => b >= 0xA0 and b <= 0xBF,
            0xED => b >= 0x80 and b <= 0x9F,
            0xF0 => b >= 0x90 and b <= 0xBF,
            0xF4 => b >= 0x80 and b <= 0x8F,
            else => (b & 0xC0) == 0x80,
        };
    }
    return (b & 0xC0) == 0x80;
}

/// Decoded Unicode scalar value and its UTF-8 byte length.
pub const Cp = struct {
    cp: u21,
    len: usize,
};

/// Decodes a single 1..4 byte UTF-8 slice into a Unicode scalar value, or `null` if invalid.
pub fn decodeCodepoint(slice: []const u8) ?u21 {
    return switch (slice.len) {
        1 => if (slice[0] < 0x80) slice[0] else null,
        2 => std.unicode.utf8Decode2(slice[0..2].*) catch null,
        3 => std.unicode.utf8Decode3(slice[0..3].*) catch null,
        4 => std.unicode.utf8Decode4(slice[0..4].*) catch null,
        else => null,
    };
}

/// Decodes the UTF-8 codepoint starting at `s[pos]`, falling back to a 1-byte raw value on invalid UTF-8.
pub fn nextCp(s: []const u8, pos: usize) Cp {
    const len = std.unicode.utf8ByteSequenceLength(s[pos]) catch return .{ .cp = s[pos], .len = 1 };
    if (pos + len > s.len) return .{ .cp = s[pos], .len = 1 };
    const cp = decodeCodepoint(s[pos .. pos + len]) orelse return .{ .cp = s[pos], .len = 1 };
    return .{ .cp = cp, .len = len };
}

/// True when `cp` belongs to common Unicode letter ranges (`\p{L}`).
pub fn isLetter(cp: u21) bool {
    if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if ((cp >= 0x00C0 and cp <= 0x00D6) or (cp >= 0x00D8 and cp <= 0x00F6) or (cp >= 0x00F8 and cp <= 0x024F)) return true;
    if ((cp >= 0x0370 and cp <= 0x052F) or (cp >= 0x0590 and cp <= 0x06FF)) return true;
    if ((cp >= 0x0900 and cp <= 0x0E7F) or (cp >= 0x1100 and cp <= 0x11FF) or (cp >= 0x1E00 and cp <= 0x1FFF)) return true;
    if ((cp >= 0x3041 and cp <= 0x30FF) or (cp >= 0x3400 and cp <= 0x4DBF) or (cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= 0xAC00 and cp <= 0xD7A3)) return true;
    if (cp >= 0x20000 and cp <= 0x2CEAF) return true;
    return false;
}

/// True when `cp` is an ASCII or fullwidth decimal digit (`\p{N}`).
pub fn isNumber(cp: u21) bool {
    return (cp >= '0' and cp <= '9') or (cp >= 0xFF10 and cp <= 0xFF19);
}

/// True when `cp` is ASCII or common Unicode whitespace (`\s`).
pub fn isSpace(cp: u21) bool {
    return switch (cp) {
        ' ', '\t', '\n', '\r', 0x0B, 0x0C, 0x00A0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

/// True for CR/LF newline characters.
pub fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

/// Matches English contractions `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at the start of `s`.
pub fn matchContraction(s: []const u8) usize {
    if (s.len < 2 or s[0] != '\'') return 0;
    const c1 = std.ascii.toLower(s[1]);
    if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return 2;
    if (s.len >= 3) {
        const c2 = std.ascii.toLower(s[2]);
        if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) return 3;
    }
    return 0;
}

/// Returns the next Qwen2 / Qwen4 pre-tokenizer chunk from `s` (`s.len > 0`).
pub fn nextQwenChunk(s: []const u8) []const u8 {
    const contr = matchContraction(s);
    if (contr > 0) return s[0..contr];

    const c0 = nextCp(s, 0);

    // [^\r\n\p{L}\p{N}]?\p{L}+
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

    // \p{N} (single digit)
    if (isNumber(c0.cp)) return s[0..c0.len];

    //  ?[^\s\p{L}\p{N}]+[\r\n]*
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

    // \s*[\r\n]+ | \s+(?!\S) | \s+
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
