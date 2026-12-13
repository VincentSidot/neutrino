//! Zero-link-dependency runtime `libespeak-ng.so.1` IPA phonemizer,
//! VoXtream3 7-stream factored phoneme encoder, and `.vxp` speaker prompt
//! loader (`#74`).
//!
//! Uses `std.DynLib.open("libespeak-ng.so.1")` at runtime so `neutrino-serve`
//! never links against `libespeak-ng` at compile time and degrades cleanly on
//! systems where `espeak-ng` is not installed.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Errors returned while loading `libespeak-ng`, phonemizing text, or loading prompts.
pub const Error = error{
    LibraryNotFound,
    SymbolMissing,
    InitFailed,
    VoiceSetFailed,
    InvalidVocabJson,
    InvalidPromptFile,
    ReadFailed,
    OutOfMemory,
};

// espeak-ng C ABI constants (`espeak-ng/speak_lib.h`).
const audio_output_synchronous: c_int = 2;
const espeak_chars_utf8: c_int = 1;
const espeak_phonemes_ipa: c_int = 0x02;
// Bit 1 = IPA, bits 8..23 = separator character ('_' between phonemes, space between words).
const espeak_phonemes_ipa_delimited: c_int = 0x02 | (@as(c_int, '_') << 8);

const EspeakInitializeFn = *const fn (c_int, c_int, ?[*:0]const u8, c_int) callconv(.c) c_int;
const EspeakSetVoiceByNameFn = *const fn ([*:0]const u8) callconv(.c) c_int;
const EspeakTextToPhonemesFn = *const fn (*?[*:0]const u8, c_int, c_int) callconv(.c) ?[*:0]const u8;
const EspeakTerminateFn = *const fn () callconv(.c) c_int;

/// Number of factored phoneme streams in VoXtream3 multilingual checkpoints:
/// `[root, prefix(stress), suffix(length), punct, eow, tone, mark]`.
pub const num_streams: usize = 7;

/// Special token ID for padding in the `root` phoneme stream.
pub const root_pad: u16 = 0;
/// Special token ID for beginning-of-sequence in the `root` phoneme stream.
pub const root_bos: u16 = 1;
/// Special token ID for end-of-sequence in the `root` phoneme stream.
pub const root_eos: u16 = 2;
/// Special token ID for unknown/masked phonemes in the `root` phoneme stream.
pub const root_unk: u16 = 3;
/// Special token ID for acoustic prompt frames in the `root` phoneme stream.
pub const root_prompt: u16 = 4;
/// Number of reserved special tokens ahead of IPA roots in `phoneme_vocab.json`.
pub const num_root_special: u16 = 5;

/// One VoXtream3 factored phoneme row across all 7 streams.
pub const PhoneRow = [num_streams]u16;

/// Thread-safe runtime wrapper over `libespeak-ng.so.1` (espeak-ng is process-global).
pub const EspeakPhonemizer = struct {
    io: std.Io,
    mu: std.Io.Mutex = .init,
    lib: std.DynLib,
    setVoice: EspeakSetVoiceByNameFn,
    textToPhonemes: EspeakTextToPhonemesFn,
    terminate: ?EspeakTerminateFn,

    /// Dynamically opens `libespeak-ng.so.1` (or `libespeak-ng.so`) and initializes it in silent synchronous mode.
    pub fn open(io: std.Io) Error!EspeakPhonemizer {
        var lib = std.DynLib.open("libespeak-ng.so.1") catch
            (std.DynLib.open("libespeak-ng.so") catch return error.LibraryNotFound);
        errdefer lib.close();

        const fn_init = lib.lookup(EspeakInitializeFn, "espeak_Initialize") orelse return error.SymbolMissing;
        const fn_set_voice = lib.lookup(EspeakSetVoiceByNameFn, "espeak_SetVoiceByName") orelse return error.SymbolMissing;
        const fn_text = lib.lookup(EspeakTextToPhonemesFn, "espeak_TextToPhonemes") orelse return error.SymbolMissing;
        const fn_term = lib.lookup(EspeakTerminateFn, "espeak_Terminate");

        const sr = fn_init(audio_output_synchronous, 0, null, 0);
        if (sr < 0) return error.InitFailed;

        return .{
            .io = io,
            .lib = lib,
            .setVoice = fn_set_voice,
            .textToPhonemes = fn_text,
            .terminate = fn_term,
        };
    }

    /// Terminates espeak-ng and closes the shared library handle.
    pub fn deinit(self: *EspeakPhonemizer) void {
        if (self.terminate) |term| {
            _ = term();
        }
        self.lib.close();
        self.* = undefined;
    }

    /// Converts UTF-8 `text` into plain IPA phonemes for `lang` (e.g. `"fr"`, `"en-us"`, `"de"`).
    /// Caller owns the returned UTF-8 IPA string.
    pub fn textToIpa(self: *EspeakPhonemizer, gpa: Allocator, lang: []const u8, text: []const u8) Error![]u8 {
        return self.runTextToPhonemes(gpa, lang, text, espeak_phonemes_ipa);
    }

    /// Converts UTF-8 `text` into `_`-delimited IPA phonemes (`espeak-ng --ipa=1` mode),
    /// with `' '` between words and `'_'` between phonemes inside a word.
    pub fn textToDelimitedIpa(self: *EspeakPhonemizer, gpa: Allocator, lang: []const u8, text: []const u8) Error![]u8 {
        return self.runTextToPhonemes(gpa, lang, text, espeak_phonemes_ipa_delimited);
    }

    fn runTextToPhonemes(
        self: *EspeakPhonemizer,
        gpa: Allocator,
        lang: []const u8,
        text: []const u8,
        mode: c_int,
    ) Error![]u8 {
        const lang_z = try gpa.dupeSentinel(u8, mapLangCode(lang), 0);
        defer gpa.free(lang_z);
        const text_z = try gpa.dupeSentinel(u8, text, 0);
        defer gpa.free(text_z);

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        if (self.setVoice(lang_z.ptr) != 0) return error.VoiceSetFailed;

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);

        var cursor: ?[*:0]const u8 = text_z.ptr;
        while (cursor != null) {
            const raw_opt = self.textToPhonemes(&cursor, espeak_chars_utf8, mode);
            if (raw_opt) |raw_ptr| {
                const chunk = std.mem.span(raw_ptr);
                if (chunk.len > 0) {
                    if (out.items.len > 0) try out.append(gpa, ' ');
                    try out.appendSlice(gpa, chunk);
                }
            } else {
                break;
            }
        }
        return out.toOwnedSlice(gpa);
    }
};

fn mapLangCode(raw: []const u8) []const u8 {
    if (std.ascii.eqlIgnoreCase(raw, "en") or std.ascii.eqlIgnoreCase(raw, "en-us") or std.ascii.eqlIgnoreCase(raw, "en_us")) {
        return "en-us";
    }
    if (std.ascii.eqlIgnoreCase(raw, "fr-fr") or std.ascii.eqlIgnoreCase(raw, "fr_fr")) return "fr";
    return raw;
}

/// VoXtream3 multilingual factored phoneme vocabulary (`phoneme_vocab.json`).
pub const PhonemeVocab = struct {
    arena: std.heap.ArenaAllocator,
    roots: []const []const u8,
    tones: []const []const u8,
    marks: []const []const u8,

    /// Parses `phoneme_vocab.json` (`roots`, optional `tones`, `marks`).
    pub fn parseJson(gpa: Allocator, json_bytes: []const u8) Error!PhonemeVocab {
        const Schema = struct {
            roots: []const []const u8,
            tones: []const []const u8 = &.{},
            marks: []const []const u8 = &.{},
        };
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const parsed = std.json.parseFromSliceLeaky(Schema, arena.allocator(), json_bytes, .{
            .ignore_unknown_fields = true,
            .allocate = .alloc_always,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidVocabJson,
        };
        return .{
            .arena = arena,
            .roots = parsed.roots,
            .tones = parsed.tones,
            .marks = parsed.marks,
        };
    }

    /// Releases the vocabulary arena.
    pub fn deinit(self: *PhonemeVocab) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Looks up a normalized root phoneme string (`>= num_root_special`, or `null` if unknown).
    pub fn lookupRoot(self: *const PhonemeVocab, root: []const u8) ?u16 {
        for (self.roots, 0..) |r, idx| {
            if (std.mem.eql(u8, r, root)) return num_root_special + @as(u16, @intCast(idx));
        }
        return null;
    }

    /// Encodes a single IPA phoneme string into its 7-stream VoXtream3 factored row
    /// (`punct` and `eow` default to 0; callers set them on the last phoneme of each word).
    pub fn encodePhonemeRow(self: *const PhonemeVocab, raw_phone: []const u8) PhoneRow {
        var row: PhoneRow = .{ root_unk, 0, 0, 0, 0, 0, 0 };
        const trimmed = std.mem.trim(u8, raw_phone, " \t\r\n.,");
        if (trimmed.len == 0) return row;

        var prefix: u16 = 0;
        var has_long: bool = false;
        var root_buf: [64]u8 = undefined;
        var root_len: usize = 0;
        var tone_buf: [32]u8 = undefined;
        var tone_len: usize = 0;
        var mark_names: [8][]const u8 = undefined;
        var mark_count: usize = 0;

        // First scan: detect whether any Chao tone letter is present (glottal ˀ joins tone only then).
        var has_tone_letter = false;
        {
            var i: usize = 0;
            while (i < trimmed.len) {
                const cp_len = std.unicode.utf8ByteSequenceLength(trimmed[i]) catch 1;
                const step = @min(cp_len, trimmed.len - i);
                const cp = decodeUtf8Codepoint(trimmed[i .. i + step]);
                if (isToneLetter(cp)) has_tone_letter = true;
                i += step;
            }
        }

        // Second scan: split stress, tone, marks, aliases, tie-bars, and length marks.
        var pos: usize = 0;
        while (pos < trimmed.len) {
            const cp_len = std.unicode.utf8ByteSequenceLength(trimmed[pos]) catch 1;
            const step = @min(cp_len, trimmed.len - pos);
            const slice = trimmed[pos .. pos + step];
            const cp = decodeUtf8Codepoint(slice);
            pos += step;

            if (stressToken(cp)) |st| {
                if (prefix == 0) prefix = st;
                continue;
            }
            if (cp == 0x0361) continue; // tie bar '͡'
            if (has_tone_letter and (isToneLetter(cp) or cp == 0x02C0)) {
                if (tone_len + slice.len <= tone_buf.len) {
                    @memcpy(tone_buf[tone_len .. tone_len + slice.len], slice);
                    tone_len += slice.len;
                }
                continue;
            }
            if (markName(cp)) |mname| {
                // Insert deduplicated mark name.
                var dup = false;
                for (mark_names[0..mark_count]) |prev| {
                    if (std.mem.eql(u8, prev, mname)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup and mark_count < mark_names.len) {
                    mark_names[mark_count] = mname;
                    mark_count += 1;
                }
                continue;
            }
            // Alias normalization ('ε' -> 'ɛ', 'g' -> 'ɡ').
            const mapped: []const u8 = if (cp == 0x03B5) "\xc9\x9b" else if (cp == 'g') "\xc9\xa1" else slice;
            // Collapse consecutive 'ː' (U+02D0 = 0xCB 0x90).
            if (cp == 0x02D0 and root_len >= 2 and root_buf[root_len - 2] == 0xCB and root_buf[root_len - 1] == 0x90) {
                continue;
            }
            if (root_len + mapped.len <= root_buf.len) {
                @memcpy(root_buf[root_len .. root_len + mapped.len], mapped);
                root_len += mapped.len;
            }
        }

        // Strip trailing length mark 'ː' (0xCB 0x90).
        if (root_len >= 2 and root_buf[root_len - 2] == 0xCB and root_buf[root_len - 1] == 0x90) {
            has_long = true;
            root_len -= 2;
        }
        // Halve repeated root ("ss" -> "s" + long).
        var root_slice: []const u8 = root_buf[0..root_len];
        while (root_slice.len >= 2 and root_slice.len % 2 == 0) {
            const half = root_slice.len / 2;
            if (!std.mem.eql(u8, root_slice[0..half], root_slice[half..])) break;
            root_slice = root_slice[0..half];
            has_long = true;
        }

        const root_id = self.lookupRoot(root_slice) orelse return row;
        row[0] = root_id;
        row[1] = prefix;
        row[2] = if (has_long) 1 else 0;
        row[5] = self.lookupTone(tone_buf[0..tone_len]);
        row[6] = self.lookupMarks(mark_names[0..mark_count]);
        return row;
    }

    /// Encodes UTF-8 `text` in `lang` into VoXtream3 factored phoneme rows using
    /// `ph` (`libespeak-ng`), preserving word-final punctuation (`.,?!`) and EOW flags.
    pub fn encodeText(
        self: *const PhonemeVocab,
        gpa: Allocator,
        ph: *EspeakPhonemizer,
        lang: []const u8,
        text: []const u8,
    ) Error![]PhoneRow {
        var rows: std.ArrayList(PhoneRow) = .empty;
        errdefer rows.deinit(gpa);

        // Split on whitespace into words so punctuation attached to each word rides
        // cleanly onto that word's final phoneme (matching `voxtream`'s frontend).
        var word_it = std.mem.tokenizeAny(u8, text, " \t\r\n");
        while (word_it.next()) |raw_word| {
            var word = raw_word;
            // Strip leading punctuation / quotes.
            while (word.len > 0 and isLeadingTrimPunct(word[0])) {
                word = word[1..];
            }
            // Extract strongest trailing punctuation.
            var punct_id: u16 = 0;
            var punct_prio: u8 = 0;
            while (word.len > 0) {
                if (trailingPunctInfo(word[word.len - 1])) |info| {
                    if (info.prio > punct_prio) {
                        punct_id = info.id;
                        punct_prio = info.prio;
                    }
                    word = word[0 .. word.len - 1];
                } else if (isTrailingTrimPunct(word[word.len - 1])) {
                    word = word[0 .. word.len - 1];
                } else {
                    break;
                }
            }
            if (word.len == 0) {
                if (punct_id != 0 and rows.items.len > 0) {
                    rows.items[rows.items.len - 1][3] = punct_id;
                    rows.items[rows.items.len - 1][4] = 1;
                }
                continue;
            }

            const ipa = try ph.textToDelimitedIpa(gpa, lang, word);
            defer gpa.free(ipa);

            var sub_word_it = std.mem.tokenizeScalar(u8, ipa, ' ');
            var added_any = false;
            while (sub_word_it.next()) |ipa_word| {
                const start_idx = rows.items.len;
                var ph_it = std.mem.tokenizeScalar(u8, ipa_word, '_');
                while (ph_it.next()) |raw_ph| {
                    const r = self.encodePhonemeRow(raw_ph);
                    if (r[0] != root_unk or raw_ph.len > 0) {
                        try rows.append(gpa, r);
                        added_any = true;
                    }
                }
                if (rows.items.len > start_idx) {
                    rows.items[rows.items.len - 1][4] = 1; // EOW
                }
            }
            if (added_any and punct_id != 0) {
                rows.items[rows.items.len - 1][3] = punct_id;
                rows.items[rows.items.len - 1][4] = 1;
            }
        }
        return rows.toOwnedSlice(gpa);
    }

    /// Greedy longest-match encoding of an undelimited IPA string into root indices.
    pub fn encodeIpa(self: *const PhonemeVocab, gpa: Allocator, ipa: []const u8) Allocator.Error![]u16 {
        var ids: std.ArrayList(u16) = .empty;
        errdefer ids.deinit(gpa);

        var pos: usize = 0;
        while (pos < ipa.len) {
            var best_len: usize = 0;
            var best_id: u16 = 0;
            for (self.roots, 0..) |root, idx| {
                if (root.len > best_len and pos + root.len <= ipa.len and std.mem.eql(u8, ipa[pos .. pos + root.len], root)) {
                    best_len = root.len;
                    best_id = @intCast(idx);
                }
            }
            if (best_len > 0) {
                try ids.append(gpa, best_id);
                pos += best_len;
            } else {
                const cp_len = std.unicode.utf8ByteSequenceLength(ipa[pos]) catch 1;
                pos += @min(cp_len, ipa.len - pos);
            }
        }
        return ids.toOwnedSlice(gpa);
    }

    fn lookupTone(self: *const PhonemeVocab, tone: []const u8) u16 {
        if (tone.len == 0) return 0;
        for (self.tones, 0..) |t, i| {
            if (std.mem.eql(u8, t, tone)) return 1 + @as(u16, @intCast(i));
        }
        return 0;
    }

    fn lookupMarks(self: *const PhonemeVocab, names: [][]const u8) u16 {
        if (names.len == 0) return 0;
        // Sort mark names lexicographically to match Python's `"+".join(sorted(...))`.
        var i: usize = 1;
        while (i < names.len) : (i += 1) {
            const key = names[i];
            var j = i;
            while (j > 0 and std.mem.order(u8, names[j - 1], key) == .gt) : (j -= 1) {
                names[j] = names[j - 1];
            }
            names[j] = key;
        }
        var joined: [128]u8 = undefined;
        var pos: usize = 0;
        for (names, 0..) |name, idx| {
            if (idx > 0 and pos < joined.len) {
                joined[pos] = '+';
                pos += 1;
            }
            if (pos + name.len <= joined.len) {
                @memcpy(joined[pos .. pos + name.len], name);
                pos += name.len;
            }
        }
        const key_slice = joined[0..pos];
        for (self.marks, 0..) |m, idx| {
            if (std.mem.eql(u8, m, key_slice)) return 1 + @as(u16, @intCast(idx));
        }
        // Fallback: first mark present alone in vocab.
        for (self.marks, 0..) |m, idx| {
            for (names) |n| {
                if (std.mem.eql(u8, m, n)) return 1 + @as(u16, @intCast(idx));
            }
        }
        return 0;
    }
};

fn decodeUtf8Codepoint(bytes: []const u8) u21 {
    return switch (bytes.len) {
        1 => bytes[0],
        2 => std.unicode.utf8Decode2(bytes[0..2].*) catch 0,
        3 => std.unicode.utf8Decode3(bytes[0..3].*) catch 0,
        4 => std.unicode.utf8Decode4(bytes[0..4].*) catch 0,
        else => 0,
    };
}

fn stressToken(cp: u21) ?u16 {
    return switch (cp) {
        0x02C8 => 1, // ˈ primary
        0x02CC => 2, // ˌ secondary
        0x02CA => 3, // ˊ Russian stress
        else => null,
    };
}

fn isToneLetter(cp: u21) bool {
    return cp >= 0x02E5 and cp <= 0x02E9; // ˥ ˦ ˧ ˨ ˩
}

fn markName(cp: u21) ?[]const u8 {
    return switch (cp) {
        0x02B2 => "palatalized", // ʲ
        0x02B0 => "aspirated", // ʰ
        0x02B7 => "labialized", // ʷ
        0x02E4 => "pharyngealized", // ˤ
        0x02BC => "ejective", // ʼ
        0x02C0 => "glottalized", // ˀ
        0x0303 => "nasalized", // ̃
        0x0329, 0x030D => "syllabic", // ̩ / ̍
        0x032F => "non-syllabic", // ̯
        0x0325, 0x030A => "voiceless", // ̥ / ̊
        0x032A => "dental", // ̪
        0x033B => "laminal", // ̻
        0x033A => "apical", // ̺
        0x031D => "raised", // ̝
        0x0348 => "tense", // ͈
        0x0306 => "extra-short", // ̆
        else => null,
    };
}

fn isLeadingTrimPunct(c: u8) bool {
    return c == '"' or c == '\'' or c == '(' or c == '[' or c == '{' or c == '-';
}

fn isTrailingTrimPunct(c: u8) bool {
    return c == '"' or c == '\'' or c == ')' or c == ']' or c == '}' or c == ';' or c == ':';
}

const PunctInfo = struct { id: u16, prio: u8 };

fn trailingPunctInfo(c: u8) ?PunctInfo {
    return switch (c) {
        '.' => .{ .id = 1, .prio = 2 },
        ',' => .{ .id = 2, .prio = 1 },
        '?' => .{ .id = 3, .prio = 4 },
        '!' => .{ .id = 4, .prio = 3 },
        else => null,
    };
}

/// Precomputed VoXtream3 speaker prompt cache (`VXP1` compact binary format).
/// Stores Mimi prompt codes `[num_codebooks, num_frames]` + unit-norm speaker
/// embedding `[spk_dim]` (~12–16 KB per voice), avoiding per-request encoder latency.
pub const VoicePrompt = struct {
    num_codebooks: u32,
    num_frames: u32,
    spk_dim: u32,
    /// Row-major `[num_codebooks * num_frames]` Mimi token indices.
    audio_tokens: []u16,
    /// Unit-norm speaker embedding `[spk_dim]`.
    spk_embedding: []f32,

    /// Loads a `.vxp` (`VXP1`) voice prompt file from disk.
    pub fn loadFile(gpa: Allocator, io: std.Io, path: []const u8) Error!VoicePrompt {
        const raw = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 * 1024 * 1024)) catch return error.ReadFailed;
        defer gpa.free(raw);
        return parseBytes(gpa, raw);
    }

    /// Parses a `.vxp` (`VXP1`) voice prompt payload from memory.
    pub fn parseBytes(gpa: Allocator, raw: []const u8) Error!VoicePrompt {
        if (raw.len < 16 or !std.mem.eql(u8, raw[0..4], "VXP1")) return error.InvalidPromptFile;
        const cb = std.mem.readInt(u32, raw[4..8], .little);
        const frames = std.mem.readInt(u32, raw[8..12], .little);
        const spk_dim = std.mem.readInt(u32, raw[12..16], .little);
        if (cb == 0 or frames == 0 or spk_dim == 0 or cb > 64 or frames > 2048 or spk_dim > 1024) {
            return error.InvalidPromptFile;
        }
        const tok_count: usize = @as(usize, cb) * @as(usize, frames);
        const expected: usize = 16 + tok_count * 2 + @as(usize, spk_dim) * 4;
        if (raw.len != expected) return error.InvalidPromptFile;

        const audio_tokens = try gpa.alloc(u16, tok_count);
        errdefer gpa.free(audio_tokens);
        const spk_embedding = try gpa.alloc(f32, spk_dim);
        errdefer gpa.free(spk_embedding);

        var off: usize = 16;
        for (0..tok_count) |i| {
            audio_tokens[i] = std.mem.readInt(u16, raw[off .. off + 2][0..2], .little);
            off += 2;
        }
        for (0..spk_dim) |i| {
            spk_embedding[i] = @bitCast(std.mem.readInt(u32, raw[off .. off + 4][0..4], .little));
            off += 4;
        }
        return .{
            .num_codebooks = cb,
            .num_frames = frames,
            .spk_dim = spk_dim,
            .audio_tokens = audio_tokens,
            .spk_embedding = spk_embedding,
        };
    }

    /// Releases owned token and embedding slices.
    pub fn deinit(self: *VoicePrompt, gpa: Allocator) void {
        gpa.free(self.audio_tokens);
        gpa.free(self.spk_embedding);
        self.* = undefined;
    }
};

test "PhonemeVocab greedy longest-match encodes multi-byte IPA roots" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"roots":["b","o","n","ʒ","u","ʁ","aɪ"]}
    ;
    var vocab = try PhonemeVocab.parseJson(gpa, raw);
    defer vocab.deinit();

    const ids = try vocab.encodeIpa(gpa, "b\xc9\x94\xcc\x83\xca\x92u\xca\x81");
    defer gpa.free(ids);
    try std.testing.expectEqualSlices(u16, &.{ 0, 3, 4, 5 }, ids);
}

test "PhonemeVocab factored 7-stream split handles stress, length, nasalized mark" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"roots":["b","ɔ","ʒ","u","ʁ"],"tones":[],"marks":["nasalized"]}
    ;
    var vocab = try PhonemeVocab.parseJson(gpa, raw);
    defer vocab.deinit();

    // "ˈɔ̃ː" -> root=ɔ (5+1=6), stress=1, long=1, punct=0, eow=0, tone=0, mark=nasalized(1)
    const row = vocab.encodePhonemeRow("\xcb\x88\xc9\x94\xcc\x83\xcb\x90");
    try std.testing.expectEqualSlices(u16, &.{ 6, 1, 1, 0, 0, 0, 1 }, &row);
}

test "EspeakPhonemizer dynamically loads libespeak-ng.so.1 when installed" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var ph = EspeakPhonemizer.open(io) catch |err| switch (err) {
        error.LibraryNotFound => return,
        else => return err,
    };
    defer ph.deinit();

    const ipa = try ph.textToDelimitedIpa(gpa, "fr", "Bonjour");
    defer gpa.free(ipa);
    try std.testing.expect(ipa.len > 0);
}
