//! Zero-link-dependency runtime `libespeak-ng.so.1` IPA phonemizer,
//! VoXtream3 7-stream factored phoneme encoder, and `.vxp` speaker prompt
//! loader (`#74`).
//!
//! Uses `std.DynLib.open("libespeak-ng.so.1")` at runtime so `neutrino-serve`
//! never links against `libespeak-ng` at compile time and degrades cleanly on
//! systems where `espeak-ng` is not installed.

const std = @import("std");
const Allocator = std.mem.Allocator;
const lexicon_mod = @import("lexicon.zig");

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

/// Encoded phoneme rows paired with per-row `lang_embeddings` IDs (`#104`).
pub const EncodedText = struct {
    rows: []PhoneRow,
    row_langs: []u32,

    /// Releases both owned slices.
    pub fn deinit(self: *EncodedText, gpa: Allocator) void {
        gpa.free(self.rows);
        gpa.free(self.row_langs);
        self.* = undefined;
    }
};

/// Options controlling pronunciation lexicon overrides, EN-in-FR code-switching,
/// per-row `lang_emb` switching, and French spoken-form normalization (`#104`).
pub const EncodeOptions = struct {
    lexicon: ?*const lexicon_mod.PronunciationLexicon = null,
    base_lang_id: u32 = 0,
    en_lang_id: u32 = 0,
    /// When true, EN code-switched rows emit `en_lang_id` instead of `base_lang_id`.
    /// Default false (`IPA(en-us) + lang_emb(fr)`) keeps a smooth bilingual FR timbre.
    switch_lang_emb: bool = false,
    /// Expand FR technical units, decimals, versions, and symbols (`tok/s`, `GiB`, `v3.2`, `%`).
    spoken_form_fr: bool = true,
};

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

fn isFrenchLang(raw: []const u8) bool {
    return std.ascii.eqlIgnoreCase(raw, "fr") or std.ascii.eqlIgnoreCase(raw, "fr-fr") or std.ascii.eqlIgnoreCase(raw, "fr_fr");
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
    /// Applies VoXtream3 `g2p.py` `clean_phone()` normalization (trailing `-` from
    /// unstressed French vowels like `ə-`/`e-`/`ˈa-`, espeak mnemonics/marks, and
    /// tie-bar/alias cleanup) before splitting into factored streams.
    pub fn encodePhonemeRow(self: *const PhonemeVocab, raw_phone: []const u8) PhoneRow {
        var clean_buf: [64]u8 = undefined;
        const cleaned = cleanEspeakPhone(raw_phone, &clean_buf);
        var row: PhoneRow = .{ root_unk, 0, 0, 0, 0, 0, 0 };
        if (cleaned.len == 0) return row;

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
            while (i < cleaned.len) {
                const cp_len = std.unicode.utf8ByteSequenceLength(cleaned[i]) catch 1;
                const step = @min(cp_len, cleaned.len - i);
                const cp = decodeUtf8Codepoint(cleaned[i .. i + step]);
                if (isToneLetter(cp)) has_tone_letter = true;
                i += step;
            }
        }

        // Second scan: split stress, tone, marks, aliases, tie-bars, and length marks.
        var pos: usize = 0;
        while (pos < cleaned.len) {
            const cp_len = std.unicode.utf8ByteSequenceLength(cleaned[pos]) catch 1;
            const step = @min(cp_len, cleaned.len - pos);
            const slice = cleaned[pos .. pos + step];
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
    /// `ph` (`libespeak-ng`) at **clause level** (matching `voxtream`'s `EspeakG2P`),
    /// normalizing Unicode typography (`«»—–…’\u00a0`), preserving French liaisons/unstressed
    /// function words, and attaching clause-final punctuation (`.,?!`) and EOW flags.
    pub fn encodeText(
        self: *const PhonemeVocab,
        gpa: Allocator,
        ph: *EspeakPhonemizer,
        lang: []const u8,
        text: []const u8,
    ) Error![]PhoneRow {
        const enc = try self.encodeTextRich(gpa, ph, lang, text, .{ .spoken_form_fr = false });
        gpa.free(enc.row_langs);
        return enc.rows;
    }

    /// Rich clause-level encoder with configurable FR/EN pronunciation lexicon,
    /// word/span-level `en-us` code-switching, per-row `lang_id` metadata, and
    /// French spoken-form normalization (`#104`).
    pub fn encodeTextRich(
        self: *const PhonemeVocab,
        gpa: Allocator,
        ph: *EspeakPhonemizer,
        lang: []const u8,
        text: []const u8,
        opts: EncodeOptions,
    ) Error!EncodedText {
        const is_fr = isFrenchLang(lang);
        var expanded_opt: ?[]u8 = null;
        defer if (expanded_opt) |buf| gpa.free(buf);
        const pre_norm: []const u8 = if (is_fr and opts.spoken_form_fr) blk: {
            expanded_opt = try lexicon_mod.expandSpokenFormFr(gpa, text);
            break :blk expanded_opt.?;
        } else text;

        const norm = try normalizeTextForSpeech(gpa, pre_norm);
        defer gpa.free(norm);

        var rows: std.ArrayList(PhoneRow) = .empty;
        errdefer rows.deinit(gpa);
        var row_langs: std.ArrayList(u32) = .empty;
        errdefer row_langs.deinit(gpa);

        var clause: std.ArrayList(u8) = .empty;
        defer clause.deinit(gpa);

        var word_it = std.mem.tokenizeScalar(u8, norm, ' ');
        while (word_it.next()) |raw_word| {
            var word = raw_word;
            if (std.mem.eql(u8, word, "-")) {
                try self.flushClauseRich(gpa, ph, lang, is_fr, &clause, 2, opts, &rows, &row_langs);
                continue;
            }
            while (word.len > 0 and isLeadingTrimPunct(word[0])) {
                word = word[1..];
            }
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
            if (word.len > 0) {
                if (clause.items.len > 0) try clause.append(gpa, ' ');
                try clause.appendSlice(gpa, word);
            }
            if (punct_id != 0) {
                try self.flushClauseRich(gpa, ph, lang, is_fr, &clause, punct_id, opts, &rows, &row_langs);
            }
        }
        if (clause.items.len > 0) {
            try self.flushClauseRich(gpa, ph, lang, is_fr, &clause, 0, opts, &rows, &row_langs);
        }
        const out_rows = try rows.toOwnedSlice(gpa);
        errdefer gpa.free(out_rows);
        const out_langs = try row_langs.toOwnedSlice(gpa);
        return .{ .rows = out_rows, .row_langs = out_langs };
    }

    fn flushClauseRich(
        self: *const PhonemeVocab,
        gpa: Allocator,
        ph: *EspeakPhonemizer,
        lang: []const u8,
        is_fr: bool,
        clause: *std.ArrayList(u8),
        punct_id: u16,
        opts: EncodeOptions,
        rows: *std.ArrayList(PhoneRow),
        row_langs: *std.ArrayList(u32),
    ) Error!void {
        if (clause.items.len == 0) {
            if (punct_id != 0 and rows.items.len > 0) {
                rows.items[rows.items.len - 1][3] = punct_id;
                rows.items[rows.items.len - 1][4] = 1;
            }
            return;
        }
        defer clause.clearRetainingCapacity();

        const start_total = rows.items.len;
        const en_row_lang: u32 = if (opts.switch_lang_emb and opts.en_lang_id != 0) opts.en_lang_id else opts.base_lang_id;

        if (!is_fr or opts.lexicon == null) {
            try self.emitEspeakSpan(gpa, ph, lang, clause.items, opts.base_lang_id, en_row_lang, rows, row_langs);
        } else {
            const lex = opts.lexicon.?;
            var base_span: std.ArrayList(u8) = .empty;
            defer base_span.deinit(gpa);
            var en_span: std.ArrayList(u8) = .empty;
            defer en_span.deinit(gpa);

            var wit = std.mem.tokenizeScalar(u8, clause.items, ' ');
            while (wit.next()) |tok| {
                // Split optional French elision prefix (`l'API`, `d'un`, `qu'on`).
                var prefix_elision: []const u8 = "";
                var core: []const u8 = tok;
                if (std.mem.findScalar(u8, tok, '\'')) |apos| {
                    if (apos > 0 and apos <= 2 and apos + 1 < tok.len) {
                        prefix_elision = tok[0 .. apos + 1];
                        core = tok[apos + 1 ..];
                    }
                }

                const hit_opt = lex.lookup(core);
                // Only split a clause for explicit `.en` lexicon overrides; `espeak-ng -v fr`
                // already handles inline English loanwords (`(en)...(fr)`) without breaking prosody.
                const is_en_word = if (hit_opt) |e| e.kind == .en else false;

                if (hit_opt) |entry| {
                    switch (entry.kind) {
                        .ipa => {
                            if (en_span.items.len > 0) {
                                try self.emitEspeakSpan(gpa, ph, "en-us", en_span.items, en_row_lang, en_row_lang, rows, row_langs);
                                en_span.clearRetainingCapacity();
                            }
                            const elision_ipa = frenchElisionIpa(prefix_elision);
                            if (prefix_elision.len > 0 and elision_ipa == null) {
                                if (base_span.items.len > 0) try base_span.append(gpa, ' ');
                                try base_span.appendSlice(gpa, prefix_elision);
                            }
                            if (base_span.items.len > 0) {
                                try self.emitEspeakSpan(gpa, ph, lang, base_span.items, opts.base_lang_id, en_row_lang, rows, row_langs);
                                base_span.clearRetainingCapacity();
                            }
                            if (elision_ipa) |eipa| {
                                try self.emitElisionPhoneme(gpa, eipa, opts.base_lang_id, rows, row_langs);
                            }
                            try self.emitDelimitedIpaWord(gpa, entry.value, opts.base_lang_id, rows, row_langs);
                            continue;
                        },
                        .rewrite => {
                            if (en_span.items.len > 0) {
                                try self.emitEspeakSpan(gpa, ph, "en-us", en_span.items, en_row_lang, en_row_lang, rows, row_langs);
                                en_span.clearRetainingCapacity();
                            }
                            if (base_span.items.len > 0) try base_span.append(gpa, ' ');
                            if (prefix_elision.len > 0) try base_span.appendSlice(gpa, prefix_elision);
                            try base_span.appendSlice(gpa, entry.value);
                            continue;
                        },
                        .en => {},
                    }
                }

                if (is_en_word) {
                    const elision_ipa = frenchElisionIpa(prefix_elision);
                    if (prefix_elision.len > 0 and elision_ipa == null) {
                        if (base_span.items.len > 0) try base_span.append(gpa, ' ');
                        try base_span.appendSlice(gpa, prefix_elision);
                    }
                    if (base_span.items.len > 0) {
                        try self.emitEspeakSpan(gpa, ph, lang, base_span.items, opts.base_lang_id, en_row_lang, rows, row_langs);
                        base_span.clearRetainingCapacity();
                    }
                    if (elision_ipa) |eipa| {
                        if (en_span.items.len > 0) {
                            try self.emitEspeakSpan(gpa, ph, "en-us", en_span.items, en_row_lang, en_row_lang, rows, row_langs);
                            en_span.clearRetainingCapacity();
                        }
                        try self.emitElisionPhoneme(gpa, eipa, opts.base_lang_id, rows, row_langs);
                    }
                    if (en_span.items.len > 0) try en_span.append(gpa, ' ');
                    try en_span.appendSlice(gpa, core);
                } else {
                    if (en_span.items.len > 0) {
                        try self.emitEspeakSpan(gpa, ph, "en-us", en_span.items, en_row_lang, en_row_lang, rows, row_langs);
                        en_span.clearRetainingCapacity();
                    }
                    if (base_span.items.len > 0) try base_span.append(gpa, ' ');
                    try base_span.appendSlice(gpa, tok);
                }
            }
            if (en_span.items.len > 0) {
                try self.emitEspeakSpan(gpa, ph, "en-us", en_span.items, en_row_lang, en_row_lang, rows, row_langs);
            }
            if (base_span.items.len > 0) {
                try self.emitEspeakSpan(gpa, ph, lang, base_span.items, opts.base_lang_id, en_row_lang, rows, row_langs);
            }
        }

        if (rows.items.len > start_total and punct_id != 0) {
            rows.items[rows.items.len - 1][3] = punct_id;
            rows.items[rows.items.len - 1][4] = 1;
        }
    }

    fn emitElisionPhoneme(
        self: *const PhonemeVocab,
        gpa: Allocator,
        ipa_phone: []const u8,
        lang_id: u32,
        rows: *std.ArrayList(PhoneRow),
        row_langs: *std.ArrayList(u32),
    ) Allocator.Error!void {
        // Attach elided French proclitic (`l'`, `d'`, `qu'`, ...) directly onto the following
        // `.ipa`/`.en` word (`EOW=0`) instead of asking espeak-ng to spell `"l'"` as `"elle"` (`#109`).
        try rows.append(gpa, self.encodePhonemeRow(ipa_phone));
        try row_langs.append(gpa, lang_id);
    }

    fn emitDelimitedIpaWord(
        self: *const PhonemeVocab,
        gpa: Allocator,
        ipa_word: []const u8,
        lang_id: u32,
        rows: *std.ArrayList(PhoneRow),
        row_langs: *std.ArrayList(u32),
    ) Allocator.Error!void {
        const start_idx = rows.items.len;
        var ph_it = std.mem.tokenizeScalar(u8, ipa_word, '_');
        while (ph_it.next()) |raw_ph| {
            var cbuf: [64]u8 = undefined;
            const cleaned = cleanEspeakPhone(raw_ph, &cbuf);
            if (cleaned.len == 0 or isStressOnly(cleaned)) continue;
            try rows.append(gpa, self.encodePhonemeRow(cleaned));
            try row_langs.append(gpa, lang_id);
        }
        if (rows.items.len > start_idx) {
            rows.items[rows.items.len - 1][4] = 1; // EOW
        }
    }

    fn emitEspeakSpan(
        self: *const PhonemeVocab,
        gpa: Allocator,
        ph: *EspeakPhonemizer,
        voice_lang: []const u8,
        span_text: []const u8,
        base_lang_id: u32,
        en_lang_id: u32,
        rows: *std.ArrayList(PhoneRow),
        row_langs: *std.ArrayList(u32),
    ) Error!void {
        const raw_ipa = try ph.textToDelimitedIpa(gpa, voice_lang, span_text);
        defer gpa.free(raw_ipa);

        // Preserve inline espeak-ng `(en)` / `(fr)` switches instead of blindly discarding them!
        var active_lang_id: u32 = base_lang_id;
        var i: usize = 0;
        var word_buf: std.ArrayList(u8) = .empty;
        defer word_buf.deinit(gpa);

        while (i < raw_ipa.len) {
            if (raw_ipa[i] == '(') {
                if (std.mem.findScalarPos(u8, raw_ipa, i + 1, ')')) |close| {
                    const tag = raw_ipa[i + 1 .. close];
                    if (isEspeakLangTag(tag)) {
                        if (word_buf.items.len > 0) {
                            try self.emitDelimitedIpaWord(gpa, word_buf.items, active_lang_id, rows, row_langs);
                            word_buf.clearRetainingCapacity();
                        }
                        if (std.ascii.startsWithIgnoreCase(tag, "en")) {
                            active_lang_id = en_lang_id;
                        } else {
                            active_lang_id = base_lang_id;
                        }
                        i = close + 1;
                        continue;
                    }
                }
            }
            const c = raw_ipa[i];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                if (word_buf.items.len > 0) {
                    try self.emitDelimitedIpaWord(gpa, word_buf.items, active_lang_id, rows, row_langs);
                    word_buf.clearRetainingCapacity();
                }
            } else {
                try word_buf.append(gpa, c);
            }
            i += 1;
        }
        if (word_buf.items.len > 0) {
            try self.emitDelimitedIpaWord(gpa, word_buf.items, active_lang_id, rows, row_langs);
        }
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

fn frenchElisionIpa(prefix: []const u8) ?[]const u8 {
    if (prefix.len < 2 or prefix[prefix.len - 1] != '\'') return null;
    if (prefix.len == 2) {
        return switch (std.ascii.toLower(prefix[0])) {
            'l' => "l",
            'd' => "d",
            'j' => "ʒ",
            'n' => "n",
            's', 'c' => "s",
            'm' => "m",
            't' => "t",
            else => null,
        };
    }
    if (prefix.len == 3 and std.ascii.eqlIgnoreCase(prefix, "qu'")) return "k";
    return null;
}

fn isLeadingTrimPunct(c: u8) bool {
    return c == '"' or c == '\'' or c == '(' or c == '[' or c == '{' or c == '-' or c == '.' or c == ',' or c == '?' or c == '!';
}

fn isTrailingTrimPunct(c: u8) bool {
    return c == '"' or c == '\'' or c == ')' or c == ']' or c == '}' or c == ';' or c == ':';
}

/// Normalizes Unicode typography into VoXtream3's punctuation/space alphabet
/// (`multilingual.py`): smart quotes/guillemets/brackets -> space, typographic
/// apostrophes -> `'`, dashes -> `-`, NBSP/narrow spaces -> `' '`, ellipsis -> `.`.
fn normalizeTextForSpeech(gpa: Allocator, text: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, text.len);

    var i: usize = 0;
    while (i < text.len) {
        const cp_len = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        const step = @min(cp_len, text.len - i);
        const slice = text[i .. i + step];
        const cp = decodeUtf8Codepoint(slice);
        i += step;

        switch (cp) {
            // Invisible / zero-width / BOM / variation selectors
            0x00AD, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF, 0xFE0F => {},
            // Whitespace & Unicode spaces (NBSP, narrow NBSP used before French `?!;:«»`)
            ' ', '\t', '\r', '\n', 0x00A0, 0x1680, 0x2000...0x200A, 0x202F, 0x205F, 0x3000 => {
                if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') {
                    try out.append(gpa, ' ');
                }
            },
            // Typographic apostrophes -> ASCII `'`
            0x2018, 0x2019, 0x201A, 0x201B, 0x02BC, 0x02BB, 0x02B9, 0xFF07, '`', 0x00B4 => {
                try out.append(gpa, '\'');
            },
            // Em/en/figure dashes -> ` - ` (pause) when long dash, `-` for hyphen-like
            0x2014, 0x2013, 0x2015, 0x2012 => {
                if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(gpa, ' ');
                try out.append(gpa, '-');
                try out.append(gpa, ' ');
            },
            0x2011, 0x2212, 0xFE63, 0xFF0D => try out.append(gpa, '-'),
            // Ellipsis / full-width full stops -> `.`
            0x2026, 0x22EF, 0x3002, 0xFF0E, 0xFF61 => try out.append(gpa, '.'),
            // Commas / semicolons / colons -> `,`
            ';', ':', 0x3001, 0xFF0C, 0xFF1A, 0xFF1B => try out.append(gpa, ','),
            // Full-width / Arabic question & exclamation
            0xFF1F, 0x061F, 0x203D => try out.append(gpa, '?'),
            0xFF01, 0x203C => try out.append(gpa, '!'),
            // Guillemets, quotes, brackets, markdown decoration -> space
            '"',
            '(',
            ')',
            '[',
            ']',
            '{',
            '}',
            '<',
            '>',
            '*',
            '#',
            '~',
            '^',
            '_',
            '\\',
            '/',
            '@',
            '|',
            0x00AB,
            0x00BB,
            0x2039,
            0x203A,
            0x201C,
            0x201D,
            0x201E,
            0x201F,
            0x2022,
            0x00B7,
            => {
                if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') {
                    try out.append(gpa, ' ');
                }
            },
            else => {
                if (cp < 0x20 or cp == 0x7F) continue;
                try out.appendSlice(gpa, slice);
            },
        }
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') {
        _ = out.pop();
    }
    return out.toOwnedSlice(gpa);
}

/// Strips inline `espeak-ng` voice-switch tags like `(en)` / `(fr)` / `(en-us)`
/// that espeak inserts when reading foreign words inside a sentence.
fn stripEspeakLangFlags(gpa: Allocator, raw: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, raw.len);

    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '(') {
            if (std.mem.findScalarPos(u8, raw, i + 1, ')')) |close| {
                const tag = raw[i + 1 .. close];
                if (isEspeakLangTag(tag)) {
                    i = close + 1;
                    continue;
                }
            }
        }
        try out.append(gpa, raw[i]);
        i += 1;
    }
    return out.toOwnedSlice(gpa);
}

fn isEspeakLangTag(tag: []const u8) bool {
    if (tag.len < 2 or tag.len > 12) return false;
    if (!std.ascii.isAlphabetic(tag[0]) or !std.ascii.isAlphabetic(tag[1])) return false;
    for (tag) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '-') return false;
    }
    return true;
}

/// Cleans one raw `_`-delimited `espeak-ng` phoneme token matching `g2p.py:clean_phone`:
/// strips whitespace/edge artifacts and trailing `-` (unstressed French vowels `ə-`,
/// `e-`, `ˈa-`), skips bare digits, and maps espeak mnemonics/inline marks to IPA.
fn cleanEspeakPhone(raw_phone: []const u8, out_buf: *[64]u8) []const u8 {
    var s = std.mem.trim(u8, raw_phone, " \t\r\n.,");
    if (s.len == 0) return "";

    // Extract leading stress mark(s) so mnemonic lookup sees the bare phone.
    var stress_slice: []const u8 = "";
    while (s.len > 0) {
        const cp_len = std.unicode.utf8ByteSequenceLength(s[0]) catch 1;
        const step = @min(cp_len, s.len);
        if (stressToken(decodeUtf8Codepoint(s[0..step])) != null) {
            stress_slice = s[0..step];
            s = s[step..];
        } else break;
    }
    // Strip trailing `-` (e.g. French `ə-`, `e-`, `ˈa-` -> `ə`, `e`, `ˈa`).
    while (s.len > 0 and s[s.len - 1] == '-') {
        s = s[0 .. s.len - 1];
    }
    if (s.len == 0) return "";

    // Skip bare ASCII digits (Persian/espeak artifacts).
    var all_digits = true;
    for (s) |c| {
        if (!std.ascii.isDigit(c)) {
            all_digits = false;
            break;
        }
    }
    if (all_digits) return "";

    var pos: usize = 0;
    if (stress_slice.len > 0 and pos + stress_slice.len <= out_buf.len) {
        @memcpy(out_buf[pos .. pos + stress_slice.len], stress_slice);
        pos += stress_slice.len;
    }

    // Whole-phoneme espeak mnemonics (`g2p.py:_MNEMONICS`).
    if (espeakMnemonic(s)) |ipa| {
        if (pos + ipa.len <= out_buf.len) {
            @memcpy(out_buf[pos .. pos + ipa.len], ipa);
            pos += ipa.len;
        }
        return out_buf[0..pos];
    }

    // Inline espeak marks (`g2p.py:_MARKS`).
    var i: usize = 0;
    while (i < s.len) {
        const rep: ?[]const u8 = switch (s[i]) {
            '#' => "\xcc\xa5", // ̥ voiceless
            '^' => "\xca\xb2", // ʲ palatalized
            '[' => "\xcc\xaa", // ̪ dental
            ':' => "\xcb\x90", // ː long
            '?' => "\xca\x94", // ʔ glottal stop
            '+' => "\xcb\xa6", // ˦ high tone
            '`' => "", // accent/ejective artifact
            else => null,
        };
        if (rep) |r| {
            if (pos + r.len <= out_buf.len) {
                @memcpy(out_buf[pos .. pos + r.len], r);
                pos += r.len;
            }
            i += 1;
        } else {
            const cp_len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
            const step = @min(cp_len, s.len - i);
            if (pos + step <= out_buf.len) {
                @memcpy(out_buf[pos .. pos + step], s[i .. i + step]);
                pos += step;
            }
            i += step;
        }
    }
    return out_buf[0..pos];
}

fn espeakMnemonic(s: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, s, "S")) return "\xca\x83"; // ʃ
    if (std.mem.eql(u8, s, "Z")) return "\xca\x92"; // ʒ
    if (std.mem.eql(u8, s, "N")) return "\xc5\x8b"; // ŋ
    if (std.mem.eql(u8, s, "X")) return "\xcf\x87"; // χ
    if (std.mem.eql(u8, s, "A")) return "\xc9\x91"; // ɑ
    if (std.mem.eql(u8, s, "tS")) return "t\xca\x83"; // tʃ
    if (std.mem.eql(u8, s, "dZ")) return "d\xca\x92"; // dʒ
    if (std.mem.eql(u8, s, "oe")) return "\xc3\xb8"; // ø
    if (std.mem.eql(u8, s, "r.")) return "\xc9\xbd"; // ɽ
    if (std.mem.eql(u8, s, "\xca\xa6")) return "ts"; // ʦ -> ts
    return null;
}

fn isStressOnly(s: []const u8) bool {
    var i: usize = 0;
    while (i < s.len) {
        const cp_len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        const step = @min(cp_len, s.len - i);
        if (stressToken(decodeUtf8Codepoint(s[i .. i + step])) == null) return false;
        i += step;
    }
    return true;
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

    // Trailing `-` from espeak-ng French unstressed vowels (`ə-`, `ˈɔ-`) must not turn into UNK.
    const row_dash = vocab.encodePhonemeRow("\xcb\x88\xc9\x94-");
    try std.testing.expectEqual(@as(u16, 6), row_dash[0]);
    try std.testing.expectEqual(@as(u16, 1), row_dash[1]);
}

test "normalizeTextForSpeech and stripEspeakLangFlags handle French typography and voice switches" {
    const gpa = std.testing.allocator;
    const norm = try normalizeTextForSpeech(gpa, "Sur \xc2\xab\xc2\xa0voulais\xc2\xa0\xc2\xbb \xe2\x80\x94 j\xe2\x80\x99\xc3\xa9tais l\xc3\xa0\xe2\x80\xa6");
    defer gpa.free(norm);
    try std.testing.expectEqualStrings("Sur voulais - j'étais là.", norm);

    const stripped = try stripEspeakLangFlags(gpa, "s_y_ʁ (en)r_i_ˈæ_k_t(fr) n_a_t_ˈi_f");
    defer gpa.free(stripped);
    try std.testing.expectEqualStrings("s_y_ʁ r_i_ˈæ_k_t n_a_t_ˈi_f", stripped);
}

test "EspeakPhonemizer French clause encoding produces zero UNKs on function words" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var ph = EspeakPhonemizer.open(io) catch |err| switch (err) {
        error.LibraryNotFound => return,
        else => return err,
    };
    defer ph.deinit();

    // Minimal French root set covering "Hey, content de te retrouver ! Qu'est-ce que je peux faire pour toi ?"
    const raw_vocab =
        \\{"roots":["b","ɔ","ʒ","u","ʁ","ə","s","y","i","n","ø","t","m","o","œ","d","ɛ","f","e","ɑ","v","k","a","l","p","w","z","j"],"tones":[],"marks":["nasalized"]}
    ;
    var vocab = try PhonemeVocab.parseJson(gpa, raw_vocab);
    defer vocab.deinit();

    const rows = try vocab.encodeText(
        gpa,
        &ph,
        "fr",
        "Hey, content de te retrouver ! Qu'est-ce que je peux faire pour toi ?",
    );
    defer gpa.free(rows);
    try std.testing.expect(rows.len >= 25);
    for (rows) |r| {
        try std.testing.expect(r[0] != root_unk);
    }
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

test "PhonemeVocab encodeTextRich applies IPA lexicon, EN-in-FR code-switching, spoken form and per-row lang_id" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var ph = EspeakPhonemizer.open(io) catch |err| switch (err) {
        error.LibraryNotFound => return,
        else => return err,
    };
    defer ph.deinit();

    var lex = try lexicon_mod.PronunciationLexicon.initDefault(gpa);
    defer lex.deinit();

    const raw_vocab =
        \\{"roots":["b","ɔ","ʒ","u","ʁ","ə","s","y","i","n","ø","t","m","o","œ","d","ɛ","f","e","ɑ","v","k","a","l","p","w","z","j","ɡ","ʃ","ŋ","ɹ","ɪ","æ","ʊ","ʌ","ɜ","θ","ð","h"],"tones":[],"marks":["nasalized"]}
    ;
    var vocab = try PhonemeVocab.parseJson(gpa, raw_vocab);
    defer vocab.deinit();

    // Add explicit `.ipa` and `.en` user overrides to exercise both inline `.rewrite`
    // and explicit user `.ipa`/`.en` + elision paths cleanly.
    _ = try lex.loadOverridesText(
        \\.{
        \\    .api = "ipa:a_p_e_i",
        \\    .endpoint = "en",
        \\}
    );

    // Verify default unbroken FR clause (`GPU`, `benchmark` via native espeak `(en)`, `185.6 tok/s`)
    // and per-row lang_id switching!
    var enc = try vocab.encodeTextRich(gpa, &ph, "fr", "Le GPU benchmark à 185.6 tok/s.", .{
        .lexicon = &lex,
        .base_lang_id = 12,
        .en_lang_id = 5,
        .switch_lang_emb = true,
        .spoken_form_fr = true,
    });
    defer enc.deinit(gpa);

    try std.testing.expectEqual(enc.rows.len, enc.row_langs.len);
    try std.testing.expect(enc.rows.len >= 20);
    var saw_fr = false;
    var saw_en = false;
    for (enc.row_langs) |lid| {
        if (lid == 12) saw_fr = true;
        if (lid == 5) saw_en = true;
    }
    try std.testing.expect(saw_fr);
    try std.testing.expect(saw_en);
    // Final phoneme row carries period punct_id=1 and EOW=1.
    try std.testing.expectEqual(@as(u16, 1), enc.rows[enc.rows.len - 1][3]);
    try std.testing.expectEqual(@as(u16, 1), enc.rows[enc.rows.len - 1][4]);

    // Verify French elisions before `.ipa` ("l'API") and `.en` ("d'endpoint") emit single
    // consonant rows (`l`/`d`, EOW=0) rather than espeak spelling `"l'"` as `"elle"` (`/ɛl/`).
    var elided = try vocab.encodeTextRich(gpa, &ph, "fr", "l'API d'endpoint", .{
        .lexicon = &lex,
        .base_lang_id = 12,
        .en_lang_id = 5,
        .switch_lang_emb = true,
        .spoken_form_fr = true,
    });
    defer elided.deinit(gpa);
    const l_id = vocab.lookupRoot("l").?;
    const a_id = vocab.lookupRoot("a").?;
    const d_id = vocab.lookupRoot("d").?;
    // "l'API" -> [l (EOW=0), a, p, e, i (EOW=1)]
    try std.testing.expect(elided.rows.len >= 6);
    try std.testing.expectEqual(l_id, elided.rows[0][0]);
    try std.testing.expectEqual(@as(u16, 0), elided.rows[0][4]);
    try std.testing.expectEqual(a_id, elided.rows[1][0]);
    // "d'endpoint" starts with [d (EOW=0)] right after "l'API" (5 rows).
    try std.testing.expectEqual(d_id, elided.rows[5][0]);
    try std.testing.expectEqual(@as(u16, 0), elided.rows[5][4]);
}
