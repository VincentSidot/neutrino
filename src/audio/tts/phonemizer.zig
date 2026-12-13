//! Zero-link-dependency runtime `libespeak-ng.so.1` IPA phonemizer and
//! VoXtream3 phoneme root tokenizer (`#74`).
//!
//! Uses `std.DynLib.open("libespeak-ng.so.1")` at runtime so `neutrino-serve`
//! never links against `libespeak-ng` at compile time and degrades cleanly on
//! systems where `espeak-ng` is not installed.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Errors returned while loading `libespeak-ng` or phonemizing text.
pub const Error = error{
    LibraryNotFound,
    SymbolMissing,
    InitFailed,
    VoiceSetFailed,
    InvalidVocabJson,
    OutOfMemory,
};

// espeak-ng C ABI constants (`espeak-ng/speak_lib.h`).
const audio_output_synchronous: c_int = 2;
const espeak_chars_utf8: c_int = 1;
const espeak_phonemes_ipa: c_int = 0x02;

const EspeakInitializeFn = *const fn (c_int, c_int, ?[*:0]const u8, c_int) callconv(.c) c_int;
const EspeakSetVoiceByNameFn = *const fn ([*:0]const u8) callconv(.c) c_int;
const EspeakTextToPhonemesFn = *const fn (*?[*:0]const u8, c_int, c_int) callconv(.c) ?[*:0]const u8;
const EspeakTerminateFn = *const fn () callconv(.c) c_int;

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

    /// Converts UTF-8 `text` into IPA phonemes for `lang` (e.g. `"fr"`, `"en-us"`, `"de"`).
    /// Caller owns the returned UTF-8 IPA string.
    pub fn textToIpa(self: *EspeakPhonemizer, gpa: Allocator, lang: []const u8, text: []const u8) Error![]u8 {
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
            const raw_opt = self.textToPhonemes(&cursor, espeak_chars_utf8, espeak_phonemes_ipa);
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
    if (std.ascii.eqlIgnoreCase(raw, "en-us") or std.ascii.eqlIgnoreCase(raw, "en_us")) return "en-us";
    if (std.ascii.eqlIgnoreCase(raw, "fr-fr") or std.ascii.eqlIgnoreCase(raw, "fr_fr")) return "fr";
    return raw;
}

/// VoXtream3 IPA phoneme root vocabulary (`phoneme_vocab.json`, 162 roots).
pub const PhonemeVocab = struct {
    arena: std.heap.ArenaAllocator,
    roots: []const []const u8,

    /// Parses `phoneme_vocab.json` bytes (`{"roots":[...]}`).
    pub fn parseJson(gpa: Allocator, json_bytes: []const u8) Error!PhonemeVocab {
        const Schema = struct {
            roots: []const []const u8,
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
        };
    }

    /// Releases the vocabulary arena.
    pub fn deinit(self: *PhonemeVocab) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Greedy longest-match encoding of an IPA string into VoXtream3 root indices.
    /// Unknown diacritics/spaces are skipped gracefully.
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
};

test "PhonemeVocab greedy longest-match encodes multi-byte IPA roots" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"roots":["b","o","n","ʒ","u","ʁ","aɪ"]}
    ;
    var vocab = try PhonemeVocab.parseJson(gpa, raw);
    defer vocab.deinit();

    // "bɔ̃ʒuʁ" -> matches b(0), ʒ(3), u(4), ʁ(5) while skipping unknown ɔ̃.
    const ids = try vocab.encodeIpa(gpa, "b\xc9\x94\xcc\x83\xca\x92u\xca\x81");
    defer gpa.free(ids);
    try std.testing.expectEqualSlices(u16, &.{ 0, 3, 4, 5 }, ids);
}

test "EspeakPhonemizer dynamically loads libespeak-ng.so.1 when installed" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var ph = EspeakPhonemizer.open(io) catch |err| switch (err) {
        error.LibraryNotFound => return,
        else => return err,
    };
    defer ph.deinit();

    const ipa = try ph.textToIpa(gpa, "fr", "Bonjour");
    defer gpa.free(ipa);
    try std.testing.expect(ipa.len > 0);
}
