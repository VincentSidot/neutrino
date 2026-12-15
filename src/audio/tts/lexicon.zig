//! Configurable FR/EN technical pronunciation lexicon and French spoken-form
//! normalizer for VoXtream3 TTS (`#104`).
//!
//! - Built-in table of common acronyms, project names, and English tech loanwords.
//! - Optional user override file (`~/.config/neutrino/pronunciation.zon` or CLI path)
//!   supporting direct `_`-delimited IPA (`ipa:...`), English voice switch (`en`),
//!   or spoken French text rewrite (`text:...`).
//! - Zero steady-state heap allocations during lookup (pre-built lowercase hash map
//!   loaded once at engine open).

const std = @import("std");
const Allocator = std.mem.Allocator;

/// How a lexicon entry overrides default G2P pronunciation.
pub const EntryKind = enum(u8) {
    /// Emit exact `_`-delimited IPA tokens directly (bypassing `espeak-ng`).
    ipa,
    /// Phonemize with `espeak-ng` `en-us` (code-switched English span).
    en,
    /// Replace token with explicit spoken French text before `espeak-ng`.
    rewrite,
};

/// Single pronunciation lexicon entry.
pub const Entry = struct {
    kind: EntryKind,
    /// `_`-delimited IPA for `.ipa`, spoken text for `.rewrite`, empty for `.en`.
    value: []const u8 = "",
};

const StaticEntry = struct {
    key: []const u8,
    entry: Entry,
};

/// Built-in default FR + AI/systems tech pronunciation overrides.
///
/// Uses inline `.rewrite` entries (never splitting the surrounding French clause in
/// `espeak-ng`, preserving natural stress and liaisons) strictly for words that
/// `espeak-ng -v fr` mispronounces (`VRAM`, `commit`, `prompt`, `VoXtream`, `Jev`,
/// English dev loanwords). Acronyms and names already handled cleanly with proper
/// French stress by `espeak-ng -v fr` (`GPU`, `CPU`, `API`, `CLI`, `LLM`, `TTS`,
/// `STT`, `CUDA`, `RTX`, `HTTP`, `SSE`, `Zig`, `neutrino`, `tau`, `Qwen4`, `NVPTX`,
/// `streaming`, `benchmark`, `token`, `chunk`) are left untouched so clauses stay unbroken.
const builtin_entries = [_]StaticEntry{
    .{ .key = "vram", .entry = .{ .kind = .rewrite, .value = "vé ram" } },
    .{ .key = "voxtream", .entry = .{ .kind = .rewrite, .value = "voxtrime" } },
    .{ .key = "voxtream3", .entry = .{ .kind = .rewrite, .value = "voxtrime trois" } },
    .{ .key = "jev", .entry = .{ .kind = .rewrite, .value = "jève" } },
    .{ .key = "github", .entry = .{ .kind = .rewrite, .value = "guiteube" } },
    .{ .key = "pipewire", .entry = .{ .kind = .rewrite, .value = "païpe waïeur" } },
    .{ .key = "hyprland", .entry = .{ .kind = .rewrite, .value = "aïperlande" } },
    .{ .key = "comfyui", .entry = .{ .kind = .rewrite, .value = "comfi u i" } },
    .{ .key = "commit", .entry = .{ .kind = .rewrite, .value = "commite" } },
    .{ .key = "commits", .entry = .{ .kind = .rewrite, .value = "commites" } },
    .{ .key = "prompt", .entry = .{ .kind = .rewrite, .value = "prompte" } },
    .{ .key = "prompts", .entry = .{ .kind = .rewrite, .value = "promptes" } },
    .{ .key = "workflow", .entry = .{ .kind = .rewrite, .value = "workflo" } },
    .{ .key = "workflows", .entry = .{ .kind = .rewrite, .value = "workflos" } },
    .{ .key = "backchannel", .entry = .{ .kind = .rewrite, .value = "baque tchanel" } },
    .{ .key = "worktree", .entry = .{ .kind = .rewrite, .value = "worktri" } },
    .{ .key = "roofline", .entry = .{ .kind = .rewrite, .value = "rouflaïne" } },
    .{ .key = "fallback", .entry = .{ .kind = .rewrite, .value = "folbaque" } },
    .{ .key = "handoff", .entry = .{ .kind = .rewrite, .value = "andofe" } },
    .{ .key = "backlog", .entry = .{ .kind = .rewrite, .value = "baquelogue" } },
    .{ .key = "payload", .entry = .{ .kind = .rewrite, .value = "pélaude" } },
    .{ .key = "endpoint", .entry = .{ .kind = .rewrite, .value = "endpoïnte" } },
    .{ .key = "pipeline", .entry = .{ .kind = .rewrite, .value = "païplaïne" } },
    .{ .key = "buffer", .entry = .{ .kind = .rewrite, .value = "beufeur" } },
    .{ .key = "thread", .entry = .{ .kind = .rewrite, .value = "srède" } },
    .{ .key = "threads", .entry = .{ .kind = .rewrite, .value = "srèdes" } },
    .{ .key = "build", .entry = .{ .kind = .rewrite, .value = "bilde" } },
    .{ .key = "builds", .entry = .{ .kind = .rewrite, .value = "bildes" } },
    .{ .key = "merge", .entry = .{ .kind = .rewrite, .value = "meurdge" } },
    .{ .key = "push", .entry = .{ .kind = .rewrite, .value = "pouche" } },
    .{ .key = "pull", .entry = .{ .kind = .rewrite, .value = "poule" } },
    .{ .key = "branch", .entry = .{ .kind = .rewrite, .value = "brantche" } },
    .{ .key = "slab", .entry = .{ .kind = .rewrite, .value = "slabe" } },
    .{ .key = "slabs", .entry = .{ .kind = .rewrite, .value = "slabes" } },
    .{ .key = "spill", .entry = .{ .kind = .rewrite, .value = "spile" } },
    .{ .key = "spills", .entry = .{ .kind = .rewrite, .value = "spiles" } },
    .{ .key = "lint", .entry = .{ .kind = .rewrite, .value = "linte" } },
    .{ .key = "debug", .entry = .{ .kind = .rewrite, .value = "débeug" } },
    .{ .key = "release", .entry = .{ .kind = .rewrite, .value = "rilise" } },
    .{ .key = "patch", .entry = .{ .kind = .rewrite, .value = "patche" } },
    .{ .key = "stack", .entry = .{ .kind = .rewrite, .value = "staque" } },
    .{ .key = "heap", .entry = .{ .kind = .rewrite, .value = "hipe" } },
    .{ .key = "leak", .entry = .{ .kind = .rewrite, .value = "lique" } },
    .{ .key = "hook", .entry = .{ .kind = .rewrite, .value = "houque" } },
    .{ .key = "hooks", .entry = .{ .kind = .rewrite, .value = "houques" } },
    .{ .key = "mood", .entry = .{ .kind = .rewrite, .value = "moude" } },
    .{ .key = "barge", .entry = .{ .kind = .rewrite, .value = "bardge" } },
    .{ .key = "preset", .entry = .{ .kind = .rewrite, .value = "précète" } },
    .{ .key = "presets", .entry = .{ .kind = .rewrite, .value = "précètes" } },
    .{ .key = "sampler", .entry = .{ .kind = .rewrite, .value = "sampleur" } },
    .{ .key = "router", .entry = .{ .kind = .rewrite, .value = "routeur" } },
    .{ .key = "socket", .entry = .{ .kind = .rewrite, .value = "soquète" } },
    .{ .key = "pool", .entry = .{ .kind = .rewrite, .value = "poule" } },
    .{ .key = "daemon", .entry = .{ .kind = .rewrite, .value = "démon" } },
    .{ .key = "kernel", .entry = .{ .kind = .rewrite, .value = "kèrnel" } },
    .{ .key = "kernels", .entry = .{ .kind = .rewrite, .value = "kèrnels" } },
};

/// Pre-built case-insensitive pronunciation table (zero steady-state lookup allocations).
pub const PronunciationLexicon = struct {
    arena: std.heap.ArenaAllocator,
    map: std.StringHashMapUnmanaged(Entry) = .empty,

    /// Builds a lexicon seeded with the built-in FR/tech table.
    pub fn initDefault(gpa: Allocator) Allocator.Error!PronunciationLexicon {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var map: std.StringHashMapUnmanaged(Entry) = .empty;
        errdefer map.deinit(a);
        try map.ensureTotalCapacity(a, builtin_entries.len + 32);
        for (builtin_entries) |item| {
            map.putAssumeCapacity(item.key, item.entry);
        }
        return .{ .arena = arena, .map = map };
    }

    /// Releases the lexicon arena.
    pub fn deinit(self: *PronunciationLexicon) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Loads user overrides from a lightweight `.zon` or `key = value` text file.
    /// Supported value forms:
    /// - `"en"` -> English `en-us` phonemization
    /// - `"ipa:<delimited_ipa>"` -> direct `_`-delimited IPA tokens
    /// - `"text:<spoken_fr>"` or plain string -> spoken text rewrite
    /// Supports both ZON syntax (`.gpu = "ipa:ʒ_e_p_e_y",`) and plain `gpu = ipa:...` lines.
    pub fn loadOverridesText(self: *PronunciationLexicon, raw: []const u8) Allocator.Error!usize {
        const a = self.arena.allocator();
        var count: usize = 0;
        var line_it = std.mem.splitScalar(u8, raw, '\n');
        while (line_it.next()) |line_raw| {
            var line = std.mem.trim(u8, line_raw, " \t\r,{}");
            if (line.len == 0 or std.mem.startsWith(u8, line, "//") or std.mem.startsWith(u8, line, "#")) continue;
            // Strip inline comments outside quotes.
            if (std.mem.find(u8, line, "//")) |cpos| {
                line = std.mem.trimEnd(u8, line[0..cpos], " \t,");
            }
            const eq = std.mem.findScalar(u8, line, '=') orelse continue;
            var k_raw = std.mem.trim(u8, line[0..eq], " \t.\"@");
            var v_raw = std.mem.trim(u8, line[eq + 1 ..], " \t,");
            if (v_raw.len >= 2 and v_raw[0] == '"' and v_raw[v_raw.len - 1] == '"') {
                v_raw = v_raw[1 .. v_raw.len - 1];
            }
            if (k_raw.len >= 2 and k_raw[0] == '"' and k_raw[k_raw.len - 1] == '"') {
                k_raw = k_raw[1 .. k_raw.len - 1];
            }
            if (k_raw.len == 0 or v_raw.len == 0) continue;

            const key_lower = try a.alloc(u8, k_raw.len);
            for (k_raw, 0..) |c, i| key_lower[i] = std.ascii.toLower(c);

            const entry: Entry = if (std.ascii.eqlIgnoreCase(v_raw, "en") or std.ascii.eqlIgnoreCase(v_raw, "en-us"))
                .{ .kind = .en }
            else if (std.mem.startsWith(u8, v_raw, "ipa:"))
                .{ .kind = .ipa, .value = try a.dupe(u8, v_raw["ipa:".len..]) }
            else if (std.mem.startsWith(u8, v_raw, "text:"))
                .{ .kind = .rewrite, .value = try a.dupe(u8, v_raw["text:".len..]) }
            else
                .{ .kind = .rewrite, .value = try a.dupe(u8, v_raw) };

            try self.map.put(a, key_lower, entry);
            count += 1;
        }
        return count;
    }

    /// Loads optional user override file from `path` (no-op if file does not exist).
    pub fn loadOverridesFile(self: *PronunciationLexicon, io: std.Io, path: []const u8) Allocator.Error!usize {
        const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return 0;
        defer f.close(io);
        const st = f.stat(io) catch return 0;
        if (st.size == 0 or st.size > 1024 * 1024) return 0;
        const buf = try self.arena.allocator().alloc(u8, @intCast(st.size));
        const n = f.readPositionalAll(io, buf, 0) catch return 0;
        return self.loadOverridesText(buf[0..n]);
    }

    /// Zero-allocation case-insensitive lookup of a word token (stack lowercasing up to 64 bytes).
    pub fn lookup(self: *const PronunciationLexicon, word: []const u8) ?Entry {
        if (word.len == 0 or word.len > 64) return null;
        var lower_buf: [64]u8 = undefined;
        for (word, 0..) |c, i| lower_buf[i] = std.ascii.toLower(c);
        return self.map.get(lower_buf[0..word.len]);
    }
};

/// Common Frenchified `-ing`/`-ck` loanwords that should stay in French G2P (`#109`).
const french_loanword_stoplist = [_][]const u8{
    "parking",
    "parkings",
    "camping",
    "campings",
    "footing",
    "pressing",
    "shampooing",
    "jogging",
    "brushing",
    "planning",
    "plannings",
    "meeting",
    "meetings",
    "casting",
    "lifting",
    "zapping",
    "stock",
    "stocks",
    "rock",
};

/// True if `word` looks like an English tech loanword not already in French
/// (lightweight orthographic heuristic: trailing `-ing` / `-ck` / leading `wh`).
pub fn looksLikeEnglishTechWord(word: []const u8) bool {
    if (word.len < 4 or word.len > 32) return false;
    var low: [32]u8 = undefined;
    for (word, 0..) |c, i| {
        if (!std.ascii.isAlphabetic(c)) return false;
        low[i] = std.ascii.toLower(c);
    }
    const s = low[0..word.len];
    for (french_loanword_stoplist) |fr| {
        if (std.mem.eql(u8, s, fr)) return false;
    }
    if (std.mem.endsWith(u8, s, "ing") and s.len >= 5) return true;
    if (std.mem.endsWith(u8, s, "ck") or std.mem.endsWith(u8, s, "cks")) return true;
    if (std.mem.startsWith(u8, s, "wh")) return true;
    return false;
}

/// Expands French spoken-form units, decimals, versions, multipliers, and symbols
/// (`185.6 tok/s`, `22 GiB`, `v3.2`, `35B`, `10 ms`, `%`, `->`, `<=`, `>=`, `1024x1024`)
/// before clause splitting & G2P (`#104`).
pub fn expandSpokenFormFr(gpa: Allocator, text: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, text.len + text.len / 4);

    var i: usize = 0;
    while (i < text.len) {
        // Multi-char operators & arrows (`->`, `<=`, `>=`, `!=`, UTF-8 `→`, `≤`, `≥`).
        if (i + 2 <= text.len and std.mem.eql(u8, text[i .. i + 2], "->")) {
            try appendSpaced(&out, gpa, "vers", text, i + 2);
            i += 2;
            continue;
        }
        if (i + 3 <= text.len and std.mem.eql(u8, text[i .. i + 3], "\xe2\x86\x92")) { // →
            try appendSpaced(&out, gpa, "vers", text, i + 3);
            i += 3;
            continue;
        }
        if (i + 2 <= text.len and std.mem.eql(u8, text[i .. i + 2], "<=")) {
            try appendSpaced(&out, gpa, "inférieur ou égal à", text, i + 2);
            i += 2;
            continue;
        }
        if (i + 3 <= text.len and std.mem.eql(u8, text[i .. i + 3], "\xe2\x89\xa4")) { // ≤
            try appendSpaced(&out, gpa, "inférieur ou égal à", text, i + 3);
            i += 3;
            continue;
        }
        if (i + 2 <= text.len and std.mem.eql(u8, text[i .. i + 2], ">=")) {
            try appendSpaced(&out, gpa, "supérieur ou égal à", text, i + 2);
            i += 2;
            continue;
        }
        if (i + 3 <= text.len and std.mem.eql(u8, text[i .. i + 3], "\xe2\x89\xa5")) { // ≥
            try appendSpaced(&out, gpa, "supérieur ou égal à", text, i + 3);
            i += 3;
            continue;
        }
        if (i + 2 <= text.len and std.mem.eql(u8, text[i .. i + 2], "!=")) {
            try appendSpaced(&out, gpa, "différent de", text, i + 2);
            i += 2;
            continue;
        }
        if (text[i] == '%') {
            try appendSpaced(&out, gpa, "pour cent", text, i + 1);
            i += 1;
            continue;
        }

        // Version pattern `v3.2` / `v2.1.0` at word boundary -> `version 3 point 2`.
        if ((text[i] == 'v' or text[i] == 'V') and
            (i == 0 or !std.ascii.isAlphanumeric(text[i - 1])) and
            i + 1 < text.len and std.ascii.isDigit(text[i + 1]))
        {
            var j = i + 1;
            while (j < text.len and (std.ascii.isDigit(text[j]) or text[j] == '.')) : (j += 1) {}
            const ver_body = std.mem.trimEnd(u8, text[i + 1 .. j], ".");
            if (ver_body.len > 0) {
                const ver_end = i + 1 + ver_body.len;
                try appendSpaced(&out, gpa, "version", text, i + 1);
                var part_it = std.mem.splitScalar(u8, ver_body, '.');
                var first = true;
                while (part_it.next()) |part| {
                    if (part.len == 0) continue;
                    if (!first) try appendSpaced(&out, gpa, "point", " ", 0);
                    try appendSpaced(&out, gpa, part, text, ver_end);
                    first = false;
                }
                i = ver_end;
                continue;
            }
        }

        // Compound slash units (`tok/s`, `GB/s`, `Go/s`, `MB/s`, `Mo/s`).
        if (matchUnitAt(text, i, "tok/s")) {
            try appendSpaced(&out, gpa, "tokens par seconde", text, i + "tok/s".len);
            i += "tok/s".len;
            continue;
        }
        if (matchUnitAt(text, i, "GB/s") or matchUnitAt(text, i, "Go/s")) {
            try appendSpaced(&out, gpa, "gigaoctets par seconde", text, i + 4);
            i += 4;
            continue;
        }
        if (matchUnitAt(text, i, "MB/s") or matchUnitAt(text, i, "Mo/s")) {
            try appendSpaced(&out, gpa, "mégaoctets par seconde", text, i + 4);
            i += 4;
            continue;
        }

        // Number-adjacent patterns: decimals (`185.6` -> `185 virgule 6`),
        // dimensions (`1024x1024` / `1024×1024` -> `1024 par 1024`),
        // suffixes (`35B` -> `35 milliards`, `32k` -> `32 mille`, `1M` -> `1 million`),
        // and unit abbreviations (`GiB`, `MiB`, `KiB`, `ms`, `MHz`, `GHz`, `dB`, `TOPS`).
        if (std.ascii.isDigit(text[i])) {
            const num_start = i;
            while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
            try out.appendSlice(gpa, text[num_start..i]);

            // Decimal point between digits: `185.6` -> `185 virgule 6`.
            if (i + 1 < text.len and text[i] == '.' and std.ascii.isDigit(text[i + 1])) {
                i += 1;
                const frac_start = i;
                while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
                try appendSpaced(&out, gpa, "virgule", " ", 0);
                try appendSpaced(&out, gpa, text[frac_start..i], text, i);
            }

            // Dimension `NxM` or `N×M` -> `N par M`.
            if (i + 1 < text.len and (text[i] == 'x' or text[i] == 'X') and std.ascii.isDigit(text[i + 1])) {
                try appendSpaced(&out, gpa, "par", text, i + 1);
                i += 1;
                continue;
            }
            if (i + 2 < text.len and std.mem.eql(u8, text[i .. i + 2], "\xc3\x97") and std.ascii.isDigit(text[i + 2])) {
                try appendSpaced(&out, gpa, "par", text, i + 2);
                i += 2;
                continue;
            }

            // Attached magnitude suffix (`35B`, `1M`, `32k` without space).
            if (i < text.len and isBoundaryAfter(text, i + 1)) {
                if (text[i] == 'B') {
                    try appendSpaced(&out, gpa, "milliards", text, i + 1);
                    i += 1;
                    continue;
                }
                if (text[i] == 'M') {
                    try appendSpaced(&out, gpa, "millions", text, i + 1);
                    i += 1;
                    continue;
                }
                if (text[i] == 'k' or text[i] == 'K') {
                    try appendSpaced(&out, gpa, "mille", text, i + 1);
                    i += 1;
                    continue;
                }
            }

            // Optional space + unit (`10 ms`, `22 GiB`, `512 MiB`, `1900 MHz`, `66 dB`).
            var u_idx = i;
            while (u_idx < text.len and text[u_idx] == ' ') : (u_idx += 1) {}
            if (expandUnitAfterNumber(text, u_idx)) |u| {
                try appendSpaced(&out, gpa, u.spoken, text, u_idx + u.len);
                i = u_idx + u.len;
            }
            continue;
        }

        // Standalone storage units (`GiB`, `MiB`, `KiB`, `MHz`, `GHz`, `TOPS`).
        if (expandStandaloneUnit(text, i)) |u| {
            try appendSpaced(&out, gpa, u.spoken, text, i + u.len);
            i += u.len;
            continue;
        }

        try out.append(gpa, text[i]);
        i += 1;
    }

    return out.toOwnedSlice(gpa);
}

const UnitMatch = struct { len: usize, spoken: []const u8 };

fn isBoundaryBefore(text: []const u8, pos: usize) bool {
    return pos == 0 or !std.ascii.isAlphanumeric(text[pos - 1]);
}

fn isBoundaryAfter(text: []const u8, pos: usize) bool {
    return pos >= text.len or !std.ascii.isAlphanumeric(text[pos]);
}

fn matchUnitAt(text: []const u8, pos: usize, lit: []const u8) bool {
    if (!isBoundaryBefore(text, pos)) return false;
    if (pos + lit.len > text.len) return false;
    if (!std.mem.eql(u8, text[pos .. pos + lit.len], lit)) return false;
    return isBoundaryAfter(text, pos + lit.len);
}

fn expandUnitAfterNumber(text: []const u8, pos: usize) ?UnitMatch {
    const table = [_]struct { lit: []const u8, spoken: []const u8 }{
        .{ .lit = "GiB", .spoken = "gigaoctets" },
        .{ .lit = "MiB", .spoken = "mégaoctets" },
        .{ .lit = "KiB", .spoken = "kilooctets" },
        .{ .lit = "Go", .spoken = "gigaoctets" },
        .{ .lit = "Mo", .spoken = "mégaoctets" },
        .{ .lit = "Ko", .spoken = "kilooctets" },
        .{ .lit = "GB", .spoken = "gigaoctets" },
        .{ .lit = "MB", .spoken = "mégaoctets" },
        .{ .lit = "KB", .spoken = "kilooctets" },
        .{ .lit = "MHz", .spoken = "mégahertz" },
        .{ .lit = "GHz", .spoken = "gigahertz" },
        .{ .lit = "TOPS", .spoken = "téraopérations par seconde" },
        .{ .lit = "ms", .spoken = "millisecondes" },
        .{ .lit = "us", .spoken = "microsecondes" },
        .{ .lit = "\xc2\xb5s", .spoken = "microsecondes" }, // µs
        .{ .lit = "dB", .spoken = "décibels" },
    };
    for (table) |item| {
        if (pos + item.lit.len <= text.len and
            std.mem.eql(u8, text[pos .. pos + item.lit.len], item.lit) and
            isBoundaryAfter(text, pos + item.lit.len))
        {
            return .{ .len = item.lit.len, .spoken = item.spoken };
        }
    }
    return null;
}

fn expandStandaloneUnit(text: []const u8, pos: usize) ?UnitMatch {
    if (!isBoundaryBefore(text, pos)) return null;
    const table = [_]struct { lit: []const u8, spoken: []const u8 }{
        .{ .lit = "GiB", .spoken = "gigaoctets" },
        .{ .lit = "MiB", .spoken = "mégaoctets" },
        .{ .lit = "KiB", .spoken = "kilooctets" },
        .{ .lit = "MHz", .spoken = "mégahertz" },
        .{ .lit = "GHz", .spoken = "gigahertz" },
        .{ .lit = "TOPS", .spoken = "téraopérations par seconde" },
    };
    for (table) |item| {
        if (pos + item.lit.len <= text.len and
            std.mem.eql(u8, text[pos .. pos + item.lit.len], item.lit) and
            isBoundaryAfter(text, pos + item.lit.len))
        {
            return .{ .len = item.lit.len, .spoken = item.spoken };
        }
    }
    return null;
}

fn appendSpaced(out: *std.ArrayList(u8), gpa: Allocator, s: []const u8, src: []const u8, next_idx: usize) Allocator.Error!void {
    if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') {
        try out.append(gpa, ' ');
    }
    try out.appendSlice(gpa, s);
    if (next_idx < src.len) {
        const nc = src[next_idx];
        if (nc != ' ' and nc != '.' and nc != ',' and nc != '?' and nc != '!' and nc != ';' and nc != ':' and nc != ')') {
            try out.append(gpa, ' ');
        }
    }
}

test "PronunciationLexicon default lookup and ZON override parsing" {
    const gpa = std.testing.allocator;
    var lex = try PronunciationLexicon.initDefault(gpa);
    defer lex.deinit();

    const vram = lex.lookup("VRAM").?;
    try std.testing.expectEqual(EntryKind.rewrite, vram.kind);
    try std.testing.expectEqualStrings("vé ram", vram.value);

    const commit = lex.lookup("Commit").?;
    try std.testing.expectEqual(EntryKind.rewrite, commit.kind);
    try std.testing.expectEqualStrings("commite", commit.value);

    const added = try lex.loadOverridesText(
        \\.{
        \\    .qwen4 = "ipa:k_w_ɛ_n_k_a_t_ʁ",
        \\    .mytool = "en",
        \\    .vbar = "text:vé barre",
        \\}
    );
    try std.testing.expectEqual(@as(usize, 3), added);
    try std.testing.expectEqualStrings("k_w_ɛ_n_k_a_t_ʁ", lex.lookup("Qwen4").?.value);
    try std.testing.expectEqual(EntryKind.en, lex.lookup("MYTOOL").?.kind);
    try std.testing.expectEqual(EntryKind.rewrite, lex.lookup("vbar").?.kind);
    try std.testing.expectEqualStrings("vé barre", lex.lookup("VBAR").?.value);
    try std.testing.expect(!looksLikeEnglishTechWord("parking"));
    try std.testing.expect(!looksLikeEnglishTechWord("stock"));
    try std.testing.expect(looksLikeEnglishTechWord("streaming"));
}

test "expandSpokenFormFr expands units, decimals, versions, dimensions and operators" {
    const gpa = std.testing.allocator;
    const got = try expandSpokenFormFr(gpa, "Qwen4 35B tourne à 185.6 tok/s sous 22 GiB (v3.2, 10 ms, 98%, 1024x1024, a -> b <= c)");
    defer gpa.free(got);

    try std.testing.expect(std.mem.find(u8, got, "35 milliards") != null);
    try std.testing.expect(std.mem.find(u8, got, "185 virgule 6") != null);
    try std.testing.expect(std.mem.find(u8, got, "tokens par seconde") != null);
    try std.testing.expect(std.mem.find(u8, got, "22 gigaoctets") != null);
    try std.testing.expect(std.mem.find(u8, got, "version 3 point 2") != null);
    try std.testing.expect(std.mem.find(u8, got, "10 millisecondes") != null);
    try std.testing.expect(std.mem.find(u8, got, "98 pour cent") != null);
    try std.testing.expect(std.mem.find(u8, got, "1024 par 1024") != null);
    try std.testing.expect(std.mem.find(u8, got, "vers") != null);
    try std.testing.expect(std.mem.find(u8, got, "inférieur ou égal à") != null);
}
