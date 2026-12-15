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
const builtin_entries = [_]StaticEntry{
    // Direct IPA for acronyms, project names & abbreviations that espeak FR mangles.
    .{ .key = "gpu", .entry = .{ .kind = .ipa, .value = "ʒ_e_p_e_y" } },
    .{ .key = "gpus", .entry = .{ .kind = .ipa, .value = "ʒ_e_p_e_y" } },
    .{ .key = "cpu", .entry = .{ .kind = .ipa, .value = "s_e_p_e_y" } },
    .{ .key = "cpus", .entry = .{ .kind = .ipa, .value = "s_e_p_e_y" } },
    .{ .key = "vram", .entry = .{ .kind = .ipa, .value = "v_e_ʁ_a_m" } },
    .{ .key = "ram", .entry = .{ .kind = .ipa, .value = "ʁ_a_m" } },
    .{ .key = "kv", .entry = .{ .kind = .ipa, .value = "k_a_v_e" } },
    .{ .key = "mtp", .entry = .{ .kind = .ipa, .value = "ɛ_m_t_e_p_e" } },
    .{ .key = "cuda", .entry = .{ .kind = .ipa, .value = "k_y_d_a" } },
    .{ .key = "sse", .entry = .{ .kind = .ipa, .value = "ɛ_s_ɛ_s_ø" } },
    .{ .key = "api", .entry = .{ .kind = .ipa, .value = "a_p_e_i" } },
    .{ .key = "apis", .entry = .{ .kind = .ipa, .value = "a_p_e_i" } },
    .{ .key = "cli", .entry = .{ .kind = .ipa, .value = "s_e_ɛ_l_i" } },
    .{ .key = "tui", .entry = .{ .kind = .ipa, .value = "t_e_y_i" } },
    .{ .key = "pr", .entry = .{ .kind = .ipa, .value = "p_e_ɛ_ʁ" } },
    .{ .key = "json", .entry = .{ .kind = .ipa, .value = "ʒ_i_z_ɔ_n" } },
    .{ .key = "gguf", .entry = .{ .kind = .ipa, .value = "ʒ_e_ʒ_e_y_ɛ_f" } },
    .{ .key = "qwen", .entry = .{ .kind = .ipa, .value = "k_w_ɛ_n" } },
    .{ .key = "zig", .entry = .{ .kind = .ipa, .value = "z_i_ɡ" } },
    .{ .key = "neutrino", .entry = .{ .kind = .ipa, .value = "n_ø_t_ʁ_i_n_o" } },
    .{ .key = "tau", .entry = .{ .kind = .ipa, .value = "t_o" } },
    .{ .key = "voxtream", .entry = .{ .kind = .ipa, .value = "v_ɔ_k_s_t_ʁ_i_m" } },
    .{ .key = "jev", .entry = .{ .kind = .ipa, .value = "ʒ_ɛ_v" } },
    .{ .key = "onnx", .entry = .{ .kind = .ipa, .value = "o_ɛ_n_ɛ_n_i_k_s" } },
    .{ .key = "ptx", .entry = .{ .kind = .ipa, .value = "p_e_t_e_i_k_s" } },
    .{ .key = "sass", .entry = .{ .kind = .ipa, .value = "s_a_s" } },
    .{ .key = "llm", .entry = .{ .kind = .ipa, .value = "ɛ_l_ɛ_l_ɛ_m" } },
    .{ .key = "llms", .entry = .{ .kind = .ipa, .value = "ɛ_l_ɛ_l_ɛ_m" } },
    .{ .key = "tts", .entry = .{ .kind = .ipa, .value = "t_e_t_e_ɛ_s" } },
    .{ .key = "stt", .entry = .{ .kind = .ipa, .value = "ɛ_s_t_e_t_e" } },
    .{ .key = "vae", .entry = .{ .kind = .ipa, .value = "v_e_a_ø" } },
    .{ .key = "dit", .entry = .{ .kind = .ipa, .value = "d_e_i_t_e" } },
    .{ .key = "moe", .entry = .{ .kind = .ipa, .value = "ɛ_m_o_ø" } },
    .{ .key = "rtx", .entry = .{ .kind = .ipa, .value = "ɛ_ʁ_t_e_i_k_s" } },
    .{ .key = "pcie", .entry = .{ .kind = .ipa, .value = "p_e_s_e_i_ø" } },
    .{ .key = "hbm", .entry = .{ .kind = .ipa, .value = "a_ʃ_b_e_ɛ_m" } },
    .{ .key = "nvme", .entry = .{ .kind = .ipa, .value = "ɛ_n_v_e_ɛ_m_ø" } },
    .{ .key = "http", .entry = .{ .kind = .ipa, .value = "a_ʃ_t_e_t_e_p_e" } },
    .{ .key = "url", .entry = .{ .kind = .ipa, .value = "y_ɛ_ʁ_ɛ_l" } },
    .{ .key = "sql", .entry = .{ .kind = .ipa, .value = "ɛ_s_k_y_ɛ_l" } },
    .{ .key = "oom", .entry = .{ .kind = .ipa, .value = "o_o_ɛ_m" } },
    .{ .key = "dma", .entry = .{ .kind = .ipa, .value = "d_e_ɛ_m_a" } },
    .{ .key = "lru", .entry = .{ .kind = .ipa, .value = "ɛ_l_ɛ_ʁ_y" } },
    .{ .key = "ideogram", .entry = .{ .kind = .ipa, .value = "i_d_e_o_ɡ_ʁ_a_m" } },
    .{ .key = "comfyui", .entry = .{ .kind = .ipa, .value = "k_ɔ_m_f_i_y_i" } },
    .{ .key = "bf16", .entry = .{ .kind = .ipa, .value = "b_e_ɛ_f_s_ɛ_z" } },
    .{ .key = "fp16", .entry = .{ .kind = .ipa, .value = "ɛ_f_p_e_s_ɛ_z" } },
    .{ .key = "fp8", .entry = .{ .kind = .ipa, .value = "ɛ_f_p_e_ɥ_i_t" } },
    .{ .key = "int8", .entry = .{ .kind = .ipa, .value = "i_ɛ_n_t_e_ɥ_i_t" } },
    .{ .key = "q4_k", .entry = .{ .kind = .ipa, .value = "k_y_k_a_t_ʁ_k_a" } },
    .{ .key = "q8_0", .entry = .{ .kind = .ipa, .value = "k_y_ɥ_i_t_z_e_ʁ_o" } },
    .{ .key = "rope", .entry = .{ .kind = .ipa, .value = "ʁ_o_p" } },
    .{ .key = "gqa", .entry = .{ .kind = .ipa, .value = "ʒ_e_k_y_a" } },
    .{ .key = "gdn", .entry = .{ .kind = .ipa, .value = "ʒ_e_d_e_ɛ_n" } },
    .{ .key = "vad", .entry = .{ .kind = .ipa, .value = "v_e_a_d_e" } },
    .{ .key = "eou", .entry = .{ .kind = .ipa, .value = "ø_o_y" } },
    .{ .key = "aec", .entry = .{ .kind = .ipa, .value = "a_ø_s_e" } },
    .{ .key = "mimi", .entry = .{ .kind = .ipa, .value = "m_i_m_i" } },
    .{ .key = "kyutai", .entry = .{ .kind = .ipa, .value = "k_j_u_t_a_j" } },
    .{ .key = "qwen4", .entry = .{ .kind = .ipa, .value = "k_w_ɛ_n_k_a_t_ʁ" } },
    .{ .key = "pipewire", .entry = .{ .kind = .ipa, .value = "p_a_j_p_w_a_j_ə_ʁ" } },
    .{ .key = "hyprland", .entry = .{ .kind = .ipa, .value = "a_j_p_ə_ʁ_l_a_n_d" } },
    .{ .key = "github", .entry = .{ .kind = .ipa, .value = "ɡ_i_t_œ_b" } },
    .{ .key = "docker", .entry = .{ .kind = .ipa, .value = "d_ɔ_k_œ_ʁ" } },
    .{ .key = "ssh", .entry = .{ .kind = .ipa, .value = "ɛ_s_ɛ_s_a_ʃ" } },
    .{ .key = "tcp", .entry = .{ .kind = .ipa, .value = "t_e_s_e_p_e" } },
    .{ .key = "wav", .entry = .{ .kind = .ipa, .value = "w_a_v" } },
    .{ .key = "pcm", .entry = .{ .kind = .ipa, .value = "p_e_s_e_ɛ_m" } },
    .{ .key = "vllm", .entry = .{ .kind = .ipa, .value = "v_e_ɛ_l_ɛ_l_ɛ_m" } },
    .{ .key = "ggml", .entry = .{ .kind = .ipa, .value = "ʒ_e_ʒ_e_ɛ_m_ɛ_l" } },
    .{ .key = "ptxas", .entry = .{ .kind = .ipa, .value = "p_e_t_e_i_k_s_a_ɛ_s" } },

    // English tech loanwords phonemized via `espeak-ng en-us`.
    .{ .key = "commit", .entry = .{ .kind = .en } },
    .{ .key = "commits", .entry = .{ .kind = .en } },
    .{ .key = "benchmark", .entry = .{ .kind = .en } },
    .{ .key = "benchmarks", .entry = .{ .kind = .en } },
    .{ .key = "streaming", .entry = .{ .kind = .en } },
    .{ .key = "workflow", .entry = .{ .kind = .en } },
    .{ .key = "workflows", .entry = .{ .kind = .en } },
    .{ .key = "backchannel", .entry = .{ .kind = .en } },
    .{ .key = "kernel", .entry = .{ .kind = .en } },
    .{ .key = "kernels", .entry = .{ .kind = .en } },
    .{ .key = "sandbox", .entry = .{ .kind = .en } },
    .{ .key = "thread", .entry = .{ .kind = .en } },
    .{ .key = "threads", .entry = .{ .kind = .en } },
    .{ .key = "lint", .entry = .{ .kind = .en } },
    .{ .key = "build", .entry = .{ .kind = .en } },
    .{ .key = "builds", .entry = .{ .kind = .en } },
    .{ .key = "merge", .entry = .{ .kind = .en } },
    .{ .key = "push", .entry = .{ .kind = .en } },
    .{ .key = "pull", .entry = .{ .kind = .en } },
    .{ .key = "branch", .entry = .{ .kind = .en } },
    .{ .key = "worktree", .entry = .{ .kind = .en } },
    .{ .key = "prompt", .entry = .{ .kind = .en } },
    .{ .key = "prompts", .entry = .{ .kind = .en } },
    .{ .key = "token", .entry = .{ .kind = .en } },
    .{ .key = "tokens", .entry = .{ .kind = .en } },
    .{ .key = "chunk", .entry = .{ .kind = .en } },
    .{ .key = "chunks", .entry = .{ .kind = .en } },
    .{ .key = "batch", .entry = .{ .kind = .en } },
    .{ .key = "batching", .entry = .{ .kind = .en } },
    .{ .key = "prefill", .entry = .{ .kind = .en } },
    .{ .key = "roofline", .entry = .{ .kind = .en } },
    .{ .key = "spill", .entry = .{ .kind = .en } },
    .{ .key = "spills", .entry = .{ .kind = .en } },
    .{ .key = "debug", .entry = .{ .kind = .en } },
    .{ .key = "release", .entry = .{ .kind = .en } },
    .{ .key = "payload", .entry = .{ .kind = .en } },
    .{ .key = "endpoint", .entry = .{ .kind = .en } },
    .{ .key = "daemon", .entry = .{ .kind = .en } },
    .{ .key = "socket", .entry = .{ .kind = .en } },
    .{ .key = "buffer", .entry = .{ .kind = .en } },
    .{ .key = "allocator", .entry = .{ .kind = .en } },
    .{ .key = "pool", .entry = .{ .kind = .en } },
    .{ .key = "slab", .entry = .{ .kind = .en } },
    .{ .key = "slabs", .entry = .{ .kind = .en } },
    .{ .key = "pipeline", .entry = .{ .kind = .en } },
    .{ .key = "router", .entry = .{ .kind = .en } },
    .{ .key = "sampler", .entry = .{ .kind = .en } },
    .{ .key = "logit", .entry = .{ .kind = .en } },
    .{ .key = "logits", .entry = .{ .kind = .en } },
    .{ .key = "fallback", .entry = .{ .kind = .en } },
    .{ .key = "handoff", .entry = .{ .kind = .en } },
    .{ .key = "backlog", .entry = .{ .kind = .en } },
    .{ .key = "preset", .entry = .{ .kind = .en } },
    .{ .key = "presets", .entry = .{ .kind = .en } },
    .{ .key = "mood", .entry = .{ .kind = .en } },
    .{ .key = "barge", .entry = .{ .kind = .en } },
    .{ .key = "hook", .entry = .{ .kind = .en } },
    .{ .key = "hooks", .entry = .{ .kind = .en } },
    .{ .key = "patch", .entry = .{ .kind = .en } },
    .{ .key = "diff", .entry = .{ .kind = .en } },
    .{ .key = "stack", .entry = .{ .kind = .en } },
    .{ .key = "heap", .entry = .{ .kind = .en } },
    .{ .key = "leak", .entry = .{ .kind = .en } },
    .{ .key = "frame", .entry = .{ .kind = .en } },
    .{ .key = "frames", .entry = .{ .kind = .en } },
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

    const gpu = lex.lookup("GPU").?;
    try std.testing.expectEqual(EntryKind.ipa, gpu.kind);
    try std.testing.expectEqualStrings("ʒ_e_p_e_y", gpu.value);

    const bench = lex.lookup("Benchmark").?;
    try std.testing.expectEqual(EntryKind.en, bench.kind);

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
