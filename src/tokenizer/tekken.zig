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
const root_tok = @import("root.zig");
const Allocator = std.mem.Allocator;

/// Reasoning effort mode shared with the serving layer (`off`, `low`, `high`, `xhigh`/`max`).
pub const ReasoningEffort = root_tok.ReasoningEffort;

/// Errors returned while loading or using a Tekken tokenizer.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    InvalidJson,
    InvalidBase64,
    InvalidVocab,
    OutOfMemory,
};

/// One historical assistant tool call formatted in Tekken v15 chat templates.
pub const ChatToolCall = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments: []const u8 = "{}",
};

/// One multimodal content part inside a Tekken v15 chat message (`.text` or `.image`).
pub const ContentPart = root_tok.ContentPart;

/// Merged Pixtral 2D visual token grid dimensions (`nx` columns x `ny` rows).
pub const ImageGrid = struct {
    nx: u32,
    ny: u32,
};

/// One message in a Tekken v15 multi-turn conversation.
pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8 = "",
    /// Optional structured multimodal content parts (`.text` / `.image`, `#128`).
    /// When non-empty, takes precedence over `content` during prompt encoding.
    content_parts: []const ContentPart = &.{},
    reasoning_content: []const u8 = "",
    tool_calls: []const ChatToolCall = &.{},
    tool_call_id: []const u8 = "",
    name: []const u8 = "",
};

/// Options for `TekkenTokenizer.encodeChatMessages`.
pub const ChatOptions = struct {
    reasoning_effort: ReasoningEffort = .high,
    /// Optional JSON array string of OpenAI tool definitions (`[{"type":"function",...}]`).
    tools_json: ?[]const u8 = null,
    /// When true (default), emits the prompt ready for assistant completion.
    add_generation_prompt: bool = true,
    /// Optional per-image Pixtral merged grid dimensions (`nx x ny`). When provided,
    /// each `.image` part expands into `ny` rows of `nx x [IMG]` + `[IMG_BREAK]`/`[IMG_END]`.
    /// When empty, each `.image` emits a single `[IMG]` placeholder to be expanded later by
    /// `expandImagePlaceholders` (`LlmBackend.prefillMultimodal`).
    image_grids: []const ImageGrid = &.{},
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
    tools_open_id: u32,
    tools_close_id: u32,
    tool_results_open_id: u32,
    tool_results_close_id: u32,
    tool_calls_id: u32,
    image_token_id: u32,
    image_break_token_id: u32,
    image_end_token_id: u32,
    sys_open_id: u32,
    sys_close_id: u32,
    tool_content_id: u32,
    args_id: u32,
    call_id_tok: u32,
    think_open_id: u32,
    think_close_id: u32,
    settings_open_id: u32,
    settings_close_id: u32,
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
            .tools_open_id = special_to_id.get("[AVAILABLE_TOOLS]") orelse 5,
            .tools_close_id = special_to_id.get("[/AVAILABLE_TOOLS]") orelse 6,
            .tool_results_open_id = special_to_id.get("[TOOL_RESULTS]") orelse 7,
            .tool_results_close_id = special_to_id.get("[/TOOL_RESULTS]") orelse 8,
            .tool_calls_id = special_to_id.get("[TOOL_CALLS]") orelse 9,
            .image_token_id = special_to_id.get("[IMG]") orelse 10,
            .image_break_token_id = special_to_id.get("[IMG_BREAK]") orelse 12,
            .image_end_token_id = special_to_id.get("[IMG_END]") orelse 13,
            .sys_open_id = special_to_id.get("[SYSTEM_PROMPT]") orelse 17,
            .sys_close_id = special_to_id.get("[/SYSTEM_PROMPT]") orelse 18,
            .tool_content_id = special_to_id.get("[TOOL_CONTENT]") orelse 19,
            .args_id = special_to_id.get("[ARGS]") orelse 32,
            .call_id_tok = special_to_id.get("[CALL_ID]") orelse 33,
            .think_open_id = special_to_id.get("[THINK]") orelse 34,
            .think_close_id = special_to_id.get("[/THINK]") orelse 35,
            .settings_open_id = special_to_id.get("[MODEL_SETTINGS]") orelse 36,
            .settings_close_id = special_to_id.get("[/MODEL_SETTINGS]") orelse 37,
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

    /// Conservative pre-BPE byte ceiling check (1 token is at most ~32 bytes in Tekken).
    pub fn exceedsMaxContextBytes(_: *const TekkenTokenizer, byte_len: usize, max_ctx: u32) bool {
        return byte_len > @as(usize, max_ctx) * 32;
    }

    /// Appends plain BPE-encoded `text` into `out` (never matches special control tokens; anti-injection safe).
    pub fn encodeInto(self: *const TekkenTokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayList(u32)) Allocator.Error!void {
        var pos: usize = 0;
        while (pos < text.len) {
            const end = nextChunkEnd(text, pos);
            try self.encodeChunk(gpa, text[pos..end], out);
            pos = end;
        }
    }

    /// Encodes `text` into Tekken token IDs (optionally prepending BOS `<s>`).
    pub fn encode(self: *const TekkenTokenizer, gpa: Allocator, text: []const u8, add_bos: bool) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        if (add_bos) try out.append(gpa, self.bos_id);
        try self.encodeInto(gpa, text, &out);
        return out.toOwnedSlice(gpa);
    }

    /// Encodes a single-turn user instruction in Mistral v15 chat format:
    /// `<s>[INST] <prompt> [/INST]` (no extra space around control tokens).
    pub fn encodeChat(self: *const TekkenTokenizer, gpa: Allocator, prompt: []const u8) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        try out.append(gpa, self.bos_id);
        try out.append(gpa, self.inst_open_id);
        try self.encodeInto(gpa, prompt, &out);
        try out.append(gpa, self.inst_close_id);
        return out.toOwnedSlice(gpa);
    }

    /// Appends the exact Tekken v15 / Pixtral 2D image token sequence for one
    /// `grid.nx x grid.ny` merged image: `ny` rows of `nx x [IMG]` separated by
    /// `[IMG_BREAK]` (`12`) and terminated by `[IMG_END]` (`13`).
    pub fn appendImageGrid(self: *const TekkenTokenizer, gpa: Allocator, grid: ImageGrid, out: *std.ArrayList(u32)) Allocator.Error!void {
        if (grid.nx == 0 or grid.ny == 0) return;
        const total = @as(usize, grid.ny) * (@as(usize, grid.nx) + 1);
        try out.ensureUnusedCapacity(gpa, total);
        for (0..grid.ny) |row| {
            for (0..grid.nx) |_| out.appendAssumeCapacity(self.image_token_id);
            const sep = if (row + 1 < grid.ny) self.image_break_token_id else self.image_end_token_id;
            out.appendAssumeCapacity(sep);
        }
    }

    /// Expands single `[IMG]` placeholder tokens in `prompt_ids` into their full
    /// Pixtral 2D token grids (`nx x [IMG]` + `[IMG_BREAK]`/`[IMG_END]`).
    pub fn expandImagePlaceholders(
        self: *const TekkenTokenizer,
        gpa: Allocator,
        prompt_ids: []const u32,
        grids: []const ImageGrid,
    ) Allocator.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        var extra: usize = 0;
        for (grids) |g| extra += @as(usize, g.ny) * (@as(usize, g.nx) + 1);
        try out.ensureTotalCapacity(gpa, prompt_ids.len + extra);
        var img_idx: usize = 0;
        for (prompt_ids) |tid| {
            if (tid == self.image_token_id and img_idx < grids.len) {
                try self.appendImageGrid(gpa, grids[img_idx], &out);
                img_idx += 1;
            } else {
                try out.append(gpa, tid);
            }
        }
        return out.toOwnedSlice(gpa);
    }

    /// Encodes a single-turn multimodal user instruction with one or more Pixtral
    /// images followed by text in Mistral v15 format (`<s>[MODEL_SETTINGS]...[INST]<images><prompt>[/INST]`).
    pub fn encodeChatMultimodal(
        self: *const TekkenTokenizer,
        gpa: Allocator,
        messages: []const ChatMessage,
        opts: ChatOptions,
    ) (Allocator.Error || error{InvalidRole})![]u32 {
        return self.encodeChatMessages(gpa, messages, opts);
    }

    /// Encodes a full multi-turn Mistral v15 (Tekken v15) conversation with
    /// `[MODEL_SETTINGS]` (`reasoning_effort` = `low`/`high`/`max`), `[SYSTEM_PROMPT]`,
    /// `[AVAILABLE_TOOLS]`, `[INST]`/`[/INST]`, `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`,
    /// `[THINK]`/`[/THINK]`, `[TOOL_CALLS]`/`[CALL_ID]`/`[ARGS]`, and `[TOOL_RESULTS]`/`[TOOL_CONTENT]`.
    pub fn encodeChatMessages(
        self: *const TekkenTokenizer,
        gpa: Allocator,
        messages: []const ChatMessage,
        opts: ChatOptions,
    ) (Allocator.Error || error{InvalidRole})![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);

        try out.append(gpa, self.bos_id);

        // 1. Optional `[MODEL_SETTINGS]` block for Mistral 5 tunable reasoning effort.
        // `tekken.json` declares `model_settings_builder.reasoning_effort = ["low", "high", "max"]`
        // with `accepts_none = true`, `default = "high"`.
        const settings_json: ?[]const u8 = switch (opts.reasoning_effort) {
            .low => "{\"reasoning_effort\":\"low\"}",
            .high => "{\"reasoning_effort\":\"high\"}",
            .xhigh => "{\"reasoning_effort\":\"max\"}",
            .off => "{\"reasoning_effort\":null}",
        };
        if (settings_json) |sj| {
            try out.append(gpa, self.settings_open_id);
            try self.encodeInto(gpa, sj, &out);
            try out.append(gpa, self.settings_close_id);
        }

        // 2. Leading system / developer messages merged into one `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`.
        var idx: usize = 0;
        var has_leading_sys = false;
        while (idx < messages.len and (std.mem.eql(u8, messages[idx].role, "system") or std.mem.eql(u8, messages[idx].role, "developer"))) : (idx += 1) {
            if (messages[idx].content.len == 0) continue;
            if (!has_leading_sys) {
                try out.append(gpa, self.sys_open_id);
                has_leading_sys = true;
            } else {
                try self.encodeInto(gpa, "\n\n", &out);
            }
            try self.encodeInto(gpa, messages[idx].content, &out);
        }
        if (has_leading_sys) {
            try out.append(gpa, self.sys_close_id);
        }

        // 3. Optional `[AVAILABLE_TOOLS]<json_array>[/AVAILABLE_TOOLS]`.
        if (opts.tools_json) |tj| {
            if (tj.len > 0) {
                try out.append(gpa, self.tools_open_id);
                try self.encodeInto(gpa, tj, &out);
                try out.append(gpa, self.tools_close_id);
            }
        }

        // 4. Conversation turns.
        var img_idx: usize = 0;
        while (idx < messages.len) : (idx += 1) {
            const msg = messages[idx];
            if (std.mem.eql(u8, msg.role, "user")) {
                try out.append(gpa, self.inst_open_id);
                if (msg.content_parts.len > 0) {
                    for (msg.content_parts) |part| {
                        switch (part) {
                            .text => |t| {
                                if (t.len > 0) try self.encodeInto(gpa, t, &out);
                            },
                            .image => {
                                if (img_idx < opts.image_grids.len) {
                                    try self.appendImageGrid(gpa, opts.image_grids[img_idx], &out);
                                    img_idx += 1;
                                } else {
                                    try out.append(gpa, self.image_token_id);
                                }
                            },
                        }
                    }
                } else {
                    try self.encodeInto(gpa, msg.content, &out);
                }
                try out.append(gpa, self.inst_close_id);
            } else if (std.mem.eql(u8, msg.role, "assistant")) {
                if (msg.reasoning_content.len > 0) {
                    try out.append(gpa, self.think_open_id);
                    try self.encodeInto(gpa, msg.reasoning_content, &out);
                    try out.append(gpa, self.think_close_id);
                }
                if (msg.content.len > 0) {
                    try self.encodeInto(gpa, msg.content, &out);
                }
                for (msg.tool_calls) |tc| {
                    try out.append(gpa, self.tool_calls_id);
                    try self.encodeInto(gpa, tc.name, &out);
                    if (tc.id.len > 0) {
                        try out.append(gpa, self.call_id_tok);
                        try self.encodeInto(gpa, tc.id, &out);
                    }
                    try out.append(gpa, self.args_id);
                    const args = if (tc.arguments.len > 0) tc.arguments else "{}";
                    try self.encodeInto(gpa, args, &out);
                }
                try out.append(gpa, self.eos_id);
            } else if (std.mem.eql(u8, msg.role, "tool")) {
                try out.append(gpa, self.tool_results_open_id);
                if (msg.tool_call_id.len > 0) {
                    try out.append(gpa, self.call_id_tok);
                    try self.encodeInto(gpa, msg.tool_call_id, &out);
                }
                try out.append(gpa, self.tool_content_id);
                try self.encodeInto(gpa, msg.content, &out);
                try out.append(gpa, self.tool_results_close_id);
            } else if (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer")) {
                try out.append(gpa, self.sys_open_id);
                try self.encodeInto(gpa, msg.content, &out);
                try out.append(gpa, self.sys_close_id);
            } else {
                return error.InvalidRole;
            }
        }

        _ = opts.add_generation_prompt;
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

/// Zero-allocation incremental UTF-8 decoder buffering incomplete multi-byte
/// sequences split across byte-level Tekken BPE tokens.
pub const Utf8StreamDecoder = struct {
    pending: [4]u8 = @splat(0),
    pending_len: u8 = 0,

    /// Decodes `bytes` together with any buffered trailing prefix into `out`,
    /// guaranteeing `out` receives only valid UTF-8 sequences.
    pub fn push(self: *Utf8StreamDecoder, gpa: Allocator, bytes: []const u8, out: *std.ArrayList(u8)) Allocator.Error!void {
        if (bytes.len == 0) return;

        // Fast path: no buffered tail and `bytes` is pure valid UTF-8.
        if (self.pending_len == 0 and std.unicode.utf8ValidateSlice(bytes)) {
            try out.appendSlice(gpa, bytes);
            return;
        }

        // Stack-fast path for typical token pieces (<= 252 bytes).
        var stack_buf: [256]u8 = undefined;
        var heap_buf: ?[]u8 = null;
        defer if (heap_buf) |hb| gpa.free(hb);

        const total_len: usize = @as(usize, self.pending_len) + bytes.len;
        const combined: []u8 = if (total_len <= stack_buf.len)
            stack_buf[0..total_len]
        else blk: {
            const hb = try gpa.alloc(u8, total_len);
            heap_buf = hb;
            break :blk hb;
        };

        if (self.pending_len > 0) {
            @memcpy(combined[0..self.pending_len], self.pending[0..self.pending_len]);
        }
        @memcpy(combined[self.pending_len..], bytes);
        self.pending_len = 0;

        var pos: usize = 0;
        while (pos < combined.len) {
            const b = combined[pos];
            if (b < 0x80) {
                try out.append(gpa, b);
                pos += 1;
                continue;
            }
            const seq_len: usize = std.unicode.utf8ByteSequenceLength(b) catch {
                try out.appendSlice(gpa, "\u{FFFD}");
                pos += 1;
                continue;
            };
            if (pos + seq_len > combined.len) {
                const rem = combined.len - pos;
                // Only buffer valid continuation prefix bytes; emit replacement if already corrupt.
                var valid_prefix = true;
                for (combined[pos + 1 ..]) |cb| {
                    if ((cb & 0xC0) != 0x80) {
                        valid_prefix = false;
                        break;
                    }
                }
                if (valid_prefix and rem < self.pending.len) {
                    @memcpy(self.pending[0..rem], combined[pos..]);
                    self.pending_len = @intCast(rem);
                    break;
                }
                try out.appendSlice(gpa, "\u{FFFD}");
                pos += 1;
                continue;
            }
            if (std.unicode.utf8ValidateSlice(combined[pos .. pos + seq_len])) {
                try out.appendSlice(gpa, combined[pos .. pos + seq_len]);
                pos += seq_len;
            } else {
                try out.appendSlice(gpa, "\u{FFFD}");
                pos += 1;
            }
        }
    }

    /// Flushes any dangling incomplete UTF-8 sequence at stream end as U+FFFD.
    pub fn flush(self: *Utf8StreamDecoder, gpa: Allocator, out: *std.ArrayList(u8)) Allocator.Error!void {
        if (self.pending_len > 0) {
            self.pending_len = 0;
            try out.appendSlice(gpa, "\u{FFFD}");
        }
    }
};

/// A parsed Tekken v15 tool call (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}`).
pub const ParsedToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,

    /// Releases owned buffers.
    pub fn deinit(self: *ParsedToolCall, gpa: Allocator) void {
        gpa.free(self.id);
        gpa.free(self.name);
        gpa.free(self.arguments);
    }
};

/// Token-ID-driven streaming parser for Mistral v15 (Tekken v15) responses.
///
/// Splits `[THINK]...[/THINK]` into `reasoning` vs `content` channels with
/// UTF-8 boundary buffering and extracts `[TOOL_CALLS]<name>[CALL_ID]<id>[ARGS]<json>`
/// (plus JSON-array fallback `[TOOL_CALLS][{"name":...,"arguments":...}]`) into
/// structured `ParsedToolCall`s.
pub const StreamParser = struct {
    /// Current token stream channel / accumulation state.
    pub const State = enum {
        content,
        thinking,
        tool_name,
        tool_call_id,
        tool_args,
    };

    gpa: Allocator,
    state: State = .content,
    utf8_dec: Utf8StreamDecoder = .{},
    utf8_scratch: std.ArrayList(u8) = .empty,
    tool_name_buf: std.ArrayList(u8) = .empty,
    tool_id_buf: std.ArrayList(u8) = .empty,
    tool_args_buf: std.ArrayList(u8) = .empty,
    call_count: u32 = 0,
    thinking_tokens: u32 = 0,

    /// Initializes a Tekken v15 streaming parser.
    pub fn init(gpa: Allocator) StreamParser {
        return .{ .gpa = gpa };
    }

    /// Releases all internal accumulation buffers.
    pub fn deinit(self: *StreamParser) void {
        self.utf8_scratch.deinit(self.gpa);
        self.tool_name_buf.deinit(self.gpa);
        self.tool_id_buf.deinit(self.gpa);
        self.tool_args_buf.deinit(self.gpa);
    }

    /// Feeds one generated token ID, invoking callbacks immediately for UTF-8
    /// reasoning/content chunks or completed tool calls.
    pub fn feedToken(
        self: *StreamParser,
        tok: *const TekkenTokenizer,
        tid: u32,
        ctx: anytype,
        onReasoning: fn (@TypeOf(ctx), []const u8) anyerror!void,
        onContent: fn (@TypeOf(ctx), []const u8) anyerror!void,
        onToolCall: fn (@TypeOf(ctx), u32, *const ParsedToolCall) anyerror!void,
    ) anyerror!void {
        if (tid == tok.think_open_id) {
            try self.flushText(ctx, onReasoning, onContent);
            self.state = .thinking;
            return;
        }
        if (tid == tok.think_close_id) {
            try self.flushText(ctx, onReasoning, onContent);
            self.state = .content;
            return;
        }
        if (tid == tok.tool_calls_id) {
            try self.flushText(ctx, onReasoning, onContent);
            if (self.isInTool()) {
                try self.emitPendingTools(ctx, onToolCall);
            }
            self.clearToolBuffers();
            self.state = .tool_name;
            return;
        }
        if (tid == tok.call_id_tok and self.state == .tool_name) {
            self.state = .tool_call_id;
            return;
        }
        if (tid == tok.args_id and (self.state == .tool_name or self.state == .tool_call_id)) {
            self.state = .tool_args;
            return;
        }
        if (tid >= tok.vocab_size or tok.is_special[tid]) {
            return;
        }

        const piece_bytes = tok.piece(tid);
        switch (self.state) {
            .thinking => {
                self.thinking_tokens += 1;
                self.utf8_scratch.clearRetainingCapacity();
                try self.utf8_dec.push(self.gpa, piece_bytes, &self.utf8_scratch);
                if (self.utf8_scratch.items.len > 0) {
                    try onReasoning(ctx, self.utf8_scratch.items);
                }
            },
            .content => {
                self.utf8_scratch.clearRetainingCapacity();
                try self.utf8_dec.push(self.gpa, piece_bytes, &self.utf8_scratch);
                if (self.utf8_scratch.items.len > 0) {
                    try onContent(ctx, self.utf8_scratch.items);
                }
            },
            .tool_name => try self.tool_name_buf.appendSlice(self.gpa, piece_bytes),
            .tool_call_id => try self.tool_id_buf.appendSlice(self.gpa, piece_bytes),
            .tool_args => try self.tool_args_buf.appendSlice(self.gpa, piece_bytes),
        }
    }

    /// Flushes any trailing UTF-8 bytes and emits any pending tool call(s) at EOS.
    pub fn finish(
        self: *StreamParser,
        ctx: anytype,
        onReasoning: fn (@TypeOf(ctx), []const u8) anyerror!void,
        onContent: fn (@TypeOf(ctx), []const u8) anyerror!void,
        onToolCall: fn (@TypeOf(ctx), u32, *const ParsedToolCall) anyerror!void,
    ) anyerror!void {
        try self.flushText(ctx, onReasoning, onContent);
        if (self.isInTool()) {
            try self.emitPendingTools(ctx, onToolCall);
            self.clearToolBuffers();
            self.state = .content;
        }
    }

    fn isInTool(self: *const StreamParser) bool {
        return self.state == .tool_name or self.state == .tool_call_id or self.state == .tool_args;
    }

    fn clearToolBuffers(self: *StreamParser) void {
        self.tool_name_buf.clearRetainingCapacity();
        self.tool_id_buf.clearRetainingCapacity();
        self.tool_args_buf.clearRetainingCapacity();
    }

    fn flushText(
        self: *StreamParser,
        ctx: anytype,
        onReasoning: fn (@TypeOf(ctx), []const u8) anyerror!void,
        onContent: fn (@TypeOf(ctx), []const u8) anyerror!void,
    ) anyerror!void {
        self.utf8_scratch.clearRetainingCapacity();
        try self.utf8_dec.flush(self.gpa, &self.utf8_scratch);
        if (self.utf8_scratch.items.len == 0) return;
        switch (self.state) {
            .thinking => try onReasoning(ctx, self.utf8_scratch.items),
            .content => try onContent(ctx, self.utf8_scratch.items),
            .tool_name, .tool_call_id, .tool_args => {},
        }
    }

    fn emitPendingTools(
        self: *StreamParser,
        ctx: anytype,
        onToolCall: fn (@TypeOf(ctx), u32, *const ParsedToolCall) anyerror!void,
    ) anyerror!void {
        const raw_name = std.mem.trim(u8, self.tool_name_buf.items, " \t\r\n");
        const raw_id = std.mem.trim(u8, self.tool_id_buf.items, " \t\r\n");
        const raw_args = std.mem.trim(u8, self.tool_args_buf.items, " \t\r\n");
        if (raw_name.len == 0) return;

        // Fallback: legacy/JSON array format `[TOOL_CALLS][{"name":...,"arguments":...}]` without `[ARGS]`.
        if (self.state == .tool_name and (raw_name[0] == '[' or raw_name[0] == '{')) {
            if (try self.tryEmitJsonTools(raw_name, ctx, onToolCall)) return;
        }

        // Defensive recovery for malformed Tekken outputs when the model omits `[ARGS]`
        // (`[TOOL_CALLS]eval{"code":"..."}`) or emits `?` instead of `[CALL_ID]`
        // (`[TOOL_CALLS]eval?call_1[ARGS]{...}`).
        var eff_name = raw_name;
        var eff_id = raw_id;
        var eff_args = raw_args;
        if (eff_args.len == 0) {
            if (std.mem.findScalar(u8, eff_name, '{')) |brace_idx| {
                const candidate_name = std.mem.trim(u8, eff_name[0..brace_idx], " \t\r\n");
                if (candidate_name.len > 0) {
                    eff_args = std.mem.trim(u8, eff_name[brace_idx..], " \t\r\n");
                    eff_name = candidate_name;
                }
            }
        }
        if (eff_id.len == 0) {
            if (std.mem.findScalar(u8, eff_name, '?')) |q_idx| {
                const candidate_name = std.mem.trim(u8, eff_name[0..q_idx], " \t\r\n");
                if (candidate_name.len > 0) {
                    eff_id = std.mem.trim(u8, eff_name[q_idx + 1 ..], " \t\r\n");
                    eff_name = candidate_name;
                }
            }
        }

        // Native Mistral v11-v15 format: `[TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json>`.
        const id_owned: []u8 = if (eff_id.len > 0)
            try self.gpa.dupe(u8, eff_id)
        else blk: {
            var id_buf: [32]u8 = undefined;
            const s = std.mem.print(&id_buf, "call_{d}", .{self.call_count + 1}) catch "call_0";
            break :blk try self.gpa.dupe(u8, s);
        };
        defer self.gpa.free(id_owned);

        const name_owned = try self.gpa.dupe(u8, eff_name);
        defer self.gpa.free(name_owned);

        const args_owned = try normalizeArgsJson(self.gpa, eff_args);
        defer self.gpa.free(args_owned);

        const call: ParsedToolCall = .{
            .id = id_owned,
            .name = name_owned,
            .arguments = args_owned,
        };

        const idx = self.call_count;
        self.call_count += 1;
        try onToolCall(ctx, idx, &call);
    }

    fn tryEmitJsonTools(
        self: *StreamParser,
        raw: []const u8,
        ctx: anytype,
        onToolCall: fn (@TypeOf(ctx), u32, *const ParsedToolCall) anyerror!void,
    ) anyerror!bool {
        const parsed = std.json.parseFromSlice(std.json.Value, self.gpa, raw, .{}) catch return false;
        defer parsed.deinit();
        switch (parsed.value) {
            .array => |arr| {
                var emitted = false;
                for (arr.items) |item| {
                    if (try self.emitOneJsonToolObject(item, ctx, onToolCall)) emitted = true;
                }
                return emitted;
            },
            .object => return self.emitOneJsonToolObject(parsed.value, ctx, onToolCall),
            else => return false,
        }
    }

    fn emitOneJsonToolObject(
        self: *StreamParser,
        val: std.json.Value,
        ctx: anytype,
        onToolCall: fn (@TypeOf(ctx), u32, *const ParsedToolCall) anyerror!void,
    ) anyerror!bool {
        if (val != .object) return false;
        const obj = val.object;
        const name_v = obj.get("name") orelse return false;
        if (name_v != .string or name_v.string.len == 0) return false;

        const id_owned: []u8 = if (obj.get("id")) |iv| (if (iv == .string and iv.string.len > 0)
            try self.gpa.dupe(u8, iv.string)
        else blk: {
            var id_buf: [32]u8 = undefined;
            const s = std.mem.print(&id_buf, "call_{d}", .{self.call_count + 1}) catch "call_0";
            break :blk try self.gpa.dupe(u8, s);
        }) else blk: {
            var id_buf: [32]u8 = undefined;
            const s = std.mem.print(&id_buf, "call_{d}", .{self.call_count + 1}) catch "call_0";
            break :blk try self.gpa.dupe(u8, s);
        };
        defer self.gpa.free(id_owned);

        const name_owned = try self.gpa.dupe(u8, name_v.string);
        defer self.gpa.free(name_owned);

        const args_owned: []u8 = if (obj.get("arguments")) |av| switch (av) {
            .object => try std.json.Stringify.valueAlloc(self.gpa, av, .{}),
            .string => |s| try normalizeArgsJson(self.gpa, s),
            else => try self.gpa.dupe(u8, "{}"),
        } else try self.gpa.dupe(u8, "{}");
        defer self.gpa.free(args_owned);

        const call: ParsedToolCall = .{
            .id = id_owned,
            .name = name_owned,
            .arguments = args_owned,
        };

        const idx = self.call_count;
        self.call_count += 1;
        try onToolCall(ctx, idx, &call);
        return true;
    }
};

fn normalizeArgsJson(gpa: Allocator, raw: []const u8) Allocator.Error![]u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return gpa.dupe(u8, "{}");
    if (std.unicode.utf8ValidateSlice(trimmed)) return gpa.dupe(u8, trimmed);
    return gpa.dupe(u8, "{}");
}

test "TekkenTokenizer parses minimal JSON and round-trips BPE" {
    const gpa = std.testing.allocator;
    const sample =
        \\{
        \\  "config": { "default_num_special_tokens": 40, "default_vocab_size": 50 },
        \\  "special_tokens": [
        \\    { "rank": 1, "token_str": "<s>", "is_control": true },
        \\    { "rank": 2, "token_str": "</s>", "is_control": true },
        \\    { "rank": 3, "token_str": "[INST]", "is_control": true },
        \\    { "rank": 4, "token_str": "[/INST]", "is_control": true },
        \\    { "rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true },
        \\    { "rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true },
        \\    { "rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true },
        \\    { "rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true },
        \\    { "rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true },
        \\    { "rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true },
        \\    { "rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true },
        \\    { "rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": true },
        \\    { "rank": 32, "token_str": "[ARGS]", "is_control": true },
        \\    { "rank": 33, "token_str": "[CALL_ID]", "is_control": true },
        \\    { "rank": 34, "token_str": "[THINK]", "is_control": false },
        \\    { "rank": 35, "token_str": "[/THINK]", "is_control": false },
        \\    { "rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true },
        \\    { "rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true }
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
    try std.testing.expectEqualSlices(u32, &.{ 1, 43, 42, 43 }, ids);

    const dec = try tok.decode(gpa, ids, true);
    defer gpa.free(dec);
    try std.testing.expectEqualStrings("hi hi", dec);
}

test "Tekken v15 encodeChatMessages formats multi-turn, reasoning_effort, and tools" {
    const gpa = std.testing.allocator;
    // Build a tiny synthetic Tekken v15 vocab containing all 128 ASCII bytes so any text encodes cleanly.
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(gpa);
    try json_buf.appendSlice(gpa,
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":200},
        \\"special_tokens":[
        \\  {"rank":1,"token_str":"<s>","is_control":true},
        \\  {"rank":2,"token_str":"</s>","is_control":true},
        \\  {"rank":3,"token_str":"[INST]","is_control":true},
        \\  {"rank":4,"token_str":"[/INST]","is_control":true},
        \\  {"rank":5,"token_str":"[AVAILABLE_TOOLS]","is_control":true},
        \\  {"rank":6,"token_str":"[/AVAILABLE_TOOLS]","is_control":true},
        \\  {"rank":7,"token_str":"[TOOL_RESULTS]","is_control":true},
        \\  {"rank":8,"token_str":"[/TOOL_RESULTS]","is_control":true},
        \\  {"rank":9,"token_str":"[TOOL_CALLS]","is_control":true},
        \\  {"rank":17,"token_str":"[SYSTEM_PROMPT]","is_control":true},
        \\  {"rank":18,"token_str":"[/SYSTEM_PROMPT]","is_control":true},
        \\  {"rank":19,"token_str":"[TOOL_CONTENT]","is_control":true},
        \\  {"rank":32,"token_str":"[ARGS]","is_control":true},
        \\  {"rank":33,"token_str":"[CALL_ID]","is_control":true},
        \\  {"rank":34,"token_str":"[THINK]","is_control":false},
        \\  {"rank":35,"token_str":"[/THINK]","is_control":false},
        \\  {"rank":36,"token_str":"[MODEL_SETTINGS]","is_control":true},
        \\  {"rank":37,"token_str":"[/MODEL_SETTINGS]","is_control":true}
        \\],"vocab":[
    );
    const enc = std.base64.standard.Encoder;
    for (0..128) |b| {
        if (b > 0) try json_buf.append(gpa, ',');
        var b64: [4]u8 = undefined;
        const src = [_]u8{@intCast(b)};
        const s = enc.encode(&b64, &src);
        try json_buf.print(gpa, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, s });
    }
    try json_buf.appendSlice(gpa, "]}");

    var tok = try TekkenTokenizer.parseSlice(gpa, json_buf.items);
    defer tok.deinit();

    const msgs = [_]ChatMessage{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Weather in Paris?" },
        .{
            .role = "assistant",
            .reasoning_content = "call tool",
            .tool_calls = &.{.{ .id = "abc123", .name = "get_weather", .arguments = "{\"city\":\"Paris\"}" }},
        },
        .{ .role = "tool", .tool_call_id = "abc123", .content = "18C sunny" },
        .{ .role = "assistant", .content = "18C and sunny." },
        .{ .role = "user", .content = "Thanks!" },
    };
    const ids = try tok.encodeChatMessages(gpa, &msgs, .{
        .reasoning_effort = .xhigh,
        .tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}]",
    });
    defer gpa.free(ids);

    // Decode WITH special tokens so we can verify the exact wire structure.
    const wire = try tok.decode(gpa, ids, false);
    defer gpa.free(wire);
    try std.testing.expectEqualStrings(
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"max\"}[/MODEL_SETTINGS]" ++
            "[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]" ++
            "[AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}][/AVAILABLE_TOOLS]" ++
            "[INST]Weather in Paris?[/INST]" ++
            "[THINK]call tool[/THINK][TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{\"city\":\"Paris\"}</s>" ++
            "[TOOL_RESULTS][CALL_ID]abc123[TOOL_CONTENT]18C sunny[/TOOL_RESULTS]" ++
            "18C and sunny.</s>" ++
            "[INST]Thanks![/INST]",
        wire,
    );
}

test "Tekken StreamParser splits [THINK], [TOOL_CALLS] native/JSON, and multi-byte UTF-8" {
    const gpa = std.testing.allocator;
    // Build synthetic vocab with raw byte tokens for all 256 byte values (tests split multi-byte UTF-8!).
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(gpa);
    try json_buf.appendSlice(gpa,
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":300},
        \\"special_tokens":[
        \\  {"rank":1,"token_str":"<s>","is_control":true},
        \\  {"rank":2,"token_str":"</s>","is_control":true},
        \\  {"rank":9,"token_str":"[TOOL_CALLS]","is_control":true},
        \\  {"rank":32,"token_str":"[ARGS]","is_control":true},
        \\  {"rank":33,"token_str":"[CALL_ID]","is_control":true},
        \\  {"rank":34,"token_str":"[THINK]","is_control":false},
        \\  {"rank":35,"token_str":"[/THINK]","is_control":false}
        \\],"vocab":[
    );
    const enc = std.base64.standard.Encoder;
    for (0..256) |b| {
        if (b > 0) try json_buf.append(gpa, ',');
        var b64: [4]u8 = undefined;
        const src = [_]u8{@intCast(b)};
        const s = enc.encode(&b64, &src);
        try json_buf.print(gpa, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, s });
    }
    try json_buf.appendSlice(gpa, "]}");

    var tok = try TekkenTokenizer.parseSlice(gpa, json_buf.items);
    defer tok.deinit();

    const Sink = struct {
        gpa: Allocator,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,
        calls: std.ArrayList(ParsedToolCall) = .empty,

        fn deinit(self: *@This()) void {
            self.reasoning.deinit(self.gpa);
            self.content.deinit(self.gpa);
            for (self.calls.items) |*c| c.deinit(self.gpa);
            self.calls.deinit(self.gpa);
        }

        fn onR(self: *@This(), s: []const u8) anyerror!void {
            try std.testing.expect(std.unicode.utf8ValidateSlice(s));
            try self.reasoning.appendSlice(self.gpa, s);
        }
        fn onC(self: *@This(), s: []const u8) anyerror!void {
            try std.testing.expect(std.unicode.utf8ValidateSlice(s));
            try self.content.appendSlice(self.gpa, s);
        }
        fn onT(self: *@This(), _: u32, call: *const ParsedToolCall) anyerror!void {
            const id_d = try self.gpa.dupe(u8, call.id);
            errdefer self.gpa.free(id_d);
            const nm_d = try self.gpa.dupe(u8, call.name);
            errdefer self.gpa.free(nm_d);
            const ar_d = try self.gpa.dupe(u8, call.arguments);
            errdefer self.gpa.free(ar_d);
            try self.calls.append(self.gpa, .{ .id = id_d, .name = nm_d, .arguments = ar_d });
        }
    };

    // Case 1: [THINK]café[/THINK]résumé[TOOL_CALLS]ls[CALL_ID]c1[ARGS]{"p":"."}[TOOL_CALLS]pwd[ARGS]{}
    var seq: std.ArrayList(u32) = .empty;
    defer seq.deinit(gpa);
    try seq.append(gpa, tok.think_open_id);
    for ("caf\xc3\xa9") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.think_close_id);
    for ("r\xc3\xa9sum\xc3\xa9") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.tool_calls_id);
    for ("ls") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.call_id_tok);
    for ("c1") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.args_id);
    for ("{\"p\":\".\"}") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.tool_calls_id);
    for ("pwd") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.args_id);
    for ("{}") |b| try seq.append(gpa, tok.num_special + b);

    var sink: Sink = .{ .gpa = gpa };
    defer sink.deinit();
    var sp = StreamParser.init(gpa);
    defer sp.deinit();
    for (seq.items) |tid| {
        try sp.feedToken(&tok, tid, &sink, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp.finish(&sink, Sink.onR, Sink.onC, Sink.onT);

    try std.testing.expectEqualStrings("café", sink.reasoning.items);
    try std.testing.expectEqualStrings("résumé", sink.content.items);
    try std.testing.expectEqual(@as(usize, 2), sink.calls.items.len);
    try std.testing.expectEqualStrings("c1", sink.calls.items[0].id);
    try std.testing.expectEqualStrings("ls", sink.calls.items[0].name);
    try std.testing.expectEqualStrings("{\"p\":\".\"}", sink.calls.items[0].arguments);
    try std.testing.expectEqualStrings("call_2", sink.calls.items[1].id);
    try std.testing.expectEqualStrings("pwd", sink.calls.items[1].name);
    try std.testing.expectEqualStrings("{}", sink.calls.items[1].arguments);

    // Case 2: JSON-array fallback `[TOOL_CALLS][{"name":"ping","arguments":{"host":"127.0.0.1"}}]`
    var sink2: Sink = .{ .gpa = gpa };
    defer sink2.deinit();
    var sp2 = StreamParser.init(gpa);
    defer sp2.deinit();
    try sp2.feedToken(&tok, tok.tool_calls_id, &sink2, Sink.onR, Sink.onC, Sink.onT);
    for ("{\"name\":\"ping\",\"arguments\":{\"host\":\"127.0.0.1\"}}") |b| {
        try sp2.feedToken(&tok, tok.num_special + b, &sink2, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp2.finish(&sink2, Sink.onR, Sink.onC, Sink.onT);
    try std.testing.expectEqual(@as(usize, 1), sink2.calls.items.len);
    try std.testing.expectEqualStrings("ping", sink2.calls.items[0].name);
    try std.testing.expectEqualStrings("{\"host\":\"127.0.0.1\"}", sink2.calls.items[0].arguments);

    // Case 3: Malformed Tekken outputs recovered defensively:
    //   (a) Missing [ARGS]: `[TOOL_CALLS]eval{"code":"(+ 10 20)"}`
    //   (b) `?` instead of [CALL_ID]: `[TOOL_CALLS]eval?call_1[ARGS]{"code":"(+ 1 2)"}`
    //   (c) Both missing [CALL_ID] and [ARGS]: `[TOOL_CALLS]eval?call_2{"code":"*1"}`
    var sink3: Sink = .{ .gpa = gpa };
    defer sink3.deinit();
    var sp3 = StreamParser.init(gpa);
    defer sp3.deinit();

    try sp3.feedToken(&tok, tok.tool_calls_id, &sink3, Sink.onR, Sink.onC, Sink.onT);
    for ("eval{\"code\":\"(+ 10 20)\"}") |b| {
        try sp3.feedToken(&tok, tok.num_special + b, &sink3, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp3.feedToken(&tok, tok.tool_calls_id, &sink3, Sink.onR, Sink.onC, Sink.onT);
    for ("eval?call_1") |b| {
        try sp3.feedToken(&tok, tok.num_special + b, &sink3, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp3.feedToken(&tok, tok.args_id, &sink3, Sink.onR, Sink.onC, Sink.onT);
    for ("{\"code\":\"(+ 1 2)\"}") |b| {
        try sp3.feedToken(&tok, tok.num_special + b, &sink3, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp3.feedToken(&tok, tok.tool_calls_id, &sink3, Sink.onR, Sink.onC, Sink.onT);
    for ("eval?call_2{\"code\":\"*1\"}") |b| {
        try sp3.feedToken(&tok, tok.num_special + b, &sink3, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp3.finish(&sink3, Sink.onR, Sink.onC, Sink.onT);

    try std.testing.expectEqual(@as(usize, 3), sink3.calls.items.len);
    try std.testing.expectEqualStrings("eval", sink3.calls.items[0].name);
    try std.testing.expectEqualStrings("call_1", sink3.calls.items[0].id);
    try std.testing.expectEqualStrings("{\"code\":\"(+ 10 20)\"}", sink3.calls.items[0].arguments);
    try std.testing.expectEqualStrings("eval", sink3.calls.items[1].name);
    try std.testing.expectEqualStrings("call_1", sink3.calls.items[1].id);
    try std.testing.expectEqualStrings("{\"code\":\"(+ 1 2)\"}", sink3.calls.items[1].arguments);
    try std.testing.expectEqualStrings("eval", sink3.calls.items[2].name);
    try std.testing.expectEqualStrings("call_2", sink3.calls.items[2].id);
    try std.testing.expectEqualStrings("{\"code\":\"*1\"}", sink3.calls.items[2].arguments);

    // Case 4: Failing onToolCall callback (e.g., SSE client disconnect / BrokenPipe) must NOT double-free!
    const FailSink = struct {
        attempts: u32 = 0,
        fn onR(_: *@This(), _: []const u8) anyerror!void {
            // Ignored during tool-call disconnect test.
        }
        fn onC(_: *@This(), _: []const u8) anyerror!void {
            // Ignored during tool-call disconnect test.
        }
        fn onT(self: *@This(), _: u32, _: *const ParsedToolCall) anyerror!void {
            self.attempts += 1;
            return error.BrokenPipe;
        }
    };
    var fail_sink: FailSink = .{};
    var sp4 = StreamParser.init(gpa);
    defer sp4.deinit();
    try sp4.feedToken(&tok, tok.tool_calls_id, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    for ("eval") |b| try sp4.feedToken(&tok, tok.num_special + b, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    try sp4.feedToken(&tok, tok.args_id, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    for ("{\"code\":\"1\"}") |b| try sp4.feedToken(&tok, tok.num_special + b, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    try std.testing.expectError(error.BrokenPipe, sp4.finish(&fail_sink, FailSink.onR, FailSink.onC, FailSink.onT));

    var sp5 = StreamParser.init(gpa);
    defer sp5.deinit();
    try sp5.feedToken(&tok, tok.tool_calls_id, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    for ("{\"name\":\"eval\",\"arguments\":{\"code\":\"1\"}}") |b| {
        try sp5.feedToken(&tok, tok.num_special + b, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    }
    try std.testing.expectError(error.BrokenPipe, sp5.finish(&fail_sink, FailSink.onR, FailSink.onC, FailSink.onT));
}

test "TekkenTokenizer encodeChatMultimodal and expandImagePlaceholders emit exact Pixtral 2D grid" {
    const gpa = std.testing.allocator;
    const sample =
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":50},
        \\"special_tokens":[
        \\  {"rank":1,"token_str":"<s>","is_control":true},
        \\  {"rank":2,"token_str":"</s>","is_control":true},
        \\  {"rank":3,"token_str":"[INST]","is_control":true},
        \\  {"rank":4,"token_str":"[/INST]","is_control":true},
        \\  {"rank":10,"token_str":"[IMG]","is_control":true},
        \\  {"rank":12,"token_str":"[IMG_BREAK]","is_control":true},
        \\  {"rank":13,"token_str":"[IMG_END]","is_control":true},
        \\  {"rank":36,"token_str":"[MODEL_SETTINGS]","is_control":true},
        \\  {"rank":37,"token_str":"[/MODEL_SETTINGS]","is_control":true}
        \\],"vocab":[
        \\  {"rank":0,"token_bytes":"aA=="},
        \\  {"rank":1,"token_bytes":"aQ=="},
        \\  {"rank":2,"token_bytes":"aGk="}
        \\]}
    ;
    var tok = try TekkenTokenizer.parseSlice(gpa, sample);
    defer tok.deinit();

    const parts = [_]ContentPart{
        .image,
        .{ .text = "hi" },
    };
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content_parts = &parts },
    };
    const grids = [_]ImageGrid{.{ .nx = 3, .ny = 2 }};

    // 1. Direct grid expansion via encodeChatMultimodal.
    const direct = try tok.encodeChatMultimodal(gpa, &msgs, .{
        .reasoning_effort = .off,
        .image_grids = &grids,
    });
    defer gpa.free(direct);

    // 2. Placeholder mode followed by expandImagePlaceholders (serve path).
    const ph = try tok.encodeChatMessages(gpa, &msgs, .{
        .reasoning_effort = .off,
    });
    defer gpa.free(ph);
    const expanded = try tok.expandImagePlaceholders(gpa, ph, &grids);
    defer gpa.free(expanded);

    try std.testing.expectEqualSlices(u32, direct, expanded);

    // Verify exact 2x3 Pixtral layout inside [INST] ... [/INST]:
    // [IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END]
    const inst_pos = std.mem.findScalar(u32, direct, tok.inst_open_id).?;
    const expected_grid = [_]u32{ 10, 10, 10, 12, 10, 10, 10, 13 };
    try std.testing.expectEqualSlices(u32, &expected_grid, direct[inst_pos + 1 ..][0..expected_grid.len]);
}
