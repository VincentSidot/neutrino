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
const utf8 = @import("utf8.zig");
const tool_call_id = @import("tool_call_id.zig");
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
    ImageCountMismatch,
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
    /// Tekken format version parsed from `config.version` (e.g. `11`, `13`, `15`; defaults to `15`).
    version: u16 = 15,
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
        const version: u16 = if (cfg_v.object.get("version")) |vv|
            (if (vv == .string) parseTekkenVersion(vv.string) else 15)
        else
            15;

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
            .version = version,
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

    /// True for Tekken v13+ (`v13`, `v15`, ...) where tool calls & tool results omit
    /// `[CALL_ID]`, id strings, and `[TOOL_CONTENT]` (matching `mistral-common` `InstructTokenizerV13`/`V15`, `#211`).
    pub fn usesV13ToolFormat(self: *const TekkenTokenizer) bool {
        return self.version >= 13;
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
    /// Returns `error.ImageCountMismatch` if the placeholder count differs from `grids.len` (`#194`).
    pub fn expandImagePlaceholders(
        self: *const TekkenTokenizer,
        gpa: Allocator,
        prompt_ids: []const u32,
        grids: []const ImageGrid,
    ) (Allocator.Error || error{ImageCountMismatch})![]u32 {
        var placeholders: usize = 0;
        for (prompt_ids) |tid| {
            if (tid == self.image_token_id) placeholders += 1;
        }
        if (placeholders != grids.len) return error.ImageCountMismatch;

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        var extra: usize = 0;
        for (grids) |g| extra += @as(usize, g.ny) * (@as(usize, g.nx) + 1);
        try out.ensureTotalCapacity(gpa, prompt_ids.len + extra);
        var img_idx: usize = 0;
        for (prompt_ids) |tid| {
            if (tid == self.image_token_id) {
                try self.appendImageGrid(gpa, grids[img_idx], &out);
                img_idx += 1;
            } else {
                try out.append(gpa, tid);
            }
        }
        return out.toOwnedSlice(gpa);
    }

    fn appendContentParts(
        self: *const TekkenTokenizer,
        gpa: Allocator,
        msg: ChatMessage,
        grids: []const ImageGrid,
        img_idx: *usize,
        out: *std.ArrayList(u32),
    ) (Allocator.Error || error{ImageCountMismatch})!void {
        if (msg.content_parts.len > 0) {
            for (msg.content_parts) |part| {
                switch (part) {
                    .text => |t| {
                        if (t.len > 0) try self.encodeInto(gpa, t, out);
                    },
                    .image => {
                        if (grids.len > 0) {
                            if (img_idx.* >= grids.len) return error.ImageCountMismatch;
                            try self.appendImageGrid(gpa, grids[img_idx.*], out);
                            img_idx.* += 1;
                        } else {
                            try out.append(gpa, self.image_token_id);
                        }
                    },
                }
            }
        } else if (msg.content.len > 0) {
            try self.encodeInto(gpa, msg.content, out);
        }
    }

    /// Encodes a single-turn multimodal user instruction with one or more Pixtral
    /// images followed by text in Mistral v15 format (`<s>[MODEL_SETTINGS]...[INST]<images><prompt>[/INST]`).
    pub fn encodeChatMultimodal(
        self: *const TekkenTokenizer,
        gpa: Allocator,
        messages: []const ChatMessage,
        opts: ChatOptions,
    ) (Allocator.Error || error{ InvalidRole, ImageCountMismatch })![]u32 {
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
    ) (Allocator.Error || error{ InvalidRole, ImageCountMismatch })![]u32 {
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
        var img_idx: usize = 0;
        var has_leading_sys = false;
        while (idx < messages.len and (std.mem.eql(u8, messages[idx].role, "system") or std.mem.eql(u8, messages[idx].role, "developer"))) : (idx += 1) {
            if (messages[idx].content.len == 0 and messages[idx].content_parts.len == 0) continue;
            if (!has_leading_sys) {
                try out.append(gpa, self.sys_open_id);
                has_leading_sys = true;
            } else {
                try self.encodeInto(gpa, "\n\n", &out);
            }
            try self.appendContentParts(gpa, messages[idx], opts.image_grids, &img_idx, &out);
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
        const v13_tools = self.usesV13ToolFormat();
        var last_assistant_calls: []const ChatToolCall = &.{};
        while (idx < messages.len) {
            const msg = messages[idx];
            if (std.mem.eql(u8, msg.role, "user")) {
                last_assistant_calls = &.{};
                try out.append(gpa, self.inst_open_id);
                try self.appendContentParts(gpa, msg, opts.image_grids, &img_idx, &out);
                try out.append(gpa, self.inst_close_id);
                idx += 1;
            } else if (std.mem.eql(u8, msg.role, "assistant")) {
                last_assistant_calls = msg.tool_calls;
                if (msg.reasoning_content.len > 0) {
                    try out.append(gpa, self.think_open_id);
                    try self.encodeInto(gpa, msg.reasoning_content, &out);
                    try out.append(gpa, self.think_close_id);
                }
                if (msg.content.len > 0 or msg.content_parts.len > 0) {
                    try self.appendContentParts(gpa, msg, opts.image_grids, &img_idx, &out);
                }
                for (msg.tool_calls) |tc| {
                    try out.append(gpa, self.tool_calls_id);
                    try self.encodeInto(gpa, tc.name, &out);
                    if (!v13_tools and tc.id.len > 0) {
                        try out.append(gpa, self.call_id_tok);
                        try self.encodeInto(gpa, tc.id, &out);
                    }
                    try out.append(gpa, self.args_id);
                    const args = if (tc.arguments.len > 0) tc.arguments else "{}";
                    try self.encodeInto(gpa, args, &out);
                }
                try out.append(gpa, self.eos_id);
                idx += 1;
            } else if (std.mem.eql(u8, msg.role, "tool")) {
                // Collect contiguous `role == "tool"` run and align results to the order
                // of the preceding assistant's `tool_calls` (required for v13+ where IDs
                // are not written into the prompt, `#211`).
                const run_start = idx;
                while (idx < messages.len and std.mem.eql(u8, messages[idx].role, "tool")) : (idx += 1) {}
                const run = messages[run_start..idx];
                try self.appendToolResultsRun(gpa, run, last_assistant_calls, v13_tools, opts.image_grids, &img_idx, &out);
                last_assistant_calls = &.{};
            } else if (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer")) {
                try out.append(gpa, self.sys_open_id);
                try self.appendContentParts(gpa, msg, opts.image_grids, &img_idx, &out);
                try out.append(gpa, self.sys_close_id);
                idx += 1;
            } else {
                return error.InvalidRole;
            }
        }
        if (opts.image_grids.len > 0 and img_idx != opts.image_grids.len) {
            return error.ImageCountMismatch;
        }

        _ = opts.add_generation_prompt;
        return out.toOwnedSlice(gpa);
    }

    fn appendToolResultsRun(
        self: *const TekkenTokenizer,
        gpa: Allocator,
        run: []const ChatMessage,
        calls: []const ChatToolCall,
        v13_tools: bool,
        grids: []const ImageGrid,
        img_idx: *usize,
        out: *std.ArrayList(u32),
    ) (Allocator.Error || error{ImageCountMismatch})!void {
        const n = run.len;
        if (n == 0) return;

        var stack_order: [64]usize = undefined;
        var stack_used: [64]bool = undefined;
        var stack_img_off: [64]usize = undefined;
        var heap_order: ?[]usize = null;
        defer if (heap_order) |h| gpa.free(h);
        var heap_used: ?[]bool = null;
        defer if (heap_used) |h| gpa.free(h);
        var heap_img_off: ?[]usize = null;
        defer if (heap_img_off) |h| gpa.free(h);

        const order: []usize = if (n <= stack_order.len) stack_order[0..n] else blk: {
            heap_order = try gpa.alloc(usize, n);
            break :blk heap_order.?;
        };
        const used: []bool = if (n <= stack_used.len) stack_used[0..n] else blk: {
            heap_used = try gpa.alloc(bool, n);
            break :blk heap_used.?;
        };
        const img_offs: []usize = if (n <= stack_img_off.len) stack_img_off[0..n] else blk: {
            heap_img_off = try gpa.alloc(usize, n);
            break :blk heap_img_off.?;
        };

        // Precompute each tool message's starting offset inside `grids` so reordering
        // preserves exact image grid alignment when multimodal grids are provided.
        var total_imgs: usize = 0;
        for (run, 0..) |tmsg, k| {
            img_offs[k] = img_idx.* + total_imgs;
            for (tmsg.content_parts) |part| {
                if (part == .image) total_imgs += 1;
            }
        }

        @memset(used, false);
        var out_len: usize = 0;
        if (calls.len > 1 and n > 1) {
            for (calls) |tc| {
                if (tc.id.len == 0) continue;
                for (run, 0..) |tmsg, k| {
                    if (!used[k] and std.mem.eql(u8, tmsg.tool_call_id, tc.id)) {
                        order[out_len] = k;
                        used[k] = true;
                        out_len += 1;
                        break;
                    }
                }
            }
        }
        for (0..n) |k| {
            if (!used[k]) {
                order[out_len] = k;
                out_len += 1;
            }
        }

        for (order) |k| {
            const tmsg = run[k];
            var local_img_idx = img_offs[k];
            try out.append(gpa, self.tool_results_open_id);
            if (!v13_tools) {
                if (tmsg.tool_call_id.len > 0) {
                    try out.append(gpa, self.call_id_tok);
                    try self.encodeInto(gpa, tmsg.tool_call_id, out);
                }
                try out.append(gpa, self.tool_content_id);
            }
            try self.appendContentParts(gpa, tmsg, grids, &local_img_idx, out);
            try out.append(gpa, self.tool_results_close_id);
        }
        if (grids.len > 0) img_idx.* += total_imgs;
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

const CpClass = enum {
    upper,
    lower,
    other_letter, // \p{Lo}, \p{Lm}, \p{M}: matches both upper-like and lower-like runs
    digit,
    newline,
    space, // whitespace other than \r / \n
    other, // punctuation & symbols
};

const DecodedCp = struct {
    cp: u21,
    len: u3,
    class: CpClass,
};

fn classifyCp(cp: u21) CpClass {
    if (cp < 0x80) {
        return switch (@as(u8, @intCast(cp))) {
            'A'...'Z' => .upper,
            'a'...'z' => .lower,
            '0'...'9' => .digit,
            '\r', '\n' => .newline,
            ' ', '\t', 0x0B, 0x0C => .space,
            else => .other,
        };
    }
    // Common Unicode whitespace
    if (cp == 0x00A0 or (cp >= 0x2000 and cp <= 0x200A) or cp == 0x202F or cp == 0x205F or cp == 0x3000) {
        return .space;
    }
    if (cp == 0x0085 or cp == 0x2028 or cp == 0x2029) return .newline;
    // Latin-1 Supplement punctuation/symbols vs letters
    if (cp < 0x00C0) return .other;
    if (cp <= 0x00FF) {
        if (cp == 0x00D7 or cp == 0x00F7) return .other; // ×, ÷
        if (cp <= 0x00DE) return .upper;
        return .lower;
    }
    // General punctuation, math, arrows, box drawing, dingbats, emojis -> punctuation/symbols
    if ((cp >= 0x2000 and cp <= 0x2BFF) or (cp >= 0x3001 and cp <= 0x303F) or cp >= 0x1F000) {
        return .other;
    }
    // Remaining non-ASCII scripts (Latin Extended, Greek, Cyrillic, CJK, combining marks)
    return .other_letter;
}

fn decodeCpAt(s: []const u8, pos: usize) DecodedCp {
    const b0 = s[pos];
    if (b0 < 0x80) {
        return .{ .cp = b0, .len = 1, .class = classifyCp(b0) };
    }
    const seq_len: usize = std.unicode.utf8ByteSequenceLength(b0) catch {
        return .{ .cp = 0xFFFD, .len = 1, .class = .other };
    };
    if (pos + seq_len > s.len) {
        return .{ .cp = 0xFFFD, .len = 1, .class = .other };
    }
    const cp: u21 = switch (seq_len) {
        2 => std.unicode.utf8Decode2(s[pos..][0..2].*) catch return .{ .cp = 0xFFFD, .len = 1, .class = .other },
        3 => std.unicode.utf8Decode3(s[pos..][0..3].*) catch return .{ .cp = 0xFFFD, .len = 1, .class = .other },
        4 => std.unicode.utf8Decode4(s[pos..][0..4].*) catch return .{ .cp = 0xFFFD, .len = 1, .class = .other },
        else => return .{ .cp = 0xFFFD, .len = 1, .class = .other },
    };
    return .{ .cp = cp, .len = @intCast(seq_len), .class = classifyCp(cp) };
}

fn isLetterClass(c: CpClass) bool {
    return c == .upper or c == .lower or c == .other_letter;
}

fn isUpperLike(c: CpClass) bool {
    return c == .upper or c == .other_letter;
}

fn isLowerLike(c: CpClass) bool {
    return c == .lower or c == .other_letter;
}

fn isWhitespaceClass(c: CpClass) bool {
    return c == .space or c == .newline;
}

fn isWordPrefixClass(c: CpClass) bool {
    return c != .newline and !isLetterClass(c) and c != .digit;
}

/// Exact Tekken v15 pre-tokenizer matching `tekken.json`'s `config.pattern`:
///   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
/// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
/// | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
/// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
/// | \s*[\r\n]+ | \s+(?!\S) | \s+
///
/// Faithfully merges ` ?<punct>` (e.g. `" ="`, `" ("`, `" -"`, `" '"`) into single
/// chunks so code and tool results never emit spurious standalone space tokens.
pub fn nextChunkEnd(s: []const u8, start: usize) usize {
    const n = s.len;
    const d0 = decodeCpAt(s, start);

    // Branches 1 & 2: optional non-[\r\n\p{L}\p{N}] prefix + letter word.
    {
        const body_start: usize = if (isWordPrefixClass(d0.class)) start + d0.len else start;
        if (body_start < n) {
            const first = decodeCpAt(s, body_start);
            if (isLetterClass(first.class)) {
                // Branch 1: [\p{Lu}\p{Lo}\p{M}]*[\p{Ll}\p{Lo}\p{M}]+
                var i = body_start;
                while (i < n) {
                    const d = decodeCpAt(s, i);
                    if (!isUpperLike(d.class)) break;
                    i += d.len;
                }
                const after_upper = i;
                while (i < n) {
                    const d = decodeCpAt(s, i);
                    if (!isLowerLike(d.class)) break;
                    i += d.len;
                }
                if (i > after_upper) return i;
                // If upper_like consumed `other_letter`s (e.g. CJK) that also satisfy lower_like:
                if (after_upper > body_start) {
                    // Check if at least the last char in upper_like was `other_letter` (Branch 1)
                    // or pure upper (Branch 2): both return `after_upper`!
                    return after_upper;
                }
            }
        }
    }

    // Branches 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
    if (d0.class == .digit) {
        var i = start;
        var count: usize = 0;
        while (i < n) {
            const d = decodeCpAt(s, i);
            if (d.class != .digit) break;
            i += d.len;
            count += 1;
        }
        const take: usize = if (count % 3 == 0) 3 else count % 3;
        var end = start;
        for (0..take) |_| {
            end += decodeCpAt(s, end).len;
        }
        return end;
    }

    // Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        const punct_start: usize = if (d0.cp == ' ') start + 1 else start;
        if (punct_start < n) {
            const p0 = decodeCpAt(s, punct_start);
            if (p0.class == .other) {
                var i = punct_start + p0.len;
                while (i < n) {
                    const d = decodeCpAt(s, i);
                    if (d.class != .other) break;
                    i += d.len;
                }
                while (i < n and (s[i] == '\r' or s[i] == '\n' or s[i] == '/')) : (i += 1) {}
                return i;
            }
        }
    }

    // Branches 6, 7, 8: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (isWhitespaceClass(d0.class)) {
        var i = start;
        var last_nl_end: usize = 0;
        var prev_ws_start: usize = start;
        while (i < n) {
            const d = decodeCpAt(s, i);
            if (!isWhitespaceClass(d.class)) break;
            prev_ws_start = i;
            i += d.len;
            if (d.class == .newline) last_nl_end = i;
        }
        // Branch 6: \s*[\r\n]+
        if (last_nl_end > start) return last_nl_end;
        // Branch 7: \s+(?!\S) — keep trailing space attached to following non-space chunk
        if (i < n and prev_ws_start > start) return prev_ws_start;
        // Branch 8: \s+
        return i;
    }

    return start + d0.len;
}

/// Zero-allocation incremental UTF-8 decoder buffering incomplete multi-byte
/// sequences split across byte-level Tekken BPE tokens (delegates to `utf8.StreamDecoder`, `#163`).
pub const Utf8StreamDecoder = struct {
    inner: utf8.StreamDecoder = .{},

    /// Decodes `bytes` together with any buffered trailing prefix into `out`,
    /// guaranteeing `out` receives only valid UTF-8 sequences.
    pub fn push(self: *Utf8StreamDecoder, gpa: Allocator, bytes: []const u8, out: *std.ArrayList(u8)) Allocator.Error!void {
        return self.inner.push(bytes, gpa, out);
    }

    /// Flushes any dangling incomplete UTF-8 sequence at stream end as U+FFFD.
    pub fn flush(self: *Utf8StreamDecoder, gpa: Allocator, out: *std.ArrayList(u8)) Allocator.Error!void {
        return self.inner.flush(gpa, out);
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
    id_gen: tool_call_id.ToolCallIdGen,

    /// Initializes a Tekken v15 streaming parser.
    pub fn init(gpa: Allocator) StreamParser {
        return .{ .gpa = gpa, .id_gen = tool_call_id.ToolCallIdGen.init(0) };
    }

    /// Releases all internal accumulation buffers.
    pub fn deinit(self: *StreamParser) void {
        self.utf8_scratch.deinit(self.gpa);
        self.tool_name_buf.deinit(self.gpa);
        self.tool_id_buf.deinit(self.gpa);
        self.tool_args_buf.deinit(self.gpa);
        self.id_gen.deinit(self.gpa);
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
        const id_owned = try self.id_gen.resolve(self.gpa, if (eff_id.len > 0) eff_id else null);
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

        const raw_id: ?[]const u8 = if (obj.get("id")) |iv| (if (iv == .string and iv.string.len > 0) iv.string else null) else null;
        const id_owned = try self.id_gen.resolve(self.gpa, raw_id);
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

fn parseTekkenVersion(s: []const u8) u16 {
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    const digits = if (trimmed.len > 0 and (trimmed[0] == 'v' or trimmed[0] == 'V')) trimmed[1..] else trimmed;
    return std.fmt.parseInt(u16, digits, 10) catch 15;
}

test {
    _ = @import("tekken_test.zig");
}
