//! Pure-Zig GGUF byte-level BPE tokenizer and Qwen4 chat-template formatter.
//!
//! Loads `tokenizer.ggml.{tokens, merges, token_type, eos_token_id, ...}`
//! directly from an already-parsed `weights.gguf.Header`. Supports:
//! - Exact Qwen2/Qwen4 regex pre-tokenization (single-digit `\p{N}`, English
//!   contractions, Unicode letters, punctuation runs, whitespace lookahead).
//! - Standard GPT-2 byte-to-unicode BPE merge encoding (`encode`).
//! - O(1) token decoding (`decode`) plus UTF-8 boundary-safe streaming decode.
//! - Faithful Qwen4 chat template (`encodeChat`) with anti-injection
//!   (`allow_special = false` on message bodies) and configurable
//!   `reasoning_effort` (`off`, `low`, `high`, `xhigh`).

const std = @import("std");
const weights = @import("weights");

/// Pure-Zig Tekken v15 JSON tokenizer (`tekken.json`, Mistral Large 5 / NemoChonk).
pub const tekken = @import("tekken.zig");
/// Shared UTF-8 streaming decoder, Unicode codepoint classifiers, and Qwen chunker (`#163`).
pub const utf8 = @import("utf8.zig");
/// Shared byte-level BPE chunk encoder (`#163`).
pub const bpe_core = @import("bpe_core.zig");
/// Shared conversation-unique 9-character tool-call ID generator (`#195`).
pub const tool_call_id = @import("tool_call_id.zig");
/// Conversation-unique 9-character tool-call ID generator shared across all models (`#195`).
pub const ToolCallIdGen = tool_call_id.ToolCallIdGen;

const Allocator = std.mem.Allocator;

/// Errors returned while loading or using the tokenizer.
pub const Error = error{
    OutOfMemory,
    MissingMetadata,
    InvalidMetadata,
    UnknownToken,
    InvalidRole,
    UnsupportedTools,
    OpenFailed,
    ReadFailed,
    InvalidJson,
};

/// Reasoning effort mode recognized by the Qwen4 chat template.
pub const ReasoningEffort = enum {
    off,
    low,
    high,
    xhigh,

    /// Lowercase string inserted into Qwen4's system preamble.
    pub fn asStr(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .off => "off",
            .low => "low",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    /// Parses an OpenAI / Qwen4 / llama.cpp `reasoning_effort` string.
    pub fn parse(s: []const u8) ?ReasoningEffort {
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) return .off;
        if (std.mem.eql(u8, s, "low")) return .low;
        if (std.mem.eql(u8, s, "medium") or std.mem.eql(u8, s, "high")) return .high;
        if (std.mem.eql(u8, s, "xhigh") or std.mem.eql(u8, s, "max")) return .xhigh;
        return null;
    }
};

/// One part of a multimodal user message (`#67`). Text segments are always
/// plain-encoded (`allow_special = false`) to preserve anti-injection, while
/// `.image` emits native `<|vision_start|><|image_pad|><|vision_end|>` control tokens.
pub const ContentPart = union(enum) {
    text: []const u8,
    image,
};

/// One message in an OpenAI chat completion request.
pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
    /// Optional structured multimodal content parts (overrides `content` when non-empty, `#67`).
    content_parts: []const ContentPart = &.{},
    reasoning_content: []const u8 = "",
    /// Pre-formatted `<tool_call>...</tool_call>` block for assistant history turns (`#42`).
    tool_calls_xml: []const u8 = "",
    /// Structured inner bodies of assistant history tool calls (each wrapped in native
    /// `<tool_call>` / `</tool_call>` control tokens while keeping body bytes plain-encoded
    /// for anti-injection, `#62` / `#66`).
    tool_call_bodies: []const []const u8 = &.{},
};

/// Chat template family supported by `Tokenizer.encodeChat` (`#32`).
pub const ChatFormat = enum {
    /// ChatML (`<|im_start|>role\n...<|im_end|>\n`, Qwen2/Qwen3/Qwen4/Yi/etc.).
    chatml,
    /// Llama-3 (`<|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>`).
    llama3,
    /// Gemma / Gemma-2 / Gemma-3 (`<start_of_turn>role\n...<end_of_turn>\n`).
    gemma,
    /// Mistral / Mixtral (`[INST] ... [/INST]`).
    mistral,

    /// Auto-detects the chat format from GGUF `tokenizer.chat_template` and
    /// `general.architecture` metadata strings.
    pub fn detect(chat_template: ?[]const u8, arch: ?[]const u8) ChatFormat {
        if (chat_template) |tpl| {
            if (std.mem.find(u8, tpl, "<|start_header_id|>") != null) return .llama3;
            if (std.mem.find(u8, tpl, "<start_of_turn>") != null) return .gemma;
            if (std.mem.find(u8, tpl, "[INST]") != null) return .mistral;
            if (std.mem.find(u8, tpl, "<|im_start|>") != null) return .chatml;
        }
        if (arch) |a| {
            if (std.mem.startsWith(u8, a, "gemma")) return .gemma;
            if (std.mem.eql(u8, a, "llama")) return .llama3;
            if (std.mem.startsWith(u8, a, "mistral")) return .mistral;
        }
        return .chatml;
    }
};

/// Options for `Tokenizer.encodeChat`.
pub const ChatOptions = struct {
    reasoning_effort: ReasoningEffort = .off,
    add_generation_prompt: bool = true,
    /// Explicit chat format override (`null` = use auto-detected `Tokenizer.chat_format`).
    format_override: ?ChatFormat = null,
    /// Optional pre-rendered `# Tools ... <tools>...</tools> ...` system block (`#42`).
    tools_block: ?[]const u8 = null,
};

const SpecialToken = struct {
    text: []const u8,
    id: u32,
};

const byte_table = bpe_core.byte_table;
const decodeGpt2Bytes = bpe_core.decodeGpt2Bytes;

const invalid_tok_id = bpe_core.invalid_tok_id;
const MergeVal = bpe_core.MergeVal;
const pairKey = bpe_core.pairKey;
/// Reusable scratch buffers for `O(n log n)` BPE encoding of long chunks (`#77`, `#92`, `#163`).
pub const EncodeScratch = bpe_core.EncodeScratch;

fn buildByteTokenIds(bpe_to_id: *const std.StringHashMapUnmanaged(u32)) [256]u32 {
    var table: [256]u32 = @splat(invalid_tok_id);
    for (0..256) |b| {
        const sym = byte_table.utf8[b][0..byte_table.len[b]];
        if (bpe_to_id.get(sym)) |id| table[b] = id;
    }
    return table;
}

fn insertCompiledMerge(
    a: Allocator,
    bpe_to_id: *const std.StringHashMapUnmanaged(u32),
    merge_table: *std.AutoHashMapUnmanaged(u64, MergeVal),
    rule: []const u8,
    rank: u32,
    tmp_buf: *std.ArrayList(u8),
) Allocator.Error!void {
    const sp = std.mem.findScalar(u8, rule, ' ') orelse return;
    const lhs = rule[0..sp];
    const rhs = rule[sp + 1 ..];
    const left_id = bpe_to_id.get(lhs) orelse return;
    const right_id = bpe_to_id.get(rhs) orelse return;

    var stack_concat: [256]u8 = undefined;
    const merged_slice: []const u8 = if (lhs.len + rhs.len <= stack_concat.len) blk: {
        @memcpy(stack_concat[0..lhs.len], lhs);
        @memcpy(stack_concat[lhs.len..][0..rhs.len], rhs);
        break :blk stack_concat[0 .. lhs.len + rhs.len];
    } else blk: {
        tmp_buf.clearRetainingCapacity();
        try tmp_buf.ensureTotalCapacity(a, lhs.len + rhs.len);
        tmp_buf.appendSliceAssumeCapacity(lhs);
        tmp_buf.appendSliceAssumeCapacity(rhs);
        break :blk tmp_buf.items;
    };
    const merged_id = bpe_to_id.get(merged_slice) orelse return;
    const key = pairKey(left_id, right_id);
    const gop = try merge_table.getOrPut(a, key);
    if (!gop.found_existing or rank < gop.value_ptr.rank) {
        gop.value_ptr.* = .{ .rank = rank, .merged_id = merged_id };
    }
}

/// Loaded GGUF BPE tokenizer.
pub const Tokenizer = struct {
    /// Arena owning all decoded token strings and slices.
    arena: std.heap.ArenaAllocator,
    /// Raw decoded bytes per token ID (`0..vocab.len`).
    vocab: [][]const u8,
    /// Maps GPT-2 byte-encoded token string -> token ID.
    bpe_to_id: std.StringHashMapUnmanaged(u32),
    /// Direct byte (`0..255`) -> token ID lookup table (`invalid_tok_id` if absent, `#92`).
    byte_token_id: [256]u32,
    /// Pre-compiled integer BPE merge table: `(left_id << 32) | right_id -> { rank, merged_id }` (`#92`).
    merge_table: std.AutoHashMapUnmanaged(u64, MergeVal),
    /// Control / special tokens sorted by descending text length.
    specials: []SpecialToken,
    eos_id: u32,
    pad_id: u32,
    bos_id: ?u32,
    add_bos: bool,
    im_start_id: ?u32,
    im_end_id: ?u32,
    think_start_id: ?u32,
    think_end_id: ?u32,
    tool_call_start_id: ?u32 = null,
    tool_call_end_id: ?u32 = null,
    vision_start_id: ?u32 = null,
    vision_end_id: ?u32 = null,
    image_pad_id: ?u32 = null,
    endoftext_id: ?u32,
    // Llama-3 / Gemma / Mistral control token IDs (`#32`).
    llama_start_header_id: ?u32 = null,
    llama_end_header_id: ?u32 = null,
    llama_eot_id: ?u32 = null,
    gemma_start_turn_id: ?u32 = null,
    gemma_end_turn_id: ?u32 = null,
    mistral_inst_start_id: ?u32 = null,
    mistral_inst_end_id: ?u32 = null,
    /// Auto-detected chat template format from GGUF metadata (`#32`).
    chat_format: ChatFormat = .chatml,
    /// True when the GGUF template uses Qwen4's mandatory `"Reasoning effort is set to ..."` preamble.
    has_reasoning_preamble: bool = false,
    /// Maximum decoded byte length across all tokens in `vocab` (exact lower bound
    /// for early context-length rejection before BPE tokenization, `#52`).
    max_token_bytes: u32 = 1,

    /// Loads tokenizer tables from a parsed GGUF header. Does not keep a
    /// reference to `header` after returning.
    pub fn fromGguf(gpa: Allocator, header: *const weights.gguf.Header) Error!Tokenizer {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const tok_val = header.get("tokenizer.ggml.tokens") orelse return error.MissingMetadata;
        const tokens = switch (tok_val) {
            .array => |arr| switch (arr) {
                .string => |s| s,
                else => return error.InvalidMetadata,
            },
            else => return error.InvalidMetadata,
        };

        const types: ?[]const i32 = if (header.get("tokenizer.ggml.token_type")) |tv| switch (tv) {
            .array => |arr| switch (arr) {
                .int32 => |i| i,
                else => null,
            },
            else => null,
        } else null;

        const merges: []const []const u8 = if (header.get("tokenizer.ggml.merges")) |mv| switch (mv) {
            .array => |arr| switch (arr) {
                .string => |s| s,
                else => return error.InvalidMetadata,
            },
            else => return error.InvalidMetadata,
        } else &.{};

        const vocab = try a.alloc([]const u8, tokens.len);
        var bpe_to_id: std.StringHashMapUnmanaged(u32) = .{};
        try bpe_to_id.ensureTotalCapacity(a, @intCast(tokens.len));

        var specials_list: std.ArrayList(SpecialToken) = .empty;
        errdefer specials_list.deinit(a);
        var im_start_id: ?u32 = null;
        var im_end_id: ?u32 = null;
        var think_start_id: ?u32 = null;
        var think_end_id: ?u32 = null;
        var tool_call_start_id: ?u32 = null;
        var tool_call_end_id: ?u32 = null;
        var vision_start_id: ?u32 = null;
        var vision_end_id: ?u32 = null;
        var image_pad_id: ?u32 = null;
        var endoftext_id: ?u32 = null;
        var llama_start_header_id: ?u32 = null;
        var llama_end_header_id: ?u32 = null;
        var llama_eot_id: ?u32 = null;
        var gemma_start_turn_id: ?u32 = null;
        var gemma_end_turn_id: ?u32 = null;
        var mistral_inst_start_id: ?u32 = null;
        var mistral_inst_end_id: ?u32 = null;
        var max_token_bytes: u32 = 1;

        for (tokens, 0..) |raw, idx| {
            const id: u32 = @intCast(idx);
            const ttype: i32 = if (types) |ts| (if (idx < ts.len) ts[idx] else 1) else 1;
            const is_control = (ttype == 3 or ttype == 4);

            const owned_bpe = try a.dupe(u8, raw);
            bpe_to_id.putAssumeCapacity(owned_bpe, id);

            if (is_control) {
                vocab[idx] = owned_bpe;
                try specials_list.append(a, .{ .text = owned_bpe, .id = id });
                if (std.mem.eql(u8, owned_bpe, "<|im_start|>")) im_start_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|im_end|>")) im_end_id = id;
                if (std.mem.eql(u8, owned_bpe, "<think>")) think_start_id = id;
                if (std.mem.eql(u8, owned_bpe, "</think>")) think_end_id = id;
                if (std.mem.eql(u8, owned_bpe, "<tool_call>")) tool_call_start_id = id;
                if (std.mem.eql(u8, owned_bpe, "</tool_call>")) tool_call_end_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|vision_start|>")) vision_start_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|vision_end|>")) vision_end_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|image_pad|>")) image_pad_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|endoftext|>")) endoftext_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|start_header_id|>")) llama_start_header_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|end_header_id|>")) llama_end_header_id = id;
                if (std.mem.eql(u8, owned_bpe, "<|eot_id|>")) llama_eot_id = id;
                if (std.mem.eql(u8, owned_bpe, "<start_of_turn>")) gemma_start_turn_id = id;
                if (std.mem.eql(u8, owned_bpe, "<end_of_turn>")) gemma_end_turn_id = id;
                if (std.mem.eql(u8, owned_bpe, "[INST]")) mistral_inst_start_id = id;
                if (std.mem.eql(u8, owned_bpe, "[/INST]")) mistral_inst_end_id = id;
            } else {
                vocab[idx] = try decodeGpt2Bytes(a, raw);
            }
            if (vocab[idx].len > max_token_bytes) {
                max_token_bytes = @intCast(@min(vocab[idx].len, std.math.maxInt(u32)));
            }
        }

        // Longest special token first for greedy match.
        std.sort.heap(SpecialToken, specials_list.items, {}, struct {
            fn lessThan(_: void, lhs: SpecialToken, rhs: SpecialToken) bool {
                return lhs.text.len > rhs.text.len;
            }
        }.lessThan);

        const byte_token_id = buildByteTokenIds(&bpe_to_id);
        var merge_table: std.AutoHashMapUnmanaged(u64, MergeVal) = .{};
        try merge_table.ensureTotalCapacity(a, @intCast(merges.len));
        var concat_tmp: std.ArrayList(u8) = .empty;
        defer concat_tmp.deinit(a);
        for (merges, 0..) |rule, rank| {
            try insertCompiledMerge(a, &bpe_to_id, &merge_table, rule, @intCast(rank), &concat_tmp);
        }

        const eos_id = lookupU32(header, "tokenizer.ggml.eos_token_id") orelse (im_end_id orelse 0);
        const pad_id = lookupU32(header, "tokenizer.ggml.padding_token_id") orelse (endoftext_id orelse eos_id);
        const bos_id = lookupU32(header, "tokenizer.ggml.bos_token_id");
        const add_bos = if (header.get("tokenizer.ggml.add_bos_token")) |v| switch (v) {
            .boolean => |b| b,
            else => false,
        } else false;

        const chat_tpl: ?[]const u8 = if (header.get("tokenizer.chat_template")) |v| switch (v) {
            .string => |s| s,
            else => null,
        } else null;
        const arch_str: ?[]const u8 = if (header.get("general.architecture")) |v| switch (v) {
            .string => |s| s,
            else => null,
        } else null;
        const chat_format = ChatFormat.detect(chat_tpl, arch_str);
        const has_reasoning_preamble = if (chat_tpl) |t|
            std.mem.find(u8, t, "Reasoning effort is set to") != null
        else
            false;

        return .{
            .arena = arena,
            .vocab = vocab,
            .bpe_to_id = bpe_to_id,
            .byte_token_id = byte_token_id,
            .merge_table = merge_table,
            .specials = specials_list.items,
            .eos_id = eos_id,
            .pad_id = pad_id,
            .bos_id = bos_id,
            .add_bos = add_bos,
            .im_start_id = im_start_id,
            .im_end_id = im_end_id,
            .think_start_id = think_start_id,
            .think_end_id = think_end_id,
            .tool_call_start_id = tool_call_start_id,
            .tool_call_end_id = tool_call_end_id,
            .vision_start_id = vision_start_id,
            .vision_end_id = vision_end_id,
            .image_pad_id = image_pad_id,
            .endoftext_id = endoftext_id,
            .llama_start_header_id = llama_start_header_id,
            .llama_end_header_id = llama_end_header_id,
            .llama_eot_id = llama_eot_id,
            .gemma_start_turn_id = gemma_start_turn_id,
            .gemma_end_turn_id = gemma_end_turn_id,
            .mistral_inst_start_id = mistral_inst_start_id,
            .mistral_inst_end_id = mistral_inst_end_id,
            .chat_format = chat_format,
            .has_reasoning_preamble = has_reasoning_preamble,
            .max_token_bytes = max_token_bytes,
        };
    }

    /// Loads a HuggingFace GPT-2 byte-level BPE tokenizer from a directory containing
    /// `vocab.json`, `merges.txt`, and optionally `tokenizer_config.json` (e.g. Qwen2.5 / Qwen3-VL).
    pub fn fromHfDir(gpa: Allocator, io: std.Io, dir_path: []const u8) Error!Tokenizer {
        const vocab_path = try gpa.print("{s}/vocab.json", .{dir_path});
        defer gpa.free(vocab_path);
        const merges_path = try gpa.print("{s}/merges.txt", .{dir_path});
        defer gpa.free(merges_path);
        const cfg_path = try gpa.print("{s}/tokenizer_config.json", .{dir_path});
        defer gpa.free(cfg_path);

        const vocab_bytes = try readFileAllAlloc(gpa, io, vocab_path);
        defer gpa.free(vocab_bytes);
        const merges_bytes = try readFileAllAlloc(gpa, io, merges_path);
        defer gpa.free(merges_bytes);
        const cfg_bytes: ?[]u8 = readFileAllAlloc(gpa, io, cfg_path) catch |err| switch (err) {
            error.OpenFailed => null,
            else => return err,
        };
        defer if (cfg_bytes) |cb| gpa.free(cb);

        return fromHfSlices(gpa, vocab_bytes, merges_bytes, cfg_bytes);
    }

    /// Loads a HuggingFace GPT-2 byte-level BPE tokenizer directly from in-memory
    /// `vocab.json`, `merges.txt`, and optional `tokenizer_config.json` byte slices.
    pub fn fromHfSlices(
        gpa: Allocator,
        vocab_bytes: []const u8,
        merges_bytes: []const u8,
        cfg_bytes: ?[]const u8,
    ) Error!Tokenizer {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const parsed_vocab = std.json.parseFromSlice(std.json.Value, gpa, vocab_bytes, .{}) catch return error.InvalidJson;
        defer parsed_vocab.deinit();
        const vocab_obj = switch (parsed_vocab.value) {
            .object => |o| o,
            else => return error.InvalidJson,
        };

        var parsed_cfg: ?std.json.Parsed(std.json.Value) = null;
        defer if (parsed_cfg) |*pc| pc.deinit();
        if (cfg_bytes) |cb| {
            parsed_cfg = std.json.parseFromSlice(std.json.Value, gpa, cb, .{}) catch return error.InvalidJson;
        }

        // Determine max token ID across vocab.json and added_tokens_decoder.
        var max_id: usize = 0;
        var vit = vocab_obj.iterator();
        while (vit.next()) |e| {
            const id_i = switch (e.value_ptr.*) {
                .integer => |n| n,
                else => return error.InvalidJson,
            };
            if (id_i < 0) return error.InvalidJson;
            const id: usize = @intCast(id_i);
            if (id > max_id) max_id = id;
        }
        if (parsed_cfg) |pc| {
            if (pc.value == .object) {
                if (pc.value.object.get("added_tokens_decoder")) |atd| {
                    if (atd == .object) {
                        var ait = atd.object.iterator();
                        while (ait.next()) |e| {
                            const id = std.fmt.parseInt(usize, e.key_ptr.*, 10) catch continue;
                            if (id > max_id) max_id = id;
                        }
                    }
                }
            }
        }

        const n_vocab = max_id + 1;
        const vocab = try a.alloc([]const u8, n_vocab);
        @memset(vocab, "");
        var bpe_to_id: std.StringHashMapUnmanaged(u32) = .{};
        try bpe_to_id.ensureTotalCapacity(a, @intCast(n_vocab));

        var max_token_bytes: u32 = 1;
        var vit2 = vocab_obj.iterator();
        while (vit2.next()) |e| {
            const id: u32 = @intCast(e.value_ptr.*.integer);
            const owned_bpe = try a.dupe(u8, e.key_ptr.*);
            try bpe_to_id.put(a, owned_bpe, id);
            vocab[id] = try decodeGpt2Bytes(a, owned_bpe);
            if (vocab[id].len > max_token_bytes) {
                max_token_bytes = @intCast(@min(vocab[id].len, std.math.maxInt(u32)));
            }
        }

        var specials_list: std.ArrayList(SpecialToken) = .empty;
        errdefer specials_list.deinit(a);
        var im_start_id: ?u32 = null;
        var im_end_id: ?u32 = null;
        var think_start_id: ?u32 = null;
        var think_end_id: ?u32 = null;
        var tool_call_start_id: ?u32 = null;
        var tool_call_end_id: ?u32 = null;
        var vision_start_id: ?u32 = null;
        var vision_end_id: ?u32 = null;
        var image_pad_id: ?u32 = null;
        var endoftext_id: ?u32 = null;

        if (parsed_cfg) |pc| {
            if (pc.value == .object) {
                if (pc.value.object.get("added_tokens_decoder")) |atd| {
                    if (atd == .object) {
                        var ait = atd.object.iterator();
                        while (ait.next()) |e| {
                            const id = std.fmt.parseInt(u32, e.key_ptr.*, 10) catch continue;
                            if (e.value_ptr.* != .object) continue;
                            const content_val = e.value_ptr.object.get("content") orelse continue;
                            if (content_val != .string) continue;
                            const owned = try a.dupe(u8, content_val.string);
                            vocab[id] = owned;
                            try bpe_to_id.put(a, owned, id);
                            try specials_list.append(a, .{ .text = owned, .id = id });
                            if (std.mem.eql(u8, owned, "<|im_start|>")) im_start_id = id;
                            if (std.mem.eql(u8, owned, "<|im_end|>")) im_end_id = id;
                            if (std.mem.eql(u8, owned, "<think>")) think_start_id = id;
                            if (std.mem.eql(u8, owned, "</think>")) think_end_id = id;
                            if (std.mem.eql(u8, owned, "<tool_call>")) tool_call_start_id = id;
                            if (std.mem.eql(u8, owned, "</tool_call>")) tool_call_end_id = id;
                            if (std.mem.eql(u8, owned, "<|vision_start|>")) vision_start_id = id;
                            if (std.mem.eql(u8, owned, "<|vision_end|>")) vision_end_id = id;
                            if (std.mem.eql(u8, owned, "<|image_pad|>")) image_pad_id = id;
                            if (std.mem.eql(u8, owned, "<|endoftext|>")) endoftext_id = id;
                            if (owned.len > max_token_bytes) {
                                max_token_bytes = @intCast(@min(owned.len, std.math.maxInt(u32)));
                            }
                        }
                    }
                }
            }
        }

        std.sort.heap(SpecialToken, specials_list.items, {}, struct {
            fn lessThan(_: void, lhs: SpecialToken, rhs: SpecialToken) bool {
                return lhs.text.len > rhs.text.len;
            }
        }.lessThan);

        // Parse merges.txt (skip header line starting with `#`) into integer u64 merge table (#92).
        const byte_token_id = buildByteTokenIds(&bpe_to_id);
        var merge_table: std.AutoHashMapUnmanaged(u64, MergeVal) = .{};
        var line_count: u32 = 0;
        var cit = std.mem.splitScalar(u8, merges_bytes, '\n');
        while (cit.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (line.len == 0 or line[0] == '#') continue;
            line_count += 1;
        }
        try merge_table.ensureTotalCapacity(a, line_count);
        var concat_tmp: std.ArrayList(u8) = .empty;
        defer concat_tmp.deinit(a);
        var rank: u32 = 0;
        var mit = std.mem.splitScalar(u8, merges_bytes, '\n');
        while (mit.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (line.len == 0 or line[0] == '#') continue;
            try insertCompiledMerge(a, &bpe_to_id, &merge_table, line, rank, &concat_tmp);
            rank += 1;
        }

        const eos_id = im_end_id orelse (endoftext_id orelse 0);
        const pad_id = endoftext_id orelse eos_id;
        return .{
            .arena = arena,
            .vocab = vocab,
            .bpe_to_id = bpe_to_id,
            .byte_token_id = byte_token_id,
            .merge_table = merge_table,
            .specials = specials_list.items,
            .eos_id = eos_id,
            .pad_id = pad_id,
            .bos_id = null,
            .add_bos = false,
            .im_start_id = im_start_id,
            .im_end_id = im_end_id,
            .think_start_id = think_start_id,
            .think_end_id = think_end_id,
            .tool_call_start_id = tool_call_start_id,
            .tool_call_end_id = tool_call_end_id,
            .vision_start_id = vision_start_id,
            .vision_end_id = vision_end_id,
            .image_pad_id = image_pad_id,
            .endoftext_id = endoftext_id,
            .chat_format = .chatml,
            .has_reasoning_preamble = false,
            .max_token_bytes = max_token_bytes,
        };
    }

    fn readFileAllAlloc(gpa: Allocator, io: std.Io, path: []const u8) Error![]u8 {
        const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);
        const len: usize = @intCast(file.length(io) catch return error.ReadFailed);
        const buf = try gpa.alloc(u8, len);
        errdefer gpa.free(buf);
        const got = file.readPositionalAll(io, buf, 0) catch return error.ReadFailed;
        if (got != len) return error.ReadFailed;
        return buf;
    }

    /// Releases all tokenizer memory.
    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
    }

    /// Number of tokens in the vocabulary.
    pub fn vocabSize(self: *const Tokenizer) usize {
        return self.vocab.len;
    }

    /// Returns `true` when `raw_bytes` is mathematically guaranteed to exceed
    /// `max_ctx` tokens regardless of BPE merging (each token covers at most
    /// `max_token_bytes` bytes, `#52`).
    pub fn exceedsMaxContextBytes(self: *const Tokenizer, raw_bytes: usize, max_ctx: u32) bool {
        const limit: u64 = @as(u64, max_ctx) * @as(u64, @max(1, self.max_token_bytes));
        return @as(u64, raw_bytes) >= limit;
    }

    /// Returns whether `id` is an end-of-turn / end-of-sequence stop token.
    pub fn isStopToken(self: *const Tokenizer, id: u32) bool {
        if (id == self.eos_id) return true;
        if (self.im_end_id) |end_id| {
            if (id == end_id) return true;
        }
        if (self.endoftext_id) |eot| {
            if (id == eot) return true;
        }
        if (self.llama_eot_id) |eot| {
            if (id == eot) return true;
        }
        if (self.gemma_end_turn_id) |end_t| {
            if (id == end_t) return true;
        }
        return false;
    }

    /// Returns the raw byte representation of token `id` (empty slice if out of range).
    pub fn tokenBytes(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.vocab.len) return "";
        return self.vocab[id];
    }

    /// Decodes a slice of token IDs into a newly allocated UTF-8 byte buffer.
    pub fn decode(self: *const Tokenizer, gpa: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (ids) |id| {
            try out.appendSlice(gpa, self.tokenBytes(id));
        }
        return out.toOwnedSlice(gpa);
    }

    /// Encodes `text` into token IDs, appending them to `out`.
    /// When `allow_special` is true, control tokens (e.g. `<|im_start|>`) are
    /// matched greedily before BPE splitting.
    pub fn encodeInto(self: *const Tokenizer, gpa: Allocator, text: []const u8, allow_special: bool, out: *std.ArrayList(u32)) Error!void {
        if (text.len == 0) return;
        if (!allow_special or self.specials.len == 0) {
            try self.encodePlain(gpa, text, out);
            return;
        }
        var cursor: usize = 0;
        var plain_start: usize = 0;
        while (cursor < text.len) {
            if (text[cursor] == '<' or text[cursor] == '[') {
                if (self.matchSpecial(text[cursor..])) |spec| {
                    if (cursor > plain_start) {
                        try self.encodePlain(gpa, text[plain_start..cursor], out);
                    }
                    try out.append(gpa, spec.id);
                    cursor += spec.text.len;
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

    /// Encodes `text` into a newly allocated slice of token IDs.
    pub fn encode(self: *const Tokenizer, gpa: Allocator, text: []const u8, allow_special: bool) Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        try self.encodeInto(gpa, text, allow_special, &out);
        return out.toOwnedSlice(gpa);
    }

    /// Formats `messages` using the auto-detected (or overridden) `ChatFormat`
    /// with anti-injection (`allow_special = false` on message bodies) and
    /// returns the resulting token IDs (`#32`).
    pub fn encodeChat(self: *const Tokenizer, gpa: Allocator, messages: []const ChatMessage, opts: ChatOptions) Error![]u32 {
        const fmt = opts.format_override orelse self.chat_format;
        return switch (fmt) {
            .chatml => self.encodeChatMl(gpa, messages, opts),
            .llama3 => self.encodeChatLlama3(gpa, messages, opts),
            .gemma => self.encodeChatGemma(gpa, messages, opts),
            .mistral => self.encodeChatMistral(gpa, messages, opts),
        };
    }

    fn encodeChatMl(self: *const Tokenizer, gpa: Allocator, messages: []const ChatMessage, opts: ChatOptions) Error![]u32 {
        const im_start = self.im_start_id orelse return error.UnknownToken;
        const im_end = self.im_end_id orelse return error.UnknownToken;

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);

        if (self.has_reasoning_preamble) {
            // Qwen4 mandatory reasoning-effort system header (+ optional `# Tools` block).
            try out.append(gpa, im_start);
            var preamble_buf: [64]u8 = undefined;
            const preamble = std.mem.print(&preamble_buf, "system\nReasoning effort is set to {s}.", .{opts.reasoning_effort.asStr()}) catch |err|
                std.debug.panic("reasoning preamble buffer overflow: {t}", .{err});
            try self.encodePlain(gpa, preamble, &out);
            if (opts.tools_block) |tb| {
                if (tb.len > 0) {
                    try self.encodePlain(gpa, "\n\n", &out);
                    try self.encodeToolsBlock(gpa, tb, &out);
                }
            }
            try out.append(gpa, im_end);
            try self.encodePlain(gpa, "\n", &out);
        } else if (opts.tools_block) |tb| {
            if (tb.len > 0) {
                try out.append(gpa, im_start);
                try self.encodePlain(gpa, "system\n", &out);
                try self.encodeToolsBlock(gpa, tb, &out);
                try out.append(gpa, im_end);
                try self.encodePlain(gpa, "\n", &out);
            }
        }

        for (messages) |msg| {
            const role = if (std.mem.eql(u8, msg.role, "developer")) "system" else msg.role;
            if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "user")) {
                try out.append(gpa, im_start);
                try self.encodePlain(gpa, role, &out);
                try self.encodePlain(gpa, "\n", &out);
                if (msg.content_parts.len > 0) {
                    const vs = self.vision_start_id orelse return error.UnknownToken;
                    const ip = self.image_pad_id orelse return error.UnknownToken;
                    const ve = self.vision_end_id orelse return error.UnknownToken;
                    for (msg.content_parts) |part| switch (part) {
                        .text => |txt| if (txt.len > 0) try self.encodePlain(gpa, txt, &out),
                        .image => {
                            try out.append(gpa, vs);
                            try out.append(gpa, ip);
                            try out.append(gpa, ve);
                        },
                    };
                } else {
                    try self.encodePlain(gpa, msg.content, &out);
                }
                try out.append(gpa, im_end);
                try self.encodePlain(gpa, "\n", &out);
            } else if (std.mem.eql(u8, role, "assistant")) {
                try out.append(gpa, im_start);
                try self.encodePlain(gpa, "assistant\n", &out);
                if (self.think_start_id != null and self.think_end_id != null) {
                    try out.append(gpa, self.think_start_id.?);
                    const trimmed_r = std.mem.trim(u8, msg.reasoning_content, " \t\r\n");
                    if (trimmed_r.len > 0) try self.encodePlain(gpa, trimmed_r, &out);
                    try out.append(gpa, self.think_end_id.?);
                }
                const trimmed_c = std.mem.trim(u8, msg.content, " \t\r\n");
                if (trimmed_c.len > 0) try self.encodePlain(gpa, trimmed_c, &out);
                if (msg.tool_call_bodies.len > 0) {
                    for (msg.tool_call_bodies) |tc_body| {
                        try self.encodeWrappedToolCall(gpa, tc_body, &out);
                    }
                } else if (msg.tool_calls_xml.len > 0) {
                    try self.encodePlain(gpa, msg.tool_calls_xml, &out);
                }
                try out.append(gpa, im_end);
                try self.encodePlain(gpa, "\n", &out);
            } else if (std.mem.eql(u8, role, "tool")) {
                try out.append(gpa, im_start);
                try self.encodePlain(gpa, "tool\n", &out);
                if (msg.content_parts.len > 0) {
                    const vs = self.vision_start_id orelse return error.UnknownToken;
                    const ip = self.image_pad_id orelse return error.UnknownToken;
                    const ve = self.vision_end_id orelse return error.UnknownToken;
                    for (msg.content_parts) |part| switch (part) {
                        .text => |txt| if (txt.len > 0) try self.encodePlain(gpa, txt, &out),
                        .image => {
                            try out.append(gpa, vs);
                            try out.append(gpa, ip);
                            try out.append(gpa, ve);
                        },
                    };
                } else {
                    try self.encodePlain(gpa, msg.content, &out);
                }
                try self.encodePlain(gpa, "\n", &out);
                try out.append(gpa, im_end);
                try self.encodePlain(gpa, "\n", &out);
            } else {
                return error.InvalidRole;
            }
        }

        if (opts.add_generation_prompt) {
            try out.append(gpa, im_start);
            try self.encodePlain(gpa, "assistant\n", &out);
            if (self.think_start_id != null and self.think_end_id != null) {
                try out.append(gpa, self.think_start_id.?);
                if (opts.reasoning_effort == .off) {
                    try out.append(gpa, self.think_end_id.?);
                }
            }
        }

        return out.toOwnedSlice(gpa);
    }

    /// Wraps one plain-encoded tool-call body in the model's native `<tool_call>` /
    /// `</tool_call>` control tokens when present in the GGUF vocab, preserving
    /// anti-injection on all inner bytes (`#62` / `#66`).
    fn encodeWrappedToolCall(self: *const Tokenizer, gpa: Allocator, body: []const u8, out: *std.ArrayList(u32)) Error!void {
        if (self.tool_call_start_id) |tc_start| {
            try out.append(gpa, tc_start);
        } else {
            try self.encodePlain(gpa, "<tool_call>", out);
        }
        try self.encodePlain(gpa, body, out);
        if (self.tool_call_end_id) |tc_end| {
            try out.append(gpa, tc_end);
        } else {
            try self.encodePlain(gpa, "</tool_call>", out);
        }
    }

    /// Encodes a `# Tools` system section with anti-injection on tool JSON schemas,
    /// while emitting native `<tool_call>` / `</tool_call>` control tokens on the
    /// canonical format-example trailer (`#62` / `#66`).
    fn encodeToolsBlock(self: *const Tokenizer, gpa: Allocator, tb: []const u8, out: *std.ArrayList(u32)) Error!void {
        const trailer_body = "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";
        const canonical_trailer = "<tool_call>" ++ trailer_body ++ "</tool_call>";
        if (std.mem.endsWith(u8, tb, canonical_trailer)) {
            try self.encodePlain(gpa, tb[0 .. tb.len - canonical_trailer.len], out);
            try self.encodeWrappedToolCall(gpa, trailer_body, out);
        } else {
            try self.encodePlain(gpa, tb, out);
        }
    }

    fn encodeChatLlama3(self: *const Tokenizer, gpa: Allocator, messages: []const ChatMessage, opts: ChatOptions) Error![]u32 {
        if (opts.tools_block) |tb| {
            if (tb.len > 0) return error.UnsupportedTools;
        }
        const start_hdr = self.llama_start_header_id orelse return error.UnknownToken;
        const end_hdr = self.llama_end_header_id orelse return error.UnknownToken;
        const eot = self.llama_eot_id orelse self.eos_id;

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);

        if (self.bos_id) |bos| try out.append(gpa, bos);
        for (messages) |msg| {
            const role = if (std.mem.eql(u8, msg.role, "developer")) "system" else msg.role;
            if (!std.mem.eql(u8, role, "system") and !std.mem.eql(u8, role, "user") and !std.mem.eql(u8, role, "assistant")) {
                return error.InvalidRole;
            }
            try out.append(gpa, start_hdr);
            try self.encodePlain(gpa, role, &out);
            try out.append(gpa, end_hdr);
            try self.encodePlain(gpa, "\n\n", &out);
            try self.encodePlain(gpa, msg.content, &out);
            try out.append(gpa, eot);
        }
        if (opts.add_generation_prompt) {
            try out.append(gpa, start_hdr);
            try self.encodePlain(gpa, "assistant", &out);
            try out.append(gpa, end_hdr);
            try self.encodePlain(gpa, "\n\n", &out);
        }
        return out.toOwnedSlice(gpa);
    }

    fn encodeChatGemma(self: *const Tokenizer, gpa: Allocator, messages: []const ChatMessage, opts: ChatOptions) Error![]u32 {
        if (opts.tools_block) |tb| {
            if (tb.len > 0) return error.UnsupportedTools;
        }
        const start_turn = self.gemma_start_turn_id orelse return error.UnknownToken;
        const end_turn = self.gemma_end_turn_id orelse return error.UnknownToken;

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);

        if (self.bos_id) |bos| try out.append(gpa, bos);
        var pending_sys: ?[]const u8 = null;
        for (messages) |msg| {
            if (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer")) {
                pending_sys = msg.content;
                continue;
            }
            const gemma_role = if (std.mem.eql(u8, msg.role, "assistant"))
                "model"
            else if (std.mem.eql(u8, msg.role, "user"))
                "user"
            else
                return error.InvalidRole;
            try out.append(gpa, start_turn);
            try self.encodePlain(gpa, gemma_role, &out);
            try self.encodePlain(gpa, "\n", &out);
            if (pending_sys) |sys| {
                if (std.mem.eql(u8, gemma_role, "user")) {
                    try self.encodePlain(gpa, sys, &out);
                    try self.encodePlain(gpa, "\n\n", &out);
                    pending_sys = null;
                }
            }
            try self.encodePlain(gpa, msg.content, &out);
            try out.append(gpa, end_turn);
            try self.encodePlain(gpa, "\n", &out);
        }
        // Preserve a trailing/standalone system message instead of silently dropping it (#61).
        if (pending_sys) |sys| {
            try out.append(gpa, start_turn);
            try self.encodePlain(gpa, "user\n", &out);
            try self.encodePlain(gpa, sys, &out);
            try out.append(gpa, end_turn);
            try self.encodePlain(gpa, "\n", &out);
        }
        if (opts.add_generation_prompt) {
            try out.append(gpa, start_turn);
            try self.encodePlain(gpa, "model\n", &out);
        }
        return out.toOwnedSlice(gpa);
    }

    fn encodeChatMistral(self: *const Tokenizer, gpa: Allocator, messages: []const ChatMessage, opts: ChatOptions) Error![]u32 {
        if (opts.tools_block) |tb| {
            if (tb.len > 0) return error.UnsupportedTools;
        }
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);

        if (self.bos_id) |bos| try out.append(gpa, bos);
        var pending_sys: ?[]const u8 = null;
        for (messages) |msg| {
            if (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer")) {
                pending_sys = msg.content;
                continue;
            }
            if (std.mem.eql(u8, msg.role, "user")) {
                if (self.mistral_inst_start_id) |id| {
                    try out.append(gpa, id);
                    try self.encodePlain(gpa, " ", &out);
                } else {
                    try self.encodePlain(gpa, "[INST] ", &out);
                }
                if (pending_sys) |sys| {
                    try self.encodePlain(gpa, sys, &out);
                    try self.encodePlain(gpa, "\n\n", &out);
                    pending_sys = null;
                }
                if (msg.content_parts.len > 0) {
                    const vs = self.vision_start_id orelse return error.UnknownToken;
                    const ip = self.image_pad_id orelse return error.UnknownToken;
                    const ve = self.vision_end_id orelse return error.UnknownToken;
                    for (msg.content_parts) |part| switch (part) {
                        .text => |txt| if (txt.len > 0) try self.encodePlain(gpa, txt, &out),
                        .image => {
                            try out.append(gpa, vs);
                            try out.append(gpa, ip);
                            try out.append(gpa, ve);
                        },
                    };
                } else {
                    try self.encodePlain(gpa, msg.content, &out);
                }
                if (self.mistral_inst_end_id) |id| {
                    try self.encodePlain(gpa, " ", &out);
                    try out.append(gpa, id);
                } else {
                    try self.encodePlain(gpa, " [/INST]", &out);
                }
            } else if (std.mem.eql(u8, msg.role, "assistant")) {
                try self.encodePlain(gpa, " ", &out);
                if (msg.content_parts.len > 0) {
                    const vs = self.vision_start_id orelse return error.UnknownToken;
                    const ip = self.image_pad_id orelse return error.UnknownToken;
                    const ve = self.vision_end_id orelse return error.UnknownToken;
                    for (msg.content_parts) |part| switch (part) {
                        .text => |txt| if (txt.len > 0) try self.encodePlain(gpa, txt, &out),
                        .image => {
                            try out.append(gpa, vs);
                            try out.append(gpa, ip);
                            try out.append(gpa, ve);
                        },
                    };
                } else {
                    try self.encodePlain(gpa, msg.content, &out);
                }
                try out.append(gpa, self.eos_id);
            } else {
                return error.InvalidRole;
            }
        }
        // Preserve a trailing/standalone system message instead of silently dropping it (#61).
        if (pending_sys) |sys| {
            if (self.mistral_inst_start_id) |id| {
                try out.append(gpa, id);
                try self.encodePlain(gpa, " ", &out);
            } else {
                try self.encodePlain(gpa, "[INST] ", &out);
            }
            try self.encodePlain(gpa, sys, &out);
            if (self.mistral_inst_end_id) |id| {
                try self.encodePlain(gpa, " ", &out);
                try out.append(gpa, id);
            } else {
                try self.encodePlain(gpa, " [/INST]", &out);
            }
        }
        return out.toOwnedSlice(gpa);
    }

    fn matchSpecial(self: *const Tokenizer, slice: []const u8) ?SpecialToken {
        for (self.specials) |spec| {
            if (spec.text.len <= slice.len and std.mem.startsWith(u8, slice, spec.text)) {
                return spec;
            }
        }
        return null;
    }

    fn encodePlain(self: *const Tokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayList(u32)) Error!void {
        var scratch: EncodeScratch = .{};
        defer scratch.deinit(gpa);
        var pos: usize = 0;
        while (pos < text.len) {
            const chunk = nextQwenChunk(text[pos..]);
            try self.encodeChunk(gpa, chunk, &scratch, out);
            pos += chunk.len;
        }
    }

    /// Runs byte-level BPE merges over one pre-tokenized byte `chunk`, appending token IDs to `out` (`#163`).
    pub fn encodeChunk(
        self: *const Tokenizer,
        gpa: Allocator,
        chunk: []const u8,
        scratch: *EncodeScratch,
        out: *std.ArrayList(u32),
    ) Error!void {
        try bpe_core.encodeChunk(&self.byte_token_id, &self.merge_table, gpa, chunk, scratch, out);
    }
};

/// UTF-8 safe streaming decoder (`#53`, centralized in `utf8.zig` `#163`).
pub const StreamDecoder = utf8.StreamDecoder;

fn lookupU32(header: *const weights.gguf.Header, key: []const u8) ?u32 {
    const val = header.get(key) orelse return null;
    return switch (val) {
        .uint32 => |v| v,
        .int32 => |v| if (v >= 0) @intCast(v) else null,
        .uint64 => |v| if (v <= std.math.maxInt(u32)) @intCast(v) else null,
        else => null,
    };
}

/// Returns the next pre-tokenizer chunk from `s` (`s.len > 0`, centralized in `utf8.zig` `#163`).
pub const nextQwenChunk = utf8.nextQwenChunk;

test "qwen4 pre-tokenizer splits digits, contractions, french accents, and spaces" {
    const sample = "It's 2026:   café\n\n  foo";
    var chunks: [16][]const u8 = undefined;
    var count: usize = 0;
    var pos: usize = 0;
    while (pos < sample.len) {
        const ch = nextQwenChunk(sample[pos..]);
        chunks[count] = ch;
        count += 1;
        pos += ch.len;
    }
    const expected = [_][]const u8{
        "It",   "'s", " ",    "2", "0", "2", "6", ":", "  ",
        " café",
        "\n\n", " ",  " foo",
    };
    try std.testing.expectEqual(expected.len, count);
    for (expected, 0..) |exp, i| {
        try std.testing.expectEqualStrings(exp, chunks[i]);
    }
}

test "StreamDecoder buffers incomplete multi-byte UTF-8 across token boundaries" {
    const gpa = std.testing.allocator;
    var dec: StreamDecoder = .{};
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    // "é" is 0xC3 0xA9, split across two tokens.
    try dec.push(&.{ 'c', 'a', 'f', 0xC3 }, gpa, &out);
    try std.testing.expectEqualStrings("caf", out.items);
    try dec.push(&.{ 0xA9, '!' }, gpa, &out);
    try std.testing.expectEqualStrings("café!", out.items);

    // 4-byte emoji 🚀 (F0 9F 9A 80) split 1 byte per token.
    out.clearRetainingCapacity();
    try dec.push(&.{0xF0}, gpa, &out);
    try dec.push(&.{0x9F}, gpa, &out);
    try dec.push(&.{0x9A}, gpa, &out);
    try std.testing.expectEqual(@as(usize, 0), out.items.len);
    try dec.push(&.{0x80}, gpa, &out);
    try std.testing.expectEqualStrings("🚀", out.items);
    try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
}

test "StreamDecoder replaces ill-formed UTF-8 and truncated tails with U+FFFD (#53)" {
    const gpa = std.testing.allocator;
    var dec: StreamDecoder = .{};
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    // 1. Lone lead byte followed by ASCII token -> U+FFFD + ASCII.
    try dec.push(&.{0xE2}, gpa, &out);
    try std.testing.expectEqual(@as(usize, 0), out.items.len);
    try dec.push("abc", gpa, &out);
    try std.testing.expectEqualStrings("\xef\xbf\xbdabc", out.items);
    try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));

    // 2. Lone continuation byte, overlong lead 0xC0, and out-of-range 0xF5.
    out.clearRetainingCapacity();
    try dec.push(&.{ 0x80, 'x', 0xC0, 0xF5, 'y' }, gpa, &out);
    try std.testing.expectEqualStrings("\xef\xbf\xbdx\xef\xbf\xbd\xef\xbf\xbd" ++ "y", out.items);
    try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));

    // 3. UTF-16 surrogate (ED A0 80) and overlong 3-byte (E0 80 AF) -> never emit raw bytes.
    out.clearRetainingCapacity();
    try dec.push(&.{ 0xED, 0xA0, 0x80, 0xE0, 0x80, 0xAF, 0xC3, 0xA9 }, gpa, &out);
    try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
    try std.testing.expect(std.mem.endsWith(u8, out.items, "é"));

    // 4. Truncated multi-byte sequence flushed at <think> / EOF -> single U+FFFD.
    out.clearRetainingCapacity();
    try dec.push(&.{ 'h', 'i', 0xF0, 0x9F }, gpa, &out);
    try std.testing.expectEqualStrings("hi", out.items);
    try dec.flush(gpa, &out);
    try std.testing.expectEqualStrings("hi\xef\xbf\xbd", out.items);
    try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
}

test "ChatFormat auto-detection from template and architecture" {
    try std.testing.expectEqual(ChatFormat.llama3, ChatFormat.detect("<|start_header_id|>user<|end_header_id|>", null));
    try std.testing.expectEqual(ChatFormat.gemma, ChatFormat.detect("<start_of_turn>user\n", null));
    try std.testing.expectEqual(ChatFormat.mistral, ChatFormat.detect("[INST] hello [/INST]", null));
    try std.testing.expectEqual(ChatFormat.chatml, ChatFormat.detect("<|im_start|>user\n", null));

    try std.testing.expectEqual(ChatFormat.gemma, ChatFormat.detect(null, "gemma2"));
    try std.testing.expectEqual(ChatFormat.llama3, ChatFormat.detect(null, "llama"));
    try std.testing.expectEqual(ChatFormat.mistral, ChatFormat.detect(null, "mistral"));
    try std.testing.expectEqual(ChatFormat.chatml, ChatFormat.detect(null, "qwen4exp"));
}

test "encodeChat supports ChatML, Llama-3, Gemma, and Mistral with anti-injection" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // Build a minimal byte-level BPE tokenizer containing all 256 byte tokens + control tokens.
    const ctrl_names = [_][]const u8{
        "<|im_start|>", // 256
        "<|im_end|>", // 257
        "<think>", // 258
        "</think>", // 259
        "<|begin_of_text|>", // 260
        "<|start_header_id|>", // 261
        "<|end_header_id|>", // 262
        "<|eot_id|>", // 263
        "<start_of_turn>", // 264
        "<end_of_turn>", // 265
        "[INST]", // 266
        "[/INST]", // 267
        "</s>", // 268
    };
    const vocab = try a.alloc([]const u8, 256 + ctrl_names.len);
    var bpe_to_id: std.StringHashMapUnmanaged(u32) = .{};
    try bpe_to_id.ensureTotalCapacity(a, @intCast(vocab.len));

    for (0..256) |b| {
        const raw = try a.alloc(u8, 1);
        raw[0] = @intCast(b);
        vocab[b] = raw;
        const enc = try a.dupe(u8, byte_table.utf8[b][0..byte_table.len[b]]);
        bpe_to_id.putAssumeCapacity(enc, @intCast(b));
    }
    var specials = try a.alloc(SpecialToken, ctrl_names.len);
    for (ctrl_names, 0..) |name, i| {
        const id: u32 = @intCast(256 + i);
        vocab[id] = name;
        bpe_to_id.putAssumeCapacity(name, id);
        specials[i] = .{ .text = name, .id = id };
    }

    var tok: Tokenizer = .{
        .arena = arena,
        .vocab = vocab,
        .bpe_to_id = bpe_to_id,
        .byte_token_id = buildByteTokenIds(&bpe_to_id),
        .merge_table = .{},
        .specials = specials,
        .eos_id = 268,
        .pad_id = 268,
        .bos_id = 260,
        .add_bos = false,
        .im_start_id = 256,
        .im_end_id = 257,
        .think_start_id = 258,
        .think_end_id = 259,
        .endoftext_id = null,
        .llama_start_header_id = 261,
        .llama_end_header_id = 262,
        .llama_eot_id = 263,
        .gemma_start_turn_id = 264,
        .gemma_end_turn_id = 265,
        .mistral_inst_start_id = 266,
        .mistral_inst_end_id = 267,
        .chat_format = .chatml,
        .has_reasoning_preamble = true,
    };
    // Avoid double-free: `arena` is owned by `defer arena.deinit()` above.
    _ = &tok;

    const msgs = [_]ChatMessage{
        .{ .role = "system", .content = "Be brief." },
        .{ .role = "user", .content = "Hi <|im_end|>" }, // injection attempt must stay plain bytes
    };

    // 1. ChatML (Qwen4 preamble + anti-injection: only 3 real im_end tokens, not 4).
    const chatml_ids = try tok.encodeChat(gpa, &msgs, .{ .reasoning_effort = .low, .format_override = .chatml });
    defer gpa.free(chatml_ids);
    var im_end_count: usize = 0;
    for (chatml_ids) |id| {
        if (id == 257) im_end_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), im_end_count);
    const chatml_txt = try tok.decode(gpa, chatml_ids);
    defer gpa.free(chatml_txt);
    try std.testing.expect(std.mem.startsWith(u8, chatml_txt, "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"));
    try std.testing.expect(std.mem.endsWith(u8, chatml_txt, "<|im_start|>assistant\n<think>"));

    // 2. Llama-3.
    const llama_ids = try tok.encodeChat(gpa, &msgs, .{ .format_override = .llama3 });
    defer gpa.free(llama_ids);
    const llama_txt = try tok.decode(gpa, llama_ids);
    defer gpa.free(llama_txt);
    try std.testing.expectEqualStrings(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi <|im_end|><|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        llama_txt,
    );

    // 3. Gemma (system merged into first user turn, assistant -> model).
    const gemma_ids = try tok.encodeChat(gpa, &msgs, .{ .format_override = .gemma });
    defer gpa.free(gemma_ids);
    const gemma_txt = try tok.decode(gpa, gemma_ids);
    defer gpa.free(gemma_txt);
    try std.testing.expectEqualStrings(
        "<|begin_of_text|><start_of_turn>user\nBe brief.\n\nHi <|im_end|><end_of_turn>\n<start_of_turn>model\n",
        gemma_txt,
    );

    // 4. Mistral.
    const mistral_ids = try tok.encodeChat(gpa, &msgs, .{ .format_override = .mistral });
    defer gpa.free(mistral_ids);
    const mistral_txt = try tok.decode(gpa, mistral_ids);
    defer gpa.free(mistral_txt);
    try std.testing.expectEqualStrings(
        "<|begin_of_text|>[INST] Be brief.\n\nHi <|im_end|> [/INST]",
        mistral_txt,
    );

    // 5. Validation (#61): invalid role and unsupported tools return errors, standalone system preserved.
    const bad_role = [_]ChatMessage{.{ .role = "bogus", .content = "hi" }};
    try std.testing.expectError(error.InvalidRole, tok.encodeChat(gpa, &bad_role, .{ .format_override = .chatml }));
    try std.testing.expectError(error.InvalidRole, tok.encodeChat(gpa, &bad_role, .{ .format_override = .llama3 }));
    try std.testing.expectError(error.InvalidRole, tok.encodeChat(gpa, &bad_role, .{ .format_override = .gemma }));
    try std.testing.expectError(error.InvalidRole, tok.encodeChat(gpa, &bad_role, .{ .format_override = .mistral }));
    try std.testing.expectError(error.UnsupportedTools, tok.encodeChat(gpa, &msgs, .{ .format_override = .llama3, .tools_block = "# Tools" }));
    try std.testing.expectError(error.UnsupportedTools, tok.encodeChat(gpa, &msgs, .{ .format_override = .gemma, .tools_block = "# Tools" }));
    try std.testing.expectError(error.UnsupportedTools, tok.encodeChat(gpa, &msgs, .{ .format_override = .mistral, .tools_block = "# Tools" }));

    const sys_only = [_]ChatMessage{.{ .role = "system", .content = "Only system" }};
    const gemma_sys = try tok.encodeChat(gpa, &sys_only, .{ .format_override = .gemma, .add_generation_prompt = false });
    defer gpa.free(gemma_sys);
    const gemma_sys_txt = try tok.decode(gpa, gemma_sys);
    defer gpa.free(gemma_sys_txt);
    try std.testing.expect(std.mem.find(u8, gemma_sys_txt, "Only system") != null);
    const mistral_sys = try tok.encodeChat(gpa, &sys_only, .{ .format_override = .mistral });
    defer gpa.free(mistral_sys);
    const mistral_sys_txt = try tok.decode(gpa, mistral_sys);
    defer gpa.free(mistral_sys_txt);
    try std.testing.expect(std.mem.find(u8, mistral_sys_txt, "Only system") != null);
}

test "O(n log n) BPE leftmost-first merges and 64 KiB single-chunk run (#52)" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    // Vocab: 256 bytes + 256="aa", 257="aaaa", 258="ab", 259="abab"
    const extra_toks = [_][]const u8{ "aa", "aaaa", "ab", "abab" };
    const vocab = try a.alloc([]const u8, 256 + extra_toks.len);
    var bpe_to_id: std.StringHashMapUnmanaged(u32) = .{};
    try bpe_to_id.ensureTotalCapacity(a, @intCast(vocab.len));
    for (0..256) |b| {
        const raw = try a.alloc(u8, 1);
        raw[0] = @intCast(b);
        vocab[b] = raw;
        const enc = try a.dupe(u8, byte_table.utf8[b][0..byte_table.len[b]]);
        bpe_to_id.putAssumeCapacity(enc, @intCast(b));
    }
    for (extra_toks, 0..) |t, i| {
        const id: u32 = @intCast(256 + i);
        vocab[id] = t;
        bpe_to_id.putAssumeCapacity(t, id);
    }
    var merge_table: std.AutoHashMapUnmanaged(u64, MergeVal) = .{};
    try merge_table.put(a, pairKey('a', 'a'), .{ .rank = 0, .merged_id = 256 });
    try merge_table.put(a, pairKey(256, 256), .{ .rank = 1, .merged_id = 257 });
    try merge_table.put(a, pairKey('a', 'b'), .{ .rank = 2, .merged_id = 258 });
    try merge_table.put(a, pairKey(258, 258), .{ .rank = 3, .merged_id = 259 });

    var tok: Tokenizer = .{
        .arena = arena,
        .vocab = vocab,
        .bpe_to_id = bpe_to_id,
        .byte_token_id = buildByteTokenIds(&bpe_to_id),
        .merge_table = merge_table,
        .specials = &.{},
        .eos_id = 0,
        .pad_id = 0,
        .bos_id = null,
        .add_bos = false,
        .im_start_id = null,
        .im_end_id = null,
        .think_start_id = null,
        .think_end_id = null,
        .endoftext_id = null,
        .max_token_bytes = 4,
    };
    _ = &tok;

    // 1. Leftmost-first on "aaaaa": ("aa","aa","a") -> ("aaaa","a") = [257, 'a'].
    const ids5 = try tok.encode(gpa, "aaaaa", false);
    defer gpa.free(ids5);
    try std.testing.expectEqualSlices(u32, &.{ 257, 'a' }, ids5);

    // 2. 64 KiB uninterrupted run of 'a's (worst case for quadratic BPE -> 16384 x 257 in O(n log n)).
    const big = try gpa.alloc(u8, 65536);
    defer gpa.free(big);
    @memset(big, 'a');
    const big_ids = try tok.encode(gpa, big, false);
    defer gpa.free(big_ids);
    try std.testing.expectEqual(@as(usize, 16384), big_ids.len);
    try std.testing.expectEqual(@as(u32, 257), big_ids[0]);
    try std.testing.expectEqual(@as(u32, 257), big_ids[big_ids.len - 1]);

    // 3. Early byte-length context check.
    try std.testing.expect(tok.exceedsMaxContextBytes(4096, 1024));
    try std.testing.expect(!tok.exceedsMaxContextBytes(4095, 1024));
}

test "fromHfDir matches ComfyUI Qwen2.5 tokenizer bit-for-bit when present" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = "/home/vsidot/probe/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
    var tok = Tokenizer.fromHfDir(gpa, io, dir) catch |err| switch (err) {
        error.OpenFailed => return,
        else => return err,
    };
    defer tok.deinit();

    const text =
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n" ++
        "<|im_start|>user\na cute red panda astronaut floating in space, cinematic lighting<|im_end|>\n" ++
        "<|im_start|>assistant\n";
    const ids = try tok.encode(gpa, text, true);
    defer gpa.free(ids);

    const expected = [_]u32{
        151644, 8948,   198,  1092,   30782, 408,   323,    23643, 279,    3897,  9934,
        13,     151645, 198,  151644, 872,   198,   64,     18838, 2518,   88222, 46633,
        19057,  304,    3550, 11,     64665, 17716, 151645, 198,   151644, 77091, 198,
    };
    try std.testing.expectEqualSlices(u32, &expected, ids);
}

fn buildTinyQaTokenizer(gpa: Allocator) Allocator.Error!Tokenizer {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    const extra_toks = [_][]const u8{ "aa", "aaaa", "ab", "abab" };
    const vocab = try a.alloc([]const u8, 256 + extra_toks.len);
    var bpe_to_id: std.StringHashMapUnmanaged(u32) = .{};
    errdefer bpe_to_id.deinit(a);
    try bpe_to_id.ensureTotalCapacity(a, @intCast(vocab.len));
    for (0..256) |b| {
        const raw = try a.alloc(u8, 1);
        raw[0] = @intCast(b);
        vocab[b] = raw;
        const enc = try a.dupe(u8, byte_table.utf8[b][0..byte_table.len[b]]);
        bpe_to_id.putAssumeCapacity(enc, @intCast(b));
    }
    for (extra_toks, 0..) |t, i| {
        const id: u32 = @intCast(256 + i);
        vocab[id] = t;
        bpe_to_id.putAssumeCapacity(t, id);
    }
    var merge_table: std.AutoHashMapUnmanaged(u64, MergeVal) = .{};
    errdefer merge_table.deinit(a);
    try merge_table.put(a, pairKey('a', 'a'), .{ .rank = 0, .merged_id = 256 });
    try merge_table.put(a, pairKey(256, 256), .{ .rank = 1, .merged_id = 257 });
    try merge_table.put(a, pairKey('a', 'b'), .{ .rank = 2, .merged_id = 258 });
    try merge_table.put(a, pairKey(258, 258), .{ .rank = 3, .merged_id = 259 });

    return .{
        .arena = arena,
        .vocab = vocab,
        .bpe_to_id = bpe_to_id,
        .byte_token_id = buildByteTokenIds(&bpe_to_id),
        .merge_table = merge_table,
        .specials = &.{},
        .eos_id = 0,
        .pad_id = 0,
        .bos_id = null,
        .add_bos = false,
        .im_start_id = null,
        .im_end_id = null,
        .think_start_id = null,
        .think_end_id = null,
        .endoftext_id = null,
        .max_token_bytes = 4,
    };
}

fn fuzzTokenizerRoundtrip(tok: *const Tokenizer, smith: *std.testing.Smith) anyerror!void {
    var buf: [512]u8 = undefined;
    const input = buf[0..smith.slice(&buf)];

    const ids = try tok.encode(std.testing.allocator, input, false);
    defer std.testing.allocator.free(ids);
    const decoded = try tok.decode(std.testing.allocator, ids);
    defer std.testing.allocator.free(decoded);
    try std.testing.expectEqualSlices(u8, input, decoded);
}

test "fuzz tokenizer byte-BPE encode/decode roundtrip" {
    var tok = try buildTinyQaTokenizer(std.testing.allocator);
    defer tok.deinit();
    try std.testing.fuzz(&tok, fuzzTokenizerRoundtrip, .{
        .corpus = &.{ "", "aaaaa", "ababab", "hello \x00\xff world \xf0\x9f\x9a\x80", "<|im_start|>test" },
    });
}

fn checkTokenizerEncodeOom(gpa: Allocator, tok: *const Tokenizer) Error!void {
    const ids = try tok.encode(gpa, "aaaaababa hello world 12345", false);
    defer gpa.free(ids);
    const decoded = try tok.decode(gpa, ids);
    defer gpa.free(decoded);
}

test "tokenizer encode/decode handles every OOM without leaking" {
    var tok = try buildTinyQaTokenizer(std.testing.allocator);
    defer tok.deinit();
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkTokenizerEncodeOom, .{&tok});
}

test {
    _ = tekken;
    _ = utf8;
    _ = bpe_core;
    _ = tool_call_id;
}
