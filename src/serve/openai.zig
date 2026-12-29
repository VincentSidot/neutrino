//! OpenAI-compatible wire types, multimodal message extraction, and JSON/SSE
//! response formatters for `/v1/chat/completions` and `/v1/completions`.

const std = @import("std");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const spec_mod = @import("spec.zig");
const session = @import("common.zig");
const scheduler = @import("scheduler.zig");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const tool_call = @import("tool_call.zig");
const tool_mask = @import("tool_mask.zig");
const media_store_mod = @import("media_store.zig");

const Allocator = std.mem.Allocator;

/// Public model identifier advertised by `/v1/models` and responses.
pub const model_id: []const u8 = spec_mod.default.model_id;

/// OpenAI assistant history tool-call function object.
pub const ToolCallFunctionJson = struct {
    name: []const u8,
    arguments: ?std.json.Value = null,
};

/// OpenAI assistant history tool-call object.
pub const ToolCallJson = struct {
    id: ?[]const u8 = null,
    type: ?[]const u8 = null,
    function: ToolCallFunctionJson,
};

/// OpenAI chat message object (text, multimodal content parts, or tool calls).
pub const MessageJson = struct {
    role: []const u8,
    content: ?std.json.Value = null,
    reasoning_content: ?[]const u8 = null,
    tool_calls: ?[]const ToolCallJson = null,
    tool_call_id: ?[]const u8 = null,
    name: ?[]const u8 = null,
};

/// Optional llama.cpp / vLLM / SGLang `chat_template_kwargs` thinking controls.
pub const ChatTemplateKwargsJson = struct {
    enable_thinking: ?bool = null,
    reasoning_effort: ?[]const u8 = null,
};

/// OpenAI `stream_options` object (`include_usage`, plus `#188` `include_progress`).
pub const StreamOptionsJson = struct {
    include_usage: ?bool = null,
    include_progress: ?bool = null,
};

/// Returns `true` when `"stream_options": {"include_progress": true}` was requested (`#188`).
pub fn wantsStreamProgress(opts: ?StreamOptionsJson) bool {
    const so = opts orelse return false;
    return so.include_progress orelse false;
}

/// Parsed OpenAI `/v1/chat/completions` request payload.
pub const ChatRequest = struct {
    model: ?[]const u8 = null,
    messages: []const MessageJson,
    tools: ?[]const std.json.Value = null,
    tool_choice: ?std.json.Value = null,
    max_tokens: ?u32 = null,
    max_completion_tokens: ?u32 = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    min_p: ?f32 = null,
    stream: ?bool = null,
    stream_options: ?StreamOptionsJson = null,
    reasoning_effort: ?[]const u8 = null,
    enable_thinking: ?bool = null,
    chat_template_kwargs: ?ChatTemplateKwargsJson = null,
    thinking_budget_tokens: ?i64 = null,
    /// Optional opt-in flag forcing step-0 top-k logit entropy on greedy requests (`#110`).
    include_entropy: ?bool = null,
    /// Optional opt-in flag returning step-0 `result_norm` hidden state (`#115`).
    include_hidden_state: ?bool = null,
    /// Opt-in training-free LaTER latent exploration steps (`#99`; `0`/omitted = disabled).
    latent_steps: ?u32 = null,
    latent_top_k: ?u32 = null,
    latent_temp: ?f32 = null,
    latent_min_entropy: ?f32 = null,
    latent_stop_prob: ?f32 = null,
    seed: ?u64 = null,
    stop: ?std.json.Value = null,
    /// Optional persistent session ID (`#28`) to continue from (delta tokens only).
    session_id: ?scheduler.SessionId = null,
    /// Optional cache namespace identifier (`#69`) for `/v1/cache/*` lifecycle control.
    cache_namespace: ?[]const u8 = null,
    /// Harness alias for `cache_namespace` (e.g. Pi / tau, `#69`).
    session_key: ?[]const u8 = null,
    /// Optional prefix cache policy (`"normal"`, `"ephemeral"`, `"pin"`, `#69`).
    cache_policy: ?[]const u8 = null,
    /// Hard opt-out of L3 NVMe reads/writes while preserving VRAM/L2 RAM speed (`--private`, `#160`).
    no_disk_cache: ?bool = null,
    /// Optional L3 `KeyRing` key ID (`#160`; e.g. `"vault:..."`). Never falls back to cleartext.
    kv_key_id: ?[]const u8 = null,
    /// When `true` and `kv_key_id` is locked/missing, return `423 Locked` (`#160`).
    kv_key_strict: ?bool = null,
    /// Optional dynamic subset of allowed tool names enforced at sampling time (`#70`).
    allowed_tools: ?[]const []const u8 = null,
    /// Optional dynamic tool-calling mode (`"auto"`, `"none"`, `"required"`, `#70`).
    tool_mode: ?[]const u8 = null,
    /// Optional OpenAI structured output constraint (`text` | `json_object` | `json_schema`, `#143`).
    response_format: ?std.json.Value = null,
    /// Enable streaming repetition-loop detector (`#156`; defaults to `true` on `/v1/chat/completions`).
    loop_detection: ?bool = null,
};

/// Parsed OpenAI `/v1/completions` request payload.
pub const CompletionRequest = struct {
    model: ?[]const u8 = null,
    prompt: []const u8,
    max_tokens: ?u32 = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    min_p: ?f32 = null,
    stream: ?bool = null,
    stream_options: ?StreamOptionsJson = null,
    seed: ?u64 = null,
    stop: ?std.json.Value = null,
    /// Optional persistent session ID (`#28`) to continue from (delta prompt only).
    session_id: ?scheduler.SessionId = null,
    /// Optional cache namespace identifier (`#69`) for `/v1/cache/*` lifecycle control.
    cache_namespace: ?[]const u8 = null,
    /// Harness alias for `cache_namespace` (`#69`).
    session_key: ?[]const u8 = null,
    /// Optional prefix cache policy (`"normal"`, `"ephemeral"`, `"pin"`, `#69`).
    cache_policy: ?[]const u8 = null,
    /// Hard opt-out of L3 NVMe reads/writes while preserving VRAM/L2 RAM speed (`--private`, `#160`).
    no_disk_cache: ?bool = null,
    /// Optional L3 `KeyRing` key ID (`#160`; e.g. `"vault:..."`). Never falls back to cleartext.
    kv_key_id: ?[]const u8 = null,
    /// When `true` and `kv_key_id` is locked/missing, return `423 Locked` (`#160`).
    kv_key_strict: ?bool = null,
    /// Optional dynamic subset of allowed tool names enforced at sampling time (`#70`).
    allowed_tools: ?[]const []const u8 = null,
    /// Optional dynamic tool-calling mode (`"auto"`, `"none"`, `"required"`, `#70`).
    tool_mode: ?[]const u8 = null,
    /// Optional OpenAI structured output constraint (`text` | `json_object` | `json_schema`, `#143`).
    response_format: ?std.json.Value = null,
    /// Enable streaming repetition-loop detector (`#156`; defaults to `true` on `/v1/chat/completions`).
    loop_detection: ?bool = null,
};

/// Parsed `POST /v1/cache/pin` request payload (`#69`).
pub const CachePinRequest = struct {
    namespace: []const u8,
    pinned: ?bool = null,
};

/// Parsed `POST /v1/cache/key` request payload (`#160`).
pub const CacheKeyRequest = struct {
    /// Standard base64-encoded 32-byte L3 encryption key. Never logged!
    key_b64: []const u8,
    /// Optional opaque ASCII key identifier (`1..64` chars, defaults to `"default"`).
    key_id: ?[]const u8 = null,
};

/// Parsed `POST /v1/sessions` payload (creates a persistent branchable session).
pub const CreateSessionRequest = struct {
    prompt: ?[]const u8 = null,
    messages: ?[]const MessageJson = null,
    tools: ?[]const std.json.Value = null,
    reasoning_effort: ?[]const u8 = null,
    enable_thinking: ?bool = null,
    chat_template_kwargs: ?ChatTemplateKwargsJson = null,
    thinking_budget_tokens: ?i64 = null,
    no_disk_cache: ?bool = null,
    kv_key_id: ?[]const u8 = null,
    kv_key_strict: ?bool = null,
};

/// Parsed `POST /v1/sessions/merge` payload (Longest-Branch CoW + Exact Delta Replay).
pub const MergeSessionsRequest = struct {
    session_ids: []const scheduler.SessionId,
    separator: ?[]const u8 = null,
};

/// Parsed `POST /v1/vram/budget` payload (`#22` dynamic elastic MoE VRAM resize).
pub const VramBudgetRequest = struct {
    /// Target MoE VRAM budget in MiB (`0..16640`). Mutually optional with `free_mib` / `vram_ceiling_mib`.
    moe_vram_mib: ?u64 = null,
    /// Convenience: target MiB of MoE VRAM to free relative to full `16,640 MiB`.
    free_mib: ?u64 = null,
    /// Target maximum total GPU card VRAM in MiB (Auto-Guard adapts MoE slabs to stay under this ceiling).
    vram_ceiling_mib: ?u64 = null,
    /// Dynamically toggle proactive Auto-Guard VRAM adaptation on or off.
    auto_vram: ?bool = null,
    /// Optional cache policy override (`auto`, `wtinylfu`, `decay_lfu`, `lru`, `pinned`).
    policy: ?[]const u8 = null,
    /// When growing, hydrate newly allocated slabs synchronously before returning.
    sync_hydrate: ?bool = null,
};

/// Parsed `POST /v1/vram/policy` payload (`VramArbiter v2`, `#88`).
pub const VramPolicyRequest = struct {
    /// Target total GPU card VRAM ceiling in MiB (clamped to `hard_ceiling_mib`).
    ceiling_mib: ?u64 = null,
    /// Minimum protected MoE VRAM floor in MiB (`llm.moe`).
    moe_min_mib: ?u64 = null,
    /// Minimum protected hot KV VRAM floor in MiB (`llm.kv_hot`).
    kv_hot_min_mib: ?u64 = null,
    /// Global host pinned RAM budget in MiB (`0` = unlimited).
    max_pinned_mib: ?u64 = null,
    /// Enable or disable sovereign Auto-VRAM governance.
    auto_vram: ?bool = null,
    /// Named workload preset (`"auto"`, `"voice"`, `"code"`, `"image"`).
    preset: ?[]const u8 = null,
    /// Per-resource mode map (`{"audio.tts":"pinned","image.dit":"ephemeral"}`).
    modes: ?std.json.Value = null,
    /// Optional resource names to preload onto GPU immediately.
    preload: ?[]const []const u8 = null,
    /// Optional resource names to evict from GPU immediately.
    evict: ?[]const []const u8 = null,
};

/// Single declarative transition rule inside `POST /v1/vram/workflows` (`#88`).
pub const VramWorkflowRuleJson = struct {
    /// Source resource name (`"audio.stt"`, `"image.dit"`, ...).
    from: []const u8,
    /// Trigger phase (`"start"`, `"progress"`, `"done"`).
    event: []const u8 = "done",
    /// Minimum progress fraction in `[0.0, 1.0]` when `event == "progress"`.
    min_progress: ?f64 = null,
    /// Action to trigger (`"preload"`, `"offload"`, `"regrow_moe"`).
    action: []const u8 = "preload",
    /// Target resource name (`"audio.tts"`, `"image.vae"`, ...).
    target: []const u8,
    /// Prior confidence in `(0.0, 1.0]`.
    prior: ?f64 = null,
};

/// Parsed `POST /v1/vram/workflows` payload (`#88`).
pub const VramWorkflowsRequest = struct {
    /// Named built-in workflow preset (`"voice"`, `"image"`, `"vision"`).
    preset: ?[]const u8 = null,
    /// Explicit transition rules to install.
    rules: ?[]const VramWorkflowRuleJson = null,
    /// Replace existing rules (default `true`) or append (`false`).
    replace: ?bool = null,
    /// Reset online Markov transition counts alongside replacement.
    reset_learning: ?bool = null,
};

/// Maximum number of user-supplied stop sequences honored per request.
pub const max_stop_sequences: usize = 8;

/// Extracts up to `max_stop_sequences` non-empty UTF-8 stop strings from an
/// OpenAI `stop` field (either a single JSON string or a JSON array of strings).
pub fn extractStopSequences(val: ?std.json.Value, out: *[max_stop_sequences][]const u8) []const []const u8 {
    const v = val orelse return &.{};
    var count: usize = 0;
    switch (v) {
        .string => |s| {
            if (s.len > 0) {
                out[0] = s;
                count = 1;
            }
        },
        .array => |arr| {
            for (arr.items) |item| {
                if (count >= max_stop_sequences) break;
                switch (item) {
                    .string => |s| {
                        if (s.len > 0) {
                            out[count] = s;
                            count += 1;
                        }
                    },
                    else => {},
                }
            }
        },
        else => {},
    }
    return out[0..count];
}

/// Resolves request reasoning effort from OpenAI top-level `reasoning_effort` /
/// `enable_thinking`, llama.cpp/vLLM `chat_template_kwargs`, `thinking_budget_tokens`,
/// or the server default.
pub fn resolveReasoningEffort(req: ChatRequest, default_effort: tokenizer.ReasoningEffort) tokenizer.ReasoningEffort {
    if (req.reasoning_effort) |raw| {
        if (tokenizer.ReasoningEffort.parse(raw)) |parsed| return parsed;
    }
    if (req.enable_thinking) |enable| {
        if (!enable) return .off;
        if (req.chat_template_kwargs) |kw| {
            if (kw.reasoning_effort) |raw| {
                if (tokenizer.ReasoningEffort.parse(raw)) |parsed| return parsed;
            }
        }
        return .low;
    }
    if (req.chat_template_kwargs) |kw| {
        if (kw.enable_thinking) |enable| {
            if (!enable) return .off;
        }
        if (kw.reasoning_effort) |raw| {
            if (tokenizer.ReasoningEffort.parse(raw)) |parsed| return parsed;
        }
        if (kw.enable_thinking) |enable| {
            if (enable) return .low;
        }
    }
    if (req.thinking_budget_tokens) |budget| {
        if (budget == 0) return .off;
        if (budget > 0 and default_effort == .off) return .low;
    }
    return default_effort;
}

/// Resolves an optional positive mid-generation `thinking_budget_tokens` cap
/// (`#110`). Returns `null` when thinking is disabled (`effort == .off`), unset,
/// or non-positive.
pub fn resolveThinkingBudget(req: ChatRequest, effort: tokenizer.ReasoningEffort) ?u32 {
    if (effort == .off) return null;
    const raw = req.thinking_budget_tokens orelse return null;
    if (raw <= 0) return null;
    return @intCast(@min(raw, @as(i64, std.math.maxInt(u32))));
}

/// Converted chat messages and their heap-owned backing strings.
pub const OwnedChatMessages = struct {
    msgs: []tokenizer.ChatMessage,
    owned: std.ArrayList([]u8) = .empty,
    owned_body_slices: std.ArrayList([][]const u8) = .empty,
    owned_part_slices: std.ArrayList([]tokenizer.ContentPart) = .empty,

    /// Releases all owned message strings, tool call XML bodies, and content part slices.
    pub fn deinit(self: *OwnedChatMessages, gpa: Allocator) void {
        for (self.owned_part_slices.items) |slice| gpa.free(slice);
        self.owned_part_slices.deinit(gpa);
        for (self.owned_body_slices.items) |slice| gpa.free(slice);
        self.owned_body_slices.deinit(gpa);
        for (self.owned.items) |buf| gpa.free(buf);
        self.owned.deinit(gpa);
        gpa.free(self.msgs);
    }
};

/// Extracts UTF-8 text and optional `image_url` data URIs or `neutrino://media/<sha256>`
/// handles (`#159`) from an OpenAI message `content` field. When images are present,
/// populates `parts_out` with structured `tokenizer.ContentPart`s so user text remains
/// anti-injection safe while images emit native `<|vision_start|><|image_pad|><|vision_end|>`
/// control tokens (`#67`).
fn extractMessageContent(
    gpa: Allocator,
    io: ?std.Io,
    val: ?std.json.Value,
    raw_images: ?*std.ArrayList(vision.RgbImage),
    parts_out: ?*std.ArrayList(tokenizer.ContentPart),
    media_store: ?*media_store_mod.MediaStore,
) media_store_mod.ResolveError!?[]u8 {
    const v = val orelse return null;
    switch (v) {
        .null => return null,
        .string => |s| return try gpa.dupe(u8, s),
        .array => |arr| {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(gpa);
            var first = true;
            var has_img = false;
            for (arr.items) |item| {
                if (item != .object) continue;
                const ptype = if (item.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (std.mem.eql(u8, ptype, "image_url")) {
                    if (raw_images) |imgs| {
                        const iu = item.object.get("image_url") orelse return error.InvalidImage;
                        const url: []const u8 = switch (iu) {
                            .string => |s| s,
                            .object => |obj| blk: {
                                const u = obj.get("url") orelse return error.InvalidImage;
                                if (u != .string) return error.InvalidImage;
                                break :blk u.string;
                            },
                            else => return error.InvalidImage,
                        };
                        var rgb = if (io) |io_val|
                            try media_store_mod.resolveImageUrl(media_store, io_val, gpa, url)
                        else if (media_store_mod.isMediaUri(url))
                            return error.MediaNotFound
                        else
                            try vision.image.decodeDataUri(gpa, url);
                        errdefer rgb.deinit(gpa);
                        try imgs.append(gpa, rgb);
                        if (parts_out) |po| try po.append(gpa, .image);
                        has_img = true;
                        first = false;
                    }
                    continue;
                }
                if (item.object.get("text")) |t| {
                    if (t == .string and t.string.len > 0) {
                        if (parts_out) |po| try po.append(gpa, .{ .text = t.string });
                        if (!first and out.items.len > 0) try out.append(gpa, '\n');
                        try out.appendSlice(gpa, t.string);
                        first = false;
                    }
                }
            }
            if (!has_img) {
                if (parts_out) |po| po.clearRetainingCapacity();
            }
            if (out.items.len == 0) {
                out.deinit(gpa);
                return null;
            }
            return try out.toOwnedSlice(gpa);
        },
        else => return null,
    }
}

/// Extracts plain UTF-8 text from an OpenAI message `content` field (string,
/// array of `{"type":"text","text":"..."}` parts, or null).
pub fn extractMessageText(gpa: Allocator, val: ?std.json.Value) Allocator.Error!?[]u8 {
    return extractMessageContent(gpa, null, val, null, null, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => unreachable,
    };
}

/// Converts OpenAI JSON messages into tokenizer `ChatMessage`s and decoded `RgbImage`s
/// (inline data URIs only; use `buildChatMessagesWithMedia` to resolve `neutrino://media/<sha256>`).
pub fn buildChatMessages(
    gpa: Allocator,
    raw_msgs: []const MessageJson,
    raw_images: ?*std.ArrayList(vision.RgbImage),
) (Allocator.Error || vision.image.Error)!OwnedChatMessages {
    return buildChatMessagesInner(gpa, null, raw_msgs, raw_images, null) catch |err| switch (err) {
        error.MediaNotFound, error.InvalidMediaUri => error.InvalidImage,
        else => |e| e,
    };
}

/// Converts OpenAI JSON messages into tokenizer `ChatMessage`s and decoded `RgbImage`s,
/// resolving both inline data URIs and lightweight `neutrino://media/<sha256>` handles (`#159`).
pub fn buildChatMessagesWithMedia(
    gpa: Allocator,
    io: std.Io,
    raw_msgs: []const MessageJson,
    raw_images: ?*std.ArrayList(vision.RgbImage),
    media_store: ?*media_store_mod.MediaStore,
) media_store_mod.ResolveError!OwnedChatMessages {
    return buildChatMessagesInner(gpa, io, raw_msgs, raw_images, media_store);
}

fn buildChatMessagesInner(
    gpa: Allocator,
    io: ?std.Io,
    raw_msgs: []const MessageJson,
    raw_images: ?*std.ArrayList(vision.RgbImage),
    media_store: ?*media_store_mod.MediaStore,
) media_store_mod.ResolveError!OwnedChatMessages {
    var result: OwnedChatMessages = .{
        .msgs = try gpa.alloc(tokenizer.ChatMessage, raw_msgs.len),
    };
    errdefer result.deinit(gpa);

    for (raw_msgs, result.msgs) |src, *dst| {
        var parts_list: std.ArrayList(tokenizer.ContentPart) = .empty;
        errdefer parts_list.deinit(gpa);
        const content_slice: []const u8 = if (try extractMessageContent(gpa, io, src.content, raw_images, &parts_list, media_store)) |owned_txt| blk: {
            try result.owned.append(gpa, owned_txt);
            break :blk owned_txt;
        } else "";
        const content_parts: []const tokenizer.ContentPart = if (parts_list.items.len > 0) blk: {
            const owned_p = try parts_list.toOwnedSlice(gpa);
            errdefer gpa.free(owned_p);
            try result.owned_part_slices.append(gpa, owned_p);
            break :blk owned_p;
        } else blk: {
            parts_list.deinit(gpa);
            break :blk &.{};
        };

        var tool_bodies: []const []const u8 = &.{};
        if (src.tool_calls) |calls| {
            if (calls.len > 0) {
                var tmp_args: std.ArrayList([]u8) = .empty;
                defer {
                    for (tmp_args.items) |a| gpa.free(a);
                    tmp_args.deinit(gpa);
                }
                const bodies = try gpa.alloc([]const u8, calls.len);
                errdefer gpa.free(bodies);
                for (calls, 0..) |c, ci| {
                    const args_str: []const u8 = if (c.function.arguments) |av| switch (av) {
                        .string => |s| s,
                        .null => "{}",
                        else => blk: {
                            const js = try std.json.Stringify.valueAlloc(gpa, av, .{});
                            try tmp_args.append(gpa, js);
                            break :blk js;
                        },
                    } else "{}";
                    const body_buf = try tool_call.formatHistoryToolCallBody(gpa, .{
                        .name = c.function.name,
                        .arguments_json = args_str,
                    });
                    try result.owned.append(gpa, body_buf);
                    bodies[ci] = body_buf;
                }
                try result.owned_body_slices.append(gpa, bodies);
                tool_bodies = bodies;
            }
        }

        dst.* = .{
            .role = src.role,
            .content = content_slice,
            .content_parts = content_parts,
            .reasoning_content = src.reasoning_content orelse "",
            .tool_call_bodies = tool_bodies,
        };
    }
    return result;
}

/// True when `tools` is non-empty. Always retains the `<tools>` schema inside
/// the system prompt even when `tool_choice == "none"` or `tool_mode == "none"`
/// so switching tool modes preserves 100 % KV prefix cache hits (`#70`).
pub fn toolsEnabled(payload: ChatRequest) bool {
    const tools = payload.tools orelse return false;
    return tools.len > 0;
}

/// Resolved per-request dynamic tool-calling constraints enforced in the sampler (`#70`).
pub const ToolControl = struct {
    mode: tool_mask.ToolMode = .auto,
    allowed_tools: []const []const u8 = &.{},
};

/// Resolves dynamic `tool_mode` and `allowed_tools` from `payload`, optional
/// `X-Neutrino-Tool-Mode` header, standard OpenAI `tool_choice` (`"auto"`,
/// `"none"`, `"required"`, or `{"type":"function","function":{"name":"..."}}`),
/// and declared OpenAI `tools` (auto-constraining tool names on `[TOOL_CALLS]` /
/// `<tool_call>` with 0 overhead in normal decode).
pub fn resolveToolControl(
    ra: Allocator,
    payload: ChatRequest,
    hdr_tool_mode: ?[]const u8,
) (Allocator.Error || error{InvalidToolMode})!ToolControl {
    var mode: tool_mask.ToolMode = .auto;
    var mode_explicit = false;
    var allowed: []const []const u8 = &.{};

    if (payload.tool_mode orelse hdr_tool_mode) |raw_mode| {
        mode = tool_mask.ToolMode.parse(raw_mode) orelse return error.InvalidToolMode;
        mode_explicit = true;
    } else if (payload.tool_choice) |tc| {
        switch (tc) {
            .string => |s| {
                mode = tool_mask.ToolMode.parse(s) orelse return error.InvalidToolMode;
                mode_explicit = true;
            },
            .object => |obj| {
                if (obj.get("function")) |fn_val| {
                    if (fn_val == .object) {
                        if (fn_val.object.get("name")) |nv| {
                            if (nv == .string and nv.string.len > 0) {
                                mode = .required;
                                mode_explicit = true;
                                const one = try ra.alloc([]const u8, 1);
                                one[0] = nv.string;
                                allowed = one;
                            }
                        }
                    }
                }
            },
            else => {},
        }
    }

    if (payload.allowed_tools) |at| {
        if (at.len == 0) {
            if (!mode_explicit) mode = .none;
        } else {
            allowed = at;
        }
    } else if (allowed.len == 0 and mode != .none) {
        if (payload.tools) |tools| {
            if (tools.len > 0) {
                allowed = try extractDeclaredToolNames(ra, tools);
            }
        }
    }

    return .{ .mode = mode, .allowed_tools = allowed };
}

fn extractDeclaredToolNames(ra: Allocator, tools: []const std.json.Value) Allocator.Error![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    errdefer names.deinit(ra);
    try names.ensureTotalCapacity(ra, tools.len);

    for (tools) |item| {
        if (item != .object) {
            names.deinit(ra);
            return &.{};
        }
        const name_str: ?[]const u8 = blk: {
            if (item.object.get("function")) |fv| {
                if (fv == .object) {
                    if (fv.object.get("name")) |nv| {
                        if (nv == .string and nv.string.len > 0) break :blk nv.string;
                    }
                }
            }
            if (item.object.get("name")) |nv| {
                if (nv == .string and nv.string.len > 0) break :blk nv.string;
            }
            break :blk null;
        };
        const name = name_str orelse {
            names.deinit(ra);
            return &.{};
        };
        names.appendAssumeCapacity(name);
    }
    return names.toOwnedSlice(ra);
}

/// Formats one SSE `data: {...}\n\n` chunk for `/v1/chat/completions` using the default spec `model_id`.
pub fn formatChatSseChunk(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    created: i64,
    kind: session.DeltaKind,
    text: []const u8,
) Allocator.Error!void {
    return formatChatSseChunkForModel(gpa, out, model_id, req_id, created, kind, text);
}

/// Formats one SSE `data: {...}\n\n` chunk for `/v1/chat/completions` with an explicit runtime `model`.
pub fn formatChatSseChunkForModel(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    model: []const u8,
    req_id: u64,
    created: i64,
    kind: session.DeltaKind,
    text: []const u8,
) Allocator.Error!void {
    const field = switch (kind) {
        .content => "content",
        .reasoning => "reasoning_content",
    };
    try out.print(
        gpa,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":",
        .{ req_id, created },
    );
    try appendJsonString(gpa, out, model);
    try out.print(gpa, ",\"choices\":[{{\"index\":0,\"delta\":{{\"{s}\":", .{field});
    try appendJsonString(gpa, out, text);
    try out.appendSlice(gpa, "},\"finish_reason\":null}]}\n\n");
}

/// Formats one SSE `data: {...}\n\n` chunk carrying a parsed OpenAI tool call using the default spec `model_id`.
pub fn formatChatToolCallSseChunk(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    created: i64,
    index: u32,
    call: *const tool_call.ToolCall,
) Allocator.Error!void {
    return formatChatToolCallSseChunkForModel(gpa, out, model_id, req_id, created, index, call);
}

/// Formats one SSE `data: {...}\n\n` chunk carrying a parsed OpenAI tool call with an explicit runtime `model`.
pub fn formatChatToolCallSseChunkForModel(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    model: []const u8,
    req_id: u64,
    created: i64,
    index: u32,
    call: *const tool_call.ToolCall,
) Allocator.Error!void {
    try out.print(
        gpa,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":",
        .{ req_id, created },
    );
    try appendJsonString(gpa, out, model);
    try out.print(
        gpa,
        ",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":",
        .{index},
    );
    try appendJsonString(gpa, out, call.id);
    try out.appendSlice(gpa, ",\"type\":\"function\",\"function\":{\"name\":");
    try appendJsonString(gpa, out, call.name);
    try out.appendSlice(gpa, ",\"arguments\":");
    try appendJsonString(gpa, out, call.arguments);
    try out.appendSlice(gpa, "}}]},\"finish_reason\":null}]}\n\n");
}

/// Formats a non-streaming `/v1/chat/completions` JSON response using the default spec `model_id`.
pub fn formatChatResponse(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    created: i64,
    content: []const u8,
    reasoning: []const u8,
    tool_calls: []const tool_call.ToolCall,
    stats: session.GenerateStats,
) Allocator.Error!void {
    return formatChatResponseForModel(gpa, out, model_id, req_id, created, content, reasoning, tool_calls, stats);
}

/// Appends the OpenAI `usage` JSON object (including optional `thinking_tokens`,
/// `first_step_entropy`, and `mean_entropy` when present, `#110`).
pub fn appendUsageJson(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    stats: session.GenerateStats,
) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}",
        .{ stats.prompt_tokens, stats.completion_tokens, stats.prompt_tokens + stats.completion_tokens },
    );
    if (stats.thinking_tokens > 0) {
        try out.print(gpa, ",\"thinking_tokens\":{d}", .{stats.thinking_tokens});
    }
    if (stats.latent_steps_used > 0) {
        try out.print(gpa, ",\"latent_steps\":{d}", .{stats.latent_steps_used});
    }
    if (stats.first_step_entropy) |h0| {
        if (std.math.isFinite(h0)) {
            try out.print(gpa, ",\"first_step_entropy\":{d:.4}", .{h0});
        }
    }
    if (stats.mean_entropy) |hm| {
        if (std.math.isFinite(hm)) {
            try out.print(gpa, ",\"mean_entropy\":{d:.4}", .{hm});
        }
    }
    if (stats.hidden_state) |hs| {
        try out.appendSlice(gpa, ",\"hidden_state\":[");
        for (hs, 0..) |v, idx| {
            if (idx > 0) try out.append(gpa, ',');
            try out.print(gpa, "{d:.4}", .{v});
        }
        try out.append(gpa, ']');
    }
    if (stats.thinking_budget_hit) {
        try out.appendSlice(gpa, ",\"thinking_budget_hit\":true");
    }
    if (stats.loop_metrics) |lm| {
        try out.print(
            gpa,
            ",\"loop_metrics\":{{\"window_tokens\":{d},\"unique_ngram_ratio\":{d:.4},\"period_tokens\":{d}",
            .{ lm.window_tokens, lm.unique_ngram_ratio, lm.period_tokens },
        );
        if (lm.mean_entropy) |me| {
            if (std.math.isFinite(me)) {
                try out.print(gpa, ",\"mean_entropy\":{d:.4}", .{me});
            }
        }
        try out.append(gpa, '}');
    }
    try out.append(gpa, '}');
}

/// Formats a non-streaming `/v1/chat/completions` JSON response with an explicit runtime `model`.
pub fn formatChatResponseForModel(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    model: []const u8,
    req_id: u64,
    created: i64,
    content: []const u8,
    reasoning: []const u8,
    tool_calls: []const tool_call.ToolCall,
    stats: session.GenerateStats,
) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":",
        .{ req_id, created },
    );
    try appendJsonString(gpa, out, model);
    try out.appendSlice(gpa, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (tool_calls.len > 0 and std.mem.trim(u8, content, " \t\r\n").len == 0) {
        try out.appendSlice(gpa, "null");
    } else {
        try appendJsonString(gpa, out, content);
    }
    if (reasoning.len > 0) {
        try out.appendSlice(gpa, ",\"reasoning_content\":");
        try appendJsonString(gpa, out, reasoning);
    }
    if (tool_calls.len > 0) {
        try out.appendSlice(gpa, ",\"tool_calls\":[");
        for (tool_calls, 0..) |tc, idx| {
            if (idx > 0) try out.append(gpa, ',');
            try out.appendSlice(gpa, "{\"id\":");
            try appendJsonString(gpa, out, tc.id);
            try out.appendSlice(gpa, ",\"type\":\"function\",\"function\":{\"name\":");
            try appendJsonString(gpa, out, tc.name);
            try out.appendSlice(gpa, ",\"arguments\":");
            try appendJsonString(gpa, out, tc.arguments);
            try out.appendSlice(gpa, "}}");
        }
        try out.append(gpa, ']');
    }
    const finish_str = if (stats.finish_reason == .length)
        "length"
    else if (tool_calls.len > 0)
        "tool_calls"
    else
        stats.finish_reason.asStr();
    const stop_reason = stats.stop_reason.resolve(stats.finish_reason == .length, tool_calls.len > 0);
    try out.print(gpa, "}},\"finish_reason\":\"{s}\",\"stop_reason\":\"{s}\"}}],\"usage\":", .{ finish_str, stop_reason.asStr() });
    try appendUsageJson(gpa, out, stats);
    try out.print(
        gpa,
        ",\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"prefill_tok_s\":{d:.2},\"cached_tokens\":{d},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"decode_tok_s\":{d:.2},\"mtp_accepted\":{d},\"mtp_drafted\":{d}}}}}\n",
        .{
            stats.ttft_ms,
            stats.prompt_per_second,
            stats.prompt_per_second,
            stats.cached_tokens,
            stats.ttft_ms,
            stats.decode_ms,
            stats.tok_per_sec,
            stats.tok_per_sec,
            stats.mtp_accepted,
            stats.mtp_drafted,
        },
    );
}

/// Formats a non-streaming `/v1/completions` JSON response using the default spec `model_id`.
pub fn formatCompletionResponse(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    created: i64,
    text: []const u8,
    stats: session.GenerateStats,
) Allocator.Error!void {
    return formatCompletionResponseForModel(gpa, out, model_id, req_id, created, text, stats);
}

/// Formats a non-streaming `/v1/completions` JSON response with an explicit runtime `model`.
pub fn formatCompletionResponseForModel(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    model: []const u8,
    req_id: u64,
    created: i64,
    text: []const u8,
    stats: session.GenerateStats,
) Allocator.Error!void {
    try out.print(
        gpa,
        "{{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":",
        .{ req_id, created },
    );
    try appendJsonString(gpa, out, model);
    try out.appendSlice(gpa, ",\"choices\":[{\"index\":0,\"text\":");
    try appendJsonString(gpa, out, text);
    try out.print(
        gpa,
        ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2}}}}}\n",
        .{
            stats.finish_reason.asStr(),
            stats.prompt_tokens,
            stats.completion_tokens,
            stats.prompt_tokens + stats.completion_tokens,
            stats.ttft_ms,
            stats.prompt_per_second,
            stats.ttft_ms,
            stats.decode_ms,
            stats.tok_per_sec,
        },
    );
}

/// Appends `s` as a valid RFC 8259 JSON string literal (including surrounding quotes).
pub fn appendJsonString(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    // Callers must pass valid UTF-8 (`StreamDecoder` guarantees this for model output, `#53`).
    std.debug.assert(std.unicode.utf8ValidateSlice(s));
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0x08 => try out.appendSlice(gpa, "\\b"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try out.print(gpa, "\\u{x:0>4}", .{c}),
            else => try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
}

test "appendJsonString escapes control characters and quotes" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try appendJsonString(gpa, &out, "hi \"zig\"\n\\tab\t\x01é");
    try std.testing.expectEqualStrings("\"hi \\\"zig\\\"\\n\\\\tab\\t\\u0001é\"", out.items);
}

test "formatChatSseChunk produces valid JSON for content and reasoning" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try formatChatSseChunk(gpa, &out, 7, 1700000001, .reasoning, "step 1\n");
    try std.testing.expect(std.mem.startsWith(u8, out.items, "data: {"));
    try std.testing.expect(std.mem.endsWith(u8, out.items, "\n\n"));
    const json_slice = out.items["data: ".len .. out.items.len - 2];
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_slice, .{});
    defer parsed.deinit();
    const choices = parsed.value.object.get("choices").?.array;
    const delta = choices.items[0].object.get("delta").?.object;
    try std.testing.expectEqualStrings("step 1\n", delta.get("reasoning_content").?.string);
}

test "ChatRequest parses OpenAI payload with unknown fields" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Bonjour"}],"max_tokens":64,"temperature":0.6,"stream":true,"reasoning_effort":"low","extra_field":123}
    ;
    const parsed = try std.json.parseFromSlice(ChatRequest, gpa, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 1), parsed.value.messages.len);
    const txt = (try extractMessageText(gpa, parsed.value.messages[0].content)).?;
    defer gpa.free(txt);
    try std.testing.expectEqualStrings("Bonjour", txt);
    try std.testing.expectEqual(@as(u32, 64), parsed.value.max_tokens.?);
    try std.testing.expectEqual(true, parsed.value.stream.?);
    try std.testing.expectEqual(tokenizer.ReasoningEffort.low, resolveReasoningEffort(parsed.value, .off));
}

test "resolveReasoningEffort honors llama.cpp chat_template_kwargs and thinking_budget_tokens" {
    const gpa = std.testing.allocator;

    const off_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}}
    ;
    const off_p = try std.json.parseFromSlice(ChatRequest, gpa, off_raw, .{ .ignore_unknown_fields = true });
    defer off_p.deinit();
    try std.testing.expectEqual(tokenizer.ReasoningEffort.off, resolveReasoningEffort(off_p.value, .high));

    const med_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"medium"},"thinking_budget_tokens":128}
    ;
    const med_p = try std.json.parseFromSlice(ChatRequest, gpa, med_raw, .{ .ignore_unknown_fields = true });
    defer med_p.deinit();
    try std.testing.expectEqual(tokenizer.ReasoningEffort.high, resolveReasoningEffort(med_p.value, .off));

    const max_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"max"}}
    ;
    const max_p = try std.json.parseFromSlice(ChatRequest, gpa, max_raw, .{ .ignore_unknown_fields = true });
    defer max_p.deinit();
    try std.testing.expectEqual(tokenizer.ReasoningEffort.xhigh, resolveReasoningEffort(max_p.value, .off));

    const zero_budget_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"thinking_budget_tokens":0}
    ;
    const zb_p = try std.json.parseFromSlice(ChatRequest, gpa, zero_budget_raw, .{ .ignore_unknown_fields = true });
    defer zb_p.deinit();
    try std.testing.expectEqual(tokenizer.ReasoningEffort.off, resolveReasoningEffort(zb_p.value, .high));
}

test "extractStopSequences handles string, array, empty, and null" {
    const gpa = std.testing.allocator;
    var stop_buf: [max_stop_sequences][]const u8 = undefined;
    try std.testing.expectEqual(@as(usize, 0), extractStopSequences(null, &stop_buf).len);

    const single_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"stop":"###"}
    ;
    const single = try std.json.parseFromSlice(ChatRequest, gpa, single_raw, .{ .ignore_unknown_fields = true });
    defer single.deinit();
    const s1 = extractStopSequences(single.value.stop, &stop_buf);
    try std.testing.expectEqual(@as(usize, 1), s1.len);
    try std.testing.expectEqualStrings("###", s1[0]);

    const arr_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"stop":["","\nUser:","END"]}
    ;
    const arr = try std.json.parseFromSlice(ChatRequest, gpa, arr_raw, .{ .ignore_unknown_fields = true });
    defer arr.deinit();
    const s2 = extractStopSequences(arr.value.stop, &stop_buf);
    try std.testing.expectEqual(@as(usize, 2), s2.len);
    try std.testing.expectEqualStrings("\nUser:", s2[0]);
    try std.testing.expectEqualStrings("END", s2[1]);
}

test "formatChatResponse emits prompt_per_second and predicted_per_second timings" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try formatChatResponse(gpa, &out, 42, 1700000002, "Salut", "plan", &.{}, .{
        .prompt_tokens = 256,
        .completion_tokens = 64,
        .ttft_ms = 160.0,
        .prompt_per_second = 1600.0,
        .decode_ms = 300.0,
        .tok_per_sec = 213.33,
        .mtp_accepted = 30,
        .mtp_drafted = 40,
        .finish_reason = .stop,
    });
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    const timings = parsed.value.object.get("timings").?.object;
    try std.testing.expectApproxEqAbs(@as(f64, 1600.0), timings.get("prompt_per_second").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 160.0), timings.get("prompt_ms").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 213.33), timings.get("predicted_per_second").?.float, 0.01);
}

test "formatChatResponse serializes tool_calls and finish_reason tool_calls" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    const tc = tool_call.ToolCall{
        .id = @constCast("call_1"),
        .name = @constCast("run_bash"),
        .arguments = @constCast("{\"command\":\"ls -la\"}"),
    };
    try formatChatToolCallSseChunk(gpa, &out, 9, 1700000003, 0, &tc);
    const sse_json = out.items["data: ".len .. out.items.len - 2];
    var sse_parsed = try std.json.parseFromSlice(std.json.Value, gpa, sse_json, .{});
    defer sse_parsed.deinit();
    const sse_calls = sse_parsed.value.object.get("choices").?.array.items[0].object.get("delta").?.object.get("tool_calls").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), sse_calls.len);
    try std.testing.expectEqualStrings("run_bash", sse_calls[0].object.get("function").?.object.get("name").?.string);

    out.clearRetainingCapacity();
    try formatChatResponse(gpa, &out, 9, 1700000003, "", "checking dir", &.{tc}, .{
        .prompt_tokens = 128,
        .completion_tokens = 20,
        .finish_reason = .stop,
    });
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    const choice = parsed.value.object.get("choices").?.array.items[0].object;
    try std.testing.expectEqualStrings("tool_calls", choice.get("finish_reason").?.string);
    const msg = choice.get("message").?.object;
    try std.testing.expect(msg.get("content").? == .null);
    const calls = msg.get("tool_calls").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), calls.len);
    const fn_obj = calls[0].object.get("function").?.object;
    try std.testing.expectEqualStrings("run_bash", fn_obj.get("name").?.string);
    try std.testing.expectEqualStrings("{\"command\":\"ls -la\"}", fn_obj.get("arguments").?.string);
}

test "extractMessageText supports array content parts" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"messages":[{"role":"user","content":[{"type":"text","text":"line 1"},{"type":"text","text":"line 2"}]}]}
    ;
    const parsed = try std.json.parseFromSlice(ChatRequest, gpa, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const txt = (try extractMessageText(gpa, parsed.value.messages[0].content)).?;
    defer gpa.free(txt);
    try std.testing.expectEqualStrings("line 1\nline 2", txt);
}

test "ChatRequest parses cache_namespace, session_key, and cache_policy (#69)" {
    const gpa = std.testing.allocator;
    const raw =
        \\{"messages":[{"role":"user","content":"hi"}],"cache_namespace":"sess-42","cache_policy":"pin"}
    ;
    const parsed = try std.json.parseFromSlice(ChatRequest, gpa, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expectEqualStrings("sess-42", parsed.value.cache_namespace.?);
    try std.testing.expectEqual(page_cache.CachePolicy.pin, page_cache.CachePolicy.parse(parsed.value.cache_policy.?).?);
    try std.testing.expect(page_cache.CachePolicy.parse("invalid") == null);
    try std.testing.expectEqual(disk_cache.hashNamespace("sess-42"), disk_cache.hashNamespace("sess-42"));
    try std.testing.expect(disk_cache.hashNamespace("sess-42") != disk_cache.hashNamespace("sess-43"));
    try std.testing.expectEqual(@as(u64, 0), disk_cache.hashNamespace(null));
}

test "resolveToolControl handles allowed_tools, tool_mode, OpenAI tool_choice, and declared tools (#70)" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ra = arena.allocator();

    // 1. Explicit tool_mode + allowed_tools overrides declared tools
    const r1 =
        \\{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash"}},{"type":"function","function":{"name":"read_file"}}],"tool_mode":"required","allowed_tools":["read_file","grep"]}
    ;
    const p1 = try std.json.parseFromSlice(ChatRequest, gpa, r1, .{ .ignore_unknown_fields = true });
    defer p1.deinit();
    const c1 = try resolveToolControl(ra, p1.value, null);
    try std.testing.expectEqual(tool_mask.ToolMode.required, c1.mode);
    try std.testing.expectEqual(@as(usize, 2), c1.allowed_tools.len);
    try std.testing.expectEqualStrings("read_file", c1.allowed_tools[0]);

    // 2. OpenAI tool_choice: "none" maps to .none while toolsEnabled stays true (0 KV invalidation!)
    const r2 =
        \\{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash"}}],"tool_choice":"none"}
    ;
    const p2 = try std.json.parseFromSlice(ChatRequest, gpa, r2, .{ .ignore_unknown_fields = true });
    defer p2.deinit();
    try std.testing.expect(toolsEnabled(p2.value));
    const c2 = try resolveToolControl(ra, p2.value, null);
    try std.testing.expectEqual(tool_mask.ToolMode.none, c2.mode);
    try std.testing.expectEqual(@as(usize, 0), c2.allowed_tools.len);

    // 3. OpenAI tool_choice object forces single tool
    const r3 =
        \\{"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"function","function":{"name":"edit"}}}
    ;
    const p3 = try std.json.parseFromSlice(ChatRequest, gpa, r3, .{ .ignore_unknown_fields = true });
    defer p3.deinit();
    const c3 = try resolveToolControl(ra, p3.value, null);
    try std.testing.expectEqual(tool_mask.ToolMode.required, c3.mode);
    try std.testing.expectEqual(@as(usize, 1), c3.allowed_tools.len);
    try std.testing.expectEqualStrings("edit", c3.allowed_tools[0]);

    // 4. Empty allowed_tools implies .none when mode is not explicitly set
    const r4 =
        \\{"messages":[{"role":"user","content":"hi"}],"allowed_tools":[]}
    ;
    const p4 = try std.json.parseFromSlice(ChatRequest, gpa, r4, .{ .ignore_unknown_fields = true });
    defer p4.deinit();
    const c4 = try resolveToolControl(ra, p4.value, null);
    try std.testing.expectEqual(tool_mask.ToolMode.none, c4.mode);

    // 5. Invalid tool_mode returns error.InvalidToolMode
    const r5 =
        \\{"messages":[{"role":"user","content":"hi"}],"tool_mode":"bogus"}
    ;
    const p5 = try std.json.parseFromSlice(ChatRequest, gpa, r5, .{ .ignore_unknown_fields = true });
    defer p5.deinit();
    try std.testing.expectError(error.InvalidToolMode, resolveToolControl(ra, p5.value, null));

    // 6. Standard OpenAI tools in auto mode auto-populate allowed_tools to prevent malformed tool names
    const r6 =
        \\{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"eval"}},{"type":"function","function":{"name":"read_file"}}]}
    ;
    const p6 = try std.json.parseFromSlice(ChatRequest, gpa, r6, .{ .ignore_unknown_fields = true });
    defer p6.deinit();
    const c6 = try resolveToolControl(ra, p6.value, null);
    try std.testing.expectEqual(tool_mask.ToolMode.auto, c6.mode);
    try std.testing.expectEqual(@as(usize, 2), c6.allowed_tools.len);
    try std.testing.expectEqualStrings("eval", c6.allowed_tools[0]);
    try std.testing.expectEqualStrings("read_file", c6.allowed_tools[1]);
}

test "formatChatResponseForModel and formatChatSseChunkForModel emit and escape custom model names" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    const custom_name = "ukisai/Swift-Qwen4 \"35B\"";
    try formatChatSseChunkForModel(gpa, &out, custom_name, 5, 1700000010, .content, "ok");
    const sse_json = out.items["data: ".len .. out.items.len - 2];
    var sse_parsed = try std.json.parseFromSlice(std.json.Value, gpa, sse_json, .{});
    defer sse_parsed.deinit();
    try std.testing.expectEqualStrings(custom_name, sse_parsed.value.object.get("model").?.string);

    out.clearRetainingCapacity();
    try formatChatResponseForModel(gpa, &out, custom_name, 5, 1700000010, "ok", "", &.{}, .{
        .prompt_tokens = 8,
        .completion_tokens = 2,
        .finish_reason = .stop,
    });
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings(custom_name, parsed.value.object.get("model").?.string);
}

test "resolveThinkingBudget preserves positive budgets and disables on zero or effort=.off (#110)" {
    const gpa = std.testing.allocator;

    const pos_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"thinking_budget_tokens":256,"include_entropy":true}
    ;
    const pos_p = try std.json.parseFromSlice(ChatRequest, gpa, pos_raw, .{ .ignore_unknown_fields = true });
    defer pos_p.deinit();
    const pos_eff = resolveReasoningEffort(pos_p.value, .off);
    try std.testing.expectEqual(tokenizer.ReasoningEffort.low, pos_eff);
    try std.testing.expectEqual(@as(?u32, 256), resolveThinkingBudget(pos_p.value, pos_eff));
    try std.testing.expectEqual(@as(?bool, true), pos_p.value.include_entropy);

    // Explicit enable_thinking=false overrides positive budget.
    const off_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"enable_thinking":false,"thinking_budget_tokens":256}
    ;
    const off_p = try std.json.parseFromSlice(ChatRequest, gpa, off_raw, .{ .ignore_unknown_fields = true });
    defer off_p.deinit();
    const off_eff = resolveReasoningEffort(off_p.value, .high);
    try std.testing.expectEqual(tokenizer.ReasoningEffort.off, off_eff);
    try std.testing.expectEqual(@as(?u32, null), resolveThinkingBudget(off_p.value, off_eff));

    // Zero or negative budget returns null (zero also sets effort=.off).
    const zero_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"thinking_budget_tokens":0}
    ;
    const zero_p = try std.json.parseFromSlice(ChatRequest, gpa, zero_raw, .{ .ignore_unknown_fields = true });
    defer zero_p.deinit();
    try std.testing.expectEqual(tokenizer.ReasoningEffort.off, resolveReasoningEffort(zero_p.value, .high));
    try std.testing.expectEqual(@as(?u32, null), resolveThinkingBudget(zero_p.value, .high));

    const neg_raw =
        \\{"messages":[{"role":"user","content":"hi"}],"thinking_budget_tokens":-1}
    ;
    const neg_p = try std.json.parseFromSlice(ChatRequest, gpa, neg_raw, .{ .ignore_unknown_fields = true });
    defer neg_p.deinit();
    try std.testing.expectEqual(@as(?u32, null), resolveThinkingBudget(neg_p.value, .high));
}

test "formatChatResponse includes thinking_tokens and entropy signals in usage when present (#110)" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    try formatChatResponse(gpa, &out, 11, 1700000011, "answer", "thought", &.{}, .{
        .prompt_tokens = 100,
        .completion_tokens = 42,
        .thinking_tokens = 30,
        .first_step_entropy = 0.625,
        .mean_entropy = 0.4125,
        .finish_reason = .stop,
    });
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();
    const usage = parsed.value.object.get("usage").?.object;
    try std.testing.expectEqual(@as(i64, 100), usage.get("prompt_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 42), usage.get("completion_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 142), usage.get("total_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 30), usage.get("thinking_tokens").?.integer);
    try std.testing.expect(@abs(usage.get("first_step_entropy").?.float - 0.625) < 1e-3);
    try std.testing.expect(@abs(usage.get("mean_entropy").?.float - 0.4125) < 1e-3);
}

test "formatChatResponse and SSE final chunk emit stop_reason, thinking_budget_hit, and loop_metrics (#156)" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    const req_json =
        \\{"messages":[{"role":"user","content":"hi"}],"loop_detection":false}
    ;
    const req_p = try std.json.parseFromSlice(ChatRequest, gpa, req_json, .{ .ignore_unknown_fields = true });
    defer req_p.deinit();
    try std.testing.expectEqual(@as(?bool, false), req_p.value.loop_detection);

    const stats: session.GenerateStats = .{
        .prompt_tokens = 20,
        .completion_tokens = 256,
        .thinking_tokens = 64,
        .finish_reason = .length,
        .stop_reason = .repetition_loop,
        .thinking_budget_hit = true,
        .loop_metrics = .{
            .window_tokens = 256,
            .unique_ngram_ratio = 0.1400,
            .period_tokens = 32,
            .mean_entropy = 0.0125,
        },
    };
    try formatChatResponse(gpa, &out, 77, 1700000077, "loop...", "", &.{}, stats);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.items, .{});
    defer parsed.deinit();

    const choice = parsed.value.object.get("choices").?.array.items[0].object;
    try std.testing.expectEqualStrings("length", choice.get("finish_reason").?.string);
    try std.testing.expectEqualStrings("repetition_loop", choice.get("stop_reason").?.string);

    const usage = parsed.value.object.get("usage").?.object;
    try std.testing.expectEqual(true, usage.get("thinking_budget_hit").?.bool);
    const lm = usage.get("loop_metrics").?.object;
    try std.testing.expectEqual(@as(i64, 256), lm.get("window_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 32), lm.get("period_tokens").?.integer);
    try std.testing.expect(@abs(lm.get("unique_ngram_ratio").?.float - 0.14) < 1e-3);
    try std.testing.expect(@abs(lm.get("mean_entropy").?.float - 0.0125) < 1e-3);

    // Verify SSE final chunk matches the exact same contract.
    out.clearRetainingCapacity();
    try @import("chat_http.zig").formatChatFinalSseChunk(gpa, &out, "qwen4-35b-a3b", 77, 1700000077, "length", stats);
    try std.testing.expect(std.mem.find(u8, out.items, "\"finish_reason\":\"length\",\"stop_reason\":\"repetition_loop\"") != null);
    try std.testing.expect(std.mem.find(u8, out.items, "\"thinking_budget_hit\":true") != null);
    try std.testing.expect(std.mem.find(u8, out.items, "\"period_tokens\":32") != null);
}

test "ChatRequest and CacheKeyRequest parse no_disk_cache, kv_key_id, kv_key_strict (#160)" {
    const body =
        \\{"messages":[{"role":"user","content":"secret"}],"no_disk_cache":true,"kv_key_id":"vault:0123456789abcdef","kv_key_strict":true}
    ;
    const parsed = try std.json.parseFromSlice(ChatRequest, std.testing.allocator, body, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expectEqual(@as(?bool, true), parsed.value.no_disk_cache);
    try std.testing.expectEqualStrings("vault:0123456789abcdef", parsed.value.kv_key_id.?);
    try std.testing.expectEqual(@as(?bool, true), parsed.value.kv_key_strict);

    const kbody =
        \\{"key_b64":"QUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUE=","key_id":"vault:0123456789abcdef"}
    ;
    const kparsed = try std.json.parseFromSlice(CacheKeyRequest, std.testing.allocator, kbody, .{ .ignore_unknown_fields = true });
    defer kparsed.deinit();
    try std.testing.expectEqualStrings("vault:0123456789abcdef", kparsed.value.key_id.?);
}
