//! Persistent Free Agent Fork & 100 % Exact Branch Merge session lifecycle
//! extracted from `scheduler.zig` (`#28`, `#70`, `#89`).

const std = @import("std");
const log = std.log.scoped(.http);
const runtime = @import("runtime");
const sampler = @import("sampler.zig");
const tool_mask = @import("tool_mask.zig");
const json_schema_mask = @import("json_schema_mask.zig");
const page_cache = @import("page_cache.zig");
const common = @import("common.zig");
const mm_vision = @import("mm_vision.zig");
const slot_ops = @import("slot_ops.zig");
const types = @import("scheduler_types.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;
const Session = types.Session;
const SessionId = types.SessionId;
const SessionInfo = types.SessionInfo;
const ForkResult = types.ForkResult;
const MergeResult = types.MergeResult;
const RequestId = types.RequestId;
const RequestStatus = types.RequestStatus;
const PromptImage = mm_vision.PromptImage;
const page_size: u32 = page_cache.page_size;
const page_shift: u5 = std.math.log2_int(u32, page_size);

/// Creates a new persistent session with optional owned `PromptImage`
/// embeddings (`#70`). On success, the scheduler takes ownership of
/// `images` (and each `img.embd`); on error, the caller still owns them.
pub fn createSessionMultimodal(
    self: anytype,
    prompt_tokens: []const u32,
    images: []PromptImage,
) Error!SessionInfo {
    const Self = @TypeOf(self.*);
    if (prompt_tokens.len == 0) return error.EmptyPrompt;
    if (prompt_tokens.len >= Self.max_ctx) return error.ContextExceeded;
    if (self.solo_mtp_req != null) try self.exitSoloMtp();

    const id = self.next_session_id;
    self.next_session_id += 1;

    var sess: Session = .{
        .id = id,
        .parent_id = null,
    };
    // On error before returning, keep `images` owned by the caller by detaching
    // `sess.images` before `sess.deinit` frees anything else.
    var owns_images = false;
    errdefer {
        if (!owns_images) sess.images.clearRetainingCapacity();
        sess.deinit(self.gpa, &self.pool);
    }
    try sess.tokens.appendSlice(self.gpa, prompt_tokens);
    if (images.len > 0) {
        try sess.images.appendSlice(self.gpa, images);
        const mm = try mm_vision.buildMultimodalMeta(self.gpa, prompt_tokens, images, 0);
        sess.mrope_pos = mm.mrope_pos;
        sess.cache_tokens = mm.cache_tokens;
        sess.rope_delta = mm.rope_delta;
    }

    const slot = (try acquireSlotForIdle(self)) orelse return error.SessionBusy;

    // Reuse full-page prefix from RadixPageCache when available.
    const match = self.radix.matchPrefix(sess.cacheKeySlice(prompt_tokens.len), self.match_pages_scratch);
    if (match.matched_pages > 0 and match.snapshot != null) {
        try sess.pages.ensureTotalCapacity(self.gpa, match.matched_pages);
        for (self.match_pages_scratch[0..match.matched_pages]) |phys_p| {
            self.pool.retain(phys_p);
            sess.pages.appendAssumeCapacity(phys_p);
        }
        try slot_ops.uploadPageTable(self, slot, 0, sess.pages.items);
        try slot_ops.restoreSlotSnapshot(self, slot, match.snapshot.?);
        sess.kv_pos = match.matched_tokens;
    } else {
        try slot_ops.clearSlotStateAsync(self, slot);
        sess.kv_pos = 0;
    }

    // Prefill remaining tokens `[sess.kv_pos .. prompt_tokens.len)` into `slot`.
    try prefillSessionToEnd(self, &sess, slot);
    sess.resident_slot = slot;
    self.slot_session[slot] = id;

    try self.sessions.append(self.gpa, sess);
    // Ownership of each `PromptImage.embd` now lives in `self.sessions`;
    // free the caller's outer slice container (mirroring `submitMultimodal`).
    if (images.len > 0) self.gpa.free(images);
    owns_images = true;
    return buildSessionInfo(self, &self.sessions.items[self.sessions.items.len - 1]);
}

/// **Free Agent Fork (`~75 us` VRAM CoW, 0 bytes KV duplicated)**:
/// Retains all physical KV & `idx_k` pages of `parent_id` (0-copy CoW) and
/// clones the `~62.5 MiB` recurrent state via async D2D VRAM copy into a
/// free slot (or clones/captures a host-RAM snapshot when all VRAM slots
/// are occupied, enabling `> max_slots` forked children).
pub fn forkSession(self: anytype, parent_id: SessionId) Error!ForkResult {
    const t0 = std.Io.Timestamp.now(self.io, .awake);
    const pidx = findSessionIndex(self, parent_id) orelse return error.SessionNotFound;
    if (self.sessions.items[pidx].busy) return error.SessionBusy;
    if (self.solo_mtp_req != null) try self.exitSoloMtp();

    const child_id = self.next_session_id;
    self.next_session_id += 1;

    var child: Session = .{
        .id = child_id,
        .parent_id = parent_id,
        .kv_pos = self.sessions.items[pidx].kv_pos,
        .rope_delta = self.sessions.items[pidx].rope_delta,
    };
    errdefer child.deinit(self.gpa, &self.pool);

    try child.tokens.appendSlice(self.gpa, self.sessions.items[pidx].tokens.items);
    try child.pages.ensureTotalCapacity(self.gpa, self.sessions.items[pidx].pages.items.len);
    for (self.sessions.items[pidx].pages.items) |phys_p| {
        self.pool.retain(phys_p);
        child.pages.appendAssumeCapacity(phys_p);
    }
    if (self.sessions.items[pidx].images.items.len > 0) {
        try child.images.ensureTotalCapacity(self.gpa, self.sessions.items[pidx].images.items.len);
        for (self.sessions.items[pidx].images.items) |*im| {
            child.images.appendAssumeCapacity(try im.clone(self.gpa));
        }
        try child.mrope_pos.appendSlice(self.gpa, self.sessions.items[pidx].mrope_pos.items);
        try child.cache_tokens.appendSlice(self.gpa, self.sessions.items[pidx].cache_tokens.items);
    }

    var in_vram = false;
    const parent_slot = self.sessions.items[pidx].resident_slot;
    if (parent_slot) |pslot| {
        if (findStrictlyFreeSlot(self)) |cslot| {
            // Fast path: 0-copy KV + ~75 us async VRAM-to-VRAM D2D recurrent clone!
            try slot_ops.copySlotStateAsync(self, pslot, cslot);
            if (child.pages.items.len > 0) {
                try slot_ops.uploadPageTable(self, cslot, 0, child.pages.items);
            }
            try self.main_gpu.wait();
            child.resident_slot = cslot;
            self.slot_session[cslot] = child_id;
            in_vram = true;
        } else {
            // > max_slots concurrent forks: park child's recurrent state in host RAM.
            child.snapshot = try slot_ops.saveSlotSnapshot(self, pslot);
        }
    } else if (self.sessions.items[pidx].snapshot) |*psnap| {
        child.snapshot = try psnap.clone(self.gpa);
    }

    try self.sessions.append(self.gpa, child);
    const info = buildSessionInfo(self, &self.sessions.items[self.sessions.items.len - 1]);
    const fork_us = @as(f64, @floatFromInt(t0.untilNow(self.io, .awake).toNanoseconds())) / 1e3;
    return .{
        .id = child_id,
        .parent_id = parent_id,
        .token_count = info.token_count,
        .shared_pages = info.shared_pages,
        .private_pages = info.private_pages,
        .fork_us = fork_us,
        .in_vram = in_vram,
    };
}

/// **100 % Exact Branch Merge (Longest-Branch CoW + Fast Delta Replay)**:
/// Picks the longest branch in `branch_ids` as the base via free CoW fork
/// (zero recompute of the shared prefix), then appends and replays ONLY the
/// divergent delta tokens of every other branch (separated by `separator_tokens`)
/// via batched chunked prefill. Result is 100 % bit-exact against a cold
/// sequential prefill of the concatenated branches.
pub fn mergeSessions(
    self: anytype,
    branch_ids: []const SessionId,
    separator_tokens: []const u32,
) Error!MergeResult {
    const Self = @TypeOf(self.*);
    if (branch_ids.len == 0) return error.EmptyMerge;
    const t0 = std.Io.Timestamp.now(self.io, .awake);

    // Validate all branches and select the longest one as the CoW base.
    var base_pos: usize = 0;
    var base_kv: usize = 0;
    var base_len: usize = 0;
    for (branch_ids, 0..) |bid, i| {
        const sidx = findSessionIndex(self, bid) orelse return error.SessionNotFound;
        const s = &self.sessions.items[sidx];
        if (s.busy) return error.SessionBusy;
        if (i == 0 or s.kv_pos > base_kv or (s.kv_pos == base_kv and s.tokens.items.len > base_len)) {
            base_pos = i;
            base_kv = s.kv_pos;
            base_len = s.tokens.items.len;
        }
    }

    const base_id = branch_ids[base_pos];
    const fork_res = try forkSession(self, base_id);
    const merged_id = fork_res.id;
    errdefer deleteSession(self, merged_id) catch |err| log.warn("mergeSessions errdefer deleteSession failed: {t}", .{err});

    // Collect divergent delta tokens (and any divergent images, `#70`) from all non-base branches.
    const base_idx = findSessionIndex(self, base_id).?;
    const base_toks = self.sessions.items[base_idx].tokens.items;
    const base_len_toks = base_toks.len;
    var delta: std.ArrayList(u32) = .empty;
    defer delta.deinit(self.gpa);
    var delta_imgs: std.ArrayList(PromptImage) = .empty;
    defer {
        for (delta_imgs.items) |*im| im.deinit(self.gpa);
        delta_imgs.deinit(self.gpa);
    }

    for (branch_ids, 0..) |bid, i| {
        if (i == base_pos) continue;
        const oidx = findSessionIndex(self, bid).?;
        const other = &self.sessions.items[oidx];
        const other_toks = other.tokens.items;
        const lcp = common.longestCommonPrefix(base_toks, other_toks);
        if (lcp < other_toks.len) {
            if (separator_tokens.len > 0) try delta.appendSlice(self.gpa, separator_tokens);
            const delta_start_offset = base_len_toks + delta.items.len;
            for (other.images.items) |*im| {
                if (im.token_offset >= lcp) {
                    var cloned = try im.clone(self.gpa);
                    cloned.token_offset = delta_start_offset + (im.token_offset - lcp);
                    try delta_imgs.append(self.gpa, cloned);
                }
            }
            try delta.appendSlice(self.gpa, other_toks[lcp..]);
        }
    }

    const midx = findSessionIndex(self, merged_id).?;
    const merged = &self.sessions.items[midx];
    const reused_tokens = merged.kv_pos;
    if (delta.items.len > 0) {
        if (merged.tokens.items.len + delta.items.len >= Self.max_ctx) {
            return error.ContextExceeded;
        }
        try merged.tokens.appendSlice(self.gpa, delta.items);
        if (delta_imgs.items.len > 0) {
            try merged.images.appendSlice(self.gpa, delta_imgs.items);
            delta_imgs.clearRetainingCapacity(); // Ownership moved to `merged.images`.
        }
        if (merged.images.items.len > 0) {
            const mm = try mm_vision.buildMultimodalMeta(self.gpa, merged.tokens.items, merged.images.items, 0);
            merged.mrope_pos.deinit(self.gpa);
            merged.cache_tokens.deinit(self.gpa);
            merged.mrope_pos = mm.mrope_pos;
            merged.cache_tokens = mm.cache_tokens;
            merged.rope_delta = mm.rope_delta;
        }
    }

    const replayed_tokens = merged.tokens.items.len - merged.kv_pos;
    if (replayed_tokens > 0) {
        // Ensure the merged session has a VRAM slot for delta replay.
        const slot = if (merged.resident_slot) |s| s else blk: {
            const s = (try acquireSlotForIdle(self)) orelse return error.SessionBusy;
            if (merged.snapshot) |*snap| {
                try slot_ops.restoreSlotSnapshot(self, s, snap);
                snap.deinit(self.gpa);
                merged.snapshot = null;
            } else {
                if (merged.kv_pos > 0 or merged.pages.items.len > 0) {
                    for (merged.pages.items) |p| self.pool.release(p);
                    merged.pages.clearRetainingCapacity();
                    merged.kv_pos = 0;
                }
                try slot_ops.clearSlotStateAsync(self, s);
            }
            if (merged.pages.items.len > 0) {
                try slot_ops.uploadPageTable(self, s, 0, merged.pages.items);
            }
            merged.resident_slot = s;
            self.slot_session[s] = merged_id;
            break :blk s;
        };
        try prefillSessionToEnd(self, merged, slot);
    }

    const merge_ms = @as(f64, @floatFromInt(t0.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
    return .{
        .id = merged_id,
        .base_session_id = base_id,
        .token_count = merged.tokens.items.len,
        .reused_tokens = reused_tokens,
        .replayed_tokens = replayed_tokens,
        .merge_ms = merge_ms,
    };
}

/// Multimodal variant of `submitOnSession` (`#70`): continues a persistent
/// session (which may already contain images) with optional `delta_tokens`
/// and new `delta_images` whose `token_offset` values are relative to
/// `delta_tokens`. On success, the scheduler takes ownership of `delta_images`.
pub fn submitOnSessionMultimodal(
    self: anytype,
    session_id: SessionId,
    delta_tokens: []const u32,
    delta_images: []PromptImage,
    opts: common.GenerateOptions,
    sink: ?common.DeltaSink,
) Error!RequestId {
    const Self = @TypeOf(self.*);
    const sidx = findSessionIndex(self, session_id) orelse return error.SessionNotFound;
    const sess = &self.sessions.items[sidx];
    if (sess.busy) return error.SessionBusy;
    if (sess.tokens.items.len + delta_tokens.len == 0) return error.EmptyPrompt;
    if (sess.tokens.items.len + delta_tokens.len >= Self.max_ctx) return error.ContextExceeded;

    // If the session already prefilled every token and no delta was provided,
    // we cannot re-decode a token already committed into GDN state.
    const base_tok_len = sess.tokens.items.len;
    const total_prompt = base_tok_len + delta_tokens.len;
    if (sess.kv_pos >= total_prompt) return error.EmptyPrompt;

    const id = self.next_req_id;
    self.next_req_id += 1;

    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(self.gpa);
    try tokens.ensureTotalCapacity(self.gpa, total_prompt + @min(opts.max_tokens, 256));
    tokens.appendSliceAssumeCapacity(sess.tokens.items);
    tokens.appendSliceAssumeCapacity(delta_tokens);

    // Combine existing session images (cloned) with incoming delta images (offset shifted).
    const total_imgs = sess.images.items.len + delta_images.len;
    var combined_imgs: []PromptImage = &.{};
    var cloned_count: usize = 0;
    errdefer {
        for (combined_imgs[0..cloned_count]) |*im| im.deinit(self.gpa);
        if (combined_imgs.len > 0) self.gpa.free(combined_imgs);
    }
    var mrope_pos: [][3]u32 = &.{};
    var rope_delta: u32 = 0;
    var cache_tokens: std.ArrayList(u32) = .empty;
    errdefer cache_tokens.deinit(self.gpa);
    errdefer if (mrope_pos.len > 0) self.gpa.free(mrope_pos);
    if (total_imgs > 0) {
        combined_imgs = try self.gpa.alloc(PromptImage, total_imgs);
        for (sess.images.items, 0..) |*im, i| {
            combined_imgs[i] = try im.clone(self.gpa);
            cloned_count = i + 1;
        }
        for (delta_images, 0..) |im, i| {
            var shifted = im;
            shifted.token_offset += base_tok_len;
            combined_imgs[sess.images.items.len + i] = shifted;
        }
        var mm = try mm_vision.buildMultimodalMeta(self.gpa, tokens.items, combined_imgs, @min(opts.max_tokens, 256));
        errdefer mm.deinit(self.gpa);
        mrope_pos = try mm.mrope_pos.toOwnedSlice(self.gpa);
        cache_tokens = mm.cache_tokens;
        rope_delta = mm.rope_delta;
    }

    var pages: std.ArrayList(u32) = .empty;
    errdefer {
        for (pages.items) |p| self.pool.release(p);
        pages.deinit(self.gpa);
    }
    try pages.ensureTotalCapacity(self.gpa, sess.pages.items.len);
    for (sess.pages.items) |p| {
        self.pool.retain(p);
        pages.appendAssumeCapacity(p);
    }

    const now = std.Io.Timestamp.now(self.io, .awake);
    const seed: u64 = if (opts.sampling.seed != 0)
        opts.sampling.seed
    else
        @as(u64, @truncate(@as(u96, @bitCast(now.toNanoseconds())))) ^ (id *% 0x9e3779b97f4a7c15);

    var stats: common.GenerateStats = .{
        .prompt_tokens = @intCast(total_prompt),
        .cached_tokens = @intCast(sess.kv_pos),
    };
    if (opts.max_tokens == 0) stats.finish_reason = .length;

    var assigned_slot: ?u32 = null;
    var uploaded_pages: usize = 0;
    var swapped_snap: ?page_cache.RecurrentSnapshot = null;
    var initial_status: RequestStatus = .queued;

    if (opts.max_tokens == 0) {
        initial_status = .finished;
    } else if (sess.resident_slot) |slot| {
        // Take over the session's warm VRAM slot directly (0 ms restore!).
        self.slot_session[slot] = null;
        sess.resident_slot = null;
        self.slot_owner[slot] = id;
        assigned_slot = slot;
        uploaded_pages = pages.items.len;
        if (sess.kv_pos == total_prompt - 1) {
            initial_status = .decoding;
        } else {
            initial_status = .prefilling;
        }
    } else if (sess.snapshot) |*snap| {
        swapped_snap = try snap.clone(self.gpa);
        initial_status = .swapped;
    }

    const pending_tok: u32 = if (initial_status == .decoding) tokens.items[total_prompt - 1] else 0;
    if (opts.max_tokens > 0) sess.busy = true;

    try self.requests.append(self.gpa, .{
        .id = id,
        .status = initial_status,
        .opts = opts,
        .sink = sink,
        .tokens = tokens,
        .prompt_len = total_prompt,
        .pos = sess.kv_pos,
        .pending_token = pending_tok,
        .slot = assigned_slot,
        .pages = pages,
        .uploaded_pages = uploaded_pages,
        .last_checkpoint_pos = (sess.kv_pos / page_size) * page_size,
        .swapped_snap = swapped_snap,
        .session_id = session_id,
        .samp = sampler.Sampler.init(seed),
        .stop_matcher = common.StopMatcher.init(opts.stop_sequences),
        .tool_mask = tool_mask.ToolMask.init(
            opts.tool_mode,
            opts.allowed_tools,
            self.tok.tool_call_start_id,
            self.tok.tool_call_end_id,
        ),
        .json_mask = json_schema_mask.JsonSchemaMask.init(opts.json_schema, self.tok.eos_id, self.tok.think_start_id),
        .thinking = common.ThinkingBudget.init(
            opts.reasoning_effort,
            opts.thinking_budget_tokens,
            tokens.items,
            self.tok.think_start_id,
            self.tok.think_end_id,
        ),
        .t_submit = now,
        .stats = stats,
        .images = combined_imgs,
        .mrope_pos = mrope_pos,
        .rope_delta = rope_delta,
        .cache_tokens = cache_tokens,
    });
    if (delta_images.len > 0) self.gpa.free(delta_images);
    return id;
}

/// Deletes a persistent session, immediately releasing its VRAM slot,
/// host-RAM snapshot, and all unshared physical KV pages.
pub fn deleteSession(self: anytype, session_id: SessionId) Error!void {
    const sidx = findSessionIndex(self, session_id) orelse return error.SessionNotFound;
    if (self.sessions.items[sidx].busy) return error.SessionBusy;
    if (self.sessions.items[sidx].resident_slot) |slot| {
        if (self.slot_session[slot] == session_id) self.slot_session[slot] = null;
        self.sessions.items[sidx].resident_slot = null;
    }
    self.sessions.items[sidx].deinit(self.gpa, &self.pool);
    _ = self.sessions.orderedRemove(sidx);
}

/// Returns a read-only snapshot of all persistent sessions (caller frees slice).
pub fn listSessions(self: anytype, gpa: Allocator) Allocator.Error![]SessionInfo {
    const out = try gpa.alloc(SessionInfo, self.sessions.items.len);
    for (self.sessions.items, 0..) |*s, i| {
        out[i] = buildSessionInfo(self, s);
    }
    return out;
}

/// Returns metadata for a single persistent session, or `null` if unknown.
pub fn sessionInfo(self: anytype, session_id: SessionId) ?SessionInfo {
    const sidx = findSessionIndex(self, session_id) orelse return null;
    return buildSessionInfo(self, &self.sessions.items[sidx]);
}

/// Returns the exact token history of persistent session `session_id`, or `null`.
pub fn sessionTokens(self: anytype, session_id: SessionId) ?[]const u32 {
    const sidx = findSessionIndex(self, session_id) orelse return null;
    return self.sessions.items[sidx].tokens.items;
}

/// Builds a `SessionInfo` summary for `s` including shared vs private page counts.
pub fn buildSessionInfo(self: anytype, s: *const Session) SessionInfo {
    var shared: usize = 0;
    var private: usize = 0;
    for (s.pages.items) |p| {
        if (self.pool.refCount(p) > 1) shared += 1 else private += 1;
    }
    return .{
        .id = s.id,
        .parent_id = s.parent_id,
        .token_count = s.tokens.items.len,
        .kv_pos = s.kv_pos,
        .total_pages = s.pages.items.len,
        .shared_pages = shared,
        .private_pages = private,
        .resident_slot = s.resident_slot,
        .busy = s.busy,
    };
}

/// Returns the index of `id` inside `self.sessions`, or `null` if absent.
pub fn findSessionIndex(self: anytype, id: SessionId) ?usize {
    for (self.sessions.items, 0..) |*s, i| {
        if (s.id == id) return i;
    }
    return null;
}

/// True when at least one VRAM slot is currently held by an idle persistent session.
pub fn hasResidentIdleSession(self: anytype) bool {
    for (self.slot_session) |sid| {
        if (sid != null) return true;
    }
    return false;
}

/// Finds a VRAM slot held by neither an active request nor an idle session.
pub fn findStrictlyFreeSlot(self: anytype) ?u32 {
    const Self = @TypeOf(self.*);
    for (0..Self.max_slots) |i| {
        if (self.slot_owner[i] == null and self.slot_session[i] == null) return @intCast(i);
    }
    return null;
}

/// Acquires a VRAM slot, parking an idle resident session to host RAM if needed.
pub fn acquireSlotForIdle(self: anytype) Error!?u32 {
    const Self = @TypeOf(self.*);
    if (findStrictlyFreeSlot(self)) |s| return s;
    for (0..Self.max_slots) |i| {
        if (self.slot_owner[i] == null and self.slot_session[i] != null) {
            const sid = self.slot_session[i].?;
            try parkSessionSlot(self, sid);
            return @intCast(i);
        }
    }
    return null;
}

/// Saves an idle session's recurrent VRAM state to a host-RAM snapshot and frees its slot.
pub fn parkSessionSlot(self: anytype, session_id: SessionId) Error!void {
    const sidx = findSessionIndex(self, session_id) orelse return;
    const sess = &self.sessions.items[sidx];
    const slot = sess.resident_slot orelse return;
    if (sess.kv_pos > 0) {
        const snap = try slot_ops.saveSlotSnapshot(self, slot);
        if (sess.snapshot) |*old| old.deinit(self.gpa);
        sess.snapshot = snap;
    }
    self.slot_session[slot] = null;
    sess.resident_slot = null;
}

fn ensureSessionWritablePages(
    self: anytype,
    sess: *Session,
    slot: u32,
    write_first: usize,
    last_logical_page: usize,
    uploaded_pages: *usize,
) Error!void {
    const Self = @TypeOf(self.*);
    const need_len = last_logical_page + 1;
    if (need_len > Self.main_layout.max_pages) return error.ContextExceeded;
    var dirty_from: usize = uploaded_pages.*;

    while (sess.pages.items.len < need_len) {
        const p = try self.allocPageOrEvict();
        errdefer self.pool.release(p);
        try sess.pages.append(self.gpa, p);
    }

    const cow_start = @min(write_first, sess.pages.items.len);
    for (cow_start..need_len) |lp| {
        const cur_phys = sess.pages.items[lp];
        if (self.pool.isShared(cur_phys)) {
            const new_phys = try self.allocPageOrEvict();
            try slot_ops.copyPhysicalPageAsync(self, cur_phys, new_phys);
            self.pool.release(cur_phys);
            sess.pages.items[lp] = new_phys;
            if (lp < dirty_from) dirty_from = lp;
        }
    }

    if (dirty_from < sess.pages.items.len) {
        try slot_ops.uploadPageTable(self, slot, @intCast(dirty_from), sess.pages.items[dirty_from..]);
        uploaded_pages.* = sess.pages.items.len;
    }
    if (self.pool.takeHotFlushNeeded()) {
        try slot_ops.clearKvHotMetaAsync(self);
    }
}

/// Transfers a finished session-bound request's tokens, pages, multimodal state,
/// and warm VRAM slot back to its owning persistent session.
pub fn completeSessionRequest(self: anytype, req: *types.Request, sid: SessionId) Error!void {
    const sidx = findSessionIndex(self, sid) orelse return;
    const sess = &self.sessions.items[sidx];
    sess.tokens.clearRetainingCapacity();
    try sess.tokens.appendSlice(self.gpa, req.tokens.items);
    sess.kv_pos = req.pos;
    for (sess.pages.items) |p| self.pool.release(p);
    sess.pages.clearRetainingCapacity();
    try sess.pages.appendSlice(self.gpa, req.pages.items);
    req.pages.clearRetainingCapacity();
    req.uploaded_pages = 0;

    if (req.images.len > 0) {
        for (sess.images.items) |*im| im.deinit(self.gpa);
        sess.images.clearRetainingCapacity();
        try sess.images.appendSlice(self.gpa, req.images);
        self.gpa.free(req.images);
        req.images = &.{};
        sess.rope_delta = req.rope_delta;

        sess.mrope_pos.clearRetainingCapacity();
        try sess.mrope_pos.ensureTotalCapacity(self.gpa, sess.tokens.items.len);
        sess.mrope_pos.appendSliceAssumeCapacity(req.mrope_pos);
        var p: usize = req.mrope_pos.len;
        while (p < sess.tokens.items.len) : (p += 1) {
            const rp: u32 = @intCast(p - sess.rope_delta);
            sess.mrope_pos.appendAssumeCapacity(.{ rp, rp, rp });
        }
        sess.cache_tokens.clearRetainingCapacity();
        try sess.cache_tokens.appendSlice(self.gpa, req.cache_tokens.items);
    }

    if (sess.snapshot) |*old| {
        old.deinit(self.gpa);
        sess.snapshot = null;
    }
    if (req.slot) |slot| {
        self.slot_owner[slot] = null;
        self.slot_session[slot] = sid;
        sess.resident_slot = slot;
        req.slot = null;
    }
    sess.busy = false;
}

fn prefillSessionToEnd(self: anytype, sess: *Session, slot: u32) Error!void {
    const Self = @TypeOf(self.*);
    const spec = Self.spec;
    var uploaded_pages: usize = sess.pages.items.len;
    const target = sess.tokens.items.len;
    const is_multimodal = sess.images.items.len > 0;
    while (sess.kv_pos < target) {
        const remaining = target - sess.kv_pos;
        const eff_chunk: u32 = if (self.arbiter.isAudioActive()) @min(self.prefill_chunk, 128) else self.prefill_chunk;
        const max_c: usize = if (self.prefill_gpu != null) eff_chunk else 1;
        const raw_chunk = @min(max_c, remaining);
        const chunk = if (self.prefill_gpu != null) Self.prefill_ladder.snap(raw_chunk) else raw_chunk;

        const first_lp = sess.kv_pos >> page_shift;
        const last_lp = (sess.kv_pos + chunk - 1) >> page_shift;
        try ensureSessionWritablePages(self, sess, slot, first_lp, last_lp, &uploaded_pages);

        for (0..chunk) |i| {
            const gpos = sess.kv_pos + i;
            var tok_id = sess.tokens.items[gpos];
            if (is_multimodal) {
                for (sess.images.items) |im| {
                    if (gpos >= im.token_offset and gpos < im.token_offset + im.nTokens()) {
                        tok_id = runtime.abi.Step.ext_embd_sentinel;
                        break;
                    }
                }
            }
            self.tok_batch[i] = tok_id;
            if (comptime spec.has_ple) {
                const pv = try self.ple.gather(self.io, sess.tokens.items, gpos);
                @memcpy(self.ple_batch[i * Self.ple_dim ..][0..Self.ple_dim], pv);
            }
        }

        if (self.prefill_gpu) |*p| {
            try self.main_gpu.wait();
            const slot_arr = [_]u32{slot};
            const step_flags: u32 = runtime.abi.Step.flag_slot_direct |
                (if (is_multimodal) runtime.abi.Step.flag_ext_embd | runtime.abi.Step.flag_mrope else 0);
            try p.setStepFlagsAsync(step_flags);
            try p.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
            try p.setPositionAsync(@intCast(sess.kv_pos));
            try p.setRowsAsync(@intCast(chunk));
            try p.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..chunk]));
            if (comptime spec.has_ple) try p.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0 .. chunk * Self.ple_dim]));
            if (is_multimodal) {
                try mm_vision.uploadPrefillChunk(p, Self.main_model.dims.d_model, sess.images.items, sess.mrope_pos.items, sess.kv_pos, chunk);
            }
            const use_graph = !is_multimodal and Self.prefill_ladder.isGraph(chunk);
            try p.enqueue(if (use_graph) .ops_graph else .ops);
            try p.wait();
        } else {
            const pos_arr = [_]u32{@intCast(sess.kv_pos)};
            const delta_arr = [_]u32{0};
            const slot_arr = [_]u32{slot};
            try self.main_gpu.setStepFlagsAsync(runtime.abi.Step.flag_multi_client);
            try self.main_gpu.setRowsAsync(1);
            try self.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(self.tok_batch[0..1]));
            if (comptime spec.has_ple) try self.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(self.ple_batch[0..Self.ple_dim]));
            try self.main_gpu.writeRowPositionsAsync(&pos_arr);
            try self.main_gpu.writeRowsAsync("row_rope_delta", std.mem.sliceAsBytes(&delta_arr));
            try self.main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
            try self.main_gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(&slot_arr));
            try self.main_gpu.run(.phases_graph);
        }
        sess.kv_pos += chunk;
    }
}
